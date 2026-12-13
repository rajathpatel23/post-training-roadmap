"""Educational clipped GRPO on Search-R1 interleaved rollouts.

Starts from the SFT LoRA adapter. For each step:
  - sample G rollouts (temperature > 0)
  - score with exact match
  - group-relative advantages
  - mu clipped updates on policy tokens only + KL to frozen SFT ref

  PYTHONPATH=src python -m search_r1.train_grpo --steps 8 --group-size 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_set import Example, load_corpus_index, load_examples, load_holdout, score_example
from .grpo import (
    ADV_EPS,
    build_labels_tensor,
    clipped_surrogate,
    group_advantages,
    kl_to_ref,
    policy_token_logprobs,
)
from .model_policy import DEFAULT_MODEL_NAME, HFModelPolicy, resolve_device
from .ownership import build_owned_sequence
from .rollout import run_rollout


def load_train_examples(root: Path) -> list[Example]:
    train = load_examples(root / "data" / "train_luma.jsonl")
    holdout = load_holdout()
    return [*train, *holdout]


def load_peft_causal(model_name: str, adapter: str, device: str, *, trainable: bool):
    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        model_name, local_files_only=True, dtype=dtype
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    model.to(device)
    if trainable:
        model.train()
        for p in model.parameters():
            if p.requires_grad:
                p.requires_grad_(True)
    else:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--adapter",
        default="experiments/sft_warmstart/adapter",
        help="SFT LoRA adapter to continue from (also frozen KL reference)",
    )
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--mu-epochs", type=int, default=2)
    parser.add_argument("--eps-clip", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-actions", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rollout-log",
        default=None,
        help="Optional JSONL: per-step generated rollouts (reward, extracted answer, policy text)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device()
    root = Path(__file__).resolve().parents[2]
    adapter = Path(args.adapter)
    if not adapter.is_absolute():
        adapter = (root / adapter).resolve()
    out_dir = root / "experiments" / "grpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_log_path: Path | None = None
    if args.rollout_log:
        rollout_log_path = Path(args.rollout_log)
        if not rollout_log_path.is_absolute():
            rollout_log_path = (root / rollout_log_path).resolve()
        rollout_log_path.parent.mkdir(parents=True, exist_ok=True)
        rollout_log_path.write_text("", encoding="utf-8")

    examples = load_train_examples(root)
    print(f"device={device} examples={[e.example_id for e in examples]}")
    print(f"loading policy+ref from {adapter} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy_model = load_peft_causal(args.model, str(adapter), device, trainable=True)
    ref_model = load_peft_causal(args.model, str(adapter), device, trainable=False)

    policy = HFModelPolicy(
        policy_model,
        tokenizer,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        model_name=args.model,
    )
    optimizer = torch.optim.AdamW(
        (p for p in policy_model.parameters() if p.requires_grad), lr=args.lr
    )

    history = []
    for step in range(1, args.steps + 1):
        example = examples[(step - 1) % len(examples)]
        index = load_corpus_index(example.corpus)

        # --- rollouts under current behavior policy ---
        policy_model.eval()
        trajs = []
        rewards = []
        extracted = []
        for g in range(args.group_size):
            traj = run_rollout(
                index,
                policy,
                question=example.question,
                max_actions=args.max_actions,
            )
            result = score_example(traj, example)
            trajs.append(traj)
            rewards.append(float(result.reward))
            extracted.append(result.extracted_answer)

        advantages = group_advantages(rewards)
        mean_r = sum(rewards) / len(rewards)
        std_r = float(torch.tensor(rewards).std(unbiased=False))
        tie = std_r < ADV_EPS

        print(
            f"step {step} {example.example_id}: rewards={rewards} "
            f"mean={mean_r:.2f} extracted={extracted}"
        )

        def policy_body(traj) -> str:
            return "".join(s.text for s in traj.spans if s.kind != "prompt")

        if rollout_log_path is not None:
            for g, (traj, rew, ext) in enumerate(
                zip(trajs, rewards, extracted, strict=True)
            ):
                row = {
                    "step": step,
                    "example_id": example.example_id,
                    "g": g,
                    "reward": rew,
                    "extracted_answer": ext,
                    "termination_reason": traj.termination_reason,
                    "policy_text": policy_body(traj),
                }
                with rollout_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if tie:
            history.append(
                {
                    "step": step,
                    "example_id": example.example_id,
                    "rewards": rewards,
                    "extracted_answers": extracted,
                    "mean_reward": mean_r,
                    "reward_std": std_r,
                    "skipped_tie": True,
                }
            )
            print("  skip update (group reward tie)")
            continue

        # old logprobs at sampling weights
        owned_list = [build_owned_sequence(t, tokenizer) for t in trajs]
        old_lps = []
        with torch.no_grad():
            for owned in owned_list:
                ids, labels = build_labels_tensor(owned, device)
                old_lps.append(policy_token_logprobs(policy_model, ids, labels).detach())

        # --- mu clipped updates ---
        policy_model.train()
        last_metrics = {}
        for _mu in range(args.mu_epochs):
            optimizer.zero_grad(set_to_none=True)
            pg_terms = []
            kl_terms = []
            n_elig = 0
            for owned, adv, old_lp in zip(owned_list, advantages, old_lps, strict=True):
                ids, labels = build_labels_tensor(owned, device)
                new_lp = policy_token_logprobs(policy_model, ids, labels)
                n_elig += int(new_lp.numel())
                pg_terms.append(clipped_surrogate(new_lp, old_lp, adv, args.eps_clip))
                with torch.no_grad():
                    ref_lp = policy_token_logprobs(ref_model, ids, labels).detach()
                kl_terms.append(kl_to_ref(new_lp, ref_lp))

            pg_loss = torch.stack(pg_terms).mean()
            kl = torch.stack(kl_terms).mean()
            loss = pg_loss + args.kl_beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (p for p in policy_model.parameters() if p.requires_grad),
                args.max_grad_norm,
            )
            optimizer.step()
            last_metrics = {
                "loss": float(loss.detach().cpu()),
                "pg_loss": float(pg_loss.detach().cpu()),
                "kl": float(kl.detach().cpu()),
                "n_eligible": n_elig,
            }

        row = {
            "step": step,
            "example_id": example.example_id,
            "rewards": rewards,
            "extracted_answers": extracted,
            "advantages": advantages,
            "mean_reward": mean_r,
            "reward_std": std_r,
            "skipped_tie": False,
            **last_metrics,
        }
        history.append(row)
        print(
            f"  update loss={row['loss']:.4f} pg={row['pg_loss']:.4f} "
            f"kl={row['kl']:.4f} eligible_tokens={row['n_eligible']}"
        )

    adapter_out = out_dir / "adapter"
    policy_model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)
    meta = {
        "config": vars(args),
        "device": device,
        "history": history,
        "sft_adapter": str(adapter),
    }
    (out_dir / "train_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved GRPO adapter -> {adapter_out}")


if __name__ == "__main__":
    main()
