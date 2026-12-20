"""Educational clipped GRPO on Search-R1 interleaved rollouts.

Continues a saved LoRA adapter; reward mode and output directory are explicit. For each step:
  - sample G rollouts (temperature > 0)
  - score with exact match
  - group-relative advantages
  - mu clipped updates on policy tokens only + KL to frozen starting checkpoint

--loss-mode dr_grpo drops the std division in advantages and replaces the
per-sequence token mean with a fixed denominator (max_actions * max_new_tokens).

  PYTHONPATH=search_r1/src python -m search_r1.compare_rewards --help
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .eval_set import Example, load_corpus_index, load_examples, score_example
from .grpo import (
    build_labels_tensor,
    clipped_surrogate,
    group_advantages,
    is_tie,
    kl_to_ref,
    policy_token_logprobs,
)
from .model_policy import DEFAULT_MODEL_NAME, HFModelPolicy, resolve_device
from .ownership import build_owned_sequence
from .experiment import adapter_fingerprint, evaluate, file_hash, load_splits, training_reward
from .rollout import run_rollout


def load_train_examples(root: Path) -> list[Example]:
    train = load_examples(root / "data" / "train_luma.jsonl")
    return train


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
        default="experiments/grpo/adapter",
        help="Starting LoRA adapter (also frozen KL reference)",
    )
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--mu-epochs", type=int, default=2)
    parser.add_argument("--eps-clip", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-actions", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rollout-log",
        default=None,
        help="Optional JSONL: per-step generated rollouts (reward, extracted answer, policy text)",
    )
    parser.add_argument("--reward-mode", choices=("outcome", "outcome_format"), default="outcome")
    parser.add_argument("--format-weight", type=float, default=0.2)
    parser.add_argument("--loss-mode", choices=("grpo", "dr_grpo"), default="grpo")
    parser.add_argument(
        "--max-resamples",
        type=int,
        default=0,
        help="Extra groups to draw for a question whose group ties (0 = off, skip ties)",
    )
    parser.add_argument("--train-data", default="data/reward_train.jsonl")
    parser.add_argument("--eval-data", default="data/reward_eval.jsonl")
    parser.add_argument("--output-dir", required=True, help="New directory; existing paths are refused")
    args = parser.parse_args()
    if args.steps < 1 or args.group_size < 2 or args.mu_epochs < 1:
        parser.error("steps/mu-epochs must be positive; group-size must be >= 2")
    if args.max_resamples < 0:
        parser.error("max-resamples must be >= 0")
    if args.max_actions < 1 or args.max_new_tokens < 1 or args.temperature <= 0:
        parser.error("positive generation budgets and temperature required")
    if not 0 <= args.format_weight <= 1:
        parser.error("format-weight must be in [0, 1]")

    if args.temperature != 1.0:
        parser.error("this trainer uses untempered policy logprobs; temperature must be 1")
    dr_grpo = args.loss_mode == "dr_grpo"
    # Upper bound on policy tokens in one rollout, shared by every sequence.
    norm_len = args.max_actions * args.max_new_tokens if dr_grpo else None
    torch.manual_seed(args.seed)
    device = resolve_device()
    root = Path(__file__).resolve().parents[2]
    adapter = Path(args.adapter)
    if not adapter.is_absolute():
        adapter = (root / adapter).resolve()
    def resolve(value):
        path = Path(value)
        return path.resolve() if path.is_absolute() else (root / path).resolve()
    train_path, eval_path = resolve(args.train_data), resolve(args.eval_data)
    examples, eval_examples = load_splits(train_path, eval_path)
    fingerprint = adapter_fingerprint(adapter)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_config.get("base_model_name_or_path") != args.model:
        raise ValueError("--model must match the starting adapter's base model")
    out_dir = resolve(args.output_dir)
    if out_dir == adapter or out_dir in adapter.parents or adapter in out_dir.parents:
        raise ValueError("output must be separate from the input adapter")
    out_dir.mkdir(parents=True, exist_ok=False)
    rollout_log_path: Path | None = out_dir / "rollouts.jsonl"
    if args.rollout_log:
        rollout_log_path = (out_dir / args.rollout_log).resolve()
        if out_dir not in rollout_log_path.parents:
            raise ValueError("rollout log must be inside the new output directory")
        rollout_log_path.parent.mkdir(parents=True, exist_ok=True)
    rollout_log_path.open("x", encoding="utf-8").close()

    print(f"device={device} examples={[e.example_id for e in examples]}")
    print(f"loading policy+ref from {adapter} ...")

    # The adapter contains the tokenizer saved with the original run.
    tokenizer = AutoTokenizer.from_pretrained(str(adapter), local_files_only=True)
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

    # Deterministic evaluation is separate from reward optimization.
    policy_model.eval()
    initial_evaluation = evaluate(policy, eval_examples, max_actions=args.max_actions)
    (out_dir / "initial_evaluation.json").write_text(
        json.dumps(initial_evaluation, indent=2) + "\n", encoding="utf-8"
    )
    history = []
    for step in range(1, args.steps + 1):
        example = examples[(step - 1) % len(examples)]
        index = load_corpus_index(example.corpus)

        def policy_body(traj) -> str:
            return "".join(s.text for s in traj.spans if s.kind != "prompt")

        # --- rollouts under current behavior policy ---
        # Dynamic sampling (DAPO, adapted to one question per step): if every attempt
        # ties, redraw a fresh group for the same question, up to --max-resamples
        # extra times. Every draw is logged; only the last one is trained on.
        policy_model.eval()
        for draw in range(1, args.max_resamples + 2):
            trajs = []
            rewards = []
            extracted = []
            diagnostics = []
            for g in range(args.group_size):
                traj = run_rollout(
                    index,
                    policy,
                    question=example.question,
                    max_actions=args.max_actions,
                )
                result = score_example(traj, example)
                trajs.append(traj)
                reward, diagnostic = training_reward(traj, example.gold, args.reward_mode, args.format_weight)
                rewards.append(reward)
                diagnostics.append(diagnostic)
                extracted.append(result.extracted_answer)

            mean_r = sum(rewards) / len(rewards)
            std_r = float(torch.tensor(rewards).std(unbiased=False))
            tie = is_tie(rewards)

            print(
                f"step {step} draw {draw} {example.example_id}: rewards={rewards} "
                f"mean={mean_r:.2f} extracted={extracted}"
            )

            if rollout_log_path is not None:
                for g, (traj, rew, ext) in enumerate(
                    zip(trajs, rewards, extracted, strict=True)
                ):
                    row = {
                        "step": step,
                        "draw": draw,
                        "example_id": example.example_id,
                        "g": g,
                        "reward": rew,
                        "extracted_answer": ext,
                        "termination_reason": traj.termination_reason,
                        "policy_text": policy_body(traj),
                        **diagnostics[g],
                        "trajectory": traj.to_dict(),
                    }
                    with rollout_log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if not tie:
                break
            if draw <= args.max_resamples:
                print("  group reward tie: resampling")

        advantages = group_advantages(rewards, scale_by_std=not dr_grpo)

        if tie:
            history.append(
                {
                    "step": step,
                    "example_id": example.example_id,
                    "draws": draw,
                    "rewards": rewards,
                    "extracted_answers": extracted,
                    "mean_reward": mean_r,
                    "reward_std": std_r,
                    "skipped_tie": True,
                    "diagnostics": diagnostics,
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
        # Keep dropout disabled so behavior/current probability ratios agree.
        # eval() does not disable gradients.
        policy_model.eval()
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
                pg_terms.append(
                    clipped_surrogate(new_lp, old_lp, adv, args.eps_clip, norm_len=norm_len)
                )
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
            "draws": draw,
            "rewards": rewards,
            "extracted_answers": extracted,
            "advantages": advantages,
            "mean_reward": mean_r,
            "reward_std": std_r,
            "skipped_tie": False,
            "diagnostics": diagnostics,
            **last_metrics,
        }
        history.append(row)
        print(
            f"  update loss={row['loss']:.4f} pg={row['pg_loss']:.4f} "
            f"kl={row['kl']:.4f} eligible_tokens={row['n_eligible']}"
        )

    policy_model.eval()
    final_evaluation = evaluate(policy, eval_examples, max_actions=args.max_actions)
    if adapter_fingerprint(adapter) != fingerprint:
        raise RuntimeError("starting adapter changed during training")
    adapter_out = out_dir / "adapter"
    policy_model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)
    meta = {
        "config": vars(args),
        "norm_len": norm_len,
        "device": device,
        "history": history,
        "starting_adapter": str(adapter),
        "starting_adapter_hashes": fingerprint,
        "data_hashes": {str(p): file_hash(p) for p in (train_path, eval_path)},
        "initial_evaluation": initial_evaluation,
        "final_evaluation": final_evaluation,
    }
    (out_dir / "train_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved GRPO adapter -> {adapter_out}")


if __name__ == "__main__":
    main()
