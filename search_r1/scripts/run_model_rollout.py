"""Smoke: one interleaved model rollout on the Luma train question.

  cd search_r1 && PYTHONPATH=src ../.venv/bin/python scripts/run_model_rollout.py
  cd search_r1 && PYTHONPATH=src ../.venv/bin/python scripts/run_model_rollout.py --example holdout_codex_guild
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from search_r1.eval_set import load_examples, load_holdout, load_corpus_index, score_example
from search_r1.model_policy import DEFAULT_MODEL_NAME, HFModelPolicy
from search_r1.rollout import run_rollout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--example", default="train_luma_city")
    parser.add_argument("--max-actions", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional LoRA adapter dir from train_sft (e.g. experiments/sft_warmstart/adapter)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.example == "train_luma_city":
        examples = load_examples(root / "data" / "train_luma.jsonl")
        example = examples[0]
    else:
        holdout = {ex.example_id: ex for ex in load_holdout()}
        example = holdout[args.example]

    adapter = args.adapter
    if adapter is not None and not Path(adapter).is_absolute():
        adapter = str((root / adapter).resolve())

    print(f"loading {args.model} ...")
    policy = HFModelPolicy.from_pretrained(
        args.model,
        local_files_only=True,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        adapter_path=adapter,
    )
    if adapter:
        print(f"adapter={adapter}")
    index = load_corpus_index(example.corpus)
    print(f"device={policy.device} example={example.example_id}")
    traj = run_rollout(
        index,
        policy,
        question=example.question,
        max_actions=args.max_actions,
    )
    result = score_example(traj, example)

    out_dir = root / "experiments" / "model_rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"model_rollout_{example.example_id}.json"
    payload = {
        "example_id": example.example_id,
        "model": args.model,
        "reward": result.reward,
        "parse_ok": result.parse_ok,
        "extracted_answer": result.extracted_answer,
        "termination_reason": traj.termination_reason,
        "diagnostics": result.diagnostics,
        "trajectory": traj.to_dict(),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("termination:", traj.termination_reason)
    print("reward:", result.reward, "extracted:", result.extracted_answer)
    print("--- transcript (no prompt) ---")
    print("".join(s.text for s in traj.spans if s.kind != "prompt"))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
