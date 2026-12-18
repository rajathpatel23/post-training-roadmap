"""Inspect deterministic retrieval and agent traces without loading a model.

These are scripted infrastructure checks, never model accuracy measurements.
Run from the repository root with PYTHONPATH=search_r1/src.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eval_set import DATA_DIR, load_corpus_index, load_examples, load_holdout, score_example
from .rollout import run_rollout
from .scripted_policy import ScriptedPolicy


def foundation_report() -> dict:
    examples = {e.example_id: e for e in [
        *load_examples(DATA_DIR / "train_luma.jsonl"), *load_holdout()
    ]}
    cases = (
        ("train_luma_city", ScriptedPolicy.luma_transcript_1, [["A"], ["B"]]),
        ("holdout_nox_harbor", ScriptedPolicy.nox_harbor, [["H1"], ["H2"]]),
        ("holdout_codex_guild", ScriptedPolicy.codex_guild, [["H3"]]),
        ("holdout_sable_metal", ScriptedPolicy.sable_metal, [["H4"], ["H5"]]),
    )
    rows = []
    for example_id, factory, expected in cases:
        example = examples[example_id]
        traj = run_rollout(
            load_corpus_index(example.corpus), factory(),
            question=example.question, max_actions=3,
        )
        result = score_example(traj, example)
        observations = [s for s in traj.spans if s.kind == "information"]
        actual = [s.meta["doc_ids"] for s in observations]
        passed = (
            actual == expected and result.matched
            and traj.termination_reason == "answer"
            and all(s.owner == "environment" for s in observations)
        )
        rows.append({
            "example_id": example_id, "passed": passed,
            "expected_doc_ids": expected, "actual_doc_ids": actual,
            "search_calls": len(observations),
            "answer": result.extracted_answer,
            "trajectory": traj.to_dict(),
        })
    return {
        "kind": "scripted_foundation_check",
        "warning": "Scripts contain gold paths; this is not learned-model evaluation. "
                   "Existing holdout fixtures were used by SFT and GRPO.",
        "passed": all(row["passed"] for row in rows),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = foundation_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["cases"]:
        print(f"{row['example_id']}: passed={row['passed']} "
              f"searches={row['search_calls']} answer={row['answer']!r}")
    print(f"Traces: {args.output}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
