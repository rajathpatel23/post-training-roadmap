"""Run the scripted Luma rollout and save inspection artifacts.

  cd search_r1 && PYTHONPATH=src ../.venv/bin/python scripts/inspect_scripted_rollout.py [--ownership]

Writes experiments/scripted/luma_scripted_trajectory.json. With --ownership,
also writes experiments/token_mask/luma_token_ownership.txt (needs the cached
Qwen tokenizer).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ownership", action="store_true", help="also write the token ownership table")
    args = parser.parse_args()

    index = LexicalIndex.from_corpus(Corpus.from_jsonl(ROOT / "data" / "luma_corpus.jsonl"))
    traj = run_rollout(index, ScriptedPolicy.luma_transcript_1())

    traj_path = ROOT / "experiments" / "scripted" / "luma_scripted_trajectory.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj.save_json(traj_path)
    print("termination:", traj.termination_reason)
    for i, span in enumerate(traj.spans):
        preview = span.text.replace("\n", "\\n")
        print(f"  {i}: owner={span.owner:12} kind={span.kind:16} {preview[:97]}")
    print(f"saved -> {traj_path}")

    if args.ownership:
        from search_r1.ownership import build_owned_sequence, load_tokenizer

        owned = build_owned_sequence(traj, load_tokenizer())
        table_path = ROOT / "experiments" / "token_mask" / "luma_token_ownership.txt"
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(owned.format_table() + "\n", encoding="utf-8")
        print(f"saved -> {table_path}")


if __name__ == "__main__":
    main()
