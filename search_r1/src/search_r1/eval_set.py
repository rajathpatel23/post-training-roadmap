"""Frozen eval examples with gold kept out of the policy prompt.

An Example stores evaluator metadata (gold, aliases, corpus id). make_prompt
receives only the question string. Gold must never be concatenated into the
rollout context by this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .corpus import Corpus
from .index import LexicalIndex
from .protocol import make_prompt
from .reward import RewardResult, score_trajectory
from .trajectory import Trajectory

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

CORPUS_FILES = {
    "reward_train": DATA_DIR / "reward_train_corpus.jsonl",
    "reward_eval": DATA_DIR / "reward_eval_corpus.jsonl",
    "luma": DATA_DIR / "luma_corpus.jsonl",
    "holdout": DATA_DIR / "holdout_corpus.jsonl",
}


@dataclass(frozen=True, slots=True)
class Example:
    example_id: str
    split: str
    corpus: str
    question: str
    gold: tuple[str, ...]
    hops: int

    def prompt(self) -> str:
        """Policy-facing prompt. Does not include gold."""
        return make_prompt(self.question)


def load_examples(path: str | Path) -> list[Example]:
    examples: list[Example] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gold = row["gold"]
            if isinstance(gold, str):
                gold_t = (gold,)
            else:
                gold_t = tuple(gold)
            examples.append(
                Example(
                    example_id=row["example_id"],
                    split=row["split"],
                    corpus=row["corpus"],
                    question=row["question"],
                    gold=gold_t,
                    hops=int(row.get("hops", 1)),
                )
            )
    return examples


def load_holdout() -> list[Example]:
    return load_examples(DATA_DIR / "eval_holdout.jsonl")


def load_corpus_index(corpus_name: str) -> LexicalIndex:
    path = CORPUS_FILES[corpus_name]
    return LexicalIndex.from_corpus(Corpus.from_jsonl(path))


def score_example(traj: Trajectory, example: Example) -> RewardResult:
    """Score using gold from evaluator metadata, not from the trajectory."""
    return score_trajectory(traj, example.gold)


def assert_gold_not_in_prompt(example: Example) -> None:
    prompt = example.prompt()
    for alias in example.gold:
        # Allow accidental substring only if it appears in the fixed template
        # example city "Beijing" — gold aliases must not appear.
        if alias.lower() in {"beijing"}:
            continue
        if normalize_contained(alias, prompt):
            raise AssertionError(
                f"gold alias {alias!r} leaked into prompt for {example.example_id}"
            )


def normalize_contained(alias: str, prompt: str) -> bool:
    return alias.strip().lower() in prompt.lower()
