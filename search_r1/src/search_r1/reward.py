"""Outcome reward: exact match on the extracted final answer.

Defaults (local educational scorer, not a claim of upstream identity):
  - Extract from <answer>...</answer> only. Text that appears only inside
    <information> does not count.
  - If several answer tags exist, the last one wins.
  - Missing / unparseable answer → reward 0, parse_ok=False.
  - Normalize with lowercase, strip, and whitespace collapse before compare.
  - Optional aliases: any normalized gold alias may match.
  - No format reward. Search quality is not scored here.

Reward is separate from diagnostics (search count, retrieved tokens, etc.).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .protocol import extract_answer
from .trajectory import Trajectory

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def exact_match(prediction: str, gold: str | Sequence[str]) -> bool:
    pred = normalize_answer(prediction)
    if isinstance(gold, str):
        aliases = [gold]
    else:
        aliases = list(gold)
    return any(pred == normalize_answer(alias) for alias in aliases)


@dataclass(frozen=True, slots=True)
class RewardResult:
    reward: float
    extracted_answer: str | None
    parse_ok: bool
    matched: bool
    gold: tuple[str, ...]
    diagnostics: dict = field(default_factory=dict)


def _gold_tuple(gold: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(gold, str):
        return (gold,)
    return tuple(gold)


def score_answer_text(text: str, gold: str | Sequence[str]) -> RewardResult:
    """Score a transcript string (or any text containing optional <answer> tags)."""
    golds = _gold_tuple(gold)
    extracted = extract_answer(text)
    parse_ok = extracted is not None
    matched = bool(parse_ok and exact_match(extracted, golds))
    return RewardResult(
        reward=1.0 if matched else 0.0,
        extracted_answer=extracted,
        parse_ok=parse_ok,
        matched=matched,
        gold=golds,
        diagnostics={
            "normalized_prediction": None if extracted is None else normalize_answer(extracted),
            "normalized_gold": [normalize_answer(g) for g in golds],
        },
    )


def score_trajectory(traj: Trajectory, gold: str | Sequence[str]) -> RewardResult:
    """Score a structured trajectory. Diagnostics include rollout metadata.

    Extraction uses policy text only. The prompt contains an example
    <answer> Beijing </answer>; scoring the full transcript would treat
    that demo tag as the model's answer.
    """
    result = score_answer_text(traj.policy_text(), gold)
    n_search = sum(1 for s in traj.spans if s.kind == "information")
    n_policy = sum(1 for s in traj.spans if s.owner == "policy")
    n_env = sum(1 for s in traj.spans if s.owner == "environment")
    diagnostics = {
        **result.diagnostics,
        "termination_reason": traj.termination_reason,
        "search_count": n_search,
        "policy_span_count": n_policy,
        "environment_span_count": n_env,
    }
    return RewardResult(
        reward=result.reward,
        extracted_answer=result.extracted_answer,
        parse_ok=result.parse_ok,
        matched=result.matched,
        gold=result.gold,
        diagnostics=diagnostics,
    )



def _demo() -> None:
    from pathlib import Path

    from .corpus import Corpus
    from .index import LexicalIndex
    from .rollout import run_rollout
    from .scripted_policy import ScriptedPolicy

    gold = "Orin"
    root = Path(__file__).resolve().parents[2]
    index = LexicalIndex.from_corpus(Corpus.from_jsonl(root / "data" / "luma_corpus.jsonl"))

    cases = [
        ("transcript_1_correct", ScriptedPolicy.luma_transcript_1()),
        ("empty_search_then_guess", ScriptedPolicy.empty_result()),
        ("malformed_then_answer", ScriptedPolicy.malformed_then_answer()),
        ("budget_exhaust", ScriptedPolicy.budget_exhaust()),
    ]
    for name, policy in cases:
        traj = run_rollout(index, policy)
        result = score_trajectory(traj, gold)
        print(
            f"{name}: reward={result.reward:.0f} parse_ok={result.parse_ok} "
            f"extracted={result.extracted_answer!r} "
            f"term={result.diagnostics['termination_reason']} "
            f"searches={result.diagnostics['search_count']}"
        )

    only_in_info = (
        "<information>\nDoc 1(Title: Mira Vale) Mira Vale is from the city of Orin.\n"
        "</information>\n"
    )
    r = score_answer_text(only_in_info, gold)
    print(
        f"answer_only_in_information: reward={r.reward:.0f} "
        f"parse_ok={r.parse_ok} extracted={r.extracted_answer!r}"
    )


if __name__ == "__main__":
    _demo()
