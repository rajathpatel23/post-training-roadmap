"""Outcome reward: exact match on the extracted final answer.

Defaults (local educational scorer, not a claim of upstream identity):
  - Extract from <answer>...</answer> only. Text that appears only inside
    <information> does not count.
  - If several answer tags exist, the last one wins.
  - Missing / unparseable answer → reward 0, parse_ok=False.
  - Normalize with lowercase, strip, and whitespace collapse before compare.
  - Optional aliases: any normalized gold alias may match.
  - Search quality is not scored here.

Format scoring (valid_format, score_conditions) is a local strict contract,
not an exact port of the empirical-study paper's Appendix C.

Reward is separate from diagnostics (search count, retrieved tokens, etc.).
"""

from __future__ import annotations

import math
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


# A policy turn must contain one nonempty think followed by search or answer.
_ACTION = re.compile(
    r"\s*<think>([^<>]+)</think>\s*<(search|answer)>([^<>]+)</\2>\s*",
    re.DOTALL,
)
_INFO = re.compile(r"\s*<information>(.*?)</information>\s*", re.DOTALL)


def valid_format(traj: Trajectory) -> bool:
    spans = [s for s in traj.spans if s.kind != "prompt"]
    expecting = "policy"
    answered = False
    for span in spans:
        if answered:
            return False
        if expecting == "information":
            if (span.owner != "environment" or span.kind != "information"
                    or not _INFO.fullmatch(span.text)):
                return False
            expecting = "policy"
            continue
        match = _ACTION.fullmatch(span.text)
        if span.owner != "policy" or span.kind != "policy_action" or not match:
            return False
        if not match[1].strip() or not match[3].strip():
            return False
        if match[2] == "search":
            expecting = "information"
        else:
            answered = True
    return answered and traj.termination_reason == "answer"


@dataclass(frozen=True)
class Scores:
    correctness: float
    format_valid: bool
    answer_in_retrieval: bool
    outcome_only: float
    outcome_format: float
    outcome_format_retrieval: float


def score_conditions(traj: Trajectory, gold: tuple[str, ...], *,
                     format_weight: float = 0.2, retrieval_weight: float = 0.1) -> Scores:
    if not all(math.isfinite(w) and 0 <= w <= 1
               for w in (format_weight, retrieval_weight)):
        raise ValueError("reward weights must be finite and between 0 and 1")
    if format_weight + retrieval_weight > 1:
        raise ValueError("format and retrieval weights must sum to at most 1")
    if not gold or any(not alias.strip() for alias in gold):
        raise ValueError("gold must contain nonempty aliases")
    correct = score_trajectory(traj, gold).reward
    fmt = valid_format(traj)
    # Deliberately crude answer-substring proxy, matching the study's idea.
    found = any(alias.lower() in span.text.lower()
                for span in traj.spans
                if span.owner == "environment" and span.kind == "information"
                for alias in gold)
    combined = (1 - format_weight) * correct + format_weight * fmt
    extra = retrieval_weight if not correct and fmt and found else 0.0
    return Scores(correct, fmt, found, correct, combined, combined + extra)
