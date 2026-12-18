"""CPU-only reward experiment: python -m search_r1.reward_demo.

Local strict format contract; not an exact port of the paper's Appendix C.
Scores structured ownership, never treats retrieved text as a policy answer.
No model update is performed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
import math
from pathlib import Path
import re

from .reward import score_trajectory
from .trajectory import Span, Trajectory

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


def make_trace(query: str, passage: str, answer: str, *, formatted: bool = True) -> Trajectory:
    return Trajectory(spans=[
        Span("policy_action", "policy", f"<think>Find evidence.</think><search>{query}</search>"),
        Span("information", "environment", f"<information>{passage}</information>"),
        Span("policy_action", "policy",
             ("<think>Use the evidence.</think>" if formatted else "")
             + f"<answer>{answer}</answer>"),
    ], terminated=True, termination_reason="answer")


def demo_rows() -> list[dict]:
    cases = [
        ("correct_valid", make_trace("Mira Vale city", "Mira Vale is from Orin.", "Orin")),
        ("wrong_valid_answer_retrieved", make_trace("Mira Vale city", "Mira Vale is from Orin.", "Mira Vale")),
        ("wrong_valid_bridge_retrieved", make_trace("Luma inventor", "Luma was invented by Mira Vale.", "Mira Vale")),
        ("correct_invalid", make_trace("Mira Vale city", "Mira Vale is from Orin.", "Orin", formatted=False)),
        ("wrong_invalid", make_trace("Mira Vale city", "Mira Vale is from Orin.", "Mira Vale", formatted=False)),
    ]
    return [{"case": name, **asdict(score_conditions(traj, ("Orin",))),
             "trajectory": traj.to_dict()} for name, traj in cases]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = demo_rows()
    print("case | outcome | +format | +retrieval")
    for row in rows:
        print(f"{row['case']} | {row['outcome_only']:.1f} | "
              f"{row['outcome_format']:.1f} | {row['outcome_format_retrieval']:.1f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"kind": "scripted_reward_demo_not_training", "cases": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
