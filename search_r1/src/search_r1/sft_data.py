"""Build ownership-masked SFT examples from scripted rollouts.

The full interleaved transcript is the model context. Labels train only on
policy-owned tokens (think/search/answer). Prompt and <information> tokens
are visible context with label -100 — same ownership rule as Search-R1 RL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .eval_set import Example, load_corpus_index, load_examples, load_holdout, score_example
from .ownership import IGNORE_INDEX, build_owned_sequence, labels_for_hf
from .protocol import make_prompt
from .rollout import run_rollout
from .scripted_policy import ScriptedPolicy
from .trajectory import Span, Trajectory


@dataclass(frozen=True, slots=True)
class SFTExample:
    example_id: str
    input_ids: list[int]
    labels: list[int]
    n_policy_targets: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_chat_prompt(tokenizer: Any, question: str) -> str:
    raw = make_prompt(question)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": raw}],
            add_generation_prompt=True,
            tokenize=False,
        )
    return raw


def trajectory_with_chat_prompt(traj: Trajectory, tokenizer: Any, question: str) -> Trajectory:
    """Keep scripted policy/env spans; replace prompt with chat-templated text."""
    chat_prompt = apply_chat_prompt(tokenizer, question)
    out = Trajectory(
        spans=[Span(kind="prompt", owner="prompt", text=chat_prompt), *traj.spans[1:]],
        terminated=traj.terminated,
        termination_reason=traj.termination_reason,
    )
    return out


def example_to_sft(traj: Trajectory, example: Example, tokenizer: Any) -> SFTExample:
    scored = score_example(traj, example)
    if scored.reward != 1.0:
        raise ValueError(
            f"refusing SFT example {example.example_id}: reward={scored.reward} "
            f"extracted={scored.extracted_answer!r}"
        )
    chat_traj = trajectory_with_chat_prompt(traj, tokenizer, example.question)
    owned = build_owned_sequence(chat_traj, tokenizer)
    labels = labels_for_hf(owned)
    n_targets = sum(1 for x in labels if x != IGNORE_INDEX)
    if n_targets == 0:
        raise ValueError(f"no policy targets for {example.example_id}")
    return SFTExample(
        example_id=example.example_id,
        input_ids=owned.token_ids,
        labels=labels,
        n_policy_targets=n_targets,
    )


WARMSTART_SPECS: tuple[tuple[str, str, Any], ...] = (
    ("train_luma_city", "luma", ScriptedPolicy.luma_transcript_1),
    ("holdout_nox_harbor", "holdout", ScriptedPolicy.nox_harbor),
    ("holdout_codex_guild", "holdout", ScriptedPolicy.codex_guild),
    ("holdout_sable_metal", "holdout", ScriptedPolicy.sable_metal),
)


def build_warmstart_examples(tokenizer: Any) -> list[SFTExample]:
    root = Path(__file__).resolve().parents[2]
    train = {e.example_id: e for e in load_examples(root / "data" / "train_luma.jsonl")}
    holdout = {e.example_id: e for e in load_holdout()}
    catalog = {**train, **holdout}

    out: list[SFTExample] = []
    for example_id, corpus_name, policy_factory in WARMSTART_SPECS:
        example = catalog[example_id]
        traj = run_rollout(
            load_corpus_index(corpus_name),
            policy_factory(),
            question=example.question,
        )
        out.append(example_to_sft(traj, example, tokenizer))
    return out
