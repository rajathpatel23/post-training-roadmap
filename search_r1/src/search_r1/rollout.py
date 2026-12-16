"""Bounded rollout loop: policy action ↔ environment observation.

Mechanics mirror Search-R1 Algorithm 1:
  1. Append policy text.
  2. If </search>, retrieve, append <information> (environment).
  3. If </answer>, stop.
  4. If neither, append a rethink cue (environment) and continue.
  5. Stop when the search/action budget is exhausted.

Works with ScriptedPolicy or HFModelPolicy (any object with act()).
"""

from __future__ import annotations

from typing import Any

from .index import LexicalIndex
from .protocol import (
    ANSWER_CLOSE,
    SEARCH_CLOSE,
    extract_answer,
    extract_search_query,
    make_prompt,
    render_hits,
)
from .retrieve import retrieve
from .trajectory import Span, Trajectory

RETHINK_TEXT = "My action is not correct. Let me rethink.\n"
DEFAULT_QUESTION = "What city is the inventor of the Luma compass from?"


def _initial_prompt(policy: Any, question: str) -> str:
    fn = getattr(policy, "initial_prompt", None)
    if callable(fn):
        return fn(question)
    return make_prompt(question)


def run_rollout(
    index: LexicalIndex,
    policy: Any,
    question: str = DEFAULT_QUESTION,
    *,
    top_k: int = 1,
    max_actions: int = 4,
) -> Trajectory:
    traj = Trajectory()
    prompt = _initial_prompt(policy, question)
    traj.append(Span(kind="prompt", owner="prompt", text=prompt))

    actions_used = 0
    while actions_used < max_actions:
        action = policy.act(traj.text())
        traj.append(
            Span(
                kind="policy_action",
                owner="policy",
                text=action,
                meta={"action_index": actions_used},
            )
        )
        actions_used += 1

        if SEARCH_CLOSE in action:
            query = extract_search_query(action)
            hits = retrieve(index, query or "", top_k=top_k)
            obs = render_hits(hits)
            traj.append(
                Span(
                    kind="information",
                    owner="environment",
                    text=obs + "\n",
                    meta={
                        "query": query,
                        "doc_ids": [hit.doc_id for hit in hits],
                        "scores": [hit.score for hit in hits],
                    },
                )
            )
            continue

        if ANSWER_CLOSE in action:
            last = traj.spans[-1]
            traj.spans[-1] = Span(
                kind=last.kind,
                owner=last.owner,
                text=last.text,
                meta={
                    **last.meta,
                    "extracted_answer": extract_answer(action),
                },
            )
            traj.terminated = True
            traj.termination_reason = "answer"
            return traj

        # Malformed action: environment asks for a rethink, same as Search-R1.
        traj.append(
            Span(kind="rethink", owner="environment", text=RETHINK_TEXT)
        )

    traj.terminated = True
    traj.termination_reason = "budget_exhausted"
    traj.append(
        Span(
            kind="budget_exhausted",
            owner="environment",
            text="",
            meta={"max_actions": max_actions},
        )
    )
    return traj


def _demo() -> None:
    from pathlib import Path

    from .corpus import Corpus
    from .scripted_policy import ScriptedPolicy

    root = Path(__file__).resolve().parents[2]
    corpus = Corpus.from_jsonl(root / "data" / "luma_corpus.jsonl")
    index = LexicalIndex.from_corpus(corpus)
    policy = ScriptedPolicy.luma_transcript_1()
    traj = run_rollout(index, policy)

    out_path = root / "experiments" / "luma_scripted_trajectory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traj.save_json(out_path)

    print("termination:", traj.termination_reason)
    print("spans:")
    for i, span in enumerate(traj.spans):
        preview = span.text.replace("\n", "\\n")
        if len(preview) > 100:
            preview = preview[:97] + "..."
        print(f"  {i}: owner={span.owner:12} kind={span.kind:16} {preview}")
    print()
    print("=== full transcript (policy + environment, no prompt) ===")
    body = "".join(s.text for s in traj.spans if s.kind != "prompt")
    print(body)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    _demo()
