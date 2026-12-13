from pathlib import Path

import pytest

from search_r1.eval_set import (
    assert_gold_not_in_prompt,
    load_corpus_index,
    load_examples,
    load_holdout,
    score_example,
)
from search_r1.protocol import make_prompt
from search_r1.retrieve import retrieve
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy
from search_r1.trajectory import Span, Trajectory

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_holdout_frozen_and_nonempty():
    holdout = load_holdout()
    assert len(holdout) >= 3
    assert all(ex.split == "holdout" for ex in holdout)


def test_gold_never_in_policy_prompt():
    for ex in load_holdout():
        assert_gold_not_in_prompt(ex)
        prompt = ex.prompt()
        assert ex.question in prompt or ex.question.rstrip("?") in prompt
        for alias in ex.gold:
            assert alias.lower() not in prompt.lower()


def test_holdout_entities_disjoint_from_luma():
    luma = (DATA_DIR / "luma_corpus.jsonl").read_text(encoding="utf-8").lower()
    holdout = (DATA_DIR / "holdout_corpus.jsonl").read_text(encoding="utf-8").lower()
    for marker in ("luma", "mira vale", "orin"):
        assert marker in luma
        assert marker not in holdout
    for marker in ("nox", "kael", "veld", "amber quill", "sable", "cold iron"):
        assert marker in holdout
        assert marker not in luma


def test_holdout_retrieval_supports_multi_hop():
    index = load_corpus_index("holdout")
    assert retrieve(index, "Nox lantern builder", top_k=1)[0].doc_id == "H1"
    # Enrich hop-2 like luma: harbor token lives on H2.
    hits = retrieve(index, "Kael Thorn harbor", top_k=1)
    assert hits[0].doc_id == "H2"
    assert "Veld" in hits[0].text


def test_score_example_uses_metadata_gold_not_prompt():
    # Hand-built policy answer; gold comes from the example record.
    holdout = {ex.example_id: ex for ex in load_holdout()}
    ex = holdout["holdout_codex_guild"]
    traj = Trajectory()
    traj.append(Span(kind="prompt", owner="prompt", text=ex.prompt()))
    traj.append(
        Span(
            kind="policy_action",
            owner="policy",
            text="<answer>Amber Quill</answer>\n",
        )
    )
    traj.terminated = True
    traj.termination_reason = "answer"
    result = score_example(traj, ex)
    assert result.reward == 1.0
    assert ex.gold[0].lower() not in ex.prompt().lower()


def test_train_luma_example_loads():
    train = load_examples(DATA_DIR / "train_luma.jsonl")
    assert len(train) == 1
    assert train[0].example_id == "train_luma_city"
    traj = run_rollout(load_corpus_index("luma"), ScriptedPolicy.luma_transcript_1())
    assert score_example(traj, train[0]).reward == 1.0
