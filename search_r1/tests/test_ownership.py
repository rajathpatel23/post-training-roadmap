from pathlib import Path

import pytest

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.ownership import (
    build_owned_sequence,
    load_tokenizer,
    masked_mean_loss,
)
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy
from search_r1.trajectory import Span, Trajectory

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "luma_corpus.jsonl"


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer(local_files_only=True)


@pytest.fixture(scope="module")
def luma_traj():
    index = LexicalIndex.from_corpus(Corpus.from_jsonl(CORPUS_PATH))
    return run_rollout(index, ScriptedPolicy.luma_transcript_1())


def test_information_tokens_are_environment_owned(tokenizer, luma_traj):
    owned = build_owned_sequence(luma_traj, tokenizer)
    info_tokens = [t for t in owned.tokens if t.kind == "information"]
    assert info_tokens
    assert all(t.owner == "environment" for t in info_tokens)
    assert all(t.owner != "policy" for t in info_tokens)


def test_split_search_close_tag_stays_policy_owned(tokenizer):
    # Mirrors the real Qwen split: '</search>' → ['</', 'search', '>']
    traj = Trajectory()
    traj.append(Span(kind="prompt", owner="prompt", text="Q?\n"))
    traj.append(
        Span(
            kind="policy_action",
            owner="policy",
            text="<search>Luma</search>\n",
        )
    )
    owned = build_owned_sequence(traj, tokenizer)
    pieces = [t for t in owned.tokens if t.owner == "policy"]
    joined = "".join(t.token_str for t in pieces)
    assert "search" in joined
    assert all(t.owner == "policy" for t in pieces)


def test_loss_mask_follows_next_token_owner(tokenizer, luma_traj):
    owned = build_owned_sequence(luma_traj, tokenizer)
    assert len(owned.loss_mask) == len(owned.tokens) - 1
    for i, eligible in enumerate(owned.loss_mask):
        assert eligible == (owned.tokens[i + 1].owner == "policy")
    assert owned.eligible_target_count() > 0
    # At least one masked-out target (prompt or information).
    assert owned.eligible_target_count() < len(owned.loss_mask)


def test_masked_mean_ignores_excluded_position_values():
    mask = (True, False, True)
    base = masked_mean_loss([1.0, 100.0, 3.0], mask)
    tweaked = masked_mean_loss([1.0, -999.0, 3.0], mask)
    assert base == pytest.approx(2.0)
    assert tweaked == pytest.approx(2.0)


def test_masked_mean_rejects_empty_eligible_set():
    with pytest.raises(ValueError, match="no eligible"):
        masked_mean_loss([1.0, 2.0], (False, False))


def test_prompt_tokens_not_loss_targets(tokenizer):
    traj = Trajectory()
    traj.append(Span(kind="prompt", owner="prompt", text="Question: hello?\n"))
    traj.append(Span(kind="policy_action", owner="policy", text="<answer>Orin</answer>"))
    owned = build_owned_sequence(traj, tokenizer)
    for i, eligible in enumerate(owned.loss_mask):
        target = owned.tokens[i + 1]
        if target.owner == "prompt":
            assert eligible is False
        if target.owner == "policy":
            assert eligible is True
