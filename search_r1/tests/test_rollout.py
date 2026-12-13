from pathlib import Path

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.protocol import extract_answer, render_hits
from search_r1.retrieve import Hit, retrieve
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "luma_corpus.jsonl"


def _index() -> LexicalIndex:
    return LexicalIndex.from_corpus(Corpus.from_jsonl(CORPUS_PATH))


def test_render_hits_omits_score():
    hit = Hit(doc_id="A", title="Luma compass", text="hello", score=99)
    text = render_hits([hit])
    assert "<information>" in text
    assert "Doc 1(Title: Luma compass) hello" in text
    assert "99" not in text
    assert "score" not in text


def test_render_empty_hits():
    text = render_hits([])
    assert text == "<information>\nNo results.\n</information>"


def test_scripted_rollout_two_searches_then_answer():
    traj = run_rollout(_index(), ScriptedPolicy.luma_transcript_1())
    assert traj.terminated
    assert traj.termination_reason == "answer"

    owners = [span.owner for span in traj.spans]
    kinds = [span.kind for span in traj.spans]
    assert owners[0] == "prompt"
    assert kinds.count("information") == 2
    assert owners.count("environment") == 2

    info_spans = [s for s in traj.spans if s.kind == "information"]
    assert info_spans[0].meta["doc_ids"] == ["A"]
    assert info_spans[1].meta["doc_ids"] == ["B"]
    assert info_spans[0].meta["query"] == "Luma compass inventor"
    assert info_spans[1].meta["query"] == "Mira Vale city"

    answer_span = traj.spans[-1]
    assert answer_span.owner == "policy"
    assert extract_answer(answer_span.text) == "Orin"

    # Policy never authored retrieved text.
    for span in info_spans:
        assert span.owner == "environment"
        assert "Orin" in span.text or "Mira Vale" in span.text


def test_empty_result_still_appends_environment_observation():
    traj = run_rollout(_index(), ScriptedPolicy.empty_result())
    assert traj.termination_reason == "answer"
    info = [s for s in traj.spans if s.kind == "information"]
    assert len(info) == 1
    assert info[0].owner == "environment"
    assert info[0].meta["doc_ids"] == []
    assert "No results." in info[0].text


def test_malformed_action_gets_rethink_then_can_answer():
    traj = run_rollout(_index(), ScriptedPolicy.malformed_then_answer())
    assert traj.termination_reason == "answer"
    kinds = [s.kind for s in traj.spans]
    assert "rethink" in kinds
    rethink = next(s for s in traj.spans if s.kind == "rethink")
    assert rethink.owner == "environment"
    assert "rethink" in rethink.text.lower()
    assert extract_answer(traj.spans[-1].text) == "Orin"


def test_budget_exhaustion_stops_without_answer():
    traj = run_rollout(_index(), ScriptedPolicy.budget_exhaust(), max_actions=4)
    assert traj.termination_reason == "budget_exhausted"
    assert all(s.kind != "policy_action" or "</answer>" not in s.text for s in traj.spans)
    assert sum(1 for s in traj.spans if s.kind == "information") == 4
    assert traj.spans[-1].kind == "budget_exhausted"
    assert traj.spans[-1].owner == "environment"


def test_only_policy_spans_are_loss_eligible_owners():
    traj = run_rollout(_index(), ScriptedPolicy.luma_transcript_1())
    for span in traj.spans:
        if span.owner == "policy":
            assert span.kind == "policy_action"
        else:
            # prompt / environment observations are context, not loss targets
            assert span.owner in {"prompt", "environment"}


def test_retrieve_then_render_matches_env_path():
    index = _index()
    hits = retrieve(index, "Mira Vale city", top_k=1)
    obs = render_hits(hits)
    assert "Doc 1(Title: Mira Vale)" in obs
    assert "city of Orin" in obs
