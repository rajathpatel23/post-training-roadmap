from pathlib import Path

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.reward import exact_match, normalize_answer, score_answer_text, score_trajectory
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy
from search_r1.trajectory import Span, Trajectory

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "luma_corpus.jsonl"
GOLD = "Orin"


def _index() -> LexicalIndex:
    return LexicalIndex.from_corpus(Corpus.from_jsonl(CORPUS_PATH))


def test_normalize_lowercases_and_collapses_whitespace():
    assert normalize_answer("  Orin\n") == "orin"
    assert normalize_answer("orin   city") == "orin city"


def test_exact_match_accepts_alias_list():
    assert exact_match("orin", ["Orin", "City of Orin"])
    assert exact_match("City of Orin", ["Orin", "City of Orin"])
    assert not exact_match("Mira Vale", ["Orin"])


def test_last_answer_tag_wins():
    text = "<answer>Mira Vale</answer>\n<answer> Orin </answer>\n"
    result = score_answer_text(text, GOLD)
    assert result.parse_ok
    assert result.extracted_answer == "Orin"
    assert result.reward == 1.0


def test_missing_answer_is_zero_with_parse_fail():
    result = score_answer_text("<think>I guess Orin</think>\n", GOLD)
    assert result.parse_ok is False
    assert result.extracted_answer is None
    assert result.reward == 0.0


def test_answer_only_in_information_does_not_score():
    text = (
        "<information>\nDoc 1(Title: Mira Vale) Mira Vale is from the city of Orin.\n"
        "</information>\n"
    )
    result = score_answer_text(text, GOLD)
    assert result.parse_ok is False
    assert result.reward == 0.0


def test_wrong_answer_parses_but_reward_zero():
    result = score_answer_text("<answer>Mira Vale</answer>", GOLD)
    assert result.parse_ok
    assert result.matched is False
    assert result.reward == 0.0


def test_scripted_correct_rollout_reward_one():
    traj = run_rollout(_index(), ScriptedPolicy.luma_transcript_1())
    result = score_trajectory(traj, GOLD)
    assert result.reward == 1.0
    assert result.parse_ok
    assert result.diagnostics["search_count"] == 2


def test_budget_exhaust_reward_zero():
    traj = run_rollout(_index(), ScriptedPolicy.budget_exhaust())
    result = score_trajectory(traj, GOLD)
    assert result.diagnostics["termination_reason"] == "budget_exhausted"
    assert result.parse_ok is False
    assert result.reward == 0.0


def test_score_trajectory_keeps_reward_separate_from_search_count():
    # Empty search still guesses Orin correctly → reward 1, search_count 1.
    traj = run_rollout(_index(), ScriptedPolicy.empty_result())
    result = score_trajectory(traj, GOLD)
    assert result.reward == 1.0
    assert result.diagnostics["search_count"] == 1


def test_prompt_example_answer_is_not_extracted():
    # Prompt contains <answer> Beijing </answer> as an example.
    traj = run_rollout(_index(), ScriptedPolicy.budget_exhaust())
    assert "Beijing" in traj.text()
    result = score_trajectory(traj, GOLD)
    assert result.extracted_answer is None
    assert result.reward == 0.0
