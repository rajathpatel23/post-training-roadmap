import pytest

from search_r1.reward import score_conditions, valid_format
from search_r1.scripted_policy import make_trace
from search_r1.trajectory import Span

# (trajectory, expected (outcome_only, outcome_format, outcome_format_retrieval))
# with gold "Orin", format_weight=0.2, retrieval_weight=0.1.
REWARD_CASES = {
    "correct_valid": (make_trace("Mira Vale city", "Mira Vale is from Orin.", "Orin"), (1, 1, 1)),
    "wrong_valid_answer_retrieved": (
        make_trace("Mira Vale city", "Mira Vale is from Orin.", "Mira Vale"), (0, .2, .3)),
    "wrong_valid_bridge_retrieved": (
        make_trace("Luma inventor", "Luma was invented by Mira Vale.", "Mira Vale"), (0, .2, .2)),
    "correct_invalid": (
        make_trace("Mira Vale city", "Mira Vale is from Orin.", "Orin", formatted=False), (1, .8, .8)),
    "wrong_invalid": (
        make_trace("Mira Vale city", "Mira Vale is from Orin.", "Mira Vale", formatted=False), (0, 0, 0)),
}


@pytest.mark.parametrize("case", REWARD_CASES)
def test_paper_reward_cases(case):
    traj, expected = REWARD_CASES[case]
    scores = score_conditions(traj, ("Orin",))
    assert (scores.outcome_only, scores.outcome_format,
            scores.outcome_format_retrieval) == pytest.approx(expected)


def test_environment_cannot_supply_policy_answer_or_format():
    traj = make_trace('city', '<answer>Orin</answer>', 'wrong')
    assert score_conditions(traj, ('Orin',)).correctness == 0
    traj.spans[-1] = Span('policy_action', 'policy', '<think>x</think><information>x</information><answer>Orin</answer>')
    assert not valid_format(traj)


def test_search_requires_observation_and_final_answer():
    traj = make_trace('city', 'Orin', 'Orin')
    del traj.spans[1]
    assert not valid_format(traj)
    traj = make_trace('city', 'Orin', 'Orin')
    traj.spans.append(Span('policy_action', 'policy', '<answer>extra</answer>'))
    assert not valid_format(traj)


@pytest.mark.parametrize('weight', [-1, 2, float('nan')])
def test_bad_weights_rejected(weight):
    with pytest.raises(ValueError):
        score_conditions(make_trace('city', 'Orin', 'Orin'), ('Orin',), format_weight=weight)
