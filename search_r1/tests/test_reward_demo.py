import pytest

from search_r1.reward_demo import demo_rows, make_trace, score_conditions, valid_format
from search_r1.trajectory import Span


def test_paper_reward_cases():
    rows = demo_rows()
    expected = [(1, 1, 1), (0, .2, .3), (0, .2, .2), (1, .8, .8), (0, 0, 0)]
    for row, target in zip(rows, expected, strict=True):
        assert (row['outcome_only'], row['outcome_format'],
                row['outcome_format_retrieval']) == pytest.approx(target)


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
