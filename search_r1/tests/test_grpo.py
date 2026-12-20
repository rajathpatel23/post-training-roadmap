import pytest
import torch

from search_r1.grpo import clipped_surrogate, group_advantages, is_tie, kl_to_ref


def per_token_push(n_tokens: int, advantage: float, norm_len: int | None) -> float:
    """Gradient on one token of an n-token sequence (ratio = 1, so no clipping)."""
    new = torch.zeros(n_tokens, requires_grad=True)
    old = torch.zeros(n_tokens)
    clipped_surrogate(new, old, advantage=advantage, eps_clip=0.2, norm_len=norm_len).backward()
    return float(new.grad[0])


def test_group_advantages_relative():
    adv = group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv[0] > 0 and adv[2] > 0
    assert adv[1] < 0 and adv[3] < 0


# Two wrong attempts in one group share advantage -0.58 (rewards [1, 0, 0, 0]).
# The tests below compare the gradient on a single token of a 40-token attempt
# with one of a 200-token attempt.
def test_grpo_per_token_push_shrinks_with_length():
    short, long = per_token_push(40, -0.58, None), per_token_push(200, -0.58, None)
    assert short == pytest.approx(0.58 / 40)
    assert long == pytest.approx(0.58 / 200)


def test_dr_grpo_per_token_push_ignores_length():
    short, long = per_token_push(40, -0.58, 200), per_token_push(200, -0.58, 200)
    assert short == pytest.approx(long)
    assert short == pytest.approx(0.58 / 200)


def test_clipped_surrogate_rejects_bad_norm_len():
    with pytest.raises(ValueError):
        clipped_surrogate(torch.zeros(3), torch.zeros(3), advantage=1.0, eps_clip=0.2, norm_len=0)


# A group where the best attempt earned 1.0 vs one where it earned only 0.2.
def test_std_scaling_erases_reward_size():
    big = group_advantages([1.0, 0.0, 0.0, 0.0])
    small = group_advantages([0.2, 0.0, 0.0, 0.0])
    assert big[0] == pytest.approx(small[0], rel=1e-2)


def test_dr_grpo_advantages_keep_reward_size():
    big = group_advantages([1.0, 0.0, 0.0, 0.0], scale_by_std=False)
    small = group_advantages([0.2, 0.0, 0.0, 0.0], scale_by_std=False)
    assert big == pytest.approx([0.75, -0.25, -0.25, -0.25])
    assert small == pytest.approx([0.15, -0.05, -0.05, -0.05])


@pytest.mark.parametrize(
    "rewards, expected",
    [
        ([1.0, 1.0, 1.0, 1.0], True),  # all right: nothing to compare
        ([0.0, 0.0, 0.0, 0.0], True),  # all wrong: nothing to compare
        ([1.0, 0.0, 0.0, 0.0], False),
        ([0.8, 1.0, 1.0, 1.0], False),  # a format-bonus gap still separates attempts
    ],
)
def test_is_tie(rewards, expected):
    assert is_tie(rewards) is expected


def test_tie_means_zero_gradient_signal():
    # The reason ties are worth redrawing: every advantage is zero.
    assert is_tie([0.0] * 4)
    assert all(a == 0.0 for a in group_advantages([0.0] * 4))


def test_group_advantages_tie_near_zero():
    adv = group_advantages([0.0, 0.0, 0.0, 0.0])
    assert all(abs(a) < 1e-6 for a in adv)


def test_clipped_surrogate_inactive_at_ratio_one():
    new = torch.zeros(4)
    old = torch.zeros(4)
    loss = clipped_surrogate(new, old, advantage=1.0, eps_clip=0.2)
    # ratio=1, A=1 → -min(1,1) mean = -1
    assert float(loss) == -1.0


def test_clipped_surrogate_clips_large_ratio():
    # new >> old → ratio large; with A>0 clip should bind
    new = torch.tensor([2.0, 2.0])  # logp
    old = torch.tensor([0.0, 0.0])
    # ratio = e^2 ≈ 7.39, clip at 1.2
    loss = clipped_surrogate(new, old, advantage=1.0, eps_clip=0.2)
    assert float(loss) == torch.tensor(-1.2).item()


def test_kl_nonnegative_when_same():
    lp = torch.tensor([0.0, -0.1, -0.2])
    kl = kl_to_ref(lp, lp)
    assert abs(float(kl)) < 1e-5
