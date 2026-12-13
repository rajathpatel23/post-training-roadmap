import torch

from search_r1.grpo import clipped_surrogate, group_advantages, kl_to_ref


def test_group_advantages_relative():
    adv = group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv[0] > 0 and adv[2] > 0
    assert adv[1] < 0 and adv[3] < 0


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
