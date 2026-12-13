"""Clipped GRPO over ownership-masked interleaved trajectories.

1. Sample a group of G rollouts for one question (behavior / old policy).
2. Score with exact-match outcome reward; advantages are group-relative.
3. Maximize the clipped surrogate on *policy* tokens only; retrieved tokens
   stay context. Optional KL to a frozen reference (SFT) adapter.

Clip ε matches PPO/GRPO: ratio = π_new / π_old, surrogate uses
min(ratio·A, clip(ratio, 1-ε, 1+ε)·A). With mu_epochs>1 on the same
group, π_new moves and clipping can activate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .ownership import IGNORE_INDEX, OwnedSequence

ADV_EPS = 1e-4


def group_advantages(rewards: list[float], eps: float = ADV_EPS) -> list[float]:
    """A_i = (r_i - mean) / (std + eps). Ties → near-zero advantages."""
    r = torch.tensor(rewards, dtype=torch.float32)
    if r.numel() == 0:
        return []
    adv = (r - r.mean()) / (r.std(unbiased=False) + eps)
    return adv.tolist()


def policy_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Per-policy-token log π(token_i | context) using HF causal shift.

    labels[i] = token id if position i is a policy target, else IGNORE_INDEX.
    Returns 1-D tensor of logprobs for eligible targets only (length = #policy
    targets that have a preceding logit, i.e. indices >= 1).
    """
    if input_ids.dim() != 2 or input_ids.size(0) != 1:
        raise ValueError("expected input_ids shape [1, L]")
    logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits
    # logits[t] predicts token at t+1
    logp = F.log_softmax(logits[0, :-1, :], dim=-1)
    targets = input_ids[0, 1:]
    eligible = labels[0, 1:] != IGNORE_INDEX
    if not bool(eligible.any()):
        raise ValueError("no eligible policy tokens for logprobs")
    chosen = logp[eligible].gather(1, targets[eligible].unsqueeze(1)).squeeze(1)
    return chosen


def clipped_surrogate(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantage: float,
    eps_clip: float,
) -> torch.Tensor:
    """Mean over tokens of -min(ratio·A, clip(ratio)·A)."""
    ratio = torch.exp(new_logprobs - old_logprobs)
    adv = torch.as_tensor(advantage, device=new_logprobs.device, dtype=new_logprobs.dtype)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv
    return -torch.min(s1, s2).mean()


def kl_to_ref(new_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """k3-style token KL average: r - log(r) - 1 with r = π_ref / π_new."""
    # ref_lp - new_lp = log(π_ref/π_new); r = exp(ref - new)
    log_r = ref_logprobs - new_logprobs
    r = torch.exp(log_r)
    return (r - log_r - 1.0).mean()


@dataclass
class GRPOStepMetrics:
    loss: float
    pg_loss: float
    kl: float
    mean_reward: float
    reward_std: float
    n_eligible: int
    skipped_tie: bool


def build_labels_tensor(owned: OwnedSequence, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    from .ownership import labels_for_hf

    ids = torch.tensor([owned.token_ids], dtype=torch.long, device=device)
    labels = torch.tensor([labels_for_hf(owned)], dtype=torch.long, device=device)
    return ids, labels
