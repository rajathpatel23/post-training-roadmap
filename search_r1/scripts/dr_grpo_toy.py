"""Toy search agent: does GRPO's per-sequence length normalisation tolerate over-searching?

No language model. At each turn the policy picks <search> or <answer>:
  - answering after >= 2 searches is right with prob P_RIGHT_INFORMED (two-hop question)
  - answering earlier is a guess, right with prob P_RIGHT_GUESS
  - searching on the last turn exhausts the budget: no answer, reward 0
Only the first token of a turn is a decision; the rest of the turn is filler that adds
length but no gradient, as in a real rollout. Training goes through the real
`group_advantages` and `clipped_surrogate`, so the only difference between modes is
the advantage scaling and the loss denominator.

  PYTHONPATH=src python scripts/dr_grpo_toy.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from search_r1.grpo import clipped_surrogate, group_advantages

SEARCH_TOKENS = 40
ANSWER_TOKENS = 10
P_RIGHT_INFORMED = 0.9
P_RIGHT_GUESS = 0.1


def sample_rollout(logits: torch.Tensor, max_actions: int, gen: torch.Generator):
    """Return (decision logprobs, n_tokens, reward, searches, exhausted)."""
    logps = []
    n_tokens = 0
    for searches in range(max_actions):
        p_answer = torch.sigmoid(logits[searches])
        answer = bool(torch.rand((), generator=gen) < p_answer.detach())
        logps.append(torch.log(p_answer if answer else 1 - p_answer))
        if answer:
            n_tokens += ANSWER_TOKENS
            p_right = P_RIGHT_INFORMED if searches >= 2 else P_RIGHT_GUESS
            right = bool(torch.rand((), generator=gen) < p_right)
            return torch.stack(logps), n_tokens, float(right), searches, False
        n_tokens += SEARCH_TOKENS
    return torch.stack(logps), n_tokens, 0.0, max_actions, True


def train(mode: str, seed: int, steps: int, group_size: int, max_actions: int, lr: float):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.zeros(max_actions, requires_grad=True)  # logit of answering, by searches done
    opt = torch.optim.Adam([logits], lr=lr)
    norm_len = max_actions * SEARCH_TOKENS if mode == "dr_grpo" else None
    curve = []
    for _ in range(steps):
        group = [sample_rollout(logits, max_actions, gen) for _ in range(group_size)]
        rewards = [g[2] for g in group]
        curve.append({
            "accuracy": sum(rewards) / group_size,
            "exhausted": sum(g[4] for g in group) / group_size,
            "searches": sum(g[3] for g in group) / group_size,
            "tokens": sum(g[1] for g in group) / group_size,
        })
        if max(rewards) == min(rewards):
            continue
        adv = group_advantages(rewards, scale_by_std=(mode == "grpo"))
        terms = []
        for (decision_lp, n_tokens, *_), a in zip(group, adv):
            # Filler tokens: logprob 0 (deterministic), no gradient, but they count in the length.
            filler = torch.zeros(n_tokens - len(decision_lp))
            new_lp = torch.cat([decision_lp, filler])
            terms.append(clipped_surrogate(new_lp, new_lp.detach(), a, 0.2, norm_len=norm_len))
        opt.zero_grad()
        torch.stack(terms).mean().backward()
        opt.step()
    return curve


def smooth_mean(curves: list[list[dict]], key: str, window: int) -> list[float]:
    per_step = [sum(c[t][key] for c in curves) / len(curves) for t in range(len(curves[0]))]
    out = []
    for t in range(len(per_step)):
        lo = max(0, t - window + 1)
        out.append(sum(per_step[lo : t + 1]) / (t + 1 - lo))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-actions", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--out", default="experiments/dr_grpo_toy")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for mode in ("grpo", "dr_grpo"):
        curves = [
            train(mode, seed, args.steps, args.group_size, args.max_actions, args.lr)
            for seed in range(args.seeds)
        ]
        results[mode] = {k: smooth_mean(curves, k, 20) for k in ("accuracy", "exhausted", "searches", "tokens")}

    (out / "curves.json").write_text(json.dumps({"config": vars(args), "results": results}, indent=1) + "\n")
    for mode, r in results.items():
        print(
            f"{mode:8s} final (last-20 avg): accuracy={r['accuracy'][-1]:.2f} "
            f"exhausted={r['exhausted'][-1]:.2f} searches={r['searches'][-1]:.2f} tokens={r['tokens'][-1]:.0f}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title in zip(
        axes,
        ("accuracy", "exhausted", "searches"),
        ("Accuracy", "Ran out of turns (rate)", "Searches per rollout"),
    ):
        for mode, color in (("grpo", "#999999"), ("dr_grpo", "#274E13")):
            ax.plot(results[mode][key], color=color, label="GRPO" if mode == "grpo" else "Dr. GRPO")
        ax.set_title(title)
        ax.set_xlabel("training step")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"Toy search agent, {args.seeds} seeds, group of {args.group_size}, {args.max_actions} turns")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    print(f"wrote {out / 'curves.png'}")


if __name__ == "__main__":
    main()
