"""Plot SFT and GRPO training curves from experiments/*/train_meta.json.

  cd search_r1 && ../.venv/bin/python scripts/plot_training_curves.py
  ../.venv/bin/python scripts/plot_training_curves.py --out experiments/training_curves.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft-meta",
        default="experiments/sft_warmstart/train_meta.json",
    )
    parser.add_argument(
        "--grpo-meta",
        default="experiments/grpo/train_meta.json",
    )
    parser.add_argument(
        "--out",
        default="experiments/training_curves.png",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    sft_path = root / args.sft_meta
    grpo_path = root / args.grpo_meta
    out_path = root / args.out

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("Search-R1 lab training (from train_meta.json)", fontsize=13)

    # --- SFT: cross-entropy on scripted demos ---
    ax = axes[0, 0]
    if sft_path.is_file():
        sft = load_json(sft_path)
        hist = sft["history"]
        steps = [r["step"] for r in hist]
        loss = [r["loss"] for r in hist]
        ax.plot(steps, loss, marker="o", markersize=4, color="#2563eb")
        ax.set_title("SFT — CE loss (policy tokens only)")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("loss")
        ax.grid(True, alpha=0.3)
        ax.annotate(
            "Text: fixed scripted demos,\nnot model-generated",
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            va="top",
            fontsize=8,
            color="#444",
        )
    else:
        ax.text(0.5, 0.5, f"missing {sft_path.name}", ha="center", va="center")

    # --- GRPO: total / pg / kl ---
    ax_pg = axes[0, 1]
    ax_r = axes[1, 0]
    ax_skip = axes[1, 1]

    if grpo_path.is_file():
        grpo = load_json(grpo_path)
        hist = grpo["history"]
        updated = [r for r in hist if not r.get("skipped_tie")]
        skipped = [r for r in hist if r.get("skipped_tie")]

        for r in hist:
            r["_x"] = r["step"]

        ax_pg.axhline(0, color="#ccc", lw=0.8)
        if updated:
            ax_pg.plot(
                [r["step"] for r in updated],
                [r["loss"] for r in updated],
                "o-",
                label="total loss",
                color="#059669",
                markersize=5,
            )
            ax_pg.plot(
                [r["step"] for r in updated],
                [r["pg_loss"] for r in updated],
                "s--",
                label="pg (policy gradient)",
                color="#0d9488",
                markersize=4,
            )
            ax_pg.plot(
                [r["step"] for r in updated],
                [r["kl"] for r in updated],
                "^:",
                label="KL to SFT ref",
                color="#f59e0b",
                markersize=4,
            )
        for r in skipped:
            ax_pg.axvline(r["step"], color="#fca5a5", alpha=0.6, lw=2)
        ax_pg.set_title("GRPO — loss on update steps (red = skipped tie)")
        ax_pg.set_xlabel("GRPO step")
        ax_pg.legend(fontsize=8)
        ax_pg.grid(True, alpha=0.3)

        ax_r.plot(
            [r["step"] for r in hist],
            [r["mean_reward"] for r in hist],
            "o-",
            color="#7c3aed",
            markersize=5,
        )
        ax_r.set_ylim(-0.05, 1.05)
        ax_r.set_title("GRPO — mean reward per step (all G rollouts)")
        ax_r.set_xlabel("GRPO step")
        ax_r.set_ylabel("mean reward")
        ax_r.grid(True, alpha=0.3)

        n_skip = len(skipped)
        n_up = len(updated)
        ax_skip.bar(
            ["updated", "skipped (tie)"],
            [n_up, n_skip],
            color=["#059669", "#f87171"],
        )
        ax_skip.set_title("GRPO — how often groups had contrast")
        ax_skip.set_ylabel("count of steps")
        for i, v in enumerate([n_up, n_skip]):
            ax_skip.text(i, v + 0.2, str(v), ha="center", fontsize=10)

        fig.text(
            0.5,
            0.02,
            "GRPO text: model-generated rollouts each step (full trajectories not saved in meta; see terminal or --save-rollouts)",
            ha="center",
            fontsize=8,
            color="#555",
        )
    else:
        ax_pg.text(0.5, 0.5, f"missing {grpo_path.name}", ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()