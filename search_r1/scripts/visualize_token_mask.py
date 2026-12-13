"""Masking report: interactive HTML + matplotlib PDF/PNG.

Outputs in search_r1/experiments/:
  mask_visualization.html  — interactive (open in a browser)
  mask_report.pdf / .png
  mask_zoom_boundary.png

  cd search_r1 && PYTHONPATH=src ../.venv/bin/python scripts/visualize_token_mask.py
"""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.ownership import build_owned_sequence, labels_for_hf, load_tokenizer
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy

OWNER_COLORS = {
    "prompt": "#64748b",
    "policy": "#16a34a",
    "environment": "#ea580c",
}
OWNER_LABEL = {
    "prompt": "prompt — no loss",
    "policy": "policy — loss ON",
    "environment": "environment — context only",
}
OWNER_SHORT = {"prompt": "prompt", "policy": "policy", "environment": "env"}


def load_trajectory_and_owned(root: Path):
    index = LexicalIndex.from_corpus(Corpus.from_jsonl(root / "data" / "luma_corpus.jsonl"))
    traj = run_rollout(index, ScriptedPolicy.luma_transcript_1())
    tokenizer = load_tokenizer()
    owned = build_owned_sequence(traj, tokenizer)
    labels = labels_for_hf(owned)
    return traj, owned, labels


def _span_ranges(traj):
    ranges = []
    cursor = 0
    for span in traj.spans:
        start = cursor
        end = cursor + len(span.text)
        ranges.append((start, end - start, span.owner, span.kind))
        cursor = end
    return ranges, cursor


def draw_token_row(ax, owned, i_start: int, i_end: int, *, show_labels: bool = True):
    """Draw tokens i_start..i_end inclusive as colored blocks with optional text."""
    subset = [t for t in owned.tokens if i_start <= t.index <= i_end]
    if not subset:
        return
    x = 0
    height = 1.0
    for t in subset:
        w = max(0.35, min(1.2, len(t.token_str.replace("Ġ", " ")) * 0.15))
        rect = mpatches.FancyBboxPatch(
            (x, 0),
            w,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=OWNER_COLORS[t.owner],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.add_patch(rect)
        if show_labels:
            label = t.token_str.replace("Ġ", " ").replace("\n", "\\n")[:12]
            ax.text(
                x + w / 2,
                0.5,
                label,
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                rotation=0 if len(label) <= 6 else 55,
            )
        ax.text(
            x + w / 2,
            -0.35,
            str(t.index),
            ha="center",
            va="top",
            fontsize=6,
            color="#334155",
        )
        loss_mark = "Y" if t.owner == "policy" else "·"
        ax.text(
            x + w / 2,
            1.08,
            loss_mark,
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
            color="#166534" if t.owner == "policy" else "#94a3b8",
        )
        x += w + 0.08
    ax.set_xlim(-0.1, x + 0.1)
    ax.set_ylim(-0.55, 1.35)
    ax.axis("off")


def build_report(fig_path: Path, pdf_path: Path, traj, owned) -> None:
    ranges, total_chars = _span_ranges(traj)
    n_policy = sum(1 for t in owned.tokens if t.owner == "policy")
    n_env = sum(1 for t in owned.tokens if t.owner == "environment")
    n_prompt = sum(1 for t in owned.tokens if t.owner == "prompt")

    fig = plt.figure(figsize=(14, 16))
    fig.patch.set_facecolor("white")
    gs = GridSpec(
        5,
        1,
        height_ratios=[0.8, 1.0, 2.2, 2.2, 1.6],
        hspace=0.45,
        top=0.94,
        bottom=0.04,
        left=0.06,
        right=0.96,
    )

    fig.suptitle(
        "Search-R1 token masking — Luma scripted rollout (ownership.py)",
        fontsize=14,
        fontweight="600",
    )

    # --- Panel A: pipeline text ---
    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    pipeline = (
        "1. rollout.py appends Spans (owner = prompt | policy | environment)\n"
        "2. trajectory.text() → one string\n"
        "3. build_owned_sequence: tokenize full string; map char offset → owner\n"
        "4. labels_for_hf: policy → token id; else −100\n"
        "5. SFT (CE) / GRPO (logprobs) only where label ≠ −100\n"
        "\n"
        f"Totals: {len(owned.tokens)} tokens | "
        f"loss targets (policy): {n_policy} | "
        f"prompt: {n_prompt} | environment: {n_env}"
    )
    ax0.text(0, 1, pipeline, va="top", ha="left", fontsize=10, family="monospace", linespacing=1.45)

    # --- Panel B: span timeline ---
    ax1 = fig.add_subplot(gs[1])
    y = 0
    for start, width, owner, kind in ranges:
        ax1.broken_barh(
            [(start, width)],
            (y, 0.75),
            facecolors=OWNER_COLORS[owner],
            edgecolor="white",
            linewidth=0.6,
        )
        if width > 50:
            ax1.text(
                start + width / 2,
                y + 0.38,
                f"{kind}",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
    ax1.set_xlim(0, total_chars)
    ax1.set_ylim(-0.1, 1.0)
    ax1.set_yticks([])
    ax1.set_xlabel("Character index in concatenated transcript")
    ax1.set_title("Span timeline (width = span length; color = owner)", fontsize=11, loc="left")

    # --- Panel C: full token strip ---
    ax2 = fig.add_subplot(gs[2])
    mapping = {"prompt": 0, "policy": 1, "environment": 2}
    nums = [mapping[t.owner] for t in owned.tokens]
    cmap = ListedColormap([OWNER_COLORS["prompt"], OWNER_COLORS["policy"], OWNER_COLORS["environment"]])
    ax2.imshow([nums], aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax2.set_yticks([])
    ax2.set_xlabel("Token index (0 … {})".format(len(owned.tokens) - 1))
    ax2.set_title("Every token — green = trained, orange = retrieved context, gray = prompt", fontsize=11, loc="left")
    ax2.axvline(155.5, color="yellow", linestyle="-", linewidth=2, alpha=0.9)
    ax2.text(156, 0.65, "policy|env", color="yellow", fontsize=9, fontweight="bold")

    # --- Panel D: zoom boundary ---
    ax3 = fig.add_subplot(gs[3])
    draw_token_row(ax3, owned, 144, 165, show_labels=True)
    ax3.set_title(
        "Zoom: tokens 144–165 (</search> → <information>)  ·  top: Y = loss target",
        fontsize=11,
        loc="left",
        pad=12,
    )

    # --- Panel E: zoom answer ---
    ax4 = fig.add_subplot(gs[4])
    draw_token_row(ax4, owned, 255, min(265, len(owned.tokens) - 1), show_labels=True)
    ax4.set_title(
        "Zoom: <answer> region — policy tokens trained; same words in <information> are not",
        fontsize=11,
        loc="left",
        pad=12,
    )

    patches = [
        mpatches.Patch(color=OWNER_COLORS[k], label=OWNER_LABEL[k])
        for k in ("prompt", "policy", "environment")
    ]
    fig.legend(
        handles=patches,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.995),
    )

    fig.savefig(fig_path, dpi=160, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)


def build_boundary_zoom(path: Path, owned) -> None:
    fig, ax = plt.subplots(figsize=(16, 3.5))
    draw_token_row(ax, owned, 140, 188, show_labels=True)
    ax.set_title(
        "Policy vs environment boundary (tokens 140–188)\n"
        "Loss trains policy tags and search query — not <information> body",
        fontsize=12,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "experiments"
    out.mkdir(parents=True, exist_ok=True)

    traj, owned, _labels = load_trajectory_and_owned(root)

    report_png = out / "mask_report.png"
    report_pdf = out / "mask_report.pdf"
    zoom_png = out / "mask_zoom_boundary.png"

    build_report(report_png, report_pdf, traj, owned)
    build_boundary_zoom(zoom_png, owned)

    meta = {
        "n_tokens": len(owned.tokens),
        "policy_loss_targets": sum(1 for t in owned.tokens if t.owner == "policy"),
        "outputs": [report_pdf.name, report_png.name, zoom_png.name],
        "note": "Open mask_report.pdf in Preview or mask_report.png in the editor.",
    }
    (out / "mask_visualization_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    print(f"PDF (recommended): {report_pdf}")
    print(f"PNG report:        {report_png}")
    print(f"PNG zoom:          {zoom_png}")


if __name__ == "__main__":
    main()