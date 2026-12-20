"""Masking report: interactive HTML + matplotlib PDF/PNG.

Outputs in search_r1/experiments/token_mask/:
  mask_visualization.html  — interactive (open in a browser)
  mask_report.pdf / .png
  mask_zoom_boundary.png

  cd search_r1 && PYTHONPATH=src ../.venv/bin/python scripts/visualize_token_mask.py
"""

from __future__ import annotations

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


def _display_token(raw: str) -> str:
    return raw.replace("Ġ", " ").replace("Ċ", "⏎").replace("\n", "⏎")


def write_html(path: Path, traj, owned, labels) -> None:
    ranges, total_chars = _span_ranges(traj)
    spans = []
    for i, (start, width, owner, kind) in enumerate(ranges):
        spans.append(
            {
                "i": i,
                "kind": kind,
                "owner": owner,
                "start": start,
                "end": start + width,
                "width": width,
                "pctStart": 100.0 * start / total_chars,
                "pctWidth": 100.0 * width / total_chars,
            }
        )
    tokens = []
    first_env = None
    for t in owned.tokens:
        if first_env is None and t.owner == "environment":
            first_env = t.index
        tokens.append(
            {
                "i": t.index,
                "disp": _display_token(t.token_str),
                "owner": t.owner,
                "kind": t.kind,
                "loss": t.owner == "policy",
                "label": int(labels[t.index]) if t.owner == "policy" else -100,
                "cs": t.char_start,
                "ce": t.char_end,
            }
        )
    payload = {
        "n": len(tokens),
        "nPolicy": sum(1 for t in tokens if t["loss"]),
        "nPrompt": sum(1 for t in tokens if t["owner"] == "prompt"),
        "nEnv": sum(1 for t in tokens if t["owner"] == "environment"),
        "firstEnv": first_env,
        "spans": spans,
        "tokens": tokens,
        "colors": OWNER_COLORS,
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Search-R1 masking</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #64748b;
    --line: #e2e8f0;
    --prompt: {OWNER_COLORS["prompt"]};
    --policy: {OWNER_COLORS["policy"]};
    --env: {OWNER_COLORS["environment"]};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.45;
  }}
  header {{
    padding: 20px 24px 12px; border-bottom: 1px solid var(--line); background: var(--card);
    position: sticky; top: 0; z-index: 5;
  }}
  h1 {{ margin: 0 0 4px; font-size: 1.25rem; font-weight: 650; }}
  .sub {{ color: var(--muted); font-size: 0.88rem; margin: 0; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 20px 24px 80px; }}
  .stats {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 14px 0 18px; }}
  .stat {{
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 14px; min-width: 120px;
  }}
  .stat b {{ display: block; font-size: 1.15rem; }}
  .stat span {{ color: var(--muted); font-size: 0.75rem; }}
  .legend {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 16px; font-size: 0.85rem; }}
  .swatch {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; margin-right: 6px; vertical-align: -1px; }}
  h2 {{ font-size: 0.95rem; margin: 22px 0 8px; }}
  .hint {{ color: var(--muted); font-size: 0.8rem; margin: 0 0 8px; }}
  .timeline {{
    position: relative; height: 56px; background: #eef2f7; border-radius: 8px;
    overflow: hidden; border: 1px solid var(--line);
  }}
  .sbar {{
    position: absolute; top: 0; bottom: 0; cursor: pointer;
    border-right: 1px solid rgba(255,255,255,0.45);
  }}
  .sbar:hover {{ filter: brightness(1.08); }}
  .sbar .slabel {{
    position: absolute; left: 6px; right: 6px; bottom: 6px;
    color: #fff; font-size: 10px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    text-shadow: 0 1px 2px rgba(0,0,0,0.4);
    pointer-events: none;
  }}
  .toolbar {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0; }}
  button {{
    border: 1px solid var(--line); background: var(--card); color: var(--ink);
    border-radius: 8px; padding: 6px 10px; font-size: 0.8rem; cursor: pointer;
  }}
  button.active, button:hover {{ border-color: #94a3b8; background: #f1f5f9; }}
  .strip {{
    display: flex; flex-wrap: wrap; gap: 3px; padding: 10px;
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  }}
  .tok {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; line-height: 1.2; color: #fff;
    padding: 4px 5px; border-radius: 4px; cursor: pointer;
    max-width: 140px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    border: 2px solid transparent;
  }}
  .tok:hover {{ border-color: #0f172a; }}
  .tok.selected {{ border-color: #0f172a; outline: 2px solid #0f172a; outline-offset: 1px; }}
  .tok.hidden {{ display: none; }}
  .detail {{
    margin-top: 12px; background: var(--card); border: 1px solid var(--line);
    border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; min-height: 72px;
  }}
  .detail code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }}
  #tip {{
    position: fixed; pointer-events: none; z-index: 20;
    background: #0f172a; color: #f8fafc; font-size: 12px;
    padding: 8px 10px; border-radius: 8px; max-width: 320px;
    display: none; box-shadow: 0 10px 30px rgba(15,23,42,0.25);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; background: var(--card); }}
  th, td {{ border-bottom: 1px solid var(--line); padding: 7px 8px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .pipe {{
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 12px 14px; font-family: ui-monospace, Menlo, monospace; font-size: 0.78rem;
    white-space: pre-wrap; color: #334155;
  }}
</style>
</head>
<body>
<header>
  <h1>Search-R1 token masking</h1>
  <p class="sub">Luma scripted rollout · hover a token for details · click to pin · filter by owner</p>
</header>
<main>
  <div class="stats" id="stats"></div>
  <div class="legend">
    <span><span class="swatch" style="background:var(--prompt)"></span>prompt (no loss)</span>
    <span><span class="swatch" style="background:var(--policy)"></span>policy (loss on)</span>
    <span><span class="swatch" style="background:var(--env)"></span>environment (context only)</span>
  </div>

  <h2>Pipeline</h2>
  <div class="pipe">rollout appends Spans (owner on each row)
→ concat trajectory.text()
→ tokenize full string once (char offset → owner)
→ labels: policy = token id, else −100
→ SFT / GRPO only train where label ≠ −100</div>

  <h2>1. Spans (character width)</h2>
  <p class="hint">Click a bar to show only that span’s tokens. Click again to show all.</p>
  <div class="timeline" id="timeline"></div>
  <table id="spanTable"></table>

  <h2>2. Tokens</h2>
  <p class="hint">Green tokens are trained. Orange is retrieved &lt;information&gt;. Gray is the prompt.</p>
  <div class="toolbar">
    <button data-filter="all" class="active">all</button>
    <button data-filter="policy">policy only</button>
    <button data-filter="environment">environment only</button>
    <button data-filter="prompt">prompt only</button>
    <button id="jumpEnv">jump to first information</button>
  </div>
  <div class="strip" id="strip"></div>
  <div class="detail" id="detail">Click a token.</div>
</main>
<div id="tip"></div>
<script type="application/json" id="data">{data_json}</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const colors = D.colors;
const $ = (id) => document.getElementById(id);
const tip = $("tip");
let filter = "all";
let spanFilter = null;
let selected = null;

$("stats").innerHTML = [
  ["tokens", D.n],
  ["loss targets", D.nPolicy],
  ["prompt", D.nPrompt],
  ["environment", D.nEnv],
].map(([k,v]) => `<div class="stat"><b>${{v}}</b><span>${{k}}</span></div>`).join("");

const tl = $("timeline");
D.spans.forEach(s => {{
  const el = document.createElement("div");
  el.className = "sbar";
  el.style.left = s.pctStart + "%";
  el.style.width = Math.max(s.pctWidth, 0.4) + "%";
  el.style.background = colors[s.owner];
  el.title = `span ${{s.i}} ${{s.kind}} (${{s.owner}}) chars ${{s.start}}–${{s.end}}`;
  const lab = document.createElement("div");
  lab.className = "slabel";
  lab.textContent = s.kind.replace("_"," ");
  el.appendChild(lab);
  el.addEventListener("click", () => {{
    spanFilter = spanFilter === s.i ? null : s.i;
    renderTokens();
  }});
  tl.appendChild(el);
}});

$("spanTable").innerHTML = "<tr><th>#</th><th>kind</th><th>owner</th><th>chars</th><th>loss?</th></tr>" +
  D.spans.map(s => `<tr>
    <td>${{s.i}}</td><td>${{s.kind}}</td><td>${{s.owner}}</td>
    <td>${{s.start}}–${{s.end}}</td>
    <td>${{s.owner === "policy" ? "yes" : "no"}}</td>
  </tr>`).join("");

function showTip(e, html) {{
  tip.style.display = "block";
  tip.innerHTML = html;
  const pad = 12;
  let x = e.clientX + pad, y = e.clientY + pad;
  const r = tip.getBoundingClientRect();
  if (x + r.width > window.innerWidth - 8) x = e.clientX - r.width - pad;
  if (y + r.height > window.innerHeight - 8) y = e.clientY - r.height - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}}

function renderTokens() {{
  const strip = $("strip");
  strip.innerHTML = "";
  D.tokens.forEach(t => {{
    if (filter !== "all" && t.owner !== filter) return;
    if (spanFilter !== null) {{
      const sp = D.spans[spanFilter];
      if (!(t.cs >= sp.start && t.cs < sp.end)) return;
    }}
    const el = document.createElement("span");
    el.className = "tok" + (selected === t.i ? " selected" : "");
    el.id = "t" + t.i;
    el.style.background = colors[t.owner];
    el.textContent = t.disp || "∅";
    const html = `<b>i=${{t.i}}</b><br>${{escapeHtml(t.disp)}}<br>owner=${{t.owner}} · ${{t.kind}}<br>loss=${{t.loss ? "YES" : "no"}} · label=${{t.label}}<br>chars [${{t.cs}},${{t.ce}})`;
    el.addEventListener("mousemove", e => showTip(e, html));
    el.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
    el.addEventListener("click", () => {{
      selected = t.i;
      $("detail").innerHTML = html;
      renderTokens();
      document.getElementById("t"+t.i)?.scrollIntoView({{block:"nearest"}});
    }});
    strip.appendChild(el);
  }});
}}

function escapeHtml(s) {{
  return String(s).replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}}[c]));
}}

document.querySelectorAll("[data-filter]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    filter = btn.dataset.filter;
    document.querySelectorAll("[data-filter]").forEach(b => b.classList.toggle("active", b === btn));
    spanFilter = null;
    renderTokens();
  }});
}});
$("jumpEnv").addEventListener("click", () => {{
  filter = "all";
  spanFilter = null;
  document.querySelectorAll("[data-filter]").forEach(b => b.classList.toggle("active", b.dataset.filter === "all"));
  renderTokens();
  const el = document.getElementById("t" + D.firstEnv);
  if (el) {{
    selected = D.firstEnv;
    el.click();
    el.scrollIntoView({{behavior:"smooth", block:"center"}});
  }}
}});

renderTokens();
</script>
</body>
</html>
"""
    # The f-string doubled braces for JS. data_json must not be doubled.
    page = page.replace("{data_json}", data_json) if "{data_json}" in page else page
    path.write_text(page, encoding="utf-8")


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
    out = root / "experiments" / "token_mask"
    out.mkdir(parents=True, exist_ok=True)

    traj, owned, labels = load_trajectory_and_owned(root)

    html_path = out / "mask_visualization.html"
    report_png = out / "mask_report.png"
    report_pdf = out / "mask_report.pdf"
    zoom_png = out / "mask_zoom_boundary.png"

    write_html(html_path, traj, owned, labels)
    build_report(report_png, report_pdf, traj, owned)
    build_boundary_zoom(zoom_png, owned)

    meta = {
        "n_tokens": len(owned.tokens),
        "policy_loss_targets": sum(1 for t in owned.tokens if t.owner == "policy"),
        "outputs": [html_path.name, report_pdf.name, report_png.name, zoom_png.name],
        "note": "Open mask_visualization.html in a browser.",
    }
    (out / "mask_visualization_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    print(f"HTML: {html_path}")
    print(f"PDF:  {report_pdf}")
    print(f"PNG:  {report_png}")
    print(f"zoom: {zoom_png}")


if __name__ == "__main__":
    main()