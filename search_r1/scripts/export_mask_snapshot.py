"""Export span + token window JSON for masking visualizations.

  cd search_r1 && PYTHONPATH=src ../.venv/bin/python scripts/export_mask_snapshot.py
"""

from __future__ import annotations

import json
from pathlib import Path

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.ownership import build_owned_sequence, labels_for_hf, load_tokenizer
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    index = LexicalIndex.from_corpus(Corpus.from_jsonl(root / "data" / "luma_corpus.jsonl"))
    traj = run_rollout(index, ScriptedPolicy.luma_transcript_1())
    tokenizer = load_tokenizer()
    owned = build_owned_sequence(traj, tokenizer)
    labels = labels_for_hf(owned)

    out = {
        "n_tokens": len(owned.tokens),
        "eligible_targets": owned.eligible_target_count(),
        "counts_by_owner": {
            o: sum(1 for t in owned.tokens if t.owner == o)
            for o in ("prompt", "policy", "environment")
        },
        "spans": [
            {
                "i": i,
                "kind": s.kind,
                "owner": s.owner,
                "len": len(s.text),
                "preview": s.text[:96].replace("\n", " "),
            }
            for i, s in enumerate(traj.spans)
        ],
        "token_window_147_185": [
            {
                "i": t.index,
                "token": t.token_str.replace("\n", "\\n"),
                "owner": t.owner,
                "kind": t.kind,
                "loss_target": t.owner == "policy",
                "hf_label": labels[t.index] if t.owner == "policy" else -100,
            }
            for t in owned.tokens
            if 147 <= t.index <= 185
        ],
    }
    path = root / "experiments" / "token_mask" / "mask_snapshot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()