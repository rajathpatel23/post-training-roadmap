"""Structured trajectory spans with ownership labels.

Text is what gets concatenated into the rollout string. owner is what the
loss mask will later use: policy tokens are trainable, environment and
prompt tokens are context only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Owner = Literal["prompt", "policy", "environment"]
Kind = Literal[
    "prompt",
    "policy_action",
    "information",
    "rethink",
    "budget_exhausted",
]


@dataclass(frozen=True, slots=True)
class Span:
    kind: Kind
    owner: Owner
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    spans: list[Span] = field(default_factory=list)
    terminated: bool = False
    termination_reason: str | None = None

    def append(self, span: Span) -> None:
        self.spans.append(span)

    def text(self) -> str:
        return "".join(span.text for span in self.spans)

    def policy_text(self) -> str:
        return "".join(span.text for span in self.spans if span.owner == "policy")

    def to_dict(self) -> dict[str, Any]:
        return {
            "terminated": self.terminated,
            "termination_reason": self.termination_reason,
            "full_text": self.text(),
            "spans": [asdict(span) for span in self.spans],
        }

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")
