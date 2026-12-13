"""Policy interface shared by scripted and model policies."""

from __future__ import annotations

from typing import Protocol


class Policy(Protocol):
    def act(self, transcript_text: str) -> str:
        """Return the next policy action text given the full transcript so far."""
