"""Immutable document store for the synthetic search world.

A Document is one passage the retriever can return. A Corpus is a fixed
ordered collection of those passages for one experiment. Nothing here
mutates after construction: retrieval may only read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    title: str
    text: str

    def searchable_text(self) -> str:
        """Title and body together — same idea as Search-R1's contents field."""
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True, slots=True)
class Corpus:
    documents: tuple[Document, ...]

    def __post_init__(self) -> None:
        ids = [doc.id for doc in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError(f"document ids must be unique, got {ids}")

    def __len__(self) -> int:
        return len(self.documents)

    def get(self, doc_id: str) -> Document:
        for doc in self.documents:
            if doc.id == doc_id:
                return doc
        raise KeyError(doc_id)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> Corpus:
        documents: list[Document] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                documents.append(
                    Document(id=row["id"], title=row["title"], text=row["text"])
                )
        return cls(tuple(documents))
