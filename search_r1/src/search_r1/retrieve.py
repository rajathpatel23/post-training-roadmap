"""Deterministic lexical retrieval over a LexicalIndex.

Score = number of distinct normalized query tokens that also appear in the
document (title+body). Candidates come from the inverted index.

When content scores tie, prefer the document whose *title* overlaps the query
more. That makes entity-name queries (e.g. "Mira Vale") return the entity page
instead of another doc that merely mentions the name. Remaining ties break by
document id ascending. Returns [] when nothing scores above zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .index import LexicalIndex

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class Hit:
    """Structured retrieval result. score is for ranking/debug, not for the
    model-facing <information> text we will render later."""

    doc_id: str
    title: str
    text: str
    score: int
    title_score: int = 0


def normalize_tokens(text: str) -> set[str]:
    """Lowercase and keep alphanumeric runs. Punctuation becomes separators."""
    return set(_TOKEN_RE.findall(text.lower()))


def score_tokens(query_tokens: set[str], doc_tokens: frozenset[str] | set[str]) -> int:
    if not query_tokens:
        return 0
    return len(query_tokens & doc_tokens)


def retrieve(index: LexicalIndex, query: str, top_k: int = 1) -> list[Hit]:
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    query_tokens = normalize_tokens(query)
    if not query_tokens:
        return []

    # (content_score, title_score, doc_id)
    scored: list[tuple[int, int, str]] = []
    for doc_id in index.candidate_ids(query_tokens):
        content_score = score_tokens(query_tokens, index.doc_tokens[doc_id])
        if content_score <= 0:
            continue
        title_tokens = normalize_tokens(index.document(doc_id).title)
        title_score = score_tokens(query_tokens, title_tokens)
        scored.append((content_score, title_score, doc_id))

    # Higher content overlap, then higher title overlap, then stable id order.
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

    hits: list[Hit] = []
    for content_score, title_score, doc_id in scored[:top_k]:
        document = index.document(doc_id)
        hits.append(
            Hit(
                doc_id=document.id,
                title=document.title,
                text=document.text,
                score=content_score,
                title_score=title_score,
            )
        )
    return hits


def _demo() -> None:
    from pathlib import Path

    from .corpus import Corpus
    from .index import LexicalIndex

    corpus_path = Path(__file__).resolve().parents[2] / "data" / "luma_corpus.jsonl"
    corpus = Corpus.from_jsonl(corpus_path)
    index = LexicalIndex.from_corpus(corpus)

    print("postings for mira:", sorted(index.postings.get("mira", ())))
    print("postings for vale:", sorted(index.postings.get("vale", ())))
    print("postings for city:", sorted(index.postings.get("city", ())))
    print()

    queries = [
        "Luma compass inventor",
        "Mira Vale",
        "Mira Vale city",
        "completely unrelated query xyz",
    ]
    for query in queries:
        hits = retrieve(index, query, top_k=1)
        print(f"query: {query!r}")
        if not hits:
            print("  hits: []")
        else:
            for hit in hits:
                print(
                    f"  hit: id={hit.doc_id!r} score={hit.score} "
                    f"title_score={hit.title_score} "
                    f"title={hit.title!r} text={hit.text!r}"
                )
        print()


if __name__ == "__main__":
    _demo()
