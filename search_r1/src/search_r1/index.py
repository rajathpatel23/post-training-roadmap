"""Inverted index over an immutable Corpus.

token → doc ids

Built once at load time. Exact-overlap scoring still decides the ranking;
the index only narrows candidates to documents that share at least one
normalized query token. Same family as sparse BM25 retrieval, without IDF/TF
weights yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Corpus, Document
from .retrieve import normalize_tokens


@dataclass(frozen=True, slots=True)
class LexicalIndex:
    corpus: Corpus
    postings: dict[str, frozenset[str]]
    doc_tokens: dict[str, frozenset[str]]

    @classmethod
    def from_corpus(cls, corpus: Corpus) -> LexicalIndex:
        postings: dict[str, set[str]] = {}
        doc_tokens: dict[str, frozenset[str]] = {}
        for document in corpus.documents:
            tokens = frozenset(normalize_tokens(document.searchable_text()))
            doc_tokens[document.id] = tokens
            for token in tokens:
                postings.setdefault(token, set()).add(document.id)
        frozen_postings = {
            token: frozenset(doc_ids) for token, doc_ids in postings.items()
        }
        return cls(corpus=corpus, postings=frozen_postings, doc_tokens=doc_tokens)

    def candidate_ids(self, query_tokens: set[str]) -> set[str]:
        """Union of posting lists for the query tokens. Empty if no token hits."""
        ids: set[str] = set()
        for token in query_tokens:
            ids |= self.postings.get(token, frozenset())
        return ids

    def document(self, doc_id: str) -> Document:
        return self.corpus.get(doc_id)
