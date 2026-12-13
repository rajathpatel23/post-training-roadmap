from pathlib import Path

from search_r1.corpus import Corpus
from search_r1.index import LexicalIndex
from search_r1.retrieve import retrieve

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "luma_corpus.jsonl"


def _index() -> LexicalIndex:
    return LexicalIndex.from_corpus(Corpus.from_jsonl(CORPUS_PATH))


def test_index_postings_for_shared_entity():
    index = _index()
    assert set(index.postings["mira"]) == {"A", "B"}
    assert set(index.postings["luma"]) == {"A"}
    assert set(index.postings["orin"]) == {"B"}
    assert set(index.postings["city"]) == {"B"}


def test_luma_query_returns_document_a():
    hits = retrieve(_index(), "Luma compass inventor", top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == "A"
    assert hits[0].score == 2  # luma, compass


def test_mira_city_query_returns_document_b():
    # B contains "city"; A does not. Scores: B=3 (mira, vale, city), A=2.
    hits = retrieve(_index(), "Mira Vale city", top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == "B"
    assert hits[0].score == 3


def test_mira_vale_entity_query_prefers_title_page():
    # Both A and B score 2 on content; B wins on title overlap (mira, vale).
    hits = retrieve(_index(), "Mira Vale", top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == "B"
    assert hits[0].score == 2
    assert hits[0].title_score == 2


def test_empty_query_match_returns_empty_list():
    assert retrieve(_index(), "completely unrelated query xyz", top_k=1) == []
