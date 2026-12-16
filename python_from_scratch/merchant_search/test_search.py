from .models import Merchant
from .service import MerchantSearchService


def build_service():
    svc = MerchantSearchService()
    merchants = [
        Merchant("1", "Coffee Shop", "NL", 0.9),
        Merchant("2", "Coffee Roasters", "NL", 0.4),
        Merchant("3", "Cafe Central", "BE", 0.7),
        Merchant("4", "Book Store", "NL", 0.2),
    ]
    for m in merchants:
        svc.index_merchant(m)
    return svc


def test_ranker():
    svc = build_service()
    merchants = svc.search("cof")
    assert merchants == [
        Merchant("1", "Coffee Shop", "NL", 0.9),
        Merchant("2", "Coffee Roasters", "NL", 0.4),
    ]

def test_prefix_coffee_returns_coffee_merchants():
    svc = build_service()
    names = [m.name for m in svc.search("cof")]
    assert "Coffee Shop" in names
    assert "Coffee Roasters" in names


def test_search_is_case_insensitive():
    svc = build_service()
    lower = [m.id for m in svc.search("coffee")]
    upper = [m.id for m in svc.search("COFFEE")]
    assert lower == upper
    assert lower  # not empty


def test_second_query_still_works():
    """If autocomplete mutates the trie root, the second call breaks."""
    svc = build_service()
    first = svc.search("cof")
    second = svc.search("cof")
    assert first
    assert second


def test_empty_query():
    svc = build_service()
    assert svc.search("") == []
    assert svc.search("   ") == []
