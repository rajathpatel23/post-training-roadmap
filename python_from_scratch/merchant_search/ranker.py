"""Rank autocomplete candidates.

Intentionally naive: alphabetical only. Extension round is to add
volume, exact-prefix boost, and country filter without blowing latency.
"""

from .models import Merchant

def rank(merchants: list[Merchant], query: str) -> list[Merchant]:
    q = query.lower()
    def sort_key(m: Merchant):
        name = m.name.lower()
        exact = 0 if name == q else 1
        prefix = 0 if name.startswith(q) else 1
        return (exact, prefix, -m.volume_score, name)
    return sorted(merchants, key=sort_key)