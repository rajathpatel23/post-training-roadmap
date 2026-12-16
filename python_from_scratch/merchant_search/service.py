from .models import Merchant
from .prefix_index import PrefixIndex
from .ranker import rank


class MerchantSearchService:
    def __init__(self):
        self.index = PrefixIndex()

    def index_merchant(self, merchant: Merchant) -> None:
        self.index.add(merchant)

    def search(self, query: str, limit: int = 10) -> list[Merchant]:
        if not query or not query.strip():
            return []
        hits = self.index.autocomplete(query.strip(), limit=limit * 3)
        ranked = rank(hits, query)
        return ranked[:limit]
