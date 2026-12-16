"""In-memory prefix index for merchant autocomplete.

BUGS are intentional for the find-bugs round. Do not "clean up" until
you can name each bug out loud.
"""

from .models import Merchant


class TrieNode:
    def __init__(self):
        self.children = {}
        self.merchants = []  # Merchant ids ending here
        self.is_end = False


class PrefixIndex:
    def __init__(self):
        self.root = TrieNode()
        self.by_id = {}

    def add(self, merchant: Merchant) -> None:
        self.by_id[merchant.id] = merchant
        node = self.root
        # BUG 1: indexing raw name; queries are lowercased -> missed matches
        for ch in merchant.name.lower():
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
            # BUG 2: storing the merchant on every prefix node, then
            # also using is_end only at the leaf inconsistently
            node.merchants.append(merchant.id)
        node.is_end = True

    def autocomplete(self, prefix: str, limit: int = 10) -> list[Merchant]:
        node = self.root
        # BUG 3: mutates self.root while walking (same class of bug as Trie)
        for ch in prefix.lower():
            if ch not in node.children:
                return []
            node = node.children[ch]
        return self._collect(node, limit)

    def _collect(self, node: TrieNode, limit: int) -> list[Merchant]:
        out = []
        # BUG 4: only returns merchants on this exact node; does not
        # DFS into children, so prefix "cof" misses "Coffee Shop"
        for mid in node.merchants:
            if mid in self.by_id:
                out.append(self.by_id[mid])
            if len(out) >= limit:
                break
        return out
