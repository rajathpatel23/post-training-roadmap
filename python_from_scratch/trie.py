"""Prefix tree for words built from lowercase letters.

insert adds a word. search is True only for a full word that was
inserted. starts_with is True when some inserted word begins with
that prefix.

A node holds children keyed by character, and a flag that marks the
end of a word. The path a,p,p,l,e with the flag on e is the word
"apple". The same path with no flag on e is only a prefix.

insert("apple")
search("apple") -> True
search("app") -> False
starts_with("app") -> True
insert("app")
search("app") -> True
"""


class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_word = False


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_word = True

    def search(self, word):
        node = self.root
        for char in word:
            if char not in node.children:
                return False
            node = node.children[char]
        return node.is_word

    def starts_with(self, prefix):
        node = self.root
        for char in prefix: 
            if char not in node.children:
                return False
            node = node.children[char]
        return True

if __name__ == "__main__":
    t = Trie()
    t.insert("apple")

    print(t.search("apple"))
    print(t.search("app"))
    print(t.starts_with("app"))
    t.insert("app")
    print(t.search("app"))
