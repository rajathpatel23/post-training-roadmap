"""Dictionary that supports a '.' wildcard in search.

add_word inserts a lowercase word.
search returns True when the word is in the dictionary.
'.' matches any single letter. "a.c" matches "abc" and "adc",
not "ac" and not "abcc".

add_word("bad"); add_word("dad"); add_word("mad")
search("pad") -> False
search("bad") -> True
search(".ad") -> True
search("b..") -> True
"""


class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_word = False


class WordDictionary:
    def __init__(self):
        self.root = TrieNode()

    def add_word(self, word):
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_word = True

    def dfs(self, node, word):
        if len(word) == 0:
            return node.is_word
        if word[0] == ".":
            for child in node.children.values():
                if self.dfs(child, word[1:]):
                    return True
        elif word[0] in node.children:
            return self.dfs(node.children[word[0]], word[1:])
        return False

    def search(self, word):
        return self.dfs(self.root, word)


if __name__ == "__main__":
    d = WordDictionary()
    d.add_word("bad")
    d.add_word("dad")
    d.add_word("mad")
    print(d.search("pad"))
    print(d.search("bad"))
    print(d.search(".ad"))
    print(d.search("b.."))
