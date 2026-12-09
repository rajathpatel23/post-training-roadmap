"""Least-frequently-used cache.

get and put both count as a use. When the cache is full, evict the
key with the smallest use count. If several keys share that count,
evict the one that was used least recently.

nodes maps key -> node. Each node stores its own freq.
freqs maps a use count -> a list of the keys at that count.
The list is most-recent at the head, least-recent at the tail.
min_freq is the smallest count that still has a key.

capacity 2:
put(1, 1); put(2, 2); get(1) -> 1
put(3, 3)                 # key 2 is the only one still at freq 1
get(2) -> -1
get(3) -> 3               # 3 moves up; 1 and 3 are both at freq 2
put(4, 4)                 # 1 was used before 3, so 1 goes
get(1) -> -1
get(3) -> 3
get(4) -> 4

Updating a key that is already present replaces the value and counts
as a use. It must not evict that same key.
"""


class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.freq = 1
        self.prev = None
        self.next = None


class FreqList:
    """One use-count. Head is the most recent key at this count."""

    def __init__(self):
        self.head = Node(0, 0)
        self.tail = Node(0, 0)
        self.head.next = self.tail
        self.tail.prev = self.head
        self.size = 0

    def add(self, node):
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
        self.size += 1

    def remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev
        self.size -= 1

    def pop_tail(self):
        node = self.tail.prev
        self.remove(node)
        return node


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.nodes = {}
        self.freqs = {}
        self.min_freq = 0

    def _bump(self, node):
        old = node.freq
        self.freqs[old].remove(node)
        if self.freqs[old].size == 0:
            del self.freqs[old]
            if self.min_freq == old:
                self.min_freq  = old + 1
        node.freq += 1
        if node.freq not in self.freqs:
            self.freqs[node.freq] = FreqList()
        self.freqs[node.freq].add(node)
  
    def get(self, key):
        if key not in self.nodes:
            return -1
        node = self.nodes[key]
        self._bump(node)
        return node.value


    def _evict(self):
        node = self.freqs[self.min_freq].pop_tail()
        if self.freqs[self.min_freq].size == 0:
            del self.freqs[self.min_freq]
            self.min_freq = node.freq + 1
        del self.nodes[node.key]


    def put(self, key, value):
        if self.capacity == 0:
            return
        if key in self.nodes:
            node = self.nodes[key]
            node.value = value
            self._bump(node)
            return
        if len(self.nodes) >= self.capacity:
            self._evict()
        self._add(key, value)

    def _add(self, key, value):
        node = Node(key, value)
        node.freq = 1
        self.nodes[key] = node
        if 1 not in self.freqs:
            self.freqs[1] = FreqList()
        self.freqs[1].add(node)
        self.min_freq = 1

if __name__ == "__main__":
    cache = LFUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    print(cache.get(1))
    cache.put(3, 3)
    print(cache.get(2))
    print(cache.get(3))
    cache.put(4, 4)
    print(cache.get(1))
    print(cache.get(3))
    print(cache.get(4))

    fresh = LFUCache(1)
    fresh.put(1, 1)
    fresh.put(1, 2)
    print(fresh.get(1))
