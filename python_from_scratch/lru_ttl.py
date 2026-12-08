"""Cache with a capacity and a time to live.

get(key, now) returns the value while the key is alive.
A key is alive while now < expires_at. put sets expires_at to now + ttl.
get does not extend that expiry. It does mark the key most recently used.

put of a live key replaces the value, sets a new expiry, and marks it
most recently used.

Capacity counts live keys only. Remove expired keys before evicting
a live one. An expired key can be the most recently used key.

capacity 2, ttl 10:

put("a", 1, 0)
get("a", 9) -> 1
get("a", 10) -> None

capacity 2, ttl 100:
put("a", 1, 0); put("b", 2, 0); get("a", 1); put("c", 3, 1)
get("b", 1) -> None
get("a", 1) -> 1
get("c", 1) -> 3

"a" expires at 10 and was used after "b". "b" expires at 15.
put("a", 1, 0); put("b", 2, 5); get("a", 6); put("c", 3, 10)
get("a", 10) -> None
get("b", 10) -> 2
get("c", 10) -> 3
"""


class Node:
    def __init__(self, key, value, expires_at):
        self.key = key
        self.value = value
        self.expires_at = expires_at
        self.prev = None
        self.next = None

    def alive(self, now):
        return now < self.expires_at


class LRUWithTTL:
    def __init__(self, capacity, ttl):
        self.capacity = capacity
        self.ttl = ttl
        self.nodes = {}
        self.head = Node(0, 0, 0)
        self.tail = Node(0, 0, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def add_node(self, node):
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def _remove(self, node):
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev

    def move_to_head(self, node):
        self._remove(node)
        self.add_node(node)

    def pop_tail(self):
        last = self.tail.prev
        self._remove(last)
        return last

    def get(self, key, now):
        node = self.nodes.get(key)
        if node is None or not node.alive(now):
            if node is not None:
                self._remove(node)
                del self.nodes[key]
            return None
        self.move_to_head(node)
        return node.value # not None

    def _drop_expired(self, now):
        dead = [node for node in self.nodes.values() if not node.alive(now)]
        for node in dead:
            self._remove(node)
            del self.nodes[node.key]

    def put(self, key, value, now):
        self._drop_expired(now)
        node = self.nodes.get(key)
        if node is not None:
            node.value = value
            node.expires_at = now + self.ttl
            self.move_to_head(node)
            return
        if len(self.nodes) >= self.capacity:
            tail = self.pop_tail()
            del self.nodes[tail.key]    
        node = Node(key, value, now + self.ttl)
        self.nodes[key] = node
        self.add_node(node)


if __name__ == "__main__":
    cache = LRUWithTTL(2, 10)
    cache.put("a", 1, 0)
    print(cache.get("a", 9))
    print(cache.get("a", 10))

    cache = LRUWithTTL(2, 100)
    cache.put("a", 1, 0)
    cache.put("b", 2, 0)
    cache.get("a", 1)
    cache.put("c", 3, 1)
    print(cache.get("b", 1))
    print(cache.get("a", 1))
    print(cache.get("c", 1))

    cache = LRUWithTTL(2, 10)
    cache.put("a", 1, 0)
    cache.put("b", 2, 5)
    cache.get("a", 6)
    cache.put("c", 3, 10)
    print(cache.get("a", 10))
    print(cache.get("b", 10))
    print(cache.get("c", 10))
