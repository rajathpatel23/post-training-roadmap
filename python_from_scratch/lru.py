"""LRU cache.

get and put are both O(1).
Capacity 2: put 1, put 2, get 1, put 3.
Key 2 is the one evicted, because get 1 made key 1 recent.
A missing key returns -1.
"""


class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.cache = {}
        self.size = 0
        self.head = Node(0, 0)
        self.tail = Node(0, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def add_node(self, node):
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
        self.size += 1

    def remove_node(self, node):
        prev = node.prev
        next = node.next
        prev.next = next
        next.prev = prev
        self.size -= 1
    
    def move_to_head(self, node):
        self.remove_node(node)
        self.add_node(node)


    def pop_tail(self):
        node = self.tail.prev
        self.remove_node(node)
        return node


    def get(self, key):
        node = self.cache.get(key)
        if node is None:
            return -1
        self.move_to_head(node)
        return node.value
        

    def put(self, key, value):
        node = self.cache.get(key)
        if node is None:
            node = Node(key, value)
            self.cache[key] = node
            self.add_node(node)
        else:
            node.value = value
            self.move_to_head(node)
        if self.size > self.capacity:
            tail = self.pop_tail()
            del self.cache[tail.key]
            self.size -= 1
        


if __name__ == "__main__":
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    print(cache.get(1))
    cache.put(3, 3)
    print(cache.get(2))
    print(cache.get(3))
