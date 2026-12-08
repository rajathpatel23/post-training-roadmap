

class Node:
    def __init__(self, key: int, value: int):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.size = 0
        self.nodes = {}
        self.head = Node(0, 0)
        self.tail = Node(0, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def add_node(self, node: Node):
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
    
    def _remove(self, node: Node):
        prev = node.prev
        next = node.next
        prev.next = next
        next.prev = prev

    def move_to_head(self, node: Node):
        self._remove(node)
        self.add_node(node)


    def get(self, key: int) -> int:
        if key in self.nodes:
            node = self.nodes[key]
            self.move_to_head(node)
            return node.value
        return -1

    def pop_tail(self) -> Node:
        last_node = self.tail.prev
        self._remove(last_node)
        return last_node


    def put(self, key: int, value: int):
        node = self.nodes.get(key, None)
        if not node:
            new_node = Node(key, value)
            self.nodes[key] = new_node
            self.add_node(new_node)
            self.size += 1
            if self.size > self.capacity:
                tail = self.pop_tail()
                del self.nodes[tail.key]
                self.size -= 1
        else:
            node.value = value
            self.move_to_head(node)

if __name__ == "__main__":
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    print(cache.get(1))
    cache.put(3, 3)
    print(cache.get(2))
    cache.put(4, 4)
    print(cache.get(1))
    print(cache.get(3))
    print(cache.get(4))