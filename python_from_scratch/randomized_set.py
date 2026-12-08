"""Set with insert, delete, and get_random. Each is O(1) on average.

values is a dense list. index maps a value to its position in that list.
insert appends and records the position.
delete writes the last value into the removed slot, fixes that value's
index, then pops the end. Popping the middle of the list would slide
every later element.
get_random picks an index. With one value left, it returns that value.

insert(1) -> True
insert(1) -> False
insert(2) -> True
insert(3) -> True
delete(2) -> True
delete(2) -> False
delete(4) -> False
# 1 and 3 remain; every get_random is one of those
"""

import random


class RandomizedSet:
    def __init__(self):
        self.values = []
        self.index = {}

    def insert(self, val):
        if val in self.index:
            return False
        self.values.append(val)
        self.index[val] = len(self.values) - 1
        return True

    def delete(self, val):
        if val not in self.index:
            return False
        idx = self.index[val]
        last = self.values[-1]
        self.values[idx] = last
        self.index[last] = idx
        self.values.pop()
        del self.index[val]
        return True

    def get_random(self):
        return random.choice(self.values)


if __name__ == "__main__":
    s = RandomizedSet()
    print(s.insert(1))
    print(s.insert(1))
    print(s.insert(2))
    print(s.insert(3))
    print(s.delete(2))
    print(s.delete(2))
    print(s.delete(4))
    random.seed(0)
    seen = {s.get_random() for _ in range(20)}
    print(sorted(seen))
