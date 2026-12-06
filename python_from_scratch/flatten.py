"""Drill 3, second half. Flatten one level.

[[1, 2], [3], [4, 5]] yields 1, then 2, then 3, then 4, then 5.
A generator function is enough. The cursor is the suspended for-loop.
"""
from collections.abc import Iterable


def flatten(rows):
    """Flatten a list of lists into a single list.
    
    Args:
        rows: A list of lists.
    
    Yields:
        The flattened list.
    """
    for row in rows:
        if isinstance(row, Iterable):
            yield from flatten(row)
        else:
            yield row

if __name__ == "__main__":
    data = [[1, 2], [3], [4, 5]]
    for n in flatten(data):
        print(n)
    print("---")
    for n in flatten(data):
        print(n)

class FlattenIterator:
    def __init__(self, rows):
        self._stack = [iter(rows)]

    def __iter__(self):
        return self
    
    def is_container(self, item):
        return isinstance(item, Iterable) and not isinstance(item, str)

    def __next__(self):
        while self._stack:
            try:
                top = next(self._stack[-1])
            except StopIteration:
                self._stack.pop()
                continue
            if self.is_container(top):
                self._stack.append(iter(top))
            else:
                return top
        raise StopIteration

if __name__ == "__main__":
    data = [[1, 2], [3], [4, 5]]
    for n in FlattenIterator(data):
        print(n)
    print("---")
    for n in FlattenIterator(data):
        print(n)