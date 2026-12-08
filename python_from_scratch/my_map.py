"""Drill 3. lazy map.

The source iterable is consumed. LazyMap cannot rebuild it from the function,
so this is the ChunkedIterator cursor, not the MyRange cursor.
"""


class LazyMap:
    def __init__(self, fn, iterable):
        self.fn = fn
        self.iterable = iter(iterable)

    def __iter__(self):
        return self

    def __next__(self):
        return self.fn(next(self.iterable)) 


if __name__ == "__main__":
    mapped = LazyMap(lambda x: x * 10, [1, 2, 3])
    for n in mapped:
        print(n)
    print("---")
    for n in mapped:
        print(n)
