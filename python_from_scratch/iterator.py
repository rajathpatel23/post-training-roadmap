"""Drill 1, part A. chunked as a generator function.

Part B, the class with __next__, comes after this prints the chunks.
Fill in chunked. Leave the class out for now.
"""


def chunked(iterable, n):
    """Chunk an iterable into lists of length n.
    
    Args:
        iterable: The iterable to chunk.
        n: The length of the chunks.

    Yields:
        A generator of lists of length n.
    Raises:
        ValueError: If n is less than 1.

    Example:
        >>> list(chunked([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3))
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10]]
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


class ChunkedIterator:
    """An iterator that chunks an iterable into lists of length n."""
    def __init__(self, iterable, n):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.iterable = iter(iterable)
        self.n = n
    
    def __iter__(self):
        return self

    def __next__(self):
        chunk = []
        # Take n items from the iterable, or return the remaining items if less than n are left.
        # If the iterable is exhausted, return the remaining items.
        for _ in range(self.n):
            try:
                print(f"Taking item from iterable: {next(self.iterable)}")
                chunk.append(next(self.iterable))
            except StopIteration:
                if chunk:
                    return chunk
                raise StopIteration
        return chunk

  
if __name__ == "__main__":
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    for chunk in chunked(data, 3):
        print(chunk)
    groups = ChunkedIterator(data, 3)
    for group in groups:
        print(group)