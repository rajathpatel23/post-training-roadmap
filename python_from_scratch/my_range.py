"""Drill 2. range as a class.

MyRange remembers the bounds. It does not remember how far a loop has walked.
Each for-loop gets a new MyRangeIter, and that object holds the cursor.
"""


class MyRange:
    def __init__(self, start, stop):
        self.start = start
        self.stop = stop

    def __iter__(self):
        return MyRangeIter(self.start, self.stop)


class MyRangeIter:
    def __init__(self, start, stop):
        """Initialize the iterator.
        
        Args:
            start: The start of the range.
            stop: The end of the range.

        Returns:
            None
        """
        self.start = start
        self.stop = stop
        self.current = start

    def __next__(self):
        """Get the next item in the range.
        
        Args:
            None
        Returns:
            The next item in the range.
        Raises:
            StopIteration: If the end of the range is reached.
        Example:
            >>> r = MyRange(0, 4)
            >>> next(r)
            0
            >>> next(r)
            1
            >>> next(r)
            2
            >>> next(r)
        """
        if self.current >= self.stop:
            raise StopIteration
        current = self.current
        self.current += 1
        return current


if __name__ == "__main__":
    r = MyRange(0, 4)
    for n in r:
        print(n)
    print("---")
    for n in r:
        print(n)
