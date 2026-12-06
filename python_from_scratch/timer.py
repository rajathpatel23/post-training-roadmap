"""Drill 4, part A. A timer as a class.

with Timer() as clock: runs __enter__, then the body, then __exit__.
__exit__ runs when the body finishes and also when the body raises.
"""

import time
from contextlib import contextmanager
from types import SimpleNamespace

class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.start
        return False


@contextmanager
def timed():
    """Same timer. Code before yield is __enter__. Code in finally is __exit__."""
    start = time.perf_counter()
    clock = SimpleNamespace(elapsed=0)
    try:
        yield clock
    finally:
        clock.elapsed = time.perf_counter() - start


if __name__ == "__main__":
    try:
        with timed() as clock:
            raise ValueError("boom")
    except ValueError:
        print("still measured", clock.elapsed)
