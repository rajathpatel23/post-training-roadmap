"""Hits inside a trailing window.

hit(timestamp) records one event. Several hits may share a timestamp.
count(now) is the number of hits with timestamp > now - window.

window 10:
hit(1), hit(1), hit(2)
count(2) -> 3
count(11) -> 1   # both hits at t=1 have fallen out
count(12) -> 0   # the hit at t=2 has fallen out
"""

from collections import deque
class HitCounter:
    def __init__(self, window):
        self.window = window
        self.buckets = deque()
        self.total = 0

    def hit(self, timestamp):
        if self.buckets and self.buckets[-1][0] == timestamp:
            ts, count = self.buckets.pop()
            self.buckets.append((ts, count + 1))
        else:
            self.buckets.append((timestamp, 1))
        self.total += 1

    def count(self, now):
        while self.buckets and self.buckets[0][0] <= now - self.window:
            ts, count = self.buckets.popleft()
            self.total -= count
        return self.total


if __name__ == "__main__":
    counter = HitCounter(10)
    counter.hit(1)
    counter.hit(1)
    counter.hit(2)
    print(counter.count(2))
    print(counter.count(11))
    print(counter.count(12))
