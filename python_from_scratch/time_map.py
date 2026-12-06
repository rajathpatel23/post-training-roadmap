"""Time-series key-value map.

set(key, value, timestamp) stores a value at a time.
get(key, timestamp) returns the value with the greatest stored time
that is still <= timestamp. No earlier value means "".

Timestamps for one key arrive in increasing order, so each key's
history can stay sorted by appending.
"""

class TimeSeries:
    def __init__(self):
        self._points = []

    def add(self, timestamp, value):
        self._points.append((timestamp, value))

    def get(self, timestamp):
        left, right = 0, len(self._points) - 1
        while left < right:
            mid = (left + right) // 2
            if self._points[mid][0] <= timestamp:
                left = mid
            else:
                right = mid - 1
        return self._points[left][1]

class TimeMap:
    def __init__(self):
        self.store = {}

    def set(self, key, value, timestamp):
        if key not in self.store:
            self.store[key] = []
        self.store[key].append((timestamp, value))

    def get(self, key, timestamp):
        pairs = self.store.get(key, [])
        if not pairs:
            return None
        left, right = 0, len(pairs) - 1
        while left < right:
            mid = (left + right) // 2
            if pairs[mid][0] <= timestamp:
                left = mid
            else:
                right = mid - 1
        return pairs[left][1]


if __name__ == "__main__":
    store = TimeMap()
    store.set("a", "one", 1)
    store.set("a", "two", 4)
    print(store.get("a", 1))
    print(store.get("a", 3))
    print(store.get("a", 4))
    print(store.get("a", 0))
