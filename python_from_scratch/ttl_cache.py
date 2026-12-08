"""Cache whose entries expire.

put(key, value, now) stores the value until now + ttl.
get(key, now) returns the value while now is still before that expiry.
At the expiry instant the value is gone, and the key is removed.

ttl 10:
put("a", 1, 0)
get("a", 9) -> 1
get("a", 10) -> None
put("a", 2, 10)
get("a", 19) -> 2
"""


class Entry:
    def __init__(self, value, expires_at):
        self.value = value
        self.expires_at = expires_at

    def alive(self, now):
        return now < self.expires_at


class TTLCache:
    def __init__(self, ttl):
        self.ttl = ttl
        self.store = {}

    def put(self, key, value, now):
        expires_at = now + self.ttl
        self.store[key] = Entry(value, expires_at)

    def get(self, key, now):
        entry = self.store.get(key)
        if entry is None or not entry.alive(now):
            self.store.pop(key, None)
            return None
        return entry.value

if __name__ == "__main__":
    cache = TTLCache(10)
    cache.put("a", 1, 0)
    print(cache.get("a", 9))
    print(cache.get("a", 10))
    cache.put("a", 2, 10)
    print(cache.get("a", 19))
    print(cache.get("b", 0))
