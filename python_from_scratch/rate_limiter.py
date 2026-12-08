"""Per-user rate limiter. allow(user, now) is True while the user has
made fewer than `limit` requests in the last `window` seconds.

A sliding log keeps every accepted timestamp. A timestamp at or before
now - window is outside the window and is dropped.

limit 2, window 10:
allow("a", 1) -> True
allow("a", 2) -> True
allow("a", 3) -> False
allow("a", 12) -> True   # the hit at t=1 has fallen out
allow("b", 3) -> True    # b has its own log
"""

from collections import deque
class HitLog:
    def __init__(self):
        self.hits = deque()

    def allow(self, now, limit, window):
        while self.hits and self.hits[0] <= now - window:
            self.hits.popleft()
        if len(self.hits) < limit:
            self.hits.append(now)
            return True
        return False


class RateLimiter:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window
        self.users = {}

    def allow(self, user, now):
        log = self.users.get(user)
        if log is None:
            log = HitLog()
            self.users[user] = log
        return log.allow(now, self.limit, self.window)


if __name__ == "__main__":
    limiter = RateLimiter(2, 10)
    print(limiter.allow("a", 1))
    print(limiter.allow("a", 2))
    print(limiter.allow("a", 3))
    print(limiter.allow("a", 12))
    print(limiter.allow("b", 3))
