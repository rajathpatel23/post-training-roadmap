"""Limit payment attempts per card inside a trailing window.

allow(card, now) is True when that card has fewer than `limit`
attempts still inside the window. An allowed attempt is recorded.
A rejected attempt is not recorded.

An attempt at timestamp t is still inside the window at time now
when t > now - window.

limit 2, window 10:
allow("card-a", 1) -> True
allow("card-a", 2) -> True
allow("card-a", 3) -> False
allow("card-a", 12) -> True    # the attempt at t=1 has fallen out
allow("card-b", 3) -> True     # card-b has its own history
"""


from collections import deque


class AttemptLog:
    def __init__(self):
        self.times = deque()

    def allow(self, now, limit, window):
        if len(self.times) >= limit and self.times[0] > now - window:
            return False
        return self._trim(now, limit, window)


    def _trim(self, now, limit, window):
        while self.times and self.times[0] <= now - window:
            self.times.popleft()
        self.times.append(now)
        return len(self.times) <= limit

class CardVelocity:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window
        self.cards = {}

    def allow(self, card, now):
        if card not in self.cards:
            self.cards[card] = AttemptLog()
        return self.cards[card].allow(now, self.limit, self.window)


if __name__ == "__main__":
    velocity = CardVelocity(2, 10)
    print(velocity.allow("card-a", 1))
    print(velocity.allow("card-a", 2))
    print(velocity.allow("card-a", 3))
    print(velocity.allow("card-a", 12))
    print(velocity.allow("card-b", 3))
