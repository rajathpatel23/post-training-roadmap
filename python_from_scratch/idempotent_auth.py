"""Idempotent card authorization.

authorize(key, amount, now) charges amount once for that key.
A retry with the same key returns the original result and does not
charge again. The stored result stays valid while now < expires_at.
At the expiry instant the key is gone, and a later call is a new charge.

ttl 10:
authorize("pay-1", 500, 0) -> ("approved", 500)
authorize("pay-1", 500, 3) -> ("approved", 500)   # retry, same result
authorize("pay-2", 200, 3) -> ("approved", 200)
authorize("pay-1", 500, 10) -> ("approved", 500)  # expired, charged again
"""


class AuthResult:
    def __init__(self, status, amount, expires_at):
        self.status = status
        self.amount = amount
        self.expires_at = expires_at

    def alive(self, now):
        return now < self.expires_at



class IdempotentAuth:
    def __init__(self, ttl):
        self.ttl = ttl
        self.seen = {}
        self.charged = 0

    def authorize(self, key, amount, now):
        if key in self.seen and self.seen[key].alive(now):
            return self.seen[key]
        result = AuthResult("approved", amount, now + self.ttl)
        self.seen[key] = result
        self.charged += amount
        return result


if __name__ == "__main__":
    auth = IdempotentAuth(10)
    print(auth.authorize("pay-1", 500, 0))
    print(auth.authorize("pay-1", 500, 3))
    print(auth.authorize("pay-2", 200, 3))
    print(auth.authorize("pay-1", 500, 10))
    print(auth.charged)
