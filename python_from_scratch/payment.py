"""One payment moves through authorize, capture, and refund.

authorize(amount) holds amount. It is allowed only from "created".
capture(amount) takes up to the authorized amount. Allowed only from
"authorized". A capture smaller than the authorization is allowed.
refund(amount) returns up to the captured amount. Allowed only from
"captured", and a payment may be refunded more than once until the
captured amount is fully returned.

Illegal calls leave the payment unchanged and return False.
Legal calls update the payment and return True.

authorize(1000) -> True
capture(600) -> True
refund(200) -> True
refund(400) -> True
refund(1) -> False
capture(100) -> False
"""

from enum import Enum


class State(Enum):
    CREATED = "created"
    AUTHORIZED = "authorized"
    CAPTURED = "captured"
    REFUNDED = "refunded"

class Payment:
    def __init__(self):
        self.state = State.CREATED
        self.authorized = 0
        self.captured = 0
        self.refunded = 0

    def authorize(self, amount):
        if self.state != State.CREATED:
            return False
        self.authorized = amount
        self.state = State.AUTHORIZED
        return True

    def capture(self, amount):
        if self.state != State.AUTHORIZED:
            return False
        if amount > self.authorized:
            return False
        self.captured += amount
        self.state = State.CAPTURED
        return True

    def refund(self, amount):
        if self.state != State.CAPTURED:
            return False
        if amount <= 0 or amount > self.captured - self.refunded:
            return False
        self.refunded += amount
        if self.refunded == self.captured:
            self.state = State.REFUNDED
        return True


if __name__ == "__main__":
    p = Payment()
    print(p.authorize(1000))
    print(p.capture(600))
    print(p.refund(200))
    print(p.refund(400))
    print(p.refund(1))
    print(p.capture(100))
    print(p.state, p.captured, p.refunded)
