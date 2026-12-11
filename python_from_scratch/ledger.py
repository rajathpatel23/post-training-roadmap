"""Account balance split into available funds and one open hold.

hold(amount) moves amount from available into held.
It fails when amount is not positive, when amount exceeds available,
or when a hold is already open.

capture(amount) settles up to the open hold. The unused part of the
hold returns to available. It fails when no hold is open, or when
amount is not positive or exceeds the hold.

release() cancels the open hold and returns all of it to available.
It fails when no hold is open.

balance 1000:
hold(400) -> True
capture(250) -> True
hold(800) -> False
hold(700) -> True
release() -> True
"""


from enum import Enum

class State(Enum):
    OPEN = "open"
    HOLD = "hold"
    CAPTURED = "captured"
    REFUNDED = "refunded"

class Account:
    def __init__(self, balance):
        self.available = balance
        self.held = 0
        self.state = State.OPEN

    def hold(self, amount):
        if amount <= 0 or amount > self.available:
            return False
        self.held += amount
        self.available -= amount
        self.state = State.HOLD
        return True

    def capture(self, amount):
        if self.state != State.HOLD:
            return False
        if amount <= 0 or amount > self.held:
            return False
        self.held -= amount
        self.available += self.held
        self.held = 0
        self.state = State.CAPTURED
        return True

    def release(self):
        if self.state != State.HOLD:
            return False
        self.available += self.held
        self.held = 0
        self.state = State.OPEN
        return True


if __name__ == "__main__":
    account = Account(1000)
    print(account.hold(400))
    print(account.available, account.held)
    print(account.capture(250))
    print(account.available, account.held)
    print(account.hold(800))
    print(account.hold(700))
    print(account.available, account.held)
    print(account.release())
    print(account.available, account.held)
