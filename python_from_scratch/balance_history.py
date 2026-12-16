"""Append-only account history with a balance lookup at a past time.

deposit(amount, timestamp) adds amount.
withdraw(amount, timestamp) subtracts amount when the current balance
covers it. A failed withdraw leaves the history unchanged and returns
False. Successful writes return True.

Timestamps arrive in increasing order.

balance_at(timestamp) is the running balance after the latest write
whose time is still <= timestamp. Before any write, the balance is 0.

deposit(100, 1) -> True
deposit(50, 3) -> True
withdraw(30, 4) -> True
withdraw(200, 5) -> False
balance_at(0) -> 0
balance_at(1) -> 100
balance_at(2) -> 100
balance_at(3) -> 150
balance_at(4) -> 120
balance_at(5) -> 120
"""

import threading

class BalanceHistory:
    def __init__(self):
        self._lock = threading.Lock()
        self.balance = 0
        self.history = []

    def _current_balance(self):
        if not self.history:
            return 0
        return self.history[-1][0]
    
    def deposit(self, amount, timestamp):
        self.balance += amount
        self.history.append((timestamp, self.balance))
        return True
    
    def withdraw(self, amount, timestamp):
        with self._lock:
            if self.balance < amount:
                return False
            self.balance -= amount
            self.history.append((timestamp, self.balance))
            return True
    
    def balance_at(self, timestamp):
        with self._lock:
            left, right = 0, len(self.history) - 1
            found = 0
            while left <= right:
                mid = (left + right) // 2
                if self.history[mid][0] <= timestamp:
                    found = self.history[mid][1]
                    left = mid + 1
                else:
                    right = mid - 1
            return found




if __name__ == "__main__":
    book = BalanceHistory()
    print(book.deposit(100, 1))
    print(book.deposit(50, 3))
    print(book.withdraw(30, 4))
    print(book.withdraw(200, 5))
    print(book.balance_at(0))
    print(book.balance_at(1))
    print(book.balance_at(2))
    print(book.balance_at(3))
    print(book.balance_at(4))
    print(book.balance_at(5))
