"""Exchange rates used when converting a payment.

set_rate(currency, rate, timestamp) stores the rate that starts at
that timestamp. Calls for one currency arrive with increasing
timestamps.

rate_at(currency, timestamp) returns the latest rate whose start
time is <= timestamp. If that currency has no rate yet at that
time, return None.

set_rate("EUR", 1.10, 1)
set_rate("EUR", 1.20, 4)
set_rate("USD", 1.00, 2)
rate_at("EUR", 1) -> 1.10
rate_at("EUR", 3) -> 1.10
rate_at("EUR", 4) -> 1.20
rate_at("EUR", 0) -> None
rate_at("GBP", 4) -> None
rate_at("USD", 3) -> 1.00
"""

class Currency:
    def __init__(self):
        self.points = []
        self.latest = None

    def set_rate(self, rate, timestamp):
        self.points.append((timestamp, rate))
        self.points.sort(key=lambda x: x[0])
        self.latest = self.points[-1][1]

    def rate_at(self, timestamp):
        if not self.points:
            return None
        left, right = 0, len(self.points) - 1
        found = None
        while left <= right:
            mid = (left + right) // 2
            if self.points[mid][0] <= timestamp:
                found = self.points[mid][1]
                left = mid + 1
            else:
                right = mid - 1
        return found


class FxBook:
    def __init__(self):
        self.rates = {}

    def set_rate(self, currency, rate, timestamp):
        if currency not in self.rates:
            self.rates[currency] = Currency()
        self.rates[currency].set_rate(rate, timestamp)

    def rate_at(self, currency, timestamp):
        if currency not in self.rates:
            return None
        return self.rates[currency].rate_at(timestamp)

    
if __name__ == "__main__":
    book = FxBook()
    book.set_rate("EUR", 1.10, 1)
    book.set_rate("EUR", 1.20, 4)
    book.set_rate("USD", 1.00, 2)
    print(book.rate_at("EUR", 1))
    print(book.rate_at("EUR", 3))
    print(book.rate_at("EUR", 4))
    print(book.rate_at("EUR", 0))
    print(book.rate_at("GBP", 4))
    print(book.rate_at("USD", 3))
