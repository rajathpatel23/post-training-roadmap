"""Recent risk decisions, kept under a size cap.

put(payment_id, decision) stores the decision and marks that payment
most recently used. If the payment is already stored, replace the
decision.

get(payment_id) returns the decision and marks it most recently used.
A missing payment returns None.

When a new payment would exceed capacity, drop the least recently
used payment first.

capacity 2:
put("pay-1", "allow")
put("pay-2", "review")
get("pay-1") -> "allow"
put("pay-3", "decline")     # pay-2 is least recently used
get("pay-2") -> None
get("pay-1") -> "allow"
get("pay-3") -> "decline"
put("pay-1", "review")      # update, no eviction
get("pay-1") -> "review"
"""
import collections


class DecisionCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.cache = collections.OrderedDict()
        self.counter = 0


    def _touch(self):
        self.counter += 1   
        return self.counter

    def get(self, payment_id):
        if payment_id not in self.cache:
            return None
        self.cache[payment_id] = (self.cache[payment_id][0], self._touch())
        self.cache.move_to_end(payment_id)
        return self.cache[payment_id][0]

    def put(self, payment_id, decision):
        if payment_id in self.cache:
            self.cache[payment_id] = (decision, self._touch())
        else:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[payment_id] = (decision, self._touch())


if __name__ == "__main__":
    cache = DecisionCache(2)
    cache.put("pay-1", "allow")
    cache.put("pay-2", "review")
    print(cache.get("pay-1"))
    cache.put("pay-3", "decline")
    print(cache.get("pay-2"))
    print(cache.get("pay-1"))
    print(cache.get("pay-3"))
    cache.put("pay-1", "review")
    print(cache.get("pay-1"))
    print(cache.get("pay-3"))
