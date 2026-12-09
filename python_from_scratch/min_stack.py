"""Stack with push, pop, top, and get_min. Each is O(1).

Scanning the whole stack for the minimum is O(n). Keep a second
stack of running minima. When you push x, also push min(x, current
min) on the min stack. When you pop, pop both stacks.

push(-2); push(0); push(-3)
get_min() -> -3
pop()
top() -> 0
get_min() -> -2
"""


class MinStack:
    def __init__(self):
        self.stack = []
        self.min_stack = []

    def push(self, val):
        self.stack.append(val)
        if not self.min_stack or val < self.min_stack[-1]:
            self.min_stack.append(val)
        else:
            self.min_stack.append(self.min_stack[-1])

    def pop(self):
        self.stack.pop()
        self.min_stack.pop()

    def top(self):
        return self.stack[-1]

    def get_min(self):
        return self.min_stack[-1]

if __name__ == "__main__":
    s = MinStack()
    s.push(-2)
    s.push(0)
    s.push(-3)
    print(s.get_min())
    s.pop()
    print(s.top())
    print(s.get_min())
