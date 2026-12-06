"""A generator, from scratch.

Calling one_two_three() does not run the body. It returns a generator.
next() runs the body until a yield, then pauses there.
"""


def one_two_three():
    yield 1
    yield 2
    yield 3


if __name__ == "__main__":
    g = one_two_three()
    print("call returns", g)
    print(next(g))
    print(next(g))
    print(next(g))
