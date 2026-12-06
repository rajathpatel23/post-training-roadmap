"""A decorator, from scratch.

@announce above add is the same statement as: add = announce(add)
announce runs once, when the function is defined.
The function it returns runs later, on every call to add.
"""


def announce(fn):
    print(f"Calling {fn.__name__}")
    def wrapper(*args, **kwargs):
        print(f"Calling {fn.__name__} with {args} and {kwargs}")
        return fn(*args, **kwargs)
    return wrapper



@announce
def add(a, b):
    return a + b


def retry(attempts):
    """retry(3) must return a decorator. That decorator returns the wrapper."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    def decorator(fn):
        def wrapper(*args, **kwargs):
            for _ in range(attempts):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    last_error = exc
            raise last_error
        return wrapper
    return decorator


@retry(6)
def flaky():
    tries["n"] += 1
    if tries["n"] < 6:
        raise ValueError("flaky")
    return "success"

if __name__ == "__main__":
    tries = {"n": 0}
    print(flaky(), "after", tries["n"], "tries")


