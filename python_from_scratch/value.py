"""Drill 6. Value, addition only.

a + b calls a.__add__(b). The left operand owns the method.
10 + a asks int first. int cannot add a Value, so that line fails
until Value also defines __radd__.
"""


class Value:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Value({self.data})"

    def __add__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(self.data + other_data)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(self.data - other_data)

    def __rsub__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(other_data - self.data)

    def __mul__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(self.data * other_data)
    def __rmul__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(other_data * self.data)
        
    def __truediv__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(self.data / other_data)

    def __rtruediv__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(other_data / self.data)

    def __floordiv__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(self.data // other_data)
    def __rfloordiv__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(other_data // self.data)   

    def __mod__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(self.data % other_data)
    def __rmod__(self, other):
        other_data = other.data if isinstance(other, Value) else other
        return Value(other_data % self.data)

if __name__ == "__main__":
    a = Value(2)
    b = Value(3)
    print(a + b)
    print(a + 10)
    print(10 + a)
    print(a - b)
    print(a - 10)
    print(10 - a)
    print(a * b)
    print(a * 10)
    print(10 * a)
    print(a / b)
    print(a / 10)
    print(10 / a)
    print(a // b)
    print(a // 10)
    print(10 // a)
    print(a % b)
    print(a % 10)
    print(10 % a)