"""Drill: @property.

t.fahrenheit reads like an attribute. Python calls the method.
Without @property, t.fahrenheit is the method itself and you must call it.
"""


class Temperature:
    def __init__(self, celsius):
        self._celsius = celsius

    @property
    def fahrenheit(self):
        return self._celsius * 9/ 5 + 32

    @fahrenheit.setter
    def fahrenheit(self, value):
        self._celsius = (value - 32) * 5/ 9
    


if __name__ == "__main__":
    boiling = Temperature(100)
    freezing = Temperature(0)
    print(boiling.fahrenheit)
    print(freezing.fahrenheit)
    freezing.fahrenheit = 32
    print(freezing.fahrenheit)
    print(freezing._celsius)