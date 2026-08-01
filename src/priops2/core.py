# Developed since: August 2026

from __future__ import annotations
from typing import Self


class Operator:
    def __init__(self, name: str,
                 superordinate: Self | None = None):
        self.name: str = name
        if superordinate is None:
            self.description: str = name
        else:
            self.description: str = \
                f"{name} of {superordinate.description}"
            superordinate.add_subordinate(self)

        self.subordinates: list[Self] = []

    #
    # Subordinate management ...
    #

    def add_subordinate(self, subordinate: Self):
        self.subordinates.append(subordinate)

    def find_subordinate(self, name: str):
        for subordinate in self.subordinates:
            if subordinate.name == name:
                return subordinate

    #
    # Calculation framework ...
    #

    # Protocol components ...

    def accepts(self, *args, **kwargs) -> bool:
        return True

    def calculate(self, *args, **kwargs):
        raise NotImplementedError("Purely virtual method called")

    # Use of the protocol components ...

    def __call__(self, *args, **kwargs):
        if not self.accepts(*args, **kwargs):
            raise TypeError(
                f"Unsupported operands for '{self.name}'")

        result = self.calculate(*args, **kwargs)
        if result is NotImplemented:
            raise TypeError(
                f"Unsupported operands for '{self.name}'")
        return result

    def implement(self, *args, **kwargs):
        if not self.accepts(*args, **kwargs):
            return NotImplemented
        return self.calculate(*args, **kwargs)


class Priop(Operator):
    def __init__(self, name: str,
                 superordinate: Self | None = None):
        Operator.__init__(self, name, superordinate)
        self.operators: list[Operator] = []

    #
    # Registration ...
    #

    def register(self, operator: Operator):
        self.operators.append(operator)

        for subordinate in self.subordinates:
            suboperator: Operator | None = operator.find_subordinate(
                subordinate.name)
            if suboperator is not None:
                subordinate.register(suboperator)

    #
    # Implementation of the calculation framework protocol components
    # ...
    #

    def accepts(self, *args, **kwargs):
        for operator in self.operators:
            if operator.accepts(*args, **kwargs):
                return True
        return False

    def calculate(self, *args, **kwargs):
        for operator in self.operators:
            if operator.accepts(*args, **kwargs):
                result = operator.calculate(*args, **kwargs)
                if result is not NotImplemented:
                    return result
        return NotImplemented
