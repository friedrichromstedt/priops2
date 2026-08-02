# Developed since: August 2026

from __future__ import annotations
from typing import Self, Any
from collections.abc import Callable
import threading

#
# Operator and Priop definition ...
#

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
            suboperator: Operator | None = \
                operator.find_subordinate(subordinate.name)
            if suboperator is not None:
                subordinate.register(suboperator)

    #
    # Implementation of the calculation framework protocol
    # components ...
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


class UnaryPriopCallComposer:
    def __init__(self, priop: Priop, operand):
        self.priop = priop
        self.operand = operand

    def __call__(self):
        return self.priop.implement(self.operand)

class BinaryPriopCallComposer:
    """ :class:`BinaryPriopCallComposition` composes a call of
    :meth:`Priop.implement` by storing the :class:`Priop` and the
    first operand.  The first positional argument of
    :meth:`__call__` is used together with the stored operand to
    call the :class:`Priop`."""

    def __init__(self, priop: Priop, operand):
        self.priop = priop
        self.operand = operand

    def __call__(self, other):
        return self.priop.implement(self.operand, other)

class ReverseBinaryPriopCallComposer:
    """ :class:`BinaryReversePriopCallComposer works in the same way
    as the :class:`BinaryPriopCallComposer`, just that the two
    operands for :meth:`Priop.implement` are reversed. """

    def __init__(self, priop: Priop, operand):
        self.priop = priop
        self.operand = operand

    def __call__(self, other):
        return self.priop.implement(other, self.operand)


class UnaryPriopCombinator:
    def __init__(self, priop: Priop):
        self.priop = priop

    def __get__(self, instance, owner):
        return UnaryPriopCallComposer(priop=self.priop,
                                      operand=instance)

class BinaryPriopCombinator:
    """ Instances of this class are stored in place of the decorated
    methods.  The class is working as a descriptor.  When retrieved,
    it returns the :class:`BinaryPriopCallComposer` which can be
    called with the original arguments. """

    def __init__(self, priop: Priop):
        self.priop = priop

    def __get__(self, instance, owner):
        return BinaryPriopCallComposer(priop=self.priop,
                                       operand=instance)

class ReverseBinaryPriopCombinator:
    def __init__(self, priop: Priop):
        self.priop = priop

    def __get__(self, instance, owner):
        return ReverseBinaryPriopCallComposer(priop=self.priop,
                                              operand=instance)


# class UnaryBoundPriop:
#     """ Binds together a :class:`Priop` and a unary Callable. """

#     def __init__(self, priop: Priop,
#                  method: Callable[[Any], Any]):
#         self.priop: Priop = priop
#         self.method: Callable[[Any], Any] = method

#     def __get__(self, instance, owner):
#         operator = UnaryCallableOperator(
#             callable=self.method,
#             classesA=(owner,))
#         self.priop.register(operator)
#         return PriopOperandCombinator(priop=self.priop)


type NativeOperator = NativeUnaryOperator

class NativeUnaryOperator(Operator):
    """ An :class:`Operator` which is defined by the functionality
    of a specific callable taking one single argument. """

    def __init__(self, callable: Callable[[Any], Any]):
        self.callable: Callable[[Any], Any] = callable
        self.cls: type | tuple[()] = ()

    def accepts(self, *args, **kwargs):
        if len(args) != 1 or len(kwargs) > 0:
            return False

        (a,) = args
        return isinstance(a, self.cls)

    def calculate(self, a):
        return self.callable(a)

    def finalise(self, cls: type):
        self.cls = cls


class OperatorFinalisation:
    def __init__(self):
        self.waitinglists: dict[int, list[NativeOperator]] = {}

    def enqueue(self, operator: NativeOperator):
        ident = threading.current_thread().ident
        assert ident is not None

        self.waitinglists.setdefault(ident, [])
        self.waitinglists[ident].append(operator)

    def pop(self):
        ident = threading.current_thread().ident
        if ident in self.waitinglists:
            return self.waitinglists.pop(ident)
        else:
            return []

operatorfinalisation = OperatorFinalisation()

def operandclass(cls: type):
    for operator in operatorfinalisation.pop():
        operator.finalise(cls)
    return cls


class Unary:
    def __init__(self, priop: Priop):
        self.priop = priop

    def __call__(self, method: Callable[[Any], Any]):
        operator = NativeUnaryOperator(callable=method)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return UnaryPriopCombinator(priop=self.priop)
