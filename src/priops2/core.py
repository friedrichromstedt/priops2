# Developed since: August 2026

from __future__ import annotations
from typing import Self, Any
from collections.abc import Callable
import threading

#
# Threadsafe inhibition of objects.  :class:`Inhibitable` only
# provides the state management, not the semantics.
#

class Inhibitable:
    def __init__(self):
        self.inhibition: dict[int, int] = {}
            # {thread ID: inhibition level}

    def inhibit(self):
        ident = threading.current_thread().ident
        assert ident is not None

        self.inhibition.setdefault(ident, 0)
        self.inhibition[ident] += 1

    def permit(self):
        ident = threading.current_thread().ident
        assert ident is not None

        self.inhibition[ident] -= 1
        if self.inhibition[ident] == 0:
            del self.inhibition[ident]

    def is_inhibited(self):
        ident = threading.current_thread().ident
        assert ident is not None

        if ident in self.inhibition.keys():
            return True
        return False

#
# Operator and Priop definition ...
#

class Operator(Inhibitable):
    def __init__(self, name: str,
                 superordinate: Self | None = None):
        Inhibitable.__init__(self)

        self.name: str = name
        if superordinate is None:
            self.description: str = name
        else:
            self.description: str = \
                f"{name} of {superordinate.description}"
            superordinate.add_subordinate(self)

        self.subordinates: list[Self] = []

    def __repr__(self):
        return f"<'{self.description}' Operator>"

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

    def ready(self, *args, **kwargs) -> bool:
        """ Returns whetehr this :class:`Operator` is *ready* to
        *calculate* a result from the given *args* and *kwargs*. """

        raise NotImplementedError("Purely virtual method called")

    def calculate(self, *args, **kwargs):
        """ Performs an actual calculation. """

        raise NotImplementedError("Purely virtual method called")

    # Use of the protocol components ...

    def __call__(self, *args, **kwargs):
        """ *Calling* an :class:`Operator` means to:

        1.  Check if the :class:`Operator` is *ready* for the call
            arguments (raising an :class:`TypeError` if it isn't);
        2.  Perform the *calculation*;
        3.  If the result is ``NotImplemented``, a
            :class:`TypeError` is raised, otherwise the result is
            returned. """

        if not self.ready(*args, **kwargs):
            raise TypeError(
                f"'{self.description}': Not ready for operands")

        result = self.calculate(*args, **kwargs)
        if result is NotImplemented:
            raise TypeError(
                f"'{self.description}': Not implemented for the "
                "given operands")
        return result

    def implement(self, *args, **kwargs):
        """ Asking an :operator:`Operator` to *implement* an
        operation means to:

        1.  Return ``NotImplemented`` when the :class:`Operator` is
            not *ready* for the arguments;
        2.  Calculate the result, and return it.

        Notice that the *calculation* can result in
        ``NotImplemented`` as well. """

        if not self.ready(*args, **kwargs):
            return NotImplemented
        return self.calculate(*args, **kwargs)
            # This includes the ``NotImplemented`` return value.


class Implementation(Operator):
    def __repr__(self):
        return f"<'{self.description}' Implementation>"

    def accepts(self, *args, **kwargs):
        """ This method defines whether it is possible to calculate
        some result from the given arguments (including the
        possibility of ``NotImplemented``) without raising an
        exception, by handing over the arguments to
        :meth:`calculate`.  This method is meant to be overridden by
        actual :class:`Implemenatation`. """

        return True

    def ready(self, *args, **kwargs):
        """ An :class:`Implementation` is *ready* for the arguments,
        when it is *not inhibited*, and can *accept* the arguments.
        """
        if self.is_inhibited():
            return False
        return self.accepts(*args, **kwargs)

    # :meth:`calculate` remains unimplemented.


class UnaryImplementation(Implementation):
    def __init__(self, name: str,
                 superordinate: Self | None = None, *,
                 classA: type | None = None,
                 classesA: tuple[type, ...] | None = None):
        Implementation.__init__(self, name,
                                superordinate=superordinate)

        if classA is not None:
            classesA = (classA,)
        if classesA is None:
            raise ValueError("No classes to match")

        self.classesA = classesA

    def accepts(self, *args, **kwargs):
        if len(args) != 1:
            return False
        if len(kwargs) > 0:
            return False

        (a,) = args
        return isinstance(a, self.classesA)


class BinaryImplementation(Implementation):
    def __init__(self, name: str,
                 superordinate: Self | None = None, *,
                 classA: type | None = None,
                 classesA: tuple[type, ...] | None = None,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None):
        Implementation.__init__(self, name,
                                superordinate=superordinate)

        if classA is not None:
            classesA = (classA,)
        if classB is not None:
            classesB = (classB,)

        if classesA is None or classesB is None:
            raise ValueError("Missing classes to match")

        (self.classesA, self.classesB) = (classesA, classesB)

    def accepts(self, *args, **kwargs):
        if len(args) != 2:
            return False
        if len(kwargs) > 0:
            return False

        (a, b) = args
        return isinstance(a, self.classesA) and \
            isinstance(b, self.classesB)


class Priop(Operator):
    def __init__(self, name: str,
                 superordinate: Self | None = None):
        Operator.__init__(self, name, superordinate)
        self.operators: list[Operator] = []
        self.inhibited_operators: list[Operator] = []

    def __repr__(self):
        return f"<'{self.description}' Priop>"

    #
    # Registration ...
    #

    def register(self, operator: Operator):
        self.operators.insert(0, operator)

        for subordinate in self.subordinates:
            suboperator: Operator | None = \
                operator.find_subordinate(subordinate.name)
            if suboperator is not None:
                subordinate.register(suboperator)

    #
    # Inhibition ...
    #

    def inhibits(self, operator: Operator):
        self.inhibited_operators.append(operator)

        for subordinate in self.subordinates:
            suboperator: Operator | None = \
                operator.find_subordinate(subordinate.name)
            if suboperator is not None:
                subordinate.inhibits(suboperator)

    def __enter__(self):
        for inhibited in self.inhibited_operators:
            inhibited.inhibit()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for inhibited in self.inhibited_operators:
            inhibited.permit()

    #
    # Implementation of the calculation framework protocol
    # components ...
    #

    def ready(self, *args, **kwargs):
        with self:
            if self.is_inhibited():
                return False

            for operator in self.operators:
                if operator.ready(*args, **kwargs):
                    return True
            return False

    def calculate(self, *args, **kwargs):
        with self:
            if self.is_inhibited():
                return NotImplemented

            for operator in self.operators:
                if operator.ready(*args, **kwargs):
                    result = operator.calculate(*args, **kwargs)
                    if result is not NotImplemented:
                        return result
            return NotImplemented

#
# Composers for calling a :meth:`Priop.implement` method ...
#

class UnaryPriopCallComposer:
    """ The :class:`UnaryPriopCallComposer` is called *without
    arguments*, handing over the *operand* stored on initialisation
    time to the :class:`Priop` stored. """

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

#
# Classes to combine a :class:`Priop` with an *operand instance* ...
#
# When attributes of an object which are not functions are called,
# the *self* argument is not handed over.  We therefore extract the
# instance using a descriptor object.  The descriptor object is
# instantiated with the :class:`Priop` involved, combining it with
# the operand object on :meth:`__get__` time.
#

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

#
# :class:`Operators` for use with callable objects as the
# calculation implementation ...
#

type NativeImplementation = \
    NativeUnaryImplementation | \
    NativeBinaryImplementation | \
    NativeReverseBinaryImplementation

class NativeUnaryImplementation(Implementation):
    """ An :class:`Operator` which is defined by the functionality
    of a specific callable taking one single argument. """

    def __init__(self, callable: Callable[[Any], Any]):
        Implementation.__init__(
            self, name='NativeUnaryImplementation')

        self.callable: Callable[[Any], Any] = callable
        self.cls: type | tuple[()] = ()

    def accepts(self, *args, **kwargs):
        if len(args) != 1 or len(kwargs) > 0:
            return False

        (a,) = args
        return isinstance(a, self.cls)

    def finalise(self, cls: type):
        self.cls = cls

    def calculate(self, a):
        return self.callable(a)

class NativeBinaryImplementation(Implementation):
    def __init__(self, callable: Callable[[Any, Any], Any], *,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None,
                 mirrorClassA: bool | None = None):
        Implementation.__init__(
            self, name='NativeBinaryImplementation')

        if classB is not None:
            classesB = (classB,)
        if classesB is None:
            classesB = ()
        if mirrorClassA is None:
            mirrorClassA = False

        self.callable: Callable[[Any, Any], Any] = callable
        self.classA: type | tuple[()] = ()
        self.classesB: tuple[type, ...] | tuple[()] = classesB
        self.mirrorClassA: bool = mirrorClassA

    def finalise(self, cls: type):
        self.classA = cls

    def accepts(self, *args, **kwargs):
        if len(args) != 2 or len(kwargs) > 0:
            return False

        (a, b) = args

        if not isinstance(a, self.classA):
            return False

        if self.mirrorClassA and isinstance(b, self.classA):
            return True
        if isinstance(b, self.classesB):
            return True

        return False

    def calculate(self, a, b):
        return self.callable(a, b)

class NativeReverseBinaryImplementation(Implementation):
    def __init__(self, callable: Callable[[Any, Any], Any], *,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None,
                 mirrorClassA: bool | None = None):
        Implementation.__init__(
            self, name='NativeReverseBinaryImplementation')

        if classB is not None:
            classesB = (classB,)
        if classesB is None:
            classesB = ()
        if mirrorClassA is None:
            mirrorClassA = False

        self.callable: Callable[[Any, Any], Any] = callable
        self.classA: type | tuple[()] = ()
        self.classesB: tuple[type, ...] | tuple[()] = classesB
        self.mirrorClassA: bool = mirrorClassA

    def finalise(self, cls: type):
        self.classA = cls

    def accepts(self, *args, **kwargs):
        if len(args) != 2 or len(kwargs) > 0:
            return False

        (a, b) = args

        if not isinstance(b, self.classA):
            return False

        if self.mirrorClassA and isinstance(a, self.classA):
            return True
        if isinstance(a, self.classesB):
            return True

        return False

    def calculate(self, a, b):
        return self.callable(b, a)

#
# Operator finalisation ...
#
# At definition time, the class holding the Python operator
# overloads cannot be ascertained, so we call :meth:`finalise` of
# the corresponding :class:`Operator` objects with the holding class
# as argument.
#

class OperatorFinalisation:
    def __init__(self):
        self.waitinglists: \
            dict[int, list[NativeImplementation]] = {}

    def enqueue(self, operator: NativeImplementation):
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

# The decorator used to decorate classes holding :class:`Operators`,
# finalising those :class:`Operators` with the class decorated ...

def operandclass(cls: type):
    for operator in operatorfinalisation.pop():
        operator.finalise(cls)
    return cls

#
# Userspace decorators ...
#

class Unary:
    def __init__(self, priop: Priop):
        self.priop = priop

    def __call__(self, method: Callable[[Any], Any]):
        operator = NativeUnaryImplementation(callable=method)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return UnaryPriopCombinator(priop=self.priop)

class Binary:
    def __init__(self, priop: Priop, *,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None,
                 mirrorClassA: bool | None = None):
        self.priop = priop
        self.classB = classB
        self.classesB = classesB
        self.mirrorClassA = mirrorClassA

    def __call__(self, method: Callable[[Any, Any], Any]):
        operator = NativeBinaryImplementation(
            method,
            classB=self.classB, classesB=self.classesB,
            mirrorClassA=self.mirrorClassA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return BinaryPriopCombinator(priop=self.priop)

class ReverseBinary:
    def __init__(self, priop: Priop, *,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None,
                 mirrorClassA: bool | None = None):
        self.priop = priop
        self.classB = classB
        self.classesB = classesB
        self.mirrorClassA = mirrorClassA

    def __call__(self, method: Callable[[Any, Any], Any]):
        operator = NativeReverseBinaryImplementation(
            method,
            classB=self.classB, classesB=self.classesB,
            mirrorClassA=self.mirrorClassA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return ReverseBinaryPriopCombinator(priop=self.priop)
