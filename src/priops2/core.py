# Developed since: August 2026

from __future__ import annotations
from typing import Self, Any
from collections.abc import Callable
import threading
from flopa.sessions import Session, Participant, NoSuchParticipant

#
# Threadsafe inhibition of objects.  :class:`Inhibitable` only
# provides the state management, not the semantics.
#

# class Inhibitable:
#     """ An :class:`Inhibitable` maintains a per-thread *level of
#     inhibition*.  On calling its :meth:`inhibit`, the counter is
#     incremented, when calling :meth:`permit` it is decremented.  On
#     inhibition, the counter for the calling thread defaults to 0.
#     When the counter reaches null on permit, it is removed.

#     The :class:`Inhibitable` is considered *inhibited* for a thread
#     (:meth:`is_inhibited`) when the thread counter exists (so it is
#     not null). """

#     def __init__(self):
#         self.inhibition: dict[int, int] = {}
#             # {thread ID: inhibition level}

#     def inhibit(self):
#         ident = threading.current_thread().ident
#         assert ident is not None

#         self.inhibition.setdefault(ident, 0)
#         self.inhibition[ident] += 1

#     def permit(self):
#         ident = threading.current_thread().ident
#         assert ident is not None

#         self.inhibition[ident] -= 1
#         if self.inhibition[ident] == 0:
#             del self.inhibition[ident]

#     def is_inhibited(self):
#         ident = threading.current_thread().ident
#         assert ident is not None

#         if ident in self.inhibition.keys():
#             return True
#         return False


# class Venture(Participant["Venture"]):
#     def __init__(self, args, kwargs):
#         Participant.__init__(self, session=venturesession)

#         self.args = args
#         self.kwargs = kwargs

#         self.collaborators = []
#         self.protection_level = 0

#     def __contains__(self, collaborator):
#         return collaborator in self.collaborators

#     def matches(self, args, kwargs):
#         if len(args) != len(self.args):
#             return False
#         for (own, other) in zip(self.args, args):
#             if own is not other:
#                 return False

#         ownkeys = set(self.kwargs.keys())
#         otherkeys = set(kwargs.keys())
#         if ownkeys != otherkeys:
#             return False
#         for key in ownkeys:
#             if self.kwargs[key] is not kwargs[key]:
#                 return False

#     def collaborate(self, collaborator):
#         self.collaborators.append(collaborator)

#     def increase_protection(self):
#         self.protection_level += 1

#     def decrease_protection(self):
#         self.protection_level -= 1
#         assert not self.protection_level < 0

#     def is_protected(self):
#         return self.protection_level > 0


# venturesession: Session[Venture] = Session()

# def respectventure(fn):
#     def decorated(self, *args, **kwargs):
#         venture = venturesession.get_dominant_participant()
#         if self not in venture:
#             venture.collaborate(self)
#             return fn(self, *args, **kwargs)

#     return decorated


# class VentureProtection:
#     def __enter__(self):
#         venture = venturesession.get_dominant_participant()
#         venture.increase_protection()
#         return self

#     def __exit__(self, exc_type, exc_value, traceback):
#         venture = venturesession.get_dominant_participant()
#         venture.decrease_protection()

# class StopVentureProtection:
#     def __enter__(self):
#         venture = venturesession.get_dominant_participant()
#         venture.decrease_protection()
#         return self

#     def __exit__(self, exc_type, exc_value, traceback):
#         venture = venturesession.get_dominant_participant()
#         venture.increase_protection()

# venture_protection = VentureProtection()
# venture_protection_stop = StopVentureProtection()


# def with_venture(fn):
#     def decorated(self, *args, **kwargs):
#         try:
#             venture = venturesession.get_dominant_participant()
#             if venture.matches(args, kwargs):
#                 # We are supposed to implement the same operation as
#                 # before.
#                 if self in venture:
#                     # We were asked before about exactly the same
#                     # operation.  Do not try to implement it again.
#                     return NotImplemented
#                 else:
#                     # Recurse in our venture into *self*.
#                     return fn(self, *args, **kwargs)

# def with_venture(fn):
#     def decorated(self, *args, **kwargs):
#         try:
#             current_venture = \
#                 venturesession.get_dominant_participant()
#         except NoSuchParticipant:
#             current_venture = None

#         if current_venture is None:
#             with Venture(args, kwargs) as venture:
#                 venture.collaborate(self)
#                 return fn(self, *args, **kwargs)

#         if self in current_venture:
#             if current_venture.matches(args, kwargs):
#                 return NotImplemented

#             with Venture(args, kwargs) as venture:
#                 venture.collaborate(self)
#                 return fn(self, *args, **kwargs)

class Venture(Participant["Venture"]):
    def __init__(self):
        Participant.__init__(self, session=venturesession)

        self.numpysuppression_level = 0

    def numpy_suppressed(self):
        return (self.numpysuppression_level > 0)

    def suppress_numpy(self):
        self.numpysuppression_level += 1

    def release_numpy(self):
        self.numpysuppression_level -= 1
        assert self.numpysuppression_level >= 0

venturesession: Session[Venture] = Session()


class NumpySuppression:
    def __enter__(self):
        venture = venturesession.get_dominant_participant()
        venture.suppress_numpy()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        venture = venturesession.get_dominant_participant()
        venture.release_numpy()

    def __call__(self, fn):
        def decorated_fn(*args, **kwargs):
            with self:
                return fn(*args, **kwargs)
        return decorated_fn

numpy_suppression = NumpySuppression()


#
# Operator and Priop definition ...
#

class Operator:
    """ An :class:`Operator` is an object with a *name*, which can
    be asked to carry out a certain operation.  Two ways for this
    are declared:

    1.  *Calling* the :class:`Operator` with a set of arguments;
    2.  Invoking its :meth:`implement` with the same arguments.

    While the first operation raises exceptions when the operation
    cannot be invoked, the second one returns ``NotImplemented``.
    Using :meth:`implement` is therefore suited to *implement*
    Python operator overloads.

    Upon either way, :meth:`ready` will be consulted to check if the
    :class:`Operator` is *ready* for a set of arguments.  In case
    that this check succeeds, :meth:`calculate` is called with the
    same arguments.

    :meth:`ready` and :meth:`calculate` are purely virtual in
    :class:`Operator`.

    An :class:`Operator` can have a set of :attr:`subordinates`.
    Subordinates should be instantiated with the *superordinate*
    initialisation argument.

    A :attr:`description` is derived from the *name* handed over and
    the :attr:`description` of the *superordiante*, when an
    *superordinate* is provided.

    :class:`Operators` are *inhibitable* objects, as a sub class of
    :class:`Inhibitable`. """

    def __init__(self, name: str,
                 superordinate: Operator | None = None):
        #Inhibitable.__init__(self)

        self.name: str = name
        if superordinate is None:
            self.description: str = name
        else:
            self.description: str = \
                f"{name} of {superordinate.description}"
            superordinate.add_subordinate(self)

        self.subordinates: list[Self] = []
            # E.g., :class:`Priops` expects that
            # :attr:`subordinates` holds :class:`Priops` in turn, as
            # registering an :class:`Operator` at a :class:`Priop`
            # calls :meth:`register` of the subordinate
            # :class:`Priops`.

    def __repr__(self):
        return f"<'{self.description}' Operator>"

    #
    # Subordinate management ...
    #

    def add_subordinate(self, subordinate: Self):
        self.subordinates.append(subordinate)

    def find_subordinate(self, name: str) -> Self | None:
        for subordinate in self.subordinates:
            if subordinate.name == name:
                return subordinate

    #
    # Calculation framework ...
    #

    # Protocol components ...

    def responsible(self, *args, **kwargs) -> Callable | None:
        raise NotImplementedError("Purely virtual method called")

    def calculate(self, *args, **kwargs):
        """ Performs an actual calculation. """

        with Venture():
            responsible = self.responsible(*args, **kwargs)

            if responsible is None:
                return NotImplemented
            return responsible(*args, **kwargs)

    # Use of the protocol components ...

    def __call__(self, *args, **kwargs):
        """ *Calling* an :class:`Operator` means to:

        1.  Check if the :class:`Operator` is *ready* for the call
            arguments (raising an :class:`TypeError` if it isn't);
        2.  Perform the *calculation*;
        3.  If the result is ``NotImplemented``, a
            :class:`TypeError` is raised, otherwise the result is
            returned. """

        result = self.calculate(*args, **kwargs)
        if result is NotImplemented:
            raise TypeError(
                f"'{self.description}': Not implemented")
        return result

    def implement(self, *args, **kwargs):
        """ Asking an :operator:`Operator` to *implement* an
        operation means to:

        1.  Return ``NotImplemented`` when the :class:`Operator` is
            not *ready* for the arguments;
        2.  Calculate the result, and return it.

        Notice that the *calculation* can result in
        ``NotImplemented`` as well. """

        return self.calculate(*args, **kwargs)


class Implementation(Operator):
    """ :class:`Implementations` define their *readiness* based on
    whether they are *inhibited* and based on an
    :class:`Implementation`-specific :meth:`accepts`. """

    def __init__(self, name: str, definition: Callable,
                 superordinate: Operator | None = None):
        Operator.__init__(self, name=name,
                          superordinate=superordinate)
        self.definition = definition

    def __repr__(self):
        return f"<'{self.description}' Implementation>"

    def accepts(self, *args, **kwargs):
        """ This method defines whether it is possible to calculate
        some result from the given arguments (including the
        possibility of ``NotImplemented``) without raising an
        exception, by handing over the arguments to
        :meth:`calculate`.  This method is meant to be overridden by
        actual :class:`Implementations`. """

        return True

    def responsible(self, *args, **kwargs):
        if self.accepts(*args, **kwargs):
            return self.definition


class UnaryImplementation(Implementation):
    def __init__(self, name: str,
                 definition: Callable[[Any], Any],
                 superordinate: Operator | None = None, *,
                 classA: type | None = None,
                 classesA: tuple[type, ...] | None = None):
        """ *classA* and *classesA* define the set of operands
        *accepted*.  *classA* is used to specify a singular class; a
        *tuple* of classes can be handed over by *classesA*.
        *classA* overrides *classesA*."""

        Implementation.__init__(self, name, definition=definition,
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
                 definition: Callable[[Any, Any], Any],
                 superordinate: Operator | None = None, *,
                 classA: type | None = None,
                 classesA: tuple[type, ...] | None = None,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None):
        Implementation.__init__(self, name, definition=definition,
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
    """ A :class:`Priop` is an :class:`Operator`, which is defined
    by a set of associated other :class:`Operators`.  An
    :class:`Operator` can *inhibit* a set of :class:`Inhibitables`
    when entering :meth:`ready` and :meth:`calculate`.

    New associated :class:`Operators` are added via
    :meth:`register`.  :class:`Operators` to *inhibit* are added via
    :meth:`inhibits`.  The :attr:`subordinates` are used in these
    methods: When the :class:`Operator` given has subordinates with
    a name equal to an subordinate of *self*, the *registration*
    (:meth:`register`) or, resp., the *inhibition declaration*
    (:meth:`inhibits`) will recurse into this pair.

    Readiness (:meth:`ready`) and calculation (:meth:`calculate`)
    are defined by the associated :class:`Operators`.  These methods
    also respect the *inhibition* state of the :class:`Priop`. """

    def __init__(self, name: str,
                 superordinate: Operator | None = None):
        Operator.__init__(self, name, superordinate)
        self.operators: list[Operator] = []
        #self.inhibited_operators: list[Operator] = []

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

    # def inhibits(self, operator: Operator):
    #     self.inhibited_operators.append(operator)

    #     for subordinate in self.subordinates:
    #         suboperator: Operator | None = \
    #             operator.find_subordinate(subordinate.name)
    #         if suboperator is not None:
    #             subordinate.inhibits(suboperator)

    # def __enter__(self):
    #     for inhibited in self.inhibited_operators:
    #         inhibited.inhibit()
    #     return self

    # def __exit__(self, exc_type, exc_value, traceback):
    #     for inhibited in self.inhibited_operators:
    #         inhibited.permit()

    #
    # Implementation of the calculation framework protocol
    # components ...
    #

    # def ready(self, *args, **kwargs) -> bool:
    #     if self.is_inhibited():
    #         return False

    #     with self:
    #         for operator in self.operators:
    #             if operator.ready(*args, **kwargs):
    #                 return True
    #         return False

    # def calculate(self, *args, **kwargs):
    #     if self.is_inhibited():
    #         return NotImplemented

    #     with self:
    #         for operator in self.operators:
    #             if operator.ready(*args, **kwargs):
    #                 print(f"{self}: Calling {operator}.calculate with {args}")
    #                 result = operator.calculate(*args, **kwargs)
    #                 if result is not NotImplemented:
    #                     return result
    #         return NotImplemented

    def responsible(self, *args, **kwargs) -> Callable | None:
        for operator in self.operators:
            responsible: Callable | None = \
                operator.responsible(*args, **kwargs)
            if responsible is not None:
                return responsible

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
# :class:`Implementations` for use with methods as the calculation
# implementation ...
#
# These :class:`Implementations` need to be *finalised* by
# :meth:`finalise`.  This last step defines the class of the first
# operand accepted.
#

type NativeImplementation = \
    NativeUnaryImplementation | \
    NativeBinaryImplementation | \
    NativeReverseBinaryImplementation

class NativeUnaryImplementation(Implementation):
    """ An :class:`Operator` which is defined by the functionality
    of a specific callable taking one single argument. """

    def __init__(self, definition: Callable[[Any], Any]):
        Implementation.__init__(
            self,
            name=f"<{definition} Native Unary Implementation",
            definition=definition)

        self.cls: type | tuple[()] = ()

    def accepts(self, *args, **kwargs):
        if len(args) != 1 or len(kwargs) > 0:
            return False

        (a,) = args
        return isinstance(a, self.cls)

    def finalise(self, cls: type):
        self.cls = cls

class NativeBinaryImplementation(Implementation):
    def __init__(self, definition: Callable[[Any, Any], Any], *,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None,
                 mirrorClassA: bool | None = None):
        """ With *mirrorClassA* true, *classA* will be accepted for
        the second operand, additinally to the specifications via
        *classB* and *classesB*. """

        Implementation.__init__(
            self,
            name=f"<{definition} Native Binary Implementation>",
            definition=definition)

        if classB is not None:
            classesB = (classB,)
        if classesB is None:
            classesB = ()
        if mirrorClassA is None:
            mirrorClassA = False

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

class NativeReverseBinaryImplementation(Implementation):
    def __init__(self, definition: Callable[[Any, Any], Any], *,
                 classB: type | None = None,
                 classesB: tuple[type, ...] | None = None,
                 mirrorClassA: bool | None = None):
        """ On :meth:`calculate` time, the arguments ``(a, b)``
        handed over will be passed on to the *callable* as ``(b,
        a)`.

        The first operand given via *args* is the *second* one for
        the :attr:`callable`; the *first* argument for
        :attr:`callable` is the *second* argument for
        :meth:`accepts` and :meth:`calculate`. """

        Implementation.__init__(
            self,
            name=(f"<{definition} Native Reverse-Binary "
                  "Implementation>"),
            definition=lambda a, b: definition(b, a))

        if classB is not None:
            classesB = (classB,)
        if classesB is None:
            classesB = ()
        if mirrorClassA is None:
            mirrorClassA = False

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
                # {thread ident: items to finalise}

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
# Userspace decorators to be used with methods defining the
# functionality ...
#
# Use like this:
#
#   class Operand:
#       @Unary(priops2.negative)
#       def __neg__(self):
#           ...
#
#       @Binary(priops2.add, mirrorClassA=True)
#       def __add__(self, other):
#           ...
#
# With code like this in place, calling e.g. :meth:`Operand.__add__`
# will recurse into :attr:`priops2.add`, and the implementing
# methods (here, :meth:`__neg__` and :meth:`__add__`) are registered
# at the respective :class:`Priop` as implementations.

class Unary:
    def __init__(self, priop: Priop):
        self.priop = priop

    def __call__(self, method: Callable[[Any], Any]):
        operator = NativeUnaryImplementation(definition=method)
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
            definition=method,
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
            definition=method,
            classB=self.classB, classesB=self.classesB,
            mirrorClassA=self.mirrorClassA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return ReverseBinaryPriopCombinator(priop=self.priop)
