# Developed since: August 2026

from __future__ import annotations
from typing import Self, Any, Protocol
from collections.abc import Callable
import threading
from flopa.sessions import Session, Participant


class Venture(Participant["Venture"]):
    """ A :class:`Venture` is the search of an *responsible*
    callable for a certain operation with given arguments.  Within
    of a :class:`Venture`, *recursion into numpy* can be
    *suppressed*; for this purpose :class:`NumpySuppression` is
    provided, which can be used as a ``with:`` block context
    manager. """

    def __init__(self):
        Participant.__init__(self, session=venturesession)

        self.numpysuppression_level = 0

    def numpy_suppressed(self) -> bool:
        """ Indicates if *numpy suppression* is enabled currently
        for the current :class:`Venture`. """

        return (self.numpysuppression_level > 0)

    def suppress_numpy(self) -> None:
        self.numpysuppression_level += 1

    def release_numpy(self) -> None:
        self.numpysuppression_level -= 1
        assert self.numpysuppression_level >= 0

    def __repr__(self):
        return ('<Venture at numpy suppression level '
                f'{self.numpysuppression_level}>')

venturesession: Session[Venture] = Session()


class NumpySuppression:
    """ Use an instance of this class as a ``with:`` context
    manager.  Such an instance is provided in
    :attr:`priops2.numpy_suppression`.  Use like this::

        with numpy_suppression:
            ...

    Several ``with numpy_suppression:`` blocks can be nested; numpy
    suppression will be turned off when the outermost block is
    exited from.

    The :attr:`priops2.numpy_suppression` object can also be used as
    a decorator. """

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

type UnaryResponsible = Callable[[Any], Any]
type BinaryResponsible = Callable[[Any, Any], Any]
type TernaryResponsible = Callable[[Any, Any, Any], Any]


class Operator[Responsible: Callable]:
    """ An :class:`Operator` is an object with a *name*, which can
    be asked to carry out a certain operation.  Two ways for this
    are declared:

    1.  *Calling* the :class:`Operator` with a set of arguments;
    2.  Invoking its :meth:`implement` with the same arguments.

    While the first operation raises exceptions when the operation
    cannot be implemented, the second one returns ``NotImplemented``
    in this case.  Using :meth:`implement` is therefore suited to
    *implement* Python operator overloads.

    :meth:`Operator.responsible` is called when a callable
    *responsible* for implementing an operation is seeked for.
    :meth:`responsible` can return ``None``, if none is found.

    There is :meth:`calculate`, which *carries out* the operation
    under consideration; it looks for an responsible callable, and
    calls this callable if one was found.  In case that no callable
    was found, ``NotImplemented`` is retured.  The callable itself
    might also return ``NotImplemented``.  It is assumed that the
    *responsible* callable is *in charge* of implementing the
    operation, and that a ``NotImplemented`` returned by it is a
    final statement, because no other possible responsibles will be
    tried.

    An :class:`Operator` can have a set of :attr:`subordinates`.
    Subordinates should be instantiated with the *superordinate*
    initialisation argument.

    A :attr:`description` is derived from the *name* handed over and
    the :attr:`description` of the *superordiante*, when an
    *superordinate* is provided. """

    def __init__(self, name: str, *,
                 superordinate: Operator | None = None):
        """ If an *superordinate* is given, the description of
        *self* is derived from incorporating the :attr:`description`
        of the *superordinate*, and *self* is installed as an
        subordinate of the *superordinate*. """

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

    def __repr__(self) -> str:
        return f"<{self.description} Operator>"

    #
    # Subordinate management ...
    #

    def add_subordinate(self, subordinate: Self) -> None:
        self.subordinates.append(subordinate)

    def find_subordinate(self, name: str) -> Self | None:
        """ Looks for a *subordinate* :class:`Operator` with a given
        *name*.  N.B. that the *name* is not to be confused with the
        *description*; *only* the :attr:`description` involves the
        :attr:`description` of an superordinate. """

        for subordinate in self.subordinates:
            if subordinate.name == name:
                return subordinate

    #
    # Calculation framework ...
    #

    # Protocol components ...

    def responsible(self, *args, **kwargs) -> Responsible | None:
        """ Returns the callable responsible in carrying out the
        operation of *self* given the *args* and *kwargs*. """

        raise NotImplementedError("Purely virtual method called")

    def calculate(self, *args, **kwargs) -> Any:
        """ Performs an actual calculation.  This means, to *enter*
        a new :class:`Venture`, look for an *responsible* and
        calling it, if one has been found. """

        with Venture():
            responsible = self.responsible(*args, **kwargs)

            if responsible is None:
                return NotImplemented
            return responsible(*args, **kwargs)

    # Use of the protocol components ...

    def __call__(self, *args, **kwargs) -> Any:
        """ *Calling* an :class:`Operator` attempts to *perform* the
        calculation (by :meth:`calculate`), and raises a
        :class:`TypeError` if is wasn't possible to implement the
        operation. """

        result = self.calculate(*args, **kwargs)
        if result is NotImplemented:
            raise TypeError(
                f"'{self.description}': Not implemented")
        return result

    def implement(self, *args, **kwargs) -> Any:
        """ The *implementation* of an Operation just hands over to
        :meth:`calculate`, and returns its outcome as-is.  This
        means, that ``NotImplemented`` will be returned in case that
        no way of implementing it could be found. """

        return self.calculate(*args, **kwargs)


class UnaryImplementation(Operator[UnaryResponsible]):
    """ An :class:`UnaryImplementation` is an :class:`Operator` for
    a unary *definition* callable.  It recognises the single
    argument it can accept based on the *type* of this argument. """

    def __init__(self,
                 definition: UnaryResponsible, *,
                 name: str | None = None,
                 superordinate: Operator | None = None,
                 classA: type | None = None,
                 classesA: tuple[()] | tuple[type, ...]
                           | None = None):
        """ *classA* and *classesA* define the set of operands
        *accepted*.  *classA* is used to specify a singular class; a
        *tuple* of classes can be handed over by *classesA*.
        *classA* overrides *classesA*.  When no classes are
        provided, *all* operands will be accepted. """

        if name is None:
            name = str(definition)
        Operator.__init__(self, name, superordinate=superordinate)

        if classA is not None:
            classesA = (classA,)

        self.classesA = classesA
        self.definition = definition

    def __repr__(self) -> str:
        return f"<{self.description} Unary Implementation>"

    def responsible(self, *args, **kwargs) \
            -> UnaryResponsible | None:
        if len(args) != 1 or len(kwargs) > 0:
            return None

        (a,) = args
        if self.classesA is not None and \
                not isinstance(a, self.classesA):
            """ *a* is not an instance of *self.classesA*, and *a*
            is not accepted anyhow (:attr:`classesA` is not None).
            *Only* in case that *a* is not accepted anyhow, it can
            be rejected. """
            return None  # Reject the arguments.
        """ Else, *a* is accepted.  Either it is an instance of
        *self.classesA*, or it is accepted anyhow. """
        return self.definition


class BinaryImplementation(Operator[BinaryResponsible]):
    """ A :class:`BinaryImplementation` accepts exactly two
    positional arguments.  The *acceptance* decision is based on the
    *operand types*. """

    def __init__(self,
                 definition: BinaryResponsible, *,
                 name: str | None = None,
                 superordinate: Operator | None = None,
                 classA: type | None = None,
                 classesA: tuple[()] | tuple[type, ...]
                           | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None):
        """ *classA* & *classesA* define the accepted *first*
        operands, *classB* & *classesB* pertain to the *second*
        operand. """

        if name is None:
            name = str(definition)
        Operator.__init__(self, name, superordinate=superordinate)

        if classA is not None:
            classesA = (classA,)
        if classB is not None:
            classesB = (classB,)

        (self.classesA, self.classesB) = (classesA, classesB)
        self.definition = definition

    def __repr__(self) -> str:
        return f"<{self.description} Binary Implementation>"

    def responsible(self, *args, **kwargs) \
            -> BinaryResponsible | None:
        if len(args) != 2 or len(kwargs) > 0:
            return None

        (a, b) = args
        if self.classesA is not None and \
                not isinstance(a, self.classesA):
            return None
        if self.classesB is not None and \
                not isinstance(b, self.classesB):
            return None
        return self.definition


class CommutingBinaryImplementation(BinaryImplementation):
    """ The :class:`CommutingBinaryImplementation` is a
    :class:`BinaryImplementation` which accepts its arguments also
    *in reverse order*. """

    def __repr__(self) -> str:
        return (f"<{self.description} "
                "Commuting Binary Implementation>")

    def responsible(self, *args, **kwargs) \
            -> BinaryResponsible | None:
        if len(args) != 2 or len(kwargs) > 0:
            return None

        (a, b) = args
        definition = BinaryImplementation.responsible(self, a, b)
        if definition is not None:
            return definition

        reverse_definition = \
            BinaryImplementation.responsible(self, b, a)
        if reverse_definition is not None:
            return lambda B, A: reverse_definition(A, B)


class Priop[Responsible: Callable](Operator[Responsible]):
    """ A :class:`Priop` is an :class:`Operator`, which is defined
    by a set of associated other :class:`Operators`.

    New associated :class:`Operators` are added via
    :meth:`register`. """

    def __init__(self, name: str, *,
                 superordinate: Operator | None = None):
        Operator.__init__(self, name,
                          superordinate=superordinate)
        self.operators: list[Operator[Responsible]] = []

    def __repr__(self):
        return f"<{self.description} Priop>"

    #
    # Registration ...
    #

    def register(self, operator: Operator[Responsible]) -> None:
        """ For each subordinate of *self*, it is investigated if
        *operator* has an subordinate with a *name* equal to the
        name of the subordinate in *self*.  In this case, the
        *registration* will recurse into this pair of subordinates.
        """

        self.operators.insert(0, operator)

        for subordinate in self.subordinates:
            suboperator: Operator | None = \
                operator.find_subordinate(subordinate.name)
            if suboperator is not None:
                subordinate.register(suboperator)

    def responsible(self, *args, **kwargs) -> Responsible | None:
        """ Each :class:`Operator` registered is asked in turn for
        a responsible callable, and the first one found in this way
        is returned. """

        for operator in self.operators:
            responsible: Responsible | None = \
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

    def __init__(self,
                 priop: Priop[UnaryResponsible],
                 operand: Any):
        self.priop = priop
        self.operand = operand

    def __call__(self) -> Any:
        return self.priop.implement(self.operand)

    def __repr__(self) -> str:
        return f"<{self.priop.description} Unary Call Composer>"

class BinaryPriopCallComposer:
    """ :class:`BinaryPriopCallComposer` composes a call of
    :meth:`Priop.implement` by storing the :class:`Priop` and the
    first operand.  The first positional argument of
    :meth:`__call__` is used together with the stored operand to
    call the :class:`Priop`."""

    def __init__(self,
                 priop: Priop[BinaryResponsible],
                 operand: Any):
        self.priop = priop
        self.operand = operand

    def __call__(self, other) -> Any:
        return self.priop.implement(self.operand, other)

    def __repr__(self) -> str:
        return f"<{self.priop.description} Binary Call Composer>"

class ReverseBinaryPriopCallComposer:
    """ :class:`BinaryReversePriopCallComposer` works in the same
    way as the :class:`BinaryPriopCallComposer`, just that the two
    operands for :meth:`Priop.implement` are reversed. """

    def __init__(self, priop: Priop[BinaryResponsible], operand):
        self.priop = priop
        self.operand = operand

    def __call__(self, other) -> Any:
        return self.priop.implement(other, self.operand)

    def __repr__(self) -> str:
        return (f"<{self.priop.description} "
                "Reverse-Binary Call Composer>")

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
    def __init__(self, priop: Priop[UnaryResponsible]):
        self.priop = priop

    def __get__(self, instance: Any, owner: type):
        return UnaryPriopCallComposer(priop=self.priop,
                                      operand=instance)

    def __repr__(self) -> str:
        return f"<{self.priop.description} Unary Combinator>"

class BinaryPriopCombinator:
    """ Instances of this class are stored in place of the decorated
    methods.  The class is working as a descriptor.  When retrieved,
    it returns the :class:`BinaryPriopCallComposer` which can be
    called with the original arguments. """

    def __init__(self, priop: Priop[BinaryResponsible]):
        self.priop = priop

    def __get__(self, instance, owner):
        return BinaryPriopCallComposer(priop=self.priop,
                                       operand=instance)

    def __repr__(self) -> str:
        return f"<{self.priop.description} Binary Combinator>"

class ReverseBinaryPriopCombinator:
    def __init__(self, priop: Priop[BinaryResponsible]):
        self.priop = priop

    def __get__(self, instance, owner):
        return ReverseBinaryPriopCallComposer(priop=self.priop,
                                              operand=instance)

    def __repr__(self) -> str:
        return (f"<{self.priop.description} "
                "Reverse-Binary Combinator>")

#
# :class:`Operators` for use with methods as the calculation
# implementation, most important with Python operator overloads ...
#
# These :class:`Operators` need to be *finalised* by
# :meth:`finalise`.  This last step defines the class of the first
# operand accepted.
#

class NativeImplementation(Protocol):
    finalise: Callable[[type], None]


class NativeUnaryImplementation(Operator[UnaryResponsible]):
    """ An :class:`Operator` which is defined by the functionlity of
    a specific callable taking one single argument. """

    def __init__(self, definition: UnaryResponsible, *,
                 name: str | None = None):
        if name is None:
            name = str(definition)
        Operator.__init__(self, name)

        self.cls: tuple[()] | type = ()
        self.definition = definition

    def __repr__(self) -> str:
        return (f"<{self.description} "
                "Native Unary Implementation>")

    def responsible(self, *args, **kwargs) \
            -> UnaryResponsible | None:
        if len(args) != 1 or len(kwargs) > 0:
            return None

        (a,) = args
        if isinstance(a, self.cls):
            return self.definition

    def finalise(self, cls: type):
        self.cls = cls


class NativeBinaryImplementation(Operator[BinaryResponsible]):
    def __init__(self, definition: BinaryResponsible, *,
                 name: str | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None,
                 mirror_classA: bool | None = None):
        """ With *mirror_classA* true, *classA* will be accepted for
        the second operand, additionally to the specifications via
        *classB* and *classesB*. """

        if name is None:
            name = str(definition)
        Operator.__init__(self, name)

        if classB is not None:
            classesB = (classB,)
        if mirror_classA is None:
            mirror_classA = False

        if mirror_classA and classesB is None:
            # In this case, *only* the mirrored situation shall be
            # accepted:
            classesB = ()

        self.classA: tuple[()] | type = ()
        self.classesB: tuple[()] | tuple[type, ...] \
                       | None = classesB
        self.mirror_classA: bool = mirror_classA
        self.definition = definition

    def __repr__(self) -> str:
        return (f"<{self.description} "
                "Native Binary Implementation>")

    def responsible(self, *args, **kwargs) \
            -> BinaryResponsible | None:
        if len(args) != 2 or len(kwargs) > 0:
            return None

        (a, b) = args

        if not isinstance(a, self.classA):
            return None

        if self.mirror_classA and isinstance(b, self.classA):
            return self.definition
        if self.classesB is None or isinstance(b, self.classesB):
            return self.definition

    def finalise(self, cls: type):
        self.classA = cls


class NativeReverseBinaryImplementation(
        Operator[BinaryResponsible]):
    def __init__(self, definition: BinaryResponsible, *,
                 name: str | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None,
                 mirror_classA: bool | None = None):
        """ On :meth:`calculate` time, the arguments ``(a, b)``
        handed over will be passed on to the *definition* as ``(b,
        a)``.

        The first operand given via *args* is the *second* one for
        the :attr:`definition`; the *first* argument for
        :attr:`definition` is the *second* argument for
        :meth:`responsible`. """

        if name is None:
            name = str(definition)
        Operator.__init__(self, name)

        if classB is not None:
            classesB = (classB,)
        if mirror_classA is None:
            mirror_classA = False

        if mirror_classA and classesB is None:
            classesB = ()

        self.classA: tuple[()] | type = ()
        self.classesB: tuple[()] | tuple[type, ...] \
                       | None = classesB
        self.mirror_classA: bool = mirror_classA
        self.revdefinition = lambda a, b: definition(b, a)

    def __repr__(self) -> str:
        return (f"<{self.description} "
                "Native Reverse-Binary Implementation")

    def responsible(self, *args, **kwargs) \
            -> BinaryResponsible | None:
        if len(args) != 2 or len(kwargs) > 0:
            return None

        (a, b) = args

        if not isinstance(b, self.classA):
            return None

        if self.mirror_classA and isinstance(a, self.classA):
            return self.revdefinition
        if self.classesB is None or isinstance(a, self.classesB):
            return self.revdefinition

        return None

    def finalise(self, cls: type):
        self.classA = cls


class NativeCommutingBinaryImplementation(
        NativeBinaryImplementation):
    """ The :class:`NativeCommutingBinaryImplementation` implements
    a binary operation, which shall be commuting, by a native Python
    operator overload (or any other suitable method).  When there is
    a definition responsible for an operand pair ``(A, B)``, this
    definition will be used, but if no such definition is found, a
    responsible for ``(B, A)`` is seeked for.  When here a
    definition is found, a closure will be returned, which hands
    over the operands *in reverse order* to the definition. """

    def __repr__(self) -> str:
        return (f"<{self.description} "
                "Native Commuting Binary Implementation>")

    def responsible(self, *args, **kwargs) \
            -> BinaryResponsible | None:
        if len(args) != 2 or len(kwargs) > 0:
            return None

        (a, b) = args

        definition = \
            NativeBinaryImplementation.responsible(self, a, b)
        if definition is not None:
            return definition

        reverse_definition = \
            NativeBinaryImplementation.responsible(self, b, a)
        if reverse_definition is not None:
            return lambda B, A: reverse_definition(A, B)


class NativeCommutingReverseBinaryImplementation(
        NativeReverseBinaryImplementation):
    """ This class is identical to
    :class:`NativeCommutingBinaryImplementation`, but is built on
    top of :class:`NativeReverseBinaryImplementation`, not on
    :class:`NativeBinaryImplementation. """

    def __repr__(self) -> str:
        return (f"<{self.description} "
                "Native Commuting Reverse-Binary Implementation>")

    def responsible(self, *args, **kwargs) \
            -> BinaryResponsible | None:
        if len(args) != 2 or len(kwargs) > 0:
            return None

        (a, b) = args

        definition = \
            NativeReverseBinaryImplementation.responsible(self,
                                                          a, b)
        if definition is not None:
            return definition

        reverse_definition = \
            NativeReverseBinaryImplementation.responsible(self,
                                                          b, a)
        if reverse_definition is not None:
            return lambda B, A: reverse_definition(A, B)

#
# Operator finalisation ...
#
# At definition time, the class holding a Python operator overload
# cannot be ascertained, so we call :meth:`finalise` of the
# corresponding :class:`Operator` objects with the holding class as
# argument.
#

class OperatorFinalisation:
    def __init__(self):
        self.waitinglists: \
            dict[int, list[NativeImplementation]] = {}
                # {thread ident: items to finalise}

    def enqueue(self, operator: NativeImplementation):
        ident: int | None = threading.current_thread().ident
        assert ident is not None

        self.waitinglists.setdefault(ident, [])
        self.waitinglists[ident].append(operator)

    def pop(self):
        ident: int | None = threading.current_thread().ident
        assert ident is not None

        if ident in self.waitinglists:
            return self.waitinglists.pop(ident)
        else:
            return []

operatorfinalisation = OperatorFinalisation()

# The decorator used to decorate classes holding :class:`Operators`,
# finalising those :class:`Operators` with the class decorated ...

def operandclass(cls: type) -> type:
    for operator in operatorfinalisation.pop():
        operator.finalise(cls)
    return cls

#
# Userspace decorators to be used with methods defining the
# functionality ...
#
# Use like this:
#
#   @operandclass
#   class Operand:
#
#       @Unary(priops2.negative)
#       def __neg__(self):
#           ...
#
#       @Binary(priops2.add, mirror_classA=True)
#       def __add__(self, other):
#           ...
#
# With code like this in place, calling e.g. :meth:`Operand.__add__`
# will recurse into :attr:`priops2.add`, and the implementing
# methods (here, :meth:`__neg__` and :meth:`__add__`) are registered
# at the respective :class:`Priop` as implementations.
#

class Unary:
    """ The :class:`Priop` where the decorated function shall be
    registered at is given on initialisation time.  The object
    resulting from the decoration will hand over the operation to
    that :class:`Priop`.  The *decorated function* in turn is
    *registered* at the :class:`Priop`. """

    def __init__(self, priop: Priop[UnaryResponsible], *,
                 name: str | None = None):
        self.priop = priop
        self.name = name

    def __call__(self, method: UnaryResponsible) \
            -> UnaryPriopCombinator:
        """ The instance resulting from decoration is stored in
        place of the decorated method. """

        operator = NativeUnaryImplementation(
            definition=method, name=self.name)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return UnaryPriopCombinator(priop=self.priop)

    def __repr__(self) -> str:
        return f"<{self.priop.description} Unary Decorator>"

class Binary:
    def __init__(self, priop: Priop[BinaryResponsible], *,
                 name: str | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None,
                 mirror_classA: bool | None = None):
        self.priop = priop
        self.name = name
        self.classB = classB
        self.classesB = classesB
        self.mirror_classA = mirror_classA

    def __call__(self, method: BinaryResponsible) \
            -> BinaryPriopCombinator:
        operator = NativeBinaryImplementation(
            definition=method, name=self.name,
            classB=self.classB, classesB=self.classesB,
            mirror_classA=self.mirror_classA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return BinaryPriopCombinator(priop=self.priop)

    def __repr__(self) -> str:
        return f"<{self.priop.description} Binary Decorator>"

class ReverseBinary:
    def __init__(self, priop: Priop[BinaryResponsible], *,
                 name: str | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None,
                 mirror_classA: bool | None = None):
        self.priop = priop
        self.name = name
        self.classB = classB
        self.classesB = classesB
        self.mirror_classA = mirror_classA

    def __call__(self, method: BinaryResponsible) \
            -> ReverseBinaryPriopCombinator:
        operator = NativeReverseBinaryImplementation(
            definition=method, name=self.name,
            classB=self.classB, classesB=self.classesB,
            mirror_classA=self.mirror_classA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return ReverseBinaryPriopCombinator(priop=self.priop)

    def __repr__(self) -> str:
        return (f"<{self.priop.description} "
                "Reverse-Binary Decorator>")

class CommutingBinary:
    def __init__(self, priop: Priop[BinaryResponsible], *,
                 name: str | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None,
                 mirror_classA: bool | None = None):
        self.priop = priop
        self.name = name
        self.classB = classB
        self.classesB = classesB
        self.mirror_classA = mirror_classA

    def __call__(self, method: Callable[[Any, Any], Any]) \
            -> BinaryPriopCombinator:
        operator = NativeCommutingBinaryImplementation(
            definition=method, name=self.name,
            classB=self.classB, classesB=self.classesB,
            mirror_classA=self.mirror_classA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return BinaryPriopCombinator(priop=self.priop)

    def __repr__(self) -> str:
        return (f"<{self.priop.description} "
                "Commuting Binary Decorator>")

class CommutingReverseBinary:
    def __init__(self, priop: Priop[BinaryResponsible], *,
                 name: str | None = None,
                 classB: type | None = None,
                 classesB: tuple[()] | tuple[type, ...]
                           | None = None,
                 mirror_classA: bool | None = None):
        self.priop = priop
        self.name = name
        self.classB = classB
        self.classesB = classesB
        self.mirror_classA = mirror_classA

    def __call__(self, method: BinaryResponsible) \
            -> ReverseBinaryPriopCombinator:
        operator = NativeCommutingReverseBinaryImplementation(
            definition=method, name=self.name,
            classB=self.classB, classesB=self.classesB,
            mirror_classA=self.mirror_classA)
        self.priop.register(operator)
        operatorfinalisation.enqueue(operator)
        return ReverseBinaryPriopCombinator(priop=self.priop)

    def __repr__(self) -> str:
        return (f"<{self.priop.description} "
                "Commuting Reverse-Binary Decorator>")
