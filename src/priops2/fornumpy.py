# Developed since: August 2026

from typing import Any
from collections.abc import Callable
import threading
import numpy
from .core import Implementation
from .vendor import RichPriop, VendorPriop, \
    add as vendoradd

"""
class AddOperator(Operator):
    def __init__(self):
        Operator.__init__(self, name='add')

    def accepts(self, *args,
                out=None, where=None, casting=None, order=None,
                dtype=None, subok=None, **kwargs) -> bool:
        if len(args) != 2 or len(kwargs) > 0:
            return False
        return True

    def calculate(self, *args, **kwargs):
        return numpy.add(*args, **kwargs)
"""

class Activation:
    def __init__(self):
        self.activations: dict[int, list[bool]] = {}
        self.default_activation: bool = True

    def is_set(self) -> bool:
        ident = threading.current_thread().ident
        assert ident is not None

        if ident in self.activations:
            stack = self.activations[ident]
            return stack[-1]
        else:
            return self.default_activation

    def default_state(self, state: bool):
        self.default_activation = state

    def enterstate(self, state: bool):
        ident = threading.current_thread().ident
        assert ident is not None

        self.activations.setdefault(ident, [])
        self.activations[ident].append(state)

    def leavestate(self):
        ident = threading.current_thread().ident
        assert ident is not None

        self.activations[ident].pop()
        if len(self.activations[ident]) == 0:
            del self.activations[ident]

activation = Activation()

def default_enable():
    activation.default_state(True)
def default_disable():
    activation.default_state(False)

class State:
    def __init__(self, activation: Activation, state: bool):
        self.activation = activation
        self.state = state

    def __enter__(self):
        self.activation.enterstate(self.state)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.activation.leavestate()

enabled = State(activation=activation, state=True)
disabled = State(activation=activation, state=False)

# Use like this::
#
#   with priops2.fornumpy.enabled:
#       (...)


def withbarrier(fn):
    """ This is a decorator for :meth:`Operator.accepts` methods of
    numpy-related :class:`Operators`.

    When the *activation* is not *set*, the corresponding
    :class:`Operator` won't accept anything.

    When one of the positional arguments features an
    :attr:`__array_ufunc__` attribute which is ``None``, the return
    value will also be ``False``. """

    def decorated(*args, **kwargs):
        if not activation.is_set():
            return False
        for arg in args:
            if hasattr(arg, '__array_ufunc__') and \
                    arg.__array_ufunc__ is None:
                return False
        return fn(*args, **kwargs)

    return decorated

class UfuncAccumulateImplementation(Implementation):
    def __init__(self,
                 accumulate: Callable[[Any], Any],
                 superordinate: BinaryUfuncImplementation):
        Implementation.__init__(self, name='accumulate',
                                superordinate=superordinate)
        self.accumulate = accumulate

    @withbarrier
    def accepts(self, *args,
                axis=None, dtype=None, out=None, **kwargs) -> bool:
        if len(args) != 1 or len(kwargs) > 0:
            return False
        return True

    def calculate(self, *args, **kwargs):
        return self.accumulate(*args, **kwargs)

class BinaryUfuncImplementation(Implementation):
    def __init__(self, name: str, ufunc: numpy.ufunc):
        Implementation.__init__(self, name=name)
        self.ufunc: numpy.ufunc = ufunc

        self.accumulate = UfuncAccumulateImplementation(
            accumulate=ufunc.accumulate,
            superordinate=self)

    @withbarrier
    def accepts(self, *args,
                out=None, where=None, casting=None, order=None,
                dtype=None, subok=None, **kwargs) -> bool:
        if len(args) != 2 or len(kwargs) > 0:
            return False
        return True

    def calculate(self, *args, **kwargs):
        return self.ufunc(*args, **kwargs)


numpyaddimplementation = \
    BinaryUfuncImplementation(name='add', ufunc=numpy.add)
# add.numpypriop.register(numpyaddoperator)


class NumpyPriop(RichPriop):
    def __init__(self, numpyimplementation: Implementation,
                 vendorpriop: VendorPriop):
        RichPriop.__init__(
            self, name=f"ufunc-{numpyimplementation.name}")

        self.register(vendorpriop)
        vendorpriop.numpypriop.register(numpyimplementation)
        self.inhibits(vendorpriop.numpypriop)
            # These three calls recurse into the subordinate
            # :class:`Operators`.


add = NumpyPriop(numpyaddimplementation, vendoradd)


# ufunc_add = RichPriop(name='ufunc add')
# ufunc_add.register(add)
# ufunc_add.inhibits(numpy_add)


"""
class UnaryCallOperator(Operator):
    def __init__(self, name: str,
                 callable: Callable[[Any], Any],
                 superordinate: Operator | None = None):
        Operator.__init__(self, name=name,
                          superordinate=superordinate)
        self.callable = callable

    def calculate(self, a):
        return self.callable(a)

class BinaryCallOperator(Operator):
    def __init__(self, name: str,
                 callable: Callable[[Any, Any], Any],
                 superordinate: Operator | None = None):
        Operator.__init__(self, name=name,
                          superordinate=superordinate)
        self.callable = callable

    def calculate(self, a, b):
        return self.callable(a, b)


class BinaryUfuncOperator(BinaryCallOperator):
    def __init__(self, name: str, ufunc: numpy.ufunc):
        BinaryCallOperator.__init__(self, name=name, callable=ufunc)

        self.reduce = UnaryCallOperator(
            name='reduce', callable=ufunc.reduce,
            superordinate=self)
"""
