# Developed since: August 2026

from typing import Any
from collections.abc import Callable
import threading
import numpy
from .core import Implementation
from .vendor import RichPriop, VendorPriop, \
    add as vendoradd
from .usenumpy import activation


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
