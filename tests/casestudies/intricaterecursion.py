# Developed since: August 2026

import unittest
import numpy
import priops2
from priops2 import UnaryImplementation
import priops2.fornumpy


class OperandA:
    def __array_ufunc__(self, ufunc, method, arg):
        return priops2.fornumpy.reciprocal.implement(self)


class OperandB:
    def __array_ufunc__(self, ufunc, method, arg):
        return priops2.fornumpy.reciprocal.implement(10.0)


class ReciprocalImplementation(UnaryImplementation):
    def __init__(self):
        UnaryImplementation.__init__(
            self, name='Weird-Reciprocal',
            definition=lambda a: numpy.reciprocal(OperandB()),
            classA=OperandA)

priops2.reciprocal.register(ReciprocalImplementation())


class Test(unittest.TestCase):
    def test_provoke(self):
        self.assertIs(priops2.fornumpy.reciprocal.implement(10.0),
                      NotImplemented)
            # The :class:`ReciprocalImplementation` does not match,
            # and recursion into ``numpy.reciprocal`` is
            # *suppressed*, so ``NotImplemented`` is returned.
        with self.assertRaises(TypeError):
            numpy.reciprocal(OperandA())
            # -> ``numpy.reciprocal`` calls
            #    :meth:`OperandA.__array_ufunc__`
            # -> ``priops.fornumpy.reciprocal.implement`` is called
            #    with an :class:`OperandA`
            # -> The :class:`ReciprocalImplementation`` matches and
            #    calls numpy.reciprocal with an :class:`OperandB`
            # -> numpy.reciprocal calls
            #    :meth:`OperandB.__array_ufunc__`
            # -> :meth:`OperandB.__array_ufunc__` calls
            #    ``priops2.fornumpy.reciprocal.implement`` with
            #    argument 10.0
            # -> ``numpy.reciprocal`` is *suppressed*, and the
            #    :class:`ReciprocalImplementation` does not match,
            #    so ``NotImplemented`` is returned.
            # -> ``numpy.reciprocal`` (called with the
            #    :class:`OperandB`) raises a :class:`TypeError`.


if __name__ == '__main__':
    unittest.main()
