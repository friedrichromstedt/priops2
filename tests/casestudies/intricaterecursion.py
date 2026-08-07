# Developed since: August 2026

import unittest
import numpy
import priops2
from priops2 import UnaryImplementation
import priops2.fornumpy


class OperandA:
    def __array_ufunc__(self, ufunc, method, arg):
        print("Entering OperandA.__array_ufunc__")
        return priops2.fornumpy.reciprocal.implement(self)


class OperandB:
    def __array_ufunc__(self, ufunc, method, arg):
        print("Entering OperandB.__array_ufunc__")
        return priops2.fornumpy.reciprocal.implement(10.0)


class ReciprocalImplementation(UnaryImplementation):
    def __init__(self):
        UnaryImplementation.__init__(self, 'Weird-Reciprocal',
                                     classA=OperandA)

    def calculate(self, a):
        print("Entering ReciprocalImplementation.calculate")
        return numpy.reciprocal(OperandB())

priops2.reciprocal.register(ReciprocalImplementation())


class Test(unittest.TestCase):
    def test_provoke(self):
        print(priops2.fornumpy.reciprocal.implement(10.0))
            # -> ReciprocalImplementation does not match
            # -> The numpy ufunc `numpy.reciprocal` in invoked
            #    and returns 0.1.
        print("----")
        print(numpy.reciprocal(OperandA()))
            # -> numpy.reciprocal calls
            #    :meth:`OperandA.__array_ufunc__`
            # -> priops.fornumpy.reciprocal.implement is called with
            #    an OperandA
            # -> ReciprocalImplementation matches and calls
            #    numpy.reciprocal with an OperandB
            # -> numpy.reciprocal calls OperandB.__array_ufunc__
            # -> OperandB.__array_ufunc__ calls
            #    priops2.reciprocal.implement with argument 10.0
            # -> priops.fornumpy.reciprocal is inhibited and returns
            #    NotImplemented, so that numpy.reciprocal (called
            #    with the OperandB) raises a :class:`TypeError`.
            #
            # But priops.reciprocal.implement called with argument
            # 10.0 *should* call numpy.reciprocal(10.0) and *should*
            # return 0.1.


if __name__ == '__main__':
    unittest.main()
