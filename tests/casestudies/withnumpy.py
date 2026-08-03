# Developed since: August 2026

import unittest
import numpy
from numpy.typing import ArrayLike
from priops2 import operandclass, Binary, ReverseBinary, add
import priops2.fornumpy


@operandclass
class PriopsOperand:
    def __init__(self, value: ArrayLike):
        self.ndarrayvalue = numpy.asarray(value)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc is numpy.add:
            if method == '__call__':
                if len(inputs) != 2:
                    return NotImplemented
                a, b = inputs
                return priops2.fornumpy.add.implement(a, b)

    @Binary(add, classB=object)
    def __add__(self, other: ArrayLike):
        return self.ndarrayvalue + numpy.asarray(other)

    @ReverseBinary(add, classB=object)
    def __radd__(self, other: ArrayLike):
        return numpy.asarray(other) + self.ndarrayvalue


class FornumpyTest(unittest.TestCase):
    def test(self):
        a = PriopsOperand([1, 2])
        b = [42, 43]
        c = numpy.asarray([100, 200])

        print(a + b)


if __name__ == '__main__':
    unittest.main()
