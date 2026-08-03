# Developed since: August 2026

import unittest
import numpy
from numpy.typing import ArrayLike
from priops2 import operandclass, Binary, ReverseBinary, add
import priops2.fornumpy, priops2.usenumpy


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

    @Binary(add, classesB=(numpy.ndarray, list))
    def __add__(self, other: ArrayLike):
        return self.ndarrayvalue + numpy.asarray(other)

    @ReverseBinary(add, classesB=(numpy.ndarray, list))
    def __radd__(self, other: ArrayLike):
        return numpy.asarray(other) + self.ndarrayvalue


class FornumpyTest(unittest.TestCase):
    def test(self):
        a = PriopsOperand([1, 2])
        b = [42, 43]
        c = numpy.asarray([100, 200])

        self.assertListEqual(
            (a + b).tolist(), [43, 45])
        self.assertListEqual(
            numpy.add(a, b).tolist(), [43, 45])

        self.assertListEqual(
            (b + a).tolist(), [43, 45])
        self.assertListEqual(
            numpy.add(b, a).tolist(), [43, 45])

        self.assertListEqual(
            (a + c).tolist(), [101, 202])
        self.assertListEqual(
            numpy.add(a, c).tolist(), [101, 202])

        self.assertListEqual(
            (c + a).tolist(), [101, 202])
        self.assertListEqual(
            numpy.add(c, a).tolist(), [101, 202])

        d = 'foobar'
        with self.assertRaises(TypeError):
                # operand type(s) all returned NotImplemented from
                # __array_ufunc__
            add.implement(a, d)
        with priops2.usenumpy.disabled:
            self.assertEqual(add.implement(a, d), NotImplemented)


if __name__ == '__main__':
    unittest.main()
