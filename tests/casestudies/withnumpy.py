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
                return priops2.fornumpy.add.implement(
                    *inputs, **kwargs)

    @Binary(add, classesB=(numpy.ndarray, list))
    def __add__(self, other: ArrayLike):
        return self.ndarrayvalue + numpy.asarray(other)

    @ReverseBinary(add, classesB=(numpy.ndarray, list))
    def __radd__(self, other: ArrayLike):
        return numpy.asarray(other) + self.ndarrayvalue


class FornumpyTest(unittest.TestCase):
    def test_PriopsOperand(self):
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

    def test_keywords(self):
        a = numpy.asarray([1, 2])
        b = 42
        c = numpy.empty(2)

        priops2.add(a, b, out=c)
        self.assertEqual(c.tolist(), [43, 44])

    def test_subordinates(self):
        a = numpy.asarray([1, 2, 3])
        self.assertEqual(
            priops2.add.accumulate(a).tolist(), [1, 3, 6])

        b = numpy.empty(3)
        priops2.add.accumulate(a, out=b)
        self.assertEqual(b.tolist(), [1, 3, 6])


if __name__ == '__main__':
    unittest.main()
