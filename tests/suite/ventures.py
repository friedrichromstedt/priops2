# Developed since: August 2026

import unittest
from priops2.core import Operator
from priops2.core import Venture, numpy_suppression
from priops2.fornumpy import withbarrier


class UnaryOp(Operator):
    def __init__(self):
        Operator.__init__(self, 'unary-op')

    @withbarrier
    def responsible(self, x):
        return lambda arg: 42

# class OptOutOperand:
#     __array_ufunc__ = None


class VentureTest(unittest.TestCase):
    def test_suppression(self):
        op = UnaryOp()

        with Venture():
            self.assertIsNotNone(op.responsible(1))

            with numpy_suppression:
                self.assertIsNone(op.responsible(1))

                with numpy_suppression:
                    self.assertIsNone(op.responsible(1))

                    with Venture():
                        self.assertIsNotNone(op.responsible(1))

                    self.assertIsNone(op.responsible(1))
                self.assertIsNone(op.responsible(1))
            self.assertIsNotNone(op.responsible(1))

    def test_optout(self):
        op = UnaryOp()

        with Venture():
            self.assertIsNotNone(op.responsible(1))
            # self.assertIsNone(op.responsible(OptOutOperand()))


if __name__ == '__main__':
    unittest.main()
