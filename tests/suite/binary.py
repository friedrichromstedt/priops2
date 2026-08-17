# Developed since: August 2026

import unittest
from priops2 import Priop, operandclass, \
    Binary, ReverseBinary, \
        CommutingBinary, CommutingReverseBinary


subtract = Priop('subtract')
add = Priop('add')
multiply = Priop('multiply')


@operandclass
class Operand:
    def __init__(self, value):
        self.value = value

    # Subtraction ...

    @Binary(subtract, classB=int)
    def __sub__(self, other: int):
        return self.value - other

    @ReverseBinary(subtract, classB=int)
    def __rsub__(self, other: int):
        return other - self.value

    # Addition ...

    @CommutingBinary(add, classB=int)
    def __add__(self, other: int):
        return self.value + other

    # Multiplication ...

    @CommutingReverseBinary(multiply, classB=int)
    def __rmul__(self, other: int):
        return other * self.value


class BinaryTest(unittest.TestCase):
    def test(self):
        operand = Operand(42)

        # Test the subtraction framework ...

        self.assertEqual(operand - 10, 32)
            # Uses :meth:`Operand.__sub__`
        self.assertEqual(100 - operand, 58)
            # Uses :meth:`Operand.__rsub__`

        self.assertEqual(subtract(operand, 10), 32)
        self.assertEqual(subtract(100, operand), 58)

        with self.assertRaises(TypeError):
            subtract('garbage', 4.2)
        self.assertEqual(subtract.implement('garbage', 4.2),
                         NotImplemented)

        # Test the addition framework ...

        self.assertEqual(operand + 10, 52)
        with self.assertRaises(TypeError):
            self.assertEqual(10 + operand, 52)
                # There is no :meth:`Operand.__radd__`
        self.assertEqual(add(operand, 20), 62)
        self.assertEqual(add(20, operand), 62)

        # Test the multiplication framework ...

        self.assertEqual(2 * operand, 84)
        with self.assertRaises(TypeError):
            self.assertEqual(operand * 2, 84)
        self.assertEqual(multiply(2, operand), 84)
        self.assertEqual(multiply(operand, 2), 84)


if __name__ == '__main__':
    unittest.main()
