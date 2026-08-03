# Developed since: August 2026

import unittest
from priops2 import Priop, \
    Binary, ReverseBinary, operandclass


subtract = Priop('subtract')

@operandclass
class Operand:
    def __init__(self, value):
        self.value = value

    @Binary(subtract, classB=int)
    def __sub__(self, other: int):
        return self.value - other

    @ReverseBinary(subtract, classB=int)
    def __rsub__(self, other: int):
        return other - self.value


class BinaryTest(unittest.TestCase):
    def test(self):
        operand = Operand(42)

        self.assertEqual(operand - 10, 32)
        self.assertEqual(100 - operand, 58)

        self.assertEqual(subtract(operand, 10), 32)
        self.assertEqual(subtract(100, operand), 58)

        with self.assertRaises(TypeError):
            subtract('garbage', 4.2)
        self.assertEqual(subtract.implement('garbage', 4.2),
                         NotImplemented)


if __name__ == '__main__':
    unittest.main()
