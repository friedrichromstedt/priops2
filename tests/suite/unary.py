# Developed since: August 2026

import unittest
from priops2 import Priop, operandclass, Unary


unarypriop = Priop('unaryop')

@operandclass
class Operand:
    @Unary(unarypriop)
    def unaryop(self):
        return 42


class UnaryTest(unittest.TestCase):
    def test(self):
        operand = Operand()

        self.assertEqual(unarypriop(operand), 42)
        self.assertEqual(operand.unaryop(), 42)

        with self.assertRaises(TypeError):
            unarypriop('foo')
        self.assertEqual(unarypriop.implement('foo'),
                         NotImplemented)


if __name__ == '__main__':
    unittest.main()
