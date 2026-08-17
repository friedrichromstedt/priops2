# Developed since: August 2026

from typing import Any
import unittest
from priops2 import Priop, operandclass, \
    Binary, ReverseBinary, CommutingBinary


op = Priop('op')


@operandclass
class Operand:

    @Binary(op)
    def opanything(self, other: Any):
        return 42

    @Binary(op, classB=int)
    def opint(self, other: int):
        return 'int'

    @Binary(op, classesB=(float, str))
    def opfloatstr(self, other: float | str):
        return 'floatstr'

    @Binary(op, classesB=())
    def opnothing(self, other):
        return 'nothing'


@operandclass
class RevOperand:

    @ReverseBinary(op)
    def anythingop(self, other: Any):
        return 43

    @ReverseBinary(op, classB=int)
    def intop(self, other: int):
        return 'revint'

    @ReverseBinary(op, classesB=(float, str))
    def floatstrop(self, other: float | str):
        return 'revfloatstr'


@operandclass
class CommutingOperand:

    @CommutingBinary(op)
    def oanythingp(self, other: Any):
        return 44

    @CommutingBinary(op, classB=int)
    def oinp(self, other: int):
        return 'xintx'

    @CommutingBinary(op, classesB=(float, str))
    def ofloatstrp(self, other: float | str):
        return 'xfloatstrx'


class AcceptanceTest(unittest.TestCase):
    def test_acceptance(self):
        operand = Operand()

        self.assertEqual(op(operand, 1.0), 'floatstr')
        self.assertEqual(op(operand, 'foo'), 'floatstr')
        self.assertEqual(op(operand, 10), 'int')
        self.assertEqual(op(operand, [1, 2]), 42)
        with self.assertRaises(TypeError):
            op(10, operand)

        revoperand = RevOperand()
        self.assertEqual(op(1.2, revoperand), 'revfloatstr')
        self.assertEqual(op('x', revoperand), 'revfloatstr')
        self.assertEqual(op(1, revoperand), 'revint')
        self.assertEqual(op([1, 2], revoperand), 43)
        with self.assertRaises(TypeError):
            op(revoperand, 'blah')

        coperand = CommutingOperand()
        self.assertEqual(op(coperand, 2.0), 'xfloatstrx')
        self.assertEqual(op(coperand, ''), 'xfloatstrx')
        self.assertEqual(op(coperand, -1), 'xintx')
        self.assertEqual(op(coperand, []), 44)
        self.assertEqual(op(2.0, coperand), 'xfloatstrx')
        self.assertEqual(op('', coperand), 'xfloatstrx')
        self.assertEqual(op(-1, coperand), 'xintx')
        self.assertEqual(op([], coperand), 44)


if __name__ == '__main__':
    unittest.main()
