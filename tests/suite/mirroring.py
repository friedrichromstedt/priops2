# Developed since: August 2026

from __future__ import annotations
import unittest
from priops2 import Priop, operandclass, Binary


op = Priop('op')


@operandclass
class Operand:

    @Binary(op)
    def acceptanything(self, other):
        return 1

    @Binary(op, mirror_classA=True)
    def acceptonlyclassA(self, other: Operand):
        return 2


class MirroringTest(unittest.TestCase):
    def test_mirroring(self):
        operand = Operand()

        self.assertEqual(op(operand, operand), 2)
        self.assertEqual(op(operand, 10), 1)

if __name__ == '__main__':
    unittest.main()
