# Developed since: August 2026

import unittest
from priops2 import Priop, Operator


class TopOperand:
    ...

class SubOperand(TopOperand):
    ...


class TopOperator(Operator):
    def __init__(self):
        Operator.__init__(self, 'top operator')

    def accepts(self, a):
        return isinstance(a, TopOperand)

    def calculate(self, a):
        return 1

class SubOperator(Operator):
    def __init__(self):
        Operator.__init__(self, 'sub operator')

    def accepts(self, a):
        return isinstance(a, SubOperand)

    def calculate(self, a):
        return 2

topoperator = TopOperator()
suboperator = SubOperator()

priop = Priop('priop')
priop.register(topoperator)
priop.register(suboperator)


class PriorityTest(unittest.TestCase):
    def test(self):
        self.assertEqual(priop(TopOperand()), 1)
        self.assertEqual(priop(SubOperand()), 2)


if __name__ == '__main__':
    unittest.main()
