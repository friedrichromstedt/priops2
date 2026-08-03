# Developed since: August 2026

import unittest
from priops2 import Priop, Implementation


class TopOperand:
    ...

class SubOperand(TopOperand):
    ...


class TopImplementation(Implementation):
    def __init__(self):
        Implementation.__init__(self, 'top implementation')

    def accepts(self, a):
        return isinstance(a, TopOperand)

    def calculate(self, a):
        return 1

class SubImplementation(Implementation):
    def __init__(self):
        Implementation.__init__(self, 'sub Iimplementation')

    def accepts(self, a):
        return isinstance(a, SubOperand)

    def calculate(self, a):
        return 2

topimplementation = TopImplementation()
subimplementation = SubImplementation()

priop = Priop('priop')
priop.register(topimplementation)
priop.register(subimplementation)


class PriorityTest(unittest.TestCase):
    def test(self):
        self.assertEqual(priop(TopOperand()), 1)
        self.assertEqual(priop(SubOperand()), 2)


if __name__ == '__main__':
    unittest.main()
