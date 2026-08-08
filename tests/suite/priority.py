# Developed since: August 2026

import unittest
from priops2 import Priop, Implementation


class TopOperand:
    pass

class SubOperand(TopOperand):
    pass


class TopImplementation(Implementation):
    def __init__(self):
        Implementation.__init__(self, 'top implementation',
                                definition=lambda a: 1)

    def accepts(self, a):
        return isinstance(a, TopOperand)

class SubImplementation(Implementation):
    def __init__(self):
        Implementation.__init__(self, 'sub implementation',
                                definition=lambda a: 2)

    def accepts(self, a):
        return isinstance(a, SubOperand)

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
