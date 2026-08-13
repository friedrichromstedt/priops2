# Developed since: August 2026

import unittest
from priops2 import Priop, UnaryImplementation, Binary


class TopOperand:
    pass

class SubOperand(TopOperand):
    pass


class TopImplementation(UnaryImplementation):
    def __init__(self):
        UnaryImplementation.__init__(self, 'top implementation',
                                     definition=lambda a: 1,
                                     classA=TopOperand)

class SubImplementation(UnaryImplementation):
    def __init__(self):
        UnaryImplementation.__init__(self, 'sub implementation',
                                     definition=lambda a: 2,
                                     classA=SubOperand)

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
