# Developed since: August 2026

import unittest
from priops2.core import \
    UnaryImplementation, BinaryImplementation, Priop

#
# Implementations ...
#

class AdditionReduce(UnaryImplementation):
    def __init__(self, addition):
        UnaryImplementation.__init__(self, name='reduce',
                                     definition=sum,
                                     superordinate=addition)

class Addition(BinaryImplementation):
    def __init__(self):
        BinaryImplementation.__init__(self, name='addition',
                                      definition=lambda a, b: a + b)

        self.reduce = AdditionReduce(self)

#
# Priops ...
#

class AdditionReducePriop(Priop):
    def __init__(self, superordinate: Priop):
        Priop.__init__(self, name='reduce',
                       superordinate=superordinate)

class AdditionPriop(Priop):
    def __init__(self):
        Priop.__init__(self, name='addition')

        self.reduce = AdditionReducePriop(self)

#
# Test of Application ...
#

class HierarchyTest(unittest.TestCase):
    def test_operators(self):
        addition = Addition()

        self.assertEqual(
            addition.description, 'addition')
        self.assertEqual(
            addition.reduce.description, 'reduce of addition')

        self.assertListEqual(
            addition.reduce.subordinates, [])
        self.assertListEqual(
            addition.subordinates, [addition.reduce])

        self.assertEqual(
            addition(42, 1), 43)
        self.assertEqual(
            addition.reduce([1, 2, 3]), 6)

    def test_priops(self):
        additionop = Addition()

        additionpriop = AdditionPriop()
        additionpriop.register(additionop)

        self.assertEqual(
            additionpriop.reduce([1, 2, 3]), 6)

        self.assertEqual(
            additionpriop.reduce.description, 'reduce of addition')


if __name__ == '__main__':
    unittest.main()
