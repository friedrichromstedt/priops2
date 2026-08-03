# Developed since: August 2026

import unittest
from priops2.core import Implementation, Priop

#
# Implementations ...
#

class Addition(Implementation):
    def __init__(self):
        Implementation.__init__(self, name='addition')

    def calculate(self, a, b):
        return a + b


class AdditionReduce(Implementation):
    def __init__(self, addition):
        Implementation.__init__(self, name='reduce',
                                superordinate=addition)

    def calculate(self, operands):
        return sum(operands)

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
        addition_reduce = AdditionReduce(addition)

        self.assertEqual(
            addition.description, 'addition')
        self.assertEqual(
            addition_reduce.description, 'reduce of addition')

        self.assertListEqual(
            addition_reduce.subordinates, [])
        self.assertListEqual(
            addition.subordinates, [addition_reduce])

        self.assertEqual(
            addition(42, 1), 43)
        self.assertEqual(
            addition_reduce([1, 2, 3]), 6)

    def test_priops(self):
        additionop = Addition()
        additionreduceop = AdditionReduce(additionop)

        additionpriop = AdditionPriop()
        additionpriop.register(additionop)

        self.assertEqual(
            additionpriop.reduce([1, 2, 3]), 6)

        self.assertEqual(
            additionpriop.reduce.description, 'reduce of addition')


if __name__ == '__main__':
    unittest.main()
