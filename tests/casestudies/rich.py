# Developed since: August 2026

import unittest
from priops2 import \
    add, subtract, multiply, \
    Implementation, Unary, operandclass, \
    UnaryImplementation


# Define an implementation of :attr:`add.reduce` by a method  ...

@operandclass
class Operand:
    @Unary(add.reduce)
    def add_reduce(self):
        return 42


# Define an implementation of :attr:`subtract.reduce` by an
# Implementation object ...

class SubtractReduce(UnaryImplementation):
    def __init__(self):
        UnaryImplementation.__init__(
            self, 'subtractreduce', classA=Operand)

    def calculate(self, a: Operand):
        return 43

subtract.reduce.register(SubtractReduce())


# Define an implementation of :attr:`mutiply.reduce` part of an rich
# :class:`Implementation` ...

class MultiplyReduce(UnaryImplementation):
    def __init__(self, superordinate):
        UnaryImplementation.__init__(
            self, 'reduce', superordinate, classA=Operand)

    def calculate(self, a: Operand):
        return 44

class RichMultiplyImplementation(Implementation):
    def __init__(self):
        Implementation.__init__(self, name='multiply')

        self.reduce = MultiplyReduce(superordinate=self)

    def accepts(self, *args, **kwargs):
        # For the sake of this test, we do not need to calculate
        # actual multiplications, only reductions:
        return False

multiply.register(RichMultiplyImplementation())


# Test the registered :class:`Operators` ...

class Test(unittest.TestCase):
    def test(self):
        op = Operand()
        self.assertEqual(add.reduce(op), 42)
        self.assertEqual(subtract.reduce(op), 43)
        self.assertEqual(multiply.reduce(op), 44)

        self.assertEqual(add.reduce.implement(10), NotImplemented)
        with self.assertRaises(TypeError):
            add.reduce(11)


if __name__ == '__main__':
    unittest.main()
