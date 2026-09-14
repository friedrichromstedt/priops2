# Developed since: August 2026

import unittest
from priops2 import \
    add, subtract, multiply, \
    Unary, operandclass, \
    UnaryImplementation, BinaryImplementation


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
            self, name='subtractreduce',
            definition=lambda a: 43,
            classA=Operand)

subtract.reduce.register(SubtractReduce())


# Define an implementation of :attr:`mutiply.reduce` part of an rich
# :class:`BinaryImplementation` ...

class MultiplyReduce(UnaryImplementation):
    def __init__(self, superordinate):
        UnaryImplementation.__init__(
            self, name='reduce', definition=lambda a: 44,
            superordinate=superordinate, classA=Operand)

class RichMultiplyImplementation(BinaryImplementation):
    def __init__(self):
        BinaryImplementation.__init__(
            self, name='multiply',
            definition=lambda a, b: -1)

        self.reduce = MultiplyReduce(superordinate=self)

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
