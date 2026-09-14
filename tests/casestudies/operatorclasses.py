# Developed since: August 2026

import unittest
from priops2 import Priop, \
    UnaryImplementation, CommutingBinaryImplementation


priop = Priop(name='a-priop')

class AnOperand:
    def __init__(self, a, b):
        self.a, self.b = a, b

class AnImplementation(UnaryImplementation):
    def __init__(self):
        UnaryImplementation.__init__(
            self, name='an-implementation',
            definition=self.produce,
            classA=AnOperand)

    def produce(self, operand):
        return operand.a + operand.b

priop.register(AnImplementation())


binarypriop = Priop(name='another-priop')

class AnotherImplementation(CommutingBinaryImplementation):
    def __init__(self):
        CommutingBinaryImplementation.__init__(
            self, name='another-implementation',
            definition=self.produce,
            classA=AnOperand,
            classesB=(int, float))

    def produce(self, operand, number):
        return AnOperand(operand.a * number, operand.b * number)

binarypriop.register(AnotherImplementation())


class Test(unittest.TestCase):
    def test_unary(self):
        operand = AnOperand(42, 10)

        self.assertEqual(priop(operand), 52)
        self.assertEqual(priop.implement(operand), 52)
        with self.assertRaises(TypeError):
            priop(1.0)
        self.assertEqual(priop.implement(1.0), NotImplemented)

    def test_binary(self):
        operand = AnOperand(10, 20)

        result = binarypriop(operand, 1.5)
        self.assertEqual(result.a, 15.0)
        self.assertEqual(result.b, 30.0)

        revresult = binarypriop(10, operand)
        self.assertEqual(revresult.a, 100)
        self.assertEqual(revresult.b, 200)


if __name__ == '__main__':
    unittest.main()
