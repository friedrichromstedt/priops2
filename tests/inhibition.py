# Developed since: August 2026

import unittest
from priops2 import Priop, Operator


class DummyOperator(Operator):
    def calculate(self, *args, **kwargs):
        return 42


class InhibitionTest(unittest.TestCase):
    def test(self):
        priop = Priop('a-priop')
        operator = DummyOperator('an-operator')

        priop.register(operator)

        self.assertEqual(priop.implement(), 42)
        self.assertEqual(priop(), 42)

        with priop:
            self.assertEqual(priop.implement(), NotImplemented)
            with self.assertRaises(RuntimeError):
                priop()


if __name__ == '__main__':
    unittest.main()
