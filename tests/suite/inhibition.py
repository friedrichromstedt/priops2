# Developed since: August 2026

import unittest
from priops2 import Priop, Implementation


class DummyImplementation(Implementation):
    def calculate(self, *args, **kwargs):
        return 42

class MoreRecentDummyImplementation(Implementation):
    def calculate(self, *args, **kwargs):
        return 100


class InhibitionTest(unittest.TestCase):
    def test(self):
        priop = Priop('a-priop')
        implementation = DummyImplementation('an-implementation')
        laterimplementation = \
            MoreRecentDummyImplementation('later-implementation')

        priop.register(implementation)
        priop.register(laterimplementation)

        self.assertEqual(priop.implement(), 100)
        self.assertEqual(priop(), 100)

        priop.inhibits(laterimplementation)

        self.assertEqual(priop.implement(), 42)
        self.assertEqual(priop(), 42)


if __name__ == '__main__':
    unittest.main()
