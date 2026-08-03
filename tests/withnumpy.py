# Developed since: August 2026

import unittest
from priops2 import add

import priops2.fornumpy


class FornumpyTest(unittest.TestCase):
    def test(self):
        self.assertEqual(add(1, 2), 3)
        with priops2.fornumpy.disabled:
            self.assertEqual(add.implement(1, 2), NotImplemented)
        self.assertEqual(add.implement(1, 2), 3)

        self.assertListEqual(add.accumulate([1, 2, 3]).tolist(),
                             [1, 3, 6])


if __name__ == '__main__':
    unittest.main()
