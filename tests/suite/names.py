# Developed since: August 2026

import unittest
import numpy
from priops2.core import \
    Venture, numpy_suppression, \
    BinaryImplementation, \
    Priop, \
    UnaryPriopCallComposer, \
    BinaryPriopCombinator, \
    NativeUnaryImplementation, \
    Binary
from priops2.vendor import \
    BinaryRichPriop, \
    UnaryVendorPriop, BinaryVendorPriop
from priops2.fornumpy import \
    BinaryUfuncImplementation, \
    BinaryNumpyPriop


def unary(a):
    ...

def binary(a, b):
    ...

class NamingTest(unittest.TestCase):
    def test_corenames(self):
        with Venture() as venture:
            self.assertEqual(str(venture),
                "<Venture at numpy suppression level 0>")
            with numpy_suppression:
                self.assertEqual(str(venture),
                    "<Venture at numpy suppression level 1>")
                with numpy_suppression:
                    self.assertEqual(str(venture),
                        "<Venture at numpy suppression level 2>")
            self.assertEqual(str(venture),
                "<Venture at numpy suppression level 0>")

        a1 = BinaryImplementation(
            name='op', definition=binary)
        a2 = BinaryImplementation(
            name='sub', definition=binary, superordinate=a1)

        self.assertEqual(str(a1),
            '<op Binary Implementation>')
        self.assertEqual(str(a2),
            '<sub of op Binary Implementation>')

        priop1 = Priop(name='operation')
        priop2 = Priop(name='sub', superordinate=priop1)

        self.assertEqual(str(priop1), '<operation Priop>')
        self.assertEqual(str(priop2), '<sub of operation Priop>')

        comp = UnaryPriopCallComposer(priop=priop2, operand=42)

        self.assertEqual(str(comp),
            '<sub of operation Unary Call Composer>')

        comb = BinaryPriopCombinator(priop=priop2)

        self.assertEqual(str(comb),
            '<sub of operation Binary Combinator>')

        unaryimpl = NativeUnaryImplementation(definition=unary)

        self.assertEqual(str(unaryimpl),
            f'<{unary} Native Unary Implementation>')
            # <<function unary at 0x12345> Native Unary ...>

        b = Binary(priop=priop2)

        self.assertEqual(str(b),
            f'<sub of operation Binary Decorator>')

    def test_vendornames(self):
        rich = BinaryRichPriop(name='rich-op')

        self.assertEqual(str(rich),
            '<rich-op Binary Rich Priop>')
        self.assertEqual(str(rich.reduce),
            '<reduce of rich-op Priop>')

        vendor = UnaryVendorPriop(name='op')

        self.assertEqual(str(vendor),
            '<op Unary Vendor Priop>')
        self.assertEqual(str(vendor.at),
            '<at of op Priop>')
        self.assertEqual(str(vendor.numpypriophook),
            '<numpy-op Unary Rich Priop>')

    def test_fornumpynames(self):
        binary = BinaryUfuncImplementation(ufunc=numpy.add)

        self.assertEqual(str(binary),
            "<<ufunc 'add'> Binary Ufunc Implementation>")
        self.assertEqual(str(binary.accumulate),
            "<accumulate of <ufunc 'add'> Implementation>")

        numpypriop = BinaryNumpyPriop(
            numpyimplementation=binary,
            vendorpriop=BinaryVendorPriop('op'))

        self.assertEqual(str(numpypriop),
            "<<ufunc 'add'> Binary Numpy Priop>")
        self.assertEqual(str(numpypriop.outer),
            "<outer of <ufunc 'add'> Priop>")


if __name__ == '__main__':
    unittest.main()
