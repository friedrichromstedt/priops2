from __future__ import annotations
from typing import Protocol
from collections.abc import Callable
from .core import \
    Priop, \
    UnaryResponsible, BinaryResponsible, TernaryResponsible


class BinaryRichPriop(Priop[BinaryResponsible]):
    """ A :class:`Priop` with numpy-typical rich extensions.  Not
    all of these subordinate :class:`Priops` need to be defined in
    terms of :class:`priops2` implementations. """

    def __init__(self, name: str):
        Priop.__init__(self, name=name)
        self.reduce: Priop[UnaryResponsible] = \
            Priop(name='reduce', superordinate=self)
        self.accumulate: Priop[UnaryResponsible] = \
            Priop(name='accumulate', superordinate=self)
        self.reduceat: Priop[BinaryResponsible] = \
            Priop(name='reduceat', superordinate=self)
        self.outer: Priop[BinaryResponsible] = \
            Priop(name='outer', superordinate=self)
        self.at: Priop[TernaryResponsible] = \
            Priop(name='at', superordinate=self)

class UnaryRichPriop(Priop[UnaryResponsible]):
    def __init__(self, name: str):
        Priop.__init__(self, name=name)
        self.at: Priop[BinaryResponsible] = \
            Priop(name='at', superordinate=self)


# class WithNumpyHook[Responsible: Callable]:
#     def __init__(self, numpyhook: Priop[Responsible]):
#         self.numpyhook = numpyhook

# class BinaryVendorPriop2(BinaryRichPriop,
#                          WithNumpyHook[BinaryResponsible]):
#     def __init__(self, name: str):
#         WithNumpyHook.__init__(
#             self, numpyhook=BinaryRichPriop(name=f"numpy-{name}"))

#         self.register(self.numpyhook)


# class PriopWithNumpyPriopHook[Responsible: Callable]\
#         (Protocol):
#     numpypriophook: Priop[Responsible]

class BinaryVendorPriop(BinaryRichPriop):
    """ This :class:`RichPriop` provides a :class:`RichPriop` hook
    registered at *self* first, before all user-supplied
    :class:`Operators`.  This :attr:`numpypriophook` remains *empty*
    until it is populated by the :class:`NumpyPriops` in
    :mod:`priops2.fornumpy`.  In this way, the numpy ufuncs are
    called *last*, which is essential, as they can raise exceptions
    hard to diagnose. """

    def __init__(self, name: str):
        BinaryRichPriop.__init__(self, f"Vendor-{name}")

        self.numpypriophook = BinaryRichPriop(name=f"numpy-{name}")
        self.register(self.numpypriophook)

class UnaryVendorPriop(UnaryRichPriop):
    def __init__(self, name: str):
        UnaryRichPriop.__init__(self, f"Vendor-{name}")

        self.numpypriophook = UnaryRichPriop(name=f"numpy-{name}")
        self.register(self.numpypriophook)


# The user can register his own Implementations here:

add = BinaryVendorPriop('add')
subtract = BinaryVendorPriop('subtract')
multiply = BinaryVendorPriop('multiply')
matmul = BinaryVendorPriop('matmul')
divide = BinaryVendorPriop('divide')
logaddexp = BinaryVendorPriop('logaddexp')
logaddexp2 = BinaryVendorPriop('logaddexp2')
true_divide = BinaryVendorPriop('true_divide')
floor_divide = BinaryVendorPriop('floor_divide')
negative = UnaryVendorPriop('negative')
positive = UnaryVendorPriop('positive')
power = BinaryVendorPriop('power')
float_power = BinaryVendorPriop('float_power')
remainder = BinaryVendorPriop('remainder')
mod = remainder
fmod = BinaryVendorPriop('fmod')
divmod = BinaryVendorPriop('divmod')
absolute = UnaryVendorPriop('absolute')
fabs = UnaryVendorPriop('fabs')
rint = UnaryVendorPriop('rint')
sign = UnaryVendorPriop('sign')
heaviside = BinaryVendorPriop('heaviside')
conjugate = UnaryVendorPriop('conjugate')
conj = conjugate
exp = UnaryVendorPriop('exp')
exp2 = UnaryVendorPriop('exp2')
log = UnaryVendorPriop('log')
log2 = UnaryVendorPriop('log2')
log10 = UnaryVendorPriop('log10')
expm1 = UnaryVendorPriop('expm1')
sqrt = UnaryVendorPriop('sqrt')
square = UnaryVendorPriop('square')
cbrt = UnaryVendorPriop('cbrt')
reciprocal = UnaryVendorPriop('reciprocal')
gcd = BinaryVendorPriop('gcd')
lcm = BinaryVendorPriop('lcm')

sin = UnaryVendorPriop('sin')
cos = UnaryVendorPriop('cos')
tan = UnaryVendorPriop('tan')
arcsin = UnaryVendorPriop('arcsin')
arccos = UnaryVendorPriop('arccos')
arctan = UnaryVendorPriop('arctan')
arctan2 = BinaryVendorPriop('arctan2')
hypot = BinaryVendorPriop('hypot')
sinh = UnaryVendorPriop('sinh')
cosh = UnaryVendorPriop('cosh')
tanh = UnaryVendorPriop('tanh')
arcsinh = UnaryVendorPriop('arcsinh')
arccosh = UnaryVendorPriop('arccosh')
arctanh = UnaryVendorPriop('arctanh')
deg2rad = UnaryVendorPriop('deg2rad')
rad2deg = UnaryVendorPriop('rad2deg')
radians = deg2rad
degrees = deg2rad

bitwise_and = BinaryVendorPriop('bitwise_and')
bitwise_or = BinaryVendorPriop('bitwise_or')
bitwise_xor = BinaryVendorPriop('bitwise_xor')
invert = UnaryVendorPriop('invert')
left_shift = BinaryVendorPriop('left_shift')
right_shift = BinaryVendorPriop('right_shift')

greater = BinaryVendorPriop('greater')
greater_equal = BinaryVendorPriop('greater_equal')
less = BinaryVendorPriop('less')
less_equal = BinaryVendorPriop('less_equal')
equal = BinaryVendorPriop('equal')
not_equal = BinaryVendorPriop('not_equal')
logical_and = BinaryVendorPriop('logical_and')
logical_or = BinaryVendorPriop('logical_or')
logical_xor = BinaryVendorPriop('logical_xor')
logical_not = UnaryVendorPriop('logical_not')
maximum = BinaryVendorPriop('maximum')
minimum = BinaryVendorPriop('minimum')
fmax = BinaryVendorPriop('fmax')
fmin = BinaryVendorPriop('fmin')

isfinite = UnaryVendorPriop('isfinite')
isinf = UnaryVendorPriop('isinf')
isnan = UnaryVendorPriop('isnan')
isnat = UnaryVendorPriop('isnat')
signbit = UnaryVendorPriop('signbit')
copysign = BinaryVendorPriop('copysign')
nextafter = BinaryVendorPriop('nextafter')
spacing = UnaryVendorPriop('spacing')
modf = UnaryVendorPriop('modf')
ldexp = BinaryVendorPriop('ldexp')
frexp = UnaryVendorPriop('frexp')
floor = UnaryVendorPriop('floor')
ceil = UnaryVendorPriop('ceil')
trunc = UnaryVendorPriop('trunc')
