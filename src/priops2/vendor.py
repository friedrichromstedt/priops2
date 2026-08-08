from .core import Priop


class RichPriop(Priop):
    """ A :class:`Priop` with numpy-typical rich extensions.  Not
    all of these subordinate :class:`Priops` need to be defined in
    terms of :class:`priops2` implementations. """

    def __init__(self, name: str):
        Priop.__init__(self, name=name)
        self.reduce = Priop(name='reduce',
                            superordinate=self)
        self.accumulate = Priop(name='accumulate',
                                superordinate=self)
        self.reduceat = Priop(name='reduceat',
                              superordinate=self)
        self.outer = Priop(name='outer',
                           superordinate=self)
        self.at = Priop(name='at',
                        superordinate=self)


class VendorPriop(RichPriop):
    """ This :class:`RichPriop` provides a :class:`RichPriop` hook
    registered at *self* first, before all user-supplied
    :class:`Operators`.  This :attr:`numpypriophook` remains *empty*
    until it is populated by the :class:`NumpyPriop` in
    :mod:`priops2.fornumpy`.  In this way, the numpy ufuncs are
    called *last*, which is essential, as they can raise exceptions
    hard to diagnose. """

    def __init__(self, name: str):
        RichPriop.__init__(self, f"Vendor-{name}")

        self.numpypriophook = RichPriop(name=f"numpy-{name}")
        self.register(self.numpypriophook)

        #self.numpypriophook.inhibits(self.numpypriophook)


# The user can register his own Implementations here:

add = VendorPriop('add')
subtract = VendorPriop('subtract')
multiply = VendorPriop('multiply')
matmul = VendorPriop('matmul')
divide = VendorPriop('divide')
logaddexp = VendorPriop('logaddexp')
logaddexp2 = VendorPriop('logaddexp2')
true_divide = VendorPriop('true_divide')
floor_divide = VendorPriop('floor_divide')
negative = VendorPriop('negative')
positive = VendorPriop('positive')
power = VendorPriop('power')
float_power = VendorPriop('float_power')
remainder = VendorPriop('remainder')
mod = remainder
fmod = VendorPriop('fmod')
divmod = VendorPriop('divmod')
absolute = VendorPriop('absolute')
fabs = VendorPriop('fabs')
rint = VendorPriop('rint')
sign = VendorPriop('sign')
heaviside = VendorPriop('heaviside')
conjugate = VendorPriop('conjugate')
conj = conjugate
exp = VendorPriop('exp')
exp2 = VendorPriop('exp2')
log = VendorPriop('log')
log2 = VendorPriop('log2')
log10 = VendorPriop('log10')
expm1 = VendorPriop('expm1')
sqrt = VendorPriop('sqrt')
square = VendorPriop('square')
cbrt = VendorPriop('cbrt')
reciprocal = VendorPriop('reciprocal')
gcd = VendorPriop('gcd')
lcm = VendorPriop('lcm')

sin = VendorPriop('sin')
cos = VendorPriop('cos')
tan = VendorPriop('tan')
arcsin = VendorPriop('arcsin')
arccos = VendorPriop('arccos')
arctan = VendorPriop('arctan')
arctan2 = VendorPriop('arctan2')
hypot = VendorPriop('hypot')
sinh = VendorPriop('sinh')
cosh = VendorPriop('cosh')
tanh = VendorPriop('tanh')
arcsinh = VendorPriop('arcsinh')
arccosh = VendorPriop('arccosh')
arctanh = VendorPriop('arctanh')
deg2rad = VendorPriop('deg2rad')
rad2deg = VendorPriop('rad2deg')
radians = deg2rad
degrees = deg2rad

bitwise_and = VendorPriop('bitwise_and')
bitwise_or = VendorPriop('bitwise_or')
bitwise_xor = VendorPriop('bitwise_xor')
invert = VendorPriop('invert')
left_shift = VendorPriop('left_shift')
right_shift = VendorPriop('right_shift')

greater = VendorPriop('greater')
greater_equal = VendorPriop('greater_equal')
less = VendorPriop('less')
less_equal = VendorPriop('less_equal')
equal = VendorPriop('equal')
not_equal = VendorPriop('not_equal')
logical_and = VendorPriop('logical_and')
logical_or = VendorPriop('logical_or')
logical_xor = VendorPriop('logical_xor')
logical_not = VendorPriop('logical_not')
maximum = VendorPriop('maximum')
minimum = VendorPriop('minimum')
fmax = VendorPriop('fmax')
fmin = VendorPriop('fmin')

isfinite = VendorPriop('isfinite')
isinf = VendorPriop('isinf')
isnan = VendorPriop('isnan')
isnat = VendorPriop('isnat')
signbit = VendorPriop('signbit')
copysign = VendorPriop('copysign')
nextafter = VendorPriop('nextafter')
spacing = VendorPriop('spacing')
modf = VendorPriop('modf')
ldexp = VendorPriop('ldexp')
frexp = VendorPriop('frexp')
floor = VendorPriop('floor')
ceil = VendorPriop('ceil')
trunc = VendorPriop('trunc')
