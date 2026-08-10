# Developed since: August 2026

from typing import Any
from collections.abc import Callable
import numpy
from .core import \
    Implementation, \
    numpy_suppression, venturesession
from .vendor import RichPriop, VendorPriop, \
    add as vendoradd, \
    subtract as vendorsubtract, \
    multiply as vendormultiply, \
    matmul as vendormatmul, \
    divide as vendordivide, \
    logaddexp as vendorlogaddexp, \
    logaddexp2 as vendorlogaddexp2, \
    true_divide as vendortruedivide, \
    floor_divide as vendorfloordivide, \
    negative as vendornegative, \
    positive as vendorpositive, \
    power as vendorpower, \
    float_power as vendorfloatpower, \
    remainder as vendorremainder, \
    fmod as vendorfmod, \
    divmod as vendordivmod, \
    absolute as vendorabsolute, \
    fabs as vendorfabs, \
    rint as vendorrint, \
    sign as vendorsign, \
    heaviside as vendorheaviside, \
    conjugate as vendorconjugate, \
    exp as vendorexp, \
    exp2 as vendorexp2, \
    log as vendorlog, \
    log2 as vendorlog2, \
    log10 as vendorlog10, \
    expm1 as vendorexpm1, \
    sqrt as vendorsqrt, \
    square as vendorsquare, \
    cbrt as vendorcbrt, \
    reciprocal as vendorreciprocal, \
    gcd as vendorgcd, \
    lcm as vendorlcm, \
    \
    sin as vendorsin, \
    cos as vendorcos, \
    tan as vendortan, \
    arcsin as vendorarcsin, \
    arccos as vendorarccos, \
    arctan as vendorarctan, \
    arctan2 as vendorarctan2, \
    hypot as vendorhypot, \
    sinh as vendorsinh, \
    cosh as vendorcosh, \
    tanh as vendortanh, \
    arcsinh as vendorarcsinh, \
    arccosh as vendorarccosh, \
    arctanh as vendorarctanh, \
    deg2rad as vendordeg2rad, \
    rad2deg as vendorrad2deg, \
    \
    bitwise_and as vendorbitwiseand, \
    bitwise_or as vendorbitwiseor, \
    bitwise_xor as vendorbitwisexor, \
    invert as vendorinvert, \
    left_shift as vendorleftshift, \
    right_shift as vendorrightshift, \
    greater as vendorgreater, \
    greater_equal as vendorgreaterequal, \
    less as vendorless, \
    less_equal as vendorlessequal, \
    equal as vendorequal, \
    not_equal as vendornotequal, \
    logical_and as vendorlogicaland, \
    logical_or as vendorlogicalor, \
    logical_xor as vendorlogicalxor, \
    logical_not as vendorlogicalnot, \
    maximum as vendormaximum, \
    minimum as vendorminimum, \
    fmax as vendorfmax, \
    fmin as vendorfmin, \
    \
    isfinite as vendorisfinite, \
    isinf as vendorisinf, \
    isnan as vendorisnan, \
    isnat as vendorisnat, \
    signbit as vendorsignbit, \
    copysign as vendorcopysign, \
    nextafter as vendornextafter, \
    spacing as vendorspacing, \
    modf as vendormodf, \
    ldexp as vendorldexp, \
    frexp as vendorfrexp, \
    floor as vendorfloor, \
    ceil as vendorceil, \
    trunc as vendortrunc
from .usenumpy import activation

#
# Provide :class:`Implementations` based on numpy ufuncs or their
# rich attributes (like, e.g., :attr:`reduce`) ...
#

def withbarrier(fn):
    """ This is a decorator for :meth:`Operator.accepts` methods of
    numpy-related :class:`Operators`.

    When the *activation* (imported from :mod:`.usenumpy`) is not
    *set*, the corresponding :class:`Operator` won't accept
    anything.

    When one of the positional arguments features an
    :attr:`__array_ufunc__` attribute which is ``None``, the return
    value will also be ``False``. """

    def decorated(self, *args, **kwargs):
        venture = venturesession.get_dominant_participant()
        if venture.numpy_suppressed():
            return False
        if not activation.is_set():
            return False
        for arg in args:
            if hasattr(arg, '__array_ufunc__') and \
                    arg.__array_ufunc__ is None:
                return False
        return fn(self, *args, **kwargs)

    return decorated


class UfuncReduceImplementation(Implementation):
    def __init__(self,
                 reduce: Callable[[Any], Any],
                 superordinate: BinaryUfuncImplementation):
        Implementation.__init__(self, name='reduce',
                                definition=reduce,
                                superordinate=superordinate)

    @withbarrier
    def accepts(self, *args,
                axis=None, dtype=None, out=None,
                keepdims=None, initial=None, where=None,
                **kwargs) -> bool:
        if len(args) != 1 or len(kwargs) > 0:
            return False
        return True


class UfuncAccumulateImplementation(Implementation):
    def __init__(self,
                 accumulate: Callable[[Any], Any],
                 superordinate: BinaryUfuncImplementation):
        Implementation.__init__(self, name='accumulate',
                                definition=accumulate,
                                superordinate=superordinate)

    @withbarrier
    def accepts(self, *args,
                axis=None, dtype=None, out=None, **kwargs) -> bool:
        if len(args) != 1 or len(kwargs) > 0:
            return False
        return True


class UfuncReduceatImplementation(Implementation):
    def __init__(self,
                 reduceat: Callable[[Any, Any], Any],
                 superordinate: BinaryUfuncImplementation):
        Implementation.__init__(self, name='reduceat',
                                definition=reduceat,
                                superordinate=superordinate)

    @withbarrier
    def accepts(self, *args,
                indices=None, axis=None, dtype=None, out=None,
                **kwargs) -> bool:
        if len(args) != 2 or len(kwargs) > 0:
            return False
        return True


class UfuncOuterImplementation(Implementation):
    def __init__(self,
                 outer: Callable[[Any, Any], Any],
                 superordinate: BinaryUfuncImplementation):
        Implementation.__init__(self, name='outer',
                                definition=outer,
                                superordinate=superordinate)

    @withbarrier
    def accepts(self, *args,
                dtype=None, out=None, **kwargs) -> bool:
        if len(args) != 2 or len(kwargs) > 0:
            return False
        return True


class UfuncAtImplementation(Implementation):
    def __init__(self,
                 at: Callable[[Any, Any], Any] |
                     Callable[[Any, Any, Any], Any],
                 superordinate: BinaryUfuncImplementation |
                                UnaryUfuncImplementation):
        Implementation.__init__(self, name='at',
                                definition=at,
                                superordinate=superordinate)

    @withbarrier
    def accepts(self, *args, **kwargs) -> bool:
        if len(args) != 2 and len(args) != 3:
            return False
        if len(kwargs) > 0:
            return False
        return True


class BinaryUfuncImplementation(Implementation):
    def __init__(self, ufunc: numpy.ufunc):
        Implementation.__init__(
            self, name=f"<{ufunc} Binary Ufunc Implementation>",
            definition=ufunc)
        self.reduce = UfuncReduceImplementation(
            reduce=ufunc.reduce,
            superordinate=self)
        self.accumulate = UfuncAccumulateImplementation(
            accumulate=ufunc.accumulate,
            superordinate=self)
        self.reduceat = UfuncReduceatImplementation(
            reduceat=ufunc.reduceat,
            superordinate=self)
        self.outer = UfuncOuterImplementation(
            outer=ufunc.outer,
            superordinate=self)
        self.at = UfuncAtImplementation(
            at=ufunc.at,
            superordinate=self)

    @withbarrier
    def accepts(self, *args,
                out=None, where=None, casting=None, order=None,
                dtype=None, subok=None, **kwargs) -> bool:
        if len(args) != 2 or len(kwargs) > 0:
            return False
        return True


class UnaryUfuncImplementation(Implementation):
    """ Different from :class:`BinaryUfuncImplementations`,
    :class:`UnaryUfuncImplementations` define only the :attr:`at`
    subordinate :class:`Implementation`. """

    def __init__(self, ufunc: numpy.ufunc):
        Implementation.__init__(
            self, name=f"<{ufunc} Unary Ufunc Implementation>",
            definition=ufunc)
        self.at = UfuncAtImplementation(
            at=ufunc.at,
            superordinate=self)

    @withbarrier
    def accepts(self, *args,
                out=None, where=None, casting=None, order=None,
                dtype=None, subok=None, **kwargs) -> bool:
        if len(args) != 1 or len(kwargs) > 0:
            return False
        return True

#
# Unary/Binary Ufunc-based :class:`Implementations` based on all the
# various numpy ufuncs ...
#

numpyaddimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.add)
numpysubtractimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.subtract)
numpymultiplyimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.multiply)
numpymatmulimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.matmul)
numpydivideimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.divide)
numpylogaddexpimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.logaddexp)
numpylogaddexp2implementation = \
    BinaryUfuncImplementation(ufunc=numpy.logaddexp)
numpytruedivideimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.true_divide)
numpyfloordivideimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.floor_divide)
numpynegativeimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.negative)
numpypositiveimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.positive)
numpypowerimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.power)
numpyfloatpowerimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.float_power)
numpyremainderimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.remainder)
numpymodimplementation = numpyremainderimplementation
numpyfmodimplementation = \
    BinaryUfuncImplementation(numpy.fmod)
numpydivmodimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.divmod)
numpyabsoluteimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.absolute)
numpyfabsimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.fabs)
numpyrintimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.rint)
numpysignimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.sign)
numpyheavisideimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.heaviside)
numpyconjugateimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.conjugate)
numpyconjimplementation = numpyconjugateimplementation
numpyexpimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.exp)
numpyexp2implementation = \
    UnaryUfuncImplementation(ufunc=numpy.exp2)
numpylogimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.log)
numpylog2implementation = \
    UnaryUfuncImplementation(ufunc=numpy.log2)
numpylog10implementation = \
    UnaryUfuncImplementation(ufunc=numpy.log10)
numpyexpm1implementation = \
    UnaryUfuncImplementation(ufunc=numpy.expm1)
numpysqrtimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.sqrt)
numpysquareimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.square)
numpycbrtimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.cbrt)
numpyreciprocalimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.reciprocal)
numpygcdimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.gcd)
numpylcmimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.lcm)

numpysinimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.sin)
numpycosimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.cos)
numpytanimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.tan)
numpyarcsinimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.arcsin)
numpyarccosimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.arccos)
numpyarctanimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.arctan)
numpyarctan2implementation = \
    BinaryUfuncImplementation(ufunc=numpy.arctan2)
numpyhypotimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.hypot)
numpysinhimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.sinh)
numpycoshimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.cosh)
numpytanhimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.tanh)
numpyarcsinhimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.arcsinh)
numpyarccoshimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.arccosh)
numpyarctanhimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.arctanh)
numpydeg2radimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.deg2rad)
numpyrad2degimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.rad2deg)
numpyradiansimplementation = \
    numpydeg2radimplementation
numpydegreesimplementation = \
    numpyrad2degimplementation

numpybitwiseandimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.bitwise_and)
numpybitwiseorimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.bitwise_or)
numpybitwisexorimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.bitwise_xor)
numpyinvertimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.invert)
numpyleftshiftimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.left_shift)
numpyrightshiftimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.right_shift)

numpygreaterimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.greater)
numpygreaterequalimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.greater_equal)
numpylessimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.less)
numpylessequalimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.less_equal)
numpyequalimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.equal)
numpynotequalimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.not_equal)
numpylogicalandimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.logical_and)
numpylogicalorimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.logical_or)
numpylogicalxorimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.logical_xor)
numpylogicalnotimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.logical_not)
numpymaximumimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.maximum)
numpyminimumimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.minimum)
numpyfmaximplementation = \
    BinaryUfuncImplementation(ufunc=numpy.fmax)
numpyfminimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.fmin)

numpyisfiniteimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.isfinite)
numpyisinfimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.isinf)
numpyisnanimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.isnan)
numpyisnatimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.isnat)
numpysignbitimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.signbit)
numpycopysignimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.copysign)
numpynextafterimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.nextafter)
numpyspacingimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.spacing)
numpymodfimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.modf)
numpyldexpimplementation = \
    BinaryUfuncImplementation(ufunc=numpy.ldexp)
numpyfrexpimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.frexp)
numpyfloorimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.floor)
numpyceilimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.ceil)
numpytruncimplementation = \
    UnaryUfuncImplementation(ufunc=numpy.trunc)

#
# Defining the :mod:`fornumpy`-level :class:`RichPriop` ...
#

class NumpyPriop(RichPriop):
    """ The :class:`NumpyPriop` hands over the actual operation to a
    *vendor priop* provided, and hooks in an numpy ufunc-based
    :class:`Implementation` at the :attr:`numpypriophook`
    :class:`RichPriop` of the vendor priop.

    The :attr:`vendorpriop.numpypriop` is *inhibited* when the IP
    passes through the :class:`NumpyPriop`.  Also, the
    :class:`NumpyPriop` is *inhibited* when the *vendor*
    :class:`Priop` checks for readiness or performs a calculation.

    In the :meth:`__array_ufunc__` method of :mod:`priops2`-aware
    operands, the :class:`NumpyPriops` defined here in
    :mod:`priops2.fornumpy` should be called.  This call will try
    all :mod:`priops2` implementations, but will not recurse back to
    the numpy ufunc under consideration.

    When a :class:`RichPriop` from :mod:`priops2` is called, the
    corresponding numpy ufunc-based implementation will be tried.
    The :mod:`priops2`-:class:`RichPriop` *inhibits* the
    :class:`NumpyPriop`, such that the *vendor priop* is not
    consulted again when the IP returns to the :class:`NumpyPriop`
    via :attr:`__array_ufunc__` of an operand. """

    def __init__(self, numpyimplementation: Implementation,
                 vendorpriop: VendorPriop):
        RichPriop.__init__(
            self, name=f"{numpyimplementation.name} Numpy Priop")

        self.register(vendorpriop)
        vendorpriop.numpypriophook.register(numpyimplementation)
        #vendorpriop.inhibits(self)
            # These three calls recurse into the subordinate
            # :class:`Operators`.

    def responsible(self, *args, **kwargs):
        with numpy_suppression:
            return RichPriop.responsible(self, *args, **kwargs)


add = NumpyPriop(
    numpyaddimplementation, vendoradd)
subtract = NumpyPriop(
    numpysubtractimplementation, vendorsubtract)
multiply = NumpyPriop(
    numpymultiplyimplementation, vendormultiply)
matmul = NumpyPriop(
    numpymatmulimplementation, vendormatmul)
divide = NumpyPriop(
    numpydivideimplementation, vendordivide)
logaddexp = NumpyPriop(
    numpylogaddexpimplementation, vendorlogaddexp)
logaddexp2 = NumpyPriop(
    numpylogaddexp2implementation, vendorlogaddexp2)
truedivide = NumpyPriop(
    numpytruedivideimplementation, vendortruedivide)
floordivide = NumpyPriop(
    numpyfloordivideimplementation, vendorfloordivide)
negative = NumpyPriop(
    numpynegativeimplementation, vendornegative)
positive = NumpyPriop(
    numpypositiveimplementation, vendorpositive)
power = NumpyPriop(
    numpypowerimplementation, vendorpower)
floatpower = NumpyPriop(
    numpyfloatpowerimplementation, vendorfloatpower)
remainder = NumpyPriop(
    numpyremainderimplementation, vendorremainder)
mod = remainder
fmod = NumpyPriop(
    numpyfmodimplementation, vendorfmod)
divmod = NumpyPriop(
    numpydivmodimplementation, vendordivmod)
absolute = NumpyPriop(
    numpyabsoluteimplementation, vendorabsolute)
fabs = NumpyPriop(
    numpyfabsimplementation, vendorfabs)
rint = NumpyPriop(
    numpyrintimplementation, vendorrint)
sign = NumpyPriop(
    numpysignimplementation, vendorsign)
heaviside = NumpyPriop(
    numpyheavisideimplementation, vendorheaviside)
conjugate = NumpyPriop(
    numpyconjugateimplementation, vendorconjugate)
conj = conjugate
exp = NumpyPriop(
    numpyexpimplementation, vendorexp)
exp2 = NumpyPriop(
    numpyexp2implementation, vendorexp2)
log = NumpyPriop(
    numpylogimplementation, vendorlog)
log2 = NumpyPriop(
    numpylog2implementation, vendorlog2)
log10 = NumpyPriop(
    numpylog10implementation, vendorlog10)
expm1 = NumpyPriop(
    numpyexpm1implementation, vendorexpm1)
sqrt = NumpyPriop(
    numpysqrtimplementation, vendorsqrt)
square = NumpyPriop(
    numpysquareimplementation, vendorsquare)
cbrt = NumpyPriop(
    numpycbrtimplementation, vendorcbrt)
reciprocal = NumpyPriop(
    numpyreciprocalimplementation, vendorreciprocal)
gcd = NumpyPriop(
    numpygcdimplementation, vendorgcd)
lcm = NumpyPriop(
    numpylcmimplementation, vendorlcm)

sin = NumpyPriop(
    numpysinimplementation, vendorsin)
cos = NumpyPriop(
    numpycosimplementation, vendorcos)
tan = NumpyPriop(
    numpytanimplementation, vendortan)
arcsin = NumpyPriop(
    numpyarcsinimplementation, vendorarcsin)
arccos = NumpyPriop(
    numpyarccosimplementation, vendorarccos)
arctan = NumpyPriop(
    numpyarctanimplementation, vendorarctan)
arctan2 = NumpyPriop(
    numpyarctan2implementation, vendorarctan2)
hypot = NumpyPriop(
    numpyhypotimplementation, vendorhypot)
sinh = NumpyPriop(
    numpysinhimplementation, vendorsinh)
cosh = NumpyPriop(
    numpycoshimplementation, vendorcosh)
tanh = NumpyPriop(
    numpytanhimplementation, vendortanh)
arcsinh = NumpyPriop(
    numpyarcsinhimplementation, vendorarcsinh)
arccosh = NumpyPriop(
    numpyarccoshimplementation, vendorarccosh)
arctanh = NumpyPriop(
    numpyarctanhimplementation, vendorarctanh)
deg2rad = NumpyPriop(
    numpydeg2radimplementation, vendordeg2rad)
rad2deg = NumpyPriop(
    numpyrad2degimplementation, vendorrad2deg)
radians = deg2rad
degrees = rad2deg

bitwise_and = NumpyPriop(
    numpybitwiseandimplementation, vendorbitwiseand)
bitwise_or = NumpyPriop(
    numpybitwiseorimplementation, vendorbitwiseor)
bitwise_xor = NumpyPriop(
    numpybitwisexorimplementation, vendorbitwisexor)
invert = NumpyPriop(
    numpyinvertimplementation, vendorinvert)
left_shift = NumpyPriop(
    numpyleftshiftimplementation, vendorleftshift)
right_shift = NumpyPriop(
    numpyrightshiftimplementation, vendorrightshift)

greater = NumpyPriop(
    numpygreaterimplementation, vendorgreater)
greater_equal = NumpyPriop(
    numpygreaterequalimplementation, vendorgreaterequal)
less = NumpyPriop(
    numpylessimplementation, vendorless)
less_equal = NumpyPriop(
    numpylessequalimplementation, vendorlessequal)
equal = NumpyPriop(
    numpyequalimplementation, vendorequal)
not_equal = NumpyPriop(
    numpynotequalimplementation, vendornotequal)
logical_and = NumpyPriop(
    numpylogicalandimplementation, vendorlogicaland)
logical_or = NumpyPriop(
    numpylogicalorimplementation, vendorlogicalor)
logical_xor = NumpyPriop(
    numpylogicalxorimplementation, vendorlogicalxor)
logical_not = NumpyPriop(
    numpylogicalnotimplementation, vendorlogicalnot)
maximum = NumpyPriop(
    numpymaximumimplementation, vendormaximum)
minimum = NumpyPriop(
    numpyminimumimplementation, vendorminimum)
fmax = NumpyPriop(
    numpyfmaximplementation, vendorfmax)
fmin = NumpyPriop(
    numpyfminimplementation, vendorfmin)

isfinite = NumpyPriop(
    numpyisfiniteimplementation, vendorisfinite)
isinf = NumpyPriop(
    numpyisinfimplementation, vendorisinf)
isnan = NumpyPriop(
    numpyisnanimplementation, vendorisnan)
isnat = NumpyPriop(
    numpyisnatimplementation, vendorisnat)
signbit = NumpyPriop(
    numpysignbitimplementation, vendorsignbit)
copysign = NumpyPriop(
    numpycopysignimplementation, vendorcopysign)
nextafter = NumpyPriop(
    numpynextafterimplementation, vendornextafter)
spacing = NumpyPriop(
    numpyspacingimplementation, vendorspacing)
modf = NumpyPriop(
    numpymodfimplementation, vendormodf)
ldexp = NumpyPriop(
    numpyldexpimplementation, vendorldexp)
frexp = NumpyPriop(
    numpyfrexpimplementation, vendorfrexp)
floor = NumpyPriop(
    numpyfloorimplementation, vendorfloor)
ceil = NumpyPriop(
    numpyceilimplementation, vendorceil)
trunc = NumpyPriop(
    numpytruncimplementation, vendortrunc)
