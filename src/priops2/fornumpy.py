# Developed since: August 2026

from __future__ import annotations
from collections.abc import Callable
import numpy
from .core import Operator, numpy_suppression, venturesession
from .vendor import \
    BinaryRichPriop, UnaryRichPriop, \
    BinaryVendorPriop, UnaryVendorPriop, \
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
# Provide :class:`Operators` based on numpy ufuncs or their rich
# attributes (like, e.g., :attr:`reduce`) ...
#

def withbarrier(fn):
    """ This is a decorator for :meth:`Operator.responsible` methods
    of numpy-related :class:`Operators`.

    When the current :class:`Venture` is in *numpy suppression
    mode*, ``None`` will be returned.

    When the *activation* (imported from :mod:`.usenumpy`) is not
    *set*, no responsible callabe will be returned as well.

    When one of the positional arguments features an
    :attr:`__array_ufunc__` attribute which is ``None``, the return
    value will also be ``None``.

    Otherwise, the return value of calling *fn* is retured. """

    def decorated(self, *args, **kwargs):
        venture = venturesession.get_dominant_participant()
        if venture.numpy_suppressed():
            return None
        if not activation.is_set():
            return None
        for arg in args:
            if hasattr(arg, '__array_ufunc__') and \
                    arg.__array_ufunc__ is None:
                return None
        if 'where' in kwargs:
            where = kwargs['where']
            if hasattr(where, '__array_ufunc__') and \
                    where.__array_ufunc__ is None:
                return None
        if 'out' in kwargs:
            if isinstance(kwargs['out'], tuple) or \
                    isinstance(kwargs['out'], list):
                outs = kwargs['out']
            else:
                outs = (kwargs['out'],)
            for out in outs:
                if hasattr(out, '__array_ufunc__') and \
                        out.__array_ufunc__ is None:
                    return None
        return fn(self, *args, **kwargs)

    return decorated

#
# Provide the :class:`Operator` sub classes to be used with the rich
# attributes of numpy ufuncs ...
#

class UfuncReduceImplementation(Operator):
    def __init__(self, reduce: Callable,
                 superordinate: BinaryUfuncImplementation):
        Operator.__init__(self, 'reduce',
                          superordinate=superordinate)
        self.reduce = reduce

    def __repr__(self) -> str:
        return f"<{self.description} Implementation>"

    @withbarrier
    def responsible(self, *args,
                    axis=None, dtype=None, out=None,
                    keepdims=None, initial=None, where=None,
                    **kwargs):
        if len(args) == 1 and len(kwargs) == 0:
            return self.reduce


class UfuncAccumulateImplementation(Operator):
    def __init__(self, accumulate: Callable,
                 superordinate: BinaryUfuncImplementation):
        Operator.__init__(self, 'accumulate',
                          superordinate=superordinate)
        self.accumulate = accumulate

    def __repr__(self) -> str:
        return f"<{self.description} Implementation>"

    @withbarrier
    def responsible(self, *args,
                    axis=None, dtype=None, out=None, **kwargs):
        if len(args) == 1 and len(kwargs) == 0:
            return self.accumulate


class UfuncReduceatImplementation(Operator):
    def __init__(self, reduceat: Callable,
                 superordinate: BinaryUfuncImplementation):
        Operator.__init__(self, 'reduceat',
                          superordinate=superordinate)
        self.reduceat = reduceat

    def __repr__(self) -> str:
        return f"<{self.description} Implementation>"

    @withbarrier
    def responsible(self, *args,
                   indices=None, axis=None, dtype=None, out=None,
                   **kwargs):
        if len(args) == 2 and len(kwargs) == 0:
            return self.reduceat


class UfuncOuterImplementation(Operator):
    def __init__(self,
                 outer: Callable,
                 superordinate: BinaryUfuncImplementation):
        Operator.__init__(self, name='outer',
                          superordinate=superordinate)
        self.outer = outer

    def __repr__(self) -> str:
        return f"<{self.description} Implementation>"

    @withbarrier
    def responsible(self, *args,
                    dtype=None, out=None, **kwargs):
        if len(args) == 2 and len(kwargs) == 0:
            return self.outer


class UnaryUfuncAtImplementation(Operator):
    def __init__(self,
                 at: Callable,
                 superordinate: UnaryUfuncImplementation):
        Operator.__init__(self, name='at',
                          superordinate=superordinate)
        self.at = at

    def __repr__(self) -> str:
        return f"<{self.description} Implementation>"

    @withbarrier
    def responsible(self, *args, **kwargs):
        if len(args) == 2 and len(kwargs) == 0:
            return self.at


class BinaryUfuncAtImplementation(Operator):
    def __init__(self,
                 at: Callable,
                 superordinate: BinaryUfuncImplementation):
        Operator.__init__(self, name='at',
                          superordinate=superordinate)
        self.at = at

    def __repr__(self) -> str:
        return f"<{self.description} Implementation>"

    @withbarrier
    def responsible(self, *args, **kwargs):
        if len(args) == 3 and len(kwargs) == 0:
            return self.at

#
# The :class:`Implementation` sub classes for use with binary/unary
# numpy ufuncs ...
#

class BinaryUfuncImplementation(Operator):
    def __init__(self, ufunc: numpy.ufunc):
        Operator.__init__(self, name=str(ufunc))
        self.ufunc = ufunc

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
        self.at = BinaryUfuncAtImplementation(
            at=ufunc.at,
            superordinate=self)

    def __repr__(self) -> str:
        return f"<{self.description} Binary Ufunc Implementation>"

    @withbarrier
    def responsible(self, *args,
                    out=None, where=None, casting=None, order=None,
                    dtype=None, subok=None, **kwargs):
        if len(args) == 2 and len(kwargs) == 0:
            return self.ufunc


class UnaryUfuncImplementation(Operator):
    """ Different from :class:`BinaryUfuncImplementations`,
    :class:`UnaryUfuncImplementations` define only the :attr:`at`
    subordinate :class:`Operator`. """

    def __init__(self, ufunc: numpy.ufunc):
        Operator.__init__(self, name=str(ufunc))
        self.ufunc = ufunc

        self.at = UnaryUfuncAtImplementation(
            at=ufunc.at,
            superordinate=self)

    def __repr__(self) -> str:
        return f"<{self.description} Unary Ufunc Implementation>"

    @withbarrier
    def responsible(self, *args,
                    out=None, where=None, casting=None, order=None,
                    dtype=None, subok=None, **kwargs):
        if len(args) == 1 and len(kwargs) == 0:
            return self.ufunc

#
# Unary/Binary ufunc-based :class:`Implementations` based on all the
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
# Defining the :mod:`fornumpy`-level :class:`{Binary,
# Unary}RichPriop` ...
#

class BinaryNumpyPriop(BinaryRichPriop):
    """ These Priops are to be used when recursing from an
    :meth:`__array_ufunc__` into :mod:`priops2`. """

    def __init__(self,
                 numpyimplementation: Operator,
                 vendorpriop: BinaryVendorPriop):
        """ *numpyimplementation* is excepted to be a (rich)
        :class:`Operator`, which will be installed at the numpy hook
        of *vendorpriop*.  This vendor :class:`Priop` will in turn
        be registered at *self*.

        *numpyimplementation* represents the numpy-level ufuncs. """

        BinaryRichPriop.__init__(
            self, name=numpyimplementation.name)

        self.register(vendorpriop)
        vendorpriop.numpypriophook.register(numpyimplementation)

    def __repr__(self) -> str:
        return f"<{self.description} Binary Numpy Priop>"

    def responsible(self, *args, **kwargs) -> Callable | None:
        """ When this :class:`BinaryNumpyPriop` is recursed into by
        asking it for a *responsible*, a *numpy suppression* will be
        installed before performing the actual work. """

        with numpy_suppression:
            return BinaryRichPriop.responsible(
                self, *args, **kwargs)


class UnaryNumpyPriop(UnaryRichPriop):
    """ The :class:`UnaryNumpyPriop` is the unary variant of
    :class:`BinaryNumpyPriop`. """

    def __init__(self,
                 numpyimplementation: Operator,
                 vendorpriop: UnaryVendorPriop):
        UnaryRichPriop.__init__(
            self, name=numpyimplementation.name)

        self.register(vendorpriop)
        vendorpriop.numpypriophook.register(numpyimplementation)

    def __repr__(self) -> str:
        return f"<{self.description} Unary Numpy Priop>"

    def responsible(self, *args, **kwargs) -> Callable | None:
        with numpy_suppression:
            return UnaryRichPriop.responsible(
                self, *args, **kwargs)


add = BinaryNumpyPriop(
    numpyaddimplementation, vendoradd)
subtract = BinaryNumpyPriop(
    numpysubtractimplementation, vendorsubtract)
multiply = BinaryNumpyPriop(
    numpymultiplyimplementation, vendormultiply)
matmul = BinaryNumpyPriop(
    numpymatmulimplementation, vendormatmul)
divide = BinaryNumpyPriop(
    numpydivideimplementation, vendordivide)
logaddexp = BinaryNumpyPriop(
    numpylogaddexpimplementation, vendorlogaddexp)
logaddexp2 = BinaryNumpyPriop(
    numpylogaddexp2implementation, vendorlogaddexp2)
true_divide = BinaryNumpyPriop(
    numpytruedivideimplementation, vendortruedivide)
floor_divide = BinaryNumpyPriop(
    numpyfloordivideimplementation, vendorfloordivide)
negative = UnaryNumpyPriop(
    numpynegativeimplementation, vendornegative)
positive = UnaryNumpyPriop(
    numpypositiveimplementation, vendorpositive)
power = BinaryNumpyPriop(
    numpypowerimplementation, vendorpower)
float_power = BinaryNumpyPriop(
    numpyfloatpowerimplementation, vendorfloatpower)
remainder = BinaryNumpyPriop(
    numpyremainderimplementation, vendorremainder)
mod = remainder
fmod = BinaryNumpyPriop(
    numpyfmodimplementation, vendorfmod)
divmod = BinaryNumpyPriop(
    numpydivmodimplementation, vendordivmod)
absolute = UnaryNumpyPriop(
    numpyabsoluteimplementation, vendorabsolute)
fabs = UnaryNumpyPriop(
    numpyfabsimplementation, vendorfabs)
rint = UnaryNumpyPriop(
    numpyrintimplementation, vendorrint)
sign = UnaryNumpyPriop(
    numpysignimplementation, vendorsign)
heaviside = BinaryNumpyPriop(
    numpyheavisideimplementation, vendorheaviside)
conjugate = UnaryNumpyPriop(
    numpyconjugateimplementation, vendorconjugate)
conj = conjugate
exp = UnaryNumpyPriop(
    numpyexpimplementation, vendorexp)
exp2 = UnaryNumpyPriop(
    numpyexp2implementation, vendorexp2)
log = UnaryNumpyPriop(
    numpylogimplementation, vendorlog)
log2 = UnaryNumpyPriop(
    numpylog2implementation, vendorlog2)
log10 = UnaryNumpyPriop(
    numpylog10implementation, vendorlog10)
expm1 = UnaryNumpyPriop(
    numpyexpm1implementation, vendorexpm1)
sqrt = UnaryNumpyPriop(
    numpysqrtimplementation, vendorsqrt)
square = UnaryNumpyPriop(
    numpysquareimplementation, vendorsquare)
cbrt = UnaryNumpyPriop(
    numpycbrtimplementation, vendorcbrt)
reciprocal = UnaryNumpyPriop(
    numpyreciprocalimplementation, vendorreciprocal)
gcd = BinaryNumpyPriop(
    numpygcdimplementation, vendorgcd)
lcm = BinaryNumpyPriop(
    numpylcmimplementation, vendorlcm)

sin = UnaryNumpyPriop(
    numpysinimplementation, vendorsin)
cos = UnaryNumpyPriop(
    numpycosimplementation, vendorcos)
tan = UnaryNumpyPriop(
    numpytanimplementation, vendortan)
arcsin = UnaryNumpyPriop(
    numpyarcsinimplementation, vendorarcsin)
arccos = UnaryNumpyPriop(
    numpyarccosimplementation, vendorarccos)
arctan = UnaryNumpyPriop(
    numpyarctanimplementation, vendorarctan)
arctan2 = BinaryNumpyPriop(
    numpyarctan2implementation, vendorarctan2)
hypot = BinaryNumpyPriop(
    numpyhypotimplementation, vendorhypot)
sinh = UnaryNumpyPriop(
    numpysinhimplementation, vendorsinh)
cosh = UnaryNumpyPriop(
    numpycoshimplementation, vendorcosh)
tanh = UnaryNumpyPriop(
    numpytanhimplementation, vendortanh)
arcsinh = UnaryNumpyPriop(
    numpyarcsinhimplementation, vendorarcsinh)
arccosh = UnaryNumpyPriop(
    numpyarccoshimplementation, vendorarccosh)
arctanh = UnaryNumpyPriop(
    numpyarctanhimplementation, vendorarctanh)
deg2rad = UnaryNumpyPriop(
    numpydeg2radimplementation, vendordeg2rad)
rad2deg = UnaryNumpyPriop(
    numpyrad2degimplementation, vendorrad2deg)
radians = deg2rad
degrees = rad2deg

bitwise_and = BinaryNumpyPriop(
    numpybitwiseandimplementation, vendorbitwiseand)
bitwise_or = BinaryNumpyPriop(
    numpybitwiseorimplementation, vendorbitwiseor)
bitwise_xor = BinaryNumpyPriop(
    numpybitwisexorimplementation, vendorbitwisexor)
invert = UnaryNumpyPriop(
    numpyinvertimplementation, vendorinvert)
left_shift = BinaryNumpyPriop(
    numpyleftshiftimplementation, vendorleftshift)
right_shift = BinaryNumpyPriop(
    numpyrightshiftimplementation, vendorrightshift)

greater = BinaryNumpyPriop(
    numpygreaterimplementation, vendorgreater)
greater_equal = BinaryNumpyPriop(
    numpygreaterequalimplementation, vendorgreaterequal)
less = BinaryNumpyPriop(
    numpylessimplementation, vendorless)
less_equal = BinaryNumpyPriop(
    numpylessequalimplementation, vendorlessequal)
equal = BinaryNumpyPriop(
    numpyequalimplementation, vendorequal)
not_equal = BinaryNumpyPriop(
    numpynotequalimplementation, vendornotequal)
logical_and = BinaryNumpyPriop(
    numpylogicalandimplementation, vendorlogicaland)
logical_or = BinaryNumpyPriop(
    numpylogicalorimplementation, vendorlogicalor)
logical_xor = BinaryNumpyPriop(
    numpylogicalxorimplementation, vendorlogicalxor)
logical_not = UnaryNumpyPriop(
    numpylogicalnotimplementation, vendorlogicalnot)
maximum = BinaryNumpyPriop(
    numpymaximumimplementation, vendormaximum)
minimum = BinaryNumpyPriop(
    numpyminimumimplementation, vendorminimum)
fmax = BinaryNumpyPriop(
    numpyfmaximplementation, vendorfmax)
fmin = BinaryNumpyPriop(
    numpyfminimplementation, vendorfmin)

isfinite = UnaryNumpyPriop(
    numpyisfiniteimplementation, vendorisfinite)
isinf = UnaryNumpyPriop(
    numpyisinfimplementation, vendorisinf)
isnan = UnaryNumpyPriop(
    numpyisnanimplementation, vendorisnan)
isnat = UnaryNumpyPriop(
    numpyisnatimplementation, vendorisnat)
signbit = UnaryNumpyPriop(
    numpysignbitimplementation, vendorsignbit)
copysign = BinaryNumpyPriop(
    numpycopysignimplementation, vendorcopysign)
nextafter = BinaryNumpyPriop(
    numpynextafterimplementation, vendornextafter)
spacing = UnaryNumpyPriop(
    numpyspacingimplementation, vendorspacing)
modf = UnaryNumpyPriop(
    numpymodfimplementation, vendormodf)
ldexp = BinaryNumpyPriop(
    numpyldexpimplementation, vendorldexp)
frexp = UnaryNumpyPriop(
    numpyfrexpimplementation, vendorfrexp)
floor = UnaryNumpyPriop(
    numpyfloorimplementation, vendorfloor)
ceil = UnaryNumpyPriop(
    numpyceilimplementation, vendorceil)
trunc = UnaryNumpyPriop(
    numpytruncimplementation, vendortrunc)
