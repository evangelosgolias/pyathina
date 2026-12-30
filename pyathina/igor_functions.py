"""Igor Pro built-in functions for the console's Igor Pro emulation.

Each function follows its entry in the Igor Pro reference. Numeric
functions work point by point on whole arrays, so that in a wave assignment
``w = sin(x)`` is evaluated once for all points. Noise functions return a
new random value for every destination point.

Parameter kinds: ``n`` number, ``s`` string, ``w`` wave, ``a`` anything,
``r`` an unevaluated name; ``?`` marks an optional parameter, ``*`` any
number of them.
"""

from __future__ import annotations

import itertools
import math
import re
import time as _time
from datetime import datetime

import numpy as np
import xarray as xr
from scipy import special

from pyathina.igor_runtime import (
    Dims,
    FnCall,
    Function,
    IgorError,
    _double,
    dims_of,
    format_number,
    igor_regex,
    refuse_loop,
    round_away,
)
from pyathina.igor_syntax import Dollar, Group, Ref

FUNCTIONS: dict[str, Function] = {}
_RNG = np.random.default_rng()


def igor(name: str, params: str = "n", returns: str = "n"):
    def register(impl):
        FUNCTIONS[name.casefold()] = Function(name, impl, params, returns, (impl.__doc__ or "").strip())
        return impl

    return register


def _ufunc(name: str, function, doc: str) -> None:
    def impl(call: FnCall, value):
        with np.errstate(all="ignore"):
            return function(np.asarray(value, dtype=np.float64) if not np.iscomplexobj(value) else value)

    impl.__doc__ = doc
    igor(name)(impl)


# ------------------------------------------------------------------ math

for _name, _function, _doc in (
    ("abs", np.abs, "abs(num): absolute value"),
    ("sqrt", np.sqrt, "sqrt(num): square root (NaN for negative numbers)"),
    ("exp", np.exp, "exp(num): e to the power num"),
    ("ln", np.log, "ln(num): natural logarithm"),
    ("log", np.log10, "log(num): logarithm base 10"),
    ("alog", lambda v: np.power(10.0, v), "alog(num): 10 to the power num"),
    ("sin", np.sin, "sin(angle): sine (radians)"),
    ("cos", np.cos, "cos(angle): cosine (radians)"),
    ("tan", np.tan, "tan(angle): tangent (radians)"),
    ("asin", np.arcsin, "asin(num): inverse sine (radians)"),
    ("acos", np.arccos, "acos(num): inverse cosine (radians)"),
    ("atan", np.arctan, "atan(num): inverse tangent (radians)"),
    ("sinh", np.sinh, "sinh(num): hyperbolic sine"),
    ("cosh", np.cosh, "cosh(num): hyperbolic cosine"),
    ("tanh", np.tanh, "tanh(num): hyperbolic tangent"),
    ("asinh", np.arcsinh, "asinh(num): inverse hyperbolic sine"),
    ("acosh", np.arccosh, "acosh(num): inverse hyperbolic cosine"),
    ("atanh", np.arctanh, "atanh(num): inverse hyperbolic tangent"),
    ("floor", np.floor, "floor(num): largest integer not above num"),
    ("ceil", np.ceil, "ceil(num): smallest integer not below num"),
    ("trunc", np.trunc, "trunc(num): integer toward zero"),
    ("round", round_away, "round(num): nearest integer, halves away from zero"),
    ("erf", special.erf, "erf(num): error function"),
    ("erfc", special.erfc, "erfc(num): complementary error function"),
    ("gamma", special.gamma, "gamma(num): gamma function"),
    ("gammln", special.gammaln, "gammln(num): natural log of the gamma function"),
    ("factorial", lambda v: special.factorial(np.trunc(v), exact=False), "factorial(n): n!"),
):
    _ufunc(_name, _function, _doc)


@igor("sign")
def _sign(call, value):
    """sign(num): -1 for negative numbers, else 1"""
    value = np.asarray(value, dtype=np.float64)
    return np.where(value < 0, -1.0, 1.0)


@igor("atan2", "n,n")
def _atan2(call, y, x):
    """atan2(y1, x1): angle of (x1, y1) in radians, -π to π"""
    return np.arctan2(y, x)


@igor("mod", "n,n")
def _mod(call, num, div):
    """mod(num, div): remainder of num/div (sign of num)"""
    with np.errstate(all="ignore"):
        return np.fmod(num, div)


@igor("min", "n,n*")
def _min(call, *values):
    """min(num1, num2, ...): smallest value (NaN if any is NaN)"""
    result = values[0]
    for value in values[1:]:
        result = np.minimum(result, value)
    return result


@igor("max", "n,n*")
def _max(call, *values):
    """max(num1, num2, ...): largest value (NaN if any is NaN)"""
    result = values[0]
    for value in values[1:]:
        result = np.maximum(result, value)
    return result


@igor("limit", "n,n,n")
def _limit(call, num, low, high):
    """limit(num, low, high): num kept between low and high"""
    num = np.asarray(num, dtype=np.float64)
    return np.where(num < low, low, np.where(num > high, high, num))


@igor("numtype")
def _numtype(call, num):
    """numtype(num): 0 normal number, 1 ±INF, 2 NaN"""
    if np.iscomplexobj(num):  # one for each part
        return _numtype(call, np.real(num)) + 1j * _numtype(call, np.imag(num))
    num = np.asarray(num, dtype=np.float64)
    return np.where(np.isnan(num), 2.0, np.where(np.isinf(num), 1.0, 0.0))


@igor("sinc")
def _sinc(call, num):
    """sinc(num): sin(num)/num (1 at 0)"""
    return np.sinc(np.asarray(num, dtype=np.float64) / np.pi)


@igor("sawtooth")
def _sawtooth(call, num):
    """sawtooth(num): (num mod 2π)/2π"""
    return np.mod(np.asarray(num, dtype=np.float64), 2 * np.pi) / (2 * np.pi)


@igor("poly", "w,n")
def _poly(call, coefs, x):
    """poly(coefsWave, x1): coefs[0] + coefs[1]*x1 + coefs[2]*x1^2 + …"""
    terms = _flat(coefs)
    x = np.asarray(x)
    if not np.iscomplexobj(x):
        x, terms = x.astype(np.float64), np.real(terms).astype(np.float64)
    result = np.zeros_like(x)
    with np.errstate(all="ignore"):
        for term in terms[::-1]:
            result = result * x + term
    return result


@igor("gauss", "n,n,n" + ",n?" * 9)
def _gauss(call, *values):
    """gauss(x, xc, wx [, y, yc, wy [, z, zc, wz [, t, tc, wt]]]): normalised Gaussian in 1 to 4 dimensions (center c, standard deviation w)"""
    if len(values) % 3:
        raise IgorError("gauss: each dimension takes a value, a center and a width")
    result = 1.0
    with np.errstate(all="ignore"):
        for value, center, width in zip(values[::3], values[1::3], values[2::3]):
            distance = np.divide(np.subtract(value, center), width)
            result = result * np.exp(-0.5 * distance**2) / np.multiply(width, math.sqrt(2 * math.pi))
    return result


@igor("binomial", "n,n")
def _binomial(call, n, k):
    """binomial(n, k): n!/(k!(n-k)!) (NaN when n or k is NaN or INF)"""
    n, k = np.asarray(n, dtype=np.float64), np.asarray(k, dtype=np.float64)
    finite = np.isfinite(n) & np.isfinite(k)
    # Igor: NaN; scipy gave 0 (and inf for an infinite n).
    result = np.where(finite, special.comb(np.where(finite, n, 0.0), np.where(finite, k, 0.0), exact=False), np.nan)
    return result if result.ndim else float(result)


@igor("Pi", "")
def _pi(call):
    """Pi: π"""
    return math.pi


@igor("e", "")
def _e(call):
    """e: base of the natural logarithm"""
    return math.e


@igor("NaN", "")
def _nan(call):
    """NaN: not a number"""
    return math.nan


@igor("Inf", "")
def _inf(call):
    """Inf: infinity"""
    return math.inf


@igor("DateTime", "")
def _datetime(call):
    """DateTime: seconds since 1904-01-01 (local time)"""
    epoch = datetime(1904, 1, 1)
    return (datetime.now() - epoch).total_seconds()


@igor("ticks", "")
def _ticks(call):
    """ticks: time in 1/60 s units"""
    return float(int(_time.monotonic() * 60))


# Complex numbers.
@igor("cmplx", "n,n")
def _cmplx(call, real, imag):
    """cmplx(realPart, imagPart): a complex number"""
    # Not real + 1j * imag: 0 * INF made the real part NaN.
    result = np.empty(np.broadcast_shapes(np.shape(real), np.shape(imag)), dtype=np.complex128)
    result.real, result.imag = real, imag
    return result[()]


@igor("real")
def _real(call, z):
    """real(z): real part"""
    return np.real(z)


@igor("imag")
def _imag(call, z):
    """imag(z): imaginary part"""
    return np.imag(z)


@igor("conj")
def _conj(call, z):
    """conj(z): complex conjugate"""
    return np.conj(z)


@igor("cabs")
def _cabs(call, z):
    """cabs(z): magnitude"""
    return np.abs(z)


@igor("magsqr")
def _magsqr(call, z):
    """magsqr(z): magnitude squared"""
    return np.abs(z) ** 2


# ----------------------------------------------------------------- noise


def _noise_shape(call: FnCall, *values) -> tuple:
    shape = np.broadcast_shapes(*(np.shape(v) for v in values))
    dest = call.ctx.dest
    if dest is not None:
        shape = np.broadcast_shapes(shape, dest.region_shape)
    return shape


@igor("gnoise", "n,n?")
def _gnoise(call, sdev, rng=None):
    """gnoise(num): Gaussian noise with standard deviation num"""
    if np.iscomplexobj(sdev):  # noise of its own for each part
        return _cmplx(call, _gnoise(call, np.real(sdev)), _gnoise(call, np.imag(sdev)))
    return _RNG.standard_normal(_noise_shape(call, sdev)) * sdev


@igor("enoise", "n,n?")
def _enoise(call, amplitude, rng=None):
    """enoise(num): uniform noise in [-num, num)"""
    if np.iscomplexobj(amplitude):
        return _cmplx(call, _enoise(call, np.real(amplitude)), _enoise(call, np.imag(amplitude)))
    return _RNG.uniform(-1.0, 1.0, _noise_shape(call, amplitude)) * amplitude


@igor("poissonNoise")
def _poisson(call, mean):
    """poissonNoise(num): Poisson-distributed value with mean num (NaN for NaN, INF and negative num)"""
    mean = np.broadcast_to(np.asarray(mean, dtype=np.float64), _noise_shape(call, mean))
    valid = (mean >= 0) & (mean <= 2.0**62)  # False for NaN
    # One number gave an int, which has no astype ("poissonNoise(10)").
    values = np.asarray(_RNG.poisson(np.where(valid, mean, 0.0)), dtype=np.float64)
    result = np.where(valid, values, np.nan)
    return result if result.ndim else float(result)


@igor("expNoise")
def _expnoise(call, mean):
    """expNoise(num): exponentially distributed value with mean num"""
    return _RNG.exponential(1.0, _noise_shape(call, mean)) * mean


@igor("binomialNoise", "n,n")
def _binomialnoise(call, trials, chance):
    """binomialNoise(n, p): random number of successes in n trials of probability p (NaN for p outside 0…1)"""
    shape = _noise_shape(call, trials, chance)
    trials = np.broadcast_to(np.asarray(trials, dtype=np.float64), shape)
    chance = np.broadcast_to(np.asarray(chance, dtype=np.float64), shape)
    valid = (trials >= 0) & np.isfinite(trials) & (chance >= 0) & (chance <= 1)
    count = np.where(valid, np.minimum(np.trunc(trials), 2.0**62), 0).astype(np.int64)
    values = np.asarray(_RNG.binomial(count, np.where(valid, chance, 0.0)), dtype=np.float64)
    return np.where(valid, values, np.nan)


def reseed(seed: float) -> None:
    """SetRandomSeed: the same seed gives the same noise again (every bit
    of the seed counts, not only the 16 that Igor keeps)."""
    global _RNG
    _RNG = np.random.default_rng(int.from_bytes(np.float64(seed).tobytes(), "little"))


# ------------------------------------------------------------- waves


def _per_point(function, *values):
    """Apply a scalar function at every point of array arguments (the result
    is complex where the function gives complex numbers)."""
    if all(np.ndim(v) == 0 for v in values):
        return function(*[float(np.asarray(v)) for v in values])
    arrays = np.broadcast_arrays(*[np.asarray(v, dtype=np.float64) for v in values])
    results = [function(*point) for point in zip(*(a.ravel().tolist() for a in arrays))]
    return np.array(results).reshape(arrays[0].shape)


def _flat(wave) -> np.ndarray:
    """A wave's values as 1D, rows varying fastest (Igor's memory order)."""
    return np.asarray(wave.values).ravel()


def _point_range(wave, x1, x2) -> tuple[int, int]:
    """Points nearest to x1 and x2 (X scaling of dimension 0), clipped."""
    values = _flat(wave)
    count = values.size
    dims = dims_of(wave)
    offset, delta = dims.scaling(0)

    def point(x, default):
        if x is None:
            return default
        if math.isnan(x):
            return default
        if math.isinf(x):
            return count - 1 if (x > 0) == (delta > 0) else 0
        if dims.ndims == 1 and not dims.uniform(0):
            index = float(dims.to_index(0, x))
        else:
            index = (x - offset) / (delta or 1.0)
        return int(min(max(math.floor(index + 0.5), 0), max(count - 1, 0)))

    first = point(x1, 0)
    last = point(x2, count - 1)
    return (first, last) if first <= last else (last, first)


def _range_reduce(wave, x1, x2, reducer, *, real: bool = True):
    """``reducer`` of the points from x1 to x2, in double precision;
    ``real`` False for one that takes complex values too."""
    values = _flat(wave).astype(np.float64) if real else _double(_flat(wave))
    if values.size == 0:
        return math.nan

    def one(a, b):
        first, last = _point_range(wave, a, b)
        return reducer(values[first : last + 1])

    if x1 is None and x2 is None:
        return reducer(values)
    return _per_point(lambda a, b: one(a, b), x1 if x1 is not None else -math.inf, x2 if x2 is not None else math.inf)


@igor("numpnts", "w")
def _numpnts(call, wave):
    """numpnts(waveName): total number of points"""
    return float(np.size(wave.values))


@igor("WaveDims", "w")
def _wavedims(call, wave):
    """WaveDims(wave): number of dimensions (a single image is 2D)"""
    return float(dims_of(wave).ndims if np.size(wave.values) else 0)


@igor("DimSize", "w,n")
def _dimsize(call, wave, dim):
    """DimSize(waveName, dim): number of rows (0), columns (1) or layers (2)"""
    dims = dims_of(wave)
    dim = int(dim)
    return float(dims.sizes[dim]) if 0 <= dim < dims.ndims else 0.0


@igor("DimOffset", "w,n")
def _dimoffset(call, wave, dim):
    """DimOffset(waveName, dim): scaled value of the first point"""
    dims = dims_of(wave)
    dim = int(dim)
    return dims.scaling(dim)[0] if 0 <= dim < dims.ndims else 0.0


@igor("DimDelta", "w,n")
def _dimdelta(call, wave, dim):
    """DimDelta(waveName, dim): scaled step from one point to the next"""
    dims = dims_of(wave)
    dim = int(dim)
    return dims.scaling(dim)[1] if 0 <= dim < dims.ndims else 1.0


@igor("leftx", "w")
def _leftx(call, wave):
    """leftx(waveName): X of point 0"""
    return dims_of(wave).scaling(0)[0]


@igor("deltax", "w")
def _deltax(call, wave):
    """deltax(waveName): X step"""
    return dims_of(wave).scaling(0)[1]


@igor("rightx", "w")
def _rightx(call, wave):
    """rightx(waveName): X of point N (one past the last point)"""
    dims = dims_of(wave)
    return float(dims.to_scale(0, dims.sizes[0]))


@igor("pnt2x", "w,n")
def _pnt2x(call, wave, point):
    """pnt2x(waveName, pointNum): X value of a point (truncated to integer)"""
    return dims_of(wave).to_scale(0, np.trunc(point))


@igor("x2pnt", "w,n")
def _x2pnt(call, wave, x):
    """x2pnt(waveName, x1): point whose X is closest to x1"""
    return round_away(dims_of(wave).to_index(0, x))


@igor("ScaleToIndex", "w,n,n")
def _scaletoindex(call, wave, value, dim):
    """ScaleToIndex(wave, coordValue, dim): element closest to a scaled value"""
    dims = dims_of(wave)
    dim = int(dim)
    if not 0 <= dim < dims.ndims:
        return math.nan
    value = np.asarray(value, dtype=np.float64)
    index = round_away(dims.to_index(dim, value))
    return np.where(np.isfinite(value), index, np.nan)


@igor("IndexToScale", "w,n,n")
def _indextoscale(call, wave, index, dim):
    """IndexToScale(wave, index, dim): scaled value of an element"""
    dims = dims_of(wave)
    dim = int(dim)
    if not 0 <= dim < dims.ndims:
        return math.nan
    index = np.trunc(np.asarray(index, dtype=np.float64))
    return np.where(index > dims.sizes[dim], np.nan, dims.to_scale(dim, index))


@igor("sum", "w,n?,n?")
def _sum(call, wave, x1=None, x2=None):
    """sum(waveName [, x1, x2]): sum of the points (NaN if any is NaN)"""
    return _range_reduce(wave, x1, x2, lambda v: np.sum(v).item(), real=False)


@igor("mean", "w,n?,n?")
def _mean(call, wave, x1=None, x2=None):
    """mean(waveName [, x1, x2]): average of the points (NaN if any is NaN)"""
    return _range_reduce(wave, x1, x2, lambda v: np.mean(v).item() if v.size else math.nan, real=False)


@igor("median", "w,n?,n?")
def _median(call, wave, x1=None, x2=None):
    """median(waveName [, x1, x2]): median, NaNs skipped"""

    def reducer(values):
        values = values[~np.isnan(values)]
        return float(np.median(values)) if values.size else math.nan

    return _range_reduce(wave, x1, x2, reducer)


@igor("Variance", "w,n?,n?")
def _variance(call, wave, x1=None, x2=None):
    """Variance(inWave [, x1, x2]): variance (n-1), NaN and INF ignored"""

    def reducer(values):
        values = values[np.isfinite(values)]
        return float(np.var(values, ddof=1)) if values.size > 1 else math.nan

    return _range_reduce(wave, x1, x2, reducer)


@igor("WaveMax", "w,n?,n?")
def _wavemax(call, wave, x1=None, x2=None):
    """WaveMax(waveName [, x1, x2]): largest value, NaNs ignored"""
    return _range_reduce(wave, x1, x2, lambda v: float(np.nanmax(v)) if np.any(~np.isnan(v)) else math.nan)


@igor("WaveMin", "w,n?,n?")
def _wavemin(call, wave, x1=None, x2=None):
    """WaveMin(waveName [, x1, x2]): smallest value, NaNs ignored"""
    return _range_reduce(wave, x1, x2, lambda v: float(np.nanmin(v)) if np.any(~np.isnan(v)) else math.nan)


def _x_values(wave) -> np.ndarray:
    """X of every point (dimension 0 scaling; other dimensions as 1D)."""
    dims = dims_of(wave)
    if dims.ndims == 1:
        return dims.coords(0)
    offset, delta = dims.scaling(0)
    return offset + delta * np.arange(np.size(wave.values), dtype=np.float64)


def _area(wave, x1, x2):
    values = _double(_flat(wave))
    if values.size == 0:
        return math.nan
    xs = _x_values(wave)
    if xs.size == 1:
        return 0.0
    from pyathina.profile_operations import over_energies

    # (A spectrum scanned up and down has one curve, measured twice.)
    if not over_energies(dims_of(wave).label(0)):
        dims_of(wave).one_way(0)
    if xs[-1] < xs[0]:  # as it lies from left to right, also where x stays the same
        xs, values = xs[::-1], values[::-1]
    turns_back = np.any(np.diff(xs) < 0)
    order = np.argsort(xs, kind="stable")
    xs, values = xs[order], values[order]
    starts = np.flatnonzero(np.diff(xs, prepend=-np.inf))
    readings = np.diff(starts, append=xs.size)
    if turns_back or readings.min() > 1:
        # Readings at one x are one point of the curve, their mean. (Elsewhere
        # two values at one x are a step.)
        values = np.add.reduceat(values, starts) / readings
        xs = xs[starts]
    low_x, high_x = float(xs[0]), float(xs[-1])
    sign = 1.0
    a = low_x if x1 is None else x1
    b = high_x if x2 is None else x2
    if a > b:
        a, b = b, a
        sign = -1.0
    a = min(max(a, low_x), high_x)
    b = min(max(b, low_x), high_x)
    inside = (xs > a) & (xs < b)
    grid = np.concatenate([[a], xs[inside], [b]])
    curve = np.concatenate([[np.interp(a, xs, values)], values[inside], [np.interp(b, xs, values)]])
    if b > a and (first := np.searchsorted(xs, b)) < xs.size and xs[first] == b:
        curve[-1] = values[first]  # a step at b belongs to what follows
    if np.any(np.isnan(curve)) or np.any(np.isnan(values[(xs >= a) & (xs <= b)])):
        return math.nan
    # (np.trapezoid came with NumPy 2 only.)
    return sign * np.sum(np.diff(grid) * (curve[1:] + curve[:-1]) / 2.0).item()


@igor("area", "w,n?,n?")
def _area_fn(call, wave, x1=None, x2=None):
    """area(waveName [, x1, x2]): trapezoidal area between x1 and x2"""
    if x1 is None and x2 is None:
        return _area(wave, None, None)
    return _per_point(lambda a, b: _area(wave, a, b), x1 if x1 is not None else -math.inf, x2 if x2 is not None else math.inf)


@igor("faverage", "w,n?,n?")
def _faverage(call, wave, x1=None, x2=None):
    """faverage(waveName [, x1, x2]): area divided by the X range"""
    xs = _x_values(wave)
    if xs.size == 0:
        return math.nan
    low, high = float(np.min(xs)), float(np.max(xs))

    def one(a, b):
        lo, hi = (a, b) if a <= b else (b, a)
        lo, hi = max(lo, low), min(hi, high)
        if hi <= lo:
            return math.nan
        return _area(wave, lo, hi) / (hi - lo)

    return _per_point(one, x1 if x1 is not None else -math.inf, x2 if x2 is not None else math.inf)


@igor("WaveUnits", "w,n", returns="s")
def _waveunits(call, wave, dim):
    """WaveUnits(waveName, dim): units of a dimension (-1: data units)"""
    dim = int(dim)
    if dim == -1:
        return str(wave.attrs.get("units", ""))
    dims = dims_of(wave)
    return dims.units(dim) if 0 <= dim < dims.ndims else ""


@igor("NameOfWave", "w", returns="s")
def _nameofwave(call, wave):
    """NameOfWave(wave): the wave's name"""
    return wave.name


@igor("WaveExists", "r")
def _waveexists(call, node):
    """WaveExists(wave): 1 if the wave exists"""
    from pyathina.wave_console import Wave

    while isinstance(node, Group):
        node = node.expr
    try:
        if isinstance(node, (Ref, Dollar)):
            # A name, or $"name": 0 when no wave has it, as for a null
            # wave reference in Igor.
            return 1.0 if call.runtime.resolve_wave(node, call.ctx)[0] == "wave" else 0.0
        return 1.0 if isinstance(call.runtime.eval(node, call.ctx), Wave) else 0.0
    except IgorError:
        return 0.0


@igor("WaveType", "w,n?")
def _wavetype(call, wave, selector=0):
    """WaveType(waveName [, selector]): number type code (2 float, 4 double, …)"""
    if int(selector) == 1:
        return 1.0
    if int(selector) in (2, 3):
        return 1.0 if int(selector) == 2 else 0.0
    dtype = np.dtype(wave.dtype)
    code = 0
    if np.issubdtype(dtype, np.complexfloating):
        code |= 1
        dtype = np.empty(0, dtype).real.dtype
    if dtype == np.float32:
        code |= 2
    elif dtype == np.float64:
        code |= 4
    elif np.issubdtype(dtype, np.integer):
        code |= {1: 8, 2: 0x10, 4: 0x20, 8: 0x80}[dtype.itemsize]
        if np.issubdtype(dtype, np.unsignedinteger):
            code |= 0x40
    return float(code)


@igor("note", "w", returns="s")
def _note(call, wave):
    """note(waveName): the wave note"""
    return call.runtime.wave_note(wave)


@igor("norm", "w")
def _norm(call, wave):
    """norm(srcWave): square root of the sum of squares"""
    values = _double(np.asarray(wave.values))
    return float(np.sqrt(np.sum(np.abs(values) ** 2)))


@igor("interp", "n,w,w")
def _interp(call, x, xwave, ywave):
    """interp(x1, xwaveName, ywaveName): linear interpolation in an XY pair"""
    xs = _flat(xwave).astype(np.float64)
    ys = _flat(ywave).astype(np.float64)
    count = min(xs.size, ys.size)
    xs, ys = xs[:count], ys[:count]
    refuse_loop(xs)
    if count >= 2 and xs[0] > xs[-1]:
        xs, ys = xs[::-1], ys[::-1]
    return np.interp(np.asarray(x, dtype=np.float64), xs, ys)


def interp_nd(wave, positions, ndims: int):
    """Between the points of a wave of ``ndims`` dimensions, each with its share;
    NaN outside, and where one without a value has a share. Angles the short
    way: 180° between 178° and -178°, not 0°."""
    from pyathina.models import AXES_3D, ImageStack
    from pyathina.profile_sampling import sampled_angle_period

    dims = dims_of(wave)
    if dims.ndims != ndims:
        raise IgorError(f"Interp{ndims}D needs a {ndims}D wave ('{wave.name}' has {dims.ndims} dimensions)")
    values = np.asarray(wave.values, dtype=np.float64)
    if dims.ndims == 2:
        values = values[0] if values.ndim == 3 else values
        axes_order = (1, 0)  # numpy (y, x)
    else:
        axes_order = (2, 1, 0)
    fractional = [np.asarray(dims.to_index(dim, value), dtype=np.float64) for dim, value in enumerate(positions)]
    grid = np.broadcast_arrays(*fractional)
    shape = grid[0].shape
    inside = np.ones(shape, dtype=bool)
    sides = [None] * len(grid)  # by numpy's axes: the two points beside each place, and their shares
    for dim, part in enumerate(grid):
        last = dims.sizes[dim] - 1
        inside &= (part >= -1e-9) & (part <= last + 1e-9)
        part = np.clip(np.nan_to_num(part), 0, max(last, 0))
        before = np.minimum(np.floor(part).astype(np.intp), max(last - 1, 0))
        share = part - before
        sides[axes_order[dim]] = ((before, 1.0 - share), (np.minimum(before + 1, last), share))
    corners = [
        (np.prod([share for _index, share in corner], axis=0), values[tuple(index for index, _share in corner)])
        for corner in itertools.product(*sides)
    ]
    # (A layer or a mask of a wave is no stack by itself.)
    layers = xr.DataArray(np.reshape(values, (-1, *values.shape[-2:])), dims=AXES_3D, attrs=wave._own().attrs)
    period = sampled_angle_period(ImageStack.from_xarray(layers), values)
    if period is not None:
        # Each within half a turn of the nearest one.
        nearest = np.argmax([weight for weight, _value in corners], axis=0)
        middle = np.choose(nearest, [value for _weight, value in corners])
        corners = [(weight, value - period * np.round((value - middle) / period)) for weight, value in corners]
    # (On a pixel its neighbours have no share: one of them without a value does not count.)
    result = sum(np.where(weight > 0, weight * value, 0.0) for weight, value in corners)
    if period is not None:  # back into the turn of the map
        low, high = np.fmin.reduce(values, axis=None), np.fmax.reduce(values, axis=None)
        turns = ((-0.5 * period, 0.5 * period), (0.0, period))
        start = next((first for first, last in turns if first <= low and high <= last), low)
        result = np.where((result < start) | (result > start + period), start + np.mod(result - start, period), result)
    return np.where(inside, result, np.nan)


@igor("Interp2D", "w,n,n")
def _interp2d(call, wave, x, y):
    """Interp2D(srcWaveName, x, y): bilinear interpolation (NaN outside)"""
    return interp_nd(wave, (x, y), 2)


@igor("Interp3D", "w,n,n,n")
def _interp3d(call, wave, x, y, z):
    """Interp3D(srcWave, x, y, z): trilinear interpolation (NaN outside)"""
    return interp_nd(wave, (x, y, z), 3)


@igor("BinarySearch", "w,n")
def _binarysearch(call, wave, value):
    """BinarySearch(waveName, val): point p with w[p] <= val < w[p+1] (falling: w[p] >= val > w[p+1])"""
    values = _flat(wave).astype(np.float64)

    def one(val):
        if values.size == 0:
            return -3.0
        increasing = values[-1] >= values[0]
        data = values if increasing else values[::-1]
        if val < data[0] or val > data[-1]:
            before = (val < values[0]) if increasing else (val > values[0])
            return -1.0 if before else -2.0
        if not increasing:  # the last p with w[p] >= val, also among equal values
            return float(values.size - 1 - int(np.searchsorted(data, val, side="left")))
        index = int(np.searchsorted(data, val, side="right") - 1)
        return float(min(index, values.size - 1))

    return _per_point(one, value)


@igor("BinarySearchInterp", "w,n")
def _binarysearchinterp(call, wave, value):
    """BinarySearchInterp(waveName, val): fractional point where w = val"""
    values = _flat(wave).astype(np.float64)
    positions = np.arange(values.size, dtype=np.float64)

    def one(val):
        if values.size == 0:
            return math.nan
        data, index = (values, positions) if values[-1] >= values[0] else (values[::-1], positions[::-1])
        if val < data[0] or val > data[-1]:
            return math.nan
        return float(np.interp(val, data, index))

    return _per_point(one, value)


# --------------------------------------------------------------- strings


@igor("num2str", "n,s?", returns="s")
def _num2str(call, num, fmt=None):
    """num2str(num [, formatStr]): number as text ("%.5g")"""
    if np.ndim(num) != 0:
        raise IgorError("num2str needs a single number")
    if fmt is None:
        return format_number(num, 5)
    from pyathina.igor_operations import format_printf

    return format_printf(fmt, [num])


@igor("num2istr", "n", returns="s")
def _num2istr(call, num):
    """num2istr(num): rounded number as text"""
    value = float(round_away(num))
    return format_number(value, 17) if math.isfinite(value) else format_number(value)


@igor("str2num", "s")
def _str2num(call, text):
    """str2num(str): the number at the start of str (NaN if none)"""
    match = re.match(r"[ \t]*([-+]?(?:0[xX][0-9A-Fa-f]+|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|inf|nan))", text, re.I)
    if not match:
        return math.nan
    token = match.group(1)
    if token.lower().lstrip("+-").startswith("0x"):
        return float(int(token, 16))
    return float(token)


@igor("strlen", "s")
def _strlen(call, text):
    """strlen(str): number of bytes"""
    return float(len(text.encode("utf-8")))


@igor("PadString", "s,n,n", returns="s")
def _padstring(call, text, length, pad):
    """PadString(str, finalLength, padValue): str padded to finalLength bytes with the character padValue (0x20 a space), or cut"""
    if not math.isfinite(length):
        raise IgorError("PadString: finalLength is a number of bytes")
    if not 0 <= pad < 128:
        # Text is UTF-8: a byte from 128 to 255 is not a character on its own.
        raise IgorError("PadString: padValue is a character code from 0 to 127 (0x20 is a space)")
    length = max(int(length), 0)
    # A cut inside a character drops that character's bytes; padding makes up the length.
    text = text.encode("utf-8")[:length].decode("utf-8", errors="ignore")
    return text + chr(int(pad)) * (length - len(text.encode("utf-8")))


@igor("strsearch", "s,s,n,n?")
def _strsearch(call, text, find, start, options=0):
    """strsearch(str, findThisStr, start [, options]): position or -1"""
    options = int(options)
    haystack, needle = (text.lower(), find.lower()) if options & 2 else (text, find)
    if math.isnan(start):
        return -1.0
    if math.isinf(start):
        start = len(text) - 1 if start > 0 else 0
    start = int(min(max(start, 0), max(len(text) - 1, 0)))
    if options & 1:
        return float(haystack.rfind(needle, 0, start + len(needle)))
    return float(haystack.find(needle, start))


@igor("ReplaceString", "s,s,s,n?,n?", returns="s")
def _replacestring(call, old, text, new, case_sense=0, max_replace=math.inf):
    """ReplaceString(replaceThisStr, inStr, withThisStr [, caseSense [, maxReplace]]): inStr with the text replaced (case-insensitive unless caseSense)"""
    if not old or max_replace < 1:
        return text
    count = 0 if math.isinf(max_replace) else int(max_replace)
    flags = 0 if case_sense else re.IGNORECASE
    return re.sub(re.escape(old), lambda m: new, text, count=count, flags=flags)


@igor("UpperStr", "s", returns="s")
def _upper(call, text):
    """UpperStr(str): upper case"""
    return text.upper()


@igor("LowerStr", "s", returns="s")
def _lower(call, text):
    """LowerStr(str): lower case"""
    return text.lower()


@igor("TrimString", "s,n?", returns="s")
def _trim(call, text, simplify=0):
    """TrimString(str [, simplifyInternalSpaces]): whitespace removed at the ends"""
    text = text.strip(" \t\r\n")
    return re.sub(r"[ \t\r\n]+", " ", text) if simplify else text


@igor("char2num", "s")
def _char2num(call, text):
    """char2num(str): code of the first character"""
    return float(ord(text[0])) if text else math.nan


@igor("num2char", "n,n?", returns="s")
def _num2char(call, num, options=0):
    """num2char(num [, options]): the character with this code"""
    if not 0 <= num < 0x110000 or 0xD800 <= num < 0xE000:
        raise IgorError("num2char: num is a character code, 0 to 0x10FFFF (but not 0xD800 to 0xDFFF)")
    return chr(int(num))


@igor("CmpStr", "s,s,n?")
def _cmpstr(call, a, b, flags=0):
    """CmpStr(str1, str2 [, flags]): 0 if equal, -1 or 1 otherwise (case-insensitive)"""
    flags = int(flags)
    if flags == 2:
        return 0.0 if a == b else 1.0
    if flags == 0:
        a, b = a.casefold(), b.casefold()
    return float((a > b) - (a < b))


def _match(text: str, pattern: str) -> bool:
    negate = pattern.startswith("!")
    if negate:
        pattern = pattern[1:]
    regex = "^" + ".*".join(re.escape(part) for part in pattern.split("*")) + "$"
    matched = re.match(regex, text, re.IGNORECASE | re.DOTALL) is not None
    return matched != negate


@igor("StringMatch", "s,s")
def _stringmatch(call, text, pattern):
    """StringMatch(string, matchStr): 1 if string matches (* wildcard, ! negates)"""
    return 1.0 if _match(text, pattern) else 0.0


@igor("SelectString", "n,s,s,s?", returns="s")
def _selectstring(call, which, first, second, third=None):
    """SelectString(whichOne, str1, str2 [, str3]): str1 if whichOne is 0, else str2 (with str3: negative, zero, positive)"""
    if math.isnan(which):
        return ""
    if third is None:
        return first if which == 0 else second
    return first if which < 0 else second if which == 0 else third


@igor("SelectNumber", "n,n,n,n?")
def _selectnumber(call, which, first, second, third=None):
    """SelectNumber(whichOne, val1, val2 [, val3]): val1 if whichOne is 0, else val2 (with val3: negative, zero, positive)"""
    which = np.asarray(which, dtype=np.float64)
    if third is None:
        result = np.where(which == 0, first, second)
    else:
        result = np.where(which < 0, first, np.where(which == 0, second, third))
    return np.where(np.isnan(which), np.nan, result)


def _items(text: str, separator: str) -> list[str]:
    if text == "" or separator == "":
        return []
    items = text.split(separator)
    if items and items[-1] == "":
        items.pop()
    return items


@igor("ItemsInList", "s,s?")
def _itemsinlist(call, text, separator=";"):
    """ItemsInList(listStr [, listSepStr]): number of items"""
    return float(len(_items(text, separator)))


@igor("StringFromList", "n,s,s?,n?", returns="s")
def _stringfromlist(call, index, text, separator=";", offset=0):
    """StringFromList(index, listStr [, listSepStr [, offset]]): item number index of a list ("a;b;c;"), from offset bytes on"""
    if not (index >= 0 and math.isfinite(offset)):
        return ""
    if offset > 0:
        # offset counts bytes, as strlen does: offset += strlen(item) + 1 steps through a list.
        data = text.encode("utf-8")
        text = data[int(min(offset, len(data))):].decode("utf-8", errors="replace")
    items = _items(text, separator)
    return items[int(index)] if index < len(items) else ""


@igor("AddListItem", "s,s,s?,n?", returns="s")
def _addlistitem(call, item, text, separator=";", index=0):
    """AddListItem(itemStr, listStr [, listSepStr [, itemNum]]): the list with an item inserted (at the start by default)"""
    if separator == "":
        return text
    items = _items(text, separator)
    position = 0 if not index > 0 else len(items) if index >= len(items) else int(index)
    items.insert(position, item)
    return separator.join(items) + separator


@igor("RemoveFromList", "s,s,s?,n?", returns="s")
def _removefromlist(call, remove, text, separator=";", match_case=1):
    """RemoveFromList(itemOrListStr, listStr [, listSepStr [, matchCase]]): the list without these items"""
    only_separators = separator != "" and text.replace(separator, "") == ""
    if not remove or not text or not separator:
        return "" if only_separators else text
    key = (lambda s: s) if match_case else str.casefold
    wanted = {key(t) for t in _items(remove, separator)}
    pieces = text.split(separator)
    out = []
    for index, piece in enumerate(pieces):
        last = index == len(pieces) - 1
        if last and piece == "":
            break
        if key(piece) in wanted:
            continue  # the item and its separator
        out.append(piece + ("" if last else separator))
    result = "".join(out)
    return "" if result.replace(separator, "") == "" else result


@igor("WhichListItem", "s,s,s?,n?,n?")
def _whichlistitem(call, item, text, separator=";", start=0, match_case=1):
    """WhichListItem(itemStr, listStr [, listSepStr [, startIndex [, matchCase]]]): index of an item, or -1"""
    items = _items(text, separator)
    if not 0 <= start < max(len(items), 1):
        return -1.0
    start = int(start)
    key = (lambda s: s) if match_case else str.casefold
    for index in range(start, len(items)):
        if key(items[index]) == key(item):
            return float(index)
    return -1.0


@igor("RemoveListItem", "n,s,s?,n?", returns="s")
def _removelistitem(call, index, text, separator=";", offset=0):
    """RemoveListItem(index, listStr [, listSepStr [, offset]]): the list without item number index"""
    if separator != "" and text != "" and text.replace(separator, "") == "":
        return ""
    if separator == "" or not math.isfinite(offset):
        return text
    data, sep = text.encode("utf-8"), separator.encode("utf-8")
    first = int(min(max(offset, 0), len(data)))
    head, tail = data[:first], data[first:]
    pieces = tail.split(sep) if tail else []
    count = len(pieces) - (1 if len(pieces) > 1 and pieces[-1] == b"" else 0)
    if not 0 <= index < count:
        return text
    number = int(index)
    begin = sum(len(piece) + len(sep) for piece in pieces[:number])
    end = begin + len(pieces[number]) + (len(sep) if number < len(pieces) - 1 else 0)
    result = (head + tail[:begin] + tail[end:]).decode("utf-8", errors="replace")
    return "" if result.replace(separator, "") == "" else result


@igor("FindListItem", "s,s,s?,n?,n?")
def _findlistitem(call, item, text, separator=";", start=0, match_case=1):
    """FindListItem(itemStr, listStr [, listSepStr [, start [, matchCase]]]): byte offset where the item starts, or -1"""
    data, sep = text.encode("utf-8"), separator.encode("utf-8")
    if not data or not sep or not 0 <= start <= len(data) - 1:
        return -1.0
    key = (lambda value: value) if match_case else (lambda value: value.decode("utf-8", errors="replace").casefold())
    wanted = key(item.encode("utf-8"))
    pieces = data.split(sep)
    position = 0
    for number, piece in enumerate(pieces):
        if number == len(pieces) - 1 and piece == b"" and number > 0:
            break
        if position >= start and key(piece) == wanted:
            return float(position)
        position += len(piece) + len(sep)
    return -1.0


def _by_key(key: str, text: str, key_sep: str, list_sep: str, match_case) -> str | None:
    if not key or not text:
        return None
    for entry in _items(text, list_sep):
        name, sep, value = entry.partition(key_sep)
        if not sep:
            continue
        if (name == key) if match_case else (name.casefold() == key.casefold()):
            return value
    return None


@igor("StringByKey", "s,s,s?,s?,n?", returns="s")
def _stringbykey(call, key, text, key_sep=":", list_sep=";", match_case=0):
    """StringByKey(keyStr, kwListStr [, keySepStr [, listSepStr [, matchCase]]]): value of a key in a "KEY:value;KEY2:value2;" list"""
    value = _by_key(key, text, key_sep, list_sep, match_case)
    return value if value is not None else ""


@igor("NumberByKey", "s,s,s?,s?,n?")
def _numberbykey(call, key, text, key_sep=":", list_sep=";", match_case=0):
    """NumberByKey(keyStr, kwListStr [, keySepStr [, listSepStr [, matchCase]]]): numeric value of a key (NaN if missing)"""
    value = _by_key(key, text, key_sep, list_sep, match_case)
    return _str2num(call, value) if value is not None else math.nan


_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
)
_DAY_NAMES = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")


# In English on every computer (strftime writes the names of its language).
@igor("date", "", returns="s")
def _date(call):
    """date(): today's date as text (Mon, Mar 15, 1993)"""
    now = datetime.now()
    return f"{_DAY_NAMES[now.isoweekday() % 7][:3]}, {_MONTH_NAMES[now.month - 1][:3]} {now.day}, {now.year}"


@igor("time", "", returns="s")
def _time_fn(call):
    """time(): the time as text"""
    now = datetime.now()
    return f"{now.hour % 12 or 12}:{now:%M:%S} {'AM' if now.hour < 12 else 'PM'}"


@igor("Secs2Date", "n,n,s?", returns="s")
def _secs2date(call, seconds, fmt, sep="-"):
    """Secs2Date(seconds, format [, sep]): date of an Igor time (seconds since 1904; -2: YYYY-MM-DD with sep)"""
    date = _igor_date(seconds)
    if date is None:
        return ""
    year, month, day, weekday = date
    fmt = int(fmt)
    if fmt == -2:
        # Four characters at least, the sign included: 0005, -005, 12000.
        return sep.join((f"{year:04d}", f"{month:02d}", f"{day:02d}"))
    if fmt == -1:
        # Fixed length, with the day of the week: 1 Sunday … 7 Saturday;
        # the year padded with spaces, as Igor's ("04/03/   5 (6)").
        return f"{day:02d}/{month:02d}/{year:4d} ({weekday})"
    if fmt == 0:
        return f"{month}/{day}/{year % 100:02d}"
    if fmt == 1:
        return f"{_DAY_NAMES[weekday - 1]}, {_MONTH_NAMES[month - 1]} {day}, {year}"
    return f"{_DAY_NAMES[weekday - 1][:3]}, {_MONTH_NAMES[month - 1][:3]} {day}, {year}"


@igor("Secs2Time", "n,n,n?", returns="s")
def _secs2time(call, seconds, fmt, digits=0):
    """Secs2Time(seconds, format [, fracDigits]): time of an Igor time (4, 5: elapsed time)"""
    seconds = float(seconds)
    if not math.isfinite(seconds):
        return ""
    fmt = int(fmt)
    elapsed = fmt in (4, 5)
    with_seconds = fmt not in (0, 2, 4)
    # Fractional seconds only with formats 3 and 5, as in Igor.
    digits = max(0, min(int(digits), 9)) if fmt in (3, 5) else 0
    span = abs(seconds) if elapsed else seconds % 86400.0
    # As Igor: the whole seconds are cut down, never rounded up, and the
    # fraction is rounded to its digits but stops at .99…9 (59.996 s with 2
    # digits is 00:00:59.99, not 00:01:00.00).
    whole = math.floor(span)
    fraction = f"{span - whole:.{digits}f}" if digits else ""
    if fraction.startswith("1"):
        fraction = "0." + "9" * digits
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    if fmt in (0, 1):
        text = f"{int(hours) % 12 or 12}:{int(minutes):02d}"
    else:
        # Every negative elapsed time has its sign, even one under a second.
        sign = "-" if elapsed and seconds < 0 else ""
        text = f"{sign}{int(hours):02d}:{int(minutes):02d}"
    if with_seconds:
        text += f":{int(secs):02d}" + fraction[1:]
    if fmt in (0, 1):
        text += " AM" if hours < 12 else " PM"
    return text


@igor("date2secs", "n,n,n")
def _date2secs(call, year, month, day):
    """date2secs(year, month, day): seconds from 1904-01-01 to the date (-1, -1, -1: local time minus UTC)"""

    def one(year, month, day):
        if year == -1 and month == -1 and day == -1:
            return float(_time.localtime().tm_gmtoff)
        if not all(math.isfinite(v) for v in (year, month, day)):
            return math.nan
        year, month, day = int(year), int(month), int(day)
        # No year 0 in Igor's (Gregorian) calendar: -1 is 1 BC.
        if year == 0 or not -32768 <= year <= 32767 or not 1 <= month <= 12:
            return math.nan
        return 86400.0 * (_days_from_civil(year + 1 if year < 0 else year, month, day) - _DAYS_TO_1904)

    if np.ndim(year) == np.ndim(month) == np.ndim(day) == 0:
        return one(float(year), float(month), float(day))
    return np.vectorize(one, otypes=[np.float64])(year, month, day)


def _days_from_civil(year: int, month: int, day: int) -> int:
    """Days from 1970-01-01 to a date of the proleptic Gregorian calendar
    (astronomical years: 0 is 1 BC), for any year."""
    year -= month <= 2
    era = year // 400
    year_of_era = year - era * 400
    day_of_year = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5 + day - 1
    day_of_era = year_of_era * 365 + year_of_era // 4 - year_of_era // 100 + day_of_year
    return era * 146097 + day_of_era - 719468


_DAYS_TO_1904 = _days_from_civil(1904, 1, 1)


def _civil_from_days(days: int) -> tuple[int, int, int]:
    """The date of the proleptic Gregorian calendar ``days`` after
    1970-01-01 (astronomical years: 0 is 1 BC), for any year; the inverse of
    _days_from_civil."""
    days += 719468
    era = days // 146097
    day_of_era = days - era * 146097
    year_of_era = (
        day_of_era - day_of_era // 1460 + day_of_era // 36524 - day_of_era // 146096
    ) // 365
    day_of_year = day_of_era - (365 * year_of_era + year_of_era // 4 - year_of_era // 100)
    shifted_month = (5 * day_of_year + 2) // 153
    day = day_of_year - (153 * shifted_month + 2) // 5 + 1
    month = shifted_month + 3 if shifted_month < 10 else shifted_month - 9
    return year_of_era + era * 400 + (month <= 2), month, day


def _igor_date(seconds):
    """(year, month, day, weekday 1 Sunday … 7 Saturday) of an Igor time
    (seconds since 1904-01-01), with Igor's years (no year 0: -1 is 1 BC),
    or None outside the years Igor's dates reach (-32768 to 32767).
    (Python's datetime, used before, stopped at 1 to 9999.)"""
    seconds = float(seconds)
    if not math.isfinite(seconds):
        return None
    days = math.floor(seconds / 86400.0) + _DAYS_TO_1904
    year, month, day = _civil_from_days(days)
    if year <= 0:
        year -= 1
    if not -32768 <= year <= 32767:
        return None
    # 1970-01-01, day 0, was a Thursday: 5.
    return year, month, day, (days + 4) % 7 + 1


# -------------------------------------------------------- objects and folders


# WaveList's options on the number type, by their bit in WaveType's code
# (0: athina has no waves of text, data folders or waves) ...
_WAVELIST_TYPES = {
    "CMPLX": 1, "SP": 2, "DP": 4, "BYTE": 8, "WORD": 0x10, "INTEGER": 0x20, "UNSIGNED": 0x40, "INT64": 0x80,
    "TEXT": 0, "DF": 0, "WAVE": 0,
}
# ... and on the size, MINROWS to MAXCHUNKS, by dimension.
_WAVELIST_SIZES = {
    limit + name: dim for dim, name in enumerate(("ROWS", "COLS", "LAYERS", "CHUNKS")) for limit in ("MIN", "MAX")
}


def _has_option(wave, key: str, number: float) -> bool:
    if key == "DIMS":
        return _wavedims(None, wave) == number
    if key in _WAVELIST_TYPES:
        return bool(int(_wavetype(None, wave)) & _WAVELIST_TYPES[key]) == bool(number)
    size = _dimsize(None, wave, _WAVELIST_SIZES[key])
    return size >= number if key.startswith("MIN") else size <= number


@igor("WaveList", "s,s,s", returns="s")
def _wavelist(call, pattern, separator, options):
    """WaveList(matchStr, separatorStr, optionsStr): names in the current data folder, all of them or those that meet options such as "DIMS:2,CMPLX:0,MINROWS:5" (number type, dimensions and size)"""
    runtime = call.runtime
    wanted = []
    for option in [o.strip() for o in options.split(",") if o.strip()]:
        key, _, value = option.upper().partition(":")
        number = _str2num(call, value)
        if key not in {"DIMS", *_WAVELIST_TYPES, *_WAVELIST_SIZES} or math.isnan(number):
            raise IgorError(f"WaveList: the option {option} is not available in athina")
        wanted.append((key, number))
    return "".join(
        item.name + separator
        for item in runtime.experiment.items(runtime.current_folder())
        if _match(item.name, pattern) and all(_has_option(runtime.read(item), *option) for option in wanted)
    )


@igor("GetDataFolder", "n", returns="s")
def _getdatafolder(call, mode):
    """GetDataFolder(mode): 0 the name, 1 the full path of the current data folder"""
    runtime = call.runtime
    folder = runtime.current_folder()
    if int(mode):
        return runtime.folder_text(folder)
    return runtime.experiment.get_folder(folder).name


@igor("DataFolderDir", "n", returns="s")
def _datafolderdir(call, mode):
    """DataFolderDir(mode): FOLDERS, WAVES, VARIABLES and STRINGS of the current folder"""
    return call.runtime.folder_listing(int(mode))


@igor("CountObjects", "s,n")
def _countobjects(call, path, kind):
    """CountObjects(sourceFolderStr, objectType): 1 waves, 2 variables, 3 strings, 4 folders"""
    runtime = call.runtime
    folder = runtime.folder_from_path(path) if path else runtime.current_folder()
    kind = int(kind)
    if kind == 1:
        return float(len(runtime.experiment.items(folder)))
    if kind == 4:
        return float(len(runtime.experiment.folders(folder)))
    numeric, strings = runtime.variable_names()
    return float(len(numeric if kind == 2 else strings))


@igor("exists", "s")
def _exists(call, name):
    """exists(objNameStr): 0 unused, 1 wave, 2 variable, 3 function, 4 operation"""
    runtime = call.runtime
    prefix, leaf = runtime.split_name(name)
    try:
        folder = runtime.folder_from_path(prefix) if prefix else runtime.current_folder()
    except IgorError:
        return 0.0
    if runtime.find_wave(leaf, folder, alias=False) is not None:
        return 1.0
    if not prefix and runtime.variable_key(leaf) is not None:
        return 2.0
    if leaf.casefold() in FUNCTIONS:
        return 3.0
    if leaf.casefold() in runtime.operations:
        return 4.0
    return 0.0


@igor("GrepString", "s,s")
def _grepstring(call, text, pattern):
    """GrepString(string, regExprStr): 1 if the regular expression matches"""
    try:
        return 1.0 if re.search(igor_regex(pattern), text) else 0.0
    except re.error as error:
        raise IgorError(f"GrepString: {error}") from error


@igor("ListMatch", "s,s,s?", returns="s")
def _listmatch(call, text, pattern, separator=";"):
    """ListMatch(listStr, matchStr [, listSepStr]): items matching (* wildcard)"""
    return "".join(item + separator for item in _items(text, separator) if _match(item, pattern))


@igor("SortList", "s,s?,n?", returns="s")
def _sortlist(call, text, separator=";", options=0):
    """SortList(listStr [, listSepStr [, options]]): 1 descending, 2 numeric, 4 case-insensitive, 8 and 16 alphanumeric, 32 unique"""
    options = int(options)
    items = _items(text, separator)
    if options & 32:
        seen, unique = set(), []
        for item in items:
            key = item.casefold() if options & 4 else item
            if key not in seen:
                seen.add(key)
                unique.append(item)
        items = unique
    if options & 2:
        # Items that are no number after the numbers.
        key = lambda item: (math.isnan(number := float(_str2num(call, item))), 0.0 if math.isnan(number) else number)
    elif options & (8 | 16):
        # Alphanumeric: letters in alphabetical order, numbers by value
        # (wave9 before wave10); 8 breaks ties by case, lower case first
        # (Igor: "Zx;abc;All;" with 8 gives "abc;All;Zx;").
        def key(item):
            parts = [(0, int(part), "") if part.isdecimal() else (1, 0, part.casefold()) for part in re.split(r"(\d+)", item) if part]
            return (parts, item.swapcase()) if options & 8 else parts
    elif options & 4:
        key = str.casefold
    else:
        key = None
    items = sorted(items, key=key, reverse=bool(options & 1))
    return "".join(item + separator for item in items)


@igor("RemoveEnding", "s,s?", returns="s")
def _removeending(call, text, ending=None):
    """RemoveEnding(str [, endingStr]): str without the ending (or its last character, accents included)"""
    if ending is None:
        return _without_last_grapheme(text)
    if ending and text.casefold().endswith(ending.casefold()):
        return text[: len(text) - len(ending)]
    return text


def _without_last_grapheme(text: str) -> str:
    """``text`` without what shows as its last character: a letter with its
    combining marks (C and a combining cedilla: Ç), an emoji with its
    modifiers and joined emoji."""
    import unicodedata

    def attached(char: str) -> bool:
        return (
            unicodedata.combining(char) != 0
            or unicodedata.category(char) in ("Mn", "Me", "Mc")
            or "\ufe00" <= char <= "\ufe0f"  # variation selectors
            or "\U0001f3fb" <= char <= "\U0001f3ff"  # skin tones
        )

    end = len(text)
    while end > 0:
        while end > 0 and attached(text[end - 1]):
            end -= 1
        end -= 1  # the base character
        if end > 0 and text[end - 1] == "\u200d":  # joined to the one before
            end -= 1
            continue
        break
    return text[: max(end, 0)]


@igor("DataFolderExists", "s")
def _datafolderexists(call, path):
    """DataFolderExists(dataFolderNameStr): 1 if the data folder exists"""
    if not path:
        return 1.0
    try:
        call.runtime.folder_from_path(path)
    except IgorError:
        return 0.0
    return 1.0


@igor("VariableList", "s,s,n", returns="s")
def _variablelist(call, pattern, separator, code):
    """VariableList(matchStr, separatorStr, variableTypeCode): numeric variables (4 real, 5 complex)"""
    numeric, _ = call.runtime.variable_names()
    names = []
    for name in numeric:
        value = call.runtime.get_variable(name)
        is_complex = isinstance(value, complex)
        if int(code) == 5 and not is_complex:
            continue
        if int(code) == 4 and is_complex:
            continue
        if _match(name, pattern):
            names.append(name)
    return "".join(name + separator for name in names)


@igor("StringList", "s,s", returns="s")
def _stringlist(call, pattern, separator):
    """StringList(matchStr, separatorStr): string variables"""
    _, strings = call.runtime.variable_names()
    return "".join(name + separator for name in strings if _match(name, pattern))


@igor("IgorVersion", "")
def _igorversion(call):
    """IgorVersion(): the Igor Pro version emulated (10)"""
    return 10.0


def describe() -> list[str]:
    """One line per function, for ``Commands``."""
    return [f"{function.doc or function.name}" for _, function in sorted(FUNCTIONS.items())]


__all__ = ["FUNCTIONS", "Dims", "describe"]
