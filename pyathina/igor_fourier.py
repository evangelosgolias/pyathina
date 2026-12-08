"""Igor Pro's discrete Fourier transforms (the console's FFT and IFFT), as
Igor's manual defines them ("Fourier Transforms", after Numerical Recipes):

    forward  F[n] = Σ f[k] exp(+2πi kn/N)
    inverse  f[k] = (1/N) Σ F[n] exp(−2πi kn/N)

That is numpy's transform with i the other way round: for real f, Igor's
F is the complex conjugate of ``numpy.fft.rfft(f)``. A real wave's
transform keeps the first dimension's non-negative frequencies (N/2 + 1
points); Igor rotates the other dimensions, and every dimension of a
complex wave's transform, so that zero frequency is at point N/2. Its IFFT
rotates a complex result's input back by N/2 whatever its scaling (unless
/Z), although Igor's IFFT page says only when the first point is not at
x = 0. All of this was checked in Igor Pro 9.05 (8 December 2026).

Arrays here are in Igor's order: (rows, columns, layers, chunks).
"""

from __future__ import annotations

import math

import numpy as np

# FFT /WINF windows, from Igor's FFT page: n = 0 … N−1, or the centred
# n − N/2 for the windows Igor writes over −N/2 … N/2.
_BLACKMAN = {
    "blackman367": (0.42659071, 0.49656062, 0.07684867, 0.0),
    "blackman361": (0.44959, 0.49364, 0.05677, 0.0),
    "blackman492": (0.35875, 0.48829, 0.14128, 0.01168),
    "blackman474": (0.40217, 0.49703, 0.09392, 0.00183),
}
# Flat-top windows: w(n) = Σ c_k cos(k z), z = 2πn/N.
_FLAT_TOP = {
    "sft3f": (0.26526, -0.5, 0.23474),
    "sft3m": (0.28235, -0.52105, 0.19659),
    "ftni": (0.2810639, -0.5208972, 0.1980399),
    "sft4f": (0.21706, -0.42103, 0.28294, -0.07897),
    "sft5f": (0.1881, -0.36923, 0.28702, -0.13077, 0.02488),
    "sft4m": (0.241906, -0.460841, 0.255381, -0.041872),
    "fthp": (1.0, -1.912510941, 1.079173272, -0.1832630879),
    "hft70": (1.0, -1.90796, 1.07349, -0.18199),
    "ftsrs": (1.0, -1.93, 1.29, -0.388, 0.028),
    "sft5m": (0.209671, -0.407331, 0.281225, -0.092669, 0.0091036),
    "hft90d": (1.0, -1.942604, 1.340318, -0.440811, 0.043097),
    "hft95": (1.0, -1.9383379, 1.3045202, -0.4028270, 0.0350665),
    "hft116d": (1.0, -1.9575375, 1.4780705, -0.6367431, 0.1228389, -0.0066288),
    "hft144d": (1.0, -1.96760033, 1.57983607, -0.81123644, 0.22583558, -0.02773848, 0.00090360),
    "hft169d": (
        1.0, -1.97441842, 1.65409888, -0.95788186, 0.33673420, -0.06364621, 0.00521942,
        -0.00010599,
    ),
    "hft196d": (
        1.0, -1.979280420, 1.710288951, -1.081629853, 0.448734314, -0.112376628,
        0.015122992, -0.000871252, 0.000011896,
    ),
    "hft223d": (
        1.0, -1.98298997309, 1.75556083063, -1.19037717712, 0.56155440797,
        -0.17296769663, 0.03233247087, -0.00324954578, 0.00013801040, -0.0000013275,
    ),
    "hft248d": (
        1.0, -1.985844164102, 1.791176438506, -1.282075284005, 0.667777530266,
        -0.240160796576, 0.056656381764, -0.008134974479, 0.000624544650,
        -0.000019808998, 0.000000132974,
    ),
}
_OTHER_WINDOWS = (
    "Bartlett", "Bartlet", "Cos1", "Cos2", "Cos3", "Cos4", "Hamming", "Hanning",
    "KaiserBessel20", "KaiserBessel25", "KaiserBessel30", "Parzen", "Poisson2",
    "Poisson3", "Poisson4", "Riemann",
)


def window_names() -> list[str]:
    """The /WINF windows, as Igor names them."""
    names = list(_OTHER_WINDOWS)
    names[2:2] = ["Blackman367", "Blackman361", "Blackman492", "Blackman474"]
    return names + [name.upper() for name in _FLAT_TOP]


def window(kind: str, count: int) -> np.ndarray:
    """Igor's window ``kind`` (case ignored) over ``count`` points."""
    key = str(kind).casefold()
    size = float(count)
    n = np.arange(count, dtype=np.float64)
    centred = n - size / 2.0
    if key in ("bartlett", "bartlet"):
        return np.where(n <= size / 2.0, 2.0 * n / size, 2.0 - 2.0 * n / size)
    if key in _BLACKMAN:
        a0, a1, a2, a3 = _BLACKMAN[key]
        z = 2.0 * np.pi * n / size
        return a0 - a1 * np.cos(z) + a2 * np.cos(2.0 * z) - a3 * np.cos(3.0 * z)
    if key in ("cos1", "cos2", "cos3", "cos4"):
        return np.cos(centred * np.pi / size) ** int(key[-1])
    if key == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / size)
    if key == "hanning":
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / size))
    if key in ("kaiserbessel20", "kaiserbessel25", "kaiserbessel30"):
        alpha = int(key[-2:]) / 10.0
        argument = np.sqrt(np.clip(1.0 - (2.0 * centred / size) ** 2, 0.0, None))
        return np.i0(np.pi * alpha * argument) / np.i0(np.pi * alpha)
    if key == "parzen":
        return 1.0 - np.abs(2.0 * centred / size) ** 2
    if key in ("poisson2", "poisson3", "poisson4"):
        return np.exp(-int(key[-1]) * 2.0 * np.abs(centred) / size)
    if key == "riemann":
        z = 2.0 * np.pi * centred / size
        safe = np.where(z == 0.0, 1.0, z)
        return np.where(z == 0.0, 1.0, np.sin(safe) / safe)
    if key in _FLAT_TOP:
        z = 2.0 * np.pi * n / size
        return sum(c * np.cos(k * z) for k, c in enumerate(_FLAT_TOP[key]))
    raise ValueError(f"unknown window {kind!r}")


def fft(values, axes: tuple[int, ...], *, rotate: bool = True) -> tuple[np.ndarray, tuple[int, ...]]:
    """Igor's FFT of ``values`` along ``axes`` (complex128), and the axes
    rotated so that zero frequency is at point N/2: for real values the
    first of ``axes`` keeps its N/2 + 1 non-negative frequencies and the
    others are rotated; for complex values all are (none when ``rotate``
    is False, Igor's /Z)."""
    values = np.asarray(values)
    axes = tuple(axes)
    if np.iscomplexobj(values):
        spectrum = np.conj(np.fft.fftn(np.conj(values.astype(np.complex128)), axes=axes))
        rotated = axes
    else:
        folded, others = axes[0], axes[1:]
        spectrum = np.conj(np.fft.rfftn(values.astype(np.float64), axes=others + (folded,)))
        rotated = others
    if not rotate:
        rotated = ()
    if rotated:
        spectrum = np.fft.fftshift(spectrum, axes=rotated)
    return spectrum, rotated


def ifft(
    spectrum,
    axes: tuple[int, ...],
    *,
    real_result: bool,
    unrotate: tuple[int, ...] = (),
) -> np.ndarray:
    """Igor's IFFT of the complex ``spectrum`` along ``axes``: the axes in
    ``unrotate`` are first rotated back (zero frequency to point 0). A real
    result reads the first of ``axes`` as the non-negative frequencies of
    real values, N/2 + 1 points that give N = 2 × (points − 1)."""
    spectrum = np.asarray(spectrum, dtype=np.complex128)
    axes = tuple(axes)
    if unrotate:
        spectrum = np.fft.ifftshift(spectrum, axes=tuple(unrotate))
    if real_result:
        folded, others = axes[0], axes[1:]
        sizes = [spectrum.shape[axis] for axis in others] + [2 * (spectrum.shape[folded] - 1)]
        return np.fft.irfftn(np.conj(spectrum), s=sizes, axes=others + (folded,))
    count = math.prod(spectrum.shape[axis] for axis in axes)
    return np.fft.fftn(spectrum, axes=axes) / count


# Units Igor's FFT and IFFT turn into their conjugates (Igor 9.05 writes
# 1/m for reciprocal metres); others stay as they are.
_CONJUGATE_UNITS = {"s": "Hz", "Hz": "s", "m": "1/m", "1/m": "m", "m^-1": "m"}


def conjugate_units(units: str) -> str:
    """The units of a transformed dimension: s ↔ Hz and m ↔ 1/m, as in
    Igor; other units are kept."""
    units = str(units or "")
    return _CONJUGATE_UNITS.get(units.strip(), units)


def scaled_power(spectrum: np.ndarray, folded_axis: int | None) -> np.ndarray:
    """|F|² with Igor's factor 2 along the folded (one-sided) axis of a real
    wave's transform, except at zero frequency and the Nyquist frequency,
    which have no twin (FFT /OUT=7; /OUT=6 is its square root; Igor 9.05
    leaves out the Nyquist point too, which its FFT page does not say). No
    factor for complex waves."""
    power = np.abs(spectrum) ** 2
    if folded_axis is None:
        return power
    factor = np.full(spectrum.shape[folded_axis], 2.0)
    factor[0] = factor[-1] = 1.0
    shape = [1] * spectrum.ndim
    shape[folded_axis] = factor.size
    return power * factor.reshape(shape)
