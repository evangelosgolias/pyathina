"""Complex-valued datasets: their parts, their colours, and the guard that
keeps imaginary parts from being dropped without a word.

A dataset is complex when its values are stored as complex numbers (NumPy's
``complex64`` or ``complex128``), as PtyPy reconstructions and HDF5 complex
datasets are. Nothing is guessed from names or values.

As in Igor Pro, the values stay complex and an image window chooses what to
show (``ModifyImage imCmplxMode``): the magnitude (the default), the real or
the imaginary part, the phase, or a colour image with the phase as hue and
the magnitude as brightness (PtyPy's ``complex2rgb``: phase 0 is cyan, ±π
red). Real datasets come from complex ones only when asked for
(:func:`extract_stack`), and two real datasets make a complex one with
:func:`combine_stacks`.

:func:`install_cast_guard` turns NumPy's ComplexWarning ("Casting complex
values to real discards the imaginary part") into an error in athina, so a
tool that is not made for complex values stops instead of quietly using the
real part.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence

import numpy as np
import xarray as xr

from pyathina.models import AXES_3D, AXES_4D, ImageStack

try:  # NumPy 1.25 and later
    from numpy.exceptions import ComplexWarning
except ImportError:  # pragma: no cover - older NumPy
    ComplexWarning = np.ComplexWarning  # type: ignore[attr-defined]


# What an image window can show of complex values (Igor's imCmplxMode, and
# the colour image), in the order of its Show as box. The first is the
# default, as in Igor.
VIEWS = ("magnitude", "real", "imaginary", "phase", "colour")
VIEW_TEXT = {
    "magnitude": "Magnitude",
    "real": "Real",
    "imaginary": "Imaginary",
    "phase": "Phase",
    "colour": "Colour",
}
DEFAULT_VIEW = VIEWS[0]

# What Extract can make of complex values, each a real dataset.
COMPONENTS = ("magnitude", "magnitude_squared", "real", "imaginary", "phase")
COMPONENT_TEXT = {
    "magnitude": "Magnitude |z|",
    "magnitude_squared": "Magnitude squared |z|²",
    "real": "Real part",
    "imaginary": "Imaginary part",
    "phase": "Phase",
}
# Name endings of the datasets Extract makes.
COMPONENT_SUFFIX = {
    "magnitude": "magnitude",
    "magnitude_squared": "magnitude2",
    "real": "real",
    "imaginary": "imag",
    "phase": "phase",
}

# How Combine reads its two datasets.
COMBINE_MODES = ("real_imaginary", "magnitude_phase")
COMBINE_MODE_TEXT = {
    "real_imaginary": "Real + i · imaginary",
    "magnitude_phase": "Magnitude · e^(i · phase)",
}

# Metadata key of a dataset made by Extract or Combine.
COMPLEX_METADATA_KEY = "complex_data"

REAL_ONLY_MESSAGE = (
    "{name} holds complex values. This works on real values only for now. "
    "Make a real dataset first: in its image window, choose Extract to "
    "dataset… in the Show as box (magnitude, phase, real or imaginary "
    "part), then use that dataset."
)


def install_cast_guard() -> None:
    """Make NumPy's ComplexWarning an error from now on.

    NumPy warns, and keeps only the real part, when complex values are cast
    to a real type (``astype(float)``, ``np.asarray(values, float)``,
    ``float(value)``). In athina such a cast is a tool that is not made for
    complex data: it stops with an error message instead.
    """
    warnings.filterwarnings("error", category=ComplexWarning)


def is_complex(values) -> bool:
    """Whether ``values`` (an array, a stack or a number) are complex."""
    if isinstance(values, ImageStack):
        values = values.data
    dtype = getattr(values, "dtype", None)
    if dtype is None:
        return isinstance(values, complex)
    return bool(np.issubdtype(dtype, np.complexfloating))


def complex_dtype(dtype) -> np.dtype:
    """The complex type that holds values of ``dtype`` without losing
    precision: complex64 for float32 and smaller types, complex128 for
    float64 (and complex types as they are)."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return dtype
    return np.result_type(dtype, np.complex64)


def real_dtype(dtype) -> np.dtype:
    """The real type of one part of a complex type: float32 for complex64,
    float64 for complex128 (a real type stays as it is)."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return np.empty(0, dtype=dtype).real.dtype
    return dtype


def phase_range(degrees: bool = False) -> tuple[float, float]:
    """The range of the (wrapped) phase: −π…π, or −180…180 in degrees."""
    return (-180.0, 180.0) if degrees else (-float(np.pi), float(np.pi))


def phase_units(degrees: bool = False) -> str:
    return "°" if degrees else "rad"


def _unwrap(phase: np.ndarray) -> np.ndarray:
    """Unwrap each 2D image of ``phase`` (the last two axes) with
    scikit-image's ``unwrap_phase`` (Herráez et al. 2002). Pixels that are
    not finite take no part and stay NaN."""
    from skimage.restoration import unwrap_phase

    phase = np.asarray(phase, dtype=np.float64)
    if phase.ndim < 2:
        raise ValueError("Phase unwrapping needs images (2D or more).")
    result = np.empty_like(phase)
    images = phase.reshape(-1, *phase.shape[-2:])
    out = result.reshape(-1, *phase.shape[-2:])
    for index, image in enumerate(images):
        finite = np.isfinite(image)
        if finite.all():
            out[index] = unwrap_phase(image)
        elif not finite.any():
            out[index] = np.nan
        else:
            # Masked pixels take no part, but unwrap_phase never returns
            # when one of them holds NaN: they hold 0 instead.
            masked = np.ma.masked_array(np.where(finite, image, 0.0), mask=~finite)
            out[index] = np.ma.filled(unwrap_phase(masked), np.nan)
    return result


def component(
    values,
    name: str,
    *,
    degrees: bool = False,
    unwrap: bool = False,
) -> np.ndarray:
    """One real part of complex ``values``.

    ``name`` is ``"magnitude"`` (|z|), ``"magnitude_squared"``
    (re² + im², Igor's magsqr), ``"real"``, ``"imaginary"`` or ``"phase"``
    (atan2(im, re), in −π…π; ``degrees`` gives −180…180; ``unwrap`` removes
    the 2π jumps within each image). The result has the real type of the
    values' parts: float32 for complex64, float64 for complex128.
    """
    values = np.asarray(values)
    if not is_complex(values):
        raise ValueError("These values are not complex.")
    dtype = real_dtype(values.dtype)
    if name == "magnitude":
        result = np.abs(values)
    elif name == "magnitude_squared":
        result = np.square(values.real) + np.square(values.imag)
    elif name == "real":
        result = values.real.copy()  # not a view into the complex values
    elif name == "imaginary":
        result = values.imag.copy()
    elif name == "phase":
        result = np.angle(values)
        if unwrap:
            result = _unwrap(result)
        if degrees:
            result = np.degrees(result)
    else:
        raise ValueError(
            f"Unknown part {name!r}; expected one of {', '.join(COMPONENTS)}."
        )
    return np.asarray(result, dtype=dtype)


def view_image(values, view: str, *, degrees: bool = False, unwrap: bool = False) -> np.ndarray:
    """The real image an image window shows for ``view``: the colour view
    shows the magnitude as brightness, so its image is the magnitude."""
    if view == "colour":
        return component(values, "magnitude")
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view!r}; expected one of {', '.join(VIEWS)}.")
    return component(values, view, degrees=degrees, unwrap=unwrap)


def hue_rgb(phase: np.ndarray) -> np.ndarray:
    """The fully saturated, full-brightness colour of each phase (radians),
    as PtyPy's ``complex2hsv``: hue = phase / 2π + ½, so phase 0 is cyan
    and ±π red, going red → yellow → green → cyan → blue → magenta as the
    phase grows from −π. Float32 RGB in 0…1 with a last axis of 3; NaN
    phases give black."""
    phase = np.asarray(phase, dtype=np.float64)
    hue = np.mod(0.5 * phase / np.pi + 0.5, 1.0) * 6.0
    sector = np.floor(hue)
    fraction = hue - sector
    sector = np.where(np.isfinite(sector), sector, 0).astype(np.int64) % 6
    rising = fraction
    falling = 1.0 - fraction
    ones = np.ones_like(fraction)
    zeros = np.zeros_like(fraction)
    # (r, g, b) in each sixth of the circle, with s = v = 1.
    red = np.choose(sector, [ones, falling, zeros, zeros, rising, ones])
    green = np.choose(sector, [rising, ones, ones, falling, zeros, zeros])
    blue = np.choose(sector, [zeros, zeros, rising, ones, ones, falling])
    rgb = np.stack([red, green, blue], axis=-1).astype(np.float32)
    rgb[~np.isfinite(phase)] = 0.0
    return rgb


def brightness(magnitude: np.ndarray, low: float, high: float) -> np.ndarray:
    """The brightness (0…1) of each magnitude between the display levels
    ``low`` and ``high``, clipped; NaN stays NaN."""
    magnitude = np.asarray(magnitude, dtype=np.float32)
    low, high = float(low), float(high)
    span = high - low
    if not np.isfinite(span) or span <= 0.0:
        return np.where(np.isfinite(magnitude), np.float32(1.0), np.float32(np.nan))
    return np.clip((magnitude - np.float32(low)) / np.float32(span), 0.0, 1.0)


def colour_rgba(hue: np.ndarray, magnitude: np.ndarray, low: float, high: float) -> np.ndarray:
    """The colour image (uint8 RGBA, rows × columns × 4): ``hue`` (from
    :func:`hue_rgb`) times the brightness of ``magnitude`` between ``low``
    and ``high``. Pixels without a finite magnitude are transparent, as NaN
    pixels of other images."""
    value = brightness(magnitude, low, high)
    finite = np.isfinite(value)
    rgb = np.asarray(hue, dtype=np.float32) * np.where(finite, value, 0.0)[..., None]
    rgba = np.empty((*value.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(finite, 255, 0).astype(np.uint8)
    return rgba


def wheel_rgba(size: int) -> np.ndarray:
    """The colour view's key: a disk of ``size`` pixels, hue by direction
    (anticlockwise from the right, as phase) and brightness growing from
    the dark centre to the rim (magnitude). Uint8 RGBA, transparent outside
    the disk with an anti-aliased rim."""
    size = max(2, int(size))
    y, x = np.mgrid[0:size, 0:size] + 0.5
    dx = x - size / 2.0
    dy = size / 2.0 - y
    radius = np.hypot(dx, dy)
    rgb = hue_rgb(np.arctan2(dy, dx)) * np.clip(radius / (size / 2.0), 0.0, 1.0)[..., None]
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.rint(np.clip(size / 2.0 - radius, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgba


# ------------------------------------------------------------ datasets
def _stack_like(source: ImageStack, values: np.ndarray, *, name: str, attrs: dict) -> ImageStack:
    axes = AXES_4D if values.ndim == 4 else AXES_3D
    coords = {
        axis: source.data_array.coords[axis].copy(deep=True) for axis in axes
    }
    data_array = xr.DataArray(values, dims=axes, coords=coords, attrs=attrs)
    return ImageStack.from_xarray(data_array, name=name, source_path=source.source_path)


def extract_stack(
    stack: ImageStack,
    name: str,
    *,
    degrees: bool = False,
    unwrap: bool = False,
    source_name: str | None = None,
) -> ImageStack:
    """A real dataset of one part of a complex dataset (see :func:`component`),
    with the same axes and metadata. Its values' units: those of the source
    for magnitude, real and imaginary part, squared for the magnitude
    squared, rad or ° for the phase."""
    if not is_complex(stack):
        raise ValueError(f"{stack.name} does not hold complex values.")
    values = component(stack.data, name, degrees=degrees, unwrap=unwrap)
    attrs = dict(stack.data_array.attrs)
    units = str(attrs.get("units", "") or "").strip()
    if name == "phase":
        attrs["units"] = phase_units(degrees)
    elif name == "magnitude_squared" and units:
        attrs["units"] = f"({units})²" if " " in units or "/" in units else f"{units}²"
    record = {"operation": "extract", "part": name}
    if name == "phase":
        record["phase_units"] = phase_units(degrees)
        record["unwrapped"] = bool(unwrap)
    attrs[COMPLEX_METADATA_KEY] = record
    return _stack_like(
        stack,
        values,
        name=extract_name(source_name or stack.name, name, degrees=degrees, unwrap=unwrap),
        attrs=attrs,
    )


def extract_name(source: str, part: str, *, degrees: bool = False, unwrap: bool = False) -> str:
    """The name of a dataset Extract makes: ``obj_phase``, ``obj_phase_deg``,
    ``obj_phase_unwrapped``, ``obj_magnitude``…"""
    suffix = COMPONENT_SUFFIX[part]
    if part == "phase" and unwrap:
        suffix += "_unwrapped"
    if part == "phase" and degrees:
        suffix += "_deg"
    return f"{source}_{suffix}"


_PART_WORDS = (
    "magnitude2", "magnitude", "amplitude", "modulus", "abs", "mag",
    "imaginary", "imag", "im", "real", "re", "phase_unwrapped_deg",
    "phase_unwrapped", "phase_deg", "phase", "angle",
)


def _name_stem(name: str) -> str:
    """``name`` without a trailing part word (``obj_phase`` → ``obj``)."""
    text = str(name).strip()
    for word in _PART_WORDS:
        # The word after a space, _, -, . or an opening bracket.
        match = re.match(rf"^(.*?)[\s_\-.\[(]+{re.escape(word)}[\])]?$", text, re.IGNORECASE)
        if match and match.group(1).strip():
            return match.group(1).strip()
    return text


def combined_name(first: str, second: str) -> str:
    """The name Combine suggests: the names' common stem when they differ
    only in their part (``obj_magnitude``, ``obj_phase`` → ``obj_complex``),
    else the first name with ``_complex``."""
    stem_first, stem_second = _name_stem(first), _name_stem(second)
    stem = stem_first if stem_first == stem_second else str(first).strip()
    return f"{stem}_complex"


def _check_same_axes(first: ImageStack, second: ImageStack) -> None:
    if first.data.shape != second.data.shape:
        raise ValueError(
            f"{first.name} ({' x '.join(map(str, first.data.shape))}) and "
            f"{second.name} ({' x '.join(map(str, second.data.shape))}) "
            "must have the same size."
        )
    for axis in first.axes:
        a = np.asarray(first.data_array.coords[axis].values, dtype=np.float64)
        b = np.asarray(second.data_array.coords[axis].values, dtype=np.float64)
        scale = float(np.nanmax(np.abs(np.concatenate([a, b])))) if a.size else 0.0
        if not np.allclose(a, b, rtol=1e-6, atol=1e-9 * max(scale, 1.0), equal_nan=True):
            raise ValueError(
                f"The {axis} axes of {first.name} and {second.name} differ: "
                "they must hold values of the same pixels."
            )


def combine_values(
    first: np.ndarray,
    second: np.ndarray,
    mode: str,
    *,
    degrees: bool = False,
) -> np.ndarray:
    """Complex values from two real arrays of the same shape.

    ``mode`` ``"real_imaginary"``: first + i · second, each part stored as
    it is. ``"magnitude_phase"``: first · (cos φ + i sin φ) with φ = second
    in radians (or degrees). Complex64 when both are float32 or smaller,
    else complex128.
    """
    first = np.asarray(first)
    second = np.asarray(second)
    for values in (first, second):
        if not np.issubdtype(values.dtype, np.number) or is_complex(values):
            raise ValueError("Combine takes two datasets of real numbers.")
    if first.shape != second.shape:
        raise ValueError("The two datasets must have the same size.")
    dtype = complex_dtype(np.result_type(first.dtype, second.dtype, np.float32))
    result = np.empty(first.shape, dtype=dtype)
    if mode == "real_imaginary":
        result.real = first
        result.imag = second
    elif mode == "magnitude_phase":
        magnitude = np.asarray(first, dtype=np.float64)
        phase = np.asarray(second, dtype=np.float64)
        if degrees:
            phase = np.deg2rad(phase)
        result.real = magnitude * np.cos(phase)
        result.imag = magnitude * np.sin(phase)
    else:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {', '.join(COMBINE_MODES)}."
        )
    return result


def combine_stacks(
    first: ImageStack,
    second: ImageStack,
    mode: str,
    *,
    degrees: bool = False,
    name: str | None = None,
) -> ImageStack:
    """A complex dataset from two real ones with the same axes (see
    :func:`combine_values`); it takes the axes and metadata of ``first``."""
    for stack in (first, second):
        if is_complex(stack):
            raise ValueError(f"{stack.name} already holds complex values.")
    _check_same_axes(first, second)
    values = combine_values(first.data, second.data, mode, degrees=degrees)
    attrs = dict(first.data_array.attrs)
    attrs.pop(COMPLEX_METADATA_KEY, None)
    record = {
        "operation": "combine",
        "mode": mode,
        "first": first.name,
        "second": second.name,
    }
    if mode == "magnitude_phase":
        record["phase_units"] = phase_units(degrees)
    attrs[COMPLEX_METADATA_KEY] = record
    return _stack_like(
        first,
        values,
        name=name or combined_name(first.name, second.name),
        attrs=attrs,
    )


def negative_count(values: np.ndarray) -> int:
    """How many values are below zero (a magnitude should have none)."""
    values = np.asarray(values)
    return int(np.count_nonzero(values < 0)) if values.size else 0


def selected_components(view: str) -> Sequence[str]:
    """The parts Extract suggests for a window's view: the part shown, or
    magnitude and phase for the colour view."""
    if view == "colour":
        return ("magnitude", "phase")
    return (view,) if view in COMPONENTS else ("magnitude",)
