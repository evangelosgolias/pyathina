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
from collections.abc import Mapping, Sequence

import numpy as np
import xarray as xr

from pyathina.formatting import in_units, no_unit
from pyathina.models import AXES_3D, AXES_4D, NO_DIRECTION, ImageStack, same_places, steps_differ

try:  # NumPy 1.25 and later
    from numpy.exceptions import ComplexWarning
except ImportError:  # pragma: no cover - older NumPy
    ComplexWarning = np.ComplexWarning  # type: ignore[attr-defined]


def same_values(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two arrays are equal, NaN where NaN is. Of complex values each
    part for itself: NumPy takes NaN + 5j and NaN + 7j for the same."""
    if np.iscomplexobj(one) or np.iscomplexobj(other):
        return all(
            np.array_equal(part(one), part(other), equal_nan=True) for part in (np.real, np.imag)
        )
    return bool(np.array_equal(one, other, equal_nan=True))


# What an image window can show of complex values (Igor's imCmplxMode, and
# the colour image), in the order of its Show as box. The first is the
# default, as in Igor.
VIEWS = ("magnitude", "real", "imaginary", "phase", "colour")
VIEW_TEXT = {
    "magnitude": "Magnitude",
    "real": "Real",
    "imaginary": "Imaginary",
    "phase": "Phase",
    "colour": "Color",
}
DEFAULT_VIEW = VIEWS[0]

# What a curve window can show of complex values (Igor's cmplxMode 0…4,
# in that order): both parts (the default, as in Igor), one part, the
# magnitude or the phase.
CURVE_VIEWS = ("real_imaginary", "real", "imaginary", "magnitude", "phase")
CURVE_VIEW_TEXT = {
    "real_imaginary": "Real + imaginary",
    "real": "Real",
    "imaginary": "Imaginary",
    "magnitude": "Magnitude",
    "phase": "Phase",
}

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


def real_among_complex(stacks) -> str:
    """What to say when real images were joined with complex ones; "" for
    none. The values are right, but a complex dataset is shown as its
    magnitude at first: there the -3 of an XMCD looks like 3."""
    kinds = {is_complex(stack) for stack in stacks}
    if kinds != {True, False}:
        return ""
    return " Complex now (real images: imaginary part 0). Show as Real for their values."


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


def working_dtype(dtype) -> np.dtype:
    """The type calculations run in: float64, or complex128 for complex
    values, so that their imaginary part is kept."""
    return np.dtype(np.complex128) if np.issubdtype(np.dtype(dtype), np.complexfloating) else np.dtype(np.float64)


def no_value(dtype) -> float | complex:
    """What a pixel without a value holds: NaN, of complex values in both
    parts (NaN alone is NaN + 0i, whose imaginary part is a number)."""
    return complex(np.nan, np.nan) if np.issubdtype(np.dtype(dtype), np.complexfloating) else np.nan


def beside_complex(values):
    """``values`` as they are taken among complex ones: a real NaN has no
    imaginary part either. (NumPy gives it 0, which counted as measured.) A
    plain number stays one: as an array it would make double precision of
    single."""
    if type(values) in (bool, int, float, complex):
        return no_value(np.complex128) if values != values and type(values) is float else values
    values = np.asarray(values)
    if np.iscomplexobj(values) or values.dtype.kind != "f":
        return values
    missing = np.isnan(values)
    return np.where(missing, no_value(np.complex128), values) if missing.any() else values


def phase_range(degrees: bool = False) -> tuple[float, float]:
    """The range of the (wrapped) phase: −π…π, or −180…180 in degrees."""
    return (-180.0, 180.0) if degrees else (-float(np.pi), float(np.pi))


def phase_units(degrees: bool = False) -> str:
    return "°" if degrees else "rad"


def carries_phase(values: np.ndarray) -> np.ndarray:
    """Which complex ``values`` have a phase: the finite ones but 0, whose atan2
    only tells the signs of two zeros (the empty border of a reconstruction)."""
    return np.isfinite(values) & (values != 0)


def phase_weights(values: np.ndarray) -> np.ndarray:
    """How much the phase of each of the complex ``values`` (images, the last
    two axes) tells, nothing (0) where there is none: the root of its
    magnitude, as two are multiplied where two images are compared. None tells
    more than the 20th largest of its image (of fewer, the smallest): one hot
    pixel outweighed all others together."""
    weights = np.sqrt(np.abs(values), out=np.zeros(values.shape, real_dtype(values.dtype)), where=carries_phase(values))
    for image in weights.reshape(-1, *weights.shape[-2:]):  # (a view: new and whole)
        telling = min(20, np.count_nonzero(image))
        if telling:
            np.minimum(image, np.partition(image, -telling, axis=None)[-telling], out=image)
    return weights


def _unwrap(phase: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Unwrap each 2D image of ``phase`` (the last two axes), that of complex
    ``values``, with scikit-image's ``unwrap_phase`` (Herráez et al. 2002).
    Pixels that carry no phase take no part and stay as they are. Areas they
    part (a dead line) are each unwrapped on turns of their own: these are
    brought onto the turns of the nearest pixels across the gap."""
    from scipy import ndimage
    from skimage.restoration import unwrap_phase

    if values.ndim < 2:
        raise ValueError("Phase unwrapping needs images (2D or more).")
    result = np.array(phase, dtype=np.float64, order="C")  # written through reshape
    out = result.reshape(-1, *values.shape[-2:])
    for image, numbers in zip(out, values.reshape(-1, *values.shape[-2:])):
        carried = carries_phase(numbers)
        if carried.all():
            image[:] = unwrap_phase(image)
        elif carried.any():
            # Masked pixels take no part, but unwrap_phase never returns
            # when one of them holds NaN: they hold 0 instead.
            masked = np.ma.masked_array(np.where(carried, image, 0.0), mask=~carried)
            alone = np.ma.getdata(unwrap_phase(masked))
            areas, count = ndimage.label(carried)  # neighbours by a side, as in unwrap_phase
            if count > 1:
                nearest = ndimage.distance_transform_edt(~carried, return_distances=False, return_indices=True)
                across = unwrap_phase(image[tuple(nearest)])
                between = ndimage.median(across - alone, areas, np.arange(1, count + 1))
                turns = np.round(between / (2.0 * np.pi))
                alone = alone + 2.0 * np.pi * np.concatenate(([0.0], turns))[areas]
            image[carried] = alone[carried]
    if values.ndim > 2:
        join_turns(result, values)
    return result


class TurnsBetweenImages:
    """Unwrapping tells the phase of an image but for a whole number of turns.
    This finds the turns to add to each image of 3D or 4D data, so that it is
    nearest to its neighbours: the layer before it, and the same layer of the
    chunk before. Else a phase that goes up smoothly with the energy jumped by
    2π, and a mean over the layers was that of different turns.

    Two images are compared by the median over the pixels that carry a phase
    in both, each counted by its magnitudes: a dark border is noise, and its
    phase chance, however large it is. The nearest ones are joined first (the
    layers of a chunk before the chunks): over a missing image only where no
    others lead round it, as two steps of 100° are one of -160°. The chunks are
    given one at a time (:meth:`add`), so that data read on demand stay out of
    memory."""

    def __init__(self, *, degrees: bool = False) -> None:
        self.turn = 360.0 if degrees else 2.0 * np.pi
        self._pairs: list[tuple] = []  # how far apart, layers or chunks, the two images, turns between them
        self._last: dict[int, tuple] = {}  # of each layer the last image with a phase
        self._chunks = self._layers = 0

    def add(self, phase: np.ndarray, weights: np.ndarray) -> None:
        """The next chunk: its unwrapped images (layers, rows, columns), and
        the :func:`phase_weights` of their pixels."""
        chunk, self._chunks, self._layers = self._chunks, self._chunks + 1, len(phase)
        layer_before = None
        for layer, (image, weight) in enumerate(zip(phase, weights)):
            if not weight.any():
                continue
            here = (chunk, layer)
            for over_chunks, before in enumerate((layer_before, self._last.get(layer))):
                if before is None:
                    continue
                there, other, other_weight = before
                together = weight * other_weight
                both = together > 0
                if both.any():
                    steps = np.asarray(image[both], dtype=np.float64) - other[both]
                    steps = np.round(steps / self.turn).astype(np.int64)
                    lowest = int(steps.min())
                    counts = np.bincount(steps - lowest, together[both])
                    median = lowest + int(np.searchsorted(np.cumsum(counts), 0.5 * counts.sum()))
                    apart = (chunk - there[0]) + (layer - there[1])
                    self._pairs.append((apart, over_chunks, there, here, median))
            layer_before = self._last[layer] = (here, image, weight)

    def turns(self) -> np.ndarray:
        """The turns to add to each image (chunks, layers). The first image of
        those that hang together stays as it is."""
        turns = np.zeros((self._chunks, self._layers), dtype=np.int64)
        group = np.arange(turns.size).reshape(turns.shape)
        for _apart, _over_chunks, one, other, between in sorted(self._pairs):
            if group[one] == group[other]:
                continue
            shift = turns[one] - between - turns[other]
            if group[one] > group[other]:
                one, other, shift = other, one, -shift
            moved = group == group[other]
            turns[moved] += shift
            group[moved] = group[one]
        return turns


def join_turns(phase: np.ndarray, values: np.ndarray, *, degrees: bool = False) -> None:
    """Bring the images of ``phase`` (3D or 4D, changed in place), each
    unwrapped alone from the complex ``values``, onto the turns of their
    neighbours (:class:`TurnsBetweenImages`)."""
    if phase.ndim == 3:
        phase, values = phase[np.newaxis], values[np.newaxis]
    between = TurnsBetweenImages(degrees=degrees)
    for images, numbers in zip(phase, values):
        between.add(images, phase_weights(numbers))
    turns = between.turns()
    for place in zip(*np.nonzero(turns)):
        phase[place][carries_phase(values[place])] += np.float64(between.turn * turns[place])


def phase_of(values) -> np.ndarray:
    """atan2(im, re) in rad. A value that is not finite, as of a division by
    zero, has none: the signs of two infinities gave 45° and the like."""
    return np.where(np.isfinite(values), np.angle(values), np.nan)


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
    the 2π jumps within each image and brings the layers onto the same turns,
    see :func:`join_turns`). The result has the real type of the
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
        result = phase_of(values)
        if unwrap:
            result = _unwrap(result, values)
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
class ShownPart:
    """The real part of complex values a tool works on: the part an image
    window shows (its Show as choice; the Colour view's brightness is the
    magnitude), with the phase in degrees or unwrapped as shown."""

    __slots__ = ("part", "degrees", "unwrap")

    def __init__(self, part: str, *, degrees: bool = False, unwrap: bool = False) -> None:
        if part not in COMPONENTS:
            raise ValueError(f"Unknown part {part!r}")
        self.part = part
        self.degrees = bool(degrees) and part == "phase"
        self.unwrap = bool(unwrap) and part == "phase"

    @classmethod
    def of_view(cls, view: str, *, degrees: bool = False, unwrap: bool = False) -> "ShownPart":
        return cls("magnitude" if view == "colour" else view, degrees=degrees, unwrap=unwrap)

    def __eq__(self, other) -> bool:
        return isinstance(other, ShownPart) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def __repr__(self) -> str:
        return f"ShownPart({self.text()!r})"

    def key(self) -> tuple:
        return (self.part, self.degrees, self.unwrap)

    def angle_period(self) -> float | None:
        """The period of a phase, whose means are circular; None for the other
        parts and an unwrapped phase."""
        if self.part != "phase" or self.unwrap:
            return None
        return 360.0 if self.degrees else 2.0 * np.pi

    def values(self, values) -> np.ndarray:
        """This part of complex ``values`` (see :func:`component`)."""
        return component(values, self.part, degrees=self.degrees, unwrap=self.unwrap)

    def stack(self, stack: ImageStack) -> ImageStack:
        """This part of a complex stack as a real stack with its name, axes
        and metadata, the values' units set as Extract sets them."""
        return part_stack(stack, self.part, degrees=self.degrees, unwrap=self.unwrap)

    def attrs(self, attrs: dict) -> dict:
        """Metadata of the complex values for this part: the units and the
        mark of values that are no directions, as Extract sets them."""
        return part_attrs(attrs, self.part, degrees=self.degrees, unwrap=self.unwrap)

    def suffix(self) -> str:
        """The part in dataset names: ``phase``, ``phase_deg``, ``magnitude``…"""
        return extract_name("", self.part, degrees=self.degrees, unwrap=self.unwrap)[1:]

    def text(self) -> str:
        """The part in words: ``phase (°, unwrapped)``, ``magnitude``…"""
        words = {"magnitude": "magnitude", "magnitude_squared": "magnitude squared",
                 "real": "real part", "imaginary": "imaginary part", "phase": "phase"}
        text = words[self.part]
        if self.part == "phase":
            details = [phase_units(self.degrees)]
            if self.unwrap:
                details.append("unwrapped")
            text += f" ({', '.join(details)})"
        return text

    def record(self) -> dict:
        """The part for a result's metadata."""
        record = {"part": self.part}
        if self.part == "phase":
            record["phase_units"] = phase_units(self.degrees)
            record["unwrapped"] = self.unwrap
        return record


def curve_part(view: str) -> ShownPart:
    """The part of complex values a curve window's ``view``
    (:data:`CURVE_VIEWS`) gives the tools: the real part when both parts
    show, as Igor's cmplxMode 0 draws the real part first."""
    if view not in CURVE_VIEWS:
        raise ValueError(f"Unknown view {view!r}")
    return ShownPart("real" if view == "real_imaginary" else view)


def curve_values(values) -> np.ndarray:
    """A curve's values as float64 to draw or measure: the real part of
    complex values (the first part a curve shows), else the values."""
    values = np.asarray(values)
    if is_complex(values):
        return np.asarray(values.real, dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def part_stack(
    stack: ImageStack,
    part: str,
    *,
    degrees: bool = False,
    unwrap: bool = False,
) -> ImageStack:
    """One part of a complex stack as a real stack that keeps its name,
    axes (also a 4D stack's chunks) and metadata, for a tool that works on
    real values, with the units and the record of :func:`part_attrs`."""
    values = component(stack.data, part, degrees=degrees, unwrap=unwrap)
    attrs = part_attrs(stack.data_array.attrs, part, degrees=degrees, unwrap=unwrap)
    data_array = stack.data_array.copy(deep=False, data=values)
    data_array.attrs = attrs
    result = ImageStack.from_xarray(data_array, name=stack.name, source_path=stack.source_path)
    result.chunk_info = getattr(stack, "chunk_info", None)
    return result


def part_attrs(attrs, part: str, *, degrees: bool = False, unwrap: bool = False) -> dict:
    """A copy of the metadata ``attrs`` of complex values for one part of
    them: the phase in rad or °, the magnitude squared in units². An
    unwrapped phase, and the other parts of values in rad or ° (exp(iφ) with
    the units of φ, the FFT of a phase), get Extract's record: they are
    amounts and no directions, whatever their units say
    (image_operations.angle_period)."""
    from pyathina.image_operations import ANGLE_UNITS, IMAGE_OPERATIONS_METADATA_KEY

    attrs = dict(attrs)
    record = attrs.get(COMPLEX_METADATA_KEY)
    if isinstance(record, Mapping) and record.get("operation") == "extract":
        del attrs[COMPLEX_METADATA_KEY]  # of the part these values were made of
    units = str(attrs.get("units", "") or "").strip()
    if part == "phase":
        attrs["units"] = phase_units(degrees)
        if attrs.get("long_name"):  # (the phase of an amplitude is none)
            attrs["long_name"] = "Phase"
    elif part == "magnitude_squared" and units:
        attrs["units"] = f"({units})²" if " " in units or "/" in units else f"{units}²"
    if unwrap if part == "phase" else units.casefold() in ANGLE_UNITS:
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        # The steps so far made the complex values, not this part of them.
        before = sum(isinstance(step, Mapping) for step in history) if isinstance(history, (list, tuple)) else 0
        attrs[COMPLEX_METADATA_KEY] = {
            **_extract_record(part, degrees=degrees, unwrap=unwrap), "steps_before": before,
        }
    return attrs


def by_parts(function, stack: ImageStack) -> ImageStack:
    """``function`` of a stack (a linear operation written for real values:
    averaging, binning, interpolation, a linear filter, a crop…) applied to
    complex values: to the real and the imaginary part, then put together,
    as f(re + i·im) = f(re) + i·f(im). A real stack goes to ``function`` as
    it is."""
    if not is_complex(stack):
        return function(stack)
    real = function(part_stack(stack, "real"))
    imag = function(part_stack(stack, "imaginary"))
    if real.data.shape != imag.data.shape:
        raise ValueError("The real and imaginary parts came out in different sizes.")
    values = combine_values(real.data, imag.data, "real_imaginary")
    data_array = real.data_array.copy(deep=False, data=values)
    # The units of the complex values (part_stack keeps them for re and im),
    # and their own record, not that of the real part.
    data_array.attrs = dict(real.data_array.attrs)
    data_array.attrs.pop(COMPLEX_METADATA_KEY, None)
    if COMPLEX_METADATA_KEY in stack.data_array.attrs:
        data_array.attrs[COMPLEX_METADATA_KEY] = stack.data_array.attrs[COMPLEX_METADATA_KEY]
    result = ImageStack.from_xarray(data_array, name=real.name, source_path=real.source_path)
    result.chunk_info = getattr(real, "chunk_info", None)
    return result


def _stack_like(source: ImageStack, values: np.ndarray, *, name: str, attrs: dict) -> ImageStack:
    axes = AXES_4D if values.ndim == 4 else AXES_3D
    coords = {
        axis: source.data_array.coords[axis].copy(deep=True) for axis in axes
    }
    data_array = xr.DataArray(values, dims=axes, coords=coords, attrs=attrs)
    return ImageStack.from_xarray(data_array, name=name, source_path=source.source_path)


def _extract_record(part: str, *, degrees: bool, unwrap: bool) -> dict:
    """What the metadata of one part of complex values say of it."""
    record = {"operation": "extract", "part": part}
    if part == "phase":
        record["phase_units"] = phase_units(degrees)
        record["unwrapped"] = bool(unwrap)
    return record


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
    attrs[COMPLEX_METADATA_KEY] = _extract_record(name, degrees=degrees, unwrap=unwrap)
    return _stack_like(
        stack,
        values,
        name=extract_name(source_name or stack.name, name, degrees=degrees, unwrap=unwrap),
        attrs=attrs,
    )


def extracted_part(stack: ImageStack) -> str:
    """The part of complex values Extract made this dataset of, by its record;
    "" for other data."""
    record = stack.data_array.attrs.get(COMPLEX_METADATA_KEY)
    if not isinstance(record, Mapping) or record.get("operation") != "extract":
        return ""
    return str(record.get("part") or "")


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
        units = [stack.axis_units(axis) for stack in (second, first)]
        # (nm beside µm are converted; 0 to 5 px are not 0 to 5 µm.)
        b = b if any(map(no_unit, units)) else in_units(b, *units)
        if b is None:
            raise ValueError(
                f"The {axis} axes of {first.name} ({units[1]}) and {second.name} ({units[0]}) "
                "have units that do not go together."
            )
        if not same_places(a, b):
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
    squared: bool = False,
) -> ImageStack:
    """A complex dataset from two real ones with the same axes (see
    :func:`combine_values`); it takes the axes and metadata of ``first``.
    ``squared``: ``first`` is |z|², its square root the magnitude."""
    for stack in (first, second):
        if is_complex(stack):
            raise ValueError(f"{stack.name} already holds complex values.")
    _check_same_axes(first, second)
    magnitude = first.data
    attrs = dict(first.data_array.attrs)
    attrs.pop(COMPLEX_METADATA_KEY, None)
    if squared:
        with np.errstate(invalid="ignore"):  # a negative one has no value
            magnitude = np.sqrt(np.asarray(magnitude))
        units = str(attrs.get("units", "") or "").strip()
        if units.endswith("²"):  # as Extract wrote them
            units = units[:-1]
            attrs["units"] = units[1:-1] if units.startswith("(") and units.endswith(")") else units
        elif units:
            del attrs["units"]
    values = combine_values(magnitude, second.data, mode, degrees=degrees)
    record = {
        "operation": "combine",
        "mode": mode,
        "first": first.name,
        "second": second.name,
    }
    if mode == "magnitude_phase":
        record["phase_units"] = phase_units(degrees)
        if squared:
            record["magnitude"] = "square root of the first"
    attrs[COMPLEX_METADATA_KEY] = record
    return _stack_like(
        first,
        values,
        name=name or combined_name(first.name, second.name),
        attrs=attrs,
    )


def phase_ramp_fit(
    image: np.ndarray,
    *,
    plane: bool = True,
    weighted: bool = True,
    region: tuple[int, int, int, int] | None = None,
    columns: np.ndarray | None = None,
    rows: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """The phase ramp of a complex image: (a, b, c) with the phase
    ≈ a·column + b·row + c (radians, per pixel). ``columns`` and ``rows``:
    where the pixels lie on an axis with uneven steps, in its mean step
    (:func:`_pixel_places`); None counts them.

    The slopes are the phase of the sum of the products of neighbouring
    pixels, z[q, p+1]·conj(z[q, p]) along a row for a and z[q+1, p]·
    conj(z[q, p]) down a column for b: exact for a linear ramp of less
    than π per pixel and blind to the 2π wraps. With ``weighted`` each
    product counts with its size (|z| of both pixels), else each counts the
    same. The offset c is the phase of the sum of the image without the
    ramp (a mean of directions, weighted alike). Without ``plane`` only c
    is fitted. Only pixels with finite values count, and with ``region``
    (x0, y0, width, height in pixels) only those inside it.
    """
    values = np.asarray(image, dtype=np.complex128)
    if values.ndim != 2:
        raise ValueError("A phase ramp is fitted to one image.")
    valid = np.isfinite(values)
    if region is not None:
        x0, y0, width, height = (int(v) for v in region)
        inside = np.zeros(values.shape, dtype=bool)
        inside[max(0, y0):max(0, y0 + height), max(0, x0):max(0, x0 + width)] = True
        valid &= inside
    if not weighted:
        size = np.abs(values)
        valid &= size > 0
        values = np.where(valid, values / np.where(size > 0, size, 1.0), 0.0)
    values = np.where(valid, values, 0.0)
    if not np.any(valid & (np.abs(values) > 0)):
        raise ValueError("No pixels with a value to fit the phase to.")
    a = b = 0.0
    if plane:
        along = values[:, 1:] * np.conj(values[:, :-1])
        down = values[1:, :] * np.conj(values[:-1, :])
        if not np.any(along) or not np.any(down):
            raise ValueError("Too few neighbouring pixels to fit a phase ramp.")
        a = _slope(along.sum(axis=0), np.abs(along).sum(axis=0), columns)
        b = _slope(down.sum(axis=1), np.abs(down).sum(axis=1), rows)
    flattened = values * np.exp(-1j * _ramp(values.shape, a, b, columns, rows))
    total = flattened.sum()
    if np.abs(total) <= NO_DIRECTION * np.abs(flattened).sum():
        raise ValueError("The phase offset is undefined (the values cancel).")
    c = float(np.angle(total))
    return a, b, c


def _pixel_places(coords) -> np.ndarray | None:
    """Where the pixels of an axis with uneven steps lie, from 0 at the first
    one, counted in the mean step; None for even steps: there it is the
    pixel's number."""
    values = np.asarray(coords, dtype=np.float64)
    if not steps_differ(values):
        return None
    return (values - values[0]) * ((values.size - 1) / (values[-1] - values[0]))


def _slope(products: np.ndarray, sizes: np.ndarray, places: np.ndarray | None) -> float:
    """The slope of a phase ramp along one axis, from the summed products of
    each pixel and the next one (``sizes``: the sum of their magnitudes): the
    phase of their sum where the steps are even; else the slope that turns each
    back by its own step so that they add up to most (the same for even steps),
    below π over the largest step that has products: one outside the fitted
    area tells nothing. Products that cancel have no slope."""
    if places is None:
        products, sizes = products.sum(keepdims=True), sizes.sum(keepdims=True)
    told = np.abs(products) > NO_DIRECTION * sizes
    if not told.any():
        raise ValueError("The phase ramp is undefined: the steps from pixel to pixel cancel.")
    if places is None:
        return float(np.angle(products[0]))
    from scipy.optimize import brentq

    products, steps = products[told], np.diff(places)[told]
    slopes = np.linspace(-np.pi, np.pi, 1441) / np.max(np.abs(steps))
    sums = (products[None, :] * np.exp(-1j * slopes[:, None] * steps[None, :])).sum(axis=1).real
    best = int(np.argmax(sums))
    low, high = slopes[max(best - 1, 0)], slopes[min(best + 1, slopes.size - 1)]

    def rise(slope: float) -> float:
        return float(np.sum(steps * np.imag(products * np.exp(-1j * slope * steps))))

    if rise(low) > 0.0 > rise(high):
        return float(brentq(rise, low, high, xtol=1e-14))
    return float(slopes[best])


def _ramp(shape, a: float, b: float, columns, rows) -> np.ndarray:
    """a·column + b·row for each pixel of an image."""
    columns = np.arange(shape[1]) if columns is None else np.asarray(columns)
    rows = np.arange(shape[0]) if rows is None else np.asarray(rows)
    return a * columns[None, :] + b * rows[:, None]


def remove_phase_ramp(
    image: np.ndarray,
    fit: tuple[float, float, float],
    *,
    columns: np.ndarray | None = None,
    rows: np.ndarray | None = None,
) -> np.ndarray:
    """``image`` times e^(−i(a·column + b·row + c)): its phase without the
    ramp (a, b, c) of :func:`phase_ramp_fit`, with the same ``columns`` and
    ``rows``; magnitudes stay as they are."""
    values = np.asarray(image)
    a, b, c = (float(v) for v in fit)
    factor = np.exp(-1j * (_ramp(values.shape, a, b, columns, rows) + c))
    return (values * factor).astype(values.dtype, copy=False)


def remove_phase_ramp_stack(
    stack: ImageStack,
    *,
    plane: bool = True,
    weighted: bool = True,
    region: tuple[int, int, int, int] | None = None,
    apply_all_layers: bool = True,
    current_index: int = 0,
) -> tuple[ImageStack, list[dict]]:
    """The stack with the phase ramp (or only the offset) of each layer
    removed, each fitted on its own (see :func:`phase_ramp_fit`), and the
    fits: layer, a and b (rad per pixel along x and y) and c (rad). Along an
    axis with uneven steps the ramp goes by its values, and a (b) is per mean
    step."""
    if not is_complex(stack):
        raise ValueError(f"{stack.name} does not hold complex values.")
    data = np.array(stack.data, copy=True)
    layers = range(data.shape[0]) if apply_all_layers else [int(current_index)]
    fits = []
    places = {"columns": _pixel_places(stack.x_coords), "rows": _pixel_places(stack.y_coords)}
    for layer in layers:
        if not 0 <= layer < data.shape[0]:
            raise ValueError(f"Layer {layer} is outside 0..{data.shape[0] - 1}.")
        fit = phase_ramp_fit(data[layer], plane=plane, weighted=weighted, region=region, **places)
        data[layer] = remove_phase_ramp(data[layer], fit, **places)
        fits.append({"layer": int(layer), "a_rad_per_px": fit[0], "b_rad_per_px": fit[1], "offset_rad": fit[2]})
    data_array = stack.data_array.copy(deep=False, data=data)
    data_array.attrs = dict(stack.data_array.attrs)
    result = ImageStack.from_xarray(data_array, name=stack.name, source_path=stack.source_path)
    result.chunk_info = getattr(stack, "chunk_info", None)
    return result, fits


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
