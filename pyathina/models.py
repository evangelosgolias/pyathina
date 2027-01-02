"""Core xarray-backed image-stack data model.

The :class:`ImageStack` class defines athina's canonical ``(z, y, x)``
representation and calibrated coordinate-to-pixel geometry helpers.

A four-dimensional dataset adds an outer chunk axis ``t`` (Igor's fourth
dimension, "chunks"): ``(t, z, y, x)``, one 3D stack per chunk, for example
one energy stack per time step. :meth:`ImageStack.chunk` returns one chunk as
an ordinary 3D stack without copying, so every 3D tool works on it;
:meth:`ImageStack.with_chunk` and :meth:`ImageStack.map_chunks` build the 4D
result. A stack with a single chunk is stored as 3D.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import NamedTuple, Tuple

import numpy as np
import xarray as xr

from pyathina.formatting import no_unit, same_unit


# A position that came from the screen, or from a start plus a width, is off
# by rounding (some 1e-13 pixels). Less than this, in pixels, is no difference.
PIXEL_ROUNDING = 1e-6

# Unit vectors whose mean is shorter than this cancel: they have no direction.
# In single precision 0 and π leave 4e-8, 170° and 350° up to 2e-7.
NO_DIRECTION = 3e-7


def deep_copy(data_array: xr.DataArray, values: np.ndarray | None = None) -> xr.DataArray:
    """A copy (with ``values`` in place of its own) that shares nothing with
    the original. xarray copies the attributes of an axis one level deep only:
    a list in them stayed one with the original's."""
    copied = data_array.copy(deep=True, data=values)
    for name, coordinate in data_array.coords.items():
        copied.coords[name].attrs = deepcopy(dict(coordinate.attrs))
    return copied


def holds_each(values: np.ndarray, dtype) -> bool:
    """Whether ``dtype``, of floating point, holds each of these values."""

    def held(part: np.ndarray) -> bool:
        there = part.astype(dtype)
        if part.dtype.kind not in "iu":
            return np.array_equal(part, there, equal_nan=part.dtype.kind == "f")
        # Turned back into integers: NumPy compares both as floating point,
        # where 2**53 + 1 is 2**53. (The largest can round to one beyond them.)
        beyond = float(np.iinfo(part.dtype).max) + 1.0
        return bool((there < beyond).all()) and np.array_equal(part, there.astype(part.dtype))

    with np.errstate(over="ignore"):
        return all(held(part) for part in values)


def physical_memory() -> int | None:
    """The computer's memory in bytes, or None where it cannot be read."""
    import psutil  # only where it is needed: athina starts sooner

    try:
        return int(psutil.virtual_memory().total)
    except (OSError, RuntimeError):
        return None


def free_memory() -> int | None:
    """The memory in bytes that programs can still have now, or None."""
    import psutil

    try:
        return int(psutil.virtual_memory().available)
    except (OSError, RuntimeError):
        return None


def is_flat(low: float, high: float) -> bool:
    """Whether values from ``low`` to ``high`` are one value up to rounding,
    as of an image divided by itself or a constant one smoothed. There is
    nothing to split: numpy makes no histogram of them ("Too many bins for
    data range")."""
    return not high - low > 1e-12 * max(abs(low), abs(high))


def within(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Which of ``x`` lie from ``low`` to ``high``, the ends with them. An
    energy axis and its regions moved by the same shifts differ in the last
    digit, which must not leave the point at an end out."""
    slack = 1e-9 * abs(high - low)
    return (x >= low - slack) & (x <= high + slack)


def otsu_border(values: np.ndarray) -> float:
    """The border between the two classes Otsu's method splits ``values``
    into (finite ones, not :func:`is_flat`): midway between the largest of
    the darker and the smallest of the brighter class, so that ``>=`` and
    ``>`` give the brighter one, ``<=`` and ``<`` the darker one. The centre
    of the darker class's last bin, as scikit-image returns it, leaves a grey
    level in the upper half of that bin on the wrong side: a third of the
    pixels of an image of few counts. Up to 256 grey levels are split between
    the levels themselves, more of them between the bins of a histogram."""
    values = np.asarray(values, dtype=np.float64).ravel()
    levels = np.unique(values[:: 1 + values.size // 5000])
    if levels.size <= 256:  # in all of them perhaps too, which takes longer to tell
        levels, counts = np.unique(values, return_counts=True)
    starts = levels[1:]  # of the brighter class, for every split
    if levels.size > 256:
        counts, edges = np.histogram(values, bins=256)
        levels, starts = 0.5 * (edges[:-1] + edges[1:]), edges[1:-1]
    darker = np.cumsum(counts, dtype=np.float64)[:-1]
    brighter = values.size - darker
    sums = np.cumsum(counts * levels, dtype=np.float64)
    between = darker * brighter * (sums[:-1] / darker - (sums[-1] - sums[:-1]) / brighter) ** 2
    return _class_border(values, starts[int(np.argmax(between))])


def yen_border(values: np.ndarray) -> float:
    """The border between the two classes of Yen's method (finite values, not
    :func:`is_flat`), as :func:`otsu_border` has it: scikit-image returns the
    centre of the darker class's last bin."""
    from skimage.filters import threshold_yen

    values = np.asarray(values, dtype=np.float64).ravel()
    edges = np.histogram_bin_edges(values, bins=256)
    return _class_border(values, edges[np.searchsorted(edges, threshold_yen(values))])


def triangle_border(values: np.ndarray) -> float:
    """The threshold of the triangle method (finite values, not
    :func:`is_flat`). Where the grey levels are fewer than the 256 bins of its
    histogram, as whole numbers are, each level is one bin: the empty bins
    between them were taken for the foot of the histogram's peak, and the
    threshold lay in the middle of the ground's noise. It lies between two
    levels then, on the peak's side of the foot."""
    from skimage.filters import threshold_triangle

    values = np.asarray(values, dtype=np.float64).ravel()
    levels = np.unique(values)
    step = float(np.diff(levels).min())
    if levels[-1] - levels[0] > 254.5 * step:
        return float(threshold_triangle(values))
    numbers = np.rint((values - levels[0]) / step).astype(np.int64)
    foot, peak = int(threshold_triangle(numbers)), int(np.argmax(np.bincount(numbers)))
    return float(levels[0] + step * (foot + 0.5 * np.sign(peak - foot)))


def without_strays(image: np.ndarray) -> tuple[np.ndarray, int]:
    """``image`` for :func:`otsu_border`, :func:`yen_border` and
    :func:`triangle_border`, and how many stray pixels were cut in it. One hot pixel of 65535 stretched their
    histogram until all the others lay in a few of its bins. The grey levels
    of the image are those that three of 3 × 3 pixels reach, at both ends.
    Strays make the range more than three times as wide, and are the pixels
    further away than it is wide, at most a thousandth of all. The image is
    cut to its own range then. Any other comes back as it is: noise alone
    makes the range twice as wide."""
    from scipy import ndimage as ndi

    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 3:
        return image, 0
    finite = np.isfinite(image)
    if not finite.any():
        return image, 0
    bright, dim = np.where(finite, image, -np.inf), np.where(finite, image, np.inf)
    whole = float(bright.max() - dim.min())
    # Three pixels in a row reach no further, and take a tenth of the time:
    # most images need no more.
    row_high = float(np.minimum(np.minimum(bright[:, :-2], bright[:, 1:-1]), bright[:, 2:]).max())
    row_low = float(np.maximum(np.maximum(dim[:, :-2], dim[:, 1:-1]), dim[:, 2:]).min())
    if whole <= 3.0 * (row_high - row_low):
        return image, 0
    third = {"size": 3, "mode": "constant"}
    high = float(ndi.rank_filter(bright, -3, cval=-np.inf, **third).max())
    low = float(ndi.rank_filter(dim, 2, cval=np.inf, **third).min())
    if not (np.isfinite(low) and np.isfinite(high)) or is_flat(low, high):
        return image, 0
    wide = high - low
    strays = int(np.count_nonzero(finite & ((image < low - wide) | (image > high + wide))))
    if strays > 0.001 * np.count_nonzero(finite) or whole <= 3.0 * wide:
        return image, 0
    return np.where(finite, np.clip(image, low, high), image), strays


def strays_note(strays: int) -> str:
    """What a status line says of them, "" for none."""
    return f"; {strays} stray pixel{'s' if strays != 1 else ''} (hot or dead) left out of the threshold's scale" if strays else ""


def _class_border(values: np.ndarray, start: float) -> float:
    """Midway between the largest value below ``start``, where the brighter
    class begins, and the smallest from there on."""
    above = values >= start
    return float(0.5 * (values[~above].max() + values[above].min()))


# Photon energies closer than this part of them are one to a monochromator:
# 0.07 eV at 700 eV.
SAME_ENERGY = 1e-4
# Fields, temperatures and angles this near each other are one that was read
# back: 50.00 and 50.02 mT.
SAME_SETTING = 1e-3

_EV_PER_UNIT = {"mev": 0.001, "ev": 1.0, "kev": 1000.0}


def ev_in(unit: str) -> float | None:
    """eV in one ``unit`` of energy: 0.001 for meV, 1000 for keV; None for
    what is none. The capitals count only in MeV, which is not meV."""
    unit = str(unit or "").strip()
    if unit.startswith("M") and unit.casefold() == "mev":
        return 1.0e6
    return _EV_PER_UNIT.get(unit.casefold())


def recorded_ev_in(units) -> float | None:
    """eV in one unit of a recorded energy, voltage (of a start voltage: kV,
    mV) or energy per pixel; None for what is none."""
    unit = str(units or "").split("/")[0].strip()
    if unit.endswith("V") and not unit.endswith("eV"):
        unit = f"{unit[:-1]}eV"
    return ev_in(unit)


def unit_scale(units: str, wanted: str) -> float | None:
    """What a number in ``units`` is multiplied by to be in ``wanted``: 1 in
    one unit, 1000 from keV to eV, as :func:`ev_in` has them; None for
    other units."""
    units, wanted = str(units or "").strip(), str(wanted or "").strip()
    if units == wanted or not (no_unit(units) or no_unit(wanted)) and same_unit(units, wanted):
        return 1.0
    given, asked = ev_in(units), ev_in(wanted)
    return None if given is None or asked is None else given / asked


def scanned_oppositely(values, units: str, other_values, other_units: str) -> bool:
    """Whether two z axes are one quantity scanned in opposite directions
    (energies up, then down): one unit (meV, eV, keV are converted), ranges
    that overlap, as many layers, and each running one way (runs_one_way, or
    from setting to setting, _settings: an energy measured twice, or read back
    a meV lower, is no way back; a loop is). Layers that only have numbers do
    not tell: someone who turned such a stack (Flip stack) did so to match the
    other one. Nor does one energy, field or temperature read back again and
    again, whose last digit goes up or down by chance."""
    scale = unit_scale(units, other_units)
    if scale is None or str(units).strip() in ("", "index"):
        return False
    values, other_values = (np.asarray(axis, dtype=np.float64).ravel() for axis in (values, other_values))
    values = values * scale
    if values.size != other_values.size or values.size < 2:
        return False
    if max(values.min(), other_values.min()) > min(values.max(), other_values.max()):
        return False  # a kinetic and a binding energy, say, or two edges
    in_a_row = runs_one_way(values) and runs_one_way(other_values)
    if not in_a_row and not all(
        runs_one_way(axis) or _settings(axis, other_units).size < axis.size for axis in (values, other_values)
    ):
        return False
    is_energy, spreads = ev_in(other_units) is not None, (np.ptp(values), np.ptp(other_values))
    # (Of others five layers in a row do not run one way by chance: those are
    # a scan in small steps. Two groups of them come about by chance.)
    if (is_energy or values.size < 5 or not in_a_row) and any(
        spread <= _read_back(axis, other_units) for spread, axis in zip(spreads, (values, other_values))
    ):
        return False  # (whichever of the two it is: the answer is one for both orders)
    if not is_energy and values.size < 5:
        # No field, read back as 0.003 and -0.002 mT, is not near to itself.
        # The ends of a scan are where those of the same scan the other way
        # are; those of chance are anywhere.
        apart = max(abs(values[0] - other_values[-1]), abs(values[-1] - other_values[0]))
        if apart > min(spreads) / 3.0:
            return False
    return bool((values[-1] - values[0]) * (other_values[-1] - other_values[0]) < 0.0)


def paired_by_values(values, units: str) -> bool:
    """Whether the layers of a z axis are put beside those of another stack by
    their values and not by their numbers: :func:`scanned_oppositely` would
    turn it against the same scan the other way. Not layers that only have
    numbers, nor one energy, field or temperature read back again and again."""
    values = np.asarray(values, dtype=np.float64).ravel()
    return scanned_oppositely(values, units, values[::-1], units)


def layers_turned_round(coords: np.ndarray, units: str) -> slice | np.ndarray:
    """What takes the layers of a scan that runs one way from last to first.
    Those at one energy (_settings) keep their order among themselves: of
    circular plus and minus at each energy, plus stays the first."""
    coords = np.asarray(coords, dtype=np.float64)
    starts = _settings(coords, units)
    if starts.size == coords.size:
        return slice(None, None, -1)
    return np.concatenate(np.split(np.arange(coords.size), starts[1:])[::-1])


def _read_back(coords: np.ndarray, units: str) -> float:
    """How far apart two values of one setting may be read back."""
    return (SAME_SETTING if ev_in(units) is None else SAME_ENERGY) * float(np.max(np.abs(coords)))


def _settings(coords: np.ndarray, units: str) -> np.ndarray:
    """The first layer of each energy (field, temperature ...) of a scan with
    more than one image at some of them, read back a little higher or lower:
    those lie near each other (_read_back), and at least three times as far
    from the next (farther is enough with as many images at each of four or
    more: chance makes no such scan), and the scan goes one way from each to
    the next. Every layer, where that does not show.

    That an energy was measured again shows in a value that is the one before
    or steps back, or in as many images at every energy. Otherwise two values
    close to each other are steps of the scan."""
    coords = np.asarray(coords, dtype=np.float64)
    every = np.arange(coords.size)
    if coords.size < 3 or not np.all(np.isfinite(coords)):
        return every
    forward = np.diff(coords) * (1.0 if coords[-1] >= coords[0] else -1.0)
    steps = np.abs(forward)
    near = max(_read_back(coords, units), _largest_step_back(coords))
    found, crowded = every, None
    for step in np.unique(steps):  # (the largest within one setting)
        between = steps > step
        starts = np.append(0, np.flatnonzero(between) + 1)
        if starts.size < 2 or np.any(forward[between] < 0.0):
            continue
        spread = np.maximum.reduceat(coords, starts) - np.minimum.reduceat(coords, starts)
        away = np.concatenate([[np.inf], forward[between], [np.inf]])
        room = np.minimum(away[:-1], away[1:])
        if np.any(spread >= room):
            continue
        clear, widest = bool(np.all(3.0 * spread <= room)), float(np.max(spread))
        again = bool(np.any(forward[~between] <= 0.0))
        if np.unique(np.diff(np.append(starts, coords.size))).size == 1:
            if widest <= (10.0 * near if again else near):
                if clear:
                    return starts
                if again and starts.size >= 4:
                    crowded = starts
        elif clear and again and widest <= near:
            if step == 0.0:
                return starts  # (the very same values)
            found = starts
    return found if crowded is None else crowded


def fit_unit(values) -> float:
    """The unit to fit ``values`` in: their spread (if they are one value, its
    size; of zeros 1). The solvers stop at, and step by, absolute numbers of
    about 1e-8 and, near a bound, by the distance to it: a spectrum of 1e-10 A
    came back as it was started, and a line of 20 000 counts was not found
    where the same line of height 1 was."""
    low, high = float(np.min(values)), float(np.max(values))
    spread = max(abs(low), abs(high)) if is_flat(low, high) else high - low
    return spread or 1.0


AXES_3D = ("z", "y", "x")
AXES_4D = ("t", "z", "y", "x")

DEFAULT_AXIS_UNITS = {
    "x": "px",
    "y": "px",
    "z": "index",
    "t": "index",
}


def _default_coord(axis: str, size: int) -> np.ndarray:
    return np.arange(int(size), dtype=np.float64)


def _largest_step_back(coords: np.ndarray) -> float:
    """How far an axis that runs one way (runs_one_way) goes back at most:
    how well its energies were read back from the instrument. 0 for others."""
    if not runs_one_way(coords):
        return 0.0
    rising = coords if coords[-1] >= coords[0] else -coords
    return float(np.max(np.maximum.accumulate(rising) - rising))


def _as_the_one_before(coords: np.ndarray) -> np.ndarray:
    """For each pixel of an axis but the first, whether it has the value of
    the one before: the same, or, of energies read back (runs_one_way), one
    no farther off than the largest step back. Read back a few meV apart,
    circular minus had the value of plus nearly everywhere, and the last of
    all had no room."""
    return np.abs(np.diff(coords)) <= _largest_step_back(coords)


def _coord_edges(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1 or vals.size == 0:
        raise ValueError("Coordinate array must be 1D and non-empty")
    if vals.size == 1:
        return np.array([vals[0] - 0.5, vals[0] + 0.5], dtype=np.float64)
    new = np.append(True, ~_as_the_one_before(vals))
    if not new.all():
        # One energy measured twice or more (circular plus and minus, say):
        # those layers share its room, one after the other. Halfway between
        # equal values the first, the last and those in between had none, and
        # were not drawn. Two meet at their value, where line profiles go
        # from the one to the other too; more of them lie round it.
        starts = np.flatnonzero(new)
        edges = _coord_edges(vals[starts])
        shared = [edges[:1]]
        for value, low, high, count in zip(vals[starts], edges[:-1], edges[1:], np.diff(np.append(starts, vals.size))):
            if count > 1:
                reach = min(value - low, high - value, key=abs) * (1.0 - 2.0 / count)
                shared.append(np.linspace(value - reach, value + reach, count - 1))
            shared.append([high])
        return np.concatenate(shared)
    mids = 0.5 * (vals[:-1] + vals[1:])
    first = vals[0] - (mids[0] - vals[0])
    last = vals[-1] + (vals[-1] - mids[-1])
    return np.concatenate([[first], mids, [last]]).astype(np.float64)


def pixel_places(coords: np.ndarray) -> np.ndarray:
    """Where the pixels along an axis are drawn: at their values; of equal
    neighbours, which share their room (_coord_edges), each in the middle of
    its part."""
    coords = np.asarray(coords, dtype=np.float64)
    equal = _as_the_one_before(coords)
    if not (equal.any() and runs_one_way(coords)):
        return coords
    edges = _coord_edges(coords)
    shared = np.append(False, equal) | np.append(equal, False)
    return np.where(shared, 0.5 * (edges[:-1] + edges[1:]), coords)


def place_in_pixels(coords: np.ndarray, value, extrapolate: bool = False):
    """The place ``value`` (or an array of them) of an axis, counted in pixels
    from the first one; beyond the ends that of the last pixel, or with
    ``extrapolate`` as if the steps went on. Pixels lie where they are drawn
    (pixel_places): of two layers at one energy a line on the second read the
    first. An axis of one pixel is as long as it is drawn (_coord_edges): a
    line beside an image of one row was one in that row."""
    coords = pixel_places(coords)
    values = np.asarray(value, dtype=np.float64)
    if coords.size < 2:
        pixels = values - coords[0] if extrapolate and coords.size else np.zeros(values.shape)
        return float(pixels) if values.ndim == 0 else pixels
    falling = bool(coords[0] > coords[-1])
    rising = coords[::-1] if falling else coords
    last = coords.size - 1
    pixels = np.interp(values, rising, np.arange(coords.size, dtype=np.float64))
    if extrapolate:
        for beyond, end, step, place in (
            (values < rising[0], rising[0], rising[1] - rising[0], 0),
            (values > rising[-1], rising[-1], rising[-1] - rising[-2], last),
        ):
            pixels = np.where(beyond, place + (values - end) / step if step > 0.0 else place, pixels)
    if falling:
        pixels = last - pixels
    return float(pixels) if values.ndim == 0 else pixels


def place_of_pixel(coords: np.ndarray, pixel):
    """Where on an axis a place counted in pixels (or an array of them) lies,
    beyond the ends as if the steps went on: place_in_pixels read backwards."""
    coords = pixel_places(coords)
    pixels = np.asarray(pixel, dtype=np.float64)
    last = coords.size - 1
    if last < 1:
        places = np.full(pixels.shape, coords[0])
    else:
        places = np.interp(pixels, np.arange(coords.size, dtype=np.float64), coords)
        places = np.where(pixels < 0, coords[0] + pixels * (coords[1] - coords[0]), places)
        places = np.where(pixels > last, coords[-1] + (pixels - last) * (coords[-1] - coords[-2]), places)
    return float(places) if pixels.ndim == 0 else places


class LineSamples(NamedTuple):
    """A straight line on an image with an uneven axis. Counted in pixels it
    bends where the steps change, so each sample has its own direction: that of
    the line over as many pixels as it is wide. (Of one step alone it is not:
    times read back 5 % uneven blurred a wide line and folded its band.)"""

    x: np.ndarray  # where the samples lie, in pixels
    y: np.ndarray
    across_x: np.ndarray  # one pixel across the line there
    across_y: np.ndarray
    distance: np.ndarray  # from the start along the line, in pixels


def _line_steps(axes, ends) -> float:
    """How many steps a line, ``ends`` its (start, end) along x and along y,
    is sampled in: one for each pixel of its length, or where an axis is
    uneven for each of the finest steps."""
    if any(map(is_uneven, axes)):
        pixels = [
            (end - start) / np.min(steps, initial=np.inf, where=steps > 0.0)
            for steps, (start, end) in zip((np.abs(np.diff(coords)) for coords in axes), ends)
        ]
    else:
        pixels = [
            place_in_pixels(coords, end, extrapolate=True) - place_in_pixels(coords, start, extrapolate=True)
            for coords, (start, end) in zip(axes, ends)
        ]
    return max(np.ceil(float(np.hypot(*pixels)) - PIXEL_ROUNDING), 1.0)


def line_samples(x_coords, y_coords, start_xy, end_xy, width_px: int = 1) -> LineSamples | None:
    """How a line ``width_px`` pixels wide is sampled on an image with an
    uneven axis: evenly spaced in the axes' units, as line_distance_axis has
    them, by the finest step. None on even axes, where samples evenly spaced
    in pixels are that too."""
    axes = pixel_places(x_coords), pixel_places(y_coords)
    if not any(map(is_uneven, axes)):
        return None
    ends = tuple(zip(start_xy, end_xy))
    # A few fast frames in a long scan would ask for millions.
    count = int(min(_line_steps(axes, ends), 4095.0)) + 1

    def pixels_at(parts) -> np.ndarray:
        """The pixels (x, y) at these parts of the line, 0 to 1."""
        return np.array([
            place_in_pixels(coords, start + parts * (end - start), extrapolate=True) for coords, (start, end) in zip(axes, ends)
        ])

    # The distance goes round the bends, which lie between the samples too.
    way = np.linspace(0.0, 1.0, count)
    bends = [(coords - start) / (end - start) for coords, (start, end) in zip(axes, ends) if end != start]
    stops = np.unique(np.concatenate([way, *bends]))
    stops = stops[(stops >= 0.0) & (stops <= 1.0)]
    gone = np.append(0.0, np.cumsum(np.hypot(*np.diff(pixels_at(stops)))))
    distance = np.interp(way, stops, gone)
    whole = gone[-1] or 1.0  # (a line without length)

    def part_at(distances) -> np.ndarray:
        """Where on the line these distances are, also before and after it."""
        past = np.minimum(distances, 0.0) + np.maximum(distances - whole, 0.0)
        return np.interp(distances, gone, stops) + past / whole

    half = 0.5 * max(1, int(width_px))  # (over a width a bend of up to 76° folds no band)
    along = pixels_at(part_at(distance + half)) - pixels_at(part_at(distance - half))
    length = np.hypot(*along)
    length[length == 0.0] = 1.0
    return LineSamples(*pixels_at(way), -along[1] / length, along[0] / length, distance)


def image_reach(coords, beyond: float = 0.0) -> tuple[float, float]:
    """The values of an axis from the centre of its first pixel to that of the
    last, or ``beyond`` pixels farther out on each side (0.5: the edges)."""
    places = pixel_places(coords)
    if places.size < 2:
        return float(places[0] - beyond), float(places[0] + beyond)
    low, high = sorted(place_of_pixel(coords, [-beyond, places.size - 1 + beyond]))
    return float(low), float(high)


def place_on_image(x_coords, y_coords, x: float, y: float, beyond: float = 0.0) -> tuple[float, float]:
    """The point itself, or the nearest one on the image: where an end of a
    line that is dragged out of it stops (``beyond`` as for image_reach)."""
    (left, right), (low, high) = (image_reach(coords, beyond) for coords in (x_coords, y_coords))
    return min(max(float(x), left), right), min(max(float(y), low), high)


def line_in_image(x_coords, y_coords, start_xy, end_xy) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The part of a line that is on the image, for one that was drawn on
    another image, or on this one before a crop: the same ends where both are
    on it, None where no piece of it is. It is cut at samples of the line, so
    that those left are the same points as before."""
    axes, ends = (x_coords, y_coords), tuple(zip(start_xy, end_xy))
    places = [[place_in_pixels(coords, value, extrapolate=True) for value in pair] for coords, pair in zip(axes, ends)]
    reach = 0.5 + PIXEL_ROUNDING  # as the sampling has it (processing.line_profile_from_image)
    off = [max(-min(pair), max(pair) - len(coords) + 1) > reach for coords, pair in zip(axes, places)]
    if not any(off):
        return start_xy, end_xy
    first, last = 0.0, 1.0
    for coords, (start, end), out in zip(axes, ends, off):
        if out:
            if start == end:
                return None
            parts = sorted((edge - start) / (end - start) for edge in image_reach(coords, 0.5))
            first, last = max(first, parts[0]), min(last, parts[1])
    steps = _line_steps([pixel_places(coords) for coords in axes], ends)
    first, last = np.ceil(first * steps - PIXEL_ROUNDING), np.floor(last * steps + PIXEL_ROUNDING)
    if last <= first:
        return None
    (x0, x1), (y0, y1) = ends
    cut = (
        (x0 + part * (x1 - x0), y0 + part * (y1 - y0)) if 0.0 < part < 1.0 else (start_xy, end_xy)[int(part)]
        for part in (first / steps, last / steps)
    )
    return tuple(place_on_image(x_coords, y_coords, *place, 0.5) for place in cut)


def line_band(x_coords, y_coords, start_xy, end_xy, width_px: int) -> list[tuple[float, float]]:
    """The corners of what a line ``width_px`` pixels wide takes of an image,
    in the axes' units: half the width on each side, in pixels, as the line is
    sampled. A line without length: a square."""
    half = 0.5 * max(1, int(width_px))
    first, last = (
        np.array([place_in_pixels(coords, value, extrapolate=True) for coords, value in zip((x_coords, y_coords), point)])
        for point in (start_xy, end_xy)
    )
    delta = last - first
    length = float(np.hypot(*delta))
    samples = line_samples(x_coords, y_coords, start_xy, end_xy, width_px)
    if length <= 1e-12:
        corners = first + half * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    elif samples is None:
        offset = np.array([-delta[1], delta[0]]) / length * half
        corners = np.array([first + offset, last + offset, last - offset, first - offset])
    else:
        middle, offset = np.column_stack(samples[:2]), half * np.column_stack(samples[2:4])
        corners = np.concatenate([middle + offset, (middle - offset)[::-1]])
    corners = np.column_stack([place_of_pixel(x_coords, corners[:, 0]), place_of_pixel(y_coords, corners[:, 1])])
    if length > 1e-12 and samples is not None:
        # Only where the edge turns: thousands of points were drawn.
        steps = np.diff(corners, axis=0, append=corners[:1]) / np.ptp(corners, axis=0).clip(np.finfo(float).tiny)
        before = np.roll(steps, 1, axis=0)
        turns = np.abs(before[:, 0] * steps[:, 1] - before[:, 1] * steps[:, 0])
        kept = turns > 1e-9 * np.hypot(*before.T) * np.hypot(*steps.T)
        kept[[0, len(middle) - 1, len(middle), -1]] = True
        corners = corners[kept]
    return [(float(x), float(y)) for x, y in corners]


def nearest_pixel(coords: np.ndarray, value: float) -> int:
    """The pixel nearest to a place on an axis; of equal neighbours the one
    drawn there. The first of them was read at every place of their room:
    circular plus, where the image showed circular minus."""
    coords = np.asarray(coords, dtype=np.float64)
    away = np.abs(coords - value)
    first = int(np.argmin(np.where(np.isnan(away), np.inf, away)))  # a value that is missing is near nothing
    if np.isfinite(value) and _as_the_one_before(coords).any() and runs_one_way(coords):
        edges = _coord_edges(coords)
        between = edges[1:-1]
        passed = between < value if edges[-1] > edges[0] else between > value
        return int(np.count_nonzero(passed))
    return first


def runs_one_way(coords: np.ndarray) -> bool:
    """Whether an axis only rises or only falls (two layers at one energy
    may follow each other; read back from the instrument they can go back by
    a meV there: up to a tenth of a step counts for nothing). One that turns
    back, as a field run up and down again, can be no axis of an image: its
    rows were drawn between its first and last values, far from their own."""
    values = np.asarray(coords, dtype=np.float64)
    if values.size < 2:
        return True
    if values[-1] < values[0]:
        values = -values
    back = np.max(np.maximum.accumulate(values) - values)
    return bool(back <= 0.1 * (values[-1] - values[0]) / (values.size - 1))


def layers_counted(z_coords: np.ndarray) -> bool:
    """Whether the Slice viewer counts the layers: a z that turns back (a
    field run up and down, energies in no order) or is one value can be no
    axis of an image."""
    return z_coords.size > 1 and not (runs_one_way(z_coords) and z_coords[0] != z_coords[-1])


def layer_places(z_coords: np.ndarray) -> np.ndarray:
    """Where the Slice viewer draws the layers of a stack."""
    return pixel_places(np.arange(z_coords.size) if layers_counted(z_coords) else z_coords)


def falls(coords: np.ndarray) -> bool:
    """Whether an axis is stored from high to low."""
    values = np.asarray(coords, dtype=np.float64)
    return bool(values.size > 1 and values[-1] < values[0] and runs_one_way(values))


def is_uneven(coords: np.ndarray) -> bool:
    """Whether an axis runs one way in uneven steps, as energies with finer
    steps at an edge do: a point lies more than a fiftieth of a step from its
    place on an even axis (single precision alone is not exact)."""
    values = np.asarray(coords, dtype=np.float64)
    if values.size < 3 or not runs_one_way(values):
        return False
    even = np.linspace(values[0], values[-1], values.size)
    return bool(np.max(np.abs(values - even)) > 0.02 * np.mean(np.abs(np.diff(values))))


def steps_differ(coords: np.ndarray) -> bool:
    """Whether an axis runs one way in steps that differ by more than single
    precision, in which many files keep them, rounds. For what is calculated
    along it: the fiftieth of a step that :func:`is_uneven` allows is not to be
    seen, but left a phase ramp of 3° and a second derivative in a straight
    line."""
    values = np.asarray(coords, dtype=np.float64)
    if values.size < 3 or not runs_one_way(values):
        return False
    off = np.max(np.abs(values - np.linspace(values[0], values[-1], values.size)))
    return bool(off > np.finfo(np.float32).eps * np.max(np.abs(values)))


def same_places(own, others) -> bool:
    """Whether two axes have the same values: to a millionth of each value (what
    a text file or single precision keeps of it) or, beside 0, a thousandth of
    the smallest step; but where both run one way never further apart than
    a quarter of the mean step (images taken one after the other at one energy
    have no steps, only what the reading adds).
    (To a part of the values alone, 700.005 eV was 700 eV, five steps of a fine
    scan, and pixels at 1 mm were the same backwards. A quarter of the smallest
    step would be less than what single precision keeps of energies read back,
    some of which are nearly alike.)"""
    own, others = (np.asarray(values, dtype=np.float64) for values in (own, others))
    if own.shape != others.shape:
        return False
    steps = np.abs(np.concatenate([np.diff(own), np.diff(others)]))
    steps = steps[np.isfinite(steps) & (steps > 0.0)]
    largest = float(np.max(np.abs(others[np.isfinite(others)]), initial=0.0))
    near = max(1e-9 * largest, 1e-3 * float(np.min(steps)) if steps.size else 0.0)
    same = np.isclose(own, others, rtol=1e-6, atol=near, equal_nan=True)
    if steps.size and runs_one_way(own) and runs_one_way(others):
        same &= ~(np.abs(own - others) > 0.25 * np.mean(steps))
    return bool(np.all(same))


def even_grid(coords: np.ndarray) -> np.ndarray:
    """The pixel to show at each point of an evenly spaced grid over an axis:
    each pixel as it is, but on an uneven axis the one whose cell (between
    the pixel edges) holds the point. There the grid has four points in the
    narrowest cell, or as many as a screen can show."""
    values = np.asarray(coords, dtype=np.float64)
    if not is_uneven(values):
        return np.arange(values.size)
    edges = _coord_edges(values)
    edges = np.maximum.accumulate(np.abs(edges - edges[0]))
    cells = np.diff(edges)
    most = max(2048, 2 * cells.size)
    count = int(min(np.ceil(4.0 * edges[-1] / np.min(cells[cells > 0.0])), most))
    points = (np.arange(count) + 0.5) * (edges[-1] / count)
    return np.clip(np.searchsorted(edges, points, side="right") - 1, 0, cells.size - 1)


def _rounded_span(edges: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """A span from ``low`` to ``high`` as the pixels between ``edges`` count
    it: an end on a pixel's border is on it up to rounding. x + width came out
    a hair past the border now and then, and took in one more column."""
    rounding = PIXEL_ROUNDING * float(np.min(np.abs(np.diff(edges))))
    return low + rounding, high - rounding


def _shape_text(shape) -> str:
    """'40 x 512 x 512' for a shape."""
    return " x ".join(str(int(size)) for size in shape)


def _share_attrs(data_array: xr.DataArray, attrs: dict) -> None:
    """Make ``data_array.attrs`` the very dictionary ``attrs``.

    A chunk view edits its 4D dataset's metadata in place this way. xarray
    copies a dictionary given to its constructor or ``attrs`` setter, so the
    variable's own slot is set; should that ever stop working, the view gets
    a copy instead.
    """
    try:
        data_array.variable._attrs = attrs
    except AttributeError:
        pass
    if data_array.attrs is not attrs:
        data_array.attrs = attrs


def format_axis_value(value: float, units: str = "") -> str:
    """'1.5 s' for a calibrated axis value; the plain number for indices."""
    text = f"{float(value):.6g}"
    units = str(units or "").strip()
    return text if units in {"", "index"} else f"{text} {units}"


@dataclass(frozen=True)
class ChunkInfo:
    """Where a 3D chunk view sits in its 4D dataset."""

    index: int
    count: int
    value: float
    units: str = ""
    label: str = "t"

    def text(self) -> str:
        """Chunk position for windows and messages, e.g. 'chunk 2/11'."""
        return f"chunk {self.index}/{max(0, self.count - 1)}"

    def value_text(self) -> str:
        """The chunk's t value, e.g. '1.5 s' (empty for a plain index)."""
        units = str(self.units or "").strip()
        if units in {"", "index"} and float(self.value) == float(self.index):
            return ""
        return format_axis_value(self.value, units)


@dataclass
class ImageStack:
    """Container for an image stack backed by an xarray data array.

    Parameters
    ----------
    data
        Numeric array with shape ``(nz, ny, nx)``, or ``(nt, nz, ny, nx)``
        for a 4D dataset (one 3D stack per chunk ``t``).
    name
        User-facing dataset name.
    source_path
        Optional path of the imported source data.
    data_array
        Existing xarray representation. Dimensions are normalized to
        ``("z", "y", "x")`` or ``("t", "z", "y", "x")`` and missing
        coordinates receive safe defaults. A single chunk is stored as 3D.

    Notes
    -----
    ``data`` exposes the underlying NumPy array for processing code. Metadata
    and calibrated coordinates live on :attr:`data_array`. Processing builds
    new arrays rather than changing ``data`` in place: originals, backups and
    chunk views may share it.
    """

    data: np.ndarray
    name: str = "Untitled"
    source_path: str | None = None
    data_array: xr.DataArray | None = None
    # Set on the 3D view of one chunk of a 4D dataset (see chunk()).
    chunk_info: ChunkInfo | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.data_array is None:
            arr = np.asarray(self.data)
            if arr.ndim not in (3, 4):
                raise ValueError(
                    "ImageStack.data must have shape (n_images, ny, nx) "
                    "or (n_chunks, n_images, ny, nx)"
                )
            # (NumPy counts differences of times, "m", as whole numbers.)
            if arr.dtype.kind == "m" or not np.issubdtype(arr.dtype, np.number):
                raise TypeError("ImageStack.data must be numeric")
            self.data_array = self._build_default_data_array(arr)
        else:
            data_array = self.data_array
            if data_array.ndim not in (3, 4):
                raise ValueError(
                    "ImageStack.data_array must have dims ('z', 'y', 'x') "
                    "or ('t', 'z', 'y', 'x')"
                )
            axes = AXES_4D if data_array.ndim == 4 else AXES_3D
            if tuple(data_array.dims) != axes:
                data_array = data_array.transpose(*axes)
            arr = np.asarray(data_array.data)
            if arr.dtype.kind == "m" or not np.issubdtype(arr.dtype, np.number):
                raise TypeError("ImageStack.data_array must be numeric")
            self.data_array = self._ensure_coords_and_attrs(data_array)
        if self.data_array.ndim == 4 and self.data_array.sizes["t"] == 1:
            # A single chunk is an ordinary stack.
            self.data_array = self.data_array.isel(t=0, drop=True)
        self.data = np.asarray(self.data_array.data)

    @classmethod
    def _build_default_data_array(cls, arr: np.ndarray) -> xr.DataArray:
        axes = AXES_4D if arr.ndim == 4 else AXES_3D
        coords = {
            axis: xr.DataArray(
                _default_coord(axis, arr.shape[i]),
                dims=(axis,),
                attrs={"units": DEFAULT_AXIS_UNITS[axis]},
            )
            for i, axis in enumerate(axes)
        }
        return xr.DataArray(arr, dims=axes, coords=coords, attrs={})

    @classmethod
    def _ensure_coords_and_attrs(cls, da: xr.DataArray) -> xr.DataArray:
        da = da.copy(deep=False)
        axes = AXES_4D if da.ndim == 4 else AXES_3D
        coords = {}
        for axis in axes:
            if axis in da.coords and da.coords[axis].size == da.sizes[axis]:
                vals = np.asarray(da.coords[axis].values, dtype=np.float64)
                attrs = dict(da.coords[axis].attrs)
            else:
                vals = _default_coord(axis, da.sizes[axis])
                attrs = {}
            attrs.setdefault("units", DEFAULT_AXIS_UNITS[axis])
            coords[axis] = xr.DataArray(vals, dims=(axis,), attrs=attrs)
        return xr.DataArray(np.asarray(da.data), dims=axes, coords=coords, attrs=dict(da.attrs))

    @classmethod
    def from_xarray(cls, data_array: xr.DataArray, name: str = "Untitled", source_path: str | None = None) -> "ImageStack":
        """Create a stack from an xarray data array."""
        return cls(data=np.asarray(data_array.data), name=name, source_path=source_path, data_array=data_array)

    def copy(self, deep: bool = True) -> "ImageStack":
        """Return a shallow or deep copy of the stack and its metadata."""
        return self._copy_with(deep_copy(self.data_array) if deep else self.data_array.copy(deep=False))

    def _copy_with(self, data_array: xr.DataArray) -> "ImageStack":
        """A copy whose data array is ``data_array``, a copy of this one's: its
        axes and metadata were checked and completed when this stack was made.
        (To build them again took ten times as long as to copy them: the
        window stood for 5 s at each autosave of 2000 datasets.)"""
        result = object.__new__(ImageStack)
        result.name, result.source_path, result.chunk_info = self.name, self.source_path, None
        result.data_array, result.data = data_array, np.asarray(data_array.data)
        return result

    def owned_copy(self, *, values: np.ndarray | None = None) -> "ImageStack":
        """A copy for a new owner (a dataset, backup or saved snapshot).

        Values are copied unless they are read-only, as for a large file
        read on demand: those cannot change, so the copy shares them and
        stays out of memory. Metadata and coordinates are always copied.
        ``values``: a copy of this stack's values made already, to use.
        """
        if values is None:
            values = np.asarray(self.data)
            if values.flags.writeable:
                return self.copy(deep=True)
        return self._copy_with(deep_copy(self.data_array, values))

    def remove_frame(self, index: int) -> "ImageStack | None":
        """Return a copy without one z layer, or ``None`` for one image."""
        if self.n_images <= 1:
            return None
        idx = int(np.clip(index, 0, self.n_images - 1))
        keep = np.arange(self.n_images) != idx
        new_da = self.data_array.isel(z=keep)
        return ImageStack.from_xarray(new_da, name=self.name, source_path=self.source_path)

    def scanned_opposite_to(self, other: "ImageStack") -> bool:
        """Whether the layers of the two were scanned in opposite directions
        (:func:`scanned_oppositely`). Not when one has binding and the other
        kinetic energies: those run against each other in one scan."""
        from pyathina.energy_calibration import unlike_energies

        return scanned_oppositely(
            self.z_coords, self.axis_units("z"), other.z_coords, other.axis_units("z")
        ) and unlike_energies(self.axis_label("z"), other.axis_label("z")) is None

    def layers_along(self, other: "ImageStack") -> np.ndarray:
        """The numbers of this stack's layers in the order in which
        :meth:`along` puts them beside those of ``other``."""
        numbers = np.arange(self.n_images)
        if not self.scanned_opposite_to(other):
            return numbers
        return numbers[layers_turned_round(self.z_coords, self.axis_units("z"))]

    def along(self, other: "ImageStack", *, layers: bool = False) -> "ImageStack":
        """This stack with rows and columns in the order of ``other``'s axes,
        to put their values together point by point: an axis that runs the
        other way (from high to low) is turned round, values and
        coordinates. With ``layers`` the layers too, where the two were
        scanned in opposite directions (:meth:`scanned_opposite_to`); in any
        other case they stay in their order."""
        turned = {}
        if layers and self.scanned_opposite_to(other):
            turned["z"] = layers_turned_round(self.z_coords, self.axis_units("z"))
        for axis in ("y", "x"):
            mine, theirs = (stack.data_array.coords[axis].values for stack in (self, other))
            if min(mine.size, theirs.size) > 1 and (mine[-1] < mine[0]) != (theirs[-1] < theirs[0]):
                turned[axis] = slice(None, None, -1)
        if not turned:
            return self
        return ImageStack.from_xarray(self.data_array.isel(turned), name=self.name, source_path=self.source_path)

    def as_shown(self) -> "ImageStack":
        """This stack with x rising to the right and y downwards, as an
        image window shows it whatever the order it is stored in: for a
        picture, which has no axes to tell the sides apart."""
        turned = {
            axis: slice(None, None, -1)
            for axis, coords in (("y", self.y_coords), ("x", self.x_coords))
            if coords.size > 1 and coords[-1] < coords[0]
        }
        if not turned:
            return self
        return ImageStack.from_xarray(self.data_array.isel(turned), name=self.name, source_path=self.source_path)

    @property
    def axes(self) -> tuple[str, ...]:
        """Dimension names: ``('z', 'y', 'x')`` or ``('t', 'z', 'y', 'x')``."""
        return AXES_4D if self.data.ndim == 4 else AXES_3D

    @property
    def is_4d(self) -> bool:
        return self.data.ndim == 4

    @property
    def is_empty(self) -> bool:
        """No pixels at all: an axis without points, as a wave may have in
        Igor and in the console (``Make/N=(0, 5)``)."""
        return self.data.size == 0

    @property
    def n_chunks(self) -> int:
        """Number of chunks (t values); 1 for a 3D stack."""
        return int(self.data.shape[0]) if self.data.ndim == 4 else 1

    @property
    def n_images(self) -> int:
        """Number of layers (z values) in each chunk."""
        return int(self.data.shape[-3])

    @property
    def shape2d(self) -> Tuple[int, int]:
        return int(self.data.shape[-2]), int(self.data.shape[-1])

    @property
    def x_coords(self) -> np.ndarray:
        return np.asarray(self.data_array.coords["x"].values, dtype=np.float64)

    @property
    def y_coords(self) -> np.ndarray:
        return np.asarray(self.data_array.coords["y"].values, dtype=np.float64)

    @property
    def z_coords(self) -> np.ndarray:
        return np.asarray(self.data_array.coords["z"].values, dtype=np.float64)

    @property
    def t_coords(self) -> np.ndarray:
        """Chunk axis values; ``[0.0]`` for a 3D stack."""
        if not self.is_4d:
            return np.zeros(1, dtype=np.float64)
        return np.asarray(self.data_array.coords["t"].values, dtype=np.float64)

    def t_value(self, index: int) -> float:
        return float(self.t_coords[int(index)])

    # ---------------------------------------------------------- chunks (4D)
    def _chunk_position(self, index: int) -> int:
        count = self.n_chunks
        position = int(index)
        if position < 0:
            position += count
        if not 0 <= position < count:
            raise IndexError(
                f"Chunk {int(index)} is outside 0..{count - 1} of {self.name}."
            )
        return position

    def chunk(self, index: int) -> "ImageStack":
        """One chunk of a 4D dataset as a 3D stack, without copying.

        The view's values are a view of the 4D array, and its ``attrs`` are
        the 4D dataset's own dictionary, so metadata written to the view is
        the dataset's. A changed chunk goes back through :meth:`with_chunk`.
        A 3D stack is its own only chunk.
        """
        position = self._chunk_position(index)
        if not self.is_4d:
            return self
        da = self.data_array
        view_da = xr.DataArray(
            np.asarray(da.data)[position],
            dims=AXES_3D,
            coords={axis: da.coords[axis] for axis in AXES_3D},
            name=da.name,
        )
        view = ImageStack.from_xarray(
            view_da, name=self.name, source_path=self.source_path
        )
        _share_attrs(view.data_array, da.attrs)
        coord = da.coords["t"]
        view.chunk_info = ChunkInfo(
            index=position,
            count=self.n_chunks,
            value=float(coord.values[position]),
            units=str(coord.attrs.get("units", "")),
            label=str(coord.attrs.get("long_name", "t")),
        )
        return view

    def _from_chunk_values(
        self, values: np.ndarray, template: "ImageStack"
    ) -> "ImageStack":
        """A 4D stack: this stack's t axis, the template's other axes and
        metadata, and ``values`` (t, z, y, x)."""
        t_coord = self.data_array.coords["t"]
        coords = {
            "t": xr.DataArray(
                np.asarray(t_coord.values, dtype=np.float64).copy(),
                dims=("t",),
                attrs=dict(t_coord.attrs),
            )
        }
        for axis in AXES_3D:
            coord = template.data_array.coords[axis]
            coords[axis] = xr.DataArray(
                np.asarray(coord.values, dtype=np.float64).copy(),
                dims=(axis,),
                attrs=dict(coord.attrs),
            )
        data_array = xr.DataArray(
            values,
            dims=AXES_4D,
            coords=coords,
            attrs=dict(template.data_array.attrs),
            name=self.data_array.name,
        )
        return ImageStack.from_xarray(
            data_array, name=self.name, source_path=self.source_path
        )

    def with_chunk(self, index: int, stack: "ImageStack") -> "ImageStack":
        """A new 4D dataset with chunk ``index`` replaced by a 3D ``stack``.

        The other chunks are copied (this stack stays unchanged, as undo,
        backups and originals expect). The replacement must have the chunk's
        size; its z, y and x coordinates and its metadata become the
        dataset's, since all chunks share them. The number type widens when
        needed (integer data that a tool turned into floats).
        """
        if not self.is_4d:
            raise ValueError(f"{self.name} has no chunks.")
        if stack.is_4d:
            raise ValueError("A chunk must be a 3D stack.")
        position = self._chunk_position(index)
        current = np.asarray(self.data)
        values = np.asarray(stack.data)
        if values.shape != current.shape[1:]:
            raise ValueError(
                f"Chunk {position} of {self.name} holds "
                f"{_shape_text(current.shape[1:])} images, the new data "
                f"{_shape_text(values.shape)}. An operation that changes "
                "the image size must be applied to all chunks."
            )
        dtype = np.result_type(current.dtype, values.dtype)
        result = np.array(current, dtype=dtype, copy=True)
        result[position] = values
        return self._from_chunk_values(result, stack)

    def map_chunks(
        self,
        function: Callable[["ImageStack"], "ImageStack"],
        *,
        primary: int = 0,
        progress: Callable[[int, int], None] | None = None,
    ) -> "ImageStack":
        """Apply a 3D operation to every chunk and assemble the 4D result.

        ``function`` takes and returns a 3D stack. All results must have one
        size. Coordinates and metadata come from the result for chunk
        ``primary`` (the displayed chunk), which runs first; all chunks
        share them. ``progress(done, total)`` follows each chunk and may
        raise to cancel. A 3D stack is passed to ``function`` as it is.
        """
        if not self.is_4d:
            return function(self)
        count = self.n_chunks
        first_index = self._chunk_position(primary)
        order = [first_index] + [i for i in range(count) if i != first_index]
        output: np.ndarray | None = None
        template: ImageStack | None = None
        for done, position in enumerate(order, start=1):
            result = function(self.chunk(position))
            if result.is_4d:
                raise ValueError("A chunk operation must return a 3D stack.")
            values = np.asarray(result.data)
            if output is None:
                template = result
                if values.size > self.data[0].size:
                    # The operation itself has seen that one chunk fits.
                    size, memory = float(count) * values.nbytes, physical_memory()
                    if memory is not None and size > memory / 2:
                        raise ValueError(
                            f"The result for all {count} chunks would take {size / 2**30:.3g} GB; this computer "
                            f"has {memory / 2**30:.3g} GB. Work on one chunk at a time, or bin the images first."
                        )
                output = np.empty((count, *values.shape), dtype=values.dtype)
            elif values.shape != output.shape[1:]:
                raise ValueError(
                    f"Chunk {position} gave {_shape_text(values.shape)} "
                    f"images and chunk {first_index} "
                    f"{_shape_text(output.shape[1:])}: all chunks must keep "
                    "one size."
                )
            elif values.dtype != output.dtype:
                dtype = np.result_type(output.dtype, values.dtype)
                if dtype != output.dtype:
                    output = output.astype(dtype)
            output[position] = values
            if progress is not None:
                progress(done, count)
        assert output is not None and template is not None
        return self._from_chunk_values(output, template)

    @classmethod
    def from_chunks(
        cls,
        stacks: Sequence["ImageStack"],
        *,
        name: str | None = None,
        t_values: Sequence[float] | None = None,
        t_units: str = "index",
        t_label: str = "t",
        attrs: dict | None = None,
    ) -> "ImageStack":
        """Join 3D stacks of one size into a 4D dataset, one chunk each.

        The first stack gives the z, y and x coordinates (and, unless
        ``attrs`` is given, the metadata). One stack gives a 3D copy.
        """
        stacks = list(stacks)
        if not stacks:
            raise ValueError("Give at least one stack.")
        first = stacks[0]
        for stack in stacks:
            if stack.is_4d:
                raise ValueError(f"{stack.name} is already 4D.")
            if stack.data.shape != first.data.shape:
                raise ValueError(
                    f"{stack.name} holds {_shape_text(stack.data.shape)} "
                    f"images and {first.name} {_shape_text(first.data.shape)}: "
                    "chunks must have one size."
                )
        values = np.stack([np.asarray(stack.along(first, layers=True).data) for stack in stacks])
        count = len(stacks)
        if t_values is None:
            t_array = np.arange(count, dtype=np.float64)
        else:
            t_array = np.asarray(list(t_values), dtype=np.float64)
            if t_array.shape != (count,):
                raise ValueError(f"Give {count} t values, one per chunk.")
        coords = {
            "t": xr.DataArray(
                t_array,
                dims=("t",),
                attrs={"units": str(t_units), "long_name": str(t_label)},
            )
        }
        for axis in AXES_3D:
            coord = first.data_array.coords[axis]
            coords[axis] = xr.DataArray(
                np.asarray(coord.values, dtype=np.float64).copy(),
                dims=(axis,),
                attrs=dict(coord.attrs),
            )
        data_array = xr.DataArray(
            values,
            dims=AXES_4D,
            coords=coords,
            attrs=deepcopy(dict(first.data_array.attrs if attrs is None else attrs)),
        )
        return cls.from_xarray(
            data_array, name=name or first.name, source_path=first.source_path
        )

    def axis_units(self, axis: str) -> str:
        """Return the unit string attached to an axis coordinate."""
        if axis not in self.data_array.coords:
            return ""
        return str(self.data_array.coords[axis].attrs.get("units", ""))

    def axis_label(self, axis: str) -> str:
        """Return a display label containing the axis name and units."""
        coord = self.data_array.coords.get(axis)
        base = axis
        if coord is not None:
            base = str(coord.attrs.get("long_name", axis))
        unit = self.axis_units(axis)
        return f"{base} ({unit})" if unit else base

    def distance_units(self, start_xy=None, end_xy=None) -> str:
        """The unit of distances on the images: that of x and y, or none when
        they differ (a plane profile's µm and eV). Along a line from
        ``start_xy`` to ``end_xy`` on such axes: that of the axis a level or
        upright line runs along, px for a slanted one (line_in_pixels)."""
        x_unit, y_unit = self.axis_units("x"), self.axis_units("y")
        if same_unit(x_unit, y_unit):
            return y_unit if no_unit(x_unit) else x_unit
        if start_xy is None or end_xy is None:
            return ""
        if self.line_in_pixels(start_xy, end_xy):
            return "px"
        (x0, y0), (x1, y1) = start_xy, end_xy
        if y0 == y1 and x0 != x1:
            return x_unit
        return y_unit if x0 == x1 and y0 != y1 else ""

    def distance_label(self, start_xy=None, end_xy=None) -> str:
        unit = self.distance_units(start_xy, end_xy)
        return f"distance ({unit})" if unit else "distance"

    def line_in_pixels(self, start_xy, end_xy) -> bool:
        """Whether the length of a line is counted in pixels: a slanted line
        across axes of different units (a band map's deg and eV), where
        hypot(Δdeg, ΔeV) would change with the unit of either axis. The
        Slice viewer counts these in pixels too."""
        (x0, y0), (x1, y1) = start_xy, end_xy
        return not same_unit(self.axis_units("x"), self.axis_units("y")) and x0 != x1 and y0 != y1

    def axis_edges(self, axis: str) -> np.ndarray:
        """Return pixel-edge coordinates inferred from coordinate centers."""
        return _coord_edges(getattr(self, f"{axis}_coords"))

    def image_rect(self) -> tuple[float, float, float, float]:
        x_edges = self.axis_edges("x")
        y_edges = self.axis_edges("y")
        return float(x_edges[0]), float(y_edges[0]), float(x_edges[-1] - x_edges[0]), float(y_edges[-1] - y_edges[0])

    def coord_to_pixel_float(self, axis: str, value: float) -> float:
        """Convert a physical coordinate to a fractional pixel index."""
        return place_in_pixels(getattr(self, f"{axis}_coords"), value)

    def coord_to_pixel_float_extrapolated(self, axis: str, value: float) -> float:
        """Convert a coordinate to a pixel index, allowing extrapolation."""
        return place_in_pixels(getattr(self, f"{axis}_coords"), value, extrapolate=True)

    def coord_to_nearest_index(self, axis: str, value: float) -> int:
        """Return the nearest valid integer index for a coordinate value."""
        return nearest_pixel(getattr(self, f"{axis}_coords"), value)

    def coord_bounds_to_index_range(self, axis: str, start: float, stop: float, allow_empty: bool = False) -> tuple[int, int]:
        edges = np.asarray(self.axis_edges(axis), dtype=np.float64)
        low, high = (float(start), float(stop)) if start <= stop else (float(stop), float(start))
        n = getattr(self, f"{axis}_coords").size

        descending = bool(edges[0] > edges[-1])
        if descending:
            edges = edges[::-1]
        low, high = _rounded_span(edges, low, high)

        data_low = float(edges[0])
        data_high = float(edges[-1])
        no_overlap = bool(high <= data_low or low >= data_high)
        if allow_empty and no_overlap:
            if descending:
                return (n, n) if high <= data_low else (0, 0)
            return (0, 0) if high <= data_low else (n, n)

        i0 = int(np.clip(np.searchsorted(edges, low, side="right") - 1, 0, n - 1))
        i1 = int(np.clip(np.searchsorted(edges, high, side="left"), 0, n))
        if i1 <= i0:
            center = self.coord_to_nearest_index(axis, 0.5 * (low + high))
            i0 = center
            i1 = min(center + 1, n)
        elif descending:
            i0, i1 = n - i1, n - i0
        return i0, i1

    def physical_roi_to_pixel(self, roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        """Convert a physical ``(x, y, width, height)`` ROI to pixel bounds."""
        x, y, w, h = (float(v) for v in roi)
        x0, x1 = self.coord_bounds_to_index_range("x", x, x + w, allow_empty=True)
        y0, y1 = self.coord_bounds_to_index_range("y", y, y + h, allow_empty=True)
        return int(x0), int(y0), int(max(0, x1 - x0)), int(max(0, y1 - y0))

    def physical_line_to_pixel(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        x0, y0 = start_xy
        x1, y1 = end_xy
        return (
            (self.coord_to_pixel_float_extrapolated("x", x0), self.coord_to_pixel_float_extrapolated("y", y0)),
            (self.coord_to_pixel_float_extrapolated("x", x1), self.coord_to_pixel_float_extrapolated("y", y1)),
        )

    def line_samples_px(
        self, start_xy: tuple[float, float], end_xy: tuple[float, float], width_px: int = 1
    ) -> LineSamples | None:
        """How a line is sampled (line_samples): None on even axes."""
        return line_samples(self.x_coords, self.y_coords, start_xy, end_xy, width_px)

    def line_on_pixels(self, start_xy: tuple[float, float], end_xy: tuple[float, float], width_px: int) -> dict:
        """A line as processing.line_profile_from_image takes it: its ends and
        samples in pixels, its width, and which axes fall."""
        start_px, end_px = self.physical_line_to_pixel(start_xy, end_xy)
        return {
            "start_xy": start_px,
            "end_xy": end_px,
            "width_px": int(width_px),
            "samples": self.line_samples_px(start_xy, end_xy, width_px),
            "falling": (falls(self.x_coords), falls(self.y_coords)),
        }

    def line_distance_axis(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        n_samples: int,
        distance_px=None,
    ) -> np.ndarray:
        """The distances of the samples of a line from its start, in the
        axes' units; in pixels (``distance_px``, as the sampling gave them)
        where line_in_pixels."""
        if self.line_in_pixels(start_xy, end_xy):
            if distance_px is None:
                (px0, py0), (px1, py1) = self.physical_line_to_pixel(start_xy, end_xy)
                distance_px = np.linspace(0.0, np.hypot(px1 - px0, py1 - py0), int(n_samples))
            return np.asarray(distance_px, dtype=np.float64)
        x0, y0 = start_xy
        x1, y1 = end_xy
        length = float(np.hypot(x1 - x0, y1 - y0))
        return np.linspace(0.0, length, int(n_samples), dtype=np.float64)

    def z_value(self, index: int) -> float:
        return float(self.z_coords[int(index)])

    def pixel_to_coord_float(self, axis: str, pixel: float) -> float:
        return place_of_pixel(getattr(self, f"{axis}_coords"), pixel)

    def pixel_roi_to_physical(self, roi: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        x0, y0, w, h = (int(v) for v in roi)
        x_edges = np.asarray(self.axis_edges("x"), dtype=np.float64)
        y_edges = np.asarray(self.axis_edges("y"), dtype=np.float64)
        nx = self.x_coords.size
        ny = self.y_coords.size
        x0 = int(np.clip(x0, 0, nx))
        y0 = int(np.clip(y0, 0, ny))
        x1 = int(np.clip(x0 + max(0, w), 0, nx))
        y1 = int(np.clip(y0 + max(0, h), 0, ny))
        x_start = float(x_edges[x0])
        x_stop = float(x_edges[x1])
        y_start = float(y_edges[y0])
        y_stop = float(y_edges[y1])
        return x_start, y_start, x_stop - x_start, y_stop - y_start

    def with_linear_axis_ranges(
        self,
        x_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        z_range: tuple[float, float] | None = None,
        axis_labels: dict[str, str] | None = None,
        axis_units: dict[str, str] | None = None,
        t_range: tuple[float, float] | None = None,
    ) -> "ImageStack":
        """Return a copy of the stack with linearly redefined axis coordinates.

        The image data are unchanged. Only the coordinate arrays attached to the
        xarray DataArray are rebuilt. Each provided range is interpreted as
        (start, stop) spanning the full axis length. Axes left as None keep
        their current coordinates.
        """

        da = self.data_array
        assert da is not None

        requested = {"x": x_range, "y": y_range, "z": z_range, "t": t_range}
        coords = {}
        for axis in self.axes:
            coord = da.coords[axis]
            attrs = dict(coord.attrs)
            if axis_labels is not None and axis in axis_labels:
                label = str(axis_labels[axis]).strip()
                if label:
                    attrs["long_name"] = label
                else:
                    attrs.pop("long_name", None)
            if axis_units is not None and axis in axis_units:
                attrs["units"] = str(axis_units[axis]).strip()
            requested_range = requested[axis]
            if requested_range is None:
                values = np.asarray(coord.values, dtype=np.float64)
            else:
                start, stop = (float(v) for v in requested_range)
                size = int(da.sizes[axis])
                if size <= 1:
                    values = np.array([start], dtype=np.float64)
                else:
                    values = np.linspace(start, stop, size, dtype=np.float64)
            coords[axis] = xr.DataArray(values, dims=(axis,), attrs=attrs)

        new_da = xr.DataArray(
            np.asarray(da.data),
            dims=da.dims,
            coords=coords,
            attrs=dict(da.attrs),
            name=da.name,
        )
        return ImageStack.from_xarray(new_da, name=self.name, source_path=self.source_path)

    def with_shifted_axis(self, axis: str, shift: float) -> "ImageStack":
        """A copy of the stack with ``shift`` added to the coordinates of
        ``axis`` (an energy calibration, say); the values, the other axes
        and the metadata stay."""
        da = self.data_array
        assert da is not None
        if axis not in da.dims:
            raise ValueError(f"The stack has no {axis} axis.")
        coords = {
            name: xr.DataArray(
                np.asarray(da.coords[name].values, dtype=np.float64)
                + (float(shift) if name == axis else 0.0),
                dims=(name,),
                attrs=dict(da.coords[name].attrs),
            )
            for name in da.dims
        }
        new_da = xr.DataArray(
            np.asarray(da.data),
            dims=da.dims,
            coords=coords,
            attrs=dict(da.attrs),
            name=da.name,
        )
        return ImageStack.from_xarray(new_da, name=self.name, source_path=self.source_path)

    # Debug-only sample data generator kept as commented reference.
    # Uncomment/adapt if you want a synthetic stack while debugging.
    #
    # @classmethod
    # def dummy(cls, n: int = 20, ny: int = 512, nx: int = 512) -> "ImageStack":
    #     rng = np.random.default_rng(42)
    #     x = np.linspace(-1, 1, nx)
    #     y = np.linspace(-1, 1, ny)
    #     xx, yy = np.meshgrid(x, y)
    #
    #     stack = []
    #     for i in range(n):
    #         shift_x = 0.15 * np.sin(i / 4)
    #         shift_y = 0.10 * np.cos(i / 5)
    #         img = np.exp(-(((xx - shift_x) * 2.5) ** 2 + ((yy - shift_y) * 2.5) ** 2))
    #         img += 0.25 * np.exp(-(((xx + 0.35) * 7) ** 2 + ((yy - 0.2) * 7) ** 2))
    #         img += 0.03 * rng.standard_normal((ny, nx))
    #         stack.append(img.astype(np.float32))
    #
    #     return cls(np.stack(stack, axis=0), name="Dummy stack")
