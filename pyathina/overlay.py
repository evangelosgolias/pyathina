"""The numbers of the Overlay window (:mod:`pyathina.overlay_window`): how two
images lie on each other, their difference pixel by pixel, and the shift that
puts the second onto the first. No Qt here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np

from pyathina import complex_data, drift
from pyathina.chunks import ChunkRunCancelled
from pyathina.formatting import in_units, no_unit
from pyathina.image_operations import angle_period
from pyathina.models import ImageStack, even_grid, is_uneven
from pyathina.processing import drift_measured, drift_uncertain

# The colour of an image's pixels is a number from 0 to 254, black to white
# (or blue to red); this one is for pixels without a value, which stay clear.
CLEAR = 255
# Less of the smaller image than this on the other one: nothing to align by.
LEAST_OVERLAP = 0.1


@dataclass(frozen=True)
class Layer:
    """One image as its own window shows it: x rising to the right and y
    downwards, whatever the order it is stored in."""

    values: np.ndarray  # real; an uneven axis on an even grid
    rect: tuple[float, float, float, float]  # left, top, width, height on its axes
    units: tuple[str, str]  # of x and y
    labels: tuple[str, str]
    pixels: tuple[int, int]  # columns and rows of the dataset
    turned: tuple[bool, bool]  # whether x and y are stored from high to low
    period: float | None  # of angles

    def on_pixels(self) -> Layer:
        """The same on an axis that counts its pixels."""
        return Layer(self.values, (-0.5, -0.5, *map(float, self.pixels)), ("", ""), ("x (px)", "y (px)"),
                     self.pixels, self.turned, self.period)

    def on_axes_of(self, first: Layer) -> Layer | None:
        """The same in the units of ``first``; None where it has others."""
        scales = []
        for unit, wanted in zip(self.units, first.units):
            scale = None if no_unit(unit) or no_unit(wanted) else in_units(1.0, unit, wanted)
            if scale is None:
                return None
            scales.append(float(scale))
        (sx, sy), (x, y, width, height) = scales, self.rect
        return Layer(self.values, (x * sx, y * sy, width * sx, height * sy), first.units, first.labels,
                     self.pixels, self.turned, self.period)

    def pixel_size(self) -> tuple[float, float]:
        return self.rect[2] / self.pixels[0], self.rect[3] / self.pixels[1]

    def moved(self, shift_xy) -> Layer:
        """The same moved to the right and down, by pixels of its own."""
        (dx, dy), (px, py), (x, y, width, height) = shift_xy, self.pixel_size(), self.rect
        return Layer(self.values, (x + dx * px, y + dy * py, width, height), self.units, self.labels,
                     self.pixels, self.turned, self.period)


def layer_of(stack: ImageStack, index: int) -> Layer:
    """Layer ``index`` of a stack; of complex values the amplitude."""
    values = np.asarray(stack.data[index])
    if complex_data.is_complex(values):
        values = np.abs(values)
    x, y = stack.x_coords, stack.y_coords
    rows, columns = even_grid(y), even_grid(x)
    if rows.size != y.size or columns.size != x.size:
        values = values[np.ix_(rows, columns)]
    turned = tuple(bool(axis.size > 1 and axis[-1] < axis[0]) for axis in (x, y))
    left, top, width, height = stack.image_rect()
    values = values[:: -1 if turned[1] else 1, :: -1 if turned[0] else 1]
    return Layer(
        values, (min(left, left + width), min(top, top + height), abs(width), abs(height)),
        (stack.axis_units("x"), stack.axis_units("y")), (stack.axis_label("x"), stack.axis_label("y")),
        (x.size, y.size), turned, angle_period(stack),
    )


def laid(first: Layer, second: Layer) -> tuple[Layer, Layer, bool]:
    """The two on one pair of axes, and whether these are their own: with one
    unit, or two of one quantity (µm and nm). Else both by their pixels."""
    fitting = second.on_axes_of(first)
    return (first.on_pixels(), second.on_pixels(), False) if fitting is None else (first, fitting, True)


def common_rect(first: Layer, second: Layer) -> tuple[float, float, float, float] | None:
    """Where both images are; None where they do not overlap."""
    spans = []
    for axis in (0, 1):
        low = max(first.rect[axis], second.rect[axis])
        high = min(one.rect[axis] + one.rect[axis + 2] for one in (first, second))
        if high - low <= 1e-6 * min(first.pixel_size()[axis], second.pixel_size()[axis]):
            return None
        spans.append((low, high - low))
    return spans[0][0], spans[1][0], spans[0][1], spans[1][1]


# ------------------------------------------------------------------ pictures
def shades(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 to 254 for ``low`` to ``high``, :data:`CLEAR` without a value."""
    span = float(high) - float(low)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.asarray(values, dtype=np.float32 if values.dtype != np.float64 else np.float64) - low
        scaled = np.clip(scaled * (254.0 / span if span else 1.0) + 0.5, 0.0, 254.0)
    missing = np.isnan(scaled)
    if missing.any():
        scaled[missing] = CLEAR
    return scaled.astype(np.uint8)


# ---------------------------------------------------------------- difference
def _places(grid: Layer, other: Layer, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the pixels of ``grid`` lie on ``other`` along an axis (0: x), in
    its pixels from the centre of the first; and which lie on it."""
    count, size = grid.values.shape[1 - axis], other.values.shape[1 - axis]
    start, width = grid.rect[axis], grid.rect[axis + 2]
    middles = start + (np.arange(count) + 0.5) * (width / count)
    places = (middles - other.rect[axis]) * (size / other.rect[axis + 2]) - 0.5
    whole = np.round(places)
    places = np.where(np.abs(places - whole) < 1e-6, whole, places)  # rounding of the axes
    inside = (places >= -0.5) & (places <= size - 0.5)
    return np.clip(places, 0.0, size - 1.0), inside


def values_on(grid: Layer, other: Layer) -> np.ndarray:
    """``other`` at the pixels of ``grid``: its own values where pixel lies on
    pixel, else interpolated linearly (angles: the nearest pixel's); NaN off
    the image."""
    (x, on_x), (y, on_y) = _places(grid, other, 0), _places(grid, other, 1)
    result = np.full(grid.values.shape, np.nan, dtype=np.result_type(other.values.dtype, np.float32))
    columns, rows = np.flatnonzero(on_x), np.flatnonzero(on_y)
    if not columns.size or not rows.size:
        return result
    x, y = x[columns], y[rows]
    if other.period is not None:
        x, y = np.floor(x + 0.5), np.floor(y + 0.5)

    def between(values: np.ndarray, places: np.ndarray, axis: int) -> np.ndarray:
        low = np.floor(places).astype(int)
        part = (places - low).astype(result.dtype)
        found = np.take(values, low, axis=axis)
        if not part.any():
            return found
        part = part[:, None] if axis == 0 else part[None, :]
        after = np.take(values, np.minimum(low + 1, values.shape[axis] - 1), axis=axis)
        # (A pixel without a value beside one that is met exactly has no say.)
        return np.where(part > 0, found * (1 - part) + after * part, found)

    with np.errstate(invalid="ignore", over="ignore"):
        found = between(between(np.asarray(other.values), y, 0), x, 1)
    result[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1] = found
    return result


@dataclass(frozen=True)
class Difference:
    """First minus Second on the finer pixels of the two."""

    values: np.ndarray
    rect: tuple[float, float, float, float]
    text: str  # what was subtracted from what
    level: float  # of the strongest colour: 99.5 % of the pixels lie within it


def _is_intensity(values: np.ndarray) -> bool:
    """Whether an image counts light, from 0 up: a mean says how much. An
    XMC(L)D image goes to both sides of 0 and its mean says nothing."""
    return float(np.mean(values > 0)) > 0.98


def difference(first: Layer, second: Layer) -> Difference | None:
    """First minus Second where both have a value; None where nowhere.

    Two images of light are each divided by their mean over that area, so
    that another exposure or flux is no difference. Two others (XMCD images,
    say) are subtracted as they are, angles the short way round, and an image
    of light and another one each less its mean, in standard deviations."""
    if common_rect(first, second) is None:
        return None
    finer = first if np.prod(np.divide(first.rect[2:], first.values.shape[::-1])) <= (
        1 + 1e-9) * np.prod(np.divide(second.rect[2:], second.values.shape[::-1])) else second
    a, b = (one.values if one is finer else values_on(finer, one) for one in (first, second))
    a, b = (np.asarray(one, dtype=np.float64) for one in (a, b))
    known = np.isfinite(a) & np.isfinite(b)
    if not known.any():
        return None
    some_a, some_b = a[known], b[known]
    light = _is_intensity(some_a), _is_intensity(some_b)
    found = np.full(a.shape, np.nan, dtype=np.float32)
    if first.period is not None and first.period == second.period:
        half = first.period / 2
        apart, text = (some_a - some_b + half) % first.period - half, "First − Second, angles the short way round"
    elif first.period is None and second.period is None and all(light):
        apart, text = some_a / some_a.mean() - some_b / some_b.mean(), "First / its mean − Second / its mean"
    elif first.period is None and second.period is None and not any(light):
        apart, text = some_a - some_b, "First − Second, the values as they are"
    else:
        apart = sum(sign * (one - one.mean()) / (one.std() or 1.0) for sign, one in ((1, some_a), (-1, some_b)))
        text = "First − Second, each less its mean, in standard deviations"
    found[known] = apart
    level = float(np.percentile(np.abs(apart[:: max(1, apart.size // 200_000)]), 99.5))
    return Difference(found, finer.rect, text, level if level > 0 else float(np.max(np.abs(apart))) or 1.0)


# ---------------------------------------------------------------- the shift
class NotAligned(ValueError):
    """No shift that can be trusted; the text says why."""


def aligned_shift(
    first: Layer, second: Layer, shift_xy=(0.0, 0.0), *, progress: Callable[[int, int], None] | None = None,
) -> tuple[float, float]:
    """The shift (to the right, down; in pixels of ``second``) that puts the
    second image onto the first, starting from the one it has: measured on
    the edges in both, as ``Drift(w, reference=another image)`` does, so what
    is bright in one may be dark in the other. Raises :class:`NotAligned`."""
    there = second.moved(shift_xy)
    area = common_rect(first, there)
    smaller = min(first.rect[2] * first.rect[3], second.rect[2] * second.rect[3])
    if area is None or area[2] * area[3] < LEAST_OVERLAP * smaller:
        raise NotAligned("The images hardly overlap: move the second one near its place first.")
    finer = [size / own for size, own in zip(there.pixel_size(), first.pixel_size())]
    onto = first
    if max(finer) > 1.5:  # its pixels are smaller: their mean, not one of them
        sigma = [max(0.0, 0.5 * ratio) or 1e-3 for ratio in finer]
        values = np.asarray(first.values, dtype=np.float32)
        known = np.isfinite(values)
        weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), sigma[0], sigmaY=sigma[1])
        blurred = cv2.GaussianBlur(np.where(known, values, 0), (0, 0), sigma[0], sigmaY=sigma[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            blurred = np.where(known, blurred / weight, np.nan)
        onto = replace(first, values=blurred)
    # (Between the pixels also of angles: the nearest one's would be up to half
    # a pixel beside its place, and the shift with it.)
    reference = values_on(there, replace(onto, period=None)).astype(np.float32)
    moving = np.asarray(second.values, dtype=np.float32)
    try:
        found = drift.corrected(
            ImageStack(moving[np.newaxis], name="Second"), reference=ImageStack(reference[np.newaxis], name="First"),
            progress=progress,
        )
    except drift.DriftTooLarge as error:
        raise NotAligned(
            "The shift found is too large to be sure of. Move the second image near its place first."
        ) from error
    except ChunkRunCancelled:
        raise
    except ValueError as error:  # an image of one value, or without any
        raise NotAligned("One of the images shows no structure where they overlap.") from error
    model = found.models[0]
    if not drift_measured(model) or drift_uncertain(model):
        raise NotAligned("No common structure that gives a sure shift was found.")
    # (An uneven axis was drawn with more points than it has pixels.)
    by_y, by_x = (
        float(value) * own / drawn for value, own, drawn in zip(found.shifts[0], second.pixels[::-1], moving.shape)
    )
    return float(shift_xy[0]) + by_x, float(shift_xy[1]) + by_y


def stored_shift(layer: Layer, shift_xy) -> tuple[float, float]:
    """(dy, dx) in the rows and columns of the dataset for a shift to the
    right and down on the screen: an axis stored from high to low runs the
    other way."""
    (dx, dy), (turned_x, turned_y) = shift_xy, layer.turned
    return (-dy if turned_y else dy) + 0.0, (-dx if turned_x else dx) + 0.0


def uneven_for(stack: ImageStack, shift_yx) -> str:
    """The axis ("x" or "y") whose steps are too uneven for a shift by (dy, dx)
    rows and columns to be the one of the window, by one length; "" where none
    is. As far as a tenth of a mean step beside its place, the shift is right."""
    for name, axis, shift in zip("yx", (stack.y_coords, stack.x_coords), shift_yx):
        if not is_uneven(axis):
            continue
        axis = np.asarray(axis, dtype=np.float64)
        step = (axis[-1] - axis[0]) / (axis.size - 1)
        pixels = np.arange(axis.size)
        lands = pixels + shift
        there = (lands >= 0) & (lands <= axis.size - 1)
        moved = np.interp(lands[there], pixels, axis) - axis[there]
        if np.any(np.abs(moved - shift * step) > 0.1 * abs(step)):
            return name
    return ""
