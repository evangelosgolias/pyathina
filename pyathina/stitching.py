"""The numbers of the Stitch Images window (:mod:`pyathina.stitch_images_window`):
where images of neighbouring regions lie on one large map, how bright each of
them is, and the map. No Qt here.

A place is that of the middle of an image's first pixel, (x, y) in pixels to
the right and down. All pieces have pixels of one size.

How the places are found (:func:`place_all`), much as Preibisch, Saalfeld and
Tomancak did (Bioinformatics 25, 1463, 2009): every two pieces are compared at
every shift, on reduced images; a shift counts only when it is far better than
chance and than the best wrong place, and is then measured on the full images;
all places together follow by least squares, without the pairs that contradict
the others. What stands still in every image (uneven light, the camera's
pixels, dirt) fits best where two pieces lie on each other: a smooth background
is taken from each image first, and shifts close to none are not looked at.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import ceil, floor, hypot

import cv2
import numpy as np
import xarray as xr
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import maximum_filter

from pyathina import drift
from pyathina.formatting import no_unit, same_unit
from pyathina.image_operations import _IMAGE_SPACE_METADATA_KEYS, PER_LAYER_METADATA_KEYS, subset_layer_metadata
from pyathina.models import NO_DIRECTION, ImageStack, even_grid
from pyathina.overlay import Layer, layer_of
from pyathina.processing import apply_shift
from pyathina.shift_measurement import dark_surroundings, in_pixels
from pyathina.stxm import layers_apart

Place = tuple[float, float]
Progress = Callable[[int, int], None]

SOFT, SHARP, MEAN = BLENDS = ("soft", "sharp", "mean")
FACTOR, LINEAR, OFFSET, MEASURED = ("factor", "linear", "offset", "measured")
LIGHT, SIGNED, ANGLES = ("light", "signed", "angles")
# What can be done with the brightness of each kind of values; the first one
# is what the window begins with. A factor from values around zero is nonsense.
WAYS = {LIGHT: (FACTOR, LINEAR, MEASURED), SIGNED: (MEASURED, OFFSET), ANGLES: (MEASURED,)}

# The search is made on images of at most this many pixels a side.
SEARCHED = 512
# From a fine to a coarse structure (smoothing, background; reduced pixels).
_SIZES = ((1.0, 4.0), (2.0, 12.0))
# How far above chance (standard deviations) a match is, and how much better
# than the best wrong place. Images of other regions reach about 5.
SURE, NEAR, BETTER = 8.0, 5.0, 1.75
PERHAPS = 1.2  # so much better than the best wrong place: counts only when other pairs confirm it
# The least correlation of two images of one place without most of their noise.
ALIKE = 0.35
# The part of a side by which two pieces lie apart at least in the search.
APART = 0.08
# Pixels: so far apart the ends of two images with pixels of one size may be.
_LIKE_PIXELS = 0.25
# Of the pixels of the smaller piece.
LEAST_OVERLAP = 0.04
_WORKERS = min(4, os.cpu_count() or 1)
MOST_PIXELS = 2 ** 29  # of a map


class NotStitched(ValueError):
    """What cannot be done with these pieces; the text says why."""


# ------------------------------------------------------------------ the pieces
@dataclass(frozen=True)
class Pieces:
    """Images that fit on one map, as their own windows show them."""

    layers: tuple[Layer, ...]  # on axes of one unit
    places: tuple[Place, ...]  # to begin with; the first one at (0, 0)
    by_axes: bool  # whether these places are those of the axes

    @property
    def images(self) -> list[np.ndarray]:
        return [layer.values for layer in self.layers]

    @property
    def period(self) -> float | None:
        return self.layers[0].period

    @property
    def pixel(self) -> tuple[float, float]:
        return self.layers[0].pixel_size()

    def first_pixel(self, index: int) -> Place:
        """Where the axes of a piece have the middle of its first pixel."""
        (left, top, *_size), (across, down) = self.layers[index].rect, self.pixel
        return left + across / 2, top + down / 2


def pieces_of(stacks: Sequence[ImageStack], layers: Sequence[int], names: Sequence[str]) -> Pieces:
    """The pieces of one map: a layer of each stack. Raises
    :class:`NotStitched` when they do not fit together. They lie by their axes
    when these say different places in one unit, else beside each other."""
    if len(stacks) < 2:
        raise NotStitched("Select two or more images, or a stack whose layers are the pieces.")
    found: list[Layer] = []
    for stack, index, name in zip(stacks, layers, names):
        for axis in (stack.x_coords, stack.y_coords):
            if even_grid(axis).size != axis.size:
                raise NotStitched(f"{name} has pixels of different sizes along an axis.")
        layer = layer_of(stack, index)
        first = found[0] if found else layer
        if not all(no_unit(a) == no_unit(b) for a, b in zip(layer.units, first.units)):
            without = name if no_unit(layer.units[0]) or no_unit(layer.units[1]) else names[0]
            raise NotStitched(f"The axes of {without} have no unit, those of other pieces have one: give all the same.")
        if not all(map(no_unit, layer.units)) and found:
            same = layer.on_axes_of(first)
            if same is None:
                raise NotStitched(
                    f"The axes of {name} ({layer.units[0]}) and of {names[0]} ({first.units[0]}) are not of one kind."
                )
            layer = same
        found.append(layer)
    first = found[0]
    if len({one.period for one in found}) > 1:
        raise NotStitched("Some pieces are maps of angles and others are not.")
    units = [str(stack.data_array.attrs.get("units", "") or "") for stack in stacks]
    for unit, name in zip(units, names):
        if not same_unit(unit, units[0]):
            raise NotStitched(
                f"The values of {name} are in {unit or 'no unit'}, those of {names[0]} in {units[0] or 'no unit'}."
            )
    sizes = first.pixel_size()
    for layer, name in zip(found, names):
        for size, wanted, pixels in zip(layer.pixel_size(), sizes, layer.pixels):
            if abs(size / wanted - 1) * pixels > _LIKE_PIXELS:
                if all(map(no_unit, first.units)):
                    found = [one.on_pixels() for one in found]
                    break
                raise NotStitched(
                    f"The pixels of {name} and of {names[0]} have different sizes ({size:.5g} and {wanted:.5g} "
                    f"{first.units[0]}). Resample one of them first."
                )
    first = found[0]
    if not all(map(no_unit, first.units)):
        places = [
            tuple((a - b) / size for a, b, size in zip(one.rect, first.rect, first.pixel_size())) for one in found
        ]
        if any(max(map(abs, place)) > 0.5 for place in places):
            return Pieces(tuple(found), tuple(_free_of_rounding(place) for place in places), True)
    return Pieces(tuple(found), tuple(side_by_side([one.values.shape for one in found])), False)


def same_pixels(pieces: Pieces, others: Pieces) -> bool:
    """Whether two sets have pixels of one size, as far as their units tell."""
    layer, other = pieces.layers[0].on_axes_of(others.layers[0]), others.layers[0]
    return layer is None or all(
        abs(size / wanted - 1) * pixels <= _LIKE_PIXELS
        for size, wanted, pixels in zip(layer.pixel_size(), other.pixel_size(), other.pixels)
    )


def _free_of_rounding(place: Place) -> Place:
    return round(place[0], 3) + 0.0, round(place[1], 3) + 0.0


def side_by_side(shapes: Sequence[tuple[int, int]]) -> list[Place]:
    """Places in rows from the left to the right, with a gap between them."""
    columns = ceil(len(shapes) ** 0.5)
    height, width = (ceil(1.04 * max(shape[axis] for shape in shapes)) for axis in (0, 1))
    return [(float(index % columns * width), float(index // columns * height)) for index in range(len(shapes))]


def field_of_view(images: Sequence[np.ndarray]) -> np.ndarray | None:
    """The pixels inside a round field of view, True, when all images have
    the same dark surroundings; None else. (Dark ground around a bright
    sample moves from piece to piece, the rim of a field of view does not.)"""
    if len(images) < 2 or len({image.shape for image in images}) > 1:
        return None
    masks = []
    for image in images:
        found = dark_surroundings(np.asarray(image, dtype=np.float32))
        if found is None:
            return None
        rows, columns = image.shape
        masks.append(in_pixels(found, slice(0, rows), slice(0, columns)))
    common, anywhere = np.logical_and.reduce(masks), np.logical_or.reduce(masks)
    # The mean of two pieces' own share, so that one image cannot decide.
    if common.sum() < 0.8 * anywhere.sum():
        return None
    return ~cv2.dilate(anywhere.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def kind_of(images: Sequence[np.ndarray], period: float | None) -> str:
    """Whether the values are light (from 0 up), go to both sides of zero, or
    are angles."""
    if period is not None:
        return ANGLES
    some = [image[:: max(1, image.shape[0] // 200), :: max(1, image.shape[1] // 200)] for image in images]
    values = np.concatenate([one[np.isfinite(one)] for one in some])
    return LIGHT if values.size and float(np.mean(values >= 0)) > 0.98 and values.max() > 0 else SIGNED


def comparable(image: np.ndarray, period: float | None) -> np.ndarray:
    """What of a piece is compared with the others: of angles the cosine,
    which knows no jump at the end of a period."""
    return image if period is None else np.cos(np.asarray(image, dtype=np.float32) * np.float32(2 * np.pi / period))


def reduced(values: np.ndarray, step: int) -> np.ndarray:
    """The mean of each ``step`` x ``step`` pixels, of those with a value; NaN
    where most have none. What is left over at the ends is left out."""
    values = np.asarray(values)
    if step == 1:
        return values.astype(np.float32, copy=False)
    rows, columns = (size // step for size in values.shape)
    values = values[: rows * step, : columns * step].astype(np.float32)
    known = np.isfinite(values)
    size = columns, rows
    if known.all():
        return cv2.resize(values, size, interpolation=cv2.INTER_AREA)
    share = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    values[~known] = 0
    mean = cv2.resize(values, size, interpolation=cv2.INTER_AREA)
    return np.where(share >= 0.5, mean / np.maximum(share, 0.5), np.nan).astype(np.float32)


def step_for(shapes: Iterable[tuple[int, int]], most: int) -> int:
    """How many pixels become one so that no side is longer than ``most``."""
    return max(1, ceil(max(max(shape) for shape in shapes) / most))


def _smooth(values: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian mean of the pixels with a value."""
    share = cv2.GaussianBlur(known.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    mean = cv2.GaussianBlur(np.where(known, values, 0).astype(np.float32), (0, 0), sigma,
                            borderType=cv2.BORDER_CONSTANT)
    return mean / np.maximum(share, 1e-3)


def _flattened(values: np.ndarray, light: bool) -> np.ndarray:
    """An image without the uneven light that falls on it, a polynomial of
    second order: divided by it, or for values around zero less it."""
    known = np.isfinite(values)
    rows, columns = values.shape
    y, x = np.linspace(-1, 1, rows, dtype=np.float32)[:, None], np.linspace(-1, 1, columns, dtype=np.float32)[None, :]
    terms = [np.broadcast_to(one, values.shape) for one in (np.float32(1), x, y, x * x, x * y, y * y)]
    some = slice(None, None, max(1, rows // 128)), slice(None, None, max(1, columns // 128))
    there = known[some]
    if there.sum() < 6:
        return np.full(values.shape, np.nan, dtype=np.float32)
    middle = float(np.median(values[some][there]))
    factors = np.linalg.lstsq(
        np.stack([term[some][there] for term in terms], axis=1).astype(np.float64),
        values[some][there].astype(np.float64) - middle, rcond=None,
    )[0]
    background = middle + sum(np.float32(factor) * term for factor, term in zip(factors, terms))
    if not light:
        return (values - background).astype(np.float32)
    return (values / np.maximum(background, 0.05 * abs(middle) + 1e-30)).astype(np.float32) - 1


def _structure(values: np.ndarray, known: np.ndarray, fine: float, wide: float) -> np.ndarray:
    """What an image shows between two sizes; 0 without a value. A few strong
    pixels (dirt, flakes) do not count for more than the rest."""
    found = _smooth(values, known, fine) - _smooth(values, known, wide)
    found[~known] = 0
    some = found[:: max(1, found.shape[0] // 256), :: max(1, found.shape[1] // 256)]
    some = some[some != 0]
    if not some.size:
        return found
    spread = 1.4826 * float(np.median(np.abs(some))) or float(some.std())
    return np.clip(found, -3 * spread, 3 * spread)


def _between(values: np.ndarray, x: float, y: float) -> np.ndarray:
    """A smooth image at places (x, y), less than a pixel, beside its own."""
    def weights(at: float) -> np.ndarray:  # a polynomial through five pixels
        nodes = np.arange(-2.0, 3.0)
        return np.array([np.prod([(at - other) / (one - other) for other in nodes if other != one]) for one in nodes])

    return cv2.sepFilter2D(values, cv2.CV_32F, weights(x), weights(y), borderType=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------- two pieces
@dataclass(frozen=True)
class Match:
    """How two pieces lie to each other."""

    first: int
    second: int
    shift: Place  # from the place of the first to that of the second
    error: float  # one standard deviation, in pixels
    score: float  # standard deviations above chance
    sure: bool = True  # by itself, without other pairs that say the same


@dataclass
class _Spectra:
    """What of one reduced image serves its comparison with every other."""

    values: np.ndarray
    square: np.ndarray
    power: np.ndarray


class Searched:
    """A piece made ready for the search."""

    def __init__(self, values: np.ndarray, light: bool, step: int) -> None:
        self.full, self.light, self.step = values, light, step
        self.values = _flattened(reduced(values, step), light)
        self.known = np.isfinite(self.values)
        self._spectra: dict[tuple, list[_Spectra]] = {}
        self._masks: dict[tuple, np.ndarray] = {}
        self._levels: dict[int, np.ndarray] = {step: self.values}

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    def spectra(self, shape: tuple[int, int]) -> tuple[np.ndarray, list[_Spectra]]:
        """The transform of the pixels with a value, and those of the image at
        each size of structure."""
        if shape not in self._spectra:
            self._masks[shape] = rfft2(self.known.astype(np.float64), shape)
            self._spectra[shape] = []
            for fine, wide in _SIZES:
                one = _structure(self.values, self.known, fine, wide).astype(np.float64)
                one[self.known] -= one[self.known].mean() if self.known.any() else 0.0
                values = rfft2(one, shape)
                self._spectra[shape].append(_Spectra(values, rfft2(one * one, shape), np.abs(values) ** 2))
        return self._masks[shape], self._spectra[shape]

    def level(self, step: int) -> np.ndarray:
        """The image without uneven light, ``step`` pixels as one."""
        if step not in self._levels:
            self._levels[step] = _flattened(reduced(self.full, step), self.light)
        return self._levels[step]

    def forget(self) -> None:
        """The large ones of what was kept."""
        self._levels = {self.step: self.values}
        self._spectra.clear()
        self._masks.clear()


@dataclass(frozen=True)
class _Peak:
    shift: Place  # reduced pixels
    score: float
    match: float  # the correlation there
    sure: bool = True


def _surfaces(first: Searched, second: Searched):
    """The correlation of two pieces at every shift of the second, how far it
    is above chance, and the width of what they show, for each size of
    structure; with the shifts of rows and columns."""
    shape = tuple(next_fast_len(a + b, real=True) for a, b in zip(first.shape, second.shape))
    (mask_a, all_a), (mask_b, all_b) = first.spectra(shape), second.spectra(shape)

    def together(a, b):
        return irfft2(a * np.conj(b), shape, workers=_WORKERS)

    count = np.rint(together(mask_a, mask_b))
    enough = count >= max(LEAST_OVERLAP * min(first.known.sum(), second.known.sum()), 50)
    safe = np.maximum(count, 1)
    lags = [
        np.where(np.arange(size) < here, np.arange(size), np.arange(size) - size)
        for size, here in zip(shape, first.shape)
    ]
    pixels = shape[0] * shape[1]
    for a, b in zip(all_a, all_b):
        sum_a, sum_b = together(a.values, mask_b), together(mask_a, b.values)
        spread_a = together(a.square, mask_b) - sum_a ** 2 / safe
        spread_b = together(mask_a, b.square) - sum_b ** 2 / safe
        # (Where one of them shows nearly nothing there is nothing to compare.)
        least = [
            0.05 * float(one.square[0, 0].real) / max(int(known.sum()), 1)
            for one, known in ((a, first.known), (b, second.known))
        ]
        usable = enough & (spread_a > least[0] * count) & (spread_b > least[1] * count)
        match = np.zeros(shape, dtype=np.float64)
        covariance = together(a.values, b.values) - sum_a * sum_b / safe
        match[usable] = covariance[usable] / np.sqrt(spread_a[usable] * spread_b[usable])
        np.clip(match, -0.999999, 0.999999, out=match)
        # Pixels that say the same thing count as one (Bartlett).
        weight = np.full(a.power.shape[1], 2.0)
        weight[0] = 1.0
        both, one, other = (float((weight * term).sum()) for term in (a.power * b.power, a.power, b.power))
        area = max(1.0, pixels * both / (one * other)) if one > 0 and other > 0 else np.inf
        yield match, np.arctanh(match) * np.sqrt(np.maximum(count / area - 3.0, 0.0)), area, lags


def _search(first: Searched, second: Searched, near: tuple[Place, float] | None = None) -> _Peak | None:
    """The shift (reduced pixels) at which two pieces show the same thing;
    None when nothing is far better than chance, or several places are nearly
    as good. ``near``: only within so many pixels of this shift; of several
    good places the nearest one."""
    found: list[_Peak] = []
    for match, score, area, (rows, columns) in _surfaces(first, second):
        across, down = columns[None, :], rows[:, None]
        if near is None:
            small = [min(a, b) for a, b in zip(first.shape, second.shape)]
            score[(np.abs(across) < APART * small[1]) & (np.abs(down) < APART * small[0])] = 0
        else:
            (x, y), radius = near
            score[np.hypot(across - x, down - y) > radius] = 0
        best = np.unravel_index(int(np.argmax(score)), score.shape)
        top, height = float(score[best]), float(match[best])
        if top < (SURE if near is None else NEAR):
            continue
        peak = _Peak((float(columns[best[1]]), float(rows[best[0]])), top, height)
        apart = 2 * np.sqrt(area) + 2
        if near is None:
            score[np.hypot(across - peak.shift[0], down - peak.shift[1]) < apart] = 0
            # As far above chance, or as alike although fewer pixels say so.
            if score.max() > top / PERHAPS or np.any((score > SURE) & (match > 0.8 * height)):
                continue
            peak = replace(peak, sure=bool(score.max() <= top / BETTER))
        else:
            tops = (score == maximum_filter(score, 2 * int(apart) + 1)) & (score > NEAR) & (match > 0.8 * height)
            places = [
                _Peak((float(columns[c]), float(rows[r])), float(score[r, c]), float(match[r, c]))
                for r, c in np.argwhere(tops)
            ]
            peak = min(places or [peak], key=lambda one: hypot(one.shift[0] - x, one.shift[1] - y))
        found.append(peak)
    found = [one for one in found if one.sure] or found
    if not found:
        return None
    best = max(found, key=lambda one: one.score)
    if any(hypot(one.shift[0] - best.shift[0], one.shift[1] - best.shift[1]) > 8 for one in found):
        return None  # the coarse and the fine structure say different things
    return best


def _overlap(first: tuple[int, int], second: tuple[int, int], x: int, y: int):
    """The rows and columns of two images on each other, the second one moved
    by (x, y) whole pixels; None without any."""
    top, left = max(0, y), max(0, x)
    bottom, right = min(first[0], second[0] + y), min(first[1], second[1] + x)
    if bottom <= top or right <= left:
        return None
    return (slice(top, bottom), slice(left, right)), (slice(top - y, bottom - y), slice(left - x, right - x))


def _blocks(rows: int, columns: int, side: float) -> list[tuple[slice, slice]]:
    """An overlap in at least eight blocks along its longer side."""
    least = 8 if rows >= columns else 1, 8 if columns > rows else 1
    counts = [int(np.clip(size / side, low, 16)) for size, low in zip((rows, columns), least)]
    edges = [np.linspace(0, size, count + 1).astype(int) for size, count in zip((rows, columns), counts)]
    return [(slice(*edges[0][i:i + 2]), slice(*edges[1][j:j + 2])) for i in range(counts[0]) for j in range(counts[1])]


def _products(terms: np.ndarray) -> np.ndarray:
    """The sum over all pixels of the product of every two of some images."""
    flat = terms.reshape(len(terms), -1)
    # (By parts: 32-bit sums of a million pixels lose digits.)
    parts = [flat[:, start:start + 16384] for start in range(0, flat.shape[1], 16384)]
    return np.sum([part @ part.T for part in parts], axis=0, dtype=np.float64)


def _in_few_places(sums: np.ndarray, blocks: list[tuple[slice, slice]]) -> bool:
    """Whether two images match in one or two small places only: a flake fits
    on every other, and two often on two others. ``sums``: of the products of
    both in each block."""
    def alike(some: np.ndarray) -> float:
        total = some.sum(axis=0)
        pixels = max(total[1, 1], 1.0)
        one, other = (total[k, k] - total[k, 1] ** 2 / pixels for k in (0, 4))
        return (total[0, 4] - total[0, 1] * total[4, 1] / pixels) / np.sqrt(one * other) if min(one, other) > 0 else 0.0

    middles = np.array([[(part.start + part.stop) / 2 for part in block] for block in blocks])
    sides = np.array([max(part.stop - part.start for part in line) for line in zip(*blocks)])
    left = np.ones(len(blocks), dtype=bool)
    for _place in range(2):
        strongest = middles[int(np.argmax(np.where(left, sums[:, 0, 4], -np.inf)))]
        left &= np.any(np.abs(middles - strongest) >= 1.5 * sides, axis=1)
        if not left.any() or alike(sums[left]) < ALIKE:
            return True
    return False


def _measured(
    first: Searched, second: Searched, shift: Place, step: int, sizes, reach: float, *, anywhere: bool,
) -> Match | None:
    """The shift near ``shift`` to a small part of a pixel, by least squares
    of the two images' structures where they overlap, with its uncertainty
    from how well small blocks agree; on images with ``step`` pixels as one
    and smoothed by ``sizes`` one after the other. None when they do not match
    within ``reach``; when the shift could have been ``anywhere`` also when they
    do so in one or two small places only. (Match.first and second are 0 and 1.)"""
    images = first.level(step), second.level(step)
    best: Match | None = None
    start = shift[0] / step, shift[1] / step
    for sigma in sizes:
        found, whole, (x, y) = None, None, start
        for _round in range(12):
            if whole is None or max(abs(x - whole[0]), abs(y - whole[1])) > 0.8:
                whole = round(x), round(y)
                lying = _overlap(images[0].shape, images[1].shape, *whole)
                if lying is None or min(part.stop - part.start for part in lying[0]) < 8:
                    break
                known = np.isfinite(images[0][lying[0]]) & np.isfinite(images[1][lying[1]])
                # The same pixels of both: what taking the rest of the light away and the
                # smoothing do to the sample, at the edges too, is the same.
                a, b = (np.where(known, one[part], np.nan) for one, part in zip(images, lying))
                a, b = (_structure(_flattened(one, False), known, sigma, 6 * sigma) for one in (a, b))
                weight = known.astype(np.float32)
                weight[[0, 1, -2, -1]] = 0
                weight[:, [0, 1, -2, -1]] = 0
            moved = _between(a, x - whole[0], y - whole[1])
            mean = (moved + b) / 2
            slopes = [cv2.Sobel(mean, cv2.CV_32F, *way, ksize=3, scale=0.125) for way in ((1, 0), (0, 1))]
            terms = np.stack([one * weight for one in (moved, 1.0, *slopes, b)])
            total = _products(terms)
            pixels = total[1, 1]
            spread = [total[k, k] - total[k, 1] ** 2 / max(pixels, 1) for k in (0, 4)]
            if pixels < 50 or min(spread) <= 0:
                break
            try:
                inverse = np.linalg.inv(total[:4, :4])
            except np.linalg.LinAlgError:
                break
            answer = inverse @ total[:4, 4]
            gain = float(answer[0])
            match = float((total[0, 4] - total[0, 1] * total[4, 1] / pixels) / np.sqrt(spread[0] * spread[1]))
            if gain <= 0 or match <= 0:
                break
            by = answer[2:4] / max(gain, 0.3)
            by *= min(1.0, 1.5 * sigma / max(hypot(*by), 1e-9))
            x, y = x + float(by[0]), y + float(by[1])
            if hypot(x - start[0], y - start[1]) > reach / step:
                break
            if hypot(*by) < 0.003:
                blocks = _blocks(*a.shape, 16 * sigma)
                sums = np.array([_products(terms[:, rows, columns]) for rows, columns in blocks])
                rest = sums[:, :4, 4] - sums[:, :4, :4] @ answer
                many = len(rest) / max(len(rest) - 1, 1)
                doubt = inverse @ (many * rest.T @ rest) @ inverse
                error = float(np.sqrt(max(doubt[2, 2] + doubt[3, 3], 0.0))) / max(gain, 0.3)
                # Two pixels within the smoothing are one.
                score = float(np.arctanh(min(match, 0.999999)) * np.sqrt(max(pixels / (8 * np.pi * sigma ** 2) - 3, 0)))
                if match > ALIKE and score > NEAR and error < sigma and not (anywhere and _in_few_places(sums, blocks)):
                    found = Match(0, 1, (x, y), error, score)
                break
        if found is None:
            if best is None:
                continue  # perhaps only a finer structure is there
            break
        if best is not None:
            differ = hypot(found.shift[0] - best.shift[0], found.shift[1] - best.shift[1])
            if found.error >= best.error or differ > 4 * hypot(found.error, best.error) + 0.1:
                break
        best, start = found, found.shift
    if best is None:
        return None
    # Twice what the blocks say: so far off were made-up images of a known
    # shift with uneven light and the pattern of a camera.
    return replace(best, shift=(best.shift[0] * step, best.shift[1] * step), error=2 * best.error * step)


def compared(first: Searched, second: Searched, near: tuple[Place, float] | None = None) -> Match | None:
    """How the second piece lies to the first, in pixels of the full images;
    None when that is not sure. ``near``: looked for within so many of these
    pixels of this shift."""
    step = first.step
    if near is not None:
        near = (near[0][0] / step, near[0][1] / step), near[1] / step
    peak = _search(first, second, near)
    if peak is None:
        return None
    shift = peak.shift[0] * step, peak.shift[1] * step
    lying = _overlap(first.full.shape, second.full.shape, round(shift[0]), round(shift[1]))
    if lying is None:
        return None
    # On the pixels themselves, or on 2 x 2 where a million remain.
    pixels = np.prod([part.stop - part.start for part in lying[0]])
    finer = max(1, min(step, round((pixels / 1e6) ** 0.5)))
    found = _measured(first, second, shift, finer, (4.0, 2.0, 1.2), 2.5 * step + 2, anywhere=near is None)
    return None if found is None else replace(found, score=peak.score, sure=peak.sure)


def checked(first: Searched, second: Searched, shift: Place) -> Match | None:
    """The shift near ``shift`` (within some pixels) as the reduced images
    show it, fast; None when they do not match there."""
    return _measured(first, second, shift, first.step, (2.5, 1.2), 6.0 * first.step, anywhere=False)


# ---------------------------------------------------------------- all pieces
@dataclass(frozen=True)
class Placed:
    """The places of all pieces, from the matches of pairs."""

    places: tuple[Place, ...]
    matches: tuple[Match, ...]  # those that count
    contradicting: tuple[Match, ...] = ()
    alone: tuple[int, ...] = ()  # pieces that hang on nothing, where they were


def _groups(count: int, matches: Iterable[Match]) -> list[list[int]]:
    group = list(range(count))
    for match in matches:
        old, new = sorted((group[match.first], group[match.second]), reverse=True)
        group = [new if one == old else one for one in group]
    return [[index for index in range(count) if group[index] == one] for one in dict.fromkeys(group)]


def _fitted(places: list[Place], matches: Sequence[Match], fixed: set[int]) -> list[Place]:
    """The places with the least squares of what the matches say; those of
    ``fixed`` as they are."""
    free = sorted({one for match in matches for one in (match.first, match.second)} - fixed)
    if not free:
        return places
    column = {index: number for number, index in enumerate(free)}
    left, right = np.zeros((len(matches), len(free))), np.zeros((len(matches), 2))
    for row, match in enumerate(matches):
        # (The images' own distortion is not in the uncertainty.)
        weight = 1.0 / hypot(match.error, 0.1)
        right[row] = np.multiply(match.shift, weight)
        for index, sign in ((match.second, 1), (match.first, -1)):
            if index in column:
                left[row, column[index]] = sign * weight
            else:
                right[row] -= np.multiply(places[index], sign * weight)
    solved = np.linalg.lstsq(left, right, rcond=None)[0]
    result = list(places)
    for index, number in column.items():
        result[index] = float(solved[number, 0]), float(solved[number, 1])
    return result


def misses(places: Sequence[Place], match: Match) -> float:
    """How far two places are from what a match says, in pixels."""
    a, b = places[match.first], places[match.second]
    return hypot(b[0] - a[0] - match.shift[0], b[1] - a[1] - match.shift[1])


def solved(
    places: Sequence[Place], matches: Sequence[Match], pinned: Iterable[int], side: float, used: Iterable[int],
) -> Placed:
    """All places together. A pair that contradicts the others by more than
    a few pixels is dropped, the worst first, of equally bad ones the least
    sure. Pieces that hang together but on no pinned piece keep the place of
    their first one."""
    left, dropped, pinned, used = list(matches), [], set(pinned), set(used)
    limit = max(4.0, 0.01 * side)
    while True:
        groups = [group for group in _groups(len(places), left) if used.issuperset(group)]
        fixed = set(pinned)
        for group in groups:
            if not pinned.intersection(group):
                fixed.add(group[0])
        found = _fitted(list(places), left, fixed)
        # (Two pinned pieces are where the user wants them.)
        off = {match: misses(found, match) for match in left if not {match.first, match.second} <= pinned}
        worst = max(off.values(), default=0.0)
        if worst <= limit:
            break
        out = min((match for match, by in off.items() if by > 0.6 * worst), key=lambda match: match.score)
        left.remove(out)
        dropped.append(out)
    main = max(groups, key=lambda group: (bool(pinned.intersection(group)), len(group)))
    alone = [index for group in groups for index in group if group is not main and not pinned.intersection(group)]
    if len(main) == 1 and not pinned:
        alone = sorted(used)
    return Placed(tuple(found), tuple(left), tuple(dropped), tuple(sorted(alone)))


def _confirmed(places, matches: Sequence[Match], pinned, side: float, used) -> Placed:
    """:func:`solved` with the matches that are sure, and those that are not
    where others confirm them: without such a one its pieces still hang
    together, and in the same place. A sure match that contradicts a better
    one is not taken again when that one goes: neither is to be trusted."""
    left, dropped = list(matches), []
    while True:
        found = solved(places, left, pinned, side, used)
        kept = list(found.matches)
        dropped += [one for one in found.contradicting if one.sure]
        alone = next((
            one for one in sorted(kept, key=lambda match: match.score)
            if not one.sure and not any(
                {one.first, one.second} <= set(group)
                for group in _groups(len(places), (match for match in kept if match is not one))
            )
        ), None)
        if alone is None:
            return replace(found, contradicting=tuple(dropped))
        left = [one for one in kept if one is not alone]


def place_all(
    pieces: Sequence[Searched], places: Sequence[Place], *, used: Iterable[int], pinned: Iterable[int] = (),
    by_axes: bool = False, progress: Progress | None = None,
) -> Placed:
    """The places of the pieces ``used``, from every pair that may overlap.
    ``by_axes``: the places given are roughly right, so pieces that lie far
    apart are not compared."""
    used = list(used)
    pairs = []
    for number, first in enumerate(used):
        for second in used[number + 1:]:
            apart = [
                abs(b - a) for a, b in zip(places[first], places[second])
            ]
            sizes = [max(pieces[first].full.shape[1 - axis], pieces[second].full.shape[1 - axis]) for axis in (0, 1)]
            if not by_axes or all(by < 1.5 * size for by, size in zip(apart, sizes)):
                pairs.append((first, second))
    matches = []
    last = {index: number for number, pair in enumerate(pairs) for index in pair}
    for number, (first, second) in enumerate(pairs):
        if progress is not None:
            progress(number, len(pairs))
        found = compared(pieces[first], pieces[second])
        if found is not None:
            matches.append(replace(found, first=first, second=second))
        for index in (first, second):
            if last[index] == number:  # its last pair: free the memory
                pieces[index].forget()
    if progress is not None:
        progress(len(pairs), len(pairs))
    side = max(max(piece.full.shape) for piece in pieces)
    pinned = [index for index in pinned if index in used]
    chosen = _confirmed(places, matches, pinned, side, used)
    # Now it is known where the other overlaps are, and less is enough there.
    known = {(match.first, match.second) for match in (*chosen.matches, *chosen.contradicting)}
    hanging = _groups(len(pieces), chosen.matches)
    more = []
    for pair in overlapping([piece.full.shape for piece in pieces], chosen.places, used):
        if pair not in known and any(set(pair) <= set(group) for group in hanging):
            if progress is not None:
                progress(len(pairs), len(pairs))
            shift = tuple(b - a for a, b in zip(*(chosen.places[index] for index in pair)))
            found = compared(*(pieces[index] for index in pair), (shift, 0.01 * side + 4))
            if found is not None:
                more.append(replace(found, first=pair[0], second=pair[1]))
    for piece in pieces:
        piece.forget()
    if more:
        again = solved(places, [*chosen.matches, *more], pinned, side, used)
        chosen = replace(again, contradicting=chosen.contradicting + again.contradicting)
    return chosen


def snapped(pieces: Sequence[Searched], places: Sequence[Place], piece: int, others: Iterable[int]) -> Placed | None:
    """The best place of one piece near where it lies, among the others, which
    stay; None when it matches none of them there."""
    here, matches = pieces[piece].full.shape, []
    radius = 0.15 * max(here)
    others = list(others)
    for other in others:
        shift = places[piece][0] - places[other][0], places[piece][1] - places[other][1]
        shape = pieces[other].full.shape
        if -here[1] - radius < shift[0] < shape[1] + radius and -here[0] - radius < shift[1] < shape[0] + radius:
            found = compared(pieces[other], pieces[piece], (shift, radius))
            if found is not None:
                matches.append(replace(found, first=other, second=piece))
        pieces[other].forget()
    pieces[piece].forget()
    if not matches:
        return None
    return solved(places, matches, others, max(here), [*others, piece])


def overlapping(
    shapes: Sequence[tuple[int, int]], places: Sequence[Place], used: Iterable[int], least: float = LEAST_OVERLAP,
) -> list[tuple[int, int]]:
    """The pairs of pieces that share at least this part of their pixels."""
    used = list(used)
    found = []
    for number, first in enumerate(used):
        for second in used[number + 1:]:
            x, y = (b - a for a, b in zip(places[first], places[second]))
            lying = _overlap(shapes[first], shapes[second], round(x), round(y))
            if lying is not None:
                area = np.prod([part.stop - part.start for part in lying[0]])
                if area >= least * min(np.prod(shapes[first]), np.prod(shapes[second])):
                    found.append((first, second))
    return found


def upon_each_other(
    shapes: Sequence[tuple[int, int]], places: Sequence[Place], used: Iterable[int],
) -> set[tuple[int, int]]:
    """The pairs that lie on each other nearly completely: there what stands
    still in every image (the camera's pattern) agrees by itself."""
    return {
        (first, second) for first, second in overlapping(shapes, places, used)
        if all(
            abs(b - a) < APART * min(sides)
            for a, b, sides in zip(places[first], places[second], tuple(zip(shapes[first], shapes[second]))[::-1])
        )
    }


# --------------------------------------------------------------- brightness
@dataclass(frozen=True)
class Brightness:
    """value of the map = factor · value of the piece + offset."""

    factors: tuple[float, ...]
    offsets: tuple[float, ...]
    unknown: tuple[int, ...] = ()  # pieces whose overlaps say nothing: as measured
    # How much the two images of an overlap still differ from one part of it
    # to another, as a part of their mean: the light on them is uneven.
    uneven: float = 0.0

    @classmethod
    def as_measured(cls, count: int) -> Brightness:
        return cls((1.0,) * count, (0.0,) * count)


def _in_both(first: np.ndarray, second: np.ndarray, shift: Place) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Means of small squares of two images where they overlap: free of most
    of the noise, and of a small error of the place. And in which of 4 x 4
    parts of the overlap each of them is."""
    lying = _overlap(first.shape, second.shape, round(shift[0]), round(shift[1]))
    if lying is None:
        return None
    sides = [part.stop - part.start for part in lying[0]]
    step = max(1, min(4, min(sides) // 4), round((sides[0] * sides[1] / 60000) ** 0.5) if min(sides) > 64 else 1)
    a, b = (reduced(one[part], step) for one, part in zip((first, second), lying))
    known = np.isfinite(a) & np.isfinite(b)
    if known.sum() < 12:
        return None
    rows, columns = np.nonzero(known)
    part = rows * 4 // a.shape[0] * 4 + columns * 4 // a.shape[1]
    return a[known].astype(np.float64), b[known].astype(np.float64), part


def _uneven(rest: np.ndarray, part: np.ndarray) -> float:
    """How much the mean of ``rest`` varies from part to part, beyond what
    its noise does."""
    counts = np.bincount(part, minlength=16)
    there = counts > 3
    if there.sum() < 2:
        return 0.0
    counts = counts[there]
    means, squares = (np.bincount(part, one, minlength=16)[there] / counts for one in (rest, rest ** 2))
    noise = np.mean((squares - means ** 2) / (counts - 1))
    return float(np.sqrt(max(means.var() - noise, 0.0)))


def _without_outliers(a: np.ndarray, b: np.ndarray, factor: Callable, offset: Callable) -> tuple[float, float]:
    """``factor`` and ``offset`` of a = factor · b + offset, without the
    places where the two images show something else (dirt, a drifted flake)."""
    kept = np.ones(a.shape, dtype=bool)
    for _round in range(6):
        by = factor(a[kept], b[kept])
        up = offset(a[kept], b[kept], by)
        rest = a - by * b - up
        middle = np.median(rest[kept])
        limit = 4 * 1.4826 * np.median(np.abs(rest[kept] - middle))
        now = np.abs(rest - middle) <= limit if limit > 0 else kept
        if now.sum() < 12 or np.array_equal(now, kept):
            break
        kept = now
    return float(by), float(up)


def brightness(
    images: Sequence[np.ndarray], places: Sequence[Place], used: Iterable[int], way: str,
    unlike: Iterable[tuple[int, int]] = (),
) -> Brightness:
    """The factor or the offset of each piece, or both, from all overlaps
    together. The product of the factors is 1, and offsets leave the mean of
    all pieces as it is: the map is as bright as the pieces are. Overlaps that
    do not match where they lie (``unlike``) count only for pieces that hang
    on nothing better."""
    used, count = list(used), len(images)
    if way == MEASURED:
        return Brightness.as_measured(count)
    ratios, pairs, samples, matched, uneven = [], [], [], [], []
    unlike = set(unlike)
    all_pairs = overlapping([image.shape for image in images], places, used)
    for first, second in sorted(all_pairs, key=lambda pair: pair in unlike):
        if (first, second) in unlike and any({first, second} <= set(group) for group in _groups(count, matched)):
            continue
        shift = places[second][0] - places[first][0], places[second][1] - places[first][1]
        both = _in_both(images[first], images[second], shift)
        if both is None:
            continue
        a, b, part = both
        if way == FACTOR:
            if min(a.mean(), b.mean()) <= 0:
                continue
            by, up = _without_outliers(a, b, lambda a, b: a.sum() / b.sum(), lambda a, b, by: 0.0)
        elif way == LINEAR:
            if min(a.std(), b.std()) <= 0 or np.corrcoef(a, b)[0, 1] < 0.7:
                continue  # one shade only, or another picture
            by, up = _without_outliers(a, b, lambda a, b: a.std() / b.std(), lambda a, b, by: a.mean() - by * b.mean())
        else:
            by, up = _without_outliers(a, b, lambda a, b: 1.0, lambda a, b, by: a.mean() - b.mean())
        if by > 0:
            pairs.append((first, second))
            matched.append(Match(first, second, (0.0, 0.0), 0.0, 0.0))
            ratios.append((np.log(by), up))
            samples.append(float(np.sqrt(a.size)))
            if way != OFFSET and (first, second) not in unlike:
                uneven.append(_uneven(a - by * b - up, part) / a.mean() if a.mean() > 0 else 0.0)

    def together(right: Sequence[float]) -> np.ndarray:
        """x with x[second] − x[first] = right for each pair, the least change of all."""
        matrix = np.zeros((len(pairs), count))
        for row, (first, second) in enumerate(pairs):
            matrix[row, second], matrix[row, first] = samples[row], -samples[row]
        return np.linalg.lstsq(matrix, np.multiply(right, samples), rcond=None)[0]

    if not pairs:
        return replace(Brightness.as_measured(count), unknown=tuple(used))
    logs = together([one[0] for one in ratios]) if way != OFFSET else np.zeros(count)
    factors = np.exp(logs)
    offsets = np.zeros(count)
    if way != FACTOR:
        # g₁·a + o₁ = g₂·b + o₂ with a = by·b + up:  o₂ − o₁ = g₁·up.
        offsets = together([factors[first] * up for (first, _second), (_by, up) in zip(pairs, ratios)])
        if way == LINEAR:  # the mean of the pieces that hang together stays
            means = [float(np.nanmean(image)) if index in used else 0.0 for index, image in enumerate(images)]
            for group in _groups(count, matched):
                if len(group) > 1:
                    offsets[group] += np.mean([(1 - factors[i]) * means[i] - offsets[i] for i in group])
    known = {index for pair in pairs for index in pair}
    unknown = tuple(index for index in used if index not in known)
    return Brightness(
        tuple(map(float, factors)), tuple(map(float, offsets)), unknown, float(np.median(uneven)) if uneven else 0.0
    )


# ------------------------------------------------------------------- the map
def _from_the_edge(known: np.ndarray) -> np.ndarray:
    """How far each pixel is from the nearest one without a value, or from
    the edge of the image: 0 without a value, 1 at the edge."""
    around = np.pad(known.astype(np.uint8), 1)
    return cv2.distanceTransform(around, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]


@dataclass(frozen=True)
class Layout:
    """How the pieces that are used lie on the pixels of the map."""

    shapes: tuple[tuple[int, int], ...]
    places: tuple[Place, ...]
    used: tuple[int, ...]
    blend: str = SOFT
    period: float | None = None  # of angles
    order: int = 1  # of the spline between the pixels
    kept: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.used:
            raise NotStitched("No piece is ticked.")
        rows, columns = self.shape
        if rows * columns > MOST_PIXELS:
            raise NotStitched(f"The map would have {columns} × {rows} pixels: a piece lies too far away.")

    def at(self, index: int) -> tuple[int, int, float, float]:
        """The map's first pixel of a piece, and the part of a pixel that the
        piece lies to the left of it and above (0 to -1). A sharp seam and
        angles take the nearest pixel: values that were measured."""
        found = []
        for place in self.places[index]:
            whole = floor(place + 0.5)
            if self.blend != SHARP and self.period is None and abs(place - whole) > 1e-3:
                whole = ceil(place)
                found.append((whole, place - whole))
            else:
                found.append((whole, 0.0))
        return found[0][0], found[1][0], found[0][1], found[1][1]

    @cached_property
    def rect(self) -> tuple[int, int, int, int]:
        """Left, top, right and bottom of the map in whole pixels (the last
        two not in it)."""
        corners = []
        for index in self.used:
            x, y, part_x, part_y = self.at(index)
            rows, columns = self.shapes[index]
            corners.append((x, y, x + columns - (part_x != 0), y + rows - (part_y != 0)))
        lefts, tops, rights, bottoms = zip(*corners)
        return min(lefts), min(tops), max(rights), max(bottoms)

    @property
    def shape(self) -> tuple[int, int]:
        left, top, right, bottom = self.rect
        return bottom - top, right - left

    def lying(self, index: int, values: np.ndarray, bright: Brightness, dtype):
        """A piece on the pixels of the map: where, its values, and how far
        each is from the edge."""
        x, y, part_x, part_y = self.at(index)
        left, top, *_ = self.rect
        factor, offset = bright.factors[index], bright.offsets[index]
        found = np.asarray(values, dtype=dtype)
        if part_x or part_y:
            found = apply_shift(found, (part_y, part_x), order=self.order)
            found = found[: -1 if part_y else None, : -1 if part_x else None]
        if factor != 1.0 or offset:
            found = found * dtype.type(factor) + dtype.type(offset)
        known = np.isfinite(found)
        if known.all():
            key = found.shape
            if key not in self.kept:
                self.kept[key] = _from_the_edge(known)
            edge = self.kept[key]
        else:
            edge = _from_the_edge(known)
        there = slice(y - top, y - top + found.shape[0]), slice(x - left, x - left + found.shape[1])
        return there, found, known, edge


def _wrapped(angles: np.ndarray, period: float, low: float) -> np.ndarray:
    return low + np.mod(angles - low, period)


def _result_type(images: Sequence[np.ndarray]) -> np.dtype:
    """float32, or float64 where that would round the values."""
    exact = all(
        image.dtype.itemsize <= (4 if image.dtype.kind == "f" else 2) for image in images
    )
    return np.dtype(np.float32 if exact else np.float64)


def stitched(
    images: Sequence[np.ndarray], layout: Layout, bright: Brightness | None = None, *, progress: Progress | None = None,
) -> np.ndarray:
    """The map: NaN outside all pieces. Where only one piece is, its own
    values, without any rounding."""
    bright = bright or Brightness.as_measured(len(images))
    dtype = _result_type([images[index] for index in layout.used])
    result = np.full(layout.shape, np.nan, dtype=dtype)
    circular = layout.period is not None and layout.blend != SHARP
    low = 0.0
    if circular:
        some = [float(np.nanmin(images[index])) for index in layout.used if np.isfinite(images[index]).any()]
        low = -layout.period / 2 if some and min(some) < 0 else 0.0
        turn = 2 * np.pi / layout.period
    weight = np.zeros(layout.shape, dtype=np.float32)  # sharp: the farthest from the edge so far
    total = None if layout.blend == SHARP else np.zeros(layout.shape, dtype=np.complex64 if circular else dtype)
    for number, index in enumerate(layout.used):
        if progress is not None:
            progress(number, len(layout.used))
        there, values, known, edge = layout.lying(index, images[index], bright, dtype)
        before = weight[there]
        if layout.blend == SHARP:
            nearer = known & (edge > before)
            result[there][nearer] = values[nearer]
            before[nearer] = edge[nearer]
            continue
        by = edge if layout.blend == SOFT else known.astype(np.float32)
        first = known & (before == 0)
        more = known & (before > 0)
        result[there][first] = values[first]  # its own until another one comes
        part = by * (np.exp(1j * turn * values.astype(np.float64)).astype(np.complex64) if circular else values)
        total[there][known] += part[known]
        before[known] += by[known]
        if more.any():
            mean = total[there][more]
            if circular:
                angles = _wrapped(np.angle(mean) / turn, layout.period, low)
                # Opposite directions cancel: the angle was that of a rounding error.
                result[there][more] = np.where(np.abs(mean) <= NO_DIRECTION * before[more], np.nan, angles)
            else:
                result[there][more] = mean / before[more]
    if progress is not None:
        progress(len(layout.used), len(layout.used))
    return result


def difference(images: Sequence[np.ndarray], layout: Layout, bright: Brightness) -> np.ndarray:
    """The first minus the next of the pieces that lie on each other at a
    pixel; NaN where there is only one. Angles the short way round."""
    dtype = _result_type([images[index] for index in layout.used])
    result = np.full(layout.shape, np.nan, dtype=dtype)
    first = np.full(layout.shape, np.nan, dtype=dtype)
    for index in layout.used:
        there, values, known, _edge = layout.lying(index, images[index], bright, dtype)
        here, apart = first[there], result[there]
        second = known & np.isfinite(here) & np.isnan(apart)
        apart[second] = here[second] - values[second]
        new = known & np.isnan(here)
        here[new] = values[new]
    if layout.period is not None:
        result = np.mod(result + layout.period / 2, layout.period) - layout.period / 2
    return result


# -------------------------------------------------------- how well they agree
@dataclass(frozen=True)
class Agreement:
    """How the pieces lie on each other now."""

    overlaps: int
    within: float  # pixels: the worst overlap
    worst: int | None  # the piece that fits least
    unlike: tuple[tuple[int, int], ...]  # overlaps that do not match where they are
    alone: tuple[int, ...]  # pieces that hang on nothing


def agreement(
    places: Sequence[Place], used: Iterable[int], matches: Mapping[tuple[int, int], Match | None],
    rough: Iterable[tuple[int, int]] = (),
) -> Agreement:
    """From what is known of each pair that overlaps (None: no match there).
    ``rough``: known from reduced images only; where better matches hold both
    pieces, such a pair says nothing against them within three times its own
    uncertainty."""
    used = list(used)
    known = {pair: match for pair, match in matches.items() if match is not None}
    off = {pair: hypot(misses(places, match), match.error) for pair, match in known.items()}
    rough = set(rough)
    held = _groups(len(places), (match for pair, match in known.items() if pair not in rough))
    for pair in rough & set(known):
        if misses(places, known[pair]) < 3 * known[pair].error and any(set(pair) <= set(group) for group in held):
            del off[pair]
    by_piece = {index: [by for pair, by in off.items() if index in pair] for index in used}
    worst = max(
        (index for index in used if by_piece[index]), default=None,
        key=lambda index: (max(by_piece[index]), np.mean(by_piece[index])),
    )
    groups = [group for group in _groups(len(places), known.values()) if set(group) & set(used)]
    main = max(groups, key=len, default=[])
    alone = tuple(sorted(index for group in groups for index in group if group is not main or len(main) == 1))
    unlike = tuple(pair for pair, match in matches.items() if match is None)
    return Agreement(len(known), max(off.values(), default=0.0), worst, unlike, alone)


# ------------------------------------------------------------------ the dataset
def layers_side_by_side(stacks: Sequence[ImageStack], first: int = 0) -> list[list[int]]:
    """Which layer of each stack goes into each layer of a map of whole
    stacks that have equally many: by number, and of a stack scanned the other
    way than the ``first`` (energies down, not up) from its end, as XMCD takes
    it."""
    count = min(stack.n_images for stack in stacks)
    return np.transpose([stack.layers_along(stacks[first])[:count] for stack in stacks]).tolist()


def energies_note(stacks: Sequence[ImageStack], names: Sequence[str]) -> str:
    """A sentence for the status line where every layer was stitched and the
    pieces are not at the same energies."""
    apart = (layers_apart(stacks[0], stack, (names[0], name)) for stack, name in zip(stacks[1:], names[1:]))
    told = next(filter(None, apart), "")
    return f" Note: {told}." if told else ""


def map_of(
    stacks: Sequence[ImageStack], layers: Sequence[int] | None, places: Sequence[Place], names: Sequence[str], *,
    factors=None, offsets=None, blend: str = SOFT, order: int = 1, origin: Place | None = None,
    without_rim: bool = False, progress: Progress | None = None,
) -> ImageStack:
    """The map as a dataset: of one layer of each stack, or (None) of every
    layer of stacks that have equally many. ``factors`` and ``offsets``: one
    for each piece, or such a list for each layer. ``origin``: the values of
    the axes at the place (0, 0); without it those of the first piece's first
    pixel. It goes on with the metadata and the history of the first piece."""
    first = stacks[0]
    every = layers is None
    count = first.n_images if every else 1
    if every and any(stack.n_images != count for stack in stacks):
        raise NotStitched("Every layer: the pieces need equally many layers.")
    if blend not in BLENDS:
        raise NotStitched(f"The overlap is one of {', '.join(BLENDS)}, not {blend}.")
    by, up = (
        np.broadcast_to(np.asarray(neutral if given is None else given, dtype=np.float64), (count, len(stacks)))
        for given, neutral in ((factors, 1.0), (offsets, 0.0))
    )
    data = layout = rim = None
    for layer, taken in enumerate(layers_side_by_side(stacks) if every else [layers]):
        pieces = pieces_of(stacks, taken, names)
        images = pieces.images
        kind = kind_of(images, pieces.period)
        if kind == ANGLES and (np.any(by != 1) or np.any(up != 0)):
            raise NotStitched("Angles take no factor and no offset.")
        if data is None:
            layout = Layout(
                tuple(image.shape for image in images), tuple((float(x), float(y)) for x, y in places),
                tuple(range(len(images))), blend, pieces.period, order,
            )
            if count * np.prod(layout.shape) > MOST_PIXELS:
                raise NotStitched(
                    f"{count} layers of {layout.shape[1]} × {layout.shape[0]} pixels are too many for one dataset."
                )
            if without_rim:
                rim = field_of_view(images)
                if rim is None:
                    raise NotStitched("These pieces have no dark surroundings that stand still in all of them.")
            data = np.empty((count, *layout.shape), dtype=_result_type([stack.data for stack in stacks]))
            axes = pieces
        if rim is not None:
            images = [without(image, rim) for image in images]

        def told(done: int, _total: int) -> None:
            if progress is not None:
                progress(layer * len(stacks) + done, count * len(stacks))

        data[layer] = stitched(images, layout, Brightness(tuple(by[layer]), tuple(up[layer])), progress=told)
    left, top, *_ = layout.rect
    start = axes.first_pixel(0) if origin is None else origin
    array = first.data_array
    shown = list(range(count)) if every else [int(layers[0])]
    attrs = subset_layer_metadata(dict(array.attrs), shown, n_images=first.n_images, source_name=first.name)
    for key in (*drift.DRIFT_KEYS, *_IMAGE_SPACE_METADATA_KEYS):
        attrs.pop(key, None)
    if not every:  # what was one for each layer is that of one piece
        attrs = {key: value for key, value in attrs.items() if key not in PER_LAYER_METADATA_KEYS}
    z = array.coords["z"]
    coords = {"z": xr.DataArray(np.asarray(z.values)[shown], dims=("z",), attrs=dict(z.attrs))}
    for axis, low, size, pixel, begin in zip("xy", (left, top), layout.shape[::-1], axes.pixel, start):
        values = begin + (low + np.arange(size)) * pixel
        coords[axis] = xr.DataArray(values, dims=(axis,), attrs=dict(array.coords[axis].attrs))
    return ImageStack.from_xarray(
        xr.DataArray(data, dims=("z", "y", "x"), coords=coords, attrs=attrs, name=array.name),
        name=first.name, source_path=first.source_path,
    )


def record_of(
    places: Sequence[Place], layers: Sequence[int] | None, *, of_one_stack: bool, factors, offsets, blend: str,
    order: int, origin: Place | None, without_rim: bool,
) -> dict:
    """What the history keeps of a map; :func:`map_of` makes it again of it."""
    count = len(places)
    return {
        "places_xy": [[float(x), float(y)] for x, y in places],
        "layers": None if layers is None else [int(layer) for layer in layers],
        "of_one_stack": bool(of_one_stack),
        "factors": [1.0] * count if factors is None else np.asarray(factors, dtype=np.float64).tolist(),
        "offsets": [0.0] * count if offsets is None else np.asarray(offsets, dtype=np.float64).tolist(),
        "blend": str(blend),
        "interpolation_order": int(order),
        "origin_xy": None if origin is None else [float(value) for value in origin],
        "without_rim": bool(without_rim),
    }


def without(image: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """An image with values only ``inside`` a field of view."""
    dtype = image.dtype if image.dtype.kind == "f" else _result_type([image])
    return np.where(inside, image, np.nan).astype(dtype, copy=False)
