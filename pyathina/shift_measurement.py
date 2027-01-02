"""How far the sample moved between two images, measured on its structure.

What stands still on the detector pulls every plain comparison of two images
towards no shift: the uneven light, the gain of single camera pixels, dirt,
the rim of a round field of view. In a raw image with a few per cent of
contrast it is stronger than the sample. So the region is compared

- lightly smoothed (:data:`SMOOTHINGS`), which leaves little of the noise;
- without the gain of the camera's pixels (:meth:`Region.gain`), which adds to
  the match at one place only, no shift;
- in tiles (:data:`TILES`), each after a smooth background (a polynomial) is
  taken from both images, whatever the shift: a normalized cross-correlation
  that takes away more than the mean;
- without pixels that have no value, that stand alone far out of their
  neighbours (hot ones, cosmic rays), that lie in dark surroundings, or that
  fit where they are instead of where the sample went (dirt).

How much smoothing and how large a tile depends on the sample: a very smooth
one needs large tiles, a sharp one little smoothing. Every measurement comes
with its uncertainty, from how well the two images agree in small blocks. The
strictest one (small tiles, much smoothing) comes first; a more precise one
replaces it only while the two agree within their uncertainties. If they do
not, something that stands still pulls the second. At last it is asked whether
something as strong as the sample stands still (:func:`_what_moves`).

Magnetic domains show at an absorption edge and not before it. Beside them the
particles that both images show are matched without what is wide
(:func:`_by_small_structures`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np
from scipy.fft import fft2, fftfreq, ifft2, irfftn, next_fast_len, rfftn
from scipy.ndimage import label
from scipy.spatial import cKDTree

ROI = tuple[int, int, int, int]

# Pixels (sigma), from the strictest to the finest.
SMOOTHINGS = (5.0, 3.0, 2.0, 1.0)
# Sides (pixels) of the tiles that lose a polynomial of second order each; at
# last the region as a whole, which loses a plane, and then only its mean.
TILES = (64, 128, 256)
# Regions with a side below this are compared by their values as they are.
SMALLEST_REGION = 48
# A correlation this many times that of noise is no chance.
_SIGNIFICANT = 5.0
# A shift less certain than this (pixels) is told, and one less certain than
# that is none.
UNCERTAIN = 1.0
LARGEST_ERROR = 1.5
_REACH = 12  # pixels around a first estimate in which the match is looked for
_BLOCK = 32  # pixels: the blocks that give the uncertainty


class NotMeasured(ValueError):
    """The two images show no common shift that can be trusted."""


class OnlyTheCamera(NotMeasured):
    """What they have in common is the pattern of the camera's pixels."""


@dataclass
class Measured:
    """The shift (dy, dx) that puts the second image onto the first."""

    shift: np.ndarray
    score: float  # the correlation there; negative for inverted contrast
    error: float  # one standard deviation, in pixels
    smoothing: float  # pixels
    tile: int
    ridge: bool = False  # it matches nearly as well along a line (stripe domains)
    beside_still: bool = False  # something as strong as the sample clearly stands still
    maybe_drawn: bool = False  # it may, or a cosmic ray looks like the sample: other pairs do not tell


def dark_surroundings(image: np.ndarray) -> tuple[np.ndarray, int] | None:
    """The dark, even area around a round field of view, joined to the
    border: a small mask, and the pixels of the image to one of its own.
    None for any other image."""
    step = max(1, min(image.shape) // 200)
    small = np.asarray(image[::step, ::step], dtype=np.float32)
    known = np.isfinite(small)
    if min(small.shape) < 8 or not known.any():
        return None
    middle = float(np.median(small[known]))
    small = cv2.GaussianBlur(np.where(known, small, middle), (0, 0), 1.0)
    low, top = np.percentile(small[known], (1, 90))
    if not (top > 0 and -0.05 * top < low < 0.7 * top):
        return None
    # Dark counts lift both: then only an even ground around it is none of
    # the sample's.
    lifted = low >= 0.25 * top
    dark = known & (small < (low + 0.25 * (top - low) if lifted else 0.25 * top))
    parts, _count = label(dark)
    # (Around a field it is dark in the corners first; elsewhere at the border
    # it is a dark part of the sample.)
    sizes = np.bincount(parts.ravel())
    corners = np.unique(parts[[0, 0, -1, -1], [0, -1, 0, -1]])
    large = [part for part in corners if part and sizes[part] > 0.02 * small.size]
    if not large:
        return None
    outside = np.isin(parts, large)
    if lifted:
        if outside[[0, 0, -1, -1], [0, -1, 0, -1]].sum() < 3 or np.std(small[outside & (small < low + 0.15 * (top - low))]) > 0.05 * (top - low):
            return None
    # The field of view is one bright area; many are bright particles.
    fields, _count = label(~outside)
    sizes = np.bincount(fields.ravel())[1:]
    if not sizes.size or sizes.max() < max(0.9 * sizes.sum(), 0.1 * small.size):
        return None
    # As wide as the rim is blurred: 4 pixels at least.
    side = 2 * int(np.ceil(4 / step)) + 1
    return cv2.dilate(outside.astype(np.uint8), np.ones((side, side), np.uint8)) > 0, step


def in_pixels(dark: tuple[np.ndarray, int], rows: slice, cols: slice) -> np.ndarray:
    """What :func:`dark_surroundings` found, in the pixels of the image."""
    mask, step = dark
    at = (np.minimum(np.arange(part.start, part.stop) // step, n - 1) for part, n in zip((rows, cols), mask.shape))
    return mask[np.ix_(*at)]


_AROUND_ONE = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)


def _usual_step(some: np.ndarray) -> float:
    """The usual step from one pixel to the next in some rows of an image, of
    its noise: not in areas of one value, as around a round field of view."""
    steps = np.abs(np.diff(some, axis=1))[:, ::3]
    if not steps.size:
        return 0.0
    even = cv2.blur((steps == 0).astype(np.float32), (7, 7), borderType=cv2.BORDER_REFLECT) > 0.5
    steps = steps[np.isfinite(steps) & ~even]
    return float(np.median(steps)) if steps.size else 0.0


def single_spikes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows and columns of the single pixels (or two or three together)
    that stand far out of those around them and of the noise: hot or dead ones
    of the camera, cosmic rays. The optics spread everything in the sample
    over more. (Larger rays: :func:`_without_rays`.)"""
    none = np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    if min(values.shape) < 8:
        return none
    values = np.asarray(values, dtype=np.float32)
    values = np.where(np.isinf(values), np.float32(np.nan), values)
    some = values[:: max(1, len(values) // 64)]
    usual = _usual_step(some)
    if not usual > 0:  # mostly one value: single counts
        return none
    around = {"borderType": cv2.BORDER_REFLECT_101}
    high, low = cv2.dilate(values, _AROUND_ONE, **around), cv2.erode(values, _AROUND_ONE, **around)
    out = np.flatnonzero(np.maximum(values - high, low - values) > 8 * usual)
    beyond = np.maximum(values.flat[out] - high.flat[out], low.flat[out] - values.flat[out])
    out = out[beyond > 3 * (high.flat[out] - low.flat[out])]
    # Two or three side by side hide each other: far out of the median.
    middle = cv2.medianBlur(np.nan_to_num(values, nan=float(np.nanmedian(some))), 5)
    far = (np.abs(values - middle) > 30 * usual).astype(np.uint8)
    if 0 < np.count_nonzero(far) < 5e-3 * far.size:
        _count, parts, sizes, _middles = cv2.connectedComponentsWithStats(far, connectivity=8)
        few = sizes[:, cv2.CC_STAT_AREA] <= 3
        few[0] = False
        out = np.union1d(out, np.flatnonzero(few[parts]))
    return np.unravel_index(out, values.shape) if len(out) < 5e-3 * values.size else none


_LARGEST_SPOT = 40  # pixels: of a cosmic ray, or a small particle that may look like one
_KEPT_WITHOUT = 4  # regions of the reference without some of its spots


@dataclass
class _Spots:
    """The spots of a few pixels in an image that stand far out of it."""

    centres: np.ndarray  # (spots, 2)
    pixels: list[np.ndarray]  # of each, to index the flat image with
    sharp: np.ndarray  # which end from one pixel to the next, as cosmic rays do
    strengths: np.ndarray  # how far they stand out, summed over their pixels


def _spots(image: np.ndarray) -> _Spots | None:
    """The spots in an image, where some are as sharp as cosmic rays."""
    if min(image.shape) < 8:
        return None
    values = np.asarray(image, dtype=np.float32)
    values = np.where(np.isfinite(values), values, np.float32(np.nan))
    some = values[:: max(1, len(values) // 64)]
    usual = _usual_step(some)
    if not usual > 0:
        return None
    middle = cv2.medianBlur(np.nan_to_num(values, nan=float(np.nanmedian(some))), 5)
    beyond = np.nan_to_num(np.abs(values - middle))
    far = (beyond > 30 * usual).astype(np.uint8)
    if not 0 < np.count_nonzero(far) < 5e-3 * far.size:
        return None
    _count, parts, sizes, _middles = cv2.connectedComponentsWithStats(far, connectivity=8)
    areas = sizes[:, cv2.CC_STAT_AREA]
    few = 1 + np.flatnonzero((areas[1:] >= 2) & (areas[1:] <= _LARGEST_SPOT))
    if len(few) > 300:
        return None  # as many as that are the sample
    found = {}  # by the first pixel: parts of one spot give it again
    for part in few:
        left, top, width, height = sizes[part, :4]
        y, x = max(0, top - 6), max(0, left - 6)
        window = slice(y, top + height + 6), slice(x, left + width + 6)
        spot, out = parts[window] == part, beyond[window]
        # The optics leave some of a particle in the pixels around it.
        sharp = 3 < areas[part] <= 12 and out[_beside(spot)].sum() < 0.1 * out[spot].sum()
        around = np.nan_to_num(np.abs(values[window] - np.nanmedian(values[window])))
        whole = _whole_spot(around > 30 * usual, spot)
        if whole is not None or areas[part] > 12:
            spot, out = spot if whole is None else whole, around
            # (In a larger spot they can be a part of it, but no bright one.)
            bright = spot & (out > 0.5 * out[spot].max())
            sharp = sharp or np.median(out[_beside(bright)]) < 0.05 * out[bright].mean()
        rows, cols = np.nonzero(spot)
        pixels = (rows + y) * values.shape[1] + cols + x
        found[pixels[0]] = (rows.mean() + y, cols.mean() + x), pixels, sharp, out[spot].sum()
    if not found:
        return None
    # (Also where none is sharp: one of the other image may be, and be this.)
    centres, pixels, sharp, strengths = zip(*found.values())
    return _Spots(np.array(centres), list(pixels), np.array(sharp), np.array(strengths))


def _beside(spot: np.ndarray) -> np.ndarray:
    """The pixels around a spot."""
    return cv2.dilate(spot.astype(np.uint8), np.ones((3, 3), np.uint8)) > spot


def _whole_spot(far: np.ndarray, part: np.ndarray) -> np.ndarray | None:
    """The spot, of pixels ``far`` out of those around it, of which the median
    of 5 x 5 pixels showed only a ``part``: it hides the middle of 4 x 4 of
    them. None where there is no more of it, or it is no small spot."""
    _count, parts = cv2.connectedComponents(far.astype(np.uint8), connectivity=8)
    spot = far & (parts == parts[part][0])
    if not spot[part].all() or not np.count_nonzero(part) < np.count_nonzero(spot) <= _LARGEST_SPOT:
        return None
    return spot


def _rays(
    first: _Spots | None, second: _Spots | None, within: float = 1.0, reach: float = 0.0
) -> tuple[list[int], list[int]]:
    """Which spots of two images are none of the sample's: the sharp ones
    that stand still, or that have no counterpart where the others have
    theirs, ``within`` some pixels. The particles of a sample move together.
    A spot as strong in the other image, no more than ``reach`` pixels away,
    goes with one left out: a particle can be sharp in one image only, by
    where it lies on the pixels, and half of it would be left."""
    if first is None or second is None:
        return tuple([] if one is None else np.flatnonzero(one.sharp).tolist() for one in (first, second))
    if not (first.sharp.any() or second.sharp.any()):
        return [], []
    apart = first.centres[:, None] - second.centres[None]
    still = np.hypot(*np.moveaxis(apart, 2, 0)) < 0.5
    moving = ~still.any(axis=1)[:, None] & ~still.any(axis=0)[None]
    kept = np.zeros(len(first.sharp), bool), np.zeros(len(second.sharp), bool)
    ways = apart[moving]
    if len(ways):
        near = cKDTree(ways).query_ball_point(ways, within, return_length=True)
        together = moving & (np.hypot(*np.moveaxis(apart - ways[np.argmax(near)], 2, 0)) <= within)
        there = together.any(axis=1), together.any(axis=0)
        sharp = np.concatenate([first.sharp, second.sharp])
        if min(one.sum() for one in there) >= 2 and 2 * (np.concatenate(there) & sharp).sum() > sharp.sum():
            kept = there
    # (What stands still leaves both images, sharp in both or not.)
    alike = still & (first.sharp[:, None] | second.sharp[None])
    out = first.sharp & ~kept[0] | alike.any(axis=1), second.sharp & ~kept[1] | alike.any(axis=0)
    same = _as_strong(first, second) & (np.hypot(*np.moveaxis(apart, 2, 0)) <= reach)
    same &= ~still.any(axis=1)[:, None] & ~still.any(axis=0)[None]
    return (
        np.flatnonzero(out[0] | (same & out[1][None]).any(axis=1) & ~kept[0]).tolist(),
        np.flatnonzero(out[1] | (same & out[0][:, None]).any(axis=0) & ~kept[1]).tolist(),
    )


def _as_strong(first: _Spots, second: _Spots) -> np.ndarray:
    """Which spots of two images (first, second) stand out about as far."""
    ratio = first.strengths[:, None] / second.strengths[None]
    return (ratio > 0.8) & (ratio < 1.25)


def _reach(shape) -> float:
    """How far (pixels) a particle may have moved from one image to the other."""
    return max(8.0, 0.1 * min(shape))


def _without(image: np.ndarray, spots: _Spots | None, those: list[int]) -> np.ndarray:
    """An image without a value in some of its spots."""
    if not those:
        return image
    left = np.array(image, dtype=np.result_type(image, np.float32))
    left.flat[np.concatenate([spots.pixels[one] for one in those])] = np.nan
    return left


def turned_without_rays(reference: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two images without the cosmic rays of more than three pixels, where one
    may be turned or scaled a little: its particles do not move all alike."""
    first, second = _spots(reference), _spots(moving)
    ours, theirs = _rays(first, second, within=max(1.0, 0.05 * min(np.shape(reference))), reach=_reach(np.shape(reference)))
    return _without(reference, first, ours), _without(moving, second, theirs)


def _left_out(region: "Region", moving: np.ndarray, shift: np.ndarray | None = None) -> tuple:
    """The spots of the reference and of ``moving``, and which of each are
    left out as cosmic rays. With the ``shift`` that the rest of the image
    shows: not those that moved by it, to a pixel. They are the sample's."""
    first, second = region.keep("spots", lambda: (_spots(region.image.values),))[0], _spots(moving)
    ours, theirs = _rays(first, second, reach=_reach(np.shape(moving)))
    if shift is not None and ours and theirs:
        apart = first.centres[ours][:, None] - second.centres[theirs][None] - np.asarray(shift, dtype=float)
        along = _as_strong(first, second)[np.ix_(ours, theirs)] & (np.hypot(*np.moveaxis(apart, 2, 0)) <= 1.0)
        ours = [one for one, stays in zip(ours, along.any(axis=1)) if not stays]
        theirs = [one for one, stays in zip(theirs, along.any(axis=0)) if not stays]
    return first, second, ours, theirs


def _without_rays(region: "Region", moving: np.ndarray, shift: np.ndarray | None = None) -> tuple["Region", np.ndarray]:
    """A region of the reference and the image compared with it, without the
    cosmic rays of more than three pixels (``shift``: :func:`_left_out`): as
    they are, if there are none."""
    image = region.image.values
    first, second, ours, theirs = _left_out(region, moving, shift)
    if ours:
        key = ("without", *ours)
        # Each is as large as the region itself, and particles that are not
        # in every layer make many: the last few stay.
        others = [one for one in list(region.kept) if isinstance(one, tuple) and one[0] == "without" and one != key]
        for one in others[: max(0, len(others) - _KEPT_WITHOUT + 1)]:
            region.kept.pop(one, None)
        region = region.keep(
            key,
            lambda: Region.of(_without(image, first, ours), region.roi, clear_of_surroundings=region.image.dark is not None),
        )
    return region, _without(moving, second, theirs)


def _particle_moved(region: "Region", moving: np.ndarray, shift: np.ndarray | None = None) -> float:
    """How far (pixels) a spot left out as a cosmic ray is from one as strong
    in the other image: the only particle of a sample may look the same. inf
    where there is none (``shift``: :func:`_left_out`)."""
    first, second, ours, theirs = _left_out(region, moving, shift)
    if first is None or second is None:
        return np.inf
    apart = np.hypot(*np.moveaxis(first.centres[ours][:, None] - second.centres[theirs][None], 2, 0))
    still = apart < 0.5
    moved = ~still.any(axis=1)[:, None] & ~still.any(axis=0)[None]
    return float(np.min(apart, initial=np.inf, where=moved & _as_strong(first, second)[np.ix_(ours, theirs)]))


def single_columns(values: np.ndarray) -> np.ndarray:
    """The numbers of the single columns that stand far out of the two beside
    them, in most of their pixels: dead or hot ones of the camera."""
    if min(values.shape) < 8:
        return np.zeros(0, dtype=int)
    some = np.asarray(values[:: max(1, len(values) // 100)], dtype=np.float32)
    some = np.where(np.isfinite(some), some, np.float32(np.nan))
    out = np.zeros(values.shape[1])
    beside = some[:, 1:-1] - 0.5 * (some[:, :-2] + some[:, 2:])
    beside = np.nan_to_num(beside)
    out[1:-1] = np.median(beside, axis=0)
    height = np.abs(out)
    # (Of single counts most medians are 0: more than the noise of a pixel.)
    least = 15 * np.median(height) + 1.5 * np.median(np.abs(beside[:, ::4])) + 1e-3 * np.abs(np.nan_to_num(np.median(some)))
    # Both neighbours stand out the other way, by half as much.
    alone = np.minimum(-np.sign(out[1:-1]) * out[:-2], -np.sign(out[1:-1]) * out[2:]) > 0.35 * height[1:-1]
    found = 1 + np.flatnonzero(alone & (height[1:-1] > least))
    return found if len(found) <= max(2, 0.02 * len(out)) else found[:0]


class _Image:
    """An image whose parts are cut out with what is known of them."""

    def __init__(self, image: np.ndarray, *, clear_of_surroundings: bool = True) -> None:
        self.values = np.asarray(image)
        self.dark = dark_surroundings(self.values) if clear_of_surroundings else None
        self._looked: tuple | None = None  # see _spikes
        self.gain: float | None = None  # for the one region it is compared with, see Region.gain
        self.gain_doubtful = False  # it can be a sharp sample that stands still

    def _spikes(self, y0: int, y1: int, x0: int, x1: int) -> tuple:
        """The single pixels, rows and columns that are the camera's in a
        part, each to index it with; they are looked for once, in a little
        more than the first part asked for."""
        looked = self._looked
        if looked is None or not (looked[0] <= y0 and y1 <= looked[1] and looked[2] <= x0 and x1 <= looked[3]):
            top, left = max(0, y0 - 64), max(0, x0 - 64)
            window = self.values[top:y1 + 64, left:x1 + 64]
            rows, cols = single_spikes(window)
            looked = self._looked = (
                top, top + window.shape[0], left, left + window.shape[1], rows + top, cols + left,
                single_columns(window.T) + top, single_columns(window) + left,
            )
        rows, cols, whole_rows, whole_cols = looked[4:]
        inside = (rows >= y0) & (rows < y1) & (cols >= x0) & (cols < x1)
        whole_rows = whole_rows[(whole_rows >= y0) & (whole_rows < y1)] - y0
        whole_cols = whole_cols[(whole_cols >= x0) & (whole_cols < x1)] - x0
        return (rows[inside] - y0, cols[inside] - x0), whole_rows, (slice(None), whole_cols)

    def field(self, roi: ROI) -> ROI:
        """The part of a region that holds what it shows of a round field of
        view, or has values: the rest only leaves the tiles half empty."""
        x, y, width, height = roi
        seen = np.isfinite(self.values[y:y + height, x:x + width])
        if self.dark is not None:
            seen &= ~in_pixels(self.dark, slice(y, y + height), slice(x, x + width))
        rows, cols = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
        if not len(rows):
            return roi
        inner = (x + int(cols[0]), y + int(rows[0]), int(cols[-1] - cols[0]) + 1, int(rows[-1] - rows[0]) + 1)
        return inner if min(inner[2:]) >= SMALLEST_REGION // 2 else roi

    def part(self, y: int, x: int, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
        """The values around their mean, 0 where there is none, and where
        there is one; the part may reach over the image."""
        ny, nx = self.values.shape
        y0, y1, x0, x1 = max(y, 0), min(y + rows, ny), max(x, 0), min(x + cols, nx)
        values, known = np.zeros((rows, cols), np.float32), np.zeros((rows, cols), bool)
        if y1 <= y0 or x1 <= x0:
            return values, known
        inside = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
        found = np.asarray(self.values[y0:y1, x0:x1])
        there = np.isfinite(found)
        for spikes in self._spikes(y0, y1, x0, x1):
            there[spikes] = False
        if self.dark is not None:
            there &= ~in_pixels(self.dark, slice(y0, y1), slice(x0, x1))
        if there.all():
            values[inside] = found - found.mean(dtype=np.float64)
        elif there.any():
            values[inside] = np.where(there, found - found[there].mean(dtype=np.float64), 0.0)
        known[inside] = there
        return values, known


# Pixels: what is narrower than half of them is a small structure, no domain.
_DOMAIN_WINDOWS = (13, 25)


def _areas(values: np.ndarray, known: np.ndarray, window: int) -> np.ndarray:
    """What an image shows of areas wider than ``window``, magnetic domains
    for instance, with their steps: the median around every pixel, which a
    particle does not change, and which has no less of a step."""
    if not known.any():
        return np.zeros_like(values)
    if not known.all():
        blur = lambda image: cv2.GaussianBlur(image, (0, 0), window / 2, borderType=cv2.BORDER_REFLECT)
        weight = blur(known.astype(np.float32))
        around = blur(np.where(known, values, np.float32(0))) / np.maximum(weight, 1e-6)
        values = np.where(known, values, np.where(weight > 1e-6, around, np.float32(0)))
    low, high = np.percentile(values[known], (0.2, 99.8))
    if not high > low:
        return np.zeros_like(values)
    # (OpenCV knows wide medians of 8 bits only; what these round is even again.)
    levels = np.rint(np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    areas = cv2.GaussianBlur(cv2.medianBlur(levels, window).astype(np.float32), (0, 0), 0.8)
    return (low + (high - low) / 255 * areas).astype(np.float32)


class _WithoutAreas(_Image):
    """An image without its :func:`_areas`: its small structures alone."""

    def __init__(self, image: _Image, window: int) -> None:
        super().__init__(image.values, clear_of_surroundings=False)
        self.dark, self._looked, self.window = image.dark, image._looked, window

    def part(self, y: int, x: int, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
        values, known = super().part(y, x, rows, cols)
        return np.where(known, values - _areas(values, known, self.window), np.float32(0)), known


def _binned(values: np.ndarray, known: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """The means of blocks of ``step`` pixels, and the share with a value."""
    if step == 1:
        return values, known.astype(np.float32)
    rows, cols = values.shape[0] // step, values.shape[1] // step
    size = (cols, rows)
    values, known = values[: rows * step, : cols * step], known[: rows * step, : cols * step]
    share = np.ones((rows, cols), np.float32) if known.all() else cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return cv2.resize(values, size, interpolation=cv2.INTER_AREA) / np.maximum(share, 1e-3), share


def _smoothed(values: np.ndarray, share: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed values, and where they are good: not right beside a gap."""
    if sigma < 0.3:
        return values, share > 0.5
    blur = lambda image: cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    if share.min() == 1:
        return blur(values), np.ones(values.shape, dtype=bool)
    weight = np.maximum(blur(share), 1e-3)
    known = share > 0.5
    good = known & (weight > 0.85 * np.median(weight[known])) if known.any() else known
    means = blur(values * share) / weight
    # Beside a gap the mean is that of a place further from it (by the
    # gradient of the weight, as the smoothing is Gaussian): back by the slope.
    for axis in (0, 1):
        means -= sigma**2 * np.gradient(weight, axis=axis) / weight * np.gradient(means, axis=axis)
    return np.where(good, means, 0.0), good


class _Tiles:
    """A region of rows × cols cut into tiles of about ``side``, and the
    polynomials of ``order`` that each of them loses."""

    def __init__(self, rows: int, cols: int, side: float, order: int) -> None:
        self.down, self.across = max(1, round(rows / side)), max(1, round(cols / side))
        self.rows, self.cols = rows // self.down, cols // self.across
        y, x = (np.linspace(-1.0, 1.0, n) for n in (self.rows, self.cols))
        self.terms = np.stack(
            [np.outer(y**i, x**j).ravel() for i in range(order + 1) for j in range(order + 1 - i)], axis=1
        )
        self.products = (self.terms[:, :, None] * self.terms[:, None, :]).reshape(len(self.terms), -1)
        self.solved = np.linalg.inv(self.terms.T @ self.terms)

    def cut(self, image: np.ndarray) -> np.ndarray:
        """(tiles, pixels) of an image."""
        rows, cols = self.down * self.rows, self.across * self.cols
        parts = image[:rows, :cols].reshape(self.down, self.rows, self.across, self.cols)
        return parts.transpose(0, 2, 1, 3).reshape(self.down * self.across, -1)

    def joined(self, tiles: np.ndarray) -> np.ndarray:
        """The image again."""
        parts = tiles.reshape(self.down, self.across, self.rows, self.cols)
        return parts.transpose(0, 2, 1, 3).reshape(self.down * self.rows, self.across * self.cols)

    def _fits(self, images, known):
        """The polynomials of tiles with gaps, (tiles, terms, images), and
        which tiles have enough pixels."""
        count = known.sum(axis=1)
        terms = self.terms.shape[1]
        matrix = (known.astype(np.float64) @ self.products).reshape(-1, terms, terms)
        matrix += np.eye(terms) * (1e-6 * np.maximum(count, 1))[:, None, None]
        sums = np.stack([one @ self.terms for one in images], axis=2)
        # (A region as a whole may be mostly dark or without values.)
        share = 0.25 if self.down * self.across > 1 else 0.02
        return sums, np.linalg.solve(matrix, sums), count > share * known.shape[1]

    def sums(self, first: np.ndarray, others: np.ndarray, known: np.ndarray | None) -> np.ndarray:
        """Σ ab, Σ a², Σ b² of an image (tiles, pixels) with each of several
        ``others`` (images, tiles, pixels), after every tile has lost its
        polynomial: (images, 3). ``known``: the pixels that count, for each
        of them (None: all)."""
        images = len(others)
        total = np.zeros((images, 3))
        if known is not None:
            gaps = ~known.all(axis=(0, 2))
            there = known[:, gaps].reshape(-1, known.shape[2])
            a = np.broadcast_to(first[gaps], (images, *first[gaps].shape)).reshape(there.shape) * there
            b = others[:, gaps].reshape(there.shape) * there
            sums, fits, enough = self._fits((a, b), there)
            for index, (one, two, i, j) in enumerate(((a, b, 0, 1), (a, a, 0, 0), (b, b, 1, 1))):
                left = np.einsum("ij,ij->i", one, two) - np.einsum("ij,ij->i", fits[:, :, i], sums[:, :, j])
                total[:, index] += (left * enough).reshape(images, -1).sum(axis=1)
            first, others = first[~gaps], others[:, ~gaps]
        if len(first):
            a, b = first @ self.terms, others @ self.terms
            flat, fitted = others.reshape(images, -1), b @ self.solved
            total[:, 0] += flat @ first.ravel() - np.einsum("ltp,tp->l", fitted, a)
            total[:, 1] += np.vdot(first, first) - np.vdot(a @ self.solved, a)
            total[:, 2] += np.einsum("lp,lp->l", flat, flat) - np.einsum("ltp,ltp->l", fitted, b)
        return total

    def rests(self, images, known: np.ndarray | None) -> list[np.ndarray]:
        """The tiles of images without their polynomials."""
        if known is None:
            return [one - (one @ self.terms @ self.solved) @ self.terms.T for one in images]
        images = [one * known for one in images]
        _sums, fits, enough = self._fits(images, known)
        left = known * enough[:, None]
        return [(one - fits[:, :, index] @ self.terms.T) * left for index, one in enumerate(images)]


@dataclass
class Region:
    """A region of the reference; what is worked out of it is kept, and
    serves every image compared with it."""

    image: _Image
    roi: ROI
    kept: dict = field(default_factory=dict)

    @classmethod
    def of(cls, image: np.ndarray, roi: ROI, *, clear_of_surroundings: bool = True) -> "Region":
        found = _Image(image, clear_of_surroundings=clear_of_surroundings)
        x, y, width, height = roi = tuple(int(value) for value in roi)
        if found.dark is not None:
            ny, nx = found.values.shape
            around = slice(max(0, y - 40), min(ny, y + height + 40)), slice(max(0, x - 40), min(nx, x + width + 40))
            if not in_pixels(found.dark, *around).any():
                found.dark = None  # well inside the field
        return cls(found, found.field(roi))

    @property
    def side(self) -> int:
        return min(self.roi[2:])

    @property
    def coarse(self) -> int:
        """Pixels taken as one by :func:`_what_moves`."""
        return 2 if self.image.values.shape[0] >= 1000 and self.side >= 500 else 1

    def keep(self, key, make):
        found = self.kept.get(key)
        if found is None:
            found = self.kept[key] = make()
        return found

    def gain(self, moving: "_Image") -> float:
        """What the gain of the camera's single pixels, the same in both
        images, adds to the mean product of their values in this region (a
        large one: in its middle). 0 when it is not clear."""
        if moving.gain is None:
            x, y, width, height = self.roi
            rows, cols = min(height, 1024), min(width, 1024)
            y, x = y + (height - rows) // 2, x + (width - cols) // 2
            first, known, own = self.keep("pixels", lambda: self._pixels(self.image, y, x, rows, cols))
            second, there, other = self._pixels(moving, y, x, rows, cols)
            pixels = max(np.count_nonzero(known & there), 1)
            common, alone = _spike(first, second), max(own, 0.0) * max(other, 0.0)
            # (Never less than nothing: a sharp sample moved by one pixel
            # matches better beside no shift than there.)
            clear = 5 * np.sqrt(1.5 * alone / pixels) < common
            moving.gain = common / pixels if clear else 0.0
            if clear and common >= 0.7 * np.sqrt(alone):
                # With many counts the camera's pixels are as alike as a sharp
                # sample that stands still (_measured tries both). What a
                # smooth sample leaves there is twice as much or more between
                # pixels twice as far apart; and an image is itself.
                moving.gain_doubtful = _spike(first, second, 2) < 1.5 * common < 1.5 * 0.999 * np.sqrt(alone)
                if not moving.gain_doubtful:
                    moving.gain = 0.0
        return moving.gain

    @staticmethod
    def _pixels(image: "_Image", y: int, x: int, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, float]:
        values, known = image.part(y, x, rows, cols)
        return values, known, _spike(values, values)

    def smoothings(self) -> list[float]:
        return [one for one in SMOOTHINGS if one <= max(1.0, self.side / 20)]

    def step(self, smoothing: float) -> int:
        """Pixels taken as one: smoothed so far they hold no more."""
        if self.side < 200 or smoothing < 3:
            return 1
        return 4 if smoothing >= 5 and self.side >= 1000 else 2

    def tiles(self, side: int, step: int) -> _Tiles:
        rows, cols = self.roi[3] // step, self.roi[2] // step
        whole = side >= self.side
        order = 2 if not whole else 1 if side <= max(self.roi[2:]) else 0
        return self.keep(("tiles", side, step), lambda: _Tiles(rows, cols, 2 * max(rows, cols) if whole else side / step, order))

    def smoothed(self, smoothing: float) -> tuple[np.ndarray, np.ndarray]:
        x, y, width, height = self.roi
        return self.keep(
            ("smoothed", smoothing), lambda: _cut_smoothed(self.image, y, x, height, width, smoothing, self.step(smoothing))
        )


def _cut_smoothed(image: _Image, y: int, x: int, rows: int, cols: int, smoothing: float, step: int):
    """A part of an image, ``step`` pixels taken as one, smoothed over
    ``smoothing`` pixels, with what lies around it."""
    margin = int(np.ceil(4 * smoothing / step))
    values, known = image.part(y - margin * step, x - margin * step, rows + 2 * margin * step, cols + 2 * margin * step)
    values, share = _binned(values, known, step)
    # (A block of pixels has smoothed them already.)
    sigma = np.sqrt(max(smoothing**2 - (step**2 - 1) / 12, 0.0)) / step
    values, good = _smoothed(values, share, sigma)
    inner = (slice(margin, margin + rows // step), slice(margin, margin + cols // step))
    return values[inner].astype(np.float64), good[inner]


def _spike(first: np.ndarray, second: np.ndarray, step: int = 1) -> float:
    """How much more two images match (the sum of their products) at no shift
    than what ``step`` pixels from it and twice as many tell: a smooth
    structure adds nothing to it."""

    def match(dy: int, dx: int) -> float:
        """At a shift and the opposite one."""
        rows, cols = first.shape
        here, there = (slice(dy, rows), slice(dx, cols)), (slice(0, rows - dy), slice(0, cols - dx))
        return sum(float(np.vdot(a, b)) for a, b in ((first[here], second[there]), (first[there], second[here]))) / 2

    return match(0, 0) - (
        2 * (match(step, 0) + match(0, step)) - (match(2 * step, 0) + match(0, 2 * step)) / 2
    ) / 3


def _top(values: np.ndarray) -> np.ndarray:
    """Where a peak lies between the pixels, from the 3 × 3 around it. By
    their logarithms, where it stands out: most peaks are Gaussian."""
    if values.min() > 0.2 * values.max():
        values = np.log(values)
    gradient = 0.5 * np.array([values[2, 1] - values[0, 1], values[1, 2] - values[1, 0]])
    bend = _bend(values)
    if not (bend[0, 0] < 0 and np.linalg.det(bend) > 0):
        return np.zeros(2)
    offset = -np.linalg.solve(bend, gradient)
    # (Shortened as a whole: along a narrow ridge both parts belong together.)
    return offset / max(1.0, np.abs(offset).max())


def _between(image: np.ndarray, y: float, x: float, rows: int, cols: int) -> np.ndarray:
    """The part of an image that begins between its pixels, at (y, x), by
    cubic interpolation (OpenCV's knows 1/32 of a pixel only)."""

    def weights(at: float) -> np.ndarray:
        t = at - np.floor(at)
        return 0.5 * np.array([-t + 2 * t**2 - t**3, 2 - 5 * t**2 + 3 * t**3, t + 4 * t**2 - 3 * t**3, t**3 - t**2])

    top, left = int(np.floor(y)) - 1, int(np.floor(x)) - 1
    part = image[top:top + rows + 3, left:left + cols + 3]
    part = sum(weight * part[at:at + rows] for at, weight in enumerate(weights(y)))
    return sum(weight * part[:, at:at + cols] for at, weight in enumerate(weights(x)))


def _is_ridge(values: np.ndarray) -> bool:
    """Whether 3 × 3 values fall off much faster to two sides than along them."""
    weak, strong = np.linalg.eigvalsh(-_bend(values))
    return strong > 0 and weak < 0.1 * strong


def _bend(values: np.ndarray) -> np.ndarray:
    """The second derivatives in the middle of 3 × 3 values."""
    across = 0.25 * (values[2, 2] - values[2, 0] - values[0, 2] + values[0, 0])
    return np.array([
        [values[2, 1] - 2 * values[1, 1] + values[0, 1], across],
        [across, values[1, 2] - 2 * values[1, 1] + values[1, 0]],
    ])


class _Pair:
    """The region at one smoothing, and the part of the other image that lies
    within reach of it when moved by about ``start``."""

    def __init__(self, region: Region, moving: _Image, smoothing: float, start, sign: int, without=None) -> None:
        self.region, self.moving, self.smoothing, self.sign = region, moving, smoothing, sign
        self.gain = region.gain(moving)
        self.step = step = region.step(smoothing)
        x, y, width, height = region.roi
        self.start = np.rint(start).astype(int)
        self.reach = _REACH // step + 1
        around = self.reach * step
        self.first, self.good = region.smoothed(smoothing)
        if without is not None:
            self.good = self.good & ~without
        self.second, self.second_good = _cut_smoothed(
            moving, y - self.start[0] - around, x - self.start[1] - around, height // step * step + 2 * around,
            width // step * step + 2 * around, smoothing, step,
        )
        self.whole = bool(self.second_good.all())

    def moved(self, lag) -> tuple[slice, slice]:
        """Where the part moved by start + step · lag is."""
        rows, cols = self.first.shape
        y, x = self.reach - int(lag[0]), self.reach - int(lag[1])
        return slice(y, y + rows), slice(x, x + cols)

    def known(self, tiles: _Tiles, lags) -> np.ndarray | None:
        """The pixels that count for all ``lags``, in tiles."""
        good = self.good
        if not self.whole:
            for lag in lags:
                good = good & self.second_good[self.moved(lag)]
        return None if good.all() else tiles.cut(good)

    def match(self, side: int, near, search: bool = True) -> "_Match | None":
        """The best match around the shift ``near`` with tiles of ``side``, or
        the one there (no ``search``)."""
        tiles = self.region.tiles(side, self.step)
        first = tiles.cut(self.first)
        lag = np.rint((np.asarray(near, dtype=float) - self.start) / self.step).astype(int)
        found: dict[tuple[int, int], np.ndarray] = {}

        def sums(lags) -> list[np.ndarray]:
            """Σ ab, Σ a², Σ b² at each of the lags."""
            lags = [(int(at[0]), int(at[1])) for at in lags]
            new = [at for at in lags if at not in found and max(abs(at[0]), abs(at[1])) <= self.reach]
            if new:
                others = np.stack([tiles.cut(self.second[self.moved(at)]) for at in new])
                known = [self.known(tiles, [at]) for at in new]
                if all(one is None for one in known):
                    known = None
                else:
                    known = np.stack([np.ones(first.shape, bool) if one is None else one for one in known])
                products = tiles.sums(first, others, known)
                if self.gain:
                    # Without the camera's pixels, spread by the smoothing.
                    away = np.sum((self.start + self.step * np.array(new)) ** 2, axis=1) / (4 * self.smoothing**2)
                    pixels = first.size if known is None else np.count_nonzero(known, axis=(1, 2))
                    products[:, 0] -= self.gain * pixels * np.exp(-away) / (4 * np.pi * self.smoothing**2)
                found.update(zip(new, products))
            return [found.get(at, np.zeros(3)) for at in lags]

        def around(noise: float, lag: np.ndarray) -> np.ndarray:
            """The correlations at the 3 × 3 shifts, less the second image's
            noise, which is the same at each: with it, shifts at which more
            of a smooth sample lies in the tiles would come out too well."""
            values = [
                self.sign * ab / np.sqrt(aa * max(bb - noise, 1e-3 * bb)) if aa > 0 and bb > 0 else -1.0
                for ab, aa, bb in sums([lag + (i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
            ]
            return np.array(values).reshape(3, 3)

        for corrected in (False, True):
            for _step in range(4 * self.reach):
                noise = 0.0
                if corrected:
                    [(ab, aa, bb)] = sums([lag])
                    if not (aa > 0 and bb > 0):
                        return None
                    # What the best match, between the pixels, still lacks.
                    values = around(0.0, lag)
                    slopes = 0.5 * np.array([values[2, 1] - values[0, 1], values[1, 2] - values[1, 0]])
                    noise = bb * (1.0 - np.clip(values[1, 1] + 0.5 * slopes @ _top(values), 0.0, 1.0))
                values = around(noise, lag)
                best = np.unravel_index(int(np.argmax(values)), (3, 3))
                if values[1, 1] >= values[best] or not search:
                    break
                lag = lag + np.array(best) - 1
                if np.abs(lag).max() >= self.reach:
                    return None
        offset = None
        if search and _is_ridge(values):
            top = self._climbed(tiles, lag + _top(values))
            if top is not None:
                lag = np.rint(top).astype(int)
                offset, values = top - lag, around(noise, lag)
        [(ab, aa, bb)] = sums([lag])
        if not (aa > 0 and bb > 0):
            return None
        score = self.sign * ab / np.sqrt(aa * bb)
        if not score > 0:
            return None
        return _Match(self, tiles, side, lag, values * score / values[1, 1], score, offset)

    def _climbed(self, tiles: _Tiles, lag: np.ndarray) -> np.ndarray | None:
        """The place of the best match on a ridge (stripe domains, a long
        edge). The pixels beside it tell little of where along the ridge the
        top is: the first image is fitted by the second one between its
        pixels, and by its slopes, step by step. None where it leads away."""
        rows, cols = self.first.shape
        padded, known, start = np.pad(self.first, 8, mode="edge"), self.known(tiles, [np.rint(lag)]), lag
        whole = np.rint(lag)
        for _round in range(20):
            # Each goes half of the way: what lies between pixels is a little
            # smoother than what lies on them, now in both.
            half = 0.5 * (lag - whole)
            first = _between(padded, *(8 + half), rows, cols)
            moved = _between(self.second, *(self.reach - lag + half), rows, cols)
            images = tiles.rests([tiles.cut(first), tiles.cut(moved), *(tiles.cut(-np.gradient(moved, axis=axis)) for axis in (0, 1))], known)
            one, *others = [image.ravel() for image in images]
            products = np.array([[a @ b for b in others] for a in others])
            fit = np.linalg.lstsq(products, np.array([a @ one for a in others]), rcond=1e-9)[0]
            if not (np.all(np.isfinite(fit)) and self.sign * fit[0] > 0):
                return None
            change = fit[1:] / fit[0]
            change /= max(1.0, np.abs(change).max() / 2)
            lag = lag + change
            if np.abs(lag - start).max() > 8 or np.abs(lag).max() > self.reach - 2:
                return None
            if np.abs(change).max() < 0.005:
                if np.abs(lag - whole).max() <= 0.75:
                    return lag
                whole = np.rint(lag)
        return None


class _Match:
    """Two images at the shift that matches them best."""

    def __init__(self, pair: _Pair, tiles: _Tiles, side: int, lag: np.ndarray, values: np.ndarray, score: float, offset) -> None:
        self.pair, self.tiles, self.side, self.lag, self.values, self.score = pair, tiles, side, lag, values, score
        self.offset = _top(values) if offset is None else offset
        # How much longer than wide the peak is, of a ridge; else 1.
        weak, strong = np.linalg.eigvalsh(-_bend(values))
        self.ridge = float(np.sqrt(strong / max(weak, 1e-3 * strong))) if _is_ridge(values) else 1.0
        self.shift = pair.start + pair.step * (lag + self.offset)

    @cached_property
    def _compared(self):
        """The first image, what the second lacks of it, and the slopes of
        the second along both shifts."""
        steps = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
        known = self.pair.known(self.tiles, [self.lag + one for one in steps])
        first = self.tiles.cut(self.pair.first)
        rests = [
            self.tiles.rests((first, self.tiles.cut(self.pair.second[self.pair.moved(self.lag + one)])), known) for one in steps
        ]
        slopes = [0.5 * (rests[1][1] - rests[2][1]), 0.5 * (rests[3][1] - rests[4][1])]
        second = self.pair.sign * (rests[0][1] + self.offset[0] * slopes[0] + self.offset[1] * slopes[1])
        size = max(np.linalg.norm(second), 1e-300)
        first = rests[0][0] / max(np.linalg.norm(rests[0][0]), 1e-300)
        return first, first - second / size, [self.pair.sign * slope / size for slope in slopes], known

    @cached_property
    def error(self) -> float:
        """One standard deviation of the shift in pixels: how much the best
        match would move if single blocks were left out."""
        bend = -_bend(self.values)
        if not (bend[0, 0] > 0 and np.linalg.det(bend) > 0):
            return np.inf
        first, rest, slopes, _known = self._compared
        pulls = [self.tiles.joined(rest * slope) for slope in slopes]
        if self.pair.smoothing < 3:
            # Much noise is left. That of an image with its own slopes comes
            # to nothing in the end, but not in single blocks: without it.
            own = self.tiles.cut(self.pair.first)
            size = np.vdot(first, own) / max(np.vdot(first, first), 1e-300)  # (as first is scaled)
            both = self.tiles.joined(2 * first - rest)
            both -= cv2.GaussianBlur(both, (0, 0), 2 * self.pair.smoothing)
            both *= self.tiles.joined(rest)
            for axis, slope in enumerate(slopes):
                other = self.tiles.cut(-np.gradient(self.pair.first, axis=axis)) / (size or 1.0)
                pulls[axis] = 0.5 * self.tiles.joined(rest * (slope + other)) + 0.25 * np.gradient(both, axis=axis)
        rows, cols = pulls[0].shape
        side = max(4, min(_BLOCK // self.pair.step, min(rows, cols) // 4))
        down, across = rows // side, cols // side
        blocks = np.stack([
            one[: down * side, : across * side].reshape(down, side, across, side).sum(axis=(1, 3)).ravel() for one in pulls
        ])
        inverse = np.linalg.inv(bend)
        spread = inverse @ (blocks @ blocks.T) @ inverse
        count = blocks.shape[1]
        # The mean of both directions; of a ridge, along it.
        of_both = np.linalg.eigvalsh(spread)[-1] if self.ridge > 1 else np.trace(spread) / 2
        return float(self.pair.step * np.sqrt(of_both * count / max(count - 3, 1)))

    def _chance(self) -> float:
        """The correlation that noise alone hardly reaches here."""
        first, _rest, _slopes, known = self._compared
        pixels = self.pair.step**2 * (first.size if known is None else np.count_nonzero(known))
        return _by_chance(self.pair.smoothing, pixels, self.tiles.terms.shape[1] * len(first))

    def certain(self) -> bool:
        """Whether noise alone would hardly match so well."""
        return bool(np.isfinite(self.error)) and self.score > self._chance()

    def along_both(self) -> bool:
        """Whether the slopes of the two images match in every direction. A
        straight edge, or stripes, match at every shift along them, where
        only the noise has slopes."""
        _first, _rest, slopes, known = self._compared
        one = self.tiles.rests([self.tiles.cut(-np.gradient(self.pair.first, axis=axis)) for axis in (0, 1)], known)
        there = [np.stack([image.ravel() for image in images]) for images in (one, slopes)]
        own, other, both = (a @ b.T for a, b in ((there[0], there[0]), (there[1], there[1]), there))
        angles = np.arange(0.0, np.pi, np.pi / 720)  # (a little aside, an edge shows itself)
        along = np.stack([np.cos(angles), np.sin(angles)])
        own, other, both = (np.einsum("ia,ij,ja->a", along, matrix, along) for matrix in (own, other, both))
        return float(np.min(both / np.sqrt(np.maximum(own * other, 1e-300)))) > 0.5 * self._chance()

    def _falls_off(self) -> float:
        """How fast the correlation falls off beside this match, 1 for a
        pattern of single pixels: only as its smoothing."""
        alone = self.score * self.pair.step**2 / (2 * self.pair.smoothing**2)
        return -float(np.trace(_bend(self.values))) / 2 / alone

    @cached_property
    def of_single_pixels(self) -> bool:
        """Whether this may be the gain of the camera's pixels: a weak match
        at no shift of a pattern that hardly extends over two of them."""
        if self.score > 0.9 or np.linalg.norm(self.shift) > 3 * self.error + 0.03 or self._falls_off() < 0.7:
            return False
        pair = self.pair
        finest = _Pair(pair.region, pair.moving, SMOOTHINGS[-1], self.shift, pair.sign).match(self.side, self.shift)
        return finest is None or finest._falls_off() > 0.45

    def standing_still(self) -> np.ndarray | None:
        """The pixels that do not fit here, but at no shift: dirt on the
        detector, a hot pixel, a rim. None without any (or with so many that
        it can be the sample itself)."""
        first, rest, slopes, known = self._compared
        there = np.ones(first.shape, bool) if known is None else known
        if not there.any():
            return None
        usual = 1.4826 * np.median(np.abs(rest[there]))
        limit = 5 * usual + self.pair.step**-1 * np.hypot(*slopes) + 0.02 * np.sqrt(np.mean(first[there] ** 2))
        bad = np.abs(rest) > limit
        if bad.sum() < 2e-4 * there.sum():
            return None
        still = _Pair(self.pair.region, self.pair.moving, self.pair.smoothing, (0.0, 0.0), self.pair.sign)
        lag = [(0, 0)]
        one, two = self.tiles.rests(
            (self.tiles.cut(still.first), self.tiles.cut(still.second[still.moved(lag[0])])), still.known(self.tiles, lag)
        )
        sizes = [max(float(np.linalg.norm(image)), 1e-300) for image in (one, two)]
        apart = self.tiles.joined(np.abs(one / sizes[0] - self.pair.sign * two / sizes[1]))
        # The dirt of either image: its place in the second is moved with it.
        shift = np.rint(self.shift / self.pair.step)
        moved = cv2.warpAffine(
            apart, np.array([[1.0, 0.0, shift[1]], [0.0, 1.0, shift[0]]]), apart.shape[::-1],
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=np.inf,
        )
        bad = self.tiles.joined(bad) & (np.minimum(apart, moved) < 0.5 * self.tiles.joined(np.abs(rest)))
        if not 2e-4 < bad.sum() / there.sum() < 0.2:
            return None
        found = np.zeros(self.pair.first.shape, np.uint8)
        found[: bad.shape[0], : bad.shape[1]] = bad
        return cv2.dilate(found, np.ones((3, 3), np.uint8) if self.pair.step > 1 else np.ones((5, 5), np.uint8)) > 0


def structure(image: np.ndarray, roi: ROI, smoothing: float, background: float | None) -> tuple[np.ndarray, np.ndarray]:
    """A region of ``image`` smoothed over ``smoothing`` pixels less what is
    smoother than ``background`` (None: less its mean), and where it has
    values: the structure of the sample, for methods that look at images. 0
    where there are none and in dark surroundings."""
    x, y, width, height = (int(value) for value in roi)
    margin = int(np.ceil(3 * (background or smoothing)))
    ny, nx = np.shape(image)
    y0, x0 = max(0, y - margin), max(0, x - margin)
    values, known = _Image(image).part(y0, x0, min(ny, y + height + margin) - y0, min(nx, x + width + margin) - x0)
    smooth = _mean_around(values, known, smoothing) if smoothing > 0.3 else values
    rest = smooth - _mean_around(values, known, background) if background else smooth
    inner = (slice(y - y0, y - y0 + height), slice(x - x0, x - x0 + width))
    rest, known = rest[inner], known[inner]
    if known.any():
        rest = rest - rest[known].mean()
    return np.where(known, rest, 0.0).astype(np.float32), known


def _mean_around(values: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """The Gaussian mean of the ``known`` values around every pixel."""
    weights = known.astype(np.float32)
    rows, cols = values.shape
    step = max(1, int(sigma / 4))
    if step > 1:  # smooth enough to be worked out of fewer pixels
        size = (max(1, cols // step), max(1, rows // step))
        values, weights = (cv2.resize(one, size, interpolation=cv2.INTER_AREA) for one in (values, weights))
    means = cv2.GaussianBlur(values, (0, 0), sigma / step, borderType=cv2.BORDER_CONSTANT) / np.maximum(
        cv2.GaussianBlur(weights, (0, 0), sigma / step, borderType=cv2.BORDER_CONSTANT), 1e-3
    )
    return cv2.resize(means, (cols, rows), interpolation=cv2.INTER_LINEAR) if step > 1 else means


def refined_transform(
    reference: np.ndarray, moving: np.ndarray, roi: ROI, matrix: np.ndarray, *,
    rotation: bool, affine: bool, tile: int | None = None,
) -> tuple[np.ndarray, float] | None:
    """A transform (as apply_warp takes it) that nearly puts ``moving`` onto
    the region of ``reference``, made exact: the reference is fitted by the
    moved image, times a contrast, and a smooth background that stands still
    (a polynomial, in the whole region or in each ``tile``), all at once, by
    Gauss-Newton steps. With it the correlation it reaches; None where the
    steps lead away, or to no match."""
    x, y, width, height = (int(value) for value in roi)
    side = min(width, height)
    step = max(1, side // 400)
    smoothing = min(max(2.0, step), side / 60)
    first, good = (one[::step, ::step] for one in structure(reference, roi, smoothing, None))
    second, second_good = structure(moving, roi, smoothing, None)
    second_good = second_good.astype(np.float32)
    rows, cols = first.shape
    whole = tile is None or tile >= side
    tiles = _Tiles(rows, cols, 2 * max(rows, cols) if whole else tile / step, 2)
    first = tiles.cut(first.astype(np.float64))
    # Around the middle of the region, in units of half its size.
    unit = 0.5 * max(width, height)
    middle = np.eye(3)
    middle[:2, 2] = 0.5 * (width - 1), 0.5 * (height - 1)
    away = np.linalg.inv(middle)
    down, across = (np.arange(n) * step for n in (rows, cols))
    v, u = np.meshgrid((down - middle[1, 2]) / unit, (across - middle[0, 2]) / unit, indexing="ij")
    corner = np.eye(3)
    corner[:2, 2] = x, y
    matrix = np.linalg.inv(corner) @ np.asarray(matrix, dtype=np.float64) @ corner
    options = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for _round in range(15):
        taken = (matrix @ np.diag([step, step, 1.0]))[:2]
        moved = cv2.warpAffine(second, taken, (cols, rows), flags=options, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        known = good & (cv2.warpAffine(second_good, taken, (cols, rows), flags=options, borderMode=cv2.BORDER_CONSTANT) > 0.999)
        known[[0, -1]] = known[:, [0, -1]] = False
        down, across = np.gradient(moved, step)
        if affine:
            slopes = [across * u, across * v, down * u, down * v]
        else:
            slopes = [down * u - across * v] if rotation else []
        images = [first, *(tiles.cut(one) for one in (*slopes, across, down, moved))]
        found = np.stack([one.ravel() for one in tiles.rests(images, tiles.cut(known))])
        sizes = np.maximum(np.linalg.norm(found, axis=1), 1e-300)
        found /= sizes[:, None]
        products = found @ found.T
        fit = np.linalg.lstsq(products[1:, 1:], products[1:, 0], rcond=1e-12)[0] / sizes[1:]
        if not np.all(np.isfinite(fit)) or not fit[-1]:
            return None
        change = fit[:-1] / fit[-1]
        linear = np.eye(3)
        turns = change[:-2] / unit
        if affine:
            linear[:2, :2] += turns.reshape(2, 2)
        elif rotation:
            cos, sin = np.cos(turns[0]), np.sin(turns[0])
            linear[:2, :2] = [[cos, -sin], [sin, cos]]
        linear[:2, 2] = change[-2:]
        matrix = matrix @ middle @ linear @ away
        size = float(np.abs(change).sum())  # pixels, at the edge of the region
        if size < 0.01:  # (OpenCV samples to 1/32 of a pixel)
            break
        if size > 20:
            return None
    score = float(products[-1, 0])
    if size > 0.1 or not score > _by_chance(smoothing, width * height, tiles.terms.shape[1] * len(first)):
        return None
    return (corner @ matrix @ np.linalg.inv(corner)).astype(np.float32), score


def _by_chance(smoothing: float, pixels: int, fitted: int) -> float:
    """The correlation that noise alone hardly reaches in so many pixels, of
    which each stands for its neighbours, after ``fitted`` values were taken
    from it."""
    free = pixels / (4 * np.pi * max(smoothing, 0.5) ** 2) - fitted - 3
    return float(np.tanh(_SIGNIFICANT / np.sqrt(max(free, 1.0))))


def _bands(region: Region, image: _Image):
    """A region coarsely binned, twice: without what is smoother than a few
    tens of pixels, and with more of it."""
    x, y, width, height = region.roi
    side = region.side
    step = min(8, max(1, int(np.ceil(side / 170))))
    values, known = image.part(y, x, height // step * step, width // step * step)
    values, share = _binned(values, known, step)
    known = share > 0.5
    if known.any():
        # The light first, by a fit: what a blur leaves of it at the border
        # of the region stands still.
        whole = _Tiles(*values.shape, 2 * max(values.shape), 4 if side >= 200 else 2)
        values = whole.joined(*whole.rests([whole.cut(values.astype(np.float64))], whole.cut(known)))
    fine = min(3.0, side / 50) / step
    weights = share * known
    blur = lambda sigma: cv2.GaussianBlur(values * weights, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT) / np.maximum(
        cv2.GaussianBlur(weights, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT), 1e-3
    )
    smooth = blur(fine) if fine > 0.3 else values
    wide = (20.0, 60.0) if side >= 200 else (max(4.0, side / 8), None)
    found = []
    for one in wide:
        rest = smooth - (blur(one / step) if one else 0.0)
        mean = rest[known].mean(dtype=np.float64) if known.any() else 0.0
        found.append(np.where(known, rest - mean, 0.0).astype(np.float64))
    return found, known, step


# The contrast of a layer counts as inverted when the negative correlation is
# this many times the positive one (stripes match nearly as well half a period
# off, inverted).
_INVERTED = 1.3


def _first_estimates(region: Region, moving: _Image, by_phase: bool) -> list[tuple[np.ndarray, int]]:
    """Shifts at which the two images may match, the likeliest first, each
    with -1 where the second one's contrast is inverted, else 1."""
    first, known, step = region.keep("bands", lambda: _bands(region, region.image))
    second, moving_known, _step = _bands(region, moving)
    if not known.any() or not moving_known.any():
        raise NotMeasured("Alignment region contains no finite pixels")
    wide = max(2, 8 // step)
    found = []
    for band, (one, two) in enumerate(zip(first, second)):
        if by_phase:
            surface = np.fft.fftshift(phase_surface(one, two))
        else:
            prepared = region.keep(("spectrum", band), lambda: prepared_correlation(one, known))
            surface = correlation_surface(prepared, two, moving_known)
            surface = np.where(np.isfinite(surface), surface, 0.0)
            # Where little of them overlaps, two images match well by chance.
            surface = surface * np.sqrt(np.outer(*(1 - np.abs(np.arange(1 - n, n)) / n for n in one.shape)))
        lags = [np.arange(n) - n // 2 for n in surface.shape]

        def shift(at) -> np.ndarray:
            return step * np.array([lags[0][at[0]], lags[1][at[1]]], dtype=float)

        sign = -1 if -surface.min() > _INVERTED * surface.max() else 1
        heights = sign * surface
        # Of peaks as high as each other (a grating, stripe domains) the
        # nearest is the drift: it counts, too.
        high = heights >= np.maximum(0.6 * heights.max(), cv2.dilate(heights, np.ones((3, 3), np.uint8)))
        distances = np.where(high, np.hypot(lags[0][:, None], lags[1][None, :]), np.inf)
        nearest = np.unravel_index(int(np.argmin(distances)), heights.shape)
        tops = []
        for _peak in range(2):
            y, x = np.unravel_index(int(np.argmax(heights)), heights.shape)
            tops.append((y, x))
            heights[max(0, y - wide):y + wide + 1, max(0, x - wide):x + wide + 1] = 0.0
        if np.abs(np.subtract(nearest, tops[0])).max() > wide:
            tops.insert(1, nearest)
        found.append([(shift(at), sign) for at in tops])
    return [peaks[rank] for rank in range(3) for peaks in found if rank < len(peaks)]


def measure_shift(
    region: Region, moving: np.ndarray, *, by_phase: bool = False, thorough: bool = True, domains: bool = True
) -> Measured:
    """How to move ``moving`` onto the region of the reference. ``by_phase``:
    the first estimate by phase correlation; not ``thorough``: a structure
    finer than the strictest smoothing leaves is not looked for (there are
    other regions), nor something as strong that stands still; not
    ``domains``: nor whether one of the images shows some that the other does
    not (:func:`_by_small_structures`).
    Raises NotMeasured where nothing can be trusted."""
    moving = np.asarray(moving)
    clear, other = _without_rays(region, moving)
    if clear is region and other is moving:
        return _shift_measured(region, moving, by_phase, thorough, domains)
    try:
        found = _shift_measured(clear, other, by_phase, thorough, domains)
        if len(_left_out(region, moving, found.shift)[2]) < len(_left_out(region, moving)[2]):
            # A spot that moved as the rest of the image did is no ray: with
            # it, the shift is the better known.
            return _shift_measured(*_without_rays(region, moving, found.shift), by_phase, thorough, domains)
        moved = _particle_moved(region, moving) if np.linalg.norm(found.shift) < 0.5 else np.inf
        if moved <= max(8.0, 0.1 * min(moving.shape)):
            # What stands still may be the camera's, the spot the sample.
            raise NotMeasured("Only a spot like a cosmic ray moves.")
        if np.isfinite(moved):  # so far, two rays are likelier
            found.error, found.maybe_drawn = max(found.error, 1.01 * UNCERTAIN), True
        return found
    except ValueError:
        # Nothing else to see: a ray, or the one sharp particle there is.
        found = _shift_measured(region, moving, by_phase, thorough, domains)
        found.error, found.maybe_drawn = max(found.error, 1.01 * UNCERTAIN), True
        return found


def _shift_measured(region: Region, moving: np.ndarray, by_phase: bool, thorough: bool, domains: bool) -> Measured:
    round_field = region.image.dark is not None
    other = _Image(moving, clear_of_surroundings=round_field)
    if not round_field:
        return _measured(region, other, by_phase, thorough, domains)
    # The rim of a round field of view stands still, that of a bright sample
    # on dark ground moves with it: without the rim, if that is enough.
    found = with_rim = None
    try:
        found = _measured(region, other, by_phase, thorough, domains)
        if found.error < 0.05 or found.error < 0.15 and not _rim_moves(region.image, moving, found.shift):
            return found
    except ValueError:
        pass
    plain = region.keep("plain", lambda: Region.of(region.image.values, region.roi, clear_of_surroundings=False))
    try:
        with_rim = _measured(plain, _Image(moving, clear_of_surroundings=False), by_phase, thorough, domains)
    except ValueError:
        if found is None:
            raise
    if with_rim is not None and _rim_moves(region.image, moving, with_rim.shift):
        return with_rim if found is None or with_rim.error < found.error else found
    if found is None:
        raise NotMeasured("Nothing but the rim of the field of view matches, and it stands still.")
    return found


def is_field_of_view(image: np.ndarray, others) -> bool:
    """Whether the dark surroundings of ``image`` are those of a field of
    view: the rim does not move with the sample in the ``others``, as that of
    a bright sample on dark ground does."""
    region = Region.of(image, (0, 0, image.shape[1], image.shape[0]), clear_of_surroundings=False)
    with_dark = _Image(image)
    if with_dark.dark is None:
        return False
    moves = []
    for other in others:
        try:
            moves.append(_rim_moves(with_dark, other, _measured(region, _Image(other, clear_of_surroundings=False), False, True, False).shift))
        except ValueError:
            continue
    return 2 * sum(moves) <= len(moves)


def _rim_moves(image: _Image, moving: np.ndarray, shift: np.ndarray) -> bool:
    """Whether the rim of the dark surroundings is clearly nearer to that of
    the ``moving`` image after a ``shift`` than without."""
    mask, step = image.dark
    if np.linalg.norm(shift) < 0.3:
        return False
    rows, cols = mask.shape
    share = cv2.blur(mask.astype(np.float32), (9, 9), borderType=cv2.BORDER_REFLECT)
    small = []
    for values in (image.values, moving):
        values = np.asarray(values[:: max(1, step // 3), :: max(1, step // 3)], dtype=np.float32)
        known = np.isfinite(values)
        if not known.all():
            values = np.where(known, values, np.float32(np.median(values[known])) if known.any() else np.float32(0))
        small.append(cv2.resize(values, (cols, rows), interpolation=cv2.INTER_AREA))
    first, second = small
    y, x = shift[0] * rows / np.shape(moving)[0], shift[1] * cols / np.shape(moving)[1]
    moved = cv2.warpAffine(second, np.array([[1.0, 0.0, x], [0.0, 1.0, y]]), (cols, rows), borderMode=cv2.BORDER_REPLICATE)
    rim = (share > 0) & (share < 1)

    def apart(one: np.ndarray) -> float:
        """What is left of the rim after a fit of the brightness."""
        a, b = first[rim] - first[rim].mean(), one[rim] - one[rim].mean()
        return float(np.sum((a - b * (a @ b) / max(float(b @ b), 1e-300)) ** 2))

    return bool(rim.any()) and apart(moved) < 0.6 * apart(second)


def _measured(region: Region, moving: _Image, by_phase: bool, thorough: bool, domains: bool) -> Measured:
    try:
        found = _matched(region, moving, by_phase, thorough)
    except NotMeasured:
        if not moving.gain_doubtful:
            raise
        # The pixels are the sample's, then, which stands still. It can be the
        # camera, too.
        moving.gain, moving.gain_doubtful = 0.0, False
        found = _matched(region, moving, by_phase, thorough)
        if np.linalg.norm(found.shift) > 0.1 + 2 * found.error:
            raise
        found.error, found.maybe_drawn = max(found.error, 1.01 * UNCERTAIN), True
    if domains:
        found = _by_small_structures(region, moving, found)
    if thorough and found.score > 0 and not found.ridge:
        moves, clear = _what_moves(region, moving, found.shift)
        apart = 0.0 if moves is None else np.linalg.norm(moves - found.shift)
        if clear and apart > max(0.8, 4 * found.error):  # (it is less exact itself)
            found.shift, found.error, found.beside_still = moves, max(found.error, 0.5), True
        elif apart > 1.0:
            found.error, found.maybe_drawn = max(found.error, 1.01 * UNCERTAIN), True
    return found


def _other_areas(region: Region, moving: _Image, found: Measured) -> bool:
    """Whether the two images, one put onto the other, differ in their wide
    areas by about as much as they show of anything: domains, bright and dark
    at one energy, that the other does not show."""
    x, y, width, height = region.roi
    dy, dx = np.rint(found.shift).astype(int)
    side = min(found.tile, TILES[0])  # (the light is even in so small ones)
    tiles, window = region.tiles(side, 1), _DOMAIN_WINDOWS[-1]

    def parts(image: _Image, y: int, x: int) -> tuple:
        values, known = image.part(y, x, height, width)
        areas = _areas(values, known, window)
        small = cv2.GaussianBlur(np.where(known, values - areas, np.float32(0)), (0, 0), 1.0)
        return tiles.cut(areas), tiles.cut(small), tiles.cut(known)

    first, _small, known = region.keep(("areas", side), lambda: parts(region.image, y, x))
    second, small, there = parts(moving, y - dy, x - dx)
    known = known & there
    first, second, small = tiles.rests((first, second, small), None if known.all() else known)
    size = np.vdot(first, first)
    rest = second - (np.vdot(first, second) / size * first if size > 0 else 0)
    # (What a wide median leaves of the noise is 0.18 to 0.25 of ``small``.)
    own = np.vdot(rest, rest)
    return bool(own > 0.25**2 * np.vdot(small, small) and own > 0.35**2 * np.vdot(second, second))


def _drawn_to_the_camera(region: Region, moving: _Image, found: Measured, before: np.ndarray) -> bool:
    """Whether the shift ``found`` is nearer to none than the one ``before``
    because the camera's pattern matches there, too: at no shift the images
    match better than the sample does when it is moved so far."""
    size, still = np.linalg.norm(before), np.linalg.norm(found.shift)
    if size == 0 or size - found.shift @ before / size < 0.3:
        return False
    if still < 0.5 or still > 6:  # (so far from there the two matches are apart)
        return still < 0.5 < size - still
    pairs = [_Pair(region, image, 2.0, (0.0, 0.0), 1) for image in (moving, region.image)]
    first, (rows, cols) = pairs[0].first, pairs[0].first.shape

    def alike(pair: _Pair, shift) -> float:
        other = _between(pair.second, *(pair.reach - np.asarray(shift, dtype=float)), rows, cols)
        return float(np.vdot(first, other) / max(np.linalg.norm(first) * np.linalg.norm(other), 1e-300))

    there = alike(pairs[0], found.shift)
    return alike(pairs[0], (0.0, 0.0)) / (there or 1e-300) > alike(pairs[1], -found.shift) + 0.1


def _by_small_structures(region: Region, moving: _Image, found: Measured) -> Measured:
    """What was ``found``, or the shift of the small structures alone where
    that is the better known one. Domains that only one of the images shows
    are no noise, whose mean is nothing: beside them the match of the
    particles that both show was drawn some tenths of a pixel to more than
    one along the contrast of the domains. Not those that are far from there,
    or stand still, as they can be the camera's: then the shift is told to be
    less certain."""
    if found.ridge or found.error > UNCERTAIN:
        return found
    # (In a small region the border of a domain can look like a slope of the
    # light: the small structures have to be much the better there.)
    shown = _other_areas(region, moving, found)
    if not shown and not (region.side < TILES[1] and found.error > 0.12):
        return found
    best, doubt, agreed = found, 0.0, np.inf
    # (Domains of the other helicity are inverted, the particles are not.)
    sign = 1 if found.score > 0 else -1
    for window in _DOMAIN_WINDOWS:
        # (With less smoothing the camera's pattern would count, too.)
        smoothings = [one for one in region.smoothings() if 2 <= one <= window / 6]
        if not smoothings:
            break
        image = _WithoutAreas(moving, window)
        alone = region.keep(("alone", window), lambda: Region(_WithoutAreas(region.image, window), region.roi))
        try:
            other = _measured_from(alone, image, smoothings, [(found.shift, sign), (found.shift, -sign)])
        except NotMeasured:
            continue
        apart = np.linalg.norm(other.shift - found.shift)
        if apart > 2.0 or _drawn_to_the_camera(alone, image, other, found.shift):
            if best is found and other.error < found.error:
                doubt = max(doubt, apart / 2)
            continue
        clear = apart > 2 * np.hypot(other.error, found.error)
        enough = (0.7 if shown else 0.5) * found.error
        if not clear:
            agreed = min(agreed, other.error)
        elif shown and other.error < agreed:  # (domains draw the shift by more than its error)
            # (Not where smaller structures, better known, gave the same shift.)
            enough = max(found.error, min(3 * found.error, 0.25))
        if other.error < (enough if best is found else 0.7 * best.error):
            best = other
        if best is not found and best.error < 0.15:
            break
    if best is found:
        found.error = max(found.error, doubt)  # one of the two is wrong
    return best


def pulled(region: Region, moving: np.ndarray, shift: np.ndarray, error: float) -> bool:
    """Whether a ``shift`` measured in parts of the image seems drawn to what
    stands still in all of it, or may leave out its only particle."""
    if np.isfinite(_particle_moved(region, np.asarray(moving), shift)):
        return True
    region, moving = _without_rays(region, np.asarray(moving), shift)
    moves, _clear = _what_moves(region, _Image(moving, clear_of_surroundings=region.image.dark is not None), shift)
    return moves is not None and np.linalg.norm(moves - shift) > max(0.8, 4 * error)


_FAR = 32  # pixels: the largest shifts at which _what_moves looks


def _what_moves(region: Region, moving: _Image, shift: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """The shift of the sample where something as strong as it stands still (a
    pattern or scratches on the detector, fringes of the light), if it seems
    another than ``shift``, and whether it clearly is."""
    found = _against_what_stands_still(region, moving, shift)
    if found is None or min(one[3] for one in found) < 0.005:
        return None, False
    # (Set by 4400 pairs of layers of 100 made-up kinds.)
    lacks, better = max(one[1] for one in found), [one[2] for one in found]
    if lacks > (0.1 if min(better) > 5 else 0.05) or min(better) < 1.9 or max(better) < 2.7:
        return None, False
    moves = _of_both_sizes(found)
    if np.linalg.norm(found[0][0] - found[1][0]) >= region.coarse or lacks >= 0.03:
        return moves, False
    # A few large structures can look like that by chance: not in each half.
    x, y, width, height = region.roi
    if min(width, height) < 192:
        return moves, False
    for half in (
        (x, y, width // 2, height), (x + width // 2, y, width // 2, height),
        (x, y, width, height // 2), (x, y + height // 2, width, height // 2),
    ):
        part = _against_what_stands_still(region.keep(("half", half), lambda: Region(region.image, half)), moving, shift)
        if part is None or np.linalg.norm(_of_both_sizes(part) - moves) > 1.5 * region.coarse:
            return moves, False
    return moves, True


def _of_both_sizes(found: list) -> np.ndarray:
    return np.average([one[0] for one in found], axis=0, weights=[1 / one[1] for one in found])


def _against_what_stands_still(region: Region, moving: _Image, shift: np.ndarray) -> list | None:
    """For each of two sizes of structure the shift of what moves, with what
    :func:`_middle_of_odd` says of it, and how much of the structure
    ``shift`` leaves unexplained (0 to 1).

    With the sample S and the still pattern P, the images are S + P and S
    moved by d + P. The first one's match with itself less that with the
    second is Y(t) = C(t) - C(t - d), C the autocorrelation of S alone: P is
    gone. Y is odd around d / 2, whatever C is, so its convolution with itself
    is lowest at d. (Noise and light that changes add to Y, and then it is
    not odd enough to say anything.)"""
    step = region.coarse
    if np.linalg.norm(shift) > 0.7 * _FAR * step:
        return None
    x, y, width, height = (value // step for value in region.roi)
    # (Small parts find their place beside dark surroundings.)
    side = min(256 if region.image.dark is None else 128, width, height)
    if side < 2 * _FAR:
        return None
    corners = [
        (step * (y + int(top)), step * (x + int(left)))
        for top in np.linspace(0, height - side, min(4, -(-height // side)))
        for left in np.linspace(0, width - side, min(4, -(-width // side)))
    ]
    level = region.keep("level", lambda: _level(region.image, region.roi))
    other = _level(moving, region.roi)
    scale = level / other if level and other else 1.0  # (one that is dark in most places has no level)
    if not 0 < scale < np.inf:
        return None
    size = next_fast_len(side + 2 * _FAR, real=True)
    edge = min(20, side // 8)
    lags = np.arange(-_FAR, _FAR + 1)
    totals, noise = np.zeros((len(_SIZES), 2, len(lags), len(lags))), 0.0
    for top, left in corners:
        one, known = region.keep(("part", top, left), lambda: _binned(*region.image.part(top, left, side * step, side * step), step))
        two, there = _binned(*moving.part(top, left, side * step, side * step), step)
        known = np.float32((known > 0.5) & (there > 0.5))
        if known.mean() < 0.9:  # beside a rim both are cut off where it is
            continue
        one, two = one * known, scale * two * known
        noise += (1 - 2 * edge / side) ** 2 * (0.5 * (_spike(one, one) + _spike(two, two)) - _spike(one, two))
        for total, sizes in zip(totals, _SIZES):
            # (At the border a smooth sample is not freed of what is wide.)
            inner = np.pad(known[edge:-edge, edge:-edge], edge)
            spectra = [rfftn(_between_sizes(values, sizes) * inner, (size, size)) for values in (one, two)]
            # With itself (the mean of both images) and with each other.
            for one_total, product in zip(
                total, (0.5 * sum(np.abs(one) ** 2 for one in spectra), spectra[0] * np.conj(spectra[1]))
            ):
                one_total += irfftn(product, (size, size))[np.ix_(lags, lags)]
    overlap = np.maximum(1 - np.abs(lags) / (side - 2 * edge), 0.1)
    found = []
    for (alone, together), sizes in zip(totals / np.outer(overlap, overlap), _SIZES):
        # The noise of an image matches itself, too, at no shift.
        alone = alone - noise * region.keep(("noise", sizes), lambda: _of_noise(sizes))
        # What the shift leaves of the structure: next to nothing, if all of it moves.
        left = 1 - _at(together, shift / step) / max(alone[_FAR, _FAR], 1e-300)
        middle = _middle_of_odd(alone - together, shift / step)
        found.append(None if middle is None else (step * middle[0], *middle[1:], left))
    return None if any(one is None for one in found) else found


_SIZES = ((1.2, 10.0), (2.0, 14.0))  # pixels: of the structures that _what_moves compares


def _between_sizes(values: np.ndarray, sizes: tuple[float, float]) -> np.ndarray:
    fine, wide = (cv2.GaussianBlur(values, (0, 0), sigma, borderType=cv2.BORDER_REFLECT) for sigma in sizes)
    return fine - wide


def _of_noise(sizes: tuple[float, float]) -> np.ndarray:
    """The match of noise (of 1) with itself after :func:`_between_sizes`, at
    the shifts that :func:`_what_moves` looks at."""
    size = 8 * _FAR
    point = np.zeros((size, size), np.float32)
    point[size // 2, size // 2] = 1
    matches = irfftn(np.abs(rfftn(_between_sizes(point, sizes))) ** 2, (size, size))
    lags = np.arange(-_FAR, _FAR + 1)
    return matches[np.ix_(lags, lags)]


def _at(values: np.ndarray, shift: np.ndarray) -> float:
    """Values at shifts of up to :data:`_FAR`, at one between them."""
    y, x = shift + _FAR
    return float(cv2.remap(values.astype(np.float32), np.float32([[x]]), np.float32([[y]]), cv2.INTER_LINEAR)[0, 0])


def _middle_of_odd(values: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Twice the place around which values at shifts of up to :data:`_FAR` are
    odd, what they lack of it (0 to 1), and how many times more they lack of
    it at half of ``shift``."""
    lags = np.arange(-_FAR, _FAR + 1)
    values = values * np.clip((_FAR - np.hypot(lags[:, None], lags[None, :])) / 10, 0, 1)
    size = next_fast_len(4 * _FAR + 1, real=True)
    odd = -irfftn(rfftn(values, (size, size)) ** 2, (size, size)) / max(float(np.sum(values**2)), 1e-300)
    odd = odd[_FAR:3 * _FAR + 1, _FAR:3 * _FAR + 1]
    at = np.array(np.unravel_index(int(np.argmax(odd)), odd.shape))
    if at.min() < 1 or at.max() > 2 * _FAR - 1:
        return None
    here = _at(odd, shift)
    lacks = max(1 - float(odd[tuple(at)]), 2e-3)  # (a sample without noise may lack nothing)
    return at - _FAR + _top(odd[at[0] - 1:at[0] + 2, at[1] - 1:at[1] + 2]), lacks, (1 - here) / lacks


def _level(image: _Image, roi: ROI) -> float:
    """The mean brightness of a region."""
    x, y, width, height = roi
    step = max(1, min(width, height) // 256)
    values = image.values[y:y + height:step, x:x + width:step]
    return float(np.nanmedian(np.where(np.isfinite(values), values, np.nan)))


def _matched(region: Region, moving: _Image, by_phase: bool, thorough: bool) -> Measured:
    estimates = _first_estimates(region, moving, by_phase)
    smoothings = region.smoothings()
    found = None
    try:
        found = _measured_from(region, moving, smoothings, estimates)
        if abs(found.score) > 0.6 or found.error < 0.2:
            return found
    except OnlyTheCamera:
        raise
    except NotMeasured:
        if not thorough or smoothings[0] <= 2:
            raise
    # A sample finer than the strictest smoothing leaves shows itself with
    # less of it, and then clearly: noise would match worse, not better.
    if thorough and smoothings[0] > 2:
        try:
            fine = _measured_from(region, moving, [one for one in smoothings if one <= 2], estimates)
        except NotMeasured:
            if found is None:
                raise
            return found
        if fine.error < 0.3 and (found is None or abs(fine.score) > abs(found.score) + 0.2):
            return fine
        if found is None:
            raise NotMeasured("The two images match no better than noise.")
    return found


def _start(region: Region, moving: _Image, smoothing: float, side: int, estimates: list[tuple[np.ndarray, int]]) -> _Match:
    """The best match at one of the first estimates."""
    found: list[_Match] = []
    tried: list[tuple[np.ndarray, int]] = []

    def possible() -> list[_Match]:
        return [match for match in found if match.certain() and not match.of_single_pixels]

    for number, (estimate, sign) in enumerate(estimates):
        if number == 2 and len(estimates) == 4 and len(tried) <= 2 and any(match.score > 0.75 for match in possible()):
            break  # both of the likeliest led to the same place, and it is right
        if any(sign == other and np.abs(estimate - one).max() < 2 * smoothing for one, other in tried):
            continue
        tried.append((estimate, sign))
        match = _Pair(region, moving, smoothing, estimate, sign).match(side, estimate)
        if match is not None:
            tried.append((match.shift, sign))
            found.append(match)
    if not found:
        raise NotMeasured("The two images match at no shift.")
    # (A smooth sample can need larger tiles to be certain.)
    good = possible() or [max(found, key=lambda match: match.score)]
    if good[0].of_single_pixels:
        raise OnlyTheCamera("Nothing but the pixels of the camera matches.")
    top = max(match.score for match in good)
    start = min((match for match in good if match.score > 0.95 * top), key=lambda match: np.linalg.norm(match.shift))
    if top < 0.5 and any(
        match.score > 0.8 * top and np.linalg.norm(match.shift - start.shift) > 8 and not match.of_single_pixels for match in found
    ):
        raise NotMeasured("The two images match as well at another shift.")
    return start


def _measured_from(region: Region, moving: _Image, smoothings: list[float], estimates: list) -> Measured:
    tiles = [side for side in TILES if side <= 0.8 * region.side] or [region.side - 1]
    tiles += [max(region.roi[2:]), 2 * max(region.roi[2:])]  # as a whole, less a plane; less its mean
    start = _start(region, moving, smoothings[0], tiles[min(1, len(tiles) - 3)], estimates)
    sign = start.pair.sign

    best: _Match | None = None
    seen: list[_Match] = []

    def agrees(match: _Match, within: float, rough: float) -> bool:
        """Not pulled towards no shift from where a stricter one is, but for
        those that are uncertain by ``rough`` pixels."""
        for one in seen:
            if one.error >= rough:
                continue
            error, size = np.hypot(match.error, one.error), np.linalg.norm(one.shift)
            # How well a place between pixels is found, on a ridge along it.
            between = 0.03 * max(a.pair.step * a.ridge for a in (match, one))
            pulled = size - match.shift @ one.shift / size if size > 0 else 0.0
            if pulled > within * error + between or np.linalg.norm(match.shift - one.shift) > 10 * error + 2 * between:
                return False
        return True

    # How smooth a background goes: larger tiles, as long as they agree.
    pair = _Pair(region, moving, smoothings[0], start.shift, sign)
    for side in tiles:
        match = pair.match(side, start.shift if best is None else best.shift)
        if best is None and side >= region.side:
            # So smooth can only light be, or a very smooth sample. What
            # light finds is no shift, or a match that is hardly better.
            rest = _Pair(region, moving, smoothings[0], (0.0, 0.0), sign)
            near = rest.match(side, (0.0, 0.0))
            if near is not None and (match is None or near.score >= match.score):
                match = near
            if match is not None and np.linalg.norm(match.shift) < 3 * match.error:
                raise NotMeasured("What matches is as smooth as the light, and stands still.")
            if match is not None and (near is None or np.linalg.norm(near.shift - match.shift) > match.error):
                still = rest.match(side, (0.0, 0.0), search=False)
                if still is not None and 1 - still.score < 2 * (1 - match.score):
                    raise NotMeasured("What matches is as smooth as the light.")
        if match is None or not match.certain():
            continue
        if not (agrees(match, 0.5, np.inf) if side == tiles[-1] else agrees(match, 3.0, 0.3)):
            break
        better = best is None or match.error < 0.7 * best.error
        useless = bool(seen) and seen[-1].error < 0.3 and match.error > 0.9 * seen[-1].error
        seen.append(match)
        if better:
            best = match
        if useless:
            break
    if best is None:
        raise NotMeasured("The two images match no better than noise.")

    # Without what stands still.
    without = None
    for _round in range(8):
        bad = best.standing_still()
        if bad is None:
            break
        without = bad if without is None else without | bad
        match = _Pair(region, moving, best.pair.smoothing, best.shift, sign, without).match(best.side, best.shift)
        if match is None or not match.certain():
            break
        still = np.abs(match.shift - best.shift).max() < 0.02
        best = match
        if still:
            break

    # Less smoothing, as long as it helps.
    seen = [best]
    for smoothing in smoothings[1:]:
        # (So clean an image is worth its single pixels.)
        clean = best.error < 0.01
        if clean and region.step(smoothing) > 1:
            continue
        if clean and best.pair.step == 1 and best.error < 0.004:
            break
        left_out = without
        if left_out is not None:
            left_out = _resized(left_out, best.pair.step, region.step(smoothing), region.roi)
        match = _Pair(region, moving, smoothing, best.shift, sign, left_out).match(best.side, best.shift)
        if match is None or not match.certain() or not agrees(match, 2.0, np.inf):
            break
        # (A rough one is worth a finer smoothing that is only as good: errors
        # come out too large with much noise. A pattern of the camera wider
        # than its pixels would pull a fine one.)
        gain = 1.05 if smoothing >= 2 and best.error > 0.1 else 0.9
        if match.ridge > 1:  # its smallest faults move the top the furthest
            gain = 1.5
        if match.error > gain * best.error and not (clean and best.pair.step > 1 and match.error < 0.015):
            break
        best, without = match, left_out
        seen.append(match)

    if best.ridge > 1 and not best.along_both():
        raise NotMeasured("The images show a shift in one direction only.")
    if best.error > LARGEST_ERROR:
        raise NotMeasured(f"The shift is uncertain by {best.error:.1f} pixels.")
    # What a single background leaves of a smooth sample is alike in many
    # blocks: errors came out about half as large as they were.
    alone = best.side >= region.side
    return Measured(best.shift + 0.0, sign * best.score, best.error * (2 if alone else 1), best.pair.smoothing, best.side, best.ridge > 1)


def shifts_in_agreement(pairs: dict[tuple[int, int], Measured], layers: int, reference: int) -> tuple[np.ndarray, np.ndarray]:
    """The shifts of the layers of a stack onto the ``reference`` that agree
    best with what was measured between ``pairs`` (base, layer) of them, and
    their uncertainties: infinite for a layer that no measurement joins to the
    reference.

    One pair can be wrong by more than its error, as where domains show in one
    of the two images only; the ways around it tell. (Errors come out two to
    three times too small in small, noisy images: how far the ways to a layer
    are apart counts, too.)"""
    joined, before = {reference}, 0
    while len(joined) > before:
        before = len(joined)
        joined |= {one for pair in pairs if joined.intersection(pair) for one in pair}
    order = sorted(joined - {reference})
    shifts, errors = np.zeros((layers, 2)), np.full(layers, np.inf)
    errors[reference] = 0.0
    used = [(pair, found) for pair, found in pairs.items() if pair[0] in joined]
    if not order:
        return shifts, errors
    place = {layer: number for number, layer in enumerate(order)}
    signs = np.zeros((len(used), len(order)))
    for row, ((base, layer), _found) in zip(signs, used):
        if base in place:
            row[place[base]] = -1.0
        if layer in place:
            row[place[layer]] = 1.0
    measured = np.array([found.shift for _pair, found in used], dtype=float)
    certain = np.array([1.0 / (found.error**2 + 0.1**2) for _pair, found in used])
    weights = certain
    for _round in range(30):  # one that is wrong by many pixels counts little
        root = np.sqrt(weights)[:, None]
        best = np.linalg.lstsq(signs * root, measured * root, rcond=None)[0]
        apart = np.linalg.norm(signs @ best - measured, axis=1)
        weights = certain / np.maximum(apart, 1.0) ** 2
    free = max(len(used) - len(order), 1) / len(used)
    off = certain * np.minimum(apart, 2.0) ** 2 / 2 / free
    near = np.array([off[column != 0].mean() for column in signs.T])
    spread = np.diag(np.linalg.pinv(signs.T @ (signs * weights[:, None])))
    shifts[order] = best
    errors[order] = np.sqrt(spread * np.maximum(1.0, np.maximum(near, 0.5 * off.mean())))
    return shifts, errors


def _resized(mask: np.ndarray, step: int, wanted: int, roi: ROI) -> np.ndarray:
    """A mask with ``step`` pixels in one as one with ``wanted``."""
    if step == wanted:
        return mask
    rows = np.minimum(np.arange(roi[3] // wanted) * wanted // step, mask.shape[0] - 1)
    cols = np.minimum(np.arange(roi[2] // wanted) * wanted // step, mask.shape[1] - 1)
    return mask[np.ix_(rows, cols)]


# ------------------------------------------ first estimates: whole correlations
# Phase correlation divides the cross-power spectrum by |F1 F2*| to this
# power: 1 is pure phase correlation, 0 plain cross-correlation. Pure phase
# correlation lets noise take over; a little of it keeps a still
# illumination from pulling the match to no shift. 0.15 missed least in a
# benchmark of 2320 drifted layers (smooth and real PEEM content, noise,
# vignetting, contrast changes; December 2026).
PHASE_CORRELATION_WHITENING = 0.15


def _periodic_spectrum(image: np.ndarray) -> np.ndarray:
    """The Fourier transform of the periodic component of ``image`` (its
    mean taken away), by Moisan's periodic plus smooth decomposition (J.
    Math. Imaging Vis. 39, 2011). The transform treats a region as if its
    opposite edges met; the jumps there stay put while the sample drifts and
    would be the strongest match, at no shift. The smooth component that
    carries them is taken out, and nothing of the region is lost, as a
    window would lose its sides."""
    values = np.asarray(image, dtype=np.float64)
    values = values - float(np.mean(values))
    rows, cols = values.shape
    jumps = np.zeros_like(values)
    jumps[0, :] += values[-1, :] - values[0, :]
    jumps[-1, :] += values[0, :] - values[-1, :]
    jumps[:, 0] += values[:, -1] - values[:, 0]
    jumps[:, -1] += values[:, 0] - values[:, -1]
    laplacian = (
        2.0 * np.cos(2.0 * np.pi * np.arange(rows) / rows)[:, None]
        + 2.0 * np.cos(2.0 * np.pi * np.arange(cols) / cols)[None, :]
        - 4.0
    )
    laplacian[0, 0] = 1.0
    smooth = fft2(jumps) / laplacian
    smooth[0, 0] = 0.0
    return fft2(values) - smooth


def _upsampled_correlation_peak(
    spectrum: np.ndarray,
    peak: np.ndarray,
    upsample_factor: int,
) -> tuple[np.ndarray, complex]:
    """The correlation whose spectrum is ``spectrum`` on a grid
    1/``upsample_factor`` px apart spanning 1.5 px around the whole-pixel
    ``peak`` (an upsampled DFT, as scikit-image's phase_cross_correlation
    does): the (dy, dx) of its largest magnitude and the value there."""
    size = int(np.ceil(1.5 * upsample_factor))
    offsets = (np.arange(size) - size // 2) / upsample_factor
    ys = peak[0] + offsets
    xs = peak[1] + offsets
    kernel_y = np.exp(2j * np.pi * np.outer(ys, fftfreq(spectrum.shape[0])))
    kernel_x = np.exp(2j * np.pi * np.outer(xs, fftfreq(spectrum.shape[1])))
    fine = kernel_y @ spectrum @ kernel_x.T / spectrum.size
    row, col = np.unravel_index(int(np.argmax(np.abs(fine))), fine.shape)
    return np.array([ys[row], xs[col]], dtype=np.float64), complex(fine[row, col])


def phase_surface(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """The phase correlation of two regions at every shift (as
    :func:`scipy.fft.ifft2` orders them), negative for inverted contrast."""
    return ifft2(whitened_spectrum(reference, moving)).real


def whitened_spectrum(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """The cross-power spectrum of the periodic components of two regions
    (:func:`_periodic_spectrum`), divided by ``|F1 F2*|`` to the power
    :data:`PHASE_CORRELATION_WHITENING`."""
    spectrum = _periodic_spectrum(reference) * np.conj(_periodic_spectrum(moving))
    magnitude = np.abs(spectrum)
    total = float(np.sum(magnitude))
    if not np.isfinite(total) or total <= np.finfo(np.float64).tiny:
        raise ValueError("Phase-correlation region must contain intensity variation")
    spectrum /= np.maximum(magnitude, np.finfo(np.float64).tiny) ** PHASE_CORRELATION_WHITENING
    return spectrum


def _parabolic_peak_offset(
    value_before: float,
    peak_value: float,
    value_after: float,
) -> float:
    denominator = value_before - 2.0 * peak_value + value_after
    if not np.isfinite(denominator) or abs(denominator) <= np.finfo(float).eps:
        return 0.0
    offset = 0.5 * (value_before - value_after) / denominator
    return float(np.clip(offset, -1.0, 1.0))


def _overlap_ranges(size: int, *, of_reference: bool) -> tuple[np.ndarray, np.ndarray]:
    """Along an axis of ``size`` pixels, for every lag ``k`` of
    ``correlate(reference, moving, "full")`` (``-(size - 1)`` to ``size - 1``,
    the sum of ``reference[n + k] * moving[n]``): the first and the last plus
    one of the pixels that overlap, in the reference's or the moving region's
    own indices."""
    lags = np.arange(-(size - 1), size)
    if of_reference:
        return np.maximum(0, lags), np.minimum(size, size + lags)
    return np.maximum(0, -lags), np.minimum(size, size - lags)


def _overlap_sums(image: np.ndarray, *, of_reference: bool) -> np.ndarray:
    """The sum of ``image`` over the overlap at every lag of the full
    correlation, from a table of cumulative sums."""
    rows, cols = image.shape
    table = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    table[1:, 1:] = np.cumsum(np.cumsum(image, axis=0), axis=1)
    y0, y1 = _overlap_ranges(rows, of_reference=of_reference)
    x0, x1 = _overlap_ranges(cols, of_reference=of_reference)
    return (
        table[y1[:, None], x1[None, :]]
        - table[y0[:, None], x1[None, :]]
        - table[y1[:, None], x0[None, :]]
        + table[y0[:, None], x0[None, :]]
    )


def _full_correlation(first: np.ndarray, second: np.ndarray, prepared: dict) -> np.ndarray:
    """``scipy.signal.correlate(a, b, "full")`` from the spectra of ``a`` and
    ``b``: the circular correlation of the zero-padded regions, with the
    negative lags moved to the front."""
    rows, cols = prepared["shape"]
    circular = irfftn(first * np.conj(second), prepared["fft_shape"])
    return np.roll(circular, (rows - 1, cols - 1), axis=(0, 1))[
        : 2 * rows - 1, : 2 * cols - 1
    ]


# A lag at which less than this share of the region overlaps is left out of
# the correlation: a few pixels can match by chance.
CORRELATION_MIN_OVERLAP = 0.3


def prepared_correlation(values: np.ndarray, valid: np.ndarray) -> dict:
    """A region of the reference made ready for :func:`correlation_surface`:
    its ``values`` around their mean, 0 where there is none, and ``valid``,
    where there is one. Its Fourier transform and its sums over the overlap
    at every lag serve every moving layer."""
    # Full linear correlation needs at least 2N-1 points per axis.
    fft_shape = tuple(next_fast_len(2 * n - 1, real=True) for n in values.shape)
    prepared = {
        "shape": values.shape,
        "fft_shape": fft_shape,
        "values": values,
        "valid": valid,
        "spectrum": rfftn(values, fft_shape),
    }
    if valid.all():
        # Every pixel has a value: the sums over the overlap come from
        # tables of cumulative sums (see _masked_correlation_terms otherwise).
        rows, cols = values.shape
        y0, y1 = _overlap_ranges(rows, of_reference=True)
        x0, x1 = _overlap_ranges(cols, of_reference=True)
        prepared.update(
            count=(y1 - y0)[:, None].astype(np.float64) * (x1 - x0)[None, :],
            sum=_overlap_sums(values, of_reference=True),
            square_sum=_overlap_sums(values * values, of_reference=True),
        )
    return prepared


def _masked_correlation_terms(
    prepared: dict,
    mov: np.ndarray,
    mov_valid: np.ndarray,
    mov_spectrum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The covariance, the product of the variances and the usable lags of
    the masked normalized cross-correlation when a region has pixels without
    a value: at every lag the sums run over the pixels that have a value in
    both regions (Padfield's masked correlation, every sum from one FFT
    product), so such pixels are left out instead of comparing a stand-in
    value that stays in place."""
    fft_shape = prepared["fft_shape"]
    # The reference's own spectra, made the first time a layer needs them.
    ref_mask_spectrum = prepared.get("mask_spectrum")
    if ref_mask_spectrum is None:
        ref_mask_spectrum = rfftn(prepared["valid"].astype(np.float64), fft_shape)
        prepared["mask_spectrum"] = ref_mask_spectrum
    ref_square_spectrum = prepared.get("square_spectrum")
    if ref_square_spectrum is None:
        ref = prepared["values"]
        ref_square_spectrum = rfftn(ref * ref, fft_shape)
        prepared["square_spectrum"] = ref_square_spectrum
    mov_mask_spectrum = rfftn(mov_valid.astype(np.float64), fft_shape)

    def correlate(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return _full_correlation(first, second, prepared)

    # The number of pixels with a value in both regions is a whole number.
    count = np.rint(correlate(ref_mask_spectrum, mov_mask_spectrum))
    ref_sum = correlate(prepared["spectrum"], mov_mask_spectrum)
    ref_square_sum = correlate(ref_square_spectrum, mov_mask_spectrum)
    mov_sum = correlate(ref_mask_spectrum, mov_spectrum)
    mov_square_sum = correlate(ref_mask_spectrum, rfftn(mov * mov, fft_shape))
    cross = correlate(prepared["spectrum"], mov_spectrum)

    minimum = CORRELATION_MIN_OVERLAP * min(
        int(np.count_nonzero(prepared["valid"])), int(np.count_nonzero(mov_valid))
    )
    enough = count >= max(minimum, 2.0)
    covariance = np.zeros(count.shape)
    ref_spread = np.zeros(count.shape)
    mov_spread = np.zeros(count.shape)
    if enough.any():
        pixels = count[enough]
        covariance[enough] = cross[enough] - ref_sum[enough] * mov_sum[enough] / pixels
        ref_spread[enough] = ref_square_sum[enough] - ref_sum[enough] ** 2 / pixels
        mov_spread[enough] = mov_square_sum[enough] - mov_sum[enough] ** 2 / pixels
    # Each FFT sum carries a rounding error of about 1e-16 of the largest, so
    # an overlap whose own spread is not well above that is flat: left out.
    usable = (
        enough
        & (ref_spread > _MASKED_SPREAD_TOLERANCE * max(float(np.max(ref_spread)), 0.0))
        & (mov_spread > _MASKED_SPREAD_TOLERANCE * max(float(np.max(mov_spread)), 0.0))
    )
    return covariance, ref_spread * mov_spread, usable


# Relative spread below which an overlap counts as flat in the masked
# correlation (far above the FFT's rounding, far below any real contrast).
_MASKED_SPREAD_TOLERANCE = 1e-9


def correlation_surface(prepared: dict, mov: np.ndarray, mov_valid: np.ndarray) -> np.ndarray:
    """The normalized cross-correlation of two regions at every lag of
    ``correlate(reference, moving, "full")``.

    At every shift the two regions are compared only where they overlap,
    each centred and scaled by its own mean and spread there (a masked
    normalized cross-correlation, as Padfield's): no window weighs the
    middle, so nothing pulls the match towards no shift. Pixels without a
    value in either region are left out at every shift, as if outside it.
    -inf at shifts at which less than :data:`CORRELATION_MIN_OVERLAP` of the
    pixels overlap."""
    if prepared["shape"] != mov.shape:
        raise ValueError("Reference and moving correlation regions must match")
    rows, cols = prepared["shape"]
    mov_spectrum = rfftn(mov, prepared["fft_shape"])
    if "count" in prepared and mov_valid.all():
        count = prepared["count"]
        mov_sum = _overlap_sums(mov, of_reference=False)
        mov_square_sum = _overlap_sums(mov * mov, of_reference=False)
        cross = _full_correlation(prepared["spectrum"], mov_spectrum, prepared)
        ref_sum = prepared["sum"]
        covariance = cross - ref_sum * mov_sum / count
        variance = (prepared["square_sum"] - ref_sum**2 / count) * (
            mov_square_sum - mov_sum**2 / count
        )
        usable = (count >= CORRELATION_MIN_OVERLAP * rows * cols) & (
            variance > np.finfo(np.float64).eps * max(float(np.max(variance)), 0.0)
        )
    else:
        covariance, variance, usable = _masked_correlation_terms(
            prepared, mov, mov_valid, mov_spectrum
        )
    if not usable.any():
        raise ValueError("Correlation region must contain intensity variation")
    correlation = np.full(covariance.shape, -np.inf)
    correlation[usable] = covariance[usable] / np.sqrt(variance[usable])
    return correlation


def plain_correlation(prepared: dict, mov: np.ndarray, mov_valid: np.ndarray) -> tuple[tuple[float, float], float]:
    """The shift (dy, dx) of a small region by its values as they are, and
    the correlation there, refined in x and y with a three-point parabola."""
    correlation = correlation_surface(prepared, mov, mov_valid)
    peak = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    score = float(correlation[peak])
    shift = []
    for axis, at in enumerate(peak):
        line = correlation[:, peak[1]] if axis == 0 else correlation[peak[0], :]
        place = float(at - (prepared["shape"][axis] - 1))
        # (Not at the edge of the shifts considered.)
        if 0 < at < len(line) - 1 and np.isfinite(line[at - 1]) and np.isfinite(line[at + 1]):
            place += _parabolic_peak_offset(line[at - 1], score, line[at + 1])
        shift.append(place)
    return (shift[0], shift[1]), score


_SMALL_SMOOTHING = 1.5  # pixels


def small_region_error(reference: np.ndarray, moving: np.ndarray, roi: ROI, shift) -> float:
    """How uncertain, in pixels, the ``shift`` of a small region is. Two
    small regions have less in common the further the sample moved; here the
    region of the reference is looked for in the moving image around it: how
    far from ``shift`` it fits best, and how far apart the places are where
    it fits as well, for its noise (along a straight edge, or anywhere in an
    even part). inf where there is nothing to compare."""
    x, y, width, height = roi
    ny, nx = np.shape(reference)
    # In a region as large as the image, the part that is seen in both.
    away = int(np.ceil(np.max(np.abs(shift)))) + 3
    rows, cols = (
        (max(start, away), min(start + size, n - away)) if min(start + size, n - away) - max(start, away) >= size / 2 else (start, start + size)
        for start, size, n in ((y, height, ny), (x, width, nx))
    )
    reach = max(width, height) // 2 + away
    top, left = max(0, rows[0] - reach), max(0, cols[0] - reach)
    window = slice(top, rows[1] + reach), slice(left, cols[1] + reach)
    parts = []
    for image in (reference, moving):
        values = np.asarray(image[window], dtype=np.float64)
        seen = np.isfinite(values)
        if not seen.any():
            return np.inf
        # (Smoothed, sharp structures match between two pixels as well.)
        values = np.where(seen, values - values[seen].mean(), 0.0)
        parts.append(_smoothed(values, seen.astype(np.float64), _SMALL_SMOOTHING))
    (first, known), (second, there) = parts
    inside = np.zeros(first.shape, bool)
    inside[rows[0] - top : rows[1] - top, cols[0] - left : cols[1] - left] = True
    known = known & inside
    if not (known.any() and there.any()):
        return np.inf
    first, second = (np.where(good, one - one[good].mean(), 0.0) for one, good in ((first, known), (second, there)))
    try:
        surface = correlation_surface(prepared_correlation(first, known), second, there)
    except ValueError:
        return np.inf
    middle = np.array(first.shape) - 1
    dy, dx = np.ogrid[-middle[0] : middle[0] + 1, -middle[1] : middle[1] + 1]
    surface[(np.abs(dy) > reach) | (np.abs(dx) > reach)] = -np.inf
    near = tuple(np.clip(np.rint(shift).astype(int) + middle, 0, 2 * middle))
    if np.isfinite(surface[near]) and surface[near] < 0:  # the contrast is inverted
        surface = np.where(np.isfinite(surface), -surface, -np.inf)
    peak = np.unravel_index(int(np.argmax(surface)), surface.shape)
    best = float(surface[peak])
    if not best > 0:
        return np.inf
    place = np.subtract(peak, middle).astype(float)
    for axis in (0, 1):
        line = np.moveaxis(surface, axis, 0)[:, peak[1 - axis]]
        beside = line[max(0, peak[axis] - 1) : peak[axis] + 2]
        if len(beside) == 3 and np.isfinite(beside).all():
            place[axis] += _parabolic_peak_offset(beside[0], best, beside[2])
    # As well: what is left over there is more by less than 4² times its mean
    # square of a pixel. (Smoothed, so many pixels are one value.)
    values = np.count_nonzero(known) / (4 * np.pi * _SMALL_SMOOTHING**2)
    as_well = np.maximum(surface, 0.0) ** 2 > best**2 - 16 * (1 - min(best, 1.0) ** 2) / values
    apart = np.hypot(dy + middle[0] - peak[0], dx + middle[1] - peak[1])[as_well]
    return max(float(np.hypot(*(place - shift))), 0.5 * float(apart.max(initial=0.0)))


def plain_phase_correlation(ref: np.ndarray, mov: np.ndarray, upsample_factor: int) -> tuple[tuple[float, float], float, float]:
    """The shift (dy, dx) of a small region by phase correlation of its
    values as they are, refined to 1/``upsample_factor`` px, the error and
    the phase of the peak."""
    spectrum = whitened_spectrum(ref, mov)
    correlation = ifft2(spectrum)
    index = int(np.argmax(np.abs(correlation)))
    peak = np.array(np.unravel_index(index, correlation.shape), dtype=np.float64)
    shape = np.array(correlation.shape, dtype=np.float64)
    wrapped = peak > np.trunc(shape / 2.0)
    peak[wrapped] -= shape[wrapped]  # beyond half the region: the other way
    value = complex(correlation.flat[index])
    if int(upsample_factor) > 1:
        peak, value = _upsampled_correlation_peak(spectrum, peak, int(upsample_factor))
    for axis, size in enumerate(spectrum.shape):
        if size == 1:  # no shift to measure along a single row or column
            peak[axis] = 0.0

    quality = abs(value) * spectrum.size / float(np.sum(np.abs(spectrum)))
    error = 1.0 - min(1.0, quality)
    return (float(peak[0]), float(peak[1])), float(error), float(np.angle(value))
