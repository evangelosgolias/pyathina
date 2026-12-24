"""Images of one sample, turned between them under a camera that stands still,
laid on the first of them.

:func:`lay_on` finds how each image is turned and shifted by what it shows, and
which one shows another place; :func:`settle` lays them on each other to a small
part of a pixel, with the little stretch and shear that the lenses make. Where
an image lies is a :class:`Place`; all of them, and how sure that is, a
:class:`Laying`. For the magnetization map (:mod:`pyathina.magnetization_map`).

Two things would lead such a search astray, as they stay while the sample
turns: marks on the detector and the rim of the field of view
(:func:`what_stays`, :func:`beyond_the_rim`), and the uneven light
(:func:`light_spot`). Two turn with the light instead of the sample: shadows and
slopes that face the light or not; :class:`_Picture` allows for them. What they
hide, a shift of each image along its light, only the domains can tell
(:mod:`pyathina.domain_shift`).

Images lie as a window shows them, row 0 at the top; places are x (to the right)
and y (up) in pixels from the middle; turns are degrees, anticlockwise as seen.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property

import cv2
import numpy as np
from scipy import ndimage
from scipy.fft import irfft2, next_fast_len, rfft2

from pyathina.processing import available_worker_count
from pyathina.thread_limits import one_matrix_thread

SEARCHED = 128  # px: the images that the turns are looked for in are no larger
TURNS = np.arange(-180.0, 180.0, 2.0)  # degrees: those tried
BESIDE = 8.0  # degrees beside the typed azimuth that are still that azimuth
FARTHEST = 0.35  # of the image: the largest shift that is looked for
LEAST_COMMON = 0.3  # of an image: with less of it on another, a match says nothing
ELSEWHERE = 1 / 16  # of the image: so far away is another place, not the same one (see detail)
SETTLED_ON = (256, 512, 1024)  # px: from coarse to fine; larger images are measured on reduced ones
CLIP = 2.5  # times the usual contrast: more counts as that much
RIM = 0.06  # change of the logarithm of the brightness from pixel to pixel, at 256 pixels: more is a rim
SHADED = 0.1  # how strongly a part that turns with the light is held back where it is weak
ALIKE = 4.0  # times what noise is alike by chance: a tile in which two images are less so shows nothing of the sample
LENS = 0.008  # how much the lenses usually stretch and shear an image from one azimuth to the next
LOOSE = 0.02  # radians: how far a step may turn an image that hardly a mark holds
UNSURE = 0.5  # px: a place that is known no better, all over the image, is not known
FAINT = 0.1  # marks that stay with the camera and are weaker than this, against the sample's, change no turn


def turn_matrix(angle: float) -> np.ndarray:
    """What turns a place (x to the right, y up) anticlockwise by ``angle`` degrees."""
    t = np.radians(angle)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def folded(angle):
    """Angles in degrees, from -180 up to 180."""
    return (np.asarray(angle, dtype=np.float64) + 180.0) % 360.0 - 180.0


def shape_of(linear: np.ndarray) -> tuple[float, float]:
    """(turn in degrees, stretch) of a matrix: how far it turns, and how far
    from 1 it makes a length at most."""
    u, sizes, vt = np.linalg.svd(linear)
    turn = u @ vt
    return float(np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))), float(np.max(np.abs(sizes - 1.0)))


@dataclass(frozen=True)
class Place:
    """Where an image lies: the place p on image 1 (x to the right, y up, in
    pixels from its middle) is at ``linear @ p + shift`` on this one."""

    linear: np.ndarray
    shift: np.ndarray

    def then(self, after: Place) -> Place:
        """First this one, then ``after``."""
        return Place(after.linear @ self.linear, after.linear @ self.shift + after.shift)

    def back(self) -> Place:
        """From this image to image 1."""
        inverse = np.linalg.inv(self.linear)
        return Place(inverse, -inverse @ self.shift)

    @property
    def turn(self) -> float:
        return shape_of(self.linear)[0]

    @property
    def stretch(self) -> float:
        return shape_of(self.linear)[1]


UNMOVED = Place(np.eye(2), np.zeros(2))


def in_blocks(work: Callable[[int, int], None], shape: tuple[int, int]) -> None:
    """``work(first, last)`` for all rows of an image of ``shape``: of a large
    one in blocks, several side by side."""
    rows, workers = shape[0], available_worker_count()
    if rows * shape[1] < 200_000 or workers == 1:
        work(0, rows)
        return
    size = max(16, -(-rows // (4 * workers)))
    with one_matrix_thread(), ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda first: work(first, min(first + size, rows)), range(0, rows, size)):
            pass


def moved(image: np.ndarray, place: Place) -> np.ndarray:
    """``image`` as it lies on image 1: every pixel interpolated once
    (linearly), empty (NaN) where the image does not reach."""
    image = np.asarray(image, dtype=np.float32)
    ny, nx = image.shape
    if np.array_equal(place.linear, np.eye(2)) and not np.any(place.shift):
        return image.copy()
    # From (row, column) of the result to those of the image: y goes up, rows go down.
    (a, b), (c, d) = place.linear
    matrix = np.array([[d, -c], [-b, a]])
    middle = np.array([(ny - 1) / 2, (nx - 1) / 2])
    offset = middle + np.array([-place.shift[1], place.shift[0]]) - matrix @ middle
    result = np.empty_like(image)

    def rows(first: int, last: int) -> None:
        ndimage.affine_transform(
            image, matrix, offset + matrix[:, 0] * first, (last - first, nx), output=result[first:last],
            order=1, mode="constant", cval=np.nan,
        )

    in_blocks(rows, (ny, nx))
    return result


def disc(shape: tuple[int, int], share: float = 0.98) -> np.ndarray:
    """The round middle of an image: what a turn leaves in view."""
    y, x = (np.arange(n) - (n - 1) / 2 for n in shape)
    return np.hypot(y[:, None], x[None, :]) <= share * min(shape) / 2


def blurred(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def blurred_known(image: np.ndarray, sigma: float) -> np.ndarray:
    """Blurred, with the pixels that have a value."""
    known = np.isfinite(image)
    weight = blurred(known.astype(np.float32), sigma)
    return blurred(np.where(known, image, 0.0).astype(np.float32), sigma) / np.maximum(weight, 1e-6)


def what_stays(images: np.ndarray, places: Sequence[Place], tell: Callable[[], None] = lambda: None) -> np.ndarray:
    """The marks that stay with the camera while the sample turns, such as dirt
    on the detector: what each image has more or less than the sample, which is
    the mean of the images laid on each other. Only what the images agree in
    counts: any arrangement of any images would else look as if they matched."""
    count = len(images)
    around = lambda image: cv2.blur(np.nan_to_num(image).astype(np.float32), (9, 9))
    stays = np.ones(images.shape[1:], np.float32)

    def mean_of(values: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(how many images know a pixel, their mean, the sum of the squares of what they are off it)"""
        known, mean, square = (np.zeros(images.shape[1:], np.float32) for _ in range(3))
        for value in values:
            tell()
            there = np.isfinite(value)
            known += there
            step = np.where(there, value - mean, 0.0)
            mean += step / np.maximum(known, 1.0)
            square += step * np.where(there, value - mean, 0.0)
        return known, mean, square

    for _ in range(2):
        known, sample, _off = mean_of(moved(image / stays, place) for image, place in zip(images, places))
        sample[(known == 0) | (sample < 0.05)] = np.nan
        known, more, off = mean_of(image / moved(sample, place.back()) - 1.0 for image, place in zip(images, places))
        sure = count * around(more**2) / np.maximum(around(off / np.maximum(known - 1.0, 1.0)), 1e-12)
        share = np.where(known > 1, np.clip(1.0 - 1.5 / np.maximum(sure, 1e-6), 0.0, 1.0), 0.0)
        stays = np.maximum(1.0 + share * more, 0.1).astype(np.float32)
    return stays


def light_spot(images: Sequence[np.ndarray]) -> np.ndarray:
    """The spot of the light on images that it stays on: a smooth surface (of
    fourth order in x and y) for the logarithm of the brightness. It is found
    from how steep the images are away from the edges of the sample: a bright
    island in the middle would else be taken for the light."""
    ny, nx = images[0].shape
    step = max(1, max(ny, nx) // 64)
    y, x = (2.0 * np.arange(n) / max(n - 1, 1) - 1.0 for n in (ny, nx))
    powers = [(i, j) for i in range(5) for j in range(5 - i) if i or j]
    ways, slopes = [], []
    for image in images:
        with np.errstate(all="ignore"):
            level = np.log(blurred_known(np.where(image > 0, image, np.nan).astype(np.float32), 2.0))
            down, across = (one[::step, ::step] for one in np.gradient(level))
        known = np.isfinite(down) & np.isfinite(across) & np.isfinite(image[::step, ::step])
        rows, columns = np.nonzero(known)
        v, u = y[::step][rows], x[::step][columns]
        ways.append(np.stack([i * v ** max(i - 1, 0) * u**j * 2.0 / max(ny - 1, 1) for i, j in powers], axis=1))
        ways.append(np.stack([j * v**i * u ** max(j - 1, 0) * 2.0 / max(nx - 1, 1) for i, j in powers], axis=1))
        slopes += [down[known], across[known]]
    ways, slopes = np.concatenate(ways), np.concatenate(slopes).astype(np.float64)
    if slopes.size < 200:
        return np.ones((ny, nx), np.float32)
    weight = np.ones_like(slopes)
    for _ in range(20):  # edges, which do not fit a smooth surface, count little
        weighted = (ways * weight[:, None] ** 2).T
        square = weighted @ ways
        # (Held a little: a part of the surface that no pixel tells stays small.)
        found = np.linalg.solve(square + 1e-7 * np.trace(square) * np.eye(len(powers)), weighted @ slopes)
        off = np.abs(slopes - ways @ found)
        weight = 1.0 / (1.0 + (off / max(2.0 * float(np.median(off)), 1e-9)) ** 2)
    square = np.zeros((5, 5))
    square[tuple(np.transpose(powers))] = found
    level = np.vander(y, 5, increasing=True) @ square @ np.vander(x, 5, increasing=True).T
    return np.exp(level).astype(np.float32)


def _parts_at_the_border(where: np.ndarray) -> np.ndarray:
    parts, _count = ndimage.label(where)
    border = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    return np.isin(parts, border[border > 0])


def _wider(where: np.ndarray, by: int) -> np.ndarray:
    return cv2.dilate(where.astype(np.uint8), np.ones((2 * by + 1,) * 2, np.uint8)).astype(bool)


def beyond_the_rim(images: Sequence[np.ndarray]) -> np.ndarray:
    """What the camera does not see: the surroundings of a round field of
    view, however dark they are. Its rim is there in every image, in the same
    place, while the edges of the sample turn. (The XMCD beyond it would count
    as zero in some images and not in others, and the rim would hold the images
    where they are.)"""
    everywhere = np.ones(images[0].shape, bool)
    for image in images:
        bright = max(float(np.nanpercentile(image, 90)), 1e-30)
        level = blurred(np.log(np.maximum(np.nan_to_num(image) / bright, 0.02)).astype(np.float32), 1.0)
        down, across = np.gradient(level)
        everywhere &= _wider(np.hypot(down, across) > RIM * 256 / max(image.shape), 1)
    parts, _count = ndimage.label(~everywhere)
    middle = parts[disc(everywhere.shape, 0.5)]
    if not np.any(middle):
        return np.zeros_like(everywhere)
    outside = _parts_at_the_border(parts != np.bincount(middle[middle > 0]).argmax())
    return _wider(outside, 2) if 0.005 < outside.mean() < 0.75 else np.zeros_like(everywhere)


def detail(image: np.ndarray) -> np.ndarray:
    """An image to measure with: divided by itself strongly blurred. A few dark
    marks, and their shadows, must not outweigh the many grains of a film, so
    extreme values are cut off."""
    known = np.isfinite(image)
    result = np.full(image.shape, np.nan, dtype=np.float32)
    if not known.any():
        return result
    small = reduced(image, 256)[0]  # (what changes slowly needs no more pixels)
    slowly = enlarged(blurred_known(small, max(small.shape) / 16), image.shape)
    values = (image / np.maximum(slowly, 1e-6))[known]
    middle = np.median(values)
    spread = np.median(np.abs(values - middle)) / 0.6745
    result[known] = np.clip(values, middle - CLIP * spread, middle + CLIP * spread) - middle
    return result


# ------------------------------------------------------------- the turns
def reduced(image: np.ndarray, largest: int) -> tuple[np.ndarray, int]:
    """The means of blocks of f x f pixels, so that no side is longer than
    ``largest``; and f. Rows and columns that fill no block go at the borders."""
    f = max(1, -(-max(image.shape) // largest))
    if f == 1:
        return np.asarray(image, dtype=np.float32), 1
    first = [(n % f) // 2 for n in image.shape]
    ny, nx = (n // f for n in image.shape)
    part = np.asarray(image[first[0]:first[0] + ny * f, first[1]:first[1] + nx * f], dtype=np.float32)
    return cv2.resize(part, (nx, ny), interpolation=cv2.INTER_AREA), f


def enlarged(small: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """An image that :func:`reduced` made smaller, for all pixels of the image
    of ``shape``: by straight lines between its pixels, a mask by the nearest."""
    f = max(1, shape[0] // small.shape[0])
    if f > 1:
        order = cv2.INTER_NEAREST if small.dtype == bool else cv2.INTER_LINEAR
        values = small.astype(np.uint8) if small.dtype == bool else small
        small = cv2.resize(values, (small.shape[1] * f, small.shape[0] * f), interpolation=order).astype(small.dtype)
    first = [(n - m) // 2 for n, m in zip(shape, small.shape)]
    return np.pad(small, [(one, n - m - one) for one, n, m in zip(first, shape, small.shape)], mode="edge")


class _Matches:
    """How well small images lie on each other, turned by any angle and
    shifted by up to FARTHEST: the correlation of what they have in common.
    One that holds on half of the image counts less than one on all of it: a
    square lies as well on its neighbour. Compared are the round middles of
    the images, which stay as they are when an image turns."""

    def __init__(self, images: Sequence[np.ndarray]) -> None:
        ny, nx = images[0].shape
        self.round = self._middle(images)
        farthest = int(FARTHEST * max(ny, nx))
        lags = np.arange(-farthest, farthest + 1)
        self.size = [next_fast_len(n + farthest + 1, real=True) for n in (ny, nx)]
        self.at = np.ix_(lags % self.size[0], lags % self.size[1])
        self.dy, self.dx = lags, lags
        self.values = []
        for image in images:
            inside = image[self.round]
            known = np.isfinite(inside)
            middle, spread = (inside[known].mean(), max(float(inside[known].std()), 1e-9)) if known.any() else (0.0, 1.0)
            self.values.append(np.where(self.round, np.nan_to_num((image - middle) / spread), 0.0).astype(np.float32))
        self.mask = rfft2(self.round.astype(np.float32), self.size)
        self.count = np.maximum(self._sums(self.mask, self.mask), 1.0)
        common = self.count / np.count_nonzero(self.round)
        near = np.hypot(lags[:, None], lags[None, :]) <= farthest
        self.weight = np.sqrt(np.minimum(common, 1.0))
        self.far = ~(near & (common > LEAST_COMMON))
        self.spectra = [rfft2(one, self.size) for one in self.values]
        self.sums = [self._sums(one, self.mask) for one in self.spectra]
        self.spreads = [
            self._sums(rfft2(one * one, self.size), self.mask) - total**2 / self.count
            for one, total in zip(self.values, self.sums)
        ]

    @staticmethod
    def _middle(images: Sequence[np.ndarray]) -> np.ndarray:
        """The largest disc round the middle in which all images have values."""
        known = np.isfinite(images).all(axis=0)
        for share in np.arange(0.98, 0.3, -0.04):
            inside = disc(known.shape, share)
            if known[inside].mean() > 0.98:
                return inside
        return disc(known.shape) & known

    def _sums(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """The sum of the products of two images (given by their spectra) for each shift."""
        return irfft2(first * np.conj(second), self.size)[self.at]

    def _turned(self, turn: float, moving: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Image ``moving`` turned back by ``turn``: its spectrum, and for each
        shift its sum and its spread in what it has in common with another."""
        turned = np.nan_to_num(moved(self.values[moving], Place(turn_matrix(turn), np.zeros(2)))) * self.round
        b = rfft2(turned, self.size)
        total = self._sums(self.mask, b)
        return b, total, self._sums(self.mask, rfft2(turned * turned, self.size)) - total**2 / self.count

    def _alike(self, one: int, turned: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        """The correlation with image ``one`` for each shift; -1 where they have too little in common."""
        b, total, spread = turned
        both = self._sums(self.spectra[one], b) - self.sums[one] * total / self.count
        return np.where(self.far, -1.0, both / np.sqrt(np.maximum(self.spreads[one] * spread, 1.0)))

    def of(self, turn: float, moving: int, on: Sequence[int]) -> list[tuple[float, float, float]]:
        """For each image of ``on``: (value, x, y) of image ``moving`` turned
        back by ``turn``, where it lies best on that one: its content moved by
        x and y (up)."""
        turned, found = self._turned(turn, moving), []
        for one in on:
            value = self.weight * self._alike(one, turned)
            value[self.far] = -1.0
            i, j = divmod(int(np.argmax(value)), value.shape[1])
            found.append((float(value[i, j]), float(self.dx[j]), -float(self.dy[i])))
        return found

    def elsewhere(self, turn: float, moving: int, one: int, x: float, y: float) -> float:
        """How much worse image ``moving``, turned back by ``turn``, matches at
        any other place on ``one`` than at (x, y), whatever they have in common
        there. On an array of equal squares hardly any."""
        value = self._alike(one, self._turned(turn, moving))
        away = np.hypot(self.dy[:, None] + y, self.dx[None, :] - x)
        near = max(self.round.shape) * ELSEWHERE
        return float(value[away <= 1.0].max() - value[away > near].max())


@dataclass(frozen=True)
class _Link:
    """Image ``other`` laid on image ``one``: how well, and with which turn and
    shift (of the small images)."""

    value: float
    one: int
    other: int
    turn: float = 0.0
    x: float = 0.0
    y: float = 0.0

    def place(self) -> Place:
        """From a place on ``one`` to the same on ``other``."""
        linear = turn_matrix(self.turn)
        return Place(linear, -linear @ np.array([self.x, self.y]))


class _Table:
    """The small images on each other, for all turns round the circle."""

    def __init__(self, images: Sequence[np.ndarray], tell: Callable[[], None]) -> None:
        self.count, self.matches = len(images), _Matches(images)
        self.found = np.zeros((self.count, self.count, TURNS.size, 3))  # value, x, y

        def one(job: tuple[int, int]) -> None:
            j, k = job
            self.found[:j, j, k] = self.matches.of(TURNS[k], j, range(j))

        jobs = [(j, k) for j in range(1, self.count) for k in range(TURNS.size)]
        with one_matrix_thread(), ThreadPoolExecutor(min(8, available_worker_count())) as pool:
            for first in range(0, len(jobs), 64):  # (Cancel is heard between them)
                tell()
                list(pool.map(one, jobs[first:first + 64]))

    def link(self, i: int, j: int, near: float | None = None, not_near: float | None = None) -> _Link:
        """The best way to lay image j on i, by a turn within BESIDE of
        ``near``, or by any, but none close to ``not_near``."""
        values = self.found[i, j, :, 0]
        if near is not None:
            values = np.where(np.abs(folded(TURNS - near)) <= BESIDE + 1.0, values, -1.0)
        if not_near is not None:
            values = np.where(np.abs(folded(TURNS - not_near)) > 1.5 * BESIDE, values, -1.0)
        k = int(np.argmax(values))
        value, x, y = self.found[i, j, k]
        return _Link(float(values[k]), i, j, float(TURNS[k]), float(x), float(y))


def _tree(links: dict[tuple[int, int], _Link], images: Sequence[int]) -> list[_Link]:
    """The best links that join these images to the first of them, in the
    order in which they are laid."""
    lies, tree = [images[0]], []
    while len(lies) < len(images):
        best = max(
            (links[min(i, j), max(i, j)] for i in lies for j in images if j not in lies), key=lambda one: one.value
        )
        tree.append(best)
        lies.append(best.other if best.one in lies else best.one)
    return tree


# --------------------------------------------------------------- the fine laying
class Scale:
    """From places on images of ``shape`` to those on the images that
    :func:`reduced` makes of them, and back."""

    def __init__(self, shape: tuple[int, int], f: int) -> None:
        self.f = f
        # The middle of the small images, seen from that of the full ones.
        self.middle = np.array([-0.5, 0.5]) * [n % f % 2 for n in reversed(shape)]

    def small(self, place: Place) -> Place:
        return Place(place.linear, (place.linear @ self.middle + place.shift - self.middle) / self.f)

    def full(self, place: Place) -> Place:
        return Place(place.linear, place.shift * self.f + self.middle - place.linear @ self.middle)


class Level(Scale):
    """The images to measure with, reduced to ``largest`` pixels; places are
    given and taken in the pixels of the full images."""

    def __init__(self, totals: Sequence[np.ndarray], largest: int) -> None:
        small = [reduced(total, largest) for total in totals]
        super().__init__(totals[0].shape, small[0][1])
        self.shape = small[0][0].shape
        self.bright = np.stack([image / max(float(np.nanmedian(image)), 1e-30) for image, _f in small])
        self.round = disc(self.shape)

    @cached_property
    def images(self) -> list[np.ndarray]:
        """What there is to see in them."""
        return [detail(image) for image in self.bright]

    def what_stays(self, places: dict[int, Place], tell: Callable[[], None] = lambda: None) -> np.ndarray:
        return what_stays(self.bright[list(places)], [self.small(place) for place in places.values()], tell)

    def clean(self, places: dict[int, Place], tell: Callable[[], None] = lambda: None) -> float:
        """Take off the marks that stay with the camera, as well as the places
        of the images tell them from the sample. Returns how strong they are,
        in parts of what there is to see in the images."""
        stays = self.what_stays(places, tell)
        seen = float(np.median([np.nanstd(image[self.round]) for image in self.images]))
        self.images = [detail(image / stays) for image in self.bright]
        return float(np.std(stays[self.round])) / max(seen, 1e-9)


def _ecc(reference: np.ndarray, moving: np.ndarray, start: Place) -> Place | None:
    """The place of ``moving`` on ``reference`` found from ``start`` by shift
    and turn; by scale and shear as well when they then match clearly better.
    (A few marks do not tell these, and noise would bend the image at will.)
    None when it does not settle near ``start``."""
    flip = np.diag([1.0, -1.0])
    middle = np.array([(reference.shape[1] - 1) / 2, (reference.shape[0] - 1) / 2])
    # Turned already: OpenCV loses its way with turns of more than a quarter.
    turned = moved(moving, start)
    known = (np.isfinite(turned) & disc(turned.shape)).astype(np.uint8)
    images = [np.nan_to_num(one) for one in (reference, turned)]
    best, warp = None, np.eye(2, 3, dtype=np.float32)
    for movement in (cv2.MOTION_EUCLIDEAN, cv2.MOTION_AFFINE):
        try:
            match, warp = cv2.findTransformECC(
                *images, warp, movement, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), known, 5,
            )
        except cv2.error:
            break
        if best is None or match > best[0] + 0.02:
            best = match, warp.copy()
    if best is None:
        return None
    linear, shift = np.asarray(best[1][:, :2], dtype=np.float64), np.asarray(best[1][:, 2], dtype=np.float64)
    step, size = Place(flip @ linear @ flip, flip @ (shift + linear @ middle - middle)), max(reference.shape)
    return step.then(start) if _farthest(UNMOVED, step, size) < 0.06 * size else None


def _farthest(first: Place, second: Place, size: float) -> float:
    """How far apart two places are at most, in the middle part of an image that is ``size`` pixels wide."""
    around = np.array([(0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3)]).T * size
    off = (second.linear - first.linear) @ around + (second.shift - first.shift)[:, None]
    return float(np.hypot(*off).max())


def tile_shifts(asked: np.ndarray, laid: np.ndarray, known: np.ndarray, sure: float) -> np.ndarray:
    """How far ``laid`` is from ``asked`` in each tile of the image that shows
    it to ``sure`` pixels: rows of (x, y of the tile, dx, dy, error), y up, by
    least squares on the slopes. Each tile may have a brightness and a
    contrast of its own. Where the two have nothing in common but noise, this
    would say that they lie well: such a tile tells nothing."""
    ny, nx = asked.shape
    a, b = (blurred(np.where(known, image, 0.0).astype(np.float32), 1.0) for image in (asked, laid))
    mean = 0.5 * (a + b)
    slopes = np.zeros((2, 2, ny, nx), np.float32)  # of both images, in x and y
    for one, image in zip(slopes, (a, b)):
        one[0, :, 1:-1] = 0.5 * (image[:, 2:] - image[:, :-2])
        one[1, 1:-1] = 0.5 * (image[2:] - image[:-2])
    gx, gy = 0.5 * (slopes[0] + slopes[1])
    shared = (slopes[0] * slopes[1]).sum(axis=0)
    inner = cv2.erode(known.astype(np.uint8), np.ones((11, 11), np.uint8), borderValue=0).astype(bool)
    parts = np.stack([gx, gy, mean, np.ones_like(mean), a - b]) * inner
    x, y = np.arange(nx) - (nx - 1) / 2, (ny - 1) / 2 - np.arange(ny)
    count = [int(np.clip(n // 32, 2, 6)) for n in (ny, nx)]
    found = []
    for i in range(count[0]):
        rows = slice(i * ny // count[0], (i + 1) * ny // count[0])
        for j in range(count[1]):
            columns = slice(j * nx // count[1], (j + 1) * nx // count[1])
            inside = inner[rows, columns]
            pixels = int(np.count_nonzero(inside))
            if pixels < 0.4 * inside.size:
                continue
            q = parts[:, rows, columns].reshape(5, -1)
            sums = (q @ q.T).astype(np.float64)
            free = pixels / 9  # after the smoothing about one pixel in 9 is independent
            # The covariance of the two images in the tile, against their spreads: from their mean and difference.
            mixed = lambda k, m: sums[k, m] / pixels - sums[k, 3] * sums[m, 3] / pixels**2
            spread, half = mixed(2, 2), mixed(4, 4) / 4
            alike = (spread - half) / np.sqrt(max((spread + half) ** 2 - mixed(2, 4) ** 2, 1e-30))
            if alike < ALIKE / np.sqrt(free):
                continue
            size = np.sqrt(np.maximum(np.diag(sums)[:4], 1e-30))
            normal = sums[:4, :4] / np.outer(size, size)
            if np.linalg.eigvalsh(normal)[0] < 1e-6:
                continue
            # The slopes of the noise ask for no shift at all: what is measured is short by their share.
            real = float(shared[rows, columns][inside].sum()) / float(sums[0, 0] + sums[1, 1])
            if real < 0.1:
                continue
            inverse = np.linalg.inv(normal)
            way = inverse @ (sums[:4, 4] / size)
            left = max(sums[4, 4] - way @ (sums[:4, 4] / size), 0.0) / max(free - 4, 1)
            error = np.sqrt(left * (inverse[0, 0] / size[0] ** 2 + inverse[1, 1] / size[1] ** 2)) / real
            if error < sure * np.sqrt(2):
                at = inside.sum(axis=0) @ x[columns] / pixels, inside.sum(axis=1) @ y[rows] / pixels
                found.append((*at, way[0] / size[0] / real, -way[1] / size[1] / real, error))
    return np.array(found).reshape(-1, 5)


def _straight(tiles: np.ndarray, linear: np.ndarray) -> tuple[Place, np.ndarray]:
    """(the step that brings the tiles to where they are asked, the covariance
    of its parts: shift in x and y, turn, scale and two shears). ``linear``: how
    the image lies now. Tiles that do not fit, because a shadow turned there,
    count little; and what few tiles do not tell stays as lenses usually are."""
    x, y, dx, dy, error = tiles.T
    ways = _parts_of_a_step(x, y)
    asked = np.concatenate([dx, dy])
    u, sizes, vt = np.linalg.svd(linear)
    bent = vt.T @ np.diag(sizes) @ vt - np.eye(2)  # what is no turn of it
    now = np.array([0.0, 0.0, 0.0, bent[0, 0] + bent[1, 1], bent[0, 0] - bent[1, 1], 2 * bent[0, 1]]) / 2
    hold = np.diag([0.0, 0.0, LOOSE**-2, LENS**-2, LENS**-2, LENS**-2])
    own = 1 / (error**2 + 0.02**2)
    weight = own
    for _ in range(10):
        weighted = ways.T * np.tile(weight, 2)
        square = weighted @ ways + hold
        solved = np.linalg.solve(square, weighted @ asked - hold @ now)
        off = np.hypot(*np.split(asked - ways @ solved, 2))
        weight = own / (1 + (off / (2 * max(1.2 * np.median(off), 0.02))) ** 2) ** 2
    right, up, turned, scale, first, second = solved
    step = np.array([[scale + first, second - turned], [second + turned, scale - first]])
    return Place(np.eye(2) + step, np.array([right, up])), np.linalg.inv(square)


def _parts_of_a_step(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How far places (x, y) move, all in x and then all in y, by each part of a step."""
    one, none = np.ones_like(x), np.zeros_like(x)
    return np.concatenate([
        np.stack([one, none, -y, x, x, y], axis=1), np.stack([none, one, x, y, -y, x], axis=1),
    ])


class _Picture:
    """What the images laid on each other show together: every place has a
    brightness of its own, and slopes that face the light or not, a wave over
    the light's direction. So each image can be laid on what all the others
    ask for."""

    def __init__(self, level: Level, places: dict[int, Place]) -> None:
        self.level, self.places = level, {i: level.small(place) for i, place in places.items()}
        self.layers = {i: moved(level.images[i], place) for i, place in self.places.items()}
        self.known = {i: np.isfinite(layer) & level.round for i, layer in self.layers.items()}

    def _ways(self) -> np.ndarray:
        turned = np.radians([-place.turn for place in self.places.values()])
        return np.column_stack([np.ones(turned.size), np.cos(turned), np.sin(turned)])

    def turning(self) -> float:
        """How strong the part is that turns with the light, against the one
        that stays."""
        known = np.logical_and.reduce(list(self.known.values()))
        if np.count_nonzero(known) < 100:
            return 0.0
        step = max(1, int(np.sqrt(known.size / 250_000)))
        known = known[::step, ::step]
        values = np.stack([layer[::step, ::step][known] for layer in self.layers.values()])
        stays, x, y = np.linalg.pinv(self._ways()) @ values
        return float(0.5 * (np.var(x) + np.var(y)) / max(np.var(stays), 1e-30))

    def asked(self, i: int, turning: float) -> tuple[np.ndarray, np.ndarray]:
        """What the other images say image i looks like, and where they do. The
        waves are held back as much as they are weak in these images: else a
        shift of an image could hide in them."""
        names = list(self.places)
        rest = [k for k, name in enumerate(names) if name != i]
        ways = self._ways()
        held = SHADED / max(turning, 1e-6)
        hold = np.diag([1e-9, held, held])
        weights = ways[names.index(i)] @ np.linalg.solve(ways[rest].T @ ways[rest] + hold, ways[rest].T)
        known = np.logical_and.reduce([self.known[names[k]] for k in rest])
        asked = np.zeros(self.level.shape, dtype=np.float32)
        for weight, k in zip(weights, rest):
            asked += np.float32(weight) * np.where(known, self.layers[names[k]], 0.0)
        return asked, known

    def settle(self, rounds: int, tell: Callable[[], None], fixed: Sequence[int] = ()) -> None:
        """Every image laid on what the others ask for, one after the other,
        until nothing moves; then all together, so that the first one lies
        where it was."""
        sure = max(1.0 / self.level.f, 0.1)  # (a tile that knows it badly counts little, see _straight)
        for _ in range(rounds):
            farthest, turning = 0.0, self.turning()
            for i in self.places:
                if i in fixed:
                    continue
                tell()
                asked, known = self.asked(i, turning)
                tiles = tile_shifts(asked, self.layers[i], known & self.known[i], sure)
                if len(tiles) < 2:
                    continue
                step, _spread = _straight(tiles, self.places[i].linear)
                self.places[i] = step.then(self.places[i])
                self.layers[i] = moved(self.level.images[i], self.places[i])
                self.known[i] = np.isfinite(self.layers[i]) & self.level.round
                size = max(self.level.shape) / 2
                farthest = max(farthest, float(np.hypot(*step.shift) + np.abs(step.linear - np.eye(2)).max() * size))
            if farthest < 0.02:
                break
        if 0 in fixed:
            return
        back = self.places[0].back()
        for i in self.places:
            self.places[i] = back.then(self.places[i])
            self.layers[i] = moved(self.level.images[i], self.places[i])
            self.known[i] = np.isfinite(self.layers[i]) & self.level.round

    def full_places(self) -> dict[int, Place]:
        return {i: self.level.full(place) for i, place in self.places.items()}

    def judged(self) -> dict[int, tuple[float, float, float]]:
        """For each image: (match with what the others ask for, how much of it
        is in the picture, how far apart it still is in pixels of the full
        images; NaN when that cannot be told)."""
        turning, result = self.turning(), {}
        for i, layer in self.layers.items() if len(self.layers) > 1 else ():
            asked, known = self.asked(i, turning)
            known &= self.known[i]
            common = np.count_nonzero(self.known[i]) / np.count_nonzero(self.level.round)
            match = apart = np.nan
            if np.count_nonzero(known) > 50:
                a, b = (blurred(np.where(known, image, 0.0).astype(np.float32), 1.0)[known] for image in (asked, layer))
                match = float(np.corrcoef(a, b)[0, 1])
                tiles = tile_shifts(asked, layer, known, max(1.0 / self.level.f, 0.1))
                if len(tiles) >= 2:
                    # How well the tiles know the place, all over the image; and what is left in them besides their
                    # noise. (1.2 times the middle one is the root mean square of a scatter; a tile in which a shadow
                    # turned counts no more than another.)
                    around = np.radians(np.arange(0, 360, 45))
                    ways = _parts_of_a_step(*(0.35 * min(self.level.shape) * np.stack([np.cos(around), np.sin(around)])))
                    spread = _straight(tiles, self.places[i].linear)[1]
                    unsure = float(np.einsum("pi,ij,pj->", ways, spread, ways)) / around.size
                    left = (1.2 * float(np.median(np.hypot(tiles[:, 2], tiles[:, 3])))) ** 2 - np.median(tiles[:, 4]) ** 2
                    if self.level.f * np.sqrt(unsure) < UNSURE:
                        apart = self.level.f * float(np.sqrt(unsure + max(left, 0.0)))
            result[i] = match, common, apart
        return result


# ------------------------------------------------------- which image lies where
FITS = 0.6  # of the usual match: an image that matches worse lies nowhere
WEAK = 0.75  # of the usual match: the typed azimuth of such an image is doubted
STRETCHED = 0.08  # the largest stretch by the lenses that is believed
COVERS = 0.4  # of an image that must lie on the others
CLEAR = 0.05  # two ways to lay the images, or two places of one, whose matches are closer both fit
FINELY = 0.015  # but for the two ways round laid finely: there so much is clear
SURE = 0.15  # the match of a turn is so much better than that of any other, or it is chance
EVIDENT = 0.75  # but for so good a match: a pattern may look alike after a quarter turn
CHANCE = 0.3  # images of nothing but noise match no better: they are left as typed
CLICKED = 0.02  # of the image: so well three places are clicked; what is farther from them is no better place
SHADOWS = 6.0  # px: but shadows alone may put it so far beside them


@dataclass
class Laying:
    """Where each image lies on the first one, and how sure that is."""

    places: list[Place]
    sense: int = 1  # 1: the azimuths count anticlockwise on the picture, -1: clockwise
    clear: float = np.nan  # by how much the other way round fits worse
    match: list[float] = field(default_factory=list)  # with what the others ask for; NaN for a lost one
    apart: list[float] = field(default_factory=list)  # px, how far from it; NaN: cannot be told
    lost: tuple[int, ...] = ()
    unsure: tuple[int, ...] = ()  # too few marks: such an image may lie there by chance
    repeats: tuple[int, ...] = ()  # the pattern repeats: such an image may lie one element beside its place
    as_given: tuple[int, ...] = ()  # laid by hand on three points, which athina could not better
    # px: by which vector on the camera all were shifted because the domain walls ask for it: shadows hide it
    # (domain_shift); and how far they may still be shifted so. NaN: the walls do not tell it.
    by_walls: tuple[float, float] = (0.0, 0.0)
    hidden: float = np.nan

    def enlarged(self, scale: Scale) -> Laying:
        """The same for the full images of which these are reduced ones."""
        f, places = scale.f, [scale.full(place) for place in self.places]
        return replace(
            self, places=places, apart=[f * one for one in self.apart], by_walls=tuple(f * one for one in self.by_walls),
            hidden=f * self.hidden,
        )

    def shifted(self, images: Sequence[int], shift: np.ndarray, error: float) -> None:
        """Move these images by one more vector on the camera, which is known to
        ``error``; the first one stays, and the others go round it."""
        self.by_walls, self.hidden = tuple(float(a + b) for a, b in zip(self.by_walls, shift)), error
        places = {i: replace(self.places[i], shift=self.places[i].shift + shift) for i in images}
        back = places[0].back()
        for i, place in places.items():
            self.places[i] = back.then(place)

    def usual_match(self) -> float:
        """How well the images match on the average; one that lies nowhere does not at all."""
        return float(np.mean(np.nan_to_num(self.match)))

    def judge(self, picture: _Picture) -> None:
        """Keep what the images laid on each other say of each."""
        judged, unknown = picture.judged(), (np.nan, np.nan, np.nan)
        self.match, _common, self.apart = (
            [judged.get(i, unknown)[k] if i not in self.lost else np.nan for i in range(len(self.places))]
            for k in range(3)
        )


class _Turns:
    """Finds the turns: by the typed azimuths, both ways round, and round the
    whole circle for an image that has none, or a wrong one."""

    def __init__(self, table: _Table, azimuths: Sequence[float | None], trusted: Sequence[bool], sense: int = 0) -> None:
        self.table, self.azimuths, self.count = table, azimuths, len(azimuths)
        self.trusted = [one and a is not None for one, a in zip(trusted, azimuths)]
        self.sense, self.clear, self.given = sense or 1, np.nan, sense
        # How well an image lies on another one, whatever its turn.
        self.usual = float(np.median([
            max(self.table.link(min(i, j), max(i, j)).value for j in range(self.count) if j != i)
            for i in range(self.count)
        ]))

    def decide(self) -> None:
        """Which way round the azimuths count, unless it is given: the way in
        which the images lie better on each other, on average over the best
        links. (Not the middle one: with even steps every second link is half a
        turn, which is the same both ways.) Where both fit, plus is anticlockwise."""
        typed = [i for i in range(self.count) if self.trusted[i]]
        if len(typed) < 2:
            return
        match = {}
        for sense in (1, -1):
            links = {(i, j): self.table.link(i, j, self._apart(i, j, sense)) for j in typed for i in typed if i < j}
            match[sense] = float(np.mean([one.value for one in _tree(links, typed)]))
        self.sense = self.given or (-1 if match[-1] > match[1] + CLEAR else 1)
        self.clear = abs(match[1] - match[-1])

    def _apart(self, i: int, j: int, sense: int) -> float:
        return sense * (self.azimuths[j] - self.azimuths[i])

    def link(self, i: int, j: int) -> _Link:
        if self.trusted[i] and self.trusted[j]:
            return self.table.link(i, j, self._apart(i, j, self.sense))
        best = self.table.link(i, j)
        if self.azimuths[i] is None or self.azimuths[j] is None:
            return best
        # A pattern that looks alike after a quarter turn: the way nearest to the typed azimuth.
        near = self._apart(i, j, self.sense)
        while abs(folded(best.turn - near)) > 1.5 * BESIDE:
            other = self.table.link(i, j, None, best.turn)
            if other.value < best.value - CLEAR or abs(folded(other.turn - near)) >= abs(folded(best.turn - near)):
                break
            best = other
        return best

    def tree(self, images: Sequence[int] | None = None) -> list[_Link]:
        """The best links that join all images, or these."""
        images = range(self.count) if images is None else images
        return _tree({(i, j): self.link(i, j) for j in images for i in images if i < j}, images)

    def sure(self, link: _Link) -> bool:
        """Whether a link is no chance: images of different places, or of
        nothing but noise, match in any turn about as well."""
        elsewhere = self.table.link(link.one, link.other, None, link.turn).value
        return link.value >= EVIDENT or link.value - elsewhere >= SURE

    def unique(self, link: _Link) -> bool:
        """Whether the two images match at one place alone. Where a pattern
        repeats they match as well one element further."""
        return self.table.matches.elsewhere(link.turn, link.other, link.one, link.x, link.y) > CLEAR

    def joined(self, first: int, holds: Callable[[_Link], bool]) -> list[int]:
        """The images that such links join to the image ``first``."""
        found, new = [first], [first]
        while new:
            i = new.pop()
            for j in range(self.count):
                if j not in found and holds(self.link(min(i, j), max(i, j))):
                    found.append(j)
                    new.append(j)
        return sorted(found)

    def doubted(self, tree: list[_Link]) -> int | None:
        """The image whose azimuth is most likely mistyped, because it hangs on
        the others badly by it; None when all do well."""
        weak = [
            link for link in tree
            if link.value < WEAK * self.usual and self.trusted[link.one] and self.trusted[link.other]
        ]
        if not weak:
            return None
        worst = min(weak, key=lambda one: one.value)
        # Of the two that do not go together the one that fewer others go with.
        goes = {
            i: sum(self.link(min(i, j), max(i, j)).value >= WEAK * self.usual for j in range(self.count) if j != i)
            for i in (worst.one, worst.other)
        }
        return min(goes, key=lambda i: (goes[i], -i))


def _along(tree: list[_Link], place_of: Callable[[int, int, Place], Place], level: Level) -> dict[int, Place]:
    """The place of each image from the links that join them. ``place_of(i, j,
    start)`` may better the place of image j on i."""
    places = {0: UNMOVED}
    for link in tree:
        i, j, start = link.one, link.other, level.full(link.place())
        if i not in places:
            i, j, start = j, i, start.back()
        places[j] = places[i].then(place_of(i, j, start))
    return places


def _roughly(
    search: Level, azimuths: Sequence[float | None], sense: int, tell: Callable[[], None],
) -> tuple[_Turns, dict[int, Place]]:
    """The turns and the rough places of all images: first on the images as
    they are, then once more without the marks that stay with the camera. An
    image that lies badly by its typed azimuth may then turn any way. When that
    leaves some lying badly, all may. ``sense``: the way round, 0 to find it."""
    compared = lambda: _Table([
        np.where(search.round, blurred(np.nan_to_num(image), 0.7), np.nan) for image in search.images
    ], tell)
    as_they_are, best = compared(), None

    def look(table: _Table, trusted: Sequence[bool]) -> tuple[_Turns, list[_Link], dict[int, Place]]:
        turns = _Turns(table, azimuths, trusted, sense)
        turns.decide()
        tree = turns.tree()
        return turns, tree, _along(tree, lambda _i, _j, start: start, search)

    for believed in (True, False):
        trusted = [believed] * len(azimuths)
        turns, tree, places = look(as_they_are, trusted)
        while True:
            table = compared() if search.clean(places, tell) > FAINT else as_they_are
            turns, tree, places = look(table, trusted)
            wrong = turns.doubted(tree)
            if wrong is None:
                break
            trusted[wrong] = False
        worst = min(link.value for link in tree)
        if best is None or worst > best[0]:
            best = worst, turns, places
        if worst >= WEAK * turns.usual or all(a is None for a in azimuths):
            break
    return best[1:]


def lay_on(
    totals: Sequence[np.ndarray], azimuths: Sequence[float | None], by_hand: dict[int, Place] | None = None,
    tell: Callable[[], None] = lambda: None,
) -> Laying:
    """The images laid on the first one, to a pixel or so, by what they show
    and not by what was typed: that is only where the search begins, and the
    check. An image that does not lie on the others is left out, but for one
    that was laid ``by_hand``. With steps of 90° squares look alike both ways
    round: then each is laid finely, and the one that matches better is taken."""
    laying = _lay_one_way(totals, azimuths, by_hand or {}, 0, tell)
    if laying.clear < CLEAR:
        other = _lay_one_way(totals, azimuths, by_hand or {}, -laying.sense, tell)
        better = other.usual_match() - laying.usual_match()
        if better > FINELY:
            laying = other
        laying.clear = CLEAR if abs(better) > FINELY else laying.clear
    return laying


def _lay_one_way(
    totals: Sequence[np.ndarray], azimuths: Sequence[float | None], by_hand: dict[int, Place], sense: int,
    tell: Callable[[], None],
) -> Laying:
    """:func:`lay_on` with the azimuths counted anticlockwise (``sense`` 1), clockwise (-1), or as fits better (0)."""
    search = Level(totals, SEARCHED)
    turns, places = _roughly(search, azimuths, sense, tell)
    together = [i for i in _of_one_place(turns, bool(by_hand)) if i not in by_hand]
    laying = _as_typed(turns, [i for i in range(len(totals)) if i not in together and i not in by_hand])
    sure, unique = turns.joined(0, turns.sure), turns.joined(0, turns.unique)
    laying.unsure = tuple(i for i in together if i not in sure)
    laying.repeats = tuple(i for i in together if i not in unique)
    if 0 in laying.lost or len(together) + len(by_hand) < 3:
        return laying
    level = Level(totals, SETTLED_ON[0])

    def by_ecc(i: int, j: int, start: Place) -> Place:
        tell()
        better = _ecc(level.images[i], level.images[j], level.small(start))
        return start if better is None else level.full(better)

    if len(together) > 1 and (len(laying.unsure) + 1 < len(together) or turns.usual >= CHANCE):
        if len(together) > 2:
            level.clean({i: places[i] for i in together}, tell)
        places = _along(turns.tree(together), by_ecc, search)
        if not _settle_the_same(laying, level, places, tell):
            return laying
    else:  # nothing but noise: as typed
        places = {i: laying.places[i] for i in together}
    for j, given in by_hand.items():
        laying.places[j], bettered = _from_hand(level, places, j, given, by_ecc, tell)
        if bettered:
            places[j] = laying.places[j]
        else:
            laying.as_given += (j,)
    known = [j for j in by_hand if azimuths[j] is not None and azimuths[0] is not None]
    if known:  # they tell the way round, too
        off = {
            sense: max(abs(folded(laying.places[j].turn - sense * (azimuths[j] - azimuths[0]))) for j in known)
            for sense in (1, -1)
        }
        if abs(off[1] - off[-1]) > 2 * BESIDE:
            laying.sense, laying.clear = min(off, key=off.get), 1.0
    laying.judge(_Picture(level, places))
    return laying


def _settle_the_same(laying: Laying, level: Level, places: dict[int, Place], tell: Callable[[], None]) -> bool:
    """Settle ``places``, and leave out images that do not lie on the others
    in the end. False when image 1 is one, or fewer than three are left."""
    enough = min(3, len(places))
    while True:
        picture = _Picture(level, places)
        picture.settle(25, tell)
        places.update(picture.full_places())
        judged = picture.judged()
        matches = [match for match, _common, _apart in judged.values() if np.isfinite(match)]
        usual = float(np.median(matches)) if matches else 1.0
        bad = [
            i for i, (match, common, _apart) in judged.items()
            if not (match > FITS * usual and common > COVERS and places[i].stretch < STRETCHED)
        ]
        if not bad:
            break
        worst = 0 if 0 in bad else min(bad, key=lambda i: np.nan_to_num(judged[i][0], nan=-1.0))
        laying.lost = tuple(sorted((*laying.lost, worst)))
        places.pop(worst)
        if worst == 0 or len(places) < enough:
            return False
        level.clean(places, tell)
    for i, place in places.items():
        laying.places[i] = place
    return True


def _from_hand(
    level: Level, places: dict[int, Place], j: int, given: Place, by_ecc: Callable[[int, int, Place], Place],
    tell: Callable[[], None],
) -> tuple[Place, bool]:
    """(the place of image j, whether it was bettered) from three points given
    by hand: bettered by what the others ask for, when the image matches them
    and lies near these points in the end."""
    picture = _Picture(level, {**places, j: by_ecc(0, j, given)})
    picture.settle(15, tell, fixed=tuple(places))
    found, judged = picture.full_places()[j], picture.judged()
    size = max(level.shape) * level.f
    near = _farthest(given, found, size) < max(CLICKED * size, SHADOWS)
    others = [match for i, (match, _common, _apart) in judged.items() if i != j and np.isfinite(match)]
    good = judged[j][0] > max(FITS * float(np.median(others)) if len(others) > 1 else 0.0, CHANCE)
    return (found, True) if good and near and found.stretch < STRETCHED else (given, False)


def _of_one_place(turns: _Turns, from_the_first: bool = False) -> list[int]:
    """The images that show the place of image 1. One of another place matches
    no other image, or only those of that place. (When image 1 matches none,
    these are the others, unless asked for ``from_the_first``.)"""
    count = turns.count
    if not any(turns.sure(turns.link(i, j)) for j in range(count) for i in range(j)):
        return list(range(count))  # with so few marks nobody can tell
    fits = lambda link: link.value >= FITS * turns.usual
    together = turns.joined(0, fits)
    others = max((turns.joined(i, fits) for i in range(count)), key=len)
    return others if len(together) < 3 <= len(others) and not from_the_first else together


def _as_typed(turns: _Turns, lost: Sequence[int]) -> Laying:
    """The images turned back by their typed azimuths: so are shown those that lie nowhere."""
    typed = [0.0 if a is None else turns.sense * a for a in turns.azimuths]
    places = [Place(turn_matrix(a - typed[0]), np.zeros(2)) for a in typed]
    match, apart = ([np.nan] * turns.count for _ in range(2))
    return Laying(places, turns.sense, turns.clear, match, apart, tuple(sorted(lost)))


def settle(laying: Laying, totals: Sequence[np.ndarray], tell: Callable[[], None] = lambda: None) -> None:
    """The images laid on each other to a small part of a pixel, on images from
    which was taken what stays with the camera."""
    places = {i: place for i, place in enumerate(laying.places) if i not in laying.lost and i not in laying.as_given}
    size = max(totals[0].shape)
    for largest in [one for one in SETTLED_ON[1:] if size > one / 2] or SETTLED_ON[:1]:
        picture = _Picture(Level(totals, largest), places)
        picture.settle(8, tell)
        places = picture.full_places()
    for i, place in places.items():
        laying.places[i] = place
    laying.judge(picture)
