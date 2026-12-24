"""The direction and size of the magnetization in every pixel, from XMCD images
at several azimuths of the sample (Magnetism > Magnetization Map…, and
MagnetizationMap in the console). No Qt here.

The light's arrow is glued to each image. Turn the image back, and its arrow
turns with it. So each pixel has one XMCD value for every direction of the
light, and these lie on a wave: it is largest where the light goes along m.
The wave gives the direction, the size in the plane, and the part out of it.

How to use it
-------------
:func:`magnetization_map` does the whole: two datasets (w1 and w2, the two
helicities, a layer for each azimuth) and :class:`Settings` in, a
:class:`MagnetizationMap` out. The first time the images are laid on each
other, which takes seconds: not where a window waits. It tells
``progress(done, total)`` several times a second, which may raise to end it.
``roughly`` is told once on the way how the images lie (a :class:`Laying`).
Afterwards give the result as ``before``: a tick, an exchange, a rectangle, the
light, its angle, along or against and the limit then need a fraction of a
second. Other azimuths, places by hand or another flip ask for a new laying:
``before.laid.settings.lays_as(settings)`` is False then. That w1 and w2 are
still what they were is for the caller to look after: :func:`fingerprint` of
each against ``before.laid.fingerprints``.

What cannot be done raises :class:`Refused`, a ValueError whose text says what
to do instead. :func:`checked` refuses unfit datasets without any calculation.

The result has ``images``, a row for each layer of w1 (:class:`ImageRow`: used,
azimuth typed and found, its place, how far it is apart, match, contrast,
factor, noise, and where the light goes on the picture); the maps ``angle``,
``in_plane``, ``out`` (None without a rectangle), ``angle_error`` and
``misfit``; four ``answers`` (:class:`Answer`: a state GOOD, ORANGE or BLACK, a
value, notes, and a link with its layer); and ``unchecked``, what was taken from
the user and no image can check. The images laid on each other are
``result.laid.w1`` and ``w2``; their XMCD ``result.fitted.xmcd``, of the used
ones only, those of ``result.fitted.used``.

How things lie
--------------
All these arrays lie as the picture does that a window shows: row 0 at the top,
flipped where the settings say so, turned as image 1. (x, y) in pixels from its
middle, y up, are a place on it. What the user gives in pixels (rectangles,
places by hand) and what is saved count in the pixels of w1 as it is stored;
:class:`View`, ``result.laid.view``, leads from one to the other. Directions
are degrees, anticlockwise from the right as seen. On the picture the light of
image i goes along ``images[i].light``; a direction of the map is that of the
lab, so it lies on the picture turned back by FoVRot: color wheel and arrows
start at -FoVRot. Images are counted from 0 here, and from 1 in all texts.

:func:`saved_maps` makes the datasets with their history, :func:`settings_from`
the settings again from that history, :func:`call_of` the console's line.

How it is done
--------------
1. The shift between the helicities of each azimuth, and their sum, on which
   the domains cannot be seen (:func:`lay_images`).
2. The turns: every image is compared with every other one, turned by any
   angle (:func:`lay_on`). What was typed is where the search begins, and the
   check: a mistyped azimuth does no harm.
3. Each image is laid on what all the others ask for, by shift, turn, scale and
   shear (:class:`_Picture`). What shadows hide, a shift of every image along its
   light, the domain walls tell (:mod:`pyathina.domain_shift`). Each image is
   moved once, from the pixels as measured.
4. The zero: places without magnetism, or all domains equally strong
   (:func:`zero_in_rectangles`, :func:`zero_from_domains`). One place alone is
   not checked by anything, two check each other. A spot that is wider with one
   helicity looks like magnetization out of the plane, a bowl of it. It is told,
   not taken off, as the sample could be so (:func:`bowl_of`).
5. The wave of every pixel by least squares, its error and its misfit
   (:func:`_fit_pixels`), and each image against the others (:func:`compared`).
6. The four answers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import blake2b

import cv2
import numpy as np
import xarray as xr
from scipy import ndimage
from scipy.special import chdtr, chdtri

from pyathina.direction_maps import FIRST_IMAGE, LAB, mark_direction_map, mark_size_map
from pyathina.domain_shift import common_shift
from pyathina.experiment import DRAWING_METADATA_KEY
from pyathina.formatting import same_unit
from pyathina.image_frame import TURN_LEFT_KEY, lie_alike
from pyathina.image_laying import (
    CLEAR,
    SETTLED_ON,
    TURNS,
    Laying,
    Level,
    Place,
    Scale,
    beyond_the_rim,
    blurred,
    disc,
    enlarged,
    folded,
    in_blocks,
    lay_on,
    light_spot,
    moved,
    reduced,
    settle,
)
from pyathina.image_operations import (
    ANGLE_UNITS,
    IMAGE_OPERATIONS_METADATA_KEY,
    RADIAN_UNITS,
    append_operation_name,
)
from pyathina.models import ImageStack
from pyathina.shift_measurement import plain_phase_correlation

# ----------------------------------------------------------------- the noise
APART = 3  # px: the noise is read from pixels that far apart; neighbours share it after a drift correction or a turn


class _Tiles:
    """A value for each tile of an image, and every pixel by straight lines
    between the middles of the tiles."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.shape = shape
        self.count = tuple(int(np.clip(n // 32, 1, 8)) for n in shape)
        self.down, self.across = (self._weights(n, count) for n, count in zip(shape, self.count))

    @staticmethod
    def _weights(n: int, count: int) -> np.ndarray:
        """(pixels, tiles): how much each tile counts in each pixel."""
        middles = (np.arange(count) + 0.5) * n / count - 0.5
        return np.stack([np.interp(np.arange(n), middles, one) for one in np.eye(count)], axis=1).astype(np.float32)

    def rows(self, values: np.ndarray, rows: slice = slice(None)) -> np.ndarray:
        return (self.down[rows] @ values.astype(np.float32)) @ self.across.T

    def scatter(self, values: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """For each tile the root mean square of its ``values`` (without a sign),
        which lie at these rows and columns, but for the few far away from the
        others. What a tile with too few does not know, its neighbour does."""
        tile = (rows * self.count[0] // self.shape[0]) * self.count[1] + columns * self.count[1] // self.shape[1]
        order = np.lexsort((values, tile))
        values, starts = values[order], np.searchsorted(tile[order], np.arange(self.count[0] * self.count[1] + 1))
        result = np.full(self.count[0] * self.count[1], np.nan)
        for k, (first, last) in enumerate(zip(starts[:-1], starts[1:])):
            if last - first >= 60:
                own = values[first:last]
                near = own[: np.searchsorted(own, 3.0 * own[int(0.6827 * own.size)])]  # 3 sigma
                result[k] = np.sqrt(np.mean(near**2)) / 0.9866
        result = result.reshape(self.count)
        unknown = np.isnan(result)
        if unknown.any() and not unknown.all():
            nearest = ndimage.distance_transform_edt(unknown, return_distances=False, return_indices=True)
            result = result[tuple(nearest)]
        return result


def noise_in_tiles(xmcd: np.ndarray, total: np.ndarray, tiles: _Tiles) -> np.ndarray:
    """The noise of an XMCD image, read from the image itself: from pixels
    APART from each other, away from walls. Where less light is there is more
    of it, as counted electrons have: what is given for each tile is the noise
    times the square root of the brightness ``total``. (It need not be the same
    in all tiles: a flat field hides how many electrons were counted.)"""
    known = np.isfinite(xmcd) & (total > 0)
    slow = blurred(np.where(known, xmcd, 0.0).astype(np.float32), 3.0)
    known = cv2.erode(known.astype(np.uint8), np.ones((11, 11), np.uint8), borderValue=0).astype(bool)
    step = max(1, int(np.sqrt(known.size / 200_000)))
    values, rows, columns = [], [], []
    for a, b in ((np.s_[:-APART], np.s_[APART:]), (np.s_[:, :-APART], np.s_[:, APART:])):
        both = (known[a] & known[b])[::step, ::step]
        row, column = np.nonzero(both)
        if row.size < 100:
            continue
        pick = lambda image: (image[a][::step, ::step][both], image[b][::step, ::step][both])
        (one, other), (light, light2), (near, near2) = pick(xmcd), pick(total), pick(slow)
        shot = np.sqrt(1 / light + 1 / light2)
        steep = np.abs(near - near2) / shot
        flat = steep < 3.0 * np.percentile(steep, 20)
        values.append((np.abs(one - other) / shot)[flat])
        rows.append(row[flat] * step)
        columns.append(column[flat] * step)
    if not values:
        return np.full(tiles.count, np.nan)
    return tiles.scatter(np.concatenate(values), np.concatenate(rows), np.concatenate(columns))


# ------------------------------------------------------- what the user gives
Rectangle = tuple[int, int, int, int]  # x, y, width, height in pixels of w1's first image, as Crop takes them
Points = tuple[tuple[float, float], ...]  # three places (x, y) in pixels
GRAZING_MOST = 80.0  # degrees above the surface: from there on every azimuth gives the same image


TWO_AZIMUTHS = (
    "Three different azimuths at least are needed: with two, a domain that points out of the surface looks like one that "
    "lies in it."
)


class Refused(ValueError):
    """What cannot be done, and what to do instead."""


@dataclass(frozen=True)
class Settings:
    """What the user gives. What is given for each image has one entry for
    each layer of w1, or none at all."""

    azimuths: tuple[float | None, ...] = ()  # degrees, as typed; None: not typed
    light: float = 0.0  # where the light goes in the lab: 0 to the right, 90 up
    grazing: float = 16.0  # the angle between the light and the surface
    along: bool = True  # w1 is the brighter one where m points along the light
    zero: tuple[Rectangle, ...] = ()  # places without magnetism
    fov_rotation: float = 0.0
    flip_y: bool = True
    lab: bool = True  # False: FoVRot is not known, directions count on image 1 as it lies
    worst: float = 20.0  # directions known worse than this many degrees are left out
    used: tuple[bool, ...] = ()
    exchanged: tuple[bool, ...] = ()  # w1 and w2 change places in this image
    by_hand: tuple[tuple[Points, Points] | None, ...] = ()  # the same three places on image 1 and on this one
    way_before: int = 0  # which way the azimuths counted the last time (1: anticlockwise), 0: not known

    def lays_as(self, other: Settings) -> bool:
        """Whether the images lie on each other as with the ``other`` settings.
        All else (a tick, a rectangle, the light ...) moves no image."""
        return (self.azimuths, self.flip_y, self.by_hand) == (other.azimuths, other.flip_y, other.by_hand)

    def check(self, count: int, shape: tuple[int, int]) -> None:
        """Refuse what cannot be, for ``count`` images of ``shape``."""
        for what, given in (("azimuths", self.azimuths), ("ticks", self.used), ("exchanges", self.exchanged),
                            ("places by hand", self.by_hand)):
            if given and len(given) != count:
                raise Refused(f"There are {count} images, but {len(given)} {what}: one is needed for each.")
        if self.by_hand and self.by_hand[0] is not None:
            raise Refused("Image 1 is the one that the others are laid on: it has no places by hand.")
        if any(a is not None and not np.isfinite(a) for a in (*self.azimuths, self.light, self.fov_rotation)):
            raise Refused("An angle must be a number of degrees.")
        if not 0.0 < self.grazing < GRAZING_MOST:
            above = self.grazing >= GRAZING_MOST
            raise Refused(
                f"With the light {_degrees(self.grazing)} above the surface every azimuth gives the same image: it shows "
                "nothing of the magnetization in the plane. The map needs light at a small angle to the surface."
                if above else "The angle between the light and the surface must be above 0°."
            )
        if not 0.0 < self.worst <= 180.0:
            raise Refused("The limit for the directions that are left out must be between 0 and 180°.")
        for x, y, width, height in self.zero:
            if width < 3 or height < 3 or x < 0 or y < 0 or x + width > shape[1] or y + height > shape[0]:
                raise Refused(
                    f"The rectangle ({x}, {y}, {width}, {height}) is not inside the image of {shape[1]} × {shape[0]} "
                    "pixels, or smaller than 3 × 3."
                )


@dataclass(frozen=True)
class View:
    """From the arrays of a stack to the picture, in which row 0 is at the top
    as a window shows it, flipped where asked; and back. An axis that runs from
    high to low is shown the other way round."""

    flip_y: bool = False
    rows_turned: bool = False  # y runs from high to low
    columns_turned: bool = False

    def picture(self, images: np.ndarray) -> np.ndarray:
        """The images of a stack as the picture shows them (no copy)."""
        return images[..., :: -1 if self.rows_turned != self.flip_y else 1, :: -1 if self.columns_turned else 1]

    def stored(self, images: np.ndarray) -> np.ndarray:
        """Images that lie as the picture, in the order of the stack's axes: as
        the maps are saved (no copy)."""
        return images[..., :: -1 if self.rows_turned else 1, :: -1 if self.columns_turned else 1]

    def _signs(self) -> np.ndarray:
        """What turns a step of columns and rows into one of x and y (up) on the picture."""
        return np.diag([-1.0 if self.columns_turned else 1.0, 1.0 if self.rows_turned != self.flip_y else -1.0])

    def places(self, pixels: Sequence, shape: tuple[int, int]) -> np.ndarray:
        """Pixels (column, row) of the stack as places on the picture, from its middle."""
        return (np.asarray(pixels, dtype=np.float64) - [(shape[1] - 1) / 2, (shape[0] - 1) / 2]) @ self._signs()

    def pixels(self, places: Sequence, shape: tuple[int, int]) -> np.ndarray:
        """The other way round: places on the picture as pixels (column, row) of the stack."""
        return np.asarray(places, dtype=np.float64) @ self._signs() + [(shape[1] - 1) / 2, (shape[0] - 1) / 2]

    def rectangle(self, rectangle: Rectangle, shape: tuple[int, int]) -> Rectangle:
        """A rectangle in the pixels of the stack, on the picture; and one on the picture in those of the stack."""
        x, y, width, height = rectangle
        x = shape[1] - x - width if self.columns_turned else x
        return (x, shape[0] - y - height if self.rows_turned != self.flip_y else y, width, height)

    def matrix(self, place: Place, shape: tuple[int, int]) -> list[list[float]]:
        """Where the pixels of an image go on image 1, as the console's Warp
        takes it: (x, y) goes to (a x + b y + c, d x + e y + f), in the pixels
        of the stack as it is stored."""
        signs, middle = self._signs(), np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2])
        back = place.back()
        linear = signs @ back.linear @ signs
        shift = middle - linear @ middle + signs @ back.shift
        return [[float(linear[k, 0]), float(linear[k, 1]), float(shift[k])] for k in range(2)]


@dataclass
class Laid:
    """w1 and w2 of every image laid on image 1, each moved once, from the
    pixels as they were measured. The arrays lie as the picture does: seen as
    in a window, and flipped where asked."""

    w1: np.ndarray  # (images, rows, columns)
    w2: np.ndarray
    laying: Laying
    pairs: np.ndarray  # (images, 2): how far w2 lay from w1, x and y (up), in pixels
    noise: np.ndarray  # (images, tiles, tiles): of the XMCD, see noise_in_tiles
    doubt: np.ndarray  # for the same tiles: how far the XMCD may be off besides, see light_that_stayed
    tiles: _Tiles
    settings: Settings = Settings()  # those they were laid with
    view: View = View()
    fingerprints: tuple[str, str] = ("", "")  # of w1 and w2 as they were

    @property
    def shape(self) -> tuple[int, int]:
        return self.w1.shape[1:]


# -------------------------------------------------------------------- the zero
ROUND = 0.9  # of the pixels must lie on the circle of equally strong domains
ALL_ROUND = 0.025  # the spread of their directions (circle_of): two opposite ones and the walls between have less
SLOPE = 0.01  # XMCD from the middle to the edge: the slope that may be there before anything is known


@dataclass
class Zero:
    """What makes the XMCD zero where nothing is magnetized: a factor for w2
    in each image, and a slope that stays with the camera."""

    how: str  # "rectangles", "domains" (all equally strong) or "unknown"
    offsets: np.ndarray  # the XMCD of each image where nothing is magnetized, with factor 1
    slope: np.ndarray = field(default_factory=lambda: np.zeros(2))  # from the middle to the edge, x and y (up)
    besides: np.ndarray | None = None  # by how much the slope changed the offsets
    error: np.ndarray | None = None  # of the XMCD of each image
    left: float = 0.0  # what the rectangles still differ by
    within: float = 0.0  # what the XMCD varies by inside the worst of them, beyond the noise
    alone: float = 0.0  # how strongly the XMCD of one rectangle varies against the others, which are alike

    @property
    def factors(self) -> np.ndarray:
        return np.exp(2.0 * self.offsets)


def _mean_error(values: np.ndarray) -> float:
    """The standard error of a mean, from the means of blocks of 4 x 4
    pixels: neighbours share noise after a drift correction or a turn."""
    ny, nx = (n // 4 * 4 for n in values.shape)
    blocks = values[:ny, :nx].reshape(ny // 4, 4, nx // 4, 4).swapaxes(1, 2).reshape(-1, 16)
    means = blocks[np.isfinite(blocks).all(axis=1)].mean(axis=1) if ny and nx else np.empty(0)
    if means.size >= 6:
        return float(means.std(ddof=1) / np.sqrt(means.size))
    known = values[np.isfinite(values)]
    return float(2.0 * known.std() / np.sqrt(max(known.size, 1)))


def _varies_by(images: Sequence[np.ndarray]) -> float:
    """How far the XMCD in one rectangle (of each image) is from the same
    everywhere: of the means of 3 x 3 parts, root mean square, without the
    noise. Where a part of the rectangle lies on a domain it is a large one."""
    found = 0.0, 0.0
    for image in images:
        parts = [part for row in np.array_split(image, 3) for part in np.array_split(row, 3, axis=1)]
        means = [part[np.isfinite(part)].mean() for part in parts if np.isfinite(part).sum() > part.size / 2]
        if len(means) > 2:
            noise = float(np.mean([_mean_error(part) ** 2 for part in parts if np.isfinite(part).any()]))
            found = found[0] + float(np.var(means)), found[1] + noise
    varies, noise = (one / max(len(images), 1) for one in found)
    return float(np.sqrt(varies - noise)) if varies > 2.0 * noise else 0.0


def light_vectors(turned: Sequence[float]) -> np.ndarray:
    """The three waves of an image that was turned back by ``turned`` degrees:
    the light's arrow is glued to the image, so it turns with it. X, the XMCD of
    a pixel, is a*cos + b*sin + c: (a, b) points along the magnetization in the
    plane, counted from the light on image 1; c is the part out of the plane."""
    t = np.radians(np.asarray(turned, dtype=np.float64))
    return np.column_stack([np.cos(t), np.sin(t), np.ones(t.size)])


def circle_of(vectors: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """(middle, radius, share, spread) of the circle on which vectors (2 x
    pixels) lie: ``share`` of them lie on it, ``spread`` says whether they lie
    round it (0: all in one or two directions, which many circles go through).
    None lie on it when more are far outside than inside. Of a film only walls
    are off, and inside; but a circle through the noise of bare ground and a few
    islands has the other islands outside."""
    from scipy.optimize import least_squares

    v = vectors[:, :: max(1, vectors.shape[1] // 20_000)].astype(np.float64)
    start, *_ = np.linalg.lstsq(np.column_stack([2 * v[0], 2 * v[1], np.ones(v.shape[1])]), (v**2).sum(axis=0), rcond=None)
    radius = np.sqrt(max(start[2] + start[0] ** 2 + start[1] ** 2, 1e-30))
    away = lambda p: np.hypot(v[0] - p[0], v[1] - p[1]) - p[2]
    best = min(
        (least_squares(away, [*middle, size], loss="soft_l1", f_scale=0.1 * size) for middle, size in (
            (start[:2], radius), ((0.0, 0.0), float(np.median(np.hypot(*v)))),
        ) if size > 0), key=lambda one: one.cost,
    )
    middle, radius = best.x[:2], abs(float(best.x[2]))
    off = v - middle[:, None]
    far = np.hypot(*off)
    on = np.abs(far - radius) < 0.3 * radius
    if not on.any() or np.mean(far > 1.3 * radius) > np.mean(far < 0.7 * radius) + 0.01:
        return middle, radius, 0.0, 0.0
    ways = np.stack([off[0] / far, off[1] / far, np.ones(far.size)])[:, on]
    return middle, radius, float(on.mean()), float(np.linalg.eigvalsh(ways @ ways.T / on.sum())[0])


# --------------------------------------------------------------------- the fit
WORST_SPREAD = 200.0  # condition of the light's directions: beyond it nothing is told apart


class _Fits:
    """The least-squares solution of a pixel for each combination of the
    images that it can have (a bit for each)."""

    def __init__(self, ways: np.ndarray) -> None:
        self.ways, self.known = ways, {}

    def __call__(self, code: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(3 x images: what makes a, b and c of the XMCD; for each image how
        much of its noise is left as misfit); None with fewer than three."""
        if code not in self.known:
            use = [k for k in range(len(self.ways)) if code >> k & 1]
            found = None
            if len(use) >= 3 and np.linalg.cond(self.ways[use]) < WORST_SPREAD:
                inverse = np.linalg.pinv(self.ways[use])
                solve, left = np.zeros((3, len(self.ways))), np.zeros(len(self.ways))
                solve[:, use] = inverse
                if len(use) > 3:  # (three always fit)
                    left[use] = 1.0 - np.einsum("ia,ai->i", self.ways[use], inverse)
                found = solve.astype(np.float32), np.maximum(left, 0.0).astype(np.float32)
            self.known[code] = found
        return self.known[code]


@dataclass
class Fitted:
    """The waves of every pixel, and what their fit leaves."""

    used: list[int]
    turned: np.ndarray  # by how many degrees each used image was turned back
    zero: Zero
    xmcd: np.ndarray  # (used images, rows, columns)
    waves: np.ndarray  # a, b and c of every pixel, see light_vectors
    error: np.ndarray  # of the direction, degrees
    vague: np.ndarray  # its noise along itself over the length of the vector, as degrees
    misfit: np.ndarray  # times the noise, over MISFIT_OVER pixels around
    own_misfit: np.ndarray  # the square of it, for each pixel by itself
    steep: np.ndarray  # how much the wave or the brightness changes near a pixel: at walls, and at edges of the sample
    noise: np.ndarray  # of the XMCD of each used image
    uneven: float  # how large what is not known of the light's spot is, times the noise
    contrast: list[float] = field(default_factory=list)
    whole: float = np.nan  # the misfit of all pixels, times the noise
    unfit: float = 0.0  # the share of the pixels that lie where nothing fits
    bowl: tuple[float, float, float] = (0.0, 0.0, 0.0)  # in the part out of the plane, see bowl_of
    odd: list[int] = field(default_factory=list)  # (places in used) images that do not fit the others
    swapped: list[int] = field(default_factory=list)  # of which one may have w1 and w2 exchanged
    instead: tuple[int, int] | None = None  # one that the user exchanged, and one that would fit as well
    together: list[int] = field(default_factory=list)  # with w1 and w2 exchanged in all of these it would fit as well
    key: tuple = ()  # what it was made with


MISFIT_OVER = 11  # px


def _fit_pixels(laid: Laid, used: list[int], exchanged: Sequence[bool], zero: Zero) -> Fitted:
    ny, nx = laid.shape
    count = len(used)
    turned = np.array([-laid.laying.places[i].turn for i in used])
    fits = _Fits(light_vectors(turned))
    ways = fits.ways.astype(np.float32)
    xmcd = np.empty((count, ny, nx), np.float32)
    waves = np.full((3, ny, nx), np.nan, np.float32)
    own = np.zeros((3, ny, nx), np.float32)  # the variances of a and b, and their covariance
    left, expected, bright = (np.zeros((ny, nx), np.float32) for _ in range(3))
    noise, doubt = ([one[i] ** 2 for i in used] for one in (laid.noise, laid.doubt))
    offset = np.zeros(count) if zero.error is None else np.asarray(zero.error) ** 2
    factors = zero.factors.astype(np.float32)
    slopes = [_slope_on(laid, i, zero.slope) for i in used] if np.any(zero.slope) else None

    def rows(first: int, last: int) -> None:
        part = slice(first, last)
        x, spread = xmcd[:, part], np.empty((count, last - first, nx), np.float32)
        code = np.zeros((last - first, nx), np.int64)
        for k, i in enumerate(used):
            a, b = (laid.w2, laid.w1) if exchanged[i] else (laid.w1, laid.w2)
            a, b = a[i, part], factors[k] * b[i, part]
            if slopes is not None:
                b = b * (slopes[k][0][part, None] * slopes[k][1][None, :])
            total = a + b
            with np.errstate(all="ignore"):
                x[k] = (a - b) / total
                spread[k] = laid.tiles.rows(noise[k], part) / total
                spread[k] += laid.tiles.rows(doubt[k], part) + np.float32(offset[k])
                known = (total > 0) & (np.abs(x[k]) <= 1.0)
            x[k][~known] = np.nan
            code |= known.astype(np.int64) << k
            bright[part] += np.where(known, total, 0.0)
        for one in np.unique(code):
            fit = fits(int(one))
            if fit is None:
                continue
            solve, leaves = fit
            at = code == one
            everywhere = bool(at.all())
            values = x.reshape(count, -1) if everywhere else np.nan_to_num(x[:, at])
            var = spread.reshape(count, -1) if everywhere else np.nan_to_num(spread[:, at], nan=0.0, posinf=0.0)
            m = solve @ values
            rest = (values - ways @ m) * (leaves > 0)[:, None]
            found = (
                *m, (solve[0] ** 2) @ var, (solve[1] ** 2) @ var, (solve[0] * solve[1]) @ var,
                np.einsum("ip,ip->p", rest, rest), leaves @ var,
            )
            for target, value in zip((*waves[:, part], *own[:, part], left[part], expected[part]), found):
                if everywhere:
                    target[...] = value.reshape(target.shape)
                else:
                    target[at] = value

    in_blocks(rows, (ny, nx))
    around = lambda image: cv2.blur(image, (MISFIT_OVER, MISFIT_OVER), borderType=cv2.BORDER_CONSTANT)
    with np.errstate(all="ignore"):
        checked, own_misfit = around(expected), left / expected
        misfit = np.where(checked > 0, np.sqrt(around(left) / checked), np.float32(np.nan))
    # An image that is apart by a little counts its slopes as noise. Where that cannot be told it is a pixel or more.
    large = max(1.0, max(laid.shape) / 512)
    apart = np.nan_to_num([laid.laying.apart[i] for i in used], nan=large)
    full = fits((1 << count) - 1)[0]
    weights = np.einsum("ai,bi,i,ic,id->abcd", full[:2], full[:2], apart**2 / 2, ways, ways).astype(np.float32)
    # A shift that all share on the camera, which shadows hide, does more than that: beside a wall between up and down
    # it looks like magnetization across the wall. (2 parts, 2 ways of the shift, 3 parts, slope to the right and up.)
    hidden = float(np.nan_to_num(laid.laying.hidden, nan=2.0 * large))
    back = np.array([np.linalg.inv(laid.laying.places[i].linear) for i in used])
    shared = (hidden * np.einsum("ai,ic,idj->ajcd", full[:2], ways, back)).astype(np.float32)
    error, vague = np.empty((ny, nx), np.float32), np.empty((ny, nx), np.float32)
    # The slopes of blurred waves, over as far as the images may be off: the noise of single pixels is no wall. (Beside a
    # gap it is steep: its border is not known well.)
    smooth = np.stack([blurred(np.nan_to_num(one), max(1.0, hidden / 2.0)) for one in waves])

    def told(first: int, last: int) -> None:
        above, below = max(first - 1, 0), min(last + 1, ny)
        near = smooth[:, above:below]
        down, across = (np.zeros((3, last - first, nx), np.float32) for _ in range(2))
        inner = slice(max(first, 1), min(last, ny - 1))  # the outermost rows and columns have no slope
        at = slice(inner.start - above, inner.stop - above)
        down[:, inner.start - first:inner.stop - first] = 0.5 * (
            near[:, at.start + 1:at.stop + 1] - near[:, at.start - 1:at.stop - 1]
        )
        own_rows = near[:, first - above:last - above]
        across[:, :, 1:-1] = 0.5 * (own_rows[:, :, 2:] - own_rows[:, :, :-2])
        steep = {
            (c, d): down[c] * down[d] + across[c] * across[d] for c in range(3) for d in range(c, 3)
        }
        share = [[
            sum(shared[a, j, c, 0] * across[c] - shared[a, j, c, 1] * down[c] for c in range(3)) for j in range(2)
        ] for a in range(2)]
        both = []
        for k, (a, b) in enumerate(((0, 0), (1, 1), (0, 1))):
            total = own[k, first:last].copy()
            for (c, d), value in steep.items():
                total += (weights[a, b, c, d] + (weights[a, b, d, c] if c != d else 0)) * value
            both.append(total + share[a][0] * share[b][0] + share[a][1] * share[b][1])
        a, b = waves[0, first:last], waves[1, first:last]
        with np.errstate(all="ignore"):
            more = np.degrees(np.fmax(misfit[first:last], 1.0)) / (a * a + b * b)
            error[first:last] = more * np.sqrt(np.maximum(b * b * both[0] + a * a * both[1] - 2 * a * b * both[2], 0))
            vague[first:last] = more * np.sqrt(np.maximum(a * a * both[0] + b * b * both[1] + 2 * a * b * both[2], 0))

    in_blocks(told, (ny, nx))
    typical = [float(np.sqrt(np.median(laid.tiles.rows(noise[k])[::8, ::8] / np.nanmedian(
        (laid.w1[i] + laid.w2[i])[::8, ::8])))) for k, i in enumerate(used)]
    uneven = float(np.sqrt(np.mean(doubt)) / max(np.mean(typical), 1e-12))
    # An image that is off by a little is off in its XMCD where the wave is steep. So it is where the brightness is, as
    # w1 and w2 do not lie on each other quite; there by half of the slope of the logarithm.
    bright = blurred(bright, 1.0)
    slopes = lambda image: sum(cv2.Sobel(image, cv2.CV_32F, *way, ksize=1) ** 2 for way in ((1, 0), (0, 1)))
    steep = sum(map(slopes, smooth)) + slopes(bright) / np.maximum(4.0 * bright**2, 1e-30)
    steep = cv2.dilate(steep, np.ones((5, 5), np.uint8))
    return Fitted(used, turned, zero, xmcd, waves, error, vague, misfit, own_misfit, steep, np.array(typical), uneven)


def _slope_on(laid: Laid, i: int, slope: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The factor of w2 that takes a slope off image i, which lay on the camera
    as it was measured: one for each row, times one for each column."""
    ny, nx = laid.shape
    place, size = laid.laying.places[i], min(ny, nx) / 2
    along = 2.0 * (np.asarray(slope) @ place.linear) / size  # (the XMCD is half the logarithm of the ratio)
    x, y = np.arange(nx) - (nx - 1) / 2, (ny - 1) / 2 - np.arange(ny)
    shift = 2.0 * float(np.asarray(slope) @ place.shift) / size
    return np.exp(along[1] * y + shift).astype(np.float32), np.exp(along[0] * x).astype(np.float32)


def _parts(laid: Laid, i: int, exchanged: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    """w1 and w2 of image i, which change places where they were exchanged."""
    return (laid.w2[i], laid.w1[i]) if exchanged[i] else (laid.w1[i], laid.w2[i])


def zero_in_rectangles(laid: Laid, used: list[int], exchanged: Sequence[bool], rectangles: Sequence[Rectangle]) -> Zero:
    """The zero from places without magnetism (rectangles on the picture).
    With one, each image gets an offset. With two or more, a slope that stays
    with the camera is found as well: the helicities do not light the sample
    quite alike, and turned back with each image such a slope looks like a
    vortex, or a star, that fits perfectly."""
    count, size = len(used), min(laid.shape) / 2
    ways, values, weights, table, within = [], [], [], np.full((len(rectangles), count), np.nan), 0.0
    for r, (x, y, width, height) in enumerate(rectangles):
        there = []
        area = np.s_[y:y + height, x:x + width]
        middle = np.array([x + (width - 1) / 2 - (laid.shape[1] - 1) / 2, (laid.shape[0] - 1) / 2 - y - (height - 1) / 2])
        for k, i in enumerate(used):
            a, b = (image[area].astype(np.float64) for image in _parts(laid, i, exchanged))
            known = np.isfinite(a) & np.isfinite(b)
            if np.count_nonzero(known) < max(0.5 * known.size, 9):
                continue
            mean_a, mean_b = a[known].mean(), b[known].mean()
            if mean_a <= 0 or mean_b <= 0:
                raise Refused(f"There is no light in the rectangle on image {i + 1}: draw it on another place.")
            factor = mean_a / mean_b
            x_there = np.where(known, (a - factor * b) / (a + factor * b), np.nan)
            place = laid.laying.places[i]
            ways.append([*np.eye(count)[k], *((place.linear @ middle + place.shift) / size)])
            values.append(0.5 * np.log(factor))
            weights.append(1.0 / max(_mean_error(x_there), 1e-7))
            table[r, k] = values[-1]
            there.append(x_there)
        within = max(within, _varies_by(there))
    seen = np.isfinite(table).any(axis=0)
    if not seen.all():
        raise Refused(
            f"The rectangle is not on image {used[int(np.argmin(seen))] + 1} once this is turned back: "
            "draw one nearer to the middle."
        )
    ways, values, weights = np.array(ways), np.array(values), np.array(weights)
    several = len(rectangles) > 1
    if not several:
        return Zero("rectangles", values, error=1.0 / weights, within=within)
    # Rectangles close to each other hardly know a slope: a large one is not believed then.
    square = (ways.T * weights**2) @ ways + np.diag([0.0] * count + [SLOPE**-2] * 2)
    spread = np.linalg.inv(square)
    solved = spread @ (ways.T * weights**2) @ values
    left = values - ways @ solved
    corners = 0.7 * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
    error = np.zeros(count)
    for k in range(count):
        where = np.column_stack([np.broadcast_to(np.eye(count)[k], (len(corners), count)), corners])
        error[k] = np.sqrt(np.mean(np.einsum("pi,ij,pj->p", where, spread, where)))
    freedom = max(len(values) - count - 2, 1)
    return Zero(
        "rectangles", solved[:count], solved[count:], solved[:count] - np.nanmean(table, axis=0), error,
        float(np.sqrt(np.sum(left**2) / freedom)), within, _alone(table),
    )


def _alone(table: np.ndarray) -> float:
    """How strongly the XMCD of one rectangle (a row for each, a column for each
    image) rises and falls against that of the others, when these are alike. A
    domain in one of two rectangles looks just like a slope that stays with the
    camera."""
    most = 0.0
    for r, own in enumerate(table):
        others = np.delete(table, r, axis=0)
        both = np.isfinite(own) & np.isfinite(others).any(axis=0)
        if np.count_nonzero(both) < 3:
            continue
        mean = np.nanmean(others[:, both], axis=0)
        varies = float(np.std(own[both] - mean))
        if np.sqrt(np.nanmean((others[:, both] - mean) ** 2)) < 0.25 * varies:
            most = max(most, np.sqrt(2.0) * varies)
    return float(most)


def _waves_with_the_slope(laid: Laid, fitted: Fitted, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """The part in the plane of the waves of these pixels (2 x pixels), as it
    is with the slope that the rectangles gave left in the images."""
    ny, nx = laid.shape
    at = np.stack([columns - (nx - 1) / 2, (ny - 1) / 2 - rows]).astype(np.float64)
    places = [laid.laying.places[i] for i in fitted.used]
    taken = np.stack([
        fitted.zero.slope @ (place.linear @ at + place.shift[:, None]) / (min(ny, nx) / 2) for place in places
    ]) + fitted.zero.besides[:, None]
    return fitted.waves[:2, rows, columns] + np.linalg.pinv(light_vectors(fitted.turned))[:2] @ taken


def _some_pixels(images: Sequence[np.ndarray], most: int) -> np.ndarray:
    """(images x pixels): pixels spread over the picture that all images have."""
    step = max(1, int(np.ceil(np.sqrt(images[0].size / most))))
    some = np.stack([image[::step, ::step].ravel() for image in images])
    return some[:, np.isfinite(some).all(axis=0)].astype(np.float64)


def zero_from_domains(laid: Laid, used: list[int], exchanged: Sequence[bool]) -> Zero:
    """The zero of a film without a place that is not magnetic: when all its
    domains are equally strong in the plane, their vectors lie on a circle, and
    its middle is the zero. That is believed only where nearly all pixels lie
    on it, all round it, and it is much larger than the noise. Else the images
    are taken as they are, but for what no magnetization could make."""
    some = _some_pixels([_parts(laid, i, exchanged)[k] for k in (0, 1) for i in used], 60_000)
    first, second = some[: len(used)], some[len(used):]
    light = first + second
    good = (light > 0).all(axis=0)
    first, second, light = first[:, good], second[:, good], light[:, good]
    turned = [-laid.laying.places[i].turn for i in used]
    ways = light_vectors(turned)
    if first.shape[1] < 200:
        return Zero("unknown", np.zeros(len(used)))
    xmcd = (first - second) / light
    solve = np.linalg.pinv(ways)
    waves = solve @ xmcd
    rest = (xmcd - ways @ waves).mean(axis=1)
    noise = np.array([np.nanmedian(laid.noise[i]) for i in used]) / np.sqrt(np.median(light, axis=1))
    scatter = float(np.sqrt(np.mean((solve[:2] ** 2) @ noise**2)))
    middle, radius, share, spread = circle_of(waves[:2])
    if share > ROUND and spread > ALL_ROUND and radius > 5.0 * scatter:
        return Zero("domains", rest + ways @ [*middle, np.median(waves[2])])
    return Zero("unknown", rest)


# ------------------------------------------------- one image against the others
CONTRAST_OFF = 0.10  # a contrast this far from 1 is told
MISFIT_OFF = 1.5  # times the noise
UNFIT = 3.0  # times the noise, of one pixel: there an image shows something else
UNFIT_MOST = 0.05  # of the pixels: a domain that changed in one image is told, also when all the others fit
UNFIT_NOWHERE = 0.01  # of the pixels: less is none


def _misfit(ways: np.ndarray, x: np.ndarray, noise: np.ndarray) -> float:
    """What the fit leaves of ``x`` (images x pixels), in times of what the noise alone leaves."""
    left = np.eye(len(ways)) - ways @ np.linalg.pinv(ways)
    return float(np.sqrt(np.mean(np.sum((left @ x) ** 2, axis=0)) / np.sum(left**2 @ noise**2)))


SPOILED = 0.05  # of the pixels may lie on dirt or on a mark's edge without making an image a bad one
ENOUGH = 300  # pixels with magnetization
INSIDE = 0.4  # of these: the part farthest from walls and edges


def _magnetic(ways: np.ndarray, x: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """The pixels whose magnetization is clearly more than noise."""
    solve = np.linalg.pinv(ways)
    waves, inverse = solve @ x, np.linalg.inv((solve * noise**2) @ solve.T)
    return np.einsum("ip,ij,jp->p", waves, inverse, waves) > 25.0


def _pixels_that_tell(fitted: Fitted) -> tuple[np.ndarray, float]:
    """(images x pixels: the XMCD of pixels that tell whether the images fit
    together; the share of them that lie where nothing fits). Of the pixels with
    magnetization the part farthest from walls and edges: there they never fit
    quite, as they lie apart by a little, and as the bright and the dark side of
    an island mix with its inside. How well they lie is the first question, and
    this is the third."""
    step = max(1, int(np.ceil(np.sqrt(fitted.steep.size / 150_000))))
    x, steep, misfit = (one[..., ::step, ::step] for one in (fitted.xmcd, fitted.steep, fitted.own_misfit))
    known = np.isfinite(x).all(axis=0)
    magnetic = known.copy()
    magnetic[known] = _magnetic(light_vectors(fitted.turned), x[:, known].astype(np.float64), fitted.noise)
    if np.count_nonzero(magnetic) < ENOUGH / INSIDE:
        return x[:, known].astype(np.float64), 0.0
    inside = magnetic & (steep <= np.quantile(steep[magnetic], INSIDE))
    # Single pixels that do not fit lie on dirt, or at an edge. In a domain that changed nearly all do not.
    around = lambda where: cv2.blur(where.astype(np.float32), (7, 7), borderType=cv2.BORDER_CONSTANT)
    nothing_fits = around(inside & (misfit > UNFIT**2)) > 0.7 * around(inside)
    return x[:, inside].astype(np.float64), float(np.mean(nothing_fits[inside]))


def _telling_pixels(
    ways: np.ndarray, x: np.ndarray, noise: np.ndarray, magnetic: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """(the pixels that tell whether the images fit together, by how much too
    small their misfit is): those with magnetization (``magnetic``, or found
    here), where there are enough, without the few that fit worst. Dirt that a
    flat field would have taken away spoils some pixels, and not the map."""
    solve = np.linalg.pinv(ways)
    magnetic = _magnetic(ways, x, noise) if magnetic is None else magnetic
    if np.count_nonzero(magnetic) >= ENOUGH:
        x = x[:, magnetic]
    freedom = len(ways) - 3
    left = (((x - ways @ (solve @ x)) / noise[:, None]) ** 2).sum(axis=0)
    good = left <= np.quantile(left, 1.0 - SPOILED)
    # The noise alone has large misfits, too, which are cut off with the others.
    kept = chdtr(freedom + 2, chdtri(freedom, SPOILED)) / (1.0 - SPOILED)
    return x[:, good], float(np.sqrt(kept))


def _against(ways: np.ndarray, x: np.ndarray, noise: np.ndarray, i: int, rest: list[int]) -> tuple[float, float]:
    """(contrast, offset) of image i against what the images ``rest`` ask for:
    the line through both, which have noise of their own, each as much of it."""
    way = ways[i] @ np.linalg.pinv(ways[rest])
    asked = way @ x[rest]
    noise_asked, own = float(np.sum(way**2 * noise[rest] ** 2)), float(noise[i] ** 2)
    (spread_asked, both), (_both, spread) = np.cov(asked, x[i], bias=True)
    if spread_asked < 1.5 * noise_asked:  # nothing but noise
        return np.nan, np.nan
    if spread < 1.2 * own or both == 0:  # an image without contrast
        contrast = float(both / (spread_asked - noise_asked))
        return contrast, float(x[i].mean() - contrast * asked.mean())
    if both**2 < 0.1 * (spread_asked - noise_asked) * spread:  # it shows something else
        return np.nan, np.nan
    share = own / noise_asked
    more = spread - share * spread_asked
    contrast = float((more + np.sqrt(more**2 + 4.0 * share * both**2)) / (2.0 * both))
    return contrast, float(x[i].mean() - contrast * asked.mean())


def compared(turned: Sequence[float], x: np.ndarray, noise: np.ndarray) -> tuple[list[float], float, list[int]]:
    """Each image against the others: (contrasts, the misfit of all in times of
    the noise, the images that do not fit). Contrast 1: the image is as the
    others ask for; -1: w1 and w2 are exchanged in it. Which image does not fit
    is told by the misfit without it, or, of four images, once its contrast is
    put right. The others are then compared without it."""
    ways, count = light_vectors(turned), len(x)
    if count < 4 or x.shape[1] < 50:
        return [np.nan] * count, np.nan, []
    x, small = _telling_pixels(ways, x, noise)
    misfit = lambda images, x, noise: _misfit(ways[images], x, noise) / small
    good, odd = list(range(count)), []
    fits = lambda images: np.linalg.svd(ways[images], compute_uv=False)[-1] > 0.05
    whole = misfit(good, x, noise)
    while len(good) > 3:
        now, tries = misfit(good, x[good], noise[good]), []
        for i in good:
            rest = [j for j in good if j != i]
            if not fits(rest):
                continue
            contrast, offset = _against(ways, x, noise, i, rest)
            if len(rest) > 3:
                left = misfit(rest, x[rest], noise[rest])
            elif abs(contrast) > 0.3:
                y, s, k = x[good].copy(), noise[good].copy(), good.index(i)
                y[k], s[k] = (y[k] - offset) / contrast, s[k] / abs(contrast)
                left = misfit(good, y, s)
            else:
                continue
            tries.append((left, i, contrast))
        if not tries:
            break
        left, worst, contrast = min(tries)
        others = sorted(one[0] for one in tries)[1] if len(tries) > 1 else np.inf
        off = not abs(contrast - 1.0) <= CONTRAST_OFF
        clearly = left < 1 + 0.5 * (now - 1) and others - left > 0.25 * (now - 1)
        if not (now > 1.05 and (now > MISFIT_OFF or off) and clearly):
            break
        odd.append(worst)
        good.remove(worst)
    contrasts = []
    for i in range(count):
        rest = [j for j in good if j != i]
        contrasts.append(_against(ways, x, noise, i, rest)[0] if len(rest) >= 3 and fits(rest) else np.nan)
    return contrasts, whole, odd


IN_PLANE = 0.05  # of the part in the plane: a smaller one out of it is none
ONE_LINE = 10.0  # degrees: the light goes along the same line in two images, there or back


def exchanges_that_fit(
    turned: Sequence[float], x: np.ndarray, noise: np.ndarray, exchanged: Sequence[bool],
) -> tuple[list[int], tuple[int, int] | None, list[int]]:
    """(the images in one of which w1 and w2 may be exchanged, (an image that
    the user ``exchanged``, one that would fit as well in its place), images
    that could all be exchanged together). An exchange makes images fit that
    did not. Two may do so: with an azimuth every 90° the second and the
    fourth, and only one gives the right map. Three images fit in any case;
    there it tells when an exchange lays all the magnetization into the plane.
    Both together, the second and the fourth, make a mirrored map that fits as
    well as the right one, where nothing points out of the plane: so it is
    whenever the light goes along two lines only."""
    ways, count = light_vectors(turned), len(x)
    if x.shape[1] < 50:
        return [], None, []
    # The same pixels in every try: with a wrong exchange some have no wave left, but a large misfit.
    magnetic = ((x / noise[:, None]) ** 2).sum(axis=0) > 25.0 + 2.0 * count

    def off(*flipped: int) -> float:
        """How badly the images fit when these are exchanged."""
        signs = np.ones(count)
        signs[list(flipped)] = -1.0
        y = x * signs[:, None]
        if count > 3:
            some, small = _telling_pixels(ways, y, noise, magnetic)
            return _misfit(ways, some, noise) / small
        solve = np.linalg.pinv(ways)
        waves, own = solve @ y, (solve**2) @ noise**2
        in_plane = np.mean(waves[0] ** 2 + waves[1] ** 2) - own[0] - own[1]
        return float(np.sqrt(max(np.var(waves[2]) - own[2], 0.0) / max(in_plane, 1e-30)))

    now, together = off(), []
    swapped = []
    if now > (MISFIT_OFF if count > 3 else 4 * IN_PLANE):
        tries = {k: off(k) for k in range(count)}
        best = min(tries.values())
        most = IN_PLANE if count == 3 else 1.2 * best if best < max(1.2, 0.3 * now) else 0.0
        swapped = [k for k, one in tries.items() if one < most]
    elif count > 3:
        for k in (k for k in range(count) if exchanged[k]):
            for other in (j for j in range(count) if not exchanged[j]):
                if off(k, other) < max(1.2, 1.1 * now):
                    return [], (k, other), []
        beside = lambda k: np.abs(folded(2.0 * (np.asarray(turned) - turned[k]))) / 2.0  # degrees between the lines
        others = np.flatnonzero(beside(0) > ONE_LINE)
        if others.size and np.all(beside(others[0])[others] < ONE_LINE) and off(*others) < max(1.2, 1.1 * now):
            together = [int(k) for k in others]
    return swapped, None, together


def times_noisier(turned: Sequence[float]) -> tuple[float, float]:
    """How much noisier these directions of the light make the map than as many
    evenly round the circle: (in the plane, its worst direction; out of it)."""
    ways = light_vectors(turned)
    even = light_vectors(np.arange(len(ways)) * 360.0 / len(ways))
    own, best = (np.linalg.inv(one.T @ one) for one in (ways, even))
    return float(np.sqrt(np.linalg.eigvalsh(own[:2, :2])[-1] / best[0, 0])), float(np.sqrt(own[2, 2] / best[2, 2]))


# ------------------------------------------------------------- the four answers
GOOD, ORANGE, BLACK = "good", "orange", "black"  # black: nothing can check it
MARKS = {GOOD: "✓", ORANGE: "!", BLACK: "–"}
BY_CHANCE = 0.02  # so often a warning may be wrong
APART_MOST = 0.5  # px
MATCH_LEAST = 0.7  # of the usual match
AZIMUTH_OFF = 2.0  # degrees between typed and found
NOISIER = 2.0  # times an even circle
LAY_BY_HAND, EXCHANGE = "Lay by Hand…", "Exchange"


@dataclass(frozen=True)
class Answer:
    """One of the four answers: how sure it is, the answer, and what else to
    say; ``link`` is what helps, for the layer ``layer`` (from 0)."""

    question: str
    state: str
    value: str
    notes: tuple[str, ...] = ()
    link: str = ""
    layer: int | None = None

    def __str__(self) -> str:
        return " | ".join((self.value, *self.notes))


@dataclass(frozen=True)
class ImageRow:
    """What is known of one image: a row of the table."""

    used: bool
    lost: bool  # it lies nowhere on the others
    typed: float | None  # its azimuth
    found: float  # the azimuth that the images say; the map takes this one
    apart: float  # px, from what the others ask for; NaN: cannot be told
    match: float
    contrast: float  # against the others; NaN: cannot be told
    factor: float  # of w2
    noise: float  # of its XMCD
    light: float  # where the light goes on the picture, once this image is turned back
    place: Place  # where it lies on image 1; View.matrix makes of it what the console's Warp takes
    exchanged: bool = False
    by_hand: bool = False


@dataclass
class MagnetizationMap:
    """The maps, as arrays that lie like the images of w1 (flipped, where
    asked), and what is to be said of them."""

    settings: Settings
    laid: Laid
    fitted: Fitted
    images: list[ImageRow]
    angle: np.ndarray  # degrees in the lab, -180 to 180; NaN where it is not known
    in_plane: np.ndarray  # in the unit of the XMCD: 0.05 is 5 %
    out: np.ndarray | None  # plus is out of the surface; None without a rectangle
    angle_error: np.ndarray  # degrees
    misfit: np.ndarray | None  # times the noise; None of three images
    signal: float  # the usual size of the magnetization, in the unit of the XMCD
    left_out: float  # the share of the pixels whose direction is not known well enough
    answers: tuple[Answer, Answer, Answer, Answer] = ()
    unchecked: tuple[str, ...] = ()

    @property
    def good(self) -> bool:
        """Whether no answer is orange."""
        return all(answer.state != ORANGE for answer in self.answers)


def _kept(fitted: Fitted, worst: float) -> np.ndarray:
    """Where the direction is known: to ``worst`` degrees, and in 4 of the 8
    pixels around, too. A pixel without magnetization in the plane is within
    the limit by chance, one of 70; four beside each other are not. (Where the
    images of a pixel do not go round the circle, noise makes long vectors in
    one direction, which seem to be known: a vector must be as much longer than
    the noise along itself.)"""
    with np.errstate(invalid="ignore"):
        known = ((fitted.error < worst) & (fitted.vague < worst)).astype(np.uint8)
    near = cv2.boxFilter(known, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) - known
    return (known > 0) & (near >= 4)


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _degrees(value: float, digits: int = 0) -> str:
    return _minus(f"{round(value, digits) + 0.0:.{digits}f}°")


def _images_named(layers: Sequence[int]) -> str:
    names = ", ".join(str(i + 1) for i in layers)
    return f"image {names}" if len(layers) == 1 else f"images {names}"


def _answering(question: str) -> Callable[..., Answer]:
    """What answers one question: ``say(state, value, *notes, link=..., layer=...)``."""
    return lambda state, value, *notes, link="", layer=None: Answer(question, state, value, notes, link, layer)


def about_the_images(laid: Laid, fitted: Fitted, fit: Answer) -> Answer:
    """1. Do the images lie on each other? ``fit``: the third answer. When four
    images or more fit together everywhere, each shows the same place. (On an
    array of squares half of them look like their neighbour by chance.)"""
    say, laying, used = _answering("Do the images lie on each other?"), laid.laying, fitted.used
    everywhere = fit.state == GOOD and fitted.unfit < UNFIT_NOWHERE
    lie = lambda layers: f"{_images_named(layers)} {'lies' if len(layers) == 1 else 'lie'}"
    if laying.lost:
        return say(
            ORANGE, f"{lie(laying.lost)} nowhere", "left out, the others are laid without it",
            link=LAY_BY_HAND, layer=laying.lost[0],
        )
    apart, match = np.array(laying.apart)[list(used)], np.array(laying.match)[list(used)]
    given = [i for i in used if i in laying.as_given]
    if given:
        return say(
            ORANGE, f"{lie(given)} as laid by hand", "does the sample stand still? athina cannot tell",
            link=LAY_BY_HAND, layer=given[0],
        )
    unknown = [i for i, one in zip(used, apart) if np.isnan(one) or i in laying.unsure]
    if unknown:
        return say(
            ORANGE, "cannot be told", f"too few marks on {_images_named(unknown)}", link=LAY_BY_HAND, layer=unknown[0],
        )
    beside = [i for i in used if i in laying.repeats]
    if beside and not everywhere:
        return say(
            ORANGE, "the pattern repeats", f"{_images_named(beside)} may lie one element beside the place",
            "do the marks and the dirt on the sample stand still?", link=LAY_BY_HAND, layer=beside[0],
        )
    if not np.isnan(laying.hidden):
        apart = np.hypot(apart, laying.hidden)
    k = int(np.argmax(apart))
    farthest = f"the farthest: image {used[k] + 1}"
    if apart[k] > APART_MOST:
        return say(
            ORANGE, f"{apart[k]:.1f} px apart", farthest, "each against all the others", link=LAY_BY_HAND, layer=used[k],
        )
    k = int(np.argmin(match))
    if match[k] < MATCH_LEAST * np.median(match):
        return say(
            ORANGE, f"image {used[k] + 1} matches badly", "is it of the same place, and in focus?",
            link=LAY_BY_HAND, layer=used[k],
        )
    within = f"within {max(0.1, np.ceil(apart.max() * 10 - 0.5) / 10):.1f} px"
    if np.isnan(laying.hidden):
        return say(BLACK, within, farthest, "but shadows can hide a shift along the light, and no domain wall tells it")
    return say(GOOD, within, farthest, "each against all the others, and the domain walls agree")


def found_azimuths(laying: Laying, typed: Sequence[float | None]) -> list[float]:
    """The azimuth of each image as the images say, counted as the typed ones
    are: from that of image 1, unless most of the others say that this one is
    mistyped. NaN for an image that lies nowhere."""
    turns = np.array([laying.sense * place.turn for place in laying.places])
    known = [i for i, a in enumerate(typed) if a is not None and i not in laying.lost]
    first = typed[0] if typed[0] is not None else 0.0
    others = np.array([folded(typed[i] - turns[i] - first) for i in known if i])
    if others.size and (typed[0] is None or np.count_nonzero(np.abs(others) > AZIMUTH_OFF) > others.size / 2):
        middle = float(np.median(others))
        if typed[0] is None or np.median(np.abs(others - middle)) < 1.0:
            first += middle
    found = []
    for i, a in enumerate(first + turns):
        if i in laying.lost:
            found.append(np.nan)
        elif typed[i] is None:
            found.append(float((a + 0.5) % 360.0 - 0.5))
        else:  # beside the typed one: 361° where 360° was typed
            found.append(float(typed[i] + folded(a - typed[i])))
    return found


def _spread_of(azimuths: Sequence[float]) -> tuple[float, float, float]:
    """(first, last, largest gap) of the part of the circle that azimuths cover."""
    around = np.sort(np.asarray(azimuths, dtype=np.float64) % 360.0)
    gaps = np.diff([*around, around[0] + 360.0])
    k = int(np.argmax(gaps))
    first = float(around[(k + 1) % around.size])
    return first, first + 360.0 - float(gaps[k]), float(gaps[k])


def about_the_azimuths(laid: Laid, settings: Settings, used: Sequence[int]) -> Answer:
    """2. Do the azimuths agree?"""
    say, laying = _answering("Do the azimuths agree?"), laid.laying
    typed = _each(settings.azimuths, len(laid.w1), None)
    found = found_azimuths(laying, typed)
    where = "in the lab" if settings.lab else "as seen"
    way = f"counted {'anticlockwise' if laying.sense > 0 else 'clockwise'} {where}"
    known = [i for i in used if typed[i] is not None]
    off = {i: abs(found[i] - typed[i]) for i in known}
    in_plane, out = times_noisier([-laying.places[i].turn for i in used])
    first, last, gap = _spread_of([found[i] for i in used])
    doubts: list[tuple[str, str]] = []
    if off and max(off.values()) > AZIMUTH_OFF:
        i, others = max(off, key=off.get), [k + 1 for k in known if off[k] > AZIMUTH_OFF]
        taken = "the map takes the angle found"
        if len(others) > 1:
            taken = f"off are images {', '.join(map(str, others))}; the map takes the angles found"
        doubts.append((f"image {i + 1}: {_degrees(found[i])}, not {_degrees(typed[i])}", taken))
    if len(known) > 1 and laying.clear < CLEAR:
        doubts.append(("both ways round fit", "taken as typed, plus is anticlockwise"))
    if settings.way_before and laying.sense != settings.way_before and len(known) > 1:
        doubts.append((way, "the other way than the last time: is Flip y-axis right?"))
    if max(in_plane, out) > NOISIER:
        worse = f"out of plane {out:.0f}" if out >= in_plane else f"in the plane {in_plane:.0f}"
        last = last - 360.0 if last > 360.0 else last
        doubts.append((f"{_degrees(first)} to {_degrees(last)} only", f"{worse} × worse than round the circle"))
    if doubts:
        (value, note), *others = doubts
        return say(ORANGE, value, note, *(f"{a}: {b}" for a, b in others))
    even = "even round the circle" if gap < 1.3 * 360.0 / len(used) else f"spread over {_degrees(360.0 - gap)}"
    if len(known) < 2:
        return say(BLACK, "found in the images alone", "no azimuths typed", even)
    return say(GOOD, f"to {_degrees(max(0.1, max(off.values())), 1)}", way, even)


def about_the_fit(fitted: Fitted, signal: float) -> Answer:
    """3. Does the fit describe them?"""
    say = _answering("Does the fit describe them?")
    named = lambda k: f"image {fitted.used[k] + 1}"
    several = len(fitted.used) > 3
    times = f"{fitted.whole:.1f} × the noise"
    if fitted.swapped:
        k = fitted.swapped[0]
        exchange = {"link": EXCHANGE, "layer": fitted.used[k]}
        if len(fitted.swapped) > 1:
            which = " or in ".join(map(named, fitted.swapped))
            return say(
                ORANGE, times if several else "w1 and w2 exchanged?", f"w1 and w2 exchanged in {which}?",
                "either would fit, each with another map", **exchange,
            )
        if not several:
            return say(
                ORANGE, f"{named(k)}: w1 and w2 exchanged?", "all domains would then lie in the plane", **exchange,
            )
        contrast = f"contrast {fitted.contrast[k]:.2f}, " if np.isfinite(fitted.contrast[k]) else ""
        return say(ORANGE, times, _minus(f"{named(k)}: {contrast}w1 and w2 exchanged?"), **exchange)
    if fitted.instead:
        k, other = fitted.instead
        return say(
            ORANGE, f"{named(k)} exchanged, or {named(other)}?", "either fits, each with another map", times,
            link=EXCHANGE, layer=fitted.used[other],
        )
    if not several:
        return say(BLACK, "no check", "three images always fit; four show a mistake, five show where")
    off = {k: abs(one - 1.0) for k, one in enumerate(fitted.contrast) if abs(one - 1.0) > CONTRAST_OFF}  # (not NaN)
    if fitted.odd or off:
        k = fitted.odd[0] if fitted.odd else max(off, key=off.get)
        if k not in off:
            return say(ORANGE, times, f"{named(k)} does not fit the others", layer=fitted.used[k])
        how = "weaker" if fitted.contrast[k] < 1 else "stronger"
        return say(
            ORANGE, _minus(f"{named(k)}: contrast {fitted.contrast[k]:.2f}"), f"{how} than the others ask for", times,
            layer=fitted.used[k],
        )
    some = f"{100 * fitted.unfit:.0f} % of the area does not fit"
    if fitted.whole > MISFIT_OFF:
        why = "four images do not tell which one is wrong" if len(fitted.used) == 4 else "did the domains change in between?"
        return say(ORANGE, times, why, *([some] if fitted.unfit > UNFIT_MOST else []))
    if fitted.unfit > UNFIT_MOST:
        return say(ORANGE, some, "did a domain change in one image? Misfit shows where", times)
    noise = f"noise {100 * np.mean(fitted.noise):.1f} %, signal {100 * signal:.1f} %"
    return say(GOOD, times, "no image stands out", noise)


def _each(values: Sequence, count: int, otherwise) -> list:
    """One value for each of ``count`` images: nothing given is ``otherwise`` for all."""
    return list(values) if len(values) else [otherwise] * count


WIDER = "is the light's spot wider with one helicity? A flat field for each helps"
BOWL = 0.7  # of the slow changes of the part out of the plane a bowl describes: then it is the light's


def bowl_of(out: np.ndarray) -> tuple[float, float, float]:
    """(how much the part out of the plane rises from the middle of the image to
    its edge; the error of that; the share of its slow changes which this
    describes). The spot of one helicity that is a little wider makes such a
    bowl. It stays with the camera and is the same all round, so each image that
    is turned back has the same one, just as if the sample were magnetized so."""
    tiles, groups = 8, 4
    in_tiles = lambda one: cv2.resize(one.astype(np.float32), (tiles, tiles), interpolation=cv2.INTER_AREA).ravel()
    there = in_tiles(np.isfinite(out))
    values = in_tiles(np.nan_to_num(out)) / np.maximum(there, 1e-6)
    weight = np.sqrt(np.where(there > 0.3, there, 0.0))
    row, column = np.divmod(np.arange(tiles**2), tiles)
    y, x = (((one + 0.5) * 2.0 / tiles - 1.0) * side / max(out.shape) for one, side in zip((row, column), out.shape))
    shapes, values = np.stack([np.ones(tiles**2), x, y, x**2 + y**2], axis=1) * weight[:, None], values * weight
    fit = lambda shapes, values: np.linalg.lstsq(shapes, values, rcond=None)[0]
    found = fit(shapes, values)
    # Without each of 16 parts of the image in turn: how much that changes it says how sure it is. (Domains are larger
    # than a tile, and the corners weigh much.)
    part = row * groups // tiles * groups + column * groups // tiles
    without = [fit(shapes[part != one], values[part != one])[3] for one in range(groups**2)]
    rest, slow = values - shapes @ found, values - shapes[:, :3] @ fit(shapes[:, :3], values)
    share = 1.0 - np.sum(rest**2) / max(float(np.sum(slow**2)), 1e-30)
    return float(found[3]), float(np.sqrt((groups**2 - 1) * np.var(without))), float(share)


def _doubt_of_zero(fitted: Fitted, wave: float) -> tuple[str, str]:
    """What speaks against the zero of the rectangles, ("", "") for nothing.
    ``wave``: how high the waves of the usual pixels are."""
    zero = fitted.zero
    if zero.how != "rectangles":
        return "", ""
    if zero.left > max(0.1 * wave, 3.0 * float(np.max(zero.error))):
        return "the rectangles do not agree", WIDER if fitted.bowl[2] > BOWL else "does a domain lie in one of them?"
    # (A tenth of a rectangle on a domain moves the zero by a tenth of its magnetization.)
    if zero.within > 0.15 * wave:
        return "a domain in the rectangle?", "its XMCD is not the same everywhere in it"
    if zero.alone > 0.4 * wave:
        return "a domain in one rectangle?", "the XMCD there follows the light, against the others"
    # In one rectangle on a domain the XMCD rises and falls with the light, as strongly as elsewhere.
    ways = light_vectors(fitted.turned)
    there = np.linalg.pinv(ways) @ zero.offsets
    if len(fitted.used) == 3:  # (three offsets are a wave in any case: only its size tells)
        if 0.6 * wave < np.hypot(*there[:2]) < 2.0 * wave:
            return "a domain in the rectangle?", "its XMCD changes as much as that of the domains"
    else:
        varies = float(np.var(zero.offsets))
        explained = 1.0 - float(np.mean((zero.offsets - ways @ there) ** 2)) / max(varies, 1e-30)
        # What is not equally bright by chance follows the light, too: of four images nearly any does.
        if np.hypot(*there[:2]) > 0.4 * wave and explained > 1.0 - BY_CHANCE ** (2.0 / (len(ways) - 3)):
            return "a domain in the rectangle?", "its XMCD follows the light"
    # (Of pixels inside domains: the noise of much bare ground lies on many circles, and walls lie on none.)
    *vectors, vague, steep = _some_pixels([*fitted.waves[:2], fitted.vague, fitted.steep], 60_000)
    magnetic = vague < 12.0
    if np.count_nonzero(magnetic) > 500:
        vectors = np.stack(vectors)[:, magnetic & (steep <= np.quantile(steep[magnetic], INSIDE))]
        middle, radius, share, spread = circle_of(vectors)
        far, away = np.hypot(*vectors), np.hypot(*middle) / radius
        round_zero = np.mean(np.abs(far - np.median(far)) < 0.3 * np.median(far))
        # The zero of a domain lies on the circle of the others.
        if share > ROUND and spread > ALL_ROUND and (abs(away - 1.0) < 0.15 or away > 0.3 and round_zero < 0.7 * share):
            return "a domain in the rectangle?", "the domains lie round another zero"
    return "", ""


def about_the_direction(
    fitted: Fitted, settings: Settings, fit: Answer, *, error: float, signal: float, wave: float, left_out: float,
) -> Answer:
    """4. How well is the direction known? ``error``: of the usual pixel kept,
    ``signal``: the magnetization there, ``wave``: how high its wave is."""
    say = _answering("How well is the direction known?")
    solve = np.linalg.pinv(light_vectors(fitted.turned))
    if fitted.zero.how == "unknown":
        # A factor wrong by 1 % is an XMCD wrong by 0.5 %, in each image by itself.
        turned = np.degrees(np.sqrt(np.mean((solve[:2] ** 2).sum(axis=1))) * 0.005 / max(wave, 1e-6))
        return say(
            ORANGE, "zero not known", f"1 % between the helicities can turn a domain by {_degrees(min(turned, 180))}",
            "draw a rectangle on a place without magnetism",
        )
    if left_out > 0.995:  # by chance alone some are kept
        return say(
            ORANGE, "not known", "hardly any pixel is magnetized in the plane",
            "magnetized out of the plane, light from above, or no signal?",
        )
    doubt, why = _doubt_of_zero(fitted, wave)
    if doubt:
        return say(ORANGE, doubt, why)
    if fit.state == ORANGE:
        return say(ORANGE, "not known", "the fit does not describe the images")
    known, notes = f"± {error:.1f}°", [f"{100 * left_out:.0f} % left out"]
    if fitted.uneven > 1.0:  # the most of the error
        notes.append("much of it from the uneven light: a flat field helps")
    if fitted.zero.how == "domains":
        return say(BLACK, known, "if all domains are equally strong", *notes)
    noise = np.sqrt(np.sum(solve[2] ** 2 * (fitted.noise**2 + fitted.zero.error**2)))
    rise, unsure, share = fitted.bowl
    tilt = lambda one: _degrees(np.degrees(np.arctan(one / np.sin(np.radians(settings.grazing)) / max(signal, 1e-6))))
    if share > BOWL and abs(rise) > 2.0 * np.hypot(noise, unsure):
        return say(ORANGE, known, f"but out of plane it changes by {tilt(abs(rise))} from the middle to the edge", WIDER)
    # (A smaller bowl, and one that domains out of the plane may hide, are part of the error.)
    notes.insert(0, f"out of plane ± {tilt(np.hypot(noise, abs(rise) + unsure))}")
    if len(settings.zero) == 1:
        # A slope that stays with the camera looks like a vortex. The usual pixel is 0.8 of the way to the edge away
        # from the rectangle, and a part of 0.7 of what is there goes across its vector.
        turned = np.degrees(np.arctan(0.8 * 0.7 * SLOPE / max(wave, 1e-6)))
        return say(
            BLACK, known, "nothing checks one rectangle, two check each other",
            f"a slope of 1 % in the XMCD would turn domains by {_degrees(turned)}", *notes,
        )
    return say(GOOD, known, *notes)


def solve(laid: Laid, settings: Settings, before: MagnetizationMap | None = None) -> MagnetizationMap:
    """The maps from images that are laid on each other. ``before``: the maps
    of the same images with other settings, from which all is taken that these
    do not change, so that a number typed in the window answers at once."""
    count = len(laid.w1)
    settings.check(count, laid.shape)
    if not laid.settings.lays_as(settings):
        raise ValueError("These settings need the images laid on each other again: magnetization_map does it.")
    lost = laid.laying.lost
    used = [i for i, one in enumerate(_each(settings.used, count, True)) if one and i not in lost]
    exchanged = _each(settings.exchanged, count, False)
    if 0 in lost:
        raise Refused(
            "Image 1 does not lie on the others, and the maps lie as it does. Take the first layer out of both stacks, "
            "or lay the other images on it by hand."
        )
    _enough_directions(laid, used, _each(settings.azimuths, count, None))
    key = tuple(used), tuple(exchanged), settings.zero
    if before is not None and before.laid is laid and before.fitted.key == key:
        fitted = before.fitted
    else:
        rectangles = [laid.view.rectangle(one, laid.shape) for one in settings.zero]
        zero = (
            zero_in_rectangles(laid, used, exchanged, rectangles) if rectangles
            else zero_from_domains(laid, used, exchanged)
        )
        fitted = _fit_pixels(laid, used, exchanged, zero)
        fitted.key = key
        some, fitted.unfit = _pixels_that_tell(fitted)
        fitted.bowl = bowl_of(fitted.waves[2])
        fitted.contrast, fitted.whole, fitted.odd = compared(fitted.turned, some, fitted.noise)
        fitted.swapped, fitted.instead, fitted.together = exchanges_that_fit(
            fitted.turned, some, fitted.noise, [exchanged[i] for i in used],
        )
    return _with_settings(laid, settings, fitted)


def _enough_directions(laid: Laid, used: Sequence[int], typed: Sequence[float | None]) -> None:
    """Refuse fewer than three directions of the light, or such that lie too
    close to each other to tell the parts of the magnetization apart."""
    turned, lost = [-laid.laying.places[i].turn for i in used], len(laid.laying.lost)
    covered, different = _covered(turned)
    if different >= 3 and np.linalg.cond(light_vectors(turned)) < WORST_SPREAD:
        return
    if len(used) >= 3 and covered < 45.0:
        over, others = _covered([typed[i] for i in used if typed[i] is not None])
        if others >= 3 and over > covered + 45.0:
            raise Refused(
                f"The azimuths go over {_degrees(over)}, but the images do not turn: were they turned back already? Take "
                "them as the camera took them."
            )
        raise Refused(
            f"The azimuths lie within {_degrees(covered)}: so close together they do not tell the direction. "
            "Take three or more round the circle."
        )
    if lost:
        raise Refused(
            f"Only {len(used)} images lie on each other, and three different azimuths are needed. The images have too few "
            "marks in common, or are of different places: lay them by hand."
        )
    raise Refused(TWO_AZIMUTHS)


def _covered(azimuths: Sequence[float]) -> tuple[float, int]:
    """(the part of the circle that azimuths cover, in degrees; how many of
    them are different, by more than 5°)."""
    if not len(azimuths):
        return 0.0, 0
    around = np.sort(np.asarray(azimuths, dtype=np.float64) % 360.0)
    gaps = np.diff([*around, around[0] + 360.0])
    return float(360.0 - gaps.max()), int(np.count_nonzero(gaps > 5.0))


def _with_settings(laid: Laid, settings: Settings, fitted: Fitted) -> MagnetizationMap:
    ny, nx = laid.shape
    a, b, c = fitted.waves
    flat, up = np.cos(np.radians(settings.grazing)), np.sin(np.radians(settings.grazing))
    sign = 1.0 if settings.along else -1.0
    kept = _kept(fitted, settings.worst)
    angle, in_plane = np.empty((ny, nx), np.float32), np.empty((ny, nx), np.float32)
    out = np.empty((ny, nx), np.float32) if fitted.zero.how == "rectangles" else None

    def rows(first: int, last: int) -> None:
        part = slice(first, last)
        way = np.degrees(np.arctan2(sign * b[part], sign * a[part])) + settings.light
        angle[part] = np.where(kept[part], (way + 180.0) % 360.0 - 180.0, np.nan)
        in_plane[part] = np.hypot(a[part], b[part]) / flat
        if out is not None:
            out[part] = -sign * c[part] / up

    in_blocks(rows, (ny, nx))
    step = max(1, int(np.sqrt(ny * nx / 100_000)))
    some = np.s_[::step, ::step]
    good, known = kept[some], np.isfinite(a[some])
    size = float(np.median(in_plane[some][good])) if good.any() else 0.0
    whole = in_plane[some] if out is None else np.hypot(in_plane[some], out[some])
    signal = float(np.median(whole[good])) if good.any() else 0.0
    error = float(np.median(fitted.error[some][good])) if good.any() else np.nan
    wave = size * flat
    if good.any() and fitted.zero.slope.any():
        # (A domain in one of the rectangles looks like a slope, which then makes the waves of all pixels larger.)
        wave = min(wave, float(np.median(np.hypot(*_waves_with_the_slope(laid, fitted, *(step * np.array(np.nonzero(good))))))))
    left_out = 1.0 - np.count_nonzero(kept) / max(np.count_nonzero(np.isfinite(a)), 1)
    fit = about_the_fit(fitted, signal)
    answers = (
        about_the_images(laid, fitted, fit), about_the_azimuths(laid, settings, fitted.used), fit,
        about_the_direction(fitted, settings, fit, error=error, signal=signal, wave=wave, left_out=left_out),
    )
    typed = _each(settings.azimuths, len(laid.w1), None)
    found = found_azimuths(laid.laying, typed)
    at = {i: k for k, i in enumerate(fitted.used)}
    of = lambda values, i: float(values[at[i]]) if i in at and len(values) else np.nan
    images = [
        ImageRow(
            i in at, i in laid.laying.lost, typed[i], found[i], laid.laying.apart[i], laid.laying.match[i],
            of(fitted.contrast, i), of(fitted.zero.factors, i), of(fitted.noise, i),
            float(folded(settings.light - settings.fov_rotation - place.turn)), place,
            _each(settings.exchanged, len(typed), False)[i], _each(settings.by_hand, len(typed), None)[i] is not None,
        )
        for i, place in enumerate(laid.laying.places)
    ]
    misfit = fitted.misfit if len(fitted.used) > 3 else None
    return MagnetizationMap(
        settings, laid, fitted, images, angle, in_plane, out, fitted.error, misfit, signal, left_out, answers,
        _unchecked(settings, fitted),
    )


def _unchecked(settings: Settings, fitted: Fitted) -> tuple[str, ...]:
    """What was taken as given: no image can check it."""
    along = "along the light" if settings.along else "against the light"
    said = [
        f"light to {_degrees(settings.light)}", f"{_degrees(settings.grazing)} above the surface",
        f"bright = {along}",
        # A wrong one turns wheel and arrows on the picture, or mirrors all of it.
        f"FoVRot {_degrees(settings.fov_rotation, 0 if float(settings.fov_rotation).is_integer() else 1)}" if settings.lab
        else "directions count on image 1 as it lies (no FoVRot known)",
        "y-axis flipped" if settings.flip_y else "y-axis not flipped",
    ]
    if fitted.together:
        said.append(f"w1 the same helicity in {_images_named([fitted.used[k] for k in fitted.together])} as in the others")
    if fitted.zero.how == "domains":
        said.append("all domains equally strong in the plane")
    if fitted.zero.how == "rectangles":
        said.append(
            "nothing is magnetic in the rectangles" if len(settings.zero) > 1
            else "nothing is magnetic in the one rectangle, and both helicities light the image alike"
        )
    return tuple(said)


# ------------------------------------------------------------- the whole way
EDGE_SMOOTHING = 1.5  # pixels (sigma), before the edges of the two helicities are compared
_FADES_OVER, _AROUND = 10.0, 12.0  # pixels: see edges_of


def edges_of(image: np.ndarray) -> np.ndarray:
    """How steep an image is in every pixel, after a little smoothing, less
    the mean around it: high along every border, whichever side of it is
    bright. It fades to 0 towards pixels without a value and towards the dark
    surround of a round field of view, whose rim is no edge of the sample's
    and does not move with it. (The drift correction has another one: here two
    images that are hardly apart are compared, whatever is seen in them, and
    the map was checked with this.)"""
    values = np.asarray(image, dtype=np.float32)
    known = np.isfinite(values)
    if known.all():
        smooth = ndimage.gaussian_filter(values, EDGE_SMOOTHING)
    else:
        weight = ndimage.gaussian_filter(known.astype(np.float32), EDGE_SMOOTHING)
        smooth = ndimage.gaussian_filter(np.where(known, values, 0.0), EDGE_SMOOTHING) / np.maximum(weight, 1e-3)
    strength = np.hypot(ndimage.sobel(smooth, 0), ndimage.sobel(smooth, 1))
    outside = ~known | _dark_surround(np.where(known, smooth, 0.0))
    if outside.all():
        return np.zeros_like(strength)
    away = ndimage.distance_transform_edt(~outside) if outside.any() else np.full(values.shape, np.inf)
    share = np.clip((away - 4 * EDGE_SMOOTHING) / _FADES_OVER, 0.0, 1.0).astype(np.float32)
    seen = (share > 0).astype(np.float32)
    around = ndimage.gaussian_filter(strength * seen, _AROUND) / np.maximum(ndimage.gaussian_filter(seen, _AROUND), 1e-3)
    return (strength - around) * share


def _dark_surround(image: np.ndarray) -> np.ndarray:
    """Where a smoothed image is dark from its border on: outside a round
    field of view. A dark particle is none, also one that the border cuts."""
    dark = image < 0.1 * np.percentile(image, 90)
    parts, _count = ndimage.label(dark)
    at_border = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    sizes = np.bincount(parts.ravel())
    large = [part for part in at_border if part and sizes[part] > 0.02 * image.size]
    return np.isin(parts, large) if large else np.zeros(image.shape, dtype=bool)


def pair_shift(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """How far ``second``, the other helicity, lies from ``first``: x and y
    (up) in pixels. By the edges in both, which are in the same places also
    where a domain is bright in one and dark in the other. It is taken for no
    shift where the images do not match better by it: there is hardly an edge."""
    a, b = edges_of(first), edges_of(second)
    try:
        (dy, dx), _error, _phase = plain_phase_correlation(a, b, upsample_factor=20)
    except ValueError:  # nothing to see in them
        return np.zeros(2)
    shift = np.array([-dx, dy])
    there = moved(b, Place(np.eye(2), shift))
    known = np.isfinite(there)
    alike = lambda image: float(np.mean((a[known] - a[known].mean()) * image[known]) / max(image[known].std(), 1e-30))
    return shift if np.count_nonzero(known) > known.size / 2 and alike(there) > alike(b) else np.zeros(2)


def _sums(
    first: Sequence[np.ndarray], second: Sequence[np.ndarray], tell: Callable[[], None],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """(how far the second helicity lies from the first in each image, their
    sums): both as bright, so that no domain is left in the sum."""
    pairs, totals = np.zeros((len(first), 2)), []
    for i, (a, b) in enumerate(zip(first, second)):
        tell()
        pairs[i] = pair_shift(a, b)
        tell()
        both = np.isfinite(a) & np.isfinite(b)
        bright = float(a[both].mean() / max(b[both].mean(), 1e-30)) if both.any() else 1.0
        totals.append(a + np.float32(bright) * moved(b, Place(np.eye(2), pairs[i])))
    return pairs, totals


class _Told:
    """Tells ``progress(done, total)`` at every step of the work, which may
    raise to end it. How many steps there will be shows only on the way, so
    each part of the work nears its end by a share of what is left of it."""

    def __init__(self, progress: Callable[[int, int], None] | None = None) -> None:
        self.progress = progress
        self.done = self.end = 0.0
        self.steps = 1

    def part(self, end: float, steps: int) -> None:
        """The next part of the work ends at ``end`` (of 1), after about so many steps."""
        self.done, self.end, self.steps = self.end, end, max(steps, 1)
        self()

    def __call__(self) -> None:
        self.done += (self.end - self.done) / self.steps
        if self.progress is not None:
            self.progress(int(1000 * self.done), 1000)


def _measured(image: np.ndarray) -> np.ndarray:
    """A copy in single precision, empty where it has no finite value."""
    image = np.array(image, dtype=np.float32)
    image[~np.isfinite(image)] = np.nan
    return image


def lay_images(
    w1: np.ndarray, w2: np.ndarray, azimuths: Sequence[float | None], by_hand: dict[int, Place] | None = None,
    tell: _Told | None = None, roughly: Callable[[Laying], None] | None = None,
) -> Laid:
    """Two stacks (images x rows x columns), as the picture shows them, laid on
    their first image; an image ``by_hand`` from the place given for it.
    ``roughly`` is told how they lie when that is known to a pixel or so."""
    count, shape, tell = len(w1), w1.shape[1:], tell or _Told()
    tell.part(0.12, 5 * count)
    first, second = [], []
    for one, stack in ((first, w1), (second, w2)):
        for image in stack:
            tell()
            one.append(reduced(_measured(image), SETTLED_ON[-1])[0])
    scale = Scale(shape, max(1, shape[0] // first[0].shape[0]))
    beyond = beyond_the_rim([reduced(a + b, SETTLED_ON[0])[0] for a, b in zip(first, second)])
    if beyond.any():
        there = enlarged(beyond, first[0].shape)
        for one in (*first, *second):
            one[there] = np.nan
    pairs, totals = _sums(first, second, tell)
    # The light's spot must not hold the images where they are: each is freed of its own. What it does to the XMCD is
    # told better by all of them together: an island turns away from under it.
    small = [reduced(total, SETTLED_ON[0])[0] for total in totals]
    spots, spot = [], light_spot(small)
    for i, one in enumerate(small):
        tell()
        spots.append(enlarged(light_spot([one]), first[0].shape))
        totals[i] = totals[i] / spots[i]
    tell.part(0.55, 6 * count + count * TURNS.size // 32)
    laying = lay_on(totals, azimuths, {i: scale.small(place) for i, place in (by_hand or {}).items()}, tell)
    if roughly is not None:
        roughly(laying.enlarged(scale))
    tell.part(0.8, 20 * count)
    places = {i: place for i, place in enumerate(laying.places) if i not in laying.lost and i not in laying.as_given}
    if len(places) > 2 and 0 in places and np.isfinite(laying.match[0]):
        # Dirt on the detector holds the helicities where they are, too: measured again without it.
        marks = Level(totals, SETTLED_ON[-1]).what_stays(places, tell)
        pairs, totals = _sums(
            *([image / (marks * own) for image, own in zip(one, spots)] for one in (first, second)), tell,
        )
        settle(laying, totals, tell)
        _shift_by_the_domains(laying, first, second, pairs, list(places), tell)
    del first, second, totals
    tell.part(1.0, 3 * count)
    laying, pairs = laying.enlarged(scale), pairs * scale.f
    beyond = enlarged(beyond, shape) if beyond.any() else None
    tiles, coarse = _Tiles(shape), Scale(shape, max(1, shape[0] // spot.shape[0]))
    laid = [np.full((count, *shape), np.nan, np.float32) for _ in range(2)]
    noise = np.full((count, *tiles.count), np.nan)
    xmcd, faded = (np.full((count, *spot.shape), np.nan, np.float32) for _ in range(2))
    for i, place in enumerate(laying.places):
        if i in laying.lost:
            continue
        there = Place(place.linear, place.shift + pairs[i])
        for result, stack, where in ((laid[0], w1, place), (laid[1], w2, there)):
            tell()
            image = _measured(stack[i])
            if beyond is not None:
                image[beyond] = np.nan
            result[i] = moved(image, where)
        tell()
        a, b = laid[0][i], laid[1][i]
        total = a + b
        with np.errstate(all="ignore"):
            ratio = (a - b) / total
            noise[i] = noise_in_tiles(ratio, total, tiles)
            faded[i] = 0.5 * np.log(moved(spot, coarse.small(place)) / moved(spot, coarse.small(there)))
        xmcd[i] = reduced(ratio, SETTLED_ON[0])[0]
    share, unsure = light_that_stayed([-place.turn for place in laying.places], xmcd, faded)
    doubt = np.zeros_like(noise)
    for i in range(count):
        if i not in laying.lost:
            tell()
            faded[i] = np.nan_to_num(faded[i])
            laid[1][i] *= enlarged(np.exp(np.float32(2.0 * share) * faded[i]), shape)
            doubt[i] = unsure * np.sqrt(cv2.resize(faded[i] ** 2, tiles.count[::-1], interpolation=cv2.INTER_AREA))
    return Laid(laid[0], laid[1], laying, pairs, noise, doubt, tiles)


def _shift_by_the_domains(
    laying: Laying, first: Sequence[np.ndarray], second: Sequence[np.ndarray], pairs: np.ndarray, images: list[int],
    tell: Callable[[], None],
) -> None:
    """Take off the shift that shadows hide, where the domain walls tell it:
    first on reduced images, as it can be larger than a wall is wide."""
    apart = np.nan_to_num([laying.apart[i] for i in images], nan=1.0)
    size = max(first[0].shape)
    for largest in sorted({min(SETTLED_ON[0], size), size}):
        places, xmcd, bright = [laying.places[i] for i in images], [], 0.0
        for i, place in zip(images, places):
            tell()
            # (Blurred alike: moved by half a pixel, one of them would be less sharp, which makes an XMCD at bright edges.)
            a = moved(blurred(first[i], 1.0), place)
            b = moved(blurred(second[i], 1.0), Place(place.linear, place.shift + pairs[i]))
            with np.errstate(all="ignore"):
                a, b = a / np.float32(np.nanmean(a)), b / np.float32(np.nanmean(b))
                small, f = reduced((a - b) / (a + b), largest)
            xmcd.append(small)
            bright = bright + reduced(a + b, largest)[0]
        ways = light_vectors([-place.turn for place in places])
        found = common_shift(np.stack(xmcd), bright, ways, places, apart / f, tell)
        if found is not None:
            laying.shifted(images, f * found[0], f * found[1])


def light_that_stayed(turned: Sequence[float], xmcd: np.ndarray, faded: np.ndarray) -> tuple[float, float]:
    """(share, error) of the light's spot that stayed where it was when the
    sample moved between the two helicities. The XMCD of an image is off by the
    share times ``faded``, as w2 is laid on w1 but was taken under another part
    of the spot: 1 when the sample drifts under the light, 0 when the lenses
    move the whole picture. Four images or more tell which it was, by what no
    magnetization could make; three leave it open, 0.5 ± 0.5."""
    known = np.isfinite(xmcd).any(axis=(1, 2))
    ways, xmcd, faded = light_vectors(turned)[known], xmcd[known], faded[known]
    weight, found = 0.0, 0.5
    if len(ways) > 3:
        left = np.eye(len(ways)) - ways @ np.linalg.pinv(ways)
        there = (np.isfinite(xmcd) & np.isfinite(faded)).all(axis=0)

        def unfitted(images: np.ndarray) -> np.ndarray:
            """What no wave can describe, but for one number for each image: that is the zero's."""
            rest = left @ np.where(there, images, 0.0).reshape(len(ways), -1)
            return np.where(there.ravel(), rest - rest.sum(axis=1, keepdims=True) / max(np.count_nonzero(there), 1), 0.0)

        off, asked = unfitted(xmcd), unfitted(faded)
        # In tiles, as neighbours are off by the same: the scatter of these says how sure it is.
        in_tiles = lambda one: cv2.resize(one.sum(axis=0).reshape(there.shape), (8, 8), interpolation=cv2.INTER_AREA)
        both, square = in_tiles(asked * off), in_tiles(asked * asked)
        if square.sum() > 0:
            found = float(both.sum() / square.sum())
            error = float(np.sqrt(np.sum((both - found * square) ** 2)) / square.sum())
            weight = 1.0 / (error**2 + 0.05**2)
    # Before anything is measured it is anything from 0 to 1.
    share = float(np.clip((0.5 * 4.0 + found * weight) / (4.0 + weight), 0.0, 1.0))
    return share, float(1.0 / np.sqrt(4.0 + weight))


# ------------------------------------------------------------ from two datasets
MOST_IMAGES = 60  # (the images that a pixel has are the bits of one number)
SMALLEST = 32  # px, the side of an image
COLOR_PICTURES = ("pyathina_rgb_composite", "pyathina_overlap_classes")  # of rgb_composite, which needs Qt


def azimuths_of(stack: ImageStack) -> tuple[float, ...]:
    """The azimuths (degrees) that a stack's z axis holds; () when it is not an axis of angles."""
    unit = stack.axis_units("z").strip().casefold()
    if unit not in ANGLE_UNITS:
        return ()
    return tuple(float(a) for a in (np.degrees(stack.z_coords) if unit in RADIAN_UNITS else stack.z_coords))


def _pixel(stack: ImageStack) -> tuple[float, float]:
    """The width and the height of a pixel, in the units of the axes."""
    return tuple(
        abs(float(coords[-1] - coords[0])) / max(coords.size - 1, 1) for coords in (stack.x_coords, stack.y_coords)
    )


def checked(w1: ImageStack, w2: ImageStack, *, typed: bool = False) -> ImageStack:
    """w2, its layers, rows and columns in the order of those of w1. What no
    map can be made of is refused here, with what to do about it. ``typed``:
    the azimuths were typed, those of the z axes do not count."""
    for name, stack in (("w1", w1), ("w2", w2)):
        if stack.is_4d:
            raise Refused(f"{name} is 4D data: extract the chunk first (Extract Chunks…).")
        if np.iscomplexobj(stack.data):
            raise Refused(f"{name} holds complex values: take their magnitude first (Show as, abs({name}) in the console).")
        if any(key in stack.data_array.attrs for key in COLOR_PICTURES):
            raise Refused(f"{name} is a picture in colors: the map needs the measured images of both helicities.")
        if stack.is_empty:
            raise Refused(f"{name} has no pixels.")
    if w1.n_images != w2.n_images:
        raise Refused(
            f"w1 has {w1.n_images} images and w2 has {w2.n_images}: both need one for each azimuth, in the same order."
        )
    if w1.n_images < 3:
        raise Refused(TWO_AZIMUTHS)
    if w1.n_images > MOST_IMAGES:
        raise Refused(
            f"w1 has {w1.n_images} images, the map takes {MOST_IMAGES} at most: one for each azimuth. Average the images "
            "of each azimuth first."
        )
    if min(w1.shape2d) < SMALLEST:
        raise Refused(f"The images have {w1.shape2d[1]} × {w1.shape2d[0]} pixels: too few to lay them on each other.")
    if w1.shape2d != w2.shape2d:
        size = lambda stack: " × ".join(map(str, reversed(stack.shape2d)))
        raise Refused(
            f"The images of w1 have {size(w1)} pixels and those of w2 {size(w2)}. Data > Set Equal Lateral Dimensions… "
            "makes both the same."
        )
    if not same_unit(w1.axis_units("x"), w1.axis_units("y")):
        units = [w1.axis_units(axis) or "pixels" for axis in "xy"]
        raise Refused(f"x is in {units[0]} and y in {units[1]}: that is no image of a sample.")
    (width, height), other = _pixel(w1), _pixel(w2)
    if min(width, height) <= 0 or not 0.99 < width / height < 1.01:
        raise Refused(
            f"The pixels are not square ({width:.4g} × {height:.4g}), and a turn would distort the images. Resample both "
            "stacks to square pixels first."
        )
    alike = all(same_unit(w1.axis_units(axis), w2.axis_units(axis)) for axis in "xy")
    if alike and not all(0.99 < b / a < 1.01 for a, b in zip((width, height), other)):
        raise Refused(
            f"A pixel of w1 is {width:.4g} wide and one of w2 {other[0]:.4g}: both need the same field of view."
        )
    if lie_alike(w1, w2) is False:
        raise Refused("w1 and w2 do not lie alike: one of them was turned or flipped. Take both as the camera took them.")
    second = w2.along(w1, layers=True)
    first, last = azimuths_of(w1), azimuths_of(second)
    if first and last and not typed:
        off = np.abs(folded(np.subtract(first, last)))
        k = int(np.argmax(off))
        if off[k] > AZIMUTH_OFF:
            raise Refused(
                f"Image {k + 1} is of {_degrees(first[k])} in w1 and of {_degrees(last[k])} in w2: both need the same "
                "azimuths, in the same order."
            )
    _measured_images(w1, second)
    return second


def _measured_images(w1: ImageStack, w2: ImageStack) -> None:
    """Refuse images that are empty, the same twice, or no brightness but a result."""
    middle = disc(w1.shape2d, 0.5)
    same = True
    for i, (one, other) in enumerate(zip(w1.data, w2.data)):
        for name, image in (("w1", one), ("w2", other)):
            inside = image[middle]
            inside = inside[np.isfinite(inside)]
            if inside.size < 0.1 * np.count_nonzero(middle) or inside.min() == inside.max():
                raise Refused(f"Image {i + 1} of {name} is empty in its middle: take that layer out of both stacks.")
            if np.mean(inside <= 0) > 0.3:
                raise Refused(
                    f"Image {i + 1} of {name} has values of 0 and below: the map is made from the measured images of both "
                    "helicities, not from their XMCD."
                )
        same = same and np.array_equal(one, other, equal_nan=True)
    if same:
        raise Refused("w1 and w2 hold the same images: choose the stacks of the two helicities.")


def place_by_points(on_first: np.ndarray, on_this: np.ndarray, image: int) -> Place:
    """The place of an image (its number from 1) from three places on image 1
    and the same three on it, given from the middles of the images."""
    size = float(np.abs(on_first).max())
    sides = np.asarray(on_first)[1:] - on_first[0]
    if np.linalg.svd(sides, compute_uv=False)[-1] < 0.1 * size:
        raise Refused(f"Image {image}: the three places are close together, or on one line. Take three far apart.")
    linear = np.linalg.solve(sides, np.asarray(on_this)[1:] - on_this[0]).T
    place = Place(linear, on_this[0] - linear @ on_first[0])
    if np.linalg.det(linear) <= 0 or place.stretch > 0.25:
        raise Refused(
            f"Image {image}: the three places do not form the same triangle as on image 1. Is each of them the same mark "
            "on both?"
        )
    return place


def fingerprint(stack: ImageStack) -> str:
    """A short text that is another one when any value of a dataset is, or how
    its images lie: tells whether a map still belongs to it."""
    found = blake2b(repr((stack.data.shape, stack.data.dtype.str)).encode(), digest_size=8)
    for values in (stack.x_coords, stack.y_coords, *stack.data):
        found.update(np.ascontiguousarray(values).reshape(-1))
    return found.hexdigest()


def lay_stacks(
    w1: ImageStack, w2: ImageStack, settings: Settings, progress: Callable[[int, int], None] | None = None,
    roughly: Callable[[Laying], None] | None = None,
) -> Laid:
    """The images of two stacks laid on each other: seconds, not to be done
    where a window waits. ``progress(done, total)`` may raise to end it."""
    settings.check(w1.n_images, w1.shape2d)
    second = checked(w1, w2, typed=any(a is not None for a in settings.azimuths))
    count, shape = w1.n_images, w1.shape2d
    down = lambda coords: bool(coords.size > 1 and coords[-1] < coords[0])
    view = View(settings.flip_y, down(w1.y_coords), down(w1.x_coords))
    by_hand = {
        i: place_by_points(*(view.places(points, shape) for points in both), i + 1)
        for i, both in enumerate(settings.by_hand) if both is not None
    }
    laid = lay_images(
        view.picture(w1.data), view.picture(second.data), _each(settings.azimuths, count, None), by_hand,
        _Told(progress), roughly,
    )
    laid.settings, laid.view, laid.fingerprints = settings, view, (fingerprint(w1), fingerprint(w2))
    return laid


def magnetization_map(
    w1: ImageStack, w2: ImageStack, settings: Settings, progress: Callable[[int, int], None] | None = None,
    before: MagnetizationMap | None = None, roughly: Callable[[Laying], None] | None = None,
) -> MagnetizationMap:
    """The whole way. ``before``: the maps of the same two stacks with other
    settings; the images are laid again only when these ask for it
    (Settings.lays_as), else it is done at once."""
    if before is not None and before.laid.settings.lays_as(settings):
        return solve(before.laid, settings, before)
    return solve(lay_stacks(w1, w2, settings, progress, roughly), settings)


# --------------------------------------------------------------- what is saved
OPERATION = "magnetization_map"  # the step in the history of the saved maps
FOLDER = "magnetization"  # they go into the folder "<w1>_magnetization"
# By the end of its name ("Co_plus_m_angle"): its unit, and what a dataset holds.
SAVED = {
    "angle": ("deg", "direction of the magnetization"),
    "inplane": ("", "magnetization in the plane"),
    "out": ("", "magnetization out of the plane"),
    "angle_error": ("± deg", "error of the direction"),  # so written, no tool takes it for a direction
    "xmcd": ("", "XMCD"),
    "sum": ("", "w1 + w2"),
}
_ARROW = {"line_color": "#ff9500", "line_width": 3.0, "arrow_end": True}


def light_from_the_sample(result: MagnetizationMap) -> list[float]:
    """Where the light goes in each image that is used, seen from the sample, in
    degrees as on the map: the XMCD of a domain is largest (or smallest, when
    w1 is bright against the light) where this is the direction of its m. It is
    not folded, but goes round as the azimuths do."""
    found, sense = [row.found for row in result.images], result.laid.laying.sense
    return [result.settings.light - sense * (found[i] - found[0]) for i in result.fitted.used]


def saved_maps(result: MagnetizationMap, w1: ImageStack, sources: Mapping[str, Mapping]) -> dict[str, ImageStack]:
    """The maps as datasets with their history, by the ends of their names
    (see SAVED): with the axes of ``w1``, on whose first image they lie. "xmcd"
    and "sum" hold the used images laid on each other, "sum" with the light's
    arrow on each. ``sources``: what the history says of the datasets "w1" and
    "w2" (how their images lie, their names, files and steps)."""
    laid, used = result.laid, result.fitted.used
    images = {
        "angle": result.angle, "inplane": result.in_plane, "out": result.out,
        "angle_error": np.minimum(result.angle_error, np.float32(180.0)),
        "xmcd": result.fitted.xmcd, "sum": laid.w1[used] + laid.w2[used],
    }
    step = {"operation": OPERATION, "function": OPERATION}
    record = {
        "sources": {
            name: {**sources[name], "fingerprint": one} for name, one in zip(("w1", "w2"), laid.fingerprints)
        },
        **record_of(result),
    }
    # How the directions lie on the image, for color wheel, arrows and histogram. The same maps made again have one name.
    lying = {
        "zero": -result.settings.fov_rotation, "of": LAB if result.settings.lab else FIRST_IMAGE,
        "map_id": blake2b(repr(record).encode(), digest_size=8).hexdigest(),
    }
    maps = {}
    for name, values in images.items():
        if values is None:
            continue
        z, z_attrs = ([0.0], {"long_name": "layer", "units": "index"}) if values.ndim == 2 else (
            light_from_the_sample(result), {"long_name": "light from the sample", "units": "deg"}
        )
        unit, what = SAVED[name]
        stored = laid.view.stored(values if values.ndim == 3 else values[np.newaxis])
        maps[name] = ImageStack.from_xarray(xr.DataArray(
            np.array(stored, order="C"), dims=("z", "y", "x"),  # a copy: the result may be saved once more
            coords={
                "z": xr.DataArray(np.asarray(z, dtype=np.float64), dims=("z",), attrs=z_attrs),
                **{axis: w1.data_array.coords[axis].copy(deep=True) for axis in ("y", "x")},
            },
            attrs=append_operation_name({
                "long_name": what, "units": unit,
                IMAGE_OPERATIONS_METADATA_KEY: [{**step, "output_quantity": name, **record}],
            }, OPERATION),
        ), name=name, source_path=w1.source_path)
    mark_direction_map(maps["angle"].data_array.attrs, **lying)
    mark_size_map(maps["inplane"].data_array.attrs, **lying)
    maps["sum"].data_array.attrs[DRAWING_METADATA_KEY] = [
        one for k, i in enumerate(used) for one in _light_arrow(maps["sum"], k, result.images[i].light)
    ]
    return maps


def _light_arrow(stack: ImageStack, layer: int, angle: float) -> list[dict]:
    """The light's arrow in the corner of one layer of a saved stack, as a
    drawing: it goes along ``angle`` (degrees, anticlockwise as seen)."""
    ny, nx = stack.shape2d
    size = min(ny, nx)
    view = View(False, bool(stack.y_coords[-1] < stack.y_coords[0]), bool(stack.x_coords[-1] < stack.x_coords[0]))
    middle = np.array([nx / 2 - 0.13 * size, ny / 2 - 0.13 * size])
    way = 0.08 * size * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])

    def point(place: np.ndarray) -> list[float]:
        column, row = view.pixels(place, (ny, nx))
        return [stack.pixel_to_coord_float("x", column), stack.pixel_to_coord_float("y", row)]

    return [
        {
            "id": f"light-{layer}", "kind": "line", "pin": "image", "layer": layer, "style": dict(_ARROW),
            "points": [point(middle - way), point(middle + way)],
        },
        {
            "id": f"light-text-{layer}", "kind": "text", "pin": "image", "layer": layer, "text": "light",
            "style": {"line_color": _ARROW["line_color"], "font_size": 14.0},
            "points": [point(middle - size * np.array([0.04, 0.09]))],  # below it, whichever way it goes
        },
    ]


def _known(value: float, digits: int) -> float | None:
    """A number for the history; None where it is not known."""
    return round(float(value), digits) if np.isfinite(value) else None


def record_of(result: MagnetizationMap) -> dict:
    """What the history of the saved maps keeps besides both sources: enough to
    make the settings again (settings_from), what was found for each image, what
    athina said of it, and what nobody could check."""
    settings, laid, zero = result.settings, result.laid, result.fitted.zero
    count = len(result.images)
    ticked, by_hand = _each(settings.used, count, True), _each(settings.by_hand, count, None)
    matrix = lambda place: [[round(one, 9) + 0.0 for one in row] for row in laid.view.matrix(place, laid.shape)]
    images = []
    for i, row in enumerate(result.images):
        second = Place(row.place.linear, row.place.shift + laid.pairs[i])
        images.append({
            "image": i + 1,
            "azimuth_typed": row.typed,
            "azimuth_found": _known(row.found, 3),
            "used": row.used,
            **({"left_out": True} if not ticked[i] else {}),
            **({"lies_nowhere": True} if row.lost else {
                # As the console's Warp takes them: from its pixels to those of image 1.
                "matrix_w1_xy": matrix(row.place), "matrix_w2_xy": matrix(second),
            }),
            **({"places_by_hand": [[list(point) for point in one] for one in by_hand[i]]} if by_hand[i] else {}),
            "apart_px": _known(row.apart, 3),
            "match": _known(row.match, 4),
            "contrast": _known(row.contrast, 3),
            "factor": _known(row.factor, 6),
            "noise": _known(row.noise, 6),
            **({"exchanged": True} if row.exchanged else {}),
        })
    doubts = [str(answer) for answer in result.answers if answer.state == ORANGE]
    return {
        "light_direction_degrees": settings.light,
        "light_above_surface_degrees": settings.grazing,
        "w1_bright_along_light": settings.along,
        "fov_rotation_degrees": settings.fov_rotation,
        "vertical_flip": settings.flip_y,
        "directions_in_lab": settings.lab,
        **({TURN_LEFT_KEY: settings.fov_rotation} if settings.lab else {}),
        "zero_from": zero.how,
        "zero_regions_pixel": [list(one) for one in settings.zero],
        "zero_slope_xy": [_known(one, 6) for one in zero.slope],  # XMCD from the middle of the camera to its edge
        "left_out_above_degrees": settings.worst,
        "azimuths_count": "anticlockwise" if laid.laying.sense > 0 else "clockwise",
        # Of all images on the camera, x to the right and y up: shadows hide it. None: the domain walls do not tell it.
        "shift_told_by_walls_px": None if np.isnan(laid.laying.hidden) else [_known(one, 3) for one in laid.laying.by_walls],
        "shift_error_px": _known(laid.laying.hidden, 3),
        "images": images,
        "answers": [{"question": one.question, "state": one.state, "answer": str(one)} for one in result.answers],
        **({"saved_although": doubts} if doubts else {}),
        "not_checked": list(result.unchecked),
    }


def settings_from(record: Mapping) -> Settings:
    """The settings of a saved map, from the step in its history."""
    images = record["images"]
    points = lambda one: tuple(tuple((float(x), float(y)) for x, y in places) for places in one)
    # Nothing given for any image is an empty entry.
    each = lambda values, otherwise: () if all(one == otherwise for one in values) else tuple(values)
    return Settings(
        azimuths=each([None if one["azimuth_typed"] is None else float(one["azimuth_typed"]) for one in images], None),
        light=float(record["light_direction_degrees"]),
        grazing=float(record["light_above_surface_degrees"]),
        along=bool(record["w1_bright_along_light"]),
        zero=tuple(tuple(int(value) for value in one) for one in record["zero_regions_pixel"]),
        fov_rotation=float(record["fov_rotation_degrees"]),
        flip_y=bool(record["vertical_flip"]),
        lab=bool(record["directions_in_lab"]),
        worst=float(record["left_out_above_degrees"]),
        used=each([not one.get("left_out", False) for one in images], True),
        exchanged=each([bool(one.get("exchanged", False)) for one in images], False),
        by_hand=each([points(one["places_by_hand"]) if one.get("places_by_hand") else None for one in images], None),
    )


def call_of(settings: Settings, w1: str, w2: str) -> str:
    """The line of the console that makes the same maps from the datasets
    ``w1`` and ``w2`` (as they are written there)."""
    number = lambda value: f"{float(value) + 0.0:.10g}"
    numbered = lambda ticks, wanted: [i + 1 for i, one in enumerate(ticks) if one == wanted]
    pair = lambda one: f"({number(one[0])}, {number(one[1])})"
    given = []
    if any(a is not None for a in settings.azimuths):
        given.append(f"azimuths=[{', '.join('None' if a is None else number(a) for a in settings.azimuths)}]")
    given += [f"light={number(settings.light)}", f"grazing={number(settings.grazing)}"]
    if settings.zero:
        rectangles = [f"({', '.join(map(str, one))})" for one in settings.zero]
        given.append(f"zero={rectangles[0] if len(rectangles) == 1 else '[' + ', '.join(rectangles) + ']'}")
    if not settings.along:
        given.append("along=False")
    if settings.lab:
        given.append(f"fov_rotation={number(settings.fov_rotation)}")
    given.append(f"flip_y={settings.flip_y}")
    if settings.worst != Settings.worst:
        given.append(f"worst={number(settings.worst)}")
    for name, layers in (("leave_out", numbered(settings.used, False)), ("exchange", numbered(settings.exchanged, True))):
        if layers:
            given.append(f"{name}={layers}")
    places = {
        i + 1: ", ".join(f"[{', '.join(map(pair, one))}]" for one in both) for i, both in enumerate(settings.by_hand) if both
    }
    if places:
        given.append(f"by_hand={{{', '.join(f'{image}: ({text})' for image, text in places.items())}}}")
    return f"MagnetizationMap({', '.join((w1, w2, *given))})"
