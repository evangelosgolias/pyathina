"""The direction and size of the magnetization in every pixel, from a stack of
finished XMCD images with a layer for each direction of the light (Analysis > Magnetism >
Magnetization Map…, and MagnetizationMap in the console). No Qt here.

The images are taken as they are: they lie on each other already, and the user
says for each layer where the light goes on the image. Nothing is moved here.

The XMCD of a pixel is the part of its magnetization m along the light. The
light goes down onto the surface at the angle g to it, and along phi on the
image (degrees: 0 to the right, 90 up, as displayed):

    XMCD = mx cos(g) cos(phi) + my cos(g) sin(phi) - mz sin(g)

mx is to the right, my up on the image, and mz plus out of the surface. That is
for "bright: m points along the light"; for "against it" all of it changes its
sign. A linear least-squares fit gives mx, my and mz of each pixel, from the
layers that have a value there.

:func:`magnetization_map` does the whole: a dataset and :class:`Settings` in, a
:class:`MagnetizationMap` out. What cannot be done raises :class:`Refused`, a
ValueError whose text says what to do instead. The noise of the images
(:func:`noise_of`, once for each) does not depend on the settings: a window
gives it again. :func:`saved_maps` makes the datasets with their history,
:func:`settings_from` the settings again from that history, and :func:`call_of`
the console's line. Layers count from 0 here, and from 1 in all texts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b

import cv2
import numpy as np
import xarray as xr
from scipy import ndimage
from scipy.special import chdtr, chdtri

from pyathina.direction_maps import IMAGE, mark_direction_map, mark_size_map
from pyathina.image_operations import ANGLE_UNITS, IMAGE_OPERATIONS_METADATA_KEY, RADIAN_UNITS, append_operation_name
from pyathina.models import ImageStack
from pyathina.processing import available_worker_count
from pyathina.thread_limits import one_matrix_thread

GRAZING_MOST = 80.0  # degrees above the surface: from there on every direction gives the same image
MOST_LAYERS = 60  # (the layers that a pixel has are the bits of one number)
SMALLEST = 32  # px, the side of an image: the noise is read from it
WORST_CONDITION = 200.0  # of the directions: beyond it nothing is told apart
COLOR_PICTURES = ("pyathina_rgb_composite", "pyathina_overlap_classes")  # of rgb_composite, which needs Qt
THREE_AT_LEAST = (
    "Three different directions of the light at least are needed, not close together: with two, a domain that points "
    "out of the surface looks like one that lies in it."
)
AS_GIVEN = (
    "athina takes the images as they are: where they do not lie on each other, the domain walls get a false "
    "magnetization."
)


class Refused(ValueError):
    """What cannot be done, and what to do instead."""


# ------------------------------------------------------- what the user gives
@dataclass(frozen=True)
class Settings:
    """What the user gives."""

    directions: tuple[float | None, ...] = ()  # of the light on the image, degrees, one for each layer; None: not given
    grazing: float = 16.0  # the angle between the light and the surface
    along: bool = True  # bright where m points along the light
    worst: float = 20.0  # directions known worse than this many degrees are left out
    used: tuple[bool, ...] = ()  # one for each layer, or none at all: all are used

    def layers(self) -> list[int]:
        """The layers that are used."""
        return [i for i in range(len(self.directions)) if not self.used or self.used[i]]

    def check(self, count: int) -> None:
        """Refuse what cannot be, for ``count`` layers."""
        if len(self.directions) != count or self.used and len(self.used) != count:
            raise Refused(
                f"There are {count} layers, but {len(self.directions)} directions of the light: one is needed for each."
            )
        missing = [i + 1 for i in self.layers() if self.directions[i] is None or not np.isfinite(self.directions[i])]
        if missing:
            which = "each layer" if len(missing) == count else f"layer {', '.join(map(str, missing))}"
            raise Refused(f"Give the direction of the light in {which}: in degrees, as the light goes on the image.")
        if not 0.0 < self.grazing < GRAZING_MOST:
            raise Refused(
                "The angle between the light and the surface must be above 0°." if not self.grazing > 0.0 else
                f"With the light {_degrees(self.grazing)} above the surface every direction gives the same image: "
                "it shows nothing of the magnetization in the plane. The map needs light at a small angle to it."
            )
        if not 0.0 < self.worst <= 180.0:
            raise Refused("The limit for the directions that are left out must be between 0 and 180°.")
        directions = [self.directions[i] for i in self.layers()]
        if not _solvable(light_ways(directions)):
            raise Refused(THREE_AT_LEAST)


def directions_of(stack: ImageStack) -> tuple[float, ...]:
    """The directions (degrees) that a stack's z axis holds; () when it is not an axis of angles."""
    unit = stack.axis_units("z").strip().casefold()
    if unit not in ANGLE_UNITS:
        return ()
    return tuple(float(a) for a in (np.degrees(stack.z_coords) if unit in RADIAN_UNITS else stack.z_coords))


def check_stack(xmcd: ImageStack) -> None:
    """Refuse what no map can be made of, before anything is calculated."""
    if xmcd.is_4d:
        raise Refused("This is 4D data: extract the chunk first (Extract Chunks…).")
    if np.iscomplexobj(xmcd.data):
        raise Refused("This dataset holds complex values, and no XMCD images.")
    if any(key in xmcd.data_array.attrs for key in COLOR_PICTURES):
        raise Refused("This is a picture in colors, and no stack of XMCD images.")
    if xmcd.n_images < 3:
        raise Refused(
            "The map needs one stack of XMCD images with a layer for each direction of the light, three at least. "
            "Make Stack puts single images into one."
        )
    if xmcd.n_images > MOST_LAYERS:
        raise Refused(
            f"The stack has {xmcd.n_images} layers, the map takes {MOST_LAYERS} at most: one for each direction of the "
            "light."
        )
    if min(xmcd.shape2d) < SMALLEST:
        raise Refused(f"The images have {xmcd.shape2d[1]} × {xmcd.shape2d[0]} pixels: too few to read their noise.")
    if all(_like_brightness(image) for image in xmcd.data):
        raise Refused(
            "All layers have only positive values of about the same size, like images of the brightness. The map takes "
            "finished XMCD images, where 0.05 is 5 %."
        )


def _like_brightness(image: np.ndarray) -> bool:
    step = max(1, int(np.sqrt(image.size / 20_000)))
    some = image[::step, ::step]
    some = some[np.isfinite(some)]
    if not some.size:
        return False
    low, middle = np.percentile(some, (25, 50))
    return bool(middle > 0.5 and low > 0.5 * middle)


# --------------------------------------------------------- the directions
def light_ways(directions: Sequence[float]) -> np.ndarray:
    """(layers x 3) The XMCD of a pixel is a cos(phi) + b sin(phi) + c: (a, b)
    points along the magnetization in the plane, c is the part out of it."""
    phi = np.radians(np.asarray(directions, dtype=np.float64))
    return np.column_stack([np.cos(phi), np.sin(phi), np.ones(phi.size)])


def _solvable(ways: np.ndarray) -> bool:
    return len(ways) >= 3 and np.linalg.cond(ways) < WORST_CONDITION


def _gaps(directions: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """(the directions in order, 0 to 360; how far it is from each to the next one)."""
    around = np.sort(np.asarray(directions, dtype=np.float64) % 360.0)
    return around, np.diff([*around, around[0] + 360.0]) if around.size else around


def times_noisier(directions: Sequence[float]) -> tuple[float, float]:
    """How much noisier these directions make the map than as many evenly round
    the circle: (in the plane, where it is worst; out of it)."""
    ways = light_ways(directions)
    even = light_ways(np.arange(len(ways)) * 360.0 / len(ways))
    own, best = (np.linalg.inv(one.T @ one) for one in (ways, even))
    return float(np.sqrt(np.linalg.eigvalsh(own[:2, :2])[-1] / best[0, 0])), float(np.sqrt(own[2, 2] / best[2, 2]))


# --------------------------------------------------------------- the noise
APART = 6  # px: the noise is read from pixels that far apart; neighbours share it after a turn or a filter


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

    def rows(self, values: np.ndarray, rows: slice) -> np.ndarray:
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
                near = own[: np.searchsorted(own, 3.0 * own[int(0.6827 * own.size)], "right")]  # 3 sigma
                result[k] = np.sqrt(np.mean(near**2)) / 0.9866
        result = result.reshape(self.count)
        unknown = np.isnan(result)
        if unknown.any() and not unknown.all():
            nearest = ndimage.distance_transform_edt(unknown, return_distances=False, return_indices=True)
            result = result[tuple(nearest)]
        return result


def _blurred(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def noise_of(image: np.ndarray) -> np.ndarray:
    """The noise of an XMCD image in each of its tiles, read from its fine
    structure: from pixels APART from each other, away from walls. (Zeros are a
    mask and say nothing.) NaN: too few pixels."""
    image = np.asarray(image, dtype=np.float32)
    tiles, known = _Tiles(image.shape), np.isfinite(image)
    slow = _blurred(np.where(known, image, 0.0).astype(np.float32), 3.0)
    known = cv2.erode(known.astype(np.uint8), np.ones((11, 11), np.uint8), borderValue=0).astype(bool)
    step = max(1, int(np.sqrt(known.size / 200_000)))
    values, rows, columns = [], [], []
    for a, b in ((np.s_[:-APART], np.s_[APART:]), (np.s_[:, :-APART], np.s_[:, APART:])):
        one, other, near, near2 = (whole[part][::step, ::step] for whole in (image, slow) for part in (a, b))
        both = (known[a] & known[b])[::step, ::step] & ((one != 0) | (other != 0))
        row, column = np.nonzero(both)
        if row.size < 100:
            continue
        steep = np.abs(near[both] - near2[both])
        flat = steep <= 3.0 * np.percentile(steep, 30)
        values.append(np.abs(one[both] - other[both])[flat] / np.sqrt(2.0))
        rows.append(row[flat] * step)
        columns.append(column[flat] * step)
    if not values:
        return np.full(tiles.count, np.nan)
    return tiles.scatter(np.concatenate(values), np.concatenate(rows), np.concatenate(columns))


# ----------------------------------------------------------------- the fit
MISFIT_OVER = 11  # px: the misfit of a pixel is that of as many around it
FROM_THE_IMAGES = 0.1  # how much the images' own noise counts beside the misfit around a pixel


class _Fits:
    """The least-squares solution of a pixel for each combination of the
    layers that it can have (a bit for each)."""

    def __init__(self, ways: np.ndarray) -> None:
        self.ways, self.known = ways, {}

    def __call__(self, code: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(3 x layers: what makes a, b and c of the XMCD; for each layer how
        much of its noise is left as misfit); None where the layers do not do."""
        if code not in self.known:
            use, found = [k for k in range(len(self.ways)) if code >> k & 1], None
            if _solvable(self.ways[use]):
                inverse = np.linalg.pinv(self.ways[use])
                solve, left = np.zeros((3, len(self.ways))), np.zeros(len(self.ways))
                solve[:, use] = inverse
                if len(use) > 3:  # (three always fit)
                    left[use] = 1.0 - np.einsum("ia,ai->i", self.ways[use], inverse)
                found = solve.astype(np.float32), np.maximum(left, 0.0).astype(np.float32)
            self.known[code] = found
        return self.known[code]


def _in_blocks(work: Callable[[int, int], None], shape: tuple[int, int]) -> None:
    """``work(first, last)`` for all rows: of a large image in blocks, several side by side."""
    rows, workers = shape[0], available_worker_count()
    if rows * shape[1] < 200_000 or workers == 1:
        work(0, rows)
        return
    size = max(16, -(-rows // (4 * workers)))
    with one_matrix_thread(), ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda first: work(first, min(first + size, rows)), range(0, rows, size)):
            pass


def _fit(xmcd: np.ndarray, used: list[int], ways: np.ndarray, noise: np.ndarray) -> tuple[np.ndarray, ...]:
    """(a, b and c of every pixel, see light_ways; the variances of a, b and c, and
    the covariance of a and b; the misfit, in times of the noise, around each pixel).
    ``noise``: of each used layer, in tiles.

    How large the noise is the misfit says best: it is that of the pixels
    themselves, also where less light fell on them, or after a filter. Of three
    layers, which always fit, only the fine structure of the images says it."""
    (ny, nx), count = xmcd.shape[1:], len(used)
    fits, tiles, ways = _Fits(ways), _Tiles((ny, nx)), ways.astype(np.float32)
    waves = np.full((3, ny, nx), np.nan, np.float32)
    own = np.full((4, ny, nx), np.nan, np.float32)
    left, expected = np.zeros((ny, nx), np.float32), np.zeros((ny, nx), np.float32)

    def rows(first: int, last: int) -> None:
        part = slice(first, last)
        x = np.stack([xmcd[i, part] for i in used]).astype(np.float32).reshape(count, -1)
        spread = np.stack([tiles.rows(one**2, part) for one in noise]).reshape(count, -1)
        code = np.zeros(x.shape[1], np.int64)
        for k in range(count):
            code |= np.isfinite(x[k]).astype(np.int64) << k
        targets = [one[part].reshape(-1) for one in (*waves, *own, left, expected)]  # (views)
        for one in np.unique(code):
            fit = fits(int(one))
            if fit is None:
                continue
            (solve, leaves), at = fit, code == one
            at = slice(None) if at.all() else at
            values, var = x[:, at], spread[:, at]
            missing = [k for k in range(count) if not one >> k & 1]
            if missing:
                values[missing] = 0.0  # (a copy)
            m = solve @ values
            rest = (values - ways @ m) * (leaves > 0)[:, None]
            found = (*m, *(solve**2 @ var), (solve[0] * solve[1]) @ var, (rest**2).sum(axis=0), leaves @ var)
            for target, value in zip(targets, found):
                target[at] = value

    _in_blocks(rows, (ny, nx))
    around = lambda image: cv2.blur(image, (MISFIT_OVER, MISFIT_OVER), borderType=cv2.BORDER_CONSTANT)
    with np.errstate(all="ignore"):
        own_left, own_expected = around(left), around(expected)
        misfit = np.where(own_expected > 0, np.sqrt(own_left / own_expected), np.float32(np.nan))
        prior = FROM_THE_IMAGES * expected
        scale = np.where(own_expected > 0, (own_left + prior) / (own_expected + prior), np.float32(1.0))
        # A pixel with three readings has no misfit itself. Those beside it can say that the noise
        # is larger here than in the images as a whole, but not that it is smaller: their fourth
        # reading may fit by chance, or be made of the other three.
        own *= np.where(expected > 0, scale, np.maximum(scale, np.float32(1.0)))
    return waves, own, misfit


# ------------------------------------------------- one layer against the others
CONTRAST_OFF = 0.10  # a contrast this far from 1 is told
MISFIT_OFF = 1.5  # times the noise
UNFIT = 3.0  # times the noise around a pixel: there nothing fits
UNFIT_MOST = 0.05  # of the pixels: more is told
SPOILED = 0.05  # of the pixels may lie on dirt without making a layer a bad one
ENOUGH = 300  # pixels with magnetization
FEWEST = 50  # pixels: fewer do not tell whether the layers fit
FEWEST_FITTED = 16  # pixels with more than three layers: the misfit of fewer is chance, and is not told


def _left(ways: np.ndarray, x: np.ndarray, noise: np.ndarray) -> float:
    """What the fit leaves of ``x`` (layers x pixels), in times of what the noise alone leaves."""
    left = np.eye(len(ways)) - ways @ np.linalg.pinv(ways)
    return float(np.sqrt(np.mean(np.sum((left @ x) ** 2, axis=0)) / np.sum(left**2 @ noise**2)))


def _telling(ways: np.ndarray, x: np.ndarray, noise: np.ndarray) -> tuple[np.ndarray, float]:
    """(the pixels that tell whether the layers fit together, by how much too
    small their misfit is): those with magnetization, where there are enough,
    without the few that fit worst."""
    solve = np.linalg.pinv(ways)
    waves, inverse = solve @ x, np.linalg.inv((solve * noise**2) @ solve.T)
    magnetic = np.einsum("ip,ij,jp->p", waves, inverse, waves) > 25.0
    if np.count_nonzero(magnetic) >= ENOUGH:
        x = x[:, magnetic]
    left, freedom = (((x - ways @ (solve @ x)) / noise[:, None]) ** 2).sum(axis=0), len(ways) - 3
    # The noise alone has large misfits, too, which are cut off with the others.
    kept = chdtr(freedom + 2, chdtri(freedom, SPOILED)) / (1.0 - SPOILED)
    return x[:, left <= np.quantile(left, 1.0 - SPOILED)], float(np.sqrt(kept))


def _against(ways: np.ndarray, x: np.ndarray, noise: np.ndarray, i: int, rest: list[int]) -> tuple[float, float]:
    """(contrast, offset) of layer i against what the layers ``rest`` ask for:
    the line through both, which have noise of their own, each as much of it."""
    way = ways[i] @ np.linalg.pinv(ways[rest])
    asked = way @ x[rest]
    noise_asked, own = float(np.sum(way**2 * noise[rest] ** 2)), float(noise[i] ** 2)
    (spread_asked, both), (_both, spread) = np.cov(asked, x[i], bias=True)
    if spread_asked < 1.5 * noise_asked:  # nothing but noise
        return np.nan, np.nan
    if spread < 1.2 * own or both == 0:  # a layer without contrast
        contrast = float(both / (spread_asked - noise_asked))
        return contrast, float(x[i].mean() - contrast * asked.mean())
    if both**2 < 0.1 * (spread_asked - noise_asked) * spread:  # it shows something else
        return np.nan, np.nan
    share = own / noise_asked
    more = spread - share * spread_asked
    contrast = float((more + np.sqrt(more**2 + 4.0 * share * both**2)) / (2.0 * both))
    return contrast, float(x[i].mean() - contrast * asked.mean())


def _shared(has: np.ndarray, ways: np.ndarray) -> list[int]:
    """The layers that are compared with each other, from which of them each
    pixel has (layers x pixels): all, where enough pixels have them all. Else
    those that most pixels have together, four at least: a layer without any
    value, or two that never show the same pixel, do not switch the check off."""
    everyone = list(range(len(has)))
    if len(has) < 4 or np.count_nonzero(has.all(axis=0)) >= FEWEST:
        return everyone
    codes, counts = np.unique((has.astype(np.int64) << np.arange(len(has))[:, None]).sum(axis=0), return_counts=True)
    found = [([k for k in everyone if code >> k & 1], count) for code, count in zip(codes.tolist(), counts.tolist())]
    found = [(count, len(layers), layers) for layers, count in found if len(layers) >= 4 and _solvable(ways[layers])]
    return max(found, key=lambda one: one[:2])[2] if found else everyone


def compared(directions: Sequence[float], x: np.ndarray, noise: np.ndarray) -> tuple[list[float], float, int | None]:
    """Each layer against the others: (contrasts, the misfit of all in times of
    the noise, the layer that does not fit). Contrast 1: the layer is as the
    others ask for; -1: w1 and w2 were exchanged in it. Which layer does not fit
    is told by the misfit without it, or, of four, once its contrast is put
    right. The others are then compared without it. NaN: cannot be told."""
    ways, everyone = light_ways(directions), list(range(len(x)))
    if len(x) < 4 or x.shape[1] < FEWEST or not np.isfinite(noise).all():
        return [np.nan] * len(x), np.nan, None
    x, small = _telling(ways, x, noise)
    whole = _left(ways, x, noise) / small
    rest_of = lambda i, layers: [j for j in layers if j != i]
    against = {
        i: _against(ways, x, noise, i, rest_of(i, everyone)) for i in everyone if _solvable(ways[rest_of(i, everyone)])
    }
    tries = []
    for i, (contrast, offset) in against.items():
        if len(x) > 4:
            rest = rest_of(i, everyone)
            tries.append((_left(ways[rest], x[rest], noise[rest]) / small, i))
        elif abs(contrast) > 0.3:
            y, s = x.copy(), noise.copy()
            y[i], s[i] = (y[i] - offset) / contrast, s[i] / abs(contrast)
            tries.append((_left(ways, y, s) / small, i))
    contrasts = [against[i][0] if i in against else np.nan for i in everyone]
    if not tries:
        return contrasts, whole, None
    tries.sort()
    (left, worst), others = tries[0], tries[1][0] if len(tries) > 1 else np.inf
    off = not abs(contrasts[worst] - 1.0) <= CONTRAST_OFF
    clearly = left < 1 + 0.5 * (whole - 1) and others - left > 0.25 * (whole - 1)
    if not (whole > 1.05 and (whole > MISFIT_OFF or off) and clearly):
        return contrasts, whole, None
    good = rest_of(worst, everyone)
    for i in good:
        rest = rest_of(i, good)
        contrasts[i] = _against(ways, x, noise, i, rest)[0] if _solvable(ways[rest]) else np.nan
    return contrasts, whole, worst


# ------------------------------------------------------------- the answers
GOOD, ORANGE, BLACK = "good", "orange", "black"  # black: nothing can check it
MARKS = {GOOD: "✓", ORANGE: "!", BLACK: "–"}
NOISIER = 2.0  # times an even circle: more is told
QUESTIONS = ("Do the directions suffice?", "Does the wave fit?", "How well is the direction known?")


@dataclass(frozen=True)
class Answer:
    """One of the three answers: how sure it is, the answer, and what else to say."""

    question: str
    state: str
    value: str
    notes: tuple[str, ...] = ()

    def __str__(self) -> str:
        return " | ".join((self.value, *self.notes))


@dataclass
class MagnetizationMap:
    """The maps, as arrays that lie as the XMCD images do, and what is to be said of them."""

    settings: Settings
    used: list[int]  # the layers
    angle: np.ndarray  # degrees on the image, -180 to 180: 0 to the right, 90 up; NaN where it is not known
    in_plane: np.ndarray  # in the unit of the XMCD: 0.05 is 5 %
    out: np.ndarray  # plus is out of the surface
    angle_error: np.ndarray  # degrees
    misfit: np.ndarray | None  # times the noise; None of three layers
    contrast: list[float]  # of each layer against the others; NaN: cannot be told, or not used
    odd: int | None  # the layer that does not fit the others
    noise: list[float]  # of each layer; NaN: not used
    left_out: float  # the share of the pixels whose direction is not known well enough
    answers: tuple[Answer, ...]

    @property
    def good(self) -> bool:
        """Whether no answer is orange."""
        return all(answer.state != ORANGE for answer in self.answers)


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _degrees(value: float, digits: int = 0) -> str:
    return _minus(f"{round(value, digits) + 0.0:.{digits}f}°")


def about_the_directions(directions: Sequence[float]) -> Answer:
    around, gaps = _gaps(directions)
    k = int(np.argmax(gaps))
    in_plane, out = times_noisier(directions)
    if max(in_plane, out) <= NOISIER:
        return Answer(QUESTIONS[0], GOOD, f"{around.size} directions", (f"the largest gap is {_degrees(gaps[k])}",))
    first = around[(k + 1) % around.size]
    worse = f"out of the plane {out:.0f}" if out >= in_plane else f"in the plane {in_plane:.0f}"
    return Answer(
        QUESTIONS[0], ORANGE, f"{_degrees(first)} to {_degrees((first + 360.0 - gaps[k]) % 360.0)} only",
        (f"{worse} × noisier than all round the circle",),
    )


def about_the_fit(contrast: Sequence[float], whole: float, odd: int | None, unfit: float) -> Answer:
    """``contrast``: of all layers; ``unfit``: the share of the pixels around which nothing fits."""
    say = lambda state, value, *notes: Answer(QUESTIONS[1], state, value, notes)
    if np.isnan(whole):
        return say(BLACK, "no check", "three layers always fit; four show a mistake, five show in which layer")
    times = f"{whole:.1f} × the noise"
    off = {i: abs(one - 1.0) for i, one in enumerate(contrast) if abs(one - 1.0) > CONTRAST_OFF}  # (not NaN)
    if odd is None and len(off) == 1:
        odd = next(iter(off))
    if odd is not None:
        if odd not in off:
            return say(ORANGE, f"layer {odd + 1} does not fit", "is its direction right?", times)
        value = contrast[odd]
        why = f"{'weaker' if value < 1 else 'stronger'} than the others ask for"
        why = "were w1 and w2 exchanged in its XMCD?" if value < 0 else why
        return say(ORANGE, _minus(f"layer {odd + 1}: contrast {value:.2f}"), why, times)
    if whole > MISFIT_OFF or off:
        return say(
            ORANGE, times,
            "a wrong direction, w1 and w2 exchanged in a layer, a zero that is off, or images beside each other?",
        )
    if unfit > UNFIT_MOST:
        return say(ORANGE, f"{100 * unfit:.0f} % of the area does not fit", "Misfit shows where", times)
    return say(GOOD, times, "no layer stands out")


def about_the_direction(error: float, left_out: float, worst: float, noise_out: float, fit: Answer) -> Answer:
    """``error``: of the usual pixel kept; ``noise_out``: of the part out of the plane."""
    say = lambda state, value, *notes: Answer(QUESTIONS[2], state, value, notes)
    if left_out > 0.995:  # by chance alone some are kept
        return say(ORANGE, "not known", "hardly any pixel is magnetized in the plane, or the noise is too large")
    notes = f"{100 * left_out:.0f} % left out, worse than {worst:g}°", f"out of the plane ± {noise_out:.2g}"
    known = f"± {error:.1f}°"
    if fit.state == ORANGE:
        return say(ORANGE, known, "but the wave does not fit", *notes)
    if fit.state == BLACK:
        return say(BLACK, known, "from the noise of the images alone", *notes)
    return say(GOOD, known, *notes)


# ----------------------------------------------------------------- the maps
def _kept(error: np.ndarray, vague: np.ndarray, worst: float) -> np.ndarray:
    """Where the direction is known: to ``worst`` degrees, and in half of the
    pixels around, too: 4 of 8, at the edge of the image 3 of 5, in a corner 2
    of 3. A pixel without magnetization in the plane is within
    the limit by chance, one of 70; four beside each other are not. (Where the
    layers of a pixel do not go round the circle, noise makes long vectors in
    one direction, which seem to be known: a vector must be as much longer than
    the noise along itself, ``vague``.)"""
    with np.errstate(invalid="ignore"):
        known = ((error < worst) & (vague < worst)).astype(np.uint8)
    near, there = (
        cv2.boxFilter(one, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) - one
        for one in (known, np.ones_like(known))
    )
    return (known > 0) & (2 * near >= there)


def _with_more_than_three(data: np.ndarray, used: list[int]) -> int:
    """How many pixels have a value in more than three of the layers ``used``: those have a misfit."""
    count = np.zeros(data.shape[1:], np.uint8)
    for i in used:
        count += np.isfinite(data[i])
    return int(np.count_nonzero(count > 3))


def _sampled(size: int, most: int = 150_000) -> np.ndarray:
    """At most ``most`` of ``size`` pixels: one of each run of as many, at a
    place that changes from run to run (by the golden section). Every second
    row and column would miss stripes that are one pixel wide."""
    run = -(-size // most)
    runs = np.arange(-(-size // run))
    return np.minimum(runs * run + (runs * 0.6180339887498949 % 1.0 * run).astype(np.int64), size - 1)


def magnetization_map(
    xmcd: ImageStack, settings: Settings, noise: Sequence[np.ndarray] | None = None,
) -> MagnetizationMap:
    """The maps of a stack of XMCD images. ``noise``: noise_of each layer, when it is known already."""
    check_stack(xmcd)
    settings.check(xmcd.n_images)
    used, data = settings.layers(), xmcd.data
    directions = [settings.directions[i] for i in used]
    ways = light_ways(directions)
    tiles = np.stack([noise_of(data[i]) if noise is None else noise[i] for i in used])
    silent = np.isnan(tiles).all(axis=(1, 2))  # layers with too few pixels to read it take that of the others
    if silent.any() and not silent.all():
        tiles[silent] = np.median(tiles[~silent], axis=0)
    at = _sampled(data[0].size)
    some = np.stack([data[i].reshape(-1)[at] for i in used]).astype(np.float64)
    has = np.isfinite(some)
    # A layer without any value is as if it were not there: it is no direction, and nothing is compared with it.
    empty = [i for i, one in zip(used, has) if not one.any() and not np.isfinite(data[i]).any()]
    told = [settings.directions[i] for i in used if i not in empty]
    if not _solvable(light_ways(told)):
        names = ", ".join(str(i + 1) for i in empty)
        which = f"Layer {names} holds" if len(empty) == 1 else f"Layers {names} hold"
        raise Refused(f"{which} no values. {THREE_AT_LEAST}")
    shared = _shared(has, ways)
    some = some[shared][:, has[shared].all(axis=0)]
    # (Without any noise, as calculated images are, the misfit is counted in rounding errors.)
    least = 1e-6 * max(float(np.sqrt(np.mean(some**2))) if some.size else 0.0, 1e-30)
    tiles = np.maximum(tiles, least)
    typical = np.median(tiles.reshape(len(used), -1), axis=1)

    (a, b, c), own, misfit = _fit(data, used, ways, tiles)
    sign, grazing = (1.0 if settings.along else -1.0), np.radians(settings.grazing)
    flat, up = np.cos(grazing), np.sin(grazing)
    with np.errstate(all="ignore"):
        # By the vector of length 1: the square of the signal times that of its noise is 0 in single
        # precision for values of about 1e-9 (differences in A), and every direction was known to 0°.
        length = np.hypot(a, b)
        ea, eb = a / length, b / length
        cross = 2.0 * ea * eb * own[3]
        error = np.degrees(np.sqrt(np.maximum(eb * eb * own[0] + ea * ea * own[1] - cross, 0.0)) / length)
        vague = np.degrees(np.sqrt(np.maximum(ea * ea * own[0] + eb * eb * own[1] + cross, 0.0)) / length)
        kept = _kept(error, vague, settings.worst)
        way = np.degrees(np.arctan2(sign * b, sign * a))
        angle = np.where(kept, (way + 180.0) % 360.0 - 180.0, np.nan).astype(np.float32)
    in_plane, out = (length / flat).astype(np.float32), (-sign / up * c).astype(np.float32)

    contrasts, odd = [np.nan] * len(used), None
    found, whole, worst = compared([directions[k] for k in shared], some, typical[shared])
    for k, one in zip(shared, found):
        contrasts[k] = one
    if worst is not None:
        odd = shared[worst]
    # Too few pixels share four layers: by the misfit map, where it comes from enough pixels. (That of a
    # single pixel is over 1.5 times the noise in one stack of eight, with nothing wrong.)
    if np.isnan(whole) and np.isfinite(misfit).any() and _with_more_than_three(data, used) >= FEWEST_FITTED:
        whole = float(np.nanmedian(misfit))
    fitted = max(np.count_nonzero(np.isfinite(a)), 1)
    left_out = 1.0 - np.count_nonzero(kept) / fitted
    with np.errstate(invalid="ignore"):
        unfit = np.count_nonzero(misfit > UNFIT) / fitted
    everywhere = lambda values: [float(values[used.index(i)]) if i in used else np.nan for i in range(len(data))]
    contrast, odd = everywhere(contrasts), None if odd is None else used[odd]
    fit = about_the_fit(contrast, whole, odd, unfit)
    noise_out = float(np.sqrt(np.median(own[2][kept])) / up) if kept.any() else np.nan
    known = float(np.median(error[kept])) if kept.any() else np.nan
    answers = (
        about_the_directions(told), fit, about_the_direction(known, left_out, settings.worst, noise_out, fit),
    )
    return MagnetizationMap(
        settings, used, angle, in_plane, out, error.astype(np.float32), misfit if len(used) > 3 else None, contrast,
        odd, everywhere(typical), left_out, answers,
    )


# --------------------------------------------------------------- what is saved
OPERATION = "magnetization_map"  # the step in the history of the saved maps
FOLDER = "magnetization"  # they go into the folder "<name of the stack>_magnetization"
SOURCE = "xmcd"  # the stack, in the history. (Until 1.65.0 a map had two: "w1" and "w2".)
FROM_TWO_STACKS = (
    "This map was made by athina 1.65.0 or older from two stacks, one for each helicity. The map is now made from one "
    "stack of XMCD images, so its window cannot be opened again. The map itself stays as it is."
)
# By the end of its name ("Co_xmcd_m_angle"): its unit, and what a dataset holds.
SAVED = {
    "angle": ("deg", "direction of the magnetization"),
    "inplane": ("", "magnetization in the plane"),
    "out": ("", "magnetization out of the plane"),
    "angle_error": ("± deg", "error of the direction"),  # so written, no tool takes it for a direction
}


def fingerprint(stack: ImageStack) -> str:
    """A short text that is another one when any value of a dataset is, or how
    its images lie: tells whether a map still belongs to it."""
    found = blake2b(repr((stack.data.shape, stack.data.dtype.str)).encode(), digest_size=8)
    for values in (stack.x_coords, stack.y_coords, *stack.data):
        found.update(np.ascontiguousarray(values).reshape(-1))
    return found.hexdigest()


def saved_maps(result: MagnetizationMap, xmcd: ImageStack, source: Mapping) -> dict[str, ImageStack]:
    """The maps as datasets with their history, by the ends of their names (see
    SAVED), with the axes of the stack. ``source``: what the history says of the
    stack (how its images lie, its name, file and steps)."""
    images = {
        "angle": result.angle, "inplane": result.in_plane, "out": result.out,
        "angle_error": np.minimum(result.angle_error, np.float32(180.0)),
    }
    record = {"sources": {SOURCE: {**source, "fingerprint": fingerprint(xmcd)}}, **record_of(result)}
    # For color wheel, arrows and histogram. The same maps made again have one name.
    lying = {"zero": 0.0, "of": IMAGE, "map_id": blake2b(repr(record).encode(), digest_size=8).hexdigest()}
    step, maps = {"operation": OPERATION, "function": OPERATION}, {}
    for name, values in images.items():
        unit, what = SAVED[name]
        maps[name] = ImageStack.from_xarray(xr.DataArray(
            np.array(values[np.newaxis]), dims=("z", "y", "x"),  # a copy: the result may be saved once more
            coords={
                "z": xr.DataArray(np.zeros(1), dims=("z",), attrs={"long_name": "layer", "units": "index"}),
                **{axis: xmcd.data_array.coords[axis].copy(deep=True) for axis in ("y", "x")},
            },
            attrs=append_operation_name({
                "long_name": what, "units": unit,
                IMAGE_OPERATIONS_METADATA_KEY: [{**step, "output_quantity": name, **record}],
            }, OPERATION),
        ), name=name, source_path=xmcd.source_path)
    mark_direction_map(maps["angle"].data_array.attrs, **lying)
    mark_size_map(maps["inplane"].data_array.attrs, **lying)
    return maps


def _known(value: float, digits: int) -> float | None:
    """A number for the history; None where it is not known."""
    return round(float(value), digits) if np.isfinite(value) else None


def record_of(result: MagnetizationMap) -> dict:
    """What the history of the saved maps keeps besides the stack: enough to
    make the settings again (settings_from), and what athina said of the map."""
    settings = result.settings
    doubts = [str(answer) for answer in result.answers if answer.state == ORANGE]
    return {
        "light_directions_degrees": list(settings.directions),
        "light_above_surface_degrees": settings.grazing,
        "bright_along_light": settings.along,
        "left_out_above_degrees": settings.worst,
        "layers_left_out": [i + 1 for i in range(len(settings.directions)) if i not in result.used],
        "contrast": [_known(one, 3) for one in result.contrast],
        "noise": [_known(one, 6) for one in result.noise],
        "answers": [{"question": one.question, "state": one.state, "answer": str(one)} for one in result.answers],
        **({"saved_although": doubts} if doubts else {}),
        "not_checked": AS_GIVEN,
    }


def settings_from(record: Mapping) -> Settings:
    """The settings of a saved map, from the step in its history; Refused for one of 1.65.0 or older."""
    if SOURCE not in record["sources"]:
        raise Refused(FROM_TWO_STACKS)
    directions, left_out = record["light_directions_degrees"], record["layers_left_out"]
    return Settings(
        directions=tuple(None if one is None else float(one) for one in directions),
        grazing=float(record["light_above_surface_degrees"]),
        along=bool(record["bright_along_light"]),
        worst=float(record["left_out_above_degrees"]),
        used=tuple(i + 1 not in left_out for i in range(len(directions))) if left_out else (),
    )


def call_of(settings: Settings, xmcd: str) -> str:
    """The line of the console that makes the same maps from the dataset ``xmcd`` (as it is written there)."""
    number = lambda value: "None" if value is None else repr(int(value) if float(value).is_integer() else float(value))
    given = [f"[{', '.join(map(number, settings.directions))}]", f"grazing={number(settings.grazing)}"]
    if not settings.along:
        given.append("along=False")
    if settings.worst != Settings.worst:
        given.append(f"worst={number(settings.worst)}")
    if not all(settings.used):
        given.append(f"leave_out={[i + 1 for i, one in enumerate(settings.used) if not one]}")
    return f"MagnetizationMap({', '.join((xmcd, *given))})"
