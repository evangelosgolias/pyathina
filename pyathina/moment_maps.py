"""XMCD sum rules in every pixel: maps of m_orb and m_spin^eff.

Two energy stacks (w1 and w2, the two helicities) give a spectrum pair in
each pixel; each pair goes through the sum rules of :mod:`pyathina.sum_rules`
with the same settings: the four points of the edge steps, the L₃ | L₂ split
(one energy for all pixels, the one of the spectra the settings were made
on), the holes and the corrections. Per pixel, as in :func:`sum_rules.analyse`:

* the line through the pre-edge taken off both (when asked);
* μ− matched to μ+ at the pre- and post-edge points (when asked), in each
  pixel or once, from the mean of all pixels;
* the edge steps through the levels of the XAS (μ+ + μ−)/2 at those points;
* r, q and p: the integrals from the pre- to the post-edge point, divided by
  the edge step;
* m_orb, m_spin^eff and their ratio.

Every step is linear in the data, so the pixels are worked out together, a
block of them at a time (the memory stays small). Binning (the mean of b×b
pixels) lowers the noise; pixels whose edge step is small next to the median
one (no sample, a shadow) are left out (NaN).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np

from pyathina import sum_rules as sr
from pyathina import xas_edges as xe

MAP_NAMES = {
    "orbital": "m_orb",
    "spin": "m_spin_eff",
    "ratio": "m_orb_over_m_spin",
    "jump": "edge_step",
    "p": "p",
    "q": "q",
    "r": "r",
}
MAP_LABELS = {
    "orbital": "m_orb (μB/atom)",
    "spin": "m_spin^eff (μB/atom)",
    "ratio": "m_orb / m_spin^eff",
    "jump": "Edge step",
    "p": "p",
    "q": "q",
    "r": "r",
}
DEFAULT_MAPS = ("orbital", "spin", "ratio")
# Pixels worked out together: about 2 million values per array (16 MB),
# whatever the number of energies; a dozen such arrays are alive at once.
VALUES_PER_BLOCK = 2_000_000
# A pixel has an edge when its step is more than this share of the one of the
# window's spectra: less is noise, or light that changes over the energies.
EDGE = 0.2


@dataclass
class MomentMaps:
    """The maps (rows × columns after binning; NaN where left out)."""

    orbital: np.ndarray
    spin: np.ndarray
    ratio: np.ndarray
    jump: np.ndarray
    p: np.ndarray
    q: np.ndarray
    r: np.ndarray
    kept: np.ndarray  # the pixels with a large enough edge step
    binning: int
    split: float
    leave_out: float
    # (scale, offset) of w2 when it was matched once, for the whole image (of
    # w1 when the two are swapped).
    matched: tuple[float, float] | None = None
    # What light that is not even over the image then does to m_orb (one
    # standard deviation, μ_B), what the noise does to it there, and how many
    # pairs of pixels tell.
    uneven: tuple[float, float, int] = (0.0, 0.0, 0)
    # The layers of w1 and of w2 without any value, which were left out.
    empty_layers: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    # The camera pixels left out of w1 and w2 at the energies where only one
    # of the two has a value (binned maps; see :func:`paired_images`).
    unpaired: int = 0
    # The kept pixels of the maps that are not of the same camera pixels at all
    # energies (:class:`BinnedPixels`).
    changing: int = 0

    @property
    def uneven_light(self) -> float:
        """What uneven light does to m_orb after one match for the whole
        image, where it is beyond doubt and no trifle; else 0."""
        shared, own, pairs = self.uneven
        if not pairs or shared**2 <= 5.0 * (shared**2 + own**2) / math.sqrt(pairs):
            return 0.0
        # (Of m_spin, as m_orb is mostly noise in a pixel, and may be 0. A tenth
        # of it was all of m_orb in a metal; domains in even light make 0.01,
        # rarely 0.03.)
        return shared if shared > 0.03 * float(np.nanmedian(np.abs(self.spin))) else 0.0

    @property
    def against_the_step(self) -> int:
        """The kept pixels whose r is negative: the white lines point against
        the edge step (a background that falls), and the moments mean nothing."""
        return int(np.count_nonzero(self.r[self.kept] < 0))

    def get(self, key: str) -> np.ndarray:
        return getattr(self, key)


def bin_stack(stack, binning: int) -> np.ndarray:
    """The mean of ``binning`` × ``binning`` pixels of every layer (the
    edge rows and columns that do not fill a block are dropped)."""
    data = np.asarray(stack)
    if data.ndim != 3:
        raise ValueError("A stack of images (energies × rows × columns) is needed.")
    b = max(int(binning), 1)
    if b == 1:
        # No copy, whole-number counts too: the pixels are read (and made
        # float) a block at a time.
        return data
    layers, rows, columns = data.shape
    rows_b, columns_b = rows // b, columns // b
    if rows_b == 0 or columns_b == 0:
        raise ValueError(f"The images are smaller than {b} × {b} pixels.")
    # float32 data stays float32: the binned stacks are half the size.
    binned = np.empty((layers, rows_b, columns_b), dtype=np.result_type(data.dtype, np.float32))
    for layer in range(layers):  # a layer at a time: no copy of the stack
        binned[layer] = _block_means(data[layer, : rows_b * b, : columns_b * b], b)
    return binned


def without_infinities(image) -> np.ndarray:
    """An image with NaN for ±∞ (divided by an I₀ of 0): no value either, but
    nanmean took it for one, and the mean of a whole area was ∞."""
    if image.dtype.kind != "f" or not np.isinf(image).any():
        return image
    return np.where(np.isinf(image), np.nan, image)


class BinnedPixels:
    """Of which camera pixels the means of the bins are, from energy to energy.
    Where these change, uneven light changes the mean, and that can pass for a
    line in the spectrum of the bin."""

    def __init__(self, energies: int, shape: tuple[int, int], b: int) -> None:
        self.blocks = shape[0] // b, b, shape[1] // b, b
        self.ever = np.zeros(self.blocks, dtype=bool)
        self.always = np.ones(self.blocks, dtype=bool)
        # How many they are (energies × rows × columns of the maps).
        self.counts = np.zeros((energies, *self.blocks[::2]), dtype=np.min_scalar_type(b * b))

    def add(self, energy: int, has_value: np.ndarray) -> None:
        """Which camera pixels have a value at the energy of this number."""
        has_value = has_value.reshape(self.blocks)
        self.counts[energy] = count = np.count_nonzero(has_value, axis=(1, 3))
        self.ever |= has_value
        # (A bin without any value there does without that energy.)
        self.always &= has_value | (count == 0)[:, None, :, None]

    def changing(self) -> np.ndarray:
        return np.any(self.ever & ~self.always, axis=(1, 3))


def changing_bins(stack, binning: int, layers) -> np.ndarray:
    """Which pixels of :func:`bin_stack` are not the mean of the same camera
    pixels in all of these ``layers`` (:class:`BinnedPixels`)."""
    data, b = np.asarray(stack), max(int(binning), 1)
    rows, columns = (count // b for count in data.shape[1:])
    if b == 1 or data.dtype.kind not in "fc":
        return np.zeros((rows, columns), dtype=bool)
    pixels = BinnedPixels(len(layers), (rows * b, columns * b), b)
    for index, layer in enumerate(layers):
        pixels.add(index, np.isfinite(data[layer, : rows * b, : columns * b]))
    return pixels.changing()


def _block_means(image: np.ndarray, b: int) -> np.ndarray:
    """The mean of each block of b × b pixels, those without a value left out."""
    rows, columns = image.shape
    image = without_infinities(image)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
        return np.nanmean(image.reshape(rows // b, b, columns // b, b), axis=(1, 3), dtype=np.float64)


def whole_blocks(stack1, stack2, binning: int) -> tuple[np.ndarray, np.ndarray]:
    """Both stacks without the edge rows and columns that fill no block of
    ``binning`` × ``binning`` pixels. ValueError where nothing is left."""
    stacks = [np.asarray(stack) for stack in (stack1, stack2)]
    if any(stack.ndim != 3 for stack in stacks):
        raise ValueError("A stack of images (energies × rows × columns) is needed.")
    if stacks[0].shape[1:] != stacks[1].shape[1:]:
        raise ValueError("w1 and w2 must have images of the same size.")
    b = max(int(binning), 1)
    rows, columns = (count // b * b for count in stacks[0].shape[1:])
    if rows == 0 or columns == 0:
        raise ValueError(f"The images are smaller than {b} × {b} pixels.")
    return stacks[0][:, :rows, :columns], stacks[1][:, :rows, :columns]


def layers_filled(stack: np.ndarray) -> np.ndarray:
    """Whether each layer has a value anywhere (its middle pixel mostly tells)."""
    row, column = stack.shape[1] // 2, stack.shape[2] // 2
    return np.array(
        [bool(np.isfinite(layer[row, column]) or np.isfinite(layer).any()) for layer in stack], dtype=bool
    )


@dataclass
class PairedLayers:
    """Which layers of two stacks every energy comes from."""

    x: np.ndarray  # the energies, ascending, each once
    first: np.ndarray  # the layers of w1
    second: np.ndarray  # the layers of w2, and their energies
    x2: np.ndarray
    # (energies × layers of w2): w2 at the energies of w1, when they differ.
    resample: np.ndarray | None
    # The layers of w1 and of w2 without any value, which are left out.
    empty: tuple[tuple[int, ...], tuple[int, ...]]
    # The images are those of :func:`paired_images`: w2 is at ``x`` already.
    at_x: bool = False
    # Of which camera pixels the means are, when they are binned.
    binned: BinnedPixels | None = None

    def changing(self, kept: np.ndarray) -> int:
        """How many of the ``kept`` pixels of the maps change their camera pixels."""
        return 0 if self.binned is None else int(np.count_nonzero(self.binned.changing() & kept))


def _refuse_repeated(x, layers, whose: str) -> None:
    """ValueError when an energy of ``x`` (ascending) comes from two layers."""
    repeated = np.flatnonzero(np.diff(x) <= xe.SAME_ENERGY)
    if repeated.size:
        first, second = sorted(int(layer) for layer in layers[repeated[0] : repeated[0] + 2])
        raise ValueError(
            f"{whose} the energy {x[repeated[0]]:g} twice (layers {first} and "
            f"{second}): moment maps need each energy once. Remove one of those "
            "layers first."
        )


def paired_layers(x, x2, filled1, filled2) -> PairedLayers:
    """The layers of w1 (at ``x``) and of w2 (at ``x2``; None: at ``x``) that
    go together, in order of energy. ``filled1`` and ``filled2``: whether each
    layer has any value (:func:`layers_filled`)."""
    x = np.asarray(x, dtype=np.float64)
    # An image without any value (I₀ was 0 there) is left out, as the sum
    # rules leave its point out of the spectrum of an area: used, it left
    # every pixel of the maps empty.
    filled1, filled2 = (np.array(filled, dtype=bool) for filled in (filled1, filled2))
    empty = tuple(tuple(int(layer) for layer in np.flatnonzero(~filled)) for filled in (filled1, filled2))
    if x2 is None:
        filled1 &= filled2
    # The layers are not copied: ``layers1`` and ``layers2`` say which layer
    # of each stack every energy (ascending) comes from.
    layers1 = np.argsort(x, kind="stable")
    layers1 = layers1[filled1[layers1]]
    x = x[layers1]
    if x.size >= 8 and np.all(np.isfinite(x)):
        _refuse_repeated(x, layers1, "The stacks have" if x2 is None else "w1 has")
    if x.size < 8 or not np.all(np.diff(x) > 0):
        raise ValueError("The stacks need at least eight different energies.")
    layers2, own = layers1, x
    resample = None  # w2 at the energies of w1, when they differ
    if x2 is not None:
        x2 = np.asarray(x2, dtype=np.float64)
        layers2 = np.argsort(x2, kind="stable")
        layers2 = layers2[filled2[layers2]]
        own = x2[layers2]
        if own.size < 2:
            raise ValueError("w2 has too few points.")
        # (The nearest energy was the first of the two, in the spectrum of the
        # window the last: opposite signs, where the light had changed.)
        _refuse_repeated(own, layers2, "w2 has")
        if own.size != x.size or not np.allclose(own, x, rtol=0.0, atol=xe.SAME_ENERGY):
            # The energies of w1 that w2 covers (as sum_rules.common_grid).
            overlap = (x >= own[0] - xe.SAME_ENERGY) & (x <= own[-1] + xe.SAME_ENERGY)
            x, layers1 = x[overlap], layers1[overlap]
            both = sr.not_missing(x, own)
            x, layers1 = x[both], layers1[both]
            if x.size < 8:
                raise ValueError("w1 and w2 have too few energies in common.")
            nearest = np.argmin(np.abs(own[:, np.newaxis] - x), axis=0)
            if np.allclose(own[nearest], x, rtol=0.0, atol=xe.SAME_ENERGY):
                layers2, own = layers2[nearest], x  # (the energies both have)
            else:
                resample = _resampling(own, x)
    return PairedLayers(x, layers1, layers2, own, resample, empty)


def paired_images(stack1, stack2, layers: PairedLayers, binning: int) -> tuple:
    """The images of w1 and w2 (:func:`whole_blocks`) after the binning, the pairs of layers in them,
    and how many camera pixels were left out. A bin is the mean of the pixels
    that have a value in w1 and in w2 at that energy: with the rim that the
    drift correction left empty in one of them, the two means were of
    different places, and uneven light passed for dichroism."""
    b = max(int(binning), 1)
    if b == 1:  # a pixel without a value in one of them comes out empty
        return stack1, stack2, layers, 0
    stacks = stack1, stack2
    rows, columns = (count // b for count in stack1.shape[1:])
    # float32 data stays float32: the binned stacks are half the size.
    binned = [
        np.empty((layers.x.size, rows, columns), dtype=np.result_type(stack.dtype, np.float32)) for stack in stacks
    ]
    unpaired = np.zeros(stacks[0].shape[1:], dtype=bool)
    pixels = BinnedPixels(layers.x.size, unpaired.shape, b)
    for index, (layer1, layer2) in enumerate(_pairs(layers)):
        one, two = stacks[0][layer1], _mixed(stacks[1], *layer2)
        has1, has2 = np.isfinite(one), np.isfinite(two)
        both = has1 & has2
        pixels.add(index, both)
        if not both.all():
            unpaired |= has1 != has2
            one, two = (np.where(both, image, np.nan) for image in (one, two))
        for images, image in zip(binned, (one, two)):
            images[index] = _block_means(image, b)
    order = np.arange(layers.x.size)
    layers = replace(layers, first=order, second=order, at_x=True, binned=pixels)
    return *binned, layers, int(np.count_nonzero(unpaired))


def _pairs(layers: PairedLayers):
    """For each energy: the layer of w1, and the layers of w2 with their weights."""
    for index, layer in enumerate(layers.first):
        if layers.resample is None:
            yield layer, (layers.second[index : index + 1], np.ones(1))
        else:
            used = np.flatnonzero(layers.resample[index])
            yield layer, (layers.second[used], layers.resample[index, used])


def _mixed(images, layers, weights) -> np.ndarray:
    """The image between ``layers``, whose ``weights`` add up to 1 (one alone:
    as it is). From the differences: a pixel that never changes keeps exactly
    its value, by which it is known (dead, saturated: no moments)."""
    first = images[layers[0]]
    if len(layers) == 1:
        return first
    first = first.astype(np.float64)
    with np.errstate(invalid="ignore"):  # (∞ − ∞ is no value)
        return first + sum(weight * (images[layer] - first) for layer, weight in zip(layers[1:], weights[1:]))


def paired_means(curves, stacks, mask=None) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The spectra of w1 and w2 at the energies of w1, each the mean of the
    pixels (of ``mask``, or all) that have a value in both at that energy, and
    how many pixels were left out for it; NaN where w2 has no energy. None
    when no pixel is without a value: their own means are these then. ``curves``: (energies, mean of each layer) of the two."""
    if all(np.asarray(stack).dtype.kind not in "fc" for stack in stacks):
        return None
    mask = np.ones(stacks[0].shape[1:], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    box = tuple(slice(int(on[0]), int(on[-1]) + 1) for on in (np.flatnonzero(mask.any(axis=1 - k)) for k in (0, 1)))
    stacks, mask = [stack[(slice(None), *box)] for stack in stacks], mask[box]
    used = [np.isfinite(x) & np.isfinite(y) for x, y in curves]
    if all(
        np.isfinite(np.sum(stack[layer][mask], dtype=np.float64))
        for stack, layers in zip(stacks, used) for layer in np.flatnonzero(layers)
    ):
        return None
    (x1, _y1), (x2, _y2) = curves
    if sr.same_energies(x1, x2):
        weights = np.diag((used[0] & used[1]).astype(np.float64))
    else:  # as sum_rules.common_grid interpolates; a repeated energy: the mean of its layers
        own, layer_of, times = np.unique(x2[used[1]], return_inverse=True, return_counts=True)
        weights = np.zeros((x1.size, x2.size))
        if own.size > 1:
            weights[:, used[1]] = (_resampling(own, np.where(used[0], x1, np.inf)) / times)[:, layer_of]
    means, unpaired = np.full((2, x1.size), np.nan), np.zeros(mask.shape, dtype=bool)
    for index, row in enumerate(weights):
        layers = np.flatnonzero(row)
        if not layers.size or not np.all(np.isfinite(row)):
            continue
        one, two = stacks[0][index], _mixed(stacks[1], layers, row[layers])
        has1, has2 = mask & np.isfinite(one), mask & np.isfinite(two)
        unpaired |= has1 != has2
        both = has1 & has2
        if np.any(both):
            means[:, index] = [np.mean(image[both], dtype=np.float64) for image in (one, two)]
    # (Also with none left out: where w2 lies between two layers with unlike
    # rims, the mean of each has other pixels than w1.)
    return *means, int(np.count_nonzero(unpaired))


def pixel_spectra(flat1, flat2, layers: tuple, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """w1 and w2 (energies × pixels) of a block of pixels of two stacks
    (layers × pixels). ``layers``: those of w1, those of w2 and the matrix
    that takes w2 to the energies of w1 (or None)."""
    layers1, layers2, resample = layers
    w1 = flat1[layers1, start:stop].astype(np.float64)
    w2 = flat2[layers2, start:stop].astype(np.float64)
    # A pixel that never changes (dead, saturated) has no edge step:
    # rounding gave it one, and moments of any size.
    with np.errstate(invalid="ignore"):  # (∞ in every layer: divided by 0)
        for values in (w1, w2):
            values[:, np.ptp(values, axis=0) == 0.0] = np.nan
    return w1, w2 if resample is None else resample @ w2


def _two_apart(values) -> tuple[float, float, int]:
    """The variance of an image that pixels two apart share, all of it, and
    how many pairs of such pixels there are."""
    if not np.any(np.isfinite(values)):
        return 0.0, 0.0, 0
    away = values - np.nanmedian(values)
    size = 1.4826 * float(np.nanmedian(np.abs(away)))
    away = np.clip(away, -5.0 * size, 5.0 * size)
    pairs = np.concatenate([(away[2:] * away[:-2]).ravel(), (away[:, 2:] * away[:, :-2]).ravel()])
    pairs = pairs[np.isfinite(pairs)]
    return (float(pairs.mean()) if pairs.size else 0.0), float(np.nanmean(away**2)), int(pairs.size)


def _shared_and_own(values, noise) -> tuple[float, float, int]:
    """The standard deviation of an image that pixels two apart share (what
    changes over the image), the rest (noise), and how many pairs tell.
    ``noise``: an image of the noise alone. Where its pixels share some of it,
    too (each electron makes a spot some camera pixels wide; smoothed images),
    both are binned until they do not."""
    while min(values.shape) >= 8:
        alike, all_noise, count = _two_apart(noise)
        if alike <= 2.5 * all_noise / math.sqrt(max(count, 1)):
            break
        values, noise = (bin_stack(image[np.newaxis], 2)[0] for image in (values, noise))
    shared, all_of_it, pairs = _two_apart(values)
    shared = max(shared, 0.0)
    return math.sqrt(shared), math.sqrt(max(all_of_it - shared, 0.0)), pairs


def _resampling(x_from, x_to) -> np.ndarray:
    """Matrix M with M @ y(x_from) = y interpolated at x_to (NaN outside)."""
    matrix = np.vstack([xe.interpolation_weights(x_from, value) for value in x_to])
    outside = (x_to < x_from[0] - xe.SAME_ENERGY) | (x_to > x_from[-1] + xe.SAME_ENERGY)
    matrix[outside] = np.nan
    return matrix


def _grid(x, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """The integration grid of :func:`sum_rules._integration_grid` and the
    matrix taking the data to it."""
    inside = (x > low) & (x < high)
    grid = np.concatenate([[low], x[inside], [high]])
    matrix = np.zeros((grid.size, x.size))
    matrix[0] = xe.interpolation_weights(x, low)
    matrix[-1] = xe.interpolation_weights(x, high)
    matrix[1:-1, np.flatnonzero(inside)] = np.eye(np.count_nonzero(inside))
    return grid, matrix


def usual_step(jump, expected: float | None = None) -> float:
    """The edge step that ``leave_out`` is a fraction of: the median of the
    pixels that have an edge at all, which is at least EDGE of the
    ``expected`` step (the one of the window's spectra) and of its sign. With
    None expected, or in no pixel, the median of all: where most of the image
    holds none of the element, that is noise, or the slope of the light."""
    jump = np.asarray(jump)
    jump = jump[np.isfinite(jump)]
    if expected is not None and np.isfinite(expected) and abs(expected) > 1e-15:
        with_edge = jump[jump * math.copysign(1.0, expected) > EDGE * abs(expected)]
        jump = with_edge if with_edge.size else jump
    return float(np.median(jump)) if jump.size else 0.0


def pixel_moments(
    x,
    stack1,
    stack2,
    settings: sr.SumRuleSettings,
    *,
    split: float,
    x2=None,
    binning: int = 1,
    leave_out: float = 0.2,
    progress=None,
    cancelled=None,
    match_once: bool = False,
    step: float | None = None,
) -> MomentMaps:
    """The sum rules in every pixel of two stacks (energies × rows ×
    columns) at the energies ``x`` (``x2``: those of the second stack, when
    they differ). ``split``: where the first integral (p) ends, for all
    pixels. ``leave_out``: pixels whose edge step is below this fraction of
    :func:`usual_step` come out NaN (``step``: the edge step of a region that
    has the element). ``progress(done, total)`` is called
    after each block of pixels; ``cancelled()`` true stops the work
    (InterruptedError). ``match_once``: w2 is matched to w1 with one scale and
    one offset, from the mean of all pixels, not in each pixel."""
    x = np.asarray(x, dtype=np.float64)
    stack1, stack2 = whole_blocks(stack1, stack2, binning)
    if stack1.shape[0] != x.size:
        raise ValueError("w1 needs one energy per layer.")
    if len(settings.steps.edges) != 2:
        raise ValueError("The sum rules need two edges (L₃ and L₂, or M₅ and M₄).")
    if x2 is None and stack2.shape[0] != x.size:
        raise ValueError("w1 and w2 must have the same energies.")
    if x2 is not None and stack2.shape[0] != np.size(x2):
        raise ValueError("w2 needs one energy per layer.")
    used_layers = paired_layers(x, x2, layers_filled(stack1), layers_filled(stack2))
    first, second, used_layers, unpaired = paired_images(stack1, stack2, used_layers, binning)
    x, layers1, layers2 = used_layers.x, used_layers.first, used_layers.second
    resample = None if used_layers.at_x else used_layers.resample
    steps = xe.points_inside(settings.steps, x)
    edge = sr.EDGES.get(settings.edge)
    if edge is None:
        raise ValueError(f"Unknown edge: {settings.edge!r}")
    projection = float(settings.polarization) * math.cos(math.radians(float(settings.angle)))
    if not np.isfinite(projection) or projection <= 1e-6:
        raise ValueError("P_c·cos θ must be above zero.")
    split = float(np.clip(float(split), steps.pre, steps.post))

    pre = xe.level_weights(x, steps.pre, steps.average)
    post = xe.level_weights(x, steps.post, steps.average)
    shape = xe.step_sum(x, steps)
    at = xe.step_sum([float(steps.pre), float(steps.post)], steps)
    spread = float(at[1] - at[0])
    if not np.isfinite(spread) or spread < 1e-6:
        raise ValueError("The pre-edge and post-edge points must lie on either side of the edges.")
    grid, to_grid = _grid(x, steps.pre, steps.post)
    line = settings.line
    if line is not None and max(settings.line) >= steps.edges[0]:
        raise ValueError("The pre-edge region must end before the first edge point.")
    # Only the energies the sums use: a NaN elsewhere (a layer missing in a
    # pixel) leaves the pixel as it is.
    used = (pre != 0) | (post != 0) | np.any(to_grid != 0, axis=0)
    if line is not None:  # and those of the line
        used |= np.any(sr.line_weights(x, line) != 0, axis=0)
    pre, post, shape, to_grid = pre[used], post[used], shape[used], to_grid[:, used]
    layers1 = layers1[used]
    if resample is None:
        layers2 = layers2[used]
    else:  # and the layers of w2 they are interpolated from
        resample = resample[used]
        needed = np.any(resample != 0, axis=0)
        resample, layers2 = resample[:, needed], layers2[needed]
    widths = np.diff(grid)
    trapezoid = np.zeros(grid.size)  # weights of the whole integral
    trapezoid[:-1] += 0.5 * widths
    trapezoid[1:] += 0.5 * widths
    up_to = sr.weights_up_to(grid, split)

    _layers, rows, columns = first.shape
    pixels = rows * columns
    flat1 = first.reshape(first.shape[0], pixels)
    flat2 = second.reshape(second.shape[0], pixels)
    results = {key: np.full(pixels, np.nan) for key in ("jump", "p", "q", "r")}
    block = max(256, VALUES_PER_BLOCK // max(int(layers1.size), 1))

    def spectra(start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """μ+ and μ− of a block of pixels (less the line through the pre-edge
        of each)."""
        w1, w2 = pixel_spectra(flat1, flat2, (layers1, layers2, resample), start, stop)
        if line is not None:
            w1, w2 = sr.without_line(x[used], w1, w2, line)
        return (w2, w1) if settings.swap else (w1, w2)

    matched = None
    if settings.match and match_once:
        # The levels of the mean spectra, over the pixels with every value.
        sums, count = np.zeros((2, 2)), 0
        for start in range(0, pixels, block):
            if cancelled is not None and cancelled():
                raise InterruptedError("The moment maps were stopped.")
            plus, minus = spectra(start, min(start + block, pixels))
            levels = np.array([[pre @ plus, post @ plus], [pre @ minus, post @ minus]])
            whole = np.all(np.isfinite(levels), axis=(0, 1))
            sums += levels[..., whole].sum(axis=2)
            count += int(np.count_nonzero(whole))
        ref, own = sums / max(count, 1)
        if not count or not abs(own[1] - own[0]) > 1e-15:
            raise ValueError("w2 has no edge step between the pre- and post-edge points.")
        scale = float((ref[1] - ref[0]) / (own[1] - own[0]))
        matched = scale, float(ref[0] - scale * own[0])
    # What light that differs between μ+ and μ− does to q (matched once).
    left = np.full(pixels, np.nan)
    integral = trapezoid @ to_grid  # weights of ∫ dE from the pre- to the post-edge point
    for start in range(0, pixels, block):
        if cancelled is not None and cancelled():
            raise InterruptedError("The moment maps were stopped.")
        stop = min(start + block, pixels)
        plus, minus = spectra(start, stop)
        if matched is not None:
            minus = matched[1] + matched[0] * minus
        elif settings.match:
            ref_low, ref_high = pre @ plus, post @ plus
            own_low, own_high = pre @ minus, post @ minus
            with np.errstate(divide="ignore", invalid="ignore"):
                scale = (ref_high - ref_low) / (own_high - own_low)
            minus = ref_low + scale * (minus - own_low)
        mean = 0.5 * (plus + minus)
        low, high = pre @ mean, post @ mean
        jump = high - low
        if matched is not None:
            # Before and after the edge they are alike: what is left there is
            # the light, and the whole spectrum has it.
            with np.errstate(divide="ignore", invalid="ignore"):
                share = ((pre + post) @ (plus - minus)) / ((pre + post) @ mean)
                left[start:stop] = share * (integral @ mean) / jump
        slope = jump / spread
        offset = low - slope * float(at[0])
        background = offset + np.outer(shape, slope)
        with np.errstate(divide="ignore", invalid="ignore"):
            xas = (to_grid @ (plus + minus - 2.0 * background)) / jump
            xmcd = (to_grid @ (plus - minus)) / jump
        results["jump"][start:stop] = jump
        results["r"][start:stop] = trapezoid @ xas
        results["q"][start:stop] = trapezoid @ xmcd
        results["p"][start:stop] = up_to @ xmcd
        if progress is not None:
            progress(stop, pixels)

    jump = results["jump"]
    finite = np.isfinite(jump)
    reference = usual_step(jump, step)
    kept = finite & (abs(reference) > 1e-15)
    if abs(reference) > 1e-15:
        kept &= jump * math.copysign(1.0, reference) > float(leave_out) * abs(reference)
    r = results["r"]
    kept &= np.isfinite(r) & (np.abs(r) > 1e-12)
    p = np.where(kept, results["p"], np.nan) / projection
    q = np.where(kept, results["q"], np.nan) / projection
    r = np.where(kept, r, np.nan)
    holes = float(settings.holes)
    a, b = edge["spin_factors"]
    with np.errstate(divide="ignore", invalid="ignore"):
        orbital = -edge["orbital_factor"] * q * holes / r
        spin = -(a * p - b * q) * holes / r * float(settings.spin_correction)
        ratio = np.where(np.abs(spin) > 1e-15, orbital / spin, np.nan)

    def image(values) -> np.ndarray:
        return np.asarray(values, dtype=np.float64).reshape(rows, columns)

    uneven = (0.0, 0.0, 0)
    if matched is not None and np.any(kept):
        # The first two images of w1, before the edge, differ by noise alone.
        first1, first2 = (np.where(kept, flat1[layer].astype(np.float64), np.nan) for layer in layers1[:2])
        noise = first1 * np.nanmean(first2) - first2 * np.nanmean(first1)
        per_q = abs(edge["orbital_factor"] * holes / (projection * float(np.median(results["r"][kept]))))
        shared, own, pairs = _shared_and_own(
            *(image.reshape(rows, columns) for image in (np.where(kept, left, np.nan), noise))
        )
        uneven = per_q * shared, per_q * own, pairs

    return MomentMaps(
        orbital=image(orbital),
        spin=image(spin),
        ratio=image(ratio),
        jump=image(np.where(finite, jump, np.nan)),
        p=image(p * projection),  # as measured (the moments use P_c·cos θ)
        q=image(q * projection),
        r=image(r),
        kept=kept.reshape(rows, columns),
        binning=max(int(binning), 1),
        split=split,
        leave_out=float(leave_out),
        matched=matched,
        uneven=uneven,
        empty_layers=used_layers.empty,
        unpaired=unpaired,
        changing=used_layers.changing(kept.reshape(rows, columns)),
    )


def maps_record(maps: MomentMaps, settings: sr.SumRuleSettings, sources: dict) -> dict:
    """How the maps were made, for their metadata."""
    matched = "w1" if settings.swap else "w2"  # the one that was scaled, to the other
    return {
        "kind": "xmcd moment maps",
        "settings": sr.settings_record(settings),
        "split": float(maps.split),
        "binning": int(maps.binning),
        "leave_out": float(maps.leave_out),
        **(
            {
                f"{matched}_matched": "once, for the whole image",
                f"{matched}_scale": maps.matched[0],
                f"{matched}_offset": maps.matched[1],
            }
            if maps.matched is not None else {}
        ),
        **({"m_orb_change_by_uneven_light": maps.uneven_light} if maps.uneven_light else {}),
        "kept_pixels": int(np.count_nonzero(maps.kept)),
        "pixels": int(maps.kept.size),
        **({"pixels_with_negative_r": maps.against_the_step} if maps.against_the_step else {}),
        **(
            {"layers_without_values": {"w1": list(maps.empty_layers[0]), "w2": list(maps.empty_layers[1])}}
            if any(maps.empty_layers) else {}
        ),
        **({"pixels_with_a_value_in_one_stack_only": int(maps.unpaired)} if maps.unpaired else {}),
        **({"pixels_of_changing_camera_pixels": int(maps.changing)} if maps.changing else {}),
        **{key: str(value) for key, value in sources.items()},
    }
