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
from dataclasses import dataclass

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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
        for layer in range(layers):  # a layer at a time: no copy of the stack
            blocks = data[layer, : rows_b * b, : columns_b * b].reshape(rows_b, b, columns_b, b)
            binned[layer] = np.nanmean(blocks, axis=(1, 3), dtype=np.float64)
    return binned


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
    repeated = np.flatnonzero(np.diff(x) <= 0)
    if repeated.size and x.size >= 8 and np.all(np.isfinite(x)):
        first, second = sorted(int(layer) for layer in layers1[repeated[0] : repeated[0] + 2])
        raise ValueError(
            f"The stacks have the energy {x[repeated[0]]:g} twice (layers {first} and "
            f"{second}): moment maps need each energy once. Remove one of those "
            "layers first."
        )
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
        if own.size != x.size or not np.allclose(own, x, rtol=0.0, atol=1e-9):
            # The energies of w1 that w2 covers (as sum_rules.common_grid).
            overlap = (x >= own[0] - 1e-9) & (x <= own[-1] + 1e-9)
            x, layers1 = x[overlap], layers1[overlap]
            both = sr.not_missing(x, own)
            x, layers1 = x[both], layers1[both]
            if x.size < 8:
                raise ValueError("w1 and w2 have too few energies in common.")
            nearest = np.argmin(np.abs(own[:, np.newaxis] - x), axis=0)
            if np.allclose(own[nearest], x, rtol=0.0, atol=1e-9):
                layers2, own = layers2[nearest], x  # (the energies both have)
            else:
                resample = _resampling(own, x)
    return PairedLayers(x, layers1, layers2, own, resample, empty)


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


def _interpolation(x, at: float) -> np.ndarray:
    """Weights w with w @ y = the data interpolated at ``at`` (x ascending)."""
    weights = np.zeros(x.size)
    if at <= x[0]:
        weights[0] = 1.0
        return weights
    if at >= x[-1]:
        weights[-1] = 1.0
        return weights
    right = int(np.searchsorted(x, at))
    left = right - 1
    t = (at - x[left]) / (x[right] - x[left])
    weights[left] = 1.0 - t
    weights[right] = t
    return weights


def _level_weights(x, at: float, half: float) -> np.ndarray:
    """Weights of :func:`xas_edges.point_level`: the mean within ± ``half``
    of ``at``, or the data interpolated there."""
    near = np.abs(x - float(at)) <= abs(float(half)) + 1e-12
    if np.any(near):
        return near / np.count_nonzero(near)
    return _interpolation(x, float(at))


def _resampling(x_from, x_to) -> np.ndarray:
    """Matrix M with M @ y(x_from) = y interpolated at x_to (NaN outside)."""
    matrix = np.vstack([_interpolation(x_from, value) for value in x_to])
    outside = (x_to < x_from[0] - 1e-9) | (x_to > x_from[-1] + 1e-9)
    matrix[outside] = np.nan
    return matrix


def _grid(x, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """The integration grid of :func:`sum_rules._integration_grid` and the
    matrix taking the data to it."""
    inside = (x > low) & (x < high)
    grid = np.concatenate([[low], x[inside], [high]])
    matrix = np.zeros((grid.size, x.size))
    matrix[0] = _interpolation(x, low)
    matrix[-1] = _interpolation(x, high)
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
    first = bin_stack(stack1, binning)
    second = bin_stack(stack2, binning)
    if first.shape[1:] != second.shape[1:]:
        raise ValueError("w1 and w2 must have images of the same size.")
    if first.shape[0] != x.size:
        raise ValueError("w1 needs one energy per layer.")
    if len(settings.steps.edges) != 2:
        raise ValueError("The sum rules need two edges (L₃ and L₂, or M₅ and M₄).")
    if x2 is None and second.shape[0] != x.size:
        raise ValueError("w1 and w2 must have the same energies.")
    if x2 is not None and second.shape[0] != np.size(x2):
        raise ValueError("w2 needs one energy per layer.")
    used_layers = paired_layers(x, x2, layers_filled(first), layers_filled(second))
    x, layers1, layers2 = used_layers.x, used_layers.first, used_layers.second
    resample = used_layers.resample
    steps = xe.ordered(settings.steps, 0.0)
    if steps.points() != settings.steps.points():
        raise ValueError("The points must be in order: pre-edge, the two edges, post-edge.")
    if steps.pre < x[0] or steps.post > x[-1]:
        raise ValueError("The pre- and post-edge points must lie inside the spectra.")
    edge = sr.EDGES.get(settings.edge)
    if edge is None:
        raise ValueError(f"Unknown edge: {settings.edge!r}")
    projection = float(settings.polarization) * math.cos(math.radians(float(settings.angle)))
    if not np.isfinite(projection) or projection <= 1e-6:
        raise ValueError("P_c·cos θ must be above zero.")
    split = float(np.clip(float(split), steps.pre, steps.post))

    pre = _level_weights(x, steps.pre, steps.average)
    post = _level_weights(x, steps.post, steps.average)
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
    right = int(np.clip(np.searchsorted(grid, split), 1, grid.size - 1))
    t = (split - grid[right - 1]) / (grid[right] - grid[right - 1])
    up_to = np.zeros(grid.size)  # weights of the integral up to the split
    for index in range(right - 1):
        up_to[index] += 0.5 * widths[index]
        up_to[index + 1] += 0.5 * widths[index]
    # The running integral interpolated at the split (as sum_rules.analyse).
    up_to[right - 1] += t * 0.5 * widths[right - 1]
    up_to[right] += t * 0.5 * widths[right - 1]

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
        **{key: str(value) for key, value in sources.items()},
    }
