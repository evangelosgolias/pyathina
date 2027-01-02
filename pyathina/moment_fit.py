"""Moment maps by a fit: every pixel gets the spectra of a reference region.

:mod:`pyathina.moment_maps` integrates the spectra of each pixel, and the
noise of all energies goes into the moments. Here, as W. Kuch et al., Surface
Science 480, 153 (2001) did, the line shape is taken from the spectra of the
sum rules window (the mean of a region, with little noise), and each pixel
gives two numbers only, how strong its dichroism is at L₃ and at L₂:

1. The light of w1 and w2 differs from place to place. In each pixel w2 is
   multiplied by a straight line in energy, the ratio w1 / w2 outside the
   peaks: where the reference has no dichroism.
2. The pixel is set to 0 before the edge and to 1 above it (its edge step).
3. The difference of the reference is cut at the L₃ | L₂ split. The two parts
   are fitted to the difference of the pixel by linear least squares: the
   strengths p₁ and p₂, 1 and 1 in the region of the reference.
4. p and q of the pixel are those of the reference times the strengths, r is
   that of the reference (the same line shape), and the moments follow by
   :func:`sum_rules.moments`.

**The light line.** Both w1 and w2 are noisy, and a regression of one on the
other, or a mean of the ratios, comes out too low or too high with few counts.
Here the line a + b·E is the one for which Σ g·(w1 − (a + b·E)·w2) vanishes for
two weights g that hold no noise of the pixel (from the reference), so that the
noise averages out. The difference of the reference is not exactly 0 outside
its peaks (the tails of the lines), so 1 and 3 are one set of linear equations,
which counts the tails in: with none, it is 1 and then 3. The reference gets
its own light line the same way first; its tails are not known, so a curve that
falls as 1/E² from the two peaks, by their areas, stands for them, and the points
between the peaks are not used (a weak dichroism there would pass for light).

**The errors.** The scatter of a pixel about its fit gives its noise, and the
noise goes through every step: the light line, the edge step, both strengths.
How the noise grows with the signal is told by all pixels together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from pyathina import moment_maps as mm
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe

# The maps of the standard errors: the key, the name and the label of each.
ERROR_KEYS = ("orbital", "spin", "ratio", "jump", "p", "q")
ERROR_NAMES = {f"{key}_error": f"{mm.MAP_NAMES[key]}_error" for key in ERROR_KEYS}
ERROR_LABELS = {f"{key}_error": f"± of {mm.MAP_LABELS[key]}" for key in ERROR_KEYS}
# Outside the peaks: where the smoothed difference of the reference is below
# this share of its largest value (or within its noise).
OUTSIDE = 0.02
# The light of the reference is found without one in so many of the energies on
# either side of the peaks, the nearest: the foot of a peak is no tail that
# falls as 1/E².
FEET = 3
# A straight line for the light needs this many energies before the first peak
# and after the last one, …
SIDE_POINTS = 4
# … and a signal before the edge, as a share of the one after it. (Nearer to
# 0, a background was taken off, and the ratio of two noises is no light.)
SIGNAL_BEFORE = 0.04
LIGHT_TEXT = {
    "line": "a straight line in energy",
    "constant": f"a constant: fewer than {SIDE_POINTS} energies before or after the peaks",
    "offset": "a constant and an offset: hardly any signal before the edge",
}
# Copies of the reference with noise added, for its uncertainty (with 40 it is
# known to 11 %).
REFERENCE_RUNS = 100
# Pixels that show together how the noise grows with the signal.
NOISE_PIXELS = 4000
# A pixel has another shape than the reference when what the fit leaves under
# the peaks is more than the noise outside them (one pixel in CHANCE is so by
# chance), by more than this share of the difference itself; or when its white
# lines, over its edge step, are higher or lower than those of the reference by
# more than this share and SURE times their noise (its r is another one then).
CHANCE = 1000
MISFIT = 0.1
SURE = 5.0
# Pixels of another shape in more than half of a square of so many pixels a
# side are a particle, not chance (noise shared by neighbours included).
TOGETHER = 5
# w1 and w2 are not on top of each other: by more than so many pixels.
APART = 0.1
# An edge of the sample is this many times steeper than the image is elsewhere.
EDGE_SLOPE = 4.0
# Another exposure of w2 than of w1, by more than this share: the dark level of
# the camera, which has no part in it, then bends the light.
EXPOSURE = 0.1


@dataclass
class Reference:
    """The spectra all pixels are fitted with: w1 and w2 of a region (as
    :func:`sum_rules.common_grid` gives them) and the sum rules for them."""

    x: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    settings: sr.SumRuleSettings
    split: float
    # How the noise (its variance) grows with the signal: 0 not at all, 1 as
    # counts do. Found by fit_moments; the fit of one pixel needs the same.
    growth: float = 1.0


@dataclass
class FittedMaps(mm.MomentMaps):
    """The maps of the fit, with their standard errors."""

    errors: dict = field(default_factory=dict)  # key: image, for ERROR_KEYS
    strengths: np.ndarray | None = None  # (2 × rows × columns): p₁ and p₂
    # Where the spectra have not the shape of the reference (MISFIT).
    other_shape: np.ndarray | None = None
    reference: Reference | None = None
    light: str = "line"  # a key of LIGHT_TEXT
    median_step: float = 0.0  # what ``leave_out`` is a fraction of
    reference_moments: dict = field(default_factory=dict)
    # What the noise of the reference does to all pixels alike.
    reference_error: dict = field(default_factory=dict)
    # The same region as the window shows it, not corrected for the light.
    window_moments: dict = field(default_factory=dict)
    # The scatter of the difference of the two, by the noise.
    window_error: dict = field(default_factory=dict)
    # What w2 of the reference was multiplied by, the mean over the energies.
    light_scale: float = 1.0
    # How far w2 lies beside w1, in pixels of the images (0: nothing tells it).
    apart: float = 0.0
    # How far the moments of the reference move when the straight line of the
    # light is that of w2 / w1, not of w1 / w2 (what a line cannot tell).
    light_doubt: dict = field(default_factory=dict)

    def get(self, key: str) -> np.ndarray:
        return self.errors[key.removesuffix("_error")] if key.endswith("_error") else getattr(self, key)

    @property
    def others(self) -> int:
        """The kept pixels whose spectra have another shape than those of the
        reference; 0 when chance can make as many (it makes a few more than
        one in CHANCE, as the noise is not known better than that). In a large
        image that is more than a small particle: those side by side count."""
        others = self.other_shape & self.kept
        count = int(np.count_nonzero(others))
        by_chance = 5.0 * np.count_nonzero(self.kept) / CHANCE
        if count > by_chance + 3.0 * math.sqrt(by_chance):
            return count
        return int(np.count_nonzero(others & _side_by_side(others)))

    def _light_remark(self) -> str | None:
        """That the window shows other moments of the reference than the fit,
        which corrects the light."""
        moments, shown = self.reference_moments, self.window_moments
        spin = abs(moments.get("spin", 0.0))
        least = {"spin": 0.05 * spin, "orbital": max(0.1 * abs(moments.get("orbital", 0.0)), 0.01 * spin)}
        if not self.reference_error or not any(
            abs(shown.get(key, moments[key]) - moments[key])
            > max(least[key], 2.0 * self.reference_error[key], 3.0 * self.window_error.get(key, 0.0))
            for key in least
        ):
            return None
        numbers = (
            f"m_spin^eff is {moments['spin']:.3g} there, not {shown['spin']:.3g} as in the window, "
            f"and m_orb {moments['orbital']:.2g}, not {shown['orbital']:.2g}"
        )
        if abs(math.log(abs(self.light_scale) or 1.0)) > EXPOSURE:
            return (
                f"w2 was multiplied by about {self.light_scale:.2g} to bring it to w1, by a line in energy: with it, "
                f"{numbers}. If the images hold the dark level of the camera, this is wrong in all pixels, and the "
                "window with Match w2 to w1 is right: take the dark level off w1 and w2 first."
            )
        return (
            "The light of w1 and w2 changes over the energies in the region of the reference, too: with it "
            f"corrected, {numbers}."
        )

    def remarks(self) -> list[str]:
        """What to know about these maps, in words."""
        said = []
        kept = int(np.count_nonzero(self.kept))
        if self.against_the_step:
            said.append("r of the reference is negative (a falling background?): the moments mean nothing.")
        if self.apart:
            said.append(
                f"w2 lies about {self.apart:.1f} pixels beside w1, by the steepest edges in the images: there that "
                "makes a false m_orb, of opposite sign on opposite sides, which is not in the ±. If they are edges "
                "of the sample, correct the drift of w2 against w1 first. (The rim of the field of view is such an "
                "edge, too, and a drift correction moves it: then the sample may lie right, and only the rim is "
                "false.)"
            )
        if others := self.others:
            said.append(
                f"In {others} of {kept} pixels the spectra do not have the shape of the reference "
                "(another oxidation state, a shifted line? At edges: images not on top of each other. All over: "
                "a pattern of the camera, moved by the drift correction?): their moments, and the ±, are uncertain."
            )
        if kept and np.median(np.abs(self.strengths[0][self.kept])) > 3.0:
            said.append(
                "Most pixels have far more dichroism than the reference: does its region hold "
                "opposite domains, which cancel? Draw it inside one domain."
            )
        if self.light == "constant":
            said.append(
                "There are too few energies before or after the peaks: light that changes over the energies "
                "is not corrected."
            )
        if self.light == "offset":
            said.append(
                "w1 and w2 are near 0 before the edge (a background was taken off?): light that changes "
                "over the energies cannot be corrected then. The images as measured are better."
            )
        spin, error = self.reference_moments.get("spin", 0.0), self.reference_error.get("spin", 0.0)
        if light := self._light_remark():
            said.append(light)
        doubt = self.light_doubt
        if any(
            doubt.get(key, 0.0) > max(0.05 * abs(spin), 2.0 * self.reference_error.get(key, 0.0))
            for key in ("spin", "orbital")
        ):
            said.append(
                "The light changes much over the energies, and a straight line corrects it only roughly: "
                f"m_spin^eff is uncertain by about ± {doubt['spin']:.2g} and m_orb by ± {doubt['orbital']:.2g}, "
                "in all pixels alike."
            )
        if self.reference_moments and not self.reference_error:
            said.append(
                f"The reference is so noisy that its own ± cannot be told (m_spin^eff {spin:.2f}): the moments of all "
                "pixels may be far off. Take a larger region."
            )
        elif error > 0.1 * abs(spin):
            said.append(
                f"The reference is noisy (m_spin^eff {spin:.2f} ± {error:.2f}), which moves all pixels "
                "together: a larger region is better."
            )
        return said


@dataclass
class PixelFit:
    """Everything about the fit of one pixel; the spectra are corrected for
    the light and normalised (edge step 1)."""

    x: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    difference: np.ndarray  # w1 − w2 (w2 − w1 when the two are swapped)
    fit: np.ndarray  # the two parts of the reference times the strengths
    scatter: np.ndarray  # the noise of the difference, one standard deviation
    fit_errors: np.ndarray  # the standard error of the fit
    light: np.ndarray  # what w2 was multiplied by
    outside: np.ndarray  # the energies the light was found at
    split: float
    values: dict  # orbital, spin, ratio, jump, p, q, r
    errors: dict  # of ERROR_KEYS
    strengths: tuple[float, float]
    strength_errors: tuple[float, float]
    other_shape: bool
    kept: bool  # False: its edge step is below the least one of the maps


def _side_by_side(mask: np.ndarray) -> np.ndarray:
    """The pixels in a square of TOGETHER × TOGETHER pixels, more than half of
    which are in ``mask``."""
    out = np.zeros(mask.shape, dtype=bool)
    if min(mask.shape) < TOGETHER:
        return out
    squares = np.lib.stride_tricks.sliding_window_view(mask, (TOGETHER, TOGETHER))
    for row, column in np.argwhere(np.count_nonzero(squares, axis=(2, 3)) > TOGETHER**2 // 2):
        out[row : row + TOGETHER, column : column + TOGETHER] = True
    return out


def _pixels_apart(first: np.ndarray, second: np.ndarray, binning: int = 1) -> float:
    """How far the image ``second`` lies beside ``first``, in the pixels of
    the images that were made smaller by ``binning`` to give these two, or 0.0
    when it is less than APART or no more than chance makes. The second is the
    first times light that changes smoothly over the image, plus a constant
    (the dark level), plus the two shifts times the slopes at the edges of the
    sample: slopes that stand out from those all over the image, where a
    pattern of the camera may lie, which the drift correction moves."""
    rows, columns = first.shape
    if min(rows, columns) < 8:
        return 0.0
    first, second = (values / np.nanmean(values) for values in (first, second))
    slopes = np.array(np.gradient(0.5 * (first + second)))
    steep = np.hypot(*slopes)
    edges = steep > EDGE_SLOPE * np.nanmedian(steep)
    y, x = np.meshgrid(np.linspace(-1.0, 1.0, rows), np.linspace(-1.0, 1.0, columns), indexing="ij")
    ones = np.ones_like(x)
    terms = [*(first * term for term in (ones, x, y, x * x, x * y, y * y)), ones, *(slopes * edges)]
    matrix = np.array([term[1:-1, 1:-1].ravel() for term in terms])
    target = second[1:-1, 1:-1].ravel()
    good = np.all(np.isfinite(matrix), axis=0) & np.isfinite(target)
    matrix, target = matrix[:, good], target[good]
    if np.count_nonzero(np.any(matrix[-2:] != 0.0, axis=0)) < 30:  # (no edges: nothing tells)
        return 0.0
    found, _squares, rank, _sizes = np.linalg.lstsq(matrix.T, target, rcond=1e-9)
    if rank < matrix.shape[0]:
        return 0.0
    # The errors from what is left at the edges themselves.
    left = (target - found @ matrix) * (np.linalg.inv(matrix @ matrix.T)[-2:] @ matrix)
    shift = math.hypot(*found[-2:])
    sure = shift > max(APART / binning, SURE * math.sqrt(float(np.sum(left**2))))
    return binning * shift if sure else 0.0


# ------------------------------------------------------------ the reference
def _runs(mask: np.ndarray, least: int) -> np.ndarray:
    """``mask`` without its runs of fewer than ``least`` points."""
    out = mask.copy()
    ends = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    for start, stop in zip(ends[::2], ends[1::2]):
        if stop - start < least:
            out[start:stop] = False
    return out


def _rounding(x, x2) -> np.ndarray:
    """The matrix that rounds w1, measured at ``x``, as much as w2 is rounded
    by its interpolation from ``x2`` to ``x`` (both ascending).

    A straight line between two points at the distances a and b from an energy
    cuts a·b/2 times the curvature off a peak. Left in w2 alone, that is a
    difference of w1 and w2 of the same sign in opposite domains and without
    magnetism; the reference and the pixels both have it, and it was fitted as
    dichroism (integrated, it is 0)."""
    there = np.array([xe.interpolation_weights(x, energy) for energy in x2])
    back = np.array([xe.interpolation_weights(x2, energy) for energy in x])

    def cut(points, given):  # a·b, 0 at a point of ``given``
        right = np.clip(np.searchsorted(given, points), 1, given.size - 1)
        return np.maximum((points - given[right - 1]) * (given[right] - points), 0.0)

    # w1 taken to the energies of w2 and back is rounded twice: as much of it
    # as makes one time. (Not where that needs w1 beyond its own ends.)
    twice, once = cut(x, x2) + back @ cut(x2, x), cut(x, x2)
    share = np.divide(once, twice, out=np.zeros(x.size), where=twice > 0)
    share[back @ ((x2 < x[0]) | (x2 > x[-1])) > 0] = 0.0
    return np.eye(x.size) + share[:, np.newaxis] * (back @ there - np.eye(x.size))


class _Prepared:
    """What is the same for all pixels: the reference at the energies of the
    stacks, its two parts, and the weights of the sums."""

    def __init__(self, reference: Reference, layers: mm.PairedLayers) -> None:
        settings = reference.settings
        if len(settings.steps.edges) != 2:
            raise ValueError("The sum rules need two edges (L₃ and L₂, or M₅ and M₄).")
        spectra = np.array([reference.x, reference.w1, reference.w2], dtype=np.float64)
        spectra = spectra[:, np.all(np.isfinite(spectra), axis=0)]
        if spectra.shape[1] < 12:
            raise ValueError("The spectra of the window need at least twelve energies.")
        known, w1, w2 = spectra[:, np.argsort(spectra[0], kind="stable")]
        inside = (layers.x >= known[0] - xe.SAME_ENERGY) & (layers.x <= known[-1] + xe.SAME_ENERGY)
        self.x = x = layers.x[inside]
        if x.size < 12:
            raise ValueError("The fit needs at least twelve energies that the reference has, too.")
        steps = xe.points_inside(settings.steps, x)
        self.x2, self.resample = layers.x2, None
        if layers.resample is not None:
            # Only the layers of w2 that these energies lie between: a pixel
            # missing in another one left the whole pixel empty (0 · NaN).
            needed = np.any(layers.resample[inside] != 0, axis=0)
            self.x2, self.resample = layers.x2[needed], layers.resample[np.ix_(inside, needed)]
        # What the pixels are read from, and of how many camera pixels each is.
        # (Binned images are interpolated already, their noise is not less for it.)
        if layers.resample is None or layers.at_x:
            self.read = layers.first[inside], layers.second[inside], None
        else:
            self.read = layers.first[inside], layers.second[needed], self.resample
        self.counts = None
        if layers.binned is not None and np.any(layers.binned.changing()):
            self.counts = layers.binned.counts.reshape(layers.x.size, -1)[inside]
        self.settings, self.growth = settings, float(reference.growth)
        self.rounding = None if layers.resample is None else _rounding(x, self.x2)
        self.split = float(np.clip(reference.split, steps.pre, steps.post))
        self.first_part = x <= self.split
        # From −1 to 1, whatever the unit of the energies.
        self.energy = (2.0 * x - x[0] - x[-1]) / (x[-1] - x[0])
        self.pre = xe.level_weights(x, steps.pre, steps.average)
        self.post = xe.level_weights(x, steps.post, steps.average)
        w1, w2 = (np.interp(x, known, y) for y in (w1, w2))
        self.pair = w1, w2
        if self.rounding is not None:
            w1 = self.rounding @ w1
        self._find_outside(w1, w2)
        self._correct_reference(w1, w2)

    def _set_noise(self, signal) -> None:
        """The variance of w1 − w2 at each energy, 1 outside the peaks. Both
        are taken to be equally noisy."""
        level = float(np.mean(signal[self.outside]))
        rise = signal / level - 1.0 if level > 0 else np.zeros(signal.size)
        # At the energies of w1, then (when they are others) at those of w2.
        self.rises = [rise] if self.rounding is None else [rise, np.interp(self.x2, self.x, rise)]
        own = [np.maximum(1.0 + self.growth * rise, 0.05) for rise in self.rises]
        self.smooth = np.sqrt(own[0])
        # What takes independent noise at the energies of w2 to that of w2 as
        # interpolated.
        self.noise_of_w2 = None if self.rounding is None else self.resample * np.sqrt(own[1])
        self.covariance = self._covariance(own)
        self.variance = np.diag(self.covariance).copy()

    def _covariance(self, variances) -> np.ndarray:
        """The covariance of w1 − w2 between the energies, for these
        variances of the layers as measured (as :attr:`rises`)."""
        if self.rounding is None:
            return np.diag(variances[0])
        # w2 as interpolated, and w1 rounded as much: neighbours share noise.
        return 0.5 * sum((take * own) @ take.T for take, own in zip((self.rounding, self.resample), variances))

    def _find_outside(self, w1, w2) -> None:
        """Where the reference has no dichroism: from the difference itself,
        which needs the light line, which needs those energies."""
        x, steps = self.x, self.settings.steps
        self.outside = (x <= steps.pre + steps.average) | (x >= steps.post - steps.average)
        self.peaks = tuple(int(np.argmin(np.abs(x - edge))) for edge in steps.edges)
        for _ in range(8):
            self._set_noise(0.5 * (w1 + w2))
            before, after = self._sides()
            sides = np.where(before | after)[0]
            weight = 1.0 / np.sqrt(self.variance[sides])
            columns = np.array([w2, self.energy * w2])[:, sides] * weight
            line = np.linalg.lstsq(columns.T, w1[sides] * weight, rcond=None)[0]
            difference = w1 - (line[0] + line[1] * self.energy) * w2
            self.difference = difference
            size = np.abs(xe._smooth(difference))
            noise = sr.noise_sigma(difference / self.smooth) * self.smooth
            # (No shorter runs: a point or two is noise, or where the
            # difference passes through 0 between the peaks.)
            outside = ~_runs(size > np.maximum(OUTSIDE * size.max(), 2.0 * noise), 3)
            outside = _runs(outside, 3)
            parts = (self.first_part, ~self.first_part)
            self.peaks = tuple(int(np.argmax(np.where(part, size, -1.0))) for part in parts)
            # The four points are where the user says that there is no peak.
            outside[np.argmin(np.abs(x - steps.pre))] = outside[np.argmin(np.abs(x - steps.post))] = True
            if np.array_equal(outside, self.outside):
                break
            self.outside = outside

    def _sides(self) -> tuple[np.ndarray, np.ndarray]:
        """The energies outside, before the first and after the last peak."""
        away = np.flatnonzero(self.outside)
        before, after = away[away < self.peaks[0]], away[away > self.peaks[1]]
        before, after = before[: before.size - before.size // FEET], after[after.size // FEET :]
        return tuple(np.isin(np.arange(self.x.size), part) for part in (before, after))

    def _correct_reference(self, w1, w2) -> None:
        """The light line of the reference, its parts, and its sum rules."""
        x, steps, settings = self.x, self.settings.steps, self.settings
        before, after = self._sides()
        sides = before | after
        signal = 0.5 * (w1 + w2)
        self.light = "line"
        if self.pre @ signal < SIGNAL_BEFORE * (self.post @ signal):
            self.light = "offset"
        elif min(np.count_nonzero(before), np.count_nonzero(after)) < SIDE_POINTS:
            self.light = "constant"
        ones = np.ones_like(x)
        # What w2 is multiplied by, for each number of the light; the offset
        # is not a factor of w2.
        self.factors = np.array({"line": [ones, self.energy]}.get(self.light, [ones]))
        self.offset = self.light == "offset"
        rows = [*(self.factors * w2), *([ones] if self.offset else [])]
        count = len(rows)
        tails = np.zeros_like(x)
        for part in (self.first_part, ~self.first_part):
            peak = np.where(part & ~self.outside, self.difference, 0.0)
            if np.any(peak):
                away = x - np.sum(np.abs(peak) * x) / np.sum(np.abs(peak))
                tails += peak.sum() / np.maximum(away**2, np.min(np.diff(x)) ** 2)
        if np.count_nonzero(sides) >= count + 3 and np.any(tails):
            rows.append(tails)
        columns = np.array(rows)[:, sides] / np.sqrt(self.variance[sides])
        sizes = np.maximum(np.linalg.norm(columns, axis=1), 1e-300)
        target = w1[sides] / np.sqrt(self.variance[sides])
        found = np.linalg.lstsq((columns / sizes[:, None]).T, target, rcond=None)[0] / sizes
        left = target - found @ columns
        freedom = max(target.size - len(rows), 1)
        noise = math.sqrt(float(left @ left) / freedom)
        ratio = found[: len(self.factors)] @ self.factors
        self.light_scale = float(np.mean(ratio))
        corrected = ratio * w2 + (found[count - 1] if self.offset else 0.0)
        difference = w1 - corrected
        self.signal = 0.5 * (w1 + corrected)

        # The straight line through the pre-edge: its slope, as a share of its
        # height, is that of the reference (a slope of each pixel's own, from
        # a few energies, makes more noise in the edge step than all the rest).
        self.height = np.zeros_like(x)
        self.line = ones
        if settings.line is not None:
            if max(settings.line) >= steps.edges[0]:
                raise ValueError("The pre-edge region must end before the first edge point.")
            middle, _height1, _height2, share = sr.shared_line(x, w1, corrected, settings.line)
            if not np.isfinite(share):
                raise ValueError("w1 and w2 have no level before the edge to draw a line through.")
            self.height = sr.line_weights(x, settings.line)[0]
            self.line = 1.0 + float(share) * (x - middle)
        self.step = self._less_line(self.post) - self._less_line(self.pre)
        self.jump = float(self.step @ self.signal)
        self.result = sr.analyse(x, w1, corrected, self._settings_here())
        if not np.isfinite(self.jump) or abs(self.jump) < 1e-15:
            raise ValueError("The reference has no edge step between the pre- and post-edge points.")
        self.light_doubt = self._light_the_other_way(w1, w2, rows[len(self.factors) + self.offset :], sides)
        self.noises = noise / math.sqrt(2.0), noise / math.sqrt(2.0) / ratio
        # The two parts, w1 − w2, for an edge step of 1.
        self.parts = np.array([difference * self.first_part, difference * ~self.first_part]) / self.jump
        self._weigh_white_lines()
        self.noise_squares = [np.count_nonzero(part) * (noise / self.jump) ** 2 for part in self.parts]
        # (The scatter of the quiet energies alone is a little low.)
        self._check_dichroism(max(noise, sr.noise_sigma(difference / self.smooth)) / abs(self.jump), freedom)
        self._set_moments()

        # The weights of the sums: what the terms are in the reference (free
        # of the noise of the pixel), each energy as its noise allows.
        terms = [*(self.factors * self.signal), *([ones] if self.offset else [])]
        self.lights = len(terms)
        self.weights = np.array([*(term * self.outside for term in terms), *self.parts]) / self.variance
        self.shared = self.weights @ self.covariance @ self.weights.T

    def _light_the_other_way(self, w1, w2, tails, sides) -> dict:
        """How far the moments of the reference move when w2 is divided by the
        straight line of w2 / w1, not multiplied by that of w1 / w2. Light
        that changes by a share s over the energies is neither exactly, and
        the two differ by s² of the whole signal: with a background of some
        edge steps under a small dichroism, that counts."""
        if self.light != "line":
            return {}
        weight = 1.0 / np.sqrt(self.variance[sides])
        columns = np.array([*(self.factors * w1), *tails])[:, sides] * weight
        sizes = np.maximum(np.linalg.norm(columns, axis=1), 1e-300)
        found = np.linalg.lstsq((columns / sizes[:, None]).T, w2[sides] * weight, rcond=None)[0] / sizes
        ratio = found[: len(self.factors)] @ self.factors
        if not np.all(ratio > 0):
            return {}
        try:
            other = sr.analyse(self.x, w1, w2 / ratio, self._settings_here()).moments
        except ValueError:
            return {}
        return {key: abs(float(other[key] - self.result.moments[key])) for key in ("orbital", "spin")}

    def _weigh_white_lines(self) -> None:
        """The weights that give the edge step of a mean spectrum from the
        height of its white lines, if they are those of the reference."""
        shape = xe.step_sum(self.x, self.settings.steps)
        under = np.array([self.line, shape])
        levels = np.array([self.pre, self.post])
        white = self.signal - np.linalg.solve(levels @ under.T, levels @ self.signal) @ under
        columns = np.array([*under, white / self.jump])
        weighted = columns / self.variance
        self.white_lines = np.linalg.solve(weighted @ columns.T, weighted)[2]

    def _less_line(self, weights) -> np.ndarray:
        """``weights`` of a level, for spectra without the line through the
        pre-edge taken off."""
        return weights - float(weights @ self.line) * self.height

    def _settings_here(self) -> sr.SumRuleSettings:
        settings = self.settings.copy()
        settings.split = self.split
        return settings

    def as_in_window(self) -> dict:
        """The moments of the reference as the window shows them, without the
        light line."""
        try:
            return sr.analyse(self.x, *self.pair, self._settings_here()).moments
        except ValueError:
            return self.result.moments

    def _check_dichroism(self, noise: float, freedom: int) -> None:
        """Refuses a reference without a clear dichroism in both parts: with
        squares that ``noise`` (known from ``freedom`` energies) can make."""
        names = xe.EDGE_SETS[sr.EDGES[self.settings.edge]["edge_set"]]["names"]
        for part, name in zip(self.parts, names):
            used = int(np.count_nonzero(part))
            by_noise = used + 5.0 * math.sqrt(2.0 * used + 2.0 * used**2 / freedom)
            if not np.sum(part**2 / self.variance) > max(by_noise * noise**2, 1e-14):
                raise ValueError(
                    f"The spectra of this window show no clear dichroism at {name}, and every pixel is fitted with "
                    "it. Draw the region inside one domain (opposite domains cancel), or make it larger."
                )

    def _set_moments(self) -> None:
        """The moments of each part alone. The formulas are linear in p and
        q, so a pixel has p₁ times the first and p₂ times the second."""
        settings, result = self.settings, self.result
        rest = {
            "edge": settings.edge, "holes": settings.holes, "polarization": settings.polarization,
            "angle": settings.angle, "spin_correction": settings.spin_correction,
        }
        pairs = ((result.p, result.p), (0.0, result.q - result.p))
        parts = [sr.moments(p, q, result.r, **rest) for p, q in pairs]
        # (orbital, spin, p, q) × (first part, second part)
        self.per_strength = np.array(
            [[part["orbital"] for part in parts], [part["spin"] for part in parts], *zip(*pairs)]
        )

    # -------------------------------------------------------------- pixels
    def spectra(self, flat1, flat2, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """w1 and w2 (energies × pixels) of a block of pixels of two stacks
        (layers × pixels), as :meth:`fit` takes them."""
        w1, w2 = mm.pixel_spectra(flat1, flat2, self.read, start, stop)
        return w1 if self.rounding is None else self.rounding @ w1, w2

    def fit(self, w1, w2, counts=None) -> dict:
        """The fit of pixels: w1 and w2 are energies × pixels, and every
        number that comes out has one value per pixel. ``counts``: how many
        camera pixels each value is the mean of (None: as many at all
        energies)."""
        count, pixels = self.weights.shape[0], w1.shape[1]
        lights, factors = self.lights, self.factors
        matrix = np.empty((pixels, count, count))
        for index, factor in enumerate(factors):
            matrix[:, :, index] = ((self.weights * factor) @ w2).T
        if self.offset:
            matrix[:, :, lights - 1] = self.weights.sum(axis=1)
        for index, part in enumerate(self.parts):
            column = self.weights @ part
            # The noise of the reference adds to the squares of its parts.
            column[lights + index] -= self.noise_squares[index]
            matrix[:, :, lights + index] = column
        good = np.all(np.isfinite(matrix), axis=(1, 2)) & np.all(np.isfinite(w1), axis=0)
        matrix[~good] = np.eye(count)
        # (No signal outside the peaks: nothing tells the light.)
        scaled = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-300)
        scaled /= np.maximum(np.linalg.norm(scaled, axis=2, keepdims=True), 1e-300)
        good &= np.abs(np.linalg.det(scaled)) > 1e-9
        matrix[~good] = np.eye(count)
        inverse = np.linalg.inv(matrix)
        found = np.einsum("nij,jn->ni", inverse, np.where(good, self.weights @ w1, np.nan))
        ratio = (found[:, : len(factors)] @ factors).T
        corrected = ratio * w2
        if self.offset:
            corrected += found[:, lights - 1]
        heights = found[:, lights:]
        left = w1 - corrected - (heights @ self.parts).T
        # A mean of fewer camera pixels is noisier by this much.
        noisier = np.ones((1, pixels)) if counts is None else np.sqrt(counts.max(axis=0) / np.maximum(counts, 1))
        squares = (left / noisier) ** 2 / self.variance[:, None]
        noise = squares.sum(axis=0) / (self.x.size - count)
        jump = 0.5 * (self.step @ (w1 + corrected))
        # The errors of both heights and of the edge step. The step has the
        # noise of w1 + w2, which is not that of w1 − w2, and of the light.
        shared = np.broadcast_to(self.shared, matrix.shape).copy()
        beside_step = self.white_lines - self.step
        of_step, of_white_lines = (
            np.full(pixels, float(sums @ self.covariance @ sums)) for sums in (self.step, beside_step)
        )
        for pixel in np.flatnonzero(np.any(noisier != 1.0, axis=0)):
            sums = np.vstack([self.weights, self.step, beside_step]) * noisier[:, pixel]
            own = sums @ self.covariance @ sums.T
            shared[pixel], of_step[pixel], of_white_lines[pixel] = own[:count, :count], own[-2, -2], own[-1, -1]
        spread = inverse @ shared @ inverse.transpose(0, 2, 1) * noise[:, None, None]
        to_step = np.zeros((pixels, 3, count))
        to_step[:, 0, lights] = to_step[:, 1, lights + 1] = 1.0
        for index, factor in enumerate(factors):
            to_step[:, 2, index] = 0.5 * ((self.step * factor) @ w2)
        spread = to_step @ spread @ to_step.transpose(0, 2, 1)
        spread[:, 2, 2] += 0.25 * noise * of_step
        with np.errstate(divide="ignore", invalid="ignore"):
            strengths = heights / jump[:, None]
            by_step = np.zeros((pixels, 2, 3))
            by_step[:, 0, 0] = by_step[:, 1, 1] = 1.0 / jump
            by_step[:, :, 2] = -strengths / jump[:, None]
            errors = by_step @ spread @ by_step.transpose(0, 2, 1)
            orbital, spin, p, q = self.per_strength @ strengths.T
            shares = np.einsum("ai,nij,bj->nab", self.per_strength, errors, self.per_strength)
            ratios = np.where(np.abs(spin) > 1e-15, orbital / spin, np.nan)
            of_ratio = shares[:, 0, 0] - 2.0 * ratios * shares[:, 0, 1] + ratios**2 * shares[:, 1, 1]
            inside = ~self.outside
            under = squares[inside].sum(axis=0) / max(np.count_nonzero(inside) - 2, 1)
            beside = squares[self.outside].sum(axis=0) / max(np.count_nonzero(self.outside) - lights, 1)
            size = np.mean((heights @ self.parts[:, inside]) ** 2 / self.variance[inside], axis=1)
            size = np.maximum(size, (1e-3 * jump) ** 2)  # (no noise at all)
            other_shape = (under > self._most_scatter() * beside) & (under - beside > MISFIT**2 * size)
            apart = np.abs(0.5 * (self.white_lines @ (w1 + corrected)) / jump - 1.0)
            other_shape |= apart > np.maximum(MISFIT, SURE * 0.5 * np.sqrt(of_white_lines * noise) / np.abs(jump))

        def root(values):
            return np.sqrt(np.maximum(values, 0.0))

        return {
            "values": {"orbital": orbital, "spin": spin, "ratio": ratios, "jump": jump, "p": p, "q": q},
            "errors": {
                "orbital": root(shares[:, 0, 0]),
                "spin": root(shares[:, 1, 1]),
                "ratio": root(of_ratio) / np.abs(spin),
                "jump": root(spread[:, 2, 2]),
                "p": root(shares[:, 2, 2]),
                "q": root(shares[:, 3, 3]),
            },
            "strengths": strengths.T,
            "strength_errors": root(np.array([errors[:, 0, 0], errors[:, 1, 1]])),
            "strength_covariance": errors,
            "noise": noise,
            "noisier": noisier,
            "other_shape": other_shape,
            "corrected": corrected,
            "ratio": ratio,
            "left": left,
        }

    def _most_scatter(self) -> float:
        """The scatter under the peaks, over the one outside, that one pixel
        in CHANCE has with the shape of the reference."""
        from scipy.stats import f as ratio_of_variances

        inside = int(np.count_nonzero(~self.outside))
        return float(
            ratio_of_variances.isf(
                1.0 / CHANCE, max(inside - 2, 1), max(self.x.size - inside - self.lights, 1)
            )
        )

    def noise_growth(self, w1, w2) -> float:
        """How the noise of these pixels grows with the signal
        (:attr:`Reference.growth`), from the second differences of what the
        fit leaves: a line of another shape hardly counts in them."""
        left = self.fit(w1, w2)["left"]
        left = left[:, np.all(np.isfinite(left), axis=0)]
        if left.shape[1] < 50:
            return 1.0
        # What the squares of these are for noise that does not grow, and for
        # its growth: the interpolation of w2 leaves less noise where the
        # steps are finer, and none of it between three energies on one of its
        # straight pieces, which are left out.
        second = np.diff(np.eye(self.x.size), n=2, axis=0)
        columns = np.array([
            np.sum((second @ self._covariance(own)) * second, axis=1) / 6.0
            for own in ([np.ones_like(rise) for rise in self.rises], self.rises)
        ])
        some = columns[0] > 1e-3 * np.max(columns[0])
        columns = columns[:, some]
        rough = (second[some] @ left) ** 2 / 6.0
        size = np.median(rough, axis=0)
        rough = np.median(rough[:, size > 0] / size[size > 0], axis=1)
        if not np.all(np.isfinite(rough)) or np.ptp(columns[1] / columns[0]) < 1e-6:
            return 1.0
        expected = columns[0].copy()
        for _ in range(5):  # (each point as sure as its share: its error grows with it)
            constant, slope = np.linalg.lstsq((columns / expected).T, rough / expected, rcond=None)[0]
            expected = np.maximum(constant * columns[0] + slope * columns[1], 0.05 * abs(constant) * columns[0] + 1e-300)
        return float(np.clip(slope / constant, 0.0, 2.0)) if constant > 0 else 1.0


# ----------------------------------------------------------------- the maps
def fit_moments(
    x,
    stack1,
    stack2,
    reference: Reference,
    *,
    x2=None,
    binning: int = 1,
    leave_out: float = 0.2,
    progress=None,
    cancelled=None,
) -> FittedMaps:
    """The moments of every pixel of two stacks (energies × rows × columns),
    each fitted with ``reference``. The other arguments are those of
    :func:`moment_maps.pixel_moments`. A pixel without a value at any energy
    comes out empty."""
    x = np.asarray(x, dtype=np.float64)
    stack1, stack2 = mm.whole_blocks(stack1, stack2, binning)
    if stack1.shape[0] != x.size:
        raise ValueError("w1 needs one energy per layer.")
    if stack2.shape[0] != (x.size if x2 is None else np.size(x2)):
        raise ValueError("w1 and w2 must have the same energies." if x2 is None else "w2 needs one energy per layer.")
    layers = mm.paired_layers(x, x2, mm.layers_filled(stack1), mm.layers_filled(stack2))
    first, second, layers, unpaired = mm.paired_images(stack1, stack2, layers, binning)
    prepared = _Prepared(reference, layers)
    rows, columns = first.shape[1:]
    pixels = rows * columns
    flat1, flat2 = (stack.reshape(stack.shape[0], pixels) for stack in (first, second))
    some = np.unique(np.linspace(0, pixels - 1, min(pixels, NOISE_PIXELS)).astype(int))
    growth = prepared.noise_growth(*prepared.spectra(flat1[:, some], flat2[:, some], 0, some.size))
    reference = replace(reference, growth=growth)
    prepared = _Prepared(reference, layers)

    values = {key: np.full(pixels, np.nan) for key in ("orbital", "spin", "ratio", "jump", "p", "q")}
    errors = {key: np.full(pixels, np.nan) for key in ERROR_KEYS}
    strengths = np.full((2, pixels), np.nan)
    other_shape = np.zeros(pixels, dtype=bool)
    beside = np.full((2, pixels), np.nan)  # w1 and w2 without dichroism
    block = max(256, mm.VALUES_PER_BLOCK // prepared.x.size)
    for start in range(0, pixels, block):
        if cancelled is not None and cancelled():
            raise InterruptedError("The moment maps were stopped.")
        stop = min(start + block, pixels)
        spectra = prepared.spectra(flat1, flat2, start, stop)
        beside[:, start:stop] = [values[prepared.outside].mean(axis=0) for values in spectra]
        found = prepared.fit(*spectra, None if prepared.counts is None else prepared.counts[:, start:stop])
        for images, numbers in ((values, found["values"]), (errors, found["errors"])):
            for key, image in images.items():
                image[start:stop] = numbers[key]
        strengths[:, start:stop] = found["strengths"]
        other_shape[start:stop] = found["other_shape"]
        if progress is not None:
            progress(stop, pixels)

    jump = values["jump"]
    finite = np.isfinite(jump)
    median = mm.usual_step(jump, prepared.jump)
    kept = finite & _enough(jump, median, leave_out)
    for image in (*(values[key] for key in values if key != "jump"), *errors.values(), *strengths):
        image[~kept] = np.nan

    def image(numbers) -> np.ndarray:
        return numbers.reshape(*numbers.shape[:-1], rows, columns)

    result = prepared.result
    names = ("orbital", "spin", "ratio")
    shown = prepared.as_in_window()
    reference_error, window_error = _reference_error(prepared, reference, layers)
    return FittedMaps(
        **{key: image(numbers) for key, numbers in values.items()},
        r=image(np.where(kept, result.r, np.nan)),
        kept=image(kept),
        binning=max(int(binning), 1),
        split=prepared.split,
        leave_out=float(leave_out),
        empty_layers=layers.empty,
        unpaired=unpaired,
        changing=layers.changing(image(kept)),
        errors={key: image(numbers) for key, numbers in errors.items()},
        strengths=image(strengths),
        other_shape=image(other_shape & kept),
        reference=reference,
        light=prepared.light,
        median_step=median,
        reference_moments={key: float(result.moments[key]) for key in names},
        reference_error=reference_error,
        window_moments={key: float(shown[key]) for key in names},
        window_error=window_error,
        light_scale=prepared.light_scale,
        apart=_pixels_apart(*image(beside), max(int(binning), 1)),
        light_doubt=prepared.light_doubt,
    )


def _reference_error(prepared: _Prepared, reference: Reference, layers: mm.PairedLayers) -> tuple[dict, dict]:
    """What the noise of the reference does to its moments, and so to all
    pixels alike: the scatter over copies with as much noise again (as
    :func:`sum_rules.noise_uncertainty`, with the light line in it); and to
    their difference from those of the window. Both are empty when nearly all
    copies are refused: the noise hides the dichroism."""
    generator = np.random.default_rng(0)
    names, found = ("orbital", "spin", "ratio"), []
    for _ in range(REFERENCE_RUNS):
        noises = [prepared.smooth * generator.normal(0.0, 1.0, prepared.x.size) for _w in prepared.pair]
        if prepared.noise_of_w2 is not None:
            noises[1] = prepared.noise_of_w2 @ generator.normal(0.0, 1.0, prepared.noise_of_w2.shape[1])
        noisy = [y + size * noise for y, size, noise in zip(prepared.pair, prepared.noises, noises)]
        try:
            copy = _Prepared(replace(reference, x=prepared.x, w1=noisy[0], w2=noisy[1]), layers)
        except ValueError:
            continue
        shown = copy.as_in_window()
        found.append([[copy.result.moments[key], copy.result.moments[key] - shown[key]] for key in names])
    if len(found) < 5:
        return {}, {}
    return tuple(
        {key: float(error) for key, error in zip(names, errors)} for errors in np.std(found, axis=0, ddof=1).T
    )


def _enough(jump, median: float, leave_out: float):
    """Whether an edge step is above the fraction ``leave_out`` of the median
    one, and of its sign (as in :func:`moment_maps.pixel_moments`)."""
    if abs(median) <= 1e-15:
        return np.zeros(np.shape(jump), dtype=bool)
    return np.asarray(jump) * math.copysign(1.0, median) > float(leave_out) * abs(median)


def fit_pixel(
    x,
    stack1,
    stack2,
    reference: Reference,
    row: int,
    column: int,
    *,
    x2=None,
    binning: int = 1,
    empty_layers=((), ()),
    leave_out: float = 0.0,
    median_step: float | None = None,
) -> PixelFit:
    """The fit of one pixel of the maps (``row`` and ``column`` after the
    binning), by the same code. ``reference`` (with its ``growth``),
    ``empty_layers``, ``leave_out`` and ``median_step`` are those of the maps
    (:class:`FittedMaps`, or :func:`from_record`)."""
    b = max(int(binning), 1)
    pieces = []
    for stack in (stack1, stack2):
        if not (0 <= row < stack.shape[1] // b and 0 <= column < stack.shape[2] // b):
            raise ValueError("The pixel lies outside the images of w1 or w2.")
        pieces.append(np.asarray(stack[:, row * b : (row + 1) * b, column * b : (column + 1) * b]))
    x = np.asarray(x, dtype=np.float64)
    if pieces[0].shape[0] != x.size or pieces[1].shape[0] != (x.size if x2 is None else np.size(x2)):
        raise ValueError("w1 and w2 need one energy per layer.")
    filled = [
        ~np.isin(np.arange(piece.shape[0]), np.asarray(empty, dtype=int))
        for piece, empty in zip(pieces, empty_layers)
    ]
    *binned, layers, _unpaired = mm.paired_images(*pieces, mm.paired_layers(x, x2, *filled), b)
    prepared = _Prepared(reference, layers)
    w1, w2 = prepared.spectra(*(images.reshape(-1, 1) for images in binned), 0, 1)
    found = prepared.fit(w1, w2, prepared.counts)
    jump = float(found["values"]["jump"][0])
    if not np.isfinite(jump):
        raise ValueError("This pixel has no value at some energy, or no signal.")
    w1, w2 = w1[:, 0], found["corrected"][:, 0]
    mean = 0.5 * (w1 + w2)
    below = float(prepared._less_line(prepared.pre) @ mean) + float(prepared.height @ mean) * prepared.line
    sign = -1.0 if prepared.settings.swap else 1.0
    strengths = found["strengths"][:, 0]
    return PixelFit(
        x=prepared.x,
        w1=(w1 - below) / jump,
        w2=(w2 - below) / jump,
        difference=sign * (w1 - w2) / jump,
        fit=sign * (strengths @ prepared.parts),
        scatter=np.sqrt(found["noise"][0] * prepared.variance) * found["noisier"][:, 0] / abs(jump),
        fit_errors=np.sqrt(np.maximum(
            np.einsum("ia,ij,ja->a", prepared.parts, found["strength_covariance"][0], prepared.parts), 0.0
        )),
        light=found["ratio"][:, 0],
        outside=prepared.outside,
        split=prepared.split,
        values={**{key: float(value[0]) for key, value in found["values"].items()}, "r": prepared.result.r},
        errors={key: float(value[0]) for key, value in found["errors"].items()},
        strengths=tuple(float(value) for value in strengths),
        strength_errors=tuple(float(value) for value in found["strength_errors"][:, 0]),
        other_shape=bool(found["other_shape"][0]),
        kept=bool(_enough(jump, jump if median_step is None else median_step, leave_out)),
    )


# ----------------------------------------------------------------- records
def maps_record(maps: FittedMaps, sources: dict) -> dict:
    """How the maps were made, for their metadata, with all that
    :func:`fit_pixel` needs to fit one of their pixels again."""
    reference = maps.reference
    return {
        **mm.maps_record(maps, reference.settings, sources),
        "each_pixel": "fitted with the spectra of the reference",
        "light_of_w2": LIGHT_TEXT[maps.light],
        "median_edge_step": float(maps.median_step),
        "empty_layers": [list(layers) for layers in maps.empty_layers],
        "reference": {
            "energies": [float(value) for value in reference.x],
            "w1": [float(value) for value in reference.w1],
            "w2": [float(value) for value in reference.w2],
            "noise_growth": float(reference.growth),
            "moments": dict(maps.reference_moments),
            "moments_error": dict(maps.reference_error),
        },
        **({"pixels_of_another_shape": maps.others} if maps.others else {}),
        **({"remarks": maps.remarks()} if maps.remarks() else {}),
    }


def from_record(record) -> dict | None:
    """The arguments of :func:`fit_pixel` that the record of a fitted map
    holds; None when it is no such map."""
    if not isinstance(record, dict) or not isinstance(record.get("reference"), dict):
        return None
    settings = sr.settings_from_record(record.get("settings"))
    if settings is None:
        return None
    try:
        kept = record["reference"]
        x, w1, w2 = (np.array(kept[name], dtype=np.float64) for name in ("energies", "w1", "w2"))
        if not x.size == w1.size == w2.size >= 8:
            return None
        return {
            "reference": Reference(x, w1, w2, settings, float(record["split"]), float(kept["noise_growth"])),
            "binning": int(record["binning"]),
            "empty_layers": tuple(tuple(int(layer) for layer in layers) for layers in record["empty_layers"]),
            "leave_out": float(record["leave_out"]),
            "median_step": float(record["median_edge_step"]),
        }
    except (KeyError, TypeError, ValueError):
        return None
