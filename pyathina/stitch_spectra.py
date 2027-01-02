"""Stitching spectra whose energy ranges overlap into one wide spectrum: the
calculation of the window Stitch Spectra (:mod:`pyathina.stitch_window`).

A dispersive image shows only some eV at a time; the next one, at another start
voltage, shows the next part. Every window *i* has measured the same spectrum S:

    y_i(E) = g_i · S(E + s_i) + b_i + noise,

with a brightness g_i, a level b_i and, if asked for, a small energy shift s_i of
its own. **S is an unknown of the fit too** (a cubic spline in the overlaps), and
each window is compared with it in its own counts, divided by its own noise. So
no window is taken for the true one (a fit of one window against another gives
factors that are too small, by the noise of the other), and factors that shrink
to zero gain nothing. All windows and overlaps are fitted together. One window is
fixed: factor 1, offset 0, shift 0. The matched window is
f_i · y_i + o_i with f = 1/g and o = −b/g.

The noise is that of the data: the scatter from point to point (third
differences, in which lines cancel), as a level that may grow with the signal, as
that of counts does. The errors are those of the fit, made larger where the
differences left in the overlaps are more than that noise: also where they are
smooth, as those of neighbouring pixels that are not independent, or of an uneven
detector.

The detector's sensitivity along the line, R(position), is the same in every
window of a stack. Where asked for, it is an unknown of the same fit: the
logarithm of R as a smooth curve (Legendre polynomials 2 to 4). **Its slope
cannot be found**: a detector that is brighter at one end, and a spectrum and
factors that grow by as much from window to window, give the same data. It is
taken as 0. (Nor could a ripple as long as the step between the windows be, in
even steps; no such curve is tried.)

Energies are in eV here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import chdtri

MATCHES = {
    "factor": "Factor", "both": "Factor and offset", "offset": "Offset", "nothing": "Nothing",
}
JOINS = {
    "soft": "Soft crossover", "middle": "At the middle of the overlap", "mean": "Mean",
}
MOST_WINDOWS = 40
# The result has the finest step measured, but not for more points than this: then
# some were measured again and again at one energy, which is no fine step.
MOST_POINTS = 20000
# The noise is that of points up to this many, and this many eV, apart: further
# as long as the variance grows by so much from one distance to the next.
MOST_APART, WIDEST_APART, STILL_GROWS = 8, 0.1, 1.15
# Energies are known to their rounding, in single precision or with few digits: a
# limit that a point lies on counts it up to this share of a step beyond it. (Which
# of two peaks at the limit was left out depended on where the energies began.)
ROUNDING = 0.01
# An overlap needs this many points of each window to be matched.
FEWEST_POINTS = 8
# Where fewer, or less than this part of them, have direct neighbours in both,
# those beside a gap of up to this many steps of its window count too (many
# points missing here and there, or measured in turn).
MOST = 2.0 / 3.0
SMALL_GAP = 3.5
# A window whose step is less than this share of another's is the finer one.
FINER = 0.7
# A factor less certain than this, with an offset beside it: the overlap is flat.
UNCERTAIN_FACTOR = 0.1
# No detector, corrected or not, and no energy scale is better than this. Beside an
# offset that is much: where the signal varies by 10 % in an overlap, it is a tenth
# of the factor.
UNEVEN = 0.01
# Where the layers of a stack show that it is more uneven than this, that is said.
UNEVEN_SAID = 0.025
# χ² of the sensitivity's three numbers by their errors: with less it may be noise.
# (An even detector gave up to 24 in 1300 trials, one uneven by 5 % mostly more.)
CLEAR_SENSITIVITY = 25.0
LARGEST_SHIFT = 0.5  # eV
CLEAR_CHI = 40.0  # by which χ² must be less for one of two ways to be the clear one
CLEAR_SHIFT = 4.0  # standard errors: from here on a window is moved
NO_SHIFT = 2.0  # standard errors: up to here it needs no shift, between the two nobody knows
# When a factor alone, or an offset alone, is all that a flat overlap needs.
RIGHT_ALONE = {
    "factor": "right if the windows have no offset of their own, as after a dark image was subtracted. If so, "
    "match by Factor.",
    "offset": "right if all windows are equally bright. If so, match by Offset.",
}
# Differences in an overlap above this many times the noise: they do not agree.
# More for a few points, of which noise alone gives as much (Stitched.limit): this
# often among all overlaps, of a noise that can be so many times what the scatter
# from point to point tells (pixels of a camera that share it).
DISAGREE, BY_CHANCE, NOISE_TOLD = 2.0, 0.001, 1.5
# The detector's sensitivity needs this many windows, that overlap this much.
SENSITIVITY_WINDOWS = 3
SENSITIVITY_OVERLAP = 0.38
# And this much of what is used, without the ends left out: with less, the factors
# were uncertain by 20 % and more in trials, with 25 % by a few.
SENSITIVITY_OVERLAP_USED = 0.2
_BENDS = (2, 3, 4)  # the Legendre polynomials of its logarithm
# Slow differences of more than this many times their noise are told; of more than
# this share of the signal, the windows do not agree.
SLOW, SLOW_SHARE = 2.0, 0.02
# A layer that is so many times weaker than the others, or a spectrum so many
# times noisier (and by this share of the signal), may have been without light.
WEAKER, NOISIER, NOISY = 3.0, 5.0, 0.03


@dataclass
class Window:
    """One spectrum: its energies (any order) and values, sorted and without
    the points that are no numbers."""

    energy: np.ndarray
    values: np.ndarray
    name: str = ""
    # Where on the line each point was measured, from −1 to 1: where all windows
    # were measured by the same pixels.
    position: np.ndarray | None = None
    # Whether points that are no numbers lie between a point and the next one.
    broken: np.ndarray = field(init=False)
    variance: np.ndarray = field(init=False)  # the noise at each point, squared
    together: float = field(init=False)  # how many neighbouring points share their noise

    def __post_init__(self) -> None:
        energy = np.asarray(self.energy, dtype=np.float64).ravel()
        values = np.asarray(self.values, dtype=np.float64).ravel()
        if energy.shape != values.shape:
            raise ValueError(f"{self.name or 'A spectrum'}: energies and values differ in number.")
        known = np.isfinite(energy)
        order = np.argsort(energy[known], kind="stable")
        energy, values = energy[known][order], values[known][order]
        finite = np.isfinite(values)
        # Points at the same energy: the mean of those that are numbers.
        at, back = np.unique(energy, return_inverse=True)
        back = back.ravel()
        count = np.bincount(back[finite], minlength=at.size)
        measured = count > 0
        if np.count_nonzero(measured) < 4:
            raise ValueError(f"{self.name or 'A spectrum'} has fewer than four points.")
        sums = np.bincount(back[finite], values[finite], minlength=at.size)
        self.energy, self.values = at[measured], sums[measured] / count[measured]
        if self.position is not None:
            _energies, first = np.unique(back[finite], return_index=True)
            self.position = np.asarray(self.position, dtype=np.float64)[known][order][finite][first]
        self.broken = np.diff(np.cumsum(~measured)[measured]) > 0
        self.variance, self.together = noise_variance(self.energy, self.values)

    @property
    def low(self) -> float:
        return float(self.energy[0])

    @property
    def high(self) -> float:
        return float(self.energy[-1])

    @property
    def step(self) -> float:
        """The spacing of its closest points (a tenth of them may be closer)."""
        return float(np.percentile(np.diff(self.energy), 10))

    @property
    def finest(self) -> float:
        """The step of its finest part, however short that is: the smallest that
        three steps in a row keep to. (Two points nearly at one energy are none.)"""
        steps = np.diff(self.energy)
        return float(np.min(np.maximum(np.maximum(steps[:-2], steps[1:-1]), steps[2:])))

    def without_ends(self, share: float) -> Window:
        """Without the points in ``share`` of its range at each end."""
        margin = float(share) * (self.high - self.low) - ROUNDING * self.step
        keep = (self.energy >= self.low + margin) & (self.energy <= self.high - margin)
        keep |= share <= 0.0
        first, last = np.flatnonzero(keep)[[0, -1]] if keep.any() else (0, -1)
        if last - first < 3:
            raise ValueError(f"{self.name or 'A spectrum'}: too few points are left without its ends.")
        kept = slice(first, last + 1)
        position = None if self.position is None else self.position[kept]
        cut = Window(self.energy[kept], self.values[kept], self.name, position)
        cut.broken, cut.variance, cut.together = self.broken[first:last], self.variance[kept], self.together
        return cut

    def divided(self, bends: np.ndarray) -> Window:
        """Its values divided by the detector's sensitivity."""
        by = sensitivity(self.position, bends)
        divided = replace(self, values=self.values / by)
        divided.broken, divided.variance, divided.together = self.broken, self.variance / by**2, self.together
        return divided


def _bends_at(position: np.ndarray) -> np.ndarray:
    return np.polynomial.legendre.legvander(position, _BENDS[-1])[:, _BENDS[0]:]


def sensitivity(position: np.ndarray, bends: np.ndarray) -> np.ndarray:
    """R at places of the line (−1 to 1), 1 on average over the line."""
    whole = np.exp(_bends_at(np.linspace(-1.0, 1.0, 201)) @ bends)
    return np.exp(_bends_at(position) @ bends) / float(np.mean(whole))


def noise_variance(energy: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
    """The noise of a spectrum at each of its points, squared, by the scatter of
    the points: a level, and a part that grows with the signal; and how many
    neighbouring points share it (1: none). By the third
    differences, in which lines cancel, of points so far apart that their noise is
    independent. The pixels of a camera are not, as an electron lights several,
    nor are the points of a line that runs between pixels: neighbours scatter by
    less than the noise, and by more and more until they are far enough apart. (A
    noise too small made of every scatter in a flat overlap a line to match by.)"""
    step = float(np.median(np.diff(energy)))
    span = float(np.ptp(values)) or abs(float(values[0])) or 1.0
    least = (1e-5 * span) ** 2
    (found, levels), independent = _scatter(values, 1), 1
    for apart in range(2, MOST_APART + 1):
        if apart * step > WIDEST_APART + ROUNDING * step or values.size < 12 * apart:
            break
        wider, levels_there = _scatter(values, apart)
        # In most of the groups: those of a sharp line grow for another reason.
        if wider.size != found.size or np.median(wider / np.maximum(found, least)) < STILL_GROWS:
            break
        found, levels, independent = wider, levels_there, apart
    constant, slope = float(np.mean(found)), 0.0
    if found.size > 2 and np.ptp(levels) > 0.0:
        # In proportion: each group knows its variance to the same percentage.
        weights = 1.0 / np.maximum(found, 0.05 * found.max() + least)
        slope, constant = np.polyfit(levels, found, 1, w=weights)
        if slope <= 0.0:
            slope, constant = 0.0, float(np.average(found, weights=weights))
    width = max(3, 2 * (values.size // 50) + 1)
    smooth = np.convolve(np.pad(values, width // 2, mode="edge"), np.ones(width) / width, mode="valid")
    variance = np.maximum(constant + slope * smooth, max(0.5 * float(found.min()), least))
    # Spread by a Gaussian, they are independent 3 σ apart, and 3.5 σ of them share.
    return variance, 1.2 * independent if independent > 1 else 1.0


def _scatter(values: np.ndarray, apart: int) -> tuple[np.ndarray, np.ndarray]:
    """The variance by the third differences of points ``apart`` from each other,
    in groups by the size of the signal, and this size."""
    parts = [values[i * apart : values.size - (3 - i) * apart] for i in range(4)]
    third = (parts[0] - 3.0 * parts[1] + 3.0 * parts[2] - parts[3]) / math.sqrt(20.0)
    level = sum(parts) / 4.0
    groups = np.array_split(np.argsort(level, kind="stable"), int(np.clip(third.size // 25, 1, 8)))
    return (
        np.array([_robust_variance(third[group]) for group in groups]),
        np.array([level[group].mean() for group in groups]),
    )


def _robust_variance(differences: np.ndarray) -> float:
    """The variance without the few points on a sharp line, or a spike."""
    spread = 1.4826 * float(np.median(np.abs(differences)))
    if spread == 0.0:
        return float(np.mean(differences**2))
    for _round in range(4):
        kept = differences[np.abs(differences) <= 3.5 * spread]
        spread = math.sqrt(float(np.mean(kept**2)) / 0.9943)
    return spread**2


@dataclass
class Overlap:
    """Two windows where both measured, after the matching."""

    first: int
    second: int
    low: float
    high: float
    matched: bool  # long enough to match by
    energy: np.ndarray
    difference: np.ndarray  # the second minus the first, both matched
    noise: np.ndarray  # expected of the difference
    apart: float  # the rms of the difference, in units of the noise
    slow: float  # that of its means over a tenth of the overlap or so, in units of theirs
    together: float  # how many neighbouring points share their noise
    slow_share: float  # how large these means are, of the signal


@dataclass
class Stitched:
    windows: list[Window]  # those used, without their ends
    used: list[int]  # which ones of all
    match: str
    join: str
    fixed: int  # as the others: a number among those used
    factors: np.ndarray
    offsets: np.ndarray
    shifts: np.ndarray
    factor_errors: np.ndarray  # 0 where it is fixed
    offset_errors: np.ndarray
    shift_errors: np.ndarray
    flat: dict[int, str]  # windows with a flat overlap: "factor" or "offset", what was matched alone
    shift_states: list[str]  # "" (not asked for) | "found" | "none" | "not found"
    unanchored: list[int]  # their shift is only against a window whose own was not found
    parts: list[list[int]]  # windows matched to each other
    kept: list[int]  # the window of each part that keeps its values
    gaps: list[tuple[float, float]]  # nothing was measured here
    overlaps: list[Overlap]
    energy: np.ndarray
    values: np.ndarray
    interpolated: float  # the scatter of the points, as a share of that without interpolation
    bends: np.ndarray | None = None  # of the detector's sensitivity, which the windows are divided by
    uneven: tuple[float, float] | None = None  # its lowest and highest, where it is not corrected and should be
    unsure: float | None = None  # the error of the corrected one, where it may be noise
    lost: tuple[float, float, float] | None = None  # from, to and step of a part too fine for the result's step

    def matched(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        window = self.windows[index]
        return (
            window.energy + self.shifts[index], self.factors[index] * window.values + self.offsets[index]
        )

    def moved_unanchored(self) -> list[int]:
        """The windows moved to agree with one that may be shifted itself."""
        return [k for k in self.unanchored if self.shift_states[k] == "found"]

    def told(self) -> list[Overlap]:
        """The overlaps whose differences tell whether the windows agree: also those
        too short to match by, but for windows that are not matched to each other."""
        part = {index: number for number, some in enumerate(self.parts) for index in some}
        return [
            one for one in self.overlaps
            if one.difference.size and (self.match == "nothing" or part[one.first] == part[one.second])
        ]

    def worst(self) -> Overlap | None:
        """The overlap that is the nearest to its limit, or the furthest above it."""
        return max(self.told(), key=lambda one: one.apart / self.limit(one), default=None)

    def limit(self, one: Overlap) -> float:
        """Up to this many times the noise, the windows agree. The mean square of
        a few differences is often far above 1 (χ²), one of many overlaps more
        so, and neighbouring points that share their noise count as one."""
        points = max(one.difference.size / one.together, 1.0)
        return max(DISAGREE, NOISE_TOLD * math.sqrt(chdtri(points, BY_CHANCE / len(self.told())) / points))


# ---------------------------------------------------------------- the matching
def _pairs(windows: list[Window], shifts) -> list[tuple[int, int, float, float, bool]]:
    """Which windows overlap: (first, second, from, to, long enough)."""
    found = []
    for i, first in enumerate(windows):
        for j in range(i + 1, len(windows)):
            second = windows[j]
            low = max(first.low + shifts[i], second.low + shifts[j])
            high = min(first.high + shifts[i], second.high + shifts[j])
            if high <= low:
                continue
            points = [np.count_nonzero(one) for one in _shared(windows, shifts, i, j, low, high)]
            found.append((i, j, low, high, min(points) >= FEWEST_POINTS))
    return found


def _shared(
    windows: list[Window], shifts, i: int, j: int, low: float, high: float, moves: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The points of two windows from ``low`` to ``high`` where the other one has
    a value too: only these compare the two. (A line that only one of them had
    measured went into the factor, with one point missing on it already.)
    ``moves``: while a shift is tried, its points come to lie at other ones."""
    inside = [_inside(windows[k], shifts[k], low, high) for k in (i, j)]
    if not (windows[i].broken.any() or windows[j].broken.any()):
        return inside[0], inside[1]
    direct, near = (
        [
            some & np.isfinite(
                _at(windows[b], windows[b].values, windows[a].energy + shifts[a] - shifts[b], steps)[0]
            )
            for some, a, b in zip(inside, (i, j), (j, i))
        ]
        for steps in (0.0, SMALL_GAP)
    )
    first, second = direct if not moves and all(map(_most, direct, near)) else near
    return first, second


def _most(direct: np.ndarray, near: np.ndarray) -> bool:
    return np.count_nonzero(direct) >= max(FEWEST_POINTS, MOST * np.count_nonzero(near))


def _compared(window: Window, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The values and the noise of a window at the points of another one: between
    neighbouring points, or, if these are too few (measured in turn, say), also
    where some are missing between."""
    direct, near = (_at(window, window.values, energy, steps) for steps in (0.0, SMALL_GAP))
    return (direct if _most(np.isfinite(direct[0]), np.isfinite(near[0])) else near)[:2]


def _parts(count: int, pairs) -> list[list[int]]:
    part = list(range(count))
    for i, j, _low, _high, enough in pairs:
        if enough and part[i] != part[j]:
            old = part[j]
            part = [part[i] if one == old else one for one in part]
    return [[i for i in range(count) if part[i] == one] for one in dict.fromkeys(part)]


@dataclass
class _Free:
    """Which of its numbers each window has free."""

    factor: np.ndarray
    offset: np.ndarray
    bends: bool = False  # and the sensitivity, which all share

    def columns(self) -> list[tuple[str, int]]:
        own = [(name, int(i)) for name in ("factor", "offset") for i in np.flatnonzero(getattr(self, name))]
        return own + [("bend", k) for k in range(len(_BENDS) * self.bends)]


def _basis(at: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The four cubic B-splines on knots at whole numbers that are not 0 at each
    of ``at``: the number of the first one, and their values."""
    first = np.clip(np.floor(at).astype(int), 0, count - 4)
    t = at - first
    return first, np.column_stack(
        ((1 - t) ** 3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6)
    )


def _knot_step(steps: list[tuple[float, float, float]], low: float, high: float) -> float:
    """The step that the knots of the spectrum go by between ``low`` and ``high``,
    from (step, start, end) of the windows there: that of the coarsest. But where
    finer windows lie over all of it, they show the spectrum between the points
    of the others: knots by the coarsest step cannot follow a line with only a few
    of its points, and what the curve misses makes the factor wrong."""
    coarsest = max(step for step, _start, _end in steps)
    ends = sorted(end for _step, start, stop in steps for end in (start, stop))
    first, last = max(low, ends[0]), min(high, ends[-1])
    ends = [first, *(end for end in ends if first < end < last), last]
    over = [
        [step for step, start, stop in steps if start <= middle <= stop]
        for middle in ((one + other) / 2.0 for one, other in zip(ends, ends[1:]))
    ]
    finer = max(min(there, default=coarsest) for there in over)
    return finer if finer < FINER * coarsest else coarsest


class _Fit:
    """The windows of one part, and the spectrum in their overlaps. It is fitted
    to the points that lie in the overlaps at the start: the same ones wherever
    the ``room`` (eV) lets the windows move (a fit that loses points while it
    moves a window takes that for a better one)."""

    def __init__(self, windows: list[Window], pairs, shifts, room: float = 0.0) -> None:
        self.windows = windows
        # For each window and each place (overlaps run together): its points,
        # the lower end, the knot spacing, the first spline and how many.
        self.places: list[list[tuple]] = [[] for _ in windows]
        ranges = sorted((low, high) for _i, _j, low, high, enough in pairs if enough)
        joined: list[list[float]] = []
        for low, high in ranges:
            if joined and low <= joined[-1][1]:
                joined[-1][1] = max(joined[-1][1], high)
            else:
                joined.append([low, high])
        self.count = 0
        shared = [np.zeros(window.energy.size, dtype=bool) for window in windows]
        for i, j, low, high, _enough in pairs:
            for k, some in zip((i, j), _shared(windows, shifts, i, j, low, high, moves=room > 0.0)):
                shared[k] |= some
        for low, high in joined:
            steps = []
            compared = [
                some & _inside(window, shift, low, high) for some, window, shift in zip(shared, windows, shifts)
            ]
            for window, shift, chosen in zip(windows, shifts, compared):
                inside = window.energy[chosen]
                if inside.size >= FEWEST_POINTS:
                    # Up to the next point it still counts as there. (Of all its points:
                    # with many not shared, the curve was too stiff for the lines.)
                    own = float(np.median(np.diff(window.energy[_inside(window, shift, low, high)])))
                    steps.append((own, inside[0] + shift - own, inside[-1] + shift + own))
            step = _knot_step(steps, low, high)
            spacing = max(2.5 * step, min(8.0 * step, 0.08))
            knots = max(1, int((high - low) / spacing))
            spacing, more = (high - low) / knots, 0
            if room:
                more = math.ceil(room / spacing)
            for places, chosen in zip(self.places, compared):
                places.append((np.flatnonzero(chosen), low - more * spacing, spacing, self.count, knots + 2 * more + 3))
            self.count += knots + 2 * more + 3

    def points(self, index: int, shift: float):
        """The points of a window that lie in the overlaps: which ones, their
        first spline and the values of four there."""
        chosen, firsts, splines = [], [], []
        for inside, low, spacing, start, count in self.places[index]:
            energy = self.windows[index].energy[inside] + shift
            first, values = _basis((energy - low) / spacing, count)
            chosen.append(inside)
            firsts.append(first + start)
            splines.append(values)
        return np.concatenate(chosen), np.concatenate(firsts), np.concatenate(splines)

    def solve(self, g, b, s, free: _Free, rounds: int = 60):
        """Fit from these numbers on, at the shifts ``s``. Returns g, b, the
        bends of the sensitivity, the covariance of all in the order of
        ``free.columns()``, and χ². The bends are small: what the windows, already
        divided by a sensitivity, are still off by (:func:`_match_part`)."""
        from scipy.linalg import solveh_banded  # here: loading scipy takes ~0.5 s
        g, b = (np.array(one, dtype=np.float64) for one in (g, b))
        at = [self.points(i, shift) for i, shift in enumerate(s)]
        columns = free.columns()
        c = np.zeros(len(_BENDS))
        turns = [
            _bends_at(window.position[places[0]]) if free.bends else np.zeros((places[0].size, len(_BENDS)))
            for window, places in zip(self.windows, at)
        ]
        spectrum, chi, damping = None, math.inf, 0.0
        covariance = np.zeros((len(columns), len(columns)))

        def normal(g, b, c, spectrum):
            """The normal equations: bands of the splines, the mixed part, that
            of the windows' numbers, and the right-hand sides."""
            bands = np.zeros((4, self.count))
            mixed = np.zeros((self.count, len(columns)))
            own = np.zeros((len(columns), len(columns)))
            right, own_right, total = np.zeros(self.count), np.zeros(len(columns)), 0.0
            for i in range(len(self.windows)):
                chosen, first, splines = at[i]
                if not chosen.size:
                    continue
                weight = 1.0 / self.windows[i].variance[chosen]
                shown = np.zeros(chosen.size)
                if spectrum is not None:
                    shown = np.einsum("ij,ij->i", splines, spectrum[first[:, None] + np.arange(4)])
                bent = 1.0 + turns[i] @ c
                level, gain = g[i] * shown + b[i], g[i] * bent
                left = self.windows[i].values[chosen] - level * bent
                total += float(np.sum(weight * left**2))
                for k in range(4):
                    np.add.at(right, first + k, weight * gain * splines[:, k] * left)
                    for m in range(k, 4):
                        np.add.at(bands[m - k], first + k, weight * gain**2 * splines[:, k] * splines[:, m])
                slopes = {}
                for column, (name, index) in enumerate(columns):
                    if spectrum is None or (name != "bend" and index != i):
                        continue
                    if name == "bend":
                        slopes[column] = level * turns[i][:, index]
                    elif name == "factor":
                        slopes[column] = shown * bent
                    else:
                        slopes[column] = bent
                for column, slope in slopes.items():
                    own_right[column] += float(np.sum(weight * slope * left))
                    for k in range(4):
                        np.add.at(mixed[:, column], first + k, weight * gain * splines[:, k] * slope)
                    for other, second in slopes.items():
                        own[column, other] += float(np.sum(weight * slope * second))
            # Splines that no point tells anything of stay at 0.
            bands[0] += 1e-9 * (bands[0].max() or 1.0)
            return bands, mixed, own, right, own_right, total

        for _round in range(rounds):
            # The spectrum for these numbers, then a step of both together.
            bands, _mixed, _own, right, _own_right, _total = normal(g, b, c, None)
            spectrum = solveh_banded(bands, right, lower=True)
            bands, mixed, own, right, own_right, now = normal(g, b, c, spectrum)
            if not columns:
                return g, b, c, covariance, now
            if now > chi * (1.0 + 1e-12):  # too far: from the last place, a smaller step
                damping = max(4.0 * damping, 1e-3)
                if damping > 1e6:
                    break
            else:
                finished = chi - now < 1e-6 * max(now, 1.0)
                last, chi, damping = (g, b, c), now, 0.25 * damping if damping > 1e-6 else 0.0
                known = solveh_banded(bands, np.column_stack([mixed, right]), lower=True)
                inner = own - mixed.T @ known[:, :-1]
                force = own_right - mixed.T @ known[:, -1]
                scale = np.sqrt(np.maximum(np.diag(own), 1e-300))
                shape = inner / np.outer(scale, scale)
                covariance = np.linalg.pinv(shape, rcond=1e-13, hermitian=True) / np.outer(scale, scale)
                if finished:
                    break
            step = np.linalg.lstsq(
                shape + damping * np.eye(len(columns)), force / scale, rcond=1e-13
            )[0] / scale
            g, b, c = (np.array(one) for one in last)
            for value, (name, index) in zip(step, columns):
                {"factor": g, "offset": b, "bend": c}[name][index] += value
        return *last, covariance, chi


def _ratio_errors(windows, pair, shifts) -> tuple[float, float]:
    """How well the overlap of two windows tells a factor from an offset: the
    relative error of their factor by the noise, and by the detector (``UNEVEN``),
    for the signal that varies there in both alike. (What only one of them shows,
    its noise or the edge of the detector, is no line. And not the error of the
    fit, which in a flat overlap can take the noise of one window for lines.)"""
    i, j, low, high, _enough = pair
    if windows[i].step < windows[j].step:
        i, j = j, i
    inside = _inside(windows[i], shifts[i], low, high)
    theirs, their_noise = _compared(windows[j], windows[i].energy[inside] + shifts[i] - shifts[j])
    known = np.isfinite(theirs)
    if np.count_nonzero(known) < FEWEST_POINTS:
        return math.inf, math.inf
    ours, theirs = windows[i].values[inside][known], theirs[known]
    a, b = ours - ours.mean(), theirs - theirs.mean()
    noise = math.sqrt(float(np.mean(windows[i].variance[inside][known])) * float(np.mean(their_noise[known])))
    common = float(np.sum(a * b)) / noise
    if common <= 4.0 * math.sqrt(ours.size):
        return math.inf, math.inf
    ratio = float(np.std(ours) / np.std(theirs)) * math.sqrt(
        float(np.mean(their_noise[known])) / float(np.mean(windows[i].variance[inside][known]))
    )
    varies = math.sqrt(float(np.mean(a * b)) / max(abs(ours.mean() * theirs.mean()), 1e-300))
    return math.sqrt((ratio + 1.0 / ratio) / common), UNEVEN / varies


def _inside(window: Window, shift: float, low: float, high: float) -> np.ndarray:
    return (window.energy + shift >= low) & (window.energy + shift <= high)


def _outwards(windows, pairs, shifts, fixed: int) -> list[tuple[int, int, float, float]]:
    """Every window of a part but the fixed one after a neighbour nearer to it,
    that whose overlap tells the most: (window, neighbour, the relative error of
    their factor, what of it is the detector's)."""
    enough = []
    for pair in pairs:
        if pair[4]:
            errors = _ratio_errors(windows, pair, shifts)
            enough.append((math.hypot(*errors), pair[2] - pair[3], *pair[:2], errors[1]))
    reached, order = [fixed], []
    while len(reached) < len(windows):
        error, _length, i, j, detector = min(one for one in enough if (one[2] in reached) != (one[3] in reached))
        window, neighbour = (i, j) if j in reached else (j, i)
        reached.append(window)
        order.append((window, neighbour, error, detector))
    return order


def _by_the_detector(windows, pairs, shifts, order, factors, offsets, flat) -> np.ndarray:
    """What an uneven detector adds to the errors of factors and of offsets that
    are matched together (two rows): each overlap on the way from the fixed window
    adds a part of its own, and stretches all windows beyond it about the level
    that is there."""
    limits = {frozenset((i, j)): (low, high) for i, j, low, high, enough in pairs if enough}
    parts = np.zeros((2, len(windows), len(windows)))
    for window, neighbour, _error, detector in order:
        shared = _shared(windows, shifts, window, neighbour, *limits[frozenset((window, neighbour))])
        ours, theirs = (float(np.mean(windows[k].values[some])) for k, some in zip((window, neighbour), shared))
        level = parts[0, neighbour] * theirs + parts[1, neighbour]
        if flat.get(window) == "factor":
            parts[0, window] = level / ours if ours else 0.0
        elif flat.get(window) == "offset":
            parts[1, window] = level
        else:
            parts[0, window] = factors[window] / factors[neighbour] * parts[0, neighbour]
            parts[0, window, window] = factors[window] * detector
            parts[1, window] = level - ours * parts[0, window]
    return np.sqrt(np.sum(parts**2, axis=2))


def _first_numbers(windows, pairs, fixed, free: _Free, shifts):
    """Numbers to begin with: each window by the means and the scatter of its
    values in the overlap with the neighbour matched before."""
    count = len(windows)
    g, b = np.ones(count), np.zeros(count)
    limits = {frozenset((i, j)): (low, high) for i, j, low, high, enough in pairs if enough}
    for window, neighbour, _error, _detector in _outwards(windows, pairs, shifts, fixed):
        low, high = limits[frozenset((window, neighbour))]
        shared = _shared(windows, shifts, window, neighbour, low, high)
        ours, theirs = (windows[k].values[some] for k, some in zip((window, neighbour), shared))
        theirs = (theirs - b[neighbour]) / g[neighbour]
        if free.factor[window]:
            if free.offset[window]:
                spread = float(np.std(theirs))
                ratio = float(np.std(ours)) / spread if spread > 0.0 else 1.0
            else:
                mean = float(np.mean(theirs))
                ratio = float(np.mean(ours)) / mean if mean else 1.0
            g[window] = ratio if ratio > 0.0 and math.isfinite(ratio) else 1.0
        if free.offset[window]:
            b[window] = float(np.mean(ours)) - g[window] * float(np.mean(theirs))
    return g, b


def _shifts(windows: list[Window], match: str, fixed: int, correct: bool):
    """The shifts of windows that all overlap, their errors, what was found of
    them, and the windows whose shift is only against one that has none."""
    count = len(windows)
    shifts, errors, states = np.zeros(count), np.zeros(count), [""] * count
    unanchored: list[int] = []
    if correct:
        for window, neighbour, *_errors in _outwards(windows, _pairs(windows, shifts), shifts, fixed):
            found = _shift(windows, window, neighbour, shifts, match)
            states[window] = "not found"
            if found is not None:
                if states[neighbour] == "not found" or neighbour in unanchored:
                    unanchored.append(window)
                shift, error = found[0], math.hypot(found[1], errors[neighbour])
                beside = _pairs([windows[neighbour], windows[window]], (shifts[neighbour], shift))
                if CLEAR_SHIFT * error < abs(shift) <= LARGEST_SHIFT and beside and beside[0][4]:
                    shifts[window], errors[window], states[window] = shift, error, "found"
                elif abs(shift) <= NO_SHIFT * error:
                    # (Its error does not go on to the next window: a clear shift
                    # against a window that stays where it is would be left there.)
                    states[window] = "none"
    return shifts, errors, states, unanchored


def _match_part(windows: list[Window], match: str, fixed: int, shifts: np.ndarray, bends: bool = False):
    """The numbers of windows that all overlap, moved by their shifts: g, b, what
    is left of the ``bends`` of the detector's sensitivity, the covariance, the
    columns of that, what was matched alone where an overlap is flat, and what
    the detector adds to the errors."""
    count = len(windows)
    others = np.arange(count) != fixed
    free = _Free(others & (match in ("both", "factor")), others & (match in ("both", "offset")), bends)
    pairs = _pairs(windows, shifts)

    def solved(free: _Free):
        g, b = _first_numbers(windows, pairs, fixed, free, shifts)
        return _Fit(windows, pairs, shifts).solve(g, b, shifts, free)

    order = _outwards(windows, pairs, shifts, fixed)
    # Where factor and offset cannot be told apart: one of them alone. The same
    # exposure differs by a factor: that one, unless the data say otherwise or there
    # is no signal to multiply.
    alone = [window for window, _neighbour, error, _detector in order if match == "both" and error > UNCERTAIN_FACTOR]
    free.offset[alone] = False
    result = solved(free)
    turned = [k for k in range(count) if match == "both" and k not in alone and result[0][k] <= 0.0]
    if turned:
        alone += turned
        free.offset[turned] = False
        result = solved(free)
    flat = dict.fromkeys(alone, "factor")
    for window in alone:
        by_offset = _Free(free.factor.copy(), free.offset.copy(), bends)
        by_offset.factor[window], by_offset.offset[window] = False, True
        second = solved(by_offset)
        clear = CLEAR_CHI * _grown(windows, (*second[:2], shifts, second[3]))
        if result[-1] >= second[-1] + clear or result[0][window] <= 0.0:
            free, result, flat[window] = by_offset, second, "offset"
    more = np.zeros((2, count))
    if match == "both" and np.all(result[0] > 0.0):
        more = _by_the_detector(windows, pairs, shifts, order, 1.0 / result[0], -result[1] / result[0], flat)
    return *result[:-1], free.columns(), flat, more


def _shift(windows, window: int, neighbour: int, shifts, match: str) -> tuple[float, float] | None:
    """The shift of a window by its overlap with its neighbour, and its error:
    where χ² is least for the numbers it is matched by. None where others, more
    than a little away, do nearly as well: only a line tells a shift, a slope can
    also be a factor or an offset."""
    pair = [windows[neighbour], windows[window]]
    at = np.array([shifts[neighbour], 0.0])
    pairs = _pairs(pair, at)
    if not pairs or not pairs[0][4]:
        return None
    fit = _Fit(pair, pairs, at, 2.0 * LARGEST_SHIFT)
    free = _Free(*(np.array([False, on]) for on in (match in ("both", "factor"), match in ("both", "offset"))))
    g, b = _first_numbers(pair, pairs, 0, free, at)

    def chi_at(tried):
        return np.array([fit.solve(g, b, (shifts[neighbour], shift), free, rounds=6)[-1] for shift in tried])

    spacing = max(0.03, max(one.step for one in pair))
    count = int(LARGEST_SHIFT / spacing)
    tried = spacing * np.arange(-count, count + 1)
    chi = chi_at(tried)
    best = int(np.argmin(chi))
    away = np.abs(tried - tried[best]) > max(0.1, 1.5 * spacing)
    # Fewer points than there are, where neighbours share their noise.
    grown = max(1.0, float(chi[best]) / sum(places[0][0].size for places in fit.places))
    grown *= max(one.together for one in pair)
    if best in (0, chi.size - 1) or not away.any() or np.min(chi[away]) < chi[best] + CLEAR_CHI * grown:
        return None
    # χ² is rough, as the spectrum follows some of the noise: the least of a
    # parabola through many, not the least of them.
    near = tried[best] + np.linspace(-1.0, 1.0, 21) * max(0.08, 1.5 * spacing)
    chi = chi_at(near)
    (curved, slope, _least), covariance = np.polyfit(near - tried[best], chi, 2, cov=True)
    if curved <= 0.0:
        return None
    turned = np.array([slope / (2.0 * curved**2), -1.0 / (2.0 * curved), 0.0])
    error = math.sqrt(grown / curved + float(turned @ covariance @ turned))
    return float(tried[best] - slope / (2.0 * curved)), error


# -------------------------------------------------------- what the overlaps say
def _at(
    window: Window, values: np.ndarray, energy: np.ndarray, steps: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``values`` of a window at other energies, by straight lines between its
    points: NaN outside it and where it has no numbers over more than ``steps``
    of its steps; the noise there, squared; and how much of that of a point
    (½ midway between two)."""
    own = window.energy
    index = np.clip(np.searchsorted(own, energy, side="right") - 1, 0, own.size - 2)
    part = (energy - own[index]) / (own[index + 1] - own[index])
    near = 1e-6
    hole = window.broken[index] & (own[index + 1] - own[index] > steps * np.median(np.diff(own)))
    lost = (part < -near) | (part > 1.0 + near) | (hole & (part > near) & (part < 1.0 - near))
    part = np.clip(part, 0.0, 1.0)
    found = (1.0 - part) * values[index] + part * values[index + 1]
    variance = (1.0 - part) ** 2 * window.variance[index] + part**2 * window.variance[index + 1]
    return np.where(lost, np.nan, found), variance, (1.0 - part) ** 2 + part**2


def _overlap(windows, factors, offsets, shifts, pair) -> Overlap:
    i, j, low, high, enough = pair
    # At the points of the one with fewer: the noise of each counts once.
    a, c = (i, j) if windows[i].step >= windows[j].step else (j, i)
    energy = windows[a].energy + shifts[a]
    inside = (energy >= low) & (energy <= high)
    energy = energy[inside]
    ours = factors[a] * windows[a].values[inside] + offsets[a]
    theirs, variance = _compared(windows[c], energy - shifts[c])
    theirs = factors[c] * theirs + offsets[c]
    difference = (theirs - ours) if c == j else (ours - theirs)
    noise = np.sqrt(factors[a] ** 2 * windows[a].variance[inside] + factors[c] ** 2 * variance)
    known = np.isfinite(difference)
    energy, difference, noise = energy[known], difference[known], noise[known]
    apart = slow = share = 0.0
    together = max(windows[a].together, windows[c].together * windows[c].step / windows[a].step, 1.0)
    if difference.size:
        units = difference / noise
        apart = math.sqrt(float(np.mean(units**2)))
        blocks = _blocks(units)
        if blocks:
            slow = math.sqrt(float(np.mean([one.size * one.mean() ** 2 for one in blocks])) / together)
            means = [one.mean() for one in np.array_split(difference, len(blocks))]
            size = float(np.mean(np.abs(ours)))
            share = math.sqrt(float(np.mean(np.square(means)))) / size if size > 0.0 else 0.0
    return Overlap(i, j, low, high, enough, energy, difference, noise, apart, slow, together, share)


def _blocks(units: np.ndarray) -> list[np.ndarray]:
    """A curve in ten pieces, or fewer of ten points."""
    count = min(10, units.size // 10)
    return np.array_split(units, count) if count >= 3 else []


def _grown(windows, result) -> float:
    """How many times larger the variances are than the noise from point to
    point makes them, by the differences left in the overlaps."""
    g, b, s, covariance = result
    pairs = [pair for pair in _pairs(windows, s) if pair[4]]
    if not pairs or np.any(g <= 0.0):
        return 1.0
    overlaps = [_overlap(windows, 1.0 / g, -b / g, s, pair) for pair in pairs]
    points = sum(one.difference.size for one in overlaps)
    free = covariance.shape[0]
    fast = sum(one.apart**2 * one.difference.size for one in overlaps) / max(points - free, 1)
    pieces = [len(_blocks(one.difference)) for one in overlaps]
    slow = sum(one.slow**2 * one.together * count for one, count in zip(overlaps, pieces)) / max(sum(pieces) - free, 1)
    return max(1.0, fast, slow)


# ------------------------------------------------------------------ the whole
def stitch(
    windows: list[Window],
    *,
    use: list[bool] | None = None,
    match: str = "factor",
    join: str = "soft",
    fixed: int | None = None,
    leave_out: float = 0.0,
    correct_shifts: bool = False,
    correct_sensitivity: bool = False,
) -> Stitched:
    """Match the windows ticked in ``use`` and join them. ``fixed``: the window
    (its number among all) that keeps its values, else the one in the middle.
    ``leave_out``: the share of each window left out at each end."""
    if match not in MATCHES or join not in JOINS:
        raise ValueError(f"Unknown way to match or to join: {match}, {join}.")
    used = [i for i in range(len(windows)) if use is None or use[i]]
    if len(used) < 2:
        raise ValueError("Tick two windows or more.")
    chosen = [windows[i].without_ends(leave_out) for i in used]
    for window in chosen:
        if match != "nothing" and not np.ptp(window.values):
            raise ValueError(f"{window.name or 'A spectrum'} has the same value everywhere: untick it.")
    count = len(chosen)
    by_energy = sorted(range(count), key=lambda i: chosen[i].low + chosen[i].high)
    fixed_one = used.index(fixed) if fixed in used else by_energy[(count - 1) // 2]

    factors, offsets, shifts = np.ones(count), np.zeros(count), np.zeros(count)
    errors = {name: np.zeros(count) for name in ("factor", "offset", "shift")}
    flat: dict[int, str] = {}
    states = [""] * count
    unanchored: list[int] = []
    pairs = _pairs(chosen, shifts)
    bends = None
    enough_left = len(_parts(count, pairs)) == 1 and _least_overlap(chosen) >= SENSITIVITY_OVERLAP_USED
    if correct_sensitivity:
        why_not = no_sensitivity([windows[i] for i in used])
        if why_not or match == "nothing":
            raise ValueError(why_not or "The detector's sensitivity needs windows that are matched.")
        if not enough_left:
            raise ValueError(
                "The windows overlap too little to find the detector's sensitivity"
                + (" when their ends are left out: leave out less, or untick it." if leave_out else ": untick it.")
            )
        chosen, bends = _without_sensitivity(chosen, match, fixed_one, correct_shifts)
    uneven = unsure = None
    parts = _parts(count, pairs) if match != "nothing" else [[i] for i in range(count)]
    middle = chosen[fixed_one].low + chosen[fixed_one].high

    def staying(part: list[int]) -> int:
        # In a part without the fixed window, the one nearest to it stays.
        return min(part, key=lambda i: (i != fixed_one, shifts[i] != 0.0, abs(chosen[i].low + chosen[i].high - middle)))

    if correct_shifts and match != "nothing":
        for part in parts:
            if len(part) < 2:
                continue
            s, shift_errors, found, loose = _shifts(
                [chosen[i] for i in part], match, part.index(staying(part)), True
            )
            unanchored += [part[k] for k in loose]
            for k, i in enumerate(part):
                shifts[i], errors["shift"][i], states[i] = s[k], shift_errors[k], found[k]
        # A window moved away from another one may have lost it. (One moved to a
        # new one does not join it: that one's own shift is not known.)
        parts = [
            [part[k] for k in some]
            for part in parts
            for some in _parts(len(part), _pairs([chosen[i] for i in part], shifts[part]))
        ]
    kept = []
    for part in parts:
        own = staying(part)
        kept.append(own)
        if len(part) < 2:
            continue
        members, s = [chosen[i] for i in part], shifts[part]
        g, b, _bends, covariance, columns, alone, detector = _match_part(
            members, match, part.index(own), s, bends is not None
        )
        if np.any(g <= 0.0) or not np.all(np.isfinite([g, b, s])):
            raise ValueError("These windows cannot be matched by a factor: it would be negative. Match by the offset.")
        grown = _grown(members, (g, b, s, covariance))
        if bends is not None:
            clear, error = _clear(bends, grown * covariance[-len(_BENDS):, -len(_BENDS):])
            unsure = None if clear or error <= UNEVEN_SAID else error
        if bends is None and enough_left and not no_sensitivity([windows[i] for i in used]):
            uneven = _uneven(members, g, b, s, columns)
        for k, i in enumerate(part):
            factors[i], offsets[i] = 1.0 / g[k], 0.0 - b[k] / g[k]
            if k in alone:
                flat[i] = alone[k]
            slopes = {
                "factor": {("factor", k): -1.0 / g[k] ** 2},
                "offset": {("factor", k): b[k] / g[k] ** 2, ("offset", k): -1.0 / g[k]},
            }
            for (name, slope), more in zip(slopes.items(), detector[:, k]):
                vector = np.array([slope.get(column, 0.0) for column in columns])
                errors[name][i] = math.sqrt(max(float(vector @ covariance @ vector), 0.0) * grown + more**2)

    overlaps = [_overlap(chosen, factors, offsets, shifts, pair) for pair in _pairs(chosen, shifts)]
    energy, step, lost = _grid(chosen, shifts)
    values, interpolated = _joined(chosen, factors, offsets, shifts, join, energy, step)
    # (Two windows can end and begin at neighbouring energies: nothing is missing.)
    gaps = [
        (low, high) for low, high in _gaps(chosen, shifts)
        if np.isnan(values[(energy > low) & (energy < high)]).any()
    ]
    return Stitched(
        chosen, used, match, join, fixed_one, factors, offsets, shifts, errors["factor"], errors["offset"],
        errors["shift"], flat, states, sorted(unanchored), parts if match != "nothing" else _parts(count, pairs), kept,
        gaps, overlaps, energy, values, interpolated, bends, uneven, unsure, lost,
    )


def no_sensitivity(windows: list[Window]) -> str:
    """Why the detector's sensitivity cannot be found from these windows; ""
    where it can."""
    if any(window.position is None for window in windows):
        return "Only for the layers of a stack, measured by the same pixels."
    if len(windows) < SENSITIVITY_WINDOWS:
        return "It needs three windows or more."
    if _least_overlap(windows) < SENSITIVITY_OVERLAP:
        return "It needs windows that overlap by about 40 % or more."
    return ""


def _least_overlap(windows: list[Window]) -> float:
    """The smallest overlap of a window with the next one, as a share of the
    shorter one."""
    ordered = sorted(windows, key=lambda one: one.low)
    return min(
        (first.high - second.low) / min(first.high - first.low, second.high - second.low)
        for first, second in zip(ordered, ordered[1:])
    )


def sensitivity_range(windows: list[Window], bends: np.ndarray) -> tuple[float, float]:
    """The lowest and the highest sensitivity in the part of the line that is
    used, 1 on average there: the curve is not known beyond, at ends left out."""
    places = [end for window in windows for end in (window.position.min(), window.position.max())]
    along = sensitivity(np.linspace(min(places), max(places), 201), bends)
    along /= along.mean()
    return float(along.min()), float(along.max())


def _clear(bends: np.ndarray, covariance: np.ndarray) -> tuple[bool, float]:
    """Whether a sensitivity is more than its errors, and the largest error of
    it along the line. (With windows that hardly move, the noise alone made one
    from 0.86 to 1.53, and the windows agreed after it.)"""
    chi = float(bends @ np.linalg.pinv(covariance, hermitian=True) @ bends)
    along = _bends_at(np.linspace(-1.0, 1.0, 201))
    return chi > CLEAR_SENSITIVITY, math.sqrt(float(np.max(np.sum((along @ covariance) * along, axis=1))))


def _uneven(windows, g, b, shifts, columns) -> tuple[float, float] | None:
    """The lowest and the highest sensitivity along the line, if the detector is
    clearly uneven, and with that corrected the windows, matched already, agree. (Else
    something else is wrong with them: a hot pixel, the energy per pixel.)"""
    own = [np.array([(name, k) in columns for k in range(len(windows))]) for name in ("factor", "offset")]
    pairs = _pairs(windows, shifts)
    last: list = [g, b]

    def left(divided) -> np.ndarray:
        last[:] = _Fit(divided, pairs, shifts).solve(*last[:2], shifts, _Free(*own, True))
        return last[2]

    # Found as it is when it is corrected: a first step alone went anywhere,
    # where the windows lie at nearly the same place.
    found = _divided(windows, left)
    if found is None:
        return None
    divided, bends = found
    g, b, _bends, covariance, _chi = last
    lowest, highest = sensitivity_range(windows, bends)
    if highest - lowest <= UNEVEN_SAID or np.any(g <= 0.0):
        return None
    overlaps = [_overlap(divided, 1.0 / g, -b / g, shifts, pair) for pair in pairs if pair[4]]
    agree = max(one.apart for one in overlaps) <= DISAGREE
    grown = _grown(divided, (g, b, shifts, covariance))
    clear, _error = _clear(bends, grown * covariance[-len(_BENDS):, -len(_BENDS):])
    return (lowest, highest) if agree and clear else None


def _without_sensitivity(windows, match: str, fixed: int, correct_shifts: bool) -> tuple[list[Window], np.ndarray]:
    """The windows divided by the detector's sensitivity, and its bends."""
    def left(divided) -> np.ndarray:
        shifts, *_rest = _shifts(divided, match, fixed, correct_shifts)
        if len(_parts(len(divided), _pairs(divided, shifts))) > 1:
            raise ValueError("Moved by their shifts, the windows overlap too little to find the detector's sensitivity: "
                             "untick it.")
        return _match_part(divided, match, fixed, shifts, True)[2]

    found = _divided(windows, left)
    if found is None:
        raise ValueError("The detector's sensitivity cannot be found from these windows: untick it.")
    return found


def _divided(windows, left) -> tuple[list[Window], np.ndarray] | None:
    """The windows divided by a sensitivity until ``left`` finds nothing more of
    it in them, and its bends; None where that has no end."""
    bends, divided = np.zeros(len(_BENDS)), windows
    for _round in range(20):
        more = left(divided)
        bends = bends + more
        if not np.all(np.abs(bends) < 0.5):
            return None
        divided = [window.divided(bends) for window in windows]
        if np.max(np.abs(more)) < 1e-3:
            return divided, bends
    return None


def _gaps(windows, shifts) -> list[tuple[float, float]]:
    """Between the first and the last energy, where no window measured, also
    inside a window that has no numbers there."""
    ends = []
    for window, shift in zip(windows, shifts):
        breaks = np.flatnonzero(window.broken)
        firsts, lasts = np.r_[0, breaks + 1], np.r_[breaks, window.energy.size - 1]
        ends += zip((window.energy[firsts] + shift).tolist(), (window.energy[lasts] + shift).tolist())
    ends.sort()
    gaps, reached = [], ends[0][1]
    for low, high in ends[1:]:
        if low > reached:
            gaps.append((reached, low))
        reached = max(reached, high)
    return gaps


def _grid(windows, shifts) -> tuple[np.ndarray, float, tuple[float, float, float] | None]:
    """The even energies of the result, their step, and the part of a window
    (from, to, its step) that is too fine for them, if there is one."""
    low = min(window.low + shift for window, shift in zip(windows, shifts))
    high = max(window.high + shift for window, shift in zip(windows, shifts))
    finest, most = min(window.finest for window in windows), 4 * sum(window.energy.size for window in windows)
    step = min(finest, *(window.step for window in windows))
    if (high - low) / step > most:
        step = finest
    lost = None
    if (high - low) / step > max(most, MOST_POINTS):
        step = min(float(np.median(np.diff(window.energy))) for window in windows)
        lost = _too_fine(windows, shifts, step)
    return low + step * np.arange(int((high - low) / step + 1e-6) + 1), step, lost


def _too_fine(windows, shifts, step: float) -> tuple[float, float, float] | None:
    """The widest part that a window measured in less than half of ``step``. One
    that is narrower than a tenth of a step is one energy read again and again."""
    found = []
    for window, shift in zip(windows, shifts):
        fine = np.r_[False, np.diff(window.energy) < 0.5 * step, False]
        for first, last in np.flatnonzero(np.diff(fine)).reshape(-1, 2):
            low, high = window.energy[first] + shift, window.energy[last] + shift
            if last - first >= 3 and high - low > 0.1 * step:
                found.append((float(low), float(high), float(high - low) / int(last - first)))
    return max(found, key=lambda part: part[1] - part[0], default=None)


def _joined(windows, factors, offsets, shifts, join: str, energy, step: float) -> tuple[np.ndarray, float]:
    """The matched windows at the energies of an even grid: each interpolated
    once, NaN where none measured."""
    total, weights, noise, own_noise = (np.zeros(energy.size) for _ in range(4))
    ramps, columns = [], []
    for window, factor, offset, shift in zip(windows, factors, offsets, shifts):
        found, variance, share = _at(window, window.values, energy - shift)
        columns.append((factor * found + offset, factor**2 * variance / share, share))
        to_end = np.minimum(energy - window.low - shift, window.high + shift - energy)
        # Not quite 0 at the very end, where a window can be the only one.
        ramps.append(np.where(np.isfinite(found), np.maximum(to_end, 0.0) + 1e-6 * step, 0.0))
    if join == "middle":
        ramps = _up_to_the_middle(windows, shifts, energy, [ramp > 0.0 for ramp in ramps])
    elif join == "mean":
        ramps = [(ramp > 0.0).astype(float) for ramp in ramps]
    for ramp, (values, variance, share) in zip(ramps, columns):
        weight = ramp / variance if join == "soft" else ramp
        total += np.where(weight > 0.0, weight * np.nan_to_num(values), 0.0)
        weights += weight
        noise += weight**2 * variance * share
        own_noise += weight**2 * variance
    measured = weights > 0.0
    joined = np.full(energy.size, np.nan)
    joined[measured] = total[measured] / weights[measured]
    return joined, float(np.sqrt(np.mean(noise[measured] / own_noise[measured])))


def _up_to_the_middle(windows, shifts, energy, measured) -> list[np.ndarray]:
    """1 where a window counts, 0 elsewhere: from the lowest window on, each up to
    the middle of its overlap with the next. (By the nearer end, a window that
    ends where another does was not used at all.) One that lies inside another
    has no next to go on to: the wider one stays."""
    ranges = [(window.low + shift, window.high + shift) for window, shift in zip(windows, shifts)]
    chosen = np.full(energy.size, -1)
    placed: list[int] = []
    for i in sorted(range(len(windows)), key=lambda k: sum(ranges[k])):
        take = chosen < 0
        for j in placed:
            (low, high), (other_low, other_high) = ranges[i], ranges[j]
            # (Ends less than a point or so apart are the same.)
            near = 1.5 * max(windows[i].step, windows[j].step)
            if other_low < low - near and other_high > high + near:
                continue
            wider = low < other_low - near and high > other_high + near
            after = energy > (max(low, other_low) + min(high, other_high)) / 2.0
            take |= (chosen == j) & (wider | after)
        chosen[take & measured[i]] = i
        placed.append(i)
    return [(chosen == i).astype(float) for i in range(len(windows))]


# ------------------------------------------------------------------- in words
def range_text(low: float, high: float) -> str:
    return f"{low:.1f}–{high:.1f}"


def _without_light(result: Stitched) -> list[tuple[int, str]]:
    """The windows that may have been measured without light, and why."""
    noise = np.array([f * math.sqrt(float(np.median(w.variance))) for f, w in zip(result.factors, result.windows)])
    found = []
    for index, window in enumerate(result.windows):
        others = np.arange(noise.size) != index
        weaker = float(result.factors[index] / np.median(result.factors[others]))
        noisier = float(noise[index] / np.median(noise[others]))
        if window.position is not None and weaker > WEAKER:
            found.append((index, f"{weaker:.0f} × weaker than"))
        elif noisier > NOISIER and noise[index] > NOISY * float(np.mean(np.abs(result.matched(index)[1]))):
            found.append((index, f"{noisier:.0f} × as noisy as"))
    return found


def agreement(result: Stitched) -> tuple[bool, list[str]]:
    """Whether the stitched spectrum can be used as it is, and the sentences
    that say how well the overlaps agree."""
    good, said = True, []
    if result.gaps:
        good = False
        digits = [max(2, 1 - math.floor(math.log10(high - low))) for low, high in result.gaps]
        gaps = [f"from {low:.{n}f} to {high:.{n}f} eV" for (low, high), n in zip(result.gaps, digits)]
        if len(gaps) > 3:
            gaps[2:] = [f"at {len(gaps) - 2} more places"]
        said.append(f"Nothing was measured {' and '.join(gaps)}: the spectrum has no values there.")
    part = {index: number for number, some in enumerate(result.parts) for index in some}
    short = [one for one in result.overlaps if not one.matched and part[one.first] != part[one.second]]
    parts = len(result.parts)
    if parts > 1 and result.match != "nothing":
        good = False
        if short:
            said.append(
                f"The overlap at {range_text(short[0].low, short[0].high)} eV is too short to match by: "
                f"fewer than {FEWEST_POINTS} points where both windows have values."
            )
        ranges = [
            range_text(*(end([getattr(result.windows[k], name) + result.shifts[k] for k in some])
                         for end, name in ((min, "low"), (max, "high"))))
            for some in result.parts
        ]
        which = f"parts at {' and '.join(ranges)} eV" if parts <= 3 else f"{parts} parts"
        said.append(f"The {which} are not matched to each other.")
    if result.lost is not None:
        good = False
        low, high, fine = result.lost
        said.append(
            f"{low:.2f}–{high:.2f} eV: measured in steps of {fine:.2g} eV, too fine for the whole range. The result has "
            f"steps of {result.energy[1] - result.energy[0]:.2g} eV: narrow lines are lost there. Untick windows far away."
        )
    worst = result.worst()
    if worst is None:
        if result.match == "nothing":
            good = False
            said.append("No two windows measured at the same energies: whether they agree is not known.")
        return good, said
    where = range_text(worst.low, worst.high)
    if worst.apart > result.limit(worst):
        good = False
        said.insert(0, f"The windows do not agree at {where} eV: they differ by {worst.apart:.1f} × the noise there.")
    else:
        # Of a short overlap more is allowed: the largest difference can be of another one.
        largest = max(result.told(), key=lambda one: one.apart)
        few = ""
        if largest.apart > DISAGREE:
            few = f" (so much at {range_text(largest.low, largest.high)} eV, where noise can give as much)"
        said.insert(0, f"All overlaps agree within {max(largest.apart, 0.1):.1f} × the noise{few}.")
        slow = max(result.told(), key=lambda one: one.slow)
        if slow.slow > SLOW and slow.slow_share > SLOW_SHARE:
            good = False
            said[0] = (
                f"The windows do not agree at {range_text(slow.low, slow.high)} eV: under the noise, a slow difference "
                f"of {100 * slow.slow_share:.2g} % of the signal stays."
            )
        elif slow.slow > SLOW:
            said.append(
                f"A slow difference of {100 * slow.slow_share:.2g} % of the signal stays at "
                f"{range_text(slow.low, slow.high)} eV; the errors count it."
            )
    for index, how in _without_light(result) if result.match != "nothing" else ():
        good = False
        window = result.windows[index]
        said.append(
            f"{range_text(window.low, window.high)} eV: this window is {how} the others. Untick it if there was no light."
        )
    if result.uneven is not None:
        good = False
        said.append(
            f"The detector is uneven: its sensitivity goes from {result.uneven[0]:.2f} to {result.uneven[1]:.2f} "
            "along the line. Tick Correct the detector's sensitivity."
        )
    if result.unsure is not None:
        good = False
        said.append(
            f"The detector's sensitivity cannot be told from the noise here (its error is {100 * result.unsure:.2g} %): "
            "the correction may spoil the spectrum. Untick it."
        )
    if moved := result.moved_unanchored():
        good = False
        ranges = " and ".join(range_text(result.windows[k].low, result.windows[k].high) for k in moved)
        said.append(
            f"{ranges} eV: moved to agree with a neighbour, but whether that one is shifted itself was not found. "
            "The shift from the fixed window is not known."
        )
    for alone, right in RIGHT_ALONE.items():
        flat = [result.windows[index] for index in sorted(result.flat) if result.flat[index] == alone]
        if flat:
            good = False
            ranges = " and ".join(range_text(window.low, window.high) for window in flat)
            said.append(
                f"{ranges} eV: the signal varies too little in the overlap to tell a factor from an offset. "
                f"Only the {alone} is matched there: {right}"
            )
    return good, said
