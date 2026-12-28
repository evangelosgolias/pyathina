"""Edge steps of an absorption spectrum, drawn through points.

At soft x-ray L₂,₃ edges (and M₄,₅ edges) the step under the white lines is
set by four points, as in the XMCD sum-rule analysis (Chen et al., Phys.
Rev. Lett. 75, 152 (1995); PyMca's sum-rules tool):

* the **pre-edge** point: the level of the spectrum there, the mean of the
  points within ± ``average``;
* one point per **edge** (L₃ and L₂, or M₅ and M₄): the centres of the
  steps, on the inflection points of the rising edges;
* the **post-edge** point: the level there.

The steps are arctan (or erf) steps of one width. Their heights are in the
ratio of the edges, 2 : 1 for L₃ : L₂ and 3 : 2 for M₅ : M₄ (the statistical
ratios, 2j + 1); a K edge has one step and three points. The background
passes through the pre- and post-edge levels exactly:

    B(x) = a + b · Σ wᵢ S((x − Eᵢ) / width),     Σ wᵢ = 1,

with a and b solved from the two levels (arctan steps have long tails, so
the levels are not simply a and a + b).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import erf

from pyathina.models import is_flat, is_uneven, within

STEP_SHAPES = ("arctan", "erf")
STEP_SHAPE_LABELS = {"arctan": "Arctan", "erf": "Erf"}
# The edge sets: the names of the edges, low energy first, and the height of
# the first step over the second.
EDGE_SETS = {
    "l23": {"label": "L₃, L₂ (2 : 1)", "names": ("L₃", "L₂"), "ratio": 2.0},
    "m45": {"label": "M₅, M₄ (3 : 2)", "names": ("M₅", "M₄"), "ratio": 1.5},
    "k": {"label": "One edge (K)", "names": ("Edge",), "ratio": 1.0},
}
_SIGMA_PER_FWHM = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
# The core level of the two edges, and the elements whose L₂,₃ or M₄,₅ edges
# show two white lines in the soft x-ray range (for guessing the edges). Not
# Sc: its edges lie on that of N K, which is far commoner.
EDGE_ORBITALS = {"l23": "2p", "m45": "3d"}
GUESS_ELEMENTS = {
    "l23": ("Ca", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"),
    "m45": ("Ba", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb"),
}


@dataclass
class EdgeSteps:
    """The points of the edge steps and how the steps are drawn."""

    pre: float
    edges: tuple[float, ...]
    post: float
    edge_set: str = "l23"
    ratio: float = 2.0
    width: float = 1.0
    shape: str = "arctan"
    average: float = 0.5
    # The levels of the data at the pre- and post-edge points (set from the
    # data by :func:`update_levels`).
    levels: tuple[float, float] | None = None
    # A point was typed or dragged: they stay when the fit range changes.
    by_hand: bool = False

    def names(self) -> tuple[str, ...]:
        names = EDGE_SETS.get(self.edge_set, EDGE_SETS["l23"])["names"]
        if len(self.edges) == 1:
            return names[:1] if self.edge_set == "k" else ("Edge",)
        return tuple(names[: len(self.edges)])

    def points(self) -> list[float]:
        return [float(self.pre), *(float(e) for e in self.edges), float(self.post)]

    def weights(self) -> np.ndarray:
        """The share of the edge jump of each step (they add up to 1)."""
        if len(self.edges) <= 1:
            return np.ones(len(self.edges))
        ratio = max(float(self.ratio), 1e-6)
        return np.array([ratio, 1.0]) / (ratio + 1.0)

    def copy(self) -> EdgeSteps:
        return replace(
            self,
            edges=tuple(float(e) for e in self.edges),
            levels=None if self.levels is None else tuple(float(v) for v in self.levels),
        )


# ------------------------------------------------------------------ steps
def unit_step(x, centre: float, width: float, shape: str = "arctan") -> np.ndarray:
    """A step from 0 to 1 at ``centre``; its slope has the FWHM ``width``
    (a Lorentzian for arctan, a Gaussian for erf)."""
    x = np.asarray(x, dtype=np.float64)
    width = max(abs(float(width)), 1e-12)
    if shape == "erf":
        sigma = width * _SIGMA_PER_FWHM
        return 0.5 * (1.0 + erf((x - centre) / (sigma * math.sqrt(2.0))))
    return 0.5 + np.arctan(2.0 * (x - centre) / width) / math.pi


def step_sum(x, steps: EdgeSteps) -> np.ndarray:
    """Σ wᵢ S((x − Eᵢ)/width): the steps of unit total height."""
    x = np.asarray(x, dtype=np.float64)
    total = np.zeros(x.shape)
    for weight, centre in zip(steps.weights(), steps.edges):
        total = total + weight * unit_step(x, float(centre), steps.width, steps.shape)
    return total


def _coefficients(steps: EdgeSteps, levels) -> tuple[float, float]:
    if levels is None:
        raise ValueError("The edge steps have no levels yet.")
    points = steps.points()
    if any(b <= a for a, b in zip(points, points[1:])):
        raise ValueError("The points must be in order: pre-edge, the edges, post-edge.")
    low, high = (float(v) for v in levels)
    at = step_sum([float(steps.pre), float(steps.post)], steps)
    spread = float(at[1] - at[0])
    if not np.isfinite(spread) or spread < 1e-6:
        raise ValueError(
            "The pre-edge and post-edge points must lie on either side of the edges."
        )
    slope = (high - low) / spread
    return low - slope * float(at[0]), slope


def edge_step_curve(x, steps: EdgeSteps, levels=None) -> np.ndarray:
    """The edge steps at ``x``, through the pre- and post-edge levels (the
    steps' own levels when ``levels`` is None)."""
    offset, scale = _coefficients(steps, steps.levels if levels is None else levels)
    return offset + scale * step_sum(x, steps)


def step_heights(steps: EdgeSteps, levels=None) -> list[float]:
    """The height of each step (data units); they add up to the jump of the
    steps, which is a little more than the difference of the two levels
    when the arctan tails reach the points."""
    _offset, scale = _coefficients(steps, steps.levels if levels is None else levels)
    return [float(scale * weight) for weight in steps.weights()]


# ------------------------------------------------------------------ levels
def point_level(x, y, at: float, half: float) -> float:
    """The mean of the data within ± ``half`` of ``at``; the data
    interpolated there when no point is that close."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[finite], y[finite]
    if xs.size == 0:
        raise ValueError("The spectrum has no finite points.")
    near = np.abs(xs - float(at)) <= abs(float(half)) + 1e-12
    if np.any(near):
        return float(np.mean(ys[near]))
    order = np.argsort(xs, kind="stable")
    return float(np.interp(float(at), xs[order], ys[order]))


def levels_from_data(x, y, steps: EdgeSteps) -> tuple[float, float]:
    return (
        point_level(x, y, steps.pre, steps.average),
        point_level(x, y, steps.post, steps.average),
    )


def update_levels(steps: EdgeSteps, x, y) -> EdgeSteps:
    """Set the levels of ``steps`` from the data (in place); returns it."""
    steps.levels = levels_from_data(x, y, steps)
    return steps


def normalize_by_points(x, y, steps: EdgeSteps) -> tuple[np.ndarray, dict]:
    """(y − pre-edge level) / (post-edge level − pre-edge level): 0 at the
    pre-edge point, 1 at the post-edge point."""
    low, high = levels_from_data(x, y, steps)
    jump = high - low
    if not np.isfinite(jump) or is_flat(min(low, high), max(low, high)):
        raise ValueError(
            "The edge step is zero: the pre- and post-edge levels are equal."
        )
    normalized = (np.asarray(y, dtype=np.float64) - low) / jump
    from pyathina.sum_rules import noise_sigma  # here: it imports this module

    near = [
        max(1, int(np.count_nonzero(np.abs(np.asarray(x, dtype=np.float64) - at) <= steps.average + 1e-12)))
        for at in (float(steps.pre), float(steps.post))
    ]
    error = noise_sigma(_sorted(x, y)[1]) * math.sqrt(1.0 / near[0] + 1.0 / near[1])
    return normalized, {
        "method": "points",
        "pre_point": float(steps.pre),
        "post_point": float(steps.post),
        "average": float(steps.average),
        "pre_level": float(low),
        "post_level": float(high),
        "edge_step": float(jump),
        "edge_step_error": error,
        **step_remarks(x, normalized, float(steps.pre), float(steps.post), jump, error),
    }


def step_remarks(
    x, normalized, low: float, high: float, step: float, error: float, *, pre_line: bool = False,
    pre_flat: bool = False,
) -> dict:
    """What stands against a normalization to an edge step of 1, as
    ``{"remarks": [...]}`` for its record (empty when nothing does): the
    lines come out upside down between ``low`` and ``high``, a ``pre_line``
    (one was subtracted) that is too steep takes the end below 0, or the step
    is hardly more than its error."""
    said = []
    xs, ys = _sorted(x, normalized)
    between = _smooth(ys[(xs > low) & (xs < high)])
    # Deeper below 0 than any line stands above 1. (A step below zero alone
    # is no fault: transmitted intensities have one, and their lines come
    # out up.)
    if between.size:
        depth = -float(np.min(between))
        if pre_line and between[-1] < 0.0:
            said.append(
                "The spectrum ends below 0: the line through the pre-edge region is too steep to go on "
                "(a short region, or the foot of the edge in it)."
            )
        elif pre_flat and between[-1] < 0.0:
            said.append(
                f"The spectrum ends below 0: the background {'falls' if step > 0 else 'rises'} over the "
                "scan, and a flat level does not suit it."
            )
        elif depth > 0.5 and depth > float(np.max(between)) - 1.0:
            said.append(
                f"Upside down: the level after the edge is {'below' if step < 0 else 'above'} the one "
                "before it, against the lines (a sloping background?)."
            )
    if abs(step) < 5.0 * error:
        said.append("The edge step is hardly more than its noise.")
    return {"remarks": said} if said else {}


# ----------------------------------------------------------------- finding
def median_step(x) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64)[np.isfinite(x)])
    if x.size < 2:
        return 1.0
    gaps = np.diff(x)
    gaps = gaps[gaps > 0]
    return float(np.median(gaps)) if gaps.size else 1.0


def default_average(x) -> float:
    """Half the window averaged at the pre- and post-edge points: two
    points each side, or a fortieth of the range when that is more (the
    levels scale and shift the spectra, so their noise counts)."""
    values = np.asarray(x, dtype=np.float64)
    finite = values[np.isfinite(values)]
    span = float(np.ptp(finite)) if finite.size else 0.0
    return max(2.0 * median_step(x), span / 40.0)


def default_width(x) -> float:
    """The width of the steps when nothing else is known: four points, or a
    fortieth of the range."""
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    span = float(finite.max() - finite.min()) if finite.size else 1.0
    return max(4.0 * median_step(x), span / 40.0)


def _sorted(x, y) -> tuple[np.ndarray, np.ndarray]:
    """The finite points in order of x; a repeated x once, with the mean
    of its values (so that slopes stay finite)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[keep], kind="stable")
    xs, ys = x[keep][order], y[keep][order]
    if xs.size > 1 and np.any(np.diff(xs) == 0.0):
        xs, start, counts = np.unique(xs, return_index=True, return_counts=True)
        ys = np.add.reduceat(ys, start) / counts
    return xs, ys


def _smooth(values: np.ndarray) -> np.ndarray:
    """Two passes of a three-point mean that keeps the ends."""
    out = np.asarray(values, dtype=np.float64)
    for _ in range(2):
        if out.size < 3:
            break
        out = np.convolve(np.pad(out, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
    return out


def smoothed_slope(xs, ys, passes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(energies, slopes) of a spectrum (sorted, each energy once) smoothed
    by ``passes`` three-point means (:func:`_smooth`). The mean of three
    points lies at the mean of their energies. With steps that differ
    (energies as read back, finer steps at an edge) a straight line had
    slopes that jumped, and the steepest place was up to 1 eV off."""
    ys = np.asarray(ys, dtype=np.float64)
    energies = np.asarray(xs, dtype=np.float64)
    uneven = is_uneven(energies)
    for _ in range(passes):
        if ys.size < 3:
            break
        ys = np.convolve(np.pad(ys, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        if uneven:  # (beyond the ends as if the steps went on)
            wider = np.pad(energies, 1, mode="reflect", reflect_type="odd")
            energies = np.convolve(wider, np.ones(3) / 3.0, mode="valid")
    return energies, np.gradient(ys, energies)


def inflection_point(x, y, low: float, high: float) -> float:
    """Where the (smoothed) spectrum rises fastest between ``low`` and
    ``high``: the inflection point of a rising edge, refined between the
    samples by a parabola through the slopes around the steepest one."""
    xs, ys = _sorted(x, y)
    if xs.size < 3:
        raise ValueError("Too few points to find an edge.")
    at, slope = smoothed_slope(xs, ys)
    inside = within(xs, min(low, high), max(low, high))
    if not np.any(inside):
        raise ValueError("No data between the points to find the edge in.")
    candidates = np.where(inside, slope, -np.inf)
    index = int(np.argmax(candidates))
    if 0 < index < xs.size - 1 and inside[index - 1] and inside[index + 1]:
        # The top of the parabola through three points, for steps of any size.
        before, after = at[index] - at[index - 1], at[index + 1] - at[index]
        rise, fall = slope[index] - slope[index - 1], slope[index] - slope[index + 1]
        bend = rise * after + fall * before
        if bend > 0:
            return float(at[index] + 0.5 * (rise * after**2 - fall * before**2) / bend)
    return float(xs[index])


@dataclass
class EdgeFinding:
    """The points found in a spectrum, with the white-line maxima and the
    minimum between two white lines (the L₃ | L₂ split)."""

    steps: EdgeSteps
    peaks: tuple[float, ...]
    split: float | None


def find_edge_points(
    x,
    y,
    *,
    edge_set: str = "l23",
    splitting: float | None = None,
    shape: str = "arctan",
    width: float | None = None,
    average: float | None = None,
    ratio: float | None = None,
    margin: float | None = None,
) -> EdgeFinding:
    """The pre-edge, edge and post-edge points of a spectrum.

    The pre- and post-edge points sit near the ends of the data, inside
    them by ``margin`` (by default twice the averaging window, or 4 % of the
    range when that is more). The white lines are the strongest maxima
    of the smoothed spectrum: one for a K edge, two for L₂,₃ and M₄,₅ (the
    pair ``splitting`` apart when it is known, from the element). Each edge
    point is the inflection point of the rise before its white line.
    """
    from scipy.signal import find_peaks  # here: loading scipy takes ~0.5 s
    xs, ys = _sorted(x, y)
    if xs.size < 8:
        raise ValueError("The spectrum needs at least eight points to find its edges.")
    two = edge_set in ("l23", "m45")
    average = default_average(xs) if average is None else abs(float(average))
    width = default_width(xs) if width is None else abs(float(width))
    span = float(xs[-1] - xs[0])
    margin = max(2.0 * average, 0.04 * span) if margin is None else max(float(margin), 0.0)
    pre = float(xs[0] + margin)
    post = float(xs[-1] - margin)
    smooth = _smooth(ys)
    inside = (xs > pre) & (xs < post)
    if np.count_nonzero(inside) < 4:
        raise ValueError("The spectrum is too short to find its edges.")
    first = int(np.argmax(np.where(inside, smooth, -np.inf)))
    peaks = [first]
    if two:
        spread = float(np.ptp(smooth[inside])) or 1.0
        indices, properties = find_peaks(smooth, prominence=0.04 * spread)
        prominence = {
            int(i): float(p) for i, p in zip(indices, properties["prominences"])
        }
        candidates = [int(i) for i in indices if inside[i]]
        gap = max(3.0 * median_step(xs), 0.04 * span)
        pair = None
        if splitting is not None and splitting > 0 and len(candidates) >= 2:
            best = None
            for i, a in enumerate(candidates):
                for b in candidates[i + 1 :]:
                    distance = float(xs[b] - xs[a])
                    if abs(distance - splitting) > 0.35 * splitting:
                        continue
                    score = smooth[a] + smooth[b] - abs(distance - splitting) / splitting * spread
                    if best is None or score > best[0]:
                        best = (score, a, b)
            if best is not None:
                pair = (best[1], best[2])
        if pair is None:
            others = [c for c in candidates if abs(xs[c] - xs[first]) >= gap]
            if not others:
                lower = inside & (np.abs(xs - xs[first]) >= gap)
                if np.any(lower):
                    others = [int(np.argmax(np.where(lower, smooth, -np.inf)))]
            if others:
                second = max(others, key=lambda c: (prominence.get(c, 0.0), smooth[c]))
                pair = tuple(sorted((first, second)))
        if pair is None:
            raise ValueError("Could not find two white lines: place the points by hand.")
        peaks = list(pair)
    peak_x = [float(xs[i]) for i in peaks]
    edges = []
    split = None
    if two:
        a, b = peaks
        between = np.arange(a, b + 1)
        valley = int(between[int(np.argmin(smooth[a : b + 1]))])
        split = float(xs[valley])
        edges.append(inflection_point(xs, ys, pre, peak_x[0]))
        edges.append(inflection_point(xs, ys, split, peak_x[1]))
    else:
        edges.append(inflection_point(xs, ys, pre, peak_x[0]))
    ratio = EDGE_SETS.get(edge_set, EDGE_SETS["l23"])["ratio"] if ratio is None else float(ratio)
    steps = EdgeSteps(
        pre=pre,
        edges=tuple(edges),
        post=post,
        edge_set=edge_set if edge_set in EDGE_SETS else "l23",
        ratio=ratio,
        width=width,
        shape=shape if shape in STEP_SHAPES else "arctan",
        average=average,
    )
    update_levels(steps, xs, ys)
    return EdgeFinding(steps=steps, peaks=tuple(peak_x), split=split)


def edge_lines(symbol: str, edge_set: str) -> tuple[float, float] | None:
    """(first edge, splitting) of an element's L₂,₃ or M₄,₅ edges from the
    XPS binding energies of the core level (2p₃/₂ and 2p₁/₂, or 3d₅/₂ and
    3d₃/₂): within a few eV of the absorption edges, enough to tell the two
    white lines apart."""
    orbital = EDGE_ORBITALS.get(edge_set)
    if not symbol or orbital is None:
        return None
    from pyathina import peak_fit as pf

    try:
        line = pf.element_line(symbol, orbital)
    except ValueError:
        return None
    if not line.get("doublet"):
        return None
    return float(line["position"]), float(line["splitting"])


@dataclass
class EdgeGuess:
    """The edges a spectrum most likely shows (see :func:`guess_edges`)."""

    edge_set: str
    splitting: float | None = None
    symbol: str = ""


# How much stronger the first white line may be than the second (each
# above the level just before it) at the M₄,₅ edges whose M₅ line is not
# the stronger by far: of Ba and La (M₅ the weaker: Co L₃ at 778.1 eV lies
# a few eV below Ba M₅ at 780.5 eV) and of Ce and Pr (M₅ and M₄ alike: Cu
# L₃ at 932.7 eV lies a few eV above Pr M₅ at 928.8 eV, and the L₃ line of
# Cu²⁺ is below 932 eV). A spectrum whose first line is stronger is not
# theirs.
FIRST_LINE_AT_MOST = {"Ba": 1.15, "La": 1.15, "Ce": 2.0, "Pr": 2.0}


def _line_heights(xs, smooth, first: float, splitting: float) -> tuple[float, float]:
    """The heights of the white lines at the first and at the second edge,
    each above the lowest level in the few eV before it, so that neither a
    sloping background nor the first edge's step counts."""

    def height(at: float) -> float:
        line = (xs >= at - 3.0) & (xs <= at + 4.0)
        before = (xs >= at - 9.0) & (xs < at - 3.0)
        if not (np.any(line) and np.any(before)):
            return np.nan
        return float(np.max(smooth[line]) - np.min(smooth[before]))

    return height(first), height(first + splitting)


def _rises(xs, smooth) -> np.ndarray:
    """How far the spectrum has risen at each energy: above its lowest
    point in the 6 eV before it. A sloping background counts little."""
    starts = np.searchsorted(xs, xs - 6.0)
    return np.array([smooth[i] - np.min(smooth[start : i + 1]) for i, start in enumerate(starts)])


def guess_edges(x, y, *, tolerance: float = 3.0) -> EdgeGuess:
    """The edges of a spectrum on a photon-energy axis (eV): L₃ and L₂ (or
    M₅ and M₄) of an element of :data:`GUESS_ELEMENTS` whose two edges lie
    in the range (± ``tolerance``) and where the spectrum rises at one of
    them; when there are several, the one with the strongest lines at both
    its edges together, a line counting less the farther from the edge it
    lies (not one of :data:`FIRST_LINE_AT_MOST` when the first white line is
    the stronger by more); else one edge (a K edge, such as O K)."""
    xs, ys = _sorted(x, y)
    if xs.size < 3:
        return EdgeGuess("k")
    smooth = _smooth(ys)
    low, high = float(xs[0]) - tolerance, float(xs[-1]) + tolerance
    # Not the rise after a single bad point, nor those of the first 3 eV,
    # where a scan can start at 0 or still settle: larger than the white line
    # of a thin film, each of them made one K edge of it.
    beside = np.pad(ys, 1, mode="edge")
    steady = _smooth(np.median([beside[:-2], ys, beside[2:]], axis=0))
    begun = xs >= xs[0] + 3.0
    rises = np.zeros(xs.size)
    rises[begun] = _rises(xs[begun], steady[begun])
    best = None
    for edge_set, symbols in GUESS_ELEMENTS.items():
        for symbol in symbols:
            lines = edge_lines(symbol, edge_set)
            if lines is None:
                continue
            first, splitting = lines
            if first < low or first + splitting > high:
                continue
            # Up to 8 eV above: an oxide's white line lies up to some 7 eV
            # above the metal's level. (Without a line there: O K from 510 eV
            # on was taken for V, and F K up to 720 eV for Fe.) The M₅ lines
            # lie below the level: Gd's at 1186 eV, not 1189.6, and Yb's at
            # 1520.5, not 1528.
            below = 8.0 if edge_set == "m45" else 3.0
            second = first + splitting
            at_edges = (
                (first, (xs >= first - below) & (xs <= first + 8.0)),
                (second, (xs >= second - 3.0) & (xs <= second + 8.0)),
            )
            if max(np.max(rises, where=near, initial=0.0) for _, near in at_edges) < 0.2 * np.max(rises):
                continue
            most = FIRST_LINE_AT_MOST.get(symbol)
            if most is not None:
                first_line, second_line = _line_heights(xs, smooth, first, splitting)
                if first_line > 0.0 and first_line > most * second_line:
                    continue
            # Both lines count: La's stronger one, M₄, lies on the L₃ of Ni,
            # which has none at La's M₅.
            lines_there = sum(
                np.max(rises / (1.0 + np.abs(xs - edge) / 10.0), where=near, initial=0.0) for edge, near in at_edges
            )
            if best is None or lines_there > best[0]:
                best = (lines_there, EdgeGuess(edge_set, splitting, symbol))
    return EdgeGuess("k") if best is None else best[1]


def inflection_edges(x, y, steps: EdgeSteps, *, splitting: float | None = None) -> tuple[float, ...]:
    """The edge points of ``steps`` found again: the inflection points of
    the rising edges before the white lines between its pre- and post-edge
    points, which stay where they are."""
    xs, ys = _sorted(x, y)
    inside = (xs >= float(steps.pre)) & (xs <= float(steps.post))
    edge_set = steps.edge_set if steps.edge_set in EDGE_SETS else "l23"
    if len(steps.edges) == 1:
        edge_set = "k"
    found = find_edge_points(
        xs[inside], ys[inside],
        edge_set=edge_set, splitting=splitting, shape=steps.shape,
        width=steps.width, average=steps.average, ratio=steps.ratio, margin=0.0,
    )
    return tuple(found.steps.edges)


def ordered(steps: EdgeSteps, gap: float) -> EdgeSteps:
    """The points in order (pre-edge < edges < post-edge), at least ``gap``
    apart; returns a copy."""
    points = sorted(steps.points())
    gap = max(float(gap), 0.0)
    for index in range(1, len(points)):
        points[index] = max(points[index], points[index - 1] + gap)
    copy = steps.copy()
    copy.pre = points[0]
    copy.edges = tuple(points[1:-1])
    copy.post = points[-1]
    return copy


def white_line_split(x, y, steps: EdgeSteps) -> float | None:
    """The minimum of the smoothed spectrum between the first white line
    (the maximum after the first edge) and the second edge: where the L₃
    integral ends."""
    if len(steps.edges) < 2:
        return None
    xs, ys = _sorted(x, y)
    if xs.size < 3:
        return None
    smooth = _smooth(ys)
    first, second = sorted(float(e) for e in steps.edges[:2])
    after = (xs >= first) & (xs <= second)
    if np.count_nonzero(after) < 2:
        return 0.5 * (first + second)
    peak = int(np.argmax(np.where(after, smooth, -np.inf)))
    valley_range = (xs >= xs[peak]) & (xs <= second)
    if not np.any(valley_range):
        return 0.5 * (first + second)
    return float(xs[int(np.argmin(np.where(valley_range, smooth, np.inf)))])


# ----------------------------------------------------------------- records
def to_record(steps: EdgeSteps) -> dict:
    return {
        "pre": float(steps.pre),
        "edges": [float(e) for e in steps.edges],
        "post": float(steps.post),
        "edge_set": steps.edge_set,
        "ratio": float(steps.ratio),
        "width": float(steps.width),
        "shape": steps.shape,
        "average": float(steps.average),
        "levels": None if steps.levels is None else [float(v) for v in steps.levels],
        **({"by_hand": True} if steps.by_hand else {}),
    }


def from_record(record) -> EdgeSteps | None:
    if not isinstance(record, dict):
        return None
    try:
        edges = tuple(float(e) for e in record.get("edges", ()))
        if not edges:
            return None
        levels = record.get("levels")
        shape = str(record.get("shape", "arctan"))
        edge_set = str(record.get("edge_set", "l23" if len(edges) == 2 else "k"))
        return EdgeSteps(
            pre=float(record["pre"]),
            edges=edges[:2],
            post=float(record["post"]),
            edge_set=edge_set if edge_set in EDGE_SETS else "l23",
            ratio=float(record.get("ratio", 2.0)),
            width=float(record.get("width", 1.0)),
            shape=shape if shape in STEP_SHAPES else "arctan",
            average=float(record.get("average", 0.5)),
            levels=(
                (float(levels[0]), float(levels[1]))
                if isinstance(levels, (list, tuple)) and len(levels) == 2
                else None
            ),
            by_hand=bool(record.get("by_hand", False)),
        )
    except (KeyError, TypeError, ValueError):
        return None
