"""XMCD sum rules: orbital and spin moments from two helicity spectra.

The spectra w1 (μ+) and w2 (μ−) are absorption spectra over an L₂,₃ edge
(2p → 3d) or an M₄,₅ edge (3d → 4f), taken with the two helicities (or the
two directions of the magnetization). From them:

* the XAS, (μ+ + μ−)/2, and the edge steps under it, drawn through four
  points (:mod:`pyathina.xas_edges`);
* p = ∫ (μ+ − μ−) over the first edge (L₃ or M₅, up to the split);
* q = ∫ (μ+ − μ−) over both edges;
* r = ∫ (μ+ + μ− − 2·steps) over both edges.

A straight line through a pre-edge region can be taken off both spectra
first (:func:`shared_line`), for a background that falls over the scan.

With n_h holes in the shell (Thole et al. 1992; Carra et al. 1993; Chen et
al. 1995, whose r is the integral of μ+ + μ−):

* L₂,₃: m_orb = −4q·n_h / 3r and m_spin^eff = −(6p − 4q)·n_h / r;
* M₄,₅: m_orb = −2q·n_h / r and m_spin^eff = −(5p − 3q)·n_h / r,

in μ_B per atom. The effective spin is m_spin + 7⟨T_z⟩ (L₂,₃) or
m_spin + 6⟨T_z⟩ (M₄,₅) in these units: the dipole term is not separated.
p and q are divided by P_c·cos θ, the degree of circular polarization and
the projection of the magnetization on the beam. m_orb / m_spin^eff needs
neither n_h nor P_c nor θ.

All integrals are taken on the spectra divided by the edge step of the XAS,
so their values compare between areas; the moments use only ratios of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

import numpy as np

from pyathina import xas_edges as xe

SUM_RULES_METADATA_KEY = "pyathina_sum_rules"
SUM_RULES_KIND = "xmcd sum rules"

EDGES = {
    "l23": {
        "label": "L₂,₃ (2p → 3d)",
        "edge_set": "l23",
        "orbital": "2p",
        "shell": "3d",
        "full": 10,
        "orbital_factor": 4.0 / 3.0,
        "spin_factors": (6.0, 4.0),
        "dipole": "7⟨T_z⟩",
    },
    "m45": {
        "label": "M₄,₅ (3d → 4f)",
        "edge_set": "m45",
        "orbital": "3d",
        "shell": "4f",
        "full": 14,
        "orbital_factor": 2.0,
        "spin_factors": (5.0, 3.0),
        "dipole": "6⟨T_z⟩",
    },
}
ATOMIC_NUMBERS = {
    "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29,
    "Ce": 58, "Pr": 59, "Nd": 60, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65,
    "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70,
}
ELEMENTS = {
    "l23": ("Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu"),
    "m45": ("Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb"),
}
# Less than half-filled 4f shells: their spin moment is opposite their
# orbital moment (J = L − S), which is the one along the magnetization.
OPPOSITE_SPIN_ELEMENTS = ("Ce", "Pr", "Nd", "Sm")
# The usual charges of each element's ions.
IONS = {
    "Ti": (3, 4), "V": (3, 4), "Cr": (3,), "Mn": (2, 3, 4), "Fe": (2, 3),
    "Co": (2, 3), "Ni": (2,), "Cu": (2,),
    "Ce": (3, 4), "Pr": (3,), "Nd": (3,), "Sm": (2, 3), "Eu": (2, 3), "Gd": (3,),
    "Tb": (3, 4), "Dy": (3,), "Ho": (3,), "Er": (3,), "Tm": (3,), "Yb": (2, 3),
}
# Holes of the metals from band-structure calculations, as used by Chen et
# al., Phys. Rev. Lett. 75, 152 (1995).
METAL_HOLES = {"Fe": 3.39, "Co": 2.49}
# Copies of the spectra with noise added, for the uncertainty of the results:
# their spread is known to 1/√(2 · runs) of itself, 5 % (40 copies: 11 %, and
# with the same draws each time always off to the same side).
NOISE_RUNS = 200
# The pre-edge a line needs before the first edge (eV), and how far before it
# its region ends: nearer, the tail of the white line tilts the line (tried on
# 2500 made-up Mn and Fe spectra: with less than 12 eV it did more harm than good).
LINE_NEEDS = 12.0
LINE_ENDS = 8.0
# Nearer to the edge than this (eV), the foot of the white line is in the region:
# m_spin came out 8 % off with 3 eV and 20 % with 1 eV, on a flat background.
LINE_KEEPS_OFF = 4.0
# How many times as high as the other one a spectrum may be before the edge for
# the two to share a line: further apart, something else than their light differs.
LINE_HEIGHTS = 3.0
_SUPERSCRIPT = str.maketrans("0123456789+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺")


def superscript(text) -> str:
    return str(text).translate(_SUPERSCRIPT)


def ion_holes(symbol: str, charge: int) -> int | None:
    """Holes in the 3d (or 4f) shell of an ion: 10 − n (or 14 − n)."""
    number = ATOMIC_NUMBERS.get(symbol)
    if number is None:
        return None
    if symbol in ELEMENTS["l23"]:
        electrons = number - 18 - int(charge)
        return 10 - electrons if 0 <= electrons <= 10 else None
    electrons = number - 54 - int(charge)
    return 14 - electrons if 0 <= electrons <= 14 else None


def hole_presets(symbol: str) -> list[tuple[str, float]]:
    """(label, holes) for the menu of n_h: the metal (Fe, Co) and the
    usual ions of ``symbol``."""
    presets = []
    if symbol in METAL_HOLES:
        presets.append((f"{symbol} metal: {METAL_HOLES[symbol]} (Chen et al. 1995)", METAL_HOLES[symbol]))
    shell = "3d" if symbol in ELEMENTS["l23"] else "4f"
    full = 10 if shell == "3d" else 14
    for charge in IONS.get(symbol, ()):
        holes = ion_holes(symbol, charge)
        if not holes:
            # A full shell (Yb²⁺) has no white lines: as the first of the menu
            # it gave every spectrum of Yb moments of 0.
            continue
        electrons = full - holes
        presets.append(
            (f"{symbol}{superscript(f'{charge}+')} ({shell}{superscript(electrons)}): {holes}", float(holes))
        )
    return presets


def edge_guide(symbol: str, edge: str) -> tuple[float, float] | None:
    """(first edge, splitting) of ``symbol`` at ``edge`` ("l23" or "m45"),
    from the XPS table (:func:`xas_edges.edge_lines`)."""
    if edge not in EDGES:
        return None
    return xe.edge_lines(symbol, EDGES[edge]["edge_set"])


# ----------------------------------------------------------------- spectra
def not_missing(x, x2) -> np.ndarray:
    """Which of the energies ``x`` are not missing among the energies ``x2``
    (both ascending). Missing: ``x2`` has a gap there, wider than its steps
    beside it (an image was lost), and no energy that is nearer to this one than
    to the others of ``x``. A straight line across such a gap cuts the top off
    a white line, and the difference passes for dichroism. An energy measured
    twice, or read back a little apart, is one: beside a step of 0 every other
    one was a gap."""
    x, x2 = np.asarray(x, dtype=np.float64), np.asarray(x2, dtype=np.float64)
    middle = 0.5 * (x[1:] + x[:-1])
    low, high = np.append(-np.inf, middle - 1e-9), np.append(middle + 1e-9, np.inf)
    beside = np.searchsorted(x2, high, side="right") > np.searchsorted(x2, low, side="left")
    x2 = x2[np.append(True, np.diff(x2) > 0.1 * (x2[-1] - x2[0]) / max(x2.size - 1, 1))]
    if x2.size < 2:
        return beside
    steps = np.diff(x2)
    around = np.pad(steps, 2, constant_values=np.inf)
    usual = np.min([around[:-4], around[1:-3], around[3:-1], around[4:]], axis=0)
    gap = np.clip(np.searchsorted(x2, x) - 1, 0, steps.size - 1)
    return beside | (steps[gap] <= 1.5 * usual[gap])


def same_energies(x1, x2) -> bool:
    """Whether two spectra have the same energies, layer by layer."""
    # (allclose's own tolerance takes 7 meV at 700 eV for the same energy.)
    return np.shape(x1) == np.shape(x2) and np.allclose(x1, x2, rtol=0.0, atol=1e-9, equal_nan=True)


def common_grid(x1, y1, x2, y2, paired=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both spectra on the x of the first (sorted, finite) where the two
    overlap, without the energies missing in the second (:func:`not_missing`).
    The second is interpolated where it was measured beside the first; an energy
    it has twice counts as the mean of its values, as in the formulas of the
    profiles. ``paired``: the values of both at ``x1`` over the same pixels
    (:func:`moment_maps.paired_means`), which are taken instead."""
    x1 = np.asarray(x1, dtype=np.float64).reshape(-1)
    y1 = np.asarray(y1, dtype=np.float64).reshape(-1)
    x2 = np.asarray(x2, dtype=np.float64).reshape(-1)
    y2 = np.asarray(y2, dtype=np.float64).reshape(-1)
    if x1.shape != y1.shape or x2.shape != y2.shape:
        raise ValueError("Each spectrum needs one value per energy.")
    same = same_energies(x1, x2)
    keep1 = np.isfinite(x1) & np.isfinite(y1)
    if paired is not None:
        y1, at_x1 = (np.asarray(y, dtype=np.float64) for y in paired)
        keep1 &= np.isfinite(y1) & np.isfinite(at_x1)
    if same:
        keep = keep1 & np.isfinite(y2)
        order = np.argsort(x1[keep], kind="stable")
        return x1[keep][order], y1[keep][order], (y2 if paired is None else at_x1)[keep][order]
    keep2 = np.isfinite(x2) & np.isfinite(y2)
    if np.count_nonzero(keep2) < 2:
        raise ValueError("w2 has too few points.")
    xs2, energy_of, times = np.unique(x2[keep2], return_inverse=True, return_counts=True)
    ys2 = np.bincount(energy_of, weights=y2[keep2]) / times
    keep = keep1 & (x1 >= xs2[0] - 1e-9) & (x1 <= xs2[-1] + 1e-9)
    order = np.argsort(x1[keep], kind="stable")
    xs, ys = x1[keep][order], y1[keep][order]
    both = not_missing(xs, xs2)
    xs, ys = xs[both], ys[both]
    if xs.size < 8:
        raise ValueError("w1 and w2 overlap on fewer than eight energies.")
    return xs, ys, np.interp(xs, xs2, ys2) if paired is None else at_x1[keep][order][both]


def as_measured(x, x2, y2) -> tuple[np.ndarray, np.ndarray] | None:
    """The second spectrum at energies of its own (sorted, finite) when
    :func:`common_grid` interpolated it onto ``x``: neighbouring points of
    the interpolated curve share their noise, so the noise is told by this
    one. None when every energy of ``x`` is one of its own."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x2 = np.asarray(x2, dtype=np.float64).reshape(-1)
    y2 = np.asarray(y2, dtype=np.float64).reshape(-1)
    keep = np.isfinite(x2) & np.isfinite(y2)
    order = np.argsort(x2[keep], kind="stable")
    x2, y2 = x2[keep][order], y2[keep][order]
    right = np.clip(np.searchsorted(x2, x), 1, x2.size - 1)
    if np.all(np.minimum(np.abs(x - x2[right - 1]), np.abs(x - x2[right])) <= 1e-9):
        return None
    return x2, y2


def match_to(x, reference, other, steps: xe.EdgeSteps) -> np.ndarray:
    """``other`` scaled and shifted so that its pre- and post-edge levels
    equal those of ``reference`` (different I₀ or gain of the helicities)."""
    ref = xe.levels_from_data(x, reference, steps)
    own = xe.levels_from_data(x, other, steps)
    spread = own[1] - own[0]
    if not np.isfinite(spread) or abs(spread) < 1e-15:
        raise ValueError("w2 has no edge step between the pre- and post-edge points.")
    scale = (ref[1] - ref[0]) / spread
    return ref[0] + scale * (np.asarray(other, dtype=np.float64) - own[0])


def line_weights(x, region) -> np.ndarray:
    """Matrix (2 × energies) giving the height at the middle of ``region``
    and the slope of the straight line through the points inside it."""
    x = np.asarray(x, dtype=np.float64)
    low, high = sorted(float(v) for v in region)
    inside = (x >= low - 1e-9) & (x <= high + 1e-9)
    count = int(np.count_nonzero(inside))
    if count < 3:
        raise ValueError(
            f"The pre-edge region {low:.6g} – {high:.6g} holds {count} energ{'y' if count == 1 else 'ies'}: "
            "a line needs at least three."
        )
    away = x - x[inside].mean()
    weights = np.zeros((2, x.size))
    weights[0, inside] = 1.0 / count
    weights[1, inside] = away[inside] / np.sum(away[inside] ** 2)
    return weights


def line_region(x, steps: xe.EdgeSteps, ev_per_unit: float = 1.0) -> tuple[float, float]:
    """Where a pre-edge line starts out: from the first energy to 8 eV before
    the first edge point, or half-way to it when there is less room."""
    start, edge = float(np.min(x)), float(steps.edges[0])
    return start, edge - min(LINE_ENDS / ev_per_unit, 0.5 * (edge - start))


def without_line(x, first, second, region) -> tuple[np.ndarray, np.ndarray]:
    """Both spectra (energies × anything) less a straight line through their
    points in ``region`` (:func:`shared_line`); NaN where there is none."""
    middle, height1, height2, share = shared_line(x, first, second, region)
    line = 1.0 + np.multiply.outer(np.asarray(x, dtype=np.float64) - middle, share)
    return first - height1 * line, second - height2 * line


def shared_line(x, first, second, region) -> tuple:
    """(the middle of ``region``, the heights of both spectra there, the slope
    of their line as a share of the height). The slope is one share for both:
    with a line each, the tail of the dichroism in the region tilted the XMCD,
    and m_orb came out half too large on clean spectra. NaN where the heights
    do not go together (near 0, a background was taken off already): the share
    of each would be chance."""
    x = np.asarray(x, dtype=np.float64)
    weights = line_weights(x, region)
    used = np.any(weights != 0, axis=0)
    (height1, slope1), (height2, slope2) = (weights[:, used] @ np.asarray(y)[used] for y in (first, second))
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (slope1 + slope2) / (height1 + height2)
        times = height1 / height2
        alike = (times >= 1.0 / LINE_HEIGHTS) & (times <= LINE_HEIGHTS)
    return float(weights[0] @ x), height1, height2, np.where(alike, share, np.nan)


# ---------------------------------------------------------------- analysis
@dataclass
class SumRuleSettings:
    steps: xe.EdgeSteps
    edge: str = "l23"
    element: str = ""
    split: float | None = None  # None: at the minimum between the white lines
    holes: float = 1.0
    polarization: float = 1.0
    angle: float = 0.0
    spin_correction: float = 1.0
    match: bool = True
    swap: bool = False
    # A straight line through this pre-edge region (low, high) is taken off
    # w1 and w2, with one relative slope, before everything else; None: not.
    line: tuple[float, float] | None = None

    def copy(self) -> SumRuleSettings:
        return replace(self, steps=self.steps.copy())


@dataclass
class SumRuleResult:
    x: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    mean: np.ndarray
    background: np.ndarray
    levels: tuple[float, float]
    jump: float
    split: float
    xs: np.ndarray  # the integration grid, pre-edge to post-edge point
    xas: np.ndarray  # (μ+ + μ− − 2·steps) / edge step, on xs
    xmcd: np.ndarray  # (μ+ − μ−) / edge step, on xs
    cumulative_xas: np.ndarray
    cumulative_xmcd: np.ndarray
    p: float
    q: float
    r: float
    moments: dict = field(default_factory=dict)


def helicity_spectra(x, w1, w2, settings: SumRuleSettings) -> tuple[np.ndarray, np.ndarray]:
    """μ+ and μ−: w1 and w2 (less a line through the pre-edge and swapped
    when asked), μ− matched to μ+ at the pre- and post-edge points when asked."""
    first = np.asarray(w1, dtype=np.float64)
    second = np.asarray(w2, dtype=np.float64)
    if settings.line is not None:
        _middle, height1, height2, share = shared_line(x, first, second, settings.line)
        if not np.isfinite(share):
            raise ValueError(
                f"Before the edge, w1 is at {height1:.3g} and w2 at {height2:.3g}: too different for one "
                "line. (Was a background taken off before? Then untick the line.)"
            )
        first, second = without_line(x, first, second, settings.line)
    plus, minus = (second, first) if settings.swap else (first, second)
    if settings.match:
        minus = match_to(x, plus, minus, settings.steps)
    return plus, minus


def _integration_grid(x, values, low: float, high: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """The samples strictly between ``low`` and ``high``, with the ends
    added (interpolated), so the integrals run from point to point."""
    x = np.asarray(x, dtype=np.float64)
    inside = (x > low) & (x < high)
    grid = np.concatenate([[low], x[inside], [high]])
    curves = [
        np.concatenate([[np.interp(low, x, v)], np.asarray(v)[inside], [np.interp(high, x, v)]])
        for v in values
    ]
    return grid, curves


def _running_integral(x, values) -> np.ndarray:
    steps = 0.5 * (values[1:] + values[:-1]) * np.diff(x)
    return np.concatenate([[0.0], np.cumsum(steps)])


def weights_up_to(x: np.ndarray, end: float) -> np.ndarray:
    """What the values at ``x`` count in their integral up to ``end``, along
    straight lines between them: also in the step that ``end`` lies in, of
    which only the part before it counts."""
    widths = np.diff(x)
    share = np.clip((end - x[:-1]) / np.where(widths > 0.0, widths, 1.0), 0.0, 1.0)  # of each step
    weights = np.zeros(x.size)
    weights[:-1] += widths * share * (1.0 - 0.5 * share)
    weights[1:] += widths * 0.5 * share**2
    return weights


def moments(
    p: float,
    q: float,
    r: float,
    *,
    edge: str = "l23",
    holes: float = 1.0,
    polarization: float = 1.0,
    angle: float = 0.0,
    spin_correction: float = 1.0,
) -> dict:
    """m_orb, m_spin^eff (μ_B per atom), their ratio and sum."""
    if edge not in EDGES:
        raise ValueError(f"Unknown edge: {edge!r}")
    projection = float(polarization) * math.cos(math.radians(float(angle)))
    if not np.isfinite(projection) or projection <= 1e-6:
        raise ValueError("P_c·cos θ must be above zero.")
    if not np.isfinite(r) or abs(r) < 1e-15:
        raise ValueError("The XAS integral r is zero: check the edge steps.")
    factors = EDGES[edge]
    p_corrected = float(p) / projection
    q_corrected = float(q) / projection
    orbital = -factors["orbital_factor"] * q_corrected * float(holes) / float(r)
    a, b = factors["spin_factors"]
    spin = -(a * p_corrected - b * q_corrected) * float(holes) / float(r) * float(spin_correction)
    return {
        "orbital": orbital,
        "spin": spin,
        "ratio": orbital / spin if abs(spin) > 1e-15 else float("nan"),
        "total": orbital + spin,
        "projection": projection,
    }


def analyse(x, w1, w2, settings: SumRuleSettings) -> SumRuleResult:
    """The sum rules for w1 and w2 (on the same x) with ``settings``."""
    x = np.asarray(x, dtype=np.float64)
    w1 = np.asarray(w1, dtype=np.float64)
    w2 = np.asarray(w2, dtype=np.float64)
    if x.size > 1 and not np.all(np.diff(x) > 0):
        order = np.argsort(x, kind="stable")
        x, w1, w2 = x[order], w1[order], w2[order]
    if x.size < 8:
        raise ValueError("The spectra need at least eight points.")
    if len(settings.steps.edges) != 2:
        raise ValueError("The sum rules need two edges (L₃ and L₂, or M₅ and M₄).")
    steps = xe.ordered(settings.steps, 0.0)
    if steps.points() != settings.steps.points():
        raise ValueError("The points must be in order: pre-edge, the two edges, post-edge.")
    if steps.pre < x[0] or steps.post > x[-1]:
        raise ValueError("The pre- and post-edge points must lie inside the spectrum.")
    if settings.line is not None and max(settings.line) >= steps.edges[0]:
        raise ValueError("The pre-edge region must end before the first edge point.")
    plus, minus = helicity_spectra(x, w1, w2, settings)
    mean = 0.5 * (plus + minus)
    levels = xe.levels_from_data(x, mean, steps)
    background = xe.edge_step_curve(x, steps, levels)
    jump = float(levels[1] - levels[0])
    if not np.isfinite(jump) or abs(jump) < 1e-15:
        raise ValueError("The XAS has no edge step between the pre- and post-edge points.")
    split = settings.split
    if split is None:
        split = xe.white_line_split(x, mean, steps)
    split = float(np.clip(split, steps.pre, steps.post))
    xs, (sum_curve, difference) = _integration_grid(
        x, [plus + minus - 2.0 * background, plus - minus], steps.pre, steps.post
    )
    xas = sum_curve / jump
    xmcd = difference / jump
    cumulative_xas = _running_integral(xs, xas)
    cumulative_xmcd = _running_integral(xs, xmcd)
    r = float(cumulative_xas[-1])
    q = float(cumulative_xmcd[-1])
    p = float(weights_up_to(xs, split) @ xmcd)
    result = SumRuleResult(
        x=x, plus=plus, minus=minus, mean=mean, background=background,
        levels=(float(levels[0]), float(levels[1])), jump=jump, split=split,
        xs=xs, xas=xas, xmcd=xmcd, cumulative_xas=cumulative_xas,
        cumulative_xmcd=cumulative_xmcd, p=p, q=q, r=r,
    )
    result.moments = moments(
        p, q, r,
        edge=settings.edge,
        holes=settings.holes,
        polarization=settings.polarization,
        angle=settings.angle,
        spin_correction=settings.spin_correction,
    )
    return result


def stability(x, w1, w2, settings: SumRuleSettings, shift: float) -> dict | None:
    """How much m_orb and m_spin^eff change when the post-edge point moves
    by ± ``shift`` (the larger change of the two sides); None when neither
    side can be computed."""
    try:
        base = analyse(x, w1, w2, settings).moments
    except ValueError:
        return None
    changes = []
    for sign in (-1.0, 1.0):
        moved = settings.copy()
        moved.steps.post = float(settings.steps.post) + sign * float(shift)
        if moved.steps.post <= max(moved.steps.edges) or moved.steps.post > float(np.max(x)):
            continue
        try:
            other = analyse(x, w1, w2, moved).moments
        except ValueError:
            continue
        changes.append(
            (abs(other["orbital"] - base["orbital"]), abs(other["spin"] - base["spin"]))
        )
    if not changes:
        return None
    return {
        "shift": float(shift),
        "orbital": max(change[0] for change in changes),
        "spin": max(change[1] for change in changes),
    }


def _robust_deviation(values) -> float:
    """One standard deviation of normal noise from the median absolute
    deviation: the few large values (peaks, edges) hardly count."""
    values = np.asarray(values, dtype=np.float64)
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def _slopes(values) -> np.ndarray:
    """How much a spectrum changes from point to point, its noise smoothed."""
    return np.abs(np.gradient(np.convolve(np.pad(values, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")))


def noise_sigma(y) -> float:
    """The noise of a spectrum (one standard deviation, the points in order
    of energy), from what a Savitzky–Golay smoothing (7 points, cubic)
    leaves in the half where the spectrum changes least, or from the second
    differences when there are fewer than 21 points. (The smoothing does not
    follow a white line over a few points: with coarse or uneven energy steps
    it leaves more than noise there.)"""
    values = np.asarray(y, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 5:
        return 0.0
    window, order = 7, 3
    if values.size < 3 * window:
        second = values[2:] - 2.0 * values[1:-1] + values[:-2]
        return _robust_deviation(second) / math.sqrt(6.0)
    from scipy.signal import savgol_coeffs, savgol_filter

    residual = values - savgol_filter(values, window, order, mode="interp")
    centre = float(savgol_coeffs(window, order)[window // 2])
    core = slice(window // 2, -(window // 2))
    # Among equal values (a part filled with zeros, or cut at a limit) there is
    # no noise to measure: such points tell nothing about that of the others.
    measured = np.ptp(np.lib.stride_tricks.sliding_window_view(values, window), axis=1) > 0.0
    if not measured.any():
        return 0.0
    residual, slope = residual[core][measured], _slopes(values)[core][measured]
    return _robust_deviation(residual[slope <= np.median(slope)]) / math.sqrt(1.0 - centre)


def looks_smoothed(y) -> bool:
    """Whether neighbouring points of a spectrum share their noise: it was
    smoothed, or interpolated onto finer energies. Told by the fourth
    differences where the spectrum changes least (the lines count little
    there): one and the next go against each other (−0.8) for a spectrum as
    measured, much less (−0.3) after a single pass of a binomial smoothing.
    False for a spectrum with hardly any noise."""
    values = np.asarray(y, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 21:
        return False
    fourth = np.diff(values, 4)
    slope = _slopes(values)[2:-2]
    quiet = slope <= np.quantile(slope, 0.35)
    size = 1.4826 * float(np.median(np.abs(fourth[quiet])))
    if size <= 5e-5 * float(np.ptp(values)):
        return False
    # Smaller where it is flattest: the lines themselves (coarse steps, little noise).
    flattest = slope <= np.quantile(slope, 0.175)
    if np.median(np.abs(fourth[flattest])) < 0.4 * np.median(np.abs(fourth[quiet & ~flattest])):
        return False
    fourth = np.clip(fourth, -3.0 * size, 3.0 * size)
    pairs = quiet[1:] & quiet[:-1]
    count = int(np.count_nonzero(pairs))
    if count < 8:
        return False
    alike = float(np.mean((fourth[1:] * fourth[:-1])[pairs]) / np.mean(fourth[quiet] ** 2))
    return alike > max(-0.45, -0.8 + 2.5 / math.sqrt(count))


def _level_weights(x, at: float, half: float) -> np.ndarray:
    """What each energy (ascending) counts in :func:`xas_edges.point_level`."""
    near = np.abs(x - at) <= half + 1e-12
    if np.any(near):
        return near / np.count_nonzero(near)
    right = int(np.clip(np.searchsorted(x, at), 1, x.size - 1))
    share = float(np.clip((at - x[right - 1]) / (x[right] - x[right - 1]), 0.0, 1.0))
    weights = np.zeros(x.size)
    weights[right - 1 : right + 1] = 1.0 - share, share
    return weights


def _weights_as_measured(weights, x, x2) -> np.ndarray:
    """What each energy of ``x2`` counts in a sum with ``weights`` over the
    values interpolated from ``x2`` onto ``x`` (both ascending)."""
    right = np.clip(np.searchsorted(x2, x), 1, x2.size - 1)
    gap = x2[right] - x2[right - 1]
    share = np.clip((x - x2[right - 1]) / np.where(gap > 0, gap, 1.0), 0.0, 1.0)
    own = np.zeros(x2.size)
    np.add.at(own, right - 1, weights * (1.0 - share))
    np.add.at(own, right, weights * share)
    return own


def remarks(
    x, w1, w2, settings: SumRuleSettings, result: SumRuleResult, ev_per_unit: float = 1.0, *, w2_measured=None
) -> list[str]:
    """What stands against the numbers of ``result``, in words (none for
    spectra as they should be): white lines that point against the edge
    step, an edge step lost in its noise, a pre-edge line on too short a
    region, on the foot of the edge or too steep to go on (``ev_per_unit``: eV
    in one unit of x), smoothed spectra. ``w2_measured``: :func:`as_measured`,
    for the noise of a w2 interpolated onto ``x``."""
    said = []
    if result.r <= 0:
        # (Not a step below zero alone: transmitted intensities have one, with
        # dips for lines, and their moments are right.)
        said.append(
            "r is negative: the white lines point against the edge step, so these moments "
            "mean nothing."
            + ("" if settings.line is not None else " Does the light or the background fall over the scan?")
        )
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    own_w2 = w2 if w2_measured is None else w2_measured[1]
    first, second = noise_sigma(w1), noise_sigma(own_w2)
    average = settings.steps.average

    def length(weights) -> float:
        """Of the noise of w2, summed with ``weights`` (energies ascending)."""
        if w2_measured is not None:
            weights = _weights_as_measured(weights, x[order], w2_measured[0])
        return float(np.linalg.norm(weights))

    points = [
        max(1, int(np.count_nonzero(np.abs(x - at) <= settings.steps.average + 1e-12)))
        for at in (settings.steps.pre, settings.steps.post)
    ]
    averaged1 = averaged2 = math.sqrt(1.0 / points[0] + 1.0 / points[1])
    if w2_measured is not None:
        averaged2 = length(
            _level_weights(x[order], settings.steps.post, average) - _level_weights(x[order], settings.steps.pre, average)
        )
    if settings.match:  # both have the edge step of μ+
        error = second * averaged2 if settings.swap else first * averaged1
    else:
        error = 0.5 * math.hypot(first * averaged1, second * averaged2)
    if settings.line is not None:
        x, ys = x[order], [np.asarray(y, dtype=np.float64)[order] for y in (w1, w2)]
        order = slice(None)  # (x is in order now)
        middle, height1, height2, share = shared_line(x, *ys, settings.line)
        # Of the line, carried on to the post-edge point, too.
        level = _level_weights(x, settings.steps.post, average) - _level_weights(x, settings.steps.pre, average)
        slope = float(level @ x) * line_weights(x, settings.line)[1]
        part = float(height1 / (height1 + height2))  # of w1 in the line's slope
        if not settings.match:
            error = 0.5 * math.hypot(first * float(np.linalg.norm(level - slope)), second * length(level - slope))
        elif settings.swap:
            error = math.hypot(
                second * length(level - (1.0 - part) * slope),
                first * (1.0 - part) * float(np.linalg.norm(slope)),
            )
        else:
            error = math.hypot(
                first * float(np.linalg.norm(level - part * slope)),
                second * part * length(slope),
            )
    if abs(result.jump) < 5.0 * error:
        said.append(
            f"The edge step ({result.jump:.3g}) is hardly more than its noise (± {error:.2g}): "
            "the moments are divided by it and mean little."
        )
    if settings.line is not None:
        low, high = min(settings.line), max(settings.line)
        inside = x[(x >= low - 1e-9) & (x <= high + 1e-9)]  # (the region can begin before the scan)
        room, space = ((settings.steps.edges[0] - float(at)) * ev_per_unit for at in (inside[0], inside[-1]))
        if room < LINE_NEEDS - 1e-6:
            said.append(
                f"The pre-edge region starts only {round(min(room, 11.9), 1):g} eV before the edge: too short for a "
                f"line, which needs {LINE_NEEDS:.0f} eV. Take the line off, or start the scan earlier."
            )
        elif space < LINE_KEEPS_OFF - 1e-6:
            said.append(
                f"The pre-edge region ends only {round(min(space, 3.9), 1):g} eV before the edge: the foot of the "
                f"white line tilts the line. End it {LINE_KEEPS_OFF:.0f} eV or more before the edge."
            )
        if abs(share) * max(middle - x[0], x[-1] - middle) > 1.0:
            said.append(
                "The line through the pre-edge changes by more than the spectra are high there: it is "
                "too steep to go on over the scan. (Was a background taken off before?)"
            )
    if looks_smoothed(w1) or looks_smoothed(own_w2):
        said.append("The spectra look smoothed or interpolated: the ± are too small.")
    return said


def noise_uncertainty(
    x, w1, w2, settings: SumRuleSettings, *, runs: int = NOISE_RUNS, seed: int = 0, w2_measured=None
) -> dict | None:
    """How much the noise of the spectra moves the results: the standard
    deviation of the moments and integrals over ``runs`` copies of w1 and
    w2 with noise as large as their own added (the points and the split
    kept; the same draws each time, so the numbers stay put while nothing
    changes). ``w2_measured`` (:func:`as_measured`): the noise of a w2 that
    was interpolated onto ``x`` is told and added at its own energies, and
    interpolated like w2. None when the spectra cannot be analysed."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    first = np.asarray(w1, dtype=np.float64).reshape(-1)
    second = np.asarray(w2, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="stable")
    x, first, second = x[order], first[order], second[order]
    try:
        base = analyse(x, first, second, settings)
    except ValueError:
        return None
    fixed = settings.copy()
    fixed.split = base.split
    own_x2, own_w2 = (x, second) if w2_measured is None else w2_measured
    sigmas = (noise_sigma(first), noise_sigma(own_w2))
    generator = np.random.default_rng(seed)
    names = ("orbital", "spin", "ratio", "total")
    samples: dict[str, list[float]] = {name: [] for name in (*names, "p", "q", "r")}
    for _run in range(max(int(runs), 2)):
        noisy1 = first + generator.normal(0.0, sigmas[0], first.size)
        noise2 = generator.normal(0.0, sigmas[1], own_w2.size)
        noisy2 = second + (noise2 if w2_measured is None else np.interp(x, own_x2, noise2))
        try:
            other = analyse(x, noisy1, noisy2, fixed)
        except ValueError:
            continue
        for name in names:
            samples[name].append(float(other.moments[name]))
        samples["p"].append(other.p)
        samples["q"].append(other.q)
        samples["r"].append(other.r)
    if len(samples["p"]) < 5:
        return None
    spread = {
        name: float(np.nanstd(np.asarray(values), ddof=1)) for name, values in samples.items()
    }
    spread["sigma"] = [float(sigmas[0]), float(sigmas[1])]
    spread["runs"] = len(samples["p"])
    return spread


# ----------------------------------------------------------------- records
def settings_record(settings: SumRuleSettings) -> dict:
    return {
        "edge": settings.edge,
        "element": settings.element,
        "steps": xe.to_record(settings.steps),
        "split": None if settings.split is None else float(settings.split),
        "holes": float(settings.holes),
        "polarization": float(settings.polarization),
        "angle_deg": float(settings.angle),
        "spin_correction": float(settings.spin_correction),
        "match_w2_to_w1": bool(settings.match),
        "swap_w1_w2": bool(settings.swap),
        **({"pre_edge_line": [float(v) for v in settings.line]} if settings.line else {}),
    }


def settings_from_record(record) -> SumRuleSettings | None:
    if not isinstance(record, dict):
        return None
    steps = xe.from_record(record.get("steps"))
    if steps is None:
        return None
    edge = str(record.get("edge", "l23"))
    split = record.get("split")
    try:
        return SumRuleSettings(
            steps=steps,
            edge=edge if edge in EDGES else "l23",
            element=str(record.get("element", "")),
            split=None if split is None else float(split),
            holes=float(record.get("holes", 1.0)),
            polarization=float(record.get("polarization", 1.0)),
            angle=float(record.get("angle_deg", 0.0)),
            spin_correction=float(record.get("spin_correction", 1.0)),
            match=bool(record.get("match_w2_to_w1", True)),
            swap=bool(record.get("swap_w1_w2", False)),
            line=tuple(float(v) for v in record["pre_edge_line"]) if record.get("pre_edge_line") else None,
        )
    except (TypeError, ValueError):
        return None


def result_record(
    settings: SumRuleSettings,
    result: SumRuleResult,
    *,
    sources: dict | None = None,
    stable: dict | None = None,
    uncertainty: dict | None = None,
    said: list[str] | None = None,
) -> dict:
    """How the moments were found, for the saved curves (``said``: the
    :func:`remarks`)."""
    used = settings_record(settings)
    # The steps through the levels they were drawn with.
    used["steps"]["levels"] = [float(v) for v in result.levels]
    record = {
        "kind": SUM_RULES_KIND,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": used,
        "integrals": {
            "p": result.p,
            "q": result.q,
            "r": result.r,
            "split": result.split,
            "edge_step": result.jump,
            "levels": [float(v) for v in result.levels],
            "note": "integrals of the spectra divided by the edge step of the XAS",
        },
        "moments_mu_b_per_atom": {
            "orbital": result.moments["orbital"],
            "spin_effective": result.moments["spin"],
            "ratio_orbital_to_spin": result.moments["ratio"],
            "total": result.moments["total"],
        },
        "formulas": formulas_text(settings.edge),
    }
    if sources:
        record["sources"] = dict(sources)
    if stable:
        record["post_edge_shift_change"] = dict(stable)
    if uncertainty:
        record["noise_uncertainty"] = {
            "orbital": uncertainty["orbital"],
            "spin_effective": uncertainty["spin"],
            "ratio_orbital_to_spin": uncertainty["ratio"],
            "total": uncertainty["total"],
            "p": uncertainty["p"],
            "q": uncertainty["q"],
            "r": uncertainty["r"],
            "noise_sigma_w1_w2": list(uncertainty["sigma"]),
            "runs": uncertainty["runs"],
            "note": "standard deviation over copies of the spectra with their own noise added; "
            "point-to-point noise only: slow changes of the light are not in it",
        }
    if said:
        record["remarks"] = list(said)
    return record


def formulas_text(edge: str) -> str:
    if edge == "m45":
        return (
            "m_orb = -2 q n_h / r; m_spin_eff = -(5 p - 3 q) n_h / r; "
            "p and q divided by P_c cos(theta); spin_eff = m_spin + 6<T_z>"
        )
    return (
        "m_orb = -4 q n_h / (3 r); m_spin_eff = -(6 p - 4 q) n_h / r; "
        "p and q divided by P_c cos(theta); spin_eff = m_spin + 7<T_z>"
    )
