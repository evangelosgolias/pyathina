"""Peak fitting of 1D spectra: XPS core levels and XAS (NEXAFS) edges.

A model is a background plus components. A component is a line shape
(Gaussian, Lorentzian, Voigt or Doniach–Šunjić) or, for absorption edges, a
step (arctan or erf). A component can be a **doublet**: the same shape again
at position + ΔE with R times the height (with the same widths that is R
times the area), as for spin–orbit partners such as Au 4f7/2 and 4f5/2.

Each parameter can be fixed. A component can take its widths (and
asymmetry) from another one ("widths from"), so chemical states share one
width. The fit is a bounded least-squares fit (``scipy.optimize.
least_squares``, trust-region reflective); the errors of the parameters come
from the Jacobian at the minimum: √diag((JᵀJ)⁻¹)·s, with s the residual
standard error (:func:`covariance_of`), or from the residual at each point
where that gives more (:func:`uneven_covariance_of`, from 40 points on).

Backgrounds:

* ``none``, ``constant`` and ``linear``: fitted with the peaks; a line is
  offset + slope·(x − x_left), x_left the low end of the fit range;
* ``shirley``: fitted with the peaks (an "active" Shirley): offset + k ×
  the integral of the peaks from the side where the background is low
  (low binding energy, or high kinetic energy);
* ``shirley_data`` and ``tougaard_data``: from the data
  (:mod:`pyathina.xps_background`), fixed during the fit;
* ``edge_steps``: the edge steps of an absorption spectrum through points
  (:mod:`pyathina.xas_edges`): the pre-edge point, one point per edge (L₃
  and L₂, M₅ and M₄, or one for a K edge, on the inflection points) and the
  post-edge point. The steps pass through the levels of the data at the
  pre- and post-edge points and stay fixed during the fit.

On a binding-energy axis the Shirley background and the Doniach–Šunjić tail
grow toward high x; on a kinetic or photon-energy axis toward low x.

XAS spectra can first be normalised (:func:`normalize_xas`): a line (or a
flat level) through the pre-edge region, a line through the post-edge region, E0 at the
steepest rise, and (μ − pre)/(post(E0) − pre(E0)): 0 before the edge, 1
after it.
"""

from __future__ import annotations

import math
import uuid
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from scipy.special import erf, voigt_profile

from pyathina import xas_edges as xe
from pyathina.models import fit_unit, is_flat, within
from pyathina.sum_rules import noise_sigma

PEAK_FIT_METADATA_KEY = "pyathina_peak_fit"
FIT_KIND = "peak fit"

PEAK_SHAPES = ("voigt", "gaussian", "lorentzian", "doniach_sunjic")
STEP_SHAPES = ("step_arctan", "step_erf")
SHAPES = PEAK_SHAPES + STEP_SHAPES
SHAPE_LABELS = {
    "voigt": "Voigt",
    "gaussian": "Gaussian",
    "lorentzian": "Lorentzian",
    "doniach_sunjic": "Doniach–Šunjić",
    "step_arctan": "Step (arctan)",
    "step_erf": "Step (erf)",
}
SHAPE_PARAMETERS = {
    "voigt": ("position", "height", "fwhm_g", "fwhm_l"),
    "gaussian": ("position", "height", "fwhm_g"),
    "lorentzian": ("position", "height", "fwhm_l"),
    "doniach_sunjic": ("position", "height", "fwhm_g", "fwhm_l", "asymmetry"),
    "step_arctan": ("position", "height", "fwhm_l"),
    "step_erf": ("position", "height", "fwhm_g"),
}
DOUBLET_PARAMETERS = ("splitting", "ratio")
WIDTH_PARAMETERS = ("fwhm_g", "fwhm_l", "asymmetry")
PARAMETER_LABELS = {
    "position": "Position",
    "height": "Height",
    "fwhm_g": "FWHM G",
    "fwhm_l": "FWHM L",
    "asymmetry": "Asymmetry",
    "splitting": "ΔE",
    "ratio": "Ratio",
}
BACKGROUNDS = (
    "shirley", "linear", "constant", "none", "shirley_data", "tougaard_data", "edge_steps",
)
BACKGROUND_LABELS = {
    "shirley": "Shirley",
    "linear": "Linear",
    "constant": "Constant",
    "none": "None",
    "shirley_data": "Shirley (data)",
    "tougaard_data": "Tougaard (data)",
    "edge_steps": "Edge steps (points)",
}
BACKGROUND_PARAMETERS = {
    "shirley": ("offset", "shirley"),
    "linear": ("offset", "slope"),
    "constant": ("offset",),
    "none": (),
    "shirley_data": (),
    "tougaard_data": (),
    "edge_steps": (),
}
DATA_BACKGROUNDS = {"shirley_data": "shirley", "tougaard_data": "tougaard"}
# What the model is a straight line in, with all else kept.
LINEAR_PARAMETERS = ("height", "ratio", "offset", "slope", "shirley")
# Okabe–Ito first: they stay apart for color-blind eyes.
COMPONENT_COLORS = (
    "#e69f00", "#56b4e9", "#009e73", "#cc79a7",
    "#0072b2", "#d55e00", "#b8a000", "#7f7f7f",
)
# Partner intensity of a spin–orbit doublet: l/(l + 1).
ORBITAL_RATIOS = {"p": 0.5, "d": 2.0 / 3.0, "f": 0.75}
SIGMA_PER_FWHM = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_TINY = 1e-12
# Points from which the errors take each residual where it is.
UNEVEN_FROM = 40


def parameter_label(shape: str, name: str) -> str:
    """The name shown for a parameter: a step's width is its "Width"."""
    if shape in STEP_SHAPES and name in ("fwhm_g", "fwhm_l"):
        return "Width"
    return PARAMETER_LABELS.get(name, name)


# ------------------------------------------------------------ line shapes
def gaussian(x, position: float, height: float, fwhm: float) -> np.ndarray:
    width = max(abs(float(fwhm)), _TINY)
    return height * np.exp(-4.0 * math.log(2.0) * ((np.asarray(x) - position) / width) ** 2)


def lorentzian(x, position: float, height: float, fwhm: float) -> np.ndarray:
    width = max(abs(float(fwhm)), _TINY)
    return height / (1.0 + 4.0 * ((np.asarray(x) - position) / width) ** 2)


def voigt(x, position: float, height: float, fwhm_g: float, fwhm_l: float) -> np.ndarray:
    """A Voigt line (Gaussian ⊗ Lorentzian) of the given height."""
    sigma = max(float(fwhm_g), 0.0) * SIGMA_PER_FWHM
    gamma = max(float(fwhm_l), 0.0) / 2.0
    if gamma <= _TINY:
        return gaussian(x, position, height, fwhm_g)
    if sigma <= _TINY:
        return lorentzian(x, position, height, fwhm_l)
    values = voigt_profile(np.asarray(x, dtype=np.float64) - position, sigma, gamma)
    return height * values / voigt_profile(0.0, sigma, gamma)


def doniach_sunjic(
    x,
    position: float,
    height: float,
    fwhm_g: float,
    fwhm_l: float,
    asymmetry: float,
    *,
    tail_to_high_x: bool = True,
) -> np.ndarray:
    """The Doniach–Šunjić line of metals, broadened by a Gaussian.

    Its lifetime width is ``fwhm_l`` and its asymmetry α (0: a Lorentzian);
    the tail lies toward high x with ``tail_to_high_x`` (binding energy).
    ``height`` is the maximum of the broadened line. The broadening is a
    convolution on an even grid through the position.
    """
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.full(x.shape, np.nan)
    alpha = min(max(float(asymmetry), 0.0), 0.95)
    gamma = max(float(fwhm_l) / 2.0, 1e-9)
    sigma = max(float(fwhm_g), 0.0) * SIGMA_PER_FWHM
    # The line is the real part of e^(iπα/2) (γ − i·offset)^(α−1).
    offset = (float(position) - x) if tail_to_high_x else (x - float(position))
    turn = math.pi * alpha / 2.0
    if sigma <= 1e-9:
        def line_at(angle, distance):
            return np.cos(turn + (1.0 - alpha) * angle) * (distance / gamma) ** (alpha - 1.0)

        top_angle = -turn / (2.0 - alpha)  # where its slope is 0
        top = line_at(top_angle, gamma / math.cos(top_angle))
        return height * line_at(np.arctan(offset / gamma), np.hypot(gamma, offset)) / top
    margin = 2.0 * sigma + 8.0 * gamma  # holds the maximum, wherever x lies
    low = min(float(np.nanmin(offset[np.isfinite(x)])), 0.0) - margin
    high = max(float(np.nanmax(offset[np.isfinite(x)])), 0.0) + margin
    step = max(sigma / 12.0, gamma / 48.0, (high - low) / 20000.0)
    # The kernel to 6 σ, its length rounded: 6 σ / step is most often a whole
    # number, which the last digit must not make one point longer (the line
    # jumped, and the derivatives of the fit were wrong).
    half = max(1, round(6.0 * sigma / step))
    kernel = np.exp(-0.5 * ((step * np.arange(-half, half + 1)) / sigma) ** 2)
    first, last = math.floor(low / step) - 2, math.ceil(high / step) + 2
    cells = np.arange(first - half - 1, last + half + 2)
    # (At most 145 · 20 300 products: never the seconds of a wide Gaussian on a fine grid.)
    line = np.convolve(_sharp_line_on_grid(cells, step, gamma, alpha), kernel / kernel.sum(), mode="same")
    line = line[half + 1 : -half - 1]
    top = int(np.argmax(line))
    peak = float(line[top])
    if not np.isfinite(peak) or peak <= 0:
        return np.zeros(x.shape)
    if 0 < top < line.size - 1:
        # The maximum lies between grid points: that of the parabola through
        # the three highest (the highest point alone left the line up to
        # 0.1 % above ``height``).
        before, after = float(line[top - 1]), float(line[top + 1])
        curvature = before - 2.0 * peak + after
        if curvature < 0.0:
            peak -= (after - before) ** 2 / (8.0 * curvature)
    return height * _from_even_grid(offset, step * first, step, line / peak)


def _sharp_line_on_grid(cells: np.ndarray, step: float, gamma: float, alpha: float) -> np.ndarray:
    """The line e^(iπα/2) (γ − i·offset)^(α−1) (its real part) as weights at
    the offsets ``step · cells``, for a convolution with a curve that is
    smooth over a step. From the known integral of the line over each step,
    with its first and second moment there: a line much sharper than a step,
    taken at the points alone, came out of any size."""
    phase = 1j * np.exp(0.5j * math.pi * alpha)

    def between(edges, order: int) -> np.ndarray:
        """∫ (γ − i·offset)^(α−1+order) from each edge to the next."""
        power = np.log(np.hypot(gamma, edges)) - 1j * np.arctan2(edges, gamma)
        if alpha + order > 0.0:
            power = np.expm1((alpha + order) * power) / (alpha + order)
        return np.diff(phase * power)

    whole = np.real(between(step * (np.append(cells, cells[-1] + 1) - 0.5), 0))
    # Far from the top the line is even over a step; near it, as it is.
    first = np.gradient(whole) * step / 12.0
    second = whole * step**2 / 12.0
    near = np.flatnonzero(np.abs(cells) <= 16)
    edges = step * (np.append(cells[near], cells[near[-1]] + 1) - 0.5)
    middle = gamma - 1j * step * cells[near]
    parts = [between(edges, order) for order in range(3)]
    first[near] = np.real(1j * (parts[1] - middle * parts[0]))
    second[near] = -np.real(parts[2] - 2.0 * middle * parts[1] + middle**2 * parts[0])
    whole[1:-1] += (
        (second[2:] - 2.0 * second[1:-1] + second[:-2]) / step - (first[2:] - first[:-2])
    ) / (2.0 * step)
    return whole / step


def _from_even_grid(x: np.ndarray, low: float, step: float, values: np.ndarray) -> np.ndarray:
    """``values`` (at ``low + step·k``) at ``x``, by the cubic through the
    four grid points around each x (straight lines between them left a
    sharp line up to 0.1 % of its height off at its top)."""
    result = np.full(x.shape, np.nan)
    finite = np.isfinite(x)
    if values.size < 4:
        result[finite] = np.interp(x[finite], low + step * np.arange(values.size), values)
        return result
    position = (x[finite] - low) / step
    index = np.clip(np.floor(position).astype(np.int64), 1, values.size - 3)
    t = np.clip(position - index, -1.0, 2.0)
    result[finite] = (
        -t * (t - 1.0) * (t - 2.0) / 6.0 * values[index - 1]
        + (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0 * values[index]
        - (t + 1.0) * t * (t - 2.0) / 2.0 * values[index + 1]
        + (t + 1.0) * t * (t - 1.0) / 6.0 * values[index + 2]
    )
    return result


def step_arctan(x, position: float, height: float, fwhm: float) -> np.ndarray:
    """An edge step whose slope is a Lorentzian of FWHM ``fwhm``."""
    width = max(abs(float(fwhm)), _TINY)
    return height * (0.5 + np.arctan(2.0 * (np.asarray(x) - position) / width) / math.pi)


def step_erf(x, position: float, height: float, fwhm: float) -> np.ndarray:
    """An edge step whose slope is a Gaussian of FWHM ``fwhm``."""
    sigma = max(abs(float(fwhm)), _TINY) * SIGMA_PER_FWHM
    return height * 0.5 * (1.0 + erf((np.asarray(x) - position) / (sigma * math.sqrt(2.0))))


def line_curve(
    shape: str,
    x,
    *,
    position: float,
    height: float,
    fwhm_g: float = 1.0,
    fwhm_l: float = 0.0,
    asymmetry: float = 0.0,
    tail_to_high_x: bool = True,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if shape == "voigt":
        return voigt(x, position, height, fwhm_g, fwhm_l)
    if shape == "gaussian":
        return gaussian(x, position, height, fwhm_g)
    if shape == "lorentzian":
        return lorentzian(x, position, height, fwhm_l)
    if shape == "doniach_sunjic":
        return doniach_sunjic(
            x, position, height, fwhm_g, fwhm_l, asymmetry, tail_to_high_x=tail_to_high_x
        )
    if shape == "step_arctan":
        return step_arctan(x, position, height, fwhm_l)
    if shape == "step_erf":
        return step_erf(x, position, height, fwhm_g)
    raise ValueError(f"Unknown line shape: {shape}")


# ------------------------------------------------------------------ model
@dataclass
class Parameter:
    value: float
    fixed: bool = False
    # None: fixed or not fitted; NaN: fitted, but not determined by the data.
    error: float | None = None
    # The same with one scatter for all points (plain least squares), where
    # ``error`` is larger.
    even_error: float | None = None


def _parameter(value: float, fixed: bool = False):
    return field(default_factory=lambda: Parameter(float(value), fixed))


@dataclass
class Component:
    name: str = "C1"
    shape: str = "voigt"
    position: Parameter = _parameter(0.0)
    height: Parameter = _parameter(1.0)
    fwhm_g: Parameter = _parameter(1.0)
    fwhm_l: Parameter = _parameter(0.2)
    asymmetry: Parameter = _parameter(0.1)
    doublet: bool = False
    partner: str = ""
    splitting: Parameter = _parameter(1.0, True)
    ratio: Parameter = _parameter(0.5, True)
    widths_from: str = ""
    color: str = ""
    uid: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    partner_error: float | None = None  # of the partner's position

    def parameter_names(self) -> tuple[str, ...]:
        names = SHAPE_PARAMETERS[self.shape]
        return names + DOUBLET_PARAMETERS if self.doublet else names

    @property
    def is_step(self) -> bool:
        return self.shape in STEP_SHAPES

    def partner_name(self) -> str:
        return self.partner.strip() or f"{self.name} (2)"


@dataclass
class FitModel:
    components: list[Component] = field(default_factory=list)
    background: str = "shirley"
    offset: Parameter = _parameter(0.0)
    slope: Parameter = _parameter(0.0)
    shirley: Parameter = _parameter(0.0)
    binding_energy: bool = True
    fit_range: tuple[float, float] | None = None
    # Where a linear background has its offset (the low end of the data);
    # None: the low end of the fit range.
    x_reference: float | None = None
    # The points of the edge-steps background (with the levels of the data
    # at the pre- and post-edge points); None until they are placed.
    edge_steps: xe.EdgeSteps | None = None
    ev_per_unit: float = 1.0  # eV in one unit of x: 1000 on an axis in keV
    # The points at each end of the fit range whose mean a background from
    # the data starts and ends at.
    end_points: int = 3

    def find(self, uid: str) -> Component | None:
        return next((c for c in self.components if c.uid == uid), None)

    def copy(self) -> FitModel:
        return deepcopy(self)


def _width_sources(model: FitModel, component: Component) -> list[Component]:
    """The components ``component`` takes its widths from, one after the
    other (following a chain, stopping at a loop)."""
    seen = {component.uid}
    sources: list[Component] = []
    current = component
    while current.widths_from:
        current = model.find(current.widths_from)
        if current is None or current.uid in seen:
            break
        seen.add(current.uid)
        sources.append(current)
    return sources


def width_source(model: FitModel, component: Component) -> Component:
    """The component whose widths ``component`` uses: itself, or the last
    one it takes them from."""
    return [component, *_width_sources(model, component)][-1]


def takes_widths_from(model: FitModel, component: Component, source: Component) -> bool:
    """Whether ``component`` takes its widths from ``source``, directly or
    through others."""
    return any(each is source for each in _width_sources(model, component))


def owner(model: FitModel, component: Component, name: str) -> Component:
    """The component that holds ``name`` for ``component``: for a width, the
    last one it takes its widths from whose shape has it. One that none of
    them has is its own (a Voigt line with the widths of a Gaussian has its
    own FWHM L: the Gaussian's, which no card shows, was fitted for it)."""
    holder = component
    if name in WIDTH_PARAMETERS:
        for source in _width_sources(model, component):
            if name in SHAPE_PARAMETERS[source.shape]:
                holder = source
    return holder


def value(model: FitModel, component: Component, name: str) -> float:
    return float(getattr(owner(model, component, name), name).value)


def component_lines(
    model: FitModel, component: Component, x, *, curve=line_curve
) -> list[tuple[str, np.ndarray]]:
    """The line of ``component`` (and of its doublet partner) at ``x``,
    without background. ``curve``: what calculates it (:func:`line_curve`)."""
    shape_values = {
        name: value(model, component, name)
        for name in ("position", "height", "fwhm_g", "fwhm_l", "asymmetry")
    }
    lines = [
        (
            component.name,
            curve(component.shape, x, tail_to_high_x=model.binding_energy, **shape_values),
        )
    ]
    if component.doublet:
        partner = dict(shape_values)
        partner["position"] += value(model, component, "splitting")
        partner["height"] *= value(model, component, "ratio")
        lines.append(
            (
                component.partner_name(),
                curve(component.shape, x, tail_to_high_x=model.binding_energy, **partner),
            )
        )
    return lines


def cumulative_integral(x, values, *, from_low_x: bool) -> np.ndarray:
    """∫ values dx from the low end of x (or from the high end down)."""
    x = np.asarray(x, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return np.zeros(x.shape)
    order = np.argsort(x, kind="stable")
    xs, vs = x[order], values[order]
    running = np.concatenate([[0.0], np.cumsum(0.5 * (vs[1:] + vs[:-1]) * np.diff(xs))])
    if not from_low_x:
        running = running[-1] - running
    result = np.empty_like(running)
    result[order] = running
    return result


def trapezoid(x, values) -> float:
    x = np.asarray(x, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return 0.0
    order = np.argsort(x, kind="stable")
    xs, vs = x[order], values[order]
    return float(np.sum(0.5 * (vs[1:] + vs[:-1]) * np.diff(xs)))


def _x_left(model: FitModel, x) -> float:
    if model.x_reference is not None:
        return float(model.x_reference)
    if model.fit_range is not None:
        return float(min(model.fit_range))
    finite = np.asarray(x, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.min()) if finite.size else 0.0


@dataclass
class Evaluation:
    x: np.ndarray
    total: np.ndarray
    background: np.ndarray
    # (label, color, curve without background, component uid, is partner)
    lines: list[tuple[str, str, np.ndarray, str, bool]]


def integral_energies(model: FitModel, x) -> np.ndarray:
    """The energies over which the peaks are integrated for the model at ``x``:
    ``x`` itself, and for a Shirley background that is fitted with the peaks
    after them the ends of the fit range and those that a gap in ``x`` leaves
    out, in the steps of the rest. (The peaks are known there. From the values
    at ``x`` alone, a line in a gap had no area, and k came out seven times
    too large.)"""
    if model.background != "shirley":
        return x
    energies, _same = xe._sorted(x, x)
    if energies.size < 2:
        return x
    ends = [energies[0], energies[-1]] if model.fit_range is None else model.fit_range
    nodes = np.unique(np.r_[energies, [float(end) for end in ends]])
    step = max(float(np.median(np.diff(energies))), float(np.ptp(nodes)) / 4000.0)
    parts = np.rint(np.diff(nodes) / step)
    wide = np.flatnonzero(parts > 1)
    between = [np.linspace(nodes[at], nodes[at + 1], int(parts[at]) + 1)[1:-1] for at in wide]
    return np.concatenate([x, np.setdiff1d(nodes, energies), *between])


def evaluate(model: FitModel, x, data_background=None, *, curve=line_curve, at=None) -> Evaluation:
    """The model at ``x``: background, each line and the total (``curve``:
    see :func:`component_lines`; ``at``: the :func:`integral_energies`, when
    a fit has them already)."""
    x = np.asarray(x, dtype=np.float64)
    at = integral_energies(model, x) if at is None else at
    lines = []
    peaks = np.zeros(at.shape)
    steps = np.zeros(x.shape)
    for index, component in enumerate(model.components):
        color = component.color or COMPONENT_COLORS[index % len(COMPONENT_COLORS)]
        for line_index, (label, line) in enumerate(component_lines(model, component, at, curve=curve)):
            lines.append((label, color, line[:x.size], component.uid, line_index == 1))
            if component.is_step:
                steps = steps + line[:x.size]
            else:
                peaks = peaks + line
    background = background_curve(model, at, peaks, data_background)[:x.size]
    return Evaluation(x, background + peaks[:x.size] + steps, background, lines)


def background_curve(model: FitModel, x, peaks=None, data_background=None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    kind = model.background
    if kind == "constant":
        return np.full(x.shape, float(model.offset.value))
    if kind == "linear":
        return float(model.offset.value) + float(model.slope.value) * (x - _x_left(model, x))
    if kind == "shirley":
        peaks = np.zeros(x.shape) if peaks is None else peaks
        return float(model.offset.value) + float(model.shirley.value) * cumulative_integral(
            x, peaks, from_low_x=model.binding_energy
        )
    if kind in DATA_BACKGROUNDS:
        if data_background is None:
            return np.zeros(x.shape)
        values = np.asarray(data_background, dtype=np.float64)
        return values if values.shape == x.shape else np.zeros(x.shape)
    if kind == "edge_steps":
        steps = model.edge_steps
        if steps is None or steps.levels is None:
            return np.zeros(x.shape)
        try:
            return xe.edge_step_curve(x, steps)
        except ValueError:
            return np.zeros(x.shape)
    return np.zeros(x.shape)


def data_background(model: FitModel, x, y) -> np.ndarray | None:
    """The Shirley or Tougaard background of the data in the fit range, for
    the backgrounds that come from the data; None for the others."""
    return data_background_details(model, x, y)[0]


def data_background_details(model: FitModel, x, y) -> tuple[np.ndarray | None, dict]:
    """:func:`data_background`, and how it was found: the details of
    :func:`xps_background.xps_background`, with ``end_error``, the error of
    its two ends, each the mean of ``model.end_points`` points,
    ``moved_by_ends``, what the readings of each end do to it
    (:func:`xps_background.moved_by_its_ends`), and ``shares_of_error``, the
    error of their mean in ``end_error`` (1, unless the ends overlap)."""
    method = DATA_BACKGROUNDS.get(model.background)
    if method is None:
        return None, {}
    from pyathina.xps_background import end_blocks, moved_by_its_ends, xps_background

    background, details = xps_background(
        x,
        y,
        method=method,
        bounds=model.fit_range,
        edge_points=max(1, int(model.end_points)),
        integrate_to_high_x=not model.binding_energy,
        ev_per_unit=model.ev_per_unit,
    )
    energies, values = xe._sorted(x, y)  # as the background takes them
    points = max(1, min(int(model.end_points), energies.size))
    details["end_error"] = noise_sigma(values) / math.sqrt(points)
    if np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
        details["moved_by_ends"] = moved_by_its_ends(x, y, background, details, ev_per_unit=model.ev_per_unit)
        details["shares_of_error"] = [math.sqrt(points / np.sum(block)) for block in end_blocks(energies.size, points)]
    return np.asarray(background, dtype=np.float64), details


def area_shares(x) -> np.ndarray:
    """What each point adds to the area over ``x``, in any order of ``x``."""
    order = np.argsort(x, kind="stable")
    gaps = np.diff(np.asarray(x, dtype=np.float64)[order])
    shares = np.empty(order.size)
    shares[order] = 0.5 * (np.append(gaps, 0.0) + np.append(0.0, gaps))
    return shares


def area_response(x, jacobian, peaks) -> np.ndarray:
    """How much the area of the peaks that a fit finds changes with the
    background at each point of ``x``. ``jacobian``: what each free value
    changes at ``x``; ``peaks``: which of them belong to a peak, not to a step.
    (Through the curve of the peaks, not through their values: where the data
    do not tell two of these apart, their sum is still known.)"""
    return area_shares(x) @ jacobian[:, peaks] @ np.linalg.pinv(jacobian)[peaks]


def area_uncertainty(details, felt, area) -> float:
    """The share of the ``area`` of the lines that is uncertain because the
    ends of a background from the data hang on noise (its ``details``, from
    :func:`data_background_details`). ``felt``: how much a change of the
    background at each point changes the area that the fit finds. (Both of the
    peaks alone, over the same points. A step has no area: with the steps in
    it, the area was so large that no peak on them was uncertain.)"""
    error = float(details["end_error"]) * math.hypot(*(
        share * float(felt @ moved) for share, moved in zip(details["shares_of_error"], details["moved_by_ends"])
    ))
    return error / area if area > 0.0 else (math.inf if error > 0.0 else 0.0)


def background_unsure(details: dict) -> bool:
    """Whether a background from the data (its ``details``) cannot be
    trusted: the iteration did not converge, no scale brings it to its end, or
    the noise of the ends changes the areas by more than a tenth."""
    found = details.get("converged", True) and details.get("scaled", True)
    return not found or details.get("area_uncertainty", 0.0) > 0.1


# -------------------------------------------------------------------- fit
@dataclass
class FitResult:
    model: FitModel
    x: np.ndarray
    y: np.ndarray
    evaluation: Evaluation
    residuals: np.ndarray
    points: int
    free_parameters: int
    rse: float
    r_squared: float
    evaluations: int
    success: bool
    message: str
    data_background: np.ndarray | None = None
    background_details: dict = field(default_factory=dict)
    uneven_errors: bool = False  # the errors count the noise at each point
    on_single_points: bool = False  # and hang on a point that does not show it

    def errors_text(self) -> str:
        """What the ± of this fit are."""
        if not self.free_parameters:
            return ""
        if self.uneven_errors:
            return "± = one standard deviation, from the noise at each point."
        return "± = one standard deviation, for equal noise at all points."

    def remarks(self) -> list[str]:
        """What stands against the numbers of this fit, in words."""
        said = []
        if not self.background_details.get("converged", True):
            said.append(
                "The Shirley background of the data did not converge (a weak line, noisy ends): "
                "choose Shirley, which is fitted with the peaks."
            )
        elif not self.background_details.get("scaled", True):
            said.append(
                "The Tougaard background of the data cannot be brought to its other end, and is flat here: "
                "choose Shirley, which is fitted with the peaks."
            )
        elif background_unsure(self.background_details):
            share = self.background_details["area_uncertainty"]
            size = f"about ± {100.0 * share:.0f} %" if share < 1.0 else "more than their size"
            said.append(
                f"The areas are uncertain by {size} from the noise at the ends of the "
                "background: choose Shirley, which is fitted with the peaks."
            )
        ends, held = int(self.model.end_points), xe._sorted(self.x, self.y)[0].size
        if self.data_background is not None and ends > 3 and 2 * ends > held:
            said.append(
                f"Edge average takes {ends} points at each end, and the fit range holds {held}: "
                "the background runs through the lines."
            )
        # (Before the next line: a strong line on one point leaves no residual.)
        if self.on_single_points and self.rse > 1e-8 * float(np.ptp(self.y)):
            said.append(ON_SINGLE_POINTS)
        if self.rse <= 1e-4 * float(np.ptp(self.y)):
            return said  # no noise to speak of (a calculated spectrum)
        if self.free_parameters or residuals_alike(self.x, self.residuals):
            height = np.abs(self.evaluation.total - self.evaluation.background)
            said += filter(None, [doubt_of_errors(self.x, self.residuals, height)])
        return said


ON_SINGLE_POINTS = (
    "Some values hang on a single point (a line narrower than two steps, or at the edge of the range?), "
    "and one point does not show its noise: some ± can be many times too small."
)


def doubt_of_errors(x, residuals, height, *, larger: str = "on the lines than beside them") -> str:
    """Why the errors of a fit are too small, as its residuals tell, in words;
    "" when nothing says so. ``height``: how high the lines (the step of a
    Fermi edge) stand at each point; ``larger``: where the scatter would be."""
    if residuals_alike(x, residuals):
        return (
            "Neighbouring residuals are alike (smoothed data, or something missing in the "
            "model): the ± are too small."
        )
    if len(residuals) < UNEVEN_FROM and _scatter_on_lines(height, residuals):
        return (
            f"The scatter is larger {larger}: some ± are too small. "
            f"(From {UNEVEN_FROM} points on they take it into account.)"
        )
    return ""


def _scatter_on_lines(height, residuals) -> bool:
    """Whether the residuals are clearly larger on the lines than beside
    them (four times the variance: more than chance gives)."""
    on = height > 0.3 * np.max(height)
    beside = height < 0.05 * np.max(height)
    if np.count_nonzero(on) < 5 or np.count_nonzero(beside) < 5:
        return False
    squares = np.asarray(residuals, dtype=np.float64) ** 2
    return float(np.mean(squares[on])) > 4.0 * float(np.mean(squares[beside]))


def residuals_alike(x, residuals) -> bool:
    """Whether one residual tells the next (their correlation is beyond
    what noise gives)."""
    left = np.asarray(residuals, dtype=np.float64)[np.argsort(x, kind="stable")]
    total = float(np.sum(left**2))
    return left.size >= 10 and float(np.sum(left[1:] * left[:-1])) / total > 3.0 / math.sqrt(left.size)


def in_range(model: FitModel, x, y) -> tuple[np.ndarray, np.ndarray]:
    """The finite points of the data inside the fit range."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if model.fit_range is not None:
        low, high = sorted(float(v) for v in model.fit_range)
        keep &= within(x, low, high)
    return x[keep], y[keep]


def _free_entries(model: FitModel) -> list[tuple[object, str]]:
    entries: list[tuple[object, str]] = []
    seen: set[tuple[int, str]] = set()
    for component in model.components:
        for name in component.parameter_names():
            holder = owner(model, component, name)
            key = (id(holder), name)
            if key in seen or getattr(holder, name).fixed:
                continue
            seen.add(key)
            entries.append((holder, name))
    for name in BACKGROUND_PARAMETERS.get(model.background, ()):
        if not getattr(model, name).fixed:
            entries.append((model, name))
    return entries


def _bounds(
    name: str, start: float, low: float, high: float, splitting: float = 0.0
) -> tuple[float, float]:
    """What a free value may be in a fit from ``low`` to ``high``;
    ``splitting``: from the line to its doublet partner."""
    span = max(high - low, _TINY)
    if name == "position":
        first, last = low - 0.25 * span, high + 0.25 * span
        if first <= start + splitting <= last and not first <= start <= last:
            # Of a doublet only the partner is there: the limits are its own.
            # (The 2p3/2 was moved to a range around the 2p1/2, which then
            # left it, and nothing was found.)
            return first - splitting, last - splitting
        return first, last
    if name == "height":
        return (0.0, np.inf) if start >= 0 else (-np.inf, 0.0)
    if name in ("fwhm_g", "fwhm_l"):
        return 1e-5 * span, 2.0 * span
    if name == "asymmetry":
        return 0.0, 0.95
    if name == "splitting":
        # (As far as it starts, whatever the range: that around the partner
        # alone can be narrow, and a right ΔE was cut to ten times its width.)
        far = max(10.0 * span, abs(start) + 2.0 * span)
        return -far, far
    if name == "ratio":
        return 0.0, 10.0
    if name == "shirley":
        return 0.0, np.inf
    return -np.inf, np.inf


def _steps_of(model: FitModel, entries, unit: float, span: float) -> np.ndarray:
    """What a change of each free value of ``entries`` is measured by: the
    ``unit`` of the intensities, the width of the line that it moves, widens or
    splits, ``span`` (the width of the fit range) for the background."""
    steps = {
        "height": unit, "offset": unit, "slope": unit / span, "shirley": 1.0 / span,
        "asymmetry": 1.0, "ratio": 1.0,
    }
    return np.array([
        steps[name] if name in steps else line_width(model, holder) or span for holder, name in entries
    ])


def _directions(jacobian) -> tuple:
    """The singular values of J with its columns scaled to one size: (size of
    the columns, the columns that change anything, U, values, directions,
    the directions that change nothing)."""
    size = np.linalg.norm(jacobian, axis=0)
    felt = np.flatnonzero(size > 0.0)
    if not felt.size:
        return size, felt, None, None, None, None
    left, values, directions = np.linalg.svd(jacobian[:, felt] / size[felt], full_matrices=False)
    return size, felt, left, values, directions, values < 1e-6 * values[0]  # (J, from differences, is good to 1e-7)


def covariance_of(jacobian, variance: float) -> np.ndarray:
    """(JᵀJ)⁻¹ · ``variance``, from the singular values of J with its
    columns scaled to one size. NaN for a parameter the data do not
    determine: changing it, alone or with others, changes nothing (a line
    where there are no data, the heights of two lines at one place). The
    plain inverse left such changes out, for errors near 0."""
    size, felt, _left, values, directions, lost = _directions(jacobian)
    covariance = np.full((size.size, size.size), np.nan)
    if not felt.size:
        return covariance
    inverse = directions[~lost] / values[~lost, None]
    part = (inverse.T @ inverse) * variance / np.outer(size[felt], size[felt])
    moved = np.any(np.abs(directions[lost]) > 1e-4, axis=0)
    part[moved, :] = part[:, moved] = np.nan
    covariance[np.ix_(felt, felt)] = part
    return covariance


_MOST_LEVERAGE = 0.9


def uneven_covariance_of(jacobian, residuals) -> np.ndarray | None:
    """(JᵀJ)⁻¹ Jᵀ diag(e²/(1−h)²) J (JᵀJ)⁻¹: each residual e counts where it
    is (the noise of counts is larger on a strong line), h its leverage (a
    sandwich estimate, HC3: MacKinnon and White, J. Econometrics 29, 305 (1985)).
    None below 40 points: fewer do not tell. h counts as 0.9 at most
    (:func:`on_single_points`)."""
    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.size < UNEVEN_FROM:
        return None
    size, felt, left, values, directions, lost = _directions(jacobian)
    covariance = np.full((size.size, size.size), np.nan)
    if not felt.size:
        return covariance
    # 1 - h of a line on two or three points is so small that the whole formula
    # gave up to 10 000 times what repeated measurements scatter.
    leverage = np.clip(np.sum(left[:, ~lost] ** 2, axis=1), 0.0, _MOST_LEVERAGE)
    parts = (directions[~lost].T / values[~lost]) @ left[:, ~lost].T * (residuals / (1.0 - leverage))
    part = parts @ parts.T / np.outer(size[felt], size[felt])
    moved = np.any(np.abs(directions[lost]) > 1e-4, axis=0)
    part[moved, :] = part[:, moved] = np.nan
    covariance[np.ix_(felt, felt)] = part
    return covariance


def on_single_points(jacobian) -> bool:
    """Whether a value of the fit hangs on a single point (its leverage is
    above 0.9), as with a line narrower than two steps: the fit runs through
    that point, whatever its noise, which its residual then does not show."""
    _size, felt, left, _values, _directions_, lost = _directions(jacobian)
    return bool(felt.size and np.max(np.sum(left[:, ~lost] ** 2, axis=1)) > _MOST_LEVERAGE)


def error_covariances(jacobian, residuals, variance: float) -> list[np.ndarray]:
    """The covariances of a fit whose larger variances are its errors: that
    of one noise for all points (:func:`covariance_of`) and, from 40 points on,
    that of the noise at each point (:func:`uneven_covariance_of`). Never the
    smaller one: with even noise both tell the same."""
    try:
        even = covariance_of(jacobian, variance)
        uneven = uneven_covariance_of(jacobian, residuals)
    except (np.linalg.LinAlgError, ValueError):
        return [np.full((jacobian.shape[1],) * 2, np.nan)]
    if uneven is None or np.any(np.isfinite(np.diag(uneven)) != np.isfinite(np.diag(even))):
        return [even]
    return [even, uneven]


def fit_model(
    model: FitModel, x, y, *, max_evaluations: int = 4000, position_window: float | None = None
) -> FitResult:
    """Fit ``model`` to the data in its fit range; returns a fitted copy of
    the model with the errors of its free parameters, and the statistics.
    ``position_window``: free positions stay within ± this of their start."""
    from scipy.optimize import least_squares  # here: loading scipy takes ~0.5 s
    work = model.copy()
    xs, ys = in_range(work, x, y)
    if xs.size < 3:
        raise ValueError("The fit range holds fewer than three points.")
    if work.background == "edge_steps":
        if work.edge_steps is None:
            raise ValueError("Place the edge-step points first (Find inflection points).")
        xe.update_levels(work.edge_steps, x, y)
        xe.edge_step_curve(xs[:1], work.edge_steps)  # raises when the points are out of order
    if work.fit_range is None:
        work.fit_range = (float(xs.min()), float(xs.max()))
    low, high = float(xs.min()), float(xs.max())
    span = (high - low) or 1.0
    fixed_background, background_details = data_background_details(work, xs, ys)
    entries = _free_entries(work)
    for holder, name in entries:
        getattr(holder, name).error = getattr(holder, name).even_error = None
    for component in work.components:
        component.partner_error = None
    unit = fit_unit(ys)
    # The solver gets each free value as its distance from a place near it, in
    # steps that count for it (:func:`_steps_of`). It stops at, and steps by,
    # a share of the numbers themselves: with an offset of 1e10 it stopped far
    # from the peak, and a position and a ΔE of other sizes looked independent.
    centres = np.array([
        float(getattr(holder, name).value) if name in ("position", "splitting")
        else float(np.median(ys)) if name == "offset" else 0.0
        for holder, name in entries
    ])

    def apply(numbers) -> None:
        for (holder, name), number in zip(entries, centres + numbers * units):
            getattr(holder, name).value = float(number)

    # Most steps of a fit change one value of one line: the others, slow to
    # calculate, are kept (a fit of three lines took half a minute).
    at = integral_energies(work, xs)

    @lru_cache(maxsize=64)
    def metal_line(position, **values) -> np.ndarray:
        return doniach_sunjic(at, position, 1.0, **values)

    def curve(shape, x, *, height, **values) -> np.ndarray:
        if shape == "doniach_sunjic":
            return height * metal_line(**values)
        return line_curve(shape, x, height=height, **values)

    def residuals(numbers) -> np.ndarray:
        apply(numbers)
        return (evaluate(work, xs, fixed_background, curve=curve, at=at).total - ys) / unit

    def derivatives(numbers, *, both_sides: bool = False) -> np.ndarray:
        """How the residuals change with each free value, from a small step to
        one side (good to 1e-6: on its way the solver needs no more) or to
        ``both_sides`` (1e-7: what the errors are made of, where two values that
        do the same to the curve must be alike)."""
        here = residuals(numbers)
        columns = []
        for index, step in enumerate(_steps_of(work, entries, unit, span) / units):
            linear = entries[index][1] in LINEAR_PARAMETERS
            near, far, at_near = numbers.copy(), numbers.copy(), here
            if both_sides and not linear:
                near[index], far[index] = np.clip(numbers[index] + 1e-4 * step * np.array([-1, 1]), *limits[:, index])
                at_near = residuals(near)
            else:
                step *= 1.0 if linear else 1e-6
                far[index] += step if numbers[index] + step <= limits[1, index] else -step
            columns.append((residuals(far) - at_near) / (far[index] - near[index]))
        apply(numbers)  # as it was
        return np.array(columns).T

    evaluations = 1
    uneven_errors = single = False
    success = True
    message = "Nothing to fit: every parameter is fixed."
    if entries:
        if len(entries) >= xs.size:
            raise ValueError(
                f"{len(entries)} free parameters need more than {xs.size} points."
            )
        start = np.array([float(getattr(h, n).value) for h, n in entries])
        bounds = np.array([
            _bounds(n, s, low, high, h.splitting.value if n == "position" and h.doublet else 0.0)
            for (h, n), s in zip(entries, start)
        ])
        if position_window is not None:
            window = max(abs(float(position_window)), 1e-9)
            for index, (_holder, name) in enumerate(entries):
                if name == "position":
                    bounds[index] = (start[index] - window, start[index] + window)
        start = np.clip(start, bounds[:, 0], bounds[:, 1])
        for (holder, name), number in zip(entries, start):
            getattr(holder, name).value = float(number)
        units = _steps_of(work, entries, unit, span)
        limits = (bounds.T - centres) / units
        result = least_squares(
            residuals,
            np.clip((start - centres) / units, *limits),
            jac=derivatives,
            bounds=limits,
            method="trf",
            x_scale="jac",
            max_nfev=int(max_evaluations),
        )
        apply(result.x)
        evaluations = int(result.nfev)
        success = bool(result.success)
        message = str(result.message)
        dof = max(xs.size - len(entries), 1)
        variance = 2.0 * float(result.cost) / dof
        linear = all(name in LINEAR_PARAMETERS for _holder, name in entries)
        jacobian = result.jac if linear else derivatives(result.x, both_sides=True)
        covariances = [
            each * np.outer(units, units) for each in error_covariances(jacobian, result.fun, variance)
        ]
        uneven_errors = len(covariances) > 1
        single = uneven_errors and on_single_points(jacobian)
        if fixed_background is not None:
            # A value at its limit stays there: that of a step at height 0 took
            # up a part of each change of the background.
            moves = np.min(np.abs(limits - result.x), axis=0) > 1e-4
            peaks = np.array([not (isinstance(holder, Component) and holder.is_step) for holder, _name in entries])
            curve_of_peaks = sum(
                line for component in work.components if not component.is_step
                for _label, line in component_lines(work, component, xs)
            )
            area = abs(float(np.sum(area_shares(xs) * curve_of_peaks)))
            background_details["area_uncertainty"] = area_uncertainty(
                background_details, area_response(xs, jacobian[:, moves], peaks[moves]), area
            )
        even = np.sqrt(np.diag(covariances[0]))
        errors = np.sqrt(np.max([np.diag(each) for each in covariances], axis=0))
        # Nor is one determined that could be anywhere between its bounds.
        for each in (even, errors):
            each[each > bounds[:, 1] - bounds[:, 0]] = np.nan
        for (holder, name), error, plain in zip(entries, errors, even):
            getattr(holder, name).error = float(error)
            grown = np.isfinite(plain) and not error <= plain  # (or past its bounds)
            getattr(holder, name).even_error = float(plain) if grown else None
        for component in work.components:
            place = [
                index for index, (holder, name) in enumerate(entries)
                if holder is component and name in ("position", "splitting")
            ]
            if component.doublet and place:  # the variance of position + splitting
                component.partner_error = (
                    math.sqrt(max(0.0, *(float(each[np.ix_(place, place)].sum()) for each in covariances)))
                    if np.all(np.isfinite(errors[place])) else math.nan
                )
    evaluation = evaluate(work, xs, fixed_background)
    remainder = ys - evaluation.total
    ssr = float(np.sum(remainder**2))
    dof = max(xs.size - len(entries), 1)
    sst = float(np.sum((ys - ys.mean()) ** 2))
    return FitResult(
        model=work,
        x=xs,
        y=ys,
        evaluation=evaluation,
        residuals=remainder,
        points=int(xs.size),
        free_parameters=len(entries),
        rse=math.sqrt(ssr / dof),
        r_squared=1.0 - ssr / sst if sst > 0 else float("nan"),
        evaluations=evaluations,
        success=success,
        message=message,
        data_background=fixed_background,
        background_details=background_details,
        uneven_errors=uneven_errors,
        on_single_points=single,
    )


def fit_spectrum(
    model: FitModel, x, y, *,
    max_evaluations: int = 4000, position_window: float | None = None,
) -> FitResult:
    """:func:`fit_model`, also for a model made on a spectrum of another
    intensity (a template, the model of a set or of a map's pixels): started
    from heights four times too low, a line went to where there is none, or
    two lines changed places. Where the data and the model differ clearly in
    height, the fit starts from the heights of the data, and the one from the
    model's own is taken only if its sum of squares is clearly smaller."""
    # In full, though a line gone astray can wander for seconds: one cut short
    # was on its way to the right place, and a worse fit was kept instead.
    limits = {"max_evaluations": max_evaluations, "position_window": position_window}
    own = fit_model(model, x, y, **limits)  # first: it says what cannot be fitted
    start = _at_the_height_of_the_data(model, x, y)
    if start is None:
        return own
    result = fit_model(start, x, y, **limits)
    # (0.9: which of two sums of squares that differ by less is the smaller
    # one, the noise decides, and with a start far too low lines change places.)
    return own if 1.0 - own.r_squared < 0.9 * (1.0 - result.r_squared) - 1e-12 else result


def _at_the_height_of_the_data(model: FitModel, x, y) -> FitModel | None:
    """``model`` with its free heights and background fitted to the data,
    the rest and the fixed values as they are; None when the data rise about
    as high as the model already (within a factor of 2)."""
    work = model.copy()
    xs, ys = in_range(work, x, y)
    if work.background == "edge_steps":
        xe.update_levels(work.edge_steps, x, y)
    evaluation = evaluate(work, xs, data_background(work, xs, ys))
    lines, data = evaluation.total, ys
    if work.background in DATA_BACKGROUNDS or work.background == "edge_steps":
        # Made from the data: at their height, whatever the lines are.
        lines, data = lines - evaluation.background, data - evaluation.background
    height, rise = float(np.ptp(lines)), float(np.ptp(data))
    if not (height > 0.0 and rise > 0.0) or 0.5 <= rise / height <= 2.0:
        return None
    held = ("position", *WIDTH_PARAMETERS, *DOUBLET_PARAMETERS)
    for component in work.components:
        for name in held:
            getattr(component, name).fixed = True
        if not component.height.fixed:
            component.height.value *= rise / height
    start = fit_model(work, x, y).model
    for component, given, risen in zip(start.components, model.components, work.components):
        for name in held:
            getattr(component, name).fixed = getattr(given, name).fixed
        # A shoulder beside a line that is not yet in its place came out 0
        # high, and a line of no height does not feel where it stands.
        if abs(component.height.value) < 0.5 * abs(risen.height.value):
            component.height.value = 0.5 * risen.height.value
    return start


# --------------------------------------------------------------- results
def fwhm_of(x, curve) -> float | None:
    """The full width at half maximum of a single line sampled on ``x``."""
    x = np.asarray(x, dtype=np.float64)
    values = np.abs(np.asarray(curve, dtype=np.float64))
    if values.size < 3 or not np.any(values > 0):
        return None
    order = np.argsort(x)
    x, values = x[order], values[order]
    top = int(np.argmax(values))
    half = values[top] / 2.0
    left = np.nonzero(values[:top] < half)[0]
    right = np.nonzero(values[top:] < half)[0]
    if left.size == 0 or right.size == 0:
        return None
    i = left[-1]
    j = top + right[0]
    x_left = np.interp(half, [values[i], values[i + 1]], [x[i], x[i + 1]])
    x_right = np.interp(half, [values[j], values[j - 1]], [x[j], x[j - 1]])
    return float(x_right - x_left)


def line_width(model: FitModel, component: Component) -> float:
    """A width the line of ``component`` is not narrower than: its
    Gaussian or Lorentzian FWHM, the larger of the two for a Voigt or a
    Doniach–Šunjić line (0 when it has none)."""
    names = {
        "gaussian": ("fwhm_g",),
        "lorentzian": ("fwhm_l",),
        "step_erf": ("fwhm_g",),
        "step_arctan": ("fwhm_l",),
    }.get(component.shape, ("fwhm_g", "fwhm_l"))
    widths = [abs(float(value(model, component, name))) for name in names]
    widths = [width for width in widths if np.isfinite(width)]
    return max(widths) if widths else 0.0


def line_centres(model: FitModel, component: Component) -> list[float]:
    """Where the line of ``component`` is, and its doublet partner."""
    centres = [float(value(model, component, "position"))]
    if component.doublet:
        centres.append(centres[0] + float(value(model, component, "splitting")))
    return centres


def area_grid(model: FitModel, *, samples: int = 4001) -> np.ndarray:
    """The x values on which the areas of the lines are taken over the fit
    range: evenly spaced, and finer around every line (± 12 widths in
    steps of a fortieth of the width; from there on in steps that grow with
    the distance, for the long tails of a narrow line). On the even ones alone a line much
    narrower than the range was sampled too coarsely: 0.3 wide in a range
    of 1200, its area came out 1.4 % off."""
    if model.fit_range is None:
        return np.zeros(0)
    low, high = sorted(float(v) for v in model.fit_range)
    parts = [np.linspace(low, high, int(samples))]
    for component in model.components:
        if component.is_step:
            continue
        width = line_width(model, component)
        if not width > 0.0 or not np.isfinite(width):
            continue
        for centre in line_centres(model, component):
            start, stop = max(low, centre - 12.0 * width), min(high, centre + 12.0 * width)
            if np.isfinite(start) and np.isfinite(stop) and stop > start:
                count = int(min(max(math.ceil((stop - start) / (width / 40.0)), 2), 2001))
                parts.append(np.linspace(start, stop, count))
            far = max(abs(high - centre), abs(centre - low)) / (12.0 * width)
            if 1.0 < far < np.inf:
                tail = 12.0 * width * np.geomspace(1.0, far, math.ceil(math.log(far) / 0.02) + 1)
                tails = np.concatenate([centre - tail, centre + tail])
                parts.append(tails[(tails >= low) & (tails <= high)])
    return np.unique(np.concatenate(parts))


def line_fwhm(model: FitModel, component: Component, *, partner: bool = False) -> float | None:
    """The full width at half maximum of the line of ``component`` (of its
    doublet partner with ``partner``), from the line itself around its
    position, whatever the fit range: sampled on the range alone, a line
    much narrower than the range came out too wide (0.3 in a range of
    1200: 13 %). None when the line has no half maximum (a step, or a tail
    that never falls to half)."""
    if component.is_step:
        return None
    width = line_width(model, component)
    centres = line_centres(model, component)
    centre = centres[1] if partner and len(centres) > 1 else centres[0]
    if not width > 0.0 or not np.isfinite(width) or not np.isfinite(centre):
        return None
    reach = 6.0
    while reach <= 6.0 * 4.0**5:
        grid = np.linspace(centre - reach * width, centre + reach * width, 6001)
        curves = component_lines(model, component, grid)
        curve = curves[1][1] if partner and len(curves) > 1 else curves[0][1]
        found = fwhm_of(grid, curve)
        if found is not None:
            return found
        reach *= 4.0
    return None


def area_total(areas):
    """What the areas of the lines are shares of: their sum, NaN where one is
    not known or where some are above 0 and some below. A line started below 0
    describes a dip, which is no part of a whole: beside one of -40 another of
    100 had 167 %."""
    areas = [np.asarray(area, dtype=np.float64) for area in areas]
    total = np.sum(areas, axis=0)
    signs = np.any([area > 0 for area in areas], axis=0) & np.any([area < 0 for area in areas], axis=0)
    return np.where(signs | (total == 0), np.nan, total)


def component_table(model: FitModel, *, samples: int = 4001) -> list[dict]:
    """One row per line (doublet partners have their own): position, height,
    FWHM, area in the fit range and its share of all peak areas."""
    if model.fit_range is None:
        return []
    grid = area_grid(model, samples=samples)
    rows = []
    for component in model.components:
        position = getattr(component, "position")
        for index, (label, curve) in enumerate(component_lines(model, component, grid)):
            partner = index == 1
            offset = value(model, component, "splitting") if partner else 0.0
            height = value(model, component, "height") * (
                value(model, component, "ratio") if partner else 1.0
            )
            rows.append(
                {
                    "name": label,
                    "component": component.uid,
                    "partner": partner,
                    "shape": component.shape,
                    "position": float(position.value) + offset,
                    "position_error": component.partner_error if partner else position.error,
                    "height": height,
                    "fwhm": line_fwhm(model, component, partner=partner),
                    "area": None if component.is_step else trapezoid(grid, curve),
                }
            )
    if edge_steps_ready(model):
        # The steps of the background: where they are and how high (no area).
        steps = model.edge_steps
        for name, centre, height in zip(steps.names(), steps.edges, xe.step_heights(steps)):
            rows.append(
                {
                    "name": f"{name} step",
                    "component": "",
                    "partner": False,
                    "shape": "edge_steps",
                    "position": float(centre),
                    "position_error": None,
                    "height": float(height),
                    "fwhm": float(steps.width),
                    "area": None,
                }
            )
    areas = [row["area"] for row in rows if row["area"] is not None]
    total = float(area_total(areas)) if areas else np.nan
    for row in rows:
        row["area_percent"] = (
            100.0 * row["area"] / total if row["area"] is not None and np.isfinite(total) else None
        )
    return rows


# --------------------------------------------------------- starting values
def smooth3(values) -> np.ndarray:
    """A three-point running mean that keeps the ends (no zero padding)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size < 3:
        return values.copy()
    padded = np.pad(values, 1, mode="edge")
    return np.convolve(padded, np.ones(3) / 3.0, mode="valid")


def _edge_mean(ys: np.ndarray, count: int, *, start: bool) -> float:
    part = ys[:count] if start else ys[-count:]
    return float(np.mean(part))


def initialize_background(model: FitModel, x, y) -> None:
    """Starting values of the background from the ends of the fit range."""
    if model.background == "edge_steps":
        initialize_edge_background(model, x, y)
        return
    xs, ys = in_range(model, x, y)
    if xs.size < 2:
        return
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    count = max(1, xs.size // 20)
    left = _edge_mean(ys, count, start=True)
    right = _edge_mean(ys, count, start=False)
    if model.background == "constant":
        model.offset.value = min(left, right)
    elif model.background == "linear":
        span = float(xs[-1] - xs[0]) or 1.0
        model.slope.value = (right - left) / span
        model.offset.value = left - model.slope.value * (float(xs[0]) - _x_left(model, xs))
    elif model.background == "shirley":
        low_side, high_side = (left, right) if model.binding_energy else (right, left)
        model.offset.value = low_side
        at = integral_energies(model, xs)
        peaks = np.zeros(at.shape)
        for component in model.components:
            if not component.is_step:
                for _label, curve in component_lines(model, component, at):
                    peaks = peaks + curve
        area = trapezoid(at, peaks)
        model.shirley.value = max(0.0, (high_side - low_side) / area) if area > 0 else 0.0


def edge_steps_ready(model: FitModel) -> bool:
    """True when the model has an edge-steps background that can be drawn."""
    if model.background != "edge_steps" or model.edge_steps is None:
        return False
    if model.edge_steps.levels is None:
        return False
    try:
        xe.edge_step_curve([model.edge_steps.pre], model.edge_steps)
    except ValueError:
        return False
    return True


def initialize_edge_steps(
    model: FitModel, x, y, *, edge_set: str | None = None, ev_per_unit: float = 1.0
) -> None:
    """The points of the edge-steps background: kept (their levels taken
    from the data) while they lie in the fit range, else found in it (the
    edges on the inflection points); those put by hand are kept while they
    lie in the data (the levels are those of all the data, inside the range
    or not). ``edge_set`` finds them again for that set ("l23", "m45" or
    "k"). Without it the edges are guessed the first time, and when none of
    them lies there, from the energies in the range
    (:func:`xas_edges.guess_edges`: two white lines of an element, else one
    edge). ValueError when nothing can be found. ``ev_per_unit``: eV in one
    unit of ``x`` (1000 in keV), as the edges of the guess are in eV."""
    xs, ys = in_range(model, x, y)
    current = model.edge_steps
    guessing = edge_set is None
    if edge_set is None and current is not None and xs.size:
        points = current.points()
        low, high = float(xs.min()), float(xs.max())
        if current.by_hand:
            # (Also with the range before the edges, on the pre-edge peaks.)
            low, high = float(np.nanmin(x)), float(np.nanmax(x))
        guessing = not any(low <= edge <= high for edge in points[1:-1])
        if low <= points[0] and points[-1] <= high:
            xe.update_levels(current, x, y)
            return
    chosen = edge_set or (current.edge_set if current is not None else "l23")
    options = {}
    if current is not None:
        options = {"shape": current.shape}
        if edge_set is None or edge_set == current.edge_set:
            options.update(width=current.width, average=current.average)
    splitting = None
    per_unit = float(ev_per_unit) if ev_per_unit else 1.0
    if guessing:
        guess = xe.guess_edges(xs * per_unit, ys)
        chosen = guess.edge_set
        splitting = None if guess.splitting is None else guess.splitting / per_unit
    elif chosen != "k":
        guess = xe.guess_edges(xs * per_unit, ys)
        if guess.edge_set == chosen and guess.splitting is not None:
            splitting = guess.splitting / per_unit
    if current is not None and chosen == current.edge_set:
        options["ratio"] = current.ratio  # typed, as the width: it went back to 2 : 1
    try:
        found = xe.find_edge_points(xs, ys, edge_set=chosen, splitting=splitting, **options)
    except ValueError:
        if chosen == "k" or not guessing:
            raise
        found = xe.find_edge_points(xs, ys, edge_set="k", **options)
    xe.update_levels(found.steps, x, y)
    model.edge_steps = found.steps


def initialize_edge_background(model: FitModel, x, y, *, ev_per_unit: float = 1.0) -> None:
    """Starting values of the background of an absorption edge: from the
    pre-edge (the low-energy end of the fit range), so the edge step stays
    for the steps; the points of edge steps (:func:`initialize_edge_steps`)."""
    if model.background == "edge_steps":
        try:
            initialize_edge_steps(model, x, y, ev_per_unit=ev_per_unit)
        except ValueError:
            pass
        return
    xs, ys = in_range(model, x, y)
    if xs.size < 2:
        return
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    count = max(2, xs.size * 15 // 100)
    pre_x, pre_y = xs[:count], ys[:count]
    if model.background == "linear":
        slope, intercept = np.polyfit(pre_x, pre_y, 1) if np.ptp(pre_x) > 0 else (0.0, pre_y.mean())
        model.slope.value = float(slope)
        model.offset.value = float(intercept + slope * _x_left(model, xs))
    elif model.background == "constant":
        model.offset.value = float(np.mean(pre_y))
    else:
        initialize_background(model, x, y)


def next_name(model: FitModel, prefix: str = "C") -> str:
    names = {c.name for c in model.components}
    number = 1
    while f"{prefix}{number}" in names:
        number += 1
    return f"{prefix}{number}"


def next_color(model: FitModel) -> str:
    used = {c.color for c in model.components}
    for color in COMPONENT_COLORS:
        if color not in used:
            return color
    return COMPONENT_COLORS[len(model.components) % len(COMPONENT_COLORS)]


def _baseline(model: FitModel, xs: np.ndarray, ys: np.ndarray, fixed) -> np.ndarray:
    if model.components or edge_steps_ready(model):
        return evaluate(model, xs, fixed).total
    # No peaks yet: a line between the ends of the range.
    order = np.argsort(xs)
    count = max(1, xs.size // 20)
    left = _edge_mean(ys[order], count, start=True)
    right = _edge_mean(ys[order], count, start=False)
    span = float(xs.max() - xs.min()) or 1.0
    return left + (right - left) * (xs - xs.min()) / span


def suggest_component(model: FitModel, x, y, *, shape: str = "voigt") -> Component:
    """A new component where the data rise most above the model: its
    position, height and width from the residual there."""
    xs, ys = in_range(model, x, y)
    if xs.size < 3:
        raise ValueError("The fit range holds fewer than three points.")
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    span = float(xs[-1] - xs[0]) or 1.0
    step = span / max(xs.size - 1, 1)
    fixed = data_background(model, xs, ys)
    if shape in STEP_SHAPES:
        rise = ys - _baseline(model, xs, ys, fixed) if model.components else ys
        # (Each energy once: the slope at one that is there twice is infinite.)
        energies, rises = xe._sorted(xs, rise)
        position = float(energies[int(np.argmax(xe.smoothed_slope(energies, rises, 1)[1]))])
        count = max(1, xs.size // 10)
        height = _edge_mean(ys, count, start=False) - _edge_mean(ys, count, start=True)
        if model.components:
            # What the model rises already, worked out over the whole range
            # (the Shirley and data backgrounds need it all).
            total = evaluate(model, xs, fixed).total
            height -= float(total[-1] - total[0])
        width = max(4.0 * step, span / 40.0)
        component = Component(
            name=next_name(model, "S"),
            shape=shape,
            position=Parameter(position),
            height=Parameter(float(height) if height else 1.0),
            fwhm_g=Parameter(width),
            fwhm_l=Parameter(width),
            color=next_color(model),
        )
        return component
    residual = ys - _baseline(model, xs, ys, fixed)
    smooth = smooth3(residual)
    index = int(np.argmax(smooth))
    height = float(smooth[index])
    if height <= 0:
        height = float(np.ptp(ys)) / 10.0 or 1.0
    half = height / 2.0
    left = index
    while left > 0 and smooth[left] > half:
        left -= 1
    right = index
    while right < xs.size - 1 and smooth[right] > half:
        right += 1
    width = float(xs[right] - xs[left])
    width = min(max(width, 3.0 * step), span / 2.0)
    fwhm_g, fwhm_l = {
        "gaussian": (width, 0.1 * width),
        "lorentzian": (0.5 * width, width),
    }.get(shape, (0.9 * width, 0.15 * width))
    return Component(
        name=next_name(model),
        shape=shape,
        position=Parameter(float(xs[index])),
        height=Parameter(height),
        fwhm_g=Parameter(fwhm_g),
        fwhm_l=Parameter(fwhm_l),
        asymmetry=Parameter(0.1),
        color=next_color(model),
    )


# --------------------------------------------------------- element lines
def element_orbitals(symbol: str) -> list[str]:
    """The core levels of an element in the XPS table: "2p", "3d", "1s"…"""
    from pyathina.xps_database import xps_element_map

    element = xps_element_map().get(str(symbol).strip().capitalize())
    if element is None:
        return []
    orbitals = []
    for line in element.core_lines:
        if line.binding_energy_ev is None:
            continue
        orbital = line.transition.split("/")[0][:2]
        if orbital not in orbitals:
            orbitals.append(orbital)
    return orbitals


def element_line(symbol: str, orbital: str) -> dict:
    """Name, binding energy and spin–orbit doublet of a core level from the
    XPS table (an approximate start: chemical shifts move it)."""
    from pyathina.xps_database import xps_element_map

    symbol = str(symbol).strip().capitalize()
    orbital = str(orbital).strip()
    element = xps_element_map().get(symbol)
    if element is None:
        raise ValueError(f"No XPS lines for {symbol!r}.")
    lines = {
        line.transition: float(line.binding_energy_ev)
        for line in element.core_lines
        if line.binding_energy_ev is not None and line.transition.startswith(orbital)
    }
    if not lines:
        raise ValueError(f"{symbol} has no {orbital} line in the XPS table.")
    letter = orbital[-1]
    ratio = ORBITAL_RATIOS.get(letter)
    if ratio is not None:
        from pyathina.xps_reference import spin_orbit_splitting

        l_number = {"p": 1, "d": 2, "f": 3}[letter]
        high_j = f"{orbital}{2 * l_number + 1}/2"
        low_j = f"{orbital}{2 * l_number - 1}/2"
        # A measured splitting where known (the table's rounded energies were
        # up to 0.45 eV off); fixed unless it depends on the chemical state.
        measured = spin_orbit_splitting(symbol, orbital)
        if measured is not None:
            return {
                "name": f"{symbol} {high_j}",
                "position": lines.get(high_j, float(np.mean(list(lines.values())))),
                "doublet": True,
                "partner": f"{symbol} {low_j}",
                "splitting": float(measured.value_ev),
                "splitting_fixed": bool(measured.fixed),
                "ratio": ratio,
            }
        if high_j in lines and low_j in lines:
            splitting = abs(lines[low_j] - lines[high_j])
            if splitting >= 0.05:
                return {
                    "name": f"{symbol} {high_j}",
                    "position": lines[high_j],
                    "doublet": True,
                    "partner": f"{symbol} {low_j}",
                    "splitting": splitting,
                    "splitting_fixed": True,
                    "ratio": ratio,
                }
    position = float(np.mean(list(lines.values())))
    return {"name": f"{symbol} {orbital}", "position": position, "doublet": False}


# ---------------------------------------------------------- normalization
def edge_position(x, y, low: float | None = None, high: float | None = None) -> float:
    """The edge E0: where the (lightly smoothed) spectrum rises fastest."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if np.any(keep):
        ends = float(x[keep].min()), float(x[keep].max())
        keep &= within(x, ends[0] if low is None else low, ends[1] if high is None else high)
    xs, ys = xe._sorted(x[keep], y[keep])  # an energy that is there twice: once
    if xs.size < 3:
        raise ValueError("Too few points to find the edge.")
    return float(xs[int(np.argmax(xe.smoothed_slope(xs, ys, 1)[1]))])


def _line_through(x, y, region: tuple[float, float]) -> np.ndarray:
    low, high = sorted(float(v) for v in region)
    keep = np.isfinite(x) & np.isfinite(y) & within(x, low, high)
    if np.count_nonzero(keep) < 2:
        raise ValueError(
            f"The region {low:.6g} – {high:.6g} holds fewer than two points."
        )
    return np.polyfit(x[keep], y[keep], 1)


def default_normalization_regions(x, y=None, *, ev_per_unit: float = 1.0) -> dict:
    """The pre-edge region: the first 15 % of the range, but with the
    spectrum ``y`` no further than 1.5 eV before its steepest rise (in a
    short scan the line went through the edge itself, and the step came out
    at a third of its size). The post-edge region: the last quarter."""
    x = np.asarray(x, dtype=np.float64)
    finite = np.sort(x[np.isfinite(x)])
    if finite.size < 4:
        raise ValueError("Too few points to normalize.")
    low, high = float(finite[0]), float(finite[-1])
    span = high - low
    end = low + 0.15 * span
    rise = None if y is None else _steepest_rise(x, y, low + 3.0 / ev_per_unit)
    if rise is not None:
        end = min(end, max(rise - 1.5 / ev_per_unit, float(finite[3])))
    return {"pre": (low, end), "post": (high - 0.25 * span, high)}


def _steepest_rise(x, y, begun: float) -> float | None:
    """Where the spectrum rises fastest after ``begun`` (a scan can still
    settle in its first 3 eV), a single bad point left out; None when it
    rises nowhere."""
    xs, ys = xe._sorted(x, y)
    if xs.size < 5:
        return None
    beside = np.pad(ys, 1, mode="edge")
    steady = np.median([beside[:-2], ys, beside[2:]], axis=0)
    slope = np.where(xs >= begun, xe.smoothed_slope(xs, steady)[1], -np.inf)
    at = int(np.argmax(slope))
    return float(xs[at]) if slope[at] > 0 else None


def _level_in(x, y, region: tuple[float, float]) -> tuple[float, float]:
    """The mean of the points in a region, and its error from their scatter."""
    low, high = sorted(float(v) for v in region)
    values = y[np.isfinite(x) & np.isfinite(y) & within(x, low, high)]
    if values.size < 2:
        raise ValueError(f"The region {low:.6g} – {high:.6g} holds fewer than two points.")
    return float(values.mean()), float(values.std(ddof=1)) / math.sqrt(values.size)


def _line_error(x, y, region: tuple[float, float], line, at: float) -> float:
    """The error at ``at`` of the ``line`` through a region, from the
    scatter of the points about it (0 with only two points)."""
    low, high = sorted(float(v) for v in region)
    keep = np.isfinite(x) & np.isfinite(y) & within(x, low, high)
    xs, left = x[keep], y[keep] - np.polyval(line, x[keep])
    spread = float(np.sum((xs - xs.mean()) ** 2))
    if xs.size < 3 or spread <= 0.0:
        return 0.0
    variance = float(np.sum(left**2)) / (xs.size - 2)
    return math.sqrt(variance * (1.0 / xs.size + (at - xs.mean()) ** 2 / spread))


def normalize_xas(
    x,
    y,
    *,
    pre: tuple[float, float],
    post: tuple[float, float],
    e0: float | None = None,
    flat: bool = False,
) -> tuple[np.ndarray, dict]:
    """Edge-step normalization (as in Athena): (μ − pre-edge line) / step,
    the step being post(E0) − pre(E0). ``flat``: the mean of the pre-edge
    region instead of a line through it. Returns the normalized spectrum and
    the lines, E0 and step."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    level, level_error = _level_in(x, y, pre) if flat else (0.0, 0.0)
    pre_line = np.array([0.0, level]) if flat else _line_through(x, y, pre)
    post_line = _line_through(x, y, post)
    if e0 is None:
        e0 = edge_position(x, y, max(pre), min(post))
    levels = float(np.polyval(pre_line, e0)), float(np.polyval(post_line, e0))
    step = levels[1] - levels[0]
    if not np.isfinite(step) or is_flat(min(levels), max(levels)):
        raise ValueError("The edge step is zero: check the pre- and post-edge regions.")
    normalized = (y - np.polyval(pre_line, x)) / step
    pre_error = level_error if flat else _line_error(x, y, pre, pre_line, e0)
    error = math.hypot(pre_error, _line_error(x, y, post, post_line, e0))
    return normalized, {
        "pre_edge": [float(v) for v in sorted(pre)],
        "post_edge": [float(v) for v in sorted(post)],
        "pre_line": [float(v) for v in pre_line],
        **({"pre_edge_flat": True} if flat else {}),
        "post_line": [float(v) for v in post_line],
        "e0": float(e0),
        "edge_step": step,
        "edge_step_error": error,
        **xe.step_remarks(x, normalized, min(pre), max(post), step, error, pre_line=not flat, pre_flat=flat),
    }


# --------------------------------------------------------------- records
def _parameter_record(parameter: Parameter) -> dict:
    record = {"value": float(parameter.value), "fixed": bool(parameter.fixed)}
    if parameter.error is not None:  # null: not determined
        record["error"] = _finite_or_none(parameter.error)
        if parameter.even_error is not None:
            record["error_even_noise"] = float(parameter.even_error)
    return record


def _finite_or_none(error: float | None) -> float | None:
    return float(error) if error is not None and math.isfinite(error) else None


def _parameter_from(record, default: float, fixed: bool = False) -> Parameter:
    if not isinstance(record, dict):
        return Parameter(float(default), fixed)
    error = record.get("error")
    if error is None and "error" in record:
        error = math.nan
    even = record.get("error_even_noise")
    return Parameter(
        float(record.get("value", default)),
        bool(record.get("fixed", fixed)),
        float(error) if error is not None else None,
        float(even) if even is not None else None,
    )


def model_to_record(model: FitModel) -> dict:
    return {
        "background": model.background,
        "binding_energy": bool(model.binding_energy),
        "fit_range": None if model.fit_range is None else [float(v) for v in model.fit_range],
        "x_reference": None if model.x_reference is None else float(model.x_reference),
        "offset": _parameter_record(model.offset),
        "slope": _parameter_record(model.slope),
        "shirley": _parameter_record(model.shirley),
        "edge_steps": None if model.edge_steps is None else xe.to_record(model.edge_steps),
        "ev_per_unit": float(model.ev_per_unit),
        "own_widths": True,  # a width that the shape "widths_from" names lacks
        **({"end_points": int(model.end_points)} if model.background in DATA_BACKGROUNDS else {}),
        "components": [
            {
                "uid": c.uid,
                "name": c.name,
                "shape": c.shape,
                "color": c.color,
                "doublet": bool(c.doublet),
                "partner": c.partner,
                "widths_from": c.widths_from,
                **{
                    name: _parameter_record(getattr(c, name))
                    for name in ("position", "height", "fwhm_g", "fwhm_l", "asymmetry",
                                 "splitting", "ratio")
                },
            }
            for c in model.components
        ],
    }


def model_from_record(record: dict) -> FitModel:
    record = record if isinstance(record, dict) else {}
    background = str(record.get("background", "shirley"))
    fit_range = record.get("fit_range")
    reference = record.get("x_reference")
    model = FitModel(
        background=background if background in BACKGROUNDS else "shirley",
        offset=_parameter_from(record.get("offset"), 0.0),
        slope=_parameter_from(record.get("slope"), 0.0),
        shirley=_parameter_from(record.get("shirley"), 0.0),
        binding_energy=bool(record.get("binding_energy", True)),
        fit_range=(
            (float(fit_range[0]), float(fit_range[1]))
            if isinstance(fit_range, (list, tuple)) and len(fit_range) == 2
            else None
        ),
        x_reference=float(reference) if reference is not None else None,
        edge_steps=xe.from_record(record.get("edge_steps")),
        ev_per_unit=float(record.get("ev_per_unit") or 1.0),
        end_points=int(record.get("end_points") or 3),
    )
    defaults = Component()
    for entry in record.get("components", []) or []:
        if not isinstance(entry, dict):
            continue
        shape = str(entry.get("shape", "voigt"))
        component = Component(
            name=str(entry.get("name", next_name(model))),
            shape=shape if shape in SHAPES else "voigt",
            doublet=bool(entry.get("doublet", False)),
            partner=str(entry.get("partner", "")),
            widths_from=str(entry.get("widths_from", "")),
            color=str(entry.get("color", "")),
        )
        if entry.get("uid"):
            component.uid = str(entry["uid"])
        for name in ("position", "height", "fwhm_g", "fwhm_l", "asymmetry", "splitting", "ratio"):
            default = getattr(defaults, name)
            setattr(component, name, _parameter_from(entry.get(name), default.value, default.fixed))
        model.components.append(component)
    if not record.get("own_widths"):
        # Up to 1.80.2 such a width was the source's, though its shape has none.
        given = {c.uid: width_source(model, c) for c in model.components}
        for component in model.components:
            for name in WIDTH_PARAMETERS:
                if owner(model, component, name) is component:
                    setattr(component, name, replace(getattr(given[component.uid], name)))
    return model


def fit_record(
    result: FitResult,
    *,
    source: str,
    normalization: dict | None = None,
) -> dict:
    """How a fit was made, for the saved curves (``PEAK_FIT_METADATA_KEY``)."""
    record = {
        "kind": FIT_KIND,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "model": model_to_record(result.model),
        "statistics": {
            "points": result.points,
            "free_parameters": result.free_parameters,
            "residual_standard_error": result.rse,
            "r_squared": result.r_squared,
            "evaluations": result.evaluations,
            "converged": result.success,
            "message": result.message,
            **(
                {"errors": "uneven noise (HC3), at least those of even noise" if result.uneven_errors
                 else "even noise"}
                if result.free_parameters else {}
            ),
        },
        **({"remarks": said} if (said := result.remarks()) else {}),
        "components": [
            dict(row, position_error=_finite_or_none(row["position_error"]))
            for row in component_table(result.model)
        ],
    }
    if normalization:
        record["normalization"] = dict(normalization)
    return record
