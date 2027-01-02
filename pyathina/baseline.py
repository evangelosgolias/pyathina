from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import gaussian_filter1d
from scipy.special import wofz
from pyathina.energy_calibration import each_energy_once, ev_per_unit
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.info_cursor import LogModeWatcher, from_view, log_axes, to_view
from pyathina.kept_curve import KeepsItsCurve
from pyathina.models import fit_unit
from pyathina.plain_text import plain_label
from pyathina.plot_defaults import show_grid
from pyathina.qt_signals import signals_blocked
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import CompactDoubleSpinBox


XAS_L23_BASELINE_TYPE = "XAS L2,3"
LOGGER = logging.getLogger(__name__)
# u at the top of u^5 / (e^u - 1), the Planck curve with u = 1/(x T): the
# root of u = 5 (1 - e^-u) (Wien's displacement law).
PLANCK_PEAK = 4.965114231744276
# The Planck baseline's lowest T, which puts its top at t = 201 (far past
# the fitted range, t from 0 to 1).
PLANCK_MIN_TEMPERATURE = 1e-3

MANUAL_BASELINE_TYPES = (
    "constant",
    "line",
    "poly",
    "gauss",
    "lor",
    "sin",
    "sigmoid",
    XAS_L23_BASELINE_TYPE,
)
AUTO_BASELINE_TYPES = (
    "constant",
    "line",
    "poly",
    "gauss",
    "lor",
    "voigt",
    "sin",
    "sigmoid",
    XAS_L23_BASELINE_TYPE,
    "exp",
    "dblexp",
    "dblexp_peak",
    "hillequation",
    "power",
    "log",
    "lognormal",
    "spline",
    "Chebyshev",
    "Chebyshev2",
    "Planck",
    "arc hull",
    "hull spline",
)


def _finite_xy(x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    return x_values, y_values, finite


def _unique_sorted_nodes(nodes: Iterable[tuple[float, float]]) -> np.ndarray:
    values = np.asarray(list(nodes), dtype=np.float64)
    if values.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    values = np.atleast_2d(values)
    finite = np.isfinite(values[:, 0]) & np.isfinite(values[:, 1])
    values = values[finite]
    if values.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    order = np.argsort(values[:, 0])
    values = values[order]
    unique_x: list[float] = []
    unique_y: list[float] = []
    for x_value in np.unique(values[:, 0]):
        matches = values[:, 0] == x_value
        unique_x.append(float(x_value))
        unique_y.append(float(np.median(values[matches, 1])))
    return np.column_stack((unique_x, unique_y)).astype(np.float64)


def _polynomial(x, y, degree: int) -> np.polynomial.Chebyshev:
    """The least-squares polynomial, fitted with x moved and scaled to −1 … 1:
    on energies of 700 eV and more the rounding of their powers spoiled it
    from order 5 to 7 on. And fitted as a sum of Chebyshev's polynomials, the
    same curve: the powers of −1 … 1 left 2e-6 of it to the rounding at order
    30. Evaluate this, not the coefficients. Of no higher order than the
    different x determine: with energies measured twice, one of many curves
    came out, far off between the points."""
    return np.polynomial.Chebyshev.fit(x, y, min(degree, np.unique(x).size - 1))


def _coefficients(polynomial: np.polynomial.Chebyshev) -> np.ndarray:
    """The coefficients for x itself, the highest power first."""
    found = polynomial.convert(kind=np.polynomial.Polynomial).coef  # without zeros at its end
    return np.pad(found, (0, polynomial.coef.size - found.size))[::-1]


def interpolate_baseline(
    x,
    nodes: Iterable[tuple[float, float]],
    *,
    method: str = "pchip",
    degree: int = 3,
) -> np.ndarray:
    """Return a baseline evaluated at ``x`` from anchor ``nodes``."""
    x_values = np.asarray(x, dtype=np.float64)
    node_array = _unique_sorted_nodes(nodes)
    if node_array.shape[0] == 0:
        return np.full(x_values.shape, np.nan, dtype=np.float64)
    if node_array.shape[0] == 1:
        return np.full(x_values.shape, node_array[0, 1], dtype=np.float64)

    node_x = node_array[:, 0]
    node_y = node_array[:, 1]
    mode = str(method or "pchip")
    if mode == "polynomial":
        fit_degree = min(max(0, int(degree)), node_x.size - 1)
        if fit_degree == 0:
            return np.full(x_values.shape, float(np.mean(node_y)))
        return _polynomial(node_x, node_y, fit_degree)(x_values)
    if mode == "linear" or node_x.size < 3:
        return np.interp(
            x_values,
            node_x,
            node_y,
            left=node_y[0],
            right=node_y[-1],
        ).astype(np.float64)
    return _spline_through(node_x, node_y, x_values)


def _spline_through(node_x, node_y, x_values) -> np.ndarray:
    """The spline (PCHIP) through the nodes at ``x_values``. Beyond the
    outermost nodes it goes on straight, with its slope there: the cubic of
    the last two nodes, followed on, was thousands off at the ends of a
    noisy flat curve where those two lay close together."""
    from scipy.interpolate import PchipInterpolator
    spline = PchipInterpolator(node_x, node_y)
    inside = np.clip(x_values, node_x[0], node_x[-1])
    values = spline(inside) + spline.derivative()(inside) * (x_values - inside)
    return np.asarray(values, dtype=np.float64)


def automatic_baseline_nodes(
    x,
    y,
    *,
    count: int = 8,
    percentile: float = 10.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Choose low-percentile anchor nodes over the selected x range."""
    x_values, y_values, finite = _finite_xy(x, y)
    if mask is not None:
        finite &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(finite) < 2:
        return np.empty((0, 2), dtype=np.float64)
    order = np.argsort(x_values[finite])
    xs = x_values[finite][order]
    ys = y_values[finite][order]
    count = max(2, min(int(count), xs.size))
    edges = np.linspace(float(xs[0]), float(xs[-1]), count + 1)
    nodes: list[tuple[float, float]] = []
    for index in range(count):
        if index == count - 1:
            inside = (xs >= edges[index]) & (xs <= edges[index + 1])
        else:
            inside = (xs >= edges[index]) & (xs < edges[index + 1])
        if not np.any(inside):
            continue
        bin_x = xs[inside]
        bin_y = ys[inside]
        level = float(np.nanpercentile(bin_y, float(percentile)))
        nearest = int(np.nanargmin(np.abs(bin_y - level)))
        nodes.append((float(bin_x[nearest]), float(bin_y[nearest])))
    if len(nodes) < 2:
        nodes = [(float(xs[0]), float(ys[0])), (float(xs[-1]), float(ys[-1]))]
    return _unique_sorted_nodes(nodes)


def _normalized_x(x_values: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    finite = x_values[np.isfinite(x_values)]
    if finite.size == 0:
        return np.zeros_like(x_values, dtype=np.float64), (0.0, 1.0)
    low = float(np.nanmin(finite))
    high = float(np.nanmax(finite))
    span = high - low
    if not np.isfinite(span) or span == 0.0:
        return np.zeros_like(x_values, dtype=np.float64), (low, high)
    return (x_values - low) / span, (low, high)


def _safe_width(value: float, unit: float = 1.0) -> float:
    value = abs(float(value))
    return max(value, 1e-6 * unit)


def _safe_exp(value) -> np.ndarray:
    return np.exp(np.clip(value, -80.0, 80.0))


def _atan_step(x_values, center: float, width: float) -> np.ndarray:
    values = np.asarray(x_values, dtype=np.float64)
    return 0.5 + np.arctan((values - float(center)) / _safe_width(width)) / np.pi


def xas_l23_background(
    x_values,
    offset: float,
    slope: float,
    amplitude: float,
    l3_center: float,
    splitting: float,
    width: float,
    *,
    ratio: float = 2.0,
) -> np.ndarray:
    """Return a linear plus double-arctangent L2,3 XAS continuum step."""
    values = np.asarray(x_values, dtype=np.float64)
    ratio_value = max(float(ratio), 1e-6)
    l3_fraction = ratio_value / (ratio_value + 1.0)
    l2_fraction = 1.0 / (ratio_value + 1.0)
    l2_center = float(l3_center) + _safe_width(splitting)
    step = (
        l3_fraction * _atan_step(values, float(l3_center), float(width))
        + l2_fraction * _atan_step(values, l2_center, float(width))
    )
    return (
        float(offset)
        + float(slope) * values
        + float(amplitude) * step
    ).astype(np.float64)


def _second_kind_cheb_vander(x_values: np.ndarray, degree: int) -> np.ndarray:
    degree = max(0, int(degree))
    result = np.ones((x_values.size, degree + 1), dtype=np.float64)
    if degree >= 1:
        result[:, 1] = 2.0 * x_values
    for index in range(2, degree + 1):
        result[:, index] = 2.0 * x_values * result[:, index - 1] - result[:, index - 2]
    return result


def _model_values(kind: str, t, *coef) -> np.ndarray:
    t_values = np.asarray(t, dtype=np.float64)
    kind = str(kind)
    if kind == "constant":
        return np.full(t_values.shape, float(coef[0]), dtype=np.float64)
    if kind == "line":
        return coef[0] + coef[1] * t_values
    if kind == "gauss":
        return coef[0] + coef[1] * _safe_exp(-((t_values - coef[2]) / _safe_width(coef[3])) ** 2)
    if kind == "lor":
        return coef[0] + coef[1] / (1.0 + ((t_values - coef[2]) / _safe_width(coef[3])) ** 2)
    if kind == "voigt":
        sigma = _safe_width(coef[3])
        gamma = _safe_width(coef[4])
        scale = sigma * np.sqrt(2.0)
        # Divided by its value at the centre, so that coef[1] is the height
        # of the peak wherever the curve is evaluated. (Divided by the
        # largest of the points given, a fit with the peak left out came out
        # higher everywhere else.)
        profile = np.real(wofz(((t_values - coef[2]) + 1j * gamma) / scale)) / np.real(
            wofz(1j * gamma / scale)
        )
        return coef[0] + coef[1] * profile
    if kind == "sin":
        return coef[0] + coef[1] * np.sin(coef[2] * t_values + coef[3])
    if kind == "sigmoid":
        return coef[0] + coef[1] / (
            1.0 + _safe_exp(-(t_values - coef[2]) / _safe_width(coef[3]))
        )
    if kind == XAS_L23_BASELINE_TYPE:
        return xas_l23_background(
            t_values,
            coef[0],
            coef[1],
            coef[2],
            coef[3],
            coef[4],
            coef[5],
            ratio=2.0,
        )
    if kind == "exp":
        return coef[0] + coef[1] * _safe_exp(-coef[2] * t_values)
    if kind == "dblexp":
        return (
            coef[0]
            + coef[1] * _safe_exp(-coef[2] * t_values)
            + coef[3] * _safe_exp(-coef[4] * t_values)
        )
    if kind == "dblexp_peak":
        left = np.maximum(t_values - coef[4], 0.0)
        return coef[0] + coef[1] * (
            -_safe_exp(-left / _safe_width(coef[2]))
            + _safe_exp(-left / _safe_width(coef[3]))
        )
    if kind == "hillequation":
        x_positive = np.clip(t_values, 1e-9, None)
        hill = np.clip(coef[2], 0.1, 10.0)
        half = _safe_width(coef[3])
        numerator = x_positive**hill
        return coef[0] + (coef[1] - coef[0]) * (
            numerator / (numerator + half**hill)
        )
    if kind == "power":
        return coef[0] + coef[1] * np.clip(t_values, 1e-9, None) ** coef[2]
    if kind == "log":
        return coef[0] + coef[1] * np.log(np.clip(t_values, 1e-9, None))
    if kind == "lognormal":
        x_positive = np.clip(t_values, 1e-9, None)
        center = np.clip(coef[2], 1e-6, 1.0)
        sigma = _safe_width(coef[3])
        return coef[0] + coef[1] * _safe_exp(-(np.log(x_positive / center) / sigma) ** 2)
    if kind == "Planck":
        temperature = max(float(coef[2]), PLANCK_MIN_TEMPERATURE)
        x_positive = np.clip(t_values, 1e-4, None)
        # Divided by the curve's own maximum, at 1/(x T) = PLANCK_PEAK, so
        # that coef[1] is its height wherever it is evaluated.
        peak = PLANCK_PEAK**5 * temperature**5 / np.expm1(PLANCK_PEAK)
        profile = 1.0 / (x_positive**5 * (_safe_exp(1.0 / (x_positive * temperature)) - 1.0))
        return coef[0] + coef[1] * profile / peak
    raise ValueError(f"Unsupported baseline model: {kind}")


def _initial_fit_guess(kind: str, x, y) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    if np.count_nonzero(finite) == 0:
        return np.array([0.0], dtype=np.float64), None
    xs = x_values[finite]
    ys = y_values[finite]
    low = float(np.nanpercentile(ys, 10.0))
    high = float(np.nanpercentile(ys, 90.0))
    median = float(np.nanmedian(ys))
    amplitude = high - low
    if not np.isfinite(amplitude) or amplitude == 0.0:
        amplitude = float(np.nanmax(ys) - np.nanmin(ys)) or 1.0
    peak_index = int(np.nanargmax(np.abs(ys - median)))
    center = float(xs[peak_index])
    width = 0.2
    kind = str(kind)
    if kind == "constant":
        return np.array([median]), None
    if kind == "line":
        return np.array([median, 0.0]), None
    if kind in {"gauss", "lor", "lognormal"}:
        return np.array([low, amplitude, center, width]), None
    if kind == "voigt":
        return np.array([low, amplitude, center, width, width]), None
    if kind == "sin":
        return np.array([median, amplitude / 2.0, 2.0 * np.pi, 0.0]), None
    if kind == "sigmoid":
        return np.array([low, amplitude, 0.5, 0.1]), None
    if kind == XAS_L23_BASELINE_TYPE:
        center = 0.35
        if xs.size >= 5:
            try:
                gradient = np.gradient(ys, xs)
                edge_index = int(np.nanargmax(np.abs(gradient)))
                center = float(np.clip(xs[edge_index], 0.05, 0.9))
            except Exception as exc:
                LOGGER.debug(
                    "Could not estimate XAS edge from gradient; using default.",
                    exc_info=True,
                )
                center = 0.35
        splitting = min(0.3, max(0.05, 0.75 - center))
        width = min(0.08, max(0.01, splitting / 8.0))
        return (
            np.array([low, 0.0, amplitude, center, splitting, width]),
            (
                np.array([-np.inf, -np.inf, -np.inf, 0.0, 1e-6, 1e-6]),
                np.array([np.inf, np.inf, np.inf, 1.0, 1.0, 0.5]),
            ),
        )
    if kind == "exp":
        return np.array([low, amplitude, 1.0]), None
    if kind == "dblexp":
        return np.array([low, amplitude / 2.0, 1.0, amplitude / 2.0, 5.0]), None
    if kind == "dblexp_peak":
        return np.array([low, amplitude, 0.08, 0.25, center]), None
    if kind == "hillequation":
        half = float(xs[int(np.nanargmin(np.abs(ys - 0.5 * (low + high))))])
        return np.array([low, high, 2.0, max(half, 0.05)]), None
    if kind == "power":
        return np.array([low, amplitude, 1.0]), None
    if kind == "log":
        return np.array([median, amplitude]), None
    if kind == "Planck":
        # Start with the curve's top where the data peak, at
        # t = 1/(PLANCK_PEAK T). (It started at T = 0.1, below the floor of
        # 1 the curve had then, so the fit could never change T.)
        top = float(xs[int(np.nanargmax(ys))])
        temperature = 1.0 / (PLANCK_PEAK * min(max(top, 0.02), 1.0))
        return (
            np.array([low, amplitude, temperature]),
            (
                np.array([-np.inf, -np.inf, PLANCK_MIN_TEMPERATURE]),
                np.array([np.inf, np.inf, np.inf]),
            ),
        )
    return np.array([median]), None


# The powers of the unit of x in the coefficients (none in the other models).
_X_POWERS = {
    "gauss": (0, 0, 1, 1), "lor": (0, 0, 1, 1), "sin": (0, 0, -1, 0), "sigmoid": (0, 0, 1, 1),
}
# The coefficients in the unit of y; in the other models the first two.
_Y_COEFFICIENTS = {XAS_L23_BASELINE_TYPE: (0, 1, 2), "dblexp": (0, 1, 3)}


class _NotSettled(ValueError):
    """The solver gave up on its way; ``coefficients``: where it had come."""

    def __init__(self, kind: str, coefficients: np.ndarray) -> None:
        super().__init__(
            f"The fit of {kind} did not settle: take another number of iterations, other fit points or another type."
        )
        self.coefficients = coefficients


def _fit_coefficients(model, kind: str, x, y, p0, bounds, *, maxfev: int) -> np.ndarray:
    """``curve_fit`` of ``model``, in a unit of the data's own size."""
    from scipy.optimize import curve_fit, least_squares
    if np.unique(x).size < len(p0):  # one of many curves came out, or the start
        raise ValueError(f"{kind} needs fit points at {len(p0)} different x or more.")
    # With bounds the solver does not scale the coefficients itself: counts of
    # 1e3 ended away from the least-squares fit, differently in every unit.
    unit = fit_unit(y)
    units = np.ones(len(p0))
    units[list(_Y_COEFFICIENTS.get(kind, (0, 1)))] = unit
    low, high = bounds if bounds is not None else (-np.inf, np.inf)
    try:
        coeffs, _cov = curve_fit(
            model, x, y / unit, p0=p0 / units, bounds=(low / units, high / units), maxfev=maxfev
        )
    except RuntimeError as error:
        # It creeps along where the coefficients hardly change the curve.
        reached = least_squares(
            lambda coeffs: model(x, *coeffs) - y / unit, p0 / units, bounds=(low / units, high / units), max_nfev=200
        )
        raise _NotSettled(kind, reached.x * units) from error
    except ValueError as error:
        LOGGER.debug("The baseline fit of %s failed.", kind, exc_info=True)
        raise ValueError(
            f"{kind} could not be fitted to these points: take other fit points or another type."
        ) from error
    return coeffs * units


def _fit_model_baseline(
    x,
    y,
    *,
    kind: str,
    degree: int = 3,
    mask: np.ndarray | None = None,
    smoothing: float = 0.0,
) -> tuple[np.ndarray, dict]:
    from scipy.interpolate import UnivariateSpline
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    fit_mask = np.isfinite(x_values) & np.isfinite(y_values)
    if mask is not None:
        fit_mask &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(fit_mask) < 2:
        raise ValueError("Not enough finite fit points.")
    t_all, _x_range = _normalized_x(x_values)
    t_fit = t_all[fit_mask]
    y_fit = y_values[fit_mask]
    order = np.argsort(t_fit)
    t_fit = t_fit[order]
    y_fit = y_fit[order]
    if smoothing > 0 and y_fit.size > 3:
        y_fit = gaussian_filter1d(y_fit, sigma=max(0.25, float(smoothing) / 2.0), mode="nearest")

    kind = str(kind)
    # No higher order than the different x determine (see _polynomial).
    different = np.unique(t_fit).size
    degree = min(max(0, int(degree)), different - 1)
    if kind == "constant":
        value = float(np.nanmedian(y_fit))
        return np.full(x_values.shape, value, dtype=np.float64), {"coefficients": [value]}
    if kind == "line":
        coeffs = np.polyfit(t_fit, y_fit, min(1, different - 1))
        return np.polyval(coeffs, t_all), {"coefficients": coeffs.tolist()}
    if kind == "poly":
        # (np.polyfit on t from 0 to 1 is no least-squares fit any more above
        # order 17 or so: another curve than Chebyshev's of the same order.)
        polynomial = _polynomial(t_fit, y_fit, degree)
        return polynomial(t_all), {"coefficients": _coefficients(polynomial).tolist()}
    if kind == "spline":
        t_once, y_once = each_energy_once(t_fit, y_fit)
        if t_once.size < 4:
            return _fit_model_baseline(x, y, kind="line", mask=mask)
        smooth = max(0.0, float(smoothing)) * y_fit.size
        if smooth <= np.sum((y_fit - y_once[np.searchsorted(t_once, t_fit)]) ** 2):
            # Closer than the values at one x are to each other no curve comes:
            # it goes through their means. (SciPy gave no numbers.)
            t_fit, y_fit, smooth = t_once, y_once, 0.0
        spline = UnivariateSpline(t_fit, y_fit, s=smooth)
        return np.asarray(spline(t_all), dtype=np.float64), {
            "smoothing": float(smoothing)
        }
    if kind in {"Chebyshev", "Chebyshev2"}:
        rel_fit = 2.0 * t_fit - 1.0
        rel_all = 2.0 * t_all - 1.0
        if kind == "Chebyshev":
            coeffs = np.polynomial.chebyshev.chebfit(rel_fit, y_fit, degree)
            baseline = np.polynomial.chebyshev.chebval(rel_all, coeffs)
        else:
            matrix = _second_kind_cheb_vander(rel_fit, degree)
            coeffs, *_ = np.linalg.lstsq(matrix, y_fit, rcond=None)
            baseline = _second_kind_cheb_vander(rel_all, degree) @ coeffs
        return np.asarray(baseline, dtype=np.float64), {"coefficients": coeffs.tolist()}

    p0, bounds = _initial_fit_guess(kind, t_fit, y_fit)
    fit_func = lambda values, *coef: _model_values(kind, values, *coef)
    if kind in {"exp", "power", "hillequation"}:
        # These rise or fall; the fit does not find the way from one to the
        # other. Of both starts the one nearer to the data.
        first, second = p0[:2]
        ends = [second, first] if kind == "hillequation" else [first + second, -second]
        p0 = min(
            (p0, np.concatenate([ends, p0[2:]])),
            key=lambda start: float(np.sum((fit_func(t_fit, *start) - y_fit) ** 2)),
        )
    doubt = None
    try:
        coeffs = _fit_coefficients(fit_func, kind, t_fit, y_fit, p0, bounds, maxfev=20000)
    except _NotSettled as error:
        coeffs, doubt = error.coefficients, error
    baseline = fit_func(t_all, *coeffs)
    if not np.all(np.isfinite(baseline)):
        raise ValueError(f"{kind} fit produced non-finite values.")
    return np.asarray(baseline, dtype=np.float64), {"coefficients": coeffs.tolist(), "not_settled": doubt}


def _hull_indices(x_values: np.ndarray, y_values: np.ndarray, *, upper: bool = False) -> np.ndarray:
    order = np.argsort(x_values)
    xs = x_values[order]
    ys = y_values[order]
    if upper:
        ys_work = -ys
    else:
        ys_work = ys
    hull: list[int] = []
    for local_index, (x_value, y_value) in enumerate(zip(xs, ys_work, strict=True)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (xs[i2] - xs[i1]) * (y_value - ys_work[i1]) - (
                ys_work[i2] - ys_work[i1]
            ) * (x_value - xs[i1])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(local_index)
    return order[np.asarray(hull, dtype=int)]


def hull_baseline(
    x,
    y,
    *,
    depth: float = 0.0,
    smoothing: float = 0.0,
    negative_peaks: bool = False,
    spline: bool = False,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    fit_mask = np.isfinite(x_values) & np.isfinite(y_values)
    if mask is not None:
        fit_mask &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(fit_mask) < 2:
        raise ValueError("Not enough finite fit points.")
    xs = x_values[fit_mask]
    ys = y_values[fit_mask]
    outward = -1.0 if negative_peaks else 1.0  # the hull's own side first
    order = np.lexsort((outward * ys, xs))
    xs, ys = xs[order], ys[order]
    if smoothing > 0 and ys.size > 3:
        ys = gaussian_filter1d(ys, sigma=max(0.25, float(smoothing) / 2.0), mode="nearest")
    # An energy measured twice counts with its outermost value: at the ends of
    # the range the hull stood on the other one, beyond a point.
    order = np.lexsort((outward * ys, xs))
    order = order[np.r_[True, np.diff(xs[order]) > 0.0]]
    xs, ys = xs[order], ys[order]
    span = float(xs[-1] - xs[0]) or 1.0
    arc = float(depth) * ((xs - xs[0]) ** 2) / ((span / 2.0) ** 2)
    hull_y_source = ys + arc
    indices = _hull_indices(xs, hull_y_source, upper=bool(negative_peaks))
    hull_x = xs[indices]
    hull_y = hull_y_source[indices]
    if negative_peaks:
        # Upper hull was found against the arced data directly.
        pass
    if hull_x.size < 2:
        raise ValueError("Hull baseline needs at least two hull vertices.")
    if spline and hull_x.size >= 3:
        baseline = _spline_through(hull_x, ys[indices], x_values)
    else:
        baseline = np.interp(
            x_values,
            hull_x,
            hull_y,
            left=hull_y[0],
            right=hull_y[-1],
        )
        arc_all = float(depth) * ((x_values - xs[0]) ** 2) / ((span / 2.0) ** 2)
        baseline = baseline - arc_all
    rising = np.argsort(x_values, kind="stable")  # np.interp needs it so
    nodes = np.column_stack(
        (
            hull_x,
            ys[indices] if spline else np.interp(hull_x, x_values[rising], baseline[rising]),
        )
    )
    return np.asarray(baseline, dtype=np.float64), nodes.astype(np.float64)


def automatic_fit_baseline(
    x,
    y,
    *,
    kind: str,
    degree: int = 3,
    iterations: int = 40,
    smoothing: float = 0.0,
    negative_peaks: bool = False,
    use_hull_start: bool = False,
    depth: float = 0.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Approximate Igor Baselines' automatic iterative baseline mode."""
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    kind = str(kind)
    if kind in {"arc hull", "hull spline"}:
        baseline, nodes = hull_baseline(
            x_values,
            y_values,
            depth=depth,
            smoothing=smoothing,
            negative_peaks=negative_peaks,
            spline=kind == "hull spline",
            mask=mask,
        )
        return baseline, {
            "iterations": 1,
            "nodes": nodes.tolist(),
            "fit_kind": kind,
        }

    fit_mask = np.isfinite(x_values) & np.isfinite(y_values)
    if mask is not None:
        fit_mask &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(fit_mask) < 2:
        raise ValueError("Not enough finite fit points.")
    working = y_values.copy()
    if smoothing > 0 and np.count_nonzero(fit_mask) > 3:
        working[fit_mask] = gaussian_filter1d(
            working[fit_mask],
            sigma=max(0.25, float(smoothing) / 2.0),
            mode="nearest",
        )
    if use_hull_start:
        try:
            hull, _nodes = hull_baseline(
                x_values,
                working,
                depth=depth,
                smoothing=0.0,
                negative_peaks=negative_peaks,
                spline=False,
                mask=fit_mask,
            )
            working[fit_mask] = hull[fit_mask]
        except ValueError:
            pass

    iterations = max(1, min(int(iterations), 100))
    unchanged = 1e-10 * min(1.0, fit_unit(y_values[fit_mask]))
    previous_changed: int | None = None
    baseline = np.full(y_values.shape, np.nan, dtype=np.float64)
    fit_details: dict = {}
    used_iterations = 0
    for index in range(iterations):
        baseline, fit_details = _fit_model_baseline(
            x_values,
            working,
            kind=kind,
            degree=degree,
            mask=fit_mask,
            smoothing=0.0,
        )
        residual = working - baseline
        factor = 0.5 if index < 8 else 0.0
        if use_hull_start and index == 0:
            factor = 0.1
        if negative_peaks:
            offset = max(0.0, -factor * float(np.nanmin(residual[fit_mask])))
            updated = np.where(working + offset < baseline, baseline, working)
        else:
            offset = max(0.0, factor * float(np.nanmax(residual[fit_mask])))
            updated = np.where(working - offset > baseline, baseline, working)
        updated[~fit_mask] = working[~fit_mask]
        changed = int(np.count_nonzero(np.abs(updated[fit_mask] - working[fit_mask]) > unchanged))
        working = updated
        used_iterations = index + 1
        # A step may stop short on the way there: the next one fits again.
        if index > 12 and previous_changed is not None and not fit_details.get("not_settled"):
            if changed == 0 or abs(changed - previous_changed) <= max(1, int(0.005 * max(previous_changed, 1))):
                break
        previous_changed = changed
    if doubt := fit_details.pop("not_settled", None):
        raise doubt
    fit_details.update(
        {
            "iterations": used_iterations,
            "fit_kind": kind,
            "negative_peaks": bool(negative_peaks),
            "use_hull_start": bool(use_hull_start),
        }
    )
    return baseline, fit_details


class BaselineSubtractionWindow(KeepsItsCurve, QMainWindow):
    """Interactive one-dimensional baseline subtraction tool."""

    result_ready = pyqtSignal(object, object, str, object)
    closed = pyqtSignal(object)

    def __init__(
        self,
        x,
        y,
        *,
        source_name: str = "profile",
        x_label: str = "x",
        y_label: str = "Signal",
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1120, 720)
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()
        self._source_name = str(source_name or "profile")
        self._x_label = str(x_label or "x")
        self._y_label = str(y_label or "Signal")
        self._nodes = np.empty((0, 2), dtype=np.float64)
        self._added_nodes: list[tuple[float, float]] = []  # by clicks, the last at the end
        self._nodes_by_hand = False  # dragged, added or removed since they were placed
        # Of the Nodes and the Manual tab: their nodes, and whether by hand.
        self._tab_nodes: dict[str, tuple[np.ndarray, bool]] = {}
        self._tab_shown = "nodes"
        self._nodes_mask = np.zeros(self._x.shape, dtype=bool)  # the points they were placed on
        self._node_items: list[pg.TargetItem] = []
        self._mask_regions: list[pg.LinearRegionItem] = []
        # Of each region: its edges where the view has them, and their x.
        self._placed_edges: dict[pg.LinearRegionItem, tuple[list[float], list[float]]] = {}
        self._baseline = np.full(self._y.shape, np.nan, dtype=np.float64)
        self._fit_details: dict = {}
        self._manual_fit_result: tuple[np.ndarray, dict] | None = None
        self._updating_node_positions = False
        self._baseline_refresh_rebuild_nodes = False
        self._baseline_refresh_timer = QTimer(self)
        self._baseline_refresh_timer.setSingleShot(True)
        self._baseline_refresh_timer.setInterval(45)
        self._baseline_refresh_timer.timeout.connect(
            self._run_scheduled_baseline_refresh
        )
        self.setWindowTitle(f"Baseline Controls - {self._source_name}")

        central = QWidget(self)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        controls = self._build_controls()
        outer.addWidget(controls)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.plot_widget = pg.PlotWidget(axisItems=look_axes())
        add_corner_copy_button(self.plot_widget)
        apply_plot_theme(self.plot_widget)
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.setLabel("left", self._y_label)
        show_grid(self.plot_widget)
        legend = self.plot_widget.addLegend(offset=(8, 8))
        self.data_curve = self.plot_widget.plot(
            self._x,
            self._y,
            pen=pg.mkPen("#202020", width=2),
            connect="finite",
            name="Data",
        )
        self.baseline_curve = self.plot_widget.plot(
            [],
            [],
            pen=pg.mkPen("#d32f2f", width=2.5),
            connect="finite",
            name="Baseline",
        )

        self.residual_plot = pg.PlotWidget(axisItems=look_axes())
        add_corner_copy_button(self.residual_plot)
        apply_plot_theme(self.residual_plot)
        self.residual_plot.setLabel("bottom", self._x_label)
        self.residual_plot.setLabel("left", "Data - baseline")
        show_grid(self.residual_plot)
        self.residual_curve = self.residual_plot.plot(
            [],
            [],
            pen=pg.mkPen("#1976d2", width=1.8),
            connect="finite",
        )
        self.looks = [
            GraphLook(self, self.plot_widget.getPlotItem(), legend=legend, legend_usual=lambda: False),
            GraphLook(self, self.residual_plot.getPlotItem()),
        ]
        splitter.addWidget(self.plot_widget)
        splitter.addWidget(self.residual_plot)
        splitter.setSizes([460, 210])
        outer.addWidget(splitter, stretch=1)
        self.setCentralWidget(central)

        # The graph's view holds the log10 of the values on a log axis; the
        # nodes and the regions are kept in the data's values.
        self._log = log_axes(self.plot_widget.plotItem)
        self._log_watcher = LogModeWatcher(self.plot_widget.plotItem, self._log_axes_changed)
        self.subrange_region = pg.LinearRegionItem(
            orientation="vertical",
            brush=pg.mkBrush(46, 125, 50, 30),
            pen=pg.mkPen("#2e7d32", width=1.6),
            movable=True,
        )
        self.subrange_region.setZValue(20)
        self._place_region(self.subrange_region, self._initial_region())
        self.subrange_region.sigRegionChanged.connect(self._subrange_moved)
        self.plot_widget.scene().sigMouseClicked.connect(
            self._plot_mouse_clicked
        )

        self._auto_nodes()
        self.plot_widget.autoRange()
        self.residual_plot.autoRange()

    def _build_controls(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        title = QLabel("Baseline Controls")
        set_label_role(title, "title")
        layout.addWidget(title)
        source = plain_label(self._source_name)
        source.setWordWrap(True)
        set_label_role(source, "hint")
        layout.addWidget(source)
        layout.addWidget(self._build_changed_note())

        self.mode_tabs = QTabWidget()
        self.mode_tabs.setDocumentMode(True)

        auto_page = QWidget()
        auto_layout = QFormLayout(auto_page)
        auto_layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.cmb_auto_type = QComboBox()
        self.cmb_auto_type.addItems(AUTO_BASELINE_TYPES)
        self.cmb_auto_type.setCurrentText("arc hull")
        self.spin_auto_degree = QSpinBox()
        self.spin_auto_degree.setRange(0, 30)
        self.spin_auto_degree.setValue(3)
        self.spin_auto_iterations = QSpinBox()
        self.spin_auto_iterations.setRange(1, 100)
        self.spin_auto_iterations.setValue(40)
        self.spin_auto_smoothing = QDoubleSpinBox()
        self.spin_auto_smoothing.setRange(0.0, 32767.0)
        self.spin_auto_smoothing.setDecimals(2)
        self.spin_auto_smoothing.setValue(0.0)
        self.spin_auto_depth = CompactDoubleSpinBox()
        self.spin_auto_depth.setRange(-1.0e12, 1.0e12)
        # Room for a spectrum in A: with six decimals no depth was one.
        self.spin_auto_depth.setDecimals(18)
        self.spin_auto_depth.setValue(0.0)
        finite = self._y[np.isfinite(self._y)]
        spread = float(np.ptp(finite)) if finite.size else 0.0
        self.spin_auto_depth.setSingleStep(
            1.0 if spread == 0.0 or spread >= 10.0 else 10.0 ** (np.floor(np.log10(spread)) - 1.0)
        )
        self.spin_auto_depth.setToolTip(
            "Arc hull: how far the baseline may bend towards the data between "
            "its ends, in the data's units. Above 0 for peaks, below 0 for "
            "negative peaks (ticking Negative peaks changes its sign)"
        )
        self.chk_auto_negative = QCheckBox("Negative peaks")
        self.chk_auto_hull = QCheckBox("Use convex hull at start")
        auto_layout.addRow("Baseline type", self.cmb_auto_type)
        auto_layout.addRow("Order", self.spin_auto_degree)
        auto_layout.addRow("Iterations", self.spin_auto_iterations)
        auto_layout.addRow("Pre-smooth", self.spin_auto_smoothing)
        auto_layout.addRow("Arc depth", self.spin_auto_depth)
        auto_layout.addRow(self.chk_auto_negative)
        auto_layout.addRow(self.chk_auto_hull)
        self.mode_tabs.addTab(auto_page, "Auto")

        manual_page = QWidget()
        manual_layout = QFormLayout(manual_page)
        manual_layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.cmb_manual_type = QComboBox()
        self.cmb_manual_type.addItems(MANUAL_BASELINE_TYPES)
        self.spin_manual_degree = QSpinBox()
        self.spin_manual_degree.setRange(0, 9)
        self.spin_manual_degree.setValue(1)
        self.spin_manual_cycles = QDoubleSpinBox()
        self.spin_manual_cycles.setRange(0.0, 1000.0)
        self.spin_manual_cycles.setDecimals(2)
        self.spin_manual_cycles.setValue(0.0)
        self.spin_manual_xas_split = QDoubleSpinBox()
        self.spin_manual_xas_split.setRange(0.001, 1.0e6)
        self.spin_manual_xas_split.setDecimals(3)
        self.spin_manual_xas_split.setSingleStep(0.1)
        self.spin_manual_xas_split.setValue(13.0)
        self.spin_manual_xas_width = QDoubleSpinBox()
        self.spin_manual_xas_width.setRange(0.001, 1.0e6)
        self.spin_manual_xas_width.setDecimals(3)
        self.spin_manual_xas_width.setSingleStep(0.1)
        self.spin_manual_xas_width.setValue(0.6)
        per_unit = ev_per_unit(self._x_label)
        if per_unit != 1.0:
            # 13 and 0.6 eV on an axis in keV too (13 keV drew a flat line).
            for spin in (self.spin_manual_xas_split, self.spin_manual_xas_width):
                spin.setDecimals(6)
                spin.setMinimum(0.001 / per_unit)
                spin.setSingleStep(0.1 / per_unit)
            self.spin_manual_xas_split.setValue(13.0 / per_unit)
            self.spin_manual_xas_width.setValue(0.6 / per_unit)
        self.spin_manual_xas_ratio = QDoubleSpinBox()
        self.spin_manual_xas_ratio.setRange(0.01, 100.0)
        self.spin_manual_xas_ratio.setDecimals(2)
        self.spin_manual_xas_ratio.setSingleStep(0.1)
        self.spin_manual_xas_ratio.setValue(2.0)
        self.btn_fit_manual = ToolButton("Fit", "run", tooltip="Fit baseline")
        self.btn_reset_manual = ToolButton(
            "Reset nodes", "restore", tooltip="Reset manual nodes"
        )
        manual_note = QLabel(
            "Drag yellow nodes to set the initial baseline. Fit baseline "
            "refines the current function from those nodes."
        )
        manual_note.setWordWrap(True)
        set_label_role(manual_note, "hint")
        manual_layout.addRow("Baseline type", self.cmb_manual_type)
        manual_layout.addRow("Polynomial order", self.spin_manual_degree)
        manual_layout.addRow("Sine cycles", self.spin_manual_cycles)
        manual_layout.addRow("L2-L3 split", self.spin_manual_xas_split)
        manual_layout.addRow("Step width", self.spin_manual_xas_width)
        manual_layout.addRow("L3:L2 ratio", self.spin_manual_xas_ratio)
        manual_toolbar = Toolbar()
        manual_toolbar.add_group(self.btn_fit_manual, self.btn_reset_manual)
        manual_layout.addRow(manual_toolbar)
        manual_layout.addRow(manual_note)
        self.mode_tabs.addTab(manual_page, "Manual")

        nodes_page = QWidget()
        nodes_layout = QVBoxLayout(nodes_page)
        nodes_layout.setContentsMargins(0, 0, 0, 0)
        nodes_layout.setSpacing(8)

        fit_group = QGroupBox("Fit")
        fit_layout = QFormLayout(fit_group)
        fit_layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Spline through nodes", "pchip")
        self.cmb_method.addItem("Linear through nodes", "linear")
        self.cmb_method.addItem("Polynomial through nodes", "polynomial")
        self.cmb_method.setMinimumWidth(210)
        self.spin_degree = QSpinBox()
        self.spin_degree.setRange(0, 9)
        self.spin_degree.setValue(3)
        self.spin_nodes = QSpinBox()
        self.spin_nodes.setRange(2, 80)
        self.spin_nodes.setValue(8)
        self.spin_percentile = QDoubleSpinBox()
        self.spin_percentile.setRange(0.0, 50.0)
        self.spin_percentile.setDecimals(1)
        self.spin_percentile.setValue(10.0)
        self.spin_percentile.setSuffix(" %")
        fit_layout.addRow("Method", self.cmb_method)
        fit_layout.addRow("Polynomial order", self.spin_degree)
        fit_layout.addRow("Auto nodes", self.spin_nodes)
        fit_layout.addRow("Low percentile", self.spin_percentile)
        nodes_layout.addWidget(fit_group)

        node_group = QGroupBox("Nodes")
        node_layout = QVBoxLayout(node_group)
        node_layout.setSpacing(4)
        self.btn_auto_nodes = ToolButton("Auto nodes", "presets")
        self.btn_add_node = ToolButton("Add node", "pin", checkable=True)
        self.btn_remove_last = ToolButton("Remove last", "cancel")
        self.btn_reset_nodes = ToolButton("Reset", "restore", tooltip="Reset nodes")
        node_toolbar = Toolbar()
        node_toolbar.add_group(
            self.btn_auto_nodes,
            self.btn_add_node,
            self.btn_remove_last,
            self.btn_reset_nodes,
        )
        node_layout.addWidget(node_toolbar)
        node_note = QLabel(
            "Drag yellow nodes to shape the baseline. With Add Node active, "
            "click the plot to insert a node; Shift-click removes the nearest "
            "node."
        )
        node_note.setWordWrap(True)
        set_label_role(node_note, "hint")
        node_layout.addWidget(node_note)
        nodes_layout.addWidget(node_group)
        self.mode_tabs.addTab(nodes_page, "Nodes")
        self.mode_tabs.setCurrentIndex(2)
        layout.addWidget(self.mode_tabs)

        mask_group = QGroupBox("Mask")
        mask_layout = QVBoxLayout(mask_group)
        self.chk_use_masks = QCheckBox("Use mask regions")
        self.cmb_mask_mode = QComboBox()
        self.cmb_mask_mode.addItem("Exclude regions from fit", "exclude")
        self.cmb_mask_mode.addItem("Use only regions for fit", "include")
        self.btn_add_mask = ToolButton("Add mask", "grid")
        self.btn_clear_masks = ToolButton("Clear masks", "clear")
        mask_layout.addWidget(self.chk_use_masks)
        mask_layout.addWidget(self.cmb_mask_mode)
        mask_toolbar = Toolbar()
        mask_toolbar.add_group(self.btn_add_mask, self.btn_clear_masks)
        mask_layout.addWidget(mask_toolbar)
        layout.addWidget(mask_group)

        range_group = QGroupBox("Subrange")
        range_layout = QVBoxLayout(range_group)
        self.chk_subrange = QCheckBox("Fit and subtract selected x range")
        self.btn_reset_subrange = ToolButton(
            "Reset range", "restore", tooltip="Reset subrange"
        )
        range_layout.addWidget(self.chk_subrange)
        range_toolbar = Toolbar()
        range_toolbar.add_group(self.btn_reset_subrange)
        range_layout.addWidget(range_toolbar)
        layout.addWidget(range_group)

        output_group = QGroupBox("Output")
        output_layout = QVBoxLayout(output_group)
        self.btn_save_corrected = ToolButton(
            "Subtract", "check", primary=True,
            tooltip="Subtract the baseline and save the result",
        )
        self.btn_save_baseline = ToolButton(
            "Save baseline", "save", tooltip="Save the baseline to the Data Browser"
        )
        output_toolbar = Toolbar()
        output_toolbar.add_end(self.btn_save_baseline, self.btn_save_corrected)
        output_layout.addWidget(output_toolbar)
        layout.addWidget(output_group)

        self.status_label = plain_label()
        self.status_label.setWordWrap(True)
        set_label_role(self.status_label, "hint")
        layout.addWidget(self.status_label)
        layout.addStretch()

        for spin in (
            self.spin_auto_degree,
            self.spin_auto_iterations,
            self.spin_auto_smoothing,
            self.spin_auto_depth,
            self.spin_manual_degree,
            self.spin_manual_cycles,
            self.spin_manual_xas_split,
            self.spin_manual_xas_width,
            self.spin_manual_xas_ratio,
            self.spin_degree,
            self.spin_nodes,
            self.spin_percentile,
        ):
            spin.setKeyboardTracking(False)

        self.mode_tabs.currentChanged.connect(self._mode_tab_changed)
        for widget in (
            self.cmb_auto_type,
            self.spin_auto_degree,
            self.spin_auto_iterations,
            self.spin_auto_smoothing,
            self.spin_auto_depth,
        ):
            if widget is self.cmb_auto_type:
                widget.currentIndexChanged.connect(
                    lambda _index: self._auto_type_changed()
                )
            else:
                widget.valueChanged.connect(self._schedule_baseline_refresh)
        # As Igor's Baselines: reversing the direction of the peaks reverses
        # the arc's depth, so the hull keeps bending towards the data (with
        # the same depth it bent away, further off the more depth it had).
        self.chk_auto_negative.clicked.connect(self._reverse_arc_depth)
        self.chk_auto_negative.toggled.connect(self._schedule_baseline_refresh)
        self.chk_auto_hull.toggled.connect(self._auto_option_changed)
        self.cmb_manual_type.currentIndexChanged.connect(
            lambda _index: self._manual_type_changed()
        )
        self.spin_manual_degree.valueChanged.connect(
            lambda _value: self._manual_degree_changed()
        )
        for widget in (
            self.spin_manual_cycles,
            self.spin_manual_xas_split,
            self.spin_manual_xas_width,
            self.spin_manual_xas_ratio,
        ):
            widget.valueChanged.connect(
                lambda _value: self._manual_parameter_changed()
            )
        self.btn_fit_manual.clicked.connect(self._fit_manual_baseline)
        self.btn_reset_manual.clicked.connect(self._reset_manual_nodes)
        self.cmb_method.currentIndexChanged.connect(self._nodes_method_changed)
        self.spin_degree.valueChanged.connect(self._nodes_method_changed)
        self.spin_percentile.valueChanged.connect(lambda _value: self._auto_nodes())
        self.spin_nodes.valueChanged.connect(lambda _value: self._auto_nodes())
        self.btn_auto_nodes.clicked.connect(self._auto_nodes)
        self.btn_remove_last.clicked.connect(self._remove_last_node)
        self.btn_reset_nodes.clicked.connect(self._auto_nodes)
        self.chk_use_masks.toggled.connect(self._masks_toggled)
        self.cmb_mask_mode.currentIndexChanged.connect(self._fit_context_changed)
        self.btn_add_mask.clicked.connect(self._add_mask_region)
        self.btn_clear_masks.clicked.connect(self._clear_mask_regions)
        self.chk_subrange.toggled.connect(self._subrange_toggled)
        self.btn_reset_subrange.clicked.connect(self._reset_subrange)
        self.btn_save_corrected.clicked.connect(self._emit_subtracted)
        self.btn_save_baseline.clicked.connect(self._emit_baseline)
        self._update_control_states()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(460)
        content.setMinimumWidth(360)
        scroll.setWidget(content)
        return scroll

    def _initial_region(self) -> tuple[float, float]:
        finite_x = self._x[np.isfinite(self._x)]
        if finite_x.size == 0:
            return (0.0, 1.0)
        low = float(np.nanmin(finite_x))
        high = float(np.nanmax(finite_x))
        if low == high:
            return (low - 0.5, high + 0.5)
        return (low, high)

    def _place_region(self, region: pg.LinearRegionItem, values) -> None:
        """Put ``region`` on two x values of the data."""
        low, high = sorted(float(value) for value in values)
        shown = [to_view(low, self._log[0]), to_view(high, self._log[0])]
        if not np.all(np.isfinite(shown)):
            # An edge at 0 or below has no place on a log axis: it is shown
            # at the first point that has one.
            positive = self._x[np.isfinite(self._x) & (self._x > 0)]
            first = to_view(positive.min(), True) if positive.size else 0.0
            shown = [value if np.isfinite(value) else first for value in shown]
        self._placed_edges[region] = (shown, [low, high])
        region.setRegion(shown)

    def _region_values(self, region: pg.LinearRegionItem) -> tuple[float, float]:
        """The x values of the data between which ``region`` lies. An edge
        not moved since it was placed is the value it was placed on: taken
        back from its log10, the point on the edge fell outside."""
        shown = sorted(float(value) for value in region.getRegion())
        low, high = sorted(
            value if now == then else from_view(now, self._log[0])
            for now, then, value in zip(shown, *self._placed_edges[region])
        )
        return low, high

    def _log_axes_changed(self) -> None:
        """Log X or Log Y was turned on or off (Axis…, or right-click an axis):
        the nodes and the regions go where the axes have their values now."""
        regions = [self.subrange_region, *self._mask_regions]
        values = [self._region_values(region) for region in regions]
        self._log = log_axes(self.plot_widget.plotItem)
        with signals_blocked(*regions):
            for region, edges in zip(regions, values):
                self._place_region(region, edges)
        self._rebuild_node_items()
        self._show_node_items()

    def _node_view(self, node) -> tuple[float, float]:
        """Where the graph's view has a node (NaN: nowhere, a value of 0 or
        below on a log axis)."""
        return to_view(node[0], self._log[0]), to_view(node[1], self._log[1])

    def _show_node_items(self) -> None:
        shown = self._node_items_should_be_visible()
        for item, node in zip(self._node_items, self._nodes):
            item.setVisible(shown and bool(np.all(np.isfinite(self._node_view(node)))))

    def _active_range_mask(self) -> np.ndarray:
        x_values = np.asarray(self._x, dtype=np.float64)
        if not self.chk_subrange.isChecked():
            return np.ones(x_values.shape, dtype=bool)
        low, high = self._region_values(self.subrange_region)
        return (x_values >= low) & (x_values <= high)

    def _fit_mask(self) -> np.ndarray:
        x_values, y_values, finite = _finite_xy(self._x, self._y)
        mask = finite & self._active_range_mask()
        if self.chk_use_masks.isChecked() and self._mask_regions:
            in_any_region = np.zeros(x_values.shape, dtype=bool)
            for region in self._mask_regions:
                low, high = self._region_values(region)
                in_any_region |= (x_values >= low) & (x_values <= high)
            if str(self.cmb_mask_mode.currentData()) == "include":
                mask &= in_any_region
            else:
                mask &= ~in_any_region
        return mask & np.isfinite(y_values)

    def _baseline_method(self) -> str:
        return str(self.cmb_method.currentData() or "pchip")

    def _selected_method_name(self) -> str:
        mode = self._current_mode()
        if mode == "auto":
            return str(self.cmb_auto_type.currentText())
        if mode == "manual":
            return str(self.cmb_manual_type.currentText())
        return self._baseline_method()

    def _current_mode(self) -> str:
        return self.mode_tabs.tabText(self.mode_tabs.currentIndex()).casefold()

    def _node_items_should_be_visible(self) -> bool:
        return self._current_mode() in {"manual", "nodes"}

    def _clear_manual_fit(self) -> None:
        self._manual_fit_result = None

    def _reverse_arc_depth(self, *_args) -> None:
        """The arc depth with its sign changed (Negative peaks was ticked
        or unticked by hand)."""
        depth = float(self.spin_auto_depth.value())
        if depth:
            with signals_blocked(self.spin_auto_depth):
                self.spin_auto_depth.setValue(-depth)

    def _schedule_baseline_refresh(
        self,
        *_args,
        rebuild_nodes: bool = False,
    ) -> None:
        self._baseline_refresh_rebuild_nodes = (
            self._baseline_refresh_rebuild_nodes or bool(rebuild_nodes)
        )
        self._baseline_refresh_timer.start()

    def _run_scheduled_baseline_refresh(self) -> None:
        rebuild_nodes = bool(self._baseline_refresh_rebuild_nodes)
        self._baseline_refresh_rebuild_nodes = False
        self._refresh_baseline(rebuild_nodes=rebuild_nodes)

    def _auto_type_changed(self) -> None:
        self._update_control_states()
        self._refresh_baseline()

    def _auto_option_changed(self, *_args) -> None:
        self._update_control_states()
        self._refresh_baseline()

    def _manual_type_changed(self) -> None:
        self._clear_manual_fit()
        self._update_control_states()
        self._reset_manual_nodes()

    def _manual_degree_changed(self) -> None:
        self._clear_manual_fit()
        self._update_control_states()
        if str(self.cmb_manual_type.currentText()) == "poly":
            self._reset_manual_nodes()
        else:
            self._refresh_baseline(rebuild_nodes=self._node_items_should_be_visible())

    def _manual_parameter_changed(self) -> None:
        self._clear_manual_fit()
        self._update_control_states()
        self._refresh_baseline(rebuild_nodes=self._node_items_should_be_visible())

    def _nodes_method_changed(self, *_args) -> None:
        self._update_control_states()
        self._refresh_baseline(rebuild_nodes=self._node_items_should_be_visible())

    def _update_control_states(self) -> None:
        auto_type = str(self.cmb_auto_type.currentText())
        auto_is_hull = auto_type in {"arc hull", "hull spline"}
        auto_is_ordered = auto_type in {"poly", "Chebyshev", "Chebyshev2"}
        self.spin_auto_degree.setEnabled(auto_is_ordered)
        self.spin_auto_iterations.setEnabled(not auto_is_hull)
        self.chk_auto_hull.setEnabled(not auto_is_hull)
        self.spin_auto_depth.setEnabled(
            auto_is_hull or bool(self.chk_auto_hull.isChecked())
        )

        manual_type = str(self.cmb_manual_type.currentText())
        manual_is_poly = manual_type == "poly"
        manual_is_sin = manual_type == "sin"
        manual_is_xas = manual_type == XAS_L23_BASELINE_TYPE
        self.spin_manual_degree.setEnabled(manual_is_poly)
        self.spin_manual_cycles.setEnabled(manual_is_sin)
        for widget in (
            self.spin_manual_xas_split,
            self.spin_manual_xas_width,
            self.spin_manual_xas_ratio,
        ):
            widget.setEnabled(manual_is_xas)

        self.spin_degree.setEnabled(self._baseline_method() == "polynomial")

    def _mode_tab_changed(self, _index: int) -> None:
        self._update_control_states()
        # Nodes and Manual keep nodes of their own: a look at another tab took
        # those put by hand. The vertices of an Auto hull go to Nodes, in
        # place of automatic nodes.
        left, self._tab_shown = self._tab_shown, self._current_mode()
        if left in {"nodes", "manual"}:
            self._tab_nodes[left] = self._nodes.copy(), self._nodes_by_hand
        hull = left == "auto" and "nodes" in self._fit_details
        nodes, by_hand = self._tab_nodes.get(self._tab_shown, (self._nodes, self._nodes_by_hand))
        if self._tab_shown == "manual" or by_hand or not hull:
            self._nodes, self._nodes_by_hand = nodes, by_hand
            if (
                self._tab_shown == "nodes" and not by_hand
                and not np.array_equal(self._nodes_mask, self._fit_mask())
            ):
                self._auto_nodes()  # the range or a mask was changed meanwhile
                return
        if (
            self._current_mode() == "manual"
            and self._nodes.shape[0] != self._manual_node_count()
        ):
            self._reset_manual_nodes()
            return
        self._show_node_items()
        self._refresh_baseline(rebuild_nodes=self._node_items_should_be_visible())

    def _subrange_moved(self, *_args) -> None:
        # As a mask that moves: Subtract saved the fit of the range before,
        # and the automatic nodes stayed where that range had them.
        self._clear_manual_fit()
        if self._current_mode() == "nodes" and not self._nodes_by_hand:
            self._auto_nodes()
        else:
            self._schedule_baseline_refresh()

    def _fit_context_changed(self, *_args) -> None:
        # In every mode: a fit made before is shown again on the Manual tab.
        self._clear_manual_fit()
        if self._current_mode() == "nodes" and not self._nodes_by_hand:
            self._auto_nodes()
        else:
            self._refresh_baseline(rebuild_nodes=self._node_items_should_be_visible())

    def _auto_nodes(self) -> None:
        self._clear_manual_fit()
        nodes = automatic_baseline_nodes(
            self._x,
            self._y,
            count=int(self.spin_nodes.value()),
            percentile=float(self.spin_percentile.value()),
            mask=self._fit_mask(),
        )
        if nodes.shape[0] < 2:
            x_values, y_values, finite = _finite_xy(self._x, self._y)
            if np.count_nonzero(finite) >= 2:
                order = np.argsort(x_values[finite])
                xs = x_values[finite][order]
                ys = y_values[finite][order]
                nodes = np.array(
                    [(float(xs[0]), float(ys[0])), (float(xs[-1]), float(ys[-1]))],
                    dtype=np.float64,
                )
        self._nodes = nodes
        self._nodes_by_hand = False
        self._nodes_mask = self._fit_mask()
        self._refresh_baseline(rebuild_nodes=True)

    def _manual_node_count(self) -> int:
        fit_type = str(self.cmb_manual_type.currentText())
        if fit_type == "constant":
            return 1
        if fit_type == "poly":
            return max(2, min(int(self.spin_manual_degree.value()) + 1, 5))
        if fit_type == XAS_L23_BASELINE_TYPE:
            return 3
        return 2

    def _reset_manual_nodes(self) -> None:
        self._clear_manual_fit()
        self._nodes_by_hand = False
        count = self._manual_node_count()
        x_values, y_values, finite = _finite_xy(self._x, self._y)
        if np.count_nonzero(finite) == 0:
            self._nodes = np.empty((0, 2), dtype=np.float64)
            self._refresh_baseline(rebuild_nodes=True)
            return
        order = np.argsort(x_values[finite])
        xs = x_values[finite][order]
        ys = y_values[finite][order]
        fit_type = str(self.cmb_manual_type.currentText())
        if fit_type == XAS_L23_BASELINE_TYPE and xs.size >= 3:
            edge_x = float(xs[xs.size // 3])
            try:
                gradient = np.gradient(ys, xs)
                edge_index = int(np.nanargmax(np.abs(gradient)))
                edge_x = float(xs[edge_index])
            except Exception:
                LOGGER.debug(
                    "Could not estimate XAS manual edge from gradient.",
                    exc_info=True,
                )
            low = float(xs[0])
            high = float(xs[-1])
            edge_x = float(np.clip(edge_x, low, high))
            node_x = np.array([low, edge_x, high], dtype=np.float64)
        elif count == 1:
            node_x = np.array([float(xs[xs.size // 2])])
        elif fit_type in {"gauss", "lor"}:
            # The second node is the top (or the bottom) that Fit starts from:
            # at the other end it had no height there, and Fit went nowhere.
            # Of the points that are fitted: not a peak that is masked.
            fitted = self._fit_mask()[finite][order]
            if np.count_nonzero(fitted) < 2:
                fitted[:] = True
            xf, yf = xs[fitted], ys[fitted]
            node_x = np.array([xf[0], xf[int(np.argmax(np.abs(yf - yf[0])))]], dtype=np.float64)
        else:
            node_x = np.linspace(float(xs[0]), float(xs[-1]), count)
        node_y = np.interp(node_x, xs, ys)
        self._nodes = np.column_stack((node_x, node_y)).astype(np.float64)
        self._refresh_baseline(rebuild_nodes=True)

    def _manual_xas_initial_coefficients(
        self,
        nodes: np.ndarray,
    ) -> np.ndarray:
        x_values = np.asarray(self._x, dtype=np.float64)
        finite_x = x_values[np.isfinite(x_values)]
        if finite_x.size == 0:
            x_span = 1.0
        else:
            x_span = max(float(np.nanmax(finite_x) - np.nanmin(finite_x)), 1e-9)
        if nodes.shape[0] == 0:
            offset = 0.0
            l3_center = float(np.nanmin(finite_x)) if finite_x.size else 0.0
            amplitude = 1.0
        else:
            offset = float(nodes[0, 1])
            l3_center = (
                float(nodes[min(1, nodes.shape[0] - 1), 0])
                if nodes.shape[0] > 1
                else float(nodes[0, 0])
            )
            post_level = float(nodes[-1, 1])
            amplitude = post_level - offset
            if not np.isfinite(amplitude) or amplitude == 0.0:
                finite_y = self._y[np.isfinite(self._y)]
                if finite_y.size:
                    amplitude = float(np.nanpercentile(finite_y, 90.0) - np.nanpercentile(finite_y, 10.0))
                if not np.isfinite(amplitude) or amplitude == 0.0:
                    amplitude = 1.0
        splitting = max(
            float(self.spin_manual_xas_split.value()),
            min(x_span, 1e-9),
        )
        width = max(float(self.spin_manual_xas_width.value()), 1e-9)
        return np.array(
            [offset, 0.0, amplitude, l3_center, splitting, width],
            dtype=np.float64,
        )

    def _x_unit(self) -> float:
        """What the curves of the Manual tab take for 1 in x: on an axis in m
        or s (5e-6 long) its length, else 1. Their least width, 1e-6, was a
        good part of such an axis, and the fit stopped where it started."""
        low, high = self._initial_region()
        return high - low if high - low < 1e-3 else 1.0

    def _manual_baseline(self) -> tuple[np.ndarray, dict]:
        nodes = _unique_sorted_nodes(self._nodes)
        if nodes.shape[0] == 0:
            raise ValueError("Manual baseline needs at least one node.")
        fit_type = str(self.cmb_manual_type.currentText())
        x_values = np.asarray(self._x, dtype=np.float64)
        x1, y1 = nodes[0]
        if fit_type == "constant" or nodes.shape[0] == 1:
            return np.full(x_values.shape, float(y1), dtype=np.float64), {
                "nodes": nodes.tolist()
            }
        x2, y2 = nodes[min(1, nodes.shape[0] - 1)]
        if fit_type == "line":
            slope = 0.0 if x2 == x1 else (y2 - y1) / (x2 - x1)
            intercept = y1 - x1 * slope
            return intercept + slope * x_values, {
                "coefficients": [float(intercept), float(slope)],
                "nodes": nodes.tolist(),
            }
        if fit_type == "poly":
            degree = min(
                max(0, int(self.spin_manual_degree.value())),
                nodes.shape[0] - 1,
            )
            polynomial = _polynomial(nodes[:, 0], nodes[:, 1], degree)
            return polynomial(x_values), {
                "coefficients": _coefficients(polynomial).tolist(),
                "nodes": nodes.tolist(),
            }
        if fit_type == "gauss":
            sigma = _safe_width(abs(x2 - x1) / 2.0, self._x_unit())
            baseline = y1 + (y2 - y1) * _safe_exp(-((x_values - x2) / sigma) ** 2)
            return baseline, {
                "coefficients": [float(y1), float(y2 - y1), float(x2), float(sigma)],
                "nodes": nodes.tolist(),
            }
        if fit_type == "lor":
            width = _safe_width(abs(x2 - x1) / 4.0, self._x_unit())
            baseline = y1 + (y2 - y1) / (1.0 + ((x_values - x2) / width) ** 2)
            return baseline, {
                "coefficients": [float(y1), float(y2 - y1), float(x2), float(width)],
                "nodes": nodes.tolist(),
            }
        if fit_type == "sin":
            denominator = 2.0 * (float(self.spin_manual_cycles.value()) + 1.0) - 1.0
            adjusted_x2 = x1 + (x2 - x1) / max(denominator, 1e-12)
            span = _safe_width(adjusted_x2 - x1, self._x_unit())
            baseline = (y1 + y2) / 2.0 + (y2 - y1) / 2.0 * np.sin(
                np.pi / span * x_values - np.pi / 2.0 * (x1 + adjusted_x2) / span
            )
            return baseline, {"nodes": nodes.tolist()}
        if fit_type == "sigmoid":
            if x2 >= x1:
                low, amplitude = y1, y2 - y1
            else:
                low, amplitude = y2, y1 - y2
            center = 0.5 * (x1 + x2)
            width = _safe_width(abs(x2 - x1) / 10.0, self._x_unit())
            baseline = low + amplitude / (1.0 + _safe_exp(-(x_values - center) / width))
            return baseline, {
                "coefficients": [float(low), float(amplitude), float(center), float(width)],
                "nodes": nodes.tolist(),
            }
        if fit_type == XAS_L23_BASELINE_TYPE:
            coeffs = self._manual_xas_initial_coefficients(nodes)
            baseline = xas_l23_background(
                x_values,
                *coeffs,
                ratio=float(self.spin_manual_xas_ratio.value()),
            )
            return baseline, {
                "coefficients": coeffs.tolist(),
                "nodes": nodes.tolist(),
                "xas_ratio": float(self.spin_manual_xas_ratio.value()),
            }
        return interpolate_baseline(x_values, nodes), {"nodes": nodes.tolist()}

    def _manual_fit_initial_guess(
        self,
        fit_type: str,
        nodes: np.ndarray,
        x_fit: np.ndarray,
        y_fit: np.ndarray,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
        finite_x = np.asarray(x_fit, dtype=np.float64)
        finite_y = np.asarray(y_fit, dtype=np.float64)
        x_low = float(np.nanmin(finite_x))
        x_high = float(np.nanmax(finite_x))
        x_span = max(x_high - x_low, 1e-9)
        median = float(np.nanmedian(finite_y))
        y_low = float(np.nanpercentile(finite_y, 10.0))
        y_high = float(np.nanpercentile(finite_y, 90.0))
        amplitude = y_high - y_low
        if not np.isfinite(amplitude) or amplitude == 0.0:
            amplitude = float(np.nanmax(finite_y) - np.nanmin(finite_y)) or 1.0

        if fit_type == "constant":
            value = float(nodes[0, 1]) if nodes.shape[0] else median
            return np.array([value], dtype=np.float64), None
        if fit_type == "line":
            if nodes.shape[0] >= 2:
                x1, y1 = nodes[0]
                x2, y2 = nodes[1]
                slope = 0.0 if x2 == x1 else (y2 - y1) / (x2 - x1)
                intercept = y1 - x1 * slope
            else:
                intercept = median
                slope = 0.0
            return np.array([intercept, slope], dtype=np.float64), None
        if fit_type == "poly":
            degree = max(0, int(self.spin_manual_degree.value()))
            if nodes.shape[0] >= degree + 1:
                coeffs = _coefficients(_polynomial(nodes[:, 0], nodes[:, 1], degree))
            else:
                coeffs = _coefficients(
                    _polynomial(finite_x, finite_y, min(degree, finite_x.size - 1))
                )
                if coeffs.size < degree + 1:
                    coeffs = np.pad(coeffs, (degree + 1 - coeffs.size, 0))
            return np.asarray(coeffs, dtype=np.float64), None

        x1, y1 = nodes[0] if nodes.shape[0] else (x_low, median)
        x2, y2 = (
            nodes[min(1, nodes.shape[0] - 1)]
            if nodes.shape[0]
            else (x_low + 0.5 * x_span, y_high)
        )
        center = float(x2)
        width = max(abs(float(x2 - x1)) / 3.0, x_span / 100.0, 1e-9)
        center_bounds = (x_low - x_span, x_high + x_span)
        positive_bounds = (1e-9, max(x_span * 10.0, 1e-6))
        if fit_type in {"gauss", "lor"}:
            return (
                np.array([float(y1), float(y2 - y1), center, width]),
                (
                    np.array([-np.inf, -np.inf, center_bounds[0], positive_bounds[0]]),
                    np.array([np.inf, np.inf, center_bounds[1], positive_bounds[1]]),
                ),
            )
        if fit_type == "sin":
            cycles = float(self.spin_manual_cycles.value())
            denominator = max(2.0 * (cycles + 1.0) - 1.0, 1e-12)
            adjusted_x2 = float(x1) + (float(x2 - x1) / denominator)
            span = _safe_width(adjusted_x2 - float(x1))
            omega = np.pi / span
            phase = -np.pi / 2.0 * (float(x1) + adjusted_x2) / span
            return (
                np.array(
                    [
                        float((y1 + y2) / 2.0),
                        float((y2 - y1) / 2.0),
                        float(omega),
                        float(phase),
                    ],
                    dtype=np.float64,
                ),
                None,
            )
        if fit_type == "sigmoid":
            if x2 >= x1:
                low, step = y1, y2 - y1
            else:
                low, step = y2, y1 - y2
            return (
                np.array(
                    [float(low), float(step), float(0.5 * (x1 + x2)), width],
                    dtype=np.float64,
                ),
                (
                    np.array([-np.inf, -np.inf, center_bounds[0], positive_bounds[0]]),
                    np.array([np.inf, np.inf, center_bounds[1], positive_bounds[1]]),
                ),
            )
        if fit_type == XAS_L23_BASELINE_TYPE:
            coeffs = self._manual_xas_initial_coefficients(nodes)
            split_upper = max(2.0 * x_span, float(coeffs[4]) * 2.0, 1e-6)
            width_upper = max(x_span, float(coeffs[5]) * 10.0, 1e-6)
            return (
                coeffs,
                (
                    np.array(
                        [
                            -np.inf,
                            -np.inf,
                            -np.inf,
                            center_bounds[0],
                            1e-9,
                            1e-9,
                        ],
                        dtype=np.float64,
                    ),
                    np.array(
                        [
                            np.inf,
                            np.inf,
                            np.inf,
                            center_bounds[1],
                            split_upper,
                            width_upper,
                        ],
                        dtype=np.float64,
                    ),
                ),
            )
        return np.array([median], dtype=np.float64), None

    def _manual_model_values(self, fit_type: str, x_values, *coef) -> np.ndarray:
        values = np.asarray(x_values, dtype=np.float64)
        if fit_type == "constant":
            return np.full(values.shape, float(coef[0]), dtype=np.float64)
        if fit_type == "line":
            return coef[0] + coef[1] * values
        if fit_type == "poly":
            return np.polyval(np.asarray(coef, dtype=np.float64), values)
        if fit_type == "gauss":
            return coef[0] + coef[1] * _safe_exp(
                -((values - coef[2]) / _safe_width(coef[3])) ** 2
            )
        if fit_type == "lor":
            return coef[0] + coef[1] / (
                1.0 + ((values - coef[2]) / _safe_width(coef[3])) ** 2
            )
        if fit_type == "sin":
            return coef[0] + coef[1] * np.sin(coef[2] * values + coef[3])
        if fit_type == "sigmoid":
            return coef[0] + coef[1] / (
                1.0 + _safe_exp(-(values - coef[2]) / _safe_width(coef[3]))
            )
        if fit_type == XAS_L23_BASELINE_TYPE:
            return xas_l23_background(
                values,
                coef[0],
                coef[1],
                coef[2],
                coef[3],
                coef[4],
                coef[5],
                ratio=float(self.spin_manual_xas_ratio.value()),
            )
        raise ValueError(f"Unsupported manual baseline type: {fit_type}")

    def _fit_manual_baseline(self) -> None:
        self._clear_manual_fit()
        fit_type = str(self.cmb_manual_type.currentText())
        if fit_type in {"gauss", "lor"} and not self._nodes_by_hand:
            self._reset_manual_nodes()  # the range or a mask may be another since
        nodes = _unique_sorted_nodes(self._nodes)
        fit_mask = self._fit_mask()
        x_fit = self._x[fit_mask]
        y_fit = self._y[fit_mask]
        details: dict = {
            "fitted": True,
            "fit_kind": fit_type,
            "nodes": nodes.tolist(),
            "fit_points": int(np.count_nonzero(fit_mask)),
        }
        try:
            if x_fit.size < 2:
                raise ValueError("Not enough finite fit points.")
            powers = _X_POWERS.get(fit_type)
            unit = 1.0 if powers is None else self._x_unit()
            p0, bounds = self._manual_fit_initial_guess(
                fit_type,
                nodes / [unit, 1.0] if nodes.size else nodes,
                x_fit / unit,
                y_fit,
            )
            to_x = 1.0 if powers is None else np.power(unit, np.array(powers, dtype=float))
            details["initial_coefficients"] = (p0 * to_x).tolist()
            polynomial = None
            if fit_type == "constant":
                coeffs = np.array([float(np.nanmedian(y_fit))], dtype=np.float64)
            elif fit_type == "line":
                order = min(1, np.unique(x_fit).size - 1)
                coeffs = np.pad(np.polyfit(x_fit, y_fit, order)[::-1], (0, 1 - order))
            elif fit_type == "poly":
                degree = min(
                    max(0, int(self.spin_manual_degree.value())),
                    max(0, x_fit.size - 1),
                )
                polynomial = _polynomial(x_fit, y_fit, degree)
                coeffs = _coefficients(polynomial)
            else:
                fit_func = (
                    lambda values, *coef: self._manual_model_values(
                        fit_type,
                        values,
                        *coef,
                    )
                )
                coeffs = _fit_coefficients(
                    fit_func, fit_type, x_fit / unit, y_fit, p0, bounds, maxfev=30000
                )
            baseline = (
                self._manual_model_values(fit_type, self._x / unit, *coeffs)
                if polynomial is None else polynomial(self._x)
            )
            if not np.all(np.isfinite(baseline)):
                raise ValueError(f"{fit_type} fit produced non-finite values.")
            details["coefficients"] = (np.asarray(coeffs, dtype=np.float64) * to_x).tolist()
            if fit_type == XAS_L23_BASELINE_TYPE:
                details["xas_ratio"] = float(self.spin_manual_xas_ratio.value())
            self._manual_fit_result = (np.asarray(baseline, dtype=np.float64), details)
        except Exception as exc:
            details["error"] = str(exc)
            details["fitted"] = False
            LOGGER.debug(
                "Manual baseline fit failed; trying interpolation fallback.",
                exc_info=True,
            )
            try:
                baseline, fallback_details = self._manual_baseline()
                details["fallback"] = dict(fallback_details)
            except Exception:
                LOGGER.debug(
                    "Manual baseline interpolation fallback failed.",
                    exc_info=True,
                )
                baseline = np.full(self._y.shape, np.nan, dtype=np.float64)
            self._manual_fit_result = (np.asarray(baseline, dtype=np.float64), details)
        self._refresh_baseline(rebuild_nodes=True)

    def _refresh_baseline(self, rebuild_nodes: bool = False) -> None:
        mode = self._current_mode()
        details: dict = {}
        try:
            if mode == "auto":
                self._baseline, details = automatic_fit_baseline(
                    self._x,
                    self._y,
                    kind=str(self.cmb_auto_type.currentText()),
                    degree=int(self.spin_auto_degree.value()),
                    iterations=int(self.spin_auto_iterations.value()),
                    smoothing=float(self.spin_auto_smoothing.value()),
                    negative_peaks=bool(self.chk_auto_negative.isChecked()),
                    use_hull_start=bool(self.chk_auto_hull.isChecked()),
                    depth=float(self.spin_auto_depth.value()),
                    mask=self._fit_mask(),
                )
                if isinstance(details.get("nodes"), list):
                    self._nodes = np.asarray(details["nodes"], dtype=np.float64)
                    self._nodes_by_hand = False
            elif mode == "manual":
                if self._manual_fit_result is not None:
                    self._baseline = self._manual_fit_result[0].copy()
                    details = dict(self._manual_fit_result[1])
                else:
                    self._baseline, details = self._manual_baseline()
            else:
                self._baseline = interpolate_baseline(
                    self._x,
                    self._nodes,
                    method=self._baseline_method(),
                    degree=int(self.spin_degree.value()),
                )
        except Exception as exc:
            LOGGER.debug("Baseline refresh failed.", exc_info=True)
            self._baseline = np.full(self._y.shape, np.nan, dtype=np.float64)
            details = {"error": str(exc)}
        self.baseline_curve.setData(self._x, self._baseline)
        residual = self._y - self._baseline
        self.residual_curve.setData(self._x, residual)
        if rebuild_nodes:
            self._rebuild_node_items()
        self._show_node_items()
        node_count = int(self._nodes.shape[0])
        fit_count = int(np.count_nonzero(self._fit_mask()))
        if mode == "auto":
            text = (
                f"Auto {self.cmb_auto_type.currentText()} | "
                f"{details.get('iterations', 0)} iterations | {fit_count} fit points"
            )
        elif mode == "manual":
            label = (
                f"Manual fitted {self.cmb_manual_type.currentText()}"
                if details.get("fitted")
                else f"Manual {self.cmb_manual_type.currentText()}"
            )
            text = f"{label} | {node_count} nodes | {fit_count} fit points"
        else:
            text = f"{node_count} baseline nodes | {fit_count} fit points"
        if details.get("error"):
            text += f" | {details['error']}"
        self._fit_details = dict(details)
        self.status_label.setText(text)
        for button in (self.btn_save_corrected, self.btn_save_baseline):
            button.setEnabled(self._has_baseline())

    def _has_baseline(self) -> bool:
        """Whether there is one to save (a fit that failed gives none)."""
        return bool(np.any(np.isfinite(self._baseline)))

    def _rebuild_node_items(self) -> None:
        self._updating_node_positions = True
        try:
            for item in self._node_items:
                try:
                    item.blockSignals(True)
                    self.plot_widget.removeItem(item)
                except RuntimeError:
                    pass
            self._node_items.clear()
            for node in self._nodes:
                target = pg.TargetItem(
                    pos=tuple(np.nan_to_num(self._node_view(node))),
                    size=12,
                    symbol="o",
                    pen=pg.mkPen("#222222", width=1.4),
                    brush=pg.mkBrush("#fdd835"),
                    hoverPen=pg.mkPen("#d32f2f", width=2),
                    hoverBrush=pg.mkBrush("#fff176"),
                    movable=True,
                )
                target.setZValue(100)
                target.sigPositionChanged.connect(
                    lambda _item, target_item=target: (
                        self._node_item_moved(target_item, deferred=True)
                    )
                )
                target.sigPositionChangeFinished.connect(
                    lambda _item, target_item=target: (
                        self._node_item_moved(target_item, deferred=False)
                    )
                )
                self.plot_widget.addItem(target)
                self._node_items.append(target)
        finally:
            self._updating_node_positions = False

    def _node_item_moved(
        self,
        target_item: pg.TargetItem,
        *,
        deferred: bool = False,
    ) -> None:
        if self._updating_node_positions:
            return
        try:
            index = self._node_items.index(target_item)
        except ValueError:
            return
        position = target_item.pos()
        self._clear_manual_fit()
        before = tuple(self._nodes[index])
        self._nodes[index, :] = [
            from_view(position.x(), self._log[0]), from_view(position.y(), self._log[1])
        ]
        self._nodes_by_hand = True
        self._added_nodes = [
            tuple(self._nodes[index]) if node == before else node for node in self._added_nodes
        ]
        if deferred:
            self._schedule_baseline_refresh(rebuild_nodes=False)
        else:
            self._baseline_refresh_timer.stop()
            self._baseline_refresh_rebuild_nodes = False
            self._refresh_baseline(rebuild_nodes=False)

    def _plot_mouse_clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        # Add node stays pressed when its tab is left: a click on the line of
        # the Manual tab put it back on the data, and its fit was gone.
        if self._current_mode() != "nodes":
            return
        # Not on the numbers of an axis (its dialog) or a name of the legend.
        graph, legend, at = self.plot_widget.plotItem.vb, self.looks[0].legend, event.scenePos()
        if not graph.sceneBoundingRect().contains(at) or legend.isVisible() and legend.sceneBoundingRect().contains(at):
            return
        point = self.plot_widget.plotItem.vb.mapSceneToView(event.scenePos())
        x_value = from_view(point.x(), self._log[0])
        y_value = from_view(point.y(), self._log[1])
        modifiers = event.modifiers()
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            self._remove_nearest_node(x_value, y_value)
            event.accept()
            return
        if not self.btn_add_node.isChecked():
            return
        self._clear_manual_fit()
        self._nodes = np.vstack(
            [
                self._nodes,
                np.array([[x_value, y_value]], dtype=np.float64),
            ]
        )
        self._added_nodes.append(tuple(self._nodes[-1]))
        self._nodes_by_hand = True
        self._nodes = _unique_sorted_nodes(self._nodes)
        self._refresh_baseline(rebuild_nodes=True)
        event.accept()

    def _remove_nearest_node(self, x_value: float, y_value: float) -> None:
        if self._nodes.shape[0] <= 2:
            return
        view_range = self.plot_widget.plotItem.vb.viewRange()
        x_span = max(abs(view_range[0][1] - view_range[0][0]), 1e-12)
        y_span = max(abs(view_range[1][1] - view_range[1][0]), 1e-12)
        # As the graph shows them; those it cannot show are not near.
        shown = np.array([self._node_view(node) for node in self._nodes])
        x_view, y_view = self._node_view((x_value, y_value))
        distances = (
            ((shown[:, 0] - x_view) / x_span) ** 2
            + ((shown[:, 1] - y_view) / y_span) ** 2
        )
        if not np.any(np.isfinite(distances)):
            return
        self._clear_manual_fit()
        index = int(np.nanargmin(distances))
        self._nodes = np.delete(self._nodes, index, axis=0)
        self._nodes_by_hand = True
        self._refresh_baseline(rebuild_nodes=True)

    def _remove_last_node(self) -> None:
        if self._nodes.shape[0] <= 2:
            return
        self._clear_manual_fit()
        nodes = [tuple(node) for node in self._nodes]
        while self._added_nodes and self._added_nodes[-1] not in nodes:
            self._added_nodes.pop()  # removed since, or other nodes made
        nodes.remove(self._added_nodes.pop() if self._added_nodes else nodes[-1])
        self._nodes = np.array(nodes, dtype=np.float64)
        self._nodes_by_hand = True
        self._refresh_baseline(rebuild_nodes=True)

    def _add_mask_region(self) -> None:
        low, high = self._initial_region()
        width = high - low
        if width <= 0:
            values = (low - 0.25, high + 0.25)
        else:
            values = (low + 0.4 * width, low + 0.6 * width)
        region = pg.LinearRegionItem(
            orientation="vertical",
            brush=pg.mkBrush(251, 192, 45, 55),
            pen=pg.mkPen("#f9a825", width=1.4),
            movable=True,
        )
        region.setZValue(25)
        self._place_region(region, values)
        region.sigRegionChanged.connect(self._fit_context_changed)
        self.plot_widget.addItem(region)
        self._mask_regions.append(region)
        self.chk_use_masks.setChecked(True)
        self._fit_context_changed()

    def _clear_mask_regions(self) -> None:
        for region in self._mask_regions:
            try:
                region.blockSignals(True)
                self.plot_widget.removeItem(region)
            except RuntimeError:
                pass
            self._placed_edges.pop(region, None)
        self._mask_regions.clear()
        self._fit_context_changed()

    def _masks_toggled(self, enabled: bool) -> None:
        for region in self._mask_regions:
            region.setVisible(bool(enabled))
        self._fit_context_changed()

    def _subrange_toggled(self, enabled: bool) -> None:
        if enabled:
            if self.subrange_region not in self.plot_widget.items():
                self.plot_widget.addItem(self.subrange_region)
        else:
            if self.subrange_region in self.plot_widget.items():
                self.plot_widget.removeItem(self.subrange_region)
        self._fit_context_changed()

    def _reset_subrange(self) -> None:
        self._place_region(self.subrange_region, self._initial_region())
        self._fit_context_changed()

    def _for_the_new_values(self) -> str:
        return "For its new values, open Baseline on it again."

    def _baseline_details(self, output: str) -> dict:
        mask_regions = [
            list(self._region_values(region))
            for region in self._mask_regions
            if region.isVisible()
        ]
        subrange = None
        if self.chk_subrange.isChecked():
            subrange = list(self._region_values(self.subrange_region))
        return {
            "operation": "baseline_subtraction",
            **self._values_record(),
            "mode": self._current_mode(),
            "method": self._selected_method_name(),
            "polynomial_degree": int(self.spin_degree.value()),
            "nodes": self._nodes.tolist(),
            "auto_node_count": int(self.spin_nodes.value()),
            "auto_percentile": float(self.spin_percentile.value()),
            "auto": {
                "type": str(self.cmb_auto_type.currentText()),
                "order": int(self.spin_auto_degree.value()),
                "iterations": int(self.spin_auto_iterations.value()),
                "pre_smooth": float(self.spin_auto_smoothing.value()),
                "arc_depth": float(self.spin_auto_depth.value()),
                "negative_peaks": bool(self.chk_auto_negative.isChecked()),
                "use_hull_start": bool(self.chk_auto_hull.isChecked()),
            },
            "manual": {
                "type": str(self.cmb_manual_type.currentText()),
                "polynomial_order": int(self.spin_manual_degree.value()),
                "cycles": float(self.spin_manual_cycles.value()),
                "xas_l23_split": float(self.spin_manual_xas_split.value()),
                "xas_step_width": float(self.spin_manual_xas_width.value()),
                "xas_l3_l2_ratio": float(self.spin_manual_xas_ratio.value()),
                "fitted": bool(
                    self._current_mode() == "manual"
                    and self._fit_details.get("fitted")
                ),
            },
            "fit_details": dict(self._fit_details),
            "mask_regions": mask_regions,
            "mask_mode": str(self.cmb_mask_mode.currentData() or "exclude"),
            "subrange": subrange,
            "output": str(output),
            "interface": "interactive_1d_baseline_controls",
        }

    def _subrange_output_values(self, values: np.ndarray) -> np.ndarray:
        if not self.chk_subrange.isChecked():
            return values
        result = self._y.copy()
        mask = self._active_range_mask()
        result[mask] = values[mask]
        return result

    def _finish_refresh(self) -> None:
        """Draw a change made just before now: its result is saved."""
        if self._baseline_refresh_timer.isActive():
            self._baseline_refresh_timer.stop()
            self._run_scheduled_baseline_refresh()

    def _emit_subtracted(self) -> None:
        self._finish_refresh()
        if not self._has_baseline():
            return
        corrected = self._subrange_output_values(self._y - self._baseline)
        self.result_ready.emit(
            self._x.copy(),
            corrected,
            "baseline_subtracted",
            self._baseline_details("subtracted"),
        )

    def _emit_baseline(self) -> None:
        self._finish_refresh()
        if not self._has_baseline():
            return
        self.result_ready.emit(
            self._x.copy(),
            self._baseline.copy(),
            "baseline",
            self._baseline_details("baseline"),
        )

    def _remove_interactive_items_for_close(self) -> None:
        self._baseline_refresh_timer.stop()
        for item in list(self._node_items):
            try:
                item.blockSignals(True)
                self.plot_widget.removeItem(item)
            except RuntimeError:
                pass
        self._node_items.clear()
        for region in list(self._mask_regions):
            try:
                region.blockSignals(True)
                self.plot_widget.removeItem(region)
            except RuntimeError:
                pass
        self._mask_regions.clear()
        try:
            self.subrange_region.blockSignals(True)
            if self.subrange_region in self.plot_widget.items():
                self.plot_widget.removeItem(self.subrange_region)
        except RuntimeError:
            pass

    def closeEvent(self, event) -> None:
        self._remove_interactive_items_for_close()
        self.closed.emit(self)
        super().closeEvent(event)
