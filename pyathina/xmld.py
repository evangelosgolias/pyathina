from __future__ import annotations

import ast
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import itertools
import re
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from pyathina.figure_clipboard import make_copy_figure_button
from pyathina.formulas import refuse_power_chains
from pyathina.models import ImageStack
from pyathina.plot_defaults import show_grid
from pyathina.theme import apply_plot_theme
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import ElidedLabel


LOGGER = logging.getLogger(__name__)

DEFAULT_XMLD_FIT_FUNCTION = "K0 + K1*sin(2*(x + K2))"
# The XMLD signal has a 180 degree period in x. In sin(2*(x + K2)) that is
# also K2's period, so -pi/2 < K2 <= pi/2 covers every orientation with
# K1 >= 0. (K1 > 1e-3, Igor athina's, kept iterative fits away from K1 = 0;
# the exact solution needs no floor, which raised every weaker amplitude
# to 0.001.)
DEFAULT_XMLD_CONSTRAINTS = "K1 >= 0\nK2 > -pi/2\nK2 <= pi/2"
DEFAULT_XMLD_INITIAL_GUESSES = (-np.pi / 4.0, 0.0, np.pi / 4.0)

# The interactive fit window's points and curve.
XMLD_DATA_SYMBOL_SIZE = 9
XMLD_DATA_SYMBOL_COLOR = "#d62728"
XMLD_FIT_CURVE_COLOR = "#1565c0"
XMLD_FIT_CURVE_WIDTH = 3

_FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    # log is the natural logarithm, as in Python (Igor: base 10, and ln).
    "ln": np.log,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
}
_CONSTANTS = {"pi": np.pi}
_ALLOWED_AST = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)


class XMLDFitCancelled(Exception):
    """Raised when an XMLD map fit is aborted by the user."""


def _raise_if_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise XMLDFitCancelled("XMLD fit aborted.")


@dataclass(frozen=True)
class XMLDFitResult:
    coefficients: np.ndarray
    chi_square: np.ndarray
    success: np.ndarray
    parameter_names: tuple[str, ...]
    error_count: int
    closed_form_pixels: int = 0


class XMLDInteractiveFitWindow(QMainWindow):
    """Interactive fit of a dataset (Inspect XMLD fit): the measured points
    of one pixel and the curve fitted to them, for the pixel under cursor A
    on an image of the fit. One line above the graph reads the pixel and
    the fit's parameters (K2 in degrees, as the phase map); Save asks to
    keep the points and the curve (``save_requested``)."""

    closed = pyqtSignal(object)
    save_requested = pyqtSignal(object)

    def __init__(
        self,
        source: ImageStack,
        result: XMLDFitResult,
        angles_radians: np.ndarray,
        fit_function: str,
        *,
        source_name: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Interactive fit of {source_name}")
        self.resize(600, 430)
        self.source = source
        self.source_name = str(source_name)
        self.result = result
        self.angles = np.asarray(angles_radians, dtype=np.float64)
        self.fit_function = str(fit_function)
        self.model, _ = compile_fit_function(fit_function)
        self.row: int | None = None
        self.column: int | None = None

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.plot = pg.PlotWidget()
        apply_plot_theme(self.plot)
        show_grid(self.plot)
        self.plot.setLabel("bottom", "Angle", units="deg")
        self.plot.setLabel("left", "Intensity")
        self.fit_curve = self.plot.plot(
            pen=pg.mkPen(XMLD_FIT_CURVE_COLOR, width=XMLD_FIT_CURVE_WIDTH),
            name="fit",
        )
        # The points over the curve.
        self.data_curve = self.plot.plot(
            pen=None,
            symbol="o",
            symbolSize=XMLD_DATA_SYMBOL_SIZE,
            symbolBrush=XMLD_DATA_SYMBOL_COLOR,
            symbolPen=pg.mkPen(XMLD_DATA_SYMBOL_COLOR),
            name="data",
        )
        self.btn_save = ToolButton(
            "Save",
            "save",
            primary=True,
            tooltip="Save this pixel's measured points and fitted curve to "
            "the Data Browser",
        )
        self.btn_save.clicked.connect(lambda: self.save_requested.emit(self))
        self.btn_copy_figure = make_copy_figure_button(lambda: self.plot)
        self.toolbar = Toolbar()
        self.toolbar.add_end(self.btn_copy_figure, self.btn_save)
        # One line that shortens itself: it never widens the window.
        self.line = ElidedLabel()
        self.line.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.toolbar)
        layout.addWidget(self.line)
        layout.addWidget(self.plot, stretch=1)
        self.setCentralWidget(central)

    def _fit_angles(self) -> np.ndarray:
        """The angles the fitted curve is drawn at: 256 from the smallest
        measured angle to the largest."""
        finite = self.angles[np.isfinite(self.angles)]
        if finite.size == 0:
            return np.zeros(0, dtype=np.float64)
        return np.linspace(float(finite.min()), float(finite.max()), 256)

    def show_pixel(self, row: int, column: int) -> None:
        """Show the fit of pixel (row, column) of the source stack."""
        rows, columns = self.result.chi_square.shape
        row = min(max(int(row), 0), rows - 1)
        column = min(max(int(column), 0), columns - 1)
        self.row, self.column = row, column
        fit = self.pixel_fit()
        self.data_curve.setData(fit["angles_degrees"], fit["signal"])
        self.fit_curve.setData(
            fit["fit_angles_degrees"], fit["fit_values"]
        )
        self.line.setText(self.line_text(fit))
        self.line.setToolTip(self.line_text(fit))

    def pixel_fit(self) -> dict:
        """The pixel shown and its fit: the measured points, the fitted
        curve, the coefficients (as the fit function uses them: K2 in
        radians), chi-square and whether the fit succeeded."""
        if self.row is None or self.column is None:
            raise ValueError("No pixel is shown.")
        row, column = self.row, self.column
        coefficients = np.asarray(
            self.result.coefficients[:, row, column], dtype=np.float64
        )
        fit_angles = self._fit_angles()
        if np.all(np.isfinite(coefficients)) and fit_angles.size:
            fit_values = self.model(fit_angles, coefficients)
        else:
            fit_angles = np.zeros(0, dtype=np.float64)
            fit_values = np.zeros(0, dtype=np.float64)
        return {
            "row": row,
            "column": column,
            "x": float(self.source.x_coords[column]),
            "y": float(self.source.y_coords[row]),
            "angles_degrees": np.rad2deg(self.angles),
            "signal": np.asarray(
                self.source.data[:, row, column], dtype=np.float64
            ),
            "fit_angles_degrees": np.rad2deg(fit_angles),
            "fit_values": np.asarray(fit_values, dtype=np.float64),
            "coefficients": {
                name: float(value)
                for name, value in zip(self.result.parameter_names, coefficients)
            },
            "chi_square": float(self.result.chi_square[row, column]),
            "success": bool(np.asarray(self.result.success)[row, column]),
        }

    @staticmethod
    def line_text(fit: dict) -> str:
        """p and q of the pixel, the parameters (K2 in degrees) and
        chi-square."""
        parts = [f"p {fit['column']}, q {fit['row']}"]
        for name, value in fit["coefficients"].items():
            if name == "K2":
                parts.append(f"K2 = {np.rad2deg(value):.6g}°")
            else:
                parts.append(f"{name} = {value:.6g}")
        parts.append(f"χ² = {fit['chi_square']:.4g}")
        if not fit["success"]:
            parts.append("fit failed")
        return "   ·   ".join(parts)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)


def compile_fit_function(
    expression: str,
) -> tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], tuple[str, ...]]:
    normalized = str(expression).strip().replace("^", "**")
    if not normalized:
        raise ValueError("Fit function cannot be empty.")
    tree = ast.parse(normalized, mode="eval")
    # a^b^c: Igor reads (a^b)^c, Python a^(b^c). Neither without brackets.
    refuse_power_chains(tree, normalized)
    parameter_indices: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST):
            raise ValueError(
                f"Unsupported syntax in fit function: {type(node).__name__}."
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id.casefold() not in _FUNCTIONS:
                raise ValueError("Only standard numeric functions are allowed.")
        if isinstance(node, ast.Name):
            name = node.id
            match = re.fullmatch(r"[Kk](\d+)", name)
            if match:
                parameter_indices.add(int(match.group(1)))
            elif name.casefold() not in {"x", *list(_FUNCTIONS), *list(_CONSTANTS)}:
                raise ValueError(f"Unknown name in fit function: {name}.")
    if not parameter_indices:
        raise ValueError("Fit function must contain at least one K parameter.")
    maximum = max(parameter_indices)
    expected = set(range(maximum + 1))
    if parameter_indices != expected:
        raise ValueError("Fit parameters must be contiguous from K0.")
    code = compile(tree, "<xmld-fit-function>", "eval")
    parameter_names = tuple(f"K{index}" for index in range(maximum + 1))

    def model(x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        namespace = {
            "x": np.asarray(x, dtype=np.float64),
            **_FUNCTIONS,
            **{name.capitalize(): function for name, function in _FUNCTIONS.items()},
            **_CONSTANTS,
            **{
                f"K{index}": float(coefficients[index])
                for index in range(len(parameter_names))
            },
            **{
                f"k{index}": float(coefficients[index])
                for index in range(len(parameter_names))
            },
        }
        return np.asarray(
            eval(code, {"__builtins__": {}}, namespace),
            dtype=np.float64,
        )

    return model, parameter_names


def parse_constraints(
    text: str,
    parameter_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(len(parameter_names), -np.inf, dtype=np.float64)
    upper = np.full(len(parameter_names), np.inf, dtype=np.float64)
    name_to_index = {
        name.casefold(): index for index, name in enumerate(parameter_names)
    }
    normalized = str(text).strip()
    assignment = re.search(r"\{(.*)\}", normalized, flags=re.DOTALL)
    if assignment is not None:
        normalized = assignment.group(1)
    entries = []
    for entry in re.split(r"[\n,;]+", normalized):
        entry = entry.strip().strip("\"'")
        if entry:
            entries.append(entry)
    pattern = re.compile(
        r"^(K\d+)\s*(<=|>=|<|>)\s*(.+)$",
        flags=re.IGNORECASE,
    )
    for entry in entries:
        match = pattern.fullmatch(entry)
        if match is None:
            raise ValueError(f"Invalid constraint: {entry!r}.")
        name, operator, value_text = match.groups()
        index = name_to_index.get(name.casefold())
        if index is None:
            raise ValueError(f"Constraint refers to unknown parameter {name}.")
        value = _safe_numeric_value(value_text)
        if operator in (">", ">="):
            lower[index] = max(lower[index], value)
        else:
            upper[index] = min(upper[index], value)
    if np.any(lower >= upper):
        raise ValueError("Each lower constraint must be below its upper constraint.")
    return lower, upper


def _safe_numeric_value(text: str) -> float:
    source = str(text).strip().replace("^", "**")
    tree = ast.parse(source, mode="eval")
    refuse_power_chains(tree, source)
    for node in ast.walk(tree):
        if not isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.USub,
                ast.UAdd,
                ast.Name,
                ast.Load,
                ast.Constant,
            ),
        ):
            raise ValueError(f"Invalid numeric constraint value: {text!r}.")
        if isinstance(node, ast.Name) and node.id.casefold() != "pi":
            raise ValueError(f"Invalid numeric constraint value: {text!r}.")
    return float(
        eval(
            compile(tree, "<xmld-constraint>", "eval"),
            {"__builtins__": {}},
            {"pi": np.pi},
        )
    )


def parse_initial_guesses(text: str) -> tuple[float, ...]:
    entries = [
        entry.strip()
        for entry in str(text).split(",")
        if entry.strip()
    ]
    if not entries:
        raise ValueError("Enter at least one initial K2 value.")
    values = tuple(_safe_numeric_value(entry) for entry in entries)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Initial K2 values must be finite.")
    return values




def parse_angle_list(text: str, count: int) -> np.ndarray:
    """The angles (degrees) of a typed list, one per layer, separated by
    commas, semicolons or spaces; ValueError unless there are ``count``
    numbers."""
    tokens = [
        token
        for token in re.split(r"[,;\s]+", str(text).replace("\u2212", "-").strip())
        if token
    ]
    values = []
    for token in tokens:
        try:
            values.append(float(token))
        except ValueError:
            raise ValueError(f"The angles must be numbers: {token!r} is not.") from None
    if len(values) != int(count):
        raise ValueError(
            f"Enter one angle per layer: {int(count)} needed, {len(values)} given."
        )
    angles = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(angles)):
        raise ValueError("The angles must be finite numbers.")
    return angles


# Pixels solved per closed-form block; bounds temporary memory on big maps.
_CLOSED_FORM_BLOCK_PIXELS = 65536


@dataclass(frozen=True)
class _TwoFoldForm:
    """A model ``K0 + K1*(alpha + beta*cos(2*x + scale*K2 + phi))``, ``beta > 0``.

    ``scale`` is 2 when K2 is added to x (``sin(2*(x + K2))``,
    ``sin(x + K2)^2``), 1 when it is added to 2x (``sin(2*x + K2)``), and
    negative when K2 is subtracted. The default ``K0 + K1*sin(2*(x + K2))``
    is ``(0, 1, 2, -pi/2)``; ``K0 + K1*sin(x + K2)^2``, which is
    ``K0 + K1*(1/2 - cos(2*x + 2*K2)/2)``, is ``(1/2, 1/2, 2, pi)``.
    """

    alpha: float = 0.0
    beta: float = 1.0
    scale: float = 2.0
    phi: float = -0.5 * np.pi

    def values(self, x: np.ndarray, coefficients) -> np.ndarray:
        k0, k1, k2 = coefficients
        return k0 + k1 * (
            self.alpha + self.beta * np.cos(2.0 * x + self.scale * k2 + self.phi)
        )


# K2 added to x inside 2*(...) or in a square, added to 2*x, or subtracted.
_TWO_FOLD_SCALES = (2.0, 1.0, -2.0, -1.0)


def _snapped(value: float, step: float) -> float:
    """``value`` as the nearest multiple of ``step`` when it is that multiple
    up to rounding, so the constants of the usual forms are exact."""
    nearest = step * round(value / step)
    return nearest if abs(value - nearest) <= 1e-12 * max(1.0, abs(value)) else value


def _two_fold_model_form(
    model: Callable[[np.ndarray, np.ndarray], np.ndarray],
    parameter_names: tuple[str, ...],
) -> _TwoFoldForm | None:
    """Return the :class:`_TwoFoldForm` that ``model`` is, or ``None``.

    Covers sines and cosines of ``2*(x + K2)`` or ``2*x + K2``, squared
    sines and cosines such as ``sin(x + K2)^2``, K2 subtracted instead of
    added, a sign or factor on the K1 term, and any other spelling of one
    of them. alpha, beta and phi are read from the model at K = (0, 1, 0);
    the form is then checked against the model at coefficients of every
    sign. Returns ``None`` for any other model.
    """
    if len(parameter_names) != 3:
        return None
    rng = np.random.default_rng(20261113)
    x = rng.uniform(-np.pi, np.pi, 17)
    # Every sign pattern of (K0, K1, K2), so abs(K1) and the like fail.
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=3)))
    samples = signs * rng.uniform(0.2, 2.0, signs.shape)
    try:
        with np.errstate(all="raise"):
            unit = np.asarray(model(x, np.array([0.0, 1.0, 0.0])), dtype=np.float64)
            actual = [
                np.asarray(model(x, coefficients), dtype=np.float64)
                for coefficients in samples
            ]
    except (FloatingPointError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
    if unit.shape != x.shape or not np.all(np.isfinite(unit)):
        return None
    design = np.column_stack([np.ones_like(x), np.cos(2.0 * x), np.sin(2.0 * x)])
    (alpha, cosine, sine), *_rest = np.linalg.lstsq(design, unit, rcond=None)
    # alpha + beta*cos(2x + phi) = alpha + beta*cos(phi)*cos(2x) - beta*sin(phi)*sin(2x)
    beta = float(np.hypot(cosine, sine))
    # A K1 term that is (nearly) constant in x is not a two-fold model.
    if not (np.isfinite(beta) and beta > 1e-9 * max(1.0, abs(float(alpha)))):
        return None
    phi = _snapped(float(np.arctan2(-sine, cosine)), 0.25 * np.pi)
    if phi <= -np.pi:
        phi += 2.0 * np.pi
    alpha = _snapped(float(alpha), 0.25)
    beta = _snapped(beta, 0.25)
    for scale in _TWO_FOLD_SCALES:
        form = _TwoFoldForm(alpha, beta, scale, phi)
        if all(
            values.shape == x.shape
            and np.allclose(values, form.values(x, c), rtol=1e-10, atol=1e-12)
            for values, c in zip(actual, samples)
        ):
            return form
    return None


def _amplitude_range(lower: float, upper: float) -> tuple[float, float]:
    """Return the attainable ``|K1|`` interval for ``lower <= K1 <= upper``."""
    if lower <= 0.0 <= upper:
        return 0.0, max(-lower, upper)
    if lower > 0.0:
        return lower, upper
    return -upper, -lower


def _min_on_circle(
    radius: np.ndarray,
    m_cc: np.ndarray,
    m_ss: np.ndarray,
    m_cs: np.ndarray,
    g_c: np.ndarray,
    g_s: np.ndarray,
) -> np.ndarray:
    """Minimize ``v.M.v - 2 g.v`` over ``|v| = radius``; return the angle.

    The stationary equation becomes a quartic in tan(theta/2). Evaluate
    every real stationary point so narrow, competing minima are retained.
    """
    result = np.zeros(len(radius))
    for index, (r, cc, ss, cs, gc, gs) in enumerate(zip(radius, m_cc, m_ss, m_cs, g_c, g_s)):
        hd = 0.5 * (cc - ss)
        polynomial = np.array([
            r * cs + gs, 4 * r * hd + 2 * gc, -6 * r * cs,
            -4 * r * hd + 2 * gc, r * cs - gs,
        ])
        magnitude = np.max(np.abs(polynomial))
        if magnitude == 0 or r == 0:
            continue
        roots = np.roots(polynomial / magnitude)
        real = roots.real[np.abs(roots.imag) <= 1e-8 * (1 + np.abs(roots.real))]
        candidates = np.r_[0.0, np.pi, 2 * np.arctan(real)]
        c, s = np.cos(candidates), np.sin(candidates)
        objective = r**2 * (cc * c*c + ss * s*s + 2 * cs * c*s) - 2*r*(gc*c + gs*s)
        result[index] = candidates[np.argmin(objective)]
    return result


def _closed_form_xmld_fit(
    values: np.ndarray,
    angles: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    coefficient_maps: np.ndarray,
    chi_square: np.ndarray,
    success: np.ndarray,
    progress: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    model_form: _TwoFoldForm = _TwoFoldForm(),
) -> np.ndarray:
    """Solve ``K0 + K1*(alpha + beta*cos(2*x + scale*K2 + phi))`` exactly
    for every pixel.

    ``model_form`` holds alpha, beta, scale and phi; the default is
    ``K0 + K1*sin(2*(x + K2))``. The model equals
    ``C + A*cos(2x) + B*sin(2x)`` with ``C = K0 + alpha*K1``,
    ``A = beta*K1*cos(scale*K2 + phi)`` and
    ``B = -beta*K1*sin(scale*K2 + phi)``: a linear least-squares
    problem per pixel, solved here in batch over each pixel's finite
    samples. When the unconstrained amplitude violates the ``K1`` bounds,
    the convex objective's constrained minimum lies on the circle
    ``|(A, B)| = beta*bound``, which is solved directly. ``K0``, ``K1``
    and ``K2`` are then expressed in an equivalent form inside the bounds.

    Results are written in place. Returns a boolean ``(rows, columns)`` mask
    of solved pixels; the rest (fewer than three usable samples, degenerate
    angle coverage, or no representation inside the ``K0``/``K2`` bounds)
    are left for the iterative fitter.
    """
    rows, columns = values.shape[1:]
    solved = np.zeros((rows, columns), dtype=bool)
    angle_ok = np.isfinite(angles)
    safe_angles = np.where(angle_ok, angles, 0.0)
    cos2 = np.cos(2.0 * safe_angles)
    sin2 = np.sin(2.0 * safe_angles)
    amplitude_min, amplitude_max = _amplitude_range(float(lower[1]), float(upper[1]))
    flat_values = values.reshape(values.shape[0], -1)
    flat_coefficients = coefficient_maps.reshape(3, -1)
    flat_chi_square = chi_square.reshape(-1)
    flat_success = success.reshape(-1)
    flat_solved = solved.reshape(-1)
    alpha, beta = model_form.alpha, model_form.beta
    scale, phi = model_form.scale, model_form.phi
    # Equivalent (K1, K2) representations (K0 follows K1 when alpha is not 0).
    representations = _equivalent_representations(2.0 * np.pi / abs(scale))
    total = flat_values.shape[1]
    for start in range(0, total, _CLOSED_FORM_BLOCK_PIXELS):
        _raise_if_cancelled(cancelled)
        stop = min(start + _CLOSED_FORM_BLOCK_PIXELS, total)
        block = flat_values[:, start:stop]
        weights = (np.isfinite(block) & angle_ok[:, None]).astype(np.float64)
        observed = np.where(weights > 0, block, 0.0)
        count = weights.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_c = (cos2 @ weights) / count
            mean_s = (sin2 @ weights) / count
            mean_y = observed.sum(axis=0) / count
            m_cc = (cos2**2) @ weights - count * mean_c**2
            m_ss = (sin2**2) @ weights - count * mean_s**2
            m_cs = (cos2 * sin2) @ weights - count * mean_c * mean_s
            g_c = cos2 @ observed - count * mean_c * mean_y
            g_s = sin2 @ observed - count * mean_s * mean_y
            determinant = m_cc * m_ss - m_cs**2
            usable = (
                (count >= 3)
                & np.isfinite(determinant)
                & (determinant > 1e-10 * (m_cc + m_ss) ** 2)
            )
            a = np.where(usable, (m_ss * g_c - m_cs * g_s) / determinant, np.nan)
            b = np.where(usable, (m_cc * g_s - m_cs * g_c) / determinant, np.nan)
        # |K1|
        amplitude = np.hypot(a, b) / beta
        clamp_amplitude = np.where(
            amplitude < amplitude_min,
            amplitude_min,
            np.where(amplitude > amplitude_max, amplitude_max, np.nan),
        )
        clamped = usable & np.isfinite(clamp_amplitude)
        if clamped.any():
            radius = beta * clamp_amplitude[clamped]
            theta = _min_on_circle(
                radius,
                m_cc[clamped],
                m_ss[clamped],
                m_cs[clamped],
                g_c[clamped],
                g_s[clamped],
            )
            a[clamped] = radius * np.cos(theta)
            b[clamped] = radius * np.sin(theta)
            # Use the bound itself, not hypot(), to stay exactly feasible.
            amplitude[clamped] = clamp_amplitude[clamped]
        # C = K0 + alpha*K1
        offset = mean_y - a * mean_c - b * mean_s
        predicted = (
            offset[None, :] + a[None, :] * cos2[:, None] + b[None, :] * sin2[:, None]
        )
        residual = np.where(weights > 0, block - predicted, 0.0)
        chisq = np.einsum("ij,ij->j", residual, residual)
        phase = (np.arctan2(-b, a) - phi) / scale
        chosen = np.zeros(offset.shape, dtype=bool)
        k0 = np.full(offset.shape, np.nan)
        k1 = np.full(offset.shape, np.nan)
        k2 = np.full(offset.shape, np.nan)
        for sign, shift in representations:
            candidate_k1 = sign * amplitude
            candidate_k0 = offset - alpha * candidate_k1
            candidate_k2 = phase + shift
            feasible = (
                ~chosen
                & usable
                & (candidate_k0 >= lower[0])
                & (candidate_k0 <= upper[0])
                & (candidate_k1 >= lower[1])
                & (candidate_k1 <= upper[1])
                & (candidate_k2 >= lower[2])
                & (candidate_k2 <= upper[2])
            )
            k0[feasible] = candidate_k0[feasible]
            k1[feasible] = candidate_k1[feasible]
            k2[feasible] = candidate_k2[feasible]
            chosen |= feasible
        indices = np.flatnonzero(chosen) + start
        flat_coefficients[0, indices] = k0[chosen]
        flat_coefficients[1, indices] = k1[chosen]
        flat_coefficients[2, indices] = k2[chosen]
        flat_chi_square[indices] = chisq[chosen]
        flat_success[indices] = True
        flat_solved[indices] = True
        if progress is not None:
            progress(int(np.count_nonzero(chosen)))
    return solved



def _equivalent_representations(period: float) -> list[tuple[float, float]]:
    """``(sign of K1, shift of K2)`` pairs that leave a two-fold model
    unchanged: K2 has period ``period``, and a sign flip of K1 is a shift
    of half of it. Phases from arctan2, shifted by these, reach every K2
    window up to two periods away from 0."""
    return [
        (sign, shift + turns * period)
        for sign, shift in ((1.0, 0.0), (-1.0, 0.5 * period))
        for turns in (0, -1, 1, -2, 2)
    ]


def _two_fold_start(x: np.ndarray, y: np.ndarray, start: np.ndarray) -> np.ndarray | None:
    """``start`` with K0, K1 and K2 of K0 + K1*sin(2*(x + K2)) fitted
    exactly to ``y`` (linear least squares in 1, cos 2x and sin 2x; K2 in
    -pi/2 .. pi/2): a start near the best fit of models built on that term."""
    design = np.column_stack([np.ones_like(x), np.cos(2.0 * x), np.sin(2.0 * x)])
    try:
        (offset, cosine, sine), *_rest = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite((offset, cosine, sine))):
        return None
    seed = np.array(start, dtype=np.float64, copy=True)
    seed[0] = offset
    seed[1] = float(np.hypot(cosine, sine))
    # K1 sin(2x + 2K2) = K1 sin 2K2 cos 2x + K1 cos 2K2 sin 2x
    seed[2] = (0.5 * float(np.arctan2(cosine, sine)) + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    return seed


def _form_start(
    x: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    form: _TwoFoldForm,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray | None:
    """``start`` with K0, K1 and K2 of the two-fold ``form`` fitted exactly
    to ``y`` (linear least squares in 1, cos 2x and sin 2x), written as the
    equivalent representation that lies inside the bounds: K2 first, then
    K1, then K0. A start clipped to a K2 bound could stop there."""
    design = np.column_stack([np.ones_like(x), np.cos(2.0 * x), np.sin(2.0 * x)])
    try:
        (offset, cosine, sine), *_rest = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite((offset, cosine, sine))):
        return None
    # cosine = beta*K1*cos(scale*K2 + phi), sine = -beta*K1*sin(scale*K2 + phi)
    amplitude = float(np.hypot(cosine, sine)) / form.beta
    phase = (float(np.arctan2(-sine, cosine)) - form.phi) / form.scale
    best, best_score = None, None
    for sign, shift in _equivalent_representations(2.0 * np.pi / abs(form.scale)):
        k1 = sign * amplitude
        candidate = (float(offset) - form.alpha * k1, k1, phase + shift)
        inside = [lower[i] <= value <= upper[i] for i, value in enumerate(candidate)]
        score = (inside[2], inside[1], inside[0])
        if best_score is None or score > best_score:
            best, best_score = candidate, score
    seed = np.array(start, dtype=np.float64, copy=True)
    seed[:3] = best
    return seed


def fit_xmld_map(
    data: np.ndarray,
    angles_radians: np.ndarray,
    *,
    fit_function: str = DEFAULT_XMLD_FIT_FUNCTION,
    constraints: str = DEFAULT_XMLD_CONSTRAINTS,
    multiple_initial_values: bool = False,
    initial_guesses: tuple[float, ...] = DEFAULT_XMLD_INITIAL_GUESSES,
    num_workers: int = 1,
    progress_callback: Callable[[int, int], None] | None = None,
    closed_form: bool = True,
    cancelled: Callable[[], bool] | None = None,
) -> XMLDFitResult:
    """Fit ``fit_function`` to every pixel's angle dependence.

    For ``K0 + K1*sin(2*(x + K2))`` (the default) and every other model of
    the form ``K0 + K1*(alpha + beta*cos(2*x + scale*K2 + phi))`` (see
    :func:`_two_fold_model_form`: ``cos(2*(x + K2))``, ``sin(2*x + K2)``,
    ``sin(x + K2)^2``, ``cos(x - K2)^2`` and the like), every pixel with at
    least three usable samples is solved exactly (including the ``K1`` bounds),
    which is orders of magnitude faster than per-pixel iterative fitting and
    returns the global minimum when the linear solution or amplitude-bound
    solution satisfies the remaining parameter bounds. Remaining pixels, and
    every pixel of other models, use bounded ``scipy.optimize.least_squares``. Set
    ``closed_form=False`` to force the iterative fitter everywhere.

    ``cancelled`` is polled between pixels and blocks; when it returns true
    the fit stops promptly and :class:`XMLDFitCancelled` is raised.
    """
    started = time.perf_counter()
    values = np.asarray(data, dtype=np.float64)
    angles = np.asarray(angles_radians, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("XMLD fitting requires a 3D stack.")
    if values.shape[0] != angles.size:
        raise ValueError("The angle axis must match the number of stack layers.")
    if angles.size < 3:
        raise ValueError("XMLD fitting requires at least three angles.")
    model, parameter_names = compile_fit_function(fit_function)
    lower, upper = parse_constraints(constraints, parameter_names)
    # The two-fold form the model is, if any: solved exactly below, and one
    # more start for the iterative fitter.
    model_form = _two_fold_model_form(model, parameter_names)
    rows, columns = values.shape[1:]
    coefficient_maps = np.full(
        (len(parameter_names), rows, columns),
        np.nan,
        dtype=np.float64,
    )
    chi_square = np.full((rows, columns), np.nan, dtype=np.float64)
    success = np.zeros((rows, columns), dtype=bool)
    total = rows * columns

    def fit_pixel(row: int, column: int):
        from scipy.optimize import least_squares
        signal = values[:, row, column]
        finite = np.isfinite(signal) & np.isfinite(angles)
        if np.count_nonzero(finite) < max(3, len(parameter_names)):
            return row, column, None, np.nan, False
        x = angles[finite]
        y = signal[finite]
        initial = np.zeros(len(parameter_names), dtype=np.float64)
        initial[0] = float(np.mean(y))
        if len(initial) > 1:
            initial[1] = max(0.5 * float(np.max(y) - np.min(y)), 1e-3)
        guesses = [initial]
        if len(initial) > 2:
            # Also from the exact fit of K0 + K1*sin(2*(x + K2)): one start
            # can end in a local minimum (one pixel in ten of a model with a
            # second harmonic in a test); with this one too none did, as
            # many starts over the whole phase range.
            seed = _two_fold_start(x, y, initial)
            if seed is not None:
                guesses.append(seed)
            if model_form is not None:
                # And from the same fit in a two-fold model's own terms,
                # inside the bounds (the start above is in the default
                # model's, and a K2 outside a K2 window is clipped to its
                # edge). More starts: never a worse best fit.
                own = _form_start(x, y, initial, model_form, lower, upper)
                if own is not None and (
                    seed is None or not np.allclose(own, seed, rtol=1e-12, atol=1e-12)
                ):
                    guesses.append(own)
        if multiple_initial_values and len(initial) > 2:
            for phase in initial_guesses:
                candidate = initial.copy()
                candidate[2] = float(phase)
                guesses.append(candidate)
        best = None
        for guess in guesses:
            guess = np.maximum(np.minimum(guess, upper), lower)
            try:
                fitted = least_squares(
                    lambda coefficients: model(x, coefficients) - y,
                    guess,
                    bounds=(lower, upper),
                    method="trf",
                )
            except (FloatingPointError, ValueError):
                continue
            residual = model(x, fitted.x) - y
            chisq = float(np.sum(np.square(residual)))
            if np.isfinite(chisq) and (
                best is None or chisq < best[1]
            ):
                best = (np.asarray(fitted.x), chisq, bool(fitted.success))
        if best is None:
            return row, column, None, np.nan, False
        return row, column, *best

    done = 0

    def report(count: int) -> None:
        nonlocal done
        done += count
        if progress_callback is not None and count:
            progress_callback(done, total)

    solved = np.zeros((rows, columns), dtype=bool)
    _raise_if_cancelled(cancelled)
    if closed_form and model_form is not None:
        solved = _closed_form_xmld_fit(
            values,
            angles,
            lower,
            upper,
            coefficient_maps,
            chi_square,
            success,
            progress=report,
            cancelled=cancelled,
            model_form=model_form,
        )
    closed_form_pixels = int(np.count_nonzero(solved))
    closed_form_seconds = time.perf_counter() - started

    def fit_row(row: int):
        results = []
        for column in np.flatnonzero(~solved[row]):
            if cancelled is not None and cancelled():
                break
            results.append(fit_pixel(row, column))
        return results

    remaining_rows = [row for row in range(rows) if not solved[row].all()]
    workers = max(1, min(int(num_workers), max(1, len(remaining_rows))))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(fit_row, row)
            for row in remaining_rows
        ]
        for future in as_completed(futures):
            if cancelled is not None and cancelled():
                # Queued rows return immediately once cancelled.
                executor.shutdown(wait=True, cancel_futures=True)
                break
            row_results = future.result()
            for row, column, coefficients, chisq, fitted in row_results:
                if coefficients is not None:
                    coefficient_maps[:, row, column] = coefficients
                    chi_square[row, column] = chisq
                    success[row, column] = fitted
            report(len(row_results))
    if cancelled is not None and cancelled():
        LOGGER.info(
            "XMLD fit aborted after %.2fs (%d of %d pixels done)",
            time.perf_counter() - started,
            done,
            total,
        )
        raise XMLDFitCancelled("XMLD fit aborted.")
    LOGGER.info(
        "XMLD fit %dx%d, %d angles: %d pixels exact (%.2fs), %d iterative, "
        "%d failed; %.2fs total",
        rows,
        columns,
        angles.size,
        closed_form_pixels,
        closed_form_seconds,
        total - closed_form_pixels,
        int(total - np.count_nonzero(success)),
        time.perf_counter() - started,
    )
    return XMLDFitResult(
        coefficients=coefficient_maps,
        chi_square=chi_square,
        success=success,
        parameter_names=parameter_names,
        error_count=int(total - np.count_nonzero(success)),
        closed_form_pixels=closed_form_pixels,
    )
