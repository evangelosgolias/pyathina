from __future__ import annotations

import ast
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import itertools
import re
from typing import Callable, Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from pyathina.complex_data import ComplexWarning
from pyathina.curve_drawing import ProfileCurve
from pyathina.figure_clipboard import make_copy_figure_button
from pyathina.fit_errors import FitErrors
from pyathina.formatting import typed_list
from pyathina.formulas import refuse_power_chains, refuse_wrong_arguments
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.models import ImageStack
from pyathina.plot_defaults import show_grid
from pyathina.theme import apply_plot_theme
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import ElidedLabel
from pyathina.thread_limits import one_matrix_thread


LOGGER = logging.getLogger(__name__)

# x is the light's angle (of its linear polarization) in the lab, and K2 the
# angle where the signal is largest, or smallest (pyathina.xmld_angle). Until
# 1.33 the fit was K0 + K1*sin(2*(x + K2)), whose K2 is neither: its signal is
# largest at 45 degrees - K2.
XMLD_LARGEST_FIT_FUNCTION = "K0 + K1*cos(2*(x - K2))"
XMLD_SMALLEST_FIT_FUNCTION = "K0 - K1*cos(2*(x - K2))"
DEFAULT_XMLD_FIT_FUNCTION = XMLD_LARGEST_FIT_FUNCTION
# The XMLD signal has a 180 degree period in x. In cos(2*(x - K2)) that is
# also K2's period, so -pi/2 < K2 <= pi/2 covers every orientation with
# K1 >= 0. (K1 > 1e-3, Igor athina's, kept iterative fits away from K1 = 0;
# the exact solution needs no floor, which raised every weaker amplitude
# to 0.001.)
DEFAULT_XMLD_CONSTRAINTS = "K1 >= 0\nK2 > -pi/2\nK2 <= pi/2"
DEFAULT_XMLD_INITIAL_GUESSES = (-np.pi / 4.0, 0.0, np.pi / 4.0)

# The interactive fit window's points and curve.
XMLD_DATA_SYMBOL_SIZE = 9
XMLD_DATA_SYMBOL_COLOR = "#d62728"
LINE_GAP = "   ·   "
XMLD_FIT_CURVE_COLOR = "#1565c0"
XMLD_FIT_CURVE_WIDTH = 3

_FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    # As in Igor. (Python's log is the natural one.)
    "ln": np.log,
    "log": np.log10,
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
    # Pixels with nothing to fit (a mask), as the corners a rotation leaves
    # empty: no coefficients there, and no errors either.
    left_out: np.ndarray | None = None

    @property
    def left_out_count(self) -> int:
        return 0 if self.left_out is None else int(np.count_nonzero(self.left_out))


class XMLDInteractiveFitWindow(QMainWindow):
    """Interactive fit of a dataset (Inspect XMLD fit): the measured points
    of one pixel and the curve fitted to them, for the pixel under cursor A
    on an image of the fit. One line above the graph reads the pixel and
    the fit's parameters (K2 in degrees, as its map); Error bars and Error
    band draw the errors; Save asks to keep the points and the curve
    (``save_requested``)."""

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
        self.set_source_name(source_name)
        self.resize(600, 430)
        self.source = source
        self.result = result
        self.angles = np.asarray(angles_radians, dtype=np.float64)
        self.fit_function = str(fit_function)
        self.model, names = compile_fit_function(fit_function)
        self._is_wave = _two_fold_model_form(self.model, names) is not None
        self.row: int | None = None
        self.column: int | None = None

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.plot = pg.PlotWidget(axisItems=look_axes())
        apply_plot_theme(self.plot)
        show_grid(self.plot)
        self.plot.setLabel("bottom", "Angle", units="deg")
        self.plot.setLabel("left", "Intensity")
        legend = self.plot.addLegend(offset=(8, 8))
        self.fit_curve = ProfileCurve(
            pen=pg.mkPen(XMLD_FIT_CURVE_COLOR, width=XMLD_FIT_CURVE_WIDTH),
            name="fit",
        )
        # The points over the curve.
        self.data_curve = ProfileCurve(
            pen=None,
            symbol="o",
            symbolSize=XMLD_DATA_SYMBOL_SIZE,
            symbolBrush=XMLD_DATA_SYMBOL_COLOR,
            symbolPen=pg.mkPen(XMLD_DATA_SYMBOL_COLOR),
            name="data",
        )
        for curve in (self.fit_curve, self.data_curve):
            self.plot.addItem(curve)
        self.errors = FitErrors(
            self.data_curve, self.fit_curve, (XMLD_DATA_SYMBOL_COLOR, XMLD_FIT_CURVE_COLOR), self._show_line
        )
        self.look = GraphLook(self, self.plot.getPlotItem(), legend=legend, legend_usual=lambda: False)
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
        self.toolbar.add_end(self.errors.btn_bars, self.errors.btn_band, self.btn_copy_figure, self.btn_save)
        # One line that shortens itself: it never widens the window.
        self.line = ElidedLabel()
        self.line.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.toolbar)
        layout.addWidget(self.line)
        layout.addWidget(self.plot, stretch=1)
        self.setCentralWidget(central)

    def set_source_name(self, name: str) -> None:
        """The name of the fitted stack, in the title: it can be renamed."""
        self.source_name = str(name)
        self.setWindowTitle(f"Interactive fit of {name}")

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
        measured = np.isfinite(fit["signal"])  # none in an empty corner
        self.data_curve.setData(fit["angles_degrees"][measured], fit["signal"][measured])
        self.fit_curve.setData(
            fit["fit_angles_degrees"], fit["fit_values"]
        )
        scatter, of_curve = fit["scatter"], fit["fit_errors"]
        self.errors.take(np.full(np.count_nonzero(measured) if np.isfinite(scatter) else 0, scatter), of_curve)
        self._show_line()

    def _show_line(self) -> None:
        if self.row is None:
            return
        fit = self.pixel_fit()
        place, *rest = self.line_text(fit).split(LINE_GAP)
        if self.errors.wanted() and not fit["errors"] and not fit["left_out"]:
            few = int(np.count_nonzero(np.isfinite(fit["signal"]))) <= len(fit["coefficients"])
            rest.insert(0, "no errors here: " + ("too few points" if few else "the points lie on the curve"))
        text = LINE_GAP.join([place, *rest])
        self.line.setText(text)
        self.line.setToolTip(text)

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
        errors = self._errors(row, column, coefficients)
        scatter, of_curve = self._scatter(row, column, coefficients) if errors else (float("nan"), np.zeros(0))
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
            "errors": errors,
            "scatter": scatter,
            "fit_errors": of_curve,
            "chi_square": float(self.result.chi_square[row, column]),
            "success": bool(np.asarray(self.result.success)[row, column]),
            "left_out": self._left_out(row, column),
        }

    def _errors(self, row: int, column: int, coefficients: np.ndarray) -> dict[str, float]:
        """The standard errors of the coefficients of one pixel, from how far
        its points lie from the curve. {} where that does not tell: with as
        many parameters as points, or points on the curve. Infinite for one
        that changes nothing but the last digits, as the angle of a wave
        without a size: their rounding would make K1's error too large."""
        signal = np.asarray(self.source.data[:, row, column], dtype=np.float64)
        used = np.isfinite(signal) & np.isfinite(self.angles)
        spare = int(np.count_nonzero(used)) - coefficients.size
        if spare < 1 or not np.isfinite(coefficients).all():
            return {}
        slopes, told = self._slopes(self.angles[used], coefficients, float(np.ptp(signal[used])))
        slopes = slopes[:, told]
        sizes = np.linalg.norm(slopes, axis=0)
        spread = np.full(coefficients.size, np.inf)
        spread[told] = np.diag(np.linalg.pinv((slopes / sizes).T @ (slopes / sizes))) / sizes**2
        errors = np.sqrt(float(self.result.chi_square[row, column]) / spare * spread)
        if np.isnan(errors).any() or errors[1:2].sum() <= 1e-6 * np.abs(coefficients[1:2]).sum():
            return {}
        return {name: float(error) for name, error in zip(self.result.parameter_names, errors)}

    def _slopes(self, angles: np.ndarray, coefficients: np.ndarray, height: float) -> tuple[np.ndarray, list[bool]]:
        """How the curve at ``angles`` changes with each coefficient (a column
        each), and whether that is more than the last digits. ``height``: that
        of the signal."""
        columns, told = [], []
        for index, value in enumerate(coefficients):
            step = np.zeros(coefficients.size)
            step[index] = 1e-5 * max(abs(value), 1e-3 * height, 1e-30) if index < 2 else 1e-5
            curves = [self.model(angles, coefficients + side * step) for side in (1.0, -1.0)]
            change = curves[0] - curves[1]
            told.append(np.linalg.norm(change) > 10.0 * np.finfo(float).eps * np.linalg.norm(curves[0]))
            columns.append(change / (2.0 * step[index]))
        return np.column_stack(columns), told

    def _scatter(self, row: int, column: int, coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        """How far the points of a pixel scatter about its curve (one standard
        deviation), and the standard error of the curve where it is drawn, from
        all coefficients together."""
        signal = np.asarray(self.source.data[:, row, column], dtype=np.float64)
        used = np.isfinite(signal) & np.isfinite(self.angles)
        scatter = float(np.sqrt(self.result.chi_square[row, column] / (np.count_nonzero(used) - coefficients.size)))
        # Without a size a wave does not change with its angle, and the curve
        # would look too sure: it could be a small wave at any angle. The error
        # of a wave does not depend on its size, and a thousandth of the scatter
        # is far below what the points tell.
        sized = coefficients.copy()
        if sized.size > 1 and abs(sized[1]) < 1e-3 * scatter:
            sized[1] = math.copysign(1e-3 * scatter, sized[1])
        height = float(np.ptp(signal[used]))
        at_points, _told = self._slopes(self.angles[used], sized, height)
        drawn, _told = self._slopes(self._fit_angles(), sized, height)
        sizes = np.linalg.norm(at_points, axis=0)
        sizes[sizes == 0.0] = 1.0
        shared = np.linalg.pinv((at_points / sizes).T @ (at_points / sizes))
        drawn = drawn / sizes
        return scatter, scatter * np.sqrt(np.maximum(np.einsum("ai,ij,aj->a", drawn, shared, drawn), 0.0))

    def _left_out(self, row: int, column: int) -> str:
        """Why the fit left a pixel out (it has no values there then), or ""."""
        if np.isfinite(self.result.coefficients[:, row, column]).any():
            return ""
        pixel = np.asarray(self.source.data[:, row : row + 1, column : column + 1], dtype=np.float64)
        needed = max(3, len(self.result.parameter_names))
        if nothing_to_fit(pixel, self.angles, needed)[0, 0]:
            values = int(np.count_nonzero(np.isfinite(pixel[np.isfinite(self.angles)])))
            return f"{values} values, {needed} needed" if values < needed else "no signal that changes with the angle"
        if self._is_wave and _without_a_direction(pixel, self.angles)[0, 0]:
            return "too few different light angles"
        return ""

    @staticmethod
    def line_text(fit: dict) -> str:
        """p and q of the pixel, the parameters (K2 in degrees) with their
        errors, and chi-square. K2 has none when K1 is below three of its
        own: the angle can be any then."""
        parts = [f"p {fit['column']}, q {fit['row']}"]
        if fit["left_out"]:
            parts.append(f"nothing to fit here ({fit['left_out']})")
            return LINE_GAP.join(parts)
        errors = fit.get("errors", {})
        clear = "K1" in errors and abs(fit["coefficients"]["K1"]) >= 3.0 * errors["K1"]
        for name, value in fit["coefficients"].items():
            error = f" ± {np.rad2deg(errors[name]) if name == 'K2' else errors[name]:.2g}" if name in errors else ""
            if not np.isfinite(errors.get(name, 0.0)) or name == "K2" and error and not clear:
                error = " (uncertain)"
            if name == "K2":
                parts.append(f"K2 = {np.rad2deg(value):.6g}°" + (f"{error}°" if "±" in error else error))
            else:
                parts.append(f"{name} = {value:.6g}{error}")
        parts.append(f"χ² = {fit['chi_square']:.4g}")
        if not fit["success"]:
            parts.append("fit failed")
        return LINE_GAP.join(parts)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)


class FitModel:
    """A typed fit function, compiled once: called with x and the
    coefficients K0, K1…, many thousand times by a fit. NumPy's warnings are
    off in it: an overflow (exp at a trial step) is no error, and the function
    has no builtins to warn with (it ended the fit: KeyError '__import__')."""

    def __init__(self, function: Callable, count: int) -> None:
        self._function = function
        self._count = count

    def __call__(self, x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        values = [float(coefficients[index]) for index in range(self._count)]
        with np.errstate(all="ignore"):
            try:
                return np.asarray(self._function(x, *values), dtype=np.float64)
            except (ZeroDivisionError, OverflowError):
                # 2*pi/K2 at the start K2 = 0 ended the whole fit: NumPy's
                # numbers give inf there, and only that start is left out.
                values = [np.float64(value) for value in values]
                return np.asarray(self._function(x, *values), dtype=np.float64)

    def at_each(self, x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        """The function at ``x`` for every row of ``coefficients``, as rows."""
        x = np.asarray(x, dtype=np.float64)
        coefficients = np.asarray(coefficients, dtype=np.float64)
        columns = (coefficients[:, index, None] for index in range(self._count))
        with np.errstate(all="ignore"):
            values = np.asarray(self._function(x[None, :], *columns), dtype=np.float64)
        return np.broadcast_to(values, (coefficients.shape[0], x.size))


def compile_fit_function(
    expression: str,
) -> tuple[FitModel, tuple[str, ...]]:
    normalized = str(expression).strip().replace("^", "**")
    if not normalized:
        raise ValueError("Fit function cannot be empty.")
    tree = ast.parse(normalized, mode="eval")
    # a^b^c: Igor reads (a^b)^c, Python a^(b^c). Neither without brackets.
    refuse_power_chains(tree, normalized)
    refuse_wrong_arguments(tree)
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
    parameter_names = tuple(f"K{index}" for index in range(maximum + 1))
    # As a function of x, K0, K1…: names are the same in capitals or not.
    known = {name.casefold(): name for name in ("x", *_FUNCTIONS, *_CONSTANTS)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            parameter = re.fullmatch(r"[Kk](\d+)", node.id)
            node.id = f"K{int(parameter.group(1))}" if parameter else known[node.id.casefold()]
    arguments = ast.parse(f"lambda x, {', '.join(parameter_names)}: 0", mode="eval").body
    arguments.body = tree.body
    code = compile(ast.fix_missing_locations(ast.Expression(arguments)), "<xmld-fit-function>", "eval")
    function = eval(code, {"__builtins__": {}, **_FUNCTIONS, **_CONSTANTS})
    return FitModel(function, len(parameter_names)), parameter_names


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
        if isinstance(node, ast.Name):
            if node.id.casefold() != "pi":
                raise ValueError(f"Invalid numeric constraint value: {text!r}.")
            node.id = "pi"  # Igor writes Pi
    try:
        return float(
            eval(
                compile(tree, "<xmld-constraint>", "eval"),
                {"__builtins__": {}},
                {"pi": np.pi},
            )
        )
    except (ArithmeticError, TypeError) as exc:  # pi/0, 10^400, (-1)^0.5
        raise ValueError(f"Invalid numeric constraint value: {text!r} ({exc}).") from None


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
    """The angles (degrees) of a typed list, one per layer
    (:func:`~pyathina.formatting.typed_list`); ValueError unless there are
    ``count`` numbers."""
    values = []
    for token in typed_list(text):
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
    negative when K2 is subtracted. The default ``K0 + K1*cos(2*(x - K2))``
    is ``(0, 1, -2, 0)``, ``K0 - K1*cos(2*(x - K2))`` is ``(0, 1, -2, pi)``
    and ``K0 + K1*sin(2*(x + K2))`` is ``(0, 1, 2, -pi/2)``;
    ``K0 + K1*sin(x + K2)^2``, which is
    ``K0 + K1*(1/2 - cos(2*x + 2*K2)/2)``, is ``(1/2, 1/2, 2, pi)``.
    """

    alpha: float = 0.0
    beta: float = 1.0
    scale: float = -2.0
    phi: float = 0.0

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
    except (FloatingPointError, ValueError, TypeError, ZeroDivisionError, OverflowError, ComplexWarning):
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
    ``K0 + K1*cos(2*(x - K2))``. The model equals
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


# Starts taken from the phases below, besides the two athina had until 1.33.
# With three, the fit reached the best of 25 starts spread over the phase on
# all 13 500 pixels of a test with nine models (a second harmonic as strong as
# 0.9 K1 among them); with two or one it missed one in 10 000, with those two
# alone one in 18. A start this close in K2 (radians) to the best fit so far is
# skipped, as the fit is there already: the test took 1.5 times the time of
# 1.33, not twice.
_PHASE_STARTS = 3
_SAME_PHASE = 0.2
# Instead of 0 where a formula has no value there (radians): a period K3 was
# found in 22 of 30 pixels of a test with both, with 1 alone in 4.
_INSTEAD_OF_ZERO = (1.0, np.pi)


def _phase_starts(
    model: FitModel,
    x: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[np.ndarray]:
    """Starts for a model built on a two-fold wave (with a second harmonic
    or a slope added, say): ``start`` with K0 and K1 of the wave fitted
    exactly to ``y`` (linear least squares in 1, cos 2x and sin 2x) and K2
    at the phases it has in the usual ways to write that wave: K2 added to
    x, subtracted from it, or added to 2x, in a sine or a cosine of either
    sign. Those the model itself describes ``y`` best with, inside the
    bounds, after the one of ``sin(2*(x + K2))``: the start athina had until
    1.33, so that no fit ends worse than it did there. After them as many
    with K1 negative, where the bounds allow it: a wave that is not the same
    with -K1 and K2 turned by 90° (``cos(x - K2)^4``) has minima of its own
    there."""
    design = np.column_stack([np.ones_like(x), np.cos(2.0 * x), np.sin(2.0 * x)])
    try:
        (offset, cosine, sine), *_rest = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return []
    if not np.all(np.isfinite((offset, cosine, sine))):
        return []

    def seed_at(phase: float, sign: float = 1.0) -> np.ndarray:
        seed = np.array(start, dtype=np.float64, copy=True)
        seed[:3] = offset, sign * float(np.hypot(cosine, sine)), phase
        return np.clip(seed, lower, upper)

    # K1 sin(2x + 2 K2) = K1 sin 2K2 cos 2x + K1 cos 2K2 sin 2x
    sine_phase = (0.5 * float(np.arctan2(cosine, sine)) + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    # The wave is largest at x = largest: A cos(2(x - largest)).
    largest = 0.5 * float(np.arctan2(sine, cosine))
    phases = [sign * largest + turn * 0.25 * np.pi for sign in (1.0, -1.0) for turn in range(8)]
    phases += [2.0 * sign * largest + turn * 0.5 * np.pi for sign in (1.0, -1.0) for turn in range(4)]

    def add_best(chosen: list[np.ndarray], sign: float, count: int) -> list[np.ndarray]:
        seeds = np.array([seed_at((phase + np.pi) % (2.0 * np.pi) - np.pi, sign) for phase in phases])
        with np.errstate(all="ignore"):
            misfits = np.sum(np.square(model.at_each(x, seeds) - y), axis=1)
        for index in np.argsort(misfits, kind="stable"):
            seed = seeds[index]
            if np.isfinite(misfits[index]) and all(abs(seed[2] - other[2]) > 1e-9 for other in chosen):
                chosen.append(seed)
                if len(chosen) == count:
                    break
        return chosen

    starts = add_best([seed_at(sine_phase)], 1.0, 1 + _PHASE_STARTS)
    return starts + add_best([], -1.0, _PHASE_STARTS) if lower[1] < 0.0 else starts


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


def _bounded_starts(
    x: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    form: _TwoFoldForm,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[np.ndarray]:
    """``start`` at the two best K2 of a ``form`` whose exact fit the bounds
    do not allow: K2 at 25 places over its range (or its period), each with
    the best K0 and K1 there, which are linear. Started at a K1 the bounds cut
    to 0, or of the wrong sign, a fit could stop there."""
    period = 2.0 * np.pi / abs(form.scale)
    low, high = float(lower[2]), float(upper[2])
    low = low if np.isfinite(low) else high - period if np.isfinite(high) else -0.5 * period
    k2 = np.linspace(low, high if np.isfinite(high) else low + period, 25)
    wave = form.values(x, (0.0, 1.0, k2[:, None]))
    mean, middle = wave.mean(axis=1), float(np.mean(y))
    with np.errstate(all="ignore"):
        free = np.sum((wave - mean[:, None]) * (y - middle), axis=1) / np.sum((wave - mean[:, None]) ** 2, axis=1)
        pairs = [(middle - free * mean, free)]
        # The best on the edges of the box of K0 and K1.
        for bound in (lower[1], upper[1]):
            pairs.append((np.clip(middle - bound * mean, lower[0], upper[0]), np.full(k2.size, bound)))
        for bound in (lower[0], upper[0]):
            slope = np.sum(wave * (y - bound), axis=1) / np.sum(wave**2, axis=1)
            pairs.append((np.full(k2.size, bound), np.clip(slope, lower[1], upper[1])))
        k0, k1 = (np.array([pair[index] for pair in pairs]) for index in (0, 1))
        misfit = np.sum(np.square(k0[..., None] + k1[..., None] * wave - y), axis=2)
        allowed = (k0 >= lower[0]) & (k0 <= upper[0]) & (k1 >= lower[1]) & (k1 <= upper[1])
    misfit = np.where(allowed & np.isfinite(misfit), misfit, np.inf)
    best = misfit.argmin(axis=0)
    along = np.concatenate([[np.inf], misfit.min(axis=0), [np.inf]])
    lowest = np.flatnonzero((along[1:-1] <= along[:-2]) & (along[1:-1] <= along[2:]) & np.isfinite(along[1:-1]))
    starts = []
    for index in lowest[np.argsort(along[1:-1][lowest], kind="stable")][:2]:
        seed = np.array(start, dtype=np.float64, copy=True)
        seed[:3] = k0[best[index], index], k1[best[index], index], k2[index]
        starts.append(seed)
    return starts


def _size_of(signal: np.ndarray | float) -> float:
    """The power of 2 that is as large as the largest of ``signal`` (not 0),
    or the next one: divided by it, a number keeps all its digits."""
    return float(2.0 ** np.ceil(np.log2(np.max(np.abs(signal)))))


def _in_unit_of_signal(model: FitModel, count: int, sizes: Sequence[float] = ()) -> np.ndarray:
    """A mask of the parameters that have the unit of the signal: with them
    2.5 times as large the function is, too. Of K0 + K1*cos(2*(x - K2)) +
    K3*cos(4*x) all but K2. All False where there are none such, as of a
    formula with a number of its own for the signal: 1 + K0*cos(2*x), or
    (K0 - 2e-10)*(1 + K1*cos(2*(x - K2))) for a signal of 1e-9. ``sizes``:
    those of the signals that are fitted (_size_of), which tell whether such
    a number counts beside them: 2e-10 is nothing beside 1."""
    mask = np.zeros(count, dtype=bool)
    if count > 10:  # (more than anyone fits; every choice of them is tried)
        return mask
    x = np.linspace(-1.3, 1.9, 23)
    some = np.array([np.linspace(0.63, 1.37, count), np.linspace(1.21, 0.38, count) ** 2])
    factors = (2.5, *(float(size) for size in sizes if np.isfinite(size) and size > 0.0))
    try:
        before = model.at_each(x, some)
        if not np.isfinite(before).all():
            return mask
        rounding = 1e-12 * float(np.max(np.abs(before)))

        def times(chosen: tuple[int, ...], factor: float) -> bool:
            larger = some.copy()
            larger[:, chosen] *= factor
            return np.allclose(model.at_each(x, larger), factor * before, rtol=1e-9, atol=factor * rounding)

        for size in range(1, count + 1):
            for chosen in itertools.combinations(range(count), size):
                if all(times(chosen, factor) for factor in factors):
                    mask[list(chosen)] = True
                    return mask
    except (ArithmeticError, TypeError, ValueError, ComplexWarning):
        pass
    return mask


def nothing_to_fit(values: np.ndarray, angles: np.ndarray, needed: int) -> np.ndarray:
    """A mask of the pixels of ``values`` (layers, rows, columns) that hold
    no angular signal: fewer than ``needed`` finite values (the corners a
    rotation leaves empty, the edges after a drift correction), or the same
    value in every layer (a region filled with zeros, say). A fit would give
    such a pixel an angle that means nothing."""
    shape = values.shape[1:]
    count = np.zeros(shape, dtype=np.int64)
    low, high = np.full(shape, np.inf), np.full(shape, -np.inf)
    for layer, usable in zip(values, np.isfinite(angles)):
        if usable:
            finite = np.isfinite(layer)
            count += finite
            np.minimum(low, layer, out=low, where=finite)
            np.maximum(high, layer, out=high, where=finite)
    return (count < needed) | (low == high)


def uneven_directions(angles: np.ndarray) -> float:
    """How much better light at ``angles`` (radians) fixes a wave in 2x along
    one direction than along the other, as the ratio of the two errors: 1 for
    angles all round 180°, 2 for 0° to 90°. Noise prefers directions by it."""
    doubled = 2.0 * np.asarray(angles, dtype=np.float64)
    design = np.column_stack([np.cos(doubled), np.sin(doubled)])
    least, most = np.linalg.svd(design - design.mean(axis=0), compute_uv=False)[::-1]
    return float(most / least) if least > 1e-9 * most else np.inf


def widest_gap(angles: np.ndarray) -> float:
    """The widest gap in degrees between neighbours of ``angles`` (radians)
    round the 180° after which light is polarized as before."""
    there = np.unique(np.round(np.mod(np.rad2deg(np.asarray(angles, dtype=np.float64)), 180.0), 6) % 180.0)
    return float(np.max(np.diff(np.append(there, there[0] + 180.0))))


def layers_with_values(data: np.ndarray, pixels=...) -> np.ndarray:
    """The numbers of the layers in which any of ``pixels`` has a value. One
    without (an image that could not be read, or was taken out by hand) counts
    as if it were not there, as in the fit of each pixel."""
    return np.array([index for index, layer in enumerate(data) if np.isfinite(layer[pixels]).any()], dtype=int)


def shared_wave(data: np.ndarray, angles: np.ndarray, pixels: np.ndarray) -> tuple[float, float]:
    """(amplitude, angle in degrees of the largest signal) of the wave
    K0 + K1*cos(2*(x - K2)) in the mean of each layer over ``pixels`` (a
    mask), those with a value in every layer that has any there. Light that
    falls or changes from image to image makes one in every pixel."""
    there = layers_with_values(data, pixels)
    layers, angles = [data[index] for index in there], np.asarray(angles, dtype=np.float64)[there]
    whole = pixels.copy()
    for layer in layers:
        whole &= np.isfinite(layer)
    if not whole.any():
        return 0.0, 0.0
    means = np.array([layer[whole].mean() for layer in layers])
    if not fixes_a_wave(angles)[0]:
        return 0.0, 0.0
    x = 2.0 * angles
    design = np.column_stack([np.ones(x.size), np.cos(x), np.sin(x)])
    _offset, cosine, sine = np.linalg.lstsq(design, means, rcond=None)[0]
    return float(np.hypot(cosine, sine)), float(0.5 * np.rad2deg(np.arctan2(sine, cosine)))


def doubts_about_the_waves(
    data: np.ndarray, angles: np.ndarray, result: XMLDFitResult, fit_function: str
) -> dict[str, object]:
    """For the message at the end of a fit and the history: ``shared_wave``
    when all pixels have a wave in common that is not small against that of
    the median pixel, and ``mostly_noise`` when half of the pixels have none
    larger than noise makes. {} for a function that is no wave."""
    form = _two_fold_model_form(*compile_fit_function(fit_function))
    fitted = np.isfinite(result.coefficients).all(axis=0)
    if form is None or not fitted.any():
        return {}
    median = float(np.median(np.abs(form.beta * result.coefficients[1][fitted])))
    found: dict[str, object] = {}
    amplitude, angle = shared_wave(data, angles, fitted)
    if amplitude > 0.3 * median and amplitude > 0.0:
        found["shared_wave"] = {"amplitude": amplitude, "angle_degrees": angle, "median_amplitude": median}
    angles = np.asarray(angles, dtype=np.float64)[layers_with_values(data, fitted)]
    if (spare := angles.size - 3) > 0:
        from scipy.stats import chi2

        # The error of a component of the wave, the mean of the two: noise
        # makes 1.2 times it. Angles over a part of 180° make it larger.
        x = 2.0 * angles
        design = np.column_stack([np.cos(x), np.sin(x)])
        design -= design.mean(axis=0)
        variance = float(np.median(result.chi_square[fitted])) / chi2.median(spare)
        noise = np.sqrt(variance * 0.5 * np.trace(np.linalg.pinv(design.T @ design)))
        found.update({"mostly_noise": True} if median < 2.0 * noise else {})
    return found


def wave_significance(
    data: np.ndarray, angles: np.ndarray, result: XMLDFitResult, fit_function: str
) -> np.ndarray | None:
    """How surely each pixel has a wave, in %: 100 % less the share of pixels
    in which noise alone makes one as strong (the F test of the wave against a
    constant). With n values, chi the sum of squares about the wave and chi0
    that about their mean: 100 (1 - (chi/chi0)^((n - 3)/2)). NaN with three
    values, which a wave always fits, and where nothing was fitted. None: the
    function is no wave, or no pixel has a fourth value."""
    if _two_fold_model_form(*compile_fit_function(fit_function)) is None:
        return None
    angles = np.asarray(angles, dtype=np.float64)
    shape = result.chi_square.shape
    count, mean, about_mean = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for layer, there in zip(data, np.isfinite(angles)):  # Welford: no copy of the stack
        if not there:
            continue
        finite = np.isfinite(layer)
        count += finite
        apart = np.where(finite, layer - mean, 0.0)
        mean += apart / np.maximum(count, 1.0)
        about_mean += apart * np.where(finite, layer - mean, 0.0)
    spare = count - 3.0
    known = (spare > 0) & result.success & np.isfinite(result.chi_square) & (about_mean > 0)
    if not known.any():
        return None
    left = np.clip(result.chi_square[known] / about_mean[known], 0.0, 1.0)
    significance = np.full(shape, np.nan)
    significance[known] = 100.0 * (1.0 - left ** (0.5 * spare[known]))
    return significance


def light_in_region(data: np.ndarray, region) -> np.ndarray:
    """The mean of each layer in ``region`` (x, y, width, height in pixels),
    over the pixels there that have a value in every layer: to divide by, when
    the light changed from image to image. NaN for a layer without a value in
    the whole image. ValueError when that cannot be."""
    rows, columns = data.shape[1:]
    x, y, width, height = (int(value) for value in region)
    if width < 1 or height < 1 or x < 0 or y < 0 or x + width > columns or y + height > rows:
        raise ValueError(
            f"The reference region {x}, {y}, {width}, {height} is not inside the image of {columns} × {rows} pixels."
        )
    part = np.asarray(data[:, y:y + height, x:x + width], dtype=np.float64)
    there = layers_with_values(data)
    whole = np.isfinite(part[there]).all(axis=0)
    if not there.size or np.count_nonzero(whole) < 0.1 * whole.size:
        raise ValueError("The reference region holds almost no pixels with a value in every layer.")
    light = np.full(len(part), np.nan)
    light[there] = part[there][:, whole].mean(axis=1)
    if not (light[there] > 0).all():
        raise ValueError(
            f"Layer {int(np.nanargmin(light))} is zero or negative in the reference region: it cannot be divided by its mean there."
        )
    return light


def divided_by_light(data: np.ndarray, light) -> np.ndarray:
    """``data`` with each layer divided by its ``light`` (light_in_region)."""
    return np.asarray(data, dtype=np.float64) / np.asarray(light, dtype=np.float64)[:, None, None]


def fixes_a_wave(angles: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Whether samples at ``angles`` (radians) fix a wave in 2x, its height
    and its phase: it takes three different angles within 180° (0° and 180°
    are the same polarization). ``weights`` (angles, pixels): the samples
    each pixel has; without, one answer for all the angles."""
    angles = np.asarray(angles, dtype=np.float64)
    if weights is None:
        weights = np.ones((angles.size, 1))
    weights = np.asarray(weights, dtype=np.float64) * np.isfinite(angles)[:, None]
    doubled = 2.0 * np.where(np.isfinite(angles), angles, 0.0)
    cosine, sine = np.cos(doubled), np.sin(doubled)
    count = np.maximum(weights.sum(axis=0), 1.0)
    mean_c, mean_s = (cosine @ weights) / count, (sine @ weights) / count
    m_cc = (cosine**2) @ weights - count * mean_c**2
    m_ss = (sine**2) @ weights - count * mean_s**2
    m_cs = (cosine * sine) @ weights - count * mean_c * mean_s
    # As the exact solver decides (see _closed_form_xmld_fit).
    return (count >= 3) & (m_cc * m_ss - m_cs**2 > 1e-10 * (m_cc + m_ss) ** 2)


def _without_a_direction(values: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """A mask of the pixels whose finite layers do not fix a wave in 2x."""
    shape = values.shape[1:]
    finite = np.isfinite(values)
    if not bool(fixes_a_wave(angles)[0]):
        return np.ones(shape, dtype=bool)
    mask = np.zeros(shape, dtype=bool)
    gaps = ~finite.all(axis=0)
    if gaps.any():
        mask[gaps] = ~fixes_a_wave(angles, finite[:, gaps])
    return mask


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

    For ``K0 + K1*cos(2*(x - K2))`` (the default: K2 is the angle of the
    largest signal), ``K0 - K1*cos(2*(x - K2))`` (the smallest) and every
    other model of the form ``K0 + K1*(alpha + beta*cos(2*x + scale*K2 + phi))``
    (see :func:`_two_fold_model_form`: ``sin(2*(x + K2))``, ``sin(2*x + K2)``,
    ``sin(x + K2)^2``, ``cos(x - K2)^2`` and the like), every pixel with at
    least three usable samples is solved exactly (including the ``K1`` bounds),
    which is orders of magnitude faster than per-pixel iterative fitting and
    returns the global minimum when the linear solution or amplitude-bound
    solution satisfies the remaining parameter bounds. Remaining pixels, and
    every pixel of other models, use bounded ``scipy.optimize.least_squares``. Set
    ``closed_form=False`` to force the iterative fitter everywhere.

    Pixels with nothing to fit (:func:`nothing_to_fit`) are left out: their
    coefficients and chi-square are NaN, and they count as no errors. So are,
    for these waves, the pixels whose layers do not fix one
    (:func:`fixes_a_wave`).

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
    of_signal = np.zeros(0, dtype=bool)  # found below, when a pixel needs the iterative fitter

    def fit_pixel(row: int, column: int):
        from scipy.optimize import least_squares
        signal = values[:, row, column]
        finite = np.isfinite(signal) & np.isfinite(angles)
        if np.count_nonzero(finite) < max(3, len(parameter_names)):
            return row, column, None, np.nan, False
        x = angles[finite]
        y = signal[finite]
        # Fitted in the signal's own size (a power of 2: exact). The solver
        # steps by 1.5e-8 at least: K3, at 0 to start with, never moved in a
        # signal of 1e9; and a K1 that is a share of K0 started at 1e7.
        size = _size_of(y) if of_signal.any() and np.any(y) else 1.0
        whole = np.where(of_signal, size, 1.0)
        y, low, high = y / size, lower / whole, upper / whole
        initial = np.zeros(len(parameter_names), dtype=np.float64)
        initial[0] = float(np.mean(y))
        if len(initial) > 1:
            initial[1] = max(0.5 * float(np.max(y) - np.min(y)), 1e-3)
        guesses, phases = [initial], []
        if len(initial) > 2:
            # Also from the exact fit of a two-fold wave: one start can end
            # in a local minimum (one pixel in ten of a model with a second
            # harmonic in a test).
            seeds = _phase_starts(model, x, y, initial, low, high)
            guesses.extend(seeds[:1])
            phases = seeds[1:]
            if model_form is not None:
                # And from the same fit in a two-fold model's own terms,
                # inside the bounds (a K2 outside a K2 window is clipped to
                # its edge above). More starts: never a worse best fit.
                own = _form_start(x, y, initial, model_form, low, high)
                if own is not None and not any(
                    np.allclose(own, seed, rtol=1e-12, atol=1e-12) for seed in seeds
                ):
                    guesses.append(own)
                guesses.extend(_bounded_starts(x, y, initial, model_form, low, high))
        if multiple_initial_values and len(initial) > 2:
            for phase in initial_guesses:
                candidate = initial.copy()
                candidate[2] = float(phase)
                guesses.append(candidate)

        negligible = 1e-7 * float(np.sum(np.square(y - np.mean(y))))
        # The solver stops at absolute numbers of about 1e-8: a dependence of
        # 1e-9 (currents in A) stopped at once, with K2 up to 11° off.
        unit = float(np.max(y) - np.min(y))
        unit = unit if np.isfinite(unit) and unit > 0.0 else 1.0

        def better(guess, best):
            """The best fit so far, or the one from ``guess``: not when it is
            better by rounding only (another K2 for the same curve)."""
            guess = np.maximum(np.minimum(guess, high), low)
            try:
                fitted = least_squares(
                    lambda coefficients: (model(x, coefficients) - y) / unit,
                    guess,
                    bounds=(low, high),
                    method="trf",
                    # Coefficients of very different sizes (an offset of 1e10
                    # beside an angle): each in its own scale.
                    x_scale="jac",
                    # Of the scaled residuals the gradient is 1/unit small:
                    # it must not end the fit at its start.
                    gtol=None,
                )
            except (FloatingPointError, ValueError, ComplexWarning):
                return best
            chisq = float(np.sum(np.square(model(x, fitted.x) - y)))
            if np.isfinite(chisq) and (best is None or chisq < best[1] - negligible):
                return np.asarray(fitted.x), chisq, bool(fitted.success)
            return best

        best = None
        for guess in guesses:
            best = better(guess, best)
        for guess in phases:
            if best is None or abs(guess[2] - best[0][2]) >= _SAME_PHASE or guess[1] * best[0][1] < 0.0:
                best = better(guess, best)
        if best is not None and len(initial) > 2 and np.isfinite(high[2] - low[2]):
            # A phase that ran into one end of its range may go on from the
            # other, as −90° and 90° are one polarization.
            reach = 0.01 * (high[2] - low[2])
            for here, there in ((low[2], high[2]), (high[2], low[2])):
                if abs(best[0][2] - here) < reach:
                    other = best[0].copy()
                    other[2] = there
                    best = better(other, best)
                    break
        if best is None:
            # No start gave numbers: a formula that divides by K3, or takes
            # its logarithm, has none where that starts at 0.
            for guess in guesses:
                for start in _INSTEAD_OF_ZERO:
                    best = better(np.where(guess == 0.0, start, guess), best)
        if best is None:
            return row, column, None, np.nan, False
        coefficients, chisq, fitted = best
        return row, column, coefficients * whole, chisq * size**2, fitted

    done = 0

    def report(count: int) -> None:
        nonlocal done
        done += count
        if progress_callback is not None and count:
            progress_callback(done, total)

    solved = np.zeros((rows, columns), dtype=bool)
    _raise_if_cancelled(cancelled)
    left_out = nothing_to_fit(values, angles, max(3, len(parameter_names)))
    if model_form is not None:
        left_out |= _without_a_direction(values, angles)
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
    report(int(np.count_nonzero(left_out & ~solved)))
    coefficient_maps[:, left_out] = np.nan  # the exact solver fits a constant
    chi_square[left_out] = np.nan
    success[left_out] = False
    closed_form_pixels = int(np.count_nonzero(solved & ~left_out))
    solved |= left_out
    closed_form_seconds = time.perf_counter() - started

    def fit_row(row: int):
        results = []
        for column in np.flatnonzero(~solved[row]):
            if cancelled is not None and cancelled():
                break
            results.append(fit_pixel(row, column))
        return results

    remaining_rows = [row for row in range(rows) if not solved[row].all()]
    if remaining_rows:
        # The smallest and the largest signal that is fitted so: a number of
        # the formula's own may count beside the one and not beside the other.
        peaks = np.concatenate([
            np.max(np.abs(np.where(np.isfinite(values[:, row]), values[:, row], 0.0)), axis=0)[~solved[row]]
            for row in remaining_rows
        ])
        peaks = peaks[peaks > 0.0]
        sizes = (_size_of(peaks.min()), _size_of(peaks.max())) if peaks.size else ()
        of_signal = _in_unit_of_signal(model, len(parameter_names), sizes)
    workers = max(1, min(int(num_workers), max(1, len(remaining_rows))))
    with one_matrix_thread(), ThreadPoolExecutor(max_workers=workers) as executor:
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
    empty = int(np.count_nonzero(left_out))
    errors = int(total - empty - np.count_nonzero(success))
    LOGGER.info(
        "XMLD fit %dx%d, %d angles: %d pixels exact (%.2fs), %d iterative, "
        "%d failed, %d with nothing to fit; %.2fs total",
        rows,
        columns,
        angles.size,
        closed_form_pixels,
        closed_form_seconds,
        total - empty - closed_form_pixels,
        errors,
        empty,
        time.perf_counter() - started,
    )
    return XMLDFitResult(
        coefficients=coefficient_maps,
        chi_square=chi_square,
        success=success,
        parameter_names=parameter_names,
        error_count=errors,
        closed_form_pixels=closed_form_pixels,
        left_out=left_out,
    )
