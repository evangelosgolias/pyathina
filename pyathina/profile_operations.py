from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Callable
from functools import reduce

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QFontMetricsF
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pyathina.energy_calibration import energy_axis_kind, unlike_energies, without_accents
from pyathina.formatting import axis_unit, in_units, number_texts, one_unit_missing, same_unit, typed_list, unlike_units_text
from pyathina.formulas import refuse_power_chains, refuse_wrong_arguments
from pyathina.graph_axis import LookAxis
from pyathina.info_cursor import from_view, log_axes, to_view
from pyathina.plot_options import NOT_OWN_X, shows_own_x
from pyathina.models import ev_in
from pyathina.plain_text import html_text
from pyathina.plot_marquee import install_marquee
from pyathina.profile_style import AS_IT_IS, CurvePlace
from pyathina.theme import button_style, set_button_role, set_label_role, style_menu_button
from pyathina.ui_features import run_dialog


_FUNCTIONS = {
    "abs": np.abs,
    "cos": np.cos,
    "exp": np.exp,
    # As in Igor. (Python's log is the natural one.)
    "ln": np.log,
    "log": np.log10,
    "maximum": lambda *curves: reduce(np.maximum, curves),
    "minimum": lambda *curves: reduce(np.minimum, curves),
    "sin": np.sin,
    "sqrt": np.sqrt,
    "tan": np.tan,
}
_CONSTANTS = {"e": np.e, "pi": np.pi}
_BINARY_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
)
_UNARY_OPERATORS = (ast.UAdd, ast.USub)
# The smoothing algorithms that take means; the others give one of the values.
_AVERAGING_ALGORITHMS = frozenset({"binomial", "box", "gaussian", "savitzky_golay", "loess", "custom"})
PROFILE_MIME_TYPE = "application/x-pyathina-dataset-id"
PROFILE_CURVE_COLORS = (
    "#1976d2",
    "#43a047",
    "#8e24aa",
    "#fb8c00",
    "#00acc1",
    "#d81b60",
    "#6d4c41",
    "#7cb342",
    "#3949ab",
    "#00897b",
)
PROFILE_CURVE_COLOR_NAMES = {
    "#1976d2": "Blue",
    "#43a047": "Green",
    "#8e24aa": "Purple",
    "#fb8c00": "Orange",
    "#00acc1": "Cyan",
    "#d81b60": "Magenta",
    "#6d4c41": "Brown",
    "#7cb342": "Olive",
    "#3949ab": "Indigo",
    "#00897b": "Teal",
}
PROFILE_LEGEND_TOGGLE_STYLE = button_style("toggle", radius=4, padding="3px 8px")


def profile_curve_color_name(color: str) -> str:
    return PROFILE_CURVE_COLOR_NAMES.get(str(color).lower(), str(color))


class _ProfileAxisItem(LookAxis):
    def getSIPrefixEnableRanges(self):
        # setLabel() resets these ranges in recent pyqtgraph releases.
        # Profile axes should always retain the dataset's displayed units.
        return ()

    # What the values of the data themselves are multiplied by; ``scale`` is
    # for what is drawn, which may be their Fourier transform or derivative.
    data_scale = 1.0
    _log_step = 0.0  # between the numbers of a log axis over little; 0: pyqtgraph's own

    def tickValues(self, minVal, maxVal, size):
        levels = self._usual_ticks(minVal, maxVal, size)
        self._log_step = 0.0
        if self.logMode and len({round(value, 9) for _spacing, values in levels for value in values}) < 2:
            return self._ticks_between_decades(minVal, maxVal, size) or levels
        return levels

    def _ticks_between_decades(self, first: float, last: float, size: float) -> list:
        """Numbers in equal steps (1.2, 1.4 …) on a log axis that shows less
        than two of 1, 2, 3 … 10, 20, as a figure page has them: pyqtgraph
        wrote none, or a single one."""
        scale, best = float(self.scale), []
        first, last = sorted((first, last))  # (an axis from high to low)
        if last - first > 2.0 or max(abs(first), abs(last)) > 290.0 or not scale > 0.0:
            return []
        low, high = 10.0**first * scale, 10.0**last * scale
        if not high > low:
            return []
        metrics = QFontMetricsF(self.style["tickFont"] or QApplication.font())
        largest = math.floor(math.log10(high - low))
        for step in (digit * 10.0**power for power in range(largest, largest - 3, -1) for digit in (5, 2, 1)):
            values = [n * step for n in range(max(1, math.ceil(low / step)), math.floor(high / step) + 1)]
            places = [math.log10(value / scale) for value in values]
            texts = number_texts(values, step)
            room = max((metrics.horizontalAdvance(text) if self.level else metrics.height() for text in texts), default=0.0)
            apart = min((after - before for before, after in zip(places, places[1:])), default=math.inf)
            if len(values) > 7 or apart / (last - first) * size < 1.2 * room:
                break
            if len(values) > 1:
                best, self._log_step = [(step, places)], step
        return best

    def tickStrings(self, values, scale, spacing):
        if self.logMode and self._log_step:
            return number_texts([10.0**value * scale for value in values], self._log_step)
        return super().tickStrings(values, scale, spacing)

    def _usual_ticks(self, minVal, maxVal, size):
        """On a log axis a scale moves the ticks; pyqtgraph multiplies the
        log10 by it, so nearly all of them were gone."""
        scale = float(self.scale)
        if not self.logMode or scale == 1.0 or not scale > 0.0:
            return super().tickValues(minVal, maxVal, size)
        shift = math.log10(scale)
        self.scale = 1.0
        try:
            levels = super().tickValues(minVal + shift, maxVal + shift, size)
        finally:
            self.scale = scale
        return [(spacing, [value - shift for value in values]) for spacing, values in levels]


class ProfileDropPlotWidget(pg.PlotWidget):
    profile_ids_dropped = pyqtSignal(object)

    def __init__(self, *args, **kwargs) -> None:
        axes = dict(kwargs.pop("axisItems", {}) or {})
        explicit_axes = set(axes)
        for name in ("bottom", "left", "top", "right"):
            axes.setdefault(name, _ProfileAxisItem(orientation=name))
        kwargs["axisItems"] = axes
        super().__init__(*args, **kwargs)
        for name in ("top", "right"):
            if name not in explicit_axes:
                self.hideAxis(name)
        # Keep calibrated values readable as decimals. Automatic SI scaling
        # otherwise turns 0.5 into 500 with a separate "x0.001" label.
        for name in ("bottom", "left", "top", "right"):
            axis = self.getAxis(name)
            axis.enableAutoSIPrefix(False)
        self._profile_drag_active = False
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        # Igor-style marquee and menu; ⌘A autoscales, ⌘Z goes back,
        # Option-drag pans.
        self.marquee = install_marquee(self)

    @staticmethod
    def _profile_ids(mime_data) -> list[str]:
        if not mime_data.hasFormat(PROFILE_MIME_TYPE):
            return []
        try:
            payload = bytes(mime_data.data(PROFILE_MIME_TYPE)).decode("utf-8")
            decoded = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return []
        values = decoded if isinstance(decoded, list) else [decoded]
        return [str(value) for value in values if str(value)]

    def dragEnterEvent(self, event) -> None:
        if self._profile_ids(event.mimeData()):
            self._profile_drag_active = True
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        self._profile_drag_active = False
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._profile_ids(event.mimeData()):
            self._profile_drag_active = True
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event) -> None:
        if self._profile_drag_active:
            self._profile_drag_active = False
            event.accept()
            return
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        profile_ids = self._profile_ids(event.mimeData())
        if profile_ids:
            self._profile_drag_active = False
            self.profile_ids_dropped.emit(profile_ids)
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        self._profile_drag_active = False
        super().dropEvent(event)


def evaluate_profile_expression(
    expression: str,
    w1,
    w2=None,
    **additional_profiles,
) -> np.ndarray:
    """Evaluate a restricted numeric expression over loaded profiles.
    A power is written ``**`` or, as in Igor and in the image formulas,
    ``^``."""
    text = str(expression).strip().replace("^", "**")
    if not text:
        raise ValueError("Enter an expression.")
    tree = ast.parse(text, mode="eval")
    # a^b^c: Igor reads (a^b)^c, Python a^(b^c). Neither without brackets.
    refuse_power_chains(tree, text)
    profile_values = {"w1": np.asarray(w1, dtype=float)}
    if w2 is not None:
        profile_values["w2"] = np.asarray(w2, dtype=float)
    for name, values in additional_profiles.items():
        if not re.fullmatch(r"w([2-9]|[1-9][0-9]+)", str(name)):  # w2, w10 …
            raise ValueError(f"Invalid profile variable: {name}")
        profile_values[str(name)] = np.asarray(values, dtype=float)
    allowed_names = {*profile_values, *_FUNCTIONS, *_CONSTANTS}
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression | ast.Load | ast.Constant):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _BINARY_OPERATORS):
                raise ValueError("That operator is not supported.")
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _UNARY_OPERATORS):
                raise ValueError("That unary operator is not supported.")
            continue
        if isinstance(node, _BINARY_OPERATORS + _UNARY_OPERATORS):
            continue
        if isinstance(node, ast.Name):
            if (
                node.id not in allowed_names
                and not re.fullmatch(r"w[1-9][0-9]*", node.id)
            ):
                raise ValueError(f"Unknown name: {node.id}")
            continue
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _FUNCTIONS
                or node.keywords
            ):
                raise ValueError("Only the listed functions are supported.")
            continue
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")
    refuse_wrong_arguments(tree)
    referenced_profiles = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and re.fullmatch(r"w[1-9][0-9]*", node.id)
    }
    missing = sorted(referenced_profiles - set(profile_values))
    if missing:
        raise ValueError(
            "These profile variables are not loaded: " + ", ".join(missing)
        )
    namespace = {**_FUNCTIONS, **_CONSTANTS, **profile_values}
    try:
        with np.errstate(all="ignore"):
            result = eval(
                compile(tree, "<profile-expression>", "eval"),
                {"__builtins__": {}},
                namespace,
            )
    except ArithmeticError as exc:
        # 1/0 or 10**400 between plain numbers: Python's own error, which
        # the dialogs do not expect (arrays give inf and go on).
        raise ValueError(f"The expression cannot be worked out: {exc}.") from exc
    if np.iscomplexobj(result):
        # (-8)**(1/3) is 1 + 1.73j in Python: its imaginary part was
        # dropped and w1 came back unchanged.
        raise ValueError(
            "The expression gives complex numbers (a root of a negative number?): write it with real values."
        )
    values = np.asarray(result, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(np.asarray(w1).shape, float(values), dtype=np.float64)
    if values.shape != np.asarray(w1).shape:
        raise ValueError("The expression result must have the same length as w1.")
    return values


SMOOTHING_ALGORITHMS: tuple[tuple[str, str], ...] = (
    ("binomial", "Binomial"),
    ("box", "Box"),
    ("gaussian", "Gaussian"),
    ("median", "Median"),
    ("savitzky_golay", "Savitzky-Golay"),
    ("loess", "Loess"),
    ("percentile", "Percentile"),
    ("minimum", "Min"),
    ("maximum", "Max"),
    ("hampel", "Hampel outlier filter"),
    ("custom", "Custom coefficients"),
)


def _algorithm_label(algorithm: str) -> str:
    labels = dict(SMOOTHING_ALGORITHMS)
    return labels.get(str(algorithm), str(algorithm))


def _odd_window(value: int, *, minimum: int = 3, max_length: int | None = None) -> int:
    window = max(int(round(value)), int(minimum))
    if window % 2 == 0:
        window += 1
    if max_length is not None:
        max_odd = int(max_length)
        if max_odd % 2 == 0:
            max_odd -= 1
        if max_odd < minimum:
            raise ValueError("The profile is too short for this smoothing window.")
        window = min(window, max_odd)
    return window


def _cancel(weights: np.ndarray, kernel: np.ndarray) -> bool:
    """Whether these weights of a kernel sum to zero, beside the size of the
    whole kernel: a mean is the same with all of it a billion times smaller,
    but its far tails alone make none (they filled a wide gap)."""
    return abs(float(np.sum(weights))) <= 1e-8 * float(np.sum(np.abs(kernel)))


def _centered_kernel_filter(values, kernel) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    kernel_values = np.asarray(kernel, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Smoothing expects a one-dimensional profile.")
    if kernel_values.ndim != 1 or kernel_values.size == 0:
        raise ValueError("The smoothing kernel must contain at least one value.")
    if not np.all(np.isfinite(kernel_values)):
        raise ValueError("The smoothing kernel contains non-finite values.")
    if kernel_values.size % 2 == 0:
        raise ValueError("The smoothing kernel must have an odd number of values.")
    if _cancel(kernel_values, kernel_values):
        raise ValueError("The smoothing kernel sum must not be zero.")
    if y.size == 0:
        return y.copy()
    radius = kernel_values.size // 2
    result = np.full(y.shape, np.nan, dtype=np.float64)
    for index in range(y.size):
        low = max(0, index - radius)
        high = min(y.size, index + radius + 1)
        kernel_start = radius - (index - low)
        weights = kernel_values[kernel_start:kernel_start + (high - low)]
        samples = y[low:high]
        finite = np.isfinite(samples)
        if not np.any(finite):
            continue
        if _cancel(weights[finite], kernel_values):
            continue
        result[index] = float(np.sum(samples[finite] * weights[finite]) / np.sum(weights[finite]))
    return result


def _centered_window_statistic(
    values,
    window: int,
    statistic: str,
    *,
    percentile: float = 50.0,
) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Smoothing expects a one-dimensional profile.")
    if y.size == 0:
        return y.copy()
    effective_window = _odd_window(window)
    radius = effective_window // 2
    result = np.full(y.shape, np.nan, dtype=np.float64)
    for index in range(y.size):
        low = max(0, index - radius)
        high = min(y.size, index + radius + 1)
        samples = y[low:high]
        finite = samples[np.isfinite(samples)]
        if finite.size == 0:
            continue
        if statistic == "median":
            result[index] = float(np.median(finite))
        elif statistic == "minimum":
            result[index] = float(np.min(finite))
        elif statistic == "maximum":
            result[index] = float(np.max(finite))
        elif statistic == "percentile":
            result[index] = float(np.percentile(finite, percentile))
        else:
            raise ValueError(f"Unsupported window statistic: {statistic}")
    return result


def _fill_missing_by_interpolation(values) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(y)
    if np.count_nonzero(finite) == 0:
        raise ValueError("The profile contains no finite values.")
    if np.count_nonzero(finite) == 1:
        return np.full(y.shape, float(y[finite][0]), dtype=np.float64)
    positions = np.arange(y.size, dtype=np.float64)
    filled = y.copy()
    filled[~finite] = np.interp(positions[~finite], positions[finite], y[finite])
    return filled


def _gaussian_kernel(sigma: float) -> np.ndarray:
    sigma = float(sigma)
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError("Gaussian sigma must be positive.")
    radius = max(1, int(np.ceil(4.0 * sigma)))
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (positions / sigma) ** 2)
    return kernel / np.sum(kernel)


def _binomial_kernel(passes: int) -> np.ndarray:
    effective_passes = max(1, int(passes))
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    result = np.array([1.0], dtype=np.float64)
    for _ in range(effective_passes):
        result = np.convolve(result, kernel)
    return result / np.sum(result)


def _parse_coefficients(text: str) -> np.ndarray:
    values = np.asarray([float(value) for value in typed_list(text)], dtype=np.float64)
    if values.size == 0:
        raise ValueError("Enter at least one coefficient.")
    if values.size % 2 == 0:
        raise ValueError("Custom coefficients must have an odd count.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Custom coefficients contain non-finite values.")
    if _cancel(values, values):
        raise ValueError("Custom coefficients must not sum to zero.")
    return values


def _runs(values: np.ndarray) -> list[tuple[int, int]]:
    """The first and the last point of each run of an axis one way, until it
    turned by a tenth of its range or more."""
    turned = 0.1 * float(np.ptp(values))
    runs = []
    start, end, direction = 0, 0, 0.0
    for index, value in enumerate(values):
        if direction == 0.0:
            if abs(value - values[0]) > turned:
                direction, end = np.sign(value - values[0]), index
        elif (value - values[end]) * direction > 0.0:
            end = index
        elif (values[end] - value) * direction > turned:
            runs.append((start, end))
            start, end, direction = end, index, -direction
    return [*runs, (start, end)]


def there_and_back(x) -> bool:
    """Whether an axis goes over its range more than once, as a field run up
    and down again (a hysteresis loop) does: neighbours in ``x`` are of
    different branches then. Not regions of a scan that overlap, nor sweeps
    made again from the start (one jump back), nor energies in no order, nor
    values read back with some noise."""
    values = np.asarray(x, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return False
    runs = _runs(values)
    if not 1 <= len(runs) - 1 <= values.size / 4:
        return False
    # A run that is a jump, most of it in one step, was not measured along.
    lengths = np.array([
        values[end] - values[start] for start, end in runs
        if np.abs(np.diff(values[start:end + 1])).max(initial=0.0) < 0.75 * abs(values[end] - values[start])
    ])
    return bool(
        np.any(lengths > 0.0) and np.any(lengths < 0.0) and np.abs(lengths).sum() >= 1.5 * np.ptp(values)
    )


def over_energies(label: str) -> bool:
    """Whether an axis called ``label`` has energies, by their unit or their
    name (a start voltage is in V): scanned up and down they have no branches."""
    return (
        ev_in(axis_unit(label)) is not None or energy_axis_kind(label) is not None
        or re.search("energ|ενεργ", without_accents(label)) is not None  # imported without its unit
    )


def branch_of(x, index: int) -> np.ndarray | None:
    """The points of a loop (:func:`there_and_back`) on the branch of the point
    ``index``: where it turns back, the branch that begins there. None when
    ``x`` is no loop."""
    values = np.asarray(x, dtype=np.float64)
    points = np.flatnonzero(np.isfinite(values))
    if not there_and_back(values):
        return None
    for start, end in reversed(_runs(values[points])):
        if points[start] <= index <= points[end]:
            return points[start:end + 1]
    return None


def x_as_shown(plot_widget, x) -> np.ndarray:
    """x values of a graph's own curve as its axis counts them: a line profile
    scaled by hand draws the distances of its image on an axis scaled to
    others (LineProfileWindow._update_axis_scales)."""
    scale = 1.0
    if plot_widget is not None:
        scale = float(getattr(plot_widget.getPlotItem().getAxis("bottom"), "data_scale", 1.0))
    return np.asarray(x, dtype=np.float64) * scale


def _period_of(values: np.ndarray, period: float | None) -> float | None:
    """``period``, where the values still are within one (a line of the
    console may have made them other values than angles)."""
    known = values[np.isfinite(values)]
    if period is None or known.size == 0 or np.ptp(known) > period * (1.0 + 1e-6):
        return None
    return float(period)


def aligned_profile_values(
    x, profile_x, profile_y, *, energies: bool = False, period: float | None = None
) -> np.ndarray:
    """A second profile's values at the energies ``x`` (w2 of Normalise to
    profile and Formula). The same energies: point by point (a repeated
    energy, as a region scan's boundary, took the second value for both).
    Otherwise interpolated, a repeated energy counting as the mean of its
    values, and NaN outside w2's energies.

    A loop (:func:`there_and_back`) has two values at a field: point by point
    with one run over the same fields, up to half a step (read back, they are
    never the same); a ValueError with anything else. (Interpolated between
    neighbours in field, its two branches were mixed.) ``energies``: a
    spectrum scanned up and down has none. ``period``: that of angles, taken
    the short way between two points (halfway from 89° to -89°, of a period of
    180°, was 0°), and their mean a circular one."""
    x = np.asarray(x, dtype=np.float64)
    profile_x = np.asarray(profile_x, dtype=np.float64)
    profile_y = np.asarray(profile_y, dtype=np.float64)
    # (The last point of w2, 1e-16 short of w1's, left that without a value.)
    x = on_same_points(x, profile_x)
    if profile_x.shape == x.shape and np.array_equal(profile_x, x, equal_nan=True):
        return profile_y.copy()
    if not energies and there_and_back(profile_x):
        half_step = 0.5 * np.nanmean(np.abs(np.diff(profile_x)))
        if profile_x.shape == x.shape and np.nanmax(np.abs(profile_x - x)) <= half_step:
            # (Without its field, a value is of no known point.)
            return np.where(np.isfinite(profile_x), profile_y, np.nan)
        raise ValueError(
            "Its x values go up and down again (a field loop), and are not those of the "
            "main line: which of its branches belongs to a point cannot be told."
        )
    # Every point with an energy, also those without a value: a NaN of w2
    # stays NaN (it was interpolated across, and w1 / w2 made up a value
    # where w2 has none).
    placed = np.isfinite(profile_x)
    source_x, inverse, counts = np.unique(profile_x[placed], return_inverse=True, return_counts=True)
    source_y = np.bincount(inverse, weights=profile_y[placed], minlength=source_x.size) / counts
    values = np.interp(x, source_x, source_y, left=np.nan, right=np.nan)
    period = _period_of(profile_y, period)
    if period is None:
        return values
    from pyathina.image_operations import mean_direction

    positive = not np.any(profile_y < 0.0)
    if source_x.size < inverse.size:
        turn = 2.0 * np.pi / period
        c, s = (
            np.bincount(inverse, weights=part(turn * profile_y[placed]), minlength=source_x.size) / counts
            for part in (np.cos, np.sin)
        )
        source_y = np.where(counts > 1, mean_direction(c, s, period, positive=positive), source_y)
        values = np.interp(x, source_x, source_y, left=np.nan, right=np.nan)
    if source_x.size < 2:
        return values
    # Only between two neighbours on both sides of the fold: at a point of w2
    # its value stays (-180° came out as 180°, and w1 - w2 as 360°).
    after = np.clip(np.searchsorted(source_x, x), 1, source_x.size - 1)
    low, high = source_y[after - 1], source_y[after]
    share = (x - source_x[after - 1]) / (source_x[after] - source_x[after - 1])
    over = np.isfinite(values) & (np.abs(high - low) > 0.5 * period) & (share > 0.0) & (share < 1.0)
    turned = low + share * (high - low - np.sign(high - low) * period)
    if positive:
        turned = np.mod(turned, period)
    else:
        turned = np.where(turned > 0.5 * period, turned - period, turned)
        turned = np.where(turned <= -0.5 * period, turned + period, turned)
    return np.where(over, turned, values)


def mean_of_curves(values: np.ndarray, period: float | None = None) -> np.ndarray:
    """The mean of curves at the same x, NaN where one of them is. ``period``:
    that of angles, whose mean is a circular one."""
    if len(values) < 2 or any(_period_of(curve, period) is None for curve in values):
        return np.mean(values, axis=0)
    from pyathina.image_operations import mean_direction

    turn = 2.0 * np.pi / period
    return mean_direction(
        np.mean(np.cos(turn * values), axis=0), np.mean(np.sin(turn * values), axis=0),
        period, positive=not np.any(values < 0.0),
    )


def _range_on_curve(ends, x, log_x: bool, place: CurvePlace = AS_IT_IS) -> tuple[float, float]:
    """The x values between which a range drawn on the graph lies. An end on
    a point, up to rounding, is that point: a region from 0.3 to 0.7 left out
    the peak at 0.7000000000000001. Found where the graph has them, on a log
    axis at their log10. ``place``: where the curve is drawn; a region over its
    peak is one of the peak's own x values."""
    if place != AS_IT_IS:
        ends, log_x = place.data_x([from_view(end, log_x) for end in ends]), False
    x = np.unique(x[np.isfinite(x) & ((x > 0.0) | (not log_x))])
    places = np.array([to_view(value, log_x) for value in x])
    low, high = (
        float(x[np.searchsorted(places, end)]) if end in places else from_view(end, log_x)
        for end in on_same_points(np.sort(np.asarray(ends, dtype=np.float64)), places)
    )
    return low, high


def _place_of(data_provider) -> CurvePlace:
    """Where the graph that gives the curves draws the first of them."""
    curve = getattr(getattr(data_provider, "__self__", None), "curve", None)
    return getattr(curve, "place", AS_IT_IS)


def on_same_points(x, own_x) -> np.ndarray:
    """``x`` exactly at the values of ``own_x`` it equals up to rounding, as
    after a change of unit, or 0.7 beside 7 * 0.1."""
    points = np.unique(own_x[np.isfinite(own_x)])
    if points.size == 0:
        return x
    after = np.clip(np.searchsorted(points, x), min(1, points.size - 1), points.size - 1)
    low, high = points[np.maximum(after - 1, 0)], points[after]
    nearest = np.where(np.abs(x - low) < np.abs(high - x), low, high)
    # No real step of either curve is that small: 1e-9 of a time counted from
    # 1970 is a second and more, and its points went onto others. (x − 700 has
    # the rounding of 700: more than its own last digits.)
    largest = np.abs(points).max()
    last_digits = 4.0 * np.finfo(np.float64).eps * largest
    steps = np.concatenate((np.diff(points), np.diff(np.unique(x[np.isfinite(x)]))))
    steps = steps[steps > 4.0 * last_digits]
    rounding = np.clip(1e-3 * steps.min(), last_digits, 1e-9 * largest) if steps.size else last_digits
    # Over 15 decades these are more than the steps at the small end.
    rounding = np.where(high > low, np.minimum(rounding, 0.01 * (high - low)), rounding)
    return np.where(np.abs(nearest - x) <= rounding, nearest, x)


def _middle(values: np.ndarray):
    """The median; of points in a plane, one in each row, the one from which
    the others are the least far (the mean of several such), which turns with
    them as the medians of x and y do not."""
    if values.ndim == 1:
        return np.median(values)
    far = np.array([np.hypot(*(values - one).T).sum() for one in values])
    return values[far <= far.min() + 1e-9 * len(values)].mean(axis=0)


def _along_path(x: np.ndarray) -> np.ndarray:
    """How far a field loop has gone at each of its points, also at those
    whose signal is missing: without that at the turn, its two sides were at
    one place. Where the fields of the turn itself are missing, it went on by
    the steps beside them."""
    known = np.flatnonzero(np.isfinite(x))
    steps, readings = np.diff(x[known]), np.diff(known)
    lengths = np.abs(steps)
    moved = np.flatnonzero(steps)
    turns = [end for _start, end in _runs(x[known])[:-1]]
    for gap in np.flatnonzero(readings > 1):
        beside = np.r_[moved[moved < gap][-1:], moved[moved > gap][:1]]
        # (At the turn: beside its first point, or with only that field between.)
        if beside.size and any(gap >= turn - 1 and not np.any(steps[turn:gap]) for turn in turns):
            usual = np.mean(lengths[beside] / readings[beside])
            lengths[gap] = max(lengths[gap], readings[gap] * usual)
    path = np.full(x.shape, np.nan)
    path[known] = np.r_[0.0, np.cumsum(lengths)]
    return path


def _loess_smooth(
    x_values,
    y_values,
    *,
    span_percent: float,
    robust_iterations: int,
    energies: bool = False,
) -> np.ndarray:
    """``y_values``: numbers, or unit vectors of angles, one in each row. A
    vector has one weight in the robust passes, by its distance from the
    curve: with one for its cosine and one for its sine, the result depended
    on where 0° is."""
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    if x.shape != y.shape[:1]:
        raise ValueError("x and y must have the same length.")
    vectors = y.ndim == 2
    finite = np.isfinite(x) & (np.isfinite(y).all(axis=1) if vectors else np.isfinite(y))
    finite_count = int(np.count_nonzero(finite))
    if finite_count < 2:
        raise ValueError("Loess smoothing needs at least two finite points.")
    if not energies and there_and_back(x):
        # The branches of a field loop are no neighbours: along its path.
        # (They were averaged into one line without hysteresis.) A spectrum
        # scanned up and down has none.
        x = _along_path(x)
    order = np.argsort(x[finite])
    finite_indices = np.flatnonzero(finite)[order]
    xs = x[finite_indices]
    ys = y[finite_indices]
    span_fraction = np.clip(float(span_percent) / 100.0, 0.01, 1.0)
    neighbour_count = max(2, int(np.ceil(span_fraction * finite_count)))
    robust_count = max(0, int(robust_iterations))
    robust_weights = np.ones(finite_count, dtype=np.float64)
    fitted = ys.copy()
    # What rounding leaves of a line through a point, in any unit of the
    # values. (Under a fixed 2e-16 a flat stretch of 1000 counts set every
    # point of a step or a peak beside it aside, one of 0.001 none.)
    rounding = 1e-12 * float(np.max(np.abs(ys)))
    for iteration in range(robust_count + 1):
        for index in range(finite_count):
            # The nearest of the sorted points, and so all that have a weight,
            # are among as many before and after it. (All points were gone
            # through for each: half a minute for 10 000.)
            near = slice(max(0, index - neighbour_count + 1), index + neighbour_count)
            distances = np.abs(xs[near] - xs[index])
            bandwidth = float(np.partition(distances, neighbour_count - 1)[neighbour_count - 1])
            if bandwidth <= 0.0 or not np.isfinite(bandwidth):
                # Repeated energies only within reach: the next one out, so
                # they get their mean (the whole range fitted everything).
                near = slice(None)
                distances = np.abs(xs - xs[index])
                positive = distances[distances > 0.0]
                bandwidth = float(np.min(positive)) if positive.size else 1.0
            scaled = distances / bandwidth
            weights = np.where(
                scaled < 1.0,
                (1.0 - scaled ** 3) ** 3,
                0.0,
            )
            base_usable = weights > 0.0
            weights *= robust_weights[near]
            usable = weights > 0.0
            if iteration > 0 and np.any(base_usable):
                weight_sum = float(np.sum(weights))
                center_dominated = (
                    weight_sum > 0.0
                    and float(np.max(weights)) / weight_sum > 0.85
                )
                if np.count_nonzero(usable) < 2 or center_dominated:
                    fitted[index] = _middle(ys[near][base_usable])
                    continue
            if np.count_nonzero(usable) < 2:
                fitted[index] = ys[index]
                continue
            centered_x = xs[near][usable] - xs[index]
            if np.ptp(centered_x) == 0.0:
                # All neighbours with weight at one energy (a repeated one;
                # a robust pass left the point itself out): no line through
                # them, their weighted mean, as lowess does (lstsq's
                # minimum-norm line gave mean / (1 + distance²)).
                fitted[index] = np.average(ys[near][usable], axis=0, weights=weights[usable])
                continue
            # In parts of the reach: in s, delays of fs were too small beside
            # the constant, and a straight line came out flat.
            design = np.column_stack(
                (np.ones(np.count_nonzero(usable)), centered_x / np.max(np.abs(centered_x)))
            )
            sqrt_weights = np.sqrt(weights[usable])
            try:
                coeffs = np.linalg.lstsq(
                    design * sqrt_weights[:, None],
                    (ys[near][usable].T * sqrt_weights).T,
                    rcond=None,
                )[0]
            except np.linalg.LinAlgError:
                fitted[index] = np.average(ys[near][usable], axis=0, weights=weights[usable])
            else:
                fitted[index] = coeffs[0]
        if iteration >= robust_count:
            break
        residuals = ys - fitted
        if vectors:
            residuals = np.hypot(*residuals.T)
        abs_residuals = residuals if vectors else np.abs(residuals - np.median(residuals))
        median_abs = float(np.median(abs_residuals))
        # Lines through every point leave only rounding, which grows with the
        # numbers: 1e-13 of counts of 1000 set good points aside, others in
        # other units.
        if np.max(abs_residuals) <= rounding:
            break
        if np.max(abs_residuals[robust_weights > 0.0], initial=0.0) <= rounding:
            median_abs = rounding  # what was set aside stays so
        elif median_abs <= rounding:  # most points on their lines: by the others
            median_abs = float(np.median(abs_residuals[abs_residuals > rounding]))
        scaled_residuals = residuals / (6.0 * median_abs)
        robust_weights = np.where(
            np.abs(scaled_residuals) < 1.0,
            (1.0 - scaled_residuals ** 2) ** 2,
            0.0,
        )
    result = np.full(y.shape, np.nan, dtype=np.float64)
    result[finite_indices] = fitted
    return result


def _savitzky_golay(y: np.ndarray, window: int, order: int) -> np.ndarray:
    """``y`` with each point on the polynomial fitted to the ``window`` points
    around it; at the ends, on that of the first and the last window. By an
    orthonormal basis of the polynomials: scipy's savgol_filter takes the
    powers of the point numbers, which are lost in rounding for wide windows
    (101 points, order 10: a flat 100 came out as 6e-9)."""
    half = window // 2
    basis, _ = np.linalg.qr(np.polynomial.chebyshev.chebvander(np.linspace(-1.0, 1.0, window), order))
    first, last = basis.T @ y[:window], basis.T @ y[-window:]
    middle = np.convolve(y, (basis @ basis[half])[::-1], mode="valid")
    return np.concatenate([basis[:half] @ first, middle, basis[half + 1 :] @ last])


def _loess(x_values, y, span_percent, robust_iterations, energies: bool) -> tuple[np.ndarray, dict]:
    result = _loess_smooth(
        np.arange(len(y), dtype=np.float64) if x_values is None else x_values,
        y,
        span_percent=float(span_percent),
        robust_iterations=int(robust_iterations),
        energies=energies,
    )
    return result, {"span_percent": float(span_percent), "robust_iterations": max(0, int(robust_iterations))}


def _hampel_filter(values, *, window: int, sigma: float) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Smoothing expects a one-dimensional profile.")
    if y.size == 0:
        return y.copy()
    threshold = float(sigma)
    if threshold <= 0.0 or not np.isfinite(threshold):
        raise ValueError("Hampel sigma threshold must be positive.")
    effective_window = _odd_window(window)
    radius = effective_window // 2
    result = y.copy()
    for index in range(y.size):
        if not np.isfinite(y[index]):
            continue
        low = max(0, index - radius)
        high = min(y.size, index + radius + 1)
        finite = y[low:high][np.isfinite(y[low:high])]
        if finite.size == 0:
            continue
        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - median)))
        scale = 1.4826 * mad  # 0 on a constant background: any other value stands out
        if abs(y[index] - median) > threshold * scale:
            result[index] = median
    return result


def smooth_profile(
    x_values,
    y_values,
    *,
    algorithm: str,
    window: int = 5,
    passes: int = 1,
    sigma: float = 1.0,
    percentile: float = 50.0,
    polynomial_order: int = 2,
    span_percent: float = 15.0,
    robust_iterations: int = 2,
    coefficients: str | list[float] | tuple[float, ...] | np.ndarray = "",
    energies: bool = False,
    angle_period: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Smooth a one-dimensional profile and return result plus provenance.

    ``angle_period``: that of a profile of angles. The algorithms that take
    means smooth their unit vectors then, as the filters of a map of angles do
    (the mean of 88° and -88° was 0°)."""
    algorithm_key = str(algorithm)
    y = np.asarray(y_values, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Smoothing expects a one-dimensional profile.")
    if y.size == 0:
        raise ValueError("Plot a line before smoothing.")
    details = {
        "operation": "smoothing",
        "algorithm": algorithm_key,
        "algorithm_label": _algorithm_label(algorithm_key),
    }
    period = _period_of(y, angle_period) if algorithm_key in _AVERAGING_ALGORITHMS else None
    if period is not None:
        from pyathina.image_operations import mean_direction, period_record

        turn = 2.0 * np.pi / period
        if algorithm_key == "loess":
            vectors, more = _loess(
                x_values, np.column_stack((np.cos(turn * y), np.sin(turn * y))), span_percent, robust_iterations, energies
            )
            (c, s), details = vectors.T, {**details, **more}
        else:
            (c, details), (s, _details) = (
                smooth_profile(
                    x_values, part(turn * y), algorithm=algorithm_key, window=window, passes=passes, sigma=sigma,
                    polynomial_order=polynomial_order, coefficients=coefficients,
                )
                for part in (np.cos, np.sin)
            )
        positive = not np.any(y < 0.0)
        return mean_direction(c, s, period, positive=positive), {**details, **period_record(period)}
    if algorithm_key == "binomial":
        effective_passes = max(1, int(passes))
        result = _centered_kernel_filter(y, _binomial_kernel(effective_passes))
        details["passes"] = effective_passes
    elif algorithm_key == "box":
        effective_window = _odd_window(window)
        result = _centered_kernel_filter(
            y,
            np.ones(effective_window, dtype=np.float64),
        )
        details["window"] = effective_window
    elif algorithm_key == "gaussian":
        effective_sigma = float(sigma)
        result = _centered_kernel_filter(y, _gaussian_kernel(effective_sigma))
        details["sigma"] = effective_sigma
    elif algorithm_key in {"median", "minimum", "maximum"}:
        effective_window = _odd_window(window)
        result = _centered_window_statistic(y, effective_window, algorithm_key)
        details["window"] = effective_window
    elif algorithm_key == "percentile":
        effective_window = _odd_window(window)
        effective_percentile = float(np.clip(percentile, 0.0, 100.0))
        result = _centered_window_statistic(
            y,
            effective_window,
            "percentile",
            percentile=effective_percentile,
        )
        details["window"] = effective_window
        details["percentile"] = effective_percentile
    elif algorithm_key == "savitzky_golay":
        finite_count = int(np.count_nonzero(np.isfinite(y)))
        effective_window = _odd_window(window, max_length=finite_count)
        effective_order = max(0, int(polynomial_order))
        if effective_order >= effective_window:
            raise ValueError(
                "Savitzky-Golay polynomial order must be smaller than the window."
            )
        filled = _fill_missing_by_interpolation(y)
        result = _savitzky_golay(filled, effective_window, effective_order)
        result[~np.isfinite(y)] = np.nan
        details["window"] = effective_window
        details["polynomial_order"] = effective_order
    elif algorithm_key == "loess":
        result, more = _loess(x_values, y, span_percent, robust_iterations, energies)
        details.update(more)
    elif algorithm_key == "hampel":
        effective_window = _odd_window(window)
        result = _hampel_filter(y, window=effective_window, sigma=float(sigma))
        details["window"] = effective_window
        details["sigma_threshold"] = float(sigma)
    elif algorithm_key == "custom":
        if isinstance(coefficients, str):
            kernel = _parse_coefficients(coefficients)
        else:
            kernel = np.asarray(coefficients, dtype=np.float64)
            if kernel.size % 2 == 0:
                raise ValueError("Custom coefficients must have an odd count.")
        result = _centered_kernel_filter(y, kernel)
        details["coefficients"] = [float(value) for value in kernel]
    else:
        raise ValueError(f"Unsupported smoothing algorithm: {algorithm}")
    return np.asarray(result, dtype=np.float64), details


def _smoothing_arguments(parameters: dict) -> dict:
    """The arguments of smooth_profile from the smoothing controls."""
    return {
        "algorithm": str(parameters.get("algorithm", "binomial")),
        "window": int(parameters.get("window", 5)),
        "passes": int(parameters.get("passes", 1)),
        "sigma": float(parameters.get("sigma", 1.0)),
        "percentile": float(parameters.get("percentile", 50.0)),
        "polynomial_order": int(parameters.get("polynomial_order", 2)),
        "span_percent": float(parameters.get("span_percent", 15.0)),
        "robust_iterations": int(parameters.get("robust_iterations", 2)),
        "coefficients": parameters.get("coefficients", ""),
    }


def operation_label(operation: dict | None) -> str:
    """Words for an operation that can be repeated on a set."""
    if not operation:
        return ""
    kind = operation.get("kind")
    if kind == "whole_line_mean":
        return "Mean = 1" if operation.get("operation") == "normalize" else "Mean = 0"
    if kind == "region":
        low, high = operation["region"]
        span = f"{low:.6g} – {high:.6g}"
        if operation.get("operation") == "offset":
            return f"Region mean = 0 ({span})"
        statistic = "mean" if operation.get("statistic") == "mean" else "maximum"
        return f"Region {statistic} = 1 ({span})"
    if kind == "smoothing":
        return f"Smooth ({_algorithm_label(str(operation['parameters'].get('algorithm', '')))})"
    if kind == "expression":
        return f"{operation['name']} = {operation['expression']}"
    return ""


def _region_on(operation: dict, x_label: str | None) -> tuple[float, float]:
    """The region of an operation as numbers of the axis ``x_label``: -1 to
    2 eV is -1000 to 2000 on a spectrum in meV. By its numbers where one of
    the two axes has no unit; ValueError where the axes are of two kinds."""
    low, high = sorted(float(value) for value in operation["region"])
    made_on = operation.get("x_label")
    if made_on is None or x_label is None:
        return low, high
    kinds = unlike_energies(x_label, made_on)
    if kinds is not None:
        raise ValueError(f"Its x axis is a {kinds[0]}, the region is of a {kinds[1]}.")
    unit, wanted = axis_unit(x_label).strip(), axis_unit(made_on).strip()
    if same_unit(unit, wanted) or one_unit_missing(unit, wanted):
        return low, high
    region = in_units(np.array([low, high]), wanted, unit)
    if region is None:
        raise ValueError(f"Its x axis is in {unit}, the region in {wanted}.")
    return float(region[0]), float(region[1])


def repeat_operation(
    operation: dict, x, y, x_label: str | None = None, *, angle_period: float | None = None
) -> tuple[np.ndarray, str, dict]:
    """An operation of the 1D operations (``last_operation``) made again on
    another spectrum, whose x axis is called ``x_label`` and whose values, if
    they are angles, have a period of ``angle_period``: (values, the
    result's name, the record the operation keeps). ValueError when it
    cannot be made on it."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("The spectrum is empty or its x and y differ in length.")
    kind = operation.get("kind")
    if kind == "smoothing":
        # By its own axis: a field loop beside an energy scan has branches.
        energies = bool(operation.get("energies")) if x_label is None else over_energies(x_label)
        result, details = smooth_profile(
            x, y, **_smoothing_arguments(operation["parameters"]), energies=energies, angle_period=angle_period
        )
        return result, "smooth_" + str(details.get("algorithm", "profile")), details
    if kind == "whole_line_mean":
        finite = np.isfinite(y)
        if not np.any(finite):
            raise ValueError("The spectrum has no finite values.")
        average = float(np.mean(y[finite]))
        if operation.get("operation") == "normalize":
            if average == 0.0:
                raise ValueError("Its mean is zero.")
            return y / average, "norm_average", {
                "operation": "normalize", "statistic": "whole_line_mean",
                "reference_value": average, "target_value": 1.0,
            }
        return y - average, "zero_average", {
            "operation": "offset", "statistic": "whole_line_mean",
            "reference_value": average, "target_value": 0.0,
        }
    if kind == "region":
        low, high = _region_on(operation, x_label)
        ends = on_same_points(np.array([low, high]), x)
        mask = (x >= ends[0]) & (x <= ends[1]) & np.isfinite(y)
        if not np.any(mask):
            raise ValueError(f"It has no data between {low:.6g} and {high:.6g}.")
        if operation.get("operation") == "offset":
            reference = float(np.mean(y[mask]))
            return y - reference, "zero_region", {
                "operation": "offset", "statistic": "mean", "region": [low, high],
                "reference_value": reference, "target_value": 0.0,
            }
        statistic = "mean" if operation.get("statistic") == "mean" else "max"
        reference = float(np.mean(y[mask]) if statistic == "mean" else np.max(y[mask]))
        if not np.isfinite(reference) or reference == 0.0:
            raise ValueError("Its reference value is zero or not finite.")
        return y / reference, "norm_mean" if statistic == "mean" else "norm_max", {
            "operation": "normalize", "statistic": statistic, "region": [low, high],
            "reference_value": reference,
        }
    if kind == "expression":
        try:
            result = evaluate_profile_expression(operation["expression"], y)
        except (SyntaxError, TypeError) as exc:
            raise ValueError(str(exc)) from exc
        return result, str(operation["name"]), {
            "operation": "expression", "expression": operation["expression"],
            "variables": ["w1"], "line_labels": {},
        }
    raise ValueError("This operation cannot be made again on a set.")


class FormulaDialog(QDialog):
    def __init__(
        self,
        profile_labels: list[tuple[str, str]],
        parent=None,
        *,
        expression: str = "w1",
        name: str = "calculated",
    ) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        self.setWindowTitle("Calculate line expression")
        layout = QFormLayout(self)
        hint = QLabel(
            "Available functions: "
            "ln, log (base 10), exp, sqrt, abs, sin, cos, tan, "
            "minimum, maximum."
        )
        hint.setWordWrap(True)
        layout.addRow(hint)
        variables = QLabel(
            "<br>".join(
                f"<b>{variable}</b> — {html_text(label)}"
                for variable, label in profile_labels
            )
        )
        variables.setWordWrap(True)
        layout.addRow("Loaded lines:", variables)
        self.expression_edit = QLineEdit(str(expression))
        self.expression_edit.setPlaceholderText("Example: w1 + 2*log(w2)")
        self.name_edit = QLineEdit(str(name))
        layout.addRow("Expression:", self.expression_edit)
        layout.addRow("Result name:", self.name_edit)
        if len(profile_labels) == 1:
            warning = QLabel(
                "Only w1 is loaded. Drag saved profiles from the Data Browser "
                "onto the plot to add w2, w3, …"
            )
            set_label_role(warning, "warning")
            layout.addRow(warning)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def expression(self) -> str:
        return self.expression_edit.text().strip()

    def result_name(self) -> str:
        return self.name_edit.text().strip() or "calculated"


class SmoothingDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        self.setWindowTitle("Smooth profile")
        self._row_labels: dict[QWidget, QLabel] = {}
        layout = QFormLayout(self)

        self.algorithm_combo = QComboBox()
        for key, label in SMOOTHING_ALGORITHMS:
            self.algorithm_combo.addItem(label, key)
        self._add_row(layout, "Algorithm:", self.algorithm_combo)

        self.spin_window = QSpinBox()
        self.spin_window.setRange(3, 999)
        self.spin_window.setSingleStep(2)
        self.spin_window.setValue(5)
        self._add_row(layout, "Window:", self.spin_window)

        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 50)
        self.spin_passes.setValue(1)
        self._add_row(layout, "Passes:", self.spin_passes)

        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.01, 999.0)
        self.spin_sigma.setDecimals(4)
        self.spin_sigma.setSingleStep(0.25)
        self.spin_sigma.setValue(1.0)
        self._add_row(layout, "Sigma / threshold:", self.spin_sigma)

        self.spin_percentile = QDoubleSpinBox()
        self.spin_percentile.setRange(0.0, 100.0)
        self.spin_percentile.setDecimals(2)
        self.spin_percentile.setSingleStep(5.0)
        self.spin_percentile.setValue(50.0)
        self._add_row(layout, "Percentile:", self.spin_percentile)

        self.spin_polynomial = QSpinBox()
        self.spin_polynomial.setRange(0, 12)
        self.spin_polynomial.setValue(2)
        self._add_row(layout, "Polynomial order:", self.spin_polynomial)

        self.spin_span = QDoubleSpinBox()
        self.spin_span.setRange(1.0, 100.0)
        self.spin_span.setDecimals(2)
        self.spin_span.setSingleStep(2.5)
        self.spin_span.setSuffix(" %")
        self.spin_span.setValue(15.0)
        self._add_row(layout, "Loess span:", self.spin_span)

        self.spin_robust = QSpinBox()
        self.spin_robust.setRange(0, 10)
        self.spin_robust.setValue(2)
        self._add_row(layout, "Robust iterations:", self.spin_robust)

        self.coefficients_edit = QLineEdit("1, 2, 1")
        self.coefficients_edit.setPlaceholderText("Example: 1, 2, 1")
        self._add_row(layout, "Coefficients:", self.coefficients_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

        self.algorithm_combo.currentIndexChanged.connect(
            self._update_parameter_state
        )
        self._update_parameter_state()

    def _add_row(
        self,
        layout: QFormLayout,
        text: str,
        widget: QWidget,
    ) -> None:
        label = QLabel(text)
        layout.addRow(label, widget)
        self._row_labels[widget] = label

    def _set_parameter_enabled(self, widget: QWidget, enabled: bool) -> None:
        widget.setEnabled(enabled)
        label = self._row_labels.get(widget)
        if label is not None:
            label.setEnabled(enabled)

    def _update_parameter_state(self) -> None:
        algorithm = self.algorithm()
        uses_window = algorithm in {
            "box",
            "median",
            "savitzky_golay",
            "percentile",
            "minimum",
            "maximum",
            "hampel",
        }
        self._set_parameter_enabled(self.spin_window, uses_window)
        self._set_parameter_enabled(self.spin_passes, algorithm == "binomial")
        self._set_parameter_enabled(
            self.spin_sigma,
            algorithm in {"gaussian", "hampel"},
        )
        self._set_parameter_enabled(
            self.spin_percentile,
            algorithm == "percentile",
        )
        self._set_parameter_enabled(
            self.spin_polynomial,
            algorithm == "savitzky_golay",
        )
        self._set_parameter_enabled(self.spin_span, algorithm == "loess")
        self._set_parameter_enabled(self.spin_robust, algorithm == "loess")
        self._set_parameter_enabled(
            self.coefficients_edit,
            algorithm == "custom",
        )

    def algorithm(self) -> str:
        return str(self.algorithm_combo.currentData() or "binomial")

    def smoothing_parameters(self) -> dict:
        return {
            "algorithm": self.algorithm(),
            "window": int(self.spin_window.value()),
            "passes": int(self.spin_passes.value()),
            "sigma": float(self.spin_sigma.value()),
            "percentile": float(self.spin_percentile.value()),
            "polynomial_order": int(self.spin_polynomial.value()),
            "span_percent": float(self.spin_span.value()),
            "robust_iterations": int(self.spin_robust.value()),
            "coefficients": self.coefficients_edit.text(),
        }


class ProfileOperationsBar(QWidget):
    result_ready = pyqtSignal(object, object, str, object)
    remove_profile_requested = pyqtSignal(int)
    extra_profiles_changed = pyqtSignal()

    def __init__(
        self,
        plot_widget: pg.PlotWidget | None,
        data_provider: Callable[[], tuple[np.ndarray, np.ndarray, list]] | None,
        parent=None,
        *,
        expanded: bool = False,
    ) -> None:
        super().__init__(parent)
        self.plot_widget = plot_widget
        self.data_provider = data_provider
        self._expanded = bool(expanded)
        # The last operation made, when it can be made again on every
        # spectrum of a set (repeat_operation); None otherwise.
        self.last_operation: dict | None = None
        self._pending_normalization: str | None = None
        self._region: pg.LinearRegionItem | None = None
        self._region_plot_widget: pg.PlotWidget | None = None
        if plot_widget is not None:
            self._install_trace_calcs(plot_widget)
        self._removal_controls_allowed = True
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

        layout = QVBoxLayout(self) if self._expanded else QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4 if self._expanded else 0)
        layout.setAlignment(
            Qt.AlignmentFlag.AlignTop
            if self._expanded
            else Qt.AlignmentFlag.AlignVCenter
        )
        self.btn_operations = QToolButton()
        style_menu_button(self.btn_operations)
        self.btn_operations.setText("Operations")
        self.btn_operations.setToolTip(
            "Calculate, normalize, or offset the selected line"
        )
        self.btn_operations.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        menu = QMenu(self.btn_operations)
        formula_action = QAction("Calculate from expression…", menu)
        smoothing_action = QAction("Smooth…", menu)
        normalize_average_action = QAction(
            "Normalise average to one",
            menu,
        )
        zero_average_action = QAction("Pull average to zero", menu)
        mean_action = QAction("Normalize region mean to 1", menu)
        max_action = QAction("Normalize region maximum to 1", menu)
        menu.addAction(formula_action)
        menu.addAction(smoothing_action)
        menu.addSeparator()
        menu.addAction(normalize_average_action)
        menu.addAction(zero_average_action)
        menu.addSeparator()
        menu.addAction(mean_action)
        menu.addAction(max_action)
        self.btn_operations.setMenu(menu)
        self.formula_action = formula_action
        self.smoothing_action = smoothing_action
        self.normalize_average_action = normalize_average_action
        self.zero_average_action = zero_average_action
        self.normalize_mean_action = mean_action
        self.normalize_max_action = max_action

        self.btn_formula = QPushButton("Expression")
        self.btn_smoothing = QPushButton("Smooth...")
        self.btn_normalize_average = QPushButton("Mean = 1")
        self.btn_zero_average = QPushButton("Mean = 0")
        self.btn_normalize_mean = QPushButton("Region mean")
        self.btn_normalize_max = QPushButton("Region max")
        self.btn_formula.setToolTip("Calculate from expression...")
        self.btn_smoothing.setToolTip("Smooth...")
        self.btn_normalize_average.setToolTip("Normalise average to one")
        self.btn_zero_average.setToolTip("Pull average to zero")
        self.btn_normalize_mean.setToolTip("Normalize region mean to 1")
        self.btn_normalize_max.setToolTip(
            "Normalize region maximum to 1: the highest point, noise included.\nFor noisy "
            "spectra, or to compare spectra of different counts, take Region mean over the top"
        )
        self._expanded_action_buttons = (
            self.btn_formula,
            self.btn_normalize_average,
            self.btn_zero_average,
            self.btn_normalize_mean,
            self.btn_normalize_max,
            self.btn_smoothing,
        )
        for button in self._expanded_action_buttons:
            button.setMinimumHeight(26)
            button.setSizePolicy(
                QSizePolicy.Policy.Maximum,
                QSizePolicy.Policy.Fixed,
            )
            set_button_role(button, "neutral", radius=10, padding="3px 10px")

        self.region_label = QLabel()
        set_label_role(self.region_label, "heading")
        self.btn_apply = QPushButton("Apply")
        self.btn_cancel = QPushButton("Cancel")
        self.extra_profiles = QComboBox()
        self.extra_profiles.setPlaceholderText("Added lines")
        self.extra_profiles.setMinimumContentsLength(10)
        self.btn_remove_profile = QPushButton("Remove")
        self.btn_remove_profile.setEnabled(False)
        self.extra_profiles.hide()
        self.btn_remove_profile.hide()
        for widget in (self.region_label, self.btn_apply, self.btn_cancel):
            widget.hide()
        if self._expanded:
            self.btn_operations.hide()
            actions_grid = QGridLayout()
            actions_grid.setContentsMargins(0, 0, 0, 0)
            actions_grid.setHorizontalSpacing(4)
            actions_grid.setVerticalSpacing(4)
            for index, button in enumerate(self._expanded_action_buttons):
                actions_grid.addWidget(button, index // 2, index % 2)
            layout.addLayout(actions_grid)
            layout.addWidget(self.region_label)
            apply_row = QHBoxLayout()
            apply_row.setContentsMargins(0, 0, 0, 0)
            apply_row.setSpacing(4)
            apply_row.addWidget(self.btn_apply)
            apply_row.addWidget(self.btn_cancel)
            layout.addLayout(apply_row)
            extras_row = QHBoxLayout()
            extras_row.setContentsMargins(0, 0, 0, 0)
            extras_row.setSpacing(4)
            extras_row.addWidget(self.extra_profiles, stretch=1)
            extras_row.addWidget(self.btn_remove_profile)
            layout.addLayout(extras_row)
        else:
            for button in self._expanded_action_buttons:
                button.hide()
            layout.addWidget(self.btn_operations)
            layout.addWidget(self.region_label)
            layout.addWidget(self.btn_apply)
            layout.addWidget(self.btn_cancel)
            layout.addWidget(self.extra_profiles)
            layout.addWidget(self.btn_remove_profile)

        formula_action.triggered.connect(lambda: self._show_formula_dialog())
        smoothing_action.triggered.connect(self._show_smoothing_dialog)
        normalize_average_action.triggered.connect(
            lambda: self._apply_whole_line_mean("normalize")
        )
        zero_average_action.triggered.connect(
            lambda: self._apply_whole_line_mean("zero")
        )
        mean_action.triggered.connect(lambda: self._start_normalization("mean"))
        max_action.triggered.connect(lambda: self._start_normalization("max"))
        self.btn_formula.clicked.connect(lambda: self._show_formula_dialog())
        self.btn_smoothing.clicked.connect(self._show_smoothing_dialog)
        self.btn_normalize_average.clicked.connect(
            lambda: self._apply_whole_line_mean("normalize")
        )
        self.btn_zero_average.clicked.connect(
            lambda: self._apply_whole_line_mean("zero")
        )
        self.btn_normalize_mean.clicked.connect(
            lambda: self._start_normalization("mean")
        )
        self.btn_normalize_max.clicked.connect(
            lambda: self._start_normalization("max")
        )
        self.btn_apply.clicked.connect(self._apply_normalization)
        self.btn_cancel.clicked.connect(self.cancel_region_operation)
        self.btn_remove_profile.clicked.connect(self._remove_selected_profile)

    def set_smoothing_controls_visible(self, visible: bool) -> None:
        show = bool(visible)
        self.smoothing_action.setVisible(show)
        self.btn_smoothing.setVisible(show and self._expanded)

    def set_target(
        self,
        plot_widget: pg.PlotWidget | None,
        data_provider: Callable[[], tuple[np.ndarray, np.ndarray, list]] | None,
    ) -> None:
        if not self._region_stays(plot_widget, data_provider):
            self.cancel_region_operation()
        self.plot_widget = plot_widget
        self.data_provider = data_provider
        self._install_trace_calcs(plot_widget)
        self.setEnabled(plot_widget is not None and data_provider is not None)
        if data_provider is None:
            self.set_extra_profile_labels([])
            return
        try:
            _x, _w1, extra_profiles = self._profile_data()
        except Exception:
            self.set_extra_profile_labels([])
            return
        self.set_extra_profile_labels(
            [label for label, _profile_x, _profile_y in extra_profiles]
        )

    def _region_stays(self, plot_widget, data_provider) -> bool:
        """Whether the region being set is one on this graph, and still has
        points in it: a live curve is drawn again with every layer."""
        if self._region is None or data_provider is None or plot_widget is not self._region_plot_widget:
            return False
        log_x = log_axes(plot_widget.getPlotItem())[0]
        x = np.asarray(data_provider()[0], dtype=np.float64)
        low, high = _range_on_curve(self._region.getRegion(), x, log_x, _place_of(data_provider))
        return bool(np.any((x >= low) & (x <= high)))

    def _profile_data(self):
        if self.data_provider is None:
            return (
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                [],
            )
        x, w1, extra_profiles = self.data_provider()
        return (
            np.asarray(x, dtype=np.float64),
            np.asarray(w1, dtype=np.float64),
            [
                (
                    str(label),
                    np.asarray(profile_x, dtype=np.float64),
                    np.asarray(profile_y, dtype=np.float64),
                )
                for label, profile_x, profile_y, *_unlike in extra_profiles
            ],
        )

    def _angle_periods(self, count: int) -> list[float | None]:
        """For the first ``count`` of w1, w2 …: the period of a curve of
        angles, else None. The window that gives the curves knows them."""
        window = getattr(self.data_provider, "__self__", None)
        periods = getattr(window, "_operation_angle_periods", None)
        known = periods() if callable(periods) else []
        return [*known, *[None] * count][:count]

    def _unlike_units(self) -> list[tuple[str, str] | None]:
        """For w2 and on: the units of a curve that is in another quantity
        than the graph (its own, the graph's), else None."""
        extra_profiles = self.data_provider()[2] if self.data_provider is not None else []
        return [entry[3] if len(entry) > 3 else None for entry in extra_profiles]

    def _refuse_unlike(self, variable: str, label: str, units: tuple[str, str]) -> None:
        QMessageBox.warning(
            self,
            f"Cannot use {variable}",
            f"{label}: {unlike_units_text(*units)}. The two curves cannot be put "
            "together point by point. Where only the unit is wrong, correct it "
            "with Change Scaling in the Data menu.",
        )

    def set_extra_profile_labels(self, labels: list[str]) -> None:
        current = self.extra_profiles.currentIndex()
        self.extra_profiles.clear()
        self.extra_profiles.addItems([str(label) for label in labels])
        if self.extra_profiles.count():
            self.extra_profiles.setCurrentIndex(
                min(max(current, 0), self.extra_profiles.count() - 1)
            )
        self.btn_remove_profile.setEnabled(self.extra_profiles.count() > 0)
        show_removal = (
            self._removal_controls_allowed
            and self.extra_profiles.count() > 0
        )
        self.extra_profiles.setVisible(show_removal)
        self.btn_remove_profile.setVisible(show_removal)
        self.extra_profiles_changed.emit()

    def set_removal_controls_visible(self, visible: bool) -> None:
        self._removal_controls_allowed = bool(visible)
        show_removal = bool(visible) and self.extra_profiles.count() > 0
        self.extra_profiles.setVisible(show_removal)
        self.btn_remove_profile.setVisible(show_removal)

    def _remove_selected_profile(self) -> None:
        index = self.extra_profiles.currentIndex()
        if index >= 0:
            self.remove_profile_requested.emit(index)

    def _region_as_shown(self, low: float, high: float) -> dict:
        """A region as the graph's x axis counts it (that of a scaled line
        profile has another unit than the curve), and what that is called."""
        shown = {"region": x_as_shown(self.plot_widget, (low, high)).tolist()}
        if self.plot_widget is not None:
            shown["x_label"] = self.plot_widget.getPlotItem().getAxis("bottom").labelText
        return shown

    def _over_energies(self) -> bool:
        """Whether the graph is over energies."""
        return self.plot_widget is not None and over_energies(
            self.plot_widget.getPlotItem().getAxis("bottom").labelText
        )

    def _show_formula_dialog(
        self,
        expression: str = "w1",
        name: str = "calculated",
    ) -> None:
        x, w1, extra_profiles = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before applying an operation.",
            )
            return
        profile_labels = [("w1", "main/live line")]
        profile_labels.extend(
            (f"w{index}", label)
            for index, (label, _, _) in enumerate(extra_profiles, start=2)
        )
        dialog = FormulaDialog(
            profile_labels, self, expression=expression, name=name
        )
        if not run_dialog(dialog):
            return
        aligned_profiles = {}
        line_labels = {}
        unlike_units = self._unlike_units()
        energies = self._over_energies()
        periods = self._angle_periods(1 + len(extra_profiles))
        for index, (label, profile_x, profile_y) in enumerate(
            extra_profiles,
            start=2,
        ):
            wanted = re.search(rf"\bw{index}\b", dialog.expression())
            if unlike_units[index - 2] is not None:
                if wanted:
                    self._refuse_unlike(f"w{index}", label, unlike_units[index - 2])
                    return
                continue
            finite = np.isfinite(profile_x) & np.isfinite(profile_y)
            if np.count_nonzero(finite) < 2:
                if not wanted:
                    continue  # w1 / 2 needs no other curve
                QMessageBox.warning(
                    self,
                    f"Cannot use w{index}",
                    f"{label} has insufficient finite points.",
                )
                return
            try:
                aligned_profiles[f"w{index}"] = aligned_profile_values(
                    x, profile_x, profile_y, energies=energies, period=periods[index - 1]
                )
            except ValueError as exc:
                if not wanted:
                    continue
                QMessageBox.warning(self, f"Cannot use w{index}", f"{label}: {exc}")
                return
            line_labels[f"w{index}"] = label
        try:
            result = evaluate_profile_expression(
                dialog.expression(),
                w1,
                **aligned_profiles,
            )
        except (SyntaxError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Invalid line expression", str(exc))
            return
        # Only w1: it can be made on the spectra of a set too, whatever else
        # is on the graph.
        used = set(re.findall(r"\bw[0-9]+\b", dialog.expression()))
        self.last_operation = None if used - {"w1"} else {
            "kind": "expression",
            "expression": dialog.expression(),
            "name": dialog.result_name(),
        }
        self.result_ready.emit(
            x_as_shown(self.plot_widget, x),
            result,
            dialog.result_name(),
            {
                "operation": "expression",
                "expression": dialog.expression(),
                "variables": ["w1", *aligned_profiles],
                "line_labels": line_labels,
            },
        )

    def _show_smoothing_dialog(self) -> None:
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before applying smoothing.",
            )
            return
        dialog = SmoothingDialog(self)
        if not run_dialog(dialog):
            return
        self.apply_smoothing(dialog.smoothing_parameters())

    def apply_smoothing(self, parameters: dict) -> None:
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before applying smoothing.",
            )
            return
        try:
            energies = self._over_energies()
            result, details = smooth_profile(
                x, w1, **_smoothing_arguments(parameters), energies=energies, angle_period=self._angle_periods(1)[0]
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot smooth profile", str(exc))
            return
        name = "smooth_" + str(details.get("algorithm", "profile"))
        self.last_operation = {"kind": "smoothing", "parameters": dict(parameters), "energies": energies}
        self.result_ready.emit(x_as_shown(self.plot_widget, x), result, name, details)

    def _apply_smoothing(self, parameters: dict) -> None:
        self.apply_smoothing(parameters)

    def _apply_whole_line_mean(self, operation: str) -> None:
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before applying an operation.",
            )
            return
        finite = np.isfinite(w1)
        if not np.any(finite):
            QMessageBox.warning(
                self,
                "Cannot calculate average",
                "The line contains no finite values.",
            )
            return
        average = float(np.mean(w1[finite]))
        if operation == "normalize":
            if average == 0.0:
                QMessageBox.warning(
                    self,
                    "Cannot normalise",
                    "The line average is zero.",
                )
                return
            result = w1 / average
            name = "norm_average"
            details = {
                "operation": "normalize",
                "statistic": "whole_line_mean",
                "reference_value": average,
                "target_value": 1.0,
            }
        elif operation == "zero":
            result = w1 - average
            name = "zero_average"
            details = {
                "operation": "offset",
                "statistic": "whole_line_mean",
                "reference_value": average,
                "target_value": 0.0,
            }
        else:
            raise ValueError(f"Unsupported whole-line operation: {operation}")
        self.last_operation = {"kind": "whole_line_mean", "operation": operation}
        self.result_ready.emit(x_as_shown(self.plot_widget, x), result, name, details)

    def _start_normalization(self, statistic: str) -> None:
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before normalizing.",
            )
            return
        if self.plot_widget is None:
            QMessageBox.information(
                self,
                "No line",
                "Activate a profile plot before normalizing.",
            )
            return
        if self._refuse_other_x(self.plot_widget):
            return
        self.cancel_region_operation()
        # Where the graph has them: on a log axis at their log10.
        log_x = log_axes(self.plot_widget.getPlotItem())[0]
        places = np.array([to_view(value, log_x) for value in _place_of(self.data_provider).on_axes(x, 0.0)[0]])
        places = places[np.isfinite(places)]
        if places.size == 0:
            return
        low, high = float(np.min(places)), float(np.max(places))
        span = high - low
        region = (
            (low, high)
            if span == 0
            else (low + 0.3 * span, low + 0.7 * span)
        )
        self._region = pg.LinearRegionItem(
            values=region,
            orientation="vertical",
            brush=pg.mkBrush(106, 27, 154, 45),
            pen=pg.mkPen("#6a1b9a", width=2),
            movable=True,
        )
        self._region.setZValue(80)
        self.plot_widget.addItem(self._region)
        self._region_plot_widget = self.plot_widget
        self._pending_normalization = statistic
        self.region_label.setText(
            "Drag the purple region; normalize "
            + ("mean" if statistic == "mean" else "maximum")
            + " to 1"
        )
        for widget in (self.region_label, self.btn_apply, self.btn_cancel):
            widget.show()

    def _apply_normalization(self) -> None:
        if self._region is None or self._pending_normalization is None:
            return
        if self._refuse_other_x(self._region_plot_widget):
            return
        log_x = log_axes(self._region_plot_widget.getPlotItem())[0]
        low, high = _range_on_curve(
            self._region.getRegion(), self._profile_data()[0], log_x, _place_of(self.data_provider)
        )
        statistic = self._pending_normalization
        if self.normalize_in_range(statistic, low, high):
            self.cancel_region_operation()

    def _refuse_other_x(self, plot_widget) -> bool:
        """A region of the frequencies of a Fourier transform, or of the
        signal along x, is not one of the curve: said, and nothing done."""
        if shows_own_x(plot_widget.getPlotItem()):
            return False
        QMessageBox.information(self, "Region of the curve", NOT_OWN_X.format(again="mark the region"))
        return True

    # ------------------------------------------- marquee "Trace calcs"
    def _install_trace_calcs(self, plot_widget) -> None:
        """Igor athina's marquee Trace Calcs, on the marquee's x-range."""
        marquee = getattr(plot_widget, "marquee", None)
        if marquee is None or getattr(plot_widget, "_trace_calcs_bar", None) is not None:
            # The graph's own bar (set first) keeps running these items.
            return
        plot_widget._trace_calcs_bar = self

        def run(method, in_region: bool = True):
            def callback(rect) -> None:
                bar = getattr(plot_widget, "_trace_calcs_bar", None)
                if bar is not None and not (in_region and bar._refuse_other_x(plot_widget)):
                    log_x = log_axes(plot_widget.getPlotItem())[0]
                    place = _place_of(bar.data_provider)
                    method(bar, *_range_on_curve((rect.left(), rect.right()), bar._profile_data()[0], log_x, place))
            return callback

        for text, method in (
            ("Pull to zero", ProfileOperationsBar.offset_to_zero_in_range),
            ("Normalize to one", lambda bar, low, high: bar.normalize_in_range("mean", low, high)),
            ("Maximum to one", lambda bar, low, high: bar.normalize_in_range("max", low, high)),
        ):
            marquee.add_action(text, run(method), submenu="Trace calcs")
        marquee.add_action(
            "Normalise to profile…",
            run(lambda bar, _low, _high: bar.normalize_to_profile(), in_region=False),
            submenu="Trace calcs",
        )
        marquee.add_action(
            "Custom calculation…",
            run(lambda bar, _low, _high: bar._show_formula_dialog(), in_region=False),
            submenu="Trace calcs",
        )

    def _region_values(self, low: float, high: float):
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(self, "No line", "Plot a line first.")
            return None
        mask = (x >= low) & (x <= high) & np.isfinite(w1)
        if not np.any(mask):
            QMessageBox.warning(
                self,
                "Empty region",
                "The selected region contains no finite data points.",
            )
            return None
        return x, w1, mask

    def offset_to_zero_in_range(self, low: float, high: float) -> bool:
        """Pull to zero: subtract the mean over [low, high]."""
        values = self._region_values(low, high)
        if values is None:
            return False
        x, w1, mask = values
        reference = float(np.mean(w1[mask]))
        region = self._region_as_shown(low, high)
        self.last_operation = {"kind": "region", "operation": "offset", "statistic": "mean", **region}
        self.result_ready.emit(
            x_as_shown(self.plot_widget, x),
            w1 - reference,
            "zero_region",
            {
                "operation": "offset",
                "statistic": "mean",
                "region": region["region"],
                "reference_value": reference,
                "target_value": 0.0,
            },
        )
        return True

    def normalize_to_profile(self) -> None:
        """Normalise to profile: w1 / w2 (w2 = a profile dropped on the graph)."""
        _x, _w1, extra_profiles = self._profile_data()
        if not extra_profiles:
            QMessageBox.information(
                self,
                "No profile to normalise to",
                "Drag a saved profile from the Data Browser onto the graph "
                "first; it becomes w2.",
            )
            return
        units = self._unlike_units()[0]
        if units is not None:
            self._refuse_unlike("w2", extra_profiles[0][0], units)
            return
        self._show_formula_dialog(expression="w1 / w2", name="norm_profile")

    def normalize_in_range(self, statistic: str, low: float, high: float) -> bool:
        """Normalize to one (mean) or Maximum to one over [low, high]."""
        values = self._region_values(low, high)
        if values is None:
            return False
        x, w1, mask = values
        reference = (
            float(np.mean(w1[mask]))
            if statistic == "mean"
            else float(np.max(w1[mask]))
        )
        if not np.isfinite(reference) or reference == 0.0:
            QMessageBox.warning(
                self,
                "Cannot normalize",
                "The selected reference value is zero or non-finite.",
            )
            return False
        result = w1 / reference
        name = "norm_mean" if statistic == "mean" else "norm_max"
        region = self._region_as_shown(low, high)
        details = {
            "operation": "normalize",
            "statistic": statistic,
            "region": region["region"],
            "reference_value": reference,
        }
        self.last_operation = {"kind": "region", "operation": "normalize", "statistic": statistic, **region}
        self.result_ready.emit(x_as_shown(self.plot_widget, x), result, name, details)
        return True

    def cancel_region_operation(self) -> None:
        if self._region is not None:
            plot_widget = self._region_plot_widget or self.plot_widget
            if plot_widget is not None:
                plot_widget.removeItem(self._region)
        self._region = None
        self._region_plot_widget = None
        self._pending_normalization = None
        for widget in (self.region_label, self.btn_apply, self.btn_cancel):
            widget.hide()
