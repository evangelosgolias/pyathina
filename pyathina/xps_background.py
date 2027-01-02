from __future__ import annotations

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
    QVBoxLayout,
    QWidget,
)
from pyathina.energy_calibration import ev_per_unit, kinetic_by_background
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.kept_curve import KeepsItsCurve
from pyathina.models import within
from pyathina.plain_text import plain_label
from pyathina.plot_defaults import show_grid
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.xas_edges import _sorted as each_energy_once


XPS_BACKGROUND_METHODS: tuple[tuple[str, str], ...] = (
    ("linear", "Linear"),
    ("shirley", "Shirley"),
    ("tougaard", "Tougaard"),
)


def _finite_region(
    x_values,
    y_values,
    bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The finite points inside ``bounds`` in order of x, an energy that was
    read more than once with the mean of its readings: a background is a curve
    over the energies, and with each reading a point of its own it hung on
    which of them came first."""
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Background subtraction expects matching 1D arrays.")
    finite = np.isfinite(x) & np.isfinite(y)
    if bounds is not None:
        low, high = sorted(float(value) for value in bounds)
        finite &= within(x, low, high)  # as the fit takes its range (peak_fit.in_range)
    if np.count_nonzero(finite) < 2:
        raise ValueError("Select at least two finite points.")
    return each_energy_once(x[finite], y[finite])


def _edge_average(values: np.ndarray, edge_points: int, *, start: bool) -> float:
    count = max(1, min(int(edge_points), values.size))
    edge = values[:count] if start else values[-count:]
    finite = edge[np.isfinite(edge)]
    if finite.size == 0:
        return float(values[0] if start else values[-1])
    return float(np.mean(finite))


def _cumulative_integral_to_end(
    coordinate: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    result = np.zeros(values.shape, dtype=np.float64)
    for index in range(values.size - 2, -1, -1):
        dx = abs(float(coordinate[index + 1] - coordinate[index]))
        result[index] = (
            result[index + 1]
            + 0.5 * (float(values[index]) + float(values[index + 1])) * dx
        )
    return result


def _interpolate_background(
    x_values,
    region_x: np.ndarray,
    region_background: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x_values, dtype=np.float64)
    result = np.full(x.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x)
    if np.any(finite):
        result[finite] = np.interp(
            x[finite],
            region_x,
            region_background,
            left=float(region_background[0]),
            right=float(region_background[-1]),
        )
    return result


def linear_xps_background(
    x_values,
    y_values,
    *,
    bounds: tuple[float, float] | None = None,
    edge_points: int = 1,
) -> tuple[np.ndarray, dict]:
    """The straight line through the means of the first and of the last
    ``edge_points`` points, each at the mean energy of its points, drawn on to
    both ends of the region: a straight slope is removed exactly, whatever
    their number. (At the first and the last energy, as until 1.80.1, the means
    of a slope lay beside it.) With all points in both means there were no two
    to draw it through: one less then."""
    region_x, region_y = _finite_region(x_values, y_values, bounds)
    count = min(int(edge_points), region_x.size - 1)
    left = _edge_average(region_y, count, start=True)
    right = _edge_average(region_y, count, start=False)
    at_left = _edge_average(region_x, count, start=True)
    at_right = _edge_average(region_x, count, start=False)
    slope = (right - left) / (at_right - at_left) if at_right > at_left else 0.0
    first, last = float(region_x[0]), float(region_x[-1])
    background = np.interp(
        region_x, [first, last], [left + slope * (first - at_left), right + slope * (last - at_right)]
    )
    details = {
        "method": "linear",
        "edge_points": max(1, int(edge_points)),
        "bounds": [first, last],
        "left_intensity": left,
        "right_intensity": right,
        "left_position": at_left,
        "right_position": at_right,
    }
    return _interpolate_background(x_values, region_x, background), details


def shirley_xps_background(
    x_values,
    y_values,
    *,
    bounds: tuple[float, float] | None = None,
    edge_points: int = 1,
    tolerance: float = 1e-5,
    max_iterations: int = 50,
) -> tuple[np.ndarray, dict]:
    region_x, region_y = _finite_region(x_values, y_values, bounds)
    left = _edge_average(region_y, edge_points, start=True)
    right = _edge_average(region_y, edge_points, start=False)
    x_work = region_x.copy()
    y_work = region_y.copy()
    reversed_for_fit = left < right
    if reversed_for_fit:
        x_work = x_work[::-1]
        y_work = y_work[::-1]
        left, right = right, left

    background_shape = np.zeros(y_work.shape, dtype=np.float64)
    iterations = 0
    converged = False
    step = float(left - right)
    span = abs(float(x_work[-1] - x_work[0]))
    if abs(step) <= np.finfo(float).eps * max(abs(left), abs(right)):
        step = 0.0  # both ends at one level: a flat background
    for iterations in range(1, max(1, int(max_iterations)) + 1):
        residual = y_work - background_shape - right
        integral = _cumulative_integral_to_end(x_work, residual)
        denominator = float(integral[0])
        area_scale = span * float(np.max(np.abs(residual))) if residual.size else 0.0
        if step == 0.0:
            converged = True
            break
        if abs(denominator) <= np.finfo(float).eps * area_scale:
            break  # no area to share the step out over: there is no such background
        scale = step / denominator
        next_shape = scale * integral
        # The change of the background relative to its step: the same for
        # counts and for a spectrum normalized to 1 (the mean square change
        # itself, compared with the tolerance, stopped a spectrum of small
        # values after one iteration, far from converged).
        error = float(np.sqrt(np.mean((next_shape - background_shape) ** 2))) / abs(step)
        background_shape = next_shape
        if error < float(tolerance):
            converged = True
            break

    background = right + background_shape
    if reversed_for_fit:
        background = background[::-1]
    details = {
        "method": "shirley",
        "edge_points": max(1, int(edge_points)),
        "bounds": [float(region_x[0]), float(region_x[-1])],
        "tolerance": float(tolerance),
        "max_iterations": max(1, int(max_iterations)),
        "iterations": int(iterations),
        "converged": bool(converged),
    }
    return _interpolate_background(x_values, region_x, background), details


def tougaard_xps_background(
    x_values,
    y_values,
    *,
    bounds: tuple[float, float] | None = None,
    edge_points: int = 1,
    scale: float = 2866.0,
    c: float = 1643.0,
    c_d: float = 1.0,
    d: float = 1.0,
    integrate_to_high_x: bool = True,
    auto_scale: bool = True,
    ev_per_unit: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """``scale``, ``c`` and ``d`` are in eV²: ``ev_per_unit`` is what one
    unit of x is in eV (1000 in keV)."""
    region_x, region_y = _finite_region(x_values, y_values, bounds)
    left = _edge_average(region_y, edge_points, start=True)
    right = _edge_average(region_y, edge_points, start=False)
    endpoint = right if integrate_to_high_x else left
    signal = region_y - endpoint
    if region_x.size < 2:
        raise ValueError("A Tougaard background needs points at two energies at least.")
    energies = region_x * float(ev_per_unit)
    spacing = np.gradient(energies)
    shape = np.zeros(region_y.shape, dtype=np.float64)
    weight = 0.0  # what a signal of 1 everywhere would give, at most
    for index, energy in enumerate(energies):
        if integrate_to_high_x:
            slc = slice(index, energies.size)
            transfer = energies[slc] - energy
        else:
            slc = slice(0, index + 1)
            transfer = energy - energies[slc]
        transfer = np.asarray(transfer, dtype=np.float64)
        denominator = (float(c) + float(c_d) * transfer ** 2) ** 2
        denominator += float(d) * transfer ** 2
        valid = denominator > np.finfo(float).eps
        if not np.any(valid):
            continue
        kernel = np.zeros_like(transfer)
        kernel[valid] = transfer[valid] / denominator[valid]
        shape[index] = float(
            np.sum(kernel * signal[slc] * np.abs(spacing[slc]))
        )
        weight = max(weight, float(np.sum(np.abs(kernel * spacing[slc]))))

    effective_scale = float(scale)
    scaled = True
    if auto_scale:
        anchor_index = 0 if integrate_to_high_x else region_y.size - 1
        denominator = float(shape[anchor_index])
        # The mean of "Edge average" at this end too, as at the other end
        # and in Linear and Shirley (one noisy point set the scale).
        numerator = float((left if integrate_to_high_x else right) - endpoint)
        # Relative to the signal, whose unit is not known: below 1e-10 or so (a
        # current in A) the integral is smaller than any fixed limit.
        rounding = 4.0 * np.finfo(float).eps * float(np.max(np.abs(region_y)))
        if abs(denominator) > weight * rounding:
            effective_scale = numerator / denominator
        elif abs(numerator) > rounding or np.any(np.abs(shape) > weight * rounding):
            # No scale brings it to this end (a flat signal needs none). The
            # scale of the switched-off box was taken, whatever stood there.
            effective_scale = 0.0
            scaled = False
    background = endpoint + effective_scale * shape
    details = {
        "method": "tougaard",
        "edge_points": max(1, int(edge_points)),
        "bounds": [float(region_x[0]), float(region_x[-1])],
        "scale": effective_scale,
        "input_scale": float(scale),
        "c": float(c),
        "c_d": float(c_d),
        "d": float(d),
        "auto_scale": bool(auto_scale),
        "scaled": scaled,
        "integrate_to_high_x": bool(integrate_to_high_x),
    }
    return _interpolate_background(x_values, region_x, background), details


def end_blocks(size: int, edge_points: int) -> list[np.ndarray]:
    """The points (1, the others 0) of the first end and of the last, in the
    order of x (each energy once); where the two overlap, those of the first
    alone, of the last alone and of both, so that no reading is in two of them."""
    points = max(1, min(int(edge_points), size))
    first = np.arange(size) < points
    last = first[::-1]
    return [block.astype(np.float64) for block in (first & ~last, last & ~first, first & last) if np.any(block)]


def moved_by_its_ends(
    x_values, y_values, background, details: dict, *, ev_per_unit: float = 1.0
) -> list[np.ndarray]:
    """How much a Shirley or Tougaard ``background`` (as :func:`xps_background`
    found it from the finite points, with its ``details``) moves at each point
    when the readings of its first end (at the lowest x) are 1 higher, and when
    those of its last are (or of each of :func:`end_blocks`): exact for small
    changes. Not the ends in proportion only: the line above the background,
    from which it is found, changes as well."""
    x, curve = each_energy_once(x_values, background)
    above = each_energy_once(x_values, y_values)[1] - curve
    points = min(int(details["edge_points"]), x.size)
    blocks = np.column_stack(end_blocks(x.size, points))
    # What they do to the means of the two ends.
    at_first, at_last = np.sum(blocks[:points], axis=0) / points, np.sum(blocks[-points:], axis=0) / points
    if details["method"] == "shirley":
        # B = last + (first - last) * I(y - B) / I0(y - B), I the integral up
        # to the last point, I0 the whole one: the equation of a change of B,
        # from point to point.
        halves = 0.5 * np.diff(x)
        areas = halves * (above[:-1] + above[1:])
        whole = float(np.sum(areas))
        ratio = float(curve[0] - curve[-1]) / whole if whole else 0.0
        with np.errstate(all="ignore"):
            half = ratio * halves
            sources = np.column_stack([areas, half[:, None] * (blocks[:-1] + blocks[1:])])
            moves = np.zeros((x.size, sources.shape[1]))
            moves[-1, 1:] = at_last
            for index in range(x.size - 2, -1, -1):
                moves[index] = (moves[index + 1] * (1.0 - half[index]) + sources[index]) / (1.0 + half[index])
            line = moves[:, 0] / moves[0, 0]
            moved = moves[:, 1:] + np.outer(line, at_first - moves[0, 1:])
    else:
        energies = x * float(ev_per_unit)
        # B = near + (far - near) * S(y - near) / S(y - near) at the far end.
        to_high = bool(details["integrate_to_high_x"])
        near, far = (-1, 0) if to_high else (0, -1)
        at_near, at_far = (at_last, at_first) if to_high else (at_first, at_last)
        summed = np.column_stack([above + curve - curve[near], blocks - at_near])
        summed *= np.abs(np.gradient(energies))[:, None]
        sums = np.empty(summed.shape)
        # The kernel of some points at a time: of all at once it is 14 GB
        # with 24 000 points.
        rows = max(1, 250_000 // x.size)
        for start in range(0, x.size, rows):
            transfer = energies[None, :] - energies[start:start + rows, None]
            transfer = np.maximum(transfer if to_high else -transfer, 0.0)
            with np.errstate(all="ignore"):
                kernel = transfer / ((details["c"] + details["c_d"] * transfer**2) ** 2 + details["d"] * transfer**2)
            sums[start:start + rows] = kernel @ summed
        with np.errstate(all="ignore"):
            line = sums[:, 0] / sums[far, 0]
            moved = at_near + np.outer(line, at_far - at_near)
            moved += float(details["scale"]) * (sums[:, 1:] - np.outer(line, sums[far, 1:]))
    if not np.all(np.isfinite(moved)):
        # Nothing above the background: a straight line between the ends.
        moved = at_last + np.outer(np.linspace(1.0, 0.0, x.size), at_first - at_last)
    return list(moved[np.searchsorted(x, x_values, side="right") - 1].T)


def xps_background(
    x_values,
    y_values,
    *,
    method: str,
    bounds: tuple[float, float] | None = None,
    edge_points: int = 1,
    tolerance: float = 1e-5,
    max_iterations: int = 50,
    scale: float = 2866.0,
    c: float = 1643.0,
    c_d: float = 1.0,
    d: float = 1.0,
    integrate_to_high_x: bool = True,
    auto_scale: bool = True,
    ev_per_unit: float = 1.0,
) -> tuple[np.ndarray, dict]:
    method_key = str(method)
    if method_key == "linear":
        return linear_xps_background(
            x_values,
            y_values,
            bounds=bounds,
            edge_points=edge_points,
        )
    if method_key == "shirley":
        return shirley_xps_background(
            x_values,
            y_values,
            bounds=bounds,
            edge_points=edge_points,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
    if method_key == "tougaard":
        return tougaard_xps_background(
            x_values,
            y_values,
            bounds=bounds,
            edge_points=edge_points,
            scale=scale,
            c=c,
            c_d=c_d,
            d=d,
            integrate_to_high_x=integrate_to_high_x,
            auto_scale=auto_scale,
            ev_per_unit=ev_per_unit,
        )
    raise ValueError(f"Unsupported XPS background method: {method}")


class XPSBackgroundSubtractionWindow(KeepsItsCurve, QMainWindow):
    result_ready = pyqtSignal(object, object, str, object)
    closed = pyqtSignal(object)

    def __init__(
        self,
        x_values,
        y_values,
        *,
        source_name: str,
        x_label: str = "Energy",
        y_label: str = "Signal",
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("XPS background subtraction")
        self.resize(1180, 720)
        self._x = np.asarray(x_values, dtype=np.float64).copy()
        self._y = np.asarray(y_values, dtype=np.float64).copy()
        self._source_name = str(source_name)
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self._background = np.full(self._y.shape, np.nan, dtype=np.float64)
        self._corrected = np.full(self._y.shape, np.nan, dtype=np.float64)
        self._details: dict = {}
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(35)
        self._refresh_timer.timeout.connect(self._refresh_background)

        central = QWidget(self)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        outer.addWidget(self._build_controls())

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.plot_widget = pg.PlotWidget(axisItems=look_axes())
        add_corner_copy_button(self.plot_widget)
        apply_plot_theme(self.plot_widget)
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.setLabel("left", self._y_label)
        show_grid(self.plot_widget)
        legend = self.plot_widget.addLegend(offset=(8, 8))
        self.raw_curve = self.plot_widget.plot(
            self._x,
            self._y,
            pen=pg.mkPen("#222222", width=1.2),
            connect="finite",
            name="Data",
        )
        self.background_curve = self.plot_widget.plot(
            [],
            [],
            pen=pg.mkPen("#d32f2f", width=2.2),
            connect="finite",
            name="Background",
        )

        self.corrected_plot = pg.PlotWidget(axisItems=look_axes())
        add_corner_copy_button(self.corrected_plot)
        apply_plot_theme(self.corrected_plot)
        self.corrected_plot.setLabel("bottom", self._x_label)
        self.corrected_plot.setLabel("left", "Data - background")
        show_grid(self.corrected_plot)
        self.corrected_curve = self.corrected_plot.plot(
            [],
            [],
            pen=pg.mkPen("#1976d2", width=1.8),
            connect="finite",
        )
        self.looks = [
            GraphLook(self, self.plot_widget.getPlotItem(), legend=legend, legend_usual=lambda: False),
            GraphLook(self, self.corrected_plot.getPlotItem()),
        ]
        splitter.addWidget(self.plot_widget)
        splitter.addWidget(self.corrected_plot)
        splitter.setSizes([460, 210])
        outer.addWidget(splitter, stretch=1)
        self.setCentralWidget(central)

        self.range_region = pg.LinearRegionItem(
            values=self._initial_region(),
            orientation="vertical",
            brush=pg.mkBrush(211, 47, 47, 35),
            pen=pg.mkPen("#d32f2f", width=1.6),
            movable=True,
        )
        self.range_region.setZValue(20)
        self.range_region.sigRegionChanged.connect(self._schedule_refresh)
        self.plot_widget.addItem(self.range_region)
        self.plot_widget.autoRange()
        self._refresh_background()
        self.corrected_plot.autoRange()  # (it has its curve only now)

    def _build_controls(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        title = QLabel("XPS Background")
        set_label_role(title, "title")
        layout.addWidget(title)
        source = plain_label(self._source_name)
        source.setWordWrap(True)
        set_label_role(source, "hint")
        layout.addWidget(source)
        layout.addWidget(self._build_changed_note())

        method_group = QGroupBox("Method")
        method_layout = QFormLayout(method_group)
        self.cmb_method = QComboBox()
        for key, label in XPS_BACKGROUND_METHODS:
            self.cmb_method.addItem(label, key)
        self.cmb_energy_axis = QComboBox()
        self.cmb_energy_axis.addItem("Auto from axis label", "auto")
        self.cmb_energy_axis.addItem("Kinetic energy", "kinetic")
        self.cmb_energy_axis.addItem("Binding energy", "binding")
        self.spin_edge_points = QSpinBox()
        self.spin_edge_points.setRange(1, 200)
        self.spin_edge_points.setValue(3)
        method_layout.addRow("Background", self.cmb_method)
        method_layout.addRow("Energy axis", self.cmb_energy_axis)
        method_layout.addRow("Edge average", self.spin_edge_points)
        layout.addWidget(method_group)

        shirley_group = QGroupBox("Shirley")
        shirley_layout = QFormLayout(shirley_group)
        self.spin_shirley_tolerance = QDoubleSpinBox()
        self.spin_shirley_tolerance.setRange(1e-12, 1.0)
        self.spin_shirley_tolerance.setDecimals(10)
        self.spin_shirley_tolerance.setValue(1e-5)
        self.spin_shirley_tolerance.setSingleStep(1e-5)
        self.spin_shirley_tolerance.setToolTip(
            "The iteration stops when the background changes by less than "
            "this share of its step (root mean square over the region)"
        )
        self.spin_shirley_iterations = QSpinBox()
        self.spin_shirley_iterations.setRange(1, 1000)
        self.spin_shirley_iterations.setValue(50)
        shirley_layout.addRow("Tolerance", self.spin_shirley_tolerance)
        shirley_layout.addRow("Max iterations", self.spin_shirley_iterations)
        layout.addWidget(shirley_group)

        tougaard_group = QGroupBox("Tougaard")
        tougaard_layout = QFormLayout(tougaard_group)
        self.chk_tougaard_auto_scale = QCheckBox("Scale to endpoint")
        self.chk_tougaard_auto_scale.setChecked(True)
        self.spin_tougaard_scale = QDoubleSpinBox()
        self.spin_tougaard_scale.setRange(-1.0e9, 1.0e9)
        self.spin_tougaard_scale.setDecimals(6)
        self.spin_tougaard_scale.setValue(2866.0)
        self.spin_tougaard_c = QDoubleSpinBox()
        self.spin_tougaard_c.setRange(1e-12, 1.0e9)
        self.spin_tougaard_c.setDecimals(6)
        self.spin_tougaard_c.setValue(1643.0)
        self.spin_tougaard_cd = QDoubleSpinBox()
        self.spin_tougaard_cd.setRange(0.0, 1.0e9)
        self.spin_tougaard_cd.setDecimals(6)
        self.spin_tougaard_cd.setValue(1.0)
        self.spin_tougaard_d = QDoubleSpinBox()
        self.spin_tougaard_d.setRange(0.0, 1.0e9)
        self.spin_tougaard_d.setDecimals(6)
        self.spin_tougaard_d.setValue(1.0)
        tougaard_layout.addRow(self.chk_tougaard_auto_scale)
        tougaard_layout.addRow("B", self.spin_tougaard_scale)
        tougaard_layout.addRow("C", self.spin_tougaard_c)
        tougaard_layout.addRow("C'", self.spin_tougaard_cd)
        tougaard_layout.addRow("D", self.spin_tougaard_d)
        layout.addWidget(tougaard_group)
        self.shirley_group = shirley_group
        self.tougaard_group = tougaard_group

        output_group = QGroupBox("Output")
        output_layout = QVBoxLayout(output_group)
        self.btn_save_corrected = ToolButton(
            "Subtract", "check", primary=True,
            tooltip="Subtract the background and save the result",
        )
        self.btn_save_background = ToolButton(
            "Save background", "save",
            tooltip="Save the background to the Data Browser",
        )
        output_toolbar = Toolbar()
        output_toolbar.add_end(self.btn_save_background, self.btn_save_corrected)
        output_layout.addWidget(output_toolbar)
        layout.addWidget(output_group)

        self.status_label = plain_label()
        self.status_label.setWordWrap(True)
        set_label_role(self.status_label, "hint")
        layout.addWidget(self.status_label)
        layout.addStretch()

        for spin in (
            self.spin_edge_points,
            self.spin_shirley_tolerance,
            self.spin_shirley_iterations,
            self.spin_tougaard_scale,
            self.spin_tougaard_c,
            self.spin_tougaard_cd,
            self.spin_tougaard_d,
        ):
            spin.setKeyboardTracking(False)
        self.cmb_method.currentIndexChanged.connect(self._method_changed)
        self.cmb_energy_axis.currentIndexChanged.connect(self._schedule_refresh)
        self.spin_edge_points.valueChanged.connect(self._schedule_refresh)
        self.spin_shirley_tolerance.valueChanged.connect(self._schedule_refresh)
        self.spin_shirley_iterations.valueChanged.connect(self._schedule_refresh)
        self.chk_tougaard_auto_scale.toggled.connect(self._method_changed)
        for spin in (
            self.spin_tougaard_scale,
            self.spin_tougaard_c,
            self.spin_tougaard_cd,
            self.spin_tougaard_d,
        ):
            spin.valueChanged.connect(self._schedule_refresh)
        self.btn_save_corrected.clicked.connect(self._emit_subtracted)
        self.btn_save_background.clicked.connect(self._emit_background)
        self._method_changed()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumWidth(340)
        scroll.setMaximumWidth(430)
        content.setMinimumWidth(320)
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

    def _method_changed(self, *_args) -> None:
        method = self._method()
        self.shirley_group.setEnabled(method == "shirley")
        self.tougaard_group.setEnabled(method == "tougaard")
        self.spin_tougaard_scale.setEnabled(
            method == "tougaard"
            and not bool(self.chk_tougaard_auto_scale.isChecked())
        )
        self._schedule_refresh()

    def _method(self) -> str:
        return str(self.cmb_method.currentData() or "linear")

    def _integrate_to_high_x(self) -> bool:
        mode = str(self.cmb_energy_axis.currentData() or "auto")
        if mode == "binding":
            return False
        if mode == "kinetic":
            return True
        return kinetic_by_background(self._x_label, self._x, self._y)

    def _bounds(self) -> tuple[float, float]:
        return tuple(sorted(float(value) for value in self.range_region.getRegion()))

    def _schedule_refresh(self, *_args) -> None:
        self._refresh_timer.start()

    def _refresh_background(self) -> None:
        try:
            background, details = xps_background(
                self._x,
                self._y,
                method=self._method(),
                bounds=self._bounds(),
                edge_points=int(self.spin_edge_points.value()),
                tolerance=float(self.spin_shirley_tolerance.value()),
                max_iterations=int(self.spin_shirley_iterations.value()),
                scale=float(self.spin_tougaard_scale.value()),
                c=float(self.spin_tougaard_c.value()),
                c_d=float(self.spin_tougaard_cd.value()),
                d=float(self.spin_tougaard_d.value()),
                integrate_to_high_x=self._integrate_to_high_x(),
                auto_scale=bool(self.chk_tougaard_auto_scale.isChecked()),
                ev_per_unit=ev_per_unit(self._x_label),
            )
            if not details.get("scaled", True):
                raise ValueError(
                    "Tougaard: no scale B brings this background to the other end "
                    "(untick Scale to endpoint and give B, or take another range)."
                )
        except ValueError as exc:
            # Not the background of the region before: Subtract saved it.
            self._details = {}
            self._set_savable(False)
            for curve in (self.background_curve, self.corrected_curve):
                curve.setData([], [])
            self.status_label.setText(str(exc))
            return
        self._set_savable(True)
        self._background = background
        self._corrected = self._y - background
        self._details = details
        self.background_curve.setData(self._x, self._background)
        self.corrected_curve.setData(self._x, self._corrected)
        self.status_label.setText(self._status_text(details))

    def _status_text(self, details: dict) -> str:
        method = str(details.get("method", "background")).title()
        if details.get("method") == "shirley":
            status = "converged" if details.get("converged") else "not converged"
            return f"{method}: {status} after {details.get('iterations')} iterations."
        if details.get("method") == "tougaard":
            # (On binding energies it read "lower x / KE".)
            direction = "higher x" if details.get("integrate_to_high_x") else "lower x"
            return (
                f"{method}: B={details.get('scale'):.6g}, integrating to {direction} "
                "(higher kinetic energies)."
            )
        return f"{method}: straight line through selected edge intensities."

    def _for_the_new_values(self) -> str:
        return "For its new values, open Background on it again."

    def _operation_details(self, *, output: str) -> dict:
        return {
            "operation": "xps_background_subtraction",
            **self._values_record(),
            "output": output,
            "background": dict(self._details),
            "source": "interactive_xps_background",
        }

    def _set_savable(self, on: bool) -> None:
        for button in (self.btn_save_corrected, self.btn_save_background):
            button.setEnabled(on)

    def _finish_refresh(self) -> None:
        """Compute a change made just before now: its result is saved."""
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
            self._refresh_background()

    def _emit_subtracted(self) -> None:
        self._finish_refresh()
        if not self._details:
            return
        self.result_ready.emit(
            self._x.copy(),
            self._corrected.copy(),
            "background_subtracted",
            self._operation_details(output="subtracted"),
        )

    def _emit_background(self) -> None:
        self._finish_refresh()
        if not self._details:
            return
        self.result_ready.emit(
            self._x.copy(),
            self._background.copy(),
            "background",
            self._operation_details(output="background"),
        )

    def _remove_interactive_items_for_close(self) -> None:
        self._refresh_timer.stop()
        try:
            self.range_region.blockSignals(True)
            if self.range_region in self.plot_widget.items():
                self.plot_widget.removeItem(self.range_region)
        except RuntimeError:
            pass
        try:
            self.plot_widget.clear()
            self.corrected_plot.clear()
        except RuntimeError:
            pass

    def closeEvent(self, event) -> None:
        self._remove_interactive_items_for_close()
        self.closed.emit(self)
        super().closeEvent(event)
