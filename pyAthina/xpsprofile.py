from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyAthina.lineprofile import LineProfileWindow


DEFAULT_XPS_ENERGY_PER_PIXEL = 0.00558659
DEFAULT_XPS_WORK_FUNCTION = 4.27
XPS_TOGGLE_STYLE = (
    "QPushButton { background-color: #c62828; color: white; "
    "font-weight: bold; }"
    "QPushButton:checked { background-color: #2e7d32; color: white; "
    "font-weight: bold; }"
)


class CompactDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox display without trailing zeros."""

    def __init__(self, *args, significant_digits: int = 10, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._significant_digits = max(1, int(significant_digits))

    def textFromValue(self, value: float) -> str:
        number = float(value)
        if not np.isfinite(number):
            return str(number)
        text = f"{number:.{self._significant_digits}g}"
        if "e" in text or "E" in text:
            mantissa, exponent = text.lower().split("e", 1)
            mantissa = mantissa.rstrip("0").rstrip(".")
            sign = ""
            if exponent.startswith(("+", "-")):
                sign, exponent = exponent[0], exponent[1:]
            exponent = exponent.lstrip("0") or "0"
            return f"{mantissa}e{sign if sign == '-' else ''}{exponent}"
        return text.rstrip("0").rstrip(".") if "." in text else text


@dataclass(frozen=True)
class XPSScale:
    low_ke_xy: tuple[float, float]
    high_ke_xy: tuple[float, float]
    start_voltage: float
    energy_per_pixel: float
    photon_energy: float
    work_function: float
    mode: str = "KE"

    def normalized_mode(self) -> str:
        mode = str(self.mode).strip().upper()
        return "BE" if mode == "BE" else "KE"


def xps_kinetic_energy_axis(
    start_px: tuple[float, float],
    end_px: tuple[float, float],
    n_points: int,
    low_ke_px: tuple[float, float],
    high_ke_px: tuple[float, float],
    *,
    start_voltage: float,
    energy_per_pixel: float,
) -> np.ndarray:
    """Return the KE axis for a sampled image line.

    All coordinates are fractional pixel coordinates. The midpoint between the
    Low KE and High KE calibration markers is assigned ``start_voltage``; KE
    increases along the vector from Low KE to High KE with ``energy_per_pixel``.
    """
    count = int(n_points)
    if count <= 0:
        return np.array([], dtype=np.float64)
    low = np.asarray(low_ke_px, dtype=np.float64)
    high = np.asarray(high_ke_px, dtype=np.float64)
    direction = high - low
    length = float(np.hypot(direction[0], direction[1]))
    if length <= 1e-12:
        raise ValueError("Low KE and High KE markers must be separated.")
    if float(energy_per_pixel) <= 0.0:
        raise ValueError("EPP must be positive.")
    unit = direction / length
    midpoint = 0.5 * (low + high)
    start = np.asarray(start_px, dtype=np.float64)
    end = np.asarray(end_px, dtype=np.float64)
    xs = np.linspace(start[0], end[0], count, dtype=np.float64)
    ys = np.linspace(start[1], end[1], count, dtype=np.float64)
    samples = np.column_stack((xs, ys))
    pixel_offsets = (samples - midpoint) @ unit
    return float(start_voltage) + pixel_offsets * float(energy_per_pixel)


def xps_energy_axis(
    start_px: tuple[float, float],
    end_px: tuple[float, float],
    n_points: int,
    low_ke_px: tuple[float, float],
    high_ke_px: tuple[float, float],
    *,
    start_voltage: float,
    energy_per_pixel: float,
    photon_energy: float,
    work_function: float,
    mode: str,
) -> np.ndarray:
    kinetic = xps_kinetic_energy_axis(
        start_px,
        end_px,
        n_points,
        low_ke_px,
        high_ke_px,
        start_voltage=start_voltage,
        energy_per_pixel=energy_per_pixel,
    )
    if str(mode).strip().upper() == "BE":
        return xps_binding_energy_axis(
            kinetic,
            photon_energy=photon_energy,
            work_function=work_function,
        )
    return kinetic


def xps_binding_energy_axis(
    kinetic_energy: np.ndarray,
    *,
    photon_energy: float,
    work_function: float,
) -> np.ndarray:
    if float(photon_energy) < 0.0:
        raise ValueError("hv must be non-negative.")
    if float(work_function) < 0.0:
        raise ValueError("Wf must be non-negative.")
    return (
        float(photon_energy)
        - np.asarray(kinetic_energy, dtype=np.float64)
        - float(work_function)
    )


def xps_axis_label(mode: str) -> str:
    if str(mode).strip().upper() == "BE":
        return "Binding Energy (eV)"
    return "Kinetic Energy (eV)"


def _numeric_metadata_value(value: Any) -> float | None:
    if isinstance(value, dict):
        for key in ("value", "Value", "data", "Data"):
            result = _numeric_metadata_value(value.get(key))
            if result is not None:
                return result
        return None
    if isinstance(value, (list, tuple)) and value:
        return _numeric_metadata_value(value[0])
    if isinstance(value, np.ndarray) and value.size:
        return _numeric_metadata_value(value.flat[0])
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def metadata_number(attrs: dict[str, Any], names: tuple[str, ...]) -> float | None:
    """Find a numeric value in shallow or nested metadata dictionaries."""
    wanted = {name.casefold() for name in names}
    stack = [attrs]
    while stack:
        current = stack.pop()
        if not isinstance(current, dict):
            continue
        for key, value in current.items():
            if str(key).casefold() in wanted:
                number = _numeric_metadata_value(value)
                if number is not None:
                    return number
            if isinstance(value, dict):
                stack.append(value)
            elif isinstance(value, list):
                stack.extend(item for item in value if isinstance(item, dict))
    return None


def start_voltage_from_metadata(attrs: dict[str, Any]) -> float | None:
    return metadata_number(
        attrs,
        (
            "Start Voltage",
            "STV",
            "STV(V)",
            "start_voltage",
            "start voltage",
        ),
    )


def photon_energy_from_metadata(attrs: dict[str, Any]) -> float | None:
    return metadata_number(
        attrs,
        (
            "Photon Energy",
            "hv",
            "hnu",
            "photon_energy",
            "photon energy",
        ),
    )


class XPSProfileWindow(LineProfileWindow):
    scale_requested = pyqtSignal()
    energy_settings_changed = pyqtSignal()
    layer_change_requested = pyqtSignal(int)
    trace_toggled = pyqtSignal(bool)
    trace_fraction_changed = pyqtSignal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("XPS profile")
        self.btn_reverse_line.hide()
        self._xps_scale: XPSScale | None = None
        self._scale_markers_visible = False
        self._syncing_layer = False
        self._trace_fraction: float | None = None
        self._syncing_trace = False

        panel = QWidget(self)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(3)
        energy_controls = QHBoxLayout()
        energy_controls.setContentsMargins(0, 0, 0, 0)
        energy_controls.setSpacing(5)
        action_controls = QHBoxLayout()
        action_controls.setContentsMargins(0, 0, 0, 0)
        action_controls.setSpacing(6)

        self.spin_stv = CompactDoubleSpinBox(significant_digits=10)
        self.spin_epp = CompactDoubleSpinBox(significant_digits=10)
        self.spin_hv = CompactDoubleSpinBox(significant_digits=10)
        self.spin_wf = CompactDoubleSpinBox(significant_digits=10)
        self.spin_stv.setRange(-1_000_000.0, 1_000_000.0)
        for spin in (self.spin_hv, self.spin_wf):
            spin.setRange(0.0, 1_000_000.0)
        for spin in (self.spin_stv, self.spin_hv, self.spin_wf):
            spin.setDecimals(10)
            spin.setSingleStep(0.1)
            spin.setSuffix(" eV")
        self.spin_epp.setRange(1e-12, 1_000.0)
        self.spin_epp.setDecimals(12)
        self.spin_epp.setSingleStep(0.001)
        self.spin_epp.setValue(DEFAULT_XPS_ENERGY_PER_PIXEL)
        self.spin_epp.setSuffix(" eV/px")
        self.spin_wf.setValue(DEFAULT_XPS_WORK_FUNCTION)

        self.cmb_energy_mode = QComboBox()
        self.cmb_energy_mode.addItem("KE", userData="KE")
        self.cmb_energy_mode.addItem("BE", userData="BE")
        self.btn_set_xps_scale = QPushButton("Set XPS scale")
        self.btn_set_xps_scale.setCheckable(True)
        self.btn_trace_dispersion = QPushButton("Trace disp. plane")
        self.btn_trace_dispersion.setCheckable(True)
        self.btn_trace_dispersion.setStyleSheet(XPS_TOGGLE_STYLE)
        self.btn_trace_dispersion.setToolTip(
            "Show a movable energy marker linked to the sampled point in the image"
        )
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, 0)
        self.spin_layer.setPrefix("L: ")
        self.spin_layer.setToolTip("Displayed stack layer for XPS sampling")
        self.spin_layer.setFixedWidth(120)
        for spin in (self.spin_stv, self.spin_hv, self.spin_wf):
            spin.setFixedWidth(115)
        self.spin_epp.setFixedWidth(125)
        self.cmb_energy_mode.setFixedWidth(72)
        self.btn_set_xps_scale.setFixedWidth(130)
        self.btn_trace_dispersion.setFixedWidth(140)

        energy_controls.addWidget(QLabel("hv"))
        energy_controls.addWidget(self.spin_hv)
        energy_controls.addWidget(QLabel("W<sub>f</sub>"))
        energy_controls.addWidget(self.spin_wf)
        energy_controls.addWidget(QLabel("STV"))
        energy_controls.addWidget(self.spin_stv)
        energy_controls.addWidget(QLabel("EPP"))
        energy_controls.addWidget(self.spin_epp)
        energy_controls.addStretch()
        action_controls.addWidget(self.btn_set_xps_scale)
        action_controls.addWidget(self.btn_trace_dispersion)
        action_controls.addWidget(QLabel("Axis"))
        action_controls.addWidget(self.cmb_energy_mode)
        action_controls.addWidget(QLabel("Layer"))
        action_controls.addWidget(self.spin_layer)
        action_controls.addStretch()
        panel_layout.addLayout(energy_controls)
        panel_layout.addLayout(action_controls)

        layout = self.centralWidget().layout()
        layout.insertWidget(1, panel)

        self._trace_line = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=pg.mkPen("#d32f2f", width=2),
            hoverPen=pg.mkPen("#d32f2f", width=3),
        )
        self._trace_line.setZValue(75)
        self._trace_line.hide()
        self.plot_widget.addItem(self._trace_line)

        self.btn_set_xps_scale.clicked.connect(self.scale_requested)
        self.btn_trace_dispersion.toggled.connect(self._trace_toggled)
        self._trace_line.sigPositionChanged.connect(self._trace_line_changed)
        for widget in (
            self.spin_stv,
            self.spin_epp,
            self.spin_hv,
            self.spin_wf,
            self.cmb_energy_mode,
        ):
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(
                    self.energy_settings_changed
                )
            else:
                widget.valueChanged.connect(self.energy_settings_changed)
        self.spin_layer.valueChanged.connect(self._layer_spin_changed)
        self._update_xps_scale_status()

    def _layer_spin_changed(self, value: int) -> None:
        if self._syncing_layer:
            return
        self.layer_change_requested.emit(int(value))

    def set_layer_count(self, count: int) -> None:
        maximum = max(0, int(count) - 1)
        self._syncing_layer = True
        try:
            self.spin_layer.setRange(0, maximum)
            self.spin_layer.setEnabled(maximum > 0)
        finally:
            self._syncing_layer = False

    def set_current_layer(
        self,
        index: int,
        *,
        raw_value: float | None = None,
    ) -> None:
        self._syncing_layer = True
        try:
            clamped = max(
                self.spin_layer.minimum(),
                min(int(index), self.spin_layer.maximum()),
            )
            self.spin_layer.setValue(clamped)
            if raw_value is None:
                self.spin_layer.setSuffix("")
            else:
                self.spin_layer.setSuffix(f" ({float(raw_value):.6g})")
        finally:
            self._syncing_layer = False

    def set_defaults(
        self,
        *,
        start_voltage: float | None = None,
        photon_energy: float | None = None,
    ) -> None:
        if start_voltage is not None:
            self.spin_stv.setValue(float(start_voltage))
        if photon_energy is not None:
            self.spin_hv.setValue(float(photon_energy))

    def xps_settings(self) -> dict[str, float | str]:
        return {
            "start_voltage": float(self.spin_stv.value()),
            "energy_per_pixel": float(self.spin_epp.value()),
            "photon_energy": float(self.spin_hv.value()),
            "work_function": float(self.spin_wf.value()),
            "mode": str(self.cmb_energy_mode.currentData() or "KE"),
        }

    def set_xps_scale(self, low_ke_xy, high_ke_xy) -> XPSScale:
        self._xps_scale = self._make_xps_scale(low_ke_xy, high_ke_xy)
        self._scale_markers_visible = False
        self._update_xps_scale_status()
        return self._xps_scale

    def update_xps_scale_settings(
        self,
        low_ke_xy=None,
        high_ke_xy=None,
    ) -> XPSScale | None:
        if self._xps_scale is None:
            return None
        self._xps_scale = self._make_xps_scale(
            self._xps_scale.low_ke_xy if low_ke_xy is None else low_ke_xy,
            self._xps_scale.high_ke_xy if high_ke_xy is None else high_ke_xy,
        )
        self._update_xps_scale_status()
        return self._xps_scale

    def _make_xps_scale(self, low_ke_xy, high_ke_xy) -> XPSScale:
        settings = self.xps_settings()
        return XPSScale(
            low_ke_xy=tuple(float(value) for value in low_ke_xy),
            high_ke_xy=tuple(float(value) for value in high_ke_xy),
            start_voltage=float(settings["start_voltage"]),
            energy_per_pixel=float(settings["energy_per_pixel"]),
            photon_energy=float(settings["photon_energy"]),
            work_function=float(settings["work_function"]),
            mode=str(settings["mode"]),
        )

    def xps_scale(self) -> XPSScale | None:
        return self._xps_scale

    def set_scale_markers_visible(self, visible: bool) -> None:
        self._scale_markers_visible = bool(visible)
        self._update_xps_scale_status()

    def set_profile(self, *args, **kwargs) -> None:
        super().set_profile(*args, **kwargs)
        self._refresh_trace_line()

    def _update_xps_scale_status(self) -> None:
        self.btn_set_xps_scale.blockSignals(True)
        try:
            self.btn_set_xps_scale.setChecked(bool(self._scale_markers_visible))
        finally:
            self.btn_set_xps_scale.blockSignals(False)
        self.btn_set_xps_scale.setText("Set XPS scale")
        if self._scale_markers_visible:
            color = "#c62828"
            tooltip = "Commit the current Low KE and High KE marker positions"
        elif self._xps_scale is None:
            color = "#c62828"
            tooltip = "Show movable Low KE and High KE markers"
        else:
            color = "#2e7d32"
            tooltip = "XPS scale is set; click to adjust the markers"
        self.btn_set_xps_scale.setStyleSheet(
            f"QPushButton {{ background-color: {color}; color: white; "
            "font-weight: bold; }"
        )
        self.btn_set_xps_scale.setToolTip(tooltip)

    def trace_enabled(self) -> bool:
        return bool(self.btn_trace_dispersion.isChecked())

    def trace_fraction(self) -> float | None:
        return self._trace_fraction

    def set_trace_fraction(self, fraction: float, *, emit: bool = False) -> None:
        if not np.isfinite(float(fraction)):
            return
        self._trace_fraction = min(max(float(fraction), 0.0), 1.0)
        self._refresh_trace_line()
        if emit:
            self.trace_fraction_changed.emit(float(self._trace_fraction))

    def _trace_toggled(self, enabled: bool) -> None:
        if enabled and self._trace_fraction is None:
            self._trace_fraction = 0.5
        self._refresh_trace_line()
        self.trace_toggled.emit(bool(enabled))

    def _trace_line_changed(self) -> None:
        if self._syncing_trace or not self.trace_enabled():
            return
        fraction = self._trace_fraction_for_axis_value(
            float(self._trace_line.value())
        )
        if fraction is None:
            return
        self._trace_fraction = fraction
        self.trace_fraction_changed.emit(float(fraction))

    def _axis_value_for_trace_fraction(self, fraction: float) -> float | None:
        x_values = np.asarray(self._x, dtype=np.float64)
        finite = np.isfinite(x_values)
        if x_values.size == 0 or not np.any(finite):
            return None
        if x_values.size == 1:
            return float(x_values[0])
        positions = np.arange(x_values.size, dtype=np.float64)
        target = min(max(float(fraction), 0.0), 1.0) * (x_values.size - 1)
        valid_positions = positions[finite]
        valid_values = x_values[finite]
        if valid_values.size == 0:
            return None
        return float(np.interp(target, valid_positions, valid_values))

    def _trace_fraction_for_axis_value(self, value: float) -> float | None:
        x_values = np.asarray(self._x, dtype=np.float64)
        finite = np.isfinite(x_values)
        if x_values.size == 0 or not np.any(finite):
            return None
        valid_indices = np.flatnonzero(finite).astype(np.float64)
        valid_values = x_values[finite]
        if valid_values.size == 1:
            index = float(valid_indices[0])
        else:
            diffs = np.diff(valid_values)
            increasing = np.all(diffs >= 0.0)
            decreasing = np.all(diffs <= 0.0)
            if increasing and valid_values[-1] != valid_values[0]:
                index = float(np.interp(value, valid_values, valid_indices))
            elif decreasing and valid_values[-1] != valid_values[0]:
                index = float(
                    np.interp(value, valid_values[::-1], valid_indices[::-1])
                )
            else:
                nearest = int(np.argmin(np.abs(valid_values - float(value))))
                index = float(valid_indices[nearest])
        denominator = max(1.0, float(x_values.size - 1))
        return min(max(index / denominator, 0.0), 1.0)

    def _refresh_trace_line(self) -> None:
        if not self.trace_enabled():
            self._trace_line.hide()
            return
        if self._trace_fraction is None:
            self._trace_fraction = 0.5
        x = self._axis_value_for_trace_fraction(self._trace_fraction)
        if x is None:
            self._trace_line.hide()
            return
        self._syncing_trace = True
        try:
            self._trace_line.setPos(float(x))
            self._trace_line.show()
        finally:
            self._syncing_trace = False

    def clear_profile(self) -> None:
        super().clear_profile()
        self._xps_scale = None
        self._scale_markers_visible = False
        self._trace_fraction = None
        self.btn_trace_dispersion.blockSignals(True)
        try:
            self.btn_trace_dispersion.setChecked(False)
        finally:
            self.btn_trace_dispersion.blockSignals(False)
        self._trace_line.hide()
        self._update_xps_scale_status()
