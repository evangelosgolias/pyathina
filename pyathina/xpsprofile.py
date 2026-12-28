from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.image_operations import ENERGY_PER_PIXEL_METADATA_NAMES
from pyathina.models import recorded_ev_in
from pyathina.theme import button_style
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.info_cursor import LogModeWatcher, from_view, log_axes, to_view
from pyathina.plot_options import shows_own_x
from pyathina.lineprofile import LineCalibrationDialog, LineProfileWindow
from pyathina.ui_features import CompactDoubleSpinBox, for_text_size, set_spin_box_width
from pyathina.qt_signals import signals_blocked


DEFAULT_XPS_ENERGY_PER_PIXEL = 0.00558659
DEFAULT_XPS_WORK_FUNCTION = 4.27
WORK_FUNCTION_METADATA_NAMES = (
    "Work Function", "Wf", "WF", "work_function", "work function",
)
XPS_TOGGLE_STYLE = button_style("toggle")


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


def _ev_in_recorded(units: Any) -> float:
    """eV in one unit of a recorded energy, voltage or energy per pixel: a
    photon energy of 1.2 keV was shown as 1.2 eV."""
    return recorded_ev_in(units) or 1.0


def _of_layer(values, layer: tuple[int, int], *, of_file: bool = False) -> Any:
    """The entry of ``layer`` (its number, and how many there are) in a list
    with one for every layer; of another list, the first. ``of_file``: of the
    images of one file, of which some are left in the stack: the entry all
    share, else None, as it is not known which image the layer is."""
    index, count = layer
    if len(values) == count or not of_file:
        return values[index if len(values) == count else 0]
    return values[0] if all(value == values[0] for value in values) else None


def _numeric_metadata_value(
    value: Any, layer: tuple[int, int] = (0, 1), *, of_file: bool = False
) -> float | None:
    if isinstance(value, dict):
        for key in ("value", "Value", "data", "Data"):
            result = _numeric_metadata_value(value.get(key), layer, of_file=of_file)
            if result is not None:
                units = value.get("units")
                if isinstance(units, (list, tuple)):  # images in eV and in keV, say
                    units = _of_layer(units, layer) if units else ""
                return result * _ev_in_recorded(units)
        return None
    if isinstance(value, np.ndarray):
        value = value.ravel().tolist()
    if isinstance(value, (list, tuple)) and value:
        return _numeric_metadata_value(_of_layer(value, layer, of_file=of_file))
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def metadata_number(
    attrs: dict[str, Any], names: tuple[str, ...], layer: tuple[int, int] = (0, 1)
) -> float | None:
    """Find a numeric value in shallow or nested metadata dictionaries, in eV
    where its unit is one of energy (keV) or voltage. Of a list with a value for
    every layer, that of ``layer`` (its number, and how many there are); of
    another, the first. Where only the metadata of the files a stack was joined
    from have it (joined by athina until 1.51), that of the layer's own file (it
    was the last file's for every layer: images of a series at 108, 110 and 112 V
    were all at 112)."""
    wanted = {name.casefold() for name in names}
    stack = [(attrs, layer, False)]
    not_sorted: list[list[dict]] = []  # of files, not known which one is the layer's
    while stack:
        current, place, of_file = stack.pop()
        if not isinstance(current, dict):
            continue
        for key, value in current.items():
            if key == "archived_source_layer_metadata":
                continue  # in the record of Rotate Axes: of the layers before it
            if str(key).casefold() in wanted:
                number = _numeric_metadata_value(value, place, of_file=of_file)
                if number is not None:
                    return number
            if isinstance(value, dict):
                stack.append((value, place, of_file))
            elif isinstance(value, list):
                records = [item for item in value if isinstance(item, dict)]
                if key not in ("source_metadata", "elmitec_image_metadata") or len(records) < 2:
                    stack.extend((item, place, of_file) for item in records)
                    continue
                own = _record_of_layer(current, value, place)
                if own is not None:
                    stack.append((*own, True))
                else:
                    not_sorted.append(records)
    # Of an average, say: what all the files say, when nothing else says it.
    for records in not_sorted:
        numbers = {metadata_number(item, names) for item in records}
        if len(numbers) == 1 and None not in numbers:
            return numbers.pop()
    return None


def _record_of_layer(attrs: dict, records: list, layer: tuple[int, int]) -> tuple[dict, tuple[int, int]] | None:
    """Of the metadata of the files (or images) a stack was joined from, those
    of ``layer``'s, and which of that file's images left in the stack it is;
    None when the stack does not say."""
    index, count = layer
    files, loaded = attrs.get("source_files") or (), attrs.get("LoadedData") or ()
    if len(files) == len(records) and len(loaded) == count:
        # By its file: as many layers can be left as there were files.
        paths = [entry[1] if isinstance(entry, (list, tuple)) and len(entry) > 1 else None for entry in loaded]
        path = paths[index]
        if path in files:
            return records[list(files).index(path)], (paths[:index].count(path), paths.count(path))
    return (records[index], (0, 1)) if len(records) == count else None


# What the start voltage and the photon energy are called, in the metadata and
# as a z axis.
START_VOLTAGE_NAMES = ("start voltage", "start_voltage", "stv", "stv(v)")
PHOTON_ENERGY_NAMES = ("photon energy", "photon_energy", "hv", "hν", "hnu")


def start_voltage_from_metadata(attrs: dict[str, Any], layer: tuple[int, int] = (0, 1)) -> float | None:
    return metadata_number(attrs, START_VOLTAGE_NAMES, layer)


def photon_energy_from_metadata(attrs: dict[str, Any], layer: tuple[int, int] = (0, 1)) -> float | None:
    return metadata_number(attrs, PHOTON_ENERGY_NAMES, layer)


def energy_per_pixel_from_metadata(
    attrs: dict[str, Any],
    low_ke_px: tuple[float, float],
    high_ke_px: tuple[float, float],
    layer: tuple[int, int] = (0, 1),
) -> float | None:
    """The energy per pixel from Low KE to High KE. An image binned or
    resampled differently along x and y has one for each
    (image_operations.energy_per_pixel_to_new_pixels)."""
    names = ENERGY_PER_PIXEL_METADATA_NAMES
    along_x, along_y = (tuple(f"{name} {axis}" for name in names) for axis in "xy")
    if metadata_number(attrs, (*names, *along_x, *along_y), layer) is None:
        return None  # as a rule; looked for once in the metadata of 500 layers
    value = metadata_number(attrs, names, layer)
    if value is not None:
        return value
    along = [metadata_number(attrs, axis_names, layer) for axis_names in (along_x, along_y)]
    step = np.subtract(high_ke_px, low_ke_px)
    if None in along or not np.any(step):
        return None
    return float(np.hypot(*(step * along)) / np.hypot(*step))


class XPSProfileWindow(LineProfileWindow):
    graph_kind = "xps"
    scale_requested = pyqtSignal()
    stitch_requested = pyqtSignal()
    energy_settings_changed = pyqtSignal()
    layer_change_requested = pyqtSignal(int)
    trace_toggled = pyqtSignal(bool)
    trace_fraction_changed = pyqtSignal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("XPS profile")
        self.spin_profile_width.setToolTip(
            "The strip's full width: this many lines, 1 px apart across the\n"
            "XPS line, are averaged (1: the line alone).\n"
            "Igor athina's iXPS Width w is Width 2w + 1 here."
        )
        self.btn_reverse_line.hide()
        # The XPS energy axis has its own scale tool.
        self.btn_scale_line.hide()
        self.btn_set_scale.setToolTip(
            "Set the energy per pixel (EPP) from the two cursors: enter the\n"
            "energy between them. STV stays at the middle of Low KE and High KE."
        )
        self._xps_scale: XPSScale | None = None
        # The start voltage and photon energy recorded for the layer shown.
        self.recorded_energies: dict[str, float] = {}
        # Of the last profile: the image's size in pixels, Low KE and High KE,
        # the energy per pixel and the markers' distance in pixels it is for.
        self.marked_pixels: tuple | None = None
        # For Stitch Layers…, where the file does not say them: of each layer,
        # whatever its number is now, and the layers as they stood.
        self.typed_start_voltages: dict[tuple, float] | None = None
        self.typed_layers: list[tuple] = []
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
        # Until the image records others, or one is typed.
        self.recorded_energies.update(
            energy_per_pixel=DEFAULT_XPS_ENERGY_PER_PIXEL, work_function=DEFAULT_XPS_WORK_FUNCTION
        )

        self.cmb_energy_mode = QComboBox()
        self.cmb_energy_mode.addItem("KE", userData="KE")
        self.cmb_energy_mode.addItem("BE", userData="BE")
        self.btn_set_xps_scale = ToolButton("XPS scale", "atom", checkable=True)
        self.btn_trace_dispersion = ToolButton(
            "Dispersion", "dispersion", checkable=True,
            tooltip="Trace dispersion plane: show a movable energy marker linked "
            "to the sampled point in the image",
        )
        self.btn_stitch = ToolButton(
            "Stitch Layers…", "stitch",
            tooltip="One wide spectrum from all layers, each at its own start voltage: "
            "the same line and energy scale on every layer, matched where they overlap",
        )
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, 0)
        self.spin_layer.setToolTip("Displayed stack layer for XPS sampling")
        set_spin_box_width(self.spin_layer, 90)
        for spin in (self.spin_stv, self.spin_hv, self.spin_wf):
            set_spin_box_width(spin, 115)
        set_spin_box_width(self.spin_epp, for_text_size(self.spin_epp, 131))  # "0.00558659 eV/px"
        self.cmb_energy_mode.setFixedWidth(72)

        energy_controls.addWidget(QLabel("hv"))
        energy_controls.addWidget(self.spin_hv)
        energy_controls.addWidget(QLabel("W<sub>f</sub>"))
        energy_controls.addWidget(self.spin_wf)
        energy_controls.addWidget(QLabel("STV"))
        energy_controls.addWidget(self.spin_stv)
        energy_controls.addWidget(QLabel("EPP"))
        energy_controls.addWidget(self.spin_epp)
        energy_controls.addStretch()
        self.xps_toolbar = Toolbar()
        self.xps_toolbar.add_group(
            self.btn_set_xps_scale, self.btn_trace_dispersion
        )
        self.xps_toolbar.add_group(
            captioned(self.cmb_energy_mode, "Axis"),
            captioned(self.spin_layer, "Layer"),
            self.btn_stitch,
        )
        panel_layout.addLayout(energy_controls)
        panel_layout.addWidget(self.xps_toolbar)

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
        self.plot_widget.addItem(self._trace_line, ignoreBounds=True)
        self._trace_log_watcher = LogModeWatcher(
            self.plot_widget.getPlotItem(), self._refresh_trace_line
        )

        self.btn_set_xps_scale.clicked.connect(self.scale_requested)
        self.btn_trace_dispersion.toggled.connect(self._trace_toggled)
        self.btn_stitch.clicked.connect(self.stitch_requested)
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
            self.btn_stitch.setEnabled(maximum > 0)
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

    def xps_settings(self) -> dict[str, float | str]:
        return {
            "start_voltage": float(self.spin_stv.value()),
            "energy_per_pixel": float(self.spin_epp.value()),
            "photon_energy": float(self.spin_hv.value()),
            "work_function": float(self.spin_wf.value()),
            "mode": str(self.cmb_energy_mode.currentData() or "KE"),
        }

    def _calibrate_clicked(self) -> None:
        if self._x.size < 2:
            self.measurement_label.setText(
                "There is no spectrum to calibrate yet: set the XPS scale and draw a line first."
            )
            return
        super()._calibrate_clicked()

    def _calibration_dialog(self, raw_dx: float) -> LineCalibrationDialog:
        dialog = LineCalibrationDialog(
            raw_dx,
            "eV",
            parent=self,
            title="Calibrate the energy per pixel",
            explanation=(
                "Enter the energy between the two cursors, the splitting of a "
                "doublet, say. The energy per pixel (EPP) is set from it; STV "
                "stays at the middle of Low KE and High KE."
            ),
            distance_label="Energy between cursors:",
        )
        dialog.edit_unit.setEnabled(False)  # the axis is in eV
        return dialog

    def _apply_distance_scale(
        self, x_scale: float, reference: float, unit: str, *, source: str
    ) -> None:
        """Calibrate sets EPP. The axis itself scaled, as a line profile's,
        multiplied the energies (a line at 98 eV read 99.9), and Save and Peak
        fitting kept those from before."""
        before = self._x
        self.spin_epp.setValue(float(self.spin_epp.value()) * float(x_scale))
        after = self._x  # sampled again with the new EPP
        if before.size > 1 and after.size == before.size:
            # The cursors and marks stay on their samples of the line.
            stretch = float(after[-1] - after[0]) / float(before[-1] - before[0])

            def place(x: float) -> float:
                return float(after[0]) + (float(x) - float(before[0])) * stretch

            self._measure_points_raw = [(place(x), y) for x, y in self._measure_points_raw]
            self._marked_measurements_raw = [
                ((place(x1), y1), (place(x2), y2), axis)
                for (x1, y1), (x2, y2), axis in self._marked_measurements_raw
            ]
            self._average_positions_raw = [place(x) for x in self._average_positions_raw]
        self._refresh_measurement_outputs()
        self.scale_status_label.setText(
            f"Energy per pixel set to {self.spin_epp.text()} from the two cursors."
        )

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
        with signals_blocked(self.btn_set_xps_scale):
            self.btn_set_xps_scale.setChecked(bool(self._scale_markers_visible))
        if self._scale_markers_visible:
            state = "primary"
            tooltip = "Commit the current Low KE and High KE marker positions"
        elif self._xps_scale is None:
            state = "plain"
            tooltip = "Set XPS scale: show movable Low KE and High KE markers"
        else:
            state = "on"
            tooltip = "XPS scale is set; click to adjust the markers"
        self.btn_set_xps_scale.set_state(state)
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
        log_x = log_axes(self.plot_widget.getPlotItem())[0]
        fraction = self._trace_fraction_for_axis_value(
            from_view(self._trace_line.value(), log_x)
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

    def _plot_option_toggled(self, _checked: bool = False) -> None:
        super()._plot_option_toggled()
        self._refresh_trace_line()

    def _refresh_trace_line(self) -> None:
        # (An energy has no place among frequencies or along the signal.)
        if not self.trace_enabled() or not shows_own_x(self.plot_widget.getPlotItem()):
            self._trace_line.hide()
            return
        if self._trace_fraction is None:
            self._trace_fraction = 0.5
        x = self._axis_value_for_trace_fraction(self._trace_fraction)
        if x is not None:  # where the view has it: on a log axis at its log10
            x = to_view(x, log_axes(self.plot_widget.getPlotItem())[0])
        if x is None or not np.isfinite(x):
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
        self.marked_pixels = None
        self._scale_markers_visible = False
        self._trace_fraction = None
        with signals_blocked(self.btn_trace_dispersion):
            self.btn_trace_dispersion.setChecked(False)
        self._trace_line.hide()
        self._update_xps_scale_status()
