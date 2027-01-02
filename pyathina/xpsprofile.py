from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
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

from pyathina.image_operations import (
    ENERGY_PER_PIXEL_METADATA_NAMES,
    PHOTON_ENERGY_NAMES,
    PIXEL_SHAPE_METADATA_KEY,
    START_VOLTAGE_NAMES,
    WORK_FUNCTION_METADATA_NAMES,
    number_is_missing,
)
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
# One for all images of a measurement, where only some record it.
_ONE_FOR_ALL = frozenset(
    f"{name}{axis}".casefold()
    for name in (*ENERGY_PER_PIXEL_METADATA_NAMES, *WORK_FUNCTION_METADATA_NAMES) for axis in ("", " x", " y")
)
# What an XPS profile window has where the layer shown records none.
XPS_DEFAULTS = {
    "energy_per_pixel": DEFAULT_XPS_ENERGY_PER_PIXEL, "work_function": DEFAULT_XPS_WORK_FUNCTION,
}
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

    def numbers(self) -> tuple[str, ...]:
        """Those its energies are made of."""
        return numbers_of_scale(self.normalized_mode())


def numbers_of_scale(mode: str) -> tuple[str, ...]:
    kinetic = ("start_voltage", "energy_per_pixel")
    return (*kinetic, "photon_energy", "work_function") if mode == "BE" else kinetic


def xps_kinetic_energy_axis(
    start_px: tuple[float, float],
    end_px: tuple[float, float],
    n_points: int,
    low_ke_px: tuple[float, float],
    high_ke_px: tuple[float, float],
    *,
    start_voltage: float,
    energy_per_pixel: float,
    pixel_shape: float = 1.0,
) -> np.ndarray:
    """Return the KE axis for a sampled image line.

    All coordinates are fractional pixel coordinates. The midpoint between the
    Low KE and High KE calibration markers is assigned ``start_voltage``; KE
    increases along the vector from Low KE to High KE with ``energy_per_pixel``.
    Across this vector it stays the same on the detector, where the pixels are
    ``pixel_shape`` times as wide as high (pixel_shape_from_metadata).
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
    on_detector = np.array((float(pixel_shape), 1.0))
    marked = direction * on_detector
    marked_length = float(np.hypot(marked[0], marked[1]))
    unit = on_detector * (marked / marked_length) * (length / marked_length)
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


def _number_and_unit(value) -> bool:
    return len(value) == 2 and isinstance(value[1], str) and not isinstance(value[0], str)


def _numeric_metadata_value(
    value: Any, name: str, layer: tuple[int, int] = (0, 1), *, of_file: bool = False
) -> float | None:
    """The number of ``layer`` in what is recorded under ``name``, in eV; None
    where it records none (image_operations.number_is_missing)."""
    if isinstance(value, dict):
        for key in ("value", "Value", "data", "Data"):
            result = _numeric_metadata_value(value.get(key), name, layer, of_file=of_file)
            if result is not None:
                units = value.get("units")
                if isinstance(units, (list, tuple)):  # images in eV and in keV, say
                    units = _of_layer(units, layer) if units else ""
                    if isinstance(units, (list, tuple)):  # an average of such images: the first one's, as the value
                        units = units[0] if units else ""
                return result * _ev_in_recorded(units)
        return None
    if isinstance(value, np.ndarray):
        value = value.ravel().tolist()
    if isinstance(value, (list, tuple)) and value:
        value = value[0] if _number_and_unit(value) else _of_layer(value, layer, of_file=of_file)
        averaged, inner = value, value.get("value") if isinstance(value, dict) else None
        if isinstance(inner, (list, tuple)) and not _number_and_unit(inner):
            averaged = [{**value, "value": one} for one in inner]
        if isinstance(averaged, (list, tuple)) and averaged and not _number_and_unit(averaged):
            # Of an average of images that have no mean: in different units the first one's.
            numbers = [_numeric_metadata_value(one, name) for one in averaged]
            return _common_number(numbers, name) if None in numbers else numbers[0]
        return _numeric_metadata_value(value, name)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and not number_is_missing(name, number) else None


def _common_number(numbers: list[float | None], name: str) -> float | None:
    """The number that all of some images have. Where some record none, the one
    energy per pixel or work function of the others, as for the layers of a
    stack; a photon energy or a start voltage is not known then."""
    known = [number for number in numbers if number is not None]
    if not known or not _all_the_same(known) or len(known) < len(numbers) and str(name).casefold() not in _ONE_FOR_ALL:
        return None
    return known[0]


def _all_the_same(numbers) -> bool:
    return bool(np.allclose(numbers, numbers[0], rtol=1e-9, atol=0.0))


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
                number = _numeric_metadata_value(value, str(key), place, of_file=of_file)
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
        number = _common_number([metadata_number(item, names) for item in records], names[0])
        if number is not None:
            return number
    return None


def numbers_of_layers(attrs: dict[str, Any], names: tuple[str, ...]) -> dict[str, list[float]]:
    """All numbers that the metadata have under one of ``names``, for whichever
    layer, or image of an average: of the name alone ("") and along x and y
    (energy_per_pixel_from_metadata)."""
    wanted = {f"{name}{axis}".casefold(): axis for name in names for axis in ("", " x", " y")}
    found: dict[str, list[float]] = {}

    def look(value, key: str, units=None) -> None:
        if isinstance(value, dict):
            for part in ("value", "Value", "data", "Data"):
                look(value.get(part), key, value.get("units", units))
        elif isinstance(value, (list, tuple, np.ndarray)):
            of_each = units if isinstance(units, (list, tuple)) and len(units) == len(value) else [units] * len(value)
            for one, its in zip(value, of_each):
                look(one, key, its)
        elif (number := _numeric_metadata_value({"value": value, "units": units}, key)) is not None:
            found.setdefault(wanted[key.casefold()], []).append(number)

    def search(value) -> None:
        if isinstance(value, list):
            for one in value:
                if isinstance(one, dict):
                    search(one)
        elif isinstance(value, dict):
            for key, one in value.items():
                if key != "archived_source_layer_metadata":
                    if str(key).casefold() in wanted:
                        look(one, str(key))
                    search(one)

    search(attrs)
    return found


class RecordedNumbers:
    """What the metadata of a stack record for the energy scales of its layers,
    each looked for once: at every step of the slider, the metadata of 1000
    files took half a second."""

    def __init__(self, attrs: dict[str, Any], count: int) -> None:
        self._attrs, self._count, self._found = dict(attrs), count, {}

    def are_of(self, attrs: dict[str, Any], count: int) -> bool:
        """Whether nothing was put in or taken out since."""
        return count == self._count and attrs.keys() == self._attrs.keys() and all(
            value is self._attrs[key] for key, value in attrs.items()
        )

    def anywhere(self, names: tuple[str, ...]) -> bool:
        return bool(self._all(names))

    def differ(self, names: tuple[str, ...]) -> bool:
        """Whether the layers, or the images of an average, have different ones."""
        return not all(map(_all_the_same, self._all(names).values()))

    def _all(self, names: tuple[str, ...]) -> dict[str, list[float]]:
        if names not in self._found:
            self._found[names] = numbers_of_layers(self._attrs, names)
        return self._found[names]

    def of_layers(self, names: tuple[str, ...], markers_px=None) -> dict[int, float]:
        """The number of each layer that has one other than 0, along
        ``markers_px`` where the energy per pixel is recorded for x and y apart."""
        if (names, markers_px) not in self._found:
            self._found[names, markers_px] = {
                layer: value for layer in range(self._count) if self.anywhere(names) and (
                    value := metadata_number(self._attrs, names, (layer, self._count)) if markers_px is None
                    else energy_per_pixel_from_metadata(self._attrs, *markers_px, (layer, self._count))
                )
            }
        return self._found[names, markers_px]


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


def start_voltage_from_metadata(attrs: dict[str, Any], layer: tuple[int, int] = (0, 1)) -> float | None:
    return metadata_number(attrs, START_VOLTAGE_NAMES, layer)


def photon_energy_from_metadata(attrs: dict[str, Any], layer: tuple[int, int] = (0, 1)) -> float | None:
    return metadata_number(attrs, PHOTON_ENERGY_NAMES, layer)


def pixel_shape_from_metadata(attrs: dict[str, Any], layer: tuple[int, int] = (0, 1)) -> float:
    """How many times as wide as high the image's pixels are on the detector
    (image_operations.PIXEL_SHAPE_METADATA_KEY; an image binned by athina until
    1.81.7 has only its energies per pixel along x and y)."""
    shape = _numeric_metadata_value(attrs.get(PIXEL_SHAPE_METADATA_KEY), PIXEL_SHAPE_METADATA_KEY, layer)
    if shape:
        return shape
    x = metadata_number(attrs, _along("x"), layer)
    y = metadata_number(attrs, _along("y"), layer) if x else None
    return x / y if x and y else 1.0


def _along(axis: str) -> tuple[str, ...]:
    return tuple(f"{name} {axis}" for name in ENERGY_PER_PIXEL_METADATA_NAMES)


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
    along_x, along_y = _along("x"), _along("y")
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
        self.places.hide()
        self.btn_set_scale.setToolTip(
            "Set the energy per pixel (EPP) from the two cursors: enter the\n"
            "energy between them. STV stays at the middle of Low KE and High KE."
        )
        self._xps_scale: XPSScale | None = None
        # Of the last profile: the image's size in pixels, Low KE and High KE,
        # the energy per pixel, the markers' distance in pixels it is for, the
        # steps that had moved the pixels, and whether these were square.
        self.marked_pixels: tuple | None = None
        # The steps that turned the image or moved its pixels: before its scale
        # was set, and before the last profile.
        self.scale_steps: list[str] = []
        self.moving_steps: list[str] = []
        # An energy per pixel converted with such a step, from pixels along
        # another axis: the steps that it was right after, and the number.
        self.epp_turned: tuple[list[str], float] | None = None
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
        self.energy_spins = {
            "start_voltage": self.spin_stv, "energy_per_pixel": self.spin_epp,
            "photon_energy": self.spin_hv, "work_function": self.spin_wf,
        }
        # Those of the layer shown, and which of them were typed instead:
        # these stay for every layer.
        self.layer_energies = {key: spin.value() for key, spin in self.energy_spins.items()}
        self.typed_energies: set[str] = set()
        self.epp_of_resized = False  # typed by nobody: pixels_resized
        # Saved ones that were restored, for what a layer does not record.
        self.saved_energies: dict[str, float] = {}
        # Of the layer shown: what it does not record, and what is not known
        # either, as the other layers have different ones.
        self.not_recorded: set[str] = set()
        self.not_known: set[str] = set()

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
        for key, spin in self.energy_spins.items():
            spin.valueChanged.connect(partial(self._energy_typed, key))
            spin.valueChanged.connect(self.energy_settings_changed)
        self.spin_epp.editingFinished.connect(self._epp_confirmed)  # the same number, too
        self.cmb_energy_mode.currentIndexChanged.connect(self.energy_settings_changed)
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

    def _differs_from_layer(self, key: str) -> bool:
        return key in self.not_known or not math.isclose(
            self.energy_spins[key].value(), self.layer_energies[key], rel_tol=1e-9, abs_tol=1e-9
        )

    def _energy_typed(self, key: str, _value: float) -> None:
        """A number put in by the user stays for every layer, until the one of
        the layer shown is put in again. (Not told later, by comparing it with a
        layer's: another layer can have the number typed.)"""
        if key == "energy_per_pixel":
            self.epp_of_resized = False
        if self._differs_from_layer(key):
            self.typed_energies.add(key)
        else:
            self.typed_energies.discard(key)

    def set_layer_energies(self, energies: dict[str, float], not_recorded=(), not_known=()) -> None:
        """The numbers of the layer shown now: taken but for those typed."""
        self.layer_energies.update(energies)
        self.not_recorded, self.not_known = set(not_recorded), set(not_known)
        if self.epp_of_resized and not self._differs_from_layer("energy_per_pixel"):
            self.typed_energies.discard("energy_per_pixel")
            self.epp_of_resized = False
        self._put_in({key: value for key, value in energies.items() if key not in self.typed_energies})

    def restore_energies(self, saved: dict[str, float], typed: dict[str, float]) -> None:
        """Saved numbers: those typed then are typed again, the others are for
        what a layer does not record."""
        self.saved_energies, self.typed_energies, self.epp_of_resized = dict(saved), set(typed), False
        self._put_in(typed)

    def pixels_resized(self, factor: float) -> None:
        """The image has pixels of ``factor`` times the energy now. Where it
        records another number, this one stays as one typed does, until a layer
        records it: the record need not have gone with the pixels."""
        key = "energy_per_pixel"
        self._put_in({key: self.spin_epp.value() * factor})
        if key in self.typed_energies:
            return
        if key in self.not_recorded:
            self.saved_energies[key] = self.spin_epp.value()  # for the other layers too
        else:
            self.typed_energies.add(key)
            self.epp_of_resized = True

    def _put_in(self, energies: dict[str, float]) -> None:
        for key, value in energies.items():
            with signals_blocked(self.energy_spins[key]):
                self.energy_spins[key].setValue(value)

    def xps_settings(self) -> dict[str, float | str]:
        """NaN for what the scale needs and is not known for the layer shown."""
        mode = str(self.cmb_energy_mode.currentData() or "KE")
        not_known = (self.not_known - self.typed_energies).intersection(numbers_of_scale(mode))
        return {
            **{key: math.nan if key in not_known else float(spin.value()) for key, spin in self.energy_spins.items()},
            "mode": mode,
        }

    def energies_not_known(self) -> list[str]:
        """The numbers that the energy scale needs and that are not known for
        the layer shown: it has no energies."""
        scale = self._xps_scale
        return [] if scale is None else [key for key in scale.numbers() if math.isnan(getattr(scale, key))]

    def show_no_spectrum(self, name: str, line_points) -> None:
        """The layer shown has no energies (the line below says why)."""
        self._x = self._y = np.array([], dtype=np.float64)
        self._line_points = line_points
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.clear_comparison_profile()
        self.info_label.setText(f"{name} · layer {self.spin_layer.value()} · no energies")
        self.info_label.setToolTip("")
        self.point_trace.update()
        self._refresh_trace_line()
        self._refresh_scale_hint()

    def _scale_hint(self) -> str:
        """And which numbers of the energy scale the image does not record."""
        hint, scale = super()._scale_hint(), getattr(self, "_xps_scale", None)
        if scale is None:
            return hint
        hint = f"{self.turned_hint()} {hint}".lstrip()
        layer = f" for layer {self.spin_layer.value()}" if self.spin_layer.maximum() else ""
        if unknown := self.energies_not_known():
            named = " and ".join(key.replace("_", " ") for key in unknown)
            return (
                f"No energies{layer}: no {named} is recorded for it, and those recorded differ. "
                "A number typed above holds for all layers."
            )
        used = [
            f"{key.replace('_', ' ')} ({self.energy_spins[key].text()} is used)"
            for key in scale.numbers() if key in self.not_recorded - self.typed_energies
        ]
        return f"{hint} Not recorded{layer}: {', '.join(used)}." if used else hint

    def _epp_confirmed(self) -> None:
        self.epp_turned = None
        self._refresh_scale_hint()

    def epp_recorded(self) -> bool:
        """Whether the image says the energy per pixel, along x and along y."""
        return "energy_per_pixel" not in self.typed_energies | self.not_recorded

    def epp_in_doubt(self, steps: list[str]) -> bool:
        return (
            self.epp_turned is not None
            and self.epp_turned[0] != steps
            and self.epp_turned[1] == self.spin_epp.value()
        )

    def turned_hint(self) -> str:
        """What to set again on an image that was turned, until it is done."""
        if self._xps_scale is None:
            return ""
        if self.moving_steps != self.scale_steps:
            too = ", and type the energy per pixel" if self.epp_in_doubt(self.moving_steps) else ""
            return f"The image was turned or its pixels moved. Set Low KE, High KE and the line again{too}."
        if self.epp_in_doubt(self.moving_steps):
            return "The image was turned, and its pixels are not square. Type the energy per pixel again."
        return ""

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
            f"Energy per pixel set to {self.spin_epp.text()} from the two cursors. {self.turned_hint()}".rstrip()
        )

    def set_xps_scale(self, low_ke_xy, high_ke_xy, moving_steps=()) -> XPSScale:
        """``moving_steps``: those of the image that the markers are set on."""
        self._xps_scale = self._make_xps_scale(low_ke_xy, high_ke_xy)
        self.scale_steps = list(moving_steps)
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
        self._refresh_scale_hint()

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
        self._refresh_scale_hint()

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

    def _profile_graph_apply_target_style(self, target_id: str) -> None:
        super()._profile_graph_apply_target_style(target_id)
        if target_id == "main" and hasattr(self, "_trace_line"):
            self._refresh_trace_line()  # (the curve is drawn at another place now)

    def _x_drawn(self) -> np.ndarray:
        """The x of each point of the spectrum where it is drawn."""
        return self.curve.place.on_axes(np.asarray(self._x, dtype=np.float64), 0.0)[0]

    def _axis_value_for_trace_fraction(self, fraction: float) -> float | None:
        x_values = self._x_drawn()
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
        x_values = self._x_drawn()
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
