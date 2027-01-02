"""The peak-fitting window: XPS core levels and XAS edges.

The window fits the spectrum of a 1D profile with the model of
:mod:`pyathina.peak_fit`. On the left: the energy axis (and, for XAS, the
edge-step normalization), the background (for XAS by default edge steps
through four points: pre-edge, L₃, L₂ and post-edge, the edge points on the
inflection points) and one card per component, whose
values can be typed, fixed (Fix) or dragged on the graph by the component's
handle. On the right: the data, the fit, the background and each component,
the fit range (drag its edges), the residuals and the table of positions,
widths and areas. Run fit (⌘↩) fits; ⌘Z and ⇧⌘Z step through the changes.
Quantify asks the main window for the atomic % of every open or saved fit
(:mod:`pyathina.quantify_window`); Calibrate for the shift that puts a fitted
line where it belongs (:mod:`pyathina.calibrate_dialog`), which the window
then applies as one more step of its history. The set bar under the toolbar
steps through a set of spectra (:mod:`pyathina.spectrum_sets`): Fit all
with this model fits each from the model shown, and Results of the set
shows their table.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import energy_calibration as ec
from pyathina import peak_fit as pf
from pyathina import xas_edges as xe
from pyathina.edge_steps_editor import (
    ROWS,
    EdgeStepsEditor,
    handle_names,
    label_options,
    point_handle,
)
from pyathina.export_dialogs import save_csv
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.info_cursor import LogModeWatcher, from_view, log_axes, to_view
from pyathina.kept_curve import KeepsItsCurve
from pyathina.formatting import axis_unit
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.models import ev_in
from pyathina.plain_text import plain_label
from pyathina.plot_defaults import show_grid
from pyathina.quantify import main_level
from pyathina.set_bar import SetBar, SetResultsWindow, run_over_set, set_action_button
from pyathina.settings import app_settings
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.spectrum_sets import SetSpectrum, SpectrumSet
from pyathina.theme import apply_plot_theme, set_label_role, tokens
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import (
    CompactDoubleSpinBox,
    ElidedLabel,
    FlowLayout,
    defer_call,
    for_text_size,
    menu_text,
    wrap_without_widening,
    run_dialog,
)
from pyathina.qt_signals import signals_blocked
from pyathina.window_titles import OwnTitle

AXIS_MODES = ("binding", "kinetic", "xas")
AXIS_LABELS = {
    "binding": "Binding energy (XPS)",
    "kinetic": "Kinetic energy (XPS)",
    "xas": "Photon energy (XAS)",
}
TEMPLATES_KEY = "peak_fit/templates"
ERROR_TIP = (
    f"One standard deviation. From {pf.UNEVEN_FROM} points on it takes the noise as it is at each\n"
    "point (counts scatter more on a strong line than beside it), and is never smaller\n"
    "than the usual least-squares error; with fewer points it is that one."
)
UNDO_LIMIT = 100


@dataclass
class _State:
    """What Undo brings back: the model, whether it is the last fit (and
    that fit), the axis and the normalization."""

    model: pf.FitModel
    fitted: bool
    result: pf.FitResult | None
    axis: str
    normalized: bool
    regions: dict = field(default_factory=dict)
    energy_shift: float = 0.0  # added to the measured energies
    calibration: int = 0  # the last calibration made from this window
    flat: bool = False  # normalized with a flat pre-edge level
    refused: str = ""  # why it is as measured although Normalize was asked for


@dataclass
class _SetFit:
    """What the window keeps of a spectrum of a set: its last fit (or why
    it failed) with the axis and the normalization it was made on; without
    a fit, those it was last shown with."""

    name: str
    result: pf.FitResult | None
    error: str = ""
    offset: float = 0.0  # what Calibrate added to its energies
    normalized: bool = False
    axis: str = "binding"
    regions: dict = field(default_factory=dict)
    # What calibrations had moved its dataset's axis by.
    axis_shift: float = 0.0
    # Whether its dataset holds other values than those fitted.
    changed: Callable[[], bool] | None = None
    # Whether its energies were given another scale since.
    rescaled: Callable[[], bool] | None = None
    # What stands against its normalization.
    normalizing: tuple[str, ...] = ()
    flat: bool = False  # normalized with a flat pre-edge level
    unit: str = ""  # of its energies
    refused: str = ""  # why it is as measured although Normalize was asked for

    def outdated(self) -> bool:
        return self.result is not None and (
            (self.changed is not None and self.changed()) or self.on_another_scale()
        )

    def on_another_scale(self) -> bool:
        return self.rescaled is not None and self.rescaled()

    def moved(self, delta: float) -> _SetFit:
        """The same on energies moved by ``delta``."""
        return replace(
            self,
            result=None if self.result is None else _moved_fit(self.result, delta),
            regions=_moved_regions(self.regions, delta),
        )


def _moved_fit(result: pf.FitResult, delta: float) -> pf.FitResult:
    """A fit on energies moved by ``delta``."""
    return replace(
        result,
        model=ec.shift_model(result.model, delta),
        x=np.asarray(result.x) + delta,
        evaluation=replace(result.evaluation, x=np.asarray(result.evaluation.x) + delta),
    )


def _moved_regions(regions: dict, delta: float) -> dict:
    return {key: tuple(float(value) + delta for value in region) for key, region in regions.items()}


def guess_axis_mode(x_label: str) -> str:
    """Binding energy, kinetic energy or XAS from an axis name (binding
    energy when it does not say)."""
    return ec.energy_axis_kind(x_label) or "binding"


def _named_unit(label: str) -> str:
    """The unit an axis names in brackets; "" when it names none."""
    return label[label.rfind("(") + 1 : -1].strip() if "(" in label and label.endswith(")") else ""


def _energy_unit(label: str) -> str:
    """The unit an energy axis names; eV when it names none."""
    return _named_unit(label) or "eV"


def _fmt(number, digits: int = 6) -> str:
    if number is None or not np.isfinite(number):
        return "—"
    return f"{float(number):.{digits}g}"


def _fmt_fitted(value, error) -> tuple[str, str]:
    """A value and its ±: the ± in two digits, the value with as many
    decimals. "—" when the data do not determine it, "" when it was not
    fitted."""
    if error is None:
        return _fmt(value), ""
    # (No noise, or an axis in m. One in keV has its ± below 1e-6 as well.)
    if not np.isfinite(error) or (error < 1e-6 and (error < 1e-9 * abs(value) or abs(value) < 1e-4)):
        return _fmt(value), _fmt(error, 2)
    decimals = max(0, 1 - int(f"{error:.1e}".split("e")[1]))
    return f"{value:.{decimals}f}", f"{error:.{decimals}f}"


def _fmt_error(value, error) -> str:
    """The value with its ±, if it was fitted."""
    return " ± ".join(text for text in _fmt_fitted(value, error) if text)


class _ParameterRow:
    """A parameter's name, value, Fix box and error in a card."""

    def __init__(self, layout: QGridLayout, row: int, name: str, label: str = "") -> None:
        self.name = name
        self.label = QLabel(label or pf.PARAMETER_LABELS.get(name, name))
        self.spin = CompactDoubleSpinBox(significant_digits=7)
        self.spin.setRange(-1e15, 1e15)
        self.spin.setDecimals(9)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(for_text_size(self.spin, 96))
        self.fix = QCheckBox()
        self.fix.setToolTip("Fix: keep this value in the fit")
        self.error = QLabel()
        set_label_role(self.error, "hint")
        layout.addWidget(self.label, row, 0)
        layout.addWidget(self.spin, row, 1)
        layout.addWidget(self.fix, row, 2, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.error, row, 3)

    def set_visible(self, visible: bool) -> None:
        for widget in (self.label, self.spin, self.fix, self.error):
            widget.setVisible(visible)

    def set_step(self, step: float) -> None:
        """The arrows' step, with the decimals that values of its size need
        (a height of 1e-10 A showed as 0)."""
        self.spin.setDecimals(max(9, 5 - math.floor(math.log10(step))))
        self.spin.setSingleStep(step)


class ComponentCard(QFrame):
    """The values of one component: shape, parameters, doublet, widths."""

    edited = pyqtSignal(str, str)  # uid, what changed ("value", "structure", "name")
    remove_requested = pyqtSignal(str)
    about_to_edit = pyqtSignal()

    def __init__(self, window: PeakFitWindow, component: pf.Component) -> None:
        super().__init__()
        self._window = window
        self.component = component
        self._loading = False
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("peakFitCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 5, 6, 6)
        outer.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(5)
        self.chip = QLabel()
        self.chip.setFixedSize(12, 12)
        self.edit_name = QLineEdit()
        self.edit_name.setMinimumWidth(70)
        self.cmb_shape = QComboBox()
        for key in pf.SHAPES:
            self.cmb_shape.addItem(pf.SHAPE_LABELS[key], key)
        self.chk_doublet = QCheckBox("Doublet")
        self.chk_doublet.setToolTip(
            "A spin–orbit partner: the same line at position + ΔE with Ratio "
            "times its height"
        )
        self.btn_remove = QToolButton()
        self.btn_remove.setText("✕")
        self.btn_remove.setAutoRaise(True)
        self.btn_remove.setToolTip("Remove this component")
        head.addWidget(self.chip)
        head.addWidget(self.edit_name, stretch=1)
        head.addWidget(self.cmb_shape)
        head.addWidget(self.chk_doublet)
        head.addWidget(self.btn_remove)
        outer.addLayout(head)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        header_fix = QLabel("Fix")
        header_error = QLabel("± error")
        for label in (header_fix, header_error):
            set_label_role(label, "hint")
        header_error.setToolTip(ERROR_TIP)
        grid.addWidget(header_fix, 0, 2, Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(header_error, 0, 3)
        self.rows: dict[str, _ParameterRow] = {}
        for index, name in enumerate(
            ("position", "height", "fwhm_g", "fwhm_l", "asymmetry", "splitting", "ratio"),
            start=1,
        ):
            self.rows[name] = _ParameterRow(grid, index, name)
        self.edit_partner = QLineEdit()
        self.edit_partner.setPlaceholderText("Partner name")
        self.lbl_partner = QLabel("Partner")
        grid.addWidget(self.lbl_partner, 8, 0)
        grid.addWidget(self.edit_partner, 8, 1, 1, 3)
        self.lbl_widths = QLabel("Widths")
        self.cmb_widths = QComboBox()
        self.cmb_widths.setToolTip(
            "Own widths, or the widths (and asymmetry) of another component"
        )
        grid.addWidget(self.lbl_widths, 9, 0)
        grid.addWidget(self.cmb_widths, 9, 1, 1, 3)
        grid.setColumnStretch(3, 1)
        outer.addLayout(grid)

        for name, row in self.rows.items():
            row.spin.valueChanged.connect(
                lambda value, key=name: self._value_changed(key, value)
            )
            row.fix.toggled.connect(lambda checked, key=name: self._fix_changed(key, checked))
        self.edit_name.editingFinished.connect(self._name_changed)
        self.edit_partner.editingFinished.connect(self._partner_changed)
        self.cmb_shape.currentIndexChanged.connect(self._shape_changed)
        self.chk_doublet.toggled.connect(self._doublet_changed)
        self.cmb_widths.currentIndexChanged.connect(self._widths_changed)
        self.btn_remove.clicked.connect(lambda: self.remove_requested.emit(self.component.uid))
        self.refresh()

    # -------------------------------------------------------- display
    def refresh(self) -> None:
        """Show the component's current values."""
        self._loading = True
        try:
            component = self.component
            model = self._window.model
            color = component.color or pf.COMPONENT_COLORS[0]
            self.chip.setStyleSheet(f"background: {color}; border-radius: 6px;")
            if self.edit_name.text() != component.name:
                self.edit_name.setText(component.name)
            self.cmb_shape.setCurrentIndex(max(0, self.cmb_shape.findData(component.shape)))
            self.chk_doublet.setChecked(component.doublet)
            self.edit_partner.setText(component.partner)
            used = set(component.parameter_names())
            steps = self._window.spin_steps()
            for name, row in self.rows.items():
                row.set_visible(name in used)
                row.label.setText(pf.parameter_label(component.shape, name))
                holder = pf.owner(model, component, name)
                parameter = getattr(holder, name)
                row.set_step(steps.get(name, 0.1))
                row.spin.setValue(float(parameter.value))
                shared = holder is not component
                row.spin.setEnabled(not shared)
                row.fix.setEnabled(not shared)
                row.fix.setChecked(bool(parameter.fixed))
                if shared:
                    row.error.setText(f"= {holder.name}")
                else:
                    row.error.setText(
                        "" if parameter.error is None else f"± {_fmt(parameter.error, 2)}"
                    )
            for widget in (self.lbl_partner, self.edit_partner):
                widget.setVisible(component.doublet)
            self._fill_widths()
        finally:
            self._loading = False

    def _fill_widths(self) -> None:
        component = self.component
        others = [
            c for c in self._window.model.components
            if c.uid != component.uid and not c.is_step
        ]
        # Not those that take their widths from this one: a loop.
        others = [
            c for c in others
            if not pf.takes_widths_from(self._window.model, c, component)
        ]
        visible = bool(others) and not component.is_step
        self.lbl_widths.setVisible(visible)
        self.cmb_widths.setVisible(visible)
        with signals_blocked(self.cmb_widths):
            self.cmb_widths.clear()
            self.cmb_widths.addItem("Own widths", "")
            for other in others:
                self.cmb_widths.addItem(f"As {other.name}", other.uid)
            index = self.cmb_widths.findData(component.widths_from)
            self.cmb_widths.setCurrentIndex(index if index >= 0 else 0)

    # -------------------------------------------------------- edits
    def _value_changed(self, name: str, number: float) -> None:
        if self._loading:
            return
        holder = pf.owner(self._window.model, self.component, name)
        parameter = getattr(holder, name)
        if float(parameter.value) == float(number):
            return
        self.about_to_edit.emit()
        parameter.value = float(number)
        self.edited.emit(self.component.uid, "value")

    def _fix_changed(self, name: str, checked: bool) -> None:
        if self._loading:
            return
        self.about_to_edit.emit()
        getattr(pf.owner(self._window.model, self.component, name), name).fixed = bool(checked)
        self.edited.emit(self.component.uid, "fix")

    def _name_changed(self) -> None:
        text = self.edit_name.text().strip()
        if self._loading or not text or text == self.component.name:
            return
        self.about_to_edit.emit()
        self.component.name = text
        self.edited.emit(self.component.uid, "name")

    def take_names(self) -> None:
        """Take what was typed into the name boxes, without Return too."""
        if self.edit_name.isModified():
            self._name_changed()
        if self.edit_partner.isModified():
            self._partner_changed()

    def _partner_changed(self) -> None:
        text = self.edit_partner.text().strip()
        if self._loading or text == self.component.partner:
            return
        self.about_to_edit.emit()
        self.component.partner = text
        self.edited.emit(self.component.uid, "name")

    def _shape_changed(self) -> None:
        shape = str(self.cmb_shape.currentData())
        if self._loading or shape == self.component.shape:
            return
        self.about_to_edit.emit()
        was_step = self.component.is_step
        # Those that took a width the new shape does not have keep it.
        self._window.keep_widths()
        if shape in pf.STEP_SHAPES and not was_step:
            # A step lends no widths: those that took them take them from
            # where this one took its own, as when it is removed.
            self._window.release_widths(self.component)
        self.component.shape = shape
        if self.component.is_step != was_step:
            self.component.widths_from = ""
        self.edited.emit(self.component.uid, "structure")

    def _doublet_changed(self, checked: bool) -> None:
        if self._loading:
            return
        self.about_to_edit.emit()
        self.component.doublet = bool(checked)
        if checked and not self.component.partner:
            self.component.partner = f"{self.component.name} (2)"
        default = 1.0 / self._window._ev_per_unit()  # 1 eV
        if checked and abs(self.component.splitting.value) in (1.0, default):
            # Not set yet: toward higher binding energy, as + Element… does.
            self.component.splitting.value = (
                -default if self._window.axis_mode() == "kinetic" else default
            )
        self.edited.emit(self.component.uid, "structure")

    def _widths_changed(self) -> None:
        if self._loading:
            return
        uid = str(self.cmb_widths.currentData() or "")
        if uid == self.component.widths_from:
            return
        source = self._window.model.find(uid) if uid else None
        if source is not None and (
            source is self.component
            or pf.takes_widths_from(self._window.model, source, self.component)
        ):
            self._fill_widths()  # a loop: as it was
            return
        self.about_to_edit.emit()
        self.component.widths_from = uid
        self.edited.emit(self.component.uid, "structure")


class ElementLineDialog(QDialog):
    """Pick an element and a core level: a component (a doublet for p, d
    and f levels) at its binding energy from the XPS table."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add an element line")
        layout = QFormLayout(self)
        self.edit_element = QLineEdit()
        self.edit_element.setPlaceholderText("Fe, Au, C…")
        self.cmb_orbital = QComboBox()
        self.lbl_line = QLabel()
        set_label_role(self.lbl_line, "hint")
        self.lbl_line.setWordWrap(True)
        layout.addRow("Element", self.edit_element)
        layout.addRow("Level", self.cmb_orbital)
        layout.addRow(self.lbl_line)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.edit_element.textChanged.connect(self._element_changed)
        self.cmb_orbital.currentIndexChanged.connect(self._describe)
        self._element_changed()

    def _element_changed(self) -> None:
        with signals_blocked(self.cmb_orbital):
            self.cmb_orbital.clear()
            for orbital in pf.element_orbitals(self.edit_element.text()):
                self.cmb_orbital.addItem(orbital)
            # The usual analysis level first: the strongest p, d or f doublet.
            for preferred in ("4f", "3d", "2p", "1s"):
                index = self.cmb_orbital.findText(preferred)
                if index >= 0:
                    self.cmb_orbital.setCurrentIndex(index)
                    break
        self._describe()

    def _describe(self) -> None:
        line = self.line()
        self.ok_button.setEnabled(line is not None)
        if line is None:
            self.lbl_line.setText("Type an element symbol.")
            return
        text = f"{line['name']} at {line['position']:.6g} eV"
        if line["doublet"]:
            text += (
                f", with {line['partner']} {line['splitting']:.4g} eV higher "
                f"at {line['ratio']:.3g} × the height"
            )
        self.lbl_line.setText(text + ". Starting values from the XPS table.")

    def line(self) -> dict | None:
        orbital = self.cmb_orbital.currentText()
        if not orbital:
            return None
        try:
            return pf.element_line(self.edit_element.text(), orbital)
        except ValueError:
            return None


class PeakFitWindow(KeepsItsCurve, OwnTitle, QMainWindow):
    """Fit a spectrum with peaks, steps and a background."""

    # [(x, y, name, details), …]: the fit, the background and each line.
    result_ready = pyqtSignal(object)
    closed = pyqtSignal(object)
    # A fit was run, or Undo/Redo brought back another one.
    fit_changed = pyqtSignal()
    quantify_requested = pyqtSignal()
    calibrate_requested = pyqtSignal(object)
    fit_maps_requested = pyqtSignal(object)
    # Undo or Redo moved from one calibration to another (before, after).
    calibration_stepped = pyqtSignal(int, int)

    def __init__(
        self,
        x_values,
        y_values,
        *,
        source_name: str,
        x_label: str = "Energy",
        y_label: str = "Signal",
        photon_energy: float | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(f"Peak fitting — {source_name}")
        self.fit_id = uuid4().hex  # names the fit while the window is open
        # The dataset whose energy axis the spectrum lies on (Calibrate can
        # move it), or None and why: the main window sets them.
        self.dataset_id: str | None = None
        self.dataset_note = ""
        # Tells whether its energies were given another scale since.
        self.dataset_rescaled: Callable[[], bool] | None = None
        # The photon energy of the spectrum (its metadata), for Quantify.
        self.photon_energy = (
            float(photon_energy)
            if photon_energy is not None and np.isfinite(photon_energy) and photon_energy > 0
            else None
        )
        self.resize(1240, 780)
        x = np.asarray(x_values, dtype=np.float64).reshape(-1)
        y = np.asarray(y_values, dtype=np.float64).reshape(-1)
        keep = np.isfinite(x) & np.isfinite(y)
        order = np.argsort(x[keep], kind="stable")
        self._x_measured = x[keep][order]
        self._x_raw = self._x_measured  # + the energy shift
        self._y_raw = y[keep][order]
        self._energy_shift = 0.0
        self._calibration = 0
        if self._x_raw.size < 4:
            raise ValueError("The spectrum needs at least four points to fit.")
        self._x = self._x_raw
        self._y = self._y_raw
        self.source_name = str(source_name)
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self.model = pf.FitModel(
            fit_range=(float(self._x_raw[0]), float(self._x_raw[-1])),
            x_reference=float(self._x_raw[0]),
            ev_per_unit=self._ev_per_unit(),
        )
        self.result: pf.FitResult | None = None
        self._fitted = False
        self._normalization: dict | None = None
        # Why a spectrum of a set is as measured after one that was normalized:
        # the next one is normalized again. ("" when it failed after a change
        # made here: the box that it emptied holds for all then.)
        self._refused = ""
        self._norm_regions = pf.default_normalization_regions(
            self._x_raw, self._y_raw, ev_per_unit=self._ev_per_unit()
        )
        self._norm_flat = False  # the mean of the pre-edge region, not a line
        self._axis_mode = "binding"  # what the model and the plots are set for
        self._undo: list[_State] = []
        self._redo: list[_State] = []
        self.cards: dict[str, ComponentCard] = {}
        self._line_items: list[tuple] = []
        self._evaluation: pf.Evaluation | None = None
        self._handles: dict[str, pg.TargetItem] = {}
        self._moving_handles = False
        self._handle_drag_saved = False
        # A line of + Element… not at its energy: its uid, its place, and why.
        self._placed_note: tuple[str, float, str] = ("", 0.0, "")
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(30)
        self._refresh_timer.timeout.connect(self.refresh)
        # Sets of spectra: where their spectra come from (the main window
        # sets it), the dataset of the spectrum a set shows, the last fit
        # of each spectrum, and the table of those fits.
        self.spectrum_source: Callable[[str], SetSpectrum] | None = None
        # How far calibrations have moved a dataset's energy axis (the main
        # window sets it: follow_dataset_axis), and that of the spectrum's
        # dataset when the spectrum was taken from it.
        self.dataset_axis_shift: Callable[[str], float] | None = None
        self._dataset_base = 0.0
        self.member_id: str | None = None
        self._set_fits: dict[str, _SetFit] = {}
        self._set_results_window: SetResultsWindow | None = None

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(6)
        outer.addWidget(self._build_toolbar())
        outer.addWidget(self._build_set_bar())
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_controls())
        body.addWidget(self._build_plots(), stretch=1)
        outer.addLayout(body, stretch=1)
        # Shortened to fit: the readout never widens the window.
        self.lbl_readout = ElidedLabel(" ")
        set_label_role(self.lbl_readout, "hint")
        outer.addWidget(self.lbl_readout)
        self.setCentralWidget(central)

        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.run_fit)
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo)

        mode = guess_axis_mode(self._x_label)
        self._apply_axis_mode(mode, initial=True)
        self._rebuild_cards()
        self._update_history_buttons()
        self.refresh()
        self.plot.autoRange()

    # ------------------------------------------------------------ building
    def _build_toolbar(self) -> QWidget:
        self.btn_fit = ToolButton(
            "Run fit", "run", primary=True,
            tooltip=f"Fit the free parameters to the data in the fit range  ({native_shortcut_text('Ctrl+Return')})",
        )
        self.btn_undo = ToolButton("Undo", "undo", tooltip=f"Undo the last change  ({native_shortcut_text('Ctrl+Z')})")
        self.btn_redo = ToolButton("Redo", "redo", tooltip=f"Redo  ({native_shortcut_text('Ctrl+Shift+Z')})")
        self.btn_components = ToolButton(
            "Components", "curves", checkable=True,
            tooltip="Show each component under the fit",
        )
        self.btn_components.setChecked(True)
        self.btn_components.set_state("on")
        self.btn_residuals = ToolButton(
            "Residuals", "stats", checkable=True,
            tooltip="Show the residuals (data − fit) under the graph",
        )
        self.btn_residuals.setChecked(True)
        self.btn_residuals.set_state("on")
        self.btn_quantify = ToolButton(
            "Quantify", "atom",
            tooltip="Atomic % from the areas of the lines of every open or saved fit",
        )
        self.btn_calibrate = ToolButton(
            "Calibrate", "calibrate",
            tooltip="Shift the energies so that a fitted line (or the Fermi "
            "edge) sits at its reference energy",
        )
        self.btn_fit_maps = ToolButton(
            "Fit maps", "grid",
            tooltip="Fit this model in every pixel of an energy stack: maps of "
            "the areas, their shares and the positions",
        )
        self.btn_copy_table = ToolButton(
            "Copy table", "copy", tooltip="Copy the table of components, tab separated",
        )
        self.btn_export = ToolButton(
            "Export", "export",
            tooltip="Save the curves and the table of components as CSV",
        )
        self.btn_save = ToolButton(
            "Save fit", "save",
            tooltip="Save the fit, the background and each component to the "
            "Data Browser, with how they were made",
        )
        bar = Toolbar()
        bar.add_group(self.btn_fit, self.btn_undo, self.btn_redo)
        bar.add_group(self.btn_components, self.btn_residuals)
        bar.add_group(self.btn_quantify, self.btn_calibrate, self.btn_fit_maps)
        bar.add_end(self.btn_copy_table, self.btn_export, self.btn_save)
        self.btn_fit.clicked.connect(self.run_fit)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_components.toggled.connect(self._components_toggled)
        self.btn_residuals.toggled.connect(self._residuals_toggled)
        self.btn_quantify.clicked.connect(self.quantify_requested)
        self.btn_calibrate.clicked.connect(self._calibrate_clicked)
        self.btn_fit_maps.clicked.connect(lambda: self.fit_maps_requested.emit(self))
        self.btn_copy_table.clicked.connect(self.copy_table)
        self.btn_export.clicked.connect(self._export_clicked)
        self.btn_save.clicked.connect(self.save_fit)
        return bar

    def _build_set_bar(self) -> SetBar:
        self.set_bar = SetBar(self)
        self.btn_fit_set = set_action_button(
            "Fit all with this model",
            "Fit every spectrum of the set, each from this model (its values, "
            "what is fixed, the fit range and the normalization)",
            short="Fit all",
        )
        self.btn_set_results = set_action_button(
            "Results of the set…",
            "The table of the last fit of each spectrum of the set: position, "
            "FWHM, area and area % of each line, RSE and R²",
            short="Results…",
        )
        self.set_bar.add_action(self.btn_fit_set)
        self.set_bar.add_action(self.btn_set_results)
        self.set_bar.set_changed.connect(self._set_changed)
        self.set_bar.member_changed.connect(self.show_member)
        self.btn_fit_set.clicked.connect(self.fit_set)
        self.btn_set_results.clicked.connect(self.show_set_results)
        return self.set_bar

    def _build_controls(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        self.lbl_source = wrap_without_widening(plain_label(self.source_name))
        self.lbl_source.setToolTip(self.source_name)
        set_label_role(self.lbl_source, "heading")
        layout.addWidget(self.lbl_source)
        layout.addWidget(self._build_changed_note())

        spectrum = QGroupBox("Spectrum")
        spectrum_layout = QGridLayout(spectrum)
        spectrum_layout.setContentsMargins(8, 6, 8, 8)
        self.cmb_axis = QComboBox()
        for mode in AXIS_MODES:
            self.cmb_axis.addItem(AXIS_LABELS[mode], mode)
        self.cmb_axis.setToolTip(
            "Binding energy: the axis runs from high to low, the background "
            "and the metal tails grow toward high energy. XAS: edge steps "
            "and normalization."
        )
        self.chk_normalize = QCheckBox("Normalize: edge step = 1")
        self.chk_normalize.setToolTip(
            "With edge steps: 0 at the pre-edge point and 1 at the post-edge "
            "point. Else: subtract a line through the pre-edge region (blue) "
            "and divide by the edge step at E0, from a line through the "
            "post-edge region (green); drag the regions on the graph."
        )
        self.chk_norm_flat = QCheckBox("Flat pre-edge: take its mean, not a line")
        self.chk_norm_flat.setToolTip(
            "Subtract the mean of the pre-edge region (blue) instead of a sloping line\n"
            "through it. For a short scan: a line through 2 or 3 eV is not sure enough to\n"
            "go on over the whole scan. Not for a background that falls."
        )
        self.lbl_norm = plain_label()
        self._norm_step_shown = False  # lbl_norm gives an edge step
        set_label_role(self.lbl_norm, "hint")
        self.lbl_norm.setWordWrap(True)
        spectrum_layout.addWidget(QLabel("Axis"), 0, 0)
        spectrum_layout.addWidget(self.cmb_axis, 0, 1)
        spectrum_layout.addWidget(self.chk_normalize, 1, 0, 1, 2)
        spectrum_layout.addWidget(self.chk_norm_flat, 2, 0, 1, 2)
        spectrum_layout.addWidget(self.lbl_norm, 3, 0, 1, 2)
        layout.addWidget(spectrum)

        background = QGroupBox("Background")
        background_layout = QGridLayout(background)
        background_layout.setContentsMargins(8, 6, 8, 8)
        background_layout.setHorizontalSpacing(6)
        background_layout.setVerticalSpacing(2)
        self.cmb_background = QComboBox()
        for key in pf.BACKGROUNDS:
            self.cmb_background.addItem(pf.BACKGROUND_LABELS[key], key)
        self.cmb_background.setToolTip(
            "Shirley, Linear and Constant are fitted with the peaks; Shirley "
            "(data) and Tougaard (data) come from the data and stay fixed. "
            "Edge steps (points), for XAS: steps through the pre-edge, edge "
            "and post-edge points, fixed in the fit"
        )
        background_layout.addWidget(self.cmb_background, 0, 0, 1, 4)
        self.background_rows: dict[str, _ParameterRow] = {}
        for index, name in enumerate(("offset", "slope", "shirley"), start=1):
            label = {"offset": "Offset", "slope": "Slope", "shirley": "Shirley k"}[name]
            row = _ParameterRow(background_layout, index, name, label)
            row.spin.valueChanged.connect(
                lambda number, key=name: self._background_value_changed(key, number)
            )
            row.fix.toggled.connect(
                lambda checked, key=name: self._background_fix_changed(key, checked)
            )
            self.background_rows[name] = row
        self.edge_editor = EdgeStepsEditor(edge_set_choice=True)
        self.edge_editor.set_hint("Drag the points on the graph; the steps stay fixed in the fit.")
        self.edge_editor.setVisible(False)
        background_layout.addWidget(self.edge_editor, 4, 0, 1, 4)
        self.lbl_end_points = QLabel("Edge average")
        self.spin_end_points = QSpinBox()
        self.spin_end_points.setRange(1, 200)
        self.spin_end_points.setSuffix(" points")
        self.spin_end_points.setKeyboardTracking(False)
        tip = (
            "The background starts and ends at the mean of this many points at each end\n"
            "of the fit range, as in Background…. More points: less noise, but they must\n"
            "not reach the lines."
        )
        self.spin_end_points.setToolTip(tip)
        self.lbl_end_points.setToolTip(tip)
        self.spin_end_points.valueChanged.connect(self._end_points_changed)
        background_layout.addWidget(self.lbl_end_points, 5, 0)
        background_layout.addWidget(self.spin_end_points, 5, 1)
        self.edge_editor.point_edited.connect(self.set_edge_point)
        self.edge_editor.setting_edited.connect(self._edge_setting_edited)
        self.edge_editor.find_requested.connect(self.find_inflection_points)
        background_layout.setColumnStretch(3, 1)
        layout.addWidget(background)

        components = QGroupBox("Components")
        components_layout = QVBoxLayout(components)
        components_layout.setContentsMargins(6, 6, 6, 6)
        components_layout.setSpacing(6)
        buttons = FlowLayout(spacing=4)
        self.btn_add_peak = QPushButton("+ Peak")
        peak_menu = QMenu(self.btn_add_peak)
        for shape in pf.PEAK_SHAPES:
            peak_menu.addAction(
                pf.SHAPE_LABELS[shape], lambda checked=False, s=shape: self.add_component(s)
            )
        self.btn_add_peak.setMenu(peak_menu)
        self.btn_add_peak.setToolTip("A peak where the data rise most above the model")
        self.btn_add_line = QPushButton("+ Element…")
        self.btn_add_line.setToolTip(
            "A core level from the XPS table: p, d and f levels as doublets"
        )
        self.btn_add_step = QPushButton("+ Step")
        step_menu = QMenu(self.btn_add_step)
        for shape in pf.STEP_SHAPES:
            step_menu.addAction(
                pf.SHAPE_LABELS[shape], lambda checked=False, s=shape: self.add_component(s)
            )
        self.btn_add_step.setMenu(step_menu)
        self.btn_add_step.setToolTip("An edge step (XAS) at the steepest rise")
        self.btn_templates = QPushButton("Templates")
        self.templates_menu = QMenu(self.btn_templates)
        self.templates_menu.aboutToShow.connect(self._fill_templates_menu)
        self.btn_templates.setMenu(self.templates_menu)
        for button in (self.btn_add_peak, self.btn_add_line, self.btn_add_step, self.btn_templates):
            buttons.addWidget(button)
        components_layout.addLayout(buttons)
        self.cards_layout = QVBoxLayout()
        self.cards_layout.setSpacing(6)
        components_layout.addLayout(self.cards_layout)
        self.lbl_no_components = QLabel(
            "No components yet: + Peak puts one where the data rise most."
        )
        self.lbl_no_components.setWordWrap(True)
        set_label_role(self.lbl_no_components, "hint")
        components_layout.addWidget(self.lbl_no_components)
        layout.addWidget(components)
        layout.addStretch()

        self.cmb_axis.currentIndexChanged.connect(
            lambda: self.set_axis_mode(str(self.cmb_axis.currentData()))
        )
        self.chk_normalize.toggled.connect(self.set_normalized)
        self.chk_norm_flat.toggled.connect(self.set_norm_flat)
        self.cmb_background.currentIndexChanged.connect(
            lambda: self.set_background(str(self.cmb_background.currentData()))
        )
        self.btn_add_line.clicked.connect(self._add_element_line_clicked)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        scroll.setMinimumWidth(390)
        scroll.setMaximumWidth(470)
        return scroll

    def _build_plots(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.plot = pg.PlotWidget(axisItems=look_axes())
        apply_plot_theme(self.plot)
        add_corner_copy_button(self.plot)
        show_grid(self.plot, alpha=0.2)
        self.plot.setLabel("bottom", self._x_label)
        self.plot.setLabel("left", self._y_label)
        legend = self.plot.addLegend(offset=(8, 8))
        foreground = tokens().plot_fg
        self.data_item = self.plot.plot(
            [], [], pen=None, symbol="o", symbolSize=5,
            symbolBrush=pg.mkBrush(foreground), symbolPen=None, name="Data",
        )
        self.background_item = self.plot.plot(
            [], [], pen=pg.mkPen("#8a8a8a", width=1.6, style=Qt.PenStyle.DashLine),
        )
        self.background_item.setZValue(5)
        self.fit_item = self.plot.plot([], [], pen=pg.mkPen("#d62728", width=2.2))
        self.fit_item.setZValue(10)
        self.range_region = pg.LinearRegionItem(
            values=self.model.fit_range,
            brush=pg.mkBrush(0, 0, 0, 0),
            pen=pg.mkPen("#5f6b7a", width=1.4, style=Qt.PenStyle.DashLine),
            hoverBrush=pg.mkBrush(95, 107, 122, 20),
        )
        self.range_region.setZValue(-5)
        for line in self.range_region.lines:  # its edges take a drag before the regions below
            line.setZValue(3)
        self.range_region.setToolTip("The fit range: drag its edges")
        self.plot.addItem(self.range_region)
        self.range_region.sigRegionChanged.connect(self._range_changed)
        self.range_region.sigRegionChangeFinished.connect(self._handle_released)
        self.pre_region = pg.LinearRegionItem(
            values=self._norm_regions["pre"], brush=pg.mkBrush(47, 109, 181, 35),
            pen=pg.mkPen("#2f6db5", width=1.2),
        )
        self.post_region = pg.LinearRegionItem(
            values=self._norm_regions["post"], brush=pg.mkBrush(0, 158, 115, 35),
            pen=pg.mkPen("#009e73", width=1.2),
        )
        for region in (self.pre_region, self.post_region):
            # Over the fit range, which takes in the whole spectrum at the start:
            # a drag of one of them moved the fit range instead.
            region.setZValue(-4)
            region.setVisible(False)
            region.sigRegionChangeFinished.connect(self._normalization_regions_changed)
            self.plot.addItem(region)
        self.e0_line = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("#2f6db5", width=1, style=Qt.PenStyle.DotLine),
            label="E0", labelOpts={"position": 0.95, "color": "#2f6db5"},
        )
        self.e0_line.setVisible(False)
        self.plot.addItem(self.e0_line)
        # The points of the edge-steps background.
        self._edge_handles: list[pg.TargetItem] = []
        for row, (kind, _edge) in enumerate(ROWS):
            handle = point_handle(kind, ("Pre-edge", "L₃", "L₂", "Post-edge")[row])
            handle.setVisible(False)
            handle.sigPositionChanged.connect(
                lambda item, r=row: self._edge_handle_moved(r, item)
            )
            handle.sigPositionChangeFinished.connect(self._handle_released)
            self.plot.addItem(handle)
            self._edge_handles.append(handle)

        self.residual_plot = pg.PlotWidget(axisItems=look_axes())
        apply_plot_theme(self.residual_plot)
        add_corner_copy_button(self.residual_plot)
        show_grid(self.residual_plot, alpha=0.2)
        self.residual_plot.setLabel("left", "Residual")
        self.residual_plot.setXLink(self.plot)
        self.residual_plot.addItem(
            pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen("#8a8a8a", width=1))
        )
        self.residual_item = self.residual_plot.plot(
            [], [], pen=None, symbol="o", symbolSize=4,
            symbolBrush=pg.mkBrush(foreground), symbolPen=None,
        )
        self.residual_plot.setMaximumHeight(200)
        for view in (self.plot, self.residual_plot):
            view.getAxis("left").enableAutoSIPrefix(False)
        self._log_watcher = LogModeWatcher(self.plot.getPlotItem(), self._schedule_refresh)
        self.look = GraphLook(self, self.plot.getPlotItem(), legend=legend, legend_usual=lambda: False)
        self.residual_look = GraphLook(self, self.residual_plot.getPlotItem(), shares_x=self.look)

        table_box = QWidget()
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.setSpacing(3)
        self.lbl_stats = plain_label()
        self.lbl_stats.setWordWrap(True)
        set_label_role(self.lbl_stats, "hint")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Component", "Position", "Height", "FWHM", "Area", "Area %"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table_layout.addWidget(self.lbl_stats)
        table_layout.addWidget(self.table)

        splitter.addWidget(self.plot)
        splitter.addWidget(self.residual_plot)
        splitter.addWidget(table_box)
        splitter.setSizes([430, 140, 170])
        self._plots = splitter
        self.plot.scene().sigMouseMoved.connect(self._mouse_moved)
        return splitter

    def _label_left(self) -> None:
        axis = self.plot.getAxis("left")
        before = axis.labelText
        self.plot.setLabel("left", "Normalized" if self._normalization is not None else self._y_label)
        if axis.labelText != before:  # the residual is in other units, too
            self.residual_look.forget(self.residual_look.axes["left"])

    def _show_names(self) -> None:
        """The legend (right-click): the data, the fit and its parts."""
        rows = [
            (self.data_item, "data", "Data"), (self.fit_item, "fit", "Fit"),
            (self.background_item, "background", "Background"),
        ]
        if self._evaluation is not None and self.btn_components.isChecked():
            for (curve, _fill, _label), (name, _color, _y, uid, partner) in zip(self._line_items, self._evaluation.lines):
                rows.append((curve, f"{uid} {partner}", name))
        if rows != self.look.rows:
            self.look.show_legend(rows)

    def refresh_look(self) -> None:
        """The points in the text colour of the current appearance."""
        for item in (self.data_item, self.residual_item):
            item.setSymbolBrush(pg.mkBrush(tokens().plot_fg))

    # -------------------------------------------------------------- state
    def spin_steps(self) -> dict[str, float]:
        span = float(self._x[-1] - self._x[0]) or 1.0
        height = float(np.ptp(self._y)) or 1.0
        return {
            "position": span / 400.0,
            "height": height / 100.0,
            "fwhm_g": span / 800.0,
            "fwhm_l": span / 800.0,
            "asymmetry": 0.01,
            "splitting": span / 400.0,
            "ratio": 0.01,
            "offset": height / 100.0,
            "slope": height / span / 100.0,
            "shirley": 0.001,
        }

    def axis_mode(self) -> str:
        return self._axis_mode

    def _state(self) -> _State:
        return _State(
            model=self.model.copy(),
            fitted=self._fitted,
            result=self.result,
            axis=self.axis_mode(),
            normalized=self._normalization is not None,
            regions=dict(self._norm_regions),
            energy_shift=self._energy_shift,
            calibration=self._calibration,
            flat=self._norm_flat,
            refused=self._refused,
        )

    def _snapshot(self) -> None:
        """Keep the state before a change, for Undo."""
        self._undo.append(self._state())
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._update_history_buttons()

    def _update_history_buttons(self) -> None:
        self.btn_undo.setEnabled(bool(self._undo))
        self.btn_redo.setEnabled(bool(self._redo))

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> None:
        self._take_names()  # the last change: Undo takes this one back
        if not self._undo:
            return
        self._redo.append(self._state())
        self._step_to(self._undo.pop())

    def redo(self) -> None:
        self._take_names()  # (it was taken in the middle of Redo)
        if not self._redo:
            return
        self._undo.append(self._state())
        self._step_to(self._redo.pop())

    def _step_to(self, state: _State) -> None:
        """Undo or Redo to ``state``. A calibration made from this window
        steps its datasets first (calibration_stepped), so the spectrum
        comes back on its dataset's axis as it is then."""
        if state.calibration != self._calibration:
            self.calibration_stepped.emit(self._calibration, state.calibration)
        self._restore(state)

    def _restore(self, state: _State) -> None:
        """Show a kept state: the model as it was, on the axis and the
        (normalized or measured) data it was made for."""
        shown = self._x, self._y
        if state.energy_shift != self._energy_shift:
            kept = self._set_fits.get(self.member_id)
            if kept is not None:  # its fit as well, if the model was changed since
                self._set_fits[self.member_id] = replace(
                    kept.moved(state.energy_shift - self._energy_shift),
                    axis_shift=self._dataset_axis_now(),
                )
            self._energy_shift = float(state.energy_shift)
            self._x_raw = self._x_measured + self._energy_shift
            self._x = self._x_raw
        self._calibration = state.calibration
        self.model = state.model.copy()
        self.model.ev_per_unit = self._ev_per_unit()  # another spectrum may be in keV
        self._fitted = state.fitted
        self.result = state.result
        self._norm_regions = dict(state.regions) or self._norm_regions
        self._norm_flat = state.flat
        self._show_axis_mode(state.axis)
        for region, key in ((self.pre_region, "pre"), (self.post_region, "post")):
            with signals_blocked(region):
                region.setRegion(self._norm_regions[key])
        wanted = state.normalized or bool(state.refused)
        self._refused = self._normalize_data(wanted and state.axis == "xas") or ""
        with signals_blocked(self.chk_normalize):
            self.chk_normalize.setChecked(self._normalization is not None)
        self.lbl_norm.setText(self._refused)
        self._update_normalization_widgets()
        self._label_left()
        self._sync_model_widgets()
        self._rebuild_cards()
        self._update_history_buttons()
        self.refresh()
        if not (np.array_equal(shown[0], self._x) and np.array_equal(shown[1], self._y)):
            self.plot.autoRange()  # other energies or another unit: the graph was left empty
        self._keep_member_fit()
        self.fit_changed.emit()

    # -------------------------------------------------------- calibration
    def energy_shift(self) -> float:
        """What was added to the measured energies (Calibrate)."""
        return self._energy_shift

    def spectrum_offset(self) -> float:
        """What to add to the energies of the spectrum's dataset, its axis
        as it is now, to be on this spectrum's: the shift less what
        calibrations have moved the dataset's axis since the spectrum was
        taken from it. (Each window takes its shift back with its own
        Undo; the dataset's axis goes back with the window or the profile
        it was moved from, in any order.)"""
        return self._energy_shift - (self._dataset_axis_now() - self._dataset_base)

    def follow_dataset_axis(self, axis_shift: Callable[[str], float]) -> None:
        """``axis_shift(dataset_id)``: how far calibrations have moved the
        energy axis of a dataset (eV). The spectrum shown was taken from
        its dataset's axis as it is now."""
        self.dataset_axis_shift = axis_shift
        self._dataset_base = self._dataset_axis_now()

    def on_another_scale(self) -> bool:
        """Whether the dataset's energies are no longer those of the spectrum
        shown (what Calibrate moved them by does not count)."""
        return self.dataset_rescaled is not None and self.dataset_rescaled()

    def on_the_energies_of(self, other: PeakFitWindow) -> bool:
        """Whether both spectra of one dataset are on the same energies: those
        it has now, or those it had (but for what Calibrate moved it by)."""
        if not self.on_another_scale() and not other.on_another_scale():
            return True
        own, others = (window._x_measured - window._dataset_base for window in (self, other))
        return own.shape == others.shape and np.allclose(own, others, rtol=1e-9, atol=1e-6 * float(np.ptp(own)))

    def _dataset_axis_now(self) -> float:
        return self._axis_shift_of(self.dataset_id)

    def _axis_shift_of(self, dataset_id: str | None) -> float:
        if self.dataset_axis_shift is None or not dataset_id:
            return 0.0
        return float(self.dataset_axis_shift(dataset_id))

    def shift_energies(self, delta: float, *, calibration: int | None = None) -> None:
        """Move the spectrum's energies by ``delta`` (eV), the model, the
        last fit and the regions with them: one step, which Undo takes
        back. ``calibration`` numbers the calibration made from this
        window (Undo and Redo then report it: calibration_stepped)."""
        delta = float(delta)
        if not np.isfinite(delta) or delta == 0.0:
            return
        state = self._state()
        self._snapshot()
        state.model = ec.shift_model(state.model, delta)
        if state.result is not None:
            state.result = _moved_fit(state.result, delta)
        state.regions = _moved_regions(state.regions, delta)
        state.energy_shift = self._energy_shift + delta
        if calibration is not None:
            state.calibration = int(calibration)
        self._restore(state)
        self.plot.autoRange()
        self.fit_changed.emit()

    def _calibrate_clicked(self) -> None:
        self._take_names()  # the dialog offers the lines, and their references, by name
        self.calibrate_requested.emit(self)

    def fermi_edge(self) -> ec.FermiEdge:
        """The Fermi edge of the data in the fit range (binding or kinetic
        energy); ValueError when it cannot be fitted."""
        if self.axis_mode() == "xas":
            raise ValueError("The Fermi edge needs an XPS spectrum.")
        binding = self.axis_mode() == "binding"
        # Only guessed, from "Energy (eV)" or "E − E_F": the data say it.
        sure = not binding or ec.energy_axis_kind(self._x_label) is not None
        return ec.fermi_edge(
            self._x, self._y_raw,
            binding_energy=binding and (sure or not ec.from_fermi_level(self._x_label)),
            sure=sure,
            fit_range=self.range_region.getRegion(),
        )

    def map_model(self) -> pf.FitModel | None:
        """The model to fit in every pixel: the window's, on the fit range
        shown; None before a fit. It starts the pixels, which are not
        normalized, in the unit the spectrum was measured in."""
        if self.result is None or not self.model.components:
            return None
        self._take_typed()
        model = self.model.copy()
        model.fit_range = tuple(sorted(float(v) for v in self.range_region.getRegion()))
        if self._normalization is not None:
            # measured = step · normalized + the pre-edge line (or level)
            step = float(self._normalization["edge_step"])
            slope, level = self._normalization.get(
                "pre_line", (0.0, self._normalization.get("pre_level", 0.0))
            )
            for component in model.components:
                component.height.value *= step
            if model.background in ("constant", "none"):
                # The pre-edge line the normalization took off goes back as
                # a line: a level alone (or nothing) could not hold it, and
                # the areas took the difference (+80 % with None).
                if model.background == "none":
                    model.offset.value = 0.0
                model.slope.value = 0.0
                model.background = "linear"
            left = pf._x_left(model, self._x)
            model.offset.value = step * model.offset.value + level + slope * left
            model.slope.value = step * model.slope.value + slope
            # Never held: the pre-edge line of each pixel is another one.
            model.offset.fixed = model.slope.fixed = False
        return model

    def line_positions(self) -> list[tuple[str, float, float | None]]:
        """(name, position, error) of each fitted peak (not the steps);
        none before a fit, or when the model was changed since."""
        if not self._fitted:
            return []
        return [
            (component.name, float(component.position.value), component.position.error)
            for component in self.model.components
            if not component.is_step
        ]

    def line_levels(self) -> list[tuple[str, str] | None]:
        """The element and core level of each of :meth:`line_positions`."""
        return [main_level(c) for c in self.model.components if not c.is_step] if self._fitted else []

    def _sync_model_widgets(self) -> None:
        """Show the model's background and fit range."""
        with signals_blocked(self.cmb_background, self.range_region):
            self.cmb_background.setCurrentIndex(
                max(0, self.cmb_background.findData(self.model.background))
            )
            if self.model.fit_range is not None:
                self.range_region.setRegion(self.model.fit_range)
        self._refresh_background_rows()

    def _model_edited(self) -> None:
        """A value changed by hand: the errors belong to the last fit."""
        self._fitted = False
        self._clear_errors()
        self._schedule_refresh()

    def _clear_errors(self) -> None:
        for component in self.model.components:
            for name in ("position", "height", "fwhm_g", "fwhm_l", "asymmetry", "splitting", "ratio"):
                getattr(component, name).error = getattr(component, name).even_error = None
            component.partner_error = None
        for name in ("offset", "slope", "shirley"):
            getattr(self.model, name).error = getattr(self.model, name).even_error = None

    def _schedule_refresh(self) -> None:
        self._refresh_timer.start()

    # --------------------------------------------------------- axis, data
    def set_axis_mode(self, mode: str) -> None:
        if mode not in AXIS_MODES:
            return
        if mode == self._axis_mode:
            self._show_axis_mode(mode)
            return
        self._snapshot()
        if (mode == "kinetic") != (self._axis_mode == "kinetic"):
            # A partner lies ΔE toward higher binding (and photon) energy,
            # which on a kinetic axis is the other way: it was left on the
            # wrong side of its line. (Also of one whose Doublet is off for now:
            # its ΔE is the one that comes back with the tick.)
            for component in self.model.components:
                component.splitting.value = -float(component.splitting.value)
            for card in self.cards.values():
                card.refresh()
        self._apply_axis_mode(mode)
        self._model_edited()
        self.fit_changed.emit()  # Quantify lists no fit of an XAS spectrum

    def _show_axis_mode(self, mode: str) -> None:
        """The Axis box, the axis direction and the XAS controls for
        ``mode`` (the model is left alone)."""
        self._axis_mode = mode
        if mode != "xas":
            self._refused = ""
        if self.cmb_axis.currentData() != mode:
            with signals_blocked(self.cmb_axis):
                self.cmb_axis.setCurrentIndex(max(0, self.cmb_axis.findData(mode)))
        self.look.turn_x(mode == "binding")
        xas = mode == "xas"
        self.chk_normalize.setVisible(xas)
        self.lbl_norm.setVisible(xas)
        self.btn_add_step.setVisible(xas)

    def _apply_axis_mode(self, mode: str, *, initial: bool = False) -> None:
        self.model.binding_energy = mode == "binding"
        self._show_axis_mode(mode)
        xas = mode == "xas"
        if not xas and self.chk_normalize.isChecked():
            with signals_blocked(self.chk_normalize):
                self.chk_normalize.setChecked(False)
            self._apply_normalization(False)
        if initial or not self.model.components:
            self.model.background = "edge_steps" if xas else "shirley"
            self._initialize_background()
            self._sync_model_widgets()
        self._update_normalization_widgets()

    def energy_unit(self) -> str:
        """The energy axis's unit, from its name ("Photon energy (keV)");
        eV when it names none."""
        return _energy_unit(self._x_label)

    def _ev_per_unit(self) -> float:
        """eV in one unit of the energy axis: 1000 in keV, 0.001 in meV (the
        edges guessed are in eV)."""
        return ev_in(self.energy_unit()) or 1.0

    def _initialize_background(
        self, model: pf.FitModel | None = None, *, keep_fixed: bool = False
    ) -> None:
        """Starting values of the background from the data; with
        ``keep_fixed`` those the user fixed stay as they are."""
        model = self.model if model is None else model
        fixed = {
            name: getattr(model, name).value
            for name in ("offset", "slope", "shirley")
            if keep_fixed and getattr(model, name).fixed
        }
        if self.axis_mode() == "xas":
            before = self._normalizing_points(model)
            pf.initialize_edge_background(model, self._x, self._y, ev_per_unit=self._ev_per_unit())
            if model is self.model and self._normalizing_points(model) != before:
                # Points found again: normalized by them.
                self._renormalize_by_points()
        else:
            pf.initialize_background(model, self._x, self._y)
        for name, number in fixed.items():
            getattr(model, name).value = number

    @staticmethod
    def _normalizing_points(model: pf.FitModel) -> tuple | None:
        steps = model.edge_steps
        return None if steps is None else (steps.pre, steps.post, steps.average)

    def _wants_normalized(self) -> bool:
        return self._normalization is not None or bool(self._refused)

    def set_normalized(self, on: bool) -> None:
        on = bool(on) and self.axis_mode() == "xas"
        if self.chk_normalize.isChecked() != on:
            with signals_blocked(self.chk_normalize):
                self.chk_normalize.setChecked(on)
        if on == (self._normalization is not None):
            if self._refused:  # no longer asked for
                self._refused = ""
                self._update_normalization_widgets()
            return
        self._snapshot()
        self._apply_normalization(on)

    def _normalize_data(self, on: bool) -> str | None:
        """The data to fit: normalized (edge step = 1) or as measured. The
        reason when normalizing fails (the data stay as measured)."""
        self._normalization = None
        self._y = self._y_raw
        if not on:
            return None
        try:
            normalized, details = self._normalized(self._x_raw, self._y_raw)
        except ValueError as exc:
            return str(exc)
        self._normalization = details
        self._y = normalized
        return None

    def _normalized(self, x, y) -> tuple[np.ndarray, dict]:
        """``y`` normalized (edge step = 1) by the edge-step points or the
        pre- and post-edge regions of the window; ValueError when it
        cannot be."""
        if self.model.background == "edge_steps":
            steps = self.model.edge_steps
            if steps is None:
                raise ValueError("Place the edge-step points first.")
            return xe.normalize_by_points(x, y, steps)
        return pf.normalize_xas(
            x, y, pre=self._norm_regions["pre"], post=self._norm_regions["post"], flat=self._norm_flat
        )

    def _apply_normalization(self, on: bool, *, keep_fixed: bool = False) -> None:
        """Normalize (or not) and scale the components' heights along, so
        the model stays on the data; ``keep_fixed``: the background's fixed
        values stay as they are (normalized as before)."""
        # Heights in the units shown: × the old edge step (the data as
        # measured) ÷ the new one, with its sign (a falling edge flips).
        old = self._normalization
        error = self._normalize_data(on)
        self._refused = ""
        if error:
            with signals_blocked(self.chk_normalize):
                self.chk_normalize.setChecked(False)
        old_step = float(old["edge_step"]) if old is not None else 1.0
        new_step = (
            float(self._normalization["edge_step"])
            if self._normalization is not None else 1.0
        )
        scale = old_step / new_step if new_step and np.isfinite(new_step) else 1.0
        for component in self.model.components:
            component.height.value *= scale
        self._initialize_background(keep_fixed=keep_fixed)
        self._fitted = False
        self._clear_errors()
        self._sync_model_widgets()
        for card in self.cards.values():
            card.refresh()
        self._update_normalization_widgets()
        if error:
            self.lbl_norm.setText(error)
        self._label_left()
        self.refresh()
        self.plot.autoRange()

    def _normalization_regions_changed(self) -> None:
        self._snapshot()
        self._norm_regions = {
            "pre": tuple(sorted(self.pre_region.getRegion())),
            "post": tuple(sorted(self.post_region.getRegion())),
        }
        if self._normalization is not None:
            self._apply_normalization(True, keep_fixed=True)
        else:
            self._check_refusal()

    def set_norm_flat(self, on: bool) -> None:
        """The pre-edge level flat (the mean of its region), or a line."""
        if bool(on) == self._norm_flat:
            return
        self._snapshot()
        self._norm_flat = bool(on)
        if self._normalization is not None:
            self._apply_normalization(True, keep_fixed=True)
        else:
            self._check_refusal()

    def _check_refusal(self) -> None:
        """The points or regions were changed with the spectrum as measured:
        the reason under the box may be gone. One that is as measured only for
        that reason is normalized then, like the spectrum before it."""
        self.lbl_norm.setText("")
        if self._refused:
            try:
                self._normalized(self._x_raw, self._y_raw)
            except ValueError as exc:
                self._refused = str(exc)
            else:
                with signals_blocked(self.chk_normalize):
                    self.chk_normalize.setChecked(True)
                self._apply_normalization(True, keep_fixed=True)
        self._update_normalization_widgets()

    def _update_normalization_widgets(self) -> None:
        on = self._normalization is not None
        xas = self.axis_mode() == "xas"
        points = self.model.background == "edge_steps"
        for region in (self.pre_region, self.post_region):
            region.setVisible(xas and self.chk_normalize.isChecked() and not points)
        self.chk_norm_flat.setVisible(xas and self.chk_normalize.isChecked() and not points)
        with signals_blocked(self.chk_norm_flat):
            self.chk_norm_flat.setChecked(self._norm_flat)
        self.e0_line.setVisible(on and self._normalization.get("method") != "points")
        if on and self._normalization.get("method") == "points":
            self.lbl_norm.setText(
                f"Edge step {self._edge_step_text()}: 0 at the "
                "pre-edge point, 1 at the post-edge point."
            )
        elif on:
            self.e0_line.setValue(self._normalization["e0"])
            self.lbl_norm.setText(
                f"E0 {self._normalization['e0']:.6g}, edge step "
                f"{self._edge_step_text()}. Drag the pre-edge "
                "(blue) and post-edge (green) regions."
            )
        elif xas and self._refused:
            self.lbl_norm.setText(self._refused)
        elif xas and (self._norm_step_shown or not self.lbl_norm.text()):
            self.lbl_norm.setText("Off: the fit uses the spectrum as measured.")
        if on or xas:  # (hidden on another axis, it still gives the old one)
            self._norm_step_shown = on or bool(self._refused)
        said = self._normalization.get("remarks", []) if on else []
        if said:
            self.lbl_norm.setText(" ".join([*said, self.lbl_norm.text()]))
        set_label_role(self.lbl_norm, "warning" if said else "hint")

    def _edge_step_text(self) -> str:
        """The edge step of the normalization with its error."""
        step, error = self._normalization["edge_step"], self._normalization.get("edge_step_error", 0.0)
        return f"{step:.4g}" + (f" ± {error:.2g}" if error > 0 else "")

    # ---------------------------------------------------------- background
    def set_background(self, kind: str) -> None:
        if kind not in pf.BACKGROUNDS or kind == self.model.background:
            return
        self._snapshot()
        self.model.background = kind
        self._initialize_background()
        if self._normalization is not None:
            # By the points with edge steps, else by the regions.
            self._apply_normalization(True)
        else:
            self._check_refusal()
        self._sync_model_widgets()
        self._update_normalization_widgets()
        self._model_edited()

    def _refresh_background_rows(self) -> None:
        used = pf.BACKGROUND_PARAMETERS.get(self.model.background, ())
        steps = self.spin_steps()
        for name, row in self.background_rows.items():
            parameter = getattr(self.model, name)
            row.set_visible(name in used)
            with signals_blocked(row.spin, row.fix):
                row.set_step(steps[name])
                row.spin.setValue(float(parameter.value))
                row.fix.setChecked(bool(parameter.fixed))
            row.error.setText("" if parameter.error is None else f"± {_fmt(parameter.error, 2)}")
        from_data = self.model.background in pf.DATA_BACKGROUNDS
        for widget in (self.lbl_end_points, self.spin_end_points):
            widget.setVisible(from_data)
        with signals_blocked(self.spin_end_points):
            self.spin_end_points.setValue(int(self.model.end_points))
        self._refresh_edge_editor()

    def _refresh_edge_editor(self) -> None:
        shown = self.model.background == "edge_steps"
        self.edge_editor.setVisible(shown)
        steps = self.model.edge_steps
        if not shown:
            return
        if steps is None:
            self.edge_editor.set_notes([])
            self.edge_editor.set_hint(
                "No edges found: choose the edges above, or widen the fit range."
            )
            return
        self.edge_editor.set_steps(steps, x_step=xe.median_step(self._x))
        levels = steps.levels
        level_notes = ["", ""]
        if levels is not None:
            # Rounding left over from the normalization shows as 0.
            tiny = 1e-9 * abs(float(levels[1]) - float(levels[0]))
            level_notes = [
                f"level {_fmt(0.0 if abs(level) <= tiny else level, 5)}" for level in levels
            ]
        self.edge_editor.set_notes(
            [level_notes[0], *(["step centre"] * len(steps.edges)), level_notes[1]]
        )
        self.edge_editor.set_hint("Drag the points on the graph; the steps stay fixed in the fit.")

    # --------------------------------------------------------- edge steps
    def _edge_rows(self) -> list[int]:
        steps = self.model.edge_steps
        if steps is None:
            return []
        return [0, 1, 3] if len(steps.edges) == 1 else [0, 1, 2, 3]

    def set_edge_point(self, index: int, value: float) -> None:
        """Move point ``index`` of the edge steps (0 the pre-edge point, then
        the edges, last the post-edge point), kept between its neighbours."""
        if self.model.edge_steps is None:
            return
        if not self._handle_drag_saved:
            self._snapshot()
        self._move_edge_point(index, value)

    def _move_edge_point(self, index: int, value: float) -> None:
        steps = self.model.edge_steps
        points = steps.points()
        if not 0 <= index < len(points):
            return
        gap = xe.median_step(self._x) / 2.0
        low = float(self._x[0]) if index == 0 else points[index - 1] + gap
        high = float(self._x[-1]) if index == len(points) - 1 else points[index + 1] - gap
        value = float(min(max(float(value), low), high))
        if value == points[index]:
            self._schedule_refresh()  # its handle and its box go back to it
            return
        points[index] = value
        steps.pre, steps.post = points[0], points[-1]
        steps.edges = tuple(points[1:-1])
        steps.by_hand = True
        if index in (0, len(points) - 1):
            self._renormalize_by_points()
        self._model_edited()

    def _edge_handle_moved(self, row: int, handle) -> None:
        if self._moving_handles:
            return
        rows = self._edge_rows()
        if row not in rows:
            return
        if not self._handle_drag_saved:
            self._snapshot()
            self._handle_drag_saved = True
        log_x, _log_y = log_axes(self.plot.getPlotItem())
        self._move_edge_point(rows.index(row), from_view(handle.pos().x(), log_x))

    def _edge_setting_edited(self, name: str, value) -> None:
        steps = self.model.edge_steps
        if name == "edge_set":
            if steps is not None and steps.edge_set == value:
                return
            work = self.model.copy()
            try:
                pf.initialize_edge_steps(
                    work, self._x, self._y, edge_set=str(value), ev_per_unit=self._ev_per_unit()
                )
            except ValueError as exc:
                self.lbl_stats.setText(str(exc))
                self._refresh_edge_editor()
                return
            self._snapshot()
            self.model.edge_steps = work.edge_steps
            self._renormalize_by_points()
            self._model_edited()
            self._refresh_edge_editor()
            return
        if steps is None or getattr(steps, name) == value:
            return
        self._snapshot()
        setattr(steps, name, value)
        if name == "average":
            self._renormalize_by_points()
        self._model_edited()

    def find_inflection_points(self) -> None:
        """The edge points on the inflection points of the rising edges
        between the pre- and post-edge points (found anew when there are
        none yet)."""
        steps = self.model.edge_steps
        if steps is None:
            self._edge_setting_edited("edge_set", str(self.edge_editor.cmb_edge_set.currentData()))
            return
        try:
            edges = xe.inflection_edges(self._x, self._y, steps)
        except ValueError as exc:
            self.lbl_stats.setText(str(exc))
            return
        if edges == steps.edges:
            return  # they lie there already: nothing for Undo
        self._snapshot()
        steps.edges = edges
        self._model_edited()

    def _renormalize_by_points(self) -> None:
        """Normalize again after the pre- or post-edge point (or the
        averaging) moved; the components keep their place on the data."""
        old = self._normalization
        if old is None:
            self._check_refusal()
            return
        if old.get("method") != "points":
            return
        error = self._normalize_data(True)
        if error or self._normalization is None:
            self._normalization = old
            self._y = (self._y_raw - old["pre_level"]) / old["edge_step"]
            self.lbl_norm.setText(error or "")
            return
        scale = float(old["edge_step"]) / float(self._normalization["edge_step"])
        for component in self.model.components:
            component.height.value *= scale
        for card in self.cards.values():
            card.refresh()
        self._update_normalization_widgets()

    def _background_value_changed(self, name: str, number: float) -> None:
        parameter = getattr(self.model, name)
        if float(parameter.value) == float(number):
            return
        self._snapshot()
        parameter.value = float(number)
        self._model_edited()

    def _end_points_changed(self, count: int) -> None:
        if int(count) == self.model.end_points:
            return
        self._snapshot()
        self.model.end_points = int(count)
        self._model_edited()

    def _background_fix_changed(self, name: str, checked: bool) -> None:
        self._snapshot()
        getattr(self.model, name).fixed = bool(checked)
        self._model_edited()

    # --------------------------------------------------------- components
    def add_component(self, shape: str = "voigt") -> pf.Component | None:
        try:
            component = pf.suggest_component(self.model, self._x, self._y, shape=shape)
        except ValueError as exc:
            self.lbl_stats.setText(str(exc))
            return None
        self._snapshot()
        first = not self.model.components
        self.model.components.append(component)
        if first:
            self._initialize_background(keep_fixed=True)
            self._sync_model_widgets()
        self._rebuild_cards()
        self._model_edited()
        return component

    def add_element_line(self, symbol: str, orbital: str) -> pf.Component | None:
        line = pf.element_line(symbol, orbital)
        # The table is in eV: on a keV axis the partner was 13.1 keV away.
        per_unit = self._ev_per_unit()
        position = float(line["position"]) / per_unit
        component = self._component_at(position, name=line["name"])
        if component is None:
            return None
        placed = float(component.position.value)
        if self.axis_mode() == "binding" and placed != position:
            # It may be another element's peak: said under the graph.
            unit = self.energy_unit()
            self._placed_note = (component.uid, placed, (
                f"{line['name']} is at {position:.6g} {unit} in the XPS table, outside the "
                f"fit range: put on the tallest peak instead, at {placed:.6g} {unit}. "
            ))
        if line["doublet"]:
            # The partner lies at a higher binding (and photon) energy, so at
            # a lower kinetic energy.
            direction = -1.0 if self.axis_mode() == "kinetic" else 1.0
            component.doublet = True
            component.partner = line["partner"]
            # Free where it depends on the chemical state (3d metals' 2p).
            component.splitting = pf.Parameter(
                direction * float(line["splitting"]) / per_unit, bool(line.get("splitting_fixed", True))
            )
            component.ratio = pf.Parameter(float(line["ratio"]), True)
        self._rebuild_cards()
        self._model_edited()
        return component

    def _component_at(self, position: float, *, name: str) -> pf.Component | None:
        """A Voigt at ``position`` (when inside the fit range; else where the
        data rise most), as tall as the data above the model there."""
        try:
            component = pf.suggest_component(self.model, self._x, self._y)
        except ValueError as exc:
            self.lbl_stats.setText(str(exc))
            return None
        low, high = sorted(self.model.fit_range or (self._x[0], self._x[-1]))
        if (
            self.axis_mode() == "binding"
            and low <= position <= high
        ):
            current = self._model_at(position) if self.model.components else None
            data = float(np.interp(position, self._x, self._y))
            base = current if current is not None else float(
                np.interp(position, self._x, self._baseline_guess())
            )
            component.position.value = float(position)
            component.height.value = max(data - base, float(np.ptp(self._y)) / 20.0)
        component.name = name
        self._snapshot()
        first = not self.model.components
        self.model.components.append(component)
        if first:
            self._initialize_background(keep_fixed=True)
            self._sync_model_widgets()
        return component

    def _model_at(self, position: float) -> float | None:
        """The model (with its background) at ``position``, worked out over
        the fit range as drawn: the Shirley and data backgrounds need it
        all."""
        x_fit, y_fit = pf.in_range(self.model, self._x, self._y)
        if x_fit.size < 2:
            return None
        fixed = None
        if self.model.background in pf.DATA_BACKGROUNDS:
            try:
                fixed = pf.data_background(self.model, x_fit, y_fit)
            except ValueError:
                fixed = None
        evaluation = pf.evaluate(self.model, x_fit, fixed)
        return float(np.interp(position, x_fit, evaluation.total))

    def _baseline_guess(self) -> np.ndarray:
        count = max(1, self._x.size // 20)
        left, right = float(np.mean(self._y[:count])), float(np.mean(self._y[-count:]))
        return left + (right - left) * (self._x - self._x[0]) / ((self._x[-1] - self._x[0]) or 1.0)

    def _add_element_line_clicked(self) -> None:
        dialog = ElementLineDialog(self)
        if not run_dialog(dialog):
            return
        line = dialog.line()
        if line is None:
            return
        self.add_element_line(dialog.edit_element.text(), dialog.cmb_orbital.currentText())

    def remove_component(self, uid: str) -> None:
        component = self.model.find(uid)
        if component is None:
            return
        self._snapshot()
        self.keep_widths()
        self.release_widths(component)
        self.model.components.remove(component)
        self._rebuild_cards()
        self._model_edited()

    def keep_widths(self) -> None:
        """Write the widths each component takes from another one in itself
        too: what it has when that one goes, or gets a shape without them."""
        for component in self.model.components:
            for name in pf.WIDTH_PARAMETERS:
                holder = pf.owner(self.model, component, name)
                if holder is not component:
                    parameter = getattr(holder, name)
                    setattr(component, name, pf.Parameter(float(parameter.value), parameter.fixed))

    def release_widths(self, component: pf.Component) -> None:
        """The components that take their widths from ``component`` take them
        from where it takes its own, or have their own from now on."""
        # The next one, not the last of the chain: between unlike shapes a
        # width comes from one in between (the FWHM L of a Voigt line whose
        # chain ends at a Gaussian), and that link was lost.
        source = self.model.find(component.widths_from)
        for other in self.model.components:
            if other is not component and other.widths_from == component.uid:
                other.widths_from = "" if source is None or source is other else source.uid

    def _rebuild_cards(self) -> None:
        for card in self.cards.values():
            self.cards_layout.removeWidget(card)
            card.hide()  # gone at once, not when it is deleted
            card.deleteLater()
        self.cards = {}
        for component in self.model.components:
            card = ComponentCard(self, component)
            card.about_to_edit.connect(self._snapshot)
            card.edited.connect(self._card_edited)
            card.remove_requested.connect(self.remove_component)
            self.cards_layout.addWidget(card)
            self.cards[component.uid] = card
        self.lbl_no_components.setVisible(not self.model.components)
        self._rebuild_line_items()

    def _card_edited(self, uid: str, what: str) -> None:
        if what in ("structure", "name"):
            for card in self.cards.values():
                card.refresh()
            if what == "structure":
                self._rebuild_line_items()
        elif what in ("value", "fix"):
            # Linked widths show in the cards that use them.
            for card in self.cards.values():
                if card.component.uid != uid:
                    card.refresh()
        if what == "name" and self._fitted and self.result is not None:
            self._renamed_in_fit()
            return
        self._model_edited()

    def _renamed_in_fit(self) -> None:
        """A component of the fit shown has another name: the fit keeps its
        errors and statistics, and Quantify and the results of the set, which
        go by the names, follow."""
        result = self.result
        self.result = replace(
            result,
            model=self.model.copy(),
            evaluation=pf.evaluate(self.model, result.x, result.data_background),
        )
        self._schedule_refresh()
        self._keep_member_fit()
        self.fit_changed.emit()

    def _take_names(self) -> None:
        """Take the names still being typed in the cards: a click on a button
        of the toolbar leaves the cursor in their box, so the fit was saved
        under the name before, and Run fit put that back."""
        for card in list(self.cards.values()):
            card.take_names()

    def _take_typed(self) -> None:
        """Take the number still being typed, too: the fit was made with the
        one before, and the box went back to that."""
        box = self.focusWidget()
        if isinstance(box, QAbstractSpinBox):
            box.interpretText()
        self._take_names()

    # ----------------------------------------------------------- templates
    def _fill_templates_menu(self) -> None:
        menu = self.templates_menu
        menu.clear()
        xas = self.axis_mode() == "xas"
        if xas:
            menu.addAction(
                "L₂,₃ edge: steps 2 : 1 through four points, two peaks",
                lambda: self.apply_template("l23_edge"),
            )
            menu.addAction(
                "M₄,₅ edge: steps 3 : 2 through four points, two peaks",
                lambda: self.apply_template("m45_edge"),
            )
            menu.addAction(
                "K edge: a step through three points, one peak",
                lambda: self.apply_template("k_edge"),
            )
        else:
            menu.addAction(
                "Metal: Doniach–Šunjić", lambda: self.add_component("doniach_sunjic")
            )
        saved = self._saved_templates()
        if saved:
            menu.addSeparator()
            for name in sorted(saved):
                menu.addAction(menu_text(name), lambda checked=False, n=name: self.apply_template(n))
        menu.addSeparator()
        save = menu.addAction("Save as template…", self._save_template_clicked)
        save.setEnabled(bool(self.model.components))
        if saved:
            delete_menu = menu.addMenu("Delete template")
            for name in sorted(saved):
                delete_menu.addAction(
                    menu_text(name), lambda checked=False, n=name: self.delete_template(n)
                )

    @staticmethod
    def _saved_templates() -> dict:
        try:
            saved = json.loads(str(app_settings().value(TEMPLATES_KEY, "{}") or "{}"))
        except (TypeError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def save_template(self, name: str) -> None:
        name = str(name).strip()
        if not name:
            return
        saved = self._saved_templates()
        record = pf.model_to_record(self.model)
        record["axis"] = self.axis_mode()
        # Whether that was known: by the axis's name, or chosen by hand.
        record["axis_known"] = (
            ec.energy_axis_kind(self._x_label) is not None
            or self.axis_mode() != guess_axis_mode(self._x_label)
        )
        for component in record["components"]:
            for key in ("position", "height", "fwhm_g", "fwhm_l", "asymmetry", "splitting", "ratio"):
                component[key].pop("error", None)
                component[key].pop("error_even_noise", None)
        saved[name] = record
        settings: QSettings = app_settings()
        settings.setValue(TEMPLATES_KEY, json.dumps(saved))

    def delete_template(self, name: str) -> None:
        saved = self._saved_templates()
        if saved.pop(name, None) is not None:
            app_settings().setValue(TEMPLATES_KEY, json.dumps(saved))

    def _save_template_clicked(self) -> None:
        name, ok = QInputDialog.getText(
            self, "Save as template",
            "Name (components, shapes, links and the background):",
        )
        if ok and name.strip():
            self.save_template(name.strip())

    def apply_template(self, name: str) -> None:
        edge_set = {"l23_edge": "l23", "m45_edge": "m45", "k_edge": "k"}.get(name)
        if edge_set is not None:
            self._xas_template(edge_set)
            return
        record = self._saved_templates().get(name)
        if not isinstance(record, dict):
            return
        mode = record.get("axis")
        template = pf.model_from_record(record)
        if record.get("ev_per_unit"):  # not in the oldest ones: by their numbers
            template = ec.model_in_unit(template, self._ev_per_unit())
        if (
            mode in AXIS_MODES
            and (mode == "kinetic") != (self._axis_mode == "kinetic")
            and ec.energy_axis_kind(self._x_label) is not None
            and self._made_on_other_energies(record, template)
        ):
            made_on, shown_on = (
                AXIS_LABELS[kind].split(" (")[0].lower() for kind in (mode, self._axis_mode)
            )
            self.lbl_stats.setText(
                f"The template {name} was made on a {made_on} axis, this spectrum is on a "
                f"{shown_on} axis: its lines would be elsewhere, so it was not applied."
            )
            return
        self._snapshot()
        state = self._state()
        state.fitted = False
        state.model.components = template.components
        state.model.background = template.background
        if template.background in pf.DATA_BACKGROUNDS:
            state.model.end_points = template.end_points
        for key in ("offset", "slope", "shirley"):
            setattr(state.model, key, getattr(template, key))
        if template.background == "linear":
            # Its offset is the line's height at the low end of the spectrum
            # it was made on: the same line, from the low end of this one.
            moved = pf._x_left(state.model, self._x) - pf._x_left(template, self._x)
            if abs(moved) > 1e-9 * float(np.ptp(self._x)):  # (else rounding, of keV for eV)
                state.model.offset.value += float(template.slope.value) * moved
        if template.edge_steps is not None:
            state.model.edge_steps = template.edge_steps
        # Only for an axis whose name does not say its kind: athina until
        # 1.42.12 took "KE" for binding energy, and its templates kept that.
        # Their lines stay at the template's numbers either way.
        named = ec.energy_axis_kind(self._x_label) is not None
        if mode in AXIS_MODES and mode != state.axis and not named:
            state.model.binding_energy = mode == "binding"
            state.axis = mode
        self._restore(state)  # normalizes as its background says
        self._model_edited()

    def _made_on_other_energies(self, record: dict, template: pf.FitModel) -> bool:
        """Whether a template of the other kind of energy axis (kinetic for
        binding energy) is really of one. Those of athina until 1.50 do not say
        whether that kind was known, and it took "Kinetische Energie", "K.E."
        and "Energy" for binding energy: one with a line in this spectrum was
        made on such a spectrum. (Until 1.42.12, without their unit, "KE" too:
        they go by their numbers.)"""
        if "axis_known" in record:
            return bool(record["axis_known"])
        if not record.get("ev_per_unit"):
            return False
        low, high = float(np.min(self._x)), float(np.max(self._x))
        return not any(low <= float(part.position.value) <= high for part in template.components)

    def _xas_template(self, edge_set: str) -> None:
        """Edge steps through points (the edge points on the inflection
        points: L₃ and L₂, M₅ and M₄, or one edge) and Gaussian white lines
        on them. Built on a copy: the model stays as it is when the edges
        cannot be found."""
        model = self.model.copy()
        model.components = []
        model.background = "edge_steps"
        model.edge_steps = None
        xs, _ys = pf.in_range(model, self._x, self._y)
        if xs.size < 8:
            self.lbl_stats.setText(
                "The fit range holds fewer than eight points: widen it to find the edges."
            )
            return
        try:
            pf.initialize_edge_steps(model, self._x, self._y, edge_set=edge_set, ev_per_unit=self._ev_per_unit())
        except ValueError as exc:
            self.lbl_stats.setText(str(exc))
            return
        self._snapshot()
        self.model = model
        if self._normalization is not None:
            # Normalized by the new points (no components to scale yet).
            self._normalize_data(True)
            xe.update_levels(model.edge_steps, self._x, self._y)
            self._update_normalization_widgets()
            self._label_left()
        else:
            self._check_refusal()
        names = model.edge_steps.names()
        peaks = []
        for _name in names:
            try:
                peak = pf.suggest_component(model, self._x, self._y, shape="gaussian")
            except ValueError:
                break
            model.components.append(peak)
            peaks.append(peak)
        peaks.sort(key=lambda c: c.position.value)
        labels = names if len(names) == 2 else ("White line",)
        for peak, label in zip(peaks, labels):
            peak.name = label
        self._sync_model_widgets()
        self._rebuild_cards()
        self._model_edited()

    def _for_the_new_values(self) -> str:
        if self.set_bar.current_set() is not None and self.member_id is not None:
            return "To fit its new values, show another spectrum of the set and this one again."
        return "To fit its new values, open Peak fitting on it again."

    # ---------------------------------------------------------------- fit
    def fit_key(self) -> str:
        """Names the fit of the spectrum shown: the window may fit several,
        those of a set."""
        return f"{self.fit_id}:{self.dataset_id or ''}"

    def run_fit(self) -> pf.FitResult | None:
        self._take_typed()
        self.model.fit_range = tuple(sorted(float(v) for v in self.range_region.getRegion()))
        if not self.model.components and self.model.background in ("none",):
            self.lbl_stats.setText("Add a component first.")
            return None
        try:
            result = pf.fit_spectrum(self.model, self._x, self._y)
        except ValueError as exc:
            self.lbl_stats.setText(str(exc))
            return None
        self._show_fit(result)
        return result

    def _show_fit(self, result: pf.FitResult) -> None:
        """Show a fit of the spectrum shown: one step (Undo takes it back)."""
        self._snapshot()
        self.model = result.model.copy()  # edits leave the fit's record alone
        self.result = result
        self._fitted = True
        self._sync_model_widgets()
        if set(self.cards) == {component.uid for component in self.model.components}:
            for card in self.cards.values():
                card.component = self.model.find(card.component.uid) or card.component
                card.refresh()
        else:
            self._rebuild_cards()
        self.refresh()
        self._keep_member_fit()
        self.fit_changed.emit()

    # ---------------------------------------------------------------- sets
    def set_sets(self, sets: list[SpectrumSet]) -> None:
        """The sets of spectra to choose from (the main window keeps them
        current with the Data Browser)."""
        self.set_bar.preferred_member = self.member_id or self.dataset_id
        self.set_bar.set_sets(sets)
        self._refresh_set_results()

    def show_member(self, item_id: str) -> bool:
        """Show a spectrum of the set: its last fit, else the model shown
        now as its start. False (and why, under the graph) when it cannot
        be shown."""
        item_id = str(item_id)
        if item_id == self.member_id:
            return True
        if self.member_id is None and item_id == self.dataset_id:
            # The spectrum the window was opened on.
            self.member_id = item_id
            self._refresh_set_results()
            return True
        if self.spectrum_source is None:
            return False
        try:
            spectrum = self.spectrum_source(item_id)
            self._load_spectrum(spectrum)
        except ValueError as exc:
            self.lbl_stats.setText(str(exc))
            return False
        return True

    def _load_spectrum(self, spectrum: SetSpectrum) -> None:
        """Show another spectrum: the model goes along (or its own last
        fit comes back), the normalization is made again on it. One shown
        or fitted before is on its own axis, normalization and energy
        shift, a new one on those shown now. The steps of Undo belong to
        the spectrum left."""
        x = np.asarray(spectrum.x, dtype=np.float64).reshape(-1)
        y = np.asarray(spectrum.y, dtype=np.float64).reshape(-1)
        if x.shape != y.shape:
            raise ValueError(f"{spectrum.name}: x and y differ in length.")
        keep = np.isfinite(x) & np.isfinite(y)
        order = np.argsort(x[keep], kind="stable")
        x, y = x[keep][order], y[keep][order]
        if x.size < 4:
            raise ValueError(f"{spectrum.name}: the spectrum needs at least four points to fit.")
        self._take_names()
        self._leave_member()
        stored = self._kept_to_start(spectrum.item_id)
        fit = stored.result if stored is not None else None
        # A fit of values the dataset no longer has: the start of a new one.
        outdated = stored is not None and stored.outdated()
        other_energies = ec.unlike_energies(spectrum.x_label, self._x_label)
        if fit is None:
            self._clear_errors()
        # What goes along is for the energies, whatever unit the axes name.
        along, regions = self._in_unit(self.model, self._norm_regions, ec.ev_per_unit(spectrum.x_label))
        state = _State(
            model=along if fit is None else fit.model,
            fitted=fit is not None and not outdated,
            result=fit,
            axis=self._axis_mode if fit is None else stored.axis,
            normalized=self._wants_normalized() if fit is None else stored.normalized,
            refused="" if fit is None else stored.refused,
            regions=regions if stored is None else stored.regions,
            flat=self._norm_flat if stored is None else stored.flat,
            energy_shift=stored.offset if stored is not None else 0.0,
        )
        self._x_measured = x
        self._energy_shift = state.energy_shift
        self._x_raw = self._x = x + state.energy_shift
        self._y_raw = self._y = y
        self.source_name = str(spectrum.name)
        self.setWindowTitle(f"Peak fitting — {self.source_name}")
        self.lbl_source.setText(self.source_name)
        self.lbl_source.setToolTip(self.source_name)
        self._placed_note = ("", 0.0, "")  # of the spectrum left
        self._x_label = str(spectrum.x_label)
        self._y_label = str(spectrum.y_label)
        self.plot.setLabel("bottom", self._x_label)
        energy = spectrum.photon_energy
        self.photon_energy = (
            float(energy) if energy is not None and np.isfinite(energy) and energy > 0 else None
        )
        self.dataset_id = str(spectrum.item_id)
        self.dataset_note = ""
        self._dataset_base = self._dataset_axis_now()  # its axis as it is now
        self.member_id = str(spectrum.item_id)
        self.set_bar.preferred_member = self.member_id  # another set with it starts there
        self.dataset_rescaled = spectrum.rescaled
        self.watch_dataset(spectrum.changed)  # first: a fit shown again is kept with it
        self._restore(state)
        if outdated:
            # It stays in the table with its note, on the window's energies.
            self._set_fits[self.member_id] = replace(stored, axis_shift=self._dataset_axis_now())
            self._model_edited()
        if stored is not None and fit is None:
            # The model that came along is put on its axis and normalization.
            self.set_axis_mode(stored.axis)
            wanted = stored.normalized or bool(stored.refused)
            if not (wanted and self._refused):
                self.set_normalized(wanted)
        elif stored is None and other_energies:
            # A spectrum on kinetic energies after one on binding energies:
            # its background and partners lie the other way round.
            self.set_axis_mode(ec.energy_axis_kind(self._x_label))
        self._undo.clear()
        self._redo.clear()
        self._update_history_buttons()
        self.plot.autoRange()
        self._refresh_set_results()

    def _set_entry(self, result: pf.FitResult | None, error: str = "") -> _SetFit:
        return _SetFit(
            name=self.source_name,
            result=result,
            error=error,
            offset=self.spectrum_offset(),
            normalized=self._normalization is not None,
            axis=self._axis_mode,
            regions=dict(self._norm_regions),
            flat=self._norm_flat,
            axis_shift=self._dataset_axis_now(),
            changed=self.dataset_changed,
            rescaled=self.dataset_rescaled,
            normalizing=tuple((self._normalization or {}).get("remarks", ())),
            unit=self.energy_unit(),
            refused=self._refused,
        )

    def _kept(self, item_id: str) -> _SetFit | None:
        """What is kept of a spectrum of a set, on its dataset's axis as it
        is now (it may have been calibrated since). That of the spectrum
        shown is on the window's energies: they moved with them, and stay
        when the calibration is taken back in another window."""
        entry = self._set_fits.get(item_id)
        if entry is None or item_id == self.member_id or entry.on_another_scale():
            return entry
        return entry.moved(self._axis_shift_of(item_id) - entry.axis_shift)

    def _kept_to_start(self, item_id: str) -> _SetFit | None:
        """What is kept of a spectrum, to go on from. Nothing once its energies
        were given another scale: a line at 1 eV would stand at 1 keV, or
        binding energies on kinetic ones. The table says so."""
        entry = self._kept(item_id)
        if entry is None or not entry.on_another_scale():
            return entry
        self._set_fits[item_id] = _SetFit(
            entry.name, None, "it was given other energies or other points after its fit" if entry.result else entry.error
        )
        return None

    def _keep_member_fit(self) -> None:
        """Remember the fit of the spectrum of the set shown (its last)."""
        if self.member_id is None or not self._fitted or self.result is None:
            return
        self._set_fits[self.member_id] = self._set_entry(self.result)
        self._refresh_set_results()

    def _leave_member(self) -> None:
        """Remember what belongs to the spectrum of the set shown, as
        another one is shown next."""
        if self.member_id is None:
            return
        self._keep_member_fit()
        entry = self._set_fits.get(self.member_id)
        if entry is None or entry.result is None:
            entry = self._set_entry(None, entry.error if entry is not None else "")
        self._set_fits[self.member_id] = replace(
            entry, offset=self.spectrum_offset(), axis_shift=self._dataset_axis_now()
        )

    @staticmethod
    def _in_unit(model: pf.FitModel, regions: dict, per_unit: float) -> tuple[pf.FitModel, dict]:
        """``model`` and the regions of its normalization, in its unit, for
        the same energies in a unit of ``per_unit`` eV."""
        factor = float(model.ev_per_unit) / per_unit
        return ec.model_in_unit(model, per_unit), {
            key: tuple(float(value) * factor for value in region) for key, region in regions.items()
        }

    def fit_set(self) -> int:
        """Fit every spectrum of the set, each from the model shown (its
        values, what is fixed, the fit range and the normalization); the
        spectrum shown gets its fit as one step. Opens the table of the
        results; returns how many were fitted."""
        spectrum_set = self.set_bar.current_set()
        if spectrum_set is None or self.spectrum_source is None:
            return 0
        self._take_typed()
        if self._refused:
            self._check_refusal()
        start = self.model.copy()
        start.ev_per_unit = self._ev_per_unit()
        start.fit_range = tuple(sorted(float(v) for v in self.range_region.getRegion()))
        if not start.components and start.background in ("none",):
            self.lbl_stats.setText("Add a component first.")
            return 0
        normalized = self._wants_normalized()
        made_on = self._axis_mode, dict(self._norm_regions)
        shown, shown_on = self.member_id, self._x_label
        reached: set[str] = set()  # the spectra fitted before Stop
        fitted = 0

        def fit_one(item_id: str) -> None:
            nonlocal fitted
            name = spectrum_set.name_of(item_id)
            stored = self._set_fits.get(item_id) if item_id == shown else self._kept_to_start(item_id)
            offset = stored.offset if stored is not None else 0.0
            error, changed, rescaled, unit = "", None, None, self.energy_unit()
            normalizing = ()
            axis, regions = made_on
            model = start
            scale = 1.0
            try:
                if item_id == shown:
                    if self._refused:
                        raise ValueError(self._refused)
                    x, y = self._x, self._y
                    offset, changed, rescaled = self.spectrum_offset(), self.dataset_changed, self.dataset_rescaled
                    normalizing = tuple((self._normalization or {}).get("remarks", ()))
                else:
                    spectrum = self.spectrum_source(item_id)
                    name, changed, rescaled = spectrum.name, spectrum.changed, spectrum.rescaled
                    unit = _energy_unit(spectrum.x_label)
                    # The model is on the energies of the spectrum shown: at
                    # 1 eV it took the line at 1 meV.
                    per_unit = ec.ev_per_unit(spectrum.x_label)
                    model, regions = self._in_unit(start, regions, per_unit)
                    scale = per_unit / start.ev_per_unit
                    if unlike := ec.unlike_energies(spectrum.x_label, shown_on):
                        # Where the numbers meet, it was fitted to nonsense.
                        axis = ec.energy_axis_kind(spectrum.x_label)
                        raise ValueError(f"on {unlike[0]}, the model on {unlike[1]}")
                    x = np.asarray(spectrum.x, dtype=np.float64).reshape(-1)
                    y = np.asarray(spectrum.y, dtype=np.float64).reshape(-1)
                    keep = np.isfinite(x) & np.isfinite(y)
                    order = np.argsort(x[keep], kind="stable")
                    x, y = x[keep][order] + offset, y[keep][order]
                    if normalized:
                        y, details = self._normalized(x * scale, y)
                        normalizing = tuple(details.get("remarks", ()))
                result = pf.fit_spectrum(model, x, y)
                fitted += 1
            except ValueError as exc:
                result, error = None, str(exc)
            self._set_fits[item_id] = _SetFit(
                name, result, error, offset, normalized, axis, regions, self._axis_shift_of(item_id), changed, rescaled,
                normalizing, self._norm_flat, unit,
            )
            reached.add(item_id)

        self.set_bar.set_busy(True)
        try:
            run_over_set(
                self, "Fitting the set",
                list(zip(spectrum_set.members, spectrum_set.names)), fit_one,
            )
        finally:
            self.set_bar.set_busy(False)
        # (Unless the Data Browser changed the set meanwhile and another
        # spectrum is shown now.) Stopped before the one shown, the model
        # stays: what is kept of it is an older fit.
        entry = self._set_fits.get(shown) if shown in reached and shown == self.member_id else None
        if entry is not None and entry.result is not None:
            self._show_fit(entry.result)
        self.show_set_results()
        return fitted

    def set_results(self, exact: bool = False) -> tuple[list[str], list[tuple[str, list[str]]]]:
        """The last fit of each spectrum of the set: the header and
        (dataset, cells) of each spectrum; ``exact``: all digits."""
        spectrum_set = self.set_bar.current_set()
        if spectrum_set is None:
            return ["Spectrum"], []

        def number(value, digits: int = 6) -> str:
            if value is None or not np.isfinite(value):
                return ""
            value = float(value) + 0.0  # no "-0"
            return f"{value:.10g}" if exact else _fmt(value, digits)

        def key(row: dict) -> tuple:
            return row["component"], row["partner"], row["name"]

        columns: dict[tuple, str] = {}  # of the lines of the model that went along

        def labelled(rows: list[dict]) -> dict[str, dict]:
            # Two lines of one name (two chemical states): "C 1s (2)". The
            # next number when that is taken: "Au 4f (2)" is also the name of
            # a partner, whose column the second "Au 4f" took. A component
            # that other spectra have too stands in its column there, also
            # in a spectrum fitted without the first of the two.
            named, others = {}, []
            for row in rows:
                label = columns.get(key(row))
                if label is None or label in named:
                    others.append(row)
                else:
                    named[label] = row
            for row in others:
                name = label = row["name"]
                count = 1
                while label in named:
                    count += 1
                    label = f"{name} ({count})"
                named[label] = row
                if row["component"]:
                    columns.setdefault(key(row), label)
            return named

        tables: dict[str, dict[str, dict]] = {}
        lines: list[str] = []
        kept = {item_id: self._kept(item_id) for item_id in spectrum_set.members}
        fitted = {
            item_id: pf.component_table(entry.result.model)
            for item_id, entry in kept.items()
            if entry is not None and entry.result is not None
        }
        units = {kept[item_id].unit for item_id in fitted}
        # (Those with the most lines number them.)
        for item_id in sorted(fitted, key=lambda item_id: -len(fitted[item_id])):
            tables[item_id] = labelled(fitted[item_id])
        for item_id in fitted:
            for line in tables[item_id]:
                if line not in lines:
                    lines.append(line)
        header = ["Spectrum"]
        for line in lines:
            header += [f"{line} position", "±", f"{line} FWHM", f"{line} area", f"{line} area %"]
        header += ["RSE", "R²", "Note"]
        rows = []
        for item_id, name in zip(spectrum_set.members, spectrum_set.names):
            entry = kept[item_id]
            if entry is None or entry.result is None:
                note = (entry.error if entry is not None else "") or "not fitted"
                rows.append((item_id, [name] + [""] * (5 * len(lines) + 2) + [note]))
                continue
            by_name = tables[item_id]
            cells = [name]
            for line in lines:
                row = by_name.get(line)
                if row is None:
                    cells += [""] * 5
                    continue
                percent = row["area_percent"]
                position, error = _fmt_fitted(row["position"], row["position_error"])
                if exact:
                    position = number(row["position"])
                    error = number(row["position_error"], 2) or error
                cells += [
                    position,
                    error,
                    number(row["fwhm"], 4),
                    number(row["area"]),
                    "" if percent is None else (
                        f"{percent:.10g}" if exact else f"{percent:.1f}"
                    ),
                ]
            result = entry.result
            notes = []
            if not result.success:
                notes.append(f"not converged: {result.message}")
            if entry.normalized:
                flat = entry.flat and result.model.background != "edge_steps"  # (those: by points)
                notes.append("normalized, flat pre-edge" if flat else "normalized")
            elif entry.refused:
                notes.append("as measured: " + entry.refused.rstrip("."))
            notes += [text.rstrip(".") for text in (*entry.normalizing, *result.remarks())]
            if len(units) > 1:  # the numbers of one column differ by it
                notes.append(f"position, FWHM and area in {entry.unit}")
            if entry.outdated():
                notes.append("fitted before the spectrum was changed")
            cells += [
                number(result.rse, 4),
                f"{result.r_squared:.10g}" if exact else f"{result.r_squared:.5f}",
                "; ".join(notes),
            ]
            rows.append((item_id, cells))
        return header, rows

    def show_set_results(self) -> None:
        """The table of the fits of the set (one window, kept current)."""
        spectrum_set = self.set_bar.current_set()
        if spectrum_set is None:
            return
        window = self._set_results_window
        if window is None:
            window = SetResultsWindow(
                "Fits of the set",
                self.set_results,
                note="The last fit of each spectrum: Fit all with this model, "
                "or Run fit while it is shown. Double-click a row to show "
                "that spectrum.",
                file_name="set_fits.csv",
                parent=self,
            )
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.member_requested.connect(self.set_bar.show_item)
            window.closed.connect(self._set_results_closed)
            self._set_results_window = window
        self._refresh_set_results()
        window.show()
        window.raise_()
        window.activateWindow()

    def _set_results_closed(self, window) -> None:
        if self._set_results_window is window:
            self._set_results_window = None

    def _refresh_set_results(self) -> None:
        window = self._set_results_window
        if window is None:
            return
        spectrum_set = self.set_bar.current_set()
        window.set_title(
            f"Fits of the set — {spectrum_set.name}" if spectrum_set is not None
            else "Fits of the set — no set chosen"
        )
        window.current = self.member_id
        window.refresh()

    def _set_changed(self, spectrum_set: SpectrumSet | None) -> None:
        self._refresh_set_results()

    # ------------------------------------------------------------ drawing
    def _rebuild_line_items(self) -> None:
        for curve, fill, label in self._line_items:
            for item in (curve, fill, label):
                self.plot.removeItem(item)
        self._line_items = []
        for handle in self._handles.values():
            self.plot.removeItem(handle)
        self._handles = {}
        for component in self.model.components:
            lines = 2 if component.doublet else 1
            color = QColor(component.color or pf.COMPONENT_COLORS[0])
            for _ in range(lines):
                curve = pg.PlotDataItem([], [], pen=pg.mkPen(color, width=1.3))
                fill_color = QColor(color)
                fill_color.setAlpha(60)
                fill = pg.FillBetweenItem(curve, self.background_item, brush=pg.mkBrush(fill_color))
                label = pg.TextItem("", color=color, anchor=(0.5, 1.5))
                for item in (fill, curve, label):
                    self.plot.addItem(item)
                fill.setZValue(1)
                curve.setZValue(2)
                label.setZValue(12)
                self._line_items.append((curve, fill, label))
            handle = pg.TargetItem(
                pos=(0.0, 0.0), size=11, symbol="o",
                pen=pg.mkPen(color, width=2), brush=pg.mkBrush(255, 255, 255, 200),
                movable=True,
            )
            handle.setZValue(20)
            handle.setToolTip(f"{component.name}: drag to move it, or to change its height")
            handle.sigPositionChanged.connect(
                lambda item, uid=component.uid: self._handle_moved(uid, item)
            )
            handle.sigPositionChangeFinished.connect(self._handle_released)
            self.plot.addItem(handle)
            self._handles[component.uid] = handle
        self._components_toggled(self.btn_components.isChecked())

    def refresh(self) -> None:
        """Draw the model (or the last fit) and fill the table."""
        self._refresh_timer.stop()
        self.data_item.setData(self._x, self._y)
        if self.model.background == "edge_steps" and self.model.edge_steps is not None:
            try:
                xe.update_levels(self.model.edge_steps, self._x, self._y)
            except ValueError:
                self.model.edge_steps.levels = None
        self._place_edge_handles()
        x_fit, _y_fit = pf.in_range(self.model, self._x, self._y)
        if x_fit.size < 2:
            # Not what was drawn before, maybe of another spectrum.
            self._evaluation = None
            lines = [curve for curve, _fill, _label in self._line_items]
            for curve in (self.fit_item, self.background_item, self.residual_item, *lines):
                curve.setData([], [])
            for _curve, _fill, label in self._line_items:
                label.setText("")
            self.table.setRowCount(0)
            self.lbl_stats.setText("The fit range holds fewer than two points.")
            self._refresh_background_rows()
            return
        fixed = None
        if self.model.background in pf.DATA_BACKGROUNDS:
            try:
                fixed = pf.data_background(self.model, x_fit, _y_fit)
            except ValueError:
                fixed = None
        evaluation = pf.evaluate(self.model, x_fit, fixed)
        self._evaluation = evaluation
        self.fit_item.setData(x_fit, evaluation.total)
        self.background_item.setData(x_fit, evaluation.background)
        self.residual_item.setData(x_fit, _y_fit - evaluation.total)
        if len(self._line_items) != len(evaluation.lines):
            self._rebuild_line_items()
        steps = {c.uid: c for c in self.model.components if c.is_step}
        for (curve_item, _fill, label), (name, _color, curve, uid, partner) in zip(
            self._line_items, evaluation.lines
        ):
            curve_item.setData(x_fit, evaluation.background + curve)
            step = steps.get(uid)
            if step is not None:
                # A step's name sits on its top, just after its middle.
                where = float(step.position.value) + (
                    pf.value(self.model, step, "splitting") if partner else 0.0
                )
                top = int(np.clip(np.searchsorted(x_fit, where), 0, x_fit.size - 1))
                top = min(top + max(1, x_fit.size // 40), x_fit.size - 1)
            else:
                top = int(np.argmax(np.abs(curve)))
            on_top = self._put(label, x_fit[top], evaluation.background[top] + curve[top])
            label.setText(name if on_top else "")
        self._show_names()
        self._place_handles(x_fit, evaluation)
        self._fill_table()
        self._refresh_background_rows()

    def _put(self, item, x: float, y: float) -> bool:
        """Put a handle or a name where the graph shows these values. False:
        nowhere (a log axis has no place for 0 and below)."""
        log_x, log_y = log_axes(self.plot.getPlotItem())
        place = to_view(x, log_x), to_view(y, log_y)
        if not np.all(np.isfinite(place)):
            return False
        item.setPos(*place)
        return True

    def _place_edge_handles(self) -> None:
        """The handles of the edge-steps points, on the steps."""
        rows = self._edge_rows() if pf.edge_steps_ready(self.model) else []
        steps = self.model.edge_steps
        shown = set()
        self._moving_handles = True
        try:
            if rows:
                names = handle_names(steps)
                heights = pf.background_curve(self.model, np.asarray(steps.points()))
                for row, x, y in zip(rows, steps.points(), heights):
                    handle = self._edge_handles[row]
                    if self._put(handle, x, y):
                        shown.add(row)
                    if ROWS[row][0] == "edge":
                        handle.setLabel(names[row], label_options("edge"))
            for row, handle in enumerate(self._edge_handles):
                handle.setVisible(row in shown)
        finally:
            self._moving_handles = False

    def _place_handles(self, x_fit: np.ndarray, evaluation: pf.Evaluation) -> None:
        self._moving_handles = True
        try:
            for component in self.model.components:
                handle = self._handles.get(component.uid)
                if handle is None:
                    continue
                position = float(component.position.value)
                base = float(np.interp(position, x_fit, evaluation.background))
                height = float(pf.value(self.model, component, "height"))
                y = base + (height / 2.0 if component.is_step else height)
                handle.setVisible(self._put(handle, position, y))
        finally:
            self._moving_handles = False

    def _handle_moved(self, uid: str, handle) -> None:
        if self._moving_handles:
            return
        component = self.model.find(uid)
        evaluation = self._evaluation
        if component is None or evaluation is None or evaluation.x.size < 2:
            return
        if component.position.fixed and component.height.fixed:
            self._schedule_refresh()  # back where it was: the fit stays
            return
        if not self._handle_drag_saved:
            self._snapshot()
            self._handle_drag_saved = True
        point = handle.pos()
        log_x, log_y = log_axes(self.plot.getPlotItem())
        x, y = from_view(point.x(), log_x), from_view(point.y(), log_y)
        if not component.position.fixed:
            component.position.value = x
        if not component.height.fixed:
            base = float(np.interp(x, evaluation.x, evaluation.background))
            rise = y - base
            component.height.value = 2.0 * rise if component.is_step else rise
        card = self.cards.get(uid)
        if card is not None:
            card.refresh()
        self._model_edited()

    def _handle_released(self, *_args) -> None:
        self._handle_drag_saved = False

    def _fill_table(self) -> None:
        rows = pf.component_table(self.model)
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            cells = [
                row["name"],
                _fmt_error(row["position"], row["position_error"]),
                _fmt(row["height"]),
                _fmt(row["fwhm"], 4),
                _fmt(row["area"]),
                "—" if row["area_percent"] is None else f"{row['area_percent']:.1f}",
            ]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(
                        int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    )
                self.table.setItem(index, column, item)
        if self._fitted and self.result is not None:
            result = self.result
            text = (
                f"Fit: {result.points} points, {result.free_parameters} free "
                f"parameters, RSE {_fmt(result.rse, 4)}, R² {result.r_squared:.5f}, "
                f"{result.evaluations} evaluations."
            )
            if not result.success:
                text += f" Not converged: {result.message}"
            said = [result.errors_text(), self._error_of_normalizing(), *result.remarks()]
            text = " ".join(filter(None, [text, *said])) + self._axis_doubt()
            if text != self.lbl_stats.text():
                self.lbl_stats.setText(text)
                self._make_room_for_stats()
        elif self.model.components:
            uid, placed, note = self._placed_note
            line = self.model.find(uid)
            if line is None or line.position.value != placed:  # moved since
                note = ""
            self.lbl_stats.setText(
                f"{note}Starting values. Run fit ({native_shortcut_text('Ctrl+Return')}) fits the free parameters."
            )
        else:
            self.lbl_stats.setText("")

    def _make_room_for_stats(self) -> None:
        """The part below the graph gets the height that its text lacks, from
        the graph (a splitter does not ask a text how many lines it has): with
        large letters the end of what is said of the ± was cut off."""
        sizes = self._plots.sizes()
        if not self.isVisible() or not sizes[2]:  # (0: the user has closed that part)
            return
        layout = self._plots.widget(2).layout()
        needs = self.lbl_stats.heightForWidth(self.lbl_stats.width())
        lacks = needs + layout.spacing() + self.table.minimumSizeHint().height() - sizes[2]
        if lacks > 0:
            self._plots.setSizes([sizes[0] - lacks, sizes[1], sizes[2] + lacks])

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        defer_call(self, self._make_room_for_stats)  # a saved fit; when the parts have their sizes

    def _error_of_normalizing(self) -> str:
        """What the ± of a fit to normalized data leave out, in words. (It is
        not added to them: it changes all heights of a spectrum alike, and
        so nothing about one line against another.)"""
        if self._normalization is None or not self.result.free_parameters:
            return ""
        step, error = self._normalization["edge_step"], self._normalization.get("edge_step_error", 0.0)
        percent = 100.0 * error / abs(step)
        if not percent >= 0.05:
            return ""
        return (
            "The ± of the heights leave out the error of the normalization: the edge step is known "
            f"to ± {percent:.1f} %, and all heights change with it."
        )

    def _axis_doubt(self) -> str:
        """Said after a fit whose background grows toward high binding energy
        when the axis's name does not say which energies it has ("Energy
        (eV)") and the spectrum looks like one over kinetic energies."""
        if (
            self.axis_mode() != "binding"
            or self.model.background not in ("shirley", "shirley_data", "tougaard_data")
            or not ec.unnamed_energies(self._x_label)
            or ev_in(axis_unit(self._x_label).strip()) is None
        ):
            return ""
        rise, error = ec.background_rise(self._x, self._y)
        if -rise <= max(3.0 * error, 0.01 * float(np.nanmax(self._y) - np.nanmin(self._y))):
            return ""
        return (
            " The background is higher at low energies. If these are kinetic or photon "
            "energies, choose Kinetic energy or XAS under Axis."
        )

    def _components_toggled(self, on: bool) -> None:
        self.btn_components.set_state("on" if on else "plain")
        for curve, fill, label in self._line_items:
            for item in (curve, fill, label):
                item.setVisible(bool(on))
        self._show_names()

    def _residuals_toggled(self, on: bool) -> None:
        self.btn_residuals.set_state("on" if on else "plain")
        self.residual_plot.setVisible(bool(on))

    def _range_changed(self) -> None:
        if not self._handle_drag_saved:  # the whole drag is one step
            self._snapshot()
            self._handle_drag_saved = True
        self.model.fit_range = tuple(sorted(float(v) for v in self.range_region.getRegion()))
        self._model_edited()

    def _mouse_moved(self, position) -> None:
        if not self.plot.sceneBoundingRect().contains(position):
            return
        x = from_view(self.plot.getViewBox().mapSceneToView(position).x(), log_axes(self.plot.getPlotItem())[0])
        parts = [f"x {x:.6g}", f"data {_fmt(np.interp(x, self._x, self._y))}"]
        evaluation = self._evaluation
        if evaluation is not None and evaluation.x.size >= 2:
            low, high = evaluation.x[0], evaluation.x[-1]
            if low <= x <= high:
                fit = float(np.interp(x, evaluation.x, evaluation.total))
                background = float(np.interp(x, evaluation.x, evaluation.background))
                data = float(np.interp(x, self._x, self._y))
                parts += [
                    f"fit {_fmt(fit)}",
                    f"background {_fmt(background)}",
                    f"residual {_fmt(data - fit)}",
                ]
        self.lbl_readout.setText("   ".join(parts))

    # -------------------------------------------------------------- output
    def table_rows(self) -> list[list[str]]:
        header = [
            self.table.horizontalHeaderItem(c).text() for c in range(self.table.columnCount())
        ]
        rows = [header]
        for r in range(self.table.rowCount()):
            rows.append([
                self.table.item(r, c).text() if self.table.item(r, c) else ""
                for c in range(self.table.columnCount())
            ])
        return rows

    def _finish_refresh(self) -> None:
        """Draw a change made just before now: it is copied and exported."""
        self._take_names()
        if self._refresh_timer.isActive():
            self.refresh()

    def copy_table(self) -> None:
        self._finish_refresh()
        QApplication.clipboard().setText(
            "\n".join("\t".join(row) for row in self.table_rows())
        )

    def curves(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(name, x, y): the data, the fit, the background and each line
        (on its background), at the data points in the fit range. Each has a
        name of its own: a component called "data" was not saved."""
        x_fit, y_fit = pf.in_range(self.model, self._x, self._y)
        if x_fit.size < 2:
            return []
        evaluation = self._evaluation
        if evaluation is None or evaluation.x.shape != x_fit.shape:
            self.refresh()
            evaluation = self._evaluation
        curves = [
            ("data", x_fit, y_fit),
            ("fit", x_fit, evaluation.total),
            ("background", x_fit, evaluation.background),
        ]
        taken = {"data", "normalized", "fit", "background"}
        for name, _color, curve, _uid, _partner in evaluation.lines:
            label, count = name, 1
            while label in taken:
                count += 1
                label = f"{name} ({count})"
            taken.add(label)
            curves.append((label, x_fit, evaluation.background + curve))
        return curves

    def export_csv(self, path) -> None:
        self._finish_refresh()
        path = Path(path)
        curves = self.curves()
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            handle.write(f"# Peak fit of {self.source_name}\n")
            for row in self.table_rows():
                handle.write("# " + "\t".join(row) + "\n")
            if curves:
                writer.writerow([self._x_label] + [name for name, _x, _y in curves])
                x = curves[0][1]
                for index in range(x.size):
                    writer.writerow(
                        [f"{x[index]:.10g}"] + [f"{y[index]:.10g}" for _n, _x, y in curves]
                    )

    def _export_clicked(self) -> None:
        # (the window's title | the dataset, for the curve of a window)
        name = self.source_name.rsplit(" | ", 1)[-1]
        save_csv(self, "Export fit", f"{name}_fit", self.export_csv)

    def save_fit(self) -> None:
        """Send the fit, the background and each line to be saved."""
        if not self.model.components:
            self.lbl_stats.setText("Nothing to save: add components and run the fit.")
            return
        self._finish_refresh()
        if self.result is None or not self._fitted:
            result = self.run_fit()
            if result is None:
                return
        record = pf.fit_record(
            self.result, source=self.source_name, normalization=self._normalization
        )
        record["fit_id"] = self.fit_key()
        record["axis"] = self.axis_mode()
        if self.photon_energy is not None:
            record["photon_energy"] = self.photon_energy
        if self._energy_shift:
            # Calibrate: the curves are on the measured energies + this.
            record["energy_shift"] = self._energy_shift
        details = {
            "operation": "peak_fit",
            **self._values_record(),
            pf.PEAK_FIT_METADATA_KEY: record,
        }
        payload = []
        for name, x, y in self.curves():
            if name == "data" and self._normalization is None:
                continue
            label = "normalized" if name == "data" else name
            curve_details = dict(details, curve=label)
            payload.append((x, y, "fit" if name == "fit" else f"fit_{label}", curve_details))
        # The fit first: it is the curve that opens (the normalized data,
        # when there is one, goes to the Data Browser with the rest).
        payload.sort(key=lambda entry: entry[2] != "fit")
        self.result_ready.emit(payload)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)
