"""STXM: the Reference fit window (Analysis > STXM > Reference Fit…).

Every pixel of an OD stack fitted with known spectra
(:mod:`pyathina.stxm_fit`). The window lists the references (text files,
the ROI on the stack, saved spectra dragged in or picked), each with its
kind, density and energy shift; draws the fit of the ROI on the stack (its
OD, each reference's part and their sum), again whenever the ROI moves or
a reference changes; and asks the main window to fit every pixel (Fit
all), which runs in the background and saves the maps in a new folder.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPoint, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina import file_formats
from pyathina import stxm_fit as sf
from pyathina.dataset_drops import accept_dataset_drops_on
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.number_boxes import after_typing
from pyathina.plain_text import plain_label
from pyathina.plot_defaults import show_grid
from pyathina.qt_signals import signals_blocked
from pyathina.settings import app_settings
from pyathina.stxm import is_optical_density
from pyathina.theme import apply_plot_theme, set_label_role, tokens
from pyathina.ui_features import CompactDoubleSpinBox, menu_text, show_tick_boxes, wrap_without_widening

KIND_LABELS = {"od1": "OD of 1 nm", "mass": "μ/ρ (cm²/g)", "od": "OD spectrum"}
KIND_TIPS = {
    "od1": "The OD of 1 nm of the material: its map is the thickness in nm",
    "mass": (
        "The mass absorption coefficient μ/ρ in cm²/g (as in CXRO's tables), "
        "with the density: its map is the thickness in nm"
    ),
    "od": (
        "Any OD spectrum, such as an area of only this material: its map is "
        "how much of it there is, 1 = as much as there"
    ),
}
# Okabe–Ito: told apart with every kind of color vision.
COLORS = ("#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#8c6d31", "#7f7f7f")
COLUMNS = ("Reference", "Kind", "Density", "Shift", "Energies")
FILE_FILTER = file_formats.spectrum_dialog_filter()
ENERGY_DECIMALS = 3  # 1 meV in eV (6 in keV: energy_decimals)
# Energies within this of the end of the range typed count as in it: the
# boxes round to ENERGY_DECIMALS.
ENERGY_SLACK = 0.5 * 10.0 ** -ENERGY_DECIMALS + 1e-9
SETTINGS_PREFIX = "stxm_fit"
_KEV = {"kev": 1000.0, "ev": 1.0}


def guess_kind(values) -> str:
    """What a spectrum most likely is: tables of μ/ρ run to thousands of
    cm²/g, the OD of 1 nm stays below about 0.1, anything else is an OD
    spectrum."""
    values = np.asarray(values, dtype=np.float64)
    values = np.abs(values[np.isfinite(values)])
    if values.size == 0:
        return "od"
    if float(np.median(values)) > 50.0:
        return "mass"
    if float(values.max()) < 0.1:
        return "od1"
    return "od"


def is_kev(units: str) -> bool:
    return str(units or "").strip().casefold() == "kev"


def energy_decimals(units: str) -> int:
    """The decimals of the energy boxes: 1 meV, in eV or keV."""
    return ENERGY_DECIMALS + 3 if is_kev(units) else ENERGY_DECIMALS


def in_stack_units(energies, units: str, stack_units: str, name: str) -> np.ndarray:
    """``energies`` in the stack's units (eV and keV are converted);
    ValueError when they cannot be."""
    energies = np.asarray(energies, dtype=np.float64)
    given = str(units or "").strip()
    wanted = str(stack_units or "").strip()
    if not given or not wanted or given.casefold() == wanted.casefold():
        return energies
    if given.casefold() in _KEV and wanted.casefold() in _KEV:
        return energies * _KEV[given.casefold()] / _KEV[wanted.casefold()]
    raise ValueError(f"{name}: its energies are in {given}, the stack's in {wanted}.")


@dataclass(eq=False)
class ReferenceRow:
    """A reference as the window holds it, before it is checked."""

    name: str
    energies: np.ndarray
    values: np.ndarray
    kind: str = "od"
    density: float = 0.0  # g/cm³; 0: not given
    shift: float = 0.0  # eV
    source: str = ""
    use: bool = True
    color: str = COLORS[0]
    units: str = ""  # of its energies and shift: the stack's when added
    key: int = field(default_factory=count().__next__)  # its name in the legend goes with it

    def reference(self, stack_units: str = "") -> sf.Reference:
        """The reference, in the stack's units (eV and keV are converted);
        ValueError when it cannot be."""
        scale = float(in_stack_units([1.0], self.units, stack_units, self.name)[0])
        return sf.Reference(
            name=self.name,
            energies=self.energies * scale,
            values=self.values,
            kind=self.kind,
            density=self.density if self.kind == "mass" and self.density > 0 else None,
            shift=self.shift * scale,
            source=self.source,
        )


class _ShiftSpin(QDoubleSpinBox):
    """An energy shift, its sign always shown (+0.30 eV)."""

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt API)
        text = self.locale().toString(float(value), "f", self.decimals())
        return text if text.startswith(("-", "+", "−")) else "+" + text


class ReferenceFitWindow(QMainWindow):
    """The references, a try on the ROI and the options of the fit."""

    fit_requested = pyqtSignal()
    roi_requested = pyqtSignal()  # Try ROI or From ROI with no ROI drawn

    def __init__(
        self,
        parent=None,
        *,
        item_for: Callable[[str], object],
        roi_spectrum: Callable[[str], tuple[np.ndarray, dict] | None],
        spectra: Callable[[], list[tuple[str, str]]],
        spectrum_for: Callable[[str], tuple[str, np.ndarray, np.ndarray, str, str, str | None]],
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Reference fit")
        self._item_for = item_for
        self._roi_spectrum = roi_spectrum
        self._spectra = spectra
        self._spectrum_for = spectrum_for
        self._target_id: str | None = None
        self._rows: list[ReferenceRow] = []
        self._running = 0
        self._folder_edited = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self.refresh_try)

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(8)
        heading = QLabel("Fit every pixel with known spectra")
        set_label_role(heading, "heading")
        outer.addWidget(heading)
        self.lbl_target = plain_label()
        set_label_role(self.lbl_target, "hint")
        wrap_without_widening(self.lbl_target)
        outer.addWidget(self.lbl_target)

        middle = QHBoxLayout()
        middle.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(6)
        self.table = QTableWidget(0, len(COLUMNS))
        show_tick_boxes(self.table)
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(130)
        self.table.setToolTip(
            "Tick the references to fit; double-click a name to change it. "
            "Drop saved spectra here from the Data Browser."
        )
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        accept_dataset_drops_on(self.table, self._droppable, self.add_datasets)
        left.addWidget(self.table, stretch=1)
        buttons = QHBoxLayout()
        self.btn_add_file = QPushButton("Add file…")
        self.btn_add_file.setToolTip(
            "Text files with an energy and a value on each line (titles and "
            "comments are left out)"
        )
        self.btn_from_roi = QPushButton("From ROI")
        self.btn_from_roi.setToolTip(
            "The OD spectrum of the ROI on the stack: draw it on an area of "
            "only one material"
        )
        self.btn_from_dataset = QPushButton("From Data Browser")
        self.btn_from_dataset.setToolTip("A saved spectrum (or drag spectra onto the list)")
        self.btn_remove = QPushButton("Remove")
        for button in (self.btn_add_file, self.btn_from_roi, self.btn_from_dataset, self.btn_remove):
            buttons.addWidget(button)
        buttons.addStretch(1)
        left.addLayout(buttons)
        kinds = QLabel(
            "Kind: OD of 1 nm and μ/ρ with the density give the thickness in "
            "nm; an OD spectrum (such as an area of only that material) gives "
            "how much of it, 1 = as much as there. Shift moves a reference "
            "measured elsewhere onto the stack's energies."
        )
        set_label_role(kinds, "hint")
        wrap_without_widening(kinds)
        left.addWidget(kinds)

        options = QGridLayout()
        options.setHorizontalSpacing(8)
        options.setVerticalSpacing(6)
        options.addWidget(QLabel("Amounts"), 0, 0)
        self.chk_nonnegative = QCheckBox("Not negative")
        self.chk_nonnegative.setToolTip(
            "No pixel gets a negative amount of a reference (non-negative "
            "least squares, as aXis2000's stack fit)"
        )
        self.chk_offset = QCheckBox("Constant offset in each pixel")
        self.chk_offset.setToolTip(
            "A constant OD in each pixel besides the references: what the "
            "references leave out at every energy (other elements, I₀ errors)"
        )
        options.addWidget(self.chk_nonnegative, 0, 1)
        options.addWidget(self.chk_offset, 0, 2, 1, 3)
        self.chk_errors = QCheckBox("Error maps")
        self.chk_errors.setToolTip(
            "One more map for each reference, in the same folder: the standard "
            "error of its amount in every pixel, from how far the pixel's OD "
            "lies from the fit. An amount below twice its error may be noise. "
            "Only for optical densities: for intensities it is wrong"
        )
        # The Mac lays check boxes out by a narrower rectangle than they draw in.
        self.chk_errors.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
        options.addWidget(QLabel("Energies"), 1, 0)
        self.spin_low = CompactDoubleSpinBox(significant_digits=9)
        self.spin_high = CompactDoubleSpinBox(significant_digits=9)
        for spin in (self.spin_low, self.spin_high):
            spin.setDecimals(ENERGY_DECIMALS)
            spin.setRange(0.0, 1e6)
            spin.setSingleStep(0.5)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.schedule_try)
        self.spin_low.setToolTip("Fit from this energy")
        self.spin_high.setToolTip("Fit up to this energy")
        self.btn_all_energies = QPushButton("All")
        self.btn_all_energies.setToolTip("Every energy of the stack")
        options.addWidget(self.spin_low, 1, 1)
        options.addWidget(QLabel("to"), 1, 2)
        options.addWidget(self.spin_high, 1, 3)
        options.addWidget(self.btn_all_energies, 1, 4)
        options.addWidget(QLabel("Save in"), 2, 0)
        self.edit_folder = QLineEdit()
        self.edit_folder.setToolTip("The new folder that gets the maps")
        self.edit_folder.textEdited.connect(self._folder_text_edited)
        options.addWidget(self.edit_folder, 2, 1, 1, 3)
        options.addWidget(self.chk_errors, 2, 4)
        options.setColumnStretch(5, 1)
        left.addLayout(options)
        middle.addLayout(left, stretch=3)

        self.plot_box = QGroupBox("Try ROI: the ROI's OD and its fit")
        plot_layout = QVBoxLayout(self.plot_box)
        self.plot_widget = pg.PlotWidget(axisItems=look_axes())
        apply_plot_theme(self.plot_widget)
        add_corner_copy_button(self.plot_widget)
        self.plot_widget.setMinimumSize(300, 226)
        plot = self.plot_widget.getPlotItem()
        show_grid(plot)
        plot.setLabel("left", "OD")
        plot.getAxis("left").enableAutoSIPrefix(False)
        plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.legend = plot.addLegend(offset=(-6, 6), labelTextSize="9pt")
        self._show_all = plot.autoRange
        self.look = GraphLook(self, plot, autoscale=lambda: self._show_all(), legend=self.legend)
        plot_layout.addWidget(self.plot_widget, stretch=1)
        self.lbl_try = plain_label()
        set_label_role(self.lbl_try, "hint")
        wrap_without_widening(self.lbl_try)
        # Two lines have room: in a low window they lay over the axis title.
        self.lbl_try.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        line = self.lbl_try.fontMetrics().lineSpacing()
        self.lbl_try.setMinimumHeight(2 * line)
        plot_layout.addWidget(self.lbl_try)
        middle.addWidget(self.plot_box, stretch=2)
        # And one line for the text below, which takes two in a narrow window.
        middle.addStrut(self.plot_box.minimumSizeHint().height() + line)
        outer.addLayout(middle, stretch=1)

        self.lbl_maps = plain_label()
        set_label_role(self.lbl_maps, "hint")
        wrap_without_widening(self.lbl_maps)
        outer.addWidget(self.lbl_maps)
        self.lbl_status = plain_label()
        set_label_role(self.lbl_status, "warning")
        wrap_without_widening(self.lbl_status)
        self.lbl_status.hide()
        outer.addWidget(self.lbl_status)
        self.button_box = QDialogButtonBox()
        self.btn_fit = self.button_box.addButton("Fit all", QDialogButtonBox.ButtonRole.AcceptRole)
        self.btn_fit.setDefault(True)
        self.btn_fit.setToolTip(
            "Fit every pixel in the background (Window > Background Tasks); "
            "the maps go to a new folder"
        )
        self.btn_close = self.button_box.addButton("Close", QDialogButtonBox.ButtonRole.RejectRole)
        self.btn_try = self.button_box.addButton("Try ROI", QDialogButtonBox.ButtonRole.ActionRole)
        self.btn_try.setToolTip(
            "Fit the ROI's spectrum and draw each reference's part; with no "
            "ROI, draw one on the stack first"
        )
        outer.addWidget(self.button_box)
        self.setCentralWidget(central)
        self.resize(1080, 600)

        settings = app_settings()
        self.chk_nonnegative.setChecked(_setting_bool(settings, "nonnegative", True))
        self.chk_offset.setChecked(_setting_bool(settings, "offset", False))
        self.chk_errors.setChecked(_setting_bool(settings, "errors", False))
        self.chk_nonnegative.toggled.connect(lambda on: self._option_changed("nonnegative", on))
        self.chk_offset.toggled.connect(lambda on: self._option_changed("offset", on))
        self.chk_errors.toggled.connect(lambda on: self._option_changed("errors", on))
        self.btn_add_file.clicked.connect(lambda _checked=False: self.choose_files())
        self.btn_from_roi.clicked.connect(lambda _checked=False: self.add_from_roi())
        self.btn_from_dataset.clicked.connect(lambda _checked=False: self._show_dataset_menu())
        self.btn_remove.clicked.connect(lambda _checked=False: self.remove_selected())
        self.btn_all_energies.clicked.connect(lambda _checked=False: self.use_all_energies())
        self.btn_fit.clicked.connect(lambda _checked=False: self.fit_requested.emit())
        self.btn_close.clicked.connect(lambda _checked=False: self.close())
        self.btn_try.clicked.connect(lambda _checked=False: self.try_roi())
        self.set_target(None)

    # ------------------------------------------------------------ target
    @property
    def target_id(self) -> str | None:
        return self._target_id

    def target_item(self):
        """The OD stack's dataset, or None (none chosen, or it is gone)."""
        if not self._target_id:
            return None
        item = self._item_for(self._target_id)
        if item is None or getattr(item, "stack", None) is None:
            return None
        return item

    def stack_energies(self) -> np.ndarray | None:
        item = self.target_item()
        if item is None:
            return None
        return np.asarray(item.stack.z_coords, dtype=np.float64).reshape(-1)

    def stack_units(self) -> str:
        item = self.target_item()
        if item is None:
            return ""
        return str(item.stack.axis_units("z") or "").strip()

    def set_target(self, item_id: str | None) -> None:
        """Fit this dataset (an OD stack); the references stay."""
        changed = (item_id or None) != self._target_id
        self._target_id = str(item_id) if item_id else None
        if changed:
            self.use_all_energies(refresh=False)
            if not self._folder_edited:
                item = self.target_item()
                self.edit_folder.setText(f"{item.name} reference fit" if item is not None else "")
        self.refresh_target()

    def refresh_target(self) -> None:
        """Say what the target is (it may have changed or gone)."""
        item = self.target_item()
        energies = self.stack_energies()
        units = self.stack_units()
        if item is None:
            text = (
                "No OD stack: bring the window of an OD stack to the front, "
                "then press Reference fit… in the STXM tab."
                if self._target_id is None
                else "The OD stack is gone: bring another to the front and press Reference fit… again."
            )
            self.lbl_target.setText(text)
        else:
            stack = item.stack
            rows, columns = stack.data.shape[-2:]
            what = "optical density" if is_optical_density(stack) else "not made by Calculate OD: fit optical densities"
            span = ""
            if energies is not None and energies.size:
                span = f" ({_number(np.nanmin(energies))}–{_number(np.nanmax(energies))} {units})".replace(" )", ")")
            self.lbl_target.setText(
                f"Target: {item.name} — {what}, {stack.n_images} energies{span}, {columns} × {rows} pixels"
            )
            self.lbl_target.setToolTip(item.name)
            self._set_energy_limits(energies, units)
        for row in self._rows:  # their units, if they had none
            self._show_row(row)
        self._update_buttons()
        self._update_maps_text()
        self.schedule_try()

    def _set_energy_limits(self, energies, units: str) -> None:
        if energies is None or not np.any(np.isfinite(energies)):
            return
        low, high = float(np.nanmin(energies)), float(np.nanmax(energies))
        suffix = f" {units}" if units else ""
        # Boxes that spanned every energy stay at All when the energies
        # change (a SetScale, a layer added): clamped, they silently left
        # the new end energies out of the fit.
        chosen = sorted((self.spin_low.value(), self.spin_high.value()))
        was_all = (
            chosen[0] <= self.spin_low.minimum()
            and chosen[1] >= self.spin_low.maximum()
        )
        for spin, end in ((self.spin_low, low), (self.spin_high, high)):
            if after_typing(spin, self.refresh_target):
                continue
            with signals_blocked(spin):
                value = spin.value()
                # In other units now (a new energy scale): 704 eV became the
                # last energy of a stack in keV, and nothing was left to fit.
                with suppress(ValueError):
                    value = float(in_stack_units([value], spin.suffix(), units, "")[0])
                spin.setDecimals(energy_decimals(units))
                spin.setSingleStep(0.0005 if is_kev(units) else 0.5)
                spin.setRange(low, high)
                spin.setSuffix(suffix)
                spin.setValue(end if was_all else min(max(value, low), high))

    def use_all_energies(self, *, refresh: bool = True) -> None:
        energies = self.stack_energies()
        if energies is None or not np.any(np.isfinite(energies)):
            return
        self._set_energy_limits(energies, self.stack_units())
        low, high = float(np.nanmin(energies)), float(np.nanmax(energies))
        with signals_blocked(self.spin_low), signals_blocked(self.spin_high):
            self.spin_low.setValue(low)
            self.spin_high.setValue(high)
        if refresh:
            self.schedule_try()

    def energy_range(self) -> tuple[float, float] | None:
        """The energies chosen, or None for all of them (an energy that
        the boxes show rounded counts as in the range)."""
        energies = self.stack_energies()
        low, high = self._ends_shown()
        slack = ENERGY_SLACK * 10.0 ** (ENERGY_DECIMALS - self.spin_low.decimals())
        low, high = low - slack, high + slack
        if energies is None or not np.any(np.isfinite(energies)):
            return (low, high)
        if low <= float(np.nanmin(energies)) and high >= float(np.nanmax(energies)):
            return None
        return (low, high)

    def _ends_shown(self) -> tuple[float, float]:
        low, high = sorted((float(self.spin_low.value()), float(self.spin_high.value())))
        return low, high

    def folder_name(self) -> str:
        item = self.target_item()
        fallback = f"{item.name} reference fit" if item is not None else "reference fit"
        return self.edit_folder.text().strip() or fallback

    def _folder_text_edited(self, _text: str) -> None:
        self._folder_edited = bool(self.edit_folder.text().strip())

    # -------------------------------------------------------- references
    def rows(self) -> list[ReferenceRow]:
        return list(self._rows)

    def references(self) -> list[sf.Reference]:
        """The ticked references, checked; ValueError says what is wrong."""
        used = [row for row in self._rows if row.use]
        if not used:
            raise ValueError(
                "Tick at least one reference (Add file…, From ROI or From Data Browser)."
            )
        names = [row.name.casefold() for row in used]
        twice = sorted({row.name for row in used if names.count(row.name.casefold()) > 1})
        if twice:
            raise ValueError(f"Two references are named {twice[0]}: rename one (double-click it).")
        stack_units = self.stack_units()
        return [row.reference(stack_units) for row in used]

    def fit_options(self) -> dict:
        span = self.energy_range()
        return {
            "nonnegative": self.chk_nonnegative.isChecked(),
            "offset": self.chk_offset.isChecked(),
            "errors": self.chk_errors.isChecked(),
            "energy_range": span,
            "energies_chosen": None if span is None else self._ends_shown(),
        }

    def _unique_name(self, name: str) -> str:
        base = str(name).strip() or "reference"
        taken = {row.name.casefold() for row in self._rows}
        chosen, number = base, 2
        while chosen.casefold() in taken:
            chosen, number = f"{base} {number}", number + 1
        return chosen

    def _next_color(self) -> str:
        used = [row.color for row in self._rows]
        for color in COLORS:
            if color not in used:
                return color
        return COLORS[len(self._rows) % len(COLORS)]

    def add_reference(
        self,
        name: str,
        energies,
        values,
        *,
        kind: str | None = None,
        density: float = 0.0,
        shift: float = 0.0,
        source: str = "",
        use: bool = True,
        units: str | None = None,
    ) -> ReferenceRow:
        """Add a reference (its kind guessed from its values when not
        given), its energies and shift in ``units`` (by default the
        stack's); ValueError when it holds no spectrum."""
        kind = kind if kind in KIND_LABELS else guess_kind(values)
        # Cleaned as the fit will take it (sorted, finite, ≥ 2 energies).
        cleaned = sf.Reference(str(name) or "reference", energies, values, kind="od")
        row = ReferenceRow(
            name=self._unique_name(name),
            energies=cleaned.points()[0],
            values=cleaned.points()[1],
            kind=kind,
            density=max(0.0, float(density or 0.0)),
            shift=float(shift or 0.0),
            source=str(source),
            use=bool(use),
            color=self._next_color(),
            units=str(units if units is not None else self.stack_units()).strip(),
        )
        self._rows.append(row)
        self._add_table_row(row)
        self._references_changed()
        return row

    def _add_table_row(self, row: ReferenceRow) -> None:
        table = self.table
        index = table.rowCount()
        with signals_blocked(table):
            table.insertRow(index)
            name = QTableWidgetItem(row.name)
            name.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEditable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            name.setCheckState(Qt.CheckState.Checked if row.use else Qt.CheckState.Unchecked)
            name.setForeground(QColor(row.color))
            name.setToolTip(row.source or row.name)
            table.setItem(index, 0, name)
            energies = QTableWidgetItem()
            energies.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            table.setItem(index, 4, energies)
        kind = QComboBox()
        for key, label in KIND_LABELS.items():
            kind.addItem(label, key)
            kind.setItemData(kind.count() - 1, KIND_TIPS[key], Qt.ItemDataRole.ToolTipRole)
        kind.setCurrentIndex(kind.findData(row.kind))
        kind.setToolTip(KIND_TIPS[row.kind])
        density = CompactDoubleSpinBox(significant_digits=5)
        density.setRange(0.0, 30.0)
        density.setDecimals(3)
        density.setSingleStep(0.1)
        density.setSuffix(" g/cm³")
        density.setSpecialValueText("—")
        density.setKeyboardTracking(False)
        density.setValue(row.density)
        density.setToolTip("The density of the material, for μ/ρ")
        density.setMinimumWidth(density.fontMetrics().horizontalAdvance("00.000 g/cm³") + 34)
        shift = _ShiftSpin()  # its units and steps: _show_row
        shift.setKeyboardTracking(False)
        shift.setToolTip("Added to the reference's energies")
        for widget in (kind, density, shift):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        table.setCellWidget(index, 1, kind)
        table.setCellWidget(index, 2, density)
        table.setCellWidget(index, 3, shift)
        kind.currentIndexChanged.connect(lambda _index, r=row: self._kind_changed(r))
        density.valueChanged.connect(lambda value, r=row: self._density_changed(r, value))
        shift.valueChanged.connect(lambda value, r=row: self._shift_changed(r, value))
        self._show_row(row)

    def _index_of(self, row: ReferenceRow) -> int:
        for index, candidate in enumerate(self._rows):
            if candidate is row:
                return index
        return -1

    def _show_row(self, row: ReferenceRow) -> None:
        """The cells that follow the row's settings."""
        index = self._index_of(row)
        if index < 0:
            return
        density = self.table.cellWidget(index, 2)
        if density is not None:
            density.setEnabled(row.kind == "mass")
        kind = self.table.cellWidget(index, 1)
        if kind is not None:
            kind.setToolTip(KIND_TIPS[row.kind])
        units = row.units or self.stack_units() or "eV"
        shift = self.table.cellWidget(index, 3)
        if shift is not None and shift.suffix() != f" {units}":  # new units
            # (Without a stack the box said eV: +0.50 eV became +0.05 keV,
            # the largest shift, when the stack was one in keV.)
            with suppress(ValueError):
                row.shift = float(in_stack_units([row.shift], shift.suffix(), units, row.name)[0])
            kev = is_kev(units)
            with signals_blocked(shift):
                shift.setDecimals(5 if kev else 2)
                shift.setRange(*((-0.05, 0.05) if kev else (-50.0, 50.0)))
                shift.setSingleStep(0.00005 if kev else 0.05)
                shift.setSuffix(f" {units}")
                shift.setValue(row.shift)
            row.shift = float(shift.value())  # as the box shows it
        low, high = row.energies[0] + row.shift, row.energies[-1] + row.shift
        item = self.table.item(index, 4)
        if item is not None:
            with signals_blocked(self.table):
                item.setText(f"{_number(low)}–{_number(high)} {units}")

    def _kind_changed(self, row: ReferenceRow) -> None:
        index = self._index_of(row)
        combo = self.table.cellWidget(index, 1) if index >= 0 else None
        if combo is None:
            return
        row.kind = str(combo.currentData() or "od")
        self._show_row(row)
        self._references_changed()

    def _density_changed(self, row: ReferenceRow, value: float) -> None:
        row.density = max(0.0, float(value))
        self._references_changed()

    def _shift_changed(self, row: ReferenceRow, value: float) -> None:
        row.shift = float(value)
        self._show_row(row)
        self._references_changed()

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0 or not 0 <= item.row() < len(self._rows):
            return
        row = self._rows[item.row()]
        row.use = item.checkState() == Qt.CheckState.Checked
        name = item.text().strip()
        if not name:  # an empty name: keep the old one
            with signals_blocked(self.table):
                item.setText(row.name)
        else:
            row.name = name
        self._references_changed()

    def remove_selected(self) -> None:
        indexes = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for index in indexes:
            if 0 <= index < len(self._rows):
                self.table.removeRow(index)
                del self._rows[index]
        if indexes:
            self._references_changed()

    def clear_references(self) -> None:
        self.table.setRowCount(0)
        self._rows.clear()
        self._references_changed()

    def _references_changed(self) -> None:
        self._update_buttons()
        self._update_maps_text()
        self.schedule_try()

    # ------------------------------------------------------------ adding
    def choose_files(self) -> None:
        paths, _selected = QFileDialog.getOpenFileNames(
            self, "Reference spectra", "", FILE_FILTER
        )
        if paths:
            self.add_files(paths)

    def add_files(self, paths) -> list[ReferenceRow]:
        """Add a reference per file; the files that hold no spectrum are
        named in the window."""
        added, problems = [], []
        for path in paths:
            try:
                energies, values = sf.read_reference_file(path)
                units = self._file_units(energies)
                added.append(
                    self.add_reference(
                        Path(path).stem, energies, values, source=str(path), units=units
                    )
                )
                if units is not None:
                    problems.append(
                        f"{Path(path).stem}: energies taken in {units}; in "
                        f"{self.stack_units()} they miss the stack's."
                    )
                problems.append(self._missing_text(added[-1]))
            except ValueError as exc:
                problems.append(str(exc))
        self.show_status(" ".join(filter(None, problems)))
        return added

    def _missing_text(self, row: ReferenceRow) -> str:
        return sf.Reference(row.name, row.energies, row.values).missing_text(row.units)

    def _file_units(self, energies) -> str | None:
        """eV or keV when a file's energies meet the stack's only in the
        other of the two (tables such as CXRO's are in eV, a stack may be
        in keV); None: the stack's units."""
        stack, stack_units = self.stack_energies(), self.stack_units()
        if stack is None or not np.any(np.isfinite(stack)) or stack_units.casefold() not in _KEV:
            return None
        low, high = float(np.nanmin(stack)), float(np.nanmax(stack))

        def meets(values) -> bool:
            return bool(np.nanmin(values) <= high and np.nanmax(values) >= low)

        if meets(energies):
            return None
        other = "eV" if is_kev(stack_units) else "keV"
        return other if meets(in_stack_units(energies, other, stack_units, "")) else None

    def add_from_roi(self) -> ReferenceRow | None:
        """The OD spectrum of the ROI on the stack, as a reference (an OD
        spectrum: its map is 1 where the stack is as the ROI)."""
        item = self.target_item()
        energies = self.stack_energies()
        if item is None or energies is None:
            self.show_status("Choose the OD stack first (Reference fit… with its window in front).")
            return None
        found = self._roi_spectrum(item.item_id)
        if found is None:
            self.show_status(
                f"Draw an ROI on {item.name} first: an area of only one material. "
                "Its OD spectrum becomes the reference."
            )
            self.roi_requested.emit()
            return None
        spectrum, info = found
        number = 1
        taken = {row.name.casefold() for row in self._rows}
        while f"area {number}" in taken:
            number += 1
        try:
            row = self.add_reference(
                f"Area {number}",
                energies,
                spectrum,
                kind="od",
                source=f"ROI on {item.name} ({int(info.get('pixels', 0))} pixels)",
            )
        except ValueError as exc:
            self.show_status(f"The ROI on {item.name} has no spectrum: {exc}")
            return None
        self.show_status(self._missing_text(row))
        return row

    def _droppable(self, ids: list[str]) -> list[str]:
        offered = {str(item_id) for _label, item_id in self._spectra()}
        return [item_id for item_id in ids if str(item_id) in offered]

    def add_datasets(self, ids) -> list[ReferenceRow]:
        added, problems = [], []
        for item_id in ids:
            try:
                added.append(self.add_dataset(item_id))
                problems.append(self._missing_text(added[-1]))
            except ValueError as exc:
                problems.append(str(exc))
        self.show_status(" ".join(filter(None, problems)))
        return added

    def add_dataset(self, item_id: str) -> ReferenceRow:
        """A saved spectrum as a reference; ValueError when it cannot be."""
        name, energies, values, units, path, kind = self._spectrum_for(str(item_id))
        stack_units = self.stack_units()
        energies = in_stack_units(energies, units, stack_units, name)
        return self.add_reference(
            name, energies, values, kind=kind, source=path or name, units=stack_units or units
        )

    def dataset_menu(self) -> QMenu:
        """The saved spectra, to add one."""
        menu = QMenu(self)
        choices = self._spectra()
        if not choices:
            action = menu.addAction("No saved spectra: save an OD spectrum or a Z-profile first")
            action.setEnabled(False)
        for label, item_id in choices:
            menu.addAction(menu_text(str(label)), lambda i=str(item_id): self.add_datasets([i]))
        return menu

    def _show_dataset_menu(self) -> None:
        menu = self.dataset_menu()
        button = self.btn_from_dataset
        menu.exec(button.mapToGlobal(QPoint(0, button.height())))
        menu.deleteLater()

    def load_fit(self, record: dict) -> int:
        """The references and options of a fit a map remembers (its
        record); how many references came back."""
        rows = []
        for entry in record.get("references") or []:
            if not isinstance(entry, dict):
                continue
            try:
                rows.append(sf.Reference.from_record(entry))
            except (TypeError, ValueError):
                continue
        if not rows:
            return 0
        self.clear_references()
        for reference in rows:
            self.add_reference(
                reference.name,
                *reference.points(),
                kind=reference.kind,
                density=float(reference.density or 0.0),
                shift=reference.shift,
                source=reference.source,
                # The units of the stack it was fitted on.
                units=str(record.get("z_units") or "").strip() or None,
            )
        with signals_blocked(self.chk_nonnegative), signals_blocked(self.chk_offset), signals_blocked(self.chk_errors):
            self.chk_nonnegative.setChecked(bool(record.get("nonnegative", True)))
            self.chk_offset.setChecked(bool(record.get("offset", False)))
            self.chk_errors.setChecked(bool(record.get("errors", False)))
        span = record.get("energies_chosen", record.get("energy_range"))
        if span is None:
            self.use_all_energies(refresh=False)
        if isinstance(span, (list, tuple)) and len(span) == 2:
            with signals_blocked(self.spin_low), signals_blocked(self.spin_high), suppress(ValueError):
                low, high = in_stack_units(span, record.get("z_units"), self.stack_units(), "The fit")
                self.spin_low.setValue(float(low))
                self.spin_high.setValue(float(high))
        self._update_maps_text()  # the offset may have changed
        self.schedule_try()
        return len(rows)

    # --------------------------------------------------------------- try
    def try_roi(self) -> None:
        """Fit the ROI now; with no ROI on the stack, ask for one."""
        item = self.target_item()
        if item is not None and self._roi_spectrum(item.item_id) is None:
            self.roi_requested.emit()
        self.refresh_try()

    def roi_changed(self, item_id: str) -> None:
        """The ROI on ``item_id`` moved: draw the try again if it is the
        target."""
        if self._target_id is not None and str(item_id) == self._target_id:
            self.schedule_try()

    def schedule_try(self, *_args) -> None:
        self._timer.start()

    def refresh_look(self) -> None:
        """The try in the colours of the current appearance, at its zoom."""
        view = self.plot_widget.getPlotItem().getViewBox()
        zoom = view.getState()
        self.refresh_try()
        view.setState(zoom)

    def refresh_try(self) -> None:
        """Draw the ROI's OD, each reference's part and the fit (or, with
        no ROI, the references themselves)."""
        self._timer.stop()
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.look.show_legend([])
        rows = []

        def draw(y, key: str, name: str, **style) -> None:
            """A curve, with its key and name in the legend, which makes HTML
            of the name itself: the curve's own is the one Export… writes."""
            rows.append((plot.plot(energies, y, name=name, **style), key, name))
            self.look.show_legend(rows)

        self._show_all = plot.autoRange
        # An ROI's fit fixed the ranges (room for the legend): follow the
        # curves again unless it does so once more.
        plot.enableAutoRange()
        item = self.target_item()
        energies = self.stack_energies()
        units = self.stack_units()
        plot.setLabel("bottom", "Photon energy", units=units or None)
        if item is None or energies is None:
            self.lbl_try.setText("")
            return
        span = self.energy_range()
        if span is not None:
            plot.addItem(
                pg.LinearRegionItem(
                    values=span, movable=False, brush=pg.mkBrush(_alpha(tokens().accent, 22)),
                    pen=pg.mkPen(None),
                )
            )
        found = self._roi_spectrum(item.item_id)
        used = [row for row in self._rows if row.use]
        if found is None:
            for row in used:
                try:
                    values = row.reference(units).at(energies)
                except ValueError:
                    continue
                peak = np.nanmax(np.abs(values)) if np.any(np.isfinite(values)) else 0.0
                if peak > 0:
                    draw(
                        values / peak, f"reference {row.key}", f"{row.name} (scaled)",
                        pen=pg.mkPen(row.color, width=2), connect="finite",
                    )
            self.lbl_try.setText(
                f"Draw an ROI on {item.name} (Try ROI) to see its fit here. "
                + ("The references are drawn scaled to 1." if used else "")
            )
            return
        spectrum, info = found
        foreground = tokens().plot_fg
        draw(
            spectrum, "roi", f"ROI ({int(info.get('pixels', 0))} px)",
            pen=None, symbol="o", symbolSize=4, symbolBrush=foreground, symbolPen=None,
        )
        try:
            references = self.references()
            options = self.fit_options()
            fit = sf.fit_references(
                np.asarray(spectrum, dtype=np.float64)[:, None, None],
                energies,
                references,
                nonnegative=options["nonnegative"],
                offset=options["offset"],
                energy_range=options["energy_range"],
            )
        except ValueError as exc:
            self.lbl_try.setText(str(exc))
            return
        if fit.pixels_without_value:
            self.lbl_try.setText("The ROI has no value at some of the energies fitted.")
            return
        total = np.zeros(energies.size)
        parts = []
        amounts = fit.maps[:, 0, 0]
        scale = float(np.max(np.abs(amounts))) if amounts.size else 0.0
        for reference, row, amount in zip(references, used, amounts):
            part = reference.at(energies) * float(amount)
            part[~fit.used] = np.nan
            total += np.nan_to_num(part)
            label = _amount_text(reference, float(amount), scale)
            parts.append(label)
            draw(part, f"reference {row.key}", label, pen=pg.mkPen(row.color, width=2), connect="finite")
        if fit.offset is not None:
            offset = float(fit.offset[0, 0])
            total += offset
            level = np.where(fit.used, offset, np.nan)
            draw(
                level, "offset", f"offset {offset:.3g}", connect="finite",
                pen=pg.mkPen(tokens().muted, width=1.5, style=Qt.PenStyle.DashLine),
            )
            parts.append(f"offset {offset:.3g}")
        total[~fit.used] = np.nan
        residual = float(fit.residual[0, 0])
        draw(total, "fit", f"fit, residual {residual:.2g}", pen=pg.mkPen(foreground, width=2), connect="finite")
        self._show_all = lambda: self._leave_room_for_the_legend(energies, [spectrum, total], len(parts) + 2)
        self._show_all()
        self.look.put_ranges()
        self.lbl_try.setText(
            f"ROI, {int(info.get('pixels', 0))} pixels: " + ", ".join(parts)
            + f"; residual {residual:.2g} (RMS OD)."
        )

    def _leave_room_for_the_legend(self, energies, curves, entries: int) -> None:
        """Show all the curves, with room above them for the legend (its
        ``entries`` lines) at the top right."""
        values = np.concatenate([np.asarray(curve, dtype=np.float64).ravel() for curve in curves])
        values = values[np.isfinite(values)]
        x = np.asarray(energies, dtype=np.float64)
        x = x[np.isfinite(x)]
        if not values.size or not x.size:
            return
        low, high = min(0.0, float(values.min())), float(values.max())
        span = (high - low) or 1.0
        plot = self.plot_widget.getPlotItem()
        plot.setXRange(float(x.min()), float(x.max()), padding=0.02)
        plot.setYRange(low, high + span * min(1.2, 0.12 * entries + 0.1), padding=0.02)

    # ------------------------------------------------------------- state
    def set_running(self, running: bool) -> None:
        """A Fit all runs (or the last one ended)."""
        self._running = max(0, self._running + (1 if running else -1))
        self.btn_fit.setText("Fitting…" if self._running else "Fit all")
        self._update_buttons()

    def show_status(self, text: str) -> None:
        self.lbl_status.setText(str(text))
        self.lbl_status.setToolTip(str(text))
        self.lbl_status.setVisible(bool(str(text).strip()))

    def show_saved(self, text: str) -> None:
        """What the last Fit all saved."""
        self.show_status("")
        self.lbl_maps.setText(str(text))
        self.lbl_maps.setToolTip(str(text))

    def _update_buttons(self) -> None:
        has_target = self.target_item() is not None
        self.btn_from_roi.setEnabled(has_target)
        self.btn_try.setEnabled(has_target)
        self.btn_remove.setEnabled(bool(self.table.selectedIndexes()))
        self.btn_fit.setEnabled(
            has_target and any(row.use for row in self._rows) and not self._running
        )

    def _update_maps_text(self) -> None:
        used = [row for row in self._rows if row.use]
        if not used:
            self.lbl_maps.setText(
                "Add the spectra of the materials in the stack: Add file…, From "
                "ROI, or From Data Browser (or drag saved spectra onto the list)."
            )
            return
        thick = [row.name for row in used if row.kind in ("od1", "mass")]
        share = [row.name for row in used if row.kind == "od"]
        parts = []
        if thick:
            parts.append(f"{_joined(thick)} (thickness, nm)")
        if share:
            parts.append(f"{_joined(share)} (amount)")
        text = "Maps of " + ", ".join(parts)
        if self.chk_errors.isChecked():
            text += ", the error of each" if len(used) > 1 else ", its error"
        if self.chk_offset.isChecked():
            text += ", the offset"
        text += (
            " and the residual (RMS OD), saved in a new folder. Fit all runs in "
            "the background (Window > Background Tasks)."
        )
        self.lbl_maps.setText(text)
        self.lbl_maps.setToolTip(text)

    def _option_changed(self, key: str, on: bool) -> None:
        app_settings().setValue(f"{SETTINGS_PREFIX}/{key}", bool(on))
        self._update_maps_text()
        if key != "errors":  # the try is the same with them
            self.schedule_try()


def _setting_bool(settings, key: str, default: bool) -> bool:
    value = settings.value(f"{SETTINGS_PREFIX}/{key}", default)
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "on"}
    return bool(value)


def _number(value: float) -> str:
    return f"{float(value):.6g}"


def _alpha(color: str, alpha: int) -> QColor:
    result = QColor(color)
    result.setAlpha(int(alpha))
    return result


def _amount_text(reference: sf.Reference, amount: float, scale: float = 0.0) -> str:
    """``FeO 20 nm`` or ``Area 1 × 0.46``; an amount a millionth of the
    largest, rounding noise, is 0."""
    if abs(amount) <= 1e-6 * max(scale, 1e-12):
        amount = 0.0
    amount += 0.0  # no "-0"
    if reference.units == "nm":
        return f"{reference.name} {amount:.3g} nm"
    return f"{reference.name} × {amount:.3g}"


def _joined(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]

