"""Analysis > Spectra > Stitch Spectra…: overlapping spectra matched and joined
into one (the calculation: :mod:`pyathina.stitch_spectra`).

The table has one row for each window (a layer of the stack, or a spectrum), the
graph the windows as measured, the matched ones with the stitched spectrum, and
below the differences in the overlaps. One sentence says whether the overlaps
agree. The window takes its spectra again when it comes to the front, so it
follows the line and the energy scale of the XPS profile window, and the
datasets. Nothing is kept in the experiment before **Save Spectrum**.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina import stitch_spectra as st
from pyathina.cursors import wait_cursor
from pyathina.formatting import parse_finite, typed_list, unlike_units
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.profile_operations import PROFILE_CURVE_COLORS
from pyathina.settings import app_settings
from pyathina.theme import apply_plot_theme, is_dark, set_button_role, set_label_role, tokens
from pyathina.ui_features import ElidedLabel, say_in_window, show_tick_boxes, wrap_without_widening

SETTINGS_PREFIX = "stitch/"
WINDOW, FACTOR, OFFSET, SHIFT = range(4)  # the columns
HEADERS = ("Window (eV)", "Factor", "Offset", "Shift (eV)")
MIDDLE = "The one in the middle"
SLOPE_NOTE = (
    "Not in the errors: a detector that is evenly brighter towards one end. It cannot be told from the spectrum."
)


@dataclass
class StitchSource:
    """The spectra to stitch, as they are now."""

    title: str
    windows: list[st.Window]  # in eV
    axis: str  # "Kinetic Energy (eV)"
    # The photon energy of each window, where the lines move with it (else empty).
    photon: list[float | None] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    record: dict = field(default_factory=dict)  # for the history: the line and its calibration
    keep: object = None  # what the caller needs to save the result
    ids: list = field(default_factory=list)  # which spectrum each window is, wherever it stands
    units: list[str] = field(default_factory=list)  # of the values of each window ("": not known)

    def __post_init__(self) -> None:
        if not self.ids:  # by their number
            self.ids = list(range(len(self.windows)))

    def same_as(self, other: StitchSource | None) -> bool:
        return (
            other is not None
            and (self.title, self.axis, self.photon, self.units, self.notes, len(self.windows))
            == (other.title, other.axis, other.photon, other.units, other.notes, len(other.windows))
            and all(
                one.name == two.name
                and np.array_equal(one.energy, two.energy) and np.array_equal(one.values, two.values)
                and np.array_equal(one.broken, two.broken)
                for one, two in zip(self.windows, other.windows)
            )
        )

    def warnings(self, used: list[int]) -> list[str]:
        """What is said in orange of the windows that are used."""
        said = []
        if len({round(self.photon[k], 6) for k in used if self.photon and self.photon[k]}) > 1:
            which = "spectra" if self.windows[0].position is None else "layers"
            said.append(f"The {which} have different photon energies: their lines are at different kinetic energies.")
        if units := unlike_units(self.units[k] for k in used if self.units):
            said.append(f"The spectra have different units ({', '.join(units)}): their values are not converted.")
        return said


def places_before(ids: list, before: list) -> list[int | None]:
    """Where each of ``ids`` stood in ``before``. Of as many as before, one
    that is not found was changed and keeps its place; None: a new one."""
    at = {one: place for place, one in enumerate(before)}
    places = [at.get(one) for one in ids]
    if len(ids) != len(before):
        return places
    found = set(places)
    return [
        index if place is None and index not in found else place for index, place in enumerate(places)
    ]


def with_error(value: float, error: float) -> str:
    """A number with as many digits as its error allows: 0.972 ± 0.003."""
    if not error > 0.0:
        return f"{value + 0.0:.4g}".replace("-", "−")
    size = math.floor(math.log10(error))
    digits = min(max(0, (error < 3.0 * 10.0**size) - size), 9)
    return f"{round(value, digits) + 0.0:.{digits}f} ± {error:.{digits}f}".replace("-", "−")


class StitchWindow(QMainWindow):
    """Overlapping spectra, matched and joined."""

    closed = pyqtSignal(object)

    def __init__(
        self,
        take: Callable[[], StitchSource],
        save: Callable[[StitchSource, st.Stitched, dict], str],
        *,
        start_voltages: Callable[[], bool] | None = None,
        parent=None,
    ) -> None:
        """``take`` gives the spectra as they are now (ValueError: why not);
        ``save`` makes the dataset, with its history, and says what it made. ``start_voltages`` asks
        for those of the layers of a stack."""
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Stitch Spectra")
        self.resize(940, 690)
        self._take, self._save = take, save
        self.source: StitchSource | None = None
        self.result: st.Stitched | None = None
        self._ticked: list[bool] = []
        self._filling = False
        settings = app_settings()

        self.lbl_source = ElidedLabel()
        set_label_role(self.lbl_source, "heading")
        self.btn_voltages = QPushButton("Start Voltages…")
        self.btn_voltages.setToolTip("The start voltage of each layer")
        self.btn_voltages.setVisible(start_voltages is not None)
        if start_voltages is not None:
            self.btn_voltages.clicked.connect(lambda: start_voltages() and self.refresh())

        self.table = QTableWidget(0, len(HEADERS))
        show_tick_boxes(self.table)
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setMinimumSize(120, 90)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

        self.cmb_match = self._choice(st.MATCHES, "match", "factor", settings)
        self.cmb_match.setToolTip(
            "What may differ from window to window. All windows are matched\n"
            "together, in all overlaps, each point by its noise."
        )
        self.cmb_join = self._choice(st.JOINS, "join", "soft", settings)
        self.cmb_join.setToolTip(
            "Soft crossover: each window counts less towards its ends, and less\n"
            "where it is noisier. Mean: all count the same."
        )
        self.cmb_fixed = QComboBox()
        self.cmb_fixed.setToolTip(
            "This window keeps its values; the others are matched to it.\nA double-click on a row chooses it too."
        )
        for combo in (self.cmb_match, self.cmb_join, self.cmb_fixed):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.addRow("Match by", self.cmb_match)
        form.addRow("Fixed window", self.cmb_fixed)
        form.addRow("Join", self.cmb_join)

        self.chk_leave_out = QCheckBox("Leave out at each end")
        self.chk_leave_out.setToolTip("The edges of the detector are often darker, or distorted")
        self.spin_leave_out = QSpinBox()
        self.spin_leave_out.setRange(1, 40)
        self.spin_leave_out.setSuffix(" %")
        self.spin_leave_out.setKeyboardTracking(False)
        try:
            self.spin_leave_out.setValue(int(settings.value(SETTINGS_PREFIX + "leave_out", 4)))
        except (TypeError, ValueError):
            self.spin_leave_out.setValue(4)
        leave_out = QHBoxLayout()
        leave_out.addWidget(self.chk_leave_out)
        leave_out.addWidget(self.spin_leave_out)
        leave_out.addStretch(1)
        self.chk_shifts = QCheckBox("Correct small energy shifts")
        self.chk_shifts.setToolTip(
            f"Move a window by up to {st.LARGEST_SHIFT:g} eV where a line in its overlap shows\n"
            "clearly that it is needed. Without a line there, no shift can be found."
        )
        self.chk_sensitivity = QCheckBox("Correct the detector's sensitivity")

        self.lbl_agreement = wrap_without_widening(QLabel())
        self.lbl_agreement.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_notes = wrap_without_widening(QLabel())
        self.lbl_notes.setTextFormat(Qt.TextFormat.PlainText)
        set_label_role(self.lbl_notes, "hint")
        self.btn_save = QPushButton("Save Spectrum")
        set_button_role(self.btn_save, "primary")
        self.btn_save.setToolTip("Save the stitched spectrum as a new dataset, with what was done in its history")

        settings_panel = QWidget()
        column = QVBoxLayout(settings_panel)
        column.setContentsMargins(10, 8, 4, 4)
        column.addWidget(self.lbl_source)
        column.addWidget(self.btn_voltages, alignment=Qt.AlignmentFlag.AlignLeft)
        column.addWidget(self.table, stretch=1)
        column.addLayout(form)
        column.addLayout(leave_out)
        column.addWidget(self.chk_shifts)
        column.addWidget(self.chk_sensitivity)
        column.addWidget(self.lbl_notes)
        # In a small window the panel scrolls (a long remark took the table's
        # room); whether the overlaps agree always stands above Save Spectrum.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Low: the sentence can have ten lines there, and lay over the table.
        scroll.setMinimumSize(settings_panel.minimumSizeHint().width(), 70)
        scroll.setWidget(settings_panel)
        left = QWidget()
        whole = QVBoxLayout(left)
        whole.setContentsMargins(0, 0, 0, 8)
        whole.addWidget(scroll, stretch=1)
        said = QHBoxLayout()
        said.setContentsMargins(10, 0, 4, 0)
        said.addWidget(self.lbl_agreement)
        whole.addLayout(said)
        whole.addWidget(self.btn_save, alignment=Qt.AlignmentFlag.AlignRight)

        self.lbl_key = wrap_without_widening(QLabel())
        self.lbl_key.setTextFormat(Qt.TextFormat.PlainText)
        set_label_role(self.lbl_key, "hint")
        self.plot, self.plot_difference = self._graph("Intensity"), self._graph("Difference")
        self.plot_difference.setLabel("bottom", "Energy (eV)")
        self.plot_difference.setXLink(self.plot)
        above = GraphLook(self, self.plot.getPlotItem())
        self.looks = [above, GraphLook(self, self.plot_difference.getPlotItem(), shares_x=above)]
        right = QWidget()
        graphs = QVBoxLayout(right)
        graphs.setContentsMargins(4, 8, 10, 8)
        graphs.addWidget(self.lbl_key)
        graphs.addWidget(self.plot, stretch=4)
        graphs.addWidget(self.plot_difference, stretch=1)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([400, 540])
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)

        self.cmb_match.currentIndexChanged.connect(lambda: self._chosen("match", self.cmb_match))
        self.cmb_join.currentIndexChanged.connect(lambda: self._chosen("join", self.cmb_join))
        self.cmb_fixed.currentIndexChanged.connect(self.recompute)
        self.table.itemChanged.connect(self._ticks_changed)
        self.table.cellDoubleClicked.connect(self._row_double_clicked)
        self.chk_leave_out.toggled.connect(self.recompute)
        self.spin_leave_out.valueChanged.connect(self._leave_out_changed)
        self.chk_shifts.toggled.connect(self.recompute)
        self.chk_sensitivity.toggled.connect(self.recompute)
        self.btn_save.clicked.connect(self.save)
        self.refresh()

    @staticmethod
    def _choice(choices: dict[str, str], key: str, usual: str, settings) -> QComboBox:
        combo = QComboBox()
        for name, text in choices.items():
            combo.addItem(text, name)
        index = combo.findData(str(settings.value(SETTINGS_PREFIX + key, usual)))
        combo.setCurrentIndex(index if index >= 0 else combo.findData(usual))
        return combo

    @staticmethod
    def _graph(left: str) -> pg.PlotWidget:
        plot = pg.PlotWidget(axisItems=look_axes())
        apply_plot_theme(plot)
        plot.setLabel("left", left)
        plot.setMinimumSize(160, 90)
        axis = plot.getAxis("left")
        axis.enableAutoSIPrefix(False)
        axis.setWidth(66)  # both graphs begin at the same place
        plot.getAxis("bottom").enableAutoSIPrefix(False)
        return plot

    # ------------------------------------------------------------- settings
    def _chosen(self, key: str, combo: QComboBox) -> None:
        app_settings().setValue(SETTINGS_PREFIX + key, combo.currentData())
        self.recompute()

    def _leave_out_changed(self, percent: int) -> None:
        app_settings().setValue(SETTINGS_PREFIX + "leave_out", percent)
        if self.chk_leave_out.isChecked():
            self.recompute()

    def _ticks_changed(self, item: QTableWidgetItem) -> None:
        if not self._filling and item.column() == WINDOW:
            self._ticked[item.row()] = item.checkState() == Qt.CheckState.Checked
            self.recompute()

    def _row_double_clicked(self, row: int, _column: int) -> None:
        self.cmb_fixed.setCurrentIndex(self.cmb_fixed.findData(row))

    # ------------------------------------------------------------- the data
    def refresh(self) -> bool:
        """Take the spectra as they are now; whether they are others."""
        try:
            source = self._take()
        except ValueError as exc:
            self.result = None
            self._show_nothing(str(exc))
            return True
        if source.same_as(self.source) and self.result is not None:
            self.source = source  # its record can be another one
            return False
        # The tick and the choice of the fixed window go with their spectrum.
        places = places_before(source.ids, self.source.ids if self.source is not None else [])
        self._ticked = [place is None or self._ticked[place] for place in places]
        chosen = self.cmb_fixed.currentData()
        chosen = places.index(chosen) if chosen is not None and chosen in places else None
        self.source = source
        self.lbl_source.setText(source.title)
        self.lbl_source.setToolTip(source.title)
        self.plot_difference.setLabel("bottom", source.axis)
        self._filling = True
        try:
            self.cmb_fixed.clear()
            self.cmb_fixed.addItem(MIDDLE, None)
            for index, window in enumerate(source.windows):
                self.cmb_fixed.addItem(f"{st.range_text(window.low, window.high)} eV", index)
            self.cmb_fixed.setCurrentIndex(max(self.cmb_fixed.findData(chosen), 0))
            self.chk_sensitivity.setVisible(self._from_a_line())
        finally:
            self._filling = False
        self.recompute()
        return True

    def _from_a_line(self) -> bool:
        """Layers of a stack, all measured by the same pixels."""
        return all(window.position is not None for window in self.source.windows)

    def recompute(self) -> None:
        if self._filling or self.source is None:
            return
        windows = self.source.windows
        self._offer_sensitivity([window for window, on in zip(windows, self._ticked) if on])
        QApplication.setOverrideCursor(wait_cursor())  # some seconds, for many windows with shifts
        try:
            self.result = st.stitch(
                windows,
                use=self._ticked,
                match=self.cmb_match.currentData(),
                join=self.cmb_join.currentData(),
                fixed=self.cmb_fixed.currentData(),
                leave_out=self.spin_leave_out.value() / 100.0 if self.chk_leave_out.isChecked() else 0.0,
                correct_shifts=self.chk_shifts.isChecked() and self.cmb_match.currentData() != "nothing",
                correct_sensitivity=self.chk_sensitivity.isChecked() and self.chk_sensitivity.isEnabled(),
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.result = None
            self._show_nothing(str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._show()

    def _offer_sensitivity(self, ticked: list[st.Window]) -> None:
        why_not = st.no_sensitivity(ticked)
        if self.cmb_match.currentData() == "nothing":
            why_not = "It needs windows that are matched."
        self.chk_sensitivity.setEnabled(not why_not)
        self.chk_sensitivity.setToolTip(
            why_not or "The same pixels measured every window: what stays the same along the line\n"
            "is the detector. A smooth curve is found and divided out.\n"
            "Not corrected: a detector that is evenly brighter towards one end."
        )

    # ------------------------------------------------------------ the result
    def _show_nothing(self, why: str) -> None:
        self._fill_table()
        for plot in (self.plot, self.plot_difference):
            plot.clear()
        self.lbl_key.setText("")
        self._say(False, why, self.source.notes if self.source else [])
        self.btn_save.setEnabled(False)

    def _say(self, good: bool, text: str, notes: list[str]) -> None:
        set_label_role(self.lbl_agreement, "success" if good else "warning")
        self.lbl_agreement.setText(text)
        self.lbl_agreement.setToolTip(text)
        self.lbl_notes.setText("\n".join(notes))
        self.lbl_notes.setToolTip("\n".join(notes))
        self.lbl_notes.setVisible(bool(notes))

    def _show(self) -> None:
        self._fill_table()
        self._draw()
        good, said = st.agreement(self.result)
        warnings, notes = self.source.warnings(self.result.used), list(self.source.notes)
        first, rest = said[:1], said[1:]
        if good:
            notes = rest + notes
        else:
            first, rest = said, []
        if self.result.bends is not None:
            lowest, highest = st.sensitivity_range(self.result.windows, self.result.bends)
            part = " without the ends left out" if self.chk_leave_out.isChecked() else ""
            notes.append(f"Sensitivity along the line{part}: {lowest:.3f} to {highest:.3f}.")
        elif self.chk_sensitivity.isChecked() and self.chk_sensitivity.isVisibleTo(self):
            notes.append(f"The detector's sensitivity is not corrected. {self.chk_sensitivity.toolTip()}")
        if self._from_a_line() and self.result.match != "nothing":
            notes.append(SLOPE_NOTE)
        self._say(good and not warnings, " ".join([*first, *warnings]), notes)
        self.btn_save.setEnabled(True)

    def color(self, index: int) -> str:
        return PROFILE_CURVE_COLORS[index % len(PROFILE_CURVE_COLORS)]

    def _cells(self, index: int) -> tuple[list[str], str]:
        """The numbers of a window, and what its row has to say."""
        result = self.result
        if result is None or index not in result.used:
            return ["—"] * 3, ""
        k = result.used.index(index)
        if k in result.kept and result.match != "nothing":
            return ["1 (fixed)", "0", "0"], "This window keeps its values."
        factor = with_error(result.factors[k], result.factor_errors[k])
        offset = with_error(result.offsets[k], result.offset_errors[k])
        state = result.shift_states[k]
        shift = "not found" if state == "not found" else with_error(result.shifts[k], result.shift_errors[k])
        note = {
            "not found": "No line in its overlap shows clearly whether it is shifted, or too few points would overlap "
            "after it: it was not moved.",
            "none": "A line in its overlap shows that it needs no shift.",
        }.get(state, "")
        if k in result.unanchored:
            # The neighbour may show a shift itself, or "none": beyond a window that was not found.
            note = f"{note} Its shift is only against its neighbour, whose own from the fixed window is not known."
            note = note.strip()
        if k in result.flat:
            note = (
                "The signal varies too little in its overlap to tell a factor from an offset. "
                f"Only the {result.flat[k]} was matched. {note}"
            )
        return [factor, offset, shift], note

    def _fill_table(self) -> None:
        windows = self.source.windows if self.source is not None else []
        self._filling = True
        try:
            self.table.setRowCount(len(windows))
            for row, window in enumerate(windows):
                cells, note = self._cells(row)
                orange = self.result is not None and row in [self.result.used[k] for k in self.result.flat]
                loose = self.result is not None and row in [
                    self.result.used[k] for k in self.result.moved_unanchored()
                ]
                for column, text in enumerate([st.range_text(window.low, window.high), *cells]):
                    item = QTableWidgetItem(text)
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    item.setToolTip("\n".join(line for line in (window.name, note) if line))
                    if column == WINDOW:
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                        item.setCheckState(Qt.CheckState.Checked if self._ticked[row] else Qt.CheckState.Unchecked)
                        item.setForeground(QBrush(QColor(self.color(row))))
                    elif not self._ticked[row]:
                        item.setForeground(QBrush(QColor(tokens().muted)))
                    elif orange and column in (FACTOR, OFFSET) or loose and column == SHIFT:
                        item.setForeground(QBrush(QColor(tokens().warning)))
                    self.table.setItem(row, column, item)
        finally:
            self._filling = False

    def _draw(self) -> None:
        result = self.result
        for plot in (self.plot, self.plot_difference):
            plot.clear()
            for overlap in result.overlaps:
                shade = pg.LinearRegionItem(
                    (overlap.low, overlap.high), movable=False, brush=pg.mkBrush(70, 130, 240, 28), pen=pg.mkPen(None)
                )
                shade.setZValue(-10)
                plot.addItem(shade, ignoreBounds=True)
        measured = [result.windows[k].values for k in range(len(result.used))]
        low, high = float(np.nanmin(result.values)), float(np.nanmax(result.values))
        lower = max(max(float(one.max()) for one in measured) - (low + 0.35 * (high - low)), 0.0)
        if lower:
            size = 10.0 ** math.floor(math.log10(lower))
            lower = math.ceil(lower / size * 10.0) / 10.0 * size
        for k, index in enumerate(result.used):
            pen = pg.mkPen(self.color(index), width=1)
            energy, matched = result.matched(k)
            self.plot.plot(result.windows[k].energy, measured[k] - lower, pen=pen)
            self.plot.plot(energy, matched, pen=pen)
        self.plot.plot(
            result.energy, result.values, pen=pg.mkPen(tokens().plot_fg, width=1.6), connect="finite"
        )
        self.lbl_key.setText(
            ("White" if is_dark() else "Black")
            + ": the stitched spectrum, over the matched windows. Below them: as measured"
            + (f", drawn {lower:.4g} lower." if lower else ".")
        )
        self.plot_difference.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(tokens().muted, width=1)))
        for overlap in result.overlaps:
            self.plot_difference.plot(
                overlap.energy, overlap.difference, pen=pg.mkPen(self.color(result.used[overlap.second]), width=1)
            )

    def refresh_look(self) -> None:
        """Other colours (light or dark)."""
        if self.result is not None:
            self._fill_table()
            self._draw()

    # ---------------------------------------------------------------- output
    def record(self) -> dict:
        """What was done, for the history of the saved spectrum."""
        result, source = self.result, self.source
        windows = []
        for index, window in enumerate(source.windows):
            entry = {"name": window.name, "from_eV": window.low, "to_eV": window.high, "used": index in result.used}
            if index in result.used:
                k = result.used.index(index)
                entry |= {
                    "factor": float(result.factors[k]), "factor_error": float(result.factor_errors[k]),
                    "offset": float(result.offsets[k]), "offset_error": float(result.offset_errors[k]),
                    "shift_eV": float(result.shifts[k]), "shift_error_eV": float(result.shift_errors[k]),
                }
                if result.shift_states[k]:
                    entry["shift"] = result.shift_states[k]
                if k in result.flat:
                    entry["flat_overlap"] = f"only the {result.flat[k]} matched"
            windows.append(entry)
        good, said = st.agreement(result)
        warnings = source.warnings(result.used)
        record = {
            "operation": "stitch_spectra",
            "match_by": st.MATCHES[result.match],
            "join": st.JOINS[result.join],
            "fixed_window": result.used[result.fixed],
            "left_out_at_each_end_percent": self.spin_leave_out.value() if self.chk_leave_out.isChecked() else 0,
            "windows": windows,
            "overlaps": [
                {
                    "windows": [result.used[one.first], result.used[one.second]], "from_eV": one.low, "to_eV": one.high,
                    "matched": one.matched and result.match != "nothing", "difference_in_units_of_the_noise": one.apart,
                }
                for one in result.overlaps
            ],
            "without_a_warning": good and not warnings,
            "remarks": [
                *said, *warnings, *source.notes,
                *([SLOPE_NOTE] if self._from_a_line() and result.match != "nothing" else []),
            ],
            "interpolation": "none was needed: the windows have the same energies" if result.interpolated > 0.999 else (
                "each window once, by straight lines; the points scatter "
                f"{result.interpolated:.2f} times as much as without, and neighbours are not independent"
            ),
            **source.record,
        }
        if result.bends is not None:
            record["sensitivity"] = {
                "log_R_Legendre_2_to_4": [float(one) for one in result.bends], "position": "-1 to 1 along the line",
                "slope": "taken as 0, cannot be found",
            }
        return record

    def save(self) -> None:
        if self.refresh():
            if self.result is not None:
                say_in_window(self, "The spectra had changed. Look at the new result, then save it.")
            return
        if self.result is not None:
            say_in_window(self, self._save(self.source, self.result, self.record()))

    # ---------------------------------------------------------------- events
    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.refresh()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)


class StartVoltagesDialog(QDialog):
    """The start voltage of each layer, where the file does not say it."""

    def __init__(self, count: int, known: list[float] | None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Start voltages of the layers")
        self._count = count
        text = wrap_without_widening(QLabel(
            f"Which start voltage has each of the {count} layers? Each one puts its layer at its place in energy."
        ))
        self.radio_step = QRadioButton("First value and step")
        self.radio_list = QRadioButton("A value for each layer")
        self.edit_first, self.edit_step, self.edit_list = QLineEdit(), QLineEdit(), QLineEdit()
        self.edit_first.setPlaceholderText("first (V)")
        self.edit_step.setPlaceholderText("step (V)")
        self.edit_list.setPlaceholderText("108, 112, 116 …")
        self.lbl_state = wrap_without_widening(QLabel())
        set_label_role(self.lbl_state, "hint")
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        step = QHBoxLayout()
        step.addWidget(self.edit_first)
        step.addWidget(self.edit_step)
        layout = QVBoxLayout(self)
        for widget in (text, self.radio_step):
            layout.addWidget(widget)
        layout.addLayout(step)
        for widget in (self.radio_list, self.edit_list, self.lbl_state, self.buttons):
            layout.addWidget(widget)
        self.radio_list.setChecked(known is not None)
        self.radio_step.setChecked(known is None)
        if known is not None:
            self.edit_list.setText(", ".join(f"{value:.10g}" for value in known))
        self.edit_list.textEdited.connect(lambda: self.radio_list.setChecked(True))
        for edit in (self.edit_first, self.edit_step):
            edit.textEdited.connect(lambda: self.radio_step.setChecked(True))
        for signal in (
            self.radio_step.toggled, self.edit_first.textChanged, self.edit_step.textChanged,
            self.edit_list.textChanged,
        ):
            signal.connect(self._check)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.resize(420, self.sizeHint().height())
        self._check()

    def voltages(self) -> list[float] | None:
        """One for each layer; None while they are not typed."""
        if self.radio_step.isChecked():
            first, step = parse_finite(self.edit_first.text()), parse_finite(self.edit_step.text())
            if first is None or not step:
                return None
            return [first + step * index for index in range(self._count)]
        values = [parse_finite(one) for one in typed_list(self.edit_list.text())]
        if len(values) != self._count or None in values or len(set(values)) < 2:
            return None
        return values

    def _check(self) -> None:
        values = self.voltages()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(values is not None)
        if values is not None:
            self.lbl_state.setText(f"From {values[0]:g} V to {values[-1]:g} V.")
        elif self.radio_step.isChecked():
            self.lbl_state.setText("Type the first value and a step that is not 0.")
        else:
            typed = len(typed_list(self.edit_list.text()))
            self.lbl_state.setText(f"{typed} of {self._count} values, not all the same.")
