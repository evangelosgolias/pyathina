"""The Quantify window of Peak fitting: the atomic % of the elements from
the areas of the fitted lines of every open or saved fit
(:mod:`pyathina.quantify`).

One row per fitted line component (a doublet's two lines are one row): the
fit it belongs to, its area, the cross section σ (athina's XPS table:
Yeh–Lindau at the photon energy, or the Al Kα sensitivity factors), the
spectrum's factor ÷ I₀ (its photon flux or dwell time), the area / σ and its
share. Double-click σ or ÷ I₀ to type your own; untick a line to leave it
out. The main window gives the fits as :class:`FitEntry` and refreshes the
window when they change; it also refreshes itself when it comes to the
front."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QEvent, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina import peak_fit as pf
from pyathina import quantify as qn
from pyathina.export_dialogs import save_csv
from pyathina.formatting import parse_finite
from pyathina.number_boxes import after_typing
from pyathina.settings import app_settings
from pyathina.theme import set_label_role, tokens
from pyathina.ui_features import ElidedLabel, show_tick_boxes, wrap_without_widening

SETTINGS_PREFIX = "quantify/"
DEFAULT_PHOTON_ENERGY = 1486.6  # eV: Al Kα, until another is typed
FIT, LINE, AREA, SIGMA, FACTOR, AMOUNT, PERCENT = range(7)
HEADERS = ("Fit", "Line", "Area", "σ", "÷ I₀", "Area / σ", "At %")
HINT = (
    "Lines of one element add up (chemical states; a doublet is one line). "
    "Double-click σ or ÷ I₀ to type your own; ÷ I₀ divides by the photon "
    "flux or dwell time of that spectrum. Untick a line to leave it out."
)
NO_FITS = (
    "No XPS fits yet: run a fit in Peak fitting. Every open one, and every "
    "one saved in the Data Browser, is listed here."
)


@dataclass
class FitEntry:
    """A fit to quantify. ``key`` names it while it stays (an open window
    or a saved dataset); ``name`` is shown; ``photon_energy`` is the fit's
    own, when its spectrum's metadata has one; ``fit_id`` is the same for
    the fit of a window and the datasets saved from it; ``fitted_again``:
    the lines (uids) that a later fit of that window counts;
    ``converged``: False for a fit that stopped before it got to the end."""

    key: str
    name: str
    model: pf.FitModel
    photon_energy: float | None = None
    fit_id: str = ""
    fitted_again: frozenset[str] = frozenset()
    converged: bool = True


def _number(value: float | None, thousands: str = ",") -> str:
    if value is None or not math.isfinite(value):
        return "—"
    if abs(value) >= 1000:
        return f"{value:{thousands}.0f}"
    return f"{value:.4g}"


def _parse(text: str) -> float | None:
    """A typed number above 0, else None."""
    value = parse_finite(text)
    return value if value is not None and value > 0 else None


class QuantifyWindow(QMainWindow):
    """The atomic % of every open or saved fit."""

    closed = pyqtSignal(object)

    def __init__(self, fits: Callable[[], list[FitEntry]], parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Atomic % from the peak areas")
        self.resize(760, 480)
        self._fits_source = fits
        self.fits: list[FitEntry] = []
        # Typed values: σ per (fit, line), of the cross sections they were
        # typed for (0.04 Mb is no factor of the Al Kα table, where C 1s is
        # 1); ÷ I₀ per fit; lines left out. A line is its component's uid: two
        # lines can have one name.
        self._typed_sigmas: dict[str, dict[tuple[str, str], float]] = {source: {} for source in qn.SOURCES}
        self._factors: dict[str, float] = {}
        self._left_out: set[tuple[str, str]] = set()
        self._row_keys: list[tuple[str, str]] = []
        self._filling = False
        self.quantification: qn.Quantification | None = None
        settings = app_settings()

        heading = QLabel("Atomic % from the peak areas")
        set_label_role(heading, "heading")
        self.cmb_source = QComboBox()
        for key, label in qn.SOURCES.items():
            self.cmb_source.addItem(label, key)
        index = self.cmb_source.findData(
            str(settings.value(SETTINGS_PREFIX + "source", "yeh_lindau"))
        )
        self.cmb_source.setCurrentIndex(max(index, 0))
        self.cmb_source.setToolTip(
            "Yeh–Lindau: the photoionisation cross sections at the photon "
            "energy (synchrotron light). Al Kα: the relative sensitivity "
            "factors of a lab source."
        )
        self.spin_hv = QDoubleSpinBox()
        self.spin_hv.setRange(10.0, 100_000.0)
        self.spin_hv.setDecimals(1)
        self.spin_hv.setSuffix(" eV")
        self.spin_hv.setKeyboardTracking(False)
        try:
            photon_energy = float(
                settings.value(SETTINGS_PREFIX + "photon_energy", DEFAULT_PHOTON_ENERGY)
            )
        except (TypeError, ValueError):
            photon_energy = DEFAULT_PHOTON_ENERGY
        self.spin_hv.setValue(photon_energy)
        self.spin_hv.setToolTip(
            "The photon energy of the fits whose metadata has none"
        )
        self.lbl_hv = QLabel("at hν")
        # One line, shortened in a narrow window.
        self.lbl_own = ElidedLabel("(each fit's own when its metadata has it)")
        self.lbl_own.setToolTip(
            "Each fit's own photon energy is used when its spectrum's metadata "
            "has one; this one for the others"
        )
        set_label_role(self.lbl_own, "hint")
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Cross sections"))
        source_row.addWidget(self.cmb_source)
        source_row.addWidget(self.lbl_hv)
        source_row.addWidget(self.spin_hv)
        source_row.addWidget(self.lbl_own, stretch=1)

        self.table = QTableWidget(0, len(HEADERS))
        show_tick_boxes(self.table)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(
            QTableWidget.EditTrigger.DoubleClicked
            | QTableWidget.EditTrigger.EditKeyPressed
        )
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), self.table)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)
        copy.activated.connect(self._copy_cell)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(LINE, QHeaderView.ResizeMode.Stretch)

        self.lbl_totals = wrap_without_widening(QLabel())
        self.lbl_totals.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_warnings = wrap_without_widening(QLabel())
        set_label_role(self.lbl_warnings, "warning")
        hint = wrap_without_widening(QLabel(HINT))
        set_label_role(hint, "hint")

        self.btn_copy = QPushButton("Copy table")
        self.btn_copy.setToolTip("The table and the totals, tab separated")
        self.btn_export = QPushButton("Export…")
        self.btn_export.setToolTip("Save the table and the totals as CSV")
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.btn_copy)
        buttons.addWidget(self.btn_export)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.addWidget(heading)
        layout.addLayout(source_row)
        layout.addWidget(self.table, stretch=1)
        layout.addWidget(self.lbl_totals)
        layout.addWidget(self.lbl_warnings)
        layout.addWidget(hint)
        layout.addLayout(buttons)
        self.setCentralWidget(central)

        self.cmb_source.currentIndexChanged.connect(self._source_changed)
        self.spin_hv.valueChanged.connect(self._photon_energy_changed)
        self.table.itemChanged.connect(self._item_changed)
        self.btn_copy.clicked.connect(self.copy_table)
        self.btn_export.clicked.connect(self._export_clicked)
        self._show_source()

    # ------------------------------------------------------------- inputs
    def source(self) -> str:
        return str(self.cmb_source.currentData())

    def photon_energy(self) -> float:
        return float(self.spin_hv.value())

    @property
    def _sigmas(self) -> dict[tuple[str, str], float]:
        """The σ typed for the cross sections chosen, in their unit."""
        return self._typed_sigmas[self.source()]

    def set_source(self, source: str) -> None:
        self.cmb_source.setCurrentIndex(max(self.cmb_source.findData(source), 0))

    def _show_source(self) -> None:
        photon = self.source() == "yeh_lindau"
        for widget in (self.lbl_hv, self.spin_hv, self.lbl_own):
            widget.setEnabled(photon)
        unit = qn.SIGMA_UNITS.get(self.source(), "")
        self.table.setHorizontalHeaderLabels(
            [f"σ ({unit})" if column == SIGMA else text for column, text in enumerate(HEADERS)]
        )

    def _source_changed(self) -> None:
        app_settings().setValue(SETTINGS_PREFIX + "source", self.source())
        self._show_source()
        self.recompute()

    def _photon_energy_changed(self) -> None:
        app_settings().setValue(SETTINGS_PREFIX + "photon_energy", self.photon_energy())
        self.recompute()

    def set_sigma(self, fit_key: str, line: str, sigma: float | None) -> None:
        """Type σ for a line (its component's uid; None: the table's
        again), in the unit of the cross sections chosen."""
        if sigma is None:
            self._sigmas.pop((fit_key, line), None)
        else:
            self._sigmas[(fit_key, line)] = float(sigma)
        self.recompute()

    def set_factor(self, fit_key: str, factor: float | None) -> None:
        """Divide the areas of a fit by its I₀ (None: by 1 again)."""
        if factor is None:
            self._factors.pop(fit_key, None)
        else:
            self._factors[fit_key] = float(factor)
        self.recompute()

    def set_included(self, fit_key: str, line: str, included: bool) -> None:
        if included:
            self._left_out.discard((fit_key, line))
        else:
            self._left_out.add((fit_key, line))
        self.recompute()

    # -------------------------------------------------------------- fits
    def refresh_fits(self) -> None:
        """Ask for the fits again; typed values of fits that are gone go,
        to the same fit under another key if there is one: the dataset
        saved from a window that was closed or shows another spectrum."""
        if after_typing(self.table, self.refresh_fits):
            return
        try:
            fits = list(self._fits_source())
        except RuntimeError:  # a window that was just closed
            fits = []
        before = {entry.fit_id: entry.key for entry in self.fits if entry.fit_id}
        known = {entry.key for entry in self.fits}
        for entry in fits:
            if entry.key not in known and entry.fit_id in before:
                self._copy_typed(before[entry.fit_id], entry.key)
        self.fits = fits
        keys = {entry.key for entry in fits}
        self._typed_sigmas = {
            source: {key: value for key, value in typed.items() if key[0] in keys}
            for source, typed in self._typed_sigmas.items()
        }
        self._factors = {key: value for key, value in self._factors.items() if key in keys}
        self._left_out = {key for key in self._left_out if key[0] in keys}
        self.recompute()

    def _copy_typed(self, old: str, new: str) -> None:
        for typed in self._typed_sigmas.values():
            typed.update({(new, line): value for (key, line), value in typed.items() if key == old})
        self._left_out |= {(new, line) for key, line in self._left_out if key == old}
        if old in self._factors:
            self._factors[new] = self._factors[old]

    def recompute(self) -> None:
        populations: list[qn.Population] = []
        keys: list[tuple[str, str]] = []
        for entry in self.fits:
            for population in qn.populations_from_model(
                entry.model, entry.name, photon_energy=entry.photon_energy
            ):
                if population.uid and population.uid in entry.fitted_again:
                    continue
                population.fit = entry.key
                population.converged = entry.converged
                key = (entry.key, population.uid or population.name)
                population.sigma = self._sigmas.get(key)
                population.factor = self._factors.get(entry.key, 1.0)
                population.include = key not in self._left_out
                populations.append(population)
                keys.append(key)
        self.quantification = qn.atomic_percent(
            populations, source=self.source(), photon_energy=self.photon_energy()
        )
        self._row_keys = keys
        self._fill_table()
        self._fill_totals()

    def _fill_table(self) -> None:
        quantification = self.quantification
        rows = quantification.rows if quantification is not None else []
        muted = QBrush(QColor(tokens().muted))
        self._filling = True
        try:
            self.table.setRowCount(len(rows))
            for index, row in enumerate(rows):
                population = row.population
                key = self._row_keys[index]
                cells = (
                    population.source,
                    self._line_text(population),
                    _number(population.area),
                    # Without a separator, as these are edited: 12,000
                    # changed to 12,500 was read as 12.5.
                    _number(row.sigma, ""),
                    _number(population.factor, ""),
                    _number(row.amount),
                    "—" if row.percent is None else f"{row.percent:.1f}",
                )
                for column, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                    if column in (SIGMA, FACTOR):
                        flags |= Qt.ItemFlag.ItemIsEditable
                    if column == LINE:
                        flags |= Qt.ItemFlag.ItemIsUserCheckable
                        item.setCheckState(
                            Qt.CheckState.Checked if population.include else Qt.CheckState.Unchecked
                        )
                        item.setToolTip("Untick to leave this line out")
                    item.setFlags(flags)
                    if column >= AREA:
                        item.setTextAlignment(
                            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        )
                    typed = (column == SIGMA and key in self._sigmas) or (
                        column == FACTOR and key[0] in self._factors
                    )
                    if typed:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                        item.setToolTip("Typed: clear it to go back to the table's")
                    elif column == SIGMA:
                        item.setToolTip("From athina's XPS table; double-click to type your own")
                    elif column == FACTOR:
                        item.setToolTip("Double-click to divide this spectrum's areas")
                    if not population.include:
                        item.setForeground(muted)
                    self.table.setItem(index, column, item)
        finally:
            self._filling = False

    @staticmethod
    def _line_text(population: qn.Population) -> str:
        if len(population.lines) > 1:
            return f"{population.name} + {population.lines[1]}"
        return population.name

    def _fill_totals(self) -> None:
        quantification = self.quantification
        if not self.fits:
            self.lbl_totals.setText(NO_FITS)
        elif quantification is None or not quantification.elements:
            self.lbl_totals.setText("No atomic %: no line has a σ.")
        else:
            ordered = sorted(quantification.elements.items(), key=lambda pair: -pair[1])
            self.lbl_totals.setText(
                "&nbsp;&nbsp; ".join(
                    f"<b>{element.replace('&', '&amp;').replace('<', '&lt;')}</b> {percent:.1f} %"
                    for element, percent in ordered
                )
            )
        warnings = quantification.warnings if quantification is not None else []
        self.lbl_warnings.setText("\n".join(warnings))
        self.lbl_warnings.setVisible(bool(warnings))

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling or not 0 <= item.row() < len(self._row_keys):
            return
        fit_key, line = self._row_keys[item.row()]
        column = item.column()
        # Filled again after the edit has finished, not inside it.
        if column == LINE:
            included = item.checkState() == Qt.CheckState.Checked
            QTimer.singleShot(0, lambda: self.set_included(fit_key, line, included))
        elif column == SIGMA:
            value = _parse(item.text())
            QTimer.singleShot(0, lambda: self.set_sigma(fit_key, line, value))
        elif column == FACTOR:
            value = _parse(item.text())
            QTimer.singleShot(0, lambda: self.set_factor(fit_key, value))

    # ------------------------------------------------------------- output
    def table_rows(self, *, exact: bool = False) -> list[list[str]]:
        """The header and a row per line, then the element totals."""
        unit = qn.SIGMA_UNITS.get(self.source(), "")
        rows = [[f"σ ({unit})" if column == SIGMA else text for column, text in enumerate(HEADERS)]]
        quantification = self.quantification
        if quantification is None:
            return rows

        def number(value):
            if value is None or not math.isfinite(value):
                return ""
            # A comma would be the decimal sign where the text is pasted.
            return repr(float(value)) if exact else _number(value, "")

        for row in quantification.rows:
            population = row.population
            percent = row.percent
            rows.append([
                population.source,
                self._line_text(population),
                number(population.area),
                number(row.sigma),
                number(population.factor),
                number(row.amount),
                ("" if percent is None else (repr(percent) if exact else f"{percent:.1f}")),
            ])
        if quantification.elements:
            rows.append([])
            rows.append(["Element", "At %"])
            for element, percent in sorted(quantification.elements.items(), key=lambda pair: -pair[1]):
                rows.append([element, repr(percent) if exact else f"{percent:.1f}"])
        return rows

    def _copy_cell(self) -> None:
        """⌘C on a cell: its text as Copy writes it."""
        cell, rows = self.table.currentIndex(), self.table_rows()
        if cell.isValid() and cell.row() + 1 < len(rows):
            QApplication.clipboard().setText(rows[cell.row() + 1][cell.column()])

    def copy_table(self) -> None:
        QApplication.clipboard().setText(
            "\n".join("\t".join(row) for row in self.table_rows())
        )

    def export_csv(self, path) -> None:
        source = self.source()
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            text = f"# Atomic % from the peak areas; cross sections: {qn.SOURCES[source]}"
            if source == "yeh_lindau":
                text += f", at {self.photon_energy():g} eV where a fit has no photon energy"
            handle.write(text + "\n")
            writer = csv.writer(handle)
            for row in self.table_rows(exact=True):
                writer.writerow(row)

    def _export_clicked(self) -> None:
        save_csv(self, "Export atomic %", "atomic_percent", self.export_csv)

    # ------------------------------------------------------------- events
    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.refresh_fits()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)
