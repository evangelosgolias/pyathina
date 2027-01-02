"""The Calibrate dialog of Peak fitting: the shift that puts a fitted line
(or the Fermi edge of a metal) at its reference energy, and what it moves.

The reference is a line of athina's XPS table (the lines of the fit first,
then Au 4f7/2, Ag 3d5/2, Cu 2p3/2 and C 1s) at the table's binding energy,
which can be typed over, or the Fermi edge (0 eV binding energy), fitted in
the data of the fit range. The shift, reference − fitted, is added to every
energy of this spectrum, of every spectrum of its dataset (its energy axis
moves) or of every open fit. The main window applies it
(:mod:`pyathina.app_peak_fit`); :mod:`pyathina.energy_calibration` has the
calculations.

Process ▾ > Calibrate energy… of a profile window opens the same dialog on
its curve: the lines are found in the data (a fit of one peak near each
reference), the edge is fitted in the part of the curve shown, and the shift
moves the energy axis of the curve's dataset; :class:`CalibrationSteps`
takes it back with ⌘Z or Edit > Undo in that window."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import energy_calibration as ec
from pyathina.plain_text import plain_label
from pyathina.quantify import parse_line
from pyathina.settings import app_settings
from pyathina.theme import set_label_role
from pyathina.ui_features import ExactDoubleSpinBox, wrap_without_widening
from pyathina.qt_signals import signals_blocked

APPLY_TO = (
    ("spectrum", "This spectrum"),
    ("dataset", "Every spectrum of its dataset"),
    ("open_fits", "Every open fit"),
)
FERMI = "Fermi edge"
TYPED = "Typed energy"
SETTINGS_PREFIX = "calibrate/"
TABLE_HINT = "From athina's XPS table; type another value if your lab uses one."
NO_FIT_LINE = "No fitted peak: add a peak and run the fit first"
# Process ▾ > Calibrate energy… moves a dataset's energy axis only.
DATASET_ONLY = (
    "Here the dataset's energy axis moves (and the open fits of it); "
    "Calibrate in Peak fitting shifts a fit's spectrum alone, or every open fit."
)


@dataclass
class Calibration:
    """What the dialog asks for: add ``shift`` (eV) to the energies of
    ``apply_to``; ``keep`` notes it in the datasets' metadata."""

    shift: float
    reference: str
    reference_energy: float
    line: str
    fitted_energy: float
    apply_to: str
    keep: bool

    def record(self) -> dict:
        return {
            "shift_ev": self.shift,
            "reference": self.reference,
            "reference_ev": self.reference_energy,
            "line": self.line,
            "fitted_ev": self.fitted_energy,
            "applied_to": self.apply_to,
        }


def signed(value: float, digits: int = 3) -> str:
    """A shift with its sign, a real minus: −0.32, +0.05. Two figures of one
    too small for ``digits`` decimals (0.0004 read 0, and was added)."""
    small = 0.0 < abs(value) < 10.0 ** (1 - digits)
    text = f"{abs(value):.2g}" if small else f"{abs(value):.{digits}f}".rstrip("0").rstrip(".") or "0"
    if text == "0":
        return "0"
    return ("−" if value < 0 else "+") + text


class CalibrateDialog(QDialog):
    def __init__(
        self,
        source_name: str,
        lines: list[tuple[str, float, float | None]],
        *,
        axis: str = "binding",
        fermi: Callable[[], ec.FermiEdge] | None = None,
        dataset_name: str | None = None,
        dataset_note: str = "",
        line_label: str = "Line in the fit",
        no_line: str = NO_FIT_LINE,
        fermi_where: str = "in the fit range",
        apply_choices: tuple[str, ...] | None = None,
        levels: list[tuple[str, str] | None] | None = None,
        parent=None,
    ) -> None:
        """``lines``: (name, position, error) of the lines to choose from
        (of the fit, or found in a curve: ``line_label`` and ``no_line``
        say which); ``apply_choices``: the only choices of Apply to (all
        when None); ``levels``: the element and core level of each line, when
        its name alone does not tell them (the "Fe 2p" of a doublet)."""
        super().__init__(parent)
        self.setWindowTitle("Calibrate energy")
        self.setMinimumWidth(460)
        self._lines = [(str(name), float(position)) for name, position, _error in lines]
        found = levels if levels is not None else [parse_line(name) for name, _position in self._lines]
        # "Fe 2p3/2", or "" for a line of no known level.
        self._levels = [f"{pair[0]} {pair[1]}" if pair is not None else "" for pair in found]
        self._axis = axis
        self._fermi_source = fermi
        self._fermi: ec.FermiEdge | None = None
        self._fermi_error = ""
        # The energy the dialog put in the box, unrounded, until something is
        # typed there: the box shows 0.01 eV, so a fitted 1402.12346 started at a
        # shift of −0.003 eV, with Shift enabled.
        self._set_reference: float | None = None
        self._has_dataset = dataset_name is not None
        self._no_line = str(no_line)
        self._fermi_where = str(fermi_where)
        self._apply_choices = tuple(apply_choices) if apply_choices is not None else None
        settings = app_settings()

        heading = wrap_without_widening(plain_label(f"Calibrate the energy: {source_name}"))
        heading.setToolTip(source_name)
        set_label_role(heading, "heading")

        # The references: (label, energy or None, kind).
        self._references: list[tuple[str, float | None, str]] = []
        if axis == "binding":
            seen: set[str] = set()
            for label in (*self._levels, *(f"{pair[0]} {pair[1]}" for pair in ec.REFERENCE_LINES)):
                if not label:
                    continue
                energy = ec.reference_energy(*label.split())
                if energy is not None and label not in seen:
                    seen.add(label)
                    self._references.append((label, energy, "line"))
        else:
            self._references.append((TYPED, None, "typed"))
        if fermi is not None:
            self._references.append((FERMI, 0.0 if axis == "binding" else None, "fermi"))
        self.cmb_reference = QComboBox()
        for label, _energy, _kind in self._references:
            self.cmb_reference.addItem(label)
        self.spin_reference = ExactDoubleSpinBox(2)
        self.spin_reference.setRange(-1000.0, 100_000.0)
        self.spin_reference.setSingleStep(0.01)
        self.spin_reference.setKeyboardTracking(False)
        reference = QWidget()
        reference_row = QHBoxLayout(reference)
        reference_row.setContentsMargins(0, 0, 0, 0)
        reference_row.addWidget(self.cmb_reference, stretch=1)
        reference_row.addWidget(QLabel("at"))
        reference_row.addWidget(self.spin_reference)
        reference_row.addWidget(QLabel("eV"))
        self.lbl_reference_hint = wrap_without_widening(QLabel(TABLE_HINT))
        set_label_role(self.lbl_reference_hint, "hint")

        self.cmb_line = QComboBox()
        self.lbl_shift = QLabel()
        self.lbl_shift.setTextFormat(Qt.TextFormat.RichText)

        self.apply_group = QButtonGroup(self)
        self.apply_buttons: dict[str, QRadioButton] = {}
        apply_box = QWidget()
        apply_layout = QVBoxLayout(apply_box)
        apply_layout.setContentsMargins(0, 0, 0, 0)
        apply_layout.setSpacing(2)
        for key, label in APPLY_TO:
            if key == "dataset" and dataset_name:
                label = f"{label} ({dataset_name})"
            button = QRadioButton(label)
            self.apply_group.addButton(button)
            apply_layout.addWidget(button)
            self.apply_buttons[key] = button
        dataset_button = self.apply_buttons["dataset"]
        dataset_button.setEnabled(self._has_dataset)
        dataset_button.setToolTip(
            "Its energy axis moves, so every profile and fit made from it agrees"
            if self._has_dataset
            else dataset_note or "This spectrum has no dataset with an energy axis to move."
        )
        self.apply_buttons["open_fits"].setToolTip(
            "Every Peak fitting window that is open (spectra measured with one calibration)"
        )
        if self._apply_choices is not None:
            for key, button in self.apply_buttons.items():
                if key not in self._apply_choices:
                    button.setEnabled(False)
                    button.setToolTip(DATASET_ONLY)
        remembered = str(settings.value(SETTINGS_PREFIX + "apply_to", "dataset"))
        if remembered not in self.apply_buttons or not self.apply_buttons[remembered].isEnabled():
            remembered = "dataset" if self._has_dataset else "spectrum"
        if self._apply_choices is not None:
            remembered = next(
                (key for key in self._apply_choices if self.apply_buttons[key].isEnabled()),
                remembered,
            )
        self.apply_buttons[remembered].setChecked(True)
        self.chk_keep = QCheckBox("Keep the shift in the dataset's metadata (undo: Edit > Undo)")
        self.chk_keep.setChecked(
            str(settings.value(SETTINGS_PREFIX + "keep", "true")).lower() != "false"
        )
        self._keep_wanted = self.chk_keep.isChecked()

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(1, 1)  # height to spare goes to the hint, which may need it
        grid.addWidget(QLabel("Reference"), 0, 0)
        grid.addWidget(reference, 0, 1)
        grid.addWidget(self.lbl_reference_hint, 1, 1)
        grid.addWidget(QLabel(str(line_label)), 2, 0)
        grid.addWidget(self.cmb_line, 2, 1)
        grid.addWidget(QLabel("Shift"), 3, 0)
        grid.addWidget(self.lbl_shift, 3, 1)
        apply_label = QLabel("Apply to")
        grid.addWidget(apply_label, 4, 0, Qt.AlignmentFlag.AlignTop)
        grid.addWidget(apply_box, 4, 1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_shift = self.buttons.addButton(
            "Shift", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addLayout(grid)
        layout.addWidget(self.chk_keep)
        layout.addWidget(self.buttons)
        # In the dialog now: set before, Qt made Cancel the default, and
        # Return closed the dialog with nothing done.
        self.btn_shift.setDefault(True)

        self.cmb_reference.currentIndexChanged.connect(self._reference_changed)
        self.spin_reference.valueChanged.connect(self._reference_typed)
        # Also the very number shown (16.56 of 16.5649): the box's own value
        # does not change with it.
        self.spin_reference.lineEdit().textEdited.connect(self._reference_typed)
        self.cmb_line.currentIndexChanged.connect(self._line_changed)
        self.apply_group.buttonToggled.connect(self._apply_changed)
        self.chk_keep.toggled.connect(self._keep_toggled)
        self.cmb_reference.setCurrentIndex(self._first_reference())
        self._reference_changed()
        self._apply_changed()

    # ----------------------------------------------------------- choices
    def _first_reference(self) -> int:
        """A line of the fit first, else the reference used last time."""
        for index, (label, _energy, _kind) in enumerate(self._references):
            if label in self._levels:
                return index
        last = str(app_settings().value(SETTINGS_PREFIX + "reference", ""))
        labels = [label for label, _energy, _kind in self._references]
        if last in labels and (last != FERMI or not self._lines):
            return labels.index(last)
        if not self._lines and FERMI in labels:
            return labels.index(FERMI)
        return 0

    def _kind(self) -> str:
        index = self.cmb_reference.currentIndex()
        return self._references[index][2] if 0 <= index < len(self._references) else "typed"

    def reference_label(self) -> str:
        return self.cmb_reference.currentText()

    def _reference_changed(self) -> None:
        index = self.cmb_reference.currentIndex()
        label, energy, kind = self._references[index]
        with signals_blocked(self.cmb_line):
            self.cmb_line.clear()
            if kind == "fermi":
                edge = self._fermi_edge()
                if edge is not None:
                    error = (
                        f" ± {edge.position_error:.2g}"
                        if edge.position_error is not None and math.isfinite(edge.position_error)
                        else ""
                    )
                    self.cmb_line.addItem(
                        f"Fermi edge of the data (fitted at {edge.position:.3f}{error} eV, "
                        f"width {edge.fwhm:.2f} eV)",
                        edge.position,
                    )
                else:
                    self.cmb_line.addItem(f"Fermi edge: {self._fermi_error}", None)
                self.cmb_line.setEnabled(False)
            else:
                places = {position for _name, position in self._lines}
                # As many decimals as tell the lines apart.
                digits = next((n for n in range(2, 9) if len({f"{at:.{n}f}" for at in places}) == len(places)), 9)
                for name, position in self._lines:
                    self.cmb_line.addItem(f"{name} (fitted at {position:.{digits}f} eV)", position)
                if not self._lines:
                    self.cmb_line.addItem(self._no_line, None)
                self.cmb_line.setEnabled(bool(self._lines))
                matching = self._matching_line(label)
                if matching is not None:
                    self.cmb_line.setCurrentIndex(matching)
        if kind == "line":
            hint = TABLE_HINT
        elif kind == "fermi" and self._axis == "binding":
            hint = (
                "The Fermi level: 0 eV binding energy. "
                f"The edge is fitted {self._fermi_where}."
            )
        elif kind == "fermi":
            hint = "Type the kinetic energy of the Fermi level (hν − work function)."
        else:
            hint = "Type the energy this line should have."
        if kind == "fermi" and self._fermi is not None and self._fermi.doubt:
            hint = f"{hint} {self._fermi.doubt}"
        self.lbl_reference_hint.setText(hint)
        self._make_room()
        if energy is None:
            fitted = self.fitted_energy()
            energy = fitted if fitted is not None else 0.0
        self._put_reference(energy)
        self._show_shift()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._make_room()

    def _make_room(self) -> None:
        """The height its hint needs. A dialog on the screen does not grow by
        itself when the hint wraps into more lines, and Qt opens one that is
        wider than two thirds of the screen narrower, but not higher: the end
        of the remark on the ± of a Fermi edge was cut off."""
        if self.isVisible():
            self.layout().activate()
            self.resize(self.width(), max(self.height(), self.heightForWidth(self.width())))

    def _matching_line(self, reference: str) -> int | None:
        return self._levels.index(reference) if reference in self._levels else None

    def _line_changed(self) -> None:
        if self._kind() != "line" and self._references[self.cmb_reference.currentIndex()][1] is None:
            fitted = self.fitted_energy()  # typed: start from no shift
            if fitted is not None:
                self._put_reference(fitted)
        self._show_shift()

    def _put_reference(self, energy: float) -> None:
        with signals_blocked(self.spin_reference):
            self.spin_reference.set_rounded(energy, 2)
        self._set_reference = float(energy)

    def _reference_typed(self) -> None:
        self._set_reference = None
        self._show_shift()

    def reference_energy(self) -> float:
        if self._set_reference is not None:
            return self._set_reference
        return float(self.spin_reference.value())

    def _fermi_edge(self) -> ec.FermiEdge | None:
        if self._fermi is None and not self._fermi_error and self._fermi_source is not None:
            try:
                self._fermi = self._fermi_source()
            except ValueError as exc:
                self._fermi_error = str(exc)
        return self._fermi

    def fitted_energy(self) -> float | None:
        value = self.cmb_line.currentData()
        return float(value) if value is not None else None

    def shift(self) -> float | None:
        fitted = self.fitted_energy()
        if fitted is None:
            return None
        return ec.calibration_shift(self.reference_energy(), fitted)

    def _show_shift(self) -> None:
        shift = self.shift()
        if shift is None:
            self.lbl_shift.setText("—")
        else:
            self.lbl_shift.setText(f"<b>{signed(shift)} eV</b>, added to every energy")
        self.btn_shift.setEnabled(shift is not None and shift != 0.0)

    def apply_to(self) -> str:
        for key, button in self.apply_buttons.items():
            if button.isChecked():
                return key
        return "spectrum"

    def _apply_changed(self, *_args) -> None:
        apply_to = self.apply_to()
        with signals_blocked(self.chk_keep):
            if apply_to == "dataset":
                # The dataset's axis moves: its history keeps the shift.
                self.chk_keep.setChecked(True)
                self.chk_keep.setEnabled(False)
                self.chk_keep.setToolTip("The dataset's energy axis moves: its metadata keeps the shift")
            elif apply_to == "spectrum" and not self._has_dataset:
                self.chk_keep.setChecked(False)
                self.chk_keep.setEnabled(False)
                self.chk_keep.setToolTip("There is no dataset with this spectrum's energies to keep it in")
            else:
                self.chk_keep.setChecked(self._keep_wanted)
                self.chk_keep.setEnabled(True)
                self.chk_keep.setToolTip(
                    "Note the shift in the metadata of the datasets of the spectra "
                    "it moves (their energies stay)"
                )

    def _keep_toggled(self, on: bool) -> None:
        self._keep_wanted = bool(on)

    def _accept(self) -> None:
        if not self.btn_shift.isEnabled():
            return
        settings = app_settings()
        settings.setValue(SETTINGS_PREFIX + "reference", self.reference_label())
        if self._apply_choices is None:  # a choice of all three
            settings.setValue(SETTINGS_PREFIX + "apply_to", self.apply_to())
        settings.setValue(SETTINGS_PREFIX + "keep", "true" if self._keep_wanted else "false")
        self.accept()

    def calibration(self) -> Calibration:
        shift = self.shift()
        fitted = self.fitted_energy()
        line = FERMI if self._kind() == "fermi" else (
            self._lines[self.cmb_line.currentIndex()][0] if self._lines else ""
        )
        return Calibration(
            shift=float(shift if shift is not None else 0.0),
            reference=self.reference_label(),
            reference_energy=self.reference_energy(),
            line=line,
            fitted_energy=float(fitted if fitted is not None else math.nan),
            apply_to=self.apply_to(),
            keep=self.chk_keep.isChecked(),
        )


class CalibrationSteps:
    """The calibrations made from a profile window, for its ⌘Z and ⇧⌘Z
    and Edit > Undo and Redo. A calibration is the window's last step until
    its view changes; going back through the views (⌘Z) makes it the last
    step again. ``step(number, undo)`` makes or takes back a calibration."""

    def __init__(self, marquee, step: Callable[[int, bool], None]) -> None:
        self._marquee = marquee
        self._step = step
        # (calibration, where the view history stood): made, taken back.
        self._done: list[tuple[int, object]] = []
        self._undone: list[tuple[int, object]] = []
        self._previous = marquee.shortcut_handler
        marquee.shortcut_handler = self.shortcut

    def add(self, number: int) -> None:
        self._done.append((int(number), self._marquee.history_mark()))
        self._undone.clear()

    def _last(self, steps: list[tuple[int, object]]) -> bool:
        return bool(steps) and steps[-1][1] == self._marquee.history_mark()

    def can_undo(self) -> bool:
        return self._last(self._done)

    def can_redo(self) -> bool:
        return self._last(self._undone)

    def undo(self) -> bool:
        if not self.can_undo():
            return False
        entry = self._done.pop()
        self._step(entry[0], True)
        self._undone.append(entry)
        return True

    def redo(self) -> bool:
        if not self.can_redo():
            return False
        entry = self._undone.pop()
        self._step(entry[0], False)
        self._done.append(entry)
        return True

    def shortcut(self, command: str, run: bool) -> bool:
        """The graph's ⌘Z ("back") and ⇧⌘Z ("redo") while a calibration is
        the last step; otherwise the views (or another owner)."""
        if command == "back" and self.can_undo():
            if run:
                self.undo()
            return True
        if command == "redo" and self.can_redo():
            if run:
                self.redo()
            return True
        if self._previous is not None:
            return bool(self._previous(command, run))
        return False
