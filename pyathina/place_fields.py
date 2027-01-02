"""Places to read and to type: x and y of a cursor in the strip under an image
(:class:`PlaceField`), and the line over the graph of a profile with the ends
of its line or the middle of its area (:class:`PlaceRow`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QAbstractButton, QGridLayout, QLineEdit, QSizePolicy, QWidget

from pyathina.formatting import compact_number, parse_finite
from pyathina.plain_text import plain_label
from pyathina.ui_features import say_in_window

PLACE_DIGITS = 7


def short_names(x: str, y: str) -> tuple[str, str]:
    """What two axes are called beside their fields: as the image calls them
    when both have short names (kx and E; y and x once they were exchanged),
    else x and y."""
    return (x, y) if x != y and max(len(x), len(y)) <= 3 else ("x", "y")


def unit_of_places(x: str, y: str) -> str:
    """The unit of places on an image: one for both axes, or "(µm, eV)"."""
    x, y = str(x or "").strip(), str(y or "").strip()
    return x if x == y else f"({x or 'no unit'}, {y or 'no unit'})"


def place_text(number: float, coords) -> str:
    """A place on the axis ``coords``, with seven digits, and with more where
    those would leave out a ten-thousandth of a pixel (an axis from 700 to
    700.1 eV): what is shown is the place."""
    steps = np.abs(np.diff(np.asarray(coords, dtype=np.float64)))
    steps = steps[steps > 0.0]
    digits = PLACE_DIGITS
    if steps.size and number:
        small = 1e-4 * float(steps.min())
        if abs(number) < 1e-6 * small:  # read from the screen: 3.6e-15 for 0
            return "0"
        digits = math.floor(math.log10(abs(number))) - math.floor(math.log10(small)) + 1
    return compact_number(number, min(max(digits, PLACE_DIGITS), 16))


class PlaceField(QLineEdit):
    """x or y of a place. What is typed counts from ↵, Tab or a click
    elsewhere on; Esc puts the old number back."""

    typed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._number = self._shown = ""
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(44)
        self.editingFinished.connect(self._finished)

    def sizeHint(self):  # noqa: N802 (Qt API)
        """Wide enough for the seven digits a place has."""
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance("000.0000") + 14)
        return hint

    def number(self) -> str:
        """The place as it was last shown, whatever is typed now."""
        return self._number

    def given(self) -> str:
        """What stands in the field for the one who reads it: what was typed,
        or else the whole number, also where there is room for a part."""
        return self._number if self.text() == self._shown else self.text()

    def set_number(self, text: str) -> None:
        """The place now; a number being typed stays."""
        self._number = text
        if not (self.hasFocus() and self.isModified()):
            self.put_back()

    def put_back(self) -> None:
        self._shown = self._text_that_fits()
        if self.text() != self._shown:
            self.setText(self._shown)
            self.setCursorPosition(0)
        self.setModified(False)

    def _text_that_fits(self) -> str:
        return self._number

    def _finished(self) -> None:
        if self.isModified():
            self.setModified(False)
            self.typed.emit(self.text())

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape:
            self.put_back()
            return
        super().keyPressEvent(event)


class WideField(PlaceField):
    """A field that grows with the longest number it has shown: without its
    end, 1.234567e-06 reads as 1.23. Where there is no room for that it shows
    fewer digits, and the whole number once it has the keys."""

    _MARGIN = 14

    def __init__(self) -> None:
        super().__init__()
        self.characters = 8
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance("-0e-00") + self._MARGIN)

    def sizeHint(self):  # noqa: N802 (Qt API)
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance("0" * self.characters) + self._MARGIN)
        return hint

    def set_characters(self, count: int) -> None:
        if count != self.characters:
            self.characters = count
            self.updateGeometry()

    def set_number(self, text: str) -> None:
        super().set_number(text)
        self.set_characters(max(self.characters, len(text)))

    def _text_that_fits(self) -> str:
        number = parse_finite(self._number)
        if self.hasFocus() or number is None:
            return self._number
        shorter = (compact_number(number, digits) for digits in range(PLACE_DIGITS, 0, -1))
        room = self.width() - self._MARGIN
        texts = [self._number, *shorter]
        return next((text for text in texts if self.fontMetrics().horizontalAdvance(text) <= room), texts[-1])

    def _fit_again(self) -> None:
        if self.text() == self._shown:  # else it was typed, and is to be corrected
            self.put_back()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit_again()

    def focusInEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().focusInEvent(event)
        self._fit_again()

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().focusOutEvent(event)
        self._fit_again()


class PlaceRow(QWidget):
    """From x y to x y, or Centre x y, over the graph of a profile. Where the
    window is too narrow for one line, each place has its own; the row never
    makes its window wider."""

    _GAP = 6
    _COLUMNS = 6  # of one place, with the unit's or the gap before the next one

    def __init__(self, captions: Sequence[str], of: str) -> None:
        super().__init__()
        self.of = of  # "line" or "area"
        # Takes the line or area to the places typed; False when it stays.
        self.move_to: Callable[[list[tuple[float, float]]], bool] | None = None
        self.places: list[tuple[float, float]] = []  # shown, with every digit
        self.names = ("x", "y")
        self.fields: list[PlaceField] = []
        self._labels = []
        self._rows: list[list[QWidget]] = []  # of each place: its caption, x, its field, y, its field
        for caption in captions:
            row = [plain_label(caption)]
            for axis in "xy":
                label, field = plain_label(axis), WideField()
                field.setAccessibleName(f"{caption} {axis}")
                field.typed.connect(lambda _text: self.take_typed())
                field.setEnabled(False)
                self._labels.append(label)
                self.fields.append(field)
                row += [label, field]
            self._rows.append(row)
        self.lbl_unit = plain_label()
        self._beside = False
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(self._GAP)
        self._grid.setVerticalSpacing(4)
        self._grid.setColumnStretch(len(self._rows) * self._COLUMNS, 1)
        if len(self._rows) > 1:
            self._grid.setColumnMinimumWidth(self._COLUMNS - 1, 2 * self._GAP)
        self._arrange(True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def _arrange(self, beside: bool) -> None:
        """The places beside each other, or one below the other."""
        if beside == self._beside:
            return
        self._beside = beside
        for index, row in enumerate(self._rows):
            line, first = (0, index * self._COLUMNS) if beside else (index, 0)
            for column, widget in enumerate([*row, *([self.lbl_unit] if row is self._rows[-1] else [])]):
                self._grid.addWidget(widget, line, first + column)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        widgets = [*sum(self._rows, []), self.lbl_unit]
        wanted = sum(widget.sizeHint().width() + self._GAP for widget in widgets) + 3 * self._GAP * (len(self._rows) - 1)
        self._arrange(len(self._rows) == 1 or wanted <= self.width())

    def show_places(self, places, axes=((), ()), names=("x", "y"), unit: str = "") -> None:
        """The places now ([]: there is no line or area), on an image with
        these values, names and unit of its ``axes``."""
        self.places = [tuple(float(value) for value in place) for place in places]
        numbers = [value for place in self.places for value in place]
        texts = [place_text(number, axes[index % 2]) for index, number in enumerate(numbers)]
        texts = texts or [""] * len(self.fields)
        self.names = names
        self.lbl_unit.setText(unit)
        for index, label in enumerate(self._labels):
            label.setText(names[index % 2])
        for index, field in enumerate(self.fields):
            field.setEnabled(bool(numbers))
            field.setToolTip(
                f"{names[index % 2]} = {compact_number(numbers[index], 15)}\nType a number: the {self.of} follows"
                if numbers else ""
            )
        if texts != [field.number() for field in self.fields]:  # else what could not be taken stays to be corrected
            for field, text in zip(self.fields, texts):
                field.set_number(text)
        self._fit()

    def take_before(self, buttons: QWidget) -> None:
        """What is typed counts before one of these buttons acts: on the Mac
        a click leaves the field its focus."""
        for button in buttons.findChildren(QAbstractButton):
            button.pressed.connect(self.take_typed)

    def take_typed(self) -> None:
        """Move the line or area to what the fields say. A number that nobody
        changed stays as it is with every digit, also those not shown."""
        if not self.places or self.move_to is None:
            return
        numbers = []
        for index, field in enumerate(self.fields):
            value, shown = parse_finite(field.given()), parse_finite(field.number())
            if value is None:
                self.say(f"{self.names[index % 2]} needs a number: the {self.of} stays.")
                return
            numbers.append(self.places[index // 2][index % 2] if value == shown else value)
        places = list(zip(numbers[::2], numbers[1::2]))
        if places == self.places or self.move_to(places):
            for field in self.fields:
                field.put_back()

    def say(self, message: str) -> None:
        """At the lower edge of the window."""
        say_in_window(self.window(), message)
