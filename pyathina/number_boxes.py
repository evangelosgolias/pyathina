"""How the number boxes (spin boxes) of all of athina's windows and dialogs
take what is typed:

* The mouse pressed outside a box, a menu opened or a command given by its
  keys (⌘↩) ends the typing first, as losing the focus does. A toolbar button
  does not take the focus, and on the Mac no button does: Run fit, Save and
  Subtract went on with the number from before the typing. The same for a
  name typed in its row, and a number in the cell of a table.
* A comma is the decimal point: while typing, and one alone in pasted text.
  The boxes all use the point, whatever the computer's own number format: the
  comma of the thousands made 3,67 into 367, and on a Swedish or German
  computer the point made 3.67 into 367.
* An exponent can be typed: a plain box refused the "e", and 2e-5 became 25.
* 3.5 (or 3,5, or .5) in a whole-number box, -5 in a box from 0 on, and 2e12
  where 1000 is the limit, are refused as a whole, not key by key (35, 5, 20):
  the number from before comes back. The button pressed with it, Return or a
  step (the arrows, the wheel) then does nothing: it must be pressed again,
  with the number the box shows.
* A box, field or cell being typed in is not filled again when the data
  change behind it (:func:`being_typed`, :func:`after_typing`): the old number
  came back in the middle of the new one, 16 over 4 became 46.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from weakref import WeakKeyDictionary

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QLocale, QObject, Qt
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractItemDelegate,
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QDoubleSpinBox,
    QLineEdit,
    QMenuBar,
    QSpinBox,
    QWidget,
)

from pyathina.qt_exit import install_application_event_filter


def take_typed(pressed: QWidget | None = None) -> bool:
    """Have the number box that is being edited take what was typed (a box
    nothing was typed into keeps its value); not when the mouse was
    ``pressed`` on the box itself or on its menu. False: it was a number the
    box cannot take."""
    box = QApplication.focusWidget()
    table = _typed_into(box)
    if table is not None:
        while pressed is not None:
            # In the table Qt sees to it. The field's own menu (Paste) belongs
            # to it as well: a window, which isAncestorOf() leaves out. A menu
            # of the menu bar does it as it opens, but for Edit (Undo Typing).
            if pressed is table or isinstance(pressed, QMenuBar):
                return True
            pressed = pressed.parentWidget()
        table.itemDelegate().commitData.emit(box)
        table.itemDelegate().closeEditor.emit(box, QAbstractItemDelegate.EndEditHint.NoHint)
        return True
    if not isinstance(box, QAbstractSpinBox):
        return True
    while pressed is not None:
        if pressed is box:
            return True
        pressed = pressed.parentWidget()
    taken = _take(box)
    _refill(box)
    return taken


def being_typed(widget: QWidget) -> bool:
    """Whether the user is typing into ``widget`` just now: a number box or a
    field with something typed that was not taken yet, or a table with a cell
    open."""
    if isinstance(widget, QAbstractItemView):
        return widget.state() == QAbstractItemView.State.EditingState
    if not widget.hasFocus():
        return False
    edit = widget if isinstance(widget, QLineEdit) else widget.findChild(QLineEdit)
    typed = edit.validator()
    return not typed.untouched() if isinstance(typed, _TypedNumber) else edit.isModified()


def after_typing(widget: QWidget, refill: Callable[[], object]) -> bool:
    """For what athina puts into ``widget`` by itself, when the data changed:
    False when nobody is typing there. Else it must stay as it is now, and
    ``refill()`` is called when the typing has ended, what was typed taken."""
    if not being_typed(widget):
        return False
    if widget not in _refills:
        ended = (
            widget.itemDelegate().closeEditor
            if isinstance(widget, QAbstractItemView)
            else widget.editingFinished
        )
        ended.connect(lambda *_args: _refill(widget), Qt.ConnectionType.SingleShotConnection)
    _refills[widget] = refill  # once, for all that changed meanwhile
    return True


_refills: WeakKeyDictionary[QWidget, Callable[[], object]] = WeakKeyDictionary()


def _refill(widget: QWidget) -> None:
    refill = _refills.pop(widget, None)
    if refill is not None:
        refill()


def _typed_into(editor: QWidget | None) -> QAbstractItemView | None:
    """The table or tree that ``editor``, open on one of its cells, belongs to."""
    viewport = editor.parentWidget() if editor is not None else None
    table = viewport.parentWidget() if viewport is not None else None
    try:
        if (
            isinstance(table, QAbstractItemView)
            and table.viewport() is viewport
            and table.state() == QAbstractItemView.State.EditingState
        ):
            return table
    except RuntimeError:  # a table that Qt made itself
        pass
    return None


def _take(box: QAbstractSpinBox, *, qt_follows: bool = False) -> bool:
    """``qt_follows``: Return, or the focus leaving, with which Qt reads the
    box itself. (Read twice, 2e-12 would be the 0.00000000 it is shown as.)"""
    typed = box.findChild(QLineEdit).validator()
    if isinstance(typed, _TypedNumber):
        if typed.untouched():
            return True
        if not typed.take():
            return False
    if not qt_follows:
        box.interpretText()
    return True


# A number, or the beginning of one: 3.5, 2e, 2e-5.
_NUMBER = re.compile(r"[+-]?(\d+[.,]?\d*|[.,]\d+)([eE][+-]?\d*)?")
# Pasted with the thousands apart: 1,234.5 and 1.234,5.
_GROUPED = re.compile(r"[+-]?[1-9]\d{0,2}(?:(,)\d{3}(?:,\d{3})*\.\d+|(\.)\d{3}(?:\.\d{3})*,\d+)")

# Two numbers (cells of a table: 12 13), not one with its thousands apart.
_TWO_NUMBERS = re.compile(r"\d\s*[\t\r\n]\s*\d|\d\s+(?=\d)(?!\d{3}(?!\d))")


class _TypedNumber(QValidator):
    """A box's own validator, given a point for a comma. A number with an
    exponent, and 3.5 in a whole-number box, stay in the box as they are
    typed; :meth:`take` then takes or refuses all of it."""

    def __init__(self, box: QAbstractSpinBox, edit: QLineEdit) -> None:
        super().__init__(box)
        self._own = edit.validator()
        self.start_over()
        edit.textEdited.connect(self._typed)
        edit.textChanged.connect(self._followed)  # after the box's own slot

    def start_over(self) -> None:
        self._before = self._last = None

    def untouched(self) -> bool:
        return self._before is None

    def _typed(self, _text: str) -> None:
        # The value before the typing: a box that follows each key has the
        # 3 of a refused 3.5 by then.
        value = self.parent().value()
        if self._before is None or value != self._last:
            self._before = self._last = value

    def _followed(self, _text: str) -> None:
        if self._before is not None:
            self._last = self.parent().value()

    def _number(self, text: str) -> str:
        box = self.parent()
        return text.removeprefix(box.prefix()).removesuffix(box.suffix())

    def _own_takes(self, text: str) -> bool:
        return self._own.validate(text, len(text))[0] == QValidator.State.Acceptable

    def _exponent_state(self, text: str, number: str) -> QValidator.State:
        box = self.parent()
        try:
            value = float(number)
        except ValueError:  # 2e-
            return QValidator.State.Intermediate
        taken = isinstance(box, QDoubleSpinBox) and box.minimum() <= value <= box.maximum()
        # 1.25e2 has too many decimals to Qt: set as a value, which Qt rounds.
        taken = taken and (self._own_takes(text) or round(value, box.decimals()) == value)
        return QValidator.State.Acceptable if taken else QValidator.State.Intermediate

    def validate(self, text: str, position: int):
        number = self._number(text)
        plain = number.replace("\u2212", "-")  # as athina writes it
        if grouped := _GROUPED.fullmatch(plain.strip()):
            plain = plain.replace(grouped[1] or grouped[2], "")
        if plain.count(",") == 1 and "." not in plain:
            plain = plain.replace(",", ".")
        if plain != number:
            text, number = text.replace(number, plain), plain
            position = min(position, len(text))
        typed = _NUMBER.fullmatch(number.strip())
        if typed and typed[2]:
            return self._exponent_state(text, number), text, position
        # What this box cannot take stays in it from its first sign on ("-",
        # "."): with that left out, the rest was another number (5 of -5, .5).
        box = self.parent()
        wrong = "." in number and isinstance(box, QSpinBox) or "-" in number and box.minimum() >= 0
        if wrong and _NUMBER.fullmatch(number.strip() + "0"):
            # With its unit, as Qt has it. Where that was typed over (three
            # clicks mark it, too) Qt wrote it again at -0 of -0.32: 0.00 eV.
            position += len(box.prefix()) if not text.startswith(box.prefix()) else 0
            return QValidator.State.Intermediate, f"{box.prefix()}{number}{box.suffix()}", position
        return self._own.validate(text, position)

    def fixup(self, text: str) -> str:
        return self._own.fixup(text)

    def take(self) -> bool:
        """Make what was typed ready for the box to read. False: it is a
        number the box cannot take, and the value from before the typing is
        back."""
        box = self.parent()
        text, before = box.findChild(QLineEdit).text(), self._before
        self.start_over()
        number = "".join(self._number(text).split())  # 12 000 is a number too
        typed = _NUMBER.fullmatch(number)
        if not number or typed and (  # (emptied: the old number stayed, out of sight)
            _TWO_NUMBERS.search(self._number(text))
            or self.validate(text, 0)[0] != QValidator.State.Acceptable
        ):
            box.setValue(before)
            # Qt changes the text without a word: OK of its own dialogs
            # (Set scale…, Random sample) stayed greyed out.
            edit = box.findChild(QLineEdit)
            edit.textChanged.emit(edit.text())
            box.selectAll()
            return False
        if typed and typed[2] and not self._own_takes(text):
            box.setValue(float(number))
        return True


# Return, and the steps: Up made 3.5 in a whole-number box 3, and 1.25e2 1.25.
_TAKING_KEYS = (
    Qt.Key.Key_Return, Qt.Key.Key_Enter,
    Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown,
)


class _NumberBoxFilter(QObject):
    # The number was refused as the press took the focus from its box, just
    # before the press itself comes here (not on the Mac).
    _refused_by_press = False

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        """True: a button, Return or keys that would go on with another
        number than the one typed."""
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            if not isinstance(watched, QWidget):
                return False
            if isinstance(watched, QSpinBox | QDoubleSpinBox) and watched.hasFocus():  # its arrows
                return not _take(watched, qt_follows=True)
            refused = not take_typed(watched) or self._refused_by_press
            self._refused_by_press = False
            return refused and isinstance(watched, QAbstractButton) and (
                watched.text().replace("&", "") not in ("Cancel", "Close")
            )
        elif kind == QEvent.Type.Wheel:
            # The wheel takes the focus as a press does; no press comes now.
            self._refused_by_press = False
            if isinstance(watched, QSpinBox | QDoubleSpinBox) and watched.hasFocus():
                return not _take(watched, qt_follows=True)
        elif kind == QEvent.Type.Shortcut:
            return not take_typed()
        elif not isinstance(watched, QSpinBox | QDoubleSpinBox):
            return False
        elif kind == QEvent.Type.FocusIn:
            self._prepare(watched)
        elif kind == QEvent.Type.FocusOut:
            taken = _take(watched, qt_follows=True)
            self._refused_by_press = not taken and event.reason() == Qt.FocusReason.MouseFocusReason
        elif kind == QEvent.Type.KeyPress and event.key() in _TAKING_KEYS:
            return not _take(watched, qt_follows=True)
        return False

    def _prepare(self, box: QSpinBox | QDoubleSpinBox) -> None:
        # Not lineEdit(): PyQt refuses it for a box Qt made itself
        # (QInputDialog's, as in Set scale…).
        edit = box.findChild(QLineEdit)
        if isinstance(edit.validator(), _TypedNumber):
            edit.validator().start_over()
            return
        # Kept here: nothing else keeps the Python side of a box Qt
        # made, and without it the validator refuses every text.
        _validators[:] = [kept for kept in _validators if not sip.isdeleted(kept)]
        _validators.append(_TypedNumber(box, edit))
        edit.setValidator(_validators[-1])


_validators: list[_TypedNumber] = []
_filter: _NumberBoxFilter | None = None


def install(app: QApplication | None = None) -> None:
    """Once per application, before its windows are made (they keep the
    number format they are made with)."""
    global _filter
    app = app or QApplication.instance()
    if app is None or _filter is not None:
        return
    QLocale.setDefault(QLocale.c())
    _filter = _NumberBoxFilter(app)
    install_application_event_filter(_filter, app)
