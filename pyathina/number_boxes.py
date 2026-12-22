"""How the number boxes (spin boxes) of all of athina's windows and dialogs
take what is typed:

* The mouse pressed outside a box, a menu opened or a command given by its
  keys (⌘↩) ends the typing first, as losing the focus does. A toolbar button
  does not take the focus, and on the Mac no button does: Run fit, Save and
  Subtract went on with the number from before the typing.
* A comma is the decimal point: while typing, and one alone in pasted text.
  The boxes all use the point, whatever the computer's own number format: the
  comma of the thousands made 3,67 into 367, and on a Swedish or German
  computer the point made 3.67 into 367.
* An exponent can be typed: a plain box refused the "e", and 2e-5 became 25.
"""

from __future__ import annotations

import re

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QLocale, QObject
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDoubleSpinBox,
    QLineEdit,
    QWidget,
)

from pyathina.qt_exit import install_application_event_filter


def take_typed(pressed: QWidget | None = None) -> None:
    """Have the number box that is being edited take what was typed (a box
    nothing was typed into keeps its value); not when the mouse was
    ``pressed`` on the box itself or on its menu."""
    box = QApplication.focusWidget()
    if not isinstance(box, QAbstractSpinBox):
        return
    while pressed is not None:
        if pressed is box:
            return
        pressed = pressed.parentWidget()
    box.interpretText()


# "2e" or "2e-", on the way to 2e-5.
_EXPONENT_BEGUN = re.compile(r"[+-]?(\d+[.,]?\d*|[.,]\d+)[eE][+-]?")


class _CommaValidator(QValidator):
    """A box's own validator, given a point for a comma, that lets an
    exponent be begun."""

    def __init__(self, box: QDoubleSpinBox, edit: QLineEdit) -> None:
        super().__init__(box)
        self._own = edit.validator()

    def validate(self, text: str, position: int):
        box = self.parent()
        number = text.removeprefix(box.prefix()).removesuffix(box.suffix())
        if number.count(",") == 1 and "." not in number:
            text = text.replace(number, number.replace(",", "."))
        result = self._own.validate(text, position)
        if result[0] == QValidator.State.Invalid and _EXPONENT_BEGUN.fullmatch(number.strip()):
            return QValidator.State.Intermediate, text, position
        return result

    def fixup(self, text: str) -> str:
        return self._own.fixup(text)


class _NumberBoxFilter(QObject):
    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            if isinstance(watched, QWidget):
                take_typed(watched)
        elif kind == QEvent.Type.Shortcut:
            take_typed()
        elif kind == QEvent.Type.FocusIn and isinstance(watched, QDoubleSpinBox):
            # Not lineEdit(): PyQt refuses it for a box Qt made itself
            # (QInputDialog's, as in Set scale…).
            edit = watched.findChild(QLineEdit)
            if not isinstance(edit.validator(), _CommaValidator):
                # Kept here: nothing else keeps the Python side of a box Qt
                # made, and without it the validator refuses every text.
                _validators[:] = [kept for kept in _validators if not sip.isdeleted(kept)]
                _validators.append(_CommaValidator(watched, edit))
                edit.setValidator(_validators[-1])
        return False


_validators: list[_CommaValidator] = []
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
