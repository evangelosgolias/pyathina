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
"""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QLocale, QObject
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QDoubleSpinBox, QWidget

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


class _CommaValidator(QValidator):
    """A box's own validator, given a point for a comma."""

    def __init__(self, box: QDoubleSpinBox) -> None:
        super().__init__(box)
        self._own = box.lineEdit().validator()

    def validate(self, text: str, position: int):
        box = self.parent()
        number = text.removeprefix(box.prefix()).removesuffix(box.suffix())
        if number.count(",") == 1 and "." not in number:
            text = text.replace(number, number.replace(",", "."))
        return self._own.validate(text, position)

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
            edit = watched.lineEdit()
            if not isinstance(edit.validator(), _CommaValidator):
                edit.setValidator(_CommaValidator(watched))
        return False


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
