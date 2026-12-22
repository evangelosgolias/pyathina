"""Names are shown as they were typed.

Qt takes a text for HTML where it finds a tag in it: a dataset called <I>, a
mean intensity, was missing in the question that deletes it. pyqtgraph takes
every title, legend and axis name for HTML: "T<TN" was drawn as "T".

* :func:`plain_label` is a label for names and messages;
* the message boxes, the dialogs that ask for a value and the tooltips, which
  Qt makes by itself, show plain text (:func:`install`);
* :func:`html_text` is a name for where HTML is written.
"""

from __future__ import annotations

import html

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QApplication, QInputDialog, QLabel, QMessageBox, QProgressDialog

from pyathina.qt_exit import install_application_event_filter


def html_text(text) -> str:
    """HTML that shows ``text`` as it is."""
    return html.escape(str(text), quote=False)


def plain_label(text: str = "", parent=None) -> QLabel:
    """A label that shows any text as it is."""
    label = QLabel(parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(str(text))
    return label


_axis_label_string = pg.AxisItem.labelString


def _plain_axis_label_string(axis) -> str:
    """pyqtgraph's HTML of an axis's name and unit, with both as they are
    (athina reads them back from ``labelText``, so they stay)."""
    name, units = axis.labelText, axis.labelUnits
    axis.labelText, axis.labelUnits = html_text(name), html_text(units)
    try:
        return _axis_label_string(axis)
    finally:
        axis.labelText, axis.labelUnits = name, units


pg.AxisItem.labelString = _plain_axis_label_string


class _PlainTextFilter(QObject):
    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() != QEvent.Type.Polish or not isinstance(watched, QLabel):
            return False
        if watched.textFormat() != Qt.TextFormat.AutoText:
            return False
        # A tooltip's label gets its text later; the others have it by now.
        if watched.inherits("QTipLabel") or (
            # (Not Qt.mightBeRichText: it is missing where a script looked into
            # Qt before the import of QtGui, which adds it.)
            any(sign in watched.text() for sign in ("<", "&lt;"))
            and isinstance(watched.window(), QMessageBox | QInputDialog | QProgressDialog)
        ):
            watched.setTextFormat(Qt.TextFormat.PlainText)
        return False


_filter: _PlainTextFilter | None = None


def install(app: QApplication | None = None) -> None:
    """Once per application."""
    global _filter
    app = app or QApplication.instance()
    if app is None or _filter is not None:
        return
    _filter = _PlainTextFilter(app)
    install_application_event_filter(_filter, app)
