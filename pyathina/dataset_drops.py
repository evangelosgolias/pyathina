"""Datasets dragged from the Data Browser onto a tool's dataset list.

The Data Browser drags datasets as their ids (:data:`DATASET_MIME_TYPE`, a
JSON list in the order of the tree). A list of datasets in a tool window
(w1 and w2 of the sum rules, the maps of the RGB composite…) that takes
drops picks the dropped dataset as if it were chosen from the list: it
emits ``currentIndexChanged`` and ``activated``. Several datasets dropped
together fill that list and the ones after it in its group (w1 then w2;
red, green, blue). While datasets a list takes are over it, the lists they
would fill light up (a frame drawn on top: the list keeps its look and
size). A dataset the list does not offer (another kind or shape) is
refused, and the cursor says so. Another widget (a table of references…)
takes them with :func:`accept_dataset_drops_on`, which asks the tool which
datasets it uses and hands it those dropped.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QMimeData, QObject, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QAbstractScrollArea, QComboBox, QWidget

from pyathina.theme import tokens

DATASET_MIME_TYPE = "application/x-pyathina-dataset-id"


def decode_dataset_ids(payload: str) -> list[str]:
    """The ids of a drag: a JSON list (or one id), without repeats."""
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        decoded = payload
    if isinstance(decoded, list):
        return list(dict.fromkeys(str(item) for item in decoded if str(item).strip()))
    value = str(decoded).strip()
    return [value] if value else []


def dropped_dataset_ids(mime: QMimeData | None) -> list[str]:
    if mime is None or not mime.hasFormat(DATASET_MIME_TYPE):
        return []
    return decode_dataset_ids(bytes(mime.data(DATASET_MIME_TYPE)).decode("utf-8"))


def dataset_mime(item_ids) -> QMimeData:
    """What the Data Browser drags for these datasets."""
    mime = QMimeData()
    mime.setData(DATASET_MIME_TYPE, json.dumps([str(i) for i in item_ids]).encode("utf-8"))
    return mime


class _DropLight(QWidget):
    """The light over a list that datasets being dragged would fill."""

    def __init__(self, combo: QWidget) -> None:
        super().__init__(combo)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        accent = QColor(tokens().accent)
        fill = QColor(accent)
        fill.setAlpha(40)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(accent, 2))
        painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5, 5)
        painter.end()


def _set_light(combo: QWidget, on: bool) -> None:
    light = combo.findChild(_DropLight, options=Qt.FindChildOption.FindDirectChildrenOnly)
    if not on:
        if light is not None:
            light.hide()
        return
    if light is None:
        light = _DropLight(combo)
    light.setGeometry(combo.rect())
    light.raise_()
    light.show()


def is_lit(combo: QWidget) -> bool:
    """Whether the list is lit as a drop target now."""
    light = combo.findChild(_DropLight, options=Qt.FindChildOption.FindDirectChildrenOnly)
    return light is not None and not light.isHidden()


class _DropFilter(QObject):
    """Takes the drag events of the lists of one group (see the module)."""

    def __init__(self, combos: tuple[QComboBox, ...]) -> None:
        super().__init__(combos[0])
        self._combos = combos

    def _usable(self) -> list[QComboBox]:
        return [combo for combo in self._combos if not sip.isdeleted(combo)]

    def _plan(self, combo: QComboBox, mime) -> list[tuple[QComboBox, int]]:
        """Which list gets which entry: the dropped datasets the lists
        offer, in order, from ``combo`` on."""
        if not combo.isEnabled():
            return []
        ids = dropped_dataset_ids(mime)
        if not ids:
            return []
        combos = self._usable()
        targets = combos[combos.index(combo):] if combo in combos else [combo]
        plan = []
        for target in targets:
            while ids:
                index = target.findData(ids.pop(0))
                if index >= 0:
                    plan.append((target, index))
                    break
            if not ids:
                break
        return plan

    def _light(self, lit=()) -> None:
        """Light the lists in ``lit``, and no other list of the group."""
        for target in self._usable():
            _set_light(target, target in lit)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        kind = event.type()
        if kind == QEvent.Type.DragLeave:
            self._light()
            return False
        if kind not in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop):
            return False
        combo = watched if isinstance(watched, QComboBox) else watched.parent()
        if not isinstance(combo, QComboBox) or not dropped_dataset_ids(event.mimeData()):
            return False  # not datasets: the widget's own handling
        if kind == QEvent.Type.DragEnter:
            for target in self._usable():  # lists that refill when they open
                refill = getattr(target, "refill", None)
                if callable(refill):
                    refill()
        plan = self._plan(combo, event.mimeData())
        if not plan:
            self._light()
            event.ignore()
            return True
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self._light(() if kind == QEvent.Type.Drop else [target for target, _index in plan])
        if kind == QEvent.Type.Drop:
            changed = []
            for target, index in plan:
                target.setCurrentIndex(index)
                changed.append((target, index))
            for target, index in changed:  # as when chosen from the list
                target.activated.emit(index)
        return True


def accept_dataset_drops(*combos: QComboBox) -> None:
    """Let these lists of datasets (one group, in order) take datasets
    dragged from the Data Browser."""
    combos = tuple(combo for combo in combos if combo is not None)
    if not combos:
        return
    drop_filter = _DropFilter(combos)
    for combo in combos:
        combo.setAcceptDrops(True)
        combo.installEventFilter(drop_filter)
        line_edit = combo.lineEdit()
        if line_edit is not None:  # an editable list: its field gets the drag
            line_edit.installEventFilter(drop_filter)


class _WidgetDropFilter(QObject):
    """Datasets dropped on a widget that is not a list to pick from (a
    table of reference spectra, say): see ``accept_dataset_drops_on``."""

    def __init__(
        self,
        widget: QWidget,
        usable: Callable[[list[str]], list[str]],
        dropped: Callable[[list[str]], None],
    ) -> None:
        super().__init__(widget)
        self._widget = widget
        self._usable = usable
        self._dropped = dropped
        # The datasets of the drag over the widget now and those it takes:
        # asked once as the drag comes in, not at every move.
        self._drag: tuple[tuple[str, ...], list[str]] | None = None

    def eventFilter(self, _watched, event) -> bool:  # noqa: N802 (Qt API)
        kind = event.type()
        if kind == QEvent.Type.DragLeave:
            self._drag = None
            _set_light(self._widget, False)
            return False
        if kind not in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop):
            return False
        ids = dropped_dataset_ids(event.mimeData())
        if not ids:
            return False  # not datasets: the widget's own handling
        if (
            kind == QEvent.Type.DragMove
            and self._drag is not None
            and self._drag[0] == tuple(ids)
        ):
            ids = self._drag[1]
        else:
            asked = tuple(ids)
            ids = self._usable(ids) if self._widget.isEnabled() else []
            self._drag = (asked, ids) if kind != QEvent.Type.Drop else None
        if not ids:
            _set_light(self._widget, False)
            event.ignore()
            return True
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        _set_light(self._widget, kind != QEvent.Type.Drop)
        if kind == QEvent.Type.Drop:
            self._dropped(ids)
        return True


def accept_dataset_drops_on(
    widget: QWidget,
    usable: Callable[[list[str]], list[str]],
    dropped: Callable[[list[str]], None],
) -> None:
    """Let ``widget`` take datasets dragged from the Data Browser:
    ``usable(ids)`` gives the ones it takes (none: the drop is refused,
    and the cursor says so), ``dropped(ids)`` gets them. It lights up while
    datasets it takes are over it, as the lists of ``accept_dataset_drops``
    do."""
    drop_filter = _WidgetDropFilter(widget, usable, dropped)
    widget.setAcceptDrops(True)
    widget.installEventFilter(drop_filter)
    if isinstance(widget, QAbstractScrollArea):  # the drag goes to its viewport
        widget.viewport().setAcceptDrops(True)
        widget.viewport().installEventFilter(drop_filter)
