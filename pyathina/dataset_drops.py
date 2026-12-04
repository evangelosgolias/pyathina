"""Datasets dragged from the Data Browser onto a tool's dataset list.

The Data Browser drags datasets as their ids (:data:`DATASET_MIME_TYPE`, a
JSON list in the order of the tree). A list of datasets in a tool window
(w1 and w2 of the sum rules, the maps of the RGB composite…) that takes
drops picks the dropped dataset as if it were chosen from the list: it
emits ``currentIndexChanged`` and ``activated``. Several datasets dropped
together fill that list and the ones after it in its group (w1 then w2;
red, green, blue). A dataset the list does not offer (another kind or
shape) is refused, and the cursor says so.
"""

from __future__ import annotations

import json

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QMimeData, QObject, Qt
from PyQt6.QtWidgets import QComboBox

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

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        kind = event.type()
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
            event.ignore()
            return True
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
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
