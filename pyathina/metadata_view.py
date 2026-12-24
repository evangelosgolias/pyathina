"""Metadata as a searchable table (Show metadata and the Inspector tab).

One row per entry: field and value; nested entries fold out. UTC time
stamps are shown in local time (the tooltip and copying give the stored
value). ⌘C copies the selected values.
"""

from __future__ import annotations

import pprint
import reprlib
from datetime import datetime

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QLineEdit,
    QMenu,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.formatting import composed

_RAW_ROLE = Qt.ItemDataRole.UserRole
_SEARCH_ROLE = Qt.ItemDataRole.UserRole + 1
# Lists and dicts up to this many entries open by themselves.
_AUTO_EXPAND = 20
_INLINE_SEQUENCE = 6


def _local_time(text: str) -> str | None:
    """``text`` (an ISO time stamp with a time zone) in local time."""
    if len(text) < 16 or "T" not in text:
        return None
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        return None
    return stamp.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _scalar(value) -> bool:
    return value is None or isinstance(value, (str, int, float, bool, complex))


def _text(value) -> str:
    if isinstance(value, str):
        return _local_time(value) or value
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_text(entry) for entry in value)
        return f"({inner})" if isinstance(value, tuple) else f"[{inner}]"
    return str(value)


class _Branch:
    """A list or dictionary of the metadata, as it is stored."""

    def __init__(self, value) -> None:
        self.value = value


# Its beginning, for the tooltip, however much it holds.
_BRIEF = reprlib.Repr()
_BRIEF.maxlevel, _BRIEF.maxdict, _BRIEF.maxlist, _BRIEF.maxtuple = 3, 12, 8, 8
_BRIEF.maxstring = _BRIEF.maxother = 120


def _stored(row: QTreeWidgetItem) -> str:
    """The value of a row as text."""
    kept = row.data(0, _RAW_ROLE)
    return pprint.pformat(kept.value, sort_dicts=False) if isinstance(kept, _Branch) else str(kept)


class MetadataView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search metadata…")
        self.search.setClearButtonEnabled(True)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Field", "Value"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.tree.setColumnWidth(0, 170)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        layout.addWidget(self.search)
        layout.addWidget(self.tree, stretch=1)
        self._metadata: dict = {}
        self._placeholder = ""
        self._closed: list[tuple[QTreeWidgetItem, list]] = []  # histories that are not filled in yet
        self.tree.itemExpanded.connect(self._fill)
        self.search.textChanged.connect(self._apply_filter)
        self.tree.customContextMenuRequested.connect(self._show_menu)
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), self.tree)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)
        copy.activated.connect(self.copy_selection)

    # ------------------------------------------------------------ content
    def set_metadata(self, metadata: dict) -> None:
        self._metadata = dict(metadata)
        self._closed.clear()
        self.tree.clear()
        for key, value in self._metadata.items():
            self._add(self.tree.invisibleRootItem(), str(key), value)
        for index in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(index)
            if 0 < item.childCount() <= _AUTO_EXPAND:
                item.setExpanded(True)
        self._apply_filter()

    def setPlaceholderText(self, text: str) -> None:  # noqa: N802 (Qt-like)
        self._placeholder = str(text)
        if not self._metadata:
            self.clear()

    def clear(self) -> None:
        self._metadata = {}
        self._closed.clear()
        self.tree.clear()
        if self._placeholder:
            item = QTreeWidgetItem([self._placeholder, ""])
            item.setFirstColumnSpanned(False)
            item.setDisabled(True)
            self.tree.addTopLevelItem(item)

    def toPlainText(self) -> str:  # noqa: N802 (Qt-like)
        """The whole metadata as text (also for "Copy all")."""
        if not self._metadata:
            return ""
        return pprint.pformat(self._metadata, width=100, sort_dicts=False)

    def _add(self, parent: QTreeWidgetItem, key: str, value) -> None:
        label = key[: -len("_utc")] if key.endswith("_utc") else key
        if isinstance(value, dict):
            item = QTreeWidgetItem([label, "" if value else "{}"])
            for child_key, child in value.items():
                self._add(item, str(child_key), child)
        elif isinstance(value, (list, tuple)) and not (
            len(value) <= _INLINE_SEQUENCE and all(_scalar(entry) for entry in value)
        ):
            item = QTreeWidgetItem([label, f"{len(value)} entries"])
            if key == "history":
                # What was done to a second dataset, with those of its own in
                # turn: filled in when it is opened, or searched.
                item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
                self._closed.append((item, value))
            else:
                for index, child in enumerate(value):
                    self._add(item, str(index), child)
        else:
            item = QTreeWidgetItem([label, _text(value)])
        if item.childCount() or key == "history" and isinstance(value, (list, tuple)):
            # Its text is made when it is copied: a history holds others in
            # turn, and the text of each branch took seconds at every click.
            item.setData(0, _RAW_ROLE, _Branch(value))
            stored = _BRIEF.repr(value)
        else:
            stored = value if isinstance(value, str) else pprint.pformat(value, sort_dicts=False)
            item.setData(0, _RAW_ROLE, stored)
        item.setData(
            0,
            _SEARCH_ROLE,
            composed(f"{key}\n{label}\n{item.text(1)}\n{stored if _scalar(value) else ''}").casefold(),
        )
        tooltip = stored if len(stored) <= 2000 else stored[:2000] + "…"
        if key != label:
            item.setToolTip(0, key)
        item.setToolTip(1, tooltip)
        parent.addChild(item)

    def _fill(self, opened: QTreeWidgetItem | None = None) -> None:
        """The entries of a history that is opened; without one, of all."""
        while todo := [one for one in self._closed if opened is None or one[0] is opened]:
            self._closed = [one for one in self._closed if one not in todo]
            for item, value in todo:
                for index, child in enumerate(value):
                    self._add(item, str(index), child)

    # ------------------------------------------------------------- search
    def _apply_filter(self, *_args) -> None:
        text = composed(self.search.text()).strip().casefold()
        if text:
            self._fill()

        def visit(item: QTreeWidgetItem, parent_matched: bool) -> bool:
            matched = not text or text in str(item.data(0, _SEARCH_ROLE) or "")
            child_match = False
            for index in range(item.childCount()):
                child_match = visit(item.child(index), parent_matched or matched) or child_match
            item.setHidden(not (matched or child_match or parent_matched))
            if text and child_match:
                item.setExpanded(True)
            return matched or child_match

        for index in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(index), False)

    # --------------------------------------------------------------- copy
    def _selected_rows(self) -> list[QTreeWidgetItem]:
        rows = self.tree.selectedItems()
        current = self.tree.currentItem()
        return rows or ([current] if current is not None else [])

    def copy_selection(self, *, with_fields: bool = False) -> None:
        rows = [row for row in self._selected_rows() if row.data(0, _RAW_ROLE) is not None]
        if not rows:
            return
        if len(rows) == 1 and not with_fields:
            text = _stored(rows[0])
        else:
            text = "\n".join(f"{row.text(0)}\t{_stored(row)}" for row in rows)
        QApplication.clipboard().setText(text)

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.toPlainText())

    def _show_menu(self, position) -> None:
        menu = QMenu(self)
        if self.tree.itemAt(position) is not None:
            menu.addAction("Copy value", self.copy_selection)
            menu.addAction("Copy field and value", lambda: self.copy_selection(with_fields=True))
        menu.addAction("Copy all metadata", self.copy_all)
        menu.exec(self.tree.viewport().mapToGlobal(position))
        menu.deleteLater()
