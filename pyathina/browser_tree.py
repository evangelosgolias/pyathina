"""The trees of folders and datasets: the Data Browser's own
(DataBrowserTree, with drag and drop and the hint shown while the
experiment is empty) and those of other experiments opened to browse
(ExperimentSourceTree in an ExperimentBrowserWindow).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from PyQt6 import sip
from PyQt6.QtCore import pyqtSignal, QItemSelectionModel, QMimeData, QPoint, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QDrag,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QPainter,
    QPen,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.browser_items import (
    _folder_tooltip,
    _item_shape_text,
    _item_size_text,
    _item_type_icon,
    _item_type_text,
    _set_size_cell,
    _set_type_icon,
)
from pyathina.dataset_drops import DATASET_MIME_TYPE, decode_dataset_ids
from pyathina.experiment import Experiment, ExperimentFolder, ROOT_FOLDER_ID, data_nbytes
from pyathina.formatting import composed
from pyathina.icons import icon
from pyathina.qt_signals import signals_blocked
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.theme import (
    drop_target_style,
    set_label_role,
    tokens as theme_tokens,
)
from pyathina.ui_features import defer_call, FlowLayout


def _natural_key(text: str) -> tuple:
    """"wave2" before "wave10"; case left aside."""
    return tuple(
        (0, int(part), "") if part.isascii() and part.isdigit() else (1, 0, part)
        for part in re.split(r"([0-9]+)", str(text).casefold())
        if part
    )


class _SourceRow(QTreeWidgetItem):
    """A row of a browsed experiment that sorts by what its columns mean:
    names naturally, shapes by their points, sizes by their bytes. Folders
    stay above datasets, whichever way a column is sorted."""

    def __init__(self, texts, *, folder: bool, points: int = 0, nbytes: int = 0) -> None:
        super().__init__(texts)
        self.folder = bool(folder)
        self.points = int(points)
        self.nbytes = int(nbytes)

    def _key(self, column: int):
        if column == 1:
            return (self.points, _natural_key(self.text(1)))
        if column == 2:
            return (self.nbytes, _natural_key(self.text(0)))
        return (_natural_key(self.text(column)), _natural_key(self.text(0)))

    def __lt__(self, other: QTreeWidgetItem) -> bool:
        if not isinstance(other, _SourceRow):
            return super().__lt__(other)
        tree = self.treeWidget()
        column = tree.sortColumn() if tree is not None else 0
        if self.folder != other.folder:
            descending = tree is not None and tree.header().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
            # Folders first: Qt reverses the comparison when descending.
            return self.folder != descending
        return self._key(column) < other._key(column)


class ExperimentSourceTree(QTreeWidget):
    MIME_TYPE = "application/x-pyathina-experiment-nodes"
    # Return, a double-click or the right-click menu: the selected rows
    # (as a drag carries them).
    take_requested = pyqtSignal(dict)

    def __init__(
        self,
        experiment: Experiment,
        source_path: str | Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.experiment = experiment
        self.source_path = str(Path(source_path).expanduser().resolve())
        self.setHeaderLabels(["Name", "Shape", "Size", "Type"])
        self.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setAlternatingRowColors(True)
        self._populate()
        # The name takes the room; shape, size and type what they need (the
        # type was cut off, with a scroll bar, at the window's first size).
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.itemDoubleClicked.connect(lambda item, _column: self._activated(item))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_menu)
        # A click on a column's title sorts by it; until then the rows keep
        # the order of the file.
        self.header().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.setSortingEnabled(True)
        self.header().setSortIndicatorShown(True)
        self.header().setSectionsClickable(True)

    def _populate(self) -> None:
        root = self.experiment.root_folder()
        root_item = self._folder_item(root)
        self.addTopLevelItem(root_item)
        self._add_children(root_item, root.folder_id)
        root_item.setExpanded(True)
        # The first level open when it is short: what is in each folder.
        folders = [root_item.child(i) for i in range(root_item.childCount()) if root_item.child(i).folder]
        if sum(folder.childCount() for folder in folders) <= 40:
            for folder in folders:
                folder.setExpanded(True)

    # ------------------------------------------------------------- taking
    def selected_nodes(self) -> list[dict]:
        """What the selection stands for, for a drag and for Copy: the
        selected rows that show. A folder with rows hidden below it (the
        filter is on) stands for its shown datasets only: taken whole, it
        brought every dataset the filter had hidden."""
        nodes, seen = [], set()

        def add(item: QTreeWidgetItem) -> None:
            node = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(node, dict) and (node.get("type"), node.get("id")) not in seen:
                seen.add((node.get("type"), node.get("id")))
                # With the names one by one: two datasets can share a path, as
                # Igor waves may have a slash in their names.
                nodes.append(
                    {key: str(node.get(key, "")) for key in ("type", "id", "path")}
                    | {"names": list(node.get("names") or [])}
                )

        def hides(item: QTreeWidgetItem) -> bool:
            children = [item.child(index) for index in range(item.childCount())]
            return any(child.isHidden() or hides(child) for child in children)

        def shown_datasets(item: QTreeWidgetItem) -> None:
            for index in range(item.childCount()):
                child = item.child(index)
                if child.isHidden():
                    continue
                if getattr(child, "folder", False):
                    shown_datasets(child)
                else:
                    add(child)

        for item in self.selectedItems():
            if item.isHidden():
                continue
            if getattr(item, "folder", False) and hides(item):
                shown_datasets(item)
            else:
                add(item)
        return nodes

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        # Return takes the selection, folders too, as the window says. On the
        # Mac Qt's views do not "activate" a row for Return (it took nothing).
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        ):
            self.take_selected()
            event.accept()
            return
        super().keyPressEvent(event)

    def take_selected(self) -> None:
        nodes = self.selected_nodes()
        if nodes:
            self.take_requested.emit({"source_path": self.source_path, "nodes": nodes})

    def _activated(self, item: QTreeWidgetItem) -> None:
        """A double-click: a dataset is taken; a folder opens or closes, as
        in any tree."""
        if not getattr(item, "folder", False):
            self.take_selected()

    def _show_menu(self, position) -> None:
        if not self.selected_nodes():
            return
        menu = QMenu(self)
        menu.addAction("Copy to current folder", self.take_selected)
        menu.addSeparator()
        menu.addAction("Expand all", self.expandAll)
        menu.addAction("Collapse all", lambda: (self.collapseAll(), self.topLevelItem(0).setExpanded(True)))
        menu.exec(self.viewport().mapToGlobal(position))

    # ------------------------------------------------------------- filter
    def set_filter(self, text: str) -> int:
        """Show the datasets whose name holds ``text`` (case left aside)
        and the folders above them; how many datasets show."""
        wanted = composed(text).casefold().strip()

        def visit(item: QTreeWidgetItem) -> int:
            if not getattr(item, "folder", False):
                shown = wanted in composed(item.text(0)).casefold()
                item.setHidden(not shown)
                return int(shown)
            count = sum(visit(item.child(index)) for index in range(item.childCount()))
            own = bool(wanted) and wanted in composed(item.text(0)).casefold()
            if own and not count:  # a folder of that name: all of it
                count = sum(show_all(item.child(index)) for index in range(item.childCount()))
            item.setHidden(bool(wanted) and not count and item.parent() is not None)
            if wanted and count:
                item.setExpanded(True)
            return count

        def show_all(item: QTreeWidgetItem) -> int:
            item.setHidden(False)
            if not getattr(item, "folder", False):
                return 1
            return sum(show_all(item.child(index)) for index in range(item.childCount()))

        return visit(self.topLevelItem(0))

    def _add_children(
        self,
        parent_item: QTreeWidgetItem,
        folder_id: str,
    ) -> None:
        for folder in self.experiment.folders(folder_id):
            folder_item = self._folder_item(folder)
            parent_item.addChild(folder_item)
            self._add_children(folder_item, folder.folder_id)
        for item in self.experiment.items(folder_id):
            tree_item = _SourceRow(
                [
                    item.name,
                    _item_shape_text(item),
                    _item_size_text(item),
                    _item_type_text(item),
                ],
                folder=False,
                points=_points(item),
                nbytes=data_nbytes(item),
            )
            _set_size_cell(tree_item, item)
            _set_type_icon(tree_item, _item_type_icon(item))
            tree_item.setData(
                0,
                Qt.ItemDataRole.UserRole,
                {
                    "type": "dataset",
                    "id": item.item_id,
                    "path": self.experiment.item_path(item.item_id),
                    "names": [*self.experiment.folder_names(item.parent_id), item.name],
                },
            )
            parent_item.addChild(tree_item)

    def _folder_item(self, folder: ExperimentFolder) -> QTreeWidgetItem:
        tree_item = _SourceRow([folder.name, "", "", "folder"], folder=True)
        _set_type_icon(tree_item, "folder")
        font = tree_item.font(0)
        font.setBold(True)
        tree_item.setFont(0, font)
        if folder.note:
            tree_item.setToolTip(0, _folder_tooltip(folder, current=False))
        tree_item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            {
                "type": "folder",
                "id": folder.folder_id,
                "path": self.experiment.folder_path(folder.folder_id),
                "names": self.experiment.folder_names(folder.folder_id),
            },
        )
        return tree_item

    def startDrag(self, supported_actions) -> None:
        selected = [item for item in self.selectedItems() if not item.isHidden()]
        nodes = self.selected_nodes()
        if not selected or not nodes:
            return
        mime_data = QMimeData()
        mime_data.setData(
            self.MIME_TYPE,
            json.dumps(
                {
                    "source_path": self.source_path,
                    "nodes": nodes,
                }
            ).encode("utf-8"),
        )
        drag = QDrag(self)
        drag.setMimeData(mime_data)
        drag.setPixmap(
            self.viewport().grab(self.visualItemRect(selected[0]))
        )
        drag.exec(Qt.DropAction.CopyAction)


def _points(item) -> int:
    """How many values a dataset has, for sorting by shape."""
    if item.profile is not None:
        return int(item.profile.size)
    shape = item.full_stack.data.shape if item.is_4d else item.stack.data.shape
    total = 1
    for size in shape:
        total *= int(size)
    return total


class ExperimentBrowserWindow(QMainWindow):
    closed = pyqtSignal(object)

    def __init__(
        self,
        experiment: Experiment,
        source_path: str | Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source_path = Path(source_path).expanduser().resolve()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(f"Browse experiment — {self.source_path.name}")
        self.resize(560, 700)
        central = QWidget()
        layout = QVBoxLayout(central)
        instructions = QLabel(
            "Drag datasets or folders into a folder of the Data Browser, or select "
            "them and press Return."
        )
        instructions.setWordWrap(True)
        self.tree = ExperimentSourceTree(
            experiment,
            self.source_path,
            self,
        )
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter by name")
        self.filter_edit.setClearButtonEnabled(True)
        self.btn_take = QPushButton("Copy to Current Folder")
        self.btn_take.setToolTip(
            "Copy the selected datasets and folders into the Data Browser's current folder (Return)"
        )
        self.btn_take.setEnabled(False)
        bottom = QHBoxLayout()
        bottom.addWidget(self.filter_edit, 1)
        bottom.addWidget(self.btn_take)
        layout.addWidget(instructions)
        layout.addWidget(self.tree, stretch=1)
        layout.addLayout(bottom)
        self.setCentralWidget(central)
        self.take_requested = self.tree.take_requested
        self.btn_take.clicked.connect(self.tree.take_selected)
        self.filter_edit.textChanged.connect(self._filter)
        self.tree.itemSelectionChanged.connect(self._update_take)

    def _filter(self, text: str) -> None:
        self.tree.set_filter(text)
        self._update_take()  # what is selected may not show any more

    def _update_take(self) -> None:
        self.btn_take.setEnabled(bool(self.tree.selected_nodes()))

    def closeEvent(self, event) -> None:
        self.closed.emit(self)
        super().closeEvent(event)


class EmptyBrowserHint(QWidget):
    """What the Data Browser shows under the top folder while the experiment
    is empty: where to drop files and folders, and buttons that do what
    File > Open Experiment…, File > Import > Import Window… and File > Open Recent
    do. The frame is drawn only here; the hint goes with the first dataset
    or folder."""

    open_requested = pyqtSignal()
    import_requested = pyqtSignal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        # Right-clicks fall through to the Data Browser's own menu; drags
        # to the Data Browser (the hint takes no drops).
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.icon_label = QLabel()
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title = QLabel("Drop files or folders here")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        font = self.title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.15)
        self.title.setFont(font)
        self.btn_open = QPushButton("Open Experiment…")
        self.btn_import = QPushButton("Import…")
        self.btn_recent = QPushButton("Recent")
        self.recent_menu = QMenu(self.btn_recent)
        self.btn_recent.setMenu(self.recent_menu)
        self.btn_open.setToolTip("Open an athina experiment (File > Open Experiment...)")
        self.btn_import.setToolTip(
            f"Load files, stacks and folders (File > Import > Import Window…, {native_shortcut_text('Ctrl+Shift+I')})"
        )
        self.btn_recent.setToolTip("Experiments opened lately (File > Open Recent)")
        # One row, wrapped when the Data Browser is narrow: never wider.
        buttons = QWidget()
        flow = FlowLayout(buttons, spacing=6)
        for button in (self.btn_open, self.btn_import, self.btn_recent):
            flow.addWidget(button)
        centred = QHBoxLayout()
        centred.addStretch(1)
        centred.addWidget(buttons)
        centred.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addStretch(1)
        layout.addWidget(self.icon_label)
        layout.addWidget(self.title)
        layout.addLayout(centred)
        layout.addStretch(2)
        self.btn_open.clicked.connect(self.open_requested)
        self.btn_import.clicked.connect(self.import_requested)
        self.refresh_look()

    def refresh_look(self) -> None:
        """Colours of the current appearance (light or dark)."""
        self.icon_label.setPixmap(
            icon("folder", color=theme_tokens().muted, size=36).pixmap(36, 36)
        )
        set_label_role(self.title, "hint")
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(theme_tokens().accent), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)
        painter.end()


class DataBrowserTree(QTreeWidget):
    dataset_dropped = pyqtSignal(list, str)
    folder_dropped = pyqtSignal(str, str)
    experiment_nodes_dropped = pyqtSignal(object, str)
    # Files dragged from the file manager: paths, folder id, screen position.
    files_dropped = pyqtSignal(list, str, QPoint)
    # A name typed in its row was taken, or given up.
    typing_ended = pyqtSignal()
    DATASET_MIME_TYPE = DATASET_MIME_TYPE
    FOLDER_MIME_TYPE = "application/x-pyathina-folder-id"
    EXPERIMENT_MIME_TYPE = ExperimentSourceTree.MIME_TYPE

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.default_folder_id = ROOT_FOLDER_ID
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        # Rename starts with a slow second click or the Rename command
        # (⌘R); Return is reserved for displaying datasets.
        self.setEditTriggers(QAbstractItemView.EditTrigger.SelectedClicked)
        self.empty_hint = EmptyBrowserHint(self.viewport())
        self.empty_hint.hide()
        # The rows selected, and the current one, while a drag over the list
        # shows the folder it would go to as current in their place.
        self._selected_before_drag: tuple[list, QTreeWidgetItem | None] | None = None

    def show_empty_hint(self, shown: bool) -> None:
        """Show the hint of an empty experiment under the top folder."""
        if shown:
            self.empty_hint.refresh_look()
            self.empty_hint.show()
            self._place_empty_hint()
        else:
            self.empty_hint.hide()

    def _place_empty_hint(self) -> None:
        root = self.topLevelItem(0)
        top = self.visualItemRect(root).bottom() + 1 if root is not None else 0
        margin = 8
        viewport = self.viewport()
        self.empty_hint.setGeometry(
            margin,
            max(top, 0) + margin,
            max(viewport.width() - 2 * margin, 0),
            max(viewport.height() - max(top, 0) - 2 * margin, 0),
        )
        self.empty_hint.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if not self.empty_hint.isHidden():
            self._place_empty_hint()

    @staticmethod
    def local_paths(mime) -> list[str]:
        """Local files and folders in a drag from the file manager."""
        if mime is None or not mime.hasUrls():
            return []
        return [
            url.toLocalFile()
            for url in mime.urls()
            if url.isLocalFile() and url.toLocalFile()
        ]

    def startDrag(self, supported_actions) -> None:
        source = self.currentItem()
        if source is None:
            return
        source_type = source.data(0, Qt.ItemDataRole.UserRole + 1)
        node_id = source.data(0, Qt.ItemDataRole.UserRole)
        if source_type == "folder" and str(node_id) == ROOT_FOLDER_ID:
            return
        mime_type = {
            "dataset": self.DATASET_MIME_TYPE,
            "folder": self.FOLDER_MIME_TYPE,
        }.get(source_type)
        if mime_type is None or not node_id:
            return
        mime_data = QMimeData()
        payload = str(node_id)
        if source_type == "dataset":
            selected_ids = self._selected_dataset_ids_in_tree_order()
            if str(node_id) not in selected_ids:
                selected_ids.append(str(node_id))
            payload = json.dumps(selected_ids)
        mime_data.setData(
            mime_type,
            payload.encode("utf-8"),
        )
        drag = QDrag(self)
        drag.setMimeData(mime_data)
        drag.setPixmap(self.viewport().grab(self.visualItemRect(source)))
        drag.exec(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction)
        self._select_as_before_drag()  # given up over the list

    def _show_drop_folder(self, row: QTreeWidgetItem) -> None:
        """The folder the drag would go to shows as current. Nobody is told:
        the selection is the user's, and comes back with the drag's end (a
        drag to a tool's list left the folder selected, not the datasets)."""
        if self._selected_before_drag is None:
            self._selected_before_drag = self.selectedItems(), self.currentItem()
        self._select_quietly([row], row)

    def _select_as_before_drag(self) -> None:
        if self._selected_before_drag is None:
            return
        rows, current = self._selected_before_drag
        self._selected_before_drag = None
        if current is None or any(sip.isdeleted(row) for row in [*rows, current]):
            return  # the list was built again meanwhile
        self._select_quietly(rows, current)

    def _select_quietly(self, rows: list[QTreeWidgetItem], current: QTreeWidgetItem) -> None:
        with signals_blocked(self):
            self.setCurrentItem(current, 0, QItemSelectionModel.SelectionFlag.Clear)
            for row in rows:
                row.setSelected(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self.local_paths(event.mimeData()):
            # Always copy: accepting a move would let the file manager
            # delete the dragged files.
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.viewport().setStyleSheet(drop_target_style("accept"))
            return
        if event.mimeData().hasFormat(self.EXPERIMENT_MIME_TYPE):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.viewport().setStyleSheet(drop_target_style("accept"))
            return
        if self._has_browser_payload(event.mimeData()):
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
            self.viewport().setStyleSheet(drop_target_style("accept"))
            return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        target = self.itemAt(event.position().toPoint())
        target_type = (
            target.data(0, Qt.ItemDataRole.UserRole + 1)
            if target is not None
            else None
        )
        external = bool(self.local_paths(event.mimeData())) or (
            event.mimeData().hasFormat(self.EXPERIMENT_MIME_TYPE)
        )
        if external:
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.viewport().setStyleSheet(drop_target_style("copy"))
            return
        folder_id = self._move_drop_folder_id(target)
        if self._has_browser_payload(event.mimeData()) and folder_id is not None:
            event.setDropAction(
                Qt.DropAction.MoveAction
            )
            event.accept()
            destination = self._folder_row(folder_id)
            if destination is not None:
                self._show_drop_folder(destination)
            self.viewport().setStyleSheet(drop_target_style("copy"))
            return
        self.viewport().setStyleSheet(drop_target_style("reject"))
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.viewport().setStyleSheet("")
        self._select_as_before_drag()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.viewport().setStyleSheet("")
        target = self.itemAt(event.position().toPoint())
        self._select_as_before_drag()  # after that: the list may scroll back
        paths = self.local_paths(event.mimeData())
        if paths:
            folder_id = self._external_drop_folder_id(target)
            position = self.viewport().mapToGlobal(event.position().toPoint())
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            # Menus and loading must not run inside the drop event.
            defer_call(
                self,
                lambda: self.files_dropped.emit(paths, folder_id, position),
                0,
            )
            return
        if event.mimeData().hasFormat(self.EXPERIMENT_MIME_TYPE):
            folder_id = self._external_drop_folder_id(target)
            try:
                payload = json.loads(
                    bytes(
                        event.mimeData().data(self.EXPERIMENT_MIME_TYPE)
                    ).decode("utf-8")
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                event.ignore()
                return
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            defer_call(self, lambda: self.experiment_nodes_dropped.emit(
                    payload,
                    folder_id,
                ), 0)
            return
        folder_id = self._move_drop_folder_id(target)
        if not folder_id:
            event.ignore()
            return
        if event.mimeData().hasFormat(self.DATASET_MIME_TYPE):
            payload = bytes(
                event.mimeData().data(self.DATASET_MIME_TYPE)
            ).decode("utf-8")
            node_ids = self._decode_dataset_ids(payload)
            if not node_ids:
                event.ignore()
                return
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
            self._schedule_dataset_drop(node_ids, str(folder_id))
            return
        elif event.mimeData().hasFormat(self.FOLDER_MIME_TYPE):
            node_id = bytes(
                event.mimeData().data(self.FOLDER_MIME_TYPE)
            ).decode("utf-8")
            if str(node_id) == str(folder_id):
                event.ignore()
                return
            schedule_drop = self._schedule_folder_drop
        else:
            event.ignore()
            return
        if not node_id:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.MoveAction)
        event.accept()
        schedule_drop(str(node_id), str(folder_id))

    def _move_drop_folder_id(self, target: QTreeWidgetItem | None) -> str | None:
        """Where datasets and folders dragged within the Data Browser go:
        the folder dropped on, the folder of the dataset dropped on (as in
        Finder's list view), or the top folder (root) in the empty area. A
        drop had to land on a folder's row, so a dataset could only go back
        to root on root's own row."""
        if target is None:
            return ROOT_FOLDER_ID
        item = target
        while item is not None:
            if item.data(0, Qt.ItemDataRole.UserRole + 1) == "folder":
                folder_id = item.data(0, Qt.ItemDataRole.UserRole)
                return str(folder_id) if folder_id else None
            item = item.parent()
        return ROOT_FOLDER_ID

    def _folder_row(self, folder_id: str) -> QTreeWidgetItem | None:
        """The row of a folder in the tree."""
        found = None

        def visit(item: QTreeWidgetItem) -> None:
            nonlocal found
            if found is not None:
                return
            if (
                item.data(0, Qt.ItemDataRole.UserRole + 1) == "folder"
                and str(item.data(0, Qt.ItemDataRole.UserRole)) == str(folder_id)
            ):
                found = item
                return
            for index in range(item.childCount()):
                visit(item.child(index))

        for index in range(self.topLevelItemCount()):
            visit(self.topLevelItem(index))
        return found

    def _external_drop_folder_id(
        self,
        target: QTreeWidgetItem | None,
    ) -> str:
        if target is None:
            return str(self.default_folder_id)
        node_type = target.data(0, Qt.ItemDataRole.UserRole + 1)
        if node_type == "folder":
            return str(target.data(0, Qt.ItemDataRole.UserRole))
        if str(node_type).startswith("userdata"):  # no place for data
            return str(self.default_folder_id)
        parent = target.parent()
        if parent is not None:
            return str(parent.data(0, Qt.ItemDataRole.UserRole))
        return str(self.default_folder_id)

    def selecting_a_range(self) -> bool:
        """Whether the selection changes by a Shift range (a click or the
        arrow keys) or a frame dragged over the rows, not row by row."""
        return (
            self.state() == QAbstractItemView.State.DragSelectingState
            or bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        )

    def row_being_named(self) -> QTreeWidgetItem | None:
        """The row whose name is being typed in it, or None."""
        if self.state() != QAbstractItemView.State.EditingState:
            return None
        return self.currentItem()

    def closeEditor(self, editor, hint) -> None:  # noqa: N802 (Qt API)
        super().closeEditor(editor, hint)
        self.typing_ended.emit()

    def selectAll(self) -> None:  # noqa: N802 (Qt API)
        # From nothing, so that ⌘A takes the list's order whatever was
        # clicked before.
        self.clearSelection()
        super().selectAll()

    def _selected_dataset_ids_in_tree_order(self) -> list[str]:
        selected_ids = {
            str(item.data(0, Qt.ItemDataRole.UserRole))
            for item in self.selectedItems()
            if item.data(0, Qt.ItemDataRole.UserRole + 1) == "dataset"
        }
        ordered: list[str] = []

        def visit(item: QTreeWidgetItem) -> None:
            node_id = item.data(0, Qt.ItemDataRole.UserRole)
            node_type = item.data(0, Qt.ItemDataRole.UserRole + 1)
            if node_type == "dataset" and str(node_id) in selected_ids:
                ordered.append(str(node_id))
            for index in range(item.childCount()):
                visit(item.child(index))

        for index in range(self.topLevelItemCount()):
            visit(self.topLevelItem(index))
        return ordered

    @staticmethod
    def _decode_dataset_ids(payload: str) -> list[str]:
        return decode_dataset_ids(payload)

    def _has_browser_payload(self, mime_data: QMimeData) -> bool:
        return (
            mime_data.hasFormat(self.DATASET_MIME_TYPE)
            or mime_data.hasFormat(self.FOLDER_MIME_TYPE)
        )

    def _schedule_dataset_drop(
        self,
        item_ids: list[str] | str,
        folder_id: str,
    ) -> None:
        normalized = (
            [str(item_ids)]
            if isinstance(item_ids, str)
            else [str(item_id) for item_id in item_ids]
        )
        defer_call(self, lambda: self.dataset_dropped.emit(
                normalized,
                str(folder_id),
            ), 0)

    def _schedule_folder_drop(
        self,
        folder_id: str,
        parent_id: str,
    ) -> None:
        defer_call(self, lambda: self.folder_dropped.emit(
                str(folder_id),
                str(parent_id),
            ), 0)
