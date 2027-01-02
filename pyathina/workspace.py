"""The Data Browser (WorkspaceDock): the experiment's folders and datasets,
the Import list, and the Preview, Inspector and History of the current
dataset.

The parts it is made of and the windows it opens are in their own modules,
which this one imports back for the code that imports them from here:
browser_items (how datasets and folders show: columns, icons, tooltips),
browser_tree (the Data Browser's tree and the experiment browser),
import_list (the Import list), dataset_windows (Show metadata, folder notes),
operation_dialogs, export_dialogs and experiment_dialogs,
operations_panels and panel_windows (the operations panels and their
windows) and stack_display (the image windows).
"""

from __future__ import annotations

import html

from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from PyQt6.QtCore import (
    QDir,
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPoint,
    QRect,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QKeySequence,
    QBrush,
    QColor,
    QIcon,
    QPainter,
    QPixmap,
    QTextDocument,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QToolButton,
    QTreeView,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina import file_formats
from pyathina import complex_data
from pyathina.experiment import (
    ROOT_FOLDER_ID,
    Experiment,
    ExperimentFolder,
    ExperimentItem,
    data_nbytes,
    format_size,
)
from pyathina.analysis import get_analysis_metadata
from pyathina.formatting import composed, no_unit
from pyathina.scan_patterns import name_order
from pyathina.data_browser_menu import (
    show_shortcut_hint,
    DataBrowserMenuAction,
    populate_menu,
)
from pyathina.metadata_view import MetadataView
from pyathina.models import ImageStack, format_axis_value
from pyathina.file_checks import is_file, is_folder, whole_path
from pyathina.icons import set_icon
from pyathina.viewer import install_layer_wheel_control
from pyathina.window_placement import show_remembered
from pyathina.settings import app_settings
from pyathina.theme import (
    set_button_role,
    set_label_role,
    set_themed_style,
    style_menu_button,
    tokens as theme_tokens,
)
from pyathina.qt_signals import signals_blocked
from pyathina.ui_features import ElidedLabel, FlowLayout, menu_text

# The parts of the Data Browser in their own modules.
from pyathina.browser_items import (
    _CREATED_COLUMN,
    _MODIFIED_COLUMN,
    _local_time_text,
    BROWSABLE_SUFFIXES,
    BROWSE_ONLY_SUFFIXES,
    DATA_BROWSER_COLUMN_SORT,
    DATA_BROWSER_COLUMNS,
    DATA_BROWSER_DEFAULT_HIDDEN,
    DATA_BROWSER_HIDDEN_COLUMNS_KEY,
    DATA_BROWSER_SORT_ORDERS,
    profile_thumbnail,
    stack_thumbnail,
    SUPPORTED_FILE_PATTERNS,
    _SIZE_COLUMN,
    _SIZE_ROLE,
    _fill_folder_sizes,
    _folder_tooltip,
    _history_text,
    _item_acquisition_timestamp,
    _item_shape_text,
    _item_size_text,
    _item_source_path,
    _item_type_icon,
    _item_type_text,
    _metadata_dict,
    _set_size_cell,
    _set_time_cells,
    _set_type_icon,
    _timestamp_sort_value,
)
from pyathina.browser_tree import DataBrowserTree
from pyathina.import_list import ImportFileModel

# Moved out of this module; imported here as before, for the code and
# scripts that import them from pyathina.workspace.
from pyathina.app_user_data import USER_DATA
from pyathina.browser_items import IMPORTABLE_SUFFIXES  # noqa: F401 (re-exported)
from pyathina.browser_tree import ExperimentBrowserWindow, ExperimentSourceTree  # noqa: F401 (re-exported)
from pyathina.dataset_windows import (  # noqa: F401 (re-exported)
    FolderNoteDialog,
    MetadataDialog,
)
from pyathina.experiment_dialogs import (  # noqa: F401 (re-exported)
    CleanupExperimentDialog,
    SaveProgressDialog,
)
from pyathina.export_dialogs import (  # noqa: F401 (re-exported)
    DATASET_IMAGE_EXPORT_FORMATS,
    DatasetImageExportDialog,
    ExportGraphicsDialog,
    STACK_EXPORT_FORMATS,
)
from pyathina.import_list import (  # noqa: F401 (re-exported)
    IMPORT_FILE_KINDS,
    import_icon_provider,
    NameOnlyIconProvider,
)
from pyathina.operation_dialogs import (  # noqa: F401 (re-exported)
    BackgroundRemovalDialog,
    BinningDialog,
    CombineChunksDialog,
    DomainSegmentationDialog,
    EdgeDetectionDialog,
    FlattenBackgroundDialog,
    ImageFilterDialog,
    ResamplingDialog,
    ThresholdDialog,
    XMCDSourceDialog,
    XMLDFitDialog,
)
from pyathina.operations_panels import OneDOperationsPanel, ProcessingPanel  # noqa: F401 (re-exported)
from pyathina.panel_windows import (  # noqa: F401 (re-exported)
    FourDProcessingWindow,
    IndividualProcessingWindow,
    OneDOperationsWindow,
    ProcessingWindow,
)
from pyathina.plain_text import plain_label
from pyathina.stack_display import (  # noqa: F401 (re-exported)
    CLOSE_AND_REMOVE_SHORTCUT,
    LAUNCH_MAX_ELONGATION,
    RegionStatisticsDialog,
    StackDisplayWindow,
)


class ThumbnailLabel(QLabel):
    MAX_PREVIEW_WIDTH = 260
    MAX_PREVIEW_HEIGHT = 130

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._source_pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )

    def set_preview(self, pixmap: QPixmap) -> None:
        if pixmap.isNull():  # the picture of the dataset before stayed
            self.clear_preview("No points to show")
            return
        self._source_pixmap = pixmap
        self._update_preview_geometry()

    def clear_preview(self, text: str) -> None:
        self._source_pixmap = None
        self.clear()
        self.setFixedSize(self.MAX_PREVIEW_WIDTH, 80)
        self.setText(text)

    def _update_preview_geometry(self) -> None:
        pixmap = self._source_pixmap
        if pixmap is None or pixmap.isNull():
            return
        scaled = pixmap.scaled(
            self.MAX_PREVIEW_WIDTH,
            self.MAX_PREVIEW_HEIGHT,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setFixedSize(scaled.size())
        self.setPixmap(scaled)


class PreviewDetails(QLabel):
    """The text below the picture, in the room that is left there: where that is
    too little each line is cut in its middle, since a path ends in the name of
    the file (the tooltip has all of it). As high as its text, it pushed what is
    above it onto the picture."""

    _full = ""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self.setMinimumHeight(self.fontMetrics().height())

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt's name)
        return False

    def setText(self, text: str) -> None:  # noqa: N802 (Qt's name)
        self._full = text
        self.setToolTip(text)
        self._fit()

    def text(self) -> str:
        return self._full

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        text, metrics, width = self._full, self.fontMetrics(), self.width()
        whole = metrics.boundingRect(QRect(0, 0, width, 10000), int(Qt.TextFlag.TextWordWrap), text)
        if whole.height() > self.height():
            text = "\n".join(metrics.elidedText(line, Qt.TextElideMode.ElideMiddle, width) for line in text.split("\n"))
        super().setText(text)


class LayerSlider(QWidget):
    """Which layer of a stack the Preview shows, its number (from 0, as image
    windows count) and its value; hidden where there is one image or none. Only
    the picture follows it: no window and no data."""

    moved = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.stack: ImageStack | None = None
        self.item_id = ""
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Layer of the preview")
        self.slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # the arrow keys stay with the list
        self.slider.setFixedWidth(160)
        self.slider.setPageStep(1)
        self.label = ElidedLabel()
        self.label.setMaximumWidth(190)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        # The text has its whole width where there is room, so that the slider
        # stands still whatever it says; a narrow window shortens it.
        layout.addStretch(1)
        layout.addWidget(self.slider)
        layout.addWidget(self.label, 100)
        layout.addStretch(1)
        self.slider.valueChanged.connect(self._moved)
        self.hide()

    @property
    def layer(self) -> int:
        return self.slider.value()

    def show_stack(self, stack: ImageStack | None, item_id: str = "") -> None:
        """The middle layer, at first; the same dataset again keeps its layer."""
        count = stack.n_images if stack is not None and not stack.is_empty else 0
        same = item_id == self.item_id and self.slider.maximum() == count - 1
        self.stack, self.item_id = stack, item_id
        with signals_blocked(self.slider):
            self.slider.setRange(0, max(0, count - 1))
            if not same:
                self.slider.setValue(count // 2)
        self.setVisible(count > 1)
        self._tell()

    def _moved(self) -> None:
        self._tell()
        self.moved.emit()

    def _tell(self) -> None:
        if self.isHidden():
            return
        text, value = f"{self.layer}/{self.slider.maximum()}", self.stack.z_value(self.layer)
        unit = self.stack.axis_units("z")
        if not no_unit(unit) or value != self.layer:
            text += f"   {format_axis_value(value, unit)}"
        self.label.setText(text)

    def step(self, by: int) -> None:
        self.slider.setValue(self.layer + by)


def _circle_pixmap(color: QColor, size: int = 12) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return pixmap


def _circle_icon(color: QColor) -> QIcon:
    return QIcon(_circle_pixmap(color, 14))


class _EventWatcher(QObject):
    """Calls ``callback`` when the watched widget gets one of ``types``
    (the mouse leaving it, a resize)."""

    def __init__(self, types, callback, parent=None) -> None:
        super().__init__(parent)
        self._types = frozenset(types)
        self._callback = callback

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() in self._types:
            self._callback()
        return False


class WorkspaceDock(QWidget):
    # Datasets whose data or metadata were replaced since the last refresh
    # (processing, edits): one signal for windows that show them.
    datasets_changed = pyqtSignal(list)
    shortcuts_requested = pyqtSignal()
    spaces_requested = pyqtSignal()
    console_requested = pyqtSignal()
    load_paths_requested = pyqtSignal(object)
    load_stack_paths_requested = pyqtSignal(object)
    load_id_stack_requested = pyqtSignal()
    load_pattern_stack_requested = pyqtSignal(str, bool)
    browse_experiment_requested = pyqtSignal()
    browse_paths_requested = pyqtSignal(object)
    # The Import window's note: All formats (the manual's table).
    supported_files_requested = pyqtSignal()
    # The empty Data Browser's buttons: Open Experiment..., Recent (its menu).
    open_experiment_requested = pyqtSignal()
    recent_menu_requested = pyqtSignal(object)
    import_experiment_nodes_requested = pyqtSignal(object, str)
    display_requested = pyqtSignal(list)
    remove_items_requested = pyqtSignal(list)
    remove_folder_requested = pyqtSignal(str)
    # Rows of UserData (pyathina.app_user_data), by their key; "" for all of it.
    user_data_open_requested = pyqtSignal(str)
    user_data_remove_requested = pyqtSignal(str)
    user_data_rename_requested = pyqtSignal(str, str)
    rename_item_requested = pyqtSignal(str)
    rename_folder_requested = pyqtSignal(str)
    rename_item_to_requested = pyqtSignal(str, str)
    rename_folder_to_requested = pyqtSignal(str, str)
    create_folder_requested = pyqtSignal(str)
    set_current_folder_requested = pyqtSignal(str)
    show_metadata_requested = pyqtSignal(str)
    show_folder_note_requested = pyqtSignal(str)
    edit_data_requested = pyqtSignal(str)
    files_dropped = pyqtSignal(list, str, QPoint)
    show_analysis_geometry_requested = pyqtSignal(str)
    show_profile_overview_requested = pyqtSignal(str)
    set_scaling_requested = pyqtSignal(object)  # the datasets selected
    average_item_requested = pyqtSignal(str)
    move_item_requested = pyqtSignal(str, str)
    move_items_requested = pyqtSignal(list, str)
    move_folder_requested = pyqtSignal(str, str)
    backup_item_requested = pyqtSignal(str)
    restore_backup_requested = pyqtSignal(str)
    make_copy_requested = pyqtSignal(str)
    # Duplicate (⌘D) and Make a copy: every dataset selected, in tree order.
    make_copies_requested = pyqtSignal(list)
    make_stack_requested = pyqtSignal(list)
    combine_4d_requested = pyqtSignal(list)
    rgb_composite_requested = pyqtSignal(list)
    slice_viewer_requested = pyqtSignal(list)
    # Two real image datasets as one complex dataset (Combine as complex…).
    combine_complex_requested = pyqtSignal(list)
    make_transient_stack_requested = pyqtSignal(list)
    xps_from_saved_settings_requested = pyqtSignal(list)
    append_profiles_to_graph_requested = pyqtSignal(list, object)
    export_profiles_requested = pyqtSignal(list)
    plot_y_vs_x_requested = pyqtSignal(str, str)  # the two curves
    message_requested = pyqtSignal(str)  # for the status bar
    root_changed = pyqtSignal(str)
    selection_changed = pyqtSignal(list)

    def __init__(self, root_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("experiment_browser_dock")
        self.setMinimumWidth(300)
        self.resize(360, 680)
        self._experiment: Experiment | None = None
        self._current_folder_id: str | None = None
        self._folder_icons = {
            "current": _circle_icon(QColor(theme_tokens().accent)),
        }
        self._status_dots = {
            "visible": _circle_pixmap(QColor(theme_tokens().accent)),
            "hidden": _circle_pixmap(QColor("#d7a900")),
        }
        self._browser_items: dict[str, QTreeWidgetItem] = {}
        self._browser_nodes: dict[tuple[str, str], QTreeWidgetItem] = {}
        self._selected_dataset_order: list[str] = []
        # Of these, the ones clicked before the last click: a Shift range
        # starts at the last one.
        self._clicked_before_last: list[str] = []
        self.user_data_rows: Callable[[], list] = list  # of pyathina.app_user_data
        self._user_data_open = True  # its rows are seen
        self._active_item_id: str | None = None
        self._preview_holds = 0
        self._sort_mode = "name"
        self._sort_descending = False
        self._loader_current_path: str | None = None
        self._loader_back_stack: list[str] = []
        self._loader_forward_stack: list[str] = []
        self.profile_graph_targets_provider = None
        # Set by the main window: are XPS-profile parameters saved?
        self.xps_saved_settings_provider = None

        # The Data Browser fills this panel; file loading lives in a
        # separate "Import" window opened from the browser or File > Import.
        self.import_window = QWidget(self, Qt.WindowType.Window)
        self.import_window.setObjectName("import_window")
        self.import_window.setWindowTitle("Import")
        self.import_window.resize(560, 660)
        import_layout = QVBoxLayout(self.import_window)
        import_layout.setContentsMargins(0, 0, 0, 0)
        self.loader_page = self._build_loader_tab()
        import_layout.addWidget(self.loader_page)
        close_import = QAction(self.import_window)
        close_import.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        close_import.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        close_import.triggered.connect(self.import_window.close)
        self.import_window.addAction(close_import)
        self.data_browser_page = self._build_data_browser_tab()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.data_browser_page)
        self.set_root_path(root_path)

    def show_import_window(self) -> None:
        """Open the Import window (file loading) beside the Data Browser."""
        show_remembered(self.import_window, "import", self.window(), activate=True)
        self.file_tree.setFocus(Qt.FocusReason.OtherFocusReason)

    def _build_loader_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        root_row = QHBoxLayout()
        self.root_edit = QLineEdit()
        self.root_edit.setPlaceholderText("Root directory")
        self.btn_set_root = QPushButton("Set root")
        self.btn_set_root.setToolTip(
            "Make the folder selected in the list the root folder. With no "
            "folder selected, choose one in a dialog."
        )
        root_row.addWidget(self.root_edit, stretch=1)
        root_row.addWidget(self.btn_set_root)

        navigation_row = QHBoxLayout()
        navigation_row.setSpacing(4)
        self.btn_loader_back = QPushButton("‹")
        self.btn_loader_back.setToolTip("Go back")
        self.btn_loader_forward = QPushButton("›")
        self.btn_loader_forward.setToolTip("Go forward")
        self.btn_loader_up = QPushButton("Up")
        self.btn_loader_up.setToolTip("Go to parent folder")
        for button, name in (
            (self.btn_loader_back, "chevron-left"),
            (self.btn_loader_forward, "chevron-right"),
        ):
            button.setText("")
            set_icon(button, name)
            button.setFixedWidth(36)
            button.setAccessibleName(button.toolTip())
        set_icon(self.btn_loader_up, "arrow-up")
        self.btn_loader_up.setMinimumWidth(0)
        self.btn_loader_up.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        navigation_row.addWidget(self.btn_loader_back)
        navigation_row.addWidget(self.btn_loader_forward)
        navigation_row.addWidget(self.btn_loader_up)
        navigation_row.addStretch()

        self.file_model = ImportFileModel(self)
        self.file_model.setFilter(
            QDir.Filter.AllDirs
            | QDir.Filter.Files
            | QDir.Filter.NoDotAndDotDot
        )
        self.file_model.setNameFilters(list(SUPPORTED_FILE_PATTERNS))
        # Files athina cannot import stay in the list, greyed and not
        # selectable: a folder never looks emptier than in the Finder.
        self.file_model.setNameFilterDisables(True)

        self.file_tree = QTreeView()
        self.file_tree.setModel(self.file_model)
        self.file_model.directoryLoaded.connect(self._show_folder_again)
        self.file_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.file_tree.setSortingEnabled(True)
        self.file_tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.file_tree.setAlternatingRowColors(True)
        self.file_tree.setExpandsOnDoubleClick(True)
        self.file_tree.setColumnWidth(0, 190)
        self.file_tree.setToolTip(self._loader_help_text())

        button_row = QHBoxLayout()
        button_row.setSpacing(4)
        self.btn_load_selected = QPushButton("Load")
        self.btn_load_selected.setToolTip(
            "Load each selected file separately. "
            "Selected folders contribute their DAT files (or STXM scans) "
            "separately."
        )
        self.btn_load_stack = QPushButton("Load as stack")
        self.btn_load_stack.setToolTip(
            "Combine selected files and the contents of DAT or STXM-scan "
            "folders into one stack."
        )
        self.btn_load_id_stack = QPushButton("Load ID…")
        self.btn_load_id_stack.setToolTip(
            "Search the current root directory for files named *-ID-* "
            "or *-ID.* and combine them as wID."
        )
        self.btn_browse_experiment = QPushButton("Browse…")
        self.btn_browse_experiment.setToolTip(
            "Browse the selected experiment file ("
            + ", ".join(sorted(BROWSABLE_SUFFIXES))
            + ") in a separate browser. Drag its datasets or folders into "
            "the Data Browser."
        )
        for button in (
            self.btn_load_selected,
            self.btn_load_stack,
            self.btn_load_id_stack,
            self.btn_browse_experiment,
        ):
            button.setMinimumWidth(0)
            button.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )
        set_button_role(self.btn_load_selected, "primary", padding="3px 10px")
        for button in (
            self.btn_load_stack,
            self.btn_load_id_stack,
            self.btn_browse_experiment,
        ):
            set_button_role(button, "neutral", padding="3px 10px")
        button_row.addWidget(self.btn_load_selected)
        button_row.addWidget(self.btn_load_stack)
        button_row.addWidget(self.btn_load_id_stack)
        button_row.addWidget(self.btn_browse_experiment)

        # Igor athina "Filename pattern matching to stack".
        self.pattern_group = QGroupBox("Load files by name")
        pattern_layout = QGridLayout(self.pattern_group)
        pattern_layout.setContentsMargins(8, 6, 8, 8)
        pattern_layout.setHorizontalSpacing(6)
        pattern_layout.setVerticalSpacing(4)
        self.pattern_edit = QLineEdit()
        self.pattern_edit.setPlaceholderText("*-0042-* or part of a name")
        self.pattern_edit.setClearButtonEnabled(True)
        self.pattern_edit.setToolTip(
            "Filename pattern: * is any text, ? one character, [abc] one of "
            "those letters. Without them, names that contain the text match. "
            "Case does not matter."
        )
        self.chk_pattern_subfolders = QCheckBox("Subfolders")
        self.chk_pattern_subfolders.setToolTip(
            "Search the folders below the root folder too."
        )
        self.btn_load_pattern_stack = QPushButton("Load matching")
        self.btn_load_pattern_stack.setToolTip(
            "Combine the image files in the root folder whose names match "
            "the pattern into one stack, sorted by file name."
        )
        set_button_role(
            self.btn_load_pattern_stack, "neutral", padding="3px 10px"
        )
        pattern_hint = QLabel(
            "* any text, ? one character; without them, names that contain "
            "it. Searches the root folder; the files become one stack."
        )
        pattern_hint.setWordWrap(True)
        set_label_role(pattern_hint, "hint")
        pattern_layout.addWidget(QLabel("Pattern"), 0, 0)
        pattern_layout.addWidget(self.pattern_edit, 0, 1)
        pattern_layout.addWidget(self.chk_pattern_subfolders, 0, 2)
        pattern_layout.addWidget(self.btn_load_pattern_stack, 0, 3)
        pattern_layout.addWidget(pattern_hint, 1, 0, 1, 4)
        pattern_layout.setColumnStretch(1, 1)

        # The note under the list: what athina makes of the selected file and
        # how it opens (pyathina.file_formats); pointing at a greyed file says
        # why it is greyed. Three lines high whatever it says, and as wide
        # as the window allows, so the window never changes size.
        self.loader_help_text = QLabel()
        set_label_role(self.loader_help_text, "hint")
        self.loader_help_text.setToolTip(self._loader_help_text())
        self.loader_help_text.setWordWrap(True)
        self.loader_help_text.setTextFormat(Qt.TextFormat.RichText)
        self.loader_help_text.setFixedHeight(
            self.loader_help_text.fontMetrics().lineSpacing() * 3 + 6
        )
        self.loader_help_text.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Fixed,
        )
        self.loader_help_text.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.loader_help_text.setTextInteractionFlags(
            Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self.loader_help_text.setOpenExternalLinks(False)
        self.loader_help_text.linkActivated.connect(
            lambda _link: self.supported_files_requested.emit()
        )
        tab.setToolTip(self._loader_help_text())

        layout.addLayout(root_row)
        layout.addLayout(navigation_row)
        layout.addWidget(self.file_tree, stretch=1)
        layout.addWidget(self.loader_help_text)
        layout.addWidget(self.pattern_group)
        layout.addLayout(button_row)

        self.btn_set_root.clicked.connect(self._set_root)
        self.root_edit.returnPressed.connect(
            lambda: self.set_root_path(self.root_edit.text())
        )
        self.btn_loader_back.clicked.connect(self._go_loader_back)
        self.btn_loader_forward.clicked.connect(self._go_loader_forward)
        self.btn_loader_up.clicked.connect(self._go_loader_up)
        self.btn_load_selected.clicked.connect(self._emit_selected_paths)
        self.btn_load_stack.clicked.connect(self._emit_selected_stack_paths)
        self.btn_load_id_stack.clicked.connect(
            self.load_id_stack_requested
        )
        self.btn_load_pattern_stack.clicked.connect(
            self._emit_pattern_stack_request
        )
        self.pattern_edit.returnPressed.connect(
            self._emit_pattern_stack_request
        )
        self.btn_browse_experiment.clicked.connect(
            self._emit_selected_browse_paths
        )
        self.file_tree.doubleClicked.connect(self._load_double_clicked_file)
        self.file_tree.collapsed.connect(self._update_loader_selection_actions)
        self.file_tree.expanded.connect(self._update_loader_selection_actions)
        self.file_tree.selectionModel().selectionChanged.connect(
            self._update_loader_selection_actions
        )
        # Pointing at a greyed file: the note says why; off it, the note is
        # the selection's again.
        self.file_tree.setMouseTracking(True)
        self.file_tree.entered.connect(self._on_loader_item_entered)
        self.file_tree.viewportEntered.connect(self._show_loader_note)
        self._loader_leave_watcher = _EventWatcher(
            {QEvent.Type.Leave}, self._show_loader_note, self
        )
        self.file_tree.viewport().installEventFilter(self._loader_leave_watcher)
        # A narrower window: the note takes a shorter wording.
        self._loader_note_watcher = _EventWatcher(
            {QEvent.Type.Resize, QEvent.Type.Show}, self._fit_loader_note, self
        )
        self.loader_help_text.installEventFilter(self._loader_note_watcher)
        self._update_loader_selection_actions()
        return tab

    @staticmethod
    def _loader_help_text() -> str:
        return (
            "Set root: make the selected folder the root folder; with no "
            "folder selected, choose one in a dialog.\n"
            "Load: import each selected file separately; selected folders "
            "contribute their DAT files (or STXM scans) separately.\n"
            "Load as stack: combine all selected files and the contents of "
            "DAT or STXM-scan folders into one stack.\n"
            "Load ID: search only the current root directory for files named "
            "*-ID-* or *-ID.* and combine them as wID.\n"
            "Load matching: combine the image files whose names match the "
            "pattern (* any text, ? one character) into one stack.\n"
            "Browse: open the selected experiment file ("
            + ", ".join(sorted(BROWSABLE_SUFFIXES))
            + ") in a separate window; drag its "
            "datasets or folders into the Data Browser.\n"
            "Double-click a single file to load it; double-click folders only "
            "to expand or collapse them.\n"
            "Greyed files are ones athina cannot import."
        )

    def _build_data_browser_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        status_row = QHBoxLayout()
        self.current_folder_dot = QLabel()
        self.current_folder_dot.setFixedWidth(18)
        self.current_folder_status = plain_label("Current data folder: root")
        self.current_folder_status.setWordWrap(True)
        set_label_role(self.current_folder_status, "heading")
        status_row.addWidget(self.current_folder_dot)
        status_row.addWidget(self.current_folder_status, stretch=1)

        self.data_tree = DataBrowserTree()
        self.data_tree.setHeaderLabels(list(DATA_BROWSER_COLUMNS))
        self.data_tree.setRootIsDecorated(True)
        self.data_tree.setAlternatingRowColors(True)
        self.data_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.data_tree.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.data_tree.setColumnWidth(0, 150)
        self.data_tree.setColumnWidth(1, 86)
        self.data_tree.setColumnWidth(2, 58)
        self.data_tree.setColumnWidth(3, 58)
        # Keep the shape fully readable; the name column takes the rest.
        header = self.data_tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        # Click a column title to sort by it; click again to flip.
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(0, Qt.SortOrder.AscendingOrder)
        header.sectionClicked.connect(self._header_clicked)
        # Right-click the header to choose the visible columns.
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._show_column_menu)
        self._apply_column_visibility(self._load_hidden_columns())

        self.thumbnail = ThumbnailLabel()
        self.thumbnail.clear_preview("Select a dataset for a preview")
        set_themed_style(self.thumbnail, "thumbnail")
        self.preview_details = PreviewDetails()
        preview_tab = QWidget()
        preview_layout = QVBoxLayout(preview_tab)
        preview_layout.setContentsMargins(4, 4, 4, 4)
        preview_layout.addWidget(
            self.thumbnail,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        self.layer_slider = LayerSlider()
        self.layer_slider.moved.connect(self._show_preview_layer)
        self._chunk_timer = QTimer(self)  # once the chunks stand still: a large picture takes a while
        self._chunk_timer.setSingleShot(True)
        self._chunk_timer.setInterval(100)
        self._chunk_timer.timeout.connect(self._show_preview_layer)
        install_layer_wheel_control(self.thumbnail, self.layer_slider.step, enabled=self.layer_slider.isVisible)
        preview_layout.addWidget(self.layer_slider)
        preview_layout.addWidget(self.preview_details, 1)

        self.inspector_view = MetadataView()
        self.inspector_view.setPlaceholderText(
            "Select a dataset to inspect dimensions, scale, units, source, "
            "and metadata."
        )
        self.history_text = QPlainTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setPlaceholderText(
            "Select a dataset to inspect its source and processing history."
        )
        self.details_tabs = QTabWidget()
        # The same for every dataset, with the slider or without it: a row of
        # the list does not move away between the two clicks that open it.
        lines = 3 * self.preview_details.fontMetrics().lineSpacing()
        self.details_tabs.setFixedHeight(max(245, 197 + lines) + self.layer_slider.sizeHint().height())
        self.details_tabs.addTab(preview_tab, "Preview")
        self.details_tabs.addTab(self.inspector_view, "Inspector")
        self.details_tabs.addTab(self.history_text, "History")
        self.details_tabs.hide()

        # A second row in a narrow window, where the labels were cut off.
        self.action_row = QWidget()
        compact_action_row = FlowLayout(self.action_row, spacing=5)
        self.btn_new_folder = QPushButton("New data folder")
        self.btn_set_current_folder = QPushButton("Set current folder")
        self.btn_rename = QPushButton("Rename")
        self.btn_display = QPushButton("Display")
        self.btn_make_stack = QPushButton("Make stack")
        self.btn_metadata = QPushButton("Show metadata")
        self.btn_scaling = QPushButton("Change Scaling…")
        self.btn_remove = QPushButton("Remove")
        hidden_buttons = (
            self.btn_new_folder,
            self.btn_set_current_folder,
            self.btn_rename,
            self.btn_make_stack,
            self.btn_metadata,
            self.btn_scaling,
            self.btn_remove,
        )
        for button in hidden_buttons:
            button.hide()

        self.btn_details = QPushButton("Details")
        self.btn_details.setCheckable(True)
        self.btn_details.setToolTip("Show or hide preview, inspector, and history")
        self.btn_folder_menu = QToolButton()
        self.btn_folder_menu.setText("Folder")
        self.btn_folder_menu.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.btn_actions_menu = QToolButton()
        self.btn_actions_menu.setText("Actions")
        self.btn_actions_menu.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        set_button_role(self.btn_display, "primary", padding="3px 12px")
        set_button_role(self.btn_details, "toggle", padding="3px 10px")
        style_menu_button(self.btn_folder_menu)
        style_menu_button(self.btn_actions_menu)

        folder_menu = QMenu(self.btn_folder_menu)
        self.action_new_folder = folder_menu.addAction("New data folder")
        self.action_set_current_folder = folder_menu.addAction(
            "Set current folder"
        )
        self.action_rename = folder_menu.addAction("Rename")
        self.btn_folder_menu.setMenu(folder_menu)

        actions_menu = QMenu(self.btn_actions_menu)
        self.action_make_stack = actions_menu.addAction("Make stack")
        self.action_metadata = actions_menu.addAction("Show metadata")
        self.action_scaling = actions_menu.addAction("Change Scaling…")
        actions_menu.addSeparator()
        self.action_remove = actions_menu.addAction("Remove")
        self.btn_actions_menu.setMenu(actions_menu)

        compact_action_row.addWidget(self.btn_display)
        compact_action_row.addWidget(self.btn_folder_menu)
        compact_action_row.addWidget(self.btn_actions_menu)
        compact_action_row.addWidget(self.btn_details)
        compact_action_row.addStretch()
        self.btn_import = QPushButton("Import")
        self.btn_import.setToolTip(
            "Open the Import window to load files, stacks or experiments"
        )
        set_button_role(self.btn_import, "neutral", padding="3px 10px")
        self.btn_import.clicked.connect(self.show_import_window)
        compact_action_row.addWidget(self.btn_import)
        self.btn_console = QPushButton()
        self.btn_console.setAccessibleName("Python console")
        self.btn_console.setToolTip(
            "Show or hide the Python console (calculate with waves by name)"
        )
        self.btn_console.setFlat(True)
        self.btn_console.setFixedWidth(34)
        set_icon(self.btn_console, "console", size=18)
        self.btn_console.clicked.connect(self.console_requested)
        compact_action_row.addWidget(self.btn_console)
        self.btn_spaces = QPushButton()
        self.btn_spaces.setAccessibleName("Spaces")
        self.btn_spaces.setToolTip("Show or hide Spaces (window organiser)")
        self.btn_spaces.setFlat(True)
        self.btn_spaces.setFixedWidth(34)
        set_icon(self.btn_spaces, "layout", size=18)
        self.btn_spaces.clicked.connect(self.spaces_requested)
        compact_action_row.addWidget(self.btn_spaces)
        self.btn_shortcuts = QPushButton()
        self.btn_shortcuts.setAccessibleName("Keyboard shortcuts")
        self.btn_shortcuts.setToolTip(
            "Keyboard shortcuts ("
            + " or ".join(
                QKeySequence(key).toString(
                    QKeySequence.SequenceFormat.NativeText
                )
                for key in ("Ctrl+Shift+H", "Ctrl+/")
            )
            + ")"
        )
        self.btn_shortcuts.setFlat(True)
        self.btn_shortcuts.setFixedWidth(34)
        set_icon(self.btn_shortcuts, "keyboard", size=18)
        self.btn_shortcuts.clicked.connect(self.shortcuts_requested)
        compact_action_row.addWidget(self.btn_shortcuts)

        layout.addLayout(status_row)
        layout.addWidget(self.action_row)
        self.edit_tree_filter = QLineEdit()
        self.edit_tree_filter.setPlaceholderText("Filter by name…")
        self.edit_tree_filter.setClearButtonEnabled(True)
        self.edit_tree_filter.setToolTip(
            "Show only datasets and folders whose names contain this text. "
            "Press Esc to clear."
        )
        self.edit_tree_filter.textChanged.connect(self._apply_tree_filter)
        clear_filter = QAction(self.edit_tree_filter)
        clear_filter.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        clear_filter.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        clear_filter.triggered.connect(self.hide_tree_filter)
        self.edit_tree_filter.addAction(clear_filter)
        self.edit_tree_filter.hide()
        layout.addWidget(self.edit_tree_filter)
        layout.addWidget(self.data_tree, stretch=1)
        layout.addWidget(self.details_tabs)

        self.data_tree.itemSelectionChanged.connect(
            self._handle_data_selection_changed
        )
        # (By _handle_data_double_click: Qt opened a folder that this had closed.)
        self.data_tree.setExpandsOnDoubleClick(False)
        self.data_tree.itemDoubleClicked.connect(
            self._handle_data_double_click
        )
        self.data_tree.itemChanged.connect(self._handle_data_item_changed)
        self.data_tree.itemExpanded.connect(
            lambda *_: self._update_current_folder_status()
        )
        self.data_tree.itemCollapsed.connect(
            lambda *_: self._update_current_folder_status()
        )
        self.data_tree.customContextMenuRequested.connect(
            self._show_data_context_menu
        )
        self.data_tree.dataset_dropped.connect(self.move_items_requested)
        self.data_tree.files_dropped.connect(self.files_dropped)
        self.data_tree.folder_dropped.connect(self.move_folder_requested)
        hint = self.data_tree.empty_hint
        hint.open_requested.connect(self.open_experiment_requested)
        hint.import_requested.connect(self.show_import_window)
        hint.recent_menu.aboutToShow.connect(
            lambda: self.recent_menu_requested.emit(hint.recent_menu)
        )
        self.data_tree.experiment_nodes_dropped.connect(
            self.import_experiment_nodes_requested
        )
        self.btn_new_folder.clicked.connect(self._emit_create_folder)
        self.btn_set_current_folder.clicked.connect(
            self._emit_set_current_folder
        )
        self.btn_rename.clicked.connect(self._emit_rename_selected)
        self.btn_display.clicked.connect(self.display_selected_items)
        self.btn_make_stack.clicked.connect(self._emit_make_stack_selected)
        self.btn_metadata.clicked.connect(self._emit_metadata_selected)
        self.btn_scaling.clicked.connect(self._emit_scaling_selected)
        self.btn_remove.clicked.connect(self._emit_remove_selected)
        self.btn_details.toggled.connect(self.details_tabs.setVisible)
        self.action_new_folder.triggered.connect(self._emit_create_folder)
        self.action_set_current_folder.triggered.connect(
            self._emit_set_current_folder
        )
        self.action_rename.triggered.connect(self._emit_rename_selected)
        self.action_make_stack.triggered.connect(
            self._emit_make_stack_selected
        )
        self.action_metadata.triggered.connect(self._emit_metadata_selected)
        self.action_scaling.triggered.connect(self._emit_scaling_selected)
        self.action_remove.triggered.connect(self._emit_remove_selected)
        self._set_browser_actions_enabled(False)
        self._update_current_folder_status()
        return tab

    def set_root_path(
        self,
        path: str | Path,
        *,
        record_history: bool = True,
    ) -> None:
        folder = Path(path).expanduser()
        if not is_folder(folder):
            return
        resolved = str(whole_path(folder))
        if resolved == self._loader_current_path:
            self._update_loader_navigation()
            return
        if record_history and self._loader_current_path is not None:
            self._loader_back_stack.append(self._loader_current_path)
            self._loader_forward_stack.clear()
        self._loader_current_path = resolved
        self.root_edit.setText(resolved)
        root_index = self.file_model.setRootPath(resolved)
        self.file_tree.setRootIndex(root_index)
        # A new folder: what was selected is gone, and so is its note. Qt keeps
        # the selection, unseen, and Load brought the file of the folder before.
        self.file_tree.clearSelection()
        self._update_loader_navigation()
        if hasattr(self, "loader_help_text"):
            self._update_loader_selection_actions()
        self.root_changed.emit(resolved)

    def _show_folder_again(self, _listed: str) -> None:
        """Qt drops a folder made while it was still listing the one above
        (on a slow drive, say): the list went to the computer's top level."""
        if self._loader_current_path is not None and not self.file_tree.rootIndex().isValid():
            self.file_tree.setRootIndex(self.file_model.index(self._loader_current_path))

    def _update_loader_navigation(self) -> None:
        current = (
            Path(self._loader_current_path)
            if self._loader_current_path is not None
            else None
        )
        self.btn_loader_back.setEnabled(bool(self._loader_back_stack))
        self.btn_loader_forward.setEnabled(
            bool(self._loader_forward_stack)
        )
        self.btn_loader_up.setEnabled(
            current is not None and current.parent != current
        )

    def _go_loader_back(self) -> None:
        while self._loader_back_stack:
            previous = self._loader_back_stack.pop()
            if is_folder(previous):
                if self._loader_current_path is not None:
                    self._loader_forward_stack.append(
                        self._loader_current_path
                    )
                self.set_root_path(previous, record_history=False)
                return
        self._update_loader_navigation()

    def _go_loader_forward(self) -> None:
        while self._loader_forward_stack:
            following = self._loader_forward_stack.pop()
            if is_folder(following):
                if self._loader_current_path is not None:
                    self._loader_back_stack.append(
                        self._loader_current_path
                    )
                self.set_root_path(following, record_history=False)
                return
        self._update_loader_navigation()

    def _go_loader_up(self) -> None:
        if self._loader_current_path is None:
            return
        current = Path(self._loader_current_path)
        if current.parent != current:
            self.set_root_path(current.parent)

    def _set_root(self) -> None:
        """Set root: the folder selected in the list, else one from a dialog."""
        folder = self._selected_folder()
        if folder is not None:
            self.set_root_path(folder)
        else:
            self._choose_root()

    def _choose_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Set root folder",
            self.root_edit.text(),
        )
        if folder:
            self.set_root_path(folder)

    def _selected_folder(self) -> str | None:
        """The one folder selected in the Import list, if that is the selection."""
        paths = self._selected_paths()
        if len(paths) == 1 and is_folder(paths[0]):
            return paths[0]
        return None

    def _row_shows(self, index: QModelIndex) -> bool:
        """Whether the folders above a row of the Import list are open. Qt
        keeps the files of a closed one selected (and a Shift-click selects
        there), and Load brought files that did not show."""
        root, above = self.file_tree.rootIndex(), index.parent()
        while above.isValid() and above != root:
            if not self.file_tree.isExpanded(above):
                return False
            above = above.parent()
        return above == root

    def _selected_paths(self) -> list[str]:
        paths: list[str] = []
        for index in self.file_tree.selectionModel().selectedRows(0):
            if not self._importable_index(index) or not self._row_shows(index):
                continue
            path = self.file_model.filePath(index)
            if path and path not in paths:
                paths.append(path)
        return paths

    def _update_loader_selection_actions(self, *_args) -> None:
        self.btn_browse_experiment.setEnabled(
            bool(self._selected_browse_paths())
        )
        self._show_loader_note()

    _LOADER_NOTE_LINK = " <a href='formats'>All&nbsp;formats</a>"

    def _show_loader_note(self, *_args) -> None:
        """The note under the Import list, for the selection."""
        self._set_loader_note(self._loader_note_variants())

    def _set_loader_note(self, variants: list[str]) -> None:
        self._loader_note_texts = variants
        self._fit_loader_note()

    def _fit_loader_note(self, *_args) -> None:
        """The fullest wording of the note that fits its three lines (the
        first of its texts that does; the last, shortest, otherwise)."""
        label = self.loader_help_text
        variants = getattr(self, "_loader_note_texts", None) or [""]
        chosen = variants[0]
        area = label.contentsRect()
        if label.isVisible() and area.width() > 40:
            chosen = variants[-1]
            for text in variants:
                if self._note_height(text + self._LOADER_NOTE_LINK, area.width()) <= area.height():
                    chosen = text
                    break
        label.setText(chosen + self._LOADER_NOTE_LINK)

    def _note_height(self, text: str, width: int) -> float:
        document = QTextDocument()
        document.setDefaultFont(self.loader_help_text.font())
        document.setDocumentMargin(0)
        document.setHtml(text)
        document.setTextWidth(width)
        return document.size().height()

    @staticmethod
    def _short_name(name: str, keep: int = 26) -> str:
        """A long file name with its middle left out."""
        if len(name) <= keep:
            return name
        return f"{name[: keep - 11]}…{name[-10:]}"

    def _loader_note_variants(self) -> list[str]:
        """The note for the selection, fullest wording first."""
        paths = self._selected_paths()
        if not paths:
            return ["Select a file to see what athina makes of it."]
        if len(paths) > 1:
            return [
                f"<b>{len(paths)} selected</b> — Load makes a dataset of each; "
                "Load as stack makes them one stack.",
                f"<b>{len(paths)} selected</b>",
            ]
        path = Path(paths[0])
        names = [html.escape(path.name), html.escape(self._short_name(path.name))]
        if is_folder(path):
            return [
                f"<b>{name}</b> — a folder: Load makes a dataset of each of its "
                "DAT files, or else of its STXM scans; Load as stack makes them "
                "one stack."
                for name in names
            ] + [f"<b>{names[1]}</b> — a folder"]
        file_format = file_formats.format_for(path.suffix)
        if file_format is None:
            return [f"<b>{name}</b>" for name in names]
        kind = html.escape(file_format.name)
        brief = html.escape(file_formats.brief(file_format))
        how = html.escape(file_formats.how_opened(file_format, short=True))
        return [
            *(f"<b>{name}</b> — {kind}: {brief}.<br>{how}." for name in names),
            f"<b>{names[1]}</b> — {kind}.<br>{how}.",
            f"<b>{names[1]}</b> — {kind}.",
        ]

    def _on_loader_item_entered(self, index: QModelIndex) -> None:
        """Pointing at a greyed file says why athina does not import it."""
        index = index.siblingAtColumn(0)
        if not index.isValid() or self._importable_index(index) or self.file_model.isDir(index):
            self._show_loader_note()
            return
        name = self.file_model.fileName(index)
        suffix = Path(name).suffix
        owner = file_formats.companion_of(suffix)
        if owner is not None:
            reason = (
                f"read with its {html.escape(owner.name)}: load the "
                f"{html.escape(owner.extensions[0])} file."
            )
        elif suffix:
            reason = f"athina does not read {html.escape(suffix)} files."
        else:
            reason = "athina does not read files without an extension."
        self._set_loader_note([
            f"<b>{html.escape(name)}</b> — {reason}",
            f"<b>{html.escape(self._short_name(name))}</b> — {reason}",
        ])

    def _selected_browse_paths(self) -> list[str]:
        return [
            path
            for path in self._selected_paths()
            if is_file(path)
            and Path(path).suffix.casefold() in BROWSABLE_SUFFIXES
        ]

    def _emit_selected_browse_paths(self) -> None:
        """Browse the experiment files selected in the Import list."""
        paths = self._selected_browse_paths()
        if paths:
            self.browse_paths_requested.emit(paths)

    def _emit_selected_paths(self) -> None:
        paths = self._selected_paths()
        browse_only = [
            path
            for path in paths
            if Path(path).suffix.casefold() in BROWSE_ONLY_SUFFIXES
        ]
        loadable = [path for path in paths if path not in browse_only]
        if browse_only:
            self.browse_paths_requested.emit(browse_only)
        if loadable:
            self.load_paths_requested.emit(loadable)

    def _emit_pattern_stack_request(self) -> None:
        self.load_pattern_stack_requested.emit(
            self.pattern_edit.text().strip(),
            self.chk_pattern_subfolders.isChecked(),
        )

    def _emit_selected_stack_paths(self) -> None:
        paths = self._selected_paths()
        if paths:
            self.load_stack_paths_requested.emit(paths)

    def _importable_index(self, index: QModelIndex) -> bool:
        """False for a greyed row: a file athina cannot import."""
        return bool(self.file_model.flags(index) & Qt.ItemFlag.ItemIsEnabled)

    def _load_double_clicked_file(self, index: QModelIndex) -> None:
        if not self._importable_index(index):
            return
        path = self.file_model.filePath(index)
        if not path or not is_file(path):
            return
        if Path(path).suffix.casefold() in BROWSE_ONLY_SUFFIXES:
            self.browse_paths_requested.emit([path])
            return
        self.load_paths_requested.emit([path])

    # ------------------------------------------------------- column choice
    def _load_hidden_columns(self) -> set[str]:
        raw = app_settings().value(DATA_BROWSER_HIDDEN_COLUMNS_KEY, None)
        if raw is None:
            return set(DATA_BROWSER_DEFAULT_HIDDEN)
        if isinstance(raw, str):
            raw = [part for part in raw.split(",") if part]
        return {str(name) for name in raw} & set(DATA_BROWSER_COLUMNS[1:])

    def _apply_column_visibility(self, hidden: set[str]) -> None:
        for index, name in enumerate(DATA_BROWSER_COLUMNS):
            # The Name column always stays.
            self.data_tree.setColumnHidden(index, index > 0 and name in hidden)

    def hidden_columns(self) -> set[str]:
        return {
            name
            for index, name in enumerate(DATA_BROWSER_COLUMNS)
            if self.data_tree.isColumnHidden(index)
        }

    def set_column_visible(self, name: str, visible: bool) -> None:
        if name not in DATA_BROWSER_COLUMNS or name == "Name":
            return
        self.data_tree.setColumnHidden(DATA_BROWSER_COLUMNS.index(name), not visible)
        hidden = sorted(self.hidden_columns())
        # Store as text: QSettings may read an empty list back as None.
        app_settings().setValue(DATA_BROWSER_HIDDEN_COLUMNS_KEY, ",".join(hidden))

    def build_column_menu(self) -> QMenu:
        """Right-click on the column titles: columns to show, and Sort by."""
        menu = QMenu(self)
        # Plain disabled titles: section titles are not drawn on every platform.
        menu.addAction("Show columns").setEnabled(False)
        hidden = self.hidden_columns()
        for name in DATA_BROWSER_COLUMNS:
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name not in hidden)
            if name == "Name":
                action.setEnabled(False)
            else:
                action.toggled.connect(
                    lambda checked, column=name: self.set_column_visible(column, checked)
                )
        menu.addSeparator()
        menu.addAction("Sort by").setEnabled(False)
        arrow = "▼" if self._sort_descending else "▲"
        for mode, label in DATA_BROWSER_SORT_ORDERS:
            current = mode == self._sort_mode
            action = menu.addAction(f"{label}  {arrow}" if current else label)
            action.setCheckable(True)
            action.setChecked(current)
            action.setData(mode)
            # Choosing the current order again flips its direction.
            action.triggered.connect(
                lambda _checked=False, value=mode: self._sort_toggle_or_set(value)
            )
        menu.addSeparator()
        descending = menu.addAction("Descending")
        descending.setCheckable(True)
        descending.setChecked(self._sort_descending)
        descending.triggered.connect(
            lambda checked: self.set_sort(self._sort_mode, bool(checked))
        )
        return menu

    def _show_column_menu(self, position) -> None:
        header = self.data_tree.header()
        menu = self.build_column_menu()
        menu.exec(header.mapToGlobal(position))
        menu.deleteLater()  # a new menu is built each time

    def refresh_experiment(
        self,
        experiment: Experiment,
        active_item_id: str | None,
    ) -> None:
        # Datasets whose data or metadata were replaced get a Modified time.
        changed_ids = experiment.update_modified_times()
        current = self.data_tree.currentItem()
        # The only row, ⌘-clicked off: it stays off.
        none_selected = (
            current is not None
            and not current.isSelected()
            and not self.data_tree.selectedItems()
        )
        selected = self.selected_node() or self._node_of(current)
        selected_item_ids = self.selected_item_ids()
        clicked_before_last = self._clicked_before_last
        expanded_ids = {
            node_id
            for (node_type, node_id), tree_item in self._browser_nodes.items()
            if node_type == "folder" and tree_item.isExpanded()
        }
        self._note_user_data_open()
        self._experiment = experiment
        self._current_folder_id = experiment.current_folder_id
        self.data_tree.default_folder_id = experiment.current_folder_id
        self._active_item_id = active_item_id
        self.data_tree.clear()
        self._browser_items.clear()
        self._browser_nodes.clear()
        self._selected_dataset_order.clear()

        root = experiment.root_folder()
        root_item = self._make_folder_item(root)
        self.data_tree.addTopLevelItem(root_item)
        root_item.setExpanded(True)
        self._add_user_data(root_item)
        self._add_folder_children(
            root_item,
            experiment,
            root.folder_id,
            active_item_id,
        )

        for folder_id in expanded_ids:
            tree_item = self._browser_nodes.get(("folder", folder_id))
            if tree_item is not None:
                tree_item.setExpanded(True)
        root_item.setExpanded(True)

        target = None
        if selected is not None:
            target = self._browser_nodes.get(selected)
        if target is None and active_item_id:
            target = self._browser_items.get(active_item_id)
        if target is None:
            target = self._browser_nodes.get(
                ("folder", experiment.current_folder_id)
            )
        if target is not None:
            self.reveal_item(target)
            if none_selected and self._node_of(target) == selected:
                self.data_tree.clearSelection()
        else:
            self._clear_preview()
        retained_ids = [
            item_id
            for item_id in selected_item_ids
            if item_id in self._browser_items
        ]
        if retained_ids:
            with signals_blocked(self.data_tree):
                for item_id in retained_ids:
                    self._browser_items[item_id].setSelected(True)
            self._selected_dataset_order = retained_ids
            self._clicked_before_last = clicked_before_last
        self._show_folder_sizes()
        self.data_tree.show_empty_hint(root_item.childCount() == 0)
        self._apply_tree_filter()
        self._update_current_folder_status()
        self._update_preview()
        if changed_ids:
            self.datasets_changed.emit(changed_ids)

    # ----------------------------------------------- keyboard-driven actions

    BROWSER_MENU_COMMANDS = {
        "Display": "browser_display",
        "New data folder": "browser_new_folder",
        "Set as current folder": "current_data_folder",
        "Set current folder": "current_data_folder",
        "Rename": "browser_rename",
        "Rename dataset": "browser_rename",
        "Rename folder": "browser_rename",
        "Show metadata": "browser_info",
        # Show metadata on a folder opens its note.
        "Folder note…": "browser_info",
        "Make a copy": "browser_duplicate",
        "Make stack": "browser_make_stack",
        "Remove": "browser_remove",
        "Remove folder": "browser_remove",
        "Remove from experiment": "browser_remove",
    }

    def set_shortcut_hints(self, hints: dict[str, str]) -> None:
        """Show command shortcuts (``command_id -> key sequence``) in menus."""
        self._shortcut_hints = {
            str(command_id): str(text) for command_id, text in hints.items()
        }
        for action, label in (
            (self.action_new_folder, "New data folder"),
            (self.action_set_current_folder, "Set current folder"),
            (self.action_rename, "Rename"),
            (self.action_make_stack, "Make stack"),
            (self.action_metadata, "Show metadata"),
            (self.action_remove, "Remove"),
        ):
            show_shortcut_hint(action, self._menu_shortcut_hints().get(label, ""))

    def _menu_shortcut_hints(self) -> dict[str, str]:
        hints = getattr(self, "_shortcut_hints", {})
        return {
            label: hints[command_id]
            for label, command_id in self.BROWSER_MENU_COMMANDS.items()
            if hints.get(command_id)
        }

    def data_tree_has_focus(self) -> bool:
        focus = QApplication.focusWidget()
        return focus is not None and (
            focus is self.data_tree or focus is self.data_tree.viewport()
        )

    def data_browser_is_active(self) -> bool:
        """Whether keyboard focus is inside the visible Data Browser tab."""
        focus = QApplication.focusWidget()
        tab = self.data_tree.parentWidget()
        return (
            focus is not None
            and tab is not None
            and tab.isVisible()
            and (focus is tab or tab.isAncestorOf(focus))
        )

    def display_selected_items(self) -> None:
        """Display, its button, Return and a double-click: everything selected."""
        item_ids, selected = self.selected_item_ids(), self.selected_node()
        if item_ids:
            self.display_requested.emit(item_ids)
        if selected is not None and selected[0] == "userdata_row":
            self.user_data_open_requested.emit(selected[1])

    def rename_selected(self) -> None:
        self._emit_rename_selected()

    def remove_selected(self) -> None:
        self._emit_remove_selected()

    def create_folder(self) -> None:
        self._emit_create_folder()

    def show_selected_metadata(self) -> None:
        self._emit_metadata_selected()

    def duplicate_selected(self) -> None:
        self._emit_make_copy_selected()

    def make_stack_from_selection(self) -> None:
        self._emit_make_stack_selected()

    def toggle_details(self) -> None:
        self.btn_details.toggle()

    def selected_parent_folder_id(self) -> str | None:
        """The selected folder, or the folder that holds the selected item."""
        selected = self.selected_node()
        if selected is None or self._experiment is None:
            return None
        node_type, node_id = selected
        if node_type == "folder":
            return node_id
        item = self._experiment.get(node_id)
        return item.parent_id if item is not None else None

    def show_tree_filter(self) -> None:
        self.edit_tree_filter.show()
        self.edit_tree_filter.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.edit_tree_filter.selectAll()

    def hide_tree_filter(self) -> None:
        self.edit_tree_filter.clear()
        self.edit_tree_filter.hide()
        self.data_tree.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _apply_tree_filter(self, *_args) -> None:
        text = composed(self.edit_tree_filter.text()).strip().casefold()

        def visit(tree_item: QTreeWidgetItem) -> bool:
            node_type = tree_item.data(0, Qt.ItemDataRole.UserRole + 1)
            name = str(
                tree_item.data(0, Qt.ItemDataRole.UserRole + 2)
                or tree_item.text(0)
            ).casefold()
            child_match = False
            for index in range(tree_item.childCount()):
                child_match = visit(tree_item.child(index)) or child_match
            matches = not text or text in name
            is_root = tree_item.parent() is None
            visible = matches or child_match or is_root
            tree_item.setHidden(not visible)
            if text and child_match and node_type in ("folder", "userdata"):
                tree_item.setExpanded(True)
            return matches or child_match

        for index in range(self.data_tree.topLevelItemCount()):
            visit(self.data_tree.topLevelItem(index))

    def naming_a_row_of(self, experiment: Experiment) -> bool:
        """Whether the user is typing a name in a row of ``experiment``: the
        rows must stay until that has ended. Built again under it, they took
        half the name, and the keys that followed ran commands."""
        return self._experiment is experiment and self.data_tree.row_being_named() is not None

    def set_active_item(self, active_item_id: str | None) -> None:
        """Update active-row styling without resetting the tree model."""
        previous_id = self._active_item_id
        self._active_item_id = active_item_id
        for item_id in {previous_id, active_item_id}:
            if not item_id:
                continue
            tree_item = self._browser_items.get(str(item_id))
            item = (
                self._experiment.get(str(item_id))
                if self._experiment is not None
                else None
            )
            if tree_item is None or item is None:
                continue
            is_active = str(item_id) == str(active_item_id or "")
            background = (
                QBrush(QColor(theme_tokens().row_active)) if is_active else QBrush()
            )
            with signals_blocked(self.data_tree):  # no name typed by the user
                tree_item.setText(0, item.name)
                for column in range(tree_item.columnCount()):
                    tree_item.setBackground(column, background)
                font = tree_item.font(0)
                font.setBold(is_active)
                tree_item.setFont(0, font)

    def _note_user_data_open(self) -> None:
        top = self._browser_nodes.get(("userdata", USER_DATA))
        if top is not None:
            self._user_data_open = top.isExpanded()

    def _add_user_data(self, root_item: QTreeWidgetItem) -> None:
        """UserData with its rows, first in the root folder, when it has any."""
        for key in [key for key in self._browser_nodes if key[0] in ("userdata", "userdata_row")]:
            del self._browser_nodes[key]
        rows = self.user_data_rows()
        if not rows:
            return
        order = name_order(row.name for row in rows)
        by = {
            "name": lambda row: order[row.name], "added": lambda row: row.created, "modified": lambda row: row.modified,
        }.get(self._sort_mode)
        if by is not None:
            rows = sorted(rows, key=by, reverse=self._sort_descending)
        top = QTreeWidgetItem([USER_DATA, "", "", "your notes"])
        _set_type_icon(top, "userdata", column=0, accent=True)
        font = top.font(0)
        font.setBold(True)
        top.setFont(0, font)
        top.setToolTip(0, "What you wrote: it is kept in the experiment, and only you can remove it, here.")
        self._mark_user_data(top, "userdata", USER_DATA, USER_DATA)
        root_item.insertChild(0, top)
        for row in rows:
            node = QTreeWidgetItem([row.name, "", "", row.kind])
            _set_type_icon(node, row.icon, column=0, accent=True)
            if row.created:
                node.setText(_CREATED_COLUMN, _local_time_text(row.created))
            if row.modified:
                node.setText(_MODIFIED_COLUMN, _local_time_text(row.modified))
            if row.size:
                node.setText(_SIZE_COLUMN, format_size(row.size))
                node.setTextAlignment(_SIZE_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                node.setToolTip(_SIZE_COLUMN, "Its pictures")
            node.setToolTip(0, row.tooltip or "Double-click opens it")
            self._mark_user_data(node, "userdata_row", row.key, row.name, named=row.rename is not None)
            top.addChild(node)
        size = sum(row.size for row in rows)
        if size:
            top.setData(_SIZE_COLUMN, _SIZE_ROLE, (size, {-1: size}, None))
        top.setExpanded(self._user_data_open)

    def _mark_user_data(self, node: QTreeWidgetItem, kind: str, key: str, name: str, *, named: bool = False) -> None:
        flags = node.flags() & ~(Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled)
        node.setFlags(flags | Qt.ItemFlag.ItemIsEditable if named else flags & ~Qt.ItemFlag.ItemIsEditable)
        node.setData(0, Qt.ItemDataRole.UserRole, key)
        node.setData(0, Qt.ItemDataRole.UserRole + 1, kind)
        node.setData(0, Qt.ItemDataRole.UserRole + 2, name)
        self._browser_nodes[(kind, key)] = node

    def refresh_user_data(self) -> None:
        """Its rows anew; the rest of the tree stays as it is."""
        root_item = self.data_tree.topLevelItem(0)
        if root_item is None or self._experiment is None:
            return
        selected, chosen = self.selected_node(), self.selected_item_ids()
        marked = [node for node in map(self._node_of, self.data_tree.selectedItems()) if node is not None]
        self._note_user_data_open()
        with signals_blocked(self.data_tree):
            old = self._browser_nodes.get(("userdata", USER_DATA))
            if old is not None:
                root_item.removeChild(old)
            self._add_user_data(root_item)
            _fill_folder_sizes(root_item)
            self.data_tree.clearSelection()
            current = self._browser_nodes.get(selected)
            if current is not None:
                self.data_tree.setCurrentItem(current, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
            for node in marked:
                if node in self._browser_nodes:
                    self._browser_nodes[node].setSelected(True)
            self._selected_dataset_order = chosen
        self.data_tree.show_empty_hint(root_item.childCount() == 0)
        self._apply_tree_filter()
        if self.selected_node() != selected:  # its row went
            self._handle_data_selection_changed()
        else:
            self._update_preview()

    def _add_folder_children(
        self,
        parent_item: QTreeWidgetItem,
        experiment: Experiment,
        folder_id: str,
        active_item_id: str | None,
        children: tuple[dict, dict] | None = None,
    ) -> None:
        if children is None:  # the folders and datasets of each folder, in one pass
            folders_in: dict[str, list[ExperimentFolder]] = {}
            items_in: dict[str, list[ExperimentItem]] = {}
            for folder in experiment.folders():
                folders_in.setdefault(str(folder.parent_id), []).append(folder)
            for item in experiment.items():
                items_in.setdefault(str(item.parent_id), []).append(item)
            children = (folders_in, items_in)
        folders = self._sorted_folders(children[0].get(str(folder_id), []))
        for folder in folders:
            folder_item = self._make_folder_item(folder)
            parent_item.addChild(folder_item)
            self._add_folder_children(
                folder_item,
                experiment,
                folder.folder_id,
                active_item_id,
                children,
            )
        for item in self._sorted_items(children[1].get(str(folder_id), [])):
            item_node = self._make_dataset_item(item, active_item_id)
            parent_item.addChild(item_node)

    def _sorted_folders(
        self,
        folders: list[ExperimentFolder],
    ) -> list[ExperimentFolder]:
        ordered = list(folders)
        if self._sort_mode == "insertion":
            if self._sort_descending:
                ordered.reverse()
            return ordered
        order = name_order(folder.name for folder in ordered)
        return sorted(
            ordered,
            key=lambda folder: order[folder.name],
            reverse=self._sort_descending,
        )

    def _sorted_items(
        self,
        items: list[ExperimentItem],
    ) -> list[ExperimentItem]:
        indexed = list(enumerate(items))
        if self._sort_mode == "insertion":
            if self._sort_descending:
                indexed.reverse()
            return [item for _, item in indexed]

        order = name_order(item.name for item in items)
        present: list[tuple[object, tuple, int, ExperimentItem]] = []
        missing: list[tuple[int, ExperimentItem]] = []
        for index, item in indexed:
            value = order[item.name] if self._sort_mode == "name" else self._item_sort_value(item)
            if value is None:
                missing.append((index, item))
                continue
            present.append(
                (
                    value,
                    order[item.name],
                    index,
                    item,
                )
            )
        present.sort(
            key=lambda entry: entry[:3],
            reverse=self._sort_descending,
        )
        return [
            *(entry[3] for entry in present),
            *(item for _, item in missing),
        ]

    def _item_sort_value(self, item: ExperimentItem):
        if self._sort_mode == "acquisition":
            return _item_acquisition_timestamp(item)
        if self._sort_mode == "added":
            return _timestamp_sort_value(item.added_utc)
        if self._sort_mode == "type":
            return _item_type_text(item).casefold()
        if self._sort_mode == "frames":
            return item.stack.n_images if item.stack is not None else None
        if self._sort_mode == "shape":
            if item.stack is not None:
                return (
                    item.full_stack.n_chunks,
                    item.stack.n_images,
                    *item.stack.shape2d,
                )
            return (1, 1, item.profile.size) if item.profile is not None else None
        if self._sort_mode == "dimensions":
            return item.stack.shape2d if item.stack is not None else None
        if self._sort_mode == "size":
            return data_nbytes(item)
        if self._sort_mode == "modified":
            return _timestamp_sort_value(item.last_modified_utc)
        return None

    def set_sort(self, mode: str, descending: bool = False) -> None:
        """Sort the Data Browser and show the order with the arrow in the
        column titles (the menu on the column titles lists every order)."""
        self._sort_mode = str(mode)
        self._sort_descending = bool(descending)
        header = self.data_tree.header()
        if self._sort_mode in DATA_BROWSER_COLUMN_SORT:
            header.setSortIndicatorShown(True)
            header.setSortIndicator(
                DATA_BROWSER_COLUMN_SORT.index(self._sort_mode),
                Qt.SortOrder.DescendingOrder
                if self._sort_descending
                else Qt.SortOrder.AscendingOrder,
            )
        else:
            header.setSortIndicatorShown(False)  # no column for this order
        self._refresh_for_sort()

    def _sort_toggle_or_set(self, mode: str) -> None:
        """Same order again: flip it; a new order: ascending."""
        if mode == self._sort_mode:
            self.set_sort(mode, not self._sort_descending)
        else:
            self.set_sort(mode, False)

    def _header_clicked(self, column: int) -> None:
        if 0 <= column < len(DATA_BROWSER_COLUMN_SORT):
            self._sort_toggle_or_set(DATA_BROWSER_COLUMN_SORT[column])

    def _refresh_for_sort(self) -> None:
        if self._experiment is None:
            return
        self.refresh_experiment(
            self._experiment,
            self._active_dataset_id(),
        )

    def _active_dataset_id(self) -> str | None:
        return self._active_item_id

    def _make_folder_item(self, folder: ExperimentFolder) -> QTreeWidgetItem:
        tree_item = QTreeWidgetItem([folder.name, "", "", "folder"])
        _set_type_icon(tree_item, "folder")
        tree_item.setChildIndicatorPolicy(
            QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
        )
        flags = tree_item.flags()
        if folder.folder_id == ROOT_FOLDER_ID:
            flags &= ~Qt.ItemFlag.ItemIsDragEnabled
        else:
            flags |= Qt.ItemFlag.ItemIsDragEnabled
            flags |= Qt.ItemFlag.ItemIsEditable
        flags |= Qt.ItemFlag.ItemIsDropEnabled
        tree_item.setFlags(flags)
        font = tree_item.font(0)
        font.setBold(True)
        tree_item.setFont(0, font)
        tree_item.setData(0, Qt.ItemDataRole.UserRole, folder.folder_id)
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 2, folder.name)
        is_current = folder.folder_id == self._current_folder_id
        tree_item.setToolTip(0, _folder_tooltip(folder, current=is_current))
        if is_current:
            tree_item.setIcon(0, self._folder_icons["current"])
        self._browser_nodes[("folder", folder.folder_id)] = tree_item
        return tree_item

    def update_folder_node(self, folder: ExperimentFolder) -> None:
        """Show a folder's changed note without rebuilding the tree, so the
        selection stays where it is."""
        tree_item = self._browser_nodes.get(("folder", folder.folder_id))
        if tree_item is not None and tree_item is not self.data_tree.row_being_named():
            tree_item.setToolTip(
                0,
                _folder_tooltip(
                    folder,
                    current=folder.folder_id == self._current_folder_id,
                ),
            )
        selected = self.selected_node()
        if selected is not None and selected == ("folder", folder.folder_id):
            self._update_preview()

    def _make_dataset_item(
        self,
        item: ExperimentItem,
        active_item_id: str | None,
    ) -> QTreeWidgetItem:
        label = (
            f"{item.name}  [active]"
            if item.item_id == active_item_id
            else item.name
        )
        tree_item = QTreeWidgetItem(
            [label, _item_shape_text(item), _item_size_text(item), _item_type_text(item)]
        )
        _set_size_cell(tree_item, item)
        _set_time_cells(tree_item, item)
        _set_type_icon(tree_item, _item_type_icon(item))
        flags = tree_item.flags()
        if item.kind == "backup":
            flags &= ~Qt.ItemFlag.ItemIsDragEnabled
        else:
            flags |= Qt.ItemFlag.ItemIsDragEnabled
            flags |= Qt.ItemFlag.ItemIsEditable
        flags &= ~Qt.ItemFlag.ItemIsDropEnabled
        tree_item.setFlags(flags)
        tree_item.setData(0, Qt.ItemDataRole.UserRole, item.item_id)
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 1, "dataset")
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 2, item.name)
        tree_item.setToolTip(
            0,
            _item_source_path(item) or "In-memory dataset",
        )
        if item.item_id == active_item_id:
            active_color = QColor(theme_tokens().row_active)
            for column in range(3):
                tree_item.setBackground(column, active_color)
            font = tree_item.font(0)
            font.setBold(True)
            tree_item.setFont(0, font)
        self._browser_items[item.item_id] = tree_item
        self._browser_nodes[("dataset", item.item_id)] = tree_item
        return tree_item

    def _show_folder_sizes(self) -> None:
        """Every folder row: the memory of all it holds."""
        for index in range(self.data_tree.topLevelItemCount()):
            _fill_folder_sizes(self.data_tree.topLevelItem(index))

    def reveal_item(self, tree_item: QTreeWidgetItem) -> None:
        parent = tree_item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        # Only this row, also while ⇧ or ⌘ of the command's keys is held: Qt
        # adds the row to those selected then (⇧F: the image and its FFT).
        # And no row clicked before the command: a ⇧-click after it takes the
        # list's order.
        self._clicked_before_last = []
        self.data_tree.setCurrentItem(
            tree_item,
            0,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        self.data_tree.scrollToItem(
            tree_item,
            QAbstractItemView.ScrollHint.EnsureVisible,
        )
        self._update_current_folder_status()

    def reveal_node(self, node_type: str, node_id: str) -> bool:
        tree_item = self._browser_nodes.get((str(node_type), str(node_id)))
        if tree_item is None:
            return False
        self.reveal_item(tree_item)
        return True

    def show_dataset(self, item_id: str) -> bool:
        """Select this dataset alone, with the folders on the way to it
        expanded and its row scrolled into view and focused (an image's
        Show source data). A name filter that hides the row is cleared.
        False when the dataset has no row."""
        tree_item = self._browser_items.get(str(item_id))
        if tree_item is None:
            return False
        hidden = tree_item
        while hidden is not None and not hidden.isHidden():
            hidden = hidden.parent()
        if hidden is not None:  # left out by the name filter
            self.hide_tree_filter()
        self.reveal_item(tree_item)
        # Only this row, even with ⇧ or ⌘ held when the command was chosen.
        self.data_tree.setCurrentItem(
            tree_item,
            0,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        self.data_tree.setFocus(Qt.FocusReason.OtherFocusReason)
        return True

    def _handle_data_double_click(
        self,
        tree_item: QTreeWidgetItem,
        _column: int,
    ) -> None:
        node_type = tree_item.data(0, Qt.ItemDataRole.UserRole + 1)
        if node_type in ("folder", "userdata"):
            tree_item.setExpanded(not tree_item.isExpanded())
            return
        if node_type == "userdata_row":
            self.user_data_open_requested.emit(str(tree_item.data(0, Qt.ItemDataRole.UserRole)))
            return
        self.display_selected_items()

    def _handle_data_item_changed(
        self,
        tree_item: QTreeWidgetItem,
        column: int,
    ) -> None:
        if column != 0:
            return
        node_type = tree_item.data(0, Qt.ItemDataRole.UserRole + 1)
        node_id = tree_item.data(0, Qt.ItemDataRole.UserRole)
        old_name = str(tree_item.data(0, Qt.ItemDataRole.UserRole + 2) or "")
        new_name = str(tree_item.text(0)).replace("  [active]", "").strip()
        if not node_id or node_type not in {"dataset", "folder", "userdata_row"}:
            return
        if not new_name or new_name == old_name:
            if tree_item.text(0) != old_name:
                with signals_blocked(self.data_tree):
                    tree_item.setText(0, old_name)
            return
        if node_type == "dataset":
            self.rename_item_to_requested.emit(str(node_id), new_name)
        elif node_type == "folder":
            self.rename_folder_to_requested.emit(str(node_id), new_name)
        else:  # (its row is made anew: not in the middle of its own signal)
            QTimer.singleShot(0, lambda: self.user_data_rename_requested.emit(str(node_id), new_name))

    def update_preview(self, item: ExperimentItem | None) -> None:
        if item is None:
            self._clear_preview()
            return
        self.inspector_view.set_metadata(_metadata_dict(item))
        self.history_text.setPlainText(_history_text(item))
        source = _item_source_path(item) or "in memory"
        self.layer_slider.show_stack(item.stack if item.profile is None else None, item.item_id)
        if item.profile is not None:
            self.thumbnail.set_preview(profile_thumbnail(item.profile))
            values = ", complex" if complex_data.is_complex(item.profile) else ""
            self.preview_details.setText(
                f"{item.name}\n"
                f"{item.profile.size} point line{values}\n{source}"
            )
            return
        assert item.stack is not None
        self._show_preview_layer()
        chunks = (
            f"{item.full_stack.n_chunks} chunks of "
            if item.is_4d
            else ""
        )
        values = ", complex" if complex_data.is_complex(item.stack.data) else ""
        self.preview_details.setText(
            f"{item.name}\n"
            f"{chunks}{item.stack.n_images} frame(s), {item.stack.shape2d[0]} x "
            f"{item.stack.shape2d[1]} pixels{values}\n{source}"
        )

    def selected_node(self) -> tuple[str, str] | None:
        """The row that Display, Rename, the preview and the like are about:
        the current one, or, where that was ⌘-clicked off, the last clicked
        of those still selected."""
        item = self.data_tree.currentItem()
        if item is not None and not item.isSelected():
            item_ids = self.selected_item_ids()
            if item_ids:
                return "dataset", item_ids[-1]
            item = next(iter(self.data_tree.selectedItems()), None)
        return self._node_of(item)

    @staticmethod
    def _node_of(item: QTreeWidgetItem | None) -> tuple[str, str] | None:
        if item is None:
            return None
        node_id = item.data(0, Qt.ItemDataRole.UserRole)
        node_type = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if not node_id or not node_type:
            return None
        return str(node_type), str(node_id)

    def selected_item_id(self) -> str | None:
        selected = self.selected_node()
        if selected is None or selected[0] != "dataset":
            return None
        return selected[1]

    def selected_item_ids(self) -> list[str]:
        """The selected datasets in the order they were ⌘-clicked; several
        selected at once (a Shift range of three or more, ⌘A) in the
        list's order."""
        visible_order = self._selected_dataset_ids_in_tree_order()
        visible_set = set(visible_order)
        if visible_set == set(self._selected_dataset_order):
            return list(self._selected_dataset_order)
        retained = [
            item_id
            for item_id in self._selected_dataset_order
            if item_id in visible_set
        ]
        retained_set = set(retained)
        additions = [
            item_id for item_id in visible_order if item_id not in retained_set
        ]
        if len(additions) > 1 or self.data_tree.selecting_a_range():
            # The row a range starts from was clicked first, whichever end
            # of the range it is: it takes its place in the list too.
            earlier = [i for i in self._clicked_before_last if i in visible_set]
            earlier_set = set(earlier)
            order = earlier + [i for i in visible_order if i not in earlier_set]
            last = self._item_id_clicked_last()
            if len(order) == 2 and not earlier and last in order:
                # Of two, the one clicked first stays first: w1 of an
                # XMC(L)D, whose sign the list's order would turn.
                order = [i for i in order if i != last] + [last]
        else:
            order = retained + additions
            if additions:
                self._clicked_before_last = order[:-1]
            elif QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
                # ⌘-clicked off: a range starts at that row, not at one of these.
                self._clicked_before_last = list(order)
            else:
                self._clicked_before_last = []
        self._selected_dataset_order = order
        return list(order)

    def _item_id_clicked_last(self) -> str | None:
        """The dataset row a Shift-click (or Shift with an arrow key) went to."""
        if not QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            return None
        current = self.data_tree.currentItem()
        return next((i for i, row in self._browser_items.items() if row is current), None)

    def selected_profile_item_ids(self) -> list[str]:
        if self._experiment is None:
            return []
        profile_ids = []
        for item_id in self.selected_item_ids():
            item = self._experiment.get(item_id)
            if item is not None and item.profile is not None:
                profile_ids.append(item.item_id)
        return profile_ids

    def _profile_graph_targets(self) -> list[tuple[str, object]]:
        provider = self.profile_graph_targets_provider
        if not callable(provider):
            return []
        targets = []
        for label, target in provider():
            if target is None:
                continue
            targets.append((str(label), target))
        return targets

    def selected_folder_id(self) -> str | None:
        selected = self.selected_node()
        if selected is None or selected[0] != "folder":
            return None
        return selected[1]

    @contextmanager
    def preview_drawn_later(self):
        """The rows are built and selected anew: no preview of each selection on the
        way, the caller draws it once at the end. It holds the whole processing
        history, which took ever longer with the steps recorded."""
        self._preview_holds += 1
        try:
            yield
        finally:
            self._preview_holds -= 1

    def _update_preview(self) -> None:
        if self._preview_holds:
            return
        self._set_browser_actions_enabled(True)
        selected = self.selected_node()
        if selected is None or self._experiment is None:
            self._clear_preview()
            return
        node_type, node_id = selected
        if node_type == "dataset":
            item = self._experiment.get(node_id)
            self.update_preview(item)
            return
        if node_type in ("userdata", "userdata_row"):
            row = self._browser_nodes.get(selected)
            self._clear_preview()
            self._set_browser_actions_enabled(True)  # (it can be removed)
            self._no_picture("What you wrote")
            if row is not None:
                self.preview_details.setText(f"{row.text(0)}\n{row.text(3)}")
            return
        folder = self._experiment.get_folder(node_id)
        if folder is None:
            self._clear_preview()
            return
        self._no_picture("Data folder")
        child_folders = len(self._experiment.folders(folder.folder_id))
        child_items = len(self._experiment.items(folder.folder_id))
        folder_path = self._experiment.folder_path(folder.folder_id)
        contents = f"{child_folders} folder(s), {child_items} dataset(s)"
        suffix = ""
        if folder.folder_id == self._experiment.current_folder_id:
            suffix = "\nCurrent data folder"
        note = folder.note.strip()
        if note:
            first_line = note.splitlines()[0]
            if len(first_line) > 80:
                first_line = first_line[:80].rstrip() + " …"
            elif "\n" in note:
                first_line += " …"
            suffix += f"\nNote: {first_line}"
        self.preview_details.setText(f"{folder_path}\n{contents}{suffix}")
        # The Inspector shows the folder, not the last dataset selected.
        inspector = {"Folder": folder_path, "Contents": contents}
        if note:
            inspector["Note"] = folder.note
        self.inspector_view.set_metadata(inspector)
        self.history_text.clear()

    def _handle_data_selection_changed(self) -> None:
        selected_ids = self.selected_item_ids()
        self._update_preview()
        self.selection_changed.emit(selected_ids)

    def _selected_dataset_ids_in_tree_order(self) -> list[str]:
        selected_ids = {
            str(item.data(0, Qt.ItemDataRole.UserRole))
            for item in self.data_tree.selectedItems()
            if item.data(0, Qt.ItemDataRole.UserRole + 1) == "dataset"
        }
        if len(selected_ids) < 2:  # no order to find: no walk through the tree
            return list(selected_ids)
        ordered: list[str] = []

        def visit(item: QTreeWidgetItem) -> None:
            node_id = item.data(0, Qt.ItemDataRole.UserRole)
            node_type = item.data(0, Qt.ItemDataRole.UserRole + 1)
            if node_type == "dataset" and str(node_id) in selected_ids:
                ordered.append(str(node_id))
            for index in range(item.childCount()):
                visit(item.child(index))

        for index in range(self.data_tree.topLevelItemCount()):
            visit(self.data_tree.topLevelItem(index))
        return ordered

    def _set_browser_actions_enabled(self, enabled: bool = True) -> None:
        selected = self.selected_node() if enabled else None
        is_dataset = selected is not None and selected[0] == "dataset"
        is_folder = selected is not None and selected[0] == "folder"
        is_root = (
            is_folder
            and self._experiment is not None
            and selected[1] == self._experiment.root_folder_id
        )
        selected_item = (
            self._experiment.get(selected[1])
            if is_dataset and self._experiment is not None
            else None
        )
        is_backup = (
            selected_item is not None and selected_item.kind == "backup"
        )
        selected_ids = self.selected_item_ids() if enabled else []
        stack_items = [
            self._experiment.get(item_id)
            for item_id in selected_ids
            if self._experiment is not None
        ]
        can_make_stack = (
            len(stack_items) >= 2
            and all(
                item is not None
                and item.is_image
                for item in stack_items
            )
        )
        self.btn_new_folder.setEnabled(True)
        self.btn_set_current_folder.setEnabled(is_folder)
        is_row = selected is not None and selected[0] == "userdata_row"
        row = self._browser_nodes.get(selected) if is_row else None
        self.btn_rename.setEnabled(
            (is_dataset and not is_backup)
            or (is_folder and not is_root)
            or (row is not None and bool(row.flags() & Qt.ItemFlag.ItemIsEditable))
        )
        self.btn_display.setEnabled(bool(selected_ids) or is_row)
        self.btn_make_stack.setEnabled(can_make_stack)
        # On a folder, Show metadata opens its note.
        self.btn_metadata.setEnabled(is_dataset or is_folder)
        self.btn_scaling.setEnabled(
            any(item is not None and item.kind != "backup" for item in stack_items)
        )
        of_user_data = selected is not None and selected[0].startswith("userdata")
        self.btn_remove.setEnabled(is_dataset or (is_folder and not is_root) or of_user_data)
        self.action_new_folder.setEnabled(True)
        self.action_set_current_folder.setEnabled(is_folder)
        self.action_rename.setEnabled(self.btn_rename.isEnabled())
        self.action_make_stack.setEnabled(can_make_stack)
        self.action_metadata.setEnabled(self.btn_metadata.isEnabled())
        self.action_scaling.setEnabled(self.btn_scaling.isEnabled())
        self.action_remove.setEnabled(self.btn_remove.isEnabled())
        self.btn_actions_menu.setEnabled(
            can_make_stack
            or is_dataset
            or self.btn_metadata.isEnabled()
            or self.btn_scaling.isEnabled()
            or self.btn_remove.isEnabled()
        )
        disabled_reasons = {
            self.btn_display: "Select a dataset to display, or several.",
            self.btn_make_stack: "Select at least two image datasets.",
            self.btn_metadata: (
                "Select a dataset to inspect its metadata, or a folder for "
                "its note."
            ),
            self.btn_scaling: (
                "Select datasets, no backups, to change the scaling of their axes."
            ),
            self.btn_remove: "Select a removable dataset or folder.",
        }
        for button, reason in disabled_reasons.items():
            button.setToolTip("" if button.isEnabled() else reason)
        self.btn_actions_menu.setToolTip(
            "" if self.btn_actions_menu.isEnabled() else "Select a dataset or folder."
        )

    def show_chunk_in_preview(self, item: ExperimentItem) -> None:
        """Another chunk of a 4D dataset is shown now."""
        if self.layer_slider.item_id == item.item_id:
            self.layer_slider.show_stack(item.stack, item.item_id)
            self._chunk_timer.start()

    def _show_preview_layer(self) -> None:
        if self.layer_slider.stack is None:  # nothing is selected any more
            return
        self.thumbnail.set_preview(stack_thumbnail(self.layer_slider.stack, self.layer_slider.layer))

    def _no_picture(self, text: str) -> None:
        self.layer_slider.show_stack(None)
        self.thumbnail.clear_preview(text)

    def _clear_preview(self) -> None:
        self._no_picture("Select a dataset for a preview")
        self.preview_details.setText("")
        self.inspector_view.clear()
        self.history_text.clear()
        self._set_browser_actions_enabled(False)

    def _emit_for_selected_item(self, signal) -> None:
        item_id = self.selected_item_id()
        if item_id:
            signal.emit(item_id)

    def _target_folder_for_new_folder(self) -> str | None:
        folder_id = self.selected_folder_id()
        if folder_id is not None:
            return folder_id
        return self._current_folder_id

    def _emit_create_folder(self) -> None:
        folder_id = self._target_folder_for_new_folder()
        if folder_id is not None:
            self.create_folder_requested.emit(folder_id)

    def _emit_set_current_folder(self) -> None:
        folder_id = self.selected_folder_id()
        if folder_id is not None:
            self.set_current_folder_requested.emit(folder_id)

    def _emit_rename_selected(self) -> None:
        selected = self.selected_node()
        if selected is None:
            return
        node_type, node_id = selected
        if node_type == "dataset":
            self.rename_item_requested.emit(node_id)
        elif (
            node_type == "folder"
            and self._experiment is not None
            and node_id != self._experiment.root_folder_id
        ):
            self.rename_folder_requested.emit(node_id)
        elif node_type == "userdata_row":
            row = self._browser_nodes.get(selected)
            if row is not None and row.flags() & Qt.ItemFlag.ItemIsEditable:
                self.data_tree.editItem(row, 0)

    def _emit_metadata_selected(self) -> None:
        selected = self.selected_node()
        if selected is not None and selected[0] == "folder":
            self.show_folder_note_requested.emit(selected[1])
            return
        self._emit_for_selected_item(self.show_metadata_requested)

    def _emit_folder_note_selected(self) -> None:
        selected = self.selected_node()
        if selected is not None and selected[0] == "folder":
            self.show_folder_note_requested.emit(selected[1])

    def _emit_scaling_selected(self) -> None:
        item_ids = self.selected_item_ids()
        if item_ids:
            self.set_scaling_requested.emit(item_ids)

    def _emit_backup_selected(self) -> None:
        self._emit_for_selected_item(self.backup_item_requested)

    def _emit_restore_backup_selected(self) -> None:
        self._emit_for_selected_item(self.restore_backup_requested)

    def _emit_make_copy_selected(self) -> None:
        item_ids = self.selected_item_ids()
        if not item_ids and self.selected_item_id():
            item_ids = [self.selected_item_id()]
        if item_ids:
            self.make_copies_requested.emit(item_ids)

    def select_only(self, item_id: str | None) -> None:
        """Select this dataset and no other, None or one without a row:
        nothing. The folders stay as they are."""
        row = self._browser_items.get(str(item_id or ""))
        if row is None:
            self.data_tree.setCurrentItem(None)
            self.data_tree.clearSelection()
        elif self.data_tree.selectedItems() != [row] or self.data_tree.currentItem() is not row:
            # (Not by the datasets selected: a folder can be, with this one.)
            self.data_tree.setCurrentItem(
                row,
                0,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )

    def select_datasets(self, item_ids) -> None:
        """Select these datasets (and only these), in this order, the last
        one current, the folders on the way to them expanded."""
        item_ids = [str(item_id) for item_id in item_ids if str(item_id) in self._browser_items]
        rows = [self._browser_items[item_id] for item_id in item_ids]
        if not rows:
            return
        self.reveal_item(rows[-1])
        self.data_tree.setCurrentItem(
            rows[-1],
            0,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        for row in rows[:-1]:
            parent = row.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
        with signals_blocked(self.data_tree):  # told once, in the order given
            for row in rows[:-1]:
                row.setSelected(True)
        self._selected_dataset_order = item_ids
        self._clicked_before_last = []
        self._handle_data_selection_changed()

    def _emit_make_stack_selected(self) -> None:
        item_ids = self.selected_item_ids()
        if len(item_ids) >= 2:
            self.make_stack_requested.emit(item_ids)

    def _emit_make_transient_stack_selected(self) -> None:
        item_ids = self.selected_item_ids()
        if len(item_ids) >= 2:
            self.make_transient_stack_requested.emit(item_ids)

    def _emit_combine_4d_selected(self) -> None:
        item_ids = self.selected_item_ids()
        if len(item_ids) >= 2:
            self.combine_4d_requested.emit(item_ids)

    def _rgb_composite_item_ids(self) -> list[str]:
        """The selected maps for an RGB composite: one to three images (a
        stack gives its layers), none of them 4D; else []."""
        if self._experiment is None:
            return []
        item_ids = self.selected_item_ids()
        items = [self._experiment.get(item_id) for item_id in item_ids]
        if not 1 <= len(items) <= 3 or any(
            item is None or not item.is_image or item.stack is None or item.is_4d
            or item.stack.is_empty  # a wave without points, made in the console
            for item in items
        ):
            return []
        return item_ids

    def stacks_among(self, item_ids) -> list:
        """The datasets among ``item_ids`` the Slice Viewer takes: stacks of
        two layers or more, no backups."""
        if self._experiment is None:
            return []
        items = [self._experiment.get(str(item_id)) for item_id in item_ids]
        return [
            item
            for item in items
            if item is not None
            and item.kind != "backup"
            and item.stack is not None
            and not item.stack.is_empty
            and item.stack.n_images > 1
        ]

    def _emit_slice_viewer_selected(self) -> None:
        item_ids = [item.item_id for item in self.stacks_among(self.selected_item_ids())]
        if item_ids:
            self.slice_viewer_requested.emit(item_ids)

    def _complex_pair_item_ids(self) -> list[str]:
        """The two datasets Combine as complex… would take: exactly two
        real image datasets (no backups) selected; else []."""
        if self._experiment is None:
            return []
        item_ids = self.selected_item_ids()
        if len(item_ids) != 2:
            return []
        items = [self._experiment.get(item_id) for item_id in item_ids]
        if any(
            item is None
            or not item.is_image
            or item.stack is None
            or item.kind == "backup"
            or complex_data.is_complex(item.stack.data)
            for item in items
        ):
            return []
        return item_ids

    def _emit_combine_complex_selected(self) -> None:
        item_ids = self._complex_pair_item_ids()
        if item_ids:
            self.combine_complex_requested.emit(item_ids)

    def _emit_rgb_composite_selected(self) -> None:
        item_ids = self._rgb_composite_item_ids()
        if item_ids:
            self.rgb_composite_requested.emit(item_ids)

    def _emit_remove_selected(self) -> None:
        selected = self.selected_node()
        if selected is None:
            return
        node_type, node_id = selected
        if node_type == "dataset":
            item_ids = self.selected_item_ids()
            if item_ids:
                self.remove_items_requested.emit(item_ids)
        elif node_type == "folder":
            self.remove_folder_requested.emit(node_id)
        elif node_type == "userdata":
            self.user_data_remove_requested.emit("")
        elif node_type == "userdata_row":
            rows = [node for node in map(self._node_of, self.data_tree.selectedItems()) if node is not None]
            keys = [key for kind, key in rows if kind == "userdata_row"]
            self.user_data_remove_requested.emit("\n".join(keys or [node_id]))

    def _on_rows_selected_now(self) -> Callable[[Callable[[], None]], Callable[[], None]]:
        """For a menu opened now: its entries act on the rows selected now.
        Work in the background that ends while it is open selects its own
        result, and "Remove from experiment" was about that one."""
        node, item_ids = self.selected_node(), self.selected_item_ids()

        def on_these_rows(act: Callable[[], None]) -> Callable[[], None]:
            def run() -> None:
                now = self.selected_node(), self.selected_item_ids()
                if now == (node, item_ids) or self._select_again(node, item_ids):
                    act()

            return run

        return on_these_rows

    def _select_again(self, node: tuple[str, str] | None, item_ids: list[str]) -> bool:
        """Put back a selection as it was: these datasets, in the order they
        were clicked, with ``node`` the current row. False, and a word on it,
        when any of them is gone."""
        if node is None:
            return True
        row = self._browser_nodes.get(node)
        if node[0] == "folder":
            item_ids = []
        if row is None or any(item_id not in self._browser_items for item_id in item_ids):
            self.message_requested.emit(
                "Nothing done: what the menu was opened for is no longer in the experiment."
            )
            return False
        if item_ids:
            self.select_datasets(item_ids)
            self.data_tree.selectionModel().setCurrentIndex(
                self.data_tree.indexFromItem(row), QItemSelectionModel.SelectionFlag.NoUpdate
            )
        else:
            self.data_tree.setCurrentItem(row)
        return True

    def _show_data_context_menu(self, position) -> None:
        item = self.data_tree.itemAt(position)
        menu = QMenu(self)
        if item is None:
            populate_menu(
                menu,
                [
                    DataBrowserMenuAction(
                        "New data folder",
                        self._emit_create_folder,
                    ),
                ],
                self._menu_shortcut_hints(),
                self._on_rows_selected_now(),
            )
            menu.exec(self.data_tree.viewport().mapToGlobal(position))
            menu.deleteLater()
            return
        if item.isSelected():
            index = self.data_tree.indexFromItem(item)
            self.data_tree.selectionModel().setCurrentIndex(
                index,
                QItemSelectionModel.SelectionFlag.NoUpdate,
            )
        else:
            self.data_tree.setCurrentItem(item)
        selected = self.selected_node()
        if selected is None:
            return
        node_type, node_id = selected
        on_these_rows = self._on_rows_selected_now()
        if node_type in ("userdata", "userdata_row"):
            entries = [DataBrowserMenuAction(f"Remove {USER_DATA}…", lambda: self.user_data_remove_requested.emit(""))]
            if node_type == "userdata_row":
                entries = [
                    DataBrowserMenuAction("Open", lambda: self.user_data_open_requested.emit(node_id)),
                    *([DataBrowserMenuAction("Rename", self._emit_rename_selected)]
                      if item.flags() & Qt.ItemFlag.ItemIsEditable else []),
                    DataBrowserMenuAction("Remove…", self._emit_remove_selected, separator_before=True),
                ]
            populate_menu(menu, entries, self._menu_shortcut_hints(), on_these_rows)
            menu.exec(self.data_tree.viewport().mapToGlobal(position))
            menu.deleteLater()
            return
        if node_type == "folder":
            if (
                self._experiment is None
                or node_id != self._experiment.root_folder_id
            ):
                folder_entries = [
                    DataBrowserMenuAction(
                        "New data folder",
                        self._emit_create_folder,
                    ),
                    DataBrowserMenuAction(
                        "Set as current folder",
                        self._emit_set_current_folder,
                    ),
                    DataBrowserMenuAction(
                        "Folder note…",
                        self._emit_folder_note_selected,
                    ),
                    DataBrowserMenuAction(
                        "Rename folder",
                        self._emit_rename_selected,
                        separator_before=True,
                    ),
                    DataBrowserMenuAction(
                        "Remove folder",
                        self._emit_remove_selected,
                    ),
                ]
            else:
                folder_entries = [
                    DataBrowserMenuAction(
                        "New data folder",
                        self._emit_create_folder,
                    ),
                    DataBrowserMenuAction(
                        "Set as current folder",
                        self._emit_set_current_folder,
                    ),
                    DataBrowserMenuAction(
                        "Folder note…",
                        self._emit_folder_note_selected,
                    ),
                ]
            populate_menu(menu, folder_entries, self._menu_shortcut_hints(), on_these_rows)
        else:
            selected_item = (
                self._experiment.get(node_id)
                if self._experiment is not None
                else None
            )
            profile_ids = self.selected_profile_item_ids()
            append_menu = QMenu("Append to graph", menu)
            graph_targets = self._profile_graph_targets()
            if profile_ids and graph_targets:
                for label, target in graph_targets:
                    append_action = QAction(menu_text(str(label)), append_menu)
                    append_action.triggered.connect(
                        on_these_rows(
                            lambda ids=list(profile_ids),
                            graph=target: self.append_profiles_to_graph_requested.emit(
                                ids,
                                graph,
                            )
                        )
                    )
                    append_menu.addAction(append_action)
            else:
                placeholder = QAction(
                    (
                        "No open 1D graphs"
                        if profile_ids
                        else "Only saved 1D profiles can be appended"
                    ),
                    append_menu,
                )
                placeholder.setEnabled(False)
                append_menu.addAction(placeholder)
            versus_menu = QMenu("Plot Y vs X", menu)
            if len(profile_ids) == 2:
                for y_id, x_id in (profile_ids, profile_ids[::-1]):
                    y_name, x_name = (self._experiment.get(item_id).name for item_id in (y_id, x_id))
                    versus_menu.addAction(menu_text(f"{y_name} vs {x_name}")).triggered.connect(
                        on_these_rows(lambda y=y_id, x=x_id: self.plot_y_vs_x_requested.emit(y, x))
                    )
            is_image = (
                selected_item is not None and selected_item.is_image
            )
            is_backup = (
                selected_item is not None
                and selected_item.kind == "backup"
            )
            has_backup = (
                self._experiment is not None
                and selected_item is not None
                and self._experiment.backup_for(node_id) is not None
            )
            # Make a copy: of every dataset selected, backups left out.
            copyable = [
                copied for copied in (
                    self._experiment.get(item_id) for item_id in self.selected_item_ids()
                )
                if copied is not None and copied.kind != "backup"
            ] if self._experiment is not None else []
            copies_label = f"Make {len(copyable)} copies" if len(copyable) > 1 else "Make a copy"
            copies_enabled = bool(copyable) or (selected_item is not None and not is_backup)
            analysis_metadata = (
                get_analysis_metadata(selected_item)
                if selected_item is not None
                else None
            )
            has_analysis_geometry = (
                isinstance(analysis_metadata, dict)
                and isinstance(analysis_metadata.get("geometry"), dict)
                and isinstance(analysis_metadata.get("annotation"), dict)
            )
            source_id = ""
            if isinstance(analysis_metadata, dict):
                source = analysis_metadata.get("source", {})
                if isinstance(source, dict):
                    source_id = str(source.get("item_id", ""))
            if not source_id and is_image:
                source_id = node_id
            has_linked_profiles = bool(
                self._experiment is not None
                and source_id
                and any(
                    isinstance(
                        (metadata := get_analysis_metadata(candidate)),
                        dict,
                    )
                    and isinstance(metadata.get("source"), dict)
                    and str(metadata["source"].get("item_id", ""))
                    == source_id
                    and isinstance(metadata.get("annotation"), dict)
                    for candidate in self._experiment.items()
                )
            )
            if self._experiment is None or selected_item is None:
                restore_enabled = False
            elif is_backup:
                restore_enabled = (
                    self._experiment.source_for_backup(node_id) is not None
                )
            else:
                restore_enabled = (
                    self._experiment.backup_for(node_id) is not None
                )
            restore_label = (
                "Restore this backup"
                if selected_item is not None and selected_item.kind == "backup"
                else "Restore from backup"
            )
            populate_menu(
                menu,
                [
                    DataBrowserMenuAction(
                        "Display",
                        self.display_selected_items,
                    ),
                    DataBrowserMenuAction(
                        "Slice viewer",
                        self._emit_slice_viewer_selected,
                        enabled=bool(self.stacks_among(self.selected_item_ids())),
                    ),
                    DataBrowserMenuAction(
                        "Append to graph",
                        submenu=append_menu,
                        enabled=bool(profile_ids),
                    ),
                    DataBrowserMenuAction(
                        "Plot Y vs X",
                        submenu=versus_menu,
                        enabled=len(profile_ids) == 2,
                    ),
                    DataBrowserMenuAction(
                        "Export Profiles…",
                        lambda: self.export_profiles_requested.emit(profile_ids),
                        enabled=bool(profile_ids),
                    ),
                    DataBrowserMenuAction(
                        "Copy full path",
                        lambda: QApplication.clipboard().setText(
                            self._experiment.item_path(node_id)
                            if self._experiment is not None
                            else ""
                        ),
                    ),
                    DataBrowserMenuAction(
                        "Rename dataset",
                        self._emit_rename_selected,
                        enabled=not is_backup,
                    ),
                    DataBrowserMenuAction(
                        "Show metadata",
                        self._emit_metadata_selected,
                    ),
                    DataBrowserMenuAction(
                        "Edit data...",
                        lambda: self.edit_data_requested.emit(node_id),
                        enabled=selected_item is not None and not is_backup,
                    ),
                    DataBrowserMenuAction(
                        "Show acquisition geometry",
                        lambda: self.show_analysis_geometry_requested.emit(
                            node_id
                        ),
                        enabled=has_analysis_geometry,
                    ),
                    DataBrowserMenuAction(
                        "Show all saved profiles",
                        lambda: self.show_profile_overview_requested.emit(
                            node_id
                        ),
                        enabled=has_linked_profiles,
                    ),
                    DataBrowserMenuAction(
                        "Change Scaling…",
                        self._emit_scaling_selected,
                        enabled=bool(copyable),
                    ),
                    DataBrowserMenuAction(
                        "Back up dataset",
                        self._emit_backup_selected,
                        enabled=is_image and not is_backup and not has_backup,
                        separator_before=True,
                    ),
                    DataBrowserMenuAction(
                        restore_label,
                        self._emit_restore_backup_selected,
                        enabled=restore_enabled,
                    ),
                    DataBrowserMenuAction(
                        copies_label,
                        self._emit_make_copy_selected,
                        enabled=copies_enabled,
                    ),
                    DataBrowserMenuAction(
                        "Make stack",
                        self._emit_make_stack_selected,
                        enabled=self.btn_make_stack.isEnabled(),
                    ),
                    DataBrowserMenuAction(
                        "Make transient stack",
                        self._emit_make_transient_stack_selected,
                        enabled=self.btn_make_stack.isEnabled(),
                    ),
                    DataBrowserMenuAction(
                        "Combine into 4D…",
                        self._emit_combine_4d_selected,
                        enabled=self.btn_make_stack.isEnabled()
                        and not any(
                            item is not None and item.is_4d
                            for item in (
                                self._experiment.get(item_id)
                                for item_id in self.selected_item_ids()
                            )
                        ),
                    ),
                    DataBrowserMenuAction(
                        "RGB composite…",
                        self._emit_rgb_composite_selected,
                        enabled=bool(self._rgb_composite_item_ids()),
                    ),
                    DataBrowserMenuAction(
                        "Combine as complex…",
                        self._emit_combine_complex_selected,
                        enabled=bool(self._complex_pair_item_ids()),
                    ),
                    DataBrowserMenuAction(
                        "Average stack",
                        lambda: self.average_item_requested.emit(node_id),
                        enabled=(
                            is_image
                            and not is_backup
                            and selected_item.stack.n_images > 1
                        ),
                    ),
                    DataBrowserMenuAction(
                        "XPS profiles from saved settings",
                        lambda: self.xps_from_saved_settings_requested.emit(
                            self.selected_item_ids()
                        ),
                        enabled=(
                            is_image
                            and not is_backup
                            and callable(self.xps_saved_settings_provider)
                            and bool(self.xps_saved_settings_provider())
                        ),
                    ),
                    DataBrowserMenuAction(
                        "Remove from experiment",
                        self._emit_remove_selected,
                        separator_before=True,
                    ),
                ],
                self._menu_shortcut_hints(),
                on_these_rows,
            )
        menu.exec(self.data_tree.viewport().mapToGlobal(position))
        menu.deleteLater()  # a new menu is built each time

    def _current_folder_visible(self) -> bool:
        if self._current_folder_id is None:
            return True
        tree_item = self._browser_nodes.get(
            ("folder", self._current_folder_id)
        )
        if tree_item is None:
            return False
        parent = tree_item.parent()
        while parent is not None:
            if not parent.isExpanded():
                return False
            parent = parent.parent()
        return True

    def _update_current_folder_status(self) -> None:
        if self._experiment is None or self._current_folder_id is None:
            self.current_folder_dot.setPixmap(self._status_dots["visible"])
            self.current_folder_status.setText("Current data folder: root")
            return
        visible = self._current_folder_visible()
        dot = self._status_dots["visible" if visible else "hidden"]
        self.current_folder_dot.setPixmap(dot)
        self.current_folder_status.setText(
            "Current data folder: "
            f"{self._experiment.folder_path(self._current_folder_id)}"
        )


