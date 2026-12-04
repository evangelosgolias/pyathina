from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import json
import pprint
from pathlib import Path
import re
from uuid import uuid4

import h5py
import numpy as np
import pyqtgraph.exporters
import tifffile
import xarray as xr
from PyQt6.QtCore import (
    QDir,
    QEvent,
    QFileInfo,
    QItemSelectionModel,
    QMimeData,
    QModelIndex,
    QPoint,
    QPointF,
    QRect,
    QSettings,
    QSize,
    QSizeF,
    QTimer,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAbstractFileIconProvider,
    QAction,
    QKeySequence,
    QBrush,
    QColor,
    QDrag,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFileSystemModel,
    QFontDatabase,
    QIcon,
    QImage,
    QPainter,
    QPageSize,
    QPdfWriter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtSvg import QSvgGenerator
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFileIconProvider,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.experiment import (
    ROOT_FOLDER_ID,
    Experiment,
    ExperimentFolder,
    ExperimentItem,
    ExperimentNotebook,
    USER_NOTE_METADATA_KEY,
    data_nbytes,
    dataset_nbytes,
    format_size,
)
from pyathina.analysis import get_analysis_metadata
from pyathina.data_browser_menu import (
    show_shortcut_hint,
    DataBrowserMenuAction,
    populate_menu,
)
from pyathina.formatting import (
    compact_metadata_value,
    compact_number,
    parse_finite_range,
)
from pyathina.metadata_view import MetadataView
from pyathina.models import ImageStack
from pyathina.profile_operations import (
    SMOOTHING_ALGORITHMS,
    ProfileOperationsBar,
)
from pyathina.hdf5_profile_guess import guess_import_profile
from pyathina.icons import icon, set_icon
from pyathina.window_placement import show_remembered
from pyathina.ui_features import (
    CompactDoubleSpinBox,
    FlowLayout,
    RefreshingComboBox,
    defer_call,
)
from pyathina.stxm import (
    I0_SOURCE_LABELS,
    I0_SOURCES,
    MAP_SOURCE_LABELS,
    MAP_SOURCES,
    is_optical_density,
    layer_text,
)
from pyathina.preferences import Preferences
from pyathina.drawing import coordinate_map, saved_records
from pyathina.info_cursor import ImageReadout, InfoCursor, insert_bar_after
from pyathina.rgb_composite import apply_class_colors
from pyathina.measurement_marks import (  # the key: also imported from here
    MEASUREMENT_METADATA_KEY,
    drawing_to_mark,
    mark_to_drawing,
    mark_units,
    mark_values,
    now_utc,
)
from pyathina.settings import app_settings
from pyathina.signals import PEEMSignals
from pyathina.theme import (
    drop_target_style,
    set_button_role,
    set_button_state,
    set_label_role,
    set_themed_style,
    style_menu_button,
    tabular_digits,
    tokens as theme_tokens,
)
from pyathina.viewer import (
    HISTOGRAM_LEVEL_DIGITS,
    HISTOGRAM_LEVEL_FIELD_WIDTH,
    HISTOGRAM_TOGGLE_METRICS,
    PEEMImageView,
    build_histogram_row,
    configure_aspect_toggle,
    configure_histogram_toggle,
)
from pyathina.xmcd import XMCD_COMBINATION_PAIRS_METADATA_KEY
from pyathina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    DEFAULT_XMLD_FIT_FUNCTION,
)


LOGGER = logging.getLogger(__name__)


SUPPORTED_FILE_PATTERNS = (
    "*.dat",
    "*.DAT",
    "*.npy",
    "*.h5",
    "*.hdf5",
    "*.hdf",
    "*.ptyr",
    "*.h5xp",
    "*.pxp",
    "*.tif",
    "*.tiff",
    "*.ibw",
    "*.IBW",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
)
IMPORTABLE_SUFFIXES = frozenset(
    pattern[1:].casefold() for pattern in SUPPORTED_FILE_PATTERNS
)
# Files the Import window can open in an experiment browser (Browse…).
BROWSABLE_SUFFIXES = frozenset(
    {".h5", ".hdf5", ".hdf", ".ptyr", ".h5xp", ".pxp", ".ibw"}
)
# Files that can only be browsed, not loaded as an image stack.
BROWSE_ONLY_SUFFIXES = frozenset({".h5xp", ".pxp"})
# New image windows open with square pixels unless more elongated than this.
LAUNCH_MAX_ELONGATION = 5.0


def _natural_sort_key(value: str) -> tuple:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", str(value).casefold())
    )


def _timestamp_sort_value(value) -> float | None:
    if isinstance(value, dict):
        for key in ("timestamp", "value", "per_frame", "source_metadata"):
            parsed = _timestamp_sort_value(value.get(key))
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, (list, tuple)):
        for entry in value:
            parsed = _timestamp_sort_value(entry)
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, (int, float)) and np.isfinite(value):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _item_acquisition_timestamp(item: ExperimentItem) -> float | None:
    metadata = item.metadata
    direct = _timestamp_sort_value(metadata.get("timestamp"))
    if direct is not None:
        return direct
    return _timestamp_sort_value(metadata.get("source_metadata"))


def stack_thumbnail(stack: ImageStack) -> QPixmap:
    image = np.asarray(stack.data[stack.n_images // 2], dtype=np.float64)
    finite = image[np.isfinite(image)]
    if finite.size:
        low, high = np.percentile(finite, (1.0, 99.0))
        if high <= low:
            low = float(finite.min())
            high = float(finite.max())
        if high > low:
            normalized = np.clip((image - low) / (high - low), 0.0, 1.0)
        else:
            normalized = np.zeros_like(image)
    else:
        normalized = np.zeros_like(image)
    pixels = np.ascontiguousarray(
        np.nan_to_num(normalized) * 255.0,
        dtype=np.uint8,
    )
    height, width = pixels.shape
    qimage = QImage(
        pixels.data,
        width,
        height,
        pixels.strides[0],
        QImage.Format.Format_Grayscale8,
    ).copy()
    return QPixmap.fromImage(qimage)


def profile_thumbnail(profile) -> QPixmap:
    width, height = 260, 130
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.white)
    values = np.asarray(profile.values, dtype=np.float64)
    axis = np.asarray(
        profile.coords[profile.dims[0]].values,
        dtype=np.float64,
    )
    finite = np.isfinite(values) & np.isfinite(axis)
    if np.count_nonzero(finite) < 2:
        return pixmap
    values = values[finite]
    axis = axis[finite]
    x_min, x_max = float(np.min(axis)), float(np.max(axis))
    y_min, y_max = float(np.min(values)), float(np.max(values))
    x_span = x_max - x_min or 1.0
    y_span = y_max - y_min or 1.0
    margin = 8.0
    points = [
        QPointF(
            margin
            + (float(x) - x_min)
            / x_span
            * (width - 2.0 * margin),
            height
            - margin
            - (float(y) - y_min)
            / y_span
            * (height - 2.0 * margin),
        )
        for x, y in zip(axis, values)
    ]
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QPen(Qt.GlobalColor.black, 2))
    for start, end in zip(points[:-1], points[1:]):
        painter.drawLine(start, end)
    painter.end()
    return pixmap


class HDF5ImportProfileDialog(QDialog):
    SETTINGS_KEY = "hdf5/import_profiles"
    ACTIVE_PROFILE_KEY = "hdf5/active_import_profile"
    PROFILE_FILE_DIRECTORY_KEY = "hdf5/profile_file_directory"

    def __init__(
        self,
        h5_path: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.h5_path = Path(h5_path) if h5_path else None
        self.settings = app_settings()
        self._profiles = self._load_profiles()
        self.setWindowTitle(
            f"HDF5 import profile - {self.h5_path.name}"
            if self.h5_path is not None
            else "Set HDF import profile"
        )
        self.resize(980, 640)

        self.profile_combo = QComboBox()
        self.profile_combo.addItem("New profile")
        active_profile = self.active_profile_name(self.settings)
        for profile in self._profiles:
            name = str(profile.get("name", "")).strip()
            if name:
                self.profile_combo.addItem(name, profile)
        self.profile_combo.currentIndexChanged.connect(self._apply_selected_profile)
        self.active_label = QLabel()
        self._update_active_label()

        self.profile_name = QLineEdit()
        self.profile_name.setPlaceholderText("Facility / beamline profile name")
        self.data_path = QLineEdit()
        self.data_path.setPlaceholderText("/entry/instrument/detector/data")

        self.axis_fields: dict[str, tuple[QLineEdit, QLineEdit, QLineEdit]] = {}
        axis_layout = QFormLayout()
        for axis, title in (("z", "Z axis"), ("y", "Y axis"), ("x", "X axis")):
            path_edit = QLineEdit()
            path_edit.setPlaceholderText(f"/entry/axes/{axis}")
            label_edit = QLineEdit()
            label_edit.setPlaceholderText(axis)
            units_edit = QLineEdit()
            units_edit.setPlaceholderText("px" if axis in {"x", "y"} else "index")
            row = QHBoxLayout()
            row.addWidget(path_edit, 4)
            row.addWidget(label_edit, 1)
            row.addWidget(units_edit, 1)
            axis_layout.addRow(title, row)
            self.axis_fields[axis] = (path_edit, label_edit, units_edit)

        self.metadata_table = QTableWidget(0, 3)
        self.metadata_table.setHorizontalHeaderLabels(["HDF5 path", "Name", "Units"])
        self.metadata_table.horizontalHeader().setStretchLastSection(True)
        self.metadata_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.metadata_table.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)
        self._add_metadata_row()

        add_row = QPushButton("Add row")
        add_row.clicked.connect(lambda _checked=False: self._add_metadata_row())
        remove_row = QPushButton("Remove row")
        remove_row.clicked.connect(self._remove_metadata_row)
        metadata_buttons = QHBoxLayout()
        metadata_buttons.addWidget(add_row)
        metadata_buttons.addWidget(remove_row)
        metadata_buttons.addStretch(1)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Name", "Type", "Shape/value", "Path"])
        self.tree.itemDoubleClicked.connect(self._insert_tree_path)
        self._populate_tree()

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(120)
        self.btn_load_profile = QPushButton("Load profile…")
        self.btn_load_profile.setToolTip(
            "Load an HDF import-profile specification from a JSON file"
        )
        self.btn_load_profile.clicked.connect(self._load_profile_file)
        save_profile = QPushButton("Save profile")
        save_profile.clicked.connect(self._save_current_profile)
        set_active = QPushButton("Set active")
        set_active.clicked.connect(self._set_current_profile_active)
        clear_active = QPushButton("Clear active")
        clear_active.clicked.connect(self._clear_active_profile)
        self.btn_delete_profile = QPushButton("Delete profile")
        self.btn_delete_profile.setToolTip(
            "Delete the selected saved profile (asks first)"
        )
        set_button_role(self.btn_delete_profile, "danger", padding="3px 10px")
        self.btn_delete_profile.clicked.connect(self._delete_selected_profile)
        # The preview follows every edit (debounced: it reads the file).
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(200)
        self._preview_timer.timeout.connect(self._update_preview)

        self.btn_open_sample = QPushButton("Open HDF5 file…")
        self.btn_open_sample.setToolTip(
            "Open a sample HDF5 file: show its structure and guess the data "
            "path, axes and metadata for this profile"
        )
        self.btn_open_sample.clicked.connect(self._open_sample_file)
        structure_row = QHBoxLayout()
        structure_row.addWidget(QLabel("HDF5 file structure"))
        structure_row.addStretch(1)
        structure_row.addWidget(self.btn_open_sample)

        left = QVBoxLayout()
        left.addWidget(self.active_label)
        left.addLayout(structure_row)
        left.addWidget(self.tree)

        form = QFormLayout()
        form.addRow("Preset", self.profile_combo)
        form.addRow("Profile name", self.profile_name)
        form.addRow("Data path", self.data_path)
        form.addRow(QLabel("Axis paths / labels / units"))
        form.addRow(axis_layout)

        right = QVBoxLayout()
        right.addLayout(form)
        right.addWidget(QLabel("Metadata mapping"))
        right.addWidget(self.metadata_table)
        right.addLayout(metadata_buttons)
        right.addWidget(QLabel("Preview"))
        right.addWidget(self.preview)
        action_row = QHBoxLayout()
        action_row.addWidget(self.btn_load_profile)
        action_row.addWidget(save_profile)
        action_row.addWidget(set_active)
        action_row.addWidget(clear_active)
        action_row.addWidget(self.btn_delete_profile)
        action_row.addStretch(1)
        right.addLayout(action_row)

        main = QHBoxLayout()
        main.addLayout(left, 1)
        main.addLayout(right, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(main)
        layout.addWidget(buttons)
        for edit in (self.profile_name, self.data_path):
            edit.textChanged.connect(self._schedule_preview)
        for fields in self.axis_fields.values():
            for edit in fields:
                edit.textChanged.connect(self._schedule_preview)
        self.metadata_table.itemChanged.connect(self._schedule_preview)
        self.metadata_table.model().rowsRemoved.connect(self._schedule_preview)
        # Select the active profile only now that the form exists, so its
        # values fill the fields.
        if active_profile:
            active_index = self.profile_combo.findText(active_profile)
            if active_index >= 0:
                self.profile_combo.setCurrentIndex(active_index)
        self._update_preview()

    @classmethod
    def active_profile_name(cls, settings: QSettings | None = None) -> str:
        target = settings or app_settings()
        return str(target.value(cls.ACTIVE_PROFILE_KEY, "") or "").strip()

    @classmethod
    def active_profile(
        cls,
        settings: QSettings | None = None,
    ) -> dict[str, object] | None:
        target = settings or app_settings()
        active_name = cls.active_profile_name(target)
        if not active_name:
            return None
        raw = target.value(cls.SETTINGS_KEY, "[]")
        try:
            profiles = json.loads(str(raw))
        except (TypeError, ValueError):
            return None
        if not isinstance(profiles, list):
            return None
        for profile in profiles:
            if (
                isinstance(profile, dict)
                and str(profile.get("name", "")).strip() == active_name
            ):
                return profile
        return None

    def profile(self) -> dict[str, object]:
        axes = {}
        for axis, (path_edit, label_edit, units_edit) in self.axis_fields.items():
            axes[axis] = {
                "path": path_edit.text().strip(),
                "label": label_edit.text().strip(),
                "units": units_edit.text().strip(),
            }
        metadata = []
        for row in range(self.metadata_table.rowCount()):
            path = self._table_text(row, 0)
            if path:
                metadata.append(
                    {
                        "path": path,
                        "label": self._table_text(row, 1),
                        "units": self._table_text(row, 2),
                    }
                )
        return {
            "name": self.profile_name.text().strip()
            or (self.h5_path.stem if self.h5_path is not None else "HDF5 profile"),
            "data_path": self.data_path.text().strip(),
            "axes": axes,
            "metadata": metadata,
        }

    def accept(self) -> None:
        if self.profile_name.text().strip():
            self._save_current_profile()
        super().accept()

    def _load_profiles(self) -> list[dict[str, object]]:
        raw = self.settings.value(self.SETTINGS_KEY, "[]")
        try:
            profiles = json.loads(str(raw))
        except (TypeError, ValueError):
            return []
        return [profile for profile in profiles if isinstance(profile, dict)]

    def _write_profiles(self) -> None:
        self.settings.setValue(self.SETTINGS_KEY, json.dumps(self._profiles))
        self.settings.sync()

    def _update_active_label(self) -> None:
        active = self.active_profile_name(self.settings)
        self.active_label.setText(
            f"Active profile: {active}" if active else "Active profile: none"
        )

    def _save_current_profile(self) -> None:
        profile = self.profile()
        name = str(profile.get("name", "")).strip()
        if not name:
            return
        self._profiles = [
            existing
            for existing in self._profiles
            if str(existing.get("name", "")).strip() != name
        ]
        self._profiles.append(profile)
        self._write_profiles()
        self._rebuild_profile_combo(name)
        self._update_preview()

    def _set_current_profile_active(self) -> None:
        profile = self.profile()
        name = str(profile.get("name", "")).strip()
        if not name:
            return
        if not any(
            str(existing.get("name", "")).strip() == name
            for existing in self._profiles
        ):
            self._save_current_profile()
        self.settings.setValue(self.ACTIVE_PROFILE_KEY, name)
        self.settings.sync()
        self._update_active_label()

    def _clear_active_profile(self) -> None:
        self.settings.setValue(self.ACTIVE_PROFILE_KEY, "")
        self.settings.sync()
        self._update_active_label()
        # Show that no saved profile is in use; the form keeps its values.
        self.profile_combo.blockSignals(True)
        self.profile_combo.setCurrentIndex(0)
        self.profile_combo.blockSignals(False)

    def _schedule_preview(self, *_args) -> None:
        self._preview_timer.start()

    def _rebuild_profile_combo(self, current: str = "") -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem("New profile")
        for stored in self._profiles:
            stored_name = str(stored.get("name", "")).strip()
            if stored_name:
                self.profile_combo.addItem(stored_name, stored)
        index = self.profile_combo.findText(current) if current else 0
        self.profile_combo.setCurrentIndex(max(0, index))
        self.profile_combo.blockSignals(False)

    def _delete_selected_profile(self) -> None:
        """Delete the selected saved profile after confirmation."""
        name = (
            self.profile_combo.currentText().strip()
            if self.profile_combo.currentIndex() > 0
            else self.profile_name.text().strip()
        )
        saved = any(
            str(profile.get("name", "")).strip() == name
            for profile in self._profiles
        )
        if not name or not saved:
            QMessageBox.information(
                self,
                "Delete profile",
                "Select a saved profile in Preset to delete it.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Delete profile",
            f"Delete the saved HDF import profile \"{name}\"? "
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._profiles = [
            profile
            for profile in self._profiles
            if str(profile.get("name", "")).strip() != name
        ]
        self._write_profiles()
        if self.active_profile_name(self.settings) == name:
            self.settings.setValue(self.ACTIVE_PROFILE_KEY, "")
            self.settings.sync()
            self._update_active_label()
        self._rebuild_profile_combo()

    def _apply_selected_profile(self, index: int) -> None:
        profile = self.profile_combo.itemData(index)
        if not isinstance(profile, dict):
            return
        self._apply_profile(profile)

    def _apply_profile(self, profile: dict) -> None:
        self.profile_name.setText(str(profile.get("name", "")))
        self.data_path.setText(str(profile.get("data_path", "")))
        axes = profile.get("axes", {})
        if not isinstance(axes, dict):
            axes = {}
        for axis, edits in self.axis_fields.items():
            mapping = axes.get(axis, {})
            if not isinstance(mapping, dict):
                mapping = {}
            edits[0].setText(str(mapping.get("path", "")))
            edits[1].setText(str(mapping.get("label", "")))
            edits[2].setText(str(mapping.get("units", "")))
        self.metadata_table.setRowCount(0)
        metadata = profile.get("metadata", [])
        if isinstance(metadata, list):
            for mapping in metadata:
                if isinstance(mapping, dict):
                    self._add_metadata_row(
                        str(mapping.get("path", "")),
                        str(mapping.get("label", "")),
                        str(mapping.get("units", "")),
                    )
        if self.metadata_table.rowCount() == 0:
            self._add_metadata_row()
        self._update_preview()

    @staticmethod
    def _profile_from_file_payload(payload) -> dict:
        if isinstance(payload, dict) and isinstance(
            payload.get("profile"), dict
        ):
            payload = payload["profile"]
        elif isinstance(payload, dict) and isinstance(
            payload.get("profiles"), list
        ):
            payload = payload["profiles"]
        if isinstance(payload, list):
            profiles = [item for item in payload if isinstance(item, dict)]
            if len(profiles) != 1:
                raise ValueError(
                    "The profile file must contain exactly one profile."
                )
            payload = profiles[0]
        if not isinstance(payload, dict):
            raise ValueError("The profile file does not contain a JSON object.")
        axes = payload.get("axes", {})
        metadata = payload.get("metadata", [])
        if not isinstance(axes, dict):
            raise ValueError("The profile 'axes' field must be an object.")
        if not isinstance(metadata, list) or not all(
            isinstance(mapping, dict) for mapping in metadata
        ):
            raise ValueError(
                "The profile 'metadata' field must be a list of objects."
            )
        normalized_axes = {}
        for axis in ("z", "y", "x"):
            mapping = axes.get(axis, {})
            if not isinstance(mapping, dict):
                raise ValueError(
                    f"The profile axis '{axis}' must be an object."
                )
            normalized_axes[axis] = {
                "path": str(mapping.get("path", "")),
                "label": str(mapping.get("label", "")),
                "units": str(mapping.get("units", "")),
            }
        return {
            "name": str(payload.get("name", "Imported HDF5 profile")),
            "data_path": str(payload.get("data_path", "")),
            "axes": normalized_axes,
            "metadata": [
                {
                    "path": str(mapping.get("path", "")),
                    "label": str(mapping.get("label", "")),
                    "units": str(mapping.get("units", "")),
                }
                for mapping in metadata
            ],
        }

    def _load_profile_file(self) -> None:
        initial = str(
            self.settings.value(
                self.PROFILE_FILE_DIRECTORY_KEY,
                str(Path.home()),
            )
        )
        filename, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Load HDF import profile",
            initial,
            "HDF import profiles (*.json);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename).expanduser()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            profile = self._profile_from_file_payload(payload)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Cannot load profile",
                f"Could not load the HDF import profile:\n{exc}",
            )
            return
        self.settings.setValue(
            self.PROFILE_FILE_DIRECTORY_KEY,
            str(path.parent.resolve()),
        )
        self.profile_combo.blockSignals(True)
        self.profile_combo.setCurrentIndex(0)
        self.profile_combo.blockSignals(False)
        self._apply_profile(profile)

    SAMPLE_DIRECTORY_KEY = "hdf5/sample_directory"

    def _open_sample_file(self) -> None:
        start = str(
            self.settings.value(
                self.SAMPLE_DIRECTORY_KEY,
                str(self.h5_path.parent) if self.h5_path else str(Path.home()),
            )
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open sample HDF5 file",
            start,
            "HDF5 files (*.h5 *.hdf5 *.hdf *.nxs *.ptyr);;All files (*)",
        )
        if path:
            self.load_sample_file(path)

    def load_sample_file(self, path: str | Path, *, guess: bool = True) -> None:
        """Show a sample file's structure and (optionally) guess the profile."""
        self.h5_path = Path(path)
        self.settings.setValue(
            self.SAMPLE_DIRECTORY_KEY,
            str(self.h5_path.parent),
        )
        self.setWindowTitle(f"HDF5 import profile - {self.h5_path.name}")
        self._populate_tree()
        if not guess:
            self._update_preview()
            return
        try:
            guessed = guess_import_profile(self.h5_path)
        except Exception as exc:
            LOGGER.warning("Could not guess an HDF5 profile: %s", exc)
            self._update_preview()
            return
        self.apply_guessed_profile(guessed)

    def apply_guessed_profile(self, guessed: dict) -> None:
        """Fill the form from a guessed profile; every field stays editable."""
        if not self.profile_name.text().strip():
            self.profile_name.setText(str(guessed.get("name", "")))
        self.data_path.setText(str(guessed.get("data_path", "")))
        axes = guessed.get("axes", {})
        for axis, (path_edit, label_edit, units_edit) in self.axis_fields.items():
            values = axes.get(axis, {}) if isinstance(axes, dict) else {}
            path_edit.setText(str(values.get("path", "")))
            label_edit.setText(str(values.get("label", "")))
            units_edit.setText(str(values.get("units", "")))
        self.metadata_table.setRowCount(0)
        for entry in guessed.get("metadata", []):
            self._add_metadata_row(
                str(entry.get("path", "")),
                str(entry.get("label", "")),
                str(entry.get("units", "")),
            )
        if self.metadata_table.rowCount() == 0:
            self._add_metadata_row()
        self.metadata_table.resizeColumnToContents(0)
        self._update_preview()

    def _populate_tree(self) -> None:
        self.tree.clear()
        if self.h5_path is None:
            self.tree.addTopLevelItem(
                QTreeWidgetItem(["No sample file selected", "", "", ""])
            )
            return
        try:
            with h5py.File(self.h5_path, "r") as h5:
                root = QTreeWidgetItem(["/", "group", "", "/"])
                self.tree.addTopLevelItem(root)
                self._populate_tree_group(root, h5)
                root.setExpanded(True)
        except Exception as exc:
            name = self.h5_path.name if self.h5_path is not None else "HDF5"
            self.tree.addTopLevelItem(QTreeWidgetItem([name, "error", str(exc), ""]))

    def _populate_tree_group(self, parent_item: QTreeWidgetItem, group: h5py.Group) -> None:
        for name, obj in group.items():
            if isinstance(obj, h5py.Dataset):
                detail = f"{tuple(obj.shape)} {obj.dtype}"
                if obj.ndim == 0:
                    try:
                        detail = str(obj[()])
                    except Exception:
                        pass
                item = QTreeWidgetItem([name, "dataset", detail, obj.name])
            elif isinstance(obj, h5py.Group):
                item = QTreeWidgetItem([name, "group", "", obj.name])
                self._populate_tree_group(item, obj)
            else:
                continue
            parent_item.addChild(item)

    def _insert_tree_path(self, item: QTreeWidgetItem) -> None:
        path = item.text(3).strip()
        if not path or path == "/":
            return
        focused = QApplication.focusWidget()
        if isinstance(focused, QLineEdit):
            focused.setText(path)
            self._update_preview()
            return
        row = self.metadata_table.currentRow()
        column = self.metadata_table.currentColumn()
        if row < 0:
            self._add_metadata_row()
            row = self.metadata_table.rowCount() - 1
        if column < 0:
            column = 0
        self.metadata_table.setItem(row, column, QTableWidgetItem(path))
        self._update_preview()

    def _add_metadata_row(self, path: str = "", label: str = "", units: str = "") -> None:
        row = self.metadata_table.rowCount()
        self.metadata_table.insertRow(row)
        for column, value in enumerate((path, label, units)):
            self.metadata_table.setItem(row, column, QTableWidgetItem(value))

    def _remove_metadata_row(self) -> None:
        rows = sorted(
            {index.row() for index in self.metadata_table.selectedIndexes()},
            reverse=True,
        )
        if not rows and self.metadata_table.currentRow() >= 0:
            rows = [self.metadata_table.currentRow()]
        for row in rows:
            self.metadata_table.removeRow(row)
        if self.metadata_table.rowCount() == 0:
            self._add_metadata_row()

    def _table_text(self, row: int, column: int) -> str:
        item = self.metadata_table.item(row, column)
        return item.text().strip() if item is not None else ""

    def _update_preview(self) -> None:
        lines = []
        if self.h5_path is None:
            self.preview.setPlainText(
                "No sample HDF5 file selected. Existing profiles can still be selected, "
                "set active, or edited manually."
            )
            return
        try:
            with h5py.File(self.h5_path, "r") as h5:
                data_path = self.data_path.text().strip()
                if data_path and data_path in h5:
                    obj = h5[data_path]
                    if isinstance(obj, h5py.Dataset):
                        lines.append(
                            f"Data: {data_path}  shape={tuple(obj.shape)} dtype={obj.dtype}"
                        )
                    else:
                        lines.append(f"Data path is not a dataset: {data_path}")
                elif data_path:
                    lines.append(f"Data path not found: {data_path}")
                else:
                    lines.append("Data path is empty; automatic dataset selection will be used.")
                for mapping in self.profile().get("metadata", []):
                    path = str(mapping.get("path", ""))
                    label = str(mapping.get("label", "")) or Path(path).name
                    if path in h5 and isinstance(h5[path], h5py.Dataset):
                        value = h5[path][()]
                        if isinstance(value, bytes):
                            value = value.decode("utf-8", errors="replace")
                        units = str(mapping.get("units", "")).strip()
                        suffix = f" {units}" if units else ""
                        lines.append(f"{label}: {value}{suffix}")
                    elif path:
                        lines.append(f"{label}: path not found")
        except Exception as exc:
            lines.append(str(exc))
        self.preview.setPlainText("\n".join(lines))


def _item_source_path(item: ExperimentItem) -> str | None:
    if item.stack is not None:
        return item.stack.source_path
    metadata = item.metadata.get("pyathina_analysis", {})
    if isinstance(metadata, dict):
        source = metadata.get("source", {})
        if isinstance(source, dict):
            source_path = (
                source.get("system_path") or source.get("source_path")
            )
            if source_path:
                return str(source_path)
    return None


def _item_shape_text(item: ExperimentItem) -> str:
    if item.profile is not None:
        return f"{item.profile.size} points"
    assert item.stack is not None
    ny, nx = item.stack.shape2d
    if item.is_4d:
        return f"{item.full_stack.n_chunks}×{item.stack.n_images}×{ny}×{nx}"
    return f"{item.stack.n_images}×{ny}×{nx}"


def _item_type_icon(item: ExperimentItem) -> str:
    if item.profile is not None:
        return "profile"
    assert item.stack is not None
    return "stack" if item.stack.n_images > 1 else "image"


# Browser columns: Name, Shape, Size, Type (+ Created, Modified in the
# Data Browser).
_SIZE_COLUMN = 2
_TYPE_COLUMN = 3
_CREATED_COLUMN = 4
_MODIFIED_COLUMN = 5
DATA_BROWSER_COLUMNS = ("Name", "Shape", "Size", "Type", "Created", "Modified")
DATA_BROWSER_DEFAULT_HIDDEN = ("Created", "Modified")
DATA_BROWSER_HIDDEN_COLUMNS_KEY = "data_browser/hidden_columns"
# Sort order used when a column title is clicked.
DATA_BROWSER_COLUMN_SORT = ("name", "shape", "size", "type", "added", "modified")
# Every sort order, as listed under "Sort by" in the column-title menu.
DATA_BROWSER_SORT_ORDERS = (
    ("name", "Name (natural)"),
    ("shape", "Shape"),
    ("size", "Size"),
    ("type", "Type"),
    ("added", "Created (added)"),
    ("modified", "Modified"),
    ("acquisition", "Acquisition time"),
    ("frames", "Frame count"),
    ("insertion", "Insertion order"),
)


def _local_time_text(utc_text: str) -> str:
    """``2026-11-28 21:25`` in local time, or "" when unknown."""
    try:
        return datetime.fromisoformat(str(utc_text)).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return ""


def _set_time_cells(tree_item: QTreeWidgetItem, item: ExperimentItem) -> None:
    tree_item.setText(_CREATED_COLUMN, _local_time_text(item.added_utc))
    tree_item.setToolTip(_CREATED_COLUMN, "Added to the experiment")
    tree_item.setText(_MODIFIED_COLUMN, _local_time_text(item.last_modified_utc))
    tree_item.setToolTip(_MODIFIED_COLUMN, "Last change of the data or its metadata")


def _item_size_text(item: ExperimentItem) -> str:
    """The wave's own size, as users expect (13 MB, 300 MB, 1.2 GB)."""
    return format_size(data_nbytes(item))


def _set_size_cell(tree_item: QTreeWidgetItem, item: ExperimentItem) -> None:
    tree_item.setText(_SIZE_COLUMN, _item_size_text(item))
    tree_item.setTextAlignment(
        _SIZE_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    )
    memory = dataset_nbytes(item)
    tree_item.setToolTip(
        _SIZE_COLUMN,
        f"In memory with its original copy: {format_size(memory)}"
        if memory > data_nbytes(item)
        else "",
    )


def _set_type_icon(tree_item: QTreeWidgetItem, name: str) -> None:
    tree_item.setIcon(_TYPE_COLUMN, icon(name, color=theme_tokens().muted, size=14))


# An image window's key for Close and remove dataset… (⌘⌫ on macOS), as the
# Data Browser's Remove.
CLOSE_AND_REMOVE_SHORTCUT = "Ctrl+Backspace"

# A long folder note is cut in tooltips and the preview; the note window
# shows all of it.
_NOTE_PREVIEW_LINES = 12
_NOTE_PREVIEW_CHARACTERS = 600


def _note_preview(note: str) -> str:
    """The start of a note, cut at a line or character limit."""
    text = str(note).strip()
    lines = text.splitlines()
    cut = len(lines) > _NOTE_PREVIEW_LINES
    text = "\n".join(lines[:_NOTE_PREVIEW_LINES])
    if len(text) > _NOTE_PREVIEW_CHARACTERS:
        text = text[:_NOTE_PREVIEW_CHARACTERS].rstrip()
        cut = True
    return text + " …" if cut else text


def _folder_tooltip(folder: ExperimentFolder, *, current: bool) -> str:
    text = "Current data folder" if current else "Data folder"
    if folder.note:
        text += "\n\nNote:\n" + _note_preview(folder.note)
    return text


def _item_type_text(item: ExperimentItem) -> str:
    if item.profile is not None:
        return "line"
    assert item.stack is not None
    if item.is_4d:
        return "4D"
    return "stack" if item.stack.n_images > 1 else "image"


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


def _summarize_metadata_value(value):
    if isinstance(value, np.ndarray):
        summary = f"array(shape={value.shape}, dtype={value.dtype}"
        finite = (
            value[np.isfinite(value)]
            if np.issubdtype(value.dtype, np.number)
            else []
        )
        if len(finite):
            summary += (
                f", min={float(np.min(finite)):.6g}, "
                f"max={float(np.max(finite)):.6g}"
            )
        return summary + ")"
    if isinstance(value, np.generic):
        return compact_metadata_value(value.item())
    if isinstance(value, float):
        return compact_number(value)
    if isinstance(value, dict):
        return {
            str(key): _summarize_metadata_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        if len(value) > 80:
            return [
                *(_summarize_metadata_value(item) for item in value[:40]),
                f"... {len(value) - 40} more entries",
            ]
        return [_summarize_metadata_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_summarize_metadata_value(item) for item in value)
    return value


def _metadata_dict(item: ExperimentItem) -> dict:
    """Everything recorded about a dataset, as shown by Show metadata."""
    if item.profile is not None:
        data_array = item.profile
        metadata = {
            "name": item.name,
            "kind": item.kind,
            "added_utc": item.added_utc,
            "source_path": _item_source_path(item),
            "shape": tuple(data_array.shape),
            "dims": tuple(data_array.dims),
            "coordinates": {
                dim: {
                    "start": compact_number(data_array.coords[dim].values[0]),
                    "stop": compact_number(data_array.coords[dim].values[-1]),
                    "size": int(data_array.coords[dim].size),
                    "attrs": dict(data_array.coords[dim].attrs),
                }
                for dim in data_array.dims
            },
            "attrs": _summarize_metadata_value(
                dict(data_array.attrs)
            ),
        }
        return metadata
    stack = item.full_stack
    assert stack is not None
    da = stack.data_array
    metadata = {
        "name": item.name,
        "kind": item.kind,
        "added_utc": item.added_utc,
        "source_path": stack.source_path,
        "shape": tuple(stack.data.shape),
        "dims": tuple(da.dims),
        "coordinates": {
            axis: {
                "start": compact_number(da.coords[axis].values[0]),
                "stop": compact_number(da.coords[axis].values[-1]),
                "size": int(da.coords[axis].size),
                "attrs": dict(da.coords[axis].attrs),
            }
            for axis in stack.axes
        },
        "attrs": _summarize_metadata_value(dict(da.attrs)),
    }
    return metadata


def _history_text(item: ExperimentItem) -> str:
    dataset = item.stack.data_array if item.stack is not None else item.profile
    if dataset is None:
        return "No provenance is available."
    attrs = dict(dataset.attrs)
    operations = attrs.get("pyathina_image_operations", [])
    if isinstance(operations, dict):
        operations = [operations]
    operation_names = attrs.get("ListOfOperations", [])
    if isinstance(operation_names, str):
        operation_names = [operation_names]
    lines = [f"Dataset: {item.name}", f"Kind: {item.kind}"]
    source_path = _item_source_path(item)
    if source_path:
        lines.append(f"Source: {source_path}")
    analysis = get_analysis_metadata(item)
    if isinstance(analysis, dict):
        source = analysis.get("source", {})
        lines.extend(
            [
                "",
                f"Analysis: {analysis.get('analysis_type', item.kind)}",
                f"Derived from: {source.get('name', 'unknown')}",
                f"Source browser path: {source.get('data_browser_path', '')}",
            ]
        )
    lines.extend(["", "Processing history:"])
    if isinstance(operations, list) and operations:
        for index, operation in enumerate(operations, start=1):
            if not isinstance(operation, dict):
                lines.append(f"{index}. {operation}")
                continue
            name = operation.get("operation") or operation.get("function")
            function_name = operation.get("function")
            function_suffix = (
                f" [{function_name}]"
                if function_name and function_name != name
                else ""
            )
            lines.append(
                f"{index}. {name or 'operation'}{function_suffix}"
            )
            details = {
                key: value
                for key, value in operation.items()
                if key not in {"operation", "function", "source"}
            }
            if details:
                lines.append(
                    "   "
                    + pprint.pformat(
                        _summarize_metadata_value(details),
                        width=88,
                        sort_dicts=False,
                    ).replace("\n", "\n   ")
                )
    elif operation_names:
        for index, name in enumerate(operation_names, start=1):
            lines.append(f"{index}. {name}")
    else:
        lines.append("No processing operations recorded.")
    return "\n".join(lines)


class MetadataDialog(QDialog):
    closed = pyqtSignal(str)
    note_saved = pyqtSignal(str, str)

    def __init__(self, item: ExperimentItem, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.item_id = str(item.item_id)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Metadata - {item.name}")
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        self.metadata_view = MetadataView()
        self.metadata_view.set_metadata(_metadata_dict(item))
        note_metadata = item.metadata.get(USER_NOTE_METADATA_KEY, {})
        note_text = (
            str(note_metadata.get("text", ""))
            if isinstance(note_metadata, dict)
            else str(note_metadata or "")
        )
        note_group = QGroupBox("Dataset note")
        note_layout = QVBoxLayout(note_group)
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText(
            "Add observations, interpretation, or analysis context..."
        )
        self.note_edit.setPlainText(note_text)
        self.btn_save_note = QPushButton("Save note")
        self.btn_save_note.clicked.connect(
            lambda: self.note_saved.emit(
                self.item_id,
                self.note_edit.toPlainText(),
            )
        )
        note_layout.addWidget(self.note_edit)
        note_layout.addWidget(
            self.btn_save_note,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.finished.connect(
            lambda _result: self.closed.emit(self.item_id)
        )
        layout.addWidget(self.metadata_view, stretch=2)
        layout.addWidget(note_group, stretch=1)
        layout.addWidget(buttons)

    def update_item(self, item: ExperimentItem) -> None:
        self.metadata_view.set_metadata(_metadata_dict(item))


class FolderNoteDialog(QDialog):
    """A Data Browser folder's note, written like a dataset note."""

    closed = pyqtSignal(str)
    note_saved = pyqtSignal(str, str)

    def __init__(
        self,
        folder: ExperimentFolder,
        folder_path: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.folder_id = str(folder.folder_id)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(520, 380)
        layout = QVBoxLayout(self)
        self.path_label = QLabel()
        set_label_role(self.path_label, "hint")
        self.path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        note_group = QGroupBox("Folder note")
        note_layout = QVBoxLayout(note_group)
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText(
            "Sample, conditions, observations: what this folder holds..."
        )
        self.note_edit.setPlainText(folder.note)
        # The note as last loaded or saved here: an edit is one that
        # differs from it, and a note changed elsewhere differs from it.
        self.loaded_note = folder.note
        self.btn_save_note = QPushButton("Save note")
        self.btn_save_note.clicked.connect(
            lambda: self.note_saved.emit(
                self.folder_id,
                self.note_edit.toPlainText(),
            )
        )
        note_layout.addWidget(self.note_edit)
        note_layout.addWidget(
            self.btn_save_note,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.finished.connect(
            lambda _result: self.closed.emit(self.folder_id)
        )
        layout.addWidget(self.path_label)
        layout.addWidget(note_group, stretch=1)
        layout.addWidget(buttons)
        self.update_folder(folder, folder_path)

    def update_folder(self, folder: ExperimentFolder, folder_path: str) -> None:
        """Follow a rename or move. A note changed elsewhere (the console)
        replaces the text when it has not been edited here; edited text
        stays, and Save note asks before replacing the newer note."""
        self.setWindowTitle(f"Folder note - {folder.name}")
        self.path_label.setText(folder_path)
        if (
            folder.note != self.loaded_note
            and self.note_edit.toPlainText() == self.loaded_note
        ):
            self.note_edit.setPlainText(folder.note)
            self.loaded_note = folder.note


class NotebookWindow(QMainWindow):
    save_requested = pyqtSignal(str, str, str)

    def __init__(
        self,
        notebook: ExperimentNotebook,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.notebook_id = str(notebook.notebook_id)
        self.resize(720, 600)
        central = QWidget()
        layout = QVBoxLayout(central)
        form = QFormLayout()
        self.title_edit = QLineEdit(notebook.title)
        self.text_edit = QPlainTextEdit(notebook.text)
        self.text_edit.setPlaceholderText(
            "Record the analysis, decisions, observations, and conclusions..."
        )
        self.timestamp_label = QLabel(
            f"Created: {notebook.created_utc}\n"
            f"Last modified: {notebook.modified_utc}"
        )
        self.timestamp_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.btn_save = QPushButton("Save notebook")
        form.addRow("Title", self.title_edit)
        layout.addLayout(form)
        layout.addWidget(self.text_edit, stretch=1)
        layout.addWidget(self.timestamp_label)
        layout.addWidget(
            self.btn_save,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        self.setCentralWidget(central)
        self.btn_save.clicked.connect(self._emit_save)
        self._update_title()

    def _update_title(self) -> None:
        self.setWindowTitle(f"Notebook - {self.title_edit.text().strip()}")

    def _emit_save(self) -> None:
        self.save_requested.emit(
            self.notebook_id,
            self.title_edit.text(),
            self.text_edit.toPlainText(),
        )

    def update_notebook(self, notebook: ExperimentNotebook) -> None:
        self.title_edit.setText(notebook.title)
        self.timestamp_label.setText(
            f"Created: {notebook.created_utc}\n"
            f"Last modified: {notebook.modified_utc}"
        )
        self._update_title()

    def editor_values(self) -> tuple[str, str]:
        return self.title_edit.text(), self.text_edit.toPlainText()


class DatasetScalingDialog(QDialog):
    def __init__(
        self,
        dataset: ImageStack | xr.DataArray,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if isinstance(dataset, ImageStack):
            data_array = dataset.data_array
            dataset_name = dataset.name
            axes = ("x", "y", "z", "t") if dataset.is_4d else ("x", "y", "z")
        elif isinstance(dataset, xr.DataArray):
            data_array = dataset
            dataset_name = str(dataset.name or "dataset")
            axes = data_array.dims
        else:
            raise TypeError(
                "Dataset scaling requires an ImageStack or xarray DataArray."
            )

        self.setWindowTitle(f"Set Dataset Scaling - {dataset_name}")
        self.resize(920, 360)
        self._rows: dict[str, dict[str, object]] = {}
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Set linear coordinate scaling for each axis. Choose which "
            "one of start, step, or end is calculated from the other two. "
            "Image values are not changed."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        for axis in axes:
            title = f"{axis.replace('_', ' ').title()} axis"
            if (
                axis in data_array.coords
                and data_array.coords[axis].size == data_array.sizes[axis]
            ):
                attrs = data_array.coords[axis].attrs
                try:
                    coords = np.asarray(
                        data_array.coords[axis].values,
                        dtype=np.float64,
                    )
                except (TypeError, ValueError):
                    coords = np.arange(
                        data_array.sizes[axis],
                        dtype=np.float64,
                    )
            else:
                attrs = {}
                coords = np.arange(
                    data_array.sizes[axis],
                    dtype=np.float64,
                )
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            interval_count = max(0, int(data_array.sizes[axis]) - 1)
            start = float(coords[0])
            end = float(coords[-1])
            step = 0.0 if interval_count == 0 else (
                end - start
            ) / float(interval_count)
            calculated = QComboBox()
            calculated.addItem("Step", "step")
            calculated.addItem("End", "end")
            calculated.addItem("Start", "start")
            edits = {
                "start": QLineEdit(self._format_scaling_value(start)),
                "step": QLineEdit(self._format_scaling_value(step)),
                "end": QLineEdit(self._format_scaling_value(end)),
                "calculated": calculated,
                "size": int(data_array.sizes[axis]),
                "label": QLineEdit(str(attrs.get("long_name", axis))),
                "units": QLineEdit(str(attrs.get("units", ""))),
            }
            for key, placeholder in (
                ("start", "start"),
                ("step", "step"),
                ("end", "end"),
                ("label", "label"),
                ("units", "units"),
            ):
                edits[key].setPlaceholderText(placeholder)
            for key, label in (
                ("start", "Start"),
                ("step", "Step"),
                ("end", "End"),
            ):
                row_layout.addWidget(QLabel(label))
                row_layout.addWidget(edits[key], stretch=1)
            row_layout.addWidget(QLabel("Calculate"))
            row_layout.addWidget(calculated)
            row_layout.addWidget(QLabel("Label"))
            row_layout.addWidget(edits["label"], stretch=1)
            row_layout.addWidget(QLabel("Units"))
            row_layout.addWidget(edits["units"])
            self._rows[axis] = edits
            for key in ("start", "step", "end"):
                edits[key].editingFinished.connect(
                    lambda axis=axis: self._update_axis_calculated(axis)
                )
            calculated.currentIndexChanged.connect(
                lambda _index, axis=axis: self._update_axis_calculated(axis)
            )
            self._update_axis_calculated(axis)
            form.addRow(title, row)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _format_scaling_value(value: float) -> str:
        return compact_number(value, 12)

    @staticmethod
    def _line_edit(row: dict[str, object], key: str) -> QLineEdit:
        widget = row[key]
        assert isinstance(widget, QLineEdit)
        return widget

    @staticmethod
    def _combo(row: dict[str, object], key: str) -> QComboBox:
        widget = row[key]
        assert isinstance(widget, QComboBox)
        return widget

    def _axis_calculated_field(self, axis: str) -> str:
        combo = self._combo(self._rows[axis], "calculated")
        return str(combo.currentData() or "step")

    def _axis_interval_count(self, axis: str) -> int:
        return max(0, int(self._rows[axis]["size"]) - 1)

    def _axis_numeric_value(self, axis: str, key: str) -> float:
        text = self._line_edit(self._rows[axis], key).text().strip()
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(
                f"{axis.upper()} axis {key} must be numeric."
            ) from exc
        if not np.isfinite(value):
            raise ValueError(
                f"{axis.upper()} axis {key} must be finite."
            )
        return value

    def _set_axis_text(self, axis: str, key: str, value: float) -> None:
        edit = self._line_edit(self._rows[axis], key)
        edit.blockSignals(True)
        try:
            edit.setText(self._format_scaling_value(value))
        finally:
            edit.blockSignals(False)

    def _update_axis_calculated(self, axis: str) -> None:
        row = self._rows[axis]
        calculated = self._axis_calculated_field(axis)
        for key in ("start", "step", "end"):
            self._line_edit(row, key).setEnabled(key != calculated)
        try:
            values = {
                key: self._axis_numeric_value(axis, key)
                for key in ("start", "step", "end")
                if key != calculated
            }
        except ValueError:
            return
        interval_count = self._axis_interval_count(axis)
        if calculated == "end":
            value = values["start"] + values["step"] * interval_count
        elif calculated == "step":
            value = 0.0 if interval_count == 0 else (
                values["end"] - values["start"]
            ) / float(interval_count)
        else:
            value = values["end"] - values["step"] * interval_count
        self._set_axis_text(axis, calculated, value)

    def scaling(
        self,
    ) -> tuple[dict[str, tuple[float, float]], dict[str, str], dict[str, str]]:
        ranges: dict[str, tuple[float, float]] = {}
        labels: dict[str, str] = {}
        units: dict[str, str] = {}
        for axis, edits in self._rows.items():
            self._update_axis_calculated(axis)
            start = self._axis_numeric_value(axis, "start")
            end = self._axis_numeric_value(axis, "end")
            step = self._axis_numeric_value(axis, "step")
            interval_count = self._axis_interval_count(axis)
            expected_end = start + step * interval_count
            if not np.isclose(
                expected_end,
                end,
                rtol=1e-9,
                atol=1e-12,
            ):
                raise ValueError(
                    f"{axis.upper()} axis start/step/end are inconsistent."
                )
            ranges[axis] = (start, end)
            labels[axis] = self._line_edit(edits, "label").text().strip()
            units[axis] = self._line_edit(edits, "units").text().strip()
        return ranges, labels, units

    def accept(self) -> None:
        try:
            self.scaling()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid scaling", str(exc))
            return
        super().accept()


class BinningDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Binning - {stack.name}")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Choose integer block-averaging factors. Incomplete trailing "
            "blocks are trimmed."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self._spins: dict[str, QSpinBox] = {}
        sizes = {
            "x": int(stack.data.shape[2]),
            "y": int(stack.data.shape[1]),
            "z": int(stack.data.shape[0]),
        }
        for axis in ("x", "y", "z"):
            spin = QSpinBox()
            spin.setRange(1, sizes[axis])
            spin.setValue(1)
            if axis == "z" and sizes[axis] == 1:
                spin.setEnabled(False)
                spin.setToolTip("Z binning is unavailable for a single image.")
            self._spins[axis] = spin
            form.addRow(f"{axis.upper()} factor", spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def factors(self) -> tuple[int, int, int]:
        return tuple(
            self._spins[axis].value() for axis in ("z", "y", "x")
        )


class ResamplingDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Resampling - {stack.name}")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Choose the target dimensions and interpolation method. Axis "
            "start/end coordinates are preserved."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self._spins: dict[str, QSpinBox] = {}
        sizes = {
            "x": int(stack.data.shape[2]),
            "y": int(stack.data.shape[1]),
            "z": int(stack.data.shape[0]),
        }
        for axis in ("x", "y", "z"):
            spin = QSpinBox()
            spin.setRange(1, 65536)
            spin.setValue(sizes[axis])
            if axis == "z" and sizes[axis] == 1:
                spin.setEnabled(False)
                spin.setToolTip(
                    "Z resampling is unavailable for a single image."
                )
            self._spins[axis] = spin
            form.addRow(f"Target {axis.upper()} size", spin)

        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Nearest neighbor", "nearest")
        self.cmb_method.addItem("Linear", "linear")
        self.cmb_method.addItem("Cubic spline", "cubic")
        self.cmb_method.setCurrentIndex(
            self.cmb_method.findData(Preferences.load().interpolation)
        )
        form.addRow("Interpolation", self.cmb_method)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def target_shape(self) -> tuple[int, int, int]:
        return tuple(
            self._spins[axis].value() for axis in ("z", "y", "x")
        )

    def interpolation_method(self) -> str:
        return str(self.cmb_method.currentData() or "linear")


class BackgroundRemovalDialog(QDialog):
    def __init__(
        self,
        stack: ImageStack,
        parent=None,
        *,
        roi_available: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Remove Background - {stack.name}")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Subtract a polynomial surface or a representative line "
            "profile. Drawn-line mode uses the line ROI in the active image."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Polynomial surface", "surface")
        self.cmb_method.addItem("Mean profile along X", "x_profile")
        self.cmb_method.addItem("Mean profile along Y", "y_profile")
        self.cmb_method.addItem(
            "Profile sampled from drawn line",
            "drawn_profile",
        )
        self.spin_order = QSpinBox()
        self.spin_order.setRange(0, 10)
        self.spin_order.setValue(1)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        self.chk_use_roi = QCheckBox(
            "Use rectangular ROI for background fit"
        )
        self.chk_use_roi.setEnabled(bool(roi_available))
        self.chk_use_roi.setChecked(bool(roi_available))
        form.addRow("Background method", self.cmb_method)
        form.addRow("Polynomial order", self.spin_order)
        form.addRow("Apply to", self.cmb_scope)
        form.addRow(self.chk_use_roi)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def background_method(self) -> str:
        return str(self.cmb_method.currentData())

    def polynomial_order(self) -> int:
        return int(self.spin_order.value())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def use_roi(self) -> bool:
        return bool(
            self.chk_use_roi.isEnabled()
            and self.chk_use_roi.isChecked()
        )

    def _update_method_controls(self) -> None:
        self.spin_order.setEnabled(True)


class FlattenBackgroundDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Flatten Background - {stack.name}")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Estimate the background by repeated spatial filtering, then "
            "subtract that background from each selected layer."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.spin_size = QSpinBox()
        self.spin_size.setRange(1, 9999)
        self.spin_size.setSingleStep(2)
        self.spin_size.setValue(15)
        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 100)
        self.spin_passes.setValue(1)
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Gaussian", "gaussian")
        self.cmb_method.addItem("Average", "average")
        self.cmb_method.addItem("Median", "median")
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Array size (odd)", self.spin_size)
        form.addRow("Number of passes", self.spin_passes)
        form.addRow("Method", self.cmb_method)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def array_size(self) -> int:
        return int(self.spin_size.value())

    def pass_count(self) -> int:
        return int(self.spin_passes.value())

    def flattening_method(self) -> str:
        return str(self.cmb_method.currentData())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def accept(self) -> None:
        if self.array_size() % 2 == 0:
            QMessageBox.warning(
                self,
                "Invalid array size",
                "Flattening array size must be an odd number.",
            )
            return
        super().accept()


class ImageFilterDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Filter - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Average / box smoothing", "average")
        self.cmb_method.addItem("Gaussian smoothing", "gaussian")
        self.cmb_method.addItem("Median smoothing", "median")
        self.cmb_method.addItem("Bilateral smoothing", "bilateral")
        self.cmb_method.addItem("Unsharp sharpening", "unsharp")
        self.spin_size = QSpinBox()
        self.spin_size.setRange(1, 9999)
        self.spin_size.setSingleStep(2)
        self.spin_size.setValue(3)
        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 100)
        self.spin_passes.setValue(1)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.001, 100000.0)
        self.spin_sigma.setDecimals(3)
        self.spin_sigma.setValue(1.0)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Filter", self.cmb_method)
        form.addRow("Matrix size (odd)", self.spin_size)
        form.addRow("Passes", self.spin_passes)
        form.addRow("Sigma / strength", self.spin_sigma)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def filter_method(self) -> str:
        return str(self.cmb_method.currentData())

    def matrix_size(self) -> int:
        return int(self.spin_size.value())

    def pass_count(self) -> int:
        return int(self.spin_passes.value())

    def sigma(self) -> float:
        return float(self.spin_sigma.value())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        self.spin_sigma.setEnabled(
            self.filter_method() in {"gaussian", "bilateral", "unsharp"}
        )

    def accept(self) -> None:
        if self.matrix_size() % 2 == 0:
            QMessageBox.warning(
                self,
                "Invalid matrix size",
                "Filter matrix size must be an odd number.",
            )
            return
        super().accept()


class EdgeDetectionDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edge Detection - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Sobel magnitude", "sobel")
        self.cmb_method.addItem("Scharr magnitude", "scharr")
        self.cmb_method.addItem("Laplacian", "laplacian")
        self.cmb_method.addItem("Canny", "canny")
        self.spin_size = QSpinBox()
        self.spin_size.setRange(1, 7)
        self.spin_size.setSingleStep(2)
        self.spin_size.setValue(3)
        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 100)
        self.spin_passes.setValue(1)
        self.spin_low = QDoubleSpinBox()
        self.spin_low.setRange(0.0, 1000000.0)
        self.spin_low.setValue(50.0)
        self.spin_high = QDoubleSpinBox()
        self.spin_high.setRange(0.0, 1000000.0)
        self.spin_high.setValue(150.0)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Edge method", self.cmb_method)
        form.addRow("Matrix size (odd)", self.spin_size)
        form.addRow("Passes", self.spin_passes)
        form.addRow("Canny low threshold", self.spin_low)
        form.addRow("Canny high threshold", self.spin_high)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def edge_method(self) -> str:
        return str(self.cmb_method.currentData())

    def matrix_size(self) -> int:
        return int(self.spin_size.value())

    def pass_count(self) -> int:
        return int(self.spin_passes.value())

    def thresholds(self) -> tuple[float, float]:
        return float(self.spin_low.value()), float(self.spin_high.value())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        method = self.edge_method()
        self.spin_size.setEnabled(method != "scharr")
        canny = method == "canny"
        self.spin_low.setEnabled(canny)
        self.spin_high.setEnabled(canny)

    def accept(self) -> None:
        if self.matrix_size() % 2 == 0:
            QMessageBox.warning(
                self,
                "Invalid matrix size",
                "Edge matrix size must be an odd number.",
            )
            return
        if self.thresholds()[1] < self.thresholds()[0]:
            QMessageBox.warning(
                self,
                "Invalid thresholds",
                "Canny high threshold must be at least the low threshold.",
            )
            return
        super().accept()


class ThresholdDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Threshold - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Manual", "manual")
        self.cmb_method.addItem("Otsu", "otsu")
        self.cmb_method.addItem("Mean intensity", "mean")
        self.cmb_method.addItem("Median intensity", "median")
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(-1.0e12, 1.0e12)
        self.spin_threshold.setDecimals(6)
        self.spin_threshold.setValue(0.0)
        self.cmb_polarity = QComboBox()
        self.cmb_polarity.addItem("Bright pixels >= threshold", "bright")
        self.cmb_polarity.addItem("Dark pixels <= threshold", "dark")
        self.cmb_output = QComboBox()
        self.cmb_output.addItem("Binary mask (0/1)", "binary")
        self.cmb_output.addItem("Keep foreground, zero background", "zero_below")
        self.cmb_output.addItem("Zero foreground, keep background", "zero_above")
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Method", self.cmb_method)
        form.addRow("Manual threshold", self.spin_threshold)
        form.addRow("Polarity", self.cmb_polarity)
        form.addRow("Output", self.cmb_output)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def threshold_method(self) -> str:
        return str(self.cmb_method.currentData())

    def threshold_value(self) -> float:
        return float(self.spin_threshold.value())

    def polarity(self) -> str:
        return str(self.cmb_polarity.currentData())

    def output_mode(self) -> str:
        return str(self.cmb_output.currentData())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        self.spin_threshold.setEnabled(self.threshold_method() == "manual")


class DomainSegmentationDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Domain Segmentation - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Otsu", "otsu")
        self.cmb_method.addItem("Li minimum cross entropy", "li")
        self.cmb_method.addItem("Yen", "yen")
        self.cmb_method.addItem("Mean intensity", "mean")
        self.cmb_method.addItem("Manual", "manual")
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem("Signed +/- domains", "signed")
        self.cmb_mode.addItem("Bright domain mask", "bright")
        self.cmb_mode.addItem("Dark domain mask", "dark")
        self.cmb_mode.addItem("Connected bright domains", "connected")
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(-1.0e12, 1.0e12)
        self.spin_threshold.setDecimals(6)
        self.spin_threshold.setValue(0.0)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 100000.0)
        self.spin_sigma.setDecimals(3)
        self.spin_sigma.setValue(0.0)
        self.spin_min_size = QSpinBox()
        self.spin_min_size.setRange(0, 100000000)
        self.spin_min_size.setValue(16)
        self.chk_fill_holes = QCheckBox("Fill holes")
        self.chk_fill_holes.setChecked(True)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("Current displayed layer only", False)
        self.cmb_scope.addItem("All stack layers", True)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Threshold", self.cmb_method)
        form.addRow("Domain mode", self.cmb_mode)
        form.addRow("Manual threshold", self.spin_threshold)
        form.addRow("Gaussian sigma", self.spin_sigma)
        form.addRow("Minimum domain size", self.spin_min_size)
        form.addRow("", self.chk_fill_holes)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def threshold_method(self) -> str:
        return str(self.cmb_method.currentData())

    def segmentation_mode(self) -> str:
        return str(self.cmb_mode.currentData())

    def threshold_value(self) -> float:
        return float(self.spin_threshold.value())

    def smoothing_sigma(self) -> float:
        return float(self.spin_sigma.value())

    def minimum_size(self) -> int:
        return int(self.spin_min_size.value())

    def fill_holes(self) -> bool:
        return bool(self.chk_fill_holes.isChecked())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        self.spin_threshold.setEnabled(self.threshold_method() == "manual")


class CombineChunksDialog(QDialog):
    """Name and chunk axis of 3D stacks combined into a 4D dataset."""

    def __init__(self, names: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Combine into 4D")
        layout = QVBoxLayout(self)
        shown = ", ".join(names[:6]) + ("…" if len(names) > 6 else "")
        intro = QLabel(
            f"{len(names)} stacks become the chunks of one 4D dataset, in "
            f"this order: {shown}."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.edit_name = QLineEdit(f"{names[0]}_4D" if names else "4D")
        self.edit_label = QLineEdit("t")
        self.edit_label.setPlaceholderText("t, time, temperature…")
        self.edit_units = QLineEdit("index")
        self.spin_start = QDoubleSpinBox()
        self.spin_step = QDoubleSpinBox()
        for spin, value in ((self.spin_start, 0.0), (self.spin_step, 1.0)):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(6)
            spin.setValue(value)
        form.addRow("Name", self.edit_name)
        form.addRow("Chunk axis label", self.edit_label)
        form.addRow("Units", self.edit_units)
        form.addRow("First value", self.spin_start)
        form.addRow("Step", self.spin_step)
        layout.addLayout(form)
        hint = QLabel(
            "The axis can be changed later with Set dataset scaling."
        )
        set_label_role(hint, "hint")
        layout.addWidget(hint)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def settings(self) -> dict:
        return {
            "name": self.edit_name.text().strip() or "4D",
            "label": self.edit_label.text().strip() or "t",
            "units": self.edit_units.text().strip(),
            "start": float(self.spin_start.value()),
            "step": float(self.spin_step.value()),
        }


class XMCDSourceDialog(QDialog):
    def __init__(
        self,
        items: list[ExperimentItem],
        *,
        title: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if len(items) != 2:
            raise ValueError("Exactly two datasets are required.")
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_w1 = QComboBox()
        self.cmb_w2 = QComboBox()
        for item in items:
            self.cmb_w1.addItem(item.name, userData=item.item_id)
            self.cmb_w2.addItem(item.name, userData=item.item_id)
        self.cmb_w1.setCurrentIndex(0)
        self.cmb_w2.setCurrentIndex(1)
        form.addRow("w1", self.cmb_w1)
        form.addRow("w2", self.cmb_w2)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def source_ids(self) -> tuple[str, str]:
        return (
            str(self.cmb_w1.currentData()),
            str(self.cmb_w2.currentData()),
        )


class XMLDFitDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Fit XMLD Map - {stack.name}")
        self.resize(620, 520)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Fit every pixel along the stack Z axis. Angles are entered in "
            "degrees; the fit expression receives x in radians."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.spin_first_angle = QDoubleSpinBox()
        self.spin_first_angle.setRange(-1_000_000.0, 1_000_000.0)
        self.spin_first_angle.setDecimals(8)
        self.spin_first_angle.setValue(-90.0)
        self.spin_angle_step = QDoubleSpinBox()
        self.spin_angle_step.setRange(-1_000_000.0, 1_000_000.0)
        self.spin_angle_step.setDecimals(8)
        self.spin_angle_step.setValue(10.0)
        if (
            stack.n_images > 1
            and stack.axis_units("z").strip().casefold()
            in {"deg", "degree", "degrees", "°"}
        ):
            z_values = np.asarray(stack.z_coords, dtype=np.float64)
            if np.all(np.isfinite(z_values)):
                self.spin_first_angle.setValue(float(z_values[0]))
                self.spin_angle_step.setValue(
                    float(np.mean(np.diff(z_values)))
                )
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, min(256, stack.shape2d[0] * stack.shape2d[1])))
        self.spin_workers.setValue(min(8, self.spin_workers.maximum()))
        self.chk_multiple_initial_values = QCheckBox(
            "Multiple initial values"
        )
        self.chk_multiple_initial_values.setChecked(False)
        self.edit_initial_guesses = QLineEdit("-pi/4, 0, pi/4")
        self.edit_initial_guesses.setEnabled(False)
        self.chk_multiple_initial_values.toggled.connect(
            self.edit_initial_guesses.setEnabled
        )
        form.addRow("First angle (deg)", self.spin_first_angle)
        form.addRow("Angle step (deg)", self.spin_angle_step)
        form.addRow("Worker threads", self.spin_workers)
        form.addRow("", self.chk_multiple_initial_values)
        form.addRow("Initial K2 values", self.edit_initial_guesses)
        layout.addLayout(form)

        layout.addWidget(QLabel("Fit function"))
        self.edit_fit_function = QLineEdit(DEFAULT_XMLD_FIT_FUNCTION)
        layout.addWidget(self.edit_fit_function)
        layout.addWidget(QLabel("ATH_Constraints"))
        self.edit_constraints = QPlainTextEdit(DEFAULT_XMLD_CONSTRAINTS)
        self.edit_constraints.setMaximumHeight(120)
        layout.addWidget(self.edit_constraints)
        help_text = QLabel(
            "Parameters must be K0, K1, ... without gaps. Supported functions: "
            "sin, cos, tan, exp, log, sqrt, abs. Constraints accept Igor-style "
            "entries such as K1>1e-3 and K2<=pi/2."
        )
        help_text.setWordWrap(True)
        set_label_role(help_text, "hint")
        layout.addWidget(help_text)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def settings(self) -> dict:
        return {
            "first_angle_degrees": float(self.spin_first_angle.value()),
            "angle_step_degrees": float(self.spin_angle_step.value()),
            "fit_function": self.edit_fit_function.text().strip(),
            "constraints": self.edit_constraints.toPlainText().strip(),
            "multiple_initial_values": (
                self.chk_multiple_initial_values.isChecked()
            ),
            "initial_guesses_text": self.edit_initial_guesses.text().strip(),
            "num_workers": int(self.spin_workers.value()),
        }


DISPLAY_EXPORT_FORMATS = {
    "TIFF": (".tiff", "TIFF files (*.tif *.tiff)"),
    "PNG": (".png", "PNG files (*.png)"),
    "JPEG": (".jpg", "JPEG files (*.jpg *.jpeg)"),
    "PDF": (".pdf", "PDF files (*.pdf)"),
    "SVG": (".svg", "SVG files (*.svg)"),
    "WebP": (".webp", "WebP files (*.webp)"),
}

DATASET_IMAGE_EXPORT_FORMATS = {
    "TIFF": (".tiff", "TIFF files (*.tif *.tiff)"),
    "PNG": (".png", "PNG files (*.png)"),
    "JPEG": (".jpg", "JPEG files (*.jpg *.jpeg)"),
    "PDF": (".pdf", "PDF files (*.pdf)"),
    "WebP": (".webp", "WebP files (*.webp)"),
    "BMP": (".bmp", "Bitmap files (*.bmp)"),
}
STACK_EXPORT_FORMATS = {
    "TIFF": DATASET_IMAGE_EXPORT_FORMATS["TIFF"],
    "PDF": DATASET_IMAGE_EXPORT_FORMATS["PDF"],
    "GIF": (".gif", "Animated GIF files (*.gif)"),
    "WebP": DATASET_IMAGE_EXPORT_FORMATS["WebP"],
}


class DatasetImageExportDialog(QDialog):
    def __init__(
        self,
        default_path: str | Path,
        *,
        stack_size: int,
        current_index: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.stack_size = max(1, int(stack_size))
        self.current_index = max(
            0,
            min(int(current_index), self.stack_size - 1),
        )
        self.setWindowTitle("Export image/stack")
        self.setMinimumWidth(760)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Filename and path"))
        path_row = QHBoxLayout()
        self.edit_path = QLineEdit(str(default_path))
        self.edit_path.setMinimumWidth(560)
        self.btn_browse = QPushButton("Browse...")
        path_row.addWidget(self.edit_path, stretch=1)
        path_row.addWidget(self.btn_browse)
        layout.addLayout(path_row)
        form = QFormLayout()
        self.cmb_scope = QComboBox()
        if self.stack_size > 1:
            self.cmb_scope.addItem(
                f"Entire stack ({self.stack_size} images)",
                "stack",
            )
            self.cmb_scope.addItem(
                f"Current image (layer {self.current_index})",
                "image",
            )
        else:
            self.cmb_scope.addItem("Image", "image")
        self.cmb_format = QComboBox()
        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(72, 2400)
        self.spin_dpi.setSingleStep(50)
        self.spin_dpi.setValue(300)
        self.spin_dpi.setSuffix(" dpi")
        form.addRow("Export", self.cmb_scope)
        form.addRow("Format", self.cmb_format)
        form.addRow("Resolution", self.spin_dpi)
        layout.addLayout(form)
        self.note = QLabel()
        self.note.setWordWrap(True)
        set_label_role(self.note, "hint")
        layout.addWidget(self.note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_scope.currentIndexChanged.connect(
            self._update_formats
        )
        self.cmb_format.currentIndexChanged.connect(
            self._replace_path_suffix
        )
        self.btn_browse.clicked.connect(self._browse)
        self._update_formats()

    def _available_formats(self) -> dict:
        return (
            STACK_EXPORT_FORMATS
            if self.cmb_scope.currentData() == "stack"
            else DATASET_IMAGE_EXPORT_FORMATS
        )

    def _update_formats(self, *_args) -> None:
        previous = self.cmb_format.currentText()
        self.cmb_format.blockSignals(True)
        self.cmb_format.clear()
        for name, (suffix, _file_filter) in self._available_formats().items():
            self.cmb_format.addItem(name, suffix)
        index = self.cmb_format.findText(previous)
        self.cmb_format.setCurrentIndex(max(0, index))
        self.cmb_format.blockSignals(False)
        if self.cmb_scope.currentData() == "stack":
            self.note.setText(
                "Stack formats are limited to multi-image TIFF, multi-page "
                "PDF, animated GIF, and animated WebP. TIFF preserves the "
                "original numerical values and metadata; other formats are "
                "normalized grayscale renderings with a metadata sidecar."
            )
        else:
            self.note.setText(
                "TIFF preserves the original numerical values and metadata. "
                "Other formats export a normalized grayscale image and write "
                "the dataset metadata beside it as JSON."
            )
        self._replace_path_suffix()

    def _replace_path_suffix(self, *_args) -> None:
        if self.cmb_format.count() == 0:
            return
        path = Path(self.edit_path.text().strip()).expanduser()
        suffix = str(self.cmb_format.currentData())
        if path.name:
            self.edit_path.setText(str(path.with_suffix(suffix)))

    def _browse(self) -> None:
        name = self.cmb_format.currentText()
        suffix, file_filter = self._available_formats()[name]
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export image/stack",
            self.edit_path.text(),
            f"{file_filter};;All files (*)",
        )
        if path:
            destination = Path(path).expanduser()
            if destination.suffix.lower() not in {
                suffix,
                ".tif" if suffix == ".tiff" else suffix,
                ".jpeg" if suffix == ".jpg" else suffix,
            }:
                destination = destination.with_suffix(suffix)
            self.edit_path.setText(str(destination))

    def export_settings(self) -> tuple[Path, str, str, int]:
        path = Path(self.edit_path.text().strip()).expanduser()
        if not path.name:
            raise ValueError("Choose a filename for the export.")
        suffix = str(self.cmb_format.currentData())
        accepted = {
            suffix,
            ".tif" if suffix == ".tiff" else suffix,
            ".jpeg" if suffix == ".jpg" else suffix,
        }
        if path.suffix.lower() not in accepted:
            path = path.with_suffix(suffix)
        return (
            path,
            str(self.cmb_format.currentText()),
            str(self.cmb_scope.currentData()),
            int(self.spin_dpi.value()),
        )


class DisplayImageExportDialog(QDialog):
    def __init__(self, default_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save displayed image")
        self.setMinimumWidth(760)
        self.resize(820, 240)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Filename and path"))
        form = QFormLayout()
        path_row = QHBoxLayout()
        self.edit_path = QLineEdit(str(default_path))
        self.edit_path.setMinimumWidth(560)
        self.edit_path.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.btn_browse = QPushButton("Browse...")
        path_row.addWidget(self.edit_path, stretch=1)
        path_row.addWidget(self.btn_browse)
        layout.addLayout(path_row)
        self.cmb_format = QComboBox()
        for name, (suffix, _filter) in DISPLAY_EXPORT_FORMATS.items():
            self.cmb_format.addItem(name, suffix)
        form.addRow("Format", self.cmb_format)
        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(72, 2400)
        self.spin_dpi.setSingleStep(50)
        self.spin_dpi.setValue(300)
        self.spin_dpi.setSuffix(" dpi")
        form.addRow("Resolution", self.spin_dpi)
        self.chk_image_axes_only = QCheckBox(
            "Image and axes only (exclude histogram)"
        )
        self.chk_image_axes_only.setChecked(True)
        form.addRow("Content", self.chk_image_axes_only)
        layout.addLayout(form)
        note = QLabel(
            "The exported view includes axes, scale labels, contrast, ROIs, "
            "line markings, and saved annotations."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        layout.addWidget(note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.btn_browse.clicked.connect(self._browse)
        self.cmb_format.currentIndexChanged.connect(
            self._replace_path_suffix
        )
        self._replace_path_suffix()
        self._place_on_available_screen()

    def _place_on_available_screen(self) -> None:
        """Centre the dialog while keeping it wholly on a known screen."""
        parent_window = self.parentWidget()
        if parent_window is not None:
            parent_window = parent_window.window()
            parent_center = parent_window.frameGeometry().center()
        else:
            parent_center = None
        screen = (
            QApplication.screenAt(parent_center)
            if parent_center is not None
            else None
        )
        if screen is None and parent_window is not None:
            screen = parent_window.screen()
        if screen is None:
            screen = QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        if available.isEmpty():
            return
        width = min(self.width(), available.width())
        height = min(self.height(), available.height())
        self.resize(width, height)
        center = parent_center or available.center()
        left = min(
            max(center.x() - width // 2, available.left()),
            available.right() - width + 1,
        )
        top = min(
            max(center.y() - height // 2, available.top()),
            available.bottom() - height + 1,
        )
        self.move(left, top)

    def _replace_path_suffix(self, *_args) -> None:
        path = Path(self.edit_path.text().strip()).expanduser()
        suffix = str(self.cmb_format.currentData())
        if path.name:
            self.edit_path.setText(str(path.with_suffix(suffix)))

    def _browse(self) -> None:
        format_name = self.cmb_format.currentText()
        suffix, file_filter = DISPLAY_EXPORT_FORMATS[format_name]
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save displayed image",
            self.edit_path.text(),
            f"{file_filter};;All files (*)",
        )
        if path:
            destination = Path(path).expanduser()
            if destination.suffix.lower() not in {
                suffix,
                ".tif" if suffix == ".tiff" else suffix,
                ".jpeg" if suffix == ".jpg" else suffix,
            }:
                destination = destination.with_suffix(suffix)
            self.edit_path.setText(str(destination))

    def export_settings(self) -> tuple[Path, str, int, bool]:
        path = Path(self.edit_path.text().strip()).expanduser()
        if not path.name:
            raise ValueError("Choose a filename for the exported image.")
        suffix = str(self.cmb_format.currentData())
        accepted = {
            suffix,
            ".tif" if suffix == ".tiff" else suffix,
            ".jpeg" if suffix == ".jpg" else suffix,
        }
        if path.suffix.lower() not in accepted:
            path = path.with_suffix(suffix)
        return (
            path,
            self.cmb_format.currentText(),
            self.spin_dpi.value(),
            self.chk_image_axes_only.isChecked(),
        )


class ExperimentSourceTree(QTreeWidget):
    MIME_TYPE = "application/x-pyathina-experiment-nodes"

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
        self.setColumnWidth(0, 240)
        self._populate()

    def _populate(self) -> None:
        root = self.experiment.root_folder()
        root_item = self._folder_item(root)
        self.addTopLevelItem(root_item)
        self._add_children(root_item, root.folder_id)
        root_item.setExpanded(True)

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
            tree_item = QTreeWidgetItem(
                [
                    item.name,
                    _item_shape_text(item),
                    _item_size_text(item),
                    _item_type_text(item),
                ]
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
                },
            )
            parent_item.addChild(tree_item)

    def _folder_item(self, folder: ExperimentFolder) -> QTreeWidgetItem:
        tree_item = QTreeWidgetItem([folder.name, "", "", "folder"])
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
            },
        )
        return tree_item

    def startDrag(self, supported_actions) -> None:
        selected = self.selectedItems()
        if not selected:
            return
        nodes = []
        for item in selected:
            node = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(node, dict):
                nodes.append(
                    {
                        "type": str(node.get("type", "")),
                        "id": str(node.get("id", "")),
                        "path": str(node.get("path", "")),
                    }
                )
        if not nodes:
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
        self.setWindowTitle(f"Browse experiment - {self.source_path.name}")
        self.resize(520, 700)
        central = QWidget()
        layout = QVBoxLayout(central)
        instructions = QLabel(
            "Drag datasets or folders into a folder in the main Data Browser."
        )
        instructions.setWordWrap(True)
        self.tree = ExperimentSourceTree(
            experiment,
            self.source_path,
            self,
        )
        layout.addWidget(instructions)
        layout.addWidget(self.tree, stretch=1)
        self.setCentralWidget(central)

    def closeEvent(self, event) -> None:
        self.closed.emit(self)
        super().closeEvent(event)


# Import window "Kind" column, by file extension.
IMPORT_FILE_KINDS = {
    ".dat": "Elmitec DAT",
    ".npy": "NumPy array",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".h5": "HDF5",
    ".hdf5": "HDF5",
    ".hdf": "HDF5",
    ".ptyr": "Ptychography (ptyr)",
    ".h5xp": "Igor experiment",
    ".pxp": "Igor experiment",
    ".ibw": "Igor wave",
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".gif": "GIF",
}


class NameOnlyIconProvider(QFileIconProvider):
    """Icons and types from names alone, for the Import list.

    Qt's own provider reads the start of a file whose name it does not
    know, such as ``.dat``, to guess its type. For a file a cloud drive
    keeps online only, that read downloads the whole file, so merely
    listing a folder downloaded it all. Qt calls this from its file-info
    thread, so the icons are made beforehand, in the GUI thread.
    """

    def __init__(self) -> None:
        super().__init__()
        self._folder_icon = super().icon(QAbstractFileIconProvider.IconType.Folder)
        self._file_icon = super().icon(QAbstractFileIconProvider.IconType.File)

    def icon(self, target):
        if isinstance(target, QFileInfo):
            return self._folder_icon if target.isDir() else self._file_icon
        return super().icon(target)

    def type(self, info: QFileInfo) -> str:
        if info.isDir():
            return "Folder"
        suffix = info.suffix()
        kind = IMPORT_FILE_KINDS.get("." + suffix.casefold())
        if kind:
            return kind
        return f"{suffix.upper()} file" if suffix else "File"


class ImportFileModel(QFileSystemModel):
    """The Import window's file list: readable kinds and the same decimal
    sizes as the Data Browser. Icons and types come from file names only
    (:class:`NameOnlyIconProvider`): listing never reads a file."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        # QFileSystemModel does not own its provider: keep it here.
        self._icon_provider = NameOnlyIconProvider()
        self.setIconProvider(self._icon_provider)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            column = index.column()
            if column == 1:
                return "" if self.isDir(index) else format_size(self.size(index))
            if column == 2:
                if self.isDir(index):
                    return "Folder"
                suffix = Path(self.fileName(index)).suffix.casefold()
                if suffix in IMPORT_FILE_KINDS:
                    return IMPORT_FILE_KINDS[suffix]
        return super().data(index, role)


class DataBrowserTree(QTreeWidget):
    dataset_dropped = pyqtSignal(list, str)
    folder_dropped = pyqtSignal(str, str)
    experiment_nodes_dropped = pyqtSignal(object, str)
    # Files dragged from the file manager: paths, folder id, screen position.
    files_dropped = pyqtSignal(list, str, QPoint)
    DATASET_MIME_TYPE = "application/x-pyathina-dataset-id"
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
        if self._has_browser_payload(event.mimeData()) and target_type == "folder":
            event.setDropAction(
                Qt.DropAction.MoveAction
            )
            event.accept()
            self.setCurrentItem(target)
            self.viewport().setStyleSheet(drop_target_style("copy"))
            return
        self.viewport().setStyleSheet(drop_target_style("reject"))
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.viewport().setStyleSheet("")
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.viewport().setStyleSheet("")
        target = self.itemAt(event.position().toPoint())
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
        if target is None:
            event.ignore()
            return
        target_type = target.data(0, Qt.ItemDataRole.UserRole + 1)
        if target_type != "folder":
            event.ignore()
            return
        folder_id = target.data(0, Qt.ItemDataRole.UserRole)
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

    def _external_drop_folder_id(
        self,
        target: QTreeWidgetItem | None,
    ) -> str:
        if target is None:
            return str(self.default_folder_id)
        node_type = target.data(0, Qt.ItemDataRole.UserRole + 1)
        if node_type == "folder":
            return str(target.data(0, Qt.ItemDataRole.UserRole))
        parent = target.parent()
        if parent is not None:
            return str(parent.data(0, Qt.ItemDataRole.UserRole))
        return str(self.default_folder_id)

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
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError:
            decoded = payload
        if isinstance(decoded, list):
            return list(
                dict.fromkeys(
                    str(item) for item in decoded if str(item).strip()
                )
            )
        value = str(decoded).strip()
        return [value] if value else []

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
    import_experiment_nodes_requested = pyqtSignal(object, str)
    display_requested = pyqtSignal(str)
    remove_items_requested = pyqtSignal(list)
    remove_folder_requested = pyqtSignal(str)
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
    set_scaling_requested = pyqtSignal(str)
    average_item_requested = pyqtSignal(str)
    move_item_requested = pyqtSignal(str, str)
    move_items_requested = pyqtSignal(list, str)
    move_folder_requested = pyqtSignal(str, str)
    backup_item_requested = pyqtSignal(str)
    restore_backup_requested = pyqtSignal(str)
    make_copy_requested = pyqtSignal(str)
    make_stack_requested = pyqtSignal(list)
    combine_4d_requested = pyqtSignal(list)
    rgb_composite_requested = pyqtSignal(list)
    make_transient_stack_requested = pyqtSignal(list)
    xps_from_saved_settings_requested = pyqtSignal(list)
    append_profiles_to_graph_requested = pyqtSignal(list, object)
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
        self._active_item_id: str | None = None
        self._sort_mode = "name"
        self._sort_descending = False
        self._loader_current_path: str | None = None
        self._loader_back_stack: list[str] = []
        self._loader_forward_stack: list[str] = []
        self.profile_graph_targets_provider = None
        # Set by the main window: are XPS-profile parameters saved?
        self.xps_saved_settings_provider = None

        # The Data Browser fills this panel; file loading lives in a
        # separate "Import" window opened from the browser or Operations menu.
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
            "Selected folders contribute their DAT files separately."
        )
        self.btn_load_stack = QPushButton("Load as stack")
        self.btn_load_stack.setToolTip(
            "Combine selected files and DAT-folder contents into one stack."
        )
        self.btn_load_id_stack = QPushButton("Load ID…")
        self.btn_load_id_stack.setToolTip(
            "Search the current root directory for files named *-ID-* "
            "and combine them as wID."
        )
        self.btn_browse_experiment = QPushButton("Browse…")
        self.btn_browse_experiment.setToolTip(
            "Browse the selected experiment file (.h5, .hdf5, .h5xp, .pxp, "
            ".ptyr, .ibw) in a separate browser. Drag its datasets or folders "
            "into the Data Browser."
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

        self.loader_help_text = QLabel("Hover over Loader or buttons for help.")
        set_label_role(self.loader_help_text, "hint")
        self.loader_help_text.setToolTip(self._loader_help_text())
        self.loader_help_text.setWordWrap(True)
        self.loader_help_text.setMaximumHeight(
            self.loader_help_text.sizeHint().height()
        )
        self.loader_help_text.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Maximum,
        )
        self.loader_help_text.setTextInteractionFlags(
            Qt.TextInteractionFlag.NoTextInteraction
        )
        self.loader_help_text.setVisible(False)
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
        self.file_tree.selectionModel().selectionChanged.connect(
            self._update_loader_selection_actions
        )
        self._update_loader_selection_actions()
        return tab

    @staticmethod
    def _loader_help_text() -> str:
        return (
            "Set root: make the selected folder the root folder; with no "
            "folder selected, choose one in a dialog.\n"
            "Load: import each selected file separately; selected folders "
            "contribute their DAT files separately.\n"
            "Load as stack: combine all selected files and DAT-folder "
            "contents into one stack.\n"
            "Load ID: search only the current root directory for files named "
            "*-ID-* and combine them as wID.\n"
            "Load matching: combine the image files whose names match the "
            "pattern (* any text, ? one character) into one stack.\n"
            "Browse: open the selected experiment file (.h5, .hdf5, .h5xp, "
            ".pxp, .ptyr) in a separate window; drag its "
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
        self.current_folder_status = QLabel("Current data folder: root")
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
        self.preview_details = QLabel("")
        self.preview_details.setWordWrap(True)
        preview_tab = QWidget()
        preview_layout = QVBoxLayout(preview_tab)
        preview_layout.setContentsMargins(4, 4, 4, 4)
        preview_layout.addWidget(
            self.thumbnail,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        preview_layout.addWidget(self.preview_details)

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
        self.details_tabs.setMaximumHeight(245)
        self.details_tabs.addTab(preview_tab, "Preview")
        self.details_tabs.addTab(self.inspector_view, "Inspector")
        self.details_tabs.addTab(self.history_text, "History")
        self.details_tabs.hide()

        compact_action_row = QHBoxLayout()
        self.btn_new_folder = QPushButton("New data folder")
        self.btn_set_current_folder = QPushButton("Set current folder")
        self.btn_rename = QPushButton("Rename")
        self.btn_display = QPushButton("Display")
        self.btn_make_stack = QPushButton("Make stack")
        self.btn_metadata = QPushButton("Show metadata")
        self.btn_scaling = QPushButton("Set dataset scaling")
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
        self.action_scaling = actions_menu.addAction("Set dataset scaling")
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
        layout.addLayout(compact_action_row)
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
        self.data_tree.experiment_nodes_dropped.connect(
            self.import_experiment_nodes_requested
        )
        self.btn_new_folder.clicked.connect(self._emit_create_folder)
        self.btn_set_current_folder.clicked.connect(
            self._emit_set_current_folder
        )
        self.btn_rename.clicked.connect(self._emit_rename_selected)
        self.btn_display.clicked.connect(self._emit_display_selected)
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
        if not folder.is_dir():
            return
        resolved = str(folder.resolve())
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
        self._update_loader_navigation()
        self.root_changed.emit(resolved)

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
            if Path(previous).is_dir():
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
            if Path(following).is_dir():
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
        if len(paths) == 1 and Path(paths[0]).is_dir():
            return paths[0]
        return None

    def _selected_paths(self) -> list[str]:
        paths: list[str] = []
        for index in self.file_tree.selectionModel().selectedRows(0):
            if not self._importable_index(index):
                continue
            path = self.file_model.filePath(index)
            if path and path not in paths:
                paths.append(path)
        return paths

    def _update_loader_selection_actions(self, *_args) -> None:
        self.btn_browse_experiment.setEnabled(
            bool(self._selected_browse_paths())
        )

    def _selected_browse_paths(self) -> list[str]:
        return [
            path
            for path in self._selected_paths()
            if Path(path).is_file()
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
        if not path or not Path(path).is_file():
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
        selected = self.selected_node()
        selected_item_ids = self.selected_item_ids()
        expanded_ids = {
            node_id
            for (node_type, node_id), tree_item in self._browser_nodes.items()
            if node_type == "folder" and tree_item.isExpanded()
        }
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
        else:
            self._clear_preview()
        retained_ids = [
            item_id
            for item_id in selected_item_ids
            if item_id in self._browser_items
        ]
        if retained_ids:
            self.data_tree.blockSignals(True)
            try:
                for item_id in retained_ids:
                    self._browser_items[item_id].setSelected(True)
            finally:
                self.data_tree.blockSignals(False)
            self._selected_dataset_order = retained_ids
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
        for item_id in self.selected_item_ids():
            self.display_requested.emit(item_id)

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
        text = self.edit_tree_filter.text().strip().casefold()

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
            if text and child_match and node_type == "folder":
                tree_item.setExpanded(True)
            return matches or child_match

        for index in range(self.data_tree.topLevelItemCount()):
            visit(self.data_tree.topLevelItem(index))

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
            tree_item.setText(
                0,
                f"{item.name}  [active]" if is_active else item.name,
            )
            background = (
                QBrush(QColor(theme_tokens().row_active)) if is_active else QBrush()
            )
            for column in range(tree_item.columnCount()):
                tree_item.setBackground(column, background)
            font = tree_item.font(0)
            font.setBold(is_active)
            tree_item.setFont(0, font)

    def _add_folder_children(
        self,
        parent_item: QTreeWidgetItem,
        experiment: Experiment,
        folder_id: str,
        active_item_id: str | None,
    ) -> None:
        folders = self._sorted_folders(experiment.folders(folder_id))
        for folder in folders:
            folder_item = self._make_folder_item(folder)
            parent_item.addChild(folder_item)
            self._add_folder_children(
                folder_item,
                experiment,
                folder.folder_id,
                active_item_id,
            )
        for item in self._sorted_items(experiment.items(folder_id)):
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
        return sorted(
            ordered,
            key=lambda folder: _natural_sort_key(folder.name),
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

        present: list[tuple[object, tuple, int, ExperimentItem]] = []
        missing: list[tuple[int, ExperimentItem]] = []
        for index, item in indexed:
            value = self._item_sort_value(item)
            if value is None:
                missing.append((index, item))
                continue
            present.append(
                (
                    value,
                    _natural_sort_key(item.name),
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
        if self._sort_mode == "name":
            return _natural_sort_key(item.name)
        if self._sort_mode == "acquisition":
            return _item_acquisition_timestamp(item)
        if self._sort_mode == "added":
            return _timestamp_sort_value(item.added_utc)
        if self._sort_mode == "type":
            return _natural_sort_key(_item_type_text(item))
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
        if tree_item is not None:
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

    def move_dataset_node(
        self,
        item: ExperimentItem,
        folder_id: str,
        active_item_id: str | None,
    ) -> bool:
        tree_item = self._browser_items.get(item.item_id)
        target_folder = self._browser_nodes.get(("folder", str(folder_id)))
        if tree_item is None or target_folder is None:
            return False

        old_parent = tree_item.parent()
        if old_parent is not target_folder:
            if old_parent is not None:
                old_parent.removeChild(tree_item)
            target_folder.addChild(tree_item)

        label = (
            f"{item.name}  [active]"
            if item.item_id == active_item_id
            else item.name
        )
        tree_item.setText(0, label)
        tree_item.setText(
            1,
            _item_shape_text(item),
        )
        _set_size_cell(tree_item, item)
        _set_time_cells(tree_item, item)
        tree_item.setText(_TYPE_COLUMN, _item_type_text(item))
        _set_type_icon(tree_item, _item_type_icon(item))
        tree_item.setToolTip(
            0,
            _item_source_path(item) or "In-memory dataset",
        )

        target_folder.setExpanded(True)
        self.reveal_item(tree_item)
        self._update_preview()
        self.data_tree.viewport().update()
        return True

    def reveal_item(self, tree_item: QTreeWidgetItem) -> None:
        parent = tree_item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.data_tree.setCurrentItem(tree_item)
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

    def _handle_data_double_click(
        self,
        tree_item: QTreeWidgetItem,
        _column: int,
    ) -> None:
        node_type = tree_item.data(0, Qt.ItemDataRole.UserRole + 1)
        if node_type == "folder":
            tree_item.setExpanded(not tree_item.isExpanded())
            return
        self._emit_display_selected()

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
        if not node_id or node_type not in {"dataset", "folder"}:
            return
        if not new_name or new_name == old_name:
            if tree_item.text(0) != old_name:
                self.data_tree.blockSignals(True)
                try:
                    tree_item.setText(0, old_name)
                finally:
                    self.data_tree.blockSignals(False)
            return
        if node_type == "dataset":
            self.rename_item_to_requested.emit(str(node_id), new_name)
        elif node_type == "folder":
            self.rename_folder_to_requested.emit(str(node_id), new_name)

    def update_preview(self, item: ExperimentItem | None) -> None:
        if item is None:
            self._clear_preview()
            return
        self.inspector_view.set_metadata(_metadata_dict(item))
        self.history_text.setPlainText(_history_text(item))
        source = _item_source_path(item) or "in memory"
        if item.profile is not None:
            self.thumbnail.set_preview(profile_thumbnail(item.profile))
            self.preview_details.setText(
                f"{item.name}\n"
                f"{item.profile.size} point line\n{source}"
            )
            return
        assert item.stack is not None
        self.thumbnail.set_preview(stack_thumbnail(item.stack))
        chunks = (
            f"{item.full_stack.n_chunks} chunks of "
            if item.is_4d
            else ""
        )
        self.preview_details.setText(
            f"{item.name}\n"
            f"{chunks}{item.stack.n_images} frame(s), {item.stack.shape2d[0]} x "
            f"{item.stack.shape2d[1]} pixels\n{source}"
        )

    def selected_node(self) -> tuple[str, str] | None:
        item = self.data_tree.currentItem()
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
        visible_order = self._selected_dataset_ids_in_tree_order()
        visible_set = set(visible_order)
        retained = [
            item_id
            for item_id in self._selected_dataset_order
            if item_id in visible_set
        ]
        retained_set = set(retained)
        additions = [
            item_id for item_id in visible_order if item_id not in retained_set
        ]
        self._selected_dataset_order = retained + additions
        return list(self._selected_dataset_order)

    def _selected_profile_item_ids(self) -> list[str]:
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

    def _update_preview(self) -> None:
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
        folder = self._experiment.get_folder(node_id)
        if folder is None:
            self._clear_preview()
            return
        self.thumbnail.clear_preview("Data folder")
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
        self.btn_rename.setEnabled(
            (is_dataset and not is_backup)
            or (is_folder and not is_root)
        )
        self.btn_display.setEnabled(is_dataset)
        self.btn_make_stack.setEnabled(can_make_stack)
        # On a folder, Show metadata opens its note.
        self.btn_metadata.setEnabled(is_dataset or is_folder)
        self.btn_scaling.setEnabled(
            selected_item is not None
            and not is_backup
        )
        self.btn_remove.setEnabled(is_dataset or (is_folder and not is_root))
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
            self.btn_display: "Select one dataset to display.",
            self.btn_make_stack: "Select at least two image datasets.",
            self.btn_metadata: (
                "Select a dataset to inspect its metadata, or a folder for "
                "its note."
            ),
            self.btn_scaling: (
                "Select one non-backup dataset to edit coordinate scaling."
            ),
            self.btn_remove: "Select a removable dataset or folder.",
        }
        for button, reason in disabled_reasons.items():
            button.setToolTip("" if button.isEnabled() else reason)
        self.btn_actions_menu.setToolTip(
            "" if self.btn_actions_menu.isEnabled() else "Select a dataset or folder."
        )

    def _clear_preview(self) -> None:
        self.thumbnail.clear_preview("Select a dataset for a preview")
        self.preview_details.clear()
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

    def _emit_display_selected(self) -> None:
        self._emit_for_selected_item(self.display_requested)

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
        self._emit_for_selected_item(self.set_scaling_requested)

    def _emit_backup_selected(self) -> None:
        self._emit_for_selected_item(self.backup_item_requested)

    def _emit_restore_backup_selected(self) -> None:
        self._emit_for_selected_item(self.restore_backup_requested)

    def _emit_make_copy_selected(self) -> None:
        self._emit_for_selected_item(self.make_copy_requested)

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
            for item in items
        ):
            return []
        return item_ids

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
            populate_menu(menu, folder_entries, self._menu_shortcut_hints())
        else:
            selected_item = (
                self._experiment.get(node_id)
                if self._experiment is not None
                else None
            )
            profile_ids = self._selected_profile_item_ids()
            append_menu = QMenu("Append to graph", menu)
            graph_targets = self._profile_graph_targets()
            if profile_ids and graph_targets:
                for label, target in graph_targets:
                    append_action = QAction(str(label), append_menu)
                    append_action.triggered.connect(
                        lambda _checked=False,
                        ids=list(profile_ids),
                        graph=target: self.append_profiles_to_graph_requested.emit(
                            ids,
                            graph,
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
                        self._emit_display_selected,
                    ),
                    DataBrowserMenuAction(
                        "Append to graph",
                        submenu=append_menu,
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
                        "Set dataset scaling",
                        self._emit_scaling_selected,
                        enabled=selected_item is not None and not is_backup,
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
                        "Make a copy",
                        self._emit_make_copy_selected,
                        enabled=selected_item is not None and not is_backup,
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


class ProcessingPanel(QWidget):
    command_palette_requested = pyqtSignal()
    show_roi_toggled = pyqtSignal(bool)
    line_roi_toggled = pyqtSignal(bool)
    draw_mode_requested = pyqtSignal(str)
    alignment_roi_toggled = pyqtSignal(bool)
    z_profile_requested = pyqtSignal()
    line_profile_requested = pyqtSignal()
    xps_profile_requested = pyqtSignal()
    line_slice_requested = pyqtSignal()
    alignment_requested = pyqtSignal()
    automatic_alignment_requested = pyqtSignal()
    apply_saved_drift_requested = pyqtSignal()
    restore_requested = pyqtSignal()
    manual_drift_enabled_toggled = pyqtSignal(bool)
    manual_anchor_requested = pyqtSignal()
    manual_drift_image_requested = pyqtSignal()
    manual_cascade_requested = pyqtSignal()
    manual_click_drift_toggled = pyqtSignal(bool)
    linear_drift_requested = pyqtSignal()
    save_global_reference_requested = pyqtSignal()
    show_global_reference_toggled = pyqtSignal(bool)
    global_reference_drift_requested = pyqtSignal()
    calculate_xmcd_requested = pyqtSignal()
    interactive_xmcd_requested = pyqtSignal()
    sum_rules_requested = pyqtSignal()
    xmcd_combinations_requested = pyqtSignal()
    split_stack_xmcd_requested = pyqtSignal()
    random_sample_xmcd_requested = pyqtSignal()
    xmld_fit_requested = pyqtSignal()
    xmld_inspect_requested = pyqtSignal()
    domain_segmentation_requested = pyqtSignal()
    domain_polar_plot_requested = pyqtSignal()
    angle_histogram_requested = pyqtSignal()
    rgb_composite_requested = pyqtSignal()
    stxm_od_requested = pyqtSignal()
    stxm_map_requested = pyqtSignal()
    stxm_spectrum_requested = pyqtSignal()
    combination_metadata_toggled = pyqtSignal(bool)
    average_stack_requested = pyqtSignal()
    average_delete_stack_requested = pyqtSignal()
    flip_stack_requested = pyqtSignal()
    fft_requested = pyqtSignal()
    # 4D data (Chunks group).
    extract_chunks_requested = pyqtSignal()
    split_chunks_requested = pyqtSignal()
    remove_chunks_requested = pyqtSignal()
    swap_chunks_requested = pyqtSignal()
    average_chunks_requested = pyqtSignal()
    sum_chunks_requested = pyqtSignal()
    t_profile_requested = pyqtSignal()
    tz_map_requested = pyqtSignal()
    combine_chunks_requested = pyqtSignal()
    rotate_axes_requested = pyqtSignal()
    bin_image_requested = pyqtSignal()
    resample_image_requested = pyqtSignal()
    rgb_to_grayscale_requested = pyqtSignal()
    grayscale_to_rgb_requested = pyqtSignal()
    normalize_by_image_requested = pyqtSignal()
    normalize_by_line_requested = pyqtSignal()
    normalize_by_stack_requested = pyqtSignal()
    centre_histogram_requested = pyqtSignal()
    rotate_image_requested = pyqtSignal()
    image_calculation_requested = pyqtSignal()
    interactive_image_calculation_requested = pyqtSignal()
    remove_background_requested = pyqtSignal()
    flatten_background_requested = pyqtSignal()
    filter_image_requested = pyqtSignal()
    threshold_image_requested = pyqtSignal()
    fft_filter_requested = pyqtSignal()
    detect_edges_requested = pyqtSignal()
    insert_images_requested = pyqtSignal()
    append_images_requested = pyqtSignal()
    unpack_to_source_requested = pyqtSignal()
    save_layer_requested = pyqtSignal()
    remove_images_requested = pyqtSignal()
    extract_images_requested = pyqtSignal()
    extract_images_to_folder_requested = pyqtSignal()
    partition_stack_requested = pyqtSignal()
    partition_image_requested = pyqtSignal()
    save_roi_view_requested = pyqtSignal()
    apply_roi_view_requested = pyqtSignal(bool)
    save_image_display_defaults_requested = pyqtSignal()
    apply_image_display_defaults_requested = pyqtSignal()
    linked_view_requested = pyqtSignal()
    rotate_image_from_metadata_requested = pyqtSignal()
    measure_distance_requested = pyqtSignal()
    measure_angle_requested = pyqtSignal()
    measurement_stopped_requested = pyqtSignal()
    mark_distance_requested = pyqtSignal()
    mark_angle_requested = pyqtSignal()
    edit_measurement_markings_toggled = pyqtSignal(bool)
    clear_measurement_markings_requested = pyqtSignal()
    set_measurement_scale_requested = pyqtSignal()
    reciprocal_measurement_toggled = pyqtSignal(bool)
    inverse_two_pi_toggled = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backup_available = False
        self._manual_enabled = False
        self._manual_anchor_set = False
        self._linear_drift_pending = False
        self._global_reference_set = False
        self._global_reference_visible = False
        self._roi_view_saved = False
        self._image_display_defaults_available = False
        self._saved_drift_available = False
        self._linked_view_active = False
        self.tabs = QTabWidget()
        content_pages = {
            "profilers": (
                self._build_profilers_tab(),
                "Profilers",
                "Profiler operations apply to the image window most recently brought to the front.",
            ),
            "drift": (
                self._build_drift_tab(),
                "Drift",
                "With Use ROI enabled, the transform is estimated from the rectangular ROI and then applied to the complete stack. An _undo backup is created automatically before correction. Manual mode: place the crosshair on a feature and set the anchor; a global reference can be reused on another image or compatible stack.",
            ),
            "image_processing": (
                self._build_image_operations_tab(),
                "Processing",
                "Layer lists use 0-based entries such as 0,3,5-8. For removal, a single number means how many layers to remove starting at the currently displayed image. Background operations modify the active dataset and retain an _undo backup.",
            ),
            "explore_images": (
                self._build_explore_images_tab(),
                "Explore",
                "Saved views and linked views use calibrated axis coordinates. Linked windows must use matching X and Y units. Press Linked view again while either linked window is active to unlink them.",
            ),
            "xmcd": (
                self._build_xmcd_tab(),
                "Magnetism",
                "Standard XMC(L)D uses two equally shaped image datasets selected in the Data Browser or, when none are selected, the front graph of a two-layer stack (w1 = layer 0, w2 = layer 1); interactive XMCD accepts two equally shaped single images. Combinations and XMLD fitting operate on one selected image stack. Domain segmentation uses the active displayed image. Domain polar plots pair equal-shaped angle and radius datasets pixel by pixel.",
            ),
            "stxm": (
                self._build_stxm_tab(),
                "STXM",
                "Transmission (STXM) stacks: the optical density OD = −ln(I/I₀) with I₀ from an ROI on an empty area, a value or a dataset; element maps OD(on-edge) − OD(pre-edge); the OD spectrum of an ROI; an RGB composite of maps.",
            ),
        }
        self.tab_pages = {
            panel_id: (self._scrollable_page(content), title)
            for panel_id, (content, title, _tooltip) in content_pages.items()
        }
        # The 4D data processing panel has its own window (Operations > 4D
        # data processing; FourDProcessingWindow), not a tab. It is built here
        # so that it follows the same active target as the tabs.
        self.four_d_page = self._scrollable_page(self._build_four_d_panel())
        self.four_d_page.setToolTip(
            "Operations on the chunks (t) of the 4D dataset in the front "
            "image window. Chunk lists use 0-based entries such as 0,3,5-8. "
            "Combine stacks → 4D joins the 3D stacks selected in the Data "
            "Browser."
        )
        self.tab_tooltips = {
            panel_id: tooltip
            for panel_id, (_content, _title, tooltip) in content_pages.items()
        }
        for panel_id, (page, title) in self.tab_pages.items():
            index = self.tabs.addTab(page, title)
            page.setToolTip(self.tab_tooltips.get(panel_id, ""))
            self.tabs.setTabToolTip(index, page.toolTip())
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.btn_search_commands = QPushButton(
            "Search commands…   "
            + QKeySequence("Ctrl+K").toString(
                QKeySequence.SequenceFormat.NativeText
            )
        )
        self.btn_search_commands.setToolTip(
            "Find and run any athina command by name"
        )
        set_button_role(self.btn_search_commands, "neutral", padding="3px 10px")
        set_icon(self.btn_search_commands, "search", size=15)
        self.btn_search_commands.clicked.connect(
            self.command_palette_requested
        )
        search_row = QHBoxLayout()
        search_row.setContentsMargins(6, 6, 6, 2)
        search_row.addWidget(self.btn_search_commands, stretch=1)
        layout.addLayout(search_row)
        layout.addWidget(self.tabs)
        self.set_active_target(None, None)
        self.set_roi_view_saved(False)
        self.set_image_display_defaults_available(False)
        self.set_saved_drift_available(False)

    @staticmethod
    def _scrollable_page(content: QWidget) -> QScrollArea:
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setMinimumSize(0, 0)
        page.setToolTip(content.toolTip())
        page.setFrameShape(QScrollArea.Shape.NoFrame)
        page.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        page.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        page.setWidget(content)
        return page

    @staticmethod
    def _compact_action_button(
        button: QPushButton,
        *,
        text: str | None = None,
        tooltip: str | None = None,
        expand: bool = False,
    ) -> QPushButton:
        if text is not None:
            button.setText(text)
        if tooltip is None:
            tooltip = button.toolTip() or button.text()
        button.setToolTip(tooltip)
        button.setProperty("base_tooltip", tooltip)
        button.setMinimumWidth(0)
        button.setSizePolicy(
            (
                QSizePolicy.Policy.Expanding
                if expand
                else QSizePolicy.Policy.Maximum
            ),
            QSizePolicy.Policy.Fixed,
        )
        button.setMaximumWidth(16777215 if expand else 150)
        button.setMinimumHeight(24)
        button.setMaximumHeight(32)
        return button

    def _compact_group(
        self,
        title: str,
        rows: list[tuple[QWidget, ...]],
    ) -> QGroupBox:
        """A titled group of compact buttons, two per row (one alone spans
        the row)."""
        group = QGroupBox(title)
        group_layout = QGridLayout(group)
        group_layout.setContentsMargins(8, 6, 8, 8)
        group_layout.setHorizontalSpacing(8)
        group_layout.setVerticalSpacing(6)
        group_layout.setColumnStretch(0, 1)
        group_layout.setColumnStretch(1, 1)
        for row_widgets in rows:
            row_index = group_layout.rowCount()
            visible_widgets = row_widgets[:2]
            for column, widget in enumerate(visible_widgets):
                if isinstance(widget, QPushButton):
                    self._compact_action_button(widget, expand=True)
                column_span = 2 if len(visible_widgets) == 1 else 1
                group_layout.addWidget(
                    widget,
                    row_index,
                    column,
                    1,
                    column_span,
                )
        return group

    @staticmethod
    def _button_role(button: QPushButton, role: str | None) -> None:
        """Apply a semantic theme role with the panel's compact metrics."""
        set_button_role(button, role, padding="2px 8px")

    @staticmethod
    def _button_state(
        button: QPushButton,
        on: bool,
        *,
        off_role: str | None = "neutral",
    ) -> None:
        """Accent tint when a state is set; neutral otherwise."""
        set_button_state(button, on, off_role=off_role, padding="2px 8px")

    def detach_tab(self, panel_id: str) -> QWidget | None:
        entry = self.tab_pages.get(str(panel_id))
        if entry is None:
            return None
        page, _title = entry
        index = self.tabs.indexOf(page)
        if index >= 0:
            self.tabs.removeTab(index)
            page.setParent(None)
        return page

    def attach_tab(self, panel_id: str) -> None:
        entry = self.tab_pages.get(str(panel_id))
        if entry is None:
            return
        page, title = entry
        if self.tabs.indexOf(page) >= 0:
            return
        ordered_ids = list(self.tab_pages)
        target_position = sum(
            self.tabs.indexOf(self.tab_pages[key][0]) >= 0
            for key in ordered_ids[: ordered_ids.index(str(panel_id))]
        )
        self.tabs.insertTab(target_position, page, title)
        self.tabs.setTabToolTip(
            target_position,
            self.tab_tooltips.get(str(panel_id), page.toolTip()),
        )

    def attach_all_tabs(self) -> None:
        for panel_id in self.tab_pages:
            self.attach_tab(panel_id)

    def select_tab(self, panel_id: str) -> bool:
        entry = self.tab_pages.get(str(panel_id))
        if entry is None:
            return False
        page, _title = entry
        index = self.tabs.indexOf(page)
        if index < 0:
            return False
        self.tabs.setCurrentIndex(index)
        return True

    def _build_profilers_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_profile_target = QLabel("Target: no active image window")
        self.lbl_profile_target.setWordWrap(True)
        set_label_role(self.lbl_profile_target, "heading")

        self.chk_profile_roi = QCheckBox("Set Rectangular ROI")
        self.chk_line_roi = QCheckBox("Set Line ROI")
        self.chk_profile_roi.hide()
        self.chk_line_roi.hide()
        draw_group = QGroupBox("ROI Draw")
        draw_layout = QGridLayout(draw_group)
        draw_layout.setContentsMargins(8, 8, 8, 8)
        draw_layout.setHorizontalSpacing(6)
        draw_layout.setVerticalSpacing(6)
        self.draw_button_group = QButtonGroup(self)
        self.draw_button_group.setExclusive(True)
        self.draw_shape_buttons: dict[str, QPushButton] = {}
        for row, modes in enumerate(
            (
                (
                    ("line", "Line"),
                    ("rectangle", "Rectangle"),
                    ("circle", "Circle"),
                ),
                (
                    ("ellipse", "Ellipse"),
                    ("polygon", "Polygon"),
                    ("clear", "Clear"),
                ),
            )
        ):
            for column, (mode, label) in enumerate(modes):
                button = self._compact_action_button(
                    QPushButton(label),
                    tooltip=(
                        "Clear the active drawing selection."
                        if mode == "clear"
                        else f"Draw a {label.lower()} selection."
                    ),
                    expand=True,
                )
                button.setMinimumHeight(26)
                if mode != "clear":
                    button.setCheckable(True)
                    self.draw_button_group.addButton(button)
                setattr(self, f"btn_draw_{mode}", button)
                button.clicked.connect(
                    lambda _checked=False, key=mode: (
                        self._request_draw_mode(key)
                    )
                )
                self.draw_shape_buttons[mode] = button
                draw_layout.addWidget(button, row, column)
        self.cmb_zprofile_stat = QComboBox()
        self.cmb_zprofile_stat.addItem("Mean value", userData="mean")
        self.cmb_zprofile_stat.addItem("Summed ROI intensity", userData="sum")
        self.btn_z_profile = QPushButton("Plot z-profile")
        z_profile_group = QGroupBox("Z-profile")
        z_profile_layout = QVBoxLayout(z_profile_group)
        z_profile_layout.setContentsMargins(8, 8, 8, 8)
        z_profile_layout.setSpacing(6)
        z_profile_layout.addWidget(self.cmb_zprofile_stat)
        z_profile_layout.addWidget(self.btn_z_profile)

        self.btn_line_profile = QPushButton("Plot line profile")
        self.btn_xps_profile = QPushButton("Plot XPS profile")
        self.btn_line_slice = QPushButton("Plot plane profile")
        layout.addWidget(self.lbl_profile_target)
        layout.addSpacing(8)
        layout.addWidget(draw_group)
        layout.addWidget(self.chk_profile_roi)
        layout.addWidget(z_profile_group)
        layout.addSpacing(8)
        layout.addWidget(self.chk_line_roi)
        layout.addWidget(self.btn_line_profile)
        layout.addWidget(self.btn_line_slice)
        layout.addWidget(self.btn_xps_profile)
        layout.addStretch()

        self.chk_profile_roi.toggled.connect(self.show_roi_toggled)
        self.chk_line_roi.toggled.connect(self.line_roi_toggled)
        self.btn_z_profile.clicked.connect(self.z_profile_requested)
        self.btn_line_profile.clicked.connect(self.line_profile_requested)
        self.btn_xps_profile.clicked.connect(self.xps_profile_requested)
        self.btn_line_slice.clicked.connect(self.line_slice_requested)
        return tab

    def select_draw_mode(self, mode: str, *, emit: bool = False) -> None:
        mode_key = str(mode).strip().lower()
        self._set_draw_button_state(mode_key)
        if emit:
            self.draw_mode_requested.emit(mode_key)

    def _set_draw_button_state(self, mode: str | None) -> None:
        mode_key = str(mode or "").strip().lower()
        self.draw_button_group.setExclusive(False)
        try:
            for key, button in self.draw_shape_buttons.items():
                if key == "clear":
                    continue
                selected = key == mode_key
                button.blockSignals(True)
                button.setChecked(selected)
                button.blockSignals(False)
                self._button_state(button, selected, off_role=None)
        finally:
            self.draw_button_group.setExclusive(True)

    def _request_draw_mode(self, mode: str) -> None:
        mode_key = str(mode).strip().lower()
        if mode_key == "clear":
            self._set_draw_button_state(None)
        else:
            self._set_draw_button_state(mode_key)
        self.draw_mode_requested.emit(str(mode))

    def _build_drift_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_drift_target = QLabel("Target: no active image window")
        self.lbl_drift_target.setWordWrap(True)
        set_label_role(self.lbl_drift_target, "heading")

        automatic_group = QGroupBox("Automatic drift correction")
        automatic_layout = QVBoxLayout(automatic_group)
        method_layout = QVBoxLayout()
        self.radio_registration = QRadioButton("Registration")
        self.radio_registration.setToolTip("Image registration")
        self.radio_feature_registration = QRadioButton("Feature")
        self.radio_feature_registration.setToolTip("Feature registration")
        self.radio_correlation = QRadioButton("Correlation")
        self.radio_phase = QRadioButton("Phase")
        self.radio_phase.setToolTip("Phase correlation")
        self.radio_correlation.setChecked(True)
        self.alignment_method_group = QButtonGroup(self)
        for button in (
            self.radio_registration,
            self.radio_feature_registration,
            self.radio_correlation,
            self.radio_phase,
        ):
            self.alignment_method_group.addButton(button)
        method_row = QHBoxLayout()
        method_row.addWidget(self.radio_registration)
        method_row.addWidget(self.radio_feature_registration)
        method_layout.addLayout(method_row)
        method_row_2 = QHBoxLayout()
        method_row_2.addWidget(self.radio_correlation)
        method_row_2.addWidget(self.radio_phase)
        method_layout.addLayout(method_row_2)

        options_form = QFormLayout()
        self.spin_reference = QSpinBox()
        self.spin_reference.setMinimum(0)
        self.spin_upsample = QSpinBox()
        self.spin_upsample.setRange(1, 100)
        self.spin_upsample.setValue(10)
        self.spin_workers = QSpinBox()
        self.spin_workers.setMinimum(1)
        self.spin_auto_roi_count = QSpinBox()
        self.spin_auto_roi_count.setRange(1, 12)
        self.spin_auto_roi_count.setValue(5)
        for spin in (
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.spin_auto_roi_count,
        ):
            spin.setMinimumWidth(0)
            spin.setFixedWidth(86)
            set_themed_style(spin, "disabled_spinbox")
        self.chk_alignment_roi = QCheckBox("Use ROI")
        self.chk_alignment_roi.setToolTip(
            "Estimate drift from the active image window's rectangular ROI."
        )
        self.chk_cumulative_alignment = QCheckBox("Cumulative")
        self.chk_cumulative_alignment.setToolTip(
            "Estimate each step against the neighboring frame and compose "
            "the transforms back to the reference frame. This helps when "
            "contrast changes gradually across a stack."
        )
        set_label_role(self.chk_cumulative_alignment, "heading")
        self.chk_allow_rotation = QCheckBox("Allow rotation")
        self.chk_allow_scale = QCheckBox("Allow scale")
        self.chk_allow_skew = QCheckBox("Allow skew")
        self.chk_save_drift_metadata = QCheckBox("Save drift metadata")
        self.chk_save_drift_metadata.setToolTip(
            "Save drift corrections in dataset metadata"
        )
        self.chk_save_drift_metadata.setChecked(True)
        self.btn_apply_saved_drift = QPushButton(
            "Apply saved drift correction"
        )
        self.btn_apply_saved_drift.setToolTip(
            "Use correction matrices stored in the selected Data Browser "
            "dataset on the active image stack."
        )
        options_form.addRow("Reference frame", self.spin_reference)
        options_form.addRow("Phase upsample", self.spin_upsample)
        options_form.addRow("Worker threads", self.spin_workers)
        options_form.addRow("Auto ROI count", self.spin_auto_roi_count)

        self.btn_align = QPushButton("Drift correction")
        self._compact_action_button(
            self.btn_align,
            text="Drift",
            tooltip="Drift correction",
            expand=True,
        )
        self._button_role(self.btn_align, "primary")
        self.btn_auto_align = QPushButton("Auto drift correction")
        self._compact_action_button(
            self.btn_auto_align,
            text="Auto drift",
            tooltip="Auto drift correction",
            expand=True,
        )
        self.btn_auto_align.setToolTip(
            "Find several stable feature-rich ROIs automatically, combine "
            "their drift estimates, and apply the correction to the complete "
            "stack."
        )
        self._button_role(self.btn_auto_align, "neutral")
        self.progress_align = QProgressBar()
        self.progress_align.setRange(0, 100)
        self.progress_align.setValue(0)
        self.progress_align.setFormat("Idle")
        automatic_layout.addLayout(method_layout)
        automatic_layout.addSpacing(8)
        automatic_layout.addLayout(options_form)
        alignment_option_row = QHBoxLayout()
        alignment_option_row.addWidget(self.chk_alignment_roi)
        alignment_option_row.addWidget(self.chk_cumulative_alignment)
        automatic_layout.addLayout(alignment_option_row)
        transform_option_row = QHBoxLayout()
        transform_option_row.addWidget(self.chk_allow_rotation)
        transform_option_row.addWidget(self.chk_allow_scale)
        transform_option_row.addWidget(self.chk_allow_skew)
        automatic_layout.addLayout(transform_option_row)
        automatic_layout.addWidget(self.chk_save_drift_metadata)
        self._compact_action_button(
            self.btn_apply_saved_drift,
            text="Apply saved",
            tooltip="Apply saved drift correction",
            expand=True,
        )
        automatic_action_row = QHBoxLayout()
        automatic_action_row.setSpacing(4)
        automatic_action_row.addWidget(self.btn_align)
        automatic_action_row.addWidget(self.btn_auto_align)
        automatic_action_row.addWidget(self.btn_apply_saved_drift)
        automatic_layout.addLayout(automatic_action_row)
        automatic_layout.addWidget(self.progress_align)

        manual_group = QGroupBox("Manual drift correction")
        manual_layout = QVBoxLayout(manual_group)
        self.btn_manual_drift = QPushButton(
            "Enable manual drift correction"
        )
        self._compact_action_button(
            self.btn_manual_drift,
            text="Manual drift",
            tooltip="Enable manual drift correction",
            expand=True,
        )
        self.btn_manual_drift.setCheckable(True)
        self.btn_set_manual_anchor = QPushButton("Set anchor")
        self._compact_action_button(
            self.btn_set_manual_anchor,
            text="Anchor",
            tooltip="Set anchor",
            expand=True,
        )
        self.btn_drift_image = QPushButton("Drift image")
        self._compact_action_button(self.btn_drift_image, expand=True)
        self.btn_cascade_drift = QPushButton("Cascade drift")
        self._compact_action_button(
            self.btn_cascade_drift,
            text="Cascade",
            tooltip="Cascade drift",
            expand=True,
        )
        self.chk_manual_subpixel = QCheckBox("Subpixel correction")
        self.chk_manual_subpixel.setChecked(True)
        self.chk_manual_subpixel.setToolTip(
            "Apply fractional-pixel shifts. Untick to round manual drift "
            "corrections to the nearest whole pixel."
        )
        self.chk_click_drift = QCheckBox("Click + advance")
        self.chk_click_drift.setToolTip("Click to drift and advance")
        self.btn_linear_drift = QPushButton("Linear Drift correction")
        self._compact_action_button(
            self.btn_linear_drift,
            text="Linear drift",
            tooltip="Linear Drift correction",
            expand=True,
        )
        global_reference_row = QHBoxLayout()
        self.btn_save_global_reference = QPushButton(
            "Save global reference"
        )
        self._compact_action_button(
            self.btn_save_global_reference,
            text="Save ref",
            tooltip="Save global reference",
            expand=True,
        )
        self.btn_show_global_reference = QPushButton(
            "Show global reference"
        )
        self._compact_action_button(
            self.btn_show_global_reference,
            text="Show ref",
            tooltip="Show global reference",
            expand=True,
        )
        self.btn_show_global_reference.setCheckable(True)
        global_reference_row.addWidget(self.btn_save_global_reference)
        global_reference_row.addWidget(self.btn_show_global_reference)
        global_drift_row = QHBoxLayout()
        self.cmb_global_drift_scope = QComboBox()
        self.cmb_global_drift_scope.addItem(
            "Whole stack",
            userData="stack",
        )
        self.cmb_global_drift_scope.addItem(
            "Current image",
            userData="image",
        )
        self.btn_global_reference_drift = QPushButton(
            "Drift wrt global reference"
        )
        self._compact_action_button(
            self.btn_global_reference_drift,
            text="Drift to ref",
            tooltip="Drift wrt global reference",
            expand=True,
        )
        global_drift_row.addWidget(self.cmb_global_drift_scope)
        global_drift_row.addWidget(self.btn_global_reference_drift)
        manual_mode_row = QHBoxLayout()
        manual_mode_row.setSpacing(6)
        manual_mode_row.addWidget(self.btn_manual_drift)
        manual_mode_row.addWidget(self.btn_set_manual_anchor)
        manual_layout.addLayout(manual_mode_row)
        manual_layout.addWidget(self.chk_manual_subpixel)
        self.lbl_manual_hint = QLabel(
            "Turn on Manual drift and click matching features. Drift, "
            "cascade, linear-drift and reference tools appear here."
        )
        self.lbl_manual_hint.setWordWrap(True)
        set_label_role(self.lbl_manual_hint, "hint")
        manual_layout.addWidget(self.lbl_manual_hint)
        # Tools that only work while manual drift is on stay hidden until
        # then, so the panel shows what can be done now.
        self.manual_tools = QWidget()
        manual_tools_layout = QVBoxLayout(self.manual_tools)
        manual_tools_layout.setContentsMargins(0, 0, 0, 0)
        manual_apply_row = QHBoxLayout()
        manual_apply_row.setSpacing(6)
        manual_apply_row.addWidget(self.btn_drift_image)
        manual_apply_row.addWidget(self.btn_cascade_drift)
        manual_tools_layout.addLayout(manual_apply_row)
        manual_tools_layout.addWidget(self.chk_click_drift)
        manual_tools_layout.addWidget(self.btn_linear_drift)
        manual_tools_layout.addLayout(global_reference_row)
        manual_tools_layout.addLayout(global_drift_row)
        manual_layout.addWidget(self.manual_tools)
        self.manual_tools.hide()

        recovery_group = QGroupBox("Backup recovery")
        recovery_layout = QVBoxLayout(recovery_group)
        self.btn_restore = QPushButton("Restore from backup")
        self._compact_action_button(
            self.btn_restore,
            tooltip="Restore from backup",
            expand=True,
        )
        self.btn_restore.setToolTip(
            "Restore the active drift-corrected dataset from its automatic "
            "_undo backup."
        )
        recovery_row = QHBoxLayout()
        recovery_row.addWidget(self.btn_restore, stretch=1)
        recovery_layout.addLayout(recovery_row)

        layout.addWidget(self.lbl_drift_target)
        layout.addSpacing(8)
        layout.addWidget(automatic_group)
        layout.addWidget(manual_group)
        layout.addWidget(recovery_group)
        layout.addStretch()

        self.radio_registration.toggled.connect(
            self._update_registration_controls
        )
        self.radio_feature_registration.toggled.connect(
            self._update_registration_controls
        )
        self.chk_alignment_roi.toggled.connect(
            self.alignment_roi_toggled
        )
        self.btn_align.clicked.connect(self.alignment_requested)
        self.btn_auto_align.clicked.connect(
            self.automatic_alignment_requested
        )
        self.btn_apply_saved_drift.clicked.connect(
            self.apply_saved_drift_requested
        )
        self.btn_restore.clicked.connect(self.restore_requested)
        self.btn_manual_drift.toggled.connect(
            self.manual_drift_enabled_toggled
        )
        self.btn_set_manual_anchor.clicked.connect(
            self.manual_anchor_requested
        )
        self.btn_drift_image.clicked.connect(
            self.manual_drift_image_requested
        )
        self.btn_cascade_drift.clicked.connect(
            self.manual_cascade_requested
        )
        self.chk_click_drift.toggled.connect(
            self.manual_click_drift_toggled
        )
        self.btn_linear_drift.clicked.connect(
            self.linear_drift_requested
        )
        self.btn_save_global_reference.clicked.connect(
            self.save_global_reference_requested
        )
        self.btn_show_global_reference.toggled.connect(
            self.show_global_reference_toggled
        )
        self.btn_global_reference_drift.clicked.connect(
            self.global_reference_drift_requested
        )
        self._update_manual_anchor_style()
        self._update_manual_enable_style()
        self._update_registration_controls()
        return tab

    def _build_image_operations_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_operations_target = QLabel(
            "Target: no active image window"
        )
        self.lbl_operations_target.setWordWrap(True)
        set_label_role(self.lbl_operations_target, "heading")
        self.btn_insert_images = QPushButton("Insert before layer")
        self._compact_action_button(
            self.btn_insert_images,
            text="Insert",
            tooltip="Insert before layer",
        )
        self.btn_append_images = QPushButton("Append to stack")
        self._compact_action_button(
            self.btn_append_images,
            text="Append",
            tooltip="Append to stack",
        )
        self.btn_remove_images = QPushButton("Remove")
        self.btn_operations_restore = QPushButton("Restore from backup")
        self._compact_action_button(
            self.btn_operations_restore,
            tooltip="Restore from backup",
            expand=True,
        )
        self.btn_average_stack = QPushButton("Average stack")
        self.btn_average_delete_stack = QPushButton("Avg+del stack")
        self._button_role(self.btn_average_delete_stack, "danger")
        self.btn_flip_stack = QPushButton("Flip stack")
        self.btn_rotate_axes = QPushButton("Rotate axes")
        self.btn_bin_image = QPushButton("Binning")
        self.btn_resample_image = QPushButton("Resampling")
        self.btn_rgb_to_grayscale = QPushButton("RGB → Grayscale")
        self._compact_action_button(
            self.btn_rgb_to_grayscale,
            text="RGB → Gray",
            tooltip="RGB → Grayscale",
        )
        self.btn_grayscale_to_rgb = QPushButton(
            "Grayscale → RGB (false colour)"
        )
        self._compact_action_button(
            self.btn_grayscale_to_rgb,
            text="Gray → RGB",
            tooltip="Grayscale → RGB (false colour)",
        )
        self.btn_rgb_to_grayscale.setToolTip(
            "Convert a legacy three-layer RGB or four-layer RGBA dataset "
            "to one scientific luminance image. RGB TIFF imports are "
            "converted automatically."
        )
        self.btn_grayscale_to_rgb.setToolTip(
            "Apply a false-colour map to the active grayscale display. "
            "The numerical image remains unchanged."
        )
        self.btn_normalize_by_image = QPushButton("Normalise by image")
        self._compact_action_button(
            self.btn_normalize_by_image,
            text="Normalise by image",
            tooltip="Normalise by image",
        )
        self.btn_normalize_by_line = QPushButton("Normalise by line")
        self._compact_action_button(
            self.btn_normalize_by_line,
            text="Normalise by line",
            tooltip="Normalise by line",
        )
        self.btn_normalize_by_stack = QPushButton("Normalise by stack")
        self._compact_action_button(
            self.btn_normalize_by_stack,
            text="Normalise by stack",
            tooltip=(
                "Divide the active stack by the stack selected in the Data "
                "Browser: layer by layer, by one of its layers, or by the "
                "average of a range of its layers. Makes <name>_norm_stack."
            ),
        )
        self.btn_centre_histogram = QPushButton("Centre histogram")
        self._compact_action_button(
            self.btn_centre_histogram,
            text="Centre histogram",
            tooltip=(
                "Subtract from each layer the centre of a Gaussian fitted to "
                "its histogram, so XMCD/XMLD images are symmetric about "
                "zero. Changes the dataset; Restore from backup undoes it."
            ),
        )
        self.btn_interactive_image_calculation = QPushButton(
            "Interactive calculation"
        )
        self._compact_action_button(
            self.btn_interactive_image_calculation,
            text="Interactive",
            tooltip="Interactive calculation",
        )
        self.btn_image_calculation = QPushButton("Calculate")
        self._compact_action_button(
            self.btn_image_calculation,
            text="Calculate",
            tooltip="Calculate an expression from two selected datasets",
        )
        self.btn_remove_background = QPushButton("Remove background")
        self._compact_action_button(
            self.btn_remove_background,
            text="Background",
            tooltip="Remove background",
        )
        self.btn_flatten_background = QPushButton(
            "Flatten background"
        )
        self._compact_action_button(
            self.btn_flatten_background,
            text="Flatten",
            tooltip="Flatten background",
        )
        self.btn_filter_image = QPushButton("Filter")
        self.btn_threshold_image = QPushButton("Threshold")
        self.btn_fft_filter = QPushButton("FFT filtering")
        self.btn_fft_filter.setToolTip(
            "Open an interactive Fourier-domain mask editor for the "
            "image selected in the Data Browser."
        )
        self.btn_detect_edges = QPushButton("Edge detection")
        self._compact_action_button(
            self.btn_detect_edges,
            text="Edges",
            tooltip="Edge detection",
        )
        self.btn_extract_images = QPushButton("Extract range")
        self.btn_extract_images_to_folder = QPushButton("Extract to folder")
        self.btn_save_layer = QPushButton("Save layer")
        self.btn_unpack_to_source = QPushButton("Unpack to source")
        self.chk_operations_roi = QCheckBox("Set Rectangular ROI")
        self.btn_partition_stack = QPushButton("Partition wave")
        self.btn_partition_stack.setToolTip(
            "Crop every layer to the marquee (or, without a marquee, the "
            "rectangle ROI) into a new image, trimmed to an even number of "
            "rows and columns."
        )
        self.btn_fft = QPushButton("FFT")
        self.btn_fft.setToolTip(
            "FFT (⇧F): the magnitude of the Fourier transform of the image, "
            "or of every layer of a stack, as a new dataset <name>_fft; zero "
            "frequency in the centre, axes in 1/(x and y units)."
        )
        self.btn_rotate_image = QPushButton("Rotate image…")
        self.btn_rotate_image.setToolTip(
            "Rotate the image or stack by any angle, with a live preview; "
            "save a rotated copy (<name>_rot) or overwrite the dataset."
        )
        self.btn_partition_image = QPushButton("Partition layer")
        self.btn_partition_image.setToolTip(
            "Like Partition wave, but only the layer shown in the image window."
        )
        compact_group = self._compact_group

        layout.setSpacing(6)
        layout.addWidget(self.lbl_operations_target)
        layout.addWidget(
            compact_group(
                "Stacks",
                [
                    (self.btn_insert_images, self.btn_append_images),
                    (
                        self.btn_extract_images,
                        self.btn_extract_images_to_folder,
                    ),
                    (self.btn_save_layer, self.btn_remove_images),
                    (self.btn_operations_restore,),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Stack/image operations",
                [
                    (self.btn_average_stack, self.btn_average_delete_stack),
                    (self.btn_flip_stack, self.btn_rotate_axes),
                    (self.btn_bin_image, self.btn_resample_image),
                    (self.btn_partition_stack, self.btn_partition_image),
                    (self.btn_fft, self.btn_rotate_image),
                    (self.chk_operations_roi,),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Unpack",
                [
                    (self.btn_unpack_to_source,),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Normalise / calculate",
                [
                    (self.btn_normalize_by_image, self.btn_normalize_by_line),
                    (self.btn_normalize_by_stack, self.btn_centre_histogram),
                    (
                        self.btn_image_calculation,
                        self.btn_interactive_image_calculation,
                    ),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Background / filters",
                [
                    (self.btn_remove_background, self.btn_flatten_background),
                    (self.btn_filter_image, self.btn_threshold_image),
                    (self.btn_fft_filter, self.btn_detect_edges),
                ],
            )
        )
        layout.addStretch()

        self.btn_average_stack.clicked.connect(self.average_stack_requested)
        self.btn_average_delete_stack.clicked.connect(
            self.average_delete_stack_requested
        )
        self.btn_insert_images.clicked.connect(self.insert_images_requested)
        self.btn_append_images.clicked.connect(self.append_images_requested)
        self.btn_operations_restore.clicked.connect(self.restore_requested)
        self.btn_flip_stack.clicked.connect(self.flip_stack_requested)
        self.btn_fft.clicked.connect(self.fft_requested)
        self.btn_rotate_axes.clicked.connect(self.rotate_axes_requested)
        self.btn_bin_image.clicked.connect(self.bin_image_requested)
        self.btn_resample_image.clicked.connect(
            self.resample_image_requested
        )
        self.btn_rgb_to_grayscale.clicked.connect(
            self.rgb_to_grayscale_requested
        )
        self.btn_grayscale_to_rgb.clicked.connect(
            self.grayscale_to_rgb_requested
        )
        self.btn_image_calculation.clicked.connect(
            self.image_calculation_requested
        )
        self.btn_normalize_by_image.clicked.connect(
            self.normalize_by_image_requested
        )
        self.btn_normalize_by_line.clicked.connect(
            self.normalize_by_line_requested
        )
        self.btn_normalize_by_stack.clicked.connect(
            self.normalize_by_stack_requested
        )
        self.btn_centre_histogram.clicked.connect(
            self.centre_histogram_requested
        )
        self.btn_rotate_image.clicked.connect(self.rotate_image_requested)
        self.btn_interactive_image_calculation.clicked.connect(
            self.interactive_image_calculation_requested
        )
        self.btn_remove_background.clicked.connect(
            self.remove_background_requested
        )
        self.btn_flatten_background.clicked.connect(
            self.flatten_background_requested
        )
        self.btn_filter_image.clicked.connect(self.filter_image_requested)
        self.btn_threshold_image.clicked.connect(
            self.threshold_image_requested
        )
        self.btn_fft_filter.clicked.connect(self.fft_filter_requested)
        self.btn_detect_edges.clicked.connect(self.detect_edges_requested)
        self.btn_remove_images.clicked.connect(self.remove_images_requested)
        self.btn_extract_images.clicked.connect(self.extract_images_requested)
        self.btn_extract_images_to_folder.clicked.connect(
            self.extract_images_to_folder_requested
        )
        self.btn_save_layer.clicked.connect(self.save_layer_requested)
        self.btn_unpack_to_source.clicked.connect(
            self.unpack_to_source_requested
        )
        self.chk_operations_roi.toggled.connect(self.show_roi_toggled)
        self.btn_partition_stack.clicked.connect(
            self.partition_stack_requested
        )
        self.btn_partition_image.clicked.connect(
            self.partition_image_requested
        )
        return tab

    def _build_four_d_panel(self) -> QWidget:
        """The 4D data processing panel: operations on the chunk axis ``t``."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title = QLabel("4D data processing")
        set_label_role(title, "title")
        self.lbl_four_d_target = QLabel("Target: no active image window")
        self.lbl_four_d_target.setWordWrap(True)
        set_label_role(self.lbl_four_d_target, "heading")
        self.btn_extract_chunks = QPushButton("Extract chunk")
        self.btn_extract_chunks.setToolTip(
            "Copy chunks into a new dataset: one chunk gives a 3D stack, "
            "several a 4D dataset."
        )
        self.btn_split_chunks = QPushButton("Split to folder")
        self.btn_split_chunks.setToolTip(
            "Every chunk as its own 3D stack, in a new folder."
        )
        self.btn_remove_chunks = QPushButton("Remove chunks")
        self.btn_remove_chunks.setToolTip(
            "Remove chunks from the dataset (a backup is kept)."
        )
        self.btn_swap_chunks = QPushButton("Swap z ↔ t")
        self.btn_swap_chunks.setToolTip(
            "Exchange layers and chunks: layer k of chunk n becomes layer n "
            "of chunk k. One layer per chunk gives a 3D stack along t."
        )
        self.btn_average_chunks = QPushButton("Average chunks")
        self.btn_average_chunks.setToolTip(
            "The mean of all chunks, point by point, as a new 3D stack."
        )
        self.btn_sum_chunks = QPushButton("Sum chunks")
        self.btn_sum_chunks.setToolTip(
            "The sum of all chunks, point by point, as a new 3D stack."
        )
        self.btn_t_profile = QPushButton("t profile")
        self.btn_t_profile.setToolTip(
            "Mean (or sum, as for the z profile) of the selected region on "
            "the layer shown, for every chunk."
        )
        self.btn_tz_map = QPushButton("t–z map")
        self.btn_tz_map.setToolTip(
            "Mean (or sum) of the selected region for every layer and "
            "chunk, as an image: x is z, y is t."
        )
        self.btn_combine_chunks = QPushButton("Combine stacks → 4D")
        self.btn_combine_chunks.setToolTip(
            "Join the 3D stacks selected in the Data Browser (one size) into "
            "a 4D dataset, one chunk each, in the order they were selected."
        )
        # Enabled for a 4D dataset in front; Combine uses the Data Browser.
        self.chunk_buttons = (
            self.btn_extract_chunks,
            self.btn_split_chunks,
            self.btn_remove_chunks,
            self.btn_swap_chunks,
            self.btn_average_chunks,
            self.btn_sum_chunks,
            self.btn_t_profile,
            self.btn_tz_map,
        )
        note = QLabel(
            "Other operations work on the chunk shown, or on every chunk "
            "with All chunks in the image window."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")

        layout.setSpacing(6)
        layout.addWidget(title)
        layout.addWidget(self.lbl_four_d_target)
        layout.addWidget(
            self._compact_group(
                "Chunks",
                [
                    (self.btn_extract_chunks, self.btn_split_chunks),
                    (self.btn_remove_chunks, self.btn_swap_chunks),
                ],
            )
        )
        layout.addWidget(
            self._compact_group(
                "Average / sum",
                [(self.btn_average_chunks, self.btn_sum_chunks)],
            )
        )
        layout.addWidget(
            self._compact_group(
                "Profiles along t",
                [(self.btn_t_profile, self.btn_tz_map)],
            )
        )
        layout.addWidget(
            self._compact_group(
                "Make 4D data",
                [(self.btn_combine_chunks,)],
            )
        )
        layout.addStretch()
        layout.addWidget(note)

        for button, signal in (
            (self.btn_extract_chunks, self.extract_chunks_requested),
            (self.btn_split_chunks, self.split_chunks_requested),
            (self.btn_remove_chunks, self.remove_chunks_requested),
            (self.btn_swap_chunks, self.swap_chunks_requested),
            (self.btn_average_chunks, self.average_chunks_requested),
            (self.btn_sum_chunks, self.sum_chunks_requested),
            (self.btn_t_profile, self.t_profile_requested),
            (self.btn_tz_map, self.tz_map_requested),
            (self.btn_combine_chunks, self.combine_chunks_requested),
        ):
            button.clicked.connect(signal)
        return tab

    @staticmethod
    def _four_d_target_text(item: ExperimentItem | None) -> str:
        """The 4D panel's target line: the dataset and the chunk shown."""
        if item is None:
            return "Target: no active image window"
        if not item.is_4d:
            return f"Target: {item.name} (not 4D data)"
        info = getattr(item.stack, "chunk_info", None)
        if info is None:
            return f"Target: {item.name}"
        text = f"Target: {item.name}, {info.text()}"
        value = info.value_text()
        if value:
            text += f" ({info.label} = {value})"
        return text

    def _build_explore_images_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_explore_target = QLabel("Target: no active image window")
        self.lbl_explore_target.setWordWrap(True)
        set_label_role(self.lbl_explore_target, "heading")
        self.btn_save_roi_view = QPushButton("Save view")
        self._compact_action_button(self.btn_save_roi_view, expand=True)
        self.btn_apply_roi_view = QPushButton("Apply view")
        self._compact_action_button(self.btn_apply_roi_view, expand=True)
        self.btn_apply_roi_view.setToolTip(
            "Apply the saved view to the active image window. Hold Shift "
            "to apply it to every visible image window."
        )
        self.btn_save_image_display_defaults = QPushButton(
            "Grab window settings as default"
        )
        self._compact_action_button(
            self.btn_save_image_display_defaults,
            text="Grab default",
            tooltip="Grab window settings as default",
            expand=True,
        )
        self.btn_save_image_display_defaults.setToolTip(
            "Remember this window size and its display checkboxes for "
            "current and future image windows."
        )
        self._button_role(self.btn_save_image_display_defaults, "neutral")
        self.btn_apply_image_display_defaults = QPushButton(
            "Apply window settings"
        )
        self._compact_action_button(
            self.btn_apply_image_display_defaults,
            text="Apply settings",
            tooltip="Apply window settings",
            expand=True,
        )
        self.btn_apply_image_display_defaults.setToolTip(
            "Apply the grabbed window defaults to the active image window. "
            "Hold Shift to apply them to every visible image window."
        )
        self.btn_linked_view = QPushButton("Linked view")
        self._compact_action_button(self.btn_linked_view, expand=True)
        self.btn_rotate_image_from_metadata = QPushButton(
            "Rotate image from metadata"
        )
        self._compact_action_button(
            self.btn_rotate_image_from_metadata,
            text="Rotate (meta)",
            tooltip="Rotate image from metadata",
            expand=True,
        )
        self.btn_rotate_image_from_metadata.setToolTip(
            "Flip the Y axis, then rotate the image by -FoVRot while "
            "preserving calibrated X/Y distances."
        )
        measurement_group = QGroupBox("Measure")
        measurement_layout = QVBoxLayout(measurement_group)
        measurement_mode_row = QHBoxLayout()
        self.btn_measure_distance = QPushButton("Measure distance")
        self.btn_measure_angle = QPushButton("Measure angle")
        self._compact_action_button(
            self.btn_measure_distance,
            text="Distance",
            tooltip="Measure distance",
            expand=True,
        )
        self._compact_action_button(
            self.btn_measure_angle,
            text="Angle",
            tooltip="Measure angle",
            expand=True,
        )
        for button in (self.btn_measure_distance, self.btn_measure_angle):
            button.setCheckable(True)
            self._button_role(button, "toggle")
        measurement_mode_row.addWidget(self.btn_measure_distance)
        measurement_mode_row.addWidget(self.btn_measure_angle)
        mark_row = QHBoxLayout()
        self.btn_mark_distance = QPushButton("Mark distance")
        self.btn_mark_angle = QPushButton("Mark angle")
        self._compact_action_button(
            self.btn_mark_distance,
            text="Mark dist.",
            tooltip="Mark distance",
            expand=True,
        )
        self._compact_action_button(
            self.btn_mark_angle,
            text="Mark angle",
            tooltip="Mark angle",
            expand=True,
        )
        mark_row.addWidget(self.btn_mark_distance)
        mark_row.addWidget(self.btn_mark_angle)
        edit_row = QHBoxLayout()
        self.btn_edit_measurement_markings = QPushButton("Edit markings")
        self._compact_action_button(
            self.btn_edit_measurement_markings,
            text="Edit",
            tooltip=(
                "Edit markings: opens the drawing tools, where marks move, "
                "relabel (double-click), restyle and delete like drawn "
                "objects (⌘Z undoes)"
            ),
            expand=True,
        )
        self.btn_edit_measurement_markings.setCheckable(True)
        self._button_role(self.btn_edit_measurement_markings, "toggle")
        self.btn_clear_measurement_markings = QPushButton("Clear markings")
        self._compact_action_button(
            self.btn_clear_measurement_markings,
            text="Clear",
            tooltip="Clear markings",
            expand=True,
        )
        edit_row.addWidget(self.btn_edit_measurement_markings)
        edit_row.addWidget(self.btn_clear_measurement_markings)
        self.btn_set_measurement_scale = QPushButton("Set scale...")
        self._compact_action_button(self.btn_set_measurement_scale, expand=True)
        self.chk_reciprocal_measurement = QCheckBox("Reciprocal space")
        self.chk_inverse_two_pi = QCheckBox("Adjust inverse scale by 2π")
        self.chk_inverse_two_pi.setEnabled(False)
        self._measurement_dependent_controls = (
            self.btn_mark_distance,
            self.btn_mark_angle,
            self.btn_set_measurement_scale,
            self.chk_reciprocal_measurement,
            self.chk_inverse_two_pi,
        )
        self._set_measurement_controls_active(False)
        scale_row = QHBoxLayout()
        scale_row.addWidget(self.btn_set_measurement_scale, stretch=1)
        scale_row.addStretch(1)
        measurement_layout.addLayout(measurement_mode_row)
        measurement_layout.addLayout(mark_row)
        measurement_layout.addLayout(edit_row)
        measurement_layout.addLayout(scale_row)
        measurement_layout.addWidget(self.chk_reciprocal_measurement)
        measurement_layout.addWidget(self.chk_inverse_two_pi)
        self.btn_linked_view.setToolTip(
            "Link the active image window to another displayed window. "
            "Zooming either window synchronizes the physical view; hold "
            "Shift while moving the mouse to mark the same axis position."
        )
        view_group = QGroupBox("Views")
        view_layout = QVBoxLayout(view_group)
        view_layout.setContentsMargins(8, 6, 8, 8)
        view_row = QHBoxLayout()
        view_row.addWidget(self.btn_save_roi_view)
        view_row.addWidget(self.btn_apply_roi_view)
        view_layout.addLayout(view_row)
        window_settings_row = QHBoxLayout()
        window_settings_row.addWidget(self.btn_save_image_display_defaults)
        window_settings_row.addWidget(self.btn_apply_image_display_defaults)
        view_layout.addLayout(window_settings_row)

        self.btn_rgb_composite = QPushButton("RGB composite")
        self._compact_action_button(self.btn_rgb_composite, expand=True)
        self.btn_rgb_composite.setToolTip(
            "Three maps of one area (element maps, say) in one image: as red, "
            "green and blue, or as eight overlap classes with their areas. "
            "Starts from the maps selected in the Data Browser."
        )
        transform_group = QGroupBox("Compare / transform")
        transform_layout = QVBoxLayout(transform_group)
        transform_layout.setContentsMargins(8, 6, 8, 8)
        transform_row = QHBoxLayout()
        transform_row.addWidget(self.btn_linked_view)
        transform_row.addWidget(self.btn_rgb_composite)
        transform_layout.addLayout(transform_row)
        transform_layout.addWidget(self.btn_rotate_image_from_metadata)

        layout.setSpacing(6)
        layout.addWidget(self.lbl_explore_target)
        layout.addWidget(view_group)
        layout.addWidget(transform_group)
        layout.addWidget(measurement_group)
        layout.addStretch()
        self.btn_save_roi_view.clicked.connect(
            self.save_roi_view_requested
        )
        self.btn_apply_roi_view.clicked.connect(
            self._apply_roi_view_clicked
        )
        self.btn_save_image_display_defaults.clicked.connect(
            self.save_image_display_defaults_requested
        )
        self.btn_apply_image_display_defaults.clicked.connect(
            self.apply_image_display_defaults_requested
        )
        self.btn_linked_view.clicked.connect(self.linked_view_requested)
        self.btn_rotate_image_from_metadata.clicked.connect(
            self.rotate_image_from_metadata_requested
        )
        self.btn_rgb_composite.clicked.connect(
            lambda _checked=False: self.rgb_composite_requested.emit()
        )
        self.btn_measure_distance.toggled.connect(
            self._measure_distance_toggled
        )
        self.btn_measure_angle.toggled.connect(
            self._measure_angle_toggled
        )
        self.btn_mark_distance.clicked.connect(
            self.mark_distance_requested
        )
        self.btn_mark_angle.clicked.connect(self.mark_angle_requested)
        self.btn_edit_measurement_markings.toggled.connect(
            self.edit_measurement_markings_toggled
        )
        self.btn_clear_measurement_markings.clicked.connect(
            self.clear_measurement_markings_requested
        )
        self.btn_set_measurement_scale.clicked.connect(
            self.set_measurement_scale_requested
        )
        self.chk_reciprocal_measurement.toggled.connect(
            self._reciprocal_measurement_changed
        )
        self.chk_inverse_two_pi.toggled.connect(
            self.inverse_two_pi_toggled
        )
        self._update_linked_view_style()
        return tab

    def _reciprocal_measurement_changed(self, checked: bool) -> None:
        active = (
            self.btn_measure_distance.isChecked()
            or self.btn_measure_angle.isChecked()
        )
        self.chk_inverse_two_pi.setEnabled(bool(checked) and active)
        self.reciprocal_measurement_toggled.emit(bool(checked))

    def _apply_roi_view_clicked(self) -> None:
        shift = bool(
            QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        )
        self.apply_roi_view_requested.emit(shift)

    def _set_measurement_controls_active(self, active: bool) -> None:
        for widget in self._measurement_dependent_controls:
            widget.setEnabled(bool(active))
        self.chk_inverse_two_pi.setEnabled(
            bool(active) and self.chk_reciprocal_measurement.isChecked()
        )

    def set_measurement_mode_active(self, mode: str | None) -> None:
        """Synchronize measurement buttons without re-emitting commands."""
        distance = str(mode).casefold() == "distance"
        angle = str(mode).casefold() == "angle"
        for button, checked in (
            (self.btn_measure_distance, distance),
            (self.btn_measure_angle, angle),
        ):
            button.blockSignals(True)
            button.setChecked(checked)
            button.blockSignals(False)
        self._set_measurement_controls_active(distance or angle)

    def _measure_distance_toggled(self, enabled: bool) -> None:
        if enabled and self.btn_measure_angle.isChecked():
            self.btn_measure_angle.setChecked(False)
        self._set_measurement_controls_active(enabled)
        if enabled:
            self.measure_distance_requested.emit()
        elif not self.btn_measure_angle.isChecked():
            self.measurement_stopped_requested.emit()

    def _measure_angle_toggled(self, enabled: bool) -> None:
        if enabled and self.btn_measure_distance.isChecked():
            self.btn_measure_distance.setChecked(False)
        self._set_measurement_controls_active(enabled)
        if enabled:
            self.measure_angle_requested.emit()
        elif not self.btn_measure_distance.isChecked():
            self.measurement_stopped_requested.emit()

    def stop_measurement_mode(self) -> None:
        self.set_measurement_mode_active(None)

    def _build_xmcd_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title = QLabel("Magnetism and ferroelectric domain analysis")
        set_label_role(title, "heading")
        title.setWordWrap(True)
        self.btn_calculate_xmcd = QPushButton("Calculate XMC(L)D")
        self._compact_action_button(
            self.btn_calculate_xmcd,
            text="XMC(L)D",
            tooltip="Calculate XMC(L)D",
        )
        self.btn_interactive_xmcd = QPushButton("Interactive XMCD")
        self._compact_action_button(
            self.btn_interactive_xmcd,
            text="iXMC(L)D",
            tooltip="Interactive XMCD",
        )
        self.btn_xmcd_combinations = QPushButton(
            "XMC(L)D Combinations"
        )
        self._compact_action_button(
            self.btn_xmcd_combinations,
            text="Combinations",
            tooltip="XMC(L)D of all layer pairs (3D result)",
        )
        self.btn_sum_rules = QPushButton("XMCD sum rules")
        self._compact_action_button(
            self.btn_sum_rules,
            text="Sum rules",
            tooltip=(
                "XMCD sum rules: orbital and spin moments from two helicity "
                "spectra (stacks or saved z-profiles)"
            ),
        )
        self.btn_split_stack_xmcd = QPushButton("Split stack XMCD")
        self._compact_action_button(
            self.btn_split_stack_xmcd,
            text="Split stack",
            tooltip="Split stack XMCD",
        )
        self.btn_random_sample_xmcd = QPushButton(
            "XMCD using random sample"
        )
        self._compact_action_button(
            self.btn_random_sample_xmcd,
            text="Random sample",
            tooltip="XMCD using random sample",
        )
        self.btn_fit_xmld = QPushButton("Fit XMLD map")
        self.btn_inspect_xmld = QPushButton("Inspect XMLD fit")
        self.btn_domain_segmentation = QPushButton("Domain segmentation")
        self._compact_action_button(
            self.btn_domain_segmentation,
            text="Segment",
            tooltip="Domain segmentation",
        )
        self.btn_domain_polar_plot = QPushButton("Make domain polar plot")
        self._compact_action_button(
            self.btn_domain_polar_plot,
            text="Polar plot",
            tooltip="Make domain polar plot",
        )
        self.btn_angle_histogram = QPushButton("Angle histogram")
        self._compact_action_button(
            self.btn_angle_histogram,
            text="Angle histogram",
            tooltip=(
                "Pixels per angle of the active image, as a rose plot that "
                "follows its layer, ROI and colors"
            ),
        )
        self.btn_toggle_comb_metadata = QPushButton(
            "Toggle comb meta display"
        )
        self._compact_action_button(
            self.btn_toggle_comb_metadata,
            text="Pair labels",
            tooltip="Show which layer pair each combination image came from",
        )
        self.btn_toggle_comb_metadata.setCheckable(True)
        self._button_role(self.btn_toggle_comb_metadata, "toggle")

        def compact_button_grid(
            title_text: str,
            rows: Sequence[Sequence[QPushButton]],
        ) -> QGroupBox:
            group = QGroupBox(title_text)
            grid = QGridLayout(group)
            grid.setContentsMargins(8, 6, 8, 8)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            for row_index, row_buttons in enumerate(rows):
                for column_index, button in enumerate(row_buttons):
                    self._compact_action_button(button, expand=True)
                    grid.addWidget(button, row_index, column_index)
            return group

        calculation_group = compact_button_grid(
            "Dichroism Calculation",
            (
                (self.btn_calculate_xmcd, self.btn_interactive_xmcd),
                (self.btn_xmcd_combinations, self.btn_toggle_comb_metadata),
                (self.btn_sum_rules,),
            ),
        )
        stack_group = compact_button_grid(
            "Stack sampling XMC(L)D",
            (
                (self.btn_split_stack_xmcd, self.btn_random_sample_xmcd),
            ),
        )
        domain_group = compact_button_grid(
            "Domains",
            (
                (self.btn_domain_segmentation, self.btn_domain_polar_plot),
                (self.btn_fit_xmld, self.btn_inspect_xmld),
                (self.btn_angle_histogram,),
            ),
        )

        layout.setSpacing(6)
        layout.addWidget(title)
        layout.addWidget(calculation_group)
        layout.addWidget(stack_group)
        layout.addWidget(domain_group)
        layout.addStretch()
        self.btn_calculate_xmcd.clicked.connect(
            self.calculate_xmcd_requested
        )
        self.btn_interactive_xmcd.clicked.connect(
            self.interactive_xmcd_requested
        )
        self.btn_sum_rules.clicked.connect(self.sum_rules_requested)
        self.btn_xmcd_combinations.clicked.connect(
            self.xmcd_combinations_requested
        )
        self.btn_split_stack_xmcd.clicked.connect(
            self.split_stack_xmcd_requested
        )
        self.btn_random_sample_xmcd.clicked.connect(
            self.random_sample_xmcd_requested
        )
        self.btn_fit_xmld.clicked.connect(self.xmld_fit_requested)
        self.btn_inspect_xmld.clicked.connect(self.xmld_inspect_requested)
        self.btn_domain_segmentation.clicked.connect(
            self.domain_segmentation_requested
        )
        self.btn_angle_histogram.clicked.connect(
            self.angle_histogram_requested
        )
        self.btn_domain_polar_plot.clicked.connect(
            self.domain_polar_plot_requested
        )
        self.btn_toggle_comb_metadata.toggled.connect(
            self.combination_metadata_toggled
        )
        return tab

    def _build_stxm_tab(self) -> QWidget:
        """Transmission (STXM) stacks: optical density, element maps, the OD
        spectrum of an ROI and an RGB composite of maps."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._stxm_item_id = ""
        self._stxm_stack = None
        self._stxm_frame = 0
        self._stxm_layers: dict[str, tuple[int, int, int]] = {}
        # () -> [(name, item_id)]: the datasets that can give I₀.
        self.stxm_dataset_provider: Callable[[], list] | None = None
        self.lbl_stxm_target = QLabel("Target: no active image window")
        self.lbl_stxm_target.setWordWrap(True)
        set_label_role(self.lbl_stxm_target, "heading")

        # Optical density
        self.cmb_stxm_i0 = QComboBox()
        for key in I0_SOURCES:
            self.cmb_stxm_i0.addItem(I0_SOURCE_LABELS[key], key)
        self.cmb_stxm_i0.setToolTip(
            "I₀, the intensity without sample: the mean of an ROI on an empty "
            "area (layer by layer), a value, or a dataset"
        )
        self.lbl_stxm_i0 = QLabel("I₀")
        self.spin_stxm_i0 = CompactDoubleSpinBox(significant_digits=6)
        self.spin_stxm_i0.setRange(1e-12, 1e15)
        self.spin_stxm_i0.setDecimals(12)
        self.spin_stxm_i0.setValue(1.0)
        self.spin_stxm_i0.setKeyboardTracking(False)
        self.spin_stxm_i0.setToolTip("The same I₀ for every pixel and energy")
        self.cmb_stxm_i0_dataset = RefreshingComboBox(self._fill_stxm_datasets)
        self.cmb_stxm_i0_dataset.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_stxm_i0_dataset.setMinimumContentsLength(10)
        self.cmb_stxm_i0_dataset.setToolTip(
            "A saved spectrum with one value per energy, an image of the "
            "target's size, or a stack of its shape"
        )
        self.btn_stxm_od = QPushButton("Calculate OD")
        self.btn_stxm_od.setToolTip(
            "OD = −ln(I/I₀) of the target stack, saved as <name>_od"
        )
        self.lbl_stxm_od_hint = QLabel()
        self.lbl_stxm_od_hint.setWordWrap(True)
        set_label_role(self.lbl_stxm_od_hint, "hint")
        od_group = QGroupBox("Optical density")
        od_layout = QGridLayout(od_group)
        od_layout.setContentsMargins(8, 6, 8, 8)
        od_layout.setHorizontalSpacing(8)
        od_layout.setVerticalSpacing(6)
        od_layout.addWidget(QLabel("I₀ from"), 0, 0)
        od_layout.addWidget(self.cmb_stxm_i0, 0, 1)
        od_layout.addWidget(self.lbl_stxm_i0, 1, 0)
        od_layout.addWidget(self.spin_stxm_i0, 1, 1)
        od_layout.addWidget(self.cmb_stxm_i0_dataset, 1, 1)
        od_layout.addWidget(
            self._compact_action_button(self.btn_stxm_od, expand=True), 2, 0, 1, 2
        )
        od_layout.addWidget(self.lbl_stxm_od_hint, 3, 0, 1, 2)
        od_layout.setColumnStretch(1, 1)

        # Element map
        self.cmb_stxm_map_from = QComboBox()
        for key in MAP_SOURCES:
            self.cmb_stxm_map_from.addItem(MAP_SOURCE_LABELS[key], key)
        self.cmb_stxm_map_from.setToolTip(
            "What the target holds. From intensities the map is the OD jump "
            "up to a constant (I₀ changes with energy)."
        )
        self.spin_stxm_pre = QSpinBox()
        self.spin_stxm_on = QSpinBox()
        self.spin_stxm_width = QSpinBox()
        self.spin_stxm_width.setRange(0, 20)
        self.spin_stxm_width.setPrefix("± ")
        self.spin_stxm_width.setSuffix(" layers")
        self.spin_stxm_width.valueChanged.connect(self._stxm_width_suffix)
        self.spin_stxm_width.setToolTip(
            "Average each side over its layer and this many on either side"
        )
        self.lbl_stxm_pre = QLabel()
        self.lbl_stxm_on = QLabel()
        self.btn_stxm_pre_shown = QPushButton("Shown")
        self.btn_stxm_on_shown = QPushButton("Shown")
        for spin in (self.spin_stxm_pre, self.spin_stxm_on):
            spin.setRange(0, 0)
            spin.setKeyboardTracking(False)
            spin.setToolTip("Layer (from 0)")
        for button, side in (
            (self.btn_stxm_pre_shown, "pre-edge"),
            (self.btn_stxm_on_shown, "on-edge"),
        ):
            self._compact_action_button(
                button, tooltip=f"Use the layer the target window shows as the {side}"
            )
        self.btn_stxm_map = QPushButton("Make element map")
        self.btn_stxm_map.setToolTip(
            "OD(on-edge) − OD(pre-edge) of the target, saved as <name>_map"
        )
        map_group = QGroupBox("Element map")
        map_layout = QGridLayout(map_group)
        map_layout.setContentsMargins(8, 6, 8, 8)
        map_layout.setHorizontalSpacing(8)
        map_layout.setVerticalSpacing(6)
        map_layout.addWidget(QLabel("From"), 0, 0)
        map_layout.addWidget(self.cmb_stxm_map_from, 0, 1, 1, 3)
        map_layout.addWidget(QLabel("Pre-edge"), 1, 0)
        map_layout.addWidget(self.spin_stxm_pre, 1, 1)
        map_layout.addWidget(self.lbl_stxm_pre, 1, 2)
        map_layout.addWidget(self.btn_stxm_pre_shown, 1, 3)
        map_layout.addWidget(QLabel("On-edge"), 2, 0)
        map_layout.addWidget(self.spin_stxm_on, 2, 1)
        map_layout.addWidget(self.lbl_stxm_on, 2, 2)
        map_layout.addWidget(self.btn_stxm_on_shown, 2, 3)
        map_layout.addWidget(QLabel("Average"), 3, 0)
        map_layout.addWidget(
            self.spin_stxm_width, 3, 1, 1, 3, Qt.AlignmentFlag.AlignLeft
        )
        map_layout.addWidget(
            self._compact_action_button(self.btn_stxm_map, expand=True), 4, 0, 1, 4
        )
        map_layout.setColumnStretch(2, 1)

        # Spectra and composites
        self.btn_stxm_spectrum = QPushButton("OD spectrum")
        self.btn_stxm_spectrum.setToolTip(
            "The spectrum of the ROI on the target (Z-profile): the OD "
            "spectrum when the target is an OD stack"
        )
        self.btn_stxm_composite = QPushButton("RGB composite")
        self.btn_stxm_composite.setToolTip(
            "Up to three element maps in one image, and where they overlap; "
            "starts from the maps selected in the Data Browser"
        )
        tools_group = self._compact_group(
            "Spectra and composites",
            [(self.btn_stxm_spectrum, self.btn_stxm_composite)],
        )

        layout.setSpacing(6)
        layout.addWidget(self.lbl_stxm_target)
        layout.addWidget(od_group)
        layout.addWidget(map_group)
        layout.addWidget(tools_group)
        layout.addStretch()

        settings = app_settings()
        source = str(settings.value("stxm/i0_source", "roi"))
        self.cmb_stxm_i0.setCurrentIndex(max(0, self.cmb_stxm_i0.findData(source)))
        try:
            self.spin_stxm_i0.setValue(float(settings.value("stxm/i0_value", 1.0)))
        except (TypeError, ValueError):
            pass
        self.cmb_stxm_i0.currentIndexChanged.connect(self._stxm_i0_source_changed)
        self.spin_stxm_i0.valueChanged.connect(
            lambda value: app_settings().setValue("stxm/i0_value", float(value))
        )
        self.btn_stxm_od.clicked.connect(
            lambda _checked=False: self.stxm_od_requested.emit()
        )
        self.btn_stxm_map.clicked.connect(
            lambda _checked=False: self.stxm_map_requested.emit()
        )
        self.btn_stxm_spectrum.clicked.connect(
            lambda _checked=False: self.stxm_spectrum_requested.emit()
        )
        self.btn_stxm_composite.clicked.connect(
            lambda _checked=False: self.rgb_composite_requested.emit()
        )
        for spin in (self.spin_stxm_pre, self.spin_stxm_on, self.spin_stxm_width):
            spin.valueChanged.connect(self._stxm_layers_changed)
        self.btn_stxm_pre_shown.clicked.connect(
            lambda _checked=False: self.spin_stxm_pre.setValue(self._stxm_frame)
        )
        self.btn_stxm_on_shown.clicked.connect(
            lambda _checked=False: self.spin_stxm_on.setValue(self._stxm_frame)
        )
        self._update_stxm_i0_widgets()
        self._update_stxm_target(None, None)
        return tab

    def _fill_stxm_datasets(self) -> None:
        combo = self.cmb_stxm_i0_dataset
        current = str(combo.currentData() or "")
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("(pick a dataset)", "")
        provider = self.stxm_dataset_provider
        for name, item_id in provider() if callable(provider) else []:
            combo.addItem(str(name), str(item_id))
        combo.setCurrentIndex(max(0, combo.findData(current)))
        combo.blockSignals(False)

    def stxm_i0_source(self) -> str:
        """Where I₀ comes from: "roi", "value" or "dataset"."""
        return str(self.cmb_stxm_i0.currentData() or "roi")

    def stxm_i0_dataset_id(self) -> str:
        return str(self.cmb_stxm_i0_dataset.currentData() or "")

    def stxm_map_source(self) -> str:
        """What the target holds for an element map: "od" or "intensities"."""
        return str(self.cmb_stxm_map_from.currentData() or "od")

    def stxm_layers(self) -> tuple[int, int, int]:
        """Pre-edge layer, on-edge layer, and ± layers to average."""
        return (
            int(self.spin_stxm_pre.value()),
            int(self.spin_stxm_on.value()),
            int(self.spin_stxm_width.value()),
        )

    def set_stxm_frame(self, index: int) -> None:
        """The layer the target window shows (for the Shown buttons)."""
        self._stxm_frame = max(0, int(index))

    def _stxm_i0_source_changed(self, *_args) -> None:
        app_settings().setValue("stxm/i0_source", self.stxm_i0_source())
        self._update_stxm_i0_widgets()

    def _update_stxm_i0_widgets(self) -> None:
        source = self.stxm_i0_source()
        self.spin_stxm_i0.setVisible(source == "value")
        self.cmb_stxm_i0_dataset.setVisible(source == "dataset")
        self.lbl_stxm_i0.setVisible(source != "roi")
        self.lbl_stxm_i0.setText("I₀" if source == "value" else "Dataset")
        if source == "dataset":
            self._fill_stxm_datasets()
        self.lbl_stxm_od_hint.setText(
            {
                "roi": (
                    "Draw a rectangle on an area without sample (ROI Draw in "
                    "Profilers), or press Calculate OD and draw it then."
                ),
                "value": (
                    "The same I₀ for every pixel and energy: how I₀ changes "
                    "with energy stays in the OD (an empty area or an I₀ "
                    "spectrum takes it out)."
                ),
                "dataset": (
                    "A spectrum with one value per energy, an image of the "
                    "target's size, or a stack of its shape."
                ),
            }[source]
        )

    def _stxm_width_suffix(self, value: int) -> None:
        self.spin_stxm_width.setSuffix(" layer" if int(value) == 1 else " layers")

    def _update_stxm_target(self, item, current_frame) -> None:
        stack = getattr(item, "stack", None) if item is not None else None
        enabled = stack is not None
        self._stxm_stack = stack
        if current_frame is not None:
            self.set_stxm_frame(current_frame)
        if not enabled:
            self.lbl_stxm_target.setText("Target: no active image window")
            count = 1
        else:
            count = stack.n_images
            text = f"Target: {item.name}"
            if count > 1:
                text += f" ({count} layers, {layer_text(stack, 0)} – {layer_text(stack, count - 1)})"
            if is_optical_density(stack):
                text += " · OD"
            self.lbl_stxm_target.setText(text)
        item_id = str(item.item_id) if enabled else ""
        if item_id != self._stxm_item_id:
            self._stxm_item_id = item_id
            pre, on, width = self._stxm_layers.get(
                item_id,
                (0, self._stxm_frame if 0 < self._stxm_frame < count else count - 1, 0),
            )
            for spin, value in (
                (self.spin_stxm_pre, pre),
                (self.spin_stxm_on, on),
                (self.spin_stxm_width, width),
            ):
                spin.blockSignals(True)
                if spin is not self.spin_stxm_width:
                    spin.setRange(0, max(0, count - 1))
                spin.setValue(int(value))
                spin.blockSignals(False)
            self._stxm_width_suffix(self.spin_stxm_width.value())
            if enabled:
                self.cmb_stxm_map_from.setCurrentIndex(
                    self.cmb_stxm_map_from.findData(
                        "od" if is_optical_density(stack) else "intensities"
                    )
                )
        layered = enabled and count > 1
        self.btn_stxm_od.setEnabled(enabled)
        for widget in (
            self.cmb_stxm_map_from,
            self.spin_stxm_pre,
            self.spin_stxm_on,
            self.spin_stxm_width,
            self.btn_stxm_pre_shown,
            self.btn_stxm_on_shown,
            self.btn_stxm_map,
            self.btn_stxm_spectrum,
        ):
            widget.setEnabled(layered)
        self._update_stxm_layer_labels(stack if enabled else None)

    def _update_stxm_layer_labels(self, stack=None) -> None:
        for spin, label in (
            (self.spin_stxm_pre, self.lbl_stxm_pre),
            (self.spin_stxm_on, self.lbl_stxm_on),
        ):
            label.setText(
                layer_text(stack, spin.value())
                if stack is not None and spin.value() < stack.n_images
                else ""
            )

    def _stxm_layers_changed(self, *_args) -> None:
        if self._stxm_item_id:
            self._stxm_layers[self._stxm_item_id] = self.stxm_layers()
        self._update_stxm_layer_labels(self._stxm_stack)

    def set_worker_range(self, maximum: int) -> None:
        maximum = max(1, int(maximum))
        self.spin_workers.setRange(1, maximum)
        self.spin_workers.setValue(maximum)

    def set_active_target(
        self,
        item: ExperimentItem | None,
        current_frame: int | None,
        *,
        backup_available: bool = False,
        interactive_preview: bool = False,
        roi_available: bool | None = None,
    ) -> None:
        enabled = item is not None
        self._backup_available = bool(enabled and backup_available)
        self._update_restore_button_style()
        if item is None:
            text = "Target: no active image window"
            frame_max = 0
        else:
            text = f"Target: {item.name}"
            frame_max = max(0, item.stack.n_images - 1)
        self.lbl_profile_target.setText(text)
        self.lbl_drift_target.setText(text)
        self.lbl_operations_target.setText(text)
        self.lbl_four_d_target.setText(self._four_d_target_text(item))
        self.spin_reference.setMaximum(frame_max)
        if current_frame is not None:
            self.spin_reference.blockSignals(True)
            try:
                self.spin_reference.setValue(
                    max(0, min(int(current_frame), frame_max))
                )
            finally:
                self.spin_reference.blockSignals(False)
        for widget in (
            *self.draw_shape_buttons.values(),
            self.chk_profile_roi,
            self.chk_line_roi,
            self.cmb_zprofile_stat,
            self.btn_z_profile,
            self.btn_line_profile,
            self.btn_line_slice,
            self.radio_registration,
            self.radio_feature_registration,
            self.radio_correlation,
            self.radio_phase,
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.spin_auto_roi_count,
            self.chk_alignment_roi,
            self.chk_cumulative_alignment,
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
            self.chk_save_drift_metadata,
            self.btn_align,
            self.btn_auto_align,
            self.btn_manual_drift,
            self.btn_set_manual_anchor,
            self.btn_drift_image,
            self.btn_cascade_drift,
            self.chk_manual_subpixel,
            self.chk_click_drift,
            self.btn_linear_drift,
            self.btn_save_global_reference,
            self.btn_show_global_reference,
            self.cmb_global_drift_scope,
            self.btn_global_reference_drift,
            self.btn_average_stack,
            self.btn_average_delete_stack,
            self.btn_insert_images,
            self.btn_append_images,
            self.btn_operations_restore,
            self.btn_flip_stack,
            self.btn_rotate_axes,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_normalize_by_image,
            self.btn_normalize_by_line,
            self.btn_normalize_by_stack,
            self.btn_centre_histogram,
            self.btn_image_calculation,
            self.btn_interactive_image_calculation,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_threshold_image,
            self.btn_detect_edges,
            self.btn_remove_images,
            self.btn_extract_images,
            self.btn_extract_images_to_folder,
            self.btn_save_layer,
            self.btn_unpack_to_source,
            self.chk_operations_roi,
            self.btn_save_roi_view,
            self.btn_save_image_display_defaults,
            self.btn_linked_view,
            self.btn_rotate_image_from_metadata,
            self.btn_measure_distance,
            self.btn_measure_angle,
            self.btn_mark_distance,
            self.btn_mark_angle,
            self.btn_edit_measurement_markings,
            self.btn_clear_measurement_markings,
            self.btn_set_measurement_scale,
            self.chk_reciprocal_measurement,
            self.btn_partition_stack,
            self.btn_partition_image,
            self.btn_fft,
            self.btn_rotate_image,
            self.chk_cumulative_alignment,
        ):
            widget.setEnabled(enabled)
        self.btn_average_stack.setEnabled(enabled and frame_max > 0)
        self.btn_average_delete_stack.setEnabled(enabled and frame_max > 0)
        self.btn_flip_stack.setEnabled(enabled and frame_max > 0)
        self.btn_rotate_axes.setEnabled(enabled and frame_max > 0)
        is_4d = bool(enabled and item is not None and item.is_4d)
        for button in self.chunk_buttons:
            button.setEnabled(is_4d and not interactive_preview)
        # Uses the Data Browser selection, whatever is in front.
        self.btn_combine_chunks.setEnabled(True)
        self.btn_restore.setEnabled(enabled and self._backup_available)
        self.btn_operations_restore.setEnabled(
            enabled and self._backup_available
        )
        self.btn_apply_roi_view.setEnabled(self._roi_view_saved)
        if roi_available is not None or not enabled:
            self.chk_alignment_roi.blockSignals(True)
            self.chk_alignment_roi.setChecked(bool(enabled and roi_available))
            self.chk_alignment_roi.blockSignals(False)
        self.btn_linked_view.setEnabled(enabled)
        self.btn_rotate_image_from_metadata.setEnabled(enabled)
        self.btn_image_calculation.setEnabled(True)
        self.btn_interactive_image_calculation.setEnabled(True)
        if self.btn_interactive_image_calculation.toolTip().startswith(
            "Display an image dataset"
        ):
            self.btn_interactive_image_calculation.setToolTip("")
        self.chk_inverse_two_pi.setEnabled(
            enabled and self.chk_reciprocal_measurement.isChecked()
        )
        target_text = (
            f"Target: {item.name}"
            if enabled and item is not None
            else "Target: no active image window"
        )
        self.lbl_explore_target.setText(target_text)
        self._update_stxm_target(item, current_frame)
        context_widgets = (
            self.btn_z_profile,
            self.btn_line_profile,
            self.btn_line_slice,
            self.btn_align,
            self.btn_auto_align,
            self.btn_average_stack,
            self.btn_average_delete_stack,
            self.btn_flip_stack,
            self.btn_rotate_axes,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_normalize_by_image,
            self.btn_normalize_by_line,
            self.btn_normalize_by_stack,
            self.btn_centre_histogram,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_threshold_image,
            self.btn_detect_edges,
        )
        if not enabled:
            for widget in context_widgets:
                widget.setToolTip(
                    "Display an image dataset and activate its window first."
                )
        else:
            for widget in context_widgets:
                if widget.toolTip().startswith("Display an image dataset"):
                    widget.setToolTip(
                        str(widget.property("base_tooltip") or "")
                    )
        if enabled and interactive_preview:
            for widget in (
                self.radio_registration,
                self.radio_feature_registration,
                self.radio_correlation,
                self.radio_phase,
                self.spin_reference,
                self.spin_upsample,
                self.spin_workers,
                self.spin_auto_roi_count,
                self.chk_alignment_roi,
                self.chk_cumulative_alignment,
                self.chk_allow_rotation,
                self.chk_allow_scale,
                self.chk_allow_skew,
                self.chk_save_drift_metadata,
                self.btn_align,
                self.btn_auto_align,
                self.btn_manual_drift,
                self.btn_set_manual_anchor,
                self.btn_drift_image,
                self.btn_cascade_drift,
                self.chk_manual_subpixel,
                self.chk_click_drift,
                self.btn_linear_drift,
                self.btn_save_global_reference,
                self.btn_show_global_reference,
                self.cmb_global_drift_scope,
                self.btn_global_reference_drift,
                self.btn_average_stack,
                self.btn_average_delete_stack,
                self.btn_insert_images,
                self.btn_append_images,
                self.btn_flip_stack,
                self.btn_rotate_axes,
                self.btn_remove_images,
                self.btn_extract_images,
                self.btn_extract_images_to_folder,
                self.btn_save_layer,
                self.btn_unpack_to_source,
            ):
                widget.setEnabled(False)
        self.set_manual_drift_state(
            enabled=self._manual_enabled and enabled,
            anchor_set=self._manual_anchor_set,
            linear_pending=self._linear_drift_pending,
            click_mode=self.chk_click_drift.isChecked(),
            global_reference_set=self._global_reference_set,
            global_reference_visible=self._global_reference_visible,
        )
        self.set_saved_drift_available(self._saved_drift_available)
        self._update_registration_controls()
        self._set_measurement_controls_active(
            enabled
            and (
                self.btn_measure_distance.isChecked()
                or self.btn_measure_angle.isChecked()
            )
        )

    def set_alignment_running(self, running: bool) -> None:
        enabled = not running and self.spin_reference.isEnabled()
        self.btn_align.setEnabled(enabled)
        self.btn_auto_align.setEnabled(enabled)
        self.btn_apply_saved_drift.setEnabled(
            enabled and self._saved_drift_available
        )
        self.btn_restore.setEnabled(enabled and self._backup_available)
        self.btn_operations_restore.setEnabled(
            enabled and self._backup_available
        )
        self.btn_manual_drift.setEnabled(enabled)
        self.chk_manual_subpixel.setEnabled(enabled)
        if running:
            self.set_manual_drift_state(
                enabled=False,
                anchor_set=self._manual_anchor_set,
                linear_pending=False,
                click_mode=False,
                global_reference_set=self._global_reference_set,
                global_reference_visible=False,
            )
        for widget in (
            self.radio_registration,
            self.radio_feature_registration,
            self.radio_correlation,
            self.radio_phase,
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.spin_auto_roi_count,
            self.chk_alignment_roi,
            self.chk_cumulative_alignment,
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
            self.chk_save_drift_metadata,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_normalize_by_image,
            self.btn_normalize_by_line,
            self.btn_normalize_by_stack,
            self.btn_centre_histogram,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_threshold_image,
            self.btn_detect_edges,
            self.btn_insert_images,
            self.btn_append_images,
            self.btn_remove_images,
            self.btn_extract_images,
            self.btn_extract_images_to_folder,
            self.btn_save_layer,
            self.btn_unpack_to_source,
            self.btn_rotate_axes,
            self.chk_operations_roi,
            self.btn_save_roi_view,
            self.btn_save_image_display_defaults,
            self.btn_linked_view,
            self.btn_rotate_image_from_metadata,
            self.btn_measure_distance,
            self.btn_measure_angle,
            self.btn_mark_distance,
            self.btn_mark_angle,
            self.btn_edit_measurement_markings,
            self.btn_clear_measurement_markings,
            self.btn_set_measurement_scale,
            self.chk_reciprocal_measurement,
            self.btn_partition_stack,
            self.btn_partition_image,
            self.btn_fft,
            self.btn_rotate_image,
        ):
            widget.setEnabled(enabled)
        self._set_measurement_controls_active(
            enabled
            and (
                self.btn_measure_distance.isChecked()
                or self.btn_measure_angle.isChecked()
            )
        )
        self.btn_average_stack.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_average_delete_stack.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_flip_stack.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_rotate_axes.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_apply_roi_view.setEnabled(self._roi_view_saved)
        self.btn_linked_view.setEnabled(enabled)
        self.btn_rotate_image_from_metadata.setEnabled(enabled)
        self.chk_inverse_two_pi.setEnabled(
            enabled and self.chk_reciprocal_measurement.isChecked()
        )
        if running:
            self.progress_align.setValue(0)
            self.progress_align.setFormat("Aligning... %p%")

    def set_manual_drift_state(
        self,
        *,
        enabled: bool,
        anchor_set: bool,
        linear_pending: bool,
        click_mode: bool = False,
        global_reference_set: bool = False,
        global_reference_visible: bool = False,
    ) -> None:
        target_available = self.btn_manual_drift.isEnabled()
        self._manual_enabled = bool(enabled and target_available)
        self._manual_anchor_set = bool(anchor_set)
        self._linear_drift_pending = bool(linear_pending)
        self._global_reference_set = bool(global_reference_set)
        self._global_reference_visible = bool(
            global_reference_visible and self._global_reference_set
        )
        self.btn_manual_drift.blockSignals(True)
        self.btn_manual_drift.setChecked(self._manual_enabled)
        self.btn_manual_drift.blockSignals(False)
        self.chk_click_drift.blockSignals(True)
        self.chk_click_drift.setChecked(
            bool(click_mode and self._manual_enabled and anchor_set)
        )
        self.chk_click_drift.blockSignals(False)
        self.btn_set_manual_anchor.setEnabled(self._manual_enabled)
        self.manual_tools.setVisible(self._manual_enabled)
        self.lbl_manual_hint.setVisible(not self._manual_enabled)
        self.btn_drift_image.setEnabled(
            self._manual_enabled and self._manual_anchor_set
        )
        self.btn_cascade_drift.setEnabled(
            self._manual_enabled and self._manual_anchor_set
        )
        self.chk_click_drift.setEnabled(
            self._manual_enabled and self._manual_anchor_set
        )
        self.btn_linear_drift.setEnabled(self._manual_enabled)
        self.btn_linear_drift.setText(
            (
                "Set final"
                if self._linear_drift_pending
                else "Linear drift"
            )
        )
        self.btn_linear_drift.setToolTip(
            (
                "Set the final position/layer"
                if self._linear_drift_pending
                else "Linear Drift correction"
            )
        )
        self.btn_save_global_reference.setEnabled(self._manual_enabled)
        global_controls_enabled = (
            self._manual_enabled and self._global_reference_set
        )
        self.btn_show_global_reference.setEnabled(
            global_controls_enabled
        )
        self.cmb_global_drift_scope.setEnabled(global_controls_enabled)
        self.btn_global_reference_drift.setEnabled(
            global_controls_enabled
        )
        self.btn_show_global_reference.blockSignals(True)
        self.btn_show_global_reference.setChecked(
            bool(global_controls_enabled and self._global_reference_visible)
        )
        self.btn_show_global_reference.blockSignals(False)
        self._update_manual_anchor_style()
        self._update_manual_enable_style()

    def _update_manual_anchor_style(self) -> None:
        self._button_state(self.btn_set_manual_anchor, self._manual_anchor_set)

    def _update_manual_enable_style(self) -> None:
        self._button_state(self.btn_manual_drift, self._manual_enabled)

    def _update_restore_button_style(self) -> None:
        # Restoring overwrites the current data, so it is a danger action
        # whenever a backup exists to restore from.
        role = "danger" if self._backup_available else "neutral"
        self._button_role(self.btn_restore, role)
        self._button_role(self.btn_operations_restore, role)

    def set_roi_view_saved(self, saved: bool) -> None:
        self._roi_view_saved = bool(saved)
        self._button_state(self.btn_save_roi_view, self._roi_view_saved)
        self.btn_apply_roi_view.setEnabled(self._roi_view_saved)

    def set_image_display_defaults_available(self, available: bool) -> None:
        self._image_display_defaults_available = bool(available)
        self._button_state(
            self.btn_apply_image_display_defaults,
            self._image_display_defaults_available,
        )
        self.btn_apply_image_display_defaults.setEnabled(
            self._image_display_defaults_available
        )

    def set_linked_view_active(self, active: bool) -> None:
        self._linked_view_active = bool(active)
        self._update_linked_view_style()

    def _update_linked_view_style(self) -> None:
        self._button_state(self.btn_linked_view, self._linked_view_active)
        self.btn_linked_view.setText(
            "Unlink view" if self._linked_view_active else "Linked view"
        )

    def set_metadata_rotation_applied(self, applied: bool) -> None:
        if bool(applied):
            self.btn_rotate_image_from_metadata.setText("Undo rotation")
            self._button_state(self.btn_rotate_image_from_metadata, True)
            self.btn_rotate_image_from_metadata.setToolTip(
                "Restore this dataset from the metadata-rotation backup"
            )
            return
        self.btn_rotate_image_from_metadata.setText("Rotate (meta)")
        self._button_role(self.btn_rotate_image_from_metadata, None)
        self.btn_rotate_image_from_metadata.setToolTip(
            str(
                self.btn_rotate_image_from_metadata.property("base_tooltip")
                or "Rotate image from metadata"
            )
        )

    def set_saved_drift_available(self, available: bool) -> None:
        self._saved_drift_available = bool(available)
        self._button_state(
            self.btn_apply_saved_drift,
            self._saved_drift_available,
        )
        self.btn_apply_saved_drift.setEnabled(
            self._saved_drift_available and self.btn_align.isEnabled()
        )

    def global_drift_scope(self) -> str:
        return str(self.cmb_global_drift_scope.currentData())

    def manual_subpixel_enabled(self) -> bool:
        return self.chk_manual_subpixel.isChecked()

    def _update_registration_controls(self) -> None:
        enabled = (
            (
                self.radio_registration.isChecked()
                or self.radio_feature_registration.isChecked()
            )
            and (
                self.radio_registration.isEnabled()
                or self.radio_feature_registration.isEnabled()
            )
        )
        for checkbox in (
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
        ):
            checkbox.setEnabled(enabled)
            # Only the image/feature methods use these options.
            checkbox.setVisible(
                self.radio_registration.isChecked()
                or self.radio_feature_registration.isChecked()
            )


class _MonitorAwarePanelWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._preferred_panel_size = QSize(420, 620)
        self._screen_signal_connected = False
        self._fitting_to_screen = False
        self._fit_generation = 0
        self.setMinimumSize(260, 220)
        self.resize(self._preferred_panel_size)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and not self._screen_signal_connected:
            handle.screenChanged.connect(self._screen_changed)
            self._screen_signal_connected = True
        generation = self._fit_generation
        defer_call(self, lambda generation=generation: (
                self.fit_to_current_screen()
                if generation == self._fit_generation
                else None
            ), 0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.isVisible() and not self._fitting_to_screen:
            self._preferred_panel_size = QSize(event.size())

    def _screen_changed(self, screen) -> None:
        defer_call(self, lambda: self.fit_to_current_screen(screen), 0)

    def fit_to_current_screen(self, screen=None) -> None:
        target_screen = screen or self.screen() or QApplication.primaryScreen()
        if target_screen is None:
            return
        available = target_screen.availableGeometry().adjusted(
            12,
            12,
            -12,
            -12,
        )
        self._fit_to_available_geometry(available)

    def _fit_to_available_geometry(self, available: QRect) -> None:
        if available.isEmpty():
            return
        self._fit_generation += 1
        self.setMinimumSize(
            min(self.minimumWidth(), max(1, available.width())),
            min(self.minimumHeight(), max(1, available.height())),
        )
        frame = self.frameGeometry()
        frame_extra_width = max(0, frame.width() - self.width())
        frame_extra_height = max(0, frame.height() - self.height())
        maximum_width = max(1, available.width() - frame_extra_width)
        maximum_height = max(1, available.height() - frame_extra_height)
        target_width = max(
            1,
            min(
            self._preferred_panel_size.width(),
            maximum_width,
            ),
        )
        target_height = max(
            1,
            min(
            self._preferred_panel_size.height(),
            maximum_height,
            ),
        )

        self._fitting_to_screen = True
        try:
            old_minimum = self.minimumSize()
            old_maximum = self.maximumSize()
            self.setFixedSize(target_width, target_height)
            self.resize(target_width, target_height)
            frame = self.frameGeometry()
            left = min(
                max(frame.left(), available.left()),
                max(available.left(), available.right() - frame.width() + 1),
            )
            top = min(
                max(frame.top(), available.top()),
                max(available.top(), available.bottom() - frame.height() + 1),
            )
            frame_offset = self.pos() - frame.topLeft()
            self.move(left + frame_offset.x(), top + frame_offset.y())
            restored_minimum = (
                QSize(
                    min(old_minimum.width(), maximum_width),
                    min(old_minimum.height(), maximum_height),
                )
                if (
                    old_minimum.width() > maximum_width
                    or old_minimum.height() > maximum_height
                )
                else old_minimum
            )
            defer_call(self, lambda: (
                    self.setMinimumSize(restored_minimum),
                    self.setMaximumSize(old_maximum),
                ), 0)
        finally:
            self._fitting_to_screen = False


class ProcessingWindow(_MonitorAwarePanelWindow):
    user_hidden = pyqtSignal()

    def __init__(self, panel: ProcessingPanel, parent=None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle("athina Operations Panel")
        self._preferred_panel_size = QSize(420, 620)
        self.resize(self._preferred_panel_size)
        self.setCentralWidget(panel)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.user_hidden.emit()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class OneDOperationsPanel(QWidget):
    """Standalone panel for operations on one-dimensional datasets."""

    operation_result_requested = pyqtSignal(
        object,
        str,
        object,
        object,
        str,
        object,
    )
    baseline_requested = pyqtSignal(object, str)
    background_requested = pyqtSignal(object, str)
    peak_fit_requested = pyqtSignal(object, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._target = None
        self._profile_type = "line"
        self._target_label_text = "Target: no active 1D profile"
        self._smoothing_labels: dict[QWidget, QLabel] = {}

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        title = QLabel("1D data processing")
        set_label_role(title, "title")
        self.lbl_target = QLabel(self._target_label_text)
        self.lbl_target.setWordWrap(True)
        set_label_role(self.lbl_target, "heading")
        layout.addWidget(title)
        layout.addWidget(self.lbl_target)

        operations_group = QGroupBox("Operations")
        operations_layout = QVBoxLayout(operations_group)
        operations_layout.setContentsMargins(6, 7, 6, 6)
        operations_layout.setSpacing(4)
        self.operations_bar = ProfileOperationsBar(
            None,
            None,
            self,
            expanded=True,
        )
        self.operations_bar.setEnabled(False)
        self.operations_bar.set_removal_controls_visible(False)
        self.operations_bar.set_smoothing_controls_visible(False)
        operations_layout.addWidget(self.operations_bar)
        self._style_group_box(operations_group)
        layout.addWidget(operations_group)

        smoothing_group = QGroupBox("Smoothing")
        smoothing_layout = QVBoxLayout(smoothing_group)
        smoothing_layout.setContentsMargins(6, 7, 6, 6)
        smoothing_layout.setSpacing(5)
        smoothing_top = QHBoxLayout()
        smoothing_top.setContentsMargins(0, 0, 0, 0)
        smoothing_top.setSpacing(6)
        smoothing_top.addWidget(QLabel("Algorithm"))
        self.cmb_smoothing_algorithm = QComboBox()
        self.cmb_smoothing_algorithm.setMinimumContentsLength(8)
        self.cmb_smoothing_algorithm.setMaximumWidth(170)
        for key, label in SMOOTHING_ALGORITHMS:
            self.cmb_smoothing_algorithm.addItem(label, key)
        smoothing_top.addWidget(self.cmb_smoothing_algorithm)
        self.btn_apply_smoothing = QPushButton("Smooth")
        self._style_round_button(self.btn_apply_smoothing, primary=True)
        self.btn_apply_smoothing.setEnabled(False)
        smoothing_top.addWidget(self.btn_apply_smoothing)
        smoothing_top.addStretch()
        smoothing_layout.addLayout(smoothing_top)

        smoothing_grid = QGridLayout()
        smoothing_grid.setContentsMargins(0, 0, 0, 0)
        smoothing_grid.setHorizontalSpacing(5)
        smoothing_grid.setVerticalSpacing(4)
        self.spin_smoothing_window = QSpinBox()
        self.spin_smoothing_window.setRange(3, 999)
        self.spin_smoothing_window.setSingleStep(2)
        self.spin_smoothing_window.setValue(5)
        self.spin_smoothing_window.setFixedWidth(72)
        self.spin_smoothing_passes = QSpinBox()
        self.spin_smoothing_passes.setRange(1, 50)
        self.spin_smoothing_passes.setValue(1)
        self.spin_smoothing_passes.setFixedWidth(64)
        self.spin_smoothing_sigma = QDoubleSpinBox()
        self.spin_smoothing_sigma.setRange(0.01, 999.0)
        self.spin_smoothing_sigma.setDecimals(4)
        self.spin_smoothing_sigma.setSingleStep(0.25)
        self.spin_smoothing_sigma.setValue(1.0)
        self.spin_smoothing_sigma.setFixedWidth(86)
        self.spin_smoothing_percentile = QDoubleSpinBox()
        self.spin_smoothing_percentile.setRange(0.0, 100.0)
        self.spin_smoothing_percentile.setDecimals(2)
        self.spin_smoothing_percentile.setSingleStep(5.0)
        self.spin_smoothing_percentile.setValue(50.0)
        self.spin_smoothing_percentile.setFixedWidth(82)
        self.spin_smoothing_polynomial = QSpinBox()
        self.spin_smoothing_polynomial.setRange(0, 12)
        self.spin_smoothing_polynomial.setValue(2)
        self.spin_smoothing_polynomial.setFixedWidth(64)
        self.spin_smoothing_span = QDoubleSpinBox()
        self.spin_smoothing_span.setRange(1.0, 100.0)
        self.spin_smoothing_span.setDecimals(2)
        self.spin_smoothing_span.setSingleStep(2.5)
        self.spin_smoothing_span.setSuffix(" %")
        self.spin_smoothing_span.setValue(15.0)
        self.spin_smoothing_span.setFixedWidth(86)
        self.spin_smoothing_robust = QSpinBox()
        self.spin_smoothing_robust.setRange(0, 10)
        self.spin_smoothing_robust.setValue(2)
        self.spin_smoothing_robust.setFixedWidth(64)
        self.edit_smoothing_coefficients = QLineEdit("1, 2, 1")
        self.edit_smoothing_coefficients.setMinimumWidth(120)
        self.edit_smoothing_coefficients.setMaximumWidth(180)
        controls = (
            ("Window", self.spin_smoothing_window),
            ("Passes", self.spin_smoothing_passes),
            ("Sigma", self.spin_smoothing_sigma),
            ("Percentile", self.spin_smoothing_percentile),
            ("Polynomial", self.spin_smoothing_polynomial),
            ("Span", self.spin_smoothing_span),
            ("Robust", self.spin_smoothing_robust),
            ("Coeffs", self.edit_smoothing_coefficients),
        )
        for index, (label, widget) in enumerate(controls):
            row = index // 2
            column = 2 * (index % 2)
            self._add_smoothing_control(
                smoothing_grid,
                row,
                column,
                label,
                widget,
            )
        smoothing_layout.addLayout(smoothing_grid)
        self._style_group_box(smoothing_group)
        layout.addWidget(smoothing_group)

        baseline_group = QGroupBox("Background / baseline")
        baseline_layout = QVBoxLayout(baseline_group)
        baseline_layout.setContentsMargins(6, 7, 6, 6)
        baseline_layout.setSpacing(4)
        self.btn_baseline = QPushButton("Baseline...")
        self._style_round_button(self.btn_baseline)
        self.btn_baseline.setEnabled(False)
        self.btn_baseline.setToolTip(
            "Open Baseline Controls for the active 1D profile."
        )
        self.btn_background = QPushButton("Background...")
        self._style_round_button(self.btn_background)
        self.btn_background.setEnabled(False)
        self.btn_background.setToolTip(
            "Open XPS Background Controls for linear, Shirley, or Tougaard "
            "background subtraction."
        )
        baseline_row = QHBoxLayout()
        baseline_row.setContentsMargins(0, 0, 0, 0)
        baseline_row.addWidget(self.btn_baseline)
        baseline_row.addWidget(self.btn_background)
        baseline_layout.addLayout(baseline_row)
        self._style_group_box(baseline_group)
        layout.addWidget(baseline_group)

        fitting_group = QGroupBox("Fitting")
        fitting_layout = QVBoxLayout(fitting_group)
        fitting_layout.setContentsMargins(6, 7, 6, 6)
        fitting_layout.setSpacing(4)
        self.btn_peak_fit = QPushButton("Peak fitting...")
        self._style_round_button(self.btn_peak_fit, primary=True)
        self.btn_peak_fit.setEnabled(False)
        self.btn_peak_fit.setToolTip(
            "Fit the active 1D profile with peaks (Voigt, Gaussian, "
            "Lorentzian, Doniach–Šunjić), edge steps and a background: XPS "
            "core levels and XAS edges"
        )
        fitting_row = QHBoxLayout()
        fitting_row.setContentsMargins(0, 0, 0, 0)
        fitting_row.addWidget(self.btn_peak_fit)
        fitting_row.addStretch()
        fitting_layout.addLayout(fitting_row)
        self._style_group_box(fitting_group)
        layout.addWidget(fitting_group)

        note = QLabel(
            "Activate a line, XPS, Z, or saved profile window to make it the "
            "operation target."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        layout.addStretch()
        layout.addWidget(note)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumSize(0, 0)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._scroll = scroll
        # Process ▾ in a profile window opens the panel at one of these:
        # (group, the control that gets the keyboard focus).
        self._sections: dict[str, tuple[QWidget, QWidget]] = {
            "operations": (operations_group, self.operations_bar.btn_normalize_average),
            "smoothing": (smoothing_group, self.cmb_smoothing_algorithm),
            "baseline": (baseline_group, self.btn_baseline),
            "fitting": (fitting_group, self.btn_peak_fit),
        }

        self.operations_bar.result_ready.connect(self._emit_operation_result)
        self.operations_bar.remove_profile_requested.connect(
            self._remove_extra_profile
        )
        self.cmb_smoothing_algorithm.currentIndexChanged.connect(
            self._update_smoothing_parameter_state
        )
        self.btn_apply_smoothing.clicked.connect(
            self._apply_smoothing_from_panel
        )
        self.btn_baseline.clicked.connect(
            lambda: self.baseline_requested.emit(
                self._target,
                self._profile_type,
            )
        )
        self.btn_background.clicked.connect(
            lambda: self.background_requested.emit(
                self._target,
                self._profile_type,
            )
        )
        self.btn_peak_fit.clicked.connect(
            lambda: self.peak_fit_requested.emit(
                self._target,
                self._profile_type,
            )
        )
        self._update_smoothing_parameter_state()

    @staticmethod
    def _style_group_box(group: QGroupBox) -> None:
        set_themed_style(group, "group_box")

    @staticmethod
    def _style_round_button(button: QPushButton, *, primary: bool = False) -> None:
        button.setMinimumHeight(24)
        button.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        set_button_role(
            button,
            "primary" if primary else "neutral",
            radius=11,
            padding="2px 12px",
            bold=True,
        )

    def _add_smoothing_control(
        self,
        layout: QGridLayout,
        row: int,
        column: int,
        label_text: str,
        widget: QWidget,
    ) -> None:
        label = QLabel(label_text)
        set_themed_style(label, "small_hint")
        layout.addWidget(label, row, column)
        layout.addWidget(widget, row, column + 1)
        self._smoothing_labels[widget] = label

    def _set_smoothing_control_enabled(
        self,
        widget: QWidget,
        enabled: bool,
    ) -> None:
        widget.setEnabled(bool(enabled))
        label = self._smoothing_labels.get(widget)
        if label is not None:
            label.setEnabled(bool(enabled))

    def _update_smoothing_parameter_state(self) -> None:
        algorithm = str(self.cmb_smoothing_algorithm.currentData() or "binomial")
        uses_window = algorithm in {
            "box",
            "median",
            "savitzky_golay",
            "percentile",
            "minimum",
            "maximum",
            "hampel",
        }
        self._set_smoothing_control_enabled(
            self.spin_smoothing_window,
            uses_window,
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_passes,
            algorithm == "binomial",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_sigma,
            algorithm in {"gaussian", "hampel"},
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_percentile,
            algorithm == "percentile",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_polynomial,
            algorithm == "savitzky_golay",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_span,
            algorithm == "loess",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_robust,
            algorithm == "loess",
        )
        self._set_smoothing_control_enabled(
            self.edit_smoothing_coefficients,
            algorithm == "custom",
        )

    def _smoothing_parameters(self) -> dict:
        return {
            "algorithm": str(
                self.cmb_smoothing_algorithm.currentData() or "binomial"
            ),
            "window": int(self.spin_smoothing_window.value()),
            "passes": int(self.spin_smoothing_passes.value()),
            "sigma": float(self.spin_smoothing_sigma.value()),
            "percentile": float(self.spin_smoothing_percentile.value()),
            "polynomial_order": int(self.spin_smoothing_polynomial.value()),
            "span_percent": float(self.spin_smoothing_span.value()),
            "robust_iterations": int(self.spin_smoothing_robust.value()),
            "coefficients": self.edit_smoothing_coefficients.text(),
        }

    def _apply_smoothing_from_panel(self) -> None:
        self.operations_bar.apply_smoothing(self._smoothing_parameters())

    def set_profile_target(
        self,
        target,
        *,
        label: str | None = None,
        profile_type: str = "line",
    ) -> None:
        self._target = target
        self._profile_type = str(profile_type or "line")
        if target is None:
            self._target_label_text = "Target: no active 1D profile"
            self.lbl_target.setText(self._target_label_text)
            self.operations_bar.set_target(None, None)
            self.operations_bar.set_removal_controls_visible(False)
            self.btn_baseline.setEnabled(False)
            self.btn_background.setEnabled(False)
            self.btn_peak_fit.setEnabled(False)
            self.btn_apply_smoothing.setEnabled(False)
            return
        data_provider = getattr(target, "_operation_profile_data", None)
        plot_widget = getattr(target, "plot_widget", None)
        if not callable(data_provider) or plot_widget is None:
            self._target_label_text = "Target: no active 1D profile"
            self.lbl_target.setText(self._target_label_text)
            self.operations_bar.set_target(None, None)
            self.operations_bar.set_removal_controls_visible(False)
            self.btn_baseline.setEnabled(False)
            self.btn_background.setEnabled(False)
            self.btn_peak_fit.setEnabled(False)
            self.btn_apply_smoothing.setEnabled(False)
            return
        self._target_label_text = f"Target: {label or target.windowTitle()}"
        self.lbl_target.setText(self._target_label_text)
        self.operations_bar.set_target(plot_widget, data_provider)
        self.operations_bar.set_removal_controls_visible(
            callable(getattr(target, "remove_dropped_profile", None))
        )
        self.btn_baseline.setEnabled(True)
        self.btn_background.setEnabled(True)
        self.btn_peak_fit.setEnabled(True)
        self.btn_apply_smoothing.setEnabled(True)

    def refresh_target(self) -> None:
        self.set_profile_target(
            self._target,
            label=self._target_label_text.removeprefix("Target: "),
            profile_type=self._profile_type,
        )

    def show_section(self, name: str) -> None:
        """Scroll to one group of the panel ("operations", "smoothing",
        "baseline" or "fitting") and put the keyboard focus in it."""
        group, focus = self._sections.get(name, (None, None))
        if group is None:
            return
        self._scroll.ensureWidgetVisible(group, 0, 8)
        if focus is not None and focus.isEnabled():
            focus.setFocus(Qt.FocusReason.OtherFocusReason)

    def _emit_operation_result(self, x, y, name: str, details: dict) -> None:
        if self._target is None:
            return
        self.operation_result_requested.emit(
            self._target,
            self._profile_type,
            x,
            y,
            name,
            details,
        )

    def _remove_extra_profile(self, index: int) -> None:
        target = self._target
        remover = getattr(target, "remove_dropped_profile", None)
        if callable(remover):
            remover(int(index))
            self.refresh_target()


class OneDOperationsWindow(_MonitorAwarePanelWindow):
    """Persistent standalone window for the 1D data processing panel."""

    user_hidden = pyqtSignal()

    def __init__(self, panel: OneDOperationsPanel, parent=None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle("athina 1D data processing Panel")
        self.setCentralWidget(panel)
        self._preferred_panel_size = QSize(380, 520)
        self.resize(self._preferred_panel_size)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.user_hidden.emit()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class FourDProcessingWindow(_MonitorAwarePanelWindow):
    """Persistent standalone window for the 4D data processing panel
    (:attr:`ProcessingPanel.four_d_page`)."""

    user_hidden = pyqtSignal()

    def __init__(self, panel: QWidget, parent=None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self.setWindowTitle("athina 4D data processing Panel")
        self.setCentralWidget(panel)
        self._preferred_panel_size = QSize(380, 440)
        self.resize(self._preferred_panel_size)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.user_hidden.emit()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class IndividualProcessingWindow(_MonitorAwarePanelWindow):
    reattach_requested = pyqtSignal(str)

    def __init__(
        self,
        panel_id: str,
        title: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.panel_id = str(panel_id)
        self._allow_close = False
        self.setWindowTitle(f"athina {title} Panel")

    def set_panel_widget(self, widget: QWidget) -> None:
        if self.centralWidget() is widget:
            return
        widget.setWindowFlags(Qt.WindowType.Widget)
        widget.setParent(self)
        self.setCentralWidget(widget)
        self._preferred_panel_size = QSize(
            min(self._preferred_panel_size.width(), 420),
            min(self._preferred_panel_size.height(), 620),
        )
        self.resize(self._preferred_panel_size)
        widget.show()

    def take_panel_widget(self) -> QWidget | None:
        widget = self.takeCentralWidget()
        if widget is not None:
            widget.hide()
            widget.setParent(None)
        return widget

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        self.reattach_requested.emit(self.panel_id)
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class SaveProgressDialog(QDialog):
    """Shown while a slow save is being written; it cannot be closed."""

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Saving")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(340)
        self._finished = False
        layout = QVBoxLayout(self)
        self.label = QLabel(f"Saving {name}…")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        layout.addWidget(self.label)
        layout.addWidget(self.progress)

    def set_progress(self, done: int, total: int) -> None:
        if total > 0:
            self.progress.setValue(min(1000, int(1000 * done / total)))

    def finish(self) -> None:
        self._finished = True
        self.close()
        self.deleteLater()

    def reject(self) -> None:  # Escape does not cancel a save
        if self._finished:
            super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self._finished:
            event.ignore()
            return
        super().closeEvent(event)


class CleanupExperimentDialog(QDialog):
    """Operations > Cleanup experiment: the large datasets, ticked for deletion."""

    # Memory: the data plus its separate original copy (what deleting frees).
    COLUMNS = ("Dataset", "Folder", "Memory (MB)", "Shape", "Displayed")

    def __init__(self, candidates: list[dict], threshold_mb: float, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cleanup experiment")
        self.resize(720, 460)
        layout = QVBoxLayout(self)
        total = sum(entry["size_mb"] for entry in candidates)
        summary = QLabel(
            f"{len(candidates)} dataset(s) larger than {threshold_mb:g} MB "
            f"({total:.1f} MB in all). Untick the ones to keep."
        )
        summary.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self.COLUMNS))
        self.tree.setHeaderLabels(list(self.COLUMNS))
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        for entry in candidates:
            row = QTreeWidgetItem(
                [
                    entry["name"],
                    entry["path"].rsplit("/", 1)[0] if "/" in entry["path"] else "",
                    f"{entry['size_mb']:.1f}",
                    entry["shape"],
                    "yes" if entry["displayed"] else "",
                ]
            )
            row.setData(0, Qt.ItemDataRole.UserRole, entry["item_id"])
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setCheckState(0, Qt.CheckState.Checked)
            row.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.tree.addTopLevelItem(row)
        for column in range(len(self.COLUMNS)):
            self.tree.resizeColumnToContents(column)
        tick_row = QHBoxLayout()
        self.btn_tick_all = QPushButton("Tick all")
        self.btn_untick_all = QPushButton("Untick all")
        for button in (self.btn_tick_all, self.btn_untick_all):
            set_button_role(button, "neutral", padding="3px 12px")
            tick_row.addWidget(button)
        tick_row.addStretch(1)
        self.chk_force = QCheckBox("Force delete displayed datasets")
        self.chk_force.setToolTip(
            "Close the windows that show these datasets and delete them too."
        )
        hint = QLabel(
            "Datasets shown in a window are skipped and kept, unless "
            "“Force delete displayed datasets” is ticked: then their windows "
            "are closed and they are deleted."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        buttons = QHBoxLayout()
        self.btn_proceed = QPushButton("Proceed")
        set_button_role(self.btn_proceed, "danger", padding="3px 14px")
        self.btn_cancel = QPushButton("Cancel")
        set_button_role(self.btn_cancel, "neutral", padding="3px 14px")
        buttons.addStretch(1)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_proceed)
        layout.addWidget(summary)
        layout.addWidget(self.tree, stretch=1)
        layout.addLayout(tick_row)
        layout.addWidget(self.chk_force)
        layout.addWidget(hint)
        layout.addLayout(buttons)
        self.btn_tick_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        self.btn_untick_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        self.btn_proceed.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        self.tree.itemChanged.connect(lambda *_args: self._update_proceed())
        self._update_proceed()

    def _rows(self) -> list:
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def _set_all(self, state) -> None:
        for row in self._rows():
            row.setCheckState(0, state)

    def _update_proceed(self) -> None:
        self.btn_proceed.setEnabled(bool(self.checked_ids()))

    def checked_ids(self) -> list[str]:
        return [
            str(row.data(0, Qt.ItemDataRole.UserRole))
            for row in self._rows()
            if row.checkState(0) == Qt.CheckState.Checked
        ]

    def force_delete_displayed(self) -> bool:
        return self.chk_force.isChecked()


class RegionStatisticsDialog(QDialog):
    """Region statistics (Igor WaveStats) shown beside the image window."""

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("ROI stats")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(460, 380)
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setPlainText(str(text))
        row = QHBoxLayout()
        btn_copy = QPushButton("Copy")
        set_button_role(btn_copy, "neutral", padding="3px 12px")
        btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.text.toPlainText())
        )
        btn_close = QPushButton("Close")
        set_button_role(btn_close, "neutral", padding="3px 12px")
        btn_close.clicked.connect(self.close)
        row.addStretch(1)
        row.addWidget(btn_copy)
        row.addWidget(btn_close)
        layout.addWidget(self.text)
        layout.addLayout(row)


class MeasurementReportWindow(QDialog):
    closed = pyqtSignal()
    save_requested = pyqtSignal()
    angle_toggled = pyqtSignal(bool)
    undo_requested = pyqtSignal()
    clear_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Image measurements")
        self.resize(470, 350)
        self.setMinimumHeight(330)
        layout = QVBoxLayout(self)
        self.lbl_mode = QLabel()
        self.lbl_mode.setStyleSheet("font-weight: 700;")
        self.lbl_positions = QLabel()
        self.lbl_positions.setWordWrap(True)
        self.lbl_positions.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.lbl_values = QLabel()
        self.lbl_values.setWordWrap(True)
        self.lbl_values.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        set_label_role(self.lbl_values, "panel")
        self.lbl_values.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        note = QLabel(
            "Drag red cursor 1 and blue cursor 2 on the image. With Angle "
            "on, drag the large amber crosshair to set the corner where "
            "the angle is measured. Save marks the measurement on the "
            "image."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        button_row = QHBoxLayout()
        self.btn_save = QPushButton("Save")
        self.btn_save.setToolTip(
            "Mark the current distance (or angle, with Angle on) on the image"
        )
        set_button_role(self.btn_save, "primary", padding="3px 12px")
        self.btn_angle = QPushButton("Angle")
        self.btn_angle.setCheckable(True)
        self.btn_angle.setToolTip(
            "Measure the angle at an extra cursor instead of the distance"
        )
        set_button_role(self.btn_angle, "toggle", padding="3px 12px")
        self.btn_undo = QPushButton("Undo")
        self.btn_undo.setToolTip("Remove the last saved marking")
        set_button_role(self.btn_undo, "neutral", padding="3px 12px")
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setToolTip("Remove all saved markings from the image")
        set_button_role(self.btn_clear, "danger", padding="3px 12px")
        button_row.addWidget(self.btn_save)
        button_row.addWidget(self.btn_angle)
        button_row.addStretch(1)
        button_row.addWidget(self.btn_undo)
        button_row.addWidget(self.btn_clear)
        self.btn_save.clicked.connect(self.save_requested)
        self.btn_angle.toggled.connect(self.angle_toggled)
        self.btn_undo.clicked.connect(self.undo_requested)
        self.btn_clear.clicked.connect(self._confirm_clear)
        layout.addWidget(self.lbl_mode)
        layout.addWidget(self.lbl_positions)
        layout.addWidget(self.lbl_values)
        layout.addLayout(button_row)
        layout.addWidget(note)

    def _confirm_clear(self) -> None:
        answer = QMessageBox.question(
            self,
            "Clear markings",
            "Remove all saved measurement markings from this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.clear_requested.emit()

    def set_markings_available(self, available: bool, count: int = 0) -> None:
        """Enable the buttons (not for plane measurements) and Undo/Clear
        only when markings exist."""
        for button in (self.btn_save, self.btn_angle):
            button.setEnabled(bool(available))
        for button in (self.btn_undo, self.btn_clear):
            button.setEnabled(bool(available) and int(count) > 0)

    def set_report(
        self,
        mode: str,
        text: str,
        positions_html: str = "",
    ) -> None:
        self.lbl_mode.setText(
            "Angle measurement"
            if str(mode) == "angle"
            else "Distance measurement"
        )
        self.btn_angle.blockSignals(True)
        self.btn_angle.setChecked(str(mode) == "angle")
        self.btn_angle.blockSignals(False)
        self.lbl_positions.setText(str(positions_html))
        self.lbl_values.setText(str(text))

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)


class StackDisplayWindow(QMainWindow):
    closed = pyqtSignal(str)
    activated = pyqtSignal(str)
    frame_changed = pyqtSignal(str, int)
    # 4D data: another chunk asked for, and the All chunks switch.
    chunk_changed = pyqtSignal(str, int)
    all_chunks_toggled = pyqtSignal(str, bool)
    roi_changed = pyqtSignal(str)
    line_roi_changed = pyqtSignal(str)
    line_roi_finished = pyqtSignal(str)
    # An ROI or line drawing stopped unfinished (the drawing tools took over).
    drawing_stopped = pyqtSignal(str)
    source_geometry_requested = pyqtSignal(str)
    profile_overview_requested = pyqtSignal(str)
    measurement_saved = pyqtSignal(str, object)
    measurement_mode_changed = pyqtSignal(str, str)
    # The drawing's records after each change made with the drawing tools.
    drawing_changed = pyqtSignal(str, object)
    # ⌘⌫ in the window: close it and remove its dataset (the app asks).
    close_and_remove_requested = pyqtSignal(str)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        title: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.stack = stack
        self.current_index = 0
        # The marks of the dataset's saved profiles, from the main window:
        # () -> [{"mark_id", "geometry", "source", "text", "default_text",
        # "style", "hidden"}, …] (see ImageViewer.profile_mark_record).
        self.profile_marks: Callable[[], list[dict]] | None = None
        self._contrast_mode = "mean_sigma"
        self._has_contrast_levels = False
        # The pixels the contrast was last taken from (contrast_region_key).
        self._contrast_region = None
        self._suspend_contrast_updates = False
        self._measurement_mode = "distance"
        self._measurement_scale = 1.0
        self._measurement_scale_reference: float | None = None
        self._measurement_reciprocal = False
        self._measurement_two_pi = False
        self._tight_resize_running = False
        self._tight_resize_axis = "width"
        self._tight_resize_levels = None
        self._tight_resize_ready = False
        # Viewer size from the saved window defaults, applied at first show.
        self._launch_viewer_size: tuple[int, int] | None = None
        self._syncing_histogram_fields = False
        self.measurement_report = MeasurementReportWindow(self)
        self.measurement_report.closed.connect(self.stop_measurement)
        self.measurement_report.save_requested.connect(
            lambda: self.save_measurement_mark(self._measurement_mode)
        )
        self.measurement_report.angle_toggled.connect(
            self._measurement_angle_toggled
        )
        self.measurement_report.undo_requested.connect(
            self.undo_measurement_annotation
        )
        self.measurement_report.clear_requested.connect(
            self.clear_measurement_annotations
        )
        self.signals = PEEMSignals()
        self.setWindowTitle(title)
        self.resize(950, 720)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)  # the image gets the space
        layout.setSpacing(4)
        toolbar_row = QHBoxLayout()
        self.toolbar = QWidget()
        primary_controls = FlowLayout(self.toolbar, spacing=3)
        self.btn_auto_contrast = QPushButton("Auto")
        self.btn_auto_contrast.setToolTip(
            "Auto contrast (minimum to maximum) for the whole image, "
            "calculated from the marquee when Hist is on, otherwise from the "
            "visible area."
        )
        self.btn_hist_mean_sigma = QPushButton("µ±3σ")
        self.btn_hist_mean_sigma.setToolTip(
            "Set levels to mean ± three sigma for the whole image, "
            "calculated from the marquee when Hist is on, otherwise from the "
            "visible area."
        )
        self.btn_hist = QPushButton("Hist")
        self.btn_hist.setToolTip(
            "Show or hide the histogram and precise low/high level fields."
        )
        self.btn_show_acquisition = QPushButton(
            "Show acquisition geometry"
        )
        self.btn_show_acquisition.hide()
        self.btn_show_profiles = QPushButton("Show saved profiles")
        self.btn_show_profiles.hide()
        self.btn_copy_display = QPushButton("Copy")
        self.btn_copy_display.setToolTip(
            "Copy the displayed image with axes and annotations"
        )
        for button, width in (
            (self.btn_auto_contrast, 50),
            (self.btn_hist_mean_sigma, 54),
            (self.btn_hist, 66),
            (self.btn_copy_display, 34),
        ):
            button.setFixedWidth(width)
        self.btn_copy_display.setText("")
        self.btn_copy_display.setAccessibleName("Copy")
        set_icon(self.btn_copy_display, "copy", size=15)
        set_icon(self.btn_hist, "histogram", size=14)
        for button in (self.btn_auto_contrast, self.btn_hist_mean_sigma, self.btn_copy_display):
            set_button_role(button, "neutral", **HISTOGRAM_TOGGLE_METRICS)
        self.chk_lock_levels = QCheckBox("Lock")
        self.chk_lock_levels.setChecked(False)
        self.chk_lock_levels.setToolTip(
            "Lock contrast and freeze the histogram levels."
        )
        self.chk_lock_levels.hide()
        # Toggle buttons: "1:1" in a square, "t" (Tight) in a filled square.
        self.chk_lock_aspect = QPushButton()
        configure_aspect_toggle(self.chk_lock_aspect, tight=False)
        self.chk_tight_area = QPushButton()
        configure_aspect_toggle(self.chk_tight_area, tight=True)
        self.chk_lock_levels.setSizePolicy(
            QSizePolicy.Policy.Minimum,
            QSizePolicy.Policy.Preferred,
        )
        self.chk_lock_levels.setMinimumWidth(
            self.chk_lock_levels.sizeHint().width() + 1
        )
        self.edit_hist_low = QLineEdit()
        self.edit_hist_high = QLineEdit()
        self.lbl_hist_low = QLabel("H<sub>low</sub>")
        self.lbl_hist_high = QLabel("H<sub>high</sub>")
        for label in (self.lbl_hist_low, self.lbl_hist_high):
            label.setToolTip("Histogram display level")
            label.hide()
        for edit, placeholder in (
            (self.edit_hist_low, "low"),
            (self.edit_hist_high, "high"),
        ):
            edit.setPlaceholderText(placeholder)
            edit.setMinimumWidth(0)
            edit.setFixedWidth(HISTOGRAM_LEVEL_FIELD_WIDTH)
            edit.setAlignment(
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
            )
            edit.setSizePolicy(
                QSizePolicy.Policy.Fixed,
                QSizePolicy.Policy.Fixed,
            )
            edit.setToolTip("Set histogram display level")
            edit.hide()
        self.lbl_frame = QLabel()
        self.lbl_frame.hide()
        self.lbl_frame.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.lbl_active = QLabel("Active")
        self.lbl_active.setToolTip(
            "Operations and shortcuts act on this window."
        )
        set_label_role(self.lbl_active, "badge")
        self.lbl_active.hide()
        # One toolbar row: contrast, histogram and copy, then the view
        # options. The histogram level fields get their own row, shown only
        # while the histogram is visible.
        primary_controls.addWidget(self.btn_hist)
        primary_controls.addWidget(self.chk_lock_aspect)
        primary_controls.addWidget(self.chk_tight_area)
        primary_controls.addSpacing(12)
        primary_controls.addWidget(self.btn_copy_display)
        primary_controls.addSpacing(8)
        primary_controls.addWidget(self.btn_show_acquisition)
        primary_controls.addWidget(self.btn_show_profiles)
        self.toolbar.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        toolbar_row.addWidget(self.toolbar, stretch=1)
        toolbar_row.addWidget(
            self.lbl_active,
            alignment=Qt.AlignmentFlag.AlignTop,
        )
        self.histogram_row = build_histogram_row(
            buttons=(self.btn_auto_contrast, self.btn_hist_mean_sigma),
            lock=self.chk_lock_levels,
            low=(self.lbl_hist_low, self.edit_hist_low),
            high=(self.lbl_hist_high, self.edit_hist_high),
        )

        self.viewer = PEEMImageView(self.signals)
        configure_histogram_toggle(
            self.btn_hist,
            self.viewer.hist,
            visible=False,
        )
        # One height for the toolbar buttons, whatever the fonts.
        for button in (self.chk_lock_aspect, self.chk_tight_area, self.btn_copy_display):
            button.setFixedHeight(self.btn_hist.sizeHint().height())
        self.viewer.hist.sigLevelsChanged.connect(
            self._update_histogram_level_fields
        )
        self.edit_hist_low.editingFinished.connect(
            self._apply_histogram_level_fields
        )
        self.edit_hist_high.editingFinished.connect(
            self._apply_histogram_level_fields
        )
        self.viewer.set_layer_wheel_callback(
            lambda step: self.set_frame(self.current_index + step),
            enabled=lambda: self.stack.n_images > 1,
        )
        self.viewer.set_measurement_changed_callback(
            self._update_measurement_report
        )
        self.viewer.marquee.add_action(
            "Auto contrast here", self.auto_contrast_in_rect
        )
        # With Hist on, Auto and µ±3σ use the marquee region (the levels
        # still apply to the whole image).
        self.viewer.contrast_rect_provider = (
            lambda: self.viewer.marquee.marquee()
            if self.btn_hist.isChecked()
            else None
        )
        self._contrast_update_timer = QTimer(self)
        self._contrast_update_timer.setSingleShot(True)
        self._contrast_update_timer.setInterval(30)
        self._contrast_update_timer.timeout.connect(
            self._update_contrast_after_view_change
        )
        self._tight_resize_timer = QTimer(self)
        self._tight_resize_timer.setSingleShot(True)
        self._tight_resize_timer.setInterval(160)
        self._tight_resize_timer.timeout.connect(
            self._apply_tight_area_resize
        )
        self._tight_contrast_timer = QTimer(self)
        self._tight_contrast_timer.setSingleShot(True)
        self._tight_contrast_timer.setInterval(80)
        self._tight_contrast_timer.timeout.connect(
            self._restore_tight_resize_contrast
        )
        self._tight_ready_timer = QTimer(self)
        self._tight_ready_timer.setSingleShot(True)
        self._tight_ready_timer.setInterval(0)
        self._tight_ready_timer.timeout.connect(
            self._tight_display_became_ready
        )
        self.viewer.plot.vb.sigRangeChanged.connect(
            self._schedule_visible_contrast_update
        )
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(0, stack.n_images - 1))
        self.slider.setTracking(True)
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setToolTip(
            "Displayed layer (0-based) / number of layers"
        )
        self.spin_layer.setFixedWidth(96)
        self.lbl_layer_info = QLabel()
        self.lbl_layer_info.setToolTip("Layer axis value")
        set_label_role(self.lbl_layer_info, "hint")
        tabular_digits(self.lbl_layer_info)
        tabular_digits(self.spin_layer)
        self.layer_controls = QWidget()
        slider_row = QHBoxLayout(self.layer_controls)
        slider_row.setContentsMargins(0, 0, 0, 0)
        # 4D data: a chunk row above the layer row; both rows are labelled
        # then. Hidden for 3D data.
        self.lbl_layer_caption = QLabel("Layer")
        self.lbl_chunk_caption = QLabel("Chunk")
        caption_width = 4 + max(
            self.lbl_layer_caption.fontMetrics().horizontalAdvance(text)
            for text in ("Layer", "Chunk")
        )
        for caption in (self.lbl_layer_caption, self.lbl_chunk_caption):
            set_label_role(caption, "hint")
            caption.setFixedWidth(caption_width)
        self.lbl_layer_caption.hide()
        slider_row.addWidget(self.lbl_layer_caption)
        slider_row.addWidget(self.slider, stretch=1)
        slider_row.addSpacing(6)
        slider_row.addWidget(self.spin_layer)
        slider_row.addWidget(self.lbl_layer_info)
        self.chunk_slider = QSlider(Qt.Orientation.Horizontal)
        self.chunk_slider.setTracking(True)
        self.spin_chunk = QSpinBox()
        self.spin_chunk.setToolTip(
            "Displayed chunk (0-based) / number of chunks (↑/↓)"
        )
        self.spin_chunk.setFixedWidth(96)
        self.lbl_chunk_info = QLabel()
        self.lbl_chunk_info.setToolTip("Chunk axis value")
        set_label_role(self.lbl_chunk_info, "hint")
        tabular_digits(self.lbl_chunk_info)
        tabular_digits(self.spin_chunk)
        self.btn_all_chunks = QPushButton("All chunks")
        self.btn_all_chunks.setCheckable(True)
        set_button_role(self.btn_all_chunks, "toggle")
        self.btn_all_chunks.setToolTip(
            "On: processing (filters, background, normalising, binning, "
            "XMCD, drift correction…) applies to every chunk of this 4D "
            "dataset. Off: only to the chunk shown. Operations that change "
            "the image size always apply to every chunk."
        )
        self.chunk_controls = QWidget()
        chunk_row = QHBoxLayout(self.chunk_controls)
        chunk_row.setContentsMargins(0, 0, 0, 0)
        chunk_row.addWidget(self.lbl_chunk_caption)
        chunk_row.addWidget(self.chunk_slider, stretch=1)
        chunk_row.addSpacing(6)
        chunk_row.addWidget(self.spin_chunk)
        chunk_row.addWidget(self.lbl_chunk_info)
        chunk_row.addWidget(self.btn_all_chunks)
        self.chunk_controls.hide()
        self.lbl_combination_pair = QLabel()
        set_label_role(self.lbl_combination_pair, "heading")
        self.lbl_combination_pair.hide()
        self._combination_metadata_visible = False
        layout.addLayout(toolbar_row)
        layout.addWidget(self.histogram_row)
        layout.addWidget(self.chunk_controls)  # 4D only: the chunk slider
        layout.addWidget(self.layer_controls)  # the layer slider, on top
        layout.addWidget(self.viewer, stretch=1)
        layout.addWidget(self.lbl_combination_pair)
        self.setCentralWidget(panel)

        self.slider.valueChanged.connect(self.set_frame)
        # ←/→ step through the layers, ⇧ by 10; text fields keep the arrows.
        for keys, step in (("Left", -1), ("Right", 1), ("Shift+Left", -10), ("Shift+Right", 10)):
            QShortcut(QKeySequence(keys), self).activated.connect(
                lambda step=step: self.step_layer(step)
            )
        self.spin_layer.valueChanged.connect(self.set_frame)
        self.chunk_slider.valueChanged.connect(self._request_chunk)
        self.spin_chunk.valueChanged.connect(self._request_chunk)
        self.btn_all_chunks.toggled.connect(
            lambda enabled: self.all_chunks_toggled.emit(self.item_id, enabled)
        )
        # ↑/↓ step through the chunks of 4D data, ⇧ by 10. Only while the
        # chunk row is shown: other windows keep the arrow keys for the
        # focused control (the layer slider, a list).
        self._chunk_shortcuts = []
        for keys, step in (("Up", 1), ("Down", -1), ("Shift+Up", 10), ("Shift+Down", -10)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(lambda step=step: self.step_chunk(step))
            shortcut.setEnabled(False)
            self._chunk_shortcuts.append(shortcut)
        self.btn_auto_contrast.clicked.connect(self.auto_contrast)
        self.btn_hist_mean_sigma.clicked.connect(
            self.histogram_mean_3sigma
        )
        self.btn_hist.toggled.connect(
            self._refresh_tight_fit_after_layout_change
        )
        self.btn_hist.toggled.connect(
            self._set_histogram_field_visibility
        )
        self.btn_show_acquisition.clicked.connect(
            lambda: self.source_geometry_requested.emit(self.item_id)
        )
        self.btn_show_profiles.clicked.connect(
            lambda: self.profile_overview_requested.emit(self.item_id)
        )
        self.btn_copy_display.clicked.connect(
            self.copy_displayed_image_to_clipboard
        )
        # A window shortcut: Qt runs it before the app's key handling, so
        # the Data Browser's ⌘⌫ and Delete keep their meaning there, and
        # Delete still removes a selected measurement mark here.
        self.action_close_and_remove = QAction(
            "Close and remove dataset…", self
        )
        self.action_close_and_remove.setShortcut(
            QKeySequence(CLOSE_AND_REMOVE_SHORTCUT)
        )
        self.action_close_and_remove.setShortcutContext(
            Qt.ShortcutContext.WindowShortcut
        )
        self.action_close_and_remove.triggered.connect(
            lambda: self.close_and_remove_requested.emit(self.item_id)
        )
        self.addAction(self.action_close_and_remove)
        self.chk_lock_levels.toggled.connect(
            self._set_contrast_locked
        )
        self.chk_lock_aspect.toggled.connect(
            self._set_aspect_locked
        )
        self.chk_tight_area.toggled.connect(self._set_tight_area)
        self.signals.roi_changed.connect(self._on_viewer_roi_changed)
        self.signals.line_profile_changed.connect(
            lambda *_: self.line_roi_changed.emit(self.item_id)
        )
        self.signals.line_profile_finished.connect(
            lambda *_: self.line_roi_finished.emit(self.item_id)
        )
        self.signals.drawing_stopped.connect(
            lambda: self.drawing_stopped.emit(self.item_id)
        )
        self.set_frame(0)
        self._set_aspect_locked(self.chk_lock_aspect.isChecked())
        self.load_drawing()
        self.viewer.drawing_layer.changed.connect(self._drawing_records_changed)
        self._update_layer_controls()
        self._update_chunk_controls()

    def display_defaults(self) -> dict:
        """Return user-level display preferences for image windows."""
        return {
            "width": int(self.width()),
            "height": int(self.height()),
            "viewer_width": int(self.viewer.width()),
            "viewer_height": int(self.viewer.height()),
            "lock_contrast": bool(self.chk_lock_levels.isChecked()),
            # These are deliberately per-window controls. New display windows
            # always start with both disabled, even when older settings files
            # contain persisted values for them.
            "aspect_1_to_1": False,
            "tight_area": False,
            "contrast_mode": str(self._contrast_mode),
        }

    def display_state(self) -> dict:
        """Capture the image appearance separately from numerical data."""
        levels = self.viewer.hist.getLevels()
        return {
            "levels": list(levels) if levels is not None else None,
            "gradient": self.viewer.hist.gradient.saveState(),
            "contrast_mode": self._contrast_mode,
            "lock_contrast": self.chk_lock_levels.isChecked(),
            "hist_visible": self.btn_hist.isChecked(),
            "aspect_locked": self.chk_lock_aspect.isChecked(),
            "tight_display": self.chk_tight_area.isChecked(),
        }

    def restore_display_state(self, state: dict) -> None:
        if not isinstance(state, dict) or not state:
            return
        self._suspend_contrast_updates = True
        self._contrast_update_timer.stop()
        self._tight_contrast_timer.stop()
        try:
            self._contrast_mode = state.get("contrast_mode", self._contrast_mode)
            self.chk_lock_levels.setChecked(bool(state.get("lock_contrast", False)))
            self.btn_hist.setChecked(bool(state.get("hist_visible", False)))
            self.chk_lock_aspect.setChecked(bool(state.get("aspect_locked", False)))
            self.chk_tight_area.setChecked(bool(state.get("tight_display", False)))
            if isinstance(state.get("gradient"), dict):
                self.viewer.hist.gradient.restoreState(state["gradient"])
                self.viewer.hist.gradient.showTicks(False)
            levels = state.get("levels")
            self._pending_restored_levels = None
            if levels is not None and len(levels) == 2:
                low, high = map(float, levels)
                if np.isfinite(low) and np.isfinite(high) and low < high:
                    self._pending_restored_levels = (low, high)
                    self.viewer.hist.setLevels(low, high)
                    self._has_contrast_levels = True
        finally:
            # Apply again after queued geometry changes, before enabling the
            # normal contrast updates for subsequent user navigation.
            defer_call(self, self._finish_display_restore, 0)

    def _finish_display_restore(self) -> None:
        self._contrast_update_timer.stop()
        self._tight_contrast_timer.stop()
        levels = getattr(self, "_pending_restored_levels", None)
        if levels is not None:
            self.viewer.hist.setLevels(*levels)
        self._pending_restored_levels = None
        self._suspend_contrast_updates = False

    def apply_display_defaults(self, defaults: dict) -> None:
        """Apply validated user-level display preferences to this window."""
        if not isinstance(defaults, dict):
            return
        try:
            width = max(480, int(defaults.get("width", self.width())))
            height = max(420, int(defaults.get("height", self.height())))
        except (TypeError, ValueError):
            width, height = self.width(), self.height()
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, max(480, available.width()))
            height = min(height, max(420, available.height()))
        aspect_locked = bool(defaults.get("use_aspect_default") and defaults.get("aspect_1_to_1"))
        tight_area = False
        contrast_mode = str(
            defaults.get("contrast_mode", "mean_sigma")
        )
        if contrast_mode not in {"auto", "mean_sigma"}:
            contrast_mode = "mean_sigma"

        self._tight_resize_timer.stop()
        self.resize(width, height)
        self._contrast_mode = contrast_mode
        colormap = defaults.get("colormap")
        if colormap:
            if colormap == "twilight_shifted":
                from pyathina.colormaps import twilight_shifted
                self.viewer.hist.gradient.setColorMap(twilight_shifted())
            else:
                try:
                    self.viewer.hist.gradient.loadPreset(str(colormap))
                except KeyError:
                    LOGGER.warning("Unknown default colormap: %s", colormap)
            self.viewer.hist.gradient.showTicks(False)
        self.btn_hist.setChecked(bool(defaults.get("histogram_visible", False)))
        self.chk_lock_levels.setChecked(
            bool(defaults.get("lock_contrast", False))
        )
        apply_class_colors(self)  # a class map keeps its class colors
        self.chk_lock_aspect.blockSignals(True)
        self.chk_lock_aspect.setChecked(aspect_locked)
        self.chk_lock_aspect.blockSignals(False)
        self.viewer.set_aspect_locked(aspect_locked)
        self.chk_tight_area.blockSignals(True)
        self.chk_tight_area.setChecked(tight_area)
        self.chk_tight_area.blockSignals(False)
        if tight_area:
            # Saved viewer dimensions describe the previous toolbar/histogram
            # layout. Restoring them asynchronously would undo the initial
            # tight window geometry immediately after the window is shown.
            if self.isVisible():
                self._set_tight_area(True)
            return
        try:
            viewer_width = max(320, int(defaults["viewer_width"]))
            viewer_height = max(240, int(defaults["viewer_height"]))
        except (KeyError, TypeError, ValueError):
            return
        if not self._tight_resize_ready:
            # Not shown yet: the launch layout starts from this canvas. (A
            # later resize would override a layout restored after opening.)
            self._launch_viewer_size = (viewer_width, viewer_height)
            return
        defer_call(self, lambda: self._resize_for_viewer_area(
                viewer_width,
                viewer_height,
            ), 0)

    def _resize_for_viewer_area(
        self,
        viewer_width: int,
        viewer_height: int,
    ) -> None:
        """Resize the frame so its image viewer matches a saved canvas."""
        width = self.width() + int(viewer_width) - self.viewer.width()
        height = self.height() + int(viewer_height) - self.viewer.height()
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width())
            height = min(height, available.height())
        width = max(self.minimumSizeHint().width(), width)
        height = max(self.minimumSizeHint().height(), height)
        self._tight_resize_timer.stop()
        self._tight_resize_running = True
        try:
            self.resize(width, height)
        finally:
            self._tight_resize_running = False
            self._tight_resize_timer.stop()

    def _set_aspect_locked(self, locked: bool) -> None:
        self.viewer.set_aspect_locked(locked)
        if not locked and self.chk_tight_area.isChecked():
            self.chk_tight_area.setChecked(False)

    def _set_tight_area(self, enabled: bool) -> None:
        if enabled:
            self._tight_resize_ready = True
            if not self.chk_lock_aspect.isChecked():
                self.chk_lock_aspect.setChecked(True)
            self.viewer.fit_image_tight()
            self._schedule_tight_area_resize()
        else:
            self._tight_resize_timer.stop()
            self._tight_contrast_timer.stop()
            self._tight_resize_levels = None

    def _tight_display_became_ready(self) -> None:
        """Run the initial tight pass after the shown layout has settled."""
        self._tight_resize_ready = True
        if self.chk_tight_area.isChecked():
            # set_frame() already fitted the image range. Only correct the
            # window geometry here; a delayed view fit could overwrite a zoom,
            # linked range, or saved view applied just after opening.
            self._tight_resize_timer.stop()
            self._apply_tight_area_resize()
        else:
            self._apply_launch_layout()

    def _square_pixel_ratio(self) -> float | None:
        """Width/height of the image, if it should open with square pixels:
        both axes in the same units and not extremely elongated."""
        if self.viewer.current_image is None:
            return None
        units = [self.stack.axis_units(axis).strip() for axis in ("x", "y")]
        if units[0] != units[1]:
            return None  # e.g. energy against momentum: fill the window
        rect = self.viewer._image_rect()
        width, height = abs(float(rect.width())), abs(float(rect.height()))
        if not (width > 0.0 and height > 0.0):
            return None
        ratio = width / height
        limit = LAUNCH_MAX_ELONGATION
        return ratio if 1.0 / limit <= ratio <= limit else None

    def _apply_launch_layout(self) -> None:
        """Open 1:1 with the window hugging the image.

        This happens once, when the window first appears. Nothing stays
        locked and the 1:1 and Tight boxes are left as they are, so later
        resizing and zooming behave as before.
        """
        self.viewer.settle_axis_sizes()
        plot = self.viewer.plot.vb.sceneBoundingRect()
        plot_width, plot_height = float(plot.width()), float(plot.height())
        if min(plot_width, plot_height) <= 0.0:
            return
        # The canvas to fill: the default one, or the saved one.
        canvas_width, canvas_height = plot_width, plot_height
        if self._launch_viewer_size is not None:
            canvas_width += self._launch_viewer_size[0] - self.viewer.width()
            canvas_height += self._launch_viewer_size[1] - self.viewer.height()
            self._launch_viewer_size = None
        ratio = self._square_pixel_ratio()
        start_width, start_height = self.width(), self.height()
        wrapped = 0  # extra toolbar height at the new width
        for _attempt in range(3):
            box_width, box_height = canvas_width, canvas_height - wrapped
            if ratio is not None:
                # The largest image of this shape inside that canvas.
                box_width = min(box_width, box_height * ratio)
                box_height = box_width / ratio
            width = start_width + round(box_width - plot_width)
            growth = self._toolbar_growth(width - start_width)
            if growth == wrapped:
                break
            wrapped = growth
        height = start_height + round(box_height - plot_height) + wrapped
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width())
            height = min(height, available.height())
        minimum = self.minimumSizeHint()
        width = max(width, minimum.width())
        height = max(height, minimum.height())
        wrapped = self._toolbar_growth(width - start_width)
        if (width, height) != (start_width, start_height):
            self.resize(width, height)
        if ratio is not None:
            self._show_square_pixels(
                plot_width + self.width() - start_width,
                plot_height + self.height() - start_height - wrapped,
            )

    def _toolbar_growth(self, width_change: int) -> int:
        """How much taller the wrapping toolbar and histogram rows get if the
        window width changes by ``width_change``, with the "Active" badge
        shown."""
        available = self.toolbar.width() + width_change
        if self.lbl_active.isHidden():
            self.lbl_active.ensurePolished()
            spacing = max(0, self.centralWidget().layout().spacing())
            available -= self.lbl_active.sizeHint().width() + spacing
        growth = self.toolbar.layout().heightForWidth(available) - self.toolbar.height()
        row = self.histogram_row
        if not row.isHidden():
            growth += (
                row.layout().heightForWidth(row.width() + width_change)
                - row.height()
            )
        return growth

    def _show_square_pixels(self, plot_width: float, plot_height: float) -> None:
        """Where the window could not take the image's shape (minimum size),
        widen the view range instead of stretching the image."""
        rect = self.viewer._image_rect()
        width, height = abs(float(rect.width())), abs(float(rect.height()))
        if min(plot_width, plot_height) <= 0.0:
            return
        units_per_pixel = max(width / plot_width, height / plot_height)
        span_x = units_per_pixel * plot_width
        span_y = units_per_pixel * plot_height
        if abs(span_x / width - 1.0) < 0.01 and abs(span_y / height - 1.0) < 0.01:
            return  # the window fits the image
        center = rect.center()
        self.viewer.plot.vb.setRange(
            xRange=(center.x() - span_x / 2.0, center.x() + span_x / 2.0),
            yRange=(center.y() - span_y / 2.0, center.y() + span_y / 2.0),
            padding=0.0,
            update=True,
            disableAutoRange=True,
        )

    def _refresh_tight_fit_after_layout_change(self, *_args) -> None:
        """Reapply tight fitting after histogram geometry changes."""
        if not self.chk_tight_area.isChecked():
            return
        # The graphics layout updates after the toggle signal returns. Fit the
        # view on the next event-loop pass and let the existing delayed resize
        # use the histogram's settled width.
        defer_call(self, self.viewer.fit_image_tight, 0)
        self._schedule_tight_area_resize("width")

    def _schedule_tight_area_resize(self, axis: str | None = None) -> None:
        if axis in {"width", "height"}:
            self._tight_resize_axis = axis
        self._tight_resize_timer.start()

    def _apply_tight_area_resize(self) -> None:
        if (
            self._tight_resize_running
            or not self.chk_tight_area.isChecked()
            or not self.chk_lock_aspect.isChecked()
            or self.viewer.current_image is None
        ):
            return
        image_rect = self.viewer._image_rect()
        image_width = abs(float(image_rect.width()))
        image_height = abs(float(image_rect.height()))
        plot_rect = self.viewer.plot.vb.sceneBoundingRect()
        plot_width = float(plot_rect.width())
        plot_height = float(plot_rect.height())
        if min(image_width, image_height, plot_width, plot_height) <= 0.0:
            return
        desired_ratio = image_width / image_height
        current_ratio = plot_width / plot_height
        if abs(current_ratio / desired_ratio - 1.0) <= 0.035:
            return
        width = self.width()
        height = self.height()
        width_candidate = round(
            width + plot_height * desired_ratio - plot_width
        )
        height_candidate = round(
            height + plot_width / desired_ratio - plot_height
        )
        screen = self.screen() or QApplication.primaryScreen()
        maximum_width = 1_000_000
        maximum_height = 1_000_000
        if screen is not None:
            available = screen.availableGeometry().adjusted(12, 12, -12, -12)
            maximum_width = available.width()
            maximum_height = available.height()
        minimum_width = self.minimumSizeHint().width()
        minimum_height = self.minimumSizeHint().height()
        width_candidate = min(
            maximum_width,
            max(minimum_width, width_candidate),
        )
        height_candidate = min(
            maximum_height,
            max(minimum_height, height_candidate),
        )
        width_plot = plot_width + (width_candidate - width)
        height_plot = plot_height + (height_candidate - height)
        width_error = abs(width_plot / plot_height / desired_ratio - 1.0)
        height_error = abs(
            plot_width / max(height_plot, 1.0) / desired_ratio - 1.0
        )
        if (
            self._tight_resize_axis == "height"
            and height_error <= width_error * 1.15
        ):
            target_width, target_height = width, height_candidate
        elif (
            self._tight_resize_axis == "width"
            and width_error <= height_error * 1.15
        ):
            target_width, target_height = width_candidate, height
        elif width_error < height_error:
            target_width, target_height = width_candidate, height
        else:
            target_width, target_height = width, height_candidate
        if abs(target_width - width) < 2 and abs(target_height - height) < 2:
            return
        self._tight_resize_running = True
        self._tight_resize_levels = self.viewer.hist.getLevels()
        previous_suspend = self._suspend_contrast_updates
        self._suspend_contrast_updates = True
        try:
            self.resize(target_width, target_height)
        finally:
            self._suspend_contrast_updates = previous_suspend
            self._contrast_update_timer.stop()
            self._tight_resize_running = False
        self._tight_contrast_timer.start()

    def _restore_tight_resize_contrast(self) -> None:
        self._contrast_update_timer.stop()
        levels = self._tight_resize_levels
        self._tight_resize_levels = None
        if levels is None:
            return
        low, high = levels
        if np.isfinite(low) and np.isfinite(high):
            self.viewer.hist.setLevels(float(low), float(high))

    def load_drawing(self) -> None:
        """Show the dataset's saved drawing: text, shapes, scale bars, color
        wheels (one saved before they were drawing objects shows as one),
        measurement marks and the marks of its saved profiles (under the
        rest). Unchanged records are left alone, so the order, selection and
        undo steps stay."""
        saved = saved_records(self.stack.data_array.attrs)
        layer = self.viewer.drawing_layer
        layer.x_units = self.stack.axis_units("x").strip()
        layer.mark_units = self._measurement_units()
        layer.current_layer = int(self.current_index)
        provider = self.profile_marks
        if callable(provider):
            marks = [
                self.viewer.profile_mark_record(
                    mark.pop("mark_id"), mark.pop("geometry"), **mark
                )
                for mark in (dict(spec) for spec in provider())
            ]
            saved = [mark for mark in marks if mark is not None] + saved

        def by_id(records) -> dict:
            return {record["id"]: record for record in records}

        shown = {item.object_id: item.record for item in layer.items()}
        if by_id(saved) != shown or [record["id"] for record in saved] != [
            item.object_id for item in layer.items()
        ]:
            layer.set_records(saved)
        else:
            layer.relayout()  # labels follow the units

    def _drawing_records_changed(self, records) -> None:
        """The drawing or a mark changed: keep it with the dataset."""
        self._update_marking_buttons()
        self.drawing_changed.emit(self.item_id, records)

    def measurement_marks(self) -> list[dict]:
        """The measurement marks on the image (every layer), in the saved
        format of pyathina.measurement_marks, oldest first."""
        units = self._measurement_units()
        return [
            drawing_to_mark(record, units)
            for record in self.viewer.drawing_layer.mark_records()
        ]

    def start_measurement(self, mode: str) -> None:
        self._measurement_mode = (
            "angle" if str(mode).casefold() == "angle" else "distance"
        )
        self.viewer.show_measurement(self._measurement_mode)
        self._update_measurement_report()
        self._update_marking_buttons()
        if not self.measurement_report.isVisible():
            self.measurement_report.show()
            self.measurement_report.raise_()

    def set_measurement_reciprocal(
        self,
        reciprocal: bool,
        *,
        two_pi: bool | None = None,
    ) -> None:
        self._measurement_reciprocal = bool(reciprocal)
        if two_pi is not None:
            self._measurement_two_pi = bool(two_pi)
        self._update_measurement_report()

    def stop_measurement(self) -> None:
        self.viewer.hide_measurement()

    def set_measurement_scale(self, value: float) -> None:
        raw = self.measurement_values()["raw_distance"]
        if raw <= 0.0:
            raise ValueError(
                "The two main crosshairs must be at different positions."
            )
        scaled_value = float(value)
        if not np.isfinite(scaled_value) or scaled_value <= 0.0:
            raise ValueError("Scale distance must be a positive number.")
        self._measurement_scale = scaled_value / raw
        self._measurement_scale_reference = scaled_value
        self._update_measurement_report()

    def rescale_measurement(self, old_axes, new_axes) -> None:
        """Set scaling of the image (``old_axes`` and ``new_axes``: its x and
        y values before and after): the Measure cursors stay on their
        pixels, and a calibration (Set scale…) keeps the distance it gives
        them, as calibrated marks do."""
        map_x = coordinate_map(old_axes[0], new_axes[0])
        map_y = coordinate_map(old_axes[1], new_axes[1])
        if map_x is None or map_y is None:
            return
        first, second = self.viewer.measurement_points()[:2]
        if self._measurement_scale != 1.0:
            old = math.dist(first, second)
            new = math.dist(
                (map_x(first[0]), map_y(first[1])),
                (map_x(second[0]), map_y(second[1])),
            )
            if old > 0.0 and new > 0.0 and math.isfinite(old / new):
                self._measurement_scale *= old / new
        self.viewer.remap_measurement(map_x, map_y)
        self._update_measurement_report()

    def measurement_values(self) -> dict:
        first, second, corner = self.viewer.measurement_points()
        values = mark_values(
            [first, second, corner],
            self._measurement_scale,
            self._measurement_two_pi,
        )
        values["points"] = [first, second, corner]
        return values

    def _measurement_units(self) -> str:
        return mark_units(self.stack.axis_units("x"), self.stack.axis_units("y"))

    @staticmethod
    def _measurement_number(value: float) -> str:
        return "∞" if not np.isfinite(value) else f"{value:.7g}"

    def _update_measurement_report(self) -> None:
        if not self.viewer.measurement_targets[0].isVisible():
            return
        values = self.measurement_values()
        unit = self._measurement_units()
        suffix = f" {unit}" if unit else ""
        first, second, corner = values["points"]
        positions = [
            '<span style="color:#d32f2f"><b>Cursor 1</b>: '
            f"x={self._measurement_number(first[0])}{suffix}, "
            f"y={self._measurement_number(first[1])}{suffix}</span>",
            '<span style="color:#1976d2"><b>Cursor 2</b>: '
            f"x={self._measurement_number(second[0])}{suffix}, "
            f"y={self._measurement_number(second[1])}{suffix}</span>",
        ]
        if self._measurement_mode == "angle":
            positions.append(
                '<span style="color:#d81b60"><b>Angle corner</b>: '
                f"x={self._measurement_number(corner[0])}{suffix}, "
                f"y={self._measurement_number(corner[1])}{suffix}</span>"
            )
        lines = [
            "Original axes:",
            "  distance = "
            f"{self._measurement_number(values['raw_distance'])}{suffix}",
            f"  Δx = {self._measurement_number(values['raw_dx'])}{suffix}",
            f"  Δy = {self._measurement_number(values['raw_dy'])}{suffix}",
        ]
        if self._measurement_reciprocal:
            inverse_unit = f" {unit}⁻¹" if unit else ""
            prefix = "2π/" if self._measurement_two_pi else "1/"
            lines.extend(
                [
                    f"Reciprocal scale ({prefix}distance):",
                    "  R distance = "
                    f"{self._measurement_number(values['reciprocal_distance'])}"
                    f"{inverse_unit}",
                    "  R horizontal = "
                    f"{self._measurement_number(values['reciprocal_dx'])}"
                    f"{inverse_unit}",
                    "  R vertical = "
                    f"{self._measurement_number(values['reciprocal_dy'])}"
                    f"{inverse_unit}",
                ]
            )
        else:
            lines.extend(
                [
                    "Scaled direct distance:",
                    "  D distance = "
                    f"{self._measurement_number(values['scaled_distance'])}"
                    f"{suffix}",
                    "  D horizontal = "
                    f"{self._measurement_number(values['scaled_dx'])}{suffix}",
                    "  D vertical = "
                    f"{self._measurement_number(values['scaled_dy'])}{suffix}",
                ]
            )
        if self._measurement_mode == "angle":
            angle = values["angle_degrees"]
            lines.append(
                "Angle = "
                + (
                    "undefined"
                    if angle is None
                    else f"{self._measurement_number(angle)}°"
                )
            )
        self.measurement_report.set_report(
            self._measurement_mode,
            "\n".join(lines),
            "<br>".join(positions),
        )

    def measurement_label(self, mode: str) -> str:
        values = self.measurement_values()
        if str(mode) == "angle":
            angle = values["angle_degrees"]
            return (
                "Angle undefined"
                if angle is None
                else f"{angle:.6g}°"
            )
        prefix = "R" if self._measurement_reciprocal else "D"
        value = (
            values["reciprocal_distance"]
            if self._measurement_reciprocal
            else values["scaled_distance"]
        )
        unit = self._measurement_units()
        if self._measurement_reciprocal and unit:
            unit += "⁻¹"
        return (
            f"{prefix} = {self._measurement_number(value)}"
            + (f" {unit}" if unit else "")
        )

    def save_measurement_mark(self, mode: str, note: str = "") -> dict:
        """Keep the measurement on the image as a mark: a drawing object
        on this layer whose value follows its points (Edit, or the drawing
        tools, move, relabel and delete it)."""
        measurement_type = (
            "angle" if str(mode).casefold() == "angle" else "distance"
        )
        values = self.measurement_values()
        record = {
            "id": uuid4().hex,
            "type": measurement_type,
            "points": [
                [float(x), float(y)]
                for x, y in values["points"][
                    : 3 if measurement_type == "angle" else 2
                ]
            ],
            "name": "",
            "note": str(note).strip(),
            "space": (
                "reciprocal" if self._measurement_reciprocal else "direct"
            ),
            "inverse_two_pi": bool(self._measurement_two_pi),
            "scale_factor": float(self._measurement_scale),
            "layer": int(self.current_index),
            "created_utc": now_utc(),
        }
        layer = self.viewer.drawing_layer
        object_id = layer.add_record(mark_to_drawing(record), select=False)
        saved = layer.item(object_id).record if object_id else None
        if saved is None:
            return record
        record = drawing_to_mark(saved, self._measurement_units())
        self.measurement_saved.emit(self.item_id, record)
        return record

    def clear_measurement_annotations(self) -> None:
        """Remove every mark, on every layer (⌘Z in the drawing tools
        brings them back)."""
        layer = self.viewer.drawing_layer
        layer.remove_objects([record["id"] for record in layer.mark_records()])
        self._update_marking_buttons()

    def undo_measurement_annotation(self) -> dict | None:
        """Remove the last saved mark (from the image and metadata)."""
        marks = self.measurement_marks()
        if not marks:
            return None
        latest = max(
            range(len(marks)),
            key=lambda index: (str(marks[index].get("created_utc", "")), index),
        )
        self.viewer.drawing_layer.remove_objects([marks[latest]["id"]])
        self._update_marking_buttons()
        return marks[latest]

    def _measurement_angle_toggled(self, enabled: bool) -> None:
        mode = "angle" if enabled else "distance"
        self.start_measurement(mode)
        self.measurement_mode_changed.emit(self.item_id, mode)

    def _update_marking_buttons(self) -> None:
        self.measurement_report.set_markings_available(
            True, len(self.viewer.drawing_layer.mark_records())
        )

    def set_active_indicator(self, active: bool) -> None:
        self.lbl_active.setVisible(bool(active))

    def set_analysis_annotation(
        self,
        *,
        available: bool,
        color: str = "#000000",
    ) -> None:
        self.btn_show_acquisition.setVisible(bool(available))
        if available:
            self.btn_show_acquisition.setStyleSheet(
                f"border: 2px solid {str(color)};"
            )
        else:
            self.btn_show_acquisition.setStyleSheet("")

    def set_saved_profiles_available(self, available: bool) -> None:
        self.btn_show_profiles.setVisible(bool(available))

    def _display_export_target(self, image_axes_only: bool):
        return self.viewer.plot if image_axes_only else self.viewer.scene()

    def _render_displayed_image(
        self,
        width: int,
        *,
        image_axes_only: bool = False,
    ):
        exporter = pyqtgraph.exporters.ImageExporter(
            self._display_export_target(image_axes_only)
        )
        if image_axes_only:
            source_rect = exporter.getSourceRect()
            padding = max(
                16.0,
                min(source_rect.width(), source_rect.height()) * 0.025,
            )
            padded_source_rect = source_rect.adjusted(
                -padding,
                -padding,
                padding,
                padding,
            )
            exporter.getSourceRect = lambda: padded_source_rect
        histogram_was_visible = self.viewer.hist.isVisible()
        if image_axes_only:
            self.viewer.hist.hide()
        # The drawing is exported, its selection handles are not.
        self.viewer.drawing_layer.set_decorations_visible(False)
        try:
            exporter.parameters()["width"] = int(width)
            image = exporter.export(toBytes=True)
        finally:
            self.viewer.drawing_layer.set_decorations_visible(True)
            if image_axes_only:
                self.viewer.hist.setVisible(histogram_was_visible)
        image.setText("Software", "athina")
        image.setText("Dataset", self.windowTitle())
        image.setText("ItemId", self.item_id)
        image.setText("DisplayedLayer", str(self.current_index))
        image.setText(
            "SourcePath",
            str(self.stack.source_path or ""),
        )
        image.setText(
            "AxisMetadata",
            json.dumps(
                {
                    axis: {
                        "values": np.asarray(
                            self.stack.data_array.coords[axis].values
                        ).tolist(),
                        "attrs": dict(
                            self.stack.data_array.coords[axis].attrs
                        ),
                    }
                    for axis in ("z", "y", "x")
                },
                default=str,
            ),
        )
        return image

    def _render_displayed_image_at_dpi(
        self,
        dpi: int,
        *,
        image_axes_only: bool = False,
    ):
        source_dpi = max(1, int(self.logicalDpiX()))
        base_width = max(1, int(self.viewer.width()))
        width = max(256, int(round(base_width * int(dpi) / source_dpi)))
        image = self._render_displayed_image(
            width,
            image_axes_only=image_axes_only,
        )
        dots_per_meter = int(round(int(dpi) / 0.0254))
        image.setDotsPerMeterX(dots_per_meter)
        image.setDotsPerMeterY(dots_per_meter)
        image.setText("ResolutionDPI", str(int(dpi)))
        return image

    @staticmethod
    def _qimage_rgb_array(image: QImage) -> np.ndarray:
        """Copy a QImage into an unpadded RGB array for scientific writers."""
        converted = image.convertToFormat(QImage.Format.Format_RGB888)
        pointer = converted.bits()
        pointer.setsize(converted.sizeInBytes())
        rows = np.frombuffer(pointer, dtype=np.uint8).reshape(
            converted.height(),
            converted.bytesPerLine(),
        )
        return rows[:, : converted.width() * 3].reshape(
            converted.height(),
            converted.width(),
            3,
        ).copy()

    def _write_rendered_image(
        self,
        image: QImage,
        destination: Path,
        format_name: str,
        dpi: int,
        image_axes_only: bool,
    ) -> None:
        if format_name == "TIFF":
            tifffile.imwrite(
                destination,
                self._qimage_rgb_array(image),
                photometric="rgb",
                resolution=(float(dpi), float(dpi)),
                resolutionunit="INCH",
                metadata={
                    "Software": "athina",
                    "Dataset": self.windowTitle(),
                    "ItemId": self.item_id,
                    "DisplayedLayer": int(self.current_index),
                },
            )
            return
        if format_name == "PDF":
            width_mm = image.width() / float(dpi) * 25.4
            height_mm = image.height() / float(dpi) * 25.4
            writer = QPdfWriter(str(destination))
            writer.setResolution(int(dpi))
            writer.setPageSize(
                QPageSize(
                    QSizeF(width_mm, height_mm),
                    QPageSize.Unit.Millimeter,
                    "athina display",
                    QPageSize.SizeMatchPolicy.ExactMatch,
                )
            )
            painter = QPainter(writer)
            try:
                painter.drawImage(
                    QRect(0, 0, writer.width(), writer.height()),
                    image,
                )
            finally:
                painter.end()
            return
        if format_name == "SVG":
            generator = QSvgGenerator()
            generator.setFileName(str(destination))
            generator.setSize(QSize(image.width(), image.height()))
            generator.setViewBox(
                QRect(0, 0, image.width(), image.height())
            )
            generator.setResolution(int(dpi))
            generator.setTitle(self.windowTitle())
            generator.setDescription("Displayed image exported by athina")
            painter = QPainter(generator)
            try:
                painter.drawImage(
                    QRect(0, 0, image.width(), image.height()),
                    image,
                )
            finally:
                painter.end()
            return
        quality = 95 if format_name == "JPEG" else -1
        if not image.save(
            str(destination),
            format_name.encode("ascii"),
            quality,
        ):
            raise ValueError(
                f"Qt could not write the selected {format_name} format."
            )

    def save_displayed_image(self) -> bool:
        invalid = '\\/:*?"<>|'
        safe_name = "".join(
            "_" if character in invalid else character
            for character in self.windowTitle()
        ).strip() or "image"
        parent = self.parent()
        settings = getattr(parent, "settings", None)
        default_directory = Path.home()
        if settings is not None:
            configured = Path(
                str(
                    settings.value(
                        "export/last_directory",
                        str(default_directory),
                    )
                )
            ).expanduser()
            if configured.is_dir():
                default_directory = configured
        dialog = DisplayImageExportDialog(
            default_directory / f"{safe_name}.tiff",
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            export_settings = dialog.export_settings()
            if len(export_settings) == 3:
                destination, format_name, dpi = export_settings
                image_axes_only = False
            else:
                (
                    destination,
                    format_name,
                    dpi,
                    image_axes_only,
                ) = export_settings
            destination.parent.mkdir(parents=True, exist_ok=True)
            image = self._render_displayed_image_at_dpi(
                dpi,
                image_axes_only=bool(image_axes_only),
            )
            self._write_rendered_image(
                image,
                destination,
                format_name,
                dpi,
                bool(image_axes_only),
            )
            sidecar = destination.with_suffix(
                destination.suffix + ".metadata.json"
            )
            sidecar.write_text(
                json.dumps(
                    {
                        "pyathina_display_export": 1,
                        "dataset": self.windowTitle(),
                        "item_id": self.item_id,
                        "source_path": self.stack.source_path,
                        "displayed_layer": int(self.current_index),
                        "resolution_dpi": int(dpi),
                        "axis_summary": {
                            axis: {
                                "size": int(
                                    self.stack.data_array.sizes[axis]
                                ),
                                "start": float(
                                    self.stack.data_array.coords[axis].values[0]
                                ),
                                "stop": float(
                                    self.stack.data_array.coords[axis].values[-1]
                                ),
                                "attrs": dict(
                                    self.stack.data_array.coords[axis].attrs
                                ),
                            }
                            for axis in ("z", "y", "x")
                        },
                        "processing_metadata": dict(
                            self.stack.data_array.attrs
                        ),
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            LOGGER.exception("Image export failed")
            QMessageBox.critical(
                self,
                "Image export error",
                str(exc),
            )
            return False
        self.statusBar().showMessage(
            f"Saved displayed image to {destination}"
        )
        if settings is not None:
            settings.setValue(
                "export/last_directory",
                str(destination.parent),
            )
            settings.sync()
        return True

    def copy_displayed_image_to_clipboard(self) -> bool:
        try:
            width = max(1600, int(self.viewer.width() * 2))
            image = self._render_displayed_image(width)
            QApplication.clipboard().setImage(image)
        except Exception as exc:
            LOGGER.exception("Clipboard copy failed")
            QMessageBox.critical(
                self,
                "Clipboard error",
                str(exc),
            )
            return False
        self.statusBar().showMessage(
            f"Copied displayed image at {image.width()} x "
            f"{image.height()} px."
        )
        return True

    def set_stack(self, stack: ImageStack, title: str | None = None) -> None:
        self.stack = stack
        self.current_index = min(self.current_index, stack.n_images - 1)
        self.slider.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        if title is not None:
            self.setWindowTitle(title)
        self._update_layer_controls()
        self._update_chunk_controls()
        self.set_frame(self.current_index)
        self.load_drawing()
        apply_class_colors(self)  # a class map shows in its class colors

    def _update_layer_controls(self) -> None:
        self.layer_controls.setVisible(self.stack.n_images > 1)

    # ---------------------------------------------------------- 4D chunks
    def _update_chunk_controls(self) -> None:
        """Show the chunk row for one chunk of 4D data (``stack.chunk_info``)."""
        info = getattr(self.stack, "chunk_info", None)
        chunked = info is not None and info.count > 1
        self.chunk_controls.setVisible(chunked)
        self.lbl_layer_caption.setVisible(chunked)
        for shortcut in getattr(self, "_chunk_shortcuts", ()):
            shortcut.setEnabled(chunked)
        if not chunked:
            return
        for control in (self.chunk_slider, self.spin_chunk):
            control.blockSignals(True)
            control.setRange(0, info.count - 1)
            control.setValue(info.index)
            control.blockSignals(False)
        # 0-based on both sides, as for layers.
        self.spin_chunk.setSuffix(f"/{info.count - 1}")
        text = info.value_text()
        self.lbl_chunk_info.setText(text)
        self.lbl_chunk_info.setVisible(bool(text))

    @property
    def current_chunk(self) -> int:
        info = getattr(self.stack, "chunk_info", None)
        return int(info.index) if info is not None else 0

    def _request_chunk(self, index: int) -> None:
        """Ask for another chunk; the stack shown changes when the owner
        answers with :meth:`set_stack`."""
        info = getattr(self.stack, "chunk_info", None)
        if info is None:
            return
        index = max(0, min(int(index), info.count - 1))
        if index != info.index:
            self.chunk_changed.emit(self.item_id, index)

    def step_chunk(self, step: int) -> None:
        """Move ``step`` chunks (↑/↓); a focused number box keeps the keys."""
        focus = QApplication.focusWidget()
        if (
            isinstance(focus, QAbstractSpinBox)
            and focus is not self.spin_chunk
            and self.isAncestorOf(focus)
        ):
            focus.stepBy(1 if step > 0 else -1)
            return
        info = getattr(self.stack, "chunk_info", None)
        if info is None or info.count <= 1:
            return
        self._request_chunk(info.index + int(step))

    def set_all_chunks(self, enabled: bool) -> None:
        """Show the All chunks switch state (without signalling)."""
        self.btn_all_chunks.blockSignals(True)
        self.btn_all_chunks.setChecked(bool(enabled))
        self.btn_all_chunks.blockSignals(False)

    def make_info_cursor(self) -> InfoCursor:
        """Cursor A on the image (⌘I): reads a pixel's value on the layer
        shown (see pyathina.info_cursor)."""
        panel = self.centralWidget()
        cursor = InfoCursor(
            self.viewer.plot,
            image_source=self._info_cursor_readout,
            keys_widget=self,
            bar_parent=panel,
        )
        insert_bar_after(panel.layout(), self.viewer, cursor.bar)
        self.viewer.image_item.sigImageChanged.connect(cursor.schedule_refresh)
        return cursor

    def _info_cursor_readout(self) -> ImageReadout | None:
        image = self.viewer.current_image
        if image is None or np.asarray(image).ndim != 2:
            return None
        extra = []
        if self.stack.n_images > 1:
            info = self._layer_info_text(self.stack.z_value(self.current_index))
            extra.append(
                f"layer {self.current_index}" + (f" ({info})" if info else "")
            )

        def name(axis: str) -> str:
            label = str(self.stack.axis_label(axis) or axis).strip()
            units = str(self.stack.axis_units(axis) or "").strip()
            if units and label.endswith(f"({units})"):
                label = label[: -len(units) - 2].strip()
            return label or axis

        return ImageReadout(
            image=np.asarray(image),
            x=np.asarray(self.viewer.x_coords, dtype=np.float64),
            y=np.asarray(self.viewer.y_coords, dtype=np.float64),
            x_label=name("x"),
            x_units=str(self.stack.axis_units("x") or "").strip(),
            y_label=name("y"),
            y_units=str(self.stack.axis_units("y") or "").strip(),
            value_label="value",
            value_units=str(self.stack.data_array.attrs.get("units", "") or ""),
            extra=extra,
            rect=self.viewer._image_rect(),
        )

    def _layer_info_text(self, z_value: float) -> str:
        """Layer axis value such as '706 eV'; empty for plain layer indices."""
        units = str(self.stack.axis_units("z") or "").strip()
        plain_units = units in {"", "index"}
        if plain_units and float(z_value) == float(self.current_index):
            return ""
        value = f"{z_value:.6g}"
        return value if plain_units else f"{value} {units}"

    def step_layer(self, step: int) -> None:
        """Move ``step`` layers (the slider stops at the first and last)."""
        self.slider.setValue(self.current_index + int(step))

    def set_frame(self, index: int) -> None:
        self.current_index = max(0, min(int(index), self.stack.n_images - 1))
        z_value = self.stack.z_value(self.current_index)
        for control in (self.slider, self.spin_layer):
            control.blockSignals(True)
            control.setValue(self.current_index)
            control.blockSignals(False)
        # 0-based on both sides: the last of N layers reads (N-1)/(N-1).
        self.spin_layer.setSuffix(f"/{max(0, self.stack.n_images - 1)}")
        info = self._layer_info_text(z_value)
        self.lbl_layer_info.setText(info)
        self.lbl_layer_info.setVisible(bool(info))
        self.viewer.set_image(
            self.stack.data[self.current_index],
            x_coords=self.stack.x_coords,
            y_coords=self.stack.y_coords,
            axis_labels={
                "x": self.stack.axis_label("x"),
                "y": self.stack.axis_label("y"),
            },
            auto_levels=False,
        )
        self.viewer.drawing_layer.set_current_layer(self.current_index)
        self._update_visible_contrast(force=not self._has_contrast_levels)
        self.lbl_frame.setText(f"L: {self.current_index} ({z_value:.6g})")
        self._update_combination_pair_label()
        self.frame_changed.emit(self.item_id, self.current_index)

    def set_combination_metadata_visible(self, visible: bool) -> None:
        self._combination_metadata_visible = bool(visible)
        self._update_combination_pair_label()

    def _update_combination_pair_label(self) -> None:
        pairs = self.stack.data_array.attrs.get(
            XMCD_COMBINATION_PAIRS_METADATA_KEY,
            [],
        )
        if (
            not self._combination_metadata_visible
            or not isinstance(pairs, (list, tuple))
            or self.current_index >= len(pairs)
        ):
            self.lbl_combination_pair.hide()
            return
        pair = pairs[self.current_index]
        if not isinstance(pair, dict):
            self.lbl_combination_pair.hide()
            return
        values = pair.get("z_values")
        if not isinstance(values, (list, tuple)) or len(values) != 2:
            self.lbl_combination_pair.hide()
            return
        first, second = (float(value) for value in values)
        units = str(pair.get("z_units", "")).strip()
        text = f"XMC(L)D pair: ({first:.6g}, {second:.6g})"
        if units:
            text += f" {units}"
        self.lbl_combination_pair.setText(text)
        self.lbl_combination_pair.show()

    def show_roi(self, visible: bool) -> None:
        if visible and not self.viewer.has_roi():
            x_edges = self.stack.axis_edges("x")
            y_edges = self.stack.axis_edges("y")
            x0, x1 = float(x_edges[0]), float(x_edges[-1])
            y0, y1 = float(y_edges[0]), float(y_edges[-1])
            self.viewer.set_roi(
                x0 + 0.25 * (x1 - x0),
                y0 + 0.25 * (y1 - y0),
                0.5 * (x1 - x0),
                0.5 * (y1 - y0),
            )
        self.viewer.show_roi(visible)

    def apply_roi_view(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        x0, x1 = (float(value) for value in x_range)
        y0, y1 = (float(value) for value in y_range)
        previous_levels = self.viewer.hist.getLevels()
        self._contrast_update_timer.stop()
        self._suspend_contrast_updates = True
        try:
            if self.chk_tight_area.isChecked():
                self.chk_tight_area.setChecked(False)
            if self.chk_lock_aspect.isChecked():
                self.chk_lock_aspect.setChecked(False)
            self.viewer.plot.vb.setRange(
                xRange=(x0, x1),
                yRange=(y0, y1),
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
            self.viewer.update_histogram_from_visible_image()
            if previous_levels is not None:
                low, high = previous_levels
                self.viewer.hist.setLevels(float(low), float(high))
        finally:
            self._suspend_contrast_updates = False
            self._contrast_update_timer.stop()

    def _on_viewer_roi_changed(self, *_args) -> None:
        # The ROI does not affect contrast; only pass the change on.
        self.roi_changed.emit(self.item_id)

    def start_line_roi(self, width_px: int) -> None:
        self.viewer.set_line_profile_width(width_px)
        self.viewer.start_line_profile_drawing()

    def set_line_width(self, width_px: int) -> None:
        self.viewer.set_line_profile_width(width_px)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.WindowActivate:
            self.activated.emit(self.item_id)
        return super().event(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._tight_resize_ready:
            # super().showEvent() gives the graphics layout real dimensions;
            # complete the initial resize synchronously so no pending startup
            # callback can overwrite a view applied immediately afterwards.
            self._tight_ready_timer.stop()
            self._tight_display_became_ready()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (
            self._tight_resize_running
            or not self._tight_resize_ready
            or not hasattr(self, "chk_tight_area")
            or not self.chk_tight_area.isChecked()
        ):
            return
        width_change = abs(event.size().width() - event.oldSize().width())
        height_change = abs(event.size().height() - event.oldSize().height())
        companion_axis = "height" if width_change >= height_change else "width"
        self._schedule_tight_area_resize(companion_axis)

    def keyPressEvent(self, event) -> None:
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Shift:
            self.viewer.clear_linked_cursor()
        super().keyReleaseEvent(event)

    def auto_contrast(self) -> None:
        self._set_contrast_mode("auto", unlock=True)

    def histogram_mean_3sigma(self) -> None:
        self._set_contrast_mode("mean_sigma", force=True)

    def _set_contrast_mode(
        self,
        mode: str,
        *,
        unlock: bool = False,
        force: bool = False,
    ) -> None:
        self._contrast_mode = str(mode)
        if unlock:
            self.chk_lock_levels.blockSignals(True)
            self.chk_lock_levels.setChecked(False)
            self.chk_lock_levels.blockSignals(False)
        self._update_visible_contrast(force=force)

    def _set_contrast_locked(self, locked: bool) -> None:
        pass

    def _set_histogram_field_visibility(self, visible: bool) -> None:
        shown = bool(visible)
        self.histogram_row.setVisible(shown)
        self.lbl_hist_low.setVisible(shown)
        self.lbl_hist_high.setVisible(shown)
        self.edit_hist_low.setVisible(shown)
        self.edit_hist_high.setVisible(shown)
        self.chk_lock_levels.setVisible(shown)
        if not visible:
            self.edit_hist_low.clearFocus()
            self.edit_hist_high.clearFocus()

    def _update_histogram_level_fields(self, *_args) -> None:
        levels = self.viewer.hist.getLevels()
        if levels is None or self._syncing_histogram_fields:
            return
        low, high = (float(value) for value in levels)
        self._syncing_histogram_fields = True
        try:
            self.edit_hist_low.setText(
                compact_number(low, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_hist_high.setText(
                compact_number(high, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_hist_low.setCursorPosition(0)
            self.edit_hist_high.setCursorPosition(0)
        finally:
            self._syncing_histogram_fields = False

    def _apply_histogram_level_fields(self) -> None:
        if self._syncing_histogram_fields:
            return
        levels = parse_finite_range(
            self.edit_hist_low.text(),
            self.edit_hist_high.text(),
        )
        if levels is None:
            self._update_histogram_level_fields()
            return
        low, high = levels
        self._syncing_histogram_fields = True
        try:
            self.viewer.hist.setLevels(low, high)
        finally:
            self._syncing_histogram_fields = False
        self._update_histogram_level_fields()

    def _schedule_visible_contrast_update(self, *_args) -> None:
        if (
            self._suspend_contrast_updates
            or self._tight_resize_running
            or self._tight_contrast_timer.isActive()
        ):
            return
        self._contrast_update_timer.start()

    def auto_contrast_in_rect(self, rect) -> None:
        """Set contrast from the pixels inside a rectangle and hold it
        (Lock on) so zooming does not replace it; Auto releases it."""
        rect = rect.normalized()
        image = self.viewer.image_data_in_rect(
            rect.x(), rect.y(), rect.width(), rect.height()
        )
        finite = np.asarray(image, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        # Same rule as the Auto button: the region's minimum and maximum.
        self._contrast_mode = "auto"
        low, high = self._contrast_levels(finite)
        self.chk_lock_levels.blockSignals(True)
        self.chk_lock_levels.setChecked(True)
        self.chk_lock_levels.blockSignals(False)
        self.viewer.hist.setLevels(low, high)
        self._has_contrast_levels = True
        self._update_histogram_level_fields()

    def _update_contrast_after_view_change(self) -> None:
        """After a zoom, pan or 1:1: new contrast only when other pixels
        are in view, so levels the user typed survive a view change that
        shows the same image region."""
        if (
            self._has_contrast_levels
            and self.viewer.contrast_region_key() == self._contrast_region
        ):
            return
        self._update_visible_contrast()

    def _update_visible_contrast(self, *, force: bool = False) -> None:
        self._contrast_region = self.viewer.contrast_region_key()
        image = self.viewer.update_histogram_from_visible_image()
        finite = np.asarray(image, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        if self.chk_lock_levels.isChecked() and not force:
            return
        low, high = self._contrast_levels(finite)
        self.viewer.hist.setLevels(low, high)
        self._has_contrast_levels = True
        self._update_histogram_level_fields()

    def _contrast_levels(self, finite: np.ndarray) -> tuple[float, float]:
        if self._contrast_mode == "mean_sigma":
            mean = float(np.mean(finite))
            sigma = float(np.std(finite))
            low = mean - 3.0 * sigma
            high = mean + 3.0 * sigma
        else:
            low = float(np.min(finite))
            high = float(np.max(finite))
        if high <= low:
            center = float(np.mean(finite))
            low = center - 0.5
            high = center + 0.5
        return low, high

    def closeEvent(self, event) -> None:
        self.measurement_report.close()
        self.closed.emit(self.item_id)  # the drawing tools let go of it
        self.viewer.drawing_layer.set_active(False)
        self.viewer.drawing_layer.cleanup()
        super().closeEvent(event)
