"""The HDF5 import profile dialog: where in an HDF5 file the images, the
energies and the metadata of a measurement are, saved as named profiles
(athina guesses one from the file), chosen before an import."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import h5py
from PyQt6.QtCore import QEvent, QSettings, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina import file_formats
from pyathina.hdf5_profile_guess import guess_import_profile
from pyathina.hdf5_reading import h5_is_list, h5_never_written, h5_units
from pyathina.io import METADATA_VALUES_MAX, _h5_axis_info_from_import_profile
from pyathina.models import AXES_4D
from pyathina.plain_text import plain_label
from pyathina.settings import app_settings
from pyathina.theme import set_button_role
from pyathina.qt_signals import signals_blocked

LOGGER = logging.getLogger(__name__)


def _value(ds: h5py.Dataset):
    """What the dialog shows of a value."""
    return "never written" if h5_never_written(ds) else ds[()]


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
        # Called before a chosen sample file is read; the main window
        # downloads one that a cloud drive keeps online only. False: not read.
        self.make_local: Callable[[Path], bool] = lambda path: True
        self.h5_path = Path(h5_path) if h5_path else None
        self.settings = app_settings()
        self._profiles = self._load_profiles()
        # The file the form was guessed from, until that is saved or a
        # stored profile is chosen.
        self._guessed_from = ""
        self._left_empty: dict[str, str] = {}  # what the guess did not fill in, and why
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
        # Chosen again, it brings back what a guess or typing changed.
        self.profile_combo.activated.connect(self._apply_selected_profile)
        self.active_label = plain_label()
        self._update_active_label()

        self.profile_name = QLineEdit()
        self.profile_name.setPlaceholderText("Facility / beamline profile name")
        self.data_path = QLineEdit()
        self.data_path.setPlaceholderText("/entry/instrument/detector/data")

        self.axis_fields: dict[str, tuple[QLineEdit, QLineEdit, QLineEdit]] = {}
        # On the Mac too: there a path of any length got 190 pixels.
        axis_layout = QFormLayout()
        axis_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for axis, title in (
            ("t", "T axis (4D)"), ("z", "Z axis"), ("y", "Y axis"), ("x", "X axis")
        ):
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
        # The path field the cursor was in when the tree was clicked: the
        # click takes the focus from it.
        self._path_field: QLineEdit | None = None
        for widget in (self.tree, self.data_path, *(fields[0] for fields in self.axis_fields.values())):
            widget.installEventFilter(self)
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
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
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
        # What the form held when it had no name yet: more is a new profile.
        self._without_name = self._contents()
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
            "name": self.profile_name.text().strip() or self._free_name(),
            "data_path": self.data_path.text().strip(),
            "axes": axes,
            "metadata": metadata,
        }

    def _free_name(self) -> str:
        """The name of a profile that is given none: not one of those stored,
        which it would replace."""
        base = self.h5_path.stem if self.h5_path is not None else "HDF5 profile"
        taken = {str(profile.get("name", "")).strip() for profile in self._profiles}
        name, number = base, 1
        while name in taken:
            number += 1
            name = f"{base} {number}"
        return name

    def _contents(self) -> dict[str, object]:
        """The form without its name."""
        return {key: value for key, value in self.profile().items() if key != "name"}

    def accept(self) -> None:
        # (Without a name too, when something was typed since New profile: it
        # was gone. Not a profile just deleted, which is still in the form.)
        if (
            (self.profile_name.text().strip() or self._contents() != self._without_name)
            and not self._save_current_profile()
        ):
            return  # stays open, for another name
        super().accept()

    def _load_profiles(self) -> list[dict[str, object]]:
        raw = self.settings.value(self.SETTINGS_KEY, "[]")
        try:
            profiles = json.loads(str(raw))
        except (TypeError, ValueError):
            return []
        return [profile for profile in profiles if isinstance(profile, dict)] if isinstance(profiles, list) else []

    def _write_profiles(self) -> None:
        self.settings.setValue(self.SETTINGS_KEY, json.dumps(self._profiles))
        self.settings.sync()

    def _update_active_label(self) -> None:
        active = self.active_profile_name(self.settings)
        self.active_label.setText(
            f"Active profile: {active}" if active else "Active profile: none"
        )

    def _save_current_profile(self) -> bool:
        """Store the form under its name; False when the user keeps the
        stored profile that a guess would replace."""
        profile = self.profile()
        name = str(profile.get("name", "")).strip()
        if not name:
            return True
        # The name in the form stays when a file is opened to guess from:
        # often the active profile's.
        if self._guessed_from and any(
            str(existing.get("name", "")).strip() == name and existing != profile
            for existing in self._profiles
        ):
            answer = QMessageBox.question(
                self,
                "Replace profile",
                f"Replace the saved HDF import profile \"{name}\" with the "
                f"one guessed from {self._guessed_from}? To keep it, give "
                "this one another name.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        self._guessed_from = ""
        self._profiles = [
            existing
            for existing in self._profiles
            if str(existing.get("name", "")).strip() != name
        ]
        self._profiles.append(profile)
        self._write_profiles()
        self.profile_name.setText(name)  # (it may have had none)
        self._rebuild_profile_combo(name)
        self._update_preview()
        return True

    def _set_current_profile_active(self) -> None:
        profile = self.profile()
        name = str(profile.get("name", "")).strip()
        if not name:
            return
        # What the form shows, not an older profile stored under its name.
        if profile not in self._profiles and not self._save_current_profile():
            return
        self.settings.setValue(self.ACTIVE_PROFILE_KEY, name)
        self.settings.sync()
        self._update_active_label()

    def _clear_active_profile(self) -> None:
        self.settings.setValue(self.ACTIVE_PROFILE_KEY, "")
        self.settings.sync()
        self._update_active_label()
        # Show that no saved profile is in use; the form keeps its values.
        with signals_blocked(self.profile_combo):
            self.profile_combo.setCurrentIndex(0)

    def _schedule_preview(self, *_args) -> None:
        self._preview_timer.start()

    def _rebuild_profile_combo(self, current: str = "") -> None:
        with signals_blocked(self.profile_combo):
            self.profile_combo.clear()
            self.profile_combo.addItem("New profile")
            for stored in self._profiles:
                stored_name = str(stored.get("name", "")).strip()
                if stored_name:
                    self.profile_combo.addItem(stored_name, stored)
            index = self.profile_combo.findText(current) if current else 0
            self.profile_combo.setCurrentIndex(max(0, index))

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
        # OK saves the form under the name in it: the deleted profile again.
        if self.profile_name.text().strip() == name:
            self.profile_name.clear()
            self._without_name = self._contents()

    def _apply_selected_profile(self, index: int) -> None:
        profile = self.profile_combo.itemData(index)
        if not isinstance(profile, dict):
            # New profile: a name of its own. The one still there was that of
            # the profile shown before, which Save and OK would replace.
            if self.profile_combo.findText(self.profile_name.text().strip()) > 0:
                self.profile_name.clear()
                self._without_name = self._contents()
            return
        self._apply_profile(profile)

    def _apply_profile(self, profile: dict) -> None:
        self._guessed_from, self._left_empty = "", {}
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
            edits[1].setCursorPosition(0)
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
        for axis in AXES_4D:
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
        with signals_blocked(self.profile_combo):
            self.profile_combo.setCurrentIndex(0)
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
            file_formats.hdf5_dialog_filter(),
        )
        if path and self.make_local(Path(path)):
            self.load_sample_file(path)

    def load_sample_file(self, path: str | Path, *, guess: bool = True) -> None:
        """Show a sample file's structure and (optionally) guess the profile."""
        self.h5_path, self._left_empty = Path(path), {}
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
        self._guessed_from = self.h5_path.name if self.h5_path else "a file"
        if not self.profile_name.text().strip():
            self.profile_name.setText(str(guessed.get("name", "")))
        self.data_path.setText(str(guessed.get("data_path", "")))
        self._left_empty = dict(guessed.get("left_empty", {}))
        axes = guessed.get("axes", {})
        for axis, (path_edit, label_edit, units_edit) in self.axis_fields.items():
            values = axes.get(axis, {}) if isinstance(axes, dict) else {}
            path_edit.setText(str(values.get("path", "")))
            label_edit.setText(str(values.get("label", "")))
            label_edit.setCursorPosition(0)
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

    def _populate_tree_group(
        self,
        parent_item: QTreeWidgetItem,
        group: h5py.Group,
        above: tuple[h5py.Group, ...] = (),
    ) -> None:
        above = (*above, group)
        for name, obj in group.items():
            # Not obj.name: what a link leads to may be in another file.
            path = f"{parent_item.text(3).rstrip('/')}/{name}"
            if isinstance(obj, h5py.Dataset):
                detail = f"{tuple(obj.shape)} {obj.dtype}"
                if obj.ndim == 0:
                    try:
                        detail = str(_value(obj))
                    except Exception:
                        pass
                item = QTreeWidgetItem([name, "dataset", detail, path])
            elif isinstance(obj, h5py.Group):
                item = QTreeWidgetItem([name, "group", "", path])
                if obj not in above:  # a link back up
                    self._populate_tree_group(item, obj, above)
            else:
                continue
            parent_item.addChild(item)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.FocusOut and event.reason() != Qt.FocusReason.ActiveWindowFocusReason:
            into_tree = QApplication.focusWidget() is self.tree
            self._path_field = watched if into_tree and watched is not self.tree else None
        return super().eventFilter(watched, event)

    def _insert_tree_path(self, item: QTreeWidgetItem) -> None:
        path = item.text(3).strip()
        if not path or path == "/":
            return
        if self._path_field is not None:
            field = self._path_field
            field.setText(path)
            field.setFocus()  # the cursor stays where the path went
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
                # The axes too (missing paths, or values of another length
                # than the data along that axis, were not reported).
                data = h5[data_path] if data_path and data_path in h5 else None
                shape = tuple(data.shape) if isinstance(data, h5py.Dataset) else ()
                if len(shape) == 2:
                    shape = (1, *shape)  # one layer, as the loader reads it
                place = {"x": -1, "y": -2, "z": -3, "t": -4}
                axes = self.profile().get("axes", {})
                # Load is asked which it can use: text, or the map of a
                # position for each pixel, looked like enough values. (A map,
                # as large as an image, is not read for this.)
                lists = {
                    axis: fields for axis, fields in axes.items()
                    if isinstance(fields, dict) and h5_is_list(h5.get(str(fields.get("path", "")) or "/"))
                }
                taken = (
                    _h5_axis_info_from_import_profile(h5, shape, {"axes": lists}) or {}
                    if len(shape) in (3, 4) else {}
                )
                for axis, (_path, _label, units_edit) in self.axis_fields.items():
                    # What an empty field stands for: the unit of the file, say.
                    numbered = "px" if axis in {"x", "y"} else "index"
                    units_edit.setPlaceholderText(taken.get(axis, {}).get("units", numbered))
                for axis, fields in axes.items():
                    path = str(fields.get("path", "")) if isinstance(fields, dict) else ""
                    if not path:
                        if axis in self._left_empty:
                            lines.append(f"{axis} axis: left empty, so numbered: {self._left_empty[axis]}")
                        continue
                    node = h5.get(path)
                    if not isinstance(node, h5py.Dataset):
                        lines.append(f"{axis} axis: path not found: {path}")
                        continue
                    count = int(node.size)
                    index = place.get(axis)
                    along = (
                        shape[index]
                        if index is not None and len(shape) >= -index
                        else None
                    )
                    if along is None and shape:
                        lines.append(f"{axis} axis: {path}: not used, the data has no {axis} axis")
                    elif along is not None and count < along:
                        lines.append(
                            f"{axis} axis: {path} holds {count} values, the data "
                            f"{along} along {axis}: it is numbered instead"
                        )
                    elif along is not None and not h5_is_list(node):
                        lines.append(
                            f"{axis} axis: {path} holds {' × '.join(map(str, node.shape))} values, "
                            f"not a list of {along}: it is numbered instead"
                        )
                    elif "problem" in taken.get(axis, {}):
                        lines.append(f"{axis} axis: {path} holds no numbers: it is numbered instead")
                    elif along is not None and count > along:
                        lines.append(
                            f"{axis} axis: {path} holds {count} values, the data "
                            f"{along} along {axis}: the first {along} are used"
                        )
                    else:
                        lines.append(f"{axis} axis: {path} ({count} value{'s' if count != 1 else ''})")
                if "data" in self._left_empty:
                    lines.append(f"Data: {self._left_empty['data']}")
                if self._left_empty:
                    lines.append("Without a profile, Load reads this NeXus file with its own axes and factors.")
                for mapping in self.profile().get("metadata", []):
                    path = str(mapping.get("path", ""))
                    label = str(mapping.get("label", "")) or Path(path).name
                    if path in h5 and isinstance(h5[path], h5py.Dataset):
                        count = h5[path].size or 0
                        if count > METADATA_VALUES_MAX:  # (nor is it read here)
                            lines.append(f"{label}: {count} values are too many for metadata: left out")
                            continue
                        value = _value(h5[path])
                        if isinstance(value, bytes):
                            value = value.decode("utf-8", errors="replace")
                        units = str(mapping.get("units", "")).strip() or h5_units(h5[path])
                        suffix = f" {units}" if units and not h5_never_written(h5[path]) else ""
                        lines.append(f"{label}: {value}{suffix}")
                    elif path:
                        lines.append(f"{label}: path not found")
        except Exception as exc:
            lines.append(str(exc))
        self.preview.setPlainText("\n".join(lines))
