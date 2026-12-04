"""The image export dialogs: a dataset's images or stack, and the image
shown in an image window (Save displayed image).
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
)

from pyathina.qt_signals import signals_blocked
from pyathina.theme import set_label_role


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
        with signals_blocked(self.cmb_format):
            self.cmb_format.clear()
            for name, (suffix, _file_filter) in self._available_formats().items():
                self.cmb_format.addItem(name, suffix)
            index = self.cmb_format.findText(previous)
            self.cmb_format.setCurrentIndex(max(0, index))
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
