"""The image export dialogs: a dataset's images or stack (File > Export >
Image/stack…), and the graphics of an image window (Export graphics, ⇧⌘E).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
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

from pyathina.figure_export import (
    FIGURE_FORMATS,
    MAX_FIGURE_PIXELS,
    POINTS_PER_UNIT,
    VECTOR_FORMATS,
    FigureLayout,
    FigureSettings,
)
from pyathina.qt_signals import signals_blocked
from pyathina.theme import set_label_role
from pyathina.ui_features import set_spin_box_width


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
        complex_part: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        # Complex values: the part exported, in words ("phase (rad)").
        self._complex_part = str(complex_part)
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
            text = (
                "Stack formats are limited to multi-image TIFF, multi-page "
                "PDF, animated GIF, and animated WebP. TIFF preserves the "
                "original numerical values and metadata; other formats are "
                "normalized grayscale renderings with a metadata sidecar."
            )
        else:
            text = (
                "TIFF preserves the original numerical values and metadata. "
                "Other formats export a normalized grayscale image and write "
                "the dataset metadata beside it as JSON."
            )
        if self._complex_part:
            text = (
                f"Complex values: the {self._complex_part} is exported, as the "
                "window shows it (Show as). " + text
            )
        self.note.setText(text)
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


# The choices of the last Export graphics (JSON), offered again.
GRAPHICS_EXPORT_SETTINGS_KEY = "export/graphics"
GRAPHICS_FORMAT_NAMES = {
    "PNG": "PNG",
    "TIFF": "TIFF",
    "JPEG": "JPEG",
    "PDF": "PDF (vector)",
    "SVG": "SVG (vector)",
}
GRAPHICS_FILE_FILTERS = {
    "PNG": "PNG files (*.png)",
    "TIFF": "TIFF files (*.tif *.tiff)",
    "JPEG": "JPEG files (*.jpg *.jpeg)",
    "PDF": "PDF files (*.pdf)",
    "SVG": "SVG files (*.svg)",
}
# Other spellings of the formats' suffixes that a file name may have.
GRAPHICS_SUFFIX_ALIASES = {".tiff": ".tif", ".jpeg": ".jpg"}
GRAPHICS_UNITS = (("cm", "cm"), ("in", "inches"), ("pt", "points"))
GRAPHICS_RESOLUTIONS_DPI = (72, 150, 300, 600, 1200)
GRAPHICS_TEXT_SIZES_PT = (7, 8, 9, 10, 12, 14)
# What a first export suggests: a journal column, 300 dpi, 8 pt text.
GRAPHICS_DEFAULTS = {
    "format": "PNG",
    "width_pt": 8.0 * POINTS_PER_UNIT["cm"],
    "height_pt": 6.0 * POINTS_PER_UNIT["cm"],
    "units": "cm",
    "same_as_window": False,
    "dpi": 300.0,
    "font_pt": 8.0,
    "axes_only": True,
}


def place_on_available_screen(dialog: QDialog) -> None:
    """Centre a dialog on its parent window, wholly on a known screen."""
    parent_window = dialog.parentWidget()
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
    width = min(dialog.width(), available.width())
    height = min(dialog.height(), available.height())
    dialog.resize(width, height)
    center = parent_center or available.center()
    left = min(
        max(center.x() - width // 2, available.left()),
        available.right() - width + 1,
    )
    top = min(
        max(center.y() - height // 2, available.top()),
        available.bottom() - height + 1,
    )
    dialog.move(left, top)


class ExportGraphicsDialog(QDialog):
    """Export graphics of an image window (⇧⌘E), as Igor's Save Graphics:
    the format, the size in cm, inches or points, the resolution and the
    text size. The window's graph is laid out again at that size; with
    square pixels the height follows from the width and the part of the
    image in view. ``measure`` gives the layout for a FigureSettings (the
    window's StackDisplayWindow.measure_figure)."""

    def __init__(
        self,
        default_path: str | Path,
        *,
        window_size_pt: tuple[float, float],
        window_font_pt: float,
        square_pixels: bool,
        measure: Callable[[FigureSettings], FigureLayout],
        remembered: dict | None = None,
        title: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            f"Export graphics – {title}" if title else "Export graphics"
        )
        self._window_size_pt = (
            max(1.0, float(window_size_pt[0])),
            max(1.0, float(window_size_pt[1])),
        )
        self._measure = measure
        values = dict(GRAPHICS_DEFAULTS)
        values.update(remembered or {})
        self._width_pt = max(1.0, float(values["width_pt"]))
        self._height_pt = max(1.0, float(values["height_pt"]))
        self._layout: FigureLayout | None = None
        self._units = str(values["units"])
        if self._units not in POINTS_PER_UNIT:
            self._units = "cm"
        layout = QVBoxLayout(self)
        intro = QLabel(
            "The image as shown (zoom, contrast, drawings), laid out again at "
            "the size below."
        )
        intro.setWordWrap(True)
        set_label_role(intro, "hint")
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)

        self.cmb_format = QComboBox()
        for key, name in GRAPHICS_FORMAT_NAMES.items():
            self.cmb_format.addItem(name, key)
        index = self.cmb_format.findData(str(values["format"]).upper())
        self.cmb_format.setCurrentIndex(max(0, index))
        self.cmb_format.setToolTip(
            "PNG, TIFF and JPEG are pixels at the resolution below; PDF and "
            "SVG keep text and lines as vectors, with the image's pixels in "
            "them at that resolution"
        )
        form.addRow("Format", self.cmb_format)

        size_row = QHBoxLayout()
        size_row.setSpacing(6)
        self.spin_width = self._size_spin()
        self.spin_height = self._size_spin()
        self.cmb_units = QComboBox()
        for unit, text in GRAPHICS_UNITS:
            self.cmb_units.addItem(text, unit)
        self.cmb_units.setCurrentIndex(max(0, self.cmb_units.findData(self._units)))
        size_row.addWidget(self.spin_width)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(self.spin_height)
        size_row.addWidget(self.cmb_units)
        size_row.addStretch()
        form.addRow("Size", size_row)
        self.chk_same_as_window = QCheckBox("Same as window")
        self.chk_same_as_window.setChecked(bool(values["same_as_window"]))
        form.addRow("", self.chk_same_as_window)
        self.chk_square = QCheckBox("Square pixels (the height follows the width)")
        self.chk_square.setChecked(bool(square_pixels))
        self.chk_square.setToolTip(
            "The plot takes the shape of the part of the image in view, so "
            "its pixels stay square and no empty space is left beside it"
        )
        form.addRow("", self.chk_square)

        self.cmb_dpi = QComboBox()
        self.cmb_dpi.setEditable(True)
        self.cmb_dpi.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for dpi in GRAPHICS_RESOLUTIONS_DPI:
            suffix = " (screen)" if dpi == 72 else ""
            self.cmb_dpi.addItem(f"{dpi} dpi{suffix}", float(dpi))
        self.cmb_dpi.lineEdit().setValidator(None)
        self._set_dpi(float(values["dpi"]))
        self.cmb_dpi.setToolTip("Pixels per inch: 300 to 600 for print")
        form.addRow("Resolution", self.cmb_dpi)

        self.cmb_font = QComboBox()
        self.cmb_font.addItem(
            f"Same as window ({float(window_font_pt):g} pt)", 0.0
        )
        for size in GRAPHICS_TEXT_SIZES_PT:
            self.cmb_font.addItem(f"{size} pt", float(size))
        font_index = self.cmb_font.findData(float(values["font_pt"]))
        self.cmb_font.setCurrentIndex(max(0, font_index))
        self.cmb_font.setToolTip("The size of the axis labels and numbers")
        form.addRow("Text size", self.cmb_font)

        self.chk_axes_only = QCheckBox("Image and axes only (no histogram)")
        self.chk_axes_only.setChecked(bool(values["axes_only"]))
        form.addRow("Content", self.chk_axes_only)
        self.lbl_output = QLabel()
        self.lbl_output.setWordWrap(True)
        self.lbl_output.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        form.addRow("Output", self.lbl_output)

        layout.addWidget(QLabel("File"))
        path_row = QHBoxLayout()
        self.edit_path = QLineEdit(str(default_path))
        self.edit_path.setMinimumWidth(320)
        self.btn_browse = QPushButton("Browse…")
        path_row.addWidget(self.edit_path, stretch=1)
        path_row.addWidget(self.btn_browse)
        layout.addLayout(path_row)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.cmb_format.currentIndexChanged.connect(self._format_changed)
        self.cmb_units.currentIndexChanged.connect(self._units_changed)
        self.spin_width.valueChanged.connect(self._width_edited)
        self.spin_height.valueChanged.connect(self._height_edited)
        self.chk_same_as_window.toggled.connect(self._refresh)
        self.chk_square.toggled.connect(self._refresh)
        self.cmb_dpi.currentIndexChanged.connect(self._refresh)
        self.cmb_dpi.lineEdit().editingFinished.connect(self._refresh)
        self.cmb_font.currentIndexChanged.connect(self._refresh)
        self.chk_axes_only.toggled.connect(self._refresh)
        self.btn_browse.clicked.connect(self._browse)
        self._replace_path_suffix()
        self._refresh()
        self.resize(max(520, self.sizeHint().width()), self.sizeHint().height())
        place_on_available_screen(self)

    @staticmethod
    def _size_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(2)
        spin.setRange(0.01, 100000.0)
        spin.setKeyboardTracking(False)
        set_spin_box_width(spin, 96)
        return spin

    # ------------------------------------------------------------ values
    def format_name(self) -> str:
        return str(self.cmb_format.currentData())

    def dpi(self) -> float:
        """The resolution typed or chosen (72 dpi when it cannot be read)."""
        text = self.cmb_dpi.currentText().lower().replace("dpi", "")
        text = text.replace("(screen)", "").strip()
        try:
            value = float(text)
        except ValueError:
            value = 72.0
        return min(2400.0, max(36.0, value))

    def _set_dpi(self, dpi: float) -> None:
        index = self.cmb_dpi.findData(float(dpi))
        if index >= 0:
            self.cmb_dpi.setCurrentIndex(index)
        else:
            self.cmb_dpi.setEditText(f"{dpi:g} dpi")

    def figure_settings(self) -> FigureSettings:
        if self.chk_same_as_window.isChecked():
            width_pt, height_pt = self._window_size_pt
        else:
            width_pt, height_pt = self._width_pt, self._height_pt
        return FigureSettings(
            format=self.format_name(),
            width_pt=width_pt,
            height_pt=height_pt,
            square_pixels=self.chk_square.isChecked(),
            dpi=self.dpi(),
            font_pt=float(self.cmb_font.currentData()),
            histogram=not self.chk_axes_only.isChecked(),
        )

    def remembered(self) -> dict:
        """The choices to offer again next time (as Igor does)."""
        return {
            "format": self.format_name(),
            "width_pt": self._width_pt,
            "height_pt": self._height_pt,
            "units": self._units,
            "same_as_window": self.chk_same_as_window.isChecked(),
            "dpi": self.dpi(),
            "font_pt": float(self.cmb_font.currentData()),
            "axes_only": self.chk_axes_only.isChecked(),
        }

    def export_settings(self) -> tuple[Path, FigureSettings]:
        path = Path(self.edit_path.text().strip()).expanduser()
        if not path.name:
            raise ValueError("Choose a file name for the exported graphics.")
        return self._with_suffix(path), self.figure_settings()

    # ------------------------------------------------------------ updates
    def _per_unit(self) -> float:
        return POINTS_PER_UNIT[self._units]

    def _width_edited(self, value: float) -> None:
        self._width_pt = max(0.01, float(value)) * self._per_unit()
        self._refresh()

    def _height_edited(self, value: float) -> None:
        self._height_pt = max(0.01, float(value)) * self._per_unit()
        self._refresh()

    def _units_changed(self, *_args) -> None:
        self._units = str(self.cmb_units.currentData())
        self._refresh()

    def _format_changed(self, *_args) -> None:
        self._replace_path_suffix()
        self._refresh()

    def _refresh(self, *_args) -> None:
        """Measure the figure and show its size: the height that follows
        from square pixels, and the pixels of a bitmap."""
        same = self.chk_same_as_window.isChecked()
        square = self.chk_square.isChecked()
        self.spin_width.setEnabled(not same)
        self.spin_height.setEnabled(not same and not square)
        try:
            self._layout = self._measure(self.figure_settings())
        except Exception as exc:  # shown, and Save stays off
            self._layout = None
            self.lbl_output.setText(f"Cannot lay the figure out: {exc}")
            set_label_role(self.lbl_output, "warning")
            self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(False)
            return
        width_pt, height_pt = self._layout.width_pt, self._layout.height_pt
        if square and not same:
            self._height_pt = height_pt
        per_unit = self._per_unit()
        with signals_blocked(self.spin_width), signals_blocked(self.spin_height):
            self.spin_width.setValue(width_pt / per_unit)
            self.spin_height.setValue(height_pt / per_unit)
        size = (
            f"{width_pt / per_unit:.2f} × {height_pt / per_unit:.2f} "
            f"{self._units}"
        )
        dpi = self.dpi()
        too_large = False
        if self.format_name() in VECTOR_FORMATS:
            text = (
                f"{size}; text and lines as vectors, the image's pixels at "
                f"{dpi:g} dpi"
            )
        else:
            columns, rows = self._layout.pixel_size(dpi)
            too_large = columns * rows > MAX_FIGURE_PIXELS
            text = f"{columns} × {rows} pixels ({size} at {dpi:g} dpi)"
            if too_large:
                text += ": too large, choose a lower resolution or size"
        self.lbl_output.setText(text)
        set_label_role(self.lbl_output, "warning" if too_large else "hint")
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(
            not too_large
        )

    # ------------------------------------------------------------ file
    def _suffix(self) -> str:
        return FIGURE_FORMATS[self.format_name()]

    def _with_suffix(self, path: Path) -> Path:
        suffix = path.suffix.lower()
        if GRAPHICS_SUFFIX_ALIASES.get(suffix, suffix) == self._suffix():
            return path
        return path.with_suffix(self._suffix())

    def _replace_path_suffix(self) -> None:
        # As typed (a ~ stays a ~); export_settings expands it.
        path = Path(self.edit_path.text().strip())
        if path.name:
            self.edit_path.setText(str(self._with_suffix(path)))

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export graphics",
            str(Path(self.edit_path.text().strip()).expanduser()),
            f"{GRAPHICS_FILE_FILTERS[self.format_name()]};;All files (*)",
        )
        if path:
            self.edit_path.setText(str(self._with_suffix(Path(path).expanduser())))
