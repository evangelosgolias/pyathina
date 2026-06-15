from __future__ import annotations

from datetime import datetime, timezone
import json
import pprint
from pathlib import Path
import re

import numpy as np
import pyqtgraph.exporters
import xarray as xr
from PyQt6.QtCore import (
    QDir,
    QEvent,
    QItemSelectionModel,
    QMimeData,
    QModelIndex,
    QPointF,
    QTimer,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QDrag,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFileSystemModel,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyAthina.experiment import (
    ROOT_FOLDER_ID,
    Experiment,
    ExperimentFolder,
    ExperimentItem,
    ExperimentNotebook,
    USER_NOTE_METADATA_KEY,
)
from pyAthina.analysis import get_analysis_metadata
from pyAthina.models import ImageStack
from pyAthina.signals import PEEMSignals
from pyAthina.viewer import PEEMImageView
from pyAthina.xmcd import XMCD_COMBINATION_PAIRS_METADATA_KEY
from pyAthina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    DEFAULT_XMLD_FIT_FUNCTION,
)


SUPPORTED_FILE_PATTERNS = (
    "*.dat",
    "*.DAT",
    "*.npy",
    "*.h5",
    "*.hdf5",
    "*.hdf",
    "*.tif",
    "*.tiff",
)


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
    return f"{item.stack.n_images} x {ny} x {nx}"


def _item_type_text(item: ExperimentItem) -> str:
    if item.profile is not None:
        return "line"
    assert item.stack is not None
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
        return value.item()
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


def _metadata_text(item: ExperimentItem) -> str:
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
                    "start": float(data_array.coords[dim].values[0]),
                    "stop": float(data_array.coords[dim].values[-1]),
                    "size": int(data_array.coords[dim].size),
                    "attrs": dict(data_array.coords[dim].attrs),
                }
                for dim in data_array.dims
            },
            "attrs": _summarize_metadata_value(
                dict(data_array.attrs)
            ),
        }
        return pprint.pformat(metadata, width=100, sort_dicts=False)
    stack = item.stack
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
                "start": float(da.coords[axis].values[0]),
                "stop": float(da.coords[axis].values[-1]),
                "size": int(da.coords[axis].size),
                "attrs": dict(da.coords[axis].attrs),
            }
            for axis in ("z", "y", "x")
        },
        "attrs": _summarize_metadata_value(dict(da.attrs)),
    }
    return pprint.pformat(metadata, width=100, sort_dicts=False)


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
        self.metadata_text = QPlainTextEdit()
        self.metadata_text.setReadOnly(True)
        self.metadata_text.setPlainText(_metadata_text(item))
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
        layout.addWidget(self.metadata_text, stretch=1)
        layout.addWidget(note_group, stretch=1)
        layout.addWidget(buttons)

    def update_item(self, item: ExperimentItem) -> None:
        self.metadata_text.setPlainText(_metadata_text(item))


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
            axes = ("x", "y", "z")
        elif isinstance(dataset, xr.DataArray):
            data_array = dataset
            dataset_name = str(dataset.name or "dataset")
            axes = data_array.dims
        else:
            raise TypeError(
                "Dataset scaling requires an ImageStack or xarray DataArray."
            )

        self.setWindowTitle(f"Set Dataset Scaling - {dataset_name}")
        self.resize(620, 320)
        self._rows: dict[str, dict[str, QLineEdit]] = {}
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Set linear coordinate scaling for each axis. Image values are not changed."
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
            edits = {
                "start": QLineEdit(f"{float(coords[0]):.12g}"),
                "stop": QLineEdit(f"{float(coords[-1]):.12g}"),
                "label": QLineEdit(str(attrs.get("long_name", axis))),
                "units": QLineEdit(str(attrs.get("units", ""))),
            }
            for key, placeholder in (
                ("start", "start"),
                ("stop", "stop"),
                ("label", "label"),
                ("units", "units"),
            ):
                edits[key].setPlaceholderText(placeholder)
                row_layout.addWidget(edits[key])
            self._rows[axis] = edits
            form.addRow(title, row)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def scaling(
        self,
    ) -> tuple[dict[str, tuple[float, float]], dict[str, str], dict[str, str]]:
        ranges: dict[str, tuple[float, float]] = {}
        labels: dict[str, str] = {}
        units: dict[str, str] = {}
        for axis, edits in self._rows.items():
            try:
                start = float(edits["start"].text())
                stop = float(edits["stop"].text())
            except ValueError as exc:
                raise ValueError(
                    f"{axis.upper()} axis start/stop must be numeric."
                ) from exc
            if not np.isfinite(start) or not np.isfinite(stop):
                raise ValueError(
                    f"{axis.upper()} axis start/stop must be finite."
                )
            ranges[axis] = (start, stop)
            labels[axis] = edits["label"].text().strip()
            units[axis] = edits["units"].text().strip()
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
            self.cmb_method.findData("linear")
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
        help_text.setStyleSheet("color: #666;")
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
    "WebP": (".webp", "WebP files (*.webp)"),
}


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
        layout.addLayout(form)
        note = QLabel(
            "The exported view includes axes, scale labels, contrast, ROIs, "
            "line markings, and saved annotations."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")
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

    def export_settings(self) -> tuple[Path, str, int]:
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
        return path, self.cmb_format.currentText(), self.spin_dpi.value()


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
        self.setHeaderLabels(["Name", "Shape", "Type"])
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
                [item.name, _item_shape_text(item), _item_type_text(item)]
            )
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
        tree_item = QTreeWidgetItem([folder.name, "", "folder"])
        font = tree_item.font(0)
        font.setBold(True)
        tree_item.setFont(0, font)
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


class DataBrowserTree(QTreeWidget):
    dataset_dropped = pyqtSignal(list, str)
    folder_dropped = pyqtSignal(str, str)
    experiment_nodes_dropped = pyqtSignal(object, str)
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
        drag.exec(Qt.DropAction.MoveAction)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(self.EXPERIMENT_MIME_TYPE):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.viewport().setStyleSheet("border: 2px solid #1976d2;")
            return
        if self._has_browser_payload(event.mimeData()):
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
            self.viewport().setStyleSheet("border: 2px solid #1976d2;")
            return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        target = self.itemAt(event.position().toPoint())
        target_type = (
            target.data(0, Qt.ItemDataRole.UserRole + 1)
            if target is not None
            else None
        )
        external = event.mimeData().hasFormat(self.EXPERIMENT_MIME_TYPE)
        if external:
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.viewport().setStyleSheet("border: 2px solid #2e7d32;")
            return
        if self._has_browser_payload(event.mimeData()) and target_type == "folder":
            event.setDropAction(
                Qt.DropAction.MoveAction
            )
            event.accept()
            self.setCurrentItem(target)
            self.viewport().setStyleSheet("border: 2px solid #2e7d32;")
            return
        self.viewport().setStyleSheet("border: 2px solid #c62828;")
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.viewport().setStyleSheet("")
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.viewport().setStyleSheet("")
        target = self.itemAt(event.position().toPoint())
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
            QTimer.singleShot(
                0,
                lambda: self.experiment_nodes_dropped.emit(
                    payload,
                    folder_id,
                ),
            )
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
        QTimer.singleShot(
            0,
            lambda: self.dataset_dropped.emit(
                normalized,
                str(folder_id),
            ),
        )

    def _schedule_folder_drop(
        self,
        folder_id: str,
        parent_id: str,
    ) -> None:
        QTimer.singleShot(
            0,
            lambda: self.folder_dropped.emit(
                str(folder_id),
                str(parent_id),
            ),
        )


class WorkspaceDock(QWidget):
    load_paths_requested = pyqtSignal(object)
    load_stack_paths_requested = pyqtSignal(object)
    browse_experiment_requested = pyqtSignal()
    import_experiment_nodes_requested = pyqtSignal(object, str)
    display_requested = pyqtSignal(str)
    remove_items_requested = pyqtSignal(list)
    remove_folder_requested = pyqtSignal(str)
    rename_item_requested = pyqtSignal(str)
    rename_folder_requested = pyqtSignal(str)
    create_folder_requested = pyqtSignal(str)
    set_current_folder_requested = pyqtSignal(str)
    show_metadata_requested = pyqtSignal(str)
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
    make_transient_stack_requested = pyqtSignal(list)
    root_changed = pyqtSignal(str)
    selection_changed = pyqtSignal(list)

    def __init__(self, root_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("experiment_browser_dock")
        self.resize(470, 720)
        self._experiment: Experiment | None = None
        self._current_folder_id: str | None = None
        self._folder_icons = {
            "current": _circle_icon(QColor("#d22")),
        }
        self._status_dots = {
            "visible": _circle_pixmap(QColor("#d22")),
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

        tabs = QTabWidget()
        tabs.addTab(self._build_loader_tab(), "Loader")
        tabs.addTab(self._build_data_browser_tab(), "Data Browser")
        self.tabs = tabs
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(tabs)
        self.set_root_path(root_path)

    def _build_loader_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        root_row = QHBoxLayout()
        self.root_edit = QLineEdit()
        self.root_edit.setPlaceholderText("Root directory")
        self.btn_set_root = QPushButton("Set root...")
        root_row.addWidget(self.root_edit, stretch=1)
        root_row.addWidget(self.btn_set_root)

        navigation_row = QHBoxLayout()
        self.btn_loader_back = QPushButton("Back")
        self.btn_loader_forward = QPushButton("Forward")
        self.btn_loader_up = QPushButton("Up")
        self.btn_loader_set_root = QPushButton("Set root")
        navigation_row.addWidget(self.btn_loader_back)
        navigation_row.addWidget(self.btn_loader_forward)
        navigation_row.addWidget(self.btn_loader_up)
        navigation_row.addWidget(self.btn_loader_set_root)
        navigation_row.addStretch()

        self.file_model = QFileSystemModel(self)
        self.file_model.setFilter(
            QDir.Filter.AllDirs
            | QDir.Filter.Files
            | QDir.Filter.NoDotAndDotDot
        )
        self.file_model.setNameFilters(list(SUPPORTED_FILE_PATTERNS))
        self.file_model.setNameFilterDisables(False)

        self.file_tree = QTreeView()
        self.file_tree.setModel(self.file_model)
        self.file_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.file_tree.setSortingEnabled(True)
        self.file_tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.file_tree.setAlternatingRowColors(True)
        self.file_tree.setExpandsOnDoubleClick(True)
        self.file_tree.setColumnWidth(0, 260)

        button_row = QHBoxLayout()
        self.btn_load_selected = QPushButton("Load selected")
        self.btn_load_stack = QPushButton("Load stack")
        self.btn_browse_experiment = QPushButton("Browse experiment")
        button_row.addWidget(self.btn_load_selected)
        button_row.addWidget(self.btn_load_stack)
        button_row.addWidget(self.btn_browse_experiment)

        note = QLabel(
            "Load selected imports each selected file separately; selected "
            "folders contribute their DAT files separately. Load stack combines "
            "all selected files and DAT-folder contents into one stack. "
            "Browse experiment opens another experiment in a separate window; "
            "drag its datasets or folders into the Data Browser. "
            "Double-click a single file to load it; double-click folders only "
            "to expand or collapse them."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")

        layout.addLayout(root_row)
        layout.addLayout(navigation_row)
        layout.addWidget(self.file_tree, stretch=1)
        layout.addWidget(note)
        layout.addLayout(button_row)

        self.btn_set_root.clicked.connect(self._choose_root)
        self.root_edit.returnPressed.connect(
            lambda: self.set_root_path(self.root_edit.text())
        )
        self.btn_loader_back.clicked.connect(self._go_loader_back)
        self.btn_loader_forward.clicked.connect(self._go_loader_forward)
        self.btn_loader_up.clicked.connect(self._go_loader_up)
        self.btn_loader_set_root.clicked.connect(
            self._set_selected_loader_root
        )
        self.btn_load_selected.clicked.connect(self._emit_selected_paths)
        self.btn_load_stack.clicked.connect(self._emit_selected_stack_paths)
        self.btn_browse_experiment.clicked.connect(
            self.browse_experiment_requested
        )
        self.file_tree.doubleClicked.connect(self._load_double_clicked_file)
        self.file_tree.selectionModel().selectionChanged.connect(
            self._update_loader_selection_actions
        )
        self._update_loader_selection_actions()
        return tab

    def _build_data_browser_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        status_row = QHBoxLayout()
        self.current_folder_dot = QLabel()
        self.current_folder_dot.setFixedWidth(18)
        self.current_folder_status = QLabel("Current data folder: root")
        self.current_folder_status.setWordWrap(True)
        self.current_folder_status.setStyleSheet("font-weight: 600;")
        status_row.addWidget(self.current_folder_dot)
        status_row.addWidget(self.current_folder_status, stretch=1)

        sort_row = QHBoxLayout()
        sort_row.addWidget(QLabel("Sort by:"))
        self.cmb_data_sort = QComboBox()
        self.cmb_data_sort.addItem("Name (natural)", "name")
        self.cmb_data_sort.addItem("Acquisition time", "acquisition")
        self.cmb_data_sort.addItem("Added to experiment", "added")
        self.cmb_data_sort.addItem("Type", "type")
        self.cmb_data_sort.addItem("Frame count", "frames")
        self.cmb_data_sort.addItem("Dimensions", "dimensions")
        self.cmb_data_sort.addItem("Insertion order", "insertion")
        self.btn_sort_direction = QPushButton("Ascending")
        sort_row.addWidget(self.cmb_data_sort, stretch=1)
        sort_row.addWidget(self.btn_sort_direction)

        self.data_tree = DataBrowserTree()
        self.data_tree.setHeaderLabels(["Name", "Shape", "Type"])
        self.data_tree.setRootIsDecorated(True)
        self.data_tree.setAlternatingRowColors(True)
        self.data_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.data_tree.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.data_tree.setColumnWidth(0, 220)

        self.thumbnail = ThumbnailLabel()
        self.thumbnail.clear_preview("Select a dataset for a preview")
        self.thumbnail.setStyleSheet(
            "QLabel { background: white; color: #333; "
            "border: 1px solid #aaa; }"
        )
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

        self.inspector_text = QPlainTextEdit()
        self.inspector_text.setReadOnly(True)
        self.inspector_text.setPlaceholderText(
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
        self.details_tabs.addTab(self.inspector_text, "Inspector")
        self.details_tabs.addTab(self.history_text, "History")

        folder_button_row = QHBoxLayout()
        self.btn_new_folder = QPushButton("New data folder")
        self.btn_set_current_folder = QPushButton("Set current folder")
        self.btn_rename = QPushButton("Rename")
        folder_button_row.addWidget(self.btn_new_folder)
        folder_button_row.addWidget(self.btn_set_current_folder)
        folder_button_row.addWidget(self.btn_rename)

        action_button_row = QHBoxLayout()
        self.btn_display = QPushButton("Display")
        self.btn_make_stack = QPushButton("Make stack")
        self.btn_metadata = QPushButton("Show metadata")
        self.btn_scaling = QPushButton("Set dataset scaling")
        self.btn_remove = QPushButton("Remove")
        action_button_row.addWidget(self.btn_display)
        action_button_row.addWidget(self.btn_make_stack)
        action_button_row.addWidget(self.btn_metadata)
        action_button_row.addWidget(self.btn_scaling)
        action_button_row.addWidget(self.btn_remove)

        layout.addLayout(status_row)
        layout.addLayout(sort_row)
        layout.addWidget(self.data_tree, stretch=1)
        layout.addWidget(self.details_tabs)
        layout.addLayout(folder_button_row)
        layout.addLayout(action_button_row)

        self.data_tree.itemSelectionChanged.connect(
            self._handle_data_selection_changed
        )
        self.data_tree.itemDoubleClicked.connect(
            self._handle_data_double_click
        )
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
        self.data_tree.folder_dropped.connect(self.move_folder_requested)
        self.data_tree.experiment_nodes_dropped.connect(
            self.import_experiment_nodes_requested
        )
        self.cmb_data_sort.currentIndexChanged.connect(
            self._change_data_sort
        )
        self.btn_sort_direction.clicked.connect(
            self._toggle_sort_direction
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

    def _choose_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Set loader root directory",
            self.root_edit.text(),
        )
        if folder:
            self.set_root_path(folder)

    def _selected_paths(self) -> list[str]:
        paths: list[str] = []
        for index in self.file_tree.selectionModel().selectedRows(0):
            path = self.file_model.filePath(index)
            if path and path not in paths:
                paths.append(path)
        return paths

    def _update_loader_selection_actions(self, *_args) -> None:
        paths = self._selected_paths()
        self.btn_loader_set_root.setEnabled(
            len(paths) == 1 and Path(paths[0]).is_dir()
        )

    def _set_selected_loader_root(self) -> None:
        paths = self._selected_paths()
        if len(paths) == 1 and Path(paths[0]).is_dir():
            self.set_root_path(paths[0])

    def _emit_selected_paths(self) -> None:
        paths = self._selected_paths()
        if paths:
            self.load_paths_requested.emit(paths)

    def _emit_selected_stack_paths(self) -> None:
        paths = self._selected_paths()
        if paths:
            self.load_stack_paths_requested.emit(paths)

    def _load_double_clicked_file(self, index: QModelIndex) -> None:
        path = self.file_model.filePath(index)
        if path and Path(path).is_file():
            self.load_paths_requested.emit([path])

    def refresh_experiment(
        self,
        experiment: Experiment,
        active_item_id: str | None,
    ) -> None:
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
        self._update_current_folder_status()
        self._update_preview()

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
        if self._sort_mode == "dimensions":
            return item.stack.shape2d if item.stack is not None else None
        return None

    def _change_data_sort(self) -> None:
        self._sort_mode = str(self.cmb_data_sort.currentData() or "name")
        self._refresh_for_sort()

    def _toggle_sort_direction(self) -> None:
        self._sort_descending = not self._sort_descending
        self.btn_sort_direction.setText(
            "Descending" if self._sort_descending else "Ascending"
        )
        self._refresh_for_sort()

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
        tree_item = QTreeWidgetItem([folder.name, "", "folder"])
        tree_item.setChildIndicatorPolicy(
            QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
        )
        flags = tree_item.flags()
        if folder.folder_id == ROOT_FOLDER_ID:
            flags &= ~Qt.ItemFlag.ItemIsDragEnabled
        else:
            flags |= Qt.ItemFlag.ItemIsDragEnabled
        flags |= Qt.ItemFlag.ItemIsDropEnabled
        tree_item.setFlags(flags)
        font = tree_item.font(0)
        font.setBold(True)
        tree_item.setFont(0, font)
        tree_item.setData(0, Qt.ItemDataRole.UserRole, folder.folder_id)
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 1, "folder")
        tree_item.setToolTip(0, "Data folder")
        if folder.folder_id == self._current_folder_id:
            tree_item.setIcon(0, self._folder_icons["current"])
            tree_item.setToolTip(0, "Current data folder")
        self._browser_nodes[("folder", folder.folder_id)] = tree_item
        return tree_item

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
            [label, _item_shape_text(item), _item_type_text(item)]
        )
        flags = tree_item.flags()
        if item.kind == "backup":
            flags &= ~Qt.ItemFlag.ItemIsDragEnabled
        else:
            flags |= Qt.ItemFlag.ItemIsDragEnabled
        flags &= ~Qt.ItemFlag.ItemIsDropEnabled
        tree_item.setFlags(flags)
        tree_item.setData(0, Qt.ItemDataRole.UserRole, item.item_id)
        tree_item.setData(0, Qt.ItemDataRole.UserRole + 1, "dataset")
        tree_item.setToolTip(
            0,
            _item_source_path(item) or "In-memory dataset",
        )
        if item.item_id == active_item_id:
            active_color = QColor("#dceeff")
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
        tree_item.setText(2, _item_type_text(item))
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

    def update_preview(self, item: ExperimentItem | None) -> None:
        if item is None:
            self._clear_preview()
            return
        self.inspector_text.setPlainText(_metadata_text(item))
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
        self.preview_details.setText(
            f"{item.name}\n"
            f"{item.stack.n_images} frame(s), {item.stack.shape2d[0]} x "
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
        suffix = ""
        if folder.folder_id == self._experiment.current_folder_id:
            suffix = "\nCurrent data folder"
        self.preview_details.setText(
            f"{self._experiment.folder_path(folder.folder_id)}\n"
            f"{child_folders} folder(s), {child_items} dataset(s){suffix}"
        )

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
        self.btn_metadata.setEnabled(is_dataset)
        self.btn_scaling.setEnabled(
            selected_item is not None
            and not is_backup
        )
        self.btn_remove.setEnabled(is_dataset or (is_folder and not is_root))
        disabled_reasons = {
            self.btn_display: "Select one dataset to display.",
            self.btn_make_stack: "Select at least two image datasets.",
            self.btn_metadata: "Select one dataset to inspect metadata.",
            self.btn_scaling: (
                "Select one non-backup dataset to edit coordinate scaling."
            ),
            self.btn_remove: "Select a removable dataset or folder.",
        }
        for button, reason in disabled_reasons.items():
            button.setToolTip("" if button.isEnabled() else reason)

    def _clear_preview(self) -> None:
        self.thumbnail.clear_preview("Select a dataset for a preview")
        self.preview_details.clear()
        self.inspector_text.clear()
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
        self._emit_for_selected_item(self.show_metadata_requested)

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
            new_action = QAction("New data folder", menu)
            new_action.triggered.connect(self._emit_create_folder)
            menu.addAction(new_action)
            menu.exec(self.data_tree.viewport().mapToGlobal(position))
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
            new_action = QAction("New data folder", menu)
            set_current_action = QAction("Set as current folder", menu)
            rename_action = QAction("Rename folder", menu)
            remove_action = QAction("Remove folder", menu)
            new_action.triggered.connect(self._emit_create_folder)
            set_current_action.triggered.connect(self._emit_set_current_folder)
            rename_action.triggered.connect(self._emit_rename_selected)
            remove_action.triggered.connect(self._emit_remove_selected)
            menu.addAction(new_action)
            menu.addAction(set_current_action)
            if (
                self._experiment is None
                or node_id != self._experiment.root_folder_id
            ):
                menu.addSeparator()
                menu.addAction(rename_action)
                menu.addAction(remove_action)
        else:
            selected_item = (
                self._experiment.get(node_id)
                if self._experiment is not None
                else None
            )
            display_action = QAction("Display", menu)
            rename_action = QAction("Rename dataset", menu)
            metadata_action = QAction("Show metadata", menu)
            geometry_action = QAction(
                "Show acquisition geometry",
                menu,
            )
            overview_action = QAction(
                "Show all saved profiles",
                menu,
            )
            scaling_action = QAction("Set dataset scaling", menu)
            backup_action = QAction("Back up dataset", menu)
            restore_action = QAction(
                (
                    "Restore this backup"
                    if selected_item is not None
                    and selected_item.kind == "backup"
                    else "Restore from backup"
                ),
                menu,
            )
            copy_action = QAction("Make copy", menu)
            stack_action = QAction("Make stack", menu)
            transient_stack_action = QAction("Make transient stack", menu)
            average_action = QAction("Average stack", menu)
            remove_action = QAction("Remove from experiment", menu)
            display_action.triggered.connect(self._emit_display_selected)
            rename_action.triggered.connect(self._emit_rename_selected)
            metadata_action.triggered.connect(self._emit_metadata_selected)
            geometry_action.triggered.connect(
                lambda: self.show_analysis_geometry_requested.emit(node_id)
            )
            overview_action.triggered.connect(
                lambda: self.show_profile_overview_requested.emit(node_id)
            )
            scaling_action.triggered.connect(self._emit_scaling_selected)
            backup_action.triggered.connect(self._emit_backup_selected)
            restore_action.triggered.connect(
                self._emit_restore_backup_selected
            )
            copy_action.triggered.connect(self._emit_make_copy_selected)
            stack_action.triggered.connect(self._emit_make_stack_selected)
            transient_stack_action.triggered.connect(
                self._emit_make_transient_stack_selected
            )
            average_action.triggered.connect(
                lambda: self.average_item_requested.emit(node_id)
            )
            remove_action.triggered.connect(self._emit_remove_selected)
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
            backup_action.setEnabled(
                is_image and not is_backup and not has_backup
            )
            copy_action.setEnabled(is_image and not is_backup)
            stack_action.setEnabled(self.btn_make_stack.isEnabled())
            transient_stack_action.setEnabled(
                self.btn_make_stack.isEnabled()
            )
            average_action.setEnabled(
                is_image
                and not is_backup
                and selected_item.stack.n_images > 1
            )
            rename_action.setEnabled(not is_backup)
            scaling_action.setEnabled(
                selected_item is not None and not is_backup
            )
            analysis_metadata = (
                get_analysis_metadata(selected_item)
                if selected_item is not None
                else None
            )
            geometry_action.setEnabled(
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
            overview_action.setEnabled(has_linked_profiles)
            if self._experiment is None or selected_item is None:
                restore_action.setEnabled(False)
            elif is_backup:
                restore_action.setEnabled(
                    self._experiment.source_for_backup(node_id) is not None
                )
            else:
                restore_action.setEnabled(
                    self._experiment.backup_for(node_id) is not None
                )
            menu.addAction(display_action)
            menu.addAction(rename_action)
            menu.addAction(metadata_action)
            menu.addAction(geometry_action)
            menu.addAction(overview_action)
            menu.addAction(scaling_action)
            menu.addSeparator()
            menu.addAction(backup_action)
            menu.addAction(restore_action)
            menu.addAction(copy_action)
            menu.addAction(stack_action)
            menu.addAction(transient_stack_action)
            menu.addAction(average_action)
            menu.addSeparator()
            menu.addAction(remove_action)
        menu.exec(self.data_tree.viewport().mapToGlobal(position))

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
    show_roi_toggled = pyqtSignal(bool)
    line_roi_toggled = pyqtSignal(bool)
    alignment_roi_toggled = pyqtSignal(bool)
    z_profile_requested = pyqtSignal()
    line_profile_requested = pyqtSignal()
    line_slice_requested = pyqtSignal()
    alignment_requested = pyqtSignal()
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
    xmcd_combinations_requested = pyqtSignal()
    split_stack_xmcd_requested = pyqtSignal()
    random_sample_xmcd_requested = pyqtSignal()
    xmld_fit_requested = pyqtSignal()
    xmld_inspect_requested = pyqtSignal()
    combination_metadata_toggled = pyqtSignal(bool)
    average_stack_requested = pyqtSignal()
    flip_stack_requested = pyqtSignal()
    rotate_axes_requested = pyqtSignal()
    bin_image_requested = pyqtSignal()
    resample_image_requested = pyqtSignal()
    remove_background_requested = pyqtSignal()
    flatten_background_requested = pyqtSignal()
    filter_image_requested = pyqtSignal()
    detect_edges_requested = pyqtSignal()
    insert_images_requested = pyqtSignal()
    append_images_requested = pyqtSignal()
    unpack_to_source_requested = pyqtSignal()
    remove_images_requested = pyqtSignal()
    extract_images_requested = pyqtSignal()
    partition_stack_requested = pyqtSignal()
    partition_image_requested = pyqtSignal()
    save_roi_view_requested = pyqtSignal()
    apply_roi_view_requested = pyqtSignal()
    apply_roi_view_to_all_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backup_available = False
        self._manual_enabled = False
        self._manual_anchor_set = False
        self._linear_drift_pending = False
        self._global_reference_set = False
        self._global_reference_visible = False
        self._roi_view_saved = False
        self._saved_drift_available = False
        self.tabs = QTabWidget()
        self.tab_pages = {
            "profilers": (self._build_profilers_tab(), "Profilers"),
            "drift": (self._build_drift_tab(), "Drift Correction"),
            "image_processing": (
                self._build_image_operations_tab(),
                "Image processing",
            ),
            "xmcd": (self._build_xmcd_tab(), "XMC(L)D"),
        }
        for page, title in self.tab_pages.values():
            self.tabs.addTab(page, title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)
        self.set_active_target(None, None)
        self.set_roi_view_saved(False)
        self.set_saved_drift_available(False)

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

    def attach_all_tabs(self) -> None:
        for panel_id in self.tab_pages:
            self.attach_tab(panel_id)

    def _build_profilers_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_profile_target = QLabel("Target: no active image window")
        self.lbl_profile_target.setWordWrap(True)
        self.lbl_profile_target.setStyleSheet("font-weight: 600;")

        self.chk_profile_roi = QCheckBox("Set Rectangular ROI")
        self.chk_line_roi = QCheckBox("Set Line ROI")
        self.cmb_zprofile_stat = QComboBox()
        self.cmb_zprofile_stat.addItem("Summed ROI intensity", userData="sum")
        self.cmb_zprofile_stat.addItem("Mean gray value", userData="mean")
        self.btn_z_profile = QPushButton("Plot z-profile from ROI")

        self.btn_line_profile = QPushButton("Plot line profile")
        self.btn_line_slice = QPushButton("Plot z-slice along line")
        note = QLabel(
            "Profiler operations apply to the image window most recently "
            "brought to the front."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")

        layout.addWidget(self.lbl_profile_target)
        layout.addSpacing(8)
        layout.addWidget(self.chk_profile_roi)
        layout.addWidget(self.cmb_zprofile_stat)
        layout.addWidget(self.btn_z_profile)
        layout.addSpacing(12)
        layout.addWidget(self.chk_line_roi)
        layout.addWidget(self.btn_line_profile)
        layout.addWidget(self.btn_line_slice)
        layout.addStretch()
        layout.addWidget(note)

        self.chk_profile_roi.toggled.connect(self.show_roi_toggled)
        self.chk_line_roi.toggled.connect(self.line_roi_toggled)
        self.btn_z_profile.clicked.connect(self.z_profile_requested)
        self.btn_line_profile.clicked.connect(self.line_profile_requested)
        self.btn_line_slice.clicked.connect(self.line_slice_requested)
        return tab

    def _build_drift_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_drift_target = QLabel("Target: no active image window")
        self.lbl_drift_target.setWordWrap(True)
        self.lbl_drift_target.setStyleSheet("font-weight: 600;")

        automatic_group = QGroupBox("Automatic drift correction")
        automatic_layout = QVBoxLayout(automatic_group)
        method_layout = QVBoxLayout()
        self.radio_registration = QRadioButton("Image registration")
        self.radio_correlation = QRadioButton("Correlation")
        self.radio_phase = QRadioButton("Phase correlation")
        self.radio_registration.setChecked(True)
        self.alignment_method_group = QButtonGroup(self)
        for button in (
            self.radio_registration,
            self.radio_correlation,
            self.radio_phase,
        ):
            self.alignment_method_group.addButton(button)
            method_layout.addWidget(button)

        options_form = QFormLayout()
        self.spin_reference = QSpinBox()
        self.spin_reference.setMinimum(0)
        self.spin_upsample = QSpinBox()
        self.spin_upsample.setRange(1, 100)
        self.spin_upsample.setValue(10)
        self.spin_workers = QSpinBox()
        self.spin_workers.setMinimum(1)
        self.chk_alignment_roi = QCheckBox("Use ROI")
        self.chk_alignment_roi.setToolTip(
            "Estimate drift from the active image window's rectangular ROI."
        )
        self.chk_allow_rotation = QCheckBox("Allow rotation")
        self.chk_allow_scale = QCheckBox("Allow scale")
        self.chk_allow_skew = QCheckBox("Allow skew")
        self.chk_save_drift_metadata = QCheckBox(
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
        options_form.addRow("Worker processes", self.spin_workers)

        self.btn_align = QPushButton("Drift correction")
        self.btn_align.setStyleSheet(
            "QPushButton {"
            "background-color: #1976d2; color: white; font-weight: 700; "
            "padding: 5px;"
            "}"
            "QPushButton:hover { background-color: #1565c0; }"
            "QPushButton:pressed { background-color: #0d47a1; }"
            "QPushButton:disabled {"
            "background-color: #90caf9; color: #f5f5f5; font-weight: 700;"
            "}"
        )
        self.progress_align = QProgressBar()
        self.progress_align.setRange(0, 100)
        self.progress_align.setValue(0)
        self.progress_align.setFormat("Idle")
        note = QLabel(
            "With Use ROI enabled, the transform is estimated from the "
            "rectangular ROI and then applied to the complete stack. An "
            "_undo backup is created automatically before correction."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")

        automatic_layout.addLayout(method_layout)
        automatic_layout.addSpacing(8)
        automatic_layout.addLayout(options_form)
        automatic_layout.addWidget(self.chk_alignment_roi)
        automatic_layout.addWidget(self.chk_allow_rotation)
        automatic_layout.addWidget(self.chk_allow_scale)
        automatic_layout.addWidget(self.chk_allow_skew)
        automatic_layout.addWidget(self.chk_save_drift_metadata)
        automatic_layout.addWidget(self.btn_align)
        automatic_layout.addWidget(self.btn_apply_saved_drift)
        automatic_layout.addWidget(self.progress_align)

        manual_group = QGroupBox("Manual drift correction")
        manual_layout = QVBoxLayout(manual_group)
        self.btn_manual_drift = QPushButton(
            "Enable manual drift correction"
        )
        self.btn_manual_drift.setCheckable(True)
        self.btn_set_manual_anchor = QPushButton("Set anchor")
        self.btn_drift_image = QPushButton("Drift image")
        self.btn_cascade_drift = QPushButton("Cascade drift")
        self.chk_manual_subpixel = QCheckBox("Subpixel correction")
        self.chk_manual_subpixel.setChecked(True)
        self.chk_manual_subpixel.setToolTip(
            "Apply fractional-pixel shifts. Untick to round manual drift "
            "corrections to the nearest whole pixel."
        )
        self.chk_click_drift = QCheckBox("Click to drift and advance")
        self.btn_linear_drift = QPushButton("Linear Drift correction")
        global_reference_row = QHBoxLayout()
        self.btn_save_global_reference = QPushButton(
            "Save global reference"
        )
        self.btn_show_global_reference = QPushButton(
            "Show global reference"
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
        global_drift_row.addWidget(self.cmb_global_drift_scope)
        global_drift_row.addWidget(self.btn_global_reference_drift)
        self.lbl_manual_drift = QLabel(
            "Enable manual mode, place the crosshair on a feature, and set "
            "the anchor. A global reference can be reused on another image "
            "or compatible stack."
        )
        self.lbl_manual_drift.setWordWrap(True)
        self.lbl_manual_drift.setStyleSheet("color: #666;")
        manual_layout.addWidget(self.btn_manual_drift)
        manual_layout.addWidget(self.btn_set_manual_anchor)
        manual_layout.addWidget(self.btn_drift_image)
        manual_layout.addWidget(self.btn_cascade_drift)
        manual_layout.addWidget(self.chk_manual_subpixel)
        manual_layout.addWidget(self.chk_click_drift)
        manual_layout.addWidget(self.btn_linear_drift)
        manual_layout.addLayout(global_reference_row)
        manual_layout.addLayout(global_drift_row)
        manual_layout.addWidget(self.lbl_manual_drift)

        self.btn_restore = QPushButton("Restore from backup")

        layout.addWidget(self.lbl_drift_target)
        layout.addSpacing(8)
        layout.addWidget(automatic_group)
        layout.addWidget(manual_group)
        layout.addWidget(self.btn_restore)
        layout.addStretch()
        layout.addWidget(note)

        self.radio_registration.toggled.connect(
            self._update_registration_controls
        )
        self.chk_alignment_roi.toggled.connect(
            self.alignment_roi_toggled
        )
        self.btn_align.clicked.connect(self.alignment_requested)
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
        self.lbl_operations_target.setStyleSheet("font-weight: 600;")
        self.btn_insert_images = QPushButton(
            "Insert selected images before current layer"
        )
        self.btn_append_images = QPushButton(
            "Append selected images to stack"
        )
        self.btn_remove_images = QPushButton("Remove image(s)")
        self.btn_operations_restore = QPushButton("Restore from backup")
        self.btn_average_stack = QPushButton("Average stack")
        self.btn_flip_stack = QPushButton("Flip stack")
        self.btn_rotate_axes = QPushButton("Rotate axes")
        self.btn_bin_image = QPushButton("Image binning")
        self.btn_resample_image = QPushButton("Image resampling")
        self.btn_remove_background = QPushButton("Remove background")
        self.btn_flatten_background = QPushButton(
            "Remove background by flattening"
        )
        self.btn_filter_image = QPushButton("Apply image filter")
        self.btn_detect_edges = QPushButton("Image edge detection")
        self.btn_extract_images = QPushButton("Extract image range")
        self.btn_unpack_to_source = QPushButton("Unpack to source")
        self.chk_operations_roi = QCheckBox("Set Rectangular ROI")
        self.btn_save_roi_view = QPushButton("Save view")
        self.btn_apply_roi_view = QPushButton("Apply view")
        self.btn_apply_roi_view_to_all = QPushButton("Apply view to all")
        roi_view_row = QHBoxLayout()
        roi_view_row.addWidget(self.btn_save_roi_view)
        roi_view_row.addWidget(self.btn_apply_roi_view)
        roi_view_row.addWidget(self.btn_apply_roi_view_to_all)
        self.btn_partition_stack = QPushButton("Partition stack from ROI")
        self.btn_partition_image = QPushButton(
            "Partition current image from ROI"
        )
        self.chk_preview_operations = QCheckBox(
            "Preview operation summary before running"
        )
        self.chk_preview_operations.setToolTip(
            "Review the target, parameters, and output behavior after "
            "configuring an image operation."
        )
        note = QLabel(
            "Layer lists use 0-based entries such as 0,3,5-8. For "
            "removal, a single number means how many layers to remove "
            "starting at the currently displayed image. Background "
            "operations modify the active dataset and retain an _undo backup."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")

        layout.addWidget(self.lbl_operations_target)
        layout.addSpacing(8)
        layout.addWidget(self.btn_insert_images)
        layout.addWidget(self.btn_append_images)
        layout.addWidget(self.btn_remove_images)
        layout.addWidget(self.btn_operations_restore)
        layout.addSpacing(8)
        layout.addWidget(self.btn_average_stack)
        layout.addWidget(self.btn_flip_stack)
        layout.addWidget(self.btn_rotate_axes)
        layout.addWidget(self.btn_bin_image)
        layout.addWidget(self.btn_resample_image)
        layout.addWidget(self.btn_remove_background)
        layout.addWidget(self.btn_flatten_background)
        layout.addWidget(self.btn_filter_image)
        layout.addWidget(self.btn_detect_edges)
        layout.addWidget(self.btn_extract_images)
        layout.addWidget(self.btn_unpack_to_source)
        layout.addSpacing(12)
        layout.addWidget(self.chk_operations_roi)
        layout.addLayout(roi_view_row)
        layout.addWidget(self.btn_partition_stack)
        layout.addWidget(self.btn_partition_image)
        layout.addWidget(self.chk_preview_operations)
        layout.addStretch()
        layout.addWidget(note)

        self.btn_average_stack.clicked.connect(self.average_stack_requested)
        self.btn_insert_images.clicked.connect(self.insert_images_requested)
        self.btn_append_images.clicked.connect(self.append_images_requested)
        self.btn_operations_restore.clicked.connect(self.restore_requested)
        self.btn_flip_stack.clicked.connect(self.flip_stack_requested)
        self.btn_rotate_axes.clicked.connect(self.rotate_axes_requested)
        self.btn_bin_image.clicked.connect(self.bin_image_requested)
        self.btn_resample_image.clicked.connect(
            self.resample_image_requested
        )
        self.btn_remove_background.clicked.connect(
            self.remove_background_requested
        )
        self.btn_flatten_background.clicked.connect(
            self.flatten_background_requested
        )
        self.btn_filter_image.clicked.connect(self.filter_image_requested)
        self.btn_detect_edges.clicked.connect(self.detect_edges_requested)
        self.btn_remove_images.clicked.connect(self.remove_images_requested)
        self.btn_extract_images.clicked.connect(self.extract_images_requested)
        self.btn_unpack_to_source.clicked.connect(
            self.unpack_to_source_requested
        )
        self.chk_operations_roi.toggled.connect(self.show_roi_toggled)
        self.btn_save_roi_view.clicked.connect(
            self.save_roi_view_requested
        )
        self.btn_apply_roi_view.clicked.connect(
            self.apply_roi_view_requested
        )
        self.btn_apply_roi_view_to_all.clicked.connect(
            self.apply_roi_view_to_all_requested
        )
        self.btn_partition_stack.clicked.connect(
            self.partition_stack_requested
        )
        self.btn_partition_image.clicked.connect(
            self.partition_image_requested
        )
        return tab

    def _build_xmcd_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title = QLabel("X-ray magnetic circular/linear dichroism")
        title.setStyleSheet("font-weight: 600;")
        title.setWordWrap(True)
        self.btn_calculate_xmcd = QPushButton("Calculate XMC(L)D")
        self.btn_interactive_xmcd = QPushButton("Interactive XMCD")
        self.btn_xmcd_combinations = QPushButton(
            "XMC(L)D Combinations"
        )
        self.btn_split_stack_xmcd = QPushButton("Split stack XMCD")
        self.btn_random_sample_xmcd = QPushButton(
            "XMCD using random sample"
        )
        self.btn_fit_xmld = QPushButton("Fit XMLD map")
        self.btn_inspect_xmld = QPushButton("Inspect XMLD fit")
        xmld_fit_row = QHBoxLayout()
        xmld_fit_row.addWidget(self.btn_fit_xmld)
        xmld_fit_row.addWidget(self.btn_inspect_xmld)
        self.btn_toggle_comb_metadata = QPushButton(
            "Toggle comb meta display"
        )
        self.btn_toggle_comb_metadata.setCheckable(True)
        note = QLabel(
            "Select exactly two image datasets in the Data Browser. "
            "Standard XMC(L)D accepts equally shaped images or stacks; "
            "interactive XMCD accepts two equally shaped single images. "
            "Combinations and XMLD fitting operate on one selected image stack."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")
        layout.addWidget(title)
        layout.addSpacing(8)
        layout.addWidget(self.btn_calculate_xmcd)
        layout.addWidget(self.btn_interactive_xmcd)
        layout.addWidget(self.btn_xmcd_combinations)
        layout.addWidget(self.btn_split_stack_xmcd)
        layout.addWidget(self.btn_random_sample_xmcd)
        layout.addLayout(xmld_fit_row)
        layout.addWidget(self.btn_toggle_comb_metadata)
        layout.addStretch()
        layout.addWidget(note)
        self.btn_calculate_xmcd.clicked.connect(
            self.calculate_xmcd_requested
        )
        self.btn_interactive_xmcd.clicked.connect(
            self.interactive_xmcd_requested
        )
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
        self.btn_toggle_comb_metadata.toggled.connect(
            self.combination_metadata_toggled
        )
        return tab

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
        self.spin_reference.setMaximum(frame_max)
        if current_frame is not None:
            self.spin_reference.setValue(
                max(0, min(int(current_frame), frame_max))
            )
        for widget in (
            self.chk_profile_roi,
            self.chk_line_roi,
            self.cmb_zprofile_stat,
            self.btn_z_profile,
            self.btn_line_profile,
            self.btn_line_slice,
            self.radio_registration,
            self.radio_correlation,
            self.radio_phase,
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.chk_alignment_roi,
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
            self.btn_align,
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
            self.btn_insert_images,
            self.btn_append_images,
            self.btn_operations_restore,
            self.btn_flip_stack,
            self.btn_rotate_axes,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_detect_edges,
            self.btn_remove_images,
            self.btn_extract_images,
            self.btn_unpack_to_source,
            self.chk_operations_roi,
            self.btn_save_roi_view,
            self.btn_apply_roi_view,
            self.btn_apply_roi_view_to_all,
            self.btn_partition_stack,
            self.btn_partition_image,
        ):
            widget.setEnabled(enabled)
        self.btn_average_stack.setEnabled(enabled and frame_max > 0)
        self.btn_flip_stack.setEnabled(enabled and frame_max > 0)
        self.btn_rotate_axes.setEnabled(enabled and frame_max > 0)
        self.btn_restore.setEnabled(enabled and self._backup_available)
        self.btn_operations_restore.setEnabled(
            enabled and self._backup_available
        )
        self.btn_apply_roi_view.setEnabled(
            enabled and self._roi_view_saved
        )
        self.btn_apply_roi_view_to_all.setEnabled(
            enabled and self._roi_view_saved
        )
        context_widgets = (
            self.btn_z_profile,
            self.btn_line_profile,
            self.btn_line_slice,
            self.btn_align,
            self.btn_average_stack,
            self.btn_flip_stack,
            self.btn_rotate_axes,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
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
                    widget.setToolTip("")
        if enabled and interactive_preview:
            for widget in (
                self.radio_registration,
                self.radio_correlation,
                self.radio_phase,
                self.spin_reference,
                self.spin_upsample,
                self.spin_workers,
                self.chk_alignment_roi,
                self.chk_allow_rotation,
                self.chk_allow_scale,
                self.chk_allow_skew,
                self.btn_align,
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
                self.btn_insert_images,
                self.btn_append_images,
                self.btn_flip_stack,
                self.btn_rotate_axes,
                self.btn_remove_images,
                self.btn_extract_images,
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

    def set_alignment_running(self, running: bool) -> None:
        enabled = not running and self.spin_reference.isEnabled()
        self.btn_align.setEnabled(enabled)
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
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_detect_edges,
            self.btn_insert_images,
            self.btn_append_images,
            self.btn_remove_images,
            self.btn_extract_images,
            self.btn_unpack_to_source,
            self.btn_rotate_axes,
            self.chk_operations_roi,
            self.btn_save_roi_view,
            self.btn_apply_roi_view,
            self.btn_apply_roi_view_to_all,
            self.btn_partition_stack,
            self.btn_partition_image,
        ):
            widget.setEnabled(enabled)
        self.btn_average_stack.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_flip_stack.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_rotate_axes.setEnabled(
            enabled and self.spin_reference.maximum() > 0
        )
        self.btn_apply_roi_view.setEnabled(
            enabled and self._roi_view_saved
        )
        self.btn_apply_roi_view_to_all.setEnabled(
            enabled and self._roi_view_saved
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
        color = "#2e7d32" if self._manual_anchor_set else "#c62828"
        self.btn_set_manual_anchor.setStyleSheet(
            f"background-color: {color}; color: white; font-weight: 600;"
        )

    def _update_manual_enable_style(self) -> None:
        color = "#2e7d32" if self._manual_enabled else "#c62828"
        self.btn_manual_drift.setStyleSheet(
            f"background-color: {color}; color: white; font-weight: 600;"
        )

    def _update_restore_button_style(self) -> None:
        color = "#2e7d32" if self._backup_available else "#c62828"
        style = (
            "QPushButton {"
            f"background-color: {color}; "
            "color: white; font-weight: 600;"
            "}"
            "QPushButton:disabled {"
            f"background-color: {color}; "
            "color: white; font-weight: 600;"
            "}"
        )
        self.btn_restore.setStyleSheet(style)
        self.btn_operations_restore.setStyleSheet(style)

    def set_roi_view_saved(self, saved: bool) -> None:
        self._roi_view_saved = bool(saved)
        color = "#2e7d32" if self._roi_view_saved else "#c62828"
        style = (
            "QPushButton {"
            f"background-color: {color}; "
            "color: white; font-weight: 600;"
            "}"
            "QPushButton:disabled {"
            f"background-color: {color}; "
            "color: white; font-weight: 600;"
            "}"
        )
        self.btn_save_roi_view.setStyleSheet(style)
        self.btn_apply_roi_view.setEnabled(
            self.btn_save_roi_view.isEnabled() and self._roi_view_saved
        )
        self.btn_apply_roi_view_to_all.setEnabled(
            self.btn_save_roi_view.isEnabled() and self._roi_view_saved
        )

    def set_saved_drift_available(self, available: bool) -> None:
        self._saved_drift_available = bool(available)
        color = "#2e7d32" if self._saved_drift_available else "#c62828"
        self.btn_apply_saved_drift.setStyleSheet(
            f"background-color: {color}; color: white; font-weight: 600;"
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
            self.radio_registration.isChecked()
            and self.radio_registration.isEnabled()
        )
        self.chk_allow_rotation.setEnabled(enabled)
        self.chk_allow_scale.setEnabled(enabled)
        self.chk_allow_skew.setEnabled(enabled)


class ProcessingWindow(QMainWindow):
    def __init__(self, panel: ProcessingPanel, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._allow_close = False
        self.setWindowTitle("pyAthina Operations Panel")
        self.resize(470, 680)
        self.setCentralWidget(panel)

    def closeEvent(self, event) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        self.hide()
        event.ignore()

    def shutdown(self) -> None:
        self._allow_close = True
        self.close()


class IndividualProcessingWindow(QMainWindow):
    reattach_requested = pyqtSignal(str)

    def __init__(
        self,
        panel_id: str,
        title: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.panel_id = str(panel_id)
        self._allow_close = False
        self.setWindowTitle(f"pyAthina {title} Panel")
        self.resize(470, 680)

    def set_panel_widget(self, widget: QWidget) -> None:
        if self.centralWidget() is widget:
            return
        widget.setWindowFlags(Qt.WindowType.Widget)
        widget.setParent(self)
        self.setCentralWidget(widget)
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


class StackDisplayWindow(QMainWindow):
    closed = pyqtSignal(str)
    activated = pyqtSignal(str)
    frame_changed = pyqtSignal(str, int)
    roi_changed = pyqtSignal(str)
    line_roi_changed = pyqtSignal(str)
    line_roi_finished = pyqtSignal(str)
    source_geometry_requested = pyqtSignal(str)
    profile_overview_requested = pyqtSignal(str)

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
        self._contrast_mode = "mean_sigma"
        self._has_contrast_levels = False
        self._suspend_contrast_updates = False
        self.signals = PEEMSignals()
        self.setWindowTitle(title)
        self.resize(950, 720)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        primary_controls = QHBoxLayout()
        primary_controls.setSpacing(4)
        secondary_controls = QHBoxLayout()
        self.btn_auto_contrast = QPushButton("Auto")
        self.btn_auto_contrast.setToolTip(
            "Auto contrast from the visible image or ROI"
        )
        self.btn_hist_mean_sigma = QPushButton("µ±3σ")
        self.btn_hist_mean_sigma.setToolTip(
            "Set histogram levels to mean plus or minus three sigma"
        )
        self.btn_show_acquisition = QPushButton(
            "Show acquisition geometry"
        )
        self.btn_show_acquisition.hide()
        self.btn_show_profiles = QPushButton("Show saved profiles")
        self.btn_show_profiles.hide()
        self.btn_save_display = QPushButton("Save")
        self.btn_save_display.setToolTip(
            "Save the displayed image with axes and annotations"
        )
        self.btn_copy_display = QPushButton("Copy")
        self.btn_copy_display.setToolTip(
            "Copy the displayed image with axes and annotations"
        )
        for button, width in (
            (self.btn_auto_contrast, 48),
            (self.btn_hist_mean_sigma, 52),
            (self.btn_save_display, 48),
            (self.btn_copy_display, 48),
        ):
            button.setFixedWidth(width)
        self.chk_lock_levels = QCheckBox("Lock contrast")
        self.chk_lock_levels.setChecked(False)
        self.chk_lock_aspect = QCheckBox("Lock aspect ratio 1:1")
        self.chk_lock_aspect.setChecked(False)
        self.lbl_frame = QLabel()
        self.lbl_frame.hide()
        self.lbl_frame.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.lbl_active = QLabel("ACTIVE")
        self.lbl_active.setStyleSheet(
            "background: #1976d2; color: white; font-weight: 700; "
            "padding: 3px 7px; border-radius: 3px;"
        )
        self.lbl_active.hide()
        primary_controls.addWidget(self.btn_auto_contrast)
        primary_controls.addWidget(self.btn_hist_mean_sigma)
        primary_controls.addWidget(self.btn_save_display)
        primary_controls.addWidget(self.btn_copy_display)
        primary_controls.addWidget(self.btn_show_acquisition)
        primary_controls.addWidget(self.btn_show_profiles)
        primary_controls.addStretch()
        primary_controls.addWidget(self.lbl_active)
        secondary_controls.addWidget(self.chk_lock_levels)
        secondary_controls.addWidget(self.chk_lock_aspect)
        secondary_controls.addStretch()

        self.viewer = PEEMImageView(self.signals)
        self._contrast_update_timer = QTimer(self)
        self._contrast_update_timer.setSingleShot(True)
        self._contrast_update_timer.setInterval(30)
        self._contrast_update_timer.timeout.connect(
            self._update_visible_contrast
        )
        self.viewer.plot.vb.sigRangeChanged.connect(
            self._schedule_visible_contrast_update
        )
        self.shortcut_tight_fit = QShortcut(QKeySequence("A"), self)
        self.shortcut_tight_fit.setContext(
            Qt.ShortcutContext.WindowShortcut
        )
        self.shortcut_tight_fit.activated.connect(
            self.viewer.fit_image_tight
        )
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(0, stack.n_images - 1))
        self.slider.setTracking(True)
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setPrefix("L: ")
        self.spin_layer.setToolTip("Displayed layer number (0-based)")
        self.spin_layer.setFixedWidth(140)
        self.layer_controls = QWidget()
        slider_row = QHBoxLayout(self.layer_controls)
        slider_row.setContentsMargins(0, 0, 0, 0)
        slider_row.addWidget(self.slider, stretch=1)
        slider_row.addWidget(self.spin_layer)
        self.lbl_combination_pair = QLabel()
        self.lbl_combination_pair.setStyleSheet(
            "font-weight: 600; color: #444;"
        )
        self.lbl_combination_pair.hide()
        self._combination_metadata_visible = False
        note = QLabel(
            "Auto contrast and Hist µ±3σ use the rectangular ROI when "
            "visible, otherwise the visible image area. Lock contrast "
            "freezes the histogram levels. Press A to fit tightly."
        )
        note.setWordWrap(True)
        note.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        note.setStyleSheet("color: #666;")

        layout.addLayout(primary_controls)
        layout.addLayout(secondary_controls)
        layout.addWidget(self.viewer, stretch=1)
        layout.addWidget(self.layer_controls)
        layout.addWidget(self.lbl_combination_pair)
        layout.addWidget(note)
        self.setCentralWidget(panel)

        self.slider.valueChanged.connect(self.set_frame)
        self.spin_layer.valueChanged.connect(self.set_frame)
        self.btn_auto_contrast.clicked.connect(self.auto_contrast)
        self.btn_hist_mean_sigma.clicked.connect(
            self.histogram_mean_3sigma
        )
        self.btn_show_acquisition.clicked.connect(
            lambda: self.source_geometry_requested.emit(self.item_id)
        )
        self.btn_show_profiles.clicked.connect(
            lambda: self.profile_overview_requested.emit(self.item_id)
        )
        self.btn_save_display.clicked.connect(self.save_displayed_image)
        self.btn_copy_display.clicked.connect(
            self.copy_displayed_image_to_clipboard
        )
        self.chk_lock_levels.toggled.connect(
            self._set_contrast_locked
        )
        self.chk_lock_aspect.toggled.connect(
            self.viewer.set_aspect_locked
        )
        self.signals.roi_changed.connect(self._on_viewer_roi_changed)
        self.signals.line_profile_changed.connect(
            lambda *_: self.line_roi_changed.emit(self.item_id)
        )
        self.signals.line_profile_finished.connect(
            lambda *_: self.line_roi_finished.emit(self.item_id)
        )
        self.set_frame(0)
        self._update_layer_controls()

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

    def _render_displayed_image(self, width: int):
        exporter = pyqtgraph.exporters.ImageExporter(self.viewer.scene())
        exporter.parameters()["width"] = int(width)
        image = exporter.export(toBytes=True)
        image.setText("Software", "pyAthina")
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

    def _render_displayed_image_at_dpi(self, dpi: int):
        source_dpi = max(1, int(self.logicalDpiX()))
        base_width = max(1, int(self.viewer.width()))
        width = max(256, int(round(base_width * int(dpi) / source_dpi)))
        image = self._render_displayed_image(width)
        dots_per_meter = int(round(int(dpi) / 0.0254))
        image.setDotsPerMeterX(dots_per_meter)
        image.setDotsPerMeterY(dots_per_meter)
        image.setText("ResolutionDPI", str(int(dpi)))
        return image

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
            destination, format_name, dpi = dialog.export_settings()
            destination.parent.mkdir(parents=True, exist_ok=True)
            image = self._render_displayed_image_at_dpi(dpi)
            quality = 95 if format_name == "JPEG" else -1
            if not image.save(
                str(destination),
                format_name.encode("ascii"),
                quality,
            ):
                raise ValueError(
                    f"Qt could not write the selected {format_name} format."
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
        return True

    def copy_displayed_image_to_clipboard(self) -> bool:
        try:
            width = max(1600, int(self.viewer.width() * 2))
            image = self._render_displayed_image(width)
            QApplication.clipboard().setImage(image)
        except Exception as exc:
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
        self.set_frame(self.current_index)

    def _update_layer_controls(self) -> None:
        self.layer_controls.setVisible(self.stack.n_images > 1)

    def set_frame(self, index: int) -> None:
        self.current_index = max(0, min(int(index), self.stack.n_images - 1))
        z_value = self.stack.z_value(self.current_index)
        for control in (self.slider, self.spin_layer):
            control.blockSignals(True)
            control.setValue(self.current_index)
            control.blockSignals(False)
        self.spin_layer.setSuffix(f" ({z_value:.6g})")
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
        self.viewer.update_histogram_from_visible_image()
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

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_A:
            self.viewer.fit_image_tight()
            event.accept()
            return
        super().keyPressEvent(event)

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
        if not locked:
            self._update_visible_contrast()

    def _schedule_visible_contrast_update(self, *_args) -> None:
        if self._suspend_contrast_updates:
            return
        self._contrast_update_timer.start()

    def _update_visible_contrast(self, *, force: bool = False) -> None:
        image = self.viewer.update_histogram_from_visible_image()
        finite = np.asarray(image, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        if self.chk_lock_levels.isChecked() and not force:
            return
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
        self.viewer.hist.setLevels(low, high)
        self._has_contrast_levels = True

    def closeEvent(self, event) -> None:
        self.closed.emit(self.item_id)
        super().closeEvent(event)
