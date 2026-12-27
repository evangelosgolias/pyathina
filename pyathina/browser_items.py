"""How datasets and folders show in the Data Browser and its lists: the
files athina reads, sort keys, thumbnails, the columns (size, type,
created, modified) and their cells, the type icons, folder notes in
tooltips, and the text of a dataset's metadata and history.
"""

from __future__ import annotations

import atexit
import pprint
import re
from datetime import datetime, timezone

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QIcon, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QTreeWidgetItem

from pyathina import file_formats
from pyathina import complex_data
from pyathina.analysis import get_analysis_metadata
from pyathina.experiment import (
    arrays_in_memory,
    arrays_nbytes,
    data_nbytes,
    ExperimentFolder,
    ExperimentItem,
    format_size,
)
from pyathina.formatting import compact_metadata_value, compact_number, python_scalar
from pyathina.icons import icon
from pyathina.models import ImageStack
from pyathina.spectrum_sets import curve_steps
from pyathina.theme import tokens as theme_tokens


# The Import window's list and drag and drop (pyathina.file_formats).
SUPPORTED_FILE_PATTERNS = file_formats.IMPORT_NAME_FILTERS
IMPORTABLE_SUFFIXES = file_formats.IMPORTABLE_SUFFIXES
# Files the Import window can open in an experiment browser (Browse…).
BROWSABLE_SUFFIXES = file_formats.BROWSABLE_SUFFIXES
# Files that can only be browsed, not loaded as an image stack.
BROWSE_ONLY_SUFFIXES = file_formats.BROWSE_ONLY_SUFFIXES


def _natural_sort_key(value: str) -> tuple:
    # isdecimal, as \d: "²" is a digit too, but no number for int().
    return tuple(
        (0, int(part)) if part.isdecimal() else (1, part)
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
    if stack.is_empty:
        return QPixmap()
    image = stack.as_shown().data[stack.n_images // 2]
    if complex_data.is_complex(image):
        # Complex values: their magnitude, as their image windows first show.
        image = complex_data.component(image, "magnitude")
    image = np.asarray(image, dtype=np.float64)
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
    """A small picture of a curve; for complex values its real part, with
    the imaginary part dashed (as a curve window first shows them)."""
    width, height = 260, 130
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.white)
    raw = np.asarray(profile.values)
    axis = np.asarray(
        profile.coords[profile.dims[0]].values,
        dtype=np.float64,
    )
    if complex_data.is_complex(raw):
        traces = [
            (np.asarray(raw.real, dtype=np.float64), Qt.PenStyle.SolidLine),
            (np.asarray(raw.imag, dtype=np.float64), Qt.PenStyle.DashLine),
        ]
    else:
        traces = [(np.asarray(raw, dtype=np.float64), Qt.PenStyle.SolidLine)]
    kept = []
    for values, style in traces:
        finite = np.isfinite(values) & np.isfinite(axis)
        if np.count_nonzero(finite) >= 2:
            kept.append((axis[finite], values[finite], style))
    if not kept:
        return pixmap
    x_min = min(float(np.min(x)) for x, _values, _style in kept)
    x_max = max(float(np.max(x)) for x, _values, _style in kept)
    y_min = min(float(np.min(values)) for _x, values, _style in kept)
    y_max = max(float(np.max(values)) for _x, values, _style in kept)
    x_span = x_max - x_min or 1.0
    y_span = y_max - y_min or 1.0
    margin = 8.0
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for x_values, values, style in kept:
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
            for x, y in zip(x_values, values)
        ]
        pen = QPen(Qt.GlobalColor.black, 2)
        pen.setStyle(style)
        painter.setPen(pen)
        for first, second in zip(points[:-1], points[1:]):
            painter.drawLine(first, second)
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


# On a dataset row's Size cell: (its data, its arrays in memory, whether a
# backup).
_SIZE_ROLE = Qt.ItemDataRole.UserRole + 3


def _set_size_cell(tree_item: QTreeWidgetItem, item: ExperimentItem) -> None:
    data = data_nbytes(item)
    arrays = arrays_in_memory(item)
    memory = arrays_nbytes([arrays])
    tree_item.setText(_SIZE_COLUMN, format_size(data))
    tree_item.setTextAlignment(
        _SIZE_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    )
    tree_item.setToolTip(
        _SIZE_COLUMN,
        f"In memory with its original copy: {format_size(memory)}"
        if memory > data
        else "",
    )
    tree_item.setData(_SIZE_COLUMN, _SIZE_ROLE, (data, arrays, item.kind == "backup"))


def _folder_size_tooltip(data: int, memory: int, backups: int, count: int) -> str:
    lines = [f"{count} dataset{'s' if count != 1 else ''}, {format_size(memory)} in memory"]
    if memory > data:
        lines.append(
            f"data {format_size(data)}, original copies kept for Restore "
            f"{format_size(memory - data)}"
        )
    if backups:
        lines.append(f"{format_size(backups)} of it backups")
    return "\n".join(lines)


def _fill_folder_sizes(tree_item: QTreeWidgetItem) -> list[tuple]:
    """Show in a folder row, and the folders in it, the memory of all it
    holds (with the original copies kept for Restore, as Finder's folder
    sizes; an array that two datasets share once); returns the Size cells'
    data of the datasets."""
    held: list[tuple] = []
    for index in range(tree_item.childCount()):
        child = tree_item.child(index)
        if child.data(0, Qt.ItemDataRole.UserRole + 1) == "folder":
            held += _fill_folder_sizes(child)
        else:
            sizes = child.data(_SIZE_COLUMN, _SIZE_ROLE)  # (UserData's too: of its pictures)
            if sizes:
                held.append(sizes)
    count = sum(1 for _size, _arrays, backup in held if backup is not None)
    data = sum(size for size, _arrays, _backup in held)
    memory = arrays_nbytes(arrays for _size, arrays, _backup in held)
    backups = arrays_nbytes(arrays for _size, arrays, backup in held if backup)
    tree_item.setText(_SIZE_COLUMN, format_size(memory) if held else "")
    tree_item.setTextAlignment(
        _SIZE_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    )
    tree_item.setToolTip(
        _SIZE_COLUMN, _folder_size_tooltip(data, memory, backups, count) if count else ""
    )
    return held


# The type icons, rendered once per name and colour (not for every row of
# every rebuild); let go at exit before PyQt's own clean-up (atexit runs its
# handlers in reverse order, and PyQt registered its own when imported).
_TYPE_ICONS: dict[tuple[str, str], QIcon] = {}
atexit.register(_TYPE_ICONS.clear)


def _set_type_icon(tree_item: QTreeWidgetItem, name: str, *, column: int | None = None, accent: bool = False) -> None:
    color = theme_tokens().accent if accent else theme_tokens().muted
    shown = _TYPE_ICONS.get((name, color))
    if shown is None:
        shown = _TYPE_ICONS[(name, color)] = icon(name, color=color, size=14)
    tree_item.setIcon(_TYPE_COLUMN if column is None else column, shown)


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
        return compact_metadata_value(python_scalar(value))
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


def _ends(values) -> dict:
    """The first and the last value of an axis; none for one without points."""
    return {"start": compact_number(values[0]), "stop": compact_number(values[-1])} if len(values) else {}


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
            **(
                {"values": f"complex ({data_array.dtype})"}
                if complex_data.is_complex(data_array)
                else {}
            ),
            "coordinates": {
                dim: {
                    **_ends(data_array.coords[dim].values),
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
        **(
            {"values": f"complex ({stack.data.dtype})"}
            if complex_data.is_complex(stack.data)
            else {}
        ),
        "coordinates": {
            axis: {
                **_ends(da.coords[axis].values),
                "size": int(da.coords[axis].size),
                "attrs": dict(da.coords[axis].attrs),
            }
            for axis in stack.axes
        },
        "attrs": _summarize_metadata_value(dict(da.attrs)),
    }
    return metadata


def _with_steps_named(value):
    """What a step says of its other datasets, their histories by the names of
    the steps: written out they hid the step itself. (Show metadata has all.)"""
    if isinstance(value, dict):
        named = {key: _with_steps_named(one) for key, one in value.items() if key != "history" or not isinstance(one, (list, tuple))}
        if len(named) < len(value):
            steps = [str(one.get("operation") or "step") for one in value["history"] if isinstance(one, dict)]
            named["history"] = ", ".join(steps) or "none"
        return named
    return [_with_steps_named(one) for one in value] if isinstance(value, list) else value


def _history_text(item: ExperimentItem) -> str:
    dataset = item.stack.data_array if item.stack is not None else item.profile
    if dataset is None:
        return "No provenance is available."
    attrs = dict(dataset.attrs)
    operations = attrs.get("pyathina_image_operations", []) if item.profile is None else curve_steps(item)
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
            # The dataset it was made from, when that is another one.
            source = operation.get("source")
            made_from = ""
            if isinstance(source, dict) and source.get("item_id") not in (None, item.item_id):
                made_from = str(source.get("data_browser_path") or source.get("name") or "")
            lines.append(
                f"{index}. {name or 'operation'}{function_suffix}"
                + (f" of {made_from}" if made_from else "")
            )
            details = {
                key: _with_steps_named(value)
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
