from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from pyathina.experiment import ExperimentItem


TIFF_EXPORT_VERSION = 1


def _metadata_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _metadata_value(value.item())
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {
            str(key): _metadata_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_metadata_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def export_image_item_tiff(
    item: ExperimentItem,
    path: str | Path,
    *,
    frame_index: int | None = None,
    dpi: int = 300,
) -> Path:
    if item.stack is None:
        raise ValueError("The selected dataset is not an image stack.")
    destination = Path(path).expanduser()
    # The whole dataset: all chunks of 4D data (axes TZYX). One frame comes
    # from the current chunk.
    stack = item.full_stack if frame_index is None else item.stack
    data_array = stack.data_array
    data = np.asarray(stack.data)
    axes = "TZYX" if stack.is_4d else "ZYX"
    if frame_index is not None:
        index = max(0, min(int(frame_index), stack.n_images - 1))
        data = data[index]
        axes = "YX"
    metadata = {
        "axes": axes,
        "pyathina_tiff_export": TIFF_EXPORT_VERSION,
        "exported_frame_index": (
            None if frame_index is None else int(frame_index)
        ),
        "exported_chunk_index": (
            int(item.current_chunk)
            if item.is_4d and frame_index is not None
            else None
        ),
        "resolution_dpi": int(dpi),
        "name": item.name,
        "kind": item.kind,
        "source_path": stack.source_path,
        "data_array_name": data_array.name,
        "attrs": _metadata_value(dict(data_array.attrs)),
        "coordinates": {
            axis: {
                "values": _metadata_value(
                    np.asarray(data_array.coords[axis].values)
                ),
                "attrs": _metadata_value(
                    dict(data_array.coords[axis].attrs)
                ),
            }
            for axis in stack.axes
        },
    }
    tifffile.imwrite(
        destination,
        data,
        photometric="minisblack",
        metadata=metadata,
        resolution=(int(dpi), int(dpi)),
        resolutionunit="INCH",
    )
    return destination
