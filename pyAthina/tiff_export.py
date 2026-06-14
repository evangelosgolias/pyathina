from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from pyAthina.experiment import ExperimentItem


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
) -> Path:
    if item.stack is None:
        raise ValueError("The selected dataset is not an image stack.")
    destination = Path(path).expanduser()
    stack = item.stack
    data_array = stack.data_array
    metadata = {
        "axes": "ZYX",
        "pyathina_tiff_export": TIFF_EXPORT_VERSION,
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
            for axis in ("z", "y", "x")
        },
    }
    tifffile.imwrite(
        destination,
        np.asarray(stack.data),
        photometric="minisblack",
        metadata=metadata,
    )
    return destination
