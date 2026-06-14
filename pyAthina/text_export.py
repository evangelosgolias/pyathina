from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from pyAthina.experiment import ExperimentItem


TEXT_EXPORT_VERSION = 1


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_compatible(value.item())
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
            str(key): _json_compatible(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _write_header(handle: TextIO, key: str, value: Any) -> None:
    encoded = json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    handle.write(f"# {key}: {encoded}\n")


def _coordinate_label(name: str, attrs: dict[str, Any]) -> str:
    label = str(attrs.get("long_name", name))
    units = str(attrs.get("units", "")).strip()
    return f"{label} ({units})" if units else label


def export_profile_item_txt(
    item: ExperimentItem,
    path: str | Path,
) -> Path:
    if item.profile is None or item.profile.ndim != 1:
        raise ValueError("The selected dataset is not a saved profile.")
    destination = Path(path).expanduser()
    profile = item.profile
    dimension = profile.dims[0]
    coordinate = profile.coords[dimension]
    axis_label = _coordinate_label(dimension, dict(coordinate.attrs))
    value_label = str(profile.name or "value")
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        _write_header(handle, "pyathina_text_export", TEXT_EXPORT_VERSION)
        _write_header(handle, "data_type", "profile")
        _write_header(handle, "name", item.name)
        _write_header(handle, "kind", item.kind)
        _write_header(handle, "dimension", dimension)
        _write_header(handle, "axis_attrs", dict(coordinate.attrs))
        _write_header(handle, "metadata", dict(profile.attrs))
        handle.write(f"{axis_label}\t{value_label}\n")
        table = np.column_stack(
            (
                np.asarray(coordinate.values),
                np.asarray(profile.values),
            )
        )
        np.savetxt(handle, table, delimiter="\t", fmt="%.17g")
    return destination
