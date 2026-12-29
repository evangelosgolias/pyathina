from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from pyathina.experiment import ExperimentItem
from pyathina.formatting import python_scalar, storable
from pyathina.tiff_export import replaced_when_whole


TEXT_EXPORT_VERSION = 1


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_compatible(python_scalar(value))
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
    handle.write(f"# {key}: {storable(encoded)}\n")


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
    value_name = str(profile.name or "value")
    # The data units as "name (units)", as the axis: the text reader takes
    # units from the brackets, so they come back on Load.
    value_units = {"units": profile.attrs.get("units", "")}
    value_label = _coordinate_label(value_name, value_units)
    with (
        replaced_when_whole(destination) as beside,
        beside.open("w", encoding="utf-8", newline="\n") as handle,
    ):
        _write_header(handle, "pyathina_text_export", TEXT_EXPORT_VERSION)
        _write_header(handle, "data_type", "profile")
        _write_header(handle, "name", item.name)
        _write_header(handle, "kind", item.kind)
        _write_header(handle, "dimension", dimension)
        _write_header(handle, "axis_attrs", dict(coordinate.attrs))
        _write_header(handle, "metadata", dict(profile.attrs))
        values = np.asarray(profile.values)
        if np.iscomplexobj(values):
            # As Igor saves a complex wave: real and imaginary columns (its
            # tables name them wave.d.real and wave.d.imag).
            _write_header(handle, "values", "complex")
            real_label = _coordinate_label(f"{value_name}.real", value_units)
            imag_label = _coordinate_label(f"{value_name}.imag", value_units)
            handle.write(f"{axis_label}\t{real_label}\t{imag_label}\n")
            columns = (np.asarray(coordinate.values), values.real, values.imag)
        else:
            handle.write(f"{axis_label}\t{value_label}\n")
            columns = (np.asarray(coordinate.values), values)
        # (Whole numbers as such: beyond 2⁵³ a float does not hold them all.)
        table = np.empty((values.size, len(columns)), dtype=object)
        for index, column in enumerate(columns):
            table[:, index] = column
        np.savetxt(handle, table, delimiter="\t", fmt=["%d" if column.dtype.kind in "iu" else "%.17g" for column in columns])
    return destination
