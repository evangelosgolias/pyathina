"""Import Igor Pro HDF5 experiments and calibrated numeric waves."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any

import h5py
import numpy as np
import xarray as xr

from pyAthina.experiment import Experiment
from pyAthina.io import load_h5_dataset_stacks
from pyAthina.models import AXES_3D, AXES_4D, ImageStack


IGOR_SOURCE_FORMAT_KEY = "source_format"
IGOR_WAVE_METADATA_KEY = "igor_wave"
IGOR_PACKED_DATA_PATH = "/Packed Data"


def load_browsable_experiment(path: str | Path) -> Experiment:
    """Load a supported external experiment for read-only browsing."""
    source = Path(path).expanduser()
    suffix = source.suffix.casefold()
    if suffix == ".h5xp":
        return load_h5xp_experiment(source)
    if suffix == ".ibw":
        experiment = Experiment()
        payload = _load_binary_wave(source)
        source_data = np.asarray(payload["wave"]["wData"])
        if source_data.ndim == 1:
            profile = _ibw_payload_to_profile(source, payload)
            experiment.add_profile(
                profile,
                name=str(profile.name or source.stem),
                kind="Igor wave",
                parent_id=experiment.root_folder_id,
            )
        else:
            stack = _ibw_payload_to_stack(source, payload, dtype=np.float32)
            experiment.add_stack(
                stack,
                name=stack.name,
                kind="Igor wave",
                parent_id=experiment.root_folder_id,
            )
        return experiment

    from pyAthina.project_io import load_experiment_hdf5
    from pyAthina.project_io import PROJECT_FORMAT

    with h5py.File(source, "r") as h5:
        file_format = _text(h5.attrs.get("pyathina_format"))
    if file_format == PROJECT_FORMAT:
        return load_experiment_hdf5(source)
    return load_hdf5_dataset_experiment(source)


def load_hdf5_dataset_experiment(path: str | Path) -> Experiment:
    """Create a browsable experiment from numeric HDF5 image datasets."""
    source = Path(path).expanduser()
    experiment = Experiment()
    with h5py.File(source, "r") as h5:
        _import_hdf5_dataset_group(
            h5,
            experiment,
            experiment.root_folder_id,
            source,
        )
    if not experiment.items():
        raise ValueError(
            "No numeric 2D or 3D image datasets were found in this HDF5 file."
        )
    return experiment


def _import_hdf5_dataset_group(
    group: h5py.Group,
    experiment: Experiment,
    parent_id: str,
    source: Path,
) -> int:
    imported = 0
    for name, obj in group.items():
        if isinstance(obj, h5py.Group):
            folder = experiment.create_folder(name, parent_id=parent_id)
            child_imported = _import_hdf5_dataset_group(
                obj,
                experiment,
                folder.folder_id,
                source,
            )
            if child_imported:
                imported += child_imported
            else:
                experiment.remove_folder(folder.folder_id)
            continue
        if not _is_numeric_wave(obj):
            continue
        stacks = load_h5_dataset_stacks(source, obj.name)
        for stack in stacks:
            component = stack.data_array.attrs.get("complex_component")
            experiment.add_stack(
                stack,
                name=f"{name} {component}" if component else name,
                kind="HDF5 dataset",
                parent_id=parent_id,
            )
            imported += 1
    return imported


def load_h5xp_experiment(path: str | Path) -> Experiment:
    """Import an Igor Pro ``.h5xp`` experiment hierarchy."""
    source = Path(path).expanduser()
    experiment = Experiment()
    with h5py.File(source, "r") as h5:
        file_attrs = _h5_attrs(h5)
        _import_h5_group(
            h5,
            experiment,
            experiment.root_folder_id,
            source,
            file_attrs,
        )
    if not experiment.items():
        raise ValueError(
            "No numeric 2D or 3D Igor waves were found in this H5XP file."
        )
    return experiment


def load_h5xp_packed_data_experiment(path: str | Path) -> Experiment:
    """Import numeric Igor waves from the ``/Packed Data`` group only."""
    source = Path(path).expanduser()
    experiment = Experiment()
    with h5py.File(source, "r") as h5:
        if IGOR_PACKED_DATA_PATH not in h5:
            raise ValueError(
                f"Igor H5XP file does not contain {IGOR_PACKED_DATA_PATH}."
            )
        packed_data = h5[IGOR_PACKED_DATA_PATH]
        if not isinstance(packed_data, h5py.Group):
            raise ValueError(
                f"Igor H5XP path {IGOR_PACKED_DATA_PATH} is not a group."
            )
        file_attrs = _h5_attrs(h5)
        _import_h5_group(
            packed_data,
            experiment,
            experiment.root_folder_id,
            source,
            file_attrs,
            excluded_group_paths={f"{IGOR_PACKED_DATA_PATH}/Packages"},
        )
    if not experiment.items():
        raise ValueError(
            "No numeric 2D or 3D Igor waves were found in /Packed Data."
        )
    return experiment


def load_ibw_stack(path: str | Path, dtype=np.float32) -> ImageStack:
    """Load a numeric 2D to 4D Igor binary wave as an image stack.

    Igor's chunks (dimension 3) become pyAthina's chunk axis t.
    """
    source = Path(path).expanduser()
    payload = _load_binary_wave(source)
    return _ibw_payload_to_stack(source, payload, dtype=dtype)


def load_ibw_profile(path: str | Path, dtype=np.float64) -> xr.DataArray:
    """Load a numeric 1D Igor binary wave as a saved profile."""
    source = Path(path).expanduser()
    payload = _load_binary_wave(source)
    return _ibw_payload_to_profile(source, payload, dtype=dtype)


def _ibw_payload_to_stack(
    source: Path,
    payload: dict[str, Any],
    *,
    dtype=np.float32,
) -> ImageStack:
    version = int(payload.get("version", 0))
    wave = payload["wave"]
    source_data = np.asarray(wave["wData"])
    if source_data.ndim not in {2, 3, 4}:
        raise ValueError(
            "Only 2D, 3D or 4D numeric Igor binary waves can be imported as images."
        )
    if not np.issubdtype(source_data.dtype, np.number):
        raise ValueError("Text Igor binary waves can not be imported as images.")
    if np.iscomplexobj(source_data):
        raise ValueError(
            "Complex Igor binary waves can not be imported as image stacks."
        )

    data = _igor_array_to_zyx(np.asarray(source_data, dtype=dtype))
    axis_info = _ibw_axis_info(wave, source_data.shape)
    wave_name = _ibw_wave_name(source, payload)
    metadata = _ibw_metadata(
        source,
        payload,
        axis_info,
        source_data.shape,
        wave_name,
        version,
    )
    data_array = xr.DataArray(
        data,
        dims=AXES_4D if data.ndim == 4 else AXES_3D,
        coords=_coords_from_source_axes(axis_info, source_data.shape),
        attrs=metadata,
        name="intensity",
    )
    return ImageStack.from_xarray(
        data_array,
        name=wave_name or source.stem,
        source_path=str(source.resolve()),
    )


def _ibw_payload_to_profile(
    source: Path,
    payload: dict[str, Any],
    *,
    dtype=np.float64,
) -> xr.DataArray:
    version = int(payload.get("version", 0))
    wave = payload["wave"]
    source_data = np.asarray(wave["wData"])
    if source_data.ndim != 1:
        raise ValueError("Only 1D Igor binary waves can be imported as profiles.")
    if not np.issubdtype(source_data.dtype, np.number):
        raise ValueError("Text Igor binary waves can not be imported as profiles.")
    if np.iscomplexobj(source_data):
        raise ValueError("Complex Igor binary waves can not be imported as profiles.")

    axis_info = _ibw_axis_info(wave, source_data.shape)
    wave_name = _ibw_wave_name(source, payload)
    metadata = _ibw_metadata(
        source,
        payload,
        axis_info,
        source_data.shape,
        wave_name,
        version,
    )
    axis_meta = axis_info[0]
    data_units = _ibw_data_units(wave)
    attrs = dict(metadata)
    if data_units:
        attrs["units"] = data_units
    return xr.DataArray(
        np.asarray(source_data, dtype=dtype),
        dims=("x",),
        coords={"x": _coord("x", axis_meta, "x", "")},
        attrs=attrs,
        name=wave_name or source.stem,
    )


def _ibw_metadata(
    source: Path,
    payload: dict[str, Any],
    axis_info: list[dict[str, Any]],
    source_shape: tuple[int, ...],
    wave_name: str,
    version: int,
) -> dict[str, Any]:
    wave = payload["wave"]
    header = wave["wave_header"]
    return {
        IGOR_SOURCE_FORMAT_KEY: "igor_ibw",
        IGOR_WAVE_METADATA_KEY: {
            "path": str(source.resolve()),
            "version": version,
            "wave_name": wave_name,
            "type": int(header.get("type", 0)),
            "npnts": int(header.get("npnts", int(np.prod(source_shape)))),
            "nDim": [int(value) for value in header.get("nDim", [])],
            "axis_scaling": _axis_scaling_metadata(axis_info),
            "data_units": _ibw_data_units(wave),
            "note": _text(wave.get("note")),
            "formula": _text(wave.get("formula")),
        },
    }


def _load_binary_wave(path: Path) -> dict[str, Any]:
    try:
        from igor2 import binarywave
    except ImportError as exc:
        raise ImportError(
            "Reading Igor .ibw files requires the igor2 package."
        ) from exc

    version = _ibw_version(path)
    if version == 7:
        wave = binarywave.setup_wave(byte_order="=")
        wave._wave_versions[7] = wave._wave_versions[5]
        with path.open("rb") as handle:
            return wave.unpack_stream(handle)
    return binarywave.load(str(path))


def _ibw_version(path: Path) -> int:
    with path.open("rb") as handle:
        first = handle.read(2)
    if len(first) != 2:
        raise ValueError(f"Not a valid Igor binary wave file: {path}")
    byte_order = ">" if first[0] == 0 else "<"
    return int(struct.unpack(f"{byte_order}h", first)[0])


def _ibw_byte_order(path: Path) -> str:
    with path.open("rb") as handle:
        first = handle.read(2)
    if len(first) != 2:
        raise ValueError(f"Not a valid Igor binary wave file: {path}")
    return ">" if first[0] == 0 else "<"


def _ibw_wave_name(path: Path, payload: dict[str, Any]) -> str:
    if int(payload.get("version", 0)) == 7:
        long_name = _ibw_long_wave_name(path)
        if long_name:
            return long_name
    wave = payload["wave"]
    return _text(wave["wave_header"].get("bname")) or path.stem


def _ibw_long_wave_name(path: Path) -> str:
    byte_order = _ibw_byte_order(path)
    data = path.read_bytes()
    if len(data) < 58:
        return ""
    size = int(struct.unpack_from(f"{byte_order}H", data, 56)[0])
    if size <= 0 or size > len(data):
        return ""
    return data[-size:].decode("utf-8", errors="replace").split("\0", 1)[0]


def _ibw_axis_info(
    wave: dict[str, Any],
    shape: tuple[int, ...],
) -> list[dict[str, Any]]:
    header = wave["wave_header"]
    deltas = np.asarray(header.get("sfA", []), dtype=np.float64)
    starts = np.asarray(header.get("sfB", []), dtype=np.float64)
    units = _ibw_dimension_units(wave)
    labels = _ibw_dimension_labels(wave)
    result: list[dict[str, Any]] = []
    for index, size in enumerate(shape):
        delta = float(deltas[index]) if index < deltas.size else 1.0
        start = float(starts[index]) if index < starts.size else 0.0
        values = _linear_igor_coordinates(start, delta, int(size))
        result.append(
            {
                "values": values,
                "start": start,
                "delta": delta,
                "end": float(values[-1]),
                "units": units[index] if index < len(units) else "",
                "label": labels[index] if index < len(labels) else "",
            }
        )
    return result


def _ibw_dimension_units(wave: dict[str, Any]) -> list[str]:
    header = wave["wave_header"]
    short_units = _string_vector(header.get("dimUnits"), 4)
    sizes = [int(value) for value in wave["bin_header"].get("dimEUnitsSize", [])]
    extended = _split_optional_strings(wave.get("dimension_units"), sizes)
    return [
        extended[index] or short_units[index]
        for index in range(4)
    ]


def _ibw_data_units(wave: dict[str, Any]) -> str:
    extended = _text(wave.get("data_units"))
    if extended:
        return extended
    return _text(wave["wave_header"].get("dataUnits"))


def _ibw_dimension_labels(wave: dict[str, Any]) -> list[str]:
    labels = wave.get("labels")
    result: list[str] = []
    if isinstance(labels, (list, tuple)):
        for axis_labels in labels[:4]:
            if isinstance(axis_labels, (list, tuple)) and axis_labels:
                result.append(_text(axis_labels[0]))
            else:
                result.append("")
    while len(result) < 4:
        result.append("")
    return result


def _split_optional_strings(value: Any, sizes: list[int]) -> list[str]:
    data = value if isinstance(value, bytes) else _text(value).encode()
    result: list[str] = []
    start = 0
    for size in sizes[:4]:
        end = start + max(0, int(size))
        result.append(
            data[start:end].decode("utf-8", errors="replace")
            if end > start
            else ""
        )
        start = end
    while len(result) < 4:
        result.append("")
    return result


def _import_h5_group(
    group: h5py.Group,
    experiment: Experiment,
    parent_id: str,
    source: Path,
    file_attrs: dict[str, Any],
    excluded_group_paths: set[str] | None = None,
) -> int:
    imported = 0
    for name, obj in group.items():
        if isinstance(obj, h5py.Group):
            if excluded_group_paths and obj.name in excluded_group_paths:
                continue
            folder = experiment.create_folder(name, parent_id=parent_id)
            child_imported = _import_h5_group(
                obj,
                experiment,
                folder.folder_id,
                source,
                file_attrs,
                excluded_group_paths=excluded_group_paths,
            )
            if child_imported:
                imported += child_imported
            else:
                experiment.remove_folder(folder.folder_id)
            continue
        if not _is_numeric_wave(obj):
            continue
        stack = _h5_wave_to_stack(
            obj,
            source=source,
            file_attrs=file_attrs,
        )
        experiment.add_stack(
            stack,
            name=name,
            kind="Igor wave",
            parent_id=parent_id,
        )
        imported += 1
    return imported


def _is_numeric_wave(obj: Any) -> bool:
    if not isinstance(obj, h5py.Dataset):
        return False
    if _is_dimension_scale(obj):
        return False
    return (
        obj.ndim in {2, 3, 4}
        and np.issubdtype(obj.dtype, np.number)
    )


def _is_dimension_scale(dataset: h5py.Dataset) -> bool:
    return _text(dataset.attrs.get("CLASS")).casefold() == "dimension_scale"


def _h5_wave_to_stack(
    dataset: h5py.Dataset,
    *,
    source: Path,
    file_attrs: dict[str, Any],
) -> ImageStack:
    source_data = np.asarray(dataset)
    data = _igor_array_to_zyx(source_data)
    attrs = _h5_attrs(dataset)
    axis_info = _h5_axis_info(dataset, source_data.shape, attrs)
    metadata = {
        IGOR_SOURCE_FORMAT_KEY: "igor_h5xp",
        IGOR_WAVE_METADATA_KEY: {
            "path": dataset.name,
            "file_attrs": file_attrs,
            "group_attrs": _h5_attrs(dataset.parent),
            "dataset_attrs": attrs,
            "axis_scaling": _axis_scaling_metadata(axis_info),
            "note": _first_text(
                attrs,
                ("note", "wave_note", "WaveNote", "IGORWaveNote"),
            ),
        },
    }
    data_array = xr.DataArray(
        data,
        dims=AXES_4D if data.ndim == 4 else AXES_3D,
        coords=_coords_from_source_axes(axis_info, source_data.shape),
        attrs=metadata,
        name="intensity",
    )
    return ImageStack.from_xarray(
        data_array,
        name=dataset.name.rsplit("/", 1)[-1],
        source_path=str(source.resolve()),
    )


def _h5_axis_info(
    dataset: h5py.Dataset,
    shape: tuple[int, ...],
    attrs: dict[str, Any],
) -> list[dict[str, Any]]:
    count = len(shape)
    deltas = _numeric_vector(
        _first_value(attrs, ("sfA", "delta", "deltas")),
        count,
    )
    starts = _numeric_vector(
        _first_value(attrs, ("sfB", "start", "starts")),
        count,
    )
    combined = _first_value(attrs, ("IGORWaveScaling", "wave_scaling"))
    if combined is not None:
        combined_starts, combined_deltas = _start_delta_vectors(
            combined,
            count,
        )
        if combined_starts is not None:
            starts = combined_starts
        if combined_deltas is not None:
            deltas = combined_deltas
    units = _string_vector(
        _first_value(
            attrs,
            ("dimUnits", "dimension_units", "IGORWaveUnits"),
        ),
        count,
    )
    labels = _string_vector(
        _first_value(
            attrs,
            ("dimLabels", "dimension_labels", "IGORDimensionLabels"),
        ),
        count,
    )

    result: list[dict[str, Any]] = []
    for index, size in enumerate(shape):
        values = _attached_dimension_scale(dataset, index, size)
        if values is None:
            start = float(starts[index]) if starts is not None else 0.0
            delta = float(deltas[index]) if deltas is not None else 1.0
            values = _linear_igor_coordinates(start, delta, size)
        else:
            start = float(values[0])
            delta = float(values[1] - values[0]) if size > 1 else 0.0
        result.append(
            {
                "values": values,
                "start": start,
                "delta": delta,
                "end": float(values[-1]),
                "units": units[index] if units else "",
                "label": labels[index] if labels else "",
            }
        )
    return result


def _attached_dimension_scale(
    dataset: h5py.Dataset,
    index: int,
    size: int,
) -> np.ndarray | None:
    try:
        scales = list(dataset.dims[index].values())
    except Exception:
        return None
    for scale in scales:
        try:
            values = np.asarray(scale, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if values.ndim == 1 and values.size == size:
            return values
    return None


def _igor_array_to_zyx(data: np.ndarray) -> np.ndarray:
    """Igor's (rows, columns, layers, chunks) order to (t,) z, y, x."""
    if data.ndim == 2:
        return np.asarray(data).T[np.newaxis, :, :]
    if data.ndim == 3:
        return np.asarray(data).transpose(2, 1, 0)
    if data.ndim == 4:
        return np.asarray(data).transpose(3, 2, 1, 0)
    raise ValueError("Igor waves must have two to four dimensions.")


def _coords_from_source_axes(
    axis_info: list[dict[str, Any]],
    source_shape: tuple[int, ...],
) -> dict[str, xr.DataArray]:
    x_meta = axis_info[0]
    y_meta = axis_info[1]
    if len(source_shape) >= 3:
        z_meta = axis_info[2]
    else:
        z_meta = {"values": np.array([0.0]), "units": "index", "label": "layer"}
    coords = {
        "z": _coord("z", z_meta, "layer", "index"),
        "y": _coord("y", y_meta, "y", ""),
        "x": _coord("x", x_meta, "x", ""),
    }
    if len(source_shape) == 4:
        coords = {"t": _coord("t", axis_info[3], "t", "index"), **coords}
    return coords


def _coord(
    axis: str,
    metadata: dict[str, Any],
    default_label: str,
    default_units: str,
) -> xr.DataArray:
    label = _text(metadata.get("label")) or default_label
    units = _text(metadata.get("units")) or default_units
    return xr.DataArray(
        np.asarray(metadata["values"], dtype=np.float64),
        dims=(axis,),
        attrs={"long_name": label, "units": units},
    )


def _linear_igor_coordinates(
    start: float,
    delta: float,
    size: int,
) -> np.ndarray:
    end = float(start) + (int(size) - 1) * float(delta)
    if size <= 1:
        return np.array([float(start)], dtype=np.float64)
    return np.linspace(float(start), end, int(size), dtype=np.float64)


def _start_delta_vectors(
    value: Any,
    count: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None, None
    if matrix.ndim == 1 and matrix.size >= 2 * count:
        pairs = matrix[: 2 * count].reshape(count, 2)
        return pairs[:, 0], pairs[:, 1]
    if matrix.ndim != 2:
        return None, None
    if matrix.shape[0] >= count + 1 and matrix.shape[1] == 2:
        # Igor's HDF5 export writes one leading row for data-value scaling,
        # followed by one [delta, start] row for each wave dimension.
        dimensions = matrix[1 : count + 1]
        return (
            np.asarray(dimensions[:, 1], dtype=np.float64),
            np.asarray(dimensions[:, 0], dtype=np.float64),
        )
    if matrix.shape[0] == 2 and matrix.shape[1] >= count:
        # H5XP follows Igor's wave-header order: sfA (delta), then
        # sfB (start). Check this before the ambiguous 2D pair layout.
        return (
            np.asarray(matrix[1, :count], dtype=np.float64),
            np.asarray(matrix[0, :count], dtype=np.float64),
        )
    if matrix.shape[0] >= count and matrix.shape[1] >= 2:
        # Some exporters store one (start, delta) pair per dimension.
        return (
            np.asarray(matrix[:count, 0], dtype=np.float64),
            np.asarray(matrix[:count, 1], dtype=np.float64),
        )
    if matrix.shape[0] >= 2 and matrix.shape[1] >= count:
        return (
            np.asarray(matrix[0, :count], dtype=np.float64),
            np.asarray(matrix[1, :count], dtype=np.float64),
        )
    return None, None


def _axis_scaling_metadata(
    axis_info: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "start": float(axis["start"]),
            "delta": float(axis["delta"]),
            "end": float(axis["end"]),
            "size": int(np.asarray(axis["values"]).size),
            "label": _text(axis.get("label")),
            "units": _text(axis.get("units")),
        }
        for axis in axis_info
    ]


def _h5_attrs(obj) -> dict[str, Any]:
    return {
        str(key): _plain_value(value)
        for key, value in obj.attrs.items()
    }


def _plain_value(value: Any) -> Any:
    if isinstance(value, h5py.Reference):
        return repr(value)
    if isinstance(value, bytes):
        return _text(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _plain_value(value.item())
        return [_plain_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"S", "U"}:
            if value.ndim == 0:
                return _text(value.item())
            return "".join(_text(item) for item in value.tolist()).split(
                "\0", 1
            )[0]
        if value.ndim == 0:
            return _text(value.item())
    if isinstance(value, (list, tuple)):
        return "".join(_text(item) for item in value).split("\0", 1)[0]
    return str(value).split("\0", 1)[0]


def _numeric_vector(value: Any, count: int) -> np.ndarray | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size < count:
        return None
    return vector[:count]


def _string_vector(value: Any, count: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, np.ndarray) and value.ndim > 1:
        items = list(value)
    elif isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
    else:
        items = [value]
    result = [_text(item) for item in items[:count]]
    while len(result) < count:
        result.append("")
    return result


def _first_value(metadata: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    casefolded = {key.casefold(): value for key, value in metadata.items()}
    for key in keys:
        if key.casefold() in casefolded:
            return casefolded[key.casefold()]
    return None


def _first_text(metadata: dict[str, Any], keys: tuple[str, ...]) -> str:
    return _text(_first_value(metadata, keys))
