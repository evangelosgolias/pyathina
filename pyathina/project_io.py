"""Persistence for the native athina HDF5 experiment format."""

from __future__ import annotations

import base64
import errno
import json
import logging
import os
import re
import shutil
import stat
import time
from datetime import date, datetime
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import h5py
import numpy as np
import xarray as xr

from pyathina.analysis import history_in
from pyathina.experiment import (
    NOTEBOOK_PICTURES_METADATA_KEY,
    NOTEBOOKS_IN_MARKDOWN_METADATA_KEY,
    ROOT_FOLDER_ID,
    Experiment,
    ExperimentFolder,
    ExperimentItem,
    ExperimentNotebook,
    format_size,
    named_pictures,
)
from pyathina import complex_data, ondemand
from pyathina.file_checks import write_protected
from pyathina.formatting import python_scalar, storable
from pyathina.hdf5_parallel import compressed_nbytes, read_array, write_compressed
from pyathina.hdf5_writing import HDF5Output, hdf5_text
from pyathina.models import AXES_3D, AXES_4D, ImageStack
from pyathina.nexus_writing import has_place_in_entry, write_entry

LOGGER = logging.getLogger(__name__)


PROJECT_FORMAT = "athina experiment"
# Files written before 1.9 ("pyAthina experiment") and by 1.9.0
# ("Athina experiment") open too.
READABLE_PROJECT_FORMATS = frozenset(
    {PROJECT_FORMAT, "pyAthina experiment", "Athina experiment"}
)
PROJECT_VERSION = 2
# Written only when the experiment holds 4D data (a chunk axis t), so that
# other projects stay readable by athina versions before 4D support.
PROJECT_VERSION_4D = 3
# An attribute of the file: a random id, new with each save, by which athina
# knows a version saved by another one (experiment_versions).
SAVE_ID = "save_id"
_TEXT_DTYPE = h5py.string_dtype(encoding="utf-8")
# A temporary file of a save untouched for this long was left by one that was
# cut off.
LEFT_BEHIND_SECONDS = 86400
# The disk, or what the user may have on it, is full.
_NO_ROOM = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
# What the progress of a save counts for each dataset beside its bytes, and once
# more for its NeXus part: many small ones take longer than their bytes.
_EACH_DATASET = 1_000_000


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        encoded = {
            "__type__": "ndarray",
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
        if array.dtype.fields is not None:
            encoded["dtype_descr"] = _json_value(array.dtype.descr)
        if array.dtype.hasobject:
            # Raw object buffers contain process-local pointers, not values.
            encoded["items"] = [_json_value(item) for item in array.ravel().tolist()]
        else:
            encoded["data"] = base64.b64encode(array.tobytes()).decode("ascii")
        return encoded
    if isinstance(value, np.generic):
        return _json_value(python_scalar(value))
    if isinstance(value, bytes):
        return {
            "__type__": "bytes",
            "data": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, tuple):
        return {
            "__type__": "tuple",
            "items": [_json_value(item) for item in value],
        }
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value) and "__type__" not in value:
            return {key: _json_value(item) for key, item in value.items()}
        # Keys that are not text (numbers, as a domain segmentation's
        # labels): kept with their type, as JSON objects take text only. And
        # a key (an attribute of an HDF5 file) like the one used here.
        return {
            "__type__": "dict",
            "items": [[_json_value(key), _json_value(item)] for key, item in value.items()],
        }
    if isinstance(value, complex):
        return {
            "__type__": "complex",
            "real": value.real,
            "imag": value.imag,
        }
    if isinstance(value, (datetime, date)):
        return {
            "__type__": type(value).__name__,
            "value": value.isoformat(),
        }
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {
        "__type__": "repr",
        "value": repr(value),
    }


def _from_json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_from_json_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    value_type = value.get("__type__")
    if value_type == "ndarray":
        dtype = np.dtype(_from_json_value(value["dtype_descr"]) if "dtype_descr" in value else value["dtype"])
        if dtype.hasobject:
            if "items" not in value:
                raise ValueError("This legacy project contains unsupported raw object-array metadata.")
            array = np.empty(tuple(value["shape"]), dtype=dtype)
            if len(value["items"]) != array.size:
                raise ValueError("Invalid object-array metadata shape.")
            for index, item in enumerate(value["items"]):
                array.flat[index] = _from_json_value(item)
            return array
        raw = base64.b64decode(value["data"])
        array = np.frombuffer(raw, dtype=dtype)
        return array.reshape(tuple(value["shape"])).copy()
    if value_type == "bytes":
        return base64.b64decode(value["data"])
    if value_type == "tuple":
        return tuple(_from_json_value(item) for item in value["items"])
    if value_type == "dict":
        return {_from_json_value(key): _from_json_value(item) for key, item in value["items"]}
    if value_type == "complex":
        return complex(value["real"], value["imag"])
    if value_type == "datetime":
        return datetime.fromisoformat(value["value"])
    if value_type == "date":
        return date.fromisoformat(value["value"])
    if value_type == "repr":
        return value["value"]
    return {
        key: _from_json_value(item)
        for key, item in value.items()
    }


def _write_json(group: h5py.Group, name: str, value: Any) -> None:
    text = json.dumps(
        _json_value(value),
        ensure_ascii=True,
        separators=(",", ":"),
    )
    group.create_dataset(name, data=text, dtype=_TEXT_DTYPE)


def _read_json(group: h5py.Group, name: str) -> Any:
    value = group[name][()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return _from_json_value(json.loads(str(value)))


def _attr_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


# Data is stored with gzip level 1 and shuffle: files within ~1% of level
# 4's size, written much faster, readable by any HDF5 tool. Large arrays are
# compressed and read in parallel (pyathina.hdf5_parallel).
def _write_stack(
    group: h5py.Group,
    stack: ImageStack,
    *,
    shared_data: h5py.Dataset | None = None,
    progress: Callable[[int], None] | None = None,
    check: Callable[[], None] | None = None,
) -> None:
    data_array = stack.data_array
    assert data_array is not None
    group.attrs["stack_name"] = hdf5_text(stack.name)
    group.attrs["source_path"] = hdf5_text(stack.source_path or "")
    if stack.source_path and storable(stack.source_path) != str(stack.source_path):
        # Escaped, for the file to be found again.
        group.attrs["source_path_json"] = json.dumps(str(stack.source_path))
    _write_json(group, "data_array_name", data_array.name)
    _write_json(group, "attrs", dict(data_array.attrs))
    if shared_data is None:
        write_compressed(
            group, "data", np.asarray(data_array.data),
            progress=progress, check=check,
        )
    else:
        group["data"] = shared_data
        if progress is not None:
            progress(np.asarray(data_array.data).nbytes)
    coords_group = group.create_group("coords", track_order=True)
    for axis in stack.axes:
        coord = data_array.coords[axis]
        axis_group = coords_group.create_group(axis)
        axis_group.create_dataset("values", data=np.asarray(coord.values))
        _write_json(axis_group, "attrs", dict(coord.attrs))


def _read_values(dataset: h5py.Dataset) -> np.ndarray:
    """A stored stack's values. Large 4D data are read on demand, one chunk
    at a time, as when the file was first imported
    (:mod:`pyathina.ondemand`); the rest goes into memory."""
    if dataset.ndim == 4 and ondemand.wants_on_demand(dataset.shape, dataset.dtype):
        try:
            return ondemand.fill_temporary(
                dataset.shape,
                lambda index: read_array(dataset, index),
                dtype=dataset.dtype,
            )
        except OSError as exc:
            # No room for the temporary copy: into memory, as before.
            LOGGER.warning("Reading %s into memory: %s", dataset.name, exc)
    return read_array(dataset)


def _read_stack(group: h5py.Group, values: np.ndarray | None = None) -> ImageStack:
    axes = AXES_4D if "t" in group["coords"] else AXES_3D
    coords = {}
    for axis in axes:
        axis_group = group["coords"][axis]
        coords[axis] = xr.DataArray(
            np.asarray(axis_group["values"]),
            dims=(axis,),
            attrs=_read_json(axis_group, "attrs"),
        )
    data_array = xr.DataArray(
        read_array(group["data"]) if values is None else values,
        dims=axes,
        coords=coords,
        attrs=_read_json(group, "attrs"),
        name=_read_json(group, "data_array_name"),
    )
    source_path = _attr_text(group.attrs.get("source_path", "")) or None
    if "source_path_json" in group.attrs:
        source_path = json.loads(_attr_text(group.attrs["source_path_json"]))
    return ImageStack.from_xarray(
        data_array,
        name=_attr_text(group.attrs.get("stack_name", "Untitled")),
        source_path=source_path,
    )


def _write_data_array(
    group: h5py.Group,
    data_array: xr.DataArray,
    *,
    progress: Callable[[int], None] | None = None,
    check: Callable[[], None] | None = None,
) -> None:
    _write_json(group, "name", data_array.name)
    _write_json(group, "dims", tuple(data_array.dims))
    _write_json(group, "attrs", dict(data_array.attrs))
    write_compressed(
        group, "data", np.asarray(data_array.data),
        progress=progress, check=check,
    )
    coords_group = group.create_group("coords", track_order=True)
    for dim in data_array.dims:
        coord = data_array.coords[dim]
        dim_group = coords_group.create_group(dim)
        dim_group.create_dataset("values", data=np.asarray(coord.values))
        _write_json(dim_group, "attrs", dict(coord.attrs))
    # What else is known of the points (a temperature for each, one angle).
    others = [
        (name, coord.dims, np.asarray(coord.values), dict(coord.attrs))
        for name, coord in data_array.coords.items()
        if name not in data_array.dims
    ]
    if others:
        _write_json(group, "other_coords", others)


def _read_data_array(group: h5py.Group) -> xr.DataArray:
    dims = tuple(_read_json(group, "dims"))
    coords = {}
    for dim in dims:
        dim_group = group["coords"][dim]
        coords[dim] = xr.DataArray(
            np.asarray(dim_group["values"]),
            dims=(dim,),
            attrs=_read_json(dim_group, "attrs"),
        )
    for name, along, values, attrs in _read_json(group, "other_coords") if "other_coords" in group else ():
        coords[name] = xr.DataArray(values, dims=along, attrs=attrs)
    return xr.DataArray(
        read_array(group["data"]),
        dims=dims,
        coords=coords,
        attrs=_read_json(group, "attrs"),
        name=_read_json(group, "name"),
    )


def _same_data(first: ImageStack, second: ImageStack) -> bool:
    left = np.asarray(first.data)
    right = np.asarray(second.data)
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    # The same memory read the same way. (Memory they only share says nothing:
    # a reversed view has other values.)
    if left.strides == right.strides and left.ctypes.data == right.ctypes.data:
        return True
    return complex_data.same_values(left, right)


def _payload_nbytes(item: ExperimentItem) -> int:
    """Bytes of data written for one item (current and original)."""
    if item.profile is not None:
        return int(item.profile.values.nbytes)
    return sum(
        int(np.asarray(stack.data).nbytes)
        for stack in (item.full_stack, item.original_stack)
        if stack is not None
    )


def _check_free_space(experiment: Experiment, folder: Path) -> None:
    """Refuse a file that does not fit on its disk before it is started, not
    after minutes of writing (what fails then: pyathina.hdf5_writing). Its
    part for other programs is not counted: it is left out if need be."""
    try:
        total, _used, free = shutil.disk_usage(folder)
    except OSError:
        total = 0
    if not total:
        return  # not known, as on some network drives
    items = experiment.items()
    # (Of text in the file: four letters for three bytes of a picture.)
    pictures = sum(len(one) for notebook in experiment.notebooks() for one in notebook.pictures.values()) * 4 // 3
    data = pictures + sum(_payload_nbytes(item) for item in items)
    # Besides the data: metadata, and the groups and attributes of each
    # dataset (about 20 kB).
    besides = min(50_000_000, 5_000_000 + data) + 25_000 * len(items)
    if free >= data + besides:
        return
    # Now as the data are written: compressed (counts to a quarter), and an
    # unchanged original once with its dataset.
    stored = pictures
    for item in items:
        if item.profile is not None:
            stored += compressed_nbytes(item.profile.values)
            continue
        stored += compressed_nbytes(item.full_stack.data)
        if not _same_data(item.full_stack, item.original_stack):
            stored += compressed_nbytes(item.original_stack.data)
    needed = int(1.15 * stored) + besides
    if free < needed:
        raise OSError(
            f"There is not enough free space in {folder} to save the "
            f"experiment: it needs {format_size(needed)}, and "
            f"{format_size(free)} is free."
        )


def _keep_permissions(old: Path, new: Path) -> None:
    """Let the others open ``new`` as they could the file it replaces."""
    try:
        before = old.stat()
    except OSError:
        return  # nothing to replace
    mode = stat.S_IMODE(before.st_mode)
    try:
        if before.st_gid != new.stat().st_gid:
            os.chown(new, -1, before.st_gid)
    except OSError:
        mode &= ~stat.S_IRWXG  # they are for another group
    try:
        os.chmod(new, mode)
    except OSError:
        pass  # a network drive that has none


def is_experiment_file(path: str | Path) -> bool:
    """Whether ``path`` is a native athina experiment."""
    try:
        with h5py.File(path, "r") as h5:
            return (
                _attr_text(h5.attrs.get("pyathina_format", ""))
                in READABLE_PROJECT_FORMATS
            )
    except (OSError, ValueError, KeyError, RuntimeError):  # of a damaged file too
        return False


def _write_item(
    group: h5py.Group,
    item: ExperimentItem,
    *,
    progress: Callable[[int], None],
    check: Callable[[], None],
) -> None:
    group.attrs["name"] = hdf5_text(item.name)
    group.attrs["parent_id"] = item.parent_id
    group.attrs["kind"] = hdf5_text(item.kind)
    group.attrs["added_utc"] = item.added_utc
    group.attrs["modified_utc"] = item.modified_utc
    if item.profile is not None:
        group.attrs["item_type"] = "line_profile"
        _write_data_array(
            group.create_group("profile"),
            item.profile,
            progress=progress,
            check=check,
        )
    else:
        stack = item.full_stack
        assert stack is not None
        assert item.original_stack is not None
        group.attrs["item_type"] = "image"
        if stack.is_4d:
            group.attrs["chunk_index"] = int(item.current_chunk)
            # Whether processing applies to every chunk.
            group.attrs["all_chunks"] = bool(item.all_chunks)
        current_group = group.create_group("current")
        _write_stack(
            current_group, stack,
            progress=progress, check=check,
        )
        original_group = group.create_group("original")
        shared_data = (
            current_group["data"]
            if _same_data(stack, item.original_stack)
            else None
        )
        _write_stack(
            original_group,
            item.original_stack,
            shared_data=shared_data,
            progress=progress,
            check=check,
        )


def save_experiment_hdf5(
    experiment: Experiment,
    path: str | Path,
    *,
    cancelled: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
    nexus: bool = True,
) -> Path:
    """Save a complete experiment hierarchy using an atomic file replace.

    ``cancelled`` (optional) is checked during the write; when it returns
    True the partial file is removed and :class:`InterruptedError` raised.
    ``progress(done, total)`` reports the data bytes written, with a share for
    each dataset. ``nexus=False`` leaves out the part for other programs
    (:mod:`pyathina.nexus_writing`); so does a disk with no room for it.
    """

    def check_cancelled() -> None:
        output.check()
        if cancelled is not None and cancelled():
            raise InterruptedError("Saving the experiment was cancelled.")

    total = (
        sum(
            _payload_nbytes(item) + _EACH_DATASET * (1 + (nexus and has_place_in_entry(item)))
            for item in experiment.items()
        )
        if progress is not None
        else 0
    )
    done = 0

    def advance(nbytes: int) -> None:
        nonlocal done
        done += int(nbytes)
        if progress is not None:
            progress(done, total)

    destination = Path(path).expanduser()
    if write_protected(destination):
        raise PermissionError(f"{destination.name} is write-protected: nothing was saved.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _check_free_space(experiment, destination.parent)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex[:8]}.tmp")
    output = HDF5Output(temporary, destination)
    own_part_written = False
    try:
        with output, h5py.File(output, "w", track_order=True) as h5:
            h5.attrs["pyathina_format"] = PROJECT_FORMAT
            h5.attrs["format_version"] = (
                PROJECT_VERSION_4D
                if any(
                    stack is not None and stack.is_4d
                    for item in experiment.items()
                    for stack in (item.full_stack, item.original_stack)
                )
                else PROJECT_VERSION
            )
            h5.attrs[SAVE_ID] = uuid4().hex
            h5.attrs["current_folder_id"] = experiment.current_folder_id
            _write_json(h5, "metadata", _metadata_with_pictures(experiment))

            notebooks_group = h5.create_group("Notebooks", track_order=True)
            for notebook in experiment.notebooks():
                group = notebooks_group.create_group(notebook.notebook_id)
                group.attrs["title"] = hdf5_text(notebook.title)
                group.attrs["created_utc"] = notebook.created_utc
                group.attrs["modified_utc"] = notebook.modified_utc
                group.create_dataset(
                    "text",
                    data=hdf5_text(notebook.text),
                    dtype=_TEXT_DTYPE,
                )

            folders_group = h5.create_group("folders", track_order=True)
            for folder in experiment.folders():
                group = folders_group.create_group(folder.folder_id)
                group.attrs["name"] = hdf5_text(folder.name)
                group.attrs["parent_id"] = folder.parent_id or ""
                if folder.note:
                    group.attrs["note"] = hdf5_text(folder.note)

            items_group = h5.create_group("datasets", track_order=True)
            for item in experiment.items():
                check_cancelled()
                try:
                    _write_item(items_group.create_group(item.item_id), item, progress=advance, check=check_cancelled)
                except (TypeError, RecursionError) as exc:
                    # Of all the datasets, which one keeps the file from being written.
                    raise TypeError(f"The dataset '{item.name}' cannot be saved: {exc}") from exc
                advance(_EACH_DATASET)
            check_cancelled()
            own_part_written = True
            if nexus:
                write_entry(h5, experiment, destination, check_cancelled, lambda: advance(_EACH_DATASET))
        check_cancelled()
        _keep_permissions(destination, temporary)
        os.replace(temporary, destination)
    except BaseException as exc:
        try:
            os.chmod(temporary, 0o600)  # Windows deletes no read-only file
        except OSError:
            pass
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # its disk is gone: the error that is raised says so
        if not (nexus and own_part_written and isinstance(exc, OSError) and exc.errno in _NO_ROOM):
            raise
        LOGGER.warning("%s is saved without its NeXus part, for which the disk has no room", destination.name)
        return save_experiment_hdf5(experiment, path, cancelled=cancelled, progress=progress, nexus=False)
    _remove_left_behind(destination)
    return destination


def _remove_left_behind(destination: Path) -> None:
    """Delete the temporary files of saves of this experiment that were cut
    off (athina was killed, or the computer): hidden ones, as large as the
    experiment. Not one touched within a day: another athina may write it."""
    left = re.compile(rf"\.{re.escape(destination.name)}\.[0-9a-f]{{8}}\.tmp")
    try:
        with os.scandir(destination.parent) as entries:
            files = [entry for entry in entries if left.fullmatch(entry.name)]
        for entry in files:
            if time.time() - entry.stat().st_mtime > LEFT_BEHIND_SECONDS:
                os.unlink(entry.path)
    except OSError:
        LOGGER.warning("Could not clean up beside %s", destination, exc_info=True)


def _read_item(item_id: str, group: h5py.Group) -> tuple[ExperimentItem, Exception | None]:
    """One dataset, and the error when only its original cannot be read: the
    dataset is its own original then."""
    name = _attr_text(group.attrs["name"])
    item_type = _attr_text(group.attrs.get("item_type", "image"))
    about = {
        "item_id": item_id,
        "name": name,
        "parent_id": _attr_text(group.attrs["parent_id"]),
        "added_utc": _attr_text(group.attrs.get("added_utc", "")),
        "modified_utc": _attr_text(group.attrs.get("modified_utc", "")),
    }
    if item_type == "line_profile":
        return ExperimentItem(
            **about,
            stack=None,
            original_stack=None,
            kind=_attr_text(group.attrs.get("kind", "line profile")),
            profile=_read_data_array(group["profile"]),
        ), None
    current_data = group["current"]["data"]
    values = _read_values(current_data)
    original_stack = problem = None
    try:
        original_data = group["original"]["data"]
        if original_data == current_data and values.ndim == 4:
            # Unchanged 4D data are shared, read-only, by the dataset and
            # its original instead of held twice (processing builds new
            # arrays; a stray in-place write fails instead of changing
            # the original).
            values.flags.writeable = False
            original_values = values
        elif original_data == current_data:
            # An unchanged dataset stores its data once (hard link):
            # copy it instead of decompressing it again.
            original_values = values.copy()
        else:
            original_values = _read_values(original_data)
        original_stack = _read_stack(group["original"], original_values)
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - given back, with the dataset
        problem = exc
    stack = _read_stack(group["current"], values)
    stack.name = name
    return ExperimentItem(
        **about,
        stack=stack,
        original_stack=stack.owned_copy() if original_stack is None else original_stack,
        kind=_attr_text(group.attrs.get("kind", "loaded")),
        chunk_index=int(group.attrs.get("chunk_index", 0)),
        all_chunks=bool(group.attrs.get("all_chunks", False)) and stack.is_4d,
    ), problem


def _read_folder(folder_id: str, group: h5py.Group) -> ExperimentFolder:
    note = _attr_text(group.attrs.get("note", ""))
    return ExperimentFolder(
        folder_id=folder_id,
        name=_attr_text(group.attrs["name"]),
        parent_id=_attr_text(group.attrs.get("parent_id", "")) or None,
        # Blank text is no note, as Experiment.set_folder_note.
        note=note if note.strip() else "",
    )


def _stand_in_folders(
    folders: list[ExperimentFolder],
    items: list[ExperimentItem],
    unread: list[dict[str, str]],
) -> None:
    """In a damaged experiment: a folder in the place of each that cannot be
    read, for the datasets and folders in it. (Without one, nothing of the
    experiment opened.)"""
    known = {ROOT_FOLDER_ID, *(folder.folder_id for folder in folders)}
    names = {folder.name.casefold() for folder in folders if folder.parent_id == ROOT_FOLDER_ID}
    for record in (*folders, *items):
        if record.parent_id is None or record.parent_id in known:
            continue
        name, number = "unread folder", 0
        while name in names:
            number += 1
            name = f"unread folder_{number}"
        names.add(name)
        known.add(record.parent_id)
        folders.append(ExperimentFolder(record.parent_id, name, ROOT_FOLDER_ID))
        if not any(entry["path"] in ("a folder", "the folders") for entry in unread):
            unread.append({"path": f"the folder of {record.name}", "reason": "it is not in the file"})


def pictures_as_text(pictures: Mapping[str, bytes]) -> dict[str, str]:
    """The pictures of a notebook as the experiment's metadata can hold them."""
    return {name: base64.b64encode(data).decode("ascii") for name, data in pictures.items()}


# The name of a picture is that of a file, too, when the notebook is exported:
# of a file in the folder made for it, and nowhere else.
_PICTURE_NAME = re.compile(r"\w[\w .-]*\.(png|jpe?g)", re.IGNORECASE)


def pictures_from_text(record) -> dict[str, bytes]:
    """The pictures of :func:`pictures_as_text`; what is none is left out."""
    pictures = {}
    for name, value in record.items() if isinstance(record, dict) else ():
        if not _PICTURE_NAME.fullmatch(str(name)):
            continue
        try:
            pictures[str(name)] = base64.b64decode(str(value), validate=True)
        except ValueError:
            continue
    return pictures


def _metadata_with_pictures(experiment: Experiment) -> dict:
    """The metadata as the file has them, with the pictures that the texts of
    the notebooks name, and which of these are Markdown."""
    pictures, more = {}, {}
    for notebook in experiment.notebooks():
        named = named_pictures(notebook.pictures, notebook.text)
        if named:
            pictures[notebook.notebook_id] = pictures_as_text(named)
    if pictures:
        more[NOTEBOOK_PICTURES_METADATA_KEY] = pictures
    if in_markdown := [notebook.notebook_id for notebook in experiment.notebooks() if notebook.markdown]:
        more[NOTEBOOKS_IN_MARKDOWN_METADATA_KEY] = in_markdown
    return {**experiment.metadata, **more} if more else experiment.metadata


def _read_notebook(notebook_id: str, group: h5py.Group) -> ExperimentNotebook:
    text = group["text"][()]
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    return ExperimentNotebook(
        notebook_id=notebook_id,
        title=_attr_text(group.attrs.get("title", "Untitled Notebook")),
        text=str(text),
        created_utc=_attr_text(group.attrs.get("created_utc", "")),
        modified_utc=_attr_text(group.attrs.get("modified_utc", "")),
    )


def load_experiment_hdf5(
    path: str | Path, *, unread: list[dict[str, str]] | None = None
) -> Experiment:
    """Load a native athina HDF5 experiment.

    What cannot be read (a file damaged by a bad disk, say) is an error. With
    a list ``unread`` the rest is loaded, and each part that is not is added
    to the list: {"path": "root/image", "reason": …}. Never save such an
    experiment over its file: what is damaged there would be lost for good.
    """

    def failed(what: str, exc: Exception) -> None:
        if unread is None or isinstance(exc, MemoryError):
            raise exc
        unread.append({"path": what, "reason": str(exc)})

    source = Path(path).expanduser()
    with h5py.File(source, "r") as h5:
        file_format = _attr_text(h5.attrs.get("pyathina_format", ""))
        if file_format not in READABLE_PROJECT_FORMATS:
            raise ValueError("This is not an athina experiment file.")
        version = int(h5.attrs.get("format_version", 0))
        if version not in {1, PROJECT_VERSION, PROJECT_VERSION_4D}:
            raise ValueError(
                f"Unsupported athina experiment version: {version}."
            )

        folders = []
        try:
            folders_group = h5["folders"]
            folder_ids = list(folders_group)
        except Exception as exc:  # noqa: BLE001 - noted, or raised again
            failed("the folders", exc)
            folder_ids = []
        for folder_id in folder_ids:
            try:
                folders.append(_read_folder(str(folder_id), folders_group[folder_id]))
            except Exception as exc:  # noqa: BLE001 - noted, or raised again
                failed("a folder", exc)
        if not unread and not any(folder.folder_id == ROOT_FOLDER_ID for folder in folders):
            raise ValueError("The athina experiment has no root folder.")

        parents = {folder.folder_id: folder for folder in folders}

        def item_path(item_id: str) -> str:
            try:
                attrs = datasets[item_id].attrs
                names = [_attr_text(attrs["name"])]
                folder = parents.get(_attr_text(attrs["parent_id"]))
            except Exception:  # noqa: BLE001 - not even its name
                return item_id
            while folder is not None:
                names.append(folder.name)
                folder = parents.get(folder.parent_id)
            return "/".join(reversed(names))

        items = []
        datasets = h5["datasets"]
        error = None
        for item_id in datasets:
            try:
                item, problem = _read_item(str(item_id), datasets[item_id])
            except Exception as exc:  # noqa: BLE001 - noted, or raised again
                error = error or exc
                failed(item_path(item_id), exc)
                continue
            items.append(item)
            if problem is not None:
                failed(f"{item_path(item_id)} (its original)", problem)
        if error is not None and not items:
            raise error
        if unread is not None:
            _stand_in_folders(folders, items, unread)
        current_folder_id = _attr_text(
            h5.attrs.get("current_folder_id", ROOT_FOLDER_ID)
        )
        try:
            metadata = _read_json(h5, "metadata") if "metadata" in h5 else {}
        except Exception as exc:  # noqa: BLE001 - noted, or raised again
            failed("window layout, spaces and settings", exc)
            metadata = {}
        notebooks = []
        notebooks_group = h5.get("Notebooks")
        if isinstance(notebooks_group, h5py.Group):
            for notebook_id, group in notebooks_group.items():
                try:
                    notebooks.append(_read_notebook(str(notebook_id), group))
                except Exception as exc:  # noqa: BLE001 - noted, or raised again
                    failed("a notebook", exc)
    # (An older athina may have changed or removed a notebook since.)
    in_markdown = metadata.pop(NOTEBOOKS_IN_MARKDOWN_METADATA_KEY, None)
    for notebook in notebooks:
        notebook.markdown = isinstance(in_markdown, (list, tuple)) and notebook.notebook_id in in_markdown
    pictures = metadata.pop(NOTEBOOK_PICTURES_METADATA_KEY, None)
    for notebook in notebooks if isinstance(pictures, dict) else ():
        notebook.pictures = pictures_from_text(pictures.get(notebook.notebook_id))
    experiment = Experiment.from_records(
        folders,
        items,
        current_folder_id=current_folder_id,
        metadata=metadata,
        notebooks=notebooks,
    )
    # Of a dataset that could not be read, or one that athina until 1.51
    # copied here without it.
    experiment.release_lone_backups()
    return experiment
