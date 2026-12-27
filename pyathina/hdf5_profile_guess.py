"""Guess an HDF5 import profile (data path, axes, metadata) from a file.

The guess is a starting point for the HDF import-profile dialog; the user
reviews and edits every field before saving the profile.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyathina.hdf5_reading import h5_get, h5_units
from pyathina.io import choose_h5_dataset
from pyathina.nexus_reading import Contents, scaled

# Dataset names that usually hold each axis (lower case, compared to the
# last path component).
AXIS_NAME_HINTS = {
    "t": ("t", "time", "chunk", "chunks"),
    "z": (
        "energy",
        "photon_energy",
        "hv",
        "e",
        "z",
        "angle",
        "angles",
        "rotation",
        "polarization",
        "time",
        "temperature",
        "field",
        "frame",
        "frames",
        "index",
    ),
    "y": ("y", "y_axis", "ypos", "y_position", "sample_y", "row", "rows"),
    "x": ("x", "x_axis", "xpos", "x_position", "sample_x", "col", "column", "columns"),
}


def _numeric_1d(h5: h5py.File) -> list[h5py.Dataset]:
    datasets: list[h5py.Dataset] = []

    def visit(_name, obj):
        if (
            isinstance(obj, h5py.Dataset)
            and obj.ndim == 1
            and obj.size > 1
            and np.issubdtype(obj.dtype, np.number)
        ):
            datasets.append(obj)

    h5.visititems(visit)
    return datasets


def _left_empty(h5: h5py.File, path: str, size: int | None, axis: str) -> str:
    """Why a profile cannot give the axis that a NeXus file names; "" when it can."""
    field = h5_get(h5, path)
    if not isinstance(field, h5py.Dataset):
        return f"{path} is not in the file"
    if field.size != size:
        return f"{path} holds {field.size} values, the data {size} along {axis}"
    return f"{path} has an offset or a factor in the file, which a profile does not apply" if _is_scaled(h5, path) else ""


def _is_scaled(h5: h5py.File, path: str) -> bool:
    group, _slash, name = path.rpartition("/")
    values = np.array([1.0, 2.0])
    return not np.array_equal(scaled(h5_get(h5, group or "/"), name, values), values)


def _last_name(dataset: h5py.Dataset) -> str:
    return dataset.name.rsplit("/", 1)[-1].casefold()


def _partly_named(name: str, axis: str, names: set[str], shared: bool) -> bool:
    """Whether ``name`` holds a hint for ``axis`` ("motor_x", "samy"). With
    another axis as long (``shared``), one letter says little ("intensity"
    holds a y): it stands on its own then, or the file has the twin ("samx"
    beside "samy"). (xpos and y_axis begin a word: not "exposure", "energy_axis".)"""
    twin = name.translate(str.maketrans("xy", "yx"))
    return any(
        re.search(rf"(?<![a-z]){hint}" if len(hint) > 1 and axis in "yx" else hint, name)
        and (
            len(hint) > 1
            or not shared
            or hint in re.split(r"[^a-z]+", name)
            or hint in "xy" and twin != name and twin in names
        )
        for hint in AXIS_NAME_HINTS[axis][:3]
    )


def _guess_axes(
    dims: dict[str, int],
    candidates: list[h5py.Dataset],
    data_parent: str,
    used: set[str],
) -> dict[str, h5py.Dataset]:
    """A dataset for each axis of ``dims`` (its size), as far as names and
    sizes tell. The names are looked at for all axes first: of square images
    the list "x" went to y, whose size it has too."""
    found: dict[str, h5py.Dataset] = {}
    names = {_last_name(dataset) for dataset in candidates}

    def fitting(axis: str) -> list[h5py.Dataset]:
        return [
            dataset
            for dataset in candidates
            if dataset.size == dims[axis] and dataset.name not in used
        ]

    def order(dataset: h5py.Dataset) -> tuple[int, int]:
        return (0 if dataset.name.startswith(data_parent) else 1, len(dataset.name))

    def take(axis: str, dataset: h5py.Dataset) -> None:
        found[axis] = dataset
        used.add(dataset.name)

    for axis in dims:
        hints = AXIS_NAME_HINTS[axis]
        named = [dataset for dataset in fitting(axis) if _last_name(dataset) in hints]
        if named:
            take(axis, min(named, key=lambda dataset: (hints.index(_last_name(dataset)), *order(dataset))))
    for axis in dims:
        shared = list(dims.values()).count(dims[axis]) > 1
        named = [
            dataset for dataset in fitting(axis)
            if axis not in found and _partly_named(_last_name(dataset), axis, names, shared)
        ]
        if named:
            take(axis, min(named, key=order))

    def names_another(name: str, axis: str) -> bool:
        return any(
            name in AXIS_NAME_HINTS[other] or _partly_named(name, other, names, True)
            for other in ("y", "x")
            if other != axis
        )

    # Without a name hint, only the one list that fits, and one axis alone.
    left = [axis for axis in dims if axis not in found]
    for axis in left:
        matching = fitting(axis)
        if (
            len(matching) == 1
            and [dims[other] for other in left].count(dims[axis]) == 1
            and not names_another(_last_name(matching[0]), axis)
        ):
            take(axis, matching[0])
    return found


def guess_import_profile(path: str | Path) -> dict[str, Any]:
    """Return a profile dict guessed from one HDF5 file.

    Keys: ``name``, ``data_path``, ``data_shape``, ``axes`` (z/y/x, and t of
    4D data, with ``path``, ``label``, ``units``) and ``metadata`` (every
    scalar or short string dataset, with ``path``, ``label`` and ``units``).
    ``left_empty``: of an axis that a NeXus file names, why no other list is
    taken for it (a ring current was, for the energies); of ``data``, what a
    profile does not do with the values.
    """
    source = Path(path)
    with h5py.File(source, "r") as h5:
        try:
            data_path = choose_h5_dataset(source)
        except ValueError:
            data_path = ""
        contents = Contents(h5)
        signal = contents.signals.get(data_path)
        nexus_axes = [
            f"{signal.group}/{name}" if name else "" for name in contents.axis_fields(signal)
        ] if signal else []
        shape: tuple[int, ...] = ()
        if data_path and data_path in h5:
            shape = tuple(int(size) for size in h5[data_path].shape)
        # Axes are listed in data-dimension order, by NeXus too.
        order = ["t", "z", "y", "x"][-len(shape):] if 2 <= len(shape) <= 4 else []
        dims = dict(zip(order, shape))

        axes = {
            axis: {"path": "", "label": "", "units": ""}
            for axis in (*(("t",) if len(shape) == 4 else ()), "z", "y", "x")
        }
        used: set[str] = {data_path} if data_path else set()
        left_empty: dict[str, str] = {}
        if signal and _is_scaled(h5, data_path):
            left_empty["data"] = "a profile reads the values as they are stored, without the offset and the factor in the file"
        for axis, axis_path in zip(order, nexus_axes):
            if not axis_path:
                continue
            dataset = h5_get(h5, axis_path)
            if why := _left_empty(h5, axis_path, dims.get(axis), axis):
                left_empty[axis] = why
                used.update((axis_path, *([dataset.name] if dataset is not None else [])))
            else:
                # Not dataset.name: a linked one may be in another file.
                axes[axis] = {
                    "path": axis_path,
                    "label": axis_path.rsplit("/", 1)[-1],
                    "units": h5_units(dataset),
                }
                used.update((axis_path, dataset.name))
        candidates = _numeric_1d(h5)
        parent = data_path.rsplit("/", 1)[0] if data_path else "/"
        open_dims = {axis: size for axis, size in dims.items() if not axes[axis]["path"] and axis not in left_empty}
        for axis, dataset in _guess_axes(open_dims, candidates, parent, used).items():
            axes[axis] = {
                "path": dataset.name,
                "label": dataset.name.rsplit("/", 1)[-1],
                "units": h5_units(dataset),
            }

        metadata: list[dict[str, str]] = []

        def collect(_name, obj):
            if not isinstance(obj, h5py.Dataset) or obj.name in used:
                return
            is_scalar = obj.ndim == 0
            is_short_text = (
                obj.dtype.kind in {"S", "O", "U"}
                and obj.size <= 4
            )
            if not (is_scalar or is_short_text):
                return
            if obj.dtype.kind == "V" and not obj.dtype.names:
                return
            metadata.append(
                {
                    "path": obj.name,
                    "label": obj.name.rsplit("/", 1)[-1],
                    "units": h5_units(obj),
                }
            )

        h5.visititems(collect)

    return {
        "name": source.stem,
        "data_path": data_path or "",
        "data_shape": list(shape),
        "axes": axes,
        "metadata": metadata,
        "left_empty": left_empty,
    }
