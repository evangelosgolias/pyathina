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

from pyathina.io import _is_numeric_image_dataset, choose_h5_dataset, h5_text, h5_units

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


def _nexus_signal(h5: h5py.File) -> tuple[str | None, list[str]]:
    """The first NXdata group's signal with images, and the paths of its
    axes, one per dimension ("" where the group names none)."""
    found: list[tuple[str, list[str]]] = []

    def visit(name, obj):
        if not isinstance(obj, h5py.Group):
            return
        if h5_text(obj.attrs.get("NX_class", "")) != "NXdata":
            return
        signal = obj.attrs.get("signal")
        # Not a counter's or a spectrum's group, which may come first.
        if signal is None or not _is_numeric_image_dataset(obj.get(h5_text(signal))):
            return
        axes = obj.attrs.get("axes", [])
        axes_list = (
            [h5_text(axis) for axis in axes]
            if isinstance(axes, (list, tuple, np.ndarray))
            else [h5_text(axes)]
        )
        found.append(
            (
                f"{obj.name.rstrip('/')}/{h5_text(signal)}",
                [
                    f"{obj.name.rstrip('/')}/{axis}"
                    if axis and axis != "." and axis in obj
                    else ""  # keeps the others at their dimensions
                    for axis in axes_list
                ],
            )
        )

    h5.visititems(visit)
    return found[0] if found else (None, [])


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


def _last_name(dataset: h5py.Dataset) -> str:
    return dataset.name.rsplit("/", 1)[-1].casefold()


def _partly_named(name: str, axis: str, names: set[str], shared: bool) -> bool:
    """Whether ``name`` holds a hint for ``axis`` ("motor_x", "samy"). With
    another axis as long (``shared``), one letter says little ("intensity"
    holds a y): it stands on its own then, or the file has the twin ("samx"
    beside "samy")."""
    twin = name.translate(str.maketrans("xy", "yx"))
    return any(
        hint in name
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
    """
    source = Path(path)
    with h5py.File(source, "r") as h5:
        data_path, nexus_axes = _nexus_signal(h5)
        if data_path is None:
            try:
                data_path = choose_h5_dataset(source)
            except ValueError:
                data_path = ""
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
        for axis, axis_path in zip(order, nexus_axes):
            if axis_path and axis_path in h5 and h5[axis_path].size == dims.get(axis):
                dataset = h5[axis_path]
                # Not dataset.name: a linked one may be in another file.
                axes[axis] = {
                    "path": axis_path,
                    "label": axis_path.rsplit("/", 1)[-1],
                    "units": h5_units(dataset),
                }
                used.update((axis_path, dataset.name))
        candidates = _numeric_1d(h5)
        parent = data_path.rsplit("/", 1)[0] if data_path else "/"
        open_dims = {axis: size for axis, size in dims.items() if not axes[axis]["path"]}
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
    }
