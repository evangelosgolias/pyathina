"""Guess an HDF5 import profile (data path, axes, metadata) from a file.

The guess is a starting point for the HDF import-profile dialog; the user
reviews and edits every field before saving the profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyathina.io import _is_numeric_image_dataset, choose_h5_dataset

# Dataset names that usually hold each axis (lower case, compared to the
# last path component).
AXIS_NAME_HINTS = {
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


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _text(value[()])
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(_text(item) for item in value)
    return str(value)


def _units(obj) -> str:
    for key in ("units", "unit", "Units"):
        if key in obj.attrs:
            return _text(obj.attrs[key]).strip()
    return ""


def _nexus_signal(h5: h5py.File) -> tuple[str | None, list[str]]:
    """The first NXdata group's signal with images, and the paths of its
    axes, one per dimension ("" where the group names none)."""
    found: list[tuple[str, list[str]]] = []

    def visit(name, obj):
        if not isinstance(obj, h5py.Group):
            return
        if _text(obj.attrs.get("NX_class", "")) != "NXdata":
            return
        signal = obj.attrs.get("signal")
        # Not a counter's or a spectrum's group, which may come first.
        if signal is None or not _is_numeric_image_dataset(obj.get(_text(signal))):
            return
        axes = obj.attrs.get("axes", [])
        axes_list = (
            [_text(axis) for axis in axes]
            if isinstance(axes, (list, tuple, np.ndarray))
            else [_text(axes)]
        )
        found.append(
            (
                f"{obj.name.rstrip('/')}/{_text(signal)}",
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


def _guess_axis(
    axis: str,
    size: int,
    candidates: list[h5py.Dataset],
    data_parent: str,
    used: set[str],
) -> h5py.Dataset | None:
    hints = AXIS_NAME_HINTS[axis]

    def score(dataset: h5py.Dataset) -> tuple[int, int, int]:
        name = dataset.name.rsplit("/", 1)[-1].casefold()
        hint_rank = hints.index(name) if name in hints else len(hints)
        partial = 0 if any(hint in name for hint in hints[:3]) else 1
        near = 0 if dataset.name.startswith(data_parent) else 1
        return (hint_rank if hint_rank < len(hints) else len(hints) + partial, near, len(dataset.name))

    matching = [
        dataset
        for dataset in candidates
        if dataset.size == size and dataset.name not in used
    ]
    if not matching:
        return None
    best = min(matching, key=score)
    best_name = best.name.rsplit("/", 1)[-1].casefold()
    # Without a name hint, only accept a unique size match.
    if best_name not in hints and not any(hint in best_name for hint in hints[:3]):
        if len(matching) != 1:
            return None
    return best


def guess_import_profile(path: str | Path) -> dict[str, Any]:
    """Return a profile dict guessed from one HDF5 file.

    Keys: ``name``, ``data_path``, ``data_shape``, ``axes`` (z/y/x with
    ``path``, ``label``, ``units``) and ``metadata`` (every scalar or short
    string dataset, with ``path``, ``label`` and ``units``).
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
        dims = {}
        if len(shape) == 3:
            dims = {"z": shape[0], "y": shape[1], "x": shape[2]}
        elif len(shape) == 2:
            dims = {"y": shape[0], "x": shape[1]}

        axes = {
            axis: {"path": "", "label": "", "units": ""}
            for axis in ("z", "y", "x")
        }
        used: set[str] = {data_path} if data_path else set()
        # NeXus lists axes in data-dimension order.
        order = ["z", "y", "x"][-len(shape):] if shape else []
        for axis, axis_path in zip(order, nexus_axes):
            if axis_path and axis_path in h5 and h5[axis_path].size == dims.get(axis):
                dataset = h5[axis_path]
                # Not dataset.name: a linked one may be in another file.
                axes[axis] = {
                    "path": axis_path,
                    "label": axis_path.rsplit("/", 1)[-1],
                    "units": _units(dataset),
                }
                used.update((axis_path, dataset.name))
        candidates = _numeric_1d(h5)
        parent = data_path.rsplit("/", 1)[0] if data_path else "/"
        for axis in ("z", "y", "x"):
            if axes[axis]["path"] or axis not in dims:
                continue
            dataset = _guess_axis(axis, dims[axis], candidates, parent, used)
            if dataset is None:
                continue
            axes[axis] = {
                "path": dataset.name,
                "label": dataset.name.rsplit("/", 1)[-1],
                "units": _units(dataset),
            }
            used.add(dataset.name)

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
                    "units": _units(obj),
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
