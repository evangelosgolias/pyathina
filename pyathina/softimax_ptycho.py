"""Raw SoftiMAX ptychography scans (NXstxm): a transmission map.

The beamline writes one main file per scan, ``ptycho_<nr>.hdf5``, with the
NXstxm definition: the measured sample positions of each scan point
(``counter0/sample_x_path`` and ``sample_y_path``, µm), the photon energy and
the Eiger detector frames, which stay in ``ptycho_<nr>_eiger.hdf5`` and are
reached through an external link (``eiger/data``, one frame per point).

athina opens such a file as a transmission map: the total counts of each frame
(pixels at the detector type's largest value, which marks invalid pixels, are
left out) at the point's measured position, interpolated linearly onto a
regular grid. The grid's pixel is the mean spacing of the points,
√(area of the scanned region / number of points); pixels outside the scanned
region are NaN. A point without a position, a valid pixel or its whole frame
is left out. The positions and counts of the points themselves are kept in
the metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyathina.formatting import in_units, no_unit
from pyathina.hdf5_reading import files_not_there, h5_list, h5_units, h5_written
from pyathina.nexus_reading import athina_unit

# Frames summed at a time: bounds the memory a large scan needs.
_FRAMES_PER_BLOCK = 32


def _text(value: Any) -> str:
    if isinstance(value, np.ndarray):
        value = value.ravel()[0] if value.size else ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return str(value)


def _entry_name(h5: h5py.File) -> str | None:
    """The NXstxm entry of a SoftiMAX ptychography scan, or None."""
    for name, entry in h5.items():
        if not isinstance(entry, h5py.Group) or "definition" not in entry:
            continue
        try:
            definition = _text(entry["definition"][()])
        except Exception:  # noqa: BLE001 - anything unreadable is not ours
            continue
        if definition.strip().casefold() != "nxstxm":
            continue
        frames = entry.get("eiger/data", getlink=True)
        if frames is None:
            continue
        if "counter0/sample_x_path" in entry and "counter0/sample_y_path" in entry:
            return name
    return None


def is_softimax_ptycho_file(path: str | Path) -> bool:
    """Whether ``path`` is a raw SoftiMAX ptychography scan (NXstxm with
    Eiger frames and measured positions)."""
    try:
        with h5py.File(path, "r") as h5:
            return _entry_name(h5) is not None
    except (OSError, ValueError, KeyError, RuntimeError):  # of a damaged file too
        return False


@dataclass
class PtychoTransmission:
    x: np.ndarray
    y: np.ndarray
    counts: np.ndarray
    energy_eV: float | None
    count_time_s: float | None
    eiger_file: str
    entry: str
    # Which points have no counts (NaN) or no position, and why; units not known.
    left_out: str = ""


def _in_unit(values, node: h5py.Dataset, wanted: str, notes: list[str]):
    """``values`` of ``node`` in ``wanted``, from the unit the file names."""
    unit = athina_unit(h5_units(node))
    converted = values if no_unit(unit) else in_units(values, unit, wanted)
    if converted is not None:
        return converted
    notes.append(f"{node.name.rsplit('/', 1)[-1]} is in {unit}: taken as {wanted}")
    return values


def _first_float(group: h5py.Group, name: str, unit: str, notes: list[str]) -> float | None:
    if name not in group:
        return None
    try:
        values, there = h5_list(group[name], np.float64)
    except (TypeError, ValueError):
        return None
    finite = values[there & np.isfinite(values)]
    return float(_in_unit(finite[0], group[name], unit, notes)) if finite.size else None


def _positions(entry: h5py.Group, axis: str, notes: list[str]) -> np.ndarray:
    """The measured positions along ``axis`` in µm, NaN where none was written."""
    node = entry[f"counter0/sample_{axis}_path"]
    values, there = h5_list(node, np.float64)
    return _in_unit(np.where(there, values, np.nan), node, "µm", notes)


def read_ptycho_transmission(path: str | Path) -> PtychoTransmission:
    """The measured position and total frame counts of every scan point."""
    path = Path(path)
    with h5py.File(path, "r") as h5:
        entry_name = _entry_name(h5)
        if entry_name is None:
            raise ValueError(f"{path.name} is not a SoftiMAX ptychography scan.")
        entry = h5[entry_name]
        link = entry.get("eiger/data", getlink=True)
        eiger_file = link.filename if isinstance(link, h5py.ExternalLink) else path.name
        try:
            frames = entry["eiger/data"]
        except KeyError:
            where = f"The detector frames of {path.name} are in {eiger_file}, "
            if (path.parent / eiger_file).is_file():
                raise ValueError(
                    f"{where}which cannot be read: it is not whole (its copy "
                    "stopped, say), or the scan still runs and writes it."
                ) from None
            raise ValueError(
                f"{where}which is not beside it. Put both files in the same folder."
            ) from None
        if not isinstance(frames, h5py.Dataset) or frames.ndim != 3:
            raise ValueError(f"{path.name}: the Eiger frames are not a stack of images.")
        notes: list[str] = []
        x, y = (_positions(entry, axis, notes) for axis in "xy")
        count = int(frames.shape[0])
        if x.size != count or y.size != count:
            raise ValueError(
                f"{path.name} has {count} frames but {x.size} x and {y.size} y "
                "positions."
            )
        invalid = (
            np.iinfo(frames.dtype).max if np.issubdtype(frames.dtype, np.unsignedinteger) else None
        )
        written = h5_written(frames)  # a scan that still runs, or was stopped
        if written is not None and written.never.all():
            raise ValueError(f"{path.name}: none of its {count} detector frames was written.")
        counts = np.empty(count, dtype=np.float64)
        for start in range(0, count, _FRAMES_PER_BLOCK):
            block = frames[start:start + _FRAMES_PER_BLOCK]
            total = counts[start:start + block.shape[0]]
            if invalid is None:
                block.sum(axis=(1, 2), dtype=np.float64, out=total)
                continue
            bad = block == invalid
            np.where(bad, 0, block).sum(axis=(1, 2), dtype=np.float64, out=total)
            total[bad.all(axis=(1, 2))] = np.nan

        def leave_out(points: np.ndarray, why: str) -> None:
            if points.any():
                notes.append(f"{np.count_nonzero(points)} of {count} {why}")

        empty = np.isnan(counts)
        if written is not None:
            counts[~written.whole] = np.nan  # (HDF5 gives zero counts, or the like)
            if never := np.count_nonzero(written.never):
                notes.append(f"{count - never} of {count} frames are in the file (the others were never written)")
            leave_out(written.some & written.gaps, "frames are left out: only a part of them was written")
            if written.files:
                leave_out(written.gone, f"frames are left out: {files_not_there(written.files)}")
            empty &= written.whole
        leave_out(empty, "frames are left out: they have no valid pixel")
        leave_out(~(np.isfinite(x) & np.isfinite(y)) & np.isfinite(counts), "points are left out: they have no position")
        counter = entry["counter0"]
        energy = _first_float(counter, "energy", "eV", notes)
        if energy is None and "instrument/monochromator" in entry:
            energy = _first_float(entry["instrument/monochromator"], "energy", "eV", notes)
        count_time = _first_float(counter, "count_time", "s", notes)
        return PtychoTransmission(
            x=x,
            y=y,
            counts=counts,
            energy_eV=energy,
            count_time_s=count_time,
            eiger_file=str(eiger_file),
            entry=entry_name,
            left_out="; ".join(notes),
        )


def grid_points(
    x: np.ndarray, y: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``values`` at the points (x, y), interpolated linearly onto a regular
    grid with the points' mean spacing; NaN outside the scanned region. Of
    points at exactly one position (measured twice, or a position reading that
    stood still) the mean counts: the interpolation takes one of them.
    Returns the grid's x and y (ascending) and the image (rows along y)."""
    from scipy.interpolate import griddata
    from scipy.spatial import ConvexHull, QhullError

    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    x, y, values = x[finite], y[finite], values[finite]
    if x.size < 3:
        raise ValueError("A map needs at least three scan points.")
    points, place = np.unique(np.column_stack([x, y]), axis=0, return_inverse=True)
    if len(points) < x.size:
        place = place.reshape(-1)
        values = np.bincount(place, weights=values) / np.bincount(place)
        x, y = points.T
    else:
        points = np.column_stack([x, y])
    if x.size < 3:
        raise ValueError("A map needs at least three scan points at different positions.")
    try:
        area = float(ConvexHull(points).volume)  # in 2D, volume is the area
    except QhullError:
        raise ValueError("The scan points lie on a line: they do not make a map.") from None
    step = np.sqrt(area / x.size)
    x_grid = x.min() + step * np.arange(int(np.floor((x.max() - x.min()) / step)) + 1)
    y_grid = y.min() + step * np.arange(int(np.floor((y.max() - y.min()) / step)) + 1)
    grid_x, grid_y = np.meshgrid(x_grid, y_grid)
    image = griddata(points, values, (grid_x, grid_y), method="linear")
    return x_grid, y_grid, np.asarray(image, dtype=np.float64)
