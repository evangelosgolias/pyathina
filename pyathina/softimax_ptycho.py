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
region are NaN. The positions and counts of the points themselves are kept in
the metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyathina.hdf5_parallel import unwritten_images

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
    frames_unwritten: int = 0  # their counts are NaN


def _first_float(group: h5py.Group, name: str) -> float | None:
    if name not in group:
        return None
    try:
        values = np.asarray(group[name][()], dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    finite = values[np.isfinite(values)]
    return float(finite[0]) if finite.size else None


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
        x = np.asarray(entry["counter0/sample_x_path"][()], dtype=np.float64).ravel()
        y = np.asarray(entry["counter0/sample_y_path"][()], dtype=np.float64).ravel()
        count = int(frames.shape[0])
        if x.size != count or y.size != count:
            raise ValueError(
                f"{path.name} has {count} frames but {x.size} x and {y.size} y "
                "positions."
            )
        invalid = (
            np.iinfo(frames.dtype).max if np.issubdtype(frames.dtype, np.unsignedinteger) else None
        )
        counts = np.empty(count, dtype=np.float64)
        for start in range(0, count, _FRAMES_PER_BLOCK):
            block = frames[start:start + _FRAMES_PER_BLOCK]
            if invalid is not None:
                block = np.where(block == invalid, 0, block)
            counts[start:start + block.shape[0]] = block.sum(
                axis=(1, 2), dtype=np.float64
            )
        unwritten = unwritten_images(frames)  # a scan that still runs, or was stopped
        if unwritten is not None:
            if unwritten.all():
                raise ValueError(f"{path.name}: none of its {count} detector frames was written.")
            counts[unwritten] = np.nan  # (they read as zero counts)
        counter = entry["counter0"]
        energy = _first_float(counter, "energy")
        if energy is None and "instrument/monochromator" in entry:
            energy = _first_float(entry["instrument/monochromator"], "energy")
        return PtychoTransmission(
            x=x,
            y=y,
            counts=counts,
            energy_eV=energy,
            count_time_s=_first_float(counter, "count_time"),
            eiger_file=str(eiger_file),
            entry=entry_name,
            frames_unwritten=0 if unwritten is None else int(unwritten.sum()),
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
