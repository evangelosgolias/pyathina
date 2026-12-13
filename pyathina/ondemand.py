"""Large 4D datasets read on demand instead of loaded into memory.

A 4D dataset of at least :func:`on_demand_threshold` bytes (1 GiB by
default) is copied, one chunk at a time and converted to float32, into a
private temporary file on the local disk, which is memory-mapped read-only:
the operating system reads the parts in use (the chunk on screen, the chunk
a tool works on) and drops them again when memory runs short. The file is
deleted when the data are no longer used.

The source file itself is never mapped: a file on a network or cloud drive
that changed or disconnected while mapped would crash the program (SIGBUS).

The values are read-only. Processing in athina builds new arrays, so
results live in memory as usual; copies made for originals, backups and
autosave share read-only values instead of duplicating them
(:meth:`pyathina.models.ImageStack.owned_copy`).

Environment variables (mainly for tests): ``PYATHINA_ON_DEMAND_BYTES`` sets
the threshold, ``PYATHINA_TEMP_DIR`` the folder for converted copies.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import time
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

ON_DEMAND_BYTES = 1 << 30
_PREFIX, _SUFFIX = "pyathina-4d-", ".bin"

_pending_removal: set[str] = set()


def on_demand_threshold() -> int:
    """Size (bytes, as float32) from which 4D data are read on demand."""
    value = os.environ.get("PYATHINA_ON_DEMAND_BYTES", "").strip()
    if value:
        try:
            return max(0, int(float(value)))
        except ValueError:
            pass
    return ON_DEMAND_BYTES


def wants_on_demand(shape: Sequence[int], dtype=np.float32) -> bool:
    """Whether a dataset of this shape is read on demand (4D and large)."""
    shape = tuple(int(size) for size in shape)
    if len(shape) != 4:
        return False
    nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    return nbytes >= on_demand_threshold()


def is_on_demand(values) -> bool:
    """Whether an array's values come from a memory-mapped file."""
    array = values
    while isinstance(array, np.ndarray):
        if isinstance(array, np.memmap):
            return True
        array = array.base
    return False


def map_file(path: str | Path, dtype, shape: Sequence[int], offset: int = 0) -> np.ndarray:
    """Map ``shape`` values of ``dtype`` at ``offset`` in a file, read-only."""
    return np.memmap(
        str(path),
        mode="r",
        dtype=np.dtype(dtype),
        shape=tuple(int(size) for size in shape),
        offset=int(offset),
    )


def fill_temporary(
    shape: Sequence[int],
    read_chunk: Callable[[int], np.ndarray],
    *,
    dtype=np.float32,
) -> np.ndarray:
    """Write ``read_chunk(i)`` for every chunk into a temporary file and
    return it mapped read-only; the file is deleted once unused.

    Only one chunk is in memory at a time. The file is written with plain
    writes (a full disk is an error message, not a crash) and mapped only
    when complete.
    """
    shape = tuple(int(size) for size in shape)
    dtype = np.dtype(dtype)
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    directory = os.environ.get("PYATHINA_TEMP_DIR") or tempfile.gettempdir()
    free = shutil.disk_usage(directory).free
    if free < nbytes + (256 << 20):
        raise OSError(
            f"Reading this large dataset on demand needs {nbytes / 1e9:.1f} GB "
            f"of free disk space in {directory}; {free / 1e9:.1f} GB is free."
        )
    handle = tempfile.NamedTemporaryFile(
        prefix=_PREFIX, suffix=_SUFFIX, dir=directory, delete=False
    )
    path = handle.name
    try:
        with handle:
            for index in range(shape[0]):
                block = np.ascontiguousarray(read_chunk(index), dtype=dtype)
                if block.shape != shape[1:]:
                    raise ValueError(
                        f"Chunk {index} has shape {block.shape}, expected {shape[1:]}."
                    )
                handle.write(block.tobytes())
        reader = map_file(path, dtype, shape)
    except BaseException:
        _remove(path)
        raise
    _delete_when_unused(reader, path)
    return reader


def _delete_when_unused(array: np.memmap, path: str) -> None:
    """POSIX keeps a mapped file readable after it is deleted, so delete it
    now; elsewhere delete it with its mapping, or at exit."""
    try:
        os.unlink(path)
        return
    except OSError:
        pass
    _pending_removal.add(path)
    mapping = getattr(array, "_mmap", None)
    if mapping is not None:
        try:
            weakref.finalize(mapping, _remove, path)
        except TypeError:
            pass


def _remove(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        return
    _pending_removal.discard(path)


def remove_left_behind(older_than: float = 86400.0) -> int:
    """Delete the temporary files of an athina that crashed, over a gigabyte
    each; returns how many. For Windows, where they are deleted only when
    athina quits: called as athina starts. One that another athina uses
    cannot be deleted there; only those older than a day are tried."""
    directory = Path(os.environ.get("PYATHINA_TEMP_DIR") or tempfile.gettempdir())
    removed = 0
    for path in directory.glob(f"{_PREFIX}*{_SUFFIX}"):
        try:
            if time.time() - path.stat().st_mtime > older_than:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


@atexit.register
def _remove_pending() -> None:
    for path in list(_pending_removal):
        _remove(path)
