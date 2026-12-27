"""Parallel gzip for large HDF5 datasets.

HDF5 compresses and decompresses chunk by chunk on one thread, which made
saving and opening experiments slow. Here the chunks are shuffled and
deflated exactly as the HDF5 filters do, but in a thread pool (zlib releases
the GIL), and handed to HDF5 already compressed; reading inflates them in
parallel too. The files are ordinary gzip + shuffle datasets that any HDF5
tool reads.
"""

from __future__ import annotations

import itertools
import math
import os
import zlib
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

GZIP_LEVEL = 1
# Smaller arrays are left to HDF5 itself (threads would not pay off).
PARALLEL_MIN_BYTES = 4 * 1024 * 1024
CHUNK_TARGET_BYTES = 4 * 1024 * 1024
WORKERS = max(1, min(8, os.cpu_count() or 1))


def chunk_shape(shape: tuple, itemsize: int, target: int = CHUNK_TARGET_BYTES) -> tuple:
    """Chunks of about ``target`` bytes: whole trailing axes (e.g. one image
    layer, or a band of rows of a very large layer)."""
    chunks = [max(1, int(n)) for n in shape]
    for axis in range(len(chunks)):
        rest = itemsize * int(np.prod(chunks[axis + 1 :], dtype=np.int64))
        if rest * chunks[axis] <= target:
            break
        chunks[axis] = max(1, min(chunks[axis], target // max(rest, 1)))
        if chunks[axis] > 1:
            break
    return tuple(chunks)


def _numeric(dtype: np.dtype) -> bool:
    return dtype.kind in "biufc"


def _shuffle_deflate(block: np.ndarray) -> bytes:
    """One chunk through HDF5's shuffle and deflate filters."""
    block = np.ascontiguousarray(block)
    raw = block.reshape(-1).view(np.uint8)
    itemsize = block.dtype.itemsize
    if itemsize > 1:
        # Shuffle: all first bytes of the values, then all second bytes, ...
        raw = np.ascontiguousarray(raw.reshape(-1, itemsize).T).reshape(-1)
    return zlib.compress(raw, GZIP_LEVEL)


def write_compressed(
    group: h5py.Group,
    name: str,
    array: np.ndarray,
    *,
    progress: Callable[[int], None] | None = None,
    check: Callable[[], None] | None = None,
) -> h5py.Dataset:
    """``group.create_dataset(name, data=array, compression="gzip",
    compression_opts=1, shuffle=True)``, compressed in parallel when large.

    ``progress(nbytes)`` reports the data written; ``check()`` may raise to
    cancel.
    """
    array = np.asarray(array)
    if (
        WORKERS < 2
        or array.nbytes < PARALLEL_MIN_BYTES
        or not _numeric(array.dtype)
    ):
        dataset = group.create_dataset(
            name,
            data=array,
            compression="gzip",
            compression_opts=GZIP_LEVEL,
            shuffle=True,
        )
        if progress is not None:
            progress(array.nbytes)
        return dataset

    data = np.ascontiguousarray(array)
    chunks = chunk_shape(data.shape, data.dtype.itemsize)
    dataset = group.create_dataset(
        name,
        shape=data.shape,
        dtype=data.dtype,
        chunks=chunks,
        compression="gzip",
        compression_opts=GZIP_LEVEL,
        shuffle=True,
    )

    def compress(offset: tuple) -> tuple[tuple, bytes, int]:
        block = data[tuple(slice(o, o + c) for o, c in zip(offset, chunks))]
        nbytes = block.nbytes
        if block.shape != chunks:  # edge chunk: HDF5 stores whole chunks
            padded = np.zeros(chunks, dtype=data.dtype)
            padded[tuple(slice(0, n) for n in block.shape)] = block
            block = padded
        return offset, _shuffle_deflate(block), nbytes

    def store(future) -> None:
        offset, blob, nbytes = future.result()
        dataset.id.write_direct_chunk(offset, blob)
        if progress is not None:
            progress(nbytes)
        if check is not None:
            check()

    offsets = itertools.product(
        *(range(0, size, step) for size, step in zip(data.shape, chunks))
    )
    with ThreadPoolExecutor(WORKERS, thread_name_prefix="pyathina-gzip") as pool:
        pending: deque = deque()
        for offset in offsets:
            pending.append(pool.submit(compress, offset))
            if len(pending) >= 2 * WORKERS:  # bounded memory
                store(pending.popleft())
        while pending:
            store(pending.popleft())
    return dataset


def compressed_nbytes(array: np.ndarray) -> int:
    """The bytes :func:`write_compressed` makes of ``array``; of a small one,
    which HDF5 cuts into other chunks, up to an eighth too few. Takes about
    as long as writing it."""
    array = np.asarray(array)
    if not array.size or not _numeric(array.dtype):
        return int(array.nbytes)
    if array.nbytes < PARALLEL_MIN_BYTES:
        return len(_shuffle_deflate(array))
    chunks = chunk_shape(array.shape, array.dtype.itemsize)
    blocks = (
        array[tuple(slice(o, o + c) for o, c in zip(offset, chunks))]
        for offset in itertools.product(
            *(range(0, size, step) for size, step in zip(array.shape, chunks))
        )
    )
    with ThreadPoolExecutor(WORKERS, thread_name_prefix="pyathina-gzip") as pool:
        return sum(pool.map(lambda block: len(_shuffle_deflate(block)), blocks))


def _filters(dataset: h5py.Dataset) -> list[int]:
    plist = dataset.id.get_create_plist()
    return [plist.get_filter(index)[0] for index in range(plist.get_nfilters())]


def _parallel_filters(dataset: h5py.Dataset) -> list[int] | None:
    """The filter pipeline when this dataset can be inflated in parallel."""
    if (
        WORKERS < 2
        or dataset.chunks is None
        or not _numeric(dataset.dtype)
        or dataset.size * dataset.dtype.itemsize < PARALLEL_MIN_BYTES
    ):
        return None
    filters = _filters(dataset)
    if h5py.h5z.FILTER_DEFLATE not in filters or any(
        code not in (h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE)
        for code in filters
    ):
        return None
    expected = int(
        np.prod(
            [-(-size // step) for size, step in zip(dataset.shape, dataset.chunks)],
            dtype=np.int64,
        )
    )
    try:
        if dataset.id.get_num_chunks() != expected:
            return None  # unwritten chunks: let HDF5 fill them
    except (AttributeError, RuntimeError):
        return None
    return filters


def unwritten_images(dataset: h5py.Dataset, image_axes: int = 2) -> np.ndarray | None:
    """Which images of a stack (the axes before the last two), or with
    ``image_axes`` 0 which values of a list, were never written: a scan that
    was stopped, or still runs, in a file that has the room for all its
    images. They read as the fill value, mostly zero, and no error tells it.
    None when all were, or when it can not be told."""
    images = dataset.shape[: dataset.ndim - image_axes]
    try:
        if dataset.is_virtual or not dataset.size:
            return None
        if dataset.chunks is None:  # in one piece, made at the first write
            written = dataset.id.get_storage_size() > 0
            return None if written else np.ones(images, dtype=bool)
        steps = dataset.chunks[: len(images)]
        grid = [-(-size // step) for size, step in zip(dataset.shape, dataset.chunks)]
        if dataset.id.get_num_chunks() >= math.prod(grid):
            return None
        missing = np.ones(grid[: len(images)], dtype=bool)

        def stored(info) -> None:
            missing[tuple(at // step for at, step in zip(info.chunk_offset, steps))] = False

        if hasattr(dataset.id, "chunk_iter"):
            dataset.id.chunk_iter(stored)
        else:
            for index in range(dataset.id.get_num_chunks()):
                stored(dataset.id.get_chunk_info(index))
    except (AttributeError, RuntimeError):
        return None  # an older h5py, or a file that does not say
    for axis, (size, step) in enumerate(zip(images, steps)):
        missing = np.repeat(missing, step, axis=axis).take(np.arange(size), axis=axis)
    return missing if missing.any() else None


def _inflate(blob: bytes, mask: int, filters: list[int], dtype: np.dtype) -> np.ndarray:
    data = blob
    for position in reversed(range(len(filters))):
        if mask & (1 << position):
            continue  # this filter was skipped for the chunk
        if filters[position] == h5py.h5z.FILTER_DEFLATE:
            data = zlib.decompress(data)
        elif dtype.itemsize > 1:  # shuffle
            raw = np.frombuffer(data, dtype=np.uint8).reshape(dtype.itemsize, -1)
            data = np.ascontiguousarray(raw.T).reshape(-1)
    return np.frombuffer(data, dtype=dtype)


def read_array(dataset: h5py.Dataset, index: int | None = None) -> np.ndarray:
    """``dataset[()]``, or ``dataset[index]`` (one entry of the first axis,
    such as one chunk of 4D data), inflating large gzip datasets in
    parallel."""
    filters = _parallel_filters(dataset)
    if index is not None:
        index = int(index)
        if not 0 <= index < dataset.shape[0]:
            raise IndexError(
                f"Index {index} is outside 0..{dataset.shape[0] - 1}."
            )
    if filters is None:
        return np.asarray(dataset[()] if index is None else dataset[index])
    shape, chunks, dtype = dataset.shape, dataset.chunks, dataset.dtype
    if index is None:
        result = np.empty(shape, dtype=dtype)
        first_axis = range(0, shape[0], chunks[0])
    else:
        result = np.empty(shape[1:], dtype=dtype)
        first_axis = [index - index % chunks[0]]

    def place(offset: tuple, mask: int, blob: bytes) -> None:
        block = _inflate(blob, mask, filters, dtype).reshape(chunks)
        valid = [min(step, size - start) for step, size, start in zip(chunks, shape, offset)]
        if index is not None:
            block = block[index - offset[0]]
            offset, valid = offset[1:], valid[1:]
        result[tuple(slice(start, start + n) for start, n in zip(offset, valid))] = block[
            tuple(slice(0, n) for n in valid)
        ]

    offsets = itertools.product(
        first_axis,
        *(range(0, size, step) for size, step in zip(shape[1:], chunks[1:])),
    )
    with ThreadPoolExecutor(WORKERS, thread_name_prefix="pyathina-gunzip") as pool:
        pending: deque = deque()
        for offset in offsets:
            mask, blob = dataset.id.read_direct_chunk(offset)
            pending.append(pool.submit(place, offset, mask, blob))
            if len(pending) >= 4 * WORKERS:
                pending.popleft().result()
        while pending:
            pending.popleft().result()
    return result
