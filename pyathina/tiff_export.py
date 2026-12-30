from __future__ import annotations

import errno
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import tifffile

from pyathina import complex_data
from pyathina.experiment import ExperimentItem
from pyathina.file_checks import can_make
from pyathina.formatting import python_scalar
from pyathina.project_io import _keep_permissions


TIFF_EXPORT_VERSION = 1


def _metadata_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _metadata_value(python_scalar(value))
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
            str(key): _metadata_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_metadata_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _at_last(action: Callable[[], object]) -> None:
    """(Windows refuses to move or delete a file while anybody has it open, a
    virus scanner for a moment, say.)"""
    for attempt in range(6):
        try:
            action()
            return
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
        time.sleep(0.1)


def _put_in_place(beside: Path, target: Path) -> None:
    _at_last(lambda: os.replace(beside, target))


class _Place:
    """A file about to be replaced: ``beside`` is written, :meth:`put` gives it
    the place of ``target``, and :meth:`take_back` undoes that, also half
    done. What ``target`` held is whole in ``kept`` whenever that is there."""

    def __init__(self, destination: Path) -> None:
        self.destination = destination
        self.target = Path(os.path.realpath(destination))  # of a link, the file it leads to
        self.elsewhere: Path | None = None
        self.is_new = False
        if self.target.is_dir():
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(destination))
        if self.target.exists() and not os.access(self.target, os.W_OK):
            # Putting another file in its place would pass over its protection.
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(destination))
        # With its endings, by which programs tell the kind of a file.
        endings = "".join(self.target.suffixes[-2:])
        self.beside = self.target.with_name(f".{uuid4().hex[:8]}{endings}")
        self.kept = self.target.with_name(f".{uuid4().hex[:8]}{endings}")
        if self.target.exists() and not can_make(self.beside):
            # The new content goes into the old file, which stays whole until then.
            self.elsewhere = Path(tempfile.mkdtemp())
            self.beside, self.kept = self.elsewhere / self.beside.name, self.elsewhere / self.kept.name
            self.beside.touch()

    def put(self, *, keep: bool) -> None:
        """``keep``: it may have to be taken back."""
        if self.elsewhere is not None:
            half = self.elsewhere / "half"
            shutil.copyfile(self.target, half)
            os.replace(half, self.kept)
            shutil.copyfile(self.beside, self.target)
            return
        _keep_permissions(self.target, self.beside)
        there = self.target.exists()
        if keep and there:
            _put_in_place(self.target, self.kept)
        self.is_new = not there
        _put_in_place(self.beside, self.target)

    def take_back(self) -> None:
        if self.kept.exists():
            try:
                (_put_in_place if self.elsewhere is None else shutil.copyfile)(self.kept, self.target)
            except OSError as exc:  # a drive that is gone: the only good copy stays
                raise OSError(exc.errno, f"{exc.strerror}; what it held is in {self.kept}", str(self.target)) from exc
            self.kept.unlink(missing_ok=True)
        elif self.is_new and not self.beside.exists():
            _at_last(lambda: self.target.unlink(missing_ok=True))

    def clear(self) -> None:
        with suppress(OSError):  # its disk is gone: the error that is raised says so
            self.beside.unlink(missing_ok=True)
            if self.elsewhere is not None and not self.kept.exists():
                shutil.rmtree(self.elsewhere)


@contextmanager
def replaced_together(*destinations: Path) -> Iterator[list[Path]]:
    """Files to write beside ``destinations``, which take their places, in this
    order, when all are whole. When that fails (a full disk), all stay as they
    were: written straight over, an export was lost, and a new picture stood
    beside the metadata of the one before it."""
    places: list[_Place] = []
    try:
        for destination in destinations:
            places.append(_Place(destination))
        yield [place.beside for place in places]
        for place in places:
            place.put(keep=place is not places[-1])
    except BaseException as exc:
        for place in reversed(places):
            try:
                place.take_back()
            except OSError as lost:
                exc = lost
        if isinstance(exc, OSError) and exc.errno and exc.filename:
            # Of the file the user named, not of the hidden one beside it.
            hidden = {str(path): place.destination for place in places for path in (place.beside, place.kept, place.target)}
            if len(destinations) == 1:
                named = destinations[0]
            elif len(places) < len(destinations):
                named = destinations[len(places)]
            else:
                named = hidden.get(str(exc.filename))
            if named is not None:
                raise OSError(exc.errno, exc.strerror, str(named)) from exc
        raise
    else:
        for place in places:
            with suppress(OSError):
                _at_last(lambda: place.kept.unlink(missing_ok=True))
    finally:
        for place in places:
            place.clear()


@contextmanager
def replaced_when_whole(destination: Path) -> Iterator[Path]:
    """:func:`replaced_together` of one file."""
    with replaced_together(destination) as (beside,):
        yield beside


def export_image_item_tiff(
    item: ExperimentItem,
    path: str | Path,
    *,
    frame_index: int | None = None,
    dpi: int = 300,
    part: complex_data.ShownPart | None = None,
) -> Path:
    """The values of a dataset (or of one frame) as a TIFF file. TIFF holds
    real values: of complex values ``part`` is written (the part an image
    window shows), and the file's metadata says which."""
    if item.stack is None:
        raise ValueError("The selected dataset is not an image stack.")
    destination = Path(path).expanduser()
    # The whole dataset: all chunks of 4D data (axes TZYX). One frame comes
    # from the current chunk.
    stack = item.full_stack if frame_index is None else item.stack
    data_array = stack.data_array
    data = stack.data
    axes = "TZYX" if stack.is_4d else "ZYX"
    if frame_index is not None:
        index = max(0, min(int(frame_index), stack.n_images - 1))
        data = data[index]
        axes = "YX"
    data = np.asarray(data)
    attrs = dict(data_array.attrs)
    if complex_data.is_complex(data):
        if part is None:
            raise ValueError(
                "TIFF holds real values: give the part of the complex values to write."
            )
        data = part.values(data)
        attrs = part.attrs(attrs)
    metadata = {
        "axes": axes,
        # (a TIFF series drops axes of length one: one chunk, one layer)
        "pyathina_shape": [int(size) for size in data.shape],
        "pyathina_tiff_export": TIFF_EXPORT_VERSION,
        "exported_frame_index": (
            None if frame_index is None else int(frame_index)
        ),
        "exported_chunk_index": (
            int(item.current_chunk)
            if item.is_4d and frame_index is not None
            else None
        ),
        "resolution_dpi": int(dpi),
        "name": item.name,
        "kind": item.kind,
        "source_path": stack.source_path,
        "data_array_name": data_array.name,
        **(
            {"complex_part": part.record()}
            if part is not None and complex_data.is_complex(stack.data)
            else {}
        ),
        "attrs": _metadata_value(attrs),
        "coordinates": {
            axis: {
                "values": _metadata_value(
                    np.asarray(data_array.coords[axis].values)
                ),
                "attrs": _metadata_value(
                    dict(data_array.coords[axis].attrs)
                ),
            }
            for axis in stack.axes
        },
    }
    description = None
    if data.ndim > 2 and data.shape[-1] == 1:
        # Of an array it describes itself, tifffile drops a last axis of
        # length one: a stack of images one column wide became one image,
        # with a row for each layer.
        description = json.dumps({"shape": metadata["pyathina_shape"], **metadata})
        metadata = None
    with replaced_when_whole(destination) as beside:
        tifffile.imwrite(
            beside,
            data,
            photometric="minisblack",
            metadata=metadata,
            description=description,
            # Under a name ending in .ome.tif, tifffile wrote its own OME text
            # in place of this metadata: axes, units and note were lost.
            ome=False,
            resolution=(int(dpi), int(dpi)),
            resolutionunit="INCH",
        )
    return destination
