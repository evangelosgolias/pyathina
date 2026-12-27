"""The file HDF5 writes an experiment into, on a disk that may fail.

HDF5 does not survive a failed write: a USB stick pulled out, a network drive
that went away or a disk that another program filled while an experiment was
saved ended athina, with the unsaved work, when the file was closed. So HDF5
writes through this object (h5py's driver for Python file objects), which
never tells it: the first error is kept, and what is written from then on
stays in memory, where HDF5 finds it again. The save raises the error itself,
between two pieces of data and once HDF5 has closed the file.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Any

from pyathina.formatting import storable


def hdf5_text(text: Any) -> str:
    """Text as HDF5 stores it: a NUL character in it (pasted into a note,
    say), or a file's name that is no UTF-8, would stop the whole file from
    being written."""
    return storable(text).replace("\0", "")


class HDF5Output:
    """A new file at ``path``, for ``h5py.File(output, "w")``.

    ``with`` closes it, and raises the first error of the disk if there was
    one, whatever HDF5 made of it; :meth:`check` raises it in between. The
    error names ``destination``, the file the user knows.
    """

    def __init__(self, path: Path, destination: Path) -> None:
        self._destination = destination
        # Created as any file is, for whom the umask says.
        try:
            self._file = open(path, "x+b", buffering=0)
        except OSError as exc:  # a folder without rights
            exc.filename = str(destination)
            raise
        self._position = 0
        self._end = 0
        self._error: BaseException | None = None
        # What the disk did not take, in the order written: (place, bytes).
        self._kept: list[tuple[int, bytes]] = []

    # ------------------------------------------- what h5py's driver calls
    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self._position = offset + (self._end if whence == os.SEEK_END else 0)
        return self._position

    def tell(self) -> int:
        return self._position

    def write(self, data) -> int:
        view = memoryview(data)
        start, self._position = self._position, self._position + view.nbytes
        self._end = max(self._end, self._position)
        # Every kind of error, also Ctrl-C: raised here, it would tell HDF5.
        try:
            if self._error is None:
                self._file.seek(start)
                done = 0
                while done < view.nbytes:  # a system may take less at a time
                    done += self._file.write(view[done:]) or self._nothing_written()
                return view.nbytes
        except BaseException as exc:  # noqa: BLE001 - raised by check()
            self._error = exc
        self._kept.append((start, bytes(view)))
        return view.nbytes

    def readinto(self, buffer) -> int:
        view = memoryview(buffer)
        start, self._position = self._position, self._position + view.nbytes
        done = 0
        try:
            self._file.seek(start)
            while done < view.nbytes:
                count = self._file.readinto(view[done:])
                if not count:
                    break
                done += count
        except BaseException as exc:  # noqa: BLE001 - raised by check()
            self._error = self._error or exc
        view[done:] = bytes(view.nbytes - done)
        for place, data in self._kept:
            low, high = max(start, place), min(self._position, place + len(data))
            if low < high:
                view[low - start : high - start] = data[low - place : high - place]
        return view.nbytes

    def read(self, size: int) -> bytes:
        """(h5py takes for a file only what has this method.)"""
        data = bytearray(size)
        self.readinto(data)
        return bytes(data)

    def truncate(self, size: int) -> None:
        self._end = size
        try:
            if self._error is None:
                self._file.truncate(size)
        except BaseException as exc:  # noqa: BLE001 - raised by check()
            self._error = exc

    def flush(self) -> None:
        """(Nothing waits here: each write goes to the system.)"""

    # ------------------------------------------------- what the save calls
    def __enter__(self) -> HDF5Output:
        return self

    def __exit__(self, *_exc) -> None:
        self._kept.clear()
        try:
            self._file.close()  # a network drive may tell only now
        except OSError as exc:
            self._error = self._error or exc
        self.check()

    def check(self) -> None:
        """Raise the first error of the disk, if there was one."""
        if isinstance(self._error, OSError):
            self._error.filename = str(self._destination)
        if self._error is not None:
            raise self._error

    @staticmethod
    def _nothing_written() -> int:
        raise OSError(errno.EIO, os.strerror(errno.EIO))
