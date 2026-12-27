"""A disk that becomes full while a file is written, on every system: of what
Python writes, ``ROOM`` bytes of each file arrive, then the disk says no."""

import builtins
import errno
import io
import os
from contextlib import contextmanager
from unittest.mock import patch

ROOM = 100
_open = builtins.open


class _File(io.FileIO):
    def write(self, data) -> int:
        room = ROOM - self.tell()
        if room <= 0:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return super().write(memoryview(data)[:room])


def _open_there(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
    if "w" not in mode:
        return _open(file, mode, buffering, encoding, errors, newline, closefd, opener)
    binary = io.BufferedWriter(_File(file, "w"))
    return binary if "b" in mode else io.TextIOWrapper(binary, encoding, errors, newline)


@contextmanager
def full_disk():
    with patch("builtins.open", _open_there), patch("io.open", _open_there):
        yield
