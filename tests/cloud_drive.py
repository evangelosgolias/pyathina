"""A cloud drive for tests: its files are online only until athina has
downloaded them, and a file read before that is noted."""

from __future__ import annotations

import builtins
import io
import os
import threading
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np


class CloudDrive:
    """``CloudDrive(self, *paths)`` in a test: the files are online only.

    ``read_early``: the names of files read before their download (athina
    froze then until the drive had fetched them); ``downloads``: what was
    downloaded in the background, a list of names per download. A download
    waits while ``hold()`` is in force, until ``let_go()``; ``during`` is
    called in the middle of each (on its thread). With ``forgets`` the drive
    goes on calling a file online only that is here."""

    def __init__(self, test, *paths, forgets: bool = False) -> None:
        self.online = {self._key(path) for path in paths}
        self.forgets = forgets
        self.read_early: list[str] = []
        self.downloads: list[list[str]] = []
        self.during = lambda: None
        self._free = threading.Event()
        self._free.set()
        self._open, self._h5 = builtins.open, h5py.File.__init__

        def h5_init(file, name, *args, **options):
            self._look(name)
            self._h5(file, name, *args, **options)

        def noted(read):
            """A function of numpy that opens a file by itself."""

            def function(file, *args, **options):
                self._look(file)
                return read(file, *args, **options)

            return function

        for patcher in (
            patch("pyathina.cloud_files.is_online_only", self.is_online_only),
            patch("pyathina.app_loading.is_online_only", self.is_online_only),
            patch("pyathina.cloud_files.download_files", self._download),
            patch("builtins.open", self._opened),
            patch("io.open", self._opened),
            patch.object(h5py.File, "__init__", h5_init),
            patch("numpy.loadtxt", noted(np.loadtxt)),
            patch("numpy.genfromtxt", noted(np.genfromtxt)),
            patch("numpy.fromfile", noted(np.fromfile)),
        ):
            patcher.start()
            test.addCleanup(patcher.stop)
        test.addCleanup(self._free.set)

    @staticmethod
    def _key(path) -> str:
        return os.path.realpath(os.fsdecode(path))

    def add(self, *paths) -> None:
        self.online |= {self._key(path) for path in paths}

    def is_online_only(self, path) -> bool:
        return self._key(path) in self.online

    def hold(self) -> None:
        self._free.clear()

    def let_go(self) -> None:
        self._free.set()

    def _look(self, path) -> None:
        if isinstance(path, (str, bytes, os.PathLike)) and self.is_online_only(path):
            if not (self.forgets and Path(path).name in sum(self.downloads, [])):
                self.read_early.append(Path(os.fsdecode(path)).name)

    def _opened(self, file, *args, **options) -> io.IOBase:
        self._look(file)
        return self._open(file, *args, **options)

    def _download(self, paths, *, progress=None, cancelled=None, download=None) -> bool:
        files = [Path(path) for path in paths]
        if progress is not None:
            progress(0, len(files), files[0])
        self._free.wait(10)
        self.during()
        if cancelled is not None and cancelled():
            return False
        self.downloads.append([path.name for path in files])
        if not self.forgets:
            self.online -= {self._key(path) for path in files}
        if progress is not None:
            progress(len(files), len(files), None)
        return True
