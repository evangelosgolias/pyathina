"""File > Scan List…: the scans in a data folder with their notes, and the images
of the scan that is chosen (:mod:`pyathina.scans` finds them).

The drive with the data can be slow, or hang, or go. So nothing here looks at it
in the window's own thread: :class:`Looker` finds the scans, :class:`Previews`
reads the images and :class:`OneAtATime` writes the notes, each in threads that
only hand over what they have. No thread is waited for: closing the window, or
athina, leaves one that hangs behind.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import cv2
import h5py
import numpy as np
import pyqtgraph as pg
import tifffile
from PyQt6 import sip
from PyQt6.QtCore import (
    QAbstractTableModel,
    QByteArray,
    QEvent,
    QItemSelectionModel,
    QLocale,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFontMetrics,
    QImage,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QPolygonF,
    QStandardItemModel,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from pyathina import cloud_files, file_formats
from pyathina.experiment import format_size
from pyathina.file_checks import is_foreign, without_quotes
from pyathina.formatting import compact_number, composed
from pyathina.io import _h5_import_profile_data_path, choose_h5_dataset, load_stack_auto, with_files_read_along
from pyathina.qt_signals import signals_blocked
from pyathina.scan_patterns import MAXPEEM, Rules
from pyathina.scans import (
    NO,
    NOTES_NAME,
    YES,
    Finder,
    Going,
    ImageFile,
    Key,
    LocalNotes,
    Look,
    Note,
    Notes,
    Scan,
    clean,
    imported_files,
    letters_of,
    natural,
    path_text,
    size_text,
    some_of,
    started_of,
    started_text,
    state_text,
    without_letters,
)
from pyathina.settings import app_settings
from pyathina.theme import apply_plot_theme, set_button_role, set_label_role, tokens
from pyathina.ui_features import ElidedLabel, add_menu_entry, run_dialog

LOGGER = logging.getLogger(__name__)

FOLDER_KEY = "scan_list/folder"
LOOK_KEY = "scan_list/look"
COLUMNS_KEY = "scan_list/columns_with_star"
COLUMNS_BEFORE_KEY = "scan_list/columns"  # as long as there was no star


@dataclass
class ScanContext:
    """What the window needs of athina."""

    import_scans: Callable[[list[tuple[Scan, str]]], None]  # each with its note
    macros: Callable[[int], list[tuple[str, str]]]  # for so many scans: (name, what it does)
    run_macro: Callable[[str, list[Scan]], None]
    show_macros: Callable[[], None]
    choose_folder: Callable[[QWidget, str], str]
    sources: Callable[[], Iterable[Path]]  # the files the datasets came from; called in a thread
    profile: Callable[[], dict | None]  # the HDF5 import profile in use
    local_notes: LocalNotes
    export: Callable[[str, str, list[Row], int], None]  # ("PDF" or "CSV", the folder, the rows, of how many)
    # (the folder, its notes, whether one was typed): for the experiment's copy
    notes_are: Callable[[str, list, bool, bool], None] = lambda *_what: None


class Row(NamedTuple):
    """A row of the list as it is exported."""

    scan: Scan
    state: str
    note: str
    marked: bool


def _hand_over(owner: QObject, signal: str, *values) -> None:
    """Emit a signal from a thread, if the window is still there."""
    try:
        getattr(owner, signal).emit(*values)
    except RuntimeError:
        pass


# --------------------------------------------------------- work in threads
class OneAtATime(QObject):
    """``work(item)`` in a thread, for one item never twice at once; asked for it
    again meanwhile, once more after that. ``done(item, result)`` in the
    window's thread, the result None when the work has failed."""

    _done = pyqtSignal(object, object)

    def __init__(self, name: str, work: Callable, done: Callable, parent: QObject) -> None:
        super().__init__(parent)
        self._name, self._work, self._tell = name, work, done
        self.running: dict[object, threading.Thread] = {}
        self._again: set = set()
        self._done.connect(self._ended)

    def ask(self, item) -> None:
        if item in self.running:
            self._again.add(item)
            return
        self.running[item] = threading.Thread(target=self._run, args=(item,), name=self._name, daemon=True)
        self.running[item].start()

    def _run(self, item) -> None:
        try:
            result = self._work(item)
        except Exception:
            LOGGER.exception("%s failed", self._name)
            result = None
        _hand_over(self, "_done", item, result)

    def _ended(self, item, result) -> None:
        del self.running[item]
        self._tell(item, result)
        if item in self._again:
            self._again.discard(item)
            self.ask(item)


class Looker(QObject):
    """Looks through the chosen folder in a thread, never twice at once: when it
    is asked to, and while it is on the chosen time after the last look ended."""

    looked = pyqtSignal(object)  # scans.Look
    partly = pyqtSignal(object)  # the same, as far as the first look has come
    failed = pyqtSignal(str)  # the folder cannot be read: why
    hangs = pyqtSignal(int)  # the drive has not answered for so many seconds; 0: it does
    goes_on = pyqtSignal(int)  # a look that was asked for takes long: folders so far

    HANGS_AFTER_S = 10.0
    LEAVE_AFTER_S = 2.0  # a look at another folder waits so long for this one to stop

    _part = pyqtSignal(object, object)
    _ended = pyqtSignal(object, object, str)

    def __init__(self, seconds: float, parent: QObject) -> None:
        super().__init__(parent)
        self.seconds, self.on = seconds, False
        self.finder: Finder | None = None
        self.notes: Notes | None = None
        self.going: Going | None = None
        self.threads: list[threading.Thread] = []
        self._left: list[tuple[threading.Thread, str]] = []  # behind, with a drive that hangs
        self._asked: bool | None = None  # for a look after this one; at everything?
        self.is_awaited = False  # the user asked for this one, or the last one
        self._ended_at: float | None = None
        self._hanging = False
        self._next = QTimer(self)
        self._next.setSingleShot(True)
        self._next.timeout.connect(lambda: self._begin(everything=False, awaited=False))
        self._watch = QTimer(self)
        self._watch.timeout.connect(self._see_whether_it_hangs)
        self._part.connect(self._look_goes_on)
        self._ended.connect(self._look_ended)

    def set_folder(self, finder: Finder | None, notes: Notes | None) -> None:
        root = self.finder.root if self.finder is not None else ""
        self.finder, self.notes = finder, notes
        self._ended_at = None
        self.stop()
        if finder is None:
            return
        self._asked = True
        if self.going is None:
            self._take_up()
        else:  # It stops at the next file, unless its drive hangs.
            QTimer.singleShot(int(1000 * self.LEAVE_AFTER_S), lambda going=self.going: self._leave(going, root))

    def look(self, everything: bool) -> None:
        """Look at once, or as soon as the look that is going on has ended."""
        if self.finder is None:
            return
        if self.going is not None:
            self._asked = everything or bool(self._asked)
        else:
            self._begin(everything)

    def set_on(self, on: bool) -> None:
        self.on = on
        self._wait()

    def set_seconds(self, seconds: float) -> None:
        self.seconds = seconds
        self._wait()

    def stop(self) -> None:
        """Look no more until it is asked again."""
        self._next.stop()
        self._asked = None
        if self.going is not None:
            self.going.stopped = True

    # ............................................................ inside
    def _wait(self) -> None:
        self._next.stop()
        if self.on and self.going is None and self.finder is not None:
            waited = monotonic() - self._ended_at if self._ended_at is not None else self.seconds
            self._next.start(max(0, int(1000 * (self.seconds - waited))))

    def _begin(self, everything: bool, awaited: bool = True) -> None:
        self._next.stop()
        self.is_awaited = awaited
        going = self.going = Going()
        finder, notes = self.finder, self.notes
        self._left = [(thread, root) for thread, root in self._left if thread.is_alive()]
        before = next((thread for thread, root in self._left if root == finder.root), None)

        def run() -> None:
            look, error = None, ""
            if before is not None:
                before.join()  # the look at this folder that was left behind hangs still
            try:
                notes.read()
                look = finder.look(everything, going, lambda part: _hand_over(self, "_part", going, part))
            except OSError as exc:
                error = str(exc)
            except Exception as exc:
                LOGGER.exception("Looking for scans failed")
                error = f"Looking for scans failed: {exc}"
            _hand_over(self, "_ended", going, look, error)

        self.threads = [thread for thread in self.threads if thread.is_alive()]
        self.threads.append(threading.Thread(target=run, name="pyathina-scans", daemon=True))
        self.threads[-1].start()
        self._watch.start(max(20, int(1000 * min(1.0, self.HANGS_AFTER_S / 4))))

    def _look_goes_on(self, going: Going, look: Look) -> None:
        if going is self.going and not going.stopped:
            self.partly.emit(look)

    def _look_ended(self, going: Going, look: Look | None, error: str) -> None:
        if going is not self.going:
            return  # left behind
        self._over()
        if not going.stopped:  # (else it can be of another folder than the one that is shown)
            self._ended_at = monotonic()
            if look is not None:
                self.looked.emit(look)
            else:
                self.failed.emit(error)
        self._take_up()

    def _over(self) -> None:
        self.going = None
        self._watch.stop()
        self._say_hanging(0)

    def _take_up(self) -> None:
        if self.going is not None:
            return
        if self._asked is not None:
            everything, self._asked = self._asked, None
            self._begin(everything)
        else:
            self._wait()

    def _leave(self, going: Going, root: str) -> None:
        if going is self.going and going.stopped and self._asked is not None:
            self._left.append((self.threads[-1], root))
            self._over()
            self._take_up()

    def _see_whether_it_hangs(self) -> None:
        if self.going is None or self.going.stopped and self._asked is None:
            return
        quiet = monotonic() - self.going.alive
        self._say_hanging(max(1, int(quiet)) if quiet >= self.HANGS_AFTER_S else 0)
        if self.is_awaited and not self._hanging and not self.going.stopped:
            self.goes_on.emit(self.going.folders)

    def _say_hanging(self, seconds: int) -> None:
        if seconds or self._hanging:
            self._hanging = bool(seconds)
            self.hangs.emit(seconds)


# ------------------------------------------------------------ the images
@dataclass
class Small:
    """The images of a file as the preview shows them (one, or the layers of a
    file that holds several), and what its header says of each."""

    images: list[np.ndarray]
    said: list[str]
    shape: tuple[int, int] = (0, 0)  # rows and columns as they were measured
    count: int = 1  # images in the file, more perhaps than there are here
    means: list[float] = field(default_factory=list)  # in the rectangle, of each

    @property
    def nbytes(self) -> int:
        return sum(image.nbytes for image in self.images)


SMALL_SIDE = 512  # pixels: 256 points on a Retina screen
LARGEST_READ = 250_000_000  # bytes of one file, which is read whole; and of its values
MOST_LAYERS = 300


class Box(NamedTuple):
    """A rectangle on an image, in its measured pixels, and the size of that
    image: on one of another size it says nothing."""

    left: int
    top: int
    right: int  # (the first one that is not in it)
    bottom: int
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


def mean_in(values: np.ndarray, box: Box) -> float:
    """The mean of the measured pixels in the rectangle, without those that have
    no value; NaN where there is none."""
    part = values[box.top : box.bottom, box.left : box.right]
    part = np.asarray(np.abs(part) if np.iscomplexobj(part) else part, dtype=np.float64)
    there = part[np.isfinite(part)]
    return float(there.mean()) if there.size else float("nan")


def small_image(values: np.ndarray) -> np.ndarray:
    """An image of 8 bit with its own contrast, no side longer than
    :data:`SMALL_SIDE`."""
    if np.iscomplexobj(values):
        values = np.abs(values)
    height, width = values.shape
    scale = SMALL_SIDE / max(height, width)
    if scale < 1:
        size = max(1, round(width * scale)), max(1, round(height * scale))
        values = cv2.resize(np.asarray(values, dtype=np.float32), size, interpolation=cv2.INTER_AREA)
    values = np.asarray(values, dtype=np.float32)
    # The contrast of the middle: around the round field of view it is dark.
    height, width = values.shape
    middle = values[height // 6 : height - height // 6, width // 6 : width - width // 6]
    for part in (middle, values):
        part = part[np.isfinite(part)]
        low, high = np.percentile(part[:: max(1, part.size // 20000)], (0.5, 99.5)) if part.size else (0.0, 0.0)
        if high > low:
            break
    scaled = (values - low) * (255.0 / (high - low) if high > low else 0.0)
    return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0), 0, 255).astype(np.uint8)


def header_text(attrs: dict, layer: int = 0) -> str:
    """``10 µm, 0.5 s, start voltage 2.2 V``: field of view, exposure and start
    voltage of an Elmitec image."""
    said = []
    for name, before in (("FOV", ""), ("Camera Exposure", ""), ("Start Voltage", "start voltage ")):
        entry = attrs.get(name)
        value = entry.get("value") if isinstance(entry, dict) else None
        units = entry.get("units") if isinstance(entry, dict) else ""
        if isinstance(value, (list, tuple)):  # of each layer
            value = value[layer] if layer < len(value) else None
        if isinstance(units, (list, tuple)):
            units = units[layer] if layer < len(units) else ""
        if value is None or value == "":
            continue
        units = {"um": "µm"}.get(str(units), str(units))
        # Seven digits: all that the numbers in the image's file have.
        number = compact_number(value, 7) if isinstance(value, (int, float)) else str(value)
        said.append(f"{before}{number} {units}".strip())
    return ", ".join(said)


class NotShown(Exception):
    """Why there is no image to show, in a few words."""


def _bytes_of_values(path: str, profile: dict | None) -> int:
    """What the images of a file take in memory, where that can be much more
    than the file: packed data of a detector took all there is."""
    suffix = os.path.splitext(path)[1].casefold()
    if _is_hdf5(path):
        try:
            name = _h5_import_profile_data_path(profile) or choose_h5_dataset(path)
            with h5py.File(path, "r") as h5:
                return int(h5[name].size) * 4
        except (KeyError, ValueError):
            return 0  # the reader knows what to make of it
    if suffix in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tiff:
            return max((int(series.size) for series in tiff.series), default=0) * 4
    return 0


def _other_files(path: str) -> set[str]:
    """The files that an HDF5 file takes images from, as it names them: by links,
    or for a dataset put together from several."""
    found: set[str] = set()
    with h5py.File(path, "r") as h5:
        groups, seen = [h5["/"]], set()
        while groups:
            group = groups.pop()
            place = h5py.h5o.get_info(group.id).addr
            if place in seen:
                continue  # (links can lead round in a circle)
            seen.add(place)
            for name in group:
                link = group.get(name, getlink=True)
                if isinstance(link, h5py.ExternalLink):
                    found.add(link.filename)
                    continue
                part = group.get(name) if isinstance(link, h5py.HardLink) else None
                if isinstance(part, h5py.Group):
                    groups.append(part)
                elif isinstance(part, h5py.Dataset):
                    if part.is_virtual:
                        found.update(source.file_name for source in part.virtual_sources())
                    found.update(name for name, _offset, _size in part.external or ())
    return found - {"."}


@contextmanager
def _copied(files: Sequence[Path]):
    """The first of these files in a folder of its own on this computer, with
    the others and with those that it names.

    While HDF5 opens a file or reads in it no other thread of the whole program
    goes on. With a drive that does not answer every window stood still, and
    nothing could be saved. Python reads without that."""
    folder = files[0].parent
    with tempfile.TemporaryDirectory(prefix="pyathina-preview-", ignore_cleanup_errors=True) as beside:
        waiting, copied, size = [(one, one.name) for one in files], set(), 0
        while waiting:
            source, name = waiting.pop(0)
            target = os.path.normpath(os.path.join(beside, name))
            if target in copied or not target.startswith(os.path.join(beside, "")):
                continue
            copied.add(target)
            size += os.stat(source).st_size
            if size > LARGEST_READ:
                raise NotShown(f"{format_size(size)} is too large for a preview")
            if cloud_files.is_online_only(source):
                raise NotShown("online only")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(source, "rb") as read, open(target, "wb") as write:
                shutil.copyfileobj(read, write, 1 << 22)
            if not h5py.is_hdf5(target):
                continue
            for other in _other_files(target):
                # (A whole path is looked for beside the file, too.)
                there = Path(other) if os.path.isabs(other) and os.path.isfile(other) else folder / other
                if os.path.isabs(other) and not os.path.isfile(there):
                    there = folder / os.path.basename(other)
                if os.path.isfile(there):
                    waiting.append((there, os.path.basename(other) if os.path.isabs(other) else other))
        yield os.path.join(beside, files[0].name)


MIDDLE = 0  # in place of how many images are wanted: only the middle one


def read_small(path: str, profile: dict | None, layers_wanted: int = MOST_LAYERS, box: Box | None = None) -> Small:
    """A file as the preview shows it, read as an import reads it, with the means
    in the rectangle if there is one."""
    files = with_files_read_along([path])
    if any(cloud_files.is_online_only(one) for one in files):
        raise NotShown("online only")  # (reading it would download it)
    size = sum(os.stat(one).st_size for one in files)
    if size > LARGEST_READ:
        raise NotShown(f"{format_size(size)} is too large for a preview")
    if _is_hdf5(path):
        with _copied(files) as here:
            return _small(here, profile, layers_wanted, box)
    return _small(path, profile, layers_wanted, box)


def _is_hdf5(name: str) -> bool:
    return os.path.splitext(name)[1].casefold() in file_formats.HDF5_SUFFIXES


def _small(path: str, profile: dict | None, layers_wanted: int, box: Box | None) -> Small:
    size = _bytes_of_values(path, profile)
    if size > LARGEST_READ:
        raise NotShown(f"{format_size(size)} is too large for a preview")
    stack = load_stack_auto(path, import_profile=profile)  # (which only HDF5 files need)
    layers = np.asarray(stack.data)
    layers = layers.reshape(-1, *layers.shape[-2:])
    if not layers.size:
        raise NotShown("no image in it")
    count, first = len(layers), len(layers) // 2 if layers_wanted == MIDDLE else 0
    layers = layers[first : first + max(1, layers_wanted)]
    attrs, shape = stack.data_array.attrs, layers.shape[1:]
    pixels = f"{shape[1]} × {shape[0]} pixels"
    return Small(
        [small_image(layer) for layer in layers],
        [header_text(attrs, at) or pixels for at in range(first, first + len(layers))],
        shape, count, [mean_in(layer, box) for layer in layers] if box is not None and box.shape == shape else [],
    )


class Previews(QObject):
    """Reads the images of the chosen scan in threads and keeps them small.

    Every eighth image comes first, then those near the slider; the one under
    it before all others once the slider rests. One thread reads where a file
    takes long, for several would only share the drive, and up to three where it
    does not. The images of the last scans stay in memory, up to a limit.

    With a rectangle (:meth:`set_box`) each file that is read gives the means in
    it, too. Only small images are kept, so for another one all are read again."""

    came = pyqtSignal(object, int)  # (the scan's key, which image) from a thread
    still_waits = pyqtSignal()  # now and then, while images wait

    READERS = 3
    LONG_S = 0.04  # for one file
    STUCK_S = 5.0  # a file that takes this long does not keep the others waiting
    MOST_STUCK = 12  # threads that hang, with drives that do not answer
    REST_S = 0.06
    STEP = 8
    MOST_BYTES = 200_000_000

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._key: Key | None = None
        self._files: list[tuple[str, ImageFile]] = []
        self._profile: dict | None = None
        self._kept: OrderedDict[Key, dict[ImageFile, Small]] = OrderedDict()  # the scan looked at last is last
        self._problems: dict[tuple[str, ImageFile], Exception] = {}
        self._box: Box | None = None
        self._means: dict[Key, dict[ImageFile, list[float]]] = {}  # in this one
        self._waiting: set[int] = set()
        self._reading: set[str] = set()
        self._at, self._moved = 0, 0.0
        self._readers: dict[threading.Thread, tuple[float, str]] = {}  # since when each is at its file, in which folder
        self._read_with: dict | None = None  # the profile of the HDF5 images that are kept
        self._again = QTimer(self)  # a reader hangs without a word
        self._again.setInterval(1000)
        self._again.timeout.connect(self._go_on)
        self._took: float | None = None  # what a file takes, for one reader alone
        self.threads: list[threading.Thread] = []

    # ............................................... from the window's thread
    def choose(self, scan: Scan | None, at: int = 0, profile: dict | None = None) -> None:
        """Read the images of this scan from now on, or none. The same scan
        again, with files that have come, goes on where it is."""
        with self._lock:
            self._key = scan.key if scan is not None else None
            self._files = list(zip(scan.paths, scan.files)) if scan is not None else []
            self._waiting, self._profile = set(), profile
            if scan is None:
                return
            if profile != self._read_with:  # it says which images of an HDF5 file are read
                self._read_with = profile
                for own in (*self._kept.values(), *self._means.values()):
                    for file in [file for file in own if _is_hdf5(file.name)]:
                        del own[file]
            kept = self._kept.setdefault(self._key, {})
            self._kept.move_to_end(self._key)
            for own in (kept, self._means.get(self._key, {})):
                for file in set(own) - set(scan.files):
                    del own[file]  # another one has its name by now
            self._at, self._moved = at, 0.0
            self._waiting = self._lacking()
            self._hire()
        self._again.start(max(20, int(250 * self.STUCK_S)))

    def set_box(self, box: Box | None) -> None:
        """The means in this rectangle are wanted from now on, or none."""
        with self._lock:
            self._box, self._means = box, {}
            if self._key is None:
                return
            self._waiting = self._lacking()
            self._hire()
        self._again.start(max(20, int(250 * self.STUCK_S)))

    def means(self) -> np.ndarray:
        """The mean of each image in the rectangle, NaN where it is not known."""
        found = np.full(self.count(), np.nan)
        own = self._means.get(self._key, {})
        if len(self._files) == 1:
            means = own.get(self._files[0][1], ())
            found[: len(means)] = means
            return found
        for at, (_path, file) in enumerate(self._files):
            if means := own.get(file):
                found[at] = means[0]
        return found

    def waits(self) -> bool:
        """Whether images are still to be read."""
        with self._lock:
            return bool(self._waiting or self._reading)

    def all_images(self) -> int:
        """How many there are, also those of a file that has too many."""
        small = self._small(0) if len(self._files) == 1 else None
        return small.count if small is not None else len(self._files)

    def in_file(self, at: int) -> int:
        """How many images the file of this one has. In a scan of several files
        only the first of each is shown."""
        small = self._small(at) if len(self._files) > 1 else None
        return small.count if small is not None else 1

    def shape(self, at: int) -> tuple[int, int] | None:
        """The rows and columns of an image as it was measured."""
        small = self._small(0 if len(self._files) == 1 else at)
        return small.shape if small is not None else None

    def leave_folder(self) -> None:
        """Another folder with data was chosen: readers that hang in this one are
        left behind."""
        with self._lock:
            self._readers.clear()

    def _go_on(self) -> None:
        """After a reader has hung for a while another one takes its place."""
        with self._lock:
            waits = bool(self._waiting or self._readers) and self._key is not None
            if waits:
                self._hire()
        if waits:
            self.still_waits.emit()
        else:
            self._again.stop()

    def hangs(self, at: int) -> bool:
        """Whether this image does not come because the drive does not answer."""
        with self._lock:
            if at >= len(self._files) or self.image(at) is not None:
                return False
            path = self._files[at][0]
            now, here = monotonic(), os.path.dirname(path)
            stuck = sum(now - since >= self.STUCK_S and folder == here for since, folder in self._readers.values())
            return stuck > 0 and (path in self._reading or stuck == len(self._readers))

    def look_at(self, at: int) -> None:
        """The slider is there now."""
        with self._lock:
            self._at, self._moved = at, monotonic()
            if len(self._files) > self._most():  # those around it went, or never were there
                self._waiting = self._lacking()
                self._again.start()
            self._hire()

    def read_again(self, at: int) -> bool:
        """An image that could not be read; False while it is being read."""
        with self._lock:
            if at >= len(self._files) or at in self._waiting or self._files[at][0] in self._reading:
                return False
            self._waiting.add(at)
            self._hire()
        self._again.start()
        return True

    def count(self) -> int:
        """How many images there are: the files, or the layers of a single one."""
        if len(self._files) == 1:
            small = self._small(0)
            return len(small.images) if small is not None else 1
        return len(self._files)

    def _small(self, at: int) -> Small | None:
        return self._kept.get(self._key, {}).get(self._files[at][1]) if at < len(self._files) else None

    def image(self, at: int) -> tuple[np.ndarray, str] | None:
        """An image that has been read, and what its header says."""
        one = len(self._files) == 1
        small, layer = self._small(0 if one else at), at if one else 0
        return (small.images[layer], small.said[layer]) if small is not None and layer < len(small.images) else None

    def problem(self, at: int) -> Exception | None:
        """Why an image could not be read."""
        at = 0 if len(self._files) == 1 else at
        return self._problems.get(self._files[at]) if at < len(self._files) else None

    def nearest(self, at: int) -> int | None:
        """The image nearest to this one that has been read."""
        count = self.count()
        for far in range(count):
            for one in (at - far, at + far):
                if 0 <= one < count and self.image(one) is not None:
                    return one
        return None

    # ........................................................ in the threads
    def _hire(self) -> None:
        """Readers for what waits. (With the lock.)"""
        now = monotonic()
        here = os.path.dirname(self._files[0][0]) if self._files else ""
        while self._waiting and len(self._readers) < self.MOST_STUCK:
            at_work = sum(now - since < self.STUCK_S for since, _folder in self._readers.values())
            # (One that hangs elsewhere is of another drive perhaps.)
            stuck_here = sum(now - since >= self.STUCK_S and folder == here for since, folder in self._readers.values())
            if at_work >= self._wanted() or at_work + stuck_here >= self.READERS:
                break
            thread = threading.Thread(target=self._read_on, name="pyathina-preview", daemon=True)
            self._readers[thread] = now, here
            self.threads = [one for one in self.threads if one.is_alive() or one in self._readers] + [thread]
            thread.start()

    def _wanted(self) -> int:
        return self.READERS if self._took is not None and self._took < self.LONG_S else 1

    def _most(self) -> int:
        return max(4 * self.STEP, self.MOST_BYTES // SMALL_SIDE**2)

    def _in_memory(self) -> set[int]:
        """The images that are to be in memory: all of the scan. Of one with more
        than there is room for, every so many-th and those around the slider."""
        count, most = len(self._files), self._most()
        if count <= most:
            return set(range(count))
        coarse = set(range(0, count, max(self.STEP, 2 * count // most + 1)))
        around = (most - len(coarse)) // 2 - 1
        return coarse | set(range(max(0, self._at - around), min(count, self._at + around + 1)))

    def _lacking(self) -> set[int]:
        """The images to read: those that are not in memory, and those without
        their mean. (With the lock.)"""
        kept, means = self._kept.get(self._key, {}), self._means.get(self._key, {})
        shape = self._box.shape if self._box is not None else None

        def lacks(file: ImageFile) -> bool:
            return file not in kept or kept[file].shape == shape and file not in means

        return {at for at in self._in_memory() if lacks(self._files[at][1])}

    def _take(self, me: threading.Thread) -> int | None:
        """The image to read next. (With the lock.)"""
        others = sum(monotonic() - since < self.STUCK_S for one, (since, _folder) in self._readers.items() if one is not me)
        if self._key is None or me not in self._readers or others >= self._wanted():
            return None
        ready = {at for at in self._waiting if self._files[at][0] not in self._reading}
        if self._at in ready and monotonic() - self._moved > self.REST_S:
            return self._at
        return min(ready, key=lambda at: (at % self.STEP != 0, abs(at - self._at)), default=None)

    def _read_on(self) -> None:
        me = threading.current_thread()
        while True:
            with self._lock:
                at = self._take(me)
                if at is None:
                    self._readers.pop(me, None)
                    return
                self._waiting.discard(at)
                key, (path, file), profile = self._key, self._files[at], self._profile
                layers, box = MOST_LAYERS if len(self._files) == 1 else 1, self._box
                self._reading.add(path)
                begun = monotonic()
                self._readers[me] = begun, os.path.dirname(path)
                readers = len(self._readers)
            small, problem = None, None
            try:
                small = read_small(path, profile, layers, box)
            except Exception as exc:
                LOGGER.info("No preview of %s: %s", path, exc)
                problem = exc
            with self._lock:
                self._reading.discard(path)
                if small is None:
                    self._problems[path, file] = problem
                else:
                    self._problems.pop((path, file), None)
                    took = (monotonic() - begun) / readers
                    self._took = took if self._took is None else (self._took + took) / 2
                    if key in self._kept and (profile == self._read_with or not _is_hdf5(path)):
                        self._kept[key][file] = small
                        if box == self._box and small.means:
                            self._means.setdefault(key, {})[file] = small.means
                        self._make_room()
                if key == self._key and box == self._box:  # (new files may have joined meanwhile)
                    self._waiting -= {one for one in self._waiting if self._files[one] == (path, file)}
                self._hire()
            _hand_over(self, "came", key, at)

    def _make_room(self) -> None:
        """(With the lock.)"""
        used = sum(small.nbytes for kept in self._kept.values() for small in kept.values())
        while used > self.MOST_BYTES and len(self._kept) > 1:
            oldest = next(key for key in self._kept if key != self._key)
            used -= sum(small.nbytes for small in self._kept.pop(oldest).values())
        if used > self.MOST_BYTES and self._key in self._kept:
            kept, wanted = self._kept[self._key], self._in_memory()
            for at, (_path, file) in enumerate(self._files):
                if at not in wanted:
                    kept.pop(file, None)


class Picture(QWidget):
    """An image of the preview, sharp on every screen, or a word in its place.
    A rectangle can be drawn on it with the mouse."""

    SIDE = 256  # points
    LEAST = 120  # in a low window, beside the curve
    SMALLEST_BOX = 3  # points: less is a click

    drawn = pyqtSignal(object)  # Box

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(self.SIDE)
        self.setMinimumHeight(self.LEAST)
        self.setMaximumHeight(self.SIDE)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.setAccessibleName("Image")
        self.values: np.ndarray | None = None
        self.shape = (0, 0)  # of the image as it was measured
        self.text = ""
        self.box: Box | None = None
        self._from: QPointF | None = None  # where the mouse was pressed
        self._to = QPointF()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(self.SIDE, self.SIDE)

    def show_image(self, values: np.ndarray | None, text: str = "", shape: tuple[int, int] = (0, 0)) -> None:
        self.values, self.text, self.shape = values, text, shape
        self.setCursor(Qt.CursorShape.CrossCursor if values is not None else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_box(self, box: Box | None) -> None:
        self.box = box
        self.update()

    def _place(self) -> QRectF:
        """Where the image is."""
        height, width = self.values.shape
        scale = min(self.width() / width, self.height() / height)
        place = QRectF(0, 0, width * scale, height * scale)
        place.moveCenter(QRectF(self.rect()).center())
        return place

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        if self.values is None:
            painter.fillRect(self.rect(), QColor(tokens().surface_alt))
            painter.setPen(QColor(tokens().muted))
            inside = self.rect().adjusted(16, 16, -16, -16)
            painter.drawText(inside, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.text)
            return
        painter.fillRect(self.rect(), QColor("black"))
        height, width = self.values.shape
        image = QImage(self.values.data, width, height, width, QImage.Format.Format_Grayscale8)
        place = self._place()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(place, image)
        painter.setPen(QPen(QColor(CURVE_COLOR), 2))
        if self._from is not None:
            painter.drawRect(QRectF(self._from, self._to).normalized().intersected(place))
        elif self.box is not None and self.box.shape == self.shape:
            box, across, down = self.box, place.width() / self.box.width, place.height() / self.box.height
            painter.drawRect(QRectF(
                place.left() + box.left * across, place.top() + box.top * down,
                (box.right - box.left) * across, (box.bottom - box.top) * down,
            ))

    # ......................................................... the rectangle
    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.MouseButton.LeftButton and self.values is not None:
            self._from = self._to = event.position()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._from is not None:
            self._to = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._from is None or event.button() != Qt.MouseButton.LeftButton:
            return
        begun, self._from = self._from, None
        self.update()
        box = self._box_between(begun, event.position()) if self.values is not None else None
        if box is not None:
            self.drawn.emit(box)

    def _box_between(self, one: QPointF, other: QPointF) -> Box | None:
        """The measured pixels that the rectangle touches."""
        place = self._place()
        inside = QRectF(one, other).normalized().intersected(place)
        if min(inside.width(), inside.height()) < self.SMALLEST_BOX:
            return None
        height, width = self.shape
        across, down = width / place.width(), height / place.height()
        left, top = int((inside.left() - place.left()) * across), int((inside.top() - place.top()) * down)
        right = min(width, max(left + 1, math.ceil((inside.right() - place.left()) * across)))
        bottom = min(height, max(top + 1, math.ceil((inside.bottom() - place.top()) * down)))
        return Box(min(left, width - 1), min(top, height - 1), right, bottom, width, height)


CURVE_COLOR = "#FF9500"


class Curve(pg.PlotWidget):
    """The mean in the rectangle for each image of the scan."""

    clicked = pyqtSignal(int)  # near this image, from 0

    def __init__(self) -> None:
        super().__init__()
        self.setAccessibleName("Mean in the rectangle for each image")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the keyboard stays with the list
        self.setFixedWidth(Picture.SIDE)
        self.setMinimumHeight(90)
        self.setMaximumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        for side in ("left", "bottom"):
            self.getAxis(side).enableAutoSIPrefix(False)
        self.setLabel("bottom", "Image")
        self.getPlotItem().layout.setContentsMargins(0, 8, 8, 0)  # (for the outermost numbers)
        apply_plot_theme(self)
        pen = pg.mkPen(CURVE_COLOR, width=1.5)
        self.line = self.plot([], [], pen=pen, connect="finite")
        # A value between two that are not known has no line to anywhere.
        self.alone = self.plot([], [], pen=None, symbol="o", symbolSize=3, symbolPen=None, symbolBrush=CURVE_COLOR)
        self.scene().sigMouseClicked.connect(self._clicked)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(Picture.SIDE, 150)

    def show_means(self, means: np.ndarray) -> None:
        images, known = np.arange(1, len(means) + 1), np.isfinite(means)
        beside = np.concatenate(([False], known, [False]))
        alone = known & ~beside[:-2] & ~beside[2:]
        self.line.setData(images, means)
        self.alone.setData(images[alone], means[alone])
        self.setXRange(1, max(2, len(means)), padding=0.03)

    def _clicked(self, event) -> None:
        box = self.getPlotItem().getViewBox()
        if event.button() == Qt.MouseButton.LeftButton and box.sceneBoundingRect().contains(event.scenePos()):
            self.clicked.emit(round(box.mapSceneToView(event.scenePos()).x()) - 1)


class Preview(QWidget):
    """The images of the scan that is chosen in the list, with a slider."""

    AGAIN_S = 1.0  # after this the newest image is read again, which may just be written
    MOST_TIMES = 20  # and no more than so often

    def __init__(self, profile: Callable[[], dict | None]) -> None:
        super().__init__()
        self._profile = profile
        self.scan: Scan | None = None
        self.shown: int | None = None  # which image is
        self._places: dict[Key, int] = {}  # where the slider was; -1: at its end
        self._reads = False
        self._read_with: dict | None = None  # the HDF5 import profile
        self.previews = Previews(self)
        self.previews.came.connect(self._came)
        self.box: Box | None = None
        self._curve_timer = QTimer(self)  # not anew for each image that comes
        self._curve_timer.setSingleShot(True)
        self._curve_timer.setInterval(100)
        self._curve_timer.timeout.connect(self._show_curve)
        self.previews.still_waits.connect(self._show)
        self._half_seen: tuple[Key, ImageFile] | None = None  # the image that is read again
        self._times = 0
        self._again = QTimer(self)
        self._again.setSingleShot(True)
        self._again.timeout.connect(self._read_newest_again)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.picture = Picture()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Image of the scan")
        # The keyboard stays with the list: what is typed is a note.
        self.slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.lbl_image, self.lbl_header = ElidedLabel(), ElidedLabel()
        set_label_role(self.lbl_header, "hint")
        self.curve = Curve()
        self.lbl_curve = ElidedLabel()
        set_label_role(self.lbl_curve, "hint")
        self.btn_no_box = QToolButton()
        self.btn_no_box.setText("✕")
        self.btn_no_box.setAutoRaise(True)
        self.btn_no_box.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.btn_no_box.setAccessibleName("Remove the rectangle")
        self.btn_no_box.setToolTip("Remove the rectangle")
        self.btn_no_box.setFixedHeight(self.lbl_curve.sizeHint().height())
        for widget in (self.picture, self.slider, self.lbl_image, self.lbl_header, self.curve):
            layout.addWidget(widget)
        below = QHBoxLayout()
        below.addWidget(self.lbl_curve, 1)
        below.addWidget(self.btn_no_box)
        layout.addLayout(below)
        layout.addStretch()
        self.setFixedWidth(Picture.SIDE)
        self.setMinimumHeight(self.minimumSizeHint().height())  # with the curve: the window does not grow for it
        self.picture.drawn.connect(self.set_box)
        self.curve.clicked.connect(self.slider.setValue)
        self.btn_no_box.clicked.connect(lambda: self.set_box(None))
        self.slider.valueChanged.connect(self._moved)
        self._show()

    def choose(self, scan: Scan | None) -> None:
        """Show this scan; the same one again with the files it has by now."""
        same = scan is not None and self.scan is not None and scan.key == self.scan.key
        if same and scan.files == self.scan.files and self._read_with == self._profile() and not self._waits():
            is_as_before, self.scan = scan.finished is self.scan.finished, scan
            if not is_as_before:
                self._show()
            return
        self.scan = scan
        count = len(scan.files) if scan is not None else 0
        at = self.slider.value()
        if not same:
            self.shown = None
            # Of a scan that is running the newest image is the one to see.
            at = count - 1 if scan is not None and scan.is_scan and scan.finished is not True else 0
            at = self._place(count, at) if scan is not None else 0
        elif count > 1 and at == self.slider.maximum():
            at = count - 1  # and it follows, as long as the slider is at its end
        self._set_slider(count, at)
        self._read()
        if count == 1 and self.previews.count() > 1:
            self._set_slider(self.previews.count(), self._place(self.previews.count(), at))  # the layers of a stack that is known
        self._show()

    def set_box(self, box: Box | None) -> None:
        """The curve is of the pixels in this rectangle; None: there is none."""
        self.box = box
        self.picture.set_box(box)
        self.previews.set_box(box)
        self._show_curve()

    def _place(self, count: int, default: int = 0) -> int:
        """Where the slider was left for this scan. At the end of a scan that is
        running that is where the newest image is."""
        at = self._places.get(self.scan.key, default)
        return count - 1 if at < 0 else at

    def set_reading(self, on: bool) -> None:
        """No file is read while nobody looks, or while an import reads."""
        self._reads = on
        self._read()
        if on:
            self._show()

    def _read(self) -> None:
        if self._reads and self.scan is not None:
            self._read_with = self._profile()
            self.previews.choose(self.scan, self.slider.value(), self._read_with)
        else:
            self.previews.choose(None)

    def _waits(self) -> bool:
        """Whether an image could not be shown: it may be here by now."""
        files = range(len(self.scan.files)) if self.scan is not None else ()
        return any(self.previews.problem(at) is not None for at in files)

    def _is_coming(self, at: int) -> bool:
        """Whether an image that cannot be read is just being written: the newest
        one of a scan that is not finished. It is tried again for a while."""
        scan = self.scan
        if scan is None or not scan.is_scan or scan.finished is True or at != len(scan.files) - 1:
            return False
        problem = self.previews.problem(at)
        if problem is None or isinstance(problem, NotShown):
            return False
        return self._half_seen != (scan.key, scan.files[at]) or self._times < self.MOST_TIMES

    def _read_newest_again(self) -> None:
        at = self.slider.value()
        if not self._reads or not self._is_coming(at) or not self.previews.read_again(at):
            return
        newest = self.scan.key, self.scan.files[at]
        self._times = self._times + 1 if newest == self._half_seen else 1
        self._half_seen = newest

    def _set_slider(self, count: int, at: int) -> None:
        with signals_blocked(self.slider):
            self.slider.setRange(0, max(0, count - 1))
            self.slider.setPageStep(max(1, count // 10))
            self.slider.setValue(at)
        self.slider.setEnabled(count > 1)

    def _moved(self, at: int) -> None:
        if self.scan is None:
            return
        self._places[self.scan.key] = at if at < self.slider.maximum() else -1
        self.previews.look_at(at)
        self._show()

    def _came(self, key: Key, at: int) -> None:
        if self.scan is None or key != self.scan.key or not self._reads:
            return
        if len(self.scan.files) == 1 and self.previews.count() - 1 != self.slider.maximum():
            self._set_slider(self.previews.count(), self._place(self.previews.count()))  # the layers of a stack
        now = self.slider.value()
        if self.shown is None or at == now or abs(at - now) < abs(self.shown - now):
            self._show()
        if self.box is not None and not self._curve_timer.isActive():
            self._curve_timer.start()

    def _show_curve(self) -> None:
        """The curve as far as the images have been read. Where one is not, or
        cannot be, there is a gap."""
        if self.scan is not None and not self._reads:
            return  # it stays while an import reads
        shape = self.previews.shape(self.shown) if self.shown is not None else None
        fits = self.box is not None and self.scan is not None and shape in (None, self.box.shape)
        self.curve.setVisible(fits)
        self.btn_no_box.setVisible(self.box is not None and self.scan is not None)
        about = ""
        if self.box is None:
            said = "Draw a rectangle to see its spectrum." if self.picture.values is not None else ""
        elif not fits:
            said = f"The rectangle is for {self.box.width} × {self.box.height} pixels." if self.scan is not None else ""
        else:
            means = self.previews.means()
            self.curve.show_means(means)
            known, count = int(np.isfinite(means).sum()), self.previews.all_images()
            said = "Mean in the rectangle"
            if self.shown is not None and self.previews.in_file(self.shown) > 1:
                said += " of the first image of each file"
            if known < count:
                said += f", {known} of {count} images" + (" …" if self.previews.waits() else "")
            box = self.box
            about = (
                f"\nThe mean of the {box.right - box.left} × {box.bottom - box.top} measured pixels from x = {box.left}, "
                f"y = {box.top}. A gap: not read, or it cannot be read. Click on the curve to see that image."
            )
        self.lbl_curve.setText(said)
        self.lbl_curve.setToolTip(said + about)

    def _show(self) -> None:
        self._show_image()
        self._show_curve()

    def _show_image(self) -> None:
        if self.scan is None:
            self.picture.show_image(None, "Choose a scan to see its images.")
            self.lbl_image.setText("")
            self._say_header("")
            return
        now, count = self.slider.value(), self.slider.maximum() + 1
        problem = self.previews.problem(now)
        if self._is_coming(now):
            problem = None
            if not self._again.isActive():
                self._again.start(int(1000 * self.AGAIN_S))
        nearest = now if problem is not None and self.previews.image(now) is None else self.previews.nearest(now)
        found = self.previews.image(nearest) if nearest is not None else None
        self.shown = nearest if found is not None else None
        if found is not None:
            image, said = found
            self.picture.show_image(image, shape=self.previews.shape(nearest))
            running = " (running)" if self.scan.is_scan and self.scan.finished is False else ""
            waiting = running if nearest == now else f" (reading {now + 1} …)"
            self.lbl_image.setText(f"Image {nearest + 1} of {count}{waiting}")
            in_file = self.previews.in_file(nearest)
            self._say_header(f"the first of {in_file} images of this file, {said}" if in_file > 1 else said)
        elif problem is not None:
            known = isinstance(problem, NotShown)
            self.picture.show_image(None, str(problem) if known else "It cannot be shown.")
            self.lbl_image.setText(f"Image {now + 1} of {count}")
            self._say_header("" if known else str(problem) or type(problem).__name__)
        else:
            self.picture.show_image(None, "The drive does not answer." if self.previews.hangs(now) else "")
            self.lbl_image.setText(f"Reading image {now + 1} of {count} …")
            self._say_header("")

    def _say_header(self, text: str) -> None:
        self.lbl_header.setText(text)
        self.lbl_header.setToolTip(text)


# -------------------------------------------------------------- the list
SCAN_ID, STARTED, PATH, FILES, SIZE, STATE, NOTES, MARK = range(8)
TITLES = ("ScanID", "Started", "Path", "Files", "Size", "State", "Notes", "★")  # (the star is shown first)
SHOW = ("All scans", "With notes", "Marked")
ALL, WITH_NOTES, ONLY_MARKED = range(3)
MARK_KEY = "Ctrl+E"
_DISPLAY, _EDIT = Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole


class ScanModel(QAbstractTableModel):
    """The rows of the list: what the last look found, as the filter and the
    header want it. A row keeps its selection, and the note being typed in it,
    whatever comes or goes around it."""

    typed = pyqtSignal(object, str, str)  # (scan, note, the note before)
    typing = pyqtSignal(object, str, str)  # the same, in the middle of it
    marked = pyqtSignal(object, bool)  # ([(scan, what the mark was: "yes", "no" or "", its note)], on)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.scans: list[Scan] = []
        self.rows: list[Scan] = []
        self.notes: dict[Key, str] = {}
        self.marks: dict[Key, str] = {}  # "yes", or "no" where one was taken away
        self.imported: dict[Key, int] = {}
        self.held: Key | None = None  # a note is being typed there: the row stays
        self._opened = ""  # what the note said then
        self._words: list[str] = []
        self._show = ALL
        self._by, self._descending = STARTED, True

    # ................................................... what is in the list
    def show(self, scans: Sequence[Scan], notes: dict[Key, str], marks: dict[Key, str]) -> None:
        self.scans, self.notes, self.marks = list(scans), dict(notes), dict(marks)
        self._arrange()

    def set_notes(self, notes: dict[Key, str], marks: dict[Key, str]) -> None:
        if (notes, marks) != (self.notes, self.marks):
            self.notes, self.marks = dict(notes), dict(marks)
            self._arrange()

    def is_marked(self, scan: Scan) -> bool:
        return self.marks.get(scan.key) == YES

    def mark(self, scans: Iterable[Scan], on: bool) -> None:
        """Set or clear the star of these."""
        changed = [
            (scan, self.marks.get(scan.key, ""), self.notes.get(scan.key, "")) for scan in scans
            if self.is_marked(scan) != on
        ]
        self.marks.update({scan.key: YES if on else NO for scan, _mark, _note in changed})
        self.marked.emit(changed, on)
        self._arrange()

    def set_show(self, which: int) -> None:
        """All scans, or only those with a note or a star."""
        self._show = which
        self._arrange()

    def set_imported(self, imported: dict[Key, int]) -> None:
        if imported != self.imported:
            self.imported = dict(imported)
            self._arrange()

    def set_filter(self, text: str) -> None:
        self._words = composed(text).casefold().split()
        self._arrange()

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        self._by, self._descending = column, order == Qt.SortOrder.DescendingOrder
        self._arrange()

    def hold(self, key: Key | None) -> None:
        self.held, self._opened = key, self.notes.get(key, "") if key is not None else ""
        if key is None:
            self._arrange()

    def half_typed(self, text: str) -> None:
        """So far has the note come that is being typed."""
        scan = next((scan for scan in self.rows if scan.key == self.held), None)
        if scan is not None and clean(text) != clean(self._opened):
            self.typing.emit(scan, clean(text), self._opened)

    def _arrange(self) -> None:
        rows = [scan for scan in self.scans if self._fits(scan)] if self._words or self._show else list(self.scans)
        if self.held is not None and all(scan.key != self.held for scan in rows):
            rows += [scan for scan in self.rows if scan.key == self.held]
        rows.sort(key=lambda scan: (scan.started, scan.rank, scan.path), reverse=True)
        if self._by != STARTED:
            rows.sort(key=self._sort_key, reverse=self._descending)
        elif not self._descending:
            rows.reverse()
        before, keys = self.rows, [scan.key for scan in rows]
        if keys == [scan.key for scan in before]:
            self.rows = rows
            if rows:
                self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, len(TITLES) - 1))
            return
        self.layoutAboutToBeChanged.emit()
        places = {key: at for at, key in enumerate(keys)}
        kept = self.persistentIndexList()
        self.rows = rows
        self.changePersistentIndexList(kept, [
            self.index(places[key], index.column()) if (key := before[index.row()].key) in places else QModelIndex()
            for index in kept
        ])
        self.layoutChanged.emit()

    def _sort_key(self, scan: Scan):
        if self._by == SCAN_ID:
            return scan.is_scan, scan.rank
        if self._by == PATH:
            return natural(path_text(scan))
        if self._by == FILES:
            return len(scan.files)
        if self._by == SIZE:
            return scan.size
        if self._by == MARK:
            return not self.is_marked(scan)  # (the first click brings them to the top)
        return self.text(scan, self._by).casefold()

    def _fits(self, scan: Scan) -> bool:
        if self._show == WITH_NOTES and not self.notes.get(scan.key):
            return False
        if self._show == ONLY_MARKED and not self.is_marked(scan):
            return False
        texts = composed("\n".join(self.text(scan, column) for column in range(len(TITLES)))).casefold()
        return all(word in texts for word in self._words)

    def text(self, scan: Scan, column: int) -> str:
        if column == SCAN_ID:
            return scan.scan_id
        if column == STARTED:
            return started_text(scan.started)
        if column == PATH:
            return path_text(scan)
        if column == FILES:
            return str(len(scan.files))
        if column == SIZE:
            return size_text(scan.size)
        if column == STATE:
            return state_text(scan, self.imported.get(scan.key, 0))
        if column == MARK:
            return ""  # (the star is drawn)
        return " ".join(self.notes.get(scan.key, "").split())  # (Excel's line breaks)

    def row_of(self, key: Key | None) -> int:
        return next((row for row, scan in enumerate(self.rows) if scan.key == key), -1) if key is not None else -1

    # ......................................................... Qt asks for it
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008 (Qt API)
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008 (Qt API)
        return 0 if parent.isValid() else len(TITLES)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemNeverHasChildren
        return flags | Qt.ItemFlag.ItemIsEditable if index.column() == NOTES else flags

    def headerData(self, section, orientation, role=_DISPLAY):  # noqa: N802 (Qt API)
        if orientation == Qt.Orientation.Horizontal and role == _DISPLAY:
            return TITLES[section]
        return None

    def data(self, index: QModelIndex, role: int = _DISPLAY):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        scan, column = self.rows[index.row()], index.column()
        if role == _DISPLAY:
            return self.text(scan, column)
        if role == _EDIT:
            return self.notes.get(scan.key, "") if column == NOTES else self.text(scan, column)
        if role == Qt.ItemDataRole.TextAlignmentRole and column in (FILES, SIZE):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role == Qt.ItemDataRole.ForegroundRole and column == STATE and scan.is_scan:
            return QColor(tokens().success if scan.finished else tokens().warning)
        if role == Qt.ItemDataRole.BackgroundRole and self.is_marked(scan):
            return QColor(tokens().row_marked)
        if role == Qt.ItemDataRole.ForegroundRole and self.is_marked(scan):
            return QColor(tokens().text)
        if role == Qt.ItemDataRole.AccessibleTextRole and column == MARK:
            return "marked" if self.is_marked(scan) else "not marked"
        if role == Qt.ItemDataRole.ToolTipRole:
            return self._tooltip(scan, column) or None
        return None

    def _tooltip(self, scan: Scan, column: int) -> str:
        if column == MARK:
            keys = QKeySequence(MARK_KEY).toString(QKeySequence.SequenceFormat.NativeText)
            return f"Click to {'take the mark away' if self.is_marked(scan) else 'mark it'} ({keys}: all selected rows)"
        if column in (SCAN_ID, STARTED):
            last = scan.files[-1].said
            taken = last.taken if last is not None else None
            until = f" to {taken:%H:%M:%S}" if taken is not None and taken > scan.started else ""
            session = f"\nSession {scan.session}" if scan.session else ""
            which = f"{scan.scan_id}\n" if scan.is_text else ""  # (it can be longer than its column)
            return f"{which}{scan.started:%Y-%m-%d %H:%M:%S}{until}{session}"
        if column == PATH:
            return scan.folder if scan.is_scan else scan.paths[0]
        if column == FILES:
            said = []
            if scan.left_out:
                said.append(f"{scan.left_out} more files have the names of these images, but are of another kind.")
            if scan.other_kind:
                said.append(
                    f"Of another kind than the others, so not counted: {some_of([file.name for file in scan.other_kind])}."
                )
            if scan.empty:
                said.append(f"Empty, so not counted: {some_of([file.name for file in scan.empty])}.")
            if scan.no_image:
                said.append(f"No image, or damaged, so not counted: {some_of([file.name for file in scan.no_image])}.")
            if scan.missing:
                said.append(f"No file has the number {some_of(scan.missing)}.")
            return "\n".join(said)
        if column == STATE and scan.is_scan:
            said = {
                True: "A newer scan has begun, or no new file has come for a while.",
                False: "New files still come.",
                None: "athina has not watched it for long enough. It is running when a new file comes, and finished when "
                "none has come for five times as long as usual.",
            }[scan.finished]
            imported = self.imported.get(scan.key, 0)
            if imported:
                said += f"\n{imported} of its {len(scan.files)} files are in the experiment."
            return said
        return self.notes.get(scan.key, "") if column == NOTES else ""

    def setData(self, index: QModelIndex, value, role: int = _EDIT) -> bool:  # noqa: N802 (Qt API)
        if role != _EDIT or index.column() != NOTES or not index.isValid():
            return False
        scan, text = self.rows[index.row()], clean(str(value))
        # (Somebody else's text can have come since the note was opened: what was
        # not changed here must not take its place.)
        before = clean(self._opened) if scan.key == self.held else self.notes.get(scan.key, "")
        if text != before:
            self.notes[scan.key] = text
            self.typed.emit(scan, text, before)
        return True


def star(place: QRectF) -> QPolygonF:
    """A star in the middle of ``place``. (Not every font has one.)"""
    outer, middle = min(place.width(), place.height()) / 2, place.center()
    return QPolygonF([
        QPointF(
            middle.x() + outer * (0.42 if point % 2 else 1) * math.sin(point * math.pi / 5),
            middle.y() - outer * (0.42 if point % 2 else 1) * math.cos(point * math.pi / 5),
        )
        for point in range(10)
    ])


class _Cells(QStyledItemDelegate):
    """How the cells are drawn, and the field a note is typed in."""

    PAUSE_MS = 800  # after which what is typed is saved on this computer

    def __init__(self, view: ScanList) -> None:
        super().__init__(view)
        self.view = view
        self.editor: QLineEdit | None = None
        self._cell = QRect()  # where the note is
        self._pause = QTimer(self)  # in the typing
        self._pause.setSingleShot(True)
        self._pause.setInterval(self.PAUSE_MS)
        self._pause.timeout.connect(self._half_typed)

    def initStyleOption(self, option, index) -> None:  # noqa: N802 (Qt API)
        super().initStyleOption(option, index)
        if index.column() == PATH:  # both its ends tell something
            option.textElideMode = Qt.TextElideMode.ElideMiddle

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        if index.column() != MARK:
            return
        model, side = self.view.model(), min(15, option.rect.height() - 4)
        place = QRectF(0, 0, side, side)
        place.moveCenter(QRectF(option.rect).center())
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        groups = QPalette.ColorGroup
        group = groups.Active if option.state & QStyle.StateFlag.State_Active else groups.Inactive
        on_selected = option.palette.color(group, QPalette.ColorRole.HighlightedText)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if model.is_marked(model.rows[index.row()]):
            painter.setPen(QPen(on_selected, 1) if selected else Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tokens().star))
        else:
            painter.setPen(QPen(on_selected if selected else QColor(tokens().muted), 1))
        painter.drawPolygon(star(place))
        painter.restore()

    def createEditor(self, parent, _option, index) -> QWidget:  # noqa: N802 (Qt API)
        self.editor = QLineEdit(parent)
        self.editor.setFrame(False)
        self.editor.setAccessibleName("Note")
        self.editor.textChanged.connect(self._fit_editor)
        self.editor.textEdited.connect(lambda _text: self._pause.start())
        self.view.model().hold(self.view.model().rows[index.row()].key)
        return self.editor

    def _half_typed(self) -> None:
        if self.view.is_typing():
            self.view.model().half_typed(self.editor.text())

    def updateEditorGeometry(self, _editor, option, _index) -> None:  # noqa: N802 (Qt API)
        self._cell = QRect(option.rect)
        self._fit_editor()

    def _fit_editor(self) -> None:
        """A note longer than its cell takes the room of those before it while
        it is typed."""
        room = self.view.viewport().width()
        width = self.editor.fontMetrics().horizontalAdvance(self.editor.text()) + 24
        width = min(max(width, self._cell.width()), room - 8)
        right = min(self._cell.right() + 1, room)
        self.editor.setGeometry(right - width, self._cell.top(), width, self._cell.height())

    def setEditorData(self, editor, index) -> None:  # noqa: N802 (Qt API)
        if not editor.property("filled"):  # and never again: it is being typed in
            editor.setProperty("filled", True)
            editor.setText(index.data(_EDIT))

    def setModelData(self, editor, model, index) -> None:  # noqa: N802 (Qt API)
        model.setData(index, editor.text(), _EDIT)

    def destroyEditor(self, editor, index) -> None:  # noqa: N802 (Qt API)
        if editor is self.editor:
            self.editor = None
            self._pause.stop()
            # (Not now: Qt is in the middle of closing it.)
            QTimer.singleShot(0, self.view.typing_ended)
        super().destroyEditor(editor, index)


class ScanList(QTreeView):
    """The table of the scans. What is typed on a row is its note."""

    HINT = "Notes are saved as you type, and go with the stack into the experiment."
    ended_typing = pyqtSignal()

    def __init__(self, model: ScanModel) -> None:
        super().__init__()
        self.empty_text = ""
        self._was_at = 0  # how far it was scrolled sideways before a note was typed
        self.setAccessibleName("Scans")
        self.setRootIsDecorated(False)
        self.setItemsExpandable(False)
        self.setExpandsOnDoubleClick(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setAllColumnsShowFocus(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.setModel(model)
        self.cells = _Cells(self)
        self.setItemDelegate(self.cells)
        header = self.header()
        header.setSectionsMovable(False)
        header.setStretchLastSection(True)
        header.moveSection(header.visualIndex(MARK), 0)
        self.fix_star_column()
        metrics = QFontMetrics(self.font())
        for column, sample in enumerate(("ScanID___", "28 May 2026 23:28", "#0 XAS LH Fe L-edge 700 730 0.2 1/raw_", "Files___", "1.06 GB___", "finished, partly imported")):
            self.setColumnWidth(column, metrics.horizontalAdvance(sample) + 8)
        self.sort_newest_first()
        self.setSortingEnabled(True)

    def fix_star_column(self) -> None:
        self.header().setMinimumSectionSize(24)
        self.header().setSectionResizeMode(MARK, QHeaderView.ResizeMode.Fixed)
        self.setColumnWidth(MARK, 30)

    def sort_newest_first(self) -> None:
        self.header().setSortIndicator(STARTED, Qt.SortOrder.DescendingOrder)

    def model(self) -> ScanModel:
        return super().model()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().paintEvent(event)
        text = "None of the scans is like this: see Show and Filter above." if self.model().scans else self.empty_text
        if text and not self.model().rows:
            painter = QPainter(self.viewport())
            painter.setPen(QColor(tokens().muted))
            inside = self.viewport().rect().adjusted(20, 20, -20, -20)
            painter.drawText(inside, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, text)

    def set_empty_text(self, text: str) -> None:
        self.empty_text = text
        self.viewport().update()

    # ...................................................... what is chosen
    def chosen(self) -> list[Scan]:
        """The selected scans, the oldest first."""
        rows = self.model().rows
        found = [rows[index.row()] for index in self.selectionModel().selectedRows()]
        return sorted(found, key=lambda scan: (scan.started, scan.rank))

    def current(self) -> Scan | None:
        """The one whose images are shown: chosen last of those."""
        index, rows = self.currentIndex(), self.selectionModel().selectedRows()
        if not rows:
            return None
        row = index.row() if self.selectionModel().isRowSelected(index.row(), QModelIndex()) else rows[0].row()
        return self.model().rows[row]

    # ................................................................ marks
    def mark_chosen(self) -> None:
        """The key: a star on all selected rows, or on none if all have one."""
        model, chosen = self.model(), self.chosen()
        if chosen:
            with self.staying():
                model.mark(chosen, not all(model.is_marked(scan) for scan in chosen))

    def _is_star_clicked(self, event) -> bool:
        """A click on a star is for that one alone. The selection stays."""
        index = self.indexAt(event.position().toPoint())
        plain = event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier
        if not (plain and index.isValid() and index.column() == MARK):
            return False
        scan = self.model().rows[index.row()]
        self.take_typed()
        with self.staying():
            self.model().mark([scan], not self.model().is_marked(scan))
        return True

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self._is_star_clicked(event):
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self._is_star_clicked(event):
            super().mouseDoubleClickEvent(event)

    # ................................................................ notes
    def is_typing(self) -> bool:
        return self.cells.editor is not None and not sip.isdeleted(self.cells.editor)

    def edit_note(self) -> None:
        self.edit(self.currentIndex(), QAbstractItemView.EditTrigger.EditKeyPressed, None)

    def edit(self, index, trigger=None, event=None):
        """What is typed on a row goes into its note, whichever cell was
        clicked: after what is there, so that no key takes a note away."""
        triggers = QAbstractItemView.EditTrigger
        if trigger is None:
            return super().edit(index)
        if trigger == triggers.DoubleClicked and index.column() != NOTES:
            return False
        if trigger not in (triggers.DoubleClicked, triggers.EditKeyPressed, triggers.AnyKeyPressed):
            was_typing = self.is_typing()
            opened = super().edit(index, trigger, event)
            if self.is_typing() and not was_typing:  # with Tab from the row before
                self.cells.editor.setCursorPosition(len(self.cells.editor.text()))
            return opened
        note = index.siblingAtColumn(NOTES)
        # (A row that has the keyboard and is not selected does not look like it.)
        if not note.isValid() or not self.selectionModel().isRowSelected(note.row(), QModelIndex()):
            return False
        if self.is_typing():
            return super().edit(note, trigger, event)
        self._was_at = self.horizontalScrollBar().value()
        self.selectionModel().setCurrentIndex(note, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.scrollTo(note)
        opened = super().edit(note, triggers.EditKeyPressed, None)
        if self.is_typing():
            self.cells.editor.setCursorPosition(len(self.cells.editor.text()))  # (Qt had selected all)
            if trigger == triggers.AnyKeyPressed and event is not None:
                QApplication.sendEvent(self.cells.editor, event)
        return opened

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if QKeySequence(event.keyCombination()) == QKeySequence(MARK_KEY):
            self.mark_chosen()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2) and not self.is_typing():
            self.edit_note()
            return
        # A blank that is typed with no row chosen is no choice of a row: Qt
        # selected the one that last had the keyboard, and the words after
        # the blank became its note. (Ctrl+Space is Qt's key for selecting
        # that row. With Alt the blank is typed: AltGr, still held after an @,
        # is Ctrl+Alt on Windows.)
        held = event.modifiers()
        typed = bool(held & Qt.KeyboardModifier.AltModifier) or not held & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
        )
        if event.key() == Qt.Key.Key_Space and typed and not self.is_typing():
            index = self.currentIndex()
            if not index.isValid() or not self.selectionModel().isRowSelected(index.row(), QModelIndex()):
                event.accept()
                return
        # A sign typed with Option (Mac) or AltGr (Ctrl+Alt on Windows), [ or @ on many keyboards, begins a note
        # like any other key: Qt's list takes no text from a key with Alt or Ctrl held.
        alt, ctrl = bool(held & Qt.KeyboardModifier.AltModifier), bool(held & Qt.KeyboardModifier.ControlModifier)
        with_option = alt and ctrl == (sys.platform != "darwin") and not held & Qt.KeyboardModifier.MetaModifier
        if with_option and event.text().strip() and event.text().isprintable() and not self.is_typing():
            self.edit(self.currentIndex(), QAbstractItemView.EditTrigger.AnyKeyPressed, event)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyboardSearch(self, search: str) -> None:  # noqa: N802 (Qt API)
        """What is typed here is a note, never a search: Qt's search moved the
        keyboard, unseen, to a scan whose ScanID begins with the keys."""

    def currentChanged(self, current, previous) -> None:  # noqa: N802 (Qt API)
        super().currentChanged(current, previous)
        # (Qt turns it off on a cell that cannot be edited: an é of two keys.)
        self.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, current.isValid())

    def take_typed(self) -> None:
        """The note that is being typed counts as it stands."""
        if self.is_typing():
            editor = self.cells.editor
            self.commitData(editor)
            self.closeEditor(editor, QStyledItemDelegate.EndEditHint.NoHint)

    def typing_ended(self) -> None:
        if not self.is_typing():
            self.horizontalScrollBar().setValue(self._was_at)
            with self.staying():
                self.model().hold(None)
            self.ended_typing.emit()

    @contextmanager
    def staying(self):
        """What is in sight stays there while rows come above it; at the top of
        the list the new ones come into sight."""
        bar = self.verticalScrollBar()
        top = self.indexAt(QPoint(1, 1))
        place = QPersistentModelIndex(top) if top.isValid() and bar.value() > bar.minimum() else None
        row, value = top.row(), bar.value()
        yield
        if place is not None and place.isValid() and place.row() != row:
            self.executeDelayedItemsLayout()
            by_row = self.verticalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerItem
            bar.setValue(value + (place.row() - row) * (1 if by_row else self.rowHeight(QModelIndex(place))))


# ------------------------------------------------------------- the window
def why_no_path(text: str) -> str:
    """Of what was typed for the folder and is no path on this computer."""
    if re.match(r"[A-Za-z][A-Za-z0-9+.-]+://|\\\\", text):
        where = "in the Finder (Go > Connect to Server), then choose the folder below /Volumes" if sys.platform == "darwin" else (
            "first, then choose the folder"
        )
        return f"This is the address of a server: connect to it {where}."
    if is_foreign(text):
        return "This is a folder of another computer. Choose the one where the data are here."
    return "This is not the whole path of a folder. Type it from the beginning, or choose the folder."


class ScanWindow(QMainWindow):
    """The scans of a folder, their notes and their images."""

    TOLD_MS = 20_000  # what was done stays to be read for so long

    def __init__(self, context: ScanContext, look_seconds: int, parent=None, *, rules: Rules = MAXPEEM) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.context, self.settings = context, app_settings()
        self.rules = rules  # which files are a scan
        self.folder = ""
        self.notes: Notes | None = None
        self.setWindowTitle("Scan List")
        self.resize(1200, 480)

        central = QWidget()
        layout = QVBoxLayout(central)
        top = QHBoxLayout()
        self.edit_folder = QLineEdit()
        self.edit_folder.setAccessibleName("Folder")
        self.edit_folder.setPlaceholderText("The folder with your data")
        self.edit_folder.setMinimumWidth(90)
        self.btn_choose = QPushButton("Choose…")
        self.btn_refresh = QPushButton("Refresh")
        self.chk_look = QCheckBox()
        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("Filter")
        self.edit_filter.setAccessibleName("Filter")
        self.edit_filter.setToolTip("Rows with all these words, in whatever columns")
        self.edit_filter.setClearButtonEnabled(True)
        self.edit_filter.setMinimumWidth(70)
        self.edit_filter.setMaximumWidth(130)
        self.cmb_show = QComboBox()
        self.cmb_show.addItems(SHOW)
        self.cmb_show.setAccessibleName("Show")
        self.cmb_show.setToolTip("All scans, only those with a note, or only those with a star")
        top.addWidget(QLabel("Folder"))
        top.addWidget(self.edit_folder, 1)
        for widget in (self.btn_choose, self.btn_refresh, self.chk_look, QLabel("Show"), self.cmb_show, self.edit_filter):
            top.addWidget(widget)
        layout.addLayout(top)

        self.model = ScanModel(self)
        self.list = ScanList(self.model)
        self.preview = Preview(context.profile)
        body = QHBoxLayout()
        body.addWidget(self.list, 1)
        body.addWidget(self.preview)
        layout.addLayout(body, 1)

        bottom = QHBoxLayout()
        self.btn_macro = QPushButton("Run Macro ▾")
        self.btn_macro.setToolTip("Give the files of the scan to one of your macros")
        self.btn_export = QPushButton("Export ▾")
        self.btn_export.setToolTip("The rows that are shown, as a summary to print or as a table")
        self.lbl_state = ElidedLabel()
        self.btn_import = QPushButton()
        set_button_role(self.btn_import, "primary", padding="3px 14px")
        self.btn_import.setToolTip("One dataset in the current data folder, its images in the order of time")
        bottom.addWidget(self.btn_macro)
        bottom.addWidget(self.btn_export)
        bottom.addSpacing(6)
        bottom.addWidget(self.lbl_state, 1)
        bottom.addWidget(self.btn_import)
        layout.addLayout(bottom)
        self.setCentralWidget(central)
        # With a button in focus the next letters would be commands of athina.
        for button in (
            self.btn_choose, self.btn_refresh, self.btn_macro, self.btn_export, self.btn_import, self.chk_look, self.cmb_show,
        ):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._fix_widths()

        self._trouble_drive = ""
        self._trouble_notes = ""
        self._told = ""
        self._told_of_letters = False
        self._progress = ""  # of a look that takes long
        self._elsewhere: list[str] = []  # folders with notes that are not shown here
        self._of_nothing: list[Note] = []  # notes whose files are not there
        self._told_timer = QTimer(self)
        self._told_timer.setSingleShot(True)
        self._told_timer.timeout.connect(lambda: self.tell(""))
        self._experiment = 0  # one more with each change of its datasets
        self._sources: tuple[int, list[Path]] = (-1, [])  # the files they are from, as of which change
        self._last_look: tuple[datetime, Look] | None = None

        self.looker = Looker(look_seconds, self)
        self.looker.looked.connect(self._looked)
        self.looker.partly.connect(self._show_look)
        self.looker.failed.connect(self._look_failed)
        self.looker.hangs.connect(self._drive_hangs)
        self.looker.goes_on.connect(lambda folders: self._say_progress(f"Looking… {folders} folders so far."))
        self._writer = OneAtATime("pyathina-scan-notes", Notes.write, self._notes_written, self)
        self._again = OneAtATime("pyathina-scan-notes-again", Notes.look_again, self._notes_written, self)
        self._again_soon: set[Notes] = set()  # (looked at also when closed or in another folder by then)
        self._marker = OneAtATime("pyathina-scan-marks", self._find_imported, self._mark_imported, self)
        self._mark_timer = QTimer(self)
        self._mark_timer.setSingleShot(True)
        self._mark_timer.setInterval(150)
        self._mark_timer.timeout.connect(lambda: self._marker.ask("marks"))

        self.set_look_seconds(look_seconds)
        self.chk_look.setChecked(self.settings.value(LOOK_KEY, "true") in (True, "true"))
        self._restore_columns()
        self.btn_choose.clicked.connect(self._choose_folder)
        self.btn_refresh.clicked.connect(self.refresh)
        self.edit_folder.returnPressed.connect(lambda: self.set_folder(self.edit_folder.text()))
        self.edit_folder.editingFinished.connect(self._folder_left)
        self.chk_look.toggled.connect(self._look_toggled)
        self.edit_filter.textChanged.connect(self._filter)
        self.cmb_show.currentIndexChanged.connect(self._show_only)
        self.list.selectionModel().selectionChanged.connect(lambda *_: self._selection_changed())
        self.list.selectionModel().currentChanged.connect(lambda *_: self._selection_changed())
        self.list.doubleClicked.connect(self._double_clicked)
        self.list.ended_typing.connect(lambda: self.notes is not None and self.notes.typing_ended())
        self.model.typed.connect(self._note_typed)
        self.model.typing.connect(lambda scan, text, before: self.notes.being_typed(scan, text, before))
        self.model.marked.connect(self._scans_marked)
        self.btn_import.clicked.connect(self.import_chosen)
        self.btn_export.clicked.connect(self._show_export_menu)
        self.btn_macro.clicked.connect(self._show_macros_menu)
        self.set_folder(str(self.settings.value(FOLDER_KEY, "") or ""), look=False)
        self._selection_changed()
        (self.list if self.folder else self.edit_folder).setFocus()

    def _fix_widths(self) -> None:
        """No text that changes may move anything in the window."""
        for button, texts in ((self.btn_import, ("Import as Stack", "Import 88 Datasets")), (self.chk_look, ("Look every 3600 s",))):
            widths = []
            for text in texts:
                button.setText(text)
                widths.append(button.sizeHint().width())
            button.setFixedWidth(max(widths) + 4)

    # ........................................................... the folder
    def _choose_folder(self) -> None:
        folder = self.context.choose_folder(self, self.folder)
        if folder:
            self.set_folder(folder)

    def _folder_left(self) -> None:
        """What was typed counts, but not while the window goes behind another
        one, where the path is looked up perhaps."""
        if self.isActiveWindow():
            self.set_folder(self.edit_folder.text(), again=False)

    def set_folder(self, folder: str, *, look: bool = True, again: bool = True) -> None:
        """Show the scans in this folder. ``again``: look once more where it is
        the one that is shown."""
        folder = without_quotes(folder)
        if folder.casefold().startswith("file:"):
            folder = QUrl(folder).toLocalFile()
        folder = os.path.expanduser(folder)
        if folder and not os.path.isabs(folder):
            # (Taken for a folder in the one athina was started from, it became a
            # path that nobody had typed.) It stays there to be put right.
            self.tell(why_no_path(folder))
            return
        folder = os.path.abspath(folder) if folder else ""
        if folder == self.folder and self.notes is not None:
            self.edit_folder.setText(folder)
            if look and again:
                self.refresh()
            return
        if not self.settle(elsewhere=True):
            self.edit_folder.setText(self.folder)
            return
        self.folder = folder
        self.edit_folder.setText(folder)
        self.edit_folder.setToolTip(folder)
        self.settings.setValue(FOLDER_KEY, folder)
        self._trouble_drive = self._trouble_notes = self._progress = ""
        self._elsewhere, self._of_nothing = [], []
        self._told_of_letters = False
        self._last_look = None
        self.preview.previews.leave_folder()
        self.tell("")
        # Excel wants a semicolon where the comma is the decimal sign.
        delimiter = ";" if QLocale.system().decimalPoint() == "," else ","
        letters = letters_of(QLocale.system().name())
        local = self.context.local_notes
        self.notes = Notes(folder, local, self.rules, delimiter=delimiter, letters=letters) if folder else None
        self.model.show([], {}, {})
        self._selection_changed()
        self.list.set_empty_text("Looking…" if folder else "Choose the folder with your data.")
        self.looker.set_folder(Finder(folder, self.rules) if folder else None, self.notes)
        if not look or not self.isVisible():
            self.looker.stop()

    def set_rules(self, rules: Rules) -> None:
        """Preferences > Scan List > File names of a scan. The list stays until
        the look with the new ones has ended; so does a note that is being typed."""
        if rules == self.rules:
            return
        self.rules = rules
        if self.notes is None:
            return
        self.notes.rules = self.notes.marks.rules = rules
        self.looker.set_folder(Finder(self.folder, rules, before=self.looker.finder), self.notes)
        if not self.isVisible():
            self.looker.stop()

    def refresh(self) -> None:
        """Look through everything at once."""
        if self.edit_folder.text().strip() not in (self.folder, ""):
            self.set_folder(self.edit_folder.text())
            return
        self.list.take_typed()
        self.tell("")
        self.looker.look(everything=True)

    # ........................................................... the looks
    def set_look_seconds(self, seconds: int) -> None:
        """Preferences > Scan List > Look for new scans every."""
        self.chk_look.setText(f"Look every {seconds} s")
        self.chk_look.setToolTip("While this window is open. The time is in Preferences > Scan List.")
        self.looker.set_seconds(seconds)

    def _look_toggled(self, on: bool) -> None:
        self.settings.setValue(LOOK_KEY, on)
        self._set_looking()

    def _set_looking(self) -> None:
        self.looker.set_on(self.chk_look.isChecked() and self.isVisible() and not self.isMinimized())

    def _looked(self, look: Look) -> None:
        self._last_look = datetime.now(), look
        self._trouble_drive = self._progress = ""
        self._show_look(look)
        self.list.set_empty_text("There are no images in this folder.")
        scans = sum(scan.is_scan for scan in look.scans)
        found = (
            f"Looked at {self._last_look[0]:%H:%M:%S}: {scans} scans and {len(look.scans) - scans} single images in "
            f"{look.folders} folders."
        )
        if look.unreadable:
            some = ", ".join(look.unreadable[:12]) + (", …" if len(look.unreadable) > 12 else "")
            found += f"\nThese could not be read: {some}"
        self.btn_refresh.setToolTip(found)
        if look.unreadable and self.looker.is_awaited:
            count = len(look.unreadable)
            self.tell(f"{'A folder' if count == 1 else f'{count} folders'} could not be read. (Point at Refresh to see which.)")
        self._elsewhere = look.other_notes
        self._of_nothing = [] if look.unreadable else self.notes.of_nothing(*self._started(look.scans))
        back, self.notes.put_back = self.notes.put_back + self.notes.marks.put_back, []
        self.notes.marks.put_back, self.notes.marks.gone = [], []
        if any(without_letters(note.before, note.text) for note in back):
            self.tell(f"{NOTES_NAME} was saved without some letters, and yours are put back. From Excel, save it as “CSV UTF-8”.")
        elif back:
            self.tell(f"{NOTES_NAME} was saved with older notes, by Excel perhaps. Yours are put back.")
        gone, self.notes.gone = self.notes.gone, []
        if gone:
            more = f" and {len(gone) - 1} more" if len(gone) > 1 else ""
            self.tell(
                f"Gone from {NOTES_NAME} once more, and not put back: “{gone[0].text}”{more}. Still on this computer, in "
                f"{self.context.local_notes.path}"
            )
        if not (back or gone):
            self._say_of_letters()
        if self.notes.unreadable:
            self._trouble_notes = f"{NOTES_NAME} cannot be read: {self.notes.unreadable}."
        elif not self.notes.waits():
            self._trouble_notes = ""
        self._refresh_state()
        if not self.notes.unreadable:
            self.tell_notes()
        self._marker.ask("marks")
        if self.notes.waits():  # perhaps they can be written by now
            self._writer.ask(self.notes)

    @staticmethod
    def _started(scans: Iterable[Scan]) -> tuple[list[Key], Callable[[Key], str]]:
        """What tells to which scan a note belongs."""
        by_key = {scan.key: scan for scan in scans}
        return list(by_key), lambda key: started_of(by_key[key])

    def _texts(self, scans: Iterable[Scan]) -> tuple[dict[Key, str], dict[Key, str]]:
        """The notes and the marks on these."""
        which = self._started(scans)
        return self.notes.texts(*which), self.notes.marks.texts(*which)

    def _show_look(self, look: Look) -> None:
        self.notes.set_series(look.scans)
        with self.list.staying():
            self.model.show(look.scans, *self._texts(look.scans))
        self._selection_changed()
        self._refresh_state()

    def _look_failed(self, why: str) -> None:
        """The list stays as it was, and looking goes on."""
        self._progress = ""
        since = f" The list is from {self._last_look[0]:%H:%M}." if self._last_look else ""
        self.list.set_empty_text("No scans to show.")
        self._say_of_drive(why + since)

    def _drive_hangs(self, seconds: int) -> None:
        self._say_of_drive(f"The drive has not answered for {seconds} s." if seconds else "")

    def _say_progress(self, text: str) -> None:
        self._progress = text
        self._refresh_state()

    def _say_of_drive(self, trouble: str) -> None:
        if trouble and not self._trouble_drive:
            self.tell("")  # it takes the place of what was done before
        self._trouble_drive = trouble
        self._refresh_state()

    def experiment_changed(self) -> None:
        """Datasets came or went: which scans they are from is looked up anew."""
        self._experiment += 1
        if self.isVisible():
            self._mark_timer.start()

    def _find_imported(self, _marks) -> dict[Key, int]:
        """(In a thread: the paths are looked up on the drive.)"""
        now, (known, sources) = self._experiment, self._sources
        for _attempt in range(3):
            if known == now:
                break
            try:
                sources, known = list(self.context.sources()), now
                self._sources = now, sources
            except RuntimeError:  # a dataset was just changing
                continue
        return imported_files(list(self.model.scans), sources)

    def _mark_imported(self, _marks, imported: dict[Key, int] | None) -> None:
        if imported is not None:
            with self.list.staying():
                self.model.set_imported(imported)

    # ............................................................ the list
    def _filter(self, text: str) -> None:
        self.model.set_filter(text)
        self._selection_changed()
        self._refresh_state()

    def _show_only(self, which: int) -> None:
        self.model.set_show(which)
        self._selection_changed()
        self._refresh_state()

    def _selection_changed(self) -> None:
        chosen = self.list.chosen()
        count, scans = len(chosen), sum(scan.is_scan for scan in chosen)
        if count > 1:
            what = "Stacks" if scans == count else "Images" if not scans else "Datasets"
            self.btn_import.setText(f"Import {count} {what}" if count < 100 else f"Import {what}")
        else:
            self.btn_import.setText("Import as Stack" if scans or not chosen else "Import Image")
        self.btn_import.setEnabled(bool(chosen))
        self.btn_macro.setEnabled(bool(chosen))
        self.btn_export.setEnabled(bool(self.model.rows))
        if self.looker.finder is not None:
            self.looker.finder.watched = tuple(scan.paths[0] for scan in chosen if not scan.is_scan)
        self.preview.choose(self.list.current())

    def _double_clicked(self, index: QModelIndex) -> None:
        # (With Cmd or Ctrl held, the first click took the row out of the
        # selection: the others are not what was double-clicked.)
        if index.column() != NOTES and self.list.selectionModel().isRowSelected(index.row(), QModelIndex()):
            self.import_chosen()

    def import_chosen(self) -> None:
        self.list.take_typed()
        chosen = [(scan, self.model.notes.get(scan.key, "")) for scan in self.list.chosen()]
        if chosen:
            self.context.import_scans(chosen)

    # .............................................................. macros
    def _macros_menu(self) -> QMenu:
        """The macros that take the files of as many scans as are chosen."""
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        chosen = self.list.chosen()
        for name, text in self.context.macros(len(chosen)):
            entry = add_menu_entry(menu, f"{name}…")
            entry.setToolTip(text)
            entry.triggered.connect(lambda _on=False, name=name: self.context.run_macro(name, chosen))
        if menu.isEmpty():
            add_menu_entry(menu, "My Macros…").triggered.connect(lambda _on=False: self.context.show_macros())
        return menu

    def _show_macros_menu(self) -> None:
        self.list.take_typed()
        menu = self._macros_menu()
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.btn_macro.mapToGlobal(QPoint(0, self.btn_macro.height())))

    # .............................................................. export
    def _export_menu(self) -> QMenu:
        """For the rows that are shown, or for the selected ones where there are
        several."""
        menu, chosen = QMenu(self), {scan.key for scan in self.list.chosen()}
        rows = [scan for scan in self.model.rows if len(chosen) < 2 or scan.key in chosen]
        what = f" of {len(rows)} Selected Rows" if len(chosen) > 1 else ""
        for kind, text in (("PDF", f"PDF{what}…"), ("CSV", f"Table{what} (CSV)…")):
            add_menu_entry(menu, text).triggered.connect(lambda _on=False, kind=kind: self._export(kind, rows))
        return menu

    def _export(self, kind: str, scans: list[Scan]) -> None:
        model = self.model
        rows = [
            Row(scan, model.text(scan, STATE), model.notes.get(scan.key, ""), model.is_marked(scan)) for scan in scans
        ]
        self.context.export(kind, self.folder, rows, len(model.scans))

    def _show_export_menu(self) -> None:
        self.list.take_typed()
        menu = self._export_menu()
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.btn_export.mapToGlobal(QPoint(0, self.btn_export.height())))

    # ............................................................... notes
    def _scans_marked(self, scans: list[tuple[Scan, str, str]], on: bool) -> None:
        self.notes.mark(scans, on)
        self.tell_notes(typed=True, emptied=not on)
        self._say_of_notes()
        self._selection_changed()
        self._writer.ask(self.notes)

    def _note_typed(self, scan: Scan, text: str, before: str) -> None:
        self.notes.type(scan, text, before)
        self.tell_notes(typed=True, emptied=bool(before) and not text)
        self._say_of_notes()
        self._writer.ask(self.notes)

    def _look_again_soon(self, notes: Notes) -> None:
        if notes in self._again_soon:
            return
        self._again_soon.add(notes)
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: (self._again_soon.discard(notes), self._again.ask(notes), timer.deleteLater()))
        timer.start(int(1000 * notes.AGAIN_S))

    def _notes_written(self, notes: Notes, _done: bool | None) -> None:
        if notes.was_just_written():
            self._look_again_soon(notes)
        if notes is not self.notes:  # of the folder before
            if notes.trouble():
                self.tell(f"The notes on {Path(notes.folder).name or notes.folder} stay on this computer: {notes.trouble()}.")
            return
        both, notes.kept_both = notes.kept_both, []
        if both:
            self.tell(f"Somebody else has changed this note, too, and both texts are kept: {both[0].text}")
        with self.list.staying():
            self.model.set_notes(*self._texts(self.model.scans))
        self.tell_notes()
        self._say_of_notes()
        if not both:
            self._say_of_letters()

    def _say_of_letters(self) -> None:
        """Once, when the file has come to have two kinds of letters."""
        mixed = self.notes.is_mixed or self.notes.marks.is_mixed  # (a star is written after the notes)
        if mixed and not self._told_of_letters:
            self.tell(f"{NOTES_NAME} has two kinds of letters now: athina reads both, but Excel shows some of them wrong.")
        self._told_of_letters = mixed

    def tell_notes(self, typed: bool = False, emptied: bool = False) -> None:
        """What the notes are now, for the experiment's copy of them."""
        if self.notes is not None:
            self.context.notes_are(self.notes.folder, self.notes.all(), typed, emptied)

    def _say_of_notes(self) -> None:
        """Where the notes are when they are not in the folder."""
        trouble = why = self.notes.trouble()
        if why and self.notes.is_nowhere():
            trouble = f"A note is not saved: {why}, and it cannot be kept on this computer. Leave this window open."
        elif why:
            trouble = f"The notes stay on this computer: {why}."
        if trouble and not self._trouble_notes:
            self.tell("")
        self._trouble_notes = trouble
        self._refresh_state()

    def settle(self, *, quitting: bool = False, elsewhere: bool = False) -> bool:
        """Before the window goes, or athina, or before it shows another folder
        (``elsewhere``): False when a note is saved nowhere and the user wants to
        stay for it."""
        self.list.take_typed()
        if self.notes is None:
            return True
        if not self.notes.keep_again():
            # Nothing else has it: this is the one time to wait for the drive.
            self._writer.ask(self.notes)
            self._writer.running[self.notes].join(3.0)
            return not self.notes.is_nowhere() or self._leave_unsaved(elsewhere)
        if self.notes.waits() and self.notes not in self._writer.running:
            self._writer.ask(self.notes)
        if quitting and self.notes in self._writer.running and not self._trouble_drive:
            # It is safe on this computer. But others see it only in the folder,
            # where it is in a moment.
            self._writer.running[self.notes].join(1.0)
        return True

    def _leave_unsaved(self, elsewhere: bool) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("A note could not be saved, neither in the folder nor on this computer.")
        when = "you go to another folder" if elsewhere else "this window closes"
        box.setInformativeText(f"{self.lbl_state.text()}\nWhat you typed is lost when {when}.")
        stay = box.addButton("Stay Here" if elsewhere else "Keep Open", QMessageBox.ButtonRole.RejectRole)
        away = box.addButton("Go On Without It" if elsewhere else "Close Without Saving", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(stay)
        run_dialog(box)
        return box.clickedButton() is away

    # ..................................................... the line below
    def tell(self, text: str) -> None:
        """Say what was done, for a while."""
        self._told = text
        self._told_timer.start(self.TOLD_MS) if text else self._told_timer.stop()
        self._refresh_state()

    def _refresh_state(self) -> None:
        trouble = " ".join(text for text in (self._trouble_notes, self._trouble_drive) if text)
        elsewhere = ""
        if self._elsewhere:
            more = f" and {len(self._elsewhere) - 1} more" if len(self._elsewhere) > 1 else ""
            elsewhere = f"There are notes in {self._elsewhere[0]}{more}, too: choose that folder to see them."
        elif self._of_nothing:
            count = len(self._of_nothing)
            some = "A note is" if count == 1 else f"{count} notes are"
            why = "that are not here now, renamed perhaps"
            if self.rules != MAXPEEM or any(note.is_text or self.notes.is_in_a_scan(note) for note in self._of_nothing):
                why = (
                    "that are not in the list as such: renamed, part of a scan now, or read in another way now "
                    "(Preferences > Scan List)"
                )
            elsewhere = f"{some} on files {why}. (Point here to see {'it' if count == 1 else 'them'}.)"
        hidden = ""
        if away := len(self.model.scans) - len(self.model.rows):
            hidden = f"{len(self.model.rows)} of {len(self.model.scans)} rows are shown, {away} hidden by Show or Filter."
        text = self._told or trouble or self._progress or hidden or elsewhere or ScanList.HINT
        set_label_role(self.lbl_state, "warning" if trouble and not self._told else "hint")
        self.lbl_state.setText(" ".join(text.split()))
        where = ""
        if self._trouble_notes:
            where = f"\nThey are in {self.context.local_notes.path}, and go into {NOTES_NAME} in the folder as soon as it can be written."
        elif self.notes is not None and not trouble:
            where = f"\nThey are in {NOTES_NAME} in the folder."
            if text == elsewhere and not self._elsewhere:
                where += "".join(f"\n{note.path}: {note.text}" for note in self._of_nothing[:12])
        self.lbl_state.setToolTip(text + where)

    # ........................................................ the window
    def threads(self) -> list[threading.Thread]:
        """Those that may still be at work."""
        found = [
            *self.looker.threads, *self.preview.previews.threads, *self._writer.running.values(), *self._again.running.values(),
            *self._marker.running.values(),
        ]
        return [thread for thread in found if thread.is_alive()]

    def refresh_look(self) -> None:
        """The theme has changed."""
        self.list.viewport().update()
        self.preview.picture.update()
        apply_plot_theme(self.preview.curve)

    def _save_columns(self) -> None:
        self.settings.setValue(COLUMNS_KEY, bytes(self.list.header().saveState().toHex()).decode("ascii"))

    def _restore_columns(self) -> None:
        def saved(key: str) -> QByteArray:
            return QByteArray.fromHex(str(self.settings.value(key, "") or "").encode("ascii", "replace"))

        state, before = saved(COLUMNS_KEY), saved(COLUMNS_BEFORE_KEY)
        if not state.isEmpty() and self.list.header().restoreState(state):
            self.list.header().setStretchLastSection(True)
            self.list.fix_star_column()
            self.list.sort_newest_first()
        elif not before.isEmpty():  # the widths of an older athina, which had no star
            header = QHeaderView(Qt.Orientation.Horizontal, self)
            header.setModel(QStandardItemModel(0, MARK, header))
            if header.restoreState(before):
                for column in range(NOTES):
                    self.list.setColumnWidth(column, header.sectionSize(column))
            header.deleteLater()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        if event.spontaneous():
            return
        self.preview.set_reading(True)
        self._set_looking()
        self.looker.look(everything=False)  # with the tick off, too: it was opened to see them
        self.experiment_changed()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().hideEvent(event)
        if not event.spontaneous():
            self.looker.set_on(False)
            self.looker.stop()
            self.preview.set_reading(False)
            self._save_columns()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "looker"):
            self._set_looking()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self.settle():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = [
    "Looker", "OneAtATime", "Preview", "Previews", "Row", "ScanContext", "ScanList", "ScanModel", "ScanWindow", "read_small",
    "small_image", "star",
]
