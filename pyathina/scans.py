"""The scans in a data folder, for File > Scan List… (:mod:`pyathina.scan_window`):
which files are one scan, whether it is finished, and the notes on it.

A beamline saves the images of a series one by one, each in a file of its own
with the ScanID in its name:

* ``20260612_101530-20260610-0390.dat``: the time of the image, the date of the
  session, the ScanID;
* ``20260428_092010-20260428-0019-000032.dat``: one time for the whole series,
  the date of the session, the ScanID and a running number.

ScanIDs begin anew with each session, and a folder can hold several scans. What
a folder is called is shown and never interpreted: everybody names them
differently.

* :class:`Finder` looks through the folder, again and again, and gives its scans
  (:class:`Scan`). It is made for a thread, and for a drive that is slow or gone.
* :func:`is_finished` decides whether a scan is finished, and nothing else does.
* :class:`Notes` keeps what is typed in the list in "ScanNotes.csv" there.

Nothing here writes to a data file, renames or deletes one, and nothing here
needs Qt.
"""

from __future__ import annotations

import codecs
import csv
import errno
import heapq
import json
import locale
import logging
import os
import re
import stat
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import cached_property, lru_cache
from io import StringIO
from pathlib import Path
from time import monotonic
from typing import NamedTuple

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

from pyathina import cloud_files, file_formats
from pyathina.experiment import format_size
from pyathina.file_checks import whole_path
from pyathina.formatting import composed, storable
from pyathina.igor_io import head_is_profile
from pyathina.settings import SETTINGS_FILE_ENV
from pyathina.stxm_hdr import STXM_HEADER_SUFFIX, head_is_stxm
from pyathina.text_spectra import head_is_elmitec

LOGGER = logging.getLogger(__name__)

# Which scan it is, or which single image: its path from the chosen folder, its
# session and its ScanID, as numbers (None without). Excel makes 390 of 0390.
Key = tuple[str, int | None, int | None]


# ------------------------------------------------------------- the files
class ScanName(NamedTuple):
    """What the name of a scan's file says."""

    taken: datetime  # the time of the image, or of the whole series
    session: str
    scan_id: str
    number: int  # the running number; -1 without


_SCAN_NAME = re.compile(r"([0-9]{8})_([0-9]{6})-([0-9]{8})-([0-9]+)(?:-([0-9]+))?")


@lru_cache(maxsize=256)
def _is_date(digits: str) -> bool:
    try:
        datetime(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return False
    return True


def scan_name(name: str) -> ScanName | None:
    """What the name of a file says, if it is one of a scan's."""
    found = _SCAN_NAME.fullmatch(name.rpartition(".")[0])
    if found is None:
        return None
    day, clock, session, scan_id, number = found.groups()
    hour, minute, second = int(clock[:2]), int(clock[2:4]), int(clock[4:])
    if not (_is_date(day) and _is_date(session) and hour < 24 and minute < 60 and second < 60):
        return None
    taken = datetime(int(day[:4]), int(day[4:6]), int(day[6:]), hour, minute, second)
    return ScanName(taken, session, scan_id, int(number) if number else -1)


@dataclass(frozen=True)
class ImageFile:
    """A file as its folder lists it."""

    name: str
    size: int
    modified: float  # by the clock of the drive
    said: ScanName | None = None  # by its name

    @property
    def order(self) -> tuple:
        """In the order of time: by the names, which have it from the instrument."""
        taken, number = (self.said.taken, self.said.number) if self.said else (datetime.min, -1)
        return taken, number, self.name


# The hours that come twice when summer time ends, by weekday (6 is Sunday): that
# from two to three in most of Europe, elsewhere one between 23 and four o'clock.
_TWICE = {(5, 23), (6, 0), (6, 1), (6, 2), (6, 3)}


def _in_order(files: Iterable[ImageFile]) -> list[ImageFile]:
    """The files of a scan in the order of time.

    The night summer time ends the clock on the wall, and the names with it, go
    back by an hour. The times of the files go on: all that came first are ahead
    of them by an hour more than all that came later. Where just that is so, in
    whatever time zone, it is the order. But files that were copied, or saved
    again, have times that tell nothing: so only in an hour that a clock on the
    wall can have twice, in the night to a Sunday."""
    files = sorted(files, key=lambda file: file.order)
    if all(later.modified > one.modified - 2 for one, later in zip(files, files[1:])):
        return files
    written = sorted(files, key=lambda file: file.modified)
    ahead = [(file.said.taken - datetime(1970, 1, 1)).total_seconds() - file.modified for file in written]
    at = next((at for at in range(1, len(ahead)) if ahead[at - 1] - ahead[at] > 1800), 0)
    first, then = ahead[:at], ahead[at:]
    if not at or max(max(first) - min(first), max(then) - min(then), abs(min(first) - min(then) - 3600)) > 120:
        return files
    last, begins = max(file.said.taken for file in written[:at]), min(file.said.taken for file in written[at:])
    twice = last.replace(minute=0, second=0)  # the hour that came again
    if not twice <= begins < last or (twice.weekday(), twice.hour) not in _TWICE:
        return files
    return [file for some in (written[:at], written[at:]) for file in sorted(some, key=lambda file: file.order)]


def may_be_image(name: str) -> bool:
    """Whether athina imports a file of this name as an image. (One of a
    download that goes on ends otherwise: ``scan.dat.part``.)"""
    return not name.startswith((".", "~$")) and os.path.splitext(name)[1].casefold() in file_formats.STACK_SUFFIXES


# What a file of these is shows only inside: a .dat file can be text, an HDF5
# file an athina experiment.
_LOOK_INSIDE = frozenset({".dat", ".ibw", STXM_HEADER_SUFFIX, *file_formats.ATHINA_EXPERIMENT.extensions})


def holds_image(path: str) -> bool:
    """Whether a file is an image, where its name leaves that open. Also where
    it cannot be read: its reader says why."""
    try:
        return _shows_an_image(path)
    except OSError:
        return True


def _shows_an_image(path: str) -> bool:
    """The same; OSError where it cannot be read."""
    suffix = os.path.splitext(path)[1].casefold()
    if suffix not in _LOOK_INSIDE:
        return True
    with open(path, "rb") as handle:
        head = handle.read(4096)
    if suffix == ".dat":
        return head_is_elmitec(head)
    if suffix == STXM_HEADER_SUFFIX:
        return head_is_stxm(head)
    if suffix == ".ibw":
        return not head_is_profile(head)
    # (Not with h5py, which does one thing at a time in the whole program: with
    # a drive that hangs, saving the experiment would wait for this.)
    return b"pyathina_format" not in head


# ------------------------------------------------------------- the scans
@dataclass(frozen=True)
class Scan:
    """A row of the list: a scan, which is the files of one folder with one
    session date and ScanID; or an image of its own, which has neither."""

    folder: str  # of its files
    path: str  # from the chosen folder; of an image with its name
    files: tuple[ImageFile, ...]  # in the order of time
    session: str = ""  # "20260610"
    scan_id: str = ""  # "0390"
    left_out: int = 0  # files of the same names of another kind (a PNG of each image)
    empty: tuple[ImageFile, ...] = ()  # files of it that hold nothing, or nothing yet
    no_image: tuple[ImageFile, ...] = ()  # and those that are something else, or damaged
    finished: bool | None = None  # None: it cannot be told yet

    @property
    def is_scan(self) -> bool:
        return bool(self.scan_id)

    @cached_property
    def key(self) -> Key:
        return key_of(self.path, self.session, self.scan_id)

    @cached_property
    def size(self) -> int:
        return sum(file.size for file in self.files)

    @cached_property
    def started(self) -> datetime:
        first = self.files[0]
        if first.said is not None:
            return first.said.taken
        try:
            return datetime.fromtimestamp(first.modified)
        except (OverflowError, OSError, ValueError):
            return datetime(1970, 1, 1)

    @cached_property
    def written(self) -> float:
        """When the last of its files was written, by the clock of the drive."""
        return max(file.modified for file in self.files)

    @property
    def name(self) -> str:
        """What a message calls it."""
        return f"Scan {self.scan_id}" if self.is_scan else self.files[0].name

    @cached_property
    def paths(self) -> tuple[str, ...]:
        return tuple(os.path.join(self.folder, file.name) for file in self.files)

    @cached_property
    def missing(self) -> list[int]:
        """The running numbers between the first and the last that no file has;
        none where they do not count one by one."""
        numbers = {file.said.number for file in (*self.files, *self.empty) if file.said is not None and file.said.number >= 0}
        if not numbers or max(numbers) - min(numbers) >= 2 * len(numbers):
            return []
        others = {file.said.number for file in self.no_image}
        return sorted(set(range(min(numbers), max(numbers))) - numbers - others)


def number_of(digits: str) -> int | None:
    digits = digits.strip()
    return int(digits) if digits.isdecimal() else None


def key_of(path: str, session: str, scan_id: str) -> Key:
    """(The path as it comes back from a table that Excel, or somebody on
    Windows, has saved.)"""
    return storable(composed(path)).replace("\\", "/").strip(), number_of(session), number_of(scan_id)


def _of_one_kind(files: list[ImageFile]) -> tuple[list[ImageFile], int]:
    """The images of a scan, and how many files were left out: beside each .dat
    file there can be a picture of the same image, or a TIFF."""
    kinds = Counter(os.path.splitext(file.name)[1].casefold() for file in files)
    if len(kinds) < 2:
        return files, 0
    best = min(kinds, key=lambda kind: (kind != ".dat", kind in file_formats.PICTURE_SUFFIXES, -kinds[kind], kind))
    kept = [file for file in files if os.path.splitext(file.name)[1].casefold() == best]
    return kept, len(files) - len(kept)


def scans_of(
    folder: str, relative: str, files: Iterable[ImageFile], no_image: Iterable[ImageFile] = ()
) -> list[Scan]:
    """The scans and the single images of one folder. ``relative``: its path
    from the chosen folder, "" for that itself. ``no_image``: files with a scan's
    name that are none inside. They are kept beside the scan, to be told: one can
    be a damaged image, and all after it have moved up by one."""
    others: dict[tuple[str, int], list[ImageFile]] = {}
    for file in no_image:
        others.setdefault((file.said.session, int(file.said.scan_id)), []).append(file)
    series: dict[tuple[str, int], list[ImageFile]] = {}
    found = []
    for file in files:
        if file.said is not None:
            series.setdefault((file.said.session, int(file.said.scan_id)), []).append(file)
        else:
            found.append(Scan(folder, f"{relative}/{file.name}" if relative else file.name, (file,)))
    for (session, number), own in series.items():
        kept, left_out = _of_one_kind([file for file in own if file.size])
        if not kept:
            continue
        kept = _in_order(kept)
        kind = os.path.splitext(kept[0].name)[1].casefold()

        def of_its_kind(some: Iterable[ImageFile]) -> tuple[ImageFile, ...]:
            return tuple(sorted(
                (file for file in some if os.path.splitext(file.name)[1].casefold() == kind), key=lambda file: file.order
            ))

        empty = of_its_kind(file for file in own if not file.size)
        no_image = of_its_kind(others.get((session, number), ()))
        found.append(Scan(folder, relative or ".", tuple(kept), session, kept[0].said.scan_id, left_out, empty, no_image))
    return found


def _unlike_the_others(files: Iterable[ImageFile]) -> list[ImageFile]:
    """Files with a scan's name that may be something else: a table of the
    energies, an experiment saved beside the raw files. To look inside of each
    file would take minutes on a slow drive; but the images of a scan are of one
    size mostly, and nothing else is of just that size."""
    alike: dict[tuple, list[ImageFile]] = {}
    for file in files:
        kind = os.path.splitext(file.name)[1].casefold()
        if file.said is not None and file.size and kind in _LOOK_INSIDE:
            alike.setdefault((file.said.session, int(file.said.scan_id), kind, file.size), []).append(file)
    return [own[0] for own in alike.values() if len(own) == 1]


# ------------------------------------------------------ is it finished?
SHORTEST_GAP_S = 1.0  # the times in the names have no parts of a second
UNKNOWN_GAP_S = 60.0  # of a scan that has one file so far
QUIET_GAPS = 5
OTHER_CLOCKS_S = 600.0  # so far the clocks of two computers that write there may differ


def usual_gap(scan: Scan) -> float:
    """The usual time between two files of a scan, in seconds: by the times in
    their names or, where all have the same, by those of the files."""
    files = scan.files
    if len(files) < 2:
        return UNKNOWN_GAP_S
    first = files[0].said.taken if files[0].said else None
    if first is not None and files[-1].said.taken != first:
        times = [(file.said.taken - first).total_seconds() for file in files]
    else:
        times = sorted(file.modified for file in files)
    return max(SHORTEST_GAP_S, statistics.median(later - one for one, later in zip(times, times[1:])))


@dataclass
class Seen:
    """What athina has seen of a scan, by its own clock."""

    files: int
    size: int
    since: float  # no new file has come since then
    grew: bool = False  # one came while athina looked on
    quiet: float = 0.0  # how long none had come, at the last look
    finished: bool = False  # what is_finished() said at the last look


def is_finished(scan: Scan, seen: Seen, newer: Scan | None, last_written: float) -> bool | None:
    """Whether a scan is finished; None when nothing tells it yet.

    Here and nowhere else: a program that knows what the beamline is doing can
    be asked in this place instead.

    It is asked at every look, for every scan. ``newer``: a scan of the same
    session that began later, with a higher ScanID. ``last_written``: when the
    newest file of all scans was written that was there before this scan was
    looked at.

    It is finished when a newer scan of its session has begun, or when no new
    file has come for five times the usual gap between its files. The clocks of
    the file server and of this computer can differ by minutes, so they are
    never compared: how long it has been quiet is measured from look to look by
    athina's own clock (``seen``), and the times of the files only among each
    other. Where a file of another scan is much younger, one look is enough: by
    minutes, for several computers can write there, each with a clock of its own.
    What athina has seen itself counts more: a scan that has just grown is
    running, whatever the times of other files say."""
    if seen.finished or newer is not None:
        return True
    enough = QUIET_GAPS * usual_gap(scan)
    if seen.quiet >= enough:
        return True
    if seen.grew:
        return False
    return True if last_written - scan.written >= max(enough, OTHER_CLOCKS_S) else None


def _newer_ones(scans: Iterable[Scan]) -> dict[Key, Scan]:
    """For each scan one of its session that began later with a higher ScanID,
    where there is one. (Both: a counter can be set back, and a clock.)"""
    sessions: dict[str, list[Scan]] = {}
    for scan in scans:
        sessions.setdefault(scan.session, []).append(scan)
    found = {}
    for own in sessions.values():
        highest = None  # of those that began later, or at the same time
        for scan in sorted(own, key=lambda one: (one.started, one.key[2]), reverse=True):
            if highest is not None and highest.key[2] > scan.key[2]:
                found[scan.key] = highest
            else:
                highest = scan
    return found


# --------------------------------------------------------- looking for them
class Unreachable(OSError):
    """The chosen folder is not there or cannot be read: why, in a line."""


def why_not(error: Exception, what: str = "folder") -> str:
    """Why a folder, or a ``file``, could not be read, in words."""
    if isinstance(error, FileNotFoundError):
        return f"The {what} is not there now."
    if isinstance(error, NotADirectoryError):
        return "This is a file, not a folder."
    if isinstance(error, PermissionError):
        return f"The {what} cannot be read: no permission."
    if isinstance(error, OSError) and error.strerror:
        return f"The {what} cannot be read: {error.strerror}."
    return str(error)


class Going:
    """A look that is going on: its thread tells how far it is, and hears that
    it is to stop."""

    def __init__(self) -> None:
        self.stopped = False
        self.folders = 0
        self.alive = monotonic()  # when it went on last: a drive can hang

    def step(self) -> None:
        self.alive = monotonic()


@dataclass
class Look:
    """What a look has found."""

    scans: list[Scan]
    folders: int = 0
    unreadable: list[str] = field(default_factory=list)  # folders, from the chosen one
    other_notes: list[str] = field(default_factory=list)  # folders with a file of notes, too


@dataclass
class _Folder:
    """A folder as it was listed last."""

    path: str
    modified: int
    device: int
    files: dict[str, ImageFile]
    settled: frozenset[str]  # files that were the same at two looks
    unlike: tuple[ImageFile, ...]  # of a scan's name, but perhaps no image
    folders: tuple[str, ...]
    links: tuple[str, ...]
    scans: list[Scan]
    begun: float  # of the listing, by athina's clock
    ended: float
    has_notes: bool = False
    again: bool = True  # it had changed just then: list it once more

    @property
    def is_empty(self) -> bool:
        return not (self.files or self.folders or self.links)


EVERYTHING_EACH = 10  # looks: not every drive keeps when a folder changed (a USB stick)
LOOK_INSIDE_S = 10.0  # for holds_image() in one look; the rest in the next one
ASKED_AGAIN = 20  # single images, the newest: one can be written over in its place
PART_EACH_S = 1.0  # the first time, the list fills as the look goes on
LONG_AGO_NS = 3_000_000_000  # longer than the times of any drive are rounded
# Folders of systems and network drives with nobody's data: thumbnails, deleted
# files, older states of all the others.
_NO_DATA = frozenset({
    "@eadir", "#recycle", "#snapshot", "$recycle.bin", "system volume information", "lost+found", "~snapshot",
})


class Finder:
    """Finds the scans in and below a folder, again and again.

    One look at a time, each in any thread. A folder that has not changed is not
    listed again, unless a scan in it may still be running, or ``everything`` is
    asked for."""

    def __init__(self, root: str, *, clock: Callable[[], float] = monotonic) -> None:
        self.root = root
        self._clock = clock
        self._known: dict[str, _Folder] = {}
        self._seen: dict[Key, Seen] = {}
        self._inside: dict[str, tuple[int, float, bool]] = {}  # what holds_image() said
        self._notes_above: list[str] = []  # folders around the chosen one with a file of notes
        self._looks = 0
        self._inside_until = 0.0
        self._not_there: set[str] = set()  # folders that are listed and cannot be found, at this look
        self._not_there_before: set[str] = set()  # and at the one before
        self.watched: tuple[str, ...] = ()  # paths of single images that are chosen in the list

    def look(
        self, everything: bool = False, going: Going | None = None, part: Callable[[Look], None] = lambda _look: None
    ) -> Look | None:
        """All scans there are now; None when it was stopped.

        Raises :class:`Unreachable` when the folder cannot be read. One in it
        that cannot be read keeps what was known of it. A look that takes long
        gives ``part`` what it has found so far, the first time."""
        going = going or Going()
        self._not_there_before, self._not_there = self._not_there, set()
        first = not self._known
        everything = everything or self._looks % EVERYTHING_EACH == 0
        found: dict[str, _Folder] = {}
        unreadable: list[str] = []
        told, rows = self._clock(), 0

        def tell() -> None:
            nonlocal told
            if first and self._clock() - told >= PART_EACH_S + rows / 4000:
                part(self._look(found, unreadable))
                told = self._clock()

        try:
            info = os.stat(self.root)
        except (OSError, ValueError) as error:
            raise Unreachable(why_not(error)) from error
        # Links come last, so that a folder is found in its own place and not
        # in that of a link to it; and behind one no folder is entered twice.
        waiting: list[tuple[str, str, os.stat_result, bool]] = [(self.root, "", info, False)]
        links: list[tuple[str, str]] = []
        entered: set[tuple[int, int]] = set()
        changed = {} if everything else self._changed_in_place(going)
        self._inside_until = self._clock() + LOOK_INSIDE_S
        latest = {info.st_dev: info.st_mtime_ns}  # what each drive's clock has shown at least
        while waiting or links:
            if going.stopped:
                return None
            if not waiting:
                path, relative = links.pop(0)
                try:
                    info = os.stat(path)
                except (OSError, ValueError):
                    continue  # it leads nowhere
                waiting.append((path, relative, info, True))
                latest[info.st_dev] = max(info.st_mtime_ns, latest.get(info.st_dev, 0))
                continue
            path, relative, info, behind_link = waiting.pop()
            place = info.st_dev, info.st_ino
            if behind_link and info.st_ino and place in entered:
                continue
            entered.add(place)
            try:
                folder = self._folder(path, relative, info, latest[info.st_dev], everything, changed.get(relative, ()), going)
            except (OSError, ValueError) as error:
                if not relative:
                    raise Unreachable(why_not(error)) from error
                self._keep(relative, found, unreadable, error)
                continue
            if folder is None:
                return None
            found[relative] = folder
            rows += len(folder.scans)
            going.folders += 1
            going.step()
            inside = []
            for name in folder.folders:
                below = f"{relative}/{name}" if relative else name
                try:
                    about = os.stat(os.path.join(path, name))
                except (OSError, ValueError) as error:
                    self._keep(below, found, unreadable, error)
                else:
                    inside.append((os.path.join(path, name), below, about, behind_link))
                    latest[about.st_dev] = max(about.st_mtime_ns, latest.get(about.st_dev, 0))
                going.step()
            # The last is taken first: the newest, which is what is looked for.
            waiting += sorted(inside, key=lambda one: one[2].st_mtime_ns)
            links += [(os.path.join(path, name), f"{relative}/{name}" if relative else name) for name in folder.links]
            tell()
        if unreadable:
            try:
                os.stat(self.root)
            except OSError as error:  # it is the whole drive that went
                raise Unreachable(why_not(error)) from error
        above = [str(folder) for folder in Path(self.root).parents][:4]
        self._notes_above = [folder for folder in above if os.path.isfile(os.path.join(folder, NOTES_NAME))]
        self._known = found
        self._looks += 1
        self._look_inside(going, tell)
        if going.stopped:
            return None
        look = self._look(found, unreadable)
        self._seen = {scan.key: self._seen[scan.key] for scan in look.scans if scan.is_scan}
        return look

    def _changed_in_place(self, going: Going) -> dict[str, set[str]]:
        """Single images that are not what they were, by their folders: written
        over, or with more images in them, which the time of a folder does not
        tell. Asked are the newest, and those chosen in the list."""
        singles = [
            (file, relative, os.path.join(folder.path, file.name))
            for relative, folder in self._known.items() for file in folder.files.values() if file.said is None
        ]
        watched = set(self.watched)
        chosen = [one for one in singles if one[2] in watched]
        found: dict[str, set[str]] = {}
        for file, relative, path in [
            *heapq.nlargest(ASKED_AGAIN, singles, key=lambda one: one[0].modified), *chosen[:ASKED_AGAIN]
        ]:
            if going.stopped:
                break
            try:
                about = os.stat(path)
            except (OSError, ValueError):
                continue  # its folder tells
            if (about.st_size, about.st_mtime) != (file.size, file.modified):
                found.setdefault(relative, set()).add(file.name)
            going.step()
        return found

    # ........................................................ one folder
    def _folder(
        self, path: str, relative: str, info, latest: int, everything: bool, changed: Iterable[str], going: Going
    ) -> _Folder | None:
        """The folder as it is now, or as it was where nothing tells that it
        has changed; None when the look was stopped. ``latest``: a time that the
        drive's clock has passed already. ``changed``: files in it that have."""
        before = self._known.get(relative)
        # (The chosen folder itself always: it tells whether the drive is there.)
        if before is not None and relative and not (everything or changed) and self._is_as_before(before, info):
            return before
        begun = self._clock()
        files: dict[str, ImageFile] = {}
        settled, folders, links, has_notes = set(), [], [], False
        with os.scandir(path) as entries:
            for entry in entries:
                if going.stopped:
                    return None
                name = entry.name
                if name.startswith(".") or name.casefold() in _NO_DATA:
                    continue
                try:
                    if entry.is_dir():
                        if not name.casefold().endswith(".download"):  # (Safari's, with a part of a file)
                            (links if _is_link(entry) else folders).append(name)
                        continue
                    if not may_be_image(name) or not entry.is_file():
                        has_notes = has_notes or name == NOTES_NAME
                        continue
                    old = before.files.get(name) if before is not None else None
                    if old is not None and not everything and name in before.settled and name not in changed:
                        files[name] = old
                        settled.add(name)
                        continue
                    about = entry.stat()
                except OSError:
                    continue  # it went just now
                going.step()
                said = scan_name(name)
                if _is_hidden(about) or not about.st_size and said is None:
                    continue
                if old is not None and (old.size, old.modified) == (about.st_size, about.st_mtime):
                    files[name] = old
                    if old.size:  # (an empty one is about to be filled)
                        settled.add(name)
                else:
                    files[name] = ImageFile(name, about.st_size, about.st_mtime, said)
        for name in [name for name in files if _is_read_along(name, files)]:
            del files[name]
        same = before is not None and files == before.files
        # A file can still come in the same moment, by the drive's clock, or grow
        # in its place: then the time of the folder does not tell it.
        last = max([info.st_mtime_ns, *(int(1e9 * file.modified) for file in files.values())])
        again = last > latest - LONG_AGO_NS and (not same or info.st_mtime_ns != before.modified)
        unlike = before.unlike if same else tuple(_unlike_the_others(files.values()))
        for file in () if same else unlike:
            if self._clock() > self._inside_until:
                break
            self._ask_inside(os.path.join(path, file.name), file)
            going.step()
        folder = _Folder(
            path, info.st_mtime_ns, info.st_dev, files, frozenset(settled), unlike, tuple(folders), tuple(links),
            before.scans if same else self._scans_in(path, relative, files.values()),
            begun, self._clock(), has_notes, again,
        )
        if before is not None and folder.is_empty and not before.is_empty and folder.device != before.device:
            # Where a drive was, there can be an empty folder without it.
            raise Unreachable("The folder is empty now: is its drive connected?")
        self._watch(folder)
        return folder

    def _is_as_before(self, before: _Folder, info) -> bool:
        return (
            info.st_mtime_ns == before.modified and not before.again
            and all(self._seen[scan.key].finished for scan in before.scans if scan.is_scan)
        )

    def _keep(self, relative: str, found: dict[str, _Folder], unreadable: list[str], error: Exception) -> None:
        """What was known of a folder that cannot be read now, and of those in
        it. (One that is not there went just now: the next look knows.)"""
        if not isinstance(error, FileNotFoundError):
            unreadable.append(relative)
        else:  # (On Windows also one whose path is too long: it is listed, and never there.)
            self._not_there.add(relative)
            if relative in self._not_there_before:
                unreadable.append(relative)
        for name, folder in self._known.items():
            if name == relative or name.startswith(f"{relative}/"):
                found.setdefault(name, folder)

    # ...................................................... the scans in it
    def _watch(self, folder: _Folder) -> None:
        """What has changed of its scans since the look before."""
        for scan in folder.scans:
            if not scan.is_scan:
                continue
            seen = self._seen.get(scan.key)
            if seen is None:
                self._seen[scan.key] = Seen(len(scan.files), scan.size, since=folder.ended)
            elif len(scan.files) > seen.files or scan.size > seen.size:
                self._seen[scan.key] = Seen(len(scan.files), scan.size, since=folder.ended, grew=True)
            else:
                seen.files, seen.size = len(scan.files), scan.size
                seen.quiet = max(seen.quiet, folder.begun - seen.since)

    def _look(self, found: dict[str, _Folder], unreadable: list[str]) -> Look:
        series = [scan for folder in found.values() for scan in folder.scans if scan.is_scan]
        newer = _newer_ones(series)
        last_written = max((scan.written for scan in series), default=0.0)
        now, shown = self._clock(), []
        for folder in found.values():
            for at, scan in enumerate(folder.scans):
                if scan.is_scan:
                    seen = self._seen[scan.key]
                    # (A look can take long: other files have come since this folder was listed.)
                    finished = is_finished(scan, seen, newer.get(scan.key), last_written - (now - folder.begun))
                    seen.finished = finished is True
                    if scan.finished is not finished:
                        scan = folder.scans[at] = replace(scan, finished=finished)
                    shown.append(scan)
                elif self._inside.get(scan.paths[0], (0, 0.0, True))[2]:
                    shown.append(scan)
        below = sorted(relative for relative, folder in found.items() if relative and folder.has_notes)
        return Look(shown, len(found), sorted(unreadable), below + self._notes_above)

    def _scans_in(self, path: str, relative: str, files: Iterable[ImageFile]) -> list[Scan]:
        """Its scans and single images. (What is known to be no image is none of
        a scan's files; of the single ones :meth:`_look` leaves it out.)"""
        images, others = [], []
        for file in files:
            known = self._inside.get(os.path.join(path, file.name))
            (others if file.said is not None and known == (file.size, file.modified, False) else images).append(file)
        return scans_of(path, relative, images, others)

    def _ask_inside(self, path: str, file: ImageFile) -> bool:
        """Whether it is known now what the file is: each is read once."""
        if self._inside.get(path, ())[:2] == (file.size, file.modified):
            return False
        if cloud_files.is_online_only(path):
            return False  # it would be downloaded: it stays in the list
        try:
            self._inside[path] = file.size, file.modified, _shows_an_image(path)
        except OSError:
            return False  # the drive failed: the next look asks again
        return True

    def _look_inside(self, going: Going, tell: Callable[[], None]) -> None:
        """The files whose names do not tell whether they are images, the newest
        first."""
        waiting = [
            (file, relative, path) for relative, folder in self._known.items()
            for file in [*(scan.files[0] for scan in folder.scans if not scan.is_scan), *folder.unlike]
            if os.path.splitext(file.name)[1].casefold() in _LOOK_INSIDE
            and self._inside.get(path := os.path.join(folder.path, file.name), ())[:2] != (file.size, file.modified)
        ]
        until = self._clock() + LOOK_INSIDE_S
        for file, relative, path in sorted(waiting, key=lambda one: -one[0].modified):
            if going.stopped or self._clock() > until:
                return
            if self._ask_inside(path, file) and file.said is not None and not self._inside[path][2]:
                folder = self._known[relative]
                folder.scans = self._scans_in(folder.path, relative, folder.files.values())
                for scan in folder.scans:
                    if scan.is_scan:  # (it has not grown: it was counted wrongly)
                        grew = scan.key in self._seen and self._seen[scan.key].grew
                        self._seen[scan.key] = Seen(len(scan.files), scan.size, since=folder.ended, grew=grew)
            going.step()
            tell()


def _is_link(entry: os.DirEntry) -> bool:
    """A link to a folder, or a junction of Windows, which is no link to Python."""
    if entry.is_symlink():
        return True
    if os.name != "nt":
        return False
    tag = getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0)
    return tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_hidden(about: os.stat_result) -> bool:
    """Hidden in the Finder or the Explorer."""
    return bool(
        getattr(about, "st_flags", 0) & getattr(stat, "UF_HIDDEN", 0x8000)
        or getattr(about, "st_file_attributes", 0) & 0x2
    )


def _is_read_along(name: str, files) -> bool:
    """The detector's file of a SoftiMAX scan, which is read with that."""
    stem, suffix = os.path.splitext(name)
    return suffix.casefold() in file_formats.HDF5_SUFFIXES and stem.endswith("_eiger") and stem[:-6] + suffix in files


def scan_now(scan: Scan) -> Scan:
    """The same scan with the files that are there by now. One that has more than
    at the last look is running."""
    files = []
    with os.scandir(scan.folder) as entries:
        for entry in entries:
            said = scan_name(entry.name) if may_be_image(entry.name) else None
            if said is None or (int(said.session), int(said.scan_id)) != scan.key[1:]:
                continue
            about = entry.stat()
            if not _is_hidden(about):
                files.append(ImageFile(entry.name, about.st_size, about.st_mtime, said))
    others = []
    for file in _unlike_the_others(files):
        path = os.path.join(scan.folder, file.name)
        if not cloud_files.is_online_only(path) and not holds_image(path):
            files.remove(file)
            others.append(file)
    found = scans_of(scan.folder, "", files, others)
    if not found:
        raise Unreachable("Its files are empty." if files else "Its files are no longer there.")
    [now] = found
    grew = len(now.files) > len(scan.files) or now.size > scan.size
    return replace(now, path=scan.path, finished=False if grew else scan.finished)


def imported_files(scans: Iterable[Scan], sources: Iterable[Path]) -> dict[Key, int]:
    """How many files of each scan are among ``sources``, the files that the
    datasets of the experiment came from (source_files.source_data_paths)."""
    wanted = {composed(str(path)).casefold() for path in sources}
    names = {os.path.basename(path) for path in wanted}
    found = {}
    for scan in scans:
        own = [name for file in scan.files if (name := composed(file.name).casefold()) in names]
        if own:
            folder = composed(str(whole_path(scan.folder))).casefold()
            count = sum(os.path.join(folder, name) in wanted for name in own)
            if count:
                found[scan.key] = count
    return found


# ------------------------------------------------------ how the list writes it
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def started_text(when: datetime, year: int | None = None) -> str:
    """``21 May 10:15``; of another year than this one ``21 May 2025 10:15``.
    (By hand: the months of strftime are in the language of the computer.)"""
    this_year = datetime.now().year if year is None else year
    day = f"{when.day} {_MONTHS[when.month - 1]}" + ("" if when.year == this_year else f" {when.year}")
    return f"{day} {when:%H:%M}"


def size_text(size: int) -> str:
    """As elsewhere in athina, but 1.06 GB, not 1.1: scans differ that little."""
    return f"{size / 1e9:.2f} GB" if size >= 1e9 else format_size(size)


def some_of(names: Sequence[object], shown: int = 6) -> str:
    """The first of them, and how many more there are."""
    said = ", ".join(str(name) for name in names[:shown])
    return f"{said} and {len(names) - shown} more" if len(names) > shown else said


def path_text(scan: Scan) -> str:
    return "(this folder)" if scan.path == "." else scan.path


def state_text(scan: Scan, imported: int = 0) -> str:
    if not scan.is_scan:
        return "imported" if imported else ""
    said = {True: "finished", False: "running", None: "running?"}[scan.finished]
    if not imported:
        return said
    # (While it ran, perhaps: the rest is still to be imported.)
    return f"{said}, imported" if imported >= len(scan.files) else f"{said}, partly imported"


# ------------------------------------------------------------- the notes
NOTES_NAME = "ScanNotes.csv"
COLUMNS = ("Session", "ScanID", "Path", "Started", "Files", "Notes")


@dataclass(frozen=True)
class Note:
    """A line with a note. ``before``: what the file said when it was typed, to
    see whether somebody else has changed it since."""

    path: str
    session: str = ""
    scan_id: str = ""
    started: str = ""
    files: str = ""
    text: str = ""
    before: str = ""
    # These only in the table on this computer:
    earlier: tuple[str, ...] = ()  # what the file has said since the note was begun
    state: str = ""  # "": it waits for the folder
    put_back: bool = False  # it was gone from the folder once

    @property
    def key(self) -> Key:
        return key_of(self.path, self.session, self.scan_id)


def note_on(scan: Scan, text: str, before: str = "") -> Note:
    return Note(scan.path, scan.session, scan.scan_id, started_of(scan), str(len(scan.files)), clean(text), before)


def clean(text: str) -> str:
    """A note without the blanks around it."""
    return storable(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def started_of(scan: Scan) -> str:
    """As the table has it."""
    return f"{scan.started:%Y-%m-%d %H:%M:%S}"


def _which(note: Note) -> object:
    """The scan or the image of a note, wherever it is."""
    return note.key[1:] if note.key[2] is not None else note.started


def match(
    keys: Iterable[Key], notes: Iterable[Note], started: Callable[[Key], str] = lambda _key: ""
) -> dict[Key, Note]:
    """Which note belongs to which scan: the first with its session, ScanID and
    path. Else, where the folder was renamed or moved, the only one with its
    session and ScanID that belongs to no other scan of the list.

    A single image has no ScanID. After its folder or itself was renamed it is
    known by its time (``started``) and its name, or by its time alone. So it is
    when another image was saved under its old name since."""
    keys = set(keys)
    found: dict[Key, Note] = {}
    left: list[Note] = []
    of_another_time: list[Note] = []
    for note in notes:
        if note.key not in keys:
            left.append(note)
        elif note.key[2] is None and note.started and started(note.key) not in ("", note.started):
            of_another_time.append(note)
        else:
            found.setdefault(note.key, note)
    if of_another_time:
        images: dict[str, list[Key]] = {}
        for key in keys:
            if key[2] is None:
                images.setdefault(started(key), []).append(key)
        times = Counter(note.started for note in (*left, *of_another_time) if note.key[2] is None)
        for note in of_another_time:
            there = images.get(note.started, ())
            if len(there) == times[note.started] == 1:
                if there[0] not in found:
                    found[there[0]] = note
                    continue
                if note.text in found[there[0]].earlier:
                    continue  # it has been changed there since
            found.setdefault(note.key, note)  # the same image, saved again
    if not left:
        return found
    of_images = any(note.key[2] is None for note in left)

    def signs(key: Key, begun: str) -> list[tuple]:
        if key[2] is not None:
            return [key[1:]]
        return [(begun, key[0].rpartition("/")[2]), (begun,)] if begun else []

    of_keys = [
        (key, signs(key, started(key) if key[2] is None else "")) for key in keys
        if key not in found and (of_images or key[2] is not None)
    ]
    of_notes = [(note, signs(note.key, note.started)) for note in left]
    for which in range(2):
        without: dict[tuple, list[Key]] = {}
        for key, own in of_keys:
            if len(own) > which and key not in found:
                without.setdefault(own[which], []).append(key)
        elsewhere: dict[tuple, list[Note]] = {}
        taken = {id(note) for note in found.values()}
        for note, own in of_notes:
            if len(own) > which and own[which] in without and id(note) not in taken:
                elsewhere.setdefault(own[which], []).append(note)
        for sign, some in elsewhere.items():
            if len(some) == len(without[sign]) == 1:
                found[without[sign][0]] = some[0]
    return found


def _parts(text: str) -> list[str]:
    """What stands between the semicolons, by which :func:`merged` joins."""
    return [part for one in text.split(";") if (part := " ".join(one.split()))]


def without_letters(text: str, whole: str) -> bool:
    """Whether a text is ``whole`` with a "?" for letters of it: so a program
    saves those that the letters of its file have not, "∥" say."""
    if "?" not in text or text == whole:
        return False
    for signs in (1, 2):  # for a letter beyond the first 65536, an emoji
        places = [letter for letter in whole for _ in range(signs if letter > "\uffff" else 1)]
        if len(places) == len(text) and all(
            there == letter or there == "?" and not letter.isascii() for there, letter in zip(text, places)
        ):
            return True
    return False


def merged(note: Note, theirs: str) -> tuple[str, bool]:
    """What the file is to say after ``note`` was typed, where it says
    ``theirs`` now; and whether somebody else has written something meanwhile,
    which is kept."""
    mine = note.text
    if theirs in ("", note.before, mine) or without_letters(theirs, note.before) or without_letters(theirs, mine):
        return mine, False
    there, here = _parts(theirs), _parts(mine)
    # (Whole parts only: "good" is no part of "not good".)
    if there and all(part in here for part in there):
        return mine, False
    more = [part for part in here if part not in there]
    if not more:
        return theirs, True
    return f"{theirs}; {mine if len(more) == len(here) else '; '.join(more)}", True


# ................................................. the letters of the file
WESTERN = "cp1252"  # the Windows letters of most of Europe


_LETTERS = {
    "cp1250": "cs hr hu pl ro sk sl sq", "cp1251": "be bg mk ru sr uk", "cp1253": "el", "cp1254": "tr az", "cp1255": "he",
    "cp1256": "ar fa ur", "cp1257": "et lt lv", "cp932": "ja", "cp949": "ko", "gbk": "zh",
}


def letters_of(language: str) -> str:
    """The letters in which Excel saves a plain CSV file where this is the
    language, "el_GR" say."""
    if os.name == "nt":
        own = locale.getpreferredencoding(False)
        if own.casefold().startswith("cp"):
            return own
    short = language.casefold()[:2]
    return next((codec for codec, languages in _LETTERS.items() if short in languages.split()), WESTERN)


class _Line(list):
    """A row of the table. ``raw``: its bytes, where these are not in UTF-8. What
    letters they are is a guess then, so as long as nobody changes the row they
    are written as they were."""

    raw = b""
    read: tuple[str, ...] = ()


def _lines(raw: bytes, letters: str) -> tuple[list[tuple[str, bytes]], str]:
    """The lines of a file as Excel saves it, or any editor or script, each with
    its bytes where they are not in UTF-8 (else b""), and what to write the file
    in. ``letters``: those of this computer's language, for what is not in
    UTF-8. Line by line, for one that a script has added must not spoil the µ
    and ° of all the others."""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = raw.decode("utf-16", errors="replace")
        return [(line, b"") for line in StringIO(text, newline="")], "utf-8-sig"
    marked = raw.startswith(codecs.BOM_UTF8)
    parts = re.findall(rb"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+", raw[3:] if marked else raw)
    found: list[tuple[str, bytes] | None] = []
    in_utf8 = marked
    for part in parts:
        try:
            found.append((part.decode("utf-8"), b""))
            in_utf8 = in_utf8 or not part.isascii()
        except UnicodeDecodeError:
            found.append(None)
    if None not in found:
        return found, "utf-8-sig"
    odd = b"".join(part for part, line in zip(parts, found) if line is None)
    for codec in (letters, WESTERN, "latin-1"):  # (which has a letter for every byte)
        try:
            odd.decode(codec)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    lines = [line if line is not None else (part.decode(codec), part) for part, line in zip(parts, found)]
    # (A file that is in such letters throughout stays in them: the program that
    # saved it shows it right.)
    return lines, "utf-8-sig" if in_utf8 else codec


def _rows(lines: list[tuple[str, bytes]], delimiter: str) -> list[_Line]:
    def row(cells: list[str], some: list[tuple[str, bytes]]) -> _Line:
        line = _Line(cells)
        if any(raw for _text, raw in some):
            line.raw = b"".join(raw or text.encode("utf-8") for text, raw in some)
            line.read = tuple(cells)
        return line

    found, at = [], 0
    reader = csv.reader((text for text, _raw in lines), delimiter=delimiter, strict=True)
    try:
        for cells in reader:
            found.append(row(cells, lines[at : reader.line_num]))
            at = reader.line_num
        return found
    except csv.Error:
        pass
    # A quotation mark too many, typed in an editor, would take all the lines
    # after it for one cell. So each by itself, and that one as it stands.
    found = []
    for line in lines:
        text = line[0].rstrip("\r\n")
        try:
            cells = next(csv.reader([text], delimiter=delimiter, strict=True), [])
        except csv.Error:
            cells = text.split(delimiter)
        found.append(row(cells, [line]))
    return found


def _for_excel(text: str) -> str:
    """Excel takes "3/4" for a day in April, "0389" for 389 and "-5 V bias" for a
    formula, and so they were saved. After a tab, or a blank, they are text to
    it. (Both go when the file is read.)"""
    if re.fullmatch(r"[\s.,:/%+eE-]*\d[\d\s.,:/%+eE-]*", text) and not re.fullmatch(r"[1-9]\d{0,14}|0", text):
        return f"\t{text}"
    return f" {text}" if text[:1] in ("=", "+", "-", "@") else text


def _title(cell: str) -> str:
    return re.sub(r"[^a-z]", "", cell.casefold())


class NotesTable:
    """"ScanNotes.csv": its lines and columns in their order, with whatever
    else somebody has written there."""

    def __init__(
        self, raw: bytes = b"", *, delimiter: str = ",", columns: Sequence[str] = COLUMNS, letters: str = WESTERN
    ) -> None:
        self.columns = tuple(columns)
        # Whether a line, the first, is known to be on another scan or image than a note.
        self.is_of_another: Callable[[Note, Note], bool] = lambda _line, _note: False
        self.first_line = ""  # "sep=;", which tells Excel the delimiter
        self.above: list[list[str]] = []  # the titles of the columns
        self.titles: list[str] = []
        self.lines: list[list[str]] = []
        text, self.written_in = _lines(raw, letters)
        tried = ["\t", ";", ",", delimiter]
        if text and (said := re.fullmatch(r"sep=([^\r\n])[ \t]*[\r\n]*", text[0][0], re.IGNORECASE)):
            self.first_line, text, tried = f"sep={said[1]}", text[1:], [said[1]]
        for self.delimiter in tried:
            rows = _rows(text, self.delimiter)
            at = next((at for at, row in enumerate(rows) if {"scanid", "notes"} <= {_title(cell) for cell in row}), None)
            if at is not None:
                self.above, self.titles, self.lines = rows[:at], rows[at], rows[at + 1 :]
                break
        else:
            if any(line.strip() for line, _raw in text):  # something else: it stays, and the notes come below
                self.above = _rows(text, self.delimiter)
        there = {_title(cell) for cell in self.titles}
        # Of a table without a column of ours only what is needed comes again.
        ours = self.columns if not there or self.columns != COLUMNS else ("Session", "ScanID", "Path", "Notes")
        self.titles += [column for column in ours if _title(column) not in there]
        self._at = {_title(cell): at for at, cell in reversed(list(enumerate(self.titles)))}

    def cell(self, line: list[str], column: str) -> str:
        at = self._at.get(_title(column))
        return line[at].strip() if at is not None and at < len(line) else ""

    def _put(self, line: list[str], column: str, text: str) -> None:
        at = self._at.get(_title(column))
        if at is None:
            return
        line += [""] * (at + 1 - len(line))
        text = storable(text)
        line[at] = _for_excel(text) if _title(column) in ("path", "notes") else text

    def note(self, line: list[str]) -> Note:
        return Note(
            *(self.cell(line, column) for column in ("Path", "Session", "ScanID", "Started", "Files")),
            clean(self.cell(line, "Notes")),
        )

    def notes(self) -> list[Note]:
        """The lines that belong to a scan or to an image."""
        found = (self.note(line) for line in self.lines)
        return [note for note in found if note.path or note.key[2] is not None]

    def line_of(self, note: Note) -> list[str] | None:
        """The line of its scan. One with another path is it only when it says
        what the list showed as this scan's note: a copy of the scan can lie
        there, with a note of its own. (It can say the same.)"""
        moved = []
        for line in self.lines:
            other = self.note(line)
            if self.is_of_another(other, note):
                continue
            if other.key == note.key:
                return line
            if (
                note.before and other.key[1:] == note.key[1:]
                and (note.key[2] is not None or note.started and other.started == note.started)
                and (
                    other.text == note.before
                    or without_letters(other.text, note.before) or without_letters(note.before, other.text)
                )
            ):
                moved.append(line)
        return moved[0] if len(moved) == 1 else None

    def put(self, note: Note, text: str, **more: str) -> None:
        """Write a note into its line, or into a new one. Without a text the
        line goes, unless somebody has written something else into it."""
        line = self.line_of(note)
        if not text:
            own = {self._at[_title(column)] for column in self.columns if _title(column) in self._at}
            if line is not None and not any(cell.strip() for at, cell in enumerate(line) if at not in own):
                self.lines = [one for one in self.lines if one is not line]
                return
            if line is None:
                return
        if line is None:
            while self.lines and not any(cell.strip() for cell in self.lines[-1]):
                self.lines.pop()  # (Excel's empty ones at the end)
            line = [""] * len(self.titles)
            self.lines.append(line)
        for column, value in {
            "Session": note.session, "ScanID": note.scan_id, "Path": note.path, "Started": note.started,
            "Files": note.files, "Notes": text, **more,
        }.items():
            self._put(line, column, value)

    def written(self) -> bytes:
        """The file: in UTF-8 with the mark by which Excel knows it, or in the
        letters it came in."""
        out = StringIO(newline="")
        writer = csv.writer(out, delimiter=self.delimiter)
        codec = "utf-8" if self.written_in == "utf-8-sig" else self.written_in
        found = [codecs.BOM_UTF8 if codec == "utf-8" else b""]
        if self.first_line:
            found.append(f"{self.first_line}\r\n".encode())
        for line in [*self.above, self.titles, *self.lines]:
            if isinstance(line, _Line) and line.raw and tuple(line) == line.read:
                found.append(line.raw if line.raw.endswith((b"\r", b"\n")) else line.raw + b"\r\n")
                continue
            out.seek(0)
            out.truncate()
            writer.writerow(line)
            try:
                found.append(out.getvalue().encode(codec))
            except UnicodeEncodeError:  # a letter that is not among those
                found.append(out.getvalue().encode("utf-8", errors="replace"))
        return b"".join(found)


class _ChangedMeanwhile(Exception):
    pass


def _version(path: Path) -> tuple | None:
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    return info.st_mtime_ns, info.st_size, info.st_ino


def rewrite(path: Path, change: Callable[[bytes], bytes]) -> bytes:
    """Put ``change(what the file holds now)`` in its place, whole or not at
    all, also when somebody else writes it at the same time. Returns what it
    holds then."""
    from pyathina.tiff_export import replaced_when_whole

    for attempt in range(20):
        version = _version(path)
        raw = path.read_bytes() if version is not None else b""
        if version is not None and not raw and attempt < 5:
            time.sleep(0.1)  # emptied by somebody who is about to write it
            continue
        new = change(raw)
        if new == raw:
            return raw
        try:
            with replaced_when_whole(path) as beside:
                if beside == Path(os.path.realpath(path)):
                    # No other file can be made there. Written straight over the
                    # old one, that would be lost when the disk is full.
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
                with open(beside, "wb") as handle:
                    handle.write(new)
                    handle.flush()
                    try:
                        os.fsync(handle.fileno())
                    except OSError:
                        pass  # not every network drive has it
                if _version(path) != version:
                    raise _ChangedMeanwhile
        except _ChangedMeanwhile:
            continue
        if path.read_bytes() == new:
            return new
    raise OSError(errno.EBUSY, "others change it all the time", str(path))


def local_notes_path() -> Path:
    """Where notes are that are in no data folder: beside athina's settings."""
    settings_file = os.environ.get(SETTINGS_FILE_ENV)
    if settings_file:
        return Path(settings_file).parent / NOTES_NAME
    from PyQt6.QtCore import QStandardPaths

    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(base or Path.home()) / "pyathina" / NOTES_NAME


@contextmanager
def _only_one_athina(path: Path) -> Iterator[None]:
    """Another athina on this computer waits meanwhile. (Two that write in the
    same moment lost a note now and then.) For a file on this computer only: with
    a drive that hangs it would wait, too."""
    with open(path, "ab") as handle:
        try:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            else:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        except OSError:  # (not every home folder has it)
            yield
            return
        try:
            yield
        finally:
            if fcntl is None:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


# What the table on this computer says of a note.
WAITING = ""
IN_THE_FOLDER = "in the folder"  # written there; kept, for it can be lost there
GONE = "gone from the folder"  # and not put back a second time
BEING_TYPED = "being typed"
MOST_KEPT = 1000  # notes that are in their folders
MOST_EARLIER = 20  # texts of one note


class LocalNotes:
    """The notes on this computer, of whatever folder: those that wait for it,
    and those that were written there, for an old copy of the file can be saved
    over them. A table like the others, so that a person can read it, too. Several
    athinas may write in it."""

    COLUMNS = ("Folder", *COLUMNS, "State", "Before", "Earlier", "Put back")
    _one_at_a_time = threading.Lock()

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _table(self, raw: bytes) -> NotesTable:
        return NotesTable(raw, columns=self.COLUMNS)

    @staticmethod
    def _note(table: NotesTable, line: list[str]) -> Note:
        try:
            earlier = tuple(str(text) for text in json.loads(table.cell(line, "Earlier") or "[]"))
        except (ValueError, TypeError):
            earlier = ()
        return replace(
            table.note(line), before=clean(table.cell(line, "Before")), earlier=earlier, state=table.cell(line, "State"),
            put_back=bool(table.cell(line, "Put back")),
        )

    def _add(self, table: NotesTable, folder: str, note: Note) -> None:
        line = [""] * len(table.titles)
        for column, value in zip(self.COLUMNS, (
            folder, note.session, note.scan_id, note.path, note.started, note.files, note.text, note.state, note.before,
            json.dumps(note.earlier, ensure_ascii=False) if note.earlier else "", "yes" if note.put_back else "",
        )):
            table._put(line, column, value)
        table.lines.append(line)
        kept = [line for line in table.lines if table.cell(line, "State") == IN_THE_FOLDER]
        if len(kept) > MOST_KEPT:
            table.lines.remove(kept[0])

    def of(self, folder: str) -> list[Note]:
        """All that is kept on it. OSError when it cannot be read."""
        try:
            with self._one_at_a_time:  # (Windows does not replace a file that is being read)
                table = self._table(self.path.read_bytes())
        except FileNotFoundError:
            return []
        return [self._note(table, line) for line in table.lines if self._is_on(table, line, folder)]

    def keep(self, folder: str, note: Note, own: str = "") -> tuple[Note, bool]:
        """Keep a note, in place of the one before on the same scan. ``own``: the
        text of that, as far as this athina knows it; where another one here has
        written something else, both texts are kept, and True says so. OSError
        when it cannot be."""
        kept, both = note, False

        def change(raw: bytes) -> bytes:
            nonlocal kept, both
            table = self._table(raw)
            kept, both = note, False
            for line in self._lines_of(table, folder, note.key):
                other = self._note(table, line)
                if other.state == WAITING and note.state == WAITING and other.text and other.text != own:
                    text, both = merged(replace(kept, before=own), other.text)
                    kept = replace(kept, text=text)
                elif other.state != BEING_TYPED:
                    kept = replace(kept, earlier=_earlier(*other.earlier, *kept.earlier))
                table.lines.remove(line)
            self._add(table, folder, kept)
            return table.written()

        self._change(change)
        return kept, both

    def being_typed(self, folder: str, note: Note) -> None:
        """What is typed so far, beside the note as it was."""

        def change(raw: bytes) -> bytes:
            table = self._table(raw)
            self._drop(table, folder, note.key, {BEING_TYPED})
            self._add(table, folder, replace(note, state=BEING_TYPED))
            return table.written()

        self._change(change)

    def not_typed(self, folder: str, key: Key) -> None:
        """The typing has ended, and nothing was changed."""

        def change(raw: bytes) -> bytes:
            table = self._table(raw)
            return table.written() if self._drop(table, folder, key, {BEING_TYPED}) else raw

        if self.path.exists():
            self._change(change)

    def written(self, folder: str, notes: Iterable[tuple[str, Note]]) -> None:
        """These wait no longer: each with the text that waited, and as it is in
        the folder's file now."""
        notes = list(notes)

        def change(raw: bytes) -> bytes:
            table = self._table(raw)
            for waited, note in notes:
                lines = [
                    line for line in self._lines_of(table, folder, note.key) if table.cell(line, "State") != BEING_TYPED
                ]
                if any(
                    table.cell(line, "State") == WAITING and self._note(table, line).text != waited for line in lines
                ):
                    continue  # another athina here has added something, which waits still
                for line in lines:
                    table.lines.remove(line)
                if note.text:
                    self._add(table, folder, note)
            return table.written()

        if notes:
            self._change(change)

    def forget(self, folder: str, keys: Iterable[Key], states: Iterable[str] | None = None) -> None:
        """These notes are kept no longer; or only those of them in ``states``."""

        def change(raw: bytes) -> bytes:
            table = self._table(raw)
            for key in keys:
                self._drop(table, folder, key, states)
            return table.written()

        if keys and self.path.exists():
            self._change(change)

    def _change(self, change: Callable[[bytes], bytes]) -> None:
        with self._one_at_a_time:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _only_one_athina(self.path.with_name(f".{self.path.stem}.lock")):
                rewrite(self.path, change)

    def _lines_of(self, table: NotesTable, folder: str, key: Key) -> list[list[str]]:
        return [line for line in table.lines if self._is_on(table, line, folder) and table.note(line).key == key]

    def _drop(self, table: NotesTable, folder: str, key: Key, states: Iterable[str] | None = None) -> bool:
        lines = [line for line in self._lines_of(table, folder, key) if states is None or table.cell(line, "State") in states]
        for line in lines:
            table.lines.remove(line)
        return bool(lines)

    @staticmethod
    def _is_on(table: NotesTable, line: list[str], folder: str) -> bool:
        """(Windows does not tell X:\\Data from x:\\data.)"""
        there, here = (os.path.normcase(composed(path)) for path in (table.cell(line, "Folder"), folder))
        return there == here


def _earlier(*texts: str) -> tuple[str, ...]:
    """Each once, the last of them."""
    return tuple(dict.fromkeys(texts))[-MOST_EARLIER:]


class Notes:
    """The notes of the chosen folder. What is typed is kept on this computer at
    once and written into the folder's file by a thread, for the drive can be
    slow, or gone, or not ours to write on. It stays here after that, too: when
    it is gone from the file one day, an old copy was saved over it."""

    def __init__(self, folder: str, local: LocalNotes, *, delimiter: str = ",", letters: str = WESTERN) -> None:
        self.folder, self.path = folder, Path(folder) / NOTES_NAME
        self.local, self.delimiter, self.letters = local, delimiter, letters
        self.known: list[Note] = []  # what the file said when it was read last
        self.waiting: dict[Key, Note] = {}
        self.nowhere: set[Key] = set()  # those of them that are not even on this computer
        self.problem = ""  # why the file cannot be written
        self.unreadable = ""  # why it cannot be read
        self.kept_both: list[Note] = []  # where somebody else had written, too; until it is told
        self.put_back: list[Note] = []  # that an old copy of the file had not; until it is told
        self.gone: list[Note] = []  # the same, but not put back again; until it is told
        self._in_file: dict[Key, Note] = {}  # written there from here
        self._typed: Key | None = None  # half a note is kept on this computer
        # Notes on images that were renamed, by their old names, where another
        # image has that by now: which image each is on.
        self._of_others: dict[Key, tuple[Key, Note]] = {}
        self._listed: dict[Key, str] = {}  # the scans and images of the list, and when each was begun
        # For what waits, here and on this computer; never held for the drive.
        self._memory = threading.Lock()
        self._file = threading.Lock()
        self._take_up(typed=True)

    def _take_up(self, typed: bool = False) -> None:
        """What is on this computer, from here or from another athina. ``typed``:
        with a note that was being typed when athina ended."""
        try:
            there = self.local.of(self.folder)
        except OSError as error:
            LOGGER.warning("%s cannot be read: %s", self.local.path, error)
            return
        for note in there:
            if note.state == WAITING and note.key not in self.nowhere:
                self.waiting[note.key] = note
            elif note.state == IN_THE_FOLDER:
                self._in_file[note.key] = note
        for note in there if typed else ():
            if note.state == BEING_TYPED:
                before = self.waiting.get(note.key)
                self._keep(replace(note, state=WAITING, before=before.before if before is not None else note.before))

    def texts(self, keys: Iterable[Key], started: Callable[[Key], str] = lambda _key: "") -> dict[Key, str]:
        """The note on each scan that has one: what was typed here, else what
        the file says. ``started``: see :func:`match`."""
        keys = list(keys)
        with self._memory:
            waiting = list(self.waiting.values())
        found = {**match(keys, self.known, started), **match(keys, waiting, started)}
        self._listed = {key: started(key) for key in keys}
        self._of_others = {
            note.key: (key, note) for key, note in found.items() if note.key != key and note.key in self._listed
        }
        return {key: note.text for key, note in found.items() if note.text}

    def all(self) -> list[Note]:
        """Every note of the folder as it is now, typed here or in the file."""
        with self._memory:
            return list({note.key: note for note in (*self.known, *self.waiting.values())}.values())

    def of_nothing(self, keys: Iterable[Key], started: Callable[[Key], str] = lambda _key: "") -> list[Note]:
        """The notes that belong to none of these scans and images: their files
        have another name by now, or are gone."""
        keys = set(keys)
        with self._memory:
            notes = [*self.known, *self.waiting.values()]
        shown = {note.key for note in match(keys, notes, started).values()} | keys
        return list({note.key: note for note in notes if note.text and note.key not in shown}.values())

    def type(self, scan: Scan, text: str, shown: str) -> str:
        """A note was typed, where the list showed ``shown`` when it was opened.
        "" when it is safe on this computer, else why not. Looks at nothing in the
        folder: this is for the window's own thread."""
        with self._memory:
            self._drop_half(but=scan.key)
            self._typed = None
            self._make_way(scan.key)
            waits, was = self.waiting.get(scan.key), self._in_file.get(scan.key)
            note = note_on(scan, text, waits.before if waits is not None else clean(shown))
            earlier = [text for one in (was, waits) if one is not None for text in (*one.earlier, one.text)]
            return self._keep(replace(note, earlier=_earlier(*earlier, clean(shown))))

    def _make_way(self, key: Key) -> None:
        """The note that has this name is on another image, which had it before:
        it gets the name that this has now."""
        image, note = self._of_others.pop(key, (None, None))
        if image is None or image in self.waiting:
            return
        self._keep(replace(note, path=image[0], state=WAITING, before=note.before or note.text))
        if self.waiting.get(key) == note and image not in self.nowhere:
            del self.waiting[key]
            self.nowhere.discard(key)
            try:
                self.local.forget(self.folder, [key], {WAITING})
            except OSError as error:  # (both texts stay on the new one)
                LOGGER.warning("%s cannot be changed: %s", self.local.path, error)

    def being_typed(self, scan: Scan, text: str, shown: str) -> None:
        """Half a note, for the case that athina ends in the middle of it."""
        with self._memory:
            self._drop_half(but=scan.key)
            try:
                self.local.being_typed(self.folder, note_on(scan, text, clean(shown)))
                self._typed = scan.key
            except OSError as error:  # (told when the note is typed)
                LOGGER.warning("What is typed cannot be kept on this computer: %s", error)

    def typing_ended(self) -> None:
        """If half a note is still kept, nothing was changed."""
        with self._memory:
            self._drop_half()

    def _drop_half(self, but: Key | None = None) -> None:
        if self._typed is None or self._typed == but:
            return
        key, self._typed = self._typed, None
        try:
            self.local.not_typed(self.folder, key)
        except OSError as error:
            LOGGER.warning("%s cannot be changed: %s", self.local.path, error)

    def keep_again(self) -> bool:
        """Whether all that waits is safe on this computer; what is not is tried
        once more."""
        with self._memory:
            for key in list(self.nowhere):
                self._keep(self.waiting[key])
            return not self.nowhere

    def _keep(self, note: Note) -> str:
        before = self.waiting.get(note.key)
        self.waiting[note.key] = note
        try:
            kept, both = self.local.keep(self.folder, note, before.text if before is not None else "")
        except OSError as error:
            LOGGER.warning("A note cannot be kept on this computer: %s", error)
            self.nowhere.add(note.key)
            return error.strerror or str(error)
        self.waiting[note.key] = kept
        self.nowhere.discard(note.key)
        if both:
            self.kept_both.append(kept)
        return ""

    def read(self) -> None:
        """What the folder's file says now. Where it cannot be read, what it
        said before stays, and ``unreadable`` says why."""
        with self._file:
            try:
                raw = self.path.read_bytes()
            except FileNotFoundError:
                if not self._is_there():
                    return
                raw = b""
            except OSError as error:
                self.unreadable = error.strerror or str(error)
                return
            self.unreadable = ""
            table = self._table(raw)
            self.known = table.notes()
            with self._memory:
                self._take_up()
            lost = self._lost(table)  # (only read() and write() change what it looks at)
            for note, there in self._still_there(lost, table) if lost else ():
                with self._memory:
                    self._put_back(note, there.text)
                time.sleep(0.001)  # with hundreds of them a note that is typed comes in between

    def _table(self, raw: bytes) -> NotesTable:
        table, listed = NotesTable(raw, delimiter=self.delimiter, letters=self.letters), self._listed
        times = Counter(begun for key, begun in listed.items() if key[2] is None)

        def is_of_another(line: Note, note: Note) -> bool:
            if line.key != note.key:  # a copy, say, that is there itself
                return line.key in listed and (line.key[2] is not None or listed[line.key] == line.started)
            # An image that was renamed, and this one has its old name.
            return (
                line.key[2] is None and line.started != note.started
                and listed.get(note.key) == note.started and times[line.started] == 1
            )

        table.is_of_another = is_of_another
        return table

    def _is_there(self) -> bool:
        """Whether this is the folder with the data. Where a drive was there can
        be an empty folder without it: what is written into that is out of sight
        as soon as the drive is back."""
        try:
            return any(not name.startswith(".") and name.casefold() not in _NO_DATA for name in os.listdir(self.folder))
        except OSError:
            return False

    def _lost(self, table: NotesTable) -> list[tuple[Note, Note]]:
        """The notes that were written into the file and are gone from it, and
        what it says instead. A program in which it was open, Excel for one, saves
        what it had read then: the notes written since are gone. Or it saves
        without the letters that its own ones have not."""
        lines: dict[object, list[Note]] = {}
        for there in table.notes():
            for what in (there.key, _which(there)):
                lines.setdefault(what, []).append(there)
        found = []
        for key, note in self._in_file.items():
            if key in self.waiting:
                continue
            # (As NotesTable.line_of() finds it. And what it said earlier can
            # stand at the path that the scan had then.)
            there = next((one for one in lines.get(key, ()) if not table.is_of_another(one, note)), None)
            some = [one for one in lines.get(_which(note), ()) if there is None and not table.is_of_another(one, note)]
            for text in (note.text, *reversed(note.earlier)) if some else ():
                same = [one for one in some if text and (one.text == text or without_letters(one.text, text))]
                if len(same) == 1:
                    there = same[0]
                    break
            there = there or Note("")
            now = there.text
            # (Another text that it never had was written by somebody.)
            if now != note.text and (not now or now in note.earlier or without_letters(now, note.text)):
                found.append((note, there))
        return found

    def _still_there(self, lost: list[tuple[Note, Note]], table: NotesTable) -> list[tuple[Note, Note]]:
        """Those whose scan or image is still where it was, or where the list has
        it now. Else it is gone as well. And when it is in another place, another
        line can have the note by now. This asks the drive."""
        listed: dict[str, set[tuple[int, int]]] = {}

        def is_there(note: Note) -> bool:
            path = os.path.join(self.folder, note.path)
            if note.key[2] is None:
                image = ImageFile("", 0, os.stat(path).st_mtime)
                # (Another time: saved again, or it was renamed, and another one has its old name.)
                return started_of(Scan("", "", (image,))) == note.started or _which(note) not in others
            if path not in listed:
                names = [said for name in os.listdir(path) if (said := scan_name(name)) is not None]
                listed[path] = {(int(said.session), int(said.scan_id)) for said in names}
            return note.key[1:] in listed[path]

        theirs = {there.key for _note, there in lost}
        others = {_which(note) for note in table.notes() if note.key not in theirs}
        in_list = self._listed
        moved = match(in_list, [note for note, _there in lost if _which(note) not in others], lambda key: in_list[key])
        place = {id(note): key[0] for key, note in moved.items()}
        found = []
        for note, there in lost:
            for path in dict.fromkeys((note.path, place.get(id(note), note.path))):
                try:
                    if is_there(replace(note, path=path)):
                        found.append((note, there))
                        break
                except (OSError, ValueError):
                    continue
        return found

    def _put_back(self, note: Note, now: str) -> None:
        """It is put back, once. Who takes it out again means it, and then it
        only stays on this computer."""
        if note.key in self.waiting:
            return  # typed anew just now
        del self._in_file[note.key]
        note = replace(note, before=now)
        if not note.put_back:
            self._keep(replace(note, state=WAITING, put_back=True, earlier=_earlier(*note.earlier, note.text, now)))
            self.put_back.append(note)
            return
        self.gone.append(note)
        try:
            self.local.keep(self.folder, replace(note, state=GONE))
        except OSError as error:
            LOGGER.warning("%s cannot be changed: %s", self.local.path, error)

    def write(self) -> bool:
        """Write what waits into the folder's file. False when it could not be:
        ``problem`` says why, and the notes go on waiting."""
        with self._file:
            with self._memory:
                notes = list(self.waiting.values())
            both: list[Note] = []
            now: dict[Key, Note] = {}  # each as it is in the file then
            moved: set[Key] = set()  # what had these paths has another one by now

            def change(raw: bytes) -> bytes:
                both.clear()
                moved.clear()
                table = self._table(raw)
                for note in notes:
                    line = table.line_of(note)
                    was = table.note(line) if line is not None else None
                    said = was.text if was is not None else ""
                    text, theirs = merged(note, said)
                    if theirs:
                        both.append(replace(note, text=text))
                    now[note.key] = replace(
                        note, text=text, before="", state=IN_THE_FOLDER, earlier=_earlier(*note.earlier, note.before, said)
                    )
                    table.put(note, text)
                    if was is not None and was.key != note.key:
                        moved.add(was.key)
                    moved.discard(note.key)
                return table.written() if raw or table.lines else raw

            if notes:
                try:
                    os.stat(self.folder)
                    if not self.path.exists() and not self._is_there():
                        raise Unreachable("the folder is empty, as if its drive were not connected")
                    raw = rewrite(self.path, change)
                except Exception as error:  # whatever it is: the notes are not there
                    LOGGER.info("%s cannot be written", self.path, exc_info=True)
                    self.problem = self._why_not(error)
                    return False
                self.known = self._table(raw).notes()
            self.problem = ""
            with self._memory:
                self.kept_both += both
                for key in moved:
                    self._in_file.pop(key, None)
                    if key in now:
                        now[key] = replace(now[key], text="")
                for note in notes:
                    if now[note.key].text:
                        self._in_file[note.key] = now[note.key]
                    else:
                        self._in_file.pop(note.key, None)
                done = [note for note in notes if self.waiting.get(note.key) == note]
                for note in done:
                    del self.waiting[note.key]
                    self.nowhere.discard(note.key)
                try:
                    self.local.forget(self.folder, moved, {IN_THE_FOLDER})  # (what was typed meanwhile waits)
                    self.local.written(self.folder, [(note.text, now[note.key]) for note in done])
                except OSError as error:  # (the next time the same words are merged again)
                    LOGGER.warning("%s cannot be changed: %s", self.local.path, error)
                for note in notes:
                    if note.key in self.waiting:  # typed anew meanwhile, after what the file says now
                        self._keep(replace(self.waiting[note.key], before=now[note.key].text))
        return True

    def _why_not(self, error: Exception) -> str:
        if isinstance(error, Unreachable):
            return str(error)
        if isinstance(error, FileNotFoundError):
            return "the folder is not there now"
        if isinstance(error, PermissionError) or getattr(error, "errno", None) == errno.EROFS:
            if os.name == "nt" and self.path.exists():
                return f"{NOTES_NAME} is protected, or open in another program"
            return "this folder cannot be written"
        return f"{NOTES_NAME} cannot be written ({getattr(error, 'strerror', None) or error})"
