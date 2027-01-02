"""The scans in a data folder, for File > Scan List… (:mod:`pyathina.scan_window`):
which files are one scan, whether it is finished, and the notes on it.

A beamline saves the images of a series one by one, each in a file of its own
with the ScanID in its name. How they are called the user says in Preferences >
Scan List (:mod:`pyathina.scan_patterns`). As it comes these are the names of
MAXPEEM:

* ``20260612_101530-20260610-0390.dat``: the time of the image, the date of the
  session, the ScanID;
* ``20260428_092010-20260428-0019-000032.dat``: one time for the whole series,
  the date of the session, the ScanID and a running number.

ScanIDs begin anew with each session, and a folder can hold several scans. What
a folder is called is shown and not interpreted: everybody names them
differently. But one without other folders in it, whose images no line of the
Preferences fits, is a scan itself when their names differ only in a number
(:func:`pyathina.scan_patterns.series_in`); its name is the ScanID then.

* :class:`Finder` looks through the folder, again and again, and gives its scans
  (:class:`Scan`). It is made for a thread, and for a drive that is slow or gone.
* :func:`is_finished` decides whether a scan is finished, and nothing else does.
* :class:`Notes` keeps what is typed in the list in "ScanNotes.csv" there, and
  the marks (the stars) in a column of their own.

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
import math
import os
import re
import stat
import statistics
import threading
import time
import uuid
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cached_property
from io import StringIO
from itertools import islice
from pathlib import Path
from time import monotonic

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
from pyathina.scan_patterns import MAXPEEM, Rules, ScanName, is_of_series, numbers_of, of_folder, series_in
from pyathina.settings import SETTINGS_FILE_ENV
from pyathina.stxm_hdr import STXM_HEADER_SUFFIX, head_is_stxm
from pyathina.text_spectra import head_is_elmitec

LOGGER = logging.getLogger(__name__)

# Which scan it is, or which single image: its path from the chosen folder, its
# session and its ScanID, as numbers (None without). Excel makes 390 of 0390. A
# ScanID that is any text stays as it is.
Key = tuple[str, int | None, int | str | None]


# ------------------------------------------------------------- the files
def scan_name(name: str, rules: Rules = MAXPEEM) -> ScanName | None:
    """What the name of a file says, if a line fits it. (Of a folder that is a
    scan: :func:`_with_series`.)"""
    found = rules.read(name)
    return found[1] if found is not None else None


def _stem(name: str) -> str:
    return composed(os.path.splitext(name)[0])


def natural(text: str) -> list:
    """#2 comes before #10."""
    return [(0, int(part), "") if part.isdecimal() else (1, 0, part) for part in re.split(r"(\d+)", text.casefold())]


@dataclass(frozen=True)
class ImageFile:
    """A file as its folder lists it."""

    name: str
    size: int
    modified: float  # by the clock of the drive
    said: ScanName | None = None  # by its name

    @property
    def order(self) -> tuple:
        """In the order of time: by the names, which have it from the instrument;
        without a time there, by the running number, else by the time of the file."""
        taken, number = (self.said.taken, self.said.number) if self.said else (datetime.min, -1)
        if taken is None:
            return datetime.min, number, self.modified, natural(self.name), self.name
        return taken, number, 0.0, [], self.name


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
    if any(file.said.taken is None for file in files):
        return files  # no clock on the wall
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
    # An attribute that another program added can move the first name to the end
    # of the file; the names of the groups are at its beginning then.
    return b"pyathina_format" not in head and not (b"Notebooks" in head and b"metadata" in head)


# ------------------------------------------------------------- the scans
@dataclass(frozen=True)
class Scan:
    """A row of the list: a scan, which is the files of one folder with one
    session date (or none) and ScanID; or an image of its own, which has neither."""

    folder: str  # of its files
    path: str  # from the chosen folder; of an image with its name
    files: tuple[ImageFile, ...]  # in the order of time
    session: str = ""  # "20260610"
    scan_id: str = ""  # "0390"
    left_out: int = 0  # files of the same names of another kind (a PNG of each image)
    other_kind: tuple[ImageFile, ...] = ()  # files of another kind, too, of which there is none of this one
    empty: tuple[ImageFile, ...] = ()  # files of it that hold nothing, or nothing yet
    no_image: tuple[ImageFile, ...] = ()  # and those that are something else, or damaged
    gone: tuple[ImageFile, ...] = ()  # from scan_now(): those that were there in the list
    finished: bool | None = None  # None: it cannot be told yet
    rules: Rules = MAXPEEM  # by which its files were found

    @property
    def is_scan(self) -> bool:
        return bool(self.scan_id)

    @property
    def is_text(self) -> bool:
        """Whether its ScanID is any text, not a number."""
        said = self.files[0].said
        return said is not None and said.is_text

    @property
    def series(self) -> str:
        """Where the folder is the scan: what the names of its files have in
        common, as :func:`series_in` says it."""
        said = self.files[0].said
        return said.series if said is not None else ""

    @cached_property
    def key(self) -> Key:
        return key_of(self.path, self.session, self.scan_id, self.is_text)

    @cached_property
    def rank(self) -> tuple:
        """The place of its ScanID: first the numbers, then the texts."""
        which = self.key[2]
        return (1, 0, natural(which)) if isinstance(which, str) else (0, which or 0, [])

    @cached_property
    def size(self) -> int:
        return sum(file.size for file in self.files)

    @cached_property
    def started(self) -> datetime:
        first = self.files[0]
        if first.said is not None and first.said.taken is not None:
            return first.said.taken
        try:
            # (The first in the list was written last where energies go down.)
            return datetime.fromtimestamp(min(file.modified for file in self.files))
        except (OverflowError, OSError, ValueError):
            return datetime(1970, 1, 1)

    @cached_property
    def offset(self) -> str:
        """How far the clock of ``started`` is from UTC, "+02:00": the time of a
        file is another one on the clock of another country. "" where the names of
        the files say the time, which is the same everywhere."""
        first = self.files[0]
        if first.said is not None and first.said.taken is not None:
            return ""
        try:
            when = datetime.fromtimestamp(min(file.modified for file in self.files), timezone.utc)
            return when.astimezone().isoformat(timespec="seconds")[19:]
        except (OverflowError, OSError, ValueError):
            return ""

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
    def missing(self) -> list[int | str]:
        """The running numbers between the first and the last that no file has,
        "3 to 9" where these are many; none where they do not count one by one.
        The number of a series can be an energy: there a long gap says nothing."""
        numbers = sorted({
            file.said.number for file in (*self.files, *self.empty) if file.said is not None and file.said.number >= 0
        })
        steps = [later - one for one, later in zip(numbers, numbers[1:])]
        if not steps or sum(steps) >= 2 * len(numbers) and (self.series or statistics.median(steps) > 1):
            return []
        if self.series and (any(not isinstance(number, int) for number in numbers) or math.gcd(*steps) > 1):
            return []  # energies perhaps, in steps of a half or of two
        others = {file.said.number for file in (*self.no_image, *self.other_kind)}
        there = sorted({*numbers, *(number for number in others if numbers[0] < number < numbers[-1])})
        found = []
        for one, later in zip(there, there[1:]):
            found += range(one + 1, later) if later - one < 4 else [f"{one + 1} to {later - 1}"]
        return found


def number_of(digits: str) -> int | None:
    digits = digits.strip()
    return int(digits) if digits.isdecimal() else None


def key_of(path: str, session: str, scan_id: str, is_text: bool = False) -> Key:
    """(The path as it comes back from a table that Excel, or somebody on
    Windows, has saved.) ``is_text``: also a ScanID of digits is a text."""
    path = storable(composed(path)).replace("\\", "/").strip()
    which: int | str | None = None if is_text else number_of(scan_id)
    # (Beside a single image it is a word of somebody's.)
    if which is None and (is_text or path and not may_be_image(path.rpartition("/")[2])):
        which = storable(composed(scan_id)).strip() or None
    return path, number_of(session), which


_FORMAT = {ending: one for one in reversed(file_formats.FORMATS) for ending in one.extensions}


def _ending(file: ImageFile) -> str:
    return os.path.splitext(file.name)[1].casefold()


def _kind(file: ImageFile) -> str:
    """.tif and .tiff are one kind of file."""
    return _FORMAT[_ending(file)].name if _ending(file) in _FORMAT else _ending(file)


def _of_one_kind(files: list[ImageFile]) -> list[ImageFile]:
    """The images of a scan, each once: beside each .dat file there can be a
    picture of the same image, or a TIFF."""
    endings = Counter(map(_ending, files))
    if len(endings) < 2:
        return files
    kinds = Counter(map(_kind, files))

    def rank(file: ImageFile) -> tuple:
        kind, ending = _kind(file), _ending(file)
        return ending != ".dat", ending in file_formats.PICTURE_SUFFIXES, -kinds[kind], -endings[ending], ending

    best = _kind(min(files, key=rank))
    images: dict[str, ImageFile] = {}
    for file in sorted((file for file in files if _kind(file) == best), key=rank):
        images.setdefault(_stem(file.name), file)
    return list(images.values())


def scans_of(
    folder: str, relative: str, files: Iterable[ImageFile], no_image: Iterable[ImageFile] = (), rules: Rules = MAXPEEM
) -> list[Scan]:
    """The scans and the single images of one folder. ``relative``: its path
    from the chosen folder, "" for that itself. ``no_image``: files with a scan's
    name that are none inside. They are kept beside the scan, to be told: one can
    be a damaged image, and all after it have moved up by one."""
    others: dict[tuple, list[ImageFile]] = {}
    for file in no_image:
        others.setdefault(file.said.which, []).append(file)
    series: dict[tuple, list[ImageFile]] = {}
    found = []
    for file in files:
        if file.said is not None:
            series.setdefault(file.said.which, []).append(file)
        else:
            found.append(Scan(folder, f"{relative}/{file.name}" if relative else file.name, (file,), rules=rules))
    for which, own in series.items():
        full = [file for file in own if file.size]
        kept = _of_one_kind(full)
        if not kept:
            continue
        kept = _in_order(kept)
        kind, there = _kind(kept[0]), {_stem(file.name) for file in kept}

        def not_there(some: Iterable[ImageFile], of_its_kind: bool = True) -> tuple[ImageFile, ...]:
            """Those of which no image is kept, in the order of time."""
            return tuple(sorted(
                (file for file in some if (_kind(file) == kind) == of_its_kind and _stem(file.name) not in there),
                key=lambda file: file.order,
            ))

        empty = not_there(file for file in own if not file.size)
        no_image, said = not_there(others.get(which, ())), kept[0].said
        there.update(_stem(file.name) for file in (*empty, *no_image))
        other_kind = not_there(full, of_its_kind=False)
        found.append(Scan(
            folder, relative or ".", tuple(kept), said.session, said.scan_id, len(full) - len(kept) - len(other_kind),
            other_kind, empty, no_image, rules=rules,
        ))
    return found


def _with_series(folder: str, files: Iterable[ImageFile], is_image: Callable[[ImageFile], bool]) -> list[ImageFile]:
    """The files of a folder that has no others in it, those of its series with
    the folder's name for a ScanID. ``is_image``: False for one that is known to
    be none; it can be a damaged one of the series, but does not count for it."""
    files = list(files)
    rest = {file.name: _stem(file.name) for file in files if file.said is None}
    images = [rest[file.name] for file in files if file.said is None and file.size and is_image(file)]
    series = series_in(images, alone=len(rest) == len(files))
    said = of_folder(folder, series)
    if not series or any(file.said is not None and file.said.which == said.which for file in files):
        return files  # (a line reads the same ScanID in other names: they must not be mixed)
    return _of_series(files, said)


def _of_series(files: list[ImageFile], said: ScanName) -> list[ImageFile]:
    numbers = numbers_of(said.series, [_stem(file.name) for file in files if file.said is None])
    return [
        replace(file, said=said._replace(number=numbers[stem]))
        if file.said is None and (stem := _stem(file.name)) in numbers else file
        for file in files
    ]


def _unlike_the_others(files: Iterable[ImageFile]) -> list[ImageFile]:
    """Files with a scan's name that may be something else: a table of the
    energies, an experiment saved beside the raw files. To look inside of each
    file would take minutes on a slow drive; but the images of a scan are of one
    size mostly, and nothing else is of just that size. (Of a folder that is a
    scan each is looked at, as single images are: tables can be numbered, too.)"""
    alike: dict[tuple, list[ImageFile]] = {}
    for file in files:
        kind = os.path.splitext(file.name)[1].casefold()
        if file.said is not None and file.size and kind in _LOOK_INSIDE:
            itself = file.name if file.said.series else ""
            alike.setdefault((file.said.which, kind, file.size, itself), []).append(file)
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
    if first is not None and all(file.said.taken is not None for file in files) and files[-1].said.taken != first:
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
    where there is one. (Both: a counter can be set back, and a clock.) Without a
    session, or with a text for a ScanID, nothing tells that one had to end before
    the other: two instruments can write there."""
    sessions: dict[str, list[Scan]] = {}
    for scan in scans:
        if scan.session and not scan.is_text:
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
    number: int  # by which the drive knows it, whatever its name is
    files: dict[str, ImageFile]  # with what the lines read in their names
    settled: frozenset[str]  # files that were the same at two looks
    unlike: tuple[ImageFile, ...]  # of a scan, but perhaps no image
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

    def __init__(
        self, root: str, rules: Rules = MAXPEEM, *, clock: Callable[[], float] = monotonic, before: Finder | None = None
    ) -> None:
        """``before``: one of the same folder, with other rules: what it has seen
        inside of the files need not be read again."""
        self.root, self.rules = root, rules
        self._clock = clock
        self._known: dict[str, _Folder] = {}
        self._seen: dict[Key, Seen] = {}
        # What holds_image() said.
        self._inside: dict[str, tuple[int, float, bool]] = dict(before._inside) if before is not None else {}
        self._notes_above: list[str] = []  # folders around the chosen one with a file of notes
        self._looks = 0
        self._inside_until = 0.0
        self._found_out: set[str] = set()  # folders with a file that is no image, as is known now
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
            for relative, folder in self._known.items() for scan in folder.scans if not scan.is_scan
            for file in scan.files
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
        # (Another folder with its old name, whose files have the same names, too.)
        everything = everything or before is not None and before.number != info.st_ino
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
                said = scan_name(name, self.rules)
                if _is_hidden(about) or not about.st_size and said is None and not self.rules.folders:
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
        same = same and bool(before.folders or before.links) == bool(folders or links)
        folder = _Folder(
            path, info.st_mtime_ns, info.st_dev, info.st_ino, files, frozenset(settled), before.unlike if same else (),
            tuple(folders), tuple(links), before.scans if same else [], begun, 0.0, has_notes, again,
        )
        for file in () if same else _unlike_the_others(files.values()):
            if self._clock() > self._inside_until:
                break
            self._ask_inside(os.path.join(path, file.name), file)
            going.step()
        if not same:
            self._read(folder, relative)
        folder.ended = self._clock()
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
        for relative in self._found_out & found.keys():
            self._found_out.remove(relative)
            self._read_again(found[relative], relative)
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

    def _read(self, folder: _Folder, relative: str) -> None:
        """Its scans and single images. (What is known to be no image is none of
        a scan's files; of the single ones :meth:`_look` leaves it out.)"""

        def is_image(file: ImageFile) -> bool:
            return self._inside.get(os.path.join(folder.path, file.name)) != (file.size, file.modified, False)

        files = list(folder.files.values())
        if self.rules.folders and not (folder.folders or folder.links):
            files = _with_series(folder.path, files, is_image)
        images, others = [], []
        for file in files:
            if file.said is not None or file.size:  # (an empty file is no single image)
                (images if file.said is None or is_image(file) else others).append(file)
        folder.unlike = tuple(_unlike_the_others(files))
        folder.scans = scans_of(folder.path, relative, images, others, self.rules)

    def _read_again(self, folder: _Folder, relative: str) -> None:
        """A file in it is no image: so there are fewer in a scan, or it is none.
        It has not grown, it was counted wrongly."""
        self._read(folder, relative)
        for scan in folder.scans:
            seen = self._seen.get(scan.key)
            if scan.is_scan and (seen is None or (seen.files, seen.size) != (len(scan.files), scan.size)):
                grew = seen is not None and seen.grew
                self._seen[scan.key] = Seen(len(scan.files), scan.size, since=folder.ended, grew=grew)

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
            if self._ask_inside(path, file) and not self._inside[path][2]:
                self._found_out.add(relative)  # (read again before it is shown: there can be thousands in it)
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
            if not may_be_image(entry.name):
                continue
            said = scan_name(entry.name, scan.rules)
            if scan.series:
                is_own = said is None and is_of_series(scan.series, _stem(entry.name))
            else:
                is_own = said is not None and said.which == scan.key[1:]
            if not is_own or not entry.is_file():
                continue
            about = entry.stat()
            if not _is_hidden(about):
                files.append(ImageFile(entry.name, about.st_size, about.st_mtime, said))
    if scan.series:
        files = _of_series(files, of_folder(scan.folder, scan.series))
    names = {file.name for file in files}
    files = [file for file in files if not _is_read_along(file.name, names)]
    others = []
    for file in _unlike_the_others(files):
        path = os.path.join(scan.folder, file.name)
        if not cloud_files.is_online_only(path) and not holds_image(path):
            files.remove(file)
            others.append(file)
    gone = tuple(file for file in scan.files if file.name not in names)
    if files and len(gone) == len(scan.files):
        raise Unreachable("It has other files now than in the list. Wait for the next look, then choose it again.")
    found = scans_of(scan.folder, "", files, others, scan.rules)
    if not found:
        raise Unreachable("Its files are empty." if files else "Its files are no longer there.")
    [now] = found
    grew = len(now.files) > len(scan.files) or now.size > scan.size
    return replace(now, path=scan.path, finished=False if grew else scan.finished, gone=gone)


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
MARKS_NAME = "ScanMarks.csv"  # only on this computer: an older athina knows nothing of it
_OF_SCAN = ("Session", "ScanID", "Path", "Started", "Files")
NOTES, MARKED = "Notes", "Marked"  # the columns that are typed, each kept by a Notes of its own
OFFSET = "UTC offset"  # of the time in "Started"; an athina before 1.81.0 leaves it as it is
COLUMNS = (*_OF_SCAN, NOTES, MARKED, OFFSET)
YES, NO = "yes", "no"  # what is in the column of the marks: "no" where one was taken away
_NOT_MARKED = {"no", "n", "0", "false", "-", "☆"}  # as a person may write it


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
    is_typed_elsewhere: bool = False  # half a note, in another athina that runs
    is_text: bool = False  # the ScanID, also one of digits
    is_mark: bool = False  # the text is that of the column of the marks
    beside: str = ""  # of a mark: the note that the list showed there
    marked: bool = False  # only from Notes.all()
    offset: str = field(default="", compare=False)  # that of ``started`` from UTC, see Scan.offset

    @property
    def key(self) -> Key:
        return key_of(self.path, self.session, self.scan_id, self.is_text)


def note_on(scan: Scan, text: str, before: str = "") -> Note:
    return Note(
        scan.path, scan.session, scan.scan_id, started_of(scan), str(len(scan.files)), clean(text), before,
        is_text=scan.is_text, offset=scan.offset,
    )


def clean(text: str) -> str:
    """A note without the blanks around it."""
    return storable(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def started_of(scan: Scan) -> str:
    """As the table has it."""
    return f"{scan.started:%Y-%m-%d %H:%M:%S}"


def _on_this_clock(started: str, offset: str) -> tuple[str, str]:
    """The time of a line and its offset from UTC, as this computer would have
    written them. A line without an offset stays as it is."""
    try:
        when = datetime.fromisoformat(started + offset).astimezone() if offset else None
    except (OverflowError, OSError, ValueError):  # (a person can have written anything there)
        when = None
    return (started, offset) if when is None else (f"{when:%Y-%m-%d %H:%M:%S}", when.isoformat(timespec="seconds")[19:])


def _which(note: Note) -> object:
    """The scan or the image of a note, wherever it is."""
    return _sign(note.key, note.started) if note.key[2] is not None else note.started


def _sign(key: Key, started: str) -> tuple:
    """What tells a scan from all others, wherever it is. Without a session the
    same ScanID is in many a folder: then with its time."""
    return key[1:] if key[1] is not None else (*key[1:], started)


def _is_exact(key: Key) -> bool:
    """Whether the ScanID is a number of a session, which says all."""
    return key[1] is not None and isinstance(key[2], int)


def _is_known_by_time(key: Key) -> bool:
    """A single image, or a scan without a session: when it or its folder is
    renamed, another one can have its old name, and only the time tells them
    apart."""
    return key[2] is None or key[1] is None or _is_folder(key)


def _is_folder(key: Key) -> bool:
    """Whether a scan is called as its folder: so is one that is the folder."""
    return key[2] is not None and key[2] == key[0].rpartition("/")[2]


def _of_time(note: Note, others: Sequence[Key]) -> list[Key]:
    """Those of the scans or images of a note's time that can be its own under
    another name. A folder that is a scan has another ScanID then; one that the
    file names say has not."""
    if note.key[2] is None:
        return list(others)
    return [key for key in others if key[2] == note.key[2] or _is_folder(key) and _is_folder(note.key)]


def _signs_elsewhere(key: Key, started: str) -> list[tuple]:
    """By what a scan or an image is known when its folder was renamed: the
    surest of what :func:`match` goes by, first. An image that was renamed itself
    by its time alone: others can be of the same second."""
    if key[2] is None:
        return [("image", key[0].rpartition("/")[2], started), ("time", started)] if started else []
    return [_sign(key, started), *([("folder", started)] if started and _is_folder(key) else [])]


def _more_signs(key: Key, started: str) -> list[tuple]:
    """Where the names are read in another way than before, or Excel has made
    12 of the text 0012: by what else a scan is known, the surest first. The
    ScanID as a number, in its folder; its time, in its folder; and the time of a
    folder that is a scan itself, and was renamed."""
    path, _session, which = key
    signs = [("ScanID", path, number_of(which) if isinstance(which, str) and which.isdecimal() else which)]
    if started:
        signs.append(("time", path, started))
        if path.rpartition("/")[2] == which:
            signs.append(("folder", started))
    return signs


def _signs_of_time(key: Key, started: str) -> list[tuple]:
    """Those of :func:`_more_signs` that go by the time alone; an image has the
    one of its folder."""
    if key[2] is None:
        return [("time", key[0].rpartition("/")[0] or ".", started)]
    return [sign for sign in _more_signs(key, started) if sign[0] != "ScanID"]


def _may_be_one(one: Key, other: Key) -> bool:
    """Whether :func:`_more_signs` count between these two."""
    return not (_is_exact(one) and _is_exact(other)) and (one[1] == other[1] or None in (one[1], other[1]))


def match(
    keys: Iterable[Key], notes: Iterable[Note], started: Callable[[Key], str] = lambda _key: "",
    stays: Callable[[Key, Note], bool] = lambda _key, _note: False,
) -> dict[Key, Note]:
    """Which note belongs to which scan: the first with its session, ScanID and
    path. Else, where the folder was renamed or moved, the only one with its
    session and ScanID that belongs to no other scan of the list; or the only
    one with the same of :func:`_more_signs`. The time is no sign where another
    scan or image has it, too: files that were copied can all be of one second.

    A single image has no ScanID. After its folder or itself was renamed it is
    known by its time (``started``) and its name, or by its time alone. So it is
    when another image was saved under its old name since; and so is a scan
    without a session. ``stays``: whether a note is still on what has its old
    name, though this scan has its time."""
    keys = set(keys)
    found: dict[Key, Note] = {}
    left: list[Note] = []
    of_another_time: list[Note] = []
    for note in notes:
        if note.key not in keys:
            left.append(note)
        elif _is_known_by_time(note.key) and note.started and started(note.key) not in ("", note.started):
            of_another_time.append(note)
        else:
            found.setdefault(note.key, note)
    if of_another_time:
        by_time: dict[tuple[bool, str], list[Key]] = {}
        for key in keys:
            if _is_known_by_time(key):
                by_time.setdefault((key[2] is None, started(key)), []).append(key)
        times: dict[tuple[bool, str], list[Key]] = {}
        for note in (*left, *of_another_time):
            if _is_known_by_time(note.key):
                times.setdefault((note.key[2] is None, note.started), []).append(note.key)
        at_home = set(found)
        for note in of_another_time:
            time = note.key[2] is None, note.started
            there = _of_time(note, by_time.get(time, ()))
            is_image = note.key[2] is None
            if len(there) > 1 and not is_image:  # (a copy can have its own by now)
                there = [key for key in there if key not in at_home] or there
            if len(there) == len(_of_time(note, times[time])) == 1 and not stays(there[0], note):
                if there[0] not in found:
                    found[there[0]] = note
                    continue
                if note.text in found[there[0]].earlier:
                    continue  # it has been changed there since
            # Renamed and copied: nobody can tell which of them has the note, but this one has it not.
            # (An image can have been saved again: two others of its name and time without a note say more.)
            copies = there if not is_image else [
                key for key in there
                if key not in at_home and key[0].rpartition("/")[2] == note.key[0].rpartition("/")[2]
            ]
            if len(copies) > is_image and not any(stays(key, note) for key in copies):
                continue
            found.setdefault(note.key, note)  # the same image, saved again; or the scan has another first image
    if not left:
        return found
    of_images = any(note.key[2] is None for note in left)
    # (Mostly all ScanIDs are numbers of a session, and nothing more is asked.)
    more = not all(key[2] is None or _is_exact(key) for key in (*keys, *(note.key for note in left)))

    def signs(key: Key, begun: str) -> list[tuple]:
        if key[2] is not None:
            return [_sign(key, begun), *(_more_signs(key, begun) if more else ())]
        return [(begun, key[0].rpartition("/")[2]), (begun,)] if begun else []

    of_keys = [
        (key, signs(key, started(key) if key[2] is None or more else "")) for key in keys
        if key not in found and (of_images or key[2] is not None)
    ]
    of_notes = [(note, signs(note.key, note.started)) for note in left]
    times = Counter(sign for key in keys for sign in _signs_of_time(key, started(key))) if more else {}
    for which in range(4 if more else 2):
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
            if len(some) == len(without[sign]) == 1 and times.get(sign, 1) == 1:
                key = without[sign][0]
                if which == 0 or key[2] is None or _may_be_one(key, some[0].key):
                    found[key] = some[0]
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
    which is kept. Of a mark the last word counts; one that never was in the file
    needs no "no"."""
    mine = note.text
    if note.is_mark:
        return ("" if mine == NO and not theirs else mine), False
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


def _is_first_image_of(image: Note, scan: Note) -> bool:
    """Whether a line is on the image with which a scan of a ScanID of text
    begins. athina 1.63 to 1.66 knows no such ScanID: it shows the note of that
    scan on this image, and writes the scan's line as a line of the image when
    the note is changed there."""
    return (
        image.key[2] is None and isinstance(scan.key[2], str) and bool(scan.started) and image.started == scan.started
        and (image.key[0].rpartition("/")[0] or ".") == scan.key[0]
    )


def _goes_on(text: str, before: str) -> bool:
    """Whether a text is ``before`` with something added, as :func:`merged` or a
    person adds it."""
    there, was = _parts(text), _parts(before)
    return bool(before) and (text.startswith(before) or bool(was) and all(part in there for part in was))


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

    # A quotation mark too many, typed in an editor, would take all the lines
    # after it for one cell. So that line by itself, as it stands; a cell of
    # several lines above or below it (Alt+Return in Excel) stays one cell.
    found: list[_Line] = []
    at = 0
    while at < len(lines):
        first = at
        reader = csv.reader((text for text, _raw in islice(lines, first, None)), delimiter=delimiter, strict=True)
        try:
            for cells in reader:
                found.append(row(cells, lines[at : first + reader.line_num]))
                at = first + reader.line_num
        except csv.Error:
            text = lines[at][0].rstrip("\r\n")
            try:
                cells = next(csv.reader([text], delimiter=delimiter, strict=True), [])
            except csv.Error:
                cells = text.split(delimiter)
            found.append(row(cells, [lines[at]]))
            at += 1
    return found


def for_excel(text: str) -> str:
    """Excel takes "3/4" for a day in April, "0389" for 389 and "-5 V bias" for a
    formula, and so they were saved. After a tab, or a blank, they are text to
    it. (Both go when the file is read.)"""
    if re.fullmatch(r"[\s.,:/%+eE-]*\d[\d\s.,:/%+eE-]*", text) and not re.fullmatch(r"[1-9]\d{0,14}|0", text):
        return f"\t{text}"
    return f" {text}" if text[:1] in ("=", "+", "-", "@") else text


def _title(cell: str) -> str:
    return re.sub(r"[^a-z]", "", cell.casefold())


def _as_mark(cell: str) -> str:
    """A person may write anything for a mark: x, 1, a star."""
    return "" if not cell else NO if cell.casefold() in _NOT_MARKED else YES


class NotesTable:
    """"ScanNotes.csv": its lines and columns in their order, with whatever
    else somebody has written there. ``what``: the column that is asked for as
    the text of a line, the notes or the marks."""

    def __init__(
        self, raw: bytes = b"", *, delimiter: str = ",", columns: Sequence[str] = COLUMNS, letters: str = WESTERN,
        what: str = NOTES,
    ) -> None:
        self.columns, self.what = tuple(columns), what
        self._other = MARKED if what == NOTES else NOTES
        # Whether a line, the first, is known to be on another scan or image than a note.
        self.is_of_another: Callable[[Note, Note], bool] = lambda _line, _note: False
        # Whether a line with another path is on the scan of a note: one of the two paths is of before a renaming.
        self.is_renamed: Callable[[Note, Note], bool] = lambda _line, _note: False
        self.first_line = ""  # "sep=;", which tells Excel the delimiter
        self.above: list[list[str]] = []  # the titles of the columns
        self.titles: list[str] = []
        self.lines: list[list[str]] = []
        text, self.written_in = _lines(raw, letters)
        # Lines in UTF-8 and lines in other letters: no program but athina reads both.
        self.is_mixed = self.written_in == "utf-8-sig" and any(part for _line, part in text)
        tried = ["\t", ";", ",", delimiter]
        if text and (said := re.fullmatch(r"sep=([^\r\n])[ \t]*[\r\n]*", text[0][0], re.IGNORECASE)):
            self.first_line, text, tried = f"sep={said[1]}", text[1:], [said[1]]
        for self.delimiter in tried:
            rows = _rows(text, self.delimiter)
            at = next((at for at, row in enumerate(rows) if self._are_titles({_title(cell) for cell in row})), None)
            if at is not None:
                self.above, self.titles, self.lines = rows[:at], rows[at], rows[at + 1 :]
                break
        else:
            if any(line.strip() for line, _raw in text):  # something else: it stays, and the notes come below
                self.above = _rows(text, self.delimiter)
        there = {_title(cell) for cell in self.titles}
        # Of a table without a column of ours only what is needed comes again
        # (that of the marks with the first one, see _put()).
        ours = self.columns if not there or self.columns != COLUMNS else ("Session", "ScanID", "Path", NOTES)
        self.titles += [column for column in ours if _title(column) not in there]
        # The first column of a name; but "Notes" itself before "Notes 2", wherever they are.
        by_name = sorted(enumerate(self.titles), key=lambda one: (one[1].strip().casefold() == _title(one[1]), -one[0]))
        self._at = {_title(cell): at for at, cell in by_name}
        self._of_key: dict[Key, list[list[str]]] = {}  # the lines of each scan, once line_of() has asked
        self._of_sign: dict[tuple, list[list[str]]] = {}  # the same, by _signs_elsewhere()

    @staticmethod
    def _are_titles(cells: set[str]) -> bool:
        return "scanid" in cells and not cells.isdisjoint({_title(NOTES), _title(MARKED)})

    def cell(self, line: list[str], column: str) -> str:
        at = self._at.get(_title(column))
        return line[at].strip() if at is not None and at < len(line) else ""

    @staticmethod
    def _scan_id(note: Note) -> str:
        """As it is written. One that is any text comes after a tab: so it stays
        text to Excel, which makes 12 of 0012 and a day of 3-4 or MAR1. And so
        :meth:`note` knows it. (An older athina reads it without the tab.)"""
        return f"\t{note.scan_id}" if note.is_text else note.scan_id

    def _put(self, line: list[str], column: str, text: str) -> None:
        at = self._at.get(_title(column))
        if at is None:
            # (A table of an older athina gets the marks' column with the first
            # one, and that of the offsets, beside its times, with a new note.)
            if not text or column != self.what and (column != OFFSET or "started" not in self._at):
                return
            at = self._at[_title(column)] = len(self.titles)
            self.titles.append(column)
        line += [""] * (at + 1 - len(line))
        text = storable(text)
        line[at] = for_excel(text) if _title(column) in ("path", "notes", "started", "utcoffset") else text

    def note(self, line: list[str]) -> Note:
        at, text = self._at["scanid"], clean(self.cell(line, self.what))
        started, offset = _on_this_clock(self.cell(line, "Started"), self.cell(line, OFFSET))
        return Note(
            *(self.cell(line, column) for column in ("Path", "Session", "ScanID")), started, self.cell(line, "Files"),
            text if self.what == NOTES else _as_mark(text), offset=offset,
            is_text=at < len(line) and line[at].startswith("\t") and bool(line[at].strip()), is_mark=self.what == MARKED,
        )

    def _is_of_the_other(self, line: list[str]) -> bool:
        """Whether a line is there for the other column alone: a scan with a mark
        and no note, say. (Its note can be in a line with the path it had then.)"""
        return not self.cell(line, self.what) and bool(self.cell(line, self._other))

    def notes(self) -> list[Note]:
        """The lines that belong to a scan or to an image."""
        found = (self.note(line) for line in self.lines if not self._is_of_the_other(line))
        return [note for note in found if note.path or note.key[2] is not None]

    def line_of(self, note: Note) -> list[str] | None:
        """The line of its scan. One with another path is it only when it says
        what the list showed as this scan's note: a copy of the scan can lie
        there, with a note of its own. (It can say the same.) Or when the scan is
        at one of the two paths no longer: somebody else has noted it since its
        folder was renamed. A mark goes to the note that the list showed with it."""
        if not self._of_key:
            self._of_sign.clear()
            for line in self.lines:
                there = self.note(line)
                self._of_key.setdefault(there.key, []).append(line)
                for sign in _signs_elsewhere(there.key, there.started):
                    self._of_sign.setdefault(sign, []).append(line)
        own = [line for line in self._of_key.get(note.key, ()) if not self.is_of_another(self.note(line), note)]
        without = next(iter(own), None)
        for line in own:
            if not self._is_of_the_other(line):
                return line
        renamed = self._renamed(note)
        if not note.before and (without is not None or not note.beside):
            # (Hundreds may be marked at once: only what was renamed needs all the lines.)
            return renamed if renamed is not None else without
        moved, with_note = [], []
        for line in self.lines:
            other = self.note(line)
            if other.key == note.key or self.is_of_another(other, note):
                continue
            if (
                note.before and self._is_same(other, note)
                and (
                    other.text == note.before
                    or without_letters(other.text, note.before) or without_letters(note.before, other.text)
                )
            ):
                moved.append(line)
            elif note.beside and clean(self.cell(line, self._other)) == note.beside and self._is_same(other, note):
                with_note.append(line)
        if len(moved) == 1:
            return moved[0]
        if renamed is not None:
            return renamed
        return with_note[0] if without is None and len(with_note) == 1 else without

    def _renamed(self, note: Note) -> list[str] | None:
        """The only line on the same scan with another path, where it is known
        that this is no copy of it."""
        some = {
            id(line): line for sign in _signs_elsewhere(note.key, note.started) for line in self._of_sign.get(sign, ())
            if not self._is_of_the_other(line)
        }
        found = [line for line in some.values() if (other := self.note(line)).key != note.key and self.is_renamed(other, note)]
        return found[0] if len(found) == 1 else None

    @staticmethod
    def _is_same(other: Note, note: Note) -> bool:
        """Whether they are of one scan or image, wherever it is, by what
        :func:`match` goes by."""
        if None in (other.key[2], note.key[2]):
            if _is_first_image_of(other, note):
                return True  # (the scan's line, as an athina before 1.70 has written it again)
            return other.key[1:] == note.key[1:] and bool(note.started) and other.started == note.started
        if _which(other) == _which(note):
            return True
        signs = set(_more_signs(note.key, note.started))
        return _may_be_one(other.key, note.key) and not signs.isdisjoint(_more_signs(other.key, other.started))

    def _drop_if_empty(self, line: list[str]) -> bool:
        """Take the line away, unless there is something else in it than its scan
        and the text that is asked for."""
        own = {self._at[_title(column)] for column in self.columns if column != self._other and _title(column) in self._at}
        if any(cell.strip() for at, cell in enumerate(line) if at not in own):
            return False
        self.lines = [one for one in self.lines if one is not line]
        self._of_key.clear()
        return True

    def put(self, note: Note, text: str, **more: str) -> None:
        """Write a note into its line, or into a new one. Without a text the
        line goes, unless somebody has written something else into it."""
        line = self.line_of(note)
        if line is not None and self.note(line).key != note.key:
            there = next((
                one for one in self.lines if self.note(one).key == note.key and not self.is_of_another(self.note(one), note)
            ), None)
            if there is not None:  # one line for the mark and the note, now that they are at the same place
                self._put(line, self.what, "")
                self._drop_if_empty(line)
                line = there
        if not text and (line is None or self._drop_if_empty(line)):
            return
        if line is None:
            while self.lines and not any(cell.strip() for cell in self.lines[-1]):
                self.lines.pop()  # (Excel's empty ones at the end)
            line = [""] * len(self.titles)
            self.lines.append(line)
            self._of_key.setdefault(note.key, []).append(line)
            for sign in _signs_elsewhere(note.key, note.started):
                self._of_sign.setdefault(sign, []).append(line)
        elif (there := self.note(line)).key != note.key:
            self._of_key.clear()
        elif there.started != note.started:  # (the image was saved again; its old time finds it still)
            for sign in _signs_elsewhere(note.key, note.started):
                self._of_sign.setdefault(sign, []).append(line)
        for column, value in {
            "Session": note.session, "ScanID": self._scan_id(note), "Path": note.path, "Started": note.started,
            "Files": note.files, self.what: text, OFFSET: note.offset, **more,
        }.items():
            if column != MARKED or _as_mark(self.cell(line, column)) != text:  # (else a person's own sign for it stays)
                self._put(line, column, value)

    def written(self) -> bytes:
        """The file: in UTF-8 with the mark by which Excel knows it, or in the
        letters it came in. The times that athina to 1.70.2 has written
        become text to Excel, too: it saves them without the seconds, and by them
        an image is known when it was renamed."""
        at = self._at.get("started")
        for line in self.lines if at is not None else ():
            if at < len(line) and not getattr(line, "raw", b"") and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", line[at]):
                line[at] = for_excel(line[at])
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
                if beside.parent != Path(os.path.realpath(path)).parent:
                    # No other file can be made there, and the old one would be
                    # written over while somebody else reads it.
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


class _Sign:
    """A file beside the table that is locked as long as this athina types a note:
    where athina ends in the middle of it, the lock is gone with it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "ab")
        self.take_away = weakref.finalize(self, self._take_away, handle, path)
        self._lock(handle)

    @staticmethod
    def _lock(handle) -> None:
        """OSError when another one has locked it."""
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    @staticmethod
    def _take_away(handle, path: Path) -> None:
        handle.close()
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # (an empty file stays)

    @classmethod
    def is_held(cls, path: Path) -> bool:
        """Whether the athina that has put it there still runs."""
        try:
            with open(path, "rb+") as handle:
                cls._lock(handle)
        except OSError as error:  # (not every home folder has locks: that is no sign)
            return error.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


# What the table on this computer says of a note.
WAITING = ""
IN_THE_FOLDER = "in the folder"  # written there; kept, for it can be lost there
GONE = "gone from the folder"  # and not put back a second time
BEING_TYPED = "being typed"
OF_TEXT = "ScanID of text"  # before the state: an athina that takes all ScanIDs for numbers leaves the note alone
MOST_KEPT = 1000  # notes that are in their folders
MOST_EARLIER = 20  # texts of one note


class LocalNotes:
    """The notes on this computer, of whatever folder: those that wait for it,
    and those that were written there, for an old copy of the file can be saved
    over them. A table like the others, so that a person can read it, too. Several
    athinas may write in it. The marks have a table of their own beside it: an
    athina that knows none would drop them with the note on the same scan."""

    COLUMNS = ("Folder", *_OF_SCAN, NOTES, "State", "Before", "Earlier", "Put back", "Typed by", OFFSET)
    _one_at_a_time = threading.Lock()

    def __init__(self, path: str | Path, what: str = NOTES) -> None:
        self.path, self.what = Path(path), what
        self.columns = tuple(what if column == NOTES else column for column in self.COLUMNS)
        self._name = uuid.uuid4().hex[:12]  # by which other athinas here know what is being typed in this one
        self._sign: _Sign | None = None
        self.is_found = False  # whether of() has found a table: all that waits is in it
        self.is_whole = False  # and whether no more is in it than it can hold

    def of_marks(self) -> LocalNotes:
        return LocalNotes(self.path.with_name(MARKS_NAME), MARKED)

    def _sign_of(self, name: str) -> Path:
        return self.path.with_name(f".{self.path.stem}.{name}.typing")

    def _is_typed_elsewhere(self, table: NotesTable, line: list[str]) -> bool:
        """Whether another athina that still runs is typing this note."""
        name = table.cell(line, "Typed by")
        return (
            self._state(table, line) == BEING_TYPED and name != self._name and name.isalnum()
            and _Sign.is_held(self._sign_of(name))
        )

    def _table(self, raw: bytes) -> NotesTable:
        return NotesTable(raw, columns=self.columns, what=self.what)

    @staticmethod
    def _note(table: NotesTable, line: list[str]) -> Note:
        try:
            earlier = tuple(str(text) for text in json.loads(table.cell(line, "Earlier") or "[]"))
        except (ValueError, TypeError):
            earlier = ()
        return replace(
            table.note(line), before=clean(table.cell(line, "Before")), earlier=earlier,
            state=LocalNotes._state(table, line), put_back=bool(table.cell(line, "Put back")),
        )

    @staticmethod
    def _state(table: NotesTable, line: list[str]) -> str:
        return table.cell(line, "State").removeprefix(OF_TEXT).lstrip(": ")

    def _add(self, table: NotesTable, folder: str, note: Note) -> None:
        line = [""] * len(table.titles)
        for column, value in zip(self.columns, (
            folder, note.session, table._scan_id(note), note.path, note.started, note.files, note.text,
            f"{OF_TEXT}: {note.state}" if note.is_text else note.state, note.before,
            json.dumps(note.earlier, ensure_ascii=False) if note.earlier else "", "yes" if note.put_back else "",
            self._name if note.state == BEING_TYPED else "", note.offset,
        )):
            table._put(line, column, value)
        table.lines.append(line)

    def _written(self, table: NotesTable) -> bytes:
        """Without the oldest of too many that are in their folders."""
        kept = [line for line in table.lines if self._state(table, line) == IN_THE_FOLDER]
        for line in kept[:-MOST_KEPT]:
            table.lines.remove(line)
        return table.written()

    def of(self, folder: str) -> list[Note]:
        """All that is kept on it. OSError when it cannot be read."""
        self.is_found = self.is_whole = False
        try:
            with self._one_at_a_time:  # (Windows does not replace a file that is being read)
                raw = self.path.read_bytes()
        except FileNotFoundError:
            return []
        table = self._table(raw)
        self.is_found = bool(raw)
        self.is_whole = self.is_found and sum(self._state(table, line) == IN_THE_FOLDER for line in table.lines) < MOST_KEPT
        return [
            replace(self._note(table, line), is_typed_elsewhere=self._is_typed_elsewhere(table, line))
            for line in table.lines if self._is_on(table, line, folder)
        ]

    def keep(self, folder: str, note: Note, own: str = "") -> tuple[Note, bool]:
        """Keep a note, in place of the one before on the same scan. ``own``: the
        text of that, as far as this athina knows it; where another one here has
        written something else, both texts are kept, and True says so. OSError
        when it cannot be."""
        [kept] = self.keep_all(folder, [(note, own)])
        return kept

    def keep_all(self, folder: str, notes: Sequence[tuple[Note, str]]) -> list[tuple[Note, bool]]:
        """The same for several at once."""
        kept: list[tuple[Note, bool]] = []

        def change(raw: bytes) -> bytes:
            table = self._table(raw)
            there = self._by_key(table, folder)
            kept[:] = [self._keep(table, folder, note, own, there.get(note.key, ())) for note, own in notes]
            return self._written(table)

        self._change(change)
        return kept

    def _keep(
        self, table: NotesTable, folder: str, note: Note, own: str, lines: Iterable[list[str]]
    ) -> tuple[Note, bool]:
        kept, both = note, False
        for line in lines:
            other = self._note(table, line)
            if other.state == WAITING and note.state == WAITING and other.text and other.text != own:
                text, both = merged(replace(kept, before=own), other.text)
                kept = replace(kept, text=text)
            elif other.state != BEING_TYPED:
                kept = replace(kept, earlier=_earlier(*other.earlier, *kept.earlier))
            table.lines.remove(line)
        self._add(table, folder, kept)
        return kept, both

    def being_typed(self, folder: str, note: Note) -> None:
        """What is typed so far, beside the note as it was."""

        def change(raw: bytes) -> bytes:
            table = self._table(raw)
            self._drop(table, folder, note.key, {BEING_TYPED})
            self._add(table, folder, replace(note, state=BEING_TYPED))
            return table.written()

        if self._sign is None:
            try:
                self._sign = _Sign(self._sign_of(self._name))
            except OSError as error:
                LOGGER.info("No sign that a note is being typed: %s", error)
        self._change(change)

    def typing_ended(self) -> None:
        """Nothing is being typed in this athina now."""
        if self._sign is not None:
            self._sign.take_away()
            self._sign = None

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
            there = self._by_key(table, folder)
            for waited, note in notes:
                lines = [line for line in there.get(note.key, ()) if self._state(table, line) != BEING_TYPED]
                if any(
                    self._state(table, line) == WAITING and self._note(table, line).text != waited for line in lines
                ):
                    continue  # another athina here has added something, which waits still
                for line in lines:
                    table.lines.remove(line)
                    there[note.key].remove(line)
                if note.text:
                    self._add(table, folder, note)
                    # (Typed on two rows, before and after a renaming, it comes twice.)
                    there.setdefault(note.key, []).append(table.lines[-1])
            return self._written(table)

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

    def _by_key(self, table: NotesTable, folder: str) -> dict[Key, list[list[str]]]:
        """The lines on this folder. (Asked once for all: hundreds may be marked
        at the same time.)"""
        found: dict[Key, list[list[str]]] = {}
        for line in table.lines:
            if self._is_on(table, line, folder):
                found.setdefault(table.note(line).key, []).append(line)
        return found

    def _drop(self, table: NotesTable, folder: str, key: Key, states: Iterable[str] | None = None) -> bool:
        lines = self._by_key(table, folder).get(key, [])
        if states is not None:
            lines = [line for line in lines if self._state(table, line) in states]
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
    it is gone from the file one day, an old copy was saved over it.

    The marks are kept in the same way, by ``marks``: notes that say "yes", in a
    column of their own."""

    AGAIN_S = 2.0  # so long after writing the file is looked at once more

    def __init__(
        self, folder: str, local: LocalNotes, rules: Rules = MAXPEEM, *, delimiter: str = ",", letters: str = WESTERN,
    ) -> None:
        self.marks: Notes | None = None
        if local.what == NOTES:
            self.marks = Notes(folder, local.of_marks(), rules, delimiter=delimiter, letters=letters)
        self.folder, self.path = folder, Path(folder) / NOTES_NAME
        self.local, self.delimiter, self.letters = local, delimiter, letters
        self.rules = rules  # by which the scans of the list are found
        self._files: dict[Key, tuple[ImageFile, ...]] = {}  # of each scan of the list
        self._series: dict[str, str] = {}  # the folders with images in the list, and what series_in() says of each
        self.known: list[Note] = []  # what the file said when it was read last
        self.is_mixed = False  # and whether it was in two kinds of letters
        self.waiting: dict[Key, Note] = {}
        self.nowhere: set[Key] = set()  # those of them that are not even on this computer
        self.problem = ""  # why the file cannot be written
        self.unreadable = ""  # why it cannot be read
        self.kept_both: list[Note] = []  # where somebody else had written, too; until it is told
        self.put_back: list[Note] = []  # that an old copy of the file had not; until it is told
        self.gone: list[Note] = []  # the same, but not put back again; until it is told
        self._in_file: dict[Key, Note] = {}  # written there from here
        self._wrote: dict[Key, float] = {}  # when, by the clock of this computer, for look_again()
        self._typed: Key | None = None  # half a note is kept on this computer
        # Notes on images and folders that were renamed, by their old names, where
        # another one has that by now: which each is on.
        self._of_others: dict[Key, tuple[Key, Note]] = {}
        self._listed: dict[Key, str] = {}  # the scans and images of the list, and when each was begun
        self._old_key: dict[Key, Key] = {}  # of those whose note says another path: they were renamed since
        self._coming: set[Key] = set()  # of the marks: the scans whose line the notes take back (_taken_back())
        # For what waits, here and on this computer; never held for the drive.
        self._memory = threading.Lock()
        self._file = threading.Lock() if self.marks is None else self.marks._file
        self._take_up(typed=True)

    def _take_up(self, typed: bool = False) -> None:
        """What is on this computer, from here or from another athina; and no
        longer what another one has written into the folder since, or taken away.
        ``typed``: with a note that was being typed when athina ended."""
        try:
            there = self.local.of(self.folder)
        except OSError as error:
            LOGGER.warning("%s cannot be read: %s", self.local.path, error)
            return
        waiting = {note.key: note for note in there if note.state == WAITING}
        in_file = {note.key: note for note in there if note.state == IN_THE_FOLDER}
        if self.local.is_found:
            for key in [key for key in self.waiting if key not in waiting and key not in self.nowhere]:
                del self.waiting[key]
        if self.local.is_whole:  # (else a note can be missing there for another reason)
            for key in [key for key in self._in_file if key not in in_file]:
                del self._in_file[key]
        for key, note in waiting.items():
            own = self.waiting.get(key)
            # (The own one knows more, see ``beside``.)
            if key not in self.nowhere and (own is None or (own.text, own.before) != (note.text, note.before)):
                self.waiting[key] = note
        self._in_file.update(in_file)
        for note in there if typed else ():
            if note.state == BEING_TYPED and not note.is_typed_elsewhere:
                before = self.waiting.get(note.key)
                self._keep(
                    replace(note, state=WAITING, before=before.before if before is not None else note.before),
                    shown=[note.before],
                )

    def texts(self, keys: Iterable[Key], started: Callable[[Key], str] = lambda _key: "") -> dict[Key, str]:
        """The note on each scan that has one: what was typed here, else what
        the file says. ``started``: see :func:`match`."""
        keys = list(keys)
        with self._memory:
            waiting = list(self.waiting.values())
        found = {**self._match(keys, self.known, started), **self._match(keys, waiting, started)}
        self._listed = {key: started(key) for key in keys}
        self._old_key = {key: note.key for key, note in found.items() if note.key != key}
        self._of_others = {
            note.key: (key, note) for key, note in found.items() if note.key != key and note.key in self._listed
        }
        return {key: note.text for key, note in found.items() if note.text}

    def set_series(self, scans: Iterable[Scan]) -> None:
        """Which folders of the list are a scan: before :meth:`texts` is asked."""
        series: dict[str, str] = {}
        files: dict[Key, tuple[ImageFile, ...]] = {}
        for scan in scans:
            files[scan.key] = scan.files
            path = scan.key[0] if scan.is_scan else scan.key[0].rpartition("/")[0] or "."
            series[path] = scan.series or series.get(path, "")
        for one in self._both():
            one._series, one._files = series, files

    def _stays(self, key: Key, note: Note) -> bool:
        """Whether a note is on the scan of its old name still, though that has
        another first image now, and this scan of the list the time of the note:
        this is a copy of it, and other images are in both. Or it has fewer files
        than the note says: the first images only, put elsewhere."""
        there, here = self._files.get(key), self._files.get(note.key, ())
        if key[2] is None or there is None:
            return False
        if key != note.key and len(here) > 1:
            images = {(file.name, int(file.modified)) for file in there}
            if any((file.name, int(file.modified)) in images for file in here):
                return True
        return not _is_folder(note.key) and len(there) < (number_of(note.files) or 0)

    def is_in_a_scan(self, note: Note) -> bool:
        """Whether a note is on an image that is part of a scan now."""
        folder, _slash, name = note.key[0].rpartition("/")
        return note.key[2] is None and (
            scan_name(name, self.rules) is not None or is_of_series(self._series.get(folder or ".", ""), _stem(name))
        )

    def _match(self, keys: Iterable[Key], notes: Iterable[Note], started: Callable[[Key], str]) -> dict[Key, Note]:
        """:func:`match` without those on images that are part of a scan now, and
        on a folder that is there and a scan no longer. They wait for that to
        change back: no other image of the same second gets them, and no copy of
        the folder."""
        found = match(keys, [note for note in notes if not self.is_in_a_scan(note)], started, self._stays)
        return {
            key: note for key, note in found.items()
            if key[0] == note.key[0] or note.key[2] is None or self._series.get(note.key[0]) != ""
            or note.key[1:] != of_folder(os.path.normpath(os.path.join(self.folder, note.key[0]))).which
        }

    def all(self) -> list[Note]:
        """Every note of the folder as it is now, typed here or in the file; and
        where a mark is."""
        with self._memory:
            found = {note.key: note for note in (*self.known, *self.waiting.values())}
        for mark in self.marks.all() if self.marks is not None else ():
            if mark.text == YES:
                found[mark.key] = replace(found.get(mark.key) or replace(mark, text="", is_mark=False), marked=True)
        return list(found.values())

    def of_nothing(self, keys: Iterable[Key], started: Callable[[Key], str] = lambda _key: "") -> list[Note]:
        """The notes that belong to none of these scans and images: their files
        have another name by now, or are gone."""
        keys = set(keys)
        with self._memory:
            notes = [*self.known, *self.waiting.values()]
            waiting = dict(self.waiting)
        found = list(self._match(keys, notes, started).values())
        shown = {note.key for note in found}
        with_time = {(note.key, note.started) for note in found}

        def is_of_none(note: Note) -> bool:
            if note.key not in keys:
                return note.key not in shown
            # What has its name now is another one, where match() has given it to none of its time.
            if (
                not _is_known_by_time(note.key) or not note.started or (note.key, note.started) in with_time
                or started(note.key) in ("", note.started)
                or note.key in waiting and waiting[note.key].before == note.text
                or any(note.text in one.earlier for one in found)
            ):
                return False
            same = [key for key in keys if (key[2] is None) == (note.key[2] is None) and started(key) == note.started]
            there = _of_time(note, [key for key in same if _is_known_by_time(key)])
            return bool(there) and not any(self._stays(key, note) for key in there)

        return list({note.key: note for note in notes if note.text and is_of_none(note)}.values())

    def mark(self, scans: Iterable[tuple[Scan, str, str]], on: bool) -> str:
        """The star of these was set or cleared. With each scan: what the mark
        was in the list ("", "yes" or "no"), and its note. See :meth:`type`."""
        return self.marks._type([(scan, YES if on else NO, shown, clean(note)) for scan, shown, note in scans])

    def type(self, scan: Scan, text: str, shown: str) -> str:
        """A note was typed, where the list showed ``shown`` when it was opened.
        "" when it is safe on this computer, else why not. Looks at nothing in the
        folder: this is for the window's own thread."""
        return self._type([(scan, text, shown, "")])

    def _type(self, typed: Iterable[tuple[Scan, str, str, str]]) -> str:
        """Each: the scan, the text, what the list showed, and of a mark the note
        beside it."""
        typed = list(typed)
        with self._memory:
            notes = []
            for scan, text, shown, beside in typed:
                self._drop_half(but=scan.key)
                self._typed = None
                self._make_way(scan.key)
                waits, was = self.waiting.get(scan.key), self._in_file.get(scan.key)
                note = note_on(scan, text, waits.before if waits is not None else clean(shown))
                old = self._old_key.get(scan.key)  # (what was written under that is of this scan, too)
                some = (self._in_file.get(old), self.waiting.get(old), was, waits)
                earlier = [text for one in some if one is not None for text in (*one.earlier, one.text)]
                self._typed_over(old, note, clean(shown))
                notes.append(replace(
                    note, earlier=_earlier(*earlier, clean(shown)), is_mark=self.marks is None, beside=beside,
                ))
            why = self._keep(*notes, shown=[clean(shown) for _scan, _text, shown, _beside in typed])
            if not why:
                self.local.typing_ended()
            return why

    def _typed_over(self, old: Key | None, note: Note, shown: str) -> None:
        """A note that waits under the old name of a renamed scan or image was
        shown on its row and is typed over there: it waits no longer. Else it
        would join the note of what has the old name now."""
        stale = self.waiting.get(old) if old is not None else None
        if stale is None or stale.text != shown or "" in (stale.started, note.started) or stale.started != note.started:
            return
        del self.waiting[old]
        self.nowhere.discard(old)
        try:
            self.local.forget(self.folder, [old], {WAITING})
        except OSError as error:
            LOGGER.warning("%s cannot be changed: %s", self.local.path, error)

    def _make_way(self, key: Key) -> None:
        """The note that has this name is on another image or folder, which had it
        before: it gets the name that this has now."""
        image, note = self._of_others.pop(key, (None, None))
        if image is None or image in self.waiting:
            return
        name = note.scan_id if image[2] is None else str(image[2])
        self._keep(replace(note, path=image[0], scan_id=name, state=WAITING, before=note.before or note.text))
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
            self.local.typing_ended()
        except OSError as error:
            LOGGER.warning("%s cannot be changed: %s", self.local.path, error)

    def keep_again(self) -> bool:
        """Whether all that waits is safe on this computer; what is not is tried
        once more."""
        marks_are = self.marks is None or self.marks.keep_again()
        with self._memory:
            for key in list(self.nowhere):
                self._keep(self.waiting[key])
            return marks_are and not self.nowhere

    # ................................................ of the notes and the marks
    def _both(self) -> tuple[Notes, ...]:
        return (self,) if self.marks is None else (self, self.marks)

    def waits(self) -> bool:
        """Whether something is not in the folder yet."""
        return any(one.waiting for one in self._both())

    def is_nowhere(self) -> bool:
        """Whether something is not even on this computer."""
        return any(one.nowhere for one in self._both())

    def trouble(self) -> str:
        """Why something waits still."""
        return next((one.problem for one in self._both() if one.waiting and one.problem), "")

    def _keep(self, *notes: Note, shown: Sequence[str] | None = None) -> str:
        """``shown``: what the list showed when each was opened, where a person
        has typed it. Only that is replaced: another athina here can have written
        something else since, which was taken up and not seen."""
        if shown is None:
            before = [self.waiting.get(note.key) for note in notes]
            shown = [was.text if was is not None else "" for was in before]
        self.waiting.update({note.key: note for note in notes})
        try:
            kept = self.local.keep_all(self.folder, list(zip(notes, shown)))
        except OSError as error:
            LOGGER.warning("A note cannot be kept on this computer: %s", error)
            self.nowhere.update(note.key for note in notes)
            return error.strerror or str(error)
        for note, both in kept:
            self.waiting[note.key] = note
            self.nowhere.discard(note.key)
            if both:
                self.kept_both.append(note)
        return ""

    def read(self, *, again: bool = False) -> None:
        """What the folder's file says now. Where it cannot be read, what it
        said before stays, and ``unreadable`` says why. ``again``: see
        :meth:`look_again`."""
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
            table = self._has_read(raw)
            if self.marks is not None:
                if again:
                    self._join(table)
                self.marks._coming = self._taken_back(table)
                self.marks._has_read(raw)

    def _knows(self, raw: bytes) -> NotesTable:
        table = self._table(raw)
        self.known, self.is_mixed = table.notes(), table.is_mixed
        return table

    def _has_read(self, raw: bytes) -> NotesTable:
        table = self._knows(raw)
        with self._memory:
            self._take_up()
        lost = self._lost(table)  # (only read() and write() change what it looks at)
        for note, there in self._still_there(lost, table) if lost else ():
            with self._memory:
                theirs = self._of_an_older_athina(note, table) if not there.path else None
                if theirs is None:
                    self._put_back(note, there.text)
                elif note.key not in self.waiting and not note.is_mark:
                    # Changed there, not lost: with the next writing the line is the scan's again.
                    del self._in_file[note.key]
                    earlier = _earlier(*note.earlier, note.text)
                    self._keep(replace(note, text=theirs.text, before=theirs.text, state=WAITING, earlier=earlier))
            time.sleep(0.001)  # with hundreds of them a note that is typed comes in between
        return table

    def was_just_written(self) -> bool:
        """Whether a note is so new in the file that look_again() is for later."""
        wrote = list(self._wrote.values())  # (a thread can be writing)
        return any(monotonic() - when < self.AGAIN_S / 2 for when in wrote)

    def look_again(self) -> bool:
        """Two athinas can write at the same moment: both have read the file, and
        the later one puts its own in the place of the other's. Nothing prevents
        that on every drive. So the file is read once more, AGAIN_S after writing:
        when the line has other words so soon, nobody has read the note and
        changed it, and both texts are kept. What comes later is meant so."""
        if not cloud_files.is_online_only(self.path):
            self.read(again=True)
        return self.write()

    def _join(self, table: NotesTable) -> None:
        with self._memory:
            self._wrote = {key: wrote for key, wrote in self._wrote.items() if monotonic() - wrote < 1.5 * self.AGAIN_S}
            for key in self._wrote:
                note = self._in_file.get(key)
                if note is None or key in self.waiting:
                    continue
                line = table.line_of(note)
                theirs = table.note(line).text if line is not None else ""
                if theirs and merged(replace(note, before=""), theirs)[0] != theirs:
                    del self._in_file[key]
                    self._keep(replace(note, before="", state=WAITING, earlier=_earlier(*note.earlier, note.text)))

    def _of_an_older_athina(self, note: Note, table: NotesTable) -> Note | None:
        """The line of a note that is gone from the file, where athina 1.63 to
        1.66 has made a line of the scan's first image of it (see
        :func:`_is_first_image_of`): the only such line, and it says what was
        written from here, with what was added there. The star in that line
        comes back with it."""
        lines = [line for line in table.notes() if _is_first_image_of(line, note)]
        if len(lines) != 1:
            return None
        if note.is_mark:
            return lines[0] if lines[0].text == note.text and note.key in self._coming else None
        return lines[0] if _goes_on(lines[0].text, note.text) else None

    def _taken_back(self, table: NotesTable) -> set[Key]:
        """The scans whose line :meth:`_of_an_older_athina` has found, and which
        wait to be written as the scan's again: by what the line said then, for
        a further note can be typed before it is written."""
        with self._memory:
            waiting = [note for note in self.waiting.values() if note.before and isinstance(note.key[2], str)]
        lines = table.notes() if waiting else []
        return {
            note.key for note in waiting
            if [line.text for line in lines if _is_first_image_of(line, note)] == [note.before]
        }

    def _table(self, raw: bytes) -> NotesTable:
        table = NotesTable(raw, delimiter=self.delimiter, letters=self.letters, what=self.local.what)
        listed = self._listed
        times: dict[tuple[bool, str], list[Key]] = {}
        for key, begun in listed.items():
            if _is_known_by_time(key):
                times.setdefault((key[2] is None, begun), []).append(key)

        def is_of_another(line: Note, note: Note) -> bool:
            if line.key != note.key:  # a copy, say, that is there itself
                return line.key in listed and (not _is_known_by_time(line.key) or listed[line.key] == line.started)
            # An image or a folder that was renamed, and this one has its old name.
            here = listed.get(note.key)
            if not _is_known_by_time(line.key) or line.started == note.started or here not in (line.started, note.started):
                return False
            renamed = line if here == note.started else note
            there = _of_time(renamed, times.get((line.key[2] is None, renamed.started), ()))
            return len(there) == 1 and not self._stays(there[0], renamed)

        table.is_of_another = is_of_another
        return table

    def _gone(self) -> Callable[[Note], bool]:
        """Whether a scan or an image is no longer where a note says. This asks
        the drive, each folder once; what it does not tell counts as there."""
        found: dict[str, set[tuple] | None] = {}  # None: the folder is not there
        replaced: dict[tuple[Key, str], bool] = {}

        def is_replaced(note: Note, path: str) -> bool:
            which = note.key, note.started
            if which not in replaced:
                replaced[which] = self._is_replaced(note, path)
            return replaced[which]

        def is_gone(note: Note) -> bool:
            path = os.path.join(self.folder, note.path)
            try:
                if note.key[2] is None:
                    os.stat(path)
                    return is_replaced(note, path)
                if path not in found:
                    try:
                        found[path] = self._scans_in(path)
                    except (FileNotFoundError, NotADirectoryError):
                        found[path] = None
                there = found[path]
                return there is None or note.key[1:] not in there or is_replaced(note, path)
            except (FileNotFoundError, NotADirectoryError):
                return True
            except (OSError, ValueError):
                return False

        return is_gone

    def _is_replaced(self, note: Note, path: str) -> bool:
        """Whether a note's scan or image was renamed and another one has its old
        name now: that has another time, and no image of the one in the list
        with the time of the note. Asks the drive."""
        if not _is_known_by_time(note.key) or not note.started:
            return False
        listed = self._listed
        same = [note.key] if listed.get(note.key) == note.started else []
        for sign in _signs_elsewhere(note.key, note.started) if not same else ():
            same = same or [
                key for key, begun in listed.items() if begun == note.started and sign in _signs_elsewhere(key, begun)
            ]
        if len(same) != 1:
            return False
        there = self._images_at(note, path)
        if not there or started_of(Scan("", "", there)) == note.started:
            return False
        if note.key[2] is None:
            return True
        # (Else its first image was saved again, or put elsewhere.)
        own = {(file.name, int(file.modified)) for file in self._files.get(same[0], ())}
        return (
            bool(own) and own.isdisjoint((file.name, int(file.modified)) for file in there)
            and (_is_folder(note.key) or len(own) >= (number_of(note.files) or 0))
        )

    def _images_at(self, note: Note, path: str) -> tuple[ImageFile, ...]:
        """The images of a note's scan that are in this folder now, the first of
        them first; or the image at this path."""
        if note.key[2] is None:
            return (ImageFile("", 0, os.stat(path).st_mtime),)
        images = [(name, scan_name(name, self.rules)) for name in os.listdir(path) if may_be_image(name)]
        own = [one for one in images if one[1] is not None and one[1].which == note.key[1:]]
        files = [ImageFile(name, 0, os.stat(os.path.join(path, name)).st_mtime, said) for name, said in own or images]
        return tuple(sorted(files, key=lambda file: file.order))

    def _scans_in(self, path: str) -> set[tuple]:
        """Session and ScanID of all that is in a folder now."""
        said = [scan_name(name, self.rules) for name in os.listdir(path) if may_be_image(name)]
        found = {one.which for one in said if one is not None}
        if self.rules.folders and None in said:
            found.add(of_folder(os.path.normpath(path)).which)
        return found

    def _is_on_its_row(self, note: Note) -> bool:
        """Whether the list has a note's scan where the note says. (What has the
        old name now can have another time.)"""
        begun = self._listed.get(note.key)
        return begun is not None and (not _is_known_by_time(note.key) or "" in (note.started, begun) or begun == note.started)

    def _is_renamed(self, line: Note, note: Note, is_gone: Callable[[Note], bool]) -> bool:
        """Whether a line with another path is on the scan or image of a note,
        and on no copy of it: the list was made before the folder was renamed, or
        the note was being typed then, and somebody else has noted it since."""
        listed = self._listed
        if self._is_on_its_row(line) and self._is_on_its_row(note):
            return False
        signs = _signs_elsewhere(line.key, line.started)
        sign = next((sign for sign in _signs_elsewhere(note.key, note.started) if sign in signs), None)
        if sign is None:
            return False  # the line has got another time since
        same = [key for key, begun in listed.items() if sign in _signs_elsewhere(key, begun)]
        if self._is_on_its_row(line):
            # (Of the line, too: this list can be the older one, and another athina here has typed the note.)
            return same == [line.key] and (is_gone(note) or is_gone(line))
        if sign[0] == "time" and len(same) > 1:
            return False
        # (With a copy of it in the list nobody can tell which of them the line is on.)
        return len(same) < 2 and is_gone(line) or note.key in listed and is_gone(note)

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
        without the letters that its own ones have not. (A mark that somebody took
        away says "no", and is not lost.)"""
        lines: dict[object, list[Note]] = {}
        for there in table.notes():
            more = _more_signs(there.key, there.started) if there.key[2] is not None else ()
            for what in (there.key, _which(there), *more):
                lines.setdefault(what, []).append(there)
        rows: dict[tuple, list[Key]] = {}  # of the list, by what tells a scan wherever it is

        def is_of_another(line: Note, note: Note) -> bool:
            """A line with another path that is in the list is on a copy, or on
            the scan itself, after its folder was renamed: then the list has no
            other."""
            if not table.is_of_another(line, note):
                return False
            if line.key == note.key or self._is_on_its_row(note):
                return True
            if not rows:
                for row, begun in self._listed.items():
                    for sign in _signs_elsewhere(row, begun):
                        rows.setdefault(sign, []).append(row)
            same = next((rows[sign] for sign in _signs_elsewhere(note.key, note.started) if sign in rows), [])
            return same != [line.key] or self._stays(line.key, note)

        found = []
        for key, note in self._in_file.items():
            if key in self.waiting or note.text == NO and note.is_mark:
                continue
            # (As NotesTable.line_of() finds it. And what it said earlier can
            # stand at the path that the scan had then.)
            there = next((one for one in lines.get(key, ()) if not is_of_another(one, note)), None)
            some = [one for one in lines.get(_which(note), ()) if there is None and not is_of_another(one, note)]
            if there is None and not some and not _is_exact(note.key) and note.key[2] is not None:
                some = [
                    one for sign in _more_signs(note.key, note.started) for one in lines.get(sign, ())
                    if _may_be_one(one.key, note.key) and not is_of_another(one, note)
                ][:1]
            for text in (note.text, *reversed(note.earlier)) if some else ():
                same = [one for one in some if text and (one.text == text or without_letters(one.text, text))]
                same = same or [one for one in some if note.is_mark and one.text]
                if len(same) == 1:
                    there = same[0]
                    break
            there = there or Note("")
            now = there.text
            # (Another text that it never had was written by somebody.)
            if note.is_mark and now:
                continue
            if now != note.text and (not now or now in note.earlier or without_letters(now, note.text)):
                found.append((note, there))
        return found

    def _still_there(self, lost: list[tuple[Note, Note]], table: NotesTable) -> list[tuple[Note, Note]]:
        """Those whose scan or image is still where it was, or where the list has
        it now. Else it is gone as well. And when it is in another place, another
        line can have the note by now. This asks the drive."""
        listed: dict[str, set[tuple]] = {}

        def is_there(note: Note) -> bool:
            path = os.path.join(self.folder, note.path)
            if note.key[2] is None:
                # (Another time: saved again, or it was renamed, and another one has its old name.)
                return started_of(Scan("", "", self._images_at(note, path))) == note.started or _which(note) not in others
            if _is_known_by_time(note.key) and note.started in folders:  # it was renamed: is this another one?
                files = self._images_at(note, path)
                if not files or started_of(Scan("", "", files)) != note.started:
                    return False
            if path not in listed:
                listed[path] = self._scans_in(path)
            return note.key[1:] in listed[path]

        theirs = {there.key for _note, there in lost}
        there = [note for note in table.notes() if note.key not in theirs]
        others = {_which(note) for note in there}
        folders = {note.started for note in there if note.key[2] is not None and _is_known_by_time(note.key)}
        in_list = self._listed
        moved = match(in_list, [note for note, _there in lost if _which(note) not in others], lambda key: in_list[key], self._stays)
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
        done = [one._write() for one in self._both()]
        return all(done)

    def _write(self) -> bool:
        with self._file:
            with self._memory:
                self._take_up()
                notes = list(self.waiting.values())
            both: list[Note] = []
            now: dict[Key, Note] = {}  # each as it is in the file then
            moved: set[Key] = set()  # what had these paths has another one by now
            is_gone = self._gone()

            def change(raw: bytes) -> bytes:
                both.clear()
                moved.clear()
                now.clear()
                with self._memory:
                    self._take_up()  # another athina here can have written some just now
                    notes[:] = [note for note in notes if note.key in self.waiting]
                if not notes:
                    return raw
                table = self._table(raw)
                table.is_renamed = lambda line, note: self._is_renamed(line, note, is_gone)
                in_list = table.is_of_another
                # (The list can be older than the renaming.)
                table.is_of_another = lambda line, note: in_list(line, note) or (
                    line.key == note.key and _is_known_by_time(line.key) and "" not in (line.started, note.started)
                    and line.started != note.started and is_gone(note) and not is_gone(line)
                )
                for note in notes:
                    line = table.line_of(note)
                    was = table.note(line) if line is not None else None
                    said = was.text if was is not None else ""
                    text, theirs = merged(note, said)
                    key = note.key
                    if was is not None and was.key != key and is_gone(note) and not is_gone(was):
                        # Typed on a row from before a renaming: the line has the right path.
                        note = replace(note, path=was.path, scan_id=was.scan_id, is_text=was.is_text)
                    if theirs:
                        both.append(replace(note, text=text))
                    now[key] = replace(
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
                self._knows(raw)
                if self.marks is not None:
                    # (A line that was taken back for its scan has the star in it,
                    # which is shown with it then, not only after the next look.)
                    self.marks._knows(raw)
            self.problem = ""
            with self._memory:
                self.kept_both += both
                for key in moved:
                    self._in_file.pop(key, None)
                    if key in now:
                        now[key] = replace(now[key], text="")
                for note in notes:
                    self._in_file.pop(note.key, None)
                for note in now.values():
                    self._wrote[note.key] = monotonic()
                    if note.text:
                        self._in_file[note.key] = note
                    else:
                        self._in_file.pop(note.key, None)
                done = [note for note in notes if self.waiting.get(note.key) == note]
                for note in done:
                    del self.waiting[note.key]
                    self.nowhere.discard(note.key)
                try:
                    self.local.forget(self.folder, moved, {IN_THE_FOLDER})  # (what was typed meanwhile waits)
                    self.local.written(self.folder, [
                        (note.text, there) for note in done
                        for there in (
                            *((replace(note, text=""),) if now[note.key].key != note.key else ()), now[note.key]
                        )
                    ])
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
