"""Which names the files of a scan have: the lines of Preferences > Scan List.

A line has a pattern, which is the name of a file without its ending. Words in
braces say what stands there, ``*`` is any text, ``?`` one character, and all
the rest is literal::

    {date}_{time}-{session}-{scan}-{number}    20260428_092010-20260428-0019-000032.dat
    {name}_{number}                            Co_scan12_0001.tif

* :func:`why_wrong` says what is wrong with a pattern.
* :class:`Rules` reads names with the lines that are ticked.
* :func:`series_in` finds the names in a folder that differ only in a number, as
  scan101, scan102: such a folder can be a scan, too.

Large and small letters differ, in the literal text, too: with "Co_1" and "CO_1"
taken for the same, two scans would be one on a drive that keeps them apart.

Nothing here needs Qt, and nothing looks at a drive.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from itertools import pairwise
from statistics import median
from typing import NamedTuple

from pyathina import file_formats
from pyathina.formatting import composed, storable


class ScanName(NamedTuple):
    """What the name of a scan's file says."""

    taken: datetime | None  # the time of the image, or of the whole series
    session: str
    scan_id: str
    number: int | Decimal  # the running number; -1 without
    is_text: bool = False  # the ScanID: 0390 and 390 are not the same then
    series: str = ""  # where the folder is the scan: what the names have in common, as series_in() says it

    @property
    def which(self) -> tuple[int | None, int | str]:
        """The session and the ScanID: files with the same are one scan."""
        return int(self.session) if self.session else None, self.scan_id if self.is_text else int(self.scan_id)


class ScanLine(NamedTuple):
    """A line of the table in the Preferences."""

    name: str
    pattern: str
    on: bool = True


# The beamline that athina was made at first.
MAXPEEM_LINES = (
    ScanLine("MAXPEEM, single images", "{date}_{time}-{session}-{scan}"),
    ScanLine("MAXPEEM, series", "{date}_{time}-{session}-{scan}-{number}"),
)

_DAY = "[0-9]{4}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])"
_WORDS = {
    "scan": "[0-9]+",
    "name": r"\S(?:.*\S)?",  # (a table of notes keeps no blanks at the ends)
    "number": "[0-9]+",
    "date": _DAY,
    "time": "(?:[01][0-9]|2[0-3])[0-5][0-9][0-5][0-9]",
    "session": _DAY,
}
WORDS = tuple(f"{{{word}}}" for word in _WORDS)
LONGEST_NAME = 1000  # no drive has longer ones


def _parts(pattern: str) -> list[str]:
    """The words, with their braces, and the single characters between them."""
    return re.findall(r"\{[^{}]*\}|.", composed(pattern), re.DOTALL)


def why_wrong(pattern: str) -> str:
    """What is wrong with a pattern, in a sentence; "" when nothing is."""
    if not pattern.strip():
        return "The pattern is empty."
    parts = _parts(pattern)
    words = [part for part in parts if len(part) > 1]
    for word in words:
        if word not in WORDS:
            return f"There is no word {word}. The words are {', '.join(WORDS)}."
        if words.count(word) > 1:
            return f"{word} is there twice."
    if "{" in parts or "}" in parts:
        return "A word needs a brace on both sides: {scan}."
    if "{scan}" in words and "{name}" in words:
        return "{scan} and {name} are both the ScanID: only one of them can be there."
    if "{scan}" not in words and "{name}" not in words:
        return (
            "The ScanID is missing: write {scan} for digits, or {name} for any text. Single images need no line: "
            "those that fit none have a row each."
        )
    if "/" in parts or "\\" in parts:
        return "This is for the name of the file alone, without its folders."
    ending = os.path.splitext(pattern.rstrip())[1]
    if ending.casefold() in file_formats.STACK_SUFFIXES:
        return f"Leave out the ending {ending}."
    if any({"{scan}", "{number}"} <= {parts[at] for at in run} for run in _runs_of_digits(parts)):
        return "Between {scan} and {number} there must be something that is no digit."
    return ""


@lru_cache(maxsize=256)
def _is_right(pattern: str) -> bool:
    return not why_wrong(pattern)


def _is_digits(part: str) -> bool:
    return part in "0123456789" or part in WORDS and part != "{name}"


def _runs_of_digits(parts: list[str]) -> list[list[int]]:
    """Which parts can only be digits, those beside each other together."""
    runs: list[list[int]] = [[]]
    for at, part in enumerate(parts):
        if _is_digits(part):
            runs[-1].append(at)
        elif runs[-1]:
            runs.append([])
    return [run for run in runs if run]


@lru_cache(maxsize=256)
def _expression(pattern: str) -> re.Pattern[str]:
    """The pattern as a regular expression for ``fullmatch``.

    The words that are digits are read whole: beside a wildcard or {name} no other
    digit may stand before or after them. ("run12" is not "run1" and image 2.) So
    are the digits of the pattern that stand at such a word; others are literal.
    Nor does a word begin behind the point of a decimal number: the 5 of "SV=28.5"
    counts no images.

    ``*`` is as short as it can be, and once it has found what comes after it,
    that stays: else each further one would multiply the time that a long name
    takes. (The group in the lookahead and its repetition do that. The short way
    to write it, ``(?>…)``, came with Python 3.11.)"""
    parts = _parts(pattern)
    pieces, wild = [[""]], ("*", "?", "{name}")  # between the stars; {name} begins a piece, too
    whole = {at for run in _runs_of_digits(parts) if any(parts[at] in WORDS for at in run) for at in run}
    for at, part in enumerate(parts):
        if part == "*":
            if pieces[-1] != ["*"]:
                pieces.append(["*"])
            continue
        if part == "{name}" and pieces[-1][0] == "*":
            pieces.append([""])
        before, after = parts[at - 1] if at else "", parts[at + 1] if at + 1 < len(parts) else ""
        text = "." if part == "?" else f"(?P<{part[1:-1]}>{_WORDS[part[1:-1]]})" if part in WORDS else re.escape(part)
        if at in whole:
            begins = "(?<![0-9])" + ("(?<![0-9][.,])" if part in WORDS else "")
            text = f"{begins if before in wild else ''}{text}{'(?![0-9])' if after in wild else ''}"
        pieces[-1].append(text)
    found = []
    for at, (star, *texts) in enumerate(pieces):
        text = "".join(texts)
        if star:
            text = f".*?{text}" if text else ".*"
            if at + 1 < len(pieces):
                # (With nothing before {name}, which takes all: the blanks that this does not begin with.)
                text = f"(?=(?P<_{at}>{text if texts else ' *'}))(?P=_{at})"
        found.append(text)
    return re.compile("".join(found))


@lru_cache(maxsize=256)
def _day(digits: str) -> datetime | None:
    try:
        return datetime(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return None


def _read(pattern: str, stem: str) -> ScanName | None:
    """What a pattern that is right reads in a name without its ending."""
    found = _expression(pattern).fullmatch(stem)
    if found is None:
        return None
    said = found.groupdict()
    day, session, clock, text, number = (said.get(word) for word in ("date", "session", "time", "name", "number"))
    if day and _day(day) is None or session and _day(session) is None or text and storable(text) != text:
        return None
    taken = None
    if day and clock:  # (one of them alone tells no time)
        taken = _day(day).replace(hour=int(clock[:2]), minute=int(clock[2:4]), second=int(clock[4:]))
    return ScanName(taken, session or "", text or said["scan"], int(number) if number else -1, text is not None)


@dataclass(frozen=True)
class Rules:
    """How names are read: the lines, and whether a folder with a series of
    images that no line fits is a scan."""

    lines: tuple[ScanLine, ...] = MAXPEEM_LINES
    folders: bool = True

    def read(self, name: str) -> tuple[ScanLine, ScanName] | None:
        """The first ticked line that fits the name of a file, and what it reads."""
        stem = composed(name.rpartition(".")[0])
        if not stem or len(stem) > LONGEST_NAME:
            return None
        for line in self.lines:
            if line.on and _is_right(line.pattern) and (said := _read(line.pattern, stem)) is not None:
                return line, said
        return None


MAXPEEM = Rules()


# ------------------------------------------------- a folder with a series
# 58.6 and 58,6 are one number, 12.06.2026 are three. A minus counts in "T=-5"
# and "SV -5": in "Co-5" it is a dash.
_NUMBER = re.compile(r"(?:(?<![^\s=_(])[+-])?(?:(?<![0-9.,])[0-9]+[.,][0-9]+(?![.,]?[0-9])|[0-9]+)")
_PLACE = "\0"  # for the number, in what the names have in common: no name has it
_NINES_NEXT = re.compile(r"(.*[.,])1(0+)")
# What is measured has a unit: 700.10 eV is 700.1 eV, and run 1.10 is the tenth.
# It is a whole word: in "1.10 Vg=2" and "1.10 mm-a" there is none. And "1.10 K"
# can be an element or an edge: these letters are units only without a blank.
_UNIT = re.compile(
    r"(?:[VKT]|ML|[\s_]?(?:[mk]?eV|ev|EV|[mk]V|mT|k?Oe|Å|[nµμum]m|[nµμum]A|deg|°C?|%|mrad|mbar|[fpnµμum]s|min|k?Hz))(?![^\W_]|-|\s*=)"
)


def _numbered(stem: str) -> dict[str, str]:
    """A name without its ending, once with each of its numbers taken out, and
    that number."""
    return {f"{stem[:one.start()]}{_PLACE}{stem[one.end():]}": one[0] for one in _NUMBER.finditer(stem)}


def series_in(stems: Iterable[str], alone: bool = True) -> str:
    """What the names of a series have in common, which are the same but for one
    number; "" where there is none. ``stems``: the images of a folder that no
    line fits, without their endings.

    A series is more than half of them. So it stays one when another image is
    saved beside it; and two numbers that change, a date and a time say, are none.
    One image is the first of a series, where it is ``alone`` in its folder:
    what is noted on it then is on the scan when the second comes."""
    stems = set(stems)
    if len(stems) == 1:  # (the last number is the one that counts, mostly)
        return next(reversed(_numbered(*stems)), "") if alone else ""
    found = Counter(series for stem in stems for series in _numbered(stem)).most_common(2)
    if not found or 2 * found[0][1] <= len(stems) or len(found) > 1 and found[1][1] == found[0][1]:
        return ""
    return found[0][0]


def is_of_series(series: str, stem: str) -> bool:
    return bool(series) and series in _numbered(stem)


def numbers_of(series: str, stems: Iterable[str]) -> dict[str, int | Decimal]:
    """The names that are of a series, each with its number."""
    texts = {stem: text for stem in stems if (text := _numbered(stem).get(series)) is not None}
    before, _place, after = series.partition(_PLACE)
    numbers = _values(before, set(texts.values()), _UNIT.match(after) is not None)
    return {stem: numbers[text] for stem, text in texts.items()}


def _go_on(texts: set[str]) -> bool:
    """Whether the numbers after the point count one by one, mostly."""
    counted: dict[str, set[int]] = {}
    for text in texts:
        whole, point, after = text.replace(",", ".").partition(".")
        if point:
            counted.setdefault(whole, set()).add(int(after))
    return median(later - one for some in counted.values() for one, later in pairwise(sorted(some))) <= 1


def _values(before: str, texts: set[str], measured: bool) -> dict[str, int | Decimal]:
    """The numbers that stand at one place in names, after the text ``before``;
    ``measured``: before a unit."""
    # "Co -1", "Co -2": a dash here, too
    dash = not before.endswith("=") and all(text.startswith("-") for text in texts)
    there = {text[dash:] for text in texts}
    # Where 1.10 comes after 1.9 or stands beside 1.1 these count, and 1.10 is not 1.1.
    # (Not of a value: "E=700.10", "700.10 eV". But "run=1.8", "run=1.9", "run=1.10" go on one by one.)
    counts = any(
        (tens := _NINES_NEXT.fullmatch(text)) and not there.isdisjoint({f"{tens[1]}{'9' * len(tens[2])}", f"{tens[1]}1"})
        for text in there
    ) and (not (measured or before.endswith("=")) or _go_on(there))
    digits = max((len(re.split("[.,]", text)[-1]) for text in there), default=0) if counts else 0

    def number(text: str) -> int | Decimal:
        whole, point, after = text.replace(",", ".").partition(".")
        return Decimal(f"{whole}.{after.zfill(digits)}") if point else int(whole)

    return {text: number(text[dash:]) for text in texts}


_PARTS = re.compile(f"({_NUMBER.pattern})")


def name_order(names: Iterable[str]) -> dict[str, tuple]:
    """For each of the names what to sort them by, as a person does: 2 before
    10, 700.25 before 700.5 and SV=-2 before SV=1. (All are needed for it:
    whether 1.10 comes after 1.9, or is 1.1, only the others tell.)"""
    parts, there, measured = {}, {}, {}  # (the last two by the text before the number)
    for name in names:
        split = _PARTS.split(composed(str(name)))  # text, number, text ...
        units = [_UNIT.match(text) is not None for text in split]
        parts[name] = split = [text.casefold() for text in split]
        for at in range(1, len(split), 2):
            before = tuple(split[:at:2])
            there.setdefault(before, set()).add(split[at])
            measured[before] = measured.get(before, True) and units[at + 1]
    numbers = {before: _values(before[-1], texts, measured[before]) for before, texts in there.items()}
    return {
        name: (
            tuple(numbers[tuple(split[:at:2])][part] if at % 2 else part for at, part in enumerate(split)),
            "".join(split),
        )
        for name, split in parts.items()
    }


@lru_cache(maxsize=256)
def of_folder(folder: str, series: str = "") -> ScanName:
    """What a folder is called, as a ScanID."""
    name = storable(composed(os.path.basename(folder))).strip() or folder
    return ScanName(None, "", name, -1, True, series)


def lines_from(value, default: tuple[ScanLine, ...] = MAXPEEM_LINES) -> tuple[ScanLine, ...]:
    """The lines as the settings keep them; ``default`` where these are broken:
    the Preferences save no ticked line that is wrong."""
    if not isinstance(value, (list, tuple)):
        return default
    lines = []
    for one in value:
        if not isinstance(one, (list, tuple)) or len(one) != 3:
            return default
        name, pattern, on = one
        if not isinstance(name, str) or not isinstance(pattern, str) or not isinstance(on, bool):
            return default
        if on and why_wrong(pattern):
            return default
        lines.append(ScanLine(name, pattern, on))
    return tuple(lines)
