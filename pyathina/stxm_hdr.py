"""STXM scans in the STXM_Control format: a ``.hdr`` header and ``.xim`` images.

STXM_Control (used at SoftiMAX of MAX IV, as at ALS and CLS) writes one text
header per scan, ``<name>.hdr``, and the counts of each image as a
tab-separated text matrix:

* an image scan: ``<name>_a.xim``;
* an energy stack (``NEXAFS Image Scan``): ``<name>_a000.xim``,
  ``<name>_a001.xim``, … one image per energy, in the order of the header's
  energies (``StackAxis``). A stack that was stopped has fewer images than
  energies.

The letter is the channel (``a`` for the first detector channel). Each row of
an ``.xim`` is one line of the scan along ``QAxis`` (Sample Y), in scan order,
and each column one point along ``PAxis`` (Sample X). Values are counts per
dwell time, as recorded.

The header is a nested structure: ``Key = value;`` with ``{ … }`` groups,
``"text"``, numbers, ``true``/``false``, and lists ``(count, item, …)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

STXM_HEADER_SUFFIX = ".hdr"
STXM_IMAGE_SUFFIX = ".xim"

_TOKEN = re.compile(
    r"""
    \s*(?:
        (?P<string>"[^"]*")
      | (?P<punct>[{}()=;,])
      | (?P<word>[^\s{}()=;,"]+)
    )""",
    re.VERBOSE,
)


def _tokens(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    end = len(text.rstrip())
    while position < end:
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            raise ValueError(
                f"Unreadable STXM header near: {text[position:position + 40]!r}"
            )
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def _scalar(word: str) -> Any:
    folded = word.casefold()
    if folded == "true":
        return True
    if folded == "false":
        return False
    try:
        return int(word)
    except ValueError:
        pass
    try:
        return float(word)
    except ValueError:
        return word


class UncountedList(list):
    """A list of a header that does not begin with the number of its other items."""


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens = _tokens(text)
        self.index = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        token = self.peek()
        if token is None:
            raise ValueError("The STXM header ends too early.")
        if value is not None and token[1] != value:
            raise ValueError(
                f"STXM header: expected {value!r}, found {token[1]!r}."
            )
        self.index += 1
        return token

    def block(self, closing: str | None) -> dict[str, Any]:
        """``Key = value;`` items up to ``closing`` (or the end)."""
        items: dict[str, Any] = {}
        while True:
            token = self.peek()
            if token is None:
                if closing is not None:
                    raise ValueError("The STXM header ends inside a { } group.")
                return items
            if token[1] == closing:
                return items
            if token[1] == ";":
                self.index += 1
                continue
            kind, key = self.take()
            if kind != "word":
                raise ValueError(f"STXM header: expected a name, found {key!r}.")
            self.take("=")
            items[key] = self.value()

    def value(self) -> Any:
        kind, text = self.take()
        if kind == "string":
            return text[1:-1]
        if kind == "word":
            return _scalar(text)
        if text == "{":
            items = self.block("}")
            self.take("}")
            return items
        if text == "(":
            values: list[Any] = []
            while True:
                token = self.peek()
                if token is None:
                    raise ValueError("The STXM header ends inside a ( ) list.")
                if token[1] == ")":
                    self.index += 1
                    break
                if token[1] == ",":  # nothing before it: a place that was left empty
                    self.index += 1
                    values.append(None)
                    continue
                values.append(self.value())
                if (token := self.peek()) is not None and token[1] == ",":
                    self.index += 1
            # The first item is the number of items that follow.
            if values and isinstance(values[0], int) and values[0] == len(values) - 1:
                return values[1:]
            return UncountedList(values)
        raise ValueError(f"STXM header: unexpected {text!r}.")


def parse_stxm_header(text: str) -> dict[str, Any]:
    """The items of an STXM_Control ``.hdr`` header, as nested dicts and lists."""
    return _Parser(text).block(None)


def is_stxm_header(path: str | Path) -> bool:
    """Whether ``path`` is an STXM_Control header (it starts with ``ScanDefinition``)."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(256)
    except OSError:
        return False
    return head_is_stxm(head)


def head_is_stxm(head: bytes) -> bool:
    """The same of the first bytes of a file."""
    return head[:256].lstrip().startswith(b"ScanDefinition")


@dataclass
class StxmAxis:
    name: str
    units: str
    values: np.ndarray


@dataclass
class StxmScan:
    """An STXM_Control scan: what its header says and where its images are."""

    header_path: Path
    header: dict[str, Any]
    scan_type: str
    x_axis: StxmAxis
    y_axis: StxmAxis
    energies: np.ndarray
    channels: list[dict[str, Any]]
    image_info: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_stack(self) -> bool:
        return "stack" in str(self.header["ScanDefinition"].get("Flags", "")).casefold()

    def image_files(self, channel: int = 0) -> dict[int, Path]:
        """The ``.xim`` files of one channel that are there, by the number of
        their energy. A stopped stack has fewer files than energies; of one
        that is still being copied, any can be missing."""
        letter = chr(ord("a") + int(channel))
        folder = self.header_path.parent
        stem = self.header_path.stem
        if not self.is_stack:
            single = folder / f"{stem}_{letter}{STXM_IMAGE_SUFFIX}"
            if single.is_file():
                return {0: single}
        files: dict[int, Path] = {}
        for index in range(self.energies.size):
            candidate = folder / f"{stem}_{letter}{index:03d}{STXM_IMAGE_SUFFIX}"
            if candidate.is_file():
                files[index] = candidate
        if not files:
            raise ValueError(
                f"No images of {self.header_path.name} were found: expected "
                f"{stem}_{letter}{'000' if self.is_stack else ''}{STXM_IMAGE_SUFFIX} "
                f"beside it."
            )
        return files

    def other_channels(self) -> list[str]:
        """The names of the channels after the first that have images."""
        names = []
        for number, channel in enumerate(self.channels[1:], 1):
            try:
                self.image_files(number)
            except ValueError:
                continue  # named in the header, not recorded
            letter = chr(ord("a") + number)
            names.append(f"{channel.get('Name') or 'channel'} (_{letter})")
        return names


def _axis(item: Any, what: str) -> StxmAxis:
    if not isinstance(item, dict):
        raise ValueError(f"The STXM header has no {what}.")
    points = item.get("Points", [])
    points = points if isinstance(points, list) else [points]
    if not points:
        raise ValueError(f"The STXM header's {what} has no points.")
    try:
        values = np.asarray(points, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        values = None
    # A whole number in front that is no end of the axis is a count, and a wrong one.
    # (It became the first point then, and every other one moved up.)
    if values is None or None in points or (
        isinstance(points, UncountedList) and values[0] % 1 == 0 and values[0] not in (item.get("Min"), item.get("Max"))
    ):
        raise ValueError(f"The points of {what} in the STXM header are not as many numbers as it says.")
    units = str(item.get("Unit", "") or "")
    if units == "um":
        units = "µm"
    return StxmAxis(str(item.get("Name", what)), units, values)


def read_stxm_header(path: str | Path) -> StxmScan:
    """Parse an STXM_Control ``.hdr`` file."""
    path = Path(path)
    if not is_stxm_header(path):
        raise ValueError(
            f"{path.name} is not an STXM header: it does not start with "
            "ScanDefinition."
        )
    header = parse_stxm_header(path.read_text(encoding="latin-1"))
    definition = header.get("ScanDefinition")
    if not isinstance(definition, dict):
        raise ValueError(f"{path.name} has no ScanDefinition.")
    regions = definition.get("Regions") or []
    if len(regions) != 1:
        raise ValueError(
            f"{path.name} has {len(regions)} spatial regions; athina reads "
            "scans of one region."
        )
    region = regions[0]
    x_axis = _axis(region.get("PAxis"), "PAxis")
    y_axis = _axis(region.get("QAxis"), "QAxis")
    energies = _axis(definition.get("StackAxis"), "StackAxis (the energies)").values
    channels = [
        dict(channel) for channel in (definition.get("Channels") or [])
        if isinstance(channel, dict)
    ]
    image_info = []
    for key, value in header.items():
        match = re.fullmatch(r"Image(\d+)_(\d+)", key)
        if match and isinstance(value, dict):
            image_info.append({"index": int(match.group(1)), **value})
    image_info.sort(key=lambda item: item["index"])
    return StxmScan(
        header_path=path,
        header=header,
        scan_type=str(definition.get("Type", "")),
        x_axis=x_axis,
        y_axis=y_axis,
        energies=energies,
        channels=channels,
        image_info=image_info,
    )


def read_xim(path: str | Path) -> np.ndarray:
    """The counts of one ``.xim`` image, rows as in the file."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # an empty file: 0 × 1
            return np.loadtxt(path, dtype=np.float64, ndmin=2)
    except ValueError as exc:
        # NumPy's advice on it is for those who program.
        reason = "its rows differ in length" if "number of columns" in str(exc) else str(exc)
        raise ValueError(f"{Path(path).name}: {reason}") from exc


def ends_with_a_line(path: str | Path) -> bool:
    """Whether a text file ends with the end of a line, as a whole ``.xim``
    does: cut off within its last number, it has the right size."""
    with open(path, "rb") as handle:
        if not handle.seek(0, os.SEEK_END):
            return False  # an empty one
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) in b"\r\n"
