"""Spectra in text files: columns of numbers, as other programs write them
(CSV, tab or space separated, ASCII exports, Athena's ``.xmu`` and ``.nor``).

The first column is x (an energy, say); every other column is a spectrum
over it, and becomes a 1D dataset of its own. A file of one column is a
spectrum over its point numbers.

What is read:

* the separator: tab, semicolon, comma or spaces, whichever reads the most
  rows (then the most columns); a decimal comma (``1,5``) is read too,
  except in comma-separated files;
* the numbers: the longest run of rows with the same number of columns
  (blank lines inside it are skipped). Lines above it (titles, comments
  starting with ``#``, ``%``, ``!`` or ``//``) are kept as the file's
  header; other runs of numbers are left out and counted;
* the column names: the line just above the numbers, when it has a name
  for every column (``Energy (eV), TEY, FY`` or Athena's
  ``# energy norm``); units in brackets (``Energy (eV)``,
  ``Energy [eV]``) or after a slash (``BE/eV``, known units only) are
  the axis's units. Without names: x and y (y1, y2… for several).

Nothing is guessed beyond the file: units no line gives stay empty, and the
values are as written, in the file's order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

# The dataset's record of where it came from (as igor_io's "source_format").
SOURCE_FORMAT_KEY = "source_format"
TEXT_SPECTRUM_KEY = "text_spectrum"
SOURCE_FORMAT = "text_spectrum"

_COMMENT_PREFIXES = ("#", "%", "!", "//")
# Separators, most specific first; None: runs of spaces or tabs.
_CANDIDATES: tuple[tuple[str | None, bool], ...] = (
    ("\t", False), ("\t", True),
    (";", False), (";", True),
    (",", False),
    (None, False), (None, True),
)
_SEPARATOR_NAMES = {"\t": "tab", ";": "semicolon", ",": "comma", None: "spaces"}
# Units after a slash, only these: "I/I0" is a ratio, not I in units of I0.
_SLASH_UNITS = {
    "ev", "kev", "mev", "nm", "µm", "um", "mm", "m", "s", "ms", "µs", "us",
    "k", "deg", "°", "rad", "a.u.", "arb.u.", "au", "counts", "cps", "%",
}
# A number with a decimal comma: digits, a comma, digits (1,5 or ,5).
_DECIMAL_COMMA = re.compile(r"^[+-]?\d*,\d+(?:[eEdD][+-]?\d+)?$")
_BRACKET_UNITS = re.compile(r"^(?P<name>.*?)\s*[\(\[](?P<units>[^\)\]]*)[\)\]]\s*$")
_SLASH = re.compile(r"^(?P<name>.*?)\s*/\s*(?P<units>[^/\s]+)\s*$")


@dataclass
class TextSpectra:
    """What a text file holds: x and the spectra over it."""

    x: np.ndarray
    x_name: str
    x_units: str
    # (name, units, values) of each spectrum.
    columns: list[tuple[str, str, np.ndarray]]
    header: list[str] = field(default_factory=list)
    separator: str = "spaces"
    decimal_comma: bool = False
    # Runs of numbers other than the one read (several regions in a file).
    other_blocks: int = 0
    # x is the point number (a file of one column).
    x_is_index: bool = False


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith(_COMMENT_PREFIXES)


def _fields(line: str, separator: str | None) -> list[str]:
    if separator is None:
        return line.split()
    return [piece.strip() for piece in line.split(separator)]


def _number(text: str, decimal_comma: bool) -> float | None:
    text = text.strip().strip('"').strip("'")
    if decimal_comma and "," in text:
        # Only a comma between digits: "2," is no number here.
        if not _DECIMAL_COMMA.match(text):
            return None
        text = text.replace(",", ".")
    if text == "":
        return float("nan")  # an empty cell
    try:
        return float(text.replace("D", "E").replace("d", "e"))  # Fortran 1.0D+03
    except ValueError:
        return None


def _row(line: str, separator: str | None, decimal_comma: bool) -> list[float] | None:
    """The numbers of a line, or None when it is not a line of numbers."""
    # An empty last cell stays a cell (NaN): a separator at the end of every
    # line makes a last column of NaN, which read_text_spectra drops.
    pieces = _fields(line, separator)
    values = [_number(piece, decimal_comma) for piece in pieces]
    if not values or any(value is None for value in values):
        return None
    if all(np.isnan(value) for value in values):
        return None
    return values  # type: ignore[return-value]


@dataclass
class _Block:
    start: int  # index of its first line
    rows: list[list[float]]

    @property
    def columns(self) -> int:
        return len(self.rows[0]) if self.rows else 0


def _blocks(lines: list[str], separator: str | None, decimal_comma: bool) -> list[_Block]:
    blocks: list[_Block] = []
    current: _Block | None = None
    for number, line in enumerate(lines):
        if not line.strip():
            continue  # blank lines do not end a run
        if separator is not None and not any(piece.strip() for piece in _fields(line, separator)):
            # An empty row of a spreadsheet (";;" or ",,") is a blank line
            # too: it cut the spectrum in two, and the shorter part was lost.
            continue
        row = None if _is_comment(line) else _row(line, separator, decimal_comma)
        if row is None:
            current = None
            continue
        if current is not None and len(row) == current.columns:
            current.rows.append(row)
            continue
        current = _Block(number, [row])
        blocks.append(current)
    return [block for block in blocks if len(block.rows) >= 2]


def _split_name(text: str) -> tuple[str, str]:
    """``Energy (eV)`` → (Energy, eV); ``BE/eV`` → (BE, eV)."""
    text = text.strip().strip('"').strip("'").strip()
    match = _BRACKET_UNITS.match(text)
    if match and match.group("name").strip():
        return match.group("name").strip(), match.group("units").strip()
    match = _SLASH.match(text)
    if match and match.group("name").strip() and match.group("units").casefold() in _SLASH_UNITS:
        return match.group("name").strip(), match.group("units")
    return text, ""


def _column_names(line: str, separator: str | None, count: int) -> list[str] | None:
    """A name for each of ``count`` columns from the line above the numbers."""
    text = line.strip()
    for prefix in _COMMENT_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    if not text:
        return None
    tries = []
    if separator is not None:
        tries.append([piece.strip() for piece in text.split(separator)])
    tries.append(re.split(r"\t|\s{2,}", text))  # names with spaces in them
    tries.append(text.split())
    for names in tries:
        names = [name for name in names if name != ""]
        if len(names) == count and all(_number(name, False) is None for name in names):
            return names
    return None


def read_text_spectra(path: str | Path) -> TextSpectra:
    """The spectra of a text file (see the module). ValueError when it holds
    no two rows of numbers."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{path.name}: {exc.strerror or exc}") from exc
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        # Excel's "Unicode Text", a PowerShell redirect: UTF-16 with its
        # mark (it was refused as "not a text file").
        text = raw.decode("utf-16", errors="replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            # Windows-1252 (an older Windows program): µm and °C came out as
            # "�m" and "�C". Its bytes all decode there, as igor_io does.
            text = raw.decode("cp1252", errors="replace")
    if "\x00" in text[:4096]:
        raise ValueError(f"{path.name} is not a text file.")
    lines = text.splitlines()
    best: tuple[int, int, int] | None = None
    chosen: tuple[str | None, bool, list[_Block]] | None = None
    for order, (separator, decimal_comma) in enumerate(_CANDIDATES):
        blocks = _blocks(lines, separator, decimal_comma)
        if not blocks:
            continue
        longest = max(blocks, key=lambda block: len(block.rows))
        score = (len(longest.rows), longest.columns, -order)
        if best is None or score > best:
            best = score
            chosen = (separator, decimal_comma, blocks)
    if chosen is None:
        raise ValueError(
            f"{path.name} holds no spectrum: no two lines of numbers in columns."
        )
    separator, decimal_comma, blocks = chosen
    block = max(blocks, key=lambda candidate: len(candidate.rows))
    table = np.asarray(block.rows, dtype=np.float64)
    # A separator at the end of every line: a last column with no values.
    while table.shape[1] > 1 and np.isnan(table[:, -1]).all():
        table = table[:, :-1]
    header = [line.rstrip() for line in lines[: block.start] if line.strip()]
    count = table.shape[1]
    names = None
    if header:
        names = _column_names(header[-1], separator, count)
    if count == 1:
        x = np.arange(len(table), dtype=np.float64)
        x_name, x_units = "point", ""
        y_name, y_units = _split_name(names[0]) if names else ("value", "")
        columns = [(y_name, y_units, table[:, 0])]
        x_is_index = True
    else:
        split = [_split_name(name) for name in names] if names else None
        x_name, x_units = split[0] if split else ("x", "")
        if split:
            labels = split[1:]
        elif count == 2:
            labels = [("y", "")]
        else:
            labels = [(f"y{index}", "") for index in range(1, count)]
        x = table[:, 0]
        columns = [
            (name, units, table[:, index + 1])
            for index, (name, units) in enumerate(labels)
        ]
        x_is_index = False
    # Rows without an x are no points of a spectrum.
    keep = np.isfinite(x)
    if not keep.all():
        x = x[keep]
        columns = [(name, units, values[keep]) for name, units, values in columns]
    if x.size < 2:
        raise ValueError(f"{path.name} holds no spectrum: fewer than two points.")
    return TextSpectra(
        x=x,
        x_name=x_name,
        x_units=x_units,
        columns=columns,
        header=header[-40:],
        separator=_SEPARATOR_NAMES[separator] if count > 1 else "none (one column)",
        decimal_comma=decimal_comma,
        other_blocks=len(blocks) - 1,
        x_is_index=x_is_index,
    )


def _dataset_name(stem: str, column: str, several: bool) -> str:
    if not several:
        return stem
    tail = re.sub(r"[^0-9A-Za-z_]+", "_", column).strip("_") or "y"
    return f"{stem}_{tail}"


def load_text_spectra(path: str | Path) -> list[xr.DataArray]:
    """The spectra of a text file as 1D datasets (dimension ``x``), one per
    column after the first, named ``<file>`` (one) or ``<file>_<column>``;
    each keeps where it came from (``text_spectrum`` in its attributes)."""
    path = Path(path)
    spectra = read_text_spectra(path)
    several = len(spectra.columns) > 1
    names = [name for name, _units, _values in spectra.columns]
    arrays = []
    for name, units, values in spectra.columns:
        record = {
            "file": str(path.resolve()),
            "column": name,
            "x_column": spectra.x_name,
            "columns": [spectra.x_name, *names] if not spectra.x_is_index else names,
            "separator": spectra.separator,
            "decimal_comma": bool(spectra.decimal_comma),
            "other_blocks": int(spectra.other_blocks),
            "header": list(spectra.header),
        }
        attrs = {
            SOURCE_FORMAT_KEY: SOURCE_FORMAT,
            TEXT_SPECTRUM_KEY: record,
            "long_name": name,
            "units": units,
        }
        arrays.append(
            xr.DataArray(
                np.asarray(values, dtype=np.float64),
                dims=("x",),
                coords={
                    "x": xr.DataArray(
                        np.asarray(spectra.x, dtype=np.float64),
                        dims=("x",),
                        attrs={"long_name": spectra.x_name, "units": spectra.x_units},
                    )
                },
                attrs=attrs,
                name=_dataset_name(path.stem, name, several),
            )
        )
    return arrays


def is_elmitec_dat(path: str | Path) -> bool:
    """Whether a ``.dat`` file is an Elmitec/UView image (its header starts
    with UKSOFT2001), not a text spectrum."""
    try:
        with Path(path).open("rb") as handle:
            return handle.read(10) == b"UKSOFT2001"
    except OSError:
        return True  # let the image reader say what is wrong
