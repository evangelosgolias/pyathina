"""Tables in text and JSON files, read as the user says: **File > Import >
Table…** (:mod:`pyathina.table_dialog`) and ``LoadTable`` in the console.

Load reads text files by itself (:mod:`pyathina.text_spectra`). Here the user
says what is what: the sign between the columns, the decimal sign, the line of
the names, the first line of the numbers, and which column is x. What is not
said is what text_spectra finds.

* A text file is read cell by cell. What is no number is NaN, and is counted.
  Empty lines, comments and the line of the names are no rows, nor is the text
  after the last line with a number.
* Of a JSON file these shapes are read, also deeper inside objects:
  ``{"energy": [...], "signal": [...]}``, ``[{"energy": 700, "signal": 1.2},
  ...]`` and rows, ``[[...], [...]]``. Single numbers beside the lists go into
  the metadata.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import xarray as xr

from pyathina.formatting import number_forms
from pyathina.io import IMPORT_NOTE_KEY
from pyathina.models import ImageStack
from pyathina.text_spectra import (
    _COMMENT_PREFIXES,
    _NO_VALUE,
    _column_names,
    _dataset_names,
    _fields,
    _is_comment,
    _longest,
    _number,
    _read_text,
    _split_name,
    _thousands,
    _unquoted,
    SOURCE_FORMAT_KEY,
    TABLE_CALL,
    TEXT_SPECTRUM_KEY,
    find_columns,
    is_row,
    numbers_alone,
    one_line,
    plain_signs,
    whole_records,
)

SOURCE_FORMAT = "table"
FILE_NUMBERS_KEY = "file_numbers"  # the single numbers of a JSON file, in the metadata
LINES_SHOWN = 200
# What parts the columns, as LoadTable and the window call it. (Blanks: spaces
# or tabs, as many as there are.)
SEPARATORS = {"tab": "\t", "comma": ",", "semicolon": ";", "blanks": " "}
DECIMALS = {"point": ".", "comma": ","}
CURVES, WAVES, IMAGE = "curves", "waves", "image"

SPREADSHEETS = frozenset({".xls", ".xlsx", ".xlsm", ".xlsb", ".ods", ".numbers"})
NO_EXCEL = "Excel files are not read: save the sheet as CSV first."
# What a spreadsheet writes for a value it does not have: no comment, though it begins with #.
_SHEET_ERROR = re.compile(r"\s*#(?:DIV/0!|N/A|NUM!|VALUE!|REF!|NAME\?|NULL!)")


@dataclass(frozen=True)
class Reading:
    """How a text file is read. ``decimal`` "": as the numbers of each column
    tell. ``names``: the line of the names, 0 for none; ``first``: that of the
    first numbers; both from 1."""

    separator: str = " "
    decimal: str = ""
    names: int = 0
    first: int = 1


@dataclass
class Table:
    """Columns of numbers. ``labels``: what the file calls them ("" for
    nothing); ``lines``: the line of each row in the file, from 1 (JSON: the
    number of the row, from 0); ``no_number``: where a cell holds something else."""

    labels: list[str]
    values: np.ndarray
    lines: list[int]
    no_number: np.ndarray
    said: str = ""  # of a number like 1.600: how it was read
    first: int = 1  # the first line of the numbers, and which cells of the lines above it hold one
    above: dict[int, list[bool]] = field(default_factory=dict)
    quotes_said: list[str] = field(default_factory=list)  # by whole_records

    @property
    def width(self) -> int:
        return self.values.shape[1]

    def columns_with_numbers(self) -> list[int]:
        return [int(index) for index in np.flatnonzero(~np.isnan(self.values).all(axis=0))]


@dataclass(frozen=True)
class Wanted:
    """What to make of a table: curves over the column ``x`` (None: over the
    point numbers), single waves, or an image, of the columns ``ys``.
    ``names``: those typed by the user, by column; ``name``: the first part of
    the datasets' names ("": the file's); ``seen``: how many columns the window
    showed the user, 0 without one."""

    ys: tuple[int, ...]
    x: int | None = None
    form: str = CURVES
    names: tuple[tuple[int, str], ...] = ()
    name: str = ""
    seen: int = 0


# ------------------------------------------------------------------ text files
def _is_row(line: str) -> bool:
    return not _is_comment(line) or _SHEET_ERROR.match(line) is not None


def records(lines: Sequence[str], how: Reading) -> tuple[list[str], list[str]]:
    """The lines with the rows put together, and what is to be said of those
    of the table. (A quote above the first line opens none within it.)"""
    separator = None if how.separator == " " else how.separator
    table = whole_records(lines[how.first - 1:], separator, how.first)
    return whole_records(lines[: how.first - 1], separator).lines + table.lines, table.said()


def _split(line: str, separator: str) -> list[str]:
    return _fields(plain_signs(line), None if separator == " " else separator)


def _value(cell: str, decimal: str) -> float:
    """The number in a cell, whose decimal sign is known; NaN: there is none."""
    forms = number_forms(_unquoted(cell))
    if forms:
        return float(forms.get(decimal, "nan"))
    number = _number(cell, False)  # nan, inf
    return np.nan if number is None else number


def read_text_table(lines: Sequence[str], how: Reading) -> Table:
    """The table in the lines of a text file. ValueError when there is no
    number from the first line on."""
    lines, quotes_said = records(lines, how)
    rows: list[list[str]] = []
    numbers: list[int] = []
    for number, line in enumerate(lines[how.first - 1:], how.first):
        cells = _split(line, how.separator) if number != how.names and _is_row(line) else []
        if is_row(cells):
            rows.append(cells)
            numbers.append(number)
    alone = [numbers_alone(row) for row in rows]
    while alone and not any(alone[-1]):  # text below the table
        for listed in (alone, rows, numbers):
            listed.pop()
    if not alone:
        raise ValueError(f"no numbers from line {how.first} on")
    width = max(map(len, rows))
    for listed in (alone, rows):
        for row in listed:
            row.extend([""] * (width - len(row)))
    said = ""
    if how.decimal:
        values = [[_value(cell, how.decimal) if cell else np.nan for cell in row] for row in alone]
    else:
        said = _thousands([row[0] for row in alone], alone, None if how.separator == " " else how.separator)
        read = [[_number(cell, True) for cell in row] for row in alone]
        values = [[np.nan if value is None else value for value in row] for row in read]
    table = np.asarray(values, dtype=np.float64)
    given = np.asarray([[bool(_unquoted(cell)) and _unquoted(cell).casefold() != "nan" for cell in row] for row in rows])
    labels = names_in(lines[how.names - 1], how.separator, width) if 0 < how.names <= len(lines) else [""] * width
    above = {
        number: [bool(cell) for cell in numbers_alone(_split(line, how.separator))]
        for number, line in enumerate(lines[: how.first - 1], 1) if _is_row(line)
    }
    return Table(labels, table, numbers, np.isnan(table) & given, said, how.first, above, quotes_said)


def names_in(line: str, separator: str, width: int) -> list[str]:
    """The names of ``width`` columns in a line: its cells, or its words where
    the sign between the columns is not in it (``# energy norm``)."""
    text = line.strip()
    prefix = next((one for one in _COMMENT_PREFIXES if text.startswith(one)), "")
    text = (line.replace(prefix, "", 1) if prefix else line).rstrip("\r\n")
    sign = None if separator == " " else separator
    found = None
    if sign is None or sign not in text:
        found = _column_names(line, sign, width, 0, width)
    if found is None:
        found = [_unquoted(cell) for cell in _fields(text, sign)]
    return (list(map(one_line, found)) + [""] * width)[:width]


def found_reading(lines: Sequence[str]) -> tuple[Reading, str]:
    """How text_spectra would read the file, by its first lines, and what it
    says of a doubt. A column of text may stand beside the numbers. (Numbers
    that end before the first lines do may be those of a long header.)"""
    few = min(LINES_SHOWN, len(lines))
    for most, texts in ((few, False), (len(lines), False), (few, True), (len(lines), True)):
        found = find_columns(lines, texts, most)
        if found is not None and (most == len(lines) or _longest(found.blocks).lines[-1] >= most - 10):
            break
    if found is None:
        return Reading(), ""
    lines = found.records.lines
    block = _longest(found.blocks)
    held = (~np.isnan(np.asarray(block.rows, dtype=np.float64))).sum(axis=0)
    key = int(np.argmax(held))  # its first full column: a line with a number there is one of the table
    first = next(number for number, row in zip(block.lines, block.rows) if not np.isnan(row[key]))
    for number in range(first - 1, -1, -1):
        row = found.cells[number]
        if not any(row):
            continue
        if not _is_row(lines[number]) or len(row) != block.columns:
            break
        if numbers_alone(row[key:key + 1])[0]:
            first = number
        elif row[key] and not _NO_VALUE.fullmatch(row[key]):
            break
    separator = " " if found.separator is None else found.separator
    above = next((number for number in range(first - 1, -1, -1) if lines[number].strip()), None)
    names = 0
    if above is not None:
        # As Load takes them, a name for each column; in a file with a column
        # of text, or one without any value, for each column with numbers.
        filled = np.flatnonzero(held)
        begins, end = int(filled[0]), int(filled[-1]) + 1
        named = _column_names(lines[above], found.separator, block.columns, begins, end) is not None
        if not named and found.separator is not None and len(_fields(lines[above], found.separator)) == block.columns:
            labels = names_in(lines[above], separator, block.columns)
            named = all(labels[index] and not any(numbers_alone([labels[index]])) for index in filled)
        names = above + 1 if named else 0
    return Reading(separator, "", names, first + 1), found.said


def decimal_found(lines: Sequence[str], how: Reading) -> str:
    """The decimal sign that the numbers in the lines show, to name it."""
    lines, _said = records(lines, how)
    for number, line in enumerate(lines[how.first - 1:], how.first):
        if number != how.names and _is_row(line):
            for cell in numbers_alone(_split(line, how.separator)):
                forms = number_forms(_unquoted(cell))
                if len(forms) == 1:
                    return next(iter(forms))
    return "."


# ------------------------------------------------------------------ JSON files
@dataclass
class JsonTable:
    """One table of a JSON file: its place ("scan/data"), and the single
    numbers that stand beside its lists."""

    path: str
    labels: list[str]
    rows: list[list[object]]
    beside: dict[str, float] = field(default_factory=dict)

    def cells(self, most: int) -> list[list[str]]:
        return [["" if one is None else str(one) for one in row] for row in self.rows[:most]]

    def table(self) -> Table:
        values = np.asarray([[_json_number(one) for one in row] for row in self.rows], dtype=np.float64)
        given = np.asarray([[one is not None and one != "" and one == one for one in row] for row in self.rows])
        return Table(self.labels, values, list(range(len(self.rows))), np.isnan(values) & given)


def _json_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return np.nan  # null, text, true
    try:
        return float(value)
    except OverflowError:  # a whole number of more than 308 digits
        return np.nan


def _is_list(value) -> bool:
    """A list of numbers, texts and nulls, and of nothing deeper."""
    return isinstance(value, list) and len(value) > 1 and not any(isinstance(one, (list, dict)) for one in value)


def json_tables(data) -> list[JsonTable]:
    """The tables in what a JSON file holds, in its order, each with a path of
    its own: that is how one is chosen. (A list named "scan/data" and one named
    "data" in "scan" had the same.)"""
    found: list[JsonTable] = []

    def add(path: str, labels: list[str], rows: list[list], beside: dict[str, float]) -> None:
        if any(not np.isnan(_json_number(one)) for row in rows for one in row):
            found.append(JsonTable(path, labels, rows, beside))

    def look(value, path: str, beside: dict[str, float]) -> None:
        if isinstance(value, list) and len(value) > 1:
            if all(isinstance(row, dict) for row in value):
                labels = list(dict.fromkeys(name for row in value for name in row))
                add(path, labels, [[row.get(name) for name in labels] for row in value], beside)
            elif all(isinstance(row, list) and not any(isinstance(one, (list, dict)) for one in row) for row in value):
                width = max(map(len, value))
                add(path, [""] * width, [row + [None] * (width - len(row)) for row in value], beside)
        elif isinstance(value, dict):
            alone = {name: _json_number(one) for name, one in value.items() if not np.isnan(_json_number(one))}
            lengths: dict[int, list[str]] = {}
            for name, one in value.items():
                if _is_list(one):
                    lengths.setdefault(len(one), []).append(name)
            for names in lengths.values():
                where = path if path and len(lengths) == 1 else _join(path, names[0])
                add(where, names, [list(row) for row in zip(*(value[name] for name in names))], alone)
            for name, one in value.items():
                if not _is_list(one):
                    look(one, _join(path, name), alone)

    look(data, "", {})
    if len(found) > 1:
        places = [table.path or "/" for table in found]
        taken = set(places)
        for index, (table, place) in enumerate(zip(found, places)):
            table.path = place
            if place in places[:index]:
                table.path = next(path for n in range(2, 2 * len(found) + 2) if (path := f"{place} ({n})") not in taken)
                taken.add(table.path)
    return found


def _join(path: str, name: str) -> str:
    return f"{path}/{name}" if path else str(name)


# ----------------------------------------------------------------------- files
@dataclass
class TableFile:
    """A file with its text read, but not its numbers: the lines of a text
    file, or the tables of a JSON file."""

    path: Path
    lines: list[str] = field(default_factory=list)
    tables: list[JsonTable] = field(default_factory=list)
    open_end: bool = False  # it ends within its last line

    @property
    def is_json(self) -> bool:
        return bool(self.tables)

    def json_table(self, wanted: str = "") -> JsonTable:
        """The one at the place ``wanted``; "": the longest."""
        if not wanted:
            return max(self.tables, key=lambda table: len(table.rows))
        for table in self.tables:
            if table.path == wanted:
                return table
        listed = ", ".join(f'"{table.path}"' for table in self.tables[:8]) + (", …" if len(self.tables) > 8 else "")
        raise ValueError(f'there is no table "{wanted}": {listed}')


def open_table(path: str | Path) -> TableFile:
    """The text of a file. ValueError when it cannot be read, or is a JSON
    file without a table."""
    path = Path(path)
    if path.suffix.casefold() in SPREADSHEETS:
        raise ValueError(f"{path.name}: {NO_EXCEL}")
    text = _read_text(path)
    called_json = path.suffix.casefold() == ".json"
    if called_json or text.lstrip()[:1] in ("{", "["):
        try:
            tables = json_tables(json.loads(text))
        except (ValueError, RecursionError) as error:
            if called_json:
                raise ValueError(f"{path.name} is no JSON file, or it is cut off: {error}") from None
        else:
            if not tables:
                raise ValueError(
                    f"{path.name} holds no table: no lists of numbers with names, no list of records and no list of rows."
                )
            return TableFile(path, tables=tables)
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"{path.name} is empty.")
    return TableFile(path, lines, open_end=not text.endswith(("\n", "\r")))


# -------------------------------------------------------------------- datasets
def column_names(table: Table, x: int | None, typed: Sequence[tuple[int, str]] = ()) -> list[tuple[str, str]]:
    """(name, units) of each column: as typed, or as in the file, or, without a
    name there, as Load calls it, y with the number of the column, from 0."""
    labels = list(table.labels)
    for index, name in typed:
        if index < len(labels):
            labels[index] = name
    held = len(table.columns_with_numbers())
    names = []
    for index, label in enumerate(labels):
        if label:
            names.append(_split_name(label))
        elif index == x:
            names.append(("x", ""))
        elif held == 1:
            names.append(("value", ""))
        else:
            names.append(("y" if held == 2 and x is not None else f"y{index}", ""))
    return names


def _where(numbers: Sequence[int], word: str) -> str:
    return f"{word} {', '.join(map(str, numbers[:3]))}{'…' if len(numbers) > 3 else ''}"


def _notes(table: Table, wanted: Wanted, used: list[int], word: str, open_end: bool) -> list[str]:
    """What is to be said of a table: what in it was no number, or left out."""
    notes = [*filter(None, [table.said]), *table.quotes_said]
    above = [
        number for number, holds in table.above.items()
        if all(index < len(holds) and holds[index] for index in used)
    ]
    if above:
        notes.append(f"{len(above)} line(s) with numbers above line {table.first} are not among the values ({_where(above, 'line')})")
    texts = table.no_number[:, used]
    if count := int(texts.sum()):
        rows = [table.lines[row] for row in np.flatnonzero(texts.any(axis=1))]
        notes.append(f"{count} cell(s) hold no number and are empty now ({_where(rows, word)})")
    if wanted.x is not None and wanted.form == CURVES:
        without = [table.lines[row] for row in np.flatnonzero(~np.isfinite(table.values[:, wanted.x]))]
        if without:
            notes.append(f"{len(without)} {word}(s) without an x left out ({_where(without, word)})")
    more = [index + 1 for index in table.columns_with_numbers() if index >= wanted.seen > 0]
    if more:
        notes.append(f"{_where(more, 'column')} left out: further down the lines have more columns than those shown")
    if open_end:
        notes.append("the last line has no end, it may be cut off")
    return notes


def datasets(table: Table, wanted: Wanted, path: Path, *, record: dict, call: dict, open_end: bool = False) -> list:
    """The datasets of a table: curves as load_text_spectra makes them, or one
    image. ``record``: how the file was read, for their metadata; ``call``: the
    same as LoadTable takes it. ValueError when they cannot be made."""
    if not wanted.ys:
        raise ValueError("no column is used")
    x = wanted.x if wanted.form == CURVES else None
    ys = list(wanted.ys)
    used = ys if x is None else [x, *ys]
    names = column_names(table, x, wanted.names)
    holding = set(table.columns_with_numbers())
    for index in used:
        if index >= table.width:
            raise ValueError(f"there is no column {index + 1}: it has {table.width}")
        if index not in holding:
            raise ValueError(f"the column {names[index][0]} holds no numbers")
    keep = np.isfinite(table.values[:, x]) if x is not None else np.ones(len(table.values), dtype=bool)
    if keep.sum() < 2:
        raise ValueError("there are fewer than two lines of numbers")
    called = wanted.name or path.stem
    word = "row" if "table" in record else "line"
    notes = _notes(table, wanted, used, word, open_end)
    record = {
        "file": str(path.resolve()), "columns": [name for name, _units in names], "other_blocks": 0, **record,
    }
    if wanted.names:
        # These names take the place of the line of names, which LoadTable would
        # then read as a row where the numbers begin there (names like 100, 200).
        call = {**call, "names": [f"{name} ({units})" if units else name for name, units in names]}
        if "first" in call:
            call["first"] = table.lines[0]
    note = {IMPORT_NOTE_KEY: f"{path.name}: {'; '.join(notes)}"} if notes else {}

    def attrs(column: dict, **chosen) -> dict:
        told = ", ".join(f"{key}={value!r}" for key, value in {**chosen, **call}.items())
        return {SOURCE_FORMAT_KEY: SOURCE_FORMAT, TEXT_SPECTRUM_KEY: {**record, **column, TABLE_CALL: told}, **note}

    if wanted.form == IMAGE:
        stack = ImageStack(table.values[None][:, :, ys].copy(), name=called, source_path=str(path))
        stack.data_array.attrs.update(attrs({"columns_used": ys}, y=ys, as_image=True))
        return [stack]
    x_name, x_units = names[x] if x is not None else ("point", "")
    places = table.values[keep, x] if x is not None else np.arange(len(table.values), dtype=np.float64)
    axis = {"long_name": x_name, "units": x_units}
    return [
        xr.DataArray(
            table.values[keep, index],
            dims=("x",),
            coords={"x": xr.DataArray(places.copy(), dims=("x",), attrs=dict(axis))},
            attrs={
                **attrs({"column": names[index][0], "x_column": x_name}, x=x, y=index),
                "long_name": names[index][0], "units": names[index][1],
            },
            name=name,
        )
        for index, name in zip(ys, _dataset_names(called, [names[index][0] for index in ys]))
    ]


class ReadTable(NamedTuple):
    """The numbers of a file; how they were read, for the metadata of the
    datasets and as LoadTable takes it; and a JSON file's single numbers."""

    table: Table
    record: dict
    call: dict
    beside: dict[str, float]


def read_table(file: TableFile, how: Reading, wanted_table: str = "") -> ReadTable:
    try:
        if file.is_json:
            chosen = file.json_table(wanted_table)
            call = {"table": chosen.path} if len(file.tables) > 1 else {}
            return ReadTable(chosen.table(), {"table": chosen.path}, call, chosen.beside)
        table = read_text_table(file.lines, how)
    except ValueError as error:
        raise ValueError(f"{file.path.name}: {error}") from None
    separator = next(name for name, sign in SEPARATORS.items() if sign == how.separator)
    record = {
        "separator": separator, "decimal_comma": how.decimal == ",", "decimal": how.decimal or "found",
        "names_line": how.names, "first_line": how.first,
        "header": [line.rstrip() for line in file.lines[: how.first - 1] if line.strip()][-40:],
    }
    call = {"separator": separator, **({"decimal": how.decimal} if how.decimal else {}), "names": how.names, "first": how.first}
    return ReadTable(table, record, call, {})


def made_of(file: TableFile, read: ReadTable, wanted: Wanted, said: str = "") -> list:
    """The datasets of a file, with the single numbers of a JSON file in their
    metadata. ``said``: what the settings that were found left in doubt."""
    table, record, call, beside = read
    if said and not table.said:
        table = replace(table, said=said)
    # (Of a table whose last line is not the file's, nothing is cut off.)
    open_end = file.open_end and bool(table.lines) and table.lines[-1] == len(file.lines)
    try:
        made = datasets(table, wanted, file.path, record=record, call=call, open_end=open_end)
    except ValueError as error:
        raise ValueError(f"{file.path.name}: {error}") from None
    for data in made if beside else ():
        getattr(data, "data_array", data).attrs[FILE_NUMBERS_KEY] = dict(beside)
    return made


# --------------------------------------------------------- the console command
def _sign(given, known: dict[str, str], what: str) -> str:
    sign = known.get(str(given).strip().casefold(), str(given))
    if sign not in known.values():
        raise ValueError(f"{what} is one of {', '.join(repr(name) for name in known)}, or the sign itself")
    return sign


def _column(given, table: Table, names: list[tuple[str, str]]) -> int:
    """The number of a column given by its number, from 0, or its name."""
    if isinstance(given, (int, np.integer)) and not isinstance(given, bool):
        if 0 <= given < table.width:
            return int(given)
        raise ValueError(f"there is no column {given}: they are 0 to {table.width - 1}")
    typed = str(given).strip()
    same = [index for index, (name, _units) in enumerate(names) if name == typed or table.labels[index] == typed]
    same = same or [index for index, (name, _units) in enumerate(names) if name.casefold() == typed.casefold()]
    if len(same) == 1:
        return same[0]
    listed = ", ".join(f"{index} {name}" for index, (name, _units) in enumerate(names[:12])) + (", …" if len(names) > 12 else "")
    raise ValueError(f"{'several columns are' if same else 'no column is'} called {typed}: {listed}")


def load_table(
    path: str | Path, x=0, y=None, separator=None, decimal=None, names=None, first=None, table=None, as_image: bool = False,
) -> list:
    """The datasets for LoadTable: ``x`` and ``y`` by number or name, and None
    for the settings that are to be found."""
    file = open_table(path)
    how, said = found_reading(file.lines) if not file.is_json else (Reading(), "")
    given = names if isinstance(names, (list, tuple)) else ()
    if separator is not None:
        how = replace(how, separator=_sign(separator, {**SEPARATORS, "spaces": " "}, "separator"))
    if decimal is not None:
        how = replace(how, decimal=_sign(decimal, DECIMALS, "decimal"))
    if separator is not None or decimal is not None:
        said = ""
    for key, line in (("first", first), ("names", None if given else names)):
        if line is not None:
            lowest = 1 if key == "first" else 0
            if isinstance(line, bool) or not isinstance(line, (int, np.integer)) or line < lowest:
                raise ValueError(f"{key} is the number of a line, from 1" + ("" if lowest else ", or a list of names"))
            how = replace(how, **{key: int(line)})
    if given and how.names >= how.first:  # found among the numbers, as the user says: a row
        how = replace(how, names=0)
    whole = read_table(file, how, str(table or ""))
    if first is not None:  # the user knows what stands above it
        whole.table.above.clear()
    read = whole.table
    if len(given) > read.width:
        raise ValueError(f"{len(given)} names for {read.width} columns")
    typed = tuple((index, str(name)) for index, name in enumerate(given) if str(name).strip())
    holding = read.columns_with_numbers()
    called = column_names(read, None, typed)
    listed = [y] if isinstance(y, (str, int, np.integer)) else y
    if as_image:
        ys = holding if y is None else [_column(one, read, called) for one in listed]
        wanted = Wanted(tuple(ys), None, IMAGE, typed)
    else:
        alone = y is None and x == 0 and holding == [0]
        titles = [name if read.labels[index] or given else f"column {index + 1}" for index, (name, _units) in enumerate(called)]
        without = [titles[index] for index in range(1, read.width) if read.labels[index] or read.no_number[:, index].any()]
        if alone and without:
            left_out = f"no numbers in {', '.join(without[:3])}{', …' if len(without) > 3 else ''}: the values are those of {titles[0]}"
            whole = whole._replace(table=replace(read, said="; ".join(filter(None, (read.said or said, left_out)))))
        over = None if x is None or alone else _column(x, read, called)
        if over is not None and over not in holding:
            raise ValueError(
                f"the column {over} {called[over][0]} holds no numbers: say which one is x, or x=None for the point numbers"
            )
        ys = [one for one in holding if one != over] if y is None else [_column(one, read, called) for one in listed]
        wanted = Wanted(tuple(ys), over, CURVES if over is not None else WAVES, typed)
    return made_of(file, whole, wanted, said)
