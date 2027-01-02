"""Spectra in text files: columns of numbers, as other programs write them
(CSV, tab or space separated, ASCII exports, Athena's ``.xmu`` and ``.nor``).

The first column is x (an energy, say); every other column is a spectrum
over it, and becomes a 1D dataset of its own. A file of one column is a
spectrum over its point numbers.

What is read:

* the separator: tab, semicolon, comma or spaces, whichever reads the most
  rows (then the most columns; but with a tab, ``120 137`` is one number);
  a decimal comma (``1,5``) is read too, in a comma-separated file where it
  is in quotes;
* thousands apart, as spreadsheets write them (``1 600``, ``1.600,5`` and
  ``"1,600.5"``); the file's other numbers say what ``1.600`` is;
* the numbers: the longest run of rows with the same number of columns
  (blank lines inside it are skipped). Lines above it (titles, comments
  starting with ``#``, ``%``, ``!`` or ``//``) are kept as the file's
  header; other runs of numbers are left out and counted;
* the column names: the line just above the numbers, when it has a name
  for every column (``Energy (eV), TEY, FY`` or Athena's
  ``# energy norm``); units in brackets (``Energy (eV)``,
  ``Energy [eV]``) or after a slash (``BE/eV``, known units only) are
  the axis's units. Without names: x and y (y1, y2… for several).

athina's own text export with metadata is read as it was written, without
these rules (``own_export``). One with a column of x for each curve is known by
its names (``_x_columns``): "Fe: Energy (eV)", "Fe (counts)", "Co: Energy (eV)"…

Nothing is guessed beyond the file: units no line gives stay empty, and the
values are as written, in the file's order.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import xarray as xr

from pyathina.formatting import MINUS_SIGNS, PLUS_SIGNS, number_forms, plain_digits
from pyathina.io import IMPORT_NOTE_KEY

# The dataset's record of where it came from (as igor_io's "source_format").
SOURCE_FORMAT_KEY = "source_format"
TEXT_SPECTRUM_KEY = "text_spectrum"
SOURCE_FORMAT = "text_spectrum"
# In that record, of a file the user said how to read (pyathina.table_import):
# what LoadTable is to be given to read it so again.
TABLE_CALL = "load_table"

_COMMENT_PREFIXES = ("#", "%", "!", "//")
# Separators, most specific first; None: runs of spaces or tabs.
_SEPARATOR_NAMES = {"\t": "tab", ";": "semicolon", ",": "comma", None: "spaces"}
# Units after a slash, only these: "I/I0" is a ratio, not I in units of I0.
# (Casefolded, as the text they are compared with: that makes a Greek μ of µ.)
_SLASH_UNITS = {unit.casefold() for unit in (
    "ev", "kev", "mev", "nm", "µm", "um", "mm", "m", "s", "ms", "µs", "us",
    "k", "deg", "°", "rad", "a.u.", "arb.u.", "au", "counts", "cps", "%",
)}
# A number with a decimal comma: digits, a comma, digits (1,5 or ,5).
_DECIMAL_COMMA = re.compile(r"^[+-]?\d*,\d+(?:[eEdD][+-]?\d+)?$")
# The sign that tells two columns apart (µ+ and µ−, I (+) and I (-)), in words.
_SIGNS = {**dict.fromkeys(PLUS_SIGNS, "plus"), **dict.fromkeys(MINUS_SIGNS, "minus")}
_BRACKET_UNITS = re.compile(r"^(?P<name>.*?)\s*[\(\[](?P<units>[^()\[\]]*)[\)\]]\s*$")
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
    # The file ends within its last line of numbers: a program that still
    # writes it, or a copy that stopped, may have cut the last number short.
    # (Some programs leave out the last line end.)
    last_line_open: bool = False
    # Of a number like 1.600 that the file's other numbers decided: how it
    # was read.
    said: str = ""
    # The lines (from 1) with numbers that are in no run: a cell in them is
    # no number, or missing, or such a line cut them off.
    left_out: list[int] = field(default_factory=list)
    quotes_said: list[str] = field(default_factory=list)  # by whole_records
    # Of a file with a column of x for each curve: that of each of ``columns``,
    # as (name, units, values); ``x`` is the first one's. Else empty.
    own_x: list[tuple[str, str, np.ndarray]] = field(default_factory=list)


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith(_COMMENT_PREFIXES)


# Thousands apart, as spreadsheets write numbers for people.
WRITTEN_OUT = re.compile(r"\d[ .,\u00a0\u2009\u202f]\d{3}(?!\d)")
# What can tell something about 1.600 where the file has no comma: a whole
# number, or one in three groups; and 1 600, which is to be put together.
_TELLING = re.compile(r"^[+-]?\d+$|\d[ \u00a0\u2009\u202f]\d{3}(?!\d)|\d\.\d{3}\.\d{3}")
_NUMBER_BEGINS = tuple("0123456789+-.,\"'")
# A number that shows how its program parts the thousands: 1,009.5, 1.234.567.
_PARTED = re.compile(r"\d([.,])\d{3}[.,]\d")
_APOSTROPHES = re.compile(r"(?<=\d)['\u2019](?=\d{3}(?!\d))")
_SPACE_INSIDE = re.compile(r"\d 0\d\d(?!\d)")  # 1 050
# In a line with spaces between its columns: a number with no-break spaces.
_NO_BREAK_SPACES = "\u00a0\u2009\u202f"
_NO_BREAK_INSIDE = re.compile(rf"(?<![\d.,])[1-9]\d{{0,2}}(?:[{_NO_BREAK_SPACES}]\d{{3}})+(?!\d)")


def plain_signs(line: str) -> str:
    """A line without what parts no columns in any file: a real minus becomes
    "-", and 1'600 is 1600."""
    return _APOSTROPHES.sub("", line.replace("\u2212", "-"))


class Records(NamedTuple):
    """The lines of a file by :func:`whole_records`, and the numbers of those
    with numbers in quotes, and of those with quotes that do not end."""

    lines: list[str]
    inside: list[int]
    open_quotes: list[int]

    def said(self, above: int = 0) -> list[str]:
        """What is to be said of the lines below the line ``above``."""
        notes = []
        for lines, what in (
            (self.inside, "in quotes that began above, read as text and not as numbers"),
            (self.open_quotes, "with a quote that does not end as in a CSV file, read as it stands"),
        ):
            if found := [number for number in lines if number > above]:
                which = ", ".join(map(str, found[:3])) + ("…" if len(found) > 3 else "")
                notes.append(f"{len(found)} line(s) {what} (line {which})")
        return notes


def whole_records(lines: Sequence[str], separator: str | None = None, first: int = 1) -> Records:
    """The lines of a file with each row that goes over several of them, by a
    line break within quotes, put together in its first line. The others are
    left empty, so that the lines keep their numbers. (A note "Fe⏎701,99,Co"
    was read as a point at 701.) A line whose quotes do not end as in a CSV
    file is read as it stands. ``separator`` None: it is still to be found, any
    but blanks. ``first``: the number of the first line."""
    lines, inside, open_quotes = list(lines), [], []
    separators = [separator] if separator else [sign for sign in _SEPARATOR_NAMES if sign]
    odd = [number for number, line in enumerate(lines) if line.count('"') % 2]
    done = -1  # the last line of the row before
    for place, number in enumerate(odd):
        if number <= done or _is_comment(lines[number]):
            continue
        opened = [sign for sign in separators if not _ends_its_quotes(lines[number], sign)]
        if not opened:
            continue
        end = odd[place + 1] if place + 1 < len(odd) else number
        whole = "\n".join(lines[number:end + 1])
        if end > number and any(_ends_its_quotes(whole, sign) for sign in opened):
            # Ditto marks in two rows, " and ", look the same as such a note.
            inside += [
                one + first for one in range(number + 1, end + 1)
                if len(cells := [_unquoted(cell) for cell in re.split("[\t;,]", lines[one])]) > 1
                and any(cell and _is_numeric(cell) for cell in cells)
            ]
            lines[number:end + 1] = [whole, *[""] * (end - number)]
            done = end
        else:
            open_quotes.append(number + first)
    return Records(lines, inside, open_quotes)


def _ends_its_quotes(text: str, separator: str) -> bool:
    """Whether ``text`` is one row as a CSV file has it."""
    try:
        list(csv.reader([text], delimiter=separator, skipinitialspace=True, strict=True))
    except csv.Error:
        return False
    return True


def is_row(cells: list[str]) -> bool:
    """Whether a line is a row of the table: ",," is one, without values, an empty line none."""
    return len(cells) > 1 or any(cells)


def _fields(line: str, separator: str | None) -> list[str]:
    if separator is None:
        if any(space in line for space in _NO_BREAK_SPACES) and re.search("[ \t]", line.strip()):
            line = _NO_BREAK_INSIDE.sub(lambda found: re.sub(r"\D", "", found[0]), line)
        # (A line break in a row is one within quotes: "1⏎2" is no two columns.)
        return re.split(r"[^\S\n]+", line.strip()) if "\n" in line else line.split()
    pieces = [piece.strip() for piece in line.split(separator)]
    if '"' in line and any(piece.count('"') % 2 or '""' in piece[1:-1] for piece in pieces):
        # In quotes it parts no columns: "1,600.5" or "TEY, normalised"; and
        # a quote is written twice: "5"" wafer".
        try:
            [pieces] = csv.reader([line], delimiter=separator, skipinitialspace=True)
        except (csv.Error, ValueError):  # quotes, but not as in a CSV file
            return pieces
        pieces = [piece.strip() for piece in pieces]
    return pieces


def _cells(lines: list[str], separator: str | None, texts: bool = False) -> tuple[list[list[str]], str]:
    """The cells of each line, with the numbers in them as ``_number`` reads
    them (:func:`_thousands`), and what is to be said of these. ``texts``: a
    cell of text counts as an empty one."""
    rows = [_fields(plain_signs(line), separator) for line in lines]
    if texts:
        rows = [numbers_alone(row) for row in rows]
        return rows, _thousands([row[0] if row else "" for row in rows], rows, separator)
    if not any(WRITTEN_OUT.search(cell) for row in rows for cell in row):
        return rows, ""
    # The usual file, 700.500 and 1.234 in every line, is read at once.
    if not any(
        "," in cell or _TELLING.search(cell)
        for row in rows if row and row[0][:1] in _NUMBER_BEGINS for cell in row
    ):
        return rows, ""
    return rows, _thousands(lines, rows, separator)


def numbers_alone(row: list[str]) -> list[str]:
    """The cells of a line with "" for those that hold no number."""
    return [cell if number_forms(_unquoted(cell)) or _number(cell, False) is not None else "" for cell in row]


def _thousands(lines: list[str], rows: list[list[str]], separator: str | None) -> str:
    """Put the numbers in ``rows``, the cells of ``lines``, together: 1 600 and
    1.600,5 become 1600 and 1600,5. Whether 1.600 is 1.6 or 1600 follows from
    its column (_column_sign); where nothing tells, its sign is the decimal
    one. The answer is what is to be said of the first number that others
    decided, or that is not as others of its table are, for each sign and each
    way in which it was read."""
    said: dict[tuple[str, str], str] = {}  # by the sign in doubt, and the decimal sign it was read with
    forms = [[number_forms(_unquoted(cell)) for cell in row] for row in rows]
    for table in _tables(lines, rows, forms):
        shown = _decimal_sign([(rows[number], forms[number]) for number in table])
        # Tabs that only end the lines part no columns.
        parted = separator != "\t" or any(sum(map(bool, rows[number])) > 1 for number in table)
        apart = {
            found[1] for number in table for cell, form in zip(rows[number], forms[number])
            if len(form) == 1 and (found := _PARTED.search(cell))
        }
        signs = {sign for number in table for cell in rows[number] for sign in ".," if sign in cell}
        # 700.500 beside 1,234, or "700,500" in a CSV file without a point.
        unsure = "," in signs and ("." in signs) != (separator == ",")
        for index in range(len(rows[table[0]])):
            column = [(rows[number][index], forms[number][index]) for number in table]
            decided = _column_sign(column, shown, apart, separator)
            for number, (cell, form) in zip(table, column):
                if not form or not WRITTEN_OUT.search(cell):
                    continue
                # 700 120, and 700.500,1600 or 123,456,789, with no separator beside
                # them, and 700,1 600, are columns.
                alone = "," not in cell if separator == "," else len(rows[number]) == 1 or not parted
                listed = "," in cell and not _DECIMAL_COMMA.match(_unquoted(cell))
                if alone and (listed or len(cell.split()) > 1):
                    continue
                if len(form) == 1:
                    [sign] = form
                else:
                    own = _own_sign(cell, separator, shown)
                    sign = decided or own
                    way = ("," if "," in cell else ".", sign)
                    odd = shown != own if shown else unsure and not decided
                    if way not in said and form["."] != form[","] and (sign != own or odd):
                        read, other = (f"{float(form[one]):.10g}" for one in (sign, "," if sign == "." else "."))
                        said[way] = f"{cell} was read as {read}, not {other}"
                        if sign == own and shown:
                            said[way] += f": its column does not tell, others have a decimal {_SIGN_NAMES[shown]}"
                rows[number][index] = form[sign].replace(".", sign)
    return "; ".join(said.values())


_SIGN_NAMES = {".": "point", ",": "comma"}


def _own_sign(cell: str, separator: str | None, shown: str) -> str:
    """The decimal sign of a number in doubt taken by itself: the one it has.
    (A comma in a comma-separated file was in quotes: "1,600" is 1600, unless
    the file has decimal commas.)"""
    return "," if "," in cell and (separator != "," or shown == ",") else "."


def _column_sign(column: list[tuple[str, dict]], shown: str, apart: set[str], separator: str | None) -> str:
    """The decimal sign of the numbers in doubt of a column (1.600): that of
    its other numbers, or, beside whole numbers below 1000 (978, 1.050), the
    one that makes them whole too, or that of a program that parts the
    thousands so in another column (``apart``: 5,964 beside 1,009.5). "" when
    nothing tells: each has its own sign then, though other columns have
    another (``shown``): the text of an instrument, 700.100, stands beside the
    numbers of a program in the computer's language, 1,950E-09."""
    told = [sign for _cell, form in column if len(form) == 1 for sign in form]
    doubtful = [
        (cell, form) for cell, form in column
        if len(form) == 2 and WRITTEN_OUT.search(cell) and form["."] != form[","]
    ]
    if told:
        return told[0] if len(set(told)) == 1 and len(told) >= len(doubtful) else ""
    own = {_own_sign(cell, separator, shown) for cell, _form in doubtful}
    numbers = [_unquoted(cell) for cell, _form in column]
    whole = [abs(int(number)) for number in numbers if re.fullmatch(r"[+-]?\d+", number)]
    if len(own) != 1 or max(whole, default=0) >= 1000:
        return ""
    if apart == {"," if "," in cell else "." for cell, _form in doubtful}:
        return "." if apart == {","} else ","
    if not any(whole) or shown in own:
        return ""
    [sign] = own
    # 978 beside 1.050, not 1 beside 1.125, nor 700 beside 700.625.
    small = [abs(float(form[sign])) for _cell, form in doubtful]
    if np.median([number for number in whole if number]) <= (3.0 if shown else 10.0) * np.median(small):
        return ""
    return "," if sign == "." else "."


def _decimal_sign(table: list[tuple[list[str], list[dict]]]) -> str:
    """The decimal sign that the numbers of a table show; "" when they show
    none, or both. A few numbers beside rows that are all in doubt (0,5 and
    1,25 above 700.500 and 1.234) do not count."""
    signs: set[str] = set()
    telling = doubtful = both = 0
    for row, read in table:
        shown = {sign for form in read if len(form) == 1 for sign in form}
        doubt = any(len(form) == 2 and WRITTEN_OUT.search(cell) for cell, form in zip(row, read))
        signs |= shown
        telling += bool(shown)
        doubtful += doubt
        both += bool(shown) and doubt
    return signs.pop() if len(signs) == 1 and (both or telling >= doubtful) else ""


def _tables(lines: list[str], rows: list[list[str]], forms: list[list[dict]]) -> list[list[int]]:
    """The lines (their numbers) of each run of rows with as many numbers. A
    program can write 0,5 above or below a table with decimal points: what
    stands there says nothing about 700.500 in the table."""
    tables: list[list[int]] = []
    columns = 0
    for number, (line, row, read) in enumerate(zip(lines, rows, forms)):
        if not any(row):
            continue  # a blank line ends no table (as in _blocks)
        if _is_comment(line) or not all(
            form or _number(cell, False) is not None for cell, form in zip(row, read)
        ):
            columns = 0
            continue
        if len(row) != columns:
            tables.append([])
            columns = len(row)
        tables[-1].append(number)
    return tables


def _unquoted(cell: str) -> str:
    return cell.strip().strip('"').strip("'")


def _number(text: str, decimal_comma: bool) -> float | None:
    text = _unquoted(text)
    if decimal_comma and "," in text:
        # Only a comma between digits: "2," is no number here.
        if not _DECIMAL_COMMA.match(text):
            return None
        text = text.replace(",", ".")
    if text == "":
        return float("nan")  # an empty cell
    if "_" in text:
        return None  # a label: float() reads 12_1 as 121, as Python code is written
    try:
        return float(text.replace("D", "E").replace("d", "e"))  # Fortran 1.0D+03
    except ValueError:
        return None


def _row(cells: list[str], decimal_comma: bool) -> list[float] | None:
    """The numbers of a line, or None when it is not a line of numbers."""
    # An empty last cell stays a cell (NaN): a separator at the end of every
    # line makes a last column of NaN, which read_text_spectra drops.
    values = [_number(cell, decimal_comma) for cell in cells]
    if not values or any(value is None for value in values):
        return None
    if all(np.isnan(value) for value in values):
        return None
    return values  # type: ignore[return-value]


@dataclass
class _Block:
    start: int  # index of its first line
    rows: list[list[float]]
    lines: list[int]  # the index of each row's line

    @property
    def columns(self) -> int:
        return len(self.rows[0]) if self.rows else 0


def _blocks(lines: list[str], rows: list[list[str]], decimal_comma: bool) -> list[_Block]:
    blocks: list[_Block] = []
    current: _Block | None = None
    for number, (line, cells) in enumerate(zip(lines, rows)):
        if not line.strip():
            continue  # blank lines do not end a run
        if not any(map(_unquoted, cells)):
            # An empty row of a spreadsheet (";;" or ",,", or '"",""') does
            # not either: it cut the spectrum in two, and the shorter part
            # was lost.
            continue
        row = None if _is_comment(line) else _row(cells, decimal_comma)
        if row is None:
            current = None
            continue
        if current is not None and len(row) == current.columns:
            current.rows.append(row)
            current.lines.append(number)
            continue
        current = _Block(number, [row], [number])
        blocks.append(current)
    return [block for block in blocks if len(block.rows) >= 2]


# A number, or two that touch (701.0-10.5, columns of a fixed width). (Its
# first digit is found in one way only: with [\d.,]* before it, a cell of
# 40 000 digits and commas that ends in a word took 20 s.)
_NUMERIC = re.compile(r"[+-]?[.,]*\d[\d.,]*(?:[eEdD][+-]?\d+)?(?:[+-][\d.,eEdD+-]*)?")
# What programs write where there is no number: #DIV/0!, ****, --, n/a.
_NO_VALUE = re.compile(r"[#*?-].*|n/?a|null|none", re.IGNORECASE)


# A date or a range (2026-01-05, 0-10). In every column they are names: of
# numbers that touch, a line would have fewer cells than the table.
_JOINED = re.compile(r"\d[+-]\d")


def _is_numeric(cell: str) -> bool:
    return bool(_NUMERIC.fullmatch(cell)) or _number(cell, False) is not None


def _left_out(lines: list[str], cells: list[list[str]], block: _Block, blocks: list[_Block]) -> tuple[list[int], int]:
    """The lines with numbers that are in no run (a cell is no number, or one
    is missing) or alone, cut off by such a line; and the first line of the
    table that ``block`` is a part of, to find the names above it."""
    runs = {number for one in blocks for number in one.lines}
    alike = {number for one in blocks if one.columns == block.columns for number in one.lines}
    left: list[int] = []
    begun = False  # the first whole line of the table has been
    for number, (line, row) in enumerate(zip(lines, cells)):
        if number in runs:
            begun = begun or number in alike
            continue
        filled = [cell for cell in map(_unquoted, row) if cell]
        if not filled or _is_comment(line):
            continue
        if len(row) == block.columns and all(map(_JOINED.search, filled)):
            continue
        numbers = [_is_numeric(cell) for cell in filled]
        of_table = any(numbers) and all(
            numeric or _NO_VALUE.fullmatch(cell) for cell, numeric in zip(filled, numbers)
        )
        whole = of_table and len(row) == block.columns
        # Above the table a title may begin with a number: 700 eV.
        if (numbers[0] or whole) if begun else (numbers[0] and whole):
            left.append(number)
            begun = begun or all(numbers)
        if of_table and len(row) <= block.columns:
            alike.add(number)
    alike &= runs | set(left)
    top = block.start
    for number in range(block.start - 1, -1, -1):
        if number in alike:
            top = number
        elif any(cells[number]):
            break
    return left, top


def one_line(name: str) -> str:
    """A name without the line breaks that a spreadsheet's cell can hold."""
    return " ".join(name.split()) if "\n" in name else name


def _split_name(text: str) -> tuple[str, str]:
    """``Energy (eV)`` → (Energy, eV); ``BE/eV`` → (BE, eV)."""
    text = text.strip().strip('"').strip("'").strip()
    match = _BRACKET_UNITS.match(text)
    if match and match.group("name").strip() and match.group("units").strip() not in _SIGNS:  # TEY (+)
        return match.group("name").strip(), match.group("units").strip()
    match = _SLASH.match(text)
    if match and match.group("name").strip() and match.group("units").casefold() in _SLASH_UNITS:
        return match.group("name").strip(), match.group("units")
    if text.endswith("))"):  # I (counts/(s A))
        depth = 0
        for place in range(len(text) - 1, 0, -1):
            depth += (text[place] == ")") - (text[place] == "(")
            if depth == 0:
                name = text[:place].strip()
                return (name, text[place + 1:-1].strip()) if name else (text, "")
    return text, ""


def title_of(name: str, units: str) -> str:
    """The text above a column from which :func:`read_text_spectra` has this
    name and these units: ``name (units)``. Without units it is the name, but
    "Fe (20 min) ()" and "300 ()", which it would take for a unit and for a
    number."""
    if not units and _number(name, False) is None and _split_name(name) == (name, ""):
        return name
    return f"{name} ({units})"


def _x_columns(names: list[str]) -> list[tuple[int, str, list[int]]]:
    """Of a file with a column of x for each curve, as text_export writes it:
    the place and the name of each x, and the places of the curves over it (two
    of complex values). [] of other files. The title of an x begins with the
    name of its curve and a colon. (With a space alone "TEY raw, TEY" of
    another program was such a pair, and TEY stood over the values of TEY raw.)"""
    found, place = [], 0
    while place < len(names) - 1:
        curve, count = names[place + 1], 1
        if curve.endswith(".real") and names[place + 2:place + 3] == [f"{curve.removesuffix('.real')}.imag"]:
            curve, count = curve.removesuffix(".real"), 2
        if place == 0 and _is_comment(curve):
            curve = curve.lstrip("#%!/").strip()  # (as the line of names begins with it, it is without)
        if not names[place].startswith(f"{curve}: "):
            return []
        found.append((place, names[place].removeprefix(f"{curve}: "), list(range(place + 1, place + 1 + count))))
        place += 1 + count
    return found if len(found) > 1 and place == len(names) else []


def _column_names(line: str, separator: str | None, width: int, first: int, end: int) -> list[str] | None:
    """A name for each of the columns ``first`` to ``end`` of a table
    ``width`` columns wide, whose others are empty, from the line above the
    numbers."""
    text, whole = line.strip(), line
    for prefix in _COMMENT_PREFIXES:
        if text.startswith(prefix):
            text = whole = text[len(prefix):]
            text = text.strip()
            break
    if not text:
        return None
    tries = []
    if end - first < width:  # the empty columns may be named too
        every = _fields(whole, separator)
        if len(every) == width:
            tries.append(every[first:end])
    if separator is not None:
        tries.append(_fields(text, separator))
    if not tries or len(tries[-1]) == len(text.split(separator)):  # none in quotes
        tries.append(re.split(r"\t|\s{2,}", text))  # names with spaces in them
        tries.append(text.split())
    for names in tries:
        names = [one_line(name) for name in names if name != ""]
        if len(names) == end - first and all(_number(name, False) is None for name in names):
            return names
    return None


class Columns(NamedTuple):
    """How the columns of a file are read, and the numbers in them."""

    separator: str | None
    decimal_comma: bool
    cells: list[list[str]]  # of each line
    blocks: list[_Block]
    said: str = ""  # of a number that the others decided (_cells)
    records: Records = Records([], [], [])  # the file's lines


def _longest(blocks: list[_Block]) -> _Block:
    return max(blocks, key=lambda block: len(block.rows))


def _thousands_beside_tabs(lines: list[str], tabs: _Block, spaces: _Block) -> bool:
    """Whether in the lines with tabs the spaces stand within numbers, and part
    no columns. They part them behind a first number that rises or falls with
    every line, 1 700.5 and 2 701.0. What repeats is the thousands: 1 196.0 and
    1 197.0, and 1 000 and 2 000, as 000 is no number of its own. (Only these
    lines are asked: above them another line of numbers can stand.)"""
    by_line = dict(zip(spaces.lines, spaces.rows))
    if spaces.columns == tabs.columns or not all(number in by_line for number in tabs.lines):
        return False
    first = [by_line[number][0] for number in tabs.lines]
    if [row[0] for row in tabs.rows] == first:
        return True  # not in the first cell
    return any(_SPACE_INSIDE.search(lines[number]) for number in tabs.lines) or not _one_way(first)


def _runs_one_way(block: _Block) -> bool:
    return _one_way([row[0] for row in block.rows])


def _one_way(values: list[float]) -> bool:
    steps = np.diff(values)
    return bool(np.all(steps > 0) or np.all(steps < 0))


def _one_or_two(lines: list[str], one: Columns, two: Columns) -> Columns:
    """Lines like 0,95 as ``one`` number with a decimal comma or as ``two``
    with a comma between them. Two, when a line of names has two or the first
    ones run one way, as an x does. One, when the first ones are all the same,
    as no x is, or a second one is 02 (1,02), which is no number of its own.
    What is read so, or by nothing of this, as two, is said."""
    block = _longest(two.blocks)
    above = [line for line in lines[:block.start] if line.strip()]
    if _runs_one_way(block) or above and len(_fields(above[-1], ",")) == 2:
        return two
    first = lines[block.start].strip()
    if np.ptp([row[0] for row in block.rows]) == 0 or any(re.match(r"0\d", two.cells[line][1]) for line in block.lines):
        return one._replace(said=one.said or f"{first} was read as one number, not two")
    return two._replace(said=two.said or f"{first} was read as two numbers, not one with a decimal comma")


def find_columns(lines: list[str], texts: bool = False, most: int | None = None) -> Columns | None:
    """The separator, and with it a decimal comma or not. None: no two rows of
    numbers. ``texts``: columns of text may stand beside the numbers (a table
    of which the user says what is what, :mod:`pyathina.table_import`).
    ``most``: only as many lines are looked at. In this order:

    1. For each separator, what the numbers with thousands apart are: 1 600 is
       one, and 1.600 as its column says (_cells).
    2. The one that reads the most rows, then the one that gives the most
       columns, then the first, as they stand in _SEPARATOR_NAMES.
    3. Where two of them read the same lines, and what is a separator to one is
       a sign within a number to the other, the numbers tell: 120 137 beside a
       tab (_thousands_beside_tabs), and 0,95 (_one_or_two). Beside texts,
       1,5 ok 2,7 is two numbers with a decimal comma, not 1 and 7."""
    best = (0, 0)
    chosen: Columns | None = None
    records = whole_records(lines)
    lines = records.lines[:most]  # (not cut within a row)
    for separator in _SEPARATOR_NAMES:
        cells, said = _cells(lines, separator, texts)
        commas = any("," in cell for row in cells for cell in row)
        for decimal_comma in (False, True) if commas else (False,):
            blocks = _blocks(lines, cells, decimal_comma)
            if not blocks:
                continue
            longest = _longest(blocks)
            columns = longest.columns if not texts else int((~np.isnan(longest.rows)).any(axis=0).sum())
            score = (len(longest.rows), columns)
            read = Columns(separator, decimal_comma, cells, blocks, said, records._replace(lines=lines))
            if separator is None and chosen:
                if score[0] == best[0] and chosen.separator == "," and (longest.columns, best[1]) == (1, 2):
                    chosen = _one_or_two(lines, read, chosen)
                elif texts and decimal_comma and score == best and columns > 1 and chosen.separator == ",":
                    chosen = read
                if chosen.separator == "\t" and best[1] > 1 and _thousands_beside_tabs(
                    lines, _longest(chosen.blocks), longest
                ):
                    continue
            if score > best:
                best = score
                chosen = read
    return chosen


def _read_text(path: Path) -> str:
    """A text file's text. ValueError when it cannot be read or is no text."""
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
    return text


def read_lines(path: Path) -> list[str]:
    """The lines of a text file. ValueError when it cannot be read or is no
    text."""
    return _read_text(path).splitlines()


# The first line of athina's own export (text_export writes it).
_OWN_EXPORT = "# pyathina_text_export:"


def own_export(path: str | Path) -> TextSpectra | None:
    """The spectra of a file that text_export wrote, as they were written: the
    numbers have decimal points and no thousands apart, and the header says
    what of "name (units)" are units. None for any other file, and for one that
    was changed since (a spreadsheet's decimal commas)."""
    return _own_export(_read_text(Path(path)))


def _own_export(text: str) -> TextSpectra | None:
    if not text.startswith(_OWN_EXPORT):
        return None
    # (Not splitlines: a name or a note can hold signs that part lines there.)
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    head: dict[str, object] = {}
    start = 0
    while start < len(lines) and lines[start].startswith("# "):
        key, _colon, value = lines[start][2:].partition(": ")
        if "\t" in key:
            break  # (the names: "# shots" and "Fe: 5")
        try:
            head[key] = json.loads(value)
        except ValueError:
            break  # (no line of the header: an axis "# shots" begins the names)
        start += 1
    axis, metadata = head.get("axis_attrs"), head.get("metadata")
    if start == len(lines) or not isinstance(axis, dict) or not isinstance(metadata, dict):
        return None
    count = 3 if head.get("values") == "complex" else 2
    x_name = str(axis.get("long_name", head.get("dimension", "x")))
    x_units, units = (str(attrs.get("units", "")).strip() for attrs in (axis, metadata))
    names = _own_names(lines[start], count, (x_name, x_units), units)
    if names is None:
        return None
    first = start + 1
    if names[0] != (x_name, x_units) and all(map(_is_numeric, lines[start].split("\t"))):
        # The line of names was taken out (for a program that reads none):
        # this is the first point, and was taken for the names.
        first = start
        labels = ["y"] if count == 2 else [f"y{index}" for index in range(1, count)]
        names = [(x_name, x_units), *((label, units) for label in labels)]
    rows, cells = [], []
    for number in range(first, len(lines)):
        if not lines[number].strip():
            continue
        try:
            row = [float(cell) for cell in lines[number].split("\t")]
        except ValueError:
            row = []
        if len(row) == count:
            rows.append(row)
            cells.append(lines[number].split("\t"))
        elif number < len(lines) - 1:
            return None
        # (else the file was cut off within its last line: last_line_open)
    if len(rows) < 2:
        return None
    table = np.asarray(rows, dtype=np.float64)
    points = np.isfinite(table[:, 0])  # rows without an x are no points
    cells = [row for row, point in zip(cells, points) if point]
    table = table[points]
    if len(table) < 2:
        return None
    return TextSpectra(
        x=table[:, 0],
        x_name=names[0][0],
        x_units=names[0][1],
        columns=[
            (name, unit, _exact([row[index] for row in cells], table[:, index]))
            for index, (name, unit) in enumerate(names[1:], 1)
        ],
        header=lines[:first][-40:],
        separator=_SEPARATOR_NAMES["\t"],
        last_line_open=bool(lines[-1].strip()),
    )


def _exact(cells: list[str], values: np.ndarray) -> np.ndarray:
    """``values``, or the whole numbers of ``cells`` where a float does not
    hold all of them (beyond 2⁵³: counts of 64 bits)."""
    if not np.any(np.abs(values) >= 2.0**53) or not all(re.fullmatch(r"\s*[+-]?\d+\s*", cell) for cell in cells):
        return values
    whole = [int(cell) for cell in cells]
    for kind in (np.int64, np.uint64):
        if np.iinfo(kind).min <= min(whole) and max(whole) <= np.iinfo(kind).max:
            return np.array(whole, dtype=kind)
    return values


def _own_names(line: str, count: int, x: tuple[str, str], units: str) -> list[tuple[str, str]] | None:
    """The (name, units) of the columns of an export, from the line above its
    numbers and the units that its header gives. None: not as many names."""
    ending = f" ({units})" if units else ""
    label = f"{x[0]} ({x[1]})" if x[1] else x[0]
    for label, ending in ((label, ending), (x[0], "")):  # (or written without the units)
        if not line.startswith(f"{label}\t"):
            continue
        cells = line[len(label) + 1 :].split("\t")
        each, more = divmod(len(cells), count - 1)  # (a name may hold a tab)
        if each and not more:  # (each is 0 where a column of two was taken out)
            labels = ["\t".join(cells[at : at + each]) for at in range(0, len(cells), each)]
            if all(one.endswith(ending) for one in labels) and (ending or not (units and any(_split_name(one)[1] for one in labels))):
                return [x, *((one.removesuffix(ending), units) for one in labels)]
    cells = line.split("\t")  # names changed by hand
    return [_split_name(cell) for cell in cells] if len(cells) == count else None


def read_text_spectra(path: str | Path) -> TextSpectra:
    """The spectra of a text file (see the module). ValueError when it holds
    no two rows of numbers."""
    path = Path(path)
    text = _read_text(path)
    own = _own_export(text)
    if own is not None:
        return own
    found = find_columns(text.splitlines())
    if found is None:
        raise ValueError(
            f"{path.name} holds no spectrum: no two lines of numbers in columns."
        )
    separator, decimal_comma, _cells_read, blocks, said, records = found
    lines = records.lines
    block = max(blocks, key=lambda candidate: len(candidate.rows))
    table = np.asarray(block.rows, dtype=np.float64)
    # Without the columns that hold no value: a last one, of a separator at
    # the end of every line, and first ones, of a sheet whose column A is
    # empty. (Such a first one was taken for x: no spectrum.)
    # (One of "nan" has no empty cells: it is a curve without values.)
    filled = np.flatnonzero(~np.isnan(table).all(axis=0))
    first, end = int(filled[0]), table.shape[1]
    while end > filled[-1] + 1 and not any(_unquoted(_cells_read[line][end - 1]) for line in block.lines):
        end -= 1
    header = [line.rstrip() for line in lines[: block.start] if line.strip()]
    count = end - first
    names = None
    left_out, top = _left_out(lines, _cells_read, block, blocks)
    above = [line.rstrip() for line in lines[:top] if line.strip()]
    if above:
        names = _column_names(above[-1], separator, table.shape[1], first, end)
    table = table[:, first:end]
    written = [_cells_read[line][first:end] for line in block.lines]
    own_x = []
    if count == 1:
        # Over the point numbers a row without a value is a point, too.
        of_rows = dict(zip(block.lines, table[:, 0]))
        table = np.array([
            [of_rows.get(number, np.nan)]
            for number, row in enumerate(_cells_read[: block.lines[-1] + 1]) if number >= block.lines[0]
            and (number in of_rows or len(row) == block.columns and is_row(row) and not any(map(_unquoted, row)))
        ])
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
            (name, units, _exact([row[index] for row in written], table[:, index]))
            for index, (name, units) in enumerate(labels, 1)
        ]
        x_is_index = False
        if over := _x_columns([name for name, _units in split or ()]):
            columns = []
            for at, label, curves in over:
                points = np.flatnonzero(np.isfinite(table[:, at]))  # (the shorter ones end with empty cells)
                for index in curves if points.size else ():
                    own_x.append((label, split[at][1], table[points, at]))
                    columns.append((*split[index], _exact([written[point][index] for point in points], table[points, index])))
            x_name, x_units, x = own_x[0]
    # Rows without an x are no points of a spectrum.
    last = next(number for number in reversed(range(len(lines))) if lines[number].strip())
    first = _fields(plain_signs(lines[last]), separator)[0]
    last_line_open = not text.endswith(("\n", "\r")) and (
        _number(first, decimal_comma) is not None or bool(number_forms(_unquoted(first)))
    )
    if last_line_open and last in left_out:
        left_out.remove(last)  # (that it is cut off is said already)
    keep = np.isfinite(x)
    if not keep.all():
        x = x[keep]
        columns = [(name, units, values[keep]) for name, units, values in columns]
    if x.size < 2 and not own_x:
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
        last_line_open=last_line_open,
        said=said,
        left_out=[number + 1 for number in left_out],
        quotes_said=records.said(block.start),
        own_x=own_x,
    )


def _dataset_names(stem: str, columns: list[str]) -> list[str]:
    """What the datasets of a file's columns are called: ``<file>_<column>``,
    the column's name in letters, digits and "_". Where two would be the same,
    with the sign at its end (µ+ and µ−), or else as the file has it (C-O and
    C=O)."""
    if len(columns) == 1:
        return [stem]
    plain = [re.sub(r"\W+", "_", plain_digits(column)).strip("_") for column in columns]
    names = []
    for column, name in zip(columns, plain):
        if plain.count(name) > 1:
            sign = _SIGNS.get(column.rstrip(" )]")[-1:])
            name = f"{name}_{sign}".strip("_") if sign else column
        names.append(f"{stem}_{name or 'y'}")
    return names


def load_text_spectra(path: str | Path) -> list[xr.DataArray]:
    """The spectra of a text file as 1D datasets (dimension ``x``), one per
    column after the first, named ``<file>`` (one) or ``<file>_<column>``;
    each keeps where it came from (``text_spectrum`` in its attributes)."""
    path = Path(path)
    spectra = read_text_spectra(path)
    names = [name for name, _units, _values in spectra.columns]
    arrays = []
    places = spectra.own_x or [(spectra.x_name, spectra.x_units, spectra.x)] * len(names)
    for (name, units, values), (x_name, x_units, x), dataset_name in zip(
        spectra.columns, places, _dataset_names(path.stem, names)
    ):
        record = {
            "file": str(path.resolve()),
            "column": name,
            "x_column": x_name,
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
        notes = [*filter(None, [spectra.said]), *spectra.quotes_said]
        if spectra.left_out:
            which = ", ".join(map(str, spectra.left_out[:3])) + ("…" if len(spectra.left_out) > 3 else "")
            notes.append(f"{len(spectra.left_out)} line(s) with numbers left out (line {which})")
        if spectra.last_line_open:
            notes.append("the last line has no end, it may be cut off")
        if notes:
            attrs[IMPORT_NOTE_KEY] = f"{path.name}: {'; '.join(notes)}"
        arrays.append(
            xr.DataArray(
                values if values.dtype.kind in "iu" else np.asarray(values, dtype=np.float64),
                dims=("x",),
                coords={
                    "x": xr.DataArray(
                        np.asarray(x, dtype=np.float64),
                        dims=("x",),
                        attrs={"long_name": x_name, "units": x_units},
                    )
                },
                attrs=attrs,
                name=dataset_name,
            )
        )
    return arrays


def part_with_column(record) -> str:
    """What Load(file, part) reads the column of a spectrum's ``record`` by:
    the end of its dataset's name, "_I0", which fits the next file of the same
    kind too; the whole name where others end so. "" of the only column."""
    stem, columns = Path(str(record.get("file") or "")).stem, list(record.get("columns") or ())[1:]  # (after x)
    if len(columns) < 2 or record.get("column") not in columns:
        return ""
    names = _dataset_names(stem, columns)
    name = names[columns.index(record["column"])]
    end = name.removeprefix(stem)
    return end if sum(one.casefold().endswith(end.casefold()) for one in names) == 1 else name


def file_of_spectrum(attrs) -> str:
    """The file a 1D dataset was read from: a text file, or a NeXus file; ""
    of a profile measured in athina."""
    record = attrs.get(TEXT_SPECTRUM_KEY)
    if isinstance(record, dict):
        return str(record.get("file") or "")
    return str(attrs.get("source_filepath") or "") if attrs.get("h5_dataset_path") else ""


def is_elmitec_dat(path: str | Path) -> bool:
    """Whether a ``.dat`` file is an Elmitec/UView image (its header starts
    with UKSOFT2001), not a text spectrum."""
    try:
        with Path(path).open("rb") as handle:
            return head_is_elmitec(handle.read(10))
    except OSError:
        return True  # let the image reader say what is wrong


def head_is_elmitec(head: bytes) -> bool:
    """The same of the first bytes of a file."""
    return head.startswith(b"UKSOFT2001")
