"""What Tab can complete on the console's command line: ``(start, names)`` for
the text before the cursor, where ``start`` is the place of the word that was
begun. Nothing is run or changed for it, and no data are copied: a dataset's
own names (``w1.me``) are those of a wave of one point like it.
"""

from __future__ import annotations

import builtins
import functools
import keyword
import os
import re
import sys
from contextlib import suppress

import numpy as np
import xarray as xr

WINDOWS = sys.platform == "win32"
_WORD = re.compile(r"[^\W\d][\w.]*$")
# A name of data in quotes: W("raw/w, cd("ra
_DATA = re.compile(r"\b(W|cd|SetDataFolder)\(\s*([\"'])([^\"']*)$")
_IGOR_FOLDER = re.compile(r"(?:^|;)\s*(?:cd|SetDataFolder)\s+([^;]*)$", re.IGNORECASE)
_IGOR_PATH = re.compile(r"(?:root)?(?::(?:'[^']*'|[^:;,()\[\]\s'\"]*))+$", re.IGNORECASE)
_SIMPLE = re.compile(r"[A-Za-z_]\w*\Z")


def begun_with(typed: str, names, *, any_case: bool = False) -> list[str]:
    """Of ``names`` those that go on from ``typed``: as it is written, or, when
    there are none, in any case (waves are found so). ``any_case``: both, as
    Igor reads names. (A liberal name's quote is no part of it.)"""
    names = list(dict.fromkeys(names))
    exact = [name for name in names if name.startswith(typed)]
    if exact and not any_case:
        return exact
    return [name for name in names if name.lstrip("'").casefold().startswith(typed.casefold())]


# ----------------------------------------------------------------- the data
def wave_names(console) -> list[str]:
    """The datasets of the current data folder, as they are called in Python."""
    return [name for name in console.short_names(console.experiment.current_folder_id).values() if name]


def stand_in(console, name: str):
    """A wave of one point in place of the dataset ``name``, with its axes; None
    for another name. (The wave itself is a copy of the data, of a gigabyte
    perhaps.)"""
    from pyathina.wave_console import Wave

    item = console.find_wave(name)
    if item is None:
        return None
    data = item.full_stack.data_array if item.full_stack is not None else item.profile
    return Wave(xr.DataArray(np.zeros((1,) * data.ndim), dims=data.dims, attrs=dict(data.attrs)), name=item.name)


def data_path(console, before: str) -> tuple[int, list[str]] | None:
    """In the quotes of ``W("…`` and ``cd("…``: datasets and data folders by
    their path. None elsewhere."""
    found = _DATA.search(before)
    if found is None:
        return None
    return _in_folder(console, before, found[3], waves=found[1] == "W")


def _in_folder(console, before: str, path: str, *, waves: bool, quote: str = "") -> tuple[int, list[str]]:
    cut = max(path.rfind("/"), path.rfind(":")) + 1
    folder, typed = path[:cut], path[cut:]
    mark = ":" if ":" in folder or quote else "/"
    try:
        there = console.resolve_folder(folder.replace("'", "") if quote else folder or ".")
    except KeyError:
        return len(before), []
    names = [f"{_quoted(child.name, quote)}{mark}" for child in console.experiment.folders(there.folder_id)]
    if waves:
        names += [_quoted(item.name, quote) for item in console.experiment.items(there.folder_id)]
    return len(before) - len(typed), begun_with(typed, names, any_case=bool(quote))


def _quoted(name: str, quote: str) -> str:
    """Igor's liberal names stand in single quotes."""
    return name if not quote or _SIMPLE.match(name) else f"{quote}{name}{quote}"


# ----------------------------------------------------------- after ! : a shell
def shell(line: str) -> tuple[int, list[str]] | None:
    """After ``!``: programs for the first word, files for the others. None on
    another line."""
    found = re.match(r"\s*(?:[^\W\d]\w*\s*=\s*)?!+", line)
    if found is None:
        return None
    words = line[found.end() :]
    if WINDOWS:
        typed = words[words.rindex('"') :] if words.count('"') % 2 else re.search(r'[^\s"|&<>]*$', words)[0]
    else:
        typed = re.search(r"(?:\\.|[^\s\\'\"|;&<>])*$", words)[0]
    first = not re.sub(r".*[|;&]", "", words[: len(words) - len(typed)]).strip()
    if first and not re.search(r'[/\\~."]' if WINDOWS else r"[/~.]", typed):
        return len(line) - len(typed), [name for name in _programs(os.environ.get("PATH", "")) if name.startswith(typed)]
    return len(line) - len(typed), files(typed)


def files(typed: str) -> list[str]:
    """The files whose path goes on from ``typed``; folders end with a /."""
    if WINDOWS:
        return _files_on_windows(typed)
    folder, slash, begun = re.sub(r"\\(.)", r"\1", typed).rpartition("/")
    try:
        with os.scandir(os.path.expanduser(folder + slash) or ".") as entries:
            there = sorted((entry.name, entry.is_dir()) for entry in entries if entry.name.startswith(begun))
    except OSError:
        return []
    before = typed[: len(typed) - len(typed.rpartition("/")[2])]
    return [
        before + re.sub(r"([\s'\"\\()&;|<>*?$])", r"\\\1", name) + ("/" if is_folder else "")
        for name, is_folder in there if begun.startswith(".") or not name.startswith(".")
    ]


def _files_on_windows(typed: str) -> list[str]:
    """There a \\ stands between folders, large and small letters are the same,
    and a path with a space goes in quotes, open after a folder to go on."""
    path = typed.lstrip('"')
    begun = re.split(r"[/\\]", path)[-1]
    before = path[: len(path) - len(begun)]
    mark = "/" if "/" in before and "\\" not in before else "\\"
    try:
        with os.scandir(os.path.expanduser(before) or ".") as entries:
            there = sorted((entry.name, entry.is_dir()) for entry in entries)
    except OSError:
        return []
    found = []
    for name, is_folder in there:
        if not name.casefold().startswith(begun.casefold()) or (name.startswith(".") and not begun.startswith(".")):
            continue
        whole = before + name + (mark if is_folder else "")
        if typed.startswith('"') or re.search(r"[\s&()^;,=]", whole):
            whole = f'"{whole}' + ("" if is_folder else '"')
        found.append(whole)
    return found


@functools.lru_cache(maxsize=2)
def _programs(path: str) -> tuple[str, ...]:
    found = set()
    endings = tuple(os.environ.get("PATHEXT", "").casefold().split(";")) if WINDOWS else ("",)  # (.exe, .bat…)
    for folder in filter(None, path.split(os.pathsep)):
        with suppress(OSError):
            found.update(
                entry.name for entry in os.scandir(folder)
                if entry.name.casefold().endswith(endings) and entry.is_file() and os.access(entry.path, os.X_OK)
            )
    return tuple(sorted(found, key=str.casefold))


# ------------------------------------------------------------------- Python
def python(console, before: str) -> tuple[int, list[str]]:
    """The console's Python mode without IPython."""
    inside = data_path(console, before)
    if inside is not None:
        return inside
    found = _WORD.search(before)
    if found is None or before[: found.start()].endswith((".", "'", '"')):
        return len(before), []
    head, dot, last = found[0].rpartition(".")
    if dot:
        names = _names_of(console, head)
    else:
        variables = [name for name in dict.keys(console.locals) if isinstance(name, str)]
        names = [*wave_names(console), *sorted(variables, key=str.casefold), *keyword.kwlist, *dir(builtins)]
    if not last.startswith("_"):
        names = [name for name in names if not name.startswith("_")]
    return len(before) - len(last), begun_with(last, names)


def _names_of(console, dotted: str) -> list[str]:
    first, *rest = dotted.split(".")
    try:
        thing = stand_in(console, first) if not dict.__contains__(console.locals, first) else None
        if thing is None:
            thing = dict.get(console.locals, first, getattr(builtins, first, None))
        for name in rest:
            thing = getattr(thing, name)
        return [] if thing is None else sorted(dir(thing), key=str.casefold)
    except Exception:  # whatever its properties do
        return []


# --------------------------------------------------------------------- Igor
@functools.cache
def _igor_commands() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Igor's operations and functions, as the guide writes them."""
    from pyathina import console_help
    from pyathina.igor_functions import FUNCTIONS
    from pyathina.igor_operations import OPERATIONS

    written = {entry.name.casefold(): entry.name for entry in console_help.entries("igor")}
    operations = [written[name] for name in OPERATIONS if name in written and _SIMPLE.match(written[name])]
    functions = [written.get(name, function.name) for name, function in FUNCTIONS.items()]
    return tuple(sorted(operations, key=str.casefold)), tuple(sorted(functions, key=str.casefold))


def igor(console, before: str) -> tuple[int, list[str]]:
    """Igor's command line: operations at the start of a command, waves,
    functions and variables, liberal names in quotes, paths of data folders."""
    if before.count('"') % 2:  # in a string
        return len(before), []
    names = [item.name for item in console.experiment.items(console.experiment.current_folder_id)]
    if before.count("'") % 2:
        typed = before[before.rfind("'") + 1 :]
        return len(before) - len(typed), begun_with(typed, [f"{name}'" for name in names], any_case=True)
    folder = _IGOR_FOLDER.search(before)
    if folder is not None:
        return _in_folder(console, before, folder[1], waves=False, quote="'")
    path = _IGOR_PATH.search(before)
    if path is not None:
        return _in_folder(console, before, path[0], waves=True, quote="'")
    found = _WORD.search(before)
    if found is None or "." in found[0] or before[: found.start()].endswith(("/", "%", "#")):
        return len(before), []  # (nothing for flags)
    typed = found[0]
    operations, functions = _igor_commands()
    variables = [
        name for name, value in dict.items(console.locals)
        if isinstance(name, str) and _SIMPLE.match(name) and isinstance(value, (int, float, complex, str))
        and not name.startswith("__")
    ]
    first = not before[: found.start()].rpartition(";")[2].strip()
    return found.start(), begun_with(
        typed, [*(_quoted(name, "'") for name in names), *variables, *(operations if first else ()), *functions],
        any_case=True,
    )
