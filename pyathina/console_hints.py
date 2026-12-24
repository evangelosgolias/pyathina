"""What the command being typed on the console's command line takes and does:
``(title, text)`` for the text before the cursor, such as ``Smooth(w, size=3,
method="gaussian")`` and a sentence, or None without a command that is known.
Nothing is run for it and no data are copied.
"""

from __future__ import annotations

import builtins
import functools
import inspect
import re
import types

import numpy as np

from pyathina import console_help, console_suggestions, folder_commands
from pyathina.console_suggestions import stand_in

_WORD = re.compile(r"[^\W\d][\w.]*$")
_MAGIC = re.compile(r"\s*(?:[^\W\d]\w*\s*=\s*)?(%{1,2})([^\W\d]\w*)")
_SHELL = re.compile(r"\s*(?:[^\W\d]\w*\s*=\s*)?!")
Hint = tuple[str, str]
_NEEDS_IPYTHON = (
    "! and % commands", "They need IPython in the console, which is not installed here (the manual, Python scripting, tells how)."
)


# ------------------------------------------------------------------- Python
def python(console, before: str, *, magic=None) -> Hint | None:
    """In the Python mode. ``magic(name, is_cell)``: the text of a % command of
    IPython, or None."""
    line = before.rpartition("\n")[2]
    if magic is None and (_SHELL.match(line) or _MAGIC.match(line)):
        return _NEEDS_IPYTHON
    if _SHELL.match(line):
        return "! command", "A command of the shell, such as !ls or !mkdir raw. files = !ls keeps what it prints; Cancel ends one that takes long; one that deletes files asks first."
    found = _MAGIC.match(line)
    if found is not None:
        text = magic(found[2], found[1] == "%%")
        return _magic_hint(found[1] + found[2], text) if text else None
    line = console_suggestions.last_of(line)  # cd raw; rm w
    # (As it will go on: "cp - " is a subtraction, "cp w1 " is not.)
    command = line.strip() if line.strip() in folder_commands.COMMANDS and not console.is_taken(line.strip()) else (
        folder_commands.command_in(f"{line}x", console.is_taken)
    )
    if command is not None:
        syntax, text = folder_commands.COMMANDS[command.split()[0]]
        return syntax, text if magic is not None else text.partition(" On the disk:")[0]
    word = _WORD.search(before)
    call = open_call(before)
    for name in (word[0] if word is not None else None, call):
        macro = console.macro_named(name) if name and not dict.__contains__(console.locals, name) else None
        if macro is not None and console.find_wave(name) is None:
            return macro.call, _sentence(macro.text or "a macro of yours")
    named = _thing(console, word[0]) if word is not None and not before[: word.start()].endswith(".") else None
    if named is not None and callable(named):
        return _of(console, word[0], named)
    thing = _thing(console, call) if call else None
    if thing is not None and callable(thing):
        return _of(console, call, thing)
    return wave(console, word[0]) if word is not None else None


def open_call(text: str) -> str | None:
    """The name before the innermost parenthesis that is still open: ``Smooth``
    in ``y = Smooth(w1[0], (3``."""
    opened, quote, skip, place = [], "", 0, 0
    while place < len(text):
        char = text[place]
        if quote:
            if char == "\\":
                place += 1
            elif text.startswith(quote, place):
                place += len(quote) - 1
                quote = ""
        elif char in "'\"":
            quote = char * 3 if text.startswith(char * 3, place) else char
            place += len(quote) - 1
        elif char == "#":
            skip = text.find("\n", place)
            if skip < 0:
                return None  # in a comment
            place = skip
        elif char in "([{":
            opened.append(place)
        elif char in ")]}" and opened:
            opened.pop()
        place += 1
    for place in reversed(opened):
        name = _WORD.search(text[:place]) if text[place] == "(" else None
        if name is not None and not text[: name.start()].endswith("."):
            return name[0]
    return None


def _thing(console, dotted: str):
    """What a dotted name means. Of modules, classes and waves; the properties
    of other things are not asked, since they may do anything."""
    first, *rest = dotted.split(".")
    if not first:
        return None
    if dict.__contains__(console.locals, first):
        thing = dict.get(console.locals, first)
    else:
        thing = stand_in(console, first)
        if thing is None:
            thing = getattr(builtins, first, None)
    for name in rest:
        if thing is None or not name:
            return None
        if _is_wave(thing) and hasattr(np.ndarray, name):
            thing = getattr(np.ndarray, name)
            continue
        try:
            if isinstance(thing, (types.ModuleType, type)) or _is_wave(thing):
                thing = getattr(thing, name, None)
            else:
                thing = inspect.getattr_static(thing, name, None)
        except Exception:  # a module that is loaded when asked, and cannot be
            return None
    return thing


def _is_wave(thing) -> bool:
    from pyathina.wave_console import Wave

    return isinstance(thing, Wave)


def _of(console, name: str, thing) -> Hint | None:
    entry = _guide("python").get(name.casefold())
    if entry is not None and "." not in name and dict.get(console.locals, name) is thing:
        same = re.match(r"the same as (\w+)", entry.text, re.IGNORECASE)  # cd, ls, pwd
        meant = _guide("python").get(same[1].casefold(), entry) if same else entry
        return entry.syntax, _sentence(meant.text)
    return _documented(name, thing)


def _documented(name: str, thing) -> Hint | None:
    """From its signature and its documentation, whose first line often is the
    signature (numpy's own functions have no other)."""
    try:
        paragraphs = re.split(r"\n\s*\n", (inspect.getdoc(thing) or "").strip())
    except Exception:
        return None
    short = name.rpartition(".")[2]
    written = re.match(rf"(?:\w+\.)*{re.escape(short)}\((.*)", paragraphs[0], re.DOTALL)
    arguments = ""
    if written is not None:
        arguments = "(" + " ".join(written[1].split())
        paragraphs = paragraphs[1:]
    else:
        arguments = _arguments(thing)
    text = " ".join((paragraphs[0] if paragraphs else "").split())
    return f"{name}{arguments}", _sentence(re.sub(r"``?|:\w+:`~?", "", text).replace("`", ""))


def _arguments(thing) -> str:
    """Without the types, which make it long."""
    try:
        signature = inspect.signature(thing)
    except (TypeError, ValueError):
        return "(…)"
    empty = inspect.Parameter.empty
    parameters = [one.replace(annotation=empty) for name, one in signature.parameters.items() if name != "self"]
    return str(signature.replace(parameters=parameters, return_annotation=inspect.Signature.empty))


def _magic_hint(name: str, text: str) -> Hint:
    """IPython writes what a % command does and how it is typed, in either
    order, the latter on lines of its own (after "::"), in ``%%time`` as
    ``%time``."""
    marks, short = re.match(r"(%+)(.*)", name).groups()
    typed = name
    for percents in (marks, "%{1,2}"):  # (%%timeit has a line of its own)
        found = re.search(rf"^([ \t]*)(['`\"]?){percents}{re.escape(short)}(?!\w)([^\n]*(?:\n\1[ \t]+\S[^\n]*)*)", text, re.MULTILINE)
        if found is not None:
            typed = name + (found[3].partition(found[2])[0] if found[2] else found[3])
            break
    said = (part.strip() for part in re.split(r"\n\s*\n", text))
    first = next((part for part in said if re.match(r"\w", part) and not re.match(r"Usage\b", part)), "")
    return " ".join(typed.split()), _sentence(first.replace("::", ":").replace("`", ""))


def wave(console, name: str) -> Hint | None:
    """A dataset, by its name: its size, type and axes."""
    if "." in name or dict.__contains__(console.locals, name):
        return None
    item = console.find_wave(name)
    if item is None:
        return None
    data = item.full_stack.data_array if item.full_stack is not None else item.profile
    axes = []
    for dim, size in zip(data.dims, data.shape):
        axis = data.coords[dim] if dim in data.coords else None
        text = f"{dim} {size}"
        if axis is not None and size and np.issubdtype(axis.dtype, np.number):
            unit = str(axis.attrs.get("units", "") or "")
            text += f" ({float(axis[0]):.6g} … {float(axis[-1]):.6g}{' ' + unit if unit else ''})"
        axes.append(text)
    kind = "Dataset" if item.name == name else f"Dataset {item.name}"
    return f"{name}  {' × '.join(str(size) for size in data.shape)}  {data.dtype}", f"{kind}: {', '.join(axes)}."


# --------------------------------------------------------------------- Igor
def igor(console, before: str) -> Hint | None:
    """On Igor's command line: the function whose parenthesis is open, else the
    operation the command begins with, else the function or wave just typed."""
    command = _last_command(before)
    known = _guide("igor")
    word, call = _WORD.search(command), open_call(command)
    if word is not None and command[: word.start()].endswith("/"):
        word = None  # a flag
    first = re.match(r"\s*([A-Za-z]\w*)", command)
    assigned = re.match(r"\s*\w+\s*(?:\[.*\]|\(.*\))*\s*[-+*/^]?=", command)
    for name in (
        word[0] if word else None,  # Print WaveMax: the function just typed
        call,
        first[1] if first and not assigned else None,
    ):
        entry = known.get(name.casefold()) if name else None
        if entry is not None:
            return entry.syntax, _sentence(entry.text)
    return wave(console, word[0]) if word else None


def _last_command(line: str) -> str:
    """What stands after the last ; that is not in quotes."""
    quote, start = "", 0
    for place, char in enumerate(line):
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == ";":
            start = place + 1
    return line[start:]


@functools.cache
def _guide(mode: str) -> dict[str, console_help.Entry]:
    """The guide's commands by name (the first of a name)."""
    entries: dict[str, console_help.Entry] = {}
    for entry in console_help.entries(mode):
        for name in re.split(r"[,/\s]+", entry.name):
            entries.setdefault(name.casefold(), entry)
    return entries


def _sentence(text: str) -> str:
    text = " ".join(str(text).split())
    # (getPlane, n×n and x/y/z are written so)
    return text[:1].upper() + text[1:] if re.match(r"[a-z]+(?![\w×/])", text) else text
