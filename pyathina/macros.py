"""Macros: the user's own Python functions as commands of athina.

They live in one file of the user's, ``macros.py`` beside athina's settings
(:func:`macros_path`), and never in an experiment: an experiment that somebody
else made cannot bring code along. Every function in the file is a macro,
except those whose name begins with ``_``.

The menu needs only their names, which are read without running anything
(:func:`macros_in`): the file runs when the first macro is asked for, and a
mistake in it cannot keep athina from starting. The arguments of a function
make the window that asks for them (:func:`arguments_of`), and a function that
takes a file or a dataset can be run for many (:func:`run`, once for each).

Nothing here needs Qt; the menu and the windows are in
:mod:`pyathina.app_macros` and :mod:`pyathina.macro_windows`.
"""

from __future__ import annotations

import ast
import builtins
import enum
import math
import inspect
import os
import re
import reprlib
import sys
import types
import typing
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path, PurePath

import numpy as np
import xarray as xr

from pyathina.console_steps import Stopped
from pyathina.drift import METHODS as DRIFT_METHODS, DriftTooLarge
from pyathina.file_checks import is_file
from pyathina.file_formats import IMPORTABLE_SUFFIXES
from pyathina.settings import SETTINGS_FILE_ENV

MACROS_FILE_ENV = "PYATHINA_MACROS_FILE"
MODULE = "pyathina_user_macros"  # the file, once it has run, among Python's modules
REQUIRED = inspect.Parameter.empty
# What the file is at first: a word on how it works, and four examples.
FIRST_TEXT = '''"""My macros: every function here is a command in athina, under Window > Scripts.

They know all commands of athina's console (Load, Drift, Average, Smooth, Crop,
Normalise, XMCD, Spectrum, Export ...), np (numpy) and xr (xarray). What a
function returns becomes a dataset; everything else is gone at its end.
"""


def averaged(file, method="Correlation", reference=0):
    """Load a stack, correct its drift and keep only the average.

    file: one stack; choose several files, and each is done.
    method: how the drift is measured.
    reference: the layer the others are moved onto.
    """
    stack = Load(file)
    moved = Drift(stack, method, reference)
    return Average(moved)


def spectrum_of_region(stack, x=0, y=0, width=20, height=20):
    """The mean of a rectangle in every layer, as a curve.

    x: its left edge in pixels.
    y: its top edge in pixels.
    """
    return Spectrum(stack, x, y, width, height)


def xmcd_from_files(plus_file, minus_file, flat=None, x=0, y=0, width=0, height=0):
    """XMCD of raw stacks from files, pair by pair.

    plus_file: the stacks of one polarisation.
    minus_file: those of the other, as many and in the same order.
    flat: the flat field, a dataset of the experiment; it may stay empty.
    x: with y, width and height a place without magnetic signal, in pixels: there
        both are made equally bright. Without width and height they stay as they are.
    """
    return xmcd_of_stacks(Load(plus_file), Load(minus_file), flat, x, y, width, height)


def xmcd_of_stacks(plus, minus, flat=None, x=0, y=0, width=0, height=0):
    """XMCD of two raw stacks: flat field, drift, average, one laid onto the other.

    flat: the flat field, a dataset of the experiment; it may stay empty.
    x: with y, width and height a place without magnetic signal, in pixels: there
        both are made equally bright. Without width and height they stay as they are.
    """
    if flat is not None:  # before the drift: the detector does not move with the sample
        plus, minus = Normalise(plus, flat), Normalise(minus, flat)
    plus, minus = Average(Drift(plus)), Average(Drift(minus))
    minus = Drift(minus, reference=plus)  # the sample has drifted in between
    factor = 1.0
    if width and height:
        factor = mean(Crop(plus, x, y, width, height)) / mean(Crop(minus, x, y, width, height))
    print(f"mean of plus / minus: {mean(plus) / mean(minus):.4f}; minus taken times {factor:.4f}")
    return XMCD(plus, minus, factor)
'''
NEW_MACRO = '''

def {name}(file, reference=0):
    """What it does, in a line: the window shows it."""
    stack = Load(file)
    moved = Drift(stack, reference=reference)
    return Average(moved)
'''
# An argument is what its name says, where nothing else does.
_FILE_WORDS = frozenset({"file", "filename", "filepath", "path"})
_FILES_WORDS = frozenset({"files", "filenames", "filepaths", "paths"})
_FOLDER_WORDS = frozenset({"folder", "directory", "dir"})
REGION = ("x", "y", "width", "height")  # a rectangle in pixels, as Crop takes it
WHOLE_MOST = 2_000_000_000  # that the box for a whole number holds
# An argument whose default is one of these offers them all.
_KNOWN_CHOICES = (tuple(DRIFT_METHODS), ("gaussian", "average", "median", "bilateral", "unsharp"))


def macros_path() -> Path:
    """The user's file; with settings of a test's own, beside those."""
    override = os.environ.get(MACROS_FILE_ENV)
    if override:
        return Path(override)
    settings_file = os.environ.get(SETTINGS_FILE_ENV)
    if settings_file:
        return Path(settings_file).parent / "macros.py"
    from PyQt6.QtCore import QStandardPaths

    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(base or Path.home()) / "pyathina" / "macros.py"


# -------------------------------------------------------------- the file
class MacroError(Exception):
    """Why a macro cannot run, or did not: ``line`` of the file, if known."""

    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.line = line

    def _render_traceback_(self) -> list[str]:  # IPython's name
        return [str(self)]


@dataclass(frozen=True)
class Macro:
    """A function of the file, as it is written there."""

    name: str
    line: int  # of its "def", from 1
    text: str  # what it does: the first paragraph of its documentation
    call: str  # what it takes: "averaged(file, method='Phase', reference=0)"
    source: str
    last_line: int = 0


def names_of_functions(text: str) -> set[str]:
    """The functions of the file, also while it is no Python."""
    return set(re.findall(r"^(?:async\s+)?def\s+(\w+)", text, re.M))


def macros_in(text: str) -> list[Macro]:
    """The macros of a file, without running it. MacroError when it is not
    Python."""
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        raise MacroError(str(error.msg or "not Python"), error.lineno) from None
    except ValueError as error:  # a NUL character
        raise MacroError(str(error)) from None
    found: dict[str, Macro] = {}
    lines = _lines(text)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            start = min([node.lineno, *(one.lineno for one in node.decorator_list)])
            # (Written twice, the last one counts, as in Python.)
            found.pop(node.name, None)
            found[node.name] = Macro(
                node.name, node.lineno, first_paragraph(ast.get_docstring(node) or ""),
                f"{node.name}({_without_types(node.args)})",
                "".join(lines[start - 1 : node.end_lineno]).rstrip() + "\n", node.end_lineno,
            )
    return list(found.values())


def what_it_uses(text: str, name: str) -> str:
    """The text of a macro with that of all it uses of the file, also through
    others: helpers, values and imports, in their order. For the history: its
    own lines alone did not say what was done (a dark value, a factor)."""
    lines = _lines(text)
    parts = ast.parse(text).body
    makes = [_names_made(part) for part in parts]
    wanted, todo = set(), [name]
    while todo:
        one = todo.pop()
        if one in wanted:
            continue
        wanted.add(one)
        for part, made in zip(parts, makes):
            if one in made:
                todo += [node.id for node in ast.walk(part) if isinstance(node, ast.Name)]
    found = []
    for part, made in zip(parts, makes):
        if wanted & made or "*" in made:
            start = min([part.lineno, *(one.lineno for one in getattr(part, "decorator_list", ()))])
            found.append("".join(lines[start - 1 : part.end_lineno]).rstrip())
    return "\n\n".join(found) + "\n"


def _lines(text: str) -> list[str]:
    """The lines as Python counts them. (str.splitlines also ends one at a
    form feed, which some editors put between the parts of a file: the
    history got lines of another function.)"""
    return re.findall(r"[^\n]*\n|[^\n]+$", text)


def _names_made(part: ast.stmt) -> set[str]:
    """The names a statement of the file gives something to, or may change:
    SETTINGS["dark"] = 104, FACTORS.append(2), prepare(SETTINGS). "*" for
    ``from module import *``, which can be any."""
    if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {part.name}
    if isinstance(part, (ast.Import, ast.ImportFrom)):
        return {(one.asname or one.name).split(".")[0] for one in part.names}
    if isinstance(part, (ast.Assign, ast.AnnAssign)):
        targets = part.targets if isinstance(part, ast.Assign) else [part.target]
        called = any(isinstance(node, ast.Call) for node in ast.walk(part))
        if not called:  # B = A * 2 changes nothing of A
            return {node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)}
    return {node.id for node in ast.walk(part) if isinstance(node, ast.Name)}


def _without_types(arguments: ast.arguments) -> str:
    """What stands in the parentheses of a "def", without the annotations,
    which make it long."""
    for one in ast.walk(arguments):
        if isinstance(one, ast.arg):
            one.annotation = None
    return ast.unparse(arguments)


def first_paragraph(documentation: str) -> str:
    return " ".join(re.split(r"\n\s*\n", documentation.strip())[0].split())


class MacroFile:
    """The user's file: its macros as it is now, and its functions once one
    is asked for. ``names()`` gives what the functions know from the start."""

    def __init__(self, path: str | Path, names: Callable[[], Mapping[str, object]]) -> None:
        self.path = Path(path)
        self._names = names
        self._seen: tuple | None = None  # the version read last
        self._text = ""
        self._macros: list[Macro] = []
        self.problem: MacroError | None = None  # why it cannot be used now
        self.unreadable = False  # its text cannot even be shown: it must not be written over
        self._loaded: tuple[str, dict] | None = None  # (its text, its names) as it ran
        self._held = False

    def exists(self) -> bool:
        return is_file(self.path)  # (no error where its folder cannot be reached)

    def forget(self) -> None:
        """The file runs again before the next macro: what its functions know
        is of another console now."""
        self._loaded = None
        sys.modules.pop(MODULE, None)

    def text(self) -> str:
        """What is in the file now ("" without one)."""
        self._look()
        return self._text

    def macros(self) -> list[Macro]:
        """The macros in the file now. While it is not Python (the editor
        in the middle of a line) none, and :attr:`problem` says why."""
        self._look()
        return list(self._macros)

    def macro(self, name: str) -> Macro:
        for macro in self.macros():
            if macro.name == name:
                return macro
        if self.problem is not None:
            raise MacroError(f"{self.path.name} cannot be read: {self.problem}", self.problem.line)
        raise MacroError(f"There is no macro {name} in {self.path.name}.")

    @contextmanager
    def held(self):
        """The file as it is now, however it is changed meanwhile: for all
        runs of a macro that was started."""
        self._look()
        self._held = True
        try:
            yield
        finally:
            self._held = False

    def _look(self) -> None:
        if self._held:
            return
        try:
            info = self.path.stat()
        except OSError:
            seen = ()
        else:
            seen = (info.st_mtime_ns, info.st_size, info.st_ino)
        if seen == self._seen:
            return
        self._seen, self.problem, self.unreadable = seen, None, False
        try:
            raw = self.path.read_bytes() if seen else b""
            # (Some programs on Windows put a mark before the text.)
            self._text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            self._macros = macros_in(self._text)
        except MacroError as error:
            self._macros, self.problem = [], error
        except UnicodeDecodeError as error:
            line = raw.count(b"\n", 0, error.start) + 1
            self._text, self._macros, self.unreadable = "", [], True
            self.problem = MacroError("it is not UTF-8 text. Save it as UTF-8 with the program it was written in", line)
        except OSError as error:
            self._text, self._macros, self.unreadable = "", [], True
            self.problem = MacroError(error.strerror or str(error))

    def write(self, text: str) -> None:
        """Save the file whole: a full disk leaves the one there was."""
        from pyathina.tiff_export import replaced_when_whole

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with replaced_when_whole(self.path) as beside:
            beside.write_text(text, encoding="utf-8", newline="\n")
        self._seen = None

    def record(self, name: str) -> str:
        """The text of a macro for the history, with what it uses."""
        self.macro(name)
        return what_it_uses(self._text, name)

    def function(self, name: str) -> Callable:
        """The function, as the file is now. The file runs when it has changed
        since; what it prints then is told with the macro's own output."""
        self.macro(name)  # there, and Python
        if self._loaded is None or self._loaded[0] != self._text:
            # A module like any other: dataclasses, for one, look theirs up.
            module = types.ModuleType(MODULE)
            names = module.__dict__
            known = self._names()
            names.update({"__file__": str(self.path), "__builtins__": builtins, **known})
            if "W" in known:
                names["W"] = _not_beside_the_functions
            before, sys.modules[MODULE] = sys.modules.get(MODULE), module
            try:
                exec(compile(self._text, str(self.path), "exec"), names)
            except BaseException as error:
                sys.modules.pop(MODULE)
                if before is not None:
                    sys.modules[MODULE] = before
                if not isinstance(error, (Exception, SystemExit)):
                    raise  # Cancel
                raise MacroError(f"{self.path.name} did not run: {told(error)}", self.line_of(error)) from error
            if names.get("W") is _not_beside_the_functions:
                names["W"] = known["W"]
            self._loaded = self._text, names
        function = self._loaded[1].get(name)
        if not callable(function):
            raise MacroError(f"{name} in {self.path.name} is not a function when the file has run.")
        return function

    def line_of(self, error: BaseException) -> int | None:
        """The line of this file in which ``error`` arose."""
        if isinstance(error, SyntaxError) and error.filename == str(self.path):
            return error.lineno
        line, step = None, error.__traceback__
        while step is not None:
            if step.tb_frame.f_code.co_filename == str(self.path):
                line = step.tb_lineno
            step = step.tb_next
        return line


def _not_beside_the_functions(name, *_rest):
    """W(...) while the file itself runs, which it does once."""
    raise MacroError(
        f'W("{name}") belongs inside a function: beside the functions it is read once, and later runs would take the dataset as it was then'
    )


def told(error: BaseException) -> str:
    """An error in a line: its text, after its kind unless that is one with
    which athina's commands refuse something."""
    text = shortened(str(error))
    if text and isinstance(error, (MacroError, DriftTooLarge)):
        return text
    if text and type(error) in (ValueError, TypeError, OSError, FileNotFoundError, FileExistsError, RuntimeError):
        return text
    if isinstance(error, SystemExit):
        return "exit() is not for a macro: it would end athina. (return ends the macro.)"
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def shortened(text: str, most: int = 400) -> str:
    """In one line, and no longer than a window can show."""
    text = " ".join(text[: 20 * most].split()) if len(text) > 20 * most else " ".join(text.split())
    return text if len(text) <= most else f"{text[: most - 80]} … {text[-70:]}"


# --------------------------------------------------------- the arguments
@dataclass(frozen=True)
class Argument:
    """An argument of a macro, and how the window asks for it.

    ``kind``: ``file``, ``files`` (all together, a list), ``folder``,
    ``dataset``, ``whole`` (a whole number), ``number``, ``yes`` (yes or no),
    ``choice``, ``text``, or ``value``: a dataset, a number or text, typed as
    in Python.
    """

    name: str
    kind: str
    default: object = REQUIRED
    choices: tuple = ()
    hint: str = ""
    given_by: str = ""  # "name" or "place", where Python takes it in one way only
    needed: bool = False  # Python has no default for it, though the window has

    @property
    def required(self) -> bool:
        return self.default is REQUIRED


def arguments_of(function: Callable) -> list[Argument]:
    """The arguments of a macro (``*args`` and ``**options`` aside), each by
    its annotation, its default or its name."""
    try:
        signature = inspect.signature(function, eval_str=True)
    except Exception:  # an annotation in quotes that is no name here
        signature = inspect.signature(function)
    hints = argument_hints(inspect.getdoc(function) or "")
    return [
        _argument(one, hints.get(one.name, ""))
        for one in signature.parameters.values()
        if one.kind not in (one.VAR_POSITIONAL, one.VAR_KEYWORD)
    ]


def argument_hints(documentation: str) -> dict[str, str]:
    """``name: what it is``, from the lines of a function's documentation."""
    hints: dict[str, str] = {}
    name = None
    for line in documentation.splitlines():
        found = re.match(r"\s*(\w+)\s*:\s+(\S.*)", line)
        if found:
            name = found[1]
            hints[name] = found[2].strip()
        elif name and line.strip():  # it goes on
            hints[name] += " " + line.strip()
        else:
            name = None
    return hints


def _argument(parameter: inspect.Parameter, hint: str) -> Argument:
    name, default, annotation = parameter.name, parameter.default, parameter.annotation
    given_by = {parameter.KEYWORD_ONLY: "name", parameter.POSITIONAL_ONLY: "place"}.get(parameter.kind, "")
    choices = _choices(name, annotation, default)
    if choices:
        return Argument(name, "choice", choices[0] if default is REQUIRED else default, choices, hint, given_by, default is REQUIRED)
    return Argument(name, _kind(name, default, annotation), default, (), hint, given_by)


def _words(name: str) -> set[str]:
    return {word for word in re.split(r"[_\d]+", name.casefold()) if word}


def _choices(name: str, annotation, default) -> tuple:
    if isinstance(annotation, (list, tuple)):
        found = tuple(annotation)
    elif typing.get_origin(annotation) is typing.Literal:
        found = typing.get_args(annotation)
    elif isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        found = tuple(annotation)
    elif isinstance(default, enum.Enum):
        found = tuple(type(default))
    elif isinstance(default, str) and {"method", "filter"} & _words(name):
        found = next((known for known in _KNOWN_CHOICES if default in known), ())
    else:
        found = ()
    if found and default is not REQUIRED and not any(one is default or type(one) is type(default) and one == default for one in found):
        found = (default, *found)
    return found


def _kind(name: str, default, annotation) -> str:
    """How the window asks for it. What its box could not hold as it is
    (None for a number, nan, inf, three billion) is typed as in Python."""
    words = _words(name)
    several = typing.get_origin(annotation) in (list, tuple, Sequence, typing.Sequence)
    open_to = default is REQUIRED
    if isinstance(default, (bool, np.bool_)) or (annotation is bool and open_to):
        return "yes"
    if open_to or default is None or isinstance(default, (str, PurePath)):
        if _FILES_WORDS & words or (several and Path in typing.get_args(annotation)):
            return "files"
        if _FOLDER_WORDS & words:
            return "folder"
        if _FILE_WORDS & words or annotation is Path:
            return "file"
        if isinstance(default, PurePath):
            return "file" if default.suffix else "folder"
    if isinstance(default, (int, np.integer)) and annotation is not float:
        return "whole" if abs(int(default)) <= WHOLE_MOST else "value"
    if isinstance(default, (int, float, np.integer, np.floating)):
        size = abs(float(default))
        return "number" if size == 0 or 1e-15 <= size <= 1e14 else "value"
    if open_to and (annotation is int or (name in REGION and annotation is REQUIRED)):
        return "whole"
    if open_to and annotation is float:
        return "number"
    if isinstance(default, str) or (annotation is str and open_to):
        return "text"
    return "dataset" if open_to else "value"


def many_of(arguments: Sequence[Argument]) -> list[Argument]:
    """The arguments that can be given several times, once for each run:
    those that are files, which then go together in their order (a stack of
    each polarisation), or else the first that is a dataset."""
    files = [argument for argument in arguments if argument.kind == "file" and argument.required]
    return files or [argument for argument in arguments if argument.kind == "dataset" and argument.required][:1]


_OTHERS_BESIDE = {"normalise", "drift", "applydrift"}  # commands for their first dataset, by means of others


def beside_the_data(macro: Macro) -> set[str]:
    """The arguments of a macro of From History that are not what its result is
    of: the dark image that is subtracted, the flat field. From the text, which
    does not tell whether they are such; the scan list leaves them free, and
    does not give them the next scan. None in a macro of the user's own."""
    try:
        function = next(part for part in ast.parse(macro.source).body if isinstance(part, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return set()
    if not re.match(r"The steps of .*, from its history\.", ast.get_docstring(function) or ""):
        return set()
    of = {one.arg: {one.arg} for one in function.args.args}
    names = set(of)
    went_into = {name: {name} for name in names}  # all arguments that a variable was calculated from
    sums: set[str] = set()  # the variables with a sum in them

    def all_in(node) -> set[str]:
        return set().union(*(went_into.get(part.id, set()) for part in ast.walk(node) if isinstance(part, ast.Name)))

    def has_sum(node) -> bool:
        return any(isinstance(part, ast.Add) or isinstance(part, ast.Name) and part.id in sums for part in ast.walk(node))

    def data(node) -> set[str]:
        """The arguments that the value of an expression is of."""
        if isinstance(node, ast.Name):
            return of.get(node.id, set())
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div)):
            found = data(node.left) or data(node.right)
            if has_sum(node.right):  # (also s = a + b in a line before)
                # (a − b)/(a + b) is of both; a dark image that is taken off above and below is of neither
                found = found | all_in(node.left) & data(node.right)
            return found
        if isinstance(node, ast.Call):
            command = node.func.id.casefold() if isinstance(node.func, ast.Name) else ""
            if command in _OTHERS_BESIDE and node.args:
                return data(node.args[0])
        return set().union(*map(data, ast.iter_child_nodes(node)))

    result = set()
    for line in function.body:
        if isinstance(line, ast.AugAssign):  # a += b as a = a + b
            line = ast.Assign(targets=[line.target], value=ast.BinOp(left=_as_read(line.target), op=line.op, right=line.value))
        if isinstance(line, ast.Assign):
            found, inside, summed = data(line.value), all_in(line.value), has_sum(line.value)
            for target in line.targets:
                part = target
                while isinstance(part, (ast.Subscript, ast.Attribute)):
                    part = part.value
                if part is not target and isinstance(part, ast.Name):
                    # a[0] = b[0]: a is still of what it was of, and of b now
                    of[part.id] = of.get(part.id, set()) | found
                    went_into[part.id] = went_into.get(part.id, set()) | inside
                    sums.update({part.id} if summed else ())
                    continue
                for one in ast.walk(target):
                    if isinstance(one, ast.Name):
                        of[one.id], went_into[one.id] = found, inside
                        (sums.add if summed else sums.discard)(one.id)
        elif isinstance(line, ast.Return) and line.value is not None:
            result = data(line.value)
    return names - result if result else set()


def _as_read(target: ast.expr) -> ast.expr:
    """The target of ``a += b`` where its value is read."""
    read = ast.parse(ast.unparse(target), mode="eval").body
    return read


def file_arguments(macro: Macro) -> list[tuple[str, str]]:
    """The arguments of a macro that can be given a list of files, each with
    its kind: ``files``, or ``file`` that has a run for each. From the text
    alone, for a menu: the file does not run for it, and an argument that shows
    only then is left out."""
    try:
        function = next(part for part in ast.parse(macro.source).body if isinstance(part, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return []
    taken = function.args
    in_order = [*taken.posonlyargs, *taken.args]
    defaults = [None] * (len(in_order) - len(taken.defaults)) + taken.defaults
    found = []
    for one, default in [*zip(in_order, defaults), *zip(taken.kwonlyargs, taken.kw_defaults)]:
        annotation = "" if one.annotation is None else ast.unparse(one.annotation).strip("'\"")
        annotation = re.sub(r"\b(pathlib|typing)\.", "", annotation)
        if annotation.startswith(("[", "(", "Literal[")):
            continue  # a list to choose from
        try:
            value = REQUIRED if default is None else ast.literal_eval(default)
        except ValueError:
            continue
        kind = _kind(one.arg, value, _FILE_ANNOTATIONS.get(annotation, REQUIRED))
        if kind == "files" or kind == "file" and value is REQUIRED:
            found.append((one.arg, kind))
    return found


_FILE_ANNOTATIONS = {
    "Path": Path, "list[Path]": list[Path], "List[Path]": list[Path], "Sequence[Path]": Sequence[Path],
    "tuple[Path, ...]": tuple[Path, ...], "Tuple[Path, ...]": tuple[Path, ...],
    "bool": bool, "int": int, "float": float, "str": str,
}


def natural_order(paths) -> list[str]:
    """Files as a person sorts them: run_2 before run_10."""
    from pyathina.io import _natural_path_key

    return [str(path) for path in sorted((Path(path) for path in paths), key=_natural_path_key)]


def call_text(name: str, arguments: Sequence[Argument], values: Mapping[str, object]) -> str:
    """The call as it would be typed in the console."""
    written = []
    for argument in arguments:
        if argument.name not in values:
            continue
        value = written_value(values[argument.name])
        by_name = argument.given_by == "name" or (not argument.required and argument.given_by != "place")
        written.append(f"{argument.name}={value}" if by_name else value)
    return f"{name}({', '.join(written)})"


@dataclass(frozen=True)
class Dataset:
    """A dataset given to a macro: its id, and how it is written in a call."""

    item_id: str
    written: str
    name: str = ""  # as the lists show it, with its folder
    own: str = ""  # its own name


def written_value(value) -> str:
    if isinstance(value, Dataset):
        return value.written
    if isinstance(value, Path):
        return repr(str(value))
    if isinstance(value, list):
        return f"[{', '.join(map(written_value, value))}]"
    if type(value) is tuple:
        return f"({', '.join(map(written_value, value))}{',' if len(value) == 1 else ''})"
    if isinstance(value, float) and not math.isfinite(value):
        return f"float('{value}')"
    from pyathina.wave_console import Wave, wave_alias

    if isinstance(value, Wave):
        return value.name if value.name.isidentifier() else wave_alias(value.name) or f"W({value.name!r})"
    if isinstance(value, enum.Enum):
        return str(value)
    return repr(value)


# -------------------------------------------------------------- running
@dataclass
class Outcome:
    """What became of one run."""

    label: str  # the file or dataset it was for ("" for a macro that takes none)
    made: list[str] = field(default_factory=list)  # the ids of its new datasets
    names: list[str] = field(default_factory=list)  # and their names
    changed: list[str] = field(default_factory=list)  # names of those it changed
    said: str = ""  # what it printed
    value: str = ""  # a number or text it returned
    error: str = ""
    advice: str = ""  # what may help
    line: int | None = None  # of macros.py
    refused: bool = False  # by Drift: a shift too large to be drift
    cancelled: bool = False

    @property
    def done(self) -> bool:
        return not self.error and not self.cancelled


def label_of(value) -> str:
    """A run is called by its file or dataset."""
    if isinstance(value, Dataset):
        return value.name or value.written
    return Path(str(value)).name


def run(
    console, macros: MacroFile, name: str, values: Mapping[str, object], label=None,
    *, stopped: Callable[[], bool] = lambda: False, keep: Callable | None = None,
) -> Outcome:
    """Run a macro once: one command of the console, one step of its
    ``Undo()``. What it returns becomes a dataset, called after ``label`` (a
    file, a :class:`Dataset`) and the macro. When it fails, nothing of what it
    did in the experiment stays. ``stopped()``: whether Cancel was pressed,
    which a macro can have taken for an error of its own and gone on.
    ``keep(console, result, stem, name, outcome)``: what to do with the result
    instead of making datasets of it."""
    outcome = Outcome(label_of(label) if label is not None else "")
    stem = stem_of(label)
    out = StringIO()
    before, folder = console.steps_made, console.experiment.current_folder_id
    with redirect_stdout(out), redirect_stderr(out), _warnings_in_words(out, str(macros.path)):
        try:
            function = macros.function(name)
            arguments = arguments_of(function)
            with console.command(call_text(name, arguments, values), macro=macros.record(name)):
                given = {key: _handed_over(console, value) for key, value in values.items()}
                by_place = [given.pop(one.name) for one in arguments if one.given_by == "place" and one.name in given]
                result = function(*by_place, **given)
                if stopped():
                    raise Stopped()
                (keep or _keep)(console, result, stem, name, outcome)
        except (Exception, SystemExit) as error:
            outcome.error = told(error)
            outcome.line = error.line if isinstance(error, MacroError) else macros.line_of(error)
            if isinstance(error, NameError) and error.name and console.find_wave(error.name) is not None:
                outcome.advice = f'A macro does not know datasets by their names: give it as an argument, or write W("{error.name}").'
            if isinstance(error, DriftTooLarge):
                outcome.refused, outcome.error, outcome.advice = True, error.finding, error.advice
        except KeyboardInterrupt:  # Cancel (console_steps.Stopped)
            outcome.cancelled, outcome.error = True, "Cancelled."
        if not outcome.done and stopped():
            outcome.cancelled, outcome.refused, outcome.error, outcome.advice = True, False, "Cancelled.", ""
    if not outcome.done:
        outcome.value = ""
        with redirect_stdout(StringIO()):
            console.take_back_to(before)
    elif console.steps_made > before and console.last_step is not None:
        for kind, item in console.datasets_of(console.last_step):
            if kind == "add":  # what it returned, and what it kept
                outcome.made.append(item.item_id)
                outcome.names.append(item.name)
            else:
                outcome.changed.append(item.name)
    _back_in(console, folder)
    outcome.said = out.getvalue().strip()
    return outcome


@contextmanager
def _warnings_in_words(out, path: str):
    """A warning of numpy, such as a division by zero, as a line of words with
    the line of the macro, once. Python writes a line of the code that raised
    it, which is athina's."""
    told_already: set[tuple] = set()

    def show(message, _category, _filename, _lineno, file=None, line=None) -> None:
        text, place = shortened(str(message)), ""
        frame = sys._getframe()
        while frame is not None:
            if frame.f_code.co_filename == path:
                place = f" (line {frame.f_lineno})"
                break
            frame = frame.f_back
        if (text, place) not in told_already:
            told_already.add((text, place))
            print(f"Warning: {text}{place}", file=out)

    with warnings.catch_warnings():
        warnings.showwarning = show
        yield


def run_line(console, macro, given: tuple, named: dict) -> None:
    """``Run("averaged", "w034.tif")``: a macro as its window runs it, for a
    line of the console. What it returns becomes datasets under the same
    names; a list for a file or a dataset is a run for each, and lists of files
    go together in their order. Each run is a step of its own for ``Undo()``,
    and one that fails leaves nothing and does not stop the others."""
    from pyathina.wave_console import Wave

    file = console.macro_file
    name = macro if isinstance(macro, str) else getattr(macro, "__name__", str(macro))
    if file is None:
        raise MacroError("There are no macros here.")
    if console._macro or console.in_run:
        raise MacroError(f"Run is for the console: in a macro call {name}(...) itself, and return or Keep what it gives.")
    with file.held():
        function = file.function(name)
        arguments = arguments_of(function)
        call = inspect.signature(function).bind(*given, **named)
        members = {one.name: {choice.name: choice for choice in one.choices if isinstance(choice, enum.Enum)} for one in arguments}
        values = {
            key: members.get(key, {}).get(value, value) if isinstance(value, str) else value for key, value in call.arguments.items()
        }
        kinds = {one.name: one.kind for one in arguments}
        many = [one.name for one in many_of(arguments) if one.name in values]
        lists = {
            one: list(values[one]) if isinstance(values[one], (list, tuple)) and (
                kinds[one] == "file" or any(np.ndim(value) for value in values[one])
            ) else [values[one]] for one in many
        }
        count = max(map(len, lists.values()), default=1)
        if any(len(each) not in (1, count) for each in lists.values()):
            raise MacroError("The lists go together: as many in each, or one for all.")
        text = file.record(name)
        failed: list[str] = []
        # What the line, or the cell, did before is a step of its own.
        console._commit_changed_waves()
        console._end_step()
        typed, folder = console._command_text, console.experiment.current_folder_id
        with _in_run(console), (console.macro_goes_on or _nothing_shown)(name, count) as progress:
            for number in range(count):
                own = {one: each[number if len(each) > 1 else 0] for one, each in lists.items()}
                of = next((own[one] for one, each in lists.items() if len(each) > 1), own[many[0]] if many else None)
                label = Dataset("", of.name, of.name, of.name) if isinstance(of, Wave) else (
                    Path(str(of)) if isinstance(of, (str, Path)) else None  # (a number: called as the macro)
                )
                called = label_of(label) if label is not None else name
                outcome, before = Outcome(called), console.steps_made
                if progress is not None and count > 1:
                    progress.begin(number, called)
                console._macros_used[name] = text
                now = {**values, **own}
                if all(_written_as_name(console, value) for value in now.values()):  # for the history: this run
                    console._command_text = call_text(name, arguments, now)
                try:
                    # (Each run has datasets of its own: a flat field lost its
                    # dark counts again with every one.)
                    call.arguments.update({key: own_waves(value) for key, value in now.items()})
                    _keep(console, function(*call.args, **call.kwargs), stem_of(label), name, outcome)
                    if progress is not None and progress.stop.is_set():
                        raise KeyboardInterrupt("Cancelled.")
                    console._commit_changed_waves()  # (W("ref") -= 1 in the macro)
                except BaseException as error:
                    console._end_step()
                    console.take_back_to(before)
                    console.read_again()
                    failed.append(called)
                    if count == 1 or not isinstance(error, Exception):
                        raise
                    print(f"{called}: {told(error)}")
                else:
                    console._end_step()
                    if outcome.value:
                        print(f"{called}: {outcome.value}")
                finally:
                    console._command_text = typed
                    _back_in(console, folder)
        if failed:
            print(f"{len(failed)} of {count} left out: {', '.join(failed[:6])}{' …' if len(failed) > 6 else ''}")


@contextmanager
def _in_run(console):
    console.in_run = True
    try:
        yield
    finally:
        console.in_run = False


@contextmanager
def _nothing_shown(_name: str, _runs: int):
    yield None


def _back_in(console, folder: str) -> None:
    """Each run starts where the user is: the second file's results came into
    a folder of the first one's folder."""
    if console.experiment.current_folder_id != folder and console.experiment.get_folder(folder) is not None:
        console.experiment.set_current_folder(folder)
        console.session._notify_changed(None)


def own_waves(value):
    """``value`` as a macro is given it: of a dataset, or a part of one (w[0]),
    a wave of its own, whose changes are not the dataset's."""
    from pyathina.wave_console import Wave

    if isinstance(value, Wave) and value._taken_from() is not None:
        return value.copy()
    if isinstance(value, Wave) and value.item_id is not None and value._part is None:
        own = Wave(value._da.copy(deep=True), name=value.name, item_id=value.item_id)
        own._files = value._files
        return own
    if type(value) in (list, tuple):
        return type(value)(own_waves(one) for one in value)
    return value


def _written_as_name(console, value) -> bool:
    """Whether a value can stand in the call that the history keeps: a whole
    dataset by its name, numbers and texts."""
    from pyathina.wave_console import Wave

    if isinstance(value, Wave):
        return value.item_id is not None and value._part is None and console.is_as_stored(value)
    if isinstance(value, (list, tuple)):
        return all(_written_as_name(console, one) for one in value)
    return value is None or isinstance(value, (str, int, float, enum.Enum, Path))


def names_for(console) -> dict[str, object]:
    """What the functions of the file know from the start: the commands of the
    console by their names, and np, xr and session."""
    # (athina's own, whatever a name stands for in the console by now.)
    names = {name: dict.get(console.locals, name) for name in console.command_names() if name not in console._helper_names}
    names.update({name: console._short_words.get(name, console._helpers.get(name.casefold())) for name in console._helper_names})
    names.update(np=np, xr=xr)
    names.update(console.later_commands)
    names.update(session=SessionOfMacros(console), Undo=no_undo)
    return {name: value for name, value in names.items() if value is not None}


class SessionOfMacros:
    """``session`` in a macro. What it removes, renames and replaces goes the
    way of the console's commands: it is taken back when the macro fails, and
    by ``Undo()``. All else is the session's own."""

    def __init__(self, console) -> None:
        self._console = console

    def __getattr__(self, name: str):
        return getattr(self._console.session, name)

    def remove(self, reference):
        self._console._helpers["killwaves"](self._console.session.resolve(reference))

    def rename(self, reference, name: str):
        item = self._console.session.resolve(reference)
        self._console._helpers["rename"](item, name)
        return item

    def replace(self, reference, data, **_options):
        from pyathina.models import ImageStack
        from pyathina.wave_console import _storable

        item = self._console.session.resolve(reference)
        values = _storable(data.data_array if isinstance(data, ImageStack) else data)
        if values is None:
            raise TypeError("Only waves and arrays of numbers can be the data of a dataset.")
        self._console._replace(item, values, data)
        return item


class SessionOfConsole(SessionOfMacros):
    """``session`` in a line of the console and in a notebook: the session's
    own, and ``Undo()`` knows what it removes, renames and replaces (it took
    back the command before instead)."""

    def __dir__(self):
        return sorted({*super().__dir__(), *dir(self._console.session)})

    def __setattr__(self, name: str, value) -> None:
        if name == "_console":
            super().__setattr__(name, value)
        else:
            setattr(self._console.session, name, value)

    def __repr__(self) -> str:
        return repr(self._console.session)

    def remove(self, reference, **options):
        console = self._console
        before = {item.item_id for item in console.experiment.items()}
        item = console.session.remove(reference, **options)
        if item.item_id in before:  # (or gone with its dataset)
            console._cache.pop(item.item_id, None)
            console._transaction.append(("remove", item))
        return item

    def restore(self, item):
        console = self._console
        there = console.experiment.get(item.item_id) is not None
        found = console.session.restore(item)
        if not there:
            taken = [entry for entry in console._transaction if entry[0] == "remove" and entry[1] is item]
            if taken:  # by this line: nothing of it is left to take back
                console._transaction.remove(taken[-1])
            else:
                console._transaction.append(("add", item.item_id))
        return found

    def replace(self, reference, data, **options):
        console = self._console
        item = console.session.resolve(reference)
        console.replaced(item, lambda: console.session.replace(item, data, **options))
        return item


def no_undo() -> None:
    """Undo() is for the console: it takes a whole macro back."""
    raise RuntimeError("Undo() is for the console, where it takes back the whole macro, not for a macro.")


def stem_of(label) -> str:
    """The first part of the names of a run's results: the file's name, or the
    dataset's, without a file's ending ("w034.tif" is a dataset's name, too, and
    "w034.h5:/entry/data" one of an HDF5 file)."""
    if label is None:
        return ""
    if not isinstance(label, Dataset):
        return Path(str(label)).stem
    file, inside, place = (label.own or label.name).partition(":/")
    name = Path(file).stem if Path(file).suffix.casefold() in IMPORTABLE_SUFFIXES else file
    return f"{name}_{place.rstrip('/').rpartition('/')[2]}" if inside else name


def _handed_over(console, value):
    """What the function gets: a wave for a dataset, a path as text. The wave
    is the macro's own: what it does to it (stack -= dark) stays there, as all
    that it does not return. (Done in the dataset, a flat field lost the dark
    counts again with every file.)"""
    if isinstance(value, Dataset):
        item = console.experiment.get(value.item_id)
        if item is None:
            raise MacroError(f"{value.written} is no longer in the experiment.")
        return console.own_copy(item)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_handed_over(console, one) for one in value]
    return value


def _keep(console, result, stem: str, name: str, outcome: Outcome) -> None:
    """The results of a macro: its waves and arrays as datasets, called
    ``w034_averaged``, or ``w034_averaged_1`` ... of several, or by the names a
    dict gives them; numbers and text beside them are told. Of no one file or
    dataset it is ``averaged_result``: a dataset called as the macro stood
    before it in the console, where it could not be called any more."""
    from pyathina.wave_console import Wave, _storable

    def is_data(value) -> bool:
        return isinstance(value, (Wave, xr.DataArray, np.ndarray)) and np.ndim(value) > 0

    base = f"{stem}_{name}" if stem else f"{name}_result"
    if is_data(result):
        found = [(base, "", result, None)]
    elif isinstance(result, dict):
        found = [
            (f"{stem}_{key}" if stem else base if str(key) == name else str(key), f"{key}: ", value, key)
            for key, value in result.items()
        ]
    elif isinstance(result, (list, tuple)) and any(is_data(value) for value in result):
        several = sum(is_data(value) for value in result) > 1
        found = [(f"{base}_{number}" if several else base, "", value, number - 1) for number, value in enumerate(result, start=1)]
    else:
        found = [(base, "", result, None)]
    said = []
    for called, key, value, part in found:
        if not is_data(value):
            if value is not None:
                said.append(key + value_text(value))
            continue
        if isinstance(value, Wave) and value.item_id is not None and value._part is None and console.is_as_stored(value):
            continue  # a dataset that it was given, as it is
        data = _storable(value)
        if data is None:
            raise MacroError(f"{name} returned an array that cannot be a dataset ({np.asarray(value).dtype}).")
        # Which one it was of several is noted, for a macro written from the history.
        console.returned = (part if isinstance(part, (str, int, float, type(None))) else str(part),)
        try:
            console._add(data, called, value)
        finally:
            console.returned = None
    outcome.value = shortened(", ".join(said[:40]) + (", …" if len(said) > 40 else ""))


def value_text(value) -> str:
    """What a macro returned besides data, as a person writes it, and short
    however much it is."""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.8g}"
    if isinstance(value, str):
        return shortened(value)
    brief = reprlib.Repr()
    brief.maxlist = brief.maxtuple = brief.maxdict = brief.maxset = 12
    brief.maxstring = brief.maxother = 200
    return shortened(brief.repr(value))
