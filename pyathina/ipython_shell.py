"""IPython in athina's console: the Python mode where IPython is installed
(``pip install "pyathina[ipython]"``).

:class:`IPythonPane` is the widget of IPython's own Qt console (qtconsole) with
a shell inside athina, as napari and Spyder have it: several lines, Tab, ``?``,
``%`` commands, ``!`` commands, ``In`` and ``Out``, plots. The names in it are
those of athina's :class:`~pyathina.wave_console.WaveConsole`: a dataset of the
current data folder is there by its name, an array given a name becomes a
dataset, and a cell is one step for ``Undo()``. ``ls()``, ``cd("raw")`` and
``pwd()`` are about data folders, ``%ls``, ``%cd`` and ``!ls`` about the disk.

A cell runs in the thread of the windows, as a line of the console always did:
what it changes is changed between two actions of the user, and it may open
windows. Three things are other than in a terminal, since athina must go on:

- A ``!`` command has no keyboard, and one that takes longer runs beside a
  window with Cancel. (``!top`` would have stopped athina for good.)
- ``input()`` and the debugger, which wait for the keyboard, say so instead.
- Nothing of the process is changed: not its ``__main__``, its environment or
  its search path, and the user's own IPython profile is not read.

This module needs IPython, ipykernel and qtconsole; :mod:`pyathina.scripting_ui`
imports it when the console is shown and they are there.
"""

from __future__ import annotations

import ast
import asyncio
import atexit
import builtins
import functools
import gc
import inspect
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ipykernel.inprocess.ipkernel import InProcessInteractiveShell, InProcessKernel
from ipykernel.zmqshell import ZMQInteractiveShell
from IPython.core.inputtransformer2 import PromptStripper
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.prefilter import AutoMagicChecker
from IPython.core.profiledir import ProfileDir
from IPython.core.pylabtools import activate_matplotlib
from IPython.utils.text import LSString, SList
from PyQt6.QtCore import QEvent, QFile, QPoint, QStandardPaths, Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QKeySequence, QTextCursor
from PyQt6.QtWidgets import QCheckBox, QMessageBox
from qtconsole.inprocess import QtInProcessKernelClient, QtInProcessKernelManager, QtInProcessRichJupyterWidget
from traitlets import default
from traitlets.config import Config

from pyathina import console_hints, console_suggestions, disk_deletion, folder_commands
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.plain_text import html_text
from pyathina.qt_exit import delete_before_exit
from pyathina.settings import SETTINGS_FILE_ENV
from pyathina.tab_circle import SILENT_KEYS, TabCircle
from pyathina.theme import is_dark, tokens
from pyathina.ui_features import run_dialog

# Results that Out keeps for good; of larger ones (a stack) only the last.
KEPT_RESULT_BYTES = 32 * 1024**2
_LEAVES_THE_LINE = {QEvent.Type.FocusOut, QEvent.Type.Hide, QEvent.Type.MouseButtonPress}
FOLDER_LETTERS = 32  # of the data folder, in the prompt
# Pasted with the prompt before it, from the manual say (IPython knows its own).
_PASTED = PromptStripper(
    prompt_re=re.compile(r"^(?:root\b.*? In \[\d+\]: |\s*\.{3,}: ?)"), initial_re=re.compile(r"^root\b.*? In \[\d+\]: ")
)
_INLINE = "module://matplotlib_inline.backend_inline"
_BANNER = (
    "athina console · IPython {version}\n"
    "Datasets of the current data folder are here by name, and an array you name\n"
    "becomes a dataset. Undo() takes back the last cell.\n"
    "  ls     mkdir raw    cd raw       data folders of the experiment\n"
    "  !ls    !mkdir raw   %cd ~/data   folders on the disk\n"
    "  xmcd = (cp - cm) / (cp + cm)\n"
    "  w2 = Smooth(w1, 5); Display(w2)\n"
    "  %timeit w1.mean()    w1?    Tab completes\n"
)
_STYLE = """
QPlainTextEdit, QTextEdit {{ background-color: {plot_bg}; color: {text}; border: none;
    selection-background-color: {accent}; selection-color: white; }}
.error {{ color: {danger}; }}
.in-prompt {{ color: {accent}; }}
.folder-prompt {{ color: {muted}; }}
.in-prompt-number {{ font-weight: bold; }}
.out-prompt {{ color: {danger}; }}
.out-prompt-number {{ font-weight: bold; }}
.inverted {{ background-color: {text}; color: {plot_bg}; }}
"""


def ipython_directory() -> Path:
    """Where the console keeps its history, beside athina's autosaved copies
    (not in ~/.ipython: that is the user's own IPython)."""
    settings = os.environ.get(SETTINGS_FILE_ENV)
    if settings:  # tests
        return Path(settings).parent / "ipython"
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(base or Path.home()) / "pyathina" / "ipython"


# ------------------------------------------------------------ shell commands
def run_command(command, parent=None, *, text: str | None = None, asks: _Asks | None = None) -> tuple[int, str]:
    """Run ``command`` (a line for the shell, or a list) and give its exit code
    and what it printed. It gets ``text`` to read and then the end, never the
    keyboard. While it takes longer than a moment, a window with Cancel is
    open: Cancel ends it, and raises KeyboardInterrupt. Before it deletes files
    it asks (disk_deletion): NotDeleted when they stay, and the command ends.
    ``asks``: the questions of the cell it stands in."""
    shown = command if isinstance(command, str) else " ".join(command)
    script = shown if text is None else text
    asks = asks or _Asks(parent)
    asks.begin(script)
    shell = "cmd" if disk_deletion.WINDOWS and text is None else "sh"
    if ask_before_it_starts(script, shell, asks, guarded=not disk_deletion.WINDOWS):
        return 0, asks.moved()
    guard = disk_deletion.Guard() if disk_deletion.Guard.needed(script) else None
    running = _Running(command, text, guard, asks.without_a_question)
    shown = shown if len(shown) <= 60 else f"{shown[:57]}…"
    dialog = WorkProgressDialog(f"Running {shown}", 0, parent)
    dialog.setWindowTitle("athina console")
    ended = False
    try:
        while True:
            result = run_with_progress(running.go_on, dialog, lambda _done, _total: KeyboardInterrupt(f"cancelled: {shown}"))
            if not isinstance(result, disk_deletion.Deletion):
                break
            dialog.hide()
            guard.answer(asks(result))
        ended = True
    except BaseException:
        running.end()
        raise
    finally:
        dialog.finish()
        output = running.output() + asks.moved()
        if guard is not None:
            guard.close()
        if not ended and output:
            print(output, end="")  # what it said until then
    return result, output


class _Running:
    """A command of the shell that runs beside athina, and what it writes.
    ``guard`` (disk_deletion.Guard, or None) lets it ask before it deletes;
    ``settled`` gives the answer where nobody has to be asked."""

    def __init__(self, command, text: str | None, guard, settled) -> None:
        self._environment = {**os.environ, "PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb"}
        self._environment.pop("MPLBACKEND", None)  # this console's, see _plots_here
        if guard is not None:
            self._environment.update(guard.environment)
            if text is None:
                command = guard.in_front(command) + command
            else:
                text = guard.in_front(command) + text
        self._command, self._text, self._guard, self._settled = command, text, guard, settled
        self._process: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._pieces: list[bytes] = []

    def go_on(self, progress) -> int | disk_deletion.Deletion:
        """Until it has ended, which gives its exit code, or has a question."""
        if self._process is None:
            self._start()
        while self._process.poll() is None:
            progress(0, 0)
            if self._guard is None:
                time.sleep(0.02)
                continue
            asked = self._guard.question(0.02)
            if asked is not None:
                answer = self._settled(asked)
                if not answer:
                    return asked
                self._guard.answer(answer)
        return self._process.returncode

    def _start(self) -> None:
        options: dict = {"start_new_session": True}
        if sys.platform == "win32":
            options = {"creationflags": subprocess.CREATE_NO_WINDOW}
        self._process = process = subprocess.Popen(
            self._command, shell=isinstance(self._command, str), env=self._environment, **options,
            stdin=subprocess.DEVNULL if self._text is None else subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self._reader = threading.Thread(
            target=lambda: self._pieces.extend(iter(lambda: process.stdout.read1(65536), b"")), daemon=True
        )
        self._reader.start()
        if self._text is not None:
            threading.Thread(target=_give, args=(process.stdin, self._text), daemon=True).start()

    def end(self) -> None:
        """End it, with all that it started."""
        if self._process is not None:
            _end(self._process, None if self._guard is None else self._guard.close)

    def output(self) -> str:
        if self._reader is not None:
            self._reader.join(1.0)  # (a program it left behind may hold its output open)
            if not self._reader.is_alive():
                self._process.stdout.close()
        said = _decoded(b"".join(self._pieces))
        # (A shell's error message shows the line, which the functions stand in.)
        return said if self._guard is None else said.replace(self._guard.functions, "")


class _Asks:
    """The questions before the commands of a cell delete files: nothing brings
    them back."""

    def __init__(self, parent) -> None:
        self._parent = parent
        self._number = 0  # of questions until now
        self._always = ""  # the answer for all further ones, once it was given for all
        self._run_all = False
        self._moved: list[Path] = []
        self._alone = True

    def begin(self, script: str) -> None:
        """The next command of the cell."""
        self._moved = []
        # Whether the command does nothing else.
        self._alone = re.fullmatch(r"\s*@?\w+\s[^;&|\n()`]*", script.rstrip()) is not None

    def may_run(self, lines: list[str]) -> bool:
        """Of a command that cannot ask on its way."""
        if not self._run_all:
            self._number += 1
            may, self._run_all = ask_to_run(lines, self._parent, again=self._number > 1)
            return may
        return True

    def without_a_question(self, found: disk_deletion.Deletion) -> str:
        """The answer where nobody has to be asked, else ""."""
        if not found.paths:
            return "delete"  # nothing of it is there, or it is a folder without -r: rm says so
        refused = disk_deletion.refusal(found)
        if refused:
            raise disk_deletion.NotDeleted(self._ended(refused))
        if not self._always or (self._always == "trash" and not found.trash):
            return ""
        return self._done(found, self._always)

    def __call__(self, found: disk_deletion.Deletion) -> str:
        """Ask, and move them to the Trash if that is the answer."""
        self._number += 1
        answer, for_all = ask_to_delete(found, self._parent, again=self._number > 1)
        if not answer:
            raise disk_deletion.NotDeleted(
                "Nothing was deleted." if self._alone else self._ended(f"Not deleted: {disk_deletion.named(found.paths)}.")
            )
        if for_all:
            self._always = answer
        return self._done(found, answer)

    def _done(self, found: disk_deletion.Deletion, answer: str) -> str:
        if answer == "trash":
            for path in found.paths:
                if os.path.lexists(path) and QFile.moveToTrash(str(path))[0]:  # (one may be in another)
                    self._moved.append(path)
            stay = [path for path in found.paths if os.path.lexists(path)]
            if stay:
                raise disk_deletion.NotDeleted(
                    self._ended(f"Could not be moved to the Trash, and still there: {disk_deletion.named(stay)}.")
                )
        return answer

    def _ended(self, text: str) -> str:
        return text if self._alone else f"{text} The command was ended there."

    def moved(self) -> str:
        """What to say of the Trash."""
        return f"Moved to the Trash: {disk_deletion.named(self._moved)}\n" if self._moved else ""


def ask_before_it_starts(script: str, shell: str, asks: _Asks, *, guarded: bool) -> bool:
    """For what cannot ask on its way (disk_deletion.unseen). True: it is done
    already, by the Trash. NotDeleted: it is not to run."""
    found = disk_deletion.windows_deletion(script) if shell == "cmd" else None
    if found is not None:
        return bool(found.paths) and (asks.without_a_question(found) or asks(found)) == "trash"
    lines = disk_deletion.unseen(script, shell=shell, guarded=guarded)
    if lines and not asks.may_run(lines):
        raise disk_deletion.NotDeleted("The command was not run.")
    return False


def ask_to_delete(found: disk_deletion.Deletion, parent, *, again: bool = False) -> tuple[str, bool]:
    """The question: "delete", "trash" or "" (Cancel, and Esc). ``again``: the
    cell asked before, so one answer can be for all that follow."""
    box = QMessageBox(QMessageBox.Icon.Warning, "athina console", "Delete this from your disk for good?", parent=parent)
    command = found.words[0] if len(found.words) == 1 else shlex.join(found.words)
    box.setInformativeText(
        f"{disk_deletion.described(found.paths)}\n\n"
        f"The command: {command if len(command) <= 300 else command[:299] + '…'}\nUndo() does not bring files back."
    )
    same = _same_for_all(box, "The same for all other files of this cell") if again else None
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    trash = box.addButton("Move to Trash", QMessageBox.ButtonRole.AcceptRole) if found.trash else None
    delete = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    run_dialog(box)
    clicked = box.clickedButton()
    answer = "delete" if clicked is delete else "trash" if trash is not None and clicked is trash else ""
    return answer, bool(answer) and same is not None and same.isChecked()


def _same_for_all(box: QMessageBox, text: str) -> QCheckBox:
    tick = QCheckBox(text)
    box.setCheckBox(tick)
    return tick


def ask_to_run(lines: list[str], parent, *, again: bool = False) -> tuple[bool, bool]:
    """The question where athina cannot tell which files a command deletes, and
    whether the answer is for the others of the cell too (``again``)."""
    box = QMessageBox(QMessageBox.Icon.Warning, "athina console", "Run a command that deletes files?", parent=parent)
    shown = [line if len(line) <= 160 else f"{line[:159]}…" for line in lines[:6]]
    if len(lines) > 6:
        shown.append(f"and {len(lines) - 6} more lines")
    box.setInformativeText(
        "\n".join(shown) + "\n\nathina cannot tell before which files it deletes. Undo() does not bring them back."
    )
    same = _same_for_all(box, "Run all others of this cell too") if again else None
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    run = box.addButton("Run", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    run_dialog(box)
    may = box.clickedButton() is run
    return may, may and same is not None and same.isChecked()


def _decoded(output: bytes) -> str:
    """What a command wrote: UTF-8, but for Windows' own commands (``dir``),
    which write in the code page of old consoles."""
    try:
        text = output.decode()
    except UnicodeDecodeError:
        text = output.decode("oem" if sys.platform == "win32" else "utf-8", errors="replace")
    return text.replace("\r\n", "\n")


def _give(stream, text: str) -> None:
    with suppress(OSError):
        stream.write(text.encode())
        stream.close()


def _end(process: subprocess.Popen, once_told=None) -> None:
    """End a command with all that it started. ``once_told`` is called when it
    knows, before it is waited for."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return
    for how in (signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, how)
        if once_told is not None:
            once_told()
        with suppress(subprocess.TimeoutExpired):
            process.wait(1.0)
            return


# ----------------------------------------------------------------- the shell
class WaveNames(dict):
    """The names Tab knows: the variables, and the datasets of the current data
    folder (which the namespace finds only when asked), a point of each: the
    names in it are the same, and a stack is not copied to look them up."""

    def __init__(self, console, variables: dict | None = None) -> None:
        super().__init__()
        self._console = console
        self._variables = console.locals if variables is None else variables

    def keys(self):
        return {
            *dict.keys(self._variables), *console_suggestions.wave_names(self._console),
            *(macro.name for macro in self._console.macros()), *self._console.later_commands,
        }

    def __iter__(self):
        return iter(self.keys())

    def __contains__(self, name) -> bool:
        return name in self.keys()

    def __getitem__(self, name):
        names = self._variables
        if dict.__contains__(names, name):
            return names[name]
        wave = console_suggestions.stand_in(self._console, name)
        if wave is None and self._console.macro_named(name) is not None:
            return print  # (a function, as the macro is: its file does not run for Tab)
        return names[name] if wave is None else wave

    def get(self, name, otherwise=None):
        try:
            return self[name]
        except KeyError:
            return otherwise


class _Automagic(AutoMagicChecker):
    """IPython takes ``timeit x`` without the % for ``%timeit x``, but a
    dataset's name never for a command, and those about the disk need their %
    or !: ``mkdir raw`` is about the experiment (folder_commands), and ``cp - cm``
    copied a file where athina's users subtract two images. (``every``: those
    too, as an existing notebook has them.)"""

    def __init__(self, console, *, every: bool = False, **settings) -> None:
        super().__init__(**settings)
        self._console = console
        self._with_percent = set() if every else _WITH_PERCENT

    def check(self, line_info):
        name = line_info.ifun.split(".", 1)[0]
        if name in _DATA_FOLDERS and line_info.the_rest.lstrip().startswith("("):
            return None  # athina's ls(), in a notebook too
        if name in self._with_percent or self._console.find_wave(name) is not None:
            return None
        return super().check(line_info)


_DATA_FOLDERS = {"cd", "ls", "pwd"}
_WITH_PERCENT = {
    *folder_commands.COMMANDS, "cat", "less", "more", "man", "ln", "ldir", "lf", "lk", "lx",
    "system", "sx", "sc", "run", "load", "save", "edit",
}


def know_the_waves(shell, console, variables: dict | None = None) -> None:
    """Tab in ``shell`` offers the waves of ``console``, and none of them is
    taken for a command."""
    shell.Completer.use_jedi = False  # it works things out to know their type
    shell.Completer.namespace = shell.Completer.global_namespace = WaveNames(console, variables)
    filters = shell.prefilter_manager
    for checker in list(filters.checkers):
        if isinstance(checker, AutoMagicChecker):
            filters.unregister_checker(checker)
    filters.register_checker(
        _Automagic(console, every=variables is not None, shell=shell, prefilter_manager=filters, parent=filters)
    )


class OnWaves:
    """What athina's console changes in a shell of IPython (a mixin): its cells
    are commands of ``console``, a WaveConsole whose names they use."""

    console = None
    around_cell = staticmethod(nullcontext)  # what athina does once per command
    window = None  # for questions and Cancel
    _inside = False
    _on_one_line: list[bool] = []  # whether another statement follows on its line
    _plots_chosen = False
    _timed = False  # a cell with %%time
    _asks: _Asks | None = None  # the questions of this cell, before files are deleted

    # ................................................ athina's process stays
    def init_ipython_dir(self, _ipython_dir) -> None:
        self.ipython_dir = str(ipython_directory())

    def init_profile_dir(self, _profile_dir) -> None:
        self.profile_dir = ProfileDir.create_profile_dir(str(ipython_directory() / "profile"))

    def init_sys_modules(self) -> None:
        """``__main__`` stays athina."""

    def init_environment(self) -> None:
        """Colors for terminals, for every program athina starts."""

    # ................................................................ names
    def use(self, console) -> None:
        """Work on the names of ``console``."""
        self.console = console
        know_the_waves(self, console)
        self.input_transformers_cleanup.extend([_PASTED, self._folder_commands])
        console.folder_commands.prompt_tells = True
        self.user_ns_hidden.update({name: dict.get(console.locals, name) for name in console.command_names()})
        self.user_ns_hidden.update(console.later_commands)
        scripts = None
        with suppress(KeyError):  # (no .get: since IPython 9.15 this loads it)
            scripts = self.magics_manager.registry["ScriptMagics"]
        for name in ("bash", "sh", "zsh"):
            self.register_magic_function(self._script(name), "cell", name)
        if scripts is not None:  # %%script bash, and %%cmd on Windows
            self._own_script = scripts.shebang

            @functools.wraps(scripts.shebang)
            def script(line, cell):
                return self._any_script(line, cell)

            scripts.shebang = script
            self.register_magic_function(script, "cell", "script")

    def _folder_commands(self, lines: list[str]) -> list[str]:
        """``mkdir raw``, ``cd raw`` ... in a cell: about the experiment."""
        if self.console is None:
            return lines
        return folder_commands.translated("".join(lines), self.console.is_taken).splitlines(keepends=True)

    def suggest(self, before: str) -> tuple[int, list[str]]:
        """What Tab can complete before the cursor: IPython's own suggestions
        (names, % commands, files in quotes), data in the quotes of W("…") and
        cd("…"), and after ! programs and files."""
        line = before.rpartition("\n")[2]
        if self.console is None:
            return len(before), []
        line = console_suggestions.last_of(line)
        others = len(before) - len(line)
        found = (
            console_suggestions.data_path(self.console, line)
            or console_suggestions.folder_command(self.console, line)
            or console_suggestions.shell(line)
        )
        if found is None:
            # (IPython takes cp - np.me for its command cp, with files after it.)
            first = re.match(r"\s*([^\W\d]\w*)\s", line)
            is_name = first and (first[1] in folder_commands.COMMANDS or self.console.is_taken(first[1]))
            whole = f"_={line.lstrip()}" if is_name else line
            typed, names = self.complete(None, whole, len(whole))
            start = len(line) - len(typed)
            names = [*console_suggestions.folder_command_names(self.console, line), *names]
            if names and all(name.startswith(".") for name in names) and typed.startswith("."):
                start, names = start + 1, [name[1:] for name in names]  # w1.me: mean, not .mean
            plain = [name for name in names if not name.startswith("%")]
            if plain and not line[start:].startswith("%"):
                names = plain  # xm: xmcd, not %xmode between them
            found = start, sorted(dict.fromkeys(names), key=lambda name: name.startswith("%%"))
        return others + found[0], found[1]

    def reset(self, *args, **kwargs) -> None:
        """%reset takes every name away, and with them athina's commands."""
        super().reset(*args, **kwargs)
        if self.console is not None:
            self.console.install_names()

    # ................................................................ cells
    # (wraps: the kernel asks for the signature, and gives what it accepts)
    @functools.wraps(InteractiveShell.run_cell)
    def run_cell(self, raw_cell, *args, **kwargs):
        if self._inside:  # (a cell that runs another: %rerun, %%capture)
            before, self._timed = self._timed, _is_timed(raw_cell)
            try:
                return super().run_cell(raw_cell, *args, **kwargs)
            finally:
                self._timed = before
        with self._as_command(raw_cell):
            return super().run_cell(raw_cell, *args, **kwargs)

    @functools.wraps(InteractiveShell.run_cell_async)
    async def run_cell_async(self, raw_cell, *args, **kwargs):
        if self._inside:
            return await super().run_cell_async(raw_cell, *args, **kwargs)
        with self._as_command(raw_cell):  # one with "await"
            return await super().run_cell_async(raw_cell, *args, **kwargs)

    async def run_ast_nodes(self, nodelist, *args, **kwargs):
        """(``a = w1; a += 1`` is one line.)"""
        before = self._on_one_line
        self._on_one_line = [one.end_lineno == after.lineno for one, after in zip(nodelist, nodelist[1:])]
        try:
            return await super().run_ast_nodes(nodelist, *args, **kwargs)
        finally:
            self._on_one_line = before

    async def run_code(self, *args, **kwargs):
        """One statement of the cell. What a line changes is stored as it
        ends, as on the command line."""
        goes_on = bool(self._on_one_line) and self._on_one_line.pop(0)
        failed = await super().run_code(*args, **kwargs)
        if self._inside and not goes_on:
            try:
                self.console.line_done()
            except Exception:  # what it changed cannot be stored
                self.showtraceback()
                return True
        return failed

    def showtraceback(self, *args, **kwargs):
        error = sys.exc_info()[1]
        super().showtraceback(*args, **kwargs)
        print(self.console.name_taken(error), end="", file=sys.stderr)

    def transform_ast(self, node):
        """``%%time`` runs the lines of its cell in one piece: a line that ends
        is told there too (the cell gave other numbers with it than without)."""
        node = super().transform_ast(node)
        if self._timed and isinstance(node, ast.Module):
            lines = node.body[:1]
            for before, after in zip(node.body, node.body[1:]):
                if before.end_lineno != after.lineno and not isinstance(before, (ast.Import, ast.ImportFrom)):
                    ended = ast.parse("get_ipython().console.line_done()").body[0]
                    lines.append(ast.increment_lineno(ended, before.end_lineno - 1))
                lines.append(after)
            node.body = lines
        return node

    @contextmanager
    def _as_command(self, cell: str):
        """One cell, one command of athina's console: one step for Undo."""
        self._inside = True
        self._asks = _Asks(self.window)
        self._timed = _is_timed(cell)
        here = "" not in sys.path
        if here:
            sys.path.append("")  # a module of the user's in %cd's folder
        keyboard = sys.stdin
        try:
            with open(os.devnull, encoding="utf-8") as sys.stdin, _last_result(), self._plots_here(), self.around_cell():
                with self.console.command(str(cell)):
                    yield
        finally:
            sys.stdin = keyboard
            if here:
                with suppress(ValueError):
                    sys.path.remove("")
            self._inside = self._timed = False
            self._asks = None  # "the same for all" is for this cell
            self._forget_large_results()

    def _forget_large_results(self) -> None:
        """Out keeps every result: ten looks at a stack of 1 GB were 10 GB."""
        results = dict.get(self.user_ns, "_oh")
        for number, value in list(results.items()) if isinstance(results, dict) else ():
            if _nbytes(value) > KEPT_RESULT_BYTES:
                del results[number]
                dict.pop(self.user_ns, f"_{number}", None)
        for name in ("__", "___"):
            if _nbytes(dict.get(self.user_ns, name)) > KEPT_RESULT_BYTES:
                dict.__setitem__(self.user_ns, name, "")
                setattr(self.displayhook, name, "")

    @contextmanager
    def _plots_here(self):
        """Plots of matplotlib come into the console, until ``%matplotlib qt``
        (say) wants windows."""
        if self._plots_chosen or os.environ.get("MPLBACKEND") not in (None, "", _INLINE):
            yield
            return
        if "matplotlib" in sys.modules:
            self._plots_chosen = True
            plots_into(self)
            yield
            return
        with _environment({"MPLBACKEND": _INLINE}):  # read as matplotlib is imported
            yield
        self._plots_chosen = "matplotlib" in sys.modules

    # ....................................................... the outer world
    def system(self, cmd: str) -> None:
        """``!cmd``."""
        self.user_ns["_exit_code"] = self._command(self.var_expand(cmd, depth=1))

    system_piped = system_raw = system

    def getoutput(self, cmd: str, split: bool = True, depth: int = 0):
        """``files = !ls``."""
        output = self._output(self.var_expand(cmd, depth=depth + 1))[1]
        return SList(output.splitlines()) if split else LSString(output)

    def _command(self, command, text: str | None = None) -> int:
        code, output = self._output(command, text)
        print(output, end="" if output.endswith("\n") or not output else "\n")
        return code

    def _output(self, command, text: str | None = None) -> tuple[int, str]:
        if isinstance(command, str) and command.rstrip().endswith("&"):
            raise OSError("A command cannot run in the background here: leave out the &.")
        return run_command(command, self.window, text=text, asks=self._asks)

    def _script(self, name: str):
        def run(line: str, cell: str) -> None:
            code = self._command([name, *line.split()], cell)
            if code:
                raise RuntimeError(f"{name} ended with code {code}")

        run.__doc__ = f"Run the cell with {name}."
        return run

    def _any_script(self, line: str, cell: str):
        """IPython's %%script, which asks too before a shell deletes files."""
        shell = disk_deletion.shell_of(line)
        if shell is not None:
            asks = self._asks or _Asks(self.window)
            asks.begin(cell)
            if ask_before_it_starts(cell, shell, asks, guarded=False):
                print(asks.moved(), end="")
                return None
        return self._own_script(line, cell)

    def hint(self, before: str) -> tuple[str, str] | None:
        if self.console is None:
            return None
        return console_hints.python(self.console, before, magic=self._magic_text)

    def _magic_text(self, name: str, is_cell: bool) -> str | None:
        magic = self.find_cell_magic(name) if is_cell else self.find_line_magic(name)
        return None if magic is None else inspect.getdoc(magic)

    def ask_yes_no(self, prompt: str, default: str | None = None, interrupt=None) -> bool:
        buttons = QMessageBox.StandardButton
        text = re.sub(r"\s*\([yY]/\[?[nN]\]?\)\??\s*$", "", str(prompt))
        chosen = QMessageBox.question(
            self.window, "athina console", text, buttons.Yes | buttons.No,
            buttons.Yes if default == "y" else buttons.No,
        )
        return chosen == buttons.Yes


def _is_timed(cell) -> bool:
    return re.match(r"\s*%%time\b", str(cell)) is not None


def plots_into(shell, instead_of: tuple = ("", "agg")) -> None:
    """matplotlib is loaded already: by athina, for its color maps, or by another
    shell of IPython, which had the plots (the console before New or Open, whose
    next one had none; a notebook). Now ``shell`` shows its own, unless someone
    has chosen another way than ``instead_of``, such as windows."""
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        if instead_of:
            matplotlib.use(_INLINE)
        return
    chosen = dict.__getitem__(matplotlib.rcParams, "backend")  # (rcParams["backend"] would choose one now)
    chosen = chosen.lower() if isinstance(chosen, str) else ""
    if chosen not in ("inline", _INLINE):
        if chosen not in instead_of:
            return
        activate_matplotlib(_INLINE)
    from matplotlib_inline import backend_inline

    if backend_inline.flush_figures not in shell.events.callbacks["post_execute"]:
        backend_inline.configure_inline_support.current_backend = "unset"  # or it gets no pictures
        backend_inline.configure_inline_support(shell, _INLINE)


def _plot_settings(now):
    """Put ``now`` in the place of ``%config InlineBackend``, one for the whole
    process, and give what was there: the console and a notebook have their own.
    (``figure_format = 'svg'`` in the console changed the notebook's plots.)"""
    module = sys.modules.get("matplotlib_inline.config")
    if module is None:
        return None
    before = module.InlineBackend._instance
    for kind in module.InlineBackend._walk_mro():
        kind._instance = now
    return before


@contextmanager
def _last_result():
    """``_`` is IPython's last result. It leaves it as it is while Python has a
    ``_`` for every module, and Python's own command line makes one."""
    before = builtins.__dict__.pop("_", None)
    try:
        yield
    finally:
        if before is not None:
            builtins.__dict__["_"] = before


def _nbytes(value) -> int:
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (list, tuple)) and len(value) < 1000:
        return sum(_nbytes(item) for item in value)
    size = getattr(getattr(value, "values", None), "nbytes", 0)
    return size if isinstance(size, int) else 0


_SHELLS = (InteractiveShell, ZMQInteractiveShell, InProcessInteractiveShell)


class AthinaShell(OnWaves, InProcessInteractiveShell):
    """IPython's shell inside athina."""

    _settings_of_plots = None

    @classmethod
    def instance(cls, *args, **kwargs):
        """One of its own: the shell of the process, which IPython hands to
        whoever asks, may be that of athina's Jupyter kernel."""
        return cls(*args, **kwargs)

    @contextmanager
    def _as_command(self, cell: str):
        before = [kind._instance for kind in _SHELLS]
        for kind in _SHELLS:
            kind._instance = self  # for get_ipython(), and so for plots
        others = _plot_settings(self._settings_of_plots)
        try:
            with super()._as_command(cell):
                yield
        finally:
            self._settings_of_plots = _plot_settings(others)
            for kind, one in zip(_SHELLS, before):
                kind._instance = one


class _Client(QtInProcessKernelClient):
    def _dispatch_to_kernel(self, msg) -> None:
        """A cell with "await" is left where it is when its loop stops: at
        ``loop.stop()``, or at Ctrl+C in the terminal athina was started from.
        It ends here, or it would be "still running" for good, and athina could
        not end."""
        kernel = self.kernel
        kernel.task = None
        try:
            super()._dispatch_to_kernel(msg)
        except (KeyboardInterrupt, Exception):  # (of the loop: ipykernel 6 has an AttributeError)
            if kernel.task is None or kernel.task.done():
                raise
            kernel.task.cancel()
            with suppress(asyncio.CancelledError):
                kernel.task.get_loop().run_until_complete(kernel.task)
            self.shell_channel.call_handlers_later(self.session.recv(kernel.shell_stream, copy=False)[1])


class _Kernel(InProcessKernel):
    task = None  # what runs the cell

    def _initialize_thread_hooks(self) -> None:
        """(ipykernel 6 changed Python's Thread for each console, for good.)"""

    async def dispatch_shell(self, *args, **kwargs):
        self.task = asyncio.current_task()
        return await super().dispatch_shell(*args, **kwargs)

    @default("shell_class")
    def _default_shell_class(self):
        return AthinaShell

    async def do_execute(self, *args, **kwargs):
        """(ipykernel 7 asks the thread of its shell channel, for a cell with
        "await"; inside a program there is none.)"""
        if getattr(self, "shell_channel_thread", self) is not None:
            return await super().do_execute(*args, **kwargs)
        self.shell_channel_thread = SimpleNamespace(parent_thread=None)
        try:
            return await super().do_execute(*args, **kwargs)
        finally:
            self.shell_channel_thread = None


class _Manager(QtInProcessKernelManager):
    client_class = f"{__name__}._Client"
    console = None

    def start_kernel(self, **_options) -> None:
        self.kernel = _Kernel(
            parent=self, session=self.session, user_ns=self.console.locals, _darwin_app_nap=False
        )
        self.kernel.shell.use(self.console)


# ---------------------------------------------------------------- the widget
class IPythonPane(QtInProcessRichJupyterWidget):
    """The console widget of IPython on the names of ``console``."""

    typed = pyqtSignal()  # a key, or the cursor went elsewhere

    def __init__(self, console, parent=None, *, around_cell=nullcontext) -> None:
        super().__init__(parent=parent)
        from IPython import __version__ as version

        self.banner = _BANNER.format(version=version)
        # There is no other process to stop or to start again.
        self.custom_interrupt = self.custom_restart = True
        self.custom_interrupt_requested.connect(self._interrupt)
        self._shown_colors = None
        self._shown_folder = ""
        self._for_the_first_prompt = ""  # a command that came before it
        with suppress(AttributeError):  # by this it knows a line that is typed, to color it, and to copy it without the prompt
            self._highlighter._ipy_prompt_re = re.compile(
                rf"^({re.escape(self.other_output_prefix)})?((?:root\b.*? )?[ \t]*In \[\d+\]: |[ \t]*\ \ \ \.\.\.+: )"
            )
        self.font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        settings = Config()
        settings.HistoryManager.hist_file = (
            ":memory:" if os.environ.get(SETTINGS_FILE_ENV) else str(_made(ipython_directory()) / "history.sqlite")
        )
        manager = _Manager(config=settings)
        manager.console = console
        manager.start_kernel(show_banner=False)
        self.shell = manager.kernel.shell
        self.shell.window, self.shell.around_cell = self, around_cell
        self.kernel_manager = manager
        client = manager.client()
        client.start_channels()
        client.allow_stdin = False  # input() says that nobody can answer (start_channels allows it)
        self.kernel_client = client
        self.setFocusProxy(self._control)  # what is typed goes into the text
        for action in (self.export_action, self.print_action):  # Ctrl+S is athina's Save, and two of it are none
            action.setShortcut(QKeySequence())
        self._control.cursorPositionChanged.connect(self.typed)
        self.tab = TabCircle(self, self.shell.suggest, self._replace_before_cursor, self._word_place)
        self._stop = _Stop(manager, client)
        self.destroyed.connect(self._stop)
        delete_before_exit(self)
        self.follow_appearance()
        _leave_a_folder_that_cannot_be_written()

    def _handle_kernel_info_reply(self, rep) -> None:
        rep["content"]["banner"] = ""  # IPython's own tips: _BANNER is enough
        super()._handle_kernel_info_reply(rep)

    def follow_appearance(self) -> None:
        """athina's light or dark colors."""
        colors = tokens()
        if colors == self._shown_colors:
            return
        self._shown_colors = colors
        self.set_default_style("linux" if is_dark() else "lightbg")
        self.style_sheet = _STYLE.format(
            plot_bg=colors.plot_bg, text=colors.text, accent=colors.accent, danger=colors.danger, muted=colors.muted
        )
        with suppress(Exception):  # (the names differ between versions)
            self.shell.colors = "linux" if is_dark() else "lightbg"

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.PaletteChange and getattr(self, "_shown_colors", None) is not None:
            self.follow_appearance()
        super().changeEvent(event)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() in _LEAVES_THE_LINE and hasattr(self, "tab"):
            self.tab.end()  # (the list stayed on the screen, also when the console was closed)
        return super().eventFilter(watched, event)

    # .............................................................. prompt
    def _make_in_prompt(self, number, *args, **kwargs) -> str:
        """``root:raw In [3]:``, with the data folder one is in."""
        prompt = super()._make_in_prompt(number, *args, **kwargs)
        console = getattr(getattr(self, "shell", None), "console", None)
        if console is None:
            return prompt
        self._shown_folder = where = console.folder_commands.text()
        where = where if len(where) <= FOLDER_LETTERS else f"root:…{where[6 - FOLDER_LETTERS :]}"
        return f'<span class="folder-prompt">{html_text(where)}</span> {prompt}'

    def follow_folder(self) -> None:
        """The data folder was changed elsewhere: in the Data Browser, or in
        the Igor mode."""
        last = self._previous_prompt_obj
        if last is None or self._executing or "\n" in self.input_buffer or self.shell.console is None:
            return  # (the next prompt tells)
        if self._shown_folder != self.shell.console.folder_commands.text():
            self._update_prompt(last.number)
            self._control.document().clearUndoRedoStacks()  # Undo is for what is typed, not for this

    def hint(self) -> tuple[str, str] | None:
        """What the command being typed takes and does (console_hints)."""
        place = None if self._executing else self._get_input_buffer_cursor_pos()
        return None if place is None else self.shell.hint(self.input_buffer[:place])

    # ................................................................. Tab
    def _event_filter_console_keypress(self, event) -> bool:
        """Tab goes through the suggestions in a circle; at the start of a line
        it indents, as before."""
        key, modifiers = event.key(), event.modifiers() & ~Qt.KeyboardModifier.ShiftModifier
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab) and not modifiers:
            cursor = self._control.textCursor()
            before = self._get_input_buffer_cursor_line()
            if before is not None and not cursor.hasSelection():
                line = before[: self._get_input_buffer_cursor_column()]
                if line.strip() and self.tab.press(line, 1 if key == Qt.Key.Key_Tab else -1):
                    return True
        elif key == Qt.Key.Key_Escape and self.tab.cancel(
            (self._get_input_buffer_cursor_line() or "")[: self._get_input_buffer_cursor_column()]
        ):
            return True
        elif key not in SILENT_KEYS:
            self.tab.end()
        return super()._event_filter_console_keypress(event)

    def _replace_before_cursor(self, count: int, text: str) -> None:
        cursor = self._control.textCursor()
        cursor.beginEditBlock()
        cursor.movePosition(QTextCursor.MoveOperation.Left, QTextCursor.MoveMode.KeepAnchor, count)
        cursor.insertText(text)
        cursor.endEditBlock()
        self._control.setTextCursor(cursor)

    def _word_place(self, count: int) -> tuple[QPoint, int]:
        cursor = self._control.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Left, QTextCursor.MoveMode.MoveAnchor, count)
        place = self._control.cursorRect(cursor)
        return self._control.viewport().mapToGlobal(place.topLeft()), place.height()

    def put(self, text: str) -> None:
        """A command in place of what is on the command line; once the first
        prompt is there, which would clear it."""
        if self._previous_prompt_obj is None:
            self._for_the_first_prompt = text
            return
        self.input_buffer = text
        self._control.setFocus()

    def _show_interpreter_prompt(self, number=None) -> None:
        super()._show_interpreter_prompt(number)
        if self._for_the_first_prompt and self._previous_prompt_obj is not None:
            self.input_buffer, self._for_the_first_prompt = self._for_the_first_prompt, ""
            self._control.setFocus()

    def insert(self, text: str) -> None:
        """Put a command on the line that is being typed."""
        line = self.input_buffer
        self.input_buffer = f"{line} {text}" if line and not line[-1].isspace() and line[-1] not in "(;,=[{" else line + text
        self._control.setFocus()

    @staticmethod
    def _interrupt() -> None:
        """Ctrl+C. Keys arrive while a cell runs only where it lets the windows go
        on, in matplotlib's ``plt.pause``. That waits for the signal of a
        terminal's Ctrl+C too, and ends with KeyboardInterrupt in the cell."""
        if signal.getsignal(signal.SIGINT) not in (signal.default_int_handler, signal.SIG_DFL, signal.SIG_IGN, None):
            signal.raise_signal(signal.SIGINT)

    def shut_down(self) -> None:
        self._stop()


class _Stop:
    """End the shell's threads, once: with the console window, however it goes.
    (Not a method: the widget is gone when its ``destroyed`` tells.)"""

    def __init__(self, manager, client) -> None:
        self.parts = [manager, client]

    def __call__(self, *_args) -> None:
        if not self.parts:
            return
        (manager, client), self.parts = self.parts, []
        shell = manager.kernel.shell
        with suppress(Exception):
            client.stop_channels()
        with suppress(Exception):
            shell.console = None  # what follows clears the names of a shell
            shell.history_manager.end_session()
        with suppress(Exception):
            shell.history_manager.save_thread.stop()
        with suppress(Exception):
            shell.history_manager.db.close()  # (IPython 8 leaves it open)
        # Python's end kept every closed console for these, with all its arrays.
        for ends in (
            lambda: shell.atexit_operations, lambda: shell.history_manager.save_thread.stop,
            lambda: manager.kernel.iopub_thread.stop,
            lambda: shell.magics_manager.registry["ScriptMagics"].kill_bg_processes,
        ):
            with suppress(Exception):
                atexit.unregister(ends())
        for stream in (lambda: manager.kernel.stdout, lambda: manager.kernel.stderr):
            with suppress(Exception):
                _let_go(stream())
        # So did ipykernel 6, and whoever took sys.stdout in one of its cells
        # (_let_go): logging, or matplotlib as it was imported.
        gc.callbacks[:] = [one for one in gc.callbacks if getattr(one, "__self__", None) is not manager.kernel]
        manager.console = None
        with suppress(Exception):
            manager.kernel._underlying_iopub_socket.unobserve_all()
        # And its last error, which Python keeps for a debugger.
        error = getattr(sys, "last_traceback", None)
        if error is not None and error.tb_frame.f_locals.get("self") is shell:
            for name in ("last_type", "last_value", "last_traceback", "last_exc"):
                sys.__dict__.pop(name, None)
        with suppress(Exception):
            _let_tasks_end(manager.kernel.iopub_thread.io_loop.asyncio_loop)
        socket = manager.kernel._underlying_iopub_socket
        with suppress(Exception):
            manager.shutdown_kernel()
        with suppress(Exception):  # (left open, Python tells of it some time later, in the middle of something else)
            if "context" in socket._trait_values:
                socket.context.destroy(linger=0)


def _let_go(stream) -> None:
    """What print() wrote to in the cells, once their console is closed. A
    package loaded in a cell may keep it (matplotlib does, as the default of a
    function's argument), and with it the console and all its arrays."""
    stream.close()
    stream.write, stream.flush, stream.session = len, lambda: None, None


def _let_tasks_end(loop) -> None:
    """Those of a thread's event loop, before it stops (Python wrote "Task was
    destroyed but it is pending!" as athina ended)."""

    async def cancel() -> None:
        tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    if loop.is_running():  # (Python's own end has stopped it already)
        asyncio.run_coroutine_threadsafe(cancel(), loop).result(2.0)


@contextmanager
def _environment(values: dict[str, str]):
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _made(folder: Path) -> Path:
    with suppress(OSError):
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def _leave_a_folder_that_cannot_be_written() -> None:
    """An app started from the Dock is in ``/``, where ``!mkdir test`` fails."""
    try:
        usable = os.access(os.getcwd(), os.W_OK) and Path.cwd() != Path(Path.cwd().anchor)
    except OSError:  # the folder is gone
        usable = False
    if not usable:
        with suppress(OSError):
            os.chdir(Path.home())
