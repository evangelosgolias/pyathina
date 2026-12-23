"""What a command of the shell is about to delete on the disk, before it does.

``!rm -r data`` in the console is the shell's own: no Trash, no Undo(). What it
is going to delete cannot be read from its text, because the shell finds that out
on the way, through ``cd``, variables, patterns and loops. So the shell asks:
:class:`Guard` puts functions called ``rm``, ``unlink`` and the like in front of
the text. Each of them tells athina its words, as the shell has them, and
the folder it is in, and deletes only after the answer.

:func:`unseen` finds what no such function reaches, which is asked about in
general terms before the command starts: ``find -delete``, ``xargs rm``,
``sudo rm``, ``git clean``, ``rsync --delete``. On Windows, where ``del`` and ``rd``
are the shell's own, that is all of it, and :func:`windows_deletion` says what a
plain command deletes. A script that deletes, or ``shutil.rmtree`` in Python, is
not seen.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

WINDOWS = sys.platform == "win32"
_NAMES = ("rm", "unlink", "srm", "shred", "grm")  # (grm: that of GNU on a Mac)
_RM = f"(?i:{'|'.join(_NAMES)})"
COUNT_SECONDS = 0.5  # how long to count files (a folder in the cloud is slow)
MOST_TO_TRASH = 300  # files, one by one


class NotDeleted(Exception):
    """The user or athina said no. Said in one line, without a traceback."""

    def _render_traceback_(self) -> list[str]:  # IPython's name
        return [str(self)]


@dataclass
class Deletion:
    """What one ``rm`` deletes: ``paths`` that are there now. ``whole``: with
    folders and all that is in them. ``trash``: they can go to the Trash instead."""

    words: list[str]
    paths: list[Path] = field(default_factory=list)
    whole: bool = False
    trash: bool = True


# ----------------------------------------------------------- the shell asks
class Guard:
    """Lets each ``rm`` of a script ask before it deletes. What :meth:`in_front`
    gives goes in front of the script, ``environment`` to its shell. The questions
    and the answers go through pipes in a folder of their own; without athina at
    the other end nothing is deleted.

    The functions use nothing but what every shell has built in: a script may
    change its PATH. ``turn`` holds one empty line, which the one that asks takes
    out and puts back: several may run at once. (Each ``read`` is in a loop, as
    TMOUT or a signal can end it before there is an answer. The body is in round
    brackets: in curly ones ``rm x &`` did nothing at all in bash 3.2.)"""

    functions = (
        "_athina_asks() ( _athina_said=;"
        ' while [ -p "$_ATHINA/turn" ] && ! read -r _athina_said < "$_ATHINA/turn"; do :; done;'
        ' [ -p "$_ATHINA/question" ] || exit 1;'
        ' printf \'%s\\0\' "$#" "$(pwd -P)" "$@" > "$_ATHINA/question";'
        ' while [ -p "$_ATHINA/answer" ] && ! read -r _athina_said < "$_ATHINA/answer"; do :; done;'
        ' [ -p "$_ATHINA/turn" ] && printf \'\\n\' > "$_ATHINA/turn";'
        ' case $_athina_said in delete) command "$@";; trash) :;; *) exit 1;; esac ); '
        + " ".join(f'{name}() {{ _athina_asks {name} "$@"; }};' for name in (*_NAMES, "RM", "Rm"))  # (a Mac's disk knows no capitals)
        + " "
    )

    def __init__(self) -> None:
        self.folder = tempfile.mkdtemp(prefix="athina_")
        self.environment = {"_ATHINA": self.folder}
        self._pipes = {}
        for name in ("turn", "question", "answer"):
            path = os.path.join(self.folder, name)
            os.mkfifo(path, 0o600)
            # Open both ways: neither side waits for the other to open its end.
            self._pipes[name] = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        os.write(self._pipes["turn"], b"\n")
        self._read = b""

    @staticmethod
    def needed(script: str) -> bool:
        return not WINDOWS and re.search(rf"\b(?:{_RM})\b", script) is not None

    def in_front(self, command: str | list[str]) -> str:
        """The functions, for the script of the shell that ``command`` is or
        starts. They stand in its first line, so that the numbers in the shell's
        error messages stay right. But zsh goes on after an error in the first
        line, without them, and with -i a shell may know an alias rm."""
        if isinstance(command, str):
            return self.functions
        if not command[0].endswith("zsh") and not any(re.fullmatch(r"-\w*i\w*", word) for word in command[1:]):
            return self.functions
        return f"unalias {' '.join(_NAMES)} RM Rm 2>/dev/null || :\n{self.functions}\n"

    def question(self, seconds: float) -> Deletion | None:
        """What an ``rm`` in the script is about to delete; None when none has
        asked for so long."""
        end = time.monotonic() + seconds
        while True:
            with contextlib.suppress(BlockingIOError):
                self._read += os.read(self._pipes["question"], 65536)
            parts = self._read.split(b"\0")  # the number of words, the folder, the words
            if len(parts) > 1 and len(parts) >= int(parts[0]) + 3:
                last = int(parts[0]) + 2
                self._read = b"\0".join(parts[last:])
                return deletion([os.fsdecode(word) for word in parts[2:last]], os.fsdecode(parts[1]))
            if time.monotonic() > end:
                return None
            time.sleep(0.002)

    def answer(self, word: str) -> None:
        """``delete``, ``trash`` (it is there already) or anything else: no."""
        os.write(self._pipes["answer"], f"{word}\n".encode())

    def close(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)
        for pipe in self._pipes.values():
            os.close(pipe)
        self._pipes = {}


def deletion(words: list[str], folder: str) -> Deletion:
    """What ``words``, a call of rm as the shell makes it in ``folder``, deletes."""
    first, *words = words
    name = first.lower()  # RM is rm, on a Mac
    options = [word for word in words[: words.index("--")] if word.startswith("-")] if "--" in words else [
        word for word in words if word.startswith("-")
    ]
    whole = name in ("rm", "srm") and any(re.fullmatch(r"-\w*[rR]\w*|--r\w*", word) for word in options)
    found = Deletion([first, *words], whole=whole, trash=name in ("rm", "unlink"))
    parents: dict[str, str] = {}
    for word in words:
        path = os.path.join(folder, word)
        if not os.path.isabs(path):
            continue  # the folder it is in is gone: then so is this
        bare = path.rstrip("/") or "/"
        if not word or not os.path.lexists(bare):
            continue  # an option, or what is not there: rm says so itself
        link = os.path.islink(bare)
        if os.path.isdir(path) and (not link or word.endswith("/")):
            if not whole:
                continue  # rm says no to a folder
            if link or os.path.basename(bare) in ("", ".", ".."):
                # With the slash at its end a link stands for what it leads to.
                found.paths.append(Path(os.path.realpath(bare)))
                found.trash = False
                continue
        found.trash = found.trash and not link  # (the link is to go, not what it leads to)
        parent = os.path.dirname(bare)
        if parent not in parents:
            parents[parent] = os.path.realpath(parent)
        found.paths.append(Path(parents[parent], os.path.basename(bare)))
    found.paths = list(dict.fromkeys(found.paths))
    found.trash = found.trash and 0 < len(found.paths) <= MOST_TO_TRASH
    return found


def refusal(found: Deletion) -> str | None:
    """Why athina does not let it run at all: it is the home folder, a whole
    disk or a folder around them, or all that one sees in there."""
    if not found.whole:
        return None
    lost = next((path for path in found.paths if not path.is_symlink() and path.is_dir() and _must_stay(path)), None)
    for parent in islice(dict.fromkeys(path.parent for path in found.paths), 50):
        if lost is None and _must_stay(parent):
            with contextlib.suppress(OSError):
                seen = {name for name in os.listdir(parent) if not name.startswith(".")}
                if len(seen) > 1 and seen <= {path.name for path in found.paths if path.parent == parent}:
                    lost = parent
    if lost is None:
        return None
    return f"Not done: this would delete {lost}, and all that is in it. If you mean it, use a terminal."


def _must_stay(path: Path) -> bool:
    try:
        home = Path.home().resolve()
        # (samefile: /users/eva is /Users/eva on most Macs)
        if path == Path(path.anchor) or os.path.ismount(path) or any(os.path.samefile(path, one) for one in (home, *home.parents)):
            return True
        with os.scandir(path) as inside:  # /Volumes, which holds disks
            return any(one.is_dir(follow_symlinks=False) and os.path.ismount(one.path) for one in islice(inside, 200))
    except (OSError, RuntimeError):
        return False


# ------------------------------------------------- what cannot ask on its way
_PATH = r"[^\s\"';&|()=]*/"
_WORD = rf"[\"'\\]?(?:{_PATH})?{_RM}(?=[\s\"';&|)`]|$)"  # rm as a word, /bin/rm too
_BEGIN = rf"(?:^|(?<=[\s;&|(`{{=]))(?:{_PATH})?"  # of a program's name
# An option, with its value: xargs -n1 -I {} rm
_OPTION = r"(?:(?:-[a-zA-Z]|--[\w-]+)(?:\s+(?!-|\w+=|[\d.]+[smhd]?(?:\s|$))\S+)??|--[\w-]+=\S*|--(?=\s)|-(?![a-zA-Z](?:\s|$)|-)\S+)"
# What stands in one command, with the ; and | in its quotes and in $( ).
# (Each letter in one way only: else a long line takes for ever.)
_REST = r"(?:\\.|'[^']*'|\"(?:\\.|[^\"\\])*\"|\$\((?:[^()\n]|\([^()\n]*\))*\)|\$(?!\()|`[^`\n]*`|[^;|&\n\\'\"`$])"
# Where a command begins.
_FIRST = (
    r"(?:^|(?<=[;&|()`{!\"'])|(?<=\bdo\s)|(?<=\bif\s)|(?<=\bthen\s)|(?<=\belse\s)|(?<=\btime\s)|(?<=\bwhile\s)|(?<=\buntil\s))"
    r"[ \t]*(?:\w+=\S*[ \t]+)*"
)
_SHELL = rf"{_BEGIN}(?:ba|z|da|k|fi|c|tc)?sh\b"
_QUOTED = rf"(?:\"(?:\\.|[^\"\\])*?(?<![\w-]){_RM}\b|'[^']*?(?<![\w-]){_RM}\b)"  # a text with rm in it
_DRY = r"[^;&|\n]*?\s(?:--dry-run|-[a-zA-Z]*n[a-zA-Z]*)(?=[\s;&|]|$)"
# (time is a word of bash and zsh, and a program for the sh of Debian and Ubuntu.)
_RUNNERS = "sudo|doas|env|nice|ionice|nohup|timeout|gtimeout|caffeinate|command|exec|stdbuf|setsid|busybox|parallel|xargs|gxargs|arch|watch|srun" + (
    "|time" if "dash" in os.path.realpath("/bin/sh") else ""
)
_UNSEEN = re.compile(
    "|".join((
        rf"{_BEGIN}(?:{_RUNNERS})(?!\s+-[vV]\s)(?:\s+(?:{_OPTION}|\w+=\S*|[\d.]+[smhd]?(?=\s)))*?\s+{_WORD}",
        rf"{_FIRST}[\"']?{_PATH}{_RM}[\"']?(?=\s+\S)",
        rf"{_BEGIN}g?find\s{_REST}*?\s-(?:delete\b|(?:exec|execdir|ok|okdir)\s+{_WORD})",
        rf"{_BEGIN}fd(?:find)?\s{_REST}*?\s(?:-x|-X|--exec|--exec-batch)[\s=]+{_WORD}",
        rf"{_SHELL}(?:\s+-\S+(?:\s+\w+)??)*?\s+-\w*c\s*\$?{_QUOTED}",
        rf"{_BEGIN}ssh\s(?:[^\n;|&\"']{{0,400}}?\s{_WORD}|[^\n;|&]{{0,400}}?{_QUOTED})",
        rf"{_BEGIN}git(?:\s+-[cC]\s+(?!-)\S+|\s+-\S+)*\s+clean\b(?!{_DRY})",
        rf"{_BEGIN}rsync\b(?!{_DRY})[^;&|\n]*?\s--(?:del|delete(?:-\w+)*|remove-source-files)(?=[\s;&|]|$)",
    )),
    re.MULTILINE,
)
_ANY_RM = re.compile(rf"{_FIRST}{_WORD}", re.MULTILINE)
# What another program writes, or the lines that follow, are the script of a shell.
_FED = re.compile(
    rf"\|\s*(?:sudo\s+)?(?:{_SHELL}(?!\s+-\w*c)|{_BEGIN}ssh\b)|(?:{_SHELL}|{_BEGIN}ssh\b)[^\n|;&]{{0,400}}<<", re.MULTILINE
)
# The script that another shell is given in quotes, here or on another computer.
_INNER = re.compile(rf"(?:{_SHELL}[^\n|;&]{{0,400}}?\s-\w*c|{_BEGIN}ssh\b[^\n|;&]{{0,400}}?)\s*('[^']*'|\"(?:\\.|[^\"\\])*\")", re.MULTILINE)
_POWERSHELLS = r"(?:remove-item|ri|rm|rmdir|rd|del|erase)(?=[\s\"';})]|$)"
_OF_CMD = re.compile(
    r"(?im)(?:^|(?<=[\s&|(@\"]))(?:(?:del|erase)(?=[\s/\"]|$)|(?:rd|rmdir)\b[^&|\n]*?/s\b)"
    r"|\brobocopy\b[^&|\n]*?/(?:mir|purge|mov|move)\b"
    rf"|\b(?:powershell|pwsh)\b[^\n]*?[\s\"';{{(]{_POWERSHELLS}"
)
_OF_POWERSHELL = re.compile(rf"(?im)(?:^|(?<=[\s;|({{])){_POWERSHELLS}")
_REMARK = {"sh": r"(?m)^[ \t]*#.*$", "powershell": r"(?m)^[ \t]*#.*$", "cmd": r"(?im)^[ \t]*@?(?:rem\b|::).*$"}


def unseen(script: str, *, shell: str = "sh", guarded: bool = True) -> list[str]:
    """The lines of a script for ``shell`` (sh, cmd or powershell) that delete
    files and cannot ask on their way. ``guarded``: whether a :class:`Guard` is
    in front of it; if not, every ``rm`` is one of them."""
    script = re.sub(_REMARK[shell], "", script)
    if shell == "sh":
        script = re.sub(r"\\\n", " ", script)
    kinds = [_UNSEEN, {"cmd": _OF_CMD, "powershell": _OF_POWERSHELL}.get(shell)]
    if shell != "powershell" and (not guarded or _FED.search(script)):
        kinds.append(_ANY_RM)
    spans = [found.span() for kind in kinds if kind is not None for found in kind.finditer(script)]
    spans += [found.span() for found in _INNER.finditer(script) if shell == "sh" and _UNSEEN.search(found[1][1:-1])]
    lines, place = [], 0
    for line in script.split("\n") if spans else ():
        if line.strip() and any(start < place + len(line) and end > place for start, end in spans):
            lines.append(line.strip())
        place += len(line) + 1
    return lines


def shell_of(line: str) -> str | None:
    """Which kind of shell the program is that ``line`` starts, also as
    ``env bash`` or with IPython's options before it: sh, cmd, powershell; None
    for another program."""
    for word in line.split():
        name = re.split(r"[/\\]", word)[-1].casefold().removesuffix(".exe")
        if name in ("cmd", "powershell", "pwsh"):
            return "cmd" if name == "cmd" else "powershell"
        if re.fullmatch(r"(?:ba|z|da|k|fi|c|tc)?sh", name):
            return "sh"
    return None


def windows_deletion(command: str) -> Deletion | None:
    """What one plain ``del``, ``erase``, ``rd /s`` or ``rmdir /s`` deletes. None
    for all others, of which :func:`unseen` tells."""
    whole = re.sub(r"%(\w+)%", lambda found: os.environ.get(found[1], found[0]), command.strip())
    found = re.fullmatch(r"(?i)@?(del|erase|rd|rmdir)(?=[\s/])((?:\"[^\"]*\"|[^\"&|<>^%\n])*)", whole)
    if found is None:
        return None
    options, names = "", []
    for word in re.findall(r"(?:\"[^\"]*\"|[^\s\",;=])+", found[2]):
        if re.fullmatch(r"(?:/\w(?::[^\s/]+)?)+", word):
            options += word.casefold()
        else:
            names.append(word.replace('"', ""))
    folders = found[1].casefold() in ("rd", "rmdir")
    if not folders and "/s" in options:
        return None  # in every folder below
    if any(re.search(r"[*?]", name) and not re.search(r"(?:^|[\\/:])\*(?:\.\*)?$", name) for name in names):
        return None  # (*.tif takes .tiff along: Windows looks at short names too)
    result = Deletion([command.strip()], whole=folders)
    if folders and "/s" not in options:
        return result  # only empty ones
    for name in names:
        with contextlib.suppress(OSError):
            result.paths += [Path(os.path.abspath(one)) for one in _found_by_windows(name, folders)]
    result.trash = 0 < len(result.paths) <= MOST_TO_TRASH and all(path.is_dir() == folders for path in result.paths)
    return result


def _found_by_windows(name: str, folders: bool) -> list[str]:
    """One file or folder; ``*`` and ``*.*`` are all files."""
    folder, last = os.path.split(name)
    if last not in ("*", "*.*"):
        return [name] if os.path.lexists(name) else []
    return [os.path.join(folder, one) for one in sorted(os.listdir(folder or ".")) if os.path.isdir(os.path.join(folder, one)) == folders]


# ------------------------------------------------------------- how it is said
def _short(path: Path) -> str:
    """``~/data`` for a folder in the home folder."""
    with contextlib.suppress(OSError, RuntimeError, ValueError):
        if not WINDOWS:
            return f"~/{path.relative_to(Path.home().resolve())}"
    return str(path)


def described(paths: list[Path], most: int = 6) -> str:
    """The paths, one on a line, of a folder with how much is in it."""
    lines, ends = [], time.monotonic() + COUNT_SECONDS
    for path in paths[:most]:
        shown = _short(path)
        if path.is_symlink() or not path.is_dir():
            lines.append(shown)
            continue
        files, whole, closed = 0, True, []
        for _folder, _folders, names in os.walk(path, onerror=closed.append):
            files += len(names)
            if time.monotonic() > ends:
                whole = False
                break
        number = f"{'' if whole and not closed else 'more than '}{files:,} file{'' if files == 1 else 's'}"
        lines.append(f"{shown}{os.sep}  ({number if files or not closed else 'it cannot be read'})")
    if len(paths) > most:
        lines.append(f"and {len(paths) - most:,} more")
    return "\n".join(lines)


def named(paths: list[Path], most: int = 6) -> str:
    """The names in one line."""
    more = f" and {len(paths) - most:,} more" if len(paths) > most else ""
    return ", ".join(path.name or str(path) for path in paths[:most]) + more
