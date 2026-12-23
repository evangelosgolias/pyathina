"""ls, ll, cd, pwd, mkdir, rmdir, rm, mv and cp in the console's Python mode, as
in a shell, on the data folders and datasets of the experiment.

With ``!`` or ``%`` in front they are IPython's, about the disk (``!mkdir raw``,
``%cd ~/data``). A line is one of these commands when it begins with such a word
and goes on as in a shell: ``cd raw``, ``rm -r test1``, ``ls``. ``cp - cm``,
``ls = 3`` and ``cd("raw")`` are Python, and where a dataset or a variable has
the word as its name, all that can be Python is. This is looked at twice: before
the cell runs, and when it comes to the line (``cd scan1``, then ``cp``: there may
be a dataset cp in scan1).

:func:`translated` writes the commands of a cell as calls of ``CALL``, so that
they can stand among other lines, in a loop too (``mkdir run{k}``).
:class:`FolderCommands` does what they say. An error stops the cell: after a
``cd`` that failed, ``rm *`` would remove what is in another folder. What they
change is taken back by Undo(), with the rest of the cell.
"""

from __future__ import annotations

import codeop
import fnmatch
import keyword
import re
import shlex
from collections import ChainMap, Counter

import numpy as np

from pyathina.analysis import hide_copied_mark
from pyathina.experiment import BACKUP_SUFFIX, ExperimentFolder, ExperimentItem, format_size
from pyathina.formatting import composed

CALL = "_folder_command_"
# How each is typed, and what it does (the guide, and the help above the console).
COMMANDS = {
    "ls": ("ls [-l] [name …]", "The data folders and datasets here, in a folder (ls raw) or with a pattern (ls w*). On the disk: !ls."),
    "ll": ("ll [name …]", "As ls, with type, points and memory. On the disk: %ll."),
    "cd": ("cd folder", "Go to a data folder: cd raw, cd .., cd root:raw, cd - (the one before), cd (root). On the disk: %cd ~/data."),
    "pwd": ("pwd", "The data folder you are in. On the disk: %pwd."),
    "mkdir": ("mkdir [-p] name …", "New data folders (-p: raw/2026 with raw). On the disk: !mkdir."),
    "rmdir": ("rmdir folder …", "Remove data folders that are empty. On the disk: !rmdir."),
    "rm": ("rm [-r] name …", "Remove datasets, with -r data folders and all in them; Undo() brings them back. On the disk: !rm, which asks first."),
    "mv": ("mv name … folder  or  mv name newname", "Move datasets and data folders, or give one another name. On the disk: !mv."),
    "cp": ("cp [-r] name … folder  or  cp name newname", "Copy datasets, with -r data folders. On the disk: !cp."),
}
_OPTIONS = {"ls": "lahA1", "ll": "lahA1", "cd": "", "pwd": "", "mkdir": "p", "rmdir": "", "rm": "rRf", "mv": "", "cp": "rRa"}
_LONG = {"--recursive": "r", "--force": "f", "--parents": "p", "--all": "a"}
_WORD = re.compile(rf"({'|'.join(COMMANDS)})(?=\s|$)\s*(.*)", re.DOTALL)
# After the word: what goes on as Python. (ls | grep x is told what to do.)
_PYTHON = re.compile(r"=|\(|,|\+|\*\*|\*=|-\s|-=|/=|//|%|[&|<>]=|<<|>>|\^|@|!=|:=|:\s|[)\]}]")
_PATTERN = re.compile(r"[*?\[]")
_VALUE = re.compile(r"\{\{|\}\}|\{([^{}]+)\}|\$([^\W\d]\w*)")
# A line of IPython, where a statement begins.
_MAGIC = re.compile(r"\s*(?:[%!?]|[\w.,\s\[\]]*=\s*[%!])")
_MISSING = object()
MOST_NAMES = 6  # in a question


class FolderCommandError(Exception):
    """What a command cannot do. It is said in one line, without a traceback."""

    def _render_traceback_(self) -> list[str]:  # IPython's name
        return [str(self)]


# ------------------------------------------------------- which lines they are
def command_in(line: str, taken=lambda _name: False) -> str | None:
    """The command that ``line``, without its comment, is; None for Python.
    ``taken(name)``: whether a dataset or a variable has this name."""
    line = line.strip()
    found = _WORD.match(line)
    if found is None or _PYTHON.match(found[2]):
        return None
    name, rest = found.groups()
    python = _as_python(line)
    if python == "unfinished" or (python and taken(name)):
        return None
    if python and rest and name in ("cp", "mv"):
        # cp -cm or cp > 2 where there is no cp: Python says so. But cp * raw copies all.
        words = [word for word in rest.split() if not word.startswith("-")]
        if "*" not in words or len(words) < 2 or any(map(keyword.iskeyword, words)):
            return None
    return line


def _as_python(line: str) -> str:
    """What the line is as Python: "whole", "unfinished" (``cp * np.array([1,``)
    or "" (``cp w1 w2`` and ``cp -r raw old``)."""
    try:
        return "unfinished" if codeop.compile_command(line, symbol="single") is None else "whole"
    except (SyntaxError, ValueError, OverflowError):
        return ""


def translated(cell: str, taken=lambda _name: False) -> str:
    """``cell`` with its commands as calls of :data:`CALL`. The rest stays as
    it is, letter for letter."""
    if cell.lstrip().startswith("%%"):  # another language, or its lines come by themselves
        return cell

    def is_taken(name: str) -> bool:
        """Also in the cell itself: ``cp, cm = …``, ``def f(cp)``, ``Duplicate(w1, "cp")``."""
        # (a word in a comment is none of these)
        given = rf"\b{name}(?:\s*(?:=(?!=)|:=|,)|:)|[,(\[]\s*{name}\b|[\"']{name}[\"']|\b(?:as|def|for|import)\s+{name}\b"
        return taken(name) or re.search(given, code) is not None

    lines = cell.split("\n")
    code = "\n".join(line[: len(line) - len(_parts(line)[1])] for line in lines)
    calls = {}
    for number, line in enumerate(lines):
        new = _with_calls(line, is_taken)
        if new is not None:
            calls[number] = new
    begins = _begins(lines, calls) if calls else ()
    return "\n".join(calls[number] if number in begins else line for number, line in enumerate(lines))


def _with_calls(line: str, taken) -> str | None:
    """A line that begins with a command, with every command in it as a call."""
    indent = line[: len(line) - len(line.lstrip())]
    parts, comment = _parts(line[len(indent) :])
    if not parts or command_in(parts[0], taken) is None:
        return None
    commands = [(part, command_in(part, taken)) for part in parts]
    return indent + "; ".join(
        part.strip() if command is None else f"{CALL}({command!r})" for part, command in commands if part.strip()
    ) + (f"  {comment}" if comment else "")


def _parts(text: str) -> tuple[list[str], str]:
    """A line in the pieces between ``;`` and ``&&``, and its comment."""
    parts, start, quote, place = [], 0, "", 0
    while place < len(text):
        char = text[place]
        if quote:
            if char == "\\":
                place += 1
            elif char == quote:
                quote = ""
        elif char == "\\":  # it\'s
            place += 1
        elif char in "'\"":
            quote = char
        elif char == "#" and (place == 0 or text[place - 1].isspace()):
            return [*parts, text[start:place]], text[place:]
        elif char == ";" or text.startswith("&&", place):
            parts.append(text[start:place])
            place += 0 if char == ";" else 1
            start = place + 1
        place += 1
    return [*parts, text[start:]], ""


def _begins(lines: list[str], calls: dict[int, str]) -> set[int]:
    """The numbers of ``calls`` where a statement begins: not in the middle of a
    text in triple quotes or of brackets, nor after a line that ends with \\."""
    found, quote, depth, goes_on, shell = set(), "", 0, False, False
    for number, line in enumerate(lines):
        if shell or not (quote or depth or goes_on or number in calls) and _MAGIC.match(line):
            shell = line.endswith("\\")  # !mkdir a && \ and the next line are one command
            continue
        if number in calls and not (quote or depth or goes_on):
            found.add(number)
            line = calls[number]
        goes_on, place = False, 0
        while place < len(line):
            char = line[place]
            if char == "\\":
                goes_on = place == len(line) - 1
                place += 1
            elif quote:
                if line.startswith(quote, place):
                    place, quote = place + len(quote) - 1, ""
            elif char in "'\"":
                quote = char * 3 if line.startswith(char * 3, place) else char
                place += len(quote) - 1
            elif char == "#":
                break
            else:
                depth = max(0, depth + (char in "([{") - (char in ")]}"))
            place += 1
        if len(quote) == 1 and not goes_on:
            quote = ""  # a text in single quotes ends with its line
    return found


# --------------------------------------------------------------- what they do
class _Word(str):
    """A word of a command; ``plain``: without quotes, so that * is a pattern."""

    plain = True


def _words(text: str, value=None) -> list[_Word]:
    """The words of a command. ``value(inside)`` gives what stands for {inside}
    or $inside: it is part of one word whatever is in it, and no pattern."""
    words, now, quote, plain, place = [], None, "", True, 0

    def end() -> None:
        nonlocal now, plain
        if now is not None:
            word = _Word(now)
            word.plain = plain
            words.append(word)
        now, plain = None, True

    while place < len(text):
        char = text[place]
        if value is not None and (char in "{}" or (char == "$" and quote != "'")):
            found = _VALUE.match(text, place)
            if found is not None:
                said = value(found[1] or found[2]) if found[1] or found[2] else char
                now, plain, place = (now or "") + said, plain and not _PATTERN.search(said), found.end()
                continue
        if quote:
            if char == quote:
                quote = ""
            else:
                now += char
        elif char in "'\"":
            now, quote, plain = now or "", char, False
        elif char == "\\":  # my\ data
            place += 1
            if place == len(text):
                raise FolderCommandError(f"A command is one line, without \\ at its end: {text}")
            now, plain = (now or "") + text[place], False
        elif char.isspace():
            end()
        elif char in "|<>&`":
            raise FolderCommandError(f"{char} is for commands on the disk, with ! in front: !{text}")
        else:
            now = (now or "") + char
        place += 1
    if quote:
        raise FolderCommandError(f"A quote is not closed: {text}")
    end()
    return words


class FolderCommands:
    """The commands on the experiment of ``console``, a WaveConsole. ``ask``
    (a text; whether to go on) is called before much is removed."""

    def __init__(self, console) -> None:
        self.console = console
        self.ask = lambda _text: True
        self.prompt_tells = False  # where one is: cd need not say it
        self.before: str | None = None  # the folder one was in, for cd -
        self._at: str | None = None  # the one that was the current one at the last look

    def __call__(self, line: str, frame=None):
        """Run one command. ``frame``: where it stands, for the variables in it
        ({k} or $k). When its word is the name of something there by now, the
        line is Python after all, and its value is given back."""
        line = str(line)
        name = line.split()[0]
        self.notice()
        if frame is not None and self._is_a_name(name, frame) and _as_python(line) == "whole":
            return eval(line, frame.f_globals, _names_in(frame))
        words = _words(_with_braces(line), None if frame is None else self._value_in(name, frame))[1:]
        flags, args = self._options(name, words)
        try:
            self.console.session.between_actions(lambda: getattr(self, f"_{name}")(args, flags))
        except (KeyError, ValueError) as error:  # of the experiment: a backup, a name not allowed
            said = error.args[0] if isinstance(error, KeyError) and error.args else error
            raise FolderCommandError(f"{name}: {said}") from None
        return None

    def _is_a_name(self, name: str, frame) -> bool:
        for names in (frame.f_locals, frame.f_globals):
            if name in names:
                return not self.console.is_own_word(name, names[name])
        return self.console.is_taken(name)

    def _value_in(self, name: str, frame):
        """For {k}, {k + 1} and {k:02d}, as in an f-string, and for $k."""

        def value(inside: str) -> str:
            try:
                return str(eval("f" + repr("{" + inside + "}"), frame.f_globals, _names_in(frame)))
            except NameError as error:
                raise FolderCommandError(f"{name}: there is no variable {getattr(error, 'name', '') or inside}.") from None
            except Exception as error:
                raise FolderCommandError(f"{name}: {{{inside}}} cannot be worked out: {error}") from None

        return value

    def _options(self, name: str, words: list[_Word]) -> tuple[set[str], list[_Word]]:
        flags, args = set(), []
        for number, word in enumerate(words):
            if word == "--":
                args += words[number + 1 :]
                break
            letters = _LONG.get(word) or (word[1:] if word.plain and re.fullmatch(r"-[A-Za-z1]+", word) else "")
            if not letters:
                args.append(word)
                continue
            for letter in letters:
                if letter not in _OPTIONS[name]:
                    raise FolderCommandError(f"{name}: there is no -{letter} here. {COMMANDS[name][0]}")
                flags.add(letter.lower())
        return flags, args

    # ............................................................ the places
    @property
    def experiment(self):
        return self.console.experiment

    def _here(self) -> ExperimentFolder:
        return self.console.resolve_folder(".")

    def text(self, folder: ExperimentFolder | None = None, written=str) -> str:
        """Where a folder is, as in Igor: ``root:raw``."""
        folder, names = folder or self._here(), []
        while folder is not None:
            names.append(written(folder.name))
            folder = self._around(folder)
        return ":".join(reversed(names))

    def _around(self, folder: ExperimentFolder) -> ExperimentFolder | None:
        return self.experiment.get_folder(folder.parent_id) if folder.parent_id is not None else None

    def _typed(self, one: ExperimentFolder | ExperimentItem) -> str:
        """How to name it in a command from here: ``w1``, ``root:raw:'my wave'``."""
        name = as_word(one.name)
        if one.parent_id is not None and one.parent_id != self._here().folder_id:
            name = f"{self.text(self.experiment.get_folder(one.parent_id), as_word)}:{name}"
        if isinstance(one, ExperimentFolder) and self.console.find_wave(one.name, one.parent_id) is not None:
            name += "/"
        return name

    def _folder(self, path: str) -> ExperimentFolder:
        if re.match(r"[/~]|[A-Za-z]:[\\/]", path):
            raise ValueError(f"{path} is on the disk. With ! or % in front the command is for the disk (%cd ~/data, !ls ~).")
        if not path.strip():
            raise ValueError("a name is empty.")
        try:
            return self.console.resolve_folder(path)
        except KeyError:
            raise ValueError(f"there is no data folder {path.rstrip('/:') or path}.") from None

    def _split(self, path: str) -> tuple[ExperimentFolder, str]:
        """The folder a path leads to, and the name in it: none for ``raw/``,
        ``..`` and ``root``."""
        cut = max(path.rfind("/"), path.rfind(":")) + 1
        if path[cut:] in ("", ".", "..") or path.casefold() == "root":
            return self._folder(path), ""
        return self._folder(path[:cut] or "."), composed(path[cut:]).strip()

    def _named(self, word: _Word) -> list[ExperimentFolder | ExperimentItem]:
        """What a word stands for: a dataset or data folder of that name (both,
        where both are called so), or all that a pattern finds."""
        # Names read from HDF5 have / and : in them (scan.h5:/entry/data): the
        # path ends at the first place where the rest is a name that is there.
        for cut in (0, *(found.end() for found in re.finditer(r"[/:]", word))):
            name = composed(word[cut:]).strip().casefold()
            if not name or word.casefold() == "root":
                continue
            try:
                folder = self._folder(word[:cut] or ".")
            except ValueError:
                continue
            there = [*self.experiment.folders(folder.folder_id), *self.experiment.items(folder.folder_id)]
            same = [one for one in there if one.name.casefold() == name]
            if not same and (alias := self.console.find_wave(name, folder.folder_id)) is not None:
                same = [alias]
            if same:
                return same
        folder, name = self._split(word)
        if not name:
            return [folder]
        if not _is_pattern(word):
            return []
        there = [*self.experiment.folders(folder.folder_id), *self.experiment.items(folder.folder_id)]
        return [one for one in there if fnmatch.fnmatchcase(one.name.casefold(), name.casefold())]

    def _things(self, args: list[_Word], *, kind: str = "dataset", missing: bool = False) -> list[ExperimentFolder | ExperimentItem]:
        """All that the words stand for, each once. ``kind``: which one a name
        means that a dataset and a data folder have (``name/`` is always the
        folder): "dataset", "folder", "both", or "" when the user has to say.
        ``missing``: a name that is not there is left out."""
        found = {}
        for word in args:
            named, pattern = self._named(word), _is_pattern(word)
            if not named and not missing:
                raise ValueError(f"nothing here is called {word}." if pattern else f"there is no {word} here.")
            if len(named) > 1 and not pattern and kind != "both":
                if not kind:
                    raise ValueError(f"{word} is a dataset and a data folder: {word}/ is the folder, and without -r {word} is the dataset.")
                named = [one for one in named if isinstance(one, ExperimentFolder) == (kind == "folder")][:1]
            for one in named:
                found[_key(one)] = one
        return list(found.values())

    def _needs(self, name: str, args: list[_Word], least: int = 1) -> None:
        if len(args) < least:
            raise ValueError(f"{'what?' if not args else 'and where to?'} {COMMANDS[name][0]}")

    # .......................................................... to look around
    def _pwd(self, _args, _flags) -> None:
        print(self.text())

    def _cd(self, args, _flags) -> None:
        if len(args) > 1:
            raise ValueError('one folder, please. A name with a space goes in quotes: cd "my folder".')
        if args and args[0] == "-":
            if self.before is None or self.experiment.get_folder(self.before) is None:
                raise ValueError("there is no folder before this one.")
            folder = self.experiment.get_folder(self.before)
        else:
            folder = self._folder(args[0] if args else "root")
        self.go_to(folder)
        if not self.prompt_tells:
            print(self.text(folder))

    def go_to(self, folder: ExperimentFolder) -> None:
        self.notice()
        self.experiment.set_current_folder(folder.folder_id)
        self.notice()
        self.console.session._notify_changed(None)

    def notice(self) -> None:
        """Another folder is the current one, by cd, by the Igor mode or in the
        Data Browser: ``cd -`` goes back to the one before."""
        here = self._here().folder_id
        if here != self._at:
            self.before, self._at = self._at, here

    def _ll(self, args, flags) -> None:
        self._ls(args, {*flags, "l"})

    def _ls(self, args, flags) -> None:
        found, inside = [], [] if args else [self._here()]
        for word in args:  # what is in a folder; of a pattern what it finds
            for one in self._things([word], kind="both"):
                (inside if isinstance(one, ExperimentFolder) and not _is_pattern(word) else found).append(one)
        if found:
            self._show(found, "l" in flags)
        for folder in inside:
            there = [*self.experiment.folders(folder.folder_id), *self.experiment.items(folder.folder_id)]
            print(f"{self.text(folder)}:{'' if there else '  (empty)'}")
            self._show(there, "l" in flags)

    def _show(self, things: list, long: bool) -> None:
        rows, aliases = [], {}
        for one in things:
            if isinstance(one, ExperimentFolder):
                inside = [self.experiment.get(item_id) for item_id in self.experiment.descendant_item_ids(one.folder_id)]
                size = sum(_nbytes(item) for item in inside if item is not None)
                rows.append((f"{one.name}/", "folder", f"{len(inside)} dataset{'' if len(inside) == 1 else 's'}", "", format_size(size)))
                continue
            data = _data(one)
            if one.parent_id not in aliases:
                aliases[one.parent_id] = self.console.short_names(one.parent_id)
            alias = aliases[one.parent_id][one.name.casefold()]
            name = one.name if alias in ("", one.name) else f"{one.name}  (as {alias})"
            kind = "line" if data.ndim == 1 else "4D" if data.ndim == 4 else "stack" if data.shape[0] > 1 else "image"
            rows.append((name, kind, "×".join(map(str, data.shape)), str(data.dtype), format_size(_nbytes(one))))
        if not long:
            for name, kind, points, *_ in rows:
                print(f"  {name}" if kind == "folder" else f"  {name:40s} {points}")
            return
        widths = [max((len(row[place]) for row in rows), default=0) for place in range(5)]
        for row in rows:
            print("  " + "   ".join(
                text.rjust(width) if place == 4 else text.ljust(width) for place, (text, width) in enumerate(zip(row, widths))
            ).rstrip())

    # .......................................................... to change it
    def _mkdir(self, args, flags) -> None:
        self._needs("mkdir", args)
        for word in args:
            path = word.rstrip("/:")
            steps = [path]
            if "p" in flags:
                steps = [path[: found.start()] for found in re.finditer(r"(?<=[^/:])[/:]", path)] + [path]
            for step in steps:
                folder, name = self._split(step)
                self._may_be_a_name(word, name)
                if not name or any(one.name.casefold() == name.casefold() for one in self.experiment.folders(folder.folder_id)):
                    if "p" in flags:
                        continue
                    raise ValueError(f"there is a data folder {word} already.")
                self._make_folder(name, folder.folder_id)
        self.console.session._notify_changed(None)

    def _may_be_a_name(self, word: _Word, name: str) -> None:
        if word.plain and re.search(r"[*?]", name):
            raise ValueError(f"nothing here is called {word}, and a new name with * or ? in it goes in quotes.")

    def _make_folder(self, name: str, parent_id: str) -> ExperimentFolder:
        made = self.experiment.create_folder(name, parent_id=parent_id)
        self.console._transaction.append(("folder_add", made.folder_id))
        return made

    def _rmdir(self, args, _flags) -> None:
        self._needs("rmdir", args)
        folders = self._things(args, kind="folder")
        for one in folders:
            if isinstance(one, ExperimentItem):
                raise ValueError(f"{one.name} is a dataset: rm {self._typed(one)} removes it.")
            self._may_go(one)
            if self.experiment.folder_has_contents(one.folder_id):
                raise ValueError(f"{one.name} is not empty. rm -r {self._typed(one)} removes it with all that is in it.")
        for one in folders:
            self.console.remove_folder(one.folder_id)

    def _may_go(self, folder: ExperimentFolder) -> None:
        """Not root, and not the folder one is in, or one around it."""
        around = self._here()
        while around is not None:
            if around.folder_id == folder.folder_id:
                if folder.parent_id is None:
                    raise ValueError("root is the experiment itself, and stays. rm * removes the datasets in it.")
                raise ValueError(f"you are in {folder.name}. Go out of it first: cd ..")
            around = self._around(around)

    def _rm(self, args, flags) -> None:
        self._needs("rm", args)
        things = self._things(args, kind="" if "r" in flags else "dataset", missing="f" in flags)
        folders = [one for one in things if isinstance(one, ExperimentFolder)]
        patterns = any(map(_is_pattern, args))
        stay = ""
        if folders and "r" not in flags:
            if len(folders) == len(things) or not patterns:
                self._may_go(folders[0])
                raise ValueError(f"{folders[0].name} is a data folder. rm -r {self._typed(folders[0])} removes it with all that is in it.")
            things = [one for one in things if isinstance(one, ExperimentItem)]
            folders, stay = [], _names(folders)
        for one in folders:
            self._may_go(one)
        inside = {item_id for one in folders for item_id in self.experiment.descendant_item_ids(one.folder_id)}
        items = [one for one in things if isinstance(one, ExperimentItem) and one.item_id not in inside]
        going = [*items, *filter(None, map(self.experiment.get, inside))]
        # Much at once asks first, unless told not to (-f). Undo() works after it too.
        if "f" not in flags and (inside or (patterns and len(items) > 1)):
            names = [f"the data folder {self.text(one)}" for one in folders] + [one.name for one in items]
            more = f" and {len(names) - MOST_NAMES} more" if len(names) > MOST_NAMES else ""
            if not self.ask(
                f"Remove {', '.join(names[:MOST_NAMES])}{more} from the experiment?\n\n"
                f"{len(going)} dataset{'' if len(going) == 1 else 's'}, {format_size(sum(map(_nbytes, going)))}. "
                f"Undo() right after brings {'it' if len(going) == 1 else 'them'} back."
            ):
                raise ValueError("nothing was removed.")
        for item in items:
            if self.experiment.get(item.item_id) is None:
                continue  # a backup, which went with its dataset
            removed = self.console.session.remove(item)
            self.console._cache.pop(removed.item_id, None)
            self.console._transaction.append(("remove", removed))
        for one in folders:
            if self.experiment.get_folder(one.folder_id) is not None:  # (not in another of them)
                self.console.remove_folder(one.folder_id)
        if stay:
            print(f"Data folders stay without -r: {stay}")

    def _destination(self, name: str, args: list[_Word], flags) -> tuple[list, ExperimentFolder, str]:
        """(what, the folder it goes to, its new name or none) of mv and cp,
        when nothing is in the way: all is looked at before anything changes."""
        self._needs(name, args, 2)
        *sources, last = args
        things = self._things(sources, kind="" if flags & {"r", "a"} else "dataset")
        try:
            folder, new = self._folder(last), ""
        except ValueError:
            if not last.strip() or re.match(r"[/~]|[A-Za-z]:[\\/]", last):
                raise
            folder = None
        if any(map(_is_pattern, sources)):
            # A pattern finds also the folder they go to, and the backups, which stay beside their datasets.
            things = [one for one in things if (folder is None or _key(one) != folder.folder_id) and getattr(one, "kind", "") != "backup"]
            folders = [one for one in things if isinstance(one, ExperimentFolder)]
            if name == "cp" and not flags & {"r", "a"} and 0 < len(folders) < len(things):
                things = [one for one in things if isinstance(one, ExperimentItem)]
                print(f"Data folders are left out without -r: {_names(folders)}")
            if not things:
                raise ValueError("nothing else is there.")
        one = next((one for one in things if isinstance(one, ExperimentFolder)), None)
        if name == "cp" and one is not None:
            if one.parent_id is None:
                raise ValueError(f"root is the experiment itself. cp -r * {last} copies what is in it.")
            if not flags & {"r", "a"}:
                raise ValueError(f"{one.name} is a data folder. cp -r {self._typed(one)} {last} copies it with all that is in it.")
        # (raw is the folder raw, unless the thing itself is to be written Raw)
        if folder is None or (len(things) == 1 and _key(things[0]) == folder.folder_id):
            folder, new = self._split(last)
            self._may_be_a_name(last, new)
            if len(things) > 1:
                raise ValueError(f"there is no data folder {last} for them. mkdir {last} makes one.")
        self._must_be_free(name, things, folder, new)
        return things, folder, new

    def _must_be_free(self, name: str, things: list, folder: ExperimentFolder, new: str) -> None:
        """Nothing is written over, and nothing goes into itself."""
        copy, where = name == "cp", self.text(folder)
        names = Counter((type(one), (new or one.name).casefold()) for one in things)
        for one in things:
            wanted = new or one.name
            if names[type(one), wanted.casefold()] > 1:
                raise ValueError(f"two of them are called {wanted}, and only one can be in {where}.")
            if isinstance(one, ExperimentFolder):
                around = folder
                while around is not None and not copy:
                    if around.folder_id == one.folder_id:
                        raise ValueError("root is the experiment itself, and stays where it is." if one.parent_id is None else f"{one.name} cannot go into itself.")
                    around = self._around(around)
                there = self.experiment.folders(folder.folder_id)
            else:
                if one.kind == "backup":
                    raise ValueError(f"{one.name} is a backup, and stays beside its dataset.")
                if not copy and one.parent_id != folder.folder_id and self.experiment.backup_for(one.item_id) is not None:
                    raise ValueError(f"{one.name} has a backup, which belongs beside it. Remove the backup first.")
                there = self.experiment.items(folder.folder_id)
                backup = self.experiment.backup_for(one.item_id) if new and not copy else None
                its_name = f"{wanted}{BACKUP_SUFFIX}"
                if backup is not None and any(other.name.casefold() == its_name.casefold() and other is not backup for other in there):
                    raise ValueError(f"the backup of {one.name} would be called {its_name}, and there is one in {where} already.")
            other = next((other for other in there if other.name.casefold() == wanted.casefold()), None)
            if other is None or (not copy and _key(other) == _key(one)):
                continue
            if copy and _key(other) == _key(one):
                raise ValueError(f"{one.name} is there already. cp {self._typed(one)} newname makes a copy beside it.")
            option = "-r " if isinstance(other, ExperimentFolder) else ""
            raise ValueError(f"there is a {other.name} in {where} already, and it stays. rm {option}{self._typed(other)} removes it.")

    def _mv(self, args, flags) -> None:
        things, folder, new = self._destination("mv", args, flags)
        for one in things:
            name = new or one.name
            if (folder.folder_id, name) == (one.parent_id, one.name):
                continue
            if isinstance(one, ExperimentFolder):
                self.console._transaction.append(("folder_move", one.folder_id, one.parent_id, one.name))
                self.console.put_folder(one.folder_id, folder.folder_id, name)
                continue
            self.console._transaction.append(("move", one.item_id, one.parent_id, one.name))
            if folder.folder_id != one.parent_id:
                self.experiment.move_item(one.item_id, folder.folder_id)
            if name != one.name:  # (so its windows hear of it)
                self.console.rename(one, name)
            self.console.session._notify_changed(one)
        self.console.session._notify_changed(None)

    def _cp(self, args, flags) -> None:
        things, folder, new = self._destination("cp", args, flags)
        # What is in the folders now, before the copies, which may be put into them.
        there = {
            one.folder_id: [(child, self.experiment.items(child.folder_id)) for child in self._below(one)]
            for one in things if isinstance(one, ExperimentFolder)
        }
        # (w1[0] = 0 just before, in the same loop, is in the copy.)
        copied = [*things, *(item for inside in there.values() for _child, items in inside for item in items)]
        self.console.store_changes(item.item_id for item in copied if isinstance(item, ExperimentItem))
        for one in things:
            if isinstance(one, ExperimentItem):
                self._copy(one, folder.folder_id, new or one.name)
                continue
            inside, made = there[one.folder_id], {}
            for child, _items in inside:
                first = child is one
                copied = self._make_folder(new or one.name if first else child.name, folder.folder_id if first else made[child.parent_id].folder_id)
                if child.note:
                    self.experiment.set_folder_note(copied.folder_id, child.note)
                made[child.folder_id] = copied
            for child, items in inside:
                for item in items:
                    if item.kind != "backup":
                        self._copy(item, made[child.folder_id].folder_id, item.name)
        self.console.session._notify_changed(None)

    def _below(self, folder: ExperimentFolder) -> list[ExperimentFolder]:
        """``folder`` and those in it, each after the one it is in."""
        found = [folder]
        for one in found:
            found += self.experiment.folders(one.folder_id)
        return found

    def _copy(self, item: ExperimentItem, folder_id: str, name: str) -> None:
        copied = self.experiment.make_copy(item.item_id)
        self.console._transaction.append(("add", copied.item_id))
        hide_copied_mark(_data(copied).attrs)  # not a second time over the original's, on its image
        if copied.parent_id != folder_id:
            self.experiment.move_item(copied.item_id, folder_id, name=name)
        if copied.name != name:
            self.experiment.rename_item(copied.item_id, name)
        self.console.session._notify_changed(copied)


def as_word(name: str) -> str:
    """A name as it is typed in a command: in quotes where it needs them."""
    if re.fullmatch(r"[\w.][\w.+-]*", name):
        return name
    name = name.replace("{", "{{").replace("}", "}}")
    if "'" not in name:
        return f"'{name}'"
    return shlex.quote(name) if re.search(r'["$]', name) else f'"{name}"'


def _names_in(frame) -> ChainMap:
    """The variables where a command stands, and the datasets, which the
    console's own names find only when they are asked."""
    return ChainMap(frame.f_locals, frame.f_globals)


def last_part(line: str) -> str:
    """Of ``cd raw; rm w`` what comes after the last ; or &&."""
    parts, comment = _parts(line)
    return line if comment else parts[-1].lstrip()


def _with_braces(line: str) -> str:
    """``mkdir {raw,fits}`` and ``run{1,2}`` are two words each, as in a shell."""
    group = re.compile(r"(?<!\S)([^\s'\"{}]*)\{([^\s'\"{}()\[\]]*,[^\s'\"{}()\[\]]*)\}([^\s'\"]*)")
    while found := group.search(line):
        line = line[: found.start()] + " ".join(f"{found[1]}{one}{found[3]}" for one in found[2].split(",")) + line[found.end() :]
    return line


def _names(things: list) -> str:
    more = f" and {len(things) - MOST_NAMES} more" if len(things) > MOST_NAMES else ""
    return ", ".join(one.name for one in things[:MOST_NAMES]) + more


def _is_pattern(word: _Word) -> bool:
    return word.plain and _PATTERN.search(word) is not None


def _key(one: ExperimentFolder | ExperimentItem) -> str:
    return one.folder_id if isinstance(one, ExperimentFolder) else one.item_id


def _data(item: ExperimentItem):
    return item.full_stack.data_array if item.full_stack is not None else item.profile


def _nbytes(item: ExperimentItem) -> int:
    data = _data(item)
    return int(np.prod(data.shape)) * data.dtype.itemsize
