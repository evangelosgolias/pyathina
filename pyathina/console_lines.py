"""Which lines typed in the console moved nothing.

athina follows through a dataset's history how its images lie
(:mod:`pyathina.image_frame`) and which image each layer is
(:func:`pyathina.image_operations.layers_known`). Menu commands record what
they do; of a console line there is only its text. The plain ones are listed
here, and after any other neither is known: a harmless line that is missed
costs a note in a dialog, a turn that is missed a wrong map.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import re

# athina's own commands in the console, which take the metadata of the layers
# along: in Python called as functions.
_COMMANDS = "average|bin|crop|duplicate|edges|removelayers|resample|reverse|selectlayers|smooth"
# And those that came later: told from a function of the user's by the way they
# are written ("drift(w)" may do anything).
_LATER_COMMANDS = (
    "ApplyDrift", "Background", "Drift", "Flatten", "Keep", "Load", "LoadTable", "Normalise", "Normalize", "Shift",
)
_COMMANDS += "|" + "|".join(name.casefold() for name in _LATER_COMMANDS)
_CALL = re.compile(r"\b(\w+)\s*\(")
_OF_ALL_LAYERS = re.compile(r"(?<=\w)\[\s*:\s*,[^\[\]]*\]")  # Python's w[:, rows, columns]
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")
# A wave written by its path: W("root:raw:Fe") in Python, root:raw:Fe in Igor's language.
_BY_PATH = re.compile(r"\bW\(\s*(\"[^\"\\]*\"|'[^'\\]*')\s*\)|\broot(?::(?:\w+|'[^']*'))+")
# Commands that write a step of their own, which says what they moved.
_OWN_STEP = re.compile(
    r"\s*\w+\s*=\s*(?:(?:Formula|Repeat|RotateImage|Scale|Spectrum|Warp|XMCD)\(([^()\[\]]*)\)"
    r"|(?:MakeStack|Stitch)\(((?:[^()\w\[]|\w(?!\s*\[)|\[)*)\))\s*;?\s*"  # with lists, but no part of a wave, a[0]
)
# Such a command, or any other, of what was calculated in its brackets: Bin(w * 2, 2).
# What stands in an index calculates no values: Bin(w[-1], 2) is of a layer as it is.
_OF_A_RESULT = re.compile(r"\s*\w+\s*=\s*\w+\(\s*(?:\[[^\]]*|(?!\[)(?:[^,\[]|\[[^\[\]]*\])*)[-+*/%]")
BY_COMMAND = "by_command"  # in the record of a command's step: the line, or the macro, follows
AFTER_COMMAND = "after_command"  # in the record of a line: its result came right from such a command
# Igor operations, after which every image lies as it did. Reverse without /P
# takes the axis along, so the window shows the same.
_OPERATION = re.compile(
    rf"(?:(?:{_COMMANDS.replace('|reverse', '')}|copyscales|deletepoints|imagefilter|imagestats|insertpoints"
    r"|killwaves|matrixfilter|note|print|rename|setscale|variable|wavestats)\b(?! ?\()"
    r"|reverse(?=.*/dim=[23]\b)|reverse(?=.*/dim=[01]\b)(?!.*/p\b)|redimension\b(?!.*/e\b)"
    r"|imagetransform\b(?=.*\b(?:averageimage|flipplanes|getplane|removezplane|sumplanes)\b)).*"
)
# Functions of one point, or that make a mean image, a smoothed one, a number.
_FUNCTION = re.compile(
    rf"\b(?:(?:np|numpy|ndi|ndimage)\.)?(?:{_COMMANDS}|abs|sqrt|ln|log|log2|log10|exp|sin|cos|tan|floor|ceil|round"
    r"|arcsin|arccos|arctan|asin|acos|atan"
    r"|sign|clip|min|max|limit|where|nan_to_num|isnan|isfinite|numtype|mean|nanmean|median|nanmedian|sum|sumbeams|nansum|std"
    r"|maximum|minimum|wavemax|wavemin|dimsize|gnoise|enoise|float|int|float32|float64|gaussian_filter"
    r"|median_filter|uniform_filter)\("
)
_METHOD = re.compile(r"\.(?:mean|median|sum|std|min|max|clip|astype|copy|where|fillna)\(")
_STARTS = re.compile(r"^(?:fastop|matrixop|multithread)(?: ?/ ?\w+)* ")
_ASSIGNMENT = re.compile(r"(\w+)((?:\[[^\[\]]*\])*) ?([-+*/]?)=(?!=) ?(.+)")
# Operations that leave every point of a wave in its place, and those that
# only give a wave other axes.
_POINTS_STAY = re.compile(
    r"(?:(?:edges|imagefilter|imagestats|matrixfilter|note|print|smooth|wavestats)\b(?! ?\()"
    r"|setscale(?:/[ip])? ?d\b).*"
)
_RESCALES = re.compile(r"(?:copyscales|setscale)\b(?! ?\().*")
_REARRANGES = re.compile(
    r"\b(?:applydrift|average|bin|crop|drift|duplicate|keep|load|removelayers|resample|reverse|selectlayers|shift)\("
)
_LOOP = re.compile(r"for ([\w, ]+) in [^:]+:")
# One command that brings a wave, a copy of one, or gives it other axes.
_CALCULATES_NOTHING = re.compile(
    r"\s*(?:\w+\s*=\s*(?:load\([^()]*\)|w\(0\)|(?:\w+|w\(0\))\.copy\(\))|(?:copyscales|duplicate|note|rename|setscale)\b(?!\s*\()[^;\n]*)\s*;?\s*",
    re.IGNORECASE,
)

# Functions that turn an image or move its pixels without a mark in its history
# (analysis.PIXELS_MOVED_KEY).
_MOVES_PIXELS = re.compile(r"\b(?:rot90|warp)\s*\(|\brotateaxes\b", re.IGNORECASE)


# Functions whose result has no fewer turns than a phase they are given.
_KEEP_TURNS = frozenset({
    *_COMMANDS.split("|"), "copy", "float", "float32", "float64", "astype", "gaussian_filter", "median_filter",
    "uniform_filter", "mean", "median", "min", "max", "nanmean", "nanmedian", "nanmin", "nanmax",
})
# What a script can call by name (PyAthinaSession.apply): athina's own
# functions, as the menus'. image_frame follows the turn of rotate_axes.
_SCRIPT_OPERATIONS = frozenset({
    "average", "bin", "crop", "edges", "filter", "remove_layers", "resample", "reverse", "rotate_axes", "select_layers",
})


def with_plain_names(line: str) -> str:
    """A console line with a plain name for each wave written by its path, the
    same one for the same path: all below reads names."""
    return _BY_PATH.sub(lambda found: "w" + (found[1] or found[0]).strip("\"'").encode().hex(), str(line))


def step_moves_nothing(record: Mapping, *, layers: bool = False) -> bool:
    """As :func:`moves_nothing`, for a step of a dataset's history. Those of
    menu commands say themselves what they moved."""
    operation = operation_key(record)
    if operation != "console":
        return "interface" not in record or operation in _SCRIPT_OPERATIONS
    return told_by_its_command(record) or moves_nothing(command_of(record), layers=layers)


def layers_stay(record: Mapping) -> bool:
    """Whether the layers of a stack are after a step the images their names
    say, whatever became of the rows and columns: pairs[:, 1:3, ::-1] has
    each layer of pairs at its place."""
    line = _OF_ALL_LAYERS.sub("", with_plain_names(command_of(record)))
    of_console = operation_key(record) == "console"
    return step_moves_nothing(record, layers=True) or of_console and moves_nothing(line, layers=True)


def moves_up(record: Mapping) -> bool:
    """Whether a console step is one of Igor's that put points in or take them
    out: an axis starts where it did, so the points after them lie elsewhere on it."""
    return re.search(r"\b(?:deletepoints|insertpoints)\b", _unquoted(command_of(record)), re.IGNORECASE) is not None


def moves_pixels(record: Mapping) -> bool:
    """Whether a console step calls a function that turns an image or moves
    its pixels. (What NumPy did with them, or an index, its text does not tell.)"""
    return _MOVES_PIXELS.search(_unquoted(command_of(record))) is not None


def calculates_nothing(record: Mapping) -> bool:
    """Whether a console step left the values the quantity they were: it only
    loaded or copied them, or gave them other axes."""
    line = command_of(record)
    return bool(_CALCULATES_NOTHING.fullmatch(_QUOTED.sub("0", line))) and not _calls_a_namesake(line)


def told_by_its_command(record: Mapping) -> bool:
    """Whether a console step is such a command alone, of plain waves: the
    step before it, the command's own, says all."""
    found = _OWN_STEP.fullmatch(_unquoted(command_of(record))) if record.get(AFTER_COMMAND) else None
    # (_name: a variable of Python's, which no history follows)
    return found is not None and not re.search(r"\.[A-Za-z_]|\b_\w", found[1] or found[2] or "")


def calculates_first(record: Mapping) -> bool:
    """Whether the command of a console step was given other values than those
    of a wave: no step says what was calculated within its brackets."""
    return bool(_OF_A_RESULT.match(_unquoted(command_of(record))))


def changes_values_alone(line: str) -> bool:
    """Whether a console line changes a whole dataset by numbers or by itself,
    ``ts = ts * 2`` or ``ts -= 5``: no part of it, and no other one."""
    found = re.fullmatch(r"\s*(\w+)\s*(?:[-+*/]=|=(?!=))\s*([^\n;\[\]]+?)\s*", with_plain_names(line))
    if found is None or re.search(r"\w\s*\(", found[2]):
        return False
    names = set(re.findall(r"\b[A-Za-z_]\w*", re.sub(r"\b\d[\d.]*(?:[eE][-+]?\d+)?", "0", found[2])))
    return names <= {found[1]}


def may_wrap(line: str) -> bool:
    """Whether a console line may have brought phases back into one turn, as
    ``p = (p + pi) % (2 * pi) - pi`` or ``p[p > pi] -= 2 * pi`` do: all but
    plain arithmetic, athina's own commands, filters and means."""
    line = _unquoted(line)
    return bool(re.search(r"[%<>?\[]|//", line)) or any(
        name.casefold() not in _KEEP_TURNS for name in _CALL.findall(line)
    )


def _unquoted(line: str) -> str:
    return _QUOTED.sub("0", with_plain_names(line))


def _calls_a_namesake(line: str) -> bool:
    """Whether a line calls a function that is only called like one of the
    later commands: drift(w) is the user's own."""
    later = {name.casefold(): name for name in _LATER_COMMANDS}
    return any(later.get(name.casefold(), name) != name for name in _CALL.findall(_QUOTED.sub("0", str(line))))


def command_of(record: Mapping) -> str:
    """The line of a console step, as it was typed."""
    parameters = record.get("parameters")
    return str(parameters.get("command", "")) if isinstance(parameters, Mapping) else ""


def operation_key(record: Mapping) -> str:
    """A record's operation, as the menus spell it (scripts need not)."""
    return str(record.get("operation", "")).strip().casefold().replace("-", "_")


@lru_cache(maxsize=1024)
def moves_nothing(line: str, *, layers: bool = False) -> bool:
    """Whether every image lies as before a console line; with ``layers``,
    whether the layers also are the images their names say."""
    if _calls_a_namesake(line):
        return False
    statements = [part for part in re.sub(r"\s+", " ", with_plain_names(line)).casefold().split(";") if part.strip()]
    return bool(statements) and all(_is_plain(part.strip(), layers) for part in statements)


def points_stay(line: str, *, rescaled: bool = False) -> bool:
    """Whether every pixel and layer is where it was before a console line,
    which changed values, their unit or the note at most; with ``rescaled``,
    whether it gave them other axes (SetScale) at most."""
    if _calls_a_namesake(line):
        return False
    text = with_plain_names(line).casefold()
    loop = _LOOP.search(text)
    for name in re.findall(r"\w+", loop[1]) if loop else ():  # for _layer in w: _layer -= 1
        text = re.sub(rf"\b{name}\b", "part", text)
    statements = [_LOOP.sub("", re.sub(r"\s+", " ", part)).strip() for part in re.split(r"[;\n]", text)]
    return any(statements) and all(_points_stay(part, rescaled) for part in statements if part)


def _points_stay(text: str, rescaled: bool) -> bool:
    text = _STARTS.sub("", text)
    assigned = _ASSIGNMENT.fullmatch(text)
    if assigned is None:
        spelled = re.sub(r" ?([/=,]) ?", r"\1", text)
        return bool(_POINTS_STAY.fullmatch(spelled) or rescaled and _RESCALES.fullmatch(spelled))
    value = assigned[4]
    if _REARRANGES.search(value) or not _is_plain_value(value):
        return False
    return "[" not in value or _is_plain(text, True)


def _is_plain(text: str, layers: bool) -> bool:
    text = _STARTS.sub("", text)
    assigned = _ASSIGNMENT.fullmatch(text)
    if assigned is None:
        spelled = re.sub(r" ?([/=,]) ?", r"\1", text)
        if layers and re.match(r"reverse\b(?! ?\()", spelled):
            return True  # whichever way, it takes the names along
        if layers and re.search(r"/m=3\b|/n=\((?:[^,)]*,){3}", spelled):
            return False  # chunks added or taken: the names are of one stack
        if re.match(r"concatenate\b", spelled):  # image_frame compares how its sources lie
            return not layers
        return bool(_OPERATION.fullmatch(spelled)) or (bool(_FUNCTION.match(text)) and _is_plain_value(text))
    name, place, in_place, value = assigned.groups()
    if not _is_plain_value(value):
        return False
    if not layers or in_place or (not place and re.match(rf"(?:{_COMMANDS})\(", value)):
        return True  # (into a part, w[1] = Load(…): the names of the layers stay, the images do not)
    value = _QUOTED.sub("0", value)
    # Each layer is made of itself, or of a number; not of another's layer.
    own = re.escape(place.replace("[][]", "[p][q]", 1))
    itself = re.search(rf"\b{re.escape(name)}(?:\[p\]\[q\]\[r\]|{own})?(?![\w\[(])", value)
    return bool(itself) or not re.search(r"[a-z]", re.sub(r"\b(?:np\.)?(?:nan|inf|pi)\b", "", value))


def _is_plain_value(text: str) -> bool:
    """Names, numbers and what is computed of them at the same row and
    column: no other index, function or attribute."""
    # A wave at the point's own place, of any layer; then one index alone: a
    # layer (or some) in Python, the value of a 1D wave in Igor.
    text = re.sub(r"(?<=\w)(?:\[p\]\[q\]|\(x\)\(y\))(?:\[[^\[\]]*\]|\([^()]*\)){0,2}", "", text)
    text = re.sub(r"(?<=\w)\[[^\[\],]*\](?!\[)", "", text)
    text = _METHOD.sub("+(", _FUNCTION.sub("(", text))
    text = re.sub(r"\b(?:np|numpy)\.(?:nan|inf|pi|float32|float64)\b|\"[^\"]*\"|'[^']*'", "0", text)
    # Left over: another call, an attribute such as .T, a transposition (^t),
    # a variable of Python's (_name), words in a row (a x b, for … in).
    return not re.search(r"[\[\]{}@\"']|\w ?\(|\.[a-z]|\^ ?[th]\b|\b_|[a-z]\w* [a-z]", text)
