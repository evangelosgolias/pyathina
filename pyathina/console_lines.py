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
# Igor operations, after which every image lies as it did. Reverse without /P
# takes the axis along, so the window shows the same.
_OPERATION = re.compile(
    rf"(?:(?:{_COMMANDS.replace('|reverse', '')}|copyscales|deletepoints|imagefilter|imagestats|insertpoints"
    r"|killwaves|matrixfilter|note|print|rename|setscale|wavestats)\b(?! ?\()"
    r"|reverse(?=.*/dim=[23]\b)|reverse(?=.*/dim=[01]\b)(?!.*/p\b)|redimension\b(?!.*/e\b)"
    r"|imagetransform\b(?=.*\b(?:averageimage|flipplanes|getplane|removezplane|sumplanes)\b)).*"
)
# Functions of one point, or that make a mean image, a smoothed one, a number.
_FUNCTION = re.compile(
    rf"\b(?:(?:np|numpy|ndi|ndimage)\.)?(?:{_COMMANDS}|abs|sqrt|ln|log|log2|log10|exp|sin|cos|tan|floor|ceil|round"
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
_REARRANGES = re.compile(r"\b(?:average|bin|crop|duplicate|removelayers|resample|reverse|selectlayers)\(")
_LOOP = re.compile(r"for ([\w, ]+) in [^:]+:")


# What a script can call by name (PyAthinaSession.apply): athina's own
# functions, as the menus'. image_frame follows the turn of rotate_axes.
_SCRIPT_OPERATIONS = frozenset({
    "average", "bin", "crop", "edges", "filter", "remove_layers", "resample", "reverse", "rotate_axes", "select_layers",
})


def step_moves_nothing(record: Mapping, *, layers: bool = False) -> bool:
    """As :func:`moves_nothing`, for a step of a dataset's history. Those of
    menu commands say themselves what they moved."""
    operation = operation_key(record)
    if operation != "console":
        return "interface" not in record or operation in _SCRIPT_OPERATIONS
    return moves_nothing(command_of(record), layers=layers)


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
    statements = [part for part in re.sub(r"\s+", " ", str(line)).casefold().split(";") if part.strip()]
    return bool(statements) and all(_is_plain(part.strip(), layers) for part in statements)


def points_stay(line: str, *, rescaled: bool = False) -> bool:
    """Whether every pixel and layer is where it was before a console line,
    which changed values, their unit or the note at most; with ``rescaled``,
    whether it gave them other axes (SetScale) at most."""
    text = str(line).casefold()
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
    if not layers or in_place or re.match(rf"(?:{_COMMANDS})\(", value):
        return True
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
