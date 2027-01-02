"""From History: the steps that a dataset's history records, written as a macro
(:mod:`pyathina.macros`), so that what was done once with the mouse can be done
again for other files.

:func:`written` goes back from the dataset to the raw data, through its own
steps and through those of every other dataset that went into it (w2, a flat
field). Each step becomes the console command that does what its button does,
with the settings recorded. A step that has no command, or belongs to that one
dataset, is not passed over: the macro prints "Left out: ..." each time it
runs, and :class:`Written` lists it.

Whether the macro does the same is not left to trust: :func:`compared` tells
its result from the dataset, value by value (Check, in the window).

No Qt here; the window is :class:`pyathina.macro_windows.HistoryDialog`.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import math
import ntpath
import posixpath
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import numpy as np

from pyathina.analysis import PROFILE_OPERATION_METADATA_KEY, stored_analysis_metadata
from pyathina.console_lines import command_of, points_stay, told_by_its_command
from pyathina.console_steps import BY_COMMAND
from pyathina.drift import METHODS, MOVEMENTS, REGION_COUNT, UPSAMPLE_FACTOR, implausible_shifts
from pyathina.experiment import ExperimentItem
from pyathina.file_checks import folder_name_of, is_there, name_of
from pyathina.image_frame import _CHUNK_COMMAND, TURNED_AS_SEEN, _runs_backwards, _turned_the_other_way
from pyathina.io import loaded_files
from pyathina.macros import Dataset, MacroFile, run
from pyathina.operands import history_in, operand_metadata, operands_of, part_of, whole_history
from pyathina.processing import (
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_FEATURE,
    ALIGNMENT_REFERENCE_CUMULATIVE,
)
from pyathina.region_operations import partition_pixels
from pyathina.repeat_processing import NOT_REPEATED, REPEATS, _by_sigma, settings_of
from pyathina.text_spectra import file_of_spectrum

NO_COMMAND = "there is no command for it yet"
BY_SCRIPT = "made by a script (session, or the command line), whose steps are not written"
_LINE = 100  # characters: longer ones are broken
_MADE_OF_TWO = frozenset({"xmcd", "interactive_xmcd", "image_calculation", "interactive_image_calculation"})
_WITHIN_A_STACK = frozenset({"two_layer_xmcd", "split_stack_xmcd"})
_BEGINS = _MADE_OF_TWO | _WITHIN_A_STACK | {"make_stack", "magnetization_map", "stitch_images"}  # a history
_BY_HAND = frozenset({
    "manual_drift_image", "manual_click_drift", "manual_cascade_drift", "linear_drift_correction", "global_reference_drift",
})
# The steps that move the pixels of an image, or of its layers, by a drift.
MOVED_LAYERS = _BY_HAND | {"drift_correction", "apply_saved_drift_corrections", "shift_layers"}
# After these the files of a stack are no longer those of its layers.
_OTHER_LAYERS = frozenset({
    "remove_images", "extract_images", "save_layer", "extract_image_to_folder", "insert_images", "append_images",
    "add_images", "prepend_images", "rotate_axes", "partition_layer",
})
_REDUCE = frozenset({"mean", "median", "sum", "std", "var", "min", "max", "nanmean", "nanmedian", "nansum", "average", "percentile"})
_TAKES_CHUNKS = frozenset({"extract_chunks", "split_chunks"})
# What a record holds besides the settings that Repeat takes.
_NO_SETTINGS = frozenset({
    "source_shape", "target_shape", "result_shape", "trimmed_shape", "source_axis_steps", "result_axis_steps",
    "mean", "angle_period", "fits", "metadata_key", "metadata_rotation_degrees", "applied_rotation_degrees",
    TURNED_AS_SEEN, BY_COMMAND,
})


# In a line of Igor mode: what is not the same in Python (w[2] is a column).
_INDEXED_OR_CALLED = re.compile(r"[\[{^%&|!~]|//|\w\s*\(")


class NothingToWrite(ValueError):
    """The dataset has no steps, or none that a macro could be made of."""


@dataclass(frozen=True)
class LeftOut:
    """A step that the macro does not do."""

    step: str
    why: str

    def __str__(self) -> str:
        return f"{self.step} ({self.why})"


@dataclass(frozen=True)
class Given:
    """An argument of the macro, and what it was for this dataset."""

    name: str
    kind: str  # "file", "files" (of one stack) or "dataset", as in pyathina.macros
    called: str  # the raw dataset it was
    files: tuple[str, ...] = ()
    item_id: str = ""  # of the raw dataset, while the experiment has it
    beside: bool = False  # a flat field: not one of those the result is of

    @property
    def missing(self) -> str:
        """Why the macro cannot be tried with it; "" when it can."""
        if self.kind == "dataset":
            return "" if self.item_id else f"{self.called or self.name} is not in the experiment as it was before its steps"
        if not self.files:
            return f"it is not known which files {self.called} was loaded from"
        gone = next((file for file in self.files if not is_there(file)), None)
        return f"{Path(gone).name} is no longer where it was" if gone else ""


@dataclass
class Written:
    """A macro as :func:`written` wrote it."""

    name: str
    text: str
    given: list[Given]
    left_out: list[LeftOut] = field(default_factory=list)
    unsure: list[str] = field(default_factory=list)  # what an older history did not say


@dataclass(frozen=True)
class Words:
    """What the functions of the user's file know: ``commands`` by their names
    in small letters, all ``names``, and the user's ``macros`` with the text
    that a history keeps of each."""

    commands: Mapping[str, str]
    names: frozenset[str]
    macros: Mapping[str, str] = field(default_factory=dict)


class _CannotWrite(Exception):
    """Why a step is left out."""


class _Code(str):
    """A piece of Python that is written as it stands: a variable, a call."""


@dataclass(frozen=True)
class _Origin:
    """Raw data: what the first step of a history was made on."""

    called: str
    files: tuple[str, ...] = ()
    several: bool = False  # a stack of several files, whether they are known or not
    part: str = ""  # of an HDF5 file; or LoadTable(...), how a table was read
    item_id: str = ""

    @property
    def of_files(self) -> bool:
        return bool(self.files) or self.several


# ------------------------------------------------------------------ Python
def _python(value) -> str:
    if isinstance(value, _Code):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{_python(key)}: {_python(one)}" for key, one in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_python, value)) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(map(_python, value)) + (",)" if len(value) == 1 else ")")
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)


def _call(command: str, *given, **named) -> _Code:
    parts = [*map(_python, given), *(f"{key}={_python(value)}" for key, value in named.items())]
    return _Code(f"{command}({', '.join(parts)})")


def _broken(line: str, most: int = _LINE) -> str:
    """A long line in several, broken after the commas in its brackets."""
    if len(line) <= most:
        return line
    places, quote, depth, escaped = [], "", 0, False
    for at, character in enumerate(line):
        if quote:
            if character == quote and not escaped:
                quote = ""
            escaped = character == "\\" and not escaped
        elif character in "'\"":
            quote, escaped = character, False
        elif character == "#" and not depth:
            return line
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth and line[at + 1 : at + 2] == " ":
            places.append(at + 1)
    inner = " " * (len(line) - len(line.lstrip()) + 4)
    parts, begun = [], 0
    room = most
    for place, following in zip(places, [*places[1:], len(line)]):
        if following - begun > room and place > begun:
            parts.append(line[begun:place])
            begun, room = place + 1, most - len(inner)
    parts.append(line[begun:])
    return ("\n" + inner).join(parts)


def identifier(name: str, instead: str = "stack") -> str:
    """A name as Python takes it: "CL avg [1]" is cl_avg_1."""
    plain = re.sub(r"\W+", "_", str(name)).strip("_").casefold()
    if not plain:
        return instead
    plain = f"n{plain}" if plain[0].isdigit() else plain
    return f"{plain}_" if keyword.iskeyword(plain) else plain


# -------------------------------------------------------------- the steps
def _title(record: Mapping) -> str:
    """A step as the window and the macro name it."""
    operation = str(record.get("operation") or record.get("function") or "step")
    text = command_of(record)
    if text:
        line = " ".join(text.split())
        return line if len(line) <= 70 else line[:67].rstrip() + " …"
    if operation in REPEATS:
        try:
            return REPEATS[operation].title(dict(record))
        except (KeyError, TypeError, ValueError):
            pass
    return operation.replace("_", " ").capitalize()


def _spline(writer: "_Writer", record: Mapping) -> dict:
    """The interpolation, unless a macro takes the same by itself."""
    order = record.get("interpolation_order")
    return {} if order is None or (int(order) == 1 and writer.order == 1) else {"order": int(order)}


def _drift(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    key = record.get("method")
    method = next((name for name, value in METHODS.items() if value == key), None)
    if method is None:
        raise _CannotWrite(f"its method is not known, {key}")
    registers = key in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE)
    given = [stack] if method == "Correlation" else [stack, method]
    named: dict = {}
    reference = record.get("reference")
    if isinstance(reference, Mapping):
        named["reference"] = writer.operand(reference, "reference")
    elif int(record.get("reference_index") or 0):
        named["reference"] = int(record["reference_index"])
    if record.get("auto_roi"):
        if int(record.get("auto_roi_count") or REGION_COUNT) != REGION_COUNT:
            named["regions"] = int(record["auto_roi_count"])
    elif record.get("roi_pixel") is not None:
        named["region"] = tuple(int(value) for value in record["roi_pixel"])
    elif not registers and not isinstance(reference, Mapping):
        named["region"] = "all"
    if record.get("reference_mode") == ALIGNMENT_REFERENCE_CUMULATIVE:
        named["step_by_step"] = True
    if record.get("whole_pixels"):
        named["whole_pixels"] = True
    elif not registers:
        named.update(_spline(writer, record))
    if int(record.get("upsample_factor") or UPSAMPLE_FACTOR) != UPSAMPLE_FACTOR:
        named["subpixel"] = int(record["upsample_factor"])
    allowed = tuple(name for name in MOVEMENTS if registers and record.get(f"allow_{name}"))
    if allowed:
        named["allow"] = allowed
    shifts = record.get("shifts_yx") or record.get("chunk_shifts_yx")
    size = record.get("source_shape") or writer.shape  # (cropped or turned since: another size)
    if shifts is not None and size is not None:
        sizes = np.asarray(shifts, dtype=np.float64)
        if sizes.size and implausible_shifts(sizes, tuple(size)[-2:]):
            # athina asked about them then, and was told that they are right.
            named["largest"] = int(math.ceil(float(np.hypot(sizes[..., 0], sizes[..., 1]).max())))
    return _call("Drift", *given, **named)


def _saved_drift(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    if "chunk_left_as_it_was" in record:
        raise _CannotWrite("one chunk was left as it was")
    source = record.get("correction_source")
    if not isinstance(source, Mapping):
        raise _CannotWrite("its record is incomplete")
    if not any(one.get("operation") in MOVED_LAYERS for one in writer.history_of(source)):
        raise _CannotWrite(f"how the drift of {source.get('name', 'the other stack')} was measured is not known")
    named: dict = {"whole_pixels": True} if record.get("whole_pixels") else _spline(writer, record)
    if record.get("saved_method") in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE):
        named.pop("order", None)
    return _call("ApplyDrift", stack, writer.operand(source, "other"), **named)


def _by_hand(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    if record.get("shifts_yx") is not None:
        shifts = dict(enumerate(record["shifts_yx"]))
    else:
        shifts = {int(one["layer"]): one["shift_yx"] for one in record["shifts"]}
    shifts = {layer: (float(dy), float(dx)) for layer, (dy, dx) in shifts.items() if dy or dx}
    writer.remark(f"These shifts were set by hand, for this stack alone: Drift({stack}) measures them.")
    order = int(record.get("interpolation_order", 1))
    return _call("Shift", stack, shifts, **({} if order == 1 else {"order": order}))


def _dark_left_out(record: Mapping) -> dict:
    """Leave out dark pixels, as Normalise and XMCD take it."""
    percent = float(record.get("leave_out_below_percent") or 0.0)
    return {"leave_out": int(percent) if percent.is_integer() else percent} if percent else {}


def _normalise(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    reference = record.get("reference")
    if not isinstance(reference, Mapping) or "complex_part" in reference:
        raise _CannotWrite("what it was divided by cannot be written")
    if reference.get("chunks") == "all":
        raise _CannotWrite("each chunk was divided by one of its own")
    if isinstance(reference.get("values"), (list, tuple)):
        return _call("Normalise", stack, [float(value) for value in reference["values"]])
    layers = record.get("reference_layers")
    layers = tuple(int(layer) for layer in layers) if isinstance(layers, (list, tuple)) else layers
    by = writer.operand(reference, "reference")
    shape = reference.get("shape")
    if record.get("operation") == "normalise_by_line" and isinstance(shape, (list, tuple)) and len(shape) >= 3:
        # An image dataset of one pixel, or of one row or column: its line.
        by = _Code(f"{by}[{', '.join(':' if size > 1 else '0' for size in shape[-3:])}]")
    return _call("Normalise", stack, by, **({} if layers is None else {"layers": layers}), **_dark_left_out(record))


def _background(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    if "line_roi" in record or record.get("method") == "drawn_profile":
        raise _CannotWrite("it was fitted along a line drawn on that image")
    if record.get("apply_to", "all_layers") != "all_layers" and not writer.one_image:
        raise _CannotWrite("made on one layer only")
    if "complex_part" in record:
        raise _CannotWrite("made on a part of complex values")
    order, method = int(record.get("polynomial_order", 1)), str(record.get("method", "surface"))
    named: dict = {} if method == "surface" else {"method": method}
    if isinstance(record.get("fit_roi"), Mapping):
        named["region"] = tuple(int(value) for value in record["fit_roi"]["pixel"])
    return _call("Background", stack, *([] if order == 1 else [order]), **named)


def _repeated(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    """A step that Repeat Processing can make: by a command of its own, or by
    ``Repeat`` with the settings recorded."""
    operation = record["operation"]
    every = writer.one_image or record.get("apply_to", "all_layers") != "current_layer"
    plain = every and "complex_part" not in record
    if not every and "current_layer" not in record:
        raise _CannotWrite("made on one layer, which was not recorded")
    if record.get("made_for"):
        raise _CannotWrite("Fit XMLD map turned the stack for itself")
    if operation == "flip_stack":
        return _call("Reverse", stack)
    if operation == "image_binning":
        factors = record["factors"]
        x, y, z = int(factors["x"]), int(factors["y"]), int(factors.get("z", 1))
        return _call("Bin", stack, x, **({} if y == x else {"y": y}), **({} if z == 1 else {"z": z}))
    if operation == "image_resampling":
        before, after = ([int(value) for value in record[key]][-3:] for key in ("source_shape", "target_shape"))
        # An axis that stayed stays for others too, however long it is.
        # (Counted from the end: 4D data have their chunks in front.)
        size = [
            new if new != old else _Code(f"{stack}.shape[{axis}]") for axis, old, new in zip((-3, -2, -1), before, after)
        ]
        method = str(record.get("requested_interpolation", record.get("interpolation", "linear")))
        return _call("Resample", stack, *size, **({} if method == "linear" else {"method": method}))
    if operation in ("rotate_image", "rotate_image_from_metadata"):
        if _turned_the_other_way(record, writer.backwards):
            raise _CannotWrite("an older athina turned the image the other way than it says")
        if operation == "rotate_image_from_metadata":
            return _call("RotateImage", stack, "FoVRot")
        flips = {
            key: True for key, name in (("flip_y", "vertical_flip"), ("flip_x", "horizontal_flip")) if record.get(name)
        }
        return _call("RotateImage", stack, float(record["angle_degrees_counterclockwise"]), **flips)
    if operation == "apply_image_filter" and plain and not _by_sigma(record):
        method, passes = str(record["method"]), int(record["passes"])
        named = {} if method == "gaussian" else {"method": method}
        named.update({} if passes == 1 else {"passes": passes})
        if method in ("bilateral", "unsharp"):
            named["sigma"] = float(record.get("sigma", 1.0))
        return _call("Smooth", stack, int(record["matrix_size"]), **named)
    if operation == "remove_background_by_flattening" and plain and "kind" in record:
        method, passes = str(record["method"]), int(record["passes"])
        named = {} if passes == 1 else {"passes": passes}
        named.update({} if method == "gaussian" else {"method": method})
        named.update({"divide": True} if record["kind"] == "multiplicative" else {})
        return _call("Flatten", stack, int(record["array_size"]), **named)
    if operation == "detect_image_edges" and plain and record.get("method") != "canny":
        passes = int(record.get("passes", 1))
        return _call(
            "Edges", stack, str(record["method"]), int(record.get("matrix_size", 3)), **({} if passes == 1 else {"passes": passes})
        )
    if operation == "remove_phase_ramp" and isinstance(record.get("fit_region_px"), (list, tuple)):
        raise _CannotWrite("fitted in a region of that dataset's pixels")
    settings = {key: value for key, value in settings_of(dict(record)).items() if key not in _NO_SETTINGS}
    if every:
        settings.pop("current_layer", None)
        settings.pop("apply_to", None)
    return _call("Repeat", stack, operation, **settings)


def _crop(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    kept = record.get("kept_pixels")
    if isinstance(kept, Mapping):
        (x0, x1), (y0, y1) = (sorted(int(value) for value in kept[axis]) for axis in ("x", "y"))
        region = x0, y0, x1 - x0 + 1, y1 - y0 + 1
    elif "rows_removed" in record:  # Set Equal Lateral Dimensions
        region = int(record["rows_removed"][0]), int(record["columns_removed"][0]), *(int(value) for value in record["size"])
    else:  # until 1.42 without the pixels kept
        x0, y0, width, height = (int(value) for value in record["roi"]["pixel"])
        region = x0, y0, *partition_pixels(
            width, height, even=bool(record.get("even", True)), square=bool(record.get("square", False))
        )
    if "source_layer" in record:
        stack = _call("SelectLayers", stack, int(record["source_layer"]))
    return _call("Crop", stack, *region)


def _layers(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    taken = record.get("removed_layers") if record["operation"] == "remove_images" else record.get("source_layers")
    return _call(
        "RemoveLayers" if record["operation"] == "remove_images" else "SelectLayers", stack, *(int(layer) for layer in taken)
    )


def _scaled(writer: "_Writer", record: Mapping, stack: _Code) -> _Code:
    ranges = {str(axis): tuple(float(value) for value in span) for axis, span in (record.get("axis_ranges") or {}).items()}
    # The unit and name of the other axes were in the window too: those that were typed.
    typed = record.get("renamed_axes") or ()
    every = not ranges and not typed
    left = set() if writer.all_chunks else {"t"}  # one chunk was taken: it has no axis t
    named: dict = {axis: span for axis, span in ranges.items() if axis not in left}
    for key, name in (("axis_units", "units"), ("axis_labels", "labels")):
        texts = record.get(key)
        if isinstance(texts, Mapping):
            of = {str(axis): str(text) for axis, text in texts.items() if every or axis in ranges or axis in typed}
            named[name] = {axis: text for axis, text in of.items() if axis not in left}
    if not any(named.values()):
        return stack
    writer.remark("The axes as they were set for this one.")
    return _call("Scale", stack, **named)


def _two(writer: "_Writer", record: Mapping, stack: _Code | None) -> _Code:
    """XMC(L)D and formulas: they begin a history."""
    sources = record.get("sources")
    if stack is not None or not isinstance(sources, Mapping) or not {"w1", "w2"} <= set(sources):
        raise _CannotWrite("its record is incomplete")
    if (sources["w1"].get("chunks") == "all") != (sources["w2"].get("chunks") == "all"):
        raise _CannotWrite("made of every chunk of one, and the same image of the other")
    w1, w2 = writer.operand(sources["w1"], "w1"), writer.operand(sources["w2"], "w2")
    drift, warp = record.get("drift_yx_px") or (0.0, 0.0), record.get("warp")
    warped = isinstance(warp, Mapping) and bool(warp.get("enabled"))
    if any(float(value) for value in drift) or warped:
        writer.remark("w2 was moved onto w1 by hand, for these two images alone.")
        writer.remark(f"For others: {w2} = Drift({w2}, reference={w1})")
        writer.release(w2)
        # The window turns w2 to run as w1 does, and moves it then.
        turned = record.get("w2_turned")
        if turned is None:
            writer.unsure.append("Whether w1 and w2 lay the same way up was not recorded: if not, the shift of w2 goes the other way.")
        elif turned and warped:
            raise _CannotWrite("w2 was stored the other way up than w1, and warped")
        drift = [-float(value) if axis in (turned or ()) else float(value) for axis, value in zip(("y", "x"), drift)]
        # (The window moves w2 in double precision, and warps it in the same step.)
        double = _Code(f"{w2}.astype(float)")
        if warped:
            matrix = np.array(warp["affine_matrix_xy"], dtype=np.float64)
            matrix[:, 2] += matrix[:, :2] @ drift[::-1]
            moved = _call("Warp", double, matrix.tolist())
        else:
            moved = _call("Shift", double, *drift)
        w2 = writer.let(w2, "w2", moved)
    if record["operation"] in ("xmcd", "interactive_xmcd"):
        dark = _dark_left_out(record)
        if record.get("zero_left_out"):
            writer.remark("The factor of these two images: a part of the region where it was found lay outside w2.")
        elif record.get("zero_region_pixel"):
            return _call("XMCD", w1, w2, zero=tuple(int(value) for value in record["zero_region_pixel"]), **dark)
        factor = float(record.get("factor", 1.0))
        return _call("XMCD", w1, w2, *([] if factor == 1.0 else [factor]), **dark)
    # Not as plain arithmetic, which pairs the layers by number: Image
    # Calculation pairs them by their axes (a scan up and one down).
    return _call("Formula", str(record["formula"]), w1, w2)


def _within(writer: "_Writer", record: Mapping, stack: _Code | None) -> _Code:
    """XMC(L)D of the layers of one stack: it begins a history, too."""
    source = record.get("source")
    if stack is not None or not isinstance(source, Mapping):
        raise _CannotWrite("its record is incomplete")
    if record.get("chunks") == "all":
        raise _CannotWrite("made on every chunk of 4D data")
    whole = writer.operand({**source, **({"chunks": record["chunks"]} if "chunks" in record else {})}, "stack")
    if record["operation"] == "two_layer_xmcd":
        return _call("XMCD", _Code(f"{whole}[0]"), _Code(f"{whole}[1]"), **_dark_left_out(record))
    first, second = ([int(index) for index in record[key]["indices"]] for key in ("w1", "w2"))
    count = int(record.get("source_layer_count", len(first) + len(second)))
    middle = (count + 1) // 2
    if first != list(range(middle)) or second != list(range(middle, count)):
        raise _CannotWrite("the layers were not the two halves of the stack")
    half = writer.new("half")
    writer.lines.append(f"{half} = (len({whole}) + 1) // 2")
    # (Not Average, which goes on without an empty layer: Split Stack has no result then.)
    halves = (_Code(f'{whole}[{part}].astype(float).mean("z", skipna=False)') for part in (f":{half}", f"{half}:"))
    return _call("XMCD", *halves, **_dark_left_out(record))


def _stacked(writer: "_Writer", record: Mapping, stack: _Code | None) -> _Code:
    """MakeStack: it begins a history, too, but for one that gave a stack other values of z."""
    sources = record.get("sources")
    if not isinstance(sources, Mapping) or not sources or (stack is not None and len(sources) > 1):
        raise _CannotWrite("its record is incomplete")
    images = [writer.operand(source, "image") for source in sources.values()] if stack is None else [stack]
    if record.get("values") is None:
        return _call("MakeStack", images)
    return _call("MakeStack", images, [float(value) for value in record["values"]], str(record.get("unit") or ""))


def _stitched(writer: "_Writer", record: Mapping, stack: _Code | None) -> _Code:
    """Stitch, or Save Image of its window."""
    sources = record.get("sources")
    if stack is not None or not isinstance(sources, Mapping) or not sources:
        raise _CannotWrite("its record is incomplete")
    images = [writer.operand(source, "image") for source in sources.values()]
    named = {}
    if record.get("layers") is not None:
        named["layers"] = [int(layer) for layer in record["layers"]]
    for key, neutral in (("factors", 1.0), ("offsets", 0.0)):
        if np.any(np.asarray(record[key], dtype=np.float64) != neutral):
            named[key] = record[key]
    if record["blend"] != "soft":
        named["blend"] = str(record["blend"])
    named.update(_spline(writer, record))
    if record.get("origin_xy") is not None:
        named["origin"] = tuple(float(value) for value in record["origin_xy"])
    if record.get("without_rim"):
        named["without_rim"] = True
    writer.remark("The places are those of these images.")
    places = [tuple(float(value) for value in place) for place in record["places_xy"]]
    return _call("Stitch", images[0] if record.get("of_one_stack") else images, places, **named)


def _magnetization(writer: "_Writer", record: Mapping, stack: _Code | None) -> _Code:
    """One of the maps that MagnetizationMap or its window makes of a stack of XMCD images."""
    from pyathina.magnetization_map import SOURCE, Refused, call_of, settings_from

    sources = record.get("sources")
    if stack is not None or not isinstance(sources, Mapping):
        raise _CannotWrite("its record is incomplete")
    try:
        settings = settings_from(record)
    except Refused:
        raise _CannotWrite("athina 1.65.0 or older made it from two stacks, one for each helicity") from None
    writer.remark("The directions of the light on the image, one for each layer, as they were for these images.")
    call = call_of(settings, writer.operand(sources[SOURCE], "xmcd"))
    if record.get("saved_although"):
        writer.remark(f"athina doubted it: {'; '.join(map(str, record['saved_although']))}")
        call = f"{call[:-1]}, anyway=True)"
    return _Code(f"{call}[{str(record['output_quantity'])!r}]")


_WRITE: dict[str, Callable[["_Writer", Mapping, _Code], _Code]] = {
    "drift_correction": _drift,
    "apply_saved_drift_corrections": _saved_drift,
    **dict.fromkeys(_BY_HAND | {"shift_layers"}, _by_hand),
    "warp_image": lambda _writer, record, stack: _call("Warp", stack, [list(row) for row in record["affine_matrix_xy"]]),
    "average_stack": lambda _writer, _record, stack: _call("Average", stack),
    "average_delete_stack": lambda _writer, _record, stack: _call("Average", stack),
    "rotate_axes": lambda _writer, record, stack: _call("RotateAxes", stack, str(record["permutation"])),
    "normalise_by_image": _normalise,
    "normalise_by_stack": _normalise,
    "normalise_by_line": _normalise,
    "remove_background": _background,
    **dict.fromkeys(REPEATS, _repeated),
    **dict.fromkeys(("partition_region", "partition_layer", "partition_wave", "save_current_view", "equal_lateral_dimensions"), _crop),
    **dict.fromkeys(("remove_images", "extract_images", "save_layer", "extract_image_to_folder"), _layers),
    "set_dataset_scaling": _scaled,
    "set_value_units": lambda _writer, record, stack: _call("Scale", stack, units={"d": str(record["units"])}),
    "spectrum": lambda _writer, record, stack: _call(
        "Spectrum", stack, *(int(value) for value in record["region_pixel"]),
        **({} if record.get("statistic", "mean") == "mean" else {"statistic": record["statistic"]}),
    ),
    **dict.fromkeys(_MADE_OF_TWO, _two),
    **dict.fromkeys(_WITHIN_A_STACK, _within),
    "make_stack": _stacked,
    "magnetization_map": _magnetization,
    "stitch_images": _stitched,
}


# -------------------------------------------------------------- the macro
class _Writer:
    def __init__(self, experiment, words: Words, *, from_files: bool, order: int) -> None:
        self.experiment, self.words, self.from_files, self.order = experiment, words, from_files, order
        self.lines: list[str] = []
        self.given: list[Given] = []
        self._arguments: dict[tuple, Given] = {}  # them, by what they stand for
        self.left_out: list[LeftOut] = []
        self.unsure: list[str] = []
        self.shape: tuple[int, int] | None = None  # of the images, to know which drift was large
        self.backwards = (False, False)  # x, y: whether these axes run from high to low
        self.all_chunks = False  # whether the step at hand is made on all chunks of 4D data
        self.one_image = False  # whether the step at hand was made on a single image
        self._taken: set[str] = set()  # names in use
        self._made: dict[tuple, _Code] = {}  # the datasets there are, and their variables
        self._handed: list[str] = []  # those of them that the steps at hand are going to use
        self._kept: set[str] = set()  # variables that a later step may want as they are
        self._borrowed: set[str] = set()  # datasets of the user's: not to be changed in place
        # What a dataset holds always has layers, rows and columns. Of these
        # variables that is not known: they may be an image without layers
        # (stack[2]), or an array of numpy, which athina's commands refuse.
        self._forms: dict[str, str] = {}  # variable: "image", "array" or "row"
        self._perhaps: set[str] = set()  # those of them that a macro of the user's gave
        self._known: dict[tuple, dict] = {}  # what records keep of datasets, by id and number of steps
        self._history: list[dict] = []  # the one at hand

    # ............................................................ lines
    def new(self, name: str) -> _Code:
        """A name that nothing else has here, nor in athina."""
        def free(one: str) -> bool:
            return not (
                one in self._taken or one in self.words.names or one in self.words.macros
                or hasattr(builtins, one) or keyword.iskeyword(one)
            )

        found, number = name, 2
        while not free(found):
            found, number = f"{name}_{number}", number + 1
        self._taken.add(found)
        return _Code(found)

    def let(self, stack: _Code | None, name: str, expression: str) -> _Code:
        """``stack = expression``: a new variable when there is none, or when
        what it holds may still be wanted."""
        self.fits(expression)
        form = self.form_of(expression)
        if stack is None or stack in self._kept:
            stack = self.new("result" if name in self._taken else name)
        shares = self.shares(expression)
        self.lines.append(f"{stack} = {expression}")
        self._borrowed.discard(stack)
        if shares:
            self._borrowed.add(stack)
        self._forms.pop(stack, None)
        if form in ("image", "array", "row"):
            self._forms[stack] = form
        names = {one.id for one in ast.walk(ast.parse(expression)) if isinstance(one, ast.Name)}
        (self._perhaps.add if names & {*self.words.macros, *self._perhaps} else self._perhaps.discard)(stack)
        return stack

    def shares(self, expression: str) -> bool:
        """Whether an expression can give values of a variable that may still
        be wanted, as stack[1:3] and np.asarray(stack) do, not new ones."""
        node = ast.parse(expression, mode="eval").body
        if isinstance(node, (ast.UnaryOp, ast.BinOp, ast.Compare)):
            return False
        if isinstance(node, ast.Call):
            called = node.func
            if isinstance(called, ast.Name) and (called.id in self.words.macros or called.id in self.words.commands.values()):
                return False  # (a macro has copies: _Typed.with_copies)
            if isinstance(called, ast.Attribute) and called.attr in ("copy", "astype"):
                return False
        return any(isinstance(one, ast.Name) and one.id in self._kept | self._borrowed for one in ast.walk(node))

    def form_of(self, expression: str | ast.expr) -> str:
        """What an expression gives: a "stack" as a dataset is one, an
        "image" (perhaps without layers), an "array" of numpy, a "row" (one
        layer of an array) or a "number"."""
        node = ast.parse(expression, mode="eval").body if isinstance(expression, str) else expression
        if isinstance(node, ast.Constant):
            return "number"
        if isinstance(node, ast.Name):
            return self._forms.get(node.id, "stack")
        if isinstance(node, (ast.UnaryOp, ast.BinOp, ast.Compare)):
            forms = {self.form_of(one) for one in ast.iter_child_nodes(node) if isinstance(one, ast.expr)}
            return next((form for form in ("stack", "image", "array", "row") if form in forms), "number")
        if isinstance(node, ast.Subscript):
            first = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) and node.slice.elts else node.slice
            whole = isinstance(first, (ast.Slice, ast.List)) or isinstance(first, ast.Constant) and first.value is Ellipsis
            of = self.form_of(node.value)
            return of if whole else "row" if of in ("array", "row") else "image"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in self.words.commands.values():
                return "stack"
            return self.form_of(node.args[0]) if node.func.id == "abs" and node.args else "image"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method, of = node.func.attr, node.func.value
            if isinstance(of, ast.Name) and of.id in ("np", "numpy"):
                from pyathina.wave_console import _POINT_BY_POINT

                function = getattr(np, method, None)
                places = range(len(node.args)) if isinstance(function, np.ufunc) else sum(_POINT_BY_POINT.get(function, ()), ())
                if places and node.args:  # as arithmetic: with the axes of what it is given
                    given = _one_by_one(node.args[place] for place in places if place < len(node.args))
                    return next((form for form in ("stack", "image", "array", "row") if form in map(self.form_of, given)), "number")
                return "image" if method in _REDUCE and node.args and self.form_of(node.args[0]) not in ("array", "row") else "array"
            if method in ("isel", "sel"):  # a range or a list of layers, as [0:2]; z=0 takes the layers away
                taken = [word.value for word in node.keywords if word.arg not in ("method", "tolerance", "drop", "missing_dims")]
                ranges = [
                    isinstance(one, ast.List)
                    or isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "slice"
                    for one in taken
                ]
                return self.form_of(of) if ranges and all(ranges) and not node.args else "image"
            windows = isinstance(of, ast.Call) and isinstance(of.func, ast.Attribute) and of.func.attr
            if windows in ("rolling", "rolling_exp", "cumulative", "coarsen") and method != "construct":
                return self.form_of(of.func.value)  # w.rolling(z=2).mean()
            keep = ("copy", "astype","clip", "where", "fillna", "round", "sortby", "head", "tail", "thin")
            return self.form_of(of) if method in keep else "image"
        return "array" if isinstance(node, ast.Attribute) and node.attr in ("values", "data", "xr") else "image"

    def fits(self, line: str) -> None:
        """Refuse a line that takes layers of a variable which may have none
        (it took rows instead: other numbers, and no error), or that gives a
        command an array."""
        nodes = list(ast.walk(ast.parse(line)))
        for node in nodes:
            if isinstance(node, ast.Attribute) and node.attr in ("T", "transpose", "swapaxes"):
                raise _CannotWrite("it swaps axes, which a dataset has in their order: RotateAxes")
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and self._forms.get(node.value.id) == "array":
                if node.attr not in ("copy", "astype"):
                    raise _CannotWrite("it asks something of a dataset that is an array of numpy here")
        if not self._forms:
            return
        for node in nodes:
            given = isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
            if given and node.value.func.id in self.words.macros:
                continue  # a part of what it gives, as it was then
            if isinstance(node, ast.Subscript) and self.form_of(node.value) in ("image", "row"):
                raise _CannotWrite("it takes a part of a single image, which has no layers here")
            if not isinstance(node, ast.Call):
                continue
            called = node.func.id if isinstance(node.func, ast.Name) else ""
            if called in self.words.macros and any(
                isinstance(one, ast.Name) and self._forms.get(one.id) == "image" and one.id not in self._perhaps for one in ast.walk(node)
            ):
                raise _CannotWrite(f"{called} would get a single image that has no layers here")
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("isel", "sel") and self.form_of(node.func.value) == "image":
                if any(word.arg == "z" for word in node.keywords):
                    raise _CannotWrite("it takes a layer of a single image, which has no layers here")
            if called and (called in self.words.commands.values() or called in self.words.macros):
                if any(self.form_of(one) in ("array", "row") for one in _one_by_one(node.args)):
                    raise _CannotWrite(f"{node.func.id} takes no array of numpy")
            elif any(word.arg == "axis" for word in node.keywords) or isinstance(node.func, ast.Attribute) and node.func.attr in _REDUCE:
                inside = [one.id for one in ast.walk(node) if isinstance(one, ast.Name)]
                if any(self._forms.get(name) in ("image", "row") for name in inside):
                    raise _CannotWrite("it counts the axes of a single image, which has no layers here")

    def release(self, stack: _Code) -> None:
        """The variable of another dataset may be used up: should the dataset
        be wanted once more, it is made once more."""
        if stack in {given.name for given in self.given} or self._handed.count(stack) > 1:
            return  # (an argument stays what it was given; and w1 can be the same, or be in w2)
        self._kept.discard(stack)
        self._made = {key: made for key, made in self._made.items() if made != stack}

    def remark(self, text: str) -> None:
        self.lines.append(f"# {text}")

    def leave_out(self, record: Mapping, why: str) -> None:
        """The macro says each time that it does not do this step."""
        left = LeftOut(_title(record), why)
        self.left_out.append(left)
        self.lines.append(f"print({f'Left out: {left}'!r})")

    @contextmanager
    def _as_before_when_refused(self):
        """A step that cannot be written leaves no lines of its other
        datasets behind."""
        state = {key: type(value)(value) for key, value in vars(self).items() if isinstance(value, (list, dict, set))}
        try:
            yield
        except _CannotWrite:
            for key, value in state.items():
                setattr(self, key, value)
            raise

    # ............................................................ the raw data
    def argument(self, origin: _Origin, word: str, *, as_files: bool = False) -> Given:
        """The argument for raw data; the same one when they are wanted again."""
        kind = "dataset"
        if (self.from_files or as_files) and origin.of_files:
            kind = "files" if origin.several or len(origin.files) > 1 else "file"
        if kind == "dataset" and not origin.item_id and not self._raw_dataset(origin) and origin.files:
            kind = "files" if origin.several else "file"  # Load in the middle of a line
        # (Two datasets, or two files, of one name are two: A/w.tif and B/w.tif.)
        raw = self._raw_dataset(origin) if kind == "dataset" else ""
        same = (kind, raw) if raw else (
            kind, origin.called, origin.files, *((origin.item_id, origin.part) if kind == "dataset" else ()),
        )
        if same in self._arguments:
            return self._arguments[same]
        name = word if kind == "dataset" else kind if word == "stack" else f"{word}_{kind}"
        given = Given(
            str(self.new(name)), kind, origin.called, origin.files if kind != "dataset" else (),
            raw, beside=word in ("reference", "other"),
        )
        self.given.append(given)
        self._arguments[same] = given
        return given

    def root(self, origin: _Origin, word: str) -> _Code:
        given = self.argument(origin, word)
        if given.kind == "dataset":
            self._borrowed.add(given.name)
            self._kept.add(given.name)
            return _Code(given.name)
        if origin.part.startswith("LoadTable(") and given.kind == "file":
            told = origin.part.removeprefix("LoadTable(").removesuffix(")")
            return self.let(None, word, _call("LoadTable", _Code(given.name), *([_Code(told)] if told else [])))
        # (Of several files too: each can hold many, and Load(files) then asks which.)
        part = [origin.part] if origin.part and given.kind in ("file", "files") else []
        return self.let(None, word, _call("Load", _Code(given.name), *part))

    def _raw_dataset(self, origin: _Origin) -> str:
        """The dataset with these data as they were before any step: itself, a
        backup of it, or another one of the same files, and of the same part
        of them: an HDF5 file can hold many."""
        items = [item for item in self.experiment.items() if item.full_stack is not None or item.profile is not None]
        first = self.experiment.get(origin.item_id) if origin.item_id else None
        backup = self.experiment.backup_for(first.item_id) if first is not None else None
        for item in (first, backup, *items):
            if item is None or not _as_loaded(_steps(item)):
                continue
            if item in (first, backup):
                return item.item_id
            # (Of several files it was not recorded until 1.71.)
            same_part = part_of(item) == origin.part or origin.several and not origin.part
            if origin.files and _files(item) == origin.files and same_part:
                return item.item_id
        return ""

    def _origin_of(self, source: Mapping, history: list[dict]) -> _Origin:
        """The raw data behind a dataset that a record names."""
        if history and _as_loaded(history[:1]):  # a = Load("w034.tif")
            files = tuple(str(file) for file in (history[0].get("parameters") or {}).get("files") or ())
            part = str(source.get("part") or "")
            return _Origin(command_of(history[0]).partition("=")[0].strip(), files, len(files) > 1, part)
        item = self.experiment.get(str(source.get("item_id") or ""))
        files = source.get("files") if isinstance(source.get("files"), (list, tuple)) else ()
        first = history[0].get("source") if history else None
        # What a line of the console gave has no file itself: that of the
        # dataset that the first step was made on.
        path = str(
            source.get("system_path") or (first.get("system_path") if isinstance(first, Mapping) else "")
            or (_goes_on_from(history[0]).get("file") if history else "")
        )
        if not files and item is not None and _name_and_steps_fit(item, source, history):
            files = _files(item)
        if not files and path and Path(path).suffix:
            files = (path,)
        several = len(files) > 1 or (not files and bool(path))
        if len(files) > 1:
            files = _files_before(tuple(str(file) for file in files), history)
        called = str((first or {}).get("name") or source.get("name") or "") if isinstance(first, Mapping) or not first else ""
        raw = str((first or {}).get("item_id") or source.get("item_id") or "") if isinstance(first, Mapping) or not first else ""
        if several and not files:  # layers were taken out: those of the dataset that has them all still
            loaded = self.experiment.get(raw)
            for one in (loaded, self.experiment.backup_for(raw) if loaded is not None else None):
                # (As text: a record can hold a NaN, or an array, which are not equal to themselves.)
                if one is not None and str(_steps(one)[:1]) in ("[]", str(history[:1])):
                    files = _files_before(_files(one), _steps(one))
                    if files:
                        break
        return _Origin(called, tuple(str(file) for file in files), several, str(source.get("part") or ""), raw)

    # ............................................................ other datasets
    def whole(self, source: Mapping) -> Mapping:
        """A dataset that a step took, with what a step before it in the same
        history keeps of it (it is kept once)."""
        if "shared_steps" in source:
            source = {**source, "history": whole_history(source, self._history)}
            del source["shared_steps"]
        if "history" not in source and "steps" in source:
            return {**source, **self._known.get((source.get("item_id"), source["steps"]), {})}
        return source

    def history_of(self, source: Mapping) -> list[dict]:
        """What had been done to a dataset that a step took."""
        source = self.whole(source)
        history = source.get("history")
        if isinstance(history, (list, tuple)):
            return [record for record in history if isinstance(record, dict)]
        item = self.experiment.get(str(source.get("item_id") or ""))
        return _steps(item)[: source.get("steps")] if item is not None else []

    def operand(self, source: Mapping, word: str) -> _Code:
        """The variable of another dataset, after the lines that make it."""
        source = self.whole(source)
        history = self.history_of(source)
        item = self.experiment.get(str(source.get("item_id") or ""))
        name = str(source.get("name") or word)
        chunks = source.get("chunks")
        chunk = int(chunks[0]) if isinstance(chunks, (list, tuple)) and len(chunks) == 1 else None
        key = (
            str(source.get("item_id") or source.get("system_path") or source.get("files") or name), len(history), chunk,
            str(history[-1]) if history else "",
        )
        if key in self._made:
            self._handed.append(self._made[key])
            return self._made[key]
        origin = self._origin_of(source, history)
        if "history" not in source:  # recorded by an older athina
            if item is None:
                origin = _Origin(name)
                self.unsure.append(f"{name} is not in the experiment any more; what had been done to it was not recorded.")
            elif history and "steps" not in source:
                self.unsure.append(f"The steps of {name} are those that it has now.")
        analysis = source.get("analysis")
        if analysis is None and item is not None and item.profile is not None and "history" not in source:
            analysis = stored_analysis_metadata(item)
        begin = (
            (lambda: self._measured(analysis)) if isinstance(analysis, Mapping) else (lambda: self.root(origin, word))
        )
        shape = source.get("shape")
        shape = shape if isinstance(shape, (list, tuple)) else ()
        four_d = chunks == "all" or (chunk is None and len(shape) == 4)
        made = self.chain(history, begin, word, called=name, chunk=chunk, four_d=four_d, layers=shape[-3] if len(shape) >= 3 else None)
        self._kept.add(made)
        self._made[key] = made
        self._handed.append(made)
        return made

    def _measured(self, analysis: Mapping) -> _Code:
        """A z profile: the mean of a rectangle in every layer of a stack."""
        geometry, parameters = analysis.get("geometry") or {}, analysis.get("parameters") or {}
        source = analysis.get("source")
        if analysis.get("analysis_type") != "z_profile" or not isinstance(source, Mapping):
            raise _CannotWrite("a profile of another kind than a z profile")
        if geometry.get("type") != "rectangular_roi":
            raise _CannotWrite("the area was no rectangle")
        if "complex_part" in parameters:
            raise _CannotWrite("measured on a part of complex values")
        chunk = parameters.get("chunk")
        stack = self.operand({**source, **({} if chunk is None else {"chunks": [int(chunk)]})}, "stack")
        statistic = str(parameters.get("statistic", "mean"))
        spectrum = self.let(None, "spectrum", _call(
            "Spectrum", stack, *(int(value) for value in geometry["pixel"]),
            **({} if statistic == "mean" else {"statistic": statistic}),
        ))
        if "profile_operation" in parameters:
            operation = parameters["profile_operation"]
            step = str(operation.get("operation") or operation.get("name") or "A step of the 1D panel") if isinstance(operation, Mapping) else str(operation)
            self.leave_out({"operation": step}, NO_COMMAND)
        return spectrum

    # ............................................................ a history
    def chain(
        self, history: list[dict], begin: Callable[[], _Code], word: str, *, called: str, chunk: int | None = None, four_d: bool = False,
        layers: int | None = None,
    ) -> _Code:
        """The lines of a history, and the variable that has its result.
        ``begin()`` writes those of the raw data. ``chunk``: the one of 4D data
        that was taken; ``four_d``: all of them. ``layers``: how many the
        result has, where that is known."""
        steps, takes = _chunks_of(history, chunk, four_d)
        stack: _Code | None = None
        outer, self._history = self._history, history
        known, self._known = self._known, dict(self._known)

        def keep_known(records: list[dict]) -> None:
            """What these say of other datasets, for the records after them,
            which may name one of as many steps again (the last such one)."""
            for entry in (one for record in records for one in operands_of(record)):
                steps = whole_history(entry, history)
                if steps is not None:
                    self._known[entry.get("item_id"), len(steps)] = {
                        **{key: value for key, value in entry.items() if key != "shared_steps"}, "history": steps,
                    }

        single = _on_one_image(history, layers)

        def begun() -> _Code:
            return taken(begin(), 0)

        def taken(stack: _Code, index: int) -> _Code:
            """The chunk that the step ``index`` was made on, from there on."""
            if index not in takes:
                return stack
            if self._forms.get(stack) == "image":
                del self._forms[stack]  # (known to be 4D: a macro gave it)
            chunk = self.let(stack, word, f"{stack}[{takes[index]}]")
            if self._forms.get(chunk) == "image":
                del self._forms[chunk]  # a chunk is a stack
            elif self._forms.get(chunk) == "row":
                self._forms[chunk] = "array"
            return chunk

        for group in _groups(history):
            record = history[group.stop - 1]
            keep_known([history[index] for index in group])
            covered = [history[index] for index in group][:-1]
            if stack is not None:
                stack = taken(stack, group.start)
            on_it, whole = steps[group.stop - 1]
            if not on_it:
                continue  # made on other chunks than the one taken
            result, handed = _called_next(history, group.stop, called), len(self._handed)
            self.one_image, self.all_chunks = single[group.stop - 1], whole
            try:
                with self._as_before_when_refused():
                    stack = self._step(record, covered, stack, begun, word, result, whole)
            except _CannotWrite as refused:
                why = str(refused)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                why = "its record is incomplete"
            else:
                del self._handed[handed:]
                continue
            if stack is None:
                stack = self._begun_or_other(record, begun, word)
            for one in covered:  # what the line did by commands is known
                try:
                    with self._as_before_when_refused():
                        if any(not entry.get("item_id") for entry in operands_of(one) if entry is not one.get("source")):
                            raise _CannotWrite("with something that the line worked out")
                        stack = self._step(one, [], stack, begun, word, result, whole)
                except (_CannotWrite, KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
                    self.leave_out(one, str(error) if isinstance(error, _CannotWrite) else "its record is incomplete")
            self.leave_out(record, why)
            del self._handed[handed:]
        stack = begun() if stack is None else taken(stack, len(history))
        self._history, self._known = outer, known
        return stack

    def _begun_or_other(self, record: Mapping, begun: Callable[[], _Code], word: str) -> _Code:
        """What to go on with when the first step cannot be written: the raw
        data; or, when it was made of several datasets, the one that it goes on
        from, or the first where that was not recorded."""
        sources = record.get("sources")
        sources = list(sources.values()) if isinstance(sources, Mapping) else sources
        goes_on_from = _goes_on_from(record)
        if goes_on_from and isinstance(sources, (list, tuple)):  # (none of them after flat = Load(...) - dark)
            sources = [one for one in sources if isinstance(one, Mapping) and one.get("item_id") == goes_on_from.get("item_id")]
        if isinstance(sources, (list, tuple)) and sources and isinstance(sources[0], Mapping):
            try:
                with self._as_before_when_refused():
                    return self.operand(sources[0], word)
            except _CannotWrite:
                pass
        return begun()

    def _step(self, record: dict, covered: list[dict], stack, begun, word: str, result: str, four_d: bool) -> _Code:
        operation = str(record.get("operation", ""))
        text = command_of(record)
        if text:
            return _Typed(self, record, text, stack, begun, word, result).write()
        if operation in _BEGINS:
            return self.let(None, "result", _WRITE[operation](self, record, stack))
        if stack is None:
            stack = begun()
        if operation in _TAKES_CHUNKS:
            if four_d:
                raise _CannotWrite("takes some of the chunks of 4D data")
            return stack  # the one that was taken is taken from the start
        if four_d and isinstance(record.get("chunks"), (list, tuple)):
            raise _CannotWrite(f"made on chunk {', '.join(str(index) for index in record['chunks'])} only")
        write = _WRITE.get(operation)
        if write is None:
            raise _CannotWrite(NOT_REPEATED.get(operation, BY_SCRIPT if "interface" in record else NO_COMMAND))
        made = write(self, record, stack)
        return stack if made == stack else self.let(stack, word, made)

    def in_place(self, stack: _Code, word: str) -> _Code:
        """A variable whose data may be changed: not the user's dataset."""
        if stack in self._borrowed or stack in self._kept:
            return self.let(stack, word, f"{stack}.copy()")
        return stack


def _as_loaded(history: list[dict]) -> bool:
    """Whether these are no steps yet: none at all, or a line of the console
    that loads the data."""
    return not history or (
        len(history) == 1 and re.fullmatch(r"\s*\w+\s*=\s*load\([^()]*\)\s*", command_of(history[0]), re.I) is not None
    )


def _goes_on_from(record: Mapping) -> Mapping:
    """What the result of a line of the console has its axes and metadata of:
    the "file" that it loaded, or the "item_id" of a dataset. Empty where that
    is not recorded."""
    parameters = record.get("parameters")
    parameters = parameters if isinstance(parameters, Mapping) else {}
    if isinstance(parameters.get("goes_on_from"), Mapping):
        return parameters["goes_on_from"]
    files = parameters.get("files") or ()
    return {"file": files[0]} if len(files) == 1 and not record.get("sources") else {}


def _steps(item: ExperimentItem) -> list[dict]:
    return history_in(item.full_stack.data_array.attrs if item.full_stack is not None else item.profile.attrs)


def _files(item: ExperimentItem) -> tuple[str, ...]:
    """The files a dataset came from, one for each layer when there are
    several, as far as they are known."""
    if item.full_stack is None:
        file = file_of_spectrum(item.profile.attrs)
        return (file,) if file else ()
    listed = loaded_files(item.full_stack.data_array.attrs)
    if len(listed) > 1:
        return tuple(listed)
    path = str(item.full_stack.source_path or "")
    return (path,) if Path(path).suffix else ()


def _name_and_steps_fit(item: ExperimentItem, source: Mapping, history: list[dict]) -> bool:
    """Whether the files of ``item`` are those of the dataset it was then."""
    return len(_steps(item)) >= len(history)


def _files_before(files: tuple[str, ...], history: list[dict]) -> tuple[str, ...]:
    """The files of a stack in the order in which it was loaded, from those of
    its layers now; () when that is not known: after a line of the console,
    a script or a macro that may have taken layers, or turned their order."""
    now = files
    for record in reversed(history):
        operation = record.get("operation")
        plain = told_by_its_command(record) or points_stay(command_of(record), rescaled=True)
        if operation in _OTHER_LAYERS or operation == "macro" or "interface" in record and not plain:
            return ()
        if operation == "flip_stack":
            files = files[::-1]
        before, after = (list(record.get(key) or ())[-3:][:1] for key in ("source_shape", "target_shape"))
        if after and before != after:
            files = now  # (other layers than files from here on: nothing turned these)
    return files


def _chunks_of(history: list[dict], chunk: int | None, four_d: bool) -> tuple[list[tuple[bool, bool]], dict[int, int]]:
    """For each step whether it was made on the images asked for, and whether
    the macro makes it on all chunks of 4D data; and which chunk is taken before
    which step. (The one asked for, before the steps with its number, so that
    these are made on it alone; but not before a line of the console, which
    counts the chunks: w[0] = 0.) ``chunk``: the one of the 4D data that the
    history ends with, ``four_d``: all of them."""
    steps: list[tuple[bool, bool]] = []
    takes: dict[int, int] = {}
    is_4d, whole, place = four_d or chunk is not None, four_d, chunk  # after the step at hand

    def needs_all(index: int) -> None:
        nonlocal whole
        if is_4d and not whole and place is not None:
            takes[index + 1] = place
        whole = whole or is_4d

    for index in range(len(history) - 1, -1, -1):
        record = history[index]
        operation, listed = record.get("operation"), record.get("chunks")
        on_it = True
        if record.get(BY_COMMAND):
            pass  # as the line that it is a part of
        elif command_of(record) or "interface" in record:
            needs_all(index)
            shape = next((one["shape"] for one in operands_of(record) if one.get("history_goes_on") and one.get("shape")), None)
            if shape is not None:
                is_4d = len(shape) == 4
            elif operation == "macro" or _CHUNK_COMMAND.search(command_of(record)):
                is_4d = True  # it may have been: recorded by an older athina
            whole, place = is_4d, None
        elif operation in _MADE_OF_TWO | _WITHIN_A_STACK:
            needs_all(index)
        elif operation == "combine_stacks":  # the history is the first stack's
            is_4d = whole = False
        elif operation == "remove_chunks":
            for removed in sorted(int(one) for one in record.get("removed_chunks") or ()) if place is not None else ():
                place += removed <= place
        elif operation in ("swap_z_and_t", "mean_of_chunks", "sum_of_chunks"):
            needs_all(index)
            is_4d, whole, place = True, True, None
        elif isinstance(listed, (list, tuple)):  # made on these chunks of 4D data
            numbers = [int(one) for one in listed]
            if not is_4d:  # and 3D since
                is_4d, place = True, numbers[0] if len(numbers) == 1 else None
                whole = place is None
            elif operation in _TAKES_CHUNKS:
                place = numbers[place] if place is not None and place < len(numbers) else None
            elif not whole:
                on_it = place in numbers
        elif listed is not None and not is_4d:  # one image of all chunks
            is_4d, whole, place = True, True, None
        steps.append((on_it, whole))
    if is_4d and not whole and place is not None:
        takes[0] = place
    return steps[::-1], takes


def _on_one_image(history: list[dict], layers: int | None) -> list[bool]:
    """For each step, whether it was made on a single image, where "one layer
    only" is all there is; as far as the history tells."""
    before: list[bool] = []
    single = False
    for record in history:  # forwards: an average is one image
        before.append(single)
        operation = record.get("operation")
        if operation in ("average_stack", "average_delete_stack"):
            single = True
        elif operation in _MADE_OF_TWO:
            shapes = [entry.get("shape") for entry in operands_of(record)]
            single = bool(shapes) and all(isinstance(shape, (list, tuple)) and len(shape) == 3 and shape[0] == 1 for shape in shapes)
        elif operation in ("save_layer", "partition_layer"):
            single = True
        elif command_of(record) or operation in _OTHER_LAYERS | _WITHIN_A_STACK:
            single = operation in _WITHIN_A_STACK
    after = layers == 1
    for index in range(len(history) - 1, -1, -1):  # backwards from the result
        record = history[index]
        operation = record.get("operation")
        changes = bool(command_of(record)) or operation in _OTHER_LAYERS | _MADE_OF_TWO | _WITHIN_A_STACK | {
            "average_stack", "average_delete_stack", "image_binning", "image_resampling",
        }
        after = after and not changes
        before[index] = before[index] or after
    return before


def _groups(history: list[dict]) -> list[range]:
    """The records that belong together: a line of the console or a macro with
    those of the commands in it."""
    groups: list[range] = []
    begun = 0
    for index, record in enumerate(history):
        if record.get(BY_COMMAND) and index + 1 < len(history):
            continue
        groups.append(range(begun, index + 1))
        begun = index + 1
    return groups


def _called_next(history: list[dict], index: int, called: str) -> str:
    """The name of the dataset that a step left, as the next one read it."""
    if index >= len(history):
        return called
    record = history[index]
    source = record.get("source")
    if isinstance(source, Mapping) and source.get("name"):
        return str(source["name"])
    sources = record.get("sources")
    for entry in sources if isinstance(sources, (list, tuple)) else ():
        if isinstance(entry, Mapping) and (entry.get("history_goes_on") or len(sources) == 1):
            return str(entry.get("name", ""))
    return ""


# ------------------------------------------------------ lines of the console
_GIVE_TRUTH = frozenset({
    "isnan", "isfinite", "isinf", "isclose", "isin", "isnull", "notnull", "logical_and", "logical_or", "logical_not", "logical_xor",
    "greater", "greater_equal", "less", "less_equal", "equal", "not_equal",
})


def _gives_truth(node: ast.expr) -> bool:
    """Whether a line of Python gives true and false, which a dataset keeps as
    1 and 0."""
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, ast.Invert) and _gives_truth(node.operand)
    if isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.Add, ast.Mult))
            and _gives_truth(node.left) and _gives_truth(node.right)
        )
    if isinstance(node, ast.Subscript):
        return _gives_truth(node.value)
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _GIVE_TRUTH


def _as_numbers(node: ast.expr) -> ast.expr:
    """``node.astype(float)``: 1 and 0 for true and false."""
    return ast.Call(ast.Attribute(node, "astype", ast.Load()), [ast.Name("float", ast.Load())], [])


class _IgorCounts(ast.NodeTransformer):
    """In Igor (a > 1) + (b > 1) is 0, 1 or 2; in Python it is an "or"."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.BinOp:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)) and _gives_truth(node.left) and _gives_truth(node.right):
            node.left = _as_numbers(node.left)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.UnaryOp:
        self.generic_visit(node)
        if isinstance(node.op, ast.USub) and _gives_truth(node.operand):
            node.operand = _as_numbers(node.operand)
        return node


class _Typed:
    """A line or a cell of the console, or the call of a macro, with the names
    of the datasets in it replaced by the variables that hold them."""

    def __init__(self, writer: _Writer, record: dict, text: str, stack, begun, word: str, result: str) -> None:
        self.writer, self.record, self.text = writer, record, text
        self.stack, self.begun, self.word, self.result = stack, begun, word, result
        parameters = record.get("parameters") if isinstance(record.get("parameters"), Mapping) else {}
        self.parameters = parameters
        files = [parameters.get(key) or () for key in ("loaded", "files", "files_read")]
        self.files = [str(file) for file in files[0] or dict.fromkeys((*files[1], *files[2]))]
        sources = record.get("sources")
        self.typed_files: dict[str, str | None] | None = None  # the names in the line, and the files they were
        self.sources = [entry for entry in sources if isinstance(entry, Mapping)] if isinstance(sources, (list, tuple)) else []
        self.changed: tuple[str, _Code] | None = None  # the name that the line changes in place, and its variable
        self.bound: list[set[str]] = []  # the names of a comprehension or lambda

    # ............................................................ writing
    def write(self) -> _Code:
        """One statement that gives a dataset its values. What a cell of
        several did to which dataset, up to which line, the history does not
        say: a macro of it that looked right gave other numbers."""
        if self.parameters.get("mode") == "igor" and _INDEXED_OR_CALLED.search(self.text):
            raise _CannotWrite("typed in Igor mode, where it means something else than in Python")
        try:
            body = ast.parse(self.text).body
        except (SyntaxError, ValueError):
            raise _CannotWrite("no line of Python") from None
        if len(body) != 1:
            raise _CannotWrite("several lines typed together")
        statement = self._as_assignment(body[0])
        kept = self.parameters.get("kept")
        if kept and (statement is body[0] or kept != body[0].value.args[1].value):
            raise _CannotWrite("kept on the way by a macro" if self.record.get("operation") == "macro" else "kept on the way by a line")
        if isinstance(statement, ast.Expr):  # a macro, run from the menu
            return self._result(self._part_of(self._expression(statement.value)))
        changed = _changed_in_place(statement)
        then, assigned = self.parameters.get("changed"), changed or _assigned_to(statement)
        if then and assigned and not _is_called(assigned, then):
            raise _CannotWrite("changed on the way by a line")
        if self.parameters.get("mode") == "igor" and assigned:
            statement, changed = self._of_igor(statement, assigned, changed)
        if changed is not None:
            return self._in_place(statement, changed)
        if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name)):
            raise _CannotWrite("a line that athina cannot follow")
        if not self.writer.from_files and self.stack is None and self._only_loads(statement):
            return self.begun()  # the raw dataset
        value = self._expression(statement.value)
        if self.writer.form_of(value) == "number":
            raise _CannotWrite("a number for every pixel")
        if _gives_truth(statement.value):
            # As the dataset was: into true and false, stack[0] = 5 put a 1.
            value = f"({value}).astype(float)"
        return self._result(value)

    def _of_igor(self, statement: ast.stmt, name: str, changed: str | None) -> tuple[ast.stmt, str | None]:
        """``w1 = w2`` in Igor mode gives the values of w2 to w1, point by
        point, and w1 keeps its size and its axes: w1[...] = w2 in Python."""
        statement.value = _IgorCounts().visit(statement.value)
        shape = _without_ones(self.parameters.get("shape") or ())
        for source in map(self.writer.whole, self.sources):
            other = _without_ones(source.get("shape") or shape)
            alike = other == shape or len(other) > 1 and shape[-len(other):] == other
            if not alike and not _is_called(name, str(source.get("name", ""))):
                raise _CannotWrite("typed in Igor mode, which repeats the last points of a smaller wave")
        there = any(_is_called(name, str(source.get("name", ""))) for source in self.sources)
        first = next((
            one.id for one in _in_order(statement.value)
            if isinstance(one, ast.Name) and any(_is_called(one.id, str(source.get("name", ""))) for source in self.sources)
        ), None)
        if changed is not None or not there or first is None or first.casefold() == name.casefold():
            return statement, changed
        all_of_it = ast.Subscript(ast.Name(name, ast.Load()), ast.Constant(...), ast.Store())
        return ast.Assign(targets=[all_of_it], value=statement.value, lineno=0), name

    def _only_loads(self, statement: ast.stmt) -> bool:
        value = statement.value if isinstance(statement, ast.Assign) else None
        return isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id.casefold() == "load"

    def _result(self, expression: str) -> _Code:
        stack = self.stack
        if stack is not None and str(stack) == expression:
            return stack  # Duplicate, Keep
        return self.writer.let(stack, self.word if stack is None else self.word, expression)

    def _part_of(self, call: str) -> str:
        """What a macro returned beside others was called so in its history."""
        if self.record.get("operation") != "macro":
            raise _CannotWrite("a line that gives nothing a name")
        if "returned" not in self.parameters:
            raise _CannotWrite("kept on the way by a macro")
        part = self.parameters["returned"]
        return call if part is None else f"{call}[{part!r}]"

    def _expression(self, node: ast.expr) -> str:
        return ast.unparse(ast.fix_missing_locations(self._with_copies(self._put(node))))

    def _with_copies(self, statement: ast.AST) -> ast.AST:
        """A macro of the user's works on copies in the console, which it may
        change (stack -= dark). So it does here where the line, or a later one,
        needs the variable as it is."""
        uses = [one.id for one in ast.walk(statement) if isinstance(one, ast.Name)]
        again = any(isinstance(one, (ast.comprehension, ast.Lambda)) for one in ast.walk(statement))
        wanted = self.writer._kept | self.writer._borrowed

        def own(value: ast.expr) -> ast.expr:
            if isinstance(value, (ast.List, ast.Tuple)):
                value.elts = [own(one) for one in value.elts]
                return value
            base = value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name) and base.id in self.writer._taken and (again or base.id in wanted or uses.count(base.id) > 1):
                files = (one for one in self.writer.given if one.kind != "dataset")
                if base.id not in {one.name for one in files}:
                    return ast.Call(ast.Attribute(value, "copy", ast.Load()), [], [])
            return value

        for call in [one for one in ast.walk(statement) if isinstance(one, ast.Call)]:
            if isinstance(call.func, ast.Name) and call.func.id in self.writer.words.macros:
                call.args = [own(one) for one in call.args]
                for word in call.keywords:
                    word.value = own(word.value)
        return statement

    def _in_place(self, statement: ast.stmt, name: str) -> _Code:
        """``w[0] = 5`` and ``w += 1``: the variable that they change."""
        outer = self._outer(name)
        if outer is None:
            raise _CannotWrite(f"it uses {name}, which was no dataset")
        variable = self.writer.in_place(outer, self.word)
        if outer == self.stack:
            self.stack = variable
        self.changed = name.casefold(), variable
        line = ast.unparse(ast.fix_missing_locations(self._with_copies(self._put(statement))))
        self.writer.fits(line)
        self.writer.lines += line.splitlines()
        return variable

    def _as_assignment(self, statement: ast.stmt) -> ast.stmt:
        """``Keep(x, "name")`` and ``Duplicate(x, "name")`` as name = x."""
        call = statement.value if isinstance(statement, ast.Expr) else None
        if (
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id.casefold() in ("keep", "duplicate")
            and len(call.args) == 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str)
        ):
            return ast.Assign(targets=[ast.Name(call.args[1].value, ast.Store())], value=call.args[0], lineno=0)
        return statement

    # ............................................................ names
    def _put(self, node: ast.AST) -> ast.AST:
        """``node`` with the names it has in the macro."""
        if isinstance(node, ast.Call):
            return self._put_call(node)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp, ast.Lambda)):
            self.bound.append(_names_bound(node))
            try:
                return self._put_inside(node)
            finally:
                self.bound.pop()
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and all(self._file(one) for one in node.elts):
            return self._load_argument([self._file(one) for one in node.elts], True, as_files=True)
        if isinstance(node, ast.Constant):
            file = self._file(node)
            return self._load_argument([file], False, as_files=True) if file else node
        if isinstance(node, ast.Name):
            return ast.Name(self._name(node.id), node.ctx)
        return self._put_inside(node)

    def _put_inside(self, node: ast.AST) -> ast.AST:
        for key, value in ast.iter_fields(node):
            if isinstance(value, list):
                setattr(node, key, [self._put(one) if isinstance(one, ast.AST) else one for one in value])
            elif isinstance(value, ast.AST) and not isinstance(value, (ast.operator, ast.unaryop, ast.boolop, ast.expr_context)):
                setattr(node, key, self._put(value))
        return node

    def _put_call(self, call: ast.Call) -> ast.AST:
        command = self.writer.words.commands.get(call.func.id.casefold()) if isinstance(call.func, ast.Name) else None
        if command == "W" and call.args and isinstance(call.args[0], ast.Constant):
            found = self._one_of(_typed_as_path(str(call.args[0].value), self.sources))
            if found is None:
                raise _CannotWrite(f"it uses {call.args[0].value}, which athina does not find in its history")
            return ast.Name(str(found), ast.Load())
        if command == "Run" and call.args:
            return self._put(self._called_itself(call))
        if command == "Load" and call.args:
            files, several = self._files_of(call.args[0])
            loaded = self._load_argument(files, several)
            if next(one for one in self.writer.given if one.name == loaded.id).kind == "dataset":
                if len(call.args) > 1 or call.keywords:
                    raise _CannotWrite("it loads a part of a file")
                return loaded  # the raw dataset itself
            call.args[0] = loaded
            call.func.id = command
            call.args[1:] = [self._put(one) for one in call.args[1:]]
            call.keywords = [self._put(one) for one in call.keywords]
            return call
        if command == "LoadTable" and call.args:  # (its file is no dataset: Load reads it otherwise)
            files, several = self._files_of(call.args[0])
            call.args[0] = self._load_argument(files, several, as_files=True)
            call.func.id = command
            return call
        if command is not None and not self._stands_for_data(call.func.id):
            call.func.id = command  # (in another case than athina's)
            call.args = [self._put(one) for one in call.args]
            call.keywords = [self._put(one) for one in call.keywords]
            return call
        return self._put_inside(call)

    @staticmethod
    def _called_itself(call: ast.Call) -> ast.Call:
        """``Run("corrected", w1 * 2)`` as ``corrected(w1 * 2)``: Run is for
        the console."""
        macro, *given = call.args
        name = macro.value if isinstance(macro, ast.Constant) else macro.id if isinstance(macro, ast.Name) else None
        if not isinstance(name, str) or any(isinstance(one, ast.Starred) for one in given):
            raise _CannotWrite("which macro ran is not in the line")
        if any(isinstance(one, (ast.List, ast.Tuple, ast.ListComp)) for one in (*given, *(word.value for word in call.keywords))):
            raise _CannotWrite("one of several runs")
        return ast.Call(ast.Name(name, ast.Load()), given, call.keywords)

    def _stands_for_data(self, name: str) -> bool:
        return any(name in names for names in self.bound) or name in self.writer.words.macros or self._outer(name) is not None

    def _name(self, name: str) -> str:
        small = name.casefold()
        if any(name in names for names in self.bound):
            return name
        if self.changed is not None and small == self.changed[0]:
            return str(self.changed[1])
        outer = self._outer(name)
        if outer is not None:
            return str(outer)
        words = self.writer.words
        if name in words.macros:
            then = str(self.parameters.get("macro") or "")
            if then and words.macros[name].strip() not in then:
                self.writer.unsure.append(f"The macro {name} has been changed since.")
            if re.search(r"\bW\(|\bsession\.", then or words.macros[name]):
                self.writer.unsure.append(f"The macro {name} reads datasets by their names: it takes them as they are when it runs.")
            return name
        if name in words.names or hasattr(builtins, name):
            return name
        if self.record.get("operation") == "macro" and re.search(rf"^def {re.escape(name)}\(", str(self.parameters.get("macro") or ""), re.M):
            raise _CannotWrite(f"the macro {name} is not in My Macros any more")
        raise _CannotWrite(f"it uses {name}, which was no dataset")

    def _outer(self, name: str) -> _Code | None:
        """The variable of a dataset of the experiment that the line read."""
        return self._one_of([source for source in self.sources if _is_called(name, str(source.get("name", "")))])

    def _one_of(self, sources: list[Mapping]) -> _Code | None:
        """The variable of the dataset that a name in the line fits."""
        if not sources:
            return None
        source = sources[0]
        called = str(source.get("name", ""))
        if any(one.get("item_id") != source.get("item_id") for one in sources):
            raise _CannotWrite(f"it uses several datasets called {called}, and which one is meant is not recorded")
        goes_on = source.get("history_goes_on") or (
            # Until 1.62 it was not recorded which one it was.
            self.stack is not None and "history" not in source and "steps" not in source and source is self.sources[0]
        )
        if goes_on:
            if self.stack is None:
                self.stack = self.begun()
            return self.stack
        return self.writer.operand(source, self.word if len(self.sources) == 1 else identifier(called))

    # ............................................................ files
    def _file(self, node: ast.AST) -> str:
        """The file that was read, when ``node`` is its path."""
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str) or not node.value.strip() or not self.files:
            return ""
        if self.typed_files is None:
            names = [
                one.value for one in ast.walk(ast.parse(self.text))
                if isinstance(one, ast.Constant) and isinstance(one.value, str) and one.value.strip()
            ]
            self.typed_files = files_typed(names, self.files)
        file = self.typed_files.get(node.value, "")
        if file is None:
            raise _CannotWrite(f"which of its files {node.value} was is not recorded")
        return file

    def _files_of(self, node: ast.expr) -> tuple[list[str], bool]:
        """(the files that Load read, whether it was given several)."""
        if isinstance(node, (ast.List, ast.Tuple)):
            files = [self._file(one) for one in node.elts]
            if all(files):
                return files, True
        elif file := self._file(node):
            return [file], False
        loads = [
            one for one in ast.walk(ast.parse(self.text))
            if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id.casefold() == "load"
        ]
        if len(loads) == 1 and self.files and isinstance(node, (ast.Constant, ast.List, ast.Tuple)):
            return self.files, True  # a pattern, a folder
        raise _CannotWrite("the name of a file was put together in the line")

    def _load_argument(self, files: list[str], several: bool, *, as_files: bool = False) -> ast.Name:
        """The argument for these files; ``as_files``: not a dataset of them,
        the line gives them to a macro that loads them itself."""
        called = name_of(files[0]) if len(files) == 1 else folder_name_of(files[0])
        given = self.writer.argument(_Origin(called, tuple(files), several), self.word, as_files=as_files)
        return ast.Name(given.name, ast.Load())


def files_typed(names: list[str], files: list[str]) -> dict[str, str | None]:
    """Which of the ``files`` that a line read each name in it was: from the
    folder in which all of them fit (``"w.tif"`` and ``"../minus/w.tif"``), or
    the one file that ends so. None: it may be several. Names that are none of
    the files, a pattern or a text, are left out."""
    system = ntpath if any(re.match(r"[A-Za-z]:|\\\\", file) for file in files) else posixpath

    def plain(path: str) -> str:
        return system.normcase(system.normpath(path))

    def parts(path: str) -> list[str]:
        return [part for part in plain(path).split(system.sep) if part]

    known = {plain(file): file for file in files}
    ends: dict[str, list[str]] = {}  # name: the files that end so
    for name in dict.fromkeys(names):
        typed = system.expanduser(name)
        end = [part for part in parts(typed) if part != ".."]
        found = [plain(typed)] if system.isabs(typed) else [one for one in known if end and end != ["."] and parts(one)[-len(end):] == end]
        if any(one in known for one in found):
            ends[name] = found
    folders = {
        one[: len(one) - len(plain(name))] for name, found in ends.items()
        if not system.isabs(system.expanduser(name)) and parts(name)[:1] != [".."] for one in found
    }
    fits = []
    for folder in folders:
        there = {name: known.get(plain(system.join(folder, system.expanduser(name)))) for name in ends}
        if all(there.values()) and there not in fits:
            fits.append(there)
    whole = [there for there in fits if set(there.values()) == set(known.values())] or fits
    if len(whole) == 1:
        return whole[0]
    return {name: known[found[0]] if len(found) == 1 else None for name, found in ends.items()}


def _names_bound(node: ast.AST) -> set[str]:
    """The names that live in a comprehension or lambda only."""
    if isinstance(node, ast.Lambda):
        return {one.arg for one in ast.walk(node.args) if isinstance(one, ast.arg)}
    return {
        one.id for part in node.generators for one in ast.walk(part.target) if isinstance(one, ast.Name)
    }


def _one_by_one(given) -> list[ast.expr]:
    """What a call is given, a list's or tuple's parts one by one."""
    return [part for one in given for part in (one.elts if isinstance(one, (ast.List, ast.Tuple)) else [one])]


def _is_called(name: str, dataset: str) -> bool:
    """Whether a name in a line is that dataset, "Data 1" as Data_1, say."""
    from pyathina.wave_console import wave_alias

    return name.casefold() in (dataset.casefold(), wave_alias(dataset).casefold())


def _typed_as_path(text: str, sources: list[Mapping]) -> list[Mapping]:
    """The datasets that ``W("root:sub:name")`` can mean: a name may have : or
    / in it (scan.h5:/entry/data), and two folders a dataset of one name."""
    from pyathina.wave_console import wave_alias

    def ends(path: str) -> str:
        return "/" + re.sub(r"[:/]+", "/", path).strip("/").casefold()

    def places(source: Mapping) -> list[str]:
        name = str(source.get("name", ""))
        path = str(source.get("data_browser_path") or name)
        return [ends(path), ends(path.removesuffix(name) + wave_alias(name))]

    # (Which folder "..:sub:name" began in is not recorded: sub:name.)
    typed = ends(re.sub(r"^(.*[:/])?\.\.?[:/]", "", text))
    return [one for one in sources if _is_called(text, str(one.get("name", "")))] or [
        one for one in sources if any(place.endswith(typed) for place in places(one))
    ]


def _assigned_to(statement: ast.stmt) -> str:
    """The name that ``name = …`` gives; "" for another line."""
    target = statement.targets[0] if isinstance(statement, ast.Assign) and len(statement.targets) == 1 else None
    return target.id if isinstance(target, ast.Name) else ""


def _without_ones(shape) -> list[int]:
    """The size of an image as rows and columns, however it was kept."""
    sizes = [int(size) for size in shape]
    while len(sizes) > 1 and sizes[0] == 1:
        del sizes[0]
    return sizes


def _in_order(node: ast.AST) -> Iterator[ast.AST]:
    """The parts of an expression from left to right."""
    yield node
    for part in ast.iter_child_nodes(node):
        yield from _in_order(part)


def _changed_in_place(statement: ast.stmt) -> str | None:
    """The name whose data ``w[0] = 5`` or ``w += 1`` change."""
    if isinstance(statement, ast.AugAssign):
        target = statement.target
    elif isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], (ast.Subscript, ast.Attribute)):
        target = statement.targets[0]
    else:
        return None
    while isinstance(target, (ast.Subscript, ast.Attribute)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None


# ------------------------------------------------------------------ all of it
def has_steps(item: ExperimentItem | None) -> bool:
    """Whether there is something to write a macro from."""
    if item is None or (item.full_stack is None and item.profile is None):
        return False
    return not _as_loaded(_steps(item)) or (item.full_stack is None and stored_analysis_metadata(item) is not None)


def written(
    experiment, item: ExperimentItem, words: Words, name: str = "", *, from_files: bool = True, order: int = 1,
) -> Written:
    """The macro that makes ``item`` again. ``from_files``: its arguments are
    the raw files, as far as they are known, else raw datasets. ``order``: the
    interpolation that Drift takes by itself (Preferences)."""
    if not has_steps(item):
        made = (item.profile.attrs if item.profile is not None else {}).get(PROFILE_OPERATION_METADATA_KEY)
        if isinstance(made, Mapping):  # by a window that writes no steps: Plot Y vs X, Stitch
            of = ", ".join(str(one.get("name", "")) for one in made.get("input_profiles") or () if one.get("name"))
            raise NothingToWrite(f"{item.name} was made of {of or 'other datasets'}: that step cannot be written as a macro.")
        raise NothingToWrite(f"No steps are recorded for {item.name}: it is as it was loaded.")
    writer = _Writer(experiment, words, from_files=from_files, order=int(order))
    source = operand_metadata(item, data_browser_path=experiment.item_path(item.item_id))
    history = _steps(item)
    if item.full_stack is not None:
        stack = item.full_stack
        writer.shape = tuple(stack.shape2d)
        writer.backwards = _runs_backwards(stack.x_coords), _runs_backwards(stack.y_coords)
        origin = writer._origin_of(source, history)
        begin = lambda: writer.root(origin, "stack")  # noqa: E731
    else:
        analysis = stored_analysis_metadata(item)
        origin = writer._origin_of(source, history)
        begin = (lambda: writer._measured(analysis)) if analysis is not None else (lambda: writer.root(origin, "spectrum"))
    try:
        result = writer.chain(
            history, begin, "stack", called=item.name, four_d=item.full_stack is not None and item.is_4d,
            layers=item.stack.n_images if item.stack is not None else None,
        )
    except _CannotWrite as refused:
        raise NothingToWrite(f"{item.name}: {refused}.") from None
    except RecursionError:
        raise NothingToWrite(f"{item.name}: its history refers to itself.") from None
    does = [line for line in writer.lines if not line.startswith(("#", "print(")) and not re.fullmatch(r"\w+ = Load\([^()]*\)", line)]
    if not does:
        why = f" Not possible: {writer.left_out[0]}." if writer.left_out else ""
        raise NothingToWrite(f"{item.name}: none of its steps can be written as a macro.{why}")
    name = name or suggested_name(writer.lines, words)
    given = sorted(writer.given, key=lambda one: one.beside)  # (in their order otherwise)
    text = _function(name, item.name, given, writer.lines, result)
    ast.parse(text)
    return Written(name, text, given, writer.left_out, list(dict.fromkeys(writer.unsure)))


def suggested_name(lines: list[str], words: Words) -> str:
    """A name from the last steps: normalise_drift_average_xmcd."""
    found: list[str] = []
    for line in lines:
        if not line.startswith(("#", "print(")):
            inside = [one for one in re.findall(r"\b([A-Z]\w*)\(", line) if one in words.commands.values()]
            found += reversed(inside)  # (the innermost is done first)
    steps = [step for step in dict.fromkeys(step.casefold() for step in found) if step not in ("load", "keep", "w", "selectlayers")]
    name = "_".join(steps[-4:]) or "formula"
    taken = {*words.commands, *(one.casefold() for one in words.names), *(one.casefold() for one in words.macros)}
    name = f"my_{name}" if name in words.commands or name in words.names else name
    number, unique = 2, name
    while unique in taken:
        unique, number = f"{name}_{number}", number + 1
    return unique


def _function(name: str, dataset: str, given: list[Given], lines: list[str], result: _Code) -> str:
    """The text of the macro."""
    hints = []
    for one in given:
        if one.kind == "files":
            what = f"the images of a raw stack, those of {one.called} for {dataset}."
        elif one.kind == "file":
            what = f"raw data, {name_of(one.files[0]) if one.files else one.called} for {dataset}."
        else:
            what = f"raw data, {one.called} for {dataset}." if one.called else "a dataset."
        hints.append(f"    {one.name}: {_in_a_text(what)}")
    documentation = f'    """The steps of {_in_a_text(dataset)}, from its history.'
    documentation += "\n\n" + "\n".join(hints) + '\n    """' if hints else '"""'
    body = [_broken(f"    {line}") for line in lines] + [f"    return {result}"]
    return "\n".join([f"def {name}({', '.join(one.name for one in given)}):", documentation, *body]) + "\n"


def _in_a_text(text: str) -> str:
    """A name between the quotes of a documentation."""
    return " ".join(str(text).replace("\\", "/").replace('"', "'").split())


# ------------------------------------------------------------------- Check
def values_for(given: list[Given]) -> dict[str, object]:
    """What the arguments were for the dataset, as a macro is given them."""
    return {
        one.name: [Path(file) for file in one.files] if one.kind == "files" else Path(one.files[0]) if one.kind == "file"
        else Dataset(one.item_id, one.name, one.called, one.called)
        for one in given
    }


def tried(
    console, file: MacroFile, made: Written, item: ExperimentItem, *, stopped=lambda: False, before: int = 0,
    look: Callable[[], None] | None = None,
) -> tuple[bool | None, str]:
    """Run the macro (it is in ``file``, after ``before`` lines of the user's)
    on what ``item`` was made of, and compare (``look()`` after each image). (True, "The same ..."), (False, "Not the same ..."), or None with
    why it did not come to its end. Nothing of it stays in the experiment."""
    from pyathina.scripting import PyAthinaSession, _as_profile
    from pyathina.wave_console import _storable

    results: list = []

    def take(_console, result, _stem, _name, _outcome) -> None:
        data = _storable(result)
        if data is None:
            raise ValueError("The macro gives no data.")
        results.append(_as_profile(data) if np.ndim(data) == 1 else PyAthinaSession._as_stack(data, name=item.name).data_array)

    steps = console.steps_made
    outcome = run(console, file, made.name, values_for(made.given), None, stopped=stopped, keep=take)
    with redirect_stdout(StringIO()):
        console.take_back_to(steps)
    if outcome.cancelled:
        return None, "Cancelled."
    if not results:
        line = outcome.line or 0
        place = f"Line {line - before}: " if line > before else f"Line {line} of macros.py: " if line else ""
        return None, f"It did not run to its end. {place}{outcome.error} {outcome.advice}".strip()
    return compared(item, results[0], look)


def compared(item: ExperimentItem, theirs, told: Callable[[], None] | None = None) -> tuple[bool, str]:
    """(whether the macro's result, as the data of a dataset, is ``item``,
    that in words). ``told()`` after each image."""
    ours = item.full_stack.data_array if item.full_stack is not None else item.profile
    if ours.shape != theirs.shape:
        return False, f"Not the same: the macro gives {_size(theirs.shape)}, {item.name} has {_size(ours.shape)}."
    one, other = np.asarray(ours.values), np.asarray(theirs.values)
    kind = np.complex128 if np.iscomplexobj(one) or np.iscomplexobj(other) else np.float64
    # One image after the other: as a whole it took the memory of a dozen stacks.
    rows = one.reshape(-1, *one.shape[-2:]) if one.ndim > 2 else one[np.newaxis]
    others = other.reshape(rows.shape)
    # Rounding is of the size of a pixel's own value, or of a usual one (what
    # was subtracted there): not of one that was divided by nearly nothing.
    steps = [max(1, size // 128) if rows.size > 10**7 else 1 for size in rows.shape[1:]]
    seen = np.abs(_finite(rows[(slice(None), *(slice(None, None, step) for step in steps))]))
    seen = seen[seen > 0].astype(np.float64)
    typical = min(float(np.percentile(seen, 99)), 1e3 * float(np.median(seen))) if seen.size else 0.0
    gaps = beyond = 0
    largest = 0.0
    for mine, its in zip(rows, others):
        if told is not None:
            told()
        if np.array_equal(mine, its):
            continue
        mine, its = mine.astype(kind), its.astype(kind)
        gaps += int(np.count_nonzero((np.isnan(mine.real) != np.isnan(its.real)) | (np.isnan(mine.imag) != np.isnan(its.imag))))
        apart = _apart(mine, its)
        largest = max(largest, float(np.nanmax(apart, initial=0.0)))
        sizes = np.abs(_finite(mine))
        beyond += int(np.count_nonzero(apart > 1e-6 * np.maximum(sizes, typical)))
    if gaps:
        return False, f"Not the same: {gaps} pixels have a value in one of them only."
    axes = _axes_apart(ours, theirs)
    if beyond:
        # (As double: numpy puts no infinity beside whole numbers.)
        low = min(float(np.nanmin(row.real.astype(np.float64), initial=np.inf)) for row in rows)
        high = max(float(np.nanmax(row.real.astype(np.float64), initial=-np.inf)) for row in rows)
        reach = f" (they go from {low:.4g} to {high:.4g})" if low <= high else ""
        return False, f"Not the same: {beyond} of {one.size} values of {item.name} differ, by up to {largest:.3g}{reach}."
    if axes:
        return False, f"The values are the same, the {axes} axis is another."
    if largest:
        return True, f"The same as {item.name}, but for rounding (at most {largest:.1g})."
    return True, f"The same as {item.name}, in every value."


def _finite(values: np.ndarray) -> np.ndarray:
    """0 for what is not finite, in the real and the imaginary part each."""
    if np.iscomplexobj(values):
        return _finite(values.real) + 1j * _finite(values.imag)
    return np.where(np.isfinite(values), values, 0)


def _apart(mine: np.ndarray, its: np.ndarray) -> np.ndarray:
    """How far the values lie apart; 0 where both have none. Real and imaginary
    parts each: of values with one part missing the other can differ."""
    if np.iscomplexobj(mine):
        return np.hypot(_apart(mine.real, its.real), _apart(mine.imag, its.imag))
    with np.errstate(invalid="ignore"):
        apart = np.abs(mine - its)
    apart[(mine == its) | np.isnan(apart)] = 0.0  # (inf - inf)
    return apart


def _axes_apart(ours, theirs) -> str:
    """The first axis whose numbers differ (one image has no z to speak of):
    by more than a thousandth of a step, or their own rounding."""
    for axis, other in zip(ours.dims, theirs.dims):
        if axis == "z" and ours.ndim > 1 and ours.sizes["z"] == 1:
            continue
        if axis in ours.coords and other in theirs.coords:
            here, there = (np.asarray(array.coords[name].values, dtype=np.float64) for array, name in ((ours, axis), (theirs, other)))
            known = here[np.isfinite(here)]
            size = float(np.max(np.abs(known), initial=0.0))
            steps = np.abs(np.diff(known))
            steps = steps[steps > 0]
            # (Of times in seconds since 1970, 1e-9 of their size is more than a step.)
            allowed = min(2e-9 * size, 1e-3 * float(np.median(steps))) if steps.size else 1e-12 * size
            allowed += 5e-15 * size  # numbers written with 15 digits
            if not np.allclose(here, there, rtol=0.0, atol=allowed, equal_nan=True):
                return str(axis)
    return ""


def _size(shape) -> str:
    return " × ".join(str(number) for number in reversed(shape))
