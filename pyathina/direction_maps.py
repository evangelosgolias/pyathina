"""Maps of a direction, as that of the magnetization: how a dataset says that
it is one, and where its directions lie on its image.

A map of an axis (XMLD) cannot tell θ from θ + 180°. A map of a direction can:
its values go once round in 360°, stored from -180 to 180. Shown or averaged
as axes, opposite domains would be one and the same, so such a map carries a
mark in its metadata (:func:`mark_direction_map`), as the map of an XMLD fit
carries its quantity.

The mark says where the value 0 points on the image: to the right on an image
that lies as in the lab, along -FoVRot on one that was only flipped. What was
done to the image since is in its history, and is followed step by step from
there (:func:`directions_on_image`), as for the XMLD maps
(:mod:`pyathina.image_frame`): "The light's arrow is glued to each image.
Turn the image back, and its arrow turns with it", and so do the directions
found with it. After a step that does not say what it moved, they are not
known any more, and None says so.

The map of the size that belongs to the directions has a mark too
(:func:`mark_size_map`): the arrows count each pixel by it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from numbers import Integral, Real
import re

import numpy as np

from pyathina import complex_data
from pyathina.console_lines import (
    calculates_first, calculates_nothing, command_of, operation_key, step_moves_nothing, told_by_its_command,
    with_plain_names,
)
from pyathina.experiment import DRAWING_METADATA_KEY
from pyathina.image_frame import (
    NEGLIGIBLE_TURN, Frame, Image, _after, _own_chunks, _records, _runs_backwards, folded_turn, lie_alike,
    turned_by_drift,
)
from pyathina.image_operations import ANGLE_UNITS, RADIAN_UNITS, fitted_directions, is_angle_map, is_numbered_map
from pyathina.models import ImageStack

DIRECTION_MAP_KEY = "pyathina_direction_map"
DIRECTION, SIZE = "direction", "size"
WHOLE_TURN = 360
# (Maps of the magnetization until 1.65.0 could count from the "first image".)
LAB, FIRST_IMAGE, IMAGE = "lab", "first image", "image"
# Where the values of a map can start: it goes on for one turn from there.
_STARTS = (-180.0, 0.0, -90.0, 90.0, -270.0, -360.0)
# Steps after which every value is still an angle: they move, cut
# out, merge or smooth pixels (means of angles are circular). After any other
# (a threshold, a formula in the console) the values can be anything.
_KEEP_ANGLES = frozenset({
    "rotate_image", "rotate_image_from_metadata", "rotate_axes", "flip_stack", "set_dataset_scaling", "set_value_units",
    "image_binning", "image_resampling", "partition_region", "partition_wave", "partition_layer",
    "equal_lateral_dimensions", "save_layer", "extract_images", "extract_image_to_folder", "remove_images",
    "extract_chunks", "split_chunks", "remove_chunks", "arrow_map_blocks", "save_current_view",
    "apply_image_filter", "average_stack", "average_delete_stack", "mean_of_chunks", "swap_z_and_t", "slice",
    "drift_correction", "apply_saved_drift_corrections", "global_reference_drift", "linear_drift_correction",
    "manual_drift_image", "manual_cascade_drift", "manual_click_drift", "edit_data",
})
# Steps that put images of other datasets beside them, or in their place: with
# values of another unit the dataset has none afterwards. So has the result of
# a calculation, but for a mask (where(w2 > 0.1, w1, nan)), which keeps w1's.
_JOIN_ANGLES = frozenset({
    "append_images", "insert_images", "combine_stacks", "make_stack", "unpack_to_source",
    "image_calculation", "interactive_image_calculation",
})
# athina's own commands of the console that take pixels of a map of angles as
# they are, or their circular means, and turn nothing.
_CONSOLE_KEEPS = re.compile(
    r"\s*\w+\s*=\s*(?:applydrift|average|bin|crop|drift|duplicate|removelayers|resample|reverse|selectlayers|shift)"
    r"\([^()]*\)\s*;?\s*",
    re.IGNORECASE,
)
# A mask typed there: m[amp < 100] = np.nan, m = np.where(amp > 100, m, np.nan).
# (Its brackets, to the third within one another, must close.)
_PLAIN, _NO_VALUE = r"[^()=;\n]|[<>=!]=", r"(?:(?:np|numpy)\.)?nan"
_CONDITION = rf"(?:{_PLAIN}|\((?:{_PLAIN}|\((?:{_PLAIN})*\))*\))+"
_CONSOLE_MASK = re.compile(
    rf"\s*(?:\w+\s*\[{_CONDITION}\]\s*=\s*{_NO_VALUE}"
    rf"|(\w+)\s*=\s*(?:(?:np|numpy)\.)?where\({_CONDITION},\s*(?:\1\s*,\s*{_NO_VALUE}|{_NO_VALUE}\s*,\s*\1)\s*\))\s*;?\s*",
    re.IGNORECASE,
)


# ---------------------------------------------------------------- the mark
def mark_direction_map(
    attrs: dict, period: int = WHOLE_TURN, *, zero: float | None, anticlockwise: bool = True,
    of: str = LAB, map_id: str = "",
) -> None:
    """Say in the metadata ``attrs`` of a dataset that its values are
    directions, in degrees (or radians, when its units say so).

    ``zero``: the direction on the image, in degrees anticlockwise from the
    right as seen, in which the value 0 points: 0 on an image turned to the
    lab, -FoVRot on one that was only flipped, None when it is not known.
    ``anticlockwise``: False on an image that shows the sample mirrored.
    ``of``: what the values count from, the right of the "lab", or that of the
    "image" that they were found on. ``map_id``: any text that the maps
    of one calculation share, to find each other. Later steps are read from the
    history, so the mark is made when the pixels are made; whether the record of
    the calculation is written before or after it does not matter."""
    if int(period) != WHOLE_TURN:
        raise ValueError("A map of a direction has a period of 360°.")
    if str(attrs.setdefault("units", "deg") or "").strip().casefold() not in ANGLE_UNITS:
        raise ValueError(f"A map of a direction is in degrees or radians, not in {attrs['units'] or 'no unit'}.")
    _mark(attrs, DIRECTION, zero, anticlockwise, of, map_id)


def mark_size_map(
    attrs: dict, *, zero: float | None, anticlockwise: bool = True, of: str = LAB, map_id: str,
) -> None:
    """Say that a dataset is the size that belongs to the directions of the
    same ``map_id``: its arrows take it as their weight. The others are those of
    :func:`mark_direction_map`, by which the two are known to lie alike."""
    _mark(attrs, SIZE, zero, anticlockwise, of, map_id)


def _mark(attrs: dict, holds: str, zero: float | None, anticlockwise: bool, of: str, map_id: str) -> None:
    if zero is not None and not math.isfinite(float(zero)):
        raise ValueError("The direction of 0° on the image must be a number.")
    if of not in (LAB, FIRST_IMAGE, IMAGE):
        raise ValueError(f"Directions count from the '{LAB}' or the '{IMAGE}'.")
    attrs[DIRECTION_MAP_KEY] = {
        "holds": holds,
        "period": WHOLE_TURN,
        "zero": None if zero is None else folded_turn(zero),
        "anticlockwise": bool(anticlockwise),
        "of": of,
        "map_id": str(map_id),
        "steps_before": len(_records(attrs)),
    }


def mark_of(stack: ImageStack, holds: str = DIRECTION) -> dict | None:
    """The mark of ``stack`` when it ``holds`` directions (or their size)."""
    mark = stack.data_array.attrs.get(DIRECTION_MAP_KEY)
    if not isinstance(mark, Mapping) or mark.get("holds") != holds or mark.get("period") != WHOLE_TURN:
        return None
    return dict(mark)


def is_direction_map(stack: ImageStack) -> bool:
    """Whether the values of ``stack`` are directions, which go once round in
    360°. A mask of such a map, say, has its mark but no unit of angles."""
    return mark_of(stack) is not None and is_angle_map(stack) and not complex_data.is_complex(stack)


# ----------------------------------------------------------- on the image
def keeps_angles(entry: dict, stack: ImageStack) -> bool:
    """Whether the values of ``stack`` are still angles after the step
    ``entry`` of its history (an unsharp mask goes beyond the angles beside
    a border). Of the lines of the console: after athina's own commands, a mask,
    and those that calculate nothing."""
    if operation_key(entry) == "console":
        line = with_plain_names(command_of(entry))
        if calculates_nothing(entry) or _CONSOLE_MASK.fullmatch(line):
            return True
        return not calculates_first(entry) and (
            told_by_its_command(entry) or bool(_CONSOLE_KEEPS.fullmatch(line)) and step_moves_nothing(entry)
        )
    if entry.get("operation") in _JOIN_ANGLES:
        return is_angle_map(stack)
    return entry.get("operation") in _KEEP_ANGLES and entry.get("method") != "unsharp"


def _still_directions(record: Mapping, stack: ImageStack) -> bool:
    """Whether the values are still directions after a step of the history."""
    return keeps_angles(dict(record), stack) or operation_key(record) == "shift_layers"


def _followed(stack: ImageStack, mark: Mapping, chunk: int | None) -> Frame | None:
    """How the image lies now against its directions as they count, by the
    mark and the steps after it; None when a step does not say it."""
    zero, before = mark.get("zero"), mark.get("steps_before")
    records = _records(stack.data_array.attrs)
    if not isinstance(zero, Real) or not isinstance(before, Integral) or len(records) < before:
        return None
    backwards = _runs_backwards(stack.x_coords), _runs_backwards(stack.y_coords)
    frame = Frame("lab", not mark.get("anticlockwise", True), folded_turn(zero))
    for record, (on_it, place) in list(zip(records, _own_chunks(records, chunk)))[before:]:
        if mark.get("holds") == DIRECTION and not _still_directions(record, stack):
            return None
        if operation_key(record) == "console":
            if told_by_its_command(record):
                continue  # the step before it, the command's own, says all
            # (Its own account of how the images lay counts from the camera's.)
            round_now = record.get("reversed_axes") or ()
            after = None if not step_moves_nothing(record) else frame.then(flip_x="x" in round_now, flip_y="y" in round_now)
        else:
            after = None if turned_by_drift(record) else _after(Image(frame), record, backwards)
        if not on_it:
            if place is None and after != frame:
                return None  # some of the chunks were turned, not known which
            continue
        if after is None:
            return None
        frame = after
    return frame


def directions_on_image(stack: ImageStack, holds: str = DIRECTION) -> tuple[bool, float] | None:
    """(anticlockwise, offset): on the image of ``stack`` the value v points
    along v + offset (degrees, anticlockwise from the right as seen), or along
    offset - v when the image shows the sample mirrored. None when it is no
    map of directions, or when a step after it was made does not say how it
    moved the pixels. Of 4D data: of the chunk ``stack`` is, or of all."""
    mark = mark_of(stack, holds)
    if mark is None or (holds == DIRECTION and not is_direction_map(stack)):
        return None
    if stack.is_4d and stack.chunk_info is None:
        chunks: Sequence[int | None] = range(stack.n_chunks)
    else:
        chunks = [None if stack.chunk_info is None else stack.chunk_info.index]
    frames = [_followed(stack, mark, chunk) for chunk in chunks]
    if frames[0] is None or not all(frame is not None and frame.agrees(frames[0]) for frame in frames):
        return None
    return not frames[0].flipped, frames[0].turn


def same_directions(first: tuple[bool, float] | None, second: tuple[bool, float] | None) -> bool | None:
    """Whether two answers of :func:`directions_on_image` are one; None when
    one is not known."""
    if first is None or second is None:
        return None
    return first[0] == second[0] and abs(folded_turn(first[1] - second[1])) < NEGLIGIBLE_TURN


def _since_it_was_made(stack: ImageStack) -> tuple[str, Frame | None]:
    """Of a map of the magnetization or of an XMLD fit: what the maps of one
    calculation share (the fingerprint of the XMCD images, the fit's id), and
    how its image lies now against the one it was then. ("", None) for other
    data."""
    if stack.is_4d and stack.chunk_info is None:
        return "", None
    for index, record in enumerate(_records(stack.data_array.attrs)):
        made, sources = "", record.get("sources")
        if record.get("operation") == "magnetization_map" and isinstance(sources, Mapping):
            source = sources.get("xmcd")
            made = source.get("fingerprint") if isinstance(source, Mapping) else ""
        elif record.get("operation") == "xmld_map_fit":
            made = record.get("fit_id")
        if made:
            chunk = None if stack.chunk_info is None else stack.chunk_info.index
            return str(made), _followed(stack, {"zero": 0.0, "steps_before": index + 1}, chunk)
    return "", None


def maps_lie_alike(first: ImageStack, second: ImageStack) -> bool | None:
    """As :func:`pyathina.image_frame.lie_alike`, also for maps of
    which it is not known how their images lay: those of one calculation lay
    alike when they were made, so their steps since tell; else their marks."""
    alike = lie_alike(first, second)
    if alike is not None:
        return alike
    (made, frame), (other_made, other) = _since_it_was_made(first), _since_it_was_made(second)
    if made and made == other_made and frame is not None and other is not None:
        return frame.agrees(other)
    return same_directions(*(
        directions_on_image(stack, SIZE if mark_of(stack, SIZE) is not None else DIRECTION) for stack in (first, second)
    ))


# ------------------------------------------------- the maps that belong together
def calculation_of(stack: ImageStack) -> str:
    """What the maps of one XMLD fit, or of one calculation of the
    magnetization, share, whatever was done to them since; "" for other data."""
    mark = mark_of(stack) or mark_of(stack, SIZE) or {}
    return str(mark.get("map_id") or (_fit_of(stack) or {}).get("fit_id") or "")


def _fit_of(stack: ImageStack) -> Mapping | None:
    """The record of the XMLD fit that ``stack`` comes from."""
    fits = [record for record in _records(stack.data_array.attrs) if record.get("operation") == "xmld_map_fit"]
    return fits[-1] if fits and fits[-1].get("fit_id") else None


def is_map_of(stack: ImageStack, quantity: str) -> bool:
    """Whether ``stack`` is the map of a ``quantity``: one of an XMLD fit, or
    the SIZE of directions. Smoothed, scaled or cut it still is one, but not
    the numbers of the particles found in it."""
    if complex_data.is_complex(stack) or is_numbered_map(stack):
        return False
    if quantity == SIZE:
        return mark_of(stack, SIZE) is not None
    return quantity == ((_fit_of(stack) or {}).get("output_quantity") or stack.data_array.attrs.get("quantity"))


def partner_of(angle, quantity: str, items: Iterable, named: str = "") -> tuple[object | None, str]:
    """The dataset among ``items`` that is the map of a ``quantity`` of the
    same calculation as the dataset ``angle``, and ""; or None and why none
    can be told: "none" is there, it has another "size", it lies "turned", or
    there are "several". ``named``: the name it has where neither of the two
    says what calculation it is of (made outside athina)."""
    made, place = calculation_of(angle.stack), angle.stack.data_array.coords
    own = [
        item for item in items
        if item.stack is not None and item.item_id != angle.item_id and calculation_of(item.stack) == made
        and (is_map_of(item.stack, quantity) if made else item.name == named and not is_numbered_map(item.stack))
    ]
    if not own:
        return None, "none"
    own = [item for item in own if item.kind != "backup"] or own
    own = [item for item in own if item.stack.shape2d == angle.stack.shape2d]
    if not own:
        return None, "size"
    lying = [(item, maps_lie_alike(angle.stack, item.stack)) for item in own]
    if all(alike is False for _item, alike in lying):
        return None, "turned"
    own = [item for item, alike in lying if alike] or [item for item, alike in lying if alike is None]
    for rather in (  # of several: that of the same region, that beside the angles, that as it was calculated
        lambda item: all(np.array_equal(item.stack.data_array.coords[axis], place[axis]) for axis in "yx"),
        lambda item: item.parent_id == angle.parent_id,
        lambda item: not _steps_since_calculated(item.stack),
    ):
        own = [item for item in own if rather(item)] or own
    first = own[0].stack.data
    if not all(np.array_equal(item.stack.data, first, equal_nan=True) for item in own[1:]):  # (copies are one)
        return None, "several"
    return own[0], ""


def _steps_since_calculated(stack: ImageStack) -> list:
    """The steps of the history after the XMLD fit, or after the calculation
    of the magnetization, that ``stack`` comes from."""
    records, mark = _records(stack.data_array.attrs), mark_of(stack, SIZE)
    if mark is None:
        fit = _fit_of(stack)
        return records[next((index + 1 for index, record in enumerate(records) if record is fit), 0):]
    # (Its own record may be written after the mark.)
    return [record for record in records[mark["steps_before"]:] if record.get("operation") != "magnetization_map"]


def joined_mark(stacks: Sequence[ImageStack]) -> dict | None:
    """The mark of a dataset made of the images of ``stacks``: theirs, when all
    hold directions (or all sizes), with the direction of 0° when it is the
    same on all; None when one holds something else."""
    if stacks and all(is_direction_map(stack) for stack in stacks):
        holds = DIRECTION
    elif stacks and all(mark_of(stack, SIZE) is not None for stack in stacks):
        holds = SIZE
    else:
        return None
    marks = [mark_of(stack, holds) for stack in stacks]
    lying = [directions_on_image(stack, holds) for stack in stacks]
    known = all(same_directions(lying[0], other) for other in lying)
    counted = {mark.get("of") for mark in marks}
    known = known and len(counted) == 1
    anticlockwise, zero = lying[0] if known else (True, None)
    ids = {mark.get("map_id", "") for mark in marks}
    attrs: dict = {}
    _mark(attrs, holds, zero, anticlockwise, counted.pop() if known else LAB, ids.pop() if len(ids) == 1 else "")
    return attrs[DIRECTION_MAP_KEY]


def take_joined_mark(attrs: dict, stacks: Sequence[ImageStack]) -> None:
    """Give ``attrs``, the metadata of a dataset that the images of ``stacks``
    went into, the mark they share, or none. Before the step is recorded."""
    mark = joined_mark(stacks)
    if mark is None:
        attrs.pop(DIRECTION_MAP_KEY, None)
    else:
        attrs[DIRECTION_MAP_KEY] = {**mark, "steps_before": len(_records(attrs))}


def without_place(attrs: Mapping) -> dict:
    """``attrs`` for values that lie on no image any more, as a plane along a
    line does: still directions, but none of them is seen there."""
    mark = attrs.get(DIRECTION_MAP_KEY)
    return {**attrs, **({DIRECTION_MAP_KEY: {**mark, "zero": None}} if isinstance(mark, Mapping) else {})}


# ------------------------------------------------------------- one turn
def whole_turn(stack: ImageStack) -> tuple[float, float] | None:
    """The first and the last value of the turn that a map of directions goes
    round in, in degrees: -180 and 180, or 0 and 360 for values stored so. None
    for other data, and for values beyond one turn. Its colors go round with
    it: with other levels, two directions a degree apart could be the first and
    the last color of the map."""
    if not is_direction_map(stack):
        return None
    key = (id(stack.data), stack.data.shape)
    cached = getattr(stack, "_whole_turn", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    low, high = (float(reduce(np.asarray(stack.data), axis=None)) for reduce in (np.fmin.reduce, np.fmax.reduce))
    if stack_in_radians(stack):
        low, high = math.degrees(low), math.degrees(high)
    if not (math.isfinite(low) and math.isfinite(high)):  # no pixel has a value, or one is infinite
        low = high = 0.0
    turn = None
    if high - low <= WHOLE_TURN + 0.05:  # it starts anywhere: at the lowest value
        first = float(math.floor(low)) if high - low <= WHOLE_TURN - 1.0 else low
        turn = first, first + WHOLE_TURN
    for first in _STARTS:
        # (π in single precision is above π)
        if first - 0.05 <= low and high <= first + WHOLE_TURN + 0.05:
            turn = first, first + WHOLE_TURN
            break
    try:
        stack._whole_turn = (key, turn)
    except AttributeError:  # a stack that takes no notes
        pass
    return turn


def stack_in_radians(stack: ImageStack) -> bool:
    return str(stack.data_array.attrs.get("units", "") or "").strip().casefold() in RADIAN_UNITS


def whole_turn_levels(stack: ImageStack) -> tuple[float, float] | None:
    """:func:`whole_turn` in the unit of the values: the levels an image of
    directions is shown with."""
    turn = whole_turn(stack)
    if turn is None or not stack_in_radians(stack):
        return turn
    return math.radians(turn[0]), math.radians(turn[1])


def direction_colors(degrees) -> np.ndarray:
    """RGB (uint8) of directions in the colors of the "cyclic" colormap from
    -180° to 180°, in which a map of directions opens: 0° cyan, 90° green, 180°
    red, -90° violet. White where there is none."""
    degrees = np.asarray(degrees, dtype=np.float64)
    known = np.isfinite(degrees)
    hue = np.mod(180.0 - np.where(known, degrees, 0.0), 360.0) / 60.0
    channels = [np.clip(np.abs(np.mod(hue + shift, 6.0) - 3.0) - 1.0, 0.0, 1.0) for shift in (0.0, 4.0, 2.0)]
    rgb = np.where(known[..., np.newaxis], np.stack(channels, axis=-1), 1.0)
    return np.rint(255.0 * rgb).astype(np.uint8)


# -------------------------------------------------------- its color wheels
def wheel_turn(record: dict) -> tuple[float, bool]:
    """(rotation, mirrored) of a saved wheel: its ``"rotation"``, and for a
    wheel of lab angles on the camera's image (athina 1.25 to 1.33) the
    mirror and its FoVRot."""
    rotation = float(record.get("rotation", 0.0))
    if record.get("frame") == "camera":
        return rotation + float(record.get("fov_rotation", 0.0)), True
    return rotation, False


def wheel_turn_fields(rotation: float, mirrored: bool) -> dict:
    """What a saved wheel keeps of its turn: the inverse of wheel_turn."""
    if mirrored:
        return {"frame": "camera", "rotation": 0.0, "fov_rotation": float(rotation)}
    return {"frame": "image", "rotation": float(rotation)}


def wheels_along(
    records: list[dict], before: tuple[bool, float] | None, after: tuple[bool, float] | None, *, whole: bool = True
) -> list[dict]:
    """The drawing ``records`` of a map whose image was turned or flipped: a
    wheel that showed its directions ``before``, (anticlockwise, offset) as
    fitted_directions gives them, shows those ``after``. The others stay as
    they are. ``whole``: of a map of directions; on that of an XMLD fit a
    wheel 90° from them, the other end of the signal, goes along too."""
    if before is None or after is None or before == after:
        return list(records)

    def along(record: dict) -> dict:
        if record.get("kind") != "colorwheel":
            return record
        rotation, mirrored = wheel_turn(record)
        apart = rotation - before[1]
        end = 0.0 if whole else 90.0 * round(apart / 90.0)
        if mirrored == before[0] or abs((apart - end + 180.0) % 360.0 - 180.0) >= 0.0051:
            return record
        # A mirror takes what lay 90° further to 90° less.
        turn = round(after[1] + (end if after[0] == before[0] else -end), 2)
        if not whole:
            turn = 90.0 - (90.0 - turn) % 180.0
        return {
            **{key: value for key, value in record.items() if key != "fov_rotation"},
            **wheel_turn_fields(round(turn, 2) + 0.0, not after[0]),
        }

    return [along(record) for record in records]


def wheels_follow(before: tuple[bool, float] | None, stack: ImageStack) -> None:
    """The color wheels in the metadata of ``stack``, a map of directions or
    of an XMLD fit's angles, show its directions when they showed those
    ``before`` its last step (fitted_directions then). Exchanging the axes, or
    one that runs the other way since, did not turn them; rotate_stack did."""
    drawing = stack.data_array.attrs.get(DRAWING_METADATA_KEY)
    if before is None or not isinstance(drawing, (list, tuple)):
        return
    records = _records(stack.data_array.attrs)
    if records and operation_key(records[-1]) in ("rotate_image", "rotate_image_from_metadata"):
        return  # a wheel at the other end would, after a quarter turn, seem not to have turned
    stack.data_array.attrs[DRAWING_METADATA_KEY] = wheels_along(
        drawing, before, fitted_directions(stack), whole=is_direction_map(stack)
    )


# ------------------------------------------------------------ in words
def degrees_text(angle: float) -> str:
    """"−13.21°": to a hundredth, without needless zeros."""
    return f"{round(float(angle), 2) + 0.0:g}°".replace("-", "−")


def place_note(stack: ImageStack) -> str:
    """Where 0° points on the image of a map of directions, for the user, or
    that it is not known; "" for other data."""
    if not is_direction_map(stack):
        return ""
    directions = directions_on_image(stack)
    if directions is None:
        return "⚠ It is not known how this image lies: check a direction that you know."
    anticlockwise, offset = directions
    zero = f"0° {'of the lab ' if mark_of(stack).get('of') == LAB else ''}"
    where = "to the right" if abs(offset) < NEGLIGIBLE_TURN else f"at {degrees_text(offset)}"
    note = f"{zero}is {where} on this image" + ("." if anticlockwise else ", and it shows the sample mirrored.")
    if mark_of(stack).get("of") == FIRST_IMAGE:
        note += " It counts from the first image: no FoVRot was known."
    return note
