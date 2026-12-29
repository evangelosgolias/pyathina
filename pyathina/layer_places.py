"""Which layer is which: a layer that something keeps (a saved graph, the pick
of a window, a piece of a map) is found again by the name of its image or by
its z value when layers were removed, inserted, reversed or averaged since."""

from __future__ import annotations

import weakref
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from hashlib import blake2b

import numpy as np

from pyathina.analysis import moves_of
from pyathina.complex_data import same_values
from pyathina.console_lines import command_of, points_stay
from pyathina.image_operations import (
    CHUNKS_METADATA_KEY, IMAGE_OPERATIONS_METADATA_KEY, _default_layer_labels, layer_images, layers_known,
)
from pyathina.models import ImageStack
from pyathina.repeat_processing import history

RESCALED_KEY = "rescaled"  # in a step of a dataset's history: the axes before and after it


def saved_axis(values) -> list | dict | None:
    """An axis for the record of a graph: the first and last value and the
    size, or every value of an axis of uneven steps (energies with finer
    steps at an edge); None when it has a value that is no number."""
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        return None
    even = np.linspace(values[0], values[-1], values.size)
    step = abs(even[1] - even[0]) if values.size > 1 else 0.0
    if np.all(np.abs(values - even) <= 1e-3 * step):
        return [float(values[0]), float(values[-1]), int(values.size)]
    return {"values": values.tolist()}


def axis_values(saved) -> np.ndarray:
    """The values :func:`saved_axis` kept."""
    if isinstance(saved, dict):
        return np.asarray(saved["values"], dtype=np.float64)
    first, last, size = saved
    return np.linspace(float(first), float(last), int(size))


def saved_numbering(stack: ImageStack, axis: str) -> dict:
    """The z values of a stack's layers (or the t values of its chunks) and
    their unit: by these a graph finds its layer when some were taken out."""
    return {"axis": saved_axis(stack.data_array.coords[axis].values), "unit": stack.axis_units(axis)}


def keep_scale_change(before: ImageStack, after: ImageStack) -> None:
    """``after`` takes the place of ``before`` in a dataset: where its last
    step gave the same pixels, layers or chunks other axis values or units
    (Set scaling, SetScale, a calibration), that step keeps both. A saved
    graph then follows it, also when some were taken out before or since."""
    records, done = history(after), len(history(before))
    if before.data.shape != after.data.shape or len(records) <= done or (
        [record.get("operation") for record in records[:done]] != [record.get("operation") for record in history(before)]
    ):
        return  # (or Undo, or another dataset's values)
    if swaps_of(before) != swaps_of(after):
        return  # as many layers as chunks: the values went with their images
    changed = {}
    for axis in after.data_array.dims:
        old, new = (saved_numbering(stack, str(axis)) for stack in (before, after))
        if old == new or old["axis"] is None or new["axis"] is None:
            continue
        # Turned round or in another order, the values went with their data
        # (Reverse), unless these stayed: an axis typed the other way round.
        # (But for rounding: an even axis is kept by its two ends.)
        then, now = (axis_values(one["axis"]) for one in (old, new))
        slack = 1e-3 * float(np.abs(np.diff(then)).min()) if then.size > 1 else 0.0
        if old["unit"] != new["unit"] or not np.all(np.abs(np.sort(now) - np.sort(then)) <= slack) or (
            # (Up to the first layer that differs: a flipped stack was compared whole, for 3 s.)
            all(same_values(one, other) for one, other in zip(before.data, after.data))
        ):
            changed[str(axis)] = [old, new]
    if changed:
        after.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [*records[:-1], {**records[-1], RESCALED_KEY: changed}]


def scales_and_swaps(stack: ImageStack) -> list[tuple[dict, int]]:
    """The changes of a dataset's axes that its history kept, oldest first;
    not of steps that also moved the pixels (a square image turned). With
    how often its layers and chunks had been exchanged when each was made."""
    found, swaps = [], swaps_of(stack)
    for record in reversed(history(stack)):
        if record.get("operation") == "swap_z_and_t":
            swaps -= 1
        elif isinstance(record.get(RESCALED_KEY), dict) and not moves_of({IMAGE_OPERATIONS_METADATA_KEY: [record]}):
            found.append((record[RESCALED_KEY], swaps))
    return found[::-1]


def scales_of(stack: ImageStack) -> list[dict]:
    """The changes of a dataset's axes, as :func:`scales_and_swaps` finds them."""
    return [step for step, _swaps in scales_and_swaps(stack)]


def chunks_record(stack: ImageStack) -> dict:
    """What tells later where a chunk of 4D data is, and whether the layers
    and chunks changed places since."""
    return {**saved_numbering(stack, "t"), "swaps": swaps_of(stack)}


def layers_record(stack: ImageStack, name: str) -> dict:
    """What tells later where a layer of the dataset ``name`` is, should
    others be removed or inserted."""
    return {
        **saved_numbering(stack, "z"),
        "names": [image for image, _path in layer_images(stack, source_name=name)],
    }


def _chunk_steps(stack: ImageStack) -> list[dict]:
    steps = stack.data_array.attrs.get(CHUNKS_METADATA_KEY)
    return [step for step in (steps if isinstance(steps, list) else []) if isinstance(step, dict)]


def swaps_of(stack: ImageStack) -> int:
    """How often the layers and chunks of a dataset were exchanged."""
    return sum(step.get("operation") == "swap_z_and_t" for step in _chunk_steps(stack))


def swapped_since(layers, chunks, stack: ImageStack) -> bool:
    """Whether the layers and chunks of a dataset (``stack``: it, or its
    chunk shown) changed places since :func:`chunks_record` was made:
    as the number of swaps says (fewer now: a swap was taken back by Restore
    from backup), or else, in a record of an earlier athina, the units."""
    if not isinstance(layers, dict) or not isinstance(chunks, dict):
        return False
    now = swaps_of(stack)
    if isinstance(chunks.get("swaps"), int):
        return (now - chunks["swaps"]) % 2 == 1
    return bool(now) and layers.get("unit") != stack.axis_units("z") == chunks.get("unit")


def chunk_taken_out(saved, stack: ImageStack, number: int) -> bool:
    """Of 4D data with one chunk left, which are 3D now and have no t axis
    any more: whether the chunk that was ``number`` is one of those removed.
    (It can have been a layer when it was removed: Swap z and t.)"""
    try:
        then = axis_values(saved["axis"])
    except (KeyError, TypeError, ValueError):
        return False
    if not 0 <= number < then.size:
        return False
    slack = 1e-3 * float(np.abs(np.diff(then)).min()) if then.size > 1 else 0.0
    left = [step["value_left"] for step in _chunk_steps(stack) if "value_left" in step]
    if left and abs(float(left[-1]) - then[number]) > slack:
        return True
    # (Two chunks can have the same value, and athina 1.81.0 or earlier did
    # not keep that of the one left.)
    for step in reversed(_chunk_steps(stack)):
        if step.get("operation") == "swap_z_and_t":
            break  # those removed before were what the layers are now
        if any(abs(float(value) - then[number]) <= slack for value in step.get("removed_t_values") or ()):
            return True
    return False


def layer_ids(stack: ImageStack) -> list[tuple]:
    """Which layer is which, by its values (some thousand pixels of each):
    turned round or with one removed, a stack has them at other numbers."""
    seen, ids = Counter(), []
    for layer in range(stack.n_images):
        image = np.asarray(stack.data[layer])
        step_y, step_x = (max(1, size // 64) for size in image.shape[-2:])
        values = blake2b(image[..., ::step_y, ::step_x].tobytes(), digest_size=16).digest()
        ids.append((values, seen[values]))  # two layers can be alike
        seen[values] += 1
    return ids


def _place_by_name(names, stack: ImageStack, number: int, source_name: str = "") -> int | None:
    """Where the layer that was ``number`` when the layers' images had these
    ``names`` is now (-1: gone): athina's commands take the names along with
    the layers, and name those of a stack without at the first change of them.
    None when the names do not tell (after a console line that can have moved
    the layers, say)."""
    if not isinstance(names, list) or not 0 <= number < len(names) or not layers_known(stack.data_array.attrs):
        return None
    now, wanted = [name for name, _path in layer_images(stack, source_name=source_name)], names[number]
    if len(now) != len(names) and all(
        some == _default_layer_labels(source_name, len(some)) for some in (names, now)
    ):
        return None  # numbers, not names: which ones are gone they do not tell
    if names.count(wanted) == 1 == now.count(wanted):
        return now.index(wanted)
    if len(now) == len(names) and now[0] in ("", "[0]"):
        # Still without: no command took a layer out, added or turned them
        # over; a console line (Reverse/DIM=2) can have, and names none.
        lines = [command_of(step) for step in history(stack) if step.get("operation") == "console"]
        return number if all(points_stay(line, rescaled=True) for line in lines) else None
    return -1 if wanted not in now and set(names) & set(now) else None


def _place_in_run(then: np.ndarray, now: np.ndarray, number: int, slack: float) -> int | None:
    """Where layer (or chunk) ``number`` is now when some of those that shared
    its value are gone (a field loop whose first images were removed): by the
    run it stood in, which the others kept, or kept backwards. None when it is
    one of those that are gone."""
    kinds = [int(np.argmax(np.abs(then - value) <= slack)) for value in then]
    left = [kinds[at[0]] if (at := np.flatnonzero(np.abs(then - value) <= slack)).size else -1 for value in now]
    runs = [SequenceMatcher(None, kinds, order, autojunk=False).get_matching_blocks() for order in (left, left[::-1])]
    backwards = sum(run.size for run in runs[1]) > sum(run.size for run in runs[0])
    for run in runs[backwards]:
        if run.a <= number < run.a + run.size:
            place = run.b + number - run.a
            return now.size - 1 - place if backwards else place
    return None


def place_now(
    saved, stack: ImageStack, axis: str, number: int, *, source_name: str = ""
) -> tuple[int, bool]:
    """Where the layer (or chunk) that was ``number`` when a graph was saved
    is now, and whether it is there still (else: the nearest one): by the name
    of its image, or else by its z (t) value when layers were removed,
    inserted, reversed or averaged since.
    Its number as it was when they only have other values (calibrated), or in
    a graph of athina 1.51 or earlier. Not there, too, when their number is
    another one and they have another unit: nothing tells which it is.
    ``source_name``: the dataset's, where the layers were named by it
    already and may be without a name again (Restore from backup)."""
    try:
        then, unit = axis_values(saved["axis"]), str(saved["unit"])
    except (KeyError, TypeError, ValueError):
        return number, True
    named = _place_by_name(saved.get("names"), stack, number, source_name)
    if named is not None and named >= 0:
        return named, True
    now = np.asarray(stack.data_array.coords[axis].values, dtype=np.float64)
    if not 0 <= number < then.size:
        return number, True
    if unit != stack.axis_units(axis) or not np.isfinite(now).all():
        return min(number, now.size - 1), then.size == now.size
    slack = 1e-3 * float(np.abs(np.diff(then)).min()) if then.size > 1 else 0.0
    if named is None and then.size == now.size and (
        # (As they were: a field loop there and back reads the same backwards.)
        np.all(np.abs(now - then) <= slack) or not np.all(np.abs(np.sort(now) - np.sort(then)) <= slack)
    ):
        return number, True
    value = then[number]
    same = np.flatnonzero(np.abs(now - value) <= slack)
    if named is not None or not same.size:
        return int(np.argmin(np.abs(now - value))), False
    alike = np.flatnonzero(np.abs(then - value) <= slack)
    if alike.size != same.size:
        place = _place_in_run(then, now, number, slack)
        return (int(same[0]), same.size > alike.size) if place is None else (place, True)
    # Energies measured twice: the first, second… of that value.
    order = int(np.count_nonzero(alike < number))
    if then.size == now.size and np.all(np.abs(now[::-1] - then) <= slack):
        order = alike.size - 1 - order  # reversed
    return int(same[order]), True


class LayersSeen:
    """The layers a dataset had when a window (or a tool) last looked at it:
    the numbers it keeps are given those of the same images now."""

    def __init__(self) -> None:
        self._item_id = ""
        self._stack = lambda: None
        self._record: dict = {}
        self._ids: list[tuple] = []

    def follow(self, item, numbers: Sequence[int], *, keep_when_gone: bool = False) -> list[tuple[int, bool]]:
        """Where the layers ``numbers`` of ``item`` are now, and whether each
        is there still (else: the nearest one). ``keep_when_gone``: go on
        looking for one that is gone (Restore can bring it back)."""
        stack, item_id = item.stack, str(item.item_id)
        numbers = [int(number) for number in numbers]
        if item_id == self._item_id and self._stack() is stack:
            return [(number, True) for number in numbers]
        # (4D: its chunks have other values on the same layers.)
        ids, last = [] if item.is_4d else layer_ids(stack), stack.n_images - 1
        if item_id != self._item_id or (ids and ids == self._ids):
            places = [(number, True) for number in numbers]
        else:
            places = [self._place(stack, str(item.name), ids, number) for number in numbers]
        places = [(number, there) if number <= last else (max(last, 0), False) for number, there in places]
        if not keep_when_gone or all(there for _number, there in places):
            self._item_id, self._stack, self._ids = item_id, weakref.ref(stack), ids
            self._record = layers_record(stack, str(item.name))
        return places

    def _place(self, stack: ImageStack, name: str, ids: list[tuple], number: int) -> tuple[int, bool]:
        if 0 <= number < len(self._ids):
            wanted = self._ids[number][0]
            now = [place for place, one in enumerate(ids) if one[0] == wanted]
            if len(now) == 1 and sum(one[0] == wanted for one in self._ids) == 1:
                return now[0], True
            if not now and len(ids) != len(self._ids) and _place_by_name(self._record["names"], stack, number, name) is None:
                left = [place for place, one in enumerate(self._ids) if one in ids]
                if left:  # it was taken out from among others that stayed as they were
                    return ids.index(self._ids[min(left, key=lambda place: abs(place - number))]), False
        # Its values were changed too, or it is one of several alike.
        return place_now(self._record, stack, "z", number, source_name=name)
