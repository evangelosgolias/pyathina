"""Change Scaling without its window: the axes of a dataset as they are, what
the typed numbers, units and labels make of each one, and the SetScale lines of
Igor that do the same.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from pyathina.formatting import compact_number

AXES = ("x", "y", "z", "t")  # as Igor calls them, its rows first
# Which two of start, step and end are typed, by the one that is calculated.
START_AND_STEP, START_AND_END, STEP_AND_END = "end", "step", "start"
NUMBERS = ("start", "step", "end")


@dataclass(frozen=True)
class AxisNow:
    """One axis of a dataset as it is."""

    name: str  # as the dataset calls it: "energy" can be the x of a curve
    size: int
    start: float
    step: float
    end: float
    units: str
    label: str
    even: bool  # whether start and step say where every point is
    delta: float  # the step that a single point keeps (DimDelta)
    named: bool  # whether the label is its own, and not that name


@dataclass(frozen=True)
class AxisTyped:
    """What is typed for an axis. None, of a text or number: each dataset
    keeps its own."""

    start: float | None = None
    step: float | None = None
    end: float | None = None
    numbers: bool = False  # whether one of the numbers was typed: else the points stay
    units: str | None = None
    label: str | None = None

    def says_something(self) -> bool:
        return self.numbers or self.units is not None or self.label is not None


@dataclass(frozen=True)
class Scaling:
    """What one dataset is given, by the names of its own axes: the values of
    the first and the last point (None, or not named: the points stay, uneven
    ones too), labels and units; and the unit of its values."""

    ranges: Mapping[str, tuple[float, float] | None] = field(default_factory=dict)
    labels: Mapping[str, str] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)
    value_units: str | None = None


def _rounding(*values: float) -> float:
    """What the last digits of numbers of this size are off by."""
    return 4.0 * float(np.spacing(max(map(abs, values))))


def _tidy(value: float, off: float) -> float:
    """``value`` as one would type it: with 12 digits, where the others came
    from calculating alone (0.1 * 3 is 0.30000000000000004)."""
    short = float(f"{value:.12g}") if np.isfinite(value) else value
    return short if abs(short - value) <= off else float(value)


def number_text(value: float) -> str:
    """All the digits that tell a number from the next one."""
    short = compact_number(value, 15)
    return short if not np.isfinite(value) or float(short) == float(value) else repr(float(value))


def value_attrs(item) -> dict:
    """The attributes of a dataset, its unit of the values among them."""
    return item.profile.attrs if item.full_stack is None else item.full_stack.data_array.attrs


def axes_now(item) -> dict[str, AxisNow]:
    """The axes of a dataset (an ExperimentItem), by Igor's letter. An image
    has a z too, the value of its one layer."""
    if item.full_stack is not None:
        data, names = item.full_stack.data_array, item.full_stack.axes
        by_letter = {letter: letter for letter in AXES if letter in names}
    else:
        data = item.profile
        by_letter = {"x": str(data.dims[0])}
    return {letter: _axis_now(data, name) for letter, name in by_letter.items()}


def _axis_now(data, name: str) -> AxisNow:
    size = int(data.sizes[name])
    attrs, values = {}, np.arange(size, dtype=np.float64)
    if name in data.coords and data.coords[name].size == size:
        attrs = data.coords[name].attrs
        try:
            values = np.asarray(data.coords[name].values, dtype=np.float64)
        except (TypeError, ValueError):
            pass  # texts: counted
    start, end = (float(values[0]), float(values[-1])) if size else (0.0, 0.0)
    step = (end - start) / (size - 1) if size > 1 else 0.0
    off = _rounding(start, end)
    even = size < 2 or bool(np.allclose(
        values, start + step * np.arange(size), rtol=0.0, atol=max(off, 1e-9 * abs(step))
    ))
    try:
        delta = float(attrs.get("delta", 1.0)) or 1.0
    except (TypeError, ValueError):
        delta = 1.0
    return AxisNow(
        name, size, _tidy(start, off), _tidy(step, _rounding(step) + 2.0 * off / max(size - 1, 1)), _tidy(end, off),
        str(attrs.get("units") or ""), str(attrs.get("long_name") or attrs.get("standard_name") or name), even, delta,
        bool(attrs.get("long_name")),
    )


def new_numbers(now: AxisNow, typed: AxisTyped, calculated: str) -> tuple[float, float, float]:
    """(start, step, end) of an axis with the typed numbers, its own for the
    others, and the ``calculated`` one of them. A single point has a place and
    no step."""
    start, step, end = (getattr(now, key) if getattr(typed, key) is None else getattr(typed, key) for key in NUMBERS)
    if now.size < 2:
        place = end if calculated == STEP_AND_END and typed.start is None else start
        return place, 0.0, place
    steps = now.size - 1
    if calculated == START_AND_END:
        return start, _tidy((end - start) / steps, _rounding((end - start) / steps) + 2.0 * _rounding(start, end) / steps), end
    if calculated == START_AND_STEP:
        end = start + step * steps
        return start, step, _tidy(end, _rounding(start, end, step * steps))
    start = end - step * steps
    return _tidy(start, _rounding(start, end, step * steps)), step, end


def scaling_for(item, typed: Mapping[str, AxisTyped], calculated: str, value_units: str | None = None) -> Scaling | None:
    """What ``typed`` (the ticked axes, by letter) makes of one dataset; None
    when nothing of it is for this one. ValueError where its points would have
    no place."""
    ranges: dict[str, tuple[float, float] | None] = {}
    labels: dict[str, str] = {}
    units: dict[str, str] = {}
    axes = axes_now(item)
    for letter, one in typed.items():
        now = axes.get(letter)
        if now is None or not one.says_something():
            continue
        ranges[now.name] = None
        if one.numbers and now.size:
            start, _step, end = new_numbers(now, one, calculated)
            if not (np.isfinite(start) and np.isfinite(end)):
                raise ValueError(f"{letter.upper()} of {item.name} would get no finite numbers.")
            # Layers and chunks can share a value (one energy, measured again
            # and again); pixels, or a curve's points, on one place cannot be
            # shown, and their calibration was gone.
            if start == end and now.size > 1 and (letter in "xy" or item.profile is not None):
                raise ValueError(f"{letter.upper()}: the {now.size} points of {item.name} would lie on one place.")
            ranges[now.name] = (start, end)
        units[now.name] = now.units if one.units is None else one.units
        if one.label is not None or now.named:
            labels[now.name] = now.label if one.label is None else one.label
    if not ranges and value_units is None:
        return None
    return Scaling(ranges, labels, units, value_units)


def names_of(items: Iterable) -> str:
    """"Fe_01, Fe_02, Fe_03 and 4 more"."""
    names = [item.name for item in items]
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def _igor_text(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def scaling_commands(
    items, typed: Mapping[str, AxisTyped], calculated: str, value_units: str | None, name_in_igor
) -> tuple[list[str], list[str]]:
    """(the lines of Igor, what they leave out): SetScale for the datasets
    that get the same numbers together. Igor has no operation for the label of
    an axis, nor for the unit alone of points at uneven steps."""
    lines: list[str] = []
    left_out: list[str] = []
    axes = [(item, axes_now(item)) for item in items]
    for letter, one in typed.items():
        if not one.says_something():
            continue
        groups: dict[str, list] = {}
        uneven, made_even, on_one = [], [], []
        there = [(item, now[letter]) for item, now in axes if letter in now]
        for item, now in there if one.numbers or one.units is not None else ():
            units = now.units if one.units is None else one.units
            start, step, end = new_numbers(now, one, calculated) if one.numbers else (now.start, now.step, now.end)
            if not one.numbers and not now.even:
                uneven.append(item)
                continue
            if now.size > 1 and start == end:
                on_one.append(item)  # SetScale makes a step of 1 of none
                continue
            if one.numbers and not now.even:
                made_even.append(item)
            if one.numbers and calculated == START_AND_END and now.size > 1:
                numbers = f"SetScale/I {letter} {number_text(start)}, {number_text(end)}"
            else:
                numbers = f"SetScale/P {letter} {number_text(start)}, {number_text(step if now.size > 1 else now.delta)}"
            groups.setdefault(f"{numbers}, {_igor_text(units)}", []).append(item)
        lines += [f"{numbers}, {', '.join(map(name_in_igor, group))}" for numbers, group in groups.items()]
        for some, what in (
            (uneven, "has uneven points, which stay: Do It sets the units alone"),
            (on_one, "has one value for all points, which SetScale cannot give: only Do It"),
            (made_even, "has uneven points, which become even"),
        ):
            if some:
                left_out.append(f"{letter} of {names_of(some)} {what}")
        if one.label is not None and there:
            left_out.append(f"label of {letter}: {_igor_text(one.label)}, set by Do It (Igor has none)")
    if value_units is not None:
        groups = {}
        for item, _now in axes:
            # (The range that Igor notes with the unit stays.)
            low, high = value_attrs(item).get("igor_full_scale", (0.0, 0.0))
            groups.setdefault(f"SetScale d {number_text(low)}, {number_text(high)}, {_igor_text(value_units)}", []).append(item)
        lines += [f"{numbers}, {', '.join(map(name_in_igor, group))}" for numbers, group in groups.items()]
    return lines, left_out
