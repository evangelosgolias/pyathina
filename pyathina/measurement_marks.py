"""Measurement marks: distances and angles saved on an image.

Mark distance and Mark angle keep a measurement on the image. A mark is a
drawing object (kind ``"distance"`` or ``"angle"``, see pyathina.drawing): it
moves, relabels, restyles and deletes like the text and shapes, and its value
follows its points. Marks are saved in the dataset's metadata under
``MEASUREMENT_METADATA_KEY``, in the format athina has always used::

    {
        "id": "3f2c…",
        "type": "distance" | "angle",
        "points": [[x, y], [x, y]],        # angle: first, second, corner
        "label": "D = 5 µm",               # value_label and the note
        "value_label": "D = 5 µm",
        "name": "",                        # a prefix in place of D or R
        "note": "",
        "color": "#00838f",
        "space": "direct" | "reciprocal",
        "inverse_two_pi": False,           # reciprocal: 2π/d instead of 1/d
        "scale_factor": 1.0,               # of Set scale: see scale_factor_of
        "calibrated": False,               # whether Set scale… gave that factor
        "values": {…},                     # see mark_values
        "layer": 0,                        # the stack layer it belongs to
        "created_utc": "2026-12-03T…",
        "style": {…},                      # its drawing style
    }

This module knows nothing of Qt: the drawing layer and the image window use
it to compute values and labels, and to move marks between the two forms.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone

import numpy as np

from pyathina.formatting import in_units, no_unit, same_unit, unit_inverted

MEASUREMENT_METADATA_KEY = "pyathina_measurements"
MARK_KINDS = ("distance", "angle")
MARK_COLORS = {"distance": "#00838f", "angle": "#d81b60"}
NO_DISTANCE = (
    "The two axes have different units, so there is no distance between the cursors. "
    "Put them level or upright."
)
# The look of a mark, on top of the drawing layer's default style: line =
# the mark and its label's text, fill = the box behind the label.
MARK_STYLE = {
    "line_width": 3.0,
    "dash": "solid",
    "fill_color": "#ffffff",
    "fill_opacity": 0.6,
    "arrow_start": False,
    "arrow_end": False,
    "font_size": 12.0,
    "bold": False,
}
# Fields of a mark kept in its drawing record next to id, kind, pin, points
# and style.
MARK_FIELDS = (
    "layer", "name", "note", "space", "inverse_two_pi", "scale_factor",
    "calibrated", "created_utc",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_number(value) -> str:
    """A value as athina shows measurements: 7 significant digits, ∞."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "∞" if not math.isfinite(number) else f"{number:.7g}"


class UnlikeUnits(str):
    """The unit of distances on an image whose x and y are in different
    units: that of x when y converts to it (µm and nm), else none (deg and
    eV). A plain unit is that of both axes."""

    x: str  # the axes' own units
    y: str
    y_factor: float | None  # turns a y value into the unit of x; None: cannot


def xy_units(stack) -> list[str]:
    """The units of the x and y axes of an image."""
    return [stack.axis_units(axis).strip() for axis in "xy"]


def mark_units(x_units: str, y_units: str) -> str:
    """The units of distances on the image: the axes' when both agree, else
    :class:`UnlikeUnits`, with those of both."""
    x_units, y_units = str(x_units or "").strip(), str(y_units or "").strip()
    if same_unit(x_units, y_units):
        return y_units if no_unit(x_units) else x_units
    factor = in_units(1.0, y_units, x_units)
    if factor is None and (x_length := unit_inverted(x_units)) and (y_length := unit_inverted(y_units)):
        factor = in_units(1.0, x_length, y_length)  # 1/nm and 1/µm, of an FFT
    units = UnlikeUnits("" if factor is None else x_units)
    units.x, units.y = ("" if no_unit(unit) else unit for unit in (x_units, y_units))
    units.y_factor = None if factor is None else float(factor)
    return units


def _across(units: str) -> bool:
    """Whether the axes have units that do not convert: a line across both
    has no distance."""
    return getattr(units, "y_factor", 1.0) is None


def mark_distance(first, second, units: str = "") -> float:
    """The distance between two points in ``units`` (:func:`mark_units`);
    nan for a slanted line where x and y do not convert to each other. A
    level or upright one is in the unit of its own axis there."""
    dx, dy = float(second[0]) - float(first[0]), float(second[1]) - float(first[1])
    if not _across(units):
        return float(math.hypot(dx, dy * getattr(units, "y_factor", 1.0)))
    return max(abs(dx), abs(dy)) if dx == 0.0 or dy == 0.0 else math.nan


def _own_units(values: dict, units: str) -> tuple[str, str, str]:
    """The units of the distance, of Δx and of Δy in ``scaled_*``."""
    if not _across(units):
        return str(units), str(units), str(units)
    return units.y if values["raw_dx"] == 0.0 else units.x, units.x, units.y


def scaled_units(units: str, calibrated: bool) -> str:
    """The units of a distance, or none where Set scale… gave it its number:
    athina does not know them (100 px set to 5 are 5 of something else)."""
    return "" if calibrated else units


def reciprocal_units(units: str) -> str:
    """The units of one over a distance: µm⁻¹ of µm, and Å of 1/Å."""
    return unit_inverted(units) or (f"{units}⁻¹" if units else "")


def mark_values(points, scale_factor: float = 1.0, two_pi: bool = False, units: str = "") -> dict:
    """Distances between the first two points and the angle at the third.

    ``raw_*`` are in axis units, ``scaled_*`` times ``scale_factor`` (Set
    scale…), ``reciprocal_*`` 1/scaled (2π/scaled with ``two_pi``; ∞ for
    0). ``angle_degrees`` is the angle at the corner between the first and
    the second point (None without a corner or when it is undefined).
    ``units`` (:func:`mark_units`): with y in another unit than x, the
    distances, ``scaled_dy`` and the angle are of both in the unit of x;
    where they do not convert, a slanted distance is nan and an angle None.
    """
    pts = [(float(point[0]), float(point[1])) for point in points]
    first, second = pts[0], pts[1]
    corner = pts[2] if len(pts) > 2 else None
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    raw_distance = mark_distance(first, second, units)
    y_factor = getattr(units, "y_factor", 1.0)
    scaled_dy = dy if y_factor is None else dy * y_factor
    scale = float(scale_factor)
    factor = 2.0 * math.pi if two_pi else 1.0

    def inverse(value: float) -> float:
        # Exactly zero only: a 5 nm distance in metres (5e-9) has an inverse.
        return float("inf") if value == 0.0 else factor / abs(value)

    angle = None
    if corner is not None and y_factor is not None:
        first_vector = np.subtract(first, corner) * (1.0, y_factor)
        second_vector = np.subtract(second, corner) * (1.0, y_factor)
        denominator = float(
            np.linalg.norm(first_vector) * np.linalg.norm(second_vector)
        )
        if denominator > 0.0:
            cosine = float(np.clip(
                np.dot(first_vector, second_vector) / denominator, -1.0, 1.0
            ))
            angle = float(np.degrees(np.arccos(cosine)))
    return {
        "points": [list(point) for point in pts],
        "raw_dx": dx,
        "raw_dy": dy,
        "raw_distance": raw_distance,
        "scaled_dx": dx * scale,
        "scaled_dy": scaled_dy * scale,
        "scaled_distance": raw_distance * scale,
        "reciprocal_dx": inverse(dx * scale),
        "reciprocal_dy": inverse(scaled_dy * scale),
        "reciprocal_distance": inverse(raw_distance * scale),
        "angle_degrees": angle,
    }


def default_prefix(kind: str, space: str) -> str:
    """D (direct) or R (reciprocal) before a distance; none for an angle."""
    if kind == "angle":
        return ""
    return "R" if space == "reciprocal" else "D"


def _with_unit(value: float, unit: str) -> str:
    return "undefined" if math.isnan(value) else format_number(value) + (f" {unit}" if unit else "")


def value_text(
    kind: str, values: dict, space: str, units: str, calibrated: bool = False, two_pi: bool = False
) -> str:
    """The value of a mark with its unit: ``5 µm``, ``0.2 µm⁻¹``, ``90°``;
    its Δx and Δy where it has no distance."""
    if kind == "angle":
        angle = values.get("angle_degrees")
        return "undefined" if angle is None else f"{float(angle):.6g}°"
    reciprocal = space == "reciprocal"
    form = "reciprocal" if reciprocal else "scaled"
    own = [scaled_units(unit, calibrated) for unit in _own_units(values, units)]
    if reciprocal:
        own = [reciprocal_units(unit) for unit in own]
    if not math.isnan(values[f"{form}_distance"]):
        return _with_unit(values[f"{form}_distance"], own[0])
    over = ("2π/" if two_pi else "1/") if reciprocal else ""
    return ", ".join(
        f"{over}Δ{axis} = {_with_unit(values[f'{form}_d{axis}'], unit)}" for axis, unit in zip("xy", own[1:])
    )


def scale_factor_of(value: float, distance: float, reciprocal: bool) -> float:
    """The ``scale_factor`` with which ``distance`` reads ``value``, as Set
    scale sets it: a distance d is then value·d/distance or, where the scale is
    reciprocal, value·distance/d (:func:`mark_values`: 1/(d·factor))."""
    return 1.0 / (value * distance) if reciprocal else value / distance


def only_pixels(coords, units: str) -> bool:
    """Whether an axis counts the pixels: its distances are those in pixels."""
    return same_unit(units, "px") and bool(np.allclose(np.diff(coords), 1.0, rtol=0.0, atol=1e-6))


def report_table(
    values: dict, units: str, calibrated: bool, reciprocal: bool, two_pi: bool,
    pixels: tuple[float, float] | None = None, axes: bool = True,
) -> list[tuple[str, list[tuple[float, str]]]]:
    """What Measure shows of the distance, Δx and Δy, as columns (head,
    [(number, its unit), …]): in pixels (``pixels``: Δx and Δy; None: not
    known), along the axes (not with ``axes`` False: they are the pixels), and by
    the scale, or one over it. A unit that all three have stands in the head.
    inf: no reciprocal value; nan: no distance."""

    def column(head: str, numbers, own) -> tuple[str, list[tuple[float, str]]]:
        if len(set(own)) == 1:
            head, own = f"{head} ({own[0]})" if own[0] else head, ("", "", "")
        return head, list(zip(map(float, numbers), own))

    def of(form: str) -> list[float]:
        return [values[f"{form}_{key}"] for key in ("distance", "dx", "dy")]

    distance_unit, x_unit, y_unit = _own_units(values, units)
    columns = []
    if pixels is not None:
        columns.append(column("Pixels", (math.hypot(*pixels), *pixels), ("", "", "")))
    if axes:
        # Δy in its own unit: beside µm, 4000 nm are not 4.
        columns.append(column(
            "Axes", of("raw"), (distance_unit, getattr(units, "x", x_unit), getattr(units, "y", y_unit))
        ))
    if calibrated:
        head = "Scaled (Rec)" if reciprocal else "Scaled (Real)"
        columns.append(column(head, of("reciprocal" if reciprocal else "scaled"), ("", "", "")))
    elif reciprocal:
        columns.append(column(
            "2π/distance" if two_pi else "1/distance", of("reciprocal"),
            [reciprocal_units(unit) for unit in (distance_unit, x_unit, y_unit)],
        ))
    return columns


def mark_labels(record: dict, units: str) -> tuple[str, str]:
    """(label, value_label) of a mark from its points and settings: the
    value with its prefix (the mark's name, else D or R), then the note."""
    kind = "angle" if record.get("kind", record.get("type")) == "angle" else "distance"
    space = "reciprocal" if record.get("space") == "reciprocal" else "direct"
    fields = mark_fields(record)
    two_pi = fields["inverse_two_pi"]
    values = mark_values(record["points"], fields["scale_factor"], two_pi, units)
    text = value_text(kind, values, space, units, fields["calibrated"], two_pi)
    name = str(record.get("name") or "").strip()
    prefix = name or default_prefix(kind, space)
    if kind == "distance" and math.isnan(values["raw_distance"]):
        value_label = f"{name}: {text}" if name else text
    elif prefix:
        value_label = f"{prefix} = {text}"
    else:
        value_label = "Angle undefined" if text == "undefined" else text
    note = str(record.get("note") or "").strip()
    label = f"{value_label}  {note}" if note else value_label
    return label, value_label


def _kind_space(record: dict) -> tuple[str, str]:
    kind = "angle" if record.get("kind", record.get("type")) == "angle" else "distance"
    space = "reciprocal" if record.get("space") == "reciprocal" else "direct"
    return kind, space


def current_prefix(record: dict) -> str:
    """The prefix a mark's label shows (to edit it): its name, else D or R
    before a distance, none before an angle."""
    name = str(record.get("name") or "").strip()
    return name or default_prefix(*_kind_space(record))


def prefix_name(record: dict, prefix: str) -> str:
    """The name to keep for a prefix typed for a mark: none (the automatic
    D or R, nothing for an angle) when it is empty or that default."""
    prefix = str(prefix or "").strip()
    return "" if prefix == default_prefix(*_kind_space(record)) else prefix


def _scale(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    return number if math.isfinite(number) and number > 0.0 else 1.0


def _layer(value) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 else None


def mark_fields(value: dict) -> dict:
    """The mark fields of a saved record, valid."""
    scale = _scale(value.get("scale_factor"))
    return {
        "layer": _layer(value.get("layer")),
        "name": str(value.get("name") or "").strip(),
        "note": str(value.get("note") or "").strip(),
        "space": "reciprocal" if value.get("space") == "reciprocal" else "direct",
        "inverse_two_pi": bool(value.get("inverse_two_pi", False)),
        "scale_factor": scale,
        # A calibration can come to the factor 1 when the axes change. (Until
        # 1.81.7 that was all a mark said.)
        "calibrated": bool(value.get("calibrated", scale != 1.0)),
        "created_utc": str(value.get("created_utc") or ""),
    }


def mark_to_drawing(record) -> dict | None:
    """A saved measurement record as a drawing record, or None when it is
    not one (the drawing layer checks its points)."""
    if not isinstance(record, dict):
        return None
    kind = "angle" if str(record.get("type")) == "angle" else "distance"
    points = record.get("points")
    if not isinstance(points, (list, tuple)) or not all(
        isinstance(point, (list, tuple)) for point in points
    ):
        return None  # not a list of points (metadata edited by hand, say)
    style = record.get("style") if isinstance(record.get("style"), dict) else {}
    style = {**MARK_STYLE, **style}
    color = record.get("color")
    if color:
        style["line_color"] = str(color)
    style.setdefault("line_color", MARK_COLORS[kind])
    return {
        "id": str(record.get("id") or uuid.uuid4().hex),
        "kind": kind,
        "pin": "image",
        "points": [list(point) for point in points],
        "style": style,
        **mark_fields(record),
    }


def drawing_to_mark(record: dict, units: str) -> dict:
    """A mark's drawing record in the saved measurement format, with its
    label and values worked out from its points."""
    kind = "angle" if record.get("kind") == "angle" else "distance"
    fields = mark_fields(record)
    label, value_label = mark_labels(record, units)
    values = mark_values(
        record["points"], fields["scale_factor"], fields["inverse_two_pi"], units
    )
    style = dict(record.get("style") or {})
    return {
        "id": str(record["id"]),
        "type": kind,
        "points": [[float(x), float(y)] for x, y in record["points"]],
        "label": label,
        "value_label": value_label,
        "name": fields["name"],
        "note": fields["note"],
        "color": str(style.get("line_color") or MARK_COLORS[kind]),
        "space": fields["space"],
        "inverse_two_pi": fields["inverse_two_pi"],
        "scale_factor": fields["scale_factor"],
        "calibrated": fields["calibrated"],
        "values": values,
        "layer": fields["layer"],
        "created_utc": fields["created_utc"],
        "style": style,
    }


def is_mark(record) -> bool:
    return isinstance(record, dict) and record.get("kind") in MARK_KINDS


def split_records(records, units: str) -> tuple[list[dict], list[dict]]:
    """A drawing layer's records as (drawing records, measurement records):
    what goes under the drawing key and what under the measurement key."""
    drawings: list[dict] = []
    marks: list[dict] = []
    for record in records if isinstance(records, (list, tuple)) else []:
        if is_mark(record):
            marks.append(drawing_to_mark(record, units))
        elif isinstance(record, dict):
            drawings.append(dict(record))
    return drawings, marks
