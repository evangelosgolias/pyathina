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
        "scale_factor": 1.0,               # Set scale…: units per axis unit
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

from pyathina.formatting import no_unit, same_unit, unit_inverted

MEASUREMENT_METADATA_KEY = "pyathina_measurements"
MARK_KINDS = ("distance", "angle")
MARK_COLORS = {"distance": "#00838f", "angle": "#d81b60"}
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
    "created_utc",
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


def mark_units(x_units: str, y_units: str) -> str:
    """The units of distances on the image: the axes' when both agree."""
    x_units, y_units = str(x_units or "").strip(), str(y_units or "").strip()
    if not same_unit(x_units, y_units):
        return ""
    return y_units if no_unit(x_units) else x_units


def scaled_units(units: str, scale_factor: float) -> str:
    """The units of a distance times the factor of Set scale…: with one,
    athina does not know them (100 px set to 5 are 5 of something else)."""
    return units if scale_factor == 1.0 else ""


def reciprocal_units(units: str) -> str:
    """The units of one over a distance: µm⁻¹ of µm, and Å of 1/Å."""
    return unit_inverted(units) or (f"{units}⁻¹" if units else "")


def mark_values(points, scale_factor: float = 1.0, two_pi: bool = False) -> dict:
    """Distances between the first two points and the angle at the third.

    ``raw_*`` are in axis units, ``scaled_*`` times ``scale_factor`` (Set
    scale…), ``reciprocal_*`` 1/scaled (2π/scaled with ``two_pi``; ∞ for
    0). ``angle_degrees`` is the angle at the corner between the first and
    the second point (None without a corner or when it is undefined).
    """
    pts = [(float(point[0]), float(point[1])) for point in points]
    first, second = pts[0], pts[1]
    corner = pts[2] if len(pts) > 2 else None
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    raw_distance = float(math.hypot(dx, dy))
    scale = float(scale_factor)
    factor = 2.0 * math.pi if two_pi else 1.0

    def inverse(value: float) -> float:
        # Exactly zero only: a 5 nm distance in metres (5e-9) has an inverse.
        return float("inf") if value == 0.0 else factor / abs(value)

    angle = None
    if corner is not None:
        first_vector = np.subtract(first, corner)
        second_vector = np.subtract(second, corner)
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
        "scaled_dy": dy * scale,
        "scaled_distance": raw_distance * scale,
        "reciprocal_dx": inverse(dx * scale),
        "reciprocal_dy": inverse(dy * scale),
        "reciprocal_distance": inverse(raw_distance * scale),
        "angle_degrees": angle,
    }


def default_prefix(kind: str, space: str) -> str:
    """D (direct) or R (reciprocal) before a distance; none for an angle."""
    if kind == "angle":
        return ""
    return "R" if space == "reciprocal" else "D"


def value_text(kind: str, values: dict, space: str, units: str) -> str:
    """The value of a mark with its unit: ``5 µm``, ``0.2 µm⁻¹``, ``90°``."""
    if kind == "angle":
        angle = values.get("angle_degrees")
        return "undefined" if angle is None else f"{float(angle):.6g}°"
    reciprocal = space == "reciprocal"
    value = values["reciprocal_distance" if reciprocal else "scaled_distance"]
    unit = reciprocal_units(units) if reciprocal else units
    return format_number(value) + (f" {unit}" if unit else "")


def mark_labels(record: dict, units: str) -> tuple[str, str]:
    """(label, value_label) of a mark from its points and settings: the
    value with its prefix (the mark's name, else D or R), then the note."""
    kind = "angle" if record.get("kind", record.get("type")) == "angle" else "distance"
    space = "reciprocal" if record.get("space") == "reciprocal" else "direct"
    scale = _scale(record.get("scale_factor"))
    values = mark_values(
        record["points"],
        scale,
        bool(record.get("inverse_two_pi", False)),
    )
    text = value_text(kind, values, space, scaled_units(units, scale))
    prefix = str(record.get("name") or "").strip() or default_prefix(kind, space)
    if prefix:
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
    return {
        "layer": _layer(value.get("layer")),
        "name": str(value.get("name") or "").strip(),
        "note": str(value.get("note") or "").strip(),
        "space": "reciprocal" if value.get("space") == "reciprocal" else "direct",
        "inverse_two_pi": bool(value.get("inverse_two_pi", False)),
        "scale_factor": _scale(value.get("scale_factor")),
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
        record["points"], fields["scale_factor"], fields["inverse_two_pi"]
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
