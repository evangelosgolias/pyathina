"""Drawing layer: text and shapes drawn over an image, like Igor's draw layer.

Objects belong to the dataset: their records are kept in the dataset's
metadata (``DRAWING_METADATA_KEY``) and drawn on every layer of a stack.
Those on a graph of curves or a plane profile belong to its window
(:class:`pyathina.graph_look.GraphLook` keeps them).

Each object is pinned either to the image (points in data coordinates, so
it stays on a feature when zooming) or to the window (points as fractions of
the image area, so it stays put on screen). Objects are drawn in screen
pixels as children of the ViewBox: line widths, arrow heads and text keep
their size at any zoom, the ViewBox clips them to the image area, and the
image export includes them.

The mouse belongs to the drawing objects only while the layer is active (the
drawing tools are open for the window); otherwise the image behaves exactly
as without them.

A record::

    {
        "id": "3f2c…",
        "kind": "text" | "line" | "rectangle" | "ellipse" | "polygon"
                | "scalebar" | "colorwheel" | "distance" | "angle",
        "pin": "image" | "window",
        "points": [[x, y], …],   # text: its top-left corner
        "text": "…",             # text only; codes as in pyathina.graph_text
        "style": {…},            # see DEFAULT_STYLE; what is not in it is as there
    }

The scale bar and the color wheel are keys to the image. A scale bar adds
``"length"`` (X-axis units; its pixel length follows the zoom), a color
wheel ``"radius"`` (screen pixels), ``"first"`` and ``"last"`` (one turn of
the colormap, see pyathina.color_wheel) and ``"rotation"`` (degrees,
counter-clockwise); one of athina 1.25 to 1.33 may have the ``"frame"``
``"camera"`` with its ``"fov_rotation"``, a mirrored wheel (wheel_turn).
``"unit": "image"`` says that its directions have the colors of the same angles
in the image's unit; without it (athina 1.50 and before) those of the numbers
in degrees, whatever the image's unit. Both have one point and an
``"anchor"`` ([0, 0.5 or 1] for left/centre/right, then top/middle/bottom)
saying which point of the object it is: the side nearest the edge of the
view, so a scale bar grows away from that edge when zooming in.

Measurement marks (Mark distance, Mark angle) are drawing objects too: kind
``"distance"`` (two points) or ``"angle"`` (first, second, corner), always
pinned to the image, with the fields of pyathina.measurement_marks. Their
label follows their points. A mark belongs to one layer of a stack
(``"layer"``) and shows only there; the other objects show on every layer,
but for those that athina drew with a ``"layer"``: the light's arrow on each
image of a magnetization map. Marks are saved under their own metadata key (see
measurement_marks).

The mark of a saved profile (where it was measured: a z-profile's region,
the line of a line, XPS or plane profile) is a drawing object of kind
``"profile"``, pinned to the image, on every layer. It is not saved with the
image: the saved profile keeps it (its color, label, style and whether it
shows), and the image window makes the record from that. Its place cannot
change, as it shows where the profile was measured; Delete and Clear all
hide it (``"hidden"``) instead of removing it. Its record adds::

    "shape": "rectangle" | "ellipse" | "polygon" | "point" | "line",
    "source": "…",           # the saved profile's item id
    "text": "…",             # its label; "default_text" when cleared
    "default_text": "…",     # the profile's name, without the image's
    "hidden": False,
    "band": [[x, y], ...],   # a line: the width it was averaged over, four corners or more
    "ends": ["#…", "#…"],    # a line: the colors of its start and end
    "xps": [{"label", "color", "point", "segment"}, …],  # XPS energies
"""

from __future__ import annotations

import copy
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QPointF, QRectF, QSizeF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
    QTransform,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.cursors import safe_cursor
from pyathina.color_wheel import (
    FRAMES,
    WHEEL_MARGIN,
    WHEEL_RADIUS,
    check_wheel_range,
    lut_colors,
    render_wheel,
    value_directions,
    wheel_turn,
)
from pyathina.direction_maps import degrees_text, wheel_turn_fields
from pyathina.formatting import in_units, plain_number
from pyathina.graph_text import WAYS, paint_runs, runs, runs_width, styled_font, without
from pyathina.measurement_marks import (
    MARK_COLORS,
    MARK_KINDS,
    MARK_STYLE,
    MEASUREMENT_METADATA_KEY,
    current_prefix,
    default_prefix,
    is_mark,
    mark_fields,
    mark_distance,
    mark_labels,
    mark_to_drawing,
    mark_units,
    now_utc,
    prefix_name,
    split_records,
)
from pyathina.theme import set_label_role

DRAWING_METADATA_KEY = "pyathina_drawing"
# Where athina kept the scale bar and the color wheel before they were
# drawing objects; such datasets show them as drawing objects.
LEGACY_SCALE_BAR_KEY = "pyathina_scale_bar"
LEGACY_COLOR_WHEEL_KEY = "pyathina_color_wheel"

PROFILE_KIND = "profile"
PROFILE_SHAPES = {  # shape: how many points (a polygon: at least)
    "rectangle": 2, "ellipse": 2, "polygon": 3, "point": 1, "line": 2,
}
KINDS = (
    "text", "line", "rectangle", "ellipse", "polygon", "scalebar", "colorwheel",
    *MARK_KINDS, PROFILE_KIND,
)
# Keys to the image: they stay true on images made from it.
KEY_KINDS = ("scalebar", "colorwheel")
# Objects that measure the image: they stay on it (pinned to the image).
MEASURE_KINDS = (*MARK_KINDS, PROFILE_KIND)
# Where a saved profile's label may hang from its point, in order of
# preference: the fraction of its width and height left of and above it.
TAG_ANCHORS = (
    (0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0),  # beside the point
    (0.0, 2.0), (1.0, 2.0), (0.0, -1.0), (1.0, -1.0),  # one line further
    (0.0, 3.0), (1.0, 3.0), (0.0, -2.0), (1.0, -2.0),
)
# Tools: "arrow" draws a line with a head at its end.
TOOLS = ("select", "text", "line", "arrow", "rectangle", "ellipse", "polygon")
PINS = ("image", "window")
DASHES = ("solid", "dash", "dot")
_MIN_POINTS = {
    "text": 1, "line": 2, "rectangle": 2, "ellipse": 2, "polygon": 3,
    "scalebar": 1, "colorwheel": 1, "distance": 2, "angle": 3, PROFILE_KIND: 1,
}

DEFAULT_STYLE: dict = {
    "line_color": "#ff3b30",
    "line_width": 2.0,
    "dash": "solid",
    "fill_color": None,  # None: no fill (text: no box)
    "fill_opacity": 0.35,
    "arrow_start": False,
    "arrow_end": False,
    "font_size": 16.0,  # pixels on screen
    "font": None,  # None: the usual one
    **dict.fromkeys(WAYS.values(), False),  # bold, italic …
}
# A scale bar: line = the bar, fill = the box behind its label. A color
# wheel: line = its rim.
KIND_STYLES: dict[str, dict] = {
    "scalebar": {
        **DEFAULT_STYLE,
        "line_color": "#ffffff",
        "line_width": 5.0,
        "fill_opacity": 0.75,  # (of the box, once the user gives it a color)
        "font_size": 13.0,
    },
    "colorwheel": {**DEFAULT_STYLE, "line_color": "#000000", "line_width": 1.5},
    # A measurement mark: line = the mark and its label's text, fill = the
    # box behind the label.
    **{
        kind: {**DEFAULT_STYLE, **MARK_STYLE, "line_color": MARK_COLORS[kind]}
        for kind in MARK_KINDS
    },
}
# A saved profile's mark: line = its outline, its label's text and frame
# (the color of the saved profile), fill = the box behind the label.
PROFILE_STYLE = {
    **DEFAULT_STYLE,
    "line_color": "#e53935",
    "line_width": 3.0,
    "fill_color": "#ffffff",
    "fill_opacity": 0.82,
    "font_size": 13.0,
}
KIND_STYLES[PROFILE_KIND] = PROFILE_STYLE
LINE_END_COLORS = ("#1976d2", "#d32f2f")  # a line's start and end

_ARROWS = {  # arrow key: (dx, dy) in screen pixels
    Qt.Key.Key_Left: (-1.0, 0.0),
    Qt.Key.Key_Right: (1.0, 0.0),
    Qt.Key.Key_Up: (0.0, -1.0),
    Qt.Key.Key_Down: (0.0, 1.0),
}

HANDLE_SIZE = 8.0
_HIT_WIDTH = 10.0  # outline pick tolerance, pixels
_MIN_DRAG = 3.0  # shorter drags do not make a shape
_UNDO_DEPTH = 100
_OBJECT_Z = 100.0
_CANVAS_Z = 50.0
_OVERLAY_Z = 1.0e6  # cursor A, Point trace and the measuring targets: on top
_TEXT_PADDING = 4.0
_BAR_OUTLINE = 2.0  # black edge around a scale bar, pixels
_LABEL_GAP = 3.0  # between a scale bar and its label
_LABEL_PADDING = (5.0, 2.0)  # around a scale bar's label (x, y)
SMALL = 2.0 / 3.0  # of a letter in _{…} or ^{…}
_MIN_WHEEL_RADIUS = 8.0
_MAX_WHEEL_RADIUS = 400.0
_MARK_DOT = 4.0  # radius of a mark's end points, pixels
_MARK_ARC = 18.0  # radius of an angle mark's arc, pixels
_MARK_GAP = 3.0  # between a mark and its label
_MARK_PADDING = (4.0, 1.0)  # around a mark's label (x, y)
_PROFILE_POINT = 6.0  # half the arms of a point's ×, pixels
_PROFILE_END = 4.5  # half a line's end squares, pixels
_PROFILE_BAND_ALPHA = 55  # the width a line was averaged over
_PROFILE_XPS_WIDTH = 4.0  # an XPS energy's line across, pixels
_TAG_PADDING = (4.0, 2.0)  # around a saved profile's label (x, y)


# ------------------------------------------------------------------ records
def _color_or(value, default):
    if value is None:
        return default
    color = QColor(str(value))
    return color.name() if color.isValid() else default


def _float_in(value, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return min(high, max(low, number))


def normalize_style(style, base: dict | None = None) -> dict:
    """A complete, valid style from a partial or saved one; what is missing
    comes from ``base`` (the default style)."""
    base = DEFAULT_STYLE if base is None else base
    source = style if isinstance(style, dict) else {}
    result = dict(base)
    result["line_color"] = _color_or(source.get("line_color"), base["line_color"])
    result["line_width"] = _float_in(
        source.get("line_width"), base["line_width"], 0.5, 30.0
    )
    dash = str(source.get("dash", base["dash"]))
    result["dash"] = dash if dash in DASHES else base["dash"]
    if "fill_color" in source:
        fill = source.get("fill_color")
        result["fill_color"] = (
            None if fill in (None, "") else _color_or(fill, None)
        )
    result["fill_opacity"] = _float_in(
        source.get("fill_opacity"), base["fill_opacity"], 0.0, 1.0
    )
    for key in ("arrow_start", "arrow_end", *WAYS.values()):
        result[key] = bool(source.get(key, base[key]))
    font = source.get("font", base["font"])
    result["font"] = font if isinstance(font, str) and font.strip() else None
    result["font_size"] = _float_in(
        source.get("font_size"), base["font_size"], 6.0, 200.0
    )
    return result


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def _anchor(value, default: tuple[float, float]) -> list[float]:
    """An object's anchor: for x and y, 0, 0.5 or 1 (the nearest)."""
    try:
        values = [float(value[0]), float(value[1])]
    except (TypeError, ValueError, IndexError, KeyError):
        return list(default)
    if not all(math.isfinite(v) for v in values):
        return list(default)
    return [min((0.0, 0.5, 1.0), key=lambda step: abs(step - v)) for v in values]


def nice_length(value: float) -> float:
    """``value`` rounded to 1, 2 or 5 times a power of ten; 0 when it is
    not a positive number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(value) and value > 0.0):
        return 0.0
    power = 10.0 ** math.floor(math.log10(value))
    mantissa = value / power
    step = min((1.0, 2.0, 5.0, 10.0), key=lambda s: abs(math.log(s / mantissa)))
    return float(f"{step * power:.12g}")


def normalize_record(value) -> dict | None:
    """A valid record from a saved one, or None when it cannot be drawn."""
    if not isinstance(value, dict):
        return None
    kind = str(value.get("kind", ""))
    if kind not in KINDS:
        return None
    points = _finite_points(value.get("points") or [])
    if points is None or len(points) < _MIN_POINTS[kind]:
        return None
    if kind in ("line", "rectangle", "ellipse", "distance"):
        points = points[:2]
    elif kind in ("text", "scalebar", "colorwheel"):
        points = points[:1]
    elif kind == "angle":
        points = points[:3]
    elif kind == PROFILE_KIND:
        shape = str(value.get("shape", ""))
        if shape not in PROFILE_SHAPES or len(points) < PROFILE_SHAPES[shape]:
            return None
        if shape != "polygon":
            points = points[:PROFILE_SHAPES[shape]]
    record = {
        "id": str(value.get("id") or uuid.uuid4().hex),
        "kind": kind,
        "pin": "window" if value.get("pin") == "window" else "image",
        "points": points,
        "style": normalize_style(value.get("style"), KIND_STYLES.get(kind)),
    }
    layer = value.get("layer")
    if isinstance(layer, int) and not isinstance(layer, bool) and layer >= 0:
        record["layer"] = layer
    if kind in MARK_KINDS:  # on a feature of the image
        record["pin"] = "image"
        record.update(mark_fields(value))
    elif kind == PROFILE_KIND:  # where a profile was measured
        record.update(_profile_fields(value))
    if kind == "text":
        text = str(value.get("text", ""))
        if not text.strip():
            return None
        record["text"] = text
    elif kind == "scalebar":
        length = _positive(value.get("length"))
        if length is None:
            return None
        record["length"] = length
        record["anchor"] = _anchor(value.get("anchor"), (1.0, 0.5))
    elif kind == "colorwheel":
        record["radius"] = _float_in(
            value.get("radius"), WHEEL_RADIUS,
            _MIN_WHEEL_RADIUS, _MAX_WHEEL_RADIUS,
        )
        first, last = value.get("first", -90.0), value.get("last", 90.0)
        try:
            check_wheel_range(first, last)
            first, last = float(first), float(last)
        except (TypeError, ValueError):
            first, last = -90.0, 90.0
        record["first"], record["last"] = first, last
        record["rotation"] = _float_in(value.get("rotation"), 0.0, -360.0, 360.0)
        record["frame"] = value.get("frame") if value.get("frame") in FRAMES else "image"
        if record["frame"] == "camera":
            record["fov_rotation"] = _float_in(value.get("fov_rotation"), 0.0, -360.0, 360.0)
        if value.get("unit") == "image":
            record["unit"] = "image"
        record["anchor"] = _anchor(value.get("anchor"), (1.0, 0.0))
    return record


def _finite_points(values, count: int | None = None) -> list[list[float]] | None:
    """[[x, y], …] from saved points; None when one is not a pair of finite
    numbers, or there are not ``count`` of them."""
    if not isinstance(values, (list, tuple)):
        return None
    points = []
    for point in values:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        points.append([x, y])
    if count is not None and len(points) != count:
        return None
    return points


def _profile_fields(value: dict) -> dict:
    """A saved profile's mark: the fields next to id, kind, pin, points and
    style (see the module's notes)."""
    shape = str(value["shape"])
    default_text = str(value.get("default_text") or "")
    fields = {
        "pin": "image",
        "shape": shape,
        "source": str(value.get("source") or ""),
        "text": str(value.get("text") or "").strip() or default_text,
        "default_text": default_text,
        "hidden": bool(value.get("hidden", False)),
    }
    if shape != "line":
        return fields
    band = _finite_points(value.get("band"))
    if band is not None and len(band) >= 4:
        fields["band"] = band
    ends = value.get("ends")
    if not (isinstance(ends, (list, tuple)) and len(ends) == 2):
        ends = LINE_END_COLORS
    fields["ends"] = [
        _color_or(color, default) for color, default in zip(ends, LINE_END_COLORS)
    ]
    markers = []
    for marker in value.get("xps") or []:
        if not isinstance(marker, dict):
            continue
        point = _finite_points([marker.get("point")], 1)
        segment = _finite_points(marker.get("segment"), 2)
        if point is None or segment is None:
            continue
        markers.append({
            "label": str(marker.get("label", "")),
            "color": _color_or(marker.get("color"), "#000000"),
            "point": point[0],
            "segment": segment,
        })
    if markers:
        fields["xps"] = markers
    return fields


def normalize_records(values) -> list[dict]:
    """The drawable records among saved ones, ids made unique."""
    records: list[dict] = []
    seen: set[str] = set()
    for value in values if isinstance(values, (list, tuple)) else []:
        record = normalize_record(value)
        if record is None:
            continue
        if record["id"] in seen:
            record["id"] = uuid.uuid4().hex
        seen.add(record["id"])
        records.append(record)
    return records


def saved_records(attrs) -> list[dict]:
    """Everything drawn on a dataset, from its metadata: the drawing, a
    scale bar or color wheel saved before they were drawing objects, and
    the measurement marks."""
    attrs = attrs if hasattr(attrs, "get") else {}
    drawing = attrs.get(DRAWING_METADATA_KEY, [])
    values = [
        value
        for value in (drawing if isinstance(drawing, (list, tuple)) else [])
        # Saved profiles keep their marks; none is saved with the image.
        if not (isinstance(value, dict) and value.get("kind") == PROFILE_KIND)
    ]
    ids = {str(value.get("id")) for value in values if isinstance(value, dict)}
    values += [
        record for record in legacy_key_records(attrs) if record["id"] not in ids
    ]
    marks = attrs.get(MEASUREMENT_METADATA_KEY, [])
    for index, mark in enumerate(marks if isinstance(marks, (list, tuple)) else []):
        if isinstance(mark, dict) and not mark.get("id"):
            # The same id at every reading, until the mark is saved with it.
            mark = {**mark, "id": f"mark-{index}"}
        record = mark_to_drawing(mark)
        if record is not None:
            if isinstance(mark, dict) and "z" in mark:
                record["z"] = mark["z"]
            values.append(record)
    return normalize_records(_stacking(values))


def _stacking(values: list) -> list:
    """Records bottom first, in the order they were saved in ("z", which
    keeps the marks' place among the other objects); records saved
    without one follow, in their own order."""

    def key(entry):
        index, value = entry
        z = value.get("z") if isinstance(value, dict) else None
        if (
            isinstance(z, (int, float))
            and not isinstance(z, bool)
            and math.isfinite(z)
        ):
            return (0, float(z), index)
        return (1, 0.0, index)

    return [value for _index, value in sorted(enumerate(values), key=key)]


def overlay_group(view_box) -> pg.ItemGroup:
    """A group above the drawing objects with the view's own coordinates.

    The drawing objects are children of the ViewBox above everything the
    plot holds (the image, ROIs, cursors); the markers one works with
    (cursor A, Point trace dots, measuring and XPS targets) go in this
    group instead, so they stay visible over a drawing (see
    :func:`above_drawing`)."""
    group = getattr(view_box, "_pyathina_overlay_group", None)
    if group is None:
        group = pg.ItemGroup()
        group.setParentItem(view_box)
        group.setZValue(_OVERLAY_Z)

        def follow(*_args) -> None:
            group.setTransform(view_box.childGroup.transform())

        view_box.sigTransformChanged.connect(follow)
        follow()
        view_box._pyathina_overlay_group = group
    return group


def above_drawing(view_box, item) -> None:
    """Paint an item added to the plot above the view's drawing objects;
    nothing to do on a view without a drawing layer (a graph)."""
    group = getattr(view_box, "_pyathina_overlay_group", None)
    if group is not None and item.parentItem() is not group:
        item.setParentItem(group)


def with_drawing(attrs, records, units: str) -> dict:
    """A copy of a dataset's metadata holding a drawing layer's records
    (without the saved profiles' marks): the objects under the drawing key,
    the measurement marks under theirs (``units``: their values' units). A
    scale bar or color wheel saved before they were drawing objects is one
    of the records by then, so the old keys go."""
    # Each record keeps its place in the stacking order, the marks too
    # (they are saved apart from the other objects).
    stacked = [
        {**record, "z": index}
        for index, record in enumerate(
            records if isinstance(records, (list, tuple)) else []
        )
        if isinstance(record, dict)
    ]
    drawings, marks = split_records(stacked, units)
    for mark, z in zip(marks, [r["z"] for r in stacked if is_mark(r)]):
        mark["z"] = z
    result = dict(attrs) if hasattr(attrs, "items") else {}
    if drawings:
        result[DRAWING_METADATA_KEY] = drawings
    else:
        result.pop(DRAWING_METADATA_KEY, None)
    if marks or MEASUREMENT_METADATA_KEY in result:
        result[MEASUREMENT_METADATA_KEY] = marks
    result.pop(LEGACY_SCALE_BAR_KEY, None)
    result.pop(LEGACY_COLOR_WHEEL_KEY, None)
    return result


def _through(xp, fp) -> Callable[[float], float]:
    """The line through the points (xp, fp), straight on past the ends."""
    xp = np.asarray(xp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if xp[0] > xp[-1]:
        xp, fp = xp[::-1], fp[::-1]

    def value(x: float) -> float:
        if x < xp[0]:
            return float(fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0]))
        if x > xp[-1]:
            return float(
                fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
            )
        return float(np.interp(x, xp, fp))

    return value


def _coordinate_map(old, new) -> Callable[[float], float] | None:
    """Old coordinates of an axis to new ones on the same pixels, or None
    when the axis cannot be followed (other size, repeated values)."""
    old = np.asarray(old, dtype=np.float64).ravel()
    new = np.asarray(new, dtype=np.float64).ravel()
    if old.size != new.size or old.size == 0:
        return None
    if np.array_equal(old, new):
        return lambda value: float(value)
    if old.size == 1:
        return lambda value: float(value - old[0] + new[0])
    for values in (old, new):
        steps = np.diff(values)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            return None
    index = np.arange(old.size, dtype=np.float64)
    to_index, to_new = _through(old, index), _through(index, new)
    return lambda value: to_new(to_index(float(value)))


coordinate_map = _coordinate_map  # for the windows' own state (Measure)


def rescaled_drawing(attrs, old_axes, new_axes, units, old_units=None) -> dict | None:
    """A copy of a dataset's metadata whose drawing and measurement marks
    stay on the same pixels when the x and y coordinates change from
    ``old_axes`` to ``new_axes`` (each (x values, y values)), as Set scaling
    does: points pinned to the image move to the new coordinates, and a
    mark's value is worked out again. ``units``: those of x and y
    (xy_units); ``old_units``: those before, where they may be others. None
    when nothing moves. Scale bars keep their length: they show the new
    scale, in the new unit (500 nm are 0.5 µm) where the axis went over to it."""
    x_units = (units[0] if old_units is None else old_units[0], units[0])
    marks_in, marks_were_in = mark_units(*units), mark_units(*(old_units or units))
    records = saved_records(attrs)
    goes_over = _another_length(x_units, old_axes[0], new_axes[0])
    bars = [record for record in records if record["kind"] == "scalebar"] if goes_over else []
    if not bars and not any(record["pin"] == "image" for record in records):
        return None
    map_x = _coordinate_map(old_axes[0], new_axes[0])
    map_y = _coordinate_map(old_axes[1], new_axes[1])
    if map_x is None or map_y is None:
        return None
    for bar in bars:
        bar["length"] = float(in_units(bar["length"], *x_units))
    for record in records:
        if record["pin"] != "image":
            continue
        before = record["points"]
        record["points"] = [[map_x(x), map_y(y)] for x, y in before]
        if is_mark(record) and record.get("calibrated") and len(before) > 1:
            # A mark calibrated with Set scale… keeps its value: its factor
            # (units per axis unit) follows the axis units.
            old = mark_distance(before[0], before[1], marks_were_in)
            new = mark_distance(record["points"][0], record["points"][1], marks_in)
            if old > 0.0 and new > 0.0 and math.isfinite(old / new):
                record["scale_factor"] *= old / new
    return with_drawing(attrs, records, marks_in)


def _another_length(x_units, old_x, new_x) -> bool:
    """Whether a scale bar's number goes over from the first of two units of
    the x axis to the second: it is another one there, and the axis went over
    too (100 to 130 µm are 100000 to 130000 nm). Not where the unit alone was
    put right (100 to 130, in nm and no longer in µm): the number as it is
    leaves the bar nearer to its length on the image, and shows the new scale."""
    factor = in_units(1.0, *x_units)
    if factor is None or float(factor) == 1.0:
        return False
    old, new = (np.asarray(values, dtype=np.float64).ravel() for values in (old_x, new_x))
    if old.size != new.size or old.size < 2:
        return True
    wide, now = abs(float(old[-1] - old[0])), abs(float(new[-1] - new[0]))
    if not (math.isfinite(wide) and math.isfinite(now) and wide > 0.0 and now > 0.0):
        return True
    grown = math.log(now / wide)
    return abs(math.log(float(factor)) - grown) <= abs(grown)


def rescaled_geometry(geometry, old_axes, new_axes, axis_units=None) -> dict | None:
    """A saved analysis' geometry (where a profile was measured, see
    pyathina.analysis) in physical coordinates on the same pixels when the
    image's x and y coordinates (and z, where given) change, as
    :func:`rescaled_drawing` does for its drawing; with ``axis_units`` ({"x": …, "y": …}) the new units.
    None when it cannot follow."""
    if not isinstance(geometry, dict):
        return None
    # Of the Slice viewer: along the two axes of its view, perhaps z (whose
    # values were taken for y's).
    shown = [str(geometry.get(name, axis)) for name, axis in (("across", "x"), ("up", "y"))]
    maps = {
        axis: _coordinate_map(old, new) for axis, old, new in zip("xyz", old_axes, new_axes) if axis in shown
    }
    if None in maps.values():
        return None
    map_x, map_y = (maps.get(axis, float) for axis in shown)

    def point(value) -> list[float]:
        values = [float(v) for v in value]
        return [map_x(values[0]), map_y(values[1]), *values[2:]]

    def box(value) -> list[float]:
        x, y, width, height = (float(v) for v in value)
        x0, x1 = map_x(x), map_x(x + width)
        y0, y1 = map_y(y), map_y(y + height)
        return [min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)]

    result = copy.deepcopy(geometry)
    try:
        for key in ("physical", "bounds"):
            if key in result:
                result[key] = box(result[key])
        for key in ("point", "start_physical", "end_physical", "start", "end"):
            if key in result:
                result[key] = point(result[key])
        if isinstance(result.get("points"), (list, tuple)):
            result["points"] = [point(value) for value in result["points"]]
        scale = result.get("xps_scale")
        if isinstance(scale, dict):
            for key in ("low_ke_physical", "high_ke_physical"):
                if key in scale:
                    scale[key] = point(scale[key])
    except (TypeError, ValueError, IndexError):
        return None
    if isinstance(axis_units, dict) and "axis_units" in result:
        result["axis_units"] = {"x": str(axis_units.get("x", "")), "y": str(axis_units.get("y", ""))}
    return result


def bends(geometry, old_axes, new_axes) -> bool:
    """Whether a saved profile's area or line on an image, straight or an
    ellipse on its old x and y values, is neither on the new ones: then its
    corners (:func:`rescaled_geometry`) enclose other pixels. So it is where
    the steps change unevenly; a rectangle and a level or upright line stay
    straight. By over a quarter of the pixel it lies in: the steps of an axis read back from
    a motor differ by a few hundredths, and made even they change an area by
    one pixel in thousands."""

    def bent(axis: int, start: float, end: float) -> bool:
        """Whether even steps from start to end come out uneven."""
        old, new = (np.asarray(axes[axis], dtype=np.float64).ravel() for axes in (old_axes, new_axes))
        across = _coordinate_map(old, new)
        between = (old > min(start, end)) & (old < max(start, end))
        if across is None or not between.any():
            return False
        first, last = across(start), across(end)
        straight = first + (old[between] - start) / (end - start) * (last - first)
        return bool(np.any(np.abs(new[between] - straight) > 0.25 * np.abs(np.gradient(new))[between]))

    kind = geometry.get("type") if isinstance(geometry, dict) else None
    try:
        if kind in ("circle", "ellipse"):
            x, y, width, height = (float(value) for value in geometry["bounds"])
            return bent(0, x, x + width) or bent(1, y, y + height)
        if kind == "polygon":
            points = [(float(point[0]), float(point[1])) for point in geometry["points"]]
            edges = list(zip(points, points[1:] + points[:1]))
        elif kind == "line_roi":
            edges = [(geometry["start_physical"], geometry["end_physical"])]
        else:
            return False
        return any(
            start[0] != end[0] and start[1] != end[1] and (bent(0, start[0], end[0]) or bent(1, start[1], end[1]))
            for start, end in edges
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def legacy_key_records(attrs) -> list[dict]:
    """The scale bar and color wheel of a dataset saved before they were
    drawing objects, as drawing records in their old corners."""
    attrs = attrs if hasattr(attrs, "get") else {}
    records = []
    bar = attrs.get(LEGACY_SCALE_BAR_KEY)
    if isinstance(bar, dict) and bar.get("visible"):
        records.append(normalize_record({
            "id": "legacy-scalebar",
            "kind": "scalebar",
            "pin": "window",
            "points": [[0.95, 0.93]],
            "anchor": [1.0, 0.5],
            "length": bar.get("value"),
        }))
    wheel = attrs.get(LEGACY_COLOR_WHEEL_KEY)
    if isinstance(wheel, dict) and wheel.get("visible"):
        records.append(normalize_record({
            "id": "legacy-colorwheel",
            "kind": "colorwheel",
            "pin": "window",
            "points": [[0.97, 0.035]],
            "anchor": [1.0, 0.0],
            "first": wheel.get("first"),
            "last": wheel.get("last"),
        }))
    return [record for record in records if record is not None]


# ---------------------------------------------------------------- geometry
def _rect(points: list[QPointF]) -> QRectF:
    return QRectF(points[0], points[1]).normalized()


def rect_area(rect: QRectF) -> float:
    return max(0.0, rect.width()) * max(0.0, rect.height())


def _moved_inside(rect: QRectF, area: QRectF) -> QRectF:
    """``rect`` moved so that ``area`` holds it; one too large for it keeps its
    left (its upper) end."""
    left = max(area.left(), min(rect.left(), area.right() - rect.width()))
    top = max(area.top(), min(rect.top(), area.bottom() - rect.height()))
    return QRectF(left, top, rect.width(), rect.height())


def _tag_rect(point: QPointF, size: tuple[float, float], anchor) -> QRectF:
    """A label of ``size`` hanging from ``point`` by ``anchor`` (one of
    TAG_ANCHORS)."""
    width, height = size
    return QRectF(
        point.x() - anchor[0] * width, point.y() - anchor[1] * height,
        width, height,
    )


def _rect_handles(rect: QRectF) -> list[QPointF]:
    """Corners and edge middles, clockwise from the top-left."""
    left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
    middle_x, middle_y = rect.center().x(), rect.center().y()
    return [
        QPointF(left, top), QPointF(middle_x, top), QPointF(right, top),
        QPointF(right, middle_y), QPointF(right, bottom),
        QPointF(middle_x, bottom), QPointF(left, bottom),
        QPointF(left, middle_y),
    ]


def _resize_rect(rect: QRectF, handle: int, delta: QPointF) -> QRectF:
    left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
    if handle in (0, 6, 7):
        left += delta.x()
    if handle in (2, 3, 4):
        right += delta.x()
    if handle in (0, 1, 2):
        top += delta.y()
    if handle in (4, 5, 6):
        bottom += delta.y()
    return QRectF(QPointF(left, top), QPointF(right, bottom))


def _snap_45(origin: QPointF, point: QPointF) -> QPointF:
    """``point`` moved onto the nearest 45° direction from ``origin``."""
    dx, dy = point.x() - origin.x(), point.y() - origin.y()
    length = math.hypot(dx, dy)
    if length == 0.0:
        return QPointF(point)
    angle = round(math.atan2(dy, dx) / (math.pi / 4.0)) * (math.pi / 4.0)
    return QPointF(
        origin.x() + length * math.cos(angle),
        origin.y() + length * math.sin(angle),
    )


def _square(origin: QPointF, point: QPointF) -> QPointF:
    """``point`` moved so that it spans a square with ``origin``."""
    dx, dy = point.x() - origin.x(), point.y() - origin.y()
    side = max(abs(dx), abs(dy))
    return QPointF(
        origin.x() + math.copysign(side, dx or 1.0),
        origin.y() + math.copysign(side, dy or 1.0),
    )


def _away_from_arms(
    corner: QPointF, first: QPointF, second: QPointF
) -> tuple[float, float]:
    """The direction from an angle's corner farthest from both its arms
    (on screen): opposite their bisector; up for a straight angle."""
    arms = []
    for point in (first, second):
        dx, dy = point.x() - corner.x(), point.y() - corner.y()
        length = math.hypot(dx, dy)
        if length > 0.0:
            arms.append((dx / length, dy / length))
    if not arms:
        return 0.0, -1.0
    sum_x = sum(arm[0] for arm in arms)
    sum_y = sum(arm[1] for arm in arms)
    length = math.hypot(sum_x, sum_y)
    if length < 1e-6:  # straight: the side of the line that is up
        normal_x, normal_y = -arms[0][1], arms[0][0]
        if normal_y > 0.0 or (normal_y == 0.0 and normal_x < 0.0):
            normal_x, normal_y = -normal_x, -normal_y
        return normal_x, normal_y
    return -sum_x / length, -sum_y / length


def _arrow_size(width: float, pixel: float = 1.0) -> tuple[float, float]:
    """Head length and half width for a line ``width`` pixels wide
    (``pixel``: see :class:`FigureLook`)."""
    return 7.0 * pixel + 3.0 * width, 3.5 * pixel + 1.6 * width


def _arrow_head(tip: QPointF, tail: QPointF, width: float, pixel: float = 1.0) -> QPolygonF | None:
    dx, dy = tip.x() - tail.x(), tip.y() - tail.y()
    length = math.hypot(dx, dy)
    if length == 0.0:
        return None
    ux, uy = dx / length, dy / length
    head, half = _arrow_size(width, pixel)
    base = QPointF(tip.x() - ux * head, tip.y() - uy * head)
    normal = QPointF(-uy * half, ux * half)
    return QPolygonF([tip, base + normal, base - normal])


def text_font(style: dict) -> QFont:
    font = QFont(QApplication.font())
    font.setPixelSize(max(1, int(round(float(style["font_size"])))))
    return styled_font(font, {key: style[key] for key in ("font", *WAYS.values()) if style[key]})


def _written(text: str) -> tuple[list[list], str | None]:
    """The lines of a typed text, each in pieces (graph_text.runs), and the
    text itself where all of it is on the line and in one style."""
    lines: list[list] = [[]]
    for piece, *how in runs(text):
        first, *others = piece.split("\n")
        lines[-1].append((first, *how))
        lines += [[(other, *how)] for other in others]
    lines = [[one for one in line if one[0]] for line in lines]
    if not any(lines):  # nothing in its braces: as typed, or nobody finds it
        return lines, str(text)
    if any(level or style for line in lines for _piece, level, style in line):
        return lines, None
    return lines, "\n".join("".join(piece for piece, _level, _style in line) for line in lines)


@dataclass(frozen=True)
class FigureLook:
    """How a drawing is painted on a figure page (:mod:`pyathina.figure_panels`):
    its text in the page's one size, its lines as wide beside the image as they
    are in the window, but none thinner than the page allows. All in the page's
    own units, of which the drawing's view box is so many wide."""

    font: QFont  # of all text; what is bold, italic … stays so
    pixel: float  # how many units one pixel of the window is
    small: float  # the size of a small letter, of the text
    least_line: float
    least_bar: float  # the thickness of a scale bar


def _text_flags() -> Qt.AlignmentFlag:
    return Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop


def _pen(style: dict, width: float | None = None) -> QPen:
    pen = QPen(QColor(style["line_color"]))
    pen.setWidthF(float(style["line_width"]) if width is None else width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if style["dash"] == "dash":
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    elif style["dash"] == "dot":
        pen.setStyle(Qt.PenStyle.DotLine)
    return pen


def _fill(style: dict) -> QBrush:
    if style["fill_color"] is None:
        return QBrush(Qt.BrushStyle.NoBrush)
    color = QColor(style["fill_color"])
    color.setAlphaF(float(style["fill_opacity"]))
    return QBrush(color)


# ------------------------------------------------------------------- items
class DrawingItem(pg.GraphicsObject):
    """One drawing object, painted in the ViewBox's pixel coordinates."""

    def __init__(self, layer: "DrawingLayer", record: dict) -> None:
        super().__init__(layer.view_box)
        self.layer = layer
        self.record = record
        self._selected = False
        self._points: list[QPointF] = []
        self._text_rect = QRectF()  # text; a scale bar's label
        self._ends = (QPointF(), QPointF())  # a scale bar's ends
        self._wheel_rect = QRectF()
        self._label_text = ""  # a mark's label
        self._label_center = QPointF()
        self._label_angle = 0.0  # degrees, clockwise on screen
        self._label_size = (0.0, 0.0)
        self._band: list[QPointF] = []  # a saved profile's line: its width
        self._markers: list[tuple[str, list[QPointF]]] = []  # XPS energies
        self._tags: list[dict] = []  # a saved profile's labels
        self._bounds = QRectF()
        self._shape: QPainterPath | None = None  # the hit area, kept
        self.stale = False  # the view changed while it was hidden
        # The part of the window's view that a figure shows, as fractions of
        # it (DrawingLayer.set_figure_part); None: all of it.
        self.figure_part: QRectF | None = None
        self.whole_in_figure = False  # the window shows it; so does the figure
        self.setAcceptHoverEvents(True)
        self.relayout()

    # ------------------------------------------------------------- state
    @property
    def selected(self) -> bool:
        return self._selected

    @selected.setter
    def selected(self, value: bool) -> None:
        if bool(value) != self._selected:
            self._selected = bool(value)
            self._shape = None  # handles come or go

    @property
    def object_id(self) -> str:
        return str(self.record["id"])

    @property
    def kind(self) -> str:
        return str(self.record["kind"])

    @property
    def style(self) -> dict:
        return self.record["style"]

    def screen_points(self) -> list[QPointF]:
        return [QPointF(point) for point in self._points]

    # Lengths as the window has them, or a figure page (DrawingLayer.figure).
    def _px(self, pixels: float) -> float:
        """Something ``pixels`` long in the window."""
        figure = self.layer.figure
        return pixels if figure is None else pixels * figure.pixel

    def _beside_text(self, pixels: float) -> float:
        """A margin around text: it goes with the size of the text."""
        figure = self.layer.figure
        return pixels if figure is None else pixels * figure.font.pixelSize() / float(self.style["font_size"])

    def _line(self, pixels: float | None = None) -> float:
        """The width of the object's line, or of one ``pixels`` wide."""
        width = float(self.style["line_width"]) if pixels is None else pixels
        figure = self.layer.figure
        if figure is None:
            return width
        least = figure.least_bar if pixels is None and self.kind == "scalebar" else figure.least_line
        return max(least, width * figure.pixel)

    def _font(self) -> QFont:
        figure = self.layer.figure
        if figure is None:
            return text_font(self.style)
        return styled_font(figure.font, {way: True for way in WAYS.values() if self.style[way]})

    def relayout(self) -> None:
        """Recompute the drawing after the view or the record changed."""
        self.stale = False
        self.prepareGeometryChange()
        pin, points = self.record["pin"], self.record["points"]
        part = self.figure_part
        if part is not None:
            points = [
                [(x - part.x()) / part.width(), (y - part.y()) / part.height()]
                for x, y in points
            ]
        self._points = [self.layer.to_screen(point, pin) for point in points]
        self._lay_out()
        if self.kind in ("text", *KEY_KINDS):
            self._move_into_figure()
        self._update_bounds()

    def _lay_out(self) -> None:
        """Recompute the drawing from its points on screen."""
        if self.kind == "text":
            self._text_rect = self._text_box(self._font(), self._beside_text(_TEXT_PADDING))
            if self.layer.figure is not None:
                self._place_text_in_figure()
        elif self.kind == "scalebar":
            self._layout_scale_bar()
        elif self.kind == "colorwheel":
            self._layout_color_wheel()
        elif self.kind in MARK_KINDS:
            self._layout_mark()
        elif self.kind == PROFILE_KIND:
            self._layout_profile()

    def _move_into_figure(self) -> None:
        """A figure ends at the image's edge, where the window goes on: a
        scale bar cut off there is shorter than its label says. What stood
        across the edge moves inside, as a whole. (rect: pyqtgraph's
        boundingRect is half a pixel larger than the view.)"""
        whole, area = self._outline_rect(), self.layer.view_box.rect()
        if self.layer.figure is None:
            wanted = self.whole_in_figure
        else:  # (text on a page has its place already: _place_text_in_figure)
            wanted = self.kind != "text" and whole.intersects(area)
        shift = _moved_inside(whole, area).topLeft() - whole.topLeft()
        if wanted and not shift.isNull():
            self._points = [point + shift for point in self._points]
            self._lay_out()

    def _small(self) -> float:
        """The size of a small letter, of the text."""
        figure = self.layer.figure
        return SMALL if figure is None else figure.small

    def _lines(self) -> tuple[list[list], str | None]:
        """:func:`_written`; a page has one font and size for all text."""
        lines, plain = _written(self.record.get("text", ""))
        return lines if self.layer.figure is None else [without(line, "font", "size") for line in lines], plain

    @staticmethod
    def _heights(line: list, font: QFont) -> tuple[float, float]:
        """Of a line: from its top to its base line, and to the next line."""
        fonts = [QFontMetricsF(font), *(QFontMetricsF(styled_font(font, style)) for _piece, _level, style in line if style)]
        above = max(one.ascent() for one in fonts)
        return above, above + max(one.lineSpacing() - one.ascent() for one in fonts)

    def _text_box(self, font: QFont, padding: float) -> QRectF:
        """The text in ``font`` from its point to the right and down."""
        lines, plain = self._lines()
        if plain is not None:
            size = QFontMetricsF(font).boundingRect(
                QRectF(0.0, 0.0, 100000.0, 100000.0), int(_text_flags()), plain
            ).size()
        else:
            widest = max(runs_width(line, font, self._small()) for line in lines)
            size = QSizeF(widest, sum(self._heights(line, font)[1] for line in lines))
        return QRectF(
            self._points[0],
            QPointF(
                self._points[0].x() + size.width() + 2.0 * padding,
                self._points[0].y() + size.height() + 2.0 * padding,
            ),
        )

    def _place_text_in_figure(self) -> None:
        """Beside a smaller image text of the page's size is larger than in the
        window: it keeps its left end and the height of its middle (a word at
        the end of an arrow stays there), and stays inside the image."""
        window = self._text_box(text_font(self.style), _TEXT_PADDING)
        pixel = self.layer.figure.pixel
        seen = QRectF(window.topLeft(), window.size() * pixel)
        self._text_rect.moveTop(seen.center().y() - 0.5 * self._text_rect.height())
        area = self.layer.view_box.rect()
        if seen.intersects(area):
            self._text_rect = _moved_inside(self._text_rect, area)

    def _update_bounds(self) -> None:
        self.prepareGeometryChange()
        self._shape = None
        self._bounds = self._outline_rect().adjusted(
            *(-self._margin(),) * 2, *(self._margin(),) * 2
        )
        self.update()

    def _layout_profile(self) -> None:
        """A saved profile's band and XPS energies on screen, and its labels
        where they hung before: the layer places them (place_tags)."""
        record = self.record
        to_screen = self.layer.to_screen
        self._band = [to_screen(point, "image") for point in record.get("band", [])]
        markers = record.get("xps", [])
        self._markers = [
            (marker["color"], [to_screen(p, "image") for p in marker["segment"]])
            for marker in markers
        ]
        labels = [(record["text"], self.style["line_color"], self._points[0])]
        labels += [
            (marker["label"], marker["color"], to_screen(marker["point"], "image"))
            for marker in markers
        ]
        metrics = QFontMetricsF(self._font())
        pad_x, pad_y = (self._beside_text(padding) for padding in _TAG_PADDING)
        anchors = [tag["anchor"] for tag in self._tags]
        self._tags = []
        for index, (text, color, point) in enumerate(labels):
            size = (
                metrics.horizontalAdvance(text) + 2.0 * pad_x,
                metrics.height() + 2.0 * pad_y,
            )
            anchor = anchors[index] if index < len(anchors) else TAG_ANCHORS[0]
            self._tags.append({
                "text": text, "color": color, "point": point, "size": size,
                "anchor": anchor, "rect": _tag_rect(point, size, anchor),
            })

    def place_tags(self, area: QRectF, taken: list[QRectF]) -> None:
        """Hang each of a saved profile's labels on the side of its point
        where it shows whole and clear of the labels in ``taken`` (screen
        rectangles), and add them there."""
        for tag in self._tags:
            boxes = [
                (anchor, _tag_rect(tag["point"], tag["size"], anchor))
                for anchor in TAG_ANCHORS
            ]
            reach = QRectF(boxes[0][1])
            for _anchor, box in boxes[1:]:
                reach = reach.united(box)
            # Only the labels where this one may hang can cover it.
            nearby = [other for other in taken if other.intersects(reach)]
            best = None
            for anchor, box in boxes:
                hidden = rect_area(box) - rect_area(box.intersected(area)) + sum(
                    rect_area(box.intersected(other)) for other in nearby
                )
                if best is None or hidden < best[0] - 0.5:
                    best = (hidden, anchor, box)
                if hidden < 0.5:
                    break
            tag["anchor"], tag["rect"] = best[1], best[2]
            taken.append(best[2])
        self._update_bounds()

    def tags(self) -> list[tuple[str, QRectF]]:
        """A saved profile's labels and where they are on screen."""
        return [(tag["text"], QRectF(tag["rect"])) for tag in self._tags]

    def label(self) -> str:
        """A scale bar's label: its length and the X-axis units."""
        return self.layer.scale_bar_label(float(self.record["length"]))

    def _layout_scale_bar(self) -> None:
        point = self._points[0]
        length = self.layer.length_pixels(float(self.record["length"]))
        left = point.x() - float(self.record["anchor"][0]) * length
        self._ends = (
            QPointF(left, point.y()), QPointF(left + length, point.y())
        )
        metrics = QFontMetricsF(self._font())
        pad_x, pad_y = (self._beside_text(padding) for padding in _LABEL_PADDING)
        width = metrics.horizontalAdvance(self.label()) + 2.0 * pad_x
        height = metrics.height() + 2.0 * pad_y
        bottom = point.y() - self._line() / 2.0 - self._bar_outline() - self._beside_text(_LABEL_GAP)
        # Centred over the bar, but inside the view: a label wider than its
        # bar near the edge (text keeps its size in points, so in a figure
        # smaller than the window, say) was cut off by the edge.
        x = left + length / 2.0 - width / 2.0
        area = self.layer.view_box.rect()
        if area.width() > width:
            x = min(max(x, area.left()), area.right() - width)
        self._text_rect = QRectF(x, bottom - height, width, height)

    def _bar_outline(self) -> float:
        figure = self.layer.figure
        return _BAR_OUTLINE if figure is None else figure.least_line

    def _layout_color_wheel(self) -> None:
        point = self._points[0]
        # key_scale: an exported figure keeps the wheel's share of the image.
        side = 2.0 * float(self.record["radius"]) * float(self.layer.key_scale)
        anchor_x, anchor_y = self.record["anchor"]
        self._wheel_rect = QRectF(
            point.x() - anchor_x * side, point.y() - anchor_y * side, side, side
        )

    def _layout_mark(self) -> None:
        """A mark's label: above the middle of a distance, along it and
        upright; beside an angle's corner, away from its arms."""
        self._label_text = self.layer.mark_label(self.record)
        metrics = QFontMetricsF(self._font())
        pad_x, pad_y = (self._beside_text(padding) for padding in _MARK_PADDING)
        width = metrics.horizontalAdvance(self._label_text) + 2.0 * pad_x
        height = metrics.height() + 2.0 * pad_y
        self._label_size = (width, height)
        gap = self._line() / 2.0 + self._beside_text(_MARK_GAP)
        if self.kind == "distance":
            first, second = self._points[0], self._points[1]
            dx, dy = second.x() - first.x(), second.y() - first.y()
            if dx < 0.0 or (dx == 0.0 and dy > 0.0):  # reads left to right
                dx, dy = -dx, -dy
            length = math.hypot(dx, dy)
            ux, uy = (dx / length, dy / length) if length > 0.0 else (1.0, 0.0)
            self._label_angle = math.degrees(math.atan2(uy, ux))
            offset = gap + height / 2.0
            self._label_center = QPointF(
                0.5 * (first.x() + second.x()) + uy * offset,
                0.5 * (first.y() + second.y()) - ux * offset,
            )
            self._keep_mark_label_in_figure()
            return
        first, second, corner = self._points[:3]
        dx, dy = _away_from_arms(corner, first, second)
        reach = min(
            width / 2.0 / abs(dx) if abs(dx) > 1e-9 else math.inf,
            height / 2.0 / abs(dy) if abs(dy) > 1e-9 else math.inf,
        ) + gap + self._px(_MARK_DOT)
        self._label_angle = 0.0
        self._label_center = QPointF(
            corner.x() + dx * reach, corner.y() + dy * reach
        )
        self._keep_mark_label_in_figure()

    def _keep_mark_label_in_figure(self) -> None:
        """Larger beside the image than in the window, or over the empty space
        beside the image there, it stays inside the figure."""
        area = self.layer.view_box.rect()
        if self.layer.figure is None and not self.whole_in_figure:
            return
        if not any(area.contains(point) for point in self._points):
            return
        box = self.label_polygon().boundingRect()
        self._label_center += _moved_inside(box, area).topLeft() - box.topLeft()

    def label_polygon(self) -> QPolygonF:
        """A mark's label box on screen."""
        width, height = self._label_size
        transform = QTransform()
        transform.translate(self._label_center.x(), self._label_center.y())
        transform.rotate(self._label_angle)
        return transform.map(
            QPolygonF(QRectF(-width / 2.0, -height / 2.0, width, height))
        )

    def label_angle(self) -> float:
        """The angle of a mark's label on screen, degrees clockwise."""
        return float(self._label_angle)

    def label_text(self) -> str:
        return self._label_text

    def _mark_path(self) -> QPainterPath:
        path = QPainterPath()
        points = self._points
        if self.kind == "angle":
            path.moveTo(points[0])
            path.lineTo(points[2])
            path.lineTo(points[1])
        else:
            path.moveTo(points[0])
            path.lineTo(points[1])
        return path

    def _angle_arc(self) -> QPainterPath | None:
        """A small arc at an angle's corner, between its arms."""
        first, second, corner = self._points[:3]
        lengths = [
            math.hypot(point.x() - corner.x(), point.y() - corner.y())
            for point in (first, second)
        ]
        radius = min(self._px(_MARK_ARC), 0.4 * min(lengths))
        if radius < self._px(4.0):
            return None

        def direction(point: QPointF) -> float:  # anticlockwise on screen
            return math.degrees(
                math.atan2(corner.y() - point.y(), point.x() - corner.x())
            )

        start = direction(first)
        sweep = (direction(second) - start + 540.0) % 360.0 - 180.0
        rect = QRectF(
            corner.x() - radius, corner.y() - radius, 2.0 * radius, 2.0 * radius
        )
        path = QPainterPath()
        path.arcMoveTo(rect, start)
        path.arcTo(rect, start, sweep)
        return path

    def _bar_rect(self) -> QRectF:
        """A scale bar with its black edge."""
        left, right = self._ends
        outline = self._bar_outline()
        half = self._line() / 2.0 + outline
        return QRectF(
            left.x() - outline, left.y() - half,
            right.x() - left.x() + 2.0 * outline, 2.0 * half,
        )

    def _margin(self) -> float:
        width = float(self.style["line_width"])
        head, _half = _arrow_size(width)
        return max(width, head) + HANDLE_SIZE + 2.0

    def _outline_rect(self) -> QRectF:
        if self.kind == "text":
            return QRectF(self._text_rect)
        if self.kind == "scalebar":
            return self._bar_rect().united(self._text_rect)
        if self.kind == "colorwheel":
            return QRectF(self._wheel_rect)
        if not self._points:
            return QRectF()
        if self.kind in MARK_KINDS:
            return QPolygonF(self._points).boundingRect().united(
                self.label_polygon().boundingRect()
            )
        if self.kind == PROFILE_KIND:
            reach = {"point": _PROFILE_POINT, "line": _PROFILE_END}.get(
                self.record["shape"], 0.0
            )
            rect = QPolygonF(self._points).boundingRect().adjusted(
                -reach, -reach, reach, reach
            )
            for points in (self._band, *(line for _c, line in self._markers)):
                if points:
                    rect = rect.united(QPolygonF(points).boundingRect())
            for tag in self._tags:
                rect = rect.united(tag["rect"])
            return rect
        polygon = QPolygonF(self._points)
        return polygon.boundingRect()

    def outline_rect(self) -> QRectF:
        """The object's extent on screen, without margins or handles."""
        return self._outline_rect()

    # ---------------------------------------------------------- painting
    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF(self._bounds)

    def _geometry_path(self) -> QPainterPath:
        path = QPainterPath()
        points = self._points
        if self.kind in ("text", "scalebar"):
            path.addRect(self._outline_rect())
        elif self.kind == "colorwheel":
            path.addEllipse(self._wheel_rect)
        elif self.kind == "line":
            path.moveTo(points[0])
            path.lineTo(points[1])
        elif self.kind == "rectangle":
            path.addRect(_rect(points))
        elif self.kind == "ellipse":
            path.addEllipse(_rect(points))
        elif self.kind == "polygon":
            path.addPolygon(QPolygonF(points))
            path.closeSubpath()
        elif self.kind in MARK_KINDS:
            path = self._mark_path()
        elif self.kind == PROFILE_KIND:
            path = self._profile_path()
        return path

    def _profile_path(self) -> QPainterPath:
        """A saved profile's region, line or point (an ×) on screen."""
        path = QPainterPath()
        points = self._points
        shape = self.record["shape"]
        if shape == "rectangle":
            path.addRect(_rect(points))
        elif shape == "ellipse":
            path.addEllipse(_rect(points))
        elif shape == "polygon":
            path.addPolygon(QPolygonF(points))
            path.closeSubpath()
        elif shape == "line":
            path.moveTo(points[0])
            path.lineTo(points[1])
        else:
            center, arm = points[0], self._px(_PROFILE_POINT)
            path.moveTo(center + QPointF(-arm, -arm))
            path.lineTo(center + QPointF(arm, arm))
            path.moveTo(center + QPointF(-arm, arm))
            path.lineTo(center + QPointF(arm, -arm))
        return path

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        # Asked at every mouse move over the item (hover, picking): made
        # again only after the item changed (_update_bounds, selection).
        if self._shape is None:
            self._shape = self._hit_path()
        return QPainterPath(self._shape)

    def _hit_path(self) -> QPainterPath:
        geometry = self._geometry_path()
        stroker = QPainterPathStroker()
        stroker.setWidth(max(_HIT_WIDTH, float(self.style["line_width"]) + 4.0))
        path = stroker.createStroke(geometry)
        if self.kind in MARK_KINDS:
            # The lines and the label; not the inside of an angle.
            label = QPainterPath()
            label.addPolygon(self.label_polygon())
            path = path.united(label)
        elif self.kind == PROFILE_KIND:
            # The outline and the labels; not the inside of a region.
            for _text, rect in self.tags():
                label = QPainterPath()
                label.addRect(rect)
                path = path.united(label)
        elif self.kind in ("text", "scalebar", "colorwheel") or (
            self.style["fill_color"] is not None
        ):
            path = path.united(geometry)
        if self.kind == "line":
            for head in self._arrow_heads():
                head_path = QPainterPath()
                head_path.addPolygon(head)
                path = path.united(head_path)
        if self.selected:
            # United one by one: added to the path, a handle over the
            # outline or a fill would make a hole there (odd-even rule).
            for handle in self.handle_points():
                handle_path = QPainterPath()
                handle_path.addRect(self._handle_rect(handle))
                path = path.united(handle_path)
        return path

    def _arrow_heads(self) -> list[QPolygonF]:
        if self.kind != "line" or len(self._points) < 2:
            return []
        start, end = self._points[0], self._points[1]
        width, pixel = self._line(), self._px(1.0)
        heads = []
        if self.style["arrow_end"]:
            head = _arrow_head(end, start, width, pixel)
            if head is not None:
                heads.append(head)
        if self.style["arrow_start"]:
            head = _arrow_head(start, end, width, pixel)
            if head is not None:
                heads.append(head)
        return heads

    def _line_ends(self) -> tuple[QPointF, QPointF]:
        """The line's ends, pulled back under the arrow heads so the line
        does not poke out of their tips."""
        start, end = QPointF(self._points[0]), QPointF(self._points[1])
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length = math.hypot(dx, dy)
        if length == 0.0:
            return start, end
        ux, uy = dx / length, dy / length
        head, _half = _arrow_size(self._line(), self._px(1.0))
        pull = min(0.8 * head, 0.45 * length)
        if self.style["arrow_end"]:
            end = QPointF(end.x() - ux * pull, end.y() - uy * pull)
        if self.style["arrow_start"]:
            start = QPointF(start.x() + ux * pull, start.y() + uy * pull)
        return start, end

    def paint(self, painter: QPainter, _option=None, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        style = self.style
        if self.kind == "text":
            self._paint_text(painter)
        elif self.kind == "scalebar":
            self._paint_scale_bar(painter)
        elif self.kind == "colorwheel":
            # (No widget: a copy or a file, whose image has the new colors.)
            self._paint_color_wheel(painter, settled=widget is None)
        elif self.kind in MARK_KINDS:
            self._paint_mark(painter)
        elif self.kind == PROFILE_KIND:
            self._paint_profile(painter)
        elif self.kind == "line":
            painter.setPen(_pen(style, self._line()))
            start, end = self._line_ends()
            painter.drawLine(start, end)
            heads = self._arrow_heads()
            if heads:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(style["line_color"]))
                for head in heads:
                    painter.drawPolygon(head)
        else:
            painter.setPen(_pen(style, self._line()))
            painter.setBrush(_fill(style))
            if self.kind == "rectangle":
                painter.drawRect(_rect(self._points))
            elif self.kind == "ellipse":
                painter.drawEllipse(_rect(self._points))
            elif self.kind == "polygon":
                painter.drawPolygon(QPolygonF(self._points))
        # (No widget: a copy or a file, without the handles.)
        if self.selected and self.layer.decorations_visible and widget is not None:
            self._paint_selection(painter)

    def _paint_text(self, painter: QPainter) -> None:
        style = self.style
        if style["fill_color"] is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_fill(style))
            painter.drawRoundedRect(self._text_rect, self._px(3.0), self._px(3.0))
        painter.setFont(self._font())
        painter.setPen(QColor(style["line_color"]))
        padding = self._beside_text(_TEXT_PADDING)
        inside = self._text_rect.adjusted(padding, padding, -padding, -padding)
        lines, plain = self._lines()
        if plain is not None:
            painter.drawText(inside, int(_text_flags()), plain)
            return
        font, y = self._font(), inside.top()
        for line in lines:
            above, step = self._heights(line, font)
            paint_runs(painter, inside.left(), y + above, line, font, self._small())
            y += step

    def _paint_scale_bar(self, painter: QPainter) -> None:
        style = self.style
        left, right = self._ends
        width = self._line()
        painter.save()
        # (On whole pixels in a window; the figure's preview can be smaller.)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, self.layer.figure is not None)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#000000"))
        painter.drawRect(self._bar_rect())
        painter.setBrush(QColor(style["line_color"]))
        painter.drawRect(
            QRectF(left.x(), left.y() - width / 2.0, right.x() - left.x(), width)
        )
        if style["fill_color"] is not None:
            painter.setPen(QPen(QColor("#000000"), self._line(1.0)))
            painter.setBrush(_fill(style))
            painter.drawRect(self._text_rect)
        painter.restore()
        font, text, place = self._font(), self.label(), int(Qt.AlignmentFlag.AlignCenter)
        if style["fill_color"] is None:  # the edge of the bar, to be read on light and dark
            metrics, edge = QFontMetricsF(font), QPainterPath()
            box = metrics.boundingRect(self._text_rect, place, text)
            edge.addText(box.left(), box.top() + metrics.ascent(), font, text)
            painter.strokePath(edge, QPen(QColor("#000000"), self._line(2.0), join=Qt.PenJoinStyle.RoundJoin))
        painter.setFont(font)
        painter.setPen(QColor(style["line_color"]))
        painter.drawText(self._text_rect, place, text)

    def _paint_mark(self, painter: QPainter) -> None:
        style = self.style
        color = QColor(style["line_color"])
        painter.setPen(_pen(style, self._line()))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self._mark_path())
        if self.kind == "angle":
            arc = self._angle_arc()
            if arc is not None:
                pen = QPen(color)
                pen.setWidthF(self._line(max(1.0, float(style["line_width"]) / 2.0)))
                painter.setPen(pen)
                painter.drawPath(arc)
        painter.setPen(QPen(QColor("#ffffff"), self._line(1.0)))
        painter.setBrush(color)
        dot = self._px(_MARK_DOT)
        for point in self._points:
            painter.drawEllipse(point, dot, dot)
        width, height = self._label_size
        painter.save()
        painter.translate(self._label_center)
        painter.rotate(self._label_angle)
        rect = QRectF(-width / 2.0, -height / 2.0, width, height)
        if style["fill_color"] is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_fill(style))
            painter.drawRoundedRect(rect, self._px(3.0), self._px(3.0))
        painter.setFont(self._font())
        painter.setPen(color)
        painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), self._label_text)
        painter.restore()

    def _paint_profile(self, painter: QPainter) -> None:
        style = self.style
        color = QColor(style["line_color"])
        if len(self._band) == 4:
            band = QColor(color)
            band.setAlpha(_PROFILE_BAND_ALPHA)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(band)
            painter.drawPolygon(QPolygonF(self._band))
        painter.setPen(_pen(style, self._line()))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self._profile_path())
        for marker_color, segment in self._markers:
            pen = QPen(QColor(marker_color))
            pen.setWidthF(self._line(_PROFILE_XPS_WIDTH))
            painter.setPen(pen)
            painter.drawLine(segment[0], segment[1])
        if self.record["shape"] == "line":
            painter.setPen(QPen(QColor("#ffffff"), self._line(1.0)))
            half = self._px(_PROFILE_END)
            for point, end_color in zip(self._points, self.record["ends"]):
                painter.setBrush(QColor(end_color))
                painter.drawRect(QRectF(
                    point.x() - half, point.y() - half, 2.0 * half, 2.0 * half
                ))
        painter.setFont(self._font())
        for index, tag in enumerate(self._tags):
            tag_color = QColor(tag["color"])
            # The label in the mark's fill; the XPS energies' as before.
            boxed = index > 0 or style["fill_color"] is not None
            if boxed:
                painter.setPen(QPen(tag_color, self._line(1.0)))
                painter.setBrush(
                    _fill(style) if index == 0 else QColor(255, 255, 255, 210)
                )
                painter.drawRect(tag["rect"])
            painter.setPen(tag_color)
            painter.drawText(
                tag["rect"], int(Qt.AlignmentFlag.AlignCenter), tag["text"]
            )

    def _paint_color_wheel(self, painter: QPainter, settled: bool) -> None:
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(
            self._wheel_rect, self.layer.wheel_image(self.record, settled=settled)
        )
        painter.setPen(QPen(QColor(self.style["line_color"]), self._line()))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(self._wheel_rect)

    def handle_points(self) -> list[QPointF]:
        if self.kind in ("line", "polygon", *MARK_KINDS):
            return self.screen_points()
        if self.kind in ("rectangle", "ellipse"):
            return _rect_handles(_rect(self._points))
        if self.kind == "scalebar":
            return [QPointF(point) for point in self._ends]
        if self.kind == "colorwheel":
            rect = self._wheel_rect  # clockwise from the top-left
            return [
                rect.topLeft(), rect.topRight(),
                rect.bottomRight(), rect.bottomLeft(),
            ]
        return []

    @staticmethod
    def _handle_rect(point: QPointF) -> QRectF:
        half = HANDLE_SIZE / 2.0
        return QRectF(point.x() - half, point.y() - half, HANDLE_SIZE, HANDLE_SIZE)

    def handle_at(self, position: QPointF) -> int | None:
        if not self.selected:
            return None
        for index, point in enumerate(self.handle_points()):
            if self._handle_rect(point).adjusted(-2, -2, 2, 2).contains(position):
                return index
        return None

    def _paint_selection(self, painter: QPainter) -> None:
        outline = QPen(QColor("#1e88e5"))
        outline.setWidthF(1.0)
        outline.setStyle(Qt.PenStyle.DashLine)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.kind in (
            "text", "rectangle", "ellipse", "scalebar", "colorwheel", PROFILE_KIND
        ):
            painter.setPen(outline)
            painter.drawRect(self._outline_rect())
        painter.setPen(QPen(QColor("#1e88e5"), 1.2))
        painter.setBrush(QColor("#ffffff"))
        for point in self.handle_points():
            painter.drawRect(self._handle_rect(point))

    # ------------------------------------------------------------- mouse
    def _hit(self, position: QPointF) -> bool:
        return self.shape().contains(position)

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.isExit() or not self.layer.accepts_object_mouse():
            self.unsetCursor()
            return
        if not self._hit(event.pos()):
            self.unsetCursor()
            return
        event.acceptDrags(Qt.MouseButton.LeftButton)
        event.acceptClicks(Qt.MouseButton.LeftButton)
        event.acceptClicks(Qt.MouseButton.RightButton)
        handle = self.handle_at(event.pos())
        if self.kind == PROFILE_KIND:  # stays where it was measured
            cursor = Qt.CursorShape.ArrowCursor
        elif handle is not None:
            cursor = Qt.CursorShape.CrossCursor
        else:
            cursor = safe_cursor(Qt.CursorShape.SizeAllCursor)
        self.setCursor(cursor)

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if not self.layer.accepts_object_mouse() or not self._hit(event.pos()):
            event.ignore()
            return
        button = event.button()
        if button == Qt.MouseButton.LeftButton:
            event.accept()
            if event.double():
                self.layer.select([self.object_id])
                self.layer.edit_object(self.object_id)
                return
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.layer.toggle_selected(self.object_id)
            else:
                self.layer.select([self.object_id])
        elif button == Qt.MouseButton.RightButton:
            event.accept()
            if self.object_id not in self.layer.selected_ids():
                self.layer.select([self.object_id])
            self.layer.show_context_menu(event.screenPos().toPoint())
        else:
            event.ignore()

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if (
            event.button() != Qt.MouseButton.LeftButton
            or not self.layer.accepts_object_mouse()
        ):
            event.ignore()
            return
        if event.isStart():
            if not self._hit(event.buttonDownPos()):
                event.ignore()
                return
            handle = self.handle_at(event.buttonDownPos())
            if handle is None and self.object_id not in self.layer.selected_ids():
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self.layer.toggle_selected(self.object_id)
                else:
                    self.layer.select([self.object_id])
            self.layer.begin_drag(self.object_id, handle)
        event.accept()
        delta = event.pos() - event.buttonDownPos()
        self.layer.drag_to(
            delta,
            constrain=bool(
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            ),
        )
        if event.isFinish():
            self.layer.end_drag()


class _DrawingCanvas(pg.GraphicsObject):
    """Covers the image area while the tools are open: makes new objects,
    and with the selection tool clears the selection or drags a selection
    rectangle. Hidden otherwise, so the image keeps its own mouse use."""

    def __init__(self, layer: "DrawingLayer") -> None:
        super().__init__(layer.view_box)
        self.layer = layer
        self.band: QRectF | None = None
        self.setZValue(_CANVAS_Z)
        self.setAcceptHoverEvents(True)
        self.hide()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF(self.layer.view_box.boundingRect())

    def refresh(self) -> None:
        self.prepareGeometryChange()
        self.update()

    def paint(self, painter: QPainter, *_args) -> None:
        if self.band is None:
            return
        pen = QPen(QColor("#1e88e5"), 1.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        fill = QColor("#1e88e5")
        fill.setAlphaF(0.12)
        painter.setBrush(fill)
        painter.drawRect(self.band)

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.isExit():
            return
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            return  # Option-drag pans the view
        event.acceptDrags(Qt.MouseButton.LeftButton)
        event.acceptClicks(Qt.MouseButton.LeftButton)
        self.setCursor(
            Qt.CursorShape.ArrowCursor
            if self.layer.tool() == "select"
            else Qt.CursorShape.CrossCursor
        )
        self.layer.canvas_hover(event.pos())

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        self.layer.canvas_click(event)

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        self.layer.canvas_drag(event)


# ------------------------------------------------------------------- layer
def ask_text(parent, text: str = "") -> str | None:
    """Ask for an object's text; None when cancelled."""
    value, accepted = QInputDialog.getMultiLineText(
        parent, "Text", "Text:", text
    )
    return str(value) if accepted else None


def ask_mark_label(parent, prefix: str, kind: str, default: str = "") -> str | None:
    """Ask for the name a mark's value goes after (D, R or your own; empty
    gives back ``default``); None when cancelled."""
    name = "Angle label" if kind == "angle" else "Distance label"
    value, accepted = QInputDialog.getText(
        parent,
        "Edit marking",
        f"{name} (empty: {default or 'none'}):",
        text=prefix,
    )
    return str(value) if accepted else None


def ask_profile_label(parent, text: str, default: str) -> str | None:
    """Ask for a saved profile's label on the image; empty gives back
    ``default`` (its name). None when cancelled."""
    value, accepted = QInputDialog.getText(
        parent,
        "Edit label",
        f"Label (empty: {default}):" if default else "Label:",
        text=text,
    )
    return str(value) if accepted else None


def ask_scale_bar_length(parent, current: float, units: str) -> float | None:
    """Ask for a scale bar's length in X-axis units; None when cancelled."""
    unit_text = f" ({units})" if units else " (X-axis units)"
    current = max(float(current), 1e-12)
    value, accepted = QInputDialog.getDouble(
        parent,
        "Scale bar",
        f"Scale-bar length{unit_text}:",
        current,
        1e-12,
        1e300,
        length_decimals(current),
    )
    return float(value) if accepted and value > 0.0 else None


def length_decimals(value: float) -> int:
    """Decimals that show a length with five figures (a 5 nm bar in metres
    keeps its value), at least 8."""
    return min(15, max(8, 4 - math.floor(math.log10(value))))


class WheelPreview(QWidget):
    """The color wheel as it will be drawn, with its values marked: one
    turn of the colormap, turned by the wheel's rotation."""

    RADIUS = 62.0

    def __init__(self, colors, parent=None) -> None:
        super().__init__(parent)
        self._colors = colors
        self._wheel = (-90.0, 90.0, 0.0, False)
        self._image = None
        side = int(2 * (self.RADIUS + 34))
        self.setFixedSize(side, side)

    def set_wheel(self, first: float, last: float, rotation: float, mirrored: bool = False) -> None:
        wheel = (float(first), float(last), float(rotation), bool(mirrored))
        if wheel != self._wheel or self._image is None:
            self._wheel = wheel
            self._image = render_wheel(self.RADIUS, *wheel[:2], self._colors, *wheel[2:])
            self.update()

    def wheel(self) -> tuple[float, float, float, bool]:
        """(first, last, rotation, mirrored)."""
        return self._wheel

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        if self._image is None:
            self.set_wheel(*self._wheel)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre = QPointF(self.width() / 2.0, self.height() / 2.0)
        radius = self.RADIUS
        painter.drawImage(QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius), self._image)
        painter.setPen(QPen(QColor(0, 0, 0, 160), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(centre, radius, radius)

        def at(direction: float, distance: float) -> QPointF:
            angle = math.radians(direction)
            return QPointF(centre.x() + distance * math.cos(angle), centre.y() - distance * math.sin(angle))

        first, last, rotation, mirrored = self._wheel
        period = last - first
        text_colour = self.palette().color(self.foregroundRole())
        font = QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        # The first value and the quarters of the turn; a value of a 180°
        # period has two directions, opposite.
        for step in range(4):
            value = first + step * period / 4.0
            direction = value_directions(value, rotation, mirrored)
            turns = (0.0, 180.0) if period <= 180.0 else (0.0,)
            painter.setPen(QPen(text_colour, 1.2))
            for turn in turns:
                painter.drawLine(at(direction + turn, radius + 2), at(direction + turn, radius + 8))
            if step == 0 and abs(period - 180.0) < 1e-9:
                label = f"±{abs(first):g}°" if abs(first) == abs(last) else f"{first:g}°"
            else:
                label = f"{value:g}°".replace("-", "−")
            point = at(direction, radius + 22)
            painter.drawText(QRectF(point.x() - 24, point.y() - 8, 48, 16), int(Qt.AlignmentFlag.AlignCenter), label)
        painter.end()


def ask_wheel_range(
    parent,
    first: float,
    last: float,
    rotation: float = 0.0,
    context: dict | None = None,
) -> tuple[float, float, float] | None:
    """Ask for a color wheel's first and last value and its rotation
    (degrees, counter-clockwise): the three, or None when cancelled.
    ``context``: "colors" (values -> RGB), "mirrored" (a mirrored wheel, see
    pyathina.color_wheel), "note" (what to know of the image's values, or ""),
    "rotation" (the one an image that is not in the lab needs: at another
    one the note says so) and "directions" (the values are directions, each
    with a color of its own, and not axes)."""
    context = context or {}
    mirrored = bool(context.get("mirrored"))
    dialog = QDialog(parent)
    dialog.setWindowTitle("Color wheel")
    outer = QVBoxLayout(dialog)
    outer.addWidget(QLabel("One turn of the colormap, from the first to the last value."))
    form = QFormLayout()
    # Rows as wide as the dialog (on the Mac a form keeps them at their
    # size hint).
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    edit_first = QLineEdit(f"{float(first):.10g}")
    edit_last = QLineEdit(f"{float(last):.10g}")
    edit_first.setObjectName("wheel_first")
    edit_last.setObjectName("wheel_last")
    spin_rotation = QDoubleSpinBox()
    spin_rotation.setObjectName("wheel_rotation")
    spin_rotation.setRange(-360.0, 360.0)
    spin_rotation.setDecimals(2)
    spin_rotation.setSuffix("°")
    spin_rotation.setValue(float(rotation))
    spin_rotation.setToolTip(
        "Turns the wheel counter-clockwise: an angle φ shows at φ + this. "
        "0: every angle at its own direction, counted from the right, as an "
        "XMLD angle map in the lab needs"
    )
    form.addRow("First value:", edit_first)
    form.addRow("Last value:", edit_last)
    form.addRow("Colorwheel rotation:", spin_rotation)
    outer.addLayout(form)
    # Lines of their own, not wrapped: Qt counts too little height for
    # wrapping text.
    notes = [str(context["note"])] if context.get("note") else []
    directions = bool(context.get("directions"))
    needed = context.get("rotation") if directions else context.get("rotation") or None
    if mirrored:
        notes.append(
            "This wheel is mirrored, for an image that shows the lab mirrored.\n"
            "On an image in the lab, delete it and add a new one."
        )
    labels = []
    for text in notes:
        note = QLabel(text)
        note.setObjectName("wheel_note")
        set_label_role(note, "hint")
        outer.addWidget(note)
        labels.append(note)
    preview = WheelPreview(context.get("colors") or (lambda values: lut_colors(None, values)))
    outer.addWidget(preview, 0, Qt.AlignmentFlag.AlignHCenter)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok
        | QDialogButtonBox.StandardButton.Cancel
    )
    outer.addWidget(buttons)

    def chosen() -> tuple[float, float, float]:
        first, last = (float(plain_number(edit.text())) for edit in (edit_first, edit_last))
        return first, last, float(spin_rotation.value())

    def refresh(*_args) -> None:
        if directions and needed is not None and labels:
            warning = ""
            try:
                values = chosen()
                if abs(values[1] - values[0] - 360.0) > 1e-6:
                    warning = "⚠ Directions go round in 360°: from −180 to 180."
                elif abs((values[2] - float(needed) + 180.0) % 360.0 - 180.0) > 0.0051:
                    warning = f"⚠ Wrong directions: this map needs {degrees_text(needed)}."
            except ValueError:
                pass  # said when OK is pressed
            labels[0].setText(warning or notes[0])
            set_label_role(labels[0], "warning" if warning else "hint")
        elif needed is not None and labels and not mirrored:
            # Of axes: the other end of the wheel is the same. 90° further is
            # the angle of the other end of the signal: the user's to take.
            apart = (float(spin_rotation.value()) - float(needed)) % 90.0
            right = min(apart, 90.0 - apart) < 0.0051
            labels[0].setText(
                notes[0] if right
                else f"⚠ At another rotation than {float(needed):g}° it shows wrong directions."
            )
            set_label_role(labels[0], "hint" if right else "warning")
        try:
            values = chosen()
            check_wheel_range(values[0], values[1])
        except ValueError:
            return  # the preview keeps the last wheel that could be drawn
        preview.set_wheel(*values, mirrored)

    def accept() -> None:
        try:
            values = chosen()
            check_wheel_range(values[0], values[1])
        except ValueError as exc:
            message = (
                str(exc) if "could not convert" not in str(exc)
                else "The first and last values must be numbers."
            )
            QMessageBox.warning(dialog, "Cannot set the color wheel", message)
            return
        dialog.accept()

    for edit in (edit_first, edit_last):
        edit.textChanged.connect(refresh)
    spin_rotation.valueChanged.connect(refresh)
    buttons.accepted.connect(accept)
    buttons.rejected.connect(dialog.reject)
    refresh()
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return chosen()
    finally:
        dialog.deleteLater()


class DrawingLayer(QObject):
    """The drawing objects of one image view, their selection and tools."""

    changed = pyqtSignal(list)  # the records, after each change by the user
    selection_changed = pyqtSignal()
    tool_changed = pyqtSignal(str)
    active_changed = pyqtSignal(bool)
    shown_changed = pyqtSignal()  # another stack layer shows other objects

    def __init__(
        self,
        view_box: pg.ViewBox,
        *,
        parent=None,
        text_editor: Callable[[object, str], str | None] | None = None,
        length_editor: Callable[[object, float, str], float | None]
        | None = None,
        range_editor: Callable[[object, float, float], tuple | None]
        | None = None,
        mark_editor: Callable[..., str | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.view_box = view_box
        self._dialog_parent = parent
        self._ask_text = text_editor or ask_text
        self._ask_length = length_editor or ask_scale_bar_length
        self._ask_range = range_editor or ask_wheel_range
        self._ask_mark_label = mark_editor or ask_mark_label
        self._ask_profile_label = ask_profile_label
        self.x_units = ""  # for scale bar labels
        self.mark_units = ""  # for measurement marks: the axes' common unit
        # The stack layer shown; a mark shows only on its own layer.
        self.current_layer: int | None = None
        # The image's extent in data coordinates (None: no image); new scale
        # bars and wheels go in the corners of its visible part.
        self.image_rect: Callable[[], QRectF | None] | None = None
        self._color_source = None  # the image's HistogramLUTItem
        # Color wheels are drawn this many times their radius: 1 on screen;
        # an exported figure sets it so that a wheel keeps its share of the
        # image (its radius is in screen pixels, and the figure's image is
        # smaller or larger than the window's). See figure_export.laid_out.
        self.key_scale = 1.0
        # On a figure page: the sizes of text and lines there.
        self.figure: FigureLook | None = None
        # () -> what the color wheel's dialog should say of the image's
        # values, or "".
        self.wheel_note_source: Callable[[], str] | None = None
        # The rotation a wheel needs to show the directions of the image's
        # values; None when they do not say.
        self.wheel_rotation_source: Callable[[], float | None] | None = None
        # () -> whether the image's values are directions, and whether it
        # shows them mirrored: then a new wheel is mirrored too. Without it
        # they are not.
        self.wheel_directions_source: Callable[[], tuple[bool, bool]] | None = None
        # () -> one degree in the unit of the image's values (π/180 where
        # they are in radians); without it they are in degrees.
        self.wheel_degree_source: Callable[[], float] | None = None
        # () -> the first and last value of a new wheel, in degrees; without
        # it -90 and 90.
        self.wheel_range_source: Callable[[], tuple[float, float]] | None = None
        # () -> whether x and y of the image run the other way than athina
        # draws them (Reverse of the Axis dialog): the directions stand in a
        # mirror then, and so does a wheel, which says what they are.
        self.reversed: Callable[[], tuple[bool, bool]] = lambda: (False, False)
        self._wheel_images: dict[tuple, tuple] = {}  # key: (picture, colors)
        self._wheel_colors = 0  # counts the changes of the image's colors
        self._wheel_timer = QTimer(self)
        self._wheel_timer.setSingleShot(True)
        self._wheel_timer.setInterval(120)
        self._wheel_timer.timeout.connect(self._repaint_wheels)
        self._items: list[DrawingItem] = []  # bottom to top
        self._selected: list[str] = []
        self._active = False
        self._tool = "select"
        self.pin = "image"  # for new objects
        # A graph of curves: "image" pins to its place in the data, and there
        # is no scale bar and no color wheel.
        self.on_graph = False
        # Whether x and y are log axes: the view has the log10 of the points.
        self.log_axes: Callable[[], tuple[bool, bool]] = lambda: (False, False)
        self.default_style = dict(DEFAULT_STYLE)
        self.decorations_visible = True
        self._undo: list[list[dict]] = []
        self._redo: list[list[dict]] = []
        self._drag: dict | None = None
        self._creating: DrawingItem | None = None
        self._create_origin = QPointF()
        self._polygon: DrawingItem | None = None
        self._band_origin: QPointF | None = None
        self._band_base: list[str] = []
        self.canvas = _DrawingCanvas(self)
        overlay_group(view_box)
        view_box.sigTransformChanged.connect(self.relayout)
        view_box.sigResized.connect(self.relayout)

    def cleanup(self) -> None:
        for signal in (
            self.view_box.sigTransformChanged,
            self.view_box.sigResized,
        ):
            try:
                signal.disconnect(self.relayout)
            except (RuntimeError, TypeError):
                pass
        self._wheel_timer.stop()
        self._disconnect_color_source()

    # ------------------------------------------------- keys to the image
    def set_color_source(self, source) -> None:
        """Color wheels take their colors from ``source``, the image's
        HistogramLUTItem (its lookup table and levels)."""
        self._disconnect_color_source()
        self._color_source = source
        if source is not None:
            source.sigLevelsChanged.connect(self._colors_changed)
            source.sigLookupTableChanged.connect(self._colors_changed)
        self._colors_changed()

    def _disconnect_color_source(self) -> None:
        source, self._color_source = self._color_source, None
        if source is None:
            return
        for signal in (source.sigLevelsChanged, source.sigLookupTableChanged):
            try:
                signal.disconnect(self._colors_changed)
            except (RuntimeError, TypeError):
                pass

    def _colors_changed(self, *_args) -> None:
        # Dragging the levels changes the colors many times a second: the
        # wheels keep their picture until the colors settle, then repaint
        # (a large wheel takes some 25 ms to render).
        self._wheel_colors += 1
        self._wheel_timer.start()

    def _repaint_wheels(self) -> None:
        self._wheel_images.clear()
        for item in self._items:
            if item.kind == "colorwheel":
                try:
                    item.update()
                except RuntimeError:  # the window is closing
                    return

    def wheel_image(self, record: dict, *, settled: bool = True):
        """A color wheel's picture in the image's current colors (with
        ``settled`` False, the one it shows while the colors change)."""
        # Drawn a little larger than needed and scaled down: resizing a wheel
        # does not render it again at every pixel.
        radius = math.ceil(float(record["radius"]) / 8.0) * 8.0
        rotation, mirrored = wheel_turn(record)
        degree = self._image_degree() if record.get("unit") == "image" else 1.0
        key = (radius, float(record["first"]), float(record["last"]), rotation, mirrored, degree, *self.reversed())
        image, colors = self._wheel_images.get(key, (None, None))
        if image is not None and (
            colors == self._wheel_colors
            or (not settled and self._wheel_timer.isActive())
        ):
            return image
        if len(self._wheel_images) > 24:
            self._wheel_images.clear()
        source = self._color_source
        image = render_wheel(
            radius, key[1], key[2], lambda values: lut_colors(source, values * degree), rotation, mirrored
        ).mirrored(*self.reversed())
        self._wheel_images[key] = (image, self._wheel_colors)
        return image

    def _pixels_per_unit(self) -> float:
        """Screen pixels per X-axis unit."""
        origin = self.view_box.mapFromView(QPointF(0.0, 0.0))
        unit = self.view_box.mapFromView(QPointF(1.0, 0.0))
        if origin is None or unit is None:
            return 0.0
        scale = abs(float(unit.x()) - float(origin.x()))
        return scale if math.isfinite(scale) else 0.0

    def length_pixels(self, length: float) -> float:
        """Screen pixels for ``length`` along the X axis."""
        return self._pixels_per_unit() * float(length)

    def pixels_to_length(self, pixels: float) -> float:
        scale = self._pixels_per_unit()
        return float(pixels) / scale if scale > 0.0 else 0.0

    def scale_bar_label(self, length: float) -> str:
        return f"{float(length):.7g} {self.x_units}".strip()

    def mark_label(self, record: dict) -> str:
        """A measurement mark's label from its points, as it is now."""
        return mark_labels(record, self.mark_units)[0]

    # ------------------------------------------------------------- layers
    def shown(self, record: dict) -> bool:
        """Whether an object shows on the current layer: a mark only on its
        own layer, a hidden saved profile's mark on none, everything else
        on all."""
        if record.get("hidden"):
            return False
        layer = record.get("layer")
        return (
            layer is None
            or self.current_layer is None
            or int(layer) == int(self.current_layer)
        )

    def set_current_layer(self, layer: int | None) -> None:
        """Show the objects of a stack layer (marks of others hide)."""
        self.current_layer = None if layer is None else int(layer)
        switched = False
        for item in self._items:
            shown = self.shown(item.record)
            if shown and item.stale:
                item.relayout()
            if shown != item.isVisible():
                switched = True
            item.setVisible(shown)
        hidden = [
            object_id for object_id in self._selected
            if not self.shown(self.item(object_id).record)
        ]
        if hidden:
            self.select([i for i in self._selected if i not in hidden])
        if switched:
            self.shown_changed.emit()

    def shown_items(self) -> list["DrawingItem"]:
        return [item for item in self._items if self.shown(item.record)]

    def _visible_image_area(self) -> QRectF:
        """The visible part of the image, in screen pixels (the whole view
        when there is no image or only a sliver of it shows)."""
        area = QRectF(self.view_box.boundingRect())
        rect = self.image_rect() if callable(self.image_rect) else None
        if rect is None:
            return area
        corners = [
            self.view_box.mapFromView(point)
            for point in (rect.topLeft(), rect.bottomRight())
        ]
        if any(corner is None for corner in corners):
            return area
        shown = QRectF(corners[0], corners[1]).normalized().intersected(area)
        if shown.width() < 60.0 or shown.height() < 60.0:
            return area
        return shown

    def add_scale_bar(self, length: float | None = None) -> str | None:
        """Add a scale bar at the bottom right of the visible image, pinned
        to the window; asks for its length unless given. Returns its id."""
        area = self._visible_image_area()
        if length is None:
            suggested = nice_length(self.pixels_to_length(0.2 * area.width()))
            length = self._ask_length(
                self._dialog_parent, suggested or 1.0, self.x_units
            )
            if length is None:
                return None
        point = QPointF(
            area.right() - 0.05 * area.width(),
            area.bottom() - 0.07 * area.height(),
        )
        self.set_tool("select")
        return self.add_record({
            "kind": "scalebar",
            "pin": "window",
            "points": [self.from_screen(point, "window")],
            "anchor": [1.0, 0.5],
            "length": float(length),
            "style": dict(KIND_STYLES["scalebar"]),
        })

    def add_color_wheel(
        self,
        first: float | None = None,
        last: float | None = None,
        *,
        rotation: float = 0.0,
    ) -> str | None:
        """Add a color wheel at the top right of the visible image, pinned
        to the window; asks for its range and rotation unless given. Returns
        its id."""
        _directions, mirrored = self._wheel_directions()
        if first is None or last is None:
            wheels = [i.record for i in self._items if i.kind == "colorwheel"]
            needed = self._wheel_rotation_needed() or 0.0
            values = self.wheel_range_source
            current = (*(values() if values is not None else (-90.0, 90.0)), needed)
            if wheels:  # as the last one; mirrored only where the image is
                turn, was_mirrored = wheel_turn(wheels[-1])
                current = (wheels[-1]["first"], wheels[-1]["last"], turn if was_mirrored == mirrored else needed)
            answer = self._ask_range(self._dialog_parent, *current, self._wheel_context(mirrored=mirrored))
            if answer is None:
                return None
            first, last, rotation = self._wheel_answer(answer, current)
        check_wheel_range(first, last)
        area = self._visible_image_area()
        point = QPointF(area.right() - WHEEL_MARGIN, area.top() + WHEEL_MARGIN)
        self.set_tool("select")
        return self.add_record({
            "kind": "colorwheel",
            "pin": "window",
            "points": [self.from_screen(point, "window")],
            "anchor": [1.0, 0.0],
            "radius": WHEEL_RADIUS,
            "first": float(first),
            "last": float(last),
            **(wheel_turn_fields(rotation, True) if mirrored else {"rotation": float(rotation)}),
            "unit": "image",
            "style": dict(KIND_STYLES["colorwheel"]),
        })

    def _image_degree(self) -> float:
        """One degree in the unit of the image's values."""
        source = self.wheel_degree_source
        return float(source()) if source is not None else 1.0

    def _wheel_rotation_needed(self) -> float | None:
        """The rotation at which a wheel shows the directions of the image's
        values, when the image says it (an XMLD fit's map)."""
        source = self.wheel_rotation_source
        return source() if source is not None else None

    def _wheel_directions(self) -> tuple[bool, bool]:
        """(whether the image's values are directions, whether it shows them
        mirrored)."""
        source = self.wheel_directions_source
        return source() if source is not None else (False, False)

    def _wheel_context(self, *, mirrored: bool = False) -> dict:
        """What the color wheel dialog shows besides the numbers: the
        image's colors, whether the wheel is a mirrored one, a note on the
        image's values, and the rotation they need."""
        source, degree = self._color_source, self._image_degree()
        note_source = self.wheel_note_source
        note, rotation = note_source() if note_source is not None else "", self._wheel_rotation_needed()
        directions, image_mirrored = self._wheel_directions()
        if directions and mirrored != image_mirrored:
            note, rotation = "⚠ This wheel turns the wrong way round for this image: delete it and add a new one.", None
        return {
            "colors": lambda values: lut_colors(source, values * degree),
            "mirrored": mirrored,
            "note": note,
            "rotation": rotation,
            **({"directions": True} if directions else {}),
        }

    @staticmethod
    def _wheel_answer(answer, current) -> tuple[float, float, float]:
        """(first, last, rotation) from the dialog's answer; an answer of
        two values keeps the current rotation."""
        values = tuple(answer)
        rotation = values[2] if len(values) > 2 else current[2]
        return float(values[0]), float(values[1]), float(rotation)

    def _reanchor(self, item: "DrawingItem") -> None:
        """Keep a scale bar's or wheel's point on its side nearest the edge
        of the view: a scale bar then grows away from that edge when
        zooming in, and a wheel keeps its corner when the window resizes."""
        area = self.view_box.boundingRect()
        if area.width() <= 0.0 or area.height() <= 0.0:
            return

        def third(position: float, low: float, size: float) -> float:
            if position < low + size / 3.0:
                return 0.0
            if position > low + 2.0 * size / 3.0:
                return 1.0
            return 0.5

        if item.kind == "scalebar":
            left, right = item.handle_points()
            anchor_x = third(0.5 * (left.x() + right.x()), area.left(), area.width())
            anchor_y = 0.5
            point = QPointF(left.x() + anchor_x * (right.x() - left.x()), left.y())
        else:
            box = item.outline_rect()
            anchor_x = third(box.center().x(), area.left(), area.width())
            anchor_y = third(box.center().y(), area.top(), area.height())
            point = QPointF(
                box.left() + anchor_x * box.width(),
                box.top() + anchor_y * box.height(),
            )
        item.record["anchor"] = [anchor_x, anchor_y]
        item.record["points"] = [self.from_screen(point, item.record["pin"])]
        item.relayout()

    # ------------------------------------------------------- coordinates
    def to_screen(self, point, pin: str) -> QPointF:
        x, y = float(point[0]), float(point[1])
        if pin == "window":
            area = self.view_box.boundingRect()
            return QPointF(
                area.left() + x * area.width(), area.top() + y * area.height()
            )
        # (Zero and less have no place on a log axis: far below it.)
        x, y = (math.log10(max(value, 1e-300)) if log else value for value, log in zip((x, y), self.log_axes()))
        mapped = self.view_box.mapFromView(QPointF(x, y))
        return QPointF(mapped) if mapped is not None else QPointF(x, y)

    def from_screen(self, position: QPointF, pin: str) -> list[float]:
        if pin == "window":
            area = self.view_box.boundingRect()
            width = area.width() or 1.0
            height = area.height() or 1.0
            return [
                (position.x() - area.left()) / width,
                (position.y() - area.top()) / height,
            ]
        mapped = self.view_box.mapToView(QPointF(position))
        return [10.0 ** min(value, 300.0) if log else float(value) for value, log in zip((mapped.x(), mapped.y()), self.log_axes())]

    # ------------------------------------------------------------ records
    def records(self) -> list[dict]:
        return [copy.deepcopy(item.record) for item in self._items]

    def color_wheel_turn(self) -> tuple[float, bool] | None:
        """(rotation, mirrored) of the last color wheel added (see
        wheel_turn); None without one. No record is copied (an arrow map
        asks at each change of the drawing)."""
        for item in reversed(self._items):
            if item.kind == "colorwheel":
                return wheel_turn(item.record)
        return None

    def set_records(self, records) -> None:
        """Show saved records (no undo step, no change signal)."""
        self._cancel_creation()
        for item in self._items:
            self._discard_item(item)
        self._items = []
        self._selected = []
        self._undo.clear()
        self._redo.clear()
        for record in normalize_records(records):
            self._items.append(self._make_item(record))
        self._restack()
        self.place_profile_labels()
        self.selection_changed.emit()

    def replace_records(self, records) -> None:
        """Show these records in place of the drawing as one change: one
        undo step and the change signal (a saved graph's drawing put
        back)."""
        before = self._snapshot()
        undo, redo = list(self._undo), list(self._redo)  # set_records clears them
        self.set_records(records)
        self._undo, self._redo = undo, redo
        self._commit(before)

    def _make_item(self, record: dict) -> DrawingItem:
        item = DrawingItem(self, record)
        item.setVisible(self.shown(record))
        return item

    def _discard_item(self, item: DrawingItem) -> None:
        scene = item.scene()
        if scene is not None:
            scene.removeItem(item)
        else:
            item.setParentItem(None)

    def _restack(self) -> None:
        for index, item in enumerate(self._items):
            item.setZValue(_OBJECT_Z + index)

    def item(self, object_id: str) -> DrawingItem | None:
        for item in self._items:
            if item.object_id == object_id:
                return item
        return None

    def items(self) -> list[DrawingItem]:
        return list(self._items)

    def relayout(self, *_args) -> None:
        for item in self._items:
            if item.isVisible():
                item.relayout()
            else:  # a mark of another layer: laid out when it shows
                item.stale = True
        for item in (self._creating, self._polygon):
            if item is not None:
                item.relayout()
        self.place_profile_labels()
        self.canvas.refresh()

    def place_profile_labels(self) -> None:
        """Hang the labels of the saved profiles' marks shown where each
        shows whole and clear of the others."""
        area = QRectF(self.view_box.boundingRect())
        if area.isEmpty():
            return
        taken: list[QRectF] = []
        for item in self._items:
            if item.kind == PROFILE_KIND and item.isVisible():
                item.place_tags(area, taken)

    # --------------------------------------------------------------- undo
    def _snapshot(self) -> list[dict]:
        return self.records()

    def _commit(self, before: list[dict]) -> None:
        after = self.records()
        if before == after:
            return
        self.place_profile_labels()
        self._undo.append(before)
        del self._undo[:-_UNDO_DEPTH]
        self._redo.clear()
        self.changed.emit(after)

    def can_undo(self) -> bool:
        return bool(self._undo)

    def next_step(self, command: str) -> list[dict] | None:
        """The step "undo" or "redo" would take: another one once the
        drawing changed."""
        steps = self._undo if command == "undo" else self._redo
        return steps[-1] if steps else None

    def forget_undo(self) -> None:
        """The image's pixels or layers moved: an undo step would bring an
        object back where its feature no longer is."""
        self._undo.clear()
        self._redo.clear()

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.records())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.records())
        self._restore(self._redo.pop())
        return True

    def _restore(self, records: list[dict]) -> None:
        selected = list(self._selected)
        undo, redo = list(self._undo), list(self._redo)  # set_records clears them
        self.set_records(records)
        self._undo, self._redo = undo, redo
        self._selected = [
            object_id for object_id in selected
            if self.item(object_id) and self.shown(self.item(object_id).record)
        ]
        self._update_selection_marks()
        self.changed.emit(self.records())

    # ---------------------------------------------------------- selection
    def selected_ids(self) -> list[str]:
        return list(self._selected)

    def selected_records(self) -> list[dict]:
        return [
            copy.deepcopy(item.record)
            for item in self._items
            if item.object_id in self._selected
        ]

    def select(self, object_ids) -> None:
        """Select these objects (those that show on this layer)."""
        wanted = [str(object_id) for object_id in object_ids]
        self._selected = [
            item.object_id for item in self._items
            if item.object_id in wanted and self.shown(item.record)
        ]
        self._update_selection_marks()

    def toggle_selected(self, object_id: str) -> None:
        if object_id in self._selected:
            self.select([i for i in self._selected if i != object_id])
        else:
            self.select([*self._selected, object_id])

    def select_all(self) -> None:
        self.select([item.object_id for item in self.shown_items()])

    def clear_selection(self) -> None:
        self.select([])

    def _update_selection_marks(self) -> None:
        for item in self._items:
            selected = item.object_id in self._selected
            if item.selected != selected:
                item.selected = selected
                item.relayout()
        self.selection_changed.emit()

    def set_figure_part(self, part: QRectF | None) -> None:
        """The figure to be laid out shows only this part of the window's
        view (fractions of it): the image, without the empty bands beside it.
        What is pinned to the window over that part keeps its place there; a
        scale bar in the image's corner stood well inside it in the figure.
        Text, scale bars, color wheels and the labels of marks that the window
        shows are whole in the figure. None: the window again."""
        view = QRectF(self.view_box.boundingRect())
        for item in self._items:
            item.figure_part, item.whole_in_figure = None, False
            if part is None or not (view.width() > 0.0 and view.height() > 0.0):
                continue
            seen = item.outline_rect()
            x, y = self.from_screen(seen.center(), "window")
            over_image = seen.intersects(QRectF(
                view.x() + part.x() * view.width(), view.y() + part.y() * view.height(),
                part.width() * view.width(), part.height() * view.height(),
            ))
            pinned = item.record["pin"] == "window"
            item.whole_in_figure = view.contains(seen.center()) and (pinned or over_image)
            if pinned and part.contains(x, y):
                item.figure_part = QRectF(part)

    def set_decorations_visible(self, visible: bool) -> None:
        """Hide selection marks (for an image export) or show them again."""
        self.decorations_visible = bool(visible)
        for item in self._items:
            item.update()

    # ------------------------------------------------------ mode and tool
    def is_active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        self._cancel_creation()
        if not active:
            self.clear_selection()
            self.set_tool("select")
        self.canvas.setVisible(active)
        self.canvas.refresh()
        for item in self._items:
            item.unsetCursor()
        self.active_changed.emit(active)

    def tool(self) -> str:
        return self._tool

    def set_tool(self, tool: str) -> None:
        tool = str(tool)
        if tool not in TOOLS:
            raise ValueError(f"Unknown drawing tool: {tool}")
        if tool != self._tool:
            self._cancel_creation()
            self._tool = tool
            if tool != "select":
                self.clear_selection()
            self.tool_changed.emit(tool)

    def accepts_object_mouse(self) -> bool:
        return self._active and self._tool == "select" and self._polygon is None

    # -------------------------------------------------------- editing ops
    def _new_record(self, kind: str, points: list[list[float]]) -> dict:
        style = normalize_style(self.default_style)
        if self._tool == "arrow":
            style["arrow_start"], style["arrow_end"] = False, True
        elif kind == "line":
            style["arrow_start"] = style["arrow_end"] = False
        return {
            "id": uuid.uuid4().hex,
            "kind": kind,
            "pin": self.pin,
            "points": points,
            "style": style,
        }

    def add_record(self, record: dict, *, select: bool = True) -> str | None:
        """Add an object (one undo step); returns its id."""
        record = normalize_record(record)
        if record is None:
            return None
        if self.item(record["id"]) is not None:
            record["id"] = uuid.uuid4().hex
        before = self._snapshot()
        self._items.append(self._make_item(record))
        self._restack()
        if select:
            self.select([record["id"]])
        self._commit(before)
        return record["id"]

    def delete_selected(self) -> bool:
        if not self._selected:
            return False
        return self.remove_objects(self._selected)

    def clear_all(self) -> bool:
        """Remove every object shown, the scale bars, wheels and this
        layer's marks too, and hide the saved profiles' marks (one undo
        step); marks of other layers stay."""
        self._cancel_creation()
        return self.remove_objects([item.object_id for item in self.shown_items()])

    def remove_objects(self, object_ids) -> bool:
        """Remove these objects, shown or not (one undo step). A saved
        profile's mark is hidden: the saved profile keeps it."""
        doomed = {str(object_id) for object_id in object_ids}
        removed = [
            item for item in self._items
            if item.object_id in doomed
            and not (item.kind == PROFILE_KIND and item.record.get("hidden"))
        ]
        if not removed:
            return False
        before = self._snapshot()
        for item in removed:
            if item.kind == PROFILE_KIND:
                item.record["hidden"] = True
                item.setVisible(False)
                continue
            self._items.remove(item)
            self._discard_item(item)
        self._selected = [i for i in self._selected if i not in doomed]
        self._restack()
        self._update_selection_marks()
        self._commit(before)
        return True

    def mark_records(self) -> list[dict]:
        """The measurement marks, on every layer, oldest first."""
        return [
            copy.deepcopy(item.record) for item in self._items
            if item.kind in MARK_KINDS
        ]

    def duplicate_selected(self, offset: float = 12.0) -> list[str]:
        if not self._selected:
            return []
        chosen = [
            i for i in self._items
            if i.object_id in self._selected and i.kind != PROFILE_KIND
        ]
        if not chosen:  # a saved profile has one mark
            return []
        before = self._snapshot()
        new_ids = []
        for item in chosen:
            record = copy.deepcopy(item.record)
            record["id"] = uuid.uuid4().hex
            if item.kind in MARK_KINDS:
                record["created_utc"] = now_utc()
            record["points"] = [
                self.from_screen(
                    self.to_screen(point, record["pin"])
                    + QPointF(offset, offset),
                    record["pin"],
                )
                for point in record["points"]
            ]
            self._items.append(self._make_item(record))
            new_ids.append(record["id"])
        self._restack()
        self.select(new_ids)
        self._commit(before)
        return new_ids

    def bring_to_front(self) -> None:
        self._reorder(front=True)

    def send_to_back(self) -> None:
        self._reorder(front=False)

    def _reorder(self, *, front: bool) -> None:
        if not self._selected:
            return
        before = self._snapshot()
        # The saved profiles' marks stay under the rest, in their order:
        # they are kept with the saved profiles, not with the image.
        marks = [i for i in self._items if i.kind == PROFILE_KIND]
        rest = [i for i in self._items if i.kind != PROFILE_KIND]
        chosen = [i for i in rest if i.object_id in self._selected]
        others = [i for i in rest if i.object_id not in self._selected]
        self._items = marks + (others + chosen if front else chosen + others)
        self._restack()
        self._commit(before)

    def apply_style(self, changes: dict) -> None:
        """Change the style of the selected objects (one undo step) and of
        objects drawn from now on (not when styling a scale bar or wheel)."""
        changes = {k: v for k, v in dict(changes).items() if k in DEFAULT_STYLE}
        chosen = [i for i in self._items if i.object_id in self._selected]
        if not any(item.kind in (*KEY_KINDS, *MEASURE_KINDS) for item in chosen):
            self.default_style = normalize_style({**self.default_style, **changes})
        if not chosen:
            return
        before = self._snapshot()
        for item in chosen:
            item.record["style"] = normalize_style(
                {**item.record["style"], **changes},
                KIND_STYLES.get(item.kind),
            )
            item.relayout()
        self._commit(before)

    def set_pin(self, pin: str) -> None:
        """Pin the selected objects (and new ones) to the image or the
        window, keeping them where they are on screen."""
        pin = "window" if pin == "window" else "image"
        self.pin = pin
        if not self._selected:
            return
        before = self._snapshot()
        for item in self._items:
            if item.kind in MEASURE_KINDS:
                continue  # it measures the image: pinned to it
            if item.object_id in self._selected and item.record["pin"] != pin:
                screen = item.screen_points()
                item.record["pin"] = pin
                item.record["points"] = [
                    self.from_screen(point, pin) for point in screen
                ]
                item.relayout()
                if item.kind in KEY_KINDS:  # on another side since a pan
                    self._reanchor(item)
        self._commit(before)

    def nudge(self, dx: float, dy: float) -> bool:
        if not self._selected:
            return False
        before = self._snapshot()
        for item in self._items:
            if item.object_id in self._selected and item.kind != PROFILE_KIND:
                self._move_item(item, item.screen_points(), QPointF(dx, dy))
                if item.kind in KEY_KINDS:  # as after a drag
                    self._reanchor(item)
        self._commit(before)
        return True

    def edit_object(self, object_id: str) -> None:
        """Double-click: change a text's text, a scale bar's length, a
        color wheel's first and last value or a mark's label (a saved
        profile's too)."""
        item = self.item(object_id)
        if item is None:
            return
        before = self._snapshot()
        record = item.record
        if item.kind == "text":
            text = self._ask_text(self._dialog_parent, record.get("text", ""))
            if text is None or not text.strip():
                return
            record["text"] = text
        elif item.kind == "scalebar":
            length = self._ask_length(
                self._dialog_parent, float(record["length"]), self.x_units
            )
            if length is None or _positive(length) is None:
                return
            record["length"] = float(length)
        elif item.kind == "colorwheel":
            turn, mirrored = wheel_turn(record)
            current = (record["first"], record["last"], turn)
            answer = self._ask_range(
                self._dialog_parent, *current, self._wheel_context(mirrored=mirrored)
            )
            if answer is None:
                return
            try:
                first, last, rotation = self._wheel_answer(answer, current)
                check_wheel_range(first, last)
            except (TypeError, ValueError):
                return
            record["first"], record["last"] = first, last
            record["unit"] = "image"  # with the colors that the dialog showed
            if mirrored:  # it stays so, with this turn
                record["fov_rotation"], record["rotation"] = rotation, 0.0
            else:
                record["rotation"] = rotation
        elif item.kind in MARK_KINDS:
            space = "reciprocal" if record.get("space") == "reciprocal" else "direct"
            prefix = self._ask_mark_label(
                self._dialog_parent,
                current_prefix(record),
                item.kind,
                default_prefix(item.kind, space),
            )
            if prefix is None:
                return
            # Empty, or the automatic D / R: the mark keeps no name of its
            # own (nothing changes when nothing was typed).
            record["name"] = prefix_name(record, prefix)
        elif item.kind == PROFILE_KIND:
            default = str(record.get("default_text", ""))
            text = self._ask_profile_label(
                self._dialog_parent, str(record.get("text", "")), default
            )
            if text is None:
                return
            record["text"] = text.strip() or default
        else:
            return
        item.relayout()
        self._commit(before)

    # --------------------------------------------------------- dragging
    def _move_item(self, item: DrawingItem, start: list[QPointF], delta: QPointF):
        pin = item.record["pin"]
        item.record["points"] = [
            self.from_screen(point + delta, pin) for point in start
        ]
        item.relayout()

    def begin_drag(self, object_id: str, handle: int | None) -> None:
        item = self.item(object_id)
        if item is None:
            return
        moving = [item] if handle is not None else [
            i for i in self._items if i.object_id in self._selected
        ]
        if item.kind == PROFILE_KIND:  # it stays where it was measured
            moving = []
        moving = [i for i in moving if i.kind != PROFILE_KIND]
        self._drag = {
            "before": self._snapshot(),
            "handle": handle,
            "item": item,
            "start": {i.object_id: i.screen_points() for i in moving},
            "handles": item.handle_points(),
        }

    def drag_to(self, delta: QPointF, *, constrain: bool = False) -> None:
        drag = self._drag
        if drag is None:
            return
        handle = drag["handle"]
        if handle is None:
            for object_id, start in drag["start"].items():
                item = self.item(object_id)
                if item is not None:
                    self._move_item(item, start, delta)
            return
        item = drag["item"]
        if item.kind == "scalebar":
            self._drag_bar_end(item, drag["handles"], handle, delta)
            return
        if item.kind == "colorwheel":
            self._drag_wheel_corner(item, drag["handles"], handle, delta)
            return
        start = drag["start"][item.object_id]
        points = [QPointF(point) for point in start]
        if item.kind in ("line", "polygon", *MARK_KINDS):
            moved = points[handle] + delta
            if constrain and item.kind in ("line", "distance"):
                moved = _snap_45(points[1 - handle], moved)
            points[handle] = moved
        elif item.kind in ("rectangle", "ellipse"):
            rect = _resize_rect(_rect(points), handle, delta)
            points = [rect.topLeft(), rect.bottomRight()]
        pin = item.record["pin"]
        item.record["points"] = [self.from_screen(p, pin) for p in points]
        item.relayout()

    def _drag_bar_end(self, item, ends, handle: int, delta: QPointF) -> None:
        """Drag a scale bar's end: the other end stays, and the length is
        a round number (1, 2 or 5 times a power of ten)."""
        fixed = QPointF(ends[1 - handle])
        moved = ends[handle].x() + delta.x()
        direction = 1.0 if moved > fixed.x() else -1.0
        if moved == fixed.x():
            direction = 1.0 if handle == 1 else -1.0
        length = nice_length(self.pixels_to_length(max(abs(moved - fixed.x()), 4.0)))
        if length <= 0.0:
            return
        item.record["length"] = length
        item.record["anchor"] = [0.0 if direction > 0.0 else 1.0, 0.5]
        item.record["points"] = [self.from_screen(fixed, item.record["pin"])]
        item.relayout()

    def _drag_wheel_corner(self, item, corners, handle: int, delta: QPointF):
        """Drag a wheel's corner: the opposite corner stays, and the wheel
        stays round."""
        fixed = QPointF(corners[(handle + 2) % 4])
        moved = corners[handle] + delta
        dx, dy = moved.x() - fixed.x(), moved.y() - fixed.y()
        side = max(abs(dx), abs(dy), 2.0 * _MIN_WHEEL_RADIUS)
        item.record["radius"] = min(side / 2.0, _MAX_WHEEL_RADIUS)
        item.record["anchor"] = [0.0 if dx >= 0.0 else 1.0, 0.0 if dy >= 0.0 else 1.0]
        item.record["points"] = [self.from_screen(fixed, item.record["pin"])]
        item.relayout()

    def end_drag(self) -> None:
        drag, self._drag = self._drag, None
        if drag is None:
            return
        for object_id in drag["start"]:
            item = self.item(object_id)
            if item is None:
                continue
            if item.kind in ("rectangle", "ellipse"):
                rect = _rect(item.screen_points())  # keep corners ordered
                pin = item.record["pin"]
                item.record["points"] = [
                    self.from_screen(rect.topLeft(), pin),
                    self.from_screen(rect.bottomRight(), pin),
                ]
                item.relayout()
            elif item.kind in KEY_KINDS:
                self._reanchor(item)
        self._commit(drag["before"])

    # ------------------------------------------------------- the canvas
    def _cancel_creation(self) -> None:
        for name in ("_creating", "_polygon"):
            item = getattr(self, name)
            if item is not None:
                self._discard_item(item)
                setattr(self, name, None)
        self._band_origin = None
        if self.canvas.band is not None:
            self.canvas.band = None
            self.canvas.update()

    def _preview(self, record: dict) -> DrawingItem:
        item = self._make_item(record)
        item.setZValue(_OBJECT_Z + len(self._items) + 1)
        return item

    def canvas_hover(self, position: QPointF) -> None:
        if self._polygon is not None:
            pin = self._polygon.record["pin"]
            self._polygon.record["points"][-1] = self.from_screen(position, pin)
            self._polygon.relayout()

    def canvas_click(self, event) -> None:
        button = event.button()
        if button != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        event.accept()
        position = QPointF(event.pos())
        tool = self._tool
        if tool == "select":
            if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.clear_selection()
        elif tool == "text":
            self._create_text(position)
        elif tool == "polygon":
            if event.double():
                self.finish_polygon()
            else:
                self._add_polygon_point(position)

    def canvas_drag(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        if event.isStart() and event.modifiers() & Qt.KeyboardModifier.AltModifier:
            event.ignore()
            return
        event.accept()
        tool = self._tool
        start = QPointF(event.buttonDownPos())
        current = QPointF(event.pos())
        constrain = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if tool == "select":
            self._band_drag(event, start, current)
        elif tool in ("line", "arrow", "rectangle", "ellipse"):
            self._shape_drag(event, tool, start, current, constrain)
        elif tool == "polygon":
            if event.isFinish():
                self._add_polygon_point(current)
        elif tool == "text" and event.isFinish():
            self._create_text(start)

    def _band_drag(self, event, start: QPointF, current: QPointF) -> None:
        if event.isStart():
            self._band_origin = start
            shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            self._band_base = list(self._selected) if shift else []
        band = QRectF(start, current).normalized()
        self.canvas.band = band
        self.canvas.update()
        hit = [
            item.object_id
            for item in self.shown_items()
            if band.intersects(item.outline_rect())
        ]
        self.select([*self._band_base, *hit])
        if event.isFinish():
            self.canvas.band = None
            self._band_origin = None
            self.canvas.update()

    def _shape_drag(self, event, tool, start, current, constrain) -> None:
        kind = "line" if tool in ("line", "arrow") else tool
        if event.isStart():
            self._cancel_creation()
            record = self._new_record(
                kind,
                [self.from_screen(start, self.pin)] * 2,
            )
            self._creating = self._preview(record)
            self._create_origin = start
        if self._creating is None:
            return
        end = QPointF(current)
        if constrain:
            end = (
                _snap_45(start, end) if kind == "line" else _square(start, end)
            )
        pin = self._creating.record["pin"]
        self._creating.record["points"] = [
            self.from_screen(start, pin), self.from_screen(end, pin)
        ]
        self._creating.relayout()
        if not event.isFinish():
            return
        item, self._creating = self._creating, None
        record = copy.deepcopy(item.record)
        self._discard_item(item)
        span = end - start
        if max(abs(span.x()), abs(span.y())) < _MIN_DRAG:
            return
        if kind in ("rectangle", "ellipse"):
            rect = QRectF(start, end).normalized()
            record["points"] = [
                self.from_screen(rect.topLeft(), pin),
                self.from_screen(rect.bottomRight(), pin),
            ]
        self.add_record(record)
        self.set_tool("select")

    def _create_text(self, position: QPointF) -> None:
        text = self._ask_text(self._dialog_parent, "")
        if text is None or not text.strip():
            return
        record = self._new_record("text", [self.from_screen(position, self.pin)])
        record["text"] = text
        self.add_record(record)
        self.set_tool("select")

    def _add_polygon_point(self, position: QPointF) -> None:
        if self._polygon is None:
            point = self.from_screen(position, self.pin)
            record = self._new_record("polygon", [point, list(point)])
            self._polygon = self._preview(record)
            return
        polygon = self._polygon
        pin = polygon.record["pin"]
        points = polygon.record["points"]
        first = self.to_screen(points[0], pin)
        # A click on the first corner closes the polygon.
        if len(points) >= 4 and math.hypot(
            position.x() - first.x(), position.y() - first.y()
        ) <= HANDLE_SIZE:
            self.finish_polygon()
            return
        points[-1] = self.from_screen(position, pin)
        points.append(list(points[-1]))
        polygon.relayout()

    def polygon_in_progress(self) -> bool:
        return self._polygon is not None

    def finish_polygon(self) -> bool:
        """Make the polygon from the corners clicked so far."""
        polygon, self._polygon = self._polygon, None
        if polygon is None:
            return False
        record = copy.deepcopy(polygon.record)
        self._discard_item(polygon)
        points = record["points"][:-1]  # the last one follows the mouse
        # Drop repeats (a second click on the same place). Equal only: all
        # corners are "close" on an image of 10 nm in metres.
        unique: list[list[float]] = []
        for point in points:
            if not unique or point != unique[-1]:
                unique.append(point)
        if len(unique) < 3:
            return False
        record["points"] = unique
        self.add_record(record)
        self.set_tool("select")
        return True

    # ------------------------------------------------------------- keys
    @staticmethod
    def _plain_key(event) -> tuple[int, bool] | None:
        """(key, shift) for a key without ⌘, ⌥ or ⌃ (those stay
        shortcuts, e.g. ⌘⌫); None otherwise. macOS marks arrow keys as
        keypad keys, so that flag is ignored."""
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if modifiers & ~Qt.KeyboardModifier.ShiftModifier:
            return None
        return event.key(), shift

    def wants_key(self, event) -> bool:
        """Whether ``handle_key`` would use this key, without using it: the
        view then keeps it from window shortcuts (←/→ step the layers)."""
        if not self._active:
            return False
        plain = self._plain_key(event)
        if plain is None:
            return False
        key, _shift = plain
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) or key in _ARROWS:
            return bool(self._selected)
        if key == Qt.Key.Key_Escape:
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return self._polygon is not None
        return False

    def handle_key(self, event) -> bool:
        """Keys for the drawing while its tools are open; True if used."""
        if not self._active:
            return False
        plain = self._plain_key(event)
        if plain is None:
            return False
        key, shift = plain
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            return self.delete_selected()
        if key == Qt.Key.Key_Escape:
            if self._polygon is not None or self._creating is not None:
                self._cancel_creation()
            elif self._tool != "select":
                self.set_tool("select")
            else:
                self.clear_selection()
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return self.finish_polygon()
        if key in _ARROWS:
            dx, dy = _ARROWS[key]
            step = 10.0 if shift else 1.0
            return self.nudge(dx * step, dy * step)
        return False

    # ------------------------------------------------------ context menu
    def build_context_menu(self, parent=None) -> QMenu:
        menu = QMenu(parent)
        selected = [i for i in self._items if i.object_id in self._selected]
        edits = {
            "text": "Edit text…",
            "scalebar": "Edit length…",
            "colorwheel": "Edit color wheel…",
            "distance": "Edit label…",
            "angle": "Edit label…",
            PROFILE_KIND: "Edit label…",
        }
        if len(selected) == 1 and selected[0].kind in edits:
            object_id = selected[0].object_id
            menu.addAction(edits[selected[0].kind]).triggered.connect(
                lambda _checked=False: self.edit_object(object_id)
            )
        duplicate = menu.addAction("Duplicate")
        duplicate.triggered.connect(
            lambda _checked=False: self.duplicate_selected()
        )
        # A saved profile has one mark.
        duplicate.setEnabled(any(i.kind != PROFILE_KIND for i in selected))
        movable = any(i.kind != PROFILE_KIND for i in selected)
        front = menu.addAction("Bring to front")
        front.triggered.connect(lambda _checked=False: self.bring_to_front())
        back = menu.addAction("Send to back")
        back.triggered.connect(lambda _checked=False: self.send_to_back())
        for action in (front, back):
            # A saved profile's mark stays under the other objects.
            action.setEnabled(movable)
        menu.addSeparator()
        pins = {item.record["pin"] for item in selected}
        only_marks = bool(selected) and all(
            item.kind in MEASURE_KINDS for item in selected
        )
        for pin, text in (
            ("image", "Pin to graph" if self.on_graph else "Pin to image"), ("window", "Pin to window")
        ):
            action = QAction(text, menu)
            action.setCheckable(True)
            action.setChecked(pins == {pin})
            action.setEnabled(not only_marks)  # marks stay on the image
            action.triggered.connect(
                lambda _checked=False, pin=pin: self.set_pin(pin)
            )
            menu.addAction(action)
        menu.addSeparator()
        # A saved profile's mark is hidden, not deleted: say so.
        only_profiles = bool(selected) and all(
            item.kind == PROFILE_KIND for item in selected
        )
        menu.addAction("Hide on image" if only_profiles else "Delete").triggered.connect(
            lambda _checked=False: self.delete_selected()
        )
        return menu

    def show_context_menu(self, screen_position) -> None:
        menu = self.build_context_menu(self._dialog_parent)
        menu.exec(screen_position)
        menu.deleteLater()
