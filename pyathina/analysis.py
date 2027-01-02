"""Structured metadata and xarray builders for saved analyses."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np
import xarray as xr

from pyathina.complex_data import no_value, working_dtype
from pyathina.experiment import ExperimentItem
from pyathina.file_checks import path_note
from pyathina.formatting import in_units, no_unit, one_unit_missing
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, mean_direction
from pyathina.models import _coord_edges, _rounded_span, nearest_pixel, pixel_places
from pyathina.models import ImageStack


ANALYSIS_METADATA_KEY = "pyathina_analysis"
# How a 1D operation (baseline, background, peak fit, …) made a profile
# from one without an analysis record (a loaded Igor wave, say).
PROFILE_OPERATION_METADATA_KEY = "pyathina_profile_operation"
ANALYSIS_SCHEMA_VERSION = 2
ANALYSIS_ANNOTATION_KEY = "annotation"
# In a saved profile's annotation: the step of its image that moved the pixels
# it was measured on (see mark_has_place). In a step of an image: it did.
PIXELS_MOVED_KEY = "pixels_moved"
AXES_EXCHANGED = "rotate_axes"  # what is drawn stays, and the same step again puts it right
ANALYSIS_ANNOTATION_COLORS = (
    "#e53935",
    "#1e88e5",
    "#43a047",
    "#8e24aa",
    "#fb8c00",
    "#00acc1",
    "#6d4c41",
    "#d81b60",
    "#3949ab",
    "#7cb342",
)


def free_color(palette: Sequence[str], used: Iterable[str]) -> str:
    """The first of ``palette`` ("#rrggbb") not used yet, nor one that looks
    the same (the two blues of marks and added curves); once all are, the
    first of those used least."""
    def parts(color: str) -> list[int]:
        return [int(color[at:at + 2], 16) for at in (1, 3, 5)]

    taken = [parts(color) for color in used if re.fullmatch("#[0-9a-fA-F]{6}", color)]
    return min(palette, key=lambda color: sum(
        max(abs(a - b) for a, b in zip(parts(color), other)) < 32 for other in taken
    ))


def add_analysis_annotation(
    metadata: dict[str, Any],
    *,
    label: str,
    color: str,
) -> dict[str, Any]:
    """Attach a unique color-linked display annotation."""
    annotated = deepcopy(metadata)
    present = annotated.get(ANALYSIS_ANNOTATION_KEY)
    moved = present.get(PIXELS_MOVED_KEY) if isinstance(present, dict) else None
    annotated[ANALYSIS_ANNOTATION_KEY] = {
        "id": uuid4().hex,
        "label": str(label),
        "color": str(color),
        # Made from another saved profile: measured where that one was.
        **({} if moved is None else {PIXELS_MOVED_KEY: moved}),
    }
    return annotated


def mark_has_place(annotation: dict, image_attrs: dict) -> bool:
    """Whether a saved profile's mark (its ``annotation``) has a place on its
    image (``image_attrs``) as this is now: not after a step that moved the
    pixels since it was measured (turned, flipped, rows taken out), while that
    step is in the image's history. Restore from backup and the console's
    Undo take it out again. (``earlier``: such a step before that one, which
    is of another history: a = b in Python. ``since``: measured after this
    step, it has a place only while this one is in the history.)"""
    history = history_in(image_attrs)
    moved = annotation.get(PIXELS_MOVED_KEY)
    if not isinstance(moved, dict):
        return True
    while isinstance(moved.get("earlier"), dict) and not _stands_in(history, moved):
        moved = moved["earlier"]
    since = moved.get("since")
    if isinstance(since, dict):
        return _stands_in(history, since) and not _stands_in(history, moved)
    return int(moved.get("step", 0)) > 0 and not _stands_in(history, moved)


def _stands_in(history: list, moved: dict) -> bool:
    """Whether the step ``moved`` (see _step_of) is one of a history."""
    number = int(moved.get("step", 0))
    return 0 < number <= len(history) and all(
        moved.get(key) == value for key, value in _step_of(history, number).items()
    )


def history_in(attrs: Mapping) -> list[dict]:
    """The steps in the metadata of a dataset, oldest first."""
    records = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    records = [records] if isinstance(records, dict) else records
    return [record for record in records if isinstance(record, dict)] if isinstance(records, (list, tuple)) else []


def moves_of(attrs: Mapping) -> list[list[str]]:
    """The steps in the metadata of an image that turned or flipped it, took
    rows out or exchanged its axes: [operation, when] of each. What was typed
    for its axes or drawn before one of them is beside its place, and on a
    square image nothing else tells."""
    return [
        [str(record.get("operation", "")), str(record.get("created_utc", ""))] for record in history_in(attrs)
        if record.get(PIXELS_MOVED_KEY) or record.get("operation") == AXES_EXCHANGED
    ]


def _step_of(history: list, number: int) -> dict:
    """What tells step ``number`` (from 1) of a history from another one."""
    record = history[number - 1]
    return {
        "step": number,
        "operation": str(record.get("operation", "")),
        "created_utc": str(record.get("created_utc", "")),
    }


def pixels_moved(experiment, source_id: str, before: dict, after: dict) -> None:
    """The last step of an image (its metadata ``before`` and ``after`` it)
    moved the pixels: the marks of its saved profiles have no place on it."""
    history = history_in(after)
    if not history:
        return
    after[IMAGE_OPERATIONS_METADATA_KEY] = [*history[:-1], {**history[-1], PIXELS_MOVED_KEY: True}]
    moved = _step_of(history, len(history))
    old = history_in(before)
    # Measured on an image turned before: without that turn (Restore from
    # backup) it has no place either.
    turns = [number for number in range(1, len(old) + 1) if old[number - 1].get(PIXELS_MOVED_KEY)]
    if turns:
        moved["since"] = _step_of(old, turns[-1])
    _take_marks_off(experiment, source_id, before, moved, after)


def undone_steps(old: list, new: list) -> range:
    """The numbers of the steps of a history ``old`` that are not in ``new``."""
    same = 0
    while same < min(len(old), len(new)) and _step_of(old, same + 1) == _step_of(new, same + 1):
        same += 1
    return range(same + 1, len(old) + 1)


def measured_after(metadata: dict, history: list, number: int) -> bool:
    """Whether a saved profile (its analysis record) was measured after step
    ``number`` of its image, by the times of both. (Until 1.81.7 Set dataset
    scaling kept none: then by the steps that a Z profile keeps of its image.
    Where neither tells, it is taken for measured before, as is usual.)"""
    then, step = str(metadata.get("created_utc") or ""), str(history[number - 1].get("created_utc") or "")
    if then and step:
        return then > step
    source = metadata.get("source")
    steps = source.get("history") if isinstance(source, dict) else None
    return isinstance(steps, (list, tuple)) and len(steps) >= number


def moves_undone(experiment, source_id: str, before: dict, after: dict) -> None:
    """An image is as it was before some of its steps (Restore from backup,
    the console's Undo): when one of them moved the pixels, what was measured
    after it has no place on the image any more."""
    old = history_in(before)
    steps = [number for number in undone_steps(old, history_in(after)) if old[number - 1].get(PIXELS_MOVED_KEY)]
    if steps:
        # For good, unless that step comes back (a = b in Python, undone).
        _take_marks_off(experiment, source_id, before, {"step": 0, "since": _step_of(old, steps[-1])})


def mark_lost_its_shape(item, image_attrs: dict, *, back: bool) -> None:
    """The last step of an image changed the steps of its axes unevenly, and
    the area or line of its saved profile ``item`` is not straight on them
    any more (drawing.bends): its mark has no place on the image, until that
    step is undone. ``back``: it was undone just now, and the profile was
    measured after it."""
    metadata = stored_analysis_metadata(item)
    mark = metadata.get(ANALYSIS_ANNOTATION_KEY)
    if not isinstance(mark, dict) or not mark_has_place(mark, image_attrs):
        return
    history = history_in(image_attrs)
    moved = {"bent": True, **({"step": 0} if back or not history else _step_of(history, len(history)))}
    turns = [number for number in range(1, len(history)) if history[number - 1].get(PIXELS_MOVED_KEY)]
    if turns and not back:
        moved["since"] = _step_of(history, turns[-1])  # as pixels_moved
    data = item.profile if item.profile is not None else item.stack.data_array
    data.attrs[ANALYSIS_METADATA_KEY] = {**metadata, ANALYSIS_ANNOTATION_KEY: {**mark, PIXELS_MOVED_KEY: moved}}


def shape_is_lost(item, image_attrs: dict) -> bool:
    """Whether the area or line of the saved profile ``item`` is not that of
    the pixels it was measured on any more (mark_lost_its_shape)."""
    mark = (stored_analysis_metadata(item) or {}).get(ANALYSIS_ANNOTATION_KEY)
    moved = mark.get(PIXELS_MOVED_KEY) if isinstance(mark, dict) else None
    return isinstance(moved, dict) and bool(moved.get("bent")) and not mark_has_place(mark, image_attrs)


def _take_marks_off(experiment, source_id: str, before: dict, moved: dict, after: dict | None = None) -> None:
    """The marks that have a place on the image as it was ``before`` get the
    record ``moved``. So do those without one there that would seem to have
    one on the image ``after``, with the history of another image: they keep
    their own record in it."""
    for item in experiment.items():
        metadata = stored_analysis_metadata(item)
        source = metadata.get("source") if metadata is not None else None
        mark = metadata.get(ANALYSIS_ANNOTATION_KEY) if metadata is not None else None
        if (
            isinstance(source, dict)
            and str(source.get("item_id", "")) == str(source_id)
            and isinstance(mark, dict)
            and (mark_has_place(mark, before) or after is not None and mark_has_place(mark, after))
        ):
            data = item.profile if item.profile is not None else item.stack.data_array
            earlier = mark.get(PIXELS_MOVED_KEY)
            keep = not mark_has_place(mark, before) and isinstance(earlier, dict)
            record = {**moved, "earlier": earlier} if keep else dict(moved)  # (its own "since" is in there)
            data.attrs[ANALYSIS_METADATA_KEY] = {
                **metadata, ANALYSIS_ANNOTATION_KEY: {**mark, PIXELS_MOVED_KEY: record}
            }


def hide_copied_mark(attrs: dict, own: dict | None = None) -> None:
    """Data made or copied from a saved profile bring its record along: the
    mark would lie over the profile's own on the image. It starts hidden, as
    that of a duplicate does. ``own``: the analysis metadata of the dataset
    whose data these replace, whose own mark stays as it is."""
    record = attrs.get(ANALYSIS_METADATA_KEY)
    mark = record.get(ANALYSIS_ANNOTATION_KEY) if isinstance(record, dict) else None
    if not isinstance(mark, dict):
        return
    present = own.get(ANALYSIS_ANNOTATION_KEY) if isinstance(own, dict) else None
    if isinstance(present, dict) and present.get("id") == mark.get("id"):
        shown = bool(present.get("shown", False))
    else:
        shown = False
    if bool(mark.get("shown", False)) != shown:
        attrs[ANALYSIS_METADATA_KEY] = {
            **record, ANALYSIS_ANNOTATION_KEY: {**mark, "shown": shown}
        }


def analysis_tag(name: str, source_names: Iterable[str] = ()) -> str:
    """The short label of a saved analysis drawn on its source image.

    "<source>_lprof_0" is tagged "lprof_0". A name that does not start with
    the source's name (a renamed profile) is shown as it is.
    """
    name = str(name).strip()
    for source in source_names:
        prefix = f"{str(source).strip()}_"
        if len(prefix) > 1 and len(name) > len(prefix) and name.startswith(prefix):
            return name[len(prefix):]
    return name


def stored_analysis_metadata(
    value: ExperimentItem | ImageStack | xr.DataArray,
) -> dict[str, Any] | None:
    """The analysis metadata itself, not a copy (cheap): read it, never
    change it; see get_analysis_metadata."""
    if isinstance(value, ExperimentItem):
        if value.profile is not None:
            data_array = value.profile
        elif value.stack is not None:
            data_array = value.stack.data_array
        else:
            return None
    elif isinstance(value, ImageStack):
        data_array = value.data_array
    else:
        data_array = value
    metadata = data_array.attrs.get(ANALYSIS_METADATA_KEY)
    return metadata if isinstance(metadata, dict) else None


def get_analysis_metadata(
    value: ExperimentItem | ImageStack | xr.DataArray,
) -> dict[str, Any] | None:
    """Return a defensive copy of analysis metadata, if present."""
    metadata = stored_analysis_metadata(value)
    return deepcopy(metadata) if metadata is not None else None


def recorded_angle_period(metadata: dict[str, Any] | None) -> float | None:
    """The period of the angles a profile holds, by its record; None for other
    values, and for what an operation made of angles (the cosine of a phase,
    a mean set to 1), but for a circular mean of them."""
    parameters = (metadata or {}).get("parameters") or {}
    made = parameters.get("profile_operation")
    if isinstance(made, dict) and made.get("mean") != "circular":
        return None
    period = parameters.get("angle_period")
    return float(period) if period else None


def _absolute_source_path(item: ExperimentItem) -> str | None:
    stack = item.stack
    if stack is None:
        raise ValueError("Analysis sources must be image datasets.")
    source_path = stack.source_path
    if not source_path:
        source_path = stack.data_array.attrs.get("source_filepath")
    if not source_path:
        return None
    return path_note(str(source_path))


def source_metadata(
    item: ExperimentItem,
    *,
    data_browser_path: str | None = None,
) -> dict[str, Any]:
    """Describe an analysis source using stable and readable paths."""
    if item.stack is None:
        raise ValueError("Analysis sources must be image datasets.")
    return {
        "item_id": item.item_id,
        "name": item.name,
        "data_browser_path": data_browser_path or item.name,
        "system_path": _absolute_source_path(item),
    }


def rectangular_roi_metadata(
    item: ExperimentItem,
    roi_physical,
    roi_pixel,
) -> dict[str, Any]:
    """Build physical and pixel geometry for a rectangular ROI."""
    return {
        "type": "rectangular_roi",
        "physical": tuple(float(value) for value in roi_physical),
        "pixel": tuple(int(value) for value in roi_pixel),
        "axis_units": {
            "x": item.stack.axis_units("x"),
            "y": item.stack.axis_units("y"),
        },
    }


def line_roi_metadata(
    item: ExperimentItem,
    start_physical,
    end_physical,
    start_pixel,
    end_pixel,
    width_px: int,
) -> dict[str, Any]:
    """Build physical and pixel geometry for a line ROI."""
    return {
        "type": "line_roi",
        "start_physical": tuple(float(value) for value in start_physical),
        "end_physical": tuple(float(value) for value in end_physical),
        "start_pixel": tuple(float(value) for value in start_pixel),
        "end_pixel": tuple(float(value) for value in end_pixel),
        "width_px": int(width_px),
        "axis_units": {
            "x": item.stack.axis_units("x"),
            "y": item.stack.axis_units("y"),
        },
    }


def mask_pixel_bounds(mask) -> tuple[int, int, int, int] | None:
    """The pixel bounds (x0, y0, width, height) of the pixels of ``mask``;
    None for a mask without pixels."""
    mask = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or columns.size == 0:
        return None
    return (
        int(columns[0]),
        int(rows[0]),
        int(columns[-1] - columns[0] + 1),
        int(rows[-1] - rows[0] + 1),
    )


def area_statistic(values, statistic: str = "mean", *, period: float | None = None) -> np.ndarray:
    """Mean (or ``"sum"``) over the last axis, an area's pixels, for the
    Z-profile and the 4D t-profile. NaN pixels are skipped (the empty
    corners of a rotated image, say: they made the Z-profile NaN on every
    layer); where none has a value the result is NaN. Real values are
    summed in float64, complex ones in complex128. With a ``period`` the
    values are angles, and the mean is the circular one, as Binning takes:
    3.09 and -3.09 rad average to 3.14, not to 0."""
    values = np.asarray(values)
    values = values.astype(working_dtype(values.dtype), copy=False)
    valid = ~np.isnan(values)
    count = valid.sum(axis=-1)
    if period is not None and str(statistic).casefold() != "sum":
        valid = np.isfinite(values)
        count = np.maximum(valid.sum(axis=-1), 1)
        angles = 2.0 * np.pi / float(period) * np.where(valid, values, 0.0)
        c = np.where(valid, np.cos(angles), 0.0).sum(axis=-1) / count
        s = np.where(valid, np.sin(angles), 0.0).sum(axis=-1) / count
        mean = mean_direction(c, s, period, positive=not np.any(values[valid] < 0.0))
        if not valid.any():
            return mean
        # Angles that start elsewhere (30 to 210 degrees, say): the mean
        # among them, not one a whole period away.
        # (With a little room: the mean of equal angles is their value but
        # for the last digit, and came out a period away from them.)
        low, high = values[valid].min(), values[valid].max()
        room = 1e-9 * abs(float(period))
        mean = np.where((mean < low - room) & (mean + period <= high + room), mean + period, mean)
        return np.where((mean > high + room) & (mean - period >= low - room), mean - period, mean)
    total = np.where(valid, values, 0.0).sum(axis=-1)
    if str(statistic).casefold() != "sum":
        total = total / np.where(count > 0, count, 1)
    return np.where(count > 0, total, no_value(values.dtype))


def pixels_of_layers(data, mask) -> Iterator[np.ndarray]:
    """The pixels ``mask`` of the layers of ``data``, a row for each layer;
    of some layers at a time: those of a large area on all layers, copied at
    once, took 2 s at each step of a region that is dragged."""
    data, mask = np.asarray(data), np.asarray(mask, dtype=bool)
    # The rows and columns the area reaches over, in place of the whole image.
    around = tuple(
        slice(hit[0], hit[-1] + 1) if hit.size else slice(0)
        for hit in (np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0)))
    )
    mask = mask[around]
    step = max(1, 2**20 // max(1, int(np.count_nonzero(mask))))
    for start in range(0, len(data), step):
        # (One by one: six times faster than data[:, mask].)
        yield np.stack([layer[around][mask] for layer in data[start : start + step]])


def area_profile(data, mask, statistic: str = "mean", *, period: float | None = None) -> np.ndarray:
    """:func:`area_statistic` of the pixels ``mask`` on each layer of ``data``."""
    parts = pixels_of_layers(data, mask)
    if period is not None:
        # At which end of the period a mean angle lies goes by the angles of all layers.
        parts = [np.concatenate(list(parts))]
    return np.concatenate([area_statistic(part, statistic, period=period) for part in parts])


def uneven_sum_note(values, each: str = "layer") -> str:
    """A word where a sum over the last axis (an area's pixels) leaves out
    pixels without a value, more on some layers (``each``) than on others: it then
    changes with their number too. Layers without any value are gaps.
    (``values`` may come in parts, as from :func:`pixels_of_layers`.)"""
    missing = np.hstack([np.isnan(part).mean(axis=-1) for part in values])
    missing = missing[missing < 1.0]
    if missing.size == 0 or missing.max() - missing.min() < 1e-3:  # a pixel or two of many
        return ""
    return (
        f"up to {100.0 * missing.max():.3g} % of the pixels have no value, "
        f"not alike on every {each}, and are missing from the sum"
    )


def _overlaps(coords: np.ndarray, low: float, high: float) -> bool:
    """Whether a span overlaps the image along one axis at all."""
    edges = _coord_edges(coords)
    low, high = _rounded_span(edges, low, high)
    return bool(max(edges[0], edges[-1]) > low and min(edges[0], edges[-1]) < high)


def _touched(coords: np.ndarray, low: float, high: float) -> np.ndarray:
    """The pixels along one axis whose cells (between the pixel edges) a
    span from ``low`` to ``high`` overlaps; one pixel at least."""
    edges = _coord_edges(coords)
    low, high = _rounded_span(edges, low, high)
    lower = np.minimum(edges[:-1], edges[1:])
    upper = np.maximum(edges[:-1], edges[1:])
    touched = (upper > low) & (lower < high)
    if not touched.any() and coords.size:
        # Narrower than a pixel, on a boundary: the pixel nearest the middle.
        touched[int(np.argmin(np.abs(coords - 0.5 * (low + high))))] = True
    return touched


def area_middle(geometry: dict) -> tuple[float, float]:
    """The middle of an image window's area, as athina keeps it on the image:
    a point itself, else the middle of the box around the area."""
    if geometry["type"] == "point":
        return tuple(float(value) for value in geometry["point"])
    if geometry["type"] == "polygon":
        points = np.asarray(geometry["points"], dtype=np.float64)
        return tuple(float(value) for value in 0.5 * (points.min(axis=0) + points.max(axis=0)))
    x, y, width, height = (float(value) for value in geometry["bounds"])
    return x + 0.5 * width, y + 0.5 * height


def moved_area(geometry: dict, dx: float, dy: float) -> dict:
    """The same area elsewhere on the image."""
    def moved(x, y, *size) -> list[float]:
        return [float(x) + dx, float(y) + dy, *size]

    if geometry["type"] == "polygon":
        return {**geometry, "points": [moved(*point) for point in geometry["points"]]}
    key = "point" if geometry["type"] == "point" else "bounds"
    return {**geometry, key: moved(*geometry[key])}


def area_mask(geometry: dict, x_coords, y_coords) -> np.ndarray:
    """The pixels (rows = y, columns = x) inside an area: a saved Z
    profile's geometry or an image window's selection, on the image's x
    and y coordinates. ValueError for a geometry that is not an area.

    A rectangle takes every pixel it touches (strictly: not a pixel whose
    edge it only meets), as athina's ROI stats, Crop and Partition do and as Igor athina's Z-profile does (it rounds the edges to the
    nearest pixel centres); the Z-profile here once took only the pixels
    whose centres lie inside, about a row and a column fewer. Ellipses and
    polygons take the pixels whose centres lie inside."""
    x_coords = np.asarray(x_coords, dtype=np.float64)
    y_coords = np.asarray(y_coords, dtype=np.float64)
    shape = (y_coords.size, x_coords.size)
    kind = geometry.get("type")
    if kind == "point":
        mask = np.zeros(shape, dtype=bool)
        if x_coords.size and y_coords.size:
            x, y = (float(value) for value in geometry["point"])
            mask[nearest_pixel(y_coords, y), nearest_pixel(x_coords, x)] = True
        return mask
    yy, xx = np.meshgrid(pixel_places(y_coords), pixel_places(x_coords), indexing="ij")
    if kind in {"rectangle", "rectangular_roi", "circle", "ellipse"}:
        bounds = geometry["physical"] if kind == "rectangular_roi" else geometry["bounds"]
        x, y, width, height = (float(value) for value in bounds)
        x0, x1 = sorted((x, x + width))
        y0, y1 = sorted((y, y + height))
        if kind in {"rectangle", "rectangular_roi"}:
            if not (x_coords.size and y_coords.size):
                return np.zeros(shape, dtype=bool)
            rows = _touched(y_coords, y0, y1)
            columns = _touched(x_coords, x0, x1)
            # Only where the rectangle overlaps the image at all.
            if not (_overlaps(x_coords, x0, x1) and _overlaps(y_coords, y0, y1)):
                return np.zeros(shape, dtype=bool)
            return rows[:, np.newaxis] & columns[np.newaxis, :]
        rx = max((x1 - x0) / 2.0, np.finfo(float).eps)
        ry = max((y1 - y0) / 2.0, np.finfo(float).eps)
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        # On the outline up to rounding: a circle of whole pixels came out
        # lopsided on a µm scale, without some of its outermost pixels.
        return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0 + 1e-9
    if kind == "polygon":
        vertices = np.asarray(geometry["points"], dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[0] < 3:
            return np.zeros(shape, dtype=bool)
        inside = np.zeros(shape, dtype=bool)
        x_vertices = vertices[:, 0]
        y_vertices = vertices[:, 1]
        previous = len(vertices) - 1
        for current in range(len(vertices)):
            xi, yi = x_vertices[current], y_vertices[current]
            xj, yj = x_vertices[previous], y_vertices[previous]
            crossing = ((yi > yy) != (yj > yy)) & (
                xx < (xj - xi) * (yy - yi) / (yj - yi + 1e-300) + xi
            )
            inside ^= crossing
            previous = current
        return inside
    raise ValueError(f"Not an area: {kind!r}.")


def points_in_units(points, axis_units: dict | None, stack: ImageStack):
    """(x, y) points of an image with ``axis_units`` at the same place on the
    axes of ``stack``. ValueError, in words, where a unit cannot be converted.
    By their numbers where one of the two has no unit (missing_place_unit), and
    for ``axis_units`` None: not known (kept by an earlier version)."""
    if axis_units is None:
        return points
    placed = []
    for axis, values in zip("xy", zip(*points)):
        unit, wanted = str(axis_units.get(axis, "") or ""), stack.axis_units(axis)
        converted = in_units(values, unit, wanted)
        if converted is None:
            if not (no_unit(unit) or no_unit(wanted)):
                raise ValueError(f"the line or area is in {unit}, this image in {wanted}")
            converted = values
        placed.append([float(value) for value in converted])
    return tuple(zip(*placed))


def missing_place_unit(axis_units: dict | None, stack: ImageStack) -> str:
    """For the user: a line or area taken by its numbers, since it or the
    image has no unit; else ""."""
    for axis in "xy" if axis_units is not None else "":
        unit, wanted = str(axis_units.get(axis, "") or ""), stack.axis_units(axis)
        if one_unit_missing(unit, wanted):
            return (
                f"the line or area has no unit; taken in this image's ({wanted})" if no_unit(unit)
                else f"the line or area is in {unit}, this image has no unit; taken by its numbers"
            )
    return ""


def geometry_in_units(geometry: dict, axis_units: dict | None, stack: ImageStack) -> dict:
    """An area of ``area_mask`` as :func:`points_in_units`."""
    if "bounds" in geometry:
        x, y, width, height = geometry["bounds"]
        (x, y), (width, height) = points_in_units(((x, y), (width, height)), axis_units, stack)
        return {**geometry, "bounds": (x, y, width, height)}
    if "points" in geometry:
        return {**geometry, "points": points_in_units(geometry["points"], axis_units, stack)}
    if "point" in geometry:
        return {**geometry, "point": points_in_units((geometry["point"],), axis_units, stack)[0]}
    return geometry


def analysis_metadata(
    analysis_type: str,
    item: ExperimentItem,
    geometry: dict[str, Any],
    *,
    data_browser_path: str | None = None,
    parameters: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a versioned provenance record for a saved analysis."""
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_type": str(analysis_type),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_metadata(
            item,
            data_browser_path=data_browser_path,
        ),
        "geometry": deepcopy(geometry),
        "parameters": deepcopy(parameters or {}),
        "result": deepcopy(result or {}),
    }


def line_profile_data_array(
    distance,
    profile,
    *,
    metadata: dict[str, Any],
    distance_attrs: dict[str, Any],
) -> xr.DataArray:
    """Create a one-dimensional saved line-profile data array."""
    values = np.asarray(profile, dtype=np.float64)
    return xr.DataArray(
        values,
        dims=("distance",),
        coords={
            "distance": xr.DataArray(
                np.asarray(distance, dtype=np.float64),
                dims=("distance",),
                attrs=deepcopy(distance_attrs),
            ),
        },
        attrs={
            "analysis_type": str(metadata.get("analysis_type", "line_profile")),
            ANALYSIS_METADATA_KEY: deepcopy(metadata),
        },
        name="signal",
    )


def z_profile_data_array(
    z_values,
    profile,
    *,
    metadata: dict[str, Any],
    z_attrs: dict[str, Any],
    axis: str = "z",
) -> xr.DataArray:
    """Create a one-dimensional saved z-profile data array (with ``axis``
    "t", a t-profile: along the chunks of 4D data)."""
    values = np.asarray(profile, dtype=np.float64)
    return xr.DataArray(
        values,
        dims=(axis,),
        coords={
            axis: xr.DataArray(
                np.asarray(z_values, dtype=np.float64),
                dims=(axis,),
                attrs=deepcopy(z_attrs),
            ),
        },
        attrs={
            "analysis_type": f"{axis}_profile",
            ANALYSIS_METADATA_KEY: deepcopy(metadata),
        },
        name="signal",
    )


def plane_profile_stack(
    distance,
    z_values,
    plane,
    *,
    name: str,
    source_path: str | None,
    metadata: dict[str, Any],
    distance_attrs: dict[str, Any],
    z_attrs: dict[str, Any],
) -> ImageStack:
    """Create an image stack for a distance-by-z plane profile. Its values
    have the unit its record says (image_operations.shared_value_attrs)."""
    image = np.asarray(plane, dtype=np.float64)
    data_array = xr.DataArray(
        image[np.newaxis, :, :],
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                [0.0],
                dims=("z",),
                attrs={"long_name": "plane", "units": "index"},
            ),
            "y": xr.DataArray(
                np.asarray(z_values, dtype=np.float64),
                dims=("y",),
                attrs=deepcopy(z_attrs),
            ),
            "x": xr.DataArray(
                np.asarray(distance, dtype=np.float64),
                dims=("x",),
                attrs=deepcopy(distance_attrs),
            ),
        },
        attrs={
            **((metadata.get("result") or {}).get("value_attrs") or {}),
            "analysis_type": "plane_profile",
            ANALYSIS_METADATA_KEY: deepcopy(metadata),
        },
        name="signal",
    )
    return ImageStack.from_xarray(
        data_array,
        name=name,
        source_path=source_path,
    )
