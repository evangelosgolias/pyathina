"""Structured metadata and xarray builders for saved analyses."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import xarray as xr

from pyathina.experiment import ExperimentItem
from pyathina.models import ImageStack


ANALYSIS_METADATA_KEY = "pyathina_analysis"
# How a 1D operation (baseline, background, peak fit, …) made a profile
# from one without an analysis record (a loaded Igor wave, say).
PROFILE_OPERATION_METADATA_KEY = "pyathina_profile_operation"
ANALYSIS_SCHEMA_VERSION = 2
ANALYSIS_ANNOTATION_KEY = "annotation"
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


def add_analysis_annotation(
    metadata: dict[str, Any],
    *,
    label: str,
    color_index: int,
) -> dict[str, Any]:
    """Attach a unique color-linked display annotation."""
    annotated = deepcopy(metadata)
    annotated[ANALYSIS_ANNOTATION_KEY] = {
        "id": uuid4().hex,
        "label": str(label),
        "color": ANALYSIS_ANNOTATION_COLORS[
            int(color_index) % len(ANALYSIS_ANNOTATION_COLORS)
        ],
    }
    return annotated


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


def _absolute_source_path(item: ExperimentItem) -> str | None:
    stack = item.stack
    if stack is None:
        raise ValueError("Analysis sources must be image datasets.")
    source_path = stack.source_path
    if not source_path:
        source_path = stack.data_array.attrs.get("source_filepath")
    if not source_path:
        return None
    return str(Path(str(source_path)).expanduser().resolve())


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


def area_mask(geometry: dict, x_coords, y_coords) -> np.ndarray:
    """The pixels (rows = y, columns = x) inside an area: a saved Z
    profile's geometry or an image window's selection, on the image's x
    and y coordinates. ValueError for a geometry that is not an area."""
    x_coords = np.asarray(x_coords, dtype=np.float64)
    y_coords = np.asarray(y_coords, dtype=np.float64)
    shape = (y_coords.size, x_coords.size)
    kind = geometry.get("type")
    if kind == "point":
        mask = np.zeros(shape, dtype=bool)
        if x_coords.size and y_coords.size:
            x, y = (float(value) for value in geometry["point"])
            mask[int(np.argmin(np.abs(y_coords - y))), int(np.argmin(np.abs(x_coords - x)))] = True
        return mask
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    if kind in {"rectangle", "rectangular_roi", "circle", "ellipse"}:
        bounds = geometry["physical"] if kind == "rectangular_roi" else geometry["bounds"]
        x, y, width, height = (float(value) for value in bounds)
        x0, x1 = sorted((x, x + width))
        y0, y1 = sorted((y, y + height))
        if kind in {"rectangle", "rectangular_roi"}:
            return (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        rx = max((x1 - x0) / 2.0, np.finfo(float).eps)
        ry = max((y1 - y0) / 2.0, np.finfo(float).eps)
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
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
) -> xr.DataArray:
    """Create a one-dimensional saved z-profile data array."""
    values = np.asarray(profile, dtype=np.float64)
    return xr.DataArray(
        values,
        dims=("z",),
        coords={
            "z": xr.DataArray(
                np.asarray(z_values, dtype=np.float64),
                dims=("z",),
                attrs=deepcopy(z_attrs),
            ),
        },
        attrs={
            "analysis_type": "z_profile",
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
    """Create an image stack for a distance-by-z plane profile."""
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
