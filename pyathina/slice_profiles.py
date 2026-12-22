"""The numbers of the Slice viewer's profiles (layout A, the user's pick of
2026-12-18).

A view of the viewer is the stack cut across one axis (see
:mod:`pyathina.slice_viewer`): its picture has the view's ``up`` axis along
the rows and its ``across`` axis along the columns, and it averages
``average`` slices around the cut. From it:

* :func:`box_profile`: the values along one axis, averaged over a range of
  slices of each other axis: the two lines of a view, and the curves where
  the three cuts cross. As the viewer's Average, a mean in which one empty
  value makes the mean empty, and of angles the circular mean.
* :func:`line_plane`: along a line drawn in a view, for every slice of the
  view's cut axis: the plane profile. :func:`row_mean` of it is the line
  profile at the cut, what the view shows along the line.
* :func:`area_curve`: the mean over an area of a view, for every slice of
  its cut axis. Pixels without a value are left out, as in the Z profile.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import xarray as xr

from pyathina import complex_data
from pyathina.analysis import ANALYSIS_METADATA_KEY, area_mask, area_statistic
from pyathina.formatting import same_unit
from pyathina.image_operations import angle_period, circular_block_mean, mean_direction
from pyathina.models import ImageStack
from pyathina.processing import line_profile_from_image, line_slice_from_stack

DIMENSION = {"z": 0, "y": 1, "x": 2}


def averaged_range(index: int, width: int, size: int) -> tuple[int, int]:
    """(first, last) of the ``width`` slices around ``index``, of which those
    beyond an end of the data are left out. An even width has its extra
    slice on the far side."""
    width = max(1, int(width))
    first = int(index) - (width - 1) // 2
    return max(0, first), min(int(size) - 1, first + width - 1)


def _mean_rows(values: np.ndarray, period: float | None) -> np.ndarray:
    """The mean of each row of a 2D array: empty where one value is."""
    if values.shape[1] == 1:
        return values[:, 0]
    if period is not None:
        return circular_block_mean(values, (1, values.shape[1]), period)[:, 0]
    return np.mean(values, axis=1, dtype=complex_data.working_dtype(values.dtype))


def box_profile(stack: ImageStack, along: str, ranges: dict[str, tuple[int, int]]) -> np.ndarray:
    """The values along ``along``, each the mean over the slices
    ``ranges[axis] = (first, last)`` of the other two axes."""
    data = np.asarray(stack.data)
    index = [slice(None)] * 3
    for axis, (first, last) in ranges.items():
        index[DIMENSION[axis]] = slice(int(first), int(last) + 1)
    part = np.moveaxis(data[tuple(index)], DIMENSION[along], 0)
    return _mean_rows(part.reshape(part.shape[0], -1), angle_period(stack))


def row_mean(plane: np.ndarray, first: int, last: int, period: float | None = None) -> np.ndarray:
    """The mean of the rows ``first`` to ``last`` of a plane profile: the
    line profile of a view that averages those slices."""
    rows = np.asarray(plane)[int(first) : int(last) + 1]
    return _mean_rows(rows.T, period)


def cut_layers(stack: ImageStack, axis: str) -> np.ndarray:
    """The stack with the slices across ``axis`` first, each with the view's
    up axis along its rows and its across axis along its columns. No copy."""
    return np.moveaxis(np.asarray(stack.data), DIMENSION[axis], 0)


def view_geometry(stack: ImageStack, across: str, up: str) -> ImageStack:
    """An image with the view's axes (x = across, y = up) and no values worth
    the name: for its coordinate helpers."""
    coords = {
        "z": [0.0],
        "y": np.asarray(getattr(stack, f"{up}_coords"), dtype=np.float64),
        "x": np.asarray(getattr(stack, f"{across}_coords"), dtype=np.float64),
    }
    da = xr.DataArray(np.zeros((1, coords["y"].size, coords["x"].size), dtype=np.uint8), dims=("z", "y", "x"), coords=coords)
    da.coords["y"].attrs.update(units=stack.axis_units(up))
    da.coords["x"].attrs.update(units=stack.axis_units(across))
    return ImageStack.from_xarray(da, name="view")


def line_plane(
    stack: ImageStack,
    axis: str,
    across: str,
    up: str,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int = 1,
) -> tuple[str, np.ndarray, np.ndarray, dict]:
    """Along the line from ``start`` to ``end`` (across, up) in the view cut
    across ``axis``: (dimension, positions, plane, attrs of the positions),
    the dimension being the axis a level or upright line runs along, else
    "distance". The plane
    has a row for every slice across ``axis``; each value is the mean over
    ``width`` pixels across the line, interpolated (of angles the nearest
    pixel's, averaged round the circle).

    A level line has the across axis' values as its positions, an upright
    one the up axis' values. A slanted line has its length from ``start``:
    in the axes' unit when they have one; in pixels of the view when they do
    not (1/Å and eV), since such a length has no unit."""
    geometry = view_geometry(stack, across, up)
    pixel = lambda point: tuple(  # noqa: E731
        geometry.coord_to_pixel_float_extrapolated(name, float(value)) for name, value in zip("xy", point)
    )
    samples = geometry.line_samples_px(start, end)
    layers = cut_layers(stack, axis)
    period = angle_period(stack)
    order = 0 if period is not None else 1
    common = dict(width_px=int(width), interpolation_order=order, samples=samples, period=period)
    if np.iscomplexobj(layers):
        distance, real = line_slice_from_stack(layers.real, pixel(start), pixel(end), **common)
        _distance, imaginary = line_slice_from_stack(layers.imag, pixel(start), pixel(end), **common)
        plane = real + 1j * imaginary
    else:
        distance, plane = line_slice_from_stack(layers, pixel(start), pixel(end), **common)
    count = distance.size
    (h0, u0), (h1, u1) = start, end
    if u0 == u1 and h0 != h1:
        return across, np.linspace(h0, h1, count), plane, _axis_attrs(stack, across)
    if h0 == h1 and u0 != u1:
        return up, np.linspace(u0, u1, count), plane, _axis_attrs(stack, up)
    if same_unit(stack.axis_units(across), stack.axis_units(up)):
        length = float(np.hypot(h1 - h0, u1 - u0))
        attrs = {"long_name": "distance", "units": stack.axis_units(across)}
        return "distance", np.linspace(0.0, length, count), plane, attrs
    return "distance", np.asarray(distance, dtype=np.float64), plane, {"long_name": "distance", "units": "px"}


def _distinct(points) -> list[tuple[float, float]]:
    """The points of a path without a point repeated at once (a segment
    without length has nothing to sample)."""
    result: list[tuple[float, float]] = []
    for point in points:
        point = (float(point[0]), float(point[1]))
        if not result or point != result[-1]:
            result.append(point)
    return result


def path_plane(
    stack: ImageStack,
    axis: str,
    across: str,
    up: str,
    points,
    width: int = 1,
) -> tuple[str, np.ndarray, np.ndarray, dict, list[float]]:
    """:func:`line_plane` along a path through ``points`` (across, up), its
    segments one after the other: (dimension, positions, plane, attrs of the
    positions, the position of each point).

    Two points are the line of :func:`line_plane`, with its positions. A
    path of more has the distance travelled from its first point: in the
    axes' unit when both have the same one, else in pixels of the view. The
    sample at a corner is taken once."""
    points = _distinct(points)
    if len(points) < 2:
        raise ValueError("A path needs two different points.")
    if len(points) == 2:
        dimension, positions, plane, attrs = line_plane(stack, axis, across, up, points[0], points[1], width)
        return dimension, positions, plane, attrs, [float(positions[0]), float(positions[-1])]
    one_unit = same_unit(stack.axis_units(across), stack.axis_units(up))
    geometry = view_geometry(stack, across, up)
    planes, positions, marks, travelled = [], [], [0.0], 0.0
    for start, end in zip(points[:-1], points[1:]):
        dimension, own, plane, _attrs = line_plane(stack, axis, across, up, start, end, width)
        count = plane.shape[1]
        if one_unit:
            distance = np.linspace(0.0, float(np.hypot(end[0] - start[0], end[1] - start[1])), count)
        elif dimension == "distance":
            distance = np.asarray(own, dtype=np.float64)  # pixels already
        else:
            # A level or upright piece: its samples' places, in pixels.
            name = "x" if dimension == across else "y"
            pixels = np.array([geometry.coord_to_pixel_float_extrapolated(name, float(value)) for value in own])
            distance = np.abs(pixels - pixels[0])
        first = 1 if planes else 0  # the corner belongs to the piece before
        planes.append(plane[:, first:])
        positions.append(travelled + distance[first:])
        travelled += float(distance[-1])
        marks.append(travelled)
    attrs = {"long_name": "distance", "units": stack.axis_units(across) if one_unit else "px"}
    return "distance", np.concatenate(positions), np.hstack(planes), attrs, marks


def path_vectors(stack: ImageStack, axis: str, across: str, up: str, points, width: int) -> np.ndarray:
    """:func:`line_vectors` along the path of :func:`path_plane`."""
    points = _distinct(points)
    pieces = []
    for start, end in zip(points[:-1], points[1:]):
        vectors = line_vectors(stack, axis, across, up, start, end, width)
        pieces.append(vectors[:, (1 if pieces else 0):])
    return np.hstack(pieces)


def path_bands(stack: ImageStack, across: str, up: str, points, width: int) -> list[list[tuple[float, float]]]:
    """:func:`line_band` of each segment of a path."""
    points = _distinct(points)
    return [line_band(stack, across, up, start, end, width) for start, end in zip(points[:-1], points[1:])]


def line_vectors(
    stack: ImageStack,
    axis: str,
    across: str,
    up: str,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
) -> np.ndarray:
    """For a map of angles: along the line of :func:`line_plane`, for every
    slice, the mean over the width of the angles' unit vectors (complex, at
    360°·θ/period; nearest pixels, those without a value left out). Their
    direction is the plane's angle; kept as vectors they average over
    slices into one circular mean of all the angles."""
    geometry = view_geometry(stack, across, up)
    first, last = (
        tuple(geometry.coord_to_pixel_float_extrapolated(name, float(value)) for name, value in zip("xy", point))
        for point in (start, end)
    )
    samples = geometry.line_samples_px(start, end)
    turn = 2.0 * np.pi / angle_period(stack)
    rows = []
    for layer in cut_layers(stack, axis):
        angles = turn * np.asarray(layer, dtype=np.float64)
        parts = [
            line_profile_from_image(part, first, last, width_px=int(width), interpolation_order=0, samples=samples)[1]
            for part in (np.cos(angles), np.sin(angles))
        ]
        rows.append(parts[0] + 1j * parts[1])
    return np.array(rows)


def vectors_mean(vectors: np.ndarray, plane: np.ndarray, first: int, last: int, period: float) -> np.ndarray:
    """The circular mean over the slices ``first`` to ``last`` of
    :func:`line_vectors` (empty where one slice is); from 0 to the period
    when none of the plane's angles there is negative, as other means."""
    mean = np.mean(vectors[int(first) : int(last) + 1], axis=0)
    angles = np.asarray(plane)[int(first) : int(last) + 1]
    positive = not np.any(angles[np.isfinite(angles)] < 0.0)
    return mean_direction(mean.real, mean.imag, period, positive=positive)


def line_band(
    stack: ImageStack,
    across: str,
    up: str,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
) -> list[tuple[float, float]]:
    """The corners (across, up) of what a line ``width`` pixels wide takes in
    a view: half the width on each side, in the view's pixels (as
    :func:`line_plane` samples it). A line without length: a square."""
    geometry = view_geometry(stack, across, up)
    first = np.array([geometry.coord_to_pixel_float_extrapolated(name, value) for name, value in zip("xy", start)])
    last = np.array([geometry.coord_to_pixel_float_extrapolated(name, value) for name, value in zip("xy", end)])
    half = 0.5 * max(1, int(width))
    delta = last - first
    length = float(np.hypot(*delta))
    if length <= 1e-12:
        corners = [first + (dx, dy) for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))]
    else:
        offset = np.array([-delta[1], delta[0]]) / length * half
        corners = [first + offset, last + offset, last - offset, first - offset]
    return [
        (geometry.pixel_to_coord_float("x", float(px)), geometry.pixel_to_coord_float("y", float(py)))
        for px, py in corners
    ]


def slices_band(stack: ImageStack, axis: str, first: int, last: int) -> tuple[float, float]:
    """From the outer edge of slice ``first`` to that of ``last`` along
    ``axis``: what an average of those slices takes."""
    edges = stack.axis_edges(axis)
    return float(edges[int(first)]), float(edges[int(last) + 1])


def area_curve(stack: ImageStack, axis: str, across: str, up: str, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """The mean over the rectangle ``bounds`` (across, up, width, height) of
    the view cut across ``axis``, for each of its slices: every pixel it
    touches, those without a value left out (as the Z profile)."""
    mask = area_mask(
        {"type": "rectangle", "bounds": tuple(float(value) for value in bounds)},
        getattr(stack, f"{across}_coords"),
        getattr(stack, f"{up}_coords"),
    )
    values = cut_layers(stack, axis)[:, mask]
    if not mask.any():
        return np.full(values.shape[0], np.nan)
    period = angle_period(stack)
    if period is None:
        return area_statistic(values, "mean")
    turn = 2.0 * np.pi / period
    values = values.astype(np.float64)
    finite = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        c = np.nanmean(np.where(finite, np.cos(turn * values), np.nan), axis=1)
        s = np.nanmean(np.where(finite, np.sin(turn * values), np.nan), axis=1)
    return mean_direction(c, s, period, positive=not np.any(values[finite] < 0.0))


def _axis_attrs(stack: ImageStack, axis: str) -> dict:
    attrs = dict(stack.data_array.coords[axis].attrs)
    if not str(attrs.get("long_name", "") or "").strip():
        attrs["long_name"] = "layer" if axis == "z" else axis
    return attrs


def axis_attrs(stack: ImageStack, axis: str) -> dict:
    """The attributes a profile along ``axis`` gives its positions."""
    return _axis_attrs(stack, axis)


def profile_data_array(dimension: str, positions, values, position_attrs: dict, metadata: dict) -> xr.DataArray:
    """A saved profile along ``dimension`` (the stack's axis, "x", "y" or
    "z", or "distance" along a line), with its record."""
    values = np.asarray(values)
    return xr.DataArray(
        values.astype(complex_data.working_dtype(values.dtype)),
        dims=(dimension,),
        coords={dimension: xr.DataArray(np.asarray(positions, dtype=np.float64), dims=(dimension,), attrs=deepcopy(position_attrs))},
        attrs={"analysis_type": str(metadata.get("analysis_type", "profile")), ANALYSIS_METADATA_KEY: deepcopy(metadata)},
        name="signal",
    )
