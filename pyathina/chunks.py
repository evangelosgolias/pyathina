"""Operations on 4D datasets: stacks with a chunk axis ``t``.

A 4D dataset ``(t, z, y, x)`` holds one 3D stack per chunk, for example one
energy stack per time step (see :mod:`pyathina.models`). These functions
work on the chunk axis itself; the 3D tools work on one chunk, or on every
chunk through :meth:`pyathina.models.ImageStack.map_chunks`.

All functions return new stacks and leave their input unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
import xarray as xr

from pyathina import complex_data
from pyathina.direction_maps import take_joined_mark, without_place
from pyathina.drift import without_drift_of_others
from pyathina.formatting import same_unit
from pyathina.image_operations import (
    ANGLE_UNITS,
    CHUNKS_METADATA_KEY,
    angle_period,
    forget_layer_values,
    forget_saved_drift,
    is_an_amount,
    keep_every_layer_marks,
    keep_shared_layer_values,
    mean_direction,
    period_record,
    on_one_turn,
    rearrange_layers,
    rename_quantity,
    shared_value_attrs,
    unlike_values,
)
from pyathina.models import AXES_3D, AXES_4D, ImageStack, format_axis_value, runs_one_way, same_places


class ChunkRunCancelled(ValueError):
    """Processing every chunk was cancelled; nothing was changed."""


def _require_4d(stack: ImageStack) -> None:
    if not stack.is_4d:
        raise ValueError(f"{stack.name} has no chunks (it is not 4D data).")


def chunk_value_text(stack: ImageStack, index: int) -> str:
    """'t = 1.5 s' (or 'chunk 3') for one chunk."""
    coord = stack.data_array.coords["t"]
    units = str(coord.attrs.get("units", ""))
    label = str(coord.attrs.get("long_name", "t")) or "t"
    value = float(coord.values[int(index)])
    if units.strip() in {"", "index"} and value == float(index):
        return f"chunk {int(index)}"
    return f"{label} = {format_axis_value(value, units)}"


def chunk_layout(stack: ImageStack | None) -> tuple | None:
    """What stays the same while chunk ``k`` is the same chunk: their number,
    the order of their t values and the operations on the chunks (a swap of
    z and t can keep the other two). None for data without chunks."""
    if stack is None or not stack.is_4d:
        return None
    order = np.argsort(np.asarray(stack.t_coords), kind="stable").tolist()
    return stack.n_chunks, order, deepcopy(stack.data_array.attrs.get(CHUNKS_METADATA_KEY))


def parse_chunk_selection(text: str, n_chunks: int) -> list[int]:
    """0-based chunks such as '0,3,5-8', in the order given."""
    from pyathina.image_operations import parse_layer_selection

    try:
        return parse_layer_selection(text, n_chunks)
    except ValueError as exc:
        raise ValueError(str(exc).replace("Layer", "Chunk").replace("layer", "chunk")) from None


def _with_record(stack: ImageStack, record: dict) -> ImageStack:
    attrs = dict(stack.data_array.attrs)
    history = attrs.get(CHUNKS_METADATA_KEY, [])
    history = list(history) if isinstance(history, list) else []
    history.append(record)
    attrs[CHUNKS_METADATA_KEY] = history
    stack.data_array.attrs = attrs
    return stack


def _t_values(stack: ImageStack, indices: Sequence[int]) -> list[float]:
    return [float(value) for value in stack.t_coords[list(indices)]]


def extract_chunks(stack: ImageStack, indices: Sequence[int]) -> ImageStack:
    """The chosen chunks as a new dataset: one chunk gives a 3D stack,
    several a 4D dataset with those chunks."""
    _require_4d(stack)
    indices = [int(index) for index in indices]
    if not indices:
        raise ValueError("Choose at least one chunk.")
    for index in indices:
        stack._chunk_position(index)
    selected = stack.data_array.isel(t=indices)
    values = np.array(selected.data, copy=True)
    data_array = xr.DataArray(
        values,
        dims=AXES_4D,
        coords={axis: selected.coords[axis].copy(deep=True) for axis in AXES_4D},
        attrs=deepcopy(without_drift_of_others(dict(stack.data_array.attrs), indices, still_4d=len(indices) > 1)),
        name=stack.data_array.name,
    )
    result = ImageStack.from_xarray(data_array, name=stack.name, source_path=stack.source_path)
    return _with_record(
        result,
        {
            "operation": "extract_chunks",
            "chunks": indices,
            "t_values": _t_values(stack, indices),
        },
    )


def split_chunks(stack: ImageStack) -> list[ImageStack]:
    """One 3D stack per chunk (named ``<name>_t<index>``)."""
    _require_4d(stack)
    width = max(3, len(str(stack.n_chunks - 1)))
    results = []
    for index in range(stack.n_chunks):
        chunk = extract_chunks(stack, [index])
        chunk.name = f"{stack.name}_t{index:0{width}d}"
        results.append(chunk)
    return results


def _attrs_along(stack: ImageStack, first: ImageStack) -> dict:
    """The metadata of ``stack``, what it says of its layers in the order in
    which ImageStack.from_chunks puts them beside those of ``first``."""
    attrs = dict(stack.data_array.attrs)
    if not stack.scanned_opposite_to(first):
        return attrs
    return rearrange_layers(attrs, stack.layers_along(first).tolist(), n_images=stack.n_images)


def combine_stacks(
    stacks: Sequence[ImageStack],
    *,
    name: str,
    t_values: Sequence[float] | None = None,
    t_units: str = "index",
    t_label: str = "t",
    source_names: Sequence[str] | None = None,
) -> ImageStack:
    """3D stacks of one size joined into a 4D dataset, one chunk each.

    The first stack gives the z, y and x axes and the metadata (of its layers
    and its values' unit only what the others have too); the names of all
    sources are kept in the chunk record.
    """
    stacks = list(stacks)
    if len(stacks) < 2:
        raise ValueError("Select at least two image stacks to combine.")
    first = stacks[0]
    for stack in stacks[1:]:
        if stack.data.shape != first.data.shape:
            raise ValueError(
                f"{stack.name} holds {stack.n_images} x {stack.shape2d[0]} x "
                f"{stack.shape2d[1]} values and {first.name} "
                f"{first.n_images} x {first.shape2d[0]} x {first.shape2d[1]}: "
                "stacks combined into chunks must have one size."
            )
        for axis in AXES_3D:
            # As Make stack: the chunks take the first stack's axes.
            units, other = first.axis_units(axis), stack.axis_units(axis)
            if axis == "z" and {units, other} & {"", "index"}:
                continue  # layers that are only numbered pair by number
            if not same_unit(units, other):
                raise ValueError(
                    f"All selected datasets must have the same {axis}-axis units: "
                    f"'{first.name}' is in '{units}', '{stack.name}' in '{other}'."
                )
    result = ImageStack.from_chunks(
        on_one_turn(stacks),
        name=name,
        t_values=t_values,
        t_units=t_units,
        t_label=t_label,
    )
    keep_shared_layer_values(
        result.data_array.attrs, [_attrs_along(stack, first) for stack in stacks[1:]], first.n_images
    )
    if unlike_values(stacks):
        result.data_array.attrs.pop("units", None)
    take_joined_mark(result.data_array.attrs, stacks)
    differing = [
        axis
        for axis in AXES_3D
        if any(
            not same_places(stack.data_array.coords[axis].values, first.data_array.coords[axis].values)
            for stack in stacks[1:]
        )
    ]
    return _with_record(
        result,
        {
            "operation": "combine_stacks",
            "sources": list(source_names or [stack.name for stack in stacks]),
            "axes_from_first": differing,
        },
    )


def remove_chunks(stack: ImageStack, indices: Sequence[int]) -> ImageStack:
    """A copy without the chosen chunks (one chunk left gives 3D data)."""
    _require_4d(stack)
    removed = sorted({int(index) for index in indices})
    for index in removed:
        stack._chunk_position(index)
    keep = [index for index in range(stack.n_chunks) if index not in removed]
    if not keep:
        raise ValueError("At least one chunk must remain.")
    result = extract_chunks(stack, keep)
    history = list(result.data_array.attrs.get(CHUNKS_METADATA_KEY, []))
    history[-1] = {
        "operation": "remove_chunks",
        "removed_chunks": removed,
        "removed_t_values": _t_values(stack, removed),
        **({"value_left": _t_values(stack, keep)[0]} if len(keep) == 1 else {}),
    }
    result.data_array.attrs[CHUNKS_METADATA_KEY] = history
    return result


def swap_z_and_t(stack: ImageStack) -> ImageStack:
    """Layers and chunks exchanged: layer k of chunk n becomes layer n of
    chunk k, with the axes (values, units, names) swapped too.

    A stack with one layer per chunk becomes an ordinary 3D stack along t.
    """
    _require_4d(stack)
    da = stack.data_array
    values = np.ascontiguousarray(np.swapaxes(np.asarray(da.data), 0, 1))
    t_coord = da.coords["t"]
    z_coord = da.coords["z"]
    coords = {
        "t": xr.DataArray(np.asarray(z_coord.values, dtype=np.float64).copy(), dims=("t",), attrs=dict(z_coord.attrs)),
        "z": xr.DataArray(np.asarray(t_coord.values, dtype=np.float64).copy(), dims=("z",), attrs=dict(t_coord.attrs)),
        "y": da.coords["y"].copy(deep=True),
        "x": da.coords["x"].copy(deep=True),
    }
    attrs = deepcopy(dict(da.attrs))
    forget_saved_drift(attrs)
    forget_layer_values(attrs, stack.n_images)
    # A mark on one layer was on that layer of every chunk, which is a chunk
    # now: no layer of the result holds its images.
    keep_every_layer_marks(attrs)
    data_array = xr.DataArray(
        values,
        dims=AXES_4D,
        coords=coords,
        attrs=attrs,
        name=da.name,
    )
    result = ImageStack.from_xarray(data_array, name=stack.name, source_path=stack.source_path)
    # Of one layer the result has no axis that tells which it was.
    left = {"value_left": float(z_coord.values[0])} if stack.n_images == 1 else {}
    return _with_record(result, {"operation": "swap_z_and_t", **left})


def reduce_chunks(
    stack: ImageStack,
    how: str = "mean",
    indices: Sequence[int] | None = None,
) -> ImageStack:
    """One 3D stack from the chunks: their ``"mean"`` or ``"sum"``,
    point by point, optionally of some chunks only. A chunk without a value
    (NaN) at a point is left out of the mean; there is no sum there. The mean
    of maps of angles is circular (see image_operations.angle_period), their
    sum plain numbers without a unit, as that of a region."""
    _require_4d(stack)
    key = str(how).strip().casefold()
    if key not in {"mean", "sum"}:
        raise ValueError("Combine chunks by 'mean' or 'sum'.")
    chosen = list(range(stack.n_chunks)) if indices is None else [int(i) for i in indices]
    if not chosen:
        raise ValueError("Choose at least one chunk.")
    for index in chosen:
        stack._chunk_position(index)
    data = np.asarray(stack.data)
    # float64, or complex128 for complex values (both parts summed).
    working = complex_data.working_dtype(data.dtype)
    period = angle_period(stack) if key == "mean" else None
    # Of angles the unit vectors are summed, as complex numbers.
    accumulator = np.zeros(data.shape[1:], dtype=working if period is None else np.complex128)
    counts = np.zeros(data.shape[1:], dtype=np.int64)
    no_value = complex_data.no_value(accumulator.dtype)
    positive = True
    for index in chosen:  # one chunk in memory at a time (on-demand data)
        values = np.asarray(data[index], dtype=working)
        finite = np.isfinite(values)
        if period is not None:
            positive = positive and not np.any(values[finite] < 0.0)
            values = np.exp(2j * np.pi / period * np.where(finite, values, 0.0))
        accumulator += np.where(finite, values, 0.0)
        counts += finite
    with np.errstate(invalid="ignore", divide="ignore"):
        if period is not None:
            mean = accumulator / np.maximum(counts, 1)
            result_values = mean_direction(mean.real, mean.imag, period, positive=positive)
        elif key == "mean":
            result_values = np.where(counts > 0, accumulator / np.maximum(counts, 1), no_value)
        else:
            # The sum of four chunks beside those of five looked like a value.
            result_values = np.where(counts == len(chosen), accumulator, no_value)
    dtype = np.float64 if complex_data.real_dtype(data.dtype) == np.float64 else np.float32
    if complex_data.is_complex(data):
        dtype = complex_data.complex_dtype(dtype)
    da = stack.data_array
    data_array = xr.DataArray(
        result_values.astype(dtype),
        dims=AXES_3D,
        coords={axis: da.coords[axis].copy(deep=True) for axis in AXES_3D},
        # (The drift corrections saved with 4D data are those of one chunk.)
        attrs=deepcopy(without_drift_of_others(dict(da.attrs), chosen)),
        name=da.name,
    )
    result = ImageStack.from_xarray(data_array, name=stack.name, source_path=stack.source_path)
    if key == "sum" and str(da.attrs.get("units", "")).strip().casefold() in ANGLE_UNITS:
        result.data_array.attrs["units"] = ""  # a sum of angles is no angle
        rename_quantity(result.data_array.attrs, "sum")
    return _with_record(
        result,
        {
            "operation": f"{key}_of_chunks",
            "chunks": chosen,
            "t_values": _t_values(stack, chosen),
        },
    )


def _region_mask(stack: ImageStack, mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != stack.shape2d:
        raise ValueError("The region does not match the image size.")
    if not np.any(mask):
        raise ValueError("The region contains no pixels.")
    return mask


def region_angle_period(stack: ImageStack, statistic: str, part=None) -> float | None:
    """The period of the angles a region's mean is taken of, as in the
    Z-profile: None for other values, a sum and an unwrapped phase."""
    if statistic != "mean":
        return None
    if part is not None and complex_data.is_complex(stack.data):
        return part.angle_period()
    return angle_period(stack)


def _region_value_attrs(stack: ImageStack, statistic: str, part=None) -> dict:
    """What the metadata of a region's means (or sums) say of the values: the
    unit, and what else an average of them needs to know, as the plane
    profile keeps it. A sum of angles is no angle, and has no unit."""
    if part is not None and complex_data.is_complex(stack.data):
        attrs = part.attrs(stack.data_array.attrs)
        kept = {"units": attrs["units"]} if attrs.get("units") else {}
        amount = True  # where its mean is an ordinary one
    else:
        attrs = stack.data_array.attrs
        kept = without_place(shared_value_attrs([stack])[0])
        amount = is_an_amount(stack)
    if str(kept.get("units", "")).strip().casefold() not in ANGLE_UNITS:
        return kept
    if region_angle_period(stack, statistic, part) is not None:
        return kept
    if statistic != "mean" or not amount:
        return {}
    record = attrs[complex_data.COMPLEX_METADATA_KEY]  # an unwrapped phase, …
    return {**kept, complex_data.COMPLEX_METADATA_KEY: {**record, "steps_before": 0}}


def _region_statistic(values: np.ndarray, statistic: str, period: float | None = None) -> np.ndarray:
    """Mean (or sum) over the last axis, the region's pixels, NaN pixels
    skipped; NaN where none has a value (a sum of none was 0). The same
    rule as the Z-profile (analysis.area_statistic)."""
    from pyathina.analysis import area_statistic

    return area_statistic(values, statistic, period=period)


def _region_by_chunk(
    stack: ImageStack,
    mask: np.ndarray,
    layer: int | None,
    statistic: str,
    part=None,
) -> np.ndarray:
    """The region's statistic for every chunk: (t, layers), or (t,) for one
    layer. One chunk is read at a time, so data read on demand stay out of
    memory. Complex values: of ``part`` (complex_data.ShownPart), taken
    from each chunk in turn."""
    mask = _region_mask(stack, mask)
    if layer is not None and not 0 <= int(layer) < stack.n_images:
        raise ValueError(f"Layer {layer} is outside 0..{stack.n_images - 1}.")
    data = np.asarray(stack.data)
    period = region_angle_period(stack, statistic, part)
    of_part = part is not None and complex_data.is_complex(data)
    rows, between, moved = [], None, []
    if of_part and part.unwrap:
        between = complex_data.TurnsBetweenImages(degrees=part.degrees)
    for t in range(stack.n_chunks):
        chunk = data[t] if layer is None else data[t, int(layer)]
        weights = complex_data.phase_weights(chunk) if between is not None else None
        if of_part:
            chunk = part.values(chunk)  # unwrapping needs whole images
        pixels = np.s_[:, mask] if layer is None else mask
        values = np.asarray(chunk[pixels], dtype=np.float64)
        rows.append(_region_statistic(values, statistic, period))
        if between is not None:
            between.add(*((chunk, weights) if layer is None else (chunk[np.newaxis], weights[np.newaxis])))
            # What one turn more of this image adds to its mean or sum.
            one_more = np.where(np.isnan(values), np.nan, between.turn * (weights[pixels] > 0))
            moved.append(_region_statistic(one_more, statistic))
    result = np.stack(rows)
    if between is not None:  # all on the turns of their neighbours, as complex_data.join_turns
        result += between.turns().reshape(result.shape) * np.stack(moved)
    return result


def t_profile(
    stack: ImageStack,
    mask: np.ndarray,
    layer: int,
    statistic: str = "mean",
    part=None,
) -> np.ndarray:
    """Mean (or sum) inside a region of one layer, for every chunk: the 4D
    counterpart of the z profile (values along t). Complex values: of
    ``part`` (complex_data.ShownPart)."""
    _require_4d(stack)
    return _region_by_chunk(stack, mask, int(layer), statistic, part)


def tz_map(
    stack: ImageStack,
    mask: np.ndarray,
    statistic: str = "mean",
    part=None,
) -> ImageStack:
    """Mean (or sum) inside a region for every layer and chunk, as one
    image: x is the layer axis z, y the chunk axis t. An axis that turns back
    (a field run up and down) counts the layers or chunks, and the record
    keeps its values. Complex values: of ``part`` (complex_data.ShownPart)."""
    _require_4d(stack)
    image = _region_by_chunk(stack, mask, None, statistic, part)  # (t, z)
    da = stack.data_array
    numbered = {}

    def axis_of_image(axis: str, dim: str, numbers: str) -> xr.DataArray:
        coord = da.coords[axis]
        values = np.asarray(coord.values, dtype=np.float64).copy()
        attrs = dict(coord.attrs)
        if not runs_one_way(values):
            numbered[f"{axis}_values"] = values.tolist()
            numbered[f"{axis}_units"] = str(attrs.get("units", ""))
            values = np.arange(values.size, dtype=np.float64)
            attrs = {"units": "index", "long_name": numbers}
        return xr.DataArray(values, dims=(dim,), attrs=attrs)

    y_coord, x_coord = axis_of_image("t", "y", "chunk"), axis_of_image("z", "x", "layer")
    data_array = xr.DataArray(
        image[np.newaxis],  # (as float32 a count more in a sum of millions was lost)
        dims=AXES_3D,
        coords={
            "z": xr.DataArray(np.array([0.0]), dims=("z",), attrs={"units": "index", "long_name": "layer"}),
            "y": y_coord,
            "x": x_coord,
        },
        attrs={
            **_region_value_attrs(stack, statistic, part),
            "signal_name": f"{statistic} in region",
            CHUNKS_METADATA_KEY: [
                {
                    "operation": "tz_map",
                    "statistic": str(statistic),
                    "pixel_count": int(np.count_nonzero(mask)),
                    "source": stack.name,
                    **period_record(region_angle_period(stack, statistic, part)),
                    **numbered,
                }
            ],
        },
        name=f"{statistic}",
    )
    return ImageStack.from_xarray(data_array, name=f"{stack.name}_tz", source_path=stack.source_path)
