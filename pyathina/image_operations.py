"""Metadata-preserving operations on :class:`~pyathina.models.ImageStack`.

Functions in this module operate on calibrated xarray-backed stacks and
return new stacks. GUI code is responsible for deciding whether a result
replaces its source or becomes a new experiment item.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import itertools
import json
import os
import re
from typing import Any
import warnings

import cv2
import numpy as np
import xarray as xr
from scipy import ndimage

from pyathina.experiment import (
    DRAWING_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
)
from pyathina.formatting import in_units, no_unit, pixels_and_share, same_unit, unit_inverted, unlike_units
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY
from pyathina import complex_data
from pyathina.console_lines import (
    command_of, may_wrap, operation_key, points_stay, step_moves_nothing, told_by_its_command,
)
from pyathina.models import (
    NO_DIRECTION,
    ImageStack,
    falls,
    is_flat,
    steps_differ,
    otsu_border,
    paired_by_values,
    physical_memory,
    recorded_ev_in,
    runs_one_way,
    without_strays,
)
from pyathina.resampling import nearest_fill, resample_with_gaps, spline_over_gaps
from pyathina.stxm import layers_apart


# The history of 4D data's chunks (pyathina.chunks).
CHUNKS_METADATA_KEY = "pyathina_chunks"
STACKED_DATA_METADATA_KEY = "StackedData"
LOADED_DATA_METADATA_KEY = "LoadedData"
IMAGE_OPERATIONS_METADATA_KEY = "pyathina_image_operations"
SCRIPT_OPERATION_METADATA_KEY = "pyathina_script_operation"  # its last step once more, when a script made it
LIST_OF_OPERATIONS_METADATA_KEY = "ListOfOperations"
LAYER_METADATA_KEYS = (
    STACKED_DATA_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    LOADED_DATA_METADATA_KEY,
)
XMCD_COMBINATION_PAIRS_METADATA_KEY = "XMCDCombinationPairs"  # which two images each XMC(L)D combination is of
PER_LAYER_METADATA_KEYS = (
    "alignment_shifts",
    "alignment_transforms",
    "alignment_models",
    "elmitec_image_metadata",
    "source_metadata",
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
)
# How a saved RGB composite was made; its "channels" say which map each layer holds.
COMPOSITE_METADATA_KEY = "pyathina_rgb_composite"
# The z axis that Rotate Axes had to count along x or y (rotate_axes).
COUNTED_Z_METADATA_KEY = "z_before_rotate_axes"
AXIS_PERMUTATIONS = (
    "XYZ",
    "XZY",
    "YXZ",
    "YZX",
    "ZXY",
    "ZYX",
)
FOV_ROTATION_METADATA_KEYS = frozenset({"fovrot", "fovrotation"})
# The energy per pixel of an image of the dispersive plane (XPS profiles), and
# what else an XPS profile reads of its image, in any capitals.
ENERGY_PER_PIXEL_METADATA_NAMES = (
    "Energy Per Pixel", "EPP", "energy_per_pixel", "energy per pixel",
)
START_VOLTAGE_NAMES = ("start voltage", "start_voltage", "stv", "stv(v)")
PHOTON_ENERGY_NAMES = ("photon energy", "photon_energy", "hv", "hν", "hnu")
WORK_FUNCTION_METADATA_NAMES = (
    "Work Function", "Wf", "WF", "work_function", "work function",
)
_ENERGIES_PER_PIXEL = frozenset(
    f"{name}{axis}".casefold() for name in ENERGY_PER_PIXEL_METADATA_NAMES for axis in ("", " x", " y")
)
_XPS_NUMBERS = _ENERGIES_PER_PIXEL | {
    name.casefold() for name in (*START_VOLTAGE_NAMES, *PHOTON_ENERGY_NAMES, *WORK_FUNCTION_METADATA_NAMES)
}


def number_is_missing(name: str, value: Any) -> bool:
    """Whether what is recorded under ``name`` is no number: nothing, NaN, or 0
    for what an XPS profile reads and cannot be 0. (A start voltage can.)"""
    if value is None:
        return True
    if isinstance(value, (str, bool)) or not isinstance(value, (int, float, np.number)):
        return False
    key = str(name).casefold()
    return bool(np.isnan(value)) or value == 0 and key in _XPS_NUMBERS and key not in START_VOLTAGE_NAMES


# How wide a pixel is on the detector, in heights of it, where that is not 1:
# {"value": 2.0} of an image binned 2 × 1. The energies of an XPS profile rise
# along a direction of the detector, which has another angle in such pixels.
PIXEL_SHAPE_METADATA_KEY = "Pixel width to height"
# Units that make a map's values angles. Rotating or resampling such a map
# interpolates no values, and binning takes the circular mean: an ordinary
# mean or interpolation mixes angles across the wrap (179° and -179°, or
# the axes 89° and -89° of an XMLD map, came out near 0°).
DEGREE_UNITS = frozenset({"deg", "degree", "degrees", "°"})
RADIAN_UNITS = frozenset({"rad", "radian", "radians"})
ANGLE_UNITS = DEGREE_UNITS | RADIAN_UNITS
# The map of an XMLD fit's K2: the light's angle with the largest (or the
# smallest) signal, or a phase when the fit's formula puts K2 elsewhere (the
# maps of athina until 1.33; pyathina.xmld_angle).
XMLD_K2_QUANTITIES = ("XMLD angle", "XMLD phase")


def parse_layer_selection(text: str, n_images: int) -> list[int]:
    """Parse comma-separated, zero-based layer indices and inclusive ranges."""
    value = str(text).strip()
    if not value:
        raise ValueError("Enter one or more layer numbers.")
    selected: list[int] = []
    seen: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            raise ValueError("Layer entries cannot be empty.")
        single = re.fullmatch(r"\d+", token)
        interval = re.fullmatch(r"(\d+)\s*-\s*(\d+)", token)
        if single:
            indices = [int(token)]
        elif interval:
            start = int(interval.group(1))
            stop = int(interval.group(2))
            if stop < start:
                raise ValueError(
                    f"Layer range '{token}' must run from low to high."
                )
            indices = list(range(start, stop + 1))
        else:
            raise ValueError(
                f"Invalid layer entry '{token}'. Use entries such as "
                "0,3,5-8."
            )
        for index in indices:
            if index < 0 or index >= int(n_images):
                raise ValueError(
                    f"Layer {index} is outside the available range "
                    f"0-{int(n_images) - 1}."
                )
            if index not in seen:
                selected.append(index)
                seen.add(index)
    return selected


def parse_remove_selection(
    text: str,
    *,
    current_index: int,
    n_images: int,
) -> list[int]:
    """Parse either a layer count or an explicit layer selection."""
    value = str(text).strip()
    if re.fullmatch(r"\d+", value):
        count = int(value)
        if count < 1:
            raise ValueError("The number of layers to remove must be positive.")
        stop = int(current_index) + count
        if stop > int(n_images):
            raise ValueError(
                f"Only {int(n_images) - int(current_index)} layer(s) remain "
                "from the current image."
            )
        return list(range(int(current_index), stop))
    return parse_layer_selection(value, n_images)


def average_layers(stack: ImageStack, empty: EmptyLayers | None = None) -> ImageStack:
    """:func:`average_stack` of the layers that have values, for every route of
    Average stack. ``empty`` keeps those left out, to tell of them."""
    return average_stack((empty or EmptyLayers()).left_out(stack))


def average_stack(stack: ImageStack, whole: ImageStack | None = None) -> ImageStack:
    """Average all z layers into one image while retaining source metadata;
    for a map of angles the circular mean (see angle_period). ``whole``: the
    stack these are some layers of, whose values say whether they are angles
    within one turn (a few of an unwrapped phase can look so)."""
    da = stack.data_array
    assert da is not None
    period = angle_period(stack if whole is None else whole)
    if period is not None:
        averaged = circular_block_mean(da.data, (stack.n_images, 1, 1), period)[0]
    else:
        # float64, or complex128 for complex values (both parts averaged).
        averaged = np.mean(
            np.asarray(da.data), axis=0, dtype=complex_data.working_dtype(da.dtype)
        )
    z_values = np.asarray(da.coords["z"].values, dtype=np.float64)
    z_value = float(np.mean(z_values)) if z_values.size else 0.0
    layers = list(range(stack.n_images))
    attrs = subset_layer_metadata(
        dict(da.attrs), layers, n_images=stack.n_images, source_name=stack.name
    )
    # What was recorded for every layer is averaged with them, as Binning
    # does: read as one value it was the first layer's (a start voltage).
    _aggregate_per_frame_metadata(attrs, original_size=stack.n_images, groups=[layers])
    start_without_drift(attrs)
    result = xr.DataArray(
        averaged[np.newaxis, :, :],
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                [z_value],
                dims=("z",),
                attrs=dict(da.coords["z"].attrs),
            ),
            "y": da.coords["y"].copy(deep=True),
            "x": da.coords["x"].copy(deep=True),
        },
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


def rgb_stack_to_grayscale(stack: ImageStack) -> ImageStack:
    """Convert a legacy three/four-layer RGB(A) stack to luminance."""
    if stack.n_images not in {3, 4}:
        raise ValueError(
            "RGB conversion requires a three-layer RGB or four-layer RGBA "
            "dataset. New color TIFF files are converted automatically."
        )
    da = stack.data_array
    assert da is not None
    rgb = np.asarray(da.data[:3], dtype=np.float64)
    luminance = np.tensordot(
        np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float64),
        rgb,
        axes=([0], [0]),
    )
    attrs = subset_layer_metadata(
        dict(da.attrs),
        list(range(stack.n_images)),
        n_images=stack.n_images,
        source_name=stack.name,
    )
    attrs.update(
        {
            "source_color_mode": "RGBA" if stack.n_images == 4 else "RGB",
            "color_conversion": "Rec. 709 luminance",
        }
    )
    result = xr.DataArray(
        luminance[np.newaxis, :, :],
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                [0.0],
                dims=("z",),
                attrs=dict(da.coords["z"].attrs),
            ),
            "y": da.coords["y"].copy(deep=True),
            "x": da.coords["x"].copy(deep=True),
        },
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


def _ratio_stack(stack: ImageStack, ratio: np.ndarray) -> ImageStack:
    """``stack`` divided by a reference. It has no unit: it stayed "A", and a
    map of angles divided by one was still taken for a map of angles (one of a
    significance, by its "quantity", for a significance)."""
    result = _stack_with_replaced_data(stack, ratio)
    result.data_array.attrs.update(long_name="normalised intensity", units="")
    result.data_array.attrs.pop("quantity", None)
    return result


def _without_unit(result: ImageStack, quantity: str) -> ImageStack:
    """``result``, whose values are not in the unit of its source any more, and
    not that quantity. A mask or the edges of a map of angles kept "rad":
    athina took circular means of them (Binning, Average, a wide line
    profile)."""
    result.data_array.attrs["units"] = ""
    rename_quantity(result.data_array.attrs, quantity)
    return result


def rename_quantity(attrs: dict[str, Any], quantity: str) -> None:
    """Values that had a name are ``quantity`` now: the color bar of a mask
    said "optical density", and one of a significance ("quantity") was taken
    for a significance."""
    if attrs.pop("quantity", None) or "long_name" in attrs:
        attrs["long_name"] = quantity


def lit_median(image: np.ndarray) -> float:
    """The median of the pixels with light: those above a tenth of the level
    that nine tenths of the pixels stay below. It is the median itself where
    no part of the image is dark, and that of the field of view where most of
    it is. NaN for an image without a positive value."""
    values = np.asarray(image)
    values = values[np.isfinite(values)]
    if not values.size:
        return float("nan")
    level = 0.1 * float(np.percentile(values, 90))
    return float(np.median(values[values >= level])) if level > 0 else float("nan")


def without_light(image: np.ndarray, percent: float, *, layer: int | None = None) -> np.ndarray:
    """Where ``image``, what a ratio is divided by, is below ``percent`` % of
    its :func:`lit_median`; nowhere for 0. An empty image and one of zeros
    have no such pixels: a ratio by them is empty anyway. ``layer``: which one
    of several it is, for the error."""
    percent = float(percent)
    if not 0.0 <= percent < 100.0:
        raise ValueError("Leave out: the limit is a share of the median light, from 0 to below 100 %.")
    if percent == 0.0 or not np.any(image[np.isfinite(image)]):
        return np.zeros(np.shape(image), dtype=bool)
    level = lit_median(image)
    if not level > 0:
        raise ValueError(
            f"Leave out: the image to divide {'' if layer is None else f'layer {layer} '}by has no light "
            "to compare with (its values are 0 or negative)."
        )
    with np.errstate(invalid="ignore"):
        return image < 0.01 * percent * level


def only_numbered_note(stacks: list[ImageStack]) -> str:
    """For the status line: that the layers of a stack made of these are only
    numbered though some of them had z values, as their z axes are not one."""
    for one in stacks:
        if not no_unit(one.axis_units("z")) and any(loses_z_values(one, other) for other in stacks):
            return f", its layers only numbered: the z axes are not all {one.axis_label('z')}"
    return ""


def pixels_apart(stack: ImageStack, other: ImageStack, names) -> str:
    """Where the axes of two images of as many pixels say that these have not
    one size, by more than a pixel over the whole image: "the pixels are of
    0.1 µm in w1 and of 0.2 µm in w2"; "" where they agree or do not tell."""
    for axis in ("x", "y"):
        units = [one.axis_units(axis) for one in (stack, other)]
        here, there = (np.asarray(one.data_array.coords[axis].values, dtype=np.float64) for one in (stack, other))
        converted = None if any(map(no_unit, units)) else in_units(there, units[1], units[0])
        if converted is None or not here.size == there.size > 1:
            continue
        size, other_size, given = (float(np.ptp(values)) / (here.size - 1) for values in (here, converted, there))
        if abs(other_size - size) * here.size > min(size, other_size):
            # With the digits that tell them apart: 0.1 and 0.1004 µm were "0.1 µm" twice.
            digits = next((n for n in range(3, 9) if f"{size:.{n}g}" != f"{other_size:.{n}g}"), 9)
            return (
                f"the pixels are of {size:.{digits}g} {units[0]} in {names[0]} "
                f"and of {given:.{digits}g} {units[1]} in {names[1]}"
            )
    return ""


def values_apart(stack: ImageStack, other: ImageStack, names) -> str:
    """That two signals put together are in different units: "the values are in
    nA in w1 and in pA in w2, and are not converted"; "" where they are not."""
    units = unlike_units(str(one.data_array.attrs.get("units") or "").strip() for one in (stack, other))
    return f"the values are in {units[0]} in {names[0]} and in {units[1]} in {names[1]}, and are not converted" if units else ""


def by_number_note(stack: ImageStack, other: ImageStack, names, *, layers: bool = True, values: bool = False) -> str:
    """A sentence for the status line where two datasets are put together
    pixel by pixel (and with ``layers`` layer by layer) and their axes say
    something else, or (``values``, for a ratio of two signals) their units.
    No refusal: a formula may be meant for other energies, and
    the image of a camera's own pattern divides any other."""
    found = [pixels_apart(stack, other, names), layers_apart(stack, other, names) if layers else ""]
    found.append(values_apart(stack, other, names) if values else "")
    told = "; ".join(filter(None, found))
    return f" Note: {told}." if told else ""


def normalize_stack_by_image(
    stack: ImageStack,
    reference: ImageStack,
    *,
    leave_out: float = 0.0,
    left_out: list[int] | None = None,
) -> ImageStack:
    """Divide every stack layer by a single reference image. ``leave_out``:
    no value where the reference is below so many % of its median light
    (:func:`without_light`); ``left_out`` takes how many pixels that are."""
    if reference.n_images != 1:
        raise ValueError("Image normalization requires a single-image reference.")
    if stack.shape2d != reference.shape2d:
        raise ValueError(
            "Image normalization reference must have the same X/Y shape "
            "as the source stack."
        )
    # float64, or complex128 when either is complex (complex division).
    dtype = complex_data.working_dtype(np.result_type(stack.data.dtype, reference.data.dtype))
    source = np.asarray(stack.data, dtype=dtype)
    denominator = np.asarray(reference.along(stack).data[0], dtype=dtype)
    result = np.full(source.shape, complex_data.no_value(dtype), dtype=dtype)
    np.divide(
        source,
        denominator[np.newaxis, :, :],
        out=result,
        where=denominator[np.newaxis, :, :] != 0.0,
    )
    if leave_out:
        dark = without_light(np.abs(denominator) if np.iscomplexobj(denominator) else denominator, leave_out)
        result[:, dark] = complex_data.no_value(dtype)
        if left_out is not None:
            left_out.append(int(np.count_nonzero(dark)))
    return _ratio_stack(stack, result)


DARK_FLAT = 0.05  # of its median light


def dark_flat_note(reference: ImageStack, name: str) -> str:
    """For the status line: where an image to divide by is negative or almost
    zero, as beside a round field of view once a dark image was subtracted,
    the result takes any value. "" where it is not, nor where it has no
    negative pixel: a dark corner in the light of the image is no noise."""
    values = np.asarray(reference.data)
    if np.iscomplexobj(values):
        return ""
    values = values[np.isfinite(values)]
    if not values.size or values.mean() <= 0:
        return ""
    if not (values < 0).any():
        return ""
    dark = int(np.count_nonzero((values < max(0.0, DARK_FLAT * lit_median(values))) & (values != 0)))
    return f"; {name} is almost 0 or negative in {pixels_and_share(dark, values.size)}: the result is noise there"


def normalize_stack_by_line(
    stack: ImageStack,
    values: np.ndarray,
) -> ImageStack:
    """Divide each stack layer by one scalar from a line/profile."""
    line = np.asarray(values, dtype=np.float64).reshape(-1)
    if line.size != stack.n_images:
        raise ValueError(
            "Line normalization requires exactly one value per stack layer."
        )
    dtype = complex_data.working_dtype(stack.data.dtype)
    source = np.asarray(stack.data, dtype=dtype)
    result = np.full(source.shape, complex_data.no_value(dtype), dtype=dtype)
    denominator = line[:, np.newaxis, np.newaxis]
    np.divide(source, denominator, out=result, where=denominator != 0.0)
    return _ratio_stack(stack, result)


def parse_reference_layers(
    text: str,
    n_images: int,
) -> int | tuple[int, int] | None:
    """Read Igor athina's normalisation prompt: empty means layer by layer,
    ``N`` one layer, ``N1-N2`` the average of an inclusive range (0-based)."""
    value = str(text).strip()
    if not value:
        return None
    single = re.fullmatch(r"\d+", value)
    interval = re.fullmatch(r"(\d+)\s*-\s*(\d+)", value)
    if single:
        layer = int(value)
        if layer >= n_images:
            raise ValueError(
                f"Layer {layer} does not exist: the reference has "
                f"{n_images} layer(s), numbered from 0."
            )
        return layer
    if interval:
        start, stop = int(interval.group(1)), int(interval.group(2))
        if stop < start:
            raise ValueError(f"Layer range '{value}' must run from low to high.")
        if stop >= n_images:
            raise ValueError(
                f"Layer {stop} does not exist: the reference has "
                f"{n_images} layer(s), numbered from 0."
            )
        return (start, stop)
    raise ValueError(
        f"Invalid entry '{value}'. Leave it empty, or enter N or N1-N2."
    )


def normalize_stack_by_stack(
    stack: ImageStack,
    reference: ImageStack,
    *,
    layers: int | tuple[int, int] | None = None,
    empty: EmptyLayers | None = None,
) -> ImageStack:
    """Divide a stack by another stack (Igor athina "Stack with stack").

    ``layers`` None divides layer by layer, so both stacks need the same
    number of layers; an int divides every layer by that reference layer; a
    ``(first, last)`` pair by the average of those reference layers, as
    :func:`average_layers` takes it (``empty``: told those left out). Pixels
    where the divisor is zero become NaN.
    """
    if stack.shape2d != reference.shape2d:
        raise ValueError(
            "The reference stack must have the same X/Y shape as the "
            f"source: {reference.shape2d} instead of {stack.shape2d}."
        )
    # float64, or complex128 when either is complex (complex division).
    dtype = complex_data.working_dtype(np.result_type(stack.data.dtype, reference.data.dtype))
    source = np.asarray(stack.data, dtype=dtype)
    divisor_stack = np.asarray(reference.along(stack, layers=layers is None).data, dtype=dtype)
    if layers is None:
        if reference.n_images != stack.n_images:
            raise ValueError(
                "Layer-by-layer normalisation needs the same number of "
                f"layers: the source has {stack.n_images}, the reference "
                f"{reference.n_images}. Enter a reference layer or range "
                "instead."
            )
        denominator = divisor_stack
    elif isinstance(layers, tuple):
        first, last = (int(value) for value in layers)
        if not 0 <= first <= last < reference.n_images:
            raise ValueError(
                f"Reference layers {first}-{last} are outside 0-"
                f"{reference.n_images - 1}."
            )
        wanted = list(range(first, last + 1))
        if empty is not None:
            empty.seen(reference, wanted)
        chosen = select_stack_layers(reference, wanted, source_name=reference.name)
        denominator = np.asarray(average_layers(chosen).along(stack).data, dtype=dtype)
    else:
        layer = int(layers)
        if not 0 <= layer < reference.n_images:
            raise ValueError(
                f"Reference layer {layer} is outside 0-"
                f"{reference.n_images - 1}."
            )
        denominator = divisor_stack[layer][np.newaxis, :, :]
    denominator = np.broadcast_to(denominator, source.shape)
    result = np.full(source.shape, complex_data.no_value(dtype), dtype=dtype)
    np.divide(source, denominator, out=result, where=denominator != 0.0)
    return _ratio_stack(stack, result)


HISTOGRAM_CENTRE_BINS = 256


def _gaussian_with_offset(x, y0, amplitude, x0, width):
    """Igor's ``gauss`` fit function: y0 + A·exp(-((x - x0)/width)²)."""
    return y0 + amplitude * np.exp(-(((x - x0) / width) ** 2))


def _range_without_strays(values: np.ndarray, low: float, high: float, bins: int) -> tuple[float, float]:
    """``low`` and ``high``, the ends of a histogram of ``values``, or closer
    ones where its bins are too wide to show the peak: one saturated pixel
    makes one bin of an image wider than all its noise. That is so when the
    middle half of the values (of those that differ, when more than half are
    the same) lies within half a bin. Three times its width is kept at both
    sides then, which is all of the noise. Of those that differ, the farthest
    can all be strays, up to one in a hundred pixels: without them the ends are
    the one value where no others are left."""
    first, last = (float(end) for end in np.percentile(values, [25, 75]))
    middles = [(first, last)]
    if is_flat(first, last):
        others = values[(values < first) | (values > last)]
        near = others[:0]
        if others.size > values.size // 100:
            kept = others.size - values.size // 100
            near = others[np.argpartition(np.abs(others - first), kept - 1)[:kept]]
        middles = [
            (min(first, *np.percentile(some, [25, 75])), max(last, *np.percentile(some, [25, 75])))
            if some.size else (first, last)
            for some in (others, near)
        ]
    for first, last in middles:
        wide = last - first
        if wide <= 0.5 * (high - low) / bins:
            return max(low, float(first - 3.0 * wide)), min(high, float(last + 3.0 * wide))
    return low, high


def gaussian_histogram_centre(
    image: np.ndarray,
    *,
    bins: int = HISTOGRAM_CENTRE_BINS,
) -> tuple[float, bool]:
    """Centre of a Gaussian fitted to an image's histogram.

    As Igor athina: ``ImageHistogram`` (256 bins from the minimum to the
    maximum, but not to a stray pixel so far away that all the others lie in
    one or two of them) and a ``CurveFit gauss``. Returns ``(centre,
    fitted)``; ``fitted`` is False when the fit fails and the centre is the
    fullest bin instead.
    """
    from scipy.optimize import curve_fit

    values = np.asarray(image, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("The image has no finite values.")
    low, high = float(values.min()), float(values.max())
    if is_flat(low, high):
        return low, False
    counts, edges = np.histogram(values, bins=int(bins), range=(low, high))
    if 4 * int(counts.max()) >= values.size:  # else half the values fill more than two bins
        closer = _range_without_strays(values, low, high, int(bins))
        if is_flat(*closer):
            return closer[0], True
        if closer != (low, high):
            low, high = closer
            counts, edges = np.histogram(values, bins=int(bins), range=closer)
    centres = 0.5 * (edges[:-1] + edges[1:])
    peak = int(np.argmax(counts))
    fallback = float(centres[peak])
    weights = counts.astype(np.float64)
    total = float(weights.sum())
    mean = float(np.sum(weights * centres) / total)
    spread = float(np.sqrt(np.sum(weights * (centres - mean) ** 2) / total))
    width = max(spread * np.sqrt(2.0), float(edges[1] - edges[0]))
    guess = (
        float(counts.min()),
        float(counts.max() - counts.min()) or 1.0,
        fallback,
        width,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coefficients, _ = curve_fit(
                _gaussian_with_offset,
                centres,
                weights,
                p0=guess,
                maxfev=5000,
            )
    except (RuntimeError, ValueError, TypeError):
        return fallback, False
    centre = float(coefficients[2])
    if not np.isfinite(centre) or not low <= centre <= high:
        return fallback, False
    return centre, True


def histogram_has_two_peaks(image: np.ndarray, *, bins: int = HISTOGRAM_CENTRE_BINS) -> bool:
    """Whether the histogram of ``image`` has two peaks, as that of two kinds
    of domains: two Gaussians of one width fit it at least five times better
    than one, with a dip between them. :func:`gaussian_histogram_centre`
    finds the higher one."""
    from scipy.optimize import curve_fit

    values = np.asarray(image, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 100:
        return False
    low, high = np.percentile(values, [0.05, 99.95])  # not over a stray pixel
    if is_flat(low, high):
        return False
    counts, edges = np.histogram(values, bins=int(bins), range=(low, high))
    centres = 0.5 * (edges[:-1] + edges[1:])
    spread = float(values.std() if values.std() < high - low else 0.25 * (high - low))

    def one(x, height, middle, width):
        return height * np.exp(-(((x - middle) / width) ** 2))

    def two(x, first, second, middle, apart, width):
        return one(x, first, middle - apart, width) + one(x, second, middle + apart, width)

    def misfit(function, start):
        found, _ = curve_fit(function, centres, counts, p0=start, maxfev=2000)
        return found, float(((function(centres, *found) - counts) ** 2 / np.maximum(counts, 1)).sum())

    middle, height = float(np.median(values)), float(counts.max())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _found, single = misfit(one, (height, middle, 1.4 * spread))
        except (RuntimeError, ValueError):
            return False
        for apart in (0.5 * spread, spread, 1.5 * spread):
            for first, second in ((height, 0.5 * height), (0.5 * height, height)):
                try:
                    found, double = misfit(two, (first, second, middle, apart, 0.7 * spread))
                except (RuntimeError, ValueError):
                    continue
                heights = np.array([two(place, *found) for place in (found[2] - found[3], found[2] + found[3])])
                between = two(np.linspace(found[2] - found[3], found[2] + found[3], 51), *found).min()
                if single > 5.0 * double and heights.min() > 0.03 * heights.max() and between < 0.9 * heights.min():
                    return True
    return False


def centre_stack_histograms(
    stack: ImageStack,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[ImageStack, list[float], list[int]]:
    """Subtract from each layer the centre of a Gaussian fitted to its
    histogram (Igor athina "Center image histogram"); useful to make XMCD
    and XMLD images symmetric about zero.

    Returns the result, the shift subtracted from each layer, and the
    layers whose fit failed (shifted by their fullest histogram bin). A
    layer without finite values has no histogram: it stays as it is (shift
    0) and counts as unfitted. ``progress(done, total)`` is told before each
    layer and may raise to cancel.
    """
    source = np.asarray(stack.data, dtype=np.float64)
    shifts: list[float] = []
    unfitted: list[int] = []
    result = np.empty_like(source)
    for index, image in enumerate(source):
        if progress is not None:
            progress(index, len(source))
        if not np.isfinite(image).any():
            shifts.append(0.0)
            unfitted.append(index)
            result[index] = image
            continue
        centre, fitted = gaussian_histogram_centre(image)
        shifts.append(centre)
        if not fitted:
            unfitted.append(index)
        result[index] = image - centre
    return _stack_with_replaced_data(stack, result), shifts, unfitted


def append_operation_name(
    attrs: dict[str, Any],
    operation: str,
) -> dict[str, Any]:
    """Return copied attributes with one operation appended to the history."""
    result = deepcopy(attrs)
    history = result.get(LIST_OF_OPERATIONS_METADATA_KEY, [])
    if isinstance(history, str):
        history = [history]
    elif not isinstance(history, (list, tuple)):
        history = []
    result[LIST_OF_OPERATIONS_METADATA_KEY] = [
        *(str(entry) for entry in history),
        str(operation),
    ]
    return result


def reverse_stack(
    stack: ImageStack,
    *,
    source_name: str,
) -> ImageStack:
    """Reverse z-layer order and corresponding per-layer metadata."""
    return select_stack_layers(
        stack,
        list(range(stack.n_images - 1, -1, -1)),
        source_name=source_name,
    )


def rotate_axes(
    stack: ImageStack,
    permutation: str,
) -> ImageStack:
    """Assign original axes to new X, Y, Z axes in the requested order. A z
    axis that turns back (a field run up and down) can be no axis of an image
    (models.runs_one_way): the layers are counted along the new x or y, and
    the metadata keeps its values (COUNTED_Z_METADATA_KEY)."""
    order = str(permutation).strip().upper()
    if order not in AXIS_PERMUTATIONS:
        raise ValueError(
            "Axis order must be one of " + ", ".join(AXIS_PERMUTATIONS) + "."
        )
    source_for_output = {
        output_axis: source_axis
        for output_axis, source_axis in zip(("x", "y", "z"), order.lower())
    }
    da = stack.data_array
    assert da is not None
    source_dims = tuple(
        source_for_output[output_axis]
        for output_axis in ("z", "y", "x")
    )
    data = np.asarray(da.transpose(*source_dims).data)
    attrs = deepcopy(dict(da.attrs))
    coords = {}
    for output_axis, source_axis in source_for_output.items():
        values = np.asarray(da.coords[source_axis].values, dtype=np.float64)
        axis_attrs = dict(da.coords[source_axis].attrs)
        if output_axis != "z" and source_axis == "z" and not runs_one_way(values):
            attrs[COUNTED_Z_METADATA_KEY] = {**axis_attrs, "values": values.tolist()}
            values = np.arange(values.size, dtype=np.float64)
            axis_attrs = {"units": "index", "long_name": "layer"}
        coords[output_axis] = xr.DataArray(values, dims=(output_axis,), attrs=axis_attrs)
    if source_for_output["z"] != "z":
        for key in LAYER_METADATA_KEYS:
            attrs.pop(key, None)
        forget_saved_drift(attrs)
        forget_layer_values(attrs, stack.n_images)
    if any(source != output for output, source in source_for_output.items()):
        # Drift measured along the old axes (a drift along y stayed saved
        # as dy after x and y were swapped).
        forget_saved_drift(attrs)
        attrs = energy_per_pixel_to_new_pixels(
            attrs, axes=(source_for_output["x"], source_for_output["y"])
        )
    result = xr.DataArray(
        data,
        dims=("z", "y", "x"),
        coords=coords,
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


def fov_rotation_from_metadata(stack: ImageStack) -> float:
    """Return the one FoV rotation value of the images of ``stack`` (of 4D
    data, of the chunk it is): of their metadata, or kept in its history."""
    from pyathina.image_frame import image_fov_rotations, images_of  # it imports this module

    finite = image_fov_rotations(stack)
    if not finite:
        raise ValueError(
            "No FoVRot or FOV Rotation value was found in the dataset "
            "metadata."
        )
    known = [image.fov_rotation is not None for image in images_of(stack)]
    if any(known) and not all(known):
        raise ValueError("The FoV rotation is not known of every image of the stack.")
    reference = finite[0]
    if not np.allclose(finite, reference, rtol=0.0, atol=1e-6):
        raise ValueError(
            "The stack contains different FoV rotation values. Split it "
            "into datasets with a common rotation before applying this "
            "operation."
        )
    return reference


def _units(stack: ImageStack) -> str:
    return str(stack.data_array.attrs.get("units", "") or "").strip().casefold()


def is_angle_map(stack: ImageStack) -> bool:
    """Whether a dataset's values are angles: its units are degrees or
    radians (an XMLD angle map's are degrees). Not complex values, nor their
    real part, imaginary part or magnitude, whatever units they carry."""
    if _units(stack) not in ANGLE_UNITS or complex_data.is_complex(stack):
        return False
    record = stack.data_array.attrs.get(complex_data.COMPLEX_METADATA_KEY)
    part = record.get("part") if isinstance(record, dict) else None
    return part in (None, "phase") or not is_an_amount(stack)


def is_xmld_k2_map(stack: ImageStack) -> bool:
    """Whether a dataset is the K2 map of an XMLD fit, an angle or a phase:
    the fit's record (kept by the maps made from it) or its quantity says
    so. θ and θ + 180° are the same either way."""
    return bool(_k2_quantity(stack))


def _k2_quantity(stack: ImageStack) -> str:
    """"XMLD angle" or "XMLD phase" for :func:`is_xmld_k2_map`, else ""."""
    attrs = stack.data_array.attrs
    history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    if isinstance(history, dict):
        history = [history]
    fitted = [
        entry.get("output_quantity")
        for entry in (history if isinstance(history, (list, tuple)) else ())
        if isinstance(entry, dict) and entry.get("operation") == "xmld_map_fit"
    ]
    names = map(str, (stack.data_array.name, attrs.get("quantity"), *fitted))
    return next((name for name in names if name in XMLD_K2_QUANTITIES), "")


def shared_value_attrs(stacks: Sequence[ImageStack]) -> tuple[dict[str, Any], str]:
    """(attrs, why not): what a dataset joined from ``stacks`` says of its
    values: their unit, the quantity that makes the angles of XMLD fits
    axes, and the mark of maps of directions. Only when they share it, else the mean of some layers would be a
    mean of degrees and radians, or of axes and directions; ``why not`` is
    for the user, "" when none has a unit."""
    units = [str(stack.data_array.attrs.get("units", "") or "").strip() for stack in stacks]
    named = ", ".join(dict.fromkeys(filter(None, units)))
    if not named:
        return {}, ""
    if not all(units):
        return {}, f"only some of its images have one ({named})"
    if not all(same_unit(unit, units[0]) for unit in units):
        return {}, f"its images are in {named}"
    if units[0].casefold() in ANGLE_UNITS:
        amounts = [is_an_amount(stack) for stack in stacks]
        if any(amounts) and any(angle_period(stack) is not None for stack in stacks):
            return {}, "it mixes an unwrapped phase with angles within one turn"  # one mean cannot suit both
        if all(amounts):  # still none after they are joined: their mean is an ordinary one
            record = stacks[0].data_array.attrs[complex_data.COMPLEX_METADATA_KEY]
            return {"units": units[0], complex_data.COMPLEX_METADATA_KEY: {**record, "steps_before": 0}}, ""
    if not is_angle_map(stacks[0]):
        return {"units": units[0]}, ""
    from pyathina.xmld_angle import k2_period

    # A phase that goes round once in 360° is no axis: it hands on its unit
    # only, as other directions do (its fit's record, which says so, stays).
    quantities = [_k2_quantity(stack) if k2_period(stack) == 180 else "" for stack in stacks]
    if not any(quantities):
        from pyathina.direction_maps import DIRECTION_MAP_KEY, joined_mark

        mark = joined_mark(stacks)
        return {"units": units[0], **({} if mark is None else {DIRECTION_MAP_KEY: mark})}, ""
    if not all(quantities):
        return {}, "it mixes XMLD angles (axes) with other angles (directions)"
    # Angles and phases are axes all, but lie differently on the image.
    return {"units": units[0], "quantity": quantities[0] if len(set(quantities)) == 1 else XMLD_K2_QUANTITIES[1]}, ""


def unlike_values(stacks: Sequence[ImageStack]) -> str:
    """Why a dataset joined from ``stacks`` cannot keep the unit of the first,
    for the user: that of another is not the same. "" when it can, as when
    others have none (their numbers are taken as they are)."""
    named = [stack for stack in stacks if str(stack.data_array.attrs.get("units", "") or "").strip()]
    return shared_value_attrs(named)[1] if named and named[0] is stacks[0] else ""


def _shared_turn(stacks: Sequence[ImageStack]) -> tuple[float, float] | None:
    """(start, period) of the turn that maps of angles must be brought to
    before they are joined; None when they fit together, or when one is not
    written from -180 to 180 or from 0 to 360 (a phase that goes on, perhaps)."""
    periods = [angle_period(stack) for stack in stacks]
    if None in periods or not np.allclose(periods, periods[0]):
        return None
    lows, highs = zip(*(finite_ends(stack.data) for stack in stacks))
    lows, highs = ([one for one in ends if not np.isnan(one)] for ends in (lows, highs))
    period, slack = periods[0], 1e-6 * periods[0]
    if not lows or max(highs) - min(lows) <= period + slack:
        return None
    if any(high > (period if low >= 0.0 else 0.5 * period) + slack or low < -0.5 * period - slack
           for low, high in zip(lows, highs)):
        return None
    return (0.0 if lows[0] >= 0.0 else -0.5 * period), period


def finite_ends(values) -> tuple[float, float]:
    """The lowest and the highest of the values that are numbers, NaN without
    one. (An infinite pixel has none: of a phase that goes on beyond one turn
    it made a map of angles.)"""
    values = np.asarray(values)
    low, high = (float(end.reduce(values, axis=None)) if values.size else np.nan for end in (np.fmin, np.fmax))
    if np.isinf(low) or np.isinf(high):
        return finite_ends(values[np.isfinite(values)])
    return low, high


def on_one_turn(stacks: Sequence[ImageStack]) -> list[ImageStack]:
    """``stacks`` as they go into one dataset. A map of angles from -180 to 180
    beside one from 0 to 360 spans more than one turn: together they were no map
    of directions any more (see :func:`angle_period`), and 179° and -179°
    averaged to 0°. They all get the range of the first: 359° becomes -1°."""
    turn = _shared_turn(stacks)
    if turn is None:
        return list(stacks)
    start, period = turn
    slack, turned = 1e-6 * period, []
    for stack in stacks:
        values = np.asarray(stack.data)
        if values.dtype.kind != "f":
            values = values.astype(np.float64)
        outside = np.isfinite(values) & ((values < start - slack) | (values > start + period + slack))
        if outside.any():
            values = np.array(values)
            values[outside] -= period * np.floor((values[outside] - start) / period)
            stack = _stack_with_replaced_data(stack, values)
        turned.append(stack)
    return turned


def one_turn_note(stacks: Sequence[ImageStack]) -> str:
    """What :func:`on_one_turn` does to them, for the status line, or ""."""
    turn = _shared_turn(stacks)
    if turn is None:
        return ""
    ends = (turn[0], turn[0] + turn[1])
    if _units(stacks[0]) in DEGREE_UNITS:
        return f", all angles from {ends[0]:g} to {ends[1]:g}°"
    return ", all angles from " + " to ".join(f"{end / np.pi:g}π".replace("0π", "0").replace("1π", "π") for end in ends)


def angle_period(stack: ImageStack) -> float | None:
    """The period of a map of angles in its own units: half a turn for an
    XMLD angle map (θ and θ + 180° are one axis), a whole turn for other
    angles (directions); None when the values are not angles."""
    units = _units(stack)
    if complex_data.is_complex(stack) or is_an_amount(stack):
        return None
    if units in DEGREE_UNITS:
        turn = 360.0
    elif units in RADIAN_UNITS:
        turn = 2.0 * np.pi
    else:
        return None
    if is_xmld_k2_map(stack):
        from pyathina.xmld_angle import k2_period

        # Half a turn, but for a formula that adds K2 to 2x and not to x.
        turn *= k2_period(stack) / 360.0
    return turn if _within_one_turn(stack, turn) else None


def is_an_amount(stack: ImageStack) -> bool:
    """Whether these values are the real part, the imaginary part, the
    magnitude or the unwrapped phase of complex values, made by Extract or
    shown in the window of complex data (complex_data.part_stack). They are
    amounts and no directions, an unwrapped phase also while it stays within
    one turn (a step of 5.6 rad between 0.3 and 5.9 rad): its means are
    ordinary ones, or the two levels would average to 6.2 rad. Not after a
    line of the console or a script that may have wrapped them again since:
    3.1 and -3.1 rad would average to 0."""
    record = stack.data_array.attrs.get(complex_data.COMPLEX_METADATA_KEY)
    amount = (
        isinstance(record, dict)
        and record.get("operation") == "extract"
        and record.get("part") in complex_data.COMPONENTS
        and (record["part"] != "phase" or bool(record.get("unwrapped")))
    )
    if not amount:
        return False
    history = stack.data_array.attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    steps = [step for step in history if isinstance(step, Mapping)] if isinstance(history, (list, tuple)) else []
    names = [operation_key(step) for step in steps]
    before = record.get("steps_before")
    if before is None:
        if "extract_complex_part" not in names:
            return True
        before = len(names) - names[::-1].index("extract_complex_part")
    for step in steps[int(before):]:  # those after the part was taken
        if operation_key(step) != "console":
            if not step_moves_nothing(step):
                return False
        elif not told_by_its_command(step) and may_wrap(command_of(step)):
            return False
    return True


def _within_one_turn(stack: ImageStack, period: float) -> bool:
    """Whether the values span no more than one period, wherever it starts
    (−180…180, 0…360, or such a map with 30° added). An unwrapped phase goes
    on beyond one turn: it is no direction any more, and its means are
    ordinary ones (Binning, Average stack and the filters folded a ramp of
    several turns back into a sawtooth). Looked up once for the same
    values."""
    data = stack.data
    key = (id(data), tuple(np.shape(data)), float(period))
    cached = getattr(stack, "_one_turn", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    values = np.asarray(data)
    if values.size == 0 or np.iscomplexobj(values):
        within = True
    else:
        low, high = finite_ends(values)
        within = not high - low > period * (1.0 + 1e-6)  # π in single precision is above π
    try:
        stack._one_turn = (key, within)
    except AttributeError:  # a stack that takes no notes
        pass
    return within


def angles_wrap(stack: ImageStack) -> bool:
    """Whether numbers interpolated between the pixels of a map of angles can
    be wrong: two neighbours are more than half a period apart, as 179° and
    -179° are, with 0° between them. The phase of a thin object (within
    ±0.5 rad) has no such pixels, and an unwrapped phase no period."""
    period = angle_period(stack)
    if period is None:
        return False
    data = np.asarray(stack.data)
    for index in np.ndindex(data.shape[:-2]):  # one layer at a time in memory
        low = data[index].astype(np.float64)
        low[np.isinf(low)] = np.nan
        high = low
        for axis in (0, 1):  # each pixel and the next ones: squares of 2 x 2
            if low.shape[axis] > 1:
                low, high = np.moveaxis(low, axis, 0), np.moveaxis(high, axis, 0)
                low, high = np.fmin(low[1:], low[:-1]), np.fmax(high[1:], high[:-1])
                low, high = np.moveaxis(low, 0, axis), np.moveaxis(high, 0, axis)
        if np.nanmax(high - low, initial=0.0) > period / 2.0:
            return True
    return False


def circular_mean_record(stack: ImageStack) -> dict:
    """What the record of an average of ``stack`` says when its values are
    angles: that the mean is circular, over which period."""
    return period_record(angle_period(stack))


def period_record(period: float | None) -> dict:
    """The same, of a mean over ``period`` (None: an ordinary one)."""
    return {} if period is None else {"mean": "circular", "angle_period": period}


def period_text(stack: ImageStack) -> str:
    """A map of angles' period as text ("180°", "2π rad"); "" for other
    data."""
    period = angle_period(stack)
    if period is None:
        return ""
    if _units(stack) in DEGREE_UNITS:
        return f"{period:g}°"
    return f"{period / np.pi:g}π rad".replace("1π", "π")


# The mark of a dataset joined from maps whose pixels hold the number of
# something, and the records of such maps: of a particle (Particle analysis),
# a kind of domain or a domain (Segment), an overlap class (RGB composite).
JOINED_NUMBERS_KEY = "pyathina_joined_numbers"
NUMBERED_MAP_KEYS = (
    "pyathina_particle_analysis", "DomainSegmentation", "pyathina_overlap_classes", JOINED_NUMBERS_KEY,
)
CLUSTER_MAP = "Cluster labels"  # the output of Spectral PCA whose pixels hold the number of a cluster


def is_numbered_map(stack: ImageStack) -> bool:
    """Whether the pixels hold numbers of things, no amounts: a value between
    those of two neighbours belongs to neither, or to another thing (between
    0, background, and 2, a positive domain, lies 1, a negative one)."""
    attrs, values = stack.data_array.attrs, np.asarray(stack.data)
    if attrs.get("output") != CLUSTER_MAP and not any(isinstance(attrs.get(key), dict) for key in NUMBERED_MAP_KEYS):
        return False
    # (Smoothed since, say, it holds amounts.)
    return values.dtype.kind in "iu" or bool(np.all(np.isnan(values) | (values == np.rint(values))))


def interpolation_for(stack: ImageStack, interpolation: str = "linear") -> str:
    """The interpolation a rotation or resampling of ``stack`` uses: for a
    map of angles, or of numbered things, the nearest pixel, so that every
    value is one of the map's own (whatever the angles' period), else
    ``interpolation``."""
    return "nearest" if is_angle_map(stack) or is_numbered_map(stack) else str(interpolation)


def moved_by_nearest_pixels(stack: ImageStack) -> bool:
    """Whether a shift by parts of a pixel (drift, a warp) copies the nearest
    pixels: a map of angles that wrap, or of numbered things."""
    return angles_wrap(stack) or is_numbered_map(stack)


def nearest_pixels_note(stack: ImageStack) -> str:
    """Why a rotation or resampling took the nearest pixels, for the status
    bar: "" when it interpolated."""
    if is_angle_map(stack):
        return "a map of angles: nearest pixels"
    return "a map of numbers: nearest pixels" if is_numbered_map(stack) else ""


def circular_block_mean(
    values: np.ndarray, factors: tuple[int, ...], period: float, *, positive: bool | None = None
) -> np.ndarray:
    """The circular mean of the angles of each block of ``values``
    (``factors`` along each axis; the array is a whole number of blocks).
    A block's angles become unit vectors at 360°·θ/period, are added, and
    its mean is the sum's direction scaled back: 179° and -179° average to
    180°. A block with a value that is not finite is NaN, as an ordinary
    mean; so is one whose angles cancel exactly (no mean angle). Results
    fall in (-period/2, period/2], or in [0, period) when every value is
    (``positive``: whether all are of which ``values`` are a part)."""
    values = np.asarray(values, dtype=np.float64)
    shape = []
    for size, factor in zip(values.shape, factors):
        shape += [size // factor, factor]
    axes = tuple(range(1, 2 * values.ndim, 2))
    k = 2.0 * np.pi / float(period)
    c = np.cos(k * values).reshape(shape).mean(axis=axes)
    s = np.sin(k * values).reshape(shape).mean(axis=axes)
    if positive is None:
        positive = not np.any(values[np.isfinite(values)] < 0.0)
    return mean_direction(c, s, period, positive=positive)


def mean_direction(c: np.ndarray, s: np.ndarray, period: float, *, positive: bool) -> np.ndarray:
    """The angle of averaged unit vectors (``c``, ``s``) at 360°·θ/period:
    NaN where they cancel; in (-period/2, period/2], or, ``positive``, in [0,
    period) (see :func:`circular_block_mean`)."""
    k = 2.0 * np.pi / float(period)
    mean = np.arctan2(s, c) / k
    mean = np.where(mean <= -period / 2.0, mean + period, mean)
    mean = np.where(np.hypot(c, s) < NO_DIRECTION, np.nan, mean)
    if positive:
        mean = np.mod(mean, period)
        # np.mod(-1e-15, 360) is 360.0 in floating point: that is 0.
        mean = np.where(mean >= period, mean - period, mean)
    return mean


def rotate_image_from_metadata(
    stack: ImageStack,
    *,
    interpolation: str = "linear",
) -> tuple[ImageStack, float]:
    """The camera's image turned to the lab: its vertical axis flipped, then
    turned by the FoVRot of its metadata, counter-clockwise as seen; the
    pixel size stays. The camera did the same to the lab's view, so doing it
    again undoes it. Returns the stack and -FoVRot, the turn counted
    clockwise (as the records keep it)."""
    fov_rotation = fov_rotation_from_metadata(stack)
    applied_rotation = -float(fov_rotation)
    rotated = rotate_stack(
        stack,
        float(fov_rotation),
        flip_y=True,
        interpolation=interpolation,
    )
    return rotated, applied_rotation


def fitted_directions(stack: ImageStack) -> tuple[bool, float] | None:
    """(anticlockwise, offset) along which the light's angles of an XMLD fit's
    map lie on its image (xmld_angle.value_directions), or the directions of a
    map of directions (direction_maps); None for other data."""
    from pyathina.direction_maps import directions_on_image, is_direction_map
    from pyathina.xmld_angle import k2_meaning, value_directions

    if is_direction_map(stack):
        return directions_on_image(stack)
    return value_directions(stack) if k2_meaning(stack) == "angle" else None


def _turn_color_wheels(
    attrs: dict[str, Any], angle: float, flip_y: bool, flip_x: bool, shown: tuple[bool, float] | None = None,
    *, whole: bool = False,
) -> None:
    """A color wheel that shows how the map's angles lie on the image turns
    with it: one of lab angles on the camera's image (athina 1.25 to 1.33 drew
    them, mirrored), which in the lab is an ordinary one, and one at the
    rotation that an XMLD fit's angles have on the image before the turn
    (``shown``: fitted_directions), or 90° from it. The others show the map's
    values as they are, and stay. ``whole``: of a map of directions, where only
    the rotation itself is right, and where any wheel turns along when the
    history does not say which is."""
    records = attrs.get(DRAWING_METADATA_KEY)
    for record in records if isinstance(records, (list, tuple)) else ():
        if not isinstance(record, dict) or record.get("kind") != "colorwheel":
            continue
        mirrored, turn = record.get("frame") == "camera", float(record.get("rotation", 0.0))
        if mirrored:
            turn += float(record.get("fov_rotation", 0.0))
        else:
            period = 360.0 if whole else 90.0
            if shown is None:
                apart = 0.0 if whole else 45.0
            else:
                apart = (turn - shown[1]) % period if shown[0] else 45.0
            if min(apart, period - apart) > 0.0051:
                continue
        # A value φ lies along turn + φ, or turn - φ on a mirrored wheel; a
        # flip makes one the other.
        if flip_y:
            mirrored, turn = not mirrored, -turn
        if flip_x:
            mirrored, turn = not mirrored, 180.0 - turn
        turn = round(180.0 - (180.0 - turn - angle) % 360.0, 9) + 0.0
        if mirrored:
            record["frame"], record["rotation"], record["fov_rotation"] = "camera", 0.0, turn
        else:
            if float(record.get("last", 0.0)) - float(record.get("first", 0.0)) == 180.0:  # of axes
                turn = 90.0 - (90.0 - turn) % 180.0
            record["frame"], record["rotation"] = "image", turn
            record.pop("fov_rotation", None)


def _rotation_grid(
    stack: ImageStack, angle: float
) -> tuple[np.ndarray, float, float, tuple[int, int]]:
    """How :func:`rotate_stack` turns: its sampling matrix (from the rows and
    columns of the result to those of the image), the steps of x and y, and
    the (rows, columns) of the result."""
    x_step = _linear_axis_step(stack.x_coords, "x")
    y_step = _linear_axis_step(stack.y_coords, "y")
    ny, nx = stack.shape2d
    # One row or column has no step of its own: its pixels are as high as
    # wide (1 beside 0.05 µm left one pixel of 36 after a quarter turn).
    if ny == 1 < nx:
        y_step = abs(x_step)
    elif nx == 1 < ny:
        x_step = abs(y_step)
    x_spacing = abs(x_step)
    y_spacing = abs(y_step)
    # The sampling matrix maps output (row, column) to source positions:
    # a positive angle here turns the picture clockwise with row 0 at the
    # top, so counter-clockwise rotation uses -angle. With one axis running
    # backwards the windows show the rows and columns mirrored, and what
    # turns one way in the array turns the other way there.
    radians = np.deg2rad(-angle if x_step * y_step > 0.0 else angle)
    cosine = float(np.cos(radians))
    sine = float(np.sin(radians))
    # Quarter turns exactly: cos and sin of 90 degrees are 6e-17 off.
    if abs(sine) < 1e-12:
        cosine, sine = float(np.sign(cosine)), 0.0
    elif abs(cosine) < 1e-12:
        cosine, sine = 0.0, float(np.sign(sine))
    # An axis in pixels (or without a unit) is taken by its numbers. Not one
    # that counts layers or chunks beside µm: 40 columns became 3 rows.
    units = [
        unit for unit in map(stack.axis_units, "xy")
        if unit.strip().casefold() == "index" or not same_unit(unit, "px")
    ]
    if sine and len(units) == 2 and not same_unit(*units):
        # The lengths along x and y are mixed: a quarter turn of a band map
        # gave 8 columns of 201, with its energies on the axis in deg.
        raise ValueError(
            f"x is in {units[0]} and y in {units[1]}: an image with such axes can only be "
            "flipped or turned by 180°. Rotate Axes exchanges x and y; for other angles give "
            "both one unit first, with Change Scaling."
        )
    if cosine and sine and ny != nx and 1 in (ny, nx):
        raise ValueError(
            "An image of one row or one column can only be turned by 90°, 180° or 270°: "
            "by another angle no pixel would be left."
        )

    if sine and not cosine and min(ny, nx) > 1:
        # Of coordinates with few digits (single precision, three decimals in
        # a file) the step is known to their rounding at both ends, which the
        # points between show (a few of them not all of it: 3, not 2). Two
        # steps no further apart are one: a quarter turn moves whole pixels.
        rounding = max(_off_even_axis(stack.x_coords), _off_even_axis(stack.y_coords))
        if abs(x_spacing - y_spacing) <= 3.0 * rounding * (1.0 / (nx - 1) + 1.0 / (ny - 1)):
            y_spacing = x_spacing

    source_width = max(0, nx - 1) * x_spacing
    source_height = max(0, ny - 1) * y_spacing
    output_width = (
        abs(cosine) * source_width + abs(sine) * source_height
    )
    output_height = (
        abs(sine) * source_width + abs(cosine) * source_height
    )
    # The steps of the result from its first pixel to its last.
    columns, rows = output_width / x_spacing, output_height / y_spacing
    matrix = np.array(
        [
            [cosine, -sine * x_spacing / y_spacing],
            [sine * y_spacing / x_spacing, cosine],
        ],
        dtype=np.float64,
    )
    if not (cosine and sine):
        # A quarter turn takes pixels to pixels. The steps of x and y are
        # known to the rounding of their coordinates only (as in
        # _linear_axis_step): of two alike, one was longer in the tenth digit
        # (stage positions, single precision), the result got one more row or
        # column, and each of its pixels was the mean of two.
        whole = np.rint((columns, rows))
        # (Only a fiftieth of the larger step was whole pixels of the smaller.)
        rounding = 3.0 * max(_off_even_axis(axis) if axis.size > 1 else 0.0 for axis in (stack.x_coords, stack.y_coords))
        near_x, near_y = (
            max(0.02 * min(x_spacing, y_spacing), rounding * (1.0 + count / max(1, size - 1)))
            for count, size in ((columns, nx), (rows, ny))
        )
        if abs(columns - whole[0]) <= min(0.02, near_x / x_spacing):
            columns = float(whole[0])
            if sine and columns:
                matrix[0, 1] = -sine * (ny - 1) / columns
        if abs(rows - whole[1]) <= min(0.02, near_y / y_spacing):
            rows = float(whole[1])
            if sine and rows:
                matrix[1, 0] = sine * (nx - 1) / rows
        # So near to whole steps, one more would put the first and the last just
        # outside the image, where they have no value.
        rows, columns = (np.floor(count) if abs(count - np.rint(count)) <= 0.02 else count for count in (rows, columns))
    # Of an image narrower than one step of the result, that is its middle: two
    # columns, one to each side, both lay outside it and had no value.
    rows, columns = (0.0 if count < 1.0 - 1e-6 else count for count in (rows, columns))
    shape = (int(np.ceil(rows - 1e-12)) + 1, int(np.ceil(columns - 1e-12)) + 1)
    return matrix, x_step, y_step, shape


def rotated_shape(stack: ImageStack, angle: float) -> tuple[int, int]:
    """The (rows, columns) of what :func:`rotate_stack` makes: billions where
    x and y have very different steps, which the result keeps."""
    return _rotation_grid(stack, float(angle))[-1]


def rotate_stack(
    stack: ImageStack,
    angle: float,
    *,
    flip_y: bool = False,
    flip_x: bool = False,
    interpolation: str = "linear",
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Rotate every layer by ``angle`` degrees counter-clockwise as displayed.
    ``progress(done, total)`` is told before each and may raise to cancel.

    Displayed means row 0 at the top, as in the image windows (Igor's
    ``ImageRotate/A=(-angle)`` on an image shown with ``NewImage``), or at
    the bottom when the y axis runs backwards, and the same for x. With
    ``flip_y`` the rows are reversed first (Igor athina's "Flip y-axis"),
    with ``flip_x`` the columns.
    The result grows to hold the whole rotated image; pixels outside the
    source are NaN. Physical pixel spacing and the image centre are kept.
    Complex values: their real and imaginary parts are rotated (never the
    magnitude and phase, as the phase wraps around). A map of angles (units
    degrees or radians) takes the nearest pixel whatever ``interpolation``
    says: interpolated angles are wrong across the wrap.
    """
    if complex_data.is_complex(stack):
        return complex_data.by_parts(
            lambda part: rotate_stack(
                part, angle, flip_y=flip_y, flip_x=flip_x, interpolation=interpolation
            ),
            stack,
        )
    method = str(interpolation).strip().casefold()
    if method not in RESAMPLING_ORDERS:
        raise ValueError(
            "Interpolation method must be nearest, linear, or cubic."
        )
    method = interpolation_for(stack, method)
    angle = float(angle)
    if not np.isfinite(angle):
        raise ValueError("The rotation angle must be a finite number.")

    da = stack.data_array
    assert da is not None
    x_values = np.asarray(da.coords["x"].values, dtype=np.float64)
    y_values = np.asarray(da.coords["y"].values, dtype=np.float64)
    matrix, x_step, y_step, (output_ny, output_nx) = _rotation_grid(stack, angle)
    x_spacing = abs(x_step)
    y_spacing = abs(y_step)
    ny, nx = stack.shape2d
    # As Resample: one that does not fit would freeze the computer, and
    # unsaved work with it.
    size, memory = 8.0 * stack.n_images * output_ny * output_nx, physical_memory()
    if memory is not None and size > memory / 2:
        raise ValueError(
            f"The result would have {output_nx:,} x {output_ny:,} pixels and take "
            f"{size / 2**30:.3g} GB; this computer has {memory / 2**30:.3g} GB. Its x and y "
            f"pixels have different sizes ({x_spacing:.3g} and {y_spacing:.3g}): make them "
            "alike first, with Resample or Change Scaling."
        )

    source_center = np.array(
        [(ny - 1) / 2.0, (nx - 1) / 2.0],
        dtype=np.float64,
    )
    output_center = np.array(
        [(output_ny - 1) / 2.0, (output_nx - 1) / 2.0],
        dtype=np.float64,
    )
    offset = source_center - matrix @ output_center
    order = RESAMPLING_ORDERS[method]
    source = np.asarray(stack.data, dtype=np.float64)
    if flip_y:
        source = np.flip(source, axis=1)
    if flip_x:
        source = np.flip(source, axis=2)

    # Where each output pixel comes from. Positions up to a millionth of a
    # pixel beyond the first or last pixel centre still count as the image:
    # rounding put the border of a quarter turn just outside, and it came
    # out NaN.
    outside = _outside_source(matrix, offset, (ny, nx), (output_ny, output_nx))

    def turned(values: np.ndarray, spline_order: int, _is_mask: bool) -> np.ndarray:
        # "mirror" is the spline's own boundary rule: inside the image a
        # cubic spline gives what it gave with mode="constant", and the
        # positions within the tolerance beyond the border have a value.
        return ndimage.affine_transform(
            values,
            matrix=matrix,
            offset=offset,
            output_shape=(output_ny, output_nx),
            order=spline_order,
            mode="mirror",
            prefilter=spline_order > 1,
        )

    rotated = np.empty((source.shape[0], output_ny, output_nx), dtype=np.float64)
    for index, image in enumerate(source):
        if progress is not None:
            progress(index, len(source))
        layer = rotated[index]
        if np.isfinite(image).all():
            # Straight into the result, without a copy of the layer.
            ndimage.affine_transform(
                image,
                matrix=matrix,
                offset=offset,
                output_shape=(output_ny, output_nx),
                output=layer,
                order=order,
                mode="mirror",
                prefilter=order > 1,
            )
        else:
            # Pixels without a value stay a local gap (a cubic spline
            # spread one NaN over the whole image).
            layer[...] = resample_with_gaps(image, turned, order)
        layer[outside] = np.nan

    x_center = float((x_values[0] + x_values[-1]) / 2.0)
    y_center = float((y_values[0] + y_values[-1]) / 2.0)
    output_x = x_center + (
        np.arange(output_nx, dtype=np.float64)
        - (output_nx - 1) / 2.0
    ) * x_step
    output_y = y_center + (
        np.arange(output_ny, dtype=np.float64)
        - (output_ny - 1) / 2.0
    ) * y_step
    result = xr.DataArray(
        rotated,
        dims=("z", "y", "x"),
        coords={
            "z": da.coords["z"].copy(deep=True),
            "y": xr.DataArray(
                output_y,
                dims=("y",),
                attrs=dict(da.coords["y"].attrs),
            ),
            "x": xr.DataArray(
                output_x,
                dims=("x",),
                attrs=dict(da.coords["x"].attrs),
            ),
        },
        attrs=deepcopy(dict(da.attrs)),
        name=da.name,
    )
    if float(angle) % 360.0 or flip_y or flip_x:
        # Drift measured on the old rows and columns (as rotate_axes): kept
        # unturned, Apply saved on the partner stack doubled the drift.
        forget_saved_drift(result.attrs)
        result.attrs = _energy_per_pixel_turned(result.attrs, matrix, x_spacing / y_spacing)
    from pyathina.direction_maps import is_direction_map

    _turn_color_wheels(
        result.attrs, angle, flip_y, flip_x, fitted_directions(stack), whole=is_direction_map(stack)
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


def _outside_source(
    matrix: np.ndarray,
    offset: np.ndarray,
    source_shape: tuple[int, int],
    output_shape: tuple[int, int],
) -> np.ndarray:
    """The output pixels of an affine transform (``matrix``, ``offset``,
    as ``ndimage.affine_transform`` takes them) whose source position lies
    outside the image: beyond the first or last pixel centre by more than
    a millionth of a pixel (rounding put the border of a quarter turn just
    outside). Computed in blocks of about a million output pixels: the
    positions of every output pixel at once took four arrays of the
    output's size."""
    ny, nx = source_shape
    output_ny, output_nx = output_shape
    tolerance = 1e-6
    outside = np.empty((output_ny, output_nx), dtype=bool)
    out_cols = np.arange(output_nx, dtype=np.float64)[None, :]
    block = max(1, (1 << 20) // max(1, output_nx))
    for first in range(0, output_ny, block):
        out_rows = np.arange(
            first, min(first + block, output_ny), dtype=np.float64
        )[:, None]
        source_rows = matrix[0, 0] * out_rows + matrix[0, 1] * out_cols + offset[0]
        source_cols = matrix[1, 0] * out_rows + matrix[1, 1] * out_cols + offset[1]
        outside[first:first + out_rows.shape[0]] = (
            (source_rows < -tolerance)
            | (source_rows > ny - 1 + tolerance)
            | (source_cols < -tolerance)
            | (source_cols > nx - 1 + tolerance)
        )
    return outside


def _linear_axis_step(values: np.ndarray, axis: str) -> float:
    """The step of an evenly spaced axis: every point within a fiftieth of a
    step of its place, as single-precision coordinates are not exact. The
    step may be as small as the axis's units make it (nanometres in m)."""
    if values.size <= 1:
        return 1.0
    step = float((values[-1] - values[0]) / (values.size - 1))
    if np.isfinite(step) and step != 0.0 and _off_even_axis(values) <= 0.02 * abs(step):
        return step
    raise ValueError(f"The {axis} axis must have finite, evenly spaced coordinates.")


def _off_even_axis(values: np.ndarray) -> float:
    """How far the points of an axis lie from evenly spaced ones between its
    first and its last, at most."""
    step = float((values[-1] - values[0]) / (values.size - 1))
    return float(np.max(np.abs(values - (values[0] + step * np.arange(values.size)))))


def _names_fov_rotation(key: Any) -> bool:
    return re.sub(r"[^a-z0-9]", "", str(key).casefold()) in FOV_ROTATION_METADATA_KEYS


def _find_fov_rotation_values(value: Any) -> list[float]:
    if isinstance(value, Mapping):
        # Not a color wheel's own FoVRot, drawn on the image (or on the
        # stack a fit's map keeps the metadata of): that is no metadata.
        value = {key: entry for key, entry in value.items() if key != DRAWING_METADATA_KEY}
        direct = []
        for key, entry in value.items():
            if _names_fov_rotation(key):
                direct.extend(_metadata_numbers(entry))
        if direct:
            return direct
        nested = []
        for entry in value.values():
            nested.extend(_find_fov_rotation_values(entry))
        return nested
    if isinstance(value, (list, tuple)):
        nested = []
        for entry in value:
            nested.extend(_find_fov_rotation_values(entry))
        return nested
    return []


def _metadata_numbers(value: Any) -> list[float]:
    if isinstance(value, Mapping):
        if "value" in value:
            return _metadata_numbers(value["value"])
        return []
    if isinstance(value, np.ndarray):
        return _metadata_numbers(value.tolist())
    if isinstance(value, (list, tuple)):
        values = []
        for entry in value:
            values.extend(_metadata_numbers(entry))
        return values
    if isinstance(value, (int, float, np.number)) and not isinstance(
        value,
        (bool, np.bool_),
    ):
        return [float(value)]
    if isinstance(value, str):
        try:
            return [float(value.strip())]
        except ValueError:
            return []
    return []


# Annotations made in image space; they mean nothing on a Fourier
# transform, so fft_magnitude_stack leaves them out.
_IMAGE_SPACE_METADATA_KEYS = (
    "pyathina_measurements",
    "pyathina_scale_bar",
    "pyathina_color_wheel",
    "pyathina_drawing",
    "pyathina_saved_drift_corrections",
    "pyathina_particle_analysis",
    "alignment_shifts",
    "alignment_transforms",
    "alignment_models",
)


def signed_axis_step(values) -> float:
    """The mean step of an axis with its sign (negative for coordinates
    that run downward); 1 for an axis without a usable step."""
    return _mean_step(values) or 1.0


def _mean_step(values) -> float:
    """The same, 0 for an axis without one (but for rounding: 0 to 0.7 and back)."""
    steps = np.diff(np.asarray(values, dtype=np.float64))
    steps = steps[np.isfinite(steps)]
    if not steps.size or abs(step := float(np.mean(steps))) <= 1e-9 * np.mean(np.abs(steps)):
        return 0.0
    return step


def only_counts(values) -> bool:
    """Whether an axis has no mean step (images taken one after the other at
    one energy, or a field that ends where it began): what repeats along it has
    a period in pixels, and none in the unit of the axis."""
    return np.size(values) > 1 and not _mean_step(values)


def frequency_axis(values, size: int) -> np.ndarray:
    """The spatial frequencies of an image axis for a transform shifted
    with ``np.fft.fftshift`` (zero in the centre), in 1/(the axis units).
    Along an axis whose coordinates run downward the frequencies run
    downward too: the transform is then shown as the image is, not
    mirrored."""
    return np.fft.fftshift(np.fft.fftfreq(int(size), d=signed_axis_step(values)))


def frequency_units(values, units: str, axis: str) -> str:
    """The unit of the frequencies of ``frequency_axis``: 1/(the axis
    units), Å for an axis in 1/Å. An axis without units is per pixel only when its step is 1;
    a scaled one (Igor's SetScale with no unit) is per its own unit. One
    without a mean step (:func:`only_counts`) is per pixel, whatever its unit."""
    units = str(units or "").strip()
    if units and not only_counts(values):
        return unit_inverted(units) or f"1/{units}"
    if np.isclose(abs(signed_axis_step(values)), 1.0, rtol=1e-9, atol=0.0):
        return "1/px"
    return f"1/({axis} unit)"


def _frequency_coordinate(coord: xr.DataArray, axis: str, size: int) -> xr.DataArray:
    """Spatial frequencies of an image axis, zero in the centre (as
    ``np.fft.fftshift``), in 1/(the axis units)."""
    return xr.DataArray(
        frequency_axis(coord.values, size),
        dims=(axis,),
        attrs={
            "units": frequency_units(coord.values, coord.attrs.get("units", ""), axis),
            "long_name": f"k{axis}",
        },
    )


def fft_magnitude_stack(
    stack: ImageStack,
    *,
    source_name: str,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """The magnitude of the 2D Fourier transform of every layer.

    As Igor athina's FFT (``FFT/OUT=3`` of the image made complex): the
    full transform, ``|F|`` unnormalised, zero frequency in the centre of
    the image (``np.fft.fftshift``). The x and y axes become spatial
    frequencies kx and ky in 1/(their units); the layers stay as they are.
    Values that are not finite count as the layer's mean; a layer without a
    value has none afterwards either.
    ``progress(done, total)`` is told before each layer and may raise to cancel.
    """
    data = np.asarray(stack.data)
    if data.ndim != 3:
        raise ValueError("FFT needs an image or a stack of images.")
    nz, ny, nx = data.shape
    part_dtype = complex_data.real_dtype(data.dtype)
    dtype = np.float64 if part_dtype == np.float64 else np.float32
    magnitude = np.empty((nz, ny, nx), dtype=dtype)
    # Complex values are transformed as they are (complex128).
    working = complex_data.working_dtype(data.dtype)
    for index in range(nz):  # one layer at a time: bounded memory
        if progress is not None:
            progress(index, nz)
        layer = np.asarray(data[index], dtype=working)
        finite = np.isfinite(layer)
        if not finite.any():  # as zeros it was averaged with the others
            magnitude[index] = np.nan
            continue
        if not finite.all():
            layer = np.where(finite, layer, layer[finite].mean())
        magnitude[index] = np.abs(np.fft.fftshift(np.fft.fft2(layer)))

    da = stack.data_array
    assert da is not None
    attrs = deepcopy(dict(da.attrs))
    for key in _IMAGE_SPACE_METADATA_KEYS:
        attrs.pop(key, None)
    attrs["signal_name"] = "FFT magnitude"
    rename_quantity(attrs, "FFT magnitude")
    if _units(stack) in ANGLE_UNITS:  # (of complex values, too)
        attrs["units"] = ""  # sums of angles are no angles (_without_unit)
    attrs["fft"] = {
        "source": str(source_name),
        "output": "magnitude |F|, unnormalised",
        "zero_frequency": "centre (index n // 2 of each axis)",
    }
    result = xr.DataArray(
        magnitude,
        dims=("z", "y", "x"),
        coords={
            "z": da.coords["z"].copy(deep=True),
            "y": _frequency_coordinate(da.coords["y"], "y", ny),
            "x": _frequency_coordinate(da.coords["x"], "x", nx),
        },
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=f"{source_name}_fft",
        source_path=stack.source_path,
    )


def energy_per_pixel_to_new_pixels(
    attrs: dict[str, Any], x: float = 1.0, y: float = 1.0, *, axes: tuple[str, str] = ("x", "y")
) -> dict[str, Any]:
    """The metadata ``attrs`` with the energy per pixel of pixels ``x`` times
    as wide and ``y`` times as high, the ones along ``axes`` being the new x and
    y. (An XPS profile of an image binned 2 × 2 had its lines half as far
    apart.) The number says no direction: where x and y differ it is kept along
    each, as "EPP x" and "EPP y". And with the shape of the pixels
    (PIXEL_SHAPE_METADATA_KEY), for an energy per pixel that is not recorded."""
    factors = {"x": float(x), "y": float(y)}
    if axes == ("x", "y") and factors == {"x": 1.0, "y": 1.0}:
        return attrs
    result = _energies_of_new_pixels(attrs, x, y, axes)
    result.pop(PIXEL_SHAPE_METADATA_KEY, None)
    before = _pixel_shape_of(attrs)

    def changed(shape: Any) -> Any:
        if isinstance(shape, (list, tuple)):  # of every layer
            return [changed(one) for one in shape]
        if shape is None:
            return None
        return (1.0 / shape if axes == ("y", "x") else shape) * factors[axes[0]] / factors[axes[1]]

    if set(axes) == {"x", "y"}:
        shape = changed(before["value"])
        if not _pixel_shape_is(shape, 1.0, 1e-9):
            result[PIXEL_SHAPE_METADATA_KEY] = {**before, "value": shape}
    return result


def _pixel_shape_of(attrs: Mapping) -> dict:
    """What PIXEL_SHAPE_METADATA_KEY says. Athina until 1.81.7 did not note it:
    then by the energies per pixel along x and along y of an image it binned."""
    return attrs.get(PIXEL_SHAPE_METADATA_KEY) or {"value": _shape_by_energies(attrs) or 1.0}


def _shape_by_energies(attrs: Any) -> Any:
    """Of every layer where the energies are, None where there are none."""
    if not isinstance(attrs, dict):
        return None
    recorded = _recorded_values(attrs)
    for name in ENERGY_PER_PIXEL_METADATA_NAMES:
        x, y = (recorded.get((f"{name} {axis}",), {}).get("value") for axis in "xy")
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                shape = np.asarray(x, dtype=np.float64) / np.asarray(y, dtype=np.float64)
        except (TypeError, ValueError):  # no numbers
            continue
        layers = [float(value) if np.isfinite(value) and value > 0.0 else None for value in shape.ravel()]
        if any(layers):
            return layers if shape.ndim else layers[0]
    below = (one for value in attrs.values() for one in (value if isinstance(value, list) else [value]))
    return next(filter(None, map(_shape_by_energies, below)), None)


def _pixel_shape_is(shape: Any, wanted: float, tolerance: float) -> bool:
    """Whether a pixel shape, or that of every layer, is ``wanted``; 1 where
    it is not known."""
    if isinstance(shape, (list, tuple)):
        return all(_pixel_shape_is(one, wanted, tolerance) for one in shape)
    return math.isclose(1.0 if shape is None else shape, wanted, rel_tol=tolerance)


def _energy_per_pixel_turned(attrs: dict[str, Any], matrix: np.ndarray, x_to_y: float) -> dict[str, Any]:
    """The metadata ``attrs`` of an image that :func:`rotate_stack` turned with
    the sampling ``matrix``, its pixels being ``x_to_y`` times as wide as high
    in the units of its axes, which they keep."""
    cosine, rows_a_column, columns_a_row = matrix[0, 0], abs(matrix[0, 1]), abs(matrix[1, 0])
    if not cosine:  # a quarter turn
        return energy_per_pixel_to_new_pixels(attrs, columns_a_row, rows_a_column, axes=("y", "x"))
    # (Kept for pixels that are almost square, 50 µm on 200 and on 201 of them:
    # it is off by less than their sides differ.)
    if not rows_a_column or _pixel_shape_is(_pixel_shape_of(attrs)["value"], x_to_y, 0.01):
        return attrs
    # Turned by other angles, pixels that are square in µm and not on the
    # detector (or the other way round) have no energy along x and along y.
    return _without_energy_per_pixel(attrs)


def _without_energy_per_pixel(attrs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _without_energy_per_pixel(value) if isinstance(value, dict)
        else [_without_energy_per_pixel(one) if isinstance(one, dict) else one for one in value]
        if isinstance(value, list) else value
        for key, value in attrs.items()
        if str(key).casefold() not in _ENERGIES_PER_PIXEL and key != PIXEL_SHAPE_METADATA_KEY
    }


def _has_energy_per_pixel(attrs: Any) -> bool:
    if isinstance(attrs, list):
        return any(map(_has_energy_per_pixel, attrs))
    return isinstance(attrs, dict) and any(
        str(key).casefold() in _ENERGIES_PER_PIXEL or _has_energy_per_pixel(value) for key, value in attrs.items()
    )


def turned_note(before: ImageStack, after: ImageStack) -> str:
    """What the status bar says of an image that :func:`rotate_stack` turned."""
    notes = [nearest_pixels_note(before)]
    if _has_energy_per_pixel(before.data_array.attrs) and not _has_energy_per_pixel(after.data_array.attrs):
        notes.append("its energy per pixel is not kept: its pixels are not square")
    return "; ".join(filter(None, notes))


def _energies_of_new_pixels(attrs: dict[str, Any], x: float, y: float, axes: tuple[str, str]) -> dict[str, Any]:
    factors = {"x": float(x), "y": float(y)}
    names = {name.casefold() for name in ENERGY_PER_PIXEL_METADATA_NAMES}

    def scaled(value: Any, factor: float) -> Any:
        # As it is read: a number, {"value": 0.0056, "units": …}, one for
        # every layer, a number and its unit.
        if factor == 1.0 or isinstance(value, bool):
            return value
        if isinstance(value, dict):
            return {
                key: scaled(entry, factor)
                if str(key).casefold() in {"value", "data", "per_frame"} else entry
                for key, entry in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [scaled(entry, factor) for entry in value]
        if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
            return value * factor
        try:
            return float(value) * factor
        except (TypeError, ValueError):
            return value

    result: dict[str, Any] = {}
    for key, value in attrs.items():
        name, _space, axis = str(key).rpartition(" ")
        if str(key).casefold() in names:
            if x == y:
                result[key] = scaled(value, factors["x"])
            else:
                for new_axis, source_axis in zip("xy", axes):
                    result[f"{key} {new_axis}"] = scaled(value, factors[source_axis])
        elif axis in factors and name.casefold() in names:
            if axis in axes:
                result[f"{name} {'xy'[axes.index(axis)]}"] = scaled(value, factors[axis])
        elif str(key).startswith("pyathina"):
            result[key] = value  # what athina noted of its own steps
        elif isinstance(value, dict):
            result[key] = _energies_of_new_pixels(value, x, y, axes)
        elif isinstance(value, list):
            result[key] = [
                _energies_of_new_pixels(entry, x, y, axes) if isinstance(entry, dict) else entry
                for entry in value
            ]
        else:
            result[key] = value
    return result


def bin_stack(
    stack: ImageStack,
    factors: tuple[int, int, int],
    *,
    source_name: str,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Bin a stack by integer ``(z, y, x)`` factors: the mean of each bin;
    for a map of angles the circular mean (see angle_period). What is left
    over goes from the end with the highest coordinate, also where an axis is
    stored from high to low: the same places of two datasets that are paired
    by their axes (ImageStack.along); of layers that are paired by number
    (models.paired_by_values) from the stored end. Of binding energies the
    lowest goes, which is the highest kinetic one. ``progress(done, total)``
    is told before each binned layer and may raise to cancel."""
    from pyathina.energy_calibration import energy_axis_kind

    z_factor, y_factor, x_factor = _validated_axis_values(
        factors,
        stack.data.shape,
        label="Binning factor",
    )
    data = np.asarray(stack.data)
    nz, ny, nx = data.shape
    trimmed = (
        nz - nz % z_factor,
        ny - ny % y_factor,
        nx - nx % x_factor,
    )
    da = stack.data_array
    assert da is not None
    # The first layer, row and column that are kept. Layers that are paired by
    # number (a stack turned with Flip stack to match another, whose layers
    # only have numbers) go from the stored end, as those of the other one.
    from_high = {axis: falls(da.coords[axis].values) for axis in ("z", "y", "x")}
    z = da.coords["z"].values
    from_high["z"] = paired_by_values(z, stack.axis_units("z")) and (
        bool(z[-1] < z[0]) != (energy_axis_kind(stack.axis_label("z")) == "binding")
    )
    first = {
        axis: size - kept if from_high[axis] else 0
        for axis, size, kept in zip(("z", "y", "x"), data.shape, trimmed)
    }
    trimmed_data = data[tuple(slice(first[axis], first[axis] + kept) for axis, kept in zip("zyx", trimmed))]
    period = angle_period(stack)
    positive = period is not None and not np.any((trimmed_data < 0.0) & np.isfinite(trimmed_data))
    # float64, or complex128 for complex values (both parts averaged).
    dtype = complex_data.working_dtype(data.dtype)
    binned = np.empty((trimmed[0] // z_factor, trimmed[1] // y_factor, trimmed[2] // x_factor), dtype=dtype)
    for index in range(len(binned)):
        if progress is not None:
            progress(index, len(binned))
        layers = np.asarray(trimmed_data[index * z_factor : (index + 1) * z_factor], dtype=dtype)
        if period is not None:
            # Angles: the circular mean of each bin, not the mean of the numbers.
            binned[index] = circular_block_mean(layers, (z_factor, y_factor, x_factor), period, positive=positive)[0]
        else:
            binned[index] = layers.reshape(
                z_factor, binned.shape[1], y_factor, binned.shape[2], x_factor
            ).mean(axis=(0, 2, 4))

    coords = {}
    for axis, factor, size in zip(
        ("z", "y", "x"),
        (z_factor, y_factor, x_factor),
        trimmed,
    ):
        coord = da.coords[axis]
        values = np.asarray(coord.values, dtype=np.float64)[first[axis] : first[axis] + size]
        coords[axis] = xr.DataArray(
            values.reshape(-1, factor).mean(axis=1),
            dims=(axis,),
            attrs=dict(coord.attrs),
        )

    attrs = deepcopy(dict(da.attrs))
    if z_factor > 1:
        labels = layer_labels(stack, source_name=source_name)
        starts = range(first["z"], first["z"] + trimmed[0], z_factor)
        groups = [labels[start : start + z_factor] for start in starts]
        for key in LAYER_METADATA_KEYS:
            attrs.pop(key, None)
        attrs[STACKED_DATA_METADATA_KEY] = [
            "bin(" + ", ".join(group) + ")" for group in groups
        ]
        attrs["BinnedSourceLayers"] = groups
        _aggregate_per_frame_metadata(
            attrs,
            original_size=nz,
            groups=[
                list(range(start, start + z_factor))
                for start in starts
            ],
        )
    attrs = energy_per_pixel_to_new_pixels(attrs, x_factor, y_factor)
    drift_of_other_size(attrs, da.shape, binned.shape)

    result = xr.DataArray(
        binned,
        dims=("z", "y", "x"),
        coords=coords,
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


RESAMPLING_ORDERS = {
    "nearest": 0,
    "linear": 1,
    "cubic": 3,
}

BACKGROUND_REMOVAL_METHODS = {
    "surface",
    "x_profile",
    "y_profile",
    "drawn_profile",
}
FLATTENING_METHODS = {
    "gaussian",
    "average",
    "median",
}
# Igor athina's kinds: subtract the background, or divide by it.
FLATTENING_KINDS = ("additive", "multiplicative")
IMAGE_FILTER_METHODS = {
    "average",
    "gaussian",
    "median",
    "bilateral",
    "unsharp",
}
# The filters that are linear in the values: complex values go through
# them as their real and imaginary parts.
LINEAR_IMAGE_FILTERS = frozenset({"average", "gaussian", "unsharp"})
# The filters that take means: of a map of angles, circular ones.
AVERAGING_IMAGE_FILTERS = frozenset({"average", "gaussian"})
EDGE_DETECTION_METHODS = {
    "sobel",
    "scharr",
    "laplacian",
    "canny",
}
THRESHOLD_METHODS = {
    "manual",
    "otsu",
    "mean",
    "median",
}
THRESHOLD_OUTPUT_MODES = {
    "binary",
    "zero_below",
    "zero_above",
}


def remove_background(
    stack: ImageStack,
    *,
    method: str,
    order: int = 1,
    line_points: (
        tuple[tuple[float, float], tuple[float, float]] | None
    ) = None,
    apply_all_layers: bool = True,
    current_index: int = 0,
    fit_roi: tuple[int, int, int, int] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Subtract a fitted surface or representative directional profile from
    selected stack layers.
    ``progress(done, total)`` is told before each and may raise to cancel."""
    method_key = str(method).strip().casefold()
    if method_key not in BACKGROUND_REMOVAL_METHODS:
        raise ValueError(
            "Background method must be surface, x_profile, y_profile, "
            "or drawn_profile."
        )
    polynomial_order = int(order)
    if polynomial_order < 0:
        raise ValueError("Polynomial surface order cannot be negative.")
    if method_key == "drawn_profile" and line_points is None:
        raise ValueError(
            "A drawn line is required for this background method."
        )

    data = np.array(stack.data, dtype=np.float64)
    places = _pixel_places_for_fit(stack.y_coords), _pixel_places_for_fit(stack.x_coords)
    indices = _operation_layer_indices(
        stack,
        apply_all_layers=apply_all_layers,
        current_index=current_index,
    )
    for done, index in enumerate(layers_with_values(data, indices)):
        if progress is not None:
            progress(done, len(indices))
        image = data[index]
        if method_key == "surface":
            background = _polynomial_surface(
                image,
                polynomial_order,
                places,
                fit_roi=fit_roi,
            )
            data[index] = image - background
        elif method_key == "x_profile":
            data[index] = _subtract_parallel_line_background(
                image,
                places=places,
                direction=(1.0, 0.0),
                order=polynomial_order,
                fit_roi=fit_roi,
            )
        elif method_key == "y_profile":
            data[index] = _subtract_parallel_line_background(
                image,
                places=places,
                direction=(0.0, 1.0),
                order=polynomial_order,
                fit_roi=fit_roi,
            )
        else:
            assert line_points is not None
            (x0, x1), (y0, y1) = (
                _places_of_pixels(ends, where) for ends, where in zip(zip(*line_points), places[::-1])
            )
            data[index] = _subtract_parallel_line_background(
                image,
                places=places,
                direction=(x1 - x0, y1 - y0),
                order=polynomial_order,
                fit_roi=fit_roi,
            )

    return _stack_with_replaced_data(stack, data)


# Igor's ``MatrixFilter gauss`` (also ``ImageFilter gauss``), which Igor
# athina's Flatten and Filter use: an n x n kernel, the product of two 1D
# kernels whose weights are exp(-(1.17 i/h)^2) for i = -h ... h, h = (n - 1)/2,
# divided by their sum. The outermost weight is exp(-1.17^2) = 0.254 of the
# centre whatever n is: a Gaussian of sigma h/(1.17 sqrt 2) = 0.302 (n - 1)
# pixels. Pixels beyond the edges repeat the edge pixel. Measured in Igor Pro
# 9.05 with single bright pixels for n = 3 to 31, and on a 12 x 9 image with
# one and two passes, edges included: these weights give Igor's results to
# 5e-17 and 2e-15. (When h is more than the image's height in pixels, Igor's
# own edges stop repeating the edge pixel; an even n, which Igor also
# accepts, moves its result by a pixel.)
IGOR_GAUSS_EDGE = 1.17


def igor_gauss_weights(size: int) -> np.ndarray:
    """The 1D weights of Igor's ``MatrixFilter/N=size gauss``, for an odd
    ``size`` (1 gives the single weight 1)."""
    size = _validated_odd_size(size, "The Gaussian's matrix size")
    half = (size - 1) // 2
    if half == 0:
        return np.ones(1)
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    weights = np.exp(-((IGOR_GAUSS_EDGE * offsets / half) ** 2))
    return weights / weights.sum()


FILTER_WORKERS = max(1, min(8, os.cpu_count() or 1))
SHARED_FROM = 3e7  # pixels times weights: some 50 ms of work


def _along(image: np.ndarray, weights: np.ndarray, axis: int) -> np.ndarray:
    """``ndimage.correlate1d`` of a 2D image, the edge pixel repeated. A large
    one is shared out over the processor's cores: each line along ``axis`` is
    worked out by itself, so the numbers are the same."""
    lines = image.shape[1 - axis]
    parts = min(FILTER_WORKERS, lines) if float(image.size) * weights.size > SHARED_FROM else 1
    if parts < 2:
        return ndimage.correlate1d(image, weights, axis=axis, mode="nearest")
    result = np.empty(image.shape, dtype=np.float64)
    borders = [lines * part // parts for part in range(parts + 1)]

    def one(first: int, last: int) -> None:
        place = (slice(None), slice(first, last)) if axis == 0 else (slice(first, last), slice(None))
        ndimage.correlate1d(image[place], weights, axis=axis, output=result[place], mode="nearest")

    with ThreadPoolExecutor(parts, thread_name_prefix="pyathina-filter") as pool:
        list(pool.map(one, borders, borders[1:]))
    return result


def igor_gauss_filter(
    image: np.ndarray,
    size: int,
    passes: int = 1,
) -> np.ndarray:
    """A 2D ``image`` smoothed as Igor's ``MatrixFilter/N=size/P=passes
    gauss`` smooths it: the kernel of :func:`igor_gauss_weights` along both
    axes, pixels beyond the edges equal to the edge pixel. As in Igor, a
    value that is not finite spreads to the size x size pixels around it."""
    weights = igor_gauss_weights(size)
    result = np.asarray(image, dtype=np.float64)
    for _ in range(_validated_passes(passes)):
        result = _along(result, weights, 0)
        result = _along(result, weights, 1)
    return result


def median_filter(image: np.ndarray, size: int) -> np.ndarray:
    """The median over ``size`` x ``size`` pixels of a 2D ``image``; pixels
    beyond the edges equal the edge pixel. Refused where SciPy's table for it
    would not fit in memory: it grows with the fourth power of the size (12 GB
    at 201), and the system ended athina, with the unsaved work."""
    memory = physical_memory()

    def table(n: int) -> float:
        return 8.0 * min(n, image.shape[0]) * min(n, image.shape[1]) * float(n) ** 2

    if memory is not None and table(size) > memory / 4:
        fits = size
        while fits > 3 and table(fits) > memory / 4:
            fits -= 2
        raise ValueError(
            f"A median over {size} x {size} pixels takes {table(size) / 2**30:.3g} GB of "
            f"memory; this computer has {memory / 2**30:.3g} GB. Choose a size of {fits} or "
            "less, or another filter."
        )
    return ndimage.median_filter(image, size=size, mode="nearest")


def dark_surround(image: np.ndarray) -> float:
    """The share of ``image`` that surrounds a field of view: dark, joined to
    the border, with all four corners, less than half as bright as the rest,
    and the rest one round piece (domains and islands have bays). A single
    bright island on a dark ground looks the same. 0 for any other image."""
    from pyathina.processing import _outside_field

    image = np.asarray(image, dtype=np.float64)
    if min(image.shape) < 9 or not np.isfinite(image).any():
        return 0.0
    values = image[np.isfinite(image)]
    if is_flat(float(values.min()), float(values.max())):
        return 0.0
    outside = _outside_field(image) & np.isfinite(image)
    if outside.all() or not outside[[0, 0, -1, -1], [0, -1, 0, -1]].all():
        return 0.0
    if not np.median(image[outside]) < 0.5 * np.nanmedian(image[~outside]):
        return 0.0
    pieces, _hierarchy = cv2.findContours((~outside).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    field = max(pieces, key=cv2.contourArea)
    area = cv2.contourArea(field)
    whole = sum(cv2.contourArea(piece) for piece in pieces)
    round_ = area >= 0.9 * whole and area >= 0.85 * cv2.contourArea(cv2.convexHull(field)) > 0.0
    return float(np.mean(outside)) if round_ else 0.0


def window_sums(values: np.ndarray, width: int) -> np.ndarray:
    """The sum of every run of ``width`` neighbours along the last axis
    (``n - width + 1`` sums). Each adds only the values inside its run, in
    blocks of 1, 2, 4, … neighbours, so an INF or a huge value elsewhere in
    the wave cannot spoil it, as subtracting running sums did (INF - INF is
    NaN, and 1e20 + 1 - 1e20 is 0)."""
    count = values.shape[-1] - width + 1
    total = None
    taken = 0  # neighbours of each run already added
    block, size = values, 1  # block[..., i]: the sum of `size` values from i
    remaining = width
    while True:
        if remaining & 1:
            part = block[..., taken : taken + count]
            total = part.copy() if total is None else total + part
            taken += size
        remaining >>= 1
        if not remaining:
            return total
        block = block[..., :-size] + block[..., size:]
        size *= 2


def local_average(image: np.ndarray, size: int) -> np.ndarray:
    """The mean of the ``size`` x ``size`` pixels around each one, the edge
    pixels repeated beyond the image. (SciPy and OpenCV carry a sum along the
    rows: after a very large pixel the small ones were gone from it, and after
    a NaN or an infinity everything.)"""
    before = size // 2
    with np.errstate(all="ignore"):
        for _ in range(2):  # along the rows, then along the columns
            image = window_sums(np.pad(image, ((0, 0), (before, size - 1 - before)), mode="edge"), size).T / size
    return image


def remove_background_by_flattening(
    stack: ImageStack,
    *,
    size: int,
    passes: int,
    method: str,
    apply_all_layers: bool = True,
    current_index: int = 0,
    kind: str = "additive",
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Flatten slowly varying image background using a local filter.
    ``progress(done, total)`` is told before each layer and may raise to cancel.

    The background of each selected layer is the layer smoothed ``passes``
    times by a size x size filter, as Igor athina's Flatten: ``gaussian`` is
    Igor's ``MatrixFilter gauss`` (:func:`igor_gauss_filter`). ``kind``
    ``"additive"`` subtracts it; ``"multiplicative"`` divides the layer by
    it scaled to mean 1 (:func:`_divide_by_background`), for illumination
    that varies across the image."""
    kernel_size = int(size)
    pass_count = int(passes)
    method_key = str(method).strip().casefold()
    kind_key = str(kind).strip().casefold()
    if kind_key not in FLATTENING_KINDS:
        raise ValueError("Flattening must be additive or multiplicative.")
    if kernel_size < 1:
        raise ValueError("Flattening array size must be at least 1.")
    if kernel_size % 2 == 0:
        raise ValueError("Flattening array size must be an odd number.")
    if pass_count < 1:
        raise ValueError("Flattening passes must be at least 1.")
    if method_key not in FLATTENING_METHODS:
        raise ValueError(
            "Flattening method must be gaussian, average, or median."
        )

    data = np.array(stack.data, dtype=np.float64)
    indices = _operation_layer_indices(
        stack,
        apply_all_layers=apply_all_layers,
        current_index=current_index,
    )
    for done, index in enumerate(indices):
        if progress is not None:
            progress(done, len(indices))
        image = data[index]
        finite = np.isfinite(image)
        if not finite.any():
            continue  # no value to flatten: the layer stays as it is
        background = _fill_nonfinite(image)
        for _ in range(pass_count):
            if method_key == "gaussian":
                background = igor_gauss_filter(background, kernel_size)
            elif method_key == "average":
                background = local_average(background, kernel_size)
            else:
                background = median_filter(background, kernel_size)
        if kind_key == "multiplicative":
            flattened = _divide_by_background(image, background, finite, index)
        else:
            flattened = image - background
        flattened[~finite] = np.nan
        data[index] = flattened

    return _stack_with_replaced_data(stack, data)


def _divide_by_background(
    image: np.ndarray,
    background: np.ndarray,
    finite: np.ndarray,
    index: int,
) -> np.ndarray:
    """``image`` over its ``background`` scaled to mean 1, as Igor athina's
    multiplicative Flatten: the mean is taken where the layer has values,
    and pixels where the background is 0 or less become NaN. ValueError
    when the background's mean is not positive (Igor athina refuses it
    too)."""
    mean = float(np.mean(background[finite]))
    if not (np.isfinite(mean) and mean > 0.0):
        raise ValueError(
            f"Divide needs a background with a positive mean; that of layer "
            f"{index} is {mean:.4g}. Use Subtract instead."
        )
    scaled = np.where(background > 0.0, background / mean, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return image / scaled


def _bilateral_filter(image: np.ndarray, size: int, sigma: float) -> np.ndarray:
    """OpenCV's bilateral filter of finite values, ``sigma`` wide in pixels and
    in values; and the same sum written out where OpenCV's is wrong. It reads
    the weights from a table of 4096 steps over the range of the image: with
    one hot pixel they were wider than sigma, and pixels many sigma apart were
    averaged everywhere. Up to 1000 sigma a step is a quarter of sigma at most,
    and the result right to 0.02 sigma. (OpenCV is 20 to 50 times faster.)"""
    low = float(image.min())
    span = float(image.max()) - low
    if span == 0.0:
        return image
    if span <= 1000.0 * sigma:
        # (From 0 to 1: an image that spans less than 1.2e-7, a current in A, OpenCV gives back as it is.)
        filtered = cv2.bilateralFilter(
            ((image - low) / span).astype(np.float32),
            size,
            sigmaColor=sigma / span,
            sigmaSpace=sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        return low + span * filtered.astype(np.float64)
    rows, columns = image.shape
    radius = max(size // 2, 1)  # as OpenCV
    reach = min(radius, int(np.ceil(6.0 * sigma)))  # no weight beyond
    around = np.pad(image, reach, mode="edge")
    total, weights = np.zeros(image.shape), np.zeros(image.shape)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if dy * dy + dx * dx > radius * radius:
                continue
            step = around[reach + dy : reach + dy + rows, reach + dx : reach + dx + columns] - image
            weight = np.exp(-0.5 * ((step / sigma) ** 2 + (dy * dy + dx * dx) / sigma**2))
            total += weight * step
            weights += weight
    return image + total / weights


def apply_image_filter(
    stack: ImageStack,
    *,
    method: str,
    size: int,
    passes: int,
    sigma: float = 1.0,
    apply_all_layers: bool = True,
    current_index: int = 0,
    gaussian_by_sigma: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Apply a configured spatial filter to one or all stack layers.
    ``progress(done, total)`` follows each layer and may raise to cancel.

    ``gaussian`` is Igor's ``MatrixFilter gauss`` (:func:`igor_gauss_filter`),
    as Igor athina's Filter: its width follows from ``size``. ``sigma`` is
    the width of ``bilateral`` and ``unsharp``; the other filters do not use
    it. With ``gaussian_by_sigma`` the Gaussian is the one of athina until
    1.14.1, ``sigma`` wide at any size, for Repeat Processing."""
    method_key = str(method).strip().casefold()
    kernel_size = _validated_odd_size(size, "Filter matrix size")
    pass_count = _validated_passes(passes)
    sigma_value = float(sigma)
    if method_key not in IMAGE_FILTER_METHODS:
        raise ValueError(
            "Filter method must be average, gaussian, median, bilateral, "
            "or unsharp."
        )
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError("Filter sigma must be a positive finite number.")
    if complex_data.is_complex(stack):
        if method_key not in LINEAR_IMAGE_FILTERS:
            raise ValueError(
                f"The {method_key} filter works on real values: use the "
                "magnitude, phase, real or imaginary part."
            )
        layers = stack.n_images if apply_all_layers else 1
        layer_parts = itertools.count(1)  # each layer has a real and an imaginary one
        return complex_data.by_parts(
            lambda part: apply_image_filter(
                part,
                method=method_key,
                size=size,
                passes=passes,
                sigma=sigma,
                apply_all_layers=apply_all_layers,
                current_index=current_index,
                gaussian_by_sigma=gaussian_by_sigma,
                progress=progress and (lambda *_layers: progress(next(layer_parts) // 2, layers)),
            ),
            stack,
        )

    rows, columns = stack.shape2d
    if method_key == "bilateral" and kernel_size > 2 * max(rows, columns):
        # It visits every pixel of the window: hours, for a digit too many.
        raise ValueError(
            f"A bilateral filter over {kernel_size} x {kernel_size} pixels is larger than "
            f"the image ({columns} x {rows})."
        )
    data = np.array(stack.data, dtype=np.float64)
    indices = _operation_layer_indices(
        stack,
        apply_all_layers=apply_all_layers,
        current_index=current_index,
    )

    def smoothed(filtered: np.ndarray) -> np.ndarray:
        for _ in range(pass_count):
            if method_key == "average":
                filtered = local_average(filtered, kernel_size)
            elif method_key == "gaussian" and not gaussian_by_sigma:
                filtered = igor_gauss_filter(filtered, kernel_size)
            elif method_key == "median":
                filtered = median_filter(filtered, kernel_size)
            elif method_key == "bilateral":
                filtered = _bilateral_filter(filtered, kernel_size, sigma_value)
            else:
                blurred = cv2.GaussianBlur(
                    filtered,
                    (kernel_size, kernel_size),
                    sigmaX=sigma_value,
                    sigmaY=sigma_value,
                    borderType=cv2.BORDER_REPLICATE,
                )
                filtered = blurred if method_key == "gaussian" else filtered + (filtered - blurred)
        return filtered

    # Of angles their unit vectors are smoothed, as Binning averages them.
    period = angle_period(stack) if method_key in AVERAGING_IMAGE_FILTERS else None
    positive = period is not None and not np.any(data[np.isfinite(data)] < 0.0)
    done = 0
    for index in indices:
        original = data[index]
        finite = np.isfinite(original)
        filtered = _fill_nonfinite(original)
        if period is None:
            filtered = smoothed(filtered)
        else:
            turn = 2.0 * np.pi / period
            c, s = (smoothed(part(turn * filtered)) for part in (np.cos, np.sin))
            filtered = mean_direction(c, s, period, positive=positive)
        filtered[~finite] = np.nan
        data[index] = filtered
        done += 1
        if progress is not None:
            progress(done, len(indices))
    return _stack_with_replaced_data(stack, data)


def detect_image_edges(
    stack: ImageStack,
    *,
    method: str,
    size: int = 3,
    passes: int = 1,
    threshold_low: float = 50.0,
    threshold_high: float = 150.0,
    apply_all_layers: bool = True,
    current_index: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Apply an edge detector to one or all stack layers. ``progress(done,
    total)`` is told before each layer and may raise to cancel."""
    method_key = str(method).strip().casefold()
    kernel_size = _validated_odd_size(size, "Edge matrix size")
    pass_count = _validated_passes(passes)
    if method_key not in EDGE_DETECTION_METHODS:
        raise ValueError(
            "Edge method must be sobel, scharr, laplacian, or canny."
        )
    if method_key in {"sobel", "laplacian"} and kernel_size not in {
        1,
        3,
        5,
        7,
    }:
        raise ValueError(
            "Sobel and Laplacian matrix size must be 1, 3, 5, or 7."
        )
    low = float(threshold_low)
    high = float(threshold_high)
    if not np.isfinite(low) or not np.isfinite(high) or low < 0 or high < low:
        raise ValueError(
            "Canny thresholds must be finite with 0 <= low <= high."
        )

    data = np.array(stack.data, dtype=np.float64)
    indices = _operation_layer_indices(
        stack,
        apply_all_layers=apply_all_layers,
        current_index=current_index,
    )
    for done, index in enumerate(indices):
        if progress is not None:
            progress(done, len(indices))
        original = data[index]
        finite = np.isfinite(original)
        edges = _fill_nonfinite(original)
        if method_key == "canny":
            # On 255 grey levels one hot pixel left all else in a few of them.
            edges = without_strays(edges)[0]
        for _ in range(pass_count):
            if method_key == "sobel":
                dx = cv2.Sobel(
                    edges,
                    cv2.CV_64F,
                    1,
                    0,
                    ksize=kernel_size,
                    borderType=cv2.BORDER_REPLICATE,
                )
                dy = cv2.Sobel(
                    edges,
                    cv2.CV_64F,
                    0,
                    1,
                    ksize=kernel_size,
                    borderType=cv2.BORDER_REPLICATE,
                )
                edges = np.hypot(dx, dy)
            elif method_key == "scharr":
                dx = cv2.Scharr(
                    edges,
                    cv2.CV_64F,
                    1,
                    0,
                    borderType=cv2.BORDER_REPLICATE,
                )
                dy = cv2.Scharr(
                    edges,
                    cv2.CV_64F,
                    0,
                    1,
                    borderType=cv2.BORDER_REPLICATE,
                )
                edges = np.hypot(dx, dy)
            elif method_key == "laplacian":
                edges = np.abs(
                    cv2.Laplacian(
                        edges,
                        cv2.CV_64F,
                        ksize=kernel_size,
                        borderType=cv2.BORDER_REPLICATE,
                    )
                )
            else:
                normalized = cv2.normalize(
                    edges,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX,
                ).astype(np.uint8)
                edges = cv2.Canny(
                    normalized,
                    low,
                    high,
                    apertureSize=min(max(kernel_size, 3), 7),
                ).astype(np.float64)
        edges[~finite] = np.nan
        data[index] = edges
    result = _stack_with_replaced_data(stack, data)
    if len(indices) == stack.n_images and (method_key == "canny" or is_angle_map(stack)):
        return _without_unit(result, "edges")  # 0 or 255; the steps between angles are no angles
    if len(indices) == stack.n_images:
        rename_quantity(result.data_array.attrs, "edges")
    return result


def _otsu_threshold(image: np.ndarray, *, dark: bool = False, strays: list[int] | None = None) -> float:
    finite, count = without_strays(image)
    if strays is not None and count:
        strays.append(count)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("Thresholding requires at least one finite pixel.")
    if is_flat(float(finite.min()), float(finite.max())):  # all of one kind
        return float(finite.max() if dark else finite.min())
    return otsu_border(finite)


def threshold_image_stack(
    stack: ImageStack,
    *,
    method: str,
    threshold: float = 0.0,
    polarity: str = "bright",
    output: str = "binary",
    apply_all_layers: bool = True,
    current_index: int = 0,
    strays: list[int] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Apply manual or automatic thresholding to one or all stack layers.
    ``progress(done, total)`` is told before each and may raise to cancel.
    ``strays`` takes the number of stray pixels Otsu left out of its scale
    (:func:`~pyathina.models.without_strays`), of each layer that had any."""
    method_key = str(method).strip().casefold()
    polarity_key = str(polarity).strip().casefold()
    output_key = str(output).strip().casefold()
    if method_key not in THRESHOLD_METHODS:
        raise ValueError("Threshold method must be manual, otsu, mean, or median.")
    if polarity_key not in {"bright", "dark"}:
        raise ValueError("Threshold polarity must be bright or dark.")
    if output_key not in THRESHOLD_OUTPUT_MODES:
        raise ValueError(
            "Threshold output must be binary, zero_below, or zero_above."
        )
    manual_threshold = float(threshold)
    if method_key == "manual" and not np.isfinite(manual_threshold):
        raise ValueError("Manual threshold must be finite.")

    data = np.array(stack.data, dtype=np.float64)
    indices = _operation_layer_indices(
        stack,
        apply_all_layers=apply_all_layers,
        current_index=current_index,
    )
    for done, index in enumerate(layers_with_values(data, indices)):
        if progress is not None:
            progress(done, len(indices))
        image = data[index]
        finite = np.isfinite(image)
        values = image[finite]
        if values.size == 0:
            raise ValueError("Thresholding requires at least one finite pixel.")
        if method_key == "manual":
            limit = manual_threshold
        elif method_key == "otsu":
            limit = _otsu_threshold(image, dark=polarity_key == "dark", strays=strays)
        elif method_key == "mean":
            limit = float(np.mean(values))
        else:
            limit = float(np.median(values))

        foreground = image >= limit if polarity_key == "bright" else image <= limit
        foreground &= finite
        if output_key == "binary":
            thresholded = foreground.astype(np.float64)
            thresholded[~finite] = np.nan
        elif output_key == "zero_below":
            thresholded = np.where(foreground, image, 0.0)
            thresholded[~finite] = np.nan
        else:
            thresholded = np.where(foreground, 0.0, image)
            thresholded[~finite] = np.nan
        data[index] = thresholded
    result = _stack_with_replaced_data(stack, data)
    if output_key == "binary" and (apply_all_layers or stack.n_images == 1):
        return _without_unit(result, "mask")  # 0 or 1
    return result


def insert_stack_data(
    target: ImageStack,
    additions: list[ImageStack],
    *,
    index: int,
    stacked_images: list[str],
    stacked_sources: list[dict],
) -> ImageStack:
    """Insert compatible image stacks at a z-layer boundary."""
    """Insert complete image datasets before a zero-based target layer."""
    insertion_index = int(index)
    if insertion_index < 0 or insertion_index > target.n_images:
        raise ValueError("The insertion layer is outside the target stack.")
    if not additions:
        raise ValueError("Select one or more image datasets to insert.")
    for addition in additions:
        _validate_lateral_compatibility(target, addition)
    inserted_count = sum(stack.n_images for stack in additions)
    expected_metadata = target.n_images + inserted_count
    if len(stacked_images) != expected_metadata:
        raise ValueError(
            "StackedImages metadata does not match the combined layer count."
        )
    if len(stacked_sources) != expected_metadata:
        raise ValueError(
            "StackedImageSources metadata does not match the combined "
            "layer count."
        )

    present, *added = on_one_turn([target, *additions])
    addition_data = np.concatenate(
        [np.asarray(stack.along(target).data) for stack in added],
        axis=0,
    )
    data = np.concatenate(
        [
            np.asarray(present.data[:insertion_index]),
            addition_data,
            np.asarray(present.data[insertion_index:]),
        ],
        axis=0,
    )
    z_values, z_attrs = _inserted_z_axis(
        target,
        additions,
        insertion_index,
    )
    da = target.data_array
    assert da is not None
    from pyathina.direction_maps import take_joined_mark

    attrs = deepcopy(dict(da.attrs))
    order = list(range(target.n_images))
    order[insertion_index:insertion_index] = range(target.n_images, expected_metadata)
    _join_recorded_values(attrs, [target, *additions], order)
    _keep_composite_on_layers(attrs, order, target.n_images)
    if target.n_images > 1:  # (one image starts a new stack: its next correction is the first of that)
        forget_saved_drift(attrs)
    for key in (*LAYER_METADATA_KEYS, *PER_LAYER_METADATA_KEYS, SAVED_DRIFT_METADATA_KEY):
        attrs.pop(key, None)
    attrs[STACKED_IMAGES_METADATA_KEY] = deepcopy(stacked_images)
    attrs[STACKED_IMAGE_SOURCES_METADATA_KEY] = deepcopy(stacked_sources)
    if unlike_values([target, *additions]):
        attrs.pop("units", None)
    elif "quantity" in (joined := shared_value_attrs([target, *additions])[0]):
        attrs["quantity"] = joined["quantity"]
    take_joined_mark(attrs, [target, *additions])
    marks = attrs.get(MEASUREMENT_METADATA_KEY)
    if isinstance(marks, (list, tuple)):
        # The marks of one layer go with it; the new layers (-1) have none.
        layers = list(range(target.n_images))
        layers[insertion_index:insertion_index] = [-1] * inserted_count
        attrs[MEASUREMENT_METADATA_KEY] = marks_on_layers(marks, layers)
    if isinstance(attrs.get(DRAWING_METADATA_KEY), (list, tuple)):  # what athina drew on one layer goes with it, too
        attrs[DRAWING_METADATA_KEY] = marks_on_layers(attrs[DRAWING_METADATA_KEY], order)
    result = xr.DataArray(
        data,
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(z_values, dims=("z",), attrs=z_attrs),
            "y": da.coords["y"].copy(deep=True),
            "x": da.coords["x"].copy(deep=True),
        },
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=target.name,
        source_path=target.source_path,
    )


def _validate_lateral_compatibility(
    target: ImageStack,
    addition: ImageStack,
) -> None:
    """An image can join a stack when it has the stack's pixels and axis
    units. Its axes may start elsewhere (a scan at another position): the
    layers take the stack's axes, as Stack selected images gives them its
    first image's."""
    if addition.shape2d != target.shape2d:
        raise ValueError(
            "All inserted datasets must have the same lateral dimensions "
            "as the active stack."
        )
    for axis in ("x", "y"):
        if not same_unit(target.axis_units(axis), addition.axis_units(axis)):
            raise ValueError(
                f"Inserted datasets must have the stack's {axis}-axis units "
                f"('{target.axis_units(axis)}', not '{addition.axis_units(axis)}')."
            )


def _z_axis_identity(stack: ImageStack) -> tuple[str, str]:
    attrs = stack.data_array.coords["z"].attrs
    return str(attrs.get("long_name", "z")), str(attrs.get("units", ""))


def _layers_simply_numbered(stack: ImageStack) -> bool:
    """Whether the z values only count the layers: 0, 1, 2, … without a unit."""
    return stack.axis_units("z") in ("", "index") and np.array_equal(
        stack.z_coords, np.arange(stack.n_images)
    )


def loses_z_values(target: ImageStack, addition: ImageStack) -> bool:
    """Whether the stack's own z values (its energies, say) give way to 0,
    1, 2, … when ``addition`` is inserted: its z axis is another one, and
    the stack's layers are not simply numbered already."""
    return not _layers_simply_numbered(target) and _z_axis_identity(target) != _z_axis_identity(addition)


def _inserted_z_axis(
    target: ImageStack,
    additions: list[ImageStack],
    index: int,
) -> tuple[np.ndarray, dict]:
    if len({_z_axis_identity(stack) for stack in (target, *additions)}) != 1:
        size = target.n_images + sum(stack.n_images for stack in additions)
        return (
            np.arange(size, dtype=np.float64),
            {"long_name": "layer", "units": "index"},
        )
    addition_values = np.concatenate(
        [
            np.asarray(stack.z_coords, dtype=np.float64)
            for stack in additions
        ]
    )
    values = np.concatenate(
        [
            np.asarray(target.z_coords[:index], dtype=np.float64),
            addition_values,
            np.asarray(target.z_coords[index:], dtype=np.float64),
        ]
    )
    if _layers_simply_numbered(target) and not np.all(np.diff(values) > 0.0):
        # Layer numbers go on counting (they started at 0 again: 0, 1, 2, 0).
        values = np.arange(values.size, dtype=np.float64)
    return values, dict(target.data_array.coords["z"].attrs)


def _operation_layer_indices(
    stack: ImageStack,
    *,
    apply_all_layers: bool,
    current_index: int,
) -> list[int]:
    if apply_all_layers:
        return list(range(stack.n_images))
    index = whole_number(current_index, "A layer's number")
    if index < 0 or index >= stack.n_images:
        raise ValueError("The current image is outside the stack.")
    return [index]


def layers_with_values(data: np.ndarray, indices: list[int]) -> list[int]:
    """Those of the layers ``indices`` that hold a value: one empty layer
    (XMCD of two layers of zeros) refused the operation on all the others.
    All of ``indices`` when none does, for the operation to refuse."""
    return [index for index in indices if np.isfinite(data[index]).any()] or list(indices)


class EmptyLayers:
    """The layers without a value an operation leaves empty, for the status
    line (:meth:`note`). Its :meth:`run` runs the operation, once for each of
    ``chunks`` chunks. It touches no Qt: chunks run in a worker thread."""

    def __init__(self, chunks: int = 1) -> None:
        self._chunks_to_go = int(chunks)
        self._any_done = False
        self._empty: list[tuple[int | None, list[int]]] = []

    def run(self, operation, stack: ImageStack, *, apply_all_layers: bool, current_index: int, **settings) -> ImageStack:
        """``operation(stack, …)``; a chunk whose layers are all empty stays
        as it is, unless all chunks are: then the operation refuses."""
        self._chunks_to_go -= 1
        layers = list(range(stack.n_images)) if apply_all_layers else [int(current_index)]
        data = np.asarray(stack.data)
        empty = self._among(stack, layers)
        if len(empty) == len(layers) and (self._any_done or self._chunks_to_go > 0):
            return _stack_with_replaced_data(stack, np.array(data, dtype=np.float64))
        self._any_done = True
        return operation(stack, apply_all_layers=apply_all_layers, current_index=current_index, **settings)

    def _among(self, stack: ImageStack, layers: list[int]) -> list[int]:
        """Those of ``layers`` without a value, kept for the note."""
        data = np.asarray(stack.data)
        empty = [layer for layer in layers if not np.isfinite(data[layer]).any()]
        if empty:
            info = stack.chunk_info
            entry = (None if info is None else int(info.index), empty)
            if entry not in self._empty:  # (one reference for every chunk)
                self._empty.append(entry)
        return empty

    def seen(self, stack: ImageStack, layers: Sequence[int] | None = None) -> ImageStack:
        """``stack`` as it is; they are kept for the note. ``layers``: those
        that are taken, where not all are (a random sample)."""
        self._among(stack, list(range(stack.n_images)) if layers is None else sorted(set(layers)))
        return stack

    def left_out(self, stack: ImageStack) -> ImageStack:
        """``stack`` without them, for an average: one (XMCD of two images of
        zeros) left it no value at all. As it is when all are empty."""
        empty = self._among(stack, list(range(stack.n_images)))
        if 0 < len(empty) < stack.n_images:
            return remove_stack_layers(stack, empty, source_name=stack.name)
        return stack

    def note(self) -> str:
        """"; layer 2 has no values", or "" when every layer has some."""
        parts, count = [], 0
        for chunk, layers in sorted(self._empty, key=lambda entry: entry[0] or 0):
            count += len(layers)
            shown = ", ".join(map(str, layers[:5])) + (" …" if len(layers) > 5 else "")
            where = "" if chunk is None else f" of chunk {chunk}"
            parts.append(f"layer{'s' if len(layers) > 1 else ''} {shown}{where}")
        if not parts:
            return ""
        shown = ", ".join(parts[:3]) + (" …" if len(parts) > 3 else "")
        return f"; {shown} {'has' if count == 1 else 'have'} no values"


class LeftOut:
    """How many pixels a ratio left out as too dark, for the history and the
    status line. It touches no Qt: chunks run in a worker thread."""

    def __init__(self) -> None:
        self._chunks: dict[int, list[int]] = {}
        self._image_size = 1

    def of(self, stack: ImageStack) -> list[int]:
        """The list that takes the numbers of ``stack``, or of this chunk."""
        self._image_size = int(np.prod(stack.shape2d))
        info = stack.chunk_info
        counts = self._chunks[-1 if info is None else int(info.index)] = []
        return counts

    @property
    def pixels(self) -> int:
        return sum(map(sum, self._chunks.values()))

    def dark_record(self, percent: float) -> dict:
        """What the history says; nothing when it was off (0 %)."""
        return {"leave_out_below_percent": float(percent), "left_out_pixels": self.pixels} if percent else {}

    def dark_text(self, percent: float) -> str:
        """The same in words; :meth:`dark_note` for the status line."""
        size = self._image_size * max(1, sum(map(len, self._chunks.values())))
        found = f"{pixels_and_share(self.pixels, size)} left out" if self.pixels else "nothing left out, no pixel is"
        return f"{found}{',' if self.pixels else ''} below {percent:g} % of the median light"

    def dark_note(self, percent: float) -> str:
        return f"; {self.dark_text(percent)}" if percent else ""


def _pixel_places_for_fit(coords: np.ndarray) -> np.ndarray:
    """Where the pixels of an axis lie, from 0 to their number less one:
    their numbers; on an axis with uneven steps, places as far apart as their
    values. Counted by pixels, a straight slope is a bent one there."""
    numbers = np.arange(coords.size, dtype=np.float64)
    if not steps_differ(coords):
        return numbers
    values = np.asarray(coords, dtype=np.float64)
    return (values - values[0]) / (values[-1] - values[0]) * numbers[-1]


def _places_of_pixels(pixels, places: np.ndarray) -> np.ndarray:
    """The places of points given in pixels (the ends of a drawn line, which
    may lie beside the image): between the pixels' own, and beyond the first
    and the last pixel with the step there, as the line's ends were counted
    in pixels (ImageStack.physical_line_to_pixel). Held at the border, a line
    that reaches out of the image got another direction."""
    pixels = np.asarray(pixels, dtype=np.float64)
    if places.size < 2:
        return pixels
    last = places.size - 1.0
    beyond = np.minimum(pixels, 0.0) * (places[1] - places[0]) + np.maximum(pixels - last, 0.0) * (places[-1] - places[-2])
    return np.interp(pixels, np.arange(places.size, dtype=np.float64), places) + beyond


def _polynomial_surface(
    image: np.ndarray,
    order: int,
    places: tuple[np.ndarray, np.ndarray],
    *,
    fit_roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(values) & _background_fit_mask(
        values.shape,
        fit_roi,
    )
    terms = [
        (x_power, total_power - x_power)
        for total_power in range(order + 1)
        for x_power in range(total_power + 1)
    ]
    if int(np.count_nonzero(finite)) < len(terms):
        raise ValueError(
            f"Polynomial order {order} needs at least {len(terms)} "
            "finite image values."
        )
    y_grid, x_grid = np.meshgrid(
        *(np.interp(where, (0.0, max(where.size - 1.0, 1.0)), (-1.0, 1.0)) for where in places),
        indexing="ij",
    )
    design = np.column_stack(
        [
            (x_grid[finite] ** x_power)
            * (y_grid[finite] ** y_power)
            for x_power, y_power in terms
        ]
    )
    coefficients, *_ = np.linalg.lstsq(
        design,
        values[finite],
        rcond=None,
    )
    background = np.zeros(values.shape, dtype=np.float64)
    for coefficient, (x_power, y_power) in zip(coefficients, terms):
        background += (
            coefficient
            * (x_grid ** x_power)
            * (y_grid ** y_power)
        )
    return background


NO_LINE_LENGTH = "The drawn line must have a non-zero length."


def _subtract_parallel_line_background(
    image: np.ndarray,
    *,
    places: tuple[np.ndarray, np.ndarray],
    direction: tuple[float, float],
    order: int,
    fit_roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    dx, dy = (float(value) for value in direction)
    length = float(np.hypot(dx, dy))
    if length <= np.finfo(np.float64).eps:
        raise ValueError(NO_LINE_LENGTH)
    ux, uy = dx / length, dy / length
    y_grid, x_grid = np.meshgrid(*places, indexing="ij")
    along = ux * x_grid + uy * y_grid
    if ux == 0.0 or uy == 0.0:  # each row or column by itself, also where they lie close together
        y_grid, x_grid = np.indices(values.shape, dtype=np.float64)
    across = -uy * x_grid + ux * y_grid
    line_ids = np.rint(across - float(np.min(across))).astype(np.int64)
    finite = np.isfinite(values)
    fit_mask = finite & _background_fit_mask(values.shape, fit_roi)
    along_min = float(np.min(along))
    along_span = float(np.ptp(along))
    if along_span <= np.finfo(np.float64).eps:
        raise ValueError("The background direction has no coordinate span.")

    normalized_along = 2.0 * (along - along_min) / along_span - 1.0
    fitted_ids = []
    fitted_coefficients = []
    counts = []
    runs = []
    for line_id in np.unique(line_ids):
        mask = (line_ids == line_id) & fit_mask
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        fit_order = min(int(order), count - 1)
        coefficients = np.polynomial.polynomial.polyfit(
            normalized_along[mask],
            values[mask],
            fit_order,
        )
        padded = np.zeros(int(order) + 1, dtype=np.float64)
        padded[:coefficients.size] = coefficients
        fitted_ids.append(int(line_id))
        fitted_coefficients.append(padded)
        counts.append(count)
        runs.append(float(np.ptp(normalized_along[mask])))
    if not fitted_ids:
        raise ValueError("The background ROI contains no finite image values.")

    fitted_ids_array = np.asarray(fitted_ids, dtype=np.float64)
    coefficient_table = np.asarray(
        fitted_coefficients,
        dtype=np.float64,
    )

    def coefficients_at(line_id: float, lines: np.ndarray, terms: slice) -> np.ndarray:
        return np.array(
            [
                np.interp(line_id, fitted_ids_array[lines], column)
                for column in coefficient_table[lines][:, terms].T
            ],
            dtype=np.float64,
        )

    # A slanted line crosses the corners of the rectangle with a few pixels
    # only. Their fit says nothing about the rest of the image: the shape of
    # the background comes from the lines with a long run in the rectangle, and
    # a short one gives its own level alone. Lines beside the rectangle take
    # the level of the last one that is not a mere corner.
    levels = np.ones(len(fitted_ids), dtype=bool)
    own_lines: dict[int, np.ndarray] = {}
    if fit_roi is not None:
        run, enough = np.asarray(runs), np.asarray(counts) > int(order)
        if not np.any(enough):
            enough = np.asarray(counts) == max(counts)
        longest = float(np.max(run[enough]))
        shapes = enough & (run >= 0.75 * longest)
        levels = shapes | (run >= 0.25 * longest)
        for position in np.flatnonzero(~shapes):
            line_id = fitted_ids[position]
            line = line_ids == line_id
            if np.array_equal(line & fit_mask, line & finite):
                # Nothing of this line lies outside: its fit is not extended.
                own_lines[line_id] = coefficient_table[position].copy()
            mask = line & fit_mask
            shape = np.zeros(int(order) + 1, dtype=np.float64)
            shape[1:] = coefficients_at(float(line_id), shapes, slice(1, None))
            shape[0] = np.mean(
                values[mask]
                - np.polynomial.polynomial.polyval(normalized_along[mask], shape)
            )
            own_lines.setdefault(line_id, shape)
            coefficient_table[position] = shape

    result = values.copy()
    for line_id in np.unique(line_ids):
        mask = (line_ids == line_id) & finite
        if not np.any(mask):
            continue
        coefficients = own_lines.get(int(line_id))
        if coefficients is None:
            coefficients = coefficients_at(float(line_id), levels, slice(None))
        background = np.polynomial.polynomial.polyval(
            normalized_along[mask],
            coefficients,
        )
        result[mask] = values[mask] - background
    return result


def _background_fit_mask(
    shape: tuple[int, int],
    fit_roi: tuple[int, int, int, int] | None,
) -> np.ndarray:
    if fit_roi is None:
        return np.ones(shape, dtype=bool)
    x, y, width, height = (int(value) for value in fit_roi)
    ny, nx = shape
    x0 = max(0, min(x, nx))
    y0 = max(0, min(y, ny))
    x1 = max(x0, min(x + width, nx))
    y1 = max(y0, min(y + height, ny))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The background ROI is empty.")
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def true_or_false(value: Any) -> bool:
    """Whether ``value`` is True or False, or an array of them: numpy's and
    xarray's too (``energy > 706`` of an axis is xarray's, and none of its
    points is a ``bool``)."""
    return isinstance(value, (bool, np.bool_)) or getattr(getattr(value, "dtype", None), "kind", "") == "b"


def whole_number(value: Any, what: str) -> int:
    """``value`` as a whole number, as pixels and layers are counted. 1.9 was
    cut down to 1 without a word, and images binned by 1.9 were not binned."""
    if true_or_false(value):
        raise ValueError(f"{what} must be a whole number, not {bool(value)}.")
    if isinstance(value, (str, int)):
        return int(value)
    number = float(value)
    # (0.3 / 0.1 is 2.9999999999999996: a whole number but for the last digits.)
    if not np.isfinite(number) or abs(number - round(number)) > 1e-6:
        raise ValueError(f"{what} must be a whole number, not {number:g}.")
    return round(number)


def _validated_odd_size(value: int, label: str) -> int:
    size = whole_number(value, label)
    if size < 1 or size % 2 == 0:
        raise ValueError(f"{label} must be a positive odd number.")
    return size


def _validated_passes(value: int) -> int:
    passes = whole_number(value, "Number of passes")
    if passes < 1:
        raise ValueError("Number of passes must be at least 1.")
    return passes


def _fill_nonfinite(image: np.ndarray) -> np.ndarray:
    """``image`` for a filter, pixels without a value as their nearest
    neighbours: filled with the image's median, they were mixed into the
    pixels beside them (the corners a turned image leaves empty)."""
    values = np.array(image, dtype=np.float64)
    return nearest_fill(values, ~np.isfinite(values))


def _stack_with_replaced_data(
    stack: ImageStack,
    data: np.ndarray,
) -> ImageStack:
    da = stack.data_array
    assert da is not None
    result = xr.DataArray(
        # float64, or complex128 for complex values.
        np.asarray(data, dtype=complex_data.working_dtype(np.asarray(data).dtype)),
        dims=da.dims,
        coords={
            axis: da.coords[axis].copy(deep=True)
            for axis in da.dims
        },
        attrs=deepcopy(dict(da.attrs)),
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


SLAB_BYTES = 64 * 2**20


def in_slabs(
    run, array: np.ndarray, axis: int, size: int, progress: Callable[[int, int], None] | None = None
) -> np.ndarray:
    """``run(array)``, which changes the length of ``axis`` to ``size`` and
    works on each line along it by itself, done in slabs of some 64 MB.
    ``progress(0, 0)`` before each: it may raise to cancel, and is not told
    how far the work is, of which this is a part."""
    shape = list(array.shape)
    shape[axis] = size
    across = max((k for k in range(array.ndim) if k != axis), key=lambda k: shape[k])
    result = np.empty(shape, dtype=np.float64)
    step = max(1, SLAB_BYTES * shape[across] // max(1, result.nbytes))
    for start in range(0, shape[across], step):
        if progress is not None:
            progress(0, 0)
        slab = (slice(None),) * across + (slice(start, start + step),)
        result[slab] = run(array[slab])
    return result


def resample_stack(
    stack: ImageStack,
    target_shape: tuple[int, int, int],
    *,
    method: str = "linear",
    source_name: str,
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Resample to a target ``(z, y, x)`` shape and preserve axis endpoints.
    A map of angles takes the nearest pixel whatever ``method`` says.
    ``progress(0, 0)`` is told between two steps and may raise to cancel."""
    if complex_data.is_complex(stack):
        # Interpolation is linear in the values: the real and imaginary
        # parts are resampled (never the magnitude and phase).
        return complex_data.by_parts(
            lambda part: resample_stack(
                part, target_shape, method=method, source_name=source_name, progress=progress
            ),
            stack,
        )
    # Imported here: loading scipy.interpolate takes ~0.25 s at startup.
    from scipy.interpolate import interp1d, make_interp_spline

    target = _validated_axis_values(
        target_shape,
        None,
        label="Target size",
    )
    method_key = str(method).strip().casefold()
    if method_key not in RESAMPLING_ORDERS:
        raise ValueError(
            "Interpolation method must be nearest, linear, or cubic."
        )
    # A map of angles: the nearest pixel (interpolated angles are wrong
    # across the wrap).
    method_key = interpolation_for(stack, method_key)
    if stack.n_images == 1 and target[0] != 1:
        raise ValueError("A single image cannot be resampled along z.")
    # As the console refuses a wave (check_wave_size): a digit too many would
    # freeze the computer, and unsaved work with it.
    size, memory = 8.0 * float(np.prod(target, dtype=np.float64)), physical_memory()
    # Interpolating over gaps (below) works with two more arrays of that size.
    gaps = method_key != "nearest" and not np.isfinite(stack.data).all()
    if memory is not None and size > memory / (4 if gaps else 2):
        raise ValueError(
            f"The result would take {size / 2**30:.3g} GB; this computer has "
            f"{memory / 2**30:.3g} GB. Choose a smaller size."
        )

    source_shape = tuple(int(value) for value in stack.data.shape)
    da = stack.data_array
    assert da is not None
    coords = {}
    # (axis number, its coordinates, the new ones) of the axes that change.
    changes: list[tuple[int, np.ndarray, np.ndarray]] = []
    for index, (axis, size) in enumerate(zip(("z", "y", "x"), target)):
        coord = da.coords[axis]
        values = np.asarray(coord.values, dtype=np.float64)
        if size == source_shape[index]:
            new_values = values.copy()
        elif values.size == 1:
            raise ValueError(f"Cannot expand the singleton {axis} axis without a calibration range.")
        elif not np.all(np.isfinite(values)) or not (
            np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0)
        ):
            raise ValueError(f"Resampling requires finite, strictly monotonic {axis} coordinates.")
        elif size == 1:
            new_values = np.array([values[0]], dtype=np.float64)
        else:
            new_values = np.linspace(
                float(values[0]),
                float(values[-1]),
                size,
                dtype=np.float64,
            )
        if size != source_shape[index]:
            changes.append((index, values, new_values))
        coords[axis] = xr.DataArray(
            new_values,
            dims=(axis,),
            attrs=dict(coord.attrs),
        )
    # The axes that get shorter first, so that what lies between stays small.
    changes.sort(key=lambda change: change[2].size / change[1].size)

    resampled = np.array(stack.data, dtype=np.float64)
    invalid = ~np.isfinite(resampled)

    def interpolated(array: np.ndarray, kind: str, changes=changes) -> np.ndarray:
        for index, values, new_values in changes:
            if progress is not None:
                progress(0, 0)
            falls = values[0] > values[-1]
            if kind == "nearest":
                # Halfway between two pixels: always the first of them (it was
                # the second on a falling axis, and either of them on a scaled
                # one, by the rounding of its numbers).
                rising, places = (-values, -new_values) if falls else (values, new_values)
                halfway = rising[:-1] + (0.5 + 1e-6) * np.diff(rising)
                array = np.take(array, np.searchsorted(halfway, places), axis=index)
                continue
            ordered = values
            if falls:
                ordered = ordered[::-1]
                array = np.flip(array, axis=index)
            if kind == "cubic":
                array = make_interp_spline(
                    ordered, array, k=min(3, ordered.size - 1), axis=index,
                )(new_values)
            else:
                # In slabs: interp1d takes over four times the memory of what
                # it returns.
                def run(part, ordered=ordered, index=index, new_values=new_values):
                    return interp1d(
                        ordered, part, kind=kind, axis=index, assume_sorted=True
                    )(new_values)

                array = in_slabs(run, array, index, new_values.size, progress)
        return array

    if method_key == "linear" and invalid.any():
        # Interpolation gave NaN on a pixel beside one that counts 0 times
        # there: they count as 0, and what they reach comes out NaN. (Not as
        # another pixel's value: a place that rounding puts 1e-13 beside its
        # point gives them a tiny weight, and a bright pixel's value added to
        # a weak one beside it.)
        resampled = np.asarray(interpolated(np.where(invalid, 0.0, resampled), method_key), dtype=np.float64)
        resampled[interpolated(invalid.astype(np.float64), "linear") > 1e-9] = np.nan
    elif method_key == "cubic" and invalid.any():
        # A spline runs along the whole trace: filled from the trace beside
        # it, a gap made a flat spectrum ring by what that one had. It goes
        # through the values the trace has, and what the gap and the values
        # next to it reach comes out NaN.
        for change in changes:
            index, values, new_values = change
            sign = -1.0 if values[0] > values[-1] else 1.0
            resampled = spline_over_gaps(resampled, invalid, sign * values, sign * new_values, index, progress)
            beside = np.ones(tuple(3 if axis == index else 1 for axis in range(3)), dtype=bool)
            reach = ndimage.binary_dilation(invalid, structure=beside).astype(np.float64)
            invalid = interpolated(reach, "linear", [change]) > 1e-9
        resampled[invalid] = np.nan
    else:
        resampled = interpolated(resampled, method_key)

    attrs = deepcopy(dict(da.attrs))
    if target[0] != stack.n_images:
        for key in LAYER_METADATA_KEYS:
            attrs.pop(key, None)
        forget_saved_drift(attrs)
        forget_layer_values(attrs, stack.n_images)
        attrs[STACKED_DATA_METADATA_KEY] = [
            f"{source_name} resampled z[{index}]"
            for index in range(target[0])
        ]
    drift_of_other_size(attrs, source_shape, target)
    # The first and last pixel stay where they are: so many steps for so many.
    along_y, along_x = (
        (source_shape[index] - 1) / (target[index] - 1) if target[index] > 1 else 1.0
        for index in (1, 2)
    )
    attrs = energy_per_pixel_to_new_pixels(attrs, along_x, along_y)

    result = xr.DataArray(
        resampled,
        dims=("z", "y", "x"),
        coords=coords,
        attrs=attrs,
        name=da.name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


def layer_labels(stack: ImageStack, *, source_name: str) -> list[str]:
    """Return traceable labels for every stack layer."""
    attrs = stack.data_array.attrs
    if not layers_known(attrs):
        return _default_layer_labels(source_name, stack.n_images)
    for key in (STACKED_DATA_METADATA_KEY, STACKED_IMAGES_METADATA_KEY):
        value = attrs.get(key)
        if isinstance(value, (list, tuple)) and len(value) == stack.n_images:
            return [str(entry) for entry in value]
    loaded_data = attrs.get(LOADED_DATA_METADATA_KEY)
    if (
        isinstance(loaded_data, (list, tuple))
        and len(loaded_data) == stack.n_images
    ):
        labels = []
        for entry in loaded_data:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                labels.append(str(entry[1]))
            else:
                labels.append(str(entry))
        return labels
    return _default_layer_labels(source_name, stack.n_images)


def layer_images(stack: ImageStack, *, source_name: str) -> list[tuple[str, str]]:
    """(name, path) of the image every layer of ``stack`` is: the dataset
    stacked, with its path in the Data Browser then, or the file loaded.
    ("<source_name>[layer]", "") when the stack does not say, or when its
    layers may be others by now (:func:`layers_known`)."""
    attrs, count = stack.data_array.attrs, stack.n_images
    if layers_known(attrs):
        return _layer_images(attrs, count, source_name)
    return [(label, "") for label in _default_layer_labels(source_name, count)]


def layers_known(attrs: Mapping) -> bool:
    """Whether the images named in a dataset's metadata are its layers.
    athina's commands take the names along with the layers. But 4D data, and
    all that is made of them, have those of one stack for every chunk; and a
    console line or a script can move the layers without them."""
    history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    records = [history] if isinstance(history, Mapping) else history
    return CHUNKS_METADATA_KEY not in attrs and not any(
        "chunks" in record or not step_moves_nothing(record, layers=True)
        for record in (records if isinstance(records, (list, tuple)) else ())
        if isinstance(record, Mapping)
    )


# Steps of the menus, and of scripts, after which a layer or a chunk number of
# the same dataset means another image; and what tells two such steps apart.
_LAYER_MOVES = frozenset({
    "append_images", "insert_images", "remove_images", "flip_stack", "remove_chunks", "swap_z_and_t",
    "average", "bin", "crop", "remove_layers", "resample", "reverse", "select_layers",
})
_MOVE_DETAILS = ("insertion_index", "inserted_names", "removed_layers", "removed_chunks", "permutation", "parameters")


def layer_orders(attrs: Mapping, layers: Sequence[int]) -> list[str]:
    """What each of the numbers ``layers`` of a dataset means: another text
    once its layers or chunks were moved, "" for one where they never were.
    Images appended behind a layer do not move it."""
    history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
    records = [history] if isinstance(history, Mapping) else history
    moves = []  # (the first layer that each counts for; the step)
    for record in records if isinstance(records, (list, tuple)) else ():
        if not isinstance(record, Mapping):
            continue
        operation = operation_key(record)
        if operation == "console":
            if points_stay(command_of(record), rescaled=True):
                continue
            move = [operation, command_of(record)]
        elif operation == "rotate_axes":  # (XYZ, YXZ: the layers stay)
            if str(record.get("permutation") or "").strip().upper().endswith("Z"):
                continue
            move = [operation, *(record.get(key) for key in _MOVE_DETAILS)]
        elif operation in _LAYER_MOVES or not step_moves_nothing(record):
            move = [operation, *(record.get(key) for key in _MOVE_DETAILS)]
        else:
            continue
        moves.append((int(record.get("insertion_index") or 0) if operation == "append_images" else 0, move))
    # The appended images are all that tells one layer from another: a text is
    # made once for all the layers before the same ones, not one a layer (a
    # stack of 300 layers after 1000 lines of the console took 6 s).
    starts = sorted({start for start, _move in moves})
    texts: dict[int, str] = {}

    def text_of(layer: int) -> str:
        counted, behind = [], []
        for start, move in moves:
            if layer < start:
                behind.append(move)
                continue
            counted += [*behind, move]
            behind = []
        if not counted:
            return ""
        text = json.dumps(counted, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value))
        return hashlib.sha1(text.encode()).hexdigest()[:12]

    found = []
    for layer in layers:
        place = int(np.searchsorted(starts, layer, side="right"))
        if place not in texts:
            texts[place] = text_of(layer)
        found.append(texts[place])
    return found


def _layer_images(attrs: Mapping, count: int, source_name: str) -> list[tuple[str, str]]:
    def of_each_layer(key: str) -> list | None:
        value = attrs.get(key)
        return list(value) if isinstance(value, (list, tuple)) and len(value) == count else None

    # Not "source_files": those are the files read, whatever each held.
    files = [
        entry[1] if isinstance(entry, (list, tuple)) and len(entry) >= 2 else entry
        for entry in of_each_layer(LOADED_DATA_METADATA_KEY) or []
    ]
    files = [(re.split(r"[\\/]", str(file))[-1], str(file)) for file in files]
    names = of_each_layer(STACKED_DATA_METADATA_KEY) or of_each_layer(STACKED_IMAGES_METADATA_KEY)
    if names is None:
        return files or [(label, "") for label in _default_layer_labels(source_name, count)]
    sources = of_each_layer(STACKED_IMAGE_SOURCES_METADATA_KEY)
    if sources is not None:
        paths = [str(entry.get("data_browser_path") or "") if isinstance(entry, Mapping) else "" for entry in sources]
    else:  # files loaded as a stack, whose layers were chosen or turned over since
        paths = [path if str(name) == file else "" for name, (file, path) in zip(names, files or [("", "")] * count)]
    return [(str(name), path) for name, path in zip(names, paths)]


def rearrange_layers(
    attrs: Mapping, indices: list[int] | None, *, n_images: int, one_image: bool = False
) -> dict[str, Any]:
    """The metadata of a stack of ``n_images`` layers that were rearranged
    outside athina's own commands (the console): what belongs to each layer
    goes with it, ``indices`` being the old layer of every new one. None:
    with layers that were none before, so nothing is known of any.
    ``one_image``: they are one image now (an average, say), which starts
    without drift corrections; more of them may hold the corrected ones, as
    a stack that layers were appended to."""
    if indices is not None:
        named = any(
            isinstance(attrs.get(key), (list, tuple)) and len(attrs[key]) == n_images for key in LAYER_METADATA_KEYS
        )
        result = subset_layer_metadata(dict(attrs), indices, n_images=n_images, source_name="")
        if not named:  # no labels where there were none
            result.pop(STACKED_DATA_METADATA_KEY, None)
        return result
    result = deepcopy(dict(attrs))
    if one_image:
        start_without_drift(result)
    else:
        forget_saved_drift(result)
    for key in LAYER_METADATA_KEYS:  # of whatever length: none fits the new layers
        result.pop(key, None)
    for key in (*PER_LAYER_METADATA_KEYS, "source_files"):
        if _one_a_layer(result.get(key), n_images):
            result.pop(key)
    result.pop(COMPOSITE_METADATA_KEY, None)
    _forget_recorded_values(result, n_images)
    return result


def select_stack_layers(
    stack: ImageStack,
    indices: list[int],
    *,
    source_name: str,
) -> ImageStack:
    """Select and reorder z layers with their per-layer metadata."""
    if not indices:
        raise ValueError("No layers were selected.")
    da = stack.data_array
    assert da is not None
    result = da.isel(z=list(indices)).copy(deep=True)
    result.attrs = subset_layer_metadata(
        dict(da.attrs),
        indices,
        n_images=stack.n_images,
        source_name=source_name,
    )
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


def remove_stack_layers(
    stack: ImageStack,
    indices: list[int],
    *,
    source_name: str,
) -> ImageStack:
    """Return a stack without the selected z layers."""
    remove_indices = sorted(set(int(index) for index in indices), reverse=True)
    remaining = list(range(stack.n_images))
    for index in remove_indices:
        if index < 0 or index >= stack.n_images:
            raise ValueError(f"Layer {index} is out of range.")
        del remaining[index]
    if not remaining:
        raise ValueError("Removing these layers would leave an empty dataset.")
    return select_stack_layers(
        stack,
        remaining,
        source_name=source_name,
    )


def crop_stack_to_roi(
    stack: ImageStack,
    roi_pixel: tuple[int, int, int, int],
    *,
    source_name: str,
    frame_index: int | None = None,
) -> ImageStack:
    """Crop a complete stack to pixel ROI bounds: to what of the region lies
    on the image."""
    x0, y0, width, height = (whole_number(value, "Each number of the ROI") for value in roi_pixel)
    rows, columns = stack.shape2d
    # A start left of or above the image would count from its other side.
    x0, x1 = max(x0, 0), min(x0 + width, columns)
    y0, y1 = max(y0, 0), min(y0 + height, rows)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The ROI does not overlap the image.")
    da = stack.data_array
    assert da is not None
    if frame_index is None:
        indices = list(range(stack.n_images))
    else:
        index = whole_number(frame_index, "A layer's number")
        if index < 0 or index >= stack.n_images:
            raise ValueError("The current image is outside the stack.")
        indices = [index]
    result = da.isel(
        z=indices,
        y=slice(y0, y1),
        x=slice(x0, x1),
    ).copy(deep=True)
    result.attrs = subset_layer_metadata(
        dict(da.attrs),
        indices,
        n_images=stack.n_images,
        source_name=source_name,
    )
    drift_of_other_size(result.attrs, da.shape, result.shape)
    return ImageStack.from_xarray(
        result,
        name=stack.name,
        source_path=stack.source_path,
    )


SAVED_DRIFT_METADATA_KEY = "pyathina_saved_drift_corrections"  # as app_alignment
DRIFT_KEYS = ("alignment_shifts", "alignment_transforms", "alignment_models", SAVED_DRIFT_METADATA_KEY)
# In the metadata of data that drift corrections moved, or may have moved,
# which are not known in its rows, columns and layers as they are now.
DRIFT_NOT_KNOWN = "pyathina_drift_not_known"
OTHER_SIZE_SINCE = "other_size_since"  # in the saved corrections: drift_of_other_size
# In them too, beside the "transforms" that were measured: what really moved
# the layers, where each pixel took the nearest one's value and that is another.
MOVED_BY = "moved_by_transforms"


def start_without_drift(attrs: dict) -> None:
    """For an average of layers, which is an image of its own: its next drift
    correction is all that moves another one like it."""
    for key in (*DRIFT_KEYS, DRIFT_NOT_KNOWN):
        attrs.pop(key, None)


def forget_saved_drift(attrs: dict) -> None:
    """Take the saved drift corrections out of ``attrs``, which do not fit
    the images any more, and mark that there were some: the next correction
    is then not all that moved them, and Apply saved is not to repeat it as
    if it were."""
    if any([attrs.pop(key, None) is not None for key in DRIFT_KEYS]):
        attrs[DRIFT_NOT_KNOWN] = True


def drift_of_other_size(attrs: dict, before, after) -> None:
    """The images of ``attrs`` have other rows and columns now (``after``, the
    shape was ``before``). The saved drift corrections stay those of the images
    as they were, for a partner stack of that size; but a later correction does
    not go on from them, also not when the images get the old size again: their
    pixels are others."""
    saved = attrs.get(SAVED_DRIFT_METADATA_KEY)
    if tuple(before[-2:]) != tuple(after[-2:]) and isinstance(saved, dict):
        attrs[SAVED_DRIFT_METADATA_KEY] = {**saved, OTHER_SIZE_SINCE: True}


def _saved_drift_on_layers(saved, indices: list[int], n_images: int):
    """Saved drift corrections after the stack keeps the layers ``indices``
    (in that order): each layer's correction goes with it, as
    alignment_shifts does (they stayed in the old order, and Apply saved
    moved each layer by another one's). None when there are none."""
    if not isinstance(saved, dict):
        return None
    updated = deepcopy(saved)
    for key in ("shifts_yx", "transforms", "models", MOVED_BY):
        value = saved.get(key)
        if isinstance(value, (list, tuple)) and len(value) == n_images:
            updated[key] = [deepcopy(value[index]) for index in indices]
    shape = saved.get("source_shape")
    if isinstance(shape, (list, tuple)) and len(shape) == 3:
        updated["source_shape"] = [len(indices), *list(shape)[1:]]
    reference = saved.get("reference_index")
    if isinstance(reference, int) and reference in indices:
        updated["reference_index"] = list(indices).index(reference)
    elif isinstance(reference, int):
        updated.pop("reference_index", None)  # its layer went: none of these
    return updated


# Where the import of an HDF5 file keeps the values its import profile names:
# twice, and the XPS profile reads whichever has one.
_HDF5_VALUES_KEYS = ("h5_mapped_metadata", "user_metadata")


def _recorded_values(attrs: Mapping) -> dict[tuple[str, ...], dict]:
    """The recorded values, {"value": …, "units": …}, in a dataset's metadata
    by their keys: those of a DAT file, and those an HDF5 import profile
    names (_HDF5_VALUES_KEYS). Not what athina keeps itself: the scale bar of
    athina until 1.10 has a "value" too. The numbers that an XPS profile reads
    can also be there as they are, or under "data" (_as_recorded_value)."""
    found = {
        (key,): entry for key, entry in attrs.items()
        if key not in _HDF5_VALUES_KEYS and not str(key).startswith("pyathina")
    }
    for name in _HDF5_VALUES_KEYS:
        if isinstance(attrs.get(name), dict):
            found.update({(name, key): entry for key, entry in attrs[name].items()})
    recorded = {}
    for keys, entry in found.items():
        if not (isinstance(entry, dict) and ("value" in entry or "per_frame" in entry)):
            entry = _as_recorded_value(entry) if str(keys[-1]).casefold() in _XPS_NUMBERS else None
        if entry is not None:
            recorded[keys] = entry
    return recorded


def _as_recorded_value(entry: Any) -> dict | None:
    """A number, or one for every layer, that stands in the metadata without a
    "value", as {"value": …}; None for what is none (a number and its unit).
    An XPS profile reads these too: left where they were, they stayed in the
    old order when the layers were turned round."""
    rest: dict = {}
    if isinstance(entry, Mapping):
        name = next((name for name in ("Value", "data", "Data") if name in entry), None)
        if name is None:
            return None
        rest = {key: value for key, value in entry.items() if key != name}
        entry = entry[name]
    if isinstance(entry, np.ndarray):
        entry = entry.tolist()
    numbers = entry if isinstance(entry, (list, tuple)) else [entry]
    for number in numbers:
        try:
            float(0.0 if number is None else number)
        except (TypeError, ValueError):
            return None
    return {**rest, "value": list(entry) if isinstance(entry, tuple) else entry}


def _layer_entries(attrs: dict, n_images: int) -> list[tuple[str, dict]]:
    """The recorded values that have one for every layer, with their names, to
    be changed in place in ``attrs``: each once (a file just loaded has the
    same one under both its keys)."""
    found = {}
    for keys, entry in _recorded_values(attrs).items():
        if _layer_fields(entry, n_images):
            _group_of(attrs, keys)[keys[-1]] = entry
            found[id(entry)] = keys[-1], entry
    return list(found.values())


def _one_a_layer(value: Any, n_images: int) -> bool:
    if isinstance(value, np.ndarray):
        return value.shape[:1] == (n_images,)
    return isinstance(value, (list, tuple)) and len(value) == n_images


def _layer_fields(entry: Mapping, n_images: int) -> list[str]:
    """The fields of a recorded value that hold one for every layer: the
    images of a DAT file have their own, and so is an array of that length
    read (xpsprofile.metadata_number)."""
    return [field for field in ("per_frame", "value") if _one_a_layer(entry.get(field), n_images)]


def recorded_layer_values(attrs: Mapping, n_images: int) -> dict[str, dict]:
    """The recorded values that have one for each of ``n_images`` layers."""
    return {
        keys[-1]: entry for keys, entry in _recorded_values(attrs).items() if _layer_fields(entry, n_images)
    }


def _group_of(attrs: dict, keys: tuple[str, ...]) -> dict:
    return attrs if len(keys) == 1 else attrs[keys[0]]


def _forget_recorded_values(attrs: dict, n_images: int) -> None:
    for keys, entry in _recorded_values(attrs).items():
        if _layer_fields(entry, n_images):
            _group_of(attrs, keys).pop(keys[-1])


def forget_layer_values(attrs: dict, n_images: int) -> None:
    """Take out of ``attrs`` what is known of each of the ``n_images`` layers
    a stack had, when its layers are others now (mixed, or along another
    axis): recorded values, drift corrections, the metadata of files."""
    _forget_recorded_values(attrs, n_images)
    for key in (*PER_LAYER_METADATA_KEYS, SAVED_DRIFT_METADATA_KEY):
        attrs.pop(key, None)


def _same_metadata(first: Any, second: Any) -> bool:
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        return np.array_equal(first, second)
    try:
        return bool(first == second)
    except ValueError:  # arrays inside
        return False


def _same_recorded(first: dict, second: dict) -> bool:
    """Whether two recorded values are one. 1500 keV and 1500 eV are not, and
    1.5 keV and 1500 eV are; one without a unit is taken by its number."""
    values, units = ([entry.get(key) for entry in (first, second)] for key in ("value", "units"))
    if not all(units) or _same_metadata(*units) or same_unit(*map(str, units)):
        return _same_metadata(*values)
    scales = [recorded_ev_in(unit) for unit in units]
    try:
        return None not in scales and bool(np.allclose(
            *(np.asarray(value, dtype=np.float64) * scale for value, scale in zip(values, scales)),
            rtol=1e-9, atol=0.0, equal_nan=True,
        ))
    except (TypeError, ValueError):  # no numbers, or not as many
        return False


def keep_shared_layer_values(attrs: dict, others: Sequence[Mapping], n_images: int) -> None:
    """For stacks joined as chunks under the metadata of the first
    (``attrs``): take out what it says of its layers, or of all of them, and
    the ``others`` say otherwise of theirs. Chunks have one metadata."""
    for keys, entry in _recorded_values(attrs).items():
        theirs = [_recorded_values(other).get(keys) for other in others]
        of_layers = bool(_layer_fields(entry, n_images))
        if not all(
            not of_layers if other is None else _same_recorded(entry, other)
            for other in theirs
        ):
            _group_of(attrs, keys).pop(keys[-1])
    if any(not _same_metadata(attrs.get(key), other.get(key)) for key in (*DRIFT_KEYS, DRIFT_NOT_KNOWN) for other in others):
        forget_saved_drift(attrs)
        attrs[DRIFT_NOT_KNOWN] = True  # some of the chunks were corrected
    for key in PER_LAYER_METADATA_KEYS:
        if key in attrs and not all(_same_metadata(attrs[key], other.get(key)) for other in others):
            attrs.pop(key)


def _join_recorded_values(
    attrs: dict, stacks: Sequence[ImageStack], order: list[int], *, lacking_is_none: bool = False
) -> None:
    """Give the recorded values in ``attrs`` (a copy of the first stack's)
    to the layers of a stack joined from ``stacks``: each layer its own, or
    None where its stack has none. ``order``: the place of every layer among
    those of the stacks, one after the other. One value for the whole stack
    stays one unless an added image has another: images without any, added to
    a dataset, take its value. With ``lacking_is_none`` (files, Make stack)
    they have none."""
    known = [_recorded_values(stack.data_array.attrs) for stack in stacks]

    def of_layers(stack: ImageStack, entry: dict | None) -> list[dict]:
        if entry is None:
            return [{"value": None, "units": ""}] * stack.n_images
        fields = _layer_fields(entry, stack.n_images)
        if "per_frame" in fields and all(isinstance(frame, dict) for frame in entry["per_frame"]):
            return list(entry["per_frame"])
        if "value" in fields:  # also of layers binned until 1.51: their frames are lists
            units = entry.get("units", "")
            units = units if _one_a_layer(units, stack.n_images) else [units] * stack.n_images
            return [{"value": value, "units": unit} for value, unit in zip(entry["value"], units)]
        if fields:
            return [{"value": frame} for frame in entry["per_frame"]]
        return [entry] * stack.n_images

    recorded = _recorded_values(attrs)
    for values in known[1:]:
        for keys, entry in values.items():  # the first stack lacks it: files in another order
            group = attrs if len(keys) == 1 else attrs.get(keys[0], {})
            # (Not the FoVRot: it would be taken for that of all images.)
            if isinstance(group, dict) and keys[-1] not in group and not _names_fov_rotation(keys[-1]):
                recorded.setdefault(keys, entry)
    for keys, entry in recorded.items():
        lacking = {"value": None, "units": entry.get("units")}
        others = [
            values.get(keys, lacking) for index, values in enumerate(known)
            if keys in values or lacking_is_none or index == 0
        ]
        if not _layer_fields(entry, stacks[0].n_images) and all(
            _same_metadata(entry.get("value"), other.get("value")) and entry.get("units") == other.get("units")
            for other in others
        ) and not _layer_fields(entry, len(order)):  # a position (x, y, z) of three images is one of each
            continue
        frames = [frame for stack, values in zip(stacks, known) for frame in of_layers(stack, values.get(keys))]
        frames = _in_one_unit([deepcopy(frames[index]) for index in order])
        units = [str(frame.get("units", "") or "") for frame in frames]
        named = {unit for unit, frame in zip(units, frames) if frame.get("value") is not None}
        group = attrs if len(keys) == 1 else attrs.setdefault(keys[0], {})
        group[keys[-1]] = {
            **entry, "value": [frame.get("value") for frame in frames],
            "units": named.pop() if len(named) == 1 else units,
            **({"per_frame": frames} if "per_frame" in entry else {}),
        }


def _in_one_unit(frames: list[dict]) -> list[dict]:
    """Numbers recorded in units of energy or voltage that differ (one image in
    eV, the next in keV), in the unit of the first: a list of units was left
    behind when layers were removed or turned round (700 eV, then 700 keV), and
    their means had none. Others stay as they are."""
    known = [frame for frame in frames if frame.get("value") is not None]
    sizes = [recorded_ev_in(frame.get("units")) for frame in known]
    if not known or None in sizes or not all(
        isinstance(frame["value"], (int, float, np.number)) and not isinstance(frame["value"], (bool, np.bool_))
        for frame in known
    ):
        return frames
    first = known[0].get("units")
    return [
        frame if frame.get("value") is None or frame.get("units") == first
        else {**frame, "value": float(frame["value"]) * recorded_ev_in(frame["units"]) / sizes[0], "units": first}
        for frame in frames
    ]


def joined_recorded_values(stacks: Sequence[ImageStack]) -> dict[str, Any]:
    """The recorded values (:func:`_recorded_values`) of ``stacks`` for the
    metadata of the stack they make, one after the other: every layer its
    own, as Append images gives them. And that its pixels hold numbers of
    things (:func:`is_numbered_map`), when those of all do."""
    attrs: dict[str, Any] = {}
    for keys, entry in _recorded_values(stacks[0].data_array.attrs).items():
        group = attrs if len(keys) == 1 else attrs.setdefault(keys[0], {})
        group[keys[-1]] = deepcopy(entry)
    order = list(range(sum(stack.n_images for stack in stacks)))
    _join_recorded_values(attrs, stacks, order, lacking_is_none=True)
    if all(is_numbered_map(stack) for stack in stacks):
        attrs[JOINED_NUMBERS_KEY] = {"datasets": len(stacks)}
    return attrs


def _keep_composite_on_layers(attrs: dict, indices: list[int], n_images: int) -> None:
    """The maps a saved RGB composite of ``n_images`` layers names go with its
    layers, ``indices`` being the old layer of every new one; a layer added
    since holds none of them."""
    record = attrs.get(COMPOSITE_METADATA_KEY)
    channels = record.get("channels") if isinstance(record, dict) else None
    if isinstance(channels, (list, tuple)) and len(channels) <= n_images:
        kept = [deepcopy(channels[index]) if index < len(channels) else {} for index in indices]
        attrs[COMPOSITE_METADATA_KEY] = {**record, "channels": kept}


def subset_layer_metadata(
    attrs: dict[str, Any],
    indices: list[int],
    *,
    n_images: int,
    source_name: str,
) -> dict[str, Any]:
    """Subset known per-layer metadata to match selected layer indices."""
    result = deepcopy(attrs)
    found_layer_metadata = False
    for key in LAYER_METADATA_KEYS:
        value = attrs.get(key)
        if not isinstance(value, (list, tuple)) or len(value) != n_images:
            continue
        selected = [deepcopy(value[index]) for index in indices]
        if key == LOADED_DATA_METADATA_KEY:
            selected = [
                _reindex_loaded_data_entry(entry, new_index)
                for new_index, entry in enumerate(selected)
            ]
        result[key] = selected
        found_layer_metadata = True

    source_files = attrs.get("source_files")
    if isinstance(source_files, (list, tuple)) and len(source_files) == n_images:
        result["source_files"] = [
            deepcopy(source_files[index]) for index in indices
        ]

    for key in PER_LAYER_METADATA_KEYS:
        value = attrs.get(key)
        if isinstance(value, np.ndarray) and value.shape[:1] == (n_images,):
            result[key] = np.asarray(value)[indices].copy()
        elif isinstance(value, (list, tuple)) and len(value) == n_images:
            result[key] = [deepcopy(value[index]) for index in indices]

    _keep_composite_on_layers(result, indices, n_images)

    for _name, entry in _layer_entries(result, n_images):
        fields = _layer_fields(entry, n_images)
        if _one_a_layer(entry.get("units"), n_images):
            fields.append("units")  # images in different units
        for field in fields:
            entry[field] = [deepcopy(entry[field][index]) for index in indices]

    for key in (DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY):
        records = attrs.get(key)
        if isinstance(records, (list, tuple)):
            result[key] = marks_on_layers(records, indices)

    saved = _saved_drift_on_layers(attrs.get(SAVED_DRIFT_METADATA_KEY), indices, n_images)
    if saved is not None:
        result[SAVED_DRIFT_METADATA_KEY] = saved

    if not found_layer_metadata:
        # The files they were loaded from, or "<source>[layer]".
        labels = [name for name, _path in _layer_images(attrs, n_images, source_name)]
        result[STACKED_DATA_METADATA_KEY] = [
            labels[index] for index in indices
        ]
    return result


def keep_every_layer_marks(attrs: dict) -> None:
    """For an image made of all the layers of a stack (their average, when
    the stack goes): the drawing and the measurement marks on every layer
    stay, those of one layer have no place on it."""
    for key in (DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY):
        records = attrs.get(key)
        if not isinstance(records, (list, tuple)):
            continue
        kept = marks_on_layers(records, [])
        if kept:
            attrs[key] = kept
        else:
            attrs.pop(key, None)


def marks_on_layers(marks, indices: list[int]) -> list:
    """Measurement marks (and what else is drawn on one layer) after the stack
    keeps the layers ``indices``: a mark on one layer goes with it (to its new
    place), and goes when its layer goes; a mark on every layer stays."""
    new_place: dict[int, int] = {}
    for new_index, old_index in enumerate(indices):
        new_place.setdefault(int(old_index), new_index)
    kept = []
    for mark in marks:
        if not isinstance(mark, dict):
            kept.append(deepcopy(mark))
            continue
        layer = mark.get("layer")
        if layer is None or isinstance(layer, bool):
            kept.append(deepcopy(mark))
            continue
        try:
            old_index = int(layer)
        except (TypeError, ValueError, OverflowError):
            kept.append(deepcopy(mark))
            continue
        if old_index in new_place:
            kept.append({**deepcopy(mark), "layer": new_place[old_index]})
    return kept


def _validated_axis_values(
    values: tuple[int, int, int],
    maximums: tuple[int, int, int] | None,
    *,
    label: str,
) -> tuple[int, int, int]:
    if len(values) != 3:
        raise ValueError(f"{label} requires z, y, and x values.")
    axes = ("z", "y", "x")
    result = tuple(whole_number(value, f"{label} for {axis}") for value, axis in zip(values, axes))
    for index, value in enumerate(result):
        if value < 1:
            raise ValueError(f"{label} for {axes[index]} must be at least 1.")
        if maximums is not None and value > int(maximums[index]):
            raise ValueError(
                f"{label} for {axes[index]} cannot exceed "
                f"{int(maximums[index])}."
            )
    return result


def _aggregate_per_frame_metadata(
    attrs: dict[str, Any],
    *,
    original_size: int,
    groups: list[list[int]],
) -> None:
    if any(len(group) > 1 for group in groups):
        attrs.pop(COMPOSITE_METADATA_KEY, None)  # a mean of maps is none of them
    for name, entry in _layer_entries(attrs, original_size):
        # Images turned differently have no mean FoVRot (of 179.9 and -179.9
        # it was 0): all are kept, and Rotate by FoVRot says that they differ.
        # Nor have values in different units (a list of them) a mean.
        turned, units = _names_fov_rotation(name), entry.get("units")
        fields = _layer_fields(entry, original_size)
        if _one_a_layer(units, original_size):
            fields.append("units")  # they go with their values
            one_unit = [all(units[index] == units[group[0]] for index in group) for group in groups]
        else:
            one_unit = [not isinstance(units, (list, tuple))] * len(groups)
        for field in fields:
            entry[field] = [
                _aggregate_values([entry[field][index] for index in group], name, mean=same and not turned)
                for group, same in zip(groups, one_unit)
            ]


def _aggregate_values(values: list[Any], name: str, *, mean: bool = True) -> Any:
    """One for all; else their mean, or all of them where one of ``values`` is missing."""
    if mean and values and not any(number_is_missing(name, value) for value in values) and all(
        isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_))
        for value in values
    ):
        return float(np.mean(np.asarray(values, dtype=np.float64)))
    if values and all(_same_metadata(value, values[0]) for value in values[1:]):
        return deepcopy(values[0])
    if values and all(isinstance(value, dict) and "value" in value for value in values) and all(
        value.get("units") == values[0].get("units") for value in values[1:]
    ):
        # The entries of the frames of a DAT file: one entry, as they had.
        return {**deepcopy(values[0]), "value": _aggregate_values([value["value"] for value in values], name, mean=mean)}
    return deepcopy(values)


def _default_layer_labels(source_name: str, n_images: int) -> list[str]:
    if int(n_images) == 1:
        return [str(source_name)]
    return [
        f"{source_name}[{index}]"
        for index in range(int(n_images))
    ]


def _reindex_loaded_data_entry(entry, new_index: int):
    if isinstance(entry, tuple) and len(entry) >= 2:
        return (int(new_index), *deepcopy(entry[1:]))
    if isinstance(entry, list) and len(entry) >= 2:
        return [int(new_index), *deepcopy(entry[1:])]
    return deepcopy(entry)
