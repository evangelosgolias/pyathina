"""STXM: optical density and element maps from transmission image stacks.

A scanning transmission X-ray microscope (STXM) records the intensity *I*
that passes the sample, pixel by pixel and energy by energy. By Beer–Lambert,
*I* = *I₀* e^(−μt), so the **optical density**

    OD = −ln(I / I₀) = μ t

grows with the absorption μ and the thickness t of the sample. *I₀* is the
intensity without sample. It comes from

* an ROI on an empty area of the same stack: its mean, energy by energy;
* a value;
* or another dataset: a spectrum with one value per energy (a saved 1D
  profile), an image of the same size, or a stack of the same shape.

An **element map** is the jump of the OD at the element's absorption edge,
OD(on-edge) − OD(pre-edge): the rest of the sample absorbs the two energies
about alike, so it cancels. Each side can average a few layers around the one
chosen. From a stack of intensities the map is −ln(I_on / I_pre): the same
jump up to a constant, ln(I₀_on / I₀_pre), the same for every pixel while each
side is one layer (the logarithm of an average is not the average of the
logarithms).

Results remember how they were made under ``STXM_METADATA_KEY``.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
import xarray as xr

from pyathina.energy_calibration import unlike_energies
from pyathina.formatting import no_unit
from pyathina.models import SAME_ENERGY, ImageStack, ev_in, layers_turned_round, paired_by_values, unit_scale

STXM_METADATA_KEY = "pyathina_stxm"
OD_KIND = "optical density"
MAP_KIND = "element map"
MAP_SOURCES = ("od", "intensities")
MAP_SOURCE_LABELS = {
    "od": "OD stack: OD(on) − OD(pre)",
    "intensities": "Intensities: −ln(I on / I pre)",
}
I0_SOURCES = ("roi", "value", "dataset")
I0_SOURCE_LABELS = {
    "roi": "ROI on an empty area",
    "value": "A value",
    "dataset": "A dataset",
}


def broadcast_i0(i0, shape) -> np.ndarray:
    """I₀ in the shape of a stack ``(layers, rows, columns)``: from a number,
    a spectrum (one value per layer, also as a stack of one pixel), an image
    ``(rows, columns)`` or a stack of that shape. By its axes as they are: a
    stack of 4 energies and one row is no image of 4 rows."""
    layers, rows, columns = (int(value) for value in shape)
    # No copy of a whole stack: a number or a spectrum is broadcast, and a
    # stack is read as it is (optical_density converts a layer at a time).
    reference = np.asarray(i0)
    if reference.size == 1:
        return np.broadcast_to(
            np.float64(reference.reshape(-1)[0]), (layers, rows, columns)
        )
    if reference.shape == (layers, rows, columns):
        return reference
    if reference.shape in ((1, rows, columns), (rows, columns)):
        image = np.asarray(reference, dtype=np.float64).reshape(1, rows, columns)
        return np.broadcast_to(image, (layers, rows, columns))
    if reference.shape in ((layers,), (layers, 1, 1)):
        spectrum = np.asarray(reference, dtype=np.float64).reshape(layers, 1, 1)
        return np.broadcast_to(spectrum, (layers, rows, columns))
    raise ValueError(
        f"I₀ has the shape {tuple(reference.shape)}; it needs one value, "
        f"{layers} values (one per layer), an image of {columns} × {rows} "
        "pixels or a stack of that size."
    )


def _half_steps(layers: np.ndarray, is_energy: bool) -> np.ndarray:
    """How far off a value may be to be still that of each layer: half the
    smaller step beside it, and never more than half the median step (alone,
    that was five of the fine steps over an edge), or than what a monochromator
    can tell apart (0.07 eV at 700 eV) where that is more: with most energies
    measured twice the median step is 0. In a scan that is no more than half
    its largest step, or the next layer of a fine one passed. Layers so near
    each other, or by a tenth of the mean step, are one energy as it was read
    back (so is a single layer's); more of them in a row are a scan in fine steps
    (four fifths of its steps are no larger: some may be such pairs, or a gap)."""
    if layers.size == 1:
        return np.maximum(SAME_ENERGY * np.abs(layers), 1e-9)
    steps = np.abs(np.diff(layers))
    most, same = 0.5 * float(np.median(steps)), 0.0
    if is_energy:
        same = SAME_ENERGY * float(np.max(np.abs(layers)))
        if float(np.ptp(layers)) > same:  # (else one energy, read back)
            same = min(same, 0.5 * float(np.max(steps)))
        most = max(most, same)
    same = max(same, 0.1 * float(np.ptp(layers)) / steps.size)
    allowed = np.full(layers.size, most)
    beside = np.concatenate([[np.inf], steps, [np.inf]])
    starts = np.append(0, np.flatnonzero(steps > same) + 1)
    for start, end in zip(starts, np.append(starts[1:], layers.size)):
        one = np.ptp(layers[start:end]) <= same
        step = min(beside[start], beside[end]) if one else float(np.percentile(steps[start : end - 1], 80))
        allowed[start:end] = min(most, 0.5 * step)
    # (Just below: half a step off, a value is as near to the next layer.)
    return np.maximum(allowed * (1.0 - 1e-9), 1e-9)


def match_i0_spectrum(
    values, energies, units: str, stack: ImageStack, what: str = "I₀ spectrum", *, name: str = ""
) -> np.ndarray:
    """An I₀ spectrum in the order of the stack's layers. When the spectrum
    and the stack both give energies in one unit (meV, eV, keV are converted),
    they must agree (a spectrum running the other way is reversed); otherwise
    the values are taken in order. ValueError, which calls the spectrum
    ``what``, when the energies differ or one is missing (they were taken in
    order then, also when they ran opposite ways), or when its axis, by its
    ``name``, has binding energies and the stack kinetic ones, or the other
    way round."""
    values = np.asarray(values, dtype=np.float64).ravel()
    z_units = str(stack.axis_units("z") or "").strip()
    units = str(units or "").strip()
    scale = unit_scale(units, z_units)
    if energies is None or not z_units or z_units == "index" or scale is None:
        return values
    given = np.asarray(energies, dtype=np.float64).ravel()
    energies = given * scale
    layers = np.asarray(stack.z_coords, dtype=np.float64).ravel()
    if energies.size != values.size or layers.size != values.size or not layers.size:
        return values
    if layers.size == 1 and (ev_in(z_units) is None or not np.isfinite(layers[0])):
        return values  # (two times, say, are never the same; or not known)
    unlike = unlike_energies(name, stack.axis_label("z"))
    if unlike is not None:  # equal numbers are other energies
        raise ValueError(
            f"The {what} is over {unlike[0]}, the stack over {unlike[1]}: use one over the stack's energies."
        )
    for whose, theirs in ((f"The {what}", energies), ("The stack", layers)):
        if not np.all(np.isfinite(theirs)):
            raise ValueError(
                f"{whose} has no {'value' if ev_in(z_units) is None else 'energy'} for layer "
                f"{int(np.argmin(np.isfinite(theirs)))}: give its axis all of them first (Change Scaling…)."
            )
    allowed = _half_steps(layers, ev_in(z_units) is not None)
    if np.all(np.abs(energies - layers) <= allowed):
        return values
    turned = layers_turned_round(energies, z_units)
    if np.all(np.abs(energies[turned] - layers) <= allowed):
        return values[turned].copy()
    if layers.size == 1:
        raise ValueError(
            f"The {what} is at {given[0]:.6g} {units}, the image at {layers[0]:.6g} {z_units}: "
            "use one recorded at the image's energy."
        )
    apart = int(np.argmax(np.abs(energies - layers)))
    raise ValueError(
        f"The {what} runs from {given[0]:.6g} to {given[-1]:.6g} "
        f"{units}, the stack from {layers[0]:.6g} to {layers[-1]:.6g} "
        f"{z_units} (layer {apart}: {given[apart]:.6g} {units} and "
        f"{layers[apart]:.6g} {z_units}): use one recorded at the stack's "
        f"{'values' if ev_in(z_units) is None else 'energies'}."
    )


def energies_apart(energies, units: str, others, other_units: str, names, what: str = "layer") -> str:
    """Where two energy scans that are put together by number, ``others`` in
    the order in which they are taken, are not at one energy by the measure of
    :func:`match_i0_spectrum`: "layer 7 is at 707 eV in plus and at 708 eV in
    minus". "" where they agree or their axes do not tell: other quantities
    (times are never the same twice), one energy measured again and again (as
    images before an edge, to divide those at it by), other lengths."""
    if ev_in(units) is None or ev_in(other_units) is None:
        return ""
    here, given = (np.asarray(values, dtype=np.float64).ravel() for values in (energies, others))
    there = given * unit_scale(other_units, units)
    if here.size != there.size or not (paired_by_values(here, units) and paired_by_values(there, units)):
        return ""
    apart = np.abs(there - here) > _half_steps(here, True)
    if not apart.any():
        return ""
    first = int(np.argmax(apart))  # (where an image was lost, not the widest step after it)
    return (
        f"{what} {first} is at {here[first]:.6g} {units} in {names[0]} "
        f"and at {given[first]:.6g} {other_units} in {names[1]}"
    )


def layers_apart(stack: ImageStack, other: ImageStack, names) -> str:
    """:func:`energies_apart` of the layers of two stacks as
    ImageStack.along(layers=True) puts them together. (Binding and kinetic
    energies are other numbers in one scan: those do not tell.) Or that their
    units do not go together, mT and T, so that the numbers alone pair them."""
    if unlike_energies(stack.axis_label("z"), other.axis_label("z")) is not None:
        return ""
    units = [one.axis_units("z").strip() for one in (stack, other)]
    if stack.n_images == other.n_images > 1 and not any(map(no_unit, units)) and unit_scale(*units) is None:
        return f"the layers are in {units[0]} in {names[0]} and in {units[1]} in {names[1]}, and are paired by their number"
    there = other.z_coords[other.layers_along(stack)]
    return energies_apart(stack.z_coords, stack.axis_units("z"), there, other.axis_units("z"), names)


def optical_density(intensity, i0) -> tuple[np.ndarray, int]:
    """OD = −ln(I/I₀) of a stack, as float32, and the number of pixels where
    I or I₀ is not positive: their OD is NaN (no value)."""
    data = np.asarray(intensity)
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3:
        raise ValueError("The optical density needs an image or a stack.")
    reference = broadcast_i0(i0, data.shape)
    od = np.empty(data.shape, dtype=np.float32)
    bad = 0
    for index in range(data.shape[0]):  # a layer at a time: less memory
        layer = np.asarray(data[index], dtype=np.float64)
        level = np.asarray(reference[index], dtype=np.float64)
        valid = np.isfinite(layer) & np.isfinite(level) & (layer > 0) & (level > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = -np.log(layer / level)
        values[~valid] = np.nan
        bad += int(np.count_nonzero(~valid & np.isfinite(layer)))
        od[index] = values
    return od, bad


def layers_of_few_counts(intensity, i0) -> int:
    """The number of layers on which more than a twentieth of the pixels
    hold fewer than 25: photon counts so low that their mean OD is too high
    by 1/(2N), 0.02 and more. Pixels at 0 have no OD (a masked border, or
    corners cut off). Not those of a stack divided by its I₀ already (an I₀
    below 5 is no count)."""
    data = np.asarray(intensity)
    data = data[None] if data.ndim == 2 else data
    reference = broadcast_i0(i0, data.shape)
    layers = 0
    for layer, level in zip(data, reference):
        known = np.isfinite(layer)
        few = np.count_nonzero((layer > 0) & (layer < 25))
        if few > 0.05 * np.count_nonzero(known):
            level = level[np.isfinite(level)]
            layers += bool(level.size and np.median(level) >= 5)
    return layers


def i0_from_mask(intensity, mask) -> np.ndarray:
    """I₀ from an empty area: the mean of the pixels in ``mask``, layer by
    layer."""
    data = np.asarray(intensity)
    if data.ndim == 2:
        data = data[None]
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != tuple(data.shape[-2:]):
        raise ValueError("The ROI belongs to an image of another size.")
    if not mask.any():
        raise ValueError("The ROI holds no pixels.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.array(
            [np.nanmean(np.asarray(layer, dtype=np.float64)[mask]) for layer in data]
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("The ROI has no values on some layers.")
    return values


def layer_range(index: int, width: int, count: int) -> tuple[int, int]:
    """First and last layer (inclusive) of ``index`` ± ``width``, kept inside
    a stack of ``count`` layers."""
    first = max(0, int(index) - max(0, int(width)))
    last = min(int(count) - 1, int(index) + max(0, int(width)))
    return first, last


def element_map(
    data, pre: int, on: int, width: int = 0, *, intensities: bool = False
) -> np.ndarray:
    """OD(on-edge) − OD(pre-edge) of an OD stack; each side is the mean of
    its layer ± ``width`` layers. With ``intensities`` the stack holds
    intensities and the map is −ln(I_on / I_pre). A pixel without a value, or
    with intensities without light, on one of the layers used has none in the
    map: the mean of the others is that of other energies, and where no light
    came through at the peak the sample looked thin."""
    data = np.asarray(data)
    if data.ndim != 3 or data.shape[0] < 2:
        raise ValueError("An element map needs a stack of at least two layers.")
    count = int(data.shape[0])
    for name, index in (("pre-edge", pre), ("on-edge", on)):
        if not 0 <= int(index) < count:
            raise ValueError(
                f"The {name} layer {int(index)} is outside the stack (0–{count - 1})."
            )
    if int(pre) == int(on):
        raise ValueError("Pick different layers for the pre-edge and the on-edge.")
    pre_first, pre_last = layer_range(int(pre), width, count)
    on_first, on_last = layer_range(int(on), width, count)
    if pre_first <= on_last and on_first <= pre_last:
        raise ValueError(
            f"The pre-edge layers ({pre_first}–{pre_last}) and the on-edge "
            f"layers ({on_first}–{on_last}) overlap: pick layers further "
            "apart or a smaller ±."
        )

    def mean(index: int) -> np.ndarray:
        first, last = layer_range(index, width, count)
        layers = np.asarray(data[first:last + 1], dtype=np.float64)
        values = np.mean(layers, axis=0)
        return np.where(np.all(layers > 0, axis=0), values, np.nan) if intensities else values

    on_values, pre_values = mean(int(on)), mean(int(pre))
    if not intensities:
        return (on_values - pre_values).astype(np.float32)
    return -np.log(on_values / pre_values).astype(np.float32)


def layer_text(stack: ImageStack, index: int) -> str:
    """A layer's energy (z value and unit, ``708 eV``), or its number."""
    units = str(stack.axis_units("z") or "").strip()
    if units in {"", "index"}:
        return f"layer {int(index)}"
    return f"{stack.z_value(int(index)):.6g} {units}"


def stxm_record(stack: ImageStack | None) -> dict | None:
    """How a dataset was made here (``STXM_METADATA_KEY``), or None."""
    if stack is None:
        return None
    record = stack.data_array.attrs.get(STXM_METADATA_KEY)
    return record if isinstance(record, dict) else None


def is_optical_density(stack: ImageStack | None) -> bool:
    record = stxm_record(stack)
    return record is not None and record.get("kind") == OD_KIND


def _record(kind: str, **details: Any) -> dict:
    return {
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **details,
    }


def od_stack(stack: ImageStack, i0, *, i0_record: dict) -> tuple[ImageStack, int]:
    """The optical density of ``stack`` as a new stack with the same axes,
    and the number of pixels without a value."""
    od, bad = optical_density(stack.data, i0)
    source = stack.data_array
    attrs = dict(source.attrs)
    attrs.update(long_name="optical density", units="")
    attrs[STXM_METADATA_KEY] = _record(
        OD_KIND, i0=dict(i0_record), pixels_without_value=int(bad)
    )
    data_array = xr.DataArray(
        od,
        dims=source.dims,
        coords={axis: source.coords[axis].copy(deep=True) for axis in source.dims},
        attrs=attrs,
        name=source.name,
    )
    return ImageStack.from_xarray(data_array, name=f"{stack.name}_od"), bad


def element_map_stack(
    stack: ImageStack, pre: int, on: int, width: int = 0, *, source: str = "od"
) -> ImageStack:
    """The element map of ``stack`` (an OD stack, or with ``source`` =
    "intensities" a stack of intensities) as a one-layer stack at the
    on-edge energy."""
    intensities = source == "intensities"
    values = element_map(stack.data, pre, on, width, intensities=intensities)
    source = stack.data_array
    count = stack.n_images
    pre_first, pre_last = layer_range(pre, width, count)
    on_first, on_last = layer_range(on, width, count)
    attrs = dict(source.attrs)
    attrs.update(long_name="OD difference", units="")
    attrs[STXM_METADATA_KEY] = _record(
        MAP_KIND,
        source="intensities" if intensities else "od",
        pre_edge={
            "layer": int(pre),
            "z": float(stack.z_value(pre)),
            "layers": [pre_first, pre_last],
        },
        on_edge={
            "layer": int(on),
            "z": float(stack.z_value(on)),
            "layers": [on_first, on_last],
        },
        average_width=int(width),
        z_units=str(stack.axis_units("z") or ""),
    )
    z = source.coords["z"]
    data_array = xr.DataArray(
        values[None],
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                np.array([float(stack.z_value(on))]), dims=("z",), attrs=dict(z.attrs)
            ),
            "y": source.coords["y"].copy(deep=True),
            "x": source.coords["x"].copy(deep=True),
        },
        attrs=attrs,
        name=source.name,
    )
    return ImageStack.from_xarray(data_array, name=f"{stack.name}_map")
