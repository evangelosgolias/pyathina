"""A curve of two datasets, Y over X, and curves by interpolation: ``Display y
vs x`` and ``Interpolate2`` in the Igor console, **Plot Y vs X** in the Data
Browser. The result is a curve as any other, with x as its axis."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import xarray as xr

from pyathina.analysis import PROFILE_OPERATION_METADATA_KEY
from pyathina.stxm import energies_apart

Y_VS_X = "y_vs_x"  # the operation in the record of such a curve


def curve_name(y_name: str, x_name: str) -> str:
    return f"{y_name}_vs_{x_name}"


def is_y_vs_x(attrs) -> bool:
    record = attrs.get(PROFILE_OPERATION_METADATA_KEY)
    return isinstance(record, dict) and record.get("operation") == Y_VS_X


def curve_over(y, x) -> tuple[xr.DataArray, str]:
    """The values of the dataset ``y`` over those of ``x`` (items with a name
    and a profile), point by point in their order, and a note: points without
    an x are left out; the two were recorded over other energies. ValueError
    when the two make no curve."""
    for item in (y, x):
        if item.profile is None:
            raise ValueError(f"{item.name} is no curve but an image or a stack")
    if y.profile.size != x.profile.size:
        raise ValueError(f"{y.name} has {y.profile.size} points and {x.name} {x.profile.size}: each point needs its x")
    if np.iscomplexobj(x.profile.values):
        raise ValueError(f"{x.name} is complex: take its real part or its magnitude for x")
    places = np.asarray(x.profile.values, dtype=np.float64)
    there = np.isfinite(places)
    if not there.any():
        raise ValueError(f"{x.name} has no value")
    attrs = {key: deepcopy(y.profile.attrs[key]) for key in ("units", "long_name") if key in y.profile.attrs}
    attrs[PROFILE_OPERATION_METADATA_KEY] = {
        "operation": Y_VS_X,
        "input_profiles": [
            {"variable": variable, "item_id": item.item_id, "name": item.name} for variable, item in (("y", y), ("x", x))
        ],
    }
    axis = {"long_name": x.name, "units": str(x.profile.attrs.get("units", "") or "")}
    curve = xr.DataArray(
        np.array(y.profile.values)[there], dims=("x",), coords={"x": ("x", places[there], axis)}, attrs=attrs
    )
    left_out = int(places.size - there.sum())
    energies, others = ((axis.values, str(axis.attrs.get("units", ""))) for axis in (_axis(y), _axis(x)))
    apart = energies_apart(*energies, *others, (y.name, x.name), "point")
    notes = [
        f"{left_out} point(s) without an x left out" if left_out else "",
        f"note: {apart}" if apart else "",
    ]
    return curve, "; ".join(filter(None, notes))


def _axis(item) -> xr.DataArray:
    return item.profile[item.profile.dims[0]]  # its positions where it has no values


def interpolated(xs, ys, at, *, spline: bool, natural: bool = False) -> np.ndarray:
    """``ys`` over ``xs`` at the places ``at``: straight lines, or a cubic
    ``spline`` whose ends go on as the first and the last two points
    (``natural``: whose ends are straight), as Igor's Interpolate2. The points
    need no order; those without a value do not count, and those at one x count
    with their mean. NaN outside of them."""
    xs, ys = (np.asarray(values, dtype=np.float64) for values in (xs, ys))
    good = np.isfinite(xs) & np.isfinite(ys)
    places, which = np.unique(xs[good], return_inverse=True)
    if places.size < 2:
        raise ValueError("an interpolation needs values at two different x")
    values = np.bincount(which, weights=ys[good]) / np.bincount(which)
    at = np.asarray(at, dtype=np.float64)
    if spline:
        from scipy.interpolate import CubicSpline

        slopes = np.diff(values) / np.diff(places)
        ends = "natural" if natural else ((1, slopes[0]), (1, slopes[-1]))
        found = CubicSpline(places, values, bc_type=ends)(at)
    else:
        found = np.interp(at, places, values)
    return np.where((at >= places[0]) & (at <= places[-1]), found, np.nan)
