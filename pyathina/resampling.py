"""Resampling images that hold pixels without a value (NaN).

Interpolating across a NaN spreads it: a linear kernel to the pixels next
to it, a cubic spline (whose prefilter runs along whole rows and columns)
to the entire image. :func:`resample_with_gaps` keeps the gap local.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import ndimage

# A pixel counts as touched by a gap when the gap's weight in its
# interpolation is above this (0 for a kernel that lands on a pixel exactly).
_GAP_WEIGHT = 1e-9

Transform = Callable[[np.ndarray, int, bool], np.ndarray]


def nearest_fill(values: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    """``values`` with the ``invalid`` ones replaced by the nearest valid
    value (all of them invalid: zeros)."""
    if not np.any(invalid):
        return values
    if np.all(invalid):
        return np.zeros(values.shape, dtype=np.float64)
    indices = ndimage.distance_transform_edt(
        invalid, return_distances=False, return_indices=True
    )
    return values[tuple(indices)]


def spline_over_gaps(
    values: np.ndarray, invalid: np.ndarray, places, new_places, axis: int,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """``values`` (at the rising ``places`` along ``axis``) at ``new_places``,
    by a cubic spline along that axis through the valid ones of each trace
    alone. A trace without any comes out 0. ``progress`` may raise to cancel."""
    from scipy.interpolate import make_interp_spline

    moved = np.moveaxis(values, axis, 0)
    traces = moved.reshape(moved.shape[0], -1)
    result = np.zeros((new_places.size, traces.shape[1]), dtype=np.float64)
    # The traces with the same gaps together: one spline for all of them.
    gaps = np.packbits(np.moveaxis(invalid, axis, 0).reshape(traces.shape), axis=0)
    _patterns, which = np.unique(gaps, axis=1, return_inverse=True)
    order = np.argsort(which.ravel(), kind="stable")
    known = ~np.moveaxis(invalid, axis, 0).reshape(traces.shape)
    for done, alike in enumerate(np.split(order, np.flatnonzero(np.diff(which.ravel()[order])) + 1)):
        if progress is not None and done % 500 == 0:
            progress(0, 0)
        there = known[:, alike[0]]
        if there.any():
            through = make_interp_spline(places[there], traces[np.ix_(there, alike)], k=min(3, there.sum() - 1), axis=0)
            result[:, alike] = through(new_places)
    return np.moveaxis(result.reshape(new_places.size, *moved.shape[1:]), 0, axis)


def resample_with_gaps(image: np.ndarray, transform: Transform, order: int) -> np.ndarray:
    """``transform(values, order, is_mask)`` resamples an array with a
    spline of ``order``; ``is_mask`` says the values are a 0-to-1 mask (to
    be extended with 0 beyond the image). The image resampled, with NaN
    only where the interpolation used a pixel without a finite value:
    what those pixels (and, for a cubic spline, the ones next to them) reach
    is left out. A cubic spline runs on through them by their nearest
    neighbours' values. An image of finite values is resampled as it is.
    """
    values = np.asarray(image)
    if values.dtype.kind not in "fc":
        return transform(values, order, False)
    invalid = ~np.isfinite(values)
    if not invalid.any():
        return transform(values, order, False)
    values = values.astype(np.float64, copy=False)
    # (For a linear one 0: where rounding gives a gap a weight of 1e-12, a
    # bright neighbour's value in it would add to a weak pixel beside it.)
    filled = np.where(invalid, 0.0, values) if int(order) <= 1 else nearest_fill(values, invalid)
    result = np.array(transform(filled, order, False), dtype=np.float64)
    if invalid.all():
        result[...] = np.nan
        return result
    reach = invalid
    if int(order) > 1:
        # A cubic kernel takes in the pixels one further away.
        reach = ndimage.binary_dilation(
            invalid, structure=np.ones((3,) * invalid.ndim, dtype=bool)
        )
    weight = np.asarray(
        transform(reach.astype(np.float64), min(int(order), 1), True),
        dtype=np.float64,
    )
    result[weight > _GAP_WEIGHT] = np.nan
    return result
