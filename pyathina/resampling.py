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


def resample_with_gaps(image: np.ndarray, transform: Transform, order: int) -> np.ndarray:
    """``transform(values, order, is_mask)`` resamples an array with a
    spline of ``order``; ``is_mask`` says the values are a 0-to-1 mask (to
    be extended with 0 beyond the image). The image resampled, with NaN
    only where the interpolation used a pixel without a finite value:
    those pixels are filled from their nearest neighbours for the spline,
    and what they (and, for a cubic spline, the pixels next to them) reach
    is left out. An image of finite values is resampled as it is.
    """
    values = np.asarray(image)
    if values.dtype.kind not in "fc":
        return transform(values, order, False)
    invalid = ~np.isfinite(values)
    if not invalid.any():
        return transform(values, order, False)
    filled = nearest_fill(values.astype(np.float64, copy=False), invalid)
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
