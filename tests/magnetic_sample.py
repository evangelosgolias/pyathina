"""XMCD images whose magnetization is known, for the tests of the magnetization
map. Nothing here is taken from pyathina's own calculation: the light is a
vector that goes down onto the surface, and the XMCD is the part of the
magnetization along it.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy import ndimage

from pyathina.models import ImageStack

SIGNAL = 0.05  # the XMCD of a pixel magnetized along the light


def apart(first, second) -> np.ndarray:
    """From the second direction to the first, -180 to 180 degrees."""
    return (np.asarray(first, dtype=np.float64) - second + 180.0) % 360.0 - 180.0


def film(direction, size=1.0, out=0.0, shape=(96, 96)) -> np.ndarray:
    """The magnetization (3 x pixels: to the right, up on the image, out of the
    surface) of a film along ``direction`` (degrees: a number, or an image)."""
    way = np.radians(np.broadcast_to(direction, shape))
    return np.stack([size * np.cos(way), size * np.sin(way), np.broadcast_to(np.asarray(out, dtype=float), shape)])


def quarters(first: float = 10.0, size: int = 96) -> np.ndarray:
    """Directions of four domains, one in each quarter of an image."""
    return first + 90.0 * np.repeat(np.repeat(np.array([[1, 0], [2, 3]]), size // 2, 0), size // 2, 1)


def xmcd_images(directions, m: np.ndarray, *, grazing=16.0, along=True, noise=0.004, smooth=0.0, seed=0) -> np.ndarray:
    """The XMCD images of the magnetization ``m`` with the light along each of
    the ``directions``; ``noise``: a number, or an image; ``smooth``: over so
    many pixels (sigma) the noise was smoothed."""
    rng, images = np.random.default_rng(seed), []
    for direction in directions:
        way, down = np.radians(direction), np.radians(grazing)
        ray = np.array([np.cos(down) * np.cos(way), np.cos(down) * np.sin(way), -np.sin(down)])
        own = rng.normal(size=m.shape[1:])
        if smooth:
            own = ndimage.gaussian_filter(own, smooth)
            own /= own.std()
        images.append(SIGNAL * np.tensordot(ray, m, 1) * (1.0 if along else -1.0) + noise * own)
    return np.array(images, dtype=np.float32)


def stack_of(images, name: str = "Co_xmcd", z=None, unit: str = "index", *, x=None, y=None, **attrs) -> ImageStack:
    """Images as a dataset with pixels of 10 nm; ``z``: the values of its
    layers, in ``unit``; ``x`` and ``y``: other axes than 0, 0.01, 0.02 … µm."""
    images = np.asarray(images)
    axis = lambda values, count: 0.01 * np.arange(count) if values is None else np.asarray(values, dtype=float)
    return ImageStack.from_xarray(xr.DataArray(
        images, dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                np.arange(len(images)) if z is None else np.asarray(z, dtype=float), dims=("z",), attrs={"units": unit}
            ),
            "y": xr.DataArray(axis(y, images.shape[1]), dims=("y",), attrs={"units": "µm"}),
            "x": xr.DataArray(axis(x, images.shape[2]), dims=("x",), attrs={"units": "µm"}),
        }, attrs=attrs,
    ), name=name)
