"""A made-up sample whose magnetization is known, and the images that a
microscope takes of it at several azimuths: for the tests of the magnetization
map. Nothing here is taken from pyathina's own calculation.

The light and the camera stand still in the lab, the sample turns between them:
at the azimuth a, a vector v of the sample points along turn(a) v in the lab.
The image is brighter in w1 and darker in w2 by the XMCD, which is the part of
the magnetization along the light. The camera shows the lab flipped top to
bottom and turned by its FoVRot (athina's rule, pyathina.image_frame).

Vectors are (x to the right, y up); the arrays of an image have row 0 at the
top, as a window shows them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import xarray as xr
from scipy import ndimage

from pyathina.models import ImageStack

SIGNAL = 0.05  # the XMCD of a pixel magnetized along the light
FLIP = np.diag([1.0, -1.0])


def turn(angle: float) -> np.ndarray:
    t = np.radians(angle)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def apart(first, second) -> np.ndarray:
    """From the second direction to the first, -180 to 180 degrees."""
    return (np.asarray(first, dtype=np.float64) - second + 180.0) % 360.0 - 180.0


class Sample:
    """A film of domains, with grains, dark marks and bare pads (places without
    magnetism) on it, on a grid twice as wide as an image."""

    def __init__(
        self, seed: int, size: int = 256, *, directions=(45, 135, -45, -135), up: float = 0.0, grains: float = 0.03,
        marks: int = 8, pads: bool = True, domains: int = 200,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.size, n = size, 2 * size
        row, column = np.mgrid[:n, :n].astype(float)
        middle = (n - 1) / 2
        self.right, self.above = column - middle, middle - row
        grain = ndimage.gaussian_filter(rng.normal(size=(n, n)), 1.4)
        bright = 1.0 + grains * grain / grain.std()
        for _ in range(marks):
            x, y = rng.uniform(-0.45, 0.45, 2) * size
            bright[np.hypot(self.right - x, self.above - y) < rng.uniform(2.0, 4.5)] *= 0.55
        # Domains: every pixel belongs to the nearest of some points.
        points, nearest = rng.uniform(0, n, (domains, 2)), np.full((n, n), np.inf)
        which = np.zeros((n, n), int)
        for k, (a, b) in enumerate(points):
            far = (row - a) ** 2 + (column - b) ** 2
            which[far < nearest], nearest = k, np.minimum(nearest, far)
        way = np.radians(rng.choice(directions, domains))
        out = np.where(rng.random(domains) < up, rng.choice([-1.0, 1.0], domains), 0.0)
        m = np.stack([np.cos(way) * (out == 0), np.sin(way) * (out == 0), out])[:, which]
        self.bare = np.zeros((n, n), bool)
        for x, y in ((0.0, 0.0), (0.28, 0.2), (-0.3, -0.16), (0.04, -0.32)) if pads else ():
            self.bare |= np.maximum(abs(self.right - x * size), abs(self.above - y * size)) < 0.06 * size
        self.m = np.stack([ndimage.gaussian_filter(one * ~self.bare, 1.0) for one in m])
        self.bright = ndimage.gaussian_filter(bright, 0.8)
        steep = sum(np.hypot(*np.gradient(one)) for one in self.m)
        self.inside = ndimage.binary_erosion(steep < 0.02, iterations=2)  # of a domain, away from its walls

    def at(self, values: np.ndarray, places: np.ndarray, order: int = 1) -> np.ndarray:
        """``values`` at places (2 x N) of the sample, from its middle."""
        middle = (2 * self.size - 1) / 2
        return ndimage.map_coordinates(
            values.astype(float), [middle - places[1], middle + places[0]], order=order, mode="nearest"
        )


@dataclass
class Series:
    """The images as the camera gives them, and what is true of them."""

    w1: np.ndarray
    w2: np.ndarray
    m: np.ndarray  # (3, rows, columns): in the lab, on image 1 as the lab sees it (flipped)
    inside: np.ndarray  # of a domain, on the same
    bare: np.ndarray
    marked: np.ndarray  # where the dark marks are
    azimuths: np.ndarray  # as they were
    places: list = field(default_factory=list)  # (matrix, shift) from image 1 to each one, both flipped

    @property
    def direction(self) -> np.ndarray:
        """The direction of the magnetization, empty where it is not in the plane."""
        flat = self.inside & (np.hypot(self.m[0], self.m[1]) > 0.9)
        return np.where(flat, np.degrees(np.arctan2(self.m[1], self.m[0])), np.nan)

    def rectangles(self, most: int = 1) -> tuple:
        """Squares on the bare pads, in pixels of w1 as the camera gives it."""
        parts, count = ndimage.label(ndimage.binary_erosion(self.bare, iterations=3))
        size = self.bare.shape[0]
        found = []
        for k in range(1, count + 1):
            row, column = (int(round(one)) for one in ndimage.center_of_mass(parts == k))
            if np.hypot(row - size / 2, column - size / 2) < 0.4 * size:
                half = int(0.03 * size)
                found.append((column - half, size - 1 - row - half, 2 * half + 1, 2 * half + 1))
        return tuple(sorted(found, key=lambda one: np.hypot(one[0] - size / 2, one[1] - size / 2))[:most])


def series(
    sample: Sample, azimuths, seed: int = 1, *, light: float = 30.0, grazing: float = 16.0, fov_rotation: float = 25.0,
    anticlockwise: bool = True, along: bool = True, electrons: float = 20000.0, shift: float = 6.0, lens: float = 0.005,
    drift: float = 1.0, flux: float = 0.015, slope=(0.0, 0.0), spot: float = 0.5, spot_goes_along: bool = False,
    dirt: float = 0.0, rim: float = 0.0, shadow: float = 0.0, relief: float = 0.0, exchanged=(), contrast=None,
    other: Sample | None = None, elsewhere=(), wrong: float = 0.5,
) -> Series:
    """The images of ``sample`` at these ``azimuths`` (degrees, each really up
    to about ``wrong`` off). ``drift``: pixels between the helicities; ``flux``:
    how unlike bright these are; ``slope``: of the XMCD from the middle of the
    camera to its edge; ``spot``: how uneven the light is, which stays where it
    is or goes along with the drift; ``dirt`` on the detector; ``rim``: the
    radius of a round field of view, in parts of the image; ``shadow``: the
    length of the shadows behind the marks (pixels); ``relief``: what is bright
    is high, so its side towards the light is brighter and the other darker, as
    if the image were shifted by so many pixels; ``exchanged``: images with
    the helicities the wrong way round; ``contrast``: of each image;
    ``elsewhere``: images that show the ``other`` sample."""
    rng = np.random.default_rng(seed)
    size = sample.size
    middle = (size - 1) / 2
    row, column = np.mgrid[:size, :size].astype(float)
    seen = np.stack([column - middle, middle - row]).reshape(2, -1)
    # The light goes along it, down onto the surface: only its part along m counts.
    up = np.radians(grazing)
    ray = np.array([np.cos(up) * np.cos(np.radians(light)), np.cos(up) * np.sin(np.radians(light)), -np.sin(up)])
    beam = lambda at: np.exp(-spot * ((at[0] - 0.1 * size) ** 2 + (at[1] + 0.08 * size) ** 2) / (size / 2) ** 2)
    dust = np.ones(seen.shape[1])
    for x, y in rng.uniform(-size / 2, size / 2, (15 if dirt else 0, 2)):
        dust *= 1.0 - dirt * np.exp(-((seen[0] - x) ** 2 + (seen[1] - y) ** 2) / 6.0)
    camera = turn(fov_rotation) @ FLIP  # from the lab to its image
    sense = 1.0 if anticlockwise else -1.0
    w1, w2, places, real = [], [], [], []
    for i, azimuth in enumerate(azimuths):
        real.append(azimuth + (rng.normal() * wrong if i else 0.0))
        turned = turn(sense * real[-1])
        bent = np.eye(2) + (rng.normal(size=(2, 2)) * lens if i else 0.0)
        moved = rng.uniform(-shift, shift, 2) if i else np.zeros(2)
        apart_by = rng.uniform(-drift, drift, 2)
        one = other if i in elsewhere else sample
        images = []
        for helicity, sign in enumerate((1.0, -1.0)):
            off = apart_by if helicity else np.zeros(2)
            at = np.linalg.inv(bent @ camera @ turned) @ (seen - (moved + off)[:, None])
            m = np.stack([one.at(part, at) for part in one.m])
            in_lab = np.concatenate([turned @ m[:2], m[2:]])
            xmcd = SIGNAL * (ray @ in_lab) * (1.0 if along else -1.0) * (1.0 if contrast is None else contrast[i])
            xmcd = xmcd * (-1.0 if i in exchanged else 1.0) + (slope[0] * seen[0] + slope[1] * seen[1]) / (size / 2)
            bright = one.at(one.bright, at)
            if shadow:  # behind each mark, away from the light, whatever way the sample is turned
                back = np.linalg.inv(turned) @ ray[:2] / np.cos(up)
                dark = np.min([one.at(one.bright, at - back[:, None] * step) for step in np.arange(1.0, shadow + 1.0)], axis=0)
                bright = bright * np.where(dark < 0.75, 0.75, 1.0)
            if relief:
                along_light = (np.linalg.inv(turned) @ ray[:2] / np.cos(up))[:, None]
                bright = bright + relief * (one.at(one.bright, at + along_light) - one.at(one.bright, at - along_light)) / 2.0
            light_there = beam(seen - off[:, None] if spot_goes_along else seen) * dust
            if rim:
                light_there = light_there * 0.5 * (1.0 + np.tanh((rim * size - np.hypot(*seen)) / 0.7))
            if helicity:
                light_there = light_there * (1.0 + flux * rng.normal())
            counted = electrons * bright * light_there * (1.0 + sign * xmcd)
            images.append((counted + rng.normal(size=counted.size) * np.sqrt(counted + 4.0)).reshape(size, size))
        w1.append(images[0])
        w2.append(images[1])
        places.append((FLIP @ bent @ camera @ turned, FLIP @ moved))
    first, at_first = places[0]
    back = np.linalg.inv(first)
    where = back @ (seen - at_first[:, None])  # of the sample, on the flipped image 1
    square = (size, size)
    m = np.stack([sample.at(part, where) for part in sample.m])
    in_lab = np.concatenate([turn(sense * real[0]) @ m[:2], m[2:]]).reshape(3, *square)
    return Series(
        np.array(w1, np.float32), np.array(w2, np.float32), in_lab,
        sample.at(sample.inside, where, 0).reshape(square) > 0.5, sample.at(sample.bare, where).reshape(square) > 0.99,
        sample.at(sample.bright, where).reshape(square) < 0.75, np.array(real),
        [(one @ back, there - one @ back @ at_first) for one, there in places],
    )


def stack_of(images, name: str = "w1", z=None, unit: str = "index", *, x=None, y=None, **attrs) -> ImageStack:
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
