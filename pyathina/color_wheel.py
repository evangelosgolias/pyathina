"""A color wheel: a cyclic colormap folded around a circle, as a key for
maps of angles (domain or axis directions). It is a drawing object over the
image (pyathina.drawing, kind ``"colorwheel"``); this module computes it.

Each direction on the wheel has the color of the value equal to that
direction: angles are counted anticlockwise from the right, in degrees, and
the span from the first to the last value is one period. For -90…90 the
period is 180°, so every color appears twice, on opposite sides, as an
axis (θ and θ + 180°) should; for 0…360 it appears once.

That is the image frame: the map's angles are directions on the image. A
map of lab angles shown on the image as the camera took it (frame
``"camera"``) is mirrored and turned by FoVRot against the lab: a value φ
lies along the direction FoVRot − φ, so the wheel shows at each direction ψ
the color of FoVRot − ψ.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PyQt6.QtGui import QImage

WHEEL_RADIUS = 40.0  # screen pixels, a new wheel
FRAMES = ("image", "camera")
WHEEL_MARGIN = 14.0  # a new wheel, from the visible image's top-right corner
_RENDER_SCALE = 4  # sharp when copied at a larger size
_MAX_RENDER = 1024  # pixels across, at most


def wheel_values(
    directions: np.ndarray, first: float, last: float
) -> np.ndarray:
    """The value shown at each direction (degrees, anticlockwise from the
    right): the direction itself, folded into ``first``…``last``."""
    first, last = float(first), float(last)
    period = last - first
    return first + np.mod(np.asarray(directions, dtype=np.float64) - first, period)


def direction_values(
    directions: np.ndarray,
    first: float,
    last: float,
    frame: str = "image",
    fov_rotation: float = 0.0,
) -> np.ndarray:
    """The value shown at each screen direction (degrees, anticlockwise
    from the right), folded into ``first``…``last``: the direction itself
    in the image frame, FoVRot − direction in the camera frame."""
    directions = np.asarray(directions, dtype=np.float64)
    if frame == "camera":
        directions = float(fov_rotation) - directions
    return wheel_values(directions, first, last)


def value_directions(value: float, frame: str = "image", fov_rotation: float = 0.0) -> float:
    """The screen direction (degrees, anticlockwise from the right) of a
    value: the inverse of direction_values (and the same mirror: a
    direction's value's direction is the direction)."""
    return float(fov_rotation) - float(value) if frame == "camera" else float(value)


def check_wheel_range(first: float, last: float) -> None:
    """Raise ValueError unless ``first``…``last`` can be a wheel's period."""
    first, last = float(first), float(last)
    if not (np.isfinite(first) and np.isfinite(last)):
        raise ValueError("The first and last values must be numbers.")
    if not 0.0 < last - first <= 360.0:
        raise ValueError(
            "The last value must be above the first by at most 360 "
            "(one turn of the wheel)."
        )


def lut_colors(color_source, values: np.ndarray) -> np.ndarray:
    """RGB (uint8) of ``values`` as the image shows them: ``color_source``
    is the image's HistogramLUTItem (its lookup table and levels). Without
    one, gray from the lowest value to the highest."""
    values = np.asarray(values, dtype=np.float64)
    if color_source is None:
        lut = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
    else:
        lut = color_source.getLookupTable(n=512, alpha=False)
        lut = np.asarray(lut, dtype=np.uint8)[:, :3]
        low, high = (float(v) for v in color_source.getLevels())
    span = high - low if high != low else 1.0
    fraction = np.clip((values - low) / span, 0.0, 1.0)
    index = np.minimum((fraction * len(lut)).astype(int), len(lut) - 1)
    return lut[index]


def render_wheel(
    radius: float,
    first: float,
    last: float,
    colors: Callable[[np.ndarray], np.ndarray],
    frame: str = "image",
    fov_rotation: float = 0.0,
) -> QImage:
    """The wheel for ``first``…``last``, ``radius`` screen pixels, as an
    RGBA image drawn at a few times that size (transparent outside the
    circle); ``colors`` gives the RGB (uint8) of values; ``frame`` and
    ``fov_rotation`` as for direction_values."""
    across = 2.0 * float(radius)
    scale = max(1.0, min(float(_RENDER_SCALE), _MAX_RENDER / max(across, 1.0)))
    n = max(2, int(round(across * scale)))
    y, x = np.mgrid[0:n, 0:n] + 0.5
    dx = x - n / 2.0
    dy = n / 2.0 - y
    directions = np.degrees(np.arctan2(dy, dx))
    rgb = colors(direction_values(directions, first, last, frame, fov_rotation))
    distance = np.hypot(dx, dy)
    # Anti-aliased rim: alpha falls off over the last pixel.
    alpha = np.clip(n / 2.0 - distance, 0.0, 1.0)
    rgba = np.dstack([rgb, (alpha * 255).astype(np.uint8)])
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    return QImage(
        rgba.data, n, n, 4 * n, QImage.Format.Format_RGBA8888
    ).copy()
