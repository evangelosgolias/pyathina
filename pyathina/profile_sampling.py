from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from pyathina.analysis import stored_analysis_metadata
from pyathina.image_operations import angle_period, finite_ends
from pyathina.models import PIXEL_ROUNDING, ImageStack
from pyathina.processing import line_profile_from_image
from pyathina.xpsprofile import (
    XPSScale,
    pixel_shape_from_metadata,
    xps_binding_energy_axis,
    xps_kinetic_energy_axis,
)


@runtime_checkable
class ProfileSourceSurface(Protocol):
    """Minimal image-window surface needed by line-profile workflows."""

    item_id: str
    current_index: int
    viewer: Any

    def set_line_width(self, width: int) -> None:
        ...


@dataclass(frozen=True)
class LineProfileSample:
    distance: np.ndarray
    profile: np.ndarray
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    start_px: tuple[float, float]
    end_px: tuple[float, float]
    width_px: int
    angle_period: float | None = None  # sampled as angles (sampled_angle_period)


@dataclass(frozen=True)
class XPSProfileSample:
    kinetic_energy: np.ndarray
    profile: np.ndarray
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    start_px: tuple[float, float]
    end_px: tuple[float, float]
    low_px: tuple[float, float]
    high_px: tuple[float, float]
    width_px: int


def sampled_angle_period(stack: ImageStack, values: np.ndarray) -> float | None:
    """The period of the angles (``values``, an image or all of ``stack``) a
    line is sampled from, or None: they are none, or an unwrapped phase, which
    goes on beyond one turn and is interpolated as other values are. The turn
    of a map of angles may begin anywhere, as in one with 30° added; a phase
    that was unwrapped elsewhere can stay within one, too (2 to 8 rad). Those
    two are told apart by the jumps from the end of the turn to its beginning."""
    # Plane profiles saved until 1.50 have no unit, only their record says it.
    record = (stored_analysis_metadata(stack) or {}).get("parameters") or {}
    period = angle_period(stack) or record.get("angle_period")
    if period is None:
        return None
    low, high = finite_ends(values)
    turn = period * (1.0 + PIXEL_ROUNDING)  # π in single precision is above π
    if max(-low, high) <= 0.5 * turn or 0.0 <= low and high <= turn:
        return period
    with np.errstate(invalid="ignore"):  # infinite values beside each other
        folded = high - low <= turn and any(
            np.any((jumps > 0.5 * period) & np.isfinite(jumps))
            for image in np.reshape(values, (-1, *np.shape(values)[-2:])) for axis in (0, 1)
            for jumps in [np.abs(np.diff(image.astype(np.float64), axis=axis))]
        )
    return period if folded else None


def sampling_record(period: float | None) -> dict:
    """How a line was sampled, for the profile's record."""
    if period is None:
        return {
            "interpolation_order": 1,
            "averaging": "mean across perpendicular line width",
        }
    return {
        "interpolation_order": 0,
        "averaging": "circular mean across perpendicular line width",
        "angle_period": period,
    }


def strip_sides(stack: ImageStack, line, width_px: int):
    """The points on both sides, at its middle, of a ``line`` that is
    ``width_px`` pixels wide on ``stack``, for strip_width_px."""
    start, end = np.array(stack.physical_line_to_pixel(*line), dtype=np.float64)
    step = end - start
    across = 0.5 * width_px * np.array((-step[1], step[0])) / max(float(np.hypot(*step)), 1e-12)
    middle = 0.5 * (start + end)
    return tuple(
        tuple(stack.pixel_to_coord_float(axis, value) for axis, value in zip("xy", side))
        for side in (middle - across, middle + across)
    )


def strip_width_px(stack: ImageStack, line, sides) -> int:
    """How many pixels of ``stack`` lie across ``line`` between ``sides``, one
    at least: the same strip of the sample is 4 px wide on an image binned
    2 × 2 where it was 8."""
    start, end = np.array(stack.physical_line_to_pixel(*line), dtype=np.float64)
    first, second = np.array(stack.physical_line_to_pixel(*sides), dtype=np.float64)
    step, across = end - start, second - first
    width = abs(step[0] * across[1] - step[1] * across[0]) / max(float(np.hypot(*step)), 1e-12)
    return max(1, int(width + 0.5 + 1e-9))


def sample_line_profile_from_points(
    stack: ImageStack,
    frame_index: int,
    start_xy,
    end_xy,
    *,
    width_px: int,
    interpolation_order: int = 1,
    even_in_pixels: bool = False,
) -> LineProfileSample:
    """Sample one line profile from an image stack using physical endpoints.

    The samples are evenly spaced in the axes' units, as the distances are;
    ``even_in_pixels`` spaces them in pixels on an uneven axis too.
    """
    width = max(1, int(width_px))
    index = min(max(int(frame_index), 0), stack.n_images - 1)
    start = tuple(float(value) for value in start_xy)
    end = tuple(float(value) for value in end_xy)
    line = stack.line_on_pixels(start, end, width)
    start_px, end_px = line["start_xy"], line["end_xy"]
    if even_in_pixels:
        line["samples"] = None
    period = sampled_angle_period(stack, stack.data[index])
    distance_px, profile = line_profile_from_image(
        stack.data[index],
        **line,
        interpolation_order=interpolation_order,
        period=period,
    )
    distance = stack.line_distance_axis(start, end, profile.size, distance_px)
    return LineProfileSample(
        distance=np.asarray(distance, dtype=np.float64),
        profile=np.asarray(profile, dtype=np.float64),
        start_xy=start,
        end_xy=end,
        start_px=tuple(float(value) for value in start_px),
        end_px=tuple(float(value) for value in end_px),
        width_px=width,
        angle_period=period,
    )


def sample_line_profile_from_surface(
    stack: ImageStack,
    surface: ProfileSourceSurface,
    *,
    width_px: int,
    interpolation_order: int = 1,
    line: tuple | None = None,
) -> LineProfileSample:
    """Sample a line profile from any compatible image-window surface, along
    its line or ``line`` (start, end)."""
    start_xy, end_xy = line or surface.viewer.get_line_profile_points()
    return sample_line_profile_from_points(
        stack,
        int(surface.current_index),
        start_xy,
        end_xy,
        width_px=width_px,
        interpolation_order=interpolation_order,
    )


def sample_xps_profile_from_points(
    stack: ImageStack,
    frame_index: int,
    start_xy,
    end_xy,
    *,
    width_px: int,
    scale: XPSScale,
    interpolation_order: int = 1,
) -> XPSProfileSample:
    """Sample an XPS line profile and normalize it from low to high KE."""
    line = sample_line_profile_from_points(
        stack,
        frame_index,
        start_xy,
        end_xy,
        width_px=width_px,
        interpolation_order=interpolation_order,
        even_in_pixels=True,  # as the energy scale counts them
    )
    low_px, high_px = stack.physical_line_to_pixel(
        scale.low_ke_xy,
        scale.high_ke_xy,
    )
    kinetic = xps_kinetic_energy_axis(
        line.start_px,
        line.end_px,
        line.profile.size,
        low_px,
        high_px,
        start_voltage=scale.start_voltage,
        energy_per_pixel=scale.energy_per_pixel,
        pixel_shape=pixel_shape_from_metadata(stack.data_array.attrs, (int(frame_index), stack.n_images)),
    )
    profile = line.profile
    start_xy_out, end_xy_out = line.start_xy, line.end_xy
    start_px_out, end_px_out = line.start_px, line.end_px
    if kinetic.size > 1 and kinetic[0] > kinetic[-1]:
        kinetic = kinetic[::-1].copy()
        profile = profile[::-1].copy()
        start_xy_out, end_xy_out = end_xy_out, start_xy_out
        start_px_out, end_px_out = end_px_out, start_px_out
    return XPSProfileSample(
        kinetic_energy=np.asarray(kinetic, dtype=np.float64),
        profile=np.asarray(profile, dtype=np.float64),
        start_xy=start_xy_out,
        end_xy=end_xy_out,
        start_px=start_px_out,
        end_px=end_px_out,
        low_px=tuple(float(value) for value in low_px),
        high_px=tuple(float(value) for value in high_px),
        width_px=line.width_px,
    )


def sample_xps_profile_from_surface(
    stack: ImageStack,
    surface: ProfileSourceSurface,
    *,
    width_px: int,
    scale: XPSScale,
    interpolation_order: int = 1,
    line: tuple | None = None,
) -> XPSProfileSample:
    start_xy, end_xy = line or surface.viewer.get_line_profile_points()
    return sample_xps_profile_from_points(
        stack,
        int(surface.current_index),
        start_xy,
        end_xy,
        width_px=width_px,
        scale=scale,
        interpolation_order=interpolation_order,
    )


def xps_display_axis(
    kinetic: np.ndarray,
    scale: XPSScale,
    *,
    min_binding_energy: float,
) -> tuple[np.ndarray, str, bool]:
    """Return display energy, mode, and whether BE was rejected."""
    mode = scale.normalized_mode()
    kinetic_values = np.asarray(kinetic, dtype=np.float64)
    if mode != "BE":
        return kinetic_values, "KE", False
    binding = xps_binding_energy_axis(
        kinetic_values,
        photon_energy=scale.photon_energy,
        work_function=scale.work_function,
    )
    rejected = bool(
        np.any(np.asarray(binding, dtype=np.float64) < float(min_binding_energy))
    )
    if rejected:
        return kinetic_values, "KE", True
    return binding, "BE", False
