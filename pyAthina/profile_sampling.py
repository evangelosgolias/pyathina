from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from pyAthina.models import ImageStack
from pyAthina.processing import line_profile_from_image
from pyAthina.xpsprofile import (
    XPSScale,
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


def sample_line_profile_from_points(
    stack: ImageStack,
    frame_index: int,
    start_xy,
    end_xy,
    *,
    width_px: int,
    interpolation_order: int = 1,
) -> LineProfileSample:
    """Sample one line profile from an image stack using physical endpoints."""
    width = max(1, int(width_px))
    index = min(max(int(frame_index), 0), stack.n_images - 1)
    start = tuple(float(value) for value in start_xy)
    end = tuple(float(value) for value in end_xy)
    start_px, end_px = stack.physical_line_to_pixel(start, end)
    _distance_px, profile = line_profile_from_image(
        stack.data[index],
        start_px,
        end_px,
        width_px=width,
        interpolation_order=interpolation_order,
    )
    distance = stack.line_distance_axis(start, end, profile.size)
    return LineProfileSample(
        distance=np.asarray(distance, dtype=np.float64),
        profile=np.asarray(profile, dtype=np.float64),
        start_xy=start,
        end_xy=end,
        start_px=tuple(float(value) for value in start_px),
        end_px=tuple(float(value) for value in end_px),
        width_px=width,
    )


def sample_line_profile_from_surface(
    stack: ImageStack,
    surface: ProfileSourceSurface,
    *,
    width_px: int,
    interpolation_order: int = 1,
) -> LineProfileSample:
    """Sample a line profile from any compatible image-window surface."""
    start_xy, end_xy = surface.viewer.get_line_profile_points()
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
) -> XPSProfileSample:
    start_xy, end_xy = surface.viewer.get_line_profile_points()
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
