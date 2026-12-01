from __future__ import annotations

import unittest

import numpy as np

from pyathina.models import ImageStack
from pyathina.profile_sampling import (
    sample_line_profile_from_surface,
    sample_xps_profile_from_points,
    xps_display_axis,
)
from pyathina.xpsprofile import XPSScale


class DummyViewer:
    def __init__(self, start, end) -> None:
        self._start = start
        self._end = end

    def get_line_profile_points(self):
        return self._start, self._end


class DummySurface:
    def __init__(self, start, end, current_index: int = 0) -> None:
        self.item_id = "dummy"
        self.current_index = int(current_index)
        self.viewer = DummyViewer(start, end)
        self.width = 1

    def set_line_width(self, width: int) -> None:
        self.width = int(width)


class ProfileSamplingTests(unittest.TestCase):
    def test_line_profile_sampling_accepts_profile_source_surface(self) -> None:
        stack = ImageStack(
            np.arange(25, dtype=np.float64).reshape(1, 5, 5),
            name="surface",
        )
        surface = DummySurface((0.0, 2.0), (4.0, 2.0))

        sample = sample_line_profile_from_surface(
            stack,
            surface,
            width_px=1,
        )

        np.testing.assert_allclose(sample.distance, np.linspace(0.0, 4.0, 5))
        np.testing.assert_allclose(sample.profile, [10.0, 11.0, 12.0, 13.0, 14.0])
        self.assertEqual(sample.start_xy, (0.0, 2.0))
        self.assertEqual(sample.end_xy, (4.0, 2.0))

    def test_xps_sampling_normalizes_reverse_line_to_low_to_high_ke(self) -> None:
        data = np.zeros((1, 5, 11), dtype=np.float64)
        data[0, 2, :] = np.arange(11, dtype=np.float64)
        stack = ImageStack(data, name="xps")
        scale = XPSScale(
            low_ke_xy=(0.0, 2.0),
            high_ke_xy=(10.0, 2.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
            photon_energy=150.0,
            work_function=4.0,
            mode="BE",
        )

        sample = sample_xps_profile_from_points(
            stack,
            0,
            (10.0, 2.0),
            (0.0, 2.0),
            width_px=1,
            scale=scale,
        )

        self.assertLess(sample.kinetic_energy[0], sample.kinetic_energy[-1])
        np.testing.assert_allclose(sample.profile, np.arange(11, dtype=np.float64))

    def test_xps_display_axis_rejects_binding_energy_below_limit(self) -> None:
        scale = XPSScale(
            low_ke_xy=(0.0, 0.0),
            high_ke_xy=(1.0, 0.0),
            start_voltage=100.0,
            energy_per_pixel=1.0,
            photon_energy=50.0,
            work_function=4.0,
            mode="BE",
        )

        axis, mode, rejected = xps_display_axis(
            np.array([40.0, 70.0]),
            scale,
            min_binding_energy=-10.0,
        )

        np.testing.assert_allclose(axis, [40.0, 70.0])
        self.assertEqual(mode, "KE")
        self.assertTrue(rejected)


if __name__ == "__main__":
    unittest.main()
