from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.profile_sampling import (
    sample_line_profile_from_points,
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
    def test_a_profile_of_angles_does_not_know_how_the_image_is_stored(self) -> None:
        # Halfway between two pixels the nearest was that of the higher
        # number: another one with the columns, or the line, the other way.
        angles = np.zeros((1, 64, 64))
        angles[:, :, 7:] = 120.0
        stack = ImageStack(angles, name="map").with_linear_axis_ranges(x_range=(0.0, 63.0), y_range=(0.0, 126.0))
        stack.data_array.attrs["units"] = "deg"
        for start, end in (((2.0, 4.0), (11.0, 10.0)), ((2.0, 2.0), (20.0, 23.0))):
            line = sample_line_profile_from_points(stack, 0, start, end, width_px=1).profile
            self.assertEqual(set(np.round(line, 9)), {0.0, 120.0})
            for turned in (dict(x=slice(None, None, -1)), dict(y=slice(None, None, -1))):
                other = ImageStack.from_xarray(stack.data_array.isel(turned), name="turned")
                np.testing.assert_allclose(sample_line_profile_from_points(other, 0, start, end, width_px=1).profile, line)
                np.testing.assert_allclose(sample_line_profile_from_points(other, 0, end, start, width_px=1).profile[::-1], line)
            np.testing.assert_allclose(sample_line_profile_from_points(stack, 0, end, start, width_px=1).profile[::-1], line)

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

    def test_a_line_over_uneven_axes_reads_each_point_at_its_distance(self) -> None:
        # Energies (y) with finer steps at an edge, rising and falling, and a
        # plane 10 x + y on them: the profile along any line is its values
        # there. The samples were even in pixels, the distances in eV.
        energies = np.array([700.0, 701.0, 702.0, 702.25, 702.5, 702.75, 704.75, 706.75])
        x = np.arange(5.0)
        for y in (energies, energies[::-1]):
            array = xr.DataArray(
                (10.0 * x + y[:, None])[None],
                dims=("z", "y", "x"),
                coords={"z": [0.0], "y": y, "x": x},
            )
            stack = ImageStack.from_xarray(array, name="plane")
            for (x0, y0), (x1, y1) in (
                ((1.0, 700.0), (1.0, 706.75)),
                ((1.0, 706.0), (1.0, 700.5)),
                ((0.5, 701.5), (3.5, 705.0)),
            ):
                with self.subTest(y=y[0], start=(x0, y0), end=(x1, y1)):
                    sample = sample_line_profile_from_points(
                        stack, 0, (x0, y0), (x1, y1), width_px=1
                    )
                    length = np.hypot(x1 - x0, y1 - y0)
                    way = np.linspace(0.0, 1.0, sample.profile.size)
                    np.testing.assert_allclose(sample.distance, length * way)
                    np.testing.assert_allclose(
                        sample.profile,
                        10.0 * (x0 + way * (x1 - x0)) + y0 + way * (y1 - y0),
                    )
                    # No step of the energies is skipped.
                    self.assertLessEqual(abs(y1 - y0) / (way.size - 1), 0.25)

    def test_a_slanted_line_across_axes_of_different_units_is_measured_in_pixels(self) -> None:
        # A band map: 0.5 deg and 0.05 eV per pixel. The slanted line spans
        # 40 x 20 pixels, 44.72 px; hypot(20 deg, 1 eV) has no unit and
        # changed 50x with the energy in meV. Level and upright lines keep
        # the unit of their axis.
        for energy_unit, factor in (("eV", 1.0), ("meV", 1000.0)):
            y = np.linspace(-1.0, 0.0, 21) * factor
            array = xr.DataArray(
                np.zeros((1, 21, 41)),
                dims=("z", "y", "x"),
                coords={
                    "z": [0.0],
                    "y": ("y", y, {"units": energy_unit}),
                    "x": ("x", np.linspace(-10.0, 10.0, 41), {"units": "deg"}),
                },
            )
            stack = ImageStack.from_xarray(array, name="band")
            with self.subTest(energy_unit=energy_unit):
                start, end = (-10.0, y[0]), (10.0, y[-1])
                sample = sample_line_profile_from_points(stack, 0, start, end, width_px=1)
                np.testing.assert_allclose(sample.distance, np.linspace(0.0, np.hypot(40.0, 20.0), 46))
                self.assertEqual(stack.distance_label(start, end), "distance (px)")
                level = sample_line_profile_from_points(stack, 0, (-10.0, y[10]), (10.0, y[10]), width_px=1)
                self.assertAlmostEqual(level.distance[-1], 20.0)
                self.assertEqual(stack.distance_label((-10.0, y[10]), (10.0, y[10])), "distance (deg)")
                upright = sample_line_profile_from_points(stack, 0, (0.0, y[0]), (0.0, y[-1]), width_px=1)
                self.assertAlmostEqual(upright.distance[-1], 1.0 * factor)
                self.assertEqual(stack.distance_units((0.0, y[0]), (0.0, y[-1])), energy_unit)

    def test_even_axes_are_sampled_evenly_in_pixels(self) -> None:
        single = np.arange(0.0, 50.0, 0.1, dtype=np.float32)  # not exact
        for y in (np.arange(5.0), 3.0 - 0.5 * np.arange(5.0), single):
            array = xr.DataArray(
                np.zeros((1, y.size, 3)),
                dims=("z", "y", "x"),
                coords={"z": [0.0], "y": y, "x": np.arange(3.0)},
            )
            stack = ImageStack.from_xarray(array, name="even")
            self.assertIsNone(stack.line_samples_px((0.0, y[0]), (2.0, y[-1])))

    def test_an_infinite_pixel_does_not_make_numbers_of_angles(self) -> None:
        # Between 179° and -179° the line went through 0°.
        for turned in (0.0, 30.0):
            for gap in (np.nan, np.inf, -np.inf):
                angles = self._angles([turned + 170.0, turned + 179.0, turned - 179.0, turned - 170.0])
                angles.data[0, 0, 5] = gap
                with self.subTest(turned=turned, gap=gap):
                    found = sample_line_profile_from_points(angles, 0, (0.0, 1.5), (4.0, 1.5), width_px=1)
                    self.assertGreater(float(np.min(np.abs(found.profile - turned))), 178.0)
                    self.assertEqual(found.angle_period, 360.0)

    @staticmethod
    def _angles(rows, units="deg", *, xmld=False) -> ImageStack:
        """Rows of one angle each, six pixels long."""
        stack = ImageStack(np.repeat(np.array(rows, dtype=float)[None, :, None], 6, axis=2), name="angles")
        stack.data_array.attrs["units"] = units
        if xmld:  # the fit's record: axes, the same after 180°
            stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                {"operation": "xmld_map_fit", "fit_id": "f", "output_quantity": "XMLD phase"}
            ]
        return stack

    def test_a_line_on_a_map_of_angles_is_right_across_the_wrap(self) -> None:
        def profile(stack, y, width, x=(0.0, 5.0)):
            return sample_line_profile_from_points(stack, 0, (x[0], y), (x[1], y), width_px=width)

        # 179° and -179° are 2° apart, 350° and 10° are 20° apart. Between the
        # rows the pixels' own angles (0° before), over both rows their mean.
        ring = self._angles([179.0, -179.0, 179.0, -179.0])
        self.assertTrue(np.all(np.isin(profile(ring, 0.5, 1).profile, (179.0, -179.0))))
        np.testing.assert_allclose(np.abs(profile(ring, 0.5, 2).profile), 180.0)
        np.testing.assert_allclose(np.abs(profile(ring, 1.5, 4).profile), 180.0)
        np.testing.assert_allclose(profile(self._angles([350.0, 10.0]), 0.5, 2).profile, 0.0, atol=1e-9)
        # Twice 350° and once 20°, as vectors: 0.104° short of 360°.
        np.testing.assert_allclose(
            profile(self._angles([350.0, 350.0, 20.0]), 1.0, 3).profile, 359.896, atol=1e-3
        )
        np.testing.assert_allclose(profile(self._angles([3.1, -3.1], "rad"), 0.5, 2).profile, np.pi)
        # Axes (an XMLD angle map): +89° and -89° are 2° apart.
        axes = self._angles([89.0, -89.0], xmld=True)
        np.testing.assert_allclose(np.abs(profile(axes, 0.5, 2).profile), 90.0)
        self.assertEqual(profile(axes, 0.5, 2).angle_period, 180.0)
        # Pixels without a value, and beyond the map, are left out.
        ring.data[0, 1, 3] = np.nan
        np.testing.assert_allclose(
            np.abs(profile(ring, 0.5, 2, x=(0.0, 6.0)).profile), [180, 180, 180, 179, 180, 180, np.nan]
        )
        # An unwrapped phase goes on beyond one turn: interpolated as ever.
        unwrapped = profile(self._angles([3.0, 5.0, 10.0], "rad"), 1.25, 1)
        np.testing.assert_allclose(unwrapped.profile, 6.25)
        self.assertIsNone(unwrapped.angle_period)
        # Also one that ends before that, unwrapped by another program: a
        # wide line folded it back at 2π.
        within = profile(self._angles([3.0, 5.0, 8.0], "rad"), 1.25, 1)
        np.testing.assert_allclose(within.profile, 5.75)
        self.assertIsNone(within.angle_period)
        # One turn may begin anywhere: 180° ± 2° in a map with 30° added.
        turned = self._angles([209.0, -149.0, 209.0, -149.0])
        self.assertEqual(profile(turned, 0.5, 2).angle_period, 360.0)
        np.testing.assert_allclose(np.mod(profile(turned, 1.5, 4).profile, 360.0), 210.0)
        np.testing.assert_allclose(profile(self._angles([3.0, 5.0], "a.u."), 0.5, 1).profile, 4.0)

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
