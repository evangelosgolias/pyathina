"""The numbers of the Slice viewer's profiles, against values worked out
independently: from the made-up law of a band map, or numpy on the data."""

from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.models import ImageStack
from pyathina.slice_profiles import (
    area_curve,
    box_profile,
    line_band,
    line_plane,
    line_vectors,
    path_bands,
    path_plane,
    path_vectors,
    profile_data_array,
    row_mean,
    slices_band,
    vectors_mean,
)

KX = np.linspace(-1.35, 0.5, 12)
KY = np.linspace(-1.6, 1.8, 9)
ENERGY = np.linspace(42.0, 46.0, 7)


def law(x, y, z):
    # Bilinear in x and y: linear interpolation gives it back exactly.
    return 3.0 * x - 5.0 * y + 0.7 * z + x * y


def stack_of(values, units=("1/Å", "1/Å", "eV"), name="bands", **attrs) -> ImageStack:
    da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": ENERGY, "y": KY, "x": KX}, attrs=attrs)
    for axis, label, unit in zip("xyz", ("kx", "ky", "Energy"), units):
        da.coords[axis].attrs.update(long_name=label, units=unit)
    return ImageStack.from_xarray(da, name=name)


def band_map() -> ImageStack:
    return stack_of(law(KX[None, None, :], KY[None, :, None], ENERGY[:, None, None]))


class BoxProfileTests(unittest.TestCase):
    def test_along_each_axis_through_one_place(self) -> None:
        stack = band_map()
        np.testing.assert_allclose(box_profile(stack, "z", {"x": (4, 4), "y": (6, 6)}), law(KX[4], KY[6], ENERGY))
        np.testing.assert_allclose(box_profile(stack, "x", {"y": (2, 2), "z": (5, 5)}), law(KX, KY[2], ENERGY[5]))
        np.testing.assert_allclose(box_profile(stack, "y", {"x": (0, 0), "z": (1, 1)}), law(KX[0], KY, ENERGY[1]))

    def test_averaged_over_slices_of_the_other_axes(self) -> None:
        stack = band_map()
        # Over a box of x and y the mean of x*y is the product of the means.
        expected = law(KX[3:6].mean(), KY[1:3].mean(), ENERGY)
        np.testing.assert_allclose(box_profile(stack, "z", {"x": (3, 5), "y": (1, 2)}), expected)
        # One empty value makes that mean empty, as the viewer's Average.
        holed = stack_of(np.array(stack.data))
        holed.data[2, 1, 4] = np.nan
        profile = box_profile(holed, "z", {"x": (3, 5), "y": (1, 2)})
        self.assertTrue(np.isnan(profile[2]))
        np.testing.assert_allclose(np.delete(profile, 2), np.delete(expected, 2))

    def test_angles_and_complex_values(self) -> None:
        data = np.full((7, 9, 12), 179.0)
        data[:, :, 1::2] = -179.0
        angles = stack_of(data, units=("1/Å", "1/Å", "eV"))
        angles.data_array.attrs["units"] = "deg"
        np.testing.assert_allclose(np.abs(box_profile(angles, "z", {"x": (0, 1), "y": (0, 0)})), 180.0)
        wave = stack_of(band_map().data * (1 + 2j))
        np.testing.assert_allclose(box_profile(wave, "x", {"y": (3, 4), "z": (0, 0)}), law(KX, KY[3:5].mean(), ENERGY[0]) * (1 + 2j))


class LinePlaneTests(unittest.TestCase):
    def test_a_level_line_runs_along_its_axis(self) -> None:
        stack = band_map()
        # The view cut across ky: kx across, energy up.
        dimension, positions, plane, attrs = line_plane(stack, "y", "x", "z", (KX[1], ENERGY[2]), (KX[8], ENERGY[2]))
        self.assertEqual((dimension, attrs["long_name"], attrs["units"]), ("x", "kx", "1/Å"))
        np.testing.assert_allclose(positions[[0, -1]], (KX[1], KX[8]))
        self.assertEqual(plane.shape, (KY.size, positions.size))
        for row in range(KY.size):
            np.testing.assert_allclose(plane[row], law(positions, KY[row], ENERGY[2]))

    def test_an_upright_line(self) -> None:
        stack = band_map()
        dimension, positions, plane, _attrs = line_plane(stack, "x", "y", "z", (KY[3], ENERGY[6]), (KY[3], ENERGY[0]))
        self.assertEqual(dimension, "z")
        np.testing.assert_allclose(positions[[0, -1]], (ENERGY[6], ENERGY[0]))
        np.testing.assert_allclose(plane[5], law(KX[5], KY[3], positions))

    def test_a_slanted_line_in_one_unit_has_its_length(self) -> None:
        stack = band_map()
        start, end = (KX[2], KY[1]), (KX[9], KY[6])
        dimension, positions, plane, attrs = line_plane(stack, "z", "x", "y", start, end)
        self.assertEqual((dimension, attrs["units"]), ("distance", "1/Å"))
        self.assertAlmostEqual(positions[-1], np.hypot(KX[9] - KX[2], KY[6] - KY[1]))
        fraction = positions / positions[-1]
        for layer in (0, 4):
            xs, ys = KX[2] + fraction * (KX[9] - KX[2]), KY[1] + fraction * (KY[6] - KY[1])
            np.testing.assert_allclose(plane[layer], law(xs, ys, ENERGY[layer]))

    def test_a_slanted_line_across_two_units_is_measured_in_pixels(self) -> None:
        stack = band_map()
        # kx and energy: from (column 2, row 1) to (column 9, row 5).
        _dimension, positions, plane, attrs = line_plane(stack, "y", "x", "z", (KX[2], ENERGY[1]), (KX[9], ENERGY[5]))
        self.assertEqual(attrs, {"long_name": "distance", "units": "px"})
        self.assertAlmostEqual(positions[-1], np.hypot(7, 4))
        self.assertAlmostEqual(plane[3, 0], law(KX[2], KY[3], ENERGY[1]))
        self.assertAlmostEqual(plane[3, -1], law(KX[9], KY[3], ENERGY[5]))

    def test_the_width_and_the_line_profile_at_the_cut(self) -> None:
        values = np.random.default_rng(3).normal(size=(7, 9, 12))
        stack = stack_of(values)
        # Along row 4 of the layers, from column 2 to 10: samples on the
        # pixel centres; three rows wide, the mean of rows 3 to 5.
        _dimension, positions, plane, _attrs = line_plane(stack, "z", "x", "y", (KX[2], KY[4]), (KX[10], KY[4]), width=3)
        self.assertEqual(positions.size, 9)
        np.testing.assert_allclose(plane, values[:, 3:6, 2:11].mean(axis=1))
        np.testing.assert_allclose(row_mean(plane, 2, 4), values[2:5, 3:6, 2:11].mean(axis=(0, 1)))

    def test_complex_values_keep_their_imaginary_part(self) -> None:
        wave = stack_of(band_map().data * (1 - 3j))
        _dimension, positions, plane, _attrs = line_plane(wave, "z", "x", "y", (KX[2], KY[1]), (KX[9], KY[6]))
        fraction = positions / positions[-1]
        xs, ys = KX[2] + fraction * (KX[9] - KX[2]), KY[1] + fraction * (KY[6] - KY[1])
        np.testing.assert_allclose(plane[3], law(xs, ys, ENERGY[3]) * (1 - 3j))


class AngleLineTests(unittest.TestCase):
    def test_width_and_slices_are_one_circular_mean(self) -> None:
        # Noisy angles round ±180°: a mean of each slice's mean angle is not
        # the circular mean of all of them (0.7° off with this noise).
        rng = np.random.default_rng(11)
        angles = np.mod(180.0 + rng.normal(0.0, 25.0, size=(7, 9, 12)) + 180.0, 360.0) - 180.0
        stack = stack_of(angles)
        stack.data_array.attrs["units"] = "deg"
        start, end = (KX[2], KY[4]), (KX[10], KY[4])  # level, on pixel centres
        _dimension, _positions, plane, _attrs = line_plane(stack, "z", "x", "y", start, end, width=3)
        vectors = line_vectors(stack, "z", "x", "y", start, end, 3)
        profile = vectors_mean(vectors, plane, 2, 4, 360.0)
        box = np.radians(angles[2:5, 3:6, 2:11])
        expected = np.degrees(np.arctan2(np.sin(box).mean(axis=(0, 1)), np.cos(box).mean(axis=(0, 1))))
        difference = np.mod(profile - expected + 180.0, 360.0) - 180.0
        np.testing.assert_allclose(difference, 0.0, atol=1e-9)
        # Each slice's own direction is the plane's angle.
        own = np.degrees(np.angle(vectors))
        np.testing.assert_allclose(np.mod(own - plane + 180.0, 360.0) - 180.0, 0.0, atol=1e-9)
        # The mean of means is measurably off: the test would not see it otherwise.
        naive = row_mean(plane, 2, 4, 360.0)
        self.assertGreater(np.max(np.abs(np.mod(naive - expected + 180.0, 360.0) - 180.0)), 0.05)


class PathTests(unittest.TestCase):
    def test_segments_one_after_the_other(self) -> None:
        stack = band_map()
        # In the ky–kx view (one unit): a slanted piece, then a level one.
        points = [(KX[2], KY[1]), (KX[6], KY[4]), (KX[10], KY[4])]
        dimension, positions, plane, attrs, marks = path_plane(stack, "z", "x", "y", points)
        first = float(np.hypot(KX[6] - KX[2], KY[4] - KY[1]))
        self.assertEqual((dimension, attrs["units"]), ("distance", "1/Å"))
        np.testing.assert_allclose(marks, [0.0, first, first + (KX[10] - KX[6])])
        self.assertTrue(np.all(np.diff(positions) > 0.0))  # each sample once, the corner too
        self.assertEqual(plane.shape, (ENERGY.size, positions.size))
        # Where each sample lies, from its distance alone.
        on_first = positions <= first
        fraction = positions[on_first] / first
        xs = np.where(on_first, 0.0, KX[6] + (positions - first))
        ys = np.where(on_first, 0.0, KY[4])
        xs[on_first] = KX[2] + fraction * (KX[6] - KX[2])
        ys[on_first] = KY[1] + fraction * (KY[4] - KY[1])
        for layer in (0, 5):
            np.testing.assert_allclose(plane[layer], law(xs, ys, ENERGY[layer]))
        # The corner sample is the corner.
        corner = int(np.argmin(np.abs(positions - first)))
        self.assertAlmostEqual(plane[3, corner], law(KX[6], KY[4], ENERGY[3]))

    def test_two_points_are_the_line_and_repeated_points_do_not_count(self) -> None:
        stack = band_map()
        start, end = (KX[1], ENERGY[2]), (KX[8], ENERGY[2])
        line = line_plane(stack, "y", "x", "z", start, end)
        path = path_plane(stack, "y", "x", "z", [start, start, end, end])
        self.assertEqual(path[0], line[0])  # a level line keeps its axis
        np.testing.assert_array_equal(path[1], line[1])
        np.testing.assert_array_equal(path[2], line[2])
        self.assertEqual(path[4], [KX[1], KX[8]])
        with self.assertRaises(ValueError):
            path_plane(stack, "y", "x", "z", [start, start])

    def test_two_units_are_travelled_in_pixels(self) -> None:
        stack = band_map()
        # kx and energy: 3 columns along a row, then 3 columns and 4 rows up.
        points = [(KX[1], ENERGY[1]), (KX[4], ENERGY[1]), (KX[7], ENERGY[5])]
        _dimension, positions, plane, attrs, marks = path_plane(stack, "y", "x", "z", points)
        self.assertEqual(attrs["units"], "px")
        np.testing.assert_allclose(marks, [0.0, 3.0, 8.0])
        self.assertAlmostEqual(plane[2, -1], law(KX[7], KY[2], ENERGY[5]))

    def test_bands_and_vectors_follow_the_segments(self) -> None:
        stack = band_map()
        points = [(KX[2], KY[1]), (KX[6], KY[4]), (KX[10], KY[4])]
        bands = path_bands(stack, "x", "y", points, 3)
        self.assertEqual(len(bands), 2)
        self.assertEqual(bands[1], line_band(stack, "x", "y", points[1], points[2], 3))
        angles = stack_of(np.random.default_rng(2).uniform(-170, 170, size=(7, 9, 12)))
        angles.data_array.attrs["units"] = "deg"
        vectors = path_vectors(angles, "z", "x", "y", points, 3)
        _d, positions, plane, _a, _m = path_plane(angles, "z", "x", "y", points, 3)
        self.assertEqual(vectors.shape, plane.shape)
        own = np.degrees(np.angle(vectors))
        np.testing.assert_allclose(np.mod(own - plane + 180.0, 360.0) - 180.0, 0.0, atol=1e-9)


class BandTests(unittest.TestCase):
    def test_what_a_wide_line_takes(self) -> None:
        stack = band_map()
        step_y = KY[1] - KY[0]
        # Level, three pixels wide: one and a half pixels each side.
        corners = np.array(line_band(stack, "x", "y", (KX[2], KY[4]), (KX[10], KY[4]), 3))
        np.testing.assert_allclose(sorted(set(np.round(corners[:, 1], 9))), np.round([KY[4] - 1.5 * step_y, KY[4] + 1.5 * step_y], 9))
        np.testing.assert_allclose(sorted(set(np.round(corners[:, 0], 9))), np.round([KX[2], KX[10]], 9))
        # Slanted in pixels of kx and energy: the band is perpendicular there.
        corners = np.array(line_band(stack, "x", "z", (KX[0], ENERGY[0]), (KX[4], ENERGY[3]), 2))
        pixels = np.column_stack(((corners[:, 0] - KX[0]) / (KX[1] - KX[0]), (corners[:, 1] - ENERGY[0]) / (ENERGY[1] - ENERGY[0])))
        np.testing.assert_allclose(np.hypot(*(pixels[0] - pixels[3])), 2.0)
        np.testing.assert_allclose(np.dot(pixels[0] - pixels[3], (4, 3)), 0.0, atol=1e-9)

    def test_the_slices_an_average_takes(self) -> None:
        stack = band_map()
        step = KX[1] - KX[0]
        np.testing.assert_allclose(slices_band(stack, "x", 3, 5), (KX[3] - step / 2, KX[5] + step / 2))
        np.testing.assert_allclose(slices_band(stack, "x", 0, 0), (KX[0] - step / 2, KX[0] + step / 2))


class AreaCurveTests(unittest.TestCase):
    def test_mean_over_the_pixels_it_touches(self) -> None:
        values = np.random.default_rng(5).normal(size=(7, 9, 12))
        values[4, 3, 5] = np.nan
        stack = stack_of(values)
        # In the view cut across energy: kx from pixel 3 to 6, ky from 2 to 4.
        step_x, step_y = KX[1] - KX[0], KY[1] - KY[0]
        bounds = (KX[3] - 0.4 * step_x, KY[2] - 0.4 * step_y, KX[6] - KX[3] + 0.8 * step_x, KY[4] - KY[2] + 0.8 * step_y)
        curve = area_curve(stack, "z", "x", "y", bounds)
        np.testing.assert_allclose(curve, np.nanmean(values[:, 2:5, 3:7], axis=(1, 2)))
        # Cut across kx: the mean along kx of ky × energy areas.
        curve = area_curve(stack, "x", "y", "z", (KY[1], ENERGY[2], KY[2] - KY[1], ENERGY[3] - ENERGY[2]))
        np.testing.assert_allclose(curve, np.nanmean(values[2:4, 1:3, :], axis=(0, 1)))

    def test_outside_the_data(self) -> None:
        curve = area_curve(band_map(), "z", "x", "y", (5.0, 5.0, 1.0, 1.0))
        self.assertTrue(np.isnan(curve).all())


class SavedProfileTests(unittest.TestCase):
    def test_a_saved_profile(self) -> None:
        saved = profile_data_array("z", ENERGY, law(1, 2, ENERGY) * 1j, {"long_name": "Energy", "units": "eV"}, {"analysis_type": "z_profile"})
        self.assertEqual(saved.dims, ("z",))
        self.assertEqual(saved.coords["z"].attrs["units"], "eV")
        self.assertEqual(saved.dtype, np.complex128)
        self.assertEqual(saved.attrs["analysis_type"], "z_profile")


if __name__ == "__main__":
    unittest.main()
