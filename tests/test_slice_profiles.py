"""The numbers of the Slice viewer's profiles, against values worked out
independently: from the made-up law of a band map, or numpy on the data."""

from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.models import ImageStack, pixel_places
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


    def test_a_wide_line_over_missing_complex_pixels(self) -> None:
        # The two parts were sampled apart: 3+nan·i and nan+4i made 3+4i.
        nan = np.nan
        for rows, expected in (
            ([3 + 4j, complex(nan, nan), complex(nan, 0.0)], 3 + 4j),
            ([complex(3.0, nan), complex(nan, 4.0), complex(nan, nan)], complex(nan, nan)),
        ):
            values = np.ones((7, 9, 12), dtype=complex)
            values[:, 3:6, :] = np.array(rows)[None, :, None]
            plane = line_plane(stack_of(values), "z", "x", "y", (KX[2], KY[4]), (KX[8], KY[4]), width=3)[2]
            np.testing.assert_allclose(plane.real, expected.real)
            np.testing.assert_allclose(plane.imag, expected.imag)


def uneven_stack(x, y, layer, units=("µm", "µm", "")) -> ImageStack:
    """Three equal layers on axes of any steps."""
    return ImageStack.from_xarray(xr.DataArray(
        np.broadcast_to(layer, (3, len(y), len(x))).copy(), dims=("z", "y", "x"),
        coords={axis: (axis, values, {"units": unit}) for axis, values, unit in zip("xyz", (x, y, np.arange(3.0)), units)},
    ), name="uneven")


class UnevenLineTests(unittest.TestCase):
    """A straight line on uneven steps bends in pixels: what is across it, and
    its length, are those of each place, and points added on it change nothing."""

    def test_points_added_on_a_straight_path_change_no_value(self) -> None:
        x = np.arange(51.0)
        for step in (1.0, 5.0, 10.0):
            y = np.r_[np.arange(10.0), np.arange(10.0, 50.0, step), np.arange(50.0, 61.0)]
            layer = np.zeros((y.size, x.size))
            layer[y == 30 + step, 23] = 100.0
            for fall in (False, True):
                stack = uneven_stack(x, y[::-1] if fall else y, layer[::-1] if fall else layer)
                for width in (1, 3):
                    with self.subTest(step=step, fall=fall, width=width):
                        values = []
                        for between in ([], [(14.0, 18.0), (32.0, 42.0)]):
                            points = [(5.0, 6.0), *between, (41.0, 54.0)]
                            _, places, plane, _, _ = path_plane(stack, "z", "x", "y", points, width)
                            at = np.argmin(np.abs(places - 30.0))
                            self.assertAlmostEqual(places[at], 30.0)
                            values.append(plane[0, at])
                        # The one pixel beside the line, by its distance in pixels there.
                        length = np.hypot(36.0, 48.0 / step)
                        share = 0.0 if width == 1 else 100.0 * (1 - 48.0 / step / length) * (36.0 / length) / 3
                        np.testing.assert_allclose(values, share, atol=1e-9)

    def test_a_wide_line_on_steps_read_back_is_as_sharp_as_on_even_ones(self) -> None:
        # Each sample went across its own step: the far pixels of a wide line
        # were mixed, and the outline drawn ran back and forth.
        x, start, end = np.arange(101.0), (20.0, 15.0), (80.0, 85.0)
        along = np.array([60.0, 70.0]) / np.hypot(60.0, 70.0)
        for jitter in (0.02, 0.05, 0.1):
            y = x + np.random.default_rng(4).uniform(-jitter, jitter, x.size)
            curves = []
            for steps in (x, y):
                from_edge = (x - 50.0) * along[0] + (steps[:, None] - 50.0) * along[1]
                stack = uneven_stack(x, steps, 100.0 / (1.0 + np.exp(-from_edge / 0.7)))
                _, places, plane, _ = line_plane(stack, "z", "x", "y", start, end, 41)
                curves.append(np.interp(np.linspace(0.0, 1.0, 200), np.linspace(0.0, 1.0, places.size), plane[0]))
                band = np.array(line_band(stack, "x", "y", start, end, 41)) @ along
                sides = np.split(band, 2)
                with self.subTest(jitter=jitter, even=steps is x):
                    self.assertGreater(np.diff(sides[0]).min(), 0.0)
                    self.assertLess(np.diff(sides[1]).max(), 0.0)
            with self.subTest(jitter=jitter):
                np.testing.assert_allclose(*curves, atol=2.5)

    def test_the_outline_of_a_wide_line_does_not_fold_where_the_steps_change(self) -> None:
        y = np.r_[np.arange(20.0), np.arange(20.0, 120.0, 5.0), np.arange(120.0, 140.0)]
        for width in (1, 5, 21, 41):
            band = np.array(line_band(uneven_stack(np.arange(60.0), y, np.zeros((60, 60))), "x", "y", (5.0, 5.0), (55.0, 135.0), width))
            in_pixels = np.column_stack([band[:, 0], np.interp(band[:, 1], y, np.arange(60.0))])
            side, other = np.split(in_pixels, 2)
            for one in (side, other[::-1]):
                steps = np.diff(one, axis=0)[2:-2]
                with self.subTest(width=width):
                    self.assertGreaterEqual(np.min(steps @ [1.0, 1.0]), -1e-9)

    def test_the_length_goes_round_the_bend(self) -> None:
        x = np.array([-2.0, -1.0, 0.0, 1.0, 6.0, 11.0])
        stack = uneven_stack(x, 2.0 - x[::-1], np.zeros((6, 6)), units=("1/Å", "eV", ""))
        for radius in (1.0, 0.3):
            start, end, tail = (1 - radius, 1 - radius), (1 + radius, 1 + radius), (1 + radius, 1.5 + radius)
            for points in ([start, end, tail], [start, (1.0, 1.0), end, tail]):
                marks = path_plane(stack, "z", "x", "y", points)[4]
                # Before the bend 1 pixel along x for 0.2 along y, then the other way round.
                self.assertAlmostEqual(marks[-2], 2 * radius * np.hypot(1.0, 0.2))

    def test_a_line_on_the_second_of_two_layers_at_one_energy(self) -> None:
        z = np.array([700.0, 700.0, 701.0, 701.0, 702.0, 702.0])
        signal = np.array([10.0, -10.0, 30.0, -30.0, 60.0, -60.0])
        for order in (slice(None), slice(None, None, -1)):
            values = np.broadcast_to(signal[:, None, None], (6, 5, 9)).copy()
            stack = ImageStack.from_xarray(xr.DataArray(
                values, dims=("z", "y", "x"), coords={"z": z[order], "y": np.arange(5.0), "x": np.arange(9.0)},
            ), name="twice")
            for layer, place in enumerate(pixel_places(stack.z_coords)):
                plane = line_plane(stack, "y", "x", "z", (1.0, place), (7.0, place))[2]
                np.testing.assert_allclose(plane, signal[layer])

    def test_the_band_is_what_the_line_takes(self) -> None:
        x = np.arange(21.0)
        y = np.r_[np.arange(10.0), np.arange(10.0, 51.0, 4.0)]
        corners = np.array(line_band(uneven_stack(x, y, np.zeros((21, 21))), "x", "y", (2.0, 2.0), (18.0, 42.0), 2))
        # One pixel to each side at both ends, across the line as it runs there.
        for end, step in (((2.0, 2.0), 1.0), ((18.0, 42.0), 4.0)):
            (pair,) = [
                (first - last) / (1.0, step) for first, last in zip(corners, np.roll(corners, 1, axis=0))
                if np.allclose(0.5 * (first + last), end)
            ]
            self.assertAlmostEqual(np.hypot(*pair), 2.0)
            self.assertAlmostEqual(np.dot(pair, (1.0, 2.5 / step)), 0.0)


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

    def test_a_complex_area_is_the_same_turned_by_90_degrees(self) -> None:
        # Summed in single precision along one side first, ±2048 left 0 of 1.
        for dtype in (np.complex64, np.complex128, np.float32):
            values = np.full((2, 256, 256), 2048.0, dtype=dtype)
            values[:, :, 128:] = -2048.0
            values[1, 10, 10] += 1.0
            for turned in (values, values.transpose(0, 2, 1).copy()):
                curve = area_curve(ImageStack(turned, name="wave"), "z", "x", "y", (-0.2, -0.2, 255.4, 255.4))
                np.testing.assert_allclose(curve * 65536, [0.0, 1.0], atol=1e-6)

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
