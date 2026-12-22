"""Second derivative and curvature, against derivatives known exactly."""

from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.band_sharpen import (
    box_smooth,
    first_derivative,
    preview_plane,
    second_derivative,
    sharpen_array,
    sharpen_stack,
)
from pyathina.models import ImageStack


class DerivativeTests(unittest.TestCase):
    def test_second_difference_is_exact_for_a_parabola_on_any_axis(self) -> None:
        uneven = np.array([0.0, 0.1, 0.25, 0.7, 1.0, 1.05, 2.0])
        values = 3.0 * uneven**2 + 2.0 * uneven + 1.0
        np.testing.assert_allclose(second_derivative(values, 0, uneven), 6.0)
        np.testing.assert_allclose(second_derivative(values[::-1], 0, uneven[::-1]), 6.0)  # descending
        # Per pixel, along the second axis of an image.
        columns = np.arange(8.0)
        image = np.outer([1.0, 2.0, -1.0], columns**2)
        np.testing.assert_allclose(second_derivative(image, 1), np.outer([2.0, 4.0, -2.0], np.ones(8)))
        with self.assertRaises(ValueError):  # two points have no second derivative (it gave zeros)
            second_derivative(np.ones((2, 5)), 0)

    def test_a_sine_on_a_fine_axis(self) -> None:
        x = np.linspace(0.0, 2.0 * np.pi, 2001)
        np.testing.assert_allclose(second_derivative(np.sin(x), 0, x)[1:-1], -np.sin(x)[1:-1], atol=2e-6)
        np.testing.assert_allclose(first_derivative(np.sin(x), 0, x)[1:-1], np.cos(x)[1:-1], atol=2e-6)

    def test_box_smoothing(self) -> None:
        values = np.array([[0.0, 3.0, 6.0, 0.0, 9.0]])
        # Width 3 along the row; the ends repeat the edge value.
        expected = np.array([[1.0, 3.0, 3.0, 5.0, 6.0]])
        np.testing.assert_allclose(box_smooth(values, (1,), 3, 1), expected)
        twice = np.array([[(1 + 1 + 3) / 3, (1 + 3 + 3) / 3, (3 + 3 + 5) / 3, (3 + 5 + 6) / 3, (5 + 6 + 6) / 3]])
        np.testing.assert_allclose(box_smooth(values, (1,), 3, 2), twice)
        self.assertIs(box_smooth(values, (1,), 1, 5), values)  # width 1: as it is

    def test_an_even_box_stays_centred(self) -> None:
        # Width 4 laid over five pixels, half a pixel at each end. A plain
        # even kernel sits half a pixel to one side: every pass moved the
        # bands by that (15 meV for 20 px × 6 on a 5 meV axis).
        spike = np.zeros((1, 9))
        spike[0, 4] = 8.0
        np.testing.assert_allclose(box_smooth(spike, (1,), 4, 1), [[0, 0, 1, 2, 2, 2, 1, 0, 0]])
        energy = np.arange(201.0)
        band = np.exp(-(((energy - 100.0) / 12.0) ** 2))[:, None] * np.ones((1, 3))
        for width, times in ((4, 1), (4, 3), (10, 4), (20, 6), (5, 3)):
            sharp = sharpen_array(band, "second", (0,), width=width, times=times)
            with self.subTest(width=width, times=times):
                self.assertEqual(int(np.argmax(sharp[:, 1])), 100)
                np.testing.assert_allclose(sharp[:100, 1], sharp[:100:-1, 1], atol=1e-12)  # symmetric still


class MethodTests(unittest.TestCase):
    def test_second_derivative_in_the_axis_units_and_its_sign(self) -> None:
        energy = 42.0 + 0.5 * np.arange(9)
        values = np.broadcast_to((energy**2)[:, None, None], (9, 3, 4)).copy()
        da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": energy, "y": np.arange(3.0), "x": np.arange(4.0)}, attrs={"units": "counts"})
        stack = ImageStack.from_xarray(da, name="bands")
        result = sharpen_stack(stack, "second", ("z",), negate=False)
        np.testing.assert_allclose(result.data, 2.0)  # per eV², not per pixel² (0.5)
        np.testing.assert_allclose(sharpen_stack(stack, "second", ("z",)).data, -2.0)  # bands bright
        np.testing.assert_array_equal(result.z_coords, energy)
        self.assertNotIn("units", result.data_array.attrs)
        self.assertEqual(stack.data_array.attrs["units"], "counts")  # the source is untouched

    def test_curvature_along_one_axis(self) -> None:
        x = np.arange(11.0)
        values = (x**2)[None, :] * np.ones((2, 1))
        factor = 0.2
        result = sharpen_array(values, "curvature", (1,), factor=factor, negate=False)
        # f′ = 2x inside; at the last point the one-sided difference 2·10 − 1,
        # the largest slope: C0 = factor × 19².
        c0 = factor * 19.0**2
        inner = slice(1, -1)
        np.testing.assert_allclose(result[0, inner], 2.0 / (c0 + (2.0 * x[inner]) ** 2) ** 1.5)
        with self.assertRaises(ValueError):
            sharpen_array(np.ones((3, 5)), "curvature", (1,))  # flat: nothing to scale

    def test_laplacian_and_curvature_over_two_axes(self) -> None:
        yy, xx = np.mgrid[0:9, 0:11].astype(float)
        values = xx**2 + 3.0 * yy**2 + xx * yy
        np.testing.assert_allclose(sharpen_array(values, "laplacian", (1, 0), negate=False), 8.0)
        factor = 0.5
        result = sharpen_array(values, "curvature2d", (1, 0), factor=factor, negate=False)
        # Inside, the differences of this polynomial are exact:
        fx, fy, fxx, fyy, fxy = 2 * xx + yy, 6 * yy + xx, 2.0, 6.0, 1.0
        # the largest slope is taken over the whole image, ends included.
        gy, gx = np.gradient(values)
        c = 1.0 / (factor * np.max(gx**2 + gy**2))
        expected = ((1 + c * fx**2) * fyy - 2 * c * fx * fy * fxy + (1 + c * fy**2) * fxx) / (1 + c * fx**2 + c * fy**2) ** 1.5
        np.testing.assert_allclose(result[1:-1, 1:-1], expected[1:-1, 1:-1])
        # The other order of the axes: the same.
        np.testing.assert_allclose(sharpen_array(values, "curvature2d", (0, 1), factor=factor, negate=False), result)

    def test_a_band_becomes_a_narrower_bright_line(self) -> None:
        energy = np.linspace(-1.0, 1.0, 201)
        band = np.exp(-(energy / 0.3) ** 2)[:, None] * np.ones((1, 4))
        sharp = sharpen_array(band, "second", (0,), coords=(energy,), width=5, times=2)
        self.assertEqual(int(np.argmax(sharp[:, 0])), 100)  # still at the band
        half = lambda curve: int(np.sum(curve > curve.max() / 2.0))  # noqa: E731
        self.assertLess(half(sharp[:, 0]), half(band[:, 0]))

    def test_empty_pixels_stay_local_and_wrong_requests_are_refused(self) -> None:
        values = np.random.default_rng(4).normal(size=(12, 14))
        values[5, 6] = np.nan
        result = sharpen_array(values, "second", (1,), width=3)
        empty = np.argwhere(np.isnan(result))
        self.assertTrue(len(empty) > 0)
        self.assertTrue(np.all(empty[:, 0] == 5))  # only its own row
        self.assertTrue(np.all(np.abs(empty[:, 1] - 6) <= 2))
        for method, axes in (("second", (0, 1)), ("laplacian", (0,)), ("nothing", (0,))):
            with self.assertRaises(ValueError):
                sharpen_array(values, method, axes)
        with self.assertRaises(ValueError):
            sharpen_array(values * 1j, "second", (0,))

    def test_an_axis_with_a_value_twice_is_refused_in_words(self) -> None:
        # Two scans at 11.5 eV: the step between them is zero, and those two
        # layers came out as Inf and NaN.
        energy = np.array([10.0, 10.5, 11.0, 11.5, 11.5, 12.0, 12.5, 13.0])
        values = np.random.default_rng(5).normal(size=(8, 3, 4))
        for method in ("second", "curvature"):
            with self.assertRaisesRegex(ValueError, r"11\.5 twice \(points 3 and 4\)"):
                sharpen_array(values, method, (0,), coords=(energy,))
        # Along another axis, or per pixel over two, the energies do not count.
        self.assertTrue(np.all(np.isfinite(sharpen_array(values, "second", (2,), coords=(np.arange(4.0),)))))
        self.assertTrue(np.all(np.isfinite(sharpen_array(values, "laplacian", (0, 2)))))

    def test_the_preview_plane(self) -> None:
        data = np.arange(4 * 5 * 6, dtype=float).reshape(4, 5, 6)
        stack = ImageStack(data, name="s")
        plane, across, up, where = preview_plane(stack, ("x",), 2)
        np.testing.assert_array_equal(plane, data[2])
        self.assertEqual((across, up, where), ("x", "y", {"z": 2}))
        plane, across, up, where = preview_plane(stack, ("z",), 0)
        np.testing.assert_array_equal(plane, data[:, 2, :])
        self.assertEqual((across, up, where), ("x", "z", {"y": 2}))
        plane, across, up, where = preview_plane(stack, ("y", "z"), 0)
        np.testing.assert_array_equal(plane, data[:, :, 3])
        self.assertEqual((across, up, where), ("y", "z", {"x": 3}))


if __name__ == "__main__":
    unittest.main()
