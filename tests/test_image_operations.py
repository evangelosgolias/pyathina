from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from scipy import ndimage
import xarray as xr
from skimage.filters import threshold_yen

from pyathina import complex_data
from pyathina.chunks import reduce_chunks
from pyathina.image_operations import (
    _range_without_strays,
    AXIS_PERMUTATIONS,
    STACKED_DATA_METADATA_KEY,
    apply_image_filter,
    average_stack,
    bin_stack,
    centre_stack_histograms,
    gaussian_histogram_centre,
    igor_gauss_weights,
    crop_stack_to_roi,
    detect_image_edges,
    fft_magnitude_stack,
    insert_stack_data,
    normalize_stack_by_image,
    normalize_stack_by_line,
    normalize_stack_by_stack,
    parse_layer_selection,
    parse_reference_layers,
    parse_remove_selection,
    remove_background,
    remove_background_by_flattening,
    resample_stack,
    reverse_stack,
    rotate_axes,
    IMAGE_OPERATIONS_METADATA_KEY,
    angle_period,
    angles_wrap,
    average_layers,
    circular_block_mean,
    is_angle_map,
    period_text,
    rotate_image_from_metadata,
    rotate_stack,
    rotated_shape,
    interpolation_for,
    layer_images,
    on_one_turn,
    remove_stack_layers,
    select_stack_layers,
    threshold_image_stack,
)
from pyathina.models import ImageStack, otsu_border, physical_memory
from pyathina.particle_analysis import analyze_particles
from pyathina.processing import _mean_angle
from pyathina.xmcd import segment_domains


class ImageOperationTests(unittest.TestCase):
    def test_every_layer_says_which_image_it_is(self):
        def images(stack):
            return layer_images(stack, source_name="s")

        stack = ImageStack(np.zeros((3, 4, 4)), name="s")
        self.assertEqual(images(stack), [("s[0]", ""), ("s[1]", ""), ("s[2]", "")])
        self.assertEqual(images(ImageStack(np.zeros((1, 4, 4)), name="s")), [("s", "")])
        # Files loaded as a stack, with the paths of either system.
        files = ["/data/a 1.dat", "/data/b.dat", r"C:\data\c.dat"]
        loaded = list(enumerate(files))
        stack.data_array.attrs = {"LoadedData": loaded}
        self.assertEqual(images(stack), [("a 1.dat", files[0]), ("b.dat", files[1]), ("c.dat", files[2])])
        # The files read are no names: one can hold many layers, or be one of
        # two that make an image.
        stack.data_array.attrs = {"source_files": files}
        self.assertEqual(images(stack), [("s[0]", ""), ("s[1]", ""), ("s[2]", "")])
        # Chosen or turned over, the files are still named.
        stack.data_array.attrs = {"LoadedData": loaded}
        self.assertEqual(images(reverse_stack(stack, source_name="s"))[0], ("c.dat", files[2]))
        self.assertEqual(images(select_stack_layers(stack, [1], source_name="s")), [("b.dat", files[1])])
        # Datasets stacked: their names and paths follow the layers.
        stack.data_array.attrs = {
            "LoadedData": loaded,
            "StackedImages": ["w1", "w2", "w3"],
            "StackedImageSources": [{"data_browser_path": f"root/{name}"} for name in ("w1", "w2", "w3")],
        }
        self.assertEqual(images(stack), [("w1", "root/w1"), ("w2", "root/w2"), ("w3", "root/w3")])
        self.assertEqual(
            images(reverse_stack(stack, source_name="s")), [("w3", "root/w3"), ("w2", "root/w2"), ("w1", "root/w1")]
        )
        self.assertEqual(
            images(select_stack_layers(stack, [2, 0], source_name="s")), [("w3", "root/w3"), ("w1", "root/w1")]
        )
        self.assertEqual(images(bin_stack(stack, (3, 1, 1), source_name="s")), [("bin(w1, w2, w3)", "")])
        del stack.data_array.attrs["StackedImageSources"]  # of an earlier athina
        self.assertEqual(images(stack)[0], ("w1", ""))

    def test_marks_follow_their_layers(self):
        # Flip a 5-layer stack, then remove layers: a mark on one layer goes
        # with it (or goes with it), a mark on every layer stays.
        stack = ImageStack(np.zeros((5, 4, 4)), name="m")
        stack.data_array.attrs["pyathina_measurements"] = [
            {"id": "a", "layer": 0},
            {"id": "b", "layer": 3},
            {"id": "all", "layer": None},
        ]
        flipped = reverse_stack(stack, source_name="m")
        marks = flipped.data_array.attrs["pyathina_measurements"]
        self.assertEqual(
            [(m["id"], m["layer"]) for m in marks],
            [("a", 4), ("b", 1), ("all", None)],
        )
        kept = remove_stack_layers(flipped, [0, 1], source_name="m")
        marks = kept.data_array.attrs["pyathina_measurements"]
        self.assertEqual(
            [(m["id"], m["layer"]) for m in marks], [("a", 2), ("all", None)]
        )

    def test_fft_magnitude_of_every_layer(self):
        values = np.random.default_rng(3).random((2, 6, 9)).astype(np.float32)
        values[1, 2, 3] = np.nan
        source = ImageStack(values).with_linear_axis_ranges(
            x_range=(0.0, 0.8),
            y_range=(0.0, 0.5),
            z_range=(700.0, 701.0),
            axis_units={"x": "µm", "y": "µm", "z": "eV"},
        )
        source.data_array.attrs.update(
            {
                "pyathina_measurements": [1],
                "pyathina_scale_bar": {"length": 1.0},
                "alignment_shifts": np.zeros((2, 2)),
                "note": "kept",
            }
        )
        result = fft_magnitude_stack(source, source_name="img")
        self.assertEqual(result.name, "img_fft")
        self.assertEqual(result.data.dtype, np.float32)
        np.testing.assert_allclose(
            result.data[0],
            np.abs(np.fft.fftshift(np.fft.fft2(values[0].astype(np.float64)))),
            rtol=1e-5,
        )
        filled = values[1].astype(np.float64)
        filled[2, 3] = np.nanmean(values[1])  # not finite: the layer's mean
        np.testing.assert_allclose(
            result.data[1], np.abs(np.fft.fftshift(np.fft.fft2(filled))), rtol=1e-5
        )
        # Zero frequency at index n // 2 of each axis (odd and even sizes).
        self.assertEqual(np.unravel_index(np.argmax(result.data[0]), (6, 9)), (3, 4))
        np.testing.assert_allclose(result.x_coords, np.fft.fftshift(np.fft.fftfreq(9, d=0.1)))
        np.testing.assert_allclose(result.y_coords, np.fft.fftshift(np.fft.fftfreq(6, d=0.1)))
        self.assertEqual(result.axis_units("x"), "1/µm")
        self.assertEqual(result.axis_units("y"), "1/µm")
        np.testing.assert_array_equal(result.z_coords, source.z_coords)
        attrs = result.data_array.attrs
        for key in ("pyathina_measurements", "pyathina_scale_bar", "alignment_shifts"):
            self.assertNotIn(key, attrs)  # made in image space
        self.assertEqual(attrs["note"], "kept")
        self.assertEqual(attrs["signal_name"], "FFT magnitude")
        self.assertIn("pyathina_measurements", source.data_array.attrs)  # source unchanged

    def test_fft_of_a_layer_without_a_value_has_none(self):
        # It was 0 everywhere, as of an image of zeros, and halved the average.
        for dtype in (np.float32, np.float64, np.complex64):
            for nothing in (np.nan, np.inf):
                values = np.full((3, 8, 8), 2.0, dtype)
                values[1], values[2, 0, 0] = nothing, nothing
                result = fft_magnitude_stack(ImageStack(values, name="Fe"), source_name="Fe")
                with self.subTest(dtype=dtype, nothing=nothing):
                    self.assertTrue(np.isnan(result.data[1]).all())
                    np.testing.assert_allclose(result.data[[0, 2], 4, 4], 128.0)
                    self.assertAlmostEqual(float(average_layers(result).data[0, 4, 4]), 128.0)

    def test_fft_magnitudes_are_no_directions_whatever_was_transformed(self):
        # Those of complex values in degrees averaged 5 and 355 to 0.
        for dtype in (np.float64, np.complex64, np.complex128):
            for part in ("", "real"):
                values = np.zeros((2, 8, 8), dtype)
                values[:, 0, 0] = 5.0, 355.0
                source = ImageStack(values, name="Fe")
                source.data_array.attrs["units"] = "deg"
                if part and dtype is not np.float64:
                    source = complex_data.part_stack(source, part)
                result = fft_magnitude_stack(source, source_name="Fe")
                with self.subTest(dtype=dtype, part=part):
                    self.assertFalse(is_angle_map(result))
                    np.testing.assert_allclose(average_stack(result).data, 180.0)

    def test_an_axis_without_a_mean_step_has_frequencies_per_pixel(self):
        # Sixteen images at 700 eV gave a period of 4 eV.
        wave = np.cos(2 * np.pi * np.arange(16) / 4) * np.ones((1, 16, 1))
        for energies, unit, peak in (
            (np.full(16, 700.0), "1/px", 0.25),
            (np.r_[np.arange(8.0), np.arange(7.0, -1.0, -1.0)], "1/px", 0.25),
            (np.r_[np.arange(0.0, 0.75, 0.1), np.arange(0.7, -0.05, -0.1)], "1/px", 0.25),  # its steps add up to 1e-16
            (700.0 + 0.5 * np.arange(16), "1/eV", 0.5),
        ):
            source = ImageStack(wave, name="Fe")
            source = ImageStack.from_xarray(
                source.data_array.assign_coords(x=("x", energies, {"units": "eV"})), name="Fe"
            )
            result = fft_magnitude_stack(source, source_name="Fe")
            self.assertEqual(result.axis_units("x"), unit)
            self.assertAlmostEqual(abs(result.x_coords[np.argmax(result.data[0, 8])]), peak)

    def test_infinite_values_do_not_tell_whether_numbers_are_directions(self):
        # Of a phase that goes on beyond one turn, one made a map of angles:
        # the mean of 0, 180 and 400 in another column came out at 40.
        def degrees(values):
            stack = ImageStack(np.asarray(values, dtype=np.float64), name="phase")
            stack.data_array.attrs["units"] = "deg"
            return stack

        for gap in (np.nan, np.inf, -np.inf):
            with self.subTest(gap=gap):
                ramp = np.zeros((3, 2, 2))
                ramp[:] = np.array([0.0, 180.0, 400.0])[:, None, None]
                ramp[1, 0, 0] = gap
                self.assertIsNone(angle_period(degrees(ramp)))
                np.testing.assert_allclose(average_stack(degrees(ramp)).data[0, 1], 580.0 / 3.0)
                smooth, wrapped = np.tile([0.0, 20.0, 40.0], (1, 3, 1)), np.tile([0.0, 179.0, -179.0], (1, 3, 1))
                smooth[0, 1, 1] = wrapped[0, 1, 0] = gap
                self.assertFalse(angles_wrap(degrees(smooth)))
                self.assertTrue(angles_wrap(degrees(wrapped)))
                # Maps from -180 to 180 and from 0 to 360 still come onto one turn.
                joined = on_one_turn([degrees(wrapped), degrees(np.tile([10.0, 200.0, 359.0], (1, 3, 1)))])
                np.testing.assert_allclose(joined[1].data[0, 0], [10.0, -160.0, -1.0])

    def test_fft_frequencies_of_scaled_axes_without_units_are_not_per_pixel(self):
        # 8 cycles over 64 pixels of 0.05 (no unit, as Igor's SetScale with
        # ""): 0.125 cycles/pixel, 2.5 per axis unit; the numbers are per
        # axis unit, so is the label. y runs 63 ... 0: still per pixel.
        image = np.cos(2 * np.pi * 8 * np.arange(64) / 64)[None, None, :] * np.ones((1, 64, 1))
        source = ImageStack.from_xarray(
            xr.DataArray(
                image,
                dims=("z", "y", "x"),
                coords={
                    "z": [0.0],
                    "y": ("y", np.arange(63.0, -1.0, -1.0), {"units": ""}),
                    "x": ("x", np.arange(64) * 0.05, {"units": ""}),
                },
            ),
            name="img",
        )
        result = fft_magnitude_stack(source, source_name="img")
        self.assertAlmostEqual(abs(result.x_coords[np.argmax(result.data[0, 32])]), 2.5)
        self.assertEqual(result.axis_units("x"), "1/(x unit)")
        self.assertEqual(result.axis_units("y"), "1/px")

    def test_resampling_uses_nonuniform_physical_coordinates(self):
        coordinates = np.array([0., 1., 10.])
        source = ImageStack.from_xarray(xr.DataArray(
            np.broadcast_to(coordinates[:, None, None], (3, 2, 2)).copy(),
            dims=("z", "y", "x"), coords={"z": coordinates},
        ))
        unchanged = resample_stack(source, (3, 4, 4), source_name="test")
        np.testing.assert_array_equal(unchanged.z_coords, coordinates)
        for method in ("nearest", "linear", "cubic"):
            result = resample_stack(source, (5, 2, 2), method=method, source_name="test")
            np.testing.assert_array_equal(result.z_coords, [0., 2.5, 5., 7.5, 10.])
            if method != "nearest":
                np.testing.assert_allclose(result.data[:, 0, 0], result.z_coords)

    def test_resampling_descending_axes_and_rejecting_ambiguous_axes(self):
        source = ImageStack.from_xarray(xr.DataArray(
            np.array([10., 1., 0.])[:, None, None], dims=("z", "y", "x"),
            coords={"z": [10., 1., 0.]},
        ))
        result = resample_stack(source, (5, 1, 1), source_name="test")
        np.testing.assert_allclose(result.data[:, 0, 0], result.z_coords)
        source.data_array = source.data_array.assign_coords(z=[0., 0., 10.])
        with self.assertRaisesRegex(ValueError, "strictly monotonic"):
            resample_stack(source, (5, 1, 1), source_name="test")

    def test_normalize_stack_by_image_broadcasts_reference_image(self) -> None:
        stack = ImageStack(
            np.array(
                [
                    [[2.0, 6.0], [8.0, 0.0]],
                    [[4.0, 12.0], [16.0, 2.0]],
                ]
            ),
            name="source",
        )
        reference = ImageStack(
            np.array([[[2.0, 3.0], [4.0, 0.0]]]),
            name="flat",
        )

        result = normalize_stack_by_image(stack, reference)

        expected = np.array(
            [
                [[1.0, 2.0], [2.0, np.nan]],
                [[2.0, 4.0], [4.0, np.nan]],
            ]
        )
        np.testing.assert_allclose(result.data, expected, equal_nan=True)
        np.testing.assert_array_equal(result.x_coords, stack.x_coords)
        np.testing.assert_array_equal(result.z_coords, stack.z_coords)

    def test_normalize_stack_by_line_uses_one_value_per_layer(self) -> None:
        stack = ImageStack(
            np.array(
                [
                    [[2.0, 4.0]],
                    [[9.0, 12.0]],
                    [[5.0, 10.0]],
                ]
            ),
            name="source",
        )

        result = normalize_stack_by_line(stack, np.array([2.0, 3.0, 0.0]))

        expected = np.array([[[1.0, 2.0]], [[3.0, 4.0]], [[np.nan, np.nan]]])
        np.testing.assert_allclose(result.data, expected, equal_nan=True)

    def test_normalize_stack_by_line_requires_matching_point_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "one value per stack layer"):
            normalize_stack_by_line(
                ImageStack(np.zeros((3, 2, 2)), name="source"),
                np.array([1.0, 2.0]),
            )

    def test_rotate_axes_supports_every_xyz_permutation(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4).reshape(2, 3, 4),
            name="volume",
        ).with_linear_axis_ranges(
            x_range=(10.0, 13.0),
            y_range=(20.0, 24.0),
            z_range=(100.0, 110.0),
            axis_labels={"x": "sample x", "y": "sample y", "z": "energy"},
            axis_units={"x": "um", "y": "nm", "z": "eV"},
        )
        source_arrays = {
            axis: stack.data_array.coords[axis].values
            for axis in ("x", "y", "z")
        }
        source_indices = {"z": 0, "y": 1, "x": 2}

        for order in AXIS_PERMUTATIONS:
            with self.subTest(order=order):
                rotated = rotate_axes(stack, order)
                mapping = dict(zip(("x", "y", "z"), order.lower()))
                expected_axes = tuple(
                    source_indices[mapping[axis]]
                    for axis in ("z", "y", "x")
                )
                np.testing.assert_array_equal(
                    rotated.data,
                    np.transpose(stack.data, expected_axes),
                )
                for output_axis, source_axis in mapping.items():
                    np.testing.assert_allclose(
                        rotated.data_array.coords[output_axis].values,
                        source_arrays[source_axis],
                    )
                    self.assertEqual(
                        rotated.axis_units(output_axis),
                        stack.axis_units(source_axis),
                    )

    def test_rotate_axes_drops_only_invalid_active_layer_metadata(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4).reshape(2, 3, 4),
            name="volume",
        )
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = ["a", "b"]
        stack.data_array.attrs["alignment_shifts"] = [[0, 0], [1, 1]]
        stack.data_array.attrs["instrument"] = "PEEM"

        rotated = rotate_axes(stack, "XZY")

        self.assertNotIn(STACKED_DATA_METADATA_KEY, rotated.data_array.attrs)
        self.assertNotIn("alignment_shifts", rotated.data_array.attrs)
        self.assertEqual(rotated.data_array.attrs["instrument"], "PEEM")

    def test_rotate_image_from_metadata_flips_y_and_preserves_scale(
        self,
    ) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 5, dtype=np.float64).reshape(2, 3, 5),
            name="metadata-rotation",
        ).with_linear_axis_ranges(
            x_range=(10.0, 18.0),
            y_range=(-3.0, 3.0),
            axis_units={"x": "um", "y": "um"},
        )
        stack.data_array.attrs["user_metadata"] = {
            "FoVRot": {"value": 0.0, "units": "degree"}
        }

        result, applied_rotation = rotate_image_from_metadata(stack)

        self.assertEqual(applied_rotation, -0.0)
        np.testing.assert_array_equal(result.data, stack.data[:, ::-1, :])
        np.testing.assert_allclose(np.diff(result.x_coords), 2.0)
        np.testing.assert_allclose(np.diff(result.y_coords), 3.0)
        self.assertEqual(result.axis_units("x"), "um")
        self.assertEqual(result.axis_units("y"), "um")

    def test_rotate_image_from_metadata_expands_physical_canvas(self) -> None:
        stack = ImageStack(
            np.arange(1 * 3 * 5, dtype=np.float64).reshape(1, 3, 5),
            name="quarter-turn",
        ).with_linear_axis_ranges(
            x_range=(0.0, 8.0),
            y_range=(0.0, 6.0),
        )
        stack.data_array.attrs["FOV Rotation"] = {
            "value": 90.0,
            "units": "degree",
        }

        result, applied_rotation = rotate_image_from_metadata(stack)

        self.assertEqual(applied_rotation, -90.0)
        self.assertEqual(result.data.shape, (1, 4, 4))
        np.testing.assert_allclose(np.diff(result.x_coords), 2.0)
        np.testing.assert_allclose(np.diff(result.y_coords), 3.0)
        self.assertAlmostEqual(
            result.x_coords[-1] - result.x_coords[0],
            6.0,
        )
        self.assertAlmostEqual(
            result.y_coords[-1] - result.y_coords[0],
            9.0,
        )

    def test_rotating_a_map_of_angles_interpolates_no_angles(self) -> None:
        # Axes at +89° and -89° are 2° apart; linear interpolation put the
        # pixels between them near 0°, an axis 90° off.
        values = np.where(np.indices((60, 60))[1] < 30, 89.0, -89.0)
        for units, scale in (("deg", 1.0), ("rad", np.pi / 180.0)):
            stack = ImageStack((values * scale)[np.newaxis], name="phase").with_linear_axis_ranges(
                x_range=(0.0, 5.9), y_range=(0.0, 5.9)
            )
            stack.data_array.attrs["units"] = units
            self.assertTrue(is_angle_map(stack))
            self.assertEqual(interpolation_for(stack, "cubic"), "nearest")
            for interpolation in ("linear", "cubic"):
                rotated = rotate_stack(stack, -13.0, flip_y=True, interpolation=interpolation)
                result = np.asarray(rotated.data[0])
                inside = result[np.isfinite(result)]
                self.assertGreater(inside.size, 3000)
                np.testing.assert_allclose(np.unique(inside), np.array([-89.0, 89.0]) * scale)
                # The same as rotating with the nearest pixel asked for.
                nearest = np.asarray(
                    rotate_stack(stack, -13.0, flip_y=True, interpolation="nearest").data[0]
                )
                np.testing.assert_array_equal(result, nearest)
        # Other data is interpolated as asked.
        plain = ImageStack(values[np.newaxis], name="contrast").with_linear_axis_ranges(
            x_range=(0.0, 5.9), y_range=(0.0, 5.9)
        )
        self.assertFalse(is_angle_map(plain))
        result = np.asarray(rotate_stack(plain, -13.0, flip_y=True).data[0])
        inside = result[np.isfinite(result)]
        self.assertGreater(np.count_nonzero(np.abs(inside) < 80.0), 0)

    @staticmethod
    def _angles(values, units="deg", *, xmld=False) -> ImageStack:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 2:
            values = values[np.newaxis]
        stack = ImageStack(values, name="phase").with_linear_axis_ranges(
            x_range=(0.0, values.shape[2] - 1.0), y_range=(0.0, values.shape[1] - 1.0)
        )
        stack.data_array.attrs["units"] = units
        if xmld:
            stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                {"operation": "xmld_map_fit", "fit_id": "f", "output_quantity": "XMLD phase"}
            ]
        return stack

    def test_binning_a_map_of_angles_takes_circular_means(self) -> None:
        wall = np.where(np.indices((4, 6))[1] < 3, 89.0, -89.0)  # bins at x 2…3 straddle it
        # An XMLD phase (axes, 180°): +89° and -89° are 2° apart, their mean 90°.
        phase = self._angles(wall, xmld=True)
        self.assertEqual((angle_period(phase), period_text(phase)), (180.0, "180°"))
        binned = np.asarray(bin_stack(phase, (1, 2, 2), source_name="p").data[0])
        np.testing.assert_allclose(binned, [[89.0, 90.0, -89.0]] * 2, atol=1e-9)
        # Other angles are directions (360°): 89° and -89° average to 0°.
        directions = self._angles(wall)
        self.assertEqual(angle_period(directions), 360.0)
        binned = np.asarray(bin_stack(directions, (1, 2, 2), source_name="d").data[0])
        np.testing.assert_allclose(binned, [[89.0, 0.0, -89.0]] * 2, atol=1e-9)
        # 179° and -179°: 180°, not 0°; 350° and 10° on 0…360: 0°, not 180°.
        values = np.array([[179.0, -179.0], [179.0, -179.0]])
        np.testing.assert_allclose(bin_stack(self._angles(values), (1, 2, 2), source_name="a").data, [[[180.0]]])
        values = np.array([[350.0, 10.0], [350.0, 10.0]])
        np.testing.assert_allclose(bin_stack(self._angles(values), (1, 2, 2), source_name="a").data, [[[0.0]]], atol=1e-9)
        # A value that is not finite makes its bin NaN, as for other data;
        # so do angles that cancel exactly (no mean axis).
        for angles, turn in (([0.0, np.pi], 2.0 * np.pi), (np.radians([170.0, 350.0]), 2.0 * np.pi), ([170.1, 350.1], 360.0)):
            single = np.array([[angles]], dtype=np.float32)  # not exact there
            self.assertTrue(np.isnan(circular_block_mean(single, (1, 1, 2), turn)).all())
            self.assertTrue(np.isnan(_mean_angle(single[0].T, turn)).all())
        values = np.array([[10.0, np.nan, 0.0, 90.0], [10.0, 10.0, 0.0, 90.0]])
        binned = np.asarray(bin_stack(self._angles(values, xmld=True), (1, 2, 2), source_name="a").data[0])
        self.assertTrue(np.isnan(binned).all())
        # Radians, and bins across layers.
        layers = np.stack([np.full((2, 2), 3.1), np.full((2, 2), -3.1)])
        binned = bin_stack(self._angles(layers, "rad"), (2, 1, 1), source_name="r")
        np.testing.assert_allclose(binned.data, np.pi, atol=1e-9)
        self.assertEqual(period_text(self._angles(layers, "rad")), "2π rad")
        # Other data: the mean of the numbers, as before.
        plain = ImageStack(wall[np.newaxis], name="contrast")
        self.assertIsNone(angle_period(plain))
        np.testing.assert_allclose(bin_stack(plain, (1, 2, 2), source_name="c").data[0], [[89.0, 0.0, -89.0]] * 2)

    def test_circular_block_mean(self) -> None:
        values = np.array([[[0.0, 120.0, 30.0, 30.0]]])
        np.testing.assert_allclose(circular_block_mean(values, (1, 1, 2), 360.0), [[[60.0, 30.0]]], atol=1e-9)

    def test_averages_of_angles_are_circular(self) -> None:
        # 89° and -89° are axes 2° apart: their mean is 90°, not 0°. Layers
        # for Average stack, chunks for Average chunks; a chunk without a
        # value is left out, a layer without one leaves none.
        images = np.array([[[89.0, 10.0, 10.0]], [[-89.0, 30.0, np.nan]]])
        phase = self._angles(images, xmld=True)
        np.testing.assert_allclose(average_stack(phase).data, [[[90.0, 20.0, np.nan]]], atol=1e-9)
        four = ImageStack(images[:, np.newaxis], name="series")
        four.data_array.attrs.update(phase.data_array.attrs)
        np.testing.assert_allclose(reduce_chunks(four, "mean").data, [[[90.0, 20.0, 10.0]]], atol=1e-9)
        # Directions: 350° and 10° average to 0° (not 180°), 170° and -170°
        # to 180°; radians too. Axes at right angles have no mean.
        for values, units, mean in (
            ([350.0, 10.0], "deg", 0.0), ([170.0, -170.0], "deg", 180.0), ([3.0, -3.0], "rad", np.pi),
        ):
            pair = np.reshape(values, (2, 1, 1))
            stack = self._angles(pair, units)
            four = ImageStack(pair[:, np.newaxis], name="series")
            four.data_array.attrs.update(stack.data_array.attrs)
            for result in (average_stack(stack), reduce_chunks(four, "mean")):
                np.testing.assert_allclose(result.data, [[[mean]]], atol=1e-9)
        right_angle = np.array([[[0.0]], [[90.0]]])
        self.assertTrue(np.isnan(average_stack(self._angles(right_angle, xmld=True)).data).all())
        # Other values: the mean of the numbers.
        plain = ImageStack(images[:, :, :2], name="contrast")
        np.testing.assert_allclose(average_stack(plain).data, [[[0.0, 20.0]]])

    def test_averaging_filters_of_angles_are_circular(self) -> None:
        # Stripes of +80° and -80°, axes 20° apart. Around a +80° pixel the
        # 3 x 3 average is of one column of 80° and two of -80°: of the
        # vectors at twice the angle, 160° once and -160° twice.
        stripes = np.where(np.indices((9, 12))[1] % 2 == 0, 80.0, -80.0)
        twice = np.radians(160.0)
        mean = 0.5 * np.degrees(np.arctan2(-np.sin(twice), 3.0 * np.cos(twice)))  # -86.5°
        phase = self._angles(stripes, xmld=True)
        filtered = apply_image_filter(phase, method="average", size=3, passes=1).data[0]
        np.testing.assert_allclose(filtered[:, 2:-2:2], mean, atol=1e-9)
        np.testing.assert_allclose(filtered[:, 1:-1:2], -mean, atol=1e-9)
        # The Gaussian, two passes: the sum over a pixel's surroundings. A
        # pixel without a value (NaN) keeps none, and counts as its neighbour.
        rng = np.random.default_rng(1)
        angles = rng.uniform(0.0, 180.0, (15, 15))
        weights = igor_gauss_weights(5)
        both = np.convolve(weights, weights)
        vectors = np.exp(2j * np.radians(angles))
        expected = 0.5 * np.degrees(np.angle(np.sum(np.outer(both, both) * vectors[3:12, 3:12]))) % 180.0
        smooth = apply_image_filter(self._angles(angles, xmld=True), method="gaussian", size=5, passes=2).data[0]
        self.assertAlmostEqual(smooth[7, 7], expected, places=9)
        self.assertTrue((smooth >= 0.0).all())  # as every angle of the map
        dead = stripes.copy()
        dead[4, 4] = np.nan
        gap = apply_image_filter(self._angles(dead, xmld=True), method="average", size=3, passes=1).data[0]
        self.assertEqual(np.argwhere(np.isnan(gap)).tolist(), [[4, 4]])
        self.assertTrue((np.abs(gap[~np.isnan(gap)]) >= 80.0 - 1e-9).all())
        # Other values, and the median, as before.
        plain = ImageStack(stripes[np.newaxis], name="contrast")
        self.assertAlmostEqual(apply_image_filter(plain, method="average", size=3, passes=1).data[0, 4, 4], -80.0 / 3.0)
        np.testing.assert_array_equal(
            apply_image_filter(phase, method="median", size=3, passes=1).data,
            apply_image_filter(plain, method="median", size=3, passes=1).data,
        )

    def test_the_nearest_pixel_depends_on_the_pixels_not_on_the_numbers_of_the_axes(self) -> None:
        # 5 pixels to 9: every other new one lies halfway between two. Which
        # of them it took hung on the way the axis runs, and on its rounding.
        numbers = np.arange(64 * 5, dtype=np.float64).reshape(1, 5, 64)
        first = numbers[:, np.arange(9) // 2][:, :, np.arange(127) // 2]
        places = np.arange(64.0)
        for name, x in (
            ("up", places), ("down", places[::-1]), ("scaled", 0.05 * places),
            ("centred", 0.037 * (places - 31.5)), ("centred, down", -0.037 * (places - 31.5)),
        ):
            for y in (np.arange(5.0), -0.1 * np.arange(5)):
                with self.subTest(name, y=y[-1]):
                    stack = ImageStack.from_xarray(
                        xr.DataArray(numbers, dims=("z", "y", "x"), coords={"z": [0.0], "y": y, "x": x}), name="n"
                    )
                    result = resample_stack(stack, (1, 9, 127), method="nearest", source_name="n")
                    np.testing.assert_array_equal(result.data, first)
                    np.testing.assert_allclose(result.data_array.x.values[[0, -1]], x[[0, -1]])

    def test_resampling_a_map_of_angles_takes_the_nearest_pixel(self) -> None:
        wall = np.where(np.indices((30, 32))[1] < 16, 89.0, -89.0)
        phase = self._angles(wall, xmld=True)
        for method in ("linear", "cubic"):
            result = np.asarray(resample_stack(phase, (1, 21, 23), method=method, source_name="p").data)
            np.testing.assert_array_equal(np.unique(result), [-89.0, 89.0])
            nearest = np.asarray(resample_stack(phase, (1, 21, 23), method="nearest", source_name="p").data)
            np.testing.assert_array_equal(result, nearest)
        plain = ImageStack(wall[np.newaxis], name="contrast").with_linear_axis_ranges(
            x_range=(0.0, 31.0), y_range=(0.0, 29.0)
        )
        result = np.asarray(resample_stack(plain, (1, 21, 23), method="linear", source_name="c").data)
        self.assertGreater(np.unique(result).size, 2)

    def test_rotate_needs_little_memory_besides_its_result(self) -> None:
        # Finding the pixels outside the image took four arrays of the
        # output's size in float64: 92 MB at the peak for a 17 MB result.
        # Measured in a new Python, where no other test's threads allocate.
        import subprocess
        import sys
        from pathlib import Path

        script = (
            "import tracemalloc, numpy as np\n"
            "from pyathina.models import ImageStack\n"
            "from pyathina.image_operations import rotate_stack\n"
            "stack = ImageStack(np.random.default_rng(0).random((1, 1024, 1024))"
            ".astype(np.float32), name='large')\n"
            "rotate_stack(stack, 10.0)\n"
            "tracemalloc.start()\n"
            "result = rotate_stack(stack, 45.0)\n"
            "peak = tracemalloc.get_traced_memory()[1]\n"
            "print(result.data.shape, peak / result.data.nbytes)\n"
        )
        run = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
            timeout=120,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        shape, ratio = run.stdout.strip().rsplit(" ", 1)
        self.assertEqual(shape, "(1, 1448, 1448)")
        self.assertLess(float(ratio), 3.5)

    def test_rotate_refuses_a_result_that_does_not_fit(self) -> None:
        # With very different steps of x and y, which the result keeps, half
        # a degree makes billions of rows: athina froze (2026-12-13).
        stack = ImageStack(np.zeros((2, 5, 9)), name="s")
        for angle in (0.0, 0.5, 30.0, 90.0, -137.0):
            self.assertEqual(rotated_shape(stack, angle), rotate_stack(stack, angle).shape2d)
        odd = stack.with_linear_axis_ranges(x_range=(0.0, 800.0), y_range=(0.0, 4e-7))
        # sin(0.5°) · 800 = 6.98 over steps of 1e-7: 7e7 rows.
        rows, columns = rotated_shape(odd, 0.5)
        self.assertAlmostEqual(rows / 69812281.0, 1.0, places=4)
        self.assertEqual(columns, 9)
        with mock.patch("pyathina.image_operations.physical_memory", return_value=16 * 2**30):
            with self.assertRaisesRegex(ValueError, r"9 x 69,\d\d\d,\d\d\d pixels .* have different sizes \(100 and 1e-07\)"):
                rotate_stack(odd, 0.5)
            self.assertEqual(rotate_stack(odd, 180.0).shape2d, (5, 9))

    def test_rotate_marks_the_same_pixels_outside_in_blocks(self) -> None:
        # Rows of the output in blocks give the border the whole grid gave:
        # a quarter turn keeps every pixel, a 30 degree turn has NaN corners.
        data = np.arange(1 * 6 * 9, dtype=np.float64).reshape(1, 6, 9)
        stack = ImageStack(data, name="turned")
        quarter = rotate_stack(stack, 90.0)
        self.assertFalse(np.isnan(quarter.data).any())
        np.testing.assert_allclose(np.sort(quarter.data.ravel()), np.sort(data.ravel()))
        turned = rotate_stack(stack, 30.0)
        corners = turned.data[0, [0, 0, -1, -1], [0, -1, 0, -1]]
        self.assertTrue(np.isnan(corners).all())
        self.assertTrue(np.isfinite(turned.data[0, turned.data.shape[1] // 2, turned.data.shape[2] // 2]))

    def test_rotate_image_from_metadata_rejects_mixed_stack_angles(
        self,
    ) -> None:
        stack = ImageStack(np.zeros((2, 3, 4)), name="mixed")
        stack.data_array.attrs["FOV Rotation"] = {
            "value": [4.0, 5.0],
            "units": "degree",
        }

        with self.assertRaisesRegex(ValueError, "different FoV rotation"):
            rotate_image_from_metadata(stack)

    def test_parses_mixed_zero_based_layer_ranges(self) -> None:
        self.assertEqual(
            parse_layer_selection("2,5, 7-11", 12),
            [2, 5, 7, 8, 9, 10, 11],
        )
        self.assertEqual(
            parse_remove_selection(
                "3",
                current_index=4,
                n_images=10,
            ),
            [4, 5, 6],
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            parse_layer_selection("10", 10)
        with self.assertRaisesRegex(ValueError, "remain"):
            parse_remove_selection(
                "3",
                current_index=8,
                n_images=10,
            )

    def test_select_and_remove_update_layer_metadata(self) -> None:
        stack = ImageStack(
            np.arange(5 * 2 * 3).reshape(5, 2, 3),
            name="source",
        )
        stack.data_array.attrs["LoadedData"] = [
            (index, f"/data/frame_{index}.dat")
            for index in range(5)
        ]
        stack.data_array.attrs["source_files"] = [
            f"/data/frame_{index}.dat" for index in range(5)
        ]

        selected = select_stack_layers(
            stack,
            [1, 3, 4],
            source_name="source",
        )
        removed = remove_stack_layers(
            stack,
            [1, 3],
            source_name="source",
        )

        self.assertEqual(
            selected.data_array.attrs["LoadedData"],
            [
                (0, "/data/frame_1.dat"),
                (1, "/data/frame_3.dat"),
                (2, "/data/frame_4.dat"),
            ],
        )
        self.assertEqual(
            removed.data_array.attrs["source_files"],
            [
                "/data/frame_0.dat",
                "/data/frame_2.dat",
                "/data/frame_4.dat",
            ],
        )

    def test_roi_crop_preserves_physical_coordinates(self) -> None:
        stack = ImageStack(
            np.arange(3 * 5 * 6).reshape(3, 5, 6),
            name="calibrated",
        ).with_linear_axis_ranges(
            x_range=(10.0, 20.0),
            y_range=(-4.0, 4.0),
            z_range=(100.0, 120.0),
            axis_units={"x": "um", "y": "um", "z": "eV"},
        )
        cropped = crop_stack_to_roi(
            stack,
            (2, 1, 3, 3),
            source_name="calibrated",
            frame_index=1,
        )

        np.testing.assert_allclose(cropped.x_coords, stack.x_coords[2:5])
        np.testing.assert_allclose(cropped.y_coords, stack.y_coords[1:4])
        np.testing.assert_allclose(cropped.z_coords, [stack.z_coords[1]])
        self.assertEqual(
            cropped.data_array.attrs[STACKED_DATA_METADATA_KEY],
            ["calibrated[1]"],
        )

    def test_roi_crop_takes_what_lies_on_the_image(self) -> None:
        # A region starting left of the image took columns from its right
        # side: crop in the console and in "pyathina cli apply" (2026-12-13).
        stack = ImageStack(np.arange(2 * 5 * 6).reshape(2, 5, 6), name="s")
        for roi, rows, columns in (
            ((-1, -2, 3, 4), slice(0, 2), slice(0, 2)),
            ((4, 3, 5, 5), slice(3, 5), slice(4, 6)),
            ((-3, -3, 20, 20), slice(0, 5), slice(0, 6)),
        ):
            with self.subTest(roi=roi):
                cropped = crop_stack_to_roi(stack, roi, source_name="s")
                np.testing.assert_array_equal(cropped.data, stack.data[:, rows, columns])
                np.testing.assert_array_equal(cropped.x_coords, stack.x_coords[columns])
        for roi in ((-4, 0, 3, 3), (6, 0, 2, 2), (0, 5, 2, 2), (0, -3, 2, 3), (1, 1, 0, 2)):
            with self.subTest(roi=roi), self.assertRaisesRegex(ValueError, "does not overlap"):
                crop_stack_to_roi(stack, roi, source_name="s")

    def test_roi_crop_preserves_descending_x_coordinates(self) -> None:
        stack = ImageStack(
            np.arange(2 * 4 * 6).reshape(2, 4, 6),
            name="descending",
        ).with_linear_axis_ranges(
            x_range=(10.0, 0.0),
            y_range=(0.0, 3.0),
        )
        roi_pixel = stack.physical_roi_to_pixel((1.0, 0.5, 6.0, 2.0))
        cropped = crop_stack_to_roi(
            stack,
            roi_pixel,
            source_name="descending",
        )
        x0, _, width, _ = roi_pixel

        np.testing.assert_allclose(
            cropped.x_coords,
            stack.x_coords[x0 : x0 + width],
        )
        self.assertTrue(np.all(np.diff(cropped.x_coords) < 0.0))

    def test_resampling_refuses_a_result_that_does_not_fit(self) -> None:
        # A digit too many in the target size froze the computer, with the
        # work not saved. The memory is read on every system: on Windows it
        # was not, and the console and drift correction knew no limit.
        self.assertGreater(physical_memory(), 2**30)
        stack = ImageStack(np.ones((2, 4, 5)), name="small")
        with mock.patch("pyathina.image_operations.physical_memory", return_value=2**20):
            with self.assertRaisesRegex(ValueError, "this computer has"):
                resample_stack(stack, (2, 4, 65536), source_name="small")
            self.assertEqual(resample_stack(stack, (2, 8, 10), source_name="small").data.shape, (2, 8, 10))

    def test_a_median_refuses_a_size_whose_table_does_not_fit(self) -> None:
        # SciPy's table grows with the fourth power of the size: Flatten with
        # a median over 9999 pixels took 67 GB, and the system ended athina.
        image = np.random.default_rng(0).random((30, 40))
        stack = ImageStack(image[None], name="spots")

        def flattened(size):
            return remove_background_by_flattening(stack, size=size, passes=1, method="median")

        def filtered(size):
            return apply_image_filter(stack, method="median", size=size, passes=1)

        with mock.patch("pyathina.image_operations.physical_memory", return_value=2**30):
            for run in (flattened, filtered):
                with self.assertRaisesRegex(ValueError, "Choose a size of 167 or less"):
                    run(9999)
            expected = ndimage.median_filter(image, size=167, mode="nearest")
            np.testing.assert_array_equal(filtered(167).data[0], expected)
            np.testing.assert_array_equal(flattened(167).data[0], image - expected)
        # A bilateral filter of that size would have run for hours.
        with self.assertRaisesRegex(ValueError, "larger than the image"):
            apply_image_filter(stack, method="bilateral", size=9999, passes=1)
        apply_image_filter(stack, method="bilateral", size=79, passes=1)

    def test_reverse_stack_reverses_data_coordinates_and_metadata(self) -> None:
        stack = ImageStack(
            np.arange(4 * 2 * 3).reshape(4, 2, 3),
            name="ordered",
        ).with_linear_axis_ranges(z_range=(10.0, 40.0))
        stack.data_array.attrs["LoadedData"] = [
            (index, f"frame_{index}.dat") for index in range(4)
        ]
        stack.data_array.attrs["source_files"] = [
            f"frame_{index}.dat" for index in range(4)
        ]
        stack.data_array.attrs["Camera Exposure"] = {
            "value": [1.0, 2.0, 3.0, 4.0],
            "per_frame": [1.0, 2.0, 3.0, 4.0],
            "units": "s",
        }
        stack.data_array.attrs["alignment_shifts"] = np.arange(8).reshape(
            4, 2
        )
        stack.data_array.attrs["alignment_models"] = [
            "model 0",
            "model 1",
            "model 2",
            "model 3",
        ]

        result = reverse_stack(stack, source_name="ordered")

        np.testing.assert_array_equal(result.data, stack.data[::-1])
        np.testing.assert_allclose(result.z_coords, stack.z_coords[::-1])
        self.assertEqual(
            result.data_array.attrs["LoadedData"],
            [
                (0, "frame_3.dat"),
                (1, "frame_2.dat"),
                (2, "frame_1.dat"),
                (3, "frame_0.dat"),
            ],
        )
        self.assertEqual(
            result.data_array.attrs["source_files"],
            ["frame_3.dat", "frame_2.dat", "frame_1.dat", "frame_0.dat"],
        )
        self.assertEqual(
            result.data_array.attrs["Camera Exposure"]["per_frame"],
            [4.0, 3.0, 2.0, 1.0],
        )
        np.testing.assert_array_equal(
            result.data_array.attrs["alignment_shifts"],
            stack.data_array.attrs["alignment_shifts"][::-1],
        )
        self.assertEqual(
            result.data_array.attrs["alignment_models"],
            ["model 3", "model 2", "model 1", "model 0"],
        )

    def test_bin_stack_averages_blocks_and_updates_coordinates(self) -> None:
        stack = ImageStack(
            np.arange(5 * 5 * 7, dtype=np.float64).reshape(5, 5, 7),
            name="bin-source",
        ).with_linear_axis_ranges(
            x_range=(10.0, 16.0),
            y_range=(20.0, 24.0),
            z_range=(100.0, 104.0),
        )
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            f"layer {index}" for index in range(5)
        ]

        result = bin_stack(
            stack,
            (2, 2, 3),
            source_name="bin-source",
        )

        expected = stack.data[:4, :4, :6].reshape(
            2, 2, 2, 2, 2, 3
        ).mean(axis=(1, 3, 5))
        np.testing.assert_allclose(result.data, expected)
        self.assertEqual(result.data.shape, (2, 2, 2))
        np.testing.assert_allclose(
            result.x_coords,
            stack.x_coords[:6].reshape(2, 3).mean(axis=1),
        )
        np.testing.assert_allclose(
            result.y_coords,
            stack.y_coords[:4].reshape(2, 2).mean(axis=1),
        )
        np.testing.assert_allclose(
            result.z_coords,
            stack.z_coords[:4].reshape(2, 2).mean(axis=1),
        )
        self.assertEqual(
            result.data_array.attrs["BinnedSourceLayers"],
            [["layer 0", "layer 1"], ["layer 2", "layer 3"]],
        )

    def test_a_gap_beside_a_bright_pixel_adds_nothing(self) -> None:
        # Its place was filled from the bright pixel, and the new energies lie 1e-13 eV beside the old:
        # 0.001 came out as 0.00119.
        for step in (0.001, 0.0006, -0.0006):
            values = np.full((5, 2, 2), 0.001)
            values[1] = [[np.nan, 1e6], [1e6, 0.001]]
            stack = ImageStack(values)
            stack.data_array.coords["z"] = ("z", 700.0 + np.arange(5) * step, {"units": "eV"})
            result = resample_stack(stack, (9, 2, 2), source_name="Fe").data[:, 0, 0]
            np.testing.assert_array_equal(np.isnan(result), [False] + [True] * 3 + [False] * 5)
            np.testing.assert_allclose(result[[0, 4, 5, 6, 7, 8]], 0.001, rtol=1e-8)

    def test_resample_stack_preserves_axis_endpoints(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4),
            name="resample-source",
        ).with_linear_axis_ranges(
            x_range=(10.0, 16.0),
            y_range=(20.0, 24.0),
            z_range=(100.0, 110.0),
        )

        result = resample_stack(
            stack,
            (3, 5, 7),
            method="linear",
            source_name="resample-source",
        )

        self.assertEqual(result.data.shape, (3, 5, 7))
        np.testing.assert_allclose(
            [result.x_coords[0], result.x_coords[-1]],
            [10.0, 16.0],
        )
        np.testing.assert_allclose(
            [result.y_coords[0], result.y_coords[-1]],
            [20.0, 24.0],
        )
        np.testing.assert_allclose(
            [result.z_coords[0], result.z_coords[-1]],
            [100.0, 110.0],
        )
        self.assertEqual(
            len(result.data_array.attrs[STACKED_DATA_METADATA_KEY]),
            3,
        )

    def test_polynomial_surface_background_removes_plane(self) -> None:
        y_grid, x_grid = np.indices((9, 11), dtype=np.float64)
        plane = 7.0 + 2.5 * x_grid - 1.25 * y_grid
        stack = ImageStack(
            np.stack([plane, plane + 3.0]),
            name="plane",
        )

        result = remove_background(
            stack,
            method="surface",
            order=1,
        )

        np.testing.assert_allclose(result.data, 0.0, atol=1e-10)
        np.testing.assert_array_equal(stack.data[0], plane)

    def test_background_surface_can_fit_roi_and_subtract_globally(self) -> None:
        y_grid, x_grid = np.indices((9, 11), dtype=np.float64)
        plane = 7.0 + 2.5 * x_grid - 1.25 * y_grid
        image = plane.copy()
        image[:, :2] += 1000.0
        stack = ImageStack(image[np.newaxis, ...], name="roi-plane")

        result = remove_background(
            stack,
            method="surface",
            order=1,
            fit_roi=(2, 1, 7, 7),
        )

        np.testing.assert_allclose(
            result.data[0, 1:8, 2:9],
            0.0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            result.data[0, :, :2],
            1000.0,
            atol=1e-10,
        )

    def test_directional_and_drawn_profiles_remove_background(self) -> None:
        x_profile = np.linspace(2.0, 12.0, 13) ** 2
        image = np.broadcast_to(x_profile, (8, 13)).copy()
        stack = ImageStack(image[np.newaxis, ...], name="profile")

        along_x = remove_background(
            stack,
            method="x_profile",
            order=2,
        )
        drawn = remove_background(
            stack,
            method="drawn_profile",
            order=2,
            line_points=((0.0, 3.0), (12.0, 3.0)),
        )

        np.testing.assert_allclose(along_x.data, 0.0, atol=1e-10)
        np.testing.assert_allclose(drawn.data, 0.0, atol=1e-10)

    def test_a_slanted_line_leaves_nothing_outside_its_rectangle(self) -> None:
        # The corners of the rectangle hold a few pixels of a slanted line;
        # their fit was taken for all the lines beyond them.
        y, x = np.mgrid[0:100, 0:120].astype(float)
        noise = np.random.default_rng(1).normal(0.0, 5.0, x.shape)
        roi = (40, 30, 40, 40)
        for dx, dy in ((60, 60), (60, 22), (60, 2), (-20, 55)):
            length = np.hypot(dx, dy)
            along, across = (dx * x + dy * y) / length, (dx * y - dy * x) / length
            line = ((60.0, 40.0), (60.0 + dx, 40.0 + dy))

            def left(image, order=1, fit_roi=roi):
                return remove_background(
                    ImageStack(image[np.newaxis], name="plane"), method="drawn_profile", order=order,
                    line_points=line, fit_roi=fit_roi,
                ).data[0]

            with self.subTest(dx=dx, dy=dy):
                np.testing.assert_allclose(left(1000 + 2 * along), 0.0, atol=1e-8)
                np.testing.assert_allclose(left(1000 + 2 * along + 0.02 * along**2, 2), 0.0, atol=1e-6)
                self.assertLess(left(1000 + 2 * along + noise).std(), 8.0)
                if dy > 50:
                    # A bright pixel in a corner says nothing about the lines beyond.
                    corner = (30, 79 if dx > 0 else 40)
                    bright = 1000 + 2 * along
                    bright[corner] += 1000.0
                    side = np.sign(across[corner] - across[50, 60])
                    beyond = side * (across - across[corner]) > 1.5
                    self.assertGreater(np.count_nonzero(beyond), 300)
                    np.testing.assert_allclose(left(bright)[beyond], 0.0, atol=1e-8)
                # Beside the line's direction, too, the rectangle comes out flat.
                self.assertLess(np.abs(left(1000 + 2 * along + across)[30:70, 40:80]).max(), 1.0)
                # The whole image as rectangle is no rectangle.
                np.testing.assert_array_equal(
                    left(1000 + 2 * along + noise, 1, (0, 0, 120, 100)), left(1000 + 2 * along + noise, 1, None)
                )

    def test_flatten_background_can_limit_operation_to_current_layer(
        self,
    ) -> None:
        data = np.stack(
            [
                np.full((7, 9), 5.0),
                np.full((7, 9), 8.0),
                np.full((7, 9), 11.0),
            ]
        )
        stack = ImageStack(data, name="flat")

        result = remove_background_by_flattening(
            stack,
            size=3,
            passes=2,
            method="average",
            apply_all_layers=False,
            current_index=1,
        )

        np.testing.assert_array_equal(result.data[0], data[0])
        np.testing.assert_allclose(result.data[1], 0.0, atol=1e-12)
        np.testing.assert_array_equal(result.data[2], data[2])
        with self.assertRaisesRegex(ValueError, "odd"):
            remove_background_by_flattening(
                stack,
                size=4,
                passes=1,
                method="median",
            )

    def test_flatten_divide_uses_the_background_scaled_to_mean_one(self) -> None:
        # Igor athina's multiplicative flatten: layer / (background / mean),
        # checked against NumPy with the background Subtract takes away.
        rng = np.random.default_rng(6)
        yy, xx = np.mgrid[0:40, 0:50]
        light = 1.0 + 0.6 * np.exp(-((xx - 32.0) ** 2 + (yy - 14.0) ** 2) / 300.0)
        signal = 100.0 + rng.normal(scale=2.0, size=(40, 50))
        data = np.stack([signal * light, 3.0 * signal * light])
        data[0, 5, 7] = np.nan
        stack = ImageStack(data, name="lit")
        options = dict(size=9, passes=2, method="gaussian")
        subtracted = remove_background_by_flattening(stack, **options)
        divided = remove_background_by_flattening(stack, kind="multiplicative", **options)
        for index in range(2):
            image = data[index]
            finite = np.isfinite(image)
            background = image - subtracted.data[index]
            expected = image / (background / background[finite].mean())
            np.testing.assert_allclose(divided.data[index][finite], expected[finite], rtol=1e-12)
        self.assertTrue(np.isnan(divided.data[0, 5, 7]))
        # The uneven light is gone: what is left is about the signal's noise.
        flat = divided.data[1][8:-8, 8:-8]
        self.assertLess(flat.std() / flat.mean(), 0.05)
        self.assertGreater(data[1][8:-8, 8:-8].std() / data[1][8:-8, 8:-8].mean(), 0.1)

    def test_flatten_divide_where_the_background_is_not_positive(self) -> None:
        image = np.full((30, 30), 10.0)
        image[:, :4] = -40.0  # negative on the left; the mean is 3.3
        stack = ImageStack(image[np.newaxis], name="mixed")
        options = dict(size=3, passes=1, method="average")
        divided = remove_background_by_flattening(stack, kind="multiplicative", **options)
        background = image - remove_background_by_flattening(stack, **options).data[0]
        self.assertTrue((background <= 0.0).any() and (background > 0.0).any())
        np.testing.assert_array_equal(np.isnan(divided.data[0]), background <= 0.0)
        # A background whose mean is not positive: refused, as in Igor athina.
        with self.assertRaisesRegex(ValueError, "positive mean"):
            remove_background_by_flattening(
                ImageStack(-image[np.newaxis] - 50.0, name="negative"),
                kind="multiplicative",
                **options,
            )
        # A layer without values stays so.
        empty = np.stack([image, np.full((30, 30), np.nan)])
        result = remove_background_by_flattening(
            ImageStack(empty, name="empty"), kind="multiplicative", **options
        )
        self.assertTrue(np.isnan(result.data[1]).all())
        with self.assertRaisesRegex(ValueError, "additive or multiplicative"):
            remove_background_by_flattening(stack, kind="ratio", **options)

    def test_filter_edges_and_insert_preserve_stack_shape_and_order(
        self,
    ) -> None:
        impulse = np.zeros((2, 7, 9), dtype=np.float64)
        impulse[:, 3, 4] = 100.0
        stack = ImageStack(impulse, name="filter")
        filtered = apply_image_filter(
            stack,
            method="gaussian",
            size=3,
            passes=1,
            sigma=1.0,
        )
        edges = detect_image_edges(
            stack,
            method="sobel",
            size=3,
            passes=1,
        )
        self.assertEqual(filtered.data.shape, stack.data.shape)
        self.assertEqual(edges.data.shape, stack.data.shape)
        self.assertLess(filtered.data[0, 3, 4], 100.0)
        self.assertGreater(float(np.max(edges.data)), 0.0)

        thresholded = threshold_image_stack(
            stack,
            method="manual",
            threshold=50.0,
            polarity="bright",
            output="binary",
        )
        self.assertEqual(thresholded.data.shape, stack.data.shape)
        self.assertEqual(float(thresholded.data[0, 3, 4]), 1.0)
        self.assertEqual(float(thresholded.data[0, 0, 0]), 0.0)

        addition = ImageStack(
            np.full((1, 7, 9), 5.0),
            name="addition",
        )
        inserted = insert_stack_data(
            stack,
            [addition],
            index=1,
            stacked_images=["source 0", "addition", "source 1"],
            stacked_sources=[
                {"source_item_id": "source", "source_layer": 0},
                {"source_item_id": "addition", "source_layer": 0},
                {"source_item_id": "source", "source_layer": 1},
            ],
        )
        np.testing.assert_allclose(inserted.data[1], 5.0)
        self.assertEqual(
            inserted.data_array.attrs["StackedImages"],
            ["source 0", "addition", "source 1"],
        )


    def test_insert_goes_on_numbering_layers_that_are_only_numbered(self):
        def joined(target_z, added_z, index, units="index"):
            target, addition = (
                ImageStack(np.zeros((len(z), 3, 4))).with_linear_axis_ranges(axis_units={"z": units})
                for z in (target_z, added_z)
            )
            for stack, z in ((target, target_z), (addition, added_z)):
                attrs = dict(stack.data_array.coords["z"].attrs)
                stack.data_array.coords["z"] = ("z", np.asarray(z, dtype=float), attrs)
            size = len(target_z) + len(added_z)
            result = insert_stack_data(
                target, [addition], index=index,
                stacked_images=[""] * size, stacked_sources=[{}] * size,
            )
            self.assertEqual(result.axis_units("z"), units)
            return result.z_coords.tolist()

        # The new layer was 0 again: 0, 1, 2, 0 and 0, 0, 1, 2.
        self.assertEqual(joined([0, 1, 2], [0], 3), [0, 1, 2, 3])
        self.assertEqual(joined([0, 1, 2], [0], 1), [0, 1, 2, 3])
        self.assertEqual(joined([0, 1], [0, 1, 2], 2), [0, 1, 2, 3, 4])
        self.assertEqual(joined([0, 1, 2], [0], 3, units=""), [0, 1, 2, 3])
        # Values of its own that follow on are kept, and so are energies.
        self.assertEqual(joined([0, 1, 2], [4.5], 3, units=""), [0, 1, 2, 4.5])
        self.assertEqual(joined([0, 1, 2], [0], 3, units="eV"), [0, 1, 2, 0])
        self.assertEqual(joined([700, 705], [702], 1, units="eV"), [700, 702, 705])
        # A stack that was numbered anew before stays as it is.
        self.assertEqual(joined([0, 1, 0], [0], 3), [0, 1, 0, 0])

    def test_insert_takes_images_at_other_positions_but_not_other_units(self):
        # A scan at another position joins the stack (its layers take the
        # stack's axes, as Stack selected images does); other units do not.
        target = ImageStack(np.zeros((1, 3, 4)), name="stack").with_linear_axis_ranges(
            x_range=(4.80, 4.83), y_range=(2.30, 2.32), axis_units={"x": "µm", "y": "µm"},
        )
        moved = ImageStack(np.ones((1, 3, 4)), name="w34").with_linear_axis_ranges(
            x_range=(4.85, 4.88), y_range=(2.27, 2.29), axis_units={"x": "µm", "y": "µm"},
        )
        sources = [{"source_item_id": "stack", "source_layer": 0}, {"source_item_id": "w34", "source_layer": 0}]
        inserted = insert_stack_data(
            target, [moved], index=1, stacked_images=["stack", "w34"], stacked_sources=sources,
        )
        np.testing.assert_array_equal(inserted.data[1], 1.0)
        np.testing.assert_array_equal(inserted.x_coords, target.x_coords)
        in_nm = moved.with_linear_axis_ranges(x_range=(4850.0, 4880.0), axis_units={"x": "nm"})
        with self.assertRaisesRegex(ValueError, "x-axis units"):
            insert_stack_data(
                target, [in_nm], index=1, stacked_images=["stack", "w34"], stacked_sources=sources,
            )

    def test_rotate_stack_turns_counter_clockwise_as_displayed(self):
        values = np.zeros((2, 21, 21))
        values[:, 10, 18] = 1.0  # right of the centre
        source = ImageStack(values).with_linear_axis_ranges(
            x_range=(0.0, 4.0),
            y_range=(0.0, 4.0),
        )
        quarter = rotate_stack(source, 90.0)
        self.assertEqual(quarter.data.shape, (2, 21, 21))
        # Row 0 is at the top: counter-clockwise takes it above the centre.
        for layer in quarter.data:
            self.assertEqual(
                np.unravel_index(np.nanargmax(layer), layer.shape), (2, 10)
            )
        back = rotate_stack(source, -90.0)
        self.assertEqual(
            np.unravel_index(np.nanargmax(back.data[0]), (21, 21)), (18, 10)
        )
        tilted = rotate_stack(source, 30.0)
        # The image grows to hold its corners; outside the source is NaN;
        # pixel spacing and the centre stay.
        self.assertEqual(tilted.data.shape, (2, 29, 29))
        self.assertTrue(np.isnan(tilted.data[0, 0, 0]))
        np.testing.assert_allclose(np.diff(tilted.x_coords), 0.2)
        self.assertAlmostEqual(
            float(np.mean(tilted.x_coords)), float(np.mean(source.x_coords))
        )
        values_top = np.zeros((1, 21, 21))
        values_top[0, 3, 10] = 1.0
        flipped = rotate_stack(ImageStack(values_top), 0.0, flip_y=True)
        self.assertEqual(
            np.unravel_index(np.nanargmax(flipped.data[0]), (21, 21)), (17, 10)
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            rotate_stack(source, float("nan"))

    def test_metadata_rotation_is_a_flip_and_a_rotate_by_fovrot(self):
        values = np.random.default_rng(2).random((1, 9, 12))
        source = ImageStack(values)
        source.data_array.attrs["FoVRot"] = 25.0
        rotated, applied = rotate_image_from_metadata(source)
        self.assertEqual(applied, -25.0)
        np.testing.assert_array_equal(
            rotated.data, rotate_stack(source, 25.0, flip_y=True).data
        )

    def test_centre_histograms_finds_the_peak_beside_stray_pixels(self):
        # A saturated pixel made each of the 256 bins wider than the noise:
        # the fit to the one full bin gave any centre and counted as good.
        rng = np.random.default_rng(7)
        noise = rng.normal(12.0, 30.0, (128, 128))
        few_counts = np.round(rng.normal(3.0, 0.5, (128, 128)))
        masked = noise.copy()
        masked[:, :80] = 12.0
        for name, clean, close in (("noise", noise, 1.5), ("few counts", few_counts, 0.1), ("masked", masked, 1.0)):
            right = float(np.median(clean))
            for strays in ([40000], [65535], [1e9], [-65535], [-65535, 65535], [65535] * 200):
                with self.subTest(name, strays=strays[:2], n=len(strays)):
                    image = clean.copy()
                    image.flat[: len(strays)] = strays
                    result, shifts, _unfitted = centre_stack_histograms(ImageStack(image[np.newaxis]))
                    self.assertAlmostEqual(shifts[0], right, delta=close)
                    np.testing.assert_allclose(result.data[0], image - shifts[0])

    def test_centre_histograms_keeps_the_whole_range_where_its_bins_are_fine(self):
        # Zeros around a ratio, and a stray that still leaves the noise
        # several bins: the histogram runs from the minimum to the maximum.
        rng = np.random.default_rng(7)
        ratio = rng.normal(1.0, 0.05, (128, 128))
        ratio[:, :100] = 0.0
        stray = rng.normal(12.0, 30.0, (128, 128))
        stray[5, 5] = 8000.0
        for image in (ratio, stray):
            low, high = float(image.min()), float(image.max())
            self.assertEqual(_range_without_strays(image.ravel(), low, high, 256), (low, high))

    def test_centre_histograms_subtracts_each_layers_gaussian_centre(self):
        rng = np.random.default_rng(4)
        values = np.stack(
            [rng.normal(0.3, 0.05, (60, 60)), rng.normal(-0.2, 0.02, (60, 60))]
        )
        values[0, 0, 0] = np.nan
        centre, fitted = gaussian_histogram_centre(values[0])
        self.assertTrue(fitted)
        self.assertAlmostEqual(centre, 0.3, delta=0.01)
        result, shifts, unfitted = centre_stack_histograms(ImageStack(values))
        self.assertEqual(unfitted, [])
        self.assertAlmostEqual(shifts[0], 0.3, delta=0.01)
        self.assertAlmostEqual(shifts[1], -0.2, delta=0.005)
        np.testing.assert_allclose(result.data, values - np.reshape(shifts, (2, 1, 1)))
        self.assertTrue(np.isnan(result.data[0, 0, 0]))
        # A flat image has no histogram to fit: it falls back.
        flat, fitted = gaussian_histogram_centre(np.full((4, 4), 7.0))
        self.assertEqual((flat, fitted), (7.0, False))
        with self.assertRaisesRegex(ValueError, "no finite"):
            gaussian_histogram_centre(np.full((3, 3), np.nan))
        # A layer without finite values stays as it is; the others centre.
        with_empty = np.stack([values[1], np.full((60, 60), np.nan)])
        result, shifts, unfitted = centre_stack_histograms(ImageStack(with_empty))
        self.assertEqual(unfitted, [1])
        self.assertEqual(shifts[1], 0.0)
        self.assertAlmostEqual(shifts[0], -0.2, delta=0.005)
        self.assertTrue(np.isnan(result.data[1]).all())

    def test_normalize_stack_by_stack_layerwise_single_layer_or_average(self):
        source = ImageStack(np.ones((3, 2, 2)))
        reference = ImageStack(
            np.stack([np.full((2, 2), 2.0), np.full((2, 2), 4.0), np.zeros((2, 2))])
        )
        np.testing.assert_allclose(
            normalize_stack_by_stack(source, reference).data[:, 0, 0],
            [0.5, 0.25, np.nan],
        )
        np.testing.assert_allclose(
            normalize_stack_by_stack(source, reference, layers=1).data[:, 0, 0],
            [0.25, 0.25, 0.25],
        )
        np.testing.assert_allclose(
            normalize_stack_by_stack(source, reference, layers=(0, 1)).data[:, 0, 0],
            [1 / 3, 1 / 3, 1 / 3],
        )
        with self.assertRaisesRegex(ValueError, "same number of layers"):
            normalize_stack_by_stack(ImageStack(np.ones((2, 2, 2))), reference)
        with self.assertRaisesRegex(ValueError, "X/Y shape"):
            normalize_stack_by_stack(ImageStack(np.ones((3, 2, 3))), reference)
        self.assertIsNone(parse_reference_layers("  ", 3))
        self.assertEqual(parse_reference_layers("2", 3), 2)
        self.assertEqual(parse_reference_layers("0 - 1", 3), (0, 1))
        for bad in ("3", "2-1", "0-3", "x", "1,2"):
            with self.assertRaises(ValueError):
                parse_reference_layers(bad, 3)

    @staticmethod
    def _coordinates(values, y=None, x=None):
        values = np.asarray(values, dtype=np.float64)
        _layers, rows, columns = values.shape
        return ImageStack.from_xarray(
            xr.DataArray(
                values,
                dims=("z", "y", "x"),
                coords={
                    "z": np.arange(values.shape[0], dtype=np.float64),
                    "y": xr.DataArray(
                        np.arange(rows, dtype=np.float64) if y is None else np.asarray(y, dtype=np.float64),
                        dims=("y",), attrs={"units": "um"},
                    ),
                    "x": xr.DataArray(
                        np.arange(columns, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64),
                        dims=("x",), attrs={"units": "um"},
                    ),
                },
            ),
            name="coordinates",
        )

    def test_quarter_turns_keep_every_pixel(self):
        # cos and sin of a quarter turn are 6e-17 off, which put the border
        # just outside the image: a row or column of it came out NaN (1010
        # pixels of a 1010 x 1010 image turned by 90 degrees).
        rng = np.random.default_rng(2)
        for size in (20, 21, 64, 101):
            image = rng.normal(size=(1, size, size))
            for angle, expected in (
                (90.0, np.rot90(image, 1, axes=(1, 2))),
                (180.0, image[:, ::-1, ::-1]),
                (270.0, np.rot90(image, 3, axes=(1, 2))),
                (-90.0, np.rot90(image, 3, axes=(1, 2))),
                (360.0, image),
            ):
                with self.subTest(size=size, angle=angle):
                    turned = rotate_stack(ImageStack(image, name="q"), angle)
                    np.testing.assert_array_equal(turned.data, expected)

    def test_layers_without_any_value_do_not_bend_those_beside_them(self):
        # They counted as 0 for the spline along z: 1000 everywhere became 966 to 1009.
        z = np.concatenate([np.arange(8.0), 8.0 + 2.0 * np.arange(7)])
        for coords in (z, -z):
            values = np.repeat(1000.0 + 50.0 * z[:, None, None], 4, axis=1).repeat(5, axis=2)
            values[[0, 6, 7]] = np.nan
            values[10, 1, 2] = np.nan
            stack = ImageStack(values, name="s")
            stack.data_array.coords["z"] = coords
            for method in ("linear", "cubic"):
                with self.subTest(method=method, falls=coords[-1] < 0):
                    found = resample_stack(stack, (39, 4, 5), method=method, source_name="s")
                    expected = 1000.0 + 50.0 * np.abs(found.data_array.coords["z"].values)
                    there = np.isfinite(found.data)
                    np.testing.assert_allclose(found.data[there], np.broadcast_to(expected[:, None, None], there.shape)[there])
                    self.assertTrue(there[2 * len(z):].any() and not there[0].any())
                    self.assertTrue(np.isnan(found.data[np.abs(np.abs(found.data_array.coords["z"].values) - 6.5) < 0.5]).all())

    def test_a_pixel_without_a_value_stays_a_local_gap(self):
        # One NaN pixel: a cubic spline turned the whole rotated image NaN
        # and refused to resample ("Array must not contain infs or nans").
        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(0)
        full = gaussian_filter(rng.normal(size=(1, 60, 70)), (0, 2, 2))
        holed = full.copy()
        holed[0, 30, 35] = np.nan
        for method, most in (("nearest", 1), ("linear", 4), ("cubic", 25)):
            with self.subTest(method=method, operation="rotate"):
                gap = rotate_stack(ImageStack(holed, name="g"), 10.0, interpolation=method).data[0]
                whole = rotate_stack(ImageStack(full, name="w"), 10.0, interpolation=method).data[0]
                inner = (slice(20, -20), slice(20, -20))
                count = int(np.isnan(gap[inner]).sum())
                self.assertTrue(1 <= count <= most, count)
                np.testing.assert_allclose(gap[inner][~np.isnan(gap[inner])], whole[inner][~np.isnan(gap[inner])], atol=2e-3)
            with self.subTest(method=method, operation="resample"):
                gap = resample_stack(ImageStack(holed, name="g"), (1, 90, 105), method=method, source_name="g").data[0]
                whole = resample_stack(ImageStack(full, name="w"), (1, 90, 105), method=method, source_name="w").data[0]
                count = int(np.isnan(gap).sum())
                self.assertTrue(1 <= count <= 3 * most, count)
                np.testing.assert_allclose(gap[~np.isnan(gap)], whole[~np.isnan(gap)], atol=2e-3)
        # A turn by nothing keeps the gap as it is (it grew to four pixels).
        same = rotate_stack(ImageStack(holed, name="g"), 0.0).data
        np.testing.assert_array_equal(np.isnan(same), np.isnan(holed))

    def test_fft_follows_the_direction_of_the_axes(self):
        # A wave whose crests run from upper left to lower right as shown.
        # With y coordinates running downward the transform was mirrored:
        # its peaks lay on the other diagonal.
        rows, columns = np.mgrid[0:64, 0:80]
        wave = np.cos(2 * np.pi * (5 * columns / 80 + 3 * rows / 64))[None]
        x = np.arange(80) * 0.2
        for y in (np.arange(64) * 0.2, (63 - np.arange(64)) * 0.2):
            with self.subTest(descending=bool(y[0] > y[-1])):
                transform = fft_magnitude_stack(self._coordinates(wave, y=y, x=x), source_name="w")
                row, column = np.unravel_index(np.argmax(transform.data[0]), transform.data[0].shape)
                kx, ky = transform.x_coords[column], transform.y_coords[row]
                # The wave's phase: 2 pi (kx x + ky y), y as the coordinates give it.
                along_y = 3 / 64 / (y[1] - y[0])
                self.assertAlmostEqual(abs(kx), 5 / 16)
                self.assertAlmostEqual(ky / kx, along_y / (5 / 16))

    def test_the_maps_of_a_composite_go_with_its_layers(self) -> None:
        # By its record, layer 0 of any choice of them was the first map.
        composite = ImageStack(np.arange(48.0).reshape(3, 4, 4), name="maps")
        composite.data_array.attrs["pyathina_rgb_composite"] = {
            "mode": "rgb", "channels": [{"name": name} for name in ("Fe", "Co", "Ni")],
        }

        def names(stack) -> list:
            record = stack.data_array.attrs["pyathina_rgb_composite"]
            self.assertEqual(record["mode"], "rgb")
            return [channel.get("name") for channel in record["channels"]]

        self.assertEqual(names(select_stack_layers(composite, [2, 0], source_name="maps")), ["Ni", "Fe"])
        self.assertEqual(names(remove_stack_layers(composite, [0], source_name="maps")), ["Co", "Ni"])
        self.assertEqual(names(bin_stack(composite, (1, 2, 2), source_name="maps")), ["Fe", "Co", "Ni"])
        added = insert_stack_data(
            composite, [ImageStack(np.ones((1, 4, 4)), name="Mn")], index=1,
            stacked_images=["Fe", "Mn", "Co", "Ni"], stacked_sources=[{}] * 4,
        )
        self.assertEqual(names(added), ["Fe", None, "Co", "Ni"])
        self.assertEqual(names(composite), ["Fe", "Co", "Ni"])
        # A mean of the maps is none of them.
        for mean in (average_stack(composite), bin_stack(composite, (3, 1, 1), source_name="maps")):
            self.assertNotIn("pyathina_rgb_composite", mean.data_array.attrs)


class EmptyPixelTests(unittest.TestCase):
    """Beside pixels without a value (the corners a turned image leaves
    empty) Filter, Flatten and Edges mixed in the image's median. Here the
    six columns on the right are empty; the image does not change along x,
    so neither may the result."""

    @staticmethod
    def _stack(column) -> ImageStack:
        image = np.repeat(np.asarray(column, dtype=np.float64)[:, None], 20, axis=1)
        image[:, 14:] = np.nan
        return ImageStack(image[None], name="turned")

    def _same_in_every_column(self, result: ImageStack) -> np.ndarray:
        image = result.data[0]
        self.assertTrue(np.isnan(image[:, 14:]).all())
        # To the rounding of single precision, in which OpenCV works.
        np.testing.assert_allclose(image[:, :14], np.repeat(image[:, :1], 14, axis=1), rtol=1e-6)
        return image[:, 0]

    def test_filters(self) -> None:
        stack = self._stack([3000.0] * 8 + [1000.0] * 12)
        for method in ("average", "gaussian", "median", "bilateral", "unsharp"):
            with self.subTest(method=method):
                column = self._same_in_every_column(
                    apply_image_filter(stack, method=method, size=5, passes=2)
                )
                np.testing.assert_allclose(column[[0, 1, -2, -1]], [3000, 3000, 1000, 1000], rtol=1e-6)

    def test_flatten(self) -> None:
        stack = self._stack([3000.0] * 10 + [1000.0] * 14)
        for method in ("average", "gaussian", "median"):
            with self.subTest(method=method):
                column = self._same_in_every_column(
                    remove_background_by_flattening(stack, size=5, passes=1, method=method)
                )
                np.testing.assert_allclose(column[[0, 1, -2, -1]], 0.0, atol=1e-9)

    def test_edges_of_a_slope(self) -> None:
        # Sobel's and Scharr's weights add up to 8 and 32 times the slope.
        stack = self._stack(10.0 * np.arange(20))
        for method, gradient in (("sobel", 80.0), ("scharr", 320.0), ("laplacian", 0.0)):
            with self.subTest(method=method):
                column = self._same_in_every_column(detect_image_edges(stack, method=method))
                np.testing.assert_allclose(column[1:-1], gradient, atol=1e-9)

    def test_a_layer_without_any_value(self) -> None:
        empty = ImageStack(np.full((1, 6, 7), np.nan), name="empty")
        self.assertTrue(np.isnan(apply_image_filter(empty, method="average", size=3, passes=1).data).all())


class OtsuTests(unittest.TestCase):
    """Threshold, Domain segmentation and Particle analysis split an image by
    Otsu's method at the border between the two classes. It was the centre of
    a histogram bin: a grey level in the upper half of the bin fell on the
    wrong side."""

    def test_few_grey_levels(self) -> None:
        # 500 pixels of 0, 5225 of 30 and 4275 of 50. Between-class variance,
        # n1*n2*(m1 - m2)**2: 500*9500*39**2 = 7.2e9 between 0 and 30,
        # 5725*4275*(50 - 27.38)**2 = 1.25e10 between 30 and 50.
        image = np.full((100, 100), 30.0)
        image[:, 55:] = 50.0
        image[:5] = 0.0
        self.assertEqual(otsu_border(image), 40.0)
        stack = ImageStack(image[None], name="levels")
        axis = np.arange(100.0)
        for polarity, right in (("bright", image == 50.0), ("dark", image <= 30.0)):
            with self.subTest(polarity=polarity):
                found = threshold_image_stack(stack, method="otsu", polarity=polarity).data[0]
                np.testing.assert_array_equal(found > 0, right)
                domains = segment_domains(stack, method="otsu", mode=polarity, min_size=0, fill_holes=False)
                np.testing.assert_array_equal(domains.data[0] > 0, right)
                particles = analyze_particles(
                    image, x_coords=axis, y_coords=axis, polarity=polarity, gaussian_sigma=0.0, min_area=1,
                    fill_holes=False, exclude_border=False, watershed_enabled=False,
                )
                np.testing.assert_array_equal(particles.labels > 0, right)
                self.assertEqual(particles.threshold, 40.0)
        # Domains of both signs: ±50 over a neutral ±30 and 0.
        signs = np.where(np.arange(100)[:, None] % 2, 1.0, -1.0)
        signed = segment_domains(
            ImageStack((image * signs)[None], name="signed"), method="otsu", mode="signed", min_size=0, fill_holes=False
        ).data[0]
        np.testing.assert_array_equal(signed, np.where(image == 50.0, np.where(signs > 0, 2, 1), 0))

    def test_the_split_of_the_largest_variance(self) -> None:
        """Images of few counts against a search through every split."""
        for seed in range(20):
            rng = np.random.default_rng(seed)
            mean = np.where(np.arange(60) < 30, rng.uniform(1, 5), rng.uniform(6, 15))
            values = rng.poisson(mean, size=(40, 60)).astype(float)
            best = max(
                np.unique(values)[:-1],
                key=lambda level: (values <= level).sum() * (values > level).sum()
                * (values[values <= level].mean() - values[values > level].mean()) ** 2,
            )
            with self.subTest(seed=seed):
                np.testing.assert_array_equal(values > otsu_border(values), values > best)

    def test_yen_splits_at_the_border_too(self) -> None:
        """Its threshold was the centre of a histogram bin as well
        (2026-12-13)."""
        changed = 0
        axis = np.arange(100.0)
        for seed in range(12):
            rng = np.random.default_rng(seed)
            mean = np.where(axis < 50, rng.uniform(1, 5), rng.uniform(6, 15))
            image = rng.poisson(mean, size=(100, 100)).astype(float)
            centre, edges = threshold_yen(image), np.histogram_bin_edges(image, 256)
            right = image >= edges[np.flatnonzero(edges < centre)[-1] + 1]
            changed += np.any((image > centre) != right)
            with self.subTest(seed=seed):
                domains = segment_domains(
                    ImageStack(image[None], name="few counts"),
                    method="yen", mode="bright", min_size=0, fill_holes=False,
                )
                np.testing.assert_array_equal(domains.data[0] > 0, right)
                particles = analyze_particles(
                    image, x_coords=axis, y_coords=axis, threshold_method="yen", gaussian_sigma=0.0,
                    min_area=1, fill_holes=False, exclude_border=False, watershed_enabled=False,
                )
                np.testing.assert_array_equal(particles.labels > 0, right)
        self.assertGreater(changed, 0)

    def test_many_grey_levels(self) -> None:
        # Two groups far apart: the border lies in the middle between them.
        rng = np.random.default_rng(0)
        low, high = rng.uniform(0.0, 1.0, 5000), rng.uniform(3.0, 4.0, 3000)
        border = otsu_border(np.concatenate([low, high]))
        self.assertAlmostEqual(border, 0.5 * (low.max() + high.min()), places=12)
        # Groups that overlap: each bin of the histogram on one side.
        values = rng.normal(np.repeat([0.0, 2.0], 4000), 0.8)
        edges = np.histogram_bin_edges(values, 256)
        above = np.histogram(values[values >= otsu_border(values)], edges)[0] > 0
        self.assertTrue((np.histogram(values[values < otsu_border(values)], edges)[0][above] == 0).all())
        self.assertAlmostEqual(otsu_border(values), 1.0, delta=0.1)


class IgorGaussianTests(unittest.TestCase):
    """The Gaussian of Filter and Flatten is Igor's MatrixFilter gauss. The
    numbers are Igor Pro 9.05's (MatrixFilter on double-precision waves)."""

    # Igor's 1D weights, from the centre out: the sums of the rows of its
    # kernel (MatrixFilter/N=n gauss of a single bright pixel).
    IGOR_WEIGHTS = {
        3: (0.6627901124621005, 0.16860494376894974),
        5: (0.34139596220636736, 0.2424554502343386, 0.0868465686624776),
        9: (
            0.1757106888797033,
            0.1613026766634701,
            0.1247876920042837,
            0.08135583671770255,
            0.044698450174692136,
        ),
    }

    @staticmethod
    def _probe() -> np.ndarray:
        # Igor: Make/D/N=(12,9) img = sin(1.3*p + 0.7*q*q) + 0.1*p, with p
        # along x and q along y: 9 rows of 12 here.
        y, x = np.mgrid[0:9, 0:12].astype(np.float64)
        return np.sin(1.3 * x + 0.7 * y * y) + 0.1 * x

    def test_the_kernel_is_igors(self):
        # The previous Gaussian (sigma 1 whatever the size) gave 0.452 for
        # the centre weight of a 3 x 3 matrix; Igor gives 0.663.
        for size, half_weights in self.IGOR_WEIGHTS.items():
            with self.subTest(size=size):
                weights = np.r_[half_weights[:0:-1], half_weights]
                bright = np.zeros((1, 21, 23))
                bright[0, 10, 11] = 1.0
                result = apply_image_filter(
                    ImageStack(bright, name="b"), method="gaussian", size=size, passes=1
                ).data[0]
                half = (size - 1) // 2
                expected = np.zeros((21, 23))
                expected[10 - half:11 + half, 11 - half:12 + half] = np.outer(weights, weights)
                np.testing.assert_allclose(result, expected, rtol=0, atol=1e-16)
        # The outermost weight is exp(-1.17^2) of the centre whatever the size.
        for size in (3, 7, 31, 333):
            weights = igor_gauss_weights(size)
            self.assertAlmostEqual(weights[0] / weights[(size - 1) // 2], np.exp(-1.17**2), places=14)
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        np.testing.assert_array_equal(igor_gauss_weights(1), [1.0])
        with self.assertRaisesRegex(ValueError, "odd"):
            igor_gauss_weights(4)

    def test_filter_and_flatten_give_igors_results_at_the_edges(self):
        # Igor: MatrixFilter/N=5/P=2 gauss img (edges repeat the edge pixel).
        image = self._probe()
        igor = {  # (row, column): Igor's value
            (0, 0): 0.36102663467742935,
            (0, 11): 1.3970614269942705,
            (8, 0): 0.3427798749241883,
            (8, 11): 1.2534283277439497,
            (4, 6): 0.6306455070212156,
        }
        stack = ImageStack(image[np.newaxis], name="img")
        filtered = apply_image_filter(stack, method="gaussian", size=5, passes=2).data[0]
        flattened = remove_background_by_flattening(stack, size=5, passes=2, method="gaussian").data[0]
        for (row, column), value in igor.items():
            with self.subTest("Filter", row=row, column=column):
                self.assertAlmostEqual(filtered[row, column], value, places=13)
            with self.subTest("Flatten", row=row, column=column):
                # Igor athina's Flatten: the image minus the filtered image.
                self.assertAlmostEqual(flattened[row, column], image[row, column] - value, places=13)
        # One pass.
        once = apply_image_filter(stack, method="gaussian", size=5, passes=1).data[0]
        self.assertAlmostEqual(once[0, 0], 0.37967423091592645, places=13)
        self.assertAlmostEqual(once[8, 11], 1.3685281970773837, places=13)
        self.assertAlmostEqual(once[7, 3], 0.20487742006142656, places=13)

    def test_sigma_does_not_change_the_gaussian(self):
        stack = ImageStack(self._probe()[np.newaxis], name="img")
        results = [
            apply_image_filter(stack, method="gaussian", size=7, passes=1, sigma=sigma).data
            for sigma in (0.5, 1.0, 7.0)
        ]
        np.testing.assert_array_equal(results[0], results[1])
        np.testing.assert_array_equal(results[0], results[2])
        # Unsharp still takes its width from sigma.
        narrow, wide = (
            apply_image_filter(stack, method="unsharp", size=7, passes=1, sigma=sigma).data
            for sigma in (0.5, 3.0)
        )
        self.assertFalse(np.allclose(narrow, wide))

    def test_bilateral_is_the_filter_itself_whatever_the_range(self):
        # OpenCV's table of 4096 weights over the range of the image: with one
        # hot pixel its steps were wider than sigma, everywhere; and an image
        # in A came back unsmoothed.
        def written_out(image, size, sigma):
            reach = size // 2
            around = np.pad(image, reach, mode="edge")
            result = np.empty(image.shape)
            y, x = np.mgrid[-reach : reach + 1, -reach : reach + 1]
            near = np.where(x * x + y * y <= reach * reach, np.exp(-(x * x + y * y) / (2 * sigma**2)), 0.0)
            for row, column in np.ndindex(image.shape):
                part = around[row : row + size, column : column + size]
                weights = near * np.exp(-((part - image[row, column]) ** 2) / (2 * sigma**2))
                result[row, column] = (weights * part).sum() / weights.sum()
            return result

        noise = np.random.default_rng(1).normal(0.0, 3.0, (24, 31))
        image = np.rint(np.where(np.arange(31) < 15, 1000.0, 1040.0) + noise)
        hot = image.copy()
        hot[5, 6] = 60000.0
        for name, values, size, sigma in (
            ("counts", image, 5, 1.0), ("hot", hot, 5, 1.0), ("hot, wider", hot, 5, 5.0),
            ("hot, far beyond sigma", hot, 17, 0.5), ("A", image * 1e-12, 5, 1.0),
        ):
            with self.subTest(name):
                found = apply_image_filter(
                    ImageStack(values[None]), method="bilateral", size=size, passes=1, sigma=sigma
                ).data[0]
                right = written_out(values, size, sigma)
                self.assertLess(np.abs(found - right).max(), 2e-3 * np.std(image) * (1e-12 if name == "A" else 1.0))
        # OpenCV up to a range of 1000 sigma, the sum written out beyond: the same on both sides.
        slope = np.linspace(0.0, 1.0, 31) * np.ones((24, 1)) + noise / 3000.0
        for wide in (990.0, 1010.0):
            values = (slope - slope.min()) / np.ptp(slope) * wide * 2.0
            found = apply_image_filter(ImageStack(values[None]), method="bilateral", size=5, passes=1, sigma=2.0).data[0]
            self.assertLess(np.abs(found - written_out(values, 5, 2.0)).max(), 0.02 * 2.0)
        flat = apply_image_filter(ImageStack(np.full((1, 4, 5), 0.1)), method="bilateral", size=3, passes=1)
        np.testing.assert_allclose(flat.data, 0.1, rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
