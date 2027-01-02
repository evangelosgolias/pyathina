"""Stage 2 of complex data: the tools. Copy-like and linear operations keep
complex values (checked against numpy and against the same operation on
the real and imaginary parts done here); tools that need real values take
the part the window shows; Remove phase ramp. Expected values come from
numpy or from the definitions, not from athina's own code paths."""

from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import chunks as chunk_ops
from pyathina import complex_data, complex_dialogs, image_operations as ops
from pyathina.analysis import area_statistic
from pyathina.experiment import Experiment
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.operation_dialogs import CombineChunksDialog
from pyathina.processing import (
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_PHASE,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    apply_shift,
    apply_warp,
)
from pyathina.profile_sampling import sample_line_profile_from_points
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from pyathina.xmcd import calculate_image_expression_stack, evaluate_image_expression
from tests.main_window_case import MainWindowTestCase


def _values(shape=(3, 10, 12), seed=0, dtype=np.complex64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)


def _parts(function, values: np.ndarray, **stack_kwargs) -> np.ndarray:
    """``function`` of the real and of the imaginary part, done here."""
    real = function(ImageStack(np.ascontiguousarray(values.real), name="re", **stack_kwargs))
    imag = function(ImageStack(np.ascontiguousarray(values.imag), name="im", **stack_kwargs))
    return np.asarray(real.data) + 1j * np.asarray(imag.data)


class LinearOperationTests(unittest.TestCase):
    def test_average_and_binning_are_complex_means(self) -> None:
        values = _values()
        average = ops.average_stack(ImageStack(values, name="z"))
        self.assertEqual(average.data.dtype, np.complex128)
        np.testing.assert_allclose(average.data[0], values.astype(np.complex128).mean(axis=0))
        binned = ops.bin_stack(ImageStack(values, name="z"), (1, 2, 3), source_name="z")
        expected = values.astype(np.complex128).reshape(3, 5, 2, 4, 3).mean(axis=(2, 4))
        np.testing.assert_allclose(binned.data, expected)

    def test_real_data_keep_their_type(self) -> None:
        real = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        self.assertEqual(ops.average_stack(ImageStack(real, name="r")).data.dtype, np.float64)
        self.assertEqual(
            ops.bin_stack(ImageStack(real, name="r"), (1, 1, 2), source_name="r").data.dtype,
            np.float64,
        )

    def test_resampling_rotation_and_linear_filters_go_by_parts(self) -> None:
        values = _values(seed=1)
        cases = {
            "resample": lambda stack: ops.resample_stack(
                stack, (3, 15, 7), method="cubic", source_name="z"
            ),
            "rotate": lambda stack: ops.rotate_stack(stack, 23.0),
            "gaussian": lambda stack: ops.apply_image_filter(
                stack, method="gaussian", size=5, passes=2
            ),
            "unsharp": lambda stack: ops.apply_image_filter(
                stack, method="unsharp", size=3, passes=1, sigma=1.5
            ),
            "average": lambda stack: ops.apply_image_filter(
                stack, method="average", size=3, passes=1
            ),
        }
        for name, function in cases.items():
            with self.subTest(name):
                result = function(ImageStack(values, name="z"))
                self.assertTrue(np.iscomplexobj(result.data))
                np.testing.assert_allclose(
                    result.data, _parts(function, values), rtol=1e-6, atol=1e-6, equal_nan=True
                )

    def test_median_filter_refuses_complex_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "real values"):
            ops.apply_image_filter(
                ImageStack(_values(), name="z"), method="median", size=3, passes=1
            )

    def test_fft_of_complex_images(self) -> None:
        values = _values(seed=2)
        result = ops.fft_magnitude_stack(ImageStack(values, name="z"), source_name="z")
        self.assertEqual(result.data.dtype, np.float32)
        expected = np.abs(np.fft.fftshift(np.fft.fft2(values.astype(np.complex128)), axes=(1, 2)))
        np.testing.assert_allclose(result.data, expected, rtol=1e-5)

    def test_normalising_divides_complex_values(self) -> None:
        values = _values(seed=3)
        reference = _values(shape=(3, 10, 12), seed=4)
        by_image = ops.normalize_stack_by_image(
            ImageStack(values, name="z"), ImageStack(reference[:1], name="ref")
        )
        np.testing.assert_allclose(
            by_image.data, values.astype(complex) / reference[:1].astype(complex), rtol=1e-12
        )
        by_stack = ops.normalize_stack_by_stack(
            ImageStack(values, name="z"), ImageStack(reference, name="ref")
        )
        np.testing.assert_allclose(by_stack.data, values.astype(complex) / reference.astype(complex))
        real_reference = np.abs(reference) + 1.0
        by_real = ops.normalize_stack_by_stack(
            ImageStack(values, name="z"), ImageStack(real_reference, name="ref"), layers=(0, 1)
        )
        np.testing.assert_allclose(
            by_real.data, values.astype(complex) / real_reference[:2].astype(np.float64).mean(axis=0)
        )

    def test_a_pixel_normalised_by_zero_has_no_value_in_either_part(self) -> None:
        # The imaginary part was 0 there: a number that counted in its mean.
        reference = np.ones((1, 4, 6))
        reference[0, :, :3] = 0.0
        for dtype in (np.complex64, np.complex128):
            source = ImageStack(np.full((2, 4, 6), 3 + 4j, dtype=dtype), name="z")
            dim = reference.copy()
            dim[0, :, :3] = 0.001
            results = {
                "image": ops.normalize_stack_by_image(source, ImageStack(reference, name="ref")),
                "complex image": ops.normalize_stack_by_image(source, ImageStack(reference.astype(dtype), name="ref")),
                "left out": ops.normalize_stack_by_image(source, ImageStack(dim, name="ref"), leave_out=5.0),
                "stack": ops.normalize_stack_by_stack(
                    source, ImageStack(np.repeat(reference, 2, axis=0), name="ref")
                ),
            }
            for name, result in results.items():
                with self.subTest(name, dtype=dtype):
                    for part, value in (("real", 3.0), ("imaginary", 4.0)):
                        values = complex_data.component(result.data, part)
                        self.assertTrue(np.isnan(values[:, :, :3]).all())
                        np.testing.assert_allclose(values[:, :, 3:], value)
            line = ops.normalize_stack_by_line(source, np.array([0.0, 2.0])).data
            self.assertTrue(np.isnan(line[0].imag).all() and np.isnan(line[0].real).all())
            np.testing.assert_allclose(line[1], 1.5 + 2j)

    def test_a_t_profile_of_an_unwrapped_phase_stays_on_its_turns(self) -> None:
        y, x = np.mgrid[0:10, 0:12]
        true = 2.0 + 0.5 * np.arange(15)[:, None] + 0.8 * np.arange(3)[None, :]
        values = np.exp(1j * (true[..., None, None] + 0.6 * (x - 5.5) - 0.3 * (y - 4.5)))
        psi, mask = ImageStack(values, name="psi"), np.ones((10, 12), dtype=bool)
        for degrees, turn in ((False, 2 * np.pi), (True, 360.0)):
            part = complex_data.ShownPart("phase", degrees=degrees, unwrap=True)
            profile = chunk_ops.t_profile(psi, mask, 1, part=part) * 2 * np.pi / turn
            np.testing.assert_allclose(np.diff(profile), 0.5, atol=1e-6)
            tz = chunk_ops.tz_map(psi, mask, part=part).data[0] * 2 * np.pi / turn
            np.testing.assert_allclose(tz - tz[0, 0], true - true[0, 0], atol=1e-5)

    def test_a_region_of_an_unwrapped_phase_is_that_of_the_extracted_one(self) -> None:
        # Also with a chunk without its first layer, and an empty (zero) border.
        true = np.deg2rad(100.0) * np.add.outer(np.arange(4), np.arange(3))
        values = np.exp(1j * true)[..., None, None] * np.ones((8, 9))
        values[1, 0] = complex(np.nan, np.nan)
        values[:, :, :, 6:] = 0.0
        values[2, 1, 3, 3] = complex(np.nan, np.nan)
        mask = np.zeros((8, 9), dtype=bool)
        mask[2:6, 2:6] = True
        with_border = mask.copy()
        with_border[2:6, 6:8] = True
        for degrees, turn in ((False, 2 * np.pi), (True, 360.0)):
            part = complex_data.ShownPart("phase", degrees=degrees, unwrap=True)
            psi = ImageStack(values, name="psi")
            alone = chunk_ops.tz_map(psi, mask, part=part).data[0] / turn
            known = np.isfinite(alone)
            self.assertEqual(np.argwhere(~known).tolist(), [[1, 0]])
            np.testing.assert_allclose((alone - alone[0, 1])[known], ((true - true[0, 1]) / (2 * np.pi))[known], atol=1e-6)
            extracted = part.stack(psi).data.astype(np.float64)
            for region in (mask, with_border):
                for statistic, of_pixels in (("mean", np.nanmean), ("sum", np.nansum)):
                    pixels = extracted[:, :, region]
                    found = chunk_ops.tz_map(psi, region, statistic, part=part).data[0]
                    np.testing.assert_allclose(found[known], of_pixels(pixels[known], axis=1), rtol=1e-5)

    def test_what_has_no_value_has_none_in_both_parts(self) -> None:
        # The imaginary part was 0, and lowered a mean of it.
        for dtype in (np.complex64, np.complex128):
            values = np.full((2, 1, 1, 3), 3 + 8j, dtype)
            values[1, 0, 0, 1] = values[:, 0, 0, 2] = complex(np.nan, np.nan)
            for how, wanted in (("mean", [8.0, 8.0, np.nan]), ("sum", [16.0, np.nan, np.nan])):
                reduced = chunk_ops.reduce_chunks(ImageStack(values, name="psi"), how)
                self.assertEqual(reduced.data.dtype, dtype)
                np.testing.assert_array_equal(complex_data.part_stack(reduced, "imaginary").data[0, 0], wanted)
        # A region without a value, too.
        nothing = area_statistic(np.full((2, 3), complex(np.nan, np.nan)))
        self.assertTrue(np.isnan(nothing.real).all() and np.isnan(nothing.imag).all())

    def test_chunks_reduce_to_complex_means_and_t_profiles_take_a_part(self) -> None:
        values = _values(shape=(4, 2, 5, 6), seed=5)
        values[1, 0, 2, 3] = complex(np.nan, np.nan)
        stack = ImageStack(values, name="z4")
        mean = chunk_ops.reduce_chunks(stack, "mean")
        self.assertEqual(mean.data.dtype, np.complex64)
        expected = np.nanmean(values.astype(np.complex128), axis=0)
        np.testing.assert_allclose(mean.data, expected, rtol=1e-6)
        mask = np.zeros((5, 6), dtype=bool)
        mask[1:4, 2:5] = True
        phase = chunk_ops.t_profile(stack, mask, 1, part=complex_data.ShownPart("phase"))
        # A phase is an angle: its circular mean; unwrapped, the ordinary one.
        directions = np.exp(1j * np.angle(values[:, 1][:, mask]).astype(np.float64))
        np.testing.assert_allclose(phase, np.angle(directions.mean(axis=1)), rtol=1e-5)
        shown = complex_data.ShownPart("phase", unwrap=True)
        flat = np.stack([shown.values(chunk[1])[mask] for chunk in values])
        # (but for the whole turns that bring the chunks together)
        turns = (chunk_ops.t_profile(stack, mask, 1, part=shown) - flat.astype(np.float64).mean(axis=1)) / (2 * np.pi)
        np.testing.assert_allclose(turns, np.round(turns), atol=1e-6)
        tz = chunk_ops.tz_map(stack, mask, part=complex_data.ShownPart("magnitude"))
        # The region's mean, a missing value left out (as for real data).
        np.testing.assert_allclose(
            tz.data[0], np.nanmean(np.abs(values[:, :, mask]).astype(np.float64), axis=2), rtol=1e-6
        )

    def test_the_t_z_map_keeps_the_unit_of_a_phase(self) -> None:
        # Phases of +3 and -3 rad in turns are 0.28 rad apart: without the
        # unit, Binning of the map made 0 rad of them.
        phase = np.where(np.add.outer(np.arange(6), np.arange(4)) % 2, -3.0, 3.0)[:, :, None, None] * np.ones((5, 7))
        mask = np.ones((5, 7), dtype=bool)
        real = ImageStack(phase, name="phi")
        real.data_array.attrs["units"] = "rad"
        shown = complex_data.ShownPart("phase")
        for tz in (
            chunk_ops.tz_map(real, mask),
            chunk_ops.tz_map(ImageStack(np.exp(1j * phase), name="psi"), mask, part=shown),
        ):
            self.assertEqual(tz.data_array.attrs["units"], "rad")
            binned = ops.bin_stack(tz, (1, 2, 2), source_name="tz").data
            np.testing.assert_allclose(np.abs(binned), np.pi, rtol=1e-6)
        # A sum of angles is no angle; an unwrapped phase stays an amount.
        self.assertNotIn("units", chunk_ops.tz_map(real, mask, "sum").data_array.attrs)
        steps = np.where(np.arange(6)[:, None] < 3, 0.3, 5.9)[:, :, None, None] * np.ones((4, 5, 7))
        psi = ImageStack(np.exp(1j * steps), name="psi")
        for tz in (
            chunk_ops.tz_map(psi, mask, part=complex_data.ShownPart("phase", unwrap=True)),
            chunk_ops.tz_map(complex_data.extract_stack(psi, "phase", unwrap=True), mask),
        ):
            self.assertEqual(tz.data_array.attrs["units"], "rad")
            self.assertIsNone(ops.angle_period(tz))
        counts = ImageStack(np.ones((2, 3, 5, 7)), name="counts")
        counts.data_array.attrs["units"] = "ph"
        self.assertEqual(chunk_ops.tz_map(counts, mask, "sum").data_array.attrs["units"], "ph")
        self.assertNotIn("units", chunk_ops.tz_map(ImageStack(np.ones((2, 3, 5, 7)), name="n"), mask).data_array.attrs)

    def test_parts_of_values_in_rad_are_no_angles(self) -> None:
        # exp(i phi) with the unit of phi: the average of its imaginary part
        # was a circular mean of numbers that are no angles.
        rng = np.random.default_rng(1)
        phase = np.where(rng.random((1, 12, 12)) < 0.6, 1.2, -1.2)
        values = np.exp(1j * phase)
        history = [
            {"operation": "extract_complex_part"},
            {"operation": "console", "parameters": {"command": "z = np.exp(1j * phase)"}},
        ]
        for units in ("rad", "°"):
            stack = ImageStack(values.copy(), name="z")
            stack.data_array.attrs.update({"units": units, IMAGE_OPERATIONS_METADATA_KEY: history})
            # The record of the dataset it was made of says nothing of it.
            old = {"operation": "extract", "part": "real"}
            stack.data_array.attrs[complex_data.COMPLEX_METADATA_KEY] = old
            filtered = ops.apply_image_filter(stack, method="average", size=3, passes=1)
            np.testing.assert_allclose(filtered.data[0, 5, 5], values[0, 4:7, 4:7].mean(), rtol=1e-6)
            self.assertEqual(filtered.data_array.attrs["units"], units)
            self.assertEqual(filtered.data_array.attrs[complex_data.COMPLEX_METADATA_KEY], old)
            between = ops.resample_stack(stack, (1, 12, 23), method="linear", source_name="z").data
            np.testing.assert_allclose(between[0, :, 1], values[0, :, :2].mean(axis=1), rtol=1e-6)
            for part in ("real", "imaginary", "magnitude"):
                self.assertIsNone(ops.angle_period(complex_data.part_stack(stack, part)), part)
                extracted = complex_data.extract_stack(stack, part)
                extracted.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                    *history, {"operation": "extract_complex_part"},
                ]
                self.assertIsNone(ops.angle_period(extracted), part)
                self.assertEqual(ops.interpolation_for(extracted), "linear")
            self.assertIsNone(ops.angle_period(complex_data.part_stack(stack, "phase", unwrap=True)))
            self.assertAlmostEqual(ops.angle_period(complex_data.part_stack(stack, "phase")), 2.0 * np.pi)
            # A phase the console makes of the parts is one of directions again.
            shown = complex_data.part_stack(stack, "imaginary")
            shown.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                *history, {"operation": "console", "parameters": {"command": "p = np.arctan2(im, re)"}},
            ]
            self.assertIsNotNone(ops.angle_period(shown))


class AlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        y, x = np.mgrid[0:64, 0:64]
        base = (
            np.exp(-((x - 30) ** 2 + (y - 28) ** 2) / 60.0)
            + 0.3 * np.exp(-((x - 45) ** 2 + (y - 40) ** 2) / 20.0)
            + 0.05 * rng.normal(size=(64, 64))
        )
        first = (1 + base) * np.exp(1j * 0.05 * x)
        second = np.roll(np.roll(first, 3, axis=0), -2, axis=1)
        self.values = np.stack([first, second]).astype(np.complex64)

    def test_shift_and_warp_move_both_parts(self) -> None:
        image = self.values[0]
        moved = apply_shift(image, (1.3, -0.4))
        np.testing.assert_allclose(
            moved, apply_shift(image.real, (1.3, -0.4)) + 1j * apply_shift(image.imag, (1.3, -0.4))
        )
        matrix = np.array([[1.0, 0.02, 1.5], [-0.02, 1.0, -0.7], [0, 0, 1]], dtype=np.float32)
        warped = apply_warp(image, matrix)
        np.testing.assert_allclose(
            warped, apply_warp(image.real.copy(), matrix) + 1j * apply_warp(image.imag.copy(), matrix)
        )

    def test_drift_is_estimated_on_the_magnitude_and_moves_both_parts(self) -> None:
        inner = (slice(6, -6), slice(6, -6))
        for method, reference_mode in (
            (ALIGNMENT_METHOD_PHASE, "global_reference"),
            (ALIGNMENT_METHOD_ECC, "global_reference"),
            (ALIGNMENT_METHOD_PHASE, ALIGNMENT_REFERENCE_CUMULATIVE),
        ):
            with self.subTest(method=method, reference=reference_mode):
                aligned, shifts, transforms, models = align_stack_to_reference(
                    self.values, 0, method=method, reference_mode=reference_mode
                )
                _magnitude, magnitude_shifts, _t, _m = align_stack_to_reference(
                    np.abs(self.values), 0, method=method, reference_mode=reference_mode
                )
                self.assertEqual(aligned.dtype, np.complex64)
                np.testing.assert_allclose(shifts, magnitude_shifts)
                np.testing.assert_allclose(shifts[1], [-3.0, 2.0], atol=0.05)
                np.testing.assert_array_equal(aligned[0], self.values[0])  # the reference
                np.testing.assert_allclose(aligned[1][inner], self.values[0][inner], atol=1e-3)
        aligned, shifts, _transforms, _models = align_stack_multi_roi_translation(
            self.values, [(10, 10, 40, 40), (5, 5, 30, 30)], 0
        )
        self.assertEqual(aligned.dtype, np.complex64)
        np.testing.assert_allclose(
            aligned[1], apply_shift(self.values[1], shifts[1]), rtol=1e-6
        )


class PhaseRampTests(unittest.TestCase):
    def test_known_ramps_are_found_exactly(self) -> None:
        rows, columns = np.indices((40, 50))
        envelope = 1 + 0.5 * np.cos(rows / 7.0)
        for a, b, c in ((0.3, -0.2, 1.0), (2.5, -2.9, -3.0), (0.0, 0.0, 0.7)):
            values = envelope * np.exp(1j * (a * columns + b * rows + c))
            fit = complex_data.phase_ramp_fit(values)
            np.testing.assert_allclose(fit, (a, b, c), atol=1e-12)
            flat = complex_data.remove_phase_ramp(values, fit)
            np.testing.assert_allclose(np.angle(flat), 0.0, atol=1e-12)
            np.testing.assert_allclose(np.abs(flat), envelope)

    def test_offset_only_region_and_missing_pixels(self) -> None:
        rows, columns = np.indices((20, 30))
        values = 2.0 * np.exp(1j * (0.4 * columns + 1.1))
        a, b, c = complex_data.phase_ramp_fit(values, plane=False)
        self.assertEqual((a, b), (0.0, 0.0))
        # The offset alone: the direction of the mean of e^(i·phase).
        expected = np.angle(np.exp(1j * (0.4 * columns + 1.1)).sum())
        self.assertAlmostEqual(c, float(expected), places=12)
        values[3, 4] = complex(np.nan, np.nan)
        outside = values.copy()
        outside[:, :10] *= np.exp(1j * 0.9 * rows[:, :10])  # another ramp outside the region
        fit = complex_data.phase_ramp_fit(outside, region=(12, 2, 15, 14), weighted=False)
        np.testing.assert_allclose(fit, (0.4, 0.0, 1.1), atol=1e-12)
        with self.assertRaises(ValueError):
            complex_data.phase_ramp_fit(np.full((4, 4), np.nan, dtype=complex))

    def test_a_ramp_along_an_uneven_axis_goes_by_its_values(self) -> None:
        # Fitted per pixel, the whole phase was left in.
        x = np.concatenate([np.arange(700.0, 706.0), np.arange(706.0, 710.0, 0.25), np.arange(710.0, 719.0)])
        y = np.arange(20.0)
        rng = np.random.default_rng(3)
        for name, columns, rows, slope_x, slope_y in (
            ("uneven x", x, y, 1.3, 0.1), ("downward", x[::-1], y, -2.9, 0.1), ("uneven y", y, x, 0.1, -0.7),
        ):
            for noise in (0.0, 0.05):
                with self.subTest(name, noise=noise):
                    phase = slope_x * columns[None, :] + slope_y * rows[:, None] + 0.3
                    phase = phase + noise * rng.normal(size=phase.shape)
                    stack = ImageStack(np.exp(1j * phase)[None], name="z")
                    stack = ImageStack.from_xarray(
                        stack.data_array.assign_coords(x=columns, y=rows), name="z"
                    )
                    result, fits = complex_data.remove_phase_ramp_stack(stack)
                    left = np.angle(result.data)
                    self.assertLess(float(np.abs(left).max()), 1e-6 if noise == 0.0 else 6 * noise)
                    np.testing.assert_allclose(np.abs(result.data), 1.0)
                    if noise == 0.0:  # the slopes are per mean step
                        mean = [np.diff(axis).mean() for axis in (columns, rows)]
                        self.assertAlmostEqual(fits[0]["a_rad_per_px"], slope_x * mean[0], places=9)
                        self.assertAlmostEqual(fits[0]["b_rad_per_px"], slope_y * mean[1], places=9)

    def test_a_step_outside_the_fitted_area_does_not_bound_the_slope(self) -> None:
        y = np.arange(9.0)
        for gap in (1.0, 4.0, 8.0):
            x = np.append(np.arange(12.0), 11.0 + gap)
            phase = x[None, :] + 0.15 * y[:, None] + 0.3
            for name, columns, rows, turned in (("x", x, y, False), ("falling", x[::-1], y, False), ("y", y, x, True)):
                values = np.exp(1j * (phase.T if turned else phase[:, ::-1] if name == "falling" else phase))
                inside = (slice(0, 12), slice(None)) if turned else (slice(None), slice(-12, None) if name == "falling" else slice(0, 12))
                region = (0, 0, 9, 12) if turned else (1 if name == "falling" else 0, 0, 12, 9)
                missing = np.full(values.shape, complex(np.nan, np.nan))
                missing[inside] = values[inside]
                for given, area in ((values, region), (missing, None)):
                    with self.subTest(name, gap=gap, area=area):
                        stack = ImageStack(given[None], name="z")
                        stack = ImageStack.from_xarray(stack.data_array.assign_coords(x=columns, y=rows), name="z")
                        result, _fits = complex_data.remove_phase_ramp_stack(stack, region=area)
                        np.testing.assert_allclose(np.angle(result.data[0][inside]), 0.0, atol=1e-6)

    def test_steps_that_cancel_give_no_ramp(self) -> None:
        # Two rows go a quarter turn up at each step and two go down. An uneven
        # axis gave the end of the slopes tried, which put 178° into a flat part.
        for turn in (0.5 * np.pi, 0.5 * np.pi + 2e-10):
            up = np.exp(1j * turn * np.arange(5))
            values = np.stack([up, up, up.conj(), up.conj()])
            for x in (np.arange(5.0), np.array([0.0, 1.0, 2.0, 3.0, 4.5])):
                for given in (values, values.T):
                    axes = {"x": x, "y": np.arange(4.0)} if given is values else {"x": np.arange(4.0), "y": x}
                    stack = ImageStack(given[None].copy(), name="z")
                    stack = ImageStack.from_xarray(stack.data_array.assign_coords(**axes), name="z")
                    with self.subTest(turn=turn, x=x[-1], shape=given.shape), self.assertRaisesRegex(ValueError, "cancel"):
                        complex_data.remove_phase_ramp_stack(stack)
                    complex_data.remove_phase_ramp_stack(stack, region=(0, 0, 5, 2) if given is values else (0, 0, 2, 5))

    def test_stack_layers_are_fitted_one_by_one(self) -> None:
        rows, columns = np.indices((8, 9))
        layers = np.stack([
            np.exp(1j * (0.2 * columns - 0.1 * rows)),
            np.exp(1j * (-0.5 * columns + 0.3 * rows + 2.0)),
        ]).astype(np.complex64)
        result, fits = complex_data.remove_phase_ramp_stack(ImageStack(layers, name="z"))
        self.assertEqual(result.data.dtype, np.complex64)
        np.testing.assert_allclose(np.angle(result.data), 0.0, atol=1e-5)
        self.assertAlmostEqual(fits[1]["a_rad_per_px"], -0.5, places=5)
        only, fits = complex_data.remove_phase_ramp_stack(
            ImageStack(layers, name="z"), apply_all_layers=False, current_index=1
        )
        np.testing.assert_array_equal(only.data[0], layers[0])
        self.assertEqual([fit["layer"] for fit in fits], [1])


class PartTests(unittest.TestCase):
    def test_shown_part_of_each_view(self) -> None:
        self.assertEqual(complex_data.ShownPart.of_view("colour").part, "magnitude")
        phase = complex_data.ShownPart.of_view("phase", degrees=True, unwrap=True)
        self.assertEqual(phase.suffix(), "phase_unwrapped_deg")
        self.assertEqual(phase.text(), "phase (°, unwrapped)")
        self.assertEqual(phase.record(), {"part": "phase", "phase_units": "°", "unwrapped": True})
        # Degrees and unwrapping belong to the phase only.
        self.assertEqual(complex_data.ShownPart("real", degrees=True).suffix(), "real")

    def test_part_stack_keeps_name_axes_and_chunks(self) -> None:
        values = _values(shape=(2, 3, 4, 5), seed=6)
        stack = ImageStack(values, name="z4").with_linear_axis_ranges(
            x_range=(0.0, 1.0), y_range=(0.0, 2.0)
        )
        stack.data_array.attrs["units"] = "a.u."
        phase = complex_data.ShownPart("phase").stack(stack)
        self.assertEqual(phase.name, "z4")
        self.assertTrue(phase.is_4d)
        np.testing.assert_array_equal(phase.x_coords, stack.x_coords)
        np.testing.assert_array_equal(phase.data, np.angle(values))
        self.assertEqual(phase.data_array.attrs["units"], "rad")
        self.assertEqual(
            complex_data.ShownPart("real").stack(stack).data_array.attrs["units"], "a.u."
        )


class CalculationTests(unittest.TestCase):
    def test_complex_formulas(self) -> None:
        values = _values(shape=(1, 3, 4), seed=7)
        real = np.full((1, 3, 4), 2.0, dtype=np.float32)
        result = calculate_image_expression_stack(
            ImageStack(values, name="a"), ImageStack(real, name="b"), expression="w1/w2 + conj(w1)"
        )
        self.assertEqual(result.data.dtype, np.complex128)
        expected = values.astype(complex) / 2.0 + np.conj(values.astype(complex))
        np.testing.assert_allclose(result.data, expected)
        phase = calculate_image_expression_stack(
            ImageStack(values, name="a"), ImageStack(real, name="b"), expression="phase(w1) + imag(w1)"
        )
        self.assertEqual(phase.data.dtype, np.float64)
        np.testing.assert_allclose(phase.data, np.angle(values) + values.imag, rtol=1e-6)
        self.assertEqual(
            calculate_image_expression_stack(
                ImageStack(real, name="a"), ImageStack(real, name="b"), expression="w1*w2"
            ).data.dtype,
            np.float64,
        )
        with self.assertRaisesRegex(ValueError, "compares real values"):
            evaluate_image_expression("maximum(w1, w2)", values, real)

    def test_a_masked_pixel_has_no_imaginary_part(self) -> None:
        # nan is a real number: among complex ones its imaginary part was 0.
        values, keep = np.full((1, 2, 4), 3.0 + 8.0j), np.ones((1, 2, 4))
        keep[..., 1::2] = 0.0
        half = np.array(values)  # only the real part is missing: kept as it is
        half[0, 0, 0] = complex(np.nan, 8.0)
        for formula in ("imag(where(w2 > 0.1, w1, nan))", "where(w2 > 0.1, imag(w1), nan)"):
            with self.subTest(formula=formula):
                found = evaluate_image_expression(formula, half, keep)
                np.testing.assert_array_equal(found, np.where(keep > 0, 8.0, np.nan))
        masked = evaluate_image_expression("where(w2 > 0.1, w1, where(w2 > 5, 1, nan))", values, keep)
        for part, value in (("real", 3.0), ("imaginary", 8.0), ("magnitude", np.hypot(3.0, 8.0))):
            np.testing.assert_array_equal(complex_data.component(masked, part), np.where(keep > 0, value, np.nan))
        np.testing.assert_array_equal(  # a real image takes no harm
            evaluate_image_expression("where(w2 > 0.1, w2, nan)", values, keep), np.where(keep > 0, 1.0, np.nan)
        )

    def test_a_pixel_masked_in_the_console_has_no_imaginary_part(self) -> None:
        keep = np.ones((1, 4, 4))
        keep[..., :2] = 0.0
        for line in (
            "psi[keep < 0.1] = np.nan", "psi[0, :, :2] = np.nan", "psi.loc[dict(x=[0, 1])] = np.nan",
            "psi[keep < 0.1] = gap[keep < 0.1]", "psi = np.where(keep > 0.1, psi, np.nan)", "psi = np.where(keep < 0.1, gap, psi)",
            "psi = np.select([keep > 0.1], [psi], np.nan)", "psi = psi.where(keep > 0.1)", "psi = psi.where(keep > 0.1, np.nan)",
            "psi = psi.where(keep > 0.1, other=gap)",
        ):
            experiment = Experiment()
            for name, values in (("psi", np.full(keep.shape, 3.0 + 8.0j)), ("keep", keep), ("gap", np.where(keep > 0, 1.0, np.nan))):
                experiment.add_stack(ImageStack(values, name=name))
            WaveConsole(PyAthinaSession(experiment), mode="python").push(line)
            with self.subTest(line=line):
                psi = experiment.items()[0].stack
                np.testing.assert_array_equal(complex_data.component(psi.data, "imaginary"), np.where(keep > 0, 8.0, np.nan))
        # Each keeps the number type NumPy gives it: single stays single.
        psi = np.full((1, 3, 4), 3.0 + 8.0j, dtype=np.complex64)
        keep, gap = np.tile([1.0, 0.0], (1, 3, 2)), np.tile(np.array([1.0, np.nan], dtype=np.float32), (1, 3, 2))
        for call in (
            "np.where(keep > 0, psi, np.nan)", "np.where(keep > 0, psi, 0)", "np.where(keep > 0, psi, 0.5)", "np.where(keep > 0, 1j, psi)",
            "np.where(keep > 0, psi, gap)", "np.where(keep > 0, psi, keep)", "np.where(keep > 0, psi, np.float64(2))",
            "np.select([keep > 0], [psi], np.nan)", "np.select([keep > 0], [psi])", "np.choose(keep.astype(int), [psi, gap])",
            "np.insert(psi, 1, np.nan, axis=0)", "np.pad(psi, 1, constant_values=np.nan)",
        ):
            numpys = eval(call, {"np": np, "psi": psi, "keep": keep, "gap": gap})
            experiment = Experiment()
            for name, values in (("psi", psi), ("keep", keep), ("gap", gap)):
                experiment.add_stack(ImageStack(values, name=name))
            console = WaveConsole(PyAthinaSession(experiment), mode="python")
            console.push(f"_r = {call}")
            made = np.asarray(console.locals["_r"])
            with self.subTest(call=call):
                self.assertEqual(made.dtype, numpys.dtype)
                np.testing.assert_array_equal(made.real, numpys.real)
                np.testing.assert_array_equal(np.isnan(made.imag), np.isnan(numpys.real))
        # One part that is known stays.
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(np.full(keep.shape, 3.0 + 8.0j), name="psi"))
        WaveConsole(PyAthinaSession(experiment), mode="python").push("psi[0, 0, 0] = complex(np.nan, 8)")
        self.assertEqual(item.stack.data[0, 0, 0].imag, 8.0)

    def test_a_value_divided_by_zero_has_no_phase(self) -> None:
        by = np.array([[[2.0, 0.0, -2.0, np.nan]]])
        for value in (3.0, -3.0, 3.0 + 4.0j, -4.0 + 3.0j):
            with self.subTest(value=value):
                expected = np.angle(np.array([[[value, np.nan, -value, np.nan]]]))
                found = evaluate_image_expression("phase(w1/w2)", np.full(by.shape, value), by)
                np.testing.assert_allclose(found, expected)
                if np.iscomplexobj(value):
                    ratio = evaluate_image_expression("w1/w2", np.full(by.shape, value), by)
                    np.testing.assert_allclose(complex_data.component(ratio, "phase"), expected)
                    with self.subTest("single"):
                        single = complex_data.component(ratio.astype(np.complex64), "phase", degrees=True)
                        self.assertEqual(single.dtype, np.float32)
                        np.testing.assert_allclose(single, np.degrees(expected), rtol=1e-5)


class ComplexToolWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        rows, columns = np.indices((12, 16))
        magnitude = 1.0 + columns / 15.0
        self.values = np.stack([
            magnitude * np.exp(1j * (0.3 * columns - 0.2 * rows + 0.5)),
            2.0 * magnitude * np.exp(1j * (-0.1 * columns + 0.4 * rows - 1.0)),
        ]).astype(np.complex64)
        stack = ImageStack(self.values, name="obj")
        self.item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        # Messages are recorded, never shown (a modal box would wait).
        self.messages = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(
                QMessageBox, kind,
                side_effect=lambda *args, kind=kind, **_kw: self.messages.append((kind, *args[1:3])),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self.assertEqual(
            [message for message in self.messages if message[0] != "information"], []
        )
        super().tearDown()

    def _item(self, name):
        return next(item for item in self.window.experiment.items() if item.name == name)

    def test_real_images_joined_with_complex_ones(self) -> None:
        # The real ones get an imaginary part of 0; the magnitude shown at
        # first has no sign, so it is said.
        window, status = self.window, self.window.statusBar().currentMessage
        real = -3.0 * np.ones((2, 12, 16), dtype=np.float32)
        ids = [window.add_stack_to_experiment(ImageStack(real, name=name)) for name in ("xmcd", "other")]
        window.make_stack_from_selected([self.item_id, ids[0]])
        stacked = window.experiment.items()[-1].stack.data
        np.testing.assert_array_equal(stacked[:2], self.values)
        np.testing.assert_array_equal(stacked[2:], real + 0j)
        said = "Complex now (real images: imaginary part 0)"
        self.assertIn(said, status())
        window.make_stack_from_selected(ids)
        self.assertNotIn("Complex", status())
        dialog = CombineChunksDialog(["xmcd", "obj"])
        dialog.exec = lambda: QDialog.DialogCode.Accepted
        with patch("pyathina.app_chunks.CombineChunksDialog", return_value=dialog):
            window.combine_stacks_to_4d([ids[0], self.item_id])
        self.assertIn(said, status())
        window._set_active_window(self.item_id)
        with patch.object(window.workspace, "selected_item_ids", return_value=[ids[0]]):
            window.append_selected_images()
        self.assertIn(said, status())
        np.testing.assert_array_equal(window.experiment.get(self.item_id).stack.data[2:], real + 0j)

    def test_z_profile_takes_the_part_shown(self) -> None:
        self.display.set_complex_view("phase")
        self.display.show_roi(True)
        self.display.viewer.set_roi(2.3, 3.6, 5.0, 4.0)
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        # Every pixel the rectangle touches (2.3..7.3, 3.6..7.6), their phase.
        expected = np.angle(self.values[:, 4:9, 2:8]).astype(np.float64).mean(axis=(1, 2))
        np.testing.assert_allclose(profile._y, expected, rtol=1e-6)
        record = profile._analysis_metadata["parameters"]["complex_part"]
        self.assertEqual(record["part"], "phase")
        # Show saved profiles draws that part too: it cannot draw complex
        # values, and stopped with an error at each repaint.
        self.window.save_z_profile()
        self.window.show_saved_profiles_overview(self.item_id)
        overview = self.window.saved_profile_overview_windows[self.item_id]
        np.testing.assert_allclose(overview.image_viewer.current_image, np.angle(self.values[0]), rtol=1e-6)
        overview.spin_layer.setValue(1)
        np.testing.assert_allclose(overview.image_viewer.current_image, np.angle(self.values[1]), rtol=1e-6)
        overview.close()

    def test_an_area_s_mean_phase_does_not_mix_across_the_wrap(self) -> None:
        # +3.09 and -3.09 rad are 0.10 rad apart: their mean is 3.14, not 0.
        column = np.indices((12, 16))[1]
        phase = np.where(column < 8, 3.09, -3.09)
        psi = np.stack([2.0 * np.exp(1j * phase), 2.0 * np.exp(0.5j * phase)])
        item_id = self.window.add_stack_to_experiment(ImageStack(psi, name="psi"))
        other_id = self.window.add_stack_to_experiment(ImageStack(np.angle(psi), name="angles"))
        self.window.experiment.get(other_id).stack.data_array.attrs["units"] = "rad"
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        display.set_complex_view("phase")
        display.show_roi(True)
        display.viewer.set_roi(3.6, 3.1, 7.8, 3.8)  # four columns on each side
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        np.testing.assert_allclose(np.abs(profile._y), [np.pi, 0.0], atol=1e-6)
        parameters = profile._analysis_metadata["parameters"]
        self.assertEqual(parameters["mean"], "circular")
        self.assertAlmostEqual(parameters["angle_period"], 2.0 * np.pi)
        # A second dataset, compared: by the same rule.
        with patch.object(profile, "comparison_enabled", return_value=True), patch.object(
            self.window, "_compared_item", return_value=self.window.experiment.get(other_id)
        ), patch.object(profile, "set_comparison_profile") as compared:
            self.window.update_z_profile_comparison()
        np.testing.assert_allclose(np.abs(compared.call_args.args[0]), [np.pi, 0.0], atol=1e-6)
        with patch("pyathina.app_regions.RegionStatisticsDialog") as dialog:
            self.window._show_region_statistics(item_id, QRectF(3.6, 3.1, 7.8, 3.8))
        text = dialog.call_args.args[0]
        self.assertRegex(text, r"V_avg     = -?[\d.e-]+\n  V_sum")  # Igor's plain number, near 0
        self.assertNotIn("V_avg     = 3.14", text)
        self.assertRegex(text, r"As angles: mean = -?3\.14159\d* rad, sdev = 0\.05")
        # Unwrapped, a phase is an amount and no direction: the plain mean.
        display.set_unwrap_phase(True)
        self.window.plot_z_profile()
        self.assertNotIn("angle_period", profile._analysis_metadata["parameters"])
        with patch("pyathina.app_regions.RegionStatisticsDialog") as dialog:
            self.window._show_region_statistics(item_id, QRectF(3.6, 3.1, 7.8, 3.8))
        self.assertNotIn("As angles", dialog.call_args.args[0])

    def test_line_and_plane_profiles_of_a_phase_do_not_mix_across_the_wrap(self) -> None:
        # Phases of ±3 rad, 0.28 rad apart, row by row and layer by layer:
        # between the two a line gave all values down to 0.
        layer, row, _column = np.indices((4, 10, 12))
        phase = np.where((layer + row) % 2 == 0, 3.0, -3.0)
        item_id = self.window.add_stack_to_experiment(ImageStack(2.0 * np.exp(1j * phase), name="psi"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_complex_view("phase")
        display.viewer._set_line_roi_points(QPointF(2.0, 3.4), QPointF(9.0, 5.6))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        profile = self.window.line_profile_window
        np.testing.assert_allclose(np.abs(profile._y), 3.0)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        np.testing.assert_allclose(np.abs(plane._slice_image), 3.0)
        self.assertEqual(plane._analysis_metadata["parameters"]["interpolation_order"], 0)
        # A line across the layers of that plane profile, live and saved.
        plane._set_line_roi_points(QPointF(1.0, 0.0), QPointF(5.0, 3.0))
        plane.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        np.testing.assert_allclose(np.abs(profile._y), 3.0)
        self.window.save_plane_profile()
        saved = next(item for item in self.window.experiment.items() if item.kind == "plane profile")
        sample = sample_line_profile_from_points(saved.stack, 0, (1.0, 0.0), (5.0, 3.0), width_px=1)
        np.testing.assert_allclose(np.abs(sample.profile), 3.0)
        # The real part is interpolated as before: 2 cos 3 everywhere.
        display.set_complex_view("real")
        self.window.plot_line_profile(source_display=display)
        np.testing.assert_allclose(profile._y, 2.0 * np.cos(3.0))
        self.assertEqual(profile._analysis_metadata["parameters"]["interpolation_order"], 1)

    def test_average_and_partition_keep_complex_values(self) -> None:
        self.window.average_active_stack()
        average = self._item("obj_avg")
        np.testing.assert_allclose(
            average.stack.data[0], self.values.astype(complex).mean(axis=0)
        )

    def test_gaussian_filter_keeps_the_dataset_complex(self) -> None:
        with patch("pyathina.app_image_operations.ImageFilterDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "gaussian"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.filter_active_image()
        item = self.window.experiment.get(self.item_id)
        self.assertTrue(np.iscomplexobj(item.stack.data))
        expected = _parts(
            lambda stack: ops.apply_image_filter(stack, method="gaussian", size=3, passes=1),
            self.values,
        )
        np.testing.assert_allclose(item.stack.data, expected, rtol=1e-5, atol=1e-6)
        self.assertIsNotNone(self.window.experiment.backup_for(self.item_id))

    def test_real_only_tools_make_a_new_dataset_of_the_part_shown(self) -> None:
        self.display.set_complex_view("phase")
        with patch("pyathina.app_image_operations.ThresholdDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.threshold_method.return_value = "manual"
            dialog.threshold_value.return_value = 0.0
            dialog.polarity.return_value = "bright"
            dialog.output_mode.return_value = "binary"
            dialog.apply_all_layers.return_value = True
            self.window.threshold_active_image()
        # The complex dataset stays as it was.
        item = self.window.experiment.get(self.item_id)
        np.testing.assert_array_equal(item.stack.data, self.values)
        made = self._item("obj_phase_threshold")
        expected = ops.threshold_image_stack(
            ImageStack(np.angle(self.values), name="p"),
            method="manual", threshold=0.0, polarity="bright", output="binary",
        )
        np.testing.assert_array_equal(made.stack.data, expected.data)
        history = made.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["complex_part"]["part"], "phase")
        self.assertIn(made.item_id, self.window.stack_display_windows)

    def test_median_filter_works_on_the_part_shown(self) -> None:
        with patch("pyathina.app_image_operations.ImageFilterDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "median"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.filter_active_image()
        np.testing.assert_array_equal(self.window.experiment.get(self.item_id).stack.data, self.values)
        made = self._item("obj_magnitude_median")
        expected = ops.apply_image_filter(
            ImageStack(np.abs(self.values), name="m"), method="median", size=3, passes=1
        )
        np.testing.assert_allclose(made.stack.data, expected.data, rtol=1e-6)

    def test_remove_phase_ramp_in_place(self) -> None:
        with patch.object(complex_dialogs.PhaseRampDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            self.assertTrue(self.window.remove_phase_ramp(self.display))
        item = self.window.experiment.get(self.item_id)
        self.assertEqual(item.stack.data.dtype, np.complex64)
        np.testing.assert_allclose(np.angle(item.stack.data), 0.0, atol=2e-5)
        np.testing.assert_allclose(np.abs(item.stack.data), np.abs(self.values), rtol=1e-6)
        history = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["operation"], "remove_phase_ramp")
        self.assertAlmostEqual(history["fits"][0]["a_rad_per_px"], 0.3, places=5)
        self.assertAlmostEqual(history["fits"][1]["b_rad_per_px"], 0.4, places=5)
        self.assertIsNotNone(self.window.experiment.backup_for(self.item_id))

    def test_remove_phase_ramp_is_offered_for_complex_data_only(self) -> None:
        menu = self.display.cmb_show_as.build_menu()
        self.assertIn("Remove phase ramp…", [action.text() for action in menu.actions()])
        menu.deleteLater()
        _display, context = self._image_menu(self.item_id)
        action = next(a for a in context.actions() if a.text() == "Remove phase ramp…")
        self.assertTrue(action.isVisible())
        real_id = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 3, 3)), name="r"))
        _display, context = self._image_menu(real_id)
        action = next(a for a in context.actions() if a.text() == "Remove phase ramp…")
        self.assertFalse(action.isVisible())


if __name__ == "__main__":
    unittest.main()
