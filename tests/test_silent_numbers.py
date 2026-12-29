"""Numbers that came out wrong without a word, found by an independent review of
1.81.3: calculations with a known answer, without windows."""

from __future__ import annotations

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina import (
    batch_align, chunks, complex_data, drift, fit_maps, k_conversion, moment_maps, peak_fit, quantify,
    stitching, sum_rules, xas_edges,
)
from pyathina.angle_histogram import count_angles
from pyathina.domain_polar import build_domain_polar_profile
from pyathina.experiment import Experiment
from pyathina.image_operations import apply_image_filter, average_layers, average_stack, crop_stack_to_roi
from pyathina.io import load_stack_from_tiff
from pyathina.models import ImageStack, holds_each
from pyathina.profile_operations import aligned_profile_values, smooth_profile
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import PyAthinaSession
from pyathina.tiff_export import export_image_item_tiff
from pyathina.wave_console import WaveConsole


class FolderCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class SumRulesOfPartlyMissingPixels(unittest.TestCase):
    """w1 and w2 are the same spectrum: there is no XMCD, whatever is missing."""

    X = np.arange(700.0, 713.0)
    STEPS = xas_edges.EdgeSteps(
        pre=700.0, edges=(703.0, 709.0), post=712.0, ratio=2.0, width=0.5, shape="erf", average=0.1
    )

    def setUp(self) -> None:
        self.settings = sum_rules.SumRuleSettings(steps=self.STEPS, split=706.0, match=True)
        self.mean = 2.0 + xas_edges.step_sum(self.X, self.STEPS)
        self.mean[3:10] += 1.0
        self.uneven = np.broadcast_to(self.mean[:, None, None], (13, 4, 4)).copy()
        self.uneven[5, 0, 0] += 4.0

    def moments(self, first, second, **options):
        return moment_maps.pixel_moments(self.X, first, second, self.settings, split=706.0, **options)

    def test_a_pixel_missing_in_one_stack_is_left_out_of_both(self) -> None:
        for missing in ("w1", "w2", "both"):
            with self.subTest(missing=missing):
                first, second = self.uneven.copy(), self.uneven.copy()
                if missing != "w2":
                    first[5, 0, 0] = np.nan
                if missing != "w1":
                    second[5, 0, 0] = np.nan
                maps = self.moments(first, second, binning=2)
                for key in ("p", "q", "spin", "orbital"):
                    np.testing.assert_allclose(getattr(maps, key), 0.0, atol=1e-9)
                self.assertEqual(maps.unpaired, 0 if missing == "both" else 1)

    def test_the_mean_over_a_region_as_the_maps(self) -> None:
        second = self.uneven.copy()
        second[5, 0, 0] = np.nan
        stacks = (self.uneven, second)
        curves = [(self.X, np.nanmean(stack, axis=(1, 2))) for stack in stacks]
        y1, y2, count = moment_maps.paired_means(curves, stacks)
        np.testing.assert_allclose(y1, y2, atol=1e-12)
        self.assertEqual(count, 1)

    def test_a_region_between_two_layers_with_unlike_rims(self) -> None:
        # w1 lacks what either layer of w2 beside it lacks: no pixel is left
        # out, but the mean of each layer of w2 has pixels that w1 has not.
        x2 = np.arange(699.5, 714.0)
        light = np.broadcast_to(np.linspace(1.0, 2.0, 20), (6, 20))
        first, second = (np.repeat(light[None], x.size, axis=0) for x in (self.X, x2))
        for stack, extra in ((first, 1), (second, 0)):
            for layer, image in enumerate(stack):
                image[:, : (layer + extra) // 2] = np.nan
        curves = [(x, np.nanmean(stack, axis=(1, 2))) for x, stack in ((self.X, first), (x2, second))]
        y1, y2, count = moment_maps.paired_means(curves, (first, second))
        self.assertEqual(count, 0)
        _x, w1, w2 = sum_rules.common_grid(*curves[0], *curves[1], (y1, y2))
        np.testing.assert_allclose(w1, w2, atol=1e-12)

    def test_a_saturated_block_has_no_moments_between_energies(self) -> None:
        # Interpolated, 65535 changed in its last digit, and passed for a signal.
        x2 = np.linspace(699.5, 712.5, 47) + 0.13
        mean = np.interp(x2, self.X, self.mean)
        first, second = (np.broadcast_to(1000.0 * y[:, None, None], (y.size, 4, 4)).copy() for y in (self.mean, mean))
        second[:, :2, :2] = 65535.0
        for match in (True, False):
            with self.subTest(match=match):
                self.settings = sum_rules.SumRuleSettings(steps=self.STEPS, split=706.0, match=match)
                maps = self.moments(first, second, x2=x2, binning=2)
                self.assertTrue(np.isnan(maps.spin[0, 0]) and np.isnan(maps.orbital[0, 0]))
                self.assertTrue(np.isfinite(maps.spin[1, 1]))

    def test_complete_stacks_as_before(self) -> None:
        noise = np.random.default_rng(3).normal(scale=0.01, size=(2, 13, 4, 4))
        first, second = self.uneven + noise[0], 1.02 * self.uneven + noise[1]
        maps = self.moments(first, second, binning=2)
        blocks = [
            stack.reshape(13, 2, 2, 2, 2).mean(axis=(2, 4)) for stack in (first, second)
        ]
        for row, column in ((0, 0), (1, 1)):
            one = sum_rules.analyse(self.X, *(block[:, row, column] for block in blocks), self.settings)
            self.assertAlmostEqual(maps.q[row, column], one.q, places=9)
        self.assertEqual(maps.unpaired, 0)

    def test_an_energy_twice_in_the_second_stack(self) -> None:
        # Interpolated, one of the two images counted, the other for nothing.
        x2 = np.insert(self.X, 5, self.X[5])
        second = np.insert(self.mean, 5, self.mean[5] + 1.0)
        second[6] -= 1.0
        for turn in (1, -1):
            common = sum_rules.common_grid(self.X, self.mean, x2[::turn], second[::turn])
            self.assertAlmostEqual(sum_rules.analyse(*common, self.settings).q, 0.0, places=9)
            images = np.broadcast_to(second[::turn, None, None], (14, 2, 3))
            with self.assertRaisesRegex(ValueError, "w2 has the energy 705"):
                self.moments(np.broadcast_to(self.mean[:, None, None], (13, 2, 3)), images, x2=x2[::turn])


def moment_maps_stack(x, data) -> ImageStack:
    return ImageStack.from_xarray(
        xr.DataArray(data, dims=("z", "y", "x"), coords={"z": ("z", x, {"units": "eV"})}), name="Fe"
    )


def two_lines(first: float = 20.0, second: float = 40.0) -> peak_fit.FitModel:
    lines = []
    for name, place, height in (("A", 5.0, first), ("B", 15.0, second)):
        line = peak_fit.Component(name=name, shape="gaussian")
        line.position.value, line.height.value, line.fwhm_g.value = place, height, 0.5
        lines.append(line)
    model = peak_fit.FitModel(components=lines, background="constant", fit_range=(0.0, 20.0))
    model.offset.value = 10.0
    return model


class FitMapsWithoutValues(unittest.TestCase):
    X = np.arange(21.0)

    def test_a_line_without_energies_is_left_empty(self) -> None:
        # It kept the height typed for the start, and all area % followed it.
        shares = []
        for start in (20.0, 80.0):
            model = two_lines()
            data = np.tile(peak_fit.evaluate(model, self.X).total[:, None, None], (1, 2, 3))
            data[11:, 0, 1] = np.nan
            data[0, 0, 2] = np.nan
            model.components[1].height.value = start
            maps = fit_maps.fit_maps(model, self.X, data)
            self.assertTrue(np.isnan(maps.maps["B area"][0, 1]))
            self.assertEqual(int(np.isnan(maps.maps["B area"]).sum()), 1)
            np.testing.assert_allclose(maps.maps["B area %"][0, [0, 2]], 200.0 / 3.0)
            self.assertEqual(maps.undetermined, 1)
            shares.append(maps.maps["A area %"][0])
        np.testing.assert_allclose(*shares)

    def test_the_far_tail_of_a_line_does_not_tell_its_height(self) -> None:
        # That of a Lorentzian is never 0: the areas were anything.
        x = np.linspace(0.0, 20.0, 81)
        for shape in ("gaussian", "voigt", "lorentzian"):
            with self.subTest(shape):
                model = two_lines()
                for line in model.components:
                    line.shape = shape
                    line.fwhm_g.value = line.fwhm_l.value = 1.0
                data = np.tile(peak_fit.evaluate(model, x).total[:, None, None], (1, 1, 3))
                data[np.abs(x - 15.0) < 3.0, 0, 1] = np.nan
                data[x > 15.0, 0, 2] = np.nan  # half of the line tells it
                maps = fit_maps.fit_maps(model, x, data)
                whole, tail, half = maps.maps["B area"][0]
                self.assertTrue(np.isnan(tail))
                self.assertAlmostEqual(half / whole, 1.0, places=6)
                self.assertEqual(maps.undetermined, 1)

    def test_a_pixel_that_was_not_fitted_has_no_value_at_all(self) -> None:
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                model = two_lines()
                model.components[0].height.fixed = fixed
                data = np.tile(peak_fit.evaluate(model, self.X).total[:, None, None], (1, 2, 3))
                data[1:, 0, 1] = np.nan
                maps = fit_maps.fit_maps(model, self.X, data)
                self.assertEqual(maps.failed, 1)
                for key in ("A area", "A area %", "B area", "B area %"):
                    self.assertTrue(np.isnan(maps.maps[key][0, 1]), key)
                    self.assertEqual(int(np.isfinite(maps.maps[key]).sum()), 5, key)

    def test_no_share_of_lines_with_unlike_signs(self) -> None:
        model = two_lines(second=-5.0)
        data = np.tile(peak_fit.evaluate(model, self.X).total[:, None, None], (1, 2, 2))
        maps = fit_maps.fit_maps(model, self.X, data)
        self.assertLess(maps.maps["B area"][0, 0], 0.0)
        self.assertTrue(np.isnan(maps.maps["A area %"]).all())
        self.assertEqual(maps.both_signs, 4)

    def test_no_atomic_percent_with_a_negative_area(self) -> None:
        x = np.linspace(695.0, 800.0, 841)
        for height, known in ((40.0, True), (-40.0, False)):
            model = two_lines(second=height)
            for line, name, place in zip(model.components, ("Fe 2p3/2", "Co 2p3/2"), (710.0, 780.0)):
                line.name, line.position.value, line.fwhm_g.value = name, place, 2.0
            model.fit_range = (695.0, 800.0)
            model.offset.value = 200.0
            fitted = peak_fit.fit_model(model, x, peak_fit.evaluate(model, x).total)
            result = quantify.atomic_percent(quantify.populations_from_model(fitted.model, "scan"), source="al_ka")
            self.assertEqual(bool(result.elements), known)
            self.assertEqual(any("below 0" in text for text in result.warnings), not known)


class SameData(FolderCase):
    def test_a_reversed_view_is_not_the_original(self) -> None:
        raw = np.arange(120.0, dtype=np.float32).reshape(2, 3, 4, 5)
        raw.flags.writeable = False  # as large data read on demand: not copied
        for axis in ("x", "z"):
            with self.subTest(axis):
                experiment = Experiment()
                item = experiment.add_stack(ImageStack(raw, name="Fe"))
                turned = item.full_stack.data_array.isel({axis: slice(None, None, -1)})
                PyAthinaSession(experiment).replace(item, turned)
                save_experiment_hdf5(experiment, self.folder / "scan.h5")
                again = load_experiment_hdf5(self.folder / "scan.h5").get(item.item_id)
                np.testing.assert_array_equal(again.original_stack.data, raw)
                np.testing.assert_array_equal(again.full_stack.data, turned.values)

    def test_complex_values_with_one_part_missing(self) -> None:
        one = np.array([complex(3.0, np.nan), 1.0])
        other = np.array([complex(9.0, np.nan), 1.0])
        self.assertTrue(complex_data.same_values(one, one.copy()))
        self.assertFalse(complex_data.same_values(one, other))
        for dtype in (np.complex64, np.complex128):
            data = np.ones((1, 2, 2), dtype=dtype)
            data[0, 0, 0] = complex(3.0, np.nan)
            experiment = Experiment()
            item = experiment.add_stack(ImageStack(data, name="Fe"))
            console = WaveConsole(PyAthinaSession(experiment), mode="python")
            console.push("Fe.values.real[0,0,0] = 9")
            self.assertEqual(item.stack.data.real[0, 0, 0], 9.0)
            save_experiment_hdf5(experiment, self.folder / "scan.h5")
            again = load_experiment_hdf5(self.folder / "scan.h5").get(item.item_id)
            self.assertEqual(again.original_stack.data.real[0, 0, 0], 3.0)


class WholeNumbersOf64Bits(FolderCase):
    def test_what_a_type_holds(self) -> None:
        for values, dtype, held in (
            ([2**53], np.float64, True), ([2**53 + 1], np.float64, False), ([2**63 - 1], np.float64, False),
            ([-(2**63)], np.float64, True), ([2**24 + 1], np.float32, False), ([5, 7], np.float32, True),
        ):
            with self.subTest(values):
                self.assertEqual(holds_each(np.array([values], dtype=np.int64), dtype), held)
        self.assertFalse(holds_each(np.array([[2**64 - 1]], dtype=np.uint64), np.float64))
        self.assertTrue(holds_each(np.array([[np.nan, 0.5]]), np.float32))
        self.assertFalse(holds_each(np.array([[0.1]]), np.float32))

    def test_athinas_own_tiff_gives_them_back(self) -> None:
        path = self.folder / "counts.tif"
        for dtype in (np.int64, np.uint64):
            for largest, loaded in ((7, np.float32), (2**40 + 1, np.float64), (2**53 + 1, dtype)):
                with self.subTest(dtype=dtype, largest=largest):
                    data = np.array([[[1, 2], [3, largest]]], dtype=dtype)
                    experiment = Experiment()
                    item = experiment.add_stack(ImageStack(data, name="Fe"))
                    export_image_item_tiff(item, path)
                    again = load_stack_from_tiff(path)
                    self.assertEqual(again.data.dtype, np.dtype(loaded))
                    np.testing.assert_array_equal(again.data.astype(dtype), data)


class HeadlessAlignment(FolderCase):
    def align(self, values, output: str, *options: str, source: str = "scan.npy") -> tuple[int, str]:
        with open(self.folder / source, "wb") as handle:
            np.save(handle, values)
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            try:
                code = batch_align.main([
                    str(self.folder / source), str(self.folder / output),
                    "--method", "correlation", "--workers", "1", *options,
                ])
            except SystemExit as exc:
                code = exc.code
        return code, said.getvalue()

    def stack(self) -> np.ndarray:
        image = np.random.default_rng(2).normal(size=(32, 32)).astype(np.float32)
        return np.stack([image, np.roll(image, 1, axis=1)])

    def test_each_result_goes_where_it_was_asked_to(self) -> None:
        # np.save adds .npy to OUT.NPY: that was the input, or the shifts.
        values = self.stack()
        self.assertEqual(self.align(values, "scan.NPY", source="scan.NPY.npy")[0], 0)
        np.testing.assert_array_equal(np.load(self.folder / "scan.NPY.npy"), values)
        shifts = str(self.folder / "out.NPY.npy")
        self.assertEqual(self.align(values, "out.NPY", "--save-shifts", shifts)[0], 0)
        self.assertEqual(np.load(self.folder / "out.NPY").shape, values.shape)
        self.assertEqual(np.load(shifts).shape, (2, 2))

    def test_a_fraction_that_single_precision_rounds_away(self) -> None:
        for value, told in ((65535.0, False), (65534.999, True), (23.99999999, True), (23.9, True)):
            with self.subTest(value):
                values = np.full((2, 32, 32), 7.0)
                values[:, 3, 3] = value
                code, said = self.align(values, "out.npy", "--dtype", "uint16")
                self.assertEqual(code, 0)
                self.assertEqual("drops the fractions" in said, told)


class LayersOfAStack(unittest.TestCase):
    def setUp(self) -> None:
        self.data = np.arange(60.0).reshape(3, 4, 5)
        self.experiment = Experiment()
        self.session = PyAthinaSession(self.experiment)

    def console(self, line: str) -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            WaveConsole(self.session, mode="python").push(line)
        return said.getvalue()

    def test_an_empty_layer_is_left_out_of_every_average(self) -> None:
        self.data[1] = np.nan
        self.data[2, 0, 1] = np.nan  # one missing pixel stays missing
        item = self.experiment.add_stack(ImageStack(self.data, name="Fe"))
        said = self.console("Co = Average(Fe)")
        self.assertIn("layer 1 has no values", said)
        expected = np.mean(self.data[[0, 2]], axis=0)
        self.assertTrue(np.isnan(expected[0, 1]))
        for average in (self.session.resolve("Co"), self.session.apply("average", item)):
            np.testing.assert_allclose(average.stack.data[0], expected)

    def test_an_average_of_whole_layers_as_before(self) -> None:
        for data in (
            self.data, self.data.astype(np.int16), self.data * (1 + 2j), self.data[:1], self.data[:, :1],
            np.full((3, 4, 5), np.nan),
        ):
            stack = ImageStack(data, name="Fe")
            np.testing.assert_array_equal(average_layers(stack).data, average_stack(stack).data)

    def test_sizes_and_layers_are_whole_numbers(self) -> None:
        item = self.experiment.add_stack(ImageStack(self.data, name="Fe"))
        for call in (
            "Crop(Fe, 1.9, 0, 2, 3)", "Crop(Fe, 0, 0, 2.9, 3)", "Resample(Fe, 3, 4, 5.9)", "Resample(Fe, 2.9, 4, 5)",
            "Smooth(Fe, size=3.9)", "Smooth(Fe, passes=1.9)",
        ):
            with self.subTest(call):
                self.assertIn("whole number", self.console(f"Co = {call}"))
                self.assertNotIn("Co", [one.name for one in self.experiment.items()])
        self.console("Co = Crop(Fe, 1.0, 0, 2, 3)")
        np.testing.assert_array_equal(self.session.resolve("Co").stack.data, self.data[:, 0:3, 1:3])
        for layer in (1.9, -0.5, True):
            with self.subTest(layer=layer):
                with self.assertRaisesRegex(ValueError, "whole number"):
                    crop_stack_to_roi(item.stack, (0, 0, 2, 2), source_name="Fe", frame_index=layer)
                with self.assertRaisesRegex(ValueError, "whole number"):
                    apply_image_filter(
                        item.stack, method="average", size=3, passes=1, apply_all_layers=False, current_index=layer
                    )
        one = crop_stack_to_roi(item.stack, (0, 0, 2, 2), source_name="Fe", frame_index=1.0)
        np.testing.assert_array_equal(one.data, self.data[1:2, :2, :2])

    def test_saved_drift_does_not_go_with_a_conversion_to_k(self) -> None:
        # Shifts in pixels of the angles were offered for the pixels of k.
        array = xr.DataArray(
            np.broadcast_to(np.arange(11.0), (2, 3, 11)).copy(), dims=("z", "y", "x"),
            coords={
                "x": ("x", np.linspace(-30.0, 30.0, 11), {"units": "deg"}),
                "z": ("z", [25.0, 100.0], {"units": "eV"}),
            },
        )
        moved = drift.shifted(ImageStack.from_xarray(array, name="Co"), [(0.0, 1.0)] * 2)
        self.assertIsNotNone(drift.saved_drift_in(moved.data_array.attrs, moved.data.shape))
        converted = k_conversion.convert(moved, k_conversion.KSettings(energy_axis="z", angle_axis="x"))
        self.assertIsNone(drift.saved_drift_in(converted.data_array.attrs, converted.data.shape))

    def test_combined_stacks_tell_of_other_energies(self) -> None:
        def scan(start: float, step: float) -> ImageStack:
            energies = start + step * np.arange(4)
            return moment_maps_stack(energies, np.zeros((4, 2, 2)))

        for start, step, moved, told in (
            (700.0, 0.001, 0.005, True), (700.0, 0.001, 0.0, False), (700.0, 0.5, 1e-5, False),
            (1.0, 0.001, 0.005, True), (700.0, 0.5, 0.5, True),
        ):
            with self.subTest(start=start, step=step, moved=moved):
                result = chunks.combine_stacks([scan(start, step), scan(start + moved, step)], name="Fe")
                record = result.data_array.attrs[chunks.CHUNKS_METADATA_KEY][-1]
                self.assertEqual(record["axes_from_first"], ["z"] if told else [])


class Angles(unittest.TestCase):
    def test_opposite_directions_have_no_mean_in_a_map(self) -> None:
        for dtype in (np.float32, np.float64):
            for first, second, mean in (
                (0.0, 180.0, None), (90.0, -90.0, None), (170.0, 350.0, None), (0.0, 90.0, 45.0), (179.0, -179.0, 180.0),
            ):
                for blend in (stitching.SOFT, stitching.MEAN):
                    with self.subTest(dtype=dtype, first=first, second=second, blend=blend):
                        images = [np.full((6, 6), angle, dtype=dtype) for angle in (first, second)]
                        layout = stitching.Layout(((6, 6), (6, 6)), ((0.0, 0.0), (0.0, 0.0)), (0, 1), blend, 360.0)
                        map_ = stitching.stitched(images, layout)
                        if mean is None:
                            self.assertTrue(np.isnan(map_).all())
                        else:
                            np.testing.assert_allclose(np.mod(map_, 360.0), mean, atol=1e-3)

    def test_one_axis_is_in_one_bin_in_degrees_too(self) -> None:
        for dtype in (np.float32, np.float64):
            for period, width in ((180, 7.2), (180, 3.6), (360, 1.2), (90, 1.2), (180, 5.0)):
                with self.subTest(dtype=dtype, period=period, width=width):
                    borders = width * np.arange(round(period / width))
                    angles = np.concatenate([borders, borders + period, borders - period]).astype(dtype)
                    np.testing.assert_array_equal(count_angles(angles, period=period, bin_width=width).counts, 3)
        angles = np.array([7.2, 187.2, -172.8])
        polar = build_domain_polar_profile(angles, np.array([1.0, 4.0, 7.0]), periodicity=180, bins=25)
        self.assertEqual(polar.counts[:3].tolist(), [0, 3, 0])
        self.assertAlmostEqual(polar.radius[1], 4.0)


class Profiles(unittest.TestCase):
    LOOP = np.r_[np.arange(6.0), np.arange(4.0, -1.0, -1.0)]

    def test_a_value_without_its_field_belongs_to_no_point(self) -> None:
        fields, values = self.LOOP.copy(), np.arange(11.0)
        fields[2] = np.nan
        paired = aligned_profile_values(self.LOOP, fields, values)
        self.assertTrue(np.isnan(paired[2]))
        np.testing.assert_array_equal(np.delete(paired, 2), np.delete(values, 2))
        near = self.LOOP + 0.2
        np.testing.assert_array_equal(aligned_profile_values(self.LOOP, near, values), values)

    def test_smoothing_does_not_ask_how_large_the_weights_are(self) -> None:
        x, y = np.arange(5.0), np.array([2.0, 6.0, 10.0, 14.0, 18.0])

        def smoothed(weights):
            return smooth_profile(x, y, algorithm="custom", coefficients=weights)[0]

        for weights in ([1.0, 1e-9, 1e-9], [1e-9, 1e-9, 1.0], [1.0, 2.0, 1.0]):
            for factor in (1e-10, 1e9):
                with self.subTest(weights=weights, factor=factor):
                    text = " ".join(str(factor * weight) for weight in weights)
                    np.testing.assert_allclose(smoothed(text), smoothed(" ".join(map(str, weights))))
        # (Weights of a billionth of the kernel make no mean, at every size.)
        np.testing.assert_allclose(smoothed("1e9 1 1"), [np.nan, 2.0, 6.0, 10.0, 14.0], rtol=1e-6)
        for text in ("1 -2 1", "1e9 -2e9 1e9", "0 0 0"):
            with self.assertRaisesRegex(ValueError, "zero"):
                smoothed(text)
        # The far tails of a wide kernel do not fill the middle of a gap.
        x, y = np.arange(101.0), np.r_[np.ones(20), np.full(61, np.nan), np.full(20, 5.0)]
        filled = smooth_profile(x, y, algorithm="binomial", passes=30)[0]
        self.assertTrue(np.isnan(filled[45:56]).all())
        self.assertTrue(np.isfinite(filled[:24]).all())
        # Of y - y the part at each end has a sum, the middle has none.
        self.assertTrue(math.isfinite(smoothed("-1 1 1")[0]))


if __name__ == "__main__":
    unittest.main()
