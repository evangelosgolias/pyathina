"""Repeat Processing…: each repeatable step gives what its menu command
gives (the same function, the recorded settings), steps that cannot be
repeated say why, and the window makes new datasets, leaving the chosen
ones as they were."""

from __future__ import annotations

import os
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import complex_data
from pyathina import image_operations as ops
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.repeat_processing import (
    check_target,
    Step,
    fitting,
    history,
    misfit,
    run_step,
    settings_of,
    start_values,
    steps_of,
)
from pyathina.repeat_processing_dialog import RepeatProcessingDialog
from tests.main_window_case import MainWindowTestCase


def stack(shape=(3, 12, 16), name="s", seed=0) -> ImageStack:
    rng = np.random.default_rng(seed)
    values = rng.normal(100.0, 10.0, size=shape).astype(np.float32)
    dims = ("t", "z", "y", "x")[-len(shape):]
    coords = {"x": 5 + 0.25 * np.arange(shape[-1]), "y": -2 + 0.5 * np.arange(shape[-2]),
              "z": np.arange(shape[-3], dtype=float)}
    if len(shape) == 4:
        coords["t"] = np.arange(shape[0], dtype=float)
    return ImageStack.from_xarray(xr.DataArray(values, dims=dims, coords=coords), name=name)


def with_history(item: ImageStack, *records) -> ImageStack:
    item.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = list(records)
    return item


def waves(shape=(2, 12, 16), name="wave", seed=0) -> ImageStack:
    """Complex values: a magnitude about 2 and a phase ramp of its own."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[-2], 0:shape[-1]]
    ramp = np.exp(1j * ((0.3 + seed / 10) * x - 0.2 * y + 0.5))
    values = (rng.normal(2.0, 0.2, shape) + 1j * rng.normal(0.0, 0.1, shape)) * ramp
    return ImageStack(values.astype(np.complex64), name=name)


def same(test: unittest.TestCase, a: ImageStack, b: ImageStack) -> None:
    np.testing.assert_array_equal(a.data, b.data)
    np.testing.assert_array_equal(a.x_coords, b.x_coords)
    np.testing.assert_array_equal(a.y_coords, b.y_coords)
    test.assertEqual(a.data.shape, b.data.shape)


LAYER = {"apply_to": "all_layers", "current_layer": 0}
RECORDS = {
    "binning": {"operation": "image_binning", "function": "bin_stack",
                "factors": {"x": 2, "y": 3, "z": 1}, "source_shape": (3, 12, 16), "target_shape": (3, 4, 8)},
    "resampling": {"operation": "image_resampling", "function": "resample_stack", "interpolation": "linear",
                   "source_shape": (3, 12, 16), "target_shape": (3, 24, 32)},
    "flip": {"operation": "flip_stack", "function": "reverse_stack"},
    "rotate": {"operation": "rotate_image", "function": "rotate_stack",
               "angle_degrees_counterclockwise": 30.0, "vertical_flip": True},
    "filter": {"operation": "apply_image_filter", "function": "apply_image_filter",
               "method": "median", "matrix_size": 3, "passes": 2, **LAYER},
    "flatten": {"operation": "remove_background_by_flattening", "function": "remove_background_by_flattening",
                "method": "gaussian", "kind": "multiplicative", "array_size": 5, "passes": 1, **LAYER},
    "threshold": {"operation": "threshold_image", "function": "threshold_image_stack",
                  "method": "manual", "threshold": 100.0, "polarity": "bright", "output": "binary", **LAYER},
    "edges": {"operation": "detect_image_edges", "function": "detect_image_edges",
              "method": "sobel", "matrix_size": 3, "passes": 1, "thresholds": {"low": 50.0, "high": 150.0}, **LAYER},
}


class RepeatStepTests(unittest.TestCase):
    """A repeat calls what the command calls, with the recorded settings."""

    def test_each_step_gives_what_its_command_gives(self) -> None:
        s = stack()
        expected = {
            "binning": ops.bin_stack(s, (1, 3, 2), source_name=s.name),
            "resampling": ops.resample_stack(s, (3, 24, 32), method="linear", source_name=s.name),
            "flip": ops.reverse_stack(s, source_name=s.name),
            "rotate": ops.rotate_stack(s, 30.0, flip_y=True),
            "filter": ops.apply_image_filter(s, method="median", size=3, passes=2,
                                             apply_all_layers=True, current_index=0),
            "flatten": ops.remove_background_by_flattening(s, size=5, passes=1, method="gaussian",
                                                           kind="multiplicative", apply_all_layers=True),
            "threshold": ops.threshold_image_stack(s, method="manual", threshold=100.0, polarity="bright",
                                                   output="binary", apply_all_layers=True),
            "edges": ops.detect_image_edges(s, method="sobel", size=3, passes=1, threshold_low=50.0,
                                            threshold_high=150.0, apply_all_layers=True),
        }
        for key, record in RECORDS.items():
            with self.subTest(key):
                same(self, run_step(s, record)[0], expected[key])

    def test_resampling_keeps_the_factor_on_another_size(self) -> None:
        other = stack((2, 6, 10))
        result, details = run_step(other, RECORDS["resampling"])  # ×2 in x and y, layers kept
        self.assertEqual(result.data.shape, (2, 12, 20))
        # Its record is its own: its sizes, the method chosen.
        self.assertEqual(details["source_shape"], [2, 6, 10])
        self.assertEqual(details["target_shape"], [2, 12, 20])
        self.assertEqual(details["requested_interpolation"], "linear")

    def test_a_step_on_one_layer_acts_on_the_same_layer_number(self) -> None:
        s = stack()
        record = dict(RECORDS["filter"], apply_to="current_layer", current_layer=2)
        expected = ops.apply_image_filter(s, method="median", size=3, passes=2,
                                          apply_all_layers=False, current_index=2)
        same(self, run_step(s, record)[0], expected)
        with self.assertRaises(ValueError):
            run_step(stack((2, 12, 16)), record)  # it has no layer 2

    def test_4d_data_every_chunk(self) -> None:
        s = stack((2, 3, 12, 16))
        result, details = run_step(s, RECORDS["binning"])
        self.assertTrue(result.is_4d)
        self.assertEqual(details["source_shape"], [2, 3, 12, 16])
        self.assertEqual(details["target_shape"], [2, 3, 4, 8])
        self.assertEqual(details["trimmed_shape"], [3, 12, 16])  # layers, rows, columns of a chunk
        for chunk in range(2):
            same(self, result.chunk(chunk), ops.bin_stack(s.chunk(chunk), (1, 3, 2), source_name=s.name))

    def test_complex_data_and_steps_that_cannot_be_repeated(self) -> None:
        values = (np.arange(48.0) + 1j).reshape(1, 6, 8)
        complex_stack = ImageStack(values, name="c")
        with self.assertRaises(ValueError):
            run_step(complex_stack, RECORDS["flip"])
        with self.assertRaises(ValueError):
            run_step(stack(), {"operation": "drift_correction"})
        with self.assertRaises(ValueError):
            run_step(stack(), dict(RECORDS["filter"], complex_part="phase"))

    def test_steps_say_what_they_are_and_why_some_are_not_repeated(self) -> None:
        s = stack()
        s.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            RECORDS["binning"], {"operation": "drift_correction", "function": "x"},
            dict(RECORDS["filter"], apply_to="current_layer", current_layer=1), {"operation": "something_new"},
        ]
        steps = steps_of(s)
        self.assertEqual([step.repeatable for step in steps], [True, False, True, False])
        self.assertEqual(steps[0].title, "Binning ×2 (x), ×3 (y)")
        self.assertEqual(steps_of(stack())[0:0], [])
        self.assertIn("reference", steps[1].reason)
        self.assertEqual(steps[2].title, "Median filter, 3 px, 2 passes, layer 1 only")
        self.assertEqual(steps[3].reason, "this step cannot be repeated yet")
        self.assertEqual(len(history(s)), 4)
        self.assertNotIn("operation", settings_of(RECORDS["binning"]))


class ComplexStepTests(unittest.TestCase):
    """Steps on complex values (the user: "I opened an imaginary wave and I
    extracted the magnitude. This operation is not recorded for
    repeating?", 2026-12-12)."""

    def test_parts_of_complex_values(self) -> None:
        for shape in ((2, 12, 16), (3, 2, 12, 16)):
            target = waves(shape, seed=3)
            z = np.asarray(target.data)
            for record, by_hand in (
                ({"part": "magnitude"}, np.abs(z)),
                ({"part": "magnitude_squared"}, z.real**2 + z.imag**2),
                ({"part": "real"}, z.real),
                ({"part": "phase", "phase_units": "°", "unwrapped": False}, np.degrees(np.angle(z))),
                ({"part": "phase", "phase_units": "rad", "unwrapped": False}, np.angle(z)),
            ):
                with self.subTest(shape=shape, **record):
                    record = {"operation": "extract_complex_part", **record}
                    result, details = run_step(target, record)
                    np.testing.assert_allclose(np.asarray(result.data), by_hand, rtol=1e-5, atol=1e-5)
                    self.assertEqual(details, {key: value for key, value in record.items() if key != "operation"})
                    degrees = record.get("phase_units") == "°"
                    command = target.map_chunks(
                        lambda chunk: complex_data.extract_stack(chunk, record["part"], degrees=degrees)
                    ) if target.is_4d else complex_data.extract_stack(target, record["part"], degrees=degrees)
                    same(self, result, command)

    def test_phase_ramp_is_fitted_on_the_dataset_repeated_on(self) -> None:
        source, target = waves(seed=1), waves(seed=5)
        _result, source_fits = complex_data.remove_phase_ramp_stack(source)
        record = {
            "operation": "remove_phase_ramp", "removed": "ramp and offset",
            "weighted_by_magnitude": True, "fit_region_px": "whole image",
            "apply_to": "all_layers", "current_layer": 0, "fits": source_fits,
        }
        self.assertTrue(steps_of(with_history(source, record))[0].repeatable)
        result, details = run_step(target, record)
        expected, target_fits = complex_data.remove_phase_ramp_stack(target)
        same(self, result, expected)
        self.assertEqual(details["fits"], target_fits)
        self.assertNotEqual(target_fits[0]["a_rad_per_px"], source_fits[0]["a_rad_per_px"])
        # One layer: only that one changes.
        result, details = run_step(target, dict(record, apply_to="current_layer", current_layer=1))
        np.testing.assert_array_equal(result.data[0], target.data[0])
        np.testing.assert_array_equal(result.data[1], expected.data[1])
        self.assertEqual([fit["layer"] for fit in details["fits"]], [1])
        # 4D data: the fits of every chunk, in order.
        series = waves((3, 2, 12, 16), seed=2)
        _result, details = run_step(series, record)
        self.assertEqual(
            details["fits"],
            [complex_data.remove_phase_ramp_stack(series.chunk(index))[1] for index in range(3)],
        )

    def test_tools_on_the_part_a_window_showed(self) -> None:
        target = waves(seed=4)
        record = dict(RECORDS["filter"], complex_part={"part": "phase", "phase_units": "°", "unwrapped": False})
        self.assertEqual(steps_of(with_history(waves(), record))[0].title,
                         f"{steps_of(with_history(stack(), RECORDS['filter']))[0].title}, on the phase (°)")
        expected = run_step(complex_data.ShownPart("phase", degrees=True).stack(target), RECORDS["filter"])[0]
        same(self, run_step(target, record)[0], expected)

    def test_linear_filters_repeat_on_complex_values(self) -> None:
        # The command filters complex values in place (no complex_part).
        target = waves(seed=6)
        extract = {"operation": "extract_complex_part", "part": "magnitude"}
        for method in ("average", "gaussian", "unsharp"):
            with self.subTest(method):
                record = dict(RECORDS["filter"], method=method, sigma=1.0)
                made = steps_of(with_history(stack(), record, extract))
                self.assertEqual(fitting(made), made)
                self.assertEqual(start_values(made), "complex")
                result = run_step(target, record)[0]
                parts = [
                    run_step(ImageStack(np.asarray(part), name="p"), record)[0].data
                    for part in (target.data.real, target.data.imag)
                ]
                np.testing.assert_allclose(result.data, parts[0] + 1j * parts[1], rtol=1e-6)
        median = steps_of(with_history(stack(), dict(RECORDS["filter"], method="median"), extract))
        self.assertIsNotNone(misfit(median))

    def test_old_resampling_records(self) -> None:
        # The method chosen was not recorded: nearest may be a map of
        # angles', whatever the dataset's units are by now.
        old = {key: value for key, value in RECORDS["resampling"].items() if key != "requested_interpolation"}
        later = with_history(stack(), dict(old, interpolation="nearest"))
        self.assertFalse(steps_of(later)[0].repeatable)
        angles = with_history(stack(), dict(old, interpolation="linear"))
        angles.data_array.attrs["units"] = "°"
        self.assertTrue(steps_of(angles)[0].repeatable)

    def test_steps_take_real_or_complex_values(self) -> None:
        extract = {"operation": "extract_complex_part", "part": "magnitude"}
        same(self, run_step(waves(), RECORDS["flip"])[0], ops.reverse_stack(waves(), source_name="wave"))
        with self.assertRaisesRegex(ValueError, "holds complex values: extract a part first"):
            run_step(waves(), RECORDS["filter"])
        with self.assertRaisesRegex(ValueError, "does not hold complex values"):
            run_step(stack(), extract)

        def steps(*records) -> list[Step]:
            return steps_of(with_history(stack(), *records))

        ramp = {"operation": "remove_phase_ramp", "removed": "offset", "weighted_by_magnitude": False,
                "fit_region_px": "whole image", "apply_to": "all_layers"}
        self.assertEqual(start_values(steps(RECORDS["flip"])), "any")
        self.assertEqual(start_values(steps(RECORDS["flip"], RECORDS["filter"])), "real")
        self.assertEqual(start_values(steps(RECORDS["flip"], extract, RECORDS["filter"])), "complex")
        self.assertIsNone(misfit(steps(ramp, RECORDS["flip"], extract, RECORDS["filter"])))
        made = steps(RECORDS["filter"], {"operation": "combine_as_complex"}, ramp, extract)
        step, values = misfit([each for each in made if each.repeatable])
        self.assertEqual((step.index, values), (2, "real"))
        self.assertEqual([each.index for each in fitting([each for each in made if each.repeatable])], [2, 3])
        # Its fit names the layer (records before 1.33.0), also per chunk.
        for fits in ([{"layer": 1}], [[{"layer": 1}], [{"layer": 1}]]):
            old = steps(dict(ramp, apply_to="current_layer", fits=fits))[0]
            self.assertTrue(old.repeatable)
            self.assertIn("layer 1 only", old.title)
            np.testing.assert_array_equal(run_step(waves(), old.record)[0].data[0], waves().data[0])
        # Not repeated: a fit in a region of that dataset, and one layer
        # whose number was not recorded (before 1.33.0).
        reasons = [each.reason for each in steps(
            dict(ramp, fit_region_px=[1, 8, 1, 8]), dict(ramp, apply_to="current_layer"),
        )]
        self.assertIn("a region of that dataset's pixels", reasons[0])
        self.assertIn("not recorded", reasons[1])


class ReviewFindingTests(unittest.TestCase):
    """What the review of Repeat Processing found (2026-12-11)."""

    def test_records_are_worked_out_on_the_dataset_repeated_on(self) -> None:
        five = stack((5, 8, 10))
        five.data_array.attrs["FoVRot"] = -30.0
        rotated, details = run_step(five, {"operation": "rotate_image_from_metadata"})
        self.assertEqual(details["applied_rotation_degrees"], 30.0)
        self.assertEqual(details["metadata_rotation_degrees"], -30.0)
        self.assertEqual(details["source_shape"], [5, 8, 10])
        self.assertEqual(details["result_shape"], list(rotated.data.shape))
        _flipped, details = run_step(five, RECORDS["flip"])
        self.assertEqual(details["source_layers"], [0, 1, 2, 3, 4])
        self.assertEqual(details["result_layers"], [4, 3, 2, 1, 0])
        # Circular means are recorded only for a map of angles.
        _binned, details = run_step(five, dict(RECORDS["binning"], mean="circular", angle_period=180.0))
        self.assertNotIn("mean", details)
        angles = stack((2, 12, 16))
        angles.data_array.attrs["units"] = "deg"
        _binned, details = run_step(angles, RECORDS["binning"])
        self.assertEqual(details.get("mean"), "circular")
        gaussian = dict(RECORDS["filter"], method="gaussian")
        for target, record, mean in (
            (angles, gaussian, "circular"),
            (angles, dict(gaussian, method="median", mean="circular"), None),
            (five, dict(gaussian, mean="circular", angle_period=180.0), None),
        ):
            _filtered, details = run_step(target, record)
            self.assertEqual(details.get("mean"), mean)
            self.assertEqual(details.get("angle_period"), 360.0 if mean else None)
            self.assertEqual(details["matrix_size"], record["matrix_size"])

    def test_resampling_repeats_the_method_chosen(self) -> None:
        record = dict(RECORDS["resampling"], interpolation="nearest", requested_interpolation="cubic")
        s = stack()
        expected = ops.resample_stack(s, (3, 24, 32), method="cubic", source_name=s.name)
        same(self, run_step(s, record)[0], expected)
        self.assertEqual(steps_of(s)[0:0], [])
        # Recorded before the method chosen was, on a map of angles: not repeated.
        angles = stack()
        angles.data_array.attrs["units"] = "deg"
        angles.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [dict(RECORDS["resampling"], interpolation="nearest")]
        self.assertIn("whatever method was chosen", steps_of(angles)[0].reason)
        self.assertEqual(steps_of(angles)[0].title, "Resampling ×2 (nearest)")

    def test_no_second_fovrot_rotation_and_no_one_layer_flip(self) -> None:
        once = stack((2, 8, 10))
        once.data_array.attrs["FoVRot"] = 10.0
        rotated, details = run_step(once, {"operation": "rotate_image_from_metadata"})
        rotated.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            {"operation": "rotate_image_from_metadata", **details}
        ]
        rotation = {"operation": "rotate_image_from_metadata"}
        with self.assertRaisesRegex(ValueError, "it was turned already"):
            check_target(rotated, [RECORDS["flip"], rotation])
        check_target(rotated, [RECORDS["flip"]])
        check_target(once, [rotation, rotation])  # the source was rotated twice
        with self.assertRaisesRegex(ValueError, "one layer"):
            run_step(stack((1, 8, 10)), RECORDS["flip"])

    def test_partition_steps_say_why(self) -> None:
        s = stack()
        s.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            {"operation": name} for name in ("partition_layer", "partition_wave", "partition_region")
        ]
        self.assertEqual({step.reason for step in steps_of(s)}, {"a region of that dataset's pixels"})


class RepeatProcessingWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("repeat_processing",)

    def add(self, name: str, seed: int = 1) -> str:
        return self.window.add_stack_to_experiment(stack(name=name, seed=seed))

    def make_active(self, item_id: str) -> None:
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)

    def test_a_repeat_gives_what_the_commands_give_on_that_dataset(self) -> None:
        source, first, second = self.add("source", 1), self.add("first", 2), self.add("second", 2)
        # The steps made with the menu commands on the source: Flip
        # Stack (in place), then binning (a new dataset, its history has both).
        self.make_active(source)
        self.window.flip_active_stack()
        from pyathina.operation_dialogs import BinningDialog

        with patch.object(BinningDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(BinningDialog, "factors", return_value=(1, 2, 2)):
            self.window.bin_active_image()
        binned = next(item for item in self.window.experiment.items() if item.name == "source_px")
        self.assertEqual([step.title for step in steps_of(binned.full_stack)],
                         ["Flip stack (reverse the layer order)", "Binning ×2 (x), ×2 (y)"])
        # The same commands on "first", and the repeat on "second" (equal to it).
        self.make_active(first)
        self.window.flip_active_stack()
        with patch.object(BinningDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(BinningDialog, "factors", return_value=(1, 2, 2)):
            self.window.bin_active_image()
        by_commands = next(item for item in self.window.experiment.items() if item.name == "first_px")
        original = self.window.experiment.get(second).full_stack.data.copy()
        made = self.window.repeat_steps(binned.item_id, [0, 1], [second])
        self.assertEqual(len(made), 1)
        repeated = self.window.experiment.get(made[0])
        self.assertEqual(repeated.name, "second_proc")
        self.assertEqual(repeated.parent_id, self.window.experiment.get(second).parent_id)
        same(self, repeated.full_stack, by_commands.full_stack)
        np.testing.assert_array_equal(self.window.experiment.get(second).full_stack.data, original)
        records = history(repeated.full_stack)
        self.assertEqual([r["operation"] for r in records[-2:]], ["flip_stack", "image_binning"])
        self.assertEqual(records[-1]["repeated_from"], {"dataset": "source_px", "step": 2})

    def test_binning_a_4d_dataset_records_what_it_binned(self) -> None:
        # Not Repeat Processing's: the binning command recorded the chunks
        # as layers when it binned every chunk of 4D data.
        four_d = self.window.add_stack_to_experiment(stack((2, 3, 12, 16), name="series"))
        self.make_active(four_d)
        self.window.experiment.get(four_d).all_chunks = True
        from pyathina.operation_dialogs import BinningDialog

        with patch.object(BinningDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(BinningDialog, "factors", return_value=(1, 2, 2)):
            self.window.bin_active_image()
        binned = next(item for item in self.window.experiment.items() if item.name == "series_px")
        record = history(binned.full_stack)[-1]
        self.assertEqual(list(record["trimmed_shape"]), [3, 12, 16])

    def test_a_failure_on_one_dataset_does_not_stop_the_others(self) -> None:
        source, first, second = self.add("source"), self.add("first", 2), self.add("second", 3)
        self.window.experiment.get(source).full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            RECORDS["flip"]
        ]
        real = run_step

        def flaky(target, record, **options):
            if target.name == "first":
                raise MemoryError("out of memory")
            return real(target, record, **options)

        with patch("pyathina.app_repeat_processing.run_step", flaky), \
                patch.object(QMessageBox, "warning") as warning:
            made = self.window.repeat_steps(source, [0], [first, second])
        self.assertEqual([self.window.experiment.get(i).name for i in made], ["second_proc"])
        self.assertIn("first: MemoryError: out of memory", warning.call_args[0][2])

    def test_datasets_it_cannot_be_repeated_on_are_named(self) -> None:
        source = self.add("source")
        complex_id = self.window.add_stack_to_experiment(
            ImageStack((np.arange(48.0) + 1j).reshape(1, 6, 8), name="waves")
        )
        good = self.add("good", 3)
        item = self.window.experiment.get(source)
        item.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [RECORDS["flip"]]
        with patch.object(QMessageBox, "warning") as warning:
            made = self.window.repeat_steps(source, [0], [complex_id, good])
        self.assertEqual([self.window.experiment.get(i).name for i in made], ["good_proc"])
        # (One layer: Flip Stack also takes complex values.)
        self.assertIn("waves: it has one layer: nothing to flip", warning.call_args[0][2])

    def test_it_runs_in_a_worker_thread_and_can_be_cancelled(self) -> None:
        source, first, second = self.add("source"), self.add("first", 2), self.add("second", 3)
        self.window.experiment.get(source).full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            RECORDS["flip"]
        ]
        before = len(self.window.experiment)
        threads, pressed = set(), threading.Event()

        def waiting(*args, **kwargs):
            threads.add(threading.current_thread())
            pressed.wait(5)
            return run_step(*args, **kwargs)

        def press() -> None:
            dialog = QApplication.activeModalWidget()
            if dialog is None:
                QTimer.singleShot(5, press)
                return
            self.assertTrue(self.window._long_processing_running())
            dialog.canceled.emit()
            pressed.set()

        QTimer.singleShot(0, press)
        with patch("pyathina.app_repeat_processing.run_step", waiting), \
                patch.object(self.window, "notify") as notify:
            self.assertEqual(self.window.repeat_steps(source, [0], [first, second]), [])
        self.assertNotIn(threading.main_thread(), threads)
        self.assertEqual(len(self.window.experiment), before)
        notify.assert_called_once_with("Cancelled: no dataset was made.")
        self.assertIsNone(QApplication.activeModalWidget())
        self.assertFalse(self.window._long_processing_running())
        self.assertEqual(len(self.window.repeat_steps(source, [0], [first, second])), 2)

    def test_two_fovrot_rotations_are_repeated_as_made(self) -> None:
        source, fresh, rotated = self.add("source"), self.add("fresh"), self.add("rotated")
        rotation = {"operation": "rotate_image_from_metadata", "function": "rotate_image_from_metadata"}
        for item_id, records in ((source, [rotation, rotation]), (fresh, []), (rotated, [rotation])):
            item = self.window.experiment.get(item_id).full_stack
            item.data_array.attrs["FoVRot"] = 30.0
            with_history(item, *records)
        start = self.window.experiment.get(fresh).full_stack
        expected = ops.rotate_image_from_metadata(ops.rotate_image_from_metadata(start)[0])[0]
        with patch.object(QMessageBox, "warning") as warning:
            made = self.window.repeat_steps(source, [0, 1], [fresh, rotated])
        self.assertEqual([self.window.experiment.get(i).name for i in made], ["fresh_proc"])
        np.testing.assert_array_equal(self.window.experiment.get(made[0]).full_stack.data, expected.data)
        self.assertIn("rotated: it was turned already", warning.call_args[0][2])

    def test_xmcd_combinations_refuse_complex_values(self) -> None:
        item_id = self.window.add_stack_to_experiment(waves(name="wave"))
        self.window.workspace.select_datasets([item_id])
        before = len(self.window.experiment)
        with patch.object(QMessageBox, "information") as information:
            self.window.calculate_xmcd_combinations()
        self.assertIn("needs intensities", information.call_args[0][2])
        self.assertEqual(len(self.window.experiment), before)

    def test_datasets_of_one_name_show_their_folder(self) -> None:
        self.add("scan")
        folder = self.window.experiment.create_folder("run2")
        self.window.experiment.add_stack(stack(name="scan"), name="scan", parent_id=folder.folder_id)
        self.add("other")
        names = sorted(name for _id, name, _complex in self.window._repeat_targets())
        self.assertEqual(names, ["other", "root/run2/scan", "root/scan"])

    def test_an_extraction_repeats_as_the_command(self) -> None:
        first = self.window.add_stack_to_experiment(waves(name="first", seed=1))
        second = self.window.add_stack_to_experiment(waves(name="second", seed=2))
        third = self.window.add_stack_to_experiment(waves(name="third", seed=2))  # second's twin
        from pyathina.complex_dialogs import ExtractComplexDialog

        def extract(item_id: str) -> ImageStack:
            self.window.display_experiment_item(item_id)
            with patch.object(ExtractComplexDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                    patch.object(ExtractComplexDialog, "parts", return_value=["phase"]), \
                    patch.object(ExtractComplexDialog, "degrees", return_value=True), \
                    patch.object(ExtractComplexDialog, "unwrap", return_value=False):
                made = self.window.extract_complex_parts(self.window.stack_display_windows[item_id])
            return made[0].full_stack

        magnitude = extract(first)
        source = next(item for item in self.window.experiment.items() if item.full_stack is magnitude)
        self.assertIn(source, self.window._repeat_sources())
        made = self.window.repeat_steps(source.item_id, [len(history(magnitude)) - 1], [second])
        repeated = self.window.experiment.get(made[0]).full_stack
        command = extract(third)
        np.testing.assert_array_equal(repeated.data, command.data)
        self.assertEqual(repeated.data_array.attrs.get("units"), command.data_array.attrs.get("units"))
        ours, theirs = history(repeated)[-1], history(command)[-1]
        self.assertEqual(ours.pop("repeated_from"), {"dataset": source.name, "step": len(history(magnitude))})
        for record in (ours, theirs):
            record.pop("source", None)
        self.assertEqual(ours, theirs)

    def test_the_command_and_its_dialog(self) -> None:
        source, other = self.add("source"), self.add("other", 2)
        command = self.window._commands["repeat_processing"]
        self.assertFalse(command.is_enabled())  # nothing recorded yet
        self.window.experiment.get(source).full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            RECORDS["binning"], {"operation": "drift_correction"}
        ]
        self.assertTrue(command.is_enabled())
        image_menu = [a.text().split("\t")[0] for a in self.window.subject_menus["Image"].actions()]
        self.assertEqual(image_menu[image_menu.index("Restore from Backup") - 1], "Repeat Processing…")
        self.window.add_stack_to_experiment(ImageStack((np.arange(48.0) + 1j).reshape(1, 6, 8), name="waves"))
        self.window.workspace.select_datasets([other])
        seen = {}

        def accept(dialog: RepeatProcessingDialog) -> int:
            seen["source"] = dialog.source_id()
            seen["steps"] = dialog.step_indexes()
            seen["targets"] = dialog.target_ids()
            seen["button"] = dialog.btn_repeat.text()
            seen["greyed"] = dialog.list_steps.item(1).toolTip()
            seen["note"] = dialog.lbl_skipped.text()
            seen["offered"] = [
                entry.text() for entry in map(dialog.list_targets.item, range(dialog.list_targets.count()))
                if not entry.isHidden()
            ]
            return QDialog.DialogCode.Accepted

        with patch.object(RepeatProcessingDialog, "exec", accept):
            self.window.run_command("repeat_processing")
        self.assertEqual(seen["source"], source)
        self.assertEqual(seen["steps"], [0])  # the drift correction is not offered
        self.assertEqual(seen["targets"], [other])
        self.assertEqual(seen["button"], "Repeat on 1 Dataset")
        self.assertIn("not repeated", seen["note"])
        self.assertNotIn("not repeated", seen["greyed"])  # its tooltip says why
        self.assertEqual(seen["offered"], ["other", "waves"])  # binning also takes complex values
        names = [item.name for item in self.window.experiment.items()]
        self.assertIn("other_proc", names)


class RepeatDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_only_datasets_the_steps_can_start_from_are_offered(self) -> None:
        extract = {"operation": "extract_complex_part", "part": "magnitude"}
        made = with_history(stack(), RECORDS["flip"], extract, RECORDS["filter"])
        dialog = RepeatProcessingDialog(
            [("m", "wave_magnitude", steps_of(made))],
            [("m", "wave_magnitude"), ("w1", "wave1", True), ("w2", "wave2", True), ("r", "real1")],
            source_id="m",
        )
        rows = {entry.text(): entry for entry in map(dialog.list_targets.item, range(4))}

        def offered() -> list[str]:
            return [name for name, entry in rows.items() if not entry.isHidden()]

        self.assertEqual(dialog.step_indexes(), [0, 1, 2])
        self.assertEqual(offered(), ["wave1", "wave2"])
        self.assertIn("complex datasets", dialog.lbl_targets.text())
        rows["wave1"].setCheckState(Qt.CheckState.Checked)
        self.assertEqual(dialog.target_ids(), ["w1"])
        self.assertTrue(dialog.btn_repeat.isEnabled())
        # Only the filter, on real values: the wave goes, with its tick.
        for row in (0, 1):
            dialog.list_steps.item(row).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(offered(), ["real1"])
        self.assertIn("real values", dialog.lbl_targets.text())
        self.assertEqual(dialog.target_ids(), [])
        dialog.list_steps.item(1).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(dialog.target_ids(), ["w1"])
        dialog.deleteLater()

    def test_a_target_tried_as_the_source_keeps_its_tick(self) -> None:
        steps = steps_of(with_history(stack(), RECORDS["flip"]))
        names = [("a", "A"), ("b", "B"), ("c", "C")]
        dialog = RepeatProcessingDialog(
            [("a", "A", steps), ("b", "B", steps)], names, source_id="a", selected_ids=["b", "c"]
        )
        dialog.cmb_source.setCurrentIndex(1)
        self.assertEqual(dialog.target_ids(), ["c"])
        dialog.cmb_source.setCurrentIndex(0)
        self.assertEqual(dialog.target_ids(), ["b", "c"])
        dialog.deleteLater()

    def test_steps_that_do_not_fit_together_are_not_repeated(self) -> None:
        ramp = {"operation": "remove_phase_ramp", "removed": "ramp and offset",
                "weighted_by_magnitude": True, "fit_region_px": "whole image", "apply_to": "all_layers"}
        extract = {"operation": "extract_complex_part", "part": "magnitude"}
        made = with_history(stack(), RECORDS["filter"], {"operation": "combine_as_complex"}, ramp, extract)
        dialog = RepeatProcessingDialog(
            [("m", "m", steps_of(made))], [("m", "m"), ("w", "wave", True), ("r", "real1")], source_id="m"
        )
        self.assertEqual(dialog.step_indexes(), [2, 3])  # from the complex dataset on
        dialog.list_targets.item(1).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(dialog.btn_repeat.isEnabled())
        dialog.list_steps.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertIn("takes complex values, but the steps ticked before it leave real ones", dialog.lbl_skipped.text())
        self.assertFalse(dialog.btn_repeat.isEnabled())
        dialog.deleteLater()

    def test_a_step_not_repeated_is_named_and_the_others_are_ticked(self) -> None:
        one_layer = dict(RECORDS["filter"], apply_to="current_layer", current_layer=1)
        s = stack()
        s.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            {"operation": "drift_correction"}, RECORDS["flip"], RECORDS["filter"], one_layer,
        ]
        dialog = RepeatProcessingDialog([("a", "A", steps_of(s))], [("a", "A"), ("b", "B")], source_id="a")
        greyed = dialog.list_steps.item(0)
        self.assertFalse(greyed.flags() & Qt.ItemFlag.ItemIsEnabled)
        self.assertEqual(greyed.checkState(), Qt.CheckState.Unchecked)
        self.assertFalse(dialog.lbl_skipped.isHidden())
        self.assertRegex(
            dialog.lbl_skipped.text(),
            r"^Step 1 \(.+\) is not repeated: the steps ticked are made on each dataset as it is\.$",
        )
        # One layer's number may be another layer there: ticked by choice.
        self.assertEqual(dialog.step_indexes(), [1, 2])
        self.assertIn("another layer", dialog.list_steps.item(3).toolTip())
        dialog.list_steps.item(3).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(dialog.step_indexes(), [1, 2, 3])
        dialog.deleteLater()
        # Nothing skipped: no note, and a one-layer step is ticked.
        s.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [RECORDS["flip"], one_layer]
        dialog = RepeatProcessingDialog([("a", "A", steps_of(s))], [("a", "A"), ("b", "B")], source_id="a")
        self.assertTrue(dialog.lbl_skipped.isHidden())
        self.assertEqual(dialog.step_indexes(), [0, 1])
        dialog.deleteLater()

    def test_the_source_is_not_among_the_targets(self) -> None:
        s = stack()
        s.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [RECORDS["flip"]]
        dialog = RepeatProcessingDialog(
            [("a", "A", steps_of(s)), ("b", "B", steps_of(s))],
            [("a", "A"), ("b", "B"), ("c", "C")],
            source_id="a",
            selected_ids=["b", "c"],
        )
        self.assertEqual(dialog.target_ids(), ["b", "c"])
        dialog.cmb_source.setCurrentIndex(1)  # B: B leaves the targets
        self.assertEqual(dialog.target_ids(), ["c"])
        self.assertEqual(dialog.btn_repeat.text(), "Repeat on 1 Dataset")
        dialog.edit_suffix.setText(" ")
        self.assertFalse(dialog.btn_repeat.isEnabled())  # a new name needs a suffix
        dialog.list_targets.item(2).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(dialog.target_ids(), [])
        dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
