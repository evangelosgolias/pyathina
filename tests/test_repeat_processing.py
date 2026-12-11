"""Repeat Processing…: each repeatable step gives what its menu command
gives (the same function, the recorded settings), steps that cannot be
repeated say why, and the window makes new datasets, leaving the chosen
ones as they were."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import image_operations as ops
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.repeat_processing import history, run_step, settings_of, steps_of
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
                same(self, run_step(s, record), expected[key])

    def test_resampling_keeps_the_factor_on_another_size(self) -> None:
        other = stack((2, 6, 10))
        result = run_step(other, RECORDS["resampling"])  # ×2 in x and y, layers kept
        self.assertEqual(result.data.shape, (2, 12, 20))

    def test_a_step_on_one_layer_acts_on_the_same_layer_number(self) -> None:
        s = stack()
        record = dict(RECORDS["filter"], apply_to="current_layer", current_layer=2)
        expected = ops.apply_image_filter(s, method="median", size=3, passes=2,
                                          apply_all_layers=False, current_index=2)
        same(self, run_step(s, record), expected)
        with self.assertRaises(ValueError):
            run_step(stack((2, 12, 16)), record)  # it has no layer 2

    def test_4d_data_every_chunk(self) -> None:
        s = stack((2, 3, 12, 16))
        result = run_step(s, RECORDS["binning"])
        self.assertTrue(result.is_4d)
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
        self.assertIn("reference", steps[1].reason)
        self.assertEqual(steps[2].title, "Median filter, 3 px, 2 passes, layer 1 only")
        self.assertEqual(steps[3].reason, "this step cannot be repeated yet")
        self.assertEqual(len(history(s)), 4)
        self.assertNotIn("operation", settings_of(RECORDS["binning"]))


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
        self.assertIn("waves: complex values are not repeated on", warning.call_args[0][2])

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
        self.window.workspace.select_datasets([other])
        seen = {}

        def accept(dialog: RepeatProcessingDialog) -> int:
            seen["source"] = dialog.source_id()
            seen["steps"] = dialog.step_indexes()
            seen["targets"] = dialog.target_ids()
            seen["button"] = dialog.btn_repeat.text()
            seen["greyed"] = dialog.list_steps.item(1).text()
            return QDialog.DialogCode.Accepted

        with patch.object(RepeatProcessingDialog, "exec", accept):
            self.window.run_command("repeat_processing")
        self.assertEqual(seen["source"], source)
        self.assertEqual(seen["steps"], [0])  # the drift correction is not offered
        self.assertEqual(seen["targets"], [other])
        self.assertEqual(seen["button"], "Repeat on 1 Dataset")
        self.assertIn("not repeated", seen["greyed"])
        names = [item.name for item in self.window.experiment.items()]
        self.assertIn("other_proc", names)


class RepeatDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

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
