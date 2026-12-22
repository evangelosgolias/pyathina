"""State that must follow: backups, undo of a calibration, notes and windows
in spaces (the fifth hunt, 21 December 2026)."""

from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.experiment import USER_NOTE_METADATA_KEY
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def image(name: str, layers: int = 2, ny: int = 40, nx: int = 60, seed: int = 0) -> ImageStack:
    data = np.random.default_rng(seed).normal(size=(layers, ny, nx))
    stack = ImageStack(data, name=name)
    stack.data_array = stack.data_array.assign_coords(
        x=("x", 100.0 + 0.5 * np.arange(nx)), y=("y", 50.0 + 0.5 * np.arange(ny))
    )
    return stack.with_linear_axis_ranges(axis_units={"x": "µm", "y": "µm"})


def quiet() -> ExitStack:
    stack = ExitStack()
    for name in ("question", "information", "warning", "critical"):
        stack.enter_context(patch.object(QMessageBox, name, return_value=QMessageBox.StandardButton.Yes))
    return stack


class StateTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def shown(self, stack: ImageStack) -> tuple[str, object]:
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        QApplication.processEvents()
        return item_id, self.window.stack_display_windows[item_id]

    def console(self, line: str) -> str:
        return str(self.window._console_window().run_igor_command(line) or "")

    def test_undo_of_a_calibration_after_restore_does_not_shift_again(self) -> None:
        from pyathina.calibrate_dialog import Calibration

        window = self.window
        energies = np.linspace(700.0, 730.0, 12)
        stack = ImageStack(np.random.default_rng(1).normal(size=(12, 16, 16)) + 10.0, name="A")
        stack.data_array = stack.data_array.assign_coords(z=("z", energies))
        stack.data_array.coords["z"].attrs.update(long_name="Photon energy", units="eV")
        item_id, display = self.shown(stack)

        def first_energy() -> float:
            return float(window.experiment.get(item_id).full_stack.z_coords[0])

        with quiet():
            window.centre_active_histogram()
        display.show_roi(True)
        display.viewer.set_roi(2.0, 2.0, 6.0, 6.0)
        with quiet():
            window.plot_z_profile()
        window._maybe_set_1d_operations_target(window.z_profile_window)
        with quiet():
            window.open_peak_fit(target=window.z_profile_window)
        fit = window.peak_fit_windows[-1]
        shift = Calibration(
            shift=2.0, reference="ref", reference_energy=717.0, line="L",
            fitted_energy=715.0, apply_to="dataset", keep=False,
        )
        with quiet():
            window.apply_calibration(fit, shift)
        self.assertEqual(first_energy(), 702.0)
        with quiet():
            window.restore_experiment_backup(item_id)
        self.assertEqual(first_energy(), 700.0)
        with quiet():
            fit.undo()
        QApplication.processEvents()
        self.assertEqual(first_energy(), 700.0)  # was 698

    def test_killwaves_takes_the_backup_along_and_undo_brings_both(self) -> None:
        item_id, _display = self.shown(image("d"))
        with quiet():
            self.window.centre_active_histogram()
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))
        self.console("KillWaves d")
        self.assertEqual([item.name for item in self.window.experiment.items()], [])
        console = self.window._console_window().console
        console._undo(console._undo_stack.pop())
        QApplication.processEvents()
        self.assertEqual(sorted(item.name for item in self.window.experiment.items()), ["d", "d_undo"])
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))

    def test_undo_of_killwaves_renames_the_backup_with_its_dataset(self) -> None:
        item_id, _display = self.shown(image("d"))
        before = self.window.experiment.get(item_id).stack.data.copy()
        with quiet():
            self.window.centre_active_histogram()
        self.console("KillWaves d")
        new_id, _new = self.shown(image("d", seed=3))  # the name is taken
        console = self.window._console_window().console
        console._undo(console._undo_stack.pop())
        QApplication.processEvents()
        self.assertEqual(
            sorted(item.name for item in self.window.experiment.items()), ["d", "d_0", "d_0_undo"]
        )
        with quiet():
            self.window.restore_experiment_backup(item_id)
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, before)
        self.window._set_active_window(new_id)
        with quiet():
            self.window.centre_active_histogram()  # its backup d_undo can be made
        self.assertIsNotNone(self.window.experiment.backup_for(new_id))

    def test_the_console_renames_a_backup_with_its_dataset_and_back(self) -> None:
        item_id, _display = self.shown(image("d"))
        with quiet():
            self.window.centre_active_histogram()
        backup = self.window.experiment.backup_for(item_id)
        self.window.display_experiment_item(backup.item_id)
        console = self.window._console_window().console
        for line in ("Rename d, better", "MoveWave d, :better"):
            with self.subTest(line=line):
                self.console(line)
                item = self.window.experiment.get(item_id)
                self.assertEqual((item.name, backup.name), ("better", "better_undo"))
                self.assertIs(self.window.experiment.backup_for(item_id), backup)
                console._undo(console._undo_stack.pop())
                self.assertEqual((item.name, backup.name), ("d", "d_undo"))
        self.console("Rename d, better")
        self.assertEqual(self.window.stack_display_windows[backup.item_id].windowTitle(), "better_undo")

    def test_the_console_cannot_write_into_a_backup(self) -> None:
        item_id, _display = self.shown(image("e"))
        before = self.window.experiment.get(item_id).stack.data.copy()
        with quiet():
            self.window.centre_active_histogram()
        for line in ("e_undo = 5", "Duplicate/O e, e_undo"):
            self.assertIn("backup", self.console(line))
        with quiet():
            self.window.restore_experiment_backup(item_id)
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, before)

    def test_restore_keeps_the_note_typed_last(self) -> None:
        for number, first in enumerate(("sample 3, Fe edge", None)):
            with self.subTest(first=first):
                item_id, _display = self.shown(image(f"img{number}"))
                if first:
                    self.window.save_dataset_note(item_id, first)
                with quiet():
                    self.window.centre_active_histogram()
                self.window.save_dataset_note(item_id, "Drift: 2 px in layer 5")
                with quiet():
                    self.window.restore_experiment_backup(item_id)
                note = self.window.experiment.get(item_id).metadata[USER_NOTE_METADATA_KEY]
                self.assertEqual(note["text"], "Drift: 2 px in layer 5")

    def test_restore_after_a_turn_clears_a_second_windows_drawing(self) -> None:
        item_id, first = self.shown(image("sq", ny=40, nx=40))
        second = self.window.display_experiment_item(item_id)
        QApplication.processEvents()
        self.assertFalse(second.shows_image_drawing)
        with quiet():
            self.window._overwrite_with_rotation(item_id, 90.0, False)
        second.viewer.drawing_layer.add_record(
            {"kind": "text", "pin": "image", "points": [[110.0, 55.0]], "text": "on the turned image"}
        )
        with quiet():
            self.window.restore_experiment_backup(item_id)
        QApplication.processEvents()
        self.assertEqual(second.viewer.drawing_layer.records(), [])

    def test_restore_keeps_locked_levels(self) -> None:
        item_id, display = self.shown(image("lock"))
        display.viewer.hist.setLevels(0.25, 0.5)
        display.chk_lock_levels.setChecked(True)
        with quiet():
            self.window.centre_active_histogram()
            self.window.restore_experiment_backup(item_id)
        QApplication.processEvents()
        self.assertTrue(display.chk_lock_levels.isChecked())
        self.assertEqual(tuple(display.viewer.hist.getLevels()), (0.25, 0.5))

    def test_restore_after_set_scaling_puts_back_what_is_placed_on_the_image(self) -> None:
        from PyQt6.QtCore import QPointF

        from pyathina.analysis import get_analysis_metadata
        from pyathina.operation_dialogs import DatasetScalingDialog

        item_id, display = self.shown(image("sc"))  # x 100…129.5 µm, 0.5 µm pixels
        display.viewer._set_line_roi_points(QPointF(105.0, 52.0), QPointF(120.0, 52.0))
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        with quiet():
            self.window.plot_line_profile()
        self.window.line_profile_window.btn_save_profile.click()
        QApplication.processEvents()
        (profile,) = [item for item in self.window.experiment.items() if item.kind == "line profile"]
        display.show_roi(True)
        display.viewer.set_roi(105.0, 52.0, 5.0, 3.0)
        self.window._set_active_window(item_id)
        with quiet():
            self.window.centre_active_histogram()
        scaling = ({"x": (0.0, 59.0), "y": None, "z": None}, {"x": "", "y": "", "z": ""}, {"x": "µm", "y": "µm", "z": ""})
        with quiet(), patch.object(DatasetScalingDialog, "exec", return_value=1), patch.object(
            DatasetScalingDialog, "scaling", return_value=scaling
        ):
            self.window.set_item_scaling(item_id)
        self.assertEqual(display.viewer.get_roi_bounds()[0], 10.0)  # pixel 10 at 1 µm
        with quiet():
            self.window.restore_experiment_backup(item_id)
        QApplication.processEvents()
        # Pixel 10 is 100 + 0.5·10 = 105 µm again, pixel 40 is 120 µm.
        geometry = get_analysis_metadata(self.window.experiment.get(profile.item_id))["geometry"]
        np.testing.assert_allclose(geometry["start_physical"], (105.0, 52.0))
        np.testing.assert_allclose(geometry["end_physical"], (120.0, 52.0))
        np.testing.assert_allclose(display.viewer.get_roi_bounds(), (105.0, 52.0, 5.0, 3.0))

    def test_restore_after_rotate_axes_is_not_taken_for_a_rescale(self) -> None:
        # A square image with x and y swapped has other x and y values on as
        # many pixels, but its pixels moved: the area is left where it is.
        from PyQt6.QtWidgets import QInputDialog

        item_id, display = self.shown(image("sq", ny=40, nx=40))
        display.show_roi(True)
        display.viewer.set_roi(105.0, 52.0, 5.0, 3.0)
        with quiet():
            self.window.centre_active_histogram()
        with quiet(), patch.object(QInputDialog, "getItem", return_value=("YXZ", True)):
            self.window.rotate_active_axes()
        QApplication.processEvents()
        area = display.viewer.get_roi_bounds()
        with quiet():
            self.window.restore_experiment_backup(item_id)
        QApplication.processEvents()
        self.assertEqual(display.viewer.get_roi_bounds(), area)

    def test_windows_in_a_space_not_selected_come_back_after_open(self) -> None:
        window = self.window
        window.show_workplace_spaces()
        state = window._workplace_spaces_state()
        state["spaces"] = [{"name": "S1"}, {"name": "S2"}]
        state["active_index"], state["mode"] = 0, "space"
        window._refresh_spaces_panel()
        first_id, first = self.shown(image("A"))
        first.set_frame(1)
        state["active_index"] = 1
        window._refresh_spaces_panel()
        window._apply_workplace_space_visibility()
        self.shown(image("B", seed=1))
        self.assertFalse(first.isVisible())
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "spaces.h5"
        window.save_experiment_file(path)
        window.open_experiment_file(path, confirm_unsaved=False)
        QTest.qWait(100)
        restored = window.stack_display_windows.get(first_id)
        self.assertIsNotNone(restored)
        self.assertFalse(restored.isVisible())
        state = window._workplace_spaces_state()
        state["active_index"] = 0
        window._refresh_spaces_panel()
        window._apply_workplace_space_visibility()
        self.assertTrue(restored.isVisible())
        self.assertEqual(restored.current_index, 1)


if __name__ == "__main__":
    unittest.main()
