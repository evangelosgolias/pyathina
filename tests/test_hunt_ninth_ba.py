"""Ninth bug hunt (22 December 2026), the main window: each test failed
before its fix."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tests.main_window_case import MainWindowTestCase

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina.models import ImageStack
from pyathina.plot_defaults import set_plot_defaults
from pyathina.preferences import PREFERENCES_KEY, Preferences
from pyathina.rgb_composite import CLASS_COLORS, CLASS_METADATA_KEY


class MeasuredWindowTests(MainWindowTestCase):
    """The Measure controls show and change the front window's measurement;
    each window keeps its own."""

    def setUp(self) -> None:
        super().setUp()
        self.panel = self.window.processing
        self.a, self.b = (self._image(name) for name in "AB")

    def _image(self, name, layers=1):
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((layers, 40, 60)), name=name)
        )
        return self.window.display_experiment_item(item_id)

    def _front(self, display) -> None:
        self.window._set_active_window(display.item_id, display)

    def _place(self, targets, *points) -> None:
        for target, point in zip(targets, points):
            target.setPos(*point)

    def _panel(self) -> tuple:
        """Distance, Angle, Mark dist. enabled, Reciprocal, 2π."""
        return (
            self.panel.btn_measure_distance.isChecked(),
            self.panel.btn_measure_angle.isChecked(),
            self.panel.btn_mark_distance.isEnabled(),
            self.panel.chk_reciprocal_measurement.isChecked(),
            self.panel.chk_inverse_two_pi.isChecked(),
        )

    def _cursors(self, display) -> tuple:
        """Cursors 1 and 3 shown, the report open."""
        first, _second, corner = display.viewer.measurement_targets
        return first.isVisible(), corner.isVisible(), display.measurement_report.isVisible()

    OFF = (False, False, False, False, False)

    def _check_two(self, one, other) -> None:
        self._front(one)
        self.panel.btn_measure_distance.click()
        self._place(one.viewer.measurement_targets, (10, 10), (13, 14))  # 5 px
        self.panel.chk_reciprocal_measurement.click()
        self._front(other)
        self.assertEqual(self._panel(), self.OFF)
        self.window.mark_active_measurement("distance")
        self.assertEqual(other.measurement_marks(), [])
        self.assertIn("No distance is measured", self.window.statusBar().currentMessage())
        # Measured too, in its own way; the first keeps its cursors.
        self.panel.btn_measure_angle.click()
        self._place(other.viewer.measurement_targets, (11, 10), (10, 12), (10, 10))
        self.panel.btn_mark_angle.click()
        self.assertEqual([m["label"] for m in other.measurement_marks()], ["90°"])
        self.assertEqual(one.measurement_marks(), [])
        self.assertEqual(self._panel(), (False, True, True, False, False))
        self._front(one)
        self.assertEqual(self._cursors(one), (True, False, True))
        self.assertEqual(self._panel(), (True, False, True, True, False))
        self.panel.btn_mark_distance.click()
        [mark] = one.measurement_marks()
        self.assertEqual(mark["label"], "R = 0.2 px⁻¹")
        # Mark angle took a third cursor that was not shown.
        self.panel.btn_mark_angle.click()
        self.assertEqual(len(one.measurement_marks()), 1)
        self.assertIn("No angle is measured", self.window.statusBar().currentMessage())
        # Off, and the report closed, are about their own window only.
        self.panel.btn_measure_distance.click()
        self.assertEqual(self._cursors(one), (False, False, False))
        self.assertEqual(self._cursors(other), (True, True, True))
        other.measurement_report.close()
        self.assertEqual(self._cursors(other), (False, False, False))
        self._front(other)
        self.assertEqual(self._panel(), self.OFF)
        self.panel.btn_measure_distance.click()
        self._front(one)
        self.panel.btn_measure_distance.click()
        other.measurement_report.close()  # behind: the button stays
        self.assertTrue(self.panel.btn_measure_distance.isChecked())
        one.close()
        self.assertFalse(self.panel.btn_measure_distance.isChecked())

    def test_two_images(self) -> None:
        self._check_two(self.a, self.b)

    def test_two_windows_of_an_image(self) -> None:
        second = self.window.display_experiment_item(self.a.item_id)
        self._check_two(self.a, second)

    def _plane(self, display):
        self._front(display)
        viewer = display.viewer
        viewer._set_line_roi_points(QPointF(5.0, 20.0), QPointF(50.0, 20.0))
        viewer.set_line_profile_defined(True)
        self.panel.line_slice_requested.emit()
        return self.window.line_slice_window

    def test_an_angle_with_a_plane_profile_just_opened(self) -> None:
        stack = self._image("S", layers=5)
        self._plane(stack)
        self.panel.btn_measure_angle.click()
        self._place(stack.viewer.measurement_targets, (11, 10), (10, 12), (10, 10))
        with patch.object(QInputDialog, "getDouble", return_value=(1.0, False)) as ask:
            self.panel.btn_set_measurement_scale.click()
        self.assertAlmostEqual(ask.call_args.args[3], 5.0**0.5)
        self.panel.chk_reciprocal_measurement.click()
        report = stack.measurement_report
        self.assertEqual(report.lbl_mode.text(), "Angle measurement")
        self.assertIn("Angle = 90°", report.lbl_values.text())

    def test_a_plane_profile_keeps_its_measurement_too(self) -> None:
        stack = self._image("S", layers=5)
        plane = self._plane(stack)
        report = stack.measurement_report
        self.panel.btn_measure_distance.click()
        self._place(plane._distance_measurement.targets, (1, 0), (4, 4))
        self.panel.chk_reciprocal_measurement.click()
        self.assertIn("R distance = 0.2\n", report.lbl_values.text())
        self.panel.btn_mark_distance.click()  # marks are kept on images
        self.assertEqual(stack.measurement_marks(), [])
        self._front(self.b)
        self.assertEqual(self._panel(), self.OFF)
        self.panel.btn_measure_distance.click()
        self.assertEqual(self._cursors(self.b), (True, False, True))
        # Its cursors moved: the report opened for it follows.
        self._place(plane._distance_measurement.targets, (1, 0), (4, 0))
        self.assertIn("distance = 3\n", report.lbl_values.text())
        plane.activated.emit()
        self.assertEqual(self._panel(), (True, False, True, True, False))
        plane.close()
        self.assertFalse(plane.distance_measurement_active())
        self.assertFalse(report.isVisible())
        self.assertEqual(self._panel(), (True, False, True, False, False))  # B's
        # Its report closed ends it as well.
        plane = self._plane(stack)
        self.panel.btn_measure_distance.click()
        report.close()
        self.assertFalse(plane.distance_measurement_active())
        self.assertEqual(self._panel()[:3], (False, False, False))


class ContrastRangeTests(MainWindowTestCase):
    """Preferences > Display > Contrast range, for the image a window opens with."""

    # Mean 1, standard deviation 3: µ ± 3σ is −8 … 10, the full range 0 … 10.
    CLEAR_SETTINGS = (PREFERENCES_KEY,)
    IMAGE = np.array([[10.0] + [0.0] * 9] * 2)

    def _set(self, **changes) -> None:
        with patch.object(self.window, "notify"):
            self.window._apply_preferences(replace(Preferences(), **changes))

    def _open(self, stack):
        item_id = self.window.add_stack_to_experiment(stack)
        return self.window.display_experiment_item(item_id)

    def _levels(self, display):
        return [round(float(value), 6) for value in display.viewer.hist.getLevels()]

    def test_full_intensity_range(self) -> None:
        for automatic in (True, False):
            self._set(contrast_mode="auto", auto_contrast=automatic)
            display = self._open(ImageStack(np.stack([self.IMAGE, 2 * self.IMAGE]), name="i"))
            self.assertEqual(self._levels(display), [0.0, 10.0])
            self.assertEqual(display.edit_hist_high.text(), "10")
            display.set_frame(1)
            self.assertEqual(self._levels(display), [0.0, 20.0 if automatic else 10.0])
            self._set(contrast_mode="mean_sigma", auto_contrast=automatic)
            display = self._open(ImageStack(self.IMAGE[None], name="m"))
            self.assertEqual(self._levels(display), [-8.0, 10.0])

    def test_a_class_map_and_typed_levels_keep_theirs(self) -> None:
        self._set(contrast_mode="auto")
        classes = ImageStack(self.IMAGE[None] / 5.0, name="c")
        classes.data_array.attrs[CLASS_METADATA_KEY] = {"mode": "classes"}
        display = self._open(classes)
        self.assertEqual(self._levels(display), [-0.5, len(CLASS_COLORS) - 0.5])
        self.assertTrue(display.chk_lock_levels.isChecked())
        image = self._open(ImageStack(self.IMAGE[None], name="i"))
        image.viewer.hist.setLevels(2.0, 3.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "e.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        again = self.window.stack_display_windows[image.item_id]
        self.assertTrue(self._wait_until(lambda: again._pending_restored_levels is None))
        self.assertEqual(self._levels(again), [2.0, 3.0])


class NewExperimentTests(MainWindowTestCase):
    """athina just started: Open, New and Quit asked to save changes."""

    CLEAR_SETTINGS = (PREFERENCES_KEY,)

    def setUp(self) -> None:
        super().setUp()  # the Operations Panel is shown at the start
        self.window.show()
        self.assertTrue(self._wait_until(self.window.processing_window.isVisible))

    def _asks(self) -> bool:
        with patch.object(
            self.window, "_confirm_unsaved_experiment_changes", return_value=False
        ) as ask:
            self.window._confirm_replace_experiment_with_unsaved_changes("opening")
        self.window._update_modified_marker()
        self.assertEqual(self.window.isWindowModified(), ask.called)
        return ask.called

    def test_nothing_done_asks_nothing(self) -> None:
        self.assertFalse(self._asks())
        self.window._show_4d_processing_window()
        self.window.processing_window.move(150, 150)
        self.window.one_d_operations_window.show()
        self.window.show_workplace_spaces()
        self.app.processEvents()
        self.assertFalse(self._asks())
        self.window.create_new_experiment()
        self.assertFalse(self._asks())

    def test_every_real_change_still_asks(self) -> None:
        window = self.window
        root = window.experiment.root_folder_id
        item_ids = []

        def named(what):
            with patch.object(QInputDialog, "getText", return_value=("N", True)):
                what()

        def add():
            item_ids.append(window.add_stack_to_experiment(ImageStack(np.ones((1, 3, 3)), name="A")))

        for change in (
            lambda: window.experiment.create_folder("F"),
            lambda: window.save_folder_note(root, "note"),
            lambda: named(window.create_notebook),
            lambda: named(window.create_workplace_space),
            add,
        ):
            self.assertFalse(self._asks())
            change()
            self.assertTrue(self._asks())
            window._mark_experiment_clean()
        # An experiment with a file asks for its windows too, as before.
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
            ):
                window.remove_experiment_items(item_ids)
            self.assertTrue(self._asks())
            self.assertTrue(window.save_experiment_file(Path(folder) / "e.h5"))
            self.assertFalse(self._asks())
            window.processing_window.hide()
            self.assertTrue(self._asks())


class StackBeingAlignedTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.a, self.b = (
            self.window.add_stack_to_experiment(ImageStack(np.ones((3, 5, 6)), name=name))
            for name in "AB"
        )
        self.window.display_experiment_item(self.b)
        self.window.display_experiment_item(self.a)
        # As while drift correction works on A.
        self.window._alignment_running = True
        self.window._alignment_target_id = self.a
        self.window.processing.set_alignment_running(True)
        self.addCleanup(setattr, self.window, "_alignment_running", False)

    def _names(self) -> list:
        return sorted(item.name for item in self.window.experiment.items())

    def test_average_and_delete_waits(self) -> None:
        # The stack was averaged as it was and deleted, the correction lost.
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes) as ask,
            patch.object(QMessageBox, "information") as told,
        ):
            self.window.average_and_delete_active_stack()
            ask.assert_not_called()
            self.assertIn("drift correction", told.call_args.args[2])
            self.assertEqual(self._names(), ["A", "B"])
            self.window._set_active_window(self.b)
            self.window.average_and_delete_active_stack()  # another stack may
        self.assertEqual(self._names(), ["A", "B_avg"])

    def test_the_panel_stays_off_when_another_dataset_goes(self) -> None:
        panel = self.window.processing
        off = (panel.btn_align, panel.btn_average_delete_stack, panel.btn_centre_histogram)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([self.b])
        self.assertEqual([button.isEnabled() for button in off], [False] * 3)
        self.window._alignment_running = False
        self.window._sync_processing_target()
        panel.set_alignment_running(False)
        self.assertEqual([button.isEnabled() for button in off], [True] * 3)


class ProfileWidthPreferenceTests(MainWindowTestCase):
    """Preferences > Plots > Line profile width, for the profiles opened
    after windows of the session were closed."""

    CLEAR_SETTINGS = (PREFERENCES_KEY,)

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(set_plot_defaults, Preferences())
        # Row r holds r²: the mean of rows 20 ± k is 400 + k (k + 1) / 3.
        rows = np.arange(40.0)[:, None] ** 2 * np.ones(60)
        item_id = self.window.add_stack_to_experiment(ImageStack(np.stack([rows, rows]), name="S"))
        self.viewer = self.window.display_experiment_item(item_id).viewer

    def _plot(self, plot) -> None:
        """A profile along row 20 (closing one takes its line away)."""
        self.viewer._set_line_roi_points(QPointF(5.0, 20.0), QPointF(50.0, 20.0))
        self.viewer.set_line_profile_defined(True)
        plot()

    def _prefer(self, width) -> None:
        with patch.object(self.window, "notify"):
            self.window._apply_preferences(Preferences(line_profile_width=width))

    def test_a_line_profile_opened_again(self) -> None:
        self._plot(self.window.plot_line_profile)
        line = self.window.line_profile_window
        np.testing.assert_allclose(line._y, 400.0)
        line.close()
        self._prefer(9)
        self._plot(self.window.plot_line_profile)
        self.assertEqual(line.spin_profile_width.value(), 9)
        np.testing.assert_allclose(line._y, 400.0 + 4 * 5 / 3)
        # An open one keeps its width; the next one takes the new one.
        self._prefer(3)
        self._plot(self.window.plot_line_profile)
        self.assertEqual(line.spin_profile_width.value(), 9)
        line.close()
        self._plot(self.window.plot_line_profile)
        np.testing.assert_allclose(line._y, 400.0 + 2 / 3)

    def test_plane_profiles_the_first_one_too(self) -> None:
        self._prefer(9)
        self._plot(self.window.plot_line_slice)
        plane = self.window.line_slice_window
        np.testing.assert_allclose(plane._slice_image, 400.0 + 4 * 5 / 3)
        plane.close()
        self._prefer(3)
        self._plot(self.window.plot_line_slice)
        np.testing.assert_allclose(plane._slice_image, 400.0 + 2 / 3)
        self.assertEqual(plane.spin_profile_width.value(), 3)

    def test_xps_profiles(self) -> None:
        window = self.window._ensure_xps_profile_window()
        self._prefer(5)
        self.assertEqual(window.spin_profile_width.value(), 5)
        window.show()
        self._prefer(7)
        self.assertEqual(window.spin_profile_width.value(), 5)
        window.close()
        self.assertEqual(window.spin_profile_width.value(), 7)


class AverageAndDeleteWithTypedValuesTests(MainWindowTestCase):
    def test_values_typed_in_edit_data_are_asked_about(self) -> None:
        # They were dropped without a word.
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((2, 3, 3)), name="A"))
        self.window.display_experiment_item(item_id)
        self.window.show_data_editor(item_id)
        editor = self.window._data_editors[item_id]
        index = editor.table.model().index(0, 1)
        self.assertTrue(editor.table.model().setData(index, "101", Qt.ItemDataRole.EditRole))
        yes, cancel = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Cancel
        with patch.object(QMessageBox, "question", return_value=cancel) as ask:
            self.window.average_and_delete_active_stack()
        ask.assert_called_once()
        self.assertIn("Edit data holds changes to 'A'", ask.call_args.args[2])
        self.assertTrue(editor.has_changes())
        self.assertEqual([i.name for i in self.window.experiment.items()], ["A"])
        with patch.object(QMessageBox, "question", return_value=yes) as ask:
            self.window.average_and_delete_active_stack()
        ask.assert_called_once()
        [average] = self.window.experiment.items()
        self.assertEqual(average.name, "A_avg")
        np.testing.assert_array_equal(average.stack.data, 1.0)

    def test_without_typed_values_nothing_more_is_said(self) -> None:
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((2, 3, 3)), name="A"))
        self.window.display_experiment_item(item_id)
        self.window.show_data_editor(item_id)
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ) as ask:
            self.window.average_and_delete_active_stack()
        self.assertNotIn("Edit data", ask.call_args.args[2])
        self.assertEqual([i.name for i in self.window.experiment.items()], ["A_avg"])


class ModifiedMarkerTests(MainWindowTestCase):
    """The title bar's mark of unsaved changes stayed off."""

    def setUp(self) -> None:
        super().setUp()
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack(np.zeros((9, 4, 5)), name="A"))
        self.item_id = item_id
        self.folder = window.experiment.create_folder("F")
        window._refresh_browser()
        self.display = window.display_experiment_item(item_id)
        with patch.object(QInputDialog, "getText", return_value=("N", True)):
            window.create_notebook()
        self.app.processEvents()

    def _clean(self) -> None:
        self.app.processEvents()
        self.window._mark_experiment_clean()

    def test_every_change_that_is_saved_shows(self) -> None:
        window, display = self.window, self.display
        [notebook] = window.notebook_windows.values()
        window._modified_timer.setInterval(0)

        def rename_space() -> None:
            with patch.object(QInputDialog, "getText", return_value=("Mine", True)):
                window.rename_workplace_space(0)

        for name, change in (
            ("dataset note", lambda: window.save_dataset_note(self.item_id, "note")),
            ("move", lambda: window.move_experiment_item(self.item_id, self.folder.folder_id)),
            ("undo move", window.undo_last_move),
            ("Save view", window.save_active_roi_view),
            ("notebook text", lambda: notebook.text_edit.insertPlainText("x")),
            ("notebook title", lambda: notebook.title_edit.setText("Log")),
            ("rename a space", rename_space),
            ("layer", lambda: display.set_frame(2)),
            ("levels", lambda: display.viewer.hist.setLevels(1.0, 2.0)),
            ("colormap", lambda: display.viewer.hist.gradient.loadPreset("viridis")),
            ("zoom", lambda: display.viewer.plot.vb.setRange(xRange=(1, 2), yRange=(1, 2))),
        ):
            with self.subTest(name):
                self._clean()
                change()
                self.assertTrue(self._wait_until(window.isWindowModified, timeout=1.0))
                self.assertTrue(window._experiment_has_unsaved_changes())

    def test_a_slider_works_it_out_once(self) -> None:
        window = self.window
        self._clean()
        with patch.object(
            window, "_experiment_light_fingerprint", wraps=window._experiment_light_fingerprint
        ) as compared:
            for layer in range(1, 9):
                self.display.set_frame(layer)
            self.assertEqual(compared.call_count, 0)  # not at every step
            window._modified_timer.timeout.emit()
            window._modified_timer.stop()
            self.assertEqual(compared.call_count, 1)
            self.assertTrue(window.isWindowModified())
            self.display.set_frame(0)
            self.assertFalse(window._modified_timer.isActive())


if __name__ == "__main__":
    unittest.main()
