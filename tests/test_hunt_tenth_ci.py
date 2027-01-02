"""What windows show of data that changed, that stand in another space or that
were removed: found by a random user of the whole program with a judge that
worked out after every step what each window must show (December 2026)."""

from __future__ import annotations

import gc
import tempfile
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QProgressDialog, QWidget

from pyathina.app_xmcd import ImageCalculationDialog
from pyathina.band_sharpen_dialog import SharpenDialog
from pyathina.complex_dialogs import CombineComplexDialog
from pyathina.dataset_windows import stored_note
from pyathina.domain_polar import DomainPolarDialog
from pyathina.k_conversion_dialog import KConversionDialog
from pyathina.models import ImageStack
from pyathina.ui_features import run_dialog
from pyathina.waves_dialogs import DIALOGS as WAVE_DIALOGS
from tests.main_window_case import MainWindowTestCase


class ProfilesFollowTheirImageTests(MainWindowTestCase):
    """An open profile is of the present data, also when the image no longer
    shows the area or the line it was measured on.

    The images are 10 x 10 pixels numbered from 0, layer after layer: row 8 of
    layer 1 is 180 ... 189, the mean of columns and rows 1 to 3 is 122."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id, self.display = self._marquee_test_display("w")
        self.viewer = self.display.viewer

    def _draw_line(self, start=(0.0, 8.0), end=(9.0, 8.0), viewer=None) -> None:
        """As the mouse does with Draw ROI > Line."""
        viewer = viewer or self.viewer
        viewer.start_drawing("line")
        viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
        viewer.set_line_profile_defined(True)
        viewer._emit_line_profile_finished()

    def _z_profile(self):
        self.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 2.0, 2.0))
        self.window.plot_z_profile()
        np.testing.assert_allclose(self.window.z_profile_window._y, [22.0, 122.0, 222.0])
        return self.window.z_profile_window

    def _console(self, line: str) -> None:
        self.window._console_window().run_igor_command(line)
        self.app.processEvents()

    def test_z_profile_after_a_line_was_drawn(self) -> None:
        """The line takes the area off the image: the Z-profile showed, and
        saved, the values of before the next processing."""
        z_profile = self._z_profile()
        self._draw_line()
        self.assertFalse(self.viewer.has_area_selection())

        self.window.flip_active_stack()
        np.testing.assert_allclose(z_profile._y, [222.0, 122.0, 22.0])
        self._console("w = w + 1000")
        np.testing.assert_allclose(z_profile._y, [1222.0, 1122.0, 1022.0])
        # Mean or sum of its 9 pixels, and the dataset's new name.
        self.window.processing.cmb_zprofile_stat.setCurrentIndex(
            self.window.processing.cmb_zprofile_stat.findData("sum")
        )
        np.testing.assert_allclose(z_profile._y, [10998.0, 10098.0, 9198.0])
        self.window.rename_experiment_item(self.item_id, "new name")
        self.assertIn("new name", z_profile.info_label.text())

        self.window.save_z_profile()
        saved = self.window.experiment.items()[-1]
        self.assertEqual(saved.name, "new name_zprof")
        np.testing.assert_allclose(saved.profile.values, [10998.0, 10098.0, 9198.0])
        # The line stays the image's selection, and a new area is the profile's.
        self.assertFalse(self.viewer.has_area_selection())
        self.viewer.set_rectangle_roi(QRectF(4.0, 1.0, 2.0, 2.0))
        np.testing.assert_allclose(z_profile._y, [11025.0, 10125.0, 9225.0])

    def test_z_profile_of_an_area_no_longer_shown_keeps_its_pixels(self) -> None:
        z_profile = self._z_profile()
        self._draw_line()
        self._console('SetScale/P x, 0, 0.5, "um", w')
        np.testing.assert_allclose(z_profile._y, [22.0, 122.0, 222.0])
        np.testing.assert_allclose(z_profile._roi, [0.5, 1.0, 1.0, 2.0], atol=1e-9)
        self._console("w = w * 2")
        np.testing.assert_allclose(z_profile._y, [44.0, 244.0, 444.0])

    def test_t_profile_after_a_line_was_drawn(self) -> None:
        data = np.arange(2 * 3 * 100, dtype=float).reshape(2, 3, 10, 10)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="four"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 2.0, 2.0))
        self.window.plot_t_profile()
        t_profile = self.window.t_profile_window
        np.testing.assert_allclose(t_profile._y, [22.0, 322.0])
        self._draw_line(viewer=display.viewer)
        display.slider.setValue(2)
        np.testing.assert_allclose(t_profile._y, [222.0, 522.0])
        self._console("four = four * 2")
        np.testing.assert_allclose(t_profile._y, [444.0, 1044.0])
        # Without chunks there is no t profile: it kept, and saved, the old one.
        self.window._set_1d_operations_target(t_profile)
        self._console("DeletePoints/M=3 1, 1, four")
        self.assertFalse(self.window.experiment.get(item_id).is_4d)
        self.assertTrue(self._wait_until(lambda: not t_profile.isVisible()))
        self.assertIn("has no chunks any more", self.window.statusBar().currentMessage())
        self.assertIsNot(self.window._one_d_operations_target, t_profile)

    def test_line_and_plane_profile_after_another_line_was_begun(self) -> None:
        """Draw ROI > Line takes the line off the image at once, whether or
        not another one is drawn."""
        self._draw_line()
        self.window.plot_line_profile()
        self.window.plot_line_slice(source_display=self.display)
        line, plane = self.window.line_profile_window, self.window.line_slice_window
        row = np.arange(80.0, 90.0)
        np.testing.assert_allclose(line._y, row)
        self.viewer.start_drawing("line")
        self.assertFalse(self.viewer.line_profile_is_defined())

        self.display.slider.setValue(1)
        np.testing.assert_allclose(line._y, row + 100.0)
        self._console("w = w * 2")
        np.testing.assert_allclose(line._y, 2.0 * (row + 100.0))
        np.testing.assert_allclose(
            plane._slice_image, [2.0 * row, 2.0 * row + 200.0, 2.0 * row + 400.0]
        )
        self._console('SetScale/P x, 0, 0.5, "um", w')
        np.testing.assert_allclose(line._y, 2.0 * (row + 100.0))
        np.testing.assert_allclose(line._line_points, [(0.0, 8.0), (4.5, 8.0)], atol=1e-9)

    def test_line_profile_on_a_plane_profile_whose_line_is_gone(self) -> None:
        self._draw_line()
        self.window.plot_line_slice(source_display=self.display)
        plane = self.window.line_slice_window
        self._draw_line((0.0, 1.0), (9.0, 1.0), viewer=plane)  # along layer 1
        self.window.plot_line_profile(source_display=plane)
        line = self.window.line_profile_window
        np.testing.assert_allclose(line._y, np.arange(180.0, 190.0))
        plane.start_drawing("line")
        self._console("w = w * 2")
        np.testing.assert_allclose(line._y, 2.0 * np.arange(180.0, 190.0))

    def test_xps_profile_after_another_line_was_begun(self) -> None:
        self._draw_line()
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_window
        xps.set_xps_scale((0.0, 8.0), (9.0, 8.0))
        self.window.plot_xps_profile(window=xps, show_errors=False, source_display=self.display)
        np.testing.assert_allclose(xps._y, np.arange(80.0, 90.0))
        self.viewer.start_drawing("line")
        self._console("w = w * 2")
        np.testing.assert_allclose(xps._y, 2.0 * np.arange(80.0, 90.0))

    def test_width_and_reverse_while_the_line_is_hidden(self) -> None:
        """A circle drawn hides the line. The box said 3 px and the profile
        stayed 1 px wide, until the next layer; Reverse did nothing."""
        self._draw_line()
        self.window.plot_line_profile()
        self.window.plot_line_slice(source_display=self.display)
        line, plane = self.window.line_profile_window, self.window.line_slice_window
        self.window.start_active_drawing("circle")
        self.assertFalse(self.viewer.has_line_profile_roi())
        # The column, plus 90 in the line's row 8 and 40 and 160 beside it.
        self._console("w = p + 10 * (q - 5)^2")
        columns = np.arange(10.0)
        np.testing.assert_allclose(line._y, columns + 90.0)
        line.spin_profile_width.setValue(3)
        plane.spin_profile_width.setValue(3)
        np.testing.assert_allclose(line._y, columns + 290.0 / 3.0)
        np.testing.assert_allclose(plane._slice_image[0], columns + 290.0 / 3.0)
        self.assertIn("width 3 px", line.info_label.text())

        # Reverse turns every profile along the line, as when it is shown.
        for turned in (columns[::-1], columns, columns[::-1]):
            (line if turned[0] else plane).btn_reverse_line.click()
            np.testing.assert_allclose(line._y, turned + 290.0 / 3.0)
            np.testing.assert_allclose(plane._slice_image[2], turned + 290.0 / 3.0)
        self.assertFalse(self.viewer.has_line_profile_roi())
        # Shown again, the image's line has the profiles' direction.
        self.viewer.show_line_profile_roi()
        np.testing.assert_allclose(
            self.viewer.get_line_profile_points(), line._line_points, atol=1e-6
        )
        # One whose line was given up is turned as well.
        self.viewer.start_drawing("line")
        line.btn_reverse_line.click()
        np.testing.assert_allclose(line._y, columns + 290.0 / 3.0)
        line.spin_profile_width.setValue(1)
        np.testing.assert_allclose(line._y, columns + 90.0)

    def test_reverse_from_behind_another_image_turns_every_profile(self) -> None:
        self._draw_line()
        self.window.plot_line_profile()
        self.window.plot_line_slice(source_display=self.display)
        self._marquee_test_display("other")
        self.window.line_profile_window.btn_reverse_line.click()
        turned = np.arange(80.0, 90.0)[::-1]
        np.testing.assert_allclose(self.window.line_profile_window._y, turned)
        np.testing.assert_allclose(self.window.line_slice_window._slice_image[0], turned)

    def test_profiles_go_on_when_one_of_two_windows_closes(self) -> None:
        """They stayed on the layer of the window that was closed."""
        second = self.window.display_experiment_item(self.item_id)
        self._draw_line(viewer=second.viewer)
        second.slider.setValue(2)
        self.window.plot_line_profile(source_display=second)
        self.window.plot_line_slice(source_display=second)
        line, plane = self.window.line_profile_window, self.window.line_slice_window
        np.testing.assert_allclose(line._y, np.arange(280.0, 290.0))
        second.close()
        self.app.processEvents()
        self.assertTrue(line.isVisible())
        self.assertEqual(self.display.current_index, 0)
        np.testing.assert_allclose(line._y, np.arange(80.0, 90.0))
        self.assertAlmostEqual(plane.current_index_line.value(), self.display.stack.z_value(0))

    def test_no_profile_takes_the_area_of_another_image(self) -> None:
        """Only the image the open profile belongs to is measured there."""
        z_profile = self._z_profile()
        other, _display = self._marquee_test_display("other")
        self.assertEqual(self.window.active_window_id, other)
        self.window.plot_z_profile(show_errors=False)
        self.assertEqual(z_profile._stack_name, "w")
        np.testing.assert_allclose(z_profile._y, [22.0, 122.0, 222.0])


class MovedDatasetsTests(MainWindowTestCase):
    """What goes by the folders of the datasets follows a single one that is
    moved, as it follows several."""

    def setUp(self) -> None:
        super().setUp()
        experiment = self.window.experiment
        self.folder = experiment.create_folder("S")
        self.other = experiment.create_folder("T")
        energies = np.linspace(700.0, 730.0, 16)
        self.ids = []
        for number in range(4):
            spectrum = xr.DataArray(
                np.arange(16.0) + number, dims=("energy",), coords={"energy": energies}
            )
            spectrum.coords["energy"].attrs["units"] = "eV"
            self.ids.append(experiment.add_profile(
                spectrum, name=f"s{number}", kind="Igor wave", parent_id=self.folder.folder_id
            ).item_id)
        self.window._refresh_browser()

    def _sets(self) -> list[tuple]:
        return [
            (entry.name, *entry.names)
            for entry in self.window.one_d_operations.set_bar.sets()
        ]

    def _drop(self, item_ids: list[str], folder) -> None:
        self.window.workspace.data_tree.dataset_dropped.emit(item_ids, folder.folder_id)
        self.app.processEvents()

    def test_sets_of_spectra_follow_a_moved_one(self) -> None:
        every = ("root/S · 4 spectra", "s0", "s1", "s2", "s3")
        self.assertEqual(self._sets(), [every])
        self._drop([self.ids[3]], self.other)
        self.assertEqual(self._sets(), [("root/S · 3 spectra", "s0", "s1", "s2")])
        self._drop([self.ids[2]], self.other)
        self.assertEqual(
            self._sets(), [("root/S · 2 spectra", "s0", "s1"), ("root/T · 2 spectra", "s2", "s3")]
        )
        self.window.undo_last_move()
        self.assertEqual(self._sets(), [("root/S · 3 spectra", "s0", "s1", "s2")])
        self.window._console_window().run_igor_command("MoveWave root:T:s3, root:S:")
        self.app.processEvents()
        self.assertEqual(self._sets(), [every])
        self.window.workspace.data_tree.folder_dropped.emit(
            self.folder.folder_id, self.other.folder_id
        )
        self.app.processEvents()
        self.assertEqual(self._sets(), [("root/T/S · 4 spectra", *every[1:])])

    def test_the_row_of_a_moved_dataset_stands_in_its_place(self) -> None:
        workspace = self.window.workspace
        workspace.set_sort("insertion")
        self._drop([self.ids[0]], self.other)
        self._drop([self.ids[0]], self.folder)
        row = workspace._browser_nodes[("folder", self.folder.folder_id)]
        self.assertEqual([row.child(k).text(0) for k in range(row.childCount())], ["s0", "s1", "s2", "s3"])
        self.assertEqual(workspace.selected_item_ids(), [self.ids[0]])


class UseROITests(MainWindowTestCase):
    """The ROI ticks of the panel say what the image shows."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id, self.display = self._marquee_test_display("w")
        self.display.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 4.0, 4.0))

    def _ticks(self) -> set[bool]:
        panel = self.window.processing
        return {
            box.isChecked()
            for box in (panel.chk_alignment_roi, panel.chk_operations_roi, panel.chk_profile_roi)
        }

    def test_the_ticks_go_with_the_rectangle(self) -> None:
        """A line or another shape that is begun takes it off the image."""
        viewer = self.display.viewer
        self.assertEqual(self._ticks(), {True})
        for shape in ("line", "circle", "polygon"):
            viewer.set_rectangle_roi(QRectF(1.0, 1.0, 4.0, 4.0))
            self.assertEqual(self._ticks(), {True}, shape)
            self.window.start_active_drawing(shape)
            self.assertFalse(viewer.has_roi(), shape)
            self.assertEqual(self._ticks(), {False}, shape)
        # Another image's drawing is not the active one's.
        _other, second = self._marquee_test_display("other")
        second.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 4.0, 4.0))
        viewer.start_drawing("line")
        self.assertEqual(self._ticks(), {True})

    def test_drift_with_use_roi_and_no_rectangle_is_refused(self) -> None:
        """It took the whole image, and unticked the box without a word."""
        box = self.window.processing.chk_alignment_roi
        self.display.viewer.roi.hide()  # however it went
        self.assertTrue(box.isChecked())
        ran = patch.object(self.window, "_create_backup", side_effect=AssertionError("Drift ran"))
        for auto in (False, True):
            with ran, patch("pyathina.app_alignment.QMessageBox.warning") as warned:
                self.window.run_alignment(auto_roi=auto)
            self.assertIn("Use ROI is ticked", warned.call_args.args[2])
            self.assertFalse(self.window._alignment_running)
            self.assertTrue(box.isChecked())
        self.assertEqual([item.name for item in self.window.experiment.items()], ["w"])

    def test_allow_rotation_stays_greyed_after_a_drift_run(self) -> None:
        """Whole pixels: no rotation, scale or skew. The end of a run gave
        all three back."""
        panel = self.window.processing
        panel.radio_registration.setChecked(True)
        allowed = (panel.chk_allow_rotation, panel.chk_allow_scale, panel.chk_allow_skew)
        for whole in (True, False):
            panel.chk_whole_pixels.setChecked(whole)
            self.assertEqual({box.isEnabled() for box in allowed}, {not whole})
            panel.set_alignment_running(True)
            self.assertEqual({box.isEnabled() for box in allowed}, {False})
            self.window._sync_processing_target()  # as at the end of a run
            panel.set_alignment_running(False)
            self.assertEqual({box.isEnabled() for box in allowed}, {not whole})


class DialogsAndMemoryTests(MainWindowTestCase):
    """What is closed and removed is gone from memory."""

    def _left(self) -> list[str]:
        """The dialogs that are still there once the event loop is back."""
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        return [
            type(child).__name__
            for child in self.window.findChildren(QDialog)
            if isinstance(child, self.KINDS)
        ]

    KINDS = (
        SharpenDialog, KConversionDialog, ImageCalculationDialog, DomainPolarDialog,
        CombineComplexDialog, *WAVE_DIALOGS.values(),
    )

    def test_dialogs_that_hold_data_are_deleted(self) -> None:
        """Hidden children of the main window, they kept their stacks, or the
        whole experiment, until athina quit, also after Cancel."""
        window = self.window
        ids = [
            window.add_stack_to_experiment(ImageStack(np.ones((2, 6, 5)), name=name))
            for name in ("a", "b")
        ]
        window.display_experiment_item(ids[0])
        window.workspace.select_datasets(ids)
        shown = []

        def cancelled(dialog):
            self.assertEqual(self._left(), [type(dialog).__name__])
            shown.append(type(dialog))
            return QDialog.DialogCode.Rejected

        with patch.object(QDialog, "exec", cancelled):
            window.second_derivative_active_image()
            window.convert_angles_to_k()
            window.calculate_selected_image_expression()
            window.make_domain_polar_plot()
            window.combine_selected_as_complex(ids)
            for key in WAVE_DIALOGS:
                window.open_waves_dialog(key)
        self.assertEqual(set(shown), set(self.KINDS))
        self.assertEqual(self._left(), [])

    def test_a_dialog_is_read_and_run_again_before_it_goes(self) -> None:
        """Convert angles to k comes back after an error, as it was left."""
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((2, 6, 5)), name="a"))
        self.window.display_experiment_item(item_id)
        answers = [QDialog.DialogCode.Accepted, QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected]
        seen = []

        def answer(dialog):
            seen.append(dialog)
            self.app.processEvents()
            return answers[len(seen) - 1]

        with (
            patch.object(KConversionDialog, "exec", answer),
            patch("pyathina.app_band_tools.convert", side_effect=ValueError("no")) as convert,
            patch("pyathina.app_band_tools.QMessageBox.warning"),
        ):
            self.window.convert_angles_to_k()
        self.assertEqual(len(seen), 3)
        self.assertEqual(len(set(map(id, seen))), 1)
        self.assertEqual(convert.call_count, 2)
        self.assertEqual(self._left(), [])

    def _all_dialogs(self) -> list[QDialog]:
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        return self.window.findChildren(QDialog)

    def test_a_dialog_is_gone_once_it_has_closed(self) -> None:
        window = self.window
        angles = window.add_stack_to_experiment(ImageStack(np.random.rand(4, 8, 8), name="angles"))
        window.workspace.select_datasets([angles])
        window.display_experiment_item(angles)
        seen = []

        def cancelled(dialog):
            seen.append(type(dialog).__name__)
            return 0

        with patch.object(QDialog, "exec", cancelled), patch.object(QMessageBox, "exec", cancelled):
            for name, opened in (
                ("ChangeScalingDialog", lambda: window.open_change_scaling([angles])),
                ("DomainSegmentationDialog", window.segment_active_domains),
                ("XMLDFitDialog", window.fit_selected_xmld_map),
                ("DatasetImageExportDialog", window.export_image_dialog),
                ("ShortcutEditorDialog", window.show_shortcut_editor),
                ("BinningDialog", window.bin_active_image),
                ("ImageFilterDialog", window.filter_active_image),
                ("HDF5ImportProfileDialog", window.set_hdf_import_profile_dialog),
                ("QMessageBox", lambda: window._confirm_removal("Remove", "Remove it?", "")),
            ):
                with self.subTest(name):
                    seen.clear()
                    before = self._all_dialogs()
                    opened()
                    self.assertEqual(seen, [name])
                    self.assertEqual(self._all_dialogs(), before)

    def test_the_progress_window_of_an_xmld_fit_is_gone_after_it(self) -> None:
        window, before = self.window, self._all_dialogs()
        window._xmld_fit_progress = QProgressDialog("Fitting", "Abort", 0, 4, window)
        window._xmld_fit_progress.canceled.connect(window.abort_xmld_fit)
        window._cleanup_xmld_fit()
        self.assertEqual(self._all_dialogs(), before)

    def test_a_dialog_that_went_with_its_window_is_no_error(self) -> None:
        parent = QWidget()
        dialog = QDialog(parent)

        def closed_with_its_window(_dialog):
            sip.delete(parent)
            return 0

        with patch.object(QDialog, "exec", closed_with_its_window):
            self.assertFalse(run_dialog(dialog))

    def test_a_closed_and_removed_image_is_not_kept_by_spaces(self) -> None:
        item_id, display = self._marquee_test_display("w")
        self.window._spaces_last_window = display
        item = self.window.experiment.get(item_id)
        data = weakref.ref(item.full_stack.data)
        display.close()
        self.window._remove_items_now([item])
        del item, display

        def gone() -> bool:
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
            gc.collect()
            return data() is None

        self.assertTrue(self._wait_until(gone))
        self.window._refresh_spaces_panel()
        self.assertEqual(self.window.spaces_panel.lbl_window.text(), "Top window: none")


class MetadataWindowTests(MainWindowTestCase):
    """An open metadata window is of the dataset as it is now."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id, _display = self._marquee_test_display("w")
        self.window.show_item_metadata(self.item_id)
        self.dialog = self.window.metadata_windows[self.item_id]

    def _console(self, line: str) -> None:
        self.window._console_window().run_igor_command(line)
        self.app.processEvents()

    def test_the_metadata_follow_the_dataset(self) -> None:
        """They stayed those of when the window was opened, also when Show
        metadata was asked for again."""
        view = self.dialog.metadata_view
        axis = view.tree.findItems("coordinates", Qt.MatchFlag.MatchExactly)[0]
        axis.setExpanded(False)
        self.window._refresh_browser()  # nothing changed: as the user left it
        self.assertFalse(
            view.tree.findItems("coordinates", Qt.MatchFlag.MatchExactly)[0].isExpanded()
        )
        self._console('SetScale/P x, 0, 0.5, "nm", w')
        x = view._metadata["coordinates"]["x"]
        self.assertAlmostEqual(float(x["stop"]), 4.5)
        self.assertEqual(x["attrs"]["units"], "nm")
        self.window.flip_active_stack()
        self.assertIn("flip", str(view._metadata["attrs"]).lower())
        # And when it is asked for again.
        item = self.window.experiment.get(self.item_id)
        item.full_stack.data_array.attrs["operator"] = "somebody"
        self.window.show_item_metadata(self.item_id)
        self.assertIs(self.window.metadata_windows[self.item_id], self.dialog)
        self.assertEqual(view._metadata["attrs"]["operator"], "somebody")

    def test_a_note_written_elsewhere(self) -> None:
        """It replaces the text shown, but never one that is being typed."""
        editor = self.dialog.note_edit
        self._console('Note w, "from the console"')
        self.assertEqual(editor.toPlainText(), "from the console")
        self.assertIsNone(self.dialog.typed_note())

        editor.setPlainText("typed here")
        cursor = editor.textCursor()
        cursor.setPosition(5)
        editor.setTextCursor(cursor)
        self._console("w = w * 2")
        self.assertEqual(editor.toPlainText(), "typed here")
        self.assertEqual(editor.textCursor().position(), 5)
        self._console('Note/K w, "newer"')
        self.assertEqual(editor.toPlainText(), "typed here")
        self.assertEqual(self.dialog.typed_note(), "typed here")
        # Save note asks before it replaces the newer note.
        with patch(
            "pyathina.app_notes.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as asked:
            self.dialog.btn_save_note.click()
        self.assertEqual(asked.call_count, 1)
        self.assertEqual(stored_note(self.window.experiment.get(self.item_id)), "newer")
        with patch(
            "pyathina.app_notes.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            self.dialog.btn_save_note.click()
        self.assertEqual(stored_note(self.window.experiment.get(self.item_id)), "typed here")
        self.assertIsNone(self.dialog.typed_note())


class KeptProfilesTests(MainWindowTestCase):
    """Open and saved profiles, and what of them the experiment keeps."""

    def _image_with_line(self):
        item_id, display = self._marquee_test_display("w")
        display.viewer._set_line_roi_points(QPointF(0.0, 8.0), QPointF(9.0, 8.0))
        display.viewer.set_line_profile_defined(True)
        return item_id, display

    def test_a_click_on_the_image_is_nothing_to_save(self) -> None:
        """Its Z-profile was measured anew: with a new time, and without the
        zoom of its graph."""
        item_id, display = self._marquee_test_display("w")
        other_id, other = self._marquee_test_display("other")
        self.window._set_active_window(item_id, display)
        display.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 2.0, 2.0))
        self.window.plot_z_profile()
        z_profile = self.window.z_profile_window
        z_profile.plot_widget.setYRange(100.0, 150.0, padding=0)
        self.window._mark_experiment_clean()
        self.assertFalse(self.window._experiment_has_unsaved_changes())

        self.window._active_stack_display_window = None
        self.window._set_active_window(item_id, display)
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        np.testing.assert_allclose(
            z_profile.plot_widget.getViewBox().viewRange()[1], [100.0, 150.0]
        )
        # What did change counts: another area, layer, place of a window.
        display.viewer.roi.setPos((2.0, 1.0))
        np.testing.assert_allclose(z_profile._y, [23.0, 123.0, 223.0])
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.window._mark_experiment_clean()
        display.slider.setValue(1)
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.window._mark_experiment_clean()
        z_profile._analysis_metadata["created_utc"] = "later"
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        z_profile.resize(z_profile.width() + 40, z_profile.height())
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_a_z_profile_says_mean_or_sum_after_open(self) -> None:
        item_id, display = self._marquee_test_display("w")
        display.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 2.0, 2.0))
        statistic = self.window.processing.cmb_zprofile_stat
        statistic.setCurrentIndex(statistic.findData("sum"))
        self.window.plot_z_profile()
        said = self.window.z_profile_window.info_label.text()
        self.assertIn("summed intensity", said)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sum.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        self.assertEqual(self.window.z_profile_window.info_label.text(), said)

    def test_the_backup_of_a_saved_profile_has_no_mark(self) -> None:
        """Its copy lay over the mark of the profile, and stayed there when
        that was hidden."""
        item_id, display = self._image_with_line()
        self.window.plot_line_slice(source_display=display)
        self.window.save_plane_profile()
        saved = self.window.experiment.items()[-1]
        backup = self.window.experiment.create_backup(saved.item_id)
        self.window._refresh_saved_profiles_for_source(item_id)

        def marks() -> list[tuple[str, bool]]:
            return [
                (self.window.experiment.get(record["source"]).name, bool(record["hidden"]))
                for record in display.viewer.drawing_layer.records()
                if record["kind"] == "profile"
            ]

        self.assertEqual(marks(), [(saved.name, False)])
        self.window.set_analysis_geometry_visible(saved.item_id, False)
        self.assertEqual(marks(), [(saved.name, True)])
        self.assertEqual(self.window._saved_analyses_for_source(item_id), [saved])
        # On image in a window of the backup says why nothing comes.
        self.window.set_analysis_geometry_visible(backup.item_id, True)
        self.assertEqual(marks(), [(saved.name, True)])
        self.assertIn(f"{backup.name} is a backup", self.window.statusBar().currentMessage())

    def test_profiles_come_back_on_the_window_they_were_measured_in(self) -> None:
        """The second window of an image: only the Z-profile did."""
        item_id, first = self._image_with_line()
        first.viewer.clear_line_profile_roi()
        second = self.window.display_experiment_item(item_id)
        second.viewer._set_line_roi_points(QPointF(0.0, 8.0), QPointF(9.0, 8.0))
        second.viewer.set_line_profile_defined(True)
        first.slider.setValue(1)
        second.slider.setValue(2)
        self.window.plot_line_profile(source_display=second)
        self.window.plot_line_slice(source_display=second)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two windows.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
            self.app.processEvents()
        first = self.window.stack_display_windows[item_id]
        (second,) = self.window.additional_stack_display_windows.values()
        line, plane = self.window.line_profile_window, self.window.line_slice_window
        self.assertFalse(first.viewer.has_line_profile_roi())
        self.assertTrue(second.viewer.has_line_profile_roi())
        self.assertIs(self.window._display_for_profile_window(line), second)
        self.assertIs(self.window._display_for_profile_window(plane), second)
        np.testing.assert_allclose(line._y, np.arange(280.0, 290.0))
        first.slider.setValue(0)
        np.testing.assert_allclose(line._y, np.arange(280.0, 290.0))
        second.slider.setValue(1)
        np.testing.assert_allclose(line._y, np.arange(180.0, 190.0))

        # An older experiment does not say it: the first window, as before.
        states = self.window._live_profile_layout_state()
        second.viewer.clear_line_profile_roi()
        for state in states.values():
            del state["source_display_id"]
        self.window._restore_live_profile_layouts(states)
        self.assertTrue(first.viewer.has_line_profile_roi())
        self.assertFalse(second.viewer.has_line_profile_roi())
        self.assertIs(self.window._display_for_profile_window(line), first)

    def test_z_and_plane_profile_follow_show_as(self) -> None:
        """They stayed those of the part shown before, beside the line
        profile, which is of the new one at once."""
        # Layer k is (k + 1) exp(i (k + 1) / 10) everywhere.
        layers = np.arange(1.0, 4.0)
        data = (layers * np.exp(0.1j * layers))[:, None, None] * np.ones((3, 10, 10))
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="c"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer.set_rectangle_roi(QRectF(1.0, 1.0, 2.0, 2.0))
        self.window.plot_z_profile()
        display.viewer._set_line_roi_points(QPointF(0.0, 8.0), QPointF(9.0, 8.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        z_profile, plane = self.window.z_profile_window, self.window.line_slice_window
        display.slider.setValue(1)
        for show, expected, name in (
            (lambda: None, layers, "c_magnitude"),
            (lambda: display.cmb_show_as.view_chosen.emit("phase"), 0.1 * layers, "c_phase"),
            (lambda: display.set_phase_degrees(True), np.degrees(0.1 * layers), "c_phase_deg"),
            (lambda: display.cmb_show_as.view_chosen.emit("real"), data[:, 0, 0].real, "c_real"),
        ):
            show()
            self.app.processEvents()
            np.testing.assert_allclose(z_profile._y, expected)
            np.testing.assert_allclose(plane._slice_image, expected[:, None] * np.ones((1, 10)))
            self.assertEqual({z_profile._stack_name, plane._stack_name}, {name})
        self.assertEqual(z_profile._current_frame_index, 1)
        self.assertAlmostEqual(plane.current_index_line.value(), display.stack.z_value(1))


class SpacesTests(MainWindowTestCase):
    """Profile windows in Spaces: athina has one window for each kind of live
    profile and uses it again for the next image."""

    def _click(self, name: str) -> None:
        names = [space["name"] for space in self.window._workplace_spaces_state()["spaces"]]
        self.window.spaces_panel.row_clicked.emit(
            names.index(name), Qt.KeyboardModifier.NoModifier
        )
        self.app.processEvents()

    def _new_space(self, name: str) -> None:
        with patch("pyathina.app_spaces.QInputDialog.getText", return_value=(name, True)):
            self.window.create_workplace_space()
        self.app.processEvents()

    def _line_profile(self, name: str):
        _item_id, display = self._marquee_test_display(name)
        display.viewer._set_line_roi_points(QPointF(0.0, 8.0), QPointF(9.0, 8.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        self.app.processEvents()
        return display, self.window.line_profile_window

    def test_a_profile_hidden_by_a_space_is_of_the_present_data_when_shown(self) -> None:
        self.window.show_workplace_spaces()
        _display, line = self._line_profile("w")
        self._new_space("Second")
        self.assertFalse(line.isVisible())
        self.window._console_window().run_igor_command("w = w * 2")
        self.app.processEvents()
        self.assertFalse(line.isVisible())
        self._click("Main")
        self.assertTrue(line.isVisible())
        np.testing.assert_allclose(line._y, 2.0 * np.arange(80.0, 90.0))

    def test_a_line_moved_and_hidden_meanwhile_is_the_profiles_when_shown(self) -> None:
        """The image is opened again in another space, its line moved there
        and hidden by a circle; the profile is still in the first space."""
        self.window.show_workplace_spaces()
        display, line = self._line_profile("w")
        self._new_space("Second")
        display.show()
        self.app.processEvents()
        self.assertEqual((display.isVisible(), line.isVisible()), (True, False))
        display.viewer._set_line_roi_points(QPointF(0.0, 5.0), QPointF(9.0, 5.0))
        self.window.start_active_drawing("circle")
        self.assertFalse(display.viewer.has_line_profile_roi())
        self._click("Main")
        self.assertTrue(line.isVisible())
        np.testing.assert_allclose(line._y, np.arange(50.0, 60.0))

    def test_a_live_profile_moves_to_the_space_it_is_opened_in(self) -> None:
        """It stayed with the space of the image before: there it stood
        beside the wrong image, and here the next one was without it."""
        self.window.show_workplace_spaces()
        first, line = self._line_profile("one")
        self._new_space("Second")
        with patch.object(self.window, "notify") as said:
            second, line = self._line_profile("two")
        self.assertIn(
            "Moved Line profile from space “Main” to “Second”.",
            [call.args[0] for call in said.call_args_list],
        )
        self.assertTrue(line.isVisible())
        self._click("Main")
        self.assertEqual((first.isVisible(), second.isVisible(), line.isVisible()), (True, False, False))
        self._click("Second")
        self.assertEqual((first.isVisible(), second.isVisible(), line.isVisible()), (False, True, True))
        self.assertEqual(line._stack_name, "two")
        # A view that shows everything opens nothing: all keep their space.
        self.window.set_workplace_space_mode("all")
        self.app.processEvents()
        self.assertTrue(first.isVisible())
        self._click("Second")
        self.assertEqual((first.isVisible(), second.isVisible(), line.isVisible()), (False, True, True))

    def test_a_live_profile_closed_before_joins_the_space_it_is_opened_in(self) -> None:
        self.window.show_workplace_spaces()
        first, line = self._line_profile("one")
        line.close()
        self._new_space("Second")
        second, line = self._line_profile("two")
        self._click("Main")
        self.assertEqual((first.isVisible(), second.isVisible(), line.isVisible()), (True, False, False))
        self._click("Second")
        self.assertEqual((first.isVisible(), second.isVisible(), line.isVisible()), (False, True, True))
        # Closed and opened again in the same space, it stays there.
        line.close()
        self.window.plot_line_profile(source_display=second)
        self.app.processEvents()
        assignments = self.window._workplace_spaces_state()["assignments"]
        self.assertEqual(assignments["live_profile:line"], "Second")

    def test_the_panel_knows_the_top_window_and_the_orphans_that_are_left(self) -> None:
        """Closed or renamed, the window kept its line, and its place in the
        count of the orphans, until something else changed."""
        self.window.show_workplace_spaces()
        self.window.spaces_panel.btn_orphans.click()
        _first, _display = self._marquee_test_display("first")
        item_id, display = self._marquee_test_display("second")
        self.app.processEvents()
        self.window._spaces_last_window = display
        self.window._refresh_spaces_panel()
        panel = self.window.spaces_panel
        self.assertEqual(panel.lbl_window.text(), "Top window: second")
        self.assertIn("(2)", panel.btn_orphans.text())
        self.window.rename_experiment_item(item_id, "renamed")
        self.assertEqual(panel.lbl_window.text(), "Top window: renamed")
        display.close()
        self.app.processEvents()
        self.assertEqual(panel.lbl_window.text(), "Top window: none")
        self.assertIn("(1)", panel.btn_orphans.text())

    def test_the_active_image_stays_so_after_open_when_a_space_hides_it(self) -> None:
        """The last window that Open had shown for a moment took its place,
        and the experiment counted as changed."""
        self.window.show_workplace_spaces()
        first, display = self._marquee_test_display("first")
        other, _other = self._marquee_test_display("other")
        self.window._set_active_window(first, display)
        self._new_space("Second")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hidden.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
            late = self.window.stack_display_windows[other]
            self.assertFalse(late.isVisible())
            QApplication.sendEvent(late, QEvent(QEvent.Type.WindowActivate))
            self.app.processEvents()
        self.assertEqual(self.window.active_window_id, first)
        self.assertFalse(self.window._experiment_has_unsaved_changes())

    def test_windows_opened_among_the_orphans_are_there_after_open(self) -> None:
        self.window.show_workplace_spaces()
        hidden, _display = self._marquee_test_display("in Main")
        self.window.spaces_panel.btn_orphans.click()
        self.app.processEvents()
        item_id, display = self._marquee_test_display("orphan")
        self.assertTrue(display.isVisible())
        assignments = self.window._workplace_spaces_state()["assignments"]
        self.assertEqual(assignments.get(f"image:{hidden}"), "Main")
        self.assertIsNone(assignments.get(f"image:{item_id}"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "orphans.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
            self.app.processEvents()
        self.assertTrue(self.window.stack_display_windows[item_id].isVisible())
        self.assertFalse(self.window.stack_display_windows[hidden].isVisible())
