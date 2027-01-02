"""Tests of drift correction, through the main window."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QGroupBox, QLabel, QMessageBox, QRadioButton

from pyathina.app import MainWindow
from pyathina.app_alignment import (
    ALIGNMENT_EXPERIMENT_METADATA_KEY,
    ALIGNMENT_SETTINGS_KEY,
    SAVED_DRIFT_CORRECTIONS_METADATA_KEY,
)
from pyathina.chunks import extract_chunks, reduce_chunks
from pyathina.drift import DRIFT_NOT_KNOWN, corrected, saved_drift_in, shifted
from pyathina.experiment import Experiment
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LIST_OF_OPERATIONS_METADATA_KEY,
    average_stack,
    bin_stack,
    crop_stack_to_roi,
    insert_stack_data,
    resample_stack,
    rotate_axes,
    rotate_stack,
)
from pyathina.dataset_scaling import Scaling
from pyathina.models import ImageStack
from pyathina.preferences import Preferences
from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    align_stack_to_reference,
    apply_shift,
    apply_warp,
    drift_measured,
    round_to_whole_pixels,
    translation_transform_from_shift,
    whole_pixel_alignment,
    whole_pixel_shifts_from_transforms,
)
from pyathina.settings import app_settings
from pyathina.theme import widget_role
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class DriftCorrectionTests(MainWindowTestCase):
    """Drift correction: automatic alignment and its worker, manual drift,
    the global reference, saved drift corrections, and their settings."""

    def test_d_shortcut_opens_drift_options_panel(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="shortcut-drift")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.run_command("auto_drift")

        panel = self.window.individual_processing_windows.get("drift")
        self.assertIsNotNone(panel)
        self.assertTrue(panel.isVisible())
        self.assertFalse(self.window._alignment_running)

    def test_drift_method_is_called_registration(self) -> None:
        self.assertEqual(
            self.window.processing.radio_registration.text(),
            "Registration",
        )

    def _start_fake_alignment(self, item_id: str) -> None:
        item = self.window.experiment.get(item_id)
        self.window._alignment_running = True
        self.window._alignment_target_id = item_id
        self.window._alignment_source_stack = item.stack
        self.window._alignment_operation_details = {}
        self.window.processing.set_alignment_running(True)

    def _stop_fake_alignment(self) -> None:
        self.window._alignment_running = False
        self.window._alignment_source_stack = None

    def test_data_edit_commands_are_unavailable_for_the_drift_target(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(4, 8, 10), name="aligning")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.assertTrue(self.window._commands["rotate"].is_enabled())
        self._start_fake_alignment(item_id)

        self.assertFalse(self.window._commands["rotate"].is_enabled())
        self.assertFalse(self.window._commands["background"].is_enabled())
        self.assertTrue(self.window._commands["z_profile"].is_enabled())
        before = self.window.experiment.get(item_id).stack
        try:
            self.window.run_command("rotate")
            self.assertIs(self.window.experiment.get(item_id).stack, before)
        finally:
            self._stop_fake_alignment()

    def test_the_data_being_corrected_stay_as_they_are(self) -> None:
        """Changed meanwhile, they kept their drift: the result came beside them."""
        window, said = self.window, []
        stack = ImageStack(np.random.default_rng(5).random((3, 4, 8, 10)), name="aligning")
        item = window.experiment.get(window.add_stack_to_experiment(stack))
        window.display_experiment_item(item.item_id)
        window._set_active_window(item.item_id)
        commands = "centre_histogram", "chunks_swap", "chunks_remove"

        def on() -> list[bool]:
            window._refresh_subject_menus()
            return [window.subject_actions[name].isEnabled() for name in commands]

        self.assertEqual(on(), [True] * 3)
        before = item.full_stack
        self._start_fake_alignment(item.item_id)
        with patch(
            "pyathina.app_alignment.QMessageBox.information", lambda _parent, _title, text: said.append(text)
        ), patch(
            "pyathina.app_chunks.QInputDialog.getText", side_effect=AssertionError
        ):
            try:
                self.assertEqual(on(), [False] * 3)
                # (Change Scaling says it in its window.)
                refused = window.scale_datasets({item.item_id: Scaling({"x": (0.0, 1.0)})})
                window.processing.btn_swap_chunks.click()
                window.processing.btn_remove_chunks.click()
            finally:
                self._stop_fake_alignment()
        self.assertIn("Wait for the drift correction of aligning to finish", refused)
        self.assertEqual(len(said), 2)
        self.assertTrue(all(text.startswith("Wait for drift correction to finish") for text in said))
        self.assertIs(item.full_stack, before)
        self.assertEqual(on(), [True] * 3)

    def test_restore_from_backup_applies_where_there_is_a_backup(self) -> None:
        window, said = self.window, []
        first, second = (
            window.add_stack_to_experiment(ImageStack(np.arange(96.0).reshape(3, 4, 8), name=name)) for name in ("first", "second")
        )

        def applies() -> bool:
            """In the menu and by its key, which opens no box where it does not."""
            window._refresh_subject_menus()
            entry = window.subject_actions["restore_drift_backup"].isEnabled()
            self.assertEqual(entry, window._commands["restore_drift_backup"].is_enabled())
            if not entry:
                said.clear()
                window.run_command("restore_drift_backup")
                self.assertEqual(len(said), 1)
            return entry

        with patch.object(window, "notify", lambda text, *_: said.append(text)), patch(
            "pyathina.app_backups.QMessageBox.information", side_effect=AssertionError
        ), patch("pyathina.app_backups.QMessageBox.warning", side_effect=AssertionError):
            for item_id in (first, second):
                window.display_experiment_item(item_id)
            window._set_active_window(first)
            self.assertFalse(applies())
            self.assertIn("needs a backup", said[0])
            window.experiment.create_backup(first)  # as Undo() in the console: no panel hears of it
            self.assertTrue(applies())
            window._set_active_window(second)
            self.assertFalse(applies())
            window._set_active_window(first)
            with patch.multiple(window, _alignment_running=True, _alignment_target_id=second):
                self.assertTrue(applies())  # the drift correction is of the other one
            with patch.multiple(window, _alignment_running=True, _alignment_target_id=first):
                self.assertFalse(applies())
                self.assertIn("Wait for the drift correction", said[0])

    def test_drift_result_never_overwrites_a_dataset_changed_meanwhile(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(4, 8, 10), name="edited")
        )
        self.window.display_experiment_item(item_id)
        start = self.window.experiment.get(item_id).stack.data.copy()
        self._start_fake_alignment(item_id)
        # An edit that changes the shape arrives while drift is running.
        rotated = ImageStack(np.random.rand(8, 4, 10), name="edited")
        self.window.experiment.update_stack(item_id, rotated, update_name=False)

        with patch.object(QMessageBox, "information") as information:
            self.window._on_alignment_finished(
                start,
                np.zeros((4, 2)),
                np.tile(np.eye(3), (4, 1, 1)),
                ["translation"] * 4,
            )

        information.assert_called_once()
        self.assertFalse(self.window._alignment_running)
        self.assertEqual(
            self.window.experiment.get(item_id).stack.data.shape,
            (8, 4, 10),
        )
        drift = next(
            item
            for item in self.window.experiment.items()
            if item.name == "edited_drift"
        )
        np.testing.assert_allclose(drift.stack.data, start)

    def test_drift_reports_layers_that_could_not_be_aligned(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(3, 6, 6), name="partly")
        )
        data = self.window.experiment.get(item_id).stack.data.copy()

        def finished(models, **details):
            """The message and the record of a run with these models."""
            self._start_fake_alignment(item_id)
            self.window._alignment_operation_details = details
            with patch.object(self.window, "notify") as notify:
                self.window._on_alignment_finished(
                    data,
                    np.zeros((3, 2)),
                    np.tile(np.eye(3), (3, 1, 1)),
                    models,
                )
            history = self.window.experiment.get(item_id).stack.data_array.attrs[
                IMAGE_OPERATIONS_METADATA_KEY
            ]
            return notify.call_args.args[0], history[-1]

        message, record = finished(
            ["translation", "translation [identity fallback]", "translation"]
        )
        self.assertIn("1 layer(s) could not be aligned and were left unshifted: 1.", message)
        self.assertEqual(record["unaligned_layers"], [1])
        self.assertNotIn("layers_by_phase_correlation", record)
        # Frame to frame such a layer moves with the one measured before it.
        message, record = finished(
            ["translation cumulative", "euclidean cumulative", "translation [identity fallback] cumulative"],
            reference_mode="frame_to_frame_cumulative",
        )
        self.assertIn("1 layer(s) could not be aligned and were moved like their neighbour: 2.", message)
        self.assertEqual(record["unaligned_layers"], [2])
        # One that a registration left to phase correlation was moved, though
        # it was said to be "left unshifted": the user moved it again.
        for model in ("translation [fallback]", "translation [feature fallback]"):
            message, record = finished(["translation", "euclidean", model])
            self.assertIn("1 layer(s) could not be registered and were only shifted, by phase correlation: 2.", message)
            self.assertNotIn("unshifted", message)
            self.assertEqual((record["unaligned_layers"], record["layers_by_phase_correlation"]), ([], [2]))
        message, record = finished(["translation", "translation [uncertain]", "translation [uncertain] through layer 1"])
        self.assertIn("but the shift of 2 layer(s) is uncertain, it may be wrong by a pixel or more: 1, 2.", message)
        self.assertEqual((record["unaligned_layers"], record["uncertain_layers"]), ([], [1, 2]))
        self.assertEqual(finished(["translation", "euclidean", "affine"])[0], "Drift correction finished.")

    def test_drift_finish_always_clears_running_state(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(2, 4, 4), name="boom")
        )
        self._start_fake_alignment(item_id)
        with patch.object(
            self.window,
            "_apply_alignment_result",
            side_effect=RuntimeError("boom"),
        ), patch.object(QMessageBox, "critical") as critical:
            self.window._on_alignment_finished(None, None, None, [])
        critical.assert_called_once()
        self.assertFalse(self.window._alignment_running)

    def test_manual_drift_crosshair_starts_in_the_middle_of_the_view(self) -> None:
        # Zoomed in away from the image's middle, the crosshair was out of
        # sight, so the anchor could not be placed.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(2, 40, 60), name="zoomed")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        display.viewer.plot.vb.setRange(xRange=(40, 50), yRange=(5, 12), padding=0)
        self.app.processEvents()
        (x0, x1), (y0, y1) = display.viewer.plot.vb.viewRange()
        self.window.set_manual_drift_enabled(True)
        x, y = display.viewer.get_crosshair_position()
        self.assertTrue(display.viewer.vline.isVisible())
        self.assertAlmostEqual(x, 0.5 * (x0 + x1), places=6)
        self.assertAlmostEqual(y, 0.5 * (y0 + y1), places=6)
        self.assertTrue(x0 <= x <= x1 and y0 <= y <= y1)
        self.window.set_manual_drift_enabled(False)
        self.assertFalse(display.viewer.vline.isVisible())

    def _open_interactive_xmcd(self):
        first = self.window.experiment.get(self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(1, 8, 9), name="w36_LH_707.2_mag")
        ))
        second = self.window.experiment.get(self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(1, 8, 9), name="w35_LV_707.2_mag")
        ))
        with patch.object(self.window, "_select_xmcd_sources", return_value=(first, second)):
            self.window.open_interactive_xmcd()
        item_id, window = next(iter(self.window._interactive_xmcd_windows.items()))
        self.addCleanup(window.close)
        return item_id, window

    def test_manual_drift_does_not_start_in_interactive_xmcd(self) -> None:
        # The Drift panel's tools are off for an Interactive XMCD window: a
        # crosshair started there could not be removed.
        item_id, window = self._open_interactive_xmcd()
        self.window._set_active_window(item_id, window)
        with patch.object(self.window, "notify") as notify:
            self.window.show_manual_drift_panel()
        self.assertFalse(window.viewer.vline.isVisible())
        self.assertIn("arrow keys move w2", notify.call_args.args[0])
        self.assertNotIn(item_id, self.window._manual_drift_states)
        processing = self.window.processing
        self.assertFalse(processing.btn_manual_drift.isChecked())
        self.assertEqual(processing.lbl_manual_hint.text(), processing.PREVIEW_DRIFT_HINT)

    def test_a_crosshair_left_on_interactive_xmcd_goes_when_it_is_the_target(self) -> None:
        item_id, window = self._open_interactive_xmcd()
        # As 1.21.0 left it: manual drift on, its crosshair shown.
        self.window._manual_drift_state(item_id)["enabled"] = True
        window.viewer.show_crosshair(True)
        self.window._set_active_window(item_id, window)
        self.assertFalse(window.viewer.vline.isVisible())
        self.assertNotIn(item_id, self.window._manual_drift_states)
        # A dataset as the target again: the usual hint.
        other = self.window.add_stack_to_experiment(ImageStack(np.random.rand(2, 5, 5), name="plain"))
        self.window.display_experiment_item(other)
        self.window._set_active_window(other, self.window.stack_display_windows[other])
        self.assertEqual(self.window.processing.lbl_manual_hint.text(), self.window.processing.MANUAL_HINT)

    def test_align_crosshairs_stay_when_the_window_becomes_the_target(self) -> None:
        # Manual drift's clean-up runs when an iXMCD window becomes the
        # target; it must leave Align's own crosshairs.
        item_id, window = self._open_interactive_xmcd()
        window.btn_align.setChecked(True)
        self.window._set_active_window(item_id, window)
        with patch.object(self.window, "notify"):
            self.window.show_manual_drift_panel()  # refused, Align untouched
        self.assertTrue(window.aligning)
        self.assertTrue(window.viewer.vline.isVisible())
        self.assertTrue(window.sum_viewer.vline.isVisible())

    def test_saved_view_applies_to_interactive_xmcd(self) -> None:
        # S (Apply saved view) in an Interactive XMCD window: AttributeError
        # 'InteractiveXMCDWindow' object has no attribute 'apply_roi_view'.
        item_id, window = self._open_interactive_xmcd()
        source = next(item for item in self.window.experiment.items() if item.name == "w36_LH_707.2_mag")
        self.window.display_experiment_item(source.item_id)
        display = self.window.stack_display_windows[source.item_id]
        self.window._set_active_window(source.item_id, display)
        display.viewer.plot.vb.setRange(xRange=(2, 6), yRange=(1, 5), padding=0)
        self.app.processEvents()
        self.window.save_active_roi_view()
        saved = display.viewer.plot.vb.viewRange()
        self.window._set_active_window(item_id, window)
        self.window.run_command("apply_view")
        (x0, x1), (y0, y1) = window.viewer.plot.vb.viewRange()
        np.testing.assert_allclose([x0, x1, y0, y1], [*saved[0], *saved[1]], atol=1e-9)
        # Apply to every visible window takes it too.
        window.viewer.plot.vb.setRange(xRange=(0, 8), yRange=(0, 7), padding=0)
        window.show()
        self.app.processEvents()
        self.window.apply_saved_roi_view(visible_only=True)
        (x0, x1), (y0, y1) = window.viewer.plot.vb.viewRange()
        np.testing.assert_allclose([x0, x1, y0, y1], [*saved[0], *saved[1]], atol=1e-9)

    def test_manual_drift_tools_appear_only_while_manual_drift_is_on(self) -> None:
        processing = self.window.processing
        processing.btn_manual_drift.setEnabled(True)
        processing.set_manual_drift_state(enabled=False, anchor_set=False, linear_pending=False)
        self.assertTrue(processing.manual_tools.isHidden())
        self.assertFalse(processing.lbl_manual_hint.isHidden())
        processing.set_manual_drift_state(enabled=True, anchor_set=False, linear_pending=False)
        self.assertFalse(processing.manual_tools.isHidden())
        self.assertTrue(processing.lbl_manual_hint.isHidden())

    def test_transform_options_show_only_for_registration_methods(self) -> None:
        processing = self.window.processing
        processing.radio_feature_registration.setChecked(True)
        self.assertFalse(processing.chk_allow_rotation.isHidden())
        for radio in processing.findChildren(QRadioButton):
            if radio.text() == "Correlation":
                radio.setChecked(True)
        self.assertTrue(processing.chk_allow_rotation.isHidden())
        self.assertTrue(processing.chk_allow_skew.isHidden())

    def test_manual_drift_opens_the_panel_and_shows_the_crosshair(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="shortcut-manual-drift")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.run_command("manual_drift")

        panel = self.window.individual_processing_windows.get("drift")
        self.assertIsNotNone(panel)
        self.assertTrue(panel.isVisible())
        self.assertTrue(self.window.processing.btn_manual_drift.isChecked())
        self.assertTrue(display.viewer.crosshair_target.isVisible())

    def test_closing_manual_drift_panel_clears_overlays_and_keeps_corrections(self) -> None:
        data = np.zeros((2, 13, 15), dtype=np.float64)
        data[0, 4, 3] = 1.0
        data[1, 8, 7] = 1.0
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="manual-close"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.run_command("manual_drift")
        display.viewer.set_crosshair_position(3., 4.)
        self.window.set_manual_drift_anchor()
        self.window.save_global_drift_reference()
        reference = dict(self.window._global_drift_reference)
        display.set_frame(1)
        display.viewer.set_crosshair_position(7., 8.)
        self.window.drift_current_image_manually()
        corrected = self.window.experiment.get(item_id).stack.data.copy()
        self.assertEqual(np.unravel_index(np.argmax(corrected[1]), corrected[1].shape), (4, 3))
        self.window.set_click_to_drift(True)
        self.window.linear_manual_drift()
        self.assertTrue(display.viewer.anchor_marker.isVisible())
        self.assertTrue(display.viewer.global_reference_marker.isVisible())
        self.assertTrue(display.viewer.linear_reference_vline.isVisible())

        self.window.individual_processing_windows["drift"].close()

        self.assertFalse(self.window.processing.btn_manual_drift.isChecked())
        self.assertFalse(self.window.processing.chk_click_drift.isChecked())
        for overlay in (
            display.viewer.vline, display.viewer.hline, display.viewer.crosshair_target,
            display.viewer.anchor_marker, display.viewer.global_reference_marker,
            display.viewer.linear_reference_vline, display.viewer.linear_reference_hline,
        ):
            self.assertFalse(overlay.isVisible())
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, corrected)
        self.assertEqual(self.window._global_drift_reference, reference)
        display.set_frame(0)
        self.window._set_active_window(item_id)
        self.window._on_display_left_clicked(item_id, 6., 6.)
        self.assertEqual(display.current_index, 0)
        self.assertFalse(display.viewer.crosshair_target.isVisible())
        self.assertFalse(display.viewer.anchor_marker.isVisible())
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, corrected)
        self.window.run_command("manual_drift")
        self.assertTrue(display.viewer.crosshair_target.isVisible())
        self.assertFalse(display.viewer.anchor_marker.isVisible())

    def test_closing_operations_panel_stops_embedded_manual_drift(self) -> None:
        item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 6, 8))))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window._show_processing_window("drift")
        self.window.set_manual_drift_enabled(True)
        self.window.set_manual_drift_anchor()
        display = self.window.stack_display_windows[item_id]
        self.window.processing_window.close()
        self.assertFalse(self.window.processing.btn_manual_drift.isChecked())
        self.assertFalse(display.viewer.crosshair_target.isVisible())
        self.assertFalse(display.viewer.anchor_marker.isVisible())

    def test_closing_drift_panel_clears_inactive_images_too(self) -> None:
        displays = []
        for name in ("first", "second"):
            item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 6, 8)), name=name))
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id)
            self.window.run_command("manual_drift")
            self.window.set_manual_drift_anchor()
            displays.append((item_id, self.window.stack_display_windows[item_id]))
        self.window.processing_window.close()
        self.assertTrue(self.window.processing.btn_manual_drift.isChecked())
        self.window.individual_processing_windows["drift"].close()
        for item_id, display in displays:
            self.window._set_active_window(item_id)
            self.assertFalse(display.viewer.crosshair_target.isVisible())
            self.assertFalse(display.viewer.anchor_marker.isVisible())
            self.assertFalse(self.window._manual_drift_state(item_id)["enabled"])

    def test_fft_button_is_off_during_drift_correction(self) -> None:
        processing = self.window.processing
        processing.set_alignment_running(True)
        try:
            self.assertFalse(processing.btn_fft.isEnabled())
            self.assertFalse(processing.btn_rotate_image.isEnabled())
        finally:
            processing.set_alignment_running(False)

    def test_drift_use_roi_creates_and_removes_active_roi(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="drift-roi")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.assertFalse(display.viewer.has_roi())
        self.window.processing.chk_alignment_roi.setChecked(True)
        self.assertTrue(display.viewer.has_roi())
        self.assertTrue(self.window.processing.chk_profile_roi.isChecked())

        self.window.processing.chk_alignment_roi.setChecked(False)
        self.assertFalse(display.viewer.has_roi())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())

    def test_drift_use_roi_defaults_to_active_existing_roi(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="drift-roi-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 12, 14)), name="drift-roi-second")
        )
        self.window.display_experiment_item(first_id)
        first_display = self.window.stack_display_windows[first_id]
        first_display.viewer.set_roi(1.0, 2.0, 3.0, 4.0)
        first_display.viewer.show_roi(True)

        self.window._set_active_window(first_id)
        self.assertTrue(self.window.processing.chk_alignment_roi.isChecked())

        self.window.display_experiment_item(second_id)
        second_display = self.window.stack_display_windows[second_id]
        self.assertFalse(second_display.viewer.has_roi())
        self.window._set_active_window(second_id)
        self.assertFalse(self.window.processing.chk_alignment_roi.isChecked())
        self.assertFalse(second_display.viewer.has_roi())

    def test_drift_tab_splits_automatic_and_manual_sections(self) -> None:
        titles = {
            group.title()
            for group in self.window.processing.findChildren(QGroupBox)
        }
        self.assertIn("Automatic drift correction", titles)
        self.assertIn("Manual drift correction", titles)
        self.assertIn("Backup recovery", titles)
        self.assertIn("Stacks", titles)
        self.assertIn("Stack/image operations", titles)
        self.assertIn("Unpack", titles)
        self.assertIn("Dichroism Calculation", titles)
        self.assertIn("Stack sampling XMC(L)D", titles)
        self.assertIn("Domains", titles)
        self.assertEqual(
            self.window.processing.btn_interactive_xmcd.text(),
            "iXMC(L)D",
        )
        self.assertEqual(
            self.window.processing.btn_xmcd_combinations.text(),
            "Combinations",
        )
        self.assertEqual(
            self.window.processing.btn_image_calculation.text(),
            "Calculate",
        )
        self.assertEqual(
            self.window.processing.btn_interactive_image_calculation.text(),
            "Interactive",
        )
        self.assertEqual(
            self.window.processing.btn_domain_segmentation.text(),
            "Segment",
        )
        self.assertEqual(
            self.window.processing.btn_domain_polar_plot.text(),
            "Polar plot",
        )
        for button in (
            self.window.processing.btn_calculate_xmcd,
            self.window.processing.btn_interactive_xmcd,
            self.window.processing.btn_xmcd_combinations,
            self.window.processing.btn_toggle_comb_metadata,
            self.window.processing.btn_split_stack_xmcd,
            self.window.processing.btn_random_sample_xmcd,
            self.window.processing.btn_domain_segmentation,
            self.window.processing.btn_domain_polar_plot,
            self.window.processing.btn_fit_xmld,
            self.window.processing.btn_inspect_xmld,
        ):
            self.assertEqual(button.maximumHeight(), 32)
            self.assertGreater(button.maximumWidth(), 10000)
        self.assertEqual(
            self.window.processing.btn_restore.text(),
            "Restore from backup",
        )
        self.assertEqual(
            self.window.processing.btn_operations_restore.text(),
            "Restore from backup",
        )
        self.assertEqual(
            widget_role(self.window.processing.btn_average_delete_stack),
            "danger",
        )
        self.assertEqual(
            self.window.processing.btn_bin_image.text(),
            "Binning",
        )
        self.assertEqual(
            self.window.processing.btn_resample_image.text(),
            "Resampling",
        )
        self.assertEqual(widget_role(self.window.processing.chk_cumulative_alignment), "heading")
        self.assertEqual(
            self.window.processing.btn_linear_drift.text(),
            "Linear drift",
        )
        # Sub-pixel shifts unless Whole pixels is ticked.
        self.assertFalse(self.window.processing.chk_whole_pixels.isChecked())
        drift_page, _title = self.window.processing.tab_pages["drift"]
        drift_tab_index = self.window.processing.tabs.indexOf(drift_page)
        self.assertIn(
            "With Use ROI enabled",
            self.window.processing.tabs.tabToolTip(drift_tab_index),
        )
        self.assertIn(
            "Manual mode",
            self.window.processing.tabs.tabToolTip(drift_tab_index),
        )
        visible_help_texts = [
            label.text()
            for label in self.window.processing.findChildren(QLabel)
            if label.isVisible()
        ]
        self.assertFalse(
            any("With Use ROI enabled" in text for text in visible_help_texts)
        )
        self.assertFalse(
            any("Enable manual mode" in text for text in visible_help_texts)
        )
        self.assertLessEqual(
            self.window.processing.btn_align.maximumHeight(),
            32,
        )

    def test_alignment_defaults_to_correlation_for_new_experiment(self) -> None:
        settings = app_settings()
        settings.setValue(
            ALIGNMENT_SETTINGS_KEY,
            json.dumps(
                {
                    "method": "phase_correlation",
                    "reference_mode": "frame_to_frame_cumulative",
                    "upsample_factor": 17,
                    "workers": 2,
                    "auto_roi_count": 7,
                    "allow_rotation": True,
                    "allow_scale": True,
                    "allow_skew": True,
                    "save_metadata": False,
                    "manual_subpixel": False,
                    "global_drift_scope": "image",
                },
                sort_keys=True,
            ),
        )

        restored = MainWindow()
        restored._suppress_close_save_prompt = True
        try:
            self.assertTrue(restored.processing.radio_correlation.isChecked())
            self.assertFalse(
                restored.processing.chk_cumulative_alignment.isChecked()
            )
            self.assertNotEqual(restored.processing.spin_upsample.value(), 17)
        finally:
            dispose(restored)

    def test_alignment_options_are_restored_from_experiment(self) -> None:
        self.window.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = {
            "method": "phase_correlation",
            "reference_mode": "frame_to_frame_cumulative",
            "upsample_factor": 17,
            "workers": 2,
            "auto_roi_count": 7,
            "allow_rotation": True,
            "allow_scale": True,
            "allow_skew": True,
            "save_metadata": False,
            "manual_subpixel": False,
            "global_drift_scope": "image",
        }

        self.window._restore_alignment_settings(from_experiment=True)

        self.assertTrue(self.window.processing.radio_phase.isChecked())
        self.assertTrue(
            self.window.processing.chk_cumulative_alignment.isChecked()
        )
        self.assertEqual(self.window.processing.spin_upsample.value(), 17)
        self.assertEqual(self.window.processing.spin_workers.value(), 2)
        self.assertEqual(
            self.window.processing.spin_auto_roi_count.value(),
            7,
        )
        self.assertTrue(self.window.processing.chk_allow_rotation.isChecked())
        self.assertTrue(self.window.processing.chk_allow_scale.isChecked())
        self.assertTrue(self.window.processing.chk_allow_skew.isChecked())
        self.assertFalse(
            self.window.processing.chk_save_drift_metadata.isChecked()
        )
        # athina 1.26's unticked Subpixel correction is a ticked Whole pixels.
        self.assertTrue(self.window.processing.chk_whole_pixels.isChecked())
        self.assertEqual(self.window.processing.global_drift_scope(), "image")

    def test_alignment_options_are_saved_to_experiment_metadata(self) -> None:
        self.window.processing.radio_phase.setChecked(True)
        self.window.processing.spin_upsample.setValue(17)

        payload = self.window.experiment.metadata[
            ALIGNMENT_EXPERIMENT_METADATA_KEY
        ]

        self.assertEqual(payload["method"], "phase_correlation")
        self.assertEqual(payload["upsample_factor"], 17)

    def test_whole_pixels_rounds_manual_shifts(self) -> None:
        self.assertTrue(
            self.window.processing.manual_subpixel_enabled()
        )
        np.testing.assert_allclose(
            self.window._manual_shift_yx(
                reference_pixel=(2.0, 3.0),
                selected_pixel=(3.25, 4.5),
            ),
            (-1.5, -1.25),
        )

        self.window.processing.chk_whole_pixels.setChecked(True)
        self.assertFalse(
            self.window.processing.manual_subpixel_enabled()
        )
        np.testing.assert_allclose(
            self.window._manual_shift_yx(
                reference_pixel=(2.0, 3.0),
                selected_pixel=(3.25, 4.5),
            ),
            (-2.0, -1.0),
        )

    def test_manual_anchor_and_current_image_drift(self) -> None:
        data = np.zeros((2, 13, 15), dtype=np.float64)
        data[0, 4, 3] = 1.0
        data[1, 8, 7] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="manual")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.window.processing.btn_manual_drift.click()
        self.assertTrue(display.viewer.vline.isVisible())
        self.assertTrue(display.viewer.crosshair_target.isVisible())
        self.assertEqual(widget_role(self.window.processing.btn_manual_drift), "on")
        display.viewer.set_crosshair_position(3.0, 4.0)
        display.viewer.vline.setPos(4.0)
        self.assertEqual(display.viewer.crosshair_target.pos().x(), 4.0)
        self.assertEqual(display.viewer.crosshair_target.pos().y(), 4.0)
        display.viewer.crosshair_target.setPos(3.0, 4.0)
        self.assertEqual(display.viewer.vline.value(), 3.0)
        self.assertEqual(display.viewer.hline.value(), 4.0)
        self.assertEqual(
            display.viewer.vline.pen.color().name(),
            "#d32f2f",
        )
        self.assertGreater(display.viewer.vline.pen.widthF(), 1.0)
        self.window.processing.btn_set_manual_anchor.click()
        self.assertTrue(display.viewer.anchor_marker.isVisible())
        self.assertEqual(widget_role(self.window.processing.btn_set_manual_anchor), "on")

        display.set_frame(1)
        display.viewer.set_crosshair_position(7.0, 8.0)
        self.window.processing.btn_drift_image.click()

        item = self.window.experiment.get(item_id)
        moved_y, moved_x = np.unravel_index(
            np.argmax(item.stack.data[1]),
            item.stack.data[1].shape,
        )
        self.assertEqual((moved_x, moved_y), (3, 4))
        np.testing.assert_array_equal(item.stack.data[0], data[0])
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, data)
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "manual_drift_image")
        self.assertTrue(operation["subpixel_correction"])
        self.assertEqual(operation["shifts"][0]["layer"], 1)
        np.testing.assert_allclose(
            operation["shifts"][0]["shift_yx"],
            [-4.0, -4.0],
        )

    def test_manual_cascade_and_click_to_advance(self) -> None:
        data = np.zeros((4, 7, 9), dtype=np.float64)
        data[:, 3, 4] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="cascade")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_set_manual_anchor.click()

        display.set_frame(1)
        display.viewer.set_crosshair_position(4.0, 3.0)
        self.window.processing.btn_cascade_drift.click()
        item = self.window.experiment.get(item_id)
        self.assertEqual(int(np.argmax(item.stack.data[0])), 3 * 9 + 4)
        for layer in range(1, 4):
            self.assertEqual(
                int(np.argmax(item.stack.data[layer])),
                3 * 9 + 2,
            )

        self.window.processing.chk_click_drift.setChecked(True)
        display.set_frame(0)
        self.window._on_display_left_clicked(item_id, 4.0, 3.0)
        self.assertEqual(display.current_index, 1)
        self.assertEqual(
            int(np.argmax(item.stack.data[0])),
            3 * 9 + 2,
        )
        self.window.processing.chk_click_drift.setChecked(False)
        current = display.current_index
        self.window._on_display_left_clicked(item_id, 2.0, 3.0)
        self.assertEqual(display.current_index, current)

    def test_a_click_drifts_the_layer_of_the_window_clicked(self) -> None:
        # In a second window the layer the first one showed was moved
        # (2026-12-13).
        data = np.zeros((4, 7, 9), dtype=np.float64)
        for layer in range(4):
            data[layer, 3, 2 + layer] = 1.0  # the feature goes 1 px a layer
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="clicked"))
        first = self.window.display_experiment_item(item_id)
        second = self.window.display_experiment_item(item_id)
        first.set_frame(3)
        self.window._set_active_window(item_id, second)
        self.window.processing.btn_manual_drift.click()
        second.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_set_manual_anchor.click()
        self.window.processing.chk_click_drift.setChecked(True)
        second.set_frame(1)

        second.signals.left_clicked.emit(3.0, 3.0)

        moved = self.window.experiment.get(item_id).stack.data
        # Layer 1 goes 1 px to the left, onto the anchor; the others stay.
        self.assertEqual([int(np.argmax(layer[3])) for layer in moved], [2, 2, 4, 5])
        self.assertEqual((first.current_index, second.current_index), (3, 2))

    def test_manual_quick_click_moves_selected_spot_to_anchor(self) -> None:
        data = np.zeros((2, 13, 15), dtype=np.float64)
        data[0, 4, 3] = 1.0
        data[1, 8, 7] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="quick-click-anchor")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(3.0, 4.0)
        self.window.processing.btn_set_manual_anchor.click()
        self.window.processing.chk_click_drift.setChecked(True)

        display.set_frame(1)
        self.window._on_display_left_clicked(item_id, 7.0, 8.0)

        item = self.window.experiment.get(item_id)
        moved_y, moved_x = np.unravel_index(
            np.argmax(item.stack.data[1]),
            item.stack.data[1].shape,
        )
        self.assertEqual((moved_x, moved_y), (3, 4))
        self.assertEqual(
            display.viewer.get_crosshair_position(),
            (3.0, 4.0),
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "manual_click_drift")
        np.testing.assert_allclose(
            operation["shifts"][0]["shift_yx"],
            [-4.0, -4.0],
        )

    def test_linear_manual_drift_resets_button_after_correction(self) -> None:
        data = np.zeros((3, 7, 9), dtype=np.float64)
        data[0, 3, 2] = 1.0
        data[1, 3, 3] = 1.0
        data[2, 3, 4] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="linear-manual")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(2.0, 3.0)

        self.window.processing.btn_linear_drift.click()
        self.assertEqual(
            self.window.processing.btn_linear_drift.text(),
            "Set final",
        )
        self.assertEqual(
            self.window.processing.btn_linear_drift.toolTip(),
            "Set the final position/layer",
        )
        self.assertTrue(
            display.viewer.linear_reference_vline.isVisible()
        )

        display.set_frame(2)
        display.viewer.set_crosshair_position(4.0, 3.0)
        self.window.processing.btn_linear_drift.click()

        item = self.window.experiment.get(item_id)
        for layer in range(3):
            self.assertEqual(
                int(np.argmax(item.stack.data[layer])),
                3 * 9 + 2,
            )
        self.assertEqual(
            self.window.processing.btn_linear_drift.text(),
            "Linear drift",
        )
        self.assertFalse(
            display.viewer.linear_reference_vline.isVisible()
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "linear_drift_correction",
        )

    def test_global_reference_drifts_another_whole_stack(self) -> None:
        reference_data = np.zeros((1, 7, 9), dtype=np.float64)
        reference_data[0, 3, 2] = 1.0
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(reference_data, name="global-reference")
        )
        self.window.display_experiment_item(reference_id)
        reference_display = self.window.stack_display_windows[reference_id]
        self.window._set_active_window(reference_id)
        self.window.processing.btn_manual_drift.click()
        reference_display.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_save_global_reference.click()

        self.assertTrue(
            reference_display.viewer.global_reference_marker.isVisible()
        )
        self.assertTrue(
            self.window.processing.btn_show_global_reference.isChecked()
        )

        target_data = np.zeros((2, 7, 9), dtype=np.float64)
        target_data[:, 3, 5] = 1.0
        target_id = self.window.add_stack_to_experiment(
            ImageStack(target_data, name="global-target")
        )
        self.window.display_experiment_item(target_id)
        target_display = self.window.stack_display_windows[target_id]
        self.window._set_active_window(target_id)
        self.window.processing.btn_manual_drift.click()
        target_display.viewer.set_crosshair_position(5.0, 3.0)
        self.assertEqual(
            self.window.processing.global_drift_scope(),
            "stack",
        )
        self.window.processing.btn_global_reference_drift.click()

        item = self.window.experiment.get(target_id)
        for layer in range(2):
            self.assertEqual(
                int(np.argmax(item.stack.data[layer])),
                3 * 9 + 2,
            )
        self.assertIsNotNone(self.window.experiment.backup_for(target_id))
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "global_reference_drift")
        self.assertEqual(operation["scope"], "whole stack")
        self.assertEqual(
            operation["global_reference"]["source_name"],
            "global-reference",
        )

    def test_global_reference_can_drift_only_current_image(self) -> None:
        data = np.zeros((2, 7, 9), dtype=np.float64)
        data[:, 3, 5] = 1.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="global-current-image")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.processing.btn_manual_drift.click()
        display.viewer.set_crosshair_position(2.0, 3.0)
        self.window.processing.btn_save_global_reference.click()

        display.set_frame(1)
        display.viewer.set_crosshair_position(5.0, 3.0)
        scope_index = self.window.processing.cmb_global_drift_scope.findData(
            "image"
        )
        self.window.processing.cmb_global_drift_scope.setCurrentIndex(
            scope_index
        )
        self.window.processing.btn_global_reference_drift.click()

        item = self.window.experiment.get(item_id)
        self.assertEqual(int(np.argmax(item.stack.data[0])), 3 * 9 + 5)
        self.assertEqual(int(np.argmax(item.stack.data[1])), 3 * 9 + 2)
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["scope"], "current image")
        self.assertEqual(operation["shifts"][0]["layer"], 1)

    def test_drift_correction_creates_backup_and_enables_restore(self) -> None:
        original = np.arange(
            2 * 12 * 14,
            dtype=np.float64,
        ).reshape(2, 12, 14)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="drift")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.assertFalse(self.window.processing.btn_restore.isEnabled())

        fake_worker = MagicMock()
        fake_thread = MagicMock()
        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ),
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment()

        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.name, "drift_undo")
        np.testing.assert_array_equal(backup.stack.data, original)
        self.assertTrue(self.window._alignment_running)
        self.assertFalse(self.window.processing.btn_restore.isEnabled())
        fake_thread.start.assert_called_once()

        aligned = original + 100.0
        self.window._on_alignment_finished(
            aligned,
            np.zeros((2, 2), dtype=np.float64),
            np.repeat(np.eye(3)[np.newaxis, ...], 2, axis=0),
            ["translation", "translation"],
        )

        source = self.window.experiment.get(item_id)
        np.testing.assert_array_equal(source.stack.data, aligned)
        self.assertEqual(source.name, "drift")
        self.assertEqual(
            source.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["align_stack_to_reference"],
        )
        self.assertEqual(source.kind, "processed")
        saved_corrections = source.stack.data_array.attrs[
            SAVED_DRIFT_CORRECTIONS_METADATA_KEY
        ]
        self.assertEqual(saved_corrections["reference_index"], 0)
        self.assertEqual(
            saved_corrections["reference_mode"],
            "global_reference",
        )
        self.assertEqual(saved_corrections["source_shape"], [2, 12, 14])
        self.assertEqual(
            saved_corrections["models"],
            ["translation", "translation"],
        )
        self.assertEqual(len(saved_corrections["transforms"]), 2)
        self.assertEqual(len(saved_corrections["shifts_yx"]), 2)
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "danger")

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.restore_original_stack()
        question.assert_not_called()

        np.testing.assert_array_equal(source.stack.data, original)
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertFalse(self.window.processing.btn_restore.isEnabled())
        self.assertEqual(widget_role(self.window.processing.btn_restore), "neutral")
        self.window._cleanup_alignment_thread()

    def test_feature_cumulative_alignment_options_reach_worker(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 12, 14)), name="feature-cumulative")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.processing.radio_feature_registration.setChecked(True)
        self.window.processing.chk_cumulative_alignment.setChecked(True)
        self.window.processing.chk_allow_rotation.setChecked(True)
        self.window.processing.chk_allow_scale.setChecked(True)

        fake_worker = MagicMock()
        fake_thread = MagicMock()
        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ) as worker_factory,
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment()

        _args, kwargs = worker_factory.call_args
        self.assertEqual(kwargs["method"], "feature_registration")
        self.assertEqual(
            kwargs["reference_mode"],
            "frame_to_frame_cumulative",
        )
        self.assertTrue(kwargs["allow_rotation"])
        self.assertTrue(kwargs["allow_scale"])
        self.assertEqual(
            self.window._alignment_operation_details["method"],
            "feature_registration",
        )
        self.assertEqual(
            self.window._alignment_operation_details["reference_mode"],
            "frame_to_frame_cumulative",
        )
        self.window._alignment_running = False
        self.window._alignment_thread = None
        self.window._alignment_worker = None

    def test_the_history_names_the_interpolation_used(self) -> None:
        # Registrations interpolate linearly, whatever Preferences says.
        self.addCleanup(Preferences().save, self.window.settings)
        Preferences(interpolation="cubic").save(self.window.settings)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.rand(2, 32, 32), name="cubic")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        processing = self.window.processing
        for button, order in (
            (processing.radio_correlation, 3),
            (processing.radio_phase, 3),
            (processing.radio_registration, 1),
            (processing.radio_feature_registration, 1),
        ):
            button.setChecked(True)
            with (
                patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()),
                patch("pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()),
            ):
                self.window.run_alignment()
            self._stop_fake_alignment()
            self.assertEqual(self.window._alignment_operation_details["interpolation_order"], order)

    def test_auto_drift_selects_roi_and_reaches_worker(self) -> None:
        reference = np.zeros((96, 112), dtype=np.float32)
        reference[28:36, 44:52] = 1.0
        reference[40:48, 66:82] = 0.8
        reference[58:72, 54:64] = 0.65
        stack = np.stack([reference, reference.copy()])
        item_id = self.window.add_stack_to_experiment(
            ImageStack(stack, name="auto-drift")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        fake_worker = MagicMock()
        fake_thread = MagicMock()
        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ) as worker_factory,
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.processing.radio_registration.setChecked(True)
            self.window.run_alignment(auto_roi=True)

        started = self.window.statusBar().currentMessage()
        _args, kwargs = worker_factory.call_args
        self.assertIsNotNone(kwargs["roi"])
        self.assertEqual(len(kwargs["roi"]), 4)
        self.assertIsNotNone(kwargs["rois"])
        self.assertGreaterEqual(len(kwargs["rois"]), 2)
        self.assertEqual(kwargs["method"], "correlation")
        self.assertTrue(self.window.processing.chk_alignment_roi.isChecked())
        self.assertTrue(
            self.window._alignment_operation_details["auto_roi"]
        )
        self.assertGreaterEqual(
            len(self.window._alignment_operation_details["rois_pixel"]),
            2,
        )
        self.assertEqual(
            self.window._alignment_operation_details["auto_roi_details"][
                "method"
            ],
            "auto_feature_roi_v1",
        )
        fake_thread.start.assert_called_once()
        self.window._alignment_running = False
        self.window._alignment_thread = None
        self.window._alignment_worker = None
        note = "Auto drift only shifts the layers: Correlation is used, not Registration."
        self.assertIn(note, started)
        self.window._finish_alignment_feedback([], [])
        self.assertIn(note, self.window.statusBar().currentMessage())

    def test_drift_metadata_can_be_disabled(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 5)), name="no-saved-drift")
        )
        self.window.display_experiment_item(item_id)
        self.window._alignment_target_id = item_id
        self.window._alignment_running = True
        self.window._alignment_operation_details = {
            "method": "phase_correlation",
            "reference_index": 0,
        }
        self.window.processing.chk_save_drift_metadata.setChecked(False)

        self.window._on_alignment_finished(
            np.ones((2, 4, 5)),
            np.zeros((2, 2)),
            np.repeat(np.eye(3)[None, :, :], 2, axis=0),
            ["translation", "translation"],
        )

        attrs = self.window.experiment.get(item_id).stack.data_array.attrs
        self.assertNotIn(SAVED_DRIFT_CORRECTIONS_METADATA_KEY, attrs)
        self.assertNotIn("alignment_transforms", attrs)

    @staticmethod
    def _drifting_stack(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Three layers of one spotty image, moved by known (dy, dx)."""
        from scipy.ndimage import gaussian_filter, shift as nd_shift

        image = np.zeros((48, 56))
        for y, x in ((10, 12), (14, 40), (30, 20), (36, 44), (24, 30)):
            image[y - 2 : y + 3, x - 2 : x + 3] = 1.0
        image = gaussian_filter(image, 1.0) * scale + 0.1
        moved = np.array([(0.0, 0.0), (2.0, -3.0), (-3.0, 4.0)])
        return (
            np.stack([nd_shift(image, step, order=1, mode="nearest") for step in moved]),
            moved,
        )

    def _correct_drift(self, item_id: str) -> None:
        """Drift correction of the dataset by Correlation, as the worker
        would return it."""
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.processing.radio_correlation.setChecked(True)
        with (
            patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()),
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=MagicMock(),
            ),
        ):
            self.window.run_alignment()
        stack = self.window.experiment.get(item_id).stack.data
        self.window._on_alignment_finished(
            *align_stack_to_reference(stack, method=ALIGNMENT_METHOD_CORRELATION)
        )

    def test_saved_drift_corrects_another_stack_that_drifted_alike(self) -> None:
        """Apply saved drift correction moves each layer of the target back,
        as the drift correction moved the layers of the dataset it was
        saved in (before, a correction by Correlation or Phase moved them
        the other way: twice the drift)."""
        data, _moved = self._drifting_stack()
        source_id = self.window.add_stack_to_experiment(ImageStack(data, name="drift"))
        self._correct_drift(source_id)
        corrected = self.window.experiment.get(source_id).stack.data
        saved = self.window.experiment.get(source_id).stack.data_array.attrs[
            SAVED_DRIFT_CORRECTIONS_METADATA_KEY
        ]
        self.assertEqual(saved["version"], 2)
        self.assertEqual(saved["method"], ALIGNMENT_METHOD_CORRELATION)

        other, _moved = self._drifting_stack(scale=3.0)
        target_id = self.window.add_stack_to_experiment(ImageStack(other, name="other"))
        self.window.display_experiment_item(target_id)
        self.window._set_active_window(target_id)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.window.processing.btn_apply_saved_drift.click()

        result = self.window.experiment.get(target_id).stack.data
        inner = (slice(None), slice(6, -6), slice(6, -6))
        np.testing.assert_allclose(
            result[inner], ((corrected - 0.1) * 3.0 + 0.1)[inner], atol=0.02
        )
        self.assertLess(
            np.abs(result[2] - result[0])[inner[1:]].mean(),
            0.2 * np.abs(other[2] - other[0])[inner[1:]].mean(),
        )

    def test_saved_drift_says_that_layers_are_paired_by_number(self) -> None:
        # A partner scanned from high to low energy: layer 0 takes the
        # correction of layer 0 as before, and the status bar says so.
        data, _moved = self._drifting_stack()
        energies = 700.0 + np.arange(len(data))

        def scan(name: str, values) -> str:
            array = ImageStack(data, name=name).data_array.assign_coords(
                z=("z", values, {"long_name": "Photon energy", "units": "eV"})
            )
            return self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))

        source_id = scan("cp", energies)
        self._correct_drift(source_id)
        results = []
        for name, values, said in (("up", energies, False), ("down", energies[::-1], True)):
            target_id = scan(name, values)
            self.window.display_experiment_item(target_id)
            self.window._set_active_window(target_id)
            self.window.workspace.reveal_node("dataset", source_id)
            self.app.processEvents()
            self.window.processing.btn_apply_saved_drift.click()
            message = self.window.statusBar().currentMessage()
            self.assertIn("Applied saved drift corrections", message)
            self.assertEqual("layers were paired by number" in message, said, message)
            results.append(self.window.experiment.get(target_id).stack.data)
        np.testing.assert_array_equal(*results)

    def _finish_alignment(self, item_id: str, result) -> None:
        """A drift correction of the dataset ending with ``result``."""
        self.window._alignment_target_id = item_id
        self.window._alignment_running = True
        self.window._alignment_operation_details = {
            "method": ALIGNMENT_METHOD_CORRELATION,
            "reference_index": 0,
        }
        self.window._on_alignment_finished(*result)

    def test_saved_drift_holds_every_correction_in_turn(self) -> None:
        """Two drift corrections and a manual one: the saved corrections
        are the three together, so that Apply saved moves a stack that
        drifted alike as they moved this one (it moved it by the last one
        only), and Restore from backup gives those the backup had."""
        data, moved = self._drifting_stack()
        source_id = self.window.add_stack_to_experiment(ImageStack(data, name="drift"))
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self.window.processing.chk_save_drift_metadata.setChecked(True)
        # Whole pixels, then sub-pixel, then a manual touch-up of layer 2.
        self._finish_alignment(
            source_id, whole_pixel_alignment(data, -moved + [[0, 0], [0.3, -0.2], [-0.4, 0.1]])
        )
        second = np.array([[0.0, 0.0], [0.25, -0.5], [-0.5, 0.25]])
        current = self.window.experiment.get(source_id).stack.data
        self._finish_alignment(
            source_id,
            (
                np.stack([apply_shift(layer, s) for layer, s in zip(current, second)]),
                second,
                np.stack([translation_transform_from_shift(s) for s in second]),
                ["translation"] * 3,
            ),
        )
        item = self.window.experiment.get(source_id)
        self.assertTrue(self.window._apply_manual_drift_shifts(
            item,
            self.window.stack_display_windows[source_id],
            {2: (1.0, -1.0)},
            operation="manual_drift",
            details={},
            crosshair_target=(0.0, 0.0),
        ))
        attrs = self.window.experiment.get(source_id).stack.data_array.attrs
        # By hand: (2, -3) and (-3, 4) whole, then the sub-pixel run, then
        # (1, -1) on layer 2.
        total = [[0.0, 0.0], [-1.75, 2.5], [3.5, -4.75]]
        np.testing.assert_allclose(
            attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY]["shifts_yx"], total, atol=1e-6
        )
        np.testing.assert_allclose(attrs["alignment_shifts"], total, atol=1e-6)
        corrected = self.window.experiment.get(source_id).stack.data

        target_id = self.window.add_stack_to_experiment(ImageStack(data * 3.0, name="partner"))
        self.window.display_experiment_item(target_id)
        self.window._set_active_window(target_id)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.window.processing.btn_apply_saved_drift.click()
        result = self.window.experiment.get(target_id).stack.data
        inner = (slice(None), slice(8, -8), slice(8, -8))
        np.testing.assert_allclose(result[inner], (corrected * 3.0)[inner], atol=0.01)

        # Restored to the backup made before the manual drift: its saved
        # corrections are the two runs', and the manual one is not added
        # to the next correction.
        self.window.restore_experiment_backup(source_id)
        restored = self.window.experiment.get(source_id).stack
        two_runs = [[0.0, 0.0], [-1.75, 2.5], [2.5, -3.75]]
        np.testing.assert_allclose(
            restored.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY]["shifts_yx"],
            two_runs,
            atol=1e-6,
        )
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self._finish_alignment(
            source_id,
            (
                np.stack([apply_shift(layer, s) for layer, s in zip(restored.data, second)]),
                second,
                np.stack([translation_transform_from_shift(s) for s in second]),
                ["translation"] * 3,
            ),
        )
        saved = self.window.experiment.get(source_id).stack.data_array.attrs[
            SAVED_DRIFT_CORRECTIONS_METADATA_KEY
        ]
        np.testing.assert_allclose(saved["shifts_yx"], np.add(two_runs, second), atol=1e-6)

    def test_a_stack_keeps_the_corrections_it_got_from_another(self) -> None:
        """A gave its corrections to B, B a further one by hand: C, which
        drifted as B, was moved by the last alone, and nothing said so."""
        rng = np.random.default_rng(9)
        raw = rng.normal(100.0, 20.0, (3, 40, 40))
        quarter = np.array([[0.0, -1.0, 39.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        moves = [np.eye(3), translation_transform_from_shift((-2, 1)), translation_transform_from_shift((-4, 0))]
        self.window.processing.chk_save_drift_metadata.setChecked(True)

        def stack(name: str, *, upwards: bool = False) -> str:
            made = ImageStack(raw.copy(), name=name).with_linear_axis_ranges(
                x_range=(0.0, 39.0), y_range=(39.0, 0.0) if upwards else (0.0, 39.0), axis_units={"x": "um", "y": "um"},
            )
            item_id = self.window.add_stack_to_experiment(made)
            self.window.display_experiment_item(item_id)
            return item_id

        def apply(source_id: str, target_id: str) -> np.ndarray:
            self.window.workspace.select_datasets([source_id])
            self.window._set_active_window(target_id)
            self.window.apply_selected_saved_drift()
            return self.window.experiment.get(target_id).stack.data

        for name, matrices, models, upwards, whole in (
            ("shifts", moves, ["translation"] * 3, False, False),
            ("whole pixels", moves, ["translation"] * 3, False, True),
            ("rows the other way", moves, ["translation"] * 3, True, False),
            ("a turn", [np.eye(3), quarter, moves[2]], ["translation", "euclidean", "translation"], True, False),
        ):
            with self.subTest(name):
                self.window.processing.chk_whole_pixels.setChecked(whole)
                first = stack("A")
                self.window.experiment.get(first).stack.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
                    "version": 2, "method": ALIGNMENT_METHOD_CORRELATION, "source_shape": [3, 40, 40],
                    "shifts_yx": [[-matrix[1, 2], -matrix[0, 2]] for matrix in matrices],
                    "transforms": np.asarray(matrices).tolist(), "models": models,
                }
                second, third = stack("B", upwards=upwards), stack("C", upwards=upwards)
                self.assertFalse(np.array_equal(apply(first, second), raw))
                self.assertTrue(self.window._apply_manual_drift_shifts(
                    self.window.experiment.get(second), self.window.stack_display_windows[second], {2: (0.0, -3.0)},
                    operation="manual_drift", details={}, crosshair_target=(0.0, 0.0),
                ))
                expected = self.window.experiment.get(second).stack.data
                self.window.processing.chk_whole_pixels.setChecked(False)
                np.testing.assert_allclose(apply(second, third)[:, 8:-8, 8:-8], expected[:, 8:-8, 8:-8], atol=1e-9)
        # Unticked, it keeps none: they would not be all that moved it.
        self.window.processing.chk_save_drift_metadata.setChecked(False)
        apply(first, second)
        self.assertIsNone(self.window._saved_drift_metadata(self.window.experiment.get(second)))

    SECOND = np.array([[0.0, 0.0], [0.5, -0.25], [-0.75, 0.5]])

    def _shown(self, stack: ImageStack) -> str:
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        return item_id

    def _correct_by(self, item_id: str, shifts, chunk: int | None = None) -> None:
        """The dataset (a chunk of it) moved by a drift correction that found
        ``shifts``."""
        if chunk is not None:
            self.window.set_item_chunk(item_id, chunk)
        self.window.processing.radio_correlation.setChecked(True)
        self.window._set_active_window(item_id)
        with (
            patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()),
            patch("pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()),
        ):
            self.window.run_alignment()
        shifts = np.asarray(shifts, dtype=np.float64)
        layers = self.window.experiment.get(item_id).stack.data
        self.window._on_alignment_finished(
            np.stack([apply_shift(layer, shift) for layer, shift in zip(layers, shifts)]),
            shifts,
            np.stack([translation_transform_from_shift(shift) for shift in shifts]),
            ["translation"] * len(shifts),
        )

    def _apply_saved(self, source_id: str, target_id: str) -> np.ndarray:
        self.window.workspace.select_datasets([source_id])
        self.window._set_active_window(target_id)
        self.window.apply_selected_saved_drift()
        return self.window.experiment.get(target_id).full_stack.data

    def _saved_shifts(self, stack: ImageStack):
        saved = saved_drift_in(stack.data_array.attrs, stack.data.shape)
        return None if saved is None else np.asarray(saved["shifts_yx"])

    def test_a_correction_that_was_not_saved_is_not_forgotten(self) -> None:
        """Save drift metadata unticked, then ticked again: the saved drift
        was that of the second correction, and Apply saved left a partner
        with nearly all of its own."""
        data, moved = self._drifting_stack()
        item_id = self._shown(ImageStack(data, name="plus"))
        tick = self.window.processing.chk_save_drift_metadata
        tick.setChecked(False)
        self._correct_by(item_id, -moved)
        tick.setChecked(True)
        self._correct_by(item_id, self.SECOND)
        stack = self.window.experiment.get(item_id).stack
        self.assertIsNone(self._saved_shifts(stack))
        self.assertIn("not saved for Apply saved", self.window.statusBar().currentMessage())
        # The images as they were before are known again.
        self.window.restore_experiment_backup(item_id)
        self._correct_by(item_id, self.SECOND)
        np.testing.assert_allclose(self._saved_shifts(self.window.experiment.get(item_id).stack), self.SECOND)

    def test_corrected_again_as_other_images_nothing_is_saved(self) -> None:
        """Cropped, binned, turned or appended to after its drift correction,
        and corrected again: the saved drift was the small rest alone."""
        data, moved = self._drifting_stack()
        first = shifted(ImageStack(data, name="plus"), -moved)
        for name, change in (
            ("cropped", lambda stack: crop_stack_to_roi(stack, (4, 4, 40, 40), source_name="plus")),
            ("binned", lambda stack: bin_stack(stack, (1, 2, 2), source_name="plus")),
            # Their old size again, with other pixels.
            ("cropped and resampled", lambda stack: resample_stack(
                crop_stack_to_roi(stack, (4, 4, 40, 40), source_name="plus"), stack.data.shape, source_name="plus",
            )),
            ("binned and resampled", lambda stack: resample_stack(
                bin_stack(stack, (1, 2, 2), source_name="plus"), stack.data.shape, source_name="plus",
            )),
            ("finer and back", lambda stack: resample_stack(
                resample_stack(stack, (3, 90, 90), source_name="plus"), stack.data.shape, source_name="plus",
            )),
            ("turned", lambda stack: rotate_axes(stack, "YXZ")),
            ("turned round", lambda stack: rotate_stack(stack, 180)),
            ("appended", lambda stack: insert_stack_data(
                stack, [ImageStack(data[:1], name="one")], index=3, stacked_images=list("abcd"), stacked_sources=[{}] * 4,
            )),
        ):
            with self.subTest(name):
                part = change(first)
                self.assertNotIn(DRIFT_NOT_KNOWN, change(ImageStack(data, name="raw")).data_array.attrs)
                again = shifted(part, np.zeros((part.n_images, 2)) + (0.25, -0.5))
                self.assertIsNone(self._saved_shifts(again))
                item_id = self._shown(part)
                self._correct_by(item_id, np.zeros((part.n_images, 2)) + (0.25, -0.5))
                self.assertIsNone(self._saved_shifts(self.window.experiment.get(item_id).stack))
        joined = Experiment()
        parts = [joined.add_stack(stack, name="part").item_id for stack in (first, first)]
        self.assertIsNone(self._saved_shifts(shifted(joined.stack_items(parts).stack, np.zeros((6, 2)) + 0.25)))
        # An average is an image of its own.
        moved_on = shifted(average_stack(first), [(0.25, -0.5)])
        np.testing.assert_allclose(self._saved_shifts(moved_on), [(0.25, -0.5)])

    def _chunks(self, name: str = "scan") -> tuple[str, np.ndarray, np.ndarray]:
        data, moved = self._drifting_stack()
        whole = xr.DataArray(np.stack([data, 2.0 * data, 3.0 * data]), dims=("t", "z", "y", "x"))
        return self._shown(ImageStack.from_xarray(whole, name=name)), data, moved

    def test_a_chunk_keeps_all_its_corrections(self) -> None:
        """Corrected twice, or by hand after it, the saved drift of a chunk of
        4D data was the last automatic correction: Apply saved gave the other
        chunks that alone."""
        inner = (..., slice(8, -8), slice(8, -8))
        self.window.processing.chk_save_drift_metadata.setChecked(True)
        item_id, data, moved = self._chunks()
        self._correct_by(item_id, -moved, chunk=0)
        self._correct_by(item_id, self.SECOND, chunk=0)
        item = self.window.experiment.get(item_id)
        np.testing.assert_allclose(self._saved_shifts(item.stack), self.SECOND - moved, atol=1e-6)
        self.assertTrue(self.window._apply_manual_drift_shifts(
            item, self.window.stack_display_windows[item_id], {2: (1.0, -1.0)},
            operation="manual_drift_image", details={}, crosshair_target=(0.0, 0.0),
        ))
        total = self.SECOND - moved + [[0, 0], [0, 0], [1.0, -1.0]]
        item = self.window.experiment.get(item_id)
        np.testing.assert_allclose(self._saved_shifts(item.stack), total, atol=1e-6)
        self.window.set_item_chunk(item_id, 1)
        result = self._apply_saved(item_id, item_id)
        np.testing.assert_allclose(result[1][inner], 2 * result[0][inner], atol=0.05)
        # What the others have is not saved with them, and known to be not.
        full = self.window.experiment.get(item_id).full_stack
        np.testing.assert_allclose(self._saved_shifts(extract_chunks(full, [0])), total, atol=1e-6)
        self.assertIn(DRIFT_NOT_KNOWN, extract_chunks(full, [1]).data_array.attrs)
        self.assertNotIn(DRIFT_NOT_KNOWN, extract_chunks(full, [2]).data_array.attrs)
        self._correct_by(item_id, self.SECOND, chunk=1)
        self.assertIsNone(self._saved_shifts(self.window.experiment.get(item_id).stack))
        # A chunk that nothing moved before has the new correction alone.
        self._correct_by(item_id, self.SECOND, chunk=2)
        np.testing.assert_allclose(self._saved_shifts(self.window.experiment.get(item_id).stack), self.SECOND)

    def test_every_chunk_moved_by_hand_one_has_all_of_it_saved(self) -> None:
        self.window.processing.chk_save_drift_metadata.setChecked(True)
        item_id, _data, moved = self._chunks()
        self._correct_by(item_id, -moved, chunk=0)
        self.window.set_item_all_chunks(item_id, True)
        self.assertTrue(self.window._apply_manual_drift_shifts(
            self.window.experiment.get(item_id), self.window.stack_display_windows[item_id], {2: (1.0, -1.0)},
            operation="manual_cascade_drift", details={}, crosshair_target=(0.0, 0.0),
        ))
        full = self.window.experiment.get(item_id).full_stack
        total = -moved + [[0, 0], [0, 0], [1.0, -1.0]]
        for stack in (full.chunk(0), extract_chunks(full, [0])):
            np.testing.assert_allclose(self._saved_shifts(stack), total, atol=1e-6)
        for chunk in (1, 2):
            self.assertIn(DRIFT_NOT_KNOWN, extract_chunks(full, [chunk]).data_array.attrs)

    @staticmethod
    def _scaled(data: np.ndarray, name: str, x, y=None) -> ImageStack:
        array = ImageStack(data, name=name).data_array.assign_coords(
            x=("x", np.asarray(x, dtype=np.float64), {"units": "um"}),
            y=("y", np.arange(data.shape[1], dtype=np.float64) if y is None else y, {"units": "um"}),
        )
        return ImageStack.from_xarray(array, name=name)

    def test_the_history_holds_the_shifts_of_a_stack_stored_the_other_way(self) -> None:
        """Apply saved turned the shifts along x round for it, and its history
        held them as they were for the other one; the status bar said nothing."""
        data, moved = self._drifting_stack()
        columns = np.arange(data.shape[2])
        self.window.processing.chk_save_drift_metadata.setChecked(True)
        source_id = self._shown(self._scaled(data, "plus", columns))
        self._correct_by(source_id, -moved)
        for name, axis, factor in (("alike", columns, 1), ("mirrored", columns[::-1], -1)):
            with self.subTest(name):
                raw = data if factor > 0 else data[:, :, ::-1].copy()
                target_id = self._shown(self._scaled(raw, name, axis))
                result = self._apply_saved(source_id, target_id)
                record = self.window.experiment.get(target_id).stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
                np.testing.assert_allclose(record["shifts_yx"], -moved * (1, factor), atol=1e-9)
                again = np.stack([apply_shift(layer, shift) for layer, shift in zip(raw, record["shifts_yx"])])
                np.testing.assert_allclose(again[:, 8:-8, 8:-8], result[:, 8:-8, 8:-8], atol=1e-6)
                self.assertEqual(
                    "x runs the other way than in plus" in self.window.statusBar().currentMessage(), factor < 0
                )

    def test_uneven_axes_are_told(self) -> None:
        """Pixels of two sizes cannot move by one length: half of the image
        stayed beside its place, and drift correction said nothing."""
        data, moved = self._drifting_stack()
        half = data.shape[2] // 2
        for name, x, told in (
            ("even", np.arange(2.0 * half), False),
            ("uneven", np.concatenate([np.arange(half), half + 3.0 * np.arange(half)]), True),
        ):
            with self.subTest(name):
                said = []
                source_id = self._shown(self._scaled(data, name, x))
                self._correct_by(source_id, -moved)
                said.append(self.window.statusBar().currentMessage())
                target_id = self._shown(self._scaled(data, f"{name} partner", x))
                self._apply_saved(source_id, target_id)
                said.append(self.window.statusBar().currentMessage())
                self.window._apply_manual_drift_shifts(
                    self.window.experiment.get(target_id), self.window.stack_display_windows[target_id], {1: (0.0, 5.0)},
                    operation="manual_drift_image", details={}, crosshair_target=(0.0, 0.0),
                )
                said.append(self.window._manual_drift_note)
                said.append(corrected(self._scaled(data, name, x), region="all").summary())
                self.assertEqual(["The steps of x are uneven" in one for one in said], [told] * 4, said)

    def test_the_global_reference_stays_on_its_pixel(self) -> None:
        """After Set scaling of its image it lay at the old numbers, and
        Drift to ref moved another stack beside its place."""
        first, second = (np.zeros((1, 30, 40)) for _ in range(2))
        first[0, 10, 20] = second[0, 13, 24] = 1.0
        for name in ("Set scaling", "a change nobody told of"):
            with self.subTest(name):
                fine = 0.5 * np.arange(40), 0.5 * np.arange(30)
                item_id = self._shown(self._scaled(first, "first", np.arange(40)))
                self.window.set_manual_drift_enabled(True)
                self.window.stack_display_windows[item_id].viewer.set_crosshair_position(20.0, 10.0)
                self.window.save_global_drift_reference()
                item = self.window.experiment.get(item_id)
                old = item.stack.x_coords, item.stack.y_coords
                rescaled = self._scaled(first, "first", *fine)
                self.window.experiment.update_stack(item_id, rescaled, update_name=False)
                if name == "Set scaling":
                    self.window._windows_to_new_axes(self.window.experiment.get(item_id), old, fine)
                other_id = self._shown(self._scaled(second, "second", *fine))
                self.window.set_manual_drift_enabled(True)
                self.window.stack_display_windows[other_id].viewer.set_crosshair_position(12.0, 6.5)
                with patch.object(QMessageBox, "warning", side_effect=AssertionError("refused")):
                    self.window.drift_wrt_global_reference()
                moved = self.window.experiment.get(other_id).stack.data
                self.assertEqual(np.unravel_index(int(np.argmax(moved[0])), (30, 40)), (10, 20))
                saved = self.window.experiment.metadata["GlobalDriftReference"]
                np.testing.assert_allclose(saved["point_physical"], (10.0, 5.0))

    def test_saved_drift_composition_is_the_order_apply_warp_reads(self) -> None:
        """A turn, then a shift: warping once by the composed matrix gives
        what warping by one and then the other gave."""
        from pyathina.drift import composed_saved_drift
        from scipy.ndimage import gaussian_filter

        image = gaussian_filter(np.random.default_rng(3).random((60, 70)), 4.0)
        angle = np.deg2rad(3.0)
        turn = np.array([
            [np.cos(angle), -np.sin(angle), 4.0],
            [np.sin(angle), np.cos(angle), -2.5],
            [0.0, 0.0, 1.0],
        ])
        shift = translation_transform_from_shift((1.5, -2.25))
        previous = {
            "version": 2, "source_shape": [1, 60, 70],
            "transforms": [turn.tolist()], "shifts_yx": [[2.5, -4.0]],
            "models": ["euclidean"],
        }
        composed, models = composed_saved_drift(previous, shift[None], ["translation"], (1, 60, 70))
        self.assertEqual(models, ["euclidean"])
        twice = apply_warp(apply_warp(image, turn), shift)
        once = apply_warp(image, composed[0])
        inner = (slice(10, -10), slice(10, -10))
        np.testing.assert_allclose(once[inner], twice[inner], atol=0.01 * np.ptp(image))
        # Another image size: not these corrections, none composed.
        self.assertIsNone(
            composed_saved_drift(previous, shift[None], ["translation"], (1, 50, 70))
        )

    def test_whole_pixels_reaches_every_drift_correction(self) -> None:
        processing = self.window.processing
        data, moved = self._drifting_stack()
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="drift"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        # Registration with rotation: ticking Whole pixels turns it off.
        processing.radio_registration.setChecked(True)
        processing.chk_allow_rotation.setChecked(True)
        self.assertTrue(processing.chk_allow_rotation.isEnabled())
        processing.chk_whole_pixels.setChecked(True)
        self.assertFalse(processing.chk_allow_rotation.isEnabled())
        self.assertFalse(processing.chk_allow_scale.isEnabled())
        # Automatic: the worker is told to move by whole pixels, shifts only.
        processing.radio_correlation.setChecked(True)
        worker_type = MagicMock(return_value=MagicMock())
        with (
            patch("pyathina.app_alignment.AlignmentWorker", worker_type),
            patch("pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()),
        ):
            self.window.run_alignment()
        options = worker_type.call_args.kwargs
        self.assertTrue(options["whole_pixels"])
        self.assertFalse(options["allow_rotation"])
        self.window._on_alignment_finished(
            *whole_pixel_alignment(data, -moved + 0.3)
        )
        record = self.window.experiment.get(item_id).stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertTrue(record["whole_pixels"])
        self.assertEqual(record["interpolation_order"], 0)
        # Saved with the settings, and back from them.
        self.assertTrue(self.window._alignment_settings_payload()["whole_pixels"])

    def test_apply_saved_with_whole_pixels_rounds_and_refuses_turns(self) -> None:
        data, moved = self._drifting_stack()
        shifts = -moved + np.array([[0.0, 0.0], [0.4, -0.3], [-0.45, 0.2]])
        source = ImageStack(np.zeros((3, 48, 56)), name="corrections")
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 2,
            "method": "correlation",
            "reference_mode": "global_reference",
            "reference_index": 0,
            "source_shape": [3, 48, 56],
            "shifts_yx": shifts.tolist(),
            "transforms": [translation_transform_from_shift(s).tolist() for s in shifts],
            "models": ["translation"] * 3,
        }
        source_id = self.window.add_stack_to_experiment(source)
        target_id = self.window.add_stack_to_experiment(ImageStack(data, name="target"))
        self.window.display_experiment_item(target_id)
        self.window._set_active_window(target_id)
        self.window.processing.chk_whole_pixels.setChecked(True)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.window.processing.btn_apply_saved_drift.click()

        result = self.window.experiment.get(target_id).stack.data
        whole = round_to_whole_pixels(shifts)
        np.testing.assert_array_equal(whole, -moved)
        expected = np.stack(
            [apply_shift(layer, shift, order=0) for layer, shift in zip(data, whole)]
        )
        np.testing.assert_array_equal(result, expected)  # values copied
        record = self.window.experiment.get(target_id).stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertTrue(record["whole_pixels"])
        np.testing.assert_array_equal(record["shifts_yx"], whole)

        # A correction that turns a layer needs interpolation: refused.
        turned = np.eye(3)
        turned[:2, :2] = [[0.99, -0.14], [0.14, 0.99]]
        saved = self.window.experiment.get(source_id).stack.data_array.attrs[
            SAVED_DRIFT_CORRECTIONS_METADATA_KEY
        ]
        saved["transforms"][1] = turned.tolist()
        saved["models"][1] = "euclidean"
        before = self.window.experiment.get(target_id).stack.data.copy()
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.assertTrue(self.window.processing.btn_apply_saved_drift.isEnabled())
        with patch("pyathina.app_alignment.QMessageBox.warning") as warning:
            self.window.processing.btn_apply_saved_drift.click()
        warning.assert_called_once()
        self.assertIn("Untick Whole pixels", warning.call_args.args[2])
        np.testing.assert_array_equal(self.window.experiment.get(target_id).stack.data, before)

    def test_saved_drift_from_before_version_2_is_applied_the_right_way(self) -> None:
        """Corrections saved by athina 1.12 and earlier with Correlation or
        Phase hold the matrices of translations with the opposite sign; their
        shifts give the right ones."""
        data, moved = self._drifting_stack()
        shifts = -moved
        old_matrices = np.repeat(np.eye(3)[None, :, :], 3, axis=0)
        old_matrices[:, 0, 2] = shifts[:, 1]
        old_matrices[:, 1, 2] = shifts[:, 0]
        source = ImageStack(np.zeros((3, 48, 56)), name="corrections")
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 1,
            "method": "correlation",
            "reference_mode": "global_reference",
            "reference_index": 0,
            "source_shape": [3, 48, 56],
            "shifts_yx": shifts.tolist(),
            "transforms": old_matrices.tolist(),
            "models": ["translation"] * 3,
        }
        source_id = self.window.add_stack_to_experiment(source)
        target_id = self.window.add_stack_to_experiment(ImageStack(data, name="target"))
        self.window.display_experiment_item(target_id)
        self.window._set_active_window(target_id)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.window.processing.btn_apply_saved_drift.click()

        result = self.window.experiment.get(target_id).stack.data
        expected = np.stack(
            [apply_shift(layer, shift) for layer, shift in zip(data, shifts)]
        )
        np.testing.assert_allclose(result, expected, atol=1e-4)

    def test_apply_saved_shifts_as_preferences_interpolation_says(self) -> None:
        """Layers that the saved corrections only move are moved by their
        shift as drift correction moved the source, interpolated as
        Preferences says (it warped them linearly, on OpenCV's 1/32 px
        grid); a layer they turn is warped as before."""
        self.addCleanup(Preferences.load(self.window.settings).save, self.window.settings)
        self.addCleanup(Preferences().save, self.window.settings)
        Preferences(interpolation="cubic").save(self.window.settings)
        data, _moved = self._drifting_stack()
        shifts = np.array([[0.0, 0.0], [0.4, -0.3], [-0.45, 0.2]])
        transforms = np.stack([translation_transform_from_shift(s) for s in shifts])
        angle = np.deg2rad(2.0)
        transforms[2, :2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        source = ImageStack(np.zeros((3, 48, 56)), name="corrections")
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 2,
            "method": "correlation",
            "source_shape": [3, 48, 56],
            "shifts_yx": shifts.tolist(),
            "transforms": transforms.tolist(),
            "models": ["translation", "translation", "euclidean"],
        }
        source_id = self.window.add_stack_to_experiment(source)
        target_id = self.window.add_stack_to_experiment(ImageStack(data, name="target"))
        self.window.display_experiment_item(target_id)
        self.window._set_active_window(target_id)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.window.processing.btn_apply_saved_drift.click()

        result = self.window.experiment.get(target_id).stack.data
        np.testing.assert_array_equal(result[0], data[0])
        np.testing.assert_allclose(
            result[1], apply_shift(data[1], shifts[1], order=3), atol=1e-9
        )
        np.testing.assert_array_equal(
            result[2], apply_warp(data[2], transforms[2].astype(np.float32))
        )

    def test_apply_saved_warps_registration_translations_as_the_source(self) -> None:
        """Registration moved a layer it only shifted with apply_warp: the
        partner's layer is warped so too (it was shifted by apply_shift,
        0.2 to 0.9 % of the range off the source; review of the eighth
        hunt). Its phase-correlation fallback was shifted: shifted."""
        self.addCleanup(Preferences.load(self.window.settings).save, self.window.settings)
        self.addCleanup(Preferences().save, self.window.settings)
        Preferences(interpolation="cubic").save(self.window.settings)
        data, _moved = self._drifting_stack()
        shifts = np.array([[0.0, 0.0], [0.4, -0.3], [-0.45, 0.2]])
        transforms = np.stack([translation_transform_from_shift(s) for s in shifts])
        source = ImageStack(np.zeros((3, 48, 56)), name="corrections")
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 2,
            "method": "image_registration",
            "source_shape": [3, 48, 56],
            "shifts_yx": shifts.tolist(),
            "transforms": transforms.tolist(),
            "models": ["translation", "translation", "translation [fallback]"],
        }
        source_id = self.window.add_stack_to_experiment(source)
        target_id = self.window.add_stack_to_experiment(ImageStack(data, name="target"))
        self.window.display_experiment_item(target_id)
        self.window._set_active_window(target_id)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        self.window.processing.btn_apply_saved_drift.click()

        result = self.window.experiment.get(target_id).stack.data
        np.testing.assert_array_equal(result[0], data[0])
        np.testing.assert_array_equal(
            result[1], apply_warp(data[1], transforms[1].astype(np.float32))
        )
        np.testing.assert_allclose(
            result[2], apply_shift(data[2], shifts[2], order=3), atol=1e-6
        )

    def test_selected_saved_drift_turns_button_green_and_applies(self) -> None:
        source = ImageStack(np.zeros((2, 5, 6)), name="corrections")
        transforms = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
        transforms[1, 0, 2] = 1.0
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 1,
            "method": "image_registration",
            "reference_index": 0,
            "source_shape": [2, 5, 6],
            "shifts_yx": [[0.0, 0.0], [0.0, 1.0]],
            "transforms": transforms.tolist(),
            "models": ["translation", "euclidean"],
        }
        source_id = self.window.add_stack_to_experiment(source)
        target_data = np.zeros((2, 5, 6), dtype=np.float64)
        target_data[:, 2, 3] = 1.0
        target_id = self.window.add_stack_to_experiment(
            ImageStack(target_data, name="target")
        )
        self.window.display_experiment_item(target_id)
        self.app.processEvents()
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()

        self.assertTrue(
            self.window.processing.btn_apply_saved_drift.isEnabled()
        )
        self.assertEqual(widget_role(self.window.processing.btn_apply_saved_drift), "on")
        expected = np.stack(
            [
                apply_warp(target_data[index], transforms[index])
                for index in range(2)
            ]
        )

        self.window.processing.btn_apply_saved_drift.click()

        target = self.window.experiment.get(target_id)
        np.testing.assert_allclose(target.stack.data, expected)
        self.assertIsNotNone(
            self.window.experiment.backup_for(target_id)
        )
        operation = target.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "apply_saved_drift_corrections",
        )
        self.assertEqual(
            operation["correction_source"]["item_id"],
            source_id,
        )

    def test_alignment_worker_count_is_bounded_by_memory(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((3, 8, 9), dtype=np.float64),
                name="memory-bounded-drift",
            )
        )
        item = self.window.experiment.get(item_id)
        current_bytes = self.window._experiment_image_storage_bytes()
        output_bytes = item.stack.data.nbytes
        frame_cost = 3 * item.stack.data[0].nbytes
        total_memory = int(
            (current_bytes + output_bytes + frame_cost + 1) / 0.75
        )

        with patch.object(
            self.window,
            "_total_physical_memory_bytes",
            return_value=total_memory,
        ):
            workers = self.window._bounded_alignment_workers(item, 8)

        self.assertEqual(workers, 1)

    def test_alignment_refuses_when_output_exceeds_memory_budget(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((2, 8, 9), dtype=np.float64),
                name="too-large-for-budget",
            )
        )
        item = self.window.experiment.get(item_id)

        with (
            patch.object(
                self.window,
                "_total_physical_memory_bytes",
                return_value=1,
            ),
            self.assertRaisesRegex(
                MemoryError,
                "too large for an in-memory correction",
            ),
        ):
            self.window._bounded_alignment_workers(item, 8)

    def test_drift_correction_reuses_existing_backup(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="repeat-drift")
        )
        self.window.display_experiment_item(item_id)
        existing = self.window.experiment.create_backup(item_id)
        self.window._set_active_window(item_id)
        fake_worker = MagicMock()
        fake_thread = MagicMock()

        with (
            patch(
                "pyathina.app_alignment.AlignmentWorker",
                return_value=fake_worker,
            ),
            patch(
                "pyathina.app_alignment.create_alignment_thread",
                return_value=fake_thread,
            ),
        ):
            self.window.run_alignment()

        backups = [
            item
            for item in self.window.experiment.items()
            if item.kind == "backup"
        ]
        self.assertEqual([item.item_id for item in backups], [existing.item_id])
        with patch("PyQt6.QtWidgets.QMessageBox.critical"):
            self.window._on_alignment_failed("test failure")
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.window._cleanup_alignment_thread()

    def test_alignment_reference_follows_displayed_layer_until_manual_override(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 8, 9)), name="drift-reference-follow")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.assertEqual(self.window.processing.spin_reference.value(), 0)
        display.slider.setValue(2)
        self.assertEqual(display.current_index, 2)
        self.assertEqual(self.window.processing.spin_reference.value(), 2)

        self.window.processing.spin_reference.setValue(1)
        display.slider.setValue(3)

        self.assertEqual(display.current_index, 3)
        self.assertEqual(self.window.processing.spin_reference.value(), 1)

    def test_alignment_reference_auto_follow_resets_for_new_target(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 8, 9)), name="manual-reference")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9)), name="auto-reference")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]

        self.window._set_active_window(first_id)
        first.slider.setValue(2)
        self.window.processing.spin_reference.setValue(1)
        first.slider.setValue(3)
        self.assertEqual(self.window.processing.spin_reference.value(), 1)

        self.window._set_active_window(second_id)
        self.assertEqual(self.window.processing.spin_reference.value(), 0)
        second.slider.setValue(2)
        self.assertEqual(self.window.processing.spin_reference.value(), 2)


if __name__ == "__main__":
    unittest.main()


class WholePixelTests(unittest.TestCase):
    """Whole pixels: shifts rounded, values copied, never interpolated."""

    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_rounding_takes_halves_away_from_zero(self) -> None:
        rounded = round_to_whole_pixels([0.5, -0.5, 1.49, -1.5, 2.5, -0.2])
        np.testing.assert_array_equal(rounded, [1.0, -1.0, 1.0, -2.0, 3.0, 0.0])
        self.assertFalse(np.signbit(rounded[-1]))  # 0, not -0

    def test_layers_are_copied_and_gaps_move_with_them(self) -> None:
        rng = np.random.default_rng(2)
        base = rng.normal(size=(40, 50))
        drift = [(0, 0), (3, -2), (-4, 5)]
        stack = np.stack([np.roll(base, step, axis=(0, 1)) for step in drift])
        stack[1, 20, 25] = np.nan
        measured = [(-dy + 0.3, -dx - 0.4) for dy, dx in drift]  # a sub-pixel error
        aligned, shifts, transforms, models = whole_pixel_alignment(stack, measured)
        np.testing.assert_array_equal(shifts, [(-dy, -dx) for dy, dx in drift])
        inner = (slice(6, -6), slice(6, -6))
        for index in (0, 2):
            np.testing.assert_array_equal(aligned[index][inner], base[inner])
        # The gap moved by (-3, 2) and spread nowhere.
        self.assertEqual(int(np.isnan(aligned[1]).sum()), 1)
        self.assertTrue(np.isnan(aligned[1, 17, 27]))
        np.testing.assert_array_equal(transforms[1], translation_transform_from_shift(shifts[1]))
        self.assertEqual(models, ["translation"] * 3)
        np.testing.assert_array_equal(whole_pixel_shifts_from_transforms(transforms), shifts)

    def test_layers_that_were_not_measured_stay_known(self) -> None:
        # The message named them, unless Whole pixels was ticked.
        from pyathina.workers import AlignmentWorker

        base = np.random.default_rng(5).normal(size=(32, 36))
        stack = np.stack([base, np.roll(base, 2, axis=0), np.full((32, 36), 3.0)])
        results = []
        worker = AlignmentWorker(
            stack, reference_index=0, roi=None, method=ALIGNMENT_METHOD_CORRELATION,
            upsample_factor=10, whole_pixels=True,
        )
        worker.finished.connect(lambda *result: results.append(result))
        worker.run()
        self.assertEqual(
            [drift_measured(model) for model in results[0][3]], [True, True, False]
        )
        # What a measured layer was measured with says nothing here.
        self.assertEqual(
            whole_pixel_alignment(
                stack, np.zeros((3, 2)), models=["euclidean", "multi_roi_correlation (3/5 ROI inliers)", "translation [fallback]"]
            )[3],
            ["translation", "translation", "translation [fallback]"],
        )

    def test_the_worker_moves_layers_by_whole_pixels(self) -> None:
        from scipy.ndimage import gaussian_filter

        from pyathina.workers import AlignmentWorker

        rng = np.random.default_rng(5)
        base = gaussian_filter(rng.normal(size=(64, 72)), 2.0)
        drift = [(0, 0), (2, -3), (-3, 4)]
        stack = np.stack([np.roll(base, step, axis=(0, 1)) for step in drift])
        results = []
        worker = AlignmentWorker(
            stack,
            reference_index=0,
            roi=None,
            method=ALIGNMENT_METHOD_CORRELATION,
            upsample_factor=10,
            whole_pixels=True,
        )
        worker.finished.connect(lambda *args: results.append(args))
        worker.failed.connect(self.fail)
        worker.run()
        aligned, shifts, transforms, models = results[0]
        np.testing.assert_array_equal(shifts, [(-dy, -dx) for dy, dx in drift])
        inner = (slice(8, -8), slice(8, -8))
        for layer in aligned:
            np.testing.assert_array_equal(layer[inner], base[inner])


class SavedDriftOfChunksTests(MainWindowTestCase):
    """4D data: the saved corrections are those of one chunk, all of them or none."""

    FIRST = [[0.0, 0.0], [-2.0, 1.0], [-4.0, 2.0]]
    REST = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    BOTH = [[0.0, 0.0], [-2.0, 2.0], [-3.0, 2.0]]

    def setUp(self) -> None:
        super().setUp()
        self.window.processing.chk_save_drift_metadata.setChecked(True)
        values = np.random.default_rng(5).normal(100.0, 20.0, (3, 3, 30, 32))
        self.item_id = self.window.add_stack_to_experiment(ImageStack(values, name="chunks"))
        self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id)
        self.item = self.window.experiment.get(self.item_id)

    def corrected(self, item_id: str, chunk: int | None, shifts) -> None:
        """Drift correction of a stack, or of one chunk, that found ``shifts``."""
        window, item = self.window, self.window.experiment.get(item_id)
        window._set_active_window(item_id)
        if chunk is not None:
            window.set_item_chunk(item_id, chunk)
        window._alignment_target_id, window._alignment_running = item_id, True
        window._alignment_source_stack = item.stack
        window._alignment_source_full = None if chunk is None else item.full_stack
        window._alignment_source_chunk = 0 if chunk is None else chunk
        window._alignment_method_note = ""  # as when it starts
        window._alignment_operation_details = {
            "method": ALIGNMENT_METHOD_CORRELATION, "reference_index": 0, **({} if chunk is None else {"chunks": [chunk]}),
        }
        window._on_alignment_finished(
            np.stack([apply_shift(layer, shift) for layer, shift in zip(item.stack.data, shifts)]), np.array(shifts),
            np.stack([translation_transform_from_shift(shift) for shift in shifts]), ["translation"] * 3,
        )

    def by_hand(self, chunk: int, shifts: dict) -> None:
        self.window.set_item_chunk(self.item_id, chunk)
        self.assertTrue(self.window._apply_manual_drift_shifts(
            self.item, self.window.stack_display_windows[self.item_id], shifts,
            operation="manual_drift_image", details={}, crosshair_target=(0.0, 0.0),
        ))

    def apply_saved(self, chunk: int) -> None:
        self.window.set_item_chunk(self.item_id, chunk)
        self.window.workspace.select_datasets([self.item_id])
        self.window.apply_selected_saved_drift()

    def saved(self, item=None):
        attrs = (item or self.item).full_stack.data_array.attrs
        found = attrs.get(SAVED_DRIFT_CORRECTIONS_METADATA_KEY)
        return None if found is None else (np.round(found["shifts_yx"], 6) + 0.0).tolist()

    def test_a_chunk_corrected_twice_keeps_both_corrections(self) -> None:
        # The second one alone was kept: Apply saved then hardly moved the
        # other chunks, and said that it had.
        self.corrected(self.item_id, 0, self.FIRST)
        self.assertEqual(self.saved(), self.FIRST)
        self.corrected(self.item_id, 0, self.REST)
        self.assertEqual(self.saved(), self.BOTH)
        before = self.item.full_stack.data[1].copy()
        self.apply_saved(1)
        for layer, shift in enumerate(self.BOTH):
            np.testing.assert_allclose(self.item.full_stack.data[1, layer], apply_shift(before[layer], shift), atol=1e-9)
        # A move by hand of that chunk is one of its corrections; of another, not.
        self.by_hand(0, {2: (0.0, 3.0)})
        self.assertEqual(self.saved(), [*self.BOTH[:2], [-3.0, 5.0]])
        self.by_hand(2, {2: (4.0, 0.0)})
        self.assertEqual(self.saved(), [*self.BOTH[:2], [-3.0, 5.0]])

    def test_a_chunk_that_took_the_first_of_two_corrections_is_told(self) -> None:
        # Both together came on top of the first one, without a word.
        self.corrected(self.item_id, 0, self.FIRST)
        self.apply_saved(1)
        self.assertNotIn("moved by a drift correction before", self.window.statusBar().currentMessage())
        self.corrected(self.item_id, 0, self.REST)
        self.apply_saved(2)  # this one takes them for the first time
        self.assertNotIn("moved by a drift correction before", self.window.statusBar().currentMessage())
        self.apply_saved(1)
        self.assertIn(
            "Chunk 1 was moved by a drift correction before: these came on top of it.",
            self.window.statusBar().currentMessage(),
        )

    def test_a_part_of_what_moved_a_chunk_is_not_saved_as_all_of_it(self) -> None:
        self.corrected(self.item_id, 0, self.FIRST)
        self.apply_saved(1)
        self.assertEqual(self.saved(), self.FIRST)
        self.corrected(self.item_id, 1, self.REST)  # chunk 1 was moved by both
        self.assertIsNone(self.saved())
        self.assertIn("not saved for Apply saved", self.window.statusBar().currentMessage())
        # One that nothing moved before is known again.
        self.corrected(self.item_id, 2, self.REST)
        self.assertEqual(self.saved(), self.REST)
        self.assertNotIn("not saved", self.window.statusBar().currentMessage())

    def test_a_correction_of_a_chunk_that_was_not_saved_is_not_forgotten(self) -> None:
        # Save drift metadata unticked for the first one, as with a 3D stack.
        tick = self.window.processing.chk_save_drift_metadata
        for by_hand in (False, True):
            with self.subTest(by_hand=by_hand):
                chunk = int(by_hand)
                if by_hand:
                    self.corrected(self.item_id, chunk, self.FIRST)
                tick.setChecked(False)
                if by_hand:
                    self.by_hand(chunk, {2: (0.0, 3.0)})
                else:
                    self.corrected(self.item_id, chunk, self.FIRST)
                self.assertIsNone(self.saved())
                tick.setChecked(True)
                self.corrected(self.item_id, chunk, self.REST)
                self.assertIsNone(self.saved())
                self.assertIn("not saved for Apply saved", self.window.statusBar().currentMessage())
        self.corrected(self.item_id, 2, self.REST)  # nothing moved this one
        self.assertEqual(self.saved(), self.REST)
        moved = shifted(self.item.full_stack, self.REST)  # every chunk, by the console or Save Moved
        np.testing.assert_allclose(
            moved.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY]["shifts_yx"], 2 * np.array(self.REST), atol=1e-6
        )

    def test_a_chunk_moved_by_another_ones_corrections_and_extracted(self) -> None:
        self.corrected(self.item_id, 0, self.FIRST)
        self.apply_saved(1)
        for chunk, saved in ((0, self.BOTH), (1, None), (2, self.REST)):
            with self.subTest(chunk=chunk):
                part = extract_chunks(self.item.full_stack, [chunk])
                part_id = self.window.add_stack_to_experiment(part)
                self.window.display_experiment_item(part_id)
                self.corrected(part_id, None, self.REST)
                self.assertEqual(self.saved(self.window.experiment.get(part_id)), saved)
        # Of several chunks the history says it: chunk 2 is chunk 1 here, and was not moved.
        for chunk, saved in ((1, self.REST), (0, None)):
            with self.subTest(left=chunk):
                part = extract_chunks(self.item.full_stack, [1, 2])
                self.window._record_image_operation(part, self.item, "extract_chunks", function_name="extract_chunks", chunks=[1, 2])
                part_id = self.window.add_stack_to_experiment(part)
                self.window.display_experiment_item(part_id)
                self.corrected(part_id, chunk, self.REST)
                self.assertEqual(self.saved(self.window.experiment.get(part_id)), saved)

    def test_an_average_of_chunks_has_not_the_corrections_of_one(self) -> None:
        self.corrected(self.item_id, 0, self.FIRST)
        for how in ("mean", "sum"):
            attrs = reduce_chunks(self.item.full_stack, how).data_array.attrs
            self.assertFalse({SAVED_DRIFT_CORRECTIONS_METADATA_KEY, "alignment_shifts"} & set(attrs))
            self.assertTrue(attrs[DRIFT_NOT_KNOWN])
        # Of chunks that nothing moved there is nothing to say.
        self.assertNotIn(DRIFT_NOT_KNOWN, reduce_chunks(self.item.full_stack, "mean", [1, 2]).data_array.attrs)
