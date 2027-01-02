"""Tests of the dataset operations, run from the windows."""

from __future__ import annotations

import ast
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QThread
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFormLayout,
    QLabel,
    QMessageBox,
    QProxyStyle,
    QPushButton,
    QStyle,
    QStyleFactory,
)

from pyathina.analysis import get_analysis_metadata
from pyathina.drawing import DRAWING_METADATA_KEY
from pyathina.experiment import (
    Experiment,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
)
from pyathina.fft_filter import FFTFilterWindow
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    LIST_OF_OPERATIONS_METADATA_KEY,
    average_stack,
    bin_stack,
    rotate_stack,
    STACKED_DATA_METADATA_KEY,
)
from pyathina.image_rotation import ImageRotationWindow
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY, mark_to_drawing
from pyathina.models import ImageStack
from pyathina.particle_analysis import (
    analyze_particles,
    PARTICLE_ANALYSIS_METADATA_KEY,
    ParticleAnalysisWindow,
)
from pyathina.pca_background import (
    PCABackgroundModel,
    PCABackgroundWindow,
    robust_pca_decompose,
)
from pyathina.region_operations import partition_stack
from pyathina.theme import widget_role
from pyathina.workspace import (
    BackgroundRemovalDialog,
    DatasetScalingDialog,
    FlattenBackgroundDialog,
    ImageFilterDialog,
    XMLDFitDialog,
)
from pyathina.xmcd import XMCD_COMBINATION_PAIRS_METADATA_KEY
from pyathina.xmld import fit_xmld_map
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class OperationsUITests(MainWindowTestCase):
    """Dataset operations run from the windows: XMCD and XMLD, backgrounds,
    binning and resampling, FFT filters, RPCA, particle analysis, rotation,
    stacking and extracting images, scaling, normalising and spectral PCA."""

    def test_background_dialogs_default_to_all_stack_layers(self) -> None:
        stack = ImageStack(np.zeros((3, 8, 9)), name="scope")
        background = BackgroundRemovalDialog(stack)
        background_with_roi = BackgroundRemovalDialog(
            stack,
            roi_available=True,
        )
        flatten = FlattenBackgroundDialog(stack)
        try:
            self.assertTrue(background.apply_all_layers())
            self.assertFalse(background.use_roi())
            self.assertTrue(background_with_roi.use_roi())
            self.assertTrue(flatten.apply_all_layers())
            self.assertEqual(background.polynomial_order(), 1)
            self.assertEqual(flatten.array_size(), 15)
            self.assertEqual(flatten.pass_count(), 1)
            # Subtract unless Divide is chosen.
            self.assertEqual(flatten.flattening_kind(), "additive")
            flatten.radio_divide.setChecked(True)
            self.assertEqual(flatten.flattening_kind(), "multiplicative")
            self.assertFalse(flatten.radio_subtract.isChecked())
        finally:
            background.close()
            background_with_roi.close()
            flatten.close()

    def test_filter_dialog_takes_sigma_only_where_a_filter_uses_it(self) -> None:
        # The Gaussian is Igor's MatrixFilter gauss, whose width follows from
        # the matrix size; sigma is the width of the bilateral and unsharp
        # filters.
        dialog = ImageFilterDialog(ImageStack(np.zeros((1, 8, 9)), name="filter"))
        try:
            enabled = {}
            for index in range(dialog.cmb_method.count()):
                dialog.cmb_method.setCurrentIndex(index)
                enabled[dialog.filter_method()] = dialog.spin_sigma.isEnabled()
            self.assertEqual(
                enabled,
                {"average": False, "gaussian": False, "median": False, "bilateral": True, "unsharp": True},
            )
        finally:
            dispose(dialog)

    def test_rotate_image_window_previews_saves_a_copy_and_overwrites(self) -> None:
        values = np.random.default_rng(1).random((2, 8, 10))
        item_id = self.window.add_stack_to_experiment(
            ImageStack(values, name="tilt")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        processing = self.window.processing
        self.assertEqual(processing.btn_rotate_image.text(), "Rotate image…")
        self.assertTrue(processing.btn_rotate_image.isEnabled())
        processing.btn_rotate_image.click()
        window = self.window.image_rotation_windows[item_id]
        self.assertIsInstance(window, ImageRotationWindow)

        window.slider.setValue(900)
        self.assertEqual(window.angle(), 90.0)
        for name in ("incline", "tilt"):  # the button says what it will save
            self.window.rename_experiment_item(item_id, name)
            self.assertIn(name, window.windowTitle())
            self.assertIn(f"{name}_rot", window.btn_save_copy.toolTip())
        window.update_preview()
        self.assertEqual(window.image_item.image.shape, (10, 8))
        window.spin_angle.setValue(30.0)
        self.assertEqual(window.slider.value(), 300)
        window.chk_flip.setChecked(True)
        window.chk_flip.setChecked(False)

        window.btn_save_copy.click()
        copies = [i for i in self.window.experiment.items() if i.name == "tilt_rot"]
        self.assertEqual(len(copies), 1)
        expected = rotate_stack(ImageStack(values, name="tilt"), 30.0)
        np.testing.assert_allclose(
            copies[0].stack.data, expected.data, equal_nan=True
        )
        record = copies[0].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "rotate_image")
        self.assertEqual(record["angle_degrees_counterclockwise"], 30.0)
        self.assertFalse(record["vertical_flip"])
        self.assertIsNotNone(
            self.window.stack_display_windows.get(copies[0].item_id)
        )

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            window.btn_overwrite.click()
        item = self.window.experiment.get(item_id)
        self.assertEqual(item.stack.data.shape, expected.data.shape)
        np.testing.assert_allclose(item.stack.data, expected.data, equal_nan=True)
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))
        self.assertEqual(window.angle(), 0.0)
        self.assertEqual(window.stack.data.shape, expected.data.shape)

        # A second launch brings the same window forward; closing forgets it.
        self.window._set_active_window(item_id, display)
        processing.btn_rotate_image.click()
        self.assertIs(self.window.image_rotation_windows[item_id], window)
        window.close()
        QApplication.processEvents()
        self.assertNotIn(item_id, self.window.image_rotation_windows)

    def test_rotate_window_does_not_compute_billions_of_pixels(self) -> None:
        # x and y with very different steps, as images of other quantities
        # have: the preview froze athina (2026-12-13).
        odd = ImageStack(np.zeros((1, 40, 50)), name="odd").with_linear_axis_ranges(
            x_range=(0.0, 4900.0), y_range=(0.0, 3.9e-7)
        )
        item_id = self.window.add_stack_to_experiment(odd)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        self.window.open_image_rotation()
        window = self.window.image_rotation_windows[item_id]
        with patch("pyathina.image_rotation.rotate_stack", side_effect=AssertionError("computed")):
            window.spin_angle.setValue(0.5)
            window.update_preview()
        self.assertIn("no preview of 50 × 4,276,", window.status.text())
        window.spin_angle.setValue(180.0)
        window.update_preview()
        self.assertIn("50 × 40 pixels", window.status.text())
        with (
            patch("pyathina.image_operations.physical_memory", return_value=16 * 2**30),
            patch("PyQt6.QtWidgets.QMessageBox.warning") as warning,
        ):
            window.spin_angle.setValue(0.5)
            window.btn_save_copy.click()
        self.assertIn("different sizes", warning.call_args.args[2])

    def test_rotate_says_that_an_axis_is_uneven(self) -> None:
        # It ended in an uncaught error.
        even = ImageStack(np.random.default_rng(0).random((1, 5, 7)), name="uneven")
        x = [0.0, 1.0, 2.0, 4.0, 7.0, 11.0, 16.0]
        uneven = ImageStack.from_xarray(even.data_array.assign_coords(x=x), name="uneven")
        for stack in (uneven, even):
            item_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
            with patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
                self.window.open_image_rotation()
            self.assertEqual(warning.called, stack is uneven)
            self.assertEqual(item_id in self.window.image_rotation_windows, stack is even)

        # The dataset of an open window gets such an axis.
        window = self.window.image_rotation_windows[item_id]
        window.stack = uneven
        window.update_preview()
        self.assertIn("x axis must have finite, evenly spaced", window.status.text())

    def test_rotate_window_follows_replaced_data_and_closes_with_its_dataset(
        self,
    ) -> None:
        values = np.random.default_rng(2).random((1, 8, 10))
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="tilt"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.open_image_rotation()
        window = self.window.image_rotation_windows[item_id]
        window.set_angle(20.0)
        requests: list = []
        window.save_copy_requested.connect(lambda *args: requests.append(args))

        # The data are replaced, as by Restore from backup: the window shows
        # them from 0° before it acts on an angle chosen for the old data.
        item = self.window.experiment.get(item_id)
        item.stack = ImageStack(values * 2.0, name="tilt")
        window.btn_save_copy.click()
        self.assertEqual(requests, [])
        self.assertIs(window.stack, item.stack)
        self.assertEqual(window.angle(), 0.0)
        self.assertIn("The dataset changed", window.status.text())
        window.btn_save_copy.click()
        self.assertEqual(len(requests), 1)

        # More layers in the replaced data: the Layer field appears, and
        # disappears again with a single layer.
        self.assertTrue(window.layer_field.isHidden())
        item.stack = ImageStack(np.repeat(values, 3, axis=0), name="tilt")
        self.assertTrue(window.refresh_source())
        self.assertFalse(window.layer_field.isHidden())
        item.stack = ImageStack(values, name="tilt")
        self.assertTrue(window.refresh_source())
        self.assertTrue(window.layer_field.isHidden())

        # Removing the dataset closes the window, which holds its data.
        with patch.object(self.window, "_confirm_removal", return_value=True):
            self.window.close_and_remove_dataset(item_id)
        QApplication.processEvents()
        self.assertNotIn(item_id, self.window.image_rotation_windows)
        self.assertIsNone(self.window.experiment.get(item_id))

    def test_centre_histogram_shifts_each_layer_in_place_with_a_backup(self) -> None:
        rng = np.random.default_rng(5)
        values = np.stack(
            [rng.normal(0.3, 0.05, (40, 40)), rng.normal(-0.1, 0.05, (40, 40))]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(values, name="xmcd")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.assertTrue(self.window.processing.btn_centre_histogram.isEnabled())
        self.window.processing.btn_centre_histogram.click()
        item = self.window.experiment.get(item_id)
        record = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "centre_histogram")
        self.assertAlmostEqual(record["shifts"][0], 0.3, delta=0.02)
        self.assertAlmostEqual(record["shifts"][1], -0.1, delta=0.02)
        self.assertEqual(record["unfitted_layers"], [])
        np.testing.assert_allclose(
            item.stack.data,
            values - np.reshape(record["shifts"], (2, 1, 1)),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertIsNotNone(self.window.experiment.backup_for(item_id))

    def test_normalise_by_stack_uses_the_selected_stack_and_layers(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((3, 4, 5), 6.0), name="signal")
        )
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.stack([np.full((4, 5), value) for value in (2.0, 3.0, 6.0)]),
                name="flat",
            )
        )
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id, display)
        button = self.window.processing.btn_normalize_by_stack
        self.assertTrue(button.isEnabled())

        def run(text: str) -> None:
            with patch.object(
                self.window.workspace,
                "selected_item_ids",
                return_value=[reference_id],
            ), patch(
                "PyQt6.QtWidgets.QInputDialog.getText", return_value=(text, True)
            ):
                button.click()

        def results() -> list:
            return [
                item for item in self.window.experiment.items()
                if item.name.startswith("signal_norm_stack")
            ]

        run("")
        self.assertEqual(len(results()), 1)
        np.testing.assert_allclose(results()[0].stack.data[:, 0, 0], [3.0, 2.0, 1.0])
        record = results()[0].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "normalise_by_stack")
        self.assertIsNone(record["reference_layers"])
        self.assertEqual(record["reference"]["name"], "flat")

        run("0-1")
        averaged = [
            item for item in results()
            if item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1][
                "reference_layers"
            ] == [0, 1]
        ]
        self.assertEqual(len(averaged), 1)
        np.testing.assert_allclose(averaged[0].stack.data, 6.0 / 2.5)

        with patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            run("7")
        warning.assert_called_once()
        self.assertEqual(len(results()), 2)

    def test_xmcd_uses_selected_source_order_and_unique_names(self) -> None:
        first_data = np.full((2, 3, 4), 6.0)
        second_data = np.full((2, 3, 4), 2.0)
        first_id = self.window.add_stack_to_experiment(
            ImageStack(first_data, name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(second_data, name="second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (second_id, first_id)
        with patch(
            "pyathina.app_xmcd.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_calculate_xmcd.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "xmcd3d"
        )
        np.testing.assert_allclose(saved.stack.data, -0.5)
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "xmcd")
        self.assertEqual(operation["sources"]["w1"]["name"], "second")
        self.assertEqual(operation["sources"]["w2"]["name"], "first")
        self.assertEqual(operation["formula"], "(w1-w2)/(w1+w2)")

        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog.source_ids.return_value = (first_id, second_id)
        with patch(
            "pyathina.app_xmcd.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_calculate_xmcd.click()
        self.assertIsNotNone(
            next(
                (
                    item
                    for item in self.window.experiment.items()
                    if item.name == "xmcd3d_0"
                ),
                None,
            )
        )

    def test_single_image_xmcd_keeps_xmcd_name(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 6.0), name="image-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="image-second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)

        with patch(
            "pyathina.app_xmcd.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_calculate_xmcd.click()

        self.assertIsNotNone(
            next(
                (
                    item
                    for item in self.window.experiment.items()
                    if item.name == "xmcd"
                ),
                None,
            )
        )

    def test_a_preview_is_neither_copied_nor_partitioned(self) -> None:
        # Make copy warned of an unknown number and opened the dataset
        # selected in the Data Browser; Partition did nothing, without a word
        # (2026-12-13).
        sources = [
            self.window.experiment.get(
                self.window.add_stack_to_experiment(
                    ImageStack(np.full((1, 8, 9), value), name=name)
                )
            )
            for name, value in (("plus", 3.0), ("minus", 1.0))
        ]
        with patch.object(self.window, "_select_xmcd_sources", return_value=sources):
            self.window.open_interactive_xmcd()
        [interactive] = self.window.interactive_xmcd_windows
        self.addCleanup(interactive.close)
        interactive.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 4.0, 4.0))
        self.window._set_active_window(interactive.item_id, interactive)
        self.window.workspace.select_datasets([sources[0].item_id])

        for title, command in (
            ("Make copy", lambda: self.window.run_command("copy_active_image")),
            ("Partition", self.window.processing.btn_partition_stack.click),
            ("Partition", self.window.processing.btn_partition_image.click),
        ):
            with (
                patch("PyQt6.QtWidgets.QMessageBox.information") as information,
                patch("PyQt6.QtWidgets.QMessageBox.warning") as warning,
            ):
                command()
            warning.assert_not_called()
            information.assert_called_once()
            self.assertEqual(information.call_args.args[1], title)
            self.assertIn("save its result", information.call_args.args[2])
        self.assertEqual(len(self.window.experiment.items()), 2)
        self.assertEqual(self.window.stack_display_windows, {})

    def test_unpack_leaves_a_protected_backup_alone(self) -> None:
        # The stack was made with a backup in it: Unpack to source wrote over
        # the backup and made an ordinary dataset of it.
        experiment = self.window.experiment
        first, second = (
            self.window.add_stack_to_experiment(ImageStack(np.full((1, 3, 4), value), name=name))
            for name, value in (("a", 1.0), ("b", 2.0))
        )
        backup = self.window._create_backup(first)
        stacked = experiment.stack_items([second, backup.item_id], name="stack")
        stacked.stack.data[:] = 50.0
        self.window.display_experiment_item(stacked.item_id)
        self.window._set_active_window(stacked.item_id)
        with (
            patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes) as question,
            patch("PyQt6.QtWidgets.QMessageBox.warning") as warning,
        ):
            self.window.unpack_active_stack_to_sources()
        question.assert_not_called()
        self.assertIn("Layer 1 came from the backup 'a_undo'", warning.call_args.args[2])
        self.assertIs(experiment.backup_for(first), backup)
        np.testing.assert_array_equal(backup.stack.data, 1.0)
        np.testing.assert_array_equal(experiment.get(second).stack.data, 2.0)

    def test_a_preview_has_no_backup_to_speak_of_and_does_not_rotate(self) -> None:
        # "Applied average filter to iXMCD; backup retained.": there was none.
        # Rotate image opened a window that could not save.
        sources = [
            self.window.experiment.get(
                self.window.add_stack_to_experiment(
                    ImageStack(np.random.default_rng(n).random((1, 8, 9)) + 1, name=name)
                )
            )
            for n, name in enumerate(("plus", "minus"))
        ]
        with patch.object(self.window, "_select_xmcd_sources", return_value=sources):
            self.window.open_interactive_xmcd()
        [interactive] = self.window.interactive_xmcd_windows
        self.addCleanup(interactive.close)
        self.window.display_experiment_item(sources[0].item_id)
        display = self.window.stack_display_windows[sources[0].item_id]
        for window, end in ((interactive, "."), (display, "; backup retained.")):
            for dialog, button in (
                ("ImageFilterDialog", self.window.processing.btn_filter_image),
                ("ThresholdDialog", self.window.processing.btn_threshold_image),
                ("EdgeDetectionDialog", self.window.processing.btn_detect_edges),
                ("FlattenBackgroundDialog", self.window.processing.btn_flatten_background),
            ):
                self.window._set_active_window(window.item_id, window)
                with patch(f"pyathina.operation_dialogs.{dialog}.exec", return_value=QDialog.DialogCode.Accepted):
                    button.click()
                message = self.window.statusBar().currentMessage()
                name = "plus" if window is display else "iXMCD"
                self.assertEqual(message.partition(name)[2], end, message)

        self.window._set_active_window(interactive.item_id, interactive)
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            self.window.open_image_rotation()
        self.assertIn("save its result", information.call_args.args[2])
        self.assertEqual(self.window.image_rotation_windows, {})

    def test_interactive_xmcd_is_non_destructive_and_saves_state(self) -> None:
        first_data = np.full((1, 7, 9), 5.0)
        second_data = np.zeros((1, 7, 9))
        second_data[0, 3, 2] = 2.0
        first_id = self.window.add_stack_to_experiment(
            ImageStack(first_data, name="ix-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(second_data, name="ix-second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)

        with patch(
            "pyathina.app_xmcd.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_interactive_xmcd.click()

        interactive = self.window.interactive_xmcd_windows[-1]
        interactive.show()
        interactive.activateWindow()
        interactive.setFocus()
        self.app.processEvents()
        self.assertFalse(interactive.btn_hist.isChecked())
        QTest.keyClick(interactive, Qt.Key.Key_R)
        self.app.processEvents()
        self.assertTrue(interactive.btn_hist.isChecked())
        self.assertFalse(interactive.chk_lock_levels.isHidden())
        interactive.spin_factor.setValue(2.0)
        interactive.spin_drift.setValue(2)
        QTest.keyClick(interactive, Qt.Key.Key_Right)
        QTest.keyClick(interactive, Qt.Key.Key_Down)
        self.assertEqual(interactive.drift_yx, (2.0, 2.0))
        self.assertEqual(
            self.window.active_window_id,
            interactive.item_id,
        )
        self.assertTrue(self.window.processing.btn_filter_image.isEnabled())
        self.assertTrue(self.window.processing.btn_line_profile.isEnabled())
        self.assertFalse(self.window.processing.btn_align.isEnabled())

        before_filter = interactive.result_stack().data.copy()
        with patch("pyathina.app_image_operations.ImageFilterDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "gaussian"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_filter_image.click()
        self.assertFalse(
            np.array_equal(
                interactive.result_stack().data,
                before_filter,
                equal_nan=True,
            )
        )
        self.assertEqual(
            interactive.result_stack().data_array.attrs[
                IMAGE_OPERATIONS_METADATA_KEY
            ][-1]["operation"],
            "apply_image_filter",
        )

        interactive.viewer._set_line_roi_points(
            QPointF(1.0, 3.0),
            QPointF(7.0, 3.0),
        )
        interactive.viewer.set_line_profile_defined(True)
        interactive.viewer.line_roi.show()
        interactive.viewer._update_line_profile_band()
        profile_window = self.window._ensure_line_profile_window()
        profile_window.show()
        self.window._on_display_line_changed(interactive.item_id)
        self.assertIsNotNone(self.window.line_profile_window)
        self.assertGreater(self.window.line_profile_window._y.size, 0)
        first_profile = self.window.line_profile_window._y.copy()
        interactive.viewer._set_line_roi_points(
            QPointF(1.0, 5.0),
            QPointF(7.0, 5.0),
        )
        interactive.viewer.set_line_profile_defined(True)
        interactive.viewer.line_roi.show()
        interactive.viewer._update_line_profile_band()
        self.window._on_display_line_changed(interactive.item_id)
        self.assertFalse(
            np.array_equal(
                self.window.line_profile_window._y,
                first_profile,
                equal_nan=True,
            )
        )
        np.testing.assert_array_equal(
            self.window.experiment.get(first_id).stack.data,
            first_data,
        )
        np.testing.assert_array_equal(
            self.window.experiment.get(second_id).stack.data,
            second_data,
        )

        interactive.btn_save.click()
        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "iXMCD"
        )
        # In the order made: the filter was applied to its result.
        operation, after = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ]
        self.assertEqual(operation["operation"], "interactive_xmcd")
        self.assertEqual(after["operation"], "apply_image_filter")
        self.assertEqual(operation["factor"], 2.0)
        self.assertEqual(operation["drift_yx_px"], (2.0, 2.0))
        self.assertIn("warp", operation)
        self.assertEqual(
            operation["warp"]["affine_matrix_xy"],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        self.assertEqual(operation["statistics"]["scope"], "full image")
        self.assertEqual(operation["statistics"]["factor"], 2.0)
        self.assertIn("w1", operation["statistics"])
        self.assertIn("w2_scaled", operation["statistics"])
        self.assertIn("xmcd", operation["statistics"])
        self.assertEqual(operation["sources"]["w1"]["name"], "ix-first")
        self.assertEqual(operation["sources"]["w2"]["name"], "ix-second")

        # A new result leaves the line profile's window where it was put.
        profile_window.setGeometry(25, 91, 620, 430)
        self.app.processEvents()
        geometry = profile_window.geometry()
        interactive.spin_factor.setValue(1.5)
        interactive.spin_factor.setValue(2.0)
        self.app.processEvents()
        self.assertEqual(profile_window.geometry(), geometry)

        interactive.btn_restore.click()
        self.assertEqual(interactive.factor, 1.0)
        self.assertEqual(interactive.spin_drift.value(), 1)
        self.assertEqual(interactive.drift_yx, (0.0, 0.0))

    def test_interactive_image_calculation_saves_formula(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 4, 5), 5.0), name="calc-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 4, 5), 10.0), name="calc-second")
        )
        self.window.processing.set_active_target(None, None)
        self.assertTrue(
            self.window.processing.btn_interactive_image_calculation.isEnabled()
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)

        with patch(
            "pyathina.app_xmcd.XMCDSourceDialog",
            return_value=dialog,
        ):
            self.window.processing.btn_interactive_image_calculation.click()

        interactive = self.window.interactive_xmcd_windows[-1]
        interactive.edit_expression.setText("w1-2*log(w2)")
        interactive.recalculate()
        np.testing.assert_allclose(interactive.result_stack().data, 3.0)

        interactive.btn_save.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "iCalc"
        )
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "interactive_image_calculation")
        self.assertEqual(operation["formula"], "w1-2*log(w2)")
        self.assertEqual(operation["sources"]["w1"]["name"], "calc-first")
        self.assertEqual(operation["sources"]["w2"]["name"], "calc-second")

        # A formula that cannot be read: the image is the one before, which
        # was saved with the new formula in its record.
        before = len(list(self.window.experiment.items()))
        interactive.edit_expression.setText("w1*w2)")
        interactive.btn_save.click()
        self.assertEqual(len(list(self.window.experiment.items())), before)
        self.assertIn("Not saved", self.window.statusBar().currentMessage())
        interactive.edit_expression.setText("w1*0+7")  # and no Return
        interactive.btn_save.click()
        saved = list(self.window.experiment.items())[-1]
        np.testing.assert_array_equal(saved.stack.data, 7.0)
        operation = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(operation["formula"], "w1*0+7")

    def test_image_calculation_dialog_saves_formula(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 5.0), name="calcw-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 10.0), name="calcw-second")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.source_ids.return_value = (first_id, second_id)
        dialog.expression.return_value = "w1-2*log(w2)"

        with patch("pyathina.app_xmcd.ImageCalculationDialog", return_value=dialog):
            self.window.processing.btn_image_calculation.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "calculateW"
        )
        np.testing.assert_allclose(saved.stack.data, 3.0)
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "image_calculation")
        self.assertEqual(operation["formula"], "w1-2*log(w2)")
        self.assertEqual(operation["sources"]["w1"]["name"], "calcw-first")
        self.assertEqual(operation["sources"]["w2"]["name"], "calcw-second")

    def test_interactive_image_calculation_prompts_without_two_images(self) -> None:
        self.window.processing.set_active_target(None, None)
        self.assertTrue(
            self.window.processing.btn_interactive_image_calculation.isEnabled()
        )

        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            self.window.processing.btn_interactive_image_calculation.click()

        information.assert_called_once()
        self.assertEqual(self.window.interactive_xmcd_windows, [])

    def test_xmcd_validates_dimensions_and_interactive_single_images(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 4)), name="xmcd-stack")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 5)), name="xmcd-mismatch")
        )
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)

        with patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            self.window.processing.btn_calculate_xmcd.click()
        self.assertIn("identical dimensions", warning.call_args.args[2])
        self.assertFalse(
            any(
                item.name.startswith("xmcd")
                and item.item_id not in {first_id, second_id}
                for item in self.window.experiment.items()
            )
        )

        matching_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 3, 4)), name="xmcd-stack-2")
        )
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[matching_id].setSelected(True)
        with patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            self.window.processing.btn_interactive_xmcd.click()
        self.assertIn("two single images", warning.call_args.args[2])
        self.assertEqual(self.window.interactive_xmcd_windows, [])

    def test_xmcd_combinations_save_pairs_and_toggle_display(self) -> None:
        data = np.stack(
            [
                np.full((3, 4), 6.0),
                np.full((3, 4), 2.0),
                np.full((3, 4), 3.0),
            ]
        )
        stack = ImageStack.from_xarray(
            xr.DataArray(
                data,
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [500.0, 502.0, 505.0],
                        dims=("z",),
                        attrs={"units": "eV"},
                    ),
                    "y": np.arange(3, dtype=np.float64),
                    "x": np.arange(4, dtype=np.float64),
                },
            ),
            name="comb-source",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )

        self.window.processing.btn_xmcd_combinations.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.name == "xmcdcomb3d"
        )
        self.assertEqual(result.stack.n_images, 3)
        pairs = result.stack.data_array.attrs[
            XMCD_COMBINATION_PAIRS_METADATA_KEY
        ]
        self.assertEqual(
            [pair["z_values"] for pair in pairs],
            [(500.0, 502.0), (500.0, 505.0), (502.0, 505.0)],
        )
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "xmcd_combinations")
        self.assertEqual(operation["pair_count"], 3)
        self.assertEqual(operation["source"]["name"], "comb-source")

        self.window.display_experiment_item(result.item_id)
        display = self.window.stack_display_windows[result.item_id]
        self.assertTrue(display.lbl_combination_pair.isHidden())
        self.window.processing.btn_toggle_comb_metadata.click()
        self.assertFalse(display.lbl_combination_pair.isHidden())
        self.assertEqual(
            display.lbl_combination_pair.text(),
            "XMC(L)D pair: (500, 502) eV",
        )
        display.set_frame(2)
        self.assertEqual(
            display.lbl_combination_pair.text(),
            "XMC(L)D pair: (502, 505) eV",
        )
        # The mean of several pairs is none of them.
        for made in (average_stack(result.stack), bin_stack(result.stack, (3, 1, 1), source_name="pairs")):
            made_id = self.window.add_stack_to_experiment(made)
            self.window.display_experiment_item(made_id)
            self.assertTrue(self.window.stack_display_windows[made_id].lbl_combination_pair.isHidden())
        self.window.processing.btn_toggle_comb_metadata.click()
        self.assertTrue(display.lbl_combination_pair.isHidden())

    def test_xmcd_within_a_stack_names_the_images_used(self) -> None:
        # The user (2026-12-13): "In calculated xmcd from a stack of two
        # images the file name_xmcd does not have the source waves w1, w2
        # used for calculation".
        values = {"plus": 8.0, "minus": 2.0, "third": 4.0}
        ids = [
            self.window.add_stack_to_experiment(ImageStack(np.full((1, 3, 4), value), name=name))
            for name, value in values.items()
        ]

        def made(action):
            before = {item.item_id for item in self.window.experiment.items()}
            action()
            [item] = [
                item for item in self.window.experiment.items()
                if item.item_id not in before and item.kind != "backup"
            ]
            return item

        def select(item):
            self.window.workspace.data_tree.setCurrentItem(self.window.workspace._browser_items[item.item_id])

        def front(item):
            self.window.display_experiment_item(item.item_id)
            self.window._set_active_window(item.item_id)
            select(item)

        def of(result):
            record = result.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            return record, float(result.stack.data[0, 0, 0])

        pair = made(lambda: self.window.make_stack_from_selected(ids[:2]))
        front(pair)
        result = made(self.window.calculate_selected_xmcd)
        self.assertEqual(result.name, f"{pair.name}_xmcd")
        record, value = of(result)
        self.assertAlmostEqual(value, (8.0 - 2.0) / (8.0 + 2.0))
        self.assertEqual((record["w1"]["images"], record["w1"]["paths"]), (["plus"], ["root/plus"]))
        self.assertEqual((record["w2"]["images"], record["w2"]["paths"]), (["minus"], ["root/minus"]))
        self.assertIn("w1 = plus, w2 = minus", self.window.statusBar().currentMessage())
        # History, below the Data Browser, says it, and of which stack.
        self.window.workspace.reveal_node("dataset", result.item_id)
        self.window.workspace._update_preview()
        history = self.window.workspace.history_text.toPlainText()
        self.assertIn(f"1. two_layer_xmcd [calculate_averaged_xmcd] of root/{pair.name}", history)
        self.assertIn("'images': ['plus']", history)
        self.assertIn("'paths': ['root/minus']", history)
        # The names go with the layers: flipped, w1 is the other image.
        front(pair)
        self.window.processing.btn_flip_stack.click()
        record, value = of(made(self.window.calculate_selected_xmcd))
        self.assertAlmostEqual(value, (2.0 - 8.0) / (2.0 + 8.0))
        self.assertEqual((record["w1"]["images"], record["w2"]["images"]), (["minus"], ["plus"]))
        # The other ways within a stack.
        three = made(lambda: self.window.make_stack_from_selected(ids))
        select(three)
        record, _value = of(made(self.window.processing.btn_split_stack_xmcd.click))
        self.assertEqual((record["w1"]["images"], record["w2"]["images"]), (["plus", "minus"], ["third"]))
        select(three)
        with (
            patch("PyQt6.QtWidgets.QInputDialog.getInt", return_value=(1, True)),
            patch("pyathina.app_xmcd.random_sample_xmcd_indices", return_value=([2], [0], 5)),
        ):
            record, _value = of(made(self.window.processing.btn_random_sample_xmcd.click))
        self.assertEqual((record["w1"]["images"], record["w2"]["images"]), (["third"], ["plus"]))
        select(three)
        result = made(self.window.processing.btn_xmcd_combinations.click)
        record, _value = of(result)
        self.assertEqual(record["layers"]["images"], ["plus", "minus", "third"])
        pairs = result.stack.data_array.attrs[XMCD_COMBINATION_PAIRS_METADATA_KEY]
        for layer, pair_of in zip(result.stack.data, pairs):
            first, second = (values[record["layers"]["images"][index]] for index in pair_of["source_layers"])
            self.assertAlmostEqual(float(layer[0, 0]), (first - second) / (first + second))
        # A stack that does not know its images: its own layers.
        plain = self.window.experiment.get(
            self.window.add_stack_to_experiment(ImageStack(np.ones((2, 3, 4)), name="plain"))
        )
        front(plain)
        record, _value = of(made(self.window.calculate_selected_xmcd))
        self.assertEqual((record["w1"]["images"], record["w2"]["images"]), (["plain[0]"], ["plain[1]"]))
        self.assertNotIn("paths", record["w1"])

    def test_split_stack_xmcd_saves_layer_provenance(self) -> None:
        stack = ImageStack.from_xarray(
            xr.DataArray(
                np.stack(
                    [
                        np.full((2, 3), value, dtype=np.float64)
                        for value in (8.0, 10.0, 12.0, 2.0, 4.0)
                    ]
                ),
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [100.0, 110.0, 120.0, 130.0, 140.0],
                        dims=("z",),
                        attrs={"units": "eV"},
                    ),
                    "y": np.arange(2, dtype=np.float64),
                    "x": np.arange(3, dtype=np.float64),
                },
            ),
            name="split-source",
            source_path="/data/split.h5",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )

        self.window.processing.btn_split_stack_xmcd.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "split stack xmcd"
        )
        np.testing.assert_allclose(
            result.stack.data,
            (10.0 - 3.0) / 13.0,
        )
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "split_stack_xmcd")
        self.assertEqual(operation["source"]["item_id"], source_id)
        self.assertEqual(operation["w1"]["indices"], [0, 1, 2])
        self.assertEqual(operation["w2"]["indices"], [3, 4])
        self.assertEqual(operation["w1"]["z_values"], [100.0, 110.0, 120.0])
        self.assertEqual(operation["w2"]["z_values"], [130.0, 140.0])
        self.assertEqual(operation["overlap_indices"], [])

    def test_random_sample_xmcd_records_seed_samples_and_overlap(self) -> None:
        stack = ImageStack(
            np.arange(10 * 2 * 3, dtype=np.float64).reshape(10, 2, 3),
            name="random-source",
            source_path="/data/random.h5",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )
        with patch(
            "PyQt6.QtWidgets.QInputDialog.getInt",
            return_value=(6, True),
        ), patch(
            "pyathina.app_xmcd.random_sample_xmcd_indices",
            return_value=(
                [0, 1, 2, 3, 4, 5],
                [4, 5, 6, 7, 8, 9],
                12345,
            ),
        ):
            self.window.processing.btn_random_sample_xmcd.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "random sample xmcd"
        )
        expected_w1 = np.mean(stack.data[[0, 1, 2, 3, 4, 5]], axis=0)
        expected_w2 = np.mean(stack.data[[4, 5, 6, 7, 8, 9]], axis=0)
        expected = (expected_w1 - expected_w2) / (
            expected_w1 + expected_w2
        )
        np.testing.assert_allclose(result.stack.data[0], expected)
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "random_sample_xmcd")
        self.assertEqual(operation["sample_size"], 6)
        self.assertEqual(operation["random_seed"], 12345)
        self.assertEqual(
            operation["sampling_mode"],
            "independent_without_replacement",
        )
        self.assertEqual(operation["overlap_indices"], [4, 5])
        self.assertEqual(operation["overlap_count"], 2)
        self.assertEqual(operation["w1"]["count"], 6)
        self.assertEqual(operation["w2"]["count"], 6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "random-xmcd.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "random sample xmcd"
        )
        restored_operation = restored.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(restored_operation["random_seed"], 12345)
        self.assertEqual(restored_operation["overlap_indices"], [4, 5])
        self.assertEqual(
            restored_operation["source"]["system_path"],
            "/data/random.h5",
        )

    def test_xmcd_combinations_warns_above_one_hundred_layers(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((16, 2, 3)), name="large-combinations")
        )
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[source_id]
        )

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            self.window.processing.btn_xmcd_combinations.click()

        question.assert_called_once()
        self.assertIn("120 layers", question.call_args.args[2])
        self.assertFalse(
            any(
                item.kind == "xmcd combinations"
                for item in self.window.experiment.items()
            )
        )

    def test_xmld_fit_can_be_aborted_without_creating_maps(self) -> None:
        rng = np.random.default_rng(2)
        data = 3.0 + rng.normal(0.0, 0.1, (13, 60, 60))
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="slow-angular-series")
        )
        before = len(self.window.experiment.items())
        settings = {
            "first_angle_degrees": -90.0,
            "angle_step_degrees": 15.0,
            "fit_function": "K0 + K1*cos(x + K2)",  # iterative path
            "constraints": "K1>1e-3",
            "multiple_initial_values": False,
            "initial_guesses_text": "0",
            "num_workers": 2,
        }
        with (
            patch.object(
                self.window.workspace,
                "selected_item_ids",
                return_value=[source_id],
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.exec",
                return_value=QDialog.DialogCode.Accepted,
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.settings",
                return_value=settings,
            ),
        ):
            self.window.fit_selected_xmld_map()
        progress = self.window._xmld_fit_progress
        self.assertIsNotNone(progress)
        abort_button = progress.findChild(QPushButton)
        self.assertEqual(abort_button.text(), "Abort")
        abort_button.click()
        self.assertTrue(self.window._xmld_fit_worker.cancel_requested)
        deadline = time.monotonic() + 30.0
        while (
            self.window._xmld_fit_thread is not None
            and time.monotonic() < deadline
        ):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.window._xmld_fit_thread)
        self.assertEqual(len(self.window.experiment.items()), before)
        self.assertTrue(self.window.processing.btn_fit_xmld.isEnabled())
        self.assertIn("aborted", self.window.statusBar().currentMessage())

    def test_closing_progress_after_success_is_not_an_abort(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [np.full((4, 4), 2.0 + np.sin(2.0 * (a + 0.1))) for a in angles]
        )
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="quick-angular-series")
        )
        settings = {
            "first_angle_degrees": -90.0,
            "angle_step_degrees": 30.0,
            "fit_function": "K0 + K1*sin(2*(x + K2))",
            "constraints": "K1>1e-3\nK2>-pi/2\nK2<=pi/2",
            "multiple_initial_values": False,
            "initial_guesses_text": "0",
            "num_workers": 1,
        }
        with (
            patch.object(
                self.window.workspace,
                "selected_item_ids",
                return_value=[source_id],
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.exec",
                return_value=QDialog.DialogCode.Accepted,
            ),
            patch(
                "pyathina.app_xmld.XMLDFitDialog.settings",
                return_value=settings,
            ),
        ):
            self.window.fit_selected_xmld_map()
        deadline = time.monotonic() + 30.0
        while (
            self.window._xmld_fit_thread is not None
            and time.monotonic() < deadline
        ):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.window._xmld_fit_thread)
        self.assertNotIn("Abort", self.window.statusBar().currentMessage())
        self.assertTrue(
            any(
                item.name == "quick-angular-series_xmld_phase"
                for item in self.window.experiment.items()
            )
        )
        for window in list(self.window.xmld_fit_windows):
            window.close()

    def _saved_xmld_fit(self):
        """An XMLD fit of a 2 x 3 stack saved as maps (fit id fit-123): the
        signal largest at 0.25 rad everywhere, an offset of its own at each
        pixel."""
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        offsets = 5.0 + 0.1 * np.arange(6.0).reshape(2, 3)
        data = np.stack(
            [offsets + 1.5 * np.cos(2.0 * (angle - 0.25)) for angle in angles]
        )
        source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="angular-series", source_path="/data/xmld.h5")
        )
        result = fit_xmld_map(data, angles, num_workers=2)
        self.window._capture_xmld_fit_source(self.window.experiment.get(source_id))
        self.window._xmld_fit_settings = {
            "fit_function": "K0 + K1*cos(2*(x - K2))",
            "constraints": "K1>1e-3\nK2>-pi/2\nK2<=pi/2",
            "first_angle_degrees": -90.0,
            "angle_step_degrees": 30.0,
            "angles_degrees": np.rad2deg(angles).tolist(),
            "angle_list": False,
            "num_workers": 2,
            "fit_id": "fit-123",
        }

        self.window._on_xmld_fit_finished(result)
        return source_id, data, angles

    def _xmld_output(self, name: str):
        return next(i for i in self.window.experiment.items() if i.name == name)

    def test_xmld_fit_saves_linked_maps_and_provenance(self) -> None:
        source_id, _data, _angles = self._saved_xmld_fit()

        outputs = [
            item
            for item in self.window.experiment.items()
            if item.kind in {"xmld fit map", "xmld fit quality"}
        ]
        self.assertEqual(len(outputs), 5)
        self.assertEqual(
            {item.name for item in outputs},
            {
                "angular-series_xmld_offset",
                "angular-series_xmld_amplitude",
                "angular-series_xmld_angle",
                "angular-series_xmld_chisq",
                "angular-series_xmld_success",
            },
        )
        operations = [
            item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            for item in outputs
        ]
        self.assertTrue(
            all(operation["fit_id"] == "fit-123" for operation in operations)
        )
        self.assertTrue(
            all(
                operation["source"]["item_id"] == source_id
                for operation in operations
            )
        )
        angle_map = next(
            item
            for item in outputs
            if item.name.endswith("_xmld_angle")
        )
        np.testing.assert_allclose(angle_map.stack.data, np.rad2deg(0.25), atol=1e-5)
        self.assertEqual(angle_map.stack.data_array.attrs["units"], "deg")
        self.assertEqual(angle_map.stack.data_array.attrs["quantity"], "XMLD angle")
        # The answer the fit was made with, on every map of it.
        self.assertEqual({operation["signal_at_angle"] for operation in operations}, {"largest"})
        self.assertFalse(any("fov_rotation_degrees" in operation for operation in operations))
        # Inspection opens only on request, via "Inspect XMLD fit".
        self.assertEqual(self.window.xmld_fit_windows, [])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xmld-fit.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored_angle = next(
            item
            for item in self.window.experiment.items()
            if item.name == "angular-series_xmld_angle"
        )
        restored_operation = restored_angle.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(restored_operation["fit_id"], "fit-123")
        self.assertEqual(
            restored_operation["fit_function"],
            "K0 + K1*cos(2*(x - K2))",
        )
        self.assertEqual(restored_operation["signal_at_angle"], "largest")
        self.assertFalse(restored_operation["angle_list"])
        self.assertEqual(
            restored_operation["source"]["system_path"],
            "/data/xmld.h5",
        )
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[restored_angle.item_id]
        )
        self.window.processing.btn_inspect_xmld.click()
        self.assertEqual(len(self.window.xmld_fit_windows), 1)
        self.assertIn("K2 = ", self.window.xmld_fit_windows[0].line.text())

    def test_cursor_a_finds_the_pixel_of_the_fit_after_a_crop(self) -> None:
        # The place was looked up in the stack as it is now: cropped with the
        # fit open, it gave the fit of another pixel (2026-12-22).
        source_id, data, _angles = self._saved_xmld_fit()
        angle_map = self._xmld_output("angular-series_xmld_angle")
        self.window.workspace.select_datasets([angle_map.item_id])
        self.window.inspect_saved_xmld_fit()
        [fit_window] = self.window.xmld_fit_windows
        source = self.window.experiment.get(source_id)
        cropped = ImageStack.from_xarray(
            source.stack.data_array.isel(x=slice(1, None)), name=source.name
        )
        self.window.experiment.update_stack(source_id, cropped, update_name=False)
        cursor = fit_window.display._info_cursor
        cursor.column, cursor.row = 2, 1
        cursor.refresh()
        self.assertEqual((fit_window.row, fit_window.column), (1, 2))
        np.testing.assert_array_equal(fit_window.data_curve.yData, data[:, 1, 2])

    def test_inspect_xmld_fit_follows_cursor_a_and_saves_the_pixel(self) -> None:
        source_id, data, angles = self._saved_xmld_fit()
        experiment = self.window.experiment
        angle_map = self._xmld_output("angular-series_xmld_angle")
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[angle_map.item_id])
        self.window.processing.btn_inspect_xmld.click()

        # Cursor A on the angle map (its window opened for it) and the
        # Interactive fit window.
        [fit_window] = self.window.xmld_fit_windows
        display = self.window.stack_display_windows[angle_map.item_id]
        self.assertIs(fit_window.display, display)
        self.assertEqual(fit_window.windowTitle(), "Interactive fit of angular-series")
        cursor = display._info_cursor
        self.assertTrue(cursor.is_shown())
        cursor.column, cursor.row = 2, 1
        cursor.refresh()
        self.assertEqual((fit_window.row, fit_window.column), (1, 2))
        self.assertTrue(fit_window.line.text().startswith("p 2, q 1   ·   K0 = "))
        np.testing.assert_array_equal(fit_window.data_curve.yData, data[:, 1, 2])

        # Save: the points and the curve, with where the fit comes from.
        fit_window.btn_save.click()
        points = self._xmld_output("angular-series_p2_q1_data")
        curve = self._xmld_output("angular-series_p2_q1_fit")
        np.testing.assert_array_equal(points.profile.values, data[:, 1, 2])
        np.testing.assert_allclose(
            points.profile.coords["angle"].values, np.rad2deg(angles)
        )
        self.assertEqual(points.profile.coords["angle"].attrs["units"], "deg")
        self.assertEqual(curve.profile.size, 256)
        record = points.profile.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["operation"], "xmld_pixel_fit")
        self.assertEqual(record["saved"], "measured points")
        self.assertEqual(record["fit_id"], "fit-123")
        self.assertEqual(record["source"]["item_id"], source_id)
        self.assertEqual(
            record["source"]["data_browser_path"], experiment.item_path(source_id)
        )
        self.assertEqual(record["source"]["system_path"], "/data/xmld.h5")
        self.assertEqual(record["fitted_dataset"], experiment.item_path(source_id))
        self.assertEqual(len(record["fit_maps"]), 5)
        self.assertIn(experiment.item_path(angle_map.item_id), record["fit_maps"])
        self.assertEqual(record["fit_function"], "K0 + K1*cos(2*(x - K2))")
        self.assertEqual(record["signal_at_angle"], "largest")
        self.assertNotIn("fov_rotation_degrees", record)
        self.assertEqual(record["constraints"], "K1>1e-3\nK2>-pi/2\nK2<=pi/2")
        np.testing.assert_allclose(record["angles_degrees"], np.rad2deg(angles))
        self.assertEqual((record["pixel"]["p"], record["pixel"]["q"]), (2, 1))
        self.assertEqual(record["pixel"]["x"], 2.0)
        coefficients = record["coefficients"]
        self.assertAlmostEqual(coefficients["K0"], 5.5, places=6)
        self.assertAlmostEqual(coefficients["K1"], 1.5, places=6)
        self.assertAlmostEqual(coefficients["K2"], 0.25, places=6)
        self.assertAlmostEqual(record["K2_degrees"], np.rad2deg(0.25), places=4)
        self.assertLess(record["chi_square"], 1e-12)
        self.assertTrue(record["fit_success"])
        curve_record = curve.profile.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(curve_record["saved"], "fitted curve")
        x = np.deg2rad(curve.profile.coords["angle"].values)
        self.assertAlmostEqual(x[0], angles[0])
        self.assertAlmostEqual(x[-1], angles[-1])
        np.testing.assert_allclose(
            curve.profile.values,
            coefficients["K0"]
            + coefficients["K1"] * np.cos(2.0 * (x - coefficients["K2"])),
        )

        # Closing the window removes the cursor.
        fit_window.close()
        self.app.processEvents()
        self.assertEqual(self.window.xmld_fit_windows, [])
        self.assertFalse(cursor.is_shown())

        # Removing the cursor (the × of its bar) closes the window.
        self.window.processing.btn_inspect_xmld.click()
        self.assertEqual(len(self.window.xmld_fit_windows), 1)
        self.assertTrue(cursor.is_shown())
        cursor.bar.close_requested.emit()
        self.app.processEvents()
        self.assertEqual(self.window.xmld_fit_windows, [])

        # So does closing the image window.
        self.window.processing.btn_inspect_xmld.click()
        self.assertEqual(len(self.window.xmld_fit_windows), 1)
        display.close()
        self.app.processEvents()
        self.assertEqual(self.window.xmld_fit_windows, [])

        # The saved points and curve keep it all in an experiment file.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pixel-fit.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored = self._xmld_output("angular-series_p2_q1_fit").profile
        restored_record = restored.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(restored_record["fit_id"], "fit-123")
        self.assertEqual(restored_record["pixel"], curve_record["pixel"])
        self.assertEqual(restored_record["coefficients"], coefficients)
        np.testing.assert_array_equal(restored.values, curve.profile.values)

    def test_inspect_xmld_fit_reads_only_the_maps_as_the_fit_saved_them(self) -> None:
        # A saved view of the K2 map keeps the fit's record. It was taken
        # for the K2 map, and the inspection stopped ("all input arrays must
        # have the same shape"). A map changed in place was read with its
        # new values. Both still tell which fit the user means.
        self._saved_xmld_fit()
        angle_map = self._xmld_output("angular-series_xmld_angle")
        display = self.window.display_experiment_item(angle_map.item_id)
        display.viewer.plot.vb.setRange(
            xRange=(0.6, 2.4), yRange=(-0.4, 0.4), padding=0.0
        )
        self.app.processEvents()
        self.window._save_current_view(angle_map.item_id)
        view = self._xmld_output("angular-series_xmld_angle_view")
        self.assertLess(view.stack.data.size, angle_map.stack.data.size)
        display.close()
        self.app.processEvents()
        [entry] = self.window._available_xmld_fits().values()
        self.assertEqual(len(entry["maps"]), 5)
        self.assertNotIn(view, entry["maps"])
        self.assertIn(view, entry["items"])

        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[view.item_id])
        with patch("pyathina.app_xmld.QMessageBox.warning") as warning, patch(
            "PyQt6.QtWidgets.QInputDialog.getItem"
        ) as chooser:
            self.window.processing.btn_inspect_xmld.click()
        warning.assert_not_called()
        chooser.assert_not_called()
        [fit_window] = self.window.xmld_fit_windows
        self.assertEqual(fit_window.result.coefficients.shape, (3, 2, 3))
        np.testing.assert_allclose(fit_window.result.coefficients[2], 0.25, atol=1e-6)
        fit_window.close()
        fit_window.display.close()
        self.app.processEvents()

        # The angle map filtered in place: its backup keeps the fit's values.
        self.window.display_experiment_item(angle_map.item_id)
        self.window._set_active_window(angle_map.item_id)
        with patch("pyathina.app_image_operations.ImageFilterDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "median"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_filter_image.click()
        angle_map.stack.data_array.values[0, 0, 0] = 77.0  # surely changed
        self.assertIsNotNone(self.window.experiment.backup_for(angle_map.item_id))
        tree.setCurrentItem(self.window.workspace._browser_items[angle_map.item_id])
        with patch("pyathina.app_xmld.QMessageBox.warning") as warning, patch(
            "PyQt6.QtWidgets.QInputDialog.getItem"
        ) as chooser:
            self.window.processing.btn_inspect_xmld.click()
        warning.assert_not_called()
        chooser.assert_not_called()
        [fit_window] = self.window.xmld_fit_windows
        np.testing.assert_allclose(fit_window.result.coefficients[2], 0.25, atol=1e-6)

    def test_inspect_xmld_fit_uses_the_image_in_front_or_asks(self) -> None:
        source_id, _data, _angles = self._saved_xmld_fit()
        source_display = self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id, source_display)
        self.window.workspace.data_tree.clearSelection()
        with patch("PyQt6.QtWidgets.QInputDialog.getItem") as chooser:
            self.window.processing.btn_inspect_xmld.click()
            # Again: the same window, not a second one.
            self.window.processing.btn_inspect_xmld.click()
        chooser.assert_not_called()
        [fit_window] = self.window.xmld_fit_windows
        self.assertIs(fit_window.display, source_display)
        self.assertTrue(source_display._info_cursor.is_shown())

        # No image of the fit in front and nothing selected: athina asks.
        source_display.close()
        self.app.processEvents()
        self.assertEqual(self.window.xmld_fit_windows, [])
        self.window.workspace.data_tree.clearSelection()
        with patch(
            "PyQt6.QtWidgets.QInputDialog.getItem",
            return_value=(
                "angular-series | fit fit-123 | K0 + K1*cos(2*(x - K2))",
                True,
            ),
        ) as chooser:
            self.window.processing.btn_inspect_xmld.click()
        chooser.assert_called_once()
        [fit_window] = self.window.xmld_fit_windows
        angle_map = self._xmld_output("angular-series_xmld_angle")
        self.assertIs(
            fit_window.display, self.window.stack_display_windows[angle_map.item_id]
        )

    def test_xmld_dialog_fits_at_the_angles_of_the_light(self) -> None:
        # The light's angles in the lab, as they are, whatever the FoVRot:
        # until 1.33 it was added to them, which puts no map in the image's
        # frame (the camera's image is mirrored). Now it turns the stack. No
        # initial values to choose: the fit needs none.
        dialog = XMLDFitDialog(self._angle_stack(np.arange(-90.0, 91.0, 30.0)))
        try:
            dialog.spin_fov_rotation.setValue(12.5)
            np.testing.assert_allclose(dialog.fit_angles(), np.arange(-90.0, 91.0, 30.0))
            settings = dialog.settings()
            self.assertEqual(settings["lab_turn"].fov_rotation, 12.5)
            self.assertNotIn("fov_rotation_degrees", settings)
            np.testing.assert_allclose(settings["angles_degrees"], np.arange(-90.0, 91.0, 30.0))
            dialog.chk_angle_list.setChecked(True)
            dialog.edit_angle_list.setText("0, 10, 20, 30, 40, 50, 70")
            np.testing.assert_allclose(dialog.fit_angles(), [0, 10, 20, 30, 40, 50, 70])
            labels = [label.text() for label in dialog.findChildren(QLabel)]
            self.assertIn("Constraints", labels)
            self.assertNotIn("ATH_Constraints", labels)
            self.assertFalse(hasattr(dialog, "chk_multiple_initial_values"))
            self.assertNotIn("multiple_initial_values", settings)
        finally:
            dialog.close()

    def test_xmld_dialog_fit_angles_line_is_not_cut_off_on_the_mac(self) -> None:
        # The user's dialog: angles from -77 in steps of 30. On the Mac,
        # form fields keep the width they ask for; the wrapped
        # label asked for two short lines but got one line's height, so the
        # text was cut off at the top and bottom.
        class MacForms(QProxyStyle):
            def styleHint(self, hint, option=None, widget=None, returnData=None):
                if hint == QStyle.StyleHint.SH_FormLayoutFieldGrowthPolicy:
                    return QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint.value
                return super().styleHint(hint, option, widget, returnData)

        for style in (None, MacForms(QStyleFactory.create("Fusion"))):
            dialog = XMLDFitDialog(self._angle_stack(np.arange(-90.0, 91.0, 30.0)))
            try:
                if style is not None:
                    dialog.setStyle(style)
                dialog.spin_first_angle.setValue(-77.0)
                dialog.show()
                self.app.processEvents()
                label = dialog.label_fit_angles
                self.assertEqual(
                    label.text(), "-77, -47, -17, 13, 43, 73, 103° (7 angles)"
                )
                self.assertGreaterEqual(
                    label.height(), label.heightForWidth(label.width())
                )
                # One line: the dialog is wide enough for all of it.
                self.assertEqual(
                    label.heightForWidth(label.width()),
                    label.heightForWidth(10_000),
                )
                self.assertEqual(dialog.width(), 620)  # never wider
            finally:
                dialog.close()
                dialog.deleteLater()

    @staticmethod
    def _angle_stack(angles_degrees, values=None, name="angles"):
        angles_degrees = np.asarray(angles_degrees, dtype=np.float64)
        data = (
            np.ones((angles_degrees.size, 2, 3))
            if values is None
            else np.asarray(values, dtype=np.float64)
        )
        array = xr.DataArray(
            data,
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(angles_degrees, dims=("z",), attrs={"units": "deg"}),
                "y": np.arange(data.shape[1], dtype=np.float64),
                "x": np.arange(data.shape[2], dtype=np.float64),
            },
        )
        return ImageStack.from_xarray(array, name=name)

    def test_xmld_dialog_lists_uneven_angles_one_by_one(self) -> None:
        # Evenly spaced angles: first angle and step. Uneven ones are listed
        # (first angle and the mean step replaced them with even ones).
        even = XMLDFitDialog(self._angle_stack(np.arange(-90.0, 91.0, 30.0)))
        uneven = XMLDFitDialog(self._angle_stack([0.0, 45.0, 60.0, 90.0, 135.0, 180.0]))
        try:
            self.assertFalse(even.chk_angle_list.isChecked())
            np.testing.assert_allclose(even.settings()["angles_degrees"], np.arange(-90.0, 91.0, 30.0))
            self.assertTrue(uneven.chk_angle_list.isChecked())
            self.assertEqual(uneven.edit_angle_list.cursorPosition(), 0)
            self.assertFalse(uneven.spin_first_angle.isEnabled())
            np.testing.assert_allclose(uneven.settings()["angles_degrees"], [0, 45, 60, 90, 135, 180])
            self.assertIn("6 angles", uneven.label_fit_angles.text())
            uneven.chk_angle_list.setChecked(False)
            np.testing.assert_allclose(uneven.settings()["angles_degrees"], 36.0 * np.arange(6))
            uneven.chk_angle_list.setChecked(True)
            uneven.edit_angle_list.setText("0, 45, 60, 90, 135")
            self.assertIn("6 needed, 5 given", uneven.label_fit_angles.text())
            with patch("pyathina.operation_dialogs.QMessageBox.warning") as warning:
                uneven.accept()
            warning.assert_called_once()
            self.assertNotEqual(uneven.result(), QDialog.DialogCode.Accepted)
        finally:
            even.close()
            uneven.close()

    def test_xmld_fit_uses_the_uneven_angles_of_the_stack(self) -> None:
        angles = np.array([0.0, 45.0, 60.0, 90.0, 135.0, 180.0])
        values = np.stack(
            [np.full((2, 3), 5.0 + 1.5 * np.cos(2.0 * (np.deg2rad(a) - 0.25))) for a in angles]
        )
        source_id = self.window.add_stack_to_experiment(
            self._angle_stack(angles, values, name="uneven-angles")
        )
        with (
            patch.object(self.window.workspace, "selected_item_ids", return_value=[source_id]),
            patch("pyathina.app_xmld.XMLDFitDialog.exec", return_value=QDialog.DialogCode.Accepted),
        ):
            self.window.fit_selected_xmld_map()
        deadline = time.monotonic() + 30.0
        while self.window._xmld_fit_thread is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        angle_map = next(
            item for item in self.window.experiment.items()
            if item.name == "uneven-angles_lab_xmld_angle"
        )
        np.testing.assert_allclose(angle_map.stack.data, np.rad2deg(0.25), atol=1e-8)
        for window in list(self.window.xmld_fit_windows):
            window.close()

    def test_average_single_image_does_nothing(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="single")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        before_ids = [
            item.item_id for item in self.window.experiment.items()
        ]

        self.assertFalse(
            self.window.processing.btn_average_stack.isEnabled()
        )
        self.window.average_experiment_item(item_id)

        self.assertEqual(
            [item.item_id for item in self.window.experiment.items()],
            before_ids,
        )

    def test_average_stack_saves_image_and_provenance(self) -> None:
        folder = self.window.experiment.create_folder("Averages")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(3 * 2 * 4, dtype=np.float64).reshape(3, 2, 4),
            name="scan",
            source_path="/source/scan.dat",
        )
        stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY] = [
            "first",
            "second",
            "third",
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)

        self.window.processing.btn_average_stack.click()
        self.window.workspace.average_item_requested.emit(source_id)

        averages = [
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.kind == "average"
        ]
        self.assertEqual(
            [item.name for item in averages],
            ["scan_avg", "scan_avg_0"],
        )
        np.testing.assert_allclose(
            averages[0].stack.data[0],
            np.mean(stack.data, axis=0),
        )
        self.assertEqual(
            averages[0].stack.data_array.attrs[
                STACKED_IMAGES_METADATA_KEY
            ],
            ["first", "second", "third"],
        )
        operation = averages[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "average_stack")
        self.assertEqual(operation["source"]["item_id"], source_id)
        self.assertEqual(
            operation["source"]["data_browser_path"],
            "root/Averages/scan",
        )
        self.assertEqual(
            averages[0].stack.data_array.attrs[
                LIST_OF_OPERATIONS_METADATA_KEY
            ],
            ["average_stack"],
        )

    def test_flip_stack_is_in_place_and_reverses_layer_metadata(self) -> None:
        stack = ImageStack(
            np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 2, 3),
            name="flip",
        ).with_linear_axis_ranges(z_range=(10.0, 40.0))
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            "first",
            "second",
            "third",
            "fourth",
        ]
        stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY] = [
            "previous_operation"
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.processing.btn_flip_stack.click()

        self.assertEqual(len(self.window.experiment), 1)
        item = self.window.experiment.get(item_id)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        np.testing.assert_array_equal(item.stack.data, stack.data[::-1])
        np.testing.assert_allclose(item.stack.z_coords, stack.z_coords[::-1])
        self.assertEqual(
            item.stack.data_array.attrs[STACKED_DATA_METADATA_KEY],
            ["fourth", "third", "second", "first"],
        )
        self.assertEqual(
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["previous_operation", "reverse_stack"],
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["function"], "reverse_stack")

    def test_rotate_axes_turns_every_chunk(self) -> None:
        # With as many rows as columns only the chunk shown was turned, and
        # the axes of all.
        data = np.arange(3 * 2 * 4 * 4, dtype=np.float64).reshape(3, 2, 4, 4)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="run"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        with patch("PyQt6.QtWidgets.QInputDialog.getItem", return_value=("YXZ  (new X=Y, Y=X, Z=Z)", True)):
            self.window.processing.btn_rotate_axes.click()
        result = self.window.experiment.get(item_id).full_stack.data
        np.testing.assert_array_equal(result, data.transpose(0, 1, 3, 2))

    def test_rotate_axes_is_in_place_and_records_provenance(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4),
            name="volume",
            source_path="/source/volume.h5",
        ).with_linear_axis_ranges(
            x_range=(10.0, 13.0),
            y_range=(20.0, 24.0),
            z_range=(100.0, 110.0),
            axis_labels={"x": "sample x", "y": "sample y", "z": "energy"},
            axis_units={"x": "um", "y": "nm", "z": "eV"},
        )
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            "layer 0",
            "layer 1",
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch(
            "PyQt6.QtWidgets.QInputDialog.getItem",
            return_value=("XZY  (new X=X, Y=Z, Z=Y)", True),
        ):
            self.window.processing.btn_rotate_axes.click()

        item = self.window.experiment.get(item_id)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        np.testing.assert_array_equal(
            item.stack.data,
            stack.data.transpose(1, 0, 2),
        )
        np.testing.assert_allclose(item.stack.x_coords, stack.x_coords)
        np.testing.assert_allclose(item.stack.y_coords, stack.z_coords)
        np.testing.assert_allclose(item.stack.z_coords, stack.y_coords)
        self.assertEqual(item.stack.axis_units("y"), "eV")
        self.assertEqual(item.stack.axis_units("z"), "nm")
        self.assertNotIn(
            STACKED_DATA_METADATA_KEY,
            item.stack.data_array.attrs,
        )
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "rotate_axes")
        self.assertEqual(operation["permutation"], "XZY")
        self.assertEqual(
            operation["mapping"],
            {"new_x": "x", "new_y": "z", "new_z": "y"},
        )
        self.assertEqual(operation["source_shape"], [2, 3, 4])
        self.assertEqual(operation["result_shape"], [3, 2, 4])
        self.assertEqual(
            operation["archived_source_layer_metadata"][
                STACKED_DATA_METADATA_KEY
            ],
            ["layer 0", "layer 1"],
        )
        self.assertEqual(
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["rotate_axes"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rotated.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        restored = next(
            candidate
            for candidate in self.window.experiment.items()
            if candidate.name == "volume" and candidate.kind == "processed"
        )
        restored_operation = restored.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(restored_operation["permutation"], "XZY")
        self.assertEqual(
            restored_operation["archived_source_layer_metadata"][
                STACKED_DATA_METADATA_KEY
            ],
            ["layer 0", "layer 1"],
        )

    def test_rotate_image_from_metadata_is_in_place_and_tracked(self) -> None:
        stack = ImageStack(
            np.arange(1 * 3 * 5, dtype=np.float64).reshape(1, 3, 5),
            name="fov-rotation",
            source_path="/source/fov.dat",
        ).with_linear_axis_ranges(
            x_range=(0.0, 8.0),
            y_range=(0.0, 6.0),
            axis_units={"x": "um", "y": "um"},
        )
        stack.data_array.attrs["FOV Rotation"] = {
            "value": 90.0,
            "units": "degree",
        }
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.processing.btn_rotate_image_from_metadata.click()

        item = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, stack.data)
        self.assertEqual(item.kind, "processed")
        self.assertEqual(item.stack.data.shape, (1, 4, 4))
        np.testing.assert_allclose(np.diff(item.stack.x_coords), 2.0)
        np.testing.assert_allclose(np.diff(item.stack.y_coords), 3.0)
        operation = item.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "rotate_image_from_metadata",
        )
        self.assertEqual(operation["metadata_rotation_degrees"], 90.0)
        self.assertEqual(operation["applied_rotation_degrees"], -90.0)
        self.assertTrue(operation["vertical_flip"])
        self.assertEqual(
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["rotate_image_from_metadata"],
        )

    def test_undo_rotation_undoes_the_rotation_only(self) -> None:
        # It restored the backup, which is from before the first change: what
        # was done before the rotation was lost with it (2026-12-13).
        raw = np.arange(18.0).reshape(2, 3, 3)
        stack = ImageStack(raw.copy(), name="turned")
        stack.data_array.attrs["FoVRot"] = 90.0
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        item = self.window.experiment.get(item_id)
        button = self.window.processing.btn_rotate_image_from_metadata

        button.click()
        self.assertEqual(button.text(), "Undo rotation")
        button.click()
        np.testing.assert_array_equal(item.stack.data, raw)
        self.assertEqual(button.text(), "Rotate (meta)")

        self.window.backup_experiment_item(item_id)
        self.window.flip_active_stack()
        button.click()
        self.assertEqual(button.text(), "Rotate (meta)")
        turned = item.stack.data.copy()
        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as question:
            button.click()
        self.assertIn("was turned already", question.call_args[0][2])
        np.testing.assert_array_equal(item.stack.data, turned)
        self.window.processing.btn_operations_restore.click()
        np.testing.assert_array_equal(item.stack.data, raw)

        # The backup the rotation makes itself is the flipped stack.
        self.window.flip_active_stack()
        button.click()
        self.assertEqual(button.text(), "Undo rotation")
        button.click()
        np.testing.assert_array_equal(item.stack.data, raw[::-1])

    def test_rotate_from_metadata_keeps_the_angles_of_an_angle_map(self) -> None:
        # An XMLD phase map: axes at +89° and -89°, units degrees; FoVRot -13°.
        values = np.where(np.indices((40, 40))[1] < 20, 89.0, -89.0)
        stack = ImageStack(values[np.newaxis], name="phase").with_linear_axis_ranges(
            x_range=(0.0, 3.9), y_range=(0.0, 3.9), axis_units={"x": "um", "y": "um"}
        )
        stack.data_array.attrs["units"] = "deg"
        stack.data_array.attrs["FOV Rotation"] = -13.0
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        self.window.processing.btn_rotate_image_from_metadata.click()

        item = self.window.experiment.get(item_id)
        result = np.asarray(item.stack.data[0])
        np.testing.assert_array_equal(np.unique(result[np.isfinite(result)]), [-89.0, 89.0])
        operation = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(operation["interpolation"], "nearest")
        self.assertIn("map of angles", self.window.statusBar().currentMessage())
        self.assertEqual(item.stack.data_array.attrs["units"], "deg")

    def test_binning_and_resampling_a_map_of_angles(self) -> None:
        from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY as HISTORY
        from pyathina.operation_dialogs import BinningDialog, ResamplingDialog

        values = np.where(np.indices((4, 6))[1] < 3, 89.0, -89.0)[np.newaxis]
        stack = ImageStack(values, name="phase").with_linear_axis_ranges(x_range=(0.0, 5.0), y_range=(0.0, 3.0))
        stack.data_array.attrs["units"] = "deg"
        stack.data_array.attrs[HISTORY] = [{"operation": "xmld_map_fit", "fit_id": "f", "output_quantity": "XMLD phase"}]
        plain = ImageStack(values.copy(), name="contrast")
        # The dialogs say so.
        binning = BinningDialog(stack, self.window)
        self.addCleanup(binning.deleteLater)
        self.assertIn("circular mean", binning.lbl_angles.text())
        self.assertIn("180°", binning.lbl_angles.text())
        self.assertFalse(hasattr(BinningDialog(plain, self.window), "lbl_angles"))
        resampling = ResamplingDialog(stack, self.window)
        self.addCleanup(resampling.deleteLater)
        self.assertEqual(resampling.interpolation_method(), "nearest")
        self.assertFalse(resampling.cmb_method.isEnabled())
        self.assertIn("nearest pixel", resampling.lbl_angles.text())
        # The app bins by circular means and records it.
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        with patch("pyathina.app_image_operations.BinningDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.factors.return_value = (1, 2, 2)
            self.window.processing.btn_bin_image.click()
        binned = next(item for item in self.window.experiment.items() if item.kind == "binned image")
        np.testing.assert_allclose(binned.stack.data[0], [[89.0, 90.0, -89.0]] * 2, atol=1e-9)
        operation = binned.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((operation["mean"], operation["angle_period"]), ("circular", 180.0))
        self.assertIn("circular means over 180°", self.window.statusBar().currentMessage())

    def test_binning_a_map_of_numbers_says_what_its_means_are(self) -> None:
        # The mean of 0 (none) and 2 (a positive domain) is 1, a negative one.
        for record, says in (({"mode": "signed"}, True), (None, False)):
            stack = ImageStack(np.tile([0.0, 2.0], (1, 4, 4)), name="domains" if record else "counts")
            if record:
                stack.data_array.attrs["DomainSegmentation"] = record
            item_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id)
            with patch("pyathina.app_image_operations.BinningDialog") as dialog_type:
                dialog_type.return_value.exec.return_value = QDialog.DialogCode.Accepted
                dialog_type.return_value.factors.return_value = (1, 2, 2)
                self.window.bin_active_image()
            np.testing.assert_array_equal(self.window.experiment.items()[-1].stack.data, np.ones((1, 2, 4)))
            self.assertEqual("map of numbers" in self.window.statusBar().currentMessage(), says)

    def test_image_binning_dialog_saves_px_dataset(self) -> None:
        stack = ImageStack(
            np.arange(4 * 6 * 8, dtype=np.float64).reshape(4, 6, 8),
            name="pixels",
        )
        stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY] = [
            "previous_operation"
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app_image_operations.BinningDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.factors.return_value = (2, 3, 4)
            self.window.processing.btn_bin_image.click()

        binned = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "binned image"
        )
        self.assertEqual(binned.name, "pixels_px")
        self.assertEqual(binned.stack.data.shape, (2, 2, 2))
        self.assertEqual(
            binned.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["previous_operation", "bin_stack"],
        )
        operation = binned.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["factors"], {"x": 4, "y": 3, "z": 2})

    def test_averages_of_angles_say_that_they_are_circular(self) -> None:
        # As Binning: in the history and in the status bar.
        stack = ImageStack(np.stack([np.full((6, 7), 89.0), np.full((6, 7), -89.0)]), name="axes")
        stack.data_array.attrs["units"] = "deg"
        stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
            {"operation": "xmld_map_fit", "output_quantity": "XMLD angle"}
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        def said(item) -> str:
            record = item.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual((record["mean"], record["angle_period"]), ("circular", 180.0))
            return self.window.statusBar().currentMessage()

        self.window.average_active_stack()
        average = next(item for item in self.window.experiment.items() if item.kind == "average")
        np.testing.assert_allclose(average.stack.data, 90.0)
        self.assertIn("a map of angles: circular means over 180°", said(average))
        with patch("pyathina.app_image_operations.ImageFilterDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "average"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.filter_active_image()
        self.assertIn("circular means over 180°", said(self.window.experiment.get(item_id)))

    def test_image_resampling_dialog_saves_resampled_dataset(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4),
            name="sample",
        ).with_linear_axis_ranges(
            x_range=(1.0, 4.0),
            y_range=(2.0, 6.0),
            z_range=(10.0, 20.0),
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app_image_operations.ResamplingDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.target_shape.return_value = (3, 5, 7)
            dialog.interpolation_method.return_value = "cubic"
            self.window.processing.btn_resample_image.click()

        result = next(
            item
            for item in self.window.experiment.items()
            if item.kind == "resampled image"
        )
        self.assertEqual(result.name, "sample_resampled")
        self.assertEqual(result.stack.data.shape, (3, 5, 7))
        self.assertEqual(
            result.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["resample_stack"],
        )
        operation = result.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["interpolation"], "cubic")
        np.testing.assert_allclose(
            [result.stack.x_coords[0], result.stack.x_coords[-1]],
            [1.0, 4.0],
        )

    def test_remove_background_updates_source_and_creates_backup(self) -> None:
        y_grid, x_grid = np.indices((8, 10), dtype=np.float64)
        original = np.stack(
            [
                4.0 + x_grid + 2.0 * y_grid,
                9.0 - 0.5 * x_grid + y_grid,
            ]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="background")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app_image_operations.BackgroundRemovalDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "surface"
            dialog.polynomial_order.return_value = 1
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = False
            self.window.processing.btn_remove_background.click()

        source = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.name, "background_undo")
        np.testing.assert_array_equal(backup.stack.data, original)
        np.testing.assert_allclose(source.stack.data, 0.0, atol=1e-10)
        self.assertEqual(source.kind, "processed")
        self.assertEqual(
            source.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
            ["remove_background"],
        )
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["method"], "surface")
        self.assertEqual(operation["polynomial_order"], 1)
        self.assertEqual(operation["apply_to"], "all_layers")
        self.assertTrue(self.window.processing.btn_restore.isEnabled())
        self.assertTrue(
            self.window.processing.btn_operations_restore.isEnabled()
        )
        self.assertEqual(widget_role(self.window.processing.btn_restore), "danger")
        self.assertEqual(widget_role(self.window.processing.btn_operations_restore), "danger")

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.processing.btn_operations_restore.click()
        question.assert_not_called()
        np.testing.assert_array_equal(source.stack.data, original)
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertEqual(widget_role(self.window.processing.btn_operations_restore), "neutral")

    def test_remove_background_can_fit_only_active_roi(self) -> None:
        y_grid, x_grid = np.indices((9, 11), dtype=np.float64)
        plane = 7.0 + 2.5 * x_grid - 1.25 * y_grid
        image = plane.copy()
        image[:, :2] += 1000.0
        stack = ImageStack(image[np.newaxis, ...], name="roi-background")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        roi_pixel = (2, 1, 7, 7)
        roi_physical = stack.pixel_roi_to_physical(roi_pixel)
        display.show_roi(True)
        display.viewer.set_roi(*roi_physical)

        with patch("pyathina.app_image_operations.BackgroundRemovalDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "surface"
            dialog.polynomial_order.return_value = 1
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = True
            self.window.processing.btn_remove_background.click()

        source = self.window.experiment.get(item_id)
        np.testing.assert_allclose(
            source.stack.data[0, 1:8, 2:9],
            0.0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            source.stack.data[0, :, :2],
            1000.0,
            atol=1e-10,
        )
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["fit_roi"]["pixel"], roi_pixel)

    def test_flatten_background_current_layer_creates_backup(self) -> None:
        original = np.stack(
            [
                np.full((7, 9), 2.0),
                np.full((7, 9), 5.0),
                np.full((7, 9), 8.0),
            ]
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="flatten")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(1)
        self.window._set_active_window(item_id)

        with patch("pyathina.app_image_operations.FlattenBackgroundDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.array_size.return_value = 3
            dialog.pass_count.return_value = 2
            dialog.flattening_method.return_value = "median"
            dialog.flattening_kind.return_value = "additive"
            dialog.apply_all_layers.return_value = False
            self.window.processing.btn_flatten_background.click()

        source = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, original)
        np.testing.assert_array_equal(source.stack.data[0], original[0])
        np.testing.assert_allclose(source.stack.data[1], 0.0)
        np.testing.assert_array_equal(source.stack.data[2], original[2])
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["method"], "median")
        self.assertEqual(operation["kind"], "additive")
        self.assertEqual(operation["array_size"], 3)
        self.assertEqual(operation["passes"], 2)
        self.assertEqual(operation["apply_to"], "current_layer")
        self.assertEqual(operation["current_layer"], 1)

    def test_closing_the_image_gives_up_a_background_waiting_for_a_line(self) -> None:
        # It ran when the image was opened again and a line was drawn for a
        # profile.
        original = np.broadcast_to(np.linspace(1.0, 4.0, 13) ** 2, (2, 8, 13)).copy()
        item_id = self.window.add_stack_to_experiment(ImageStack(original, name="given-up"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        with (
            patch("pyathina.app_image_operations.BackgroundRemovalDialog") as dialog_type,
            patch("PyQt6.QtWidgets.QMessageBox.information"),
        ):
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "drawn_profile"
            dialog.polynomial_order.return_value = 2
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = False
            self.window.processing.btn_remove_background.click()
        self.window._pending_profile_after_draw[item_id] = "line"
        # While another window of the image is open the line can come there.
        self.window.display_experiment_item(item_id)
        self.window.stack_display_windows[item_id].close()
        self.assertIsNotNone(self.window._pending_background_removal)

        self.window.stack_display_windows[item_id].close()
        self.assertIsNone(self.window._pending_background_removal)
        self.assertNotIn(item_id, self.window._pending_profile_after_draw)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.viewer._set_line_roi_points(QPointF(0.0, 3.0), QPointF(12.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        self.window._on_display_line_finished(item_id)
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, original)

    def test_a_drawn_background_given_up_is_not_run_by_a_later_line(self) -> None:
        # Another drawing tool, Clear, or a line for a profile: that line was
        # subtracted from every layer, too.
        original = np.broadcast_to(np.linspace(1.0, 4.0, 13) ** 2, (2, 8, 13)).copy()
        for given_up in ("clear", "select", "rectangle", "line profile", "plane profile", "XPS profile"):
            with self.subTest(given_up):
                item_id = self.window.add_stack_to_experiment(ImageStack(original.copy(), name="given-up"))
                self.window.display_experiment_item(item_id)
                self.window._set_active_window(item_id)
                with (
                    patch("pyathina.app_image_operations.BackgroundRemovalDialog") as dialog_type,
                    patch("PyQt6.QtWidgets.QMessageBox.information"),
                ):
                    dialog = dialog_type.return_value
                    dialog.exec.return_value = QDialog.DialogCode.Accepted
                    dialog.background_method.return_value = "drawn_profile"
                    dialog.polynomial_order.return_value = 2
                    dialog.apply_all_layers.return_value = True
                    dialog.use_roi.return_value = False
                    self.window.processing.btn_remove_background.click()
                self.window.start_active_drawing("line")  # the tool to draw it with
                self.assertIsNotNone(self.window._pending_background_removal)
                if given_up == "line profile":
                    self.window.launch_line_profile_shortcut()
                elif given_up == "plane profile":
                    self.window.plot_line_slice()
                elif given_up == "XPS profile":
                    self.window.launch_xps_profile()
                else:
                    self.window.start_active_drawing(given_up)
                self.assertIsNone(self.window._pending_background_removal)
                viewer = self.window.stack_display_windows[item_id].viewer
                viewer._set_line_roi_points(QPointF(0.0, 3.0), QPointF(12.0, 3.0))
                viewer.set_line_profile_defined(True)
                viewer._emit_line_profile_finished()
                np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, original)

    def test_a_drawn_background_is_off_when_its_rectangle_lies_elsewhere(self) -> None:
        # The rectangle was kept in pixels: after a turn the fit was made on
        # whatever had come to lie there, and the history named it as chosen.
        original = np.broadcast_to(np.linspace(1.0, 4.0, 13) ** 2, (2, 8, 13)).copy()
        for change in ("nothing", "values", "turn", "scale"):
            with self.subTest(change):
                item_id = self.window.add_stack_to_experiment(ImageStack(original.copy(), name="waits"))
                display = self.window.display_experiment_item(item_id)
                self.window._set_active_window(item_id)
                display.show_roi(True)
                display.viewer.set_roi(1.0, 1.0, 5.0, 5.0)
                with (
                    patch("pyathina.app_image_operations.BackgroundRemovalDialog") as dialog_type,
                    patch("PyQt6.QtWidgets.QMessageBox.information"),
                ):
                    dialog = dialog_type.return_value
                    dialog.exec.return_value = QDialog.DialogCode.Accepted
                    dialog.background_method.return_value = "drawn_profile"
                    dialog.polynomial_order.return_value = 2
                    dialog.apply_all_layers.return_value = True
                    dialog.use_roi.return_value = True
                    self.window.processing.btn_remove_background.click()
                item = self.window.experiment.get(item_id)
                if change == "turn":
                    with patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
                        self.window._overwrite_with_rotation(item_id, 180.0, False)
                elif change != "nothing":
                    stack = item.stack if change == "values" else item.stack.with_linear_axis_ranges(
                        x_range=(0.0, 0.5), y_range=(0.0, 0.5), axis_units={"x": "um", "y": "um"},
                    )
                    stack = ImageStack.from_xarray(stack.data_array * (2.0 if change == "values" else 1.0), name="waits")
                    stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                        {"operation": "normalise_by_image" if change == "values" else "set_dataset_scaling"}
                    ]
                    self.window._replace_active_processed_stack(item, display, stack)
                item = self.window.experiment.get(item_id)
                before = item.stack.data.copy()
                viewer = self.window.stack_display_windows[item_id].viewer
                x, y = item.stack.x_coords, item.stack.y_coords
                viewer._set_line_roi_points(QPointF(x[0], y[3]), QPointF(x[-1], y[3]))
                viewer.set_line_profile_defined(True)
                viewer._emit_line_profile_finished()
                self.assertIsNone(self.window._pending_background_removal)
                after = self.window.experiment.get(item_id).stack.data
                if change in ("nothing", "values"):
                    self.assertLess(np.abs(after).max(), 1e-6)
                else:
                    np.testing.assert_array_equal(after, before)
                    self.assertIn("No background removed", self.window.statusBar().currentMessage())

    def test_the_background_takes_the_line_of_the_window_it_was_drawn_in(self) -> None:
        # Of two windows of the image, the one not marked active: the line
        # was looked for in the other, which ended in an uncaught error.
        original = np.broadcast_to(np.linspace(1.0, 4.0, 13) ** 2, (2, 8, 13)).copy()
        item_id = self.window.add_stack_to_experiment(ImageStack(original, name="two"))
        first = self.window.display_experiment_item(item_id)
        second = self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, first)
        self.window._pending_background_removal = {
            "item_id": item_id, "order": 2, "apply_all": True,
        }
        second.viewer._set_line_roi_points(QPointF(0.0, 3.0), QPointF(12.0, 3.0))
        second.viewer.set_line_profile_defined(True)
        second.viewer._emit_line_profile_finished()
        self.assertIsNone(self.window._pending_background_removal)
        self.assertLess(np.abs(self.window.experiment.get(item_id).stack.data).max(), 1e-9)

    def test_a_calculation_that_ends_while_the_line_is_drawn(self) -> None:
        # PyQt keeps the sender of a slot in one place for all threads. A
        # calculation that ended while the line's slot ran left there the
        # button that had started it: the line was looked for in the wrong
        # window, or, with the button deleted since, Python crashed.
        begun, end = threading.Event(), threading.Event()

        class Worker(QObject):
            def run(self) -> None:  # a slot as long as the calculation
                begun.set()
                end.wait(20)
                QThread.currentThread().quit()

        worker, thread, button = Worker(), QThread(), QPushButton()
        self.addCleanup(dispose, button)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)

        def start() -> None:  # it begins while the button's slot still runs
            thread.start()
            self.assertTrue(begun.wait(20))

        def ended(_item_id) -> None:
            end.set()
            self.assertTrue(thread.wait(20000))

        button.clicked.connect(start)
        self.addCleanup(lambda: (end.set(), thread.wait(20000)))
        button.click()
        original = np.broadcast_to(np.linspace(1.0, 4.0, 13) ** 2, (2, 8, 13)).copy()
        item_id = self.window.add_stack_to_experiment(ImageStack(original, name="two"))
        first = self.window.display_experiment_item(item_id)
        second = self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, first)
        self.window._pending_background_removal = {
            "item_id": item_id, "order": 2, "apply_all": True,
        }
        second.viewer._set_line_roi_points(QPointF(0.0, 3.0), QPointF(12.0, 3.0))
        second.viewer.set_line_profile_defined(True)
        with patch.object(self.window, "_on_display_line_changed", ended):
            second.viewer._emit_line_profile_finished()
        self.assertTrue(thread.isFinished())
        self.assertIsNone(self.window._pending_background_removal)
        self.assertLess(np.abs(self.window.experiment.get(item_id).stack.data).max(), 1e-9)

    def test_no_slot_asks_for_its_sender(self) -> None:
        # See the test above: hand the object over instead.
        asking = []
        for file in (Path(__file__).resolve().parents[1] / "pyathina").glob("**/*.py"):
            text = file.read_text(encoding="utf-8")
            if "sender()" in text:
                asking += [
                    f"{file.name}:{node.lineno}"
                    for node in ast.walk(ast.parse(text))
                    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "sender"
                ]
        self.assertEqual(asking, [])

    def test_drawn_background_runs_when_line_is_finished(self) -> None:
        x_profile = np.linspace(1.0, 4.0, 13) ** 2
        original = np.broadcast_to(x_profile, (2, 8, 13)).copy()
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="drawn-background")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        with (
            patch("pyathina.app_image_operations.BackgroundRemovalDialog") as dialog_type,
            patch("PyQt6.QtWidgets.QMessageBox.information"),
        ):
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.background_method.return_value = "drawn_profile"
            dialog.polynomial_order.return_value = 2
            dialog.apply_all_layers.return_value = True
            dialog.use_roi.return_value = False
            self.window.processing.btn_remove_background.click()

        self.assertIsNotNone(self.window._pending_background_removal)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        display.viewer._set_line_roi_points(
            QPointF(0.0, 3.0),
            QPointF(12.0, 3.0),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.line_roi.show()
        self.window._on_display_line_finished(item_id)

        source = self.window.experiment.get(item_id)
        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNone(self.window._pending_background_removal)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, original)
        self.assertLess(float(np.max(np.abs(source.stack.data))), 1e-9)
        self.assertFalse(np.array_equal(source.stack.data, original))
        operation = source.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["method"], "drawn_profile")
        self.assertEqual(operation["line_roi"]["type"], "line_roi")
        self.assertFalse(display.viewer.has_line_profile_roi())
        self.assertFalse(display.viewer.line_profile_is_defined())
        self.assertFalse(self.window.processing.chk_line_roi.isChecked())

    def test_fft_filter_removes_selected_frequency_and_saves_provenance(
        self,
    ) -> None:
        data = np.full((1, 16, 16), 7.0, dtype=np.float64)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="fft-source").with_linear_axis_ranges(
                x_range=(0.0, 15.0),
                y_range=(0.0, 15.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)

        self.window.processing.btn_fft_filter.click()
        self.app.processEvents()

        editor = self.window.fft_filter_windows[-1]
        self.assertIsInstance(editor, FFTFilterWindow)
        self.assertEqual(editor.current_layer, 0)
        self.assertIn("1/um", editor.fft_plot.getAxis("top").labelText)
        frequency_step = abs(editor._frequency_x[1] - editor._frequency_x[0])
        editor._shapes.append(
            {
                "type": "circle",
                "center": [0.0, 0.0],
                "radius": 0.25 * frequency_step,
            }
        )
        filtered = editor.apply_filtering()
        self.assertLess(float(np.max(np.abs(filtered))), 1e-10)

        editor.save_image()
        self.app.processEvents()
        editor.close()
        self.app.processEvents()

        saved = [
            item
            for item in self.window.experiment.items()
            if item.kind == "FFT filtered image"
        ]
        self.assertEqual(len(saved), 1)
        np.testing.assert_allclose(saved[0].stack.data[0], filtered)
        operation = saved[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "fft_filtering")
        self.assertEqual(operation["source_layer"], 0)
        self.assertEqual(operation["mask_effect"], "remove")
        self.assertTrue(operation["conjugate_symmetric"])
        self.assertEqual(operation["shapes"][0]["type"], "circle")
        for _item_id, display in list(
            self.window._all_stack_display_entries()
        ):
            display.close()
        self.app.processEvents()

    def test_robust_pca_decomposes_low_rank_and_sparse_matrix(
        self,
    ) -> None:
        row = np.linspace(-1.0, 1.0, 12)[:, None]
        column = np.linspace(0.5, 2.0, 20)[None, :]
        low_rank_expected = row @ column
        sparse_expected = np.zeros_like(low_rank_expected)
        sparse_expected[1, 3] = 8.0
        sparse_expected[8, 15] = -7.0

        low_rank, sparse, diagnostics = robust_pca_decompose(
            low_rank_expected + sparse_expected,
            tolerance=1e-7,
            max_iterations=1000,
        )

        np.testing.assert_allclose(
            low_rank,
            low_rank_expected,
            atol=2e-4,
        )
        np.testing.assert_allclose(
            sparse,
            sparse_expected,
            atol=2e-4,
        )
        self.assertTrue(diagnostics["converged"])
        self.assertEqual(diagnostics["rank"], 1)

    def test_robust_pca_single_image_uses_patch_matrix(self) -> None:
        y, x = np.indices((24, 28), dtype=np.float64)
        background_expected = 2.0 + 0.05 * x + 0.03 * y
        image = background_expected.copy()
        image[8:11, 17:20] += 12.0
        model = PCABackgroundModel(
            ImageStack(image[np.newaxis], name="single-rpca")
        )

        background, foreground = model.reconstruct(
            patch_size=8,
            patch_stride=4,
            tolerance=1e-6,
            max_iterations=500,
        )

        self.assertEqual(
            model.last_diagnostics["matrix_mode"],
            "overlapping_image_patches",
        )
        self.assertEqual(background.shape, (1, 24, 28))
        self.assertEqual(foreground.shape, (1, 24, 28))
        self.assertGreater(float(np.max(foreground[0, 8:11, 17:20])), 5.0)
        self.assertLess(
            float(np.mean(np.abs(foreground[0, :5, :5]))),
            0.5,
        )

    def test_robust_pca_patch_stride_wider_than_patch_covers_every_pixel(
        self,
    ) -> None:
        y, x = np.indices((24, 28), dtype=np.float64)
        image = 1000.0 + 3.0 * x + 2.0 * y
        editor = PCABackgroundWindow(
            "rpca-stride",
            ImageStack(image[np.newaxis], name="rpca-stride"),
        )
        self.addCleanup(editor.close)
        editor.spin_patch_size.setValue(6)
        editor.spin_patch_stride.setValue(10)

        editor.update_preview_synchronously()

        # With steps of 10 px, rows and columns 6-9, 16-17 (and more) were
        # in no patch and came back as 0 in both parts.
        np.testing.assert_allclose(
            editor._background[0] + editor._corrected[0],
            image,
            rtol=1e-4,
        )
        self.assertEqual(editor._result_parameters["patch_stride_px"], 6)
        self.assertIn(
            "Patch stride 10 px is wider than the patch: 6 px used",
            editor.status.text(),
        )
        # A stride within the patch again: recorded as it is, no note.
        editor.spin_patch_stride.setValue(4)
        editor.update_preview_synchronously()
        self.assertEqual(editor._result_parameters["patch_stride_px"], 4)
        self.assertNotIn("Patch stride", editor.status.text())

    def test_rpca_background_panel_saves_foreground_with_provenance(
        self,
    ) -> None:
        y, x = np.indices((12, 14), dtype=np.float64)
        base = 3.0 + 0.1 * x + 0.05 * y
        data = np.broadcast_to(base, (5, 12, 14)).copy()
        data[0, 3:5, 4:6] += 9.0
        data[3, 8:10, 9:11] -= 8.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="rpca-source")
        )
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)

        self.window.analysis_tool_actions[1].trigger()
        self.app.processEvents()

        editor = self.window.pca_background_windows[-1]
        self.assertIsInstance(editor, PCABackgroundWindow)
        self.assertIsNone(editor._background)
        self.assertIsNone(editor._thread)
        editor.spin_tolerance.setValue(1e-7)
        editor.spin_iterations.setValue(1000)
        editor.update_preview_synchronously()
        self.assertEqual(
            editor.model.last_diagnostics["matrix_mode"],
            "stack_layers_by_pixels",
        )

        editor.save_result("corrected")
        self.app.processEvents()

        saved = [
            item
            for item in self.window.experiment.items()
            if item.kind == "RPCA sparse foreground"
        ]
        self.assertEqual(len(saved), 1)
        operation = saved[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(
            operation["operation"],
            "robust_pca_background_extraction",
        )
        self.assertEqual(
            operation["method"],
            "robust_pca_principal_component_pursuit",
        )
        self.assertEqual(
            operation["algorithm"],
            "inexact_augmented_lagrange_multiplier",
        )
        self.assertEqual(operation["output"], "background_corrected")
        self.assertEqual(operation["source_layers"], [0, 1, 2, 3, 4])

    def test_rpca_result_is_saved_with_the_settings_of_its_run(self) -> None:
        # The history had those the fields showed when it was saved.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.default_rng(0).normal(size=(4, 10, 12)), name="rpca-run")
        )
        self.window.workspace.data_tree.setCurrentItem(self.window.workspace._browser_items[item_id])
        self.window.analysis_tool_actions[1].trigger()
        editor = self.window.pca_background_windows[-1]

        def recorded() -> tuple:
            before = {item.item_id for item in self.window.experiment.items()}
            editor.save_result("background")
            [saved] = [item for item in self.window.experiment.items() if item.item_id not in before]
            record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            return record["lambda_scale"], record["max_iterations"], record["iterations"]

        for run, start in enumerate((editor.update_preview, editor.update_preview_synchronously)):
            with self.subTest(start=start.__name__):
                editor.spin_lambda.setValue(1.5 + run)
                editor.spin_iterations.setValue(7)
                start()
                editor.spin_lambda.setValue(4.0)  # while it runs
                self._wait_until(lambda: editor._thread is None)
                editor.spin_iterations.setValue(30)  # and after it
                self.assertEqual(recorded(), (1.5 + run, 7, 7))
        # A run given up leaves the result, and what made it.
        editor.update_preview()
        editor.cancel_decomposition()
        self._wait_until(lambda: editor._thread is None)
        self.assertEqual(recorded(), (2.5, 7, 7))

    def test_rpca_cancelled_in_its_last_step_gives_no_result(self) -> None:
        # Only the next step looked whether it was cancelled.
        from threading import Event

        import pyathina.pca_background as module

        for iterations, image in ((1, np.arange(480.0).reshape(20, 24)), (300, np.full((20, 24), 3.0))):
            with self.subTest(iterations=iterations):
                editor = PCABackgroundWindow("rpca-last", ImageStack(image[np.newaxis], name="rpca-last"))
                self.addCleanup(editor.close)
                editor.spin_iterations.setValue(iterations)
                inside, go_on, threshold = Event(), Event(), module._singular_value_threshold

                def held(*args, **kwargs):
                    inside.set()
                    go_on.wait(20)
                    return threshold(*args, **kwargs)

                with patch.object(module, "_singular_value_threshold", side_effect=held):
                    editor.update_preview()
                    self._wait_until(inside.is_set)
                    QTest.mouseClick(editor.btn_cancel, Qt.MouseButton.LeftButton)
                    go_on.set()
                    self._wait_until(lambda: editor._thread is None)
                self.assertIn("cancelled", editor.status.text())
                self.assertIsNone(editor._background)
                self.assertFalse(editor.btn_save_background.isEnabled())

    def test_rpca_says_what_is_not_reached(self) -> None:
        rng = np.random.default_rng(1)
        data = 1000.0 * np.ones((12, 32, 32)) + rng.normal(0.0, 30.0, (12, 32, 32))
        editor = PCABackgroundWindow("rpca-stopped", ImageStack(data, name="rpca-stopped"))
        self.addCleanup(editor.close)

        def said(iterations: int) -> str:
            editor.spin_iterations.setValue(iterations)
            editor.update_preview_synchronously()
            return editor.status.text()

        self.assertIn("do not add up to the data yet. More iterations help.", said(2))
        finished = said(1000)
        self.assertTrue(finished.startswith("Converged"), finished)
        self.assertNotIn("Not finished", finished)
        needed = editor._result_parameters["iterations"]
        self.assertIn("are not yet well separated. More iterations help.", said(needed - 1))

    def test_rpca_says_what_it_used_instead(self) -> None:
        editor = PCABackgroundWindow("rpca-used", ImageStack(np.ones((1, 8, 24)), name="rpca-used"))
        self.addCleanup(editor.close)
        editor.spin_patch_size.setValue(16)
        self.assertEqual(editor.spin_patch_size.value(), 8)
        editor.cmb_solver.setCurrentIndex(editor.cmb_solver.findData("truncated"))
        editor.spin_rank_cap.setValue(0)
        editor.update_preview_synchronously()
        self.assertIn("The full SVD was used", editor.status.text())
        self.assertEqual(editor._result_parameters["svd_solver"], "truncated")
        self.assertTrue(editor._result_parameters["solver"].startswith("full"))
        editor.cmb_solver.setCurrentIndex(editor.cmb_solver.findData("full"))
        editor.update_preview_synchronously()
        self.assertNotIn("The full SVD was used", editor.status.text())

    def test_rpca_panel_runs_decomposition_in_worker_thread(self) -> None:
        image = np.arange(20 * 24, dtype=np.float64).reshape(20, 24)
        editor = PCABackgroundWindow(
            "rpca-worker",
            ImageStack(image[np.newaxis], name="rpca-worker"),
        )
        self.addCleanup(editor.close)
        editor.spin_iterations.setValue(5)

        editor.update_preview()

        self.assertIsNotNone(editor._thread)
        self.assertFalse(editor.btn_preview.isEnabled())
        for _ in range(200):
            if editor._thread is None:
                break
            QTest.qWait(10)
        self.assertIsNone(editor._thread)
        self.assertIsNotNone(editor._background)
        self.assertTrue(editor.btn_preview.isEnabled())

    def test_particle_analysis_separates_touching_particles_and_calibrates(
        self,
    ) -> None:
        y, x = np.indices((80, 90))
        image = np.zeros((80, 90), dtype=np.float64)
        image[(x - 36) ** 2 + (y - 40) ** 2 <= 14**2] = 10.0
        image[(x - 54) ** 2 + (y - 40) ** 2 <= 14**2] = 10.0
        for dy in (3.0, 2.0):
            result = analyze_particles(
                image,
                x_coords=np.arange(90, dtype=float) * 2.0,
                y_coords=np.arange(80, dtype=float) * dy,
                threshold_method="manual",
                manual_threshold=5.0,
                gaussian_sigma=0.0,
                min_area=50,
                exclude_border=True,
                watershed_enabled=True,
                peak_distance=10,
            )

            self.assertEqual(len(result.measurements), 2)
            self.assertEqual(int(np.max(result.labels)), 2)
            for record in result.measurements:
                self.assertAlmostEqual(
                    record["area"],
                    record["area_px"] * 2.0 * dy,
                )
                self.assertGreater(record["equivalent_diameter"], 0.0)
                if dy == 2.0:
                    self.assertGreater(record["circularity"], 0.7)
                else:  # oblong pixels
                    self.assertTrue(np.isnan(record["circularity"]))

    def test_particle_analysis_panel_saves_label_map_and_table(self) -> None:
        y, x = np.indices((50, 60))
        image = np.zeros((1, 50, 60), dtype=np.float64)
        image[0, (x - 20) ** 2 + (y - 20) ** 2 <= 7**2] = 8.0
        image[0, (x - 42) ** 2 + (y - 31) ** 2 <= 6**2] = 12.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image, name="particles").with_linear_axis_ranges(
                x_range=(0.0, 11.8),
                y_range=(0.0, 9.8),
                axis_units={"x": "um", "y": "um"},
            )
        )
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)

        self.window.analysis_tool_actions[2].trigger()
        self.app.processEvents()

        editor = self.window.particle_analysis_windows[-1]
        self.assertIsInstance(editor, ParticleAnalysisWindow)
        editor.cmb_threshold.setCurrentText("Manual")
        editor.spin_manual.setValue(4.0)
        editor.spin_sigma.setValue(0.0)
        editor.chk_watershed.setChecked(False)
        editor.spin_min_area.setValue(20)
        editor.update_analysis()
        self.assertEqual(len(editor.result.measurements), 2)
        self.assertEqual(editor.table.rowCount(), 2)

        editor.save_particle_map()
        self.app.processEvents()

        saved = [
            item
            for item in self.window.experiment.items()
            if item.kind == "particle label map"
        ]
        self.assertEqual(len(saved), 1)
        metadata = saved[0].stack.data_array.attrs[
            PARTICLE_ANALYSIS_METADATA_KEY
        ]
        self.assertEqual(len(metadata["measurements"]), 2)
        self.assertEqual(metadata["source_layer"], 0)
        operation = saved[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "particle_analysis")
        self.assertEqual(operation["particle_count"], 2)
        self.assertEqual(
            operation["source"]["item_id"],
            item_id,
        )

    def test_fft_allow_mask_is_conjugate_symmetric(self) -> None:
        y, x = np.indices((15, 17))
        image = np.cos(2.0 * np.pi * 3.0 * x / 17.0)[None, :, :]
        editor = FFTFilterWindow(
            "source",
            ImageStack(image, name="frequency-pair"),
        )
        try:
            editor.cmb_effect.setCurrentIndex(1)
            target_x = float(editor._frequency_x[-4])
            target_y = 0.0
            radius = 0.4 * abs(
                editor._frequency_x[1] - editor._frequency_x[0]
            )
            editor._shapes.append(
                {
                    "type": "circle",
                    "center": [target_x, target_y],
                    "radius": radius,
                }
            )
            editor._rebuild_mask()
            shifted = np.fft.ifftshift(editor._allowed_mask)
            y_indices = (-np.arange(shifted.shape[0])) % shifted.shape[0]
            x_indices = (-np.arange(shifted.shape[1])) % shifted.shape[1]
            np.testing.assert_array_equal(
                shifted,
                shifted[np.ix_(y_indices, x_indices)],
            )
            reconstructed = editor.apply_filtering()
            self.assertLess(
                float(np.max(np.abs(np.imag(reconstructed)))),
                1e-12,
            )
        finally:
            editor.close()

    def test_fft_shape_items_move_and_update_mask_geometry(self) -> None:
        y, x = np.indices((15, 17))
        image = np.cos(2.0 * np.pi * 3.0 * x / 17.0)[None, :, :]
        editor = FFTFilterWindow(
            "source",
            ImageStack(image, name="movable-frequency-mask"),
        )
        try:
            frequency_step = abs(
                editor._frequency_x[1] - editor._frequency_x[0]
            )
            editor._add_shape(
                {
                    "type": "circle",
                    "center": [float(editor._frequency_x[-5]), 0.0],
                    "radius": 0.45 * frequency_step,
                }
            )
            self.assertEqual(len(editor._shape_items), 1)
            editor._refresh_mask_after_shape_edit()
            original_mask = editor._allowed_mask.copy()

            item = editor._shape_items[0]
            item.setPos(item.pos().x() + 2.0 * frequency_step, item.pos().y())
            editor._shape_item_changed(item, immediate=True)

            self.assertAlmostEqual(
                editor._shapes[0]["center"][0],
                float(editor._frequency_x[-5]) + 2.0 * frequency_step,
            )
            self.assertFalse(np.array_equal(original_mask, editor._allowed_mask))
            self.assertFalse(editor.btn_save.isEnabled())
        finally:
            editor.close()

    def test_filter_and_edge_operations_create_and_reuse_backup(self) -> None:
        original = np.zeros((2, 9, 11), dtype=np.float64)
        original[:, 4, 5] = 100.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack(original, name="filtered")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        with patch("pyathina.app_image_operations.ImageFilterDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.filter_method.return_value = "gaussian"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.sigma.return_value = 1.0
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_filter_image.click()

        backup = self.window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)
        np.testing.assert_array_equal(backup.stack.data, original)
        filtered = self.window.experiment.get(item_id)
        self.assertLess(filtered.stack.data[0, 4, 5], 100.0)
        # Igor's MatrixFilter/N=3 gauss keeps 0.4392907331775238 of a bright
        # pixel, and the record names no sigma, which the Gaussian does not use.
        self.assertAlmostEqual(filtered.stack.data[0, 4, 5], 43.92907331775238, places=12)
        record = filtered.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["method"], record["matrix_size"]), ("apply_image_filter", "gaussian", 3))
        self.assertNotIn("sigma", record)

        with patch("pyathina.app_image_operations.ThresholdDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.threshold_method.return_value = "manual"
            dialog.threshold_value.return_value = 10.0
            dialog.polarity.return_value = "bright"
            dialog.output_mode.return_value = "binary"
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_threshold_image.click()

        self.assertIs(
            self.window.experiment.backup_for(item_id),
            backup,
        )
        thresholded = self.window.experiment.get(item_id)
        self.assertEqual(float(np.nanmax(thresholded.stack.data)), 1.0)

        with patch("pyathina.app_image_operations.EdgeDetectionDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.edge_method.return_value = "sobel"
            dialog.matrix_size.return_value = 3
            dialog.pass_count.return_value = 1
            dialog.thresholds.return_value = (50.0, 150.0)
            dialog.apply_all_layers.return_value = True
            self.window.processing.btn_detect_edges.click()

        self.assertIs(
            self.window.experiment.backup_for(item_id),
            backup,
        )
        operation_names = filtered.stack.data_array.attrs[
            LIST_OF_OPERATIONS_METADATA_KEY
        ]
        self.assertEqual(
            operation_names,
            [
                "apply_image_filter",
                "threshold_image_stack",
                "detect_image_edges",
            ],
        )

    def test_insert_and_append_selected_images_update_provenance(self) -> None:
        target_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.stack(
                    [
                        np.full((3, 4), 1.0),
                        np.full((3, 4), 2.0),
                    ]
                ),
                name="target",
            )
        )
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 3.0), name="first")
        )
        second_stack = ImageStack(
            np.stack(
                [
                    np.full((3, 4), 4.0),
                    np.full((3, 4), 5.0),
                ]
            ),
            name="second",
        )
        second_stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY] = [
            "second 0",
            "second 1",
        ]
        second_id = self.window.add_stack_to_experiment(second_stack)
        self.window.display_experiment_item(target_id)
        display = self.window.stack_display_windows[target_id]
        display.set_frame(1)
        self.window._set_active_window(target_id)

        tree = self.window.workspace.data_tree
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        self.window.processing.btn_insert_images.click()

        target = self.window.experiment.get(target_id)
        np.testing.assert_allclose(
            target.stack.data[:, 0, 0],
            [1.0, 3.0, 4.0, 5.0, 2.0],
        )
        self.assertEqual(
            target.stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY],
            ["target[0]", "first", "second 0", "second 1", "target[1]"],
        )
        self.assertEqual(
            len(
                target.stack.data_array.attrs[
                    STACKED_IMAGE_SOURCES_METADATA_KEY
                ]
            ),
            5,
        )
        self.assertIsNone(self.window.experiment.backup_for(target_id))

        tree.clearSelection()
        tree.setCurrentItem(self.window.workspace._browser_items[first_id])
        self.window.workspace._browser_items[second_id].setSelected(True)
        self.window.processing.btn_append_images.click()
        np.testing.assert_allclose(
            target.stack.data[:, 0, 0],
            [1.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0],
        )
        self.assertEqual(
            len(
                target.stack.data_array.attrs[
                    STACKED_IMAGE_SOURCES_METADATA_KEY
                ]
            ),
            target.stack.n_images,
        )

    def _energy_stack(self) -> str:
        stack = ImageStack(
            np.arange(3.0)[:, None, None] * np.ones((3, 5, 6)), name="scan"
        )
        stack.data_array = stack.data_array.assign_coords(
            z=("z", [700.0, 705.0, 710.0], {"long_name": "Energy", "units": "eV"})
        )
        return self.window.add_stack_to_experiment(
            ImageStack.from_xarray(stack.data_array, name="scan")
        )

    def test_append_asks_before_the_energies_are_lost(self) -> None:
        # An image with another z axis: all layers were numbered 0, 1, 2, …,
        # without a word and without a backup.
        target_id = self._energy_stack()
        other_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 5, 6), 9.0), name="xmcd")
        )
        energy_id = self._energy_stack()
        numbered_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 5, 6)), name="numbered")
        )
        tree = self.window.workspace.data_tree
        items = self.window.workspace._browser_items

        def add(target, *sources, answer=None):
            """The layers' z values after Append; the question asked."""
            self.window.display_experiment_item(target)
            self.window._set_active_window(target)
            tree.clearSelection()
            tree.setCurrentItem(items[sources[0]])
            for source in sources:
                items[source].setSelected(True)
            with patch.object(QMessageBox, "question", return_value=answer) as question:
                self.window.processing.btn_append_images.click()
            asked = [call.args for call in question.call_args_list]
            stack = self.window.experiment.get(target).stack
            return stack.z_coords.tolist(), stack.axis_units("z"), asked

        # The same kind of z axis, or layers that are only numbered: no question.
        self.assertEqual(
            add(target_id, energy_id), ([700.0, 705.0, 710.0] * 2, "eV", [])
        )
        self.assertEqual(
            add(numbered_id, energy_id), ([0.0, 1.0, 2.0, 3.0, 4.0], "index", [])
        )
        # Cancel, the button Return and Esc press, leaves the stack alone.
        values, units, [asked] = add(
            energy_id, target_id, other_id, answer=QMessageBox.StandardButton.Cancel
        )
        self.assertEqual((values, units), ([700.0, 705.0, 710.0], "eV"))
        self.assertIn("the z values of scan", asked[2])
        self.assertIn("“Energy (eV)”, 700 to 710", asked[2])
        self.assertEqual(asked[4], QMessageBox.StandardButton.Cancel)
        values, units, _asked = add(
            energy_id, other_id, answer=QMessageBox.StandardButton.Yes
        )
        self.assertEqual((values, units), ([0.0, 1.0, 2.0, 3.0], "index"))

    def test_insert_moves_the_marks_with_their_layers(self) -> None:
        target_id = self._energy_stack()
        added_id = self._energy_stack()
        self.window.display_experiment_item(target_id)
        display = self.window.stack_display_windows[target_id]
        layer = display.viewer.drawing_layer
        for index, name in ((0, "first"), (2, "last"), (None, "all")):
            layer.add_record(mark_to_drawing({
                "id": name, "type": "distance", "points": [[1.0, 1.0], [3.0, 1.0]], "layer": index,
            }))
        display.set_frame(1)
        self.window._set_active_window(target_id)
        self.window.workspace.data_tree.setCurrentItem(self.window.workspace._browser_items[added_id])
        self.window.processing.btn_insert_images.click()
        stack = self.window.experiment.get(target_id).stack
        self.assertEqual(stack.z_coords.tolist(), [700.0, 700.0, 705.0, 710.0, 705.0, 710.0])
        # In the metadata, and as drawn: "last" is still on the 710 eV image.
        marks = stack.data_array.attrs[MEASUREMENT_METADATA_KEY]
        self.assertEqual({mark["id"]: mark["layer"] for mark in marks}, {"first": 0, "last": 5, "all": None})
        self.assertEqual(
            {record["id"]: record.get("layer") for record in layer.records()},
            {"first": 0, "last": 5, "all": None},
        )

    def test_unpack_to_source_overwrites_referenced_layers(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 1.0), name="source one")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0), name="source two")
        )
        stacked = self.window.experiment.stack_items(
            [first_id, second_id],
            name="for unpack",
        )
        stacked.stack.data[:] = np.stack(
            [
                np.full((3, 4), 10.0),
                np.full((3, 4), 20.0),
            ]
        )
        self.window._refresh_browser(select_id=stacked.item_id)
        self.window.display_experiment_item(stacked.item_id)
        self.window._set_active_window(stacked.item_id)

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            self.window.processing.btn_unpack_to_source.click()

        np.testing.assert_allclose(
            self.window.experiment.get(first_id).stack.data,
            10.0,
        )
        np.testing.assert_allclose(
            self.window.experiment.get(second_id).stack.data,
            20.0,
        )
        self.assertIsNone(self.window.experiment.backup_for(first_id))
        self.assertEqual(
            self.window.experiment.get(first_id).stack.data_array.attrs[
                LIST_OF_OPERATIONS_METADATA_KEY
            ][-1],
            "unpack_to_source",
        )

    def test_unpack_to_source_names_what_it_overwrites(self) -> None:
        # A count alone did not tell which datasets (2026-12-13).
        experiment = self.window.experiment
        parent_id = experiment.create_folder("Sample").folder_id
        ids = [
            experiment.add_stack(
                ImageStack(np.zeros((1, 3, 4)), name=f"w{index}"), parent_id=parent_id
            ).item_id
            for index in range(10)
        ]
        eight = "\n".join(f"root/Sample/w{index}" for index in range(8))
        for count, named in ((8, eight), (10, f"{eight}\nand 2 more")):
            stacked = experiment.stack_items(ids[:count], name="stacked")
            self.window._refresh_browser()
            self.window.display_experiment_item(stacked.item_id)
            self.window._set_active_window(stacked.item_id)
            with patch(
                "PyQt6.QtWidgets.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Cancel,
            ) as question:
                self.window.processing.btn_unpack_to_source.click()
            self.assertIn(f"\n\n{named}\n\nEach source", question.call_args[0][2])

    def test_unpack_a_complex_stack_to_its_sources(self) -> None:
        complex_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 1.0 + 1.0j), name="wave one")
        )
        real_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 3, 4), 2.0, dtype=np.float32), name="real two")
        )
        stacked = self.window.experiment.stack_items([complex_id, real_id], name="complex stack")
        self.assertTrue(np.iscomplexobj(stacked.stack.data))
        stacked.stack.data[:] = np.stack([np.full((3, 4), 10.0 - 2.0j), np.full((3, 4), 3.0 + 4.0j)])
        self.window._refresh_browser(select_id=stacked.item_id)
        self.window.display_experiment_item(stacked.item_id)
        self.window._set_active_window(stacked.item_id)
        self.window.display_experiment_item(real_id)  # its window shows the change
        self.window._set_active_window(stacked.item_id)
        asked = []

        def answer(_parent, _title, text, *_args):
            asked.append(text)
            return QMessageBox.StandardButton.Yes

        with patch("PyQt6.QtWidgets.QMessageBox.question", side_effect=answer):
            self.window.processing.btn_unpack_to_source.click()

        self.assertIn("1 source(s) hold real values and become complex", asked[0])
        np.testing.assert_allclose(self.window.experiment.get(complex_id).stack.data, 10.0 - 2.0j)
        unpacked = self.window.experiment.get(real_id).stack
        self.assertTrue(np.iscomplexobj(unpacked.data))
        np.testing.assert_allclose(unpacked.data, 3.0 + 4.0j)
        self.assertTrue(self.window.stack_display_windows[real_id].is_complex)

    def test_unpack_to_sources_whose_axes_differ(self) -> None:
        # Ptychography scans at other positions: a stack takes the first
        # image's axes, and the others refused to unpack ("Source 'w34'
        # has incompatible x-axis coordinates").
        ids = []
        for index, (x0, y0) in enumerate(((4.80, 2.30), (4.85, 2.27), (4.79, 2.31))):
            stack = ImageStack(np.full((1, 3, 4), float(index)), name=f"w{33 + index}")
            stack = stack.with_linear_axis_ranges(
                x_range=(x0, x0 + 0.03), y_range=(y0, y0 + 0.02),
                axis_units={"x": "µm", "y": "µm"},
            )
            ids.append(self.window.add_stack_to_experiment(stack))
        axes = [
            (self.window.experiment.get(item_id).stack.x_coords.copy(),
             self.window.experiment.get(item_id).stack.y_coords.copy())
            for item_id in ids
        ]
        stacked = self.window.experiment.stack_items(ids, name="ath_tr_stack")
        aligned = np.stack([np.arange(12.0).reshape(3, 4) + 100 * layer for layer in range(3)])
        stacked.stack.data[:] = aligned
        self.window._refresh_browser(select_id=stacked.item_id)
        self.window.display_experiment_item(stacked.item_id)
        self.window._set_active_window(stacked.item_id)

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as asked, patch("PyQt6.QtWidgets.QMessageBox.warning") as warned:
            self.window.processing.btn_unpack_to_source.click()
        warned.assert_not_called()
        self.assertIn("keeps its own x and y axes", asked.call_args.args[2])
        for layer, (item_id, (x_coords, y_coords)) in enumerate(zip(ids, axes)):
            source = self.window.experiment.get(item_id).stack
            np.testing.assert_array_equal(source.data[0], aligned[layer])
            np.testing.assert_array_equal(source.x_coords, x_coords)
            np.testing.assert_array_equal(source.y_coords, y_coords)

    def test_remove_and_extract_images_update_provenance(self) -> None:
        data = np.stack(
            [
                np.full((2, 3), value, dtype=np.float64)
                for value in range(6)
            ]
        )
        stack = ImageStack(data, name="layers")
        stack.data_array.attrs["LoadedData"] = [
            (index, f"/source/layer_{index + 1}.dat")
            for index in range(6)
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.slider.setValue(2)

        with patch(
            "PyQt6.QtWidgets.QInputDialog.getText",
            return_value=("2", True),
        ):
            self.window.processing.btn_remove_images.click()

        source = self.window.experiment.get(source_id)
        backup = self.window.experiment.backup_for(source_id)
        self.assertIsNone(backup)
        np.testing.assert_allclose(
            source.stack.data[:, 0, 0],
            [0.0, 1.0, 4.0, 5.0],
        )
        self.assertEqual(
            source.stack.data_array.attrs["LoadedData"],
            [
                (0, "/source/layer_1.dat"),
                (1, "/source/layer_2.dat"),
                (2, "/source/layer_5.dat"),
                (3, "/source/layer_6.dat"),
            ],
        )
        self.assertEqual(
            source.stack.data_array.attrs[
                IMAGE_OPERATIONS_METADATA_KEY
            ][-1]["removed_layers"],
            [2, 3],
        )

        with patch(
            "PyQt6.QtWidgets.QInputDialog.getText",
            return_value=("1,3", True),
        ):
            self.window.processing.btn_extract_images.click()

        extracted = next(
            item
            for item in self.window.experiment.items(
                self.window.experiment.current_folder_id
            )
            if item.name == "layers_stck"
        )
        np.testing.assert_allclose(
            extracted.stack.data[:, 0, 0],
            [1.0, 5.0],
        )
        self.assertEqual(
            extracted.stack.data_array.attrs["LoadedData"],
            [
                (0, "/source/layer_2.dat"),
                (1, "/source/layer_6.dat"),
            ],
        )

    def test_save_layer_saves_current_layer_in_source_folder(self) -> None:
        folder = self.window.experiment.create_folder("Layer saves")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 2, 3),
            name="sample",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.slider.setValue(2)

        self.window.processing.btn_save_layer.click()

        saved = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "sample_layer_2"
        )
        self.assertEqual(saved.kind, "saved layer")
        np.testing.assert_allclose(saved.stack.data, stack.data[[2]])
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "save_layer")
        self.assertEqual(operation["source_layers"], [2])

    def test_extract_images_to_folder_saves_layers_individually(self) -> None:
        folder = self.window.experiment.create_folder("Extract parent")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(5 * 2 * 3, dtype=np.float64).reshape(5, 2, 3),
            name="scan",
        )
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)

        with patch(
            "PyQt6.QtWidgets.QInputDialog.getText",
            return_value=("1,3", True),
        ):
            self.window.processing.btn_extract_images_to_folder.click()

        extract_folder = next(
            child
            for child in self.window.experiment.folders(folder.folder_id)
            if child.name == "scan_extract"
        )
        extracted = self.window.experiment.items(extract_folder.folder_id)
        self.assertEqual(
            [item.name for item in extracted],
            ["scan_extract_1", "scan_extract_3"],
        )
        np.testing.assert_allclose(extracted[0].stack.data, stack.data[[1]])
        np.testing.assert_allclose(extracted[1].stack.data, stack.data[[3]])
        operation = extracted[0].stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "extract_image_to_folder")
        self.assertEqual(operation["source_layers"], [1])

    def test_average_delete_stack_saves_average_and_removes_source_backup(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Avg delete")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(3 * 2 * 4, dtype=np.float64).reshape(3, 2, 4),
            name="stacky",
        )
        # A mark and a text on layer 2; a mark, a text and a scale bar on
        # every layer.
        stack.data_array.attrs[MEASUREMENT_METADATA_KEY] = [
            {"type": "distance", "points": [[0.5, 0.5], [1.5, 0.5]], "layer": 2},
            {"type": "distance", "points": [[0.5, 1.0], [2.5, 1.0]]},
        ]
        stack.data_array.attrs[DRAWING_METADATA_KEY] = [
            {"id": "t1", "kind": "text", "text": "here", "layer": 2},
            {"id": "t2", "kind": "text", "text": "everywhere"},
            {"id": "s1", "kind": "scalebar"},
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        backup = self.window.experiment.create_backup(source_id)
        self.window._refresh_browser(select_id=source_id)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)

        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            self.window.processing.btn_average_delete_stack.click()
        self.app.processEvents()

        self.assertIsNone(self.window.experiment.get(source_id))
        self.assertIsNone(self.window.experiment.get(backup.item_id))
        self.assertNotIn(source_id, self.window.stack_display_windows)
        saved = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "stacky_avg"
        )
        self.assertEqual(saved.kind, "average")
        np.testing.assert_allclose(saved.stack.data[0], np.mean(stack.data, axis=0))
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "average_delete_stack")
        self.assertTrue(operation["deleted_backup"])
        # The stack is gone: what was drawn on every layer stays with the
        # average, what was on one layer has no place on it.
        attrs = saved.stack.data_array.attrs
        self.assertEqual(
            [mark["points"] for mark in attrs[MEASUREMENT_METADATA_KEY]],
            [[[0.5, 1.0], [2.5, 1.0]]],
        )
        self.assertEqual(
            [record["id"] for record in attrs[DRAWING_METADATA_KEY]], ["t2", "s1"]
        )

    def test_partition_roi_preserves_coordinates_and_trace_metadata(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Partitions")
        self.window.set_current_data_folder(folder.folder_id)
        stack = ImageStack(
            np.arange(3 * 6 * 8, dtype=np.float64).reshape(3, 6, 8),
            name="mapped",
        ).with_linear_axis_ranges(
            x_range=(10.0, 24.0),
            y_range=(20.0, 35.0),
            z_range=(100.0, 120.0),
            axis_units={"x": "um", "y": "um", "z": "eV"},
        )
        stack.data_array.attrs[STACKED_DATA_METADATA_KEY] = [
            "layer one",
            "layer two",
            "layer three",
        ]
        source_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(source_id)
        display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        display.show_roi(True)
        display.viewer.set_roi(13.0, 23.0, 7.0, 8.0)
        display.slider.setValue(1)
        roi_physical = display.viewer.get_roi_bounds()
        roi_pixel = stack.physical_roi_to_pixel(roi_physical)
        x0, y0, width, height = roi_pixel
        # Igor partition trims to an even number of columns and rows.
        width -= width % 2
        height -= height % 2
        roi_pixel = (x0, y0, width, height)

        self.assertIsNone(display.viewer.marquee.marquee())  # uses the ROI
        self.window.processing.btn_partition_stack.click()
        self.window.processing.btn_partition_image.click()

        partition = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "mapped_PART"
        )
        current = next(
            item
            for item in self.window.experiment.items(folder.folder_id)
            if item.name == "mapped_PART_L1"
        )
        np.testing.assert_allclose(
            partition.stack.x_coords,
            stack.x_coords[x0 : x0 + width],
        )
        np.testing.assert_allclose(
            partition.stack.y_coords,
            stack.y_coords[y0 : y0 + height],
        )
        self.assertEqual(partition.stack.n_images, 3)
        self.assertEqual(current.stack.n_images, 1)
        np.testing.assert_allclose(current.stack.z_coords, [stack.z_coords[1]])
        self.assertEqual(
            current.stack.data_array.attrs[STACKED_DATA_METADATA_KEY],
            ["layer two"],
        )
        operation = current.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "partition_layer")
        self.assertEqual(operation["source_layer"], 1)
        self.assertEqual(operation["roi"]["pixel"], roi_pixel)

    def test_analysis_tools_use_the_front_window_or_the_selection(self) -> None:
        first = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 4)), name="first")
        )
        second = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 4, 4)), name="second")
        )
        self.window.display_experiment_item(second)
        display = self.window.stack_display_windows[second]
        self.window._set_active_window(second, display)
        self.window._refresh_browser(select_id=first)
        self.assertEqual(self.window.workspace.selected_item_id(), first)
        with patch("PyQt6.QtWidgets.QApplication.activeWindow", return_value=display):
            self.assertEqual(self.window._analysis_tool_item().item_id, second)
        with patch("PyQt6.QtWidgets.QApplication.activeWindow", return_value=self.window):
            self.assertEqual(self.window._analysis_tool_item().item_id, first)

    def test_dataset_scaling_changes_coords_and_labels_only(self) -> None:
        stack = ImageStack(
            np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
            name="scaled",
        )

        scaled = stack.with_linear_axis_ranges(
            x_range=(-2.0, 2.0),
            y_range=(10.0, 20.0),
            z_range=(100.0, 200.0),
            axis_labels={"x": "position", "y": "height", "z": "energy"},
            axis_units={"x": "um", "y": "nm", "z": "eV"},
        )

        np.testing.assert_array_equal(scaled.data, stack.data)
        np.testing.assert_allclose(scaled.x_coords, [-2.0, -2 / 3, 2 / 3, 2.0])
        np.testing.assert_allclose(scaled.y_coords, [10.0, 15.0, 20.0])
        np.testing.assert_allclose(scaled.z_coords, [100.0, 200.0])
        self.assertEqual(scaled.axis_label("x"), "position (um)")
        self.assertEqual(scaled.axis_label("z"), "energy (eV)")

    def test_dataset_scaling_dialog_opens_for_image_stack(self) -> None:
        dialog = DatasetScalingDialog(
            ImageStack(np.zeros((2, 3, 4)), name="scaling dialog")
        )
        try:
            self.assertEqual(set(dialog._rows), {"z", "y", "x"})
            self.assertEqual(dialog._axis_calculated_field("x"), "step")
            self.assertFalse(dialog._rows["x"]["step"].isEnabled())
        finally:
            dialog.close()

    def test_dataset_scaling_dialog_calculates_step_from_start_end(self) -> None:
        dialog = DatasetScalingDialog(
            ImageStack(np.zeros((2, 3, 4)), name="scaling step")
        )
        try:
            dialog._rows["x"]["start"].setText("-2")
            dialog._rows["x"]["end"].setText("2")
            dialog._update_axis_calculated("x")

            self.assertAlmostEqual(
                float(dialog._rows["x"]["step"].text()),
                4.0 / 3.0,
            )
            ranges, _labels, _units = dialog.scaling()
            self.assertEqual(ranges["x"], (-2.0, 2.0))
            # A field shows the beginning of a long number: it read 33333333333.
            for row in dialog._rows.values():
                for key in ("step", "label"):
                    self.assertEqual(row[key].cursorPosition(), 0)
        finally:
            dialog.close()

    def test_dataset_scaling_dialog_can_calculate_end_or_start(self) -> None:
        dialog = DatasetScalingDialog(
            ImageStack(np.zeros((2, 3, 4)), name="scaling alternate")
        )
        try:
            x_calc = dialog._rows["x"]["calculated"]
            x_calc.setCurrentIndex(x_calc.findData("end"))
            dialog._rows["x"]["start"].setText("10")
            dialog._rows["x"]["step"].setText("0.5")
            dialog._update_axis_calculated("x")

            self.assertFalse(dialog._rows["x"]["end"].isEnabled())
            self.assertAlmostEqual(float(dialog._rows["x"]["end"].text()), 11.5)

            y_calc = dialog._rows["y"]["calculated"]
            y_calc.setCurrentIndex(y_calc.findData("start"))
            dialog._rows["y"]["step"].setText("2")
            dialog._rows["y"]["end"].setText("14")
            dialog._update_axis_calculated("y")

            self.assertFalse(dialog._rows["y"]["start"].isEnabled())
            self.assertAlmostEqual(float(dialog._rows["y"]["start"].text()), 10.0)
        finally:
            dialog.close()

    def test_dataset_scaling_keeps_the_points_of_axes_not_edited(self) -> None:
        # Energies with finer steps at an edge: typing the pixel size of x, or
        # a spectrum's units, replaced them by evenly spaced ones.
        energies = np.array([690.0, 700.0, 706.0, 706.5, 707.0, 720.0])
        array = xr.DataArray(
            np.zeros((6, 4, 5)),
            dims=("z", "y", "x"),
            coords={"z": ("z", energies, {"units": "eV"}), "y": np.arange(4.0), "x": np.arange(5.0)},
        )
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="xas"))
        item = self.window.experiment.get(item_id)

        def accept(change):
            def exec_(dialog):
                change(dialog._rows)
                dialog.accept()
                return dialog.result()
            return patch.object(DatasetScalingDialog, "exec", exec_)

        def step_of_x(rows):
            for row in rows.values():  # looked at, and left as they are
                row["calculated"].setCurrentIndex(row["calculated"].findData("end"))
            rows["x"]["step"].setText("0.05")
            rows["x"]["units"].setText("µm")

        with accept(step_of_x):
            self.window.set_item_scaling(item_id)
        np.testing.assert_array_equal(item.stack.z_coords, energies)
        np.testing.assert_array_equal(item.stack.y_coords, np.arange(4.0))
        np.testing.assert_allclose(item.stack.x_coords, 0.05 * np.arange(5))
        self.assertEqual(item.stack.axis_units("x"), "µm")
        record = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(list(record["axis_ranges"]), ["x"])

        with accept(lambda rows: rows["z"]["end"].setText("715")):
            self.window.set_item_scaling(item_id)  # edited: even, as asked for
        np.testing.assert_allclose(item.stack.z_coords, np.linspace(690.0, 715.0, 6))

        spectrum = self.window.experiment.add_profile(
            xr.DataArray(np.arange(6.0), dims=("energy",), coords={"energy": energies}),
            name="spectrum", kind="spectrum",
        )
        with accept(lambda rows: rows["energy"]["units"].setText("eV")):
            self.window.set_item_scaling(spectrum.item_id)
        np.testing.assert_array_equal(spectrum.profile.coords["energy"].values, energies)
        self.assertEqual(spectrum.profile.coords["energy"].attrs["units"], "eV")

    def test_dataset_scaling_button_updates_selected_image(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
                name="image scaling",
            )
        )
        item = self.window.experiment.get(item_id)
        original = item.stack.data.copy()
        tree_item = self.window.workspace._browser_items[item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)
        self.window.workspace._update_preview()
        self.assertTrue(self.window.workspace.btn_scaling.isEnabled())

        with patch("pyathina.app_scaling.DatasetScalingDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {
                    "x": (-2.0, 2.0),
                    "y": (10.0, 20.0),
                    "z": (100.0, 200.0),
                },
                {"x": "position", "y": "height", "z": "energy"},
                {"x": "um", "y": "nm", "z": "eV"},
            )
            self.window.workspace.btn_scaling.click()

        np.testing.assert_array_equal(item.stack.data, original)
        np.testing.assert_allclose(item.stack.x_coords, [-2.0, -2 / 3, 2 / 3, 2.0])
        self.assertEqual(item.stack.axis_label("x"), "position (um)")
        self.assertIn(
            "with_linear_axis_ranges",
            item.stack.data_array.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
        )

    def test_dataset_scaling_button_updates_selected_profile(self) -> None:
        profile = xr.DataArray(
            np.array([2.0, 4.0, 6.0]),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    [0.0, 1.0, 2.0],
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "px"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "line_profile",
                    "source": {"name": "source"},
                    "result": {"x_label": "distance (px)"},
                }
            },
        )
        item = self.window.experiment.add_profile(
            profile,
            name="saved profile",
            kind="line profile",
        )
        self.window._refresh_browser(select_id=item.item_id)
        self.window.display_experiment_item(item.item_id)
        viewer = self.window.saved_profile_windows[item.item_id]
        tree_item = self.window.workspace._browser_items[item.item_id]
        self.window.workspace.data_tree.setCurrentItem(tree_item)
        self.window.workspace._update_preview()
        self.assertTrue(self.window.workspace.btn_scaling.isEnabled())

        with patch("pyathina.app_scaling.DatasetScalingDialog") as dialog_class:
            dialog = dialog_class.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {"distance": (-1.0, 1.0)},
                {"distance": "position"},
                {"distance": "um"},
            )
            self.window.workspace.btn_scaling.click()

        np.testing.assert_array_equal(item.profile.values, [2.0, 4.0, 6.0])
        np.testing.assert_allclose(
            item.profile.coords["distance"].values,
            [-1.0, 0.0, 1.0],
        )
        np.testing.assert_allclose(viewer._x, [-1.0, 0.0, 1.0])
        self.assertIn(
            "set_dataset_scaling",
            item.profile.attrs[LIST_OF_OPERATIONS_METADATA_KEY],
        )
        self.assertEqual(
            get_analysis_metadata(item)["result"]["x_label"],
            "position (um)",
        )

    def test_image_processing_normalise_by_image_saves_derived_stack(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.array(
                    [
                        [[2.0, 6.0], [8.0, 10.0]],
                        [[4.0, 12.0], [16.0, 20.0]],
                    ]
                ),
                name="norm-source",
            )
        )
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(np.array([[[2.0, 3.0], [4.0, 5.0]]]), name="flat")
        )
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[reference_id]
        )

        self.window.processing.btn_normalize_by_image.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "norm-source_norm_img"
        )
        np.testing.assert_allclose(saved.stack.data, np.array(
            [[[1.0, 2.0], [2.0, 2.0]], [[2.0, 4.0], [4.0, 4.0]]]
        ))
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "normalise_by_image")
        self.assertEqual(operation["reference"]["name"], "flat")

    def test_image_processing_normalise_by_line_uses_profile_points(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.array([[[2.0, 4.0]], [[9.0, 12.0]], [[8.0, 16.0]]]),
                name="line-source",
            )
        )
        profile = xr.DataArray(
            np.array([2.0, 3.0, 4.0]),
            dims=("z",),
            coords={"z": np.arange(3, dtype=np.float64)},
        )
        profile_item = self.window.experiment.add_profile(
            profile,
            name="line-normaliser",
            kind="line profile",
        )
        self.window._refresh_browser(select_id=profile_item.item_id)
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[profile_item.item_id]
        )

        self.window.processing.btn_normalize_by_line.click()

        saved = next(
            item
            for item in self.window.experiment.items()
            if item.name == "line-source_norm_line"
        )
        np.testing.assert_allclose(
            saved.stack.data,
            np.array([[[1.0, 2.0]], [[3.0, 4.0]], [[2.0, 4.0]]]),
        )
        operation = saved.stack.data_array.attrs[
            IMAGE_OPERATIONS_METADATA_KEY
        ][-1]
        self.assertEqual(operation["operation"], "normalise_by_line")
        self.assertEqual(operation["reference"]["points"], 3)

    def test_the_next_image_is_normalised_by_the_same_reference(self) -> None:
        # The result was selected in the Data Browser, so the next image was
        # divided by it (2026-12-13).
        add = self.window.add_stack_to_experiment
        first = add(ImageStack(np.full((2, 2, 2), 10.0), name="first"))
        second = add(ImageStack(np.full((2, 2, 2), 30.0), name="second"))
        flat = add(ImageStack(np.full((1, 2, 2), 2.0), name="flat"))
        line = add(ImageStack(np.array([2.0, 5.0]).reshape(2, 1, 1), name="line"))
        for item_id in (first, second):
            self.window.display_experiment_item(item_id)
        processing = self.window.processing
        for reference_id, button, suffix, layers in (
            (flat, processing.btn_normalize_by_image, "_norm_img", [15.0, 15.0]),
            (line, processing.btn_normalize_by_line, "_norm_line", [15.0, 6.0]),
        ):
            self.window.workspace.select_datasets([reference_id])
            for item_id in (first, second):
                self.window._set_active_window(item_id)
                button.click()
                self.assertEqual(
                    self.window.workspace.selected_item_ids(), [reference_id]
                )
            saved = next(
                item for item in self.window.experiment.items()
                if item.name == f"second{suffix}"
            )
            np.testing.assert_array_equal(saved.stack.data[:, 0, 0], layers)
            record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(record["reference"]["item_id"], reference_id)

    def test_normalise_by_line_takes_the_part_shown_of_a_complex_reference(self) -> None:
        # It ended in an error nobody caught (2026-12-13).
        source_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((3, 2, 2), 60.0), name="source")
        )
        values = np.array([3 + 4j, 6 - 8j, 5j])  # magnitudes 5, 10 and 5
        reference_id = self.window.add_stack_to_experiment(
            ImageStack(values.reshape(3, 1, 1), name="reference")
        )
        self.window._refresh_browser()
        self.window.display_experiment_item(source_id)
        self.window._set_active_window(source_id)
        self.window.workspace.data_tree.setCurrentItem(
            self.window.workspace._browser_items[reference_id]
        )

        self.window.processing.btn_normalize_by_line.click()

        saved = next(i for i in self.window.experiment.items() if i.name == "source_norm_line")
        np.testing.assert_allclose(saved.stack.data[:, 0, 0], [12.0, 6.0, 12.0])
        operation = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(operation["reference"]["name"], "reference")
        self.assertIn("complex_part", operation["reference"])

    def test_fft_of_the_marquee_region(self) -> None:
        item_id, display = self._marquee_test_display("fft-marquee")
        marquee = display.viewer.marquee
        marquee.set_marquee(QRectF(1.0, 2.0, 5.0, 3.0))
        self.window.fft_active_stack()
        fft = next(i for i in self.window.experiment.items() if i.name == "fft-marquee_fft")
        # The marked region, cropped to even sizes as Partition region does.
        part = partition_stack(
            self.window.experiment.get(item_id).stack,
            (1.0, 2.0, 5.0, 3.0),
            source_name="fft-marquee",
        )
        self.assertEqual(fft.stack.data.shape, part.data.shape)
        self.assertEqual([n % 2 for n in fft.stack.data.shape[1:]], [0, 0])
        np.testing.assert_allclose(
            fft.stack.data[2],
            np.abs(np.fft.fftshift(np.fft.fft2(part.data[2].astype(np.float64)))),
            rtol=1e-5,
        )
        self.assertEqual(fft.stack.data_array.attrs["fft"]["region"], [1.0, 2.0, 5.0, 3.0])
        record = fft.stack.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(record["operation"], "fft")
        self.assertIn("roi", record)
        self.assertIsNotNone(marquee.marquee())  # kept, as athina's FFT keeps it
        # Without a marquee: the whole image.
        marquee.clear_marquee()
        self.window._set_active_window(item_id)
        self.window.fft_active_stack()
        whole = [i for i in self.window.experiment.items() if i.name.startswith("fft-marquee_fft")]
        self.assertEqual(whole[-1].stack.data.shape, (3, 10, 10))

    def test_fft_tells_of_the_pixels_it_transformed(self) -> None:
        # A ninth column, which is trimmed off, told of uneven steps (or hid them).
        def fft_of(name, x, region=None, values=None):
            stack = ImageStack(np.ones((2, 8, 9)) if values is None else values, name=name)
            stack.data_array = stack.data_array.assign_coords(x=("x", x, {"units": "eV"}))
            item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(stack.data_array, name=name))
            display = self.window.display_experiment_item(item_id)
            if region is not None:
                display.viewer.marquee.set_marquee(QRectF(*region))
            self.window.fft_active_stack()
            made = next(i for i in self.window.experiment.items() if i.name == f"{name}_fft")
            record = made.stack.data_array.attrs["pyathina_image_operations"][-1]
            return made.stack, record.get("mean_step_of_uneven_axes", []), self.window.statusBar().currentMessage()

        even = np.arange(9.0)
        end, inside = even.copy(), even.copy()
        end[8] = 10.0
        inside[6:8] = 6.019, 6.981
        for name, x, told in (("Fe", even, []), ("Co", end, []), ("Ni", inside, ["x"])):
            made, uneven, message = fft_of(name, x, (-0.5, -0.5, float(x[-1]) + 1.0, 8.0))
            with self.subTest(name):
                self.assertEqual(made.shape2d, (8, 8))
                self.assertEqual(uneven, told)
                self.assertEqual("uneven" in message, bool(told))
        # An energy that does not change, and a layer without a value.
        values = np.ones((2, 8, 9))
        values[1] = np.nan
        made, uneven, message = fft_of("Cu", np.full(9, 700.0), values=values)
        self.assertEqual((uneven, made.axis_units("x")), ([], "1/px"))
        self.assertIn("no mean step along x: kx per pixel", message)
        self.assertIn("layer 1 has no values", message)

    def test_domain_polar_plot_uses_prompted_equal_shape_datasets(self) -> None:
        angles = np.arange(20, dtype=float).reshape(1, 4, 5)
        radii = np.linspace(1.0, 2.0, 20).reshape(1, 4, 5)
        angle_id = self.window.add_stack_to_experiment(
            ImageStack(angles, name="angle-map")
        )
        radius_id = self.window.add_stack_to_experiment(
            ImageStack(radii, name="radius-map")
        )
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.settings.return_value = {
            "angle_item_id": angle_id,
            "radius_item_id": radius_id,
            "periodicity": 180,
            "angle_unit": "degrees",
            "direction": "ccw",
            "zero_location": "E",
            "bins": 180,
            "bin_width_degrees": 1.0,
            "statistic": "mean",
            "smoothing": 1,
            "absolute_radius": True,
            "normalize": False,
            "fill": True,
            "show_points": False,
            "color": "#1565c0",
            "title": "Domain polar plot",
        }
        with patch("pyathina.app_xmcd.DomainPolarDialog", return_value=dialog):
            self.window.make_domain_polar_plot()

        self.assertEqual(len(self.window.domain_polar_windows), 1)
        polar_window = self.window.domain_polar_windows[0]
        self.assertEqual(polar_window.settings["periodicity"], 180)
        self.assertEqual(polar_window.profile.base_theta_degrees.size, 180)

    def test_spectral_pca_opens_selected_snapshot_and_saves_new_folder(self) -> None:
        from tests.test_spectral_pca import mixture
        from pyathina.spectral_pca import fit_spectral_pca, pca_outputs

        item = self.window.experiment.add_stack(mixture())
        self.window._refresh_browser(select_id=item.item_id)
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        display.viewer.set_roi(.3, -.8, 1., .6)
        display.viewer.show_roi(True)
        original = item.stack.data.copy()
        self.window.analysis_tool_actions[0].trigger()
        self.assertEqual(len(self.window.spectral_pca_windows), 1)
        popup = self.window.spectral_pca_windows[0]
        self.assertIsNotNone(popup.mask)
        self.assertTrue(popup.mask.any())
        item.stack.data[:] = -10
        result = fit_spectral_pca(popup.source)
        outputs = pca_outputs(result, 2, source_metadata=popup.source_metadata, reconstruction=True)
        popup.save_requested.emit(item.item_id, outputs)
        popup.save_requested.emit(item.item_id, outputs)
        folders = self.window.experiment.folders(item.parent_id)
        pca_folders = [folder for folder in folders if folder.name.startswith("Mixture PCA")]
        self.assertEqual(len(pca_folders), 2)
        saved = self.window.experiment.items(pca_folders[0].folder_id)
        reconstructed = next(value for value in saved if value.name == "PCA reconstruction")
        np.testing.assert_allclose(reconstructed.stack.data, original, atol=1e-12)
        np.testing.assert_allclose(item.stack.data, -10)
        self.assertIs(self.window.stack_display_windows[item.item_id], display)
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        popup.close()
        self.app.processEvents()
        self.assertEqual(self.window.spectral_pca_windows, [])

    def test_xmld_completion_uses_snapshot_after_source_changes(self) -> None:
        from pyathina.xmld import DEFAULT_XMLD_CONSTRAINTS, DEFAULT_XMLD_FIT_FUNCTION
        angles = np.linspace(-np.pi / 2, np.pi / 2, 7)
        data = np.array([np.full((2, 3), 5 + np.cos(2 * a)) for a in angles])
        source_id = self.window.add_stack_to_experiment(ImageStack(data, name="original"))
        source = self.window.experiment.get(source_id)
        source.stack.data_array.attrs["acquisition"] = "captured"
        self.window._capture_xmld_fit_source(source)
        snapshot = self.window._xmld_fit_source_snapshot.stack
        result = fit_xmld_map(snapshot.data, angles)
        self.window._xmld_fit_settings = {
            "fit_function": DEFAULT_XMLD_FIT_FUNCTION, "constraints": DEFAULT_XMLD_CONSTRAINTS,
            "first_angle_degrees": -90., "angle_step_degrees": 30.,
            "angles_degrees": np.rad2deg(angles).tolist(), "multiple_initial_values": False,
            "initial_guesses": [0.], "initial_guesses_text": "0", "num_workers": 1, "fit_id": "snapshot-test",
        }
        source.name = "changed"
        source.stack = ImageStack(np.zeros((3, 4, 5)), name="changed")
        source.stack.data_array.attrs["acquisition"] = "changed"
        self.window._on_xmld_fit_finished(result)
        outputs = [item for item in self.window.experiment.items() if item.kind == "xmld fit map"]
        self.assertEqual(len(outputs), 3)
        for item in outputs:
            np.testing.assert_array_equal(item.stack.x_coords, snapshot.x_coords)
            np.testing.assert_array_equal(item.stack.y_coords, snapshot.y_coords)
            self.assertEqual(item.stack.shape2d, (2, 3))
            operation = item.metadata[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(operation["source"]["name"], "original")
            self.assertEqual(operation["source"]["snapshot_attrs"]["acquisition"], "captured")
        entry = self.window._available_xmld_fits()["snapshot-test"]
        with self.assertRaisesRegex(ValueError, "changed"):
            self.window._open_saved_xmld_fit(entry)
        # A different experiment must reject even a source with the same ID.
        self.window._xmld_fit_experiment = Experiment()
        with patch.object(self.window, "_on_xmld_fit_failed") as failed:
            self.window._on_xmld_fit_finished(result)
        failed.assert_called_once()
        self.window._cleanup_xmld_fit()
        for popup in list(self.window.xmld_fit_windows):
            popup.close()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
