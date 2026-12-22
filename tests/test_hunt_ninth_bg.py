"""The ninth hunt, reader BG: thresholds of any size, Fit XMLD map's typed
texts, empty layers, the HDF5 import profile, the names of a DAT folder, and
a drift ROI off the image."""

from __future__ import annotations

import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina.image_operations import remove_background, threshold_image_stack
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DomainSegmentationDialog, ThresholdDialog
from pyathina.particle_analysis import ParticleAnalysisWindow
from pyathina.xmcd import segment_domains
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def two_particles(scale: float = 1.0) -> np.ndarray:
    """1 with a square of 36 and a rectangle of 48 pixels of 5."""
    image = np.ones((40, 40))
    image[10:16, 10:16] = 5.0
    image[25:31, 20:28] = 5.0
    return image * scale


class ThresholdsOfAnySizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def type_into(box, text: str) -> None:
        box.lineEdit().setText(text)
        box.interpretText()

    def test_a_typed_threshold_is_kept_at_every_scale(self) -> None:
        stack = ImageStack(two_particles()[None], name="s")
        for dialog_type in (ThresholdDialog, DomainSegmentationDialog):
            dialog = dialog_type(stack)
            self.addCleanup(dispose, dialog)
            box = dialog.spin_threshold
            for text in ("3e-13", "3.123456789e-11", "-2.5e-7", "0.1234567", "42", "3e13"):
                with self.subTest(dialog=dialog_type.__name__, typed=text):
                    self.type_into(box, text)
                    self.assertEqual(dialog.threshold_value(), float(text))
                    # Leaving the box reads its own text again.
                    box.interpretText()
                    self.assertEqual(dialog.threshold_value(), float(text))

    def test_the_mask_of_a_small_current(self) -> None:
        stack = ImageStack(two_particles(1e-11)[None], name="s")
        dialog = ThresholdDialog(stack)
        self.addCleanup(dispose, dialog)
        self.type_into(dialog.spin_threshold, "3e-11")
        mask = threshold_image_stack(stack, method="manual", threshold=dialog.threshold_value())
        self.assertEqual(int(mask.data.sum()), 36 + 48)

    def test_ordinary_numbers_look_as_before(self) -> None:
        dialog = ThresholdDialog(ImageStack(two_particles()[None], name="s"))
        self.addCleanup(dispose, dialog)
        box = dialog.spin_threshold
        self.assertEqual(box.text(), "0.000000")
        self.type_into(box, "1234.5")
        self.assertEqual(box.text(), "1234.500000")
        box.setValue(1.1)
        box.stepBy(-1)
        self.assertEqual((box.value(), box.text()), (0.1, "0.100000"))
        self.type_into(box, "3e-11")
        self.assertEqual(box.text(), "3e-11")

    def test_particle_analysis_starts_manual_where_otsu_splits(self) -> None:
        # Otsu's border of the levels 1 and 5 is 3, in every unit.
        for scale, text in ((1e-13, "3e-13"), (1e-11, "3e-11"), (1.0, "3.00000000"), (1e13, "30000000000000.00000000")):
            with self.subTest(scale=scale):
                window = ParticleAnalysisWindow("p", ImageStack(two_particles(scale)[None], name="p"))
                self.addCleanup(dispose, window)
                self.assertEqual(window.spin_manual.text(), text)
                window.spin_sigma.setValue(0.0)
                window.cmb_threshold.setCurrentIndex(window.cmb_threshold.findData("manual"))
                window.update_analysis()
                self.assertEqual([row["area_px"] for row in window.result.measurements], [36, 48])
                self.type_into(window.spin_local_offset, repr(0.5 * scale))
                self.assertEqual(window.parameters()["local_offset"], 0.5 * scale)


class EmptyLayerTests(MainWindowTestCase):
    """A layer without values (XMCD of two layers of zeros) stays empty; it
    refused the operation on the layers beside it."""

    def setUp(self) -> None:
        super().setUp()
        image = two_particles()
        self.stack = ImageStack(np.stack([image, np.full((40, 40), np.nan), 2.0 * image]), name="s")

    def test_the_other_layers_are_processed(self) -> None:
        mask = threshold_image_stack(self.stack, method="manual", threshold=3.0).data
        self.assertEqual([int(np.nansum(layer)) for layer in mask], [84, 0, 84])
        self.assertTrue(np.isnan(mask[1]).all())
        domains = segment_domains(
            self.stack, method="manual", mode="bright", manual_threshold=3.0, apply_all_layers=True
        ).data
        self.assertEqual([int(layer.sum()) for layer in domains], [84, 0, 84])
        # A plane is its own background: nothing is left of it.
        plane = np.add.outer(np.arange(40.0), 2.0 * np.arange(40.0))
        planes = ImageStack(np.stack([plane, np.full((40, 40), np.nan), -plane]), name="p")
        for method in ("surface", "x_profile", "y_profile"):
            with self.subTest(method=method):
                left = remove_background(planes, method=method, order=1).data
                np.testing.assert_allclose(left[[0, 2]], 0.0, atol=1e-9)
                self.assertTrue(np.isnan(left[1]).all())

    def test_an_empty_layer_alone_is_refused(self) -> None:
        only = {"apply_all_layers": False, "current_index": 1}
        empty = ImageStack(self.stack.data[1:2], name="e")
        for stack, layers in ((self.stack, only), (empty, {"apply_all_layers": True})):
            with self.assertRaises(ValueError):
                threshold_image_stack(stack, method="otsu", **layers)
            with self.assertRaises(ValueError):
                remove_background(stack, method="surface", **layers)
            with self.assertRaises(ValueError):
                segment_domains(stack, **layers)

    def run_dialog(self, command: str, dialog: str, stack: ImageStack, *, all_chunks: bool = False, **answers):
        """``command`` on ``stack`` with the dialog accepted: the messages,
        the status line and the dataset."""
        item = self.window.experiment.add_stack(stack, name=stack.name)
        item.all_chunks = all_chunks
        self.window.display_experiment_item(item.item_id)
        with (
            mock.patch(f"pyathina.operation_dialogs.{dialog}.exec", return_value=QDialog.DialogCode.Accepted),
            mock.patch(f"pyathina.operation_dialogs.{dialog}.apply_all_layers", return_value=True),
            mock.patch.object(QMessageBox, "warning") as warning,
        ):
            getattr(self.window, command)()
        messages = [call.args[2] for call in warning.call_args_list]
        return messages, self.window.statusBar().currentMessage(), item

    def test_the_status_line_names_the_empty_layer(self) -> None:
        for command, dialog in (
            ("threshold_active_image", "ThresholdDialog"),
            ("remove_active_background", "BackgroundRemovalDialog"),
            ("segment_active_domains", "DomainSegmentationDialog"),
        ):
            with self.subTest(command=command):
                messages, status, _item = self.run_dialog(command, dialog, self.stack)
                self.assertEqual(messages, [])
                self.assertIn("; layer 1 has no values", status)
        full = ImageStack(self.stack.data[[0, 2]], name="full")
        _messages, status, _item = self.run_dialog("threshold_active_image", "ThresholdDialog", full)
        self.assertNotIn("no values", status)

    def test_an_empty_chunk_stays_empty(self) -> None:
        image = two_particles()
        chunks = np.stack([np.full((2, 40, 40), np.nan), np.stack([image, image]), self.stack.data[:2]])
        messages, status, item = self.run_dialog(
            "threshold_active_image", "ThresholdDialog", ImageStack(chunks.astype(np.float32), name="four"),
            all_chunks=True,
        )
        self.assertEqual(messages, [])
        self.assertIn("; layers 0, 1 of chunk 0, layer 1 of chunk 2 have no values", status)
        # Manual, 0: every pixel with a value is in the mask.
        np.testing.assert_array_equal(item.full_stack.data, np.where(np.isfinite(chunks), 1.0, np.nan))
        nothing = ImageStack(np.full((2, 2, 40, 40), np.nan), name="nothing")
        messages, _status, _item = self.run_dialog(
            "threshold_active_image", "ThresholdDialog", nothing, all_chunks=True
        )
        self.assertEqual(messages, ["Thresholding requires at least one finite pixel."])


class DriftRoiOffTheImageTests(MainWindowTestCase):
    def align(self, *roi: float):
        """Drift correction with Use ROI and this rectangle: the messages
        and the ROI in pixels the worker got (None: not started)."""
        item_id = self.window.add_stack_to_experiment(ImageStack(np.stack([two_particles()] * 2), name="drift"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.processing.chk_alignment_roi.setChecked(True)
        self.window.stack_display_windows[item_id].viewer.set_roi(*roi)
        with (
            mock.patch("pyathina.app_alignment.AlignmentWorker") as worker,
            mock.patch("pyathina.app_alignment.create_alignment_thread"),
            mock.patch.object(QMessageBox, "warning") as warning,
        ):
            self.window.run_alignment()
        self.window._alignment_running = False
        used = worker.call_args.kwargs["roi"] if worker.called else None
        backup = self.window.experiment.backup_for(item_id)
        self.assertEqual(backup is not None, worker.called)
        return [call.args[2] for call in warning.call_args_list], used

    def test_a_roi_off_the_image_is_refused(self) -> None:
        # It took the whole image, without saying so.
        for roi in ((500.0, 500.0, 20.0, 20.0), (10.0, -60.0, 20.0, 20.0)):
            with self.subTest(roi=roi):
                self.assertEqual(self.align(*roi), (["The ROI does not overlap the image."], None))

    def test_a_roi_of_one_row_or_column_is_refused(self) -> None:
        # Also what is left of one that lies mostly off the image (40 x 40).
        for roi, what in (
            ((10.0, 11.6, 20.0, 0.8), "row"), ((4.6, 5.0, 0.8, 20.0), "column"), ((38.6, 5.0, 30.0, 20.0), "column"),
        ):
            with self.subTest(roi=roi):
                messages, used = self.align(*roi)
                self.assertEqual(
                    messages, [f"The ROI covers only one {what} of pixels of the image: draw a larger one."]
                )
                self.assertIsNone(used)
        self.assertEqual(self.align(4.6, 11.6, 1.8, 1.8), ([], (5, 12, 2, 2)))

    def test_a_roi_partly_off_the_image_is_what_lies_on_it(self) -> None:
        # Pixels are 1 wide around 0, 1, …: -10.5 to 19.5 holds 0 to 19.
        self.assertEqual(self.align(-10.5, 4.5, 30.0, 25.0), ([], (0, 5, 20, 25)))
