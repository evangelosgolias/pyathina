"""What the dialogs show is what they do (the fifth hunt, 21 December 2026):
units taken from the dataset, a preview equal to the result, a typed note
not lost, a one-point axis that follows its start."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.band_sharpen import sharpen_stack
from pyathina.experiment import USER_NOTE_METADATA_KEY
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class CurvatureTests(unittest.TestCase):
    def test_each_layer_of_a_stack_is_scaled_by_itself(self) -> None:
        # C₀ came from the whole stack: a dim layer beside a bright one came
        # out as a plain second derivative, unlike its preview.
        y, x = np.mgrid[0:40, 0:50]
        band = np.exp(-((y - 0.02 * (x - 25) ** 2 - 10) ** 2) / 8.0)
        flat = np.zeros_like(band)

        def stack(*layers) -> ImageStack:
            return ImageStack(np.stack(layers), name="arpes").with_linear_axis_ranges(
                x_range=(-10, 10), y_range=(16, 17)
            )

        for method, axes in (("curvature2d", ("y", "x")), ("curvature", ("x",))):
            with self.subTest(method=method):
                both = sharpen_stack(stack(band, 20 * band, flat), method, axes).data
                alone = sharpen_stack(stack(band), method, axes).data[0]
                np.testing.assert_allclose(both[0], alone, rtol=1e-12, atol=1e-12)
                # The bright layer: the same shape, only the scale differs.
                np.testing.assert_allclose(
                    both[1] / np.abs(both[1]).max(), alone / np.abs(alone).max(), rtol=1e-9, atol=1e-9
                )
                np.testing.assert_array_equal(both[2], 0.0)  # a flat layer has none
                with self.assertRaises(ValueError):
                    sharpen_stack(stack(flat, flat), method, axes)


class DialogTests(MainWindowTestCase):
    def test_the_polar_plot_opens_on_a_complex_angle_map(self) -> None:
        from pyathina.domain_polar import DomainPolarDialog

        phase = self.window.experiment.add_stack(ImageStack(np.exp(1j * np.ones((1, 4, 4))), name="c"))
        radius = self.window.experiment.add_stack(ImageStack(np.ones((1, 4, 4)), name="r"))
        dialog = DomainPolarDialog([phase, radius], [phase.item_id, radius.item_id])  # raised ComplexWarning
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.settings()["angle_item_id"], phase.item_id)

    def test_the_polar_plot_reads_a_map_in_rad_as_radians(self) -> None:
        from pyathina.domain_polar import DomainPolarDialog

        rng = np.random.default_rng(0)
        angles = np.where(rng.random((1, 20, 20)) < 0.5, np.deg2rad(30.0), np.deg2rad(120.0))
        phase = self.window.experiment.add_stack(ImageStack(angles, name="phase"))
        phase.stack.data_array.attrs["units"] = "rad"
        degrees = self.window.experiment.add_stack(ImageStack(np.degrees(angles), name="deg"))
        degrees.stack.data_array.attrs["units"] = "deg"
        dialog = DomainPolarDialog([phase, degrees], [phase.item_id, degrees.item_id])
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.settings()["angle_unit"], "radians")
        dialog.cmb_angle.setCurrentIndex(dialog.cmb_angle.findData(degrees.item_id))
        self.assertEqual(dialog.settings()["angle_unit"], "degrees")
        # The width used is the width shown: 180° in whole bins.
        dialog.spin_bin_width.setValue(7.0)
        dialog.spin_bin_width.editingFinished.emit()
        self.assertAlmostEqual(dialog.spin_bin_width.value(), round(180.0 / 26, 2))
        self.assertEqual(dialog.settings()["bins"], 26)

    def test_a_class_mask_of_maps_resized_since_raises_nothing(self) -> None:
        # The picture was of the maps before the change: saving a class
        # mask broadcast maps of two sizes.
        window = self.window
        window._suppress_close_save_prompt = True
        rng = np.random.default_rng(0)
        a = window.add_stack_to_experiment(ImageStack(rng.random((1, 28, 34)), name="a"))
        b = window.add_stack_to_experiment(ImageStack(rng.random((1, 28, 34)), name="b"))
        window.show_rgb_composite([a, b])
        composite = window.rgb_composite_window
        composite.set_mode("classes")
        composite.refresh()
        window._console_window().run_igor_command("InsertPoints/M=1 0,1, b")
        self.assertIsNone(composite.save_class_mask(1))
        self.assertIn("differ in size", composite.lbl_error.text())

    def test_a_typed_note_is_not_lost_on_escape(self) -> None:
        window = self.window
        window._suppress_close_save_prompt = True
        item_id = window.add_stack_to_experiment(ImageStack(np.zeros((1, 4, 4)), name="a"))
        window.show_item_metadata(item_id)
        dialog = window.metadata_windows[item_id]
        dialog.note_edit.setPlainText("domains vanish above 340 K")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as asked:
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        QApplication.processEvents()
        asked.assert_called_once()
        self.assertTrue(dialog.isVisible())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Save):
            dialog.reject()
        QApplication.processEvents()
        note = window.experiment.get(item_id).metadata[USER_NOTE_METADATA_KEY]
        self.assertEqual(note["text"], "domains vanish above 340 K")
        # Saved, or not changed: closing asks nothing.
        window.show_item_metadata(item_id)
        dialog = window.metadata_windows[item_id]
        with patch.object(QMessageBox, "question") as asked:
            dialog.reject()
        asked.assert_not_called()

    def test_a_one_point_axis_follows_its_start(self) -> None:
        from pyathina.operation_dialogs import DatasetScalingDialog

        dialog = DatasetScalingDialog(ImageStack(np.zeros((1, 4, 4)), name="img"))
        self.addCleanup(dialog.deleteLater)
        row = dialog._rows["z"]
        row["start"].setText("708.5")
        row["start"].editingFinished.emit()
        ranges, _labels, _units = dialog.scaling()
        self.assertEqual(ranges["z"], (708.5, 708.5))


if __name__ == "__main__":
    unittest.main()
