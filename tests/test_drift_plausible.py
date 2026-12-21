"""Drift correction asks before it applies shifts larger than a tenth of
the image (the user's pick, A, 21 December 2026): images too different to
compare give a false correlation peak, and the correction was applied
without a word (200 to 550 px on XMLD images of other light angles)."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.app_alignment import implausible_shifts
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class RuleTests(unittest.TestCase):
    def test_more_than_a_tenth_of_the_image_along_y_or_x(self) -> None:
        # Limits: a tenth of 100 rows (10 px), and 8 px at least along x.
        shifts = np.array([[0.0, 0.0], [3.0, -7.5], [0.0, 8.5], [-11.0, 0.0]])
        self.assertEqual([label for label, _ in implausible_shifts(shifts, (100, 60))], ["2", "3"])
        self.assertEqual(implausible_shifts(shifts, (1024, 1024)), [])
        chunks = np.stack([shifts, np.zeros_like(shifts)])
        self.assertEqual(
            [label for label, _ in implausible_shifts(chunks, (100, 60))],
            ["chunk 0 layer 2", "chunk 0 layer 3"],
        )
        self.assertEqual(implausible_shifts(np.array([[np.nan, np.nan]]), (10, 10)), [])


class AskFirstTests(MainWindowTestCase):
    def finish(self, shifts, answer):
        window = self.window
        window._suppress_close_save_prompt = True
        data = np.random.default_rng(0).normal(size=(3, 40, 50))
        item_id = window.add_stack_to_experiment(ImageStack(data, name="drift"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        with patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()), patch(
            "pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()
        ):
            window.run_alignment()
        aligned = data + 1.0
        transforms = np.repeat(np.eye(3)[None], 3, axis=0)
        with patch.object(QMessageBox, "exec", return_value=answer) as asked:
            window._on_alignment_finished(aligned, np.asarray(shifts, float), transforms, ["translation"] * 3)
        QApplication.processEvents()
        return window.experiment.get(item_id).stack.data, data, asked

    def test_plausible_shifts_are_applied_without_a_question(self) -> None:
        now, before, asked = self.finish([[0, 0], [1.5, -2.0], [0.4, 3.0]], QMessageBox.StandardButton.Cancel)
        asked.assert_not_called()
        np.testing.assert_allclose(now, before + 1.0)

    def test_cancel_leaves_the_dataset_as_it_was(self) -> None:
        now, before, asked = self.finish([[0, 0], [1.0, 0], [0, 30.0]], QMessageBox.StandardButton.Cancel)
        asked.assert_called_once()
        np.testing.assert_array_equal(now, before)
        self.assertFalse(self.window._alignment_running)

    def test_apply_applies_them_anyway(self) -> None:
        now, before, asked = self.finish([[0, 0], [1.0, 0], [0, 30.0]], QMessageBox.StandardButton.Apply)
        asked.assert_called_once()
        np.testing.assert_allclose(now, before + 1.0)


class TheQuestionWhileTheThreadEndsTests(MainWindowTestCase):
    """In the real flow the worker's end also queues the thread's clean-up,
    which ran inside the question's own event loop and forgot the dataset:
    Apply then applied nothing (1.42.9)."""

    def start(self):
        window = self.window
        window._suppress_close_save_prompt = True
        data = np.random.default_rng(0).normal(size=(3, 40, 50))
        item_id = window.add_stack_to_experiment(ImageStack(data, name="drift"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        with patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()), patch(
            "pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()
        ):
            window.run_alignment()
        return item_id, data

    def answer(self, button):
        def exec_(box):
            self.window._cleanup_alignment_thread()  # what the queued slot does meanwhile
            return button
        return exec_

    def finish(self, button):
        item_id, data = self.start()
        transforms = np.repeat(np.eye(3)[None], 3, axis=0)
        with patch.object(QMessageBox, "exec", self.answer(button)):
            self.window._on_alignment_finished(data + 1.0, np.array([[0, 0], [1.0, 0], [0, 30.0]]), transforms, ["translation"] * 3)
        QApplication.processEvents()
        return item_id, data

    def test_apply_applies(self) -> None:
        item_id, data = self.finish(QMessageBox.StandardButton.Apply)
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.data, data + 1.0)

    def test_cancel_leaves_no_backup_and_no_running_task(self) -> None:
        item_id, data = self.finish(QMessageBox.StandardButton.Cancel)
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, data)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        title, _progress = self.window.task_center._rows["alignment"]
        self.assertTrue(title.text().endswith("cancelled"), title.text())


if __name__ == "__main__":
    unittest.main()
