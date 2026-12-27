"""Quitting athina (⌘Q, the Dock's Quit, the end of a session): the main
window is asked before all others.

Qt asks every window to close, in an order that changes from run to run,
until one refuses. The operation panels, which only hide, ended the quitting;
image windows were gone before the question whether to save, and the
experiment was saved without them."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QMessageBox,
    QWidget,
)

from pyathina import app_experiment_files
from pyathina.app_layout import CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5
from tests.main_window_case import MainWindowTestCase

QUESTION = "Save changes to my.h5 before closing?"
TEXT = {"id": "t1", "kind": "text", "points": [[5.0, 6.0]], "text": "domain A"}


class Bystander(QWidget):
    """A small window that notes when it is asked to close. Of many, some
    are nearly always asked before the main window when Qt asks them all."""

    def __init__(self, asked: list) -> None:
        super().__init__()
        self._asked = asked
        self.show()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._asked.append(self)
        super().closeEvent(event)


class QuitTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "my.h5"
        window = self.window
        window.show()
        for name in ("a", "b"):
            item_id = window.add_stack_to_experiment(
                ImageStack(np.random.default_rng(1).random((3, 8, 9)), name=name)
            )
            window.display_experiment_item(item_id)
        window._show_processing_window()
        window._show_1d_operations_window()
        window._show_4d_processing_window()
        for _ in range(20):  # until the windows have their final sizes
            QTest.qWait(300)
            window.save_experiment_file(self.path)
            QTest.qWait(50)
            if not window._experiment_has_unsaved_changes():
                break
        self.asked: list = []
        self.bystanders = [Bystander(self.asked) for _ in range(60)]
        self.addCleanup(lambda: [window.close() for window in self.bystanders])
        self.questions: list[str] = []
        self.answer = "Cancel"
        # The question whether to save is a box with buttons of its own.
        patcher = patch.object(QMessageBox, "exec", lambda box: self._press(box))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _press(self, box) -> int:
        self.questions.append(box.text())
        next(button for button in box.buttons() if button.text() == self.answer).click()
        return 0

    def quit(self, *meanwhile, wait: int = 100) -> bool:
        """⌘Q while athina runs; whether it ended. ``meanwhile``: (ms, what
        happens then); ``wait``: for so long after the answer (ms), more than
        enough when the quit itself ends athina."""
        stays_open = QTimer()  # stopped below: exit() outlives an event loop
        stays_open.setSingleShot(True)
        stays_open.timeout.connect(lambda: self.app.exit(1))
        stays_open.start(30_000)

        def ask() -> None:
            self.app.quit()
            stays_open.start(wait)

        for milliseconds, action in ((0, ask), *meanwhile):
            QTimer.singleShot(milliseconds, action)
        ended = self.app.exec() == 0
        stays_open.stop()
        return ended

    @staticmethod
    def visible() -> set:
        return {
            widget for widget in QApplication.topLevelWidgets()
            if widget.isVisible() and not isinstance(widget, QMessageBox)
        }

    def change(self) -> None:
        self.window.experiment.items()[0].name = "renamed"
        self.window._mark_experiment_dirty("test")

    def test_one_quit_is_enough(self) -> None:
        self.assertTrue(self.window.processing_window.isVisible())
        self.assertTrue(self.quit())
        self.assertEqual(self.questions, [])
        self.assertEqual(self.visible(), set())

    def test_nothing_closes_when_the_question_is_cancelled(self) -> None:
        self.change()
        before = self.visible()
        self.assertGreater(len(before), 64)
        self.assertFalse(self.quit())
        self.assertEqual(self.questions, [QUESTION])
        self.assertEqual(self.asked, [])
        self.assertEqual(self.visible(), before)
        # The system, which may be shutting down, is told so.
        event = QEvent(QEvent.Type.Quit)
        QApplication.sendEvent(self.app, event)
        self.assertFalse(event.isAccepted())

    def test_the_experiment_is_saved_with_all_that_was_open(self) -> None:
        window = self.window
        first = window.experiment.items()[0]
        window.display_experiment_item(first.item_id)  # a second window of it
        [second] = window.additional_stack_display_windows.values()
        second.use_own_drawing([TEXT])
        # A transient stack goes with its window, unless it was saved.
        window.make_transient_stack_from_selected(
            [item.item_id for item in window.experiment.items()]
        )
        QTest.qWait(30)
        self.answer = "Save"
        self.assertTrue(self.quit())
        self.assertEqual(self.questions, [QUESTION])
        saved = load_experiment_hdf5(self.path)
        self.assertEqual(
            [item.name for item in saved.items()], ["a", "b", "ath_tr_stack"]
        )
        layout = saved.metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY]
        self.assertEqual(len(layout["windows"]), 3)
        [more] = layout["more_windows"].values() if isinstance(
            layout["more_windows"], dict
        ) else layout["more_windows"]
        self.assertEqual([record["text"] for record in more["own_drawing"]], ["domain A"])
        self.assertTrue(layout["processing_visible"])
        self.assertTrue(layout["four_d_processing_visible"])

    def test_a_second_quit_is_no_answer(self) -> None:
        # Qt answered the open question with Cancel, and athina ended unsaved
        # (a quit from code: macOS holds ⌘Q back while a question is open).
        self.change()
        before = self.visible()
        box: list = []

        def look() -> None:
            question = QApplication.activeModalWidget()
            if isinstance(question, QMessageBox):  # (gone once it is answered)
                box.append(question.text())
                question.reject()

        with patch.object(QMessageBox, "exec", lambda box: QDialog.exec(box)):
            self.assertFalse(self.quit((60, self.app.quit), (200, look)))
        self.assertEqual(box, [QUESTION])
        self.assertEqual(self.visible(), before)
        self.assertEqual(self.asked, [])

    def test_a_second_quit_waits_for_the_save_of_the_first(self) -> None:
        # athina ended though the save had failed.
        self.change()
        self.answer = "Save"
        before = self.visible()
        save = app_experiment_files.save_experiment_hdf5
        saves = []

        def slowly(*args, **options):
            saves.append(args)
            time.sleep(0.3)
            if len(saves) == 1:
                raise OSError("The disk is full")
            return save(*args, **options)

        second = (100, self.app.quit)
        with patch.object(app_experiment_files, "save_experiment_hdf5", slowly), patch(
            "PyQt6.QtWidgets.QMessageBox.critical"
        ) as said, patch("pyathina.app_experiment_files.logger"):
            self.assertFalse(self.quit(second))
            self.assertIn("The disk is full", said.call_args.args[2])
            self.assertEqual((self.asked, self.visible()), ([], before))
            self.assertTrue(self.quit(second))
        self.assertEqual(len(saves), 2)
        self.assertEqual(
            [item.name for item in load_experiment_hdf5(self.path).items()],
            ["renamed", "b"],
        )

    def test_a_dialog_keeps_athina_open(self) -> None:
        # As it does for the main window's close button.
        question = QMessageBox(self.window)
        question.setStandardButtons(
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel
        )
        question.setModal(True)
        of_athina = QDialog()
        of_athina.setModal(True)
        of_the_window = QDialog(self.window)
        of_the_window.setWindowModality(Qt.WindowModality.WindowModal)
        for dialog in (question, of_athina, of_the_window):
            self.addCleanup(dialog.deleteLater)
            with self.subTest(dialog):
                dialog.show()
                before = self.visible()
                self.assertFalse(self.quit())
                self.assertTrue(dialog.isVisible())
                self.assertEqual((self.asked, self.visible()), ([], before))
                dialog.close()
        self.assertTrue(self.quit())

    def test_a_message_closes_and_athina_quits(self) -> None:
        # macOS lets ⌘Q through while one of these is open. athina is asked
        # again once it is gone.
        window = self.window
        ok = QMessageBox.StandardButton.Ok

        def message() -> None:
            box = QMessageBox(window)
            box.setStandardButtons(ok)
            QDialog.exec(box)

        class OpenWindow(QDialog):
            """In place of a real file dialog, which on a Mac writes into the
            user's own Qt settings, whatever settings athina was given."""

        def open_window() -> None:
            OpenWindow(window).exec()

        self.change()
        before = self.visible()
        for show in (message, open_window):
            left_open = []

            def busy() -> None:
                show()
                left_open.append(self.visible())  # what comes after it

            with self.subTest(show), patch("pyathina.app.QFileDialog", OpenWindow):
                self.questions.clear()
                QTimer.singleShot(0, busy)
                self.assertFalse(self.quit(wait=1000))
                self.assertEqual(left_open, [before])
                self.assertEqual((self.asked, self.visible()), ([], before))
                self.assertEqual(self.questions, [QUESTION])
        self.answer = "Discard"
        QTimer.singleShot(0, message)
        self.assertTrue(self.quit(wait=1000))
        self.assertEqual(self.visible(), set())

    def _open_color_dialog(self) -> QColorDialog:
        """As a click on a color handle of an image's histogram."""
        display = next(iter(self.window.stack_display_windows.values()))
        gradient = display.viewer.hist.gradient
        gradient.raiseColorDialog(next(iter(gradient.ticks)))
        self.assertIs(QApplication.activeModalWidget(), gradient.colorDialog)
        return gradient.colorDialog

    def test_a_color_dialog_that_blocks_nothing_is_no_reason_to_stay(self) -> None:
        self.change()
        dialog = self._open_color_dialog()
        self.assertFalse(self.quit())
        self.assertEqual(self.questions, [QUESTION])
        self.assertTrue(dialog.isVisible())
        self.answer = "Discard"
        self.assertTrue(self.quit())

    def test_a_color_dialog_does_not_outlive_the_main_window(self) -> None:
        # Closed by its button, the main window left athina running with it.
        dialog = self._open_color_dialog()
        self.assertTrue(self.window.close())
        self.assertFalse(dialog.isVisible())

    def test_work_in_progress_goes_on(self) -> None:
        window = self.window
        before = self.visible()
        for busy in ("_saving", "_chunk_runs"):
            with self.subTest(busy), patch.object(window, busy, 1):
                self.assertFalse(self.quit())
                self.assertEqual((self.asked, self.visible()), ([], before))
        # A PCA window that is asked to close stops its run.
        window._set_active_window(window.experiment.items()[0].item_id)
        window.open_spectral_pca()
        [pca] = window.spectral_pca_windows
        with patch.object(type(pca), "is_running", True), patch.object(
            pca, "cancel_analysis"
        ) as cancelled, patch(
            "PyQt6.QtWidgets.QMessageBox.information"
        ) as said:
            self.assertFalse(self.quit())
        self.assertIn("Wait for drift correction", said.call_args.args[2])
        cancelled.assert_not_called()
        self.assertEqual(self.visible(), before | {pca})

    def test_edit_data_stays_open_when_the_question_is_cancelled(self) -> None:
        window = self.window
        item = window.experiment.items()[0]
        window.show_data_editor(item.item_id)
        editor = window._data_editors[item.item_id]
        value = float(item.stack.data[0, 0, 0])
        for act in (self.quit, lambda: window.create_new_experiment()):
            for answer, expected in (
                (QMessageBox.StandardButton.Discard, value),
                (QMessageBox.StandardButton.Save, 7.0),
            ):
                with self.subTest(act=act, answer=answer), patch(
                    "PyQt6.QtWidgets.QMessageBox.question", return_value=answer
                ) as question:
                    self.questions.clear()
                    self.change()
                    index = editor.model.index(0, 0)
                    self.assertTrue(editor.model.setData(index, "7"))
                    self.assertFalse(act())
                    question.assert_called_once()
                    self.assertEqual(len(self.questions), 1)
                    self.assertTrue(editor.isVisible())
                    self.assertFalse(editor.has_changes())
                    self.assertAlmostEqual(float(index.data()), expected, places=5)
                    item.stack.data[0, 0, 0] = value
                    window._refresh_data_editor(item)
        # Neither applied nor dropped (Cancel; a drift correction of the
        # dataset refuses Apply): athina does not go on asking.
        editor.model.setData(editor.model.index(0, 0), "7")
        self.questions.clear()
        for answer in (
            QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save,
        ):
            with self.subTest(answer), patch(
                "PyQt6.QtWidgets.QMessageBox.question", return_value=answer
            ), patch.object(editor, "_apply_callback", return_value=False) as applied:
                self.assertFalse(self.quit())
                self.assertEqual(applied.called, answer == QMessageBox.StandardButton.Save)
                self.assertEqual(self.questions, [])
                self.assertTrue(editor.has_changes())

    def test_a_panel_still_only_hides_when_it_is_closed(self) -> None:
        window = self.window
        for panel in (
            window.processing_window,
            window.one_d_operations_window,
            window.four_d_processing_window,
        ):
            self.assertFalse(panel.close())
            self.assertFalse(panel.isVisible())
        self.assertTrue(window.isVisible())
        window._show_processing_window()
        self.assertTrue(window.processing_window.isVisible())


if __name__ == "__main__":
    unittest.main()
