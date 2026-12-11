"""Work on every chunk of 4D data runs in a worker thread (the design
review's suggestion 4, 2026-12-11): pyathina.background_run and
MainWindow._map_chunks_with_progress."""

from __future__ import annotations

import ast
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QMessageBox, QPushButton

from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.chunks import ChunkRunCancelled
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase

APP = Path(__file__).resolve().parent.parent / "pyathina" / "app.py"


def four_d(name: str = "series", chunks: int = 4) -> ImageStack:
    values = np.arange(chunks * 3 * 6 * 8, dtype=np.float32).reshape(chunks, 3, 6, 8)
    return ImageStack(values, name=name)


def stop_reason(done: int, total: int) -> ChunkRunCancelled:
    return ChunkRunCancelled(f"Cancelled after {done} of {total}")


def when(condition, then) -> None:
    """Run ``then`` in the GUI thread once ``condition()`` holds (checked
    from the event loop the work waits in)."""
    if condition():
        then()
    else:
        QTimer.singleShot(5, lambda: when(condition, then))


class RunWithProgressTests(MainWindowTestCase):
    def test_the_work_runs_in_a_worker_thread_while_events_go_on(self) -> None:
        seen = {}
        ticks = []
        timer = QTimer()
        timer.timeout.connect(lambda: ticks.append(1))
        timer.start(5)

        def work(progress):
            seen["thread"] = threading.current_thread()
            for step in range(1, 4):
                time.sleep(0.1)  # a chunk: the GUI thread goes on meanwhile
                progress(step, 3)
            return "result"

        dialog = WorkProgressDialog("Working…", 3)
        try:
            self.assertEqual(run_with_progress(work, dialog, stop_reason), "result")
        finally:
            timer.stop()
            dialog.deleteLater()
        self.assertIsNot(seen["thread"], threading.main_thread())
        self.assertGreaterEqual(len(ticks), 3)  # the event loop ran during the work
        self.assertEqual(dialog.windowModality(), Qt.WindowModality.ApplicationModal)

    def test_errors_come_back_to_the_gui_thread(self) -> None:
        def work(progress):
            raise MemoryError("too big")

        dialog = WorkProgressDialog("Working…", 1)
        with self.assertRaisesRegex(MemoryError, "too big"):
            run_with_progress(work, dialog, stop_reason)
        dialog.deleteLater()

    def test_cancel_stops_the_work_at_its_next_step_and_keeps_the_dialog(self) -> None:
        dialog = WorkProgressDialog("Working…", 5, stopping_text="Stopping after this chunk…")
        dialog.setMinimumDuration(0)
        dialog.setValue(0)  # as _map_chunks_with_progress: shown after the minimum duration
        started = threading.Event()
        steps = []

        def work(progress):
            for step in range(1, 6):
                started.set()
                time.sleep(0.05)
                steps.append(step)
                progress(step, 5)
            return "done"

        button = dialog.findChild(QPushButton)
        when(started.is_set, button.click)
        with self.assertRaisesRegex(ChunkRunCancelled, r"Cancelled after \d of 5"):
            run_with_progress(work, dialog, stop_reason)
        self.assertLess(len(steps), 5)
        # The dialog stays, blocking the windows, until the work stopped;
        # its caller closes it.
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.labelText(), "Stopping after this chunk…")
        self.assertFalse(button.isEnabled())
        dialog.close()  # asks to stop again: nothing happens
        self.assertTrue(dialog.isVisible())
        dialog.finish()
        self.assertFalse(dialog.isVisible())

    def test_stopping_does_not_widen_the_dialog(self) -> None:
        long_text = "Stopping after this chunk, which may take rather longer than the dialog is wide…"
        dialog = WorkProgressDialog("Work…", 2, stopping_text=long_text)
        dialog.show()
        width = dialog.width()
        dialog.request_stop()
        self.assertEqual(dialog.width(), width)
        self.assertLess(len(dialog.labelText()), len(long_text))  # shortened to fit
        dialog.finish()

    def test_esc_and_the_close_button_ask_to_stop(self) -> None:
        for ask in ("reject", "close"):
            with self.subTest(ask):
                dialog = WorkProgressDialog("Working…", 2)
                dialog.show()
                getattr(dialog, ask)()
                self.assertTrue(dialog.stop.is_set())
                self.assertTrue(dialog.isVisible())
                dialog.hide()
                dialog.deleteLater()

    def test_a_cancel_after_the_last_step_still_cancels(self) -> None:
        dialog = WorkProgressDialog("Working…", 1)
        finished = threading.Event()
        pressed = threading.Event()

        def work(progress):
            progress(1, 1)
            finished.set()
            pressed.wait(5)
            return "finished"

        def press() -> None:
            dialog.canceled.emit()
            pressed.set()

        when(finished.is_set, press)
        with self.assertRaisesRegex(ChunkRunCancelled, "after 1 of 1"):
            run_with_progress(work, dialog, stop_reason)
        dialog.deleteLater()


class ChunkRunWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.item_id = self.window.add_stack_to_experiment(four_d())
        self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id)
        self.item = self.window.experiment.get(self.item_id)
        self.item.all_chunks = True

    def tearDown(self) -> None:
        for _key, display in list(self.window._all_stack_display_entries()):
            display.close()
        super().tearDown()

    def test_every_chunk_runs_in_a_worker_thread_with_the_same_result(self) -> None:
        threads = set()

        def double_reversed(stack: ImageStack) -> ImageStack:
            threads.add(threading.current_thread())
            return ImageStack(np.asarray(stack.data)[::-1] * 2)

        result = self.window._per_chunk(self.item, double_reversed)
        expected = four_d().map_chunks(lambda s: ImageStack(np.asarray(s.data)[::-1] * 2))
        np.testing.assert_array_equal(result.data, expected.data)
        self.assertTrue(threads)
        self.assertNotIn(threading.main_thread(), threads)

    def test_the_dialog_goes_when_the_run_ends(self) -> None:
        def slow(stack: ImageStack) -> ImageStack:
            time.sleep(0.15)  # long enough for the dialog to show (400 ms)
            return stack

        self.window._per_chunk(self.item, slow)
        self.assertFalse([d for d in self.window.findChildren(WorkProgressDialog) if d.isVisible()])

    def test_autosave_waits_while_the_chunks_run(self) -> None:
        busy = []

        def slow(stack: ImageStack) -> ImageStack:
            time.sleep(0.05)
            return stack

        QTimer.singleShot(0, lambda: busy.append(self.window._long_processing_running()))
        self.window._per_chunk(self.item, slow)
        self.assertEqual(busy, [True])
        self.assertFalse(self.window._long_processing_running())

    def test_a_cancelled_command_says_so_and_changes_nothing(self) -> None:
        before = np.array(self.item.full_stack.data, copy=True)

        def press_cancel() -> None:
            self.window.findChildren(WorkProgressDialog)[0].canceled.emit()

        when(lambda: bool(self.window.findChildren(WorkProgressDialog)), press_cancel)
        with patch.object(QMessageBox, "warning") as warning:
            self.window.flip_active_stack()  # before, the Cancel went on as an "Unexpected error"
        self.assertEqual(warning.call_args[0][1], "Flip stack")
        self.assertRegex(warning.call_args[0][2], r"Cancelled after \d of 4 chunks; series is unchanged\.")
        np.testing.assert_array_equal(self.window.experiment.get(self.item_id).full_stack.data, before)
        self.assertNotIn("flip_stack", str(self.item.full_stack.data_array.attrs))


class ChunkOperationSourceTests(unittest.TestCase):
    """What runs on every chunk runs in a worker thread: the operations
    app.py hands to _per_chunk (and _run_on_shown_part) must not read
    windows, dialogs or the main window while they run."""

    FORBIDDEN = {"self", "display", "dialog", "window", "viewer", "panel", "QApplication", "QMessageBox"}

    def test_chunk_operations_read_no_window(self) -> None:
        tree = ast.parse(APP.read_text())
        problems = []
        checked = 0
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef):
                continue
            for call in ast.walk(func):
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
                    continue
                position = {"_per_chunk": 1, "_run_on_shown_part": 2}.get(call.func.attr)
                if position is None or len(call.args) <= position:
                    continue
                operation = call.args[position]
                if isinstance(operation, ast.Name):
                    definitions = [
                        node for node in ast.walk(func)
                        if getattr(node, "lineno", call.lineno) < call.lineno and (
                            isinstance(node, ast.FunctionDef) and node.name == operation.id
                            or isinstance(node, ast.Assign) and any(
                                isinstance(target, ast.Name) and target.id == operation.id
                                for target in node.targets
                            )
                        )
                    ] if operation.id != "operation" else []
                    if operation.id != "operation" and not definitions:
                        problems.append(f"line {call.lineno}: {operation.id} not found")
                        continue
                    bodies = definitions[-1:]
                else:
                    bodies = [operation]
                for body in bodies:
                    checked += 1
                    for node in ast.walk(body):
                        if isinstance(node, ast.Name) and node.id in self.FORBIDDEN:
                            problems.append(f"line {node.lineno} in {func.name}: reads {node.id}")
        self.assertGreater(checked, 30)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
