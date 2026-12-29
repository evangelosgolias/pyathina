"""Work on every chunk of 4D data runs in a worker thread (the design
review's suggestion 4, 2026-12-11): pyathina.background_run and
MainWindow._map_chunks_with_progress."""

from __future__ import annotations

import ast
import gc
import threading
import time
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QPushButton

from pyathina import app_band_tools, app_image_operations, app_xmcd
from pyathina.background_run import GRACE_S, WorkProgressDialog, run_with_progress
from pyathina.chunks import ChunkRunCancelled
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase

# The main window: app.py and the parts it takes its methods from.
WINDOW_PARTS = sorted((Path(__file__).resolve().parent.parent / "pyathina").glob("app*.py"))

# One chunk of a slow run; four of them outlast GRACE_S, so the dialog shows.
STEP_S = 0.15


def four_d(name: str = "series", chunks: int = 4) -> ImageStack:
    values = np.arange(chunks * 3 * 6 * 8, dtype=np.float32).reshape(chunks, 3, 6, 8)
    return ImageStack(values, name=name)


def stop_reason(done: int, total: int) -> ChunkRunCancelled:
    return ChunkRunCancelled(f"Cancelled after {done} of {total}")


def when(condition, then, timeout: float = 5.0) -> None:
    """Run ``then`` in the GUI thread once ``condition()`` holds, checked
    from the event loop that runs meanwhile; gives up after ``timeout``."""
    end = time.monotonic() + timeout

    def check() -> None:
        if condition():
            then()
        elif time.monotonic() < end:
            QTimer.singleShot(5, check)

    QTimer.singleShot(0, check)


def dialog_up() -> bool:
    return QApplication.activeModalWidget() is not None


def slow(step):
    """``step`` made to take STEP_S."""
    def slowed(*args, **kwargs):
        time.sleep(STEP_S)
        return step(*args, **kwargs)
    return slowed


def during(action) -> threading.Event:
    """Run ``action`` in the GUI thread once a dialog is up; the event
    returned is set after it (see ``waiting``)."""
    acted = threading.Event()

    def act() -> None:
        try:
            action()
        finally:
            acted.set()

    when(dialog_up, act)
    return acted


def waiting(acted: threading.Event, step):
    """``step``, which first waits (at most 5 s) until ``acted`` is set: the
    run cannot end before what happens during it, however busy the
    machine."""
    def waited(*args, **kwargs):
        acted.wait(5)
        return step(*args, **kwargs)
    return waited


def open_dialogs() -> list:
    """The progress dialogs on screen, of whatever Python class: one that
    comes back after deleteLater() is a plain QProgressDialog."""
    return [w for w in QApplication.topLevelWidgets() if isinstance(w, QProgressDialog) and w.isVisible()]


class RunWithProgressTests(MainWindowTestCase):
    def test_the_work_runs_in_a_worker_thread_while_events_go_on(self) -> None:
        self.assertLess(GRACE_S, 4 * STEP_S)
        seen = {}
        ticks = []
        timer = QTimer()
        timer.timeout.connect(lambda: ticks.append(dialog.isVisible()))
        timer.start(5)

        def work(progress):
            seen["thread"] = threading.current_thread()
            for step in range(1, 5):
                time.sleep(STEP_S)  # a chunk: the GUI thread goes on meanwhile
                progress(step, 4)
            return "result"

        dialog = WorkProgressDialog("Working…", 4)
        try:
            self.assertEqual(run_with_progress(work, dialog, stop_reason), "result")
        finally:
            timer.stop()
            dialog.finish()
        self.assertIsNot(seen["thread"], threading.main_thread())
        self.assertGreaterEqual(len(ticks), 3)  # the event loop ran during the work
        self.assertTrue(all(ticks))  # with the dialog up
        self.assertEqual(dialog.windowModality(), Qt.WindowModality.ApplicationModal)

    def test_short_work_shows_no_dialog_and_handles_no_event(self) -> None:
        handled = []
        QTimer.singleShot(0, lambda: handled.append(True))
        dialog = WorkProgressDialog("Working…", 1)

        def quick(progress):
            time.sleep(0.1)
            return "quick"

        with patch("pyathina.background_run.GRACE_S", 5.0):
            result = run_with_progress(quick, dialog, stop_reason)
        self.assertEqual(result, "quick")
        self.assertEqual(handled, [])
        self.assertFalse(dialog.isVisible())
        dialog.finish()
        self.app.processEvents()

    def test_the_dialog_is_up_before_the_first_event(self) -> None:
        first = []
        handled = threading.Event()

        def note() -> None:
            first.append(QApplication.activeModalWidget())
            handled.set()

        dialog = WorkProgressDialog("Working…", 4)
        QTimer.singleShot(0, note)
        run_with_progress(lambda progress: handled.wait(5), dialog, stop_reason)
        self.assertEqual(first, [dialog])
        dialog.finish()

    def test_errors_come_back_to_the_gui_thread(self) -> None:
        def work(progress):
            raise MemoryError("too big")

        dialog = WorkProgressDialog("Working…", 1)
        with self.assertRaisesRegex(MemoryError, "too big"):
            run_with_progress(work, dialog, stop_reason)
        dialog.finish()

    def test_cancel_stops_the_work_at_its_next_step_and_keeps_the_dialog(self) -> None:
        dialog = WorkProgressDialog("Working…", 8, stopping_text="Stopping after this chunk…")
        button = dialog.findChild(QPushButton)
        pressed = during(button.click)
        steps = []

        def work(progress):
            for step in range(1, 9):
                pressed.wait(5)
                steps.append(step)
                progress(step, 8)
            return "done"

        with self.assertRaisesRegex(ChunkRunCancelled, "Cancelled after 1 of 8"):
            run_with_progress(work, dialog, stop_reason)
        self.assertEqual(steps, [1])
        # The dialog stays, blocking the windows, until the work stopped;
        # its caller ends it.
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
                dialog.finish()

    def test_a_loop_ended_from_outside_stops_the_work(self) -> None:
        # athina quitting, say: the work stops at its next step, and the
        # GUI thread does not wait for all of it.
        loops = []

        class Loop(QEventLoop):
            def __init__(self) -> None:
                super().__init__()
                loops.append(self)

        steps = []
        ended = during(lambda: loops[0].exit(0))

        def work(progress):
            for step in range(1, 9):
                ended.wait(5)
                time.sleep(0.05)  # so that the loop's end is seen before this step ends
                steps.append(step)
                progress(step, 8)
            return "done"

        dialog = WorkProgressDialog("Working…", 8)
        with patch("pyathina.background_run.QEventLoop", Loop):
            with self.assertRaises(ChunkRunCancelled):
                run_with_progress(work, dialog, stop_reason)
        self.assertLess(len(steps), 8)
        dialog.finish()

    def test_work_that_only_reads_is_left_behind(self) -> None:
        # Reading from a network drive that hangs never came to its next step:
        # the window with Cancel stayed, over all others.
        free = threading.Event()
        self.addCleanup(free.set)
        threads = []

        def work(progress):
            threads.append(threading.current_thread())
            free.wait(20)
            progress(1, 2)
            return "read"

        dialog = WorkProgressDialog("Reading…", 2)
        during(lambda: dialog.canceled.emit())
        started = time.monotonic()
        with self.assertRaisesRegex(ChunkRunCancelled, "after 0 of 2"):
            run_with_progress(work, dialog, stop_reason, only_reads=True)
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertTrue(threads[0].is_alive())
        dialog.finish()
        free.set()
        threads[0].join(5)
        self.assertFalse(threads[0].is_alive())
        # Without Cancel it is as any other work.
        dialog = WorkProgressDialog("Reading…", 2)
        self.assertEqual(run_with_progress(lambda progress: progress(1, 2) or "read", dialog, stop_reason, only_reads=True), "read")
        dialog.finish()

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
        dialog.finish()

    def test_a_stopped_run_frees_its_values_at_once(self) -> None:
        # Not at some later garbage collection (off: pyathina.qt_gc): an
        # All chunks result can take gigabytes.
        self.assertFalse(gc.isenabled())
        dialog = WorkProgressDialog("Working…", 2)
        stop = dialog.stop
        values = []

        def stopped_at_a_step(progress):
            array = np.zeros((4, 256, 256))
            values.append(weakref.ref(array))
            stop.set()
            progress(1, 2)  # raises
            return array

        def stopped_after_the_last_step(progress):
            array = np.zeros((4, 256, 256))
            values.append(weakref.ref(array))
            progress(2, 2)
            stop.set()
            return array

        for work in (stopped_at_a_step, stopped_after_the_last_step):
            with self.subTest(work.__name__):
                stop.clear()
                try:
                    run_with_progress(work, dialog, stop_reason)
                except ChunkRunCancelled:
                    pass
                else:
                    self.fail("not cancelled")
                self.assertIsNone(values[-1]())
        dialog.finish()


class ChunkRunWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.item_id = self.window.add_stack_to_experiment(four_d())
        self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.item = self.window.experiment.get(self.item_id)
        self.item.all_chunks = True

    def tearDown(self) -> None:
        for _key, display in list(self.window._all_stack_display_entries()):
            display.close()
        super().tearDown()

    def flip(self, acted: threading.Event) -> object:
        """Flip Stack on every chunk, each waiting for ``acted``; the
        warning shown."""
        real = app_image_operations.reverse_stack
        with patch.object(app_image_operations, "reverse_stack", waiting(acted, real)), \
                patch.object(QMessageBox, "warning") as warning:
            self.window.flip_active_stack()
        return warning

    def changed(self) -> ImageStack:
        """Data a drift correction ending during a run would store."""
        return ImageStack(np.full((4, 3, 6, 8), 7.0, np.float32), name="series")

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

    def test_a_finished_dialog_never_comes_back(self) -> None:
        # QProgressDialog's own timer showed it again after a run that failed
        # at once, over the message box telling so: application modal, and
        # answering to nothing, it froze athina.
        def fail(stack: ImageStack) -> ImageStack:
            raise ValueError("no")

        came_back = []
        outer = QEventLoop()

        def command() -> None:
            try:
                self.window._per_chunk(self.item, fail)
            except ValueError:
                pass
            box = QEventLoop()  # as the command's message box
            QTimer.singleShot(700, box.quit)
            box.exec()
            came_back.extend([QApplication.activeModalWidget(), *open_dialogs()])
            outer.quit()

        QTimer.singleShot(0, command)
        outer.exec()
        self.assertEqual(came_back, [None])

    def test_the_dialog_goes_when_the_run_ends(self) -> None:
        self.window._per_chunk(self.item, waiting(during(lambda: None), lambda stack: stack))
        self.assertIsNone(QApplication.activeModalWidget())
        self.assertEqual(open_dialogs(), [])

    def test_command_keys_wait_for_the_run(self) -> None:
        with patch.object(self.window, "run_command") as run_command:
            pressed = during(lambda: QTest.keyClick(self.display, Qt.Key.Key_A))
            self.window._per_chunk(self.item, waiting(pressed, lambda stack: stack))
            run_command.assert_not_called()
            QTest.keyClick(self.display, Qt.Key.Key_A)  # works again
            run_command.assert_called_once_with("average")

    def test_closing_waits_for_the_run(self) -> None:
        closed = []
        asked = during(lambda: closed.append(self.window.close()))
        self.window._per_chunk(self.item, waiting(asked, lambda stack: stack))
        self.assertEqual(closed, [False])

    def test_autosave_waits_while_the_chunks_run(self) -> None:
        busy = []
        asked = during(lambda: busy.append(self.window._long_processing_running()))
        self.window._per_chunk(self.item, waiting(asked, lambda stack: stack))
        self.assertEqual(busy, [True])
        self.assertFalse(self.window._long_processing_running())

    def test_a_dataset_changed_during_the_run_keeps_its_change(self) -> None:
        # A drift correction ending then, say: the flipped data, made from
        # the data before it, would undo it silently.
        changed = self.changed()
        warning = self.flip(during(
            lambda: self.window.experiment.update_stack(self.item_id, changed, whole=True)
        ))
        self.assertIn("was changed while its chunks were processed", warning.call_args[0][2])
        np.testing.assert_array_equal(self.window.experiment.get(self.item_id).full_stack.data, changed.data)

    def test_average_and_delete_keeps_a_dataset_changed_during_the_run(self) -> None:
        # The average, made from the data before, and the change would both
        # be lost with the stack it deletes.
        changed = self.changed()
        acted = during(lambda: self.window.experiment.update_stack(self.item_id, changed, whole=True))
        with patch.object(app_image_operations, "average_layers", waiting(acted, app_image_operations.average_layers)), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
                patch.object(QMessageBox, "warning") as warning:
            self.window.average_and_delete_active_stack()
        self.assertIn("was changed while its chunks were processed", warning.call_args[0][2])
        kept = self.window.experiment.get(self.item_id)
        self.assertIsNotNone(kept)
        np.testing.assert_array_equal(kept.full_stack.data, changed.data)

    def test_a_cancelled_command_says_so_and_changes_nothing(self) -> None:
        before = np.array(self.item.full_stack.data, copy=True)
        warning = self.flip(during(lambda: QApplication.activeModalWidget().canceled.emit()))
        # (The Cancel used to go on as an "Unexpected error".)
        self.assertEqual(warning.call_args[0][1], "Flip stack")
        self.assertIn("Cancelled after 1 of 4 chunks; series is unchanged.", warning.call_args[0][2])
        np.testing.assert_array_equal(self.window.experiment.get(self.item_id).full_stack.data, before)
        self.assertNotIn("flip_stack", str(self.item.full_stack.data_array.attrs))


class LayerRunWindowTests(MainWindowTestCase):
    def test_centre_histogram_can_be_cancelled(self) -> None:
        # Hundreds of layers took seconds in which the window did not answer.
        values = np.random.default_rng(2).normal(100.0, 5.0, (4, 12, 16))
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="views"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        cancel = during(lambda: QApplication.activeModalWidget().canceled.emit())
        real = app_image_operations.histogram_has_two_peaks
        with patch.object(app_image_operations, "histogram_has_two_peaks", waiting(cancel, real)), \
                patch.object(QMessageBox, "warning") as warning:
            self.window.centre_active_histogram()
        self.assertEqual(warning.call_count, 1)
        self.assertRegex(warning.call_args[0][2], r"Cancelled after \d of 4 layers\. views is unchanged\.")
        item = self.window.experiment.get(item_id)
        np.testing.assert_array_equal(item.stack.data, values)
        self.assertNotIn("centre_histogram", str(item.stack.data_array.attrs))
        for _key, display in list(self.window._all_stack_display_entries()):
            display.close()

    def test_the_tools_of_a_stack_can_be_cancelled(self) -> None:
        # A median filter of 100 large layers froze the window for minutes.
        values = np.random.default_rng(2).normal(100.0, 5.0, (4, 12, 16))
        kept = "views is unchanged"
        made = "No dataset was made"
        for name, part, command, said in (
            ("fft_magnitude_stack", app_image_operations, "fft_active_stack", made),
            ("bin_stack", app_image_operations, "bin_active_image", made),
            ("resample_stack", app_image_operations, "resample_active_image", made),
            ("apply_image_filter", app_image_operations, "filter_active_image", kept),
            ("threshold_image_stack", app_image_operations, "threshold_active_image", kept),
            ("detect_image_edges", app_image_operations, "detect_active_edges", kept),
            ("sharpen_stack", app_band_tools, "second_derivative_active_image", made),
            ("segment_domains", app_xmcd, "segment_active_domains", made),
        ):
            item_id = self.window.add_stack_to_experiment(ImageStack(values, name="views"))
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id)
            in_main = []

            def step(*args, real=getattr(part, name), **kwargs):
                in_main.append(threading.current_thread() is threading.main_thread())
                if not in_main[-1]:
                    acted.wait(5)
                return real(*args, **kwargs)

            acted = during(lambda: QApplication.activeModalWidget().canceled.emit())
            with self.subTest(name), patch.object(part, name, step), \
                    patch.object(part, "run_dialog", return_value=True), \
                    patch.object(QMessageBox, "warning") as warning:
                getattr(self.window, command)()
                self.assertEqual(in_main, [False])  # beside the window, which goes on
                self.assertRegex(warning.call_args[0][2], rf"^Cancelled( after [01] of \d layers)?\. {said}\.")
                self.assertEqual(len(self.window.experiment.items()), 1)
                np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, values)
            for _key, display in list(self.window._all_stack_display_entries()):
                display.close()
            for item in list(self.window.experiment.items()):
                self.window.experiment.remove(item.item_id)


class ChunkOperationSourceTests(unittest.TestCase):
    """What runs on every chunk runs in a worker thread: the operations the
    main window hands to _per_chunk (and _run_on_shown_part) must not read
    windows, dialogs or datasets that can change while they run."""

    FORBIDDEN = {"self", "display", "dialog", "window", "viewer", "panel", "QApplication", "QMessageBox"}
    LIVE = {"stack", "full_stack", "current_chunk", "current_index"}  # of a dataset or window
    # The tools that run on one layer of every chunk: filters, background
    # removal, Flatten, Threshold, Edges, Remove phase ramp.
    ONE_LAYER = {
        "_apply_background_removal", "detect_active_edges", "filter_active_image",
        "flatten_active_background", "remove_phase_ramp", "threshold_active_image",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.tree = ast.Module(
            body=[node for path in WINDOW_PARTS for node in ast.parse(path.read_text(encoding="utf-8")).body],
            type_ignores=[],
        )
        cls.parents = {child: node for node in ast.walk(cls.tree) for child in ast.iter_child_nodes(node)}
        cls.functions = [node for node in ast.walk(cls.tree) if isinstance(node, ast.FunctionDef)]

    def runs(self):
        """(function, call, operation) of every chunk run."""
        for function in self.functions:
            for call in ast.walk(function):
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
                    continue
                position = {"_per_chunk": 1, "_run_on_shown_part": 2}.get(call.func.attr)
                if position is None or len(call.args) <= position:
                    continue
                # Only the innermost function around the call.
                owner = call
                while not isinstance(owner, ast.FunctionDef):
                    owner = self.parents[owner]
                if owner is function:
                    yield function, call, call.args[position]

    def definition(self, function, call, operation):
        """The lambda or function an operation is; None for a parameter of
        ``function`` (checked where it is passed in)."""
        if not isinstance(operation, ast.Name):
            return operation
        if operation.id in {argument.arg for argument in function.args.args + function.args.kwonlyargs}:
            return None
        found = [
            node for node in ast.walk(function)
            if getattr(node, "lineno", call.lineno) < call.lineno and (
                isinstance(node, ast.FunctionDef) and node.name == operation.id
                or isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == operation.id for target in node.targets
                )
            )
        ]
        self.assertTrue(found, f"line {call.lineno}: {operation.id} not found")
        return max(found, key=lambda node: node.lineno)

    def test_chunk_operations_read_nothing_that_can_change(self) -> None:
        problems = []
        checked = 0
        for function, call, operation in self.runs():
            body = self.definition(function, call, operation)
            if body is None:
                continue
            checked += 1
            own = {argument.arg for node in ast.walk(body) if isinstance(node, (ast.Lambda, ast.FunctionDef))
                   for argument in node.args.args + node.args.kwonlyargs}
            own |= {node.id for node in ast.walk(body) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
            called = {node.func for node in ast.walk(body) if isinstance(node, ast.Call)}
            for node in ast.walk(body):
                if isinstance(node, ast.Name) and node.id in self.FORBIDDEN:
                    problems.append(f"line {node.lineno} in {function.name}: reads {node.id}")
                elif (
                    isinstance(node, ast.Attribute) and node.attr in self.LIVE and node not in called
                    and isinstance(node.value, ast.Name) and node.value.id not in own
                ):
                    problems.append(f"line {node.lineno} in {function.name}: reads {ast.unparse(node)}")
        self.assertGreater(checked, 40)
        self.assertEqual(problems, [])

    def test_the_layer_is_read_once_before_the_run(self) -> None:
        # What the history records is the layer the run worked on.
        problems = []
        found = []
        for function in self.functions:
            reads = [node for node in function.body
                     if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "layer"
                     and ast.unparse(node.value) in {"display.current_index", "int(display.current_index)"}]
            if not reads:
                continue
            found.append(function.name)
            problems += [
                f"line {node.lineno} in {function.name}" for node in ast.walk(function)
                if isinstance(node, ast.Attribute) and ast.unparse(node) == "display.current_index"
                and node.lineno > reads[0].lineno
            ]
        self.assertLessEqual(self.ONE_LAYER, set(found))
        self.assertEqual(problems, [])

    def test_a_cancelled_run_is_always_caught(self) -> None:
        # ChunkRunCancelled is a ValueError: uncaught, a Cancel became an
        # "Unexpected error" message.
        problems = []
        for function, call, _operation in self.runs():
            if call.func.attr == "_run_on_shown_part":
                continue  # catches it itself
            node, caught = call, False
            while node is not function:
                child, node = node, self.parents[node]
                if isinstance(node, ast.Try) and child in node.body:
                    names = {
                        ast.unparse(kind) for handler in node.handlers
                        for kind in (handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type])
                        if kind is not None
                    }
                    caught = caught or bool(names & {"ValueError", "Exception"})
            if not caught:
                problems.append(f"line {call.lineno} in {function.name}")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
