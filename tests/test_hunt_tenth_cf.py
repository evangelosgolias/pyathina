"""Tenth hunt, CF: long use and real sizes. What stayed in memory when an
image, an experiment or a dataset was closed, and what was made anew once for
every curve or wave. The tests count windows, objects and calls."""

from __future__ import annotations

import gc
import os
import threading
import unittest
import weakref
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QCoreApplication, QEvent, QEventLoop, QPointF, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import qt_gc
from pyathina.domain_polar import DomainPolarDialog
from pyathina.models import ImageStack
from pyathina.ui_features import TaskCenterWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

# Windows that New and Open close for good.
WITH_THE_EXPERIMENT = {
    "PythonConsoleWindow", "NotebookWindow", "ZProfileWindow", "TProfileWindow",
    "LineProfileWindow", "LineSliceWindow", "XPSProfileWindow",
}


def windows_there(kinds=WITH_THE_EXPERIMENT) -> list[str]:
    """The windows of these kinds, shown or hidden, that were not deleted."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return sorted(type(w).__name__ for w in QApplication.topLevelWidgets() if type(w).__name__ in kinds)


class HuntCase(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def image(self, name: str, shape=(3, 20, 20)):
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones(shape), name=name))
        display = self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, display)
        return item_id, display

    def with_profiles(self, name: str):
        """An image with a z, line, plane and XPS profile."""
        item_id, display = self.image(name)
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        self.window.plot_z_profile()
        display.viewer._set_line_roi_points(QPointF(2.0, 3.0), QPointF(15.0, 9.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile()
        self.window.plot_line_slice()
        self.window._set_active_window(item_id, display)
        self.window.launch_xps_profile()
        return item_id, display

    def spectra(self, count: int) -> list[str]:
        """Saved profiles p0, p1, …; their ids."""
        x = xr.DataArray(np.linspace(280.0, 290.0, 5), dims="x", attrs={"units": "eV"})
        ids = [
            self.window.experiment.add_profile(
                xr.DataArray(np.full(5, float(k)), dims="x", coords={"x": x}), name=f"p{k}", kind="spectrum"
            ).item_id
            for k in range(count)
        ]
        self.window._refresh_browser()
        return ids


class ClosedImageTests(HuntCase):
    def test_a_closed_and_removed_image_leaves_the_memory(self) -> None:
        # Its window, held by references to itself, kept the stack until the
        # collector came to it: after many minutes of work, or never.
        item_id, display = self.image("first")
        stack = weakref.ref(self.window.experiment.get(item_id).stack)
        self.image("second")  # in front since
        gc.collect()  # the collector's own turn is far away now
        display.close()
        del display
        self.window._remove_items_now([self.window.experiment.get(item_id)])
        self.assertIsNotNone(stack())
        self.assertTrue(self._wait_until(lambda: stack() is None))

    def test_not_during_a_save_a_drag_or_a_dialog(self) -> None:
        timer = self.window._free_memory_timer
        inner, outer, inside = QEventLoop(), QEventLoop(), []

        def in_the_inner_loop() -> None:
            inside.append(qt_gc.collect_all())
            inner.quit()
            outer.quit()

        def dialog() -> None:
            QTimer.singleShot(0, in_the_inner_loop)
            inner.exec()

        with patch("pyathina.qt_gc.gc") as collector:
            self.window._saving = True
            self.window._free_memory()
            self.window._saving = False
            self.assertTrue(timer.isActive())  # a moment later
            timer.stop()
            with patch("pyathina.qt_gc.QGuiApplication.mouseButtons", return_value=Qt.MouseButton.LeftButton):
                self.window._free_memory()
            self.assertTrue(timer.isActive())
            timer.stop()
            QTimer.singleShot(0, dialog)
            outer.exec()
            self.assertEqual(inside, [False])
            collector.collect.assert_not_called()
            self.window._free_memory()
            collector.collect.assert_called_once_with()
        self.assertFalse(timer.isActive())


class WindowsOfAClosedExperimentTests(HuntCase):
    def test_new_deletes_the_profiles_the_console_and_the_notebooks(self) -> None:
        # Hidden, one set for every experiment stayed until athina quit.
        for _round in range(2):
            self.with_profiles("A")
            self.window.show_python_console()
            self.window.show_notebook(self.window.experiment.add_notebook("Notes").notebook_id)
            self.assertEqual(windows_there(), sorted(WITH_THE_EXPERIMENT - {"TProfileWindow"}))
            with patch.object(self.window, "_confirm_unsaved_experiment_changes", return_value=True):
                self.window.create_new_experiment()
            self.assertEqual(windows_there(), [])
        # What asks for them afterwards: the panels, the spaces, the menus.
        self.window._refresh_spaces_panel()
        self.window._refresh_1d_operations_target()
        self.window._window_to_title()
        self.window._refresh_browser()
        self.assertIsNone(self.window._one_d_operations_target)

    def test_a_profile_told_late_that_it_was_activated_is_no_target(self) -> None:
        # The system had made it the front window while the others closed: the
        # 1D panel then worked on a deleted window, "Unexpected error".
        self.with_profiles("A")
        windows = [self.window.z_profile_window, self.window.line_profile_window]
        with patch.object(self.window, "_confirm_unsaved_experiment_changes", return_value=True):
            self.window.create_new_experiment()
        for window in windows:
            QCoreApplication.sendEvent(window, QEvent(QEvent.Type.WindowActivate))
        self.assertEqual(windows_there(), [])
        self.assertIsNone(self.window._one_d_operations_target)
        self.window._refresh_1d_operations_target()

    def test_new_forgets_an_xps_profile_of_an_interactive_preview(self) -> None:
        # No image window takes it along: deleted, it must not stay listed.
        self.image("A")
        xps = self.window._ensure_xps_profile_window("interactive-xmcd-1")
        self.window._ensure_xps_profile_window("interactive-xmcd-2").show()
        xps.show()
        with patch.object(self.window, "_confirm_unsaved_experiment_changes", return_value=True):
            self.window.create_new_experiment()
        self.assertEqual(windows_there(), [])
        self.assertEqual(self.window._iter_xps_profile_windows(), [])
        self.window._refresh_browser()

    def test_a_closed_image_takes_its_xps_profile_window_along(self) -> None:
        _first, display = self.with_profiles("A")
        other, _display = self.with_profiles("B")
        self.assertEqual(windows_there({"XPSProfileWindow"}), ["XPSProfileWindow"] * 2)
        display.close()
        self.assertEqual(windows_there({"XPSProfileWindow"}), ["XPSProfileWindow"])
        self.assertIs(self.window.xps_profile_window, self.window.xps_profile_windows[other])

    def test_nor_is_a_profile_a_space_hides_left_as_the_1d_panels_target(self) -> None:
        item_id, display = self.with_profiles("A")
        xps = self.window.xps_profile_windows[item_id]
        self.window._set_1d_operations_target(xps)
        xps._suppress_hidden_signal_once = True  # as Spaces hides a window
        xps.hide()
        display.close()
        self.assertIsNot(self.window._one_d_operations_target, xps)
        self.assertEqual(windows_there({"XPSProfileWindow"}), [])
        self.window._refresh_1d_operations_target()


class ClosedToolWindowTests(HuntCase):
    def test_background_and_the_polar_plot_do_not_stay(self) -> None:
        # Hidden, with their spectrum or their two images, until athina quit.
        kinds = {"XPSBackgroundSubtractionWindow", "DomainPolarPlotWindow"}
        energy = np.linspace(280.0, 290.0, 101)
        spectrum = xr.DataArray(
            10.0 + 1000.0 * np.exp(-(((energy - 285.0) / 0.5) ** 2)),
            dims="x", coords={"x": ("x", energy, {"long_name": "Binding energy", "units": "eV"})},
        )
        profile_id = self.window.experiment.add_profile(spectrum, name="C 1s", kind="spectrum").item_id
        saved = self.window.display_experiment_item(profile_id)
        self.window.open_xps_background_subtraction(saved, "saved")
        images = [
            self.window.add_stack_to_experiment(ImageStack(values.reshape(1, 20, 20), name=name))
            for name, values in (("angles", np.linspace(-80.0, 80.0, 400)), ("radii", np.ones(400)))
        ]
        self.window.workspace.select_datasets(images)
        with patch.object(DomainPolarDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            self.window.make_domain_polar_plot()
        self.assertEqual(windows_there(kinds), sorted(kinds))
        for window in (*self.window.xps_background_windows, *self.window.domain_polar_windows):
            window.close()
        self.assertEqual(windows_there(kinds), [])
        self.assertEqual((self.window.xps_background_windows, self.window.domain_polar_windows), ([], []))


class ManyCurvesTests(HuntCase):
    def test_many_curves_make_one_legend(self) -> None:
        # One after each curve: 400 took two minutes.
        ids = self.spectra(7)
        _item_id, display = self.image("A")
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        self.window.plot_z_profile()
        graph = self.window.z_profile_window
        refresh = type(graph)._refresh_profile_legend
        with patch.object(type(graph), "_refresh_profile_legend", autospec=True, side_effect=refresh) as legend:
            self.window.append_profiles_to_graph(ids, graph)
            self.assertEqual(legend.call_count, 1)
            names = [label.text for _sample, label in graph.legend.items]
            self.assertEqual(names[1:], [f"w{k + 2} · p{k}" for k in range(7)])
            listed = graph.operations_bar.extra_profiles
            self.assertEqual([listed.itemText(k) for k in range(listed.count())], [f"p{k}" for k in range(7)])
            legend.reset_mock()
            # Removed from the experiment they go, with one legend too.
            self.window._remove_items_now([self.window.experiment.get(i) for i in ids[1:]])
            self.assertEqual(legend.call_count, 1)
        self.assertEqual([entry["name"] for entry in graph._dropped_profiles], ["p0"])
        self.assertEqual([label.text for _sample, label in graph.legend.items][1:], ["w2 · p0"])
        self.assertEqual([listed.itemText(k) for k in range(listed.count())], ["p0"])


class AutoDriftSearchTests(HuntCase):
    def run_auto_drift(self, search) -> tuple[MagicMock, MagicMock]:
        """Auto drift with ``search`` in place of the search for regions; the
        correction itself is not run. The worker and the messages."""
        with (
            patch("pyathina.app_alignment.suggest_alignment_rois", side_effect=search),
            patch("pyathina.app_alignment.AlignmentWorker") as worker,
            patch("pyathina.app_alignment.create_alignment_thread"),
            patch.object(QMessageBox, "warning") as warning,
        ):
            self.window.run_alignment(auto_roi=True)
        self.addCleanup(setattr, self.window, "_alignment_thread", None)
        self.addCleanup(setattr, self.window, "_alignment_running", False)
        return worker, warning

    def test_the_search_runs_in_a_worker_thread(self) -> None:
        # In the GUI thread athina stood still, 26 s for 2048 x 2048.
        item_id, _display = self.image("scan")
        threads = []

        def search(data, *, reference_index, roi_count, progress_callback=lambda *_: None):
            threads.append(threading.current_thread())
            progress_callback(64, 64)
            return [(2, 3, 8, 9)], {"method": "test"}

        worker, warning = self.run_auto_drift(search)
        self.assertNotIn(threading.main_thread(), threads)
        self.assertEqual(worker.call_args.kwargs["rois"], [(2, 3, 8, 9)])
        warning.assert_not_called()
        self.assertEqual(self.window._chunk_runs, 0)

    def test_cancel_during_the_search_changes_nothing(self) -> None:
        item_id, _display = self.image("scan")

        def search(data, *, reference_index, roi_count, progress_callback=lambda *_: None):
            for _step in range(200):  # until Cancel is pressed, after 0.4 s
                progress_callback(1, 64)
                threading.Event().wait(0.01)
            return [(2, 3, 8, 9)], {"method": "test"}

        def press() -> None:
            dialog = QApplication.activeModalWidget()
            if dialog is None:
                QTimer.singleShot(20, press)
            else:
                dialog.canceled.emit()

        QTimer.singleShot(0, press)
        worker, warning = self.run_auto_drift(search)
        worker.assert_not_called()
        warning.assert_not_called()
        self.assertIn("cancelled", self.window.statusBar().currentMessage())
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        self.assertFalse(self.window._alignment_running)

    def test_a_dataset_that_is_removed_during_the_search(self) -> None:
        # By a notebook: the window behind the search's own takes no clicks.
        item_id, _display = self.image("scan")
        gone = threading.Event()

        def remove() -> None:
            self.window.script_session.remove(item_id)
            gone.set()

        def search(data, *, reference_index, roi_count, progress_callback=lambda *_: None):
            gone.wait(5.0)
            return [(2, 3, 8, 9)], {"method": "test"}

        QTimer.singleShot(0, remove)
        worker, warning = self.run_auto_drift(search)
        worker.assert_not_called()
        warning.assert_not_called()
        self.assertIn("scan was removed", self.window.statusBar().currentMessage())
        self.assertFalse(self.window._alignment_running)

    def test_no_region_found_is_said_as_before(self) -> None:
        self.image("scan")

        def search(data, **_options):
            raise ValueError("Could not find a textured ROI.")

        worker, warning = self.run_auto_drift(search)
        worker.assert_not_called()
        self.assertEqual(warning.call_args.args[1:], ("Automatic drift ROIs not found", "Could not find a textured ROI."))


class ConsoleLineTests(HuntCase):
    def run_line(self, *lines: str) -> int:
        """Run console lines; how often the Data Browser was made anew."""
        console = self.window._console_window()
        workspace = self.window.workspace
        with patch.object(workspace, "refresh_experiment", side_effect=workspace.refresh_experiment) as refresh:
            for line in lines:
                console.input.setText(line)
                console.execute_current()
        return refresh.call_count

    def names(self) -> list[str]:
        return sorted(item.name for item in self.window.experiment.items())

    def test_the_data_browser_is_made_once_per_line(self) -> None:
        # After every wave: a loop making 400 took 12 to 60 s.
        console = self.window._console_window()
        console.set_mode("python")
        self.assertEqual(self.run_line("for k in range(6): session.add(np.ones((2, 3)) * k, name=f'n{k}')", ""), 1)
        self.assertEqual(self.names(), [f"n{k}" for k in range(6)])
        rows = [self.window.workspace._browser_items[item.item_id] for item in self.window.experiment.items()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(self.window.experiment.get(self.window.workspace.selected_item_id()).name, "n5")
        console.set_mode("igor")
        self.assertEqual(self.run_line("Duplicate n0, a; Duplicate n1, b; KillWaves a"), 1)
        self.assertEqual(self.names(), ["b"] + [f"n{k}" for k in range(6)])
        self.assertEqual(self.run_line("Print 2"), 0)

    def test_a_dataset_removed_in_the_data_browser_leaves_undo(self) -> None:
        for name in ("w1", "w2"):
            self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4)), name=name))
        console = self.window._console_window()
        console.set_mode("igor")
        self.run_line("w1 *= 2", "w2 *= 3", "w2 *= 5; w1 *= 7", "Duplicate w2, w3")
        w2, w3 = (next(i for i in self.window.experiment.items() if i.name == name) for name in ("w2", "w3"))
        kept = weakref.ref(w2.stack)
        self.window._remove_items_now([w2, w3])
        del w2, w3
        self.assertEqual(
            [[entry[0] for entry in step] for step in console.console._undo_stack], [["replace"], ["replace"]]
        )
        self.assertTrue(self._wait_until(lambda: kept() is None))
        [w1] = self.window.experiment.items()
        self.run_line("Undo")
        np.testing.assert_array_equal(w1.stack.data, 2.0)
        self.run_line("Undo")
        np.testing.assert_array_equal(w1.stack.data, 1.0)

    def test_what_the_console_killed_still_comes_back(self) -> None:
        self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4)), name="w1"))
        self.window._console_window().set_mode("igor")
        self.run_line("w1 *= 2", "KillWaves w1")
        self.window._refresh_browser()
        self.run_line("Undo", "Undo")
        [w1] = self.window.experiment.items()
        np.testing.assert_array_equal(w1.stack.data, 1.0)


class BackgroundTasksTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        self.tasks = TaskCenterWindow()
        self.addCleanup(dispose, self.tasks)

    def shown(self) -> list[str]:
        """The titles from the top."""
        rows = sorted(self.tasks._rows.values(), key=lambda row: self.tasks.layout.indexOf(row[0]))
        return [title.text() for title, _bar in rows]

    def test_the_window_stays_as_high_and_shows_the_newest_first(self) -> None:
        # After twenty it was taller than the screen, the running one below.
        self.tasks.show()
        for k in range(40):
            self.tasks.update_task(f"search_{k}", f"Searching {k}", 0, 1)
            self.tasks.update_task(f"search_{k}", f"Searching {k}", 1, 1, state="finished")
        self.app.processEvents()
        self.assertEqual(self.tasks.height(), 280)
        self.assertLess(self.tasks.minimumSizeHint().height(), 280)
        self.assertEqual(self.shown()[:2], ["Searching 39 · finished", "Searching 38 · finished"])

    def test_a_task_that_starts_again_comes_to_the_top(self) -> None:
        self.tasks.update_task("alignment", "Drift", 0, 9)
        self.tasks.update_task("alignment", "Drift", 9, 9, state="finished")
        self.tasks.update_task("search", "Search", 0, 1)
        self.tasks.update_task("alignment", "Drift", 0, 9)
        self.assertEqual(self.shown(), ["Drift · running", "Search · running"])
        self.tasks.update_task("search", "Search", 1, 2)  # goes on: stays
        self.assertEqual(self.shown(), ["Drift · running", "Search · running"])
        self.assertEqual(self.tasks.layout.count(), 6)  # two rows, the empty text, the space


class SmallScreenTests(HuntCase):
    def test_the_data_browser_fits_the_screen(self) -> None:
        # 820 px high on every screen: the status bar was below a laptop's.
        self.window.show()
        free = self.window.screen().availableGeometry()
        self.assertTrue(self._wait_until(lambda: free.contains(self.window.frameGeometry())))


if __name__ == "__main__":
    unittest.main()
