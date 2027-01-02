"""Work that ends in the background while the user goes on working (tenth
hunt, CD): what it changes, and what it must leave alone. A :class:`Gate`
holds the work at one point until the test lets it go on, so that the order
of events is the same every time."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import tifffile
import xarray as xr
from PyQt6.QtCore import QCoreApplication, QEvent, QObject, QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit, QMessageBox

from pyathina import (
    app_alignment,
    app_experiment_files,
    app_loading,
    diagnostics,
    moment_maps,
    number_boxes,
    project_io,
    stxm_fit,
    sum_rules,
    workers,
)
from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina.experiment import Experiment
from pyathina.fit_maps_dialog import FitMapsChoice
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.models import ImageStack
from pyathina.moment_maps_dialog import MomentMapOptions
from pyathina.project_io import load_experiment_hdf5
from pyathina.quantify_window import SIGMA, FitEntry, QuantifyWindow
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import JupyterKernelController
from pyathina.ui_features import keys_wait
from tests.cloud_drive import CloudDrive
from tests.main_window_case import MainWindowTestCase
from tests.test_hunt_drawings_follow import image
from tests.test_moment_maps_ui import STEPS, fe_stack
from tests.test_stxm_fit_window import E, od_stack, spectrum

OK, YES, CANCEL = (QMessageBox.StandardButton[name] for name in ("Ok", "Yes", "Cancel"))


class Gate:
    """A point in work on another thread: it waits there until ``open()``."""

    def __init__(self, test: unittest.TestCase) -> None:
        self.reached = threading.Event()
        self._go = threading.Event()
        test.addCleanup(self._go.set)

    def wait(self) -> None:
        self.reached.set()
        self._go.wait(20)

    def open(self) -> None:
        self._go.set()


class BackgroundCase(MainWindowTestCase):
    """The main window, with background work that waits at gates."""

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def patched(self, *args, **options):
        patcher = patch(*args, **options)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def held(self, module, name: str) -> Gate:
        """``module.name`` does its work, then waits at the gate returned."""
        gate, real = Gate(self), getattr(module, name)

        def held(*args, **options):
            result = real(*args, **options)
            gate.wait()
            return result

        patcher = patch.object(module, name, held)
        self.addCleanup(patcher.stop)
        patcher.start()
        return gate

    def drifting_stack(self, step: int = 1, layers: int = 4) -> tuple[str, np.ndarray]:
        """A stack shown in the window in front: each layer ``step`` pixels
        beside the one before."""
        rows, columns = np.mgrid[0:40, 0:40]
        first = np.exp(-((columns - 14) ** 2 + (rows - 20) ** 2) / 18.0)
        data = np.stack([np.roll(first, step * layer, axis=1) for layer in range(layers)])
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="img"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.app.processEvents()
        return item_id, data

    def start_drift(self) -> Gate:
        """Drift correction of the image in front, held before its end."""
        gate = self.held(workers, "align_stack_to_reference")
        self.addCleanup(self.end_drift, gate)  # also when the test failed
        self.window.processing.radio_correlation.setChecked(True)
        self.window.run_alignment()
        self.assertTrue(self._wait_until(gate.reached.is_set))
        return gate

    def end_drift(self, gate: Gate) -> None:
        gate.open()
        self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))

    def bring_to_front(self, window) -> None:
        """``window`` gets the keys (panels that open late take them back)."""
        self.assertTrue(self._wait_until(lambda: window.isActiveWindow() or window.activateWindow()))

    def data(self, item_id: str) -> np.ndarray:
        return np.array(self.window.experiment.get(item_id).stack.data)


class EndsWhileSavingTests(BackgroundCase):
    """CD1: what changes while the file is being written is not saved yet."""

    def save_while(self, change) -> Path:
        """Save; ``change`` is called again and again in the GUI thread, in
        the middle of it, until it says True: what is written was fixed
        before."""
        real = app_experiment_files.save_experiment_hdf5
        writing, done = threading.Event(), threading.Event()
        self.addCleanup(done.set)

        def write(snapshot, target, *, progress=None):
            writing.set()
            done.wait(20)
            return real(snapshot, target, progress=progress)

        def tick() -> None:
            if writing.is_set() and not done.is_set() and change():
                done.set()

        timer = QTimer()
        timer.timeout.connect(tick)
        timer.start(1)
        path = self.folder / "experiment.h5"
        with patch.object(app_experiment_files, "save_experiment_hdf5", write):
            self.assertTrue(self.window.save_experiment_file(path))
        timer.stop()
        self.assertTrue(done.is_set())
        return path

    def test_a_drift_correction(self) -> None:
        item_id, before = self.drifting_stack()
        gate = self.start_drift()

        def drift_ends() -> bool:
            gate.open()
            return not self.window._alignment_running

        path = self.save_while(drift_ends)
        now = self.data(item_id)
        self.assertFalse(np.allclose(now, before))
        # The file has the stack as it was when the save began...
        np.testing.assert_array_equal(load_experiment_hdf5(path).get(item_id).stack.data, before)
        # ...so the corrected one is not saved yet, and a second save has it.
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.window._update_modified_marker()
        self.assertTrue(self.window.isWindowModified())
        self.assertTrue(self.window.save_experiment_file(path))
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        np.testing.assert_array_equal(load_experiment_hdf5(path).get(item_id).stack.data, now)

    def test_an_xmld_fit(self) -> None:
        angles = np.arange(-90.0, 90.0, 30.0)
        data = np.stack([np.full((4, 5), 2.0 + np.cos(2 * np.deg2rad(a - 20.0))) for a in angles])
        array = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": angles, "y": range(4), "x": range(5)})
        array.coords["z"].attrs["units"] = "deg"
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="angles"))
        self.window.workspace.select_datasets([item_id])
        gate = self.held(workers, "fit_xmld_map")
        with patch("pyathina.app_xmld.XMLDFitDialog.exec", return_value=QDialog.DialogCode.Accepted):
            self.window.fit_selected_xmld_map()
        self.assertTrue(self._wait_until(gate.reached.is_set))

        def fit_ends() -> bool:
            gate.open()
            return self.window._xmld_fit_thread is None

        path = self.save_while(fit_ends)
        self.assertGreater(len(self.window.experiment.items()), 1)
        self.assertEqual(len(load_experiment_hdf5(path).items()), 1)
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_a_change_that_nobody_marked(self) -> None:
        self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))

        def dataset_added() -> bool:
            self.window.experiment.add_stack(ImageStack(np.ones((1, 4, 5)), name="second"))
            return True

        self.save_while(dataset_added)
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_a_window_moved_meanwhile_is_no_such_change(self) -> None:
        self.drifting_stack()

        def layout_changed() -> bool:
            self.window._mark_experiment_layout_dirty("layout:test")
            return True

        self.save_while(layout_changed)
        self.assertFalse(self.window._experiment_has_unsaved_changes())


class NameTypedInItsRowTests(BackgroundCase):
    """CD2: the rows of the Data Browser stay while a name is typed in one."""

    def setUp(self) -> None:
        super().setUp()
        self.window.show()
        self.tree = self.window.workspace.data_tree
        self.commands: list[str] = []
        run = self.window.run_command
        self.window.run_command = lambda command, **options: (
            self.commands.append(command), run(command, **options)
        )

    def row(self, item_id: str):
        return self.window.workspace._browser_items.get(item_id)

    def start_typing(self, item_id: str) -> None:
        self.bring_to_front(self.window)
        self.window.workspace.select_datasets([item_id])
        self.tree.setFocus()
        self.tree.editItem(self.row(item_id), 0)
        self.assertTrue(self._wait_until(lambda: isinstance(QApplication.focusWidget(), QLineEdit)))
        QApplication.focusWidget().selectAll()

    @staticmethod
    def type(text: str) -> None:
        """As a keyboard does: into whatever has the focus, capitals with
        Shift."""
        for letter in text:
            QTest.sendKeyEvent(
                QTest.KeyAction.Click,
                QApplication.focusWidget() or QApplication.activeWindow(),
                getattr(Qt.Key, "Key_" + {" ": "Space", ",": "Comma", ".": "Period"}.get(letter, letter.upper())),
                letter,
                Qt.KeyboardModifier.ShiftModifier if letter.isupper() else Qt.KeyboardModifier.NoModifier,
            )

    def test_a_drift_correction_ends_in_the_middle_of_a_name(self) -> None:
        # Half the name was stored, and the B restored the backup: it undid
        # the drift correction that had just ended.
        other = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="scan_017"))
        image, before = self.drifting_stack()
        gate = self.start_drift()
        self.start_typing(other)
        self.type("Fe on ")
        self.end_drift(gate)
        corrected = self.data(image)
        self.assertFalse(np.allclose(corrected, before))
        self.type("Bi, 77 K, a")
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Return)
        self.assertTrue(self._wait_until(lambda: self.window.experiment.get(other).name != "scan_017"))
        self.assertEqual(self.window.experiment.get(other).name, "Fe on Bi, 77 K, a")
        self.assertEqual(self.commands, [])
        np.testing.assert_array_equal(self.data(image), corrected)
        # The rows caught up: the name, and the backup drift correction made.
        self.assertEqual(self.row(other).text(0), "Fe on Bi, 77 K, a")
        self.assertIsNotNone(self.row(self.window.experiment.backup_for(image).item_id))
        self.assertEqual(self.window.workspace.selected_item_ids(), [other])

    def test_the_rows_catch_up_when_the_typing_is_given_up(self) -> None:
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        self.start_typing(first)
        self.type("xy")
        second = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="second"))
        self.assertIsNone(self.row(second))
        self.assertEqual(QApplication.focusWidget().text(), "xy")
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
        self.assertTrue(self._wait_until(lambda: self.row(second) is not None))
        self.assertEqual(self.window.experiment.get(first).name, "first")
        self.assertEqual(self.window.workspace.selected_item_ids(), [first])

    def test_a_command_is_about_the_row_that_was_open(self) -> None:
        # Nothing typed in it yet, and a load had ended meanwhile: ⌘D copied,
        # and Remove asked about, what was loaded, not the row shown selected.
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        self.start_typing(first)
        self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="loaded"))
        self.assertEqual(self.window.workspace.selected_item_ids(), [first])
        self.window.run_menu_command("browser_duplicate")
        self.assertEqual(
            [item.name for item in self.window.experiment.items()], ["first", "loaded", "first_0"]
        )

    def test_the_dataset_is_gone_when_its_name_is_typed(self) -> None:
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        self.start_typing(first)
        self.type("xy")
        self.window.script_session.remove(first)  # a notebook
        self.app.processEvents()
        self.type("z")
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Return)
        self.assertTrue(self._wait_until(lambda: self.row(first) is None))
        self.assertIn("no longer in the experiment", self.window.statusBar().currentMessage())

    def test_a_click_on_another_row_takes_the_name(self) -> None:
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        second = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="second"))
        self.start_typing(first)
        self.type("fa")
        self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="third"))
        place = self.tree.visualItemRect(self.row(second)).center()
        QTest.mouseClick(self.tree.viewport(), Qt.MouseButton.LeftButton, pos=place)
        self.assertEqual(self.window.experiment.get(first).name, "fa")
        self.assertEqual(self.window.workspace.selected_item_ids(), [second])
        self.assertEqual(self.tree.topLevelItem(0).childCount(), 3)

    def test_a_button_or_command_takes_the_name_first(self) -> None:
        # On the Mac a button does not take the keys from the row: the copy
        # must be seen at once, not when the typing ends some time.
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        for command in (
            lambda: QTest.mousePress(self.window.workspace.btn_new_folder, Qt.MouseButton.LeftButton),
            lambda: self.window.run_menu_command("browser_duplicate"),  # ⌘D
        ):
            self.start_typing(first)
            self.type("ab")
            command()
            self.assertIsNone(self.tree.row_being_named())
            self.assertEqual(self.window.experiment.get(first).name, "ab")
            self.window.rename_experiment_item(first, "first")
        self.assertEqual(self.commands, ["browser_duplicate"])
        self.assertEqual(self.tree.topLevelItem(0).childCount(), 2)

    def test_the_menu_of_the_field_belongs_to_it(self) -> None:
        # Right click > Paste, in the row and in a cell of Edit data: the
        # press on the menu closed the field, and nothing was pasted.
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        self.start_typing(first)
        field = QApplication.focusWidget()
        # (As a press on them is told: shown offscreen, a menu takes the focus.)
        for pressed in (field.createStandardContextMenu(), self.window.menuBar()):
            self.assertTrue(number_boxes.take_typed(pressed))
            self.assertIs(self.tree.row_being_named(), self.row(first))
        field.insert("pasted")
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.assertTrue(self._wait_until(lambda: self.window.experiment.get(first).name == "pasted"))

    def test_undo_in_the_edit_menu_is_of_the_name(self) -> None:
        # The name was stored as the menu opened, and "Undo Typing" moved a
        # dataset back into the folder it had come from.
        experiment = self.window.experiment
        folder = experiment.create_folder("F").folder_id
        first, moved = (
            self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name=name))
            for name in ("first", "moved")
        )
        self.tree.dataset_dropped.emit([moved], folder)
        self.start_typing(first)
        self.type("wrong")
        self.window.edit_menu.aboutToShow.emit()
        self.assertEqual(self.window.action_undo.text(), "Undo Typing")
        self.window.action_undo.trigger()
        self.assertEqual(QApplication.focusWidget().text(), "first")
        self.assertEqual(experiment.get(first).name, "first")
        self.assertEqual(experiment.get(moved).parent_id, folder)

    def test_another_active_image_does_not_touch_the_name(self) -> None:
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="first"))
        self.window.display_experiment_item(first)
        self.drifting_stack()  # another image is active now
        self.start_typing(first)
        self.type("xy")
        self.window._set_active_window(first)
        self.assertEqual(QApplication.focusWidget().text(), "xy")
        self.assertFalse(self.row(first).font(0).bold())
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
        self.assertTrue(self._wait_until(lambda: self.row(first).font(0).bold()))


class NumberTypedWhileWorkEndsTests(BackgroundCase):
    """CD3: athina does not fill a box or cell again that is typed in."""

    def new_dataset(self) -> str:
        """What the end of a load or a fit does to the windows."""
        return self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name="new"))

    def type_over(self, box, text: str, half: str, meanwhile) -> None:
        """Type ``text`` over what ``box`` holds; ``meanwhile()`` after
        ``half`` of it."""
        self.bring_to_front(box.window())
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, half)
        shown = box.text()
        meanwhile()
        self.assertEqual(box.text(), shown)
        QTest.keyClicks(box, text.removeprefix(half))
        QTest.keyClick(box, Qt.Key.Key_Return)

    def show_image(self, stack: ImageStack) -> str:
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.app.processEvents()
        return item_id

    def test_a_cross_section_in_quantify(self) -> None:
        # 16.42 over 0.2216 became 0.221642.
        def fit(key: str, name: str) -> FitEntry:
            line = pf.Component(name=name, shape="gaussian")
            line.position.value, line.height.value, line.fwhm_g.value = 710.0, 100.0, 1.5
            model = pf.FitModel(components=[line], background="none")
            model.fit_range = (700.0, 720.0)
            return FitEntry(key=key, name=name, model=model, photon_energy=1486.6, fit_id=key)

        fits = [fit("fe", "Fe 2p")]
        window = QuantifyWindow(lambda: list(fits), parent=self.window)
        self.window.quantify_window = window
        self.addCleanup(window.close)
        window.refresh_fits()
        window.show()
        self.bring_to_front(window)
        window.table.editItem(window.table.item(0, SIGMA))
        editor = QApplication.focusWidget()
        editor.selectAll()
        QTest.keyClicks(editor, "16.")
        fits.insert(0, fit("o", "O 1s"))
        self.new_dataset()
        self.assertEqual(editor.text(), "16.")
        QTest.keyClicks(editor, "42")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        # The number counts for the line it was typed in, and the fit that
        # came meanwhile is there.
        self.assertTrue(self._wait_until(lambda: window._sigmas.get(("fe", window._row_keys[-1][1])) == 16.42))
        self.assertEqual([window.table.item(row, 0).text() for row in range(2)], ["O 1s", "Fe 2p"])
        self.assertEqual(window.table.item(1, SIGMA).text(), "16.42")

    def test_the_arrow_map(self) -> None:
        angles = ImageStack(np.linspace(-90.0, 90.0, 400).reshape(1, 20, 20), name="angles")
        angles.data_array.attrs["units"] = "deg"
        self.show_image(angles)
        self.window.open_arrow_map_dialog()
        dialog = next(iter(self.window._arrow_map_dialogs.values()))
        self.type_over(dialog.spin_block, "16", "1", self.new_dataset)  # became 46
        self.assertEqual(dialog.spin_block.value(), 16)
        self.type_over(dialog.spin_offset, "12.5", "12.", self.new_dataset)  # became 0
        settings = self.window._active_stack_display_window.arrow_map_settings
        self.assertEqual((settings["block"], settings["offset"]), (16, 12.5))

    def test_the_energies_of_a_reference_fit(self) -> None:
        energies = np.linspace(700.0, 720.0, 21)
        stack = ImageStack(np.ones((21, 4, 5)), name="od").with_linear_axis_ranges(z_range=(700.0, 720.0))
        stack.data_array.coords["z"].attrs["units"] = "eV"
        np.testing.assert_allclose(stack.z_coords, energies)
        item_id = self.show_image(stack)
        window = self.window.open_reference_fit()

        def two_more_energies() -> None:
            self.window.script_session.replace(
                item_id, stack.with_linear_axis_ranges(z_range=(700.0, 740.0)).data_array
            )
            self.app.processEvents()

        self.type_over(window.spin_low, "712", "71", two_more_energies)  # stayed 700
        self.assertEqual(window.spin_low.value(), 712.0)
        # The box not typed in followed at once, this one when it was left.
        self.assertEqual(window.spin_high.value(), 740.0)
        self.assertEqual(window.spin_low.maximum(), 740.0)

    def test_the_slices_of_the_slice_viewer(self) -> None:
        item_id = self.show_image(ImageStack(np.random.default_rng(0).random((12, 20, 30)), name="cube"))
        self.window.open_slice_viewer([item_id])
        viewer = self.window.slice_viewer_windows[item_id]

        def data_change() -> None:
            self.window.script_session.replace(item_id, np.ones((12, 20, 30)))
            self.app.processEvents()

        self.type_over(viewer.views["x"].spin, "25", "2", data_change)
        self.assertEqual(viewer.indices["x"], 25)
        self.type_over(viewer.views["y"].edit, "17", "1", data_change)
        self.assertEqual(viewer.indices["y"], 17)
        self.assertEqual(viewer.views["y"].spin.value(), 17)

    def test_a_cell_of_edit_data(self) -> None:
        item_id = self.show_image(ImageStack(np.zeros((1, 3, 4)), name="img"))
        self.window.show_data_editor(item_id)
        editor = self.window._data_editors[item_id]

        def open_cell():
            self.bring_to_front(editor)
            cell = editor.model.index(0, 0)
            editor.table.setCurrentIndex(cell)
            editor.table.edit(cell)
            field = QApplication.focusWidget()
            (field if isinstance(field, QLineEdit) else field.findChild(QLineEdit)).selectAll()
            return field

        field = open_cell()
        QTest.keyClicks(field, "12")
        self.window.script_session.replace(item_id, np.full((1, 3, 4), 7.0))
        self.app.processEvents()
        self.assertFalse(editor.has_changes())  # it took the 12
        QTest.keyClicks(field, "5.5")
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.assertTrue(self._wait_until(editor.has_changes))
        self.assertEqual(editor.value_at((0, 0, 0)), 125.5)
        editor.revert()
        self.assertEqual(editor.value_at((0, 0, 0)), 7.0)
        # Given up: the table shows what the dataset holds by then.
        field = open_cell()
        QTest.keyClicks(field, "3")
        self.window.script_session.replace(item_id, np.full((1, 3, 4), 8.0))
        self.app.processEvents()
        QTest.keyClick(field, Qt.Key.Key_Escape)
        self.assertTrue(self._wait_until(lambda: editor.value_at((0, 0, 0)) == 8.0))
        self.assertFalse(editor.has_changes())


class DriftStartsOnceTests(BackgroundCase):
    """CD4: two clicks on Auto drift that waited while athina was busy."""

    def test_two_waiting_clicks_start_one_run(self) -> None:
        # The second click started a run inside the first one, whose thread
        # was deleted while it ran: athina aborted.
        self.drifting_stack()
        starts = []
        real = app_alignment.create_alignment_thread
        self.patched("pyathina.app_alignment.create_alignment_thread",
                     side_effect=lambda worker: starts.append(worker) or real(worker))
        said = self.patched("PyQt6.QtWidgets.QMessageBox.information")
        button = self.window.processing.btn_auto_align
        place = QPointF(button.rect().center())
        for _click in range(2):
            for kind, held in (
                (QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
                (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            ):
                QCoreApplication.postEvent(button, QMouseEvent(
                    kind, place, button.mapToGlobal(place), Qt.MouseButton.LeftButton, held,
                    Qt.KeyboardModifier.NoModifier,
                ))
        self.assertTrue(self._wait_until(lambda: starts and not self.window._alignment_running))
        self.assertEqual(len(starts), 1)
        self.assertIn("finished", self.window.toast.text())
        self.assertLessEqual(said.call_count, 1)  # "already running", at most

    def test_a_run_that_does_not_start_leaves_nothing_running(self) -> None:
        self.drifting_stack()
        bar = self.window.processing.progress_align

        def no_edges(*_args, **_options):
            self.window._sync_processing_target()  # as a load that ends just then
            self.assertIn("Aligning", bar.format())
            raise ValueError("no edges")

        with patch("pyathina.app_alignment.suggest_alignment_rois", side_effect=no_edges), patch(
            "PyQt6.QtWidgets.QMessageBox.warning"
        ) as said:
            self.window.run_alignment(auto_roi=True)
        self.assertEqual(said.call_args.args[2], "no edges")
        self.assertEqual(bar.format(), "Idle")
        self.assertFalse(self.window._alignment_running)
        self.assertTrue(self.window.processing.btn_auto_align.isEnabled())
        with patch("pyathina.app_alignment.AlignmentWorker", side_effect=MemoryError("too large")):
            with self.assertRaises(MemoryError):
                self.window.run_alignment()
        self.assertFalse(self.window._alignment_running)
        self.assertTrue(self.window.processing.btn_align.isEnabled())


class NothingStaysRunningTests(BackgroundCase):
    """CD9: however work ends, athina can be quit, saved and used again."""

    def setUp(self) -> None:
        super().setUp()
        # Should work stay marked as running after all, a test fails; it does
        # not wait in the box that refuses to start or to close.
        self.patched("PyQt6.QtWidgets.QMessageBox.information")
        self.addCleanup(setattr, self.window, "_alignment_running", False)

    def assert_nothing_runs(self) -> None:
        window = self.window
        self.assertFalse(window._long_processing_running())
        self.assertTrue(window.processing.btn_align.isEnabled())
        self.assertNotIn("running", " ".join(
            title.text() for title, _bar in window.task_center._rows.values()
        ))

    def chunks_shown(self) -> tuple[str, np.ndarray]:
        rows, columns = np.mgrid[0:40, 0:40]
        first = np.exp(-((columns - 14) ** 2 + (rows - 20) ** 2) / 18.0)
        data = np.stack([
            np.stack([np.roll(first, layer + chunk, axis=1) for layer in range(3)]) for chunk in range(2)
        ])
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="scan"))
        self.window.experiment.get(item_id).all_chunks = True
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.processing.radio_correlation.setChecked(True)
        return item_id, data

    def test_no_memory_for_every_chunk(self) -> None:
        # The mark stayed on: athina could not be quit any more.
        item_id, data = self.chunks_shown()
        for step in ("_keep_aligned_chunk", "_start_alignment_worker"):
            with self.subTest(step), patch("PyQt6.QtWidgets.QMessageBox.critical") as said:
                real, calls = getattr(self.window, step), []

                def fails(*args, real=real, calls=calls):
                    calls.append(1)
                    if len(calls) == 2:  # the second chunk
                        raise MemoryError("Unable to allocate 9 GiB")
                    return real(*args)

                with patch.object(self.window, step, fails):
                    self.window.run_alignment()
                    self.assertTrue(self._wait_until(lambda: said.called))
                self.assertEqual(said.call_args.args[2], "Unable to allocate 9 GiB")
                self.assert_nothing_runs()
                self.assertTrue(self._wait_until(lambda: self.window._alignment_thread is None))
                # The dataset as it was, without the backup the run made.
                item = self.window.experiment.get(item_id)
                np.testing.assert_array_equal(item.full_stack.data, data)
                self.assertIsNone(self.window.experiment.backup_for(item_id))

    def test_a_result_that_cannot_be_applied(self) -> None:
        self.drifting_stack()
        gate = self.start_drift()
        with patch.object(self.window, "_apply_alignment_result", side_effect=MemoryError("no room")), patch(
            "PyQt6.QtWidgets.QMessageBox.critical"
        ):
            self.end_drift(gate)
        self.assert_nothing_runs()

    def test_an_error_without_a_text_is_named(self) -> None:
        # The box was empty, and the status bar went on saying "started".
        item_id, _data = self.drifting_stack()
        self.window.open_pca_background()
        self.window.open_spectral_pca()
        pca, spectral = self.window.pca_background_windows[-1], self.window.spectral_pca_windows[-1]
        self.window._set_active_window(item_id)
        with patch("PyQt6.QtWidgets.QMessageBox.critical") as said:
            with patch("pyathina.workers.align_stack_to_reference", side_effect=MemoryError):
                self.window.run_alignment()
                self.assertTrue(self._wait_until(lambda: said.called))
            self.assertEqual(said.call_args.args[2], "MemoryError")
            self.assertEqual(self.window.statusBar().currentMessage(), "Drift correction failed.")
            for step, run in (
                ("save_experiment_hdf5", self.window.save_experiment_file),
                ("load_experiment_hdf5", lambda path: self.window.open_experiment_file(path, confirm_unsaved=False)),
            ):
                with patch(f"pyathina.app_experiment_files.{step}", side_effect=MemoryError):
                    self.assertFalse(run(Path(tempfile.gettempdir()) / "no_room.h5"))
                self.assertEqual(said.call_args.args[2], "MemoryError")
        with patch("pyathina.pca_background.robust_pca_decompose", side_effect=MemoryError):
            pca.btn_preview.click()
            self.assertTrue(self._wait_until(lambda: not pca.is_running))
        self.assertEqual(pca.status.text(), "Robust PCA failed: MemoryError")
        with patch("pyathina.spectral_pca_window.fit_spectral_pca", side_effect=MemoryError):
            spectral.calculate_pca()
            self.assertTrue(self._wait_until(lambda: not spectral.is_running))
        self.assertEqual(spectral.status.text(), "Analysis failed: MemoryError")
        self.assert_nothing_runs()

    def test_robust_pca_that_cannot_start(self) -> None:
        self.drifting_stack()
        self.window.open_pca_background()
        pca = self.window.pca_background_windows[-1]
        self.addCleanup(lambda: pca._thread is None or (
            pca._thread.quit(), self._wait_until(lambda: not pca.is_running)
        ))
        with patch("pyathina.pca_background.RobustPCABackgroundModel", side_effect=MemoryError("no room")):
            pca.update_preview()
            self.assertTrue(self._wait_until(lambda: not pca.is_running))
        self.assertIn("no room", pca.status.text())
        self.assertTrue(pca.btn_preview.isEnabled())

    def test_a_save_that_cannot_start(self) -> None:
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")), patch(
            "PyQt6.QtWidgets.QMessageBox.critical"
        ) as said:
            self.assertFalse(self.window.save_experiment_file(self.folder / "experiment.h5"))
        self.assertIn("can't start new thread", said.call_args.args[2])
        self.assertFalse(self.window._saving)
        self.assertIsNone(QApplication.overrideCursor())


class ChosenAtTheStartTests(BackgroundCase):
    """CD5, CD6: the folder and the HDF5 import profile chosen when work in
    the background was started hold for its result."""

    CLEAR_SETTINGS = ("stxm_fit",)

    def setUp(self) -> None:
        super().setUp()
        experiment = self.window.experiment
        self.first = experiment.create_folder("sample A").folder_id
        self.next = experiment.create_folder("sample B").folder_id
        experiment.set_current_folder(self.first)

    def current(self, folder_id: str) -> None:
        self.window.set_current_data_folder(folder_id)

    def new_in(self, folder_id: str) -> list[str]:
        """The names of what is in a folder, its folders' content too."""
        experiment = self.window.experiment
        return [experiment.get(item_id).name for item_id in experiment.descendant_item_ids(folder_id)]

    def after_download(self, paths, load, meanwhile) -> None:
        drive = CloudDrive(self, *paths)
        drive.hold()
        load()
        self.assertTrue(self.window._downloads)
        meanwhile()
        drive.let_go()
        self.assertTrue(self._wait_until(lambda: not self.window._downloads))

    def images(self, count: int) -> list[str]:
        paths = [self.folder / f"run-042-{number}.tif" for number in range(count)]
        for number, path in enumerate(paths):
            tifffile.imwrite(path, np.full((6, 7), number, dtype=np.float32))
        return [str(path) for path in paths]

    def test_every_load_goes_to_the_folder_it_was_started_for(self) -> None:
        window, paths = self.window, self.images(2)
        window.workspace.set_root_path(self.folder)
        h5 = self.folder / "all.h5"
        with h5py.File(h5, "w") as file:
            file["entry/a"] = np.ones((2, 6, 6), np.float32)
        for name, files, load in (
            ("Load", paths, lambda: window.load_workspace_paths(paths)),
            ("Load as stack", paths, lambda: window.load_workspace_stack_paths(paths)),
            ("Load ID", paths, window.load_id_stack_from_root),
            ("by name", paths, lambda: window.load_pattern_stack_from_root("run-*")),
            ("All datasets of HDF5 files", [str(h5)], lambda: window._full_hdf5_import([h5])),
        ):
            with self.subTest(name), patch(
                "PyQt6.QtWidgets.QInputDialog.getText", return_value=("042", True)
            ):
                self.current(self.first)
                before = self.new_in(self.first)
                self.after_download(files, load, lambda: self.current(self.next))
                self.assertEqual(self.new_in(self.next), [])
                self.assertGreater(len(self.new_in(self.first)), len(before))
                self.assertEqual(window.experiment.current_folder_id, self.next)

    def test_a_search_in_subfolders(self) -> None:
        self.images(1)
        self.window.workspace.set_root_path(self.folder)
        gate = self.held(app_loading, "find_files_matching")
        self.window.load_pattern_stack_from_root("run-*", include_subfolders=True)
        self.assertTrue(self._wait_until(gate.reached.is_set))
        self.current(self.next)
        gate.open()
        self.assertTrue(self._wait_until(lambda: self.new_in(self.first)))
        self.assertEqual(self.new_in(self.next), [])

    def test_the_folder_is_gone_by_then(self) -> None:
        def folder_removed() -> None:
            self.current(self.next)
            self.window.remove_experiment_folder(self.first)

        (path,) = self.images(1)
        self.after_download([path], lambda: self.window.load_workspace_paths([path]), folder_removed)
        self.assertEqual(self.new_in(self.next), ["run-042-0.tif"])
        self.assertTrue(self._wait_until(lambda: "is gone" in self.window.toast.text()))
        self.assertIn("root/sample B", self.window.toast.text())

    def test_the_import_profile(self) -> None:
        path = self.folder / "scan.h5"
        with h5py.File(path, "w") as file:
            file["entry/tey"] = np.full((2, 6, 6), 10.0, np.float32)
            file["entry/tfy"] = np.full((2, 6, 6), 77.0, np.float32)
        settings = self.window.settings
        settings.setValue(HDF5ImportProfileDialog.SETTINGS_KEY, json.dumps([
            {"name": "TEY", "data_path": "/entry/tey"}, {"name": "TFY", "data_path": "/entry/tfy"},
        ]))

        def activate(name: str) -> None:
            settings.setValue(HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY, name)

        for load in (self.window.load_workspace_paths, self.window.load_workspace_stack_paths):
            activate("TEY")
            self.after_download([path], lambda: load([str(path)]), lambda: activate("TFY"))
            item = self.window.experiment.items()[-1]
            self.assertEqual(float(item.stack.data[0, 0, 0]), 10.0)
        # The next load has the profile chosen by then.
        self.window.load_workspace_paths([str(path)])
        self.assertEqual(float(self.window.experiment.items()[-1].stack.data[0, 0, 0]), 77.0)

    def finish(self, gate: Gate) -> None:
        """The user goes on to the next sample, then the work ends."""
        self.assertTrue(self._wait_until(gate.reached.is_set))
        self.current(self.next)
        gate.open()
        self.assertTrue(self._wait_until(lambda: not (
            self.window._background_calls or self.window._alignment_running
            or self.window._xmld_fit_thread is not None
        )))
        self.assertEqual(self.new_in(self.next), [])

    def test_maps_of_fits(self) -> None:
        window = self.window
        peaks = window.add_stack_to_experiment(ImageStack(np.ones((9, 3, 4)), name="peaks"))
        gate = self.held(fm, "fit_maps")
        line = pf.Component(name="C1", shape="gaussian")
        line.position.value, line.height.value, line.fwhm_g.value = 4.0, 1.0, 2.0
        model = pf.FitModel(components=[line], background="none")
        model.fit_range = (0.0, 8.0)
        source = SimpleNamespace(source_name="peaks", dataset_id=peaks, energy_unit=lambda: "eV")
        with patch.object(window, "_fit_map_energies", return_value=np.arange(9.0)):
            window._run_fit_maps(source, model, FitMapsChoice(peaks, fm.FitMapOptions(), ("area",), "maps"))
        self.finish(gate)
        self.assertIn("C1_area", self.new_in(self.first))

        od = window.add_stack_to_experiment(od_stack(), self.first)
        window.display_experiment_item(od)
        window._set_active_window(od)
        fit = window.open_reference_fit()
        fit.add_reference("FeO", E, spectrum(707.0), kind="od1", units="eV")
        gate = self.held(stxm_fit, "fit_references")
        self.current(self.first)
        window.run_reference_fit()
        self.finish(gate)
        self.assertIn("residual", self.new_in(self.first))

    def test_moment_maps(self) -> None:
        window = self.window
        pair = [window.add_stack_to_experiment(fe_stack(sign, name)) for sign, name in ((1.0, "plus"), (-1.0, "minus"))]
        gate = self.held(moment_maps, "pixel_moments")
        window._run_moment_maps(
            *(window.experiment.get(item_id) for item_id in pair),
            sum_rules.SumRuleSettings(steps=STEPS), 715.0, MomentMapOptions(1, 0.2, ("orbital",), "moments"),
        )
        self.finish(gate)
        self.assertIn("m_orb", self.new_in(self.first))

    def test_the_maps_of_an_xmld_fit(self) -> None:
        window = self.window
        angles = np.arange(-90.0, 90.0, 30.0)
        data = np.stack([np.full((4, 5), 2.0 + np.cos(2 * np.deg2rad(a - 20.0))) for a in angles])
        stack = window.add_stack_to_experiment(ImageStack(data, name="angles"))
        window.workspace.select_datasets([stack])
        gate = self.held(workers, "fit_xmld_map")
        with patch("pyathina.app_xmld.XMLDFitDialog.exec", return_value=QDialog.DialogCode.Accepted):
            window.fit_selected_xmld_map()
        self.finish(gate)
        self.assertGreaterEqual(len(self.new_in(self.first)), 6)  # the lab stack too

    def test_a_drift_result_kept_apart(self) -> None:
        item_id, _before = self.drifting_stack()
        gate = self.start_drift()
        self.window.script_session.replace(item_id, np.ones((4, 40, 40)))
        with patch("PyQt6.QtWidgets.QMessageBox.information"):
            self.finish(gate)
        self.assertIn("img_drift", self.new_in(self.first))

    def test_athina_ends_as_a_drift_correction_does(self) -> None:
        """Its last word on the way: the thread was deleted while it ran,
        which ends Python at once."""
        self.drifting_stack()
        gate = self.start_drift()
        thread = self.window._alignment_thread
        self.window._alignment_worker.finished.disconnect(self.window._cleanup_alignment_thread)
        gate.open()
        self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))
        self.assertTrue(thread.isRunning())
        self.window.close()
        self.assertTrue(thread.isFinished())


class NotebookOnItsThreadTests(BackgroundCase):
    """CD7: the session of a notebook, which runs on a thread of its own."""

    def cell(self, function) -> list:
        """Run ``function`` as a notebook does; its result, or its error."""
        result: list = []

        def run() -> None:
            try:
                result.append(function())
            except Exception as exc:
                result.append(exc)

        threading.Thread(target=run, daemon=True).start()
        return result

    def test_a_dataset_moved_into_a_new_folder_meanwhile(self) -> None:
        # "Dataset 'b' has a missing parent folder": the file did not open.
        window = self.window
        for name in "ab":
            moved = window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 5)), name=name))
        gate, real = Gate(self), project_io.write_compressed

        def write(*args, **options):
            gate.wait()  # before the data of "a"; "b" comes after it
            return real(*args, **options)

        path = self.folder / "from the notebook.h5"
        with patch.object(project_io, "write_compressed", write):
            result = self.cell(lambda: window.script_session.save(path))
            self.assertTrue(self._wait_until(gate.reached.is_set))
            window.move_experiment_item(moved, window.experiment.create_folder("sorted").folder_id)
            gate.open()
            self.assertTrue(self._wait_until(lambda: result))
        saved = load_experiment_hdf5(result[0])
        self.assertEqual([saved.item_path(item.item_id) for item in saved.items()], ["root/a", "root/b"])
        self.assertEqual(window.experiment.item_path(moved), "root/sorted/b")

    def test_the_state_is_taken_in_the_gui_thread(self) -> None:
        threads = []
        real = self.window.experiment.snapshot

        def snapshot(**options):
            threads.append(threading.current_thread())
            return real(**options)

        with patch.object(self.window.experiment, "snapshot", snapshot):
            result = self.cell(lambda: self.window.script_session.save(self.folder / "one.h5"))
            self.assertTrue(self._wait_until(lambda: result))
            self.window.script_session.save(self.folder / "two.h5")  # the Python console
        self.assertEqual(threads, [threading.main_thread()] * 2)
        with patch.object(self.window.experiment, "snapshot", side_effect=MemoryError("no room")):
            result = self.cell(lambda: self.window.script_session.save(self.folder / "three.h5"))
            self.assertTrue(self._wait_until(lambda: result))
        self.assertIsInstance(result[0], MemoryError)

    def test_axes_changed_again_while_the_windows_follow(self) -> None:
        # A second window's own text stayed at 117000, the place it had with
        # the first change.
        window = self.window
        item_id = window.add_stack_to_experiment(image("img"))
        window.display_experiment_item(item_id)
        second = window.display_experiment_item(item_id)
        layer = second.viewer.drawing_layer
        layer.add_record({"kind": "text", "pin": "image", "points": [[117.0, 60.0]], "text": "B"})
        item = window.experiment.get(item_id)
        self.assertEqual(float(item.stack.x_coords[34]), 117.0)

        def scale(factor: float) -> None:
            changed = item.full_stack.data_array.assign_coords(x=item.full_stack.x_coords * factor)
            thread = threading.Thread(target=window.script_session.replace, args=(item_id, changed))
            thread.start()
            thread.join(10)

        follow = window._windows_to_new_axes

        def follow_slowly(*args) -> None:
            follow_now.stop()
            scale(2.0)
            follow(*args)

        follow_now = patch.object(window, "_windows_to_new_axes", follow_slowly)
        follow_now.start()
        scale(1000.0)
        QApplication.processEvents()
        QApplication.processEvents()
        (text,) = [record for record in layer.records() if record["kind"] == "text"]
        self.assertAlmostEqual(float(item.stack.x_coords[34]), 234000.0)
        self.assertAlmostEqual(float(text["points"][0][0]), 234000.0)


class _Pending(QObject):
    """A check for updates, or an install, that ends when the test says so."""

    progress = pyqtSignal(str, int, int)
    finished = pyqtSignal(object, str)
    stopped = False

    def __init__(self, *args, experimental: bool = False) -> None:
        super().__init__(args[-1])
        self.version = args[0]

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.stopped = True


class UpdateWindowByItselfTests(BackgroundCase):
    """CD8: the update window that comes by itself while the user types."""

    def setUp(self) -> None:
        super().setUp()
        self.patched("pyathina.updates.UpdateInstall", new=_Pending)
        self.patched("pyathina.updates.UpdateCheck", new=_Pending)
        self.patched("pyathina.updates.can_install", return_value=True)
        self.restarted = self.patched("pyathina.app.MainWindow.restart_athina")
        note = self.window.experiment.add_notebook("Beam time")
        self.window.show_notebook(note.notebook_id)
        self.notebook = self.window.notebook_windows[note.notebook_id]
        self.bring_to_front(self.notebook)
        self.notebook.text_edit.setFocus()

    def type(self, text: str) -> None:
        """Keys go to whatever has the keyboard."""
        for character in text:
            target = QApplication.focusWidget() or QApplication.activeWindow()
            if character == "\n":
                QTest.keyClick(target, Qt.Key.Key_Return)
            else:
                QTest.keyClicks(target, character)

    def assert_came_beside(self, state: str) -> None:
        window = self.window.update_window
        self.assertEqual((window.state, window.isVisible()), (state, True))
        self.assertEqual(self.notebook.text_edit.toPlainText(), "sample 3: ok\nsample 4")
        # Return in the window, when it was clicked, presses nothing either.
        self.bring_to_front(window)
        QTest.keyClick(window, Qt.Key.Key_Return)
        self.assertEqual((window.state, window.isVisible()), (state, True))
        self.restarted.assert_not_called()

    def test_an_install_ends_while_notes_are_written(self) -> None:
        # "sample 4" went to the window, and Return restarted athina.
        for ok, state in ((True, "installed"), (False, "failed")):
            with self.subTest(state):
                self.window.install_update("99.1.0")
                self.assertTrue(self._wait_until(self.window.update_window.isActiveWindow))
                self.bring_to_front(self.notebook)
                self.notebook.text_edit.clear()
                self.type("sample 3")
                self.window._update_install.finished.emit(ok, "no network")
                QApplication.processEvents()
                self.assertTrue(self.notebook.isActiveWindow())
                self.type(": ok\nsample 4")
                self.assert_came_beside(state)

    def test_a_newer_version_is_offered_at_start(self) -> None:
        self.window._start_update_check(manual=False)
        self.type("sample 3")
        with patch("pyathina.update_window.UpdateWindow.activateWindow") as activated:
            self.window._update_check.finished.emit("99.1.0", "")
        activated.assert_not_called()
        shown_beside = Qt.WidgetAttribute.WA_ShowWithoutActivating
        self.assertTrue(self.window.update_window.testAttribute(shown_beside))
        self.bring_to_front(self.notebook)  # (offscreen, every window shown is activated)
        self.type(": ok\nsample 4")
        self.assert_came_beside("offer")

    def test_a_window_the_user_asked_for_has_the_keyboard(self) -> None:
        self.window.check_for_updates()
        window = self.window.update_window
        self.assertTrue(self._wait_until(window.isActiveWindow))
        self.window._update_check.finished.emit("99.1.0", "")
        self.assertTrue(window.isActiveWindow())
        self.assertTrue(window.button("Update").isDefault())


class BoxesByThemselvesTests(BackgroundCase):
    """CD10: a box at the end of background work comes up while the user
    types: his next Return was its answer."""

    def setUp(self) -> None:
        super().setUp()
        self.seconds = 100.0
        self.patched("pyathina.ui_features.monotonic", side_effect=lambda: self.seconds)

    def in_the_box(self, act) -> list:
        """``act(box)`` once a box has come up; what it was given as a list,
        and the box is closed whatever happens."""
        seen: list = []

        def look() -> None:
            box = QApplication.activeModalWidget()
            if box is None:
                QTimer.singleShot(5, look)
                return
            try:
                act(box, seen)
            finally:
                if box.isVisible():
                    box.done(0)

        QTimer.singleShot(0, look)
        return seen

    def test_the_question_about_implausible_shifts(self) -> None:
        item_id, before = self.drifting_stack(step=5)  # 15 of 40 px
        gate = self.start_drift()

        def act(box, seen) -> None:
            for wait, key in ((0.0, Qt.Key.Key_Return), (0.5, Qt.Key.Key_A), (0.6, Qt.Key.Key_Escape), (0.6, Qt.Key.Key_Return)):
                self.seconds += wait  # never 0.7 s without a key
                QTest.keyClick(box, key)
                seen.append(box.isVisible())
            self.seconds += 0.8
            QTest.keyClick(box, Qt.Key.Key_Return)  # Cancel, the default
            seen.append(box.isVisible())

        seen = self.in_the_box(act)
        self.end_drift(gate)
        self.assertEqual(seen, [True, True, True, True, False])
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, before)

    def test_a_click_counts_at_once(self) -> None:
        item_id, before = self.drifting_stack(step=5)
        gate = self.start_drift()

        def act(box, seen) -> None:
            QTest.mouseClick(box.button(box.StandardButton.Apply), Qt.MouseButton.LeftButton)
            seen.append(box.isVisible())

        seen = self.in_the_box(act)
        self.end_drift(gate)
        self.assertEqual(seen, [False])
        self.assertFalse(np.array_equal(self.window.experiment.get(item_id).stack.data, before))

    def test_every_box_of_this_kind(self) -> None:
        window, (path,) = self.window, [str(self.folder / "a.tif")]
        tifffile.imwrite(path, np.ones((6, 7), dtype=np.float32))
        missing = OSError("the disk is gone")

        def download() -> None:
            drive = CloudDrive(self, path)
            drive.hold()
            window.load_workspace_paths([path])
            with patch.object(window, "_load_files_separately", side_effect=lambda *_args: (
                QMessageBox.critical(window, "Load error", str(missing))
            )):
                drive.let_go()
                self.assertTrue(self._wait_until(lambda: not window._downloads))

        def search() -> None:
            with patch("pyathina.app_loading.find_files_matching", side_effect=missing):
                window._search_matching_files_in_background("a*", self.folder)
                self.assertTrue(self._wait_until(lambda: not window._background_calls))

        def fit_maps() -> None:
            stack = window.add_stack_to_experiment(ImageStack(np.ones((9, 3, 4)), name="peaks"))
            model = pf.FitModel(components=[pf.Component(name="C1", shape="gaussian")], background="none")
            source = SimpleNamespace(source_name="peaks", dataset_id=stack, energy_unit=lambda: "eV")
            with patch.object(window, "_fit_map_energies", return_value=np.arange(9.0)), patch.object(
                fm, "fit_maps", side_effect=missing
            ):
                window._run_fit_maps(source, model, FitMapsChoice(stack, fm.FitMapOptions(), ("area",), "maps"))
                self.assertTrue(self._wait_until(lambda: not window._background_calls))

        def uncaught() -> None:
            diagnostics._show_error_dialog(OSError, missing)

        def answers_later(box, seen) -> None:
            QTest.keyClick(box, Qt.Key.Key_Return)
            seen.append(box.isVisible())
            self.seconds += 1.0
            QTest.keyClick(box, Qt.Key.Key_Return)
            seen.append(box.isVisible())

        for name, comes in (
            ("drift correction", lambda: window._on_alignment_failed(str(missing))),
            ("XMLD fit", lambda: window._on_xmld_fit_failed(str(missing))),
            ("download", download),
            ("search", search),
            ("Fit maps", fit_maps),
            ("unexpected error", uncaught),
        ):
            with self.subTest(name):
                seen = self.in_the_box(answers_later)
                comes()
                self.assertEqual(seen, [True, False])

    def test_an_error_is_shown_when_athinas_own_modules_fail(self) -> None:
        with patch.dict("sys.modules", {"pyathina.problem_report": None}), patch(
            "PyQt6.QtWidgets.QMessageBox.critical"
        ) as said:
            diagnostics._show_error_dialog(ImportError, "no module")
        self.assertIn("no module", said.call_args.args[2])

    def test_the_macs_alerts_give_way_to_this_box_alone(self) -> None:
        # Keys in an alert of the system do not reach athina first; the file
        # dialog after "Save", or from a dialog, is the system's all the same.
        def own() -> bool:
            return QApplication.testAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)

        def question() -> None:
            QMessageBox.question(self.window, "Open Experiment", "Save the changes first?")

        for opens, inside in ((question, True), (lambda: QDialog(self.window).exec(), False)):
            for seconds in (0.0, 1.0):  # answered by a click, or a key that counts
                def answered(box, seen) -> None:
                    seen.append(own())
                    self.seconds += seconds
                    QTest.keyClick(box, Qt.Key.Key_Escape)

                @keys_wait()
                def comes() -> list[bool]:
                    before, seen = own(), self.in_the_box(answered)
                    opens()
                    return [before, *seen, own()]

                self.assertEqual((comes(), own()), ([True, inside, False], False))

    def test_a_box_somebody_opened_takes_keys_at_once(self) -> None:
        seen = self.in_the_box(lambda box, seen: (
            QTest.keyClick(box, Qt.Key.Key_Return), seen.append(box.isVisible())
        ))
        QMessageBox.information(self.window, "Load", "Nothing to load.")
        self.assertEqual(seen, [False])


class WorkStillRunningTests(BackgroundCase):
    """CD11, CD12: an update being installed and a running notebook cell are
    asked about before they are lost."""

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = False
        self.addCleanup(setattr, self.window, "_suppress_close_save_prompt", True)
        self.asked = self.patched("PyQt6.QtWidgets.QMessageBox.question", return_value=CANCEL)
        self.patched("PyQt6.QtWidgets.QMessageBox.critical")
        self.busy = self.patched(
            "pyathina.scripting_ui.JupyterKernelController.busy", new_callable=PropertyMock, return_value=False
        )

    def questions(self) -> list[tuple[str, str]]:
        asked = [call.args[1:3] for call in self.asked.call_args_list]
        self.asked.reset_mock()
        return asked

    def test_quitting_during_an_update(self) -> None:
        self.patched("pyathina.updates.UpdateInstall", new=_Pending)
        self.patched("pyathina.updates.can_install", return_value=True)
        self.window.install_update("99.1.0")
        install = self.window._update_install
        self.assertFalse(self.window.close())
        ((title, text),) = self.questions()
        self.assertEqual(title, "Work still running")
        self.assertTrue(text.startswith("1 task(s) still running in the background"), text)
        self.assertFalse(install.stopped)
        self.busy.return_value = True
        self.assertFalse(self.window.close())
        self.assertIn("Tasks) and a cell still running in the Jupyter kernel will be lost", self.questions()[0][1])
        self.busy.return_value = False
        install.stop()  # Stop in its window: nothing to lose any more
        self.assertTrue(self.window.close())
        self.assertEqual(self.questions(), [])

    def test_quitting_during_a_notebook_cell(self) -> None:
        self.busy.return_value = True
        self.assertFalse(self.window.close())
        self.assertEqual(self.questions(), [(
            "Work still running", "A cell still running in the Jupyter kernel will be lost. Quit anyway?"
        )])
        self.asked.return_value = YES
        self.assertTrue(self.window.close())

    def test_another_experiment_during_a_notebook_cell(self) -> None:
        window, path = self.window, self.folder / "saved.h5"
        self.assertTrue(window.save_experiment_file(path))
        ways = {
            "New": window.create_new_experiment,
            "Open": lambda: window.open_experiment_file(path),
            "Open Recent": lambda: window._open_recent_experiment(str(path)),
            "Open an Igor experiment": lambda: window.open_igor_experiment_file(self.folder / "igor.pxp"),
        }
        self.busy.return_value = True
        for name, way in ways.items():
            with self.subTest(name):
                experiment = window.experiment
                way()
                self.assertIs(window.experiment, experiment)
                self.assertEqual([title for title, _text in self.questions()], ["Notebook cell still running"])
        self.asked.side_effect = [OK, CANCEL]
        self.assertFalse(window.revert_experiment_changes())
        self.assertIs(window.experiment, experiment)
        self.assertIn("Go on with reloading this experiment?", self.questions()[1][1])
        self.asked.side_effect, self.asked.return_value = None, YES
        window.create_new_experiment()
        self.assertIsNot(window.experiment, experiment)
        self.busy.return_value = False
        self.questions()
        window.create_new_experiment()
        self.assertEqual(self.questions(), [])


class KernelBusyTests(unittest.TestCase):
    @unittest.skipUnless(JupyterKernelController.available(), "needs ipykernel")
    def test_a_cell_counts_as_running_until_it_has_ended(self) -> None:
        from jupyter_client import BlockingKernelClient

        def until(condition) -> bool:
            end = time.monotonic() + 20
            while not condition() and time.monotonic() < end:
                time.sleep(0.005)
            return condition()

        controller = JupyterKernelController(PyAthinaSession(Experiment()))
        gate = threading.Event()
        self.addCleanup(controller.stop)
        self.addCleanup(gate.set)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, patch.dict(
            os.environ,
            dict.fromkeys(("JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR"), folder),
        ):
            client = BlockingKernelClient(connection_file=str(controller.start()))
            client.load_connection_file()
            client.start_channels()
            try:
                client.wait_for_ready(timeout=20)
                self.assertTrue(until(lambda: not controller.busy))
                controller._kernel.shell.user_ns["gate"] = gate
                # With "await": athina asked about it for ever after its end.
                client.execute("import asyncio\nwhile not gate.is_set():\n    await asyncio.sleep(0.001)")
                self.assertTrue(until(lambda: controller.busy))
                gate.set()
                self.assertTrue(until(lambda: not controller.busy))
                gate.clear()
                client.execute("gate.wait(20); 1/0")
                self.assertTrue(until(lambda: controller.busy))
                # A cell that hangs does not hold up a quit for long.
                with patch.object(controller, "STOP_SECONDS", 0.01):
                    self.assertFalse(controller.stop())
                self.assertTrue(controller.busy)
                gate.set()
                self.assertTrue(until(lambda: not controller.busy))
            finally:
                client.stop_channels()
            self.assertTrue(controller.stop())


class MenuKeepsItsRowsTests(BackgroundCase):
    """CD13: a load that ends while the Data Browser's right-click menu is
    open selects its result; the menu was opened for another dataset."""

    def setUp(self) -> None:
        super().setUp()
        add = self.window.add_stack_to_experiment
        self.first, self.second = (
            add(ImageStack(np.full((3, 4, 5), float(value)), name=name))
            for value, name in ((1, "first"), (2, "second"))
        )
        self.browser = self.window.workspace
        self.window.show()

    def choose(self, node_id: str | None, entry: str, meanwhile, kind: str = "dataset") -> None:
        """Right-click on a row (None: below the rows), ``meanwhile()``, then
        the entry of the menu."""
        def in_the_menu() -> None:
            menu = QApplication.activePopupWidget()
            if menu is None:
                QTimer.singleShot(5, in_the_menu)
                return
            try:
                meanwhile()
                QApplication.processEvents()
                menu.setActiveAction(next(a for a in menu.actions() if a.text() == entry))
                QTest.keyClick(menu, Qt.Key.Key_Return)
            finally:
                menu.close()

        self.bring_to_front(self.window)  # (a window that comes to the front closes the menu)
        tree = self.browser.data_tree
        if node_id is None:
            position = tree.viewport().rect().bottomLeft()
            self.assertIsNone(tree.itemAt(position))
        else:
            row = self.browser._browser_nodes[(kind, node_id)]
            tree.scrollToItem(row)
            position = tree.visualItemRect(row).center()
        QTimer.singleShot(0, in_the_menu)
        self.browser._show_data_context_menu(position)
        QApplication.processEvents()

    def load_ends(self) -> None:
        self.new = self.window.add_stack_to_experiment(ImageStack(np.zeros((3, 4, 5)), name="new"))
        self.browser.select_datasets([self.new])

    def names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def test_one_dataset(self) -> None:
        self.browser.select_datasets([self.first])
        self.choose(self.first, "Make a copy", self.load_ends)  # it copied "new"
        self.assertEqual(self.names(), ["first", "second", "new", "first_0"])
        asked = self.patched("PyQt6.QtWidgets.QMessageBox.question", return_value=CANCEL)
        self.choose(self.first, "Remove from experiment", self.load_ends)
        self.assertIn("'first'", asked.call_args.args[2])

    def test_several_in_the_order_they_were_clicked(self) -> None:
        self.browser.select_datasets([self.second, self.first])
        self.choose(self.second, "Make stack", self.load_ends)
        stack = self.window.experiment.items()[-1].stack
        self.assertEqual(stack.data[:, 0, 0].tolist(), [2.0, 2.0, 2.0, 1.0, 1.0, 1.0])

    def test_a_folder_and_below_the_rows(self) -> None:
        folder = self.window.experiment.create_folder("sample A")
        self.window._refresh_browser()
        named = self.patched("PyQt6.QtWidgets.QInputDialog.getText", side_effect=[("one", True), ("two", True)])
        self.choose(folder.folder_id, "New data folder", self.load_ends, kind="folder")
        self.browser.reveal_node("folder", folder.folder_id)
        self.choose(None, "New data folder", self.load_ends)
        self.assertEqual(named.call_count, 2)
        self.assertEqual(
            sorted(self.window.experiment.folder_path(f.folder_id) for f in self.window.experiment.folders(folder.folder_id)),
            ["root/sample A/one", "root/sample A/two"],
        )

    def test_a_dataset_that_is_gone_by_then(self) -> None:
        def removed() -> None:
            self.window.script_session.remove(self.first)

        self.browser.select_datasets([self.second, self.first])
        for entry in ("Make stack", "Copy full path", "Make 2 copies"):
            with self.subTest(entry):
                before = self.names()
                self.window.toast.hide()
                self.browser.select_datasets([self.second, self.first])
                self.choose(self.first, entry, removed)
                self.assertIn("no longer in the experiment", self.window.toast.text())
                self.assertEqual(self.names(), [name for name in before if name != "first"])
                self.first = self.window.add_stack_to_experiment(ImageStack(np.ones((3, 4, 5)), name="first"))


class EndsInWordsTests(BackgroundCase):
    """CD14: what the end of a job leaves on the screen."""

    def test_xmld_maps_that_cannot_be_saved(self) -> None:
        # Two of five maps, and "XMLD fit: angles · running" for good.
        window = self.window
        angles = np.arange(-90.0, 90.0, 30.0)
        data = np.stack([np.full((4, 5), 2.0 + np.cos(2 * np.deg2rad(a - 20.0))) for a in angles])
        stack = window.add_stack_to_experiment(ImageStack(data, name="angles"))
        window.workspace.select_datasets([stack])
        self.assertTrue(window.save_experiment_file(self.folder / "before.h5"))
        save, calls = window._save_xmld_fit_map, []

        def fails(*args, **options):
            calls.append(options["name"])
            if len(calls) == 3:
                raise MemoryError("Unable to allocate 9 GiB")
            return save(*args, **options)

        with patch("pyathina.app_xmld.XMLDFitDialog.exec", return_value=QDialog.DialogCode.Accepted), patch(
            "PyQt6.QtWidgets.QMessageBox.critical"
        ) as said, patch.object(window, "_save_xmld_fit_map", fails):
            window.fit_selected_xmld_map()
            self.assertTrue(self._wait_until(lambda: window._xmld_fit_thread is None))
        self.assertEqual(len(calls), 3)
        self.assertIn("Unable to allocate 9 GiB", said.call_args.args[2])
        title, _bar = window.task_center._rows["xmld_fit"]
        self.assertIn("failed", title.text())
        self.assertTrue(window._experiment_has_unsaved_changes())  # the two are there

    def test_the_bar_after_a_drift_correction_that_was_declined(self) -> None:
        self.drifting_stack(step=5)
        gate = self.start_drift()
        bar = self.window.processing.progress_align
        self.assertIn("Aligning", bar.format())
        with patch("PyQt6.QtWidgets.QMessageBox.exec", return_value=CANCEL):
            self.end_drift(gate)
        self.assertEqual((bar.format(), bar.value()), ("Cancelled", 0))


if __name__ == "__main__":
    unittest.main()
