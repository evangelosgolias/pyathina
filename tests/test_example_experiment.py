"""File > Open Example Experiment: every recipe of its notebook, done in the main window
with the menus' own entries, gives what was put into the data. So the example
keeps its word, and the whole way from raw data to a number is checked."""

from __future__ import annotations

import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import example_experiment as example
from pyathina.app_subject_menus import places
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.operation_dialogs import XMCDSourceDialog, XMLDFitDialog
from tests.main_window_case import MainWindowTestCase

Truth = example.Truth


class DataTests(unittest.TestCase):
    def test_it_is_the_same_every_time_and_small(self) -> None:
        first, second = Experiment(), Experiment()
        notebook = example.fill(first)
        example.fill(second)
        self.assertEqual(tuple(folder.name for folder in first.folders(first.root_folder_id)), example.FOLDERS)
        self.assertEqual(notebook.title, "Start here")
        size = 0
        for one, other in zip(first.items(), second.items(), strict=True):
            with self.subTest(one.name):
                a, b = ((item.stack.data_array if item.stack is not None else item.profile) for item in (one, other))
                self.assertEqual(one.name, other.name)
                np.testing.assert_array_equal(a.values, b.values)
                self.assertTrue(np.isfinite(a.values).all())
                self.assertTrue(a.attrs["comment"].startswith("Made-up data"))
                size += a.nbytes
                for axis in ("x", "y") if one.stack is not None else ("x",):
                    self.assertTrue(a.coords[axis].attrs["units"])
        self.assertLess(size, 25e6)

    def test_each_folder_says_what_to_do(self) -> None:
        experiment = Experiment()
        notebook = example.fill(experiment)
        for folder in experiment.folders(experiment.root_folder_id):
            self.assertIn("Answer:", example.section(folder.name))
            self.assertIn(example.section(folder.name), notebook.text)
            for item in experiment.items(folder.folder_id):
                with self.subTest(item.name):
                    self.assertRegex(notebook.text, rf"\b{item.name}\b")

    def test_every_menu_entry_it_names_is_there(self) -> None:
        known = {(place, entry.text) for entry, place, _group in places()}
        named = re.findall(r"\b((?:Data|Image|Drift|View|Profiles|Magnetism|STXM|Analysis)(?: > [A-Z][\w()]*(?: [\w()]+)*…?)+)", example.text())
        self.assertEqual(len(named), 10, named)
        for path in named:
            place, _, text = path.rpartition(" > ")
            with self.subTest(path):
                entries = [entry for where, entry in known if where == place]
                self.assertTrue(any(text == entry or text.startswith(entry + " ") for entry in entries), f"{text!r} not in {entries}")


class RecipeTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules", "peak_fit", "stxm_reference_fit", "arrow_map", "xmld", "magnetization_map")

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.window.show()
        self.window.action_open_example.trigger()
        self.experiment = self.window.experiment

    # ........................................................ as a user does it
    def item(self, name: str):
        found = [item for item in self.experiment.items() if item.name == name]
        self.assertEqual(len(found), 1, [item.name for item in self.experiment.items()])
        return found[0]

    def open(self, name: str):
        """A double-click in the Data Browser."""
        item = self.item(name)
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows.get(item.item_id)
        if display is not None:
            self.window._set_active_window(item.item_id, display)
        return display

    def click(self, *names: str) -> None:
        """Select datasets in the Data Browser, in this order."""
        workspace = self.window.workspace
        patcher = patch.object(workspace, "selected_item_ids", return_value=[self.item(name).item_id for name in names])
        patcher.start()
        self.addCleanup(patcher.stop)

    def choose(self, path: str) -> None:
        """A menu's entry, by the words the notebook uses."""
        title, *inner = path.split(" > ")
        menu = self.window.subject_menus[title]
        for text in inner:
            menu.aboutToShow.emit()
            action = next(action for action in menu.actions() if action.text().replace("&", "") == text)
            if action.menu() is not None:
                menu = action.menu()
        self.assertTrue(action.isEnabled(), path)
        action.trigger()
        self.app.processEvents()

    def wait(self, done, seconds: float = 40.0) -> None:
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(done())

    # ............................................................ the recipes
    def corrected_average(self, name: str) -> str:
        """Steps a and b of the first recipe; the name of the average."""
        self.open(name)
        self.click("flat_field")
        self.choose("Image > Normalise > By Image")
        self.open(f"{name}_norm_img")
        self.choose("Drift > Auto Drift")
        self.wait(lambda: not self.window._alignment_running)
        self.window.run_command("average")
        return f"{name}_norm_img_avg"

    def test_1_xmcd_from_raw_images(self) -> None:
        left, right = (self.corrected_average(name) for name in ("CL_raw", "CR_raw"))
        self.click(left, right)
        with patch.object(XMCDSourceDialog, "exec", return_value=QDialog.DialogCode.Accepted):  # w1 and w2 as selected
            self.window.run_command("interactive_xmcd")
        preview = self.window.interactive_xmcd_windows[-1]
        # The same speck of dust in both, where the first frame shows it.
        speck = np.asarray(example._DUST[2][:2])
        preview.btn_align.setChecked(True)
        preview.viewer.set_crosshair_position(*(speck + example.drift(Truth.FRAMES, 0.0)[0]))
        preview.sum_viewer.set_crosshair_position(*(speck + example.drift(Truth.FRAMES, 1.3)[0]))
        preview.btn_apply_align.click()
        result = np.asarray(preview.stack.data[0])
        x, y = example._pixels(256, 256, 20.0)
        shift_x, shift_y = example.drift(Truth.FRAMES, 0.0)[0]
        where, along = example.squares(x - shift_x, y - shift_y)
        for name, inside, wanted in (
            ("bright", along < -0.99, Truth.ASYMMETRY), ("dark", along > 0.99, -Truth.ASYMMETRY),
            ("the other triangles", (where > 0.99) & (np.abs(along) < 0.01), 0.0),
        ):
            with self.subTest(name):
                self.assertGreater(inside.sum(), 2000)
                self.assertAlmostEqual(float(np.median(result[inside])), wanted, delta=0.002)

    def test_2_moments(self) -> None:
        display = self.open("Fe_plus")
        display.viewer.set_rectangle_roi(QRectF(2.9, 5.5, 1.7, 0.9))
        self.choose("Magnetism > XMCD Sum Rules…")
        rules = self.window.sum_rules_window
        self.wait(lambda: rules.result is not None)
        self.assertEqual((rules.settings.element, rules.settings.holes), ("Fe", Truth.HOLES))

        def moments() -> tuple[float, float]:
            rules.refresh()
            found = rules.result
            return -4 * found.q * Truth.HOLES / (3 * found.r), -(6 * found.p - 4 * found.q) * Truth.HOLES / found.r

        orbital, spin = moments()
        self.assertAlmostEqual(orbital, Truth.ORBITAL, delta=0.012)
        self.assertAlmostEqual(spin, Truth.SPIN, delta=0.03)
        display.viewer.set_rectangle_roi(QRectF(2.9, 1.1, 1.7, 0.9))  # the triangle opposite
        self.wait(lambda: moments()[1] < 0)
        orbital, spin = moments()
        self.assertAlmostEqual(orbital, -Truth.ORBITAL, delta=0.012)
        self.assertAlmostEqual(spin, -Truth.SPIN, delta=0.03)

    def test_3_directions_of_the_spins(self) -> None:
        self.click("XMLD_stack")

        def run(dialog) -> int:
            dialog.spin_first_angle.setValue(-90.0)
            dialog.spin_angle_step.setValue(15.0)
            dialog.accept()
            return dialog.result()

        with patch.object(XMLDFitDialog, "exec", run):
            self.choose("Magnetism > Fit XMLD Map…")
        self.wait(lambda: self.window._xmld_fit_thread is None)
        angles = next(item for item in self.experiment.items() if item.name.endswith("xmld_angle"))
        domains = example.xmld_domains(160, 160)[::-1]  # as the camera flips it
        for number, axis in enumerate(Truth.AXES):
            with self.subTest(axis=axis):
                off = (angles.stack.data[0][domains == number] - axis + 90.0) % 180.0 - 90.0
                self.assertAlmostEqual(float(np.median(off)), 0.0, delta=0.3)
                self.assertLess(float(np.std(off)), 4.0)
        display = self.open(angles.name)
        self.choose("Magnetism > Arrow Map…")
        self.assertTrue(display.arrow_map_settings)

    def test_4_the_core_level(self) -> None:
        self.window.display_experiment_item(self.item("Au_4f").item_id)
        self.app.processEvents()
        self.choose("Analysis > Peak Fitting…")
        fit = next(iter(self.window.peak_fit_windows))
        for _ in range(2):
            fit.add_element_line("Au", "4f")
        # The circle of the second one onto the top of the small peak, as a hand
        # does it: a little beside.
        spectrum = self.item("Au_4f").profile
        near = np.abs(spectrum.coords["x"].values - Truth.AU_4F - 1.1) < 0.3
        handle = fit._handles[fit.model.components[1].uid]
        for wide, high in ((0.0, 0.0), (-0.12, 150.0), (0.12, -150.0)):
            with self.subTest(wide=wide, high=high):
                handle.setPos(Truth.AU_4F + 1.1 + wide, float(spectrum.values[near].max()) + high)
                fit._handle_moved(fit.model.components[1].uid, handle)
                fit._handle_released()
                self.assertIsNotNone(fit.run_fit())
                first, second = fit.model.components
                self.assertAlmostEqual(first.position.value, Truth.AU_4F, delta=0.02)
                self.assertAlmostEqual(second.position.value, Truth.AU_4F + Truth.AU_SHIFT, delta=0.03)
                share = [float(fit.table.item(row, 5).text()) for row in range(4)]
                self.assertAlmostEqual(sum(share), 100.0, delta=0.3)
                self.assertAlmostEqual(sum(share[2:]), 100 * Truth.AU_SHARE, delta=1.5)

    def test_5_thickness_of_the_oxides(self) -> None:
        self.open("oxides_OD")
        self.choose("STXM > Reference Fit…")
        fit = self.window.reference_fit_window
        self.assertEqual(
            [action.text().rpartition("/")[2] for action in fit.dataset_menu().actions()][-2:], ["FeO_1nm", "Fe2O3_1nm"]
        )
        rows = fit.add_datasets([self.item(name).item_id for name in ("FeO_1nm", "Fe2O3_1nm")])
        self.assertEqual([row.reference().kind for row in rows], ["od1", "od1"])
        before = {item.item_id for item in self.experiment.items()}
        fit.btn_fit.click()
        self.wait(lambda: not fit._running)
        maps = {item.name: item.stack.data[0] for item in self.experiment.items() if item.item_id not in before}
        x, y = example._pixels(100, 130, 2.6)
        for name, wanted in (("FeO_1nm", (Truth.FEO, 0.0, Truth.FEO)), ("Fe2O3_1nm", (0.0, Truth.FE2O3, Truth.FE2O3))):
            for centre, thickness in zip((0.6, 1.9, 1.25), wanted, strict=True):
                with self.subTest(name, at=centre):
                    there = np.hypot(x - centre, y - 1.0) < 0.1
                    self.assertAlmostEqual(float(np.mean(maps[name][there])), thickness, delta=0.5)

    def test_6_the_top_of_the_band(self) -> None:
        self.open("band_map")
        self.choose("View > Slice Viewer")
        self.assertEqual(len(self.window.slice_viewer_windows), 1)
        stack = self.item("band_map").stack
        middle = stack.data[:, 39:42, 39:42].mean(axis=(1, 2))  # at the centre of the zone
        self.assertEqual(float(stack.z_coords[np.argmax(middle)]), Truth.BAND_TOP)
        near = np.abs(stack.z_coords - Truth.BAND_TOP) < 0.2
        top = np.sum(stack.z_coords[near] * (middle[near] - 32.0)) / np.sum(middle[near] - 32.0)
        self.assertAlmostEqual(float(top), Truth.BAND_TOP, delta=0.02)

    def test_7_the_magnetization_goes_round_in_the_squares(self) -> None:
        self.click("Co_plus", "Co_minus")
        with patch.object(XMCDSourceDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            self.choose("Magnetism > Magnetization Map…")
        (window,) = self.window.magnetization_windows
        ready = lambda: window._result is not None and window._result.settings == window.settings()
        self.wait(ready)
        self.assertEqual([box.answer.state for box in window.answers], ["good", "good", "good", "orange"])
        for place in ((4.4, 0.9, 1.1, 1.1), (4.2, 8.6, 0.9, 0.9)):  # beside the squares, as Shift-drag does it
            window._zero_drawn(*place)
        self.wait(ready)
        self.assertEqual([box.answer.state for box in window.answers], ["good"] * 4)
        self.assertEqual((window.settings().light, window.settings().grazing), (0.0, Truth.GRAZING))
        self.assertTrue(window.save_maps())
        angle, size = (self.item(f"Co_plus_m_{name}").stack for name in ("angle", "inplane"))
        x, y = angle.x_coords - angle.x_coords.mean(), angle.y_coords.mean() - angle.y_coords  # y up, as seen
        x, y = np.meshgrid(x, y)
        for (centre_x, centre_y, _half, turn), beside in zip(example._TWO_SQUARES, ("left", "right")):
            for name, right, up, wanted in (
                ("lowest", 0, -1, 0.0), ("right", 1, 0, 90.0), ("uppermost", 0, 1, 180.0), ("left", -1, 0, -90.0),
            ):
                with self.subTest(square=beside, triangle=name):
                    there = np.hypot(x - centre_x - 0.95 * right, y - centre_y - 0.95 * up) < 0.35
                    off = (angle.data[0][there] - wanted - (0.0 if turn > 0 else 180.0) + 180.0) % 360.0 - 180.0
                    self.assertAlmostEqual(float(np.mean(off)), 0.0, delta=1.0)
                    self.assertAlmostEqual(float(np.mean(size.data[0][there])), Truth.MAGNETIZATION, delta=0.0015)
        display = self.open("Co_plus_m_angle")
        self.choose("Magnetism > Arrow Map…")
        self.assertEqual(display.arrow_map_settings["period"], 360)


class OpeningTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.window.show()
        QTest.qWait(100)  # let startup windows open (they change the layout)

    def test_the_file_menu_opens_it(self) -> None:
        window = self.window
        self.assertEqual(window.action_open_example.text(), "Open Example Experiment")
        self.assertIn(window.action_open_example, window.file_menu.actions())
        with patch.object(QMessageBox, "question") as asked:
            window.action_open_example.trigger()
        asked.assert_not_called()
        self.assertEqual(tuple(folder.name for folder in window.experiment.folders(window.experiment.root_folder_id)), example.FOLDERS)
        self.wait_for_the_windows()
        self.assertFalse(window._experiment_has_unsaved_changes())  # nothing of the user's yet
        window.autosave.enabled = True
        with patch.object(window.autosave, "_write"):
            self.assertFalse(window.autosave.autosave_if_changed())
            window.experiment.create_folder("mine")
            window._mark_experiment_dirty("create_folder")
            self.assertTrue(window.autosave.autosave_if_changed())
        window.autosave.enabled = False
        shown = [notebook for notebook in window.notebook_windows.values() if notebook.isVisible()]
        self.assertEqual(len(shown), 1)
        self.assertEqual(shown[0].text_edit.toPlainText(), example.text())
        self.assertNotIn(shown[0].focusWidget(), (shown[0].title_edit, shown[0].text_edit))  # an A is a command
        self.assertFalse(window.workspace.data_tree.empty_hint.isVisible())

    def test_what_is_open_is_not_lost(self) -> None:
        window = self.window
        window.add_stack_to_experiment(ImageStack(np.zeros((1, 4, 4)), name="mine"))
        before = window.experiment
        with patch.object(window, "_confirm_replace_experiment_with_unsaved_changes", return_value=False) as asked:
            window.action_open_example.trigger()
        asked.assert_called_once_with("opening the example")
        self.assertIs(window.experiment, before)
        self.assertEqual([item.name for item in before.items()], ["mine"])
        self.assertFalse(window.notebook_windows)

    def wait_for_the_windows(self) -> None:
        """They come to rest half a second after the example is opened."""
        end = time.monotonic() + 0.9
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def test_what_the_user_adds_is_asked_about(self) -> None:
        """Also what is only in a window, such as its title."""
        window = self.window

        def words() -> None:
            next(iter(window.notebook_windows.values())).text_edit.appendPlainText("my own words")

        def title() -> None:
            item = next(item for item in window.experiment.items() if item.name == "CL_raw")
            window.display_experiment_item(item.item_id)
            shown = window.stack_display_windows[item.item_id]
            window._set_active_window(item.item_id, shown)
            with patch("pyathina.app_window_menus.ask_window_title", return_value="Mine"), patch.object(window, "_window_to_title", return_value=shown):
                window.change_window_title()

        for change in (words, title):
            with self.subTest(change.__name__):
                window._mark_experiment_clean()
                window.action_open_example.trigger()
                self.wait_for_the_windows()
                self.assertFalse(window._experiment_has_unsaved_changes())
                change()
                self.assertTrue(window._experiment_has_unsaved_changes())

    def test_save_as_offers_a_name_no_file_has(self) -> None:
        window = self.window

        def offered() -> str:
            with patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=("", "")) as asked:
                window.save_experiment_as_dialog()
            return asked.call_args.args[2]

        with tempfile.TemporaryDirectory() as folder:
            window.settings.setValue("experiment/last_directory", folder)
            self.assertEqual(offered(), str(Path(folder) / "experiment.h5"))
            for name in ("experiment.h5", "experiment 2.h5", "example.h5"):
                (Path(folder) / name).write_bytes(b"another one")
            self.assertEqual(offered(), str(Path(folder) / "experiment 3.h5"))
            window._mark_experiment_clean()
            window.action_open_example.trigger()
            self.assertEqual(offered(), str(Path(folder) / "example 2.h5"))
            window.settings.remove("experiment/last_directory")

    def test_saved_and_opened_again(self) -> None:
        window = self.window
        window.action_open_example.trigger()
        data = {item.name: np.array(item.stack.data if item.stack is not None else item.profile.values) for item in window.experiment.items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.h5"
            self.assertTrue(window.save_experiment_file(path))
            window.create_new_experiment()
            self.assertFalse(window.experiment.items())
            window.open_experiment_file(path)
            self.wait_until(lambda: len(window.experiment.items()) == len(data))
            for item in window.experiment.items():
                with self.subTest(item.name):
                    np.testing.assert_array_equal(item.stack.data if item.stack is not None else item.profile.values, data[item.name])
            self.assertEqual(window.experiment.notebooks()[0].text, example.text())
            # An experiment like any other now: an image looked at is a change.
            self.assertNotIn(example.METADATA_KEY, window.experiment.metadata)
            window.create_new_experiment()  # lets go of the file

    def wait_until(self, done) -> None:
        end = time.monotonic() + 20.0
        while not done() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(done())


if __name__ == "__main__":
    unittest.main()
