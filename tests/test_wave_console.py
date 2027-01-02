from __future__ import annotations

import locale
import math
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QUrl
from PyQt6.QtWidgets import QApplication

from pyathina import igor_runtime
from pyathina.experiment import Experiment
from pyathina.igor_syntax import (
    Binary,
    IgorSyntaxError,
    Operation,
    Ref,
    Ternary,
    parse_expression,
    parse_line,
)
from pyathina.image_operations import layer_images
from pyathina.models import ImageStack
from pyathina.repeat_processing import history
from pyathina.scripting import SCRIPT_OPERATION_METADATA_KEY, PyAthinaSession
from pyathina.scripting_ui import CONSOLE_GUIDE_KEY, CONSOLE_MODE_KEY, PythonConsoleWindow
from pyathina.wave_console import Wave, WaveConsole, wave_alias
from pyathina.xpsprofile import photon_energy_from_metadata
from tests.qt_cleanup import dispose


class _ConsoleCase(unittest.TestCase):
    mode = "python"

    def setUp(self) -> None:
        self.experiment = Experiment()
        self.w1 = self.experiment.add_stack(
            ImageStack(np.arange(24.0).reshape(2, 3, 4), name="w1")
        )
        self.ones = self.experiment.add_stack(
            ImageStack(np.ones((2, 3, 4)), name="source [bin]")
        )
        self.changed = []
        self.session = PyAthinaSession(self.experiment, changed=self.changed.append)
        self.console = WaveConsole(self.session, mode=self.mode)

    def run_lines(self, *lines: str) -> str:
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for line in lines:
                self.console.push(line)
        return stream.getvalue()

    def wave(self, name: str) -> np.ndarray:
        item = next(item for item in self.experiment.items() if item.name == name)
        data = item.stack.data if item.stack is not None else item.profile.values
        return np.asarray(data)

    def item(self, name: str):
        return next(item for item in self.experiment.items() if item.name == name)

    def printed(self, *lines: str) -> list[str]:
        """Output lines of Print, without Igor's two leading spaces."""
        return [line[2:] if line.startswith("  ") else line for line in self.run_lines(*lines).splitlines()]


class PythonConsoleTests(_ConsoleCase):
    mode = "python"

    def test_waves_by_name_and_new_wave_from_arithmetic(self) -> None:
        output = self.run_lines("w3 = (w1 - source_bin) * 2")
        self.assertEqual(output, "")
        np.testing.assert_array_equal(
            self.wave("w3"), (np.arange(24.0).reshape(2, 3, 4) - 1) * 2
        )
        np.testing.assert_array_equal(self.wave("w1"), np.arange(24.0).reshape(2, 3, 4))
        record = self.item("w3").metadata[SCRIPT_OPERATION_METADATA_KEY]
        self.assertEqual(record["parameters"]["command"], "w3 = (w1 - source_bin) * 2")
        self.assertEqual({source["name"] for source in record["sources"]}, {"w1", "source [bin]"})

    def test_assignment_to_an_existing_wave_changes_it_and_undo_reverts(self) -> None:
        original = self.wave("w1").copy()
        self.run_lines("w1 *= 2")
        np.testing.assert_array_equal(self.wave("w1"), original * 2)
        self.run_lines("w1[0, 0, 0] = -5")
        self.assertEqual(self.wave("w1")[0, 0, 0], -5)
        self.run_lines("w1 = 7")
        self.assertTrue(np.all(self.wave("w1") == 7))
        self.run_lines("Undo()", "Undo()")
        np.testing.assert_array_equal(self.wave("w1"), original * 2)
        self.run_lines("Undo()")
        np.testing.assert_array_equal(self.wave("w1"), original)
        self.assertIn("Nothing to undo", self.run_lines("Undo()"))
        self.assertEqual(len(self.experiment), 2)

    def test_call_syntax_makes_new_waves(self) -> None:
        self.run_lines("w2 = Bin(w1, 2)", "w4 = Smooth(w1, 3)")
        self.assertEqual(self.wave("w2").shape, (2, 1, 2))
        self.assertEqual(self.wave("w4").shape, (2, 3, 4))
        self.assertEqual(self.wave("w1").shape, (2, 3, 4))
        # No Igor command syntax in Python mode.
        self.assertIn("SyntaxError", self.run_lines("Bin w1, 2"))

    def test_waves_from_other_folders_and_liberal_names(self) -> None:
        self.assertEqual(wave_alias("source [bin]"), "source_bin")
        self.assertEqual(wave_alias("12 scan"), "w_12_scan")
        self.run_lines("NewDataFolder('sub')", "cd('sub')")
        self.assertIn("NameError", self.run_lines("w1"))
        self.run_lines("copy = W('root:w1') + 1", "cd('..')")
        sub = next(folder for folder in self.experiment.folders() if folder.name == "sub")
        self.assertEqual([item.name for item in self.experiment.items(sub.folder_id)], ["copy"])
        self.assertEqual(self.console.locals["GetDataFolder"](), "root")

    def test_two_names_with_one_alias(self) -> None:
        # Both were XAS_mu, and XAS_mu /= 2 halved the first.
        for name, value in (("XAS mu+", 1.0), ("XAS mu-", 2.0)):
            self.experiment.add_stack(ImageStack(np.full((2, 2, 2), value), name=name))
        listed = self.run_lines("ls()")
        self.assertIn("XAS mu+  (as XAS_mu) ", listed)
        self.assertIn("XAS mu-  (as XAS_mu__2) ", listed)
        self.assertIn("source [bin]  (as source_bin) ", listed)
        self.run_lines("XAS_mu__2 /= 4", "total = XAS_mu + xas_MU__2")
        np.testing.assert_array_equal(self.wave("XAS mu-"), np.full((2, 2, 2), 0.5))
        np.testing.assert_array_equal(self.wave("XAS mu+"), np.full((2, 2, 2), 1.0))
        np.testing.assert_array_equal(self.wave("total"), np.full((2, 2, 2), 1.5))
        # A new name is a new wave, whatever has an alias.
        self.run_lines("XAS_mu_2 = XAS_mu * 8")
        np.testing.assert_array_equal(self.wave("XAS_mu_2"), np.full((2, 2, 2), 8.0))
        np.testing.assert_array_equal(self.wave("XAS mu-"), np.full((2, 2, 2), 0.5))

    def test_an_alias_means_no_other_wave_later(self) -> None:
        first, second = (
            self.experiment.add_stack(ImageStack(np.full((1, 2, 2), value), name=name))
            for name, value in (("I+", 1.0), ("I-", 2.0))
        )
        self.run_lines("ls()")
        # Without the first one the second keeps its alias.
        self.run_lines("KillWaves(I)")
        self.assertIn("NameError", self.run_lines("I"))
        self.assertIn("I-  (as I__2) ", self.run_lines("ls()"))
        self.run_lines("Undo()")
        self.assertEqual(self.console.find_wave("I").item_id, first.item_id)
        # A renamed one leaves its alias to nobody.
        self.experiment.rename_item(first.item_id, "sum")
        self.experiment.add_stack(ImageStack(np.zeros((1, 2, 2)), name="I*"))
        self.assertIn("NameError", self.run_lines("I"))
        listed = self.run_lines("ls()")
        self.assertIn("I-  (as I__2) ", listed)
        self.assertIn("I*  (as I__3) ", listed)
        # Another wave called as the alias is that name's; also in ls.
        self.experiment.rename_item(first.item_id, "I__2")
        self.assertEqual(self.console.find_wave("I__2").item_id, first.item_id)
        self.assertIn("I-  (as I__4) ", self.run_lines("ls()"))
        self.assertEqual(self.console.find_wave("I__4").item_id, second.item_id)
        # A name of its own comes before a number: "I  _5" keeps I__5.
        self.experiment.add_stack(ImageStack(np.zeros((1, 2, 2)), name="I/"))
        self.experiment.add_stack(ImageStack(np.zeros((1, 2, 2)), name="I  _5"))
        listed = self.run_lines("ls()")
        self.assertIn("I  _5  (as I__5) ", listed)
        self.assertIn("I/  (as I__6) ", listed)

    def test_duplicate_rename_kill_and_undo(self) -> None:
        self.run_lines("Duplicate(w1, 'w1_copy')", "Rename(w1_copy, 'renamed')")
        self.assertIn("renamed", [item.name for item in self.experiment.items()])
        self.run_lines("KillWaves(renamed)")
        self.assertNotIn("renamed", [item.name for item in self.experiment.items()])
        self.run_lines("Undo()")
        self.assertIn("renamed", [item.name for item in self.experiment.items()])
        self.run_lines("Undo()", "Undo()")
        self.assertEqual(len(self.experiment), 2)

    def test_pointwise_arithmetic_ignores_different_axis_values(self) -> None:
        other = ImageStack(np.ones((2, 3, 4)), name="shifted")
        other.data_array = other.data_array.assign_coords(z=[700.0, 701.0])
        self.experiment.add_stack(other)
        self.run_lines("diff = w1 - shifted")
        np.testing.assert_array_equal(self.wave("diff"), np.arange(24.0).reshape(2, 3, 4) - 1)

    def test_numbers_profiles_and_plain_variables(self) -> None:
        output = self.run_lines("mean(w1)", "WaveMax(w1)", "np.mean(w1)")
        self.assertIn("11.5", output)
        self.assertIn("23.0", output)
        self.run_lines('spectrum = w1.mean(("y", "x"))', "_tmp = w1 * 0", "n = 3")
        self.assertEqual(self.wave("spectrum").shape, (2,))
        names = [item.name for item in self.experiment.items()]
        self.assertNotIn("_tmp", names)
        self.assertNotIn("n", names)
        self.assertEqual(self.console.locals["n"], 3)
        self.assertIsInstance(self.console.locals["w1"], Wave)

    def test_differences_of_times_are_variables_as_the_times_are(self) -> None:
        # They were datasets, which no file could hold; then dt = t - t[0]
        # was an error, though t is a variable.
        output = self.run_lines(
            "t = np.array(['2026-01-01T10:00', '2026-01-01T10:05'], 'M8[s]')",
            "dt = t - t[0]",
            "frames = np.zeros((2, 3), 'm8[s]')",
            "seconds = dt / np.timedelta64(1, 's')",
        )
        self.assertEqual(output, "")
        self.assertEqual(self.console.locals["dt"].dtype, np.dtype("m8[s]"))
        self.assertEqual(self.console.locals["frames"].shape, (2, 3))
        self.assertEqual({item.name for item in self.experiment.items()}, {"w1", "source [bin]", "seconds"})
        np.testing.assert_array_equal(self.wave("seconds"), [0.0, 300.0])
        self.assertIn("is a wave", self.run_lines("w1 = dt"))

    def test_bare_arrays_and_numbers_keep_the_wave_calibration(self) -> None:
        stack = self.experiment.get(self.w1.item_id).stack
        stack.data_array = stack.data_array.assign_coords(
            x=("x", np.linspace(10.0, 13.0, 4), {"units": "um"}),
            z=("z", [700.0, 705.0], {"units": "eV"}),
        )
        stack.data_array.attrs["source"] = "beamtime"
        self.run_lines("w1 = 0", "w1 = w1.values + 1")
        stored = self.experiment.get(self.w1.item_id).stack.data_array
        np.testing.assert_array_equal(stored.values, 1)
        np.testing.assert_allclose(stored.coords["x"].values, [10.0, 11.0, 12.0, 13.0])
        np.testing.assert_allclose(stored.coords["z"].values, [700.0, 705.0])
        self.assertEqual(stored.coords["z"].attrs.get("units"), "eV")
        self.assertEqual(stored.attrs.get("source"), "beamtime")

    def test_integer_waves_become_float_instead_of_wrapping(self) -> None:
        item = self.experiment.add_stack(
            ImageStack(np.full((1, 3, 3), 10, dtype=np.uint16), name="counts")
        )
        self.run_lines("counts[0, 0, 0] = -5", "counts[0, 1, 1] = 2.5")
        stored = self.experiment.get(item.item_id).stack.data
        self.assertEqual(stored[0, 0, 0], -5)
        self.assertEqual(stored[0, 1, 1], 2.5)

    def test_arithmetic_with_whole_number_waves_is_in_double(self) -> None:
        # 50 - 100 was 65486 and 50*2000 was 34464 in 16 bits.
        self.session.add(np.array([50, 150], dtype=np.uint16), name="counts")
        self.session.add(np.array([1, 0], dtype=np.int64), name="order")
        self.run_lines("less = counts - 100", "product = counts * (counts + 1950)")
        np.testing.assert_array_equal(self.wave("less"), [-50, 50])
        np.testing.assert_array_equal(self.wave("product"), [100000, 315000])
        # Comparisons, bit operations and indexes still take them.
        self.run_lines("_seen = [(counts > 100).dtype, (counts & 3).values, less[order].values, less[1 - order].values]")
        dtype, bits, swapped, same = self.console.locals["_seen"]
        self.assertEqual(dtype, np.bool_)
        np.testing.assert_array_equal(bits, [2, 2])
        np.testing.assert_array_equal(swapped, [50, -50])
        np.testing.assert_array_equal(same, [-50, 50])
        # A mask of whole numbers leaves an image in single precision.
        self.session.add(np.array([0.5, 1.5], dtype=np.float32), name="image")
        self.run_lines("masked = image * counts", "counts -= 100")
        self.assertEqual(self.wave("masked").dtype, np.float32)
        np.testing.assert_array_equal(self.wave("counts"), [-50, 50])

    def test_names_with_slashes_and_del(self) -> None:
        # W takes "any wave by name or path": "Fe/Co ratio" was only a path.
        for name in ("Fe/Co ratio", "scan_12.h5:/entry/data"):
            self.experiment.add_stack(ImageStack(np.full((1, 2, 2), 3.0), name=name), name=name)
            self.assertEqual(self.run_lines(f"made = W({name!r}) * 2"), "")
            np.testing.assert_array_equal(self.wave("made"), 6)
        # Python says "not defined" of whatever fails in del.
        self.assertEqual(self.run_lines("del w1"), "'w1' is a wave; use KillWaves(w1) to remove it.\n")
        self.assertIn("w1", [item.name for item in self.experiment.items()])
        self.run_lines("n = 3", "del n")
        self.assertIn("NameError", self.run_lines("n"))

    def test_display_asks_the_gui(self) -> None:
        shown = []
        self.session.display_requested = shown.append
        self.run_lines("Display(w1, source_bin)")
        self.assertEqual([item.name for item in shown], ["w1", "source [bin]"])
        self.assertIn("not stored yet", self.run_lines("Display(w1 + 1)"))

    def test_console_window_runs_wave_commands(self) -> None:
        app = QApplication.instance() or QApplication([])
        type(self)._app = app
        window = PythonConsoleWindow(self.session)
        self.addCleanup(dispose, window)
        window.set_mode("python", announce=False)
        window.input.setText("w5 = w1 + 1")
        window.execute_current()
        window.input.setText("ls()")
        window.execute_current()
        self.assertIn("w5", window.output.toPlainText())
        np.testing.assert_array_equal(self.wave("w5"), np.arange(24.0).reshape(2, 3, 4) + 1)
        window._recall_history(-1)
        self.assertEqual(window.input.text(), "ls()")
        app.processEvents()


class SessionInTheConsoleTests(_ConsoleCase):
    def names(self) -> list[str]:
        return sorted(item.name for item in self.experiment.items())

    def test_undo_knows_what_the_session_does(self) -> None:
        # It took back the command before it instead, a result of hours.
        before = self.wave("w1").copy()
        self.run_lines("hours = np.arange(5.0)")
        there = self.names()
        for line, then in (
            ("_item = session.remove('w1')", [name for name in there if name != "w1"]),
            ("_item = session.rename('w1', 'other')", sorted("other" if name == "w1" else name for name in there)),
            ("_item = session.replace('w1', np.zeros((2, 3, 4)))", there),
            ("_item = session.replace('w1', w1 * 2)", there),
            ("w1[0] = 7; _item = session.replace('w1', w1.xr[:1])", there),
        ):
            with self.subTest(line):
                self.assertEqual(self.run_lines(line), "")
                self.assertEqual(self.names(), then)
                self.assertIn("Undid: w1", self.run_lines("Undo()"))
                self.assertEqual(self.names(), there)
                np.testing.assert_array_equal(self.wave("w1"), before)
        self.run_lines("_item = session.restore(session.remove('w1'))")
        self.assertIn("Undid: hours", self.run_lines("Undo()"))
        self.assertEqual(self.names(), [name for name in there if name != "hours"])

    def test_the_session_keeps_what_it_is_given(self) -> None:
        self.run_lines("_item = session.replace('w1', w1 * 2)")
        np.testing.assert_array_equal(self.wave("w1"), np.arange(24.0).reshape(2, 3, 4) * 2)
        # A wave with its axes; it lost them, and a spectrum was refused.
        self.run_lines(
            "p = xr.DataArray(np.array([3, 1, 2], 'u1'), dims=('E',), coords={'E': [700.0, 705.0, 710.0]})",
            "_item = session.add(p * 2, name='twice')", "_item = session.add(np.sort(p), name='ordered')",
        )
        twice, ordered = (next(item.profile for item in self.experiment.items() if item.name == name) for name in ("twice", "ordered"))
        np.testing.assert_array_equal(twice.coords["E"], [700.0, 705.0, 710.0])
        np.testing.assert_array_equal(twice, [6.0, 2.0, 4.0])
        np.testing.assert_array_equal(ordered, [1, 2, 3])

    def test_layers_are_numbers_and_factors_are_whole(self) -> None:
        # True and False were the layers 1 and 0, Bin(w1, 2.7) binned by 2.
        for line, said in (
            ("a = SelectLayers(w1, [False, True])", "not by True and False"),
            ("a = RemoveLayers(w1, w1.xr.z.values > 0)", "not by True and False"),
            ("mask = np.array([0, 1]) > 0; a = SelectLayers(w1, mask)", "not by a wave"),
            ("a = SelectLayers(w1, 0.5)", "must be a whole number, not 0.5"),
            ("a = Bin(w1, 1.9)", "must be a whole number, not 1.9"),
        ):
            with self.subTest(line):
                self.assertIn(said, self.run_lines(line))
        # Numbers kept as a wave of doubles are no mask.
        self.run_lines(
            "_six = session.add(np.arange(24.0).reshape(6, 2, 2), name='six')", "idx = np.array([0.0, 2.0, 5.0])",
            "_item = session.apply('select_layers', 'six', indices=idx, name='three')",
        )
        np.testing.assert_array_equal(self.wave("three"), self.wave("six")[[0, 2, 5]])
        self.assertEqual(self.run_lines("a = SelectLayers(w1, np.flatnonzero(mask))"), "")
        np.testing.assert_array_equal(self.wave("a"), self.wave("w1")[1:])
        # xarray's True and False were the layers 1 and 0 (both of them, where
        # the second was meant); so was a mask kept as a wave for the session.
        for line, said in (
            ("b = SelectLayers(w1, w1.xr.z > 0)", "not by True and False"),
            ("b = RemoveLayers(w1, np.array(True))", "not by True and False"),
            ("b = session.apply('select_layers', 'w1', indices=w1.xr.z > 0)", "not by True and False"),
            ("b = session.apply('select_layers', 'w1', indices=mask)", "not by a wave"),
        ):
            with self.subTest(line):
                self.assertIn(said, self.run_lines(line))
        self.assertNotIn("b", self.names())
        # The numbers that the message names, kept as a wave, are taken.
        self.assertEqual(self.run_lines("numbers = np.flatnonzero(mask)", "c = SelectLayers(w1, numbers)", "d = RemoveLayers(w1, numbers)"), "")
        np.testing.assert_array_equal(self.wave("c"), self.wave("w1")[1:])
        np.testing.assert_array_equal(self.wave("d"), self.wave("w1")[:1])
        self.assertEqual(self.run_lines("_item = session.apply('select_layers', 'w1', indices=numbers, name='e')"), "")
        np.testing.assert_array_equal(self.wave("e"), self.wave("w1")[1:])


class AttributesWithArraysTests(_ConsoleCase):
    def energies(self) -> list:
        return [photon_energy_from_metadata(self.item("w1").stack.data_array.attrs, (layer, 2)) for layer in range(2)]

    def test_arrays_inside_a_dictionary_are_compared(self) -> None:
        # A correction of photon energies typed there was dropped, and nothing said so.
        for form in ("[{}]", "np.array([{}])", "{{'value': [{}]}}", "{{'value': np.array([{}])}}", "{{'data': np.array([{}])}}"):
            with self.subTest(form):
                self.run_lines(f"w1.xr.attrs['hv'] = {form.format('700., 710.')}")
                steps = self.console.steps_made
                self.assertEqual(self.run_lines(f"w1.xr.attrs['hv'] = {form.format('701., 711.')}"), "")
                self.assertEqual((self.energies(), self.console.steps_made), ([701.0, 711.0], steps + 1))
                # The same again, or only read: nothing has changed.
                self.run_lines(f"w1.xr.attrs['hv'] = {form.format('701., 711.')}", "m = w1.xr.mean()")
                self.assertEqual(self.console.steps_made - steps, 1)
        self.run_lines("w1.xr.attrs['hv']['data'][1] = 712")  # in its place
        self.assertEqual(self.energies(), [701.0, 712.0])

    def test_arrays_in_the_attributes_of_an_axis(self) -> None:
        self.run_lines("w1.xr.coords['z'].attrs['read'] = {'back': np.array([1., np.nan])}")
        self.run_lines("w1.xr.coords['z'].attrs['read'] = {'back': np.array([2., np.nan])}")
        self.assertEqual(self.item("w1").stack.data_array.coords["z"].attrs["read"]["back"][0], 2.0)


class UndoOwnStepsTests(_ConsoleCase):
    mode = "igor"

    def first(self) -> list[float]:
        return [float(v) for v in self.wave("w1")[:, 0, 0]]

    def test_undo_leaves_what_a_menu_did_since(self) -> None:
        # Undo put back the wave of before the command: a flip, crop or
        # filter done on it since (a menu replaces the stack) was lost.
        self.run_lines("w1[0][0][0] = 100")
        self.assertEqual(self.first(), [100.0, 12.0])
        flipped = ImageStack(np.asarray(self.w1.stack.data)[::-1].copy(), name="w1")
        self.experiment.update_stack(self.w1.item_id, flipped, update_name=False)
        output = self.run_lines("Undo")
        self.assertIn("w1 was changed since; not undone.", output)
        self.assertNotIn("Undid", output)
        self.assertEqual(self.first(), [12.0, 100.0])
        # Nor do steps of before the menu come back after a later command.
        self.run_lines("w1 += 1", "Undo")
        self.assertEqual(self.first(), [12.0, 100.0])
        self.assertIn("Nothing to undo", self.run_lines("Undo"))

    def test_undo_still_takes_back_its_own_steps_in_a_row(self) -> None:
        self.run_lines("w1 += 1", "w1 *= 2", "Make/N=3 fresh = p")
        self.assertEqual(self.first(), [2.0, 26.0])
        self.assertIn("Undid", self.run_lines("Undo"))
        self.assertEqual([i.name for i in self.experiment.items() if i.name == "fresh"], [])
        self.run_lines("Undo")
        self.assertEqual(self.first(), [1.0, 13.0])
        self.run_lines("Undo")
        self.assertEqual(self.first(), [0.0, 12.0])

    def test_a_line_that_changes_a_wave_twice_is_undone_whole(self) -> None:
        # Its second change took the first for a menu's (1.42.2).
        for line, after in (("w1 = 2; w1 += 1", 3.0), ("w1[0][0][0] = 7; w1[1][0][0] = 8", 7.0)):
            self.run_lines("w1 = 1")
            self.run_lines(line)
            self.assertEqual(self.first()[0], after)
            output = self.run_lines("Undo")
            self.assertIn("Undid: w1", output)
            self.assertNotIn("changed since", output)
            np.testing.assert_array_equal(self.wave("w1"), 1.0)
        console = WaveConsole(self.session, mode="python")
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            console.push("w1 = w1*0 + 2")
            console.push("w1 = w1*2; w1 = w1 + 1")
            console.push("Undo()")
        self.assertNotIn("changed since", stream.getvalue())
        np.testing.assert_array_equal(self.wave("w1"), 2.0)

    def test_a_note_is_a_step_of_its_own(self) -> None:
        # Undo after Note took back the command before it instead.
        self.run_lines("w1[0][0][0] = 100", 'Note w1, "measured at 300 K"')
        self.assertIn("measured at 300 K", self.run_lines("Print note(w1)"))
        self.run_lines("Undo")
        self.assertEqual(self.first()[0], 100.0)
        self.assertNotIn("300 K", self.run_lines("Print note(w1)"))
        self.run_lines('Note w1, "first"', 'Note w1, "second"', "Undo")
        output = self.run_lines("Print note(w1)")
        self.assertIn("first", output)
        self.assertNotIn("second", output)
        self.run_lines('Note root:, "of the folder"', "Undo")
        self.assertEqual(self.experiment.get_folder("root").note, "")
        self.assertEqual(self.first()[0], 100.0)

    def test_concatenate_kills_a_wave_given_twice_once(self) -> None:
        output = self.run_lines("Make/N=3 a = p", "Concatenate/KILL/O {a, a}, big")
        self.assertNotIn("error", output)
        self.assertEqual([i.name for i in self.experiment.items() if i.name in ("a", "big")], ["big"])
        self.run_lines("Undo")
        self.assertEqual([i.name for i in self.experiment.items() if i.name in ("a", "big")], ["a"])

    def test_a_wave_changed_and_killed_in_one_line_comes_back_as_it_was(self) -> None:
        # It came back changed, "changed since; not undone".
        self.console.set_mode("igor")
        self.run_lines("Make/D/N=3 a = p", "a += 1", "a *= 100; KillWaves a")
        self.assertEqual(self.run_lines("Undo").strip(), "Undid: a")
        np.testing.assert_array_equal(self.wave("a"), [1.0, 2.0, 3.0])
        self.run_lines("Undo")
        np.testing.assert_array_equal(self.wave("a"), [0.0, 1.0, 2.0])
        # The same with its folder.
        self.run_lines("NewDataFolder/S sub", "Make/D/N=2 b = 1", "b += 1", "b = 7; KillDataFolder :")
        self.assertNotIn("not undone", self.run_lines("Undo"))
        b = next(item for item in self.experiment.items() if item.name == "b")
        np.testing.assert_array_equal(b.profile.values, [2.0, 2.0])
        self.run_lines("SetDataFolder root:")
        # What a menu did before the line that killed it stays.
        self.run_lines("a += 1")
        item = next(item for item in self.experiment.items() if item.name == "a")
        item.profile = item.profile * 10.0
        self.run_lines("KillWaves a", "Undo")
        self.assertIn("a was changed since; not undone.", self.run_lines("Undo"))
        np.testing.assert_array_equal(self.wave("a"), [10.0, 20.0, 30.0])

    def test_a_loop_keeps_one_copy_of_each_wave(self) -> None:
        # One per pass: a loop of 100 over a stack of 1 GB kept 100 GB.
        console = WaveConsole(self.session, mode="python")
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for line in ("for k in range(5):", "    w1 += 1", "    fresh = np.ones(4) * k", ""):
                console.push(line)
            [step] = console._undo_stack
            self.assertEqual([entry[0] for entry in step], ["replace", "add"])
            self.assertEqual(self.first(), [5.0, 17.0])
            console.push("Undo()")
        self.assertIn("Undid: w1", stream.getvalue())
        self.assertEqual(self.first(), [0.0, 12.0])
        self.assertNotIn("fresh", [item.name for item in self.experiment.items()])

    def test_the_steps_are_limited_by_their_memory(self) -> None:
        # Ten lines kept ten copies, whatever the size of the wave.
        console = WaveConsole(self.session, mode="igor")
        one = self.w1.stack.data.nbytes  # a wave as large after every line
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for memory, kept in ((4 * 3 * one, 3), (4 * one - 1, 1), (None, 10)):  # a quarter of it
                with self.subTest(memory=memory), mock.patch("pyathina.wave_console.physical_memory", return_value=memory):
                    console.forget_undo()
                    for _line in range(12):
                        console.push("w1[0][0][0] += 1")
                    self.assertEqual(len(console._undo_stack), kept)
                    before = self.first()[0]
                    for _step in range(kept + 1):
                        console.push("Undo")
                    self.assertEqual(self.first()[0], before - kept)
        self.assertIn("Nothing to undo", stream.getvalue())

    def test_a_folder_made_in_python_is_a_step(self) -> None:
        console = WaveConsole(self.session, mode="python")
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            console.push("w1 *= 2")
            console.push('NewDataFolder("scratch")')
            console.push("Undo()")
        self.assertEqual([f.name for f in self.experiment.folders() if f.name == "scratch"], [])
        self.assertEqual(self.first(), [0.0, 24.0])


class ConsoleErrorTests(_ConsoleCase):
    def test_an_error_is_printed_not_reported_as_unexpected(self) -> None:
        # Python's console gives errors to sys.excepthook where a program has
        # set one: athina's opened "Unexpected error" for each typing error.
        reported = []
        output = StringIO()
        with mock.patch.object(sys, "excepthook", lambda *error: reported.append(error)):
            handler = sys.excepthook
            with redirect_stdout(output), redirect_stderr(output):
                for line in ("no_such_name", "1 +* 2", "1 / 0"):
                    self.console.push(line)
            self.assertIs(sys.excepthook, handler)
        self.assertEqual(reported, [])
        for name in ("NameError", "SyntaxError", "ZeroDivisionError"):
            self.assertIn(name, output.getvalue())


class ConsoleWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_starts_in_python_and_remembers_the_mode(self) -> None:
        app_settings().remove(CONSOLE_MODE_KEY)
        self.addCleanup(app_settings().remove, CONSOLE_MODE_KEY)
        session = PyAthinaSession(Experiment())
        window = PythonConsoleWindow(session)
        self.addCleanup(dispose, window)
        self.assertEqual(window.console.mode, "python")
        self.assertTrue(window.mode_buttons["python"].isChecked())
        self.assertEqual(window.prompt_label.text(), ">>>")
        window.mode_buttons["igor"].click()
        self.assertEqual(window.console.mode, "igor")
        self.assertEqual(window.prompt_label.text(), "•")
        again = PythonConsoleWindow(session)
        self.addCleanup(dispose, again)
        self.assertEqual(again.console.mode, "igor")
        again.input.setText("Make/O/N=3 ramp = p^2; Print ramp")
        again.execute_current()
        self.assertIn("ramp[0]= {0,1,4}", again.output.toPlainText())

    def test_an_empty_line_ends_a_python_block(self) -> None:
        app_settings().remove(CONSOLE_MODE_KEY)
        self.addCleanup(app_settings().remove, CONSOLE_MODE_KEY)
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(np.zeros((2, 2, 3)), name="cp"))
        window = PythonConsoleWindow(PyAthinaSession(experiment))
        self.addCleanup(dispose, window)

        def typed(text: str) -> str:
            window.input.setText(text)
            window.execute_current()
            return window.prompt_label.text()

        self.assertEqual(typed(""), ">>>")
        self.assertEqual(typed("for name in ('cp',): W(name)[0] = -1"), "...")
        np.testing.assert_array_equal(np.asarray(item.stack.data)[0], 0.0)
        history = list(window.history)
        self.assertEqual(typed(""), ">>>")  # (it stayed "..." for good)
        np.testing.assert_array_equal(np.asarray(item.stack.data)[0], -1.0)
        self.assertEqual(window.history, history)
        self.assertEqual(typed("print('hello')"), ">>>")
        self.assertIn("hello", window.output.toPlainText())
        self.assertNotIn("SyntaxError", window.output.toPlainText())


class ConsoleGuideTests(unittest.TestCase):
    def test_a_line_copied_from_the_page_runs(self) -> None:
        """The manual made curly quotation marks of those in a description."""
        from pyathina.console_help import _rst

        self.assertEqual(_rst("RotateImage(w, \"FoVRot\"), W('a b')"), "RotateImage(w, \\\"FoVRot\\\"), W(\\'a b\\')")

    def test_every_command_has_a_guide_entry(self) -> None:
        from pyathina import console_help, igor_functions, igor_matrixop, igor_operations

        igor = {entry.name.casefold() for entry in console_help.entries("igor")}
        operations = {
            name
            for name, impl in igor_operations.OPERATIONS.items()
            if impl is not igor_operations._unsupported
        }
        self.assertEqual(sorted(operations - igor), [])
        self.assertEqual(sorted(set(igor_functions.FUNCTIONS) - igor), [])
        matrixop = {name for name in igor_matrixop.functions() if not name.startswith("matrixop ")}
        self.assertEqual(sorted(matrixop - igor), [])
        console = WaveConsole(PyAthinaSession(Experiment()))
        python = {entry.name.casefold() for entry in console_help.entries("python")}
        self.assertEqual(sorted(set(console._helpers) - python), [])

    def test_manual_page_is_current(self) -> None:
        from pathlib import Path

        from pyathina import console_help

        page = Path(__file__).resolve().parents[1] / "docs" / "console_guide.rst"
        self.assertEqual(
            page.read_text(encoding="utf-8"),
            console_help.rst(),
            "Regenerate it: python -m pyathina.console_help > docs/console_guide.rst",
        )

    def test_commands_and_search(self) -> None:
        from pyathina import console_help

        found = console_help.html("igor", "beam")
        self.assertIn("ImageStats", found)
        self.assertNotIn("Redimension", found)
        self.assertIn("Nothing matches", console_help.html("python", "zzzz"))
        make = console_help.insertables("igor").index("Make/O/N=100 ")
        self.assertIn(f"href='insert:{make}'", console_help.html("igor", "Make"))
        stream = StringIO()
        console = WaveConsole(PyAthinaSession(Experiment()), mode="igor")
        with redirect_stdout(stream):
            console.push("Commands")
            console.set_mode("python")
            console.push("Commands()")
        output = stream.getvalue()
        self.assertIn("ImageTransform [/P=layer", output)
        self.assertIn('Smooth(w, size=3, method="gaussian"', output)


class ConsoleGuidePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_question_mark_opens_the_guide_beside_the_command_line(self) -> None:
        from pyathina import console_help

        for key in (CONSOLE_MODE_KEY, CONSOLE_GUIDE_KEY):
            app_settings().remove(key)
            self.addCleanup(app_settings().remove, key)
        session = PyAthinaSession(Experiment())
        window = PythonConsoleWindow(session)
        self.addCleanup(dispose, window)
        window.show()
        width = window.width()
        screen = window.screen().availableGeometry().width()
        self.assertFalse(window.guide.isVisible())
        window.help_button.click()
        self.assertTrue(window.guide.isVisible())
        # Wider by the panel, as far as the screen allows.
        self.assertGreaterEqual(window.width(), min(width + 300, screen))
        self.assertGreater(window.guide.width(), 200)
        self.assertEqual(window.guide.title.text(), "Python guide")
        self.assertIn("Smooth(w, size=3", window.guide.browser.toPlainText())
        window.mode_buttons["igor"].click()
        self.assertEqual(window.guide.title.text(), "Igor Pro emulation guide")
        window.guide.search.setText("beam")
        text = window.guide.browser.toPlainText()
        self.assertIn("ImageStats", text)
        self.assertNotIn("Redimension", text)
        make = console_help.insertables("igor").index("Make/O/N=100 ")
        window.guide.browser.anchorClicked.emit(QUrl(f"insert:{make}"))
        self.assertEqual(window.input.text(), "Make/O/N=100 ")
        # The guide stays open in the next console window.
        again = PythonConsoleWindow(session)
        self.addCleanup(dispose, again)
        self.assertTrue(again.help_button.isChecked())
        window.help_button.click()
        self.assertFalse(window.guide.isVisible())
        self.assertLessEqual(abs(window.width() - min(width, screen)), 12)


    def test_guide_follows_the_appearance(self) -> None:
        from pyathina import theme

        previous = theme.current_appearance()
        self.addCleanup(theme.apply_appearance, previous, app=self.app)
        theme.apply_appearance("light", app=self.app)
        window = PythonConsoleWindow(PyAthinaSession(Experiment()))
        self.addCleanup(dispose, window)
        window.show()
        window.help_button.click()
        theme.apply_appearance("dark", app=self.app)
        self.app.processEvents()
        page = window.guide.browser.toHtml().lower()
        self.assertIn(theme.DARK.text.lower(), page)
        self.assertNotIn(theme.LIGHT.text.lower(), page)


class IgorSyntaxTests(unittest.TestCase):
    def test_precedence_and_associativity_follow_igor(self) -> None:
        # ^ binds tighter than unary minus: -a^b is -(a^b).
        node = parse_expression("-2^2")
        self.assertEqual(node.op, "-")
        # ? : associates left to right: 1 ? 2 : 3 ? 4 : 5 is (1 ? 2 : 3) ? 4 : 5.
        node = parse_expression("1 ? 2 : 3 ? 4 : 5")
        self.assertIsInstance(node, Ternary)
        self.assertIsInstance(node.cond, Ternary)
        # Comparisons associate right to left: a==b>=c is a==(b>=c).
        node = parse_expression("a==b>=c")
        self.assertIsInstance(node, Binary)
        self.assertEqual(node.op, "==")
        self.assertEqual(node.right.op, ">=")

    def test_statements_comments_and_paths(self) -> None:
        statements = parse_line(
            "Make/O w; w = x; root:'my data':v[2] = 1 // a ? : comment; Print 1",
            ["Make"],
        )
        self.assertEqual(len(statements), 3)
        self.assertIsInstance(statements[0], Operation)
        target = statements[2].target.base
        self.assertIsInstance(target, Ref)
        self.assertEqual((target.folder, target.name), ("root:'my data':", "v"))
        # Subrange increments use ";" inside brackets.
        self.assertEqual(len(parse_line("w[0,98;2] = 1")), 1)

    def test_colon_of_the_conditional_needs_spaces(self) -> None:
        with self.assertRaises(IgorSyntaxError):
            parse_expression("a ? b:c")
        self.assertIsInstance(parse_expression("a ? b : c"), Ternary)


class ConsoleLayerNamesTests(_ConsoleCase):
    """What a stack's metadata says of each layer follows the layers that a
    command moves: after Reverse/DIM=2 the names, and the datasets that
    Unpack to source writes to, were those of the other layers."""

    mode = "igor"
    NUMBERS = {"one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0}

    def setUp(self) -> None:
        super().setUp()
        stack = ImageStack(np.stack([np.full((3, 4), value) for value in self.NUMBERS.values()]), name="pairs")
        stack.data_array.attrs["StackedImages"] = list(self.NUMBERS)
        stack.data_array.attrs["StackedImageSources"] = [
            {"data_browser_path": f"root/{name}", "source_name": name} for name in self.NUMBERS
        ]
        self.experiment.add_stack(stack)

    def names(self, wave: str = "pairs") -> list[str]:
        """The names of the layers; each must be the one its number says."""
        [item] = [item for item in self.experiment.items() if item.name == wave]
        named = layer_images(item.stack, source_name=wave)
        for layer, (name, path) in zip(item.stack.data, named, strict=True):
            if name in self.NUMBERS:
                self.assertEqual((layer[0, 0], path), (self.NUMBERS[name], f"root/{name}"))
        return [name for name, _path in named]

    def test_names_follow_the_layers(self) -> None:
        self.assertEqual(self.names(), ["one", "two", "three", "four"])
        for command, names in (
            ("Reverse/DIM=2 pairs", ["four", "three", "two", "one"]),
            ("Reverse/DIM=2/P pairs", ["one", "two", "three", "four"]),
            ("Reverse/DIM=0 pairs", ["one", "two", "three", "four"]),
            ("ImageTransform/O flipPlanes pairs", ["four", "three", "two", "one"]),
            ("DeletePoints/M=2 1, 1, pairs", ["four", "two", "one"]),
            ("DeletePoints/M=0 1, 1, pairs", ["four", "two", "one"]),
            ("ImageTransform/O/P=0 removeZplane pairs", ["two", "one"]),
            ("pairs *= 1", ["two", "one"]),
            ("InsertPoints/M=2 0, 1, pairs", ["pairs[0]", "pairs[1]", "pairs[2]"]),
        ):
            with self.subTest(command=command):
                self.assertEqual(self.run_lines(command), "")
                self.assertEqual(self.names(), names)

    def test_a_part_of_the_layers(self) -> None:
        self.run_lines("Duplicate/R=[][][1,2] pairs, part")
        self.assertEqual(self.names("part"), ["two", "three"])
        # Two more layers: as many as the names once were, and none of them.
        self.run_lines("InsertPoints/M=2 0, 2, part")
        self.assertEqual(self.names("part"), [f"part[{n}]" for n in range(4)])
        self.run_lines("Reverse pairs")  # every value, from the last to the first
        self.assertEqual(self.names(), ["four", "three", "two", "one"])

    def test_no_names_after_a_command_that_can_move_layers(self) -> None:
        # Each line is run on the stack as it was; what is named is what the
        # layers hold (names() checks it), the rest has no names.
        [before] = [item.full_stack for item in self.experiment.items() if item.name == "pairs"]
        for mode, command, wave, named in (
            ("igor", "Duplicate/O pairs, o; o = pairs[p][q][3-r]", "o", False),
            ("igor", "pairs = pairs[p][q][3-r]", "pairs", False),
            ("igor", "pairs = pairs[p][q][r] / 1", "pairs", True),
            ("igor", "pairs[][][2] = pairs[p][q][0]", "pairs", False),
            ("igor", "pairs[][][2] = pairs[p][q][2] * 1", "pairs", True),
            ("igor", "Rotate 12, pairs", "pairs", False),
            ("igor", "Concatenate/O {pairs, pairs}, both", "both", False),
            ("python", "pairs = pairs[::-1]", "pairs", False),
            ("python", "o = pairs[[2, 0, 1, 3]]", "o", False),
            ("python", "pairs = np.flip(pairs, 0)", "pairs", False),
            ("python", "pairs[0] = pairs[1]", "pairs", False),
            ("python", "pairs = pairs * 1", "pairs", True),
            ("python", "o = Reverse(pairs)", "o", True),
        ):
            for item in self.experiment.items():
                self.experiment.remove(item.item_id)
            self.experiment.add_stack(before.copy(deep=True), name="pairs")
            with self.subTest(command=command):
                self.console.set_mode(mode)
                self.assertEqual(self.run_lines(command), "")
                [item] = [item for item in self.experiment.items() if item.name == wave]
                count = item.stack.n_images
                expected = sorted(self.NUMBERS) if named else sorted(f"{wave}[{n}]" for n in range(count))
                self.assertEqual(sorted(self.names(wave)), expected)

    def test_files_are_named_as_long_as_the_layers_are_theirs(self) -> None:
        stack = ImageStack(np.zeros((2, 3, 4)), name="files")
        stack.data_array.attrs["LoadedData"] = [(0, "/d/a.dat"), (1, "/d/b.dat")]
        self.experiment.add_stack(stack)
        self.assertEqual(self.names("files"), ["a.dat", "b.dat"])
        self.run_lines("Reverse/DIM=2 files")
        self.assertEqual(self.names("files"), ["b.dat", "a.dat"])
        self.run_lines("DeletePoints/M=2 0, 1, files", "InsertPoints/M=2 0, 1, files")
        self.assertEqual(self.names("files"), ["files[0]", "files[1]"])


class IgorEmulationTests(_ConsoleCase):
    mode = "igor"

    def setUp(self) -> None:
        super().setUp()
        stack = ImageStack(np.zeros((2, 3, 4)), name="w")
        stack.data_array = stack.data_array.assign_coords(
            x=("x", np.array([10.0, 11.0, 12.0, 13.0])),
            y=("y", np.array([0.0, 0.5, 1.0])),
            z=("z", np.array([700.0, 701.0])),
        )
        self.experiment.add_stack(stack)
        self.experiment.add_stack(ImageStack(np.full((2, 3, 4), 100.0), name="x"))
        self.shown = []
        self.session.display_requested = self.shown.append

    def igor(self, name: str) -> np.ndarray:
        """A wave's values in Igor's order: [row][column][layer]."""
        values = self.wave(name)
        if values.ndim == 1:
            return values
        if values.shape[0] == 1:
            return values[0].T
        return values.transpose(2, 1, 0)

    def test_two_names_with_one_alias(self) -> None:
        for name, value in (("I+", 1.0), ("I-", 2.0)):
            self.experiment.add_stack(ImageStack(np.full((2, 2, 2), value), name=name))
        self.run_lines("I__2 = I__2 * 10")
        np.testing.assert_array_equal(self.wave("I+"), np.full((2, 2, 2), 1.0))
        np.testing.assert_array_equal(self.wave("I-"), np.full((2, 2, 2), 20.0))
        # A wave made in the same line has its alias at once; one that a
        # line makes again keeps it.
        self.run_lines("Make/O/N=3 'I/' = 7, b = I__3[p]", "Make/O/N=3 'I-' = 5, c = I__2[p]")
        np.testing.assert_array_equal(self.wave("b"), np.full(3, 7.0))
        np.testing.assert_array_equal(self.wave("c"), np.full(3, 5.0))

    def test_a_character_out_of_range_is_an_empty_string(self) -> None:
        self.assertEqual(
            self.printed(
                'String st = "abcdef"',
                'Print st[9] + "|" + st[inf] + "|" + st[-inf] + "|" + st[NaN] + "|"; Print "after"',
                'Print st[0] + st[5] + "|" + st[2,inf]',
            ),
            ["||||", "after", "af|cdef"],
        )

    def test_a_wave_called_s_is_not_said_to_be_missing(self) -> None:
        # Where only a wave can be meant, s is the wave of that name.
        self.run_lines("Make/D/N=3 s = p + 1", "Make/N=3 w3 = 0")
        self.assertEqual(
            self.printed(
                "Print WaveExists(s), WaveExists('s'), WaveExists(t)",
                "WaveStats/Q s; Print V_avg",
                "Print numpnts(s), sum(S)",
                "w3 = s + sum(s); Print w3",  # s alone: the point (0 in a 1D wave)
            ),
            ["1  1  0", "2", "3  6", "w3[0]= {6,6,6}"],
        )
        self.assertEqual(self.run_lines("Duplicate s, s2", "Rename s2, t", "Rename t, s3"), "")
        np.testing.assert_array_equal(self.wave("s3"), [1.0, 2.0, 3.0])
        # In an expression it is the point, and the message names the way out.
        for line in ("Print s[1]", "Print s", "s[1] = 4", "s *= 2"):
            with self.subTest(line):
                self.assertIn("(a wave called s is 's')", self.run_lines(line))
        np.testing.assert_array_equal(self.wave("s"), [1.0, 2.0, 3.0])
        self.assertIn("no wave named 't'", self.run_lines("KillWaves t"))
        self.assertEqual(self.run_lines("KillWaves/Z t, s"), "")
        self.assertEqual(self.printed("Print WaveExists('s')"), ["0"])
        self.assertIn("s is only defined in a wave assignment", self.run_lines("Print s"))
        # A variable of that name stays the variable where one can be meant.
        self.run_lines("Make/N=3 x1 = p, t = p", "Variable t = 5", "Rename t, late")
        self.assertEqual(self.printed("Print late, WaveExists('t')"), ["5  1"])

    def test_a_wave_called_q_that_reads_itself_is_set_point_by_point(self) -> None:
        # sum(q) reads the destination as sum(m2) does: every point sees the
        # points set before it, whatever the wave is called.
        self.run_lines("Make/D/N=(2,3) m2 = p + 10*q", "Make/D/N=(2,3) 'q' = p + 10*q")
        for name, read in (("m2", "m2"), ("'q'", "q"), ("'q'", "$\"q\"")):
            with self.subTest(read):
                self.run_lines(f"{name} = p + 10*q")
                lines = self.printed(
                    f"{name} = {name}[p][q-1] + sum({read})",
                    f"Print {name}[0][0], {name}[1][1], {name}[1][2]",
                )
                self.assertEqual(lines[-1], "63  684  3439")

    def test_note_on_a_data_folder_path_sets_the_folder_note(self) -> None:
        folder = self.experiment.create_folder("Sample A")
        self.run_lines(
            "Note root:'Sample A':, \"first\"",
            "Note root:'Sample A':, \"second\"",
        )
        self.assertEqual(folder.note, "first\nsecond")
        self.assertIn(None, self.changed)
        # ":" is the current data folder; /NOCR, /K as for waves.
        self.run_lines(
            "SetDataFolder root:'Sample A'",
            'Note/NOCR :, "!"',
            "SetDataFolder root:",
            'Note/K root:, "root note"',
        )
        self.assertEqual(folder.note, "first\nsecond!")
        self.assertEqual(self.experiment.root_folder().note, "root note")
        # A wave name still means the wave.
        self.run_lines('Note w, "wave note"')
        self.assertEqual(
            self.item("w").metadata["pyathina_user_note"]["text"],
            "wave note",
        )
        self.assertIn(
            "no data folder named 'Missing'",
            self.run_lines('Note root:Missing:, "x"'),
        )

    def test_operators_follow_igor(self) -> None:
        self.assertEqual(
            self.printed(
                "Print 1 + 2 * 3 ^ 2",
                "Print ((1 + 2) * 3) ^ 2",
                "Print 1 ? 2 : 3 ? 4 : 5",
                "Print 2==1>=0",
                "Print -2^2, 2^-1, 2^3^2",
                "Print !0, !5, 3 && 0, 0 || 2, 6 & 3, 6 | 3, 6 %^ 3, 1 << 3, ~0",
                "Print 1/0, -1/0, 0/0",
            ),
            ["19", "81", "4", "0", "-4  0.5  64", "1  0  0  1  2  7  5  8  -1", "inf  -inf  NaN"],
        )

    def test_wave_assignment_coordinates_and_subranges(self) -> None:
        self.run_lines("Make/N=5 wave0; SetScale/P x 0, .1, wave0; wave0 = x")
        np.testing.assert_allclose(self.igor("wave0"), [0, 0.1, 0.2, 0.3, 0.4])
        self.run_lines("Make/O/N=10 wave0; wave0[0,8;2] = 1; wave0[1,9;2] = -1")
        np.testing.assert_array_equal(self.igor("wave0"), [1, -1] * 5)
        self.run_lines("wave0[ ,4] = 13; wave0[5,*] = 27; wave0[ , ;2] = 18")
        np.testing.assert_array_equal(self.igor("wave0"), [18, 13, 18, 13, 18, 27, 18, 27, 18, 27])
        self.run_lines("wave0 = 0; wave0(2,4) = 1")
        np.testing.assert_array_equal(self.igor("wave0"), [0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        # Rows are x (p), columns y (q), layers z (r), with the scaling of
        # the destination.
        self.assertEqual(self.run_lines("w = x + 100*y + 1000*z"), "")
        zz, yy, xx = np.meshgrid([700.0, 701.0], [0.0, 0.5, 1.0], [10.0, 11, 12, 13], indexing="ij")
        np.testing.assert_array_equal(self.wave("w"), xx + 100 * yy + 1000 * zz)
        self.run_lines("Make/N=(5,4,3) wave3D = p + 10*q + 100*r")
        self.assertEqual(self.printed("Print wave3D[0][1][2]"), ["210"])
        self.run_lines(
            'SetScale/I x, 0, 1, "", wave3D; SetScale/I y, -1, 1, "", wave3D; SetScale/I z, 10, 20, "", wave3D'
        )
        self.assertEqual(self.printed("Print wave3D(0.5)[2](15)"), ["122"])
        self.run_lines("wave3D[2][][1,2] = 3")
        values = self.igor("wave3D")
        self.assertTrue(np.all(values[2, :, 1:] == 3))
        self.assertEqual(values[2, 0, 0], 2)
        # x y z p q r only exist in wave assignments; x and p can be variables.
        self.assertIn("only defined in a wave assignment", self.run_lines("Print q"))
        self.assertIn("use another name", self.run_lines("y = 5"))
        self.assertEqual(self.printed("x = 5; Print x"), ["5"])

    def test_waves_on_the_right_side_use_the_destination_points(self) -> None:
        self.run_lines("Make/O/N=5 big = 0; Make/O/N=3 small = p + 1; big = small")
        np.testing.assert_array_equal(self.igor("big"), [1, 2, 3, 3, 3])
        self.assertIn("index out of range for wave 'small'", self.run_lines("big = small"))
        # A destination that reads its own earlier points sees the new
        # values, as in Igor's own loop (running sum).
        self.run_lines("Make/O/N=6 cs = 1; cs[1,] += cs[p-1]")
        np.testing.assert_array_equal(self.igor("cs"), [1, 2, 3, 4, 5, 6])
        # A layer of a stack from a 2D wave, and back.
        self.run_lines("Make/O/N=(4,3,2) vol = 0; Make/O/N=(4,3) plane = p + 10*q; vol[][][1] = plane[p][q]")
        np.testing.assert_array_equal(self.igor("vol")[:, :, 1], self.igor("plane"))
        self.run_lines("plane = vol[p][q][0]")
        np.testing.assert_array_equal(self.igor("plane"), 0)
        # 'name' is a wave; x is still the coordinate.
        self.run_lines("w = 'x' + x")
        np.testing.assert_array_equal(self.wave("w")[0, 0], [110, 111, 112, 113])
        self.run_lines("w = x > 11 ? 'x' : (x > 10 ? 2^3 : NaN)")
        np.testing.assert_array_equal(self.wave("w")[0, 0], [np.nan, 8, 100, 100])

    def test_a_destination_that_reads_itself_is_set_in_igors_order(self) -> None:
        # Only w[p-1] was seen: along columns, layers and chunks a running sum
        # added the neighbour's old value, 1 2 2 2.
        self.run_lines("Make/D/N=(2,4) img = p + 1; img[][1,] += img[p][q-1]")
        np.testing.assert_array_equal(self.igor("img"), [[1, 2, 3, 4], [2, 4, 6, 8]])
        self.run_lines("Make/D/N=(2,3,4) st = 1; st[][][1,] += st[p][q][r-1]")
        np.testing.assert_array_equal(self.igor("st"), np.broadcast_to([1, 2, 3, 4], (2, 3, 4)))
        self.run_lines("Make/D/N=(2,1,2,3) ts = 1; ts[][][][1,] += ts[p](y)[r][s-1]")
        self.assertEqual(self.printed("Print ts[1][0][1][0], ts[1][0][1][1], ts[1][0][1][2]"), ["1  2  3"])
        # Igor's manual on wave1 -= wave1(5): the point read is altered during
        # the assignment. Layer 0 becomes 1 before the others are divided.
        self.run_lines("Make/O/D/N=(2,2,3) st = r + 2; st = st[p][q][r]/st[p][q][0]")
        np.testing.assert_array_equal(self.igor("st")[1, 1], [1, 3, 4])
        # An index left out reads column 0.
        self.run_lines("Make/O/D/N=(2,3) img = 1; img = img[p] + 1")
        np.testing.assert_array_equal(self.igor("img")[1], [2, 3, 3])
        # The destination is found in its own data folder, as the right side.
        self.run_lines("NewDataFolder sub; Make/D/N=4 root:sub:far = 1; root:sub:far[1,] += far[p-1]")
        self.assertEqual(self.printed("Print root:sub:far[3]"), ["4"])
        # Its own point, and a number made of all of it, need no order.
        self.run_lines("Make/D/N=4 own = p + 1; own = own[p] / own.mean()")
        np.testing.assert_array_equal(self.igor("own"), [0.4, 0.8, 1.2, 1.6])

    def test_a_point_set_before_it_is_read_is_named(self) -> None:
        # stack = stack[p][q][r]/stack[p][q][0] does not normalise a stack,
        # as in Igor: the console says so, and how to do it.
        self.run_lines("Make/O/D/N=(2,2,3) st = r + 2; Make/O/D/N=6 w = p + 2; Variable k0 = 1")
        for command in (
            "st = st[p][q][r]/st[p][q][0]", "st /= st[p][q][0]", "st = st[p][q][r] - st[p][q]",
            "w = w/w[0]", "w = w/w(0)", "w = w/w[k0]", "w = w/w[numpnts(w)-2]",
        ):
            with self.subTest(command=command):
                output = self.run_lines(command)
                self.assertIn("this command sets first", output)
                name = command.split(" ")[0]
                self.assertIn(f"Duplicate {name}, old", output)
        for command in (
            # The others are divided before or without the point being set.
            "st[][][1,] = st[p][q][r]/st[p][q][0]", "st = st[p][q][r]/st[p][q][2]", "w = w/w[5]",
            # Running sums, its own point, and numbers made of all of it.
            "st[][][1,] += st[p][q][r-1]", "w[1,] += w[p-1]", "st = st[p][q][r]*2", "w = w/WaveMax(w)",
        ):
            with self.subTest(command=command):
                self.assertEqual(self.run_lines(command), "")
        # Once per command, and not by the Test button of Compose expression.
        with redirect_stdout(StringIO()) as output:
            self.console.igor.preview_assignment("w = w/w[0]")
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(self.run_lines("w = p + 1"), "")

    def test_large_waves_are_set_in_igors_order_or_refused(self) -> None:
        # Above the limit the old values were read without a word.
        self.run_lines(
            "Make/D/N=(10,20) img = 1; Make/D/N=100 line = 1",
            "Make/D/N=(5,9,4) st = p + 10*q^2 + 100*r; Make/D/N=9 gain = q + 1; gain = p + 1",
        )
        values = self.igor("st").copy()
        for r in range(1, 4):
            for q in range(9):
                for p in range(1, 5):
                    values[p, q, r] = values[p - 1, q, r - 1] / 2 + (q + 1) * values[p, q, r]
        with mock.patch.object(igor_runtime, "SEQUENTIAL_LIMIT", 50):
            output = self.run_lines(
                "img[1,][] += img[p-1][q]", "st[1,][][1,] = st[p-1][q][r-1]/2 + gain[q]*st[p][q][r]"
            )
            self.assertEqual(output, "")
            np.testing.assert_array_equal(self.igor("img"), np.outer(np.arange(1, 11), np.ones(20)))
            np.testing.assert_array_equal(self.igor("st"), values)
            # Too many steps, and a sum that changes with every point set.
            for command, wave in (("line[1,] += line[p-1]", "line"), ("img[1,][] = img[p-1][q]/sum(img)", "img")):
                with self.subTest(command=command):
                    before = self.igor(wave).copy()
                    self.assertIn("steps are too many", self.run_lines(command))
                    np.testing.assert_array_equal(self.igor(wave), before)

    def test_indexing_interpolates_in_1d_and_picks_nearest_in_2d(self) -> None:
        self.run_lines("Make/O/N=5 cal = p*p; Make/O xd = {0.5, 2.5}; Duplicate/O xd, yd; yd = cal(xd)")
        np.testing.assert_array_equal(self.igor("yd"), [0.5, 6.5])
        self.assertEqual(self.printed("Print cal[1.5], cal(1.5)"), ["2.5  2.5"])
        self.run_lines("Make/O/N=(3,3) m = p + 10*q")
        self.assertEqual(self.printed("Print m[1.4][1.6], Interp2D(m, 0.5, 0.5)"), ["21  5.5"])

    def test_destination_keeps_its_number_type(self) -> None:
        item = self.experiment.add_stack(
            ImageStack(np.full((1, 3, 3), 10, dtype=np.uint16), name="counts")
        )
        self.run_lines("counts = counts / 4", "counts[0][0] = -5")
        stored = self.experiment.get(item.item_id).stack.data
        self.assertEqual(stored.dtype, np.uint16)
        self.assertEqual(stored[0, 0, 1], 3)  # 2.5 rounds away from zero
        self.assertEqual(stored[0, 0, 0], 0)  # unsigned: clipped
        self.run_lines("Make/O/W/N=4 iw = p * 1.6")
        np.testing.assert_array_equal(self.igor("iw"), [0, 2, 3, 5])
        self.assertEqual(self.printed("Print WaveType(iw)"), ["16"])

    def test_expressions_are_worked_out_in_double_precision(self) -> None:
        # As Igor does, whatever the number types of the waves: in 8 bits
        # 200 + 250 was 194 and 200*250 was 80.
        self.run_lines("Make/B/U a8 = {200, 3}; Make/B/U b8 = {250, 2}; Make/D/N=2 d")
        for expression, values in (
            ("a8 + b8", [450, 5]),
            ("a8[p] - b8[p]", [-50, 1]),
            ("a8 * b8", [50000, 6]),
            ("-a8", [-200, -3]),
            ("(a8 - b8)/(a8 + b8)", [-50 / 450, 1 / 5]),
            ("atan2(a8, b8)", [math.atan2(200, 250), math.atan2(3, 2)]),
        ):
            with self.subTest(expression=expression):
                self.run_lines(f"d = {expression}; MatrixOp/O m = {expression.replace('[p]', '')}")
                np.testing.assert_array_equal(self.igor("d"), values)
                np.testing.assert_array_equal(self.igor("m"), values)
        # Single precision went over 3.4e38 and under 1e-45 on the way.
        self.run_lines("Make/N=2 f = p + 1; d = f*1e30*1e30/1e58")
        np.testing.assert_allclose(self.igor("d"), [100, 200], rtol=1e-12)
        # p q r s too: mod(q, 0) is NaN, and was 0 with whole numbers.
        self.run_lines("Make/N=(1,3,2) rest = mod(q, r)")
        np.testing.assert_array_equal(self.igor("rest")[0], [[np.nan, 0], [np.nan, 0], [np.nan, 0]])

    def test_a_new_wave_is_single_where_all_its_waves_are(self) -> None:
        # So that imported images do not double in size.
        self.run_lines("Make/N=3 f = p + 1; Make/D/N=3 d = p; Make/W/N=3 i = p; Make/C/N=3 c = cmplx(p, 1)")
        for expression, dtype in (
            ("f / 3", np.float32),
            ("sin(f)", np.float32),
            ("c * f", np.complex64),
            ("f + d", np.float64),
            ("f + i", np.float64),
            ("i * 2", np.float64),
            ("i", np.int16),  # a copy
            # Too small for single precision, where all became 0.
            ("f * 9.274e-24 * 9.274e-24", np.float64),
        ):
            with self.subTest(expression=expression):
                self.run_lines(f"new = {expression}")
                made = self.igor("new").dtype
                self.run_lines("KillWaves new")
                self.assertEqual(made, dtype)
        self.run_lines("moments = f * 9.274e-24 * 9.274e-24")
        np.testing.assert_allclose(self.igor("moments"), 9.274e-24**2 * np.arange(1, 4), rtol=1e-12)

    def test_lists_and_index_waves(self) -> None:
        self.run_lines("Make/O/N=5 l0 = NaN; l0 = {0, 1, 2}")
        np.testing.assert_array_equal(self.igor("l0"), [0, 1, 2])
        self.run_lines("l0[5] = {5, 6, 7}")
        self.assertEqual(self.igor("l0").size, 8)
        self.run_lines("Make/O/N=5 l1 = NaN; l1[][1] = {10,11,12,13,14}")
        self.assertEqual(self.igor("l1").shape, (5, 2))
        self.run_lines("Make/O/N=(4,3) w2 = NaN; w2 = {{0,1,2}, {10,11,12}}")
        np.testing.assert_array_equal(self.igor("w2"), [[0, 10], [1, 11], [2, 12]])
        self.run_lines(
            "Make/O/N=10 destWave = 0; Make/O indexWave = {2,5,8}; destWave[indexWave] = p",
        )
        np.testing.assert_array_equal(self.igor("destWave"), [0, 0, 2, 0, 0, 5, 0, 0, 8, 0])
        self.run_lines("Make/O valueWave = {777,776,775}; destWave[indexWave] = {valueWave}")
        self.assertEqual(list(self.igor("destWave")[[2, 5, 8]]), [777, 776, 775])

    def test_a_make_that_fails_changes_nothing(self) -> None:
        # The wave was made, or overwritten with zeros, before its values were
        # worked out: a typo left zeros.
        self.run_lines("Make/N=3 kept = p + 5")
        before = self.item("kept")
        for command, message in (
            ("Make/O/N=3 kept = sine(x)", "unknown function 'sine'"),
            ("Make/O/N=4 kept = 1, fresh = kept + nosuch", "unknown name or symbol 'nosuch'"),
            ("Make/O/N=2 fresh = 1, kept = 2 oops", "unexpected 'oops'"),
            ("Make/O/N=2 fresh = 1, fresh2 = 'nosuch'[p]", "no wave named 'nosuch'"),
            ("Make/N=2 fresh = 1, kept = 2", "already exists"),
        ):
            with self.subTest(command=command):
                self.assertIn(message, self.run_lines(command))
                np.testing.assert_array_equal(self.igor("kept"), [5, 6, 7])
                self.assertIs(self.item("kept"), before)
                self.assertFalse({"fresh", "fresh2"} & {item.name for item in self.experiment.items()})
        self.run_lines("Undo")  # the first Make: no step was kept for the others
        self.assertNotIn("kept", [item.name for item in self.experiment.items()])

    def test_the_waves_of_a_make_can_use_each_other(self) -> None:
        self.run_lines("Make/N=7 fib = p < 2 ? 1 : fib[p-1] + fib[p-2], double = fib*2, 'a b' = 3, c = a_b + p")
        np.testing.assert_array_equal(self.igor("fib"), [1, 1, 2, 3, 5, 8, 13])
        np.testing.assert_array_equal(self.igor("double"), [2, 2, 4, 6, 10, 16, 26])
        np.testing.assert_array_equal(self.igor("c"), np.arange(3, 10))
        # An overwritten wave counts as new: zeros, then its new values.
        self.run_lines("Make/O/N=3 before = fib, fib = fib[p] + 4, after = fib")
        np.testing.assert_array_equal(self.igor("before"), [1, 1, 2])
        np.testing.assert_array_equal(self.igor("after"), [4, 4, 4])

    def test_gauss_is_igors(self) -> None:
        # The examples of Igor's page: 0.999999 and 0.999137.
        self.run_lines("Make/N=100 eee = gauss(x,50,10); Make/N=(100,100) ddd = gauss(x,50,10,y,50,15)")
        self.assertEqual(
            self.printed("Print area(eee,-inf,inf)", "Print area(ddd,-inf,inf)"), ["0.999999", "0.999137"]
        )
        # 1/(w sqrt(2 pi)) at the center, for each dimension; 1 w away e^-1/2.
        peak = 1 / math.sqrt(2 * math.pi)
        self.assertEqual(
            self.printed("Print gauss(5,5,2), gauss(7,5,2), gauss(1,1,1,2,2,2,3,3,4), gauss(0,0,1,0,0,1,0,0,1,0,0,1)"),
            [f"{peak / 2:.6g}  {peak / 2 * math.exp(-0.5):.6g}  {peak**3 / 8:.6g}  {peak**4:.6g}"],
        )
        self.assertIn("a value, a center and a width", self.run_lines("Print gauss(1, 2, 3, 4)"))

    def test_make_duplicate_redimension_setscale(self) -> None:
        self.run_lines("Make/N=200 test; SetScale x 0, 2*PI, test; test = sin(x)")
        self.assertEqual(self.igor("test").dtype, np.float32)
        self.assertEqual(self.printed("Print numpnts(test), DimDelta(test, 0) * 100"), ["200  3.14159"])
        self.assertIn("already exists", self.run_lines("Make test"))
        self.run_lines("Make/O/N=(5,4,3) wave3A = p + 10*q + 100*r", "Duplicate/R=[1,2][2,*][] wave3A, wave3B")
        self.assertEqual(self.igor("wave3B").shape, (2, 2, 3))
        self.assertEqual(self.igor("wave3B")[0, 0, 0], 21)
        self.run_lines("Make/O/N=16 sixteen = p; Redimension/N=(8,2) sixteen")
        self.assertEqual(self.igor("sixteen")[0, 1], 8)
        self.run_lines("Redimension/D/N=4 sixteen")
        self.assertEqual(self.igor("sixteen").dtype, np.float64)
        self.run_lines('SetScale/P x 700, 0.5, "eV", sixteen', 'SetScale d 0, 0, "counts", sixteen')
        profile = self.item("sixteen").profile
        np.testing.assert_allclose(profile.coords[profile.dims[0]].values, [700, 700.5, 701, 701.5])
        self.assertEqual(self.printed("Print WaveUnits(sixteen, 0), WaveUnits(sixteen, -1)"), ["eV  counts"])

    def test_uneven_axes_keep_the_value_of_every_point_that_stays(self) -> None:
        # The energies of a scan with fine steps at the edge: without its last
        # layer it was said to be at 700, 702, 704, 706, 708.
        energies = [700.0, 702.0, 703.0, 703.5, 704.0, 706.0]
        for command, left in (
            ("DeletePoints/M=2 5, 1, scan", energies[:5]),
            ("DeletePoints/M=2 0, 2, scan", energies[2:]),
            ("DeletePoints/M=2 1, 4, scan", [700.0, 706.0]),
            ("ImageTransform/O/P=1 removeZplane scan", [700.0, *energies[2:]]),
            ("Redimension/N=(-1,-1,4) scan", energies[:4]),
            ("Redimension/N=(-1,-1,8) scan", [*energies, 708.0, 710.0]),
            ("InsertPoints/M=2 6, 1, scan", [*energies, 708.0]),
            ("InsertPoints/M=2 0, 2, scan", [696.0, 698.0, *energies]),
            ("InsertPoints/M=2 1, 1, scan", [700.0, 701.0, *energies[1:]]),  # into the gap
            ("CopyScales scan, other; Duplicate/O other, scan", energies),
            ("CopyScales/P scan, short; Duplicate/O short, scan", energies[:3]),
        ):
            with self.subTest(command=command):
                self.run_lines("Make/O/N=(2,3,6) scan = r, other; Make/O/N=(2,3,3) short")
                data = self.item("scan").stack.data_array
                self.item("scan").stack.data_array = data.assign_coords(z=("z", energies, {"units": "eV"}))
                self.assertEqual(self.run_lines(command), "")
                z = self.item("scan").stack.data_array.coords["z"]
                np.testing.assert_array_equal(z.values, left)
                self.assertEqual(z.attrs["units"], "eV")
        # Even axes keep their start and step, as in Igor.
        self.run_lines('Make/O/N=6 even = p; SetScale/P x 700, 2, "eV", even; DeletePoints 0, 2, even; InsertPoints 1, 1, even')
        profile = self.item("even").profile
        np.testing.assert_array_equal(profile.coords[profile.dims[0]].values, [700, 702, 704, 706, 708])

    def test_images_joined_as_layers_keep_their_energies(self) -> None:
        # Images at 700, 705 and 712 eV became layers at 700, 701 and 702 eV.
        self.run_lines("Make/N=(3,2) e0 = 0, e1 = 1, e2 = 2, e3 = 3, e4 = 4, plain = 5")
        for name, energy, units in (("e0", 700, "eV"), ("e1", 705, "eV"), ("e2", 712, "eV"), ("e3", 3, "index"), ("e4", 7, "index")):
            stack = self.item(name).stack
            stack.data_array = stack.data_array.assign_coords(z=("z", [float(energy)], {"units": units}))

        def layers(command):
            self.run_lines(command)
            z = self.item("joined").stack.data_array.coords["z"]
            return z.values.tolist(), z.attrs.get("units", "")

        self.assertEqual(layers("Concatenate/O {e2, e0, e1}, joined"), ([712, 700, 705], "eV"))
        self.assertEqual(layers("Concatenate/O/NP=2 {e0, e1}, joined"), ([700, 705], "eV"))
        self.assertEqual(layers("Concatenate {e2}, joined"), ([700, 705, 712], "eV"))  # added to a stack
        # Without energies they are numbered, as in Igor.
        self.assertEqual(layers("Concatenate/O {plain, plain}, joined"), ([0, 1], ""))
        self.assertEqual(layers("Concatenate/O {e3, e4}, joined"), ([0, 1], "index"))
        self.assertEqual(layers("Concatenate/O {e0, e3}, joined"), ([0, 1], ""))
        # Stacks too: the second one went on with the step of the first.
        self.run_lines('Make/N=(3,2,2) two = r; SetScale/P z 700, 5, "eV", two; Make/N=(3,2,3) fine = r')
        self.run_lines('SetScale/P z 710, 1, "eV", fine; Make/N=(3,2,2) bare = r')
        self.assertEqual(layers("Concatenate/O/NP=2 {two, fine}, joined"), ([700, 705, 710, 711, 712], "eV"))
        self.assertEqual(layers("Concatenate/O/NP=2 {fine, two}, joined"), ([710, 711, 712, 700, 705], "eV"))
        self.assertEqual(layers("Concatenate/O/NP {two, two}, joined"), ([700, 705, 700, 705], "eV"))
        # Without energies of its own it goes on with the step, as in Igor.
        self.assertEqual(layers("Concatenate/O/NP=2 {two, bare}, joined"), ([700, 705, 710, 715], "eV"))
        self.assertEqual(layers("Concatenate/O/NP {bare, bare}, joined"), ([0, 1, 2, 3], ""))
        self.assertEqual(layers("Concatenate/O {two, plain}, joined"), ([700, 705, 710], "eV"))

    def test_small_uneven_steps_are_uneven(self) -> None:
        # Delays in seconds: steps below 1e-12 counted as even.
        delays = np.array([0, 1e-13, 2e-13, 5e-13, 1e-12, 2e-12])
        self.session.add(xr.DataArray(np.arange(6.0), dims=("x",), coords={"x": delays}), name="scan")
        self.assertEqual(self.printed("Print scan(5e-13), scan(1.5e-12), x2pnt(scan, 1e-12)"), ["3  4.5  4"])
        self.run_lines("scan(5e-13) = 99; Duplicate scan, at; at = x")
        np.testing.assert_array_equal(self.igor("scan"), [0, 1, 2, 99, 4, 5])
        np.testing.assert_array_equal(self.igor("at"), delays)

    def test_strings_variables_and_dollar(self) -> None:
        self.assertEqual(
            self.printed(
                'String s1 = "hello there"; Print s1[0,4], s1[0], s1[10]',
                's1[0,4] = "hi"; Print s1',
                'Variable v1=1.1, v2=2*v1; Print v1, v2',
                'String wn = "wave9"; Make/O/N=4 $wn = p; Print $wn[2]',
                '$wn[1,2] = 9; Print wave9[1], ($wn)[3]',
                'Print "a" + num2str(Pi) + U+2022',
            ),
            ["hello  h  e", "hi there", "1.1  2.2", "2", "9  3", "a3.1416•"],
        )
        self.assertIn("cannot combine a string and a number", self.run_lines('Print "a" + 1'))

    def test_print_and_printf_formats(self) -> None:
        output = self.run_lines(
            'printf "The answer is: %+015.4f\\r", 1e6*PI',
            'printf "%d %d %x %b %5.2f %s\\r", 15.5, 16.5, 255, 5, pi, "text"',
            "Print/D pi",
            "Make/O/N=(2,2) mat = p + 2*q; Print mat",
        )
        self.assertEqual(
            output.splitlines(),
            [
                "The answer is: +003141592.6536",
                "16 17 ff 101  3.14 text",
                "  3.14159265358979",
                "  mat[0][0]= {0,1}",
                "  mat[0][1]= {2,3}",
            ],
        )

    def test_functions(self) -> None:
        self.assertEqual(
            self.printed(
                "Print log(100), ln(e), alog(2), round(2.5), round(-2.5), mod(-5,3), sign(0), trunc(-1.7)",
                "Print limit(5, 0, 3), min(3, 1, 2), max(NaN, 1), numtype(NaN), numtype(-inf), sqrt(-1)",
                "Make/O/N=100 data; SetScale/I x 0,Pi,data; data=sin(x)",
                "Print sum(data,0,Pi), mean(data), area(data,0,Pi), area(data,Inf,-Inf), faverage(data)",
                "Print WaveMax(data), x2pnt(data, Pi/2), pnt2x(data, 99) > 3.14, leftx(data)",
                "Make/O/N=(5,3) mat = p + 10*q; Make/O/N=3 Sums; Sums = sum(mat, p*5, (p+1)*5-1); Print Sums",
                "Make/O bs = {1, 2, 3.3, 4.9}; Print BinarySearch(bs,3), BinarySearchInterp(bs,3)",
                "Print interp(2, {0,1,4}, {0,10,40})",
            )[:8],
            [
                "2  1  100  3  -3  -2  1  -1",
                "3  1  NaN  2  1  NaN",
                "63.0201  0.630201  1.99983  -1.99983  0.636566",
                "0.999874  50  1  0",
                "Sums[0]= {10,60,110}",
                "1  1.76923",
                "error: a {list} of values can only be assigned to a wave",
            ],
        )

    def test_string_and_list_functions(self) -> None:
        self.assertEqual(
            self.printed(
                'String str="This is a test isn\'t it?"; Print strsearch(str,"is",3), strsearch(str,"is",Inf,1), strsearch(str,"TEST",0,2)',
                'Print ReplaceString("A", "an Ack-Ack", "a", 1, 1), UpperStr("ab"), TrimString("  a  b ", 1), strlen("abc")',
                'Print StringFromList(1, "a;b;c;"), ItemsInList(";;"), AddListItem("z", "b,c,", ",", 1), RemoveFromList("b", "a;b;c;")',
                'Print WhichListItem("C", "x;c;C;"), StringByKey("B", "A:1;B:two"), NumberByKey("A", "A:1;B:two")',
                'Print CmpStr("abc", "ABC"), CmpStr("abc", "ABC", 1), StringMatch("abcxyz", "*XYZ"), SelectString(-3,"a","b","c")',
                'Print num2str(Pi), num2str(Pi, "%.3f"), num2istr(2.5), str2num(" 3.5abc"), str2num("x")',
            ),
            [
                "5  15  10",
                "an ack-Ack  AB  a b  3",
                "b  2  b,z,c,  a;c;",
                "2  two  1",
                "0  1  1  a",
                "3.1416  3.142  3  3.5  NaN",
            ],
        )

    def test_wave_exists_takes_a_name_and_gives_0_for_none(self) -> None:
        # Igor: 1 for a wave that exists, 0 for a null wave reference, the
        # way $"name" gives one for a name no wave has.
        self.assertEqual(
            self.printed(
                "Make/O/N=5 wv = p",
                'String nm = "wv"; Print WaveExists(wv), WaveExists($nm), WaveExists(root:w1), WaveExists((wv))',
                'Print WaveExists($"nothing"), WaveExists($""), WaveExists(nothing), WaveExists(nm)',
                'Rename wv, wv2; Print WaveExists(wv2), WaveExists($"wv")',
                'KillWaves wv2; Print WaveExists($"wv2")',
                "Make/O/N=2 flags = WaveExists(w1); Print flags",
            ),
            ["1  1  1  1", "0  0  0  0", "1  0", "0", "flags[0]= {1,1}"],
        )

    def test_dates_and_times_as_in_igor(self) -> None:
        # The examples of Igor's Secs2Date, Secs2Time and date2secs pages.
        self.assertEqual(
            self.printed(
                "Variable ides = date2secs(1993,3,15), tm = ides + 13*3600 + 7*60 + 29.25",
                'Print Secs2Date(ides,-2), Secs2Date(ides,-2,"/"), Secs2Date(ides,-2,"---"), Secs2Date(ides,-2,"")',
                "Print Secs2Date(ides,-1), Secs2Date(ides,0), Secs2Date(ides,1), Secs2Date(ides,2)",
                "Print Secs2Time(tm,0), Secs2Time(tm,1), Secs2Time(tm,2), Secs2Time(tm,3), Secs2Time(tm,3,2)",
                "Print Secs2Time(30*60*60+45*60+55,4), Secs2Time(30*60*60+45*60+55,5), Secs2Time(-61,5), Secs2Time(1.5,4,2)",
                "Print Secs2Time(0,0), Secs2Time(12*3600,1), Secs2Time(-1,3), Secs2Time(59.996,5,2)",
                "Print date2secs(1904,1,1), date2secs(0,1,1), date2secs(1993,13,1), Secs2Date(date2secs(2023,2,29),-2)",
                "Print strlen(Secs2Date(NaN,-2)), strlen(Secs2Time(Inf,3)), strlen(Secs2Date(-1e14,-1))",
                "Make/O/N=3 days = date2secs(1993, 1, p+1); Print Secs2Date(days[2], -2)",
            ),
            [
                "1993-03-15  1993/03/15  1993---03---15  19930315",
                "15/03/1993 (2)  3/15/93  Monday, March 15, 1993  Mon, Mar 15, 1993",
                "1:07 PM  1:07:29 PM  13:07  13:07:29  13:07:29.25",
                "30:45  30:45:55  -00:01:01  00:00",
                # Igor 9.05 gives 00:00:59.99: its fraction never rounds up
                # into the next second (athina gave 00:01:00.00).
                "12:00 AM  12:00:00 PM  23:59:59  00:00:59.99",
                "0  NaN  NaN  2023-03-01",
                "0  0  0",
                "1993-01-03",
            ],
        )

    def test_remove_ending_and_sort_list_as_in_igor(self) -> None:
        # Igor: RemoveEnding removes the last grapheme ("Ç" written as C and
        # a combining cedilla); SortList's option 8 sorts letters in
        # alphabetical order, case only breaking ties.
        self.assertEqual(
            self.printed(
                'Print RemoveEnding("AB" + "C\u0327"), RemoveEnding("123"), RemoveEnding("file.txt", ".TXT"), strlen(RemoveEnding(""))',
                'Print RemoveEnding("ab\U0001F44D\U0001F3FD"), RemoveEnding("x\U0001F468\u200d\U0001F467")',
                'Print SortList("Zx;abc;All;", ";", 8), SortList("Zx;abc;All;", ";", 0), SortList("w9;w10;w02;", ";", 16)',
                'Print SortList("b2;B10;A;a;", ";", 8), SortList("10;x;9;", ";", 2)',
                'Print SortList("w10²;w10;w9;", ";", 16)',  # "²": a digit, but no number
            ),
            [
                "AB  12  file  0",
                "ab  x",
                "abc;All;Zx;  All;Zx;abc;  w02;w9;w10;",
                "a;A;b2;B10;  9;10;x;",
                "w9;w10;w10²;",
            ],
        )

    def test_a_range_of_four_numbers_is_refused(self) -> None:
        # Decimal commas: the statistics of one point came back.
        self.run_lines("Make/O/N=10 line1 = p")
        self.assertIn("WaveStats: /R needs two numbers", self.run_lines("WaveStats/R=(0,5,2,5) line1"))
        self.assertIn("error: ", self.run_lines("WaveStats/R=[0,5,2,5] line1"))
        self.assertEqual(
            self.printed(*(f"WaveStats/Q/R={r} line1; Print V_npnts, V_avg" for r in ("(0.6,2.6)", "[1,3]", "[1,*]"))),
            ["3  2", "3  2", "9  5"],
        )

    def test_date_and_time_in_english_on_every_computer(self) -> None:
        # A quarter to four was "3:45:12 " in German, "3:45:12 em" in Swedish.
        before = locale.setlocale(locale.LC_TIME)
        self.addCleanup(locale.setlocale, locale.LC_TIME, before)
        for name in ("de_DE.UTF-8", "sv_SE.UTF-8", "German_Germany.1252", before):
            try:
                locale.setlocale(locale.LC_TIME, name)
            except locale.Error:  # not on this computer
                continue
            for moment, shown in (
                (datetime(2026, 12, 22, 15, 45, 12), ["Tue, Dec 22, 2026", "3:45:12 PM"]),
                (datetime(1993, 3, 14, 0, 5, 9), ["Sun, Mar 14, 1993", "12:05:09 AM"]),
                (datetime(2027, 5, 1, 12, 0, 0), ["Sat, May 1, 2027", "12:00:00 PM"]),
            ):
                with self.subTest(language=name, moment=moment), mock.patch("pyathina.igor_functions.datetime") as clock:
                    clock.now.return_value = moment
                    self.assertEqual(self.printed("Print date()", "Print time()"), shown)

    def test_regular_expressions_as_in_igor(self) -> None:
        # Igor's regular expressions are PCRE's: POSIX classes such as
        # [[:digit:]] (which Python's re reads as a set of characters),
        # \Q…\E and named groups; /E=(expr) takes a string expression.
        self.assertEqual(
            self.printed(
                'String expr="([[:alpha:]]+), ([[:alpha:]]+) ([[:digit:]]+), ([[:digit:]]+)"',
                "String dayOfWeek, monthName, dayNumStr, yearStr",
                'SplitString/E=(expr) "Mon, May 2, 2005", dayOfWeek, monthName, dayNumStr, yearStr',
                "Print V_flag, dayOfWeek, monthName, dayNumStr, yearStr, S_value",
                'SplitString/E=",.*," "stuff in front,second value,stuff at end"; Print S_value',
                'Print GrepString("abc12", "[[:digit:]]+"), GrepString("ABC", "[[:upper:]]{3}"), GrepString("abc", "^[[:^digit:]]+$"), GrepString("ab1", "^[[:^digit:]]+$")',
                'Print GrepString("a.b", "\\Qa.b\\E"), GrepString("axb", "\\Qa.b\\E"), GrepString("x]y", "[]]"), GrepString("AbC", "(?i)^[[:lower:]]+$"), GrepString("p1", "(?<first>p)(?<n>[[:digit:]])")',
                "SplitString/E=(expr) date(), dayOfWeek, monthName, dayNumStr, yearStr; Print V_flag, strlen(dayNumStr) == strlen(num2istr(str2num(dayNumStr)))",
            ),
            [
                "4  Mon  May  2  2005  Mon, May 2, 2005",
                ",second value,",
                "1  1  1  0",
                "1  0  1  1  1",
                "4  1",
            ],
        )

    def test_dates_and_times_beyond_python_years_as_igor(self) -> None:
        # Measured in Igor Pro 9.05. Secs2Date gave "" outside the years 1
        # to 9999 (Python's datetime); Igor's dates run from -32768 to 32767
        # (no year 0: -1 is 1 BC), and its fractions of a second never round
        # up into the next second.
        cases = {
            "Secs2Date(date2secs(12000,3,4),-2)": "12000-03-04",
            "Secs2Date(date2secs(12000,3,4),-1)": "04/03/12000 (7)",
            'Secs2Date(date2secs(12000,3,4),-2,"/")': "12000/03/04",
            "Secs2Date(date2secs(32767,12,31)+86399,-2)": "32767-12-31",
            "Secs2Date(date2secs(32767,12,31)+86400,-2)": "",
            "Secs2Date(date2secs(-500,3,4),-2)": "-500-03-04",
            "Secs2Date(date2secs(-500,3,4),-1)": "04/03/-500 (2)",
            "Secs2Date(date2secs(-5,3,4),-2)": "-005-03-04",
            "Secs2Date(date2secs(1,1,1)-86400,-2)": "-001-12-31",
            "Secs2Date(date2secs(-32768,1,1),-2)": "-32768-01-01",
            "Secs2Date(date2secs(-32768,1,1)-86400,-2)": "",
            "Secs2Date(date2secs(5,3,4),-2)": "0005-03-04",
            "Secs2Date(date2secs(5,3,4),-1)": "04/03/   5 (6)",
            "Secs2Date(date2secs(2026,12,7),-1)": "07/12/2026 (2)",
            "Secs2Date(1e14,-2)": "",
            "Secs2Time(58.996, 5, 2)": "00:00:58.99",
            "Secs2Time(0.96, 5, 1)": "00:00:00.9",
            "Secs2Time(2.25, 5, 1)": "00:00:02.2",
            "Secs2Time(2.35, 5, 1)": "00:00:02.4",
            "Secs2Time(3725.678, 5, 2)": "01:02:05.68",
            "Secs2Time(119.9996, 5, 3)": "00:01:59.999",
            "Secs2Time(3599.6, 4)": "00:59",
            "Secs2Time(86399.996, 3, 2)": "23:59:59.99",
            "Secs2Time(1.123456789, 5, 9)": "00:00:01.123456789",
            "Secs2Time(-0.4, 4)": "-00:00",
            "Secs2Time(-0.6, 5)": "-00:00:00",
            "Secs2Time(-1.996, 5, 2)": "-00:00:01.99",
            "Secs2Time(0, 5)": "00:00:00",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(self.printed(f'Print "[" + {expression} + "]"'), [f"[{expected}]"])
        self.assertEqual(
            self.printed(
                "Print date2secs(12000,3,4) - 318604492800, date2secs(-32768,1,1) + 1094110934400, "
                "date2secs(-32769,1,1)"
            ),
            ["0  0  NaN"],
        )

    def test_wavestats_places_and_ranges_as_igor(self) -> None:
        # Measured in Igor Pro 9.05: V_minloc and V_maxloc of a wave of two
        # or more dimensions are the X of the point in the wave taken as one
        # dimension (athina gave the X of its row); /RMD gives the block's
        # ranges (athina gave 0 to the end); the places of dimensions a wave
        # lacks are NaN (athina kept the last wave's or had none).
        places = "V_minloc, V_maxloc, V_minRowLoc, V_minColLoc, V_minLayerLoc, V_maxRowLoc, V_maxColLoc, V_maxLayerLoc, V_startRow, V_endRow"
        self.assertEqual(
            self.printed(
                "Make/O/N=(4,5) m2 = (p-1.3)^2+(q-2.2)^2; SetScale/P x 10, 2, m2; SetScale/P y 100, 5, m2",
                "Make/O/N=(4,5,3) w3s = p + 10*q + 100*r + (p*q*r)^1.5",
                "SetScale/P x 10, 2, w3s; SetScale/P y 100, 5, w3s; SetScale/P z 7, 3, w3s",
                f"WaveStats/Q w3s; Print {places}",
                f"WaveStats/Q m2; Print {places}",
                f"WaveStats/Q/P m2; Print {places}",
                f"WaveStats/Q/RMD=[1,2][1,3] m2; Print {places}",
                f"WaveStats/Q/P/RMD=[1,2][1,3] m2; Print {places}",
                f"WaveStats/Q/RMD=[1,2][1,3][0,1] w3s; Print {places}",
                f"WaveStats/Q/R=[3,9] m2; Print {places}",
                f"WaveStats/Q/P/R=[3,9] m2; Print {places}",
                "WaveStats/Q/RMD=[1,2][1,3][0,1] w3s; Print V_startCol, V_endCol, V_startLayer, V_endLayer, V_startChunk",
                "WaveStats/Q m2; Print V_startCol, V_endCol, V_startLayer, V_minChunkLoc",
                "WaveStats/Q/RMD=[][1,2] m2; Print V_startRow, V_endRow, V_startCol, V_endCol",
                "WaveStats/Q/RMD=[3,1] m2; Print V_startRow, V_endRow, V_npnts",
                "Make/O/N=7 v1s = (p-4.2)^2; SetScale/P x 50, 0.5, v1s",
                "WaveStats/Q v1s; Print V_minloc, V_maxloc, V_minRowLoc, V_minColLoc",
                "WaveStats/Q/P v1s; Print V_minloc, V_maxloc, V_minRowLoc",
                "WaveStats/Q/P/RMD=[1,5] v1s; Print V_minloc, V_maxloc, V_startRow, V_endRow",
                "WaveStats/Q/R=(12,16) m2; Print V_startRow, V_endRow, V_npnts, V_minloc",
            ),
            [
                "10  128  10  100  7  16  120  13  0  59",
                "28  16  12  110  NaN  16  100  NaN  0  19",
                "9  3  1  2  NaN  3  0  NaN  0  19",
                "28  22  12  110  NaN  14  105  NaN  1  2",
                "28  22  1  2  NaN  2  1  NaN  1  2",
                "20  78  12  105  7  14  115  10  1  2",
                "28  16  12  110  NaN  16  100  NaN  3  9",
                "9  3  1  2  NaN  3  0  NaN  3  9",
                "1  3  0  1  NaN",
                "NaN  NaN  NaN  NaN",
                "0  3  1  2",
                "1  3  15",
                "52  50  4  NaN",
                "4  0  4",
                "4  1  1  5",
                "1  3  3  12",
            ],
        )

    def test_wavestats_lower_moments_and_m_wavestats_as_igor(self) -> None:
        # /M=1 sets the higher moments to NaN (they kept the last wave's),
        # and M_WaveStats has Igor's 33 rows (24 before), measured in Igor
        # Pro 9.05.
        self.assertEqual(
            self.printed(
                "Make/O/N=10 ws = p^2; WaveStats/Q ws",
                "Make/O/N=5 wt = 3 + p*0.5; WaveStats/Q/M=1 wt",
                "Print V_npnts, V_avg, V_Sum, V_sdev, V_sem, V_rms, V_adev, V_skew, V_kurt, V_min, V_max, V_maxloc",
            ),
            ["5  4  20  NaN  NaN  NaN  NaN  NaN  NaN  3  5  4"],
        )
        nan = math.nan
        igor = {
            "WaveStats/Q/W ws": [
                10, 0, 0, 28.5, 28.304887681576599, 39.157374784323835, 23.199999999999999,
                0.57510423827474133, -1.2666161666410396, 0, 0, 9, 81, 0, nan, nan, nan, 9, nan,
                nan, nan, 0, 9, 285, 8.2520245614869658, 48.747975438513038, 8.9507913989024832,
                nan, nan, nan, nan, nan, nan,
            ],
            "WaveStats/Q/W/M=1 wt": [
                5, 0, 0, 4, nan, nan, nan, nan, nan, 0, 3, 4, 5, 0, nan, nan, nan, 4, nan, nan,
                nan, 0, 4, 20, nan, nan, nan, nan, nan, nan, nan, nan, nan,
            ],
            "Make/O/N=(4,5,3) w3 = p + 10*q + 100*r + (p*q*r)^1.5; WaveStats/Q/W/RMD=[1,2][1,3][0,1] w3": [
                12, 0, 0, 74.379163106282547, 56.262626961688767, 91.836554982036532,
                52.879163106282554, 0.035556640398110927, -2.0363424716329721, 5, 11, 34,
                146.69694519042969, 1, 1, 0, nan, 2, 3, 1, nan, 1, 2, 892.54995727539062,
                38.631674760400898, 110.1266514521642, 16.241621410823253, 1, 3, 0, 1, nan, nan,
            ],
            "WaveStats/Q/W/R=[2,7] ws": [
                6, 0, 0, 23.166666666666668, 17.057745063948712, 27.913557040740375,
                13.499999999999998, 0.30583396877199598, -1.7196540680607557, 2, 4, 7, 49, 2,
                nan, nan, nan, 7, nan, nan, nan, 2, 7, 139, 5.2656610602990881,
                41.067672273034248, 6.9637952615254601, nan, nan, nan, nan, nan, nan,
            ],
            "WaveStats/Q/W/ALPH=0.1 ws": [
                10, 0, 0, 28.5, 28.304887681576599, 39.157374784323835, 23.199999999999999,
                0.57510423827474133, -1.2666161666410396, 0, 0, 9, 81, 0, nan, nan, nan, 9, nan,
                nan, nan, 0, 9, 285, 12.092221489006601, 44.907778510993396, 8.9507913989024832,
                nan, nan, nan, nan, nan, nan,
            ],
            "Make/O wn = {1, NaN, 3, Inf, 5, -2}; WaveStats/Q/W wn": [
                4, 1, 1, 1.75, 2.9860788111948193, 3.1224989991991992, 2.25,
                -0.15844553042194542, -2.0187079657612017, 5, -2, 4, 5, 5, nan, nan, nan, 4,
                nan, nan, nan, 0, 5, 7, -3.0015177399864585, 6.5015177399864585,
                1.4930394055974097, nan, nan, nan, nan, nan, nan,
            ],
            "Make/O/N=1 w1p = 4; WaveStats/Q/W w1p": [
                1, 0, 0, 4, nan, 4, 0, nan, nan, 0, 4, 0, 4, 0, nan, nan, nan, 0, nan, nan, nan,
                0, 0, 4, nan, nan, nan, nan, nan, nan, nan, nan, nan,
            ],
        }
        for line, expected in igor.items():
            with self.subTest(line=line):
                self.run_lines(line)
                found = self.wave("M_WaveStats")
                self.assertEqual(found.shape, (33,))
                np.testing.assert_allclose(found[:24], expected[:24], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(found[26:], expected[26:], rtol=1e-12, atol=1e-12)
                # meanL1 and meanL2 (rows 24 and 25) lie around the mean;
                # Igor takes their t quantile from a series for ten or more
                # points (up to 6e-6 short of the exact one, which athina
                # takes).
                np.testing.assert_allclose(
                    (found[24] + found[25]) / 2, (expected[24] + expected[25]) / 2, rtol=1e-12
                )
                np.testing.assert_allclose(
                    found[25] - found[24], expected[25] - expected[24], rtol=1e-5
                )
        # The exact interval, from the definition.
        from scipy.stats import t as student_t

        self.run_lines("WaveStats/Q/W ws")
        values = np.arange(10.0) ** 2
        reach = student_t.ppf(0.975, 9) * np.std(values, ddof=1) / np.sqrt(10)
        np.testing.assert_allclose(
            self.wave("M_WaveStats")[24:26], [28.5 - reach, 28.5 + reach], rtol=1e-14
        )

    def test_imagetransform_and_ranges_name_their_wave(self) -> None:
        self.assertEqual(
            self.printed("Make/O/N=5 v1 = p", "ImageTransform getPlane v1"),
            ["error: ImageTransform getPlane: 'v1' is 1D; ImageTransform takes images (2D, 3D or 4D waves)"],
        )
        # athina refuses a NaN point, where Igor quietly takes the last point
        # (or the first, in WaveStats/R); the error named 'wave'.
        self.assertEqual(
            self.printed("Make/O/N=5 v2 = p", "Duplicate/R=[NaN,2] v2, v3"),
            ["error: index out of range for wave 'v2' (point NaN, 5 points)"],
        )

    def test_stats_place_min_and_max_where_their_values_are(self) -> None:
        # V_min and V_max leave out NaN and INF; their places pointed at
        # the -INF and +INF of the wave.
        self.assertEqual(
            self.printed(
                "Make/O ws = {1, 4, NaN, 2, 8, Inf, 3, -Inf, 5}; SetScale/P x 10, 2, ws",
                "WaveStats/Q ws; Print V_npnts, V_numINFs, V_min, V_minloc, V_minRowLoc, V_max, V_maxloc, V_maxRowLoc",
                "WaveStats/Q/R=[5, 7] ws; Print V_npnts, V_min, V_minRowLoc, V_max, V_maxRowLoc",
                "Make/O/N=(2,2) m2 = {{Inf, 3}, {-1, NaN}}; WaveStats/Q m2",
                "Print V_min, V_minRowLoc, V_minColLoc, V_max, V_maxRowLoc, V_maxColLoc",
                "m2 = Inf; WaveStats/Q m2; Print V_min, V_minloc, V_minRowLoc, V_minColLoc",
                "Make/O/N=(3,2) im = p + 10*q; im[0][0] = -Inf; im[2][1] = Inf; im[1][0] = NaN; ImageStats im",
                "Print V_min, V_minRowLoc, V_minColLoc, V_max, V_maxRowLoc, V_maxColLoc",
            ),
            [
                "6  2  1  10  0  8  18  4",
                "1  3  6  3  6",
                "-1  0  1  3  1  0",
                "NaN  NaN  NaN  NaN",
                "2  2  0  11  1  1",
            ],
        )

    def test_level_and_peak_searches_as_in_igor(self) -> None:
        self.assertEqual(
            self.printed(
                # The reference's example: a crossing across NaNs is
                # interpolated between the finite values on either side.
                "Make/O wave0 = {0, 1, NaN, NaN, 4, 5}; FindLevel/Q wave0, 2.5; Print V_flag, V_LevelX",
                # /R searches in the order given; /R=[a] runs to the end.
                "Make/O zz = {0, 2, 0, 2, 0}; FindLevel/Q/P/R=[4,0] zz, 1; Print V_LevelX, V_rising",
                "FindLevel/Q/P/R=[2] zz, 1; Print V_LevelX, V_rising",
                "SetScale/P x 10, 2, zz; FindLevels/Q/R=(18,10) zz, 1; Print W_FindLevels",
                # /M: the next search starts minWidthX beyond a crossing.
                "FindLevels/Q/M=3/R=(18,10) zz, 1; Print W_FindLevels",
                # /B averages; an even box is the next odd one, and the
                # first and last (box-1)/2 points have no average.
                "Make/O ramp = {0, 0, 0, 3, 3, 3}; FindLevel/Q/P ramp, 0.5; Print V_LevelX",
                "FindLevel/Q/P/B=3 ramp, 0.5; Print V_LevelX",
                "FindLevel/Q/P/B=2 ramp, 0.5; Print V_LevelX",
                "FindLevel/Q/P/B=5 ramp, 0.5; Print V_flag",
                # /T: halfway to the last crossing within dx.
                "Make/O nz = {0, 0.4, 0.6, 0.4, 0.6, 1, 1, 0.6, 0.4, 0.6, 0.4, 0}",
                "FindLevel/Q/P/T=3 nz, 0.5; Print V_LevelX",
                "FindLevels/Q/P/M=4/T=3 nz, 0.5; Print W_FindLevels",
            ),
            [
                "0  2.5",
                "3.5  0",
                "2.5  1",
                "W_FindLevels[0]= {17,15,13,11}",
                "W_FindLevels[0]= {17,13}",
                "2.16667",
                "1.5",
                "1.5",
                "1",
                "2.5",
                "W_FindLevels[0]= {2.5,8.5}",
            ],
        )
        # Without /Q a search that finds nothing stops with an error.
        self.assertIn("FindLevel: level not found", self.run_lines("FindLevel zz, 10"))
        self.assertIn("FindLevels: no level crossings found", self.run_lines("FindLevels zz, 10"))
        self.assertEqual(
            self.printed(
                # The first peak from the start of the search, not the
                # highest; edges where the second derivative crosses zero.
                "Make/O pk = {0, 1, 3, 1, 0, 2, 5, 2, 0}",
                "FindPeak/Q/P pk; Print V_PeakLoc, V_PeakVal, V_LeadingEdgeLoc, V_TrailingEdgeLoc, V_PeakWidth",
                # Backwards the leading edge is the one nearer the start.
                "FindPeak/Q/P/R=[8,0] pk; Print V_PeakLoc, V_PeakVal, V_LeadingEdgeLoc, V_TrailingEdgeLoc",
                "FindPeak/Q/P/N pk; Print V_PeakLoc, V_PeakVal",
                # /M: two successive values above minLevel, one with /I.
                "FindPeak/Q/P/M=1.5 pk; Print V_PeakLoc",
                "FindPeak/Q/P/M=4 pk; Print V_flag",
                "FindPeak/Q/P/M=4/I pk; Print V_flag, V_PeakLoc",
                # V_PeakVal: the greater unsmoothed value beside the centre.
                "Make/O e3 = {5, 4, 3, 4, 6, 2}; FindPeak/Q/P e3; Print V_PeakVal",
            ),
            ["2  3  1.2  2.8  1.6", "6  5  6.85714  5.14286", "3.83333  0", "6", "1", "0  6", "6"],
        )
        self.assertEqual(
            self.printed(
                # Data binning (/B=1, also without /B and /A) counts the
                # maximum; bins set by hand are open at the top.
                "Make/O hd = {1, 2, 2, 3, 3, 3, 9}; Make/O/N=4 h1; Histogram/B=1 hd, h1; Print h1",
                "Make/O/N=4 h2; SetScale/P x 0, 1, h2; Histogram hd, h2; Print h2",
                "Print leftx(h2), deltax(h2)",
                "Make/O/N=1 h3; Histogram/B={1, 2, 4} hd, h3; Print h3",
            ),
            ["h1[0]= {3,3,0,1}", "h2[0]= {3,3,0,1}", "1  2", "h3[0]= {3,3,0,0}"],
        )

    def test_sizes_that_cannot_fit_and_infinite_counts_are_refused(self) -> None:
        # A slip such as Make/N=1e10 or Smooth/B 1e9 made the console
        # allocate it (the system stopped athina, losing unsaved work); an
        # infinite count stopped with a Python traceback.
        for line in (
            "Make/O/N=1e15 big",
            "Make/O/N=(1e8,1e8) big",
            "Make/O/N=10 w10 = p; Redimension/N=1e15 w10",
            "InsertPoints 0, 1e15, w10",
            "InsertPoints 0, inf, w10",
            "Histogram/B={0, 1, 1e15} w10",
        ):
            with self.subTest(line=line):
                self.assertIn("does not fit in memory", self.run_lines(line))
        self.assertEqual(self.printed('Print exists("big"), numpnts(w10)'), ["0  10"])
        for line, message in (
            ("Smooth 1e9, w10", "Smooth: num is from 1 to 32767"),
            ("Smooth/B 1e9, w10", "Smooth: num is from 1 to 32767"),
            ("Smooth/M=0 40000, w10", "Smooth: num is from 1 to 32767"),
            ("Smooth/B=1e6 3, w10", "Smooth: /B=passes is from 1 to 32767"),
            ("FindPeak/B=1e12 w10", "/B=box is a number of points from 1 to 32767"),
            ("FindLevel/B=1e9 w10, 3", "/B=box is a number of points from 1 to 32767"),
            ("Rotate inf, w10", "Rotate: the number of points must be a number, not inf"),
            ("Make/O/N=(inf) big", "Make: a size must be a number, not inf"),
            ("Redimension/N=(nan) w10", "Redimension: a size must be a number, not NaN"),
            ("InsertPoints nan, 1, w10", "InsertPoints: the point and the number of points must be numbers"),
            ("DeletePoints 0, nan, w10", "DeletePoints: the point and the number of points must be numbers"),
            ("Make/O/N=(4,4) sq = p; MatrixFilter/N=(nan) avg sq", "MatrixFilter: /N must be a number, not NaN"),
            ("ImageTransform/P=(nan) getPlane sq", "ImageTransform: /P must be a number, not NaN"),
            ("SetScale/P x nan, 1, w10", "SetScale: the scale needs two numbers, not NaN and 1"),
            ("SetScale/I x 0, inf, w10", "SetScale: the scale needs two numbers, not 0 and inf"),
        ):
            with self.subTest(line=line):
                output = self.run_lines(line)
                self.assertIn(message, output)
                self.assertNotIn("Traceback", output)
        # A NaN in IndexSort's index became point 0 on Apple silicon.
        self.assertEqual(self.printed('SetScale d nan, nan, "counts", w10; Print WaveUnits(w10, -1)'), ["counts"])  # no axis
        output = self.run_lines("Make/O ixnan = {NaN, 0}; Make/O/N=2 tgt = p + 10; IndexSort ixnan, tgt")
        self.assertIn("IndexSort: the index wave 'ixnan' has NaN or INF values", output)
        self.assertEqual(self.printed("Print tgt"), ["tgt[0]= {10,11}"])
        self.assertEqual(self.printed("Print sum(w10), w10(3)"), ["45  3"])  # nothing was changed
        # Deleting an infinite count deletes to the end of the wave.
        self.assertEqual(self.printed("DeletePoints 3, inf, w10; Print w10"), ["w10[0]= {0,1,2}"])
        # Freedman-Diaconis bins with no interquartile range were 1 wide
        # whatever the data's scale (10^12 bins here): Sturges' instead.
        self.assertEqual(
            self.printed("Make/O hz = {0, 0, 0, 0, 0, 0, 0, 0, 1e12}; Histogram/B=5 hz; Print numpnts(W_Histogram), sum(W_Histogram)"),
            ["4  9"],
        )

    def test_a_number_alone_is_one_column_or_layer(self) -> None:
        # Duplicate/R=[][1] took the columns from 1 to the last, and the
        # statistics of "layer 2" were those of layers 2 to the last.
        self.run_lines("Make/O/N=(4,3) m43 = p + 10*q; Make/O/N=(4,5,6) st = p + 10*q + 100*r; SetScale/P y 2, 0.5, m43")
        self.assertEqual(
            self.printed(
                "Duplicate/O/R=[][1] m43, col; Print col; Print DimSize(col, 1), DimOffset(col, 1)",
                "Duplicate/O/R=()(2.5) m43, col; Print col",
                "Duplicate/O/R=[2] m43, row; Print row",
                "Duplicate/O/R=[][1,*] m43, rest; Print DimSize(rest, 0), DimSize(rest, 1)",
                "Duplicate/O/R=[*][0,1] m43, rest; Print DimSize(rest, 0), DimSize(rest, 1)",
                "Duplicate/O/R=[][][2] st, layer; layer -= st[p][q][2]; Print WaveDims(layer), WaveMin(layer), WaveMax(layer)",
                "WaveStats/Q/RMD=[][][2] st; Print V_npnts, V_avg, V_startLayer, V_endLayer",
                # A 1D range goes on to the end from the one number it has,
                # and [] is all of it, as in Duplicate.
                "WaveStats/Q/R=[2] row; Print V_npnts; Make/O five = {1,2,3,4,5}; WaveStats/Q/R=[2] five; Print V_npnts, V_avg",
                "WaveStats/Q/R=[] five; Print V_npnts",
            ),
            [
                "col[0][0]= {10,11,12,13}", "1  2.5", "col[0][0]= {10,11,12,13}", "row[0][0]= {2}", "row[0][1]= {12}", "row[0][2]= {22}",
                "4  2", "4  2", "2  0  0", "20  221.5  2  2", "1", "3  4", "5",
            ],
        )

    def test_the_lines_of_a_pasted_text_run_one_after_the_other(self) -> None:
        # The text was one line: all after its first comment was left out
        # without a word.
        self.assertEqual(
            self.printed("Make/O/N=3 a1 = p   // three points\nb1 = a1*2\r\n\n  // twice\nc1 = b1 + 1; Print c1"),
            ["c1[0]= {1,3,5}"],
        )
        self.assertEqual(
            self.run_lines("d1 = a1*4\ne1 = nothing1 + 1\nf1 = a1*5"),
            "error: unknown name or symbol 'nothing1' (in the line \"e1 = nothing1 + 1\", where it stopped)\n",
        )
        self.assertEqual(self.printed('Print exists("d1"), exists("f1")'), ["1  0"])
        # In the history each is a step: read as one, a MatrixTranspose behind
        # the first line's comment had not turned the image.
        self.run_lines('Make/O/N=(4,4) im = p; Make/O/N=(4,4) other = p', 'SetScale/I x 0, 3, "", im // new scale\nMatrixTranspose im')
        steps = [record["parameters"]["command"] for record in history(self.console.find_wave("im").full_stack)]
        self.assertEqual(steps[1:], ['SetScale/I x 0, 3, "", im // new scale', "MatrixTranspose im"])
        self.run_lines("Undo", "Undo")
        self.run_lines("Undo", "Undo")  # each text one step
        self.assertEqual(self.printed('Print exists("a1"), exists("c1"), exists("d1")'), ["0  0  0"])

    def test_unknown_flags_and_modes_stop_the_operation(self) -> None:
        # Flags were taken silently: a typo (Make/Q) went unnoticed and an
        # unknown mode fell back to another (Histogram/B=7 binned as /B=3).
        self.run_lines("Make/O/N=5 w5 = p")
        for line, message in (
            ("Make/O/Q fl = p", "Make: unknown flag /Q (flags: /B /C /D"),
            ("Smooth/X 3, w5", "Smooth: unknown flag /X"),
            ("Histogram/B=7 w5", "Histogram: /B=7 is not one of 1, 2, 3, 4, 5"),
            ("Histogram/B={0,1} w5", "Histogram: /B={start, width, number of bins}"),
            ("Smooth/E=7 3, w5", "Smooth: /E=7 is not one of 0, 1, 2, 3"),
            ("FindLevel/EDGE=3 w5, 2", "FindLevel: /EDGE=3 is not one of 0, 1, 2"),
            ("FindLevels/EDGE=-1 w5, 2", "FindLevels: /EDGE=-1 is not one of 0, 1, 2"),
            ("Differentiate/METH=5 w5", "Differentiate: /METH=5 is not one of 0, 1, 2"),
            ("Differentiate/EP=2 w5", "Differentiate: /EP=2 is not one of 0, 1"),
            ("Integrate/METH=3 w5", "Integrate: /METH=3 is not one of 0, 1, 2"),
            ("Differentiate/DIM=3 w5", "Differentiate: 'w5' has no dimension 3"),
            ("Reverse/DIM=7 w5", "Reverse: /DIM=7 is not one of -1, 0, 1, 2, 3"),
            ("WaveStats/M=7 w5", "WaveStats: /M=7 is not one of 1, 2"),
            ("Redimension/E=2 w5", "Redimension: /E=2 is not one of 0, 1"),
            ("InsertPoints/M=-1 0, 1, w5", "InsertPoints: /M=-1 is not one of 0, 1, 2, 3"),
            ("Concatenate/NP=9 {w5, w5}, cc", "Concatenate: /NP=9 is not one of 0, 1, 2, 3"),
        ):
            with self.subTest(line=line):
                output = self.run_lines(line)
                self.assertIn(message, output)
                self.assertNotIn("Traceback", output)
        self.assertEqual(self.printed("Print w5; Print WaveExists(fl), WaveExists(cc)"), ["w5[0]= {0,1,2,3,4}", "0  0"])
        # Commands that ignore their flags still take any (Sleep/S 1).
        self.assertEqual(self.printed('Sleep/S 1; Beep; Execute/Q "Print 1"; DoAlert/T="t" 0, "hi"'), ["1", "hi"])

    def test_operations_declare_the_flags_they_read(self) -> None:
        # The flag check refuses what an operation does not declare, so a
        # flag read in the code but not declared would be refused.
        import ast

        from pyathina import igor_operations

        with open(igor_operations.__file__, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        readers = {"number", "numbers", "string", "raw", "name_node", "ranges", "choice"}

        def flag_reads(name: str, seen: frozenset = frozenset()) -> set[str]:
            names: set[str] = set()
            for node in ast.walk(functions[name]):
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Attribute) and func.attr in readers and node.args:
                        first = node.args[0]
                        if isinstance(first, ast.Constant) and isinstance(first.value, str):
                            names.add(first.value.upper())
                    if isinstance(func, ast.Name) and func.id in functions and func.id not in seen:
                        passes_flags = any(isinstance(arg, ast.Name) and "flag" in arg.id for arg in node.args)
                        if passes_flags:
                            names |= flag_reads(func.id, seen | {name})
                if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
                    left, right = node.left, node.comparators[0]
                    if isinstance(left, ast.Constant) and isinstance(right, ast.Name) and "flag" in right.id:
                        names.add(str(left.value).upper())
            return names

        checked = 0
        for name, impl in igor_operations.OPERATIONS.items():
            taken = igor_operations.FLAGS.get(name)
            if impl.__name__ not in functions or taken is None:
                continue
            with self.subTest(operation=name):
                self.assertLessEqual(flag_reads(impl.__name__), set(taken))
                checked += 1
        self.assertGreater(checked, 40)

    def test_findpeak_sets_v_flag_only_with_q(self) -> None:
        # Igor's reference: V_flag is "Set only when using the /Q flag".
        self.assertEqual(
            self.printed(
                "Make/O/N=9 fq = -(p - 4)^2; Make/O/N=5 fz = p",
                "V_flag = 7; FindPeak fq; Print V_flag",
                "FindPeak/Q fq; Print V_flag",
                "FindPeak/Q fz; Print V_flag",
            )[1:],
            ["7", "0", "1"],
        )
        self.assertIn("FindPeak: peak not found", self.run_lines("V_flag = 7; FindPeak fz"))
        self.assertEqual(self.printed("Print V_flag"), ["7"])

    def test_igor_list_text_math_and_noise_functions(self) -> None:
        self.assertEqual(
            self.printed(
                # The examples of Igor's reference.
                'Print RemoveListItem(1, "wave0;wave1;w2;")',
                'Print FindListItem("w1", "w0;w1;w2,"), FindListItem("v2", "v1,v2,v3,", ","), '
                'FindListItem("v2", "v0,v2,v2,", ",", 4), FindListItem("C", "a;c;C;"), '
                'FindListItem("C", "a;c;C;", ";", 0, 0)',
                "Make/O coefs = {1, 2, 3, 4}; Print poly(coefs, 2), poly(coefs, -1)",
                # The last item without its separator, an index out of range,
                # a list left with separators only, and an offset.
                'Print RemoveListItem(2, "a;b;c"), RemoveListItem(5, "a;b;"), RemoveListItem(0, "a;;")',
                'Print RemoveListItem(0, "a;b;c;", ";", 2), RemoveListItem(NaN, "a;b;")',
                'Print FindListItem("", "a;;b;"), FindListItem("x", "a;b;"), FindListItem("a", "")',
                # Byte offsets, as strlen counts: µ is two bytes.
                'String units = "µm;nm;"; Print FindListItem("nm", units), StringFromList(0, units, ";", FindListItem("nm", units))',
                'Print PadString("ab", 5, 0x2D), PadString("abcdef", 3, 32), strlen(PadString("ab", 6, 0))',
                'Print strlen(PadString("aµ", 2, 32)), PadString("aµ", 2, 32)',
                "Variable/C zc = cmplx(0, 1); Make/O co = {1, 0, 1}; Print poly(co, zc)",
                "Print binomialNoise(10, 0), binomialNoise(10, 1), binomialNoise(10, 1.5), binomialNoise(-1, 0.5)",
            ),
            [
                "wave0;w2;",
                "3  3  6  4  2",
                "49  -2",
                "a;b;  a;b;  ",
                "a;c;  a;b;",
                "2  -1  -1",
                "4  nm",
                "ab---  abc  6",
                "2  a ",
                "(0,0)",
                "0  10  NaN  NaN",
            ],
        )
        for line, message in (
            ('Print PadString("ab", 5, 200)', "PadString: padValue is a character code from 0 to 127"),
            ('Print PadString("ab", NaN, 32)', "PadString: finalLength is a number of bytes"),
            ("SetRandomSeed NaN", "SetRandomSeed: the seed is a number"),
        ):
            with self.subTest(line=line):
                self.assertIn(message, self.run_lines(line))
        # The same seed repeats the noise of every noise function.
        self.run_lines(
            "SetRandomSeed 0.5; Make/O/N=2000 r1 = gnoise(1) + enoise(1) + binomialNoise(10, 0.3)",
            "SetRandomSeed 0.25; Make/O/N=2000 r2 = gnoise(1) + enoise(1) + binomialNoise(10, 0.3)",
            "SetRandomSeed 0.5; Make/O/N=2000 r3 = gnoise(1) + enoise(1) + binomialNoise(10, 0.3)",
            "SetRandomSeed 0.5; Make/O/N=2000 bn = binomialNoise(10, 0.3)",
        )
        np.testing.assert_array_equal(self.wave("r1"), self.wave("r3"))
        self.assertFalse(np.array_equal(self.wave("r1"), self.wave("r2")))
        counts = self.wave("bn")
        np.testing.assert_array_equal(counts, np.round(counts))
        self.assertTrue(0 <= counts.min() and counts.max() <= 10)
        self.assertAlmostEqual(float(counts.mean()), 3.0, delta=0.2)

    def test_list_offsets_count_bytes_and_nan_is_out_of_range(self) -> None:
        # StringFromList's offset counts bytes, as strlen does, so stepping
        # with offset += strlen(item) + 1 (Igor's quick iteration) reads
        # "nm" after "µm" (it read "m"); a NaN index, offset or start is out
        # of range instead of a ValueError.
        self.assertEqual(
            self.printed(
                'String L = "µm;nm;"; Print StringFromList(0, L, ";", strlen("µm") + 1)',
                'Print StringFromList(0, "a;b;c;", ";", -2), StringFromList(1, "a;b;c;", ";", 2)',
                'Print StringFromList(NaN, "a;b;"), StringFromList(0, "a;b;", ";", NaN), StringFromList(0, "a;b;", ";", Inf)',
                'Print WhichListItem("b", "a;b;", ";", NaN), strsearch("abc", "c", NaN)',
                'Print AddListItem("x", "a;b;", ";", NaN), num2char(0x127)',
            ),
            ["nm", "a  c", "    ", "-1  -1", "x;a;b;  ħ"],
        )
        for line in ("Print num2char(NaN)", "Print num2char(-1)", "Print num2char(0xD800)"):
            with self.subTest(line=line):
                self.assertIn("num2char: num is a character code", self.run_lines(line))

    def test_matrixop_products_and_igors_precedence(self) -> None:
        # Igor's reference: x is the matrix product (a 1D wave is a column),
        # . the dot product and ^t the transpose; an (M×1) result is a 1D
        # wave unless /KCLS. Operators of the same precedence group from left
        # to right, as in arithmetic and in Igor's other expressions:
        # a - b - c is (a - b) - c and a / b / c is (a / b) / c.
        self.assertEqual(
            self.printed(
                # A = [[4, 1], [2, 3]]: a list fills the columns.
                "Make/O/N=(2,2) A = {{4, 2}, {1, 3}}; Make/O v = {1, 2}",
                "MatrixOp/O/P=1 Ai = inv(A)",
                "MatrixOp/O/P=1 Av = A x v",
                "MatrixOp/O/P=1 vA = v^t x A",
                "MatrixOp/O/P=1 vv = v . v",
                "MatrixOp/O/P=1 outer = v x v^t",
                "MatrixOp/O/P=1 r = det(A) + Trace(A) + sum(identity(3)) x 1",
                "MatrixOp/O/P=1 r = 2 - 1 - 1",
                "MatrixOp/O/P=1 r = 8 / 4 * 2",
                "MatrixOp/O/P=1 r = 10 - 4 - 3",
                "MatrixOp/O/P=1 r = 64 / 8 / 2",
                "MatrixOp/O/P=1 r = 2 - 3 + 4",
                "MatrixOp/O/P=1 r = A x A - A x A - A",
                "MatrixOp/O/P=1 r = A / 2 / A",
                "MatrixOp/O/P=1 r = 2 * 3 - 4 / 2 - 1",
                "Print WaveDims(Av), WaveDims(vA), DimSize(vA, 1), WaveDims(vv)",
                "MatrixOp/O/KCLS k = A x v; Print WaveDims(k), DimSize(k, 0), DimSize(k, 1)",
                # Igor's Cholesky factor U: A = U^t x U.
                "Make/O/N=(2,2) P2 = {{4, 2}, {2, 3}}; MatrixOp/O/P=1 U = chol(P2)",
                "MatrixOp/O/P=1 back = U^t x U",
                "MatrixOp/O x2 = backwardSub(U, forwardSub(U^t, v)); Print x2",
                "MatrixOp/O/P=1 kp = kronProd(identity(2), A)",
                "Make/O a3 = {1, 2, 3}; MatrixOp/O/P=1 op = outerProduct(a3, v)",
                "MatrixOp/O/P=1 td = triDiag(v, a3, v)",
            ),
            [
                "Ai={0.3,-0.2,-0.1,0.4}",
                "Av={6,8}",
                "vA={8,7}",
                "vv={5}",
                "outer={1,2,2,4}",
                "r={20}",
                "r={0}",
                "r={4}",
                "r={3}",
                "r={4}",
                "r={3}",
                "r={-4,-2,-1,-3}",
                "r={0.5,0.5,0.5,0.5}",
                "r={3}",
                "1  2  2  1",
                "2  2  1",
                "U={2,0,1,1.414213562373095}",
                "back={4,2,2,3}",
                # P2 x2 = v: 4a + 2b = 1, 2a + 3b = 2.
                "x2[0]= {-0.125,0.75}",
                "kp={4,2,0,0,1,3,0,0,0,0,4,2,0,0,1,3}",
                "op={1,2,3,2,4,6}",
                "td={1,1,0,1,2,2,0,2,3}",
            ],
        )
        for line, message in (
            ("MatrixOp/O t = A^2", "MatrixOp takes ^ only as ^t and ^h"),
            ("Make/O/N=(2,3) m23 = p + 10*q; MatrixOp/O t = inv(m23)", "inv: needs a square matrix"),
            ("MatrixOp/O t = m23 x m23", "the left matrix has 3 columns and the right one 2 rows"),
            ("MatrixOp/O t = v . a3", "the two sides have 2 and 3 points"),
            ("MatrixOp/O t = chol(A - 9)", "the matrix is not positive definite"),
            ("MatrixOp/O t = sum(A) x", "MatrixOp: unexpected 'x'"),
            ("MatrixOp/O/Q t = A", "MatrixOp: unknown flag /Q"),
        ):
            with self.subTest(line=line):
                self.assertIn(message, self.run_lines(line))
        # A singular matrix has no inverse: NaN, as in Igor.
        self.assertEqual(self.printed("Make/O/N=(2,2) sing = 1; MatrixOp/O/P=1 Si = inv(sing)"), ["Si={NaN,NaN,NaN,NaN}"])
        # "A comparison of a real with a complex parameter returns zero."
        self.assertEqual(
            self.printed(
                "MatrixOp/O/P=1 e = equal(v, 1)",
                "MatrixOp/O/P=1 e = equal(v, cmplx(1, 0))",
                "MatrixOp/O/P=1 e = equal(cmplx(1, 0), v)",
                "MatrixOp/O/P=1 e = equal(cmplx(2, 0), cmplx(2, 0))",
            ),
            ["e={1,0}", "e={0,0}", "e={0,0}", "e={1}"],
        )

    def test_matrixop_results_have_the_axes_of_their_waves(self) -> None:
        self.run_lines(
            'Make/D/N=(3,3,2) stack = p + 10*q + 100*r; SetScale/P x 5, 0.5, "um", stack',
            'SetScale/P y 8, 2, "um", stack; SetScale/P z 700, 5, "eV", stack; Make/D/N=(3,3) image = p*q + 1',
            'SetScale/P x 1, 3, "um", image; SetScale/P y 2, 4, "um", image',
        )

        def starts(expression):
            self.assertEqual(self.run_lines(f"MatrixOp/O made = {expression}"), "")
            data = self.item("made").stack.data_array
            return [float(data.coords[name].values[0]) for name in "xyz"[: 3 if data.sizes["z"] > 1 else 2]]

        # MatrixOp's own functions lost them: the energies became 0 and 1.
        for expression in (
            "stack * 2", "abs(stack)", "replaceNaNs(stack, 0)", "normalize(stack)", "subtractMean(stack, 1)",
            "scale(stack, 0, 1)", "clip(stack, 0, 50)", "greater(stack, 3)", "stack - mean(stack)",
        ):
            with self.subTest(expression=expression):
                self.assertEqual(starts(expression), [5, 8, 700])
        # Turned or multiplied, a square image has other rows and columns.
        for expression in ("(image * 2)^t", "rotateRows(image * 2, 1)", "(image + 1) x (image * 2)", "inv(image + image)"):
            with self.subTest(expression=expression):
                self.assertEqual(starts(expression), [0, 0])
        self.assertEqual(starts("image + (image * 2)^t"), [1, 2])

    def test_matrixop_overwrites_only_with_o(self) -> None:
        # A wave or function of the same name in the expression let it pass.
        self.run_lines("Make/D/N=3 out = 7, mean = 7, w3 = p; NewDataFolder ref; Make/D/N=3 root:ref:out = p")
        for command, wave in (
            ("MatrixOp out = root:ref:out + 1", "out"), ("MatrixOp mean = mean(w3)", "mean"), ("MatrixOp out = out + 1", "out"),
        ):
            with self.subTest(command=command):
                self.assertIn("already exists (use /O)", self.run_lines(command))
                np.testing.assert_array_equal(self.igor(wave), [7, 7, 7])
        self.assertEqual(self.run_lines("MatrixOp/O out = out + 1"), "")
        np.testing.assert_array_equal(self.igor("out"), [8, 8, 8])

    def test_matrixop_works_layer_by_layer(self) -> None:
        # 3D waves are layers of matrices: sums, means, maxVal and minVal give
        # one value per layer (a 1×1×layers wave; maxVal took the whole wave),
        # normalize leaves an all-zero layer as it is (it gave NaN), and the
        # index of row, col and layer must be in the wave (row(w, -1) made a
        # wave of no points).
        self.assertEqual(
            self.printed(
                "Make/O/N=(3,4,2) s3 = p + 10*q + 100*r",
                "MatrixOp/O/P=1 m = mean(s3)",
                "Print WaveDims(m), DimSize(m, 0), DimSize(m, 1), DimSize(m, 2)",
                "MatrixOp/O/P=1 span = maxVal(s3) - minVal(s3)",
                "MatrixOp/O/P=1 c = sumCols(s3)^t",
                "Print WaveDims(c), DimSize(c, 0), DimSize(c, 1), DimSize(c, 2)",
                "MatrixOp/O/P=1 g = getDiag(s3, 1)",
                "MatrixOp/O/P=1 z = normalize(s3 * 0)",
                "MatrixOp/O/P=1 d = s3[][][1] - minVal(s3[][][1])",
                "Make/O/N=(2,2,2,3) h4 = p + 10*q + 100*r + 1000*s",
                "MatrixOp/O b = beam(h4, 1, 1); Print WaveDims(b), DimSize(b, 0), DimSize(b, 1), b[1][2]",
                "MatrixOp/O b = beam(h4, 1, 1, 2); Print WaveDims(b), b[1]",
            ),
            [
                "m={16}",
                "m={116}",
                "3  1  1  2",
                "span={32}",
                "span={32}",
                "c={3,33,63,93}",
                "c={303,333,363,393}",
                "3  4  1  2",
                "g={10,21,32}",
                "g={110,121,132}",
                "z={0,0,0,0,0,0,0,0,0,0,0,0}",
                "z={0,0,0,0,0,0,0,0,0,0,0,0}",
                "d={0,1,2,10,11,12,20,21,22,30,31,32}",
                "2  2  3  2111",
                "1  2111",
            ],
        )
        for line, message in (
            ("MatrixOp/O t = row(s3, -1)", "MatrixOp row: row -1 is outside 0 to 2"),
            ("MatrixOp/O t = col(s3, 4)", "MatrixOp col: column 4 is outside 0 to 3"),
            ("MatrixOp/O t = layer(s3, 2)", "MatrixOp layer: layer 2 is outside 0 to 1"),
            ("MatrixOp/O t = beam(s3, 0, 0, 1)", "MatrixOp beam: a chunk needs a 4D wave"),
        ):
            with self.subTest(line=line):
                self.assertIn(message, self.run_lines(line))
        self.assertFalse(any(item.name == "t" for item in self.experiment.items()))
        # /P=2 prints without storing; a wave of the same size lends its
        # scaling, and /S keeps the destination's.
        self.assertEqual(self.printed("MatrixOp/O/P=2 s3 = s3 * 0", "Print s3[1][1][1]"), ["s3={0,0,0,0,0,0,0,0,0,0,0,0}", "s3={0,0,0,0,0,0,0,0,0,0,0,0}", "111"])
        self.run_lines(
            'SetScale/P x, 5, 2, "eV", s3',
            "Make/O/N=(3,4,2) kept = 0",
            'SetScale/P y, 7, 3, "mm", kept',
            "MatrixOp/O twice = s3 * 2",
            "MatrixOp/O/S kept = s3 * 2",
        )
        self.assertEqual(
            self.printed("Print leftx(twice), WaveUnits(twice, 0), DimOffset(kept, 1), WaveUnits(kept, 1), leftx(kept)"),
            ["5  eV  7  mm  0"],
        )
        np.testing.assert_array_equal(self.wave("kept"), self.wave("twice"))

    def test_a_nan_index_is_not_point_0(self) -> None:
        # numpy turns NaN into point 0 on Apple silicon (the smallest integer
        # on Intel): reading at NaN gives NaN on every computer, as 1D waves
        # did, and writing at NaN stops instead of changing point 0.
        self.assertEqual(
            self.printed(
                "Make/O/N=(3,3) m33 = p + 10*q",
                "Make/O/N=3 v1 = m33[p*NaN][1]; Print v1",
                "Make/O/N=(2,2) v2 = m33[p][q*NaN]; Print v2",
                "Print m33[NaN][1], m33[1][NaN], m33[2.4][1.6]",
                "Make/O/N=5 w5 = p + 10; Make/O/N=2 v3 = w5[p*NaN]; Print v3; Print w5[NaN], w5(NaN)",
            ),
            [
                "v1[0]= {NaN,NaN,NaN}",
                "v2[0][0]= {NaN,NaN}", "v2[0][1]= {NaN,NaN}",
                "NaN  NaN  22",
                "v3[0]= {NaN,NaN}", "NaN  NaN",
            ],
        )
        # INF is the last point (with a warning) on every computer too.
        self.assertEqual(
            self.printed("Make/O/N=3 v4 = m33[p*inf][1]; Print v4; Print m33[inf][1]"),
            ["warning: index out of range for wave 'm33'; used the end point", "v4[0]= {NaN,12,12}",
             "12", "warning: index out of range for wave 'm33'; used the end point"],
        )
        for line in ("c5[NaN] = 99", "c5[NaN, 2] = 99", "c5(NaN) = 99", "c5[0, 4; NaN] = 99"):
            with self.subTest(line=line):
                output = self.run_lines("Make/O/N=5 c5 = p", line)
                self.assertTrue(
                    "index out of range for wave 'c5' (point NaN, 5 points)" in output
                    or "the subrange increment must be positive" in output,
                    output,
                )
                self.assertEqual(self.printed("Print c5"), ["c5[0]= {0,1,2,3,4}"])
        output = self.run_lines("Make/O ixw = {NaN, 1}; Make/O/N=5 d5 = p", "d5[ixw] = 99")
        self.assertIn("the index wave 'ixw' has NaN or INF values", output)
        self.assertEqual(self.printed("Print d5"), ["d5[0]= {0,1,2,3,4}"])
        output = self.run_lines(
            "Make/O/N=(4,4) d44 = 0; Make/O/N=(2,2) ix2 = {{1, NaN}, {2, 3}}", "d44[ix2] = 99"
        )
        self.assertIn("the index wave 'ix2' has NaN or INF values", output)
        self.assertEqual(self.printed("Print sum(d44)"), ["0"])
        # The point of a huge index was printed with all its 301 digits.
        self.assertIn("(point 1e+300, 5 points)", self.run_lines("c5[1e300] = 99"))
        self.assertNotIn("Traceback", self.run_lines("c5[1e300, 1e301] = 99; c5[0, 4; inf] = 7"))
        self.assertEqual(self.printed("Print c5"), ["c5[0]= {7,1,2,3,4}"])
        self.assertIn("wave 'e0' has no points", self.run_lines("Make/O/N=0 e0; Print e0[0]"))

    def test_box_smoothing_is_not_spoiled_by_inf_or_a_huge_value(self) -> None:
        # The sliding average subtracted running sums: after an INF every
        # average was NaN (INF - INF), and after 1e20 the small values were
        # lost (1e20 + 2 - 1e20 is 0), in Smooth/B and in the /B of
        # FindLevel, FindLevels and FindPeak.
        self.assertEqual(
            self.printed(
                "Make/O wi = {1, 2, Inf, 4, 5, 6, 7, 8}; Smooth/B 3, wi; Print wi",
                "Make/O/D wh = {1e20, 1, 2, 3, 4, 5, 6}; Smooth/B 3, wh; Print wh",
                "Make/O wn = {1, -Inf, 2, Inf, 3, 4, 5}; Smooth/B 3, wn; Print wn",
                "Make/O wf = {Inf, 0, 0, 0, 0, 10, 10, 10, 10, 10}",
                "FindLevel/Q/B=3 wf, 5; Print V_flag, V_LevelX",
                "FindLevels/Q/B=3/D=lv wf, 5; Print V_LevelsFound, lv[0]",
                "Make/O/N=200 gp = exp(-((x-60)/5)^2/2) + 3*exp(-((x-140)/8)^2/2); gp[0] = Inf",
                "FindPeak/Q/B=5 gp; Print V_flag, V_PeakLoc",
            ),
            [
                "wi[0]= {1.66667,inf,inf,inf,5,6,7,7.33333}",
                "wh[0]= {3.33333e+19,3.33333e+19,2,3,4,5,5.33333}",
                # INF and -INF in one window average to NaN; the ends reflect.
                "wn[0]= {-inf,-inf,NaN,inf,inf,4,4.33333}",
                "0  4.5",
                "1  4.5",
                "0  60",
            ],
        )

    def test_rotate_keeps_the_x_of_values_that_do_not_wrap(self) -> None:
        # Rotating by more than the wave's length moved the X scaling by
        # the whole rotation while the values moved by the rest.
        self.assertEqual(
            self.printed(
                "Make/O/N=5 ra = p; SetScale/P x 10, 2, ra; Rotate 2, ra; Print ra; Print leftx(ra)",
                "Make/O/N=5 rb = p; SetScale/P x 10, 2, rb; Rotate 7, rb; Print rb; Print leftx(rb)",
                "Make/O/N=5 rc = p; SetScale/P x 10, 2, rc; Rotate -6, rc; Print rc; Print leftx(rc)",
                "Make/O/N=5 rd = p; SetScale/P x 10, 2, rd; Rotate 5, rd; Print rd; Print leftx(rd)",
            ),
            [
                "ra[0]= {3,4,0,1,2}", "6",
                "rb[0]= {3,4,0,1,2}", "6",
                "rc[0]= {1,2,3,4,0}", "12",
                "rd[0]= {0,1,2,3,4}", "10",
            ],
        )

    def test_killdatafolder_needs_a_name(self) -> None:
        # Without one it emptied the current folder; the guide puts the bare
        # command on the command line.
        from pyathina import console_help

        self.run_lines("NewDataFolder sub; Make/N=3 root:sub:inner = p")
        names = {item.name for item in self.experiment.items()}
        for command in ("KillDataFolder", "KillDataFolder ", "KillDataFolder/Z"):
            self.assertIn("give the data folder", self.run_lines(command))
        self.assertEqual({item.name for item in self.experiment.items()}, names)
        self.assertIn("KillDataFolder folderName", console_help.insertables("igor"))
        self.changed.clear()
        self.assertEqual(self.run_lines("KillDataFolder sub"), "")
        self.assertEqual({item.name for item in self.experiment.items()}, names - {"inner"})
        self.assertIn("inner", [item.name for item in self.changed if item is not None])

    def test_folders_paths_and_dir(self) -> None:
        self.run_lines("NewDataFolder sub; NewDataFolder/S root:sub:deeper; Make/O/N=3 w5 = 5")
        self.assertEqual(self.printed("pwd"), ["root:sub:deeper:"])
        self.run_lines("cd ::")
        self.assertEqual(self.printed("Print :deeper:w5[0], root:sub:deeper:w5[1], GetDataFolder(0)"), ["5  5  sub"])
        self.run_lines("root:sub:deeper:w5 = p")
        self.assertEqual(self.printed("Print root:sub:deeper:w5[2]"), ["2"])
        self.run_lines("cd root:", "Variable count = 2", 'String label = "x"')
        listing = self.printed("Dir")
        self.assertEqual(listing[0], "FOLDERS:sub;")
        self.assertIn("'source [bin]'", listing[1])
        self.assertIn("count", listing[2])
        self.assertEqual(listing[3], "STRINGS:label;")
        self.run_lines("MoveWave w1, root:sub:")
        self.assertEqual(self.printed('Print exists("root:sub:w1"), exists("w1")'), ["1  0"])
        self.run_lines("Undo")
        self.assertEqual(self.printed('Print exists("w1")'), ["1"])

    def test_analysis_operations(self) -> None:
        self.run_lines("Make/O/N=7 sm = (p==3); Smooth 1, sm")
        np.testing.assert_allclose(self.igor("sm"), [0, 0, 0.25, 0.5, 0.25, 0, 0])
        self.run_lines("Make/O/N=7 sb = (p==3); Smooth/B 3, sb")
        np.testing.assert_allclose(self.igor("sb"), [0, 0, 1 / 3, 1 / 3, 1 / 3, 0, 0], rtol=1e-6)
        self.run_lines("Make/O/N=7 sd = 0; sd[3] = 50; Smooth/M=10 3, sd")
        np.testing.assert_array_equal(self.igor("sd"), 0)
        self.run_lines("Make/O/N=101 dw; SetScale/I x 0, 1, dw; dw = x^2; Duplicate/O dw, dd; Differentiate dd")
        self.assertAlmostEqual(float(self.igor("dd")[50]), 1.0, places=5)
        self.run_lines("Duplicate/O dw, di; Integrate/T di")
        self.assertAlmostEqual(float(self.igor("di")[-1]), 1 / 3, places=3)
        self.run_lines("Make/O key={3,1,2}; Make/O val={30,10,20}; Sort key, key, val")
        np.testing.assert_array_equal(self.igor("val"), [10, 20, 30])
        self.run_lines("Make/O/N=5 rw = p; SetScale/P x 10, 1, rw; Reverse rw")
        self.assertEqual(self.printed("Print rw[0], leftx(rw), deltax(rw)"), ["4  14  -1"])
        self.run_lines("Make/O/N=5 ro = p; Rotate 2, ro")
        np.testing.assert_array_equal(self.igor("ro"), [3, 4, 0, 1, 2])
        self.run_lines("Make/O/N=5 ip = p; InsertPoints 2, 3, ip; DeletePoints 0, 1, ip")
        np.testing.assert_array_equal(self.igor("ip"), [1, 0, 0, 0, 2, 3, 4])
        self.run_lines("Make/O/N=10 a1=p, a2=p*2, a3=p*3; Concatenate/O {a1,a2,a3}, wdest")
        self.assertEqual(self.igor("wdest").shape, (10, 3))
        self.run_lines("Concatenate/O/NP {a1,a2}, wflat")
        self.assertEqual(self.igor("wflat").shape, (20,))
        # /NP alone: along the last dimension (the examples of Igor's manual).
        self.run_lines("Make/O/N=(10,7) m1=p+10*q, m2=-1, m3=2; Make/O/N=(10,8) m4=4; Make/O/N=(9,8) m5=5")
        for flags, waves, shape in (
            ("", "m1,m2,m3", (10, 7, 3)), ("/NP", "m1,m2,m3", (10, 21)), ("", "m1,m2,m3,m4", (10, 29)), ("/NP=0", "m4,m5", (19, 8)),
        ):
            self.run_lines(f"Concatenate/O{flags} {{{waves}}}, wdest")
            self.assertEqual(self.igor("wdest").shape, shape)
        self.run_lines("Concatenate/O/NP {m1,m2}, wdest")
        np.testing.assert_array_equal(self.igor("wdest"), np.concatenate([self.igor("m1"), self.igor("m2")], axis=1))
        self.run_lines("Make/O/N=(4,5,2) s1=r, s2=r+2; Concatenate/O/NP {s1,s2}, pile")
        np.testing.assert_array_equal(self.igor("pile")[0, 0], [0, 1, 2, 3])  # stacks: layer after layer
        output = self.printed("Make/O/N=100 st = p; WaveStats st")
        self.assertEqual(output[0], "V_npnts= 100; V_numNaNs= 0; V_numINFs= 0; V_avg= 49.5;")
        self.assertEqual(self.printed("WaveStats/Q/R=[10,19] st; Print V_avg, V_maxloc"), ["14.5  19"])
        self.assertEqual(
            self.printed("Make/O/N=101 lv; SetScale/I x 0, 10, lv; lv = x; FindLevel lv, 2.5"),
            ["V_Flag= 0; V_LevelX= 2.5; V_rising= 1;"],
        )

    def test_image_operations(self) -> None:
        self.run_lines("Make/O/N=(4,3,5) stk = p + 10*q + 100*r", "ImageStats/BEAM stk")
        np.testing.assert_allclose(self.igor("W_ISBeamAvg"), [11.5, 111.5, 211.5, 311.5, 411.5])
        self.run_lines("Make/O/N=(4,3) roi = (p<2 && q<2) ? 0 : 1; ImageStats/BEAM/R=roi stk")
        np.testing.assert_allclose(self.igor("W_ISBeamAvg"), [5.5, 105.5, 205.5, 305.5, 405.5])
        self.assertEqual(self.printed("ImageStats/P=2 stk; Print V_avg, V_max, V_maxRowLoc, V_maxColLoc"), ["211.5  223  3  2"])
        self.run_lines("ImageTransform/BEAM={1,2} getBeam stk")
        np.testing.assert_array_equal(self.igor("W_Beam"), [21, 121, 221, 321, 421])
        self.run_lines("ImageTransform/P=1 getPlane stk", "ImageTransform sumPlanes stk", "ImageTransform/METH=2 zProjection stk")
        self.assertEqual(self.igor("M_ImagePlane")[3, 2], 123)
        self.assertEqual(self.igor("M_SumPlanes")[0, 0], 1000)
        self.assertEqual(self.igor("M_zProjection")[1, 1], 211)
        self.run_lines("MatrixOp/O mo = stk * 2 + 1; MatrixOp/O cols = sumCols(stk)")
        self.assertEqual(self.igor("mo")[1, 1, 1], 223)
        self.assertEqual(self.igor("cols").shape, (1, 3, 5))
        self.run_lines("Make/O/N=(5,5) img = (p==2 && q==2) ? 9 : 0; MatrixFilter/N=3 avg img")
        self.assertEqual(self.igor("img")[1, 1], 1)

    def test_transposevol_modes_are_igors(self) -> None:
        # Igor's page gives the equivalent command of each; 2 and 3 were exchanged.
        self.run_lines('Make/N=(2,3,4) vol = p + 10*q + 100*r; SetScale/P z 700, 5, "eV", vol')
        for mode, shape, command in (
            (1, (2, 4, 3), "vol[p][r][q]"),
            (2, (3, 4, 2), "vol[r][p][q]"),
            (3, (4, 3, 2), "vol[r][q][p]"),
            (4, (4, 2, 3), "vol[q][r][p]"),
            (5, (3, 2, 4), "vol[q][p][r]"),
        ):
            with self.subTest(mode=mode):
                self.run_lines(
                    f"ImageTransform/G={mode} transposeVol vol",
                    f"Make/O/N={shape} same = {command}",
                    f"MatrixOp/O product = transposeVol(vol, {mode})",
                )
                np.testing.assert_array_equal(self.igor("M_VolumeTranspose"), self.igor("same"))
                np.testing.assert_array_equal(self.igor("product"), self.igor("same"))
                # The energies go along with the four layers.
                coord = self.item("M_VolumeTranspose").stack.data_array.coords["xyz"[shape.index(4)]]
                np.testing.assert_array_equal(coord.values, [700, 705, 710, 715])

    def test_images_of_chunks_are_filtered_and_measured_on_their_own(self) -> None:
        # MatrixFilter took a chunk for one image and mixed its layers; a
        # bright layer leaked into the next ones.
        self.run_lines(
            "Make/D/N=(5,5,3,2) ts = (r == 1 ? 900 : 0) + (p == 2 && q == 2 && r == 2 && s == 1 ? 9 : 0)",
            "Duplicate ts, med; Duplicate ts, sharp",
            "MatrixFilter/N=3 avg ts; MatrixFilter/N=3 median med",
        )
        ts = self.item("ts").full_stack.data  # [chunk, layer, column, row]
        np.testing.assert_array_equal(ts[:, 1], 900)
        spread = np.zeros((5, 5))
        spread[1:4, 1:4] = 1
        np.testing.assert_allclose(ts[1, 2], spread, atol=1e-15)
        np.testing.assert_array_equal(ts[0, 2], 0)
        np.testing.assert_array_equal(self.item("med").full_stack.data[1, 2], 0)
        self.assertEqual(self.run_lines("MatrixFilter sharpen sharp"), "")
        self.assertEqual(self.item("sharp").full_stack.data[1, 2, 2, 2], 27)  # 12/4 x 9
        # Igor: /C is the chunk of a 4D wave, 0 without it.
        self.run_lines('Make/D/N=(4,3,2,3) t4 = p + 10*q + 100*r + 1000*s; SetScale/P z 700, 5, "eV", t4')
        self.assertEqual(
            self.printed(
                "ImageStats t4; Print V_avg, V_max, V_maxRowLoc, V_maxColLoc",
                "ImageStats/C=2/P=1 t4; Print V_avg, V_min",
            ),
            ["11.5  23  3  2", "2111.5  2100"],
        )
        self.assertEqual(self.run_lines("ImageStats/BEAM/C=1 t4"), "")
        np.testing.assert_allclose(self.igor("W_ISBeamAvg"), [1011.5, 1111.5])
        beam = self.item("W_ISBeamAvg").profile
        np.testing.assert_array_equal(beam.coords["x"].values, [700, 705])
        self.assertIn("'t4' has no chunk 3", self.run_lines("ImageStats/C=3 t4"))

    def test_nanzapmedian_goes_on_until_no_nan_is_left(self) -> None:
        # Igor: "Unless /P is used, automatically cycles through matrix until
        # all NaNs are gone". One pass left those inside a hole.
        self.run_lines("Make/D/N=(5,1) gap = (p == 0) ? 1 : (p == 4 ? 9 : NaN); Duplicate gap, once")
        self.assertEqual(self.run_lines("MatrixFilter/N=3 NaNZapMedian gap"), "")
        # 1 and 9 spread by a pixel; the middle one is then between both.
        np.testing.assert_array_equal(self.igor("gap")[:, 0], [1, 1, 5, 9, 9])
        self.assertEqual(self.run_lines("MatrixFilter/N=3/P=1 NaNZapMedian once"), "")
        np.testing.assert_array_equal(self.igor("once")[:, 0], [1, 1, np.nan, 9, 9])
        # Nothing to go by: it stays NaN, and the command ends.
        self.assertEqual(self.run_lines("Make/N=(4,3) none = NaN; MatrixFilter/N=3 NaNZapMedian none"), "")
        self.assertTrue(np.isnan(self.igor("none")).all())

    def test_matrixfilter_min_and_max_leave_nans_out(self) -> None:
        # Whether a NaN beside a pixel counted depended on the side it was on.
        rng = np.random.default_rng(6)
        image = rng.integers(10, 99, size=(7, 9)).astype(float)
        image[rng.integers(0, 7, 5), rng.integers(0, 9, 5)] = np.nan
        image[4:, 6:] = np.nan  # the last pixel has no number around it
        for size in (3, 4):
            before = size // 2
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(image, (before, size - 1 - before), mode="edge"), (size, size))
            for kind, function in (("min", np.nanmin), ("max", np.nanmax)):
                right = np.full(image.shape, np.nan)
                for place in zip(*np.nonzero(np.isfinite(windows).any(axis=(2, 3)))):
                    right[place] = function(windows[place])
                self.assertTrue(np.isnan(right).any())
                with self.subTest(kind, size=size):
                    self.experiment.add_stack(ImageStack(image[np.newaxis].copy(), name=f"{kind}{size}"))
                    self.assertEqual(self.run_lines(f"MatrixFilter/N={size} {kind} {kind}{size}"), "")
                    np.testing.assert_array_equal(self.item(f"{kind}{size}").full_stack.data[0], right)

    def test_matrixfilter_median_refuses_a_size_that_does_not_fit(self) -> None:
        self.run_lines("Make/O/N=(40,30) spots = p*q")
        with mock.patch("pyathina.image_operations.physical_memory", return_value=2**30):
            said = self.run_lines("MatrixFilter/N=333 median spots")
            self.assertIn("MatrixFilter: A median over 333 x 333 pixels takes", said)
            self.assertNotIn("Traceback", said)
            self.assertEqual(self.run_lines("MatrixFilter/N=5 median spots"), "")

    def test_matrixfilter_gauss_is_igors(self) -> None:
        # Igor Pro 9.05's MatrixFilter/N=3 gauss of a single bright pixel:
        # weights 0.6627901124621005 and 0.16860494376894974 along each
        # axis. athina used a binomial kernel (0.5 and 0.25).
        centre, side = 0.6627901124621005, 0.16860494376894974
        self.run_lines("Make/O/D/N=(7,6) gk = (p==3 && q==2); MatrixFilter/N=3 gauss gk")
        result = self.igor("gk")
        self.assertAlmostEqual(result[3, 2], centre * centre, places=15)
        self.assertAlmostEqual(result[2, 2], side * centre, places=15)
        self.assertAlmostEqual(result[4, 3], side * side, places=15)
        self.assertAlmostEqual(float(result.sum()), 1.0, places=14)
        self.assertEqual(result[1, 2], 0.0)
        # Two passes of 5 x 5, here with ImageFilter (the same in Igor).
        self.run_lines("Make/O/D/N=(21,21) g2 = (p==10 && q==10); ImageFilter/N=5/P=2 gauss g2")
        result = self.igor("g2")
        self.assertAlmostEqual(result[10, 10], 0.062103205133981376, places=15)
        self.assertAlmostEqual(result[14, 10], 0.0018795865788947493, places=15)
        self.assertAlmostEqual(result[11, 13], 0.008745131710155141, places=15)
        self.assertEqual(result[15, 10], 0.0)
        # Igor takes /N from 3 to 333; an even /N moves Igor's gauss by a
        # pixel, so athina refuses it.
        self.assertIn("error: MatrixFilter: gauss needs an odd /N in athina", self.run_lines("MatrixFilter/N=4 gauss gk"))
        self.assertIn("error: MatrixFilter: expected /N between 3 and 333", self.run_lines("MatrixFilter/N=1 avg gk"))
        self.assertIn("error: ImageFilter: expected /N between 3 and 333", self.run_lines("ImageFilter/N=335 gauss gk"))

    def test_more_analysis_operations(self) -> None:
        self.run_lines("Make/O/N=1000 gd = gnoise(1); Histogram/B={-4, 0.5, 16} gd, hh")
        self.assertEqual(self.printed("Print numpnts(hh), leftx(hh), deltax(hh)"), ["16  -4  0.5"])
        self.run_lines("Make/O data = {1,5,2,8,3}; Extract/O data, big, data > 2; Extract/INDX/O data, where, data > 2")
        np.testing.assert_array_equal(self.igor("big"), [5, 8, 3])
        np.testing.assert_array_equal(self.igor("where"), [1, 3, 4])
        self.run_lines("MakeIndex data, ix; Duplicate/O data, sorted; IndexSort ix, sorted")
        np.testing.assert_array_equal(self.igor("sorted"), [1, 2, 3, 5, 8])
        self.run_lines("Make/O/N=101 sw; SetScale/I x 0, 10, sw; sw = sin(x); FindLevels/Q sw, 0.5")
        self.assertEqual(self.igor("W_FindLevels").size, 4)
        self.assertEqual(
            self.printed("Make/O/N=201 pk; SetScale/I x -5, 5, pk; pk = exp(-x^2); FindPeak pk"),
            ["V_PeakLoc= 0; V_PeakVal= 1; V_PeakWidth= 1.41527;"],
        )
        self.run_lines("Make/O/N=(2,3) mt = p + 10*q; MatrixTranspose mt")
        self.assertEqual(self.igor("mt").shape, (3, 2))
        self.run_lines("Make/O/N=64 sig = sin(2*pi*4*p/64); FFT/MAG/DEST=spec sig")
        self.assertEqual(self.printed("Print numpnts(spec), WaveMax(spec), x2pnt(spec, 4/64)"), ["33  32  4"])
        # Without flags the wave itself becomes its (complex) transform.
        self.assertEqual(self.run_lines("FFT sig"), "")
        self.assertEqual(self.printed("Print numpnts(sig), WaveType(sig)"), ["33  3"])
        self.assertEqual(
            self.printed('SplitString/E="([a-z]+)([0-9]+)" "abc123", s1, s2; Print s1, s2, V_flag'),
            ["abc  123  2"],
        )
        self.assertIn("CurveFit operation is not available", self.run_lines("CurveFit gauss data"))

    def test_wavelist_takes_igors_options(self) -> None:
        # All but DIMS were ignored: "CMPLX:1" listed every wave.
        self.run_lines("SetDataFolder root:; NewDataFolder/S lists; Make/N=3 f32; Make/D/N=(3,4) d64; Make/C/N=3 cw")
        self.run_lines("Make/W/U/N=10 u16; Make/B/N=(2,2,5) i8; Make/I/N=1 i32; Make/L/N=1 i64")
        for options, names in (
            ("", "f32 d64 cw u16 i8 i32 i64 "),
            ("DIMS:2", "d64 "),
            ("CMPLX:1", "cw "),
            ("SP:1", "f32 cw "),
            ("DP:1", "d64 "),
            ("WORD:1", "u16 "),
            ("BYTE:1,UNSIGNED:0", "i8 "),
            ("INTEGER:1", "i32 "),
            ("INT64:1", "i64 "),
            ("MINROWS:3,MAXROWS:9", "f32 d64 cw "),
            ("MINCOLS:3", "d64 "),
            ("MINLAYERS:5", "i8 "),
            ("MAXCOLS:0,SP:0", "u16 i32 i64 "),
            ("TEXT:1", ""),
        ):
            with self.subTest(options=options):
                self.assertEqual(self.printed(f'Print WaveList("*", " ", "{options}")'), [names])
        for options in ("WIN:", "WIN:Graph0", "SIZE:3", "DIMS:many"):
            with self.subTest(options=options):
                self.assertIn(f"the option {options} is not", self.run_lines(f'Print WaveList("*", ";", "{options}")'))

    def test_poissonnoise_gives_nan_where_there_is_no_mean(self) -> None:
        # One NaN pixel stopped the whole image: "lam value too large".
        self.run_lines("Make/D/N=5 mean5 = {4, NaN, 0, -1, Inf}; Make/D/N=5 noisy")
        self.assertEqual(self.run_lines("noisy = poissonNoise(mean5)"), "")
        noisy = self.igor("noisy")
        np.testing.assert_array_equal(np.isnan(noisy), [False, True, False, True, True])
        self.assertEqual((noisy[0] % 1, noisy[2]), (0, 0))
        # The random numbers are those of before.
        self.run_lines("SetRandomSeed 3; Make/O/D/N=4 noisy = poissonNoise(p + 1)")
        seed = int.from_bytes(np.float64(3).tobytes(), "little")
        np.testing.assert_array_equal(self.igor("noisy"), np.random.default_rng(seed).poisson([1.0, 2, 3, 4]))

    def test_interpolation_functions_name_the_wave_they_need(self) -> None:
        self.run_lines("Make/N=(3,3,2) vol = r; Make/N=(3,3,2,2) four = s")
        self.assertEqual(self.printed("Print Interp3D(vol, 1, 1, 0.5)"), ["0.5"])
        self.assertIn("Interp3D needs a 3D wave ('four' has 4", self.run_lines("Print Interp3D(four, 0, 0, 0)"))
        self.assertIn("Interp2D needs a 2D wave ('vol' has 3", self.run_lines("Print Interp2D(vol, 0, 0)"))

    def test_integrate_takes_the_edges_of_the_bins(self) -> None:
        # With N+1 edges the last bin had the width of the one before: 110.
        self.run_lines("Make/D counts = {10, 20, 30}, edges = {0, 1, 3, 6}, starts = {0, 1, 3}")
        self.run_lines("Integrate counts /X=edges /D=total; Integrate counts /X=starts /D=without")
        self.run_lines("Integrate/METH=2 counts /X=edges /D=steps; Integrate/T counts /X=edges /D=area")
        np.testing.assert_array_equal(self.igor("total"), [10, 50, 140])
        np.testing.assert_array_equal(self.igor("without"), [10, 50, 110])  # as before
        np.testing.assert_array_equal(self.igor("steps"), [0, 10, 50, 140])
        np.testing.assert_array_equal(self.igor("area"), [0, 15, 65])  # by points: N of them

    def test_dim_minus_1_takes_the_whole_wave(self) -> None:
        # Igor: "d = -1: Treats entire wave as 1D"; it was taken for rows.
        self.run_lines("Make/D/N=(3,2) m = (p + 3*q)^2; Duplicate m, i, d, rows")
        self.run_lines("Integrate/P/DIM=-1 i; Differentiate/P/METH=1/EP=1/DIM=-1 d; Integrate/P rows")
        np.testing.assert_array_equal(self.igor("i").ravel(order="F"), [0, 1, 5, 14, 30, 55])
        np.testing.assert_array_equal(self.igor("d").ravel(order="F"), [1, 3, 5, 7, 9, 9])
        np.testing.assert_array_equal(self.igor("rows").ravel(order="F"), [0, 1, 5, 9, 25, 50])
        self.assertIn("give the dimension", self.run_lines("Integrate/METH=2/DIM=-1 m"))

    def test_numbers_of_points_that_do_not_exist(self) -> None:
        self.run_lines("Make/D/N=4 w4 = p; w4[*] = 9")  # it set the first point
        np.testing.assert_array_equal(self.igor("w4"), [0, 1, 2, 9])
        # -1 was the last row, column, pixel or layer.
        self.run_lines("Make/D/N=(4,3,2) vol = p + 10*q + 100*r; Duplicate vol, same")
        for command, message in (
            ("ImageTransform/G=-1 getRow vol", "no row -1"),
            ("ImageTransform/G=3 getCol vol", "no column 3"),
            ("ImageTransform/BEAM={1,-1} getBeam vol", "no column -1"),
            ("ImageTransform/BEAM={4,0} getBeam vol", "no row 4"),
            ("ImageTransform/O/P=-1 removeZplane vol", "no layer -1"),
            ("ImageTransform/O/P=-1 flipRows vol", "no layer -1"),
            ("ImageTransform/O/P=2 flipCols vol", "no layer 2"),
        ):
            with self.subTest(command=command):
                self.assertIn(f"'vol' has {message}", self.run_lines(command))
        np.testing.assert_array_equal(self.igor("vol"), self.igor("same"))

    def test_setscale_takes_units_from_a_function(self) -> None:
        self.run_lines('Make/N=3 a, b; SetScale/P x 700, 2, "eV", a')
        self.assertEqual(self.run_lines("SetScale/P x DimOffset(a,0), DimDelta(a,0), WaveUnits(a,0), b"), "")
        self.assertEqual(self.printed("Print pnt2x(b, 2), WaveUnits(b, 0)"), ["704  eV"])

    def test_rename_can_change_the_case(self) -> None:
        self.run_lines("Make/N=3 sample, other")
        self.assertEqual(self.run_lines("Rename sample, Sample"), "")
        self.assertEqual(self.item("Sample").name, "Sample")
        self.assertIn("already exists", self.run_lines("Rename other, SAMPLE"))

    def test_an_overwritten_image_loses_its_note(self) -> None:
        # It kept it with the new data; a profile did not.
        for size in ("(2,2)", "2"):
            with self.subTest(size=size):
                self.run_lines(f"Make/O/N={size} a = 1, b = 2", 'Note b, "XMCD at 706 eV"', "b = b * 2")
                self.assertEqual(self.printed("Print note(b)"), ["XMCD at 706 eV"])
                self.run_lines("Duplicate/O a, b")
                self.assertEqual(self.printed("Print strlen(note(b))"), ["0"])
                self.run_lines('Note a, "clean"; Duplicate/O a, b')
                self.assertEqual(self.printed("Print note(b)"), ["clean"])
                self.run_lines(f"Make/O/N={size} b = 3")
                self.assertEqual(self.printed("Print strlen(note(b))"), ["0"])
                self.run_lines("Undo")  # and has it again
                self.assertEqual(self.printed("Print note(b), b[0][0]"), ["clean  1"])

    def test_execute_does_what_the_typed_line_does(self) -> None:
        # Waves looked up by one command were remembered for the next ones.
        for line in (
            "Print a; KillWaves a; Make/N=2 a = 7; Print a",
            "Print a; Redimension/N=(2,2) a; Print a",
            "Print a; Rename a, old; Rename b, a; Print a",
            "Make/N=6 big = a; Print big",  # its warning once, and at its place
        ):
            with self.subTest(line=line):
                outputs = []
                for command in (line, f'Execute "{line}"'):
                    self.run_lines("KillWaves/Z a, b, old, big; Make/N=4 a = p, b = 10 + p")
                    outputs.append(self.run_lines(command))
                self.assertEqual(outputs[1], outputs[0])
        # /Z: no error stops the line, and V_flag is 0 when there was none.
        self.assertEqual(self.printed('Execute/Z "KillWaves nosuch"; Print V_flag'), ["1"])
        self.assertEqual(self.printed('Execute/Z "Print 2"; Print V_flag'), ["2", "0"])
        self.assertEqual(self.printed('Execute/Z "bad syntax (("; Print 5, V_flag'), ["5  1"])
        self.assertEqual(self.printed('Execute/Z "Print 1\\rPrint nosuch\\rPrint 3"; Print V_flag'), ["1", "1"])
        self.assertIn("no wave named 'nosuch'", self.run_lines('Execute "KillWaves nosuch"; Print 5'))

    def test_commands_display_and_errors(self) -> None:
        self.run_lines("Display w1, 'source [bin]'")
        self.assertEqual([item.name for item in self.shown], ["w1", "source [bin]"])
        self.assertIn("error: Display: no wave named 'nosuch'", self.run_lines("Display nosuch"))
        self.assertIn("text waves are not supported", self.run_lines("Make/T tw"))
        self.assertIn("dependency formulas", self.run_lines("w1 := 5"))
        self.assertIn("unknown name or symbol 'foo'", self.run_lines("Print foo + 1"))
        # The rest of a line stops at the first error, as in Igor.
        self.run_lines("Make/O/N=2 first = 1; Print nosuch; Make/O/N=2 second = 1")
        names = [item.name for item in self.experiment.items()]
        self.assertIn("first", names)
        self.assertNotIn("second", names)
        listing = self.run_lines("Commands")
        self.assertIn("Make [/O /N=", listing)
        self.assertIn("sum(waveName", listing)

    def test_pyathina_extras(self) -> None:
        # A new name assigned wave data makes a wave with the first source's
        # scaling; command syntax of athina operations changes the wave.
        self.run_lines('SetScale/P x 100, 2, "um", w1; xmcd = (w1 - 1) / (w1 + 1)')
        self.assertEqual(self.printed("Print DimOffset(xmcd, 0), WaveUnits(xmcd, 0)"), ["100  um"])
        self.run_lines("w2 = Bin(w1, 2)", "Bin w1, 2")
        self.assertEqual(self.wave("w1").shape, (2, 1, 2))
        self.assertEqual(self.wave("w2").shape, (2, 1, 2))
        self.run_lines("Undo")
        self.assertEqual(self.wave("w1").shape, (2, 3, 4))
        self.assertEqual(self.printed("Print np.mean(w1), w1.xr.dims[0]"), ["11.5  z"])
        self.assertIn("source [bin]  (as source_bin)", self.run_lines("ls"))
        self.assertEqual(self.printed("Print source_bin[0][0][0], 'source [bin]'[0][0][0]"), ["1  1"])

    def test_an_operation_that_refuses_a_wave_changes_none(self) -> None:
        """Sort had sorted the key and the waves before the short one; the
        command typed again left the others beside a sorted key."""
        self.run_lines(
            "Make/O energy={705,701,703}, signal={350,10,30}, reference={5,1,3}, short={1,2}, order={2,1,0}",
            "Make/O/N=(3,4) image2=p+q*q; w=z*p; Make/O/C/N=3 pairs=cmplx(p,1)",
        )
        names = ("energy", "signal", "reference", "short", "image2", "w")
        before = {name: self.wave(name).copy() for name in names}
        for line in (
            "Sort energy, energy, signal, short, reference", "IndexSort order, signal, short",
            "Unwrap 360, signal, image2", "Unwrap 360, signal, pairs", "Reverse/DIM=1 image2, signal",
            "Reverse signal, reference/D=:nofolder:x", "Differentiate/DIM=1 image2, signal",
            "Integrate signal, image2/X=short", "Smooth/DIM=2 1, w, image2",
            "Reverse/P signal/D=turned, short/D=:nofolder:x", "SetScale/P z, 5, 2, w, signal",
        ):
            with self.subTest(line):
                steps = self.console.steps_made
                self.assertIn("error", self.run_lines(line))
                self.assertEqual(self.console.steps_made, steps)  # nothing for Undo
                for name in names:
                    np.testing.assert_array_equal(self.wave(name), before[name], name)
                np.testing.assert_array_equal(self.item("w").stack.z_coords, [700.0, 701.0])
        self.assertEqual(self.run_lines("Sort energy, energy, signal, reference"), "")
        for name, right in (("energy", [701, 703, 705]), ("signal", [10, 30, 350]), ("reference", [1, 3, 5])):
            np.testing.assert_array_equal(self.wave(name), right)

    def test_a_backup_among_the_waves_is_refused_before_any_changes(self) -> None:
        self.run_lines("Make/O key={3,1,2}, signal={3,1,2}, kept={3,1,2}")
        self.item("kept").kind = "backup"
        for line in ("Sort key, signal, kept", "Reverse signal, key/D=kept", "Smooth 1, kept", "Reverse signal/D=new, key/D=kept"):
            with self.subTest(line):
                steps = self.console.steps_made
                self.assertIn("is a backup", self.run_lines(line))
                self.assertEqual(self.console.steps_made, steps)
                self.assertNotIn("new", [item.name for item in self.experiment.items()])
                for name in ("signal", "kept"):
                    np.testing.assert_array_equal(self.wave(name), [3, 1, 2])

    def test_no_memory_for_a_later_wave_changes_none(self) -> None:
        from pyathina import igor_operations

        self.run_lines("Make/O/N=9 one=p, two=p*p")
        real, calls = igor_operations._binomial, []

        def second(*args):
            calls.append(1)
            if len(calls) == 2:
                raise MemoryError("Unable to allocate 1 GiB")
            return real(*args)

        with mock.patch.object(igor_operations, "_binomial", second):
            self.assertIn("Unable to allocate", self.run_lines("Smooth 2, one, two"))
        np.testing.assert_array_equal(self.wave("one"), np.arange(9.0))
        self.assertEqual(self.run_lines("Smooth 2, one, two"), "")
        np.testing.assert_allclose(self.wave("two")[2:7], np.arange(2.0, 7.0) ** 2 + 1)

    def test_several_waves_each_with_its_destination(self) -> None:
        """The comma after /D=dest was taken with the flag: only the last
        wave could have one. A later wave may be made from an earlier result."""
        self.run_lines("Make/O/D/N=9 curve=p^2, slope=77, bend=77", "Differentiate curve/D=slope, slope/D=bend")
        np.testing.assert_allclose(self.wave("slope")[1:8], 2.0 * np.arange(1, 8))
        np.testing.assert_allclose(self.wave("bend")[2:7], 2.0)

    def test_the_running_median_of_an_empty_wave_is_empty(self) -> None:
        self.assertEqual(self.run_lines("Make/O/N=0 none; Smooth/M=0 3, none"), "")
        self.assertEqual(self.wave("none").size, 0)

    def test_python_mode_is_plain_python_and_variables_survive_switching(self) -> None:
        self.console.set_mode("python")
        self.run_lines("y = 5", "text = 'x'", "power = 2 ^ 3")
        self.assertEqual([self.console.locals[n] for n in ("y", "text", "power")], [5, "x", 1])
        self.assertIn("SyntaxError", self.run_lines("Make/O w"))
        self.console.set_mode("igor")
        self.run_lines("w = x + 10*y", 'Variable shared = 7; String note1 = "hi"')
        self.assertEqual(self.wave("w")[0, 2, 0], 20)
        self.console.set_mode("python")
        self.assertEqual(self.console.locals["y"], 5)
        self.assertEqual((self.console.locals["shared"], self.console.locals["note1"]), (7.0, "hi"))


class DriftAfterMoreLayersTests(unittest.TestCase):
    def test_more_layers_after_a_correction_nothing_is_saved(self) -> None:
        """A drift corrected stack that got more layers in the console, and
        was corrected again: the saved drift was the small rest alone, as it
        was after Append in the windows."""
        from scipy.ndimage import gaussian_filter, shift as nd_shift

        from pyathina.drift import saved_drift_in
        from pyathina.image_operations import DRIFT_NOT_KNOWN

        image = np.zeros((48, 56))
        for y, x in ((10, 12), (14, 40), (30, 20), (36, 44), (24, 30)):
            image[y - 2 : y + 3, x - 2 : x + 3] = 1.0
        image = gaussian_filter(image, 1.0) + 0.1
        data = np.stack([nd_shift(image, step, order=1, mode="nearest") for step in ((0, 0), (2, -3), (-3, 4))])

        def after(*lines: str, name: str = "w") -> tuple:
            experiment = Experiment()
            experiment.add_stack(ImageStack(data.copy(), name="w"))
            session = PyAthinaSession(experiment)
            consoles = {mode: WaveConsole(session, mode=mode) for mode in ("python", "igor")}
            stream = StringIO()
            with redirect_stdout(stream), redirect_stderr(stream):
                for line in lines:
                    consoles["python" if "Drift(" in line else "igor"].push(line)
            self.assertNotIn("rror", stream.getvalue())
            stack = next(item for item in experiment.items() if item.name == name).stack
            attrs = stack.data_array.attrs
            return saved_drift_in(attrs, stack.data.shape), bool(attrs.get(DRIFT_NOT_KNOWN))

        fill = "w[][][3] = w[p][q][0]"
        for name, more in (
            ("w", ("InsertPoints/M=2 3, 1, w", fill)),
            ("w", ("Redimension/N=(-1,-1,4) w", fill)),
            ("both", ("Concatenate/NP=2 {w, w}, both",)),
        ):
            with self.subTest(more[0]):
                self.assertEqual(after("w = Drift(w)", *more, f"{name} = Drift({name})", name=name), (None, True))
                saved, marked = after(*more, f"{name} = Drift({name})", name=name)  # no correction before: all is saved
                self.assertEqual((len(saved["shifts_yx"]), marked), (4 if name == "w" else 6, False))
        # One image of them is an image of its own.
        self.assertEqual(after("w = Drift(w)", "Redimension/N=(-1,-1,1) w"), (None, False))


class WaveTextTests(unittest.TestCase):
    def test_the_ends_of_an_axis_are_those_it_has(self) -> None:
        energy = np.linspace(706.95, 719.95, 131)  # was 707…720 eV
        data = xr.DataArray(np.zeros(131), dims=("energy",), coords={"energy": energy})
        data.coords["energy"].attrs["units"] = "eV"
        self.assertIn("[706.95…719.95 eV]", repr(Wave(data)))


if __name__ == "__main__":
    unittest.main()
