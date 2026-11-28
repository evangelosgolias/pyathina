from __future__ import annotations

import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyAthina.experiment import Experiment
from pyAthina.models import ImageStack
from pyAthina.scripting import SCRIPT_OPERATION_METADATA_KEY, PyAthinaSession
from pyAthina.wave_console import (
    Wave,
    WaveConsole,
    translate_command_line,
    wave_alias,
)


class WaveConsoleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.w1 = self.experiment.add_stack(
            ImageStack(np.arange(24.0).reshape(2, 3, 4), name="w1")
        )
        self.ones = self.experiment.add_stack(
            ImageStack(np.ones((2, 3, 4)), name="source [bin]")
        )
        self.changed = []
        self.session = PyAthinaSession(
            self.experiment, changed=self.changed.append
        )
        self.console = WaveConsole(self.session)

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

    def test_waves_by_name_and_new_wave_from_arithmetic(self) -> None:
        output = self.run_lines("w3 = (w1 - source_bin) * 2")
        self.assertEqual(output, "")
        np.testing.assert_array_equal(
            self.wave("w3"), (np.arange(24.0).reshape(2, 3, 4) - 1) * 2
        )
        # Sources stay as they were.
        np.testing.assert_array_equal(self.wave("w1"), np.arange(24.0).reshape(2, 3, 4))
        item = next(item for item in self.experiment.items() if item.name == "w3")
        record = item.metadata[SCRIPT_OPERATION_METADATA_KEY]
        self.assertEqual(record["parameters"]["command"], "w3 = (w1 - source_bin) * 2")
        self.assertEqual(
            {source["name"] for source in record["sources"]},
            {"w1", "source [bin]"},
        )

    def test_assignment_to_an_existing_wave_changes_it_and_undo_reverts(self) -> None:
        original = self.wave("w1").copy()
        self.run_lines("w1 *= 2")
        np.testing.assert_array_equal(self.wave("w1"), original * 2)
        self.run_lines("w1[0, 0, 0] = -5")
        self.assertEqual(self.wave("w1")[0, 0, 0], -5)
        self.run_lines("w1 = 7")
        self.assertTrue(np.all(self.wave("w1") == 7))
        self.run_lines("Undo", "Undo")
        np.testing.assert_array_equal(self.wave("w1"), original * 2)
        self.run_lines("Undo")
        np.testing.assert_array_equal(self.wave("w1"), original)
        self.assertIn("Nothing to undo", self.run_lines("Undo"))
        # Same dataset, values changed in place.
        self.assertEqual(len(self.experiment), 2)

    def test_command_syntax_transforms_in_place_and_call_syntax_makes_new(self) -> None:
        self.run_lines("w2 = Bin(w1, 2)")
        self.assertEqual(self.wave("w2").shape, (2, 1, 2))
        self.assertEqual(self.wave("w1").shape, (2, 3, 4))
        self.run_lines("Bin w1, 2")
        self.assertEqual(self.wave("w1").shape, (2, 1, 2))
        before = self.wave("source [bin]") * 0 + np.arange(4.0)
        self.run_lines("source_bin = source_bin * np.arange(4.0)")
        np.testing.assert_array_equal(self.wave("source [bin]"), before)
        self.run_lines("Smooth 3, source_bin")  # Igor argument order
        smoothed = self.wave("source [bin]")
        self.assertEqual(smoothed.shape, (2, 3, 4))
        self.assertFalse(np.array_equal(smoothed, before))

    def test_translate_command_line(self) -> None:
        commands = self.console.commands
        self.assertEqual(translate_command_line("Smooth w1, 5", commands), "w1 = Smooth(w1, 5)")
        self.assertEqual(translate_command_line("  display w1, w2", commands), "  Display(w1, w2)")
        self.assertEqual(
            translate_command_line("Duplicate w1, w2", commands),
            "Duplicate(w1, 'w2')",
        )
        self.assertEqual(translate_command_line("cd ..", commands), "SetDataFolder('..')")
        self.assertEqual(translate_command_line("ls", commands), "WaveList()")
        self.assertEqual(translate_command_line("print x", commands), "Print(x)")
        # Plain Python is left alone.
        for line in ("Smooth(w1, 5)", "x = Bin(w1)", "w1 * 2", "Display = 3"):
            self.assertEqual(translate_command_line(line, commands), line)

    def test_waves_from_other_folders_and_liberal_names(self) -> None:
        self.assertEqual(wave_alias("source [bin]"), "source_bin")
        self.assertEqual(wave_alias("12 scan"), "w_12_scan")
        self.run_lines("NewDataFolder sub", "cd sub")
        output = self.run_lines("w1")
        self.assertIn("NameError", output)
        self.run_lines("copy = W('root:w1') + 1", "cd ..")
        sub = next(folder for folder in self.experiment.folders() if folder.name == "sub")
        self.assertEqual([item.name for item in self.experiment.items(sub.folder_id)], ["copy"])
        self.assertEqual(self.console.locals["GetDataFolder"](), "root")

    def test_duplicate_rename_kill_and_undo(self) -> None:
        self.run_lines("Duplicate w1, w1_copy", "Rename w1_copy, 'renamed'")
        self.assertIn("renamed", [item.name for item in self.experiment.items()])
        self.run_lines("KillWaves renamed")
        self.assertNotIn("renamed", [item.name for item in self.experiment.items()])
        self.run_lines("Undo")
        self.assertIn("renamed", [item.name for item in self.experiment.items()])
        self.run_lines("Undo", "Undo")
        self.assertEqual(len(self.experiment), 2)

    def test_pointwise_arithmetic_ignores_different_axis_values(self) -> None:
        other = ImageStack(np.ones((2, 3, 4)), name="shifted")
        other.data_array = other.data_array.assign_coords(z=[700.0, 701.0])
        self.experiment.add_stack(other)
        self.run_lines("diff = w1 - shifted")
        np.testing.assert_array_equal(
            self.wave("diff"), np.arange(24.0).reshape(2, 3, 4) - 1
        )

    def test_numbers_profiles_and_plain_variables(self) -> None:
        output = self.run_lines("mean(w1)", "WaveMax(w1)", "np.mean(w1)")
        self.assertIn("11.5", output)
        self.assertIn("23.0", output)
        self.run_lines("spectrum = w1.mean(('y', 'x'))", "_tmp = w1 * 0", "n = 3")
        self.assertEqual(self.wave("spectrum").shape, (2,))
        names = [item.name for item in self.experiment.items()]
        self.assertNotIn("_tmp", names)
        self.assertNotIn("n", names)
        self.assertEqual(self.console.locals["n"], 3)
        self.assertIsInstance(self.console.locals["w1"], Wave)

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
        float_item = self.experiment.get(self.w1.item_id)
        self.run_lines("w1[0, 0, 0] = 3")
        self.assertEqual(float_item.stack.data.dtype, np.float64)  # unchanged

    def test_display_asks_the_gui(self) -> None:
        shown = []
        self.session.display_requested = shown.append
        self.run_lines("Display w1, source_bin")
        self.assertEqual([item.name for item in shown], ["w1", "source [bin]"])
        output = self.run_lines("Display w1 + 1")
        self.assertIn("not stored yet", output)

    def test_console_window_runs_wave_commands(self) -> None:
        from PyQt6.QtWidgets import QApplication

        from pyAthina.scripting_ui import PythonConsoleWindow

        app = QApplication.instance() or QApplication([])
        type(self)._app = app  # keep the application alive
        window = PythonConsoleWindow(self.session)
        self.addCleanup(window.deleteLater)
        window.input.setText("w5 = w1 + 1")
        window.execute_current()
        window.input.setText("ls")
        window.execute_current()
        self.assertIn("w5", window.output.toPlainText())
        np.testing.assert_array_equal(
            self.wave("w5"), np.arange(24.0).reshape(2, 3, 4) + 1
        )
        window._recall_history(-1)
        self.assertEqual(window.input.text(), "ls")
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
