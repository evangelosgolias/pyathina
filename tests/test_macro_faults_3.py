"""Faults that a third round of reviews found in the macros, From History, the
drift commands and Zero in ROI before their release (2026-12-24)."""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import tifffile
import xarray as xr
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from pyathina import drift
from pyathina.history_macro import NothingToWrite, compared, written
from pyathina.image_frame import image_frame
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.source_files import source_data_paths
from pyathina.xmcd import factor_for_zero, factors_for_zero
from tests import test_history_macro as history
from tests import test_macro_faults_2 as faults
from tests import test_xmcd_zero_region as zero
from tests.test_console_steps import SHIFTS, _Console, frames, stack_of
from tests.test_macro_windows import MacroCase


class HistoryTests(history._Written, unittest.TestCase):
    """A macro that says nothing gives the same numbers; else it says what it
    leaves out."""

    setUp = history.ConsoleTests.setUp
    line = history.ConsoleTests.line
    item = history.ConsoleTests.item
    file = history.ConsoleTests.file

    def loaded(self, *lines: str) -> None:
        self.line(f"w = Load({self.file('plus')})")
        for line in lines:
            self.line(line)

    def refused(self, name: str, why: str) -> None:
        with self.assertRaisesRegex(NothingToWrite, why):
            self.macro_of(self.item(name))

    def test_a_dataset_and_what_was_made_of_it(self) -> None:
        self.loaded("b = Drift(w)", "diff = b - w", "s = Smooth(w, 15)", "r = s / w", "s -= w")
        for name in ("diff", "r", "s"):
            for from_files in (True, False):
                self.assert_does_the_same(self.item(name), from_files=from_files)

    def test_a_raw_dataset_stays_as_it_was_given(self) -> None:
        self.loaded("n = Normalise(w, Average(w))", "a = Average(w)", "m = Normalise(Drift(w), a)")
        for name in ("n", "m"):
            self.assert_does_the_same(self.item(name), from_files=False)

    def test_several_lines_typed_together_are_left_out(self) -> None:
        self.loaded("w = w - 100; w = w / 2")
        self.refused("w", "several lines typed together")
        self.loaded("w -= 100; w /= 2")
        self.refused("w", "several lines typed together")
        self.loaded("for _l in w: _l -= _l.mean()\n")
        self.refused("w", "a line that athina cannot follow")

    def test_a_line_run_twice(self) -> None:
        self.loaded("w = Smooth(w, 5)", "w = Smooth(w, 5)", "w /= 2", "w /= 2")
        text = self.assert_does_the_same(self.item("w")).text
        self.assertEqual((text.count("Smooth(stack, 5)"), text.count("/= 2")), (2, 2))

    def test_lines_of_igor_mode(self) -> None:
        for line, why in (("w[3][4][0] = 0", "Igor mode"), ("w = w^2", "Igor mode"), ("w = w / 2", "")):
            self.loaded()
            self.console.run_igor_line(line)
            if why:
                self.refused("w", why)
            else:
                self.assert_does_the_same(self.item("w"))

    def test_some_layers_of_a_series(self) -> None:
        for number in range(6):
            tifffile.imwrite(self.folder / f"i{number}.tif", (frames()[number % 5] + number).astype(np.float32))
        files = [str(self.folder / f"i{number}.tif") for number in range(6)]
        for load in (repr(files), repr(str(self.folder / "i*.tif"))):
            for part in ("[1:4]", "[1]", "[-1]", "[[4, 1]]"):
                self.line(f"a = Load({load}){part}")
                self.line("b = a * 2")
                made = self.assert_does_the_same(self.item("b"))
                self.assertEqual([Path(file).name for file in made.given[0].files], [f"i{number}.tif" for number in range(6)])
            self.line(f"m = Average(Load({load})[2:5])")
            self.assert_does_the_same(self.item("m"))

    def test_an_image_without_layers(self) -> None:
        """A dataset w[2] is a stack of one layer; the macro's variable was an
        image, whose [0] is a row."""
        self.loaded("d = w[2]", "d[0] = d[0] * 2")
        made, same, _said = self.macro_of(self.item("d"))
        self.assertFalse(same)
        self.assertIn("a single image, which has no layers here", str(made.left_out[0]))
        self.loaded("d = w.mean('z')", "e = w - d[0]", "f = d - d.mean(axis=0)", "g = Smooth(d, 5)")
        self.refused("e", "it takes a part of a single image")
        self.assertIn("it counts the axes of a single image", str(self.macro_of(self.item("f"))[0].left_out[0]))
        self.assert_does_the_same(self.item("g"))
        self.loaded("d = np.clip(w, 900, 1100)", "e = d * 2", "f = Smooth(d, 5)", "g = MakeStack([d[:2], d[:2]])", "h = Smooth(np.round(np.select([w > 900], [w], 0)), 5)")
        for name in "efgh":
            self.assert_does_the_same(self.item(name))
        self.loaded("d = np.sort(w, axis=0)", "e = d * 2", "f = Smooth(d, 5)")
        self.assert_does_the_same(self.item("e"))
        self.assertIn("takes no array of numpy", str(self.macro_of(self.item("f"))[0].left_out[0]))

    def test_lines_that_a_macro_cannot_run_are_named(self) -> None:
        """They stopped it, and the window said nothing of them."""
        for lines, why in (
            (("d = np.gradient(w, axis=0)", "e = d[1]", "f = Smooth(e, 5)"), "Smooth takes no array of numpy"),
            (("d = np.sort(w, axis=0)", "f = MakeStack([d, d])"), "MakeStack takes no array of numpy"),
            (("d = np.stack([w[0], w[1]])", "e = d - d[0]", "f = Smooth(e, 5)"), "Smooth takes no array of numpy"),
            (("d = np.sort(w, axis=0)", "e = d[1]", "f = w - e[0]"), "it takes a part of a single image"),
            (("d = w[1]", "e = d * 2", "f = e.isel(z=0)"), "it takes a layer of a single image"),
        ):
            with self.subTest(line=lines[-1]):
                self.loaded(*lines)
                try:
                    said = [str(left) for left in self.macro_of(self.item("f"))[0].left_out]
                except NothingToWrite as nothing:
                    said = [str(nothing)]
                self.assertIn(why, said[-1])

    def test_loaded_anew_under_the_same_name(self) -> None:
        self.loaded("y = w * 1.0", f"d = Load({self.file('flat')})", "y = y - d", f"d = Load({self.file('minus')})", "y = y - d", "y = y - d")
        made = self.assert_does_the_same(self.item("y"))
        self.assertEqual(sorted(Path(one.files[0]).name for one in made.given), ["flat.tif", "minus.tif", "plus.tif"])

    def test_the_interpolation_and_a_raw_file_in_a_line(self) -> None:
        self.loaded("_d = 0.5", "b = Shift(w, _d, 1.25, order=3)")
        self.assertIn("order=3", self.macro_of(self.item("b"))[0].text)
        self.loaded(f"dark = Load({self.file('flat')})", f"b = w - Load({self.file('flat')})")
        self.assertIn("- stack_2", self.assert_does_the_same(self.item("b"), from_files=False).text)  # itself, not Load(stack_2)

    def test_what_check_calls_rounding(self) -> None:
        """One pixel divided by nearly nothing made a whole wrong layer pass."""
        values = np.random.default_rng(1).uniform(1000, 1100, (3, 20, 20))
        values[2, 5, 5] = 1e10
        item = self.experiment.add_stack(stack_of(values, "x"))
        ours = item.full_stack.data_array
        self.assertEqual(compared(item, ours * (1 + 1e-9))[0], True)
        self.assertEqual(compared(item, ours.astype(np.float32))[0], True)
        wrong = ours.copy(deep=True)
        wrong.data[0] -= 1000
        same, said = compared(item, wrong)
        self.assertFalse(same)
        self.assertIn("400 of 1200 values of x differ, by up to 1e+03", said)


class ButtonTests(history._Buttons):
    def test_scans_up_and_down(self) -> None:
        """Image Calculation pairs the layers by their energies."""
        first, second = self.load("a", frames()), self.load("b", frames()[::-1] * 0.8)
        for item, z in ((first, np.arange(700.0, 705.0)), (second, np.arange(704.0, 699.0, -1.0))):
            item.full_stack.data_array.coords["z"] = xr.DataArray(z, dims=("z",), attrs={"units": "eV"})
        dialog = MagicMock()
        dialog.source_ids.return_value = first.item_id, second.item_id
        dialog.expression.return_value = "w1 - w2"
        with patch("pyathina.app_xmcd.ImageCalculationDialog", return_value=dialog), patch("pyathina.app_xmcd.run_dialog", return_value=True):
            made = self.made_by(self.window.calculate_selected_image_expression, first, second)
        self.assertIn("Formula('w1 - w2', w1, w2)", written(self.experiment, made, self.words()).text)

    def test_a_large_drift_that_was_accepted(self) -> None:
        """The limit is a tenth of the image as it was then, not as it is now."""
        shifts = np.array([(0.0, 0.0), (0.0, 15.0), (0.0, 5.0), (0.0, 2.0), (0.0, 0.0)])
        item = self.load("w034", frames(shifts))
        with patch.object(self.window, "_accept_alignment_shifts", return_value=True):
            self.align(item, auto_roi=True)
        record = item.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["source_shape"], [5, 128, 128])


class DriftTests(_Console, unittest.TestCase):
    def chunks(self) -> ImageStack:
        chunks = np.stack([frames(), frames(SHIFTS * 0.5, seed=9)])
        first = drift.corrected(stack_of(chunks[0], "c"))
        attrs = {key: value for key, value in first.stack.data_array.attrs.items() if key in drift.DRIFT_KEYS}
        chunks[0] = first.stack.data
        stack = ImageStack.from_xarray(xr.DataArray(chunks, dims=("t", "z", "y", "x"), attrs=attrs), name="ts")
        stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "drift_correction", "chunks": [0]}]
        return stack

    def test_a_correction_is_not_applied_to_itself(self) -> None:
        self.experiment.add_stack(self.chunks(), name="ts")
        before = self.data("ts").copy()
        said = self.line("r = ApplyDrift(ts, ts)")
        self.assertIn("Chunk 0 has these corrections already", said)
        self.assertNotIn("before", said)
        np.testing.assert_array_equal(self.data("r")[0], before[0])
        self.assertGreater(float(np.abs(self.data("r")[1] - before[1]).max()), 50)
        # A chunk that took the first of two already gets it once more, which is said.
        twice = self.chunks()
        twice.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] += [
            {"operation": "apply_saved_drift_corrections", "chunks": [1], "chunk_left_as_it_was": 0},
            {"operation": "drift_correction", "chunks": [0]},
        ]
        self.experiment.add_stack(twice, name="twice")
        self.assertIn("Chunk 1 was moved by a drift correction before", self.line("again = ApplyDrift(twice, twice)"))
        self.experiment.add_stack(stack_of(frames(), "w"))
        self.line("a = Drift(w)")
        self.assertIn("a has these corrections already", self.line("b = ApplyDrift(a, a)"))
        self.assertIsNone(self.console.find_wave("b"))

    def test_4d_data_keep_what_moves_their_corrected_chunk_again(self) -> None:
        # They kept the corrections before ApplyDrift alone, a part of all.
        self.experiment.add_stack(self.chunks(), name="ts")
        self.experiment.add_stack(stack_of(frames(), "w"))
        shape = (5, 128, 128)
        saved = {}
        for name, line in (("ts", ""), ("a", "a = Drift(w)"), ("r", "r = ApplyDrift(ts, a)")):
            if line:
                self.line(line)
            attrs = self.console.find_wave(name).full_stack.data_array.attrs
            saved[name] = np.asarray(drift.saved_drift_in(attrs, shape)["shifts_yx"])
        np.testing.assert_allclose(saved["r"], saved["ts"] + saved["a"], atol=1e-4)

    def test_the_corrections_stay_known_after_arithmetic(self) -> None:
        self.experiment.add_stack(self.chunks(), name="ts")
        for line in ("ts = ts * 2", "ts -= 5"):
            self.line(line)
        self.line("one = Drift(ts[0])")
        saved = drift.saved_drift_in(self.console.find_wave("one").full_stack.data_array.attrs, (5, 128, 128))
        np.testing.assert_allclose(np.asarray(saved["shifts_yx"]), -SHIFTS, atol=0.15)
        # Another dataset in it, or a part written: not known, and said.
        self.line("ts[0] = ts[1]")
        self.line("two = Drift(ts[0])")
        self.assertIn("not all known", self.line("q = ApplyDrift(one, two)"))

    def test_energies_that_run_opposite_ways_are_told(self) -> None:
        self.experiment.add_stack(stack_of(frames(), "w", z=np.arange(700.0, 705.0), z_units="eV"))
        self.experiment.add_stack(stack_of(frames(), "p", z=np.arange(704.0, 699.0, -1.0), z_units="eV"))
        self.line("a = Drift(w)")
        self.assertIn("run opposite ways", self.line("b = ApplyDrift(p, a)"))
        self.assertEqual(self.line("c = ApplyDrift(w, a)"), "")

    def test_complex_values(self) -> None:
        self.experiment.add_stack(stack_of(frames() * (1 + 1j), "cx"))
        for line in ("b = Warp(cx, [[1, 0, 0], [0, 1, 0]])", "b = Edges(cx)"):
            self.assertIn("needs real values", self.line(line))
        self.assertIsNone(self.console.find_wave("b"))

    def test_how_an_image_lies_after_a_variable_of_python(self) -> None:
        stack = stack_of(frames(), "w")
        stack.data_array.attrs["user_metadata"] = {"FoVRot": {"value": 30.0, "units": "deg"}}
        self.experiment.add_stack(stack)
        self.line("_t = w.transpose('z', 'x', 'y')")
        self.line("y = RotateImage(_t, 10)")
        self.line("k = RotateImage(w, 10)")
        self.assertIsNone(image_frame(self.console.find_wave("y").full_stack))
        self.assertIsNotNone(image_frame(self.console.find_wave("k").full_stack))


class FilesTests(_Console, unittest.TestCase):
    def test_files_that_went_in_and_files_that_did_not(self) -> None:
        paths = [self.tiff(frames()[k:k + 1], f"i{k}.tif") for k in range(3)]
        self.experiment.add_stack(stack_of(frames(), "w"))
        self.experiment.add_stack(stack_of(frames(), "v"))

        def files(name: str) -> dict:
            parameters = faults.steps(self.console.find_wave(name))[-1]["parameters"]
            return {key: [Path(file).name for file in parameters[key]] for key in ("files", "files_read") if key in parameters}

        listed = repr([str(path) for path in paths])
        self.line(f"_s = Load({listed})")
        self.line("t = (_s / _s[0])[2]")
        self.assertEqual(files("t"), {"files": ["i0.tif", "i1.tif", "i2.tif"]})
        self.line("t = _s[2]")
        self.assertEqual(files("t"), {"files": ["i2.tif"]})
        # Through .xr, too; and not claimed by what never saw the file.
        dark = repr(str(paths[0]))
        self.line(f"a = w - Load({dark}).xr.mean().item()")
        self.assertEqual(files("a"), {"files_read": ["i0.tif"]})
        self.assertIn(paths[0].resolve(), source_data_paths(self.experiment))
        self.line(f"v[0] = Load({dark})[0] * 2; w[0] = 5")
        self.assertEqual((files("v"), files("w")), ({"files": ["i0.tif"]}, {}))


OWN = '''import enum
class Side(enum.Enum):
    LEFT = 1
    RIGHT = 2
def _one(a): return float(np.median(a, axis=0).sum())
def helper(stack):
    total = 0.0
    for k in range(10**7):
        total += _one(np.arange(6000.0).reshape(3, 2000))
    return stack
def off(stack, flat):
    flat -= 100
    stack -= 100
    return stack / flat
def side_of(stack, side: Side, place: ["up", "down"]): return stack * side.value
def place(stack, /, n=1, **options): return stack * n * options.get("more", 1)
def pick(numbers): return np.ones((2, 2)) * len(numbers)
def bad(stack):
    if stack.name == "b": raise ValueError("no")
    return stack * 2
def told_much(stack):
    print("Left out: one"); print("Left out: two"); print("last")
    return {"average": stack * 1, "factor": 1.034}
def drifts(stack): return Drift(stack)
def _aside(stack):
    return stack
'''


class RunTests(MacroCase):
    def setUp(self) -> None:
        super().setUp()
        self.window.macro_file.write(OWN)
        self.console = self.window._console_window().console

    line = faults.WindowTests.line
    state = faults.WindowTests.state
    dialog_of = faults.WindowTests.dialog_of

    def filled(self, **values) -> None:
        for name, value in values.items():
            self.add(name, np.full((2, 3, 4), float(value)))

    def test_every_dataset_stays_as_it_was(self) -> None:
        self.filled(w1=1100, w2=2100, flat=300)
        for line, made in (
            ("Run('off', w1, flat)", {"w1_off": 5.0}), ("Run('off', [w1, w2], flat)", {"w1_off_0": 5.0, "w2_off": 10.0}), ("x = off(w1, flat)", {"x": 5.0}),
        ):
            self.assertNotIn("Error", self.line(line))
            state = self.state()
            self.assertEqual((state["w1"], state["w2"], state["flat"]), (1100.0, 2100.0, 300.0), line)
            self.assertEqual({name: state[name] for name in made}, made)

    def test_a_dataset_read_beside_the_functions(self) -> None:
        self.filled(flat=2)
        self.window.macro_file.write("FLAT = W('flat')\ndef norm(stack): return stack / FLAT\n")
        self.assertIn('W("flat") belongs inside a function', self.line("Run('norm', flat)"))
        self.window.macro_file.write("def norm(stack): return stack / W('flat')\n")
        self.line("Run('norm', flat)")
        self.assertEqual(self.state()["flat_norm"], 1.0)

    def test_what_was_done_before_a_run_that_fails_stays(self) -> None:
        self.filled(a=1, b=2)
        self.line("if True:\n    x = a * 2\n    Run('bad', [a, b])\n")
        self.assertEqual(sorted(self.state()), ["a", "a_bad", "b", "x"])
        self.window.macro_file.write(OWN + "def outer(stack):\n    Run('bad', stack)\n    return stack\n")
        self.assertIn("Run is for the console", self.line("Run('outer', a)"))

    def test_a_run_of_the_line_is_written_as_its_own_call(self) -> None:
        self.filled(a=1, b=2, flat=300)
        self.line("Run('off', [a, b], flat)")
        record = faults.steps(self.console.find_wave("b_off"))[-1]
        self.assertEqual(record["parameters"]["command"], "off(b, flat)")

    def test_each_run_starts_in_the_same_folder(self) -> None:
        self.filled(a=1, b=2)
        self.window.macro_file.write("def fold(stack):\n    NewDataFolder('f' + stack.name)\n    SetDataFolder('f' + stack.name)\n    return stack * 1\n")
        self.line("Run('fold', [a, b])")
        experiment = self.window.experiment
        self.assertEqual(experiment.current_folder_id, experiment.root_folder_id)
        self.assertEqual(sorted(folder.name for folder in experiment.folders(experiment.root_folder_id)), ["fa", "fb"])

    def test_cancel_where_a_small_function_does_the_work(self) -> None:
        """Its last line has no next one: no window came, and athina stood still."""
        self.filled(a=1)

        def press() -> None:
            progress = self.window._macro_progress
            if progress is None or not progress.isVisible():
                QTimer.singleShot(50, press)
                return
            progress.request_stop()

        for run in (lambda: self.dialog_of("helper", accept=True), lambda: self.line("Run('helper', a)")):
            self.window.workspace.select_datasets([self.console.find_wave("a").item_id])
            QTimer.singleShot(50, press)
            begun = time.monotonic()
            run()
            self.assertLess(time.monotonic() - begun, 15)
            self.assertEqual(sorted(self.state()), ["a"])

    def test_to_console_writes_what_python_takes(self) -> None:
        self.filled(a=3)
        self.window.workspace.select_datasets([self.console.find_wave("a").item_id])
        calls = []

        def right(dialog) -> None:
            dialog.fields["side"].set_value(next(one for one in dialog.arguments if one.name == "side").choices[1])
            calls.append(dialog.call())

        self.dialog_of("side_of", right)
        self.assertEqual(calls, ["Run('side_of', a, side='RIGHT', place='up')"])
        self.line(calls[0])
        self.assertEqual(self.state()["a_side_of"], 6.0)
        self.line("Run('place', a, n=2, more=5)")
        self.assertEqual(self.state()["a_place"], 30.0)
        self.dialog_of("pick", lambda dialog: (dialog.fields["numbers"].box.setEditText("[1, 2, 3]"), calls.append(dialog.runs()), calls.append(dialog.call())))
        self.assertEqual((len(calls[1]), calls[1][0][1]["numbers"], calls[2]), (1, [1, 2, 3], "Run('pick', [1, 2, 3])"))
        self.line(calls[2])
        self.assertEqual(self.state()["pick_result"], 3.0)

    def test_the_commands_are_athinas_whatever_the_console_calls_so(self) -> None:
        self.filled(a=1)
        self.line("def Smooth(s): return s * 0 + 42")
        self.line("Average = 5")
        self.window.macro_file.write("def mine(stack): return Average(Smooth(stack, 3))\n")
        self.line("Run('mine', a)")
        self.assertEqual(self.state()["a_mine"], 1.0)

    def test_one_run_tells_all_it_printed(self) -> None:
        self.filled(a=1)
        self.window.workspace.select_datasets([self.console.find_wave("a").item_id])
        self.dialog_of("told_much", accept=True)
        shown = self.window.macro_results_windows[-1]
        text = " ".join(shown.table.topLevelItem(0).text(column) for column in range(3))
        self.assertIn("1.034", text)
        self.assertIn("Left out: one", text + shown.table.topLevelItem(0).toolTip(2))

    def test_the_note_under_the_arguments(self) -> None:
        self.filled(a=1, b=2)
        self.window.workspace.select_datasets([item.item_id for item in self.window.experiment.items()])
        notes = []
        self.dialog_of("bad", lambda dialog: notes.append(dialog.note.text()))
        self.dialog_of("drifts", lambda dialog: notes.append(dialog.note.text()))
        self.assertEqual(notes, ["One run for each dataset.", "One run for each dataset. A drift that looks too large is not applied but listed at the end."])

    def test_my_macros_runs_the_one_with_the_cursor(self) -> None:
        self.window.show_macros_window()
        window, ran = self.window.macros_window, []
        window._run = ran.append
        window.add_macro("Off", "def Off(x):\n    return x")  # (there is an "off")
        self.assertEqual(window.editor.textCursor().selectedText(), "Off")
        cursor = window.editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        window.editor.setTextCursor(cursor)
        window.editor.insertPlainText("\n\ndef third():\n    return 1")
        window.btn_run.click()  # at once
        window.go_to(OWN[: OWN.index("def _aside")].count("\n") + 2)
        window.btn_run.click()
        self.assertEqual(ran, ["third"])
        self.assertIn("Put the cursor into the macro", window.lbl_state.text())

    def test_the_text_typed_is_kept_when_the_file_is_loaded(self) -> None:
        self.window.show_macros_window()
        window = self.window.macros_window
        window.editor.setPlainText("def mine(): return 1\n")
        self.window.macro_file.path.write_text("def theirs(): return 1\n")
        with patch.object(window, "_mine_over_theirs", return_value=False):
            self.assertTrue(window.settle())
        self.assertEqual(self.window.macro_file.path.with_suffix(".py.mine").read_text(), "def mine(): return 1\n")

    def test_new_while_the_file_has_a_mistake(self) -> None:
        self.window.show_macros_window()
        window = self.window.macros_window
        window.editor.setPlainText("def my_macro(a): return (\n")
        window.new_macro()
        self.assertIn("def my_macro_2(", window.editor.toPlainText())


class AddTests(history._Buttons):
    opened = history.WindowTests.opened
    corrected = history.WindowTests.corrected

    def setUp(self) -> None:
        super().setUp()
        self.window.macro_file.write("def own(stack):\n    return stack * 2\n")
        self.dialogs: list = []

    def test_add_checks_first(self) -> None:
        self.corrected()
        accepted, asked = [], []

        def use(answer: str, result):
            def show(dialog) -> bool:
                dialog.accept = lambda: accepted.append(answer)
                dialog.context = type(dialog.context)(**{**vars(dialog.context), "check": lambda *_: result})

                def execute(box) -> int:
                    asked.append(box.informativeText())
                    next(button for button in box.buttons() if button.text().replace("&", "") == answer).click()
                    return 0

                with patch.object(QMessageBox, "exec", execute):
                    dialog.btn_add.click()
                return False
            return show

        self.opened(use("Cancel", (False, "Not the same: 5 of 9 values differ.")))
        self.opened(use("Add Anyway", (False, "Not the same: 5 of 9 values differ.")))
        self.opened(use("fine", (True, "The same.")))
        self.opened(use("stopped", (None, "Cancelled.")))
        self.assertEqual(accepted, ["Add Anyway", "fine"])
        self.assertEqual(len(asked), 2)
        self.assertIn("5 of 9 values differ", asked[0])

    def test_the_line_that_check_names(self) -> None:
        self.corrected()
        (self.folder / "w034.tif").write_bytes(b"no image")
        said = []
        self.opened(lambda dialog: [dialog.btn_check.click(), said.append(dialog.lbl_check.text()), said.append(dialog.text.toPlainText())] and False)
        line = int(said[0].partition("Line ")[2].partition(":")[0])
        self.assertIn("Load(file)", said[1].splitlines()[line - 1])

    def test_while_macros_py_has_a_mistake(self) -> None:
        self.corrected()
        self.window.macro_file.write("def drift_average(stack):\n    return (\n")
        said = []
        self.opened(lambda dialog: [said.append(dialog.edit_name.text()), dialog.btn_check.click(), said.append(dialog.lbl_check.text())] and False)
        self.assertEqual(said[0], "my_drift_average")
        self.assertIn("macros.py has a mistake in line 2: correct it first.", said[1])


class ZeroTests(zero.WindowTests):
    """Zero in ROI, with the window of its own tests."""

    def drag(self, begin: QPointF, end: QPointF, modifiers=Qt.KeyboardModifier.NoModifier, steps: int = 4) -> None:
        view = self.xmcd.viewer
        to_view = lambda point: view.mapFromScene(view.plot.vb.mapViewToScene(point))  # noqa: E731
        port = view.viewport()
        QTest.mousePress(port, Qt.MouseButton.LeftButton, modifiers, to_view(begin))
        for step in range(1, steps + 1):
            QTest.mouseMove(port, to_view(begin + (end - begin) * step / steps))
            QTest.qWait(5)
        QTest.mouseRelease(port, Qt.MouseButton.LeftButton, modifiers, to_view(end))
        QTest.qWait(60)

    def test_it_does_not_turn(self) -> None:
        self.xmcd.chk_zero.setChecked(True)
        self.assertFalse(self.xmcd._zero_roi.rotatable)

    def test_above_the_ordinary_roi_and_cut_at_the_border(self) -> None:
        window = self.xmcd
        window.resize(700, 700)
        window.show()
        QTest.qWait(50)
        window.viewer.show_roi(True)
        window.chk_zero.setChecked(True)
        roi, ordinary = window._zero_roi, tuple(window.viewer.roi.pos())
        middle = roi.pos() + roi.size() / 2
        x0, x1, y0, y1 = window._zero_bounds()
        self.drag(QPointF(*middle), QPointF(middle[0] + 0.1 * (x1 - x0), middle[1]))
        self.assertEqual(tuple(window.viewer.roi.pos()), ordinary)
        self.assertGreater(roi.pos()[0], middle[0] - 0.05 * (x1 - x0))
        # Pushed out: it stays whole. A corner over the border: cut there.
        size = tuple(roi.size())
        roi.setPos((x1 + 100, y1 + 100))
        np.testing.assert_allclose((*roi.size(), *(roi.pos() + roi.size())), (*size, x1, y1))
        roi.setPos((x0, y0))
        roi.setSize((10 * (x1 - x0), 0.5 * (y1 - y0)))
        np.testing.assert_allclose((*roi.pos(), *roi.size()), (x0, y0, x1 - x0, 0.5 * (y1 - y0)))

    def test_no_factor_is_not_recorded_as_one(self) -> None:
        window = self.xmcd
        window.chk_zero.setChecked(True)
        self.put(2, 5, 15, 40)
        found = window.factor
        window._w2_shifted = window._w2_shifted * 0.0
        window.recalculate()
        self.assertEqual((window.zero_record(), window.factor), ({}, found))
        self.assertTrue(window.lbl_stats.isVisibleTo(window))
        self.assertIn("The factor stays", window.lbl_stats.text())
        window._resample_w2()
        window.recalculate()
        self.assertEqual(window.zero_record(), {"zero_region_pixel": [2, 5, 15, 40]})
        self.assertFalse(window.lbl_stats.isVisibleTo(window))

    def test_repeated_pixels_do_not_count(self) -> None:
        window = self.xmcd
        window.chk_zero.setChecked(True)
        self.put(0, 5, 12, 40)
        window.spin_drift.setValue(6)
        window._w2_original.data_array.data[..., :1] *= 3  # what is repeated is no good value
        window.drift(0, 1)
        outside = window._outside_w2()
        self.assertEqual((int(outside.sum()), bool(outside[:, :6].all())), (6 * 60, True))
        self.assertEqual(window.zero_record()["zero_left_out"], 6 * 40)
        first = window._w1.data[0][5:45, 6:12].astype(float)
        second = np.asarray(window._w2_shifted[0])[5:45, 6:12]
        self.assertAlmostEqual(window.factor, float(first.mean() / second.mean()), delta=0.02)

    def test_very_small_factors_stay_exact(self) -> None:
        window = self.xmcd
        window._w2_original.data_array.data = window._w2_original.data_array.data * 1e9
        window._w2_original.data = window._w2_original.data_array.data
        window._resample_w2()
        window.chk_zero.setChecked(True)
        self.put(2, 5, 15, 40)
        found = window.factor
        self.assertAlmostEqual(found * 1e9, 1 / zero.FLUX, delta=5e-3)
        window.chk_zero.setChecked(False)
        self.assertEqual(window.factor, found)
        window.spin_factor.setValue(2.0)
        self.assertEqual(window.factor, 2.0)

    def test_made_where_the_image_is_seen(self) -> None:
        window = self.xmcd
        x0, x1, y0, y1 = window._zero_bounds()
        window.viewer.plot.vb.setRange(xRange=(x0, x0 + 0.25 * (x1 - x0)), yRange=(y0, y0 + 0.25 * (y1 - y0)), padding=0)
        window.chk_zero.setChecked(True)
        x, y, width, height = window.zero_region
        self.assertLess(x + width, 40)
        self.assertLess(y + height, 30)

    def test_the_arrow_keys_of_a_warped_image(self) -> None:
        window = self.xmcd
        turn = np.deg2rad(30)
        window._warp_matrix = np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0]])
        window.spin_drift.setValue(10)
        window.drift(0, 1)
        dy, dx = window._drift_yx
        np.testing.assert_allclose(window._warp_matrix[:, :2] @ (dx, dy), (10, 0), atol=1e-9)


class FactorTests(unittest.TestCase):
    def stack(self, values) -> ImageStack:
        return ImageStack.from_xarray(xr.DataArray(np.asarray(values, dtype=float), dims=("z", "y", "x")), name="w")

    def test_one_for_each_layer_and_none_from_noise(self) -> None:
        light = 1000.0 + np.arange(400.0).reshape(1, 20, 20)
        first, second = np.concatenate([light, light]), np.concatenate([light * 0.8, light * 1.25])
        np.testing.assert_allclose(factors_for_zero(self.stack(first), self.stack(second), (0, 0, 9, 9)), [1.25, 0.8])
        rng, refused = np.random.default_rng(3), 0
        for _ in range(60):
            dark = [self.stack(rng.normal(0, 5, (1, 40, 40))) for _two in range(2)]
            try:
                factor_for_zero(*dark, (0, 0, 40, 40))
            except ValueError as error:
                refused += 1
                self.assertRegex(str(error), "too little light|zero or negative")
        self.assertEqual(refused, 60)


# (Their tests run in the file that they are of.)
for _name in [name for name in dir(zero.WindowTests) if name.startswith("test_")]:
    if _name not in vars(ZeroTests):
        setattr(ZeroTests, _name, None)


if __name__ == "__main__":
    unittest.main()
