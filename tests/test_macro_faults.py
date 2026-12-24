"""Faults found in the macros and the console's new
commands before their release (2026-12-23): each has a test here."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path, PurePath
from unittest.mock import patch

import h5py
import numpy as np
from PyQt6.QtGui import QTextCursor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import app_macros, drift
from pyathina.console_steps import Stopped
from pyathina.experiment import DRAWING_METADATA_KEY, Experiment
from pyathina.image_frame import image_frame_record
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, layers_known
from pyathina.macros import Dataset, MacroFile, arguments_of, names_for, run, what_it_uses
from pyathina.project_io import save_experiment_hdf5
from pyathina.scripting import PyAthinaSession
from pyathina.source_files import source_data_paths
from pyathina.wave_console import WaveConsole
from tests.test_console_steps import SHIFTS, _Console, frames, stack_of
from tests.test_macro_windows import TEXT, MacroCase


def steps(item) -> list[dict]:
    data = item.full_stack.data_array if item.full_stack is not None else item.profile
    return data.attrs[IMAGE_OPERATIONS_METADATA_KEY]


class FilesTests(_Console, unittest.TestCase):
    """What came from which file."""

    def setUp(self) -> None:
        super().setUp()
        values = frames()
        self.plus = self.tiff(values, "b_plus.tif")
        self.minus = self.tiff(values * 0.8, "a_minus.tif")

    def item(self, name: str):
        found = self.console.find_wave(name)
        self.assertIsNotNone(found, name)
        return found

    def test_a_typed_list_keeps_its_order_and_the_sign_of_an_xmcd(self) -> None:
        one = [self.tiff(frames()[:1] * factor, name) for name, factor in (("z_plus.tif", 1.1), ("a_minus1.tif", 0.9))]
        self.line(f"s = Load({[str(path) for path in one]!r})")
        self.line("x = XMCD(s[:1], s[1:])")
        np.testing.assert_allclose(self.data("x"), 0.1, atol=1e-6)
        self.assertEqual(steps(self.item("s"))[-1]["parameters"]["files"], [str(path) for path in one])

    def test_no_result_lets_its_raw_file_be_written_over(self) -> None:
        for line in (
            f"s = Spectrum(Load({str(self.plus)!r}))",
            f"m = XMCD(Load({str(self.plus)!r}), Load({str(self.minus)!r}))",
            f"_r = Load({str(self.plus)!r})",
        ):
            self.line(line)
        paths = {path.name for path in source_data_paths(self.experiment)}
        self.assertEqual(paths, {"b_plus.tif", "a_minus.tif"})
        before = self.plus.read_bytes()
        for wave in ("m", "_r"):
            self.assertIn("were loaded from it", self.line(f"Export({wave}, {str(self.plus)!r}, overwrite=True)"))
        self.line("KillWaves(s, m)")  # the wave alone knows it now
        self.assertIn("were loaded from it", self.line(f"Export(_r, {str(self.plus)!r}, overwrite=True)"))
        self.assertEqual(self.plus.read_bytes(), before)

    def test_every_result_names_the_files_it_was_made_of(self) -> None:
        plus, minus = str(self.plus), str(self.minus)
        self.line(f"_a = Load({plus!r})")
        self.line(f"_b = Load({minus!r})")
        self.line("x = XMCD(_a, _b)")
        self.line("f = (_a - _b) / (_a + _b)")
        self.line("n = Normalise(_a, _b)")
        self.line("p = Average(_a[1:3])")
        self.line("q = _a.max('z')")
        self.line("c = _a.copy()")
        self.line("c[0] = _b[0]")  # (this step took something from the other one)
        for name, files in (("x", [plus, minus]), ("f", [plus, minus]), ("n", [plus, minus]), ("p", [plus]), ("q", [plus]), ("c", [minus])):
            self.assertEqual(steps(self.item(name))[-1]["parameters"].get("files"), files, name)
        sources = steps(self.item("x"))[0]["sources"]
        self.assertEqual([sources[key]["system_path"] for key in ("w1", "w2")], [plus, minus])
        self.assertEqual(self.item("p").full_stack.source_path, plus)  # as Import notes it
        # A loop: each its own, not all that were read until then.
        self.line(f"for _f in {[plus, minus]!r}: Keep(Average(Load(_f)), 'k')")
        self.line("")
        kept = [item for item in self.experiment.items() if item.name.startswith("k")]
        self.assertEqual([steps(item)[-1]["parameters"]["files"] for item in kept], [[plus], [minus]])
        # Plain numbers of numpy do not say: what the line read stands there as that.
        self.line(f"d = np.median(np.asarray(Load({plus!r})), axis=0)")
        parameters = steps(self.item("d"))[-1]["parameters"]
        self.assertEqual((parameters.get("files"), parameters.get("files_read")), (None, [plus]))

    def test_several_hdf5_files_are_not_guessed_at(self) -> None:
        paths = []
        for number in range(2):
            paths.append(self.folder / f"scan_{number}.h5")
            with h5py.File(paths[-1], "w") as h5:
                h5["entry/sample/data"] = np.full((3, 8, 9), 5.0 + number)
                h5["entry/dark/data"] = np.zeros((6, 8, 9))
        pattern = str(self.folder / "scan_*.h5")
        self.assertIn("scan_0.h5 holds 2 images: say which one", self.line(f"w = Load({pattern!r})"))
        self.line(f"w = Load({pattern!r}, 'entry/sample/data')")
        np.testing.assert_array_equal(self.data("w")[:, 0, 0], [5, 5, 5, 6, 6, 6])
        self.assertIn("say which", self.line(f"Load({pattern!r}, 'data')"))  # both end so
        save_experiment_hdf5(self.experiment, self.folder / "exp1.h5")
        save_experiment_hdf5(self.experiment, self.folder / "exp2.h5")
        both = [str(self.folder / f"exp{number}.h5") for number in (1, 2)]
        self.assertIn("is an athina experiment", self.line(f"Load({both!r})"))

    def test_what_is_left_out_of_a_text_file_is_said(self) -> None:
        path = self.folder / "two.txt"
        rows = "".join(f"{700 + k}\t{k}\n" for k in range(6))
        path.write_text(f"region 1\n{rows}\nregion 2\n{rows}{706}\t6\n")
        self.assertIn("1 other block(s) of numbers left out", self.line(f"t = Load({str(path)!r})"))
        self.assertEqual(self.data("t").size, 7)


class StepsTests(_Console, unittest.TestCase):
    """What the commands do and say."""

    def setUp(self) -> None:
        super().setUp()
        self.experiment.add_stack(stack_of(frames(), "w"))

    def item(self, name: str):
        return self.console.find_wave(name)

    def test_a_spectrum_keeps_the_history_of_its_stack(self) -> None:
        self.line("s = Spectrum(Drift(w), 20, 20, 30, 30)")
        history = steps(self.item("s"))
        self.assertEqual([step["operation"] for step in history], ["drift_correction", "spectrum", "console"])
        np.testing.assert_allclose(history[0]["shifts_yx"], -SHIFTS, atol=0.06)
        self.assertEqual(history[1]["region_pixel"], [20, 20, 30, 30])

    def test_layers_taken_by_number(self) -> None:
        for line in (
            "a = XMCD(w[0], w[1])", "a = Normalise(w, w[1])", "a = Flatten(w[0], 5)", "a = Background(w[0])",
            "a = RotateImage(w[0], 30)", "a = XMCD(w.mean('z'), w[1])", "a = Drift(w[0:2], reference=w[1])",
        ):
            self.assertNotIn("Error", self.line(line), line)

    def test_a_layer_that_could_not_be_measured(self) -> None:
        values = frames()
        values[2] = np.nan
        self.experiment.add_stack(stack_of(values, "gap"))
        self.assertRegex(self.line("a = Drift(gap)"), r"1 layer not measured, left as it was \(2\)")
        self.assertRegex(self.line("a = Drift(gap, step_by_step=True)"), r"1 layer not measured, moved like the one before \(2\)")

    def test_4d_data_say_the_regions_of_each_chunk(self) -> None:
        self.session.add(np.stack([frames(), frames(SHIFTS * 0.5, seed=9)]), name="ts")
        self.line("a = Drift(ts)")
        step = next(one for one in steps(self.item("a")) if one["operation"] == "drift_correction")
        self.assertEqual(len(step["chunk_regions"]), 2)
        self.assertNotEqual(step["chunk_regions"][0]["rois_pixel"], step["chunk_regions"][1]["rois_pixel"])

    def test_the_history_says_the_numbers_and_the_order(self) -> None:
        self.line("a = Normalise(w, [1, 2, 4, 5, 8])")
        self.assertEqual(steps(self.item("a"))[0]["reference"]["values"], [1.0, 2.0, 4.0, 5.0, 8.0])
        self.line("b = Background(w, 2)")
        self.assertEqual(steps(self.item("b"))[0]["polynomial_order"], 2)

    def test_marks_do_not_stay_where_the_image_was_before_it_turned(self) -> None:
        self.item("w").full_stack.data_array.attrs[DRAWING_METADATA_KEY] = [{"kind": "text", "x": 1.0, "y": 1.0, "text": "here"}]
        self.line("a = RotateImage(w, 30)")
        self.assertNotIn(DRAWING_METADATA_KEY, self.item("a").full_stack.data_array.attrs)

    def test_how_the_images_lie_and_which_they_are_stays_known(self) -> None:
        self.item("w").full_stack.data_array.attrs["source_format"] = "TIFF"
        before = image_frame_record(self.item("w").full_stack)
        for line in ("a = Drift(w, 'Phase', reference=2)", "a = Normalise(w, w[0])", "a = Flatten(w, 9)", "a = Background(w)"):
            self.line(line)
            stack = self.item("a").full_stack
            self.assertEqual(image_frame_record(stack), before, line)
            self.assertTrue(layers_known(stack.data_array.attrs), line)
        # A function of the user's that is only called like one says nothing.
        self.line("def drift(w): return w[:, ::-1]")
        self.line("")
        self.line("a = drift(w)")
        self.assertNotEqual(image_frame_record(self.item("a").full_stack), before)


class RunTests(unittest.TestCase):
    """What stays of a macro, and what the history says of it."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        self.file = MacroFile(self.folder / "macros.py", lambda: {**names_for(self.console), **self.more})
        self.more: dict = {}
        self.item = self.experiment.add_stack(stack_of(frames(), "w"))
        self.given = Dataset(self.item.item_id, "w", "w", "w")

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
        return out.getvalue().strip()

    def run_it(self, text: str, name: str = "f", label=None, **options):
        self.file.write(textwrap.dedent(text))
        label = self.given if label is None else label
        return run(self.console, self.file, name, {"stack": self.given}, label, **options)

    def names(self) -> list[str]:
        return [item.name for item in self.experiment.items()]

    def state(self) -> tuple:
        items = [(item.item_id, item.name, float(np.mean(item.stack.data))) for item in self.experiment.items()]
        return items, [folder.name for folder in self.experiment.folders()], self.experiment.current_folder_id

    def test_after_cancel_or_exit_a_line_is_not_taken_for_the_macro(self) -> None:
        for number, ending in enumerate(("raise SystemExit(1)", "raise Stopped()")):
            done = self.run_it(f"from pyathina.console_steps import Stopped\ndef f(stack):\n    {ending}\n")
            self.assertFalse(done.done)
            self.line(f"b{number} = w * 2")
            step = steps(self.console.find_wave(f"b{number}"))[-1]
            self.assertEqual((step["operation"], "macro" in step["parameters"]), ("console", False))
            self.console.run_igor_line(f"Duplicate/O w, c{number}")
            self.assertEqual(steps(self.console.find_wave(f"c{number}"))[-1]["operation"], "console")

    def test_the_history_keeps_the_helpers_and_the_values_it_used(self) -> None:
        text = """
            import numpy as np
            DARK = 104.2
            OTHER = 3
            def _prepared(stack):
                return (stack - DARK) * 2
            def unused(stack): return stack * OTHER
            def inner(stack):
                return _prepared(stack)
            @staticmethod
            def f(stack):
                return np.abs(inner(stack)) * 5
        """
        done = self.run_it(text)
        self.assertEqual(done.error, "")
        kept = steps(self.experiment.items()[-1])[-1]["parameters"]["macro"]
        for part in ("import numpy as np", "DARK = 104.2", "def _prepared(stack):", "def inner(stack):", "@staticmethod\ndef f(stack):"):
            self.assertIn(part, kept)
        self.assertNotIn("OTHER", kept)
        self.assertNotIn("unused", kept)
        self.assertEqual(what_it_uses("def a(): return a()\n", "a"), "def a(): return a()\n")

    def test_when_it_fails_everything_is_as_before(self) -> None:
        self.line("one = w * 1")
        self.line("two = w * 2")
        before = self.state()
        for body in (
            "session.remove('w')", "session.rename('w', 'x')", "session.replace('w', stack.xr * 0)", "Undo()",
            "SetDataFolder('made') if NewDataFolder('made') is None else None", "KillWaves(stack); Keep(stack * 3, 'three')",
        ):
            done = self.run_it(f"def f(stack):\n    {body}\n    return 1 / 0\n")
            self.assertFalse(done.done, body)
            self.assertEqual(self.state(), before, body)
        self.assertEqual(self.line("Undo()"), "Undid: two")  # the steps of before are all there

    def test_undo_takes_back_what_a_macro_did_through_the_session(self) -> None:
        done = self.run_it("def f(stack):\n    session.replace('w', stack.xr * 0)\n    session.rename('w', 'x')\n")
        self.assertEqual((done.error, self.names()), ("", ["x"]))
        self.assertEqual(float(np.max(self.item.stack.data)), 0.0)
        self.line("Undo()")
        self.assertEqual(self.names(), ["w"])
        self.assertGreater(float(np.max(self.item.stack.data)), 500)

    def test_each_run_starts_in_the_folder_of_the_user(self) -> None:
        text = "def f(stack):\n    NewDataFolder(name)\n    SetDataFolder(name)\n    return stack * 2\n"
        for name in ("res1", "res2"):
            done = self.run_it(f"name = {name!r}\n" + text)
            self.assertEqual(done.error, "")
        paths = sorted(self.experiment.item_path(item.item_id) for item in self.experiment.items())
        self.assertEqual(paths, ["root/res1/w_f", "root/res2/w_f", "root/w"])
        self.assertEqual(self.experiment.current_folder_id, self.experiment.root_folder_id)

    def test_an_image_beside_a_number_is_kept(self) -> None:
        for text, names, value in (
            ("return stack[0], 3.25", ["w_f"], "3.25"),
            ("return {'average': stack[0], 'shift': 1.5}", ["w_average"], "shift: 1.5"),
            ("return [stack[0], None, stack[1]]", ["w_f_1", "w_f_3"], ""),
            ("return {'mean': 3.0, 'n': 5}", [], "mean: 3, n: 5"),
        ):
            done = self.run_it(f"def f(stack):\n    {text}\n")
            self.assertEqual((done.error, done.names, done.value), ("", names, value), text)
            self.console.take_back_to(0)

    def test_a_macro_that_swallows_cancel_is_cancelled_all_the_same(self) -> None:
        text = "def f(stack):\n    try:\n        stopping()\n    except:\n        print('layer 7 failed')\n    return stack[0]\n"
        pressed = []

        def stopping() -> None:
            pressed.append(True)
            raise Stopped()

        self.more["stopping"] = stopping
        done = self.run_it(text, stopped=lambda: bool(pressed))
        self.assertEqual((done.cancelled, done.error, self.names()), (True, "Cancelled.", ["w"]))

    def test_the_names_of_datasets_out_of_hdf5_files(self) -> None:
        text = "def f(stack):\n    return stack[0]\n"
        for number in (34, 35):
            name = f"w0{number}.h5:/entry/data"
            self.run_it(text, label=Dataset(self.item.item_id, "w", f"root:{name}", name))
        self.assertEqual(self.names(), ["w", "w034_data_f", "w035_data_f"])

    def test_long_texts_are_shortened_and_warnings_are_words(self) -> None:
        begun = time.monotonic()
        done = self.run_it("def f(stack):\n    return list(range(1000000))\n")
        self.assertLess(len(done.value), 420)
        self.assertTrue(done.value.startswith("[0, 1, 2"))
        done = self.run_it("def f(stack):\n    raise ValueError(str(list(range(3000))))\n")
        self.assertLess(len(done.error), 420)
        self.assertLess(time.monotonic() - begun, 5)
        done = self.run_it("def f(stack):\n\n    for k in range(3):\n        a = stack / 0\n    return a[0]\n")
        said = done.said.splitlines()
        self.assertTrue(said and all(line.startswith("Warning: ") and line.endswith("(line 4)") for line in said), said)
        self.assertEqual(len(said), len(set(said)))

    def test_a_dataclass_with_types_in_quotes(self) -> None:
        done = self.run_it(
            "from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\nclass Two:\n    a: 'int'\n    b: float = 2.0\n"
            "def f(stack):\n    return Two(3).b\n"
        )
        self.assertEqual((done.error, done.value), ("", "2"))


class FileTests(unittest.TestCase):
    """macros.py from other programs."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = MacroFile(Path(folder.name) / "macros.py", dict)

    def test_a_mark_before_the_text_and_windows_line_ends(self) -> None:
        self.file.path.write_bytes("\ufeffdef größe():\r\n    return 1\r\n".encode("utf-8"))
        self.assertEqual([macro.name for macro in self.file.macros()], ["größe"])
        self.assertEqual(self.file.function("größe")(), 1)
        self.assertEqual(self.file.text(), "def größe():\n    return 1\n")

    def test_what_is_no_text_is_said_and_not_shown_as_empty(self) -> None:
        self.file.path.write_bytes("# one\n# Größe\ndef f(): pass\n".encode("latin-1"))
        self.assertEqual(self.file.macros(), [])
        self.assertTrue(self.file.unreadable)
        self.assertEqual(self.file.problem.line, 2)
        self.assertIn("not UTF-8 text", str(self.file.problem))

    def test_defaults_that_no_box_holds(self) -> None:
        names: dict = {}
        exec(
            "import numpy as np, enum\nfrom pathlib import Path\nclass C(enum.Enum):\n    a = 1\n    b = 2\n"
            "def f(stack, fill=np.nan, layer: int = None, largest: float = None, limit=np.inf, seed=3_000_000_000, big=1e300,\n"
            "      w=np.ones(3), one=np.float32(1.5), n=np.int64(3), c=C.b, p=Path('/x'), r=Path('/x/a.tif'), g=np.mean, s=slice(0, 3)): pass\n"
            "def by_place(a, /, b, *, c): pass", names,
        )
        kinds = {one.name: one.kind for one in arguments_of(names["f"])}
        self.assertEqual(kinds, {
            "stack": "dataset", "fill": "value", "layer": "value", "largest": "value", "limit": "value", "seed": "value",
            "big": "value", "w": "value", "one": "number", "n": "whole", "c": "choice", "p": "folder", "r": "file", "g": "value", "s": "value",
        })
        self.assertEqual([one.given_by for one in arguments_of(names["by_place"])], ["place", "", "name"])


class WindowTests(MacroCase):
    def test_what_is_left_alone_is_given_as_python_would(self) -> None:
        self.window.macro_file.write(
            "import numpy as np\nfrom pathlib import Path\nseen = []\n"
            "def f(stack, fill=np.nan, layer: int = None, largest: float = None, limit=np.inf, seed=3_000_000_000, big=1e300,\n"
            "      w=np.ones(3), p=Path('/x'), g=np.mean, files=None, on=None, *, last=2):\n    seen.append((fill, layer, largest, limit, seed, big, w, p, g, files, on, last))\n"
        )
        item = self.add("a")
        self.window.workspace.select_datasets([item.item_id])
        self.assertTrue(self.asked("f"))
        self.assertEqual(self.boxes, [])
        fill, layer, largest, limit, seed, big, w, p, g, files, on, last = self.window.macro_file._loaded[1]["seen"][0]
        self.assertTrue(math.isnan(fill))
        self.assertEqual((layer, largest, limit, seed, big, files, on, last), (None, None, math.inf, 3_000_000_000, 1e300, None, None, 2))
        self.assertEqual((w.tolist(), PurePath(p), g), ([1.0, 1.0, 1.0], PurePath("/x"), np.mean))
        # And what is typed there counts.
        self.asked("f", fill=1.5, layer=4, limit=-math.inf)
        self.assertEqual(self.window.macro_file._loaded[1]["seen"][1][:4], (1.5, 4, None, -math.inf))

    def test_to_console_does_what_run_does(self) -> None:
        items = [self.add(name, np.full((2, 3, 4), value)) for name, value in (("a", 1.0), ("b 1", 2.0), ("w", 42.0))]
        ids = [item.item_id for item in items]
        console = self.window._console_window().console
        self.window.workspace.select_datasets(ids[:2])
        self.asked("plus_one")
        by_run = {item.name: float(item.stack.data.mean()) for item in self.window.experiment.items()}
        for item_id in [item.item_id for item in self.window.experiment.items() if item.item_id not in ids]:
            self.window.experiment.remove(item_id)
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            for line in (self.call, ""):
                console.push(line)
        by_line = {item.name: float(item.stack.data.mean()) for item in self.window.experiment.items()}
        self.assertEqual(by_line, by_run)
        self.assertNotIn("Error", out.getvalue())
        self.assertEqual(by_line["w"], 42.0)  # the user's own w
        self.assertEqual(by_line["b 1_plus_one"], 3.0)

    def test_a_file_that_cannot_be_read_is_left_as_it_is(self) -> None:
        raw = "# Größe\ndef f(): pass\n".encode("latin-1")
        self.window.macro_file.path.write_bytes(raw)
        self.window.show_macros_window()
        mine = self.window.macros_window
        mine.activateWindow()
        QApplication.setActiveWindow(mine)
        mine.editor.setFocus()
        self.assertTrue(self._wait_until(lambda: QApplication.focusWidget() is mine.editor))
        self.assertTrue(mine.editor.isReadOnly())
        self.assertFalse(mine.btn_new.isEnabled() or mine.btn_run.isEnabled())
        self.assertIn("is left as it is. Line 1: it is not UTF-8 text", mine.lbl_state.text())
        QTest.keyClicks(mine.editor, "x = 1")
        self.assertTrue(mine.close())
        self.assertEqual(self.window.macro_file.path.read_bytes(), raw)
        self.window.macro_file.path.write_text("def f(): pass\n", encoding="utf-8")
        self.window.show_macros_window()
        self.assertFalse(mine.editor.isReadOnly())
        self.assertEqual(mine.editor.toPlainText(), "def f(): pass\n")

    def test_both_versions_survive_a_change_by_another_program(self) -> None:
        self.window.show_macros_window()
        mine, path = self.window.macros_window, self.window.macro_file.path

        def both(answer: str) -> None:
            mine.editor.moveCursor(QTextCursor.MoveOperation.End)
            mine.editor.insertPlainText(f"# mine {answer}\n")
            time.sleep(0.01)
            path.write_text(f"def theirs_{len(answer)}(): pass\n")

            def press(box) -> int:
                button = box.escapeButton() if answer == "Esc" else next(one for one in box.buttons() if one.text() == answer)
                button.click()
                return 0

            with patch.object(QMessageBox, "exec", press):
                self.assertTrue(mine.save())

        both("Esc")
        self.assertIn("# mine Esc", path.read_text())
        self.assertEqual(path.with_suffix(".py.bak").read_text(), "def theirs_3(): pass\n")
        both("Load the File")
        self.assertEqual(mine.editor.toPlainText(), "def theirs_13(): pass\n")
        mine.editor.undo()
        self.assertIn("# mine Load the File", mine.editor.toPlainText())

    def test_typed_text_is_not_replaced_when_the_window_is_asked_for_again(self) -> None:
        self.window.show_macros_window()
        mine = self.window.macros_window
        mine.editor.insertPlainText("# typed\n")
        with patch.object(self.window.macro_file, "write", side_effect=OSError("disk full")):
            self.assertFalse(mine.save())
            self.window.show_macros_window()
            self.assertIn("# typed", mine.editor.toPlainText())
        self.assertTrue(mine.save())

    def test_a_space_that_does_not_break_is_no_change(self) -> None:
        path = self.window.macro_file.path
        path.write_text("def f():\u00a0return 1\n", encoding="utf-8")
        self.window.show_macros_window()
        self.window.macros_window.close()
        self.assertEqual(path.read_text(encoding="utf-8"), "def f():\u00a0return 1\n")

    def test_the_list_stays_until_they_have_run_again(self) -> None:
        items = [self.add(name) for name in ("a", "b")]
        self.window.workspace.select_datasets([item.item_id for item in items])
        self.asked("broken")
        window = self.window.macro_results_windows[-1]
        with patch.object(app_macros, "run_dialog", lambda _dialog: False):
            window.btn_again.click()
        self.assertTrue(window.isVisible())
        with patch.object(app_macros, "run_dialog", lambda _dialog: True):
            window.btn_again.click()
        self.assertFalse(window.isVisible())

    def test_many_printed_lines_say_how_many_there_were(self) -> None:
        self.window.macro_file.write("def f(stack):\n    for k in range(10):\n        print('line', k)\n")
        items = [self.add(name) for name in ("a", "b")]
        self.window.workspace.select_datasets([item.item_id for item in items])
        self.asked("f")
        row = self.window.macro_results_windows[-1].table.topLevelItem(0)
        self.assertEqual(row.text(2).splitlines(), ["… 7 lines before", "line 7", "line 8", "line 9"])
        self.assertIn("line 0", row.toolTip(2))

    def test_code_beside_the_functions_can_be_cancelled(self) -> None:
        from PyQt6.QtCore import QTimer

        self.window.macro_file.write("n = 0\nwhile True:\n    n += 1\ndef f(stack): pass\n")

        def press() -> None:
            progress = self.window._macro_progress
            if progress is None or not progress.isVisible():
                QTimer.singleShot(50, press)
                return
            progress.request_stop()

        QTimer.singleShot(50, press)
        begun = time.monotonic()
        self.assertFalse(self.window.run_macro("f"))
        self.assertLess(time.monotonic() - begun, 15)
        self.assertEqual(self.said(), "f: cancelled, nothing was changed.")
        self.assertIsNone(self.window._macro_progress)
        self.window.macro_file.write(TEXT)
        self.assertTrue(self.window.run_macro("nothing"))


@unittest.skipUnless(find_spec("matplotlib"), "matplotlib is not installed")
class MatplotlibTests(unittest.TestCase):
    def test_a_pause_of_matplotlib_in_a_macro(self) -> None:
        """Qt crashed in it: matplotlib handles Ctrl+C itself meanwhile, and
        the ticks of the macro's Cancel came between."""
        script = textwrap.dedent('''
            import sys
            from pyathina.settings import use_isolated_settings
            use_isolated_settings()
            from PyQt6.QtCore import QTimer
            from PyQt6.QtWidgets import QApplication
            app = QApplication([])
            import matplotlib
            matplotlib.use("qtagg")
            import numpy as np
            from unittest.mock import patch
            from pyathina import app_macros
            from pyathina.app import MainWindow
            from pyathina.models import ImageStack
            window = MainWindow()
            window._suppress_close_save_prompt = True
            item_id = window.add_stack_to_experiment(ImageStack(np.ones((2, 5, 6)), name="a"))
            window.macro_file.write("""
            import matplotlib.pyplot as plt
            def waits(stack):
                plt.figure(); plt.plot([1, 2]); plt.pause(0.8); plt.close("all")
                n = 0
                for k in range(1000000):
                    n += k
                return stack * 2
            """.replace("\\n            ", "\\n"))
            window.workspace.select_datasets([item_id])
            def go():
                with patch.object(app_macros, "run_dialog", lambda dialog: True):
                    window.run_macro("waits")
                print([item.name for item in window.experiment.items()], flush=True)
                app.exit(0)
            QTimer.singleShot(100, go)
            sys.exit(app.exec())
        ''')
        done = subprocess.run([sys.executable, "-X", "faulthandler", "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        self.assertIn("['a', 'a_waits']", done.stdout)


class LimitsTests(unittest.TestCase):
    def test_the_advice_is_apart_from_the_finding(self) -> None:
        wild = stack_of(frames(np.array([(0.0, 0.0), (1.0, 1.0), (20.0, -2.0)])), "wild")
        with self.assertRaises(drift.DriftTooLarge) as caught:
            drift.corrected(wild)
        self.assertTrue(caught.exception.finding.endswith("(more than a tenth of the image, 13 px here)."))
        self.assertIn("Another method", caught.exception.advice)


if __name__ == "__main__":
    unittest.main()
