"""Faults that a second round of reviews found in the macros and the console's
new commands before their release (2026-12-24): each has a test here."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter, map_coordinates

from pyathina import app_macros, drift
from pyathina.console_lines import moves_nothing, points_stay
from pyathina.console_steps import Stopped
from pyathina.image_frame import image_frame
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, layers_known
from pyathina.macros import what_it_uses
from pyathina.models import ImageStack
from pyathina.number_boxes import take_typed
from pyathina.operands import STEPS_MOST, number_of_steps
from pyathina.source_files import source_data_paths
from tests.test_console_steps import SHIFTS, _Console, frames, stack_of
from tests.test_macro_windows import MacroCase


def steps(item) -> list[dict]:
    data = item.full_stack.data_array if item.full_stack is not None else item.profile
    return data.attrs[IMAGE_OPERATIONS_METADATA_KEY]


class FilesTests(_Console, unittest.TestCase):
    """What came from which file, and which files are guarded."""

    def setUp(self) -> None:
        super().setUp()
        self.experiment.add_stack(stack_of(frames(), "w"))
        self.dark = self.tiff(frames()[:1] * 0 + 104.0, "dark.tif")
        self.flat = self.tiff(frames()[:1], "flat.tif")

    def item(self, name: str):
        found = self.console.find_wave(name)
        self.assertIsNotNone(found, name)
        return found

    def files(self, name: str) -> tuple:
        parameters = steps(self.item(name))[-1]["parameters"]
        return tuple([Path(file).name for file in parameters.get(key, ())] for key in ("files", "files_read"))

    def test_a_file_of_which_only_a_number_was_taken(self) -> None:
        dark = repr(str(self.dark))
        before = self.dark.read_bytes()
        for line in (
            f"a = w - Load({dark}).mean()", f"a = w - np.median(np.asarray(Load({dark})), axis=0)", f"a = w - float(Load({dark})[0, 0, 0])",
            f"a = w - Load({dark}).values[0]", f"a = w - np.max(Load({dark}))",
        ):
            self.line(line)
            self.assertEqual(self.files("a"), ([], ["dark.tif"]), line)
            self.assertIn(self.dark.resolve(), source_data_paths(self.experiment))
            self.assertIn("were loaded from it", self.line(f"Export(a, {dark}, overwrite=True)"), line)
        self.line(f"b = Load({str(self.flat)!r}) - Load({dark}).mean()")
        self.assertEqual(self.files("b"), (["flat.tif"], ["dark.tif"]))
        self.assertEqual(self.dark.read_bytes(), before)

    def test_a_loop_names_for_each_its_own(self) -> None:
        self.line(f"for f in {[str(self.dark), str(self.flat)]!r}: Keep(Average(Load(f)) * 2, 'k')")
        self.line("")
        kept = [steps(item)[-1]["parameters"] for item in self.experiment.items() if item.name.startswith("k")]
        self.assertEqual([[Path(file).name for file in one["files"]] for one in kept], [["dark.tif"], ["flat.tif"]])
        self.assertFalse(any("files_read" in one for one in kept))

    def test_a_dataset_does_not_come_from_what_it_was_divided_by(self) -> None:
        flat = repr(str(self.flat))
        for line in (f"a = w / Load({flat})", f"a = Normalise(w, Load({flat}))", f"_f = Load({flat}); a = w / _f"):
            self.line(line)
            self.assertIsNone(self.item("a").full_stack.source_path, line)
        self.line("_w = w * 1.0")
        self.line(f"b = _w / Load({flat})")
        self.assertIsNone(self.item("b").full_stack.source_path)
        for name, line in (("c", f"c = Load({flat})"), ("d", f"d = Average(Load({flat}))")):
            self.line(line)
            self.assertEqual(Path(self.item(name).full_stack.source_path).name, "flat.tif")

    def test_raw_files_stay_guarded_after_the_line(self) -> None:
        dark = str(self.dark)
        before = self.dark.read_bytes()
        self.line(f"_d = Load({dark!r})")
        self.line("m = np.median(np.asarray(_d), axis=0)")
        self.line("del _d")
        self.assertIn("were loaded from it", self.line(f"Export(m, {dark!r}, overwrite=True)"))
        self.assertIn("cannot be saved over an imported", self.line(f"session.save({dark!r})"))
        self.assertEqual(self.dark.read_bytes(), before)
        # What athina wrote itself is no raw file, also when it was loaded again.
        own = str(self.folder / "own.tif")
        self.line(f"Export(m, {own!r})")
        self.line(f"_again = Load({own!r})")
        self.line("del _again")
        self.assertIn("written to", self.line(f"Export(m, {own!r}, overwrite=True)"))

    def test_a_part_of_a_stack_has_the_files_of_its_layers(self) -> None:
        paths = [self.tiff(image[None], f"scan_{number}.tif") for number, image in enumerate(frames())]
        self.line(f"s = Load({[str(path) for path in paths]!r})")
        self.line("_s = Load(" + repr([str(path) for path in paths]) + ")")
        self.line("x = XMCD(_s[2], _s[3])")
        sources = steps(self.item("x"))[0]["sources"]
        self.assertEqual([Path(sources[key]["system_path"]).name for key in ("w1", "w2")], ["scan_2.tif", "scan_3.tif"])
        self.assertEqual(self.files("x")[0], ["scan_2.tif", "scan_3.tif"])
        self.line("y = Average(_s[1:4][::-1])")
        self.assertEqual(sorted(self.files("y")[0]), ["scan_1.tif", "scan_2.tif", "scan_3.tif"])


class LinesTests(_Console, unittest.TestCase):
    """What stays known after a line."""

    def setUp(self) -> None:
        super().setUp()
        stack = stack_of(frames(), "w")
        stack.data_array.attrs["source_format"] = "TIFF"
        self.experiment.add_stack(stack)
        self.redo = self.tiff(frames()[:1], "s w redo.tif")

    def stack(self, name: str):
        return self.console.find_wave(name).full_stack

    def test_an_image_written_into_a_layer_is_not_the_one_named(self) -> None:
        for line, known in (
            (f"w[1] = Load({str(self.redo)!r})[0]", False), (f"w[1] = Load({str(self.redo)!r})", False), ("w[1] = Average(v)", False),
            ("w[:] = Smooth(v, 3)", False), ("w = Smooth(w, 3)", True), ("w[1] = w[1] * 2", True), (f"w = Load({str(self.redo)!r})", True),
        ):
            self.assertEqual(moves_nothing(line, layers=True), known, line)

    def test_marks_do_not_stay_on_an_image_that_moved(self) -> None:
        for line, stay in (
            ("w[:] = Drift(w)", False), ("w[:] = ApplyDrift(w, v)", False), ("w[:] = Load('a.tif')", False), ("w[:] = flatten(w)", False),
            ("w[:] = background(w)", False), ("w[:] = Flatten(w, 9)", True), ("w[:] = Smooth(w, 3)", True), ("w[:] = Normalise(w, v)", True),
        ):
            self.assertEqual(points_stay(line), stay, line)

    def test_words_in_quotes_are_no_functions(self) -> None:
        for name in ("w drift (corrected)", "w flatten (2)", "load (test)"):
            self.assertTrue(moves_nothing(f'Duplicate(w, "{name}")', layers=True), name)
        self.assertFalse(moves_nothing("a = drift(w)"))

    def test_a_command_that_tells_itself_what_it_moved(self) -> None:
        self.line("v = w * 0.9")
        self.line("m = XMCD(w, v)")
        self.line("r = RotateImage(w, 30)")
        self.line("f = Formula('w1 - w2', w, v)")
        for name, turn in (("m", 0.0), ("f", 0.0), ("r", 30.0)):
            frame = image_frame(self.stack(name))
            self.assertIsNotNone(frame, name)
            self.assertEqual((frame.of, abs(frame.turn), frame.flipped), ("camera", turn, False), name)
        self.assertTrue(layers_known(self.stack("r").data_array.attrs))
        # More than the command in the line, or into a part: not known.
        for line in ("a = XMCD(w, v[:, ::-1])", "a = RotateImage(w, 90) * 1", "a = RotateImage(w.T, 90)"):
            self.line(line)
            self.assertIsNone(image_frame(self.stack("a")), line)

    def test_datasets_called_like_a_command(self) -> None:
        self.experiment.add_stack(stack_of(frames(), "XMCD (%)"))
        self.experiment.add_stack(stack_of(frames(), "background"))
        for line in (
            "a = XMCD / 100", "a = w - Background", "Duplicate(w, 'Drift'); a = Drift - w", "Rename(a, 'Flatten'); b = Flatten * 2",
            "Duplicate(w, 'Load')\na = Load + 1",
        ):
            for one in line.split("\n"):
                self.assertNotIn("Error", self.line(one), line)
        self.line("KillWaves(Load)")
        self.line(f"c = Load({str(self.redo)!r})")  # the command is back
        self.assertEqual(self.stack("c").data.shape, (1, 128, 128))
        self.line("def twice(x): return Smooth(Keep(x, 'kept'), 3)")
        self.line("")
        self.assertNotIn("Error", self.line("d = twice(w)"))  # found in a function, too

    def test_a_command_whose_name_a_dataset_has(self) -> None:
        # athina's own XMC(L)D is called xmcd: "'Wave' object is not
        # callable" was all that XMCD(...) said after it.
        self.experiment.add_stack(stack_of(frames(), "xmcd"))
        said = self.line("a = XMCD(w, w * 2)")
        self.assertIn("The name XMCD is that of your dataset xmcd here. Rename the dataset", said)
        self.assertNotIn("Rename", self.line("a = w(w)"))
        self.assertNotIn("Error", self.line("Rename(XMCD, 'dichroism'); a = XMCD(w, w * 2)"))

    def test_complex_values_are_refused_in_words(self) -> None:
        self.session.add(np.full((3, 8, 9), 1 + 2j), name="z")
        for line in ("a = XMCD(z, z)", "a = Flatten(z)", "a = Background(z)", "a = Spectrum(z)"):
            said = self.line(line)
            self.assertRegex(said, r"needs real values: abs\(z\)\*\*2, say, of a complex image\.")
            self.assertLess(len(said.splitlines()), 8, said)
            self.assertIsNone(self.console.find_wave("a"))

    def test_cancel_in_igor_mode(self) -> None:
        self.console.set_mode("igor")

        def cancelled(_title, _work):
            raise Stopped()

        with patch.object(self.session, "long_work", cancelled), patch("pyathina.wave_console.DONE_AT_ONCE", 1):
            said = self.line("print 1; a = Average(w)")
        self.assertEqual(said.splitlines()[-1], "Cancelled.")
        self.assertFalse(self.console._running)

    def test_in_a_thread_of_the_line(self) -> None:
        """Keep there waited for the main thread, which waited for it: for good."""
        self.console.locals["pool"] = ThreadPoolExecutor(2)
        self.addCleanup(self.console.locals["pool"].shutdown)
        begun = threading.active_count()
        said = self.line("list(pool.map(lambda k: Keep(w[k], f'k{k}'), range(3)))")
        self.assertIn("Keep works in the line or macro itself, not in a thread that it has started.", said)
        self.assertLessEqual(threading.active_count(), begun + 2)
        self.line("list(pool.map(lambda k: session.add(w[k].values, name=f't{k}').name, range(2)))")
        self.assertIsNotNone(self.console.find_wave("t1"))
        self.line("Undo()")  # it knows what the threads have made
        self.assertIsNone(self.console.find_wave("t1"))


class DriftTests(_Console, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.experiment.add_stack(stack_of(frames(), "w"))

    def test_two_images_with_opposite_domains(self) -> None:
        """A sample with structure of its own: Phase of the images went up to 15 px wrong."""
        size, wide = 128, 208
        rows, columns = np.mgrid[:size, :size] + 40.0
        for seed in range(4):
            rng = np.random.default_rng(seed)
            domains = gaussian_filter(np.sign(gaussian_filter(rng.normal(size=(wide, wide)), 9.0)), 1.0)
            grain = gaussian_filter(rng.normal(size=(wide, wide)), 1.5)
            sample = 1 + 0.05 * grain / grain.std()
            shift = rng.uniform(-6, 6, 2)
            plus, minus = (
                map_coordinates(sample * (1 + sign * 0.1 * domains), [rows - dy, columns - dx], order=1) * 2500
                for sign, (dy, dx) in ((1, (0, 0)), (-1, shift))
            )
            for method, within in (("Correlation", 0.4), ("Phase", 0.4), ("Registration", 0.6)):
                found = drift.corrected(stack_of(minus[None], "minus"), method=method, reference=stack_of(plus[None], "plus"), largest=99)
                np.testing.assert_allclose(found.shifts[0], -shift, atol=within, err_msg=f"{method}, sample {seed}")
                inside = slice(14, -14), slice(14, -14)
                together = found.stack.data[0][inside] + plus[inside]  # (the domains cancel)
                np.testing.assert_allclose(together, 5000 * map_coordinates(sample, [rows, columns], order=1)[inside], rtol=0.06)
            self.assertEqual(found.details["measured_on"], "edges")

    def test_two_images_behind_a_round_field_of_view(self) -> None:
        """Its rim stands still, and drew every shift to 0."""
        size = 160
        rows, columns = np.mgrid[:size, :size].astype(float)
        light = 0.01 + 0.99 / (1 + np.exp(np.hypot(rows - 79.5, columns - 79.5) - 72))
        rng = np.random.default_rng(3)
        sample = 1 + 0.06 * gaussian_filter(rng.normal(size=(size + 40,) * 2), 1.5) / 0.19
        shift = np.array([4.5, -6.25])
        plus, minus = (
            light * map_coordinates(sample, [rows + 20 - dy, columns + 20 - dx], order=1) * 1000 + rng.normal(0, 8, (size, size))
            for dy, dx in ((0, 0), shift)
        )
        for method in ("Correlation", "Phase", "Registration"):
            for region in (None, "all"):
                found = drift.corrected(stack_of(minus[None], "m"), method=method, reference=stack_of(plus[None], "p"), region=region, largest=99)
                np.testing.assert_allclose(found.shifts[0], -shift, atol=0.5, err_msg=f"{method} {region}")
        # A dark particle at the border belongs to the sample.
        sample = np.ones((40, 60))
        sample[:, :22] = 0.0
        sample[10:14, 57:] = 0.0
        dark = drift.in_pixels(drift.dark_surroundings(sample), slice(0, 40), slice(0, 60))
        self.assertTrue(dark[:, :22].all())
        self.assertFalse(dark[:, 30:].any())

    def test_whole_numbers_are_rounded(self) -> None:
        rng = np.random.default_rng(1)
        counts = np.clip(rng.poisson(np.abs(gaussian_filter(rng.normal(size=(40, 48)), 3)) * 200 + 20, (12, 40, 48)), 0, None).astype(np.uint16)
        self.session.add(counts, name="u")
        self.line("a = Drift(u, reference=Average(u), region='all')")
        moved = np.asarray(self.data("a"))
        self.assertAlmostEqual(float(moved.mean()), float(counts.mean()), delta=0.08)  # half a count was missing
        self.assertLess(moved.max(), 60000)

    def test_a_part_does_not_have_the_drift_of_another(self) -> None:
        """Chunk 0 was corrected in the panel: its corrections were those of ts[1], too."""
        chunks = np.stack([frames(), frames(SHIFTS * 0.5, seed=9)])
        first = drift.corrected(stack_of(chunks[0], "c"))
        attrs = {key: value for key, value in first.stack.data_array.attrs.items() if key in drift.DRIFT_KEYS}
        chunks[0] = first.stack.data
        stack = ImageStack.from_xarray(xr.DataArray(chunks, dims=("t", "z", "y", "x"), attrs=attrs), name="ts")
        stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "drift_correction", "chunks": [0]}]
        self.experiment.add_stack(stack, name="ts")
        self.line("d = Drift(ts[1])")
        self.line("e = ts[0]")
        self.line("h = ts[1]")
        shifts = {name: self.console.find_wave(name).full_stack.data_array.attrs.get("alignment_shifts") for name in "deh"}
        np.testing.assert_allclose(shifts["d"], -SHIFTS * 0.5, atol=0.12)
        np.testing.assert_allclose(shifts["e"], -SHIFTS, atol=0.12)  # its own
        self.assertIsNone(shifts["h"])
        # Rows that run the other way: the corrections are in the old ones.
        self.line("c = Drift(w)")
        self.line("x = c[:, ::-1, :]")
        self.assertNotIn("alignment_shifts", self.console.find_wave("x").full_stack.data_array.attrs)
        self.assertIn("What moved c is not all known", self.line("ApplyDrift(w, c[:, ::-1])"))

    def test_laid_on_its_own_average_again_and_again(self) -> None:
        """Its history doubled each time: after eight rounds athina stood still."""
        self.line("a = w")
        counts = []
        for _round in range(9):
            self.line("a = Drift(a, reference=Average(a))")
            counts.append(number_of_steps(steps(self.console.find_wave("a")), 10**6))
        self.assertLess(counts[-1], 40)
        self.assertLessEqual(max(np.diff(counts)), 4)

    def test_a_history_kept_with_another_stays_small(self) -> None:
        self.line("a = w * 1")
        self.line("b = w * 2")
        for _round in range(12):
            self.line("a = a + b")
            self.line("b = b + a")
        own = steps(self.console.find_wave("b"))
        self.assertLess(number_of_steps(own, 10**6), len(own) * (STEPS_MOST + 2))

    def test_a_dark_chunk(self) -> None:
        dark = np.full_like(frames(), np.nan)
        self.session.add(np.stack([frames(), dark, frames(SHIFTS * 0.5, seed=9)]), name="ts")
        said = self.line("a = Drift(ts)")
        self.assertIn("layers not measured, left as it was", said.replace("left as they were", "left as it was"))
        shifts = np.asarray(steps(self.console.find_wave("a"))[1]["chunk_shifts_yx"])
        np.testing.assert_allclose(shifts[0], -SHIFTS, atol=0.12)
        np.testing.assert_allclose(shifts[1], 0)
        np.testing.assert_allclose(shifts[2], -SHIFTS * 0.5, atol=0.12)
        self.session.add(np.stack([dark, dark]), name="dark")
        self.assertIn("dark: ", self.line("Drift(dark)"))



OWN = """import math
import numpy as np
SETTINGS = {'dark': 0.0}
SETTINGS['dark'] = 104.0
\f
class Side:
    left = 1

def both(stack, gain=2.0, how=np.median, note=None, factor=None):
    return {'gained': stack * gain, 'mean': float(stack.mean()), 'half': stack / 2}

def off(stack):
    stack -= SETTINGS['dark']
    return stack

def pair(plus, minus): return plus - minus

def slow(stack):
    total = 0.0
    for k in range(10**7):
        total += float(np.median(np.arange(50)))
    return stack

def tidy(stack):
    result = stack * 2
    KillWaves(stack)
    return result

def sum(stack): return stack + 1
def several(stack, layers=None, files=['x.tif']): return stack * 1
"""


class WindowTests(MacroCase):
    """My Macros, the window of a macro, To Console."""

    def setUp(self) -> None:
        super().setUp()
        self.window.macro_file.write(OWN)
        self.console = self.window._console_window().console

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
            self.console.push("")
        return out.getvalue()

    def state(self) -> dict:
        return {item.name: float(np.mean(item.stack.data)) for item in self.window.experiment.items()}

    def dialog_of(self, name: str, use=lambda dialog: None, accept: bool = False):
        """Open a macro's window and let ``use(dialog)`` work in it."""
        seen = []

        def show(dialog) -> bool:
            seen.append(dialog)
            use(dialog)
            return accept

        with patch.object(app_macros, "run_dialog", show):
            self.window.run_macro(name)
        return seen[0] if seen else None

    def test_to_console_keeps_what_run_keeps(self) -> None:
        for names, macro in ((("XAS mu+", "XAS mu-"), "both"), (("a",), "both"), (("a", "2_CR.tif"), "off"), (("a",), "sum")):
            with self.subTest(names=names, macro=macro):
                items = [self.add(name, np.full((2, 3, 4), 200.0 + k)) for k, name in enumerate(names)]
                self.window.workspace.select_datasets([item.item_id for item in items])
                calls = []
                self.dialog_of(macro, lambda dialog: calls.append(dialog.call()), accept=True)
                by_run = self.state()
                self.window.workspace.select_datasets([])
                for item in [one for one in self.window.experiment.items() if one not in items]:
                    self.window.experiment.remove(item.item_id)
                said = self.line(calls[0])
                self.assertNotIn("Error", said, calls[0])
                self.assertEqual(self.state(), by_run, calls[0])
                for item in items:
                    self.assertEqual(float(np.mean(item.stack.data)), 200.0 + items.index(item))  # as it was
                for item in list(self.window.experiment.items()):
                    self.window.experiment.remove(item.item_id)

    def test_run_in_the_console(self) -> None:
        for name in ("a", "b"):
            self.add(name, np.full((2, 3, 4), 200.0))
        said = self.line("Run(off, [a, b])")
        self.assertEqual((said, sorted(self.state())), ("", ["a", "a_off", "b", "b_off"]))
        self.line("Undo()")  # the last run
        self.assertEqual(sorted(self.state()), ["a", "a_off", "b"])
        said = self.line("Run('off', [a, 'x', b])")
        self.assertIn("1 of 3 left out: x", said)
        self.assertEqual(sorted(self.state()), ["a", "a_off", "a_off_0", "b", "b_off"])
        self.assertIn("There is no macro nothing_there", self.line("Run('nothing_there', a)"))

    def test_a_dataset_whose_name_means_something_else(self) -> None:
        self.add("gain", np.full((2, 3, 4), 200.0))
        self.assertEqual(self.window._macro_datasets()[0].written, "gain")
        self.line("gain = gain")
        self.console.locals["_x"] = 1
        dict.__setitem__(self.console.locals, "gain", 2.5)
        self.assertEqual(self.window._macro_datasets()[0].written, "W('gain')")
        self.add("off")
        self.assertIn("W('off')", [one.written for one in self.window._macro_datasets()])

    def test_numbers_that_are_typed(self) -> None:
        for name in ("2_CR.tif", "2"):
            self.add(name)

        def use(dialog) -> None:
            field = dialog.fields["factor"]
            edit = field.box.lineEdit()
            for text, wanted in (("2", 2), ("12.5", 12.5), ("(1, 2)", (1, 2)), ("nan", math.nan), ("'two'", "two")):
                edit.clear()
                QTest.keyClicks(edit, text)
                self.assertEqual(repr(field.value()), repr(wanted))
            edit.clear()
            QTest.keyClicks(edit, "12,5")
            with self.assertRaisesRegex(ValueError, r"write 12\.5, or \(12,5\)"):
                field.value()
            field.box.setCurrentIndex(field.box.findText("2"))
            field.box.activated.emit(field.box.currentIndex())
            self.assertEqual(field.value().name, "2")  # picked from the list

        self.dialog_of("both", use)

    def test_what_was_emptied_is_not_given(self) -> None:
        item = self.add("a")
        self.window.workspace.select_datasets([item.item_id])

        def use(dialog) -> None:
            files = dialog.fields["files"]
            files.set_value([])
            self.assertEqual(files.given(), [])

        self.dialog_of("several", use)

        def gain(dialog) -> None:
            dialog.show()
            box = dialog.fields["gain"].box
            box.setValue(7.0)
            QApplication.setActiveWindow(dialog)
            box.setFocus()
            self.assertTrue(self._wait_until(lambda: QApplication.focusWidget() is box))
            box.lineEdit().selectAll()
            QTest.keyClick(box, Qt.Key.Key_Delete)
            self.assertFalse(take_typed(dialog.btn_run))  # the press does nothing, and the number is in sight again
            self.assertEqual((box.value(), box.lineEdit().text()), (7.0, "7.0"))
            dialog.hide()

        self.dialog_of("both", gain)

    def test_more_selected_than_it_takes(self) -> None:
        items = [self.add(name) for name in ("p1", "m1", "p2", "m2")]
        self.window.workspace.select_datasets([item.item_id for item in items])
        dialog = self.dialog_of("pair")
        self.assertIn("4 datasets are selected; it takes the first 2.", dialog.note.text())

    def test_a_run_uses_the_text_that_is_seen(self) -> None:
        items = [self.add(name, np.full((2, 3, 4), 200.0)) for name in ("a", "b", "c")]
        self.window.workspace.select_datasets([item.item_id for item in items])
        self.window.show_macros_window()
        mine = self.window.macros_window
        mine.editor.setPlainText(OWN.replace("def off(stack):", "def off(stack):\n    changes()"))  # not saved yet
        path = self.window.macro_file.path

        def changes() -> None:  # another editor saves the file in the middle of the batch
            path.write_text(OWN.replace("104.0", "0.0"), encoding="utf-8")

        self.console.later_commands["changes"] = changes
        self.window.macro_file.forget()
        self.dialog_of("off", accept=True)
        self.assertEqual([value for name, value in self.state().items() if name.endswith("_off")], [96.0] * 3)
        mine.reload()
        with patch.object(self.window.macro_file, "write", side_effect=OSError("disk full")), patch.object(self.window, "_macro_error") as error:
            mine.editor.insertPlainText("# more\n")
            mine._timer.stop()
            self.assertFalse(self.window.run_macro("off"))
        self.assertIn("Not saved: disk full", error.call_args.args[1])

    def test_quitting_when_the_file_cannot_be_reached(self) -> None:
        self.window.show_macros_window()
        mine = self.window.macros_window
        mine.editor.insertPlainText("# typed\n")
        asked = []
        path, stat = str(self.window.macro_file.path), os.stat
        for error in (PermissionError("Permission denied"), OSError("Stale NFS file handle"), UnicodeEncodeError("utf-8", "x", 0, 1, "surrogates")):
            def gone(name, *args, error=error, **options):
                if os.fspath(name) == path and isinstance(error, OSError):
                    raise error
                return stat(name, *args, **options)

            # (On Windows a path is there or not without os.stat.)
            with patch.object(os, "stat", gone), patch.object(
                self.window.macro_file, "write", side_effect=error
            ), patch.object(
                self.window.macro_file, "exists", return_value=not isinstance(error, OSError)
            ), patch.object(mine, "_close_unsaved", side_effect=lambda: asked.append(mine.lbl_state.text())):
                self.assertFalse(mine.settle())
        self.assertEqual(len(asked), 3)
        self.assertTrue(all("Not saved" in one for one in asked), asked)

    def test_the_progress_window_outlives_the_image(self) -> None:
        items = [self.add(name) for name in ("a", "b", "c")]
        for item in items:
            self.window.display_experiment_item(item.item_id)
        self.window.workspace.select_datasets([item.item_id for item in items])
        front = self.window.stack_display_windows[items[0].item_id]
        with patch.object(QApplication, "activeWindow", return_value=front):
            self.dialog_of("tidy", accept=True)
        self.assertEqual(sorted(self.state()), ["a_tidy", "b_tidy", "c_tidy"])

    def test_cancel_in_a_loop_over_numpy(self) -> None:
        """Python was nearly always inside np.median: no window came, and athina stood still."""
        item = self.add("a")
        self.window.workspace.select_datasets([item.item_id])

        def press() -> None:
            progress = self.window._macro_progress
            if progress is None or not progress.isVisible():
                QTimer.singleShot(50, press)
                return
            progress.request_stop()

        QTimer.singleShot(50, press)
        begun = time.monotonic()
        self.dialog_of("slow", accept=True)
        self.assertLess(time.monotonic() - begun, 15)
        self.assertEqual(self.said(), "slow: cancelled, nothing was changed.")
        self.assertIsNone(sys.gettrace())

    def test_run_again_shows_the_file_as_it_is_now(self) -> None:
        items = [self.add(name, np.full((2, 3, 4), 200.0)) for name in ("a", "b")]
        self.window.workspace.select_datasets([item.item_id for item in items])
        self.window.macro_file.write("def f(stack, size=4, how=len):\n    return 1 / 0\n")
        self.dialog_of("f", accept=True)
        self.window.macro_file.write("def f(stack, size=5, how=len):\n    return stack * size\n")
        self.window.experiment.rename_item(items[0].item_id, "a_bad")
        seen = []
        with patch.object(app_macros, "run_dialog", lambda dialog: seen.append((dialog.btn_run.isEnabled(), dialog.fields["size"].given())) or True):
            self.window.macro_results_windows[-1].btn_again.click()
        self.assertEqual(seen, [(True, 5)])
        self.assertEqual(sorted(self.state()), ["a_bad", "a_bad_f", "b", "b_f"])

    def test_the_text_kept_in_the_history(self) -> None:
        text = self.window.macro_file.record("off")
        self.assertIn("SETTINGS['dark'] = 104.0", text)
        self.assertIn("def off(stack):\n    stack -= SETTINGS['dark']\n    return stack\n", text)
        self.assertNotIn("def both", text)
        self.assertEqual(what_it_uses("from numpy import *\nA = 1\nB = A * 2\nprepare(A)\ndef f(): return A\n", "f"),
                         "from numpy import *\n\nA = 1\n\nprepare(A)\n\ndef f(): return A\n")

    def test_a_drift_correction_that_ends_while_the_console_works(self) -> None:
        """Its result went into the dataset, and the console wrote the raw images back."""
        item = self.add("w", frames())
        self.window.display_experiment_item(item.item_id)
        before = np.array(item.stack.data)
        self.console._running = True
        self.window._alignment_running = True
        moved = before + 1
        self.window._alignment_source_stack = item.stack
        self.window._alignment_operation_details = {}
        self.window._use_alignment_result(
            item.item_id, moved, np.zeros((5, 2)), np.repeat(np.eye(3)[None], 5, axis=0), ["translation"] * 5
        )
        np.testing.assert_array_equal(item.stack.data, before)  # it waits
        self.console._running = False
        self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))
        np.testing.assert_array_equal(self.window.experiment.get(item.item_id).stack.data, moved)


@unittest.skipUnless(find_spec("qtconsole") and find_spec("ipykernel"), "IPython's console is not installed")
class FirstPromptTests(MacroCase):
    def test_the_first_to_console_of_a_session(self) -> None:
        self.assertIsNone(self.window.python_console_window)
        self.window._macro_to_console("Run('averaged', 'w034.tif')")
        pane = self.window.python_console_window.ipython
        if pane is None:
            self.skipTest("no IPython pane here")
        self.assertTrue(self._wait_until(lambda: pane.input_buffer == "Run('averaged', 'w034.tif')", 20), pane.input_buffer)
        self.window._macro_to_console("Run('other')")  # in place of it
        self.assertEqual(pane.input_buffer, "Run('other')")


if __name__ == "__main__":
    unittest.main()
