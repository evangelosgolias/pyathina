"""Faults that random chains of steps found in From History: macros that gave
other numbers and said nothing (2026-12-24)."""

from __future__ import annotations

import unittest

import numpy as np
import tifffile

from pyathina.history_macro import NothingToWrite, written
from pyathina.macros import MacroFile
from pyathina.operands import history_in
from tests import test_history_macro as history
from tests.test_console_steps import frames
from tests.test_xmcd_zero_region import pair

OWN = '''
def dark(stack, level=100):
    stack -= level
    return stack

def without_first(stack):
    return stack - stack[0]

def against_ref(stack):
    ref = W("ref")
    ref -= 1
    return stack - ref

def loaded(file):
    return Load(file) * 2

def doubles_ref(stack):
    ref = W("ref")
    ref *= 2
    if len(stack) < 3:
        raise ValueError("too few")
    return stack - ref
'''


class _Lines(history._Written, unittest.TestCase):
    line = history.ConsoleTests.line
    item = history.ConsoleTests.item
    file = history.ConsoleTests.file

    def setUp(self) -> None:
        history.ConsoleTests.setUp(self)
        self.console.macro_file = MacroFile(self.folder / "mine.py", self.names)
        self.console.macro_file.write(OWN)

    def igor(self, text: str) -> None:
        self.console.run_igor_line(text)

    def both(self, name: str, *lines: str) -> None:
        """Its macro gives the dataset again, from files and from datasets."""
        self.assert_does_the_same(self.item(name), *lines, own=OWN)
        self.assert_does_the_same(self.item(name), own=OWN, from_files=False)

    def refused(self, name: str, why: str) -> None:
        with self.assertRaisesRegex(NothingToWrite, why):
            self.macro_of(self.item(name), own=OWN)


class MacroTests(_Lines):
    """Lines that call macros of the user."""

    def test_a_macro_that_changes_what_it_is_given(self) -> None:
        """In the console it has copies: the line, and later ones, have the
        dataset as it was."""
        self.line(f"a = Load({self.file('plus')})")
        self.line("same = dark(a) - a")
        self.both("same", "stack = dark(stack.copy()) - stack")
        self.line("d = dark(a)")
        self.line("later = d + a")
        self.both("later", "stack = dark(stack)")
        self.line("three = sum([dark(a) for _ in range(3)])")
        self.both("three")

    def test_a_part_of_a_dataset_is_a_copy_too(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        for line in ("d = dark(a[1:3])", "Run('dark', a[1:3])"):
            self.line(line)
            np.testing.assert_array_equal(self.item("a").stack.data, frames().astype(np.float32))
        self.both("d", "stack = dark(stack[1:3])")

    def test_a_dataset_changed_on_the_way(self) -> None:
        self.line(f"ref = Load({self.file('minus')})")
        self.line(f"a = Load({self.file('plus')})")
        self.line("x = against_ref(a)")
        self.refused("ref", "changed on the way by a line")  # it was x
        text = MacroFile(self.folder / "mine.py", self.names).record("against_ref")
        made = written(self.experiment, self.item("x"), self.words({"against_ref": text}))
        self.assertEqual(made.unsure, ["The macro against_ref reads datasets by their names: it takes them as they are when it runs."])

    def test_a_run_that_fails_changes_no_dataset(self) -> None:
        """What it had changed in place was stored at the end of the line all
        the same, and the runs after it had it."""
        self.line(f"a = Load({self.file('plus')})")
        self.line(f"ref = Load({self.file('minus')})")
        self.line("few = a[:2]")
        out = history.StringIO()
        with history.redirect_stdout(out), history.redirect_stderr(out):
            self.console.push("Run('doubles_ref', few)")
        self.assertIn("too few", out.getvalue())
        raw = (frames() * 0.8).astype(np.float32)
        np.testing.assert_array_equal(self.item("ref").stack.data, raw)
        self.line("Run('doubles_ref', [few, a])")
        np.testing.assert_allclose(self.item("ref").stack.data, raw * 2)
        np.testing.assert_allclose(self.item("a_doubles_ref").stack.data, frames().astype(np.float32) - raw * 2, atol=1e-2)
        self.line("Undo()")  # the run, with what it changed
        np.testing.assert_array_equal(self.item("ref").stack.data, raw)

    def test_a_macro_changed_since(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("d = dark(a)")
        made = written(self.experiment, self.item("d"), self.words({"dark": "def dark(stack):\n    return stack\n"}))
        self.assertEqual(made.unsure, ["The macro dark has been changed since."])

    def test_run_is_for_the_console(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("Run('dark', a * 2)")
        self.both("a_dark", "stack = dark(stack * 2)")

    def test_a_macro_that_loads_gets_files(self) -> None:
        self.line(f"a = loaded({self.file('plus')})")
        self.both("a")

    def test_an_image_without_layers(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("m = np.mean(a, axis=0)")
        self.line("x = without_first(m)")
        made, same, _said = self.macro_of(self.item("x"), own=OWN)
        self.assertFalse(same)
        self.assertEqual([str(left) for left in made.left_out], [
            "x = without_first(m) (without_first would get a single image that has no layers here)"
        ])
        self.line("f = without_first(a)")
        self.line("g = without_first(f)")  # what a macro gave may well have layers
        self.both("g", "stack = without_first(stack)")


class LineTests(_Lines):
    def test_two_files_of_one_name(self) -> None:
        paths = []
        for number, folder in enumerate(("cl", "cr")):
            (self.folder / folder).mkdir()
            paths.append(repr(str(self.folder / folder / "w.tif")))
            tifffile.imwrite(self.folder / folder / "w.tif", (frames()[:2] * (1 + number)).astype(np.float32))
        self.line(f"a = Load({paths[0]})")
        self.line(f"b = Load({paths[1]})")
        self.line(f"d = Load({paths[0]}) - Load({paths[1]})")
        self.both("d")  # stack - stack

    def test_views_are_not_changed_in_place(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        for take in ("a.xr", "np.asarray(a)", "a[1:3]"):
            self.line(f"d = {take}")
            self.line("d -= 10")
            self.line("e = d + a[2]")
            self.both("e")

    def test_what_is_known_of_two_lines(self) -> None:
        """A step of theirs with b[0] was written with the whole of b."""
        self.line(f"a = Load({self.file('plus')})")
        self.line(f"b = Load({self.file('minus')})")
        self.line("c = Normalise(Drift(a), b[0]); _d = 1")
        made, _same, _said = self.macro_of(self.item("c"))
        self.assertIn("stack = Drift(stack)", made.text)
        self.assertNotIn("Normalise(stack", made.text)
        self.assertIn("with something that the line worked out", str(made.left_out[0]))

    def test_axes_swapped(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("b = np.asarray(a)")
        self.line("c = b.T")
        made, _same, _said = self.macro_of(self.item("c"))
        self.assertIn("swaps axes", str(made.left_out))

    def test_igor_mode_keeps_size_and_axes(self) -> None:
        self.line(f"k = Scale(Load({self.file('minus')}), z=(700, 720))")
        for text, line in (
            ("a = k", "stack[...] = k"), ("a = k - a", "stack[...] = k - stack"), ("a = a + k", "stack = stack + k"), ("a -= k", "stack -= k"),
            ("new = a - k", "stack = stack - k"),
        ):
            with self.subTest(text=text):
                self.line(f"a = Load({self.file('plus')})")
                self.igor(text)
                self.assert_does_the_same(self.item(text.split()[0]), line)
        self.line("few = k[:2]")
        for text, why in (("a = few", "repeats the last points"), ("a -= few", "repeats the last points"), ("a = a * 2 // 3", "means something else")):
            with self.subTest(text=text):
                self.line(f"a = Load({self.file('plus')})")
                self.igor(text)
                self.refused("a", why)


class ButtonTests(history._Buttons):
    def test_a_line_on_4d_data_then_a_button_on_one_chunk(self) -> None:
        """w[0] is a chunk: the one shown is taken after the line."""
        for number, line in enumerate(("{} += 5", "{}[0] = 7", "{0} = {0} - np.mean({0}, axis=0)", "{0} = {0}[::-1]")):
            for smoothed in (False, True):
                with self.subTest(line=line, smoothed=smoothed):
                    name = f"ts{number}{smoothed:d}"
                    item = self.load(name, np.stack([frames()[:2], frames(seed=9)[:2]]))
                    if smoothed:
                        item.all_chunks = True
                        with self.dialog("ImageFilterDialog", filter_method="gaussian", matrix_size=5, pass_count=1, sigma=1.0, apply_all_layers=True):
                            self.window.filter_active_image()
                        item = self.experiment.get(item.item_id)
                        item.all_chunks = False
                    self.console.push(line.format(f"{name}_tif"))
                    self.show(item)
                    self.window.set_item_chunk(item.item_id, 1)
                    variable = "stack" if smoothed else "result"  # (a second one, where the line was the first step)
                    self.assert_does_the_same(self.made_by(self.window.average_active_stack), f"{variable} = {variable}[1]")

    def test_xmcd_within_one_chunk(self) -> None:
        item = self.load("ts", np.stack([frames()[:4], frames(seed=9)[:4]]))
        self.window.set_item_chunk(item.item_id, 1)
        self.assert_does_the_same(self.made_by(self.window.calculate_split_stack_xmcd), "stack = stack[1]")

    def test_each_chunk_by_its_own(self) -> None:
        item, flat = self.load("ts", np.stack([frames(), frames(seed=9)])), self.load("flats", 1 + np.stack([frames(seed=3), frames(seed=4)]))
        self.show(item)
        item.all_chunks = True
        with history.patch.object(history.QInputDialog, "getText", return_value=("", True)):
            divided = self.made_by(self.window.normalize_active_stack_by_stack, flat)
        with self.assertRaisesRegex(NothingToWrite, "each chunk was divided by one of its own"):
            written(self.experiment, divided, self.words())

    def moved(self, first, second, step: float, calculation: bool = False):
        """What an interactive window saves with w2 moved by ``step``."""
        with history.patch.object(self.window, "_select_xmcd_sources", return_value=(first, second)):
            (self.window.open_interactive_image_calculation if calculation else self.window.open_interactive_xmcd)()
        window = self.window.interactive_xmcd_windows[-1]
        self.addCleanup(window.close)
        if step:
            window.spin_drift.setValue(step)
            window.drift(1, 1)
        return self.made_by(window.save_requested.emit)

    def test_a_small_xmcd_moved_by_hand(self) -> None:
        """The window moves w2 in double precision: from float32 the macro was
        3e-8 off, and Check said Not the same."""
        w1, _w2, _truth = pair(noise=0.5)
        first, second = self.load("CL", w1[None]), self.load("CR", w1[None] * 1.0001)
        self.assert_does_the_same(self.moved(first, second, 0.01), "w2 = Shift(w2.astype(float), 0.01, 0.01)")

    def test_an_image_that_is_in_the_other_one_too(self) -> None:
        """w2 of the first window was moved in place: the second one, which
        takes it as w1, got it moved."""
        first, second = self.load("CL", frames()[:1]), self.load("CR", frames()[1:2])
        xmcd = self.moved(first, second, 1.5)
        for pair_ in ((second, xmcd), (xmcd, xmcd)):
            for step in (0.0, 2.0):
                self.assert_does_the_same(self.moved(*pair_, step, calculation=True))

    def test_the_other_way_up_in_a_calculation(self) -> None:
        first, second = self.load("CL", frames()[:1]), self.load("CR", frames()[1:2])
        second.stack.data_array.coords["y"] = second.stack.data_array.coords["y"][::-1].values
        self.window.experiment.update_stack(second.item_id, type(second.stack).from_xarray(second.stack.data_array, name="CR"))
        result = self.moved(first, self.show(second), 1.5, calculation=True)
        self.assertEqual(history_in(result.stack.data_array.attrs)[0]["w2_turned"], ["y"])


if __name__ == "__main__":
    unittest.main()
