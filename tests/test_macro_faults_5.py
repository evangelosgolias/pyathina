"""Faults that random round trips found in From History (2026-12-26)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from pyathina.history_macro import compared
from pyathina.models import ImageStack
from tests.test_macro_faults_4 import _Lines


class CheckTests(unittest.TestCase):
    def test_whole_numbers_that_differ_are_told(self) -> None:
        # The least and the largest value were looked for from infinity on,
        # which numpy does not put beside whole numbers.
        values = np.arange(32).reshape(2, 4, 4)
        for kind in ("float32", "uint8", "uint16", "int16", "complex64"):
            with self.subTest(kind):
                item = SimpleNamespace(full_stack=ImageStack(values.astype(kind), name="b"), name="b", profile=None)
                same, said = compared(item, ImageStack((values + 1).astype(kind), name="b").data_array)
                self.assertFalse(same)
                self.assertIn("32 of 32 values of b differ, by up to 1 (they go from 0 to 31)", said)


class LayerTests(_Lines):
    def test_a_range_of_layers_by_xarrays_methods_is_a_stack(self) -> None:
        # It was taken for a single image, and what came after was left out.
        for number, (first, then) in enumerate((
            ("isel(z=slice(0, 2))", "[0]"),
            ("isel(z=[2, 0])", "[1:]"),
            ("sel(z=slice(0, 2))", "[1:]"),
            ("sel(z=[0, 2], method='nearest')", "[1]"),
            ("sortby('z', ascending=False)", "[::-1]"),
            ("head(z=2)", "[1]"),
        )):
            with self.subTest(first):
                name = f"b{number}"
                self.line(f"{name} = Load({self.file('plus')})")
                self.line(f"{name} = {name}.{first}")
                self.line(f"{name} = {name}{then}")
                self.both(name, f"stack = stack.{first}", f"stack = stack{then}")

    def test_a_comparison_is_kept_as_numbers(self) -> None:
        # The macro went on with true and false: a 5 put into them was a 1, and
        # + of two was an "or".
        self.line(f"m = Load({self.file('minus')})")
        level = float(np.median(self.item("m").stack.data))
        for number, (mode, lines) in enumerate((
            ("python", (f"{{}} = {{}} > {level}", "{}[0] = 5")),
            ("python", (f"{{}} = ~({{}} > {level}) | np.isnan(m)", f"{{}} = {{}} + (m > {level})")),
            ("python", (f"{{}} = ({{}} > {level}) + (m > {level})",)),
            ("igor", (f"{{}} = {{}} > {level}", "{} = m + 0.5")),
            ("igor", (f"{{}} = ({{}} > {level}) + (m > {level})",)),
            ("igor", (f"{{}} = ({{}} > {level}) * m - ({{}} > {level})",)),
        )):
            with self.subTest(mode, lines=lines):
                name = f"b{number}"
                self.line(f"{name} = Load({self.file('plus')})")
                for line in lines:
                    (self.igor if mode == "igor" else self.line)(line.replace("{}", name))
                self.both(name)

    def test_what_comes_of_windows_is_a_wave(self) -> None:
        # It was xarray's own data in the macro, and the next command stopped it.
        for number, (first, then) in enumerate((
            ("rolling(z=2).mean()", "RotateImage({}, 90)"),
            ("rolling(z=2, min_periods=1).max()", "{}[1:]"),
            ("coarsen(z=2, boundary='trim').mean()", "Shift({}, 1.5, -2)"),
            ("cumulative('z').sum()", "{} - {}[0]"),
        )):
            with self.subTest(first):
                name = f"b{number}"
                self.line(f"{name} = Load({self.file('plus')})")
                self.line(f"{name} = {name}.{first}")
                self.line(f"{name} = {then.replace('{}', name)}")
                self.both(name, f"stack = stack.{first}")

    def test_one_layer_by_xarrays_methods_is_an_image(self) -> None:
        self.line(f"b = Load({self.file('plus')})")
        self.line("b = b.isel(z=1)")
        self.line("b = b[0]")
        made, _same, _said = self.macro_of(self.item("b"))
        self.assertIn("a single image", str(made.left_out[0]))


if __name__ == "__main__":
    unittest.main()
