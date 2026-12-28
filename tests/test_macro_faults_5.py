"""Faults that random round trips found in From History (2026-12-26)."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile

from pyathina.history_macro import compared, written
from pyathina.io import load_stack_auto
from pyathina.models import ImageStack
from pyathina.source_files import source_data_paths
from pyathina.text_spectra import load_text_spectra
from tests.test_console_steps import frames
from tests.test_macro_faults_4 import OWN, _Lines
from tests.test_softimax_files import SoftimaxPtychographyTests, write_stxm_header, write_xim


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


class SeveralInOneLineTests(_Lines):
    """A line that makes two datasets is left out: what its result goes on
    from is written for it, not the first dataset that the line read."""

    def begins_with(self, *lines: str, from_files: bool = True) -> list[str]:
        """The files (or the raw dataset) that the macro of ``r`` starts from."""
        for line in lines:
            self.line(line)
        self.line("r = RotateImage(r, 90)")
        made = written(self.experiment, self.item("r"), self.words(), from_files=from_files)
        self.assertIn("several lines typed together", str(made.left_out[0]))
        self.experiment.remove(self.item("r").item_id)
        first = made.given[0]
        return [Path(file).name for file in first.files] or [first.called]

    def test_a_flat_field_loaded_beside_its_dark_image(self) -> None:
        self.paths["dark"] = self.folder / "dark.tif"
        tifffile.imwrite(self.paths["dark"], np.full(frames().shape[1:], 0.25, np.float32))
        self.line(f"back = Load({self.file('dark')}); flat = Load({self.file('flat')}) - back")
        self.line(f"r = Normalise(Load({self.file('plus')}) - back, flat)")
        made, _same, _said = self.macro_of(self.item("r"), own=OWN)
        self.assertEqual({one.name: [Path(file).name for file in one.files] for one in made.given}, {
            "file": ["plus.tif"], "back_file": ["dark.tif"], "flat_file": ["flat.tif"],
        })
        self.assertIn("stack = Normalise(Load(file) - back, flat)", made.text)

    def test_the_file_that_the_result_goes_on_from(self) -> None:
        minus, flat, plus = (f"Load({self.file(name)})" for name in ("minus", "flat", "plus"))
        self.line(f"a = {plus}")
        for lines, file in (
            ([f"dark = {minus}; r = {plus} - dark"], "plus.tif"),
            ([f"c = 2; r = {minus} - a"], "minus.tif"),
            ([f"c = 2; r = {minus} - {flat}"], "minus.tif"),
            ([f"c = 2; r = {flat} * {minus}"], "minus.tif"),  # (an image times a stack)
            ([f"dark = {minus}; w = {plus} - dark; r = w * 2"], "plus.tif"),
            ([f"dark = {minus}; r = dark * 0 + {plus}"], "minus.tif"),
            ([f"c = 2; r = a - {minus}"], "plus.tif"),
        ):
            with self.subTest(lines):
                self.assertEqual(self.begins_with(*lines), [file])

    def test_the_raw_dataset_that_the_result_goes_on_from(self) -> None:
        for name in ("plus", "minus"):  # as Import loads them: without a step
            self.experiment.add_stack(load_stack_auto(self.paths[name]), name=name)
        for line, name in (
            ("level = minus.mean(); r = plus - level", "plus"), ("c = 2; r = plus / minus", "plus"),
            ("level = plus * 2; r = minus / plus", "minus"), (f"c = 2; r = plus - Load({self.file('minus')})", "plus"),
        ):
            with self.subTest(line):
                self.assertEqual(self.begins_with(line, from_files=False), [name])
                self.assertEqual(self.begins_with(line), [f"{name}.tif"])


class FileTests(_Lines):
    def test_a_column_of_a_text_file(self) -> None:
        layer = np.arange(float(len(frames())))
        columns = np.c_[layer, 1 + 0.1 * layer, 300 - layer, 5 + layer]
        for name, heads in (("log_1", "Energy (eV)\tI0\tRing\tDrain"), ("log_2", "Energy (eV)\tI0\tTotal I0\tDrain")):
            path = self.folder / f"{name}.txt"
            np.savetxt(path, columns, header=heads, delimiter="\t", comments="")
            for spectrum in load_text_spectra(path):
                self.experiment.add_profile(spectrum, name=spectrum.name, kind="spectrum")
        self.line(f"a = Load({self.file('plus')})")
        for name, part in (("log_1_I0", "_I0"), ("log_1_Ring", "_Ring"), ("log_2_I0", "log_2_I0"), ("log_2_Total_I0", "_Total_I0")):
            with self.subTest(name):
                self.line(f"r = Normalise(a, {name})")
                self.both("r")
                made = self.assert_does_the_same(self.item("r"), own=OWN)
                self.assertIn(f"_file, {part!r})", made.text)
                self.experiment.remove(self.item("r").item_id)
        # Another column of the file does not stand for one that is gone.
        self.line("r = Normalise(a, log_1_I0)")
        self.experiment.remove(self.item("log_1_I0").item_id)
        made = written(self.experiment, self.item("r"), self.words(), from_files=False)
        self.assertIn("log_1_I0 is not in the experiment", made.given[1].missing)

    def test_files_that_are_read_along_are_not_loaded(self) -> None:
        energies = np.arange(700.0, 703.0)
        write_stxm_header(
            self.folder / "scan.hdr", x=np.arange(9) * 0.1, y=np.arange(8) * 0.1, energies=energies,
            scan_type="NEXAFS Image Scan", flags="Image Stack", images=list(enumerate(energies)),
        )
        for number in range(3):
            write_xim(self.folder / f"scan_a{number:03d}.xim", 100 + number + np.arange(72).reshape(8, 9))
        ptycho = SoftimaxPtychographyTests()._write_scan(self.folder)
        for path in (self.folder / "scan.hdr", ptycho):
            item = self.experiment.add_stack(load_stack_auto(path), name="s")
            self.line("r = s / 2")
            self.line("t = Normalise(r, s[0])")  # as the second dataset, too
            with self.subTest(path.name):
                self.both("r")
                made = self.assert_does_the_same(self.item("t"), own=OWN)
                self.assertEqual({file for one in made.given for file in one.files}, {str(path)})
                self.assertLessEqual(  # and nothing writes over any of them
                    {self.folder.resolve() / name for name in ("scan_a001.xim", "scan.hdr")} if path.suffix == ".hdr"
                    else {ptycho.resolve(), ptycho.resolve().with_name("ptycho_000043_eiger.hdf5")},
                    source_data_paths(self.experiment),
                )
            for name in ("r", "t"):
                self.experiment.remove(self.item(name).item_id)
            self.experiment.remove(item.item_id)
        (self.folder / "alone").mkdir()
        for path in self.folder.glob("scan*"):
            path.replace(self.folder / "alone" / path.name)
        self.line(f"r = Average(Load({str(self.folder / 'alone')!r}))")
        made = self.assert_does_the_same(self.item("r"), own=OWN)
        self.assertEqual([Path(file).name for one in made.given for file in one.files], ["scan.hdr"])


if __name__ == "__main__":
    unittest.main()
