"""From History: the macro that athina writes from the steps of a dataset does
the same as the buttons did, value by value."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import tifffile
import xarray as xr
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QInputDialog, QMessageBox

from pyathina import app_image_operations, app_macros
from pyathina.drift import METHODS
from pyathina.experiment import Experiment
from pyathina.history_macro import NothingToWrite, Words, tried, written
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.io import load_stack_auto, load_stacks_from_files
from pyathina.macros import MacroFile, names_for, run
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from pyathina.xy_curves import curve_over
from tests import nexus_files
from tests.main_window_case import MainWindowTestCase, change_scaling, click_box, give_scaling, type_scaling
from tests.test_console_steps import SHIFTS, frames


class _Written:
    """Writes the macro of a dataset, runs it on the raw data and compares."""

    experiment: Experiment
    console: WaveConsole
    folder: Path

    def names(self) -> dict:
        return names_for(self.console)

    def words(self, macros: dict | None = None) -> Words:
        names = self.names()
        return Words({name.casefold(): name for name, value in names.items() if callable(value)}, frozenset(names), macros or {})

    def macro_of(self, item, *, own: str = "", **options):
        """(the macro, whether it gives the same, that in words)."""
        file = MacroFile(self.folder / "macros.py", self.names)
        file.write(own)
        macros = {macro.name: file.record(macro.name) for macro in file.macros()}
        made = written(self.experiment, item, self.words(macros), **options)
        self.assertEqual([one.missing for one in made.given if one.missing], [], made.text)
        file.write(f"{own}\n\n{made.text}")
        before = [one.item_id for one in self.experiment.items()], self.console.steps_made
        same, said = tried(self.console, file, made, item)
        self.assertIsNotNone(same, f"{said}\n{made.text}")
        self.assertEqual(before, ([one.item_id for one in self.experiment.items()], self.console.steps_made))  # nothing stays
        return made, same, said

    def assert_does_the_same(self, item, *lines: str, **options):
        """Its macro gives the dataset again, and has these lines."""
        made, same, said = self.macro_of(item, **options)
        self.assertTrue(same, f"{said}\n{made.text}")
        self.assertEqual([str(left) for left in made.left_out], [])
        text = re.sub(r",\n +", ", ", made.text)  # (a long line is broken)
        for line in lines:
            self.assertIn(line, [one.strip() for one in text.splitlines()], made.text)
        self.assertLessEqual(max(map(len, made.text.splitlines())), 104, made.text)
        return made


class ConsoleTests(_Written, unittest.TestCase):
    """Datasets made in the console."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        values = frames()
        self.paths = {}
        for name, data in (("plus", values), ("minus", values * 0.8), ("flat", 1 + 0.1 * np.random.default_rng(5).random(values.shape[1:]))):
            self.paths[name] = self.folder / f"{name}.tif"
            tifffile.imwrite(self.paths[name], data.astype(np.float32))
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            for one in text.splitlines():
                self.console.push(one)
            if "\n" in text:
                self.console.push("")
        said = out.getvalue()
        self.assertNotIn("Error", said, text)
        return said

    def item(self, name: str):
        found = self.console.find_wave(name)
        self.assertIsNotNone(found, name)
        return found

    def file(self, name: str) -> str:
        return repr(str(self.paths[name]))

    def test_steps_of_a_script_are_called_so(self) -> None:
        # "Bin (there is no command for it yet)": there is one.
        self.line(f"a = Load({self.file('plus')})")
        made = self.console.session.apply("bin", "a", x=2, name="b")
        with self.assertRaisesRegex(NothingToWrite, r"Bin \(made by a script"):
            written(self.experiment, made, self.words())

    def test_a_curve_made_of_two_is_not_as_loaded(self) -> None:
        for name in ("signal", "field"):
            self.line(f"{name} = np.arange(5.0)")
        y, x = self.item("signal"), self.item("field")
        made = self.experiment.add_profile(curve_over(y, x)[0], name="signal_vs_field", kind="Y vs X")
        with self.assertRaisesRegex(NothingToWrite, "signal_vs_field was made of signal, field: that step cannot"):
            written(self.experiment, made, self.words())
        alone = self.experiment.add_profile(xr.DataArray(np.arange(5.0), dims=("x",)), name="alone", kind="Text spectrum")
        with self.assertRaisesRegex(NothingToWrite, "alone: it is as it was loaded"):
            written(self.experiment, alone, self.words())

    def test_lines_one_after_the_other(self) -> None:
        for line in (f"a = Load({self.file('plus')})", "b = Drift(a)", "avg = Average(b)", "x = (avg - 3) / 2"):
            self.line(line)
        made = self.assert_does_the_same(
            self.item("x"), "stack = Load(file)", "stack = Drift(stack)", "stack = Average(stack)", "stack = (stack - 3) / 2",
        )
        self.assertEqual((made.name, [one.kind for one in made.given]), ("drift_average", ["file"]))

    def test_everything_in_one_line(self) -> None:
        self.line(f"y = XMCD(Average(Load({self.file('plus')})), Average(Load({self.file('minus')})))")
        self.assert_does_the_same(self.item("y"), "stack = XMCD(Average(Load(file)), Average(Load(file_2)))")

    def test_other_datasets_with_what_was_done_to_them(self) -> None:
        for line in (
            f"a = Load({self.file('plus')})", f"m = Load({self.file('minus')})", f"fl = Load({self.file('flat')})",
            "a = Average(Drift(Normalise(a, fl)))", "m = Average(Drift(Normalise(m, fl), 'Phase'))", "q = (a - m) / (a + m)",
        ):
            self.line(line)
        made = self.assert_does_the_same(self.item("q"), "stack = (stack - m) / (stack + m)")
        self.assertEqual(sorted(Path(one.files[0]).name for one in made.given), ["flat.tif", "minus.tif", "plus.tif"])
        # They are changed, or gone, later: it is what they were then that counts.
        self.line("m = m * 100")
        self.line("KillWaves(a, fl)")
        self.assert_does_the_same(self.item("q"))

    def test_changes_in_place(self) -> None:
        self.line(f"b = Load({self.file('plus')})")
        for line in ("b[0] = 5", "b += 1", "b[1, 3:9] *= 2"):
            self.line(line)
        self.assert_does_the_same(self.item("b"), "stack[0] = 5", "stack += 1")
        # A dataset that the macro is given stays as it is.
        self.line(f"raw = Load({self.file('plus')})")
        self.line("c = raw + 1")
        self.line("c[0] = 7")
        before = np.array(self.item("raw").stack.data)
        made = self.assert_does_the_same(self.item("c"), "result = stack + 1", "result[0] = 7", from_files=False)
        self.assertEqual([one.kind for one in made.given], ["dataset"])
        np.testing.assert_array_equal(self.item("raw").stack.data, before)

    def test_a_block_with_several_datasets(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("if True:\n    d = Drift(a)\n    n = d.shape[0]\n    unused = a * 7\n    e = Average(d) / n\n")
        with self.assertRaisesRegex(NothingToWrite, "No steps are recorded for a: it is as it was loaded"):
            written(self.experiment, self.item("a"), Words({}, frozenset()))
        made, same, _said = self.macro_of(self.item("e"))
        self.assertFalse(same)
        self.assertIn("a line that athina cannot follow", str(made.left_out[-1]))  # said, not guessed

    def test_what_cannot_be_written_is_said_each_time(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("_d = Drift(a)")
        self.line("e = Average(_d)")
        made, same, said = self.macro_of(self.item("e"))
        self.assertFalse(same)
        self.assertIn("Not the same: the macro gives 128 × 128 × 5", said)
        self.assertEqual([str(left) for left in made.left_out], ["e = Average(_d) (it uses _d, which was no dataset)"])
        self.assertIn("stack = Drift(stack)", made.text)  # what is known of the line
        self.assertIn("print('Left out: e = Average(_d) (it uses _d, which was no dataset)')", made.text)

    def test_a_macro_of_the_user(self) -> None:
        own = "SCALE = 3\ndef scaled(file, times=2):\n    return {'big': Load(file) * times * SCALE, 'mean': Average(Load(file))}\n"
        file = MacroFile(self.folder / "macros.py", self.names)
        file.write(own)
        done = run(self.console, file, "scaled", {"file": self.paths["plus"], "times": 4}, self.paths["plus"])
        self.assertEqual(done.names, ["plus_big", "plus_mean"])
        for name, key in (("plus_big", "big"), ("plus_mean", "mean")):
            self.assert_does_the_same(self.item(name), f"stack = scaled(file, times=4)['{key}']", own=own)
        made = written(self.experiment, self.item("plus_big"), self.words({"scaled": "def scaled(file): pass\n"}))
        self.assertEqual(made.unsure, ["The macro scaled has been changed since."])
        with self.assertRaisesRegex(NothingToWrite, "none of its steps can be written"):  # it is gone
            written(self.experiment, self.item("plus_big"), self.words())

    def test_a_spectrum(self) -> None:
        self.line(f"a = Load({self.file('plus')})")
        self.line("s = Spectrum(Drift(a), 5, 6, 20, 30, statistic='sum')")
        self.assert_does_the_same(self.item("s"), "stack = Spectrum(Drift(stack), 5, 6, 20, 30, statistic='sum')")

    def test_a_curve_that_ends_as_a_plain_array(self) -> None:
        self.line(f"s = Spectrum(Load({self.file('plus')}), 10, 20, 60, 50)")
        self.line("r = np.asarray(s) - 1")
        self.assert_does_the_same(self.item("r"))

    def test_the_datasets_of_one_file_are_not_taken_for_each_other(self) -> None:
        paths, rng = [str(self.folder / f"parts_{number}.nxs") for number in range(2)], np.random.default_rng(3)
        for path in paths:
            with nexus_files.writing(Path(path)) as h5:
                entry = nexus_files.entry(h5)
                for name in ("a", "b"):
                    curve = nexus_files.group(entry, name, "NXdata", signal="counts", axes=["energy"])
                    nexus_files.field(curve, "counts", rng.random(5))
                    nexus_files.field(curve, "energy", np.arange(700.0, 705.0), "eV")
                for name in ("i", "j"):
                    images = nexus_files.group(entry, name, "NXdata", signal="data")
                    nexus_files.field(images, "data", rng.random((4, 6, 7)))
        for name, part in (("a", "a/counts"), ("b", "b/counts"), ("i", "i/data"), ("j", "j/data")):
            self.line(f"{name} = Load({paths[0]!r}, {part!r})")
        for name in "ij":
            self.line(f"both_{name} = Load({paths!r}, '{name}/data')")
        self.line("c = b * 2 + 1")
        self.line("k = Average(j)")
        self.line("d = Average(j) - Average(i)")
        self.line("e = Average(both_j) - Average(both_i)")
        for name, given in (("c", ["b"]), ("k", ["j"]), ("d", ["j", "i"]), ("e", ["both_j", "both_i"])):
            made = self.assert_does_the_same(self.item(name), from_files=False)
            self.assertEqual([(one.kind, one.called) for one in made.given], [("dataset", one) for one in given])
        # The other one of the file does not stand for one that is gone: it is read again.
        for name in ("b", "j", "both_j"):
            self.experiment.remove(self.item(name).item_id)
        for name, part, kinds in (
            ("c", "/entry/b/counts", ["file"]), ("k", "/entry/j/data", ["file"]), ("e", "/entry/j/data", ["files", "dataset"]),
        ):
            made = self.assert_does_the_same(self.item(name), from_files=False)
            self.assertEqual([one.kind for one in made.given], kinds)
            self.assertIn(repr(part), made.text)

    def test_several_files_and_patterns(self) -> None:
        for number in range(4):
            tifffile.imwrite(self.folder / f"im_{number}.tif", frames()[number].astype(np.float32))
        listed = [str(self.folder / f"im_{number}.tif") for number in (2, 0, 3, 1)]
        self.line(f"a = Load({listed!r})")
        self.line("p = Average(a[1:])")
        made = self.assert_does_the_same(self.item("p"), "stack = Load(files)", "stack = Average(stack[1:])")
        self.assertEqual([Path(path).name for path in made.given[0].files], [Path(path).name for path in listed])
        self.line(f"t = Average(Load({str(self.folder / 'im_*.tif')!r}))")
        self.assert_does_the_same(self.item("t"), "stack = Average(Load(files))")


class _Buttons(_Written, MainWindowTestCase):
    """Works in athina's main window as a user does."""

    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.console = self.window._console_window().console
        self.experiment = self.window.experiment
        self.boxes: list[str] = []
        for name in ("warning", "information", "critical", "question"):
            box = patch.object(
                QMessageBox, name, side_effect=lambda *args, name=name: (
                    QMessageBox.StandardButton.Yes if name == "question" else self.boxes.append(str(args[2:3]))
                ),
            )
            box.start()
            self.addCleanup(box.stop)

    def load(self, name: str, values, **attrs):
        """A stack loaded from a file of its own, as Import does it."""
        path = self.folder / f"{name}.tif"
        values = np.asarray(values, dtype=np.float32)
        tifffile.imwrite(path, values, **({"imagej": True, "metadata": {"axes": "TZYX"}} if values.ndim == 4 else {}))
        stack = load_stack_auto(path)
        stack.data_array.attrs.update(attrs)
        return self.show(self.experiment.get(self.window.add_stack_to_experiment(stack)))

    def show(self, item):
        self.window.display_experiment_item(item.item_id)
        self.window.workspace.select_datasets([item.item_id])
        self.window._set_active_window(item.item_id)
        self.app.processEvents()
        return item

    def made_by(self, action, *others):
        """The new dataset that ``action()`` makes (with ``others`` selected);
        the shown one when it works in place."""
        shown = self.experiment.get(self.window.active_window_id)
        if others:
            self.window.workspace.select_datasets([item.item_id for item in others])
        before = {item.item_id for item in self.experiment.items()}
        action()
        self.app.processEvents()
        self.assertEqual(self.boxes, [])
        new = [item for item in self.experiment.items() if item.item_id not in before and item.kind != "backup"]
        return new[-1] if new else self.experiment.get(shown.item_id)

    def dialog(self, name: str, module=app_image_operations, **answers):
        made = MagicMock()
        made.exec.return_value = QDialog.DialogCode.Accepted
        for key, value in answers.items():
            getattr(made, key).return_value = value
        return patch.object(module, name, return_value=made)

    def align(self, item, auto_roi: bool = False, method: str = "", **settings) -> None:
        self.show(item)
        if method:
            self.window._alignment_method_buttons()[METHODS[method]].setChecked(True)
        for name, value in settings.items():
            widget = getattr(self.window.processing, name)
            widget.setChecked(value) if isinstance(value, bool) else widget.setValue(value)
        self.window.run_alignment(auto_roi=auto_roi)
        self.assertEqual(self.boxes, [])
        self.assertTrue(self._wait_until(lambda: not self.window._alignment_running, 40))
        self.app.processEvents()


class ButtonTests(_Buttons):
    """Datasets made with the buttons and menus."""

    def test_drift_and_average(self) -> None:
        item = self.load("w034", frames())
        self.align(item, auto_roi=True)
        average = self.made_by(self.window.average_active_stack)
        made = self.assert_does_the_same(average, "stack = Load(file)", "stack = Drift(stack)", "stack = Average(stack)")
        self.assertEqual(made.name, "drift_average")
        # The same from the raw dataset: its backup.
        self.assert_does_the_same(average, "result = Drift(stack)", "result = Average(result)", from_files=False)
        self.show(item)
        gone = self.made_by(self.window.average_and_delete_active_stack)
        self.assertIsNone(self.experiment.get(item.item_id))
        self.assert_does_the_same(gone, "stack = Drift(stack)")

    def test_every_way_to_measure_a_drift(self) -> None:
        raw = frames()
        for number, (settings, line) in enumerate((
            ({}, "stack = Drift(stack, region='all')"),
            ({"method": "Phase"}, "stack = Drift(stack, 'Phase', region='all')"),
            ({"method": "Feature"}, "stack = Drift(stack, 'Feature')"),
            ({"method": "Registration"}, "stack = Drift(stack, 'Registration')"),
            ({"chk_cumulative_alignment": True}, "stack = Drift(stack, region='all', step_by_step=True)"),
            ({"method": "Registration", "chk_allow_rotation": True, "chk_allow_scale": True},
             "stack = Drift(stack, 'Registration', allow=('rotation', 'scale'))"),
            ({"spin_reference": 2, "spin_upsample": 20}, "stack = Drift(stack, reference=2, region='all', subpixel=20)"),
            ({"chk_whole_pixels": True}, "stack = Drift(stack, region='all', whole_pixels=True)"),
        )):
            with self.subTest(settings=settings):
                item = self.load(f"d{number}", raw)
                self.panel_as_it_comes()
                self.align(item, **settings)
                self.assert_does_the_same(item, line)
        item = self.load("regions", raw)
        self.panel_as_it_comes()
        self.align(item, auto_roi=True, spin_auto_roi_count=3)
        self.assert_does_the_same(item, "stack = Drift(stack, regions=3)")

    def panel_as_it_comes(self) -> None:
        panel = self.window.processing
        self.window._alignment_method_buttons()[METHODS["Correlation"]].setChecked(True)
        for name in (
            "chk_allow_rotation", "chk_allow_scale", "chk_allow_skew", "chk_whole_pixels", "chk_alignment_roi", "chk_cumulative_alignment",
        ):
            getattr(panel, name).setChecked(False)
        panel.spin_reference.setValue(0)
        panel.spin_upsample.setValue(10)
        panel.spin_auto_roi_count.setValue(5)

    # ............................................................ one after the other
    def test_a_line_after_a_step_by_a_button(self) -> None:
        """What a line gives has no file: the raw data are still those of the
        file that the first step was made on."""
        other = self.load("other", frames()[::-1] * 0.5)
        self.window.flip_active_stack()
        item = self.load("w", frames())
        self.window.flip_active_stack()  # (in place, without a backup)
        self.console.push(f"r1 = Average(W({item.name!r}))")
        self.console.push(f"r2 = W({item.name!r}) - W({other.name!r})")
        self.assertEqual(self.boxes, [])
        r1, r2 = (self.console.find_wave(name) for name in ("r1", "r2"))
        made = self.assert_does_the_same(r1, "stack = Load(file)", "stack = Reverse(stack)", "stack = Average(stack)")
        [given] = made.given
        self.assertEqual((given.kind, len(given.files)), ("file", 1))
        self.assertTrue(os.path.samefile(given.files[0], self.folder / "w.tif"))  # (Windows has two names for a folder)
        made = self.assert_does_the_same(r2, "stack = Load(file)", "stack = Reverse(stack)")
        self.assertEqual([one.kind for one in made.given], ["file", "file"])

    def test_resampling_after_a_line_keeps_the_layers_of_4d_data(self) -> None:
        """The macro took the number of chunks for that of the layers."""
        values = frames()[:, :64, :64]
        self.load("w", np.stack([values, values[::-1] * 1.1]))
        self.console.push("r1 = W('w.tif') * 2")
        item = self.show(self.console.find_wave("r1"))
        item.all_chunks = True
        with self.dialog("ResamplingDialog", target_shape=(5, 40, 64), interpolation_method="linear"):
            made = self.made_by(self.window.resample_active_image)
        self.assertEqual(made.full_stack.data.shape, (2, 5, 40, 64))
        self.assert_does_the_same(made, "result = Resample(result, result.shape[-3], 40, result.shape[-1])")

    def test_the_dataset_that_a_path_in_a_line_means(self) -> None:
        """Two folders with a dataset of one name gave w - w, and a dataset out
        of an HDF5 file, whose name has : and / in it, was not found."""
        for folder, values in (("plus", frames()), ("minus", frames()[::-1] * 0.3)):
            (self.folder / folder).mkdir()
            tifffile.imwrite(self.folder / folder / "w.tif", values.astype(np.float32))
            made = self.experiment.create_folder(folder, parent_id=self.experiment.root_folder_id)
            self.experiment.set_current_folder(made.folder_id)
            self.window.add_stack_to_experiment(load_stack_auto(self.folder / folder / "w.tif"))
        self.console.push("near = w_tif / W('root:plus:w.tif')")  # (in minus)
        near = self.console.find_wave("near")
        for path in ("..:plus:w.tif", "::plus:w_tif", "./../plus/w.tif"):
            self.console.push(f"up = W('{path}') * 2")
            self.assert_does_the_same(self.console.find_wave("up"))
        self.experiment.set_current_folder(self.experiment.root_folder_id)
        for name, line in (
            ("d", "W('root:plus:w.tif') - W('root:minus:w.tif')"), ("e", "W('minus/w_tif') / W(':plus:w_tif')"),
            ("f", "W('plus:w.tif') - W('root:plus:w.tif') / 2"),
        ):
            with self.subTest(line=line):
                self.console.push(f"{name} = {line}")
                made = self.assert_does_the_same(self.console.find_wave(name))
                self.assertEqual(len(made.given), 1 if name == "f" else 2)
        with self.assertRaisesRegex(NothingToWrite, "several datasets called w.tif"):  # no guess
            written(self.experiment, near, self.words())
        path = self.folder / "two.h5"
        with h5py.File(path, "w") as h5:
            h5["entry/a"], h5["entry/b"] = (frames() * factor for factor in (1.0, 0.4))
        for part in ("entry/a", "entry/b"):
            self.show(self.experiment.get(self.window.add_stack_to_experiment(load_stack_auto(path, dataset_path=part))))
            self.window.flip_active_stack()
        self.console.push("g = W('two.h5:/entry/a') - W('root:two.h5:/entry/b')")
        self.assert_does_the_same(self.console.find_wave("g"), "stack = Load(file, '/entry/a')", "stack = Reverse(stack)")

    def test_steps_with_a_window_of_their_own(self) -> None:
        item = self.load("w", frames())
        window = self.window
        steps = (
            (self.dialog("BinningDialog", factors=(1, 2, 2)), window.bin_active_image, "stack = Bin(stack, 2)"),
            (self.dialog("BinningDialog", factors=(2, 3, 2)), window.bin_active_image, "stack = Bin(stack, 2, y=3, z=2)"),
            (self.dialog("ResamplingDialog", target_shape=(5, 60, 64), interpolation_method="cubic"), window.resample_active_image,
             "stack = Resample(stack, stack.shape[-3], 60, 64, method='cubic')"),
            (self.dialog("BackgroundRemovalDialog", background_method="surface", polynomial_order=2, apply_all_layers=True, use_roi=False),
             window.remove_active_background, "stack = Background(stack, 2)"),
            (self.dialog("BackgroundRemovalDialog", background_method="x_profile", polynomial_order=1, apply_all_layers=True, use_roi=False),
             window.remove_active_background, "stack = Background(stack, method='x_profile')"),
            (self.dialog("FlattenBackgroundDialog", array_size=21, pass_count=2, flattening_method="average",
                         flattening_kind="multiplicative", apply_all_layers=True),
             window.flatten_active_background, "stack = Flatten(stack, 21, passes=2, method='average', divide=True)"),
            (self.dialog("ImageFilterDialog", filter_method="gaussian", matrix_size=5, pass_count=1, sigma=1.0, apply_all_layers=True),
             window.filter_active_image, "stack = Smooth(stack, 5)"),
            (self.dialog("ImageFilterDialog", filter_method="unsharp", matrix_size=5, pass_count=2, sigma=1.5, apply_all_layers=True),
             window.filter_active_image, "stack = Smooth(stack, 5, method='unsharp', passes=2, sigma=1.5)"),
            (self.dialog("ImageFilterDialog", filter_method="median", matrix_size=3, pass_count=1, sigma=1.0, apply_all_layers=False),
             window.filter_active_image,
             "stack = Repeat(stack, 'apply_image_filter', method='median', matrix_size=3, passes=1, apply_to='current_layer', current_layer=0)"),
            (self.dialog("ThresholdDialog", threshold_method="otsu", threshold_value=0.0, polarity="dark", output_mode="binary",
                         apply_all_layers=True),
             window.threshold_active_image, "stack = Repeat(stack, 'threshold_image', method='otsu', polarity='dark', output='binary')"),
            (self.dialog("EdgeDetectionDialog", edge_method="scharr", matrix_size=3, pass_count=1, thresholds=(50.0, 150.0), apply_all_layers=True),
             window.detect_active_edges, "stack = Edges(stack, 'scharr', 3)"),
        )
        for number, (answers, action, line) in enumerate(steps):
            with self.subTest(line=line):
                item = self.load(f"s{number}", frames())
                with answers:
                    result = self.made_by(action)
                self.assert_does_the_same(result, line)

    def test_a_region_a_line_and_a_layer_alone(self) -> None:
        item = self.load("w", frames())
        display = self.window.stack_display_windows[item.item_id]
        x, y = item.stack.x_coords, item.stack.y_coords
        display.show_roi(True)
        display.viewer.set_roi(float(x[10]), float(y[20]), float(x[70] - x[10]), float(y[90] - y[20]))
        with self.dialog("BackgroundRemovalDialog", background_method="surface", polynomial_order=1, apply_all_layers=True, use_roi=True):
            result = self.made_by(self.window.remove_active_background)
        made = self.assert_does_the_same(result)
        self.assertRegex(made.text, r"Background\(stack, region=\(\d+, \d+, \d+, \d+\)\)")
        item = self.load("one", frames())
        alone = self.dialog("BackgroundRemovalDialog", background_method="surface", polynomial_order=1, apply_all_layers=False, use_roi=False)
        with alone:
            self.window.remove_active_background()
        with self.assertRaisesRegex(NothingToWrite, "one.tif: none of its steps can be written as a macro"):
            written(self.experiment, item, self.words())
        self.window.flip_active_stack()
        made, same, said = self.macro_of(item)
        self.assertFalse(same)
        self.assertEqual([str(left) for left in made.left_out], ["Remove background (made on one layer only)"])

    def test_steps_on_one_image(self) -> None:
        """The tick for all layers is off there: it is the whole of it."""
        window = self.window
        one_layer = (
            (self.dialog("BackgroundRemovalDialog", background_method="surface", polynomial_order=1, apply_all_layers=False, use_roi=False),
             window.remove_active_background, "Background(stack)"),
            (self.dialog("ImageFilterDialog", filter_method="gaussian", matrix_size=5, pass_count=1, sigma=1.0, apply_all_layers=False),
             window.filter_active_image, "Smooth(stack, 5)"),
            (self.dialog("FlattenBackgroundDialog", array_size=21, pass_count=1, flattening_method="gaussian", flattening_kind="additive",
                         apply_all_layers=False),
             window.flatten_active_background, "Flatten(stack, 21)"),
        )
        for number, (answers, action, call) in enumerate(one_layer):
            with self.subTest(call=call):
                self.load(f"i{number}", frames()[:1])  # loaded as one image
                with answers:
                    self.assert_does_the_same(self.made_by(action), f"stack = {call}")
                item = self.load(f"s{number}", frames())  # an average, then a layer of the stack
                average = self.show(self.made_by(window.average_active_stack))
                with answers:
                    action()
                self.assert_does_the_same(average, f"stack = {call}")
                self.show(item)
                with patch.object(self.window, "_select_xmcd_sources", return_value=(average, average)):
                    self.made_by(lambda: window.calculate_selected_xmcd(), average, item)
                last = self.show(self.experiment.items()[-1])
                with answers:
                    action()
                self.assert_does_the_same(last, f"result = {call.replace('stack', 'result')}")

    def test_steps_without_a_window(self) -> None:
        window = self.window
        for number, (action, line, attrs) in enumerate((
            (window.flip_active_stack, "stack = Reverse(stack)", {}),
            (lambda: window._save_rotated_copy(window.active_window_id, 12.5, True), "stack = RotateImage(stack, 12.5, flip_y=True)", {}),
            (lambda: window._overwrite_with_rotation(window.active_window_id, -90.0, False), "stack = RotateImage(stack, -90.0)", {}),
            (window.save_active_layer, "stack = SelectLayers(stack, 0)", {}),
        )):
            with self.subTest(line=line):
                self.load(f"n{number}", frames(), **attrs)
                self.assert_does_the_same(self.made_by(action), line)
        self.load("axes", frames())
        with patch.object(QInputDialog, "getItem", return_value=("XZY  (new X=X, Y=Z, Z=Y)", True)):
            self.assert_does_the_same(self.made_by(window.rotate_active_axes), "stack = RotateAxes(stack, 'XZY')")
        self.load("some", frames())
        with patch.object(QInputDialog, "getText", return_value=("0,2-3", True)):
            some = self.made_by(window.extract_active_images)
            self.assert_does_the_same(some, "stack = SelectLayers(stack, 0, 2, 3)")
            self.show(self.load("less", frames()))
            self.assert_does_the_same(self.made_by(window.remove_active_images), "stack = RemoveLayers(stack, 0, 2, 3)")

    def test_turned_by_its_own_fov_rotation(self) -> None:
        path = self.folder / "turned.h5"
        with h5py.File(path, "w") as h5:
            h5["entry/data"] = frames().astype(np.float32)
            h5["entry/data"].attrs["FoVRot"] = 33.0
        item = self.show(self.experiment.get(self.window.add_stack_to_experiment(load_stack_auto(path))))
        self.assertEqual(self.boxes, [])
        turned = self.made_by(self.window.rotate_active_image_from_metadata)
        self.assertNotEqual(turned.stack.data.shape, frames().shape)
        self.assert_does_the_same(turned, "stack = Load(file, '/entry/data')", "stack = RotateImage(stack, 'FoVRot')")

    def test_a_part_of_the_image(self) -> None:
        from PyQt6.QtCore import QRectF

        item = self.load("w", frames())
        x, y = item.stack.x_coords, item.stack.y_coords
        rect = QRectF(float(x[10]), float(y[20]), float(x[41] - x[10]), float(y[60] - y[20]))
        for options in ({}, {"even": False}, {"square": True}, {"layer": 2}):
            with self.subTest(options=options):
                part = self.made_by(lambda options=options: self.window._partition_region(item.item_id, rect, **options))
                made = self.assert_does_the_same(part)
                self.assertRegex(made.text, r"stack = Crop\((stack|SelectLayers\(stack, 2\)), 10, 20, \d+, \d+\)")
                self.show(item)

    def test_the_axes(self) -> None:
        item = self.load("w", frames())
        scaling = (
            {"x": None, "y": None, "z": (635.0, 660.0)}, {"x": "x", "y": "y", "z": "Photon energy"}, {"x": "µm", "y": "µm", "z": "eV"}
        )
        give_scaling(self.window, item.item_id, scaling)
        self.assert_does_the_same(
            item, "stack = Scale(stack, z=(635.0, 660.0), units={'x': 'µm', 'y': 'µm', 'z': 'eV'}, "
            "labels={'x': 'x', 'y': 'y', 'z': 'Photon energy'})",
            "# The axes as they were set for this one.",
        )

    def scaled(self, item, axis: str, end: str, units: dict[str, str], names: dict[str, str]) -> None:
        """Change Scaling, as it is typed."""
        def typed(dialog) -> None:
            dialog.cmb_type.setCurrentText("Start and end")
            type_scaling(dialog, axis, end=end)
            for one, texts in (("units", units), ("label", names)):
                for name, text in texts.items():
                    type_scaling(dialog, name, **{one: text})

        self.assertTrue(change_scaling(self.window, [item.item_id], typed))

    def test_units_and_names_typed_for_the_other_axes(self) -> None:
        """Only those of the axis with a new range were set, without a word."""
        item = self.load("w", frames())
        was = str(item.full_stack.axis_units("x"))
        self.scaled(item, "y", "10", {"y": "nm", "z": "eV"}, {"z": "Photon energy"})
        text = re.sub(r",\n +", ", ", self.assert_does_the_same(self.experiment.get(item.item_id)).text)
        self.assertIn("units={'y': 'nm', 'z': 'eV'}", text)  # (x has its own still)
        self.assertIn("'z': 'Photon energy'}", text)
        self.assertEqual(self.experiment.get(item.item_id).full_stack.axis_units("x"), was)

    def test_the_unit_of_the_values(self) -> None:
        item = self.load("w", frames())

        def typed(dialog) -> None:
            type_scaling(dialog, "x", step="0.5")
            click_box(dialog.chk_values)
            QTest.keyClicks(dialog.edit_values, "counts")

        self.assertTrue(change_scaling(self.window, [item.item_id], typed))
        self.assertIn("stack = Scale(stack, units={'d': 'counts'})", self.assert_does_the_same(self.experiment.get(item.item_id)).text)

    def test_the_time_axis_of_4d_data(self) -> None:
        """Of one chunk the macro stopped: a chunk has no axis t."""
        item = self.load("series", np.stack([frames(), frames() * 2]))
        self.scaled(item, "t", "60", {"t": "s"}, {})
        whole = self.assert_does_the_same(self.experiment.get(item.item_id))
        self.assertIn("t=(0.0, 60.0)", whole.text)
        self.window.set_item_chunk(item.item_id, 1)
        average = self.made_by(self.window.average_active_stack)
        self.assertNotIn("Scale(", self.assert_does_the_same(average).text)

    def test_the_files_of_layers_that_the_console_took(self) -> None:
        """After a step of a window they were those of the result, and Check
        called a right macro wrong."""
        names = [f"s{number}.tif" for number in range(5)]
        for number, name in enumerate(names):
            tifffile.imwrite(self.folder / name, (frames()[number] + 10 * number).astype(np.float32))
        console = self.window._console_window().console
        for number, line in enumerate(("r = {}[::-1]", "r = Reverse({})", "r = Average({}[1:])", "r = {} * 2")):
            with self.subTest(line=line):
                stack = load_stacks_from_files([self.folder / name for name in names], name=f"c{number}")
                item = self.experiment.get(self.window.add_stack_to_experiment(stack))
                self.show(item)
                with self.dialog("ImageFilterDialog", filter_method="median", matrix_size=3, pass_count=1, sigma=1.0, apply_all_layers=True):
                    self.made_by(self.window.filter_active_image)
                console.push(line.format(f"c{number}"))
                made = self.assert_does_the_same(console.find_wave("r"))
                self.assertEqual([Path(file).name for file in made.given[0].files], names)

    def series(self, name: str, count: int = 5):
        """A stack of as many files, and their names."""
        names = [f"{name}{number}.tif" for number in range(count)]
        for number, file in enumerate(names):
            tifffile.imwrite(self.folder / file, (np.resize(frames(), (count, 128, 128))[number] + 10 * number).astype(np.float32))
        stack = load_stacks_from_files([self.folder / file for file in names], name=name)
        return self.show(self.experiment.get(self.window.add_stack_to_experiment(stack))), names

    def test_the_files_after_a_line_that_keeps_the_layers(self) -> None:
        """They are those of the result, also when the dataset that the line
        took is gone: w / w.mean() and np.log(w) passed for lines that may
        take layers, and Check could not run."""
        console = self.window._console_window().console
        for number, line in enumerate(("r = {0} / {0}.mean()", "r = -np.log({0} / {0}.max())", "r = ({0} - {0}.min()).astype(float)")):
            with self.subTest(line=line):
                item, names = self.series(f"k{number}")
                with self.dialog("ImageFilterDialog", filter_method="median", matrix_size=3, pass_count=1, sigma=1.0, apply_all_layers=True):
                    self.made_by(self.window.filter_active_image)
                console.push(line.format(item.name))
                self.window.remove_experiment_item(item.item_id)
                self.assertIsNone(self.experiment.get(item.item_id))
                self.assertIsNone(self.experiment.backup_for(item.item_id))
                made = self.assert_does_the_same(console.find_wave("r"))
                self.assertEqual([Path(file).name for file in made.given[0].files], names)

    def test_the_files_where_a_record_holds_an_array(self) -> None:
        """An array, or a NaN, is not equal to itself: From History stopped."""
        console = self.window._console_window().console
        for number, value in enumerate((np.arange(3.0), np.array([np.nan, 1.0]))):
            item, names = self.series(f"a{number}")
            with self.dialog("ImageFilterDialog", filter_method="median", matrix_size=3, pass_count=1, sigma=1.0, apply_all_layers=True):
                self.made_by(self.window.filter_active_image)
            attrs = item.full_stack.data_array.attrs
            attrs[IMAGE_OPERATIONS_METADATA_KEY][0]["measured"] = value
            console.push(f"r = {item.name}[::-1]")
            attrs[IMAGE_OPERATIONS_METADATA_KEY][0]["measured"] = value.copy()  # as read from a file
            made = self.assert_does_the_same(console.find_wave("r"))
            self.assertEqual([Path(file).name for file in made.given[0].files], names)

    def test_flip_stack_after_fewer_layers_were_made(self) -> None:
        """Flip Stack does not turn the list of files once the layers are no
        longer the files: Check called a right macro wrong after Bin along z,
        as after Resample."""
        for number, (name, answers) in enumerate((
            ("BinningDialog", {"factors": (2, 1, 1)}),
            ("ResamplingDialog", {"target_shape": (4, 128, 128), "interpolation_method": "linear"}),
        )):
            with self.subTest(name):
                item, names = self.series(f"b{number}", 6)
                action = self.window.bin_active_image if name == "BinningDialog" else self.window.resample_active_image
                with self.dialog(name, **answers):
                    fewer = self.show(self.made_by(action))
                self.assertLess(fewer.stack.n_images, 6)
                made = self.assert_does_the_same(self.made_by(self.window.flip_active_stack))
                self.assertEqual([Path(file).name for file in made.given[0].files], names)
        # The same by a line of the console between two buttons.
        item, names = self.series("b2", 6)
        with self.dialog("ImageFilterDialog", filter_method="median", matrix_size=3, pass_count=1, sigma=1.0, apply_all_layers=True):
            self.made_by(self.window.filter_active_image)
        console = self.window._console_window().console
        console.push("r = Bin(b2, 1, 1, 2)")
        self.show(console.find_wave("r"))
        made = self.assert_does_the_same(self.made_by(self.window.flip_active_stack))
        self.assertEqual([Path(file).name for file in made.given[0].files], names)

    # ............................................................ two datasets
    def test_normalise(self) -> None:
        rng = np.random.default_rng(3)
        for number, (by, action, typed, line) in enumerate((
            (rng.uniform(1, 2, (1, 128, 128)), "normalize_active_stack_by_image", "", "stack = Normalise(stack, reference)"),
            (rng.uniform(1, 2, (5, 128, 128)), "normalize_active_stack_by_stack", "", "stack = Normalise(stack, reference)"),
            (rng.uniform(1, 2, (5, 128, 128)), "normalize_active_stack_by_stack", "1-3", "stack = Normalise(stack, reference, layers=(1, 3))"),
            (rng.uniform(1, 2, (5, 128, 128)), "normalize_active_stack_by_stack", "2", "stack = Normalise(stack, reference, layers=2)"),
        )):
            with self.subTest(line=line):
                flat = self.load(f"flat{number}", by)
                self.load(f"n{number}", frames())
                with patch.object(QInputDialog, "getText", return_value=(typed, True)):
                    result = self.made_by(getattr(self.window, action), flat)
                made = self.assert_does_the_same(result, "reference = Load(reference_file)", line)
                self.assertEqual([one.name for one in made.given], ["file", "reference_file"])

    def test_xmcd_from_raw_stacks(self) -> None:
        flat = self.load("flat", 1 + 0.1 * np.random.default_rng(5).random((1, 128, 128)))
        averages = []
        for name, values in (("CL", frames()), ("CR", frames(SHIFTS * 0.5, seed=8) * 0.9)):
            item = self.load(name, values)
            normalised = self.show(self.made_by(self.window.normalize_active_stack_by_image, flat))
            self.align(normalised, auto_roi=True)
            averages.append(self.made_by(self.window.average_and_delete_active_stack))
        with patch.object(self.window, "_select_xmcd_sources", return_value=tuple(averages)):
            xmcd = self.made_by(self.window.calculate_selected_xmcd, *averages)
        for item in averages:  # they are gone, as after a tidy
            self.experiment.remove(item.item_id)
        made = self.assert_does_the_same(
            xmcd, "w1 = Load(w1_file)", "reference = Load(reference_file)", "w1 = Normalise(w1, reference)", "w1 = Drift(w1)",
            "w1 = Average(w1)", "w2 = Drift(w2)", "result = XMCD(w1, w2)",
        )
        self.assertEqual([one.name for one in made.given], ["w1_file", "w2_file", "reference_file"])
        self.assertEqual(made.name, "normalise_drift_average_xmcd")

    def test_interactive_xmcd_with_a_shift_a_warp_and_a_factor(self) -> None:
        first, second = (self.load(name, frames()[:1] * factor) for name, factor in (("CL", 1.0), ("CR", 0.8)))
        with patch.object(self.window, "_select_xmcd_sources", return_value=(first, second)):
            self.window.open_interactive_xmcd()
        window = self.window.interactive_xmcd_windows[-1]
        window.spin_factor.setValue(1.21)
        window._drift_yx[:] = [1.25, -0.5]
        window._resample_w2()
        window.recalculate()
        result = self.made_by(window.save_requested.emit)
        made = self.assert_does_the_same(
            result, "w2 = Shift(w2.astype(float), 1.25, -0.5)", "result = XMCD(w1, w2, 1.21)",
            "# For others: w2 = Drift(w2, reference=w1)",
        )
        self.assertEqual(made.name, "shift_xmcd")
        matrix = np.array([[1.01, 0.02, -1.5], [-0.01, 0.99, 2.0]])
        window._show_warp(matrix)
        window._applied_warp = (matrix.copy(), None, None)
        window._warp_changed()
        made = self.assert_does_the_same(self.made_by(window.save_requested.emit), "result = XMCD(w1, w2, 1.21)")
        self.assertIn("w2 = Warp(w2.astype(float), [[1.01, 0.02, ", made.text)  # with the shift in it: w2 is interpolated once
        self.assertNotIn("Shift(", made.text)
        window.close()

    def test_xmcd_within_a_stack(self) -> None:
        for count, action, line in (
            (2, self.window._calculate_active_two_layer_xmcd, "result = XMCD(stack[0], stack[1])"),
            (5, self.window.calculate_split_stack_xmcd, 'result = XMCD(stack[:half].astype(float).mean("z", skipna=False), stack[half:].astype(float).mean("z", skipna=False))'),
            (6, self.window.calculate_split_stack_xmcd, "half = (len(stack) + 1) // 2"),
        ):
            with self.subTest(count=count):
                self.load(f"s{count}", np.concatenate([frames(), frames(seed=3)])[:count])
                with self.dialog("FlattenBackgroundDialog", array_size=21, pass_count=1, flattening_method="gaussian",
                                 flattening_kind="multiplicative", apply_all_layers=True):
                    self.window.flatten_active_background()
                self.assert_does_the_same(self.made_by(action), "stack = Flatten(stack, 21, divide=True)", line)

    def test_split_stack_with_an_empty_layer_later(self) -> None:
        # The macro of a good file, used for one where a whole layer is
        # missing: Split Stack has no result there.
        for count in (4, 5):
            values = np.concatenate([frames(), frames(seed=3)])[:count].astype(np.float32)
            self.load("good", values)
            made, same, said = self.macro_of(self.made_by(self.window.calculate_split_stack_xmcd))
            self.assertTrue(same, said)
            for layer in (0, count - 1):
                lacking = values.copy()
                lacking[layer] = np.nan
                with self.subTest(count=count, layer=layer):
                    console = self.window._console_window().console
                    names = {**names_for(console), **console.locals}
                    exec(made.text, names)
                    self.load(f"bad{count}{layer}", lacking)
                    menu = self.made_by(self.window.calculate_split_stack_xmcd)
                    again = names[made.name](str(self.folder / f"bad{count}{layer}.tif"))
                    self.assertTrue(np.isnan(menu.stack.data).all())
                    np.testing.assert_array_equal(np.squeeze(np.asarray(again)), menu.stack.data[0])

    def test_formulas(self) -> None:
        first, second = self.load("a", frames()[:2]), self.load("b", frames()[2:4] * 0.8)
        for formula, line in (
            ("(w1 - w2) / (w1 + w2)", "result = Formula('(w1 - w2) / (w1 + w2)', w1, w2)"),
            ("w1^2 - 3*w2", "result = Formula('w1^2 - 3*w2', w1, w2)"),
            ("log(w1) - where(w2 > 900, w2, 0)", "result = Formula('log(w1) - where(w2 > 900, w2, 0)', w1, w2)"),
        ):
            with self.subTest(formula=formula):
                dialog = MagicMock()
                dialog.source_ids.return_value = first.item_id, second.item_id
                dialog.expression.return_value = formula
                with patch("pyathina.app_xmcd.ImageCalculationDialog", return_value=dialog), patch("pyathina.app_xmcd.run_dialog", return_value=True):
                    self.assert_does_the_same(self.made_by(self.window.calculate_selected_image_expression, first, second), line)

    def test_shifts_by_hand_and_a_saved_drift(self) -> None:
        item = self.load("w", frames())
        display = self.window.stack_display_windows[item.item_id]
        self.window._apply_manual_drift_shifts(
            item, display, {1: (1.25, -2.0), 3: (0.0, 4.5)}, operation="manual_click_drift", details={}, crosshair_target=(0.0, 0.0),
        )
        self.assert_does_the_same(
            item, "stack = Shift(stack, {1: (1.25, -2.0), 3: (0.0, 4.5)})",
            "# These shifts were set by hand, for this stack alone: Drift(stack) measures them.",
        )
        measured = self.load("sharp", frames())
        self.align(measured, auto_roi=True)
        other = self.load("dull", frames(seed=11) * 0.5)
        self.window.workspace.select_datasets([measured.item_id])
        self.window._set_active_window(other.item_id)
        self.window.apply_selected_saved_drift()
        self.assertEqual(self.boxes, [])
        made = self.assert_does_the_same(other, "other = Drift(other)", "stack = ApplyDrift(stack, other)")
        self.assertEqual([one.name for one in made.given], ["file", "other_file"])

    def test_images_taken_out_of_a_stack_of_several_files(self) -> None:
        # Check did not run: "it is not known which files w0401 was loaded from".
        paths = []
        for number, layer in enumerate(frames()):
            paths.append(self.folder / f"w0401_{number}.tif")
            tifffile.imwrite(paths[-1], layer.astype(np.float32))
        item = self.show(self.experiment.get(self.window.add_stack_to_experiment(load_stacks_from_files(paths, name="w0401"))))
        for lines in (("stack = Load(files)",), ("stack = Load(files)", "stack = Drift(stack, region='all')")):
            with self.subTest(lines):
                self.show(item)
                with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-1", True)):
                    part = self.made_by(self.window.extract_active_images)
                self.show(part)
                average = self.made_by(self.window.average_active_stack)
                made = self.assert_does_the_same(average, *lines, "stack = SelectLayers(stack, 0, 1)", "stack = Average(stack)")
                self.assertEqual([list(one.files) for one in made.given], [[str(path) for path in paths]])
            self.align(item)

    def test_a_z_profile_and_a_stack_divided_by_it(self) -> None:
        item = self.load("w", frames())
        self.align(item, auto_roi=True)
        display = self.window.stack_display_windows[item.item_id]
        x, y = item.stack.x_coords, item.stack.y_coords
        display.show_roi(True)
        display.viewer.set_roi(float(x[10]), float(y[20]), float(x[70] - x[10]), float(y[90] - y[20]))
        for statistic in ("mean", "sum"):
            self.window.processing.cmb_zprofile_stat.setCurrentIndex(self.window.processing.cmb_zprofile_stat.findData(statistic))
            self.window.plot_z_profile()
            profile = self.made_by(self.window.save_z_profile)
            made = self.assert_does_the_same(profile, "stack = Drift(stack)")
            self.assertRegex(made.text, r"spectrum = Spectrum\(stack, \d+, \d+, \d+, \d+" + ("\\)" if statistic == "mean" else ", statistic='sum'\\)"))
            self.show(item)
        other = self.load("other", frames(seed=4))
        divided = self.made_by(self.window.normalize_active_stack_by_line, profile)
        self.assert_does_the_same(divided, "stack = Normalise(stack, spectrum)")

    def test_a_stack_divided_by_an_image_of_one_row(self) -> None:
        # Normalise by line takes it as a line; the macro divided stack by
        # stack, and stopped.
        layers = len(frames())
        line = self.load("i0", np.linspace(2.0, 3.0, layers, dtype=np.float32).reshape(1, 1, layers))
        other = self.load("w", frames())
        divided = self.made_by(self.window.normalize_active_stack_by_line, line)
        self.assertIsNot(divided, other)
        self.assert_does_the_same(divided, "stack = Normalise(stack, reference[0, 0, :])")

    def test_4d_data(self) -> None:
        item = self.load("ts", np.stack([frames(), frames(SHIFTS * 0.5, seed=9)]))
        self.assertTrue(item.is_4d)
        self.window.set_item_chunk(item.item_id, 1)
        average = self.made_by(self.window.average_active_stack)
        self.assert_does_the_same(average, "stack = stack[1]", "stack = Average(stack)")
        self.show(item)
        item.all_chunks = True
        with self.dialog("ImageFilterDialog", filter_method="gaussian", matrix_size=5, pass_count=1, sigma=1.0, apply_all_layers=True):
            self.window.filter_active_image()
        self.assert_does_the_same(self.experiment.get(item.item_id), "stack = Smooth(stack, 5)")
        self.window.set_item_chunk(item.item_id, 0)
        item.all_chunks = False
        with self.dialog("ImageFilterDialog", filter_method="median", matrix_size=5, pass_count=1, sigma=1.0, apply_all_layers=True):
            self.window.filter_active_image()
        made, same, said = self.macro_of(self.experiment.get(item.item_id))
        self.assertEqual((same, [str(left) for left in made.left_out]), (False, ["Median filter, 5 px, 1 pass (made on chunk 0 only)"]))
        # An average of the other chunk has nothing to do with that.
        self.window.set_item_chunk(item.item_id, 1)
        self.show(item)
        self.assert_does_the_same(self.made_by(self.window.average_active_stack), "stack = stack[1]", "stack = Smooth(stack, 5)")



class WindowTests(_Buttons):
    """Window > Scripts > From History…"""

    def setUp(self) -> None:
        super().setUp()
        self.window.macro_file.write("def own(stack):\n    return stack * 2\n")
        self.dialogs: list = []

    def opened(self, use=lambda dialog: True):
        """Open it, and let ``use(dialog)`` do something and say whether it ends with Add."""
        def show(dialog) -> bool:
            self.dialogs.append(dialog)
            return use(dialog)

        with patch.object(app_macros, "run_dialog", show):
            return self.window.macro_from_history()

    def corrected(self):
        item = self.load("w034", frames())
        self.align(item, auto_roi=True)
        return self.made_by(self.window.average_active_stack)

    def test_nothing_to_write_from(self) -> None:
        self.load("raw", frames())
        self.assertFalse(self.opened())
        self.assertEqual(len(self.boxes), 1)
        self.assertIn("No dataset of this experiment has steps yet", self.boxes[0])

    def test_written_checked_added_and_run(self) -> None:
        average = self.corrected()
        said = []

        def use(dialog) -> bool:
            self.assertEqual(dialog.dataset(), average.item_id)  # the selected one
            self.assertEqual(dialog.edit_name.text(), "drift_average")
            self.assertIn("stack = Average(stack)", dialog.text.toPlainText())
            self.assertFalse(dialog.note.isVisibleTo(dialog))
            self.assertTrue(dialog.btn_check.isEnabled())
            dialog.btn_check.click()
            said.append(dialog.lbl_check.text())
            dialog.radio_datasets.setChecked(True)
            self.assertIn("def drift_average(stack):", dialog.text.toPlainText())
            self.assertEqual(dialog.lbl_check.text(), "")  # it was of the other text
            dialog.btn_check.click()
            said.append(dialog.lbl_check.text())
            dialog.radio_files.setChecked(True)
            dialog.edit_name.setText("mine")
            dialog.edit_name.textEdited.emit("mine")
            self.assertIn("def mine(file):", dialog.text.toPlainText())
            return True

        before = [item.name for item in self.experiment.items()]
        self.assertTrue(self.opened(use))
        self.assertEqual(said, ["✓ The same as w034.tif_avg, in every value."] * 2)
        self.assertEqual([item.name for item in self.experiment.items()], before)
        self.assertEqual([macro.name for macro in self.window.macro_file.macros()], ["own", "mine"])
        self.assertEqual(self.window.macros_window.current_macro(), "mine")
        with patch.object(app_macros, "run_dialog", lambda dialog: [field.set_value([str(self.folder / "w034.tif")]) for field in dialog.fields.values()] and True):
            self.assertTrue(self.window.run_macro("mine"))
        self.assertIn("w034_mine", [item.name for item in self.experiment.items()])

    def test_names_that_are_taken(self) -> None:
        self.corrected()

        def use(dialog) -> bool:
            for name, said in (("own", "There is a macro own already."), ("average", "average is a command of athina."), ("np", "np is a command"),
                               ("2nd", "A name has letters"), ("", "A name has letters"), ("_x", "A name has letters"), ("fine", "")):
                dialog.edit_name.setText(name)
                dialog.edit_name.textEdited.emit(name)
                self.assertIn(said, dialog.note.text())
                self.assertEqual(dialog.btn_add.isEnabled(), not said, name)
            return False

        self.assertFalse(self.opened(use))
        self.assertEqual([macro.name for macro in self.window.macro_file.macros()], ["own"])

    def test_what_is_left_out_and_what_cannot_be_checked(self) -> None:
        average = self.corrected()
        with self.dialog("BackgroundRemovalDialog", background_method="surface", polynomial_order=1, apply_all_layers=False, use_roi=False):
            self.show(self.experiment.get(average.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][0]["source"]["item_id"]))
            self.window.remove_active_background()
            average = self.made_by(self.window.average_active_stack)
        (self.folder / "w034.tif").rename(self.folder / "elsewhere.tif")

        def use(dialog) -> bool:
            self.assertEqual(dialog.note.text(), "Not in it: Remove background (made on one layer only).")
            self.assertFalse(dialog.btn_check.isEnabled())
            self.assertIn("It cannot be checked here: w034.tif is no longer where it was", dialog.lbl_check.text())
            self.assertIn("w034.tif is no longer where it was", dialog.btn_check.toolTip())
            dialog.radio_datasets.setChecked(True)
            dialog.btn_check.click()
            self.assertRegex(dialog.lbl_check.text(), r"^✗ Not the same: 16384 of 16384 values of w034.tif_avg\S* differ, by up to")
            return False

        self.opened(use)

    def test_a_check_that_is_cancelled_or_fails(self) -> None:
        average = self.corrected()
        with patch.object(app_macros, "interrupted_now_and_then", side_effect=app_macros.Stopped()):
            self.opened(lambda dialog: [dialog.btn_check.click(), self.assertEqual(dialog.lbl_check.text(), "Cancelled.")] and False)
        self.window.macro_file.write("def own(stack):\n    return stack * 2\n\nx = 1 / 0\n")
        self.opened(lambda dialog: [dialog.btn_check.click(), self.assertIn("did not run", dialog.lbl_check.text())] and False)
        self.assertIsNotNone(self.experiment.get(average.item_id))


if __name__ == "__main__":
    unittest.main()
