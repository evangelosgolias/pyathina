"""The console in Python mode (hunt of 21 December 2026). Each test was
written first and seen to fail on 1.42.9 before its fix."""

from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina.complex_data import install_cast_guard
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole

install_cast_guard()  # as the app does


class _Console:
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment, changed=lambda item: None), mode="python")

    def run_lines(self, *lines: str) -> str:
        said = StringIO()
        with redirect_stdout(said), redirect_stderr(said):
            for line in lines:
                self.console.push(line)
        return said.getvalue()

    def add(self, name: str, values) -> None:
        self.experiment.add_stack(ImageStack(np.asarray(values), name=name), name=name)

    def values(self, name: str) -> np.ndarray:
        item = next(item for item in self.experiment.items() if item.name == name)
        return np.asarray(item.full_stack.data if item.full_stack is not None else item.profile)


class PythonModeTests(_Console, unittest.TestCase):
    def test_true_false_waves_stay_masks(self) -> None:
        # Kept as numpy's: + of two masks is a logical or (a decision of
        # 21 December 2026; as numbers they indexed points 0, 1 and 2).
        self.add("p", np.arange(0.0, 100.0, 10.0).reshape(1, 1, 10))
        said = self.run_lines("print(mean(p[(p > 50) + (p < 10)]))", "print(mean(p[(p > 20) * (p < 90)]))")
        self.assertEqual(said.split(), [str(np.mean([0.0, 60, 70, 80, 90])), "55.0"])

    def test_out_with_where_leaves_the_other_points(self) -> None:
        # The points where the mask is false got undefined values.
        values = np.arange(1.0, 13.0).reshape(1, 3, 4)
        self.add("w1", values)
        self.run_lines("np.add(w1, 100, out=w1, where=np.asarray(w1) > 6)")
        expected = values.copy()
        np.add(expected, 100, out=expected, where=expected > 6)
        np.testing.assert_array_equal(self.values("w1"), expected)

    def test_an_in_place_operation_keeps_the_size(self) -> None:
        # img += s made a one-image wave a two-layer stack, without its axes.
        self.add("img", np.ones((1, 2, 3)))
        self.add("s", np.arange(12.0).reshape(2, 2, 3))
        said = self.run_lines("img += s")
        self.assertEqual(self.values("img").shape, (1, 2, 3))
        np.testing.assert_array_equal(self.values("img"), np.ones((1, 2, 3)))
        self.assertIn("size", said)

    def test_the_mean_of_a_complex_wave(self) -> None:
        values = np.array([1 + 2j, 3 - 4j, 5 + 0.5j, -1 + 1j]).reshape(1, 2, 2)
        self.add("cw", values)
        said = self.run_lines("print(mean(cw))", "print(WaveMax(cw))")
        self.assertNotIn("Traceback", said)
        self.assertEqual(said.split(), [str(complex(values.mean())), "5.0"])


    def test_two_colons_are_the_parent_folder_as_in_igor(self) -> None:
        # W('::a') wrote into the current folder's a; cd('::') stayed put.
        sub = self.experiment.create_folder("sub")
        self.experiment.add_stack(ImageStack(np.zeros((1, 2, 2)), name="a"), name="a")
        inner = self.experiment.add_stack(ImageStack(np.ones((1, 2, 2)), name="a"), name="a", parent_id=sub.folder_id)
        said = self.run_lines("cd('sub')", "W('::a')[0, 0, 0] = 99", "cd('::')", "print(GetDataFolder())")
        root_a = next(item for item in self.experiment.items(self.experiment.root_folder_id) if item.name == "a")
        np.testing.assert_array_equal(root_a.full_stack.data.ravel(), [99, 0, 0, 0])
        np.testing.assert_array_equal(self.experiment.get(inner.item_id).full_stack.data.ravel(), [1, 1, 1, 1])
        self.assertEqual(said.split()[-1], "root")

    def test_a_path_to_a_name_with_colons(self) -> None:
        sub = self.experiment.create_folder("sub")
        self.experiment.add_stack(ImageStack(np.ones((1, 2, 2)), name="d"), name="scan.h5:/entry/data", parent_id=sub.folder_id)
        for path in ("root:sub:scan.h5:/entry/data", "sub:scan.h5:/entry/data"):
            with self.subTest(path=path):
                said = self.run_lines(f"print(W('{path}').name)")
                self.assertEqual(said.strip(), "scan.h5:/entry/data", said)


    def test_a_part_keeps_its_axes_when_stored(self) -> None:
        # layer = s[1] was stored at z = 0 "index" (710 eV), a series of one
        # layer of a 4D wave lost every axis, and s[:, 0] failed.
        import xarray as xr

        def axes(name):
            item = next(item for item in self.experiment.items() if item.name == name)
            array = item.full_stack.data_array
            return {key: (np.round(array.coords[key].values, 3).tolist(), array.coords[key].attrs.get("units")) for key in array.dims}

        array = xr.DataArray(
            np.arange(48.0).reshape(2, 4, 6), dims=("z", "y", "x"),
            coords={"z": [700.0, 710.0], "y": np.arange(4) * 0.5, "x": np.arange(6) * 0.25},
        )
        for key, unit in {"z": "eV", "y": "µm", "x": "µm"}.items():
            array.coords[key].attrs["units"] = unit
        self.experiment.add_stack(ImageStack.from_xarray(array, name="s"), name="s")
        four = xr.DataArray(
            np.arange(144.0).reshape(3, 2, 4, 6), dims=("t", "z", "y", "x"),
            coords={"t": [0.0, 5.0, 10.0], "z": [700.0, 710.0], "y": np.arange(4) * 0.5, "x": np.arange(6) * 0.25},
        )
        for key, unit in {"t": "s", "z": "eV", "y": "µm", "x": "µm"}.items():
            four.coords[key].attrs["units"] = unit
        self.experiment.add_stack(ImageStack.from_xarray(four, name="ts"), name="ts")
        said = self.run_lines("layer = s[1]", "double = s[1] * 2", "series = ts[:, 1]", "zx = s[:, 0]")
        self.assertNotIn("Traceback", said)
        self.assertEqual(axes("layer")["z"], ([710.0], "eV"))
        self.assertEqual(axes("layer")["x"], (np.round(np.arange(6) * 0.25, 3).tolist(), "µm"))
        self.assertEqual(axes("double")["z"], ([710.0], "eV"))
        self.assertEqual(axes("series")["z"], ([0.0, 5.0, 10.0], "s"))
        self.assertEqual(axes("series")["y"][1], "µm")
        np.testing.assert_array_equal(
            next(item for item in self.experiment.items() if item.name == "series").full_stack.data, four.values[:, 1]
        )


    def test_a_name_like_a_command_in_another_case_stores_a_wave(self) -> None:
        # w = w1 * 2 (the guide's own name), smooth = Smooth(w1, 3)…: kept
        # as Python variables only, nothing in the Data Browser.
        self.add("w1", np.arange(12.0).reshape(1, 3, 4))
        self.run_lines("w = w1 * 2", "smooth = w1 + 1", "average = w1 * 0")
        names = sorted(item.name for item in self.experiment.items())
        self.assertEqual(names, ["average", "smooth", "w", "w1"])
        np.testing.assert_array_equal(self.values("w"), np.arange(12.0).reshape(1, 3, 4) * 2)
        said = self.run_lines("print(mean(w))")  # the commands themselves still work
        self.assertEqual(said.split(), [str(float(np.mean(np.arange(12.0) * 2)))])


    def test_help_and_input_do_not_wait_for_the_terminal(self) -> None:
        # They read from the terminal athina was started from: it froze.
        import sys
        from unittest.mock import patch

        class NoTerminal:
            def readline(self, *args):
                raise AssertionError("read the terminal")

            read = readline

        with patch.object(sys, "stdin", NoTerminal()):
            said = self.run_lines("help(np.mean)", "help()", "x = input('?')")
        self.assertIn("mean", said)
        self.assertNotIn("read the terminal", said)
        self.assertIn("input", said)


    def test_axes_and_attributes_changed_through_xr_are_kept(self) -> None:
        # Only changed values were stored: new axes or units went without a word.
        import xarray as xr

        array = xr.DataArray(np.ones((1, 2, 3)), dims=("z", "y", "x"), coords={"x": [0.0, 1.0, 2.0]})
        self.experiment.add_stack(ImageStack.from_xarray(array, name="a"), name="a")
        self.run_lines("a.xr['x'] = a.xr['x'] * 0.05", "a.xr.coords['x'].attrs['units'] = 'µm'", "a.xr.attrs['units'] = 'counts'")
        stored = next(item for item in self.experiment.items() if item.name == "a").full_stack.data_array
        np.testing.assert_allclose(stored.coords["x"].values, [0.0, 0.05, 0.1])
        self.assertEqual(stored.coords["x"].attrs.get("units"), "µm")
        self.assertEqual(stored.attrs.get("units"), "counts")

    def test_reading_a_wave_records_nothing(self) -> None:
        # Kept as it was when only read: no history entry, no Undo step.
        self.add("r", np.arange(6.0).reshape(1, 2, 3))
        item = next(item for item in self.experiment.items() if item.name == "r")
        before = item.full_stack
        self.run_lines("print(mean(r))", "x = float(r[0, 0, 1])")
        self.assertIs(next(item for item in self.experiment.items() if item.name == "r").full_stack, before)

    def test_the_sum_of_counts_does_not_wrap_where_whole_numbers_have_32_bits(self) -> None:
        """NumPy 1 on Windows adds up in 32 bits by itself: imitated here."""
        numpys = np.sum, np.cumsum

        def in_32_bits(function):
            def added(a, *args, **kwargs):
                if type(a) is np.ndarray and a.dtype.kind in "iub" and len(args) < 2 and kwargs.get("dtype") is None:
                    kwargs["dtype"] = np.uint32 if a.dtype.kind == "u" else np.int32
                return function(a, *args, **kwargs)

            return added

        total = 64 * 64 * 60000 * 20
        self.add("raw", np.full((20, 64, 64), 60000, dtype=np.uint16))
        self.add("less", np.full((20, 64, 64), -30000, dtype=np.int16))
        with mock.patch.object(np, "sum", in_32_bits(numpys[0])), mock.patch.object(np, "cumsum", in_32_bits(numpys[1])):
            self.assertNotEqual(int(np.sum(np.full((20, 64, 64), 60000, dtype=np.uint16))), total)
            for expression in (
                "raw.sum()", "np.sum(raw)", "np.nansum(raw)", "raw.sum(axis=(1, 2)).sum()",
                "raw.sum(where=raw > 0)", "raw.sum('z').sum()", "np.nancumsum(raw)[-1]", "raw.cumsum()[-1]", "-2 * less.sum()",
                "np.asarray(raw.cumsum(dim=['z', 'y', 'x']))[-1, -1, -1]", "np.asarray(raw.cumsum(axis=(0, 1, 2))).max()",
            ):
                with self.subTest(expression=expression):
                    self.assertEqual(float(self.run_lines(f"print(float({expression}))")), total)

    def test_sums_of_counts_are_whole_numbers_of_64_bits(self) -> None:
        self.add("raw", np.full((3, 4, 4), 60000, dtype=np.uint16))
        for expression in ("raw.sum(axis=0)", "np.nansum(raw, axis=0)"):
            self.assertEqual(self.run_lines(f"print(np.asarray({expression}).dtype)").strip(), "uint64", expression)
        self.assertEqual(self.run_lines("print(raw.sum(), np.sum(raw > 5))").strip(), "2880000 48")
        # A number type that is asked for, with its name or without.
        for expression in ("np.nansum(raw, 0, np.float32)", "np.nansum(raw, axis=0, dtype=np.float32)"):
            self.assertEqual(self.run_lines(f"print(np.asarray({expression}).dtype)").strip(), "float32", expression)


class AxesExchangedTests(_Console, unittest.TestCase):
    """A dataset or a file holds what the console shows of a transposed wave:
    it was put back as it had been, without a word (27 December 2026)."""

    ROWS = np.arange(6.0).reshape(1, 2, 3)

    def image(self, name: str, values, **attrs) -> None:
        stack = ImageStack(np.asarray(values), name=name)
        data = stack.data_array
        stack.data_array = data.assign_coords(
            x=("x", 0.5 * np.arange(data.sizes["x"]), {"units": "µm"}), y=("y", 10.0 + np.arange(data.sizes["y"]), {"units": "eV"}),
        ).assign_attrs(attrs)
        self.experiment.add_stack(stack, name=name)

    def data(self, name: str):
        return next(item for item in self.experiment.items() if item.name == name).full_stack.data_array

    def test_every_way_to_a_transposed_image(self) -> None:
        self.image("im", self.ROWS)
        lines = {
            "a": "a = im[0].T", "b": "b = np.transpose(im[0])", "c": "c = np.swapaxes(im[0], 0, 1)", "d": "Keep(im[0].T, 'd')",
            "e": "session.add(im[0].T, name='e')", "f": "f = np.moveaxis(im[0], 0, 1)", "g": "g = im[0].T * 1", "h": "h = im[0].T.copy()",
        }
        for name, line in lines.items():
            with self.subTest(line):
                self.run_lines(line)
                data = self.data(name)
                np.testing.assert_array_equal(data.values, self.ROWS[0].T[None])
                np.testing.assert_array_equal(data.coords["x"], [10.0, 11.0])
                np.testing.assert_array_equal(data.coords["y"], [0.0, 0.5, 1.0])
                self.assertEqual((data.coords["x"].attrs["units"], data.coords["y"].attrs["units"]), ("eV", "µm"))
        self.run_lines("im = im[0].T")
        np.testing.assert_array_equal(self.values("im"), self.ROWS[0].T[None])

    def test_the_antisymmetric_part_keeps_its_sign(self) -> None:
        square = np.arange(9.0).reshape(3, 3) ** 2
        self.image("im", square[None])
        self.run_lines("one = im[0].T - im[0]", "two = im[0] - im[0].T")
        np.testing.assert_array_equal(self.values("one")[0], square.T - square)
        np.testing.assert_array_equal(self.values("two")[0], square - square.T)

    def test_stacks(self) -> None:
        stack, chunks = np.arange(24.0).reshape(2, 3, 4), np.arange(120.0).reshape(2, 3, 4, 5)
        self.add("s", stack)
        self.add("q", chunks)
        self.run_lines("a = np.moveaxis(s, 0, 2)", "b = s.T", "c = np.swapaxes(q, 2, 3)", "d = q.T", "e = s.transpose('z', 'y', 'x')")
        for name, expected in (
            ("a", np.moveaxis(stack, 0, 2)), ("b", stack.T), ("c", np.swapaxes(chunks, 2, 3)), ("d", chunks.T), ("e", stack),
        ):
            with self.subTest(name):
                np.testing.assert_array_equal(self.values(name), expected)

    def test_a_command_takes_the_wave_as_it_is_shown(self) -> None:
        self.image("im", self.ROWS)
        self.run_lines("a = Formula('w1 * 2', im[0].T)")
        np.testing.assert_array_equal(self.values("a"), 2 * self.ROWS[0].T[None])

    def test_a_field_run_up_and_down_is_counted_along_the_image(self) -> None:
        self.add("s", np.arange(24.0).reshape(4, 2, 3))
        self.run_lines("s = s.xr.assign_coords(z=[0.0, 5.0, 2.0, 0.0])", "a = np.moveaxis(s, 0, 2)")
        data = self.data("a")
        np.testing.assert_array_equal(data.values, np.moveaxis(np.arange(24.0).reshape(4, 2, 3), 0, 2))
        np.testing.assert_array_equal(data.coords["x"], [0, 1, 2, 3])

    def test_marks_and_drift_stay_behind(self) -> None:
        text = {"kind": "text", "text": "Fe", "x": 1.0, "y": 11.0}
        self.image("im", np.arange(9.0).reshape(1, 3, 3), pyathina_drawing=[text], alignment_shifts=[[0.0, 1.0]])
        self.run_lines("im = im[0].T")
        self.assertFalse({"pyathina_drawing", "alignment_shifts"} & set(self.data("im").attrs))

    def test_the_files_hold_it(self) -> None:
        import tifffile
        from PIL import Image

        from pyathina.image_frame import image_frame
        from pyathina.io import load_stack_from_tiff

        self.image("im", self.ROWS, user_metadata={"FoVRot": {"value": 30.0, "units": "deg"}})
        with tempfile.TemporaryDirectory() as folder:
            tif, png, as_it_is = (Path(folder) / name for name in ("a.tif", "a.png", "b.tif"))
            self.run_lines(f"Export(im[0].T, {str(tif)!r})", f"Export(im[0].T, {str(png)!r})", f"Export(im, {str(as_it_is)!r})")
            np.testing.assert_array_equal(np.squeeze(tifffile.imread(tif)), self.ROWS[0].T)
            with Image.open(png) as picture:
                self.assertEqual(picture.size, (2, 3))
            back, same = load_stack_from_tiff(tif), load_stack_from_tiff(as_it_is)
        np.testing.assert_array_equal(back.x_coords, [10.0, 11.0])
        # Rotate by FoVRot must not take it for an image as the camera took it.
        self.assertTrue(image_frame(same).untouched)
        self.assertFalse(image_frame(back).untouched)
        self.assertNotEqual(image_frame(same).mirrored, image_frame(back).mirrored)

    def test_a_command_on_it_exported_at_once_says_how_the_images_lie(self) -> None:
        from pyathina.image_frame import image_frame
        from pyathina.io import load_stack_from_tiff

        self.image("im", self.ROWS, user_metadata={"FoVRot": {"value": 30.0, "units": "deg"}})
        with tempfile.TemporaryDirectory() as folder:
            tif = Path(folder) / "a.tif"
            self.run_lines(f"Export(Shift(im[0].T, 0, 0), {str(tif)!r})")
            back = load_stack_from_tiff(tif)
        np.testing.assert_array_equal(back.data, self.ROWS[0].T[None])
        self.assertFalse(image_frame(back).untouched)
        self.assertTrue(image_frame(back).flipped)


if __name__ == "__main__":
    unittest.main()
