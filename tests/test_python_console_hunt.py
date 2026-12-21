"""The console in Python mode (hunt of 21 December 2026). Each test was
written first and seen to fail on 1.42.9 before its fix."""

from __future__ import annotations

import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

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


class PythonModeTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
