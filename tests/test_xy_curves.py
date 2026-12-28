"""One curve over another: Display y vs x, Plot Y vs X in the Data Browser,
and Interpolate2. The spline is checked against one written here."""

from __future__ import annotations

import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMenu, QMessageBox
from scipy.interpolate import RegularGridInterpolator

from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from pyathina.xy_curves import interpolated
from tests.main_window_case import MainWindowTestCase


def spline(x, y, at, first=None, last=None):
    """The cubic spline of Numerical Recipes, by its second derivatives:
    ``first`` and ``last`` are the slopes at the ends, None: natural."""
    n, h = x.size, np.diff(x)
    a, b = np.zeros((n, n)), np.zeros(n)
    for i in range(1, n - 1):
        a[i, i - 1 : i + 2] = h[i - 1] / 6, (h[i - 1] + h[i]) / 3, h[i] / 6
        b[i] = (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]
    a[0, 0] = a[-1, -1] = 1.0
    if first is not None:
        a[0, :2], b[0] = (h[0] / 3, h[0] / 6), (y[1] - y[0]) / h[0] - first
        a[-1, -2:], b[-1] = (h[-1] / 6, h[-1] / 3), last - (y[-1] - y[-2]) / h[-1]
    m = np.linalg.solve(a, b)
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, n - 2)
    u, v = (x[k + 1] - at) / h[k], (at - x[k]) / h[k]
    return u * y[k] + v * y[k + 1] + ((u**3 - u) * m[k] + (v**3 - v) * m[k + 1]) * h[k] ** 2 / 6


class InterpolatedTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.x = np.sort(rng.uniform(700, 720, 12))
        self.y = rng.normal(0, 5, 12)
        self.at = np.linspace(self.x[0], self.x[-1], 77)

    def test_lines_and_splines(self) -> None:
        x, y, at = self.x, self.y, self.at
        slopes = np.diff(y) / np.diff(x)
        for wanted, how in (
            (np.interp(at, x, y), {"spline": False}),
            (spline(x, y, at, slopes[0], slopes[-1]), {"spline": True}),
            (spline(x, y, at), {"spline": True, "natural": True}),
        ):
            with self.subTest(how):
                np.testing.assert_allclose(interpolated(x, y, at, **how), wanted, atol=1e-9)
                # In any order, and with points that have no value.
                order = np.random.default_rng(1).permutation(14)
                xs, ys = np.r_[x, 705.0, np.nan][order], np.r_[y, np.nan, 3.0][order]
                np.testing.assert_allclose(interpolated(xs, ys, at, **how), wanted, atol=1e-9)

    def test_one_x_twice_and_places_outside(self) -> None:
        found = interpolated([1, 2, 2, 3], [0, 10, 20, 0], [0.9, 1.5, 2, 3, 3.1], spline=False)
        np.testing.assert_allclose(found, [np.nan, 7.5, 15.0, 0.0, np.nan])
        for xs in ([2.0, 2.0], [np.nan, 1.0]):
            with self.assertRaisesRegex(ValueError, "two different x"):
                interpolated(xs, [1.0, 2.0], [2.0], spline=True)


class ConsoleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.shown = []
        session = PyAthinaSession(self.experiment)
        session.display_requested = lambda item: self.shown.append(item.name)
        self.console = WaveConsole(session, mode="igor")
        self.run_lines("Make/O/N=5 field = {-1,2,0,2,-1}", "Make/O/N=5 signal = {1,5,3,6,2}", 'SetScale d 0,0,"mT", field')

    def run_lines(self, *lines: str) -> str:
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for line in lines:
                self.console.push(line)
        return stream.getvalue()

    def curve(self, name: str) -> tuple[list, list, dict]:
        data = next(item for item in self.experiment.items() if item.name == name).profile
        return data.coords[data.dims[0]].values.tolist(), data.values.tolist(), data.coords[data.dims[0]].attrs

    def test_display_vs(self) -> None:
        self.assertIn("made signal_vs_field", self.run_lines("Display signal vs field"))
        self.assertEqual(self.shown, ["signal_vs_field"])
        self.assertEqual(self.curve("signal_vs_field"), ([-1, 2, 0, 2, -1], [1, 5, 3, 6, 2], {"long_name": "field", "units": "mT"}))
        # Again: the same curve, with the values of now.
        self.assertIn("1 point(s) without an x left out", self.run_lines("field[1] = NaN", "Display signal vs field"))
        self.assertEqual(self.curve("signal_vs_field")[1], [1, 3, 6, 2])
        self.assertEqual(sum(item.name.startswith("signal_vs") for item in self.experiment.items()), 1)
        # A wave of the user's with this name stays.
        self.run_lines("KillWaves signal_vs_field", "Make/O/N=2 signal_vs_field = 7", "Display signal vs field")
        self.assertEqual(self.curve("signal_vs_field")[1], [7, 7])
        self.assertEqual(self.curve("signal_vs_field_1")[1], [1, 3, 6, 2])

    def test_what_makes_no_curve(self) -> None:
        self.run_lines("Make/O/N=4 short", "Make/O/N=(5,5) image", "Make/O/C/N=5 cw")
        names = [item.name for item in self.experiment.items()]
        for line, why in (
            ("Display signal vs short", "signal has 5 points and short 4"),
            ("Display image vs field", "image is no curve"),
            ("Display signal vs cw", "cw is complex"),
            ("Display signal[0,2] vs field", "no parts of them"),
            ("Display signal vs nosuch", "no wave named 'nosuch'"),
            ("Interpolate2 short, signal", "'short' has 4 points and 'signal' 5"),
            ("Interpolate2 cw", "not a 1D wave of real numbers"),
            ("Interpolate2/T=3 signal", "no smoothing spline"),
            ("Interpolate2/I field, signal", "/I=0 .* and /I=3"),
            ("Interpolate2/I=3/Y=nosuch signal", "'nosuch', which is not there"),
            ("Interpolate2/N=1 signal", "two points or more"),
            ("Interpolate2/T=1/I=3/X=cw/Y=new field, signal", "'cw' is not a 1D wave of real numbers"),
        ):
            with self.subTest(line):
                self.assertRegex(self.run_lines(line), why)
        self.assertEqual([item.name for item in self.experiment.items()], names)
        self.assertEqual(self.shown, [])

    def test_interpolate2(self) -> None:
        self.run_lines("Make/O/D/N=4 xw = {4,1,2,8}", "Make/O/D/N=4 yw = {16,1,4,64}")
        x, y = np.array([1.0, 2, 4, 8]), np.array([1.0, 4, 16, 64])
        at = np.linspace(1, 8, 200)
        self.run_lines("Interpolate2 xw, yw", "Interpolate2/T=1/N=8 xw, yw", "Interpolate2/E=2/N=8/Y=nat xw, yw")
        np.testing.assert_allclose(self.curve("yw_CS")[:2], [at, spline(x, y, at, 3.0, 12.0)], atol=1e-9)
        np.testing.assert_allclose(self.curve("yw_L")[:2], [np.arange(1.0, 9), [1, 4, 10, 16, 28, 40, 52, 64]])
        np.testing.assert_allclose(self.curve("nat")[1], spline(x, y, np.arange(1.0, 9)), atol=1e-9)
        # The pair, and the x of a wave that is there.
        self.run_lines("Interpolate2/T=1/N=3/X=xo/Y=yo xw, yw")
        self.assertEqual((self.curve("xo")[1], self.curve("yo")[1]), ([1, 4.5, 8], [1, 22, 64]))
        said = self.run_lines("Make/O/N=3 dest", "SetScale/P x 0, 2, dest", "Interpolate2/T=1/I=3/Y=dest xw, yw")
        np.testing.assert_array_equal(self.curve("dest")[:2], [[0, 2, 4], [np.nan, 4, 16]])
        self.assertIn("1 of 3 points lie outside the data", said)
        # Over its own scaling, and Undo.
        self.run_lines("SetScale/P x 10, 1, yw", "Interpolate2/T=1/N=7/Y=own yw")
        self.assertEqual(self.curve("own")[:2], ([10, 10.5, 11, 11.5, 12, 12.5, 13], [16, 8.5, 1, 2.5, 4, 34, 64]))


class BetweenPixelsTests(unittest.TestCase):
    """Interp2D and Interp3D in both consoles against SciPy."""

    def test_images_and_stacks_on_all_kinds_of_axes(self) -> None:
        rng = np.random.default_rng(5)
        axes = {
            "z": np.array([700.0, 701.0, 703.5, 710.0]), "y": np.linspace(4.0, -3.0, 7), "x": np.array([1.0, 1.5, 4.0, 4.5, 9.0]),
        }
        values = rng.integers(0, 60000, (4, 7, 5)).astype(np.uint16)
        experiment = Experiment()
        for name, part in (("stack", slice(None)), ("image", slice(0, 1))):
            coords = {**axes, "z": axes["z"][part]}
            experiment.add_stack(ImageStack.from_xarray(xr.DataArray(values[part], dims=("z", "y", "x"), coords=coords), name=name))
        falling = (axes["z"], axes["y"][::-1], axes["x"]), values.astype(float)[:, ::-1]
        stack = RegularGridInterpolator(*falling, bounds_error=False, fill_value=np.nan)
        image = RegularGridInterpolator(falling[0][1:], falling[1][0], bounds_error=False, fill_value=np.nan)
        x, y, z = rng.uniform(0.5, 9.5, 40), rng.uniform(-3.5, 4.5, 40), rng.uniform(699.0, 711.0, 40)
        x[0], y[0], z[0] = 9.0, 4.0, 710.0  # a corner
        console = WaveConsole(PyAthinaSession(experiment))
        for name, given in zip("xyz", (x, y, z)):
            console.locals[f"_{name}"] = given
        console.push("_a, _b, _c = Interp2D(image, _x, _y), Interp3D(stack, _x, _y, _z), Interp2D(image, 4, -3)")
        np.testing.assert_allclose(console.locals["_a"], image(np.c_[y, x]), rtol=1e-9)
        np.testing.assert_allclose(console.locals["_b"], stack(np.c_[z, y, x]), rtol=1e-9)
        self.assertAlmostEqual(console.locals["_c"], float(values[0, -1, 2]), places=6)
        igor = WaveConsole(PyAthinaSession(experiment), mode="igor")
        with redirect_stdout(StringIO()):
            igor.push(f"Make/O/D/N=2 a; a[0] = Interp2D(image,{x[3]},{y[3]}); a[1] = Interp3D(stack,{x[3]},{y[3]},{z[3]})")
        found = next(item for item in experiment.items() if item.name == "a").profile.values
        np.testing.assert_allclose(found, [image((y[3], x[3])), stack((z[3], y[3], x[3]))], rtol=1e-9)

    def test_beside_a_pixel_without_a_value(self) -> None:
        # On a pixel its neighbour has no share: there was no value.
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.array([[[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]]]), name="image"))
        experiment.add_stack(ImageStack(np.array([[[1.0, 2.0, 4.0]]]), name="row"))
        console = WaveConsole(PyAthinaSession(experiment))
        console.push("_a = Interp2D(image, [1, 1, 1.5, 1.5, 0.5, 2, 9], [0, 0.5, 0, 1, 0.5, 0, 0])")
        np.testing.assert_allclose(console.locals["_a"], [2, 3, np.nan, 4.5, 2.5, np.nan, np.nan])
        console.push("_b = Interp2D(row, [0, 1.5, 2], 0)")
        np.testing.assert_allclose(console.locals["_b"], [1, 3, 4])

    def test_what_has_no_place_between(self) -> None:
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.ones((3, 4, 5)), name="stack"))
        experiment.add_stack(ImageStack(np.ones((1, 4, 5)) * 1j, name="obj"))
        console = WaveConsole(PyAthinaSession(experiment))
        for line, why in (("Interp2D(stack, 1, 1)", "2D wave"), ("Interp2D(obj, 1, 1)", "real values only")):
            stream = StringIO()
            with redirect_stdout(stream), redirect_stderr(stream):
                console.push(line)
            self.assertIn(why, stream.getvalue())


class DataBrowserTests(MainWindowTestCase):
    def add(self, name: str, values, unit: str):
        data = xr.DataArray(np.asarray(values, dtype=float), dims=("x",), coords={"x": np.arange(len(values))}, attrs={"units": unit})
        return self.window.experiment.add_profile(data, name=name, kind="wave")

    def menu_of(self, *items) -> dict:
        self.window._refresh_browser()
        workspace = self.window.workspace
        workspace.data_tree.clearSelection()
        rows = [workspace._browser_items[item.item_id] for item in items]
        workspace.data_tree.setCurrentItem(rows[0])
        for row in rows:
            row.setSelected(True)
        found = {}

        def look(menu, *_args) -> None:
            entry = next(action for action in menu.actions() if action.text() == "Plot Y vs X")
            found["enabled"] = entry.isEnabled()
            found["names"] = [action.text() for action in entry.menu().actions()]
            if len(items) == 2:
                entry.menu().actions()[0].trigger()

        with patch.object(QMenu, "exec", new=look):
            workspace._show_data_context_menu(workspace.data_tree.visualItemRect(rows[0]).center())
        return found

    def test_the_right_click_menu(self) -> None:
        field, signal, short = (
            self.add("field", [0, 1, 4, 9], "mT"), self.add("signal", [5, 6, 7, 8], "V"), self.add("short", [1, 2], ""),
        )
        self.assertEqual(self.menu_of(field), {"enabled": False, "names": []})
        found = self.menu_of(field, signal)
        self.assertEqual((found["enabled"], sorted(found["names"])), (True, ["field vs signal", "signal vs field"]))
        y, x = (field, signal) if found["names"][0].startswith("field") else (signal, field)
        made = self.window.experiment.items()[-1]
        self.assertEqual(made.name, f"{y.name}_vs_{x.name}")
        np.testing.assert_array_equal(made.profile.values, y.profile.values)
        np.testing.assert_array_equal(made.profile.coords["x"].values, x.profile.values)
        self.assertEqual(made.profile.coords["x"].attrs, {"long_name": x.name, "units": x.profile.attrs["units"]})
        self.assertIn(f"Plotted {y.name} vs {x.name}", self.window.statusBar().currentMessage())
        with patch.object(QMessageBox, "information") as told:
            self.menu_of(short, signal)
        self.assertIn("each point needs its x", told.call_args.args[2])


if __name__ == "__main__":
    unittest.main()
