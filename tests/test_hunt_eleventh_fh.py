"""The eleventh hunt, round 2, FH: the same work half in the windows and half
in the console gives the same numbers, and nothing gets lost in between."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina.console_lines import points_stay
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase


def stack(name: str = "wv", *, x=None, values=None, units="") -> ImageStack:
    """Three layers of 6 rows and 8 columns: 100 * layer + 10 * row + column."""
    if values is None:
        values = np.arange(3.0)[:, None, None] * 100 + np.arange(6.0)[:, None] * 10 + np.arange(8.0)
    size = np.shape(values)[-1]
    data = xr.DataArray(
        np.array(values),
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(700.0 + np.arange(len(values)), dims=("z",), attrs={"units": "eV"}),
            "y": xr.DataArray(np.arange(float(np.shape(values)[1])), dims=("y",), attrs={"units": "µm"}),
            "x": xr.DataArray(np.arange(float(size)) if x is None else x, dims=("x",), attrs={"units": "µm"}),
        },
        attrs={"units": units},
    )
    return ImageStack.from_xarray(data, name=name)


class ConsoleLineTests(unittest.TestCase):
    def test_lines_that_leave_every_point_in_its_place(self) -> None:
        for line in (
            "w *= 2", "w = w - 100", "w = w/ref", "w = cp - cm", "w[0] = 0", "w[][][0] = NaN", "w = w > 5 ? w : NaN",
            "w[w > 5] = np.nan", "w = np.log(w)", "w = Smooth(w, 5)", "MatrixFilter/N=5 gauss w", "Smooth/B 3, w",
            'Note w, "after lunch"', 'SetScale d 0, 0, "counts", w', "w = w[p][q][r]/w[p][q][0]", "w += 1; w /= 4",
            "for _layer in w: _layer -= _layer.mean()", "for i in range(len(w)):\n    w[i] -= np.median(w[i])\n",
        ):
            self.assertTrue(points_stay(line), line)
        for line in (
            "w = w[::-1]", "w = w[p][q][2-r]", "w = Reverse(w)", "w = SelectLayers(w, 2, 0, 1)", "Rotate 5, w",
            "Reverse/DIM=2 w", "DeletePoints 0, 2, w; InsertPoints 6, 2, w", "Duplicate/O w2, w", "w = w[:, ::-1]",
            "MatrixTranspose w", "MatrixOp/O w = w^t", "ImageTransform flipRows w", "w = f(w)", "", "w = w2[p][5-q][r]",
            'SetScale/P x, 0, 5, "nm", w', "for i in range(3): w[i] = w[2-i]", "w = np.roll(w, 3)",
        ):
            self.assertFalse(points_stay(line), line)
        for line in ('SetScale/P x, 0, 5, "nm", w', "CopyScales w2, w", "SetScale/I y 0, 1, w; w *= 2"):
            self.assertTrue(points_stay(line, rescaled=True), line)
        self.assertFalse(points_stay("SetScale/P x, 0, 5, w; Rotate 2, w", rescaled=True))


def console_with(**images: ImageStack) -> tuple[WaveConsole, Experiment]:
    """A console on an experiment of these images, without windows."""
    experiment = Experiment()
    for name, image in images.items():
        experiment.add_stack(image, name=name)
    return WaveConsole(PyAthinaSession(experiment)), experiment


def named(experiment: Experiment, name: str):
    return next(item for item in experiment.items() if item.name == name)


class EnergyPerPixelTests(unittest.TestCase):
    """The energy per pixel of the metadata goes with the pixels (an XPS
    profile reads it), as in Binning."""

    def test_every_second_pixel_is_twice_as_much_energy(self) -> None:
        image = stack()
        image.data_array.attrs["acquisition"] = {"EPP": 0.006, "STV": 400.0}
        console, experiment = console_with(img=image)
        for line, along_x, along_y in (
            ("r = img[:, ::2, ::2]", 0.012, 0.012), ("r = img[1, :, 1::3] * 2", 0.018, 0.006),
            ("r = img[:, ::-1]", 0.006, 0.006), ("r = img[1:, :4]", 0.006, 0.006),
            ("r = img[:, ::2][:, ::2]", 0.006, 0.024), ("r = img[:, [0, 2, 4]]", 0.006, 0.012),
        ):
            console.push(line)
            values = named(experiment, "r").full_stack.data_array.attrs["acquisition"]
            self.assertAlmostEqual(along_x, values.get("EPP", values.get("EPP x")), msg=line)
            self.assertAlmostEqual(along_y, values.get("EPP", values.get("EPP y")), msg=line)
            self.assertEqual(400.0, values["STV"])
        self.assertEqual({"EPP": 0.006, "STV": 400.0}, named(experiment, "img").full_stack.data_array.attrs["acquisition"])

    def test_matrixtranspose_exchanges_the_two(self) -> None:
        image = stack(values=np.arange(48.0).reshape(1, 6, 8))
        image.data_array.attrs.update({"EPP x": 0.012, "EPP y": 0.006})
        console, experiment = console_with(img=image)
        console.set_mode("igor")
        console.push("MatrixTranspose img")
        attrs = named(experiment, "img").full_stack.data_array.attrs
        self.assertEqual((0.006, 0.012), (attrs["EPP x"], attrs["EPP y"]))


class MixedSessionTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def shown(self, image: ImageStack):
        item_id = self.window.add_stack_to_experiment(image)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        QApplication.processEvents()
        return self.window.experiment.get(item_id), self.window.stack_display_windows[item_id]

    def console(self, line: str, mode: str = "igor") -> str:
        window = self.window._console_window()
        if window.console.mode != mode:
            window.set_mode(mode)
        start = len(window.output.toPlainText())
        for part in line.split("\n"):
            window.input.setText(part)
            window.execute_current()
        QApplication.processEvents()
        return window.output.toPlainText()[start:]

    def test_restore_after_a_console_line_of_values_keeps_what_was_drawn(self) -> None:
        for line, mode in (("wv *= 2", "igor"), ("for _l in w2: _l -= _l.mean()\n", "python")):
            item, display = self.shown(stack("wv" if mode == "igor" else "w2"))
            before = np.array(item.stack.data)
            self.window.backup_experiment_item(item.item_id)
            layer = display.viewer.drawing_layer
            layer.add_record({"kind": "text", "pin": "image", "points": [[2.0, 3.0]], "text": "domain A"})
            layer.add_record({"kind": "distance", "points": [[1.0, 1.0], [4.0, 5.0]], "layer": 0})
            self.console(line, mode)
            self.assertFalse(np.array_equal(item.stack.data, before))
            self.window.restore_experiment_backup(item.item_id)
            np.testing.assert_array_equal(item.stack.data, before)
            self.assertEqual(["distance", "text"], sorted(r["kind"] for r in layer.records()), line)
            display.close()

    def test_restore_after_setscale_in_the_console_takes_the_area_along(self) -> None:
        item, display = self.shown(stack())
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": [2.0, 1.0, 1.0, 1.0]})
        self.window.plot_z_profile(source_display=display)
        profile = self.window.z_profile_window
        # Rows 1 and 2, columns 2 and 3 of layer 0.
        self.assertAlmostEqual(17.5, profile._y[0])
        self.window.backup_experiment_item(item.item_id)
        self.console('SetScale/P x, 300, 50, "nm", wv; wv *= 2')
        self.assertEqual([400.0, 1.0, 50.0, 1.0], list(display.viewer.selection_geometry()["bounds"]))
        self.assertAlmostEqual(35.0, profile._y[0])
        self.window.restore_experiment_backup(item.item_id)
        QApplication.processEvents()
        # It stayed at 400, far outside the image, and the profile was empty.
        self.assertEqual([2.0, 1.0, 1.0, 1.0], list(display.viewer.selection_geometry()["bounds"]))
        self.assertAlmostEqual(17.5, profile._y[0])

    def test_restore_after_an_axis_was_turned_round_and_the_values_changed(self) -> None:
        item, display = self.shown(stack())
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": [1.0, 1.0, 1.0, 1.0]})
        self.window.plot_z_profile(source_display=display)
        self.window.backup_experiment_item(item.item_id)
        self.console('wv += 1')
        self.console('SetScale/I x, 7, 0, "µm", wv')  # column 1 is at 6 now
        self.assertEqual([5.0, 1.0, 1.0, 1.0], list(display.viewer.selection_geometry()["bounds"]))
        self.window.restore_experiment_backup(item.item_id)
        QApplication.processEvents()
        self.assertEqual([1.0, 1.0, 1.0, 1.0], list(display.viewer.selection_geometry()["bounds"]))
        self.assertAlmostEqual(16.5, self.window.z_profile_window._y[0])


if __name__ == "__main__":
    unittest.main()
