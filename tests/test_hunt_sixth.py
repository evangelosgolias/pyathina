"""The sixth hunt (21 December 2026): files loaded together, spectra with a
missing value, and the fixes of the five hunts before read again."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import tifffile
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina.io import find_files_matching, load_stacks_from_files
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class FilesTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def tif(self, relative: str, value: float) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, np.full((2, 3), value, dtype=np.float32))
        return path

    def test_a_macs_dot_underscore_files_are_left_out(self) -> None:
        self.tif("scan-0043-1.tif", 1.0)
        (self.root / "._scan-0043-1.tif").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 60)
        matches = find_files_matching(self.root, "*-0043-*")
        self.assertEqual([path.name for path in matches], ["scan-0043-1.tif"])

    def test_text_dat_files_are_no_layers(self) -> None:
        from pyathina.io import list_dat_files_in_folder

        (self.root / "spec-0042-a.dat").write_text("E\tI\n700\t1\n701\t2\n")
        with self.assertRaises(ValueError):  # no Elmitec image in it
            list_dat_files_in_folder(self.root)
        self.assertEqual(find_files_matching(self.root, "*-0042-*"), [])

    def test_a_one_dimensional_igor_wave_is_told_by_its_header(self) -> None:
        from pyathina.igor_io import ibw_is_profile

        try:
            from igorwriter import IgorWave
        except ImportError:
            self.skipTest("igorwriter is not installed")
        for name, values in (("one", np.arange(5.0)), ("two", np.ones((3, 4)))):
            path = self.root / f"{name}.ibw"
            wave = IgorWave(values, name=name)
            with open(path, "wb") as handle:
                wave.save(handle)
            self.assertEqual(ibw_is_profile(path), values.ndim == 1)

    def test_windows_1252_text_keeps_its_units(self) -> None:
        from pyathina.text_spectra import load_text_spectra

        path = self.root / "cp1252.txt"
        path.write_bytes("Position (µm)\tTemperature (°C)\n1\t20\n2\t21\n".encode("cp1252"))
        [spectrum] = load_text_spectra(path)
        self.assertIn("°C", str(spectrum.attrs) + spectrum.name)
        self.assertNotIn("\ufffd", str(spectrum.attrs) + spectrum.name)


class SpectraTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def spectrum(self, values, name: str):
        energies = xr.DataArray(np.linspace(700.0, 710.0, 11), dims=("x",), attrs={"long_name": "Photon energy", "units": "eV"})
        data = xr.DataArray(np.asarray(values, dtype=np.float64), dims=("x",), coords={"x": energies}, name=name)
        item = self.window.experiment.add_profile(data, name=name, kind="Igor wave")
        self.window._refresh_browser()
        self.window.display_saved_profile(item)
        QApplication.processEvents()
        return item, self.window._saved_profile_viewers_for_item(item.item_id)[0]

    def test_w1_over_w2_is_nan_where_w2_has_no_value(self) -> None:
        from pyathina import profile_operations as po

        w2 = np.full(11, 2.0)
        w2[5] = np.nan
        _a, viewer = self.spectrum(np.arange(1.0, 12.0) * 10, "sample")
        b, _viewer = self.spectrum(w2, "i0")
        self.window._add_dropped_profiles(viewer, [b.item_id])
        before = {item.item_id for item in self.window.experiment.items()}
        self.window._maybe_set_1d_operations_target(viewer)
        with patch.object(po.FormulaDialog, "exec", lambda self: po.QDialog.DialogCode.Accepted):
            self.window.one_d_operations.operations_bar.normalize_to_profile()
        [made] = [item for item in self.window.experiment.items() if item.item_id not in before]
        expected = np.arange(1.0, 12.0) * 10 / w2
        np.testing.assert_array_equal(np.asarray(made.profile.values), expected)

    def test_a_profile_window_fits_new_values_unless_zoomed(self) -> None:
        item, viewer = self.spectrum(np.sin(np.linspace(0, 3, 11)), "prof")
        self.window._console_window().run_igor_command("prof = prof*1000 + 500")
        QApplication.processEvents()
        viewer = self.window._saved_profile_viewers_for_item(item.item_id)[0]
        bottom, top = viewer.plot_widget.getPlotItem().getViewBox().viewRange()[1]
        values = self.window.experiment.get(item.item_id).profile.values
        self.assertLessEqual(bottom, float(values.min()))
        self.assertGreaterEqual(top, float(values.max()))


class ConsoleTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def console(self, line: str) -> str:
        return str(self.window._console_window().run_igor_command(line) or "")

    def image(self, name: str = "img") -> str:
        data = np.zeros((1, 40, 60))
        data[0, 20, 10] = 100.0
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        QApplication.processEvents()
        return item_id

    def test_igor_functions_and_operations_as_igors_pages_say(self) -> None:
        self.console("Make/O/N=(5,4) im = p + 10*q")
        self.console("ImageStats/G={1,9,0,1} im")
        runtime = self.window._console_window().console.igor
        self.assertEqual(runtime.variables["V_flag"], -1.0)
        self.console("ImageStats/G={1,3,0,1} im")
        self.assertEqual(runtime.variables["V_flag"], 0.0)
        self.assertEqual(runtime.variables["V_avg"], float(np.mean([[1, 2, 3], [11, 12, 13]])))
        self.console("Variable v1 = binomial(NaN, 2), v2 = binomial(5, Inf), v3 = binomial(10, 2)")
        self.assertTrue(np.isnan(runtime.variables["v1"]) and np.isnan(runtime.variables["v2"]))
        self.assertEqual(runtime.variables["v3"], 45.0)
        self.console("Variable n = poissonNoise(10), m = poissonNoise(NaN)")
        self.assertTrue(np.isfinite(runtime.variables["n"]) and np.isnan(runtime.variables["m"]))
        self.console("Make/O/C cw = {cmplx(1,2), cmplx(3,4)}")
        cw = next(item for item in self.window.experiment.items() if item.name == "cw")
        np.testing.assert_array_equal(np.asarray(cw.profile.values), [1 + 2j, 3 + 4j])

    def test_an_image_made_a_1d_wave_keeps_its_backup(self) -> None:
        item_id = self.image()
        self.window.experiment.create_backup(item_id)
        self.console("Redimension/N=2400 img")
        names = sorted((item.name, item.kind) for item in self.window.experiment.items())
        self.assertIn(("img_undo", "backup"), names)

    def test_undo_of_note_leaves_a_note_typed_since(self) -> None:
        from pyathina.experiment import USER_NOTE_METADATA_KEY

        item_id = self.image()
        self.console('Note img, "from the console"')
        self.window.save_dataset_note(item_id, "typed in the Info window")
        console = self.window._console_window().console
        console._undo(console._undo_stack.pop())
        note = self.window.experiment.get(item_id).metadata[USER_NOTE_METADATA_KEY]
        self.assertEqual(note["text"], "typed in the Info window")

    def test_reverse_sort_and_rotate_in_place_drop_the_text(self) -> None:
        for number, line in enumerate(
            ("Reverse {}", "Reverse/P/DIM=0 {}", "Make/O/N=60 key = 60-p; Sort key, {}", "Rotate 5, {}")
        ):
            with self.subTest(line=line):
                name = f"img{number}"
                item_id = self.image(name)
                window = self.window.stack_display_windows[item_id]
                window.viewer.drawing_layer.add_record(
                    {"kind": "text", "pin": "image", "points": [[10.0, 20.0]], "text": "B"}
                )
                self.console(line.format(name))
                kinds = [record["kind"] for record in window.viewer.drawing_layer.records()]
                self.assertEqual(kinds, [])


if __name__ == "__main__":
    unittest.main()
