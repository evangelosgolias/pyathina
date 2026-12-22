"""Stage 3 of complex data: complex curves (1D waves) and exports. A curve
window shows both parts (the imaginary one dashed, as Igor's cmplxMode 0),
one part, the magnitude or the phase; tools take the part shown, the real
part when both show. TIFF and pictures hold the part an image window shows;
text keeps both parts, as Igor's Save. Expected values come from numpy, not
athina's code paths."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import tifffile
import xarray as xr
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import complex_data
from pyathina.browser_items import profile_thumbnail
from pyathina.experiment import Experiment
from pyathina.image_export import export_image_item
from pyathina.models import ImageStack
from pyathina.text_export import export_profile_item_txt
from pyathina.tiff_export import export_image_item_tiff
from pyathina.profileviewer import SavedProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def _wave(n=9, dtype=np.complex128) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, n)
    values = (np.cos(2.0 * x) + 0.5 + 1j * (x ** 2 - 0.25)).astype(dtype)
    return x, values


class CurveWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def window(self, y, x=None) -> SavedProfileWindow:
        x = np.arange(len(y), dtype=np.float64) if x is None else x
        window = SavedProfileWindow(
            "id", "cw", x, y, x_label="x", y_label="Signal",
            profile_type="profile", source_name="cw",
        )
        self.addCleanup(dispose, window)
        return window

    def test_both_parts_show_first_the_tools_take_the_real_part(self) -> None:
        x, values = _wave()
        window = self.window(values, x)
        self.assertTrue(window.is_complex)
        self.assertFalse(window.cmb_curve_view.isHidden())
        self.assertEqual(window.curve_view, "real_imaginary")
        self.assertEqual(window.cmb_curve_view.currentText(), "Real + imaginary")
        np.testing.assert_array_equal(window.curve.getData()[1], values.real)
        imaginary = window.curve_imaginary
        self.assertTrue(imaginary.isVisible())
        np.testing.assert_array_equal(imaginary.getData()[1], values.imag)
        self.assertEqual(imaginary.opts["pen"].style(), Qt.PenStyle.DashLine)
        self.assertEqual(imaginary.opts["pen"].color(), window.curve.opts["pen"].color())
        _x, y, _extra = window._operation_profile_data()
        np.testing.assert_array_equal(y, values.real)
        self.assertEqual(window.shown_part(), complex_data.ShownPart("real"))
        self.assertIn("(real + imaginary)", window.windowTitle())
        self.assertIn("complex", window.info_label.text())

    def test_each_view(self) -> None:
        x, values = _wave()
        window = self.window(values, x)
        expected = {
            "real": values.real,
            "imaginary": values.imag,
            "magnitude": np.abs(values),
            "phase": np.arctan2(values.imag, values.real),
        }
        for view, numbers in expected.items():
            window.cmb_curve_view.setCurrentIndex(window.cmb_curve_view.findData(view))
            self.assertEqual(window.curve_view, view)
            np.testing.assert_allclose(window.curve.getData()[1], numbers, rtol=1e-12)
            _x, y, _extra = window._operation_profile_data()
            np.testing.assert_allclose(y, numbers, rtol=1e-12)
            self.assertFalse(window.curve_imaginary.isVisible())
            self.assertEqual(window.shown_part(), complex_data.ShownPart(view))
        window.set_curve_view("real_imaginary")
        self.assertTrue(window.curve_imaginary.isVisible())
        with self.assertRaises(ValueError):
            window.set_curve_view("colour")

    def test_the_imaginary_part_follows_the_curve_style(self) -> None:
        _x, values = _wave()
        window = self.window(values)
        window._profile_graph_set_target_color("main", "#d62728")
        self.assertEqual(window.curve_imaginary.opts["pen"].color().name(), "#d62728")
        self.assertEqual(window.curve_imaginary.opts["pen"].style(), Qt.PenStyle.DashLine)

    def test_real_curves_have_no_show_as_box(self) -> None:
        window = self.window(np.arange(5.0))
        self.assertTrue(window.cmb_curve_view.isHidden())
        self.assertIsNone(window.shown_part())
        self.assertIsNone(window.curve_imaginary)
        self.assertEqual(window.windowTitle(), "Saved profile - cw")
        # New values may be complex, and back.
        _x, values = _wave(5)
        window.set_profile(np.arange(5.0), values)
        self.assertFalse(window.cmb_curve_view.isHidden())
        np.testing.assert_array_equal(window._y, values.real)
        window.set_profile(np.arange(5.0), np.ones(5))
        self.assertTrue(window.cmb_curve_view.isHidden())
        self.assertFalse(window.curve_imaginary.isVisible())

    def test_single_precision_values(self) -> None:
        _x, values = _wave(dtype=np.complex64)
        window = self.window(values)
        window.set_curve_view("magnitude")
        self.assertEqual(window._y.dtype, np.float64)
        np.testing.assert_allclose(window._y, np.abs(values), rtol=1e-6)

    def test_thumbnail_of_a_complex_curve(self) -> None:
        x, values = _wave()
        profile = xr.DataArray(values, dims=("x",), coords={"x": x})
        pixmap = profile_thumbnail(profile)
        self.assertFalse(pixmap.isNull())
        image = pixmap.toImage()
        dark = sum(
            1
            for row in range(image.height())
            for column in range(image.width())
            if image.pixelColor(column, row).lightness() < 128
        )
        self.assertGreater(dark, 100)

    def test_curve_helpers(self) -> None:
        _x, values = _wave()
        np.testing.assert_array_equal(complex_data.curve_values(values), values.real)
        np.testing.assert_array_equal(complex_data.curve_values([1, 2]), [1.0, 2.0])
        self.assertEqual(complex_data.curve_part("real_imaginary"), complex_data.ShownPart("real"))
        self.assertEqual(complex_data.curve_part("phase"), complex_data.ShownPart("phase"))
        with self.assertRaises(ValueError):
            complex_data.curve_part("colour")


class ComplexCurveAppTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.x, self.values = _wave()
        wave = xr.DataArray(
            self.values, dims=("energy",),
            coords={"energy": xr.DataArray(self.x, dims=("energy",), attrs={"units": "eV"})},
            name="cw",
        )
        self.item = self.window.experiment.add_profile(wave, name="cw", kind="Igor wave")
        self.window._refresh_browser()
        self.messages = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(
                QMessageBox, kind,
                side_effect=lambda *args, kind=kind, **_kw: self.messages.append((kind, *args[1:3])),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self.assertEqual([m for m in self.messages if m[0] != "information"], [])
        super().tearDown()

    def test_window_and_tools_take_the_part_shown(self) -> None:
        # Without a window: the real part, as a curve shows it first.
        np.testing.assert_array_equal(self.window._profile_values(self.item), self.values.real)
        self.assertEqual(self.window._profile_part_name(self.item), "cw_real")
        self.window.display_experiment_item(self.item.item_id)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[self.item.item_id]
        self.assertTrue(viewer.is_complex)
        viewer.set_curve_view("phase")
        np.testing.assert_allclose(
            self.window._profile_values(self.item), np.angle(self.values), rtol=1e-12
        )
        self.assertEqual(self.window._profile_part_name(self.item), "cw_phase")

    def test_an_operation_result_is_named_and_recorded_by_its_part(self) -> None:
        self.window.display_experiment_item(self.item.item_id)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[self.item.item_id]
        viewer.set_curve_view("phase")
        x, y, _extra = viewer._operation_profile_data()
        saved = self.window._save_1d_profile_operation(
            viewer, "line", x, 2.0 * y, "double",
            {"operation": "expression", "expression": "2*w1"},
            display=False,
        )
        self.assertEqual(saved.name, "cw_phase_double")
        np.testing.assert_allclose(saved.profile.values, 2.0 * np.angle(self.values), rtol=1e-12)
        self.assertEqual(saved.profile.attrs["units"], "rad")
        self.assertFalse(np.iscomplexobj(saved.profile.values))

    def test_a_tool_names_the_part_it_was_opened_on(self) -> None:
        # The window showed another part when the result was saved.
        self.window.display_experiment_item(self.item.item_id)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[self.item.item_id]
        viewer.set_curve_view("magnitude")
        self.window.open_profile_baseline_subtraction(viewer, "saved")
        baseline = self.window.profile_baseline_windows[-1]
        viewer.set_curve_view("phase")
        before = {item.item_id for item in self.window.experiment.items()}
        baseline._emit_baseline()
        saved, = (item for item in self.window.experiment.items() if item.item_id not in before)
        self.assertEqual(saved.name, "cw_magnitude_baseline")
        self.assertNotEqual(saved.profile.attrs.get("units"), "rad")
        baseline.close()

    def test_a_dropped_complex_curve_brings_its_part(self) -> None:
        other = self.window.experiment.add_profile(
            xr.DataArray(np.ones(4), dims=("x",), coords={"x": np.arange(4.0)}),
            name="real_one", kind="Igor wave",
        )
        self.window.display_experiment_item(other.item_id)
        self.app.processEvents()
        target = self.window.saved_profile_windows[other.item_id]
        self.window._add_dropped_profiles(target, [self.item.item_id])
        entry = target._dropped_profiles[0]
        self.assertEqual(entry["name"], "cw_real")
        np.testing.assert_array_equal(entry["y"], self.values.real)

    def test_the_layout_keeps_what_the_window_shows(self) -> None:
        self.window.display_experiment_item(self.item.item_id)
        self.app.processEvents()
        self.window.saved_profile_windows[self.item.item_id].set_curve_view("magnitude")
        layout = self.window._current_workspace_layout_state()
        states = list(layout["profile_windows"].values())
        self.assertEqual(states[0]["curve_view"], "magnitude")
        self.window._close_saved_profile_windows()
        self.app.processEvents()
        self.window._restore_saved_profile_layouts(layout)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[self.item.item_id]
        self.assertEqual(viewer.curve_view, "magnitude")
        np.testing.assert_allclose(viewer._y, np.abs(self.values), rtol=1e-12)

    def test_the_data_browser_says_complex(self) -> None:
        self.window.workspace.update_preview(self.item)
        self.assertIn("complex", self.window.workspace.preview_details.text())


def _complex_stack_item(units: str = "a.u."):
    rng = np.random.default_rng(3)
    values = (rng.normal(size=(2, 5, 6)) + 1j * rng.normal(size=(2, 5, 6))).astype(np.complex64)
    experiment = Experiment()
    stack = ImageStack(values, name="obj")
    stack.data_array.attrs["units"] = units
    item = experiment.add_stack(stack, name="obj", kind="loaded")
    return item, values


class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_tiff_holds_the_part_given(self) -> None:
        item, values = _complex_stack_item()
        path = self.directory / "phase.tiff"
        export_image_item_tiff(item, path, part=complex_data.ShownPart("phase"))
        with tifffile.TiffFile(path) as tiff:
            data = tiff.asarray()
            metadata = tiff.shaped_metadata[0]
        np.testing.assert_allclose(data, np.arctan2(values.imag, values.real), rtol=1e-6)
        self.assertFalse(np.iscomplexobj(data))
        self.assertEqual(metadata["complex_part"]["part"], "phase")
        self.assertEqual(metadata["attrs"]["units"], "rad")
        # One frame, the magnitude.
        path = self.directory / "frame.tiff"
        export_image_item_tiff(item, path, frame_index=1, part=complex_data.ShownPart("magnitude"))
        np.testing.assert_allclose(tifffile.imread(path), np.abs(values[1]), rtol=1e-6)
        # Without a part: refused (TIFF holds real values).
        with self.assertRaises(ValueError):
            export_image_item_tiff(item, self.directory / "none.tiff")

    def test_pictures_render_the_part_given(self) -> None:
        item, values = _complex_stack_item()
        path = self.directory / "real.png"
        export_image_item(
            item, path, format_name="PNG", scope="image", frame_index=0,
            part=complex_data.ShownPart("real"),
        )
        picture = np.asarray(Image.open(path))
        real = values[0].real.astype(np.float64)
        expected = np.rint((real - real.min()) * 255.0 / (real.max() - real.min()))
        np.testing.assert_array_equal(picture, expected.astype(np.uint8))
        sidecar = json.loads(Path(str(path) + ".metadata.json").read_text())
        self.assertEqual(sidecar["complex_part"], {"part": "real"})
        with self.assertRaises(ValueError):
            export_image_item(item, self.directory / "x.png", format_name="PNG", scope="image")

    def test_text_keeps_both_parts_as_igor_saves_them(self) -> None:
        x, values = _wave()
        experiment = Experiment()
        profile = xr.DataArray(values, dims=("energy",), coords={"energy": x}, name="cw")
        item = experiment.add_profile(profile, name="cw", kind="Igor wave")
        path = self.directory / "cw.txt"
        export_profile_item_txt(item, path)
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertIn('# values: "complex"', lines)
        rows = [line for line in lines if not line.startswith("#")]
        self.assertEqual(rows[0], "energy\tcw.real\tcw.imag")
        table = np.array([[float(value) for value in row.split("\t")] for row in rows[1:]])
        np.testing.assert_array_equal(table[:, 0], x)
        np.testing.assert_array_equal(table[:, 1], values.real)
        np.testing.assert_array_equal(table[:, 2], values.imag)


class ExportImageCommandTests(MainWindowTestCase):
    def test_exports_the_part_the_window_shows(self) -> None:
        rng = np.random.default_rng(5)
        values = (rng.normal(size=(1, 4, 5)) + 1j * rng.normal(size=(1, 4, 5))).astype(np.complex64)
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="obj"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_complex_view("imaginary")
        self.window._set_active_window(item_id)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "obj.tiff"
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.export_settings.return_value = (path, "TIFF", "image", 300)
            with patch("pyathina.app_export.DatasetImageExportDialog", return_value=dialog) as made:
                self.assertTrue(self.window.export_image_dialog())
            self.assertEqual(made.call_args.kwargs["complex_part"], "imaginary part")
            np.testing.assert_array_equal(tifffile.imread(path), values[0].imag)
        self.assertIn("(imaginary part)", self.window.statusBar().currentMessage())


if __name__ == "__main__":
    unittest.main()
