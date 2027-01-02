"""Graph > Slice Viewer: a stack in three linked cuts (the user, 2026-12-16)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox
import pyqtgraph as pg

from pyathina.analysis import get_analysis_metadata
from pyathina.formatting import compact_number
from pyathina.image_frame import image_frame
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.info_cursor import InfoBar
from pyathina.models import ImageStack
from pyathina.slice_viewer import (
    Y_UP_KEY,
    averaged_range,
    axis_label,
    coordinate_text,
    number_in,
    slice_stack,
    slice_values,
)
from tests.main_window_case import MainWindowTestCase

KX = np.linspace(-1.35, 0.5, 12)
KY = np.linspace(-1.6, 1.8, 9)
ENERGY = np.linspace(42.0, 46.0, 7)


def law(x, y, z):
    """What the made-up band map holds at a place: no axis like another."""
    return 3.0 * x - 5.0 * y + 0.7 * z + x * y


def band_map(x=KX, y=KY, z=ENERGY, name="bands", **attrs) -> ImageStack:
    values = law(x[None, None, :], y[None, :, None], z[:, None, None])
    da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": z, "y": y, "x": x}, attrs=attrs)
    for axis, label, unit in (("x", "kx", "1/Å"), ("y", "ky", "1/Å"), ("z", "Energy", "eV")):
        da.coords[axis].attrs.update(long_name=label, units=unit)
    return ImageStack.from_xarray(da, name=name)


class SliceNumbersTests(unittest.TestCase):
    def test_every_cut_against_the_law(self) -> None:
        stack = band_map()
        np.testing.assert_allclose(slice_values(stack, "y", 3), law(KX[None], KY[3], ENERGY[:, None]))
        np.testing.assert_allclose(slice_values(stack, "x", 4), law(KX[4], KY[None], ENERGY[:, None]))
        np.testing.assert_allclose(slice_values(stack, "z", 5), law(KX[None], KY[:, None], ENERGY[5]))

    def test_averages_and_the_ends_of_the_data(self) -> None:
        self.assertEqual(
            [averaged_range(*case) for case in ((5, 1, 10), (5, 3, 10), (5, 4, 10), (0, 5, 10), (9, 5, 10), (1, 99, 3))],
            [(5, 5), (4, 6), (4, 7), (0, 2), (7, 9), (0, 2)],
        )
        stack = band_map()
        for axis, index, few in (("y", 3, stack.data[:, 2:5].mean(axis=1)), ("x", 0, stack.data[:, :, :2].mean(axis=2)), ("z", 6, stack.data[5:].mean(axis=0))):
            np.testing.assert_allclose(slice_values(stack, axis, index, 3), few)

    def test_angles_average_round_the_circle(self) -> None:
        data = np.zeros((2, 2, 2))
        data[0], data[1] = 179.0, -179.0
        stack = ImageStack(data, name="angles")
        stack.data_array.attrs["units"] = "deg"
        np.testing.assert_allclose(np.abs(slice_values(stack, "z", 0, 2)), 180.0)

    def test_a_saved_slice_is_what_is_shown(self) -> None:
        whole = ImageStack((np.arange(4 * 5 * 6) % 251).reshape(4, 5, 6).astype(np.uint16), name="counts")
        wave = band_map()
        wave = ImageStack.from_xarray(wave.data_array * (1 + 2j), name="complex")
        for stack in (band_map(FoVRot=12.0, pyathina_drawing=[{"kind": "line"}]), whole, wave):
            for axis, (across, up) in {"y": ("x", "z"), "x": ("y", "z"), "z": ("x", "y")}.items():
                for width in (1, 3):
                    with self.subTest(stack=stack.name, axis=axis, width=width):
                        saved = slice_stack(stack, axis, 2, width)
                        np.testing.assert_array_equal(saved.data[0], slice_values(stack, axis, 2, width))
                        self.assertEqual(saved.data.shape[0], 1)
                        if width == 1:
                            self.assertEqual(saved.data.dtype, stack.data.dtype)
                        self.assertFalse(np.shares_memory(saved.data, stack.data))
                        np.testing.assert_array_equal(saved.x_coords, getattr(stack, f"{across}_coords"))
                        np.testing.assert_array_equal(saved.y_coords, getattr(stack, f"{up}_coords"))
                        self.assertAlmostEqual(saved.z_coords[0], getattr(stack, f"{axis}_coords")[2])
                        for new, old in (("x", across), ("y", up), ("z", axis)):
                            self.assertEqual(saved.axis_label(new), axis_label(stack, old) if axis != "z" else stack.axis_label(old))
                        self.assertEqual("pyathina_drawing" in saved.data_array.attrs, axis == "z" and stack.name == "bands")

    def test_a_saved_mean_of_a_phase_that_was_unwrapped(self) -> None:
        # Two layers of it look like angles within one turn; the stack does not.
        data = np.zeros((4, 3, 3))
        data[0], data[1], data[2], data[3] = 179.0, -179.0, 400.0, 760.0
        stack = ImageStack(data, name="phase")
        stack.data_array.attrs["units"] = "deg"
        self.assertEqual(float(slice_values(stack, "z", 0, 2)[0, 0]), 0.0)
        for axis in "xyz":
            saved = slice_stack(stack, axis, 0, 2)
            np.testing.assert_allclose(saved.data[0], slice_values(stack, axis, 0, 2))

    def test_the_value_shown_selects_its_slice_again(self) -> None:
        for coords, unit in (
            (np.arange(9) * 0.025, "s"), (1.7e9 + np.arange(9) * 0.025, "s"), (1.7e12 + np.arange(9) * 25.0, "ms"),
            (1.25 + np.arange(9) * 1e-8, "m"), (np.arange(9) * 1e-11, "m"), (-1.7e9 - np.arange(9) * 0.025, "s"),
        ):
            shown = [coordinate_text(coords, index, unit) for index in range(9)]
            with self.subTest(shown=shown[:2]):
                self.assertEqual([int(np.argmin(np.abs(coords - number_in(text, unit)))) for text in shown], list(range(9)))
        # The rounding of the numbers is no step.
        self.assertEqual(coordinate_text(np.array([700.1, np.nextafter(700.1, 701.0), 700.3]), 2), "700.3")
        # Also where two scans joined have a value twice, but for that.
        energies = np.sort(np.concatenate([np.arange(700.0, 710.0, 0.1), 700.0 + np.cumsum(np.full(100, 0.1))]))
        self.assertLess(np.diff(energies).min(), 1e-9)
        for index, value in enumerate(energies):
            self.assertEqual(float(coordinate_text(energies, index)), round(value, 1))
            self.assertLessEqual(len(coordinate_text(energies, index)), 13)

    def test_texts(self) -> None:
        self.assertEqual(coordinate_text(KY, 4, "1/Å"), "0.1 1/Å")
        self.assertEqual(coordinate_text(np.arange(5.0), 3), "3")
        self.assertEqual(coordinate_text(np.array([0.0, 1.5e-9]), 1, "m"), "1.5e-9 m")
        for text, value in (("44.2 eV", 44.2), ("−0.4 1/Å", -0.4), ("1e3", 1000.0), ("eV", None), ("", None), ("nan", None),
                            ("700,5 eV", 700.5), ("1 234", 1234.0), ("1 234,5 1/Å", 1234.5), ("1 23", None)):
            self.assertEqual(number_in(text), value)
        # Behind it the unit of the axis, or another of the same quantity.
        for text, unit, value in (("-300 meV", "eV", -0.3), ("−0,3 eV", "eV", -0.3), ("0.05 keV", "eV", 50.0), ("50", "eV", 50.0),
                                  ("500 nm", "µm", 0.5), ("2 um", "µm", 2.0), ("0.1 1/Å", "1/Å", 0.1), ("5 nm", "eV", None),
                                  ("5 eV", "", 5.0), ("3 px", "index", 3.0), ("1 23 eV", "eV", None),
                                  ("−0.2 Å⁻¹", "1/Å", -0.2), ("0.2 1/Å", "Å^-1", 0.2), ("2 1/nm", "1/Å", 0.2), ("0.2 Å", "1/Å", None)):
            with self.subTest(text=text, unit=unit):
                self.assertEqual(number_in(text, unit), value)


class SliceViewerTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("slice_viewer",)

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(app_settings().remove, Y_UP_KEY)
        app_settings().remove(Y_UP_KEY)

    def test_level_fields_left_as_they_were_keep_the_contrast_automatic(self) -> None:
        data = np.tile(np.arange(20.0).reshape(4, 5), (3, 1, 1))
        data[2] *= 100.0
        viewer = self.view(ImageStack(data, name="levels"), layer=0)
        viewer.btn_hist.setChecked(True)
        viewer.chk_same.setChecked(True)

        def levels() -> list[float]:  # of the layer z = 2
            viewer.set_index("z", 2)
            shown = list(viewer.views["z"].hist.getLevels())
            viewer.set_index("z", 0)
            return shown

        automatic = levels()
        low, high = viewer.level_controls.edit_low, viewer.level_controls.edit_high
        for field in (low, high):  # clicked into, and left
            field.editingFinished.emit()
        self.assertEqual(levels(), automatic)
        self.assertGreater(automatic[1], 1000.0)
        high.selectAll()
        QTest.keyClicks(high, "15")
        QTest.keyClick(high, Qt.Key.Key_Return)
        self.assertEqual(levels()[1], 15.0)

    def test_the_crossing_curves_have_room_for_long_numbers(self) -> None:
        viewer = self.view(ImageStack(2e6 * np.random.default_rng(1).random((6, 8, 9)), name="counts"))
        viewer.btn_profiles.setChecked(True)
        for axis, graph in viewer.panel.crossing.items():
            left = graph.plot.getAxis("left")
            left._updateMaxTextSize(5)
            self.assertEqual(left.maximumWidth(), 40, axis)
            left._updateMaxTextSize(70)  # as pyqtgraph does for a number that wide
            self.assertGreaterEqual(left.maximumWidth(), 70, axis)

    def view(self, stack, layer: int = 2):
        self.item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id, display)
        display.set_frame(min(layer, stack.n_images - 1))
        self.window.run_command("slice_viewer")
        viewer = self.window.slice_viewer_windows[self.item_id]
        QTest.qWait(60)
        return viewer

    def on_screen(self, viewer, axis, across, up):
        """The value painted at a place of a view, from its picture alone."""
        view = viewer.views[axis]
        pixel = view.image.mapFromScene(view.box.mapViewToScene(QPointF(across, up)))
        return view.image.image[int(np.floor(pixel.y())), int(np.floor(pixel.x()))]

    def test_every_place_shows_its_own_value(self) -> None:
        for name, x, y, z in (
            ("ascending", KX, KY, ENERGY), ("descending", KX[::-1], KY[::-1], ENERGY[::-1]), ("offset", KX + 50, KY, ENERGY),
        ):
            viewer = self.view(band_map(x, y, z, name=name))
            for up in (False, True):
                viewer.chk_y_up.setChecked(up)
                viewer.set_index("x", 3), viewer.set_index("y", 5), viewer.set_index("z", 1)
                with self.subTest(name=name, up=up):
                    for i in (0, 4, 11):
                        for k in (0, 3, 6):
                            self.assertAlmostEqual(self.on_screen(viewer, "y", x[i], z[k]), law(x[i], y[5], z[k]))
                        for j in (0, 2, 8):
                            self.assertAlmostEqual(self.on_screen(viewer, "z", x[i], y[j]), law(x[i], y[j], z[1]))
                    for j in (0, 2, 8):
                        self.assertAlmostEqual(self.on_screen(viewer, "x", y[j], z[6]), law(x[3], y[j], z[6]))
                # The energy up in both cuts, ky as the image window has it, or up.
                for axis in ("x", "y"):
                    box = viewer.views[axis].box
                    self.assertLess(box.mapViewToScene(QPointF(0, 46)).y(), box.mapViewToScene(QPointF(0, 42)).y())
                box = viewer.views["z"].box
                higher = box.mapViewToScene(QPointF(0, 1)).y() < box.mapViewToScene(QPointF(0, 0)).y()
                self.assertEqual(higher, up)
            viewer.close()

    def test_lines_boxes_clicks_wheel_and_keys_move_the_cuts(self) -> None:
        viewer = self.view(band_map())
        self.assertEqual(viewer.indices, {"x": 6, "y": 4, "z": 2})  # the layer in front
        views = viewer.views
        # A line lies on its slice, in both views that have it.
        line = views["y"].lines["z"]
        line.setValue(45.1)
        line.sigDragged.emit(line)
        self.assertEqual(viewer.indices["z"], 5)
        for axis in ("x", "y"):
            self.assertAlmostEqual(views[axis].lines["z"].value(), ENERGY[5])
        np.testing.assert_array_equal(views["z"].values, viewer.stack.data[5])
        views["x"].spin.setValue(3)
        np.testing.assert_array_equal(views["x"].values, viewer.stack.data[:, :, 3])
        self.assertEqual(views["x"].edit.text(), coordinate_text(KX, 3, "1/Å"))
        edit = views["z"].edit
        for text, index in (("43.4", 2), ("99 eV", 6), ("nonsense", 6), ("0.0434 keV", 2), ("99 nm", 2), ("99 eV", 6)):
            edit.setText(text)
            edit.setModified(True)
            edit.editingFinished.emit()
            self.assertEqual((viewer.indices["z"], edit.text()), (index, coordinate_text(ENERGY, index, "eV")))
        views["z"].clicked.emit(views["z"], QPointF(KX[9] + 0.01, KY[1] - 0.01))
        self.assertEqual((viewer.indices["x"], viewer.indices["y"]), (9, 1))
        self.assertIn(f"value {law(KX[9], KY[1], ENERGY[6]):.4g}"[:10], viewer.readout.text())
        views["z"].stepped.emit(views["z"], "cut", -1)  # the wheel
        self.assertEqual(viewer.indices["z"], 5)
        QTest.keyClick(views["z"].graphics, Qt.Key.Key_Down)  # on the screen: ky grows downwards
        self.assertEqual(viewer.indices["y"], 2)
        viewer.chk_y_up.setChecked(True)
        QTest.keyClick(views["z"].graphics, Qt.Key.Key_Down)
        self.assertEqual(viewer.indices["y"], 1)
        QTest.keyClick(views["z"].graphics, Qt.Key.Key_Right)
        QTest.keyClick(views["z"].graphics, Qt.Key.Key_PageUp, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual((viewer.indices["x"], viewer.indices["z"]), (10, 6))

    def test_cursors_read_the_slices(self) -> None:
        # ⌘I (the user, 2026-12-16: "to explore the values").
        viewer = self.view(band_map())
        viewer.activateWindow()
        QTest.qWait(50)
        QTest.keyClick(viewer.views["x"].graphics, Qt.Key.Key_I, Qt.KeyboardModifier.ControlModifier)
        cursors = viewer._info_cursor.cursors
        self.assertTrue(all(cursor.is_shown() and not cursor.bar.isHidden() for cursor in cursors.values()))
        indices = dict(viewer.indices)
        for axis, (x, y, z) in {"y": (KX[3], KY[4], ENERGY[5]), "x": (KX[6], KY[7], ENERGY[1]), "z": (KX[9], KY[0], ENERGY[2])}.items():
            place = {"x": x, "y": y, "z": z}
            cut = viewer.views[axis].cut
            cursors[axis].target.setPos(place[cut.across] + 0.02, place[cut.up] - 0.02)  # dragged: it snaps
            read = cursors[axis].values()
            self.assertAlmostEqual(read["x"], place[cut.across])
            self.assertAlmostEqual(read["y"], place[cut.up])
            self.assertAlmostEqual(read["value"], law(x, y, z))
        self.assertEqual(viewer.indices, indices)  # the cuts stay
        line = cursors["y"].bar.text()
        for part in ("kx = -0.8454545 1/Å", "Energy = 45.33333 eV", "value = ", "at ky 0.1 1/Å"):
            self.assertIn(part, line)
        # Another slice, or an average: the same place, its new value.
        viewer.set_index("y", 1)
        QTest.qWait(30)
        self.assertAlmostEqual(cursors["y"].values()["value"], law(KX[3], KY[1], ENERGY[5]))
        self.assertIn("at ky -1.18", cursors["y"].bar.text())
        viewer.spin_average.setValue(3)
        QTest.qWait(30)
        self.assertAlmostEqual(cursors["y"].values()["value"], law(KX[3], KY[:3], ENERGY[5]).mean())
        # ⌥ and the arrows, the way it goes on the screen; plain ones move the cuts.
        viewer.activateWindow()
        viewer.views["y"].graphics.setFocus()
        QTest.qWait(50)
        QTest.keyClick(viewer.views["y"].graphics, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
        self.assertAlmostEqual(cursors["y"].values()["y"], ENERGY[6])
        self.assertEqual(viewer.indices["z"], 2)
        cursors["z"].bar.btn_close.click()  # one × hides all, ⌘I shows them again where they were
        self.assertFalse(viewer._info_cursor.is_shown())
        viewer._info_cursor.toggle()
        self.assertAlmostEqual(cursors["z"].values()["x"], KX[9])

    def test_cursors_never_widen_the_window(self) -> None:
        viewer = self.view(band_map())
        viewer.resize(760, 480)
        viewer.make_info_cursor().show()
        QTest.qWait(150)
        self.assertEqual((viewer.width(), viewer.height()), (760, 480))
        heights = [view.box.height() for view in viewer.views.values()]
        self.assertLess(max(heights) - min(heights), 2)
        # With little room the value is what stays.
        bar = viewer.views["x"].findChild(InfoBar)
        value = viewer.views["x"].values[3, 4]
        for text in bar.lbl_values._lines[-2:]:
            self.assertTrue(text.endswith(f"{value:.5g}"), text)
        self.assertNotIn("…", bar.shown_text())

    def test_contrast_of_each_view_or_of_all(self) -> None:
        viewer = self.view(band_map())
        viewer.auto_contrast(mean_sigma=False)
        levels = {axis: view.hist.getLevels() for axis, view in viewer.views.items()}
        for axis, view in viewer.views.items():
            np.testing.assert_allclose(levels[axis], (view.values.min(), view.values.max()))
        viewer.chk_same.setChecked(True)
        low = min(view.values.min() for view in viewer.views.values())
        high = max(view.values.max() for view in viewer.views.values())
        for view in viewer.views.values():
            np.testing.assert_allclose(view.hist.getLevels(), (low, high))
        viewer.views["x"].hist.setLevels(1.0, 2.0)  # by the user: for all, and kept
        viewer.set_index("z", 6)
        for view in viewer.views.values():
            np.testing.assert_allclose(view.hist.getLevels(), (1.0, 2.0))
        viewer.chk_same.setChecked(False)
        viewer.views["x"].hist.setLevels(1.0, 2.0)
        viewer.set_index("x", 0), viewer.set_index("y", 0)
        np.testing.assert_allclose(viewer.views["x"].hist.getLevels(), (1.0, 2.0))
        np.testing.assert_allclose(viewer.views["y"].hist.getLevels(), (viewer.views["y"].values.min(), viewer.views["y"].values.max()))

    def test_empty_places_and_no_contrast_at_all(self) -> None:
        stack = band_map()
        stack.data_array.data[:, 0] = np.nan
        stack.data_array.data[2] = np.nan
        viewer = self.view(ImageStack.from_xarray(stack.data_array, name="holes"))
        viewer.set_index("y", 0)
        viewer.btn_hist.setChecked(True)
        QTest.qWait(50)
        for view in viewer.views.values():
            self.assertTrue(np.isfinite(view.hist.getLevels()).all())

    def test_zoom_is_shared_and_double_click_shows_all(self) -> None:
        viewer = self.view(band_map())
        viewer.views["z"].box.setRange(xRange=(-0.5, 0.2), yRange=(-1.0, 0.0), padding=0)
        np.testing.assert_allclose(viewer.views["y"].shown_range("x"), viewer.views["z"].shown_range("x"))
        np.testing.assert_allclose(viewer.views["x"].shown_range("y"), viewer.views["z"].shown_range("y"))
        # A double-click as the system sends it (QTest adds a press).
        graphics = viewer.views["x"].graphics
        port, box = graphics.viewport(), viewer.views["x"].box
        place = QPointF(graphics.mapFromScene(box.mapViewToScene(QPointF(-0.5, 44.0))))
        kinds, left = QEvent.Type, Qt.MouseButton.LeftButton
        for kind in (kinds.MouseButtonPress, kinds.MouseButtonRelease, kinds.MouseButtonDblClick, kinds.MouseButtonRelease):
            QApplication.sendEvent(port, QMouseEvent(kind, place, QPointF(port.mapToGlobal(place)), left, left, Qt.KeyboardModifier.NoModifier))
        edges = viewer.stack.axis_edges("y")
        np.testing.assert_allclose(viewer.views["z"].shown_range("y"), (edges[0], edges[-1]))

    def test_the_pictures_are_equally_wide(self) -> None:
        viewer = self.view(band_map())
        for size in ((1180, 600), (760, 480)):
            viewer.resize(*size)
            QTest.qWait(150)
            widths = [view.box.width() for view in viewer.views.values()]
            self.assertLess(max(widths) - min(widths), 6, widths)
            self.assertEqual((viewer.width(), viewer.height()), size)
        self.assertIn(viewer.views["x"].title.text(), ("at kx", "kx"))
        viewer.resize(1180, 600)
        QTest.qWait(150)
        self.assertEqual(viewer.views["x"].title.text(), "Energy–ky at kx")

    def test_save_slice(self) -> None:
        viewer = self.view(band_map())
        viewer.spin_average.setValue(3)
        before = {item.item_id for item in self.window.experiment.items()}
        viewer._fill_save_menu()
        actions = [a for a in viewer.save_menu.actions() if not a.isSeparator()]
        self.assertEqual([a.text() for a in actions][:2], ["Energy–kx at ky 0.1 1/Å", "Energy–ky at kx -0.34 1/Å"])
        actions[-1].trigger()
        saved = {i.name: i for i in self.window.experiment.items() if i.item_id not in before}
        self.assertEqual(set(saved), {"bands_y4", "bands_x6", "bands_z2"})
        np.testing.assert_allclose(saved["bands_x6"].stack.data[0], viewer.stack.data[:, :, 5:8].mean(axis=2))
        record = saved["bands_x6"].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["axis_name"], record["slices"], record["source"]["item_id"]), ("slice", "kx", [5, 7], self.item_id))
        self.assertIsNone(image_frame(saved["bands_x6"].stack))
        self.assertIsNotNone(image_frame(saved["bands_z2"].stack))

    # ---- profiles (layout A, the user's pick of 2026-12-18)
    def place(self, viewer, x=5, y=4, z=3) -> None:
        viewer.set_index("x", x), viewer.set_index("y", y), viewer.set_index("z", z)

    def test_profiles_docked_to_one_view(self) -> None:
        viewer = self.view(band_map())
        viewer.resize(1180, 600)
        self.place(viewer)
        viewer.views["y"].btn_profile.click()
        view = viewer.views["y"]  # Energy–kx at ky
        self.assertTrue(view.docked)
        x, values = view.top_curve.getData()
        np.testing.assert_allclose(x, KX)
        np.testing.assert_allclose(values, law(KX, KY[4], ENERGY[3]))
        values, y = view.side_curve.getData()  # turned on its side
        np.testing.assert_allclose(y, ENERGY)
        np.testing.assert_allclose(values, law(KX[5], KY[4], ENERGY))
        self.assertAlmostEqual(view.top_mark.value(), KX[5])
        self.assertAlmostEqual(view.side_mark.value(), ENERGY[3])
        # Average 3 (of ky) and lines 3 wide: the law is linear in each axis
        # and has x*y, so the mean over a box is the law at the box's means.
        viewer.spin_average.setValue(3)
        viewer.spin_line_width.setValue(3)
        np.testing.assert_allclose(view.top_curve.getData()[1], law(KX, KY[3:6].mean(), ENERGY[2:5].mean()))
        np.testing.assert_allclose(view.side_curve.getData()[0], law(KX[4:7].mean(), KY[3:6].mean(), ENERGY))
        # The lines show what they take: three slices around each cut.
        bands = view.width_bands
        self.assertTrue(bands["z"].isVisible() and bands["x"].isVisible())
        np.testing.assert_allclose(bands["z"].getRegion(), viewer.stack.axis_edges("z")[[2, 5]])
        np.testing.assert_allclose(bands["x"].getRegion(), viewer.stack.axis_edges("x")[[4, 7]])
        self.assertFalse(viewer.views["x"].width_bands["z"].isVisible())  # not docked there
        # A cut moved: the curves follow.
        viewer.set_index("z", 5)
        self.assertAlmostEqual(view.side_mark.value(), ENERGY[5])
        np.testing.assert_allclose(view.top_curve.getData()[1], law(KX, KY[3:6].mean(), ENERGY[4:7].mean()))
        # One view at a time; the graphs share the picture's axes.
        viewer.views["z"].btn_profile.click()
        self.assertFalse(view.docked)
        self.assertFalse(view.btn_profile.isChecked())
        other = viewer.views["z"]
        QTest.qWait(80)
        np.testing.assert_allclose(other.top.getViewBox().viewRange()[0], other.box.viewRange()[0])
        np.testing.assert_allclose(other.dock_side.getViewBox().viewRange()[1], other.box.viewRange()[1])
        self.assertEqual(other.dock_side.getViewBox().yInverted(), other.box.yInverted())
        viewer.chk_y_up.click()
        self.assertEqual(other.dock_side.getViewBox().yInverted(), other.box.yInverted())
        other.btn_profile.click()
        self.assertIsNone(viewer.docked_view())
        self.assertEqual((viewer.width(), viewer.height()), (1180, 600))

    def test_the_column_where_the_cuts_cross(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        viewer.btn_profiles.click()
        self.assertTrue(viewer.panel.isVisible())
        crossing = viewer.panel.crossing
        np.testing.assert_allclose(crossing["z"].curve.getData()[1], law(KX[5], KY[4], ENERGY))
        np.testing.assert_allclose(crossing["x"].curve.getData()[1], law(KX, KY[4], ENERGY[3]))
        np.testing.assert_allclose(crossing["y"].curve.getData()[1], law(KX[5], KY, ENERGY[3]))
        viewer.spin_line_width.setValue(3)
        np.testing.assert_allclose(crossing["z"].curve.getData()[1], law(KX[4:7].mean(), KY[3:6].mean(), ENERGY))
        # Every cut line shows its band, in every view.
        for view in viewer.views.values():
            self.assertTrue(all(band.isVisible() for band in view.width_bands.values()))
        viewer.panel.mode_buttons["area"].click()
        self.assertFalse(any(band.isVisible() for view in viewer.views.values() for band in view.width_bands.values()))
        viewer.panel.mode_buttons["crossing"].click()
        # Dragging a mark moves its cut.
        crossing["z"].mark.setValue(ENERGY[6] - 0.1)
        crossing["z"].mark.sigDragged.emit(crossing["z"].mark)
        self.assertEqual(viewer.indices["z"], 6)
        self.assertAlmostEqual(crossing["z"].mark.value(), ENERGY[6])

    def test_a_line_drawn_and_the_plane_under_it(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        viewer.btn_line.click()
        self.assertEqual((viewer.panel.mode(), viewer.views["x"].drawing), ("line", "line"))
        # Drawn by a drag in the ky–kx view, as the mouse does it.
        view = viewer.views["z"]
        start, end = QPointF(KX[2], KY[1]), QPointF(KX[9], KY[6])
        for done, point in ((False, QPointF(KX[4], KY[2])), (True, end)):
            event = MagicMock()
            event.button.return_value = Qt.MouseButton.LeftButton
            event.buttonDownScenePos.return_value = view.box.mapViewToScene(start)
            event.scenePos.return_value = view.box.mapViewToScene(point)
            event.isFinish.return_value = done
            view.sheet.mouseDragEvent(event)
        self.assertFalse(viewer.btn_line.isChecked())  # drawn: the tool is off
        self.assertIsNone(view.drawing)
        (h0, u0), (h1, u1) = viewer.line_points()
        np.testing.assert_allclose((h0, u0, h1, u1), (KX[2], KY[1], KX[9], KY[6]), atol=1e-9)
        positions, profile = viewer.panel.line.curve.getData()
        length = np.hypot(KX[9] - KX[2], KY[6] - KY[1])
        self.assertAlmostEqual(positions[-1], length)
        xs = KX[2] + positions / length * (KX[9] - KX[2])
        ys = KY[1] + positions / length * (KY[6] - KY[1])
        np.testing.assert_allclose(profile, law(xs, ys, ENERGY[3]))
        plane = viewer.panel.plane_image.image
        self.assertEqual(plane.shape, (ENERGY.size, positions.size))
        np.testing.assert_allclose(plane[6], law(xs, ys, ENERGY[6]))
        # Line width: a band along the line, three pixels wide.
        self.assertFalse(viewer.line_band.isVisible())
        viewer.spin_line_width.setValue(3)
        self.assertTrue(viewer.line_band.isVisible())
        (corners,) = viewer.band_corners  # one segment
        self.assertEqual(len(corners), 4)
        side = np.subtract(corners[0], corners[3])
        pixels = np.hypot(side[0] / (KX[1] - KX[0]), side[1] / (KY[1] - KY[0]))
        self.assertAlmostEqual(pixels, 3.0)
        viewer.spin_line_width.setValue(1)
        # The profile is what the view shows: with Average, of the energies averaged.
        viewer.spin_average.setValue(3)
        np.testing.assert_allclose(viewer.panel.line.curve.getData()[1], law(xs, ys, ENERGY[2:5].mean()))
        # The mark on the plane moves the energy cut.
        viewer.panel.plane_mark.setValue(ENERGY[1])
        viewer.panel.plane_mark.sigDragged.emit(viewer.panel.plane_mark)
        self.assertEqual(viewer.indices["z"], 1)
        # Saved: the line profile and the plane, with where they were taken.
        before = {item.item_id for item in self.window.experiment.items()}
        viewer._fill_save_menu()
        texts = [action.text() for action in viewer.save_menu.actions()]
        self.assertIn("Line Profile", texts)
        next(a for a in viewer.save_menu.actions() if a.text() == "Line Profile").trigger()
        next(a for a in viewer.save_menu.actions() if a.text() == "Plane under the Line").trigger()
        saved = {i.name: i for i in self.window.experiment.items() if i.item_id not in before}
        self.assertEqual(set(saved), {"bands_lprof", "bands_pprof"})
        line = saved["bands_lprof"].profile
        np.testing.assert_allclose(line.values, law(xs, ys, ENERGY[0:3].mean()))
        self.assertEqual(line.dims, ("distance",))
        self.assertEqual(line.coords["distance"].attrs["units"], "1/Å")
        record = get_analysis_metadata(saved["bands_lprof"])
        self.assertEqual(record["source"]["item_id"], self.item_id)
        self.assertEqual(record["geometry"]["slices"], {"z": [0, 2]})
        self.assertEqual(record["parameters"]["source_tool"], "slice_viewer")
        plane = saved["bands_pprof"].stack
        np.testing.assert_allclose(plane.data[0, 4], law(xs, ys, ENERGY[4]))
        np.testing.assert_allclose(plane.y_coords, ENERGY)
        self.assertEqual(plane.axis_label("y"), "Energy (eV)")
        # Taken away.
        viewer.panel.btn_remove.click()
        self.assertIsNone(viewer.line_roi)
        self.assertNotIn("Line Profile", [a.text() for a in (viewer._fill_save_menu() or viewer.save_menu.actions())])

    def test_a_path_of_several_segments(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        view = viewer.views["z"]
        points = [(KX[2], KY[1]), (KX[6], KY[4]), (KX[10], KY[4])]
        # Draw path: a click for each point, a double-click at the last.
        viewer.btn_path.click()
        indices = dict(viewer.indices)
        for point in points:
            view.path_clicked.emit(view, QPointF(*point), False)
        self.assertEqual(viewer.indices, indices)  # the clicks set points, not the cuts
        self.assertTrue(viewer.btn_path.isChecked())
        view.path_clicked.emit(view, QPointF(*points[-1]), True)
        self.assertFalse(viewer.btn_path.isChecked())
        self.assertEqual(viewer.panel.mode(), "line")
        np.testing.assert_allclose(viewer.line_points(), points)
        # Along it: the distance travelled, the law at each place.
        first = float(np.hypot(KX[6] - KX[2], KY[4] - KY[1]))
        whole = first + KX[10] - KX[6]
        positions, profile = viewer.panel.line.curve.getData()
        self.assertAlmostEqual(positions[-1], whole)
        on_first = positions <= first
        xs = np.where(on_first, KX[2] + positions / first * (KX[6] - KX[2]), KX[6] + positions - first)
        ys = np.where(on_first, KY[1] + positions / first * (KY[4] - KY[1]), KY[4])
        np.testing.assert_allclose(profile, law(xs, ys, ENERGY[3]))
        np.testing.assert_allclose(viewer.panel.plane_image.image[5], law(xs, ys, ENERGY[5]))
        # Its corners are marked on both graphs, and numbered in the view.
        marks = sorted({round(line.value(), 9) for line, plot in viewer.panel._marks if plot is viewer.panel.line.plot})
        np.testing.assert_allclose(marks, [0.0, first, whole])
        self.assertEqual([label.toPlainText() for label in viewer._path_labels], ["1", "2", "3"])
        # Names label the points and the axes.
        viewer.panel.edit_names.setText("M Γ K")
        self.assertEqual([label.toPlainText() for label in viewer._path_labels], ["M", "Γ", "K"])
        ticks = viewer.panel.plane_plot.getAxis("bottom")._tickLevels[0]
        self.assertEqual([name for _value, name in ticks], ["M", "Γ", "K"])
        # A wider line: a band for each segment.
        viewer.spin_line_width.setValue(3)
        self.assertEqual(len(viewer.band_corners), 2)
        viewer.spin_line_width.setValue(1)
        # Saved with its points.
        before = {item.item_id for item in self.window.experiment.items()}
        viewer.save_profile("plane")
        (saved,) = [i for i in self.window.experiment.items() if i.item_id not in before]
        np.testing.assert_allclose(saved.stack.x_coords, positions)
        geometry = get_analysis_metadata(saved)["geometry"]
        np.testing.assert_allclose(geometry["points"], points)
        self.assertEqual(geometry["point_names"], ["M", "Γ", "K"])
        np.testing.assert_allclose(geometry["point_positions"], [0.0, first, whole])
        # Return ends a path too; Esc with one point leaves nothing new.
        viewer.remove_drawn("line")
        viewer.btn_path.click()
        view.path_clicked.emit(view, QPointF(*points[0]), False)
        view.path_clicked.emit(view, QPointF(*points[1]), False)
        QTest.keyClick(view.graphics, Qt.Key.Key_Return)
        self.assertFalse(viewer.btn_path.isChecked())
        self.assertEqual(len(viewer.line_points()), 2)
        viewer.remove_drawn("line")
        viewer.btn_path.click()
        view.path_clicked.emit(view, QPointF(*points[0]), False)
        QTest.keyClick(view.graphics, Qt.Key.Key_Escape)
        self.assertIsNone(viewer.line_roi)
        self.assertFalse(viewer.btn_path.isChecked())
        # A path given whole, and a corner dragged.
        viewer.draw_path("z", points)
        handle = viewer.line_roi.getHandles()[1]
        viewer.line_roi.movePoint(handle, QPointF(KX[6], KY[6]))
        np.testing.assert_allclose(viewer.line_points()[1], (KX[6], KY[6]))
        self.assertAlmostEqual(viewer.panel.line.curve.getData()[0][-1], np.hypot(KX[6] - KX[2], KY[6] - KY[1]) + np.hypot(KX[10] - KX[6], KY[4] - KY[6]))

    def test_names_stay_with_their_points_and_end_with_their_path(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        view = viewer.views["z"]
        points = [(KX[2], KY[1]), (KX[6], KY[1]), (KX[10], KY[6])]
        labels = lambda: [(label.toPlainText(), round(label.pos().x(), 6)) for label in viewer._path_labels]
        viewer.draw_path("z", points)
        viewer.panel.edit_names.setText("M Γ K")
        # A point added on the second segment (the names moved to others).
        roi = viewer.line_roi
        roi.segmentClicked(roi.segments[1], pos=roi.segments[1].mapFromParent(QPointF(KX[8], 0.5 * (KY[1] + KY[6]))))
        self.assertEqual(len(viewer.line_points()), 4)
        self.assertEqual(labels(), [("M", round(KX[2], 6)), ("Γ", round(KX[6], 6)), ("?", round(viewer.line_points()[2][0], 6)), ("K", round(KX[10], 6))])
        self.assertEqual(viewer.panel.edit_names.text().split(), ["M", "Γ", "?", "K"])
        # And removed again.
        roi.removeHandle(roi.getHandles()[2])
        self.assertEqual(labels(), [("M", round(KX[2], 6)), ("Γ", round(KX[6], 6)), ("K", round(KX[10], 6))])
        self.assertEqual(viewer.profile_data("line")["geometry"]["point_names"], ["M", "Γ", "K"])
        # A removed path takes its names along: the next line is plain.
        viewer.remove_drawn("line")
        self.assertEqual((viewer.path_names, viewer.panel.edit_names.text()), ([], ""))
        viewer.draw_line("z", (KX[1], KY[2]), (KX[9], KY[2]))
        self.assertEqual(viewer._path_labels, [])
        self.assertNotIn("point_names", viewer.profile_data("line")["geometry"])
        self.assertFalse(viewer.panel.plane_plot.getAxis("bottom")._tickLevels)
        # So does a line dragged over a named path.
        viewer.draw_path("z", points)
        viewer.panel.edit_names.setText("M Γ K")
        viewer.draw_line("z", (KX[1], KY[2]), (KX[9], KY[2]))
        self.assertEqual((viewer.path_names, viewer._path_labels), ([], []))

    def test_names_stay_with_their_points_on_a_path_of_metres(self) -> None:
        # Beside energies of hundreds of eV: the points 0.5 µm apart were one.
        viewer = self.view(ImageStack.from_xarray(xr.DataArray(
            np.ones((3, 5, 11)), dims=("z", "y", "x"),
            coords={"z": np.arange(3.0), "y": 700.0 + np.arange(5.0), "x": 1e-6 * np.arange(11.0)},
        )))
        self.place(viewer)
        viewer.draw_path("z", [(0.0, 700.0), (1e-6, 700.0), (2e-6, 700.0)])
        viewer.panel.edit_names.setText("G K M")
        roi = viewer.line_roi
        roi.segmentClicked(roi.segments[0], pos=roi.segments[0].mapFromParent(QPointF(5e-7, 700.0)))
        self.assertEqual(viewer.panel.edit_names.text().split(), ["G", "?", "K", "M"])

    def test_names_stay_with_their_points_on_a_path_of_times(self) -> None:
        # Seconds since 1970: points 0.1 s apart were one to nine digits.
        x = 1.7e9 + 0.025 * np.arange(31)
        viewer = self.view(ImageStack.from_xarray(xr.DataArray(
            np.ones((3, 5, 31)), dims=("z", "y", "x"), coords={"z": np.arange(3.0), "y": np.arange(5.0), "x": x},
        )))
        self.place(viewer)
        viewer.draw_path("z", [(x[3], 2.0), (x[17], 2.0), (x[27], 2.0)])
        viewer.panel.edit_names.setText("A B C")
        roi = viewer.line_roi
        for segment, place, names in ((0, x[10], "A ? B C"), (2, x[20], "A ? B ? C")):
            roi.segmentClicked(roi.segments[segment], pos=roi.segments[segment].mapFromParent(QPointF(place, 2.0)))
            self.assertEqual(viewer.profile_data("line")["geometry"]["point_names"], names.split())
        roi.removeHandle(roi.getHandles()[1])
        self.assertEqual(viewer.path_names, ["A", "B", "?", "C"])

    def test_two_points_of_a_path_at_one_place(self) -> None:
        # The names of all three stood beside the places of two: A and B.
        viewer = self.view(band_map())
        self.place(viewer)
        viewer.draw_path("z", [(KX[2], KY[1]), (KX[6], KY[1]), (KX[10], KY[1])])
        viewer.panel.edit_names.setText("A B C")
        viewer.line_roi.movePoint(viewer.line_roi.getHandles()[1], QPointF(KX[2], KY[1]))
        ticks = viewer.panel.plane_plot.getAxis("bottom")._tickLevels[0]
        self.assertEqual([name for _value, name in ticks], ["A", "C"])
        for key in ("line", "plane"):
            geometry = viewer.profile_data(key)["geometry"]
            self.assertEqual(geometry["point_names"], ["A", "C"])
            np.testing.assert_allclose(geometry["points"], [(KX[2], KY[1]), (KX[10], KY[1])])
            self.assertEqual(len(geometry["point_positions"]), 2)
        self.assertEqual([label.toPlainText() for label in viewer._path_labels], ["A", "B", "C"])

    def test_saved_curves_keep_the_unit_of_the_signal(self) -> None:
        for unit in ("pA", ""):
            viewer = self.view(band_map(units=unit) if unit else band_map())
            self.place(viewer)
            viewer.draw_path("z", [(KX[1], KY[1]), (KX[5], KY[1]), (KX[8], KY[4])])
            viewer.draw_area("z", (KX[1], KY[1]), (KX[4] - KX[1], KY[3] - KY[1]))
            for key in ("line", "plane", "area", "cross:z"):
                before = {item.item_id for item in self.window.experiment.items()}
                viewer.save_profile(key)
                (saved,) = [item for item in self.window.experiment.items() if item.item_id not in before]
                attrs = saved.profile.attrs if saved.profile is not None else saved.stack.data_array.attrs
                self.assertEqual(attrs.get("units", ""), unit, key)

    def test_points_left_and_clicked_twice(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        view = viewer.views["z"]
        # Draw path left by its button: its points are not part of the next.
        viewer.btn_path.click()
        for point in ((KX[1], KY[1]), (KX[3], KY[1]), (KX[3], KY[3])):
            view.path_clicked.emit(view, QPointF(*point), False)
        viewer.btn_path.click()
        viewer.btn_path.click()
        for point in ((KX[6], KY[5]), (KX[9], KY[7])):
            view.path_clicked.emit(view, QPointF(*point), False)
        QTest.keyClick(view.graphics, Qt.Key.Key_Return)
        np.testing.assert_allclose(viewer.line_points(), [(KX[6], KY[5]), (KX[9], KY[7])])
        # Two clicks at one place are one point: no path without length
        # (Save failed on it), no point too many at the end.
        viewer.remove_drawn("line")
        viewer.btn_path.setChecked(True)
        view.path_clicked.emit(view, QPointF(KX[4], KY[4]), False)
        view.path_clicked.emit(view, QPointF(KX[4], KY[4]), False)
        self.assertIsNone(viewer.line_roi)
        self.assertNotIn("line", [key for key, _text in viewer.profile_entries()])
        view.path_clicked.emit(view, QPointF(KX[8], KY[4]), False)
        view.path_clicked.emit(view, QPointF(KX[8], KY[4]), False)
        QTest.keyClick(view.graphics, Qt.Key.Key_Return)
        np.testing.assert_allclose(viewer.line_points(), [(KX[4], KY[4]), (KX[8], KY[4])])
        self.assertIn("line", [key for key, _text in viewer.profile_entries()])

    def test_points_in_one_screen_row_of_axes_in_other_units(self) -> None:
        # One place is a screen pixel across and up, each in its own units:
        # with metres across and eV up the second click was thrown away.
        data = np.random.default_rng(1).normal(size=(7, 9, 12))
        stack = ImageStack(data, name="tiny").with_linear_axis_ranges(x_range=(0.0, 11e-6), y_range=(0.0, 8e-6))
        viewer = self.view(stack)
        view = viewer.views["y"]  # layers against x
        across, up = viewer._click_reach(view)
        self.assertLess(across, 1e-6)
        self.assertGreater(up, 1e-3)
        viewer.btn_path.click()
        view.path_clicked.emit(view, QPointF(2e-6, 3.0), False)
        view.path_clicked.emit(view, QPointF(9e-6, 3.0), False)
        view.path_clicked.emit(view, QPointF(9e-6, 3.0), False)  # the same place: one point
        QTest.keyClick(view.graphics, Qt.Key.Key_Return)
        np.testing.assert_allclose(viewer.line_points(), [(2e-6, 3.0), (9e-6, 3.0)])

    def test_a_click_the_path_took_leaves_the_cuts(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        view = viewer.views["z"]
        moved, menus = [], []
        view.clicked.connect(lambda *args: moved.append(args))
        view.menu_wanted.disconnect()  # the menu itself would wait for a choice
        view.menu_wanted.connect(lambda *args: menus.append(args))

        class Click:
            def __init__(self, button, accepted):
                self._button, self._accepted = button, accepted
            def button(self): return self._button
            def isAccepted(self): return self._accepted
            def accept(self): self._accepted = True
            def double(self): return False
            def scenePos(self): return view.box.sceneBoundingRect().center()
            def screenPos(self): return QPointF(10.0, 10.0)

        for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            view._mouse_clicked(Click(button, True))
        self.assertEqual((moved, menus), ([], []))
        for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            view._mouse_clicked(Click(button, False))
        self.assertEqual((len(moved), len(menus)), (1, 1))

    def test_under_the_mouse_reads_what_the_picture_shows(self) -> None:
        stack = band_map()
        viewer = self.view(stack)
        self.place(viewer)
        viewer.spin_average.setValue(3)
        view = viewer.views["z"]
        layer = viewer.indices["z"]
        viewer._view_hovered(view, QPointF(KX[5], KY[4]))
        mean = float(np.asarray(stack.data)[layer - 1 : layer + 2, 4, 5].mean())
        self.assertAlmostEqual(float(view.values[4, 5]), mean)
        self.assertTrue(viewer.readout.text().endswith(f"value {compact_number(mean, 6)}"), viewer.readout.text())

    def test_a_level_line_runs_along_its_axis(self) -> None:
        viewer = self.view(band_map())
        self.place(viewer)
        viewer.btn_profiles.click()
        viewer.draw_line("y", (KX[1], ENERGY[5]), (KX[10], ENERGY[5]))  # in Energy–kx
        positions, profile = viewer.panel.line.curve.getData()
        np.testing.assert_allclose(positions[[0, -1]], (KX[1], KX[10]))
        np.testing.assert_allclose(profile, law(positions, KY[4], ENERGY[5]))
        self.assertEqual(viewer.panel.line.plot.getAxis("bottom").labelText, "kx (1/Å)")
        # Slanted across kx and energy: a length in pixels.
        viewer.draw_line("y", (KX[1], ENERGY[1]), (KX[4], ENERGY[5]))
        self.assertEqual(viewer.panel.line.plot.getAxis("bottom").labelText, "distance (px)")
        self.assertAlmostEqual(viewer.panel.line.curve.getData()[0][-1], 5.0)

    def test_an_area_and_its_mean(self) -> None:
        values = np.random.default_rng(8).normal(size=(ENERGY.size, KY.size, KX.size))
        values[2, 3, 4] = np.nan
        da = band_map().data_array.copy(data=values)
        viewer = self.view(ImageStack.from_xarray(da, name="noise"))
        self.place(viewer)
        viewer.btn_area.click()
        self.assertEqual(viewer.panel.mode(), "area")
        step_x, step_y = KX[1] - KX[0], KY[1] - KY[0]
        viewer.draw_area("z", (KX[3] - 0.3 * step_x, KY[2] - 0.3 * step_y), (3.6 * step_x, 2.6 * step_y))
        x, curve = viewer.panel.area.curve.getData()
        np.testing.assert_allclose(x, ENERGY)
        np.testing.assert_allclose(curve, np.nanmean(values[:, 2:5, 3:7], axis=(1, 2)))
        self.assertAlmostEqual(viewer.panel.area.mark.value(), ENERGY[3])
        # Moved: the curve follows.
        viewer.area_roi.setPos(QPointF(KX[0] - 0.3 * step_x, KY[0] - 0.3 * step_y))
        np.testing.assert_allclose(viewer.panel.area.curve.getData()[1], np.nanmean(values[:, 0:3, 0:4], axis=(1, 2)))
        before = {item.item_id for item in self.window.experiment.items()}
        viewer.save_profile("area")
        saved = [i for i in self.window.experiment.items() if i.item_id not in before]
        self.assertEqual([i.name for i in saved], ["noise_zarea"])
        np.testing.assert_allclose(saved[0].profile.values, np.nanmean(values[:, 0:3, 0:4], axis=(1, 2)))
        self.assertEqual(saved[0].kind, "z profile")

    def test_profiles_never_widen_the_window_and_read_with_cmd_i(self) -> None:
        viewer = self.view(band_map())
        viewer.resize(760, 480)
        QTest.qWait(50)
        viewer.btn_profiles.click()
        viewer.views["x"].btn_profile.click()
        viewer.draw_line("z", (KX[2], KY[1]), (KX[9], KY[6]))
        cursors = viewer.make_info_cursor()
        cursors.show()
        QTest.qWait(150)
        self.assertEqual((viewer.width(), viewer.height()), (760, 480))
        self.assertEqual(len(cursors.cursors), 3 + 5)
        self.place(viewer)
        viewer.panel.set_mode("crossing")
        viewer._show_profiles()
        read = cursors.cursors["graph0"].values()  # along the energy
        self.assertAlmostEqual(read["y"], law(KX[5], KY[4], read["x"]))

    def test_the_plane_on_an_uneven_axis_and_after_new_axes(self) -> None:
        energies = np.array([42.0, 42.1, 42.2, 42.3, 43.0, 44.5, 46.0])
        viewer = self.view(band_map(z=energies))
        viewer.draw_line("z", (KX[2], KY[1]), (KX[9], KY[6]))
        image, plot = viewer.panel.plane_image, viewer.panel.plane_plot
        painted = image._grid  # the rows painted, evenly, for the uneven energies
        self.assertIsNotNone(painted)
        rect = image.mapRectToParent(image.boundingRect())
        for index in (3, 4, 5):  # each energy lies in the rows of its own slice
            fraction = (energies[index] - rect.top()) / rect.height()
            row = int(fraction * painted[0].shape[0])
            self.assertEqual(int(np.ravel(painted[0])[row]), index)
        # ⌘C copies the three views, and no status bar comes to stay.
        from pyathina.figure_clipboard import copy_window_figure

        heights = [view.height() for view in viewer.views.values()]
        self.assertTrue(copy_window_figure(viewer, preferred=viewer.views["x"].graphics))
        QTest.qWait(50)
        self.assertEqual(QApplication.clipboard().image().width(), viewer.rendered().width())
        self.assertEqual([view.height() for view in viewer.views.values()], heights)
        self.assertIn("Copied the three views", viewer.readout.text())
        # New axes (Change Scaling): the line was drawn on the old ones.
        item = self.window.experiment.get(self.item_id)
        item.stack = band_map(x=KX * 100.0, z=energies)
        viewer.refresh_source()
        self.assertIsNone(viewer.line_roi)
        self.assertNotIn("Line Profile", [text for _key, text in viewer.profile_entries()])
        # Killed in the console: the viewer goes with its data.
        self.window.experiment.remove(self.item_id)
        self.window._on_script_dataset_changed(item)
        QTest.qWait(50)
        self.assertNotIn(self.item_id, self.window.slice_viewer_windows)

    def test_curves_follow_the_appearance(self) -> None:
        from pyathina import theme

        viewer = self.view(band_map())
        viewer.btn_profiles.click()
        viewer.views["y"].btn_profile.click()
        self.addCleanup(theme.apply_appearance, "light")
        theme.apply_appearance("dark")
        dark = theme.tokens().plot_fg
        for curve in (viewer.panel.crossing["z"].curve, viewer.views["y"].top_curve):
            self.assertEqual(pg.mkPen(curve.opts["pen"]).color().name().lower(), dark.lower())

    def test_keys_menu_copy_and_export_of_the_viewer(self) -> None:
        viewer = self.view(band_map())
        # Esc leaves drawing; ⌫ removes what the page shows, then the rest.
        viewer.btn_line.click()
        QTest.keyClick(viewer.views["z"].graphics, Qt.Key.Key_Escape)
        self.assertFalse(viewer.btn_line.isChecked())
        self.assertIsNone(viewer.views["z"].drawing)
        viewer.draw_area("z", (KX[2], KY[1]), (KX[5] - KX[2], KY[3] - KY[1]))
        viewer.draw_line("z", (KX[2], KY[1]), (KX[9], KY[6]))  # the Line page shows
        QTest.keyClick(viewer.views["z"].graphics, Qt.Key.Key_Backspace)
        self.assertIsNone(viewer.line_roi)
        self.assertIsNotNone(viewer.area_roi)
        QTest.keyClick(viewer, Qt.Key.Key_Delete)
        self.assertIsNone(viewer.area_roi)
        # Titles are short, their whole text is the tooltip.
        viewer.panel.set_mode("crossing")
        viewer._show_profiles()
        graph = viewer.panel.crossing["z"].graph
        self.assertIn("Along Energy at kx", graph.toolTip())
        self.assertNotIn("1/Å", viewer.panel.crossing["z"].plot.titleLabel.text)
        # Copy and ⇧⌘E take the column with the views while it shows.
        views_only = viewer.rendered(profiles=False)
        with_column = viewer.rendered()
        self.assertGreater(with_column.width(), views_only.width())
        viewer.copy_views()
        self.assertEqual(QApplication.clipboard().image().width(), with_column.width())
        self.assertIn("and the profiles", viewer.readout.text())
        target = Path(tempfile.mkdtemp()) / "slices.png"
        with patch("pyathina.slice_viewer.QFileDialog.getSaveFileName", return_value=(str(target), "")):
            with patch.object(self.window, "_front_window", return_value=viewer):
                self.assertTrue(self.window._can_export_graphics())
                self.assertTrue(self.window.export_graphics())
        self.assertTrue(target.is_file())
        self.assertIn("slices.png", viewer.readout.text())
        # The type chosen, for a name without an ending; a dot in the name is
        # no ending, and one typed wins over the type.
        for typed, chosen, name, first in (
            ("pic", "TIFF (*.tif *.tiff)", "pic.tif", (b"II*\0", b"MM\0*")),
            ("pic", "JPEG (*.jpg *.jpeg)", "pic.jpg", (b"\xff\xd8",)),
            ("my.scan", "PNG (*.png)", "my.scan.png", (b"\x89PNG",)),
            ("two.TIFF", "PNG (*.png)", "two.TIFF", (b"II*\0", b"MM\0*")),
        ):
            with self.subTest(typed=typed, chosen=chosen), patch(
                "pyathina.slice_viewer.QFileDialog.getSaveFileName",
                return_value=(str(target.parent / typed), chosen),
            ), patch("pyathina.slice_viewer.QMessageBox.critical"), patch(
                "pyathina.export_dialogs.ask_replace_file", return_value=False
            ):
                self.assertTrue(viewer.export_graphics())
                self.assertTrue((target.parent / name).read_bytes().startswith(first))
        # One view alone, from its right-click menu's command.
        viewer.copy_view(viewer.views["x"])
        self.assertLess(QApplication.clipboard().image().width(), views_only.width())

    def test_a_new_viewer_looks_as_the_last_one_was_left(self) -> None:
        viewer = self.view(band_map())
        viewer.btn_profiles.click()
        viewer.btn_hist.click()
        viewer.spin_average.setValue(4)
        viewer.spin_line_width.setValue(5)
        viewer.resize(720, 500)  # the test screen is 800 wide
        viewer.close()
        QTest.qWait(50)
        again = self.view(band_map(name="other"))
        self.assertTrue(again.panel.isVisible())
        self.assertTrue(again.btn_hist.isChecked())
        self.assertEqual((again.width(), again.height()), (720, 500))
        # What changes the numbers starts afresh.
        self.assertEqual((again.spin_average.value(), again.spin_line_width.value()), (1, 1))

    def test_it_follows_its_dataset(self) -> None:
        viewer = self.view(band_map())
        viewer.set_index("x", 10)
        item = self.window.experiment.get(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        smaller = ImageStack.from_xarray(item.stack.data_array.isel(x=slice(0, 6)) * 2.0, name=item.name)
        self.window._replace_active_processed_stack(item, display, smaller)
        self.assertEqual(viewer.indices["x"], 5)
        np.testing.assert_array_equal(viewer.views["x"].values, smaller.data[:, :, 5])
        # A new name keeps the zoom: it showed every axis whole again.
        zoom = sorted(float(value) for value in smaller.x_coords[[1, 3]])
        viewer.views["z"].box.setXRange(*zoom, padding=0)
        self.window.experiment.rename_item(self.item_id, "renamed")
        self.window._refresh_browser()
        self.assertEqual(viewer.windowTitle(), "Slice viewer — renamed")
        np.testing.assert_allclose(viewer.views["z"].box.viewRange()[0], zoom)
        self.assertIn(viewer, self.window._tool_windows_for_item(self.item_id))
        self.window._close_tool_windows_for_item(self.item_id)
        self.assertEqual(self.window.slice_viewer_windows, {})

    def test_chunks_of_4d_data(self) -> None:
        data = np.random.default_rng(0).normal(size=(3, 4, 5, 6))
        viewer = self.view(ImageStack(data, name="hyper"))
        np.testing.assert_array_equal(viewer.views["z"].values, data[0, 2])
        viewer.set_index("z", 3)
        self.window.set_item_chunk(self.item_id, 2)
        np.testing.assert_array_equal(viewer.views["z"].values, data[2, 3])
        shown = viewer.stack
        viewer.refresh_source()
        self.assertIs(viewer.stack, shown)
        # A profile saved from it says which chunk it is of.
        viewer.btn_profiles.click()
        before = {item.item_id for item in self.window.experiment.items()}
        viewer.save_profile("cross:z")
        (saved,) = [i for i in self.window.experiment.items() if i.item_id not in before]
        parameters = get_analysis_metadata(saved)["parameters"]
        self.assertEqual((parameters["chunk"], parameters["chunk_value"]), (2, 2.0))

    def test_complex_data_show_their_magnitude(self) -> None:
        stack = ImageStack.from_xarray(band_map().data_array * 1j, name="wave")
        viewer = self.view(stack)
        np.testing.assert_allclose(viewer.views["y"].values, np.abs(stack.data[:, 4]))
        self.assertIn("|value|", viewer.readout.text())
        # Averaged: under the mouse the picture's |mean|, not one voxel's
        # magnitude. Phases turn by 90° a layer: |(−i + 1 + i) / 3| = 1/3.
        turning = np.exp(0.5j * np.pi * (np.arange(7.0) - 3.0))[:, None, None] * np.ones((7, 6, 8))
        viewer = self.view(ImageStack(turning, name="turning"), layer=3)
        viewer.spin_average.setValue(3)
        viewer._view_hovered(viewer.views["z"], QPointF(4.0, 2.0))
        self.assertTrue(viewer.readout.text().endswith("|value| 0.333333"), viewer.readout.text())

    def test_the_menu_entry(self) -> None:
        def entry():
            view = self.window.subject_menus["Graph"]
            view.aboutToShow.emit()
            return next(a for a in view.actions() if a.text() == "Slice Viewer")

        self.assertFalse(entry().isEnabled())
        one = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4)), name="one"))
        self.window.display_experiment_item(one)
        self.window._set_active_window(one, self.window.stack_display_windows[one])
        self.assertFalse(entry().isEnabled())
        with patch.object(QMessageBox, "information") as told:
            self.window.open_slice_viewer()
        told.assert_called_once()
        viewer = self.view(band_map())
        self.assertTrue(entry().isEnabled())
        entry().trigger()
        self.assertEqual(list(self.window.slice_viewer_windows.values()), [viewer])  # one for each dataset

    def select(self, *item_ids) -> None:
        self.window._refresh_browser(select_id=item_ids[0])
        if len(item_ids) > 1:
            patcher = patch.object(self.window.workspace, "selected_item_ids", return_value=list(item_ids))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_from_the_selection_without_an_image_window(self) -> None:
        # "This is the preferred launch method" (the user, 2026-12-16).
        stack_id = self.window.add_stack_to_experiment(band_map())
        one = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4)), name="one"))
        self.select(one)
        self.assertFalse(self.window.can_view_slices())
        self.select(stack_id)
        self.assertTrue(self.window.can_view_slices())
        self.window.run_command("slice_viewer")
        self.assertEqual(self.window.stack_display_windows, {})
        viewer = self.window.slice_viewer_windows[stack_id]
        self.assertEqual(viewer.indices, {"x": 6, "y": 4, "z": 3})  # the middle of every axis
        np.testing.assert_array_equal(viewer.views["y"].values, viewer.stack.data[:, 4])

    def test_the_selection_or_the_image_in_front(self) -> None:
        ids = [self.window.add_stack_to_experiment(band_map(name=name)) for name in ("shown", "chosen")]
        display = self.window.display_experiment_item(ids[0])
        self.window._set_active_window(ids[0], display)
        self.select(ids[1])
        for front, wanted in ((self.window, ids[1]), (None, ids[1]), (display, ids[0])):
            with self.subTest(front=front), patch.object(self.window, "_front_window", return_value=front):
                self.assertEqual([item.item_id for item in self.window._slice_viewer_items()], [wanted])
        # Nothing selected: the active image. A single image selected: nothing.
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[]):
            self.assertEqual([item.item_id for item in self.window._slice_viewer_items()], [ids[0]])

    def test_the_right_click_menu(self) -> None:
        ids = [self.window.add_stack_to_experiment(band_map(name=name)) for name in ("a", "b")]
        one = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4)), name="one"))
        self.select(*ids, one)
        self.window.workspace._emit_slice_viewer_selected()
        self.assertEqual(set(self.window.slice_viewer_windows), set(ids))  # one window each

    def test_the_entry_of_the_right_click_menu(self) -> None:
        stack_id = self.window.add_stack_to_experiment(band_map())
        one = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4)), name="one"))
        browser = self.window.workspace
        seen = []

        def choose(menu, *_args, **_kwargs) -> None:
            entry = next(action for action in menu.actions() if action.text() == "Slice viewer")
            seen.append(entry.isEnabled())
            entry.trigger()

        self.window.show()
        for item_id in (one, stack_id):
            self.select(item_id)
            self.app.processEvents()
            place = browser.data_tree.visualItemRect(browser._browser_items[item_id]).center()
            with patch("pyathina.workspace.QMenu.exec", new=choose):
                browser._show_data_context_menu(place)
        self.assertEqual(seen, [False, True])
        self.assertEqual(list(self.window.slice_viewer_windows), [stack_id])

    def test_copy_and_the_open_experiment(self) -> None:
        viewer = self.view(band_map())
        viewer.btn_copy.click()
        image = QApplication.clipboard().image()
        self.assertGreater(image.width(), 2 * viewer.width() - 100)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "slices.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        self.assertEqual(self.window.slice_viewer_windows, {})


if __name__ == "__main__":
    unittest.main()
