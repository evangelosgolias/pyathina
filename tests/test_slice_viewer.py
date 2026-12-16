"""View > Slice Viewer: a stack in three linked cuts (the user, 2026-12-16)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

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

    def test_texts(self) -> None:
        self.assertEqual(coordinate_text(KY, 4, "1/Å"), "0.1 1/Å")
        self.assertEqual(coordinate_text(np.arange(5.0), 3), "3")
        self.assertEqual(coordinate_text(np.array([0.0, 1.5e-9]), 1, "m"), "1.5e-9 m")
        for text, value in (("44.2 eV", 44.2), ("−0.4 1/Å", -0.4), ("1e3", 1000.0), ("eV", None), ("", None), ("nan", None)):
            self.assertEqual(number_in(text), value)


class SliceViewerTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("slice_viewer",)

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(app_settings().remove, Y_UP_KEY)
        app_settings().remove(Y_UP_KEY)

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
        for text, index in (("43.4", 2), ("99 eV", 6), ("nonsense", 6)):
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
        for text in (bar._lines[-2], bar._lines[-1]):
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

    def test_it_follows_its_dataset(self) -> None:
        viewer = self.view(band_map())
        viewer.set_index("x", 10)
        item = self.window.experiment.get(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        smaller = ImageStack.from_xarray(item.stack.data_array.isel(x=slice(0, 6)) * 2.0, name=item.name)
        self.window._replace_active_processed_stack(item, display, smaller)
        self.assertEqual(viewer.indices["x"], 5)
        np.testing.assert_array_equal(viewer.views["x"].values, smaller.data[:, :, 5])
        self.window.experiment.rename_item(self.item_id, "renamed")
        self.window._refresh_browser()
        self.assertEqual(viewer.windowTitle(), "Slice viewer — renamed")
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

    def test_complex_data_show_their_magnitude(self) -> None:
        stack = ImageStack.from_xarray(band_map().data_array * 1j, name="wave")
        viewer = self.view(stack)
        np.testing.assert_allclose(viewer.views["y"].values, np.abs(stack.data[:, 4]))
        self.assertIn("|value|", viewer.readout.text())

    def test_the_menu_entry(self) -> None:
        def entry():
            view = self.window.subject_menus["View"]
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
