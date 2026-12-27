"""What the review of the image window and panel fixes found (eleventh hunt,
review D): expectations worked out by hand."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QMenu

from pyathina import app_scaling
from pyathina.info_cursor import info_cursor_for
from pyathina.models import ImageStack, _coord_edges, nearest_pixel, pixel_places
from tests.main_window_case import MainWindowTestCase
from tests.test_hunt_eleventh_ec import ImageWindowCase, image_stack


class KeptAreaTests(ImageWindowCase):
    def test_an_area_kept_by_1_51_0_with_a_negative_size_covers_what_it_did(self) -> None:
        """Use ROI on an axis that falls had a negative height, which the
        experiment kept with the Z-profile measured on it."""
        display = self.open(
            image_stack(np.zeros((1, 40, 40)), np.arange(40) * 0.1, np.arange(39, -1, -1) * 0.1)
        )
        viewer = display.viewer
        for kind in ("rectangle", "ellipse"):
            viewer.set_selection_geometry({"type": kind, "bounds": [0.95, 2.95, 2.0, -2.0]})
            np.testing.assert_allclose(
                viewer.selection_geometry()["bounds"], [0.95, 0.95, 2.0, 2.0], atol=1e-9
            )
        viewer.set_selection_geometry({"type": "rectangle", "bounds": [2.95, 2.95, -2.0, -2.0]})
        rows, columns = np.nonzero(viewer.selection_mask())  # 1.0 to 2.9 µm of each axis
        self.assertEqual((rows.min(), rows.max(), columns.min(), columns.max()), (10, 29, 10, 29))


class RectangleBesideAnAreaTests(ImageWindowCase):
    """Use ROI puts its rectangle beside the area that was drawn."""

    AREAS = (
        {"type": "circle", "bounds": [1.0, 1.0, 6.0, 6.0]},
        {"type": "polygon", "points": [[1.0, 1.0], [7.0, 1.0], [7.0, 7.0]]},
        {"type": "point", "point": [3.0, 3.0]},
    )

    def open_with(self, area: dict):
        """10, 20 where the area is, 100, 200 in the rectangle, 9.5 to 29.5."""
        values = np.zeros((2, 40, 40))
        values[:, :8, :8] = np.array([10.0, 20.0])[:, None, None]
        values[:, 10:30, 10:30] = np.array([100.0, 200.0])[:, None, None]
        display = self.open(image_stack(values, np.arange(40.0), np.arange(40.0)))
        display.viewer.set_selection_geometry(area)
        self.window.processing.chk_alignment_roi.setChecked(True)
        self.window.plot_z_profile()
        np.testing.assert_allclose(self.window.z_profile_window._y, [10.0, 20.0])
        return display

    def test_the_drawn_area_stays_when_the_rectangles_menu_is_closed_without_a_choice(self) -> None:
        """A click to bring the window to the front took the circle away, and
        the open Z-profile went to the rectangle."""
        for area in self.AREAS:
            display = self.open_with(area)
            pixels = display.viewer.selection_mask()
            with patch.object(QMenu, "exec", lambda _menu, *_args: None):
                self.click(display, 20.0, 20.0)
            np.testing.assert_array_equal(display.viewer.selection_mask(), pixels)
            np.testing.assert_allclose(self.window.z_profile_window._y, [10.0, 20.0])
            self.assertTrue(display.viewer.has_roi())
            self.assertTrue(self.window.processing.chk_alignment_roi.isChecked())

    def test_an_entry_of_the_rectangles_menu_is_about_the_rectangle(self) -> None:
        def choose(name):
            return lambda menu, *_args: next(a for a in menu.actions() if a.text() == name).trigger()

        for area in self.AREAS:
            display = self.open_with(area)
            with patch.object(QMenu, "exec", choose("Z-profile")):
                self.click(display, 20.0, 20.0)
            np.testing.assert_allclose(self.window.z_profile_window._y, [100.0, 200.0])
            self.assertEqual(display.viewer.selection_geometry()["bounds"], [9.5, 9.5, 20.0, 20.0])
            self.assertEqual(display.viewer.selection_mask().sum(), 20 * 20)
            with patch.object(QMenu, "exec", choose("Remove ROI")):
                self.click(display, 20.0, 20.0)
            self.assertFalse(display.viewer.has_area_selection())
            self.assertFalse(self.window.processing.chk_alignment_roi.isChecked())


class EnergiesMeasuredTwiceTests(ImageWindowCase):
    """Circular plus and minus at 706, 708 and 720 eV: each pair shares the
    room of its energy, 705 to 707, 707 to 714 and 714 to 726 eV, and meets
    at the energy itself. What a place says is the row drawn there."""

    ENERGIES = np.repeat([706.0, 708.0, 720.0], 2)
    MIDDLES = [705.5, 706.5, 707.5, 711.0, 717.0, 723.0]

    def test_two_rows_meet_at_their_energy_and_more_share_the_room_round_it(self) -> None:
        for energies, borders in (
            (self.ENERGIES, [705, 706, 707, 708, 714, 720, 726]),
            (self.ENERGIES[::-1], [726, 720, 714, 708, 707, 706, 705]),
            # 3 at 706, whose room is 705 to 707; 4 at 708, whose room
            # reaches 1 below it and 3 above: half of that 1 on each side for
            # the two in between.
            ([706] * 3 + [708] * 4 + [714], [705, 705 + 2 / 3, 706 + 1 / 3, 707, 707.5, 708, 708.5, 711, 717]),
            ([706] * 4, [705.5, 705.75, 706, 706.25, 706.5]),
        ):
            np.testing.assert_allclose(_coord_edges(np.array(energies, dtype=float)), borders)

    def test_a_line_and_a_region_take_the_rows_drawn_under_them(self) -> None:
        """The line profile goes by energy: the first of two up to theirs,
        the second from there. The picture had them share their room half and
        half: a line on circular plus at 708.75 eV gave circular minus."""
        rows = np.repeat(np.arange(6.0)[:, None], 12, axis=1)
        display = self.open(image_stack(rows[None], np.arange(12.0), self.ENERGIES, units=("µm", "eV")))
        viewer = display.viewer
        for row, energy in enumerate(self.MIDDLES):
            viewer._set_line_roi_points(QPointF(1.0, energy), QPointF(10.0, energy))
            viewer.set_line_profile_defined()
            self.window.plot_line_profile()
            drawn = np.mean(self.window.line_profile_window._y)
            self.assertLess(abs(drawn - row), 0.3, energy)  # interpolated between the rows
        # 705.9 to 708.1 eV: the four layers of 706 and 708 eV.
        viewer.set_selection_geometry({"type": "rectangle", "bounds": [1.0, 705.9, 5.0, 2.2]})
        taken = np.unique(np.nonzero(viewer.selection_mask())[0])
        self.assertEqual(taken.tolist(), [0, 1, 2, 3])

    def test_a_place_is_read_on_the_row_drawn_there(self) -> None:
        rows = np.repeat(np.arange(6.0)[:, None], 4, axis=1)
        for turned in (False, True):  # energies that fall
            energies, middles = self.ENERGIES, self.MIDDLES
            if turned:
                energies, middles = energies[::-1], middles[::-1]
            display = self.open(image_stack(rows[None], np.arange(4.0), energies, units=("µm", "eV")))
            viewer = display.viewer
            read = []
            viewer.signals.mouse_moved.connect(lambda _x, _y, value: read.append(value))
            cursor = info_cursor_for(display)
            cursor.show()
            self.app.processEvents()
            for row, energy in enumerate(middles):
                place = viewer.plot.vb.mapViewToScene(QPointF(1.0, energy))
                viewer._mouse_moved((place,))
                self.assertEqual(read[-1], row)
                cursor.target.setPos(1.0, energy)  # dragged there
                self.assertEqual((cursor.column, cursor.row), (1, row))
                self.assertAlmostEqual(cursor.target.pos().y(), energy)  # and stays
                for area in (
                    {"type": "point", "point": [1.0, energy]},
                    {"type": "ellipse", "bounds": [-4.0, energy - 0.2, 10.0, 0.4]},
                    {"type": "polygon", "points": [
                        [-0.4, energy - 0.2], [3.4, energy - 0.2], [3.4, energy + 0.2], [-0.4, energy + 0.2],
                    ]},
                ):
                    viewer.set_selection_geometry(area)
                    taken = np.unique(np.nonzero(viewer.selection_mask())[0])
                    self.assertEqual(taken.tolist(), [row], area["type"])

    def test_the_arrow_keys_take_cursor_a_through_every_row(self) -> None:
        rows = np.repeat(np.arange(6.0)[:, None], 4, axis=1)
        for energies in (self.ENERGIES, self.ENERGIES[::-1]):
            display = self.open(image_stack(rows[None], np.arange(4.0), energies, units=("µm", "eV")))
            cursor = info_cursor_for(display)
            cursor.show()
            cursor.step(down=-10)
            passed = [cursor.row]
            for _ in range(5):
                cursor.step(down=1)
                passed.append(cursor.row)
            self.assertIn(passed, ([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]))

    def test_the_slice_viewer_shows_the_layer_clicked(self) -> None:
        layers = np.broadcast_to(np.arange(6.0)[:, None, None], (6, 8, 9)).copy()
        stack = image_stack(layers, np.arange(9.0), np.arange(8.0))
        stack.data_array = stack.data_array.assign_coords({"z": ("z", self.ENERGIES, {"units": "eV"})})
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.open_slice_viewer([item_id])
        viewer = self.window._tool_windows_for_item(item_id)[-1]
        view = viewer.views["y"]  # x across, the layers up
        for layer, energy in enumerate(self.MIDDLES):
            viewer._view_hovered(view, QPointF(1.0, energy))
            self.assertIn(f"value {layer}", viewer.readout.text())
            viewer._view_clicked(view, QPointF(1.0, energy))
            self.assertEqual(viewer.indices["z"], layer)
            self.assertAlmostEqual(view.lines["z"].value(), energy)  # the line lies on it

    def test_the_line_of_a_plane_profile_lies_on_the_row_of_the_layer_shown(self) -> None:
        stack = image_stack(np.zeros((6, 8, 9)), np.arange(9.0), np.arange(8.0))
        stack.data_array = stack.data_array.assign_coords({"z": ("z", self.ENERGIES, {"units": "eV"})})
        display = self.open(stack)
        display.viewer._set_line_roi_points(QPointF(1.0, 4.0), QPointF(7.0, 4.0))
        display.viewer.set_line_profile_defined()
        self.window.plot_line_slice()
        for layer in (3, 0, 5):
            display.set_frame(layer)
            self.app.processEvents()
            line = self.window.line_slice_window.current_index_line
            self.assertAlmostEqual(line.value(), self.MIDDLES[layer])

    def test_other_axes_are_read_as_before(self) -> None:
        for coords in (np.arange(7.0), 0.1 * np.arange(6, -1, -1), np.array([0.0, 1.0, 5.0]), np.array([3.0])):
            np.testing.assert_array_equal(pixel_places(coords), coords)
            for value in (-1.0, 0.24, 0.26, 0.5, 2.9, 3.1, 99.0):
                self.assertEqual(nearest_pixel(coords, value), int(np.argmin(np.abs(coords - value))))
        self.assertEqual(nearest_pixel(np.array([1.0, np.nan, 3.0]), 2.9), 2)
        self.assertEqual(nearest_pixel(np.array([1.0, 2.0, 2.0]), np.nan), 0)
        # A field run up and down again: no room of its own at the turn.
        field = np.array([0.0, 1.0, 1.0, 0.0])
        self.assertEqual(nearest_pixel(field, 1.0), 1)
        np.testing.assert_array_equal(pixel_places(field), field)


class ScalingTests(ImageWindowCase):
    def scale(self, display, x_range, y_range, unit: str) -> None:
        """Data > Set Scaling… of the window's image: first and last x and y."""
        class Dialog:
            def __init__(self, *_args) -> None: ...

            def exec(self):
                return QDialog.DialogCode.Accepted

            def deleteLater(self) -> None: ...  # noqa: N802 (Qt API)

            def scaling(self):
                names = {axis: axis for axis in "xyz"}
                return {"x": x_range, "y": y_range, "z": None}, names, {"x": unit, "y": unit, "z": ""}

        with patch.object(app_scaling, "DatasetScalingDialog", Dialog):
            self.window.set_item_scaling(display.item_id)
        self.app.processEvents()

    def test_the_drift_anchor_stays_when_an_axis_is_only_turned_round(self) -> None:
        """0 to 63 px made 63 to 0 px: the same pixels, so the same anchor.
        Taken for rows that were turned round, it was given up."""
        for x_range, y_range, place in (
            (None, (63.0, 0.0), (30.0, 43.0)), ((63.0, 0.0), None, (33.0, 20.0)),
        ):
            values = np.zeros((2, 64, 64))
            values[0, 20, 30] = values[1, 23, 34] = 1.0
            display = self.open(image_stack(values, np.arange(64.0), np.arange(64.0), units=("px", "px")))
            self.window.set_manual_drift_enabled(True)
            display.viewer.set_crosshair_position(30.0, 20.0)
            self.window.set_manual_drift_anchor()
            self.scale(display, x_range, y_range, "px")
            anchor = self.window._manual_drift_states[display.item_id]["anchor_physical"]
            np.testing.assert_allclose(anchor, place)
            display.set_frame(1)
            stack = display.stack
            display.viewer.set_crosshair_position(float(stack.x_coords[34]), float(stack.y_coords[23]))
            self.window.drift_current_image_manually()
            moved = display.stack.data[1]
            self.assertEqual(np.unravel_index(np.nanargmax(moved), moved.shape), (20, 30))
            self.window.set_manual_drift_enabled(False)


class BrowserOrderTests(MainWindowTestCase):
    def test_a_range_after_a_command_given_with_shift_is_in_the_lists_order(self) -> None:
        """c, then a clicked and ⇧⌘M: after it, the rows of a ⇧-click began
        with c, and so did the next stack."""
        experiment, workspace = self.window.experiment, self.window.workspace
        tree = workspace.data_tree
        self.window.resize(500, 900)
        self.window.show()
        ids = {
            name: experiment.add_stack(ImageStack(np.ones((1, 4, 5)), name=name)).item_id
            for name in ("a", "a_stack", "b", "c", "d")
        }
        self.window._refresh_browser()
        self.app.processEvents()

        def click(name: str, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
            row = tree.visualItemRect(workspace._browser_items[ids[name]])
            QTest.mouseClick(
                tree.viewport(), Qt.MouseButton.LeftButton, modifiers, QPoint(row.left() + 10, row.center().y())
            )

        def names() -> list[str]:
            return [experiment.get(item_id).name for item_id in workspace.selected_item_ids()]

        click("c")
        click("a", Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(names(), ["c", "a"])
        QTest.keyPress(tree, Qt.Key.Key_Shift, Qt.KeyboardModifier.ShiftModifier)
        self.window._refresh_browser(select_id=ids["a_stack"])  # the command's result
        self.assertEqual(names(), ["a_stack"])
        click("d", Qt.KeyboardModifier.ShiftModifier)
        chosen = names()
        QTest.keyRelease(tree, Qt.Key.Key_Shift)
        self.assertEqual(chosen, ["a_stack", "b", "c", "d"])


if __name__ == "__main__":
    unittest.main()
