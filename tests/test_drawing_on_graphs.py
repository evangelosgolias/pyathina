"""The drawing tools on graphs of curves and on plane profiles, with the events
of a real mouse and keyboard, and where a drawing goes from there: an experiment,
a copy, an SVG file and the page of a figure."""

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
from PyQt6.QtCore import QByteArray, QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu
from pyqtgraph.exporters import SVGExporter

from pyathina.analysis import ANALYSIS_METADATA_KEY, get_analysis_metadata
from pyathina.drawing import DRAWING_METADATA_KEY, DrawingItem, _written
from pyathina.figure_clipboard import copy_window_figure, render_view
from pyathina.figure_files import write_page
from pyathina.graph_look import DEFAULTS_KEY
from tests import test_figure_window as figure_window_tests
from tests.main_window_case import MainWindowTestCase
from tests.test_figure_window import stack_of
from tests.settled import settle

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NO_KEYS = Qt.KeyboardModifier.NoModifier
COMMAND, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
GREEN = {"line_color": "#00c000", "line_width": 6.0}


def green(image: QImage) -> int:
    """How many pixels have the color of GREEN."""
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    pointer = image.constBits()
    pointer.setsize(image.sizeInBytes())
    pixels = np.frombuffer(pointer, np.uint8).reshape(image.height(), -1, 4).astype(int)
    return int(((pixels[..., 1] > 150) & (pixels[..., 0] < 60) & (pixels[..., 2] < 60)).sum())


class Hand:
    """A mouse on the plot of a graph; places are fractions of the plot, from
    its top left."""

    def __init__(self, look) -> None:
        self.look, self.view = look, look.plot.getViewWidget()
        self.viewport = self.view.viewport()

    def at(self, x: float, y: float) -> QPoint:
        area = self.look.plot.vb.sceneBoundingRect()
        return self.view.mapFromScene(QPointF(area.left() + x * area.width(), area.top() + y * area.height()))

    def data(self, place) -> list[float]:
        point = self.look.plot.vb.mapSceneToView(self.view.mapToScene(self.at(*place)))
        return [point.x(), point.y()]

    def move(self, target: QPoint) -> None:
        # pyqtgraph drops moves under 10 ms apart.
        QTest.mouseMove(self.viewport, target)
        settle(15)

    def drag(self, start, end) -> None:
        start, end = self.at(*start), self.at(*end)
        self.move(start - QPoint(5, 5))
        self.move(start)
        QTest.mousePress(self.viewport, LEFT, NO_KEYS, start)
        for step in range(1, 6):
            self.move(start + (end - start) * step / 5)
        QTest.mouseRelease(self.viewport, LEFT, NO_KEYS, end)

    def click(self, place, button=LEFT) -> None:
        target = self.at(*place) if isinstance(place, tuple) else place
        self.move(target - QPoint(4, 4))
        self.move(target)
        QTest.mouseClick(self.viewport, button, NO_KEYS, target)

    def double_click(self, place) -> None:
        target = self.at(*place) if isinstance(place, tuple) else place
        self.click(target)
        QTest.mouseDClick(self.viewport, LEFT, NO_KEYS, target)
        QTest.mouseRelease(self.viewport, LEFT, NO_KEYS, target)
        settle(20)

    def key(self, key, modifiers=NO_KEYS) -> None:
        self.view.setFocus()
        QTest.keyClick(self.view, key, modifiers)


class GraphsCase(MainWindowTestCase):
    """An image of made-up numbers and every graph made of it."""

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        up = patch.object(QApplication, "mouseButtons", return_value=Qt.MouseButton.NoButton)
        up.start()
        self.addCleanup(up.stop)
        data = np.arange(5.0)[:, None, None] * np.ones((5, 30, 40)) + np.arange(40.0)
        self.image = self.show_image(data, "Fe")
        self.item_id = self.image.item_id

    def show_image(self, data, name: str):
        item_id = self.window.add_stack_to_experiment(stack_of(data, name=name, step=1.0))
        display = self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, display)
        return display

    def line_on(self, display) -> None:
        display.viewer._set_line_roi_points(QPointF(3.0, 15.0), QPointF(33.0, 15.0))
        display.viewer.set_line_profile_defined(True)

    def area_on(self, display) -> None:
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (4.0, 4.0, 9.0, 9.0)})

    def line(self):
        self.line_on(self.image)
        self.window.plot_line_profile(source_display=self.image)
        return self.window.line_profile_window

    def plane(self):
        self.line_on(self.image)
        self.window.plot_line_slice(source_display=self.image)
        return self.window.line_slice_window

    def z(self):
        self.area_on(self.image)
        self.window.plot_z_profile(source_display=self.image)
        return self.window.z_profile_window

    def t(self):
        display = self.show_image(np.random.default_rng(1).random((3, 4, 20, 20)), "Co")
        self.area_on(display)
        self.window.plot_t_profile(source_display=display)
        return self.window.t_profile_window

    def xps(self):
        self.line_on(self.image)
        self.window.launch_xps_profile()
        window = self.window.xps_profile_window
        window.set_xps_scale((3.0, 15.0), (33.0, 15.0))
        self.window.plot_xps_profile(window=window, show_errors=False, source_display=self.image)
        return window

    def saved(self):
        self.z()
        self.window.save_z_profile()
        item = [item for item in self.window.experiment.items() if item.profile is not None][-1]
        return self.window.display_saved_profile(item)

    def overview(self):
        self.saved()
        self.line()
        self.window.save_line_profile()
        self.window.show_saved_profiles_overview(self.item_id)
        return self.window.saved_profile_overview_windows[self.item_id]

    def alone(self, window) -> Hand:
        """In front, with the other windows out of the mouse's way: off screen a
        move goes to the first window under the point."""
        window.resize(max(720, window.minimumSizeHint().width()), 560)
        window.show()
        window.activateWindow()
        settle(30)
        self.away(window)
        return Hand(window.graph_look)

    def away(self, window) -> None:
        for widget in QApplication.topLevelWidgets():
            if widget is not window and widget.isVisible():
                widget.move(5000, 5000)
        window.move(10, 10)
        settle(20)

    def tools(self, window):
        """⌘T, as the program gets it, with ``window`` in front."""
        QTest.keyClick(window, Qt.Key.Key_T, COMMAND)
        palette = self.window.drawing_palette
        self.assertTrue(palette.isVisible())
        self.assertIs(palette.layer, window.graph_look.drawing)
        self.assertTrue(palette.layer.is_active())
        self.away(window)
        return palette

    def typing(self, look, text: str):
        return patch.object(look.drawing, "_ask_text", return_value=text)


class ToolsOnEveryGraphTests(GraphsCase):
    def draw_on(self, window) -> None:
        hand = self.alone(window)
        look, layer, view = window.graph_look, window.graph_look.drawing, window.graph_look.plot.vb
        shown = view.viewRange()
        palette = self.tools(window)
        curves = window.graph_look.kind != "plane"
        self.assertIn(window.windowTitle(), palette.lbl_target.toolTip())
        self.assertTrue(any(one.text().startswith("Drawing tools") for one in view.menu.actions()))
        self.assertEqual(palette.btn_pin_image.text(), "Graph" if curves else "Image")
        self.assertEqual(palette.btn_add_scale_bar.isEnabled(), not curves)
        self.assertEqual(palette.btn_add_color_wheel.isEnabled(), not curves)

        # Each tool makes what it says, where the mouse was, at the data.
        palette.tool_buttons["text"].click()
        with self.typing(look, "Fe L_{3}"):
            hand.click((0.3, 0.3))
        for tool, start, end in (
            ("line", (0.1, 0.6), (0.3, 0.7)), ("arrow", (0.5, 0.2), (0.6, 0.35)),
            ("rectangle", (0.65, 0.55), (0.8, 0.75)), ("ellipse", (0.35, 0.55), (0.5, 0.8)),
        ):
            palette.tool_buttons[tool].click()
            hand.drag(start, end)
        palette.tool_buttons["polygon"].click()
        for corner in ((0.7, 0.1), (0.85, 0.12), (0.8, 0.3)):
            hand.click(corner)
        hand.key(Qt.Key.Key_Return)
        records = layer.records()
        self.assertEqual([one["kind"] for one in records], ["text", "line", "line", "rectangle", "ellipse", "polygon"])
        self.assertEqual({one["pin"] for one in records}, {"image"})
        self.assertTrue(records[2]["style"]["arrow_end"])
        (x0, x1), (y0, y1) = shown
        near = [0.02 * (x1 - x0), 0.02 * (y1 - y0)]
        for point, place in zip(records[1]["points"], ((0.1, 0.6), (0.3, 0.7))):
            self.assertTrue(np.all(np.abs(np.subtract(point, hand.data(place))) < near))
        self.assertEqual(view.viewRange(), shown)  # no zoom and no pan

        # Select, move, resize; the arrow keys, ⌘A, ⌘Z, ⇧⌘Z and ⌫.
        hand.click((0.72, 0.55))
        self.assertEqual(layer.selected_ids(), [records[3]["id"]])
        before = layer.item(records[3]["id"]).screen_points()
        hand.drag((0.70, 0.55), (0.75, 0.55))
        moved = layer.item(records[3]["id"]).screen_points()
        self.assertAlmostEqual(moved[0].x() - before[0].x(), 0.05 * view.width(), delta=2.0)
        corner = layer.item(records[3]["id"]).handle_points()[4]
        place = (corner.x() / view.width(), corner.y() / view.height())
        hand.drag(place, (place[0] + 0.04, place[1] + 0.05))
        wider = layer.item(records[3]["id"]).screen_points()
        self.assertAlmostEqual(wider[0].x(), moved[0].x(), delta=0.5)
        self.assertGreater(wider[1].x(), moved[1].x() + 5.0)
        hand.key(Qt.Key.Key_Right, SHIFT)
        self.assertAlmostEqual(layer.item(records[3]["id"]).screen_points()[0].x(), wider[0].x() + 10.0, places=3)
        hand.key(Qt.Key.Key_A, COMMAND)
        self.assertEqual(len(layer.selected_ids()), 6)
        hand.key(Qt.Key.Key_Backspace)
        self.assertEqual(layer.records(), [])
        hand.key(Qt.Key.Key_Z, COMMAND)
        self.assertEqual(len(layer.records()), 6)
        hand.key(Qt.Key.Key_Z, COMMAND | SHIFT)
        self.assertEqual(layer.records(), [])
        self.window._undo_target().undo()  # Edit > Undo
        self.assertEqual(len(layer.records()), 6)
        self.assertEqual(view.viewRange(), shown)

        # Pinned to the window it stays when the graph is zoomed, else goes along.
        layer.select([records[1]["id"]])
        palette.btn_pin_window.click()
        places = [layer.item(one["id"]).screen_points()[0] for one in records[1:3]]
        view.setRange(xRange=(x0, x0 + 0.6 * (x1 - x0)), padding=0.0)
        settle(30)
        now = [layer.item(one["id"]).screen_points()[0] for one in records[1:3]]
        self.assertAlmostEqual(now[0].x(), places[0].x(), places=3)
        self.assertGreater(now[1].x(), places[1].x() + 30.0)

        # Done gives the mouse back.
        count = len(layer.records())
        QTest.mouseClick(palette.btn_done, LEFT)
        self.assertFalse(palette.isVisible())
        self.assertFalse(layer.is_active())
        self.away(window)
        hand.drag((0.2, 0.2), (0.6, 0.6))
        self.assertEqual(len(layer.records()), count)
        # Nothing of it is in the data.
        for item in self.window.experiment.items():
            data = item.profile if item.profile is not None else item.stack.data_array
            self.assertNotIn(DRAWING_METADATA_KEY, data.attrs)

    def test_line_profile(self) -> None:
        self.draw_on(self.line())

    def test_z_profile(self) -> None:
        self.draw_on(self.z())

    def test_t_profile(self) -> None:
        self.draw_on(self.t())

    def test_xps_profile(self) -> None:
        self.draw_on(self.xps())

    def test_plane_profile(self) -> None:
        self.draw_on(self.plane())

    def test_saved_profile(self) -> None:
        self.draw_on(self.saved())

    def test_all_saved_profiles(self) -> None:
        self.draw_on(self.overview())


class MouseTests(GraphsCase):
    def test_the_graph_has_its_mouse_only_while_the_tools_are_closed(self) -> None:
        window = self.z()
        hand, look = self.alone(window), window.graph_look
        axis, legend = look.axes["bottom"], window.legend
        window._set_profile_legend_visible(True)
        line = window.current_index_line
        window.set_current_value(2.0)
        x0, x1 = look.plot.vb.viewRange()[0]
        across = (line.value() - x0) / (x1 - x0)
        window.info_cursor = window.make_info_cursor()
        window.info_cursor.show()
        window.info_cursor.move_to(3.0)
        settle(30)
        numbers = hand.view.mapFromScene(QPointF(axis.sceneBoundingRect().center().x() + 11, look.plot.vb.sceneBoundingRect().bottom() + 12))
        name = hand.view.mapFromScene(legend.items[0][1].sceneBoundingRect().center())
        title = hand.view.mapFromScene(axis.label.sceneBoundingRect().center())
        cursor = window.info_cursor.target.pos()
        self.tools(window)
        spot = look.plot.vb.mapViewToDevice(cursor)
        area = look.plot.vb.sceneBoundingRect()
        spot = ((spot.x() - area.left()) / area.width(), (spot.y() - area.top()) / area.height())
        for target in (numbers, title, name, (0.5, 0.5)):
            hand.double_click(target)
            self.assertIsNone(look.editor, target)
            self.assertIsNone(look.dialog)
        self.assertIsNone(window._profile_style_panel)
        hand.drag((across, 0.9), (across + 0.2, 0.9))
        self.assertEqual(line.value(), 2.0)
        hand.drag(spot, (spot[0] - 0.2, spot[1]))
        self.assertEqual(window.info_cursor.target.pos(), cursor)
        self.assertIsNone(window.plot_widget.marquee.marquee())
        self.assertEqual(look.drawing.records(), [])

        hand.key(Qt.Key.Key_T, COMMAND)
        self.assertFalse(self.window.drawing_palette.isVisible())
        self.away(window)
        hand.drag((across, 0.9), (across + 0.2, 0.9))
        self.assertNotEqual(line.value(), 2.0)
        hand.double_click(title)
        self.assertIsNotNone(look.editor)
        look.editor.end(keep=False)
        hand.double_click(numbers)
        self.assertTrue(look.dialog.isVisible())

    def test_a_click_without_a_move_before_it_and_with_compare_on(self) -> None:
        window = self.line()
        window.chk_compare_profile.setChecked(True)
        window.set_comparison_profile(window._x, window._y * 2.0)
        self.assertTrue(window.comparison_view.isVisible())
        hand, look = self.alone(window), window.graph_look
        self.tools(window)
        window.plot_widget.scene().lastHoverEvent = None
        look.drawing.set_tool("text")
        with self.typing(look, "Fe"):
            QTest.mouseClick(hand.viewport, LEFT, NO_KEYS, hand.at(0.5, 0.5))
        self.assertEqual([one["text"] for one in look.drawing.records()], ["Fe"])
        look.drawing.set_tool("line")
        hand.drag((0.2, 0.2), (0.4, 0.4))
        self.assertEqual(len(look.drawing.records()), 2)

    def test_spacing_and_measure(self) -> None:
        window = self.saved()
        hand = self.alone(window)
        palette = self.tools(window)
        QTest.mouseClick(window.btn_measure, LEFT)  # another tool took the mouse
        self.assertFalse(palette.isVisible())
        window.btn_measure_avg.setChecked(True)
        self.tools(window)
        hand.click((0.4, 0.5))
        self.assertEqual(window._average_positions_raw, [])
        palette.close()
        self.away(window)
        hand.click((0.4, 0.5))
        self.assertEqual(len(window._average_positions_raw), 1)

    def test_a_line_drawn_on_a_plane_profile(self) -> None:
        plane = self.plane()
        self.alone(plane)
        palette = self.tools(plane)
        plane.start_drawing("line")
        self.assertFalse(palette.isVisible())
        self.assertEqual(plane.drawing_mode(), "line")
        self.tools(plane)
        self.assertIsNone(plane.drawing_mode())

    def test_scale_bar_and_wheel_of_a_plane_profile(self) -> None:
        plane = self.plane()
        self.alone(plane)
        palette = self.tools(plane)
        layer = plane.graph_look.drawing
        with patch.object(layer, "_ask_length", return_value=10.0) as asked:
            QTest.mouseClick(palette.btn_add_scale_bar, LEFT)
        self.assertEqual(asked.call_args.args[2], "µm")
        self.assertEqual(layer.scale_bar_label(10.0), "10 µm")
        plane._analysis_metadata["result"]["value_attrs"] = {"units": "rad"}
        self.assertAlmostEqual(layer._image_degree(), np.pi / 180.0)
        with patch.object(layer, "_ask_range", return_value=(-90.0, 90.0, 0.0)):
            QTest.mouseClick(palette.btn_add_color_wheel, LEFT)
        self.assertEqual([one["kind"] for one in layer.records()], ["scalebar", "colorwheel"])

    def test_the_menu(self) -> None:
        window = self.line()
        hand = self.alone(window)

        def choose() -> bool:
            hand.click((0.5, 0.3), RIGHT)
            settle(30)
            menu = QApplication.activePopupWidget()
            action = next(one for one in menu.actions() if one.text().startswith("Drawing tools"))
            ticked = action.isChecked()
            QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())
            settle(30)
            self.away(window)
            return ticked

        self.assertFalse(choose())
        palette, layer = self.window.drawing_palette, window.graph_look.drawing
        self.assertIs(palette.layer, layer)
        layer.add_record({"kind": "rectangle", "pin": "image", "points": [hand.data((0.2, 0.2)), hand.data((0.4, 0.4))]})
        texts = []
        with patch.object(QMenu, "exec", new=lambda menu, *_args: texts.extend(one.text() for one in menu.actions())):
            hand.click((0.3, 0.2), RIGHT)
        self.assertIn("Pin to graph", texts)
        self.assertIn("Delete", texts)
        self.assertTrue(choose())
        self.assertFalse(palette.isVisible())


class ClearDrawingsTests(GraphsCase):
    """Right-click > Clear drawings, with the drawing tools closed."""

    def menu_of(self, hand, click: bool) -> bool:
        """Whether Clear drawings can be chosen; ``click``: choose it."""
        hand.click((0.5, 0.3), RIGHT)
        settle(30)
        menu = QApplication.activePopupWidget()
        [action] = [one for one in menu.actions() if one.text() == "Clear drawings"]
        enabled = action.isEnabled()
        if click:
            QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())
        else:
            menu.close()
        settle(30)
        return enabled

    def clear(self, window, layer, hand) -> None:
        self.assertFalse(self.menu_of(hand, click=False))  # nothing drawn
        for left in (0.1, 0.7):
            layer.add_record({
                "kind": "rectangle", "pin": "image",
                "points": [hand.data((left, 0.1)), hand.data((left + 0.1, 0.2))],
            })
        self.away(window)
        self.assertTrue(self.menu_of(hand, click=True))
        self.assertEqual(layer.records(), [])
        self.assertIsNone(self.window.drawing_palette)
        self.assertIn(window.windowTitle(), self.window.statusBar().currentMessage())
        self.away(window)
        self.assertFalse(self.menu_of(hand, click=False))
        # ⌘T, then ⌘Z, as the status bar says.
        QTest.keyClick(window, Qt.Key.Key_T, COMMAND)
        self.assertTrue(self.window.drawing_palette.isVisible())
        self.away(window)
        hand.key(Qt.Key.Key_Z, COMMAND)
        self.assertEqual(len(layer.records()), 2)

    def test_graphs(self) -> None:
        for kind in ("line", "plane", "z", "t", "xps", "saved", "overview"):
            with self.subTest(kind=kind):
                window = getattr(self, kind)()
                hand = self.alone(window)
                self.clear(window, window.graph_look.drawing, hand)
                window.close()
                self.window.drawing_palette.close()
                self.window.drawing_palette = None

    def test_an_image(self) -> None:
        self.line()
        self.window.save_line_profile()  # its mark is hidden, as Clear all does
        self.window.line_profile_window.close()
        window, layer = self.image, self.image.viewer.drawing_layer
        [mark] = layer.shown_items()
        layer.add_record({"kind": "rectangle", "pin": "image", "points": [[5.0, 5.0], [9.0, 9.0]]})
        window.resize(640, 560)
        window.activateWindow()
        settle(30)
        self.away(window)
        hand = Hand(type("Look", (), {"plot": window.viewer.plot})())
        self.assertTrue(self.menu_of(hand, click=True))
        self.assertEqual(layer.shown_items(), [])
        self.assertTrue(mark.record["hidden"])
        item = self.window.experiment.get(self.item_id)
        self.assertNotIn(DRAWING_METADATA_KEY, item.metadata)
        self.away(window)
        self.assertFalse(self.menu_of(hand, click=False))
        QTest.keyClick(window, Qt.Key.Key_T, COMMAND)
        QTest.keyClick(self.window.drawing_palette, Qt.Key.Key_Z, COMMAND)  # (it is in front now)
        self.assertEqual(len(layer.shown_items()), 2)
        self.assertIn(DRAWING_METADATA_KEY, item.metadata)

    def test_a_protected_backup(self) -> None:
        self.window.backup_experiment_item(self.item_id)
        backup = self.window.experiment.backup_for(self.item_id)
        display = self.window.display_experiment_item(backup.item_id)
        menu = display.viewer.plot.vb.menu
        menu.aboutToShow.emit()
        [action] = [one for one in menu.actions() if one.text() == "Clear drawings"]
        self.assertFalse(action.isEnabled())


class PanelTests(GraphsCase):
    def test_it_follows_the_window_in_front(self) -> None:
        z_profile, plane = self.z(), self.plane()
        self.alone(z_profile)
        palette = self.tools(z_profile)
        width, z_layer = palette.width(), z_profile.graph_look.drawing

        def front(window):
            window.activateWindow()
            settle(30)
            self.assertEqual(palette.width(), width)
            self.assertIn(window.windowTitle(), palette.lbl_target.toolTip())
            return palette.layer

        self.assertIs(front(plane), plane.graph_look.drawing)
        self.assertFalse(z_layer.is_active())
        self.assertIs(front(self.image), self.image.viewer.drawing_layer)
        self.assertEqual(palette.btn_pin_image.text(), "Image")
        self.assertTrue(palette.btn_add_scale_bar.isEnabled())
        self.assertIs(front(z_profile), z_layer)
        z_profile.set_own_title("Fe spectrum")
        self.assertIn("Fe spectrum", palette.lbl_target.toolTip())
        # A window it cannot draw on leaves it where it was.
        self.window.show()
        self.window.activateWindow()
        settle(30)
        self.assertIs(palette.layer, z_layer)
        # Edit… of the measurements is for the marks of the image.
        self.window.start_active_measurement()
        self.image.measurement_panel.btn_edit.click()
        self.assertIs(palette.layer, self.image.viewer.drawing_layer)
        self.assertTrue(palette.isVisible())
        # The graph is closed: the image again.
        front(z_profile)
        z_profile.close()
        settle(30)
        self.assertIs(palette.layer, self.image.viewer.drawing_layer)
        self.image.close()
        settle(30)
        self.assertIsNone(palette.layer)
        self.assertTrue(palette.isVisible())

    def test_a_closed_live_profile_begins_anew(self) -> None:
        z_profile = self.z()
        self.alone(z_profile)
        palette = self.tools(z_profile)
        z_profile.graph_look.drawing.add_record({"kind": "text", "text": "a", "points": [[1.0, 10.0]]})
        z_profile.close()
        settle(20)
        self.assertIsNot(palette.layer, z_profile.graph_look.drawing)
        self.assertEqual(self.z().graph_look.drawing.records(), [])

    def test_the_tab_shown_of_all_saved_profiles(self) -> None:
        overview = self.overview()
        hand = self.alone(overview)
        palette = self.tools(overview)
        first, layer = overview.current_graph(), palette.layer
        layer.add_record({"kind": "text", "text": "Fe", "points": [hand.data((0.4, 0.4))]})
        overview.tabs.setCurrentIndex(1 - overview.tabs.currentIndex())
        self.assertIsNot(palette.layer, layer)
        self.assertIs(palette.layer, overview.graph_look.drawing)
        self.assertEqual(palette.layer.records(), [])
        overview.tabs.setCurrentWidget(overview.curve_pages[first])
        self.assertIs(palette.layer, layer)
        overview.show_analyses(overview.analyses)  # its graphs are made anew
        settle(30)
        self.assertIs(palette.layer, overview.graph_look.drawing)
        self.assertTrue(palette.layer.is_active())
        self.assertEqual([one["text"] for one in palette.layer.records()], ["Fe"])

    def test_a_graph_of_all_saved_profiles_keeps_its_look_beside_one_with_other_axes(self) -> None:
        overview = self.overview()
        overview.tabs.setCurrentWidget(overview.curve_pages["line_profile"])
        look = overview.graph_look
        look.set("bottom", "title", "Way")
        look.set_frame(True)
        look.drawing.add_record({"kind": "text", "text": "Fe", "points": [[5.0, 15.0]]})
        kept = look.state()
        first = overview.curve_sources["line_profile"][0]
        line = self.window.line_profile_window
        line._x_scale, line._calibration_unit = 2.0, "nm"
        line._scale_kind, line._calibration_reference = "real", (2.0, 1.0)
        line._update_axis_labels()
        self.window.save_line_profile()
        (one, own), (_other, fresh) = [(key, one) for key, one in overview.graph_looks.items() if key.startswith("line_profile")]
        self.assertNotEqual(one, "line_profile")
        self.assertEqual(overview.current_graph(), one)
        self.assertEqual(overview.curve_sources[one], [first])
        self.assertEqual(own.state(), kept)
        self.assertEqual(fresh.state(), {})
        # Alone again: also the one that is left has its own look, not the other's.
        fresh.set("left", "title", "Counts")
        kept_too = fresh.state()
        everything = overview.analyses
        overview.show_analyses([item for item in everything if item is not first])
        self.assertEqual(overview.graph_looks["line_profile"].state(), kept_too)
        overview.show_analyses(everything)
        overview.show_analyses([item for item in everything if item is first or item.item_id not in overview.curve_items[_other]])
        self.assertEqual(overview.graph_looks["line_profile"].state(), {})

    def test_a_drawing_stays_when_the_only_saved_profile_of_a_graph_is_scaled(self) -> None:
        overview = self.overview()
        look = overview.graph_looks["line_profile"]
        look.drawing.add_record({"kind": "text", "text": "Fe", "points": [[5.0, 15.0]]})
        look.set("bottom", "title", "Way")
        kept = look.drawing.records()
        (item,) = overview.curve_sources["line_profile"]
        record = get_analysis_metadata(item)
        record["result"]["x_label"] = "distance (nm)"
        item.profile.attrs = {**item.profile.attrs, ANALYSIS_METADATA_KEY: record}
        overview.show_analyses(overview.analyses)
        self.assertEqual(overview.graph_looks["line_profile"].state(), {"drawing": kept})

    def test_it_opens_again_after_the_graph_it_drew_on_was_made_anew(self) -> None:
        overview = self.overview()
        self.alone(overview)
        self.tools(overview).close()
        overview.show_analyses(overview.analyses)
        settle(30)
        overview.activateWindow()
        self.tools(overview)

    def test_a_graph_opens_with_the_keyboard_on_it_and_not_in_a_number_box(self) -> None:
        for graph in (self.line, self.xps, self.plane, self.saved):
            window = graph()
            self.assertIs(window.focusWidget(), window.graph_look.plot.getViewWidget())
        overview = self.overview()
        self.assertIs(overview.focusWidget(), overview.image_viewer)

    def test_a_drawing_is_no_default_and_stays_when_the_axis_changes(self) -> None:
        self.addCleanup(app_settings().remove, DEFAULTS_KEY)
        window = self.saved()
        look = window.graph_look
        look.drawing.add_record({"kind": "text", "text": "Fe", "points": [[2.0, 12.0]]})
        look.save_default()
        look.set_frame(True)
        kept = look.drawing.records()
        window.plot_widget.getPlotItem().ctrl.derivativeCheck.setChecked(True)
        window.plot_widget.setLabel("bottom", "Field (mT)")
        self.assertEqual(look.drawing.records(), kept)
        look.begin()
        self.assertEqual(look.drawing.records(), [])

    def test_a_log_axis(self) -> None:
        """What is drawn stands at its numbers there, and what is drawn there
        keeps them without it."""
        window = self.saved()
        layer, plot = window.graph_look.drawing, window.plot_widget.getPlotItem()
        line = layer.add_record({"kind": "line", "points": [[2.0, 1.5], [3.0, -1.0]]})
        plot.ctrl.logYCheck.setChecked(True)
        window.graph_look.set("left", "from", 0.01)
        window.graph_look.set("left", "to", 100.0)
        window.grab()
        high = plot.vb.boundingRect().height()
        first, second = layer.item(line).screen_points()
        self.assertAlmostEqual(first.y(), high * (2.0 - np.log10(1.5)) / 4.0, delta=1.0)
        self.assertGreater(second.y(), high)  # no place on a log axis: far below
        self.assertEqual(layer.records()[0]["points"], [[2.0, 1.5], [3.0, -1.0]])
        box = layer.add_record({"kind": "rectangle", "points": [[2.0, 0.1], [3.0, 10.0]]})
        self.assertAlmostEqual(layer.item(box).screen_points()[1].y(), high / 4.0, delta=1.0)
        layer.nudge(0.0, -high / 4.0)  # a power of ten
        np.testing.assert_allclose(layer.records()[1]["points"], [[2.0, 1.0], [3.0, 100.0]], rtol=0.02)
        layer.nudge(0.0, -1e6 * high)  # too far for a number
        self.assertTrue(np.isfinite(layer.records()[1]["points"]).all())
        layer.undo()
        plot.ctrl.logYCheck.setChecked(False)
        window.graph_look.set("left", "from", 0.0)
        window.graph_look.set("left", "to", 200.0)
        window.grab()
        self.assertAlmostEqual(layer.item(box).screen_points()[1].y(), high / 2.0, delta=0.02 * high)

    def test_a_log_axis_leaves_a_plane_profile(self) -> None:
        """Its image stays where it is, and what is drawn on it, too."""
        plane = self.plane()
        layer = plane.graph_look.drawing
        line = layer.add_record({"kind": "line", "points": [[5.0, 1.0], [15.0, 3.0]]})
        plane.plot.ctrl.logXCheck.setChecked(True)
        plane.grab()
        place = plane.plot.vb.mapToView(layer.item(line).screen_points()[0])
        self.assertAlmostEqual(place.x(), 5.0, places=6)


class TypedTextTests(GraphsCase):
    def test_codes(self) -> None:
        self.assertEqual(_written("Fe, x^2\nCo_b"), ([[("Fe, x^2", 0, {})], [("Co_b", 0, {})]], "Fe, x^2\nCo_b"))
        self.assertEqual(_written(r"5 \mum")[1], "5 µm")
        self.assertEqual(_written("_{}")[1], "_{}")
        lines, plain = _written("m_{spin}\n10^{-9} mbar")
        self.assertIsNone(plain)
        self.assertEqual(lines, [[("m", 0, {}), ("spin", -1, {})], [("10", 0, {}), ("−9", 1, {}), (" mbar", 0, {})]])

    def test_a_text_with_small_letters_on_an_image(self) -> None:
        layer = self.image.viewer.drawing_layer

        def text(words: str) -> DrawingItem:
            layer.set_records([{"kind": "text", "pin": "window", "text": words, "points": [[0.2, 0.2]], "style": GREEN}])
            return layer.items()[0]

        def ink(item) -> np.ndarray:
            """The rows from its top that have ink."""
            box = item.outline_rect()
            picture = QImage(box.size().toSize() * 4, QImage.Format.Format_RGB32)
            picture.fill(QColor("white"))
            painter = QPainter(picture)
            painter.scale(4.0, 4.0)
            painter.translate(-box.topLeft())
            item.paint(painter)
            painter.end()
            return np.array([
                any(picture.pixelColor(x, y).red() < 128 for x in range(picture.width())) for y in range(picture.height())
            ])

        plain, wide = ink(text("HH")), text("HH").outline_rect().width()
        low, high = ink(text("H_{H}")), ink(text("H^{H}"))
        self.assertLess(text("H_{H}").outline_rect().width(), wide)
        self.assertGreater(text("H_{H}").outline_rect().width(), text("H").outline_rect().width())
        self.assertEqual(np.flatnonzero(low)[0], np.flatnonzero(plain)[0])
        self.assertGreater(np.flatnonzero(low)[-1], np.flatnonzero(plain)[-1] + 4)
        self.assertLess(np.flatnonzero(high)[0], np.flatnonzero(plain)[0])
        self.assertEqual(np.flatnonzero(high)[-1], np.flatnonzero(plain)[-1])
        for rows in (low, high):  # all of it is in its box
            self.assertFalse(rows[0] or rows[-1])
        self.assertAlmostEqual(
            text("H_{H}\nH").outline_rect().height() - text("H_{H}").outline_rect().height(),
            text("H\nH").outline_rect().height() - text("H").outline_rect().height(), delta=1.5,
        )


class PicturesTests(GraphsCase):
    RECORDS = (
        {"kind": "rectangle", "pin": "window", "points": [[0.3, 0.3], [0.6, 0.6]], "style": GREEN},
        {"kind": "text", "pin": "window", "points": [[0.3, 0.7]], "text": "Fe L_{3}", "style": GREEN},
    )

    def test_copy_and_svg_have_the_drawing_without_handles(self) -> None:
        for window in (self.saved(), self.plane()):
            self.alone(window)
            layer = window.graph_look.drawing
            view = window.graph_look.plot.getViewWidget()
            self.assertEqual(green(render_view(view)), 0)
            layer.set_records(self.RECORDS)
            self.tools(window)
            layer.select_all()
            with patch.object(DrawingItem, "_paint_selection") as handles:
                view.viewport().grab()
                handles.assert_called()  # the screen has them
                handles.reset_mock()
                with patch.object(QApplication, "clipboard") as clipboard:
                    self.assertTrue(copy_window_figure(window))
                svg = SVGExporter(view.scene()).export(toBytes=True).decode()
                handles.assert_not_called()
            (copied,), _more = clipboard.return_value.setImage.call_args
            self.assertGreater(green(copied), 2000)
            self.assertIn("#00c000", svg)
            self.assertIn(">Fe L<", svg.replace("\n", ""))
            drawn = QImage(view.size(), QImage.Format.Format_RGB32)
            drawn.fill(QColor("white"))
            painter = QPainter(drawn)
            QSvgRenderer(QByteArray(svg.encode())).render(painter)
            painter.end()
            self.assertGreater(green(drawn), 500)
            self.window.drawing_palette.close()


class KeptTests(GraphsCase):
    def graphs(self) -> dict:
        window = self.window
        (_key, saved), *_more = window._all_saved_profile_entries()
        return {
            "saved": saved, "overview": window.saved_profile_overview_windows[self.item_id], "z": window.z_profile_window,
            "line": window.line_profile_window, "plane": window.line_slice_window, "xps": window.xps_profile_window,
        }

    def test_with_the_experiment(self) -> None:
        window = self.window
        self.overview()
        self.plane()
        self.xps()
        settle(50)
        graphs = self.graphs()
        shown = [name for name, graph in graphs.items() if graph is not None]
        window._mark_experiment_clean()
        window._update_modified_marker()
        self.assertFalse(window.isWindowModified())
        for name in shown:
            layer = graphs[name].graph_look.drawing
            layer.add_record({"kind": "text", "text": f"{name} _{{3}}", "points": [[1.5, 2.5]]})
            layer.add_record({"kind": "line", "pin": "window", "points": [[0.1, 0.2], [0.3, 0.4]], "style": {"arrow_end": True}})
        window._update_modified_marker()
        self.assertTrue(window.isWindowModified())
        kept = {name: graphs[name].graph_look.state()["drawing"] for name in shown}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drawn.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        settle(50)
        graphs = self.graphs()
        now = {name: graphs[name].graph_look.drawing.records() for name in shown if graphs[name] is not None}
        self.assertGreaterEqual(set(now), {"saved", "overview", "z", "line", "plane"})
        self.assertEqual(now, {name: kept[name] for name in now})
        window._update_modified_marker()
        self.assertFalse(window.isWindowModified())
        for item in window.experiment.items():
            data = item.profile if item.profile is not None else item.stack.data_array
            self.assertNotIn(DRAWING_METADATA_KEY, data.attrs)

    def test_what_a_file_may_hold(self) -> None:
        look = self.saved().graph_look
        for drawing in (1, "x", {"kind": "text"}, [None, 3, {"kind": "text"}, {"kind": "line", "points": [[float("nan"), 0], [1, 2]]}]):
            look.restore({"drawing": drawing})
            self.assertEqual(look.state(), {}, drawing)


class PageTests(figure_window_tests.FigureTestCase):
    def test_the_page_shows_the_drawing_of_a_graph(self) -> None:
        graph = self.graph("C+", "C-")
        layer = graph.graph_look.drawing
        figure = self.figure()
        self.assertNotIn("plot", figure.page.panels()[0].look)
        (x0, x1), (y0, y1) = graph.plot_widget.viewRange()
        middle = [(x0 + x1) / 2, (y0 + y1) / 2]
        layer.add_record({"kind": "rectangle", "pin": "image", "points": [middle, [x0 + 0.75 * (x1 - x0), y1]], "style": GREEN})
        layer.add_record({"kind": "text", "pin": "window", "points": [[0.1, 0.8]], "text": r"Fe L_{3}, \mu", "style": GREEN})
        figure.look_again(at_once=True)
        panel = figure.laid.panels[0]
        steps = panel.drawn.inside.steps
        rect = next(args[0] for name, *args in steps if name == "drawRect")
        wide, high = panel.drawn.width, panel.drawn.height
        for value, wanted in ((rect.left(), wide / 2), (rect.right(), 0.75 * wide), (rect.top(), 0.0), (rect.bottom(), high / 2)):
            self.assertAlmostEqual(value, wanted, delta=0.01 * wide)
        written = [args[-1] for name, *args in steps if name == "drawText"]
        for piece in ("Fe L", "3", ", µ"):
            self.assertIn(piece, written)
        self.assertEqual(figure.problems(), [])
        for kind, look_for in (("SVG", b"#00c000"), ("PDF", b"%PDF"), ("PNG", b"PNG")):
            path = self.folder / f"page.{kind.lower()}"
            write_page(figure.laid, path, kind, dpi=300.0)
            self.assertIn(look_for, path.read_bytes())
        self.assertGreater(green(QImage(str(self.folder / "page.png"))), 100)
        # Another size of the window changes only how thick its lines are.
        graph.resize(1000, 700)
        self.app.processEvents()
        figure.look_again(at_once=True)
        self.assertGreater(figure.page.panels()[0].look["plot"][0], 700)
        # It stays with the figure, and comes back with Show Window.
        kept = layer.records()
        graph.close()
        self.save_and_open()
        (figure,) = self.window.figure_windows.values()
        figure._timer.stop()
        figure.refresh()
        self.assertIn("Fe L", [args[-1] for name, *args in figure.laid.panels[0].drawn.inside.steps if name == "drawText"])
        shown = self.window._figure_show_window(figure.page.panels()[0])
        self.assertEqual(shown.graph_look.drawing.records(), kept)

    def test_a_log_axis_on_the_page(self) -> None:
        graph = self.graph("C+")
        look, plot = graph.graph_look, graph.plot_widget.getPlotItem()
        look.drawing.add_record({"kind": "rectangle", "points": [[710.0, 1000.0], [720.0, 100.0]], "style": GREEN})
        plot.ctrl.logYCheck.setChecked(True)
        look.set("left", "from", 10.0)
        look.set("left", "to", 100000.0)
        figure = self.figure()
        drawn = figure.laid.panels[0].drawn
        rect = next(args[0] for name, *args in drawn.inside.steps if name == "drawRect")
        self.assertAlmostEqual(rect.top() / drawn.height, 0.5, places=6)
        self.assertAlmostEqual(rect.bottom() / drawn.height, 0.75, places=6)

    def test_a_calibrated_line_profile_keeps_it_at_its_place(self) -> None:
        image = self.image("Fe")
        image.viewer._set_line_roi_points(QPointF(0.2, 1.0), QPointF(2.0, 1.0))
        image.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=image)
        line = self.window.line_profile_window
        line.scale_to_line_length(900.0, "nm")
        line.autoscale()
        (x0, x1), (y0, y1) = line.plot_widget.viewRange()
        line.graph_look.drawing.add_record(
            {"kind": "rectangle", "points": [[x0 + 0.25 * (x1 - x0), y0], [x0 + 0.5 * (x1 - x0), (y0 + y1) / 2]], "style": GREEN}
        )
        before = line.graph_look.drawing.records()
        panel = self.window._figure_panel_of(line)
        self.assertEqual(line.graph_look.drawing.records(), before)
        line.plot_widget.getPlotItem().ctrl.logXCheck.setChecked(True)
        numbers = [[one["points"] for one in look["graph_look"]["drawing"]] for look in (panel.look, self.window._figure_panel_of(line).look)]
        self.assertEqual(*numbers)
        (points,) = [one["points"] for one in panel.look["graph_look"]["drawing"]]
        (low, high), _y = panel.look["view_range"]
        self.assertGreater(high, 100.0)
        self.assertAlmostEqual((points[0][0] - low) / (high - low), 0.25, places=6)
        self.assertAlmostEqual((points[1][0] - low) / (high - low), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
