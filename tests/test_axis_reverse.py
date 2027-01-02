"""Reverse in the Axis dialog: a graph or an image the other way round. Only the
drawing turns; the data, and where the mouse puts something in them, stay."""

from __future__ import annotations

import os
import random
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest

from pyathina.figure_files import bitmap
from pyathina.lineslice import LineSliceWindow
from pyathina.slice_viewer import SliceViewerWindow
from tests.settled import settle
from tests.test_axis_dialog import (
    choose_of_axis,
    ENERGY,
    LEFT,
    GraphCase,
    double_click,
    drawn_numbers,
    leave,
    numbers_place,
    shown,
    tick_reverse,
    type_in,
)
from tests.test_axis_dialog_images import ImageAxesCase, dialog_of, type_range
from tests.test_figure_axes import PageAxesTestCase
from tests.test_slice_viewer import band_map


def drag(view, start: QPointF, end: QPointF, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
    """With the left button, between two places of the scene."""
    viewport = view.viewport()
    first, last = (view.mapFromScene(one) for one in (start, end))
    QTest.mousePress(viewport, LEFT, modifiers, first)
    for step in range(1, 6):
        QTest.mouseMove(viewport, first + (last - first) * step / 5)
        settle(5)
    QTest.mouseRelease(viewport, LEFT, modifiers, last)
    settle(20)


def pixels(view) -> np.ndarray:
    picture = view.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    return np.frombuffer(picture.constBits().asstring(picture.sizeInBytes()), np.uint8).reshape(
        picture.height(), picture.width(), 4
    )[:, :, :3].astype(int)


class GraphTests(GraphCase):
    def test_a_click_turns_the_axis_and_nothing_else(self) -> None:
        for window in (self.saved(), self.line(), self.z()):
            look, view = window.graph_look, window.plot_widget.getViewBox()
            for number, name in enumerate(("bottom", "left")):
                with self.subTest(window=type(window).__name__, axis=name):
                    data, before, state = window.curve.getData(), view.viewRange(), look.state()
                    double_click(look, numbers_place(look, name))
                    dialog = look.dialog
                    boxes = shown(dialog)
                    self.assertEqual(boxes["reverse"], (False, True))
                    tick_reverse(dialog)
                    self.assertTrue(view.state["yInverted" if number else "xInverted"])
                    np.testing.assert_allclose(view.viewRange(), before)
                    self.assertEqual(shown(dialog), {**boxes, "reverse": (True, False)})
                    numbers = drawn_numbers(look.axes[name])
                    values = [float(text) for text in numbers]
                    self.assertEqual(len(numbers), len(set(numbers)))
                    places = [look.plot.vb.mapViewToScene(QPointF(value, value)) for value in sorted(values)[:2]]
                    self.assertGreater(*([-place.y() for place in places] if number else [place.x() for place in places]))
                    for one, other in zip(window.curve.getData(), data):
                        np.testing.assert_array_equal(one, other)
                    tick_reverse(dialog)
                    self.assertEqual(shown(dialog), boxes)
                    self.assertEqual(look.state(), state)
                    dialog.btn_apply.click()
                    dialog.close()

    def test_high_to_low_is_the_same_state(self) -> None:
        typed, ticked = self.saved().graph_look, self.saved().graph_look
        typed.open_dialog("bottom")
        type_in(typed.dialog, "from", "738")
        type_in(typed.dialog, "to", "700")
        found = shown(typed.dialog)  # as it was typed, while one is still at it
        self.assertEqual((found["from"][0], found["to"][0]), ("738", "700"))
        leave(typed.dialog, "to")
        ticked.open_dialog("bottom")
        tick_reverse(ticked.dialog)
        type_in(ticked.dialog, "from", "700")
        type_in(ticked.dialog, "to", "738")
        leave(ticked.dialog, "to")
        for look in (typed, ticked):
            found = shown(look.dialog)
            self.assertEqual([found[key] for key in ("from", "to", "reverse")], [("700", False), ("738", False), (True, False)])
            self.assertTrue(look.plot.vb.xInverted())
        self.assertEqual(typed.state(), ticked.state())
        tick_reverse(typed.dialog)
        self.assertFalse(typed.plot.vb.xInverted())
        np.testing.assert_allclose(typed.plot.vb.viewRange()[0], [700.0, 738.0])
        typed.dialog.btn_automatic.click()
        self.assertEqual(typed.state().get("typed"), None)

    def test_a_number_on_its_way_turns_nothing_for_good(self) -> None:
        """700 to 738: at 7 and 73 the range went from high to low."""
        look = self.saved().graph_look
        look.open_dialog("bottom")
        type_in(look.dialog, "from", "700")
        type_in(look.dialog, "to", "73")
        self.assertTrue(look.plot.vb.xInverted())
        QTest.keyClicks(look.dialog.edits["to"], "8")
        self.assertFalse(look.plot.vb.xInverted())
        leave(look.dialog, "to")
        self.assertEqual(look.typed("bottom"), {"from": 700.0, "to": 738.0})

    def test_one_typed_end_and_reverse(self) -> None:
        window = self.saved()
        look, view = window.graph_look, window.plot_widget.getViewBox()
        look.open_dialog("bottom")
        tick_reverse(look.dialog)
        type_in(look.dialog, "from", "705")
        leave(look.dialog, "from")
        self.assertTrue(view.xInverted())
        self.assertAlmostEqual(view.viewRange()[0][0], 705.0)
        self.assertEqual(look.typed("bottom"), {"from": 705.0, "reverse": True})
        again = self.saved().graph_look
        again.restore(look.state())
        self.assertEqual(again.state(), look.state())
        self.assertTrue(again.plot.vb.xInverted())
        np.testing.assert_allclose(again.plot.vb.viewRange()[0], view.viewRange()[0])

    def test_a_zoom_stays(self) -> None:
        window = self.saved()
        look, view = window.graph_look, window.plot_widget.getViewBox()
        look.open_dialog("bottom")
        type_range(look.dialog, "700", "730")
        view.setRange(xRange=(705.0, 710.0), yRange=(1.0, 1.5), padding=0.0)
        tick_reverse(look.dialog)
        np.testing.assert_allclose(view.viewRange(), [[705.0, 710.0], [1.0, 1.5]])
        window.plot_widget.marquee.autoscale()
        np.testing.assert_allclose(view.viewRange()[0], [700.0, 730.0])
        self.assertTrue(view.xInverted())

    def test_a_drag_marks_what_lies_under_it(self) -> None:
        window = self.saved()
        look, view = window.graph_look, window.plot_widget.getViewBox()
        look.open_dialog("bottom")
        tick_reverse(look.dialog)
        look.dialog.btn_apply.click()
        look.dialog.close()
        low, high = view.mapViewToScene(QPointF(725.0, 1.2)), view.mapViewToScene(QPointF(710.0, 1.8))
        self.assertLess(low.x(), high.x())
        drag(window.plot_widget, low, high)
        area = window.plot_widget.marquee.marquee()
        self.assertAlmostEqual(area.left(), 710.0, delta=0.1)
        self.assertAlmostEqual(area.right(), 725.0, delta=0.1)

    def test_any_order_of_steps(self) -> None:
        """Whatever was typed, ticked, zoomed or cleared: the graph shows what
        the boxes say, and its record brings the same back."""
        for seed in range(6):
            steps = random.Random(seed)
            window = self.saved()
            look, view = window.graph_look, window.plot_widget.getViewBox()
            look.open_dialog("bottom")
            dialog = look.dialog
            for number in range(14):
                dialog.activateWindow()
                settle(5)
                what = steps.choice(("from", "to", "both", "reverse", "zoom", "all", "clear", "automatic"))
                if what in ("from", "to"):
                    type_in(dialog, what, str(steps.choice((701, 705, 712, 728, 735))))
                elif what == "both":
                    type_range(dialog, *(str(one) for one in steps.sample((700, 709, 716, 731), 2)))
                elif what == "reverse":
                    tick_reverse(dialog)
                elif what == "zoom":
                    view.scaleBy((0.7, 0.9))
                elif what == "all":
                    window.plot_widget.marquee.autoscale()
                elif what == "clear":
                    type_in(dialog, steps.choice(("from", "to")), "")
                else:
                    dialog.btn_automatic.click()
                leave(dialog, "from")
                leave(dialog, "to")
                found = shown(dialog)
                self.assertEqual(found["reverse"][0], view.xInverted(), (seed, number, what))
                typed = [float(found[key][0]) for key in ("from", "to") if not found[key][1]]
                self.assertEqual(typed, sorted(typed), (seed, number, what))
                other = self.saved().graph_look
                other.restore(look.state())
                self.assertEqual(other.state(), look.state())
                self.assertEqual(other.plot.vb.xInverted(), view.xInverted())
                self.windows.pop().close()


class PlaneTests(GraphCase):
    def test_a_plane_profile(self) -> None:
        window = LineSliceWindow()
        window.set_slice(np.arange(20.0), np.arange(9.0), np.ones((9, 20)), "Fe", ((0.0, 0.0), (19.0, 0.0)), 1)
        self.shown(window)
        look, view = window.graph_look, window.plot.vb
        for number, name in enumerate(("bottom", "left")):
            double_click(look, numbers_place(look, name))
            self.assertEqual(shown(look.dialog)["reverse"], (False, True))
            tick_reverse(look.dialog)
            self.assertTrue((view.xInverted(), view.yInverted())[number])


class ImageTests(ImageAxesCase):
    def reversed(self, *names):
        window = self.image()
        for name in names:
            dialog = dialog_of(window.viewer.look, name)
            tick_reverse(dialog)
        if names:
            window.viewer.look.dialog.btn_apply.click()
            window.viewer.look.dialog.close()
        settle(40)
        return window

    def test_the_box_is_against_the_usual_way(self) -> None:
        window = self.image()
        look, view = window.viewer.look, window.viewer.plot.vb
        for number, name in enumerate(("top", "left")):
            before, boxes = view.viewRange(), shown(dialog_of(look, name))
            self.assertEqual(boxes["reverse"], (False, True))  # y runs down: as athina draws it
            usual = (view.xInverted(), view.yInverted())[number]
            self.assertEqual(usual, bool(number))
            tick_reverse(look.dialog)
            self.assertEqual((view.xInverted(), view.yInverted())[number], not usual)
            np.testing.assert_allclose(view.viewRange(), before)
            self.assertEqual(shown(look.dialog), {**boxes, "reverse": (True, False)})
            look.dialog.btn_automatic.click()
            self.assertEqual((view.xInverted(), view.yInverted())[number], usual)
            self.assertEqual(shown(look.dialog), boxes)

    def test_the_picture_is_that_in_a_mirror(self) -> None:
        plain, turned = self.reversed(), self.reversed("top", "left")
        shots = []
        for window in (plain, turned):
            rect, view = window.viewer.plot.vb.sceneBoundingRect(), window.viewer
            inner = QRectF(view.mapFromScene(rect.topLeft()).toPointF(), view.mapFromScene(rect.bottomRight()).toPointF())
            ratio = view.devicePixelRatioF()
            left, top, right, bottom = (round(one * ratio) for one in inner.getCoords())
            shots.append(pixels(view)[top + 4 : bottom - 4, left + 4 : right - 4])
        self.assertEqual(shots[0].shape, shots[1].shape)
        middle = lambda shot: [
            shot[int((row + 0.5) * shot.shape[0] / 8), int((column + 0.5) * shot.shape[1] / 8)] for row in range(8) for column in range(8)
        ]
        # (Pixels of the image are 10 of the screen: the same at the same place in a mirror.)
        off = np.abs(np.array(middle(shots[0])) - np.array(middle(shots[1][::-1, ::-1]))).max(axis=1)
        self.assertLess(np.median(off), 3)
        self.assertGreater(np.median(np.abs(np.array(middle(shots[0])) - np.array(middle(shots[1])))), 3)

    def test_what_the_mouse_draws_lands_where_it_is_drawn(self) -> None:
        window = self.reversed("top", "left")
        viewer, view = window.viewer, window.viewer.plot.vb
        start, end = view.mapViewToScene(QPointF(4.5, 3.0)), view.mapViewToScene(QPointF(1.5, 1.0))
        self.assertLess(start.x(), end.x())
        self.assertLess(start.y(), end.y())
        drag(viewer, start, end)
        area = viewer.marquee.marquee()
        np.testing.assert_allclose([area.left(), area.right(), area.top(), area.bottom()], [1.5, 4.5, 1.0, 3.0], atol=0.03)
        drag(viewer, start, end, Qt.KeyboardModifier.ShiftModifier)
        x, y, wide, high = viewer.roi.pos().x(), viewer.roi.pos().y(), viewer.roi.size().x(), viewer.roi.size().y()
        self.assertTrue(viewer.roi.isVisible())
        np.testing.assert_allclose([x, x + wide, y, y + high], [1.5, 4.5, 1.0, 3.0], atol=0.11)

    def test_drawings_follow_and_letters_stay_readable(self) -> None:
        window = self.reversed()
        layer, look = window.viewer.drawing_layer, window.viewer.look
        layer.set_active(True)
        layer.set_tool("rectangle")
        view = window.viewer.plot.vb
        drag(window.viewer, view.mapViewToScene(QPointF(1.0, 1.0)), view.mapViewToScene(QPointF(2.0, 2.0)))
        layer.set_active(False)
        records = layer.records()
        self.assertEqual(len(records), 1)
        box = layer.items()[0].mapRectToScene(layer.items()[0].outline_rect())
        look.set_range("top", None, None, True)
        settle(40)
        after = layer.items()[0].mapRectToScene(layer.items()[0].outline_rect())
        whole = view.sceneBoundingRect()
        self.assertAlmostEqual(after.center().x() - whole.left(), whole.right() - box.center().x(), delta=1.5)
        self.assertAlmostEqual(after.center().y(), box.center().y(), delta=0.5)
        self.assertEqual(layer.records(), records)

    def test_color_wheels_turn_with_the_directions(self) -> None:
        layer = self.reversed().viewer.drawing_layer
        look, picture = self.windows[-1].viewer.look, lambda: layer.wheel_image({**WHEEL, "radius": 40.0, "first": 0.0, "last": 360.0})
        plain = picture()
        look.set_range("top", None, None, True)
        self.assertEqual(picture(), plain.mirrored(True, False))
        look.set_range("left", None, None, True)
        self.assertEqual(picture(), plain.mirrored(True, True))

    def test_reverse_of_the_menu_is_the_same(self) -> None:
        window = self.image()
        look, view = window.viewer.look, window.viewer.plot.vb
        for name in ("top", "left"):
            self.assertFalse(choose_of_axis(look, name, "Reverse"))
            dialog = dialog_of(look, name)
            self.assertEqual(shown(dialog)["reverse"], (True, False))
            self.assertEqual(look.state()["typed"][name]["reverse"], True)
            view.autoRange()
            tick_reverse(dialog)
            self.assertEqual(look.reversed(), (False, False))
        self.assertEqual(look.state(), {})

    def test_a_range_of_an_older_file_turns_nothing(self) -> None:
        window = self.image()
        look = window.viewer.look
        look.restore({"typed": {"left": {"from": 3.0, "to": 1.0, "of": look.shows("left")}}})
        self.assert_seen(window, None, (1.0, 3.0))
        self.assertTrue(window.viewer.plot.vb.yInverted())
        found = shown(dialog_of(look, "left"))
        self.assertEqual([found[key] for key in ("from", "to", "reverse")], [("1", False), ("3", False), (False, True)])


WHEEL = {"kind": "colorwheel", "unit": "", "rotation": 0.0}


def slice_viewer() -> SliceViewerWindow:
    return SliceViewerWindow("bands", band_map())


class SliceViewerTests(ImageAxesCase):
    def test_the_views_the_curves_beside_them_and_the_keys(self) -> None:
        window = self.shown(slice_viewer(), 1100, 620)
        for axis, view in window.views.items():
            view.btn_profile.click()
            settle(60)
            self.assertTrue(view.docked)
            for name in view.look.axes:
                with self.subTest(view=axis, axis=name):
                    level = view.look.axes[name].level
                    usual = view.box.xInverted() if level else view.box.yInverted()
                    dialog = dialog_of(view.look, name)
                    self.assertEqual(shown(dialog)["reverse"], (False, True))
                    tick_reverse(dialog)
                    dialog.btn_apply.click()
                    dialog.close()
                    self.assertEqual(view.box.xInverted() if level else view.box.yInverted(), not usual)
                    self.assertEqual((view.top.vb.xInverted(), view.dock_side.vb.yInverted()), (view.box.xInverted(), view.box.yInverted()))
                    cut = view.cut.across if level else view.cut.up
                    line = view.lines[cut]
                    window.set_index(cut, 5)
                    before = view.box.mapViewToScene(QPointF(line.value(), line.value()))
                    view.graphics.setFocus()
                    QTest.keyClick(view.graphics, Qt.Key.Key_Right if level else Qt.Key.Key_Up)
                    after = view.box.mapViewToScene(QPointF(line.value(), line.value()))
                    self.assertNotEqual(window.indices[cut], 5)
                    if level:
                        self.assertGreater(after.x(), before.x())
                    else:
                        self.assertLess(after.y(), before.y())

    def test_y_up_changes_the_usual_way(self) -> None:
        window = self.shown(slice_viewer(), 1100, 620)
        view = window.views["z"]
        name = next(name for name, axis in view.look.axes.items() if not axis.level)
        down = view.box.yInverted()
        window.chk_y_up.click()
        self.assertEqual(view.box.yInverted(), not down)
        self.assertEqual(shown(dialog_of(view.look, name))["reverse"], (False, True))
        tick_reverse(view.look.dialog)
        self.assertEqual(view.box.yInverted(), down)
        window.chk_y_up.click()
        self.assertEqual(view.box.yInverted(), not down)
        self.assertEqual(shown(view.look.dialog)["reverse"], (True, False))


class PageTests(PageAxesTestCase):
    def test_a_graph_on_the_page(self) -> None:
        graph = self.graph("C+", "C-")
        graph.graph_look.set_range("bottom", None, None, True)
        figure = self.still(self.figure())
        panel = figure.laid.panels[0].panel
        axis = figure.contents[panel.key].axes["bottom"]
        self.assertGreater(axis.start, axis.end)
        dialog = self.dialog(figure)
        self.assertEqual(shown(dialog)["reverse"], (True, False))
        steps = len(figure._undo)
        tick_reverse(dialog)
        axis = figure.contents[panel.key].axes["bottom"]
        self.assertLess(axis.start, axis.end)
        self.assertEqual(shown(dialog)["reverse"], (False, True))
        self.assertEqual(len(figure._undo), steps + 1)
        self.assertTrue(graph.plot_widget.getViewBox().xInverted())  # the window stays
        type_range(dialog, "725", "705")
        found = shown(dialog)
        self.assertEqual([found[key] for key in ("from", "to", "reverse")], [("705", False), ("725", False), (True, False)])
        axis = figure.contents[panel.key].axes["bottom"]
        self.assertEqual((axis.start, axis.end), (725.0, 705.0))
        dialog.btn_automatic.click()
        self.assertEqual(shown(dialog)["reverse"], (False, True))

    def test_an_image_on_the_page(self) -> None:
        window = self.image("map")
        figure = self.still(self.figure())
        panel = figure.page.panels()[0]
        figure.do(lambda: setattr(panel, "scale", "axes"))
        before = bitmap(figure.laid, 100.0)
        plain = figure.contents[panel.key]
        self.dialog(figure, "top")
        tick_reverse(figure.axis_dialog)
        turned = figure.contents[panel.key]
        self.assertEqual(shown(figure.axis_dialog)["reverse"], (True, False))
        self.assertEqual((turned.axes["top"].start, turned.axes["top"].end), (plain.axes["top"].end, plain.axes["top"].start))
        self.assertEqual(turned._pixels, plain._pixels.mirrored(True, False))
        self.assertNotEqual(bitmap(figure.laid, 100.0), before)
        self.assertFalse(window.viewer.plot.vb.xInverted())
        figure.undo()
        self.assertEqual(bitmap(figure.laid, 100.0), before)
        window.viewer.look.set_range("top", None, None, True)  # in the window
        figure.look_again(at_once=True)
        self.assertEqual(figure.contents[panel.key]._pixels, turned._pixels)

    def test_kept_with_the_experiment(self) -> None:
        graph, image = self.graph("C+", "C-"), self.image("map")
        graph.graph_look.set_range("bottom", 705.0, None, True)
        graph.graph_look.set_range("left", None, None, True)
        image.viewer.look.set_range("left", 0.5, 1.5, True)
        kept = graph.graph_look.state(), image.viewer.look.state()
        self.save_and_open()
        graph = next(iter(self.window.saved_profile_windows.values()))
        image = next(iter(self.window.stack_display_windows.values()))
        self.assertEqual((graph.graph_look.state(), image.viewer.look.state()), kept)
        view = graph.plot_widget.getViewBox()
        self.assertTrue(view.xInverted() and view.yInverted())
        self.assertAlmostEqual(view.viewRange()[0][0], 705.0)
        self.assertFalse(image.viewer.plot.vb.yInverted())
        np.testing.assert_allclose(image.viewer.plot.vb.viewRange()[1], [0.5, 1.5])


if __name__ == "__main__":
    unittest.main()
