"""The Axis dialog of images: single images, stacks, 4D data, the Slice viewer
and panels of a figure. Only the look changes, and an image nobody touched
looks as ever."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QElapsedTimer, QEventLoop, QPointF, QRectF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QInputDialog, QMenu

from pyathina.figure_export import FigureSettings
from pyathina.graph_axis import usual_size
from pyathina.graph_look import DEFAULTS_KEY
from pyathina.models import ImageStack
from pyathina.slice_viewer import SliceViewerWindow
from pyathina.stack_display import StackDisplayWindow
from tests.main_window_case import set_scaling
from tests.qt_cleanup import dispose
from tests.settled import differs, settle
from tests.test_axis_dialog import choose_in_menu, choose_side, double_click, drawn_numbers, leave, shown, type_in, type_over, type_size
from tests.test_figure_axes import PageAxesTestCase
from tests.test_figure_window import stack_of

LEFT = Qt.MouseButton.LeftButton


def picture(layers: int = 1, ny: int = 40, nx: int = 60) -> np.ndarray:
    return np.random.default_rng(3).random((layers, ny, nx))


def numbers_place(look, name: str) -> QPointF:
    """Between two numbers of an axis."""
    view = look.plot.vb.sceneBoundingRect()
    return {
        "top": QPointF(view.center().x() + 11, view.top() - 10),
        "bottom": QPointF(view.center().x() + 11, view.bottom() + 10),
        "left": QPointF(view.left() - 12, view.center().y() + 5),
        "right": QPointF(view.right() + 12, view.center().y() + 5),
    }[name]


def dialog_of(look, name: str):
    double_click(look, numbers_place(look, name))
    return look.dialog


def type_range(dialog, start: str, end: str) -> None:
    type_in(dialog, "from", start)
    type_in(dialog, "to", end)
    leave(dialog, "to")


class ImageAxesCase(unittest.TestCase):
    """One window of an image: x 0 to 5.9 µm, y 0 to 3.9 µm, edges half a pixel out."""

    WHOLE = ([-0.05, 5.95], [-0.05, 3.95])

    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        self.windows: list = []

    def tearDown(self) -> None:
        for window in self.windows:
            dispose(window)
        app_settings().remove(DEFAULTS_KEY)

    def shown(self, window, width: int = 640, height: int = 560):
        self.windows.append(window)
        window.show()
        window.resize(width, height)
        settle(60)
        return window

    def image(self, data=None, **kwargs) -> StackDisplayWindow:
        window = self.shown(StackDisplayWindow("fe", stack_of(picture() if data is None else data, **kwargs), "Fe", None))
        window.viewer.fit_image_tight()
        settle(20)
        return window

    def assert_seen(self, window, x=None, y=None) -> None:
        for seen, wanted in zip(window.viewer.plot.vb.viewRange(), (x, y)):
            if wanted is not None:
                np.testing.assert_allclose(seen, wanted, atol=1e-9)


class MouseTests(ImageAxesCase):
    def test_the_numbers_open_the_dialog(self) -> None:
        look = self.image().viewer.look
        dialog = dialog_of(look, "top")
        self.assertTrue(dialog.isVisible())
        self.assertEqual([dialog.cmb_axis.itemText(n) for n in range(dialog.cmb_axis.count())], ["Top", "Left", "All"])
        self.assertEqual([dialog.cmb_ticks.itemText(n) for n in range(dialog.cmb_ticks.count())], ["Outside", "No ticks"])
        self.assertFalse(dialog.chk_frame.isVisible())
        said = shown(dialog)
        self.assertEqual(said["title"], ("x (µm)", True))
        self.assertEqual((said["from"], said["to"], said["step"], said["decimals"]), (("-0.05", True), ("5.95", True), ("1", True), ("0", True)))
        self.assertEqual(said["ticks"], ("", True))
        self.assertEqual(dialog.cmb_ticks.placeholderText(), "Inside")  # what is seen, and cannot be chosen
        self.assertEqual(dialog.units[0].text(), "µm")
        dialog_of(look, "left")
        self.assertEqual((dialog.axis, shown(dialog)["title"][0], shown(dialog)["to"][0]), ("left", "y (µm)", "3.95"))

    def test_every_box(self) -> None:
        window = self.image()
        look = window.viewer.look
        top, dialog = look.axes["top"], dialog_of(look, "top")
        for key, text in (("title", "Position"), ("step", "2"), ("minor", "1"), ("decimals", "1")):
            type_in(dialog, key, text)
        type_size(look, "18", "top title", "top numbers")
        choose_side(dialog, "Outside")
        settle(40)
        self.assertEqual(drawn_numbers(top), ["0.0", "2.0", "4.0"])
        self.assertGreater(top.style["tickLength"], 0)
        self.assertIn("Position", top.label.toPlainText())
        self.assertIn("font-size:18pt", top.label.toHtml())
        self.assertEqual(look.axes["left"].own, {})
        choose_side(dialog, "No ticks")
        self.assertEqual(top.style["tickLength"], 0)
        # Only the look.
        self.assertEqual((top.labelText, window.stack.axis_label("x")), ("x (µm)", "x (µm)"))

    def test_a_title_is_typed_over_where_it_stands(self) -> None:
        look = self.image().viewer.look
        for name, letters in (("top", "k_{x} (\\mu)"), ("left", "10^{3} y")):
            axis = look.axes[name]
            double_click(look, axis.label.sceneBoundingRect().center())
            type_over(look, letters)
            self.assertEqual(axis.own, {"title": letters})
        self.assertEqual(look.axes["top"].label.toPlainText().strip(), "kx (µ)")
        double_click(look, look.axes["top"].label.sceneBoundingRect().center())
        type_over(look, "no", Qt.Key.Key_Escape)
        self.assertEqual(look.typed("top")["title"], "k_{x} (\\mu)")

    def test_right_click(self) -> None:
        look = self.image().viewer.look
        texts = [action.text() for action in look.plot.vb.menu.actions()]
        self.assertEqual(texts.index("Axis…"), texts.index("View All") + 1)
        self.assertNotIn("Legend", texts)
        choose_in_menu(look, "Axis…")
        self.assertTrue(look.dialog.isVisible())
        self.assertEqual(look.dialog.axis, "top")

    def test_the_drawing_tools_have_the_mouse(self) -> None:
        window = self.image()
        window.viewer.drawing_layer.set_active(True)
        double_click(window.viewer.look, numbers_place(window.viewer.look, "top"))
        self.assertIsNone(window.viewer.look.dialog)
        window.viewer.drawing_layer.set_active(False)


class RangeTests(ImageAxesCase):
    def test_x_and_y_are_free_and_every_way_back_goes_to_the_typed_range(self) -> None:
        window = self.image()
        viewer = window.viewer
        look, plot = viewer.look, viewer.plot.vb
        type_range(dialog_of(look, "top"), "1", "3")
        self.assert_seen(window, (1.0, 3.0), self.WHOLE[1])

        def zoom() -> None:
            viewer.marquee.set_marquee(QRectF(1.5, 1.0, 0.5, 0.5))
            viewer.marquee.expand()
            self.assert_seen(window, (1.5, 2.0), (1.0, 1.5))

        zoom()
        double_click(look, plot.sceneBoundingRect().center())
        self.assert_seen(window, (1.0, 3.0), self.WHOLE[1])
        zoom()
        window.activateWindow()
        viewer.setFocus()
        settle(30)
        QTest.keyClick(viewer, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        self.assert_seen(window, (1.0, 3.0), self.WHOLE[1])
        zoom()
        viewer.plot.autoBtnClicked()
        self.assert_seen(window, (1.0, 3.0), self.WHOLE[1])
        zoom()
        choose_in_menu(look, "View All")
        self.assert_seen(window, (1.0, 3.0))
        # The zoom of the other axis stays, and an emptied box is the whole image.
        zoom()
        type_range(look.dialog, "", "")
        self.assert_seen(window, self.WHOLE[0], (1.0, 1.5))
        viewer.marquee.autoscale()
        self.assert_seen(window, *self.WHOLE)

    def test_the_numbers_of_the_axis_whichever_way(self) -> None:
        window = self.image()
        look = window.viewer.look
        type_range(dialog_of(look, "left"), "3", "1")
        self.assert_seen(window, self.WHOLE[0], (1.0, 3.0))
        said = shown(look.dialog)
        self.assertEqual((said["from"][0], said["to"][0], said["reverse"]), ("1", "3", (True, False)))
        self.assertFalse(window.viewer.plot.vb.yInverted())  # the image is turned over
        type_in(look.dialog, "from", "")
        self.assert_seen(window, None, (-0.05, 3.0))
        type_in(look.dialog, "to", "-7")  # nothing of the image: as if none
        self.assertEqual(window.viewer.zoomed_area(), None)
        falling = ImageStack(picture(), name="Co").with_linear_axis_ranges(x_range=(9.0, -2.8), y_range=(740.0, 701.0))
        window = self.shown(StackDisplayWindow("co", falling, "Co", None))
        look = window.viewer.look
        said = shown(dialog_of(look, "left"))
        self.assertEqual((said["from"][0], said["to"][0]), ("700.5", "740.5"))
        type_range(look.dialog, "710", "720")
        type_range(dialog_of(look, "top"), "5", "-1")
        self.assert_seen(window, (-1.0, 5.0), (710.0, 720.0))

    def test_the_first_pixel_of_a_large_image(self) -> None:
        look = self.image(np.zeros((1, 4, 900)), step=1.0).viewer.look
        said = shown(dialog_of(look, "top"))
        self.assertEqual((said["from"][0], said["to"][0]), ("0", "900"))  # it was "-0"

    def test_with_square_pixels(self) -> None:
        window = self.image()
        look, vb = window.viewer.look, window.viewer.plot.vb

        def square() -> None:
            (x0, x1), (y0, y1) = vb.viewRange()
            self.assertAlmostEqual((x1 - x0) / vb.width(), (y1 - y0) / vb.height(), places=6)

        window.chk_lock_aspect.setChecked(True)
        type_range(dialog_of(look, "top"), "1", "2")
        settle(60)
        self.assert_seen(window, (1.0, 2.0))
        square()
        self.assertAlmostEqual(np.mean(vb.viewRange()[1]), 1.95)
        type_size(look, "24", "top title", "top numbers")  # its room is taken from the plot
        settle(60)
        self.assert_seen(window, (1.0, 2.0))
        # Both typed: all of both, and more along one of them.
        type_range(dialog_of(look, "left"), "1", "3")
        settle(60)
        (x0, x1), (y0, y1) = vb.viewRange()
        self.assertTrue(x0 < 1.0 and x1 > 2.0)
        self.assertAlmostEqual(y0, 1.0)
        self.assertAlmostEqual(y1, 3.0)
        square()
        # Off and on again: the typed ranges, and with one of them that one.
        window.chk_lock_aspect.setChecked(False)
        self.assert_seen(window, (1.0, 2.0), (1.0, 3.0))
        type_range(look.dialog, "", "")
        self.assert_seen(window, (1.0, 2.0), self.WHOLE[1])
        window.chk_lock_aspect.setChecked(True)
        settle(60)
        self.assert_seen(window, (1.0, 2.0))
        square()

    def test_the_plot_is_not_painted_without_end(self) -> None:
        """Wide and narrow numbers with square pixels (see
        ImageAxisItem._updateMaxTextSize)."""
        window = self.image(np.zeros((1, 5, 5)), step=1.0)
        paints, plain = [0], pg.GraphicsView.paintEvent

        def paint(view, event) -> None:
            paints[0] += 1
            plain(view, event)

        def run(milliseconds: int) -> None:
            clock = QElapsedTimer()
            clock.start()
            while clock.elapsed() < milliseconds:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 5)

        look = window.viewer.look
        window.chk_lock_aspect.setChecked(True)
        with patch.object(pg.GraphicsView, "paintEvent", paint):
            for typed in ({"minor": 1}, {"from": 0.0}, {"to": 4.0}, {"decimals": 1}, {"from": 0.5, "to": 3.2, "numbers_style": {"size": 20.0}}):
                look.automatic("left")
                look.set("left", "numbers_style", None)
                for key, value in typed.items():
                    look.set("left", key, value)
                for tight in (True, False):
                    window.chk_tight_area.setChecked(tight)
                    for width in range(429, 445, 3):  # (without the guard here)
                        window.resize(width, 469)
                        run(30)
                        paints[0] = 0
                        run(30)
                        with self.subTest(typed=typed, tight=tight, width=width):
                            self.assertLess(paints[0], 6)
                    if len(typed) == 3 and not tight:
                        window.viewer.fit_image_tight()
                        run(30)
                        self.assert_seen(window, None, (typed["from"], typed["to"]))


class LookTests(ImageAxesCase):
    def test_all_automatic_is_as_before_to_the_pixel(self) -> None:
        window = self.image()
        window.viewer.plot.hideButtons()  # (the A shows while the mouse is there)
        settle(20)
        before, look = window.viewer.grab().toImage(), window.viewer.look
        for name in look.axes:
            dialog = dialog_of(look, name)
            for key, text in (("title", "typed"), ("from", "1"), ("step", "0.7"), ("minor", "2"), ("decimals", "3")):
                type_in(dialog, key, text)
            type_size(look, "20", f"{name} title", f"{name} numbers")
            choose_side(dialog, "Outside")
        settle(60)
        self.assertNotEqual(window.viewer.grab().toImage(), before)
        for name in look.axes:
            dialog.show_axis(name)
            QTest.mouseClick(dialog.btn_automatic, LEFT)
        look.open_text_dialog("all")
        QTest.mouseClick(look.text_dialog.btn_automatic, LEFT)
        settle(60)
        self.assertEqual(look.state(), {})
        self.assertEqual(differs(window.viewer, before), "")

    def test_layers_share_it(self) -> None:
        window = self.image(picture(5))
        look = window.viewer.look
        type_range(dialog_of(look, "top"), "1", "3")
        type_in(look.dialog, "title", "Position")
        window.set_frame(3)
        self.assert_seen(window, (1.0, 3.0), self.WHOLE[1])
        self.assertEqual(look.typed("top")["title"], "Position")

    def test_save_default(self) -> None:
        look = self.image().viewer.look
        dialog = dialog_of(look, "top")
        for key, text in (("title", "mine"), ("from", "1"), ("step", "2"), ("minor", "1"), ("decimals", "2")):
            type_in(dialog, key, text)
        type_size(look, "15", "top title", "top numbers")
        QTest.mouseClick(dialog.btn_default, LEFT)
        style = {"minor": 1, "decimals": 2, "title_style": {"size": 15.0}, "numbers_style": {"size": 15.0}}
        self.assertEqual(self.image().viewer.look.state()["typed"], {
            "top": {**style, "of": ["x (µm)", -0.05, 5.95]}
        })
        # The Slice viewer has x at the bottom.
        cuts = self.shown(SliceViewerWindow("co", stack_of(picture(8), name="Co"), name="Co"), 1100, 480)
        self.assertEqual(cuts.views["z"].look.axes["bottom"].own, style)

    def test_copy_and_export(self) -> None:
        window = self.image()
        look = window.viewer.look
        copied = window._render_displayed_image(1600)
        dialog = dialog_of(look, "top")
        for key, text in (("title", "Position"), ("step", "2"), ("decimals", "2")):
            type_in(dialog, key, text)
        type_size(look, "20", "top title", "top numbers")
        settle(40)
        self.assertNotEqual(window._render_displayed_image(1600), copied)
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("PNG", "TIFF", "JPEG", "PDF", "SVG"):
                path, _layout = window.write_figure(Path(folder) / f"a.{kind.lower()}", FigureSettings(kind, 300.0, 240.0, False, 150.0))
                self.assertGreater(path.stat().st_size, 1000)
            drawn = path.read_text(encoding="utf-8")
            for word in ("Position", "2.00", "4.00", "y (µm)"):
                self.assertIn(word, drawn)
            self.assertNotIn("x (µm)", drawn)
            points = 72.0 / window.logicalDpiX()
            sizes = {round(points * float(size), 2) for size in re.findall(r'font-size="([\d.]+)"', drawn)}
            self.assertEqual(max(sizes), 20.0)
            # A size chosen in Export graphics is that of all.
            path, _layout = window.write_figure(Path(folder) / "b.svg", FigureSettings("SVG", 300.0, 240.0, False, 150.0, 8.0))
            sizes = {round(points * float(size), 2) for size in re.findall(r'font-size="([\d.]+)"', path.read_text(encoding="utf-8"))}
        self.assertEqual(max(sizes - {usual_size()}), 8.0)
        self.assertIn("font-size:20pt", look.axes["top"].label.toHtml())  # the window as before


class SliceViewerTests(ImageAxesCase):
    def test_the_three_views(self) -> None:
        window = self.shown(SliceViewerWindow("co", stack_of(picture(8), name="Co"), name="Co"), 1100, 480)
        views = window.views
        self.assertEqual({axis: list(view.look.axes) for axis, view in views.items()}, {
            "y": ["bottom", "left"], "x": ["bottom"], "z": ["bottom", "right"],
        })
        for axis, view in views.items():
            for name in view.look.axes:
                with self.subTest(view=axis, axis=name):
                    self.assertEqual(dialog_of(view.look, name).axis, name)
        right = views["z"].look
        type_range(dialog_of(right, "right"), "1", "2")
        np.testing.assert_allclose(views["x"].box.viewRange()[0], (1.0, 2.0))  # the same axis there
        views["y"].box.setRange(xRange=(2.0, 3.0), yRange=(2.0, 3.0), padding=0.0)
        window.show_everything()
        np.testing.assert_allclose(views["z"].box.viewRange(), (self.WHOLE[0], (1.0, 2.0)))
        np.testing.assert_allclose(views["y"].box.viewRange(), (self.WHOLE[0], (-0.5, 7.5)))
        double_click(right, right.axes["right"].label.sceneBoundingRect().center())
        type_over(right, "k_{y}")
        self.assertEqual(right.axes["right"].label.toPlainText().strip(), "ky")
        # Other axes: as in a new viewer.
        window._take_stack(stack_of(picture(8), name="Co", step=0.2), "Co")
        self.assertEqual(right.state(), {})

    def test_the_docked_profiles_lie_beside_their_rows(self) -> None:
        """The numbers had more room beside the view than beside the docked
        curve, which lay up to 42 pixels beside its rows."""
        window = self.shown(SliceViewerWindow("co", stack_of(picture(8), name="Co"), name="Co"), 1100, 480)
        for axis, view in window.views.items():
            view.look.set("bottom", "decimals", 1)
            view.btn_profile.click()
            for size in (None, 20.0):
                for name in view.look.axes:
                    style = {"size": size} if size else {}
                    view.look.put_styles({f"{name} title": style, f"{name} numbers": style})
                settle(60)
                with self.subTest(view=axis, size=size):
                    image, top, side = (one.sceneBoundingRect() for one in (view.box, view.top.vb, view.dock_side.vb))
                    np.testing.assert_allclose((top.left(), top.right()), (image.left(), image.right()), atol=0.5)
                    np.testing.assert_allclose((side.top(), side.bottom()), (image.top(), image.bottom()), atol=0.5)
                    np.testing.assert_allclose(view.dock_side.vb.viewRange()[1], view.box.viewRange()[1])
                    if view.side is not None:  # long numbers do not reach the title
                        value = view.look.axes[view.side]
                        value.look.set(view.side, "decimals", 4)
                        settle(60)
                        self.assertGreaterEqual(value.width(), value.textWidth + 0.8 * value.label.boundingRect().height())

    def test_the_menu_of_a_view(self) -> None:
        window = self.shown(SliceViewerWindow("co", stack_of(picture(8), name="Co"), name="Co"), 1100, 480)
        with patch.object(QMenu, "exec", lambda menu, _where: next(one for one in menu.actions() if one.text() == "Axis…").trigger()):
            window._view_menu(window.views["x"], None)
        self.assertTrue(window.views["x"].look.dialog.isVisible())
        with patch.object(QMenu, "exec", lambda menu, _where: next(one for one in menu.actions() if one.text() == "Text…").trigger()):
            window._view_menu(window.views["x"], None)
        self.assertTrue(window.views["x"].look.text_dialog.isVisible())


class KeptTests(PageAxesTestCase):
    """In the program: other axes, experiments, saved graphs, figures."""

    CLEAR_SETTINGS = ("figure", "export")
    TYPED = {"title": "Position", "from": 0.5, "to": 1.5, "step": 0.25, "ticks": "outside", "decimals": 2, "numbers_style": {"size": 14.0}}

    def typed_image(self, data=None):
        window = self.image("Fe", data)
        for key, value in self.TYPED.items():
            window.viewer.look.set("top", key, value)
        window.viewer.look.set("left", "title", "y_{0}")
        self.app.processEvents()
        return window

    def assert_forgotten(self, window) -> None:
        self.assertEqual(window.viewer.look.state(), {})
        self.assertIsNone(window.viewer.zoomed_area())

    def test_other_axes_forget_it(self) -> None:
        def rescaled(window) -> None:
            set_scaling(self.window, self.item_of(window), (0.0, 46.0), (0.0, 46.0))

        def turned_round(window) -> None:  # the same numbers, from high to low
            set_scaling(self.window, self.item_of(window), (2.3, 0.0), (2.3, 0.0))

        def other_unit(window) -> None:
            set_scaling(self.window, self.item_of(window), None, None, unit="nm")

        def cropped(window) -> None:
            item = self.item_of(window)
            part = ImageStack.from_xarray(item.stack.data_array.isel(x=slice(4, None), y=slice(0, 11)), name="Fe")
            self.window._refresh_views_of_item(self.window.experiment.update_stack(item.item_id, part, update_name=False))

        def swapped(window) -> None:  # of a square image, whose numbers stay
            self.window._set_active_window(window.item_id, window)
            with patch.object(QInputDialog, "getItem", return_value=("YXZ", True)):
                self.window.rotate_active_axes()

        for change in (rescaled, turned_round, other_unit, cropped, swapped):
            with self.subTest(change.__name__):
                window = self.typed_image()
                self.assertIsNotNone(window.viewer.zoomed_area())
                change(window)
                self.assert_forgotten(window)

    def test_another_operation_leaves_it(self) -> None:
        window = self.typed_image()
        item = self.item_of(window)
        brighter = ImageStack.from_xarray(item.stack.data_array.copy(data=2.0 * item.stack.data), name="Fe")
        self.window._refresh_views_of_item(self.window.experiment.update_stack(item.item_id, brighter, update_name=False))
        self.assertEqual(window.viewer.look.axes["top"].own, self.TYPED)
        np.testing.assert_allclose(window.viewer.plot.vb.viewRange()[0], (0.5, 1.5))

    def test_chunks_share_it(self) -> None:
        window = self.typed_image(self.rng.random((3, 2, 24, 24)))
        self.window.set_item_chunk(window.item_id, 2)
        self.assertEqual(window.viewer.look.axes["top"].own, self.TYPED)

    def test_with_the_experiment(self) -> None:
        window = self.typed_image()
        second = self.window.display_experiment_item(window.item_id)
        self.assertIsNot(second, window)
        self.assertEqual(second.viewer.look.state(), {})  # each window has its own
        second.viewer.look.set("left", "decimals", 3)
        self.save_and_open()
        windows = [window for _key, window in self.window._all_stack_display_entries()]
        looks = [tuple(axis.own for axis in window.viewer.look.axes.values()) for window in windows]
        self.assertIn((self.TYPED, {"title": "y_{0}"}), looks)
        self.assertIn(({}, {"decimals": 3}), looks)

    def test_a_change_of_the_look_is_one_to_save(self) -> None:
        window = self.image("Fe")
        self.window._mark_experiment_clean()
        window.viewer.look.set("top", "decimals", 2)
        self.assertTrue(self._wait_until(self.window.isWindowModified))

    def test_a_saved_graph(self) -> None:
        window = self.typed_image()
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="mine"):
            self.window.save_graph(window)
        window.close()
        again = self.window.recreate_saved_graph("mine")
        self.assertEqual(again.viewer.look.axes["top"].own, self.TYPED)
        np.testing.assert_allclose(again.viewer.plot.vb.viewRange()[0], (0.5, 1.5))
        again.close()
        set_scaling(self.window, self.item_of(again), (0.0, 46.0), None)
        again = self.window.recreate_saved_graph("mine")
        self.assertEqual(again.viewer.look.axes["top"].own, {})
        self.assertEqual(again.viewer.look.axes["left"].own, {"title": "y_{0}"})
        np.testing.assert_allclose(again.viewer.plot.vb.viewRange()[0], (10.0, 30.0))  # the same pixels

    def test_a_figure(self) -> None:
        window = self.typed_image()
        figure = self.still(self.figure())
        panel = figure.page.panels()[0]
        self.assertNotIn("Position", self.texts(figure))  # a scale bar
        figure.do(lambda: setattr(panel, "scale", "axes"))
        self.assertIn("Position", self.texts(figure))
        self.assertEqual(self.numbers(figure, "top"), {"0.50": 0.5, "0.75": 0.75, "1.00": 1.0, "1.25": 1.25, "1.50": 1.5})
        dialog = self.dialog(figure, "top")
        self.assertEqual([dialog.cmb_axis.itemText(n) for n in range(dialog.cmb_axis.count())], ["Top", "Left", "All"])
        self.assertEqual([dialog.cmb_ticks.itemText(n) for n in range(dialog.cmb_ticks.count())], ["Outside", "No ticks"])
        self.assertNotIn("size", dialog.edits)
        self.assertEqual({key: text for key, (text, _gray) in shown(dialog).items()}, {
            "title": "Position", "from": "0.5", "to": "1.5", "step": "0.25", "minor": "3", "decimals": "2", "ticks": "Outside",
            "reverse": False, "labels": "Numbers and title",
        })
        type_in(dialog, "step", "0.5")
        type_in(dialog, "to", "2")
        leave(dialog, "to")
        self.assertEqual(self.numbers(figure, "top"), {"0.50": 0.5, "1.00": 1.0, "1.50": 1.5, "2.00": 2.0})
        self.assertEqual(window.viewer.look.axes["top"].own, self.TYPED)  # what the page has is not in it
        choose_side(dialog, "No ticks")
        self.assertEqual(figure.contents[panel.key].axes["top"].tick, 0.0)
        self.save_and_open()
        figure = next(iter(self.window.figure_windows.values()))
        self.assertEqual(self.numbers(figure, "top"), {"0.50": 0.5, "1.00": 1.0, "1.50": 1.5, "2.00": 2.0})
        self.dialog(self.still(figure), "left")
        said = shown(figure.axis_dialog)
        self.assertEqual((said["title"][0], said["from"][0], said["to"][0], said["ticks"]), ("y_{0}", "-0.05", "2.35", ("Outside", True)))
        QTest.mouseClick(figure.axis_dialog.btn_automatic, LEFT)
        self.assertIn("y (µm)", self.texts(figure))


if __name__ == "__main__":
    unittest.main()
