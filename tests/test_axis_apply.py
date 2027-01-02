"""Autoscale, Cancel and Apply of the Axis dialog: the graph follows at once,
Cancel puts all of it back, Apply keeps it."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest

from pyathina.profile_style import CurvePlace
from tests.settled import settle
from tests.test_axis_dialog import choose_side, type_in
from tests.test_axis_dialog_images import ImageAxesCase
from tests.test_figure_axes import PageAxesTestCase
from tests.test_right_axis import XMCD, RightCase

LEFT = Qt.MouseButton.LeftButton


def tick(box) -> None:
    QTest.mouseClick(box, LEFT, pos=QPoint(8, box.height() // 2))


def scale(dialog, log: bool) -> None:
    box = dialog.cmb_scale
    box.setCurrentIndex(box.findData(log))
    box.activated.emit(box.currentIndex())


def ranges(look) -> np.ndarray:
    return np.array([look.view_of(name).viewRange()[0 if look.axes[name].level else 1] for name in look.axis_names()])


def all_of(look) -> tuple:
    """What an axis has and how it is drawn, without what is seen of it."""
    return (
        {name: dict(axis.own) for name, axis in look.axes.items()}, look.framed(),
        [look.turned(name) for name in look.axis_names()], [look.axes[name].logMode for name in look.axis_names()],
    )


class CancelTests(RightCase):
    STEPS = {
        "title": lambda dialog: type_in(dialog, "title", "E - E0"),
        "from": lambda dialog: type_in(dialog, "from", "1"),
        "to": lambda dialog: type_in(dialog, "to", "705"),
        "step": lambda dialog: type_in(dialog, "step", "7"),
        "minor": lambda dialog: type_in(dialog, "minor", "1"),
        "decimals": lambda dialog: type_in(dialog, "decimals", "3"),
        "reverse": lambda dialog: tick(dialog.chk_reverse),
        "log": lambda dialog: scale(dialog, True),
        "ticks": lambda dialog: choose_side(dialog, "No ticks"),
        "grid": lambda dialog: tick(dialog.chk_grid),
        "frame": lambda dialog: tick(dialog.chk_frame),
        "autoscale": lambda dialog: QTest.mouseClick(dialog.btn_autoscale, LEFT),
        "automatic": lambda dialog: QTest.mouseClick(dialog.btn_automatic, LEFT),
    }

    def prepared(self):
        """Two curves, a right axis, and a look and a zoom of its own."""
        window = self.two()
        look = window.graph_look
        look.set("bottom", "title", "E (eV)")
        look.set("bottom", "from", 700.0)
        look.set_reverse("left", True)
        look.set("right", "decimals", 2)
        look.set("left", "title_style", {"bold": True})
        look.set_frame(True)
        window.plot_widget.getViewBox().setRange(xRange=(704.0, 711.0), yRange=(0.4, 0.9), padding=0.0)
        window.right_axis.view.setRange(yRange=(-50.0, 40.0), padding=0.0)
        settle(30)
        return window, look

    def test_each_change_is_seen_at_once_and_cancel_puts_it_back(self) -> None:
        window, look = self.prepared()
        before, seen = all_of(look), ranges(look)
        for axis in ("bottom", "left", "right", "all"):
            for name, change in self.STEPS.items():
                if axis == "all" and name in ("title", "from", "to", "step", "reverse"):
                    continue  # (gray there)
                with self.subTest(axis=axis, change=name):
                    look.open_dialog(axis)
                    dialog = look.dialog
                    self.assertFalse(dialog.btn_apply.isEnabled())
                    change(dialog)
                    settle(5)
                    self.assertTrue(dialog.btn_apply.isEnabled())
                    self.assertFalse(all_of(look) == before and np.allclose(ranges(look), seen))
                    QTest.mouseClick(dialog.btn_cancel, LEFT)
                    self.assertFalse(dialog.isVisible())
                    settle(5)
                    self.assertEqual(all_of(look), before)
                    np.testing.assert_allclose(ranges(look), seen, rtol=1e-9)

    def test_cancel_puts_all_axes_back_and_apply_keeps_what_was_before(self) -> None:
        window, look = self.prepared()
        look.open_dialog("bottom")
        dialog = look.dialog
        type_in(dialog, "title", "Energy")
        dialog.show_axis("right")
        type_in(dialog, "from", "-10")
        QTest.mouseClick(dialog.btn_apply, LEFT)
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.btn_apply.isEnabled())
        kept, seen = all_of(look), ranges(look)
        self.assertEqual((kept[0]["bottom"]["title"], kept[0]["right"]["from"]), ("Energy", -10.0))
        for axis in ("left", "bottom", "right"):
            dialog.show_axis(axis)
            type_in(dialog, "title", "another")
            type_in(dialog, "to", "3")
        scale(dialog, True)
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertFalse(dialog.isVisible())
        self.assertEqual(all_of(look), kept)
        np.testing.assert_allclose(ranges(look), seen, rtol=1e-9)

    def test_enter_applies_and_the_close_button_of_the_window_cancels(self) -> None:
        look = self.saved().graph_look
        look.open_dialog("bottom")
        dialog = look.dialog
        type_in(dialog, "title", "Energy")
        QTest.keyClick(dialog.edits["title"], Qt.Key.Key_Return)
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.btn_apply.isEnabled())
        type_in(dialog, "title", "Energy of the light")
        dialog.close()
        self.assertEqual(look.axes["bottom"].own, {"title": "Energy"})

    def test_cancel_leaves_what_was_not_done_here(self) -> None:
        window, look = self.prepared()
        look.open_dialog("bottom")
        type_in(look.dialog, "title", "Energy")
        window.plot_widget.getViewBox().setRange(xRange=(706.0, 709.0), padding=0.0)
        look.set("bottom", "title_style", {"italic": True})
        look.set_title("Fe")
        QTest.mouseClick(look.dialog.btn_cancel, LEFT)
        np.testing.assert_allclose(ranges(look)[look.axis_names().index("bottom")], [706.0, 709.0])
        self.assertEqual(look.axes["bottom"].own, {"title": "E (eV)", "from": 700.0, "title_style": {"italic": True}})
        self.assertEqual(look.title, "Fe")

    def test_closing_the_graph_keeps_what_is_seen(self) -> None:
        window, look = self.prepared()
        look.open_dialog("bottom")
        type_in(look.dialog, "title", "Energy")
        window.close()
        self.assertEqual(look.axes["bottom"].own["title"], "Energy")

    def test_nothing_comes_back_to_an_axis_of_something_else(self) -> None:
        window, look = self.prepared()
        look.open_dialog("bottom")
        type_in(look.dialog, "to", "712")
        window.plot_widget.getPlotItem().ctrl.fftCheck.setChecked(True)  # Show as > Fourier Transform
        settle(20)
        seen = ranges(look)
        QTest.mouseClick(look.dialog.btn_cancel, LEFT)
        self.assertEqual(look.axes["bottom"].own.keys() & {"from", "to"}, set())
        np.testing.assert_allclose(ranges(look), seen)


class AutoscaleTests(RightCase):
    def test_a_multiplied_curve_comes_back_into_view(self) -> None:
        window = self.two()
        look = window.graph_look
        window.place_curve("dropped:0", CurvePlace(y_multiplier=40.0))
        settle(20)
        left, right = ranges(look)[look.axis_names().index("left")], look.view_of("right")
        drawn = 40.0 * XMCD
        look.open_dialog("right")
        QTest.mouseClick(look.dialog.btn_autoscale, LEFT)
        low, high = right.viewRange()[1]
        self.assertTrue(low <= drawn.min() and high >= drawn.max(), (low, high, drawn.min(), drawn.max()))
        self.assertLess(high - low, 1.3 * np.ptp(drawn))
        np.testing.assert_allclose(ranges(look)[look.axis_names().index("left")], left)

    def test_it_takes_the_place_of_a_typed_range_and_keeps_reverse(self) -> None:
        window = self.two()
        look = window.graph_look
        whole = ranges(look)
        for axis in look.axis_names():
            look.open_dialog(axis)
            tick(look.dialog.chk_reverse)
            type_in(look.dialog, "from", "0.5")
            QTest.mouseClick(look.dialog.btn_autoscale, LEFT)
            self.assertEqual(look.axes[axis].own, {"reverse": True})
        np.testing.assert_allclose(ranges(look), whole, rtol=0.01)  # (the margin depends on the room for the numbers)
        look.dialog.show_axis("all")
        for axis in look.axis_names():
            look.set(axis, "to", 1.0)
        QTest.mouseClick(look.dialog.btn_autoscale, LEFT)
        np.testing.assert_allclose(ranges(look), whole, rtol=0.01)


class ImageTests(ImageAxesCase):
    def test_cancel_and_autoscale_of_an_image(self) -> None:
        for zoomed in (False, True):
            with self.subTest(zoomed=zoomed):
                window = self.image()
                look = window.viewer.look
                if zoomed:
                    look.plot.vb.setRange(xRange=(1.0, 2.0), yRange=(1.0, 2.0), padding=0.0)
                    settle(20)
                before, seen = all_of(look), ranges(look)
                for change in ("title", "from", "reverse", "decimals", "autoscale"):
                    look.open_dialog("top")
                    {**CancelTests.STEPS, "from": lambda dialog: type_in(dialog, "from", "2")}[change](look.dialog)
                    settle(20)
                    QTest.mouseClick(look.dialog.btn_cancel, LEFT)
                    settle(20)
                    self.assertEqual(all_of(look), before, change)
                    np.testing.assert_allclose(ranges(look), seen, atol=0.02, err_msg=change)
                look.open_dialog("top")
                type_in(look.dialog, "from", "2")
                look.dialog.show_axis("all")
                QTest.mouseClick(look.dialog.btn_autoscale, LEFT)
                QTest.mouseClick(look.dialog.btn_apply, LEFT)
                self.assertTrue(look.at_home())


class PageTests(PageAxesTestCase):
    def test_cancel_on_a_page(self) -> None:
        _graph, figure = self.dressed()
        dialog = self.dialog(figure)
        before = figure.page.record()
        for change in (*CancelTests.STEPS, "left title"):
            if change in ("log", "autoscale"):
                continue  # (those of the window)
            with self.subTest(change=change):
                dialog = self.dialog(figure, axis="left" if change == "left title" else "bottom")
                CancelTests.STEPS[change.split()[-1]](dialog)
                self.assertTrue(dialog.btn_apply.isEnabled())
                QTest.mouseClick(dialog.btn_cancel, LEFT)
                self.assertFalse(dialog.isVisible())
                self.assertEqual(figure.page.record(), before)
        dialog = self.dialog(figure)
        type_in(dialog, "title", "Energy")
        QTest.mouseClick(dialog.btn_apply, LEFT)
        QTest.mouseClick(dialog.btn_cancel, LEFT)
        panel = figure.laid.panels[0].panel
        self.assertEqual(panel.words, {"bottom": "Energy"})
        figure.undo()
        self.assertEqual(figure.laid.panels[0].panel.words, {})


if __name__ == "__main__":
    unittest.main()
