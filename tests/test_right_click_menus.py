"""The three right-click menus of a graph, by real clicks: on a curve, on an
axis and beside both."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import plot_options
from tests.settled import settle
from tests.test_axis_dialog import CO, ENERGY, FE, choose_of_axis, choose_side, grid_box, on_screen, tick_grid
from tests.test_right_axis import LEFT, RIGHT, XMCD, RightCase, in_scene


def shown_entries(menu) -> list[str]:
    return [action.text() for action in menu.actions() if action.isVisible() and not action.isSeparator()]


class MenuCase(RightCase):
    def open_at(self, window, scene_pos):
        QTest.mouseClick(window.plot_widget.viewport(), RIGHT, pos=on_screen(window.graph_look, scene_pos))
        settle(30)
        return QApplication.activePopupWidget()

    def on(self, window, target: str, at: int = 90):
        x, y = window._profile_graph_curve_for_target(target).getOriginalDataset()
        return in_scene(window, target, x[at], y[at])

    def beside(self, window):
        """A place of the plot with no curve."""
        area = window.plot_widget.getViewBox().sceneBoundingRect()
        for x in np.linspace(0.1, 0.9, 17):
            for y in np.linspace(0.1, 0.9, 17):
                place = area.topLeft() + QPointF(round(x * area.width()), round(y * area.height()))
                if not window.curve_at(place) and not window.legend.sceneBoundingRect().contains(place):
                    return place
        self.fail("no free place")

    def choose_show_as(self, window, text: str) -> None:
        menu = self.open_at(window, self.beside(window))
        entry = next(action for action in menu.actions() if action.text() == "Show as")
        entry.menu().popup(menu.mapToGlobal(QPoint(5, 5)))
        settle(20)
        one = next(action for action in entry.menu().actions() if action.text() == text)
        QTest.mouseClick(entry.menu(), LEFT, pos=entry.menu().actionGeometry(one).center())
        menu.close()
        settle(40)


class MenuTests(MenuCase):
    def test_what_is_under_the_mouse(self) -> None:
        window = self.two()
        places = {
            "curve": self.on(window, "dropped:0"),
            "axis": window.plot_widget.getPlotItem().mapRectToScene(window.right_axis.axis.geometry()).center(),
            "plot": self.beside(window),
        }
        found = {}
        for name, place in places.items():
            menu = self.open_at(window, place)
            found[name] = shown_entries(menu)
            menu.close()
        self.assertEqual(
            found["curve"], ["Curves…", "Text…", "Move to Left Axis", "Bring to Front", "Send to Back", "Hide"]
        )
        self.assertEqual(found["axis"], ["Axis…", "Text…", "Log", "Grid", "Reverse"])
        self.assertEqual(found["plot"], [
            "Autoscale", "Previous view", "View All", "Axis…", "Curves…", "Text…", "Title", "Legend", "Show as", "Copy values", "Export…",
        ])

    def test_an_axis(self) -> None:
        window = self.two()
        window.remove_dropped_profile(0)
        window.add_dropped_profile("m", "high", ENERGY, 50.0 * FE, unit="eV")
        window.move_to_axis(["dropped:0"], "right")
        settle(40)
        look, axes = window.graph_look, window.graph_look.axes
        for name in ("right", "left", "bottom"):
            for text, on in (
                ("Log", lambda name=name: axes[name].logMode), ("Grid", lambda name=name: axes[name].side() == "grid"),
                ("Reverse", lambda name=name: look.turned(name)[0]),
            ):
                others = [other for other in ("right", "left", "bottom") if other != name]
                before = [(axes[other].logMode, axes[other].side(), look.turned(other)) for other in others]
                with self.subTest(axis=name, entry=text):
                    self.assertFalse(choose_of_axis(look, name, text))
                    self.assertTrue(on())
                    self.assertEqual(before, [(axes[other].logMode, axes[other].side(), look.turned(other)) for other in others])
                    # What is drawn is at the numbers of its axis.
                    for target, values in (("main", FE), ("dropped:0", 50.0 * FE)):
                        curve = window._profile_graph_curve_for_target(target)
                        place = curve.mapToScene(*[float(part[60]) for part in curve.getData()])
                        there = in_scene(window, target, ENERGY[60], values[60])
                        self.assertLess(abs(place.x() - there.x()) + abs(place.y() - there.y()), 0.01)
                    self.assertTrue(choose_of_axis(look, name, text))
                    self.assertFalse(on())
        self.assertEqual([axes[name].own for name in axes], [{}, {}, {}])

    def test_one_over_the_other(self) -> None:
        window = self.saved()
        window.remove_dropped_profile(0)
        for name, part in (("a", 1.5), ("b", 2.0)):
            window.add_dropped_profile(name, name, ENERGY, part * FE, unit="eV")
        window.autoscale()
        settle(40)
        names = lambda: [target for target in window.curves_upwards()]  # noqa: E731
        self.assertEqual(names(), ["main", "dropped:0", "dropped:1"])
        self.menu_entry(window, self.on(window, "main"), "Bring to Front")
        self.assertEqual(names(), ["dropped:0", "dropped:1", "main"])
        view = window.plot_widget.getViewBox()
        drawn = [item for item in view.childGroup.childItems() if item in window.plot_widget.getPlotItem().curves]
        self.assertIs(drawn[-1], window.curve)
        # A click where two cross takes the one that is seen.
        cross = self.on(window, "main")
        self.assertEqual(window.curve_at(cross), "main")
        self.menu_entry(window, cross, "Send to Back")
        self.assertEqual(names(), ["main", "dropped:0", "dropped:1"])
        # Those of the right axis are under the others, until one is brought to the front.
        window.move_to_axis(["dropped:0"], "right")
        settle(20)
        self.assertLess(window.right_axis.view.zValue(), 0)
        self.menu_entry(window, self.on(window, "dropped:0", 30), "Bring to Front")
        self.assertGreater(window.right_axis.view.zValue(), 0)
        kept = window.profile_curve_style_state("dropped:0")
        self.assertEqual(kept["layer"], 1)
        window.set_profile_curve_style_state("dropped:0", {**kept, "layer": "no number"})
        self.assertNotIn("layer", window.profile_curve_style_state("dropped:0"))

    def test_hide_and_show_again(self) -> None:
        window = self.two()
        self.menu_entry(window, self.on(window, "dropped:0"), "Hide")
        self.assertFalse(window.curve_shown("dropped:0"))
        self.assertTrue(window.right_axis.axis.isVisible())  # its axis stays
        window.show_curves_dialog("dropped:0")
        box = window.curves_dialog.chk_show
        QTest.mouseClick(box, LEFT, pos=QPoint(8, box.height() // 2))
        self.assertTrue(window.curve_shown("dropped:0"))

    def test_show_as_is_one_or_the_other(self) -> None:
        window = self.two(moved=False)
        plot = window.plot_widget.getPlotItem()
        for text, mode in plot_options.SHOWN_AS.items():
            if mode is None:
                continue
            self.choose_show_as(window, text)
            self.assertEqual(plot_options.shown_as(plot), [text])
            modes = {**dict.fromkeys(plot_options.modes_on(plot), False), mode: True}
            np.testing.assert_allclose(window.curve.getData()[1], plot_options.transformed(ENERGY, FE, modes)[1])
        self.choose_show_as(window, "Data")
        np.testing.assert_array_equal(window.curve.getData()[1], FE)
        self.choose_show_as(window, "Subtract Mean")
        np.testing.assert_allclose(window.curve.getData()[1], FE - FE.mean())
        self.choose_show_as(window, "Subtract Mean")
        self.choose_show_as(window, "Average Curve")
        [(_count, line)] = plot.avgCurves.values()
        np.testing.assert_allclose(line.getData()[1], 0.5 * (FE + XMCD))
        # Two of them, as a graph saved before can have: both are ticked.
        plot.ctrl.fftCheck.setChecked(True)
        plot.ctrl.derivativeCheck.setChecked(True)
        self.assertEqual(plot_options.shown_as(plot), ["Derivative", "Fourier Transform (FFT)"])

    def test_scale_and_grid_in_the_window(self) -> None:
        window = self.two()
        window.remove_dropped_profile(0)
        window.add_dropped_profile("m", "high", ENERGY, 50.0 * FE, unit="eV")
        window.move_to_axis(["dropped:0"], "right")
        look, axes = window.graph_look, window.graph_look.axes
        look.open_dialog("left")
        dialog = look.dialog
        choose_side(dialog, "Log", dialog.cmb_scale)
        self.assertEqual([axes[name].logMode for name in look.axis_names()], [False, True, False])
        tick_grid(dialog)
        self.assertEqual([axes[name].side() for name in look.axis_names()], ["inside", "grid", "inside"])
        choose_side(dialog, "All", dialog.cmb_axis)
        self.assertEqual((dialog.cmb_scale.currentText(), dialog.chk_grid.isChecked()), ("", False))
        tick_grid(dialog)
        self.assertEqual([axes[name].side() for name in look.axis_names()], ["grid"] * 3)
        choose_side(dialog, "Linear", dialog.cmb_scale)
        self.assertEqual([axes[name].logMode for name in look.axis_names()], [False] * 3)
        tick_grid(dialog)
        self.assertEqual([axes[name].side() for name in look.axis_names()], ["inside"] * 3)
        self.assertEqual(grid_box(dialog), (False, True))


if __name__ == "__main__":
    unittest.main()
