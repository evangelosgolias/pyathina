"""Display with several datasets selected in the Data Browser, by its button, the
right-click menu, Return, a double-click and the command: every image in a
window of its own, the 1D datasets in one graph. And the colors in that graph."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QContextMenuEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from pyathina.analysis import ANALYSIS_ANNOTATION_COLORS, ANALYSIS_METADATA_KEY, add_analysis_annotation, free_color
from pyathina.models import ImageStack
from pyathina.profile_operations import PROFILE_CURVE_COLORS
from tests.main_window_case import MainWindowTestCase

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NO_KEYS, COMMAND = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier


class DisplaySeveralTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.browser = self.window.workspace
        self.tree = self.browser.data_tree
        self.window.resize(500, 800)
        self.window.show()
        self.ids = {}
        for number, name in enumerate(("Fe", "Co", "Ni", "Mn")):
            self.add_curve(name, number, "eV")
        for name in ("image", "stack"):
            self.ids[name] = self.window.experiment.add_stack(ImageStack(np.ones((2, 6, 7)), name=name)).item_id
        self.window._refresh_browser()

    def add_curve(self, name: str, value: float, unit: str) -> None:
        curve = xr.DataArray(
            np.full(5, float(value)), dims=("x",), coords={"x": ("x", np.arange(5.0), {"units": unit})}
        )
        self.ids[name] = self.window.experiment.add_profile(curve, name=name, kind="z profile").item_id

    def place(self, name: str) -> QPoint:
        row = self.tree.visualItemRect(self.browser._browser_items[self.ids[name]])
        return QPoint(60, row.center().y())

    def select(self, *names: str) -> None:
        for number, name in enumerate(names):
            QTest.mouseClick(self.tree.viewport(), LEFT, COMMAND if number else NO_KEYS, self.place(name))
        self.assertEqual(self.browser.selected_item_ids(), [self.ids[name] for name in names])

    def choose(self, name: str, entry: str) -> None:
        """Right-click on a row and a click on an entry of the menu."""
        def click(menu, place) -> None:
            menu.popup(place)
            [action] = [one for one in menu.actions() if one.text() == entry]
            QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())

        with patch.object(QMenu, "exec", click):
            place = self.place(name)
            QApplication.sendEvent(self.tree.viewport(), QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, place, self.tree.viewport().mapToGlobal(place)
            ))

    def graphs(self) -> list[list[str]]:
        """The curves of every graph, its own first."""
        return [
            [window._profile_name, *(entry["name"] for entry in window._dropped_profiles)]
            for _id, window in self.window._all_saved_profile_entries()
        ]

    def images(self) -> list[str]:
        return [window.windowTitle() for _id, window in self.window._all_stack_display_entries()]

    def close_graphs(self) -> None:
        for _id, window in list(self.window._all_saved_profile_entries()):
            window.close()

    def test_every_way_shows_all_the_curves_in_one_graph(self) -> None:
        names = ["Co", "Fe", "Mn", "Ni"]
        ways = {
            "menu": lambda: self.choose("Fe", "Display"),
            "button": lambda: QTest.mouseClick(self.browser.btn_display, LEFT),
            "Return": lambda: self.window.run_command("browser_display"),
            "command": lambda: self.window.run_command("display"),
        }
        for way, display in ways.items():
            with self.subTest(way=way):
                self.select(*names)
                with patch.object(self.browser, "data_tree_has_focus", return_value=True):
                    display()
                self.assertEqual(self.graphs(), [names])
                _id, window = self.window._all_saved_profile_entries()[0]
                self.assertIs(self.window._one_d_operations_target, window)
                values = [window._y, *(entry["y"] for entry in window._dropped_profiles)]
                self.assertEqual([value[0] for value in values], [1.0, 0.0, 3.0, 2.0])
                self.close_graphs()

    def test_one_selected_is_as_before(self) -> None:
        self.select("Fe", "Co")
        QTest.mouseClick(self.tree.viewport(), LEFT, NO_KEYS, self.place("Ni"))
        QTest.mouseDClick(self.tree.viewport(), LEFT, NO_KEYS, self.place("Ni"))
        self.assertEqual((self.graphs(), self.images()), ([["Ni"]], []))

    def test_images_and_curves(self) -> None:
        empty = self.window.experiment.add_stack(ImageStack(np.zeros((1, 0, 5)), name="nothing"))
        self.ids["nothing"] = empty.item_id
        self.add_curve("drift", 7, "s")
        self.window._refresh_browser()
        self.select("image", "Fe", "nothing", "stack", "drift")
        self.choose("image", "Display")
        self.assertEqual(self.graphs(), [["Fe", "drift"]])
        self.assertEqual(len(self.images()), 2)
        said = self.window.statusBar().currentMessage()
        self.assertIn("drawn by its numbers", said)  # s on an axis of eV, as Append says it
        self.assertIn("No pixels to display: nothing", said)

    def test_no_two_curves_of_a_graph_look_alike(self) -> None:
        self.select("Fe", "Co", "Ni", "Mn")
        for first in ANALYSIS_ANNOTATION_COLORS[:4]:
            with self.subTest(first=first):
                window = self.window.display_saved_profile(self.window.experiment.get(self.ids["Fe"]))
                window._profile_graph_set_target_color("main", first)
                self.window.append_profiles_to_graph([self.ids[name] for name in ("Co", "Ni", "Mn")], window)
                self.assert_unlike([first, *(entry["color"] for entry in window._dropped_profiles)])
                # A color the user chose stays, and one taken off is free again.
                window.set_profile_curve_style_state("dropped:1", {"color": "#123456"})
                window.remove_dropped_profile(0)
                self.window.append_profiles_to_graph([self.ids["Co"]], window)
                colors = [first, *(entry["color"] for entry in window._dropped_profiles)]
                self.assertEqual(colors[1], "#123456")
                self.assert_unlike(colors)
                self.close_graphs()

    def test_an_added_curve_has_the_color_of_its_mark(self) -> None:
        red, blue, green = ANALYSIS_ANNOTATION_COLORS[:3]
        for name, color in (("Fe", red), ("Co", green), ("Ni", green), ("Mn", "#123456")):
            profile = self.window.experiment.get(self.ids[name]).profile
            profile.attrs[ANALYSIS_METADATA_KEY] = add_analysis_annotation({}, label=name, color=color)
        self.select("Fe", "Co", "Ni", "Mn")
        self.choose("Fe", "Display")
        _id, window = self.window._all_saved_profile_entries()[0]
        colors = {entry["name"]: entry["color"].lower() for entry in window._dropped_profiles}
        self.assertEqual((colors["Co"], colors["Mn"]), (green.lower(), "#123456"))
        self.assertEqual(window.curve.opts["pen"].color().name(), red.lower())
        self.assert_unlike([red, *colors.values()])  # two images have a green one

    def assert_unlike(self, colors: list[str]) -> None:
        parts = [np.array([int(color[at:at + 2], 16) for at in (1, 3, 5)]) for color in colors]
        for number, one in enumerate(parts):
            for other in parts[:number]:
                self.assertGreater(np.abs(one - other).max(), 30, colors)

    def test_free_color(self) -> None:
        for palette in (PROFILE_CURVE_COLORS, ANALYSIS_ANNOTATION_COLORS):
            used = []
            for _number in range(2 * len(palette)):
                used.append(free_color(palette, used))
            self.assertEqual(used, [*palette, *palette])
        self.assertEqual(free_color(PROFILE_CURVE_COLORS, ["", "red", "#1E88E5"]), PROFILE_CURVE_COLORS[1])


if __name__ == "__main__":
    unittest.main()
