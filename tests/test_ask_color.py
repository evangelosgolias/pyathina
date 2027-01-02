"""The window one works in is in front again after a color was chosen: the Mac
puts another one there when its color window closes (the Data Browser)."""

from __future__ import annotations

import os
import re
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pathlib import Path

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QColorDialog, QWidget

import pyathina
from tests.settled import settle
from tests.test_saved_curve_graphs import CurveGraphCase


class AskColorTests(CurveGraphCase):
    def setUp(self) -> None:
        super().setUp()
        self.window.show()
        self.shown = self.graph(self.curve("C+"), self.curve("C-", 0.7))
        self.raised: list[QWidget] = []

    def choose(self, button, color: str) -> None:
        """Click a button that asks for a color, on a Mac."""
        raised, raise_ = self.raised, QWidget.raise_

        def closed(*_args) -> QColor:
            self.window.activateWindow()
            raise_(self.window)
            settle(5)
            return QColor(color)

        def noted(window) -> None:
            raised.append(window)
            raise_(window)

        with patch.object(QColorDialog, "getColor", side_effect=closed), patch.object(QWidget, "raise_", noted):
            button.click()
        settle(5)

    def assert_in_front(self, tool) -> None:
        self.assertIs(QApplication.activeWindow(), tool)
        self.assertEqual(self.raised, [self.shown, tool])  # the graph, and its window over it

    def test_the_curves_window_over_its_graph(self) -> None:
        self.shown.show_curves_dialog("dropped:0")
        dialog = self.shown.curves_dialog
        for color in ("#c02040", ""):  # "": cancelled
            self.raised.clear()
            self.choose(dialog.btn_color, color)
            self.assert_in_front(dialog)
        self.assertEqual(self.shown._profile_graph_style_for_target("dropped:0").color, "#c02040")

    def test_the_error_bars_over_the_curves_window_over_its_graph(self) -> None:
        self.shown.show_curves_dialog("main")
        curves = self.shown.curves_dialog
        curves.chk_errors.click()
        errors = curves._errors
        self.choose(errors.btn_color, "#c02040")
        self.assertIs(QApplication.activeWindow(), errors)
        self.assertEqual(self.raised, [self.shown, curves, errors])
        self.assertEqual(self.shown._profile_graph_style_for_target("main").error_bars.color, "#c02040")

    def test_the_text_window_over_its_graph(self) -> None:
        self.shown.graph_look.open_text_dialog()
        dialog = self.shown.graph_look.text_dialog
        self.choose(dialog.btn_color, "#c02040")
        self.assert_in_front(dialog)

    def test_the_drawing_tools_over_the_graph_they_draw_on(self) -> None:
        """They belong to the Data Browser, which is not to come along."""
        self.window.toggle_drawing_tools(self.shown)
        palette = self.window.drawing_palette
        self.choose(palette.btn_line_color, "#c02040")
        self.assert_in_front(palette)

    def test_all_ask_in_this_way(self) -> None:
        asking = [
            path.name for path in sorted(Path(pyathina.__file__).parent.glob("*.py"))
            if re.search(r"QColorDialog\.getColor", path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(asking, ["ui_features.py"])


if __name__ == "__main__":
    unittest.main()
