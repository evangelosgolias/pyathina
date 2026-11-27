from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QToolButton

from pyAthina.models import ImageStack
from pyAthina.theme import (
    BUTTON_ROLES,
    LABEL_ROLES,
    button_style,
    label_style,
    set_button_role,
    set_button_state,
    set_label_role,
    tokens,
    widget_role,
)

OLD_SIGNAL_COLOURS = ("#c62828", "#2e7d32", "#1976d2", "#1565c0", "#fbc02d")


class ThemeHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_every_role_has_a_style(self) -> None:
        for role in BUTTON_ROLES:
            self.assertIn("QPushButton", button_style(role))
        for role in LABEL_ROLES:
            self.assertTrue(label_style(role))
        with self.assertRaises(ValueError):
            button_style("loud")
        with self.assertRaises(ValueError):
            label_style("loud")

    def test_colours_have_one_meaning(self) -> None:
        t = tokens()
        self.assertIn(t.accent, button_style("primary"))
        self.assertIn(t.danger, button_style("danger"))
        self.assertNotIn(t.danger, button_style("toggle"))
        self.assertNotIn(t.danger, button_style("on"))
        toggle = button_style("toggle")
        self.assertIn(":checked", toggle)
        self.assertIn(t.on_bg, toggle)

    def test_state_and_native_roles(self) -> None:
        button = QPushButton("State")
        set_button_state(button, True)
        self.assertEqual(widget_role(button), "on")
        set_button_state(button, False)
        self.assertEqual(widget_role(button), "neutral")
        set_button_role(button, None)
        self.assertEqual(widget_role(button), "")
        self.assertEqual(button.styleSheet(), "")

    def test_tool_buttons_get_a_matching_selector(self) -> None:
        button = QToolButton()
        set_button_role(button, "neutral")
        self.assertIn("QToolButton {", button.styleSheet())
        self.assertNotIn("QPushButton", button.styleSheet())

    def test_label_roles(self) -> None:
        label = QLabel("hint")
        set_label_role(label, "hint")
        self.assertEqual(widget_role(label), "hint")
        self.assertIn(tokens().muted, label.styleSheet())


class ThemeAppliedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_panels_no_longer_use_signal_colour_fills(self) -> None:
        from pyAthina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.close)
        item_id = window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 8)), name="theme")
        )
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        self.addCleanup(display.close)
        for root in (window, window.processing, display):
            for widget in root.findChildren((QPushButton, QToolButton, QLabel)):
                style = widget.styleSheet().casefold()
                for colour in OLD_SIGNAL_COLOURS:
                    self.assertNotIn(
                        colour,
                        style,
                        f"{type(widget).__name__} {widget.objectName() or widget.text()!r}",
                    )
        self.assertEqual(widget_role(window.processing.btn_align), "primary")
        self.assertEqual(widget_role(display.btn_hist), "toggle")
        self.assertEqual(widget_role(display.lbl_active), "badge")


if __name__ == "__main__":
    unittest.main()
