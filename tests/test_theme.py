from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QToolButton

from pyathina.models import ImageStack
from pyathina.theme import (
    BUTTON_ROLES,
    DARK,
    LIGHT,
    apply_appearance,
    apply_plot_theme,
    display_color,
    is_dark,
    LABEL_ROLES,
    button_style,
    label_style,
    set_button_role,
    set_button_state,
    set_label_role,
    tokens,
    widget_role,
)
from tests.qt_cleanup import dispose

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
        from pyathina.app import MainWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(dispose, window)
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


class AppearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        apply_appearance("system")

    def test_dark_appearance_restyles_open_widgets_and_plots(self) -> None:
        import pyqtgraph as pg

        button = QPushButton("Drift")
        set_button_role(button, "primary", padding="2px 8px")
        hint = QLabel("hint")
        set_label_role(hint, "hint")
        plot = pg.PlotWidget()
        apply_plot_theme(plot)
        self.addCleanup(dispose, plot)

        apply_appearance("dark")

        self.assertTrue(is_dark())
        self.assertEqual(tokens(), DARK)
        self.assertIn(DARK.muted, hint.styleSheet())
        self.assertIn("padding: 2px 8px", button.styleSheet())
        self.assertEqual(widget_role(button), "primary")
        self.assertEqual(
            plot.backgroundBrush().color().name().casefold(),
            DARK.plot_bg.casefold(),
        )
        self.assertEqual(display_color("#000000"), DARK.plot_fg)
        self.assertEqual(display_color("#1976d2"), "#1976d2")

        apply_appearance("light")
        self.assertFalse(is_dark())
        self.assertIn(LIGHT.muted, hint.styleSheet())
        self.assertEqual(
            plot.backgroundBrush().color().name().casefold(),
            LIGHT.plot_bg.casefold(),
        )

    def test_drawing_tools_follow_the_appearance(self) -> None:
        from PyQt6.QtWidgets import QFrame

        from pyathina.drawing_palette import DrawingPalette

        apply_appearance("light")
        palette = DrawingPalette()
        self.addCleanup(dispose, palette)

        def dash_color() -> str:
            icon = palette.cmb_dash.itemIcon(0)
            image = icon.pixmap(34, 12).toImage()
            return image.pixelColor(17, 6).name().casefold()

        rules = [
            frame for frame in palette.findChildren(QFrame)
            if frame.frameShape() == QFrame.Shape.HLine
        ]
        self.assertTrue(rules)
        self.assertEqual(dash_color(), LIGHT.text.casefold())
        apply_appearance("dark")
        self.assertEqual(dash_color(), DARK.text.casefold())
        for rule in rules:
            self.assertIn(DARK.neutral_border, rule.styleSheet())

    def test_white_plots_option_keeps_dark_widgets(self) -> None:
        apply_appearance("dark", plots_white=True)
        self.assertTrue(is_dark())
        self.assertEqual(tokens().plot_bg, LIGHT.plot_bg)
        self.assertEqual(display_color("#000000"), LIGHT.plot_fg)

    def test_preferences_store_appearance(self) -> None:
        from pyathina.preferences import Preferences
        from pyathina.settings import app_settings

        settings = app_settings()
        Preferences(appearance="dark", plots_white=True).save(settings)
        self.addCleanup(lambda: Preferences().save(settings))
        loaded = Preferences.load(settings)
        self.assertEqual(loaded.appearance, "dark")
        self.assertTrue(loaded.plots_white)
        settings.setValue(
            "application/preferences",
            '{"appearance": "purple"}',
        )
        self.assertEqual(Preferences.load(settings).appearance, "system")


class IconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        apply_appearance("system")

    def test_every_bundled_icon_renders(self) -> None:
        from pyathina.icons import ICON_NAMES, icon

        for name in ICON_NAMES:
            rendered = icon(name)
            self.assertFalse(rendered.isNull(), name)
            image = rendered.pixmap(16, 16).toImage()
            self.assertTrue(
                any(image.pixelColor(x, y).alpha() for x in range(16) for y in range(16)),
                f"{name} drew nothing",
            )
        with self.assertRaises(ValueError):
            icon("not-an-icon")

    def test_icons_follow_appearance_changes(self) -> None:
        from pyathina.icons import ICON_PROPERTY, set_icon

        button = QPushButton()
        set_icon(button, "copy")
        self.assertEqual(button.property(ICON_PROPERTY), "copy:16")
        light = button.icon().pixmap(16, 16).toImage()
        apply_appearance("dark")
        dark = button.icon().pixmap(16, 16).toImage()
        self.assertNotEqual(light, dark)


if __name__ == "__main__":
    unittest.main()
