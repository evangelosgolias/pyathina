from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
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
from tests.main_window_case import MainWindowTestCase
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

    def test_axes_with_a_colour_of_their_own_keep_it(self) -> None:
        """The switch gave every axis the text colour, the integrals' too,
        and turned the photoemission database's white graph dark."""
        from pyathina.sum_rules_window import INTEGRAL_COLOR, SumRulesWindow
        from pyathina.xps_periodic_table import XPSPeriodicTableWindow

        apply_appearance("light")
        window, table = SumRulesWindow(), XPSPeriodicTableWindow()
        for widget in (window, table):
            self.addCleanup(dispose, widget)
        apply_appearance("dark")
        for curve in (window.curve_mean, window.curve_xmcd):
            self.assertEqual(curve.opts["pen"].color().name(), DARK.plot_fg.lower())
        axis = window.plot_xas.getAxis("right")
        self.assertEqual(axis.pen().color().name(), INTEGRAL_COLOR)
        self.assertEqual(axis.textPen().color().name(), INTEGRAL_COLOR)
        legend = window.plot_xas.getPlotItem().legend
        self.assertEqual(legend.opts["brush"].color().name(), DARK.plot_bg.lower())
        self.assertIn(DARK.plot_fg.lower().lstrip("#"), legend.items[2][1].item.toHtml())
        plot = table.cross_section_plot
        self.assertEqual(plot.backgroundBrush().color().name(), "#ffffff")
        self.assertEqual(plot.getAxis("left").pen().color().name(), "#111111")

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


class OpenGraphTests(MainWindowTestCase):
    def test_the_curves_of_open_graphs_follow_the_appearance(self) -> None:
        """Black data stayed black when the plots turned dark."""
        self.addCleanup(apply_appearance, "system")
        apply_appearance("light")
        window = self.window
        window._suppress_close_save_prompt = True
        energies = np.linspace(700.0, 710.0, 60)
        items = [
            window.experiment.add_profile(
                xr.DataArray(
                    np.exp(-((energies - 705.0) ** 2)), dims=("energy",), coords={"energy": energies}
                ),
                name=name,
                kind="z profile",
                parent_id=window.experiment.root_folder_id,
            )
            for name in ("black", "blue")
        ]
        window._refresh_browser()
        black, blue = (window.display_saved_profile(item) for item in items)
        blue._profile_graph_set_target_color("main", "#2244cc")
        window._set_1d_operations_target(black)
        window.open_peak_fit(black, "saved")
        fit = window.peak_fit_windows[-1]
        for plot in (black.plot_widget, fit.plot):
            plot.setXRange(703.0, 706.0, padding=0)

        def colours() -> list[str]:
            brushes = [item.scatter.opts["brush"] for item in (fit.data_item, fit.residual_item)]
            return [
                *(shown.curve.opts["pen"].color().name() for shown in (black, blue)),
                *(brush.color().name() for brush in brushes),
            ]

        state = black.profile_curve_style_state()
        self.assertEqual(colours(), ["#000000", "#2244cc", "#000000", "#000000"])
        for theme, name in ((DARK, "dark"), (LIGHT, "light")):
            apply_appearance(name)
            text = theme.plot_fg.lower()
            self.assertEqual(colours(), [text, "#2244cc", text, text])
        self.assertEqual(black.profile_curve_style_state(), state)
        self.assertFalse(fit.can_undo())
        for plot in (black.plot_widget, fit.plot):
            np.testing.assert_allclose(plot.viewRange()[0], [703.0, 706.0])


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
