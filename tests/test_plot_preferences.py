"""Preferences > Plots: defaults for new graphs (background, grid, legend,
curve style, point trace, z-profile statistic, line profile width)."""

from __future__ import annotations

import json
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QTabWidget

from pyathina.app import MainWindow
from pyathina.models import ImageStack
from pyathina.plot_defaults import plot_defaults, set_plot_defaults
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.profile_style import (
    PROFILE_CURVE_STYLE_SETTINGS_KEY,
    load_profile_curve_style,
    stored_profile_curve_payload,
)


def grid_shown(plot) -> bool:
    item = plot.getPlotItem() if hasattr(plot, "getPlotItem") else plot
    return bool(item.getAxis("bottom").grid)


class PlotPreferencesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.settings = app_settings()
        self.keys = (PREFERENCES_KEY, PROFILE_CURVE_STYLE_SETTINGS_KEY)
        self.saved = {key: self.settings.value(key) for key in self.keys}
        for key in self.keys:
            self.settings.remove(key)
        set_plot_defaults(Preferences())
        self.window = None
        self.dialog = None

    def tearDown(self) -> None:
        if self.dialog is not None:
            self.dialog.deleteLater()
        if self.window is not None:
            self.window._suppress_close_save_prompt = True
            self.window.close()
            self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        for key, value in self.saved.items():
            if value is None:
                self.settings.remove(key)
            else:
                self.settings.setValue(key, value)
        set_plot_defaults(Preferences())

    def open_dialog(self, preferences: Preferences | None = None) -> PreferencesDialog:
        self.dialog = PreferencesDialog(preferences or Preferences())
        self.dialog.applied.connect(lambda value: value.save(self.settings))
        return self.dialog

    def show_stack(self):
        self.window = self.window or MainWindow()
        data = np.random.default_rng(3).random((6, 8, 10)).astype(np.float32)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="Fe_L"))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return item_id, display

    def test_defaults_are_today_s_behaviour(self) -> None:
        preferences = Preferences()
        self.assertFalse(preferences.plots_white)
        self.assertTrue(preferences.plot_grid)
        self.assertFalse(preferences.plot_legend)
        self.assertTrue(preferences.point_trace)
        self.assertEqual(preferences.zprofile_statistic, "mean")
        self.assertEqual(preferences.line_profile_width, 1)
        self.assertEqual(plot_defaults(), set_plot_defaults(preferences))

    def test_plot_settings_round_trip_and_bad_values(self) -> None:
        expected = Preferences(
            plot_grid=False, plot_legend=True, point_trace=False,
            zprofile_statistic="sum", line_profile_width=7,
        )
        expected.save(self.settings)
        self.assertEqual(Preferences.load(self.settings), expected)
        self.settings.setValue(PREFERENCES_KEY, json.dumps({
            "zprofile_statistic": "median", "line_profile_width": 999,
            "point_trace": "no", "plot_grid": 0,
        }))
        loaded = Preferences.load(self.settings)
        self.assertEqual(loaded.zprofile_statistic, "mean")
        self.assertEqual(loaded.line_profile_width, 200)
        self.assertTrue(loaded.point_trace)
        self.assertTrue(loaded.plot_grid)
        self.settings.setValue(PREFERENCES_KEY, json.dumps({"line_profile_width": 0}))
        self.assertEqual(Preferences.load(self.settings).line_profile_width, 1)

    def test_the_plots_tab_sits_after_display(self) -> None:
        dialog = self.open_dialog()
        tabs = dialog.findChild(QTabWidget)
        self.assertEqual(
            [tabs.tabText(index) for index in range(tabs.count())],
            ["Display", "Plots", "Processing", "Workspace", "Saving"],
        )
        plots_page = tabs.widget(1)
        for widget in (
            dialog.plots_white, dialog.plot_grid, dialog.plot_legend,
            dialog.curve_color, dialog.curve_width, dialog.curve_line,
            dialog.curve_markers, dialog.curve_preview, dialog.point_trace,
            dialog.zprofile_statistic, dialog.line_profile_width,
        ):
            self.assertTrue(plots_page.isAncestorOf(widget))
        self.assertFalse(tabs.widget(0).isAncestorOf(dialog.plots_white))
        self.assertEqual(dialog.curve_color.text(), "Text color")
        self.assertEqual(dialog.curve_markers.currentText(), "No markers")

    def test_dialog_round_trip_and_restore_plot_defaults(self) -> None:
        dialog = self.open_dialog()
        dialog.colormap.setCurrentText("thermal")  # another tab
        dialog.plot_grid.setChecked(False)
        dialog.point_trace.setChecked(False)
        dialog.plot_legend.setChecked(True)
        dialog.zprofile_statistic.setCurrentIndex(dialog.zprofile_statistic.findData("sum"))
        dialog.line_profile_width.setValue(5)
        dialog.apply()
        saved = Preferences.load(self.settings)
        self.assertEqual(
            (saved.plot_grid, saved.point_trace, saved.plot_legend,
             saved.zprofile_statistic, saved.line_profile_width),
            (False, False, True, "sum", 5),
        )
        dialog.btn_restore_plot_defaults.click()
        restored = dialog.preferences()
        self.assertTrue(restored.plot_grid)
        self.assertTrue(restored.point_trace)
        self.assertFalse(restored.plot_legend)
        self.assertEqual(restored.zprofile_statistic, "mean")
        self.assertEqual(restored.line_profile_width, 1)
        self.assertEqual(restored.colormap, "thermal")  # other tabs unchanged
        # The dialog's Restore Defaults resets every tab.
        dialog.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.RestoreDefaults
        ).click()
        self.assertEqual(dialog.preferences(), Preferences())

    def test_the_curve_is_the_style_default(self) -> None:
        # As Style > Save default stores it: every value, a color included.
        stored = {"color": "#ff0000", "width": 2.0, "line_style": "solid",
                  "opacity": 1.0, "symbol": "none", "symbol_size": 7.0,
                  "fill_enabled": False, "fill_color": "#ff0000", "fill_opacity": 0.18}
        self.settings.setValue(PROFILE_CURVE_STYLE_SETTINGS_KEY, json.dumps(stored))
        dialog = self.open_dialog()
        self.assertEqual(dialog.curve_width.value(), 2.0)
        self.assertEqual(dialog.curve_color.text(), "#ff0000")
        dialog.apply()  # nothing changed here: the default stays as it was
        self.assertEqual(stored_profile_curve_payload(), stored)
        dialog.curve_line.setCurrentIndex(dialog.curve_line.findData("dash"))
        dialog.curve_markers.setCurrentIndex(dialog.curve_markers.findData("o"))
        dialog.apply()
        style = load_profile_curve_style()
        self.assertEqual((style.color, style.width, style.line_style, style.symbol),
                         ("#ff0000", 2.0, "dash", "o"))
        # Restore plot defaults: athina's own curve again, nothing stored.
        dialog.btn_restore_plot_defaults.click()
        self.assertEqual(dialog.curve_color.text(), "Text color")
        self.assertEqual(dialog.curve_width.value(), 4.0)
        dialog.apply()
        self.assertFalse(self.settings.contains(PROFILE_CURVE_STYLE_SETTINGS_KEY))

    def test_text_color_leaves_each_curve_its_own_color(self) -> None:
        dialog = self.open_dialog()
        dialog.curve_width.setValue(2.5)
        dialog.apply()
        payload = stored_profile_curve_payload()
        self.assertNotIn("color", payload)
        self.assertEqual(payload["width"], 2.5)
        # A saved profile keeps the color of its mark on the image.
        style = load_profile_curve_style(default_color="#00aa00")
        self.assertEqual((style.color, style.width), ("#00aa00", 2.5))
        dialog._set_curve_color("#1976d2")
        self.assertEqual(dialog.curve_color.text(), "#1976d2")
        dialog.action_text_color.trigger()
        self.assertEqual(dialog.curve_color.text(), "Text color")

    def test_the_preview_draws_the_chosen_curve(self) -> None:
        dialog = self.open_dialog()
        curve = dialog._preview_curve
        self.assertTrue(grid_shown(dialog.curve_preview))
        self.assertEqual(curve.opts["pen"].widthF(), 4.0)
        dialog.plot_grid.setChecked(False)
        dialog.curve_width.setValue(1.5)
        dialog.curve_markers.setCurrentIndex(dialog.curve_markers.findData("s"))
        self.assertFalse(grid_shown(dialog.curve_preview))
        self.assertEqual(curve.opts["pen"].widthF(), 1.5)
        self.assertEqual(curve.opts["symbol"], "s")
        dialog.plots_white.setChecked(True)
        self.assertEqual(
            dialog.curve_preview.backgroundBrush().color().name(), "#ffffff"
        )

    def test_new_graphs_take_the_defaults_and_open_ones_keep_theirs(self) -> None:
        item_id, display = self.show_stack()
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        self.assertTrue(grid_shown(z_window.plot_widget))
        self.window._apply_preferences(Preferences(
            plot_grid=False, plot_legend=True, point_trace=False,
            zprofile_statistic="sum", line_profile_width=3,
        ))
        self.assertTrue(grid_shown(z_window.plot_widget))  # open: its own
        self.assertEqual(
            self.window.processing.cmb_zprofile_stat.currentData(), "sum"
        )
        self.assertEqual(self.window.line_profile_width, 3)
        line = self.window._ensure_line_profile_window()
        self.assertFalse(grid_shown(line.plot_widget))
        self.assertFalse(line.btn_point_trace.isChecked())
        self.assertEqual(line.spin_profile_width.value(), 3)
        xps = self.window._ensure_xps_profile_window(item_id)
        self.assertFalse(xps.btn_point_trace.isChecked())
        self.assertEqual(xps.spin_profile_width.value(), 3)
        # The legend shows once the graph has a second curve.
        x = np.linspace(0.0, 1.0, 11)
        line.add_dropped_profile("other-id", "other", x, x ** 2)
        self.assertTrue(line.legend.isVisible())
        # Saving other preferences leaves a statistic chosen in the panel.
        combo = self.window.processing.cmb_zprofile_stat
        combo.setCurrentIndex(combo.findData("mean"))
        self.window._apply_preferences(Preferences(
            plot_grid=False, plot_legend=True, point_trace=False,
            zprofile_statistic="sum", line_profile_width=3, colormap="thermal",
        ))
        self.assertEqual(combo.currentData(), "mean")

    def test_a_new_window_starts_with_the_saved_defaults(self) -> None:
        Preferences(point_trace=False, zprofile_statistic="sum",
                    line_profile_width=4).save(self.settings)
        self.window = MainWindow()
        self.assertFalse(plot_defaults().point_trace)
        self.assertEqual(self.window.processing.cmb_zprofile_stat.currentData(), "sum")
        self.assertEqual(self.window.line_profile_width, 4)


if __name__ == "__main__":
    unittest.main()
