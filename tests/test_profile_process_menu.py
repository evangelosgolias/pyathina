"""Process ▾ in the profile windows: peak fitting, baseline, background,
smoothing and normalization of that window's own curve."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase

BACKGROUND = "Background (Shirley, Tougaard)…"


def spectrum(x: np.ndarray) -> np.ndarray:
    return 1.0 + np.exp(-0.5 * ((x - x.mean()) / (0.05 * np.ptp(x))) ** 2)


class ProcessMenuTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        for tool in (
            *self.window.peak_fit_windows,
            *self.window.profile_baseline_windows,
            *self.window.xps_background_windows,
        ):
            tool.close()
        self.window.one_d_operations_window.hide()
        super().tearDown()

    def z_profile(self, label: str = "Photon energy"):
        """The z-profile of an energy stack whose every pixel holds one
        spectrum."""
        energy = np.linspace(700.0, 730.0, 61)
        data = np.broadcast_to(
            spectrum(energy)[:, None, None], (energy.size, 4, 5)
        ).astype(np.float32)
        stack = xr.DataArray(
            data, dims=("z", "y", "x"),
            coords={"z": energy, "y": np.arange(4.0), "x": np.arange(5.0)},
        )
        stack.coords["z"].attrs.update(long_name=label, units="eV")
        item_id = self.window.add_stack_to_experiment(
            ImageStack.from_xarray(stack, name="Fe_L")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.window.plot_z_profile()
        return self.window.z_profile_window, energy, item_id

    def saved_xps_spectrum(self):
        """A spectrum from a file on a binding energy axis."""
        x = np.linspace(80.0, 92.0, 121)
        energy = xr.DataArray(
            x, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"}
        )
        wave = xr.DataArray(
            spectrum(x), dims=("energy",), coords={"energy": energy}, name="Au4f"
        )
        item = self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        return self.window.saved_profile_windows[item.item_id]

    @staticmethod
    def entries(profile_window) -> list[str]:
        profile_window.process_menu.aboutToShow.emit()
        return [
            action.text()
            for action in profile_window.process_menu.actions()
            if action.isVisible() and not action.isSeparator()
        ]

    def test_every_profile_window_has_a_connected_process_menu(self) -> None:
        z, _energy, item_id = self.z_profile()
        line = self.window._ensure_line_profile_window()
        xps = self.window._ensure_xps_profile_window(item_id)
        t = self.window._ensure_t_profile_window()
        saved = self.saved_xps_spectrum()
        for profile_window in (z, line, xps, t, saved):
            name = type(profile_window).__name__
            button = profile_window.btn_process
            self.assertEqual(button.text(), "Process ▾", name)
            self.assertIs(button.parentWidget(), profile_window.toolbar, name)
            self.window._set_1d_operations_target(None)
            profile_window.process_actions["panel"].trigger()
            self.assertIs(self.window.one_d_operations._target, profile_window, name)

    def test_peak_fitting_works_on_this_window_s_curve(self) -> None:
        z, energy, _item_id = self.z_profile()
        saved = self.saved_xps_spectrum()
        # Another window is the 1D data processing target: the menu still
        # fits the curve of the window it belongs to.
        self.window._set_1d_operations_target(saved)
        z.process_actions["peak_fit"].trigger()
        self.assertEqual(len(self.window.peak_fit_windows), 1)
        fit = self.window.peak_fit_windows[0]
        np.testing.assert_allclose(fit._x_raw, energy)
        self.assertEqual(fit.axis_mode(), "xas")
        z.process_actions["baseline"].trigger()
        self.assertEqual(len(self.window.profile_baseline_windows), 1)

    def test_background_only_for_xps_curves(self) -> None:
        z, _energy, item_id = self.z_profile()
        self.assertNotIn(BACKGROUND, self.entries(z))  # XAS: photon energy
        self.assertEqual(
            self.entries(z),
            ["Peak fitting…", "Baseline…", "Smooth…", "Normalize…",
             "Calibrate energy…", "1D data processing panel"],
        )
        xps = self.window._ensure_xps_profile_window(item_id)
        self.assertIn(BACKGROUND, self.entries(xps))
        saved = self.saved_xps_spectrum()  # binding energy, from a file
        self.assertIn(BACKGROUND, self.entries(saved))
        saved.process_actions["background"].trigger()
        self.assertEqual(len(self.window.xps_background_windows), 1)

    def test_the_tools_of_a_removed_spectrum_say_that_nothing_is_saved(self) -> None:
        # They stay open, and their buttons did nothing, without a word
        # (2026-12-13).
        saved = self.saved_xps_spectrum()
        saved.process_actions["baseline"].trigger()
        saved.process_actions["background"].trigger()
        [baseline] = self.window.profile_baseline_windows
        [background] = self.window.xps_background_windows
        self.window._remove_items_now([self.window.experiment.get(saved.item_id)])
        for button in (baseline.btn_save_baseline, background.btn_save_background):
            self.window.statusBar().clearMessage()
            button.click()
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "1D Data Processing: the dataset is no longer in the experiment; "
                "nothing was saved.",
            )
        self.assertEqual(self.window.experiment.items(), [])

    def test_smooth_and_normalize_open_the_panel_on_this_curve(self) -> None:
        z, _energy, _item_id = self.z_profile()
        self.window._set_1d_operations_target(None)
        panel_window = self.window.one_d_operations_window
        panel = self.window.one_d_operations
        z.process_actions["panel"].trigger()
        self.app.processEvents()
        panel._scroll.setFixedHeight(150)  # too small for all of the panel
        self.app.processEvents()
        self.window._set_1d_operations_target(None)
        z.process_actions["smooth"].trigger()
        self.app.processEvents()
        self.assertTrue(panel_window.isVisible())
        self.assertIs(panel._target, z)
        self.assertTrue(panel.btn_apply_smoothing.isEnabled())
        scroll = panel._scroll.verticalScrollBar()
        self.assertGreater(scroll.value(), 0)  # down at Smoothing
        smoothing_at = scroll.value()
        z.process_actions["normalize"].trigger()
        self.app.processEvents()
        self.assertLess(scroll.value(), smoothing_at)  # up at Operations


if __name__ == "__main__":
    unittest.main()
