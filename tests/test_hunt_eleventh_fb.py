"""Eleventh hunt, round 2, FB: XAS and XMCD of a film with domains, from the
stacks to the moments, with a film whose moments are known."""

from __future__ import annotations

import math
import os
import unittest
import unittest.mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import moment_maps as mm
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.models import ImageStack
from pyathina.moment_maps_dialog import MomentMapsDialog
from tests.main_window_case import MainWindowTestCase, set_scaling

ENERGIES = np.arange(690.0, 745.01, 0.5)
STEPS = xe.EdgeSteps(pre=695.0, edges=(706.8, 719.9), post=740.0, width=1.5, average=0.6)
HOLES, ORBITAL, SPIN = 3.39, 0.085, 1.98  # iron
WHITE_LINES = (4.2, 1.9)  # their areas above the steps


def line(x, centre: float, area: float, fwhm: float = 1.8) -> np.ndarray:
    sigma = fwhm / 2.3548200450309493
    return area * np.exp(-0.5 * ((np.asarray(x) - centre) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


def film(x, helicity: int, along: float = 1.0) -> np.ndarray:
    """μ± of an iron film whose moments lie ``along`` (a cosine) the beam: the
    XMCD that the sum rules (Chen et al. 1995) ask for."""
    r = 2.0 * sum(WHITE_LINES)
    q = -3.0 * r * ORBITAL / (4.0 * HOLES)
    p = (-SPIN * r / HOLES + 4.0 * q) / 6.0
    first, second = (0.5 + np.arctan(2.0 * (np.asarray(x) - edge) / 1.5) / math.pi for edge in STEPS.edges)
    xas = (2.0 * first + second) / 3.0 + line(x, 708.0, WHITE_LINES[0]) + line(x, 721.0, WHITE_LINES[1])
    return xas + 0.5 * helicity * along * (line(x, 707.8, p) + line(x, 720.9, q - p))


def settings(**changes) -> sr.SumRuleSettings:
    made = sr.SumRuleSettings(steps=STEPS.copy(), element="Fe", holes=HOLES)
    for name, value in changes.items():
        setattr(made, name, value)
    return made


COSINES = np.array([[1.0, -1.0, 0.5], [-0.25, 0.0, 1.0]])


def stack(x, helicity: int) -> np.ndarray:
    """One pixel for each of COSINES."""
    return np.stack([film(x, helicity, c) for c in COSINES.ravel()], axis=1).reshape(len(x), *COSINES.shape) + 0.3


class MomentMapTests(unittest.TestCase):
    def assert_moments(self, maps: mm.MomentMaps) -> None:
        np.testing.assert_allclose(maps.spin, SPIN * COSINES, atol=0.01 * SPIN)
        np.testing.assert_allclose(maps.orbital, ORBITAL * COSINES, atol=0.03 * ORBITAL)

    def test_an_energy_without_values_is_left_out(self) -> None:
        # I₀ was 0 at one energy: the sum rules of an area left the point
        # out, the maps were empty in every pixel.
        w1, w2 = stack(ENERGIES, 1), stack(ENERGIES, -1)
        self.assert_moments(mm.pixel_moments(ENERGIES, w1, w2, settings(), split=714.0))
        w1[50] = np.nan  # 715 eV
        maps = mm.pixel_moments(ENERGIES, w1, w2, settings(), split=714.0)
        self.assert_moments(maps)
        self.assertEqual(maps.empty_layers, ((50,), ()))
        w2[[3, 90]] = np.inf
        maps = mm.pixel_moments(ENERGIES, w1, w2, settings(), split=714.0)
        self.assert_moments(maps)
        self.assertEqual(maps.empty_layers, ((50,), (3, 90)))
        # w2 scanned the other way: each stack leaves its own out.
        maps = mm.pixel_moments(ENERGIES, w1, w2[::-1], settings(), split=714.0, x2=ENERGIES[::-1])
        self.assert_moments(maps)
        record = mm.maps_record(maps, settings(), {})
        self.assertEqual(record["layers_without_values"], {"w1": [50], "w2": [20, 107]})

    def test_what_is_left_must_do(self) -> None:
        w1, w2 = stack(ENERGIES, 1), stack(ENERGIES, -1)
        w1[7:] = np.nan
        with self.assertRaisesRegex(ValueError, "at least eight"):
            mm.pixel_moments(ENERGIES, w1, w2, settings(), split=714.0)
        with self.assertRaisesRegex(ValueError, "same energies"):
            mm.pixel_moments(ENERGIES, stack(ENERGIES, 1), w2[:-1], settings(), split=714.0)


class SumRuleChainTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules", "moment_maps")

    def add(self, name: str, data, energies, unit: str = "eV"):
        made = ImageStack(np.asarray(data, dtype=np.float32), name=name)
        z = made.data_array.coords["z"].copy(data=np.asarray(energies, dtype=np.float64))
        z.attrs.update(long_name="Photon energy", units=unit)
        made = ImageStack.from_xarray(made.data_array.assign_coords(z=z), name=name)
        item_id = self.window.add_stack_to_experiment(made)
        return self.window.experiment.get(item_id)

    def sum_rules_of(self, w1, w2, region: str = "image"):
        """The sum rules window on w1 and w2, its settings those of the film."""
        self.window.workspace.select_datasets([w1.item_id, w2.item_id])
        self.window.open_sum_rules()
        window = self.window.sum_rules_window
        window.cmb_region.setCurrentIndex(window.cmb_region.findData(region))
        self.window._update_sum_rules_spectra()
        if window.settings is not None:
            window.settings.steps = STEPS.copy()
            window.settings.holes = HOLES
            window.refresh()
        return window

    def moment_maps(self, binning: int = 1, *, fitted: bool = False) -> dict:
        """The maps of the sum rules window, by name."""
        before = {item.item_id for item in self.window.experiment.items()}

        def accept(dialog):
            dialog.cmb_binning.setCurrentIndex(dialog.cmb_binning.findData(binning))
            dialog.cmb_each_pixel.setCurrentIndex(dialog.cmb_each_pixel.findData(fitted))
            return QDialog.DialogCode.Accepted

        with unittest.mock.patch.object(MomentMapsDialog, "exec", accept), unittest.mock.patch.object(
            QMessageBox, "information"  # what to know about the maps
        ) as said:
            self.window.make_moment_maps()
            self.assertTrue(self._wait_until(lambda: not self.window._background_calls))
        return {
            item.name: item for item in self.window.experiment.items() if item.item_id not in before
        }

    def test_one_helicity_in_ev_and_one_in_kev(self) -> None:
        # "w1 and w2 overlap on fewer than eight energies", though they were
        # the same energies.
        w1 = self.add("cp", stack(ENERGIES, 1), ENERGIES)
        w2 = self.add("cm", stack(ENERGIES, -1)[::-1], ENERGIES[::-1] / 1000.0, "keV")
        window = self.sum_rules_of(w1, w2)
        self.assertIsNotNone(window.result, window.lbl_summary.text())
        self.assertAlmostEqual(window.result.moments["spin"], SPIN * COSINES.mean(), delta=0.01)
        for fitted in (False, True):
            maps = self.moment_maps(fitted=fitted)
            np.testing.assert_allclose(maps["m_spin_eff"].stack.data[0], SPIN * COSINES, atol=0.01 * SPIN)

    def save_area(self, item, col0: int, row0: int, col1: int, row1: int):
        """The Z profile of the pixels from (col0, row0) to (col1, row1),
        saved."""
        if item.item_id not in self.window.stack_display_windows:
            self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        self.window._set_active_window(item.item_id, display)
        x, y = display.stack.x_coords, display.stack.y_coords
        display.viewer.set_rectangle_roi(QRectF(QPointF(x[col0], y[row0]), QPointF(x[col1], y[row1])))
        self.window.plot_z_profile()
        self.window.save_z_profile()
        return list(self.window.experiment.items())[-1]

    def test_an_area_of_w2_after_w1_got_another_scale(self) -> None:
        # The micrometres of the area were looked up on w1's new axes: another
        # place in both stacks.
        wide = [np.repeat(np.repeat(stack(ENERGIES, sign), 4, axis=1), 4, axis=2) for sign in (1, -1)]
        w1, w2 = (self.add(name, data, ENERGIES) for name, data in zip(("cp", "cm"), wide))
        for item in (w1, w2):
            item.stack = item.stack.with_linear_axis_ranges(
                x_range=(0.0, 11.0), y_range=(0.0, 7.0), axis_units={"x": "µm", "y": "µm"}
            )
        # COSINES 0.5 (row 0, column 2) and -0.25 (row 1, column 0).
        areas = [self.save_area(w2, 9, 1, 10, 2), self.save_area(w2, 1, 5, 2, 6)]
        window = self.sum_rules_of(w1, w2)
        window.set_bar.choose(window.set_bar.sets()[0].key)
        window.set_bar.show_item(areas[0].item_id)
        self.window._update_sum_rules_spectra()
        self.assertAlmostEqual(window.result.moments["spin"], 0.5 * SPIN, delta=0.01)
        item = self.window.experiment.get(w1.item_id)
        item.stack = item.stack.with_linear_axis_ranges(x_range=(0.0, 5.5), y_range=(0.0, 3.5))
        self.window._update_sum_rules_spectra()
        self.assertAlmostEqual(window.result.moments["spin"], 0.5 * SPIN, delta=0.01)
        self.assertIn("4 px", window.lbl_region.text())

    def test_an_area_of_w2_after_w2_got_another_scale(self) -> None:
        # The area goes to the new axes of w2, which are not those of w1: looked
        # up there it was another area (-1.98 μB instead of 0.99).
        wide = [np.repeat(np.repeat(stack(ENERGIES, sign), 4, axis=1), 4, axis=2) for sign in (1, -1)]
        w1, w2 = (self.add(name, data, ENERGIES) for name, data in zip(("cp", "cm"), wide))
        for item in (w1, w2):
            item.stack = item.stack.with_linear_axis_ranges(
                x_range=(0.0, 11.0), y_range=(0.0, 7.0), axis_units={"x": "µm", "y": "µm"}
            )
        areas = [self.save_area(w2, 9, 1, 10, 2), self.save_area(w2, 1, 5, 2, 6)]
        window = self.sum_rules_of(w1, w2)
        window.set_bar.choose(window.set_bar.sets()[0].key)
        window.set_bar.show_item(areas[0].item_id)
        for x_range, y_range in (((3.0, 14.0), (0.0, 7.0)), ((0.0, 5.5), (0.0, 3.5))):
            with self.subTest(x_range):
                set_scaling(self.window, self.window.experiment.get(w2.item_id), x_range, y_range)
                self.window._update_sum_rules_spectra()
                self.assertAlmostEqual(window.result.moments["spin"], 0.5 * SPIN, delta=0.01)


if __name__ == "__main__":
    unittest.main()
