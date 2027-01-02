"""Peak fits, their backgrounds, Fit maps, Quantify and Calibrate on curves
with a known answer: the same numbers on any offset, in any order of the
readings, with a gap, for a doublet's partner alone, and with Doublet off."""

from __future__ import annotations

import unittest
from itertools import permutations
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

from pyathina import energy_calibration as ec
from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina import quantify as qf
from pyathina import xps_background as xb
from pyathina.app_peak_fit import CALIBRATION_METADATA_KEY
from pyathina.calibrate_dialog import CalibrateDialog, Calibration, signed
from pyathina.peak_fit_window import PeakFitWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

P = pf.Parameter
AREA = np.sqrt(np.pi / np.log(2.0)) / 2.0  # of a Gaussian of height 1 and width 1


def line(position, height=100.0, width=1.0, **more) -> pf.Component:
    return pf.Component(shape="gaussian", position=P(position), height=P(height), fwhm_g=P(width), **more)


def fixed(component: pf.Component, *names: str) -> pf.Component:
    for name in names:
        getattr(component, name).fixed = True
    return component


class SolverTests(unittest.TestCase):
    def test_any_offset(self) -> None:
        # The solver stopped at a share of the largest number: on 1e10 a line
        # stayed where it started.
        x = np.linspace(700.0, 720.0, 401)
        for offset in (0.0, 2e2, 1e10, -1e10):
            for scale in (1e-3, 1.0, 1e3):
                y = scale * (offset + pf.gaussian(x, 709.8, 100.0, 1.0))
                start = line(710.0, 80.0 * scale)
                start.fwhm_g.value = 1.2
                model = pf.FitModel(
                    background="constant", offset=P(0.9 * offset * scale), fit_range=(700.0, 720.0), components=[start]
                )
                found = pf.fit_spectrum(model, x, y)
                peak = found.model.components[0]
                self.assertTrue(found.success)
                self.assertAlmostEqual(peak.position.value, 709.8, delta=1e-4)
                self.assertAlmostEqual(peak.height.value / scale, 100.0, delta=1e-2)
                self.assertAlmostEqual(peak.fwhm_g.value, 1.0, delta=1e-4)

    def test_the_errors_are_those_of_the_derivatives(self) -> None:
        x = np.linspace(700.0, 720.0, 201)
        rng = np.random.default_rng(3)
        y = 50.0 + 2.0 * (x - 700.0) + pf.gaussian(x, 709.0, 100.0, 1.5) + rng.normal(0.0, 2.0, x.size)
        found = pf.fit_model(pf.FitModel(background="linear", components=[line(709.2, 90.0)]), x, y)
        peak = found.model.components[0]
        at, height, width = (peak.position.value, peak.height.value, peak.fwhm_g.value)
        shape = pf.gaussian(x, at, 1.0, width)
        u = (x - at) / width
        slope = 8.0 * np.log(2.0) * height * shape * u / width
        jacobian = np.column_stack([slope, shape, slope * u, np.ones(x.size), x - x[0]])
        for covariance, each in zip(
            pf.error_covariances(jacobian, found.evaluation.total - found.y, found.rse**2), ("even", "error")
        ):
            expected = np.sqrt(np.diag(covariance))[:3]
            given = [
                (p.even_error if each == "even" and p.even_error is not None else p.error)
                for p in (peak.position, peak.height, peak.fwhm_g)
            ]
            if each == "error":
                np.testing.assert_array_less(expected * (1.0 - 1e-5), given)
            else:
                np.testing.assert_allclose(given, expected, rtol=1e-5)

    def test_the_partner_alone_does_not_tell_position_and_splitting(self) -> None:
        for at in (707.0, 0.0, 1400.0):
            x = at + np.linspace(11.0, 15.0, 201)
            y = pf.gaussian(x, at + 13.1, 50.0, 1.0)
            for both in (False, True):
                xs = at + np.linspace(-3.0, 15.0, 901) if both else x
                ys = pf.gaussian(xs, at, 100.0, 1.0) + pf.gaussian(xs, at + 13.1, 50.0, 1.0) if both else y
                pair = fixed(line(at + 0.1, doublet=True, splitting=P(13.0), ratio=P(0.5)), "height", "fwhm_g", "ratio")
                peak = pf.fit_spectrum(pf.FitModel(background="none", components=[pair]), xs, ys).model.components[0]
                self.assertAlmostEqual(peak.position.value + peak.splitting.value, at + 13.1, places=4)
                self.assertEqual(np.isfinite([peak.position.error, peak.splitting.error]).tolist(), [both, both])

    def test_a_partner_in_a_narrow_range(self) -> None:
        # ΔE was kept within ten times the width of the range.
        for sign in (1.0, -1.0):
            x = 707.0 + sign * np.linspace(12.6, 13.6, 101)
            y = pf.gaussian(x, 707.0 + sign * 13.1, 350.0, 1.0)
            pair = fixed(line(707.0, 700.0, doublet=True, splitting=P(sign * 13.0), ratio=P(0.5)), "position", "ratio")
            found = pf.fit_spectrum(pf.FitModel(background="none", components=[pair]), x, y)
            self.assertAlmostEqual(found.model.components[0].splitting.value, sign * 13.1, places=4)
            self.assertAlmostEqual(found.model.components[0].height.value, 700.0, delta=0.1)


class BackgroundTests(unittest.TestCase):
    def test_a_gap_keeps_the_shirley_coefficient(self) -> None:
        full = np.linspace(702.0, 712.0, 501)
        for binding in (True, False):
            model = pf.FitModel(
                background="shirley", offset=P(300.0), shirley=P(0.08), binding_energy=binding,
                fit_range=(702.0, 712.0),
                components=[fixed(line(707.0, 1000.0, 0.6), "position", "height", "fwhm_g")],
            )
            truth = pf.evaluate(model, full)
            # By another way: k × the area on the low side.
            above = np.array([1000.0 * 0.6 * AREA]) * (1.0 if binding else 0.0)
            np.testing.assert_allclose(truth.background[-1:], 300.0 + 0.08 * above, rtol=1e-5)
            for gap in ((706.4, 707.6), (700.0, 706.0), (709.0, 715.0)):
                keep = (full <= gap[0]) | (full >= gap[1])
                start = model.copy()
                start.shirley.value, start.offset.value = 0.2, 250.0
                for y in (truth.total[keep], None):
                    x = full[keep] if y is not None else full
                    y = y if y is not None else np.where(keep, truth.total, np.nan)
                    found = pf.fit_spectrum(start, x, y).model
                    self.assertAlmostEqual(found.shirley.value, 0.08, places=4)
                    self.assertAlmostEqual(found.offset.value, 300.0, delta=0.1)

    def test_readings_of_one_energy_in_any_order(self) -> None:
        for row in ((800.0,), (780.0, 800.0, 820.0), (500.0, 800.0, 1100.0)):
            x = np.r_[700.0:705.0, [705.0] * len(row), 706.0:715.0]
            for method in ("linear", "shirley", "tougaard"):
                curves = []
                for order in permutations(row):
                    y = np.r_[100, 100, 100, 115, 365, order, 470, 280, 300, 390, 300, 255, 250, 250, 250].astype(float)
                    for step in (1, -1):
                        curve, details = xb.xps_background(
                            x[::step], y[::step], method=method, edge_points=3, integrate_to_high_x=True,
                        )
                        curves.append(curve[::step])
                        moved = xb.moved_by_its_ends(x[::step], y[::step], curve, details) if method != "linear" else []
                        for each in moved:
                            self.assertEqual(each.shape, x.shape)
                            self.assertEqual(np.ptp(each[::step][x == 705.0]), 0.0)
                np.testing.assert_allclose(curves, np.broadcast_to(curves[0], np.shape(curves)), rtol=1e-12)
                # As the one reading that is their mean.
                once, _details = xb.xps_background(
                    np.unique(x), np.r_[100, 100, 100, 115, 365, 800, 470, 280, 300, 390, 300, 255, 250, 250, 250],
                    method=method, edge_points=3, integrate_to_high_x=True,
                )
                np.testing.assert_allclose(curves[0], np.interp(x, np.unique(x), once), rtol=1e-12)

    def test_one_energy_is_too_few(self) -> None:
        with self.assertRaisesRegex(ValueError, "two energies"):
            xb.xps_background([700.0] * 3, [1.0, 2.0, 3.0], method="tougaard")

    def test_steps_do_not_hide_an_uncertain_area(self) -> None:
        x = np.linspace(700.0, 720.0, 401)
        noise = np.random.default_rng(42).normal(0.0, 4.0, x.size)
        noise[:3] = noise[-3:] = [-2.0, 0.0, 2.0]
        unit = pf.gaussian(x, 705.0, 1.0, 1.0)
        for background in ("shirley_data", "tougaard_data"):
            for step in (0.0, 10.0, 50.0):
                lines = [fixed(line(705.0, 15.0), "position", "fwhm_g")]
                lines += [
                    fixed(pf.Component(shape="step_erf", position=P(at), height=P(height), fwhm_g=P(0.5)),
                          "position", "height", "fwhm_g")
                    for at, height in ((710.0, step), (716.0, -step)) if step
                ]
                model = pf.FitModel(background=background, end_points=3, components=lines)
                y = 1000.0 + noise + pf.evaluate(model, x).total
                found = pf.fit_spectrum(model, x, y)
                # By moving the readings at the ends themselves.
                changes = []
                for ends in (slice(0, 3), slice(-3, None)):
                    moved = y.copy()
                    moved[ends] += 1e-3
                    change = pf.data_background(model, x, moved) - found.data_background
                    changes.append(float(unit @ change) / float(unit @ unit) / 1e-3)
                error = found.background_details["end_error"] * np.hypot(*changes)
                self.assertAlmostEqual(
                    found.background_details["area_uncertainty"] * found.model.components[0].height.value / error,
                    1.0, delta=0.01,
                )
                self.assertTrue(pf.background_unsure(found.background_details))

    def uncertainty(self, lines, y, x) -> tuple[pf.FitResult, float]:
        """The fit of ``lines`` to ``y``, and how much its area moves when the
        readings at the ends, which make the background, scatter a little."""
        model = pf.FitModel(background="shirley_data", fit_range=(700.0, 720.0), components=lines)
        fit = pf.fit_model(model, x, y)

        def area(found: pf.FitResult) -> float:
            return sum(row["area"] or 0.0 for row in pf.component_table(found.model))

        small = 0.02
        details = pf.data_background_details
        rng = np.random.default_rng(4)
        moved = []
        for _ in range(30):
            ends = y.copy()
            scatter = small * fit.background_details["end_error"] * np.sqrt(3.0)
            ends[[0, 1, 2, -3, -2, -1]] += scatter * rng.normal(size=6)
            background = details(model, x, ends)
            with patch.object(pf, "data_background_details", return_value=background):
                moved.append(area(pf.fit_model(fit.model, x, y)))
        return fit, float(np.sqrt(np.mean((np.array(moved) - area(fit)) ** 2))) / area(fit) / small

    def test_a_step_that_is_not_there(self) -> None:
        # Its height at the limit 0 took up a part of what the ends do.
        x = np.linspace(700.0, 720.0, 121)
        for seed in (0, 1, 5, 6, 7, 8):
            y = 100.0 + pf.gaussian(x, 705.0, 100.0, 1.5) + pf.gaussian(x, 712.0, 50.0, 1.5)
            y += np.random.default_rng(seed).normal(0.0, 2.0, x.size)
            step = fixed(pf.Component(shape="step_erf", position=P(709.0), height=P(5.0), fwhm_g=P(0.8)),
                         "position", "fwhm_g")
            fit, scatter = self.uncertainty([line(705.1, 90.0, 1.4), line(712.0, 45.0, 1.4), step], y, x)
            self.assertAlmostEqual(fit.model.components[2].height.value, 0.0, delta=1e-3)
            self.assertAlmostEqual(fit.background_details["area_uncertainty"] / scatter, 1.0, delta=0.25)
            # Fit maps calculate it in their own way: with the same lines, the same.
            held = fit.model.copy()
            for component in held.components:
                fixed(component, "position", "fwhm_g")
            alone = pf.fit_model(held, x, y).background_details["area_uncertainty"]
            with patch.object(pf, "area_uncertainty", side_effect=pf.area_uncertainty) as told, \
                    patch.object(pf, "background_unsure", side_effect=pf.background_unsure) as asked:
                fm.fit_maps(held, x, y[:, None, None], fm.FitMapOptions(leave_out=0.0))
            self.assertEqual(told.call_count, 1)
            self.assertAlmostEqual(asked.call_args.args[0]["area_uncertainty"] / alone, 1.0, delta=1e-3)

    def test_a_line_that_is_not_there(self) -> None:
        # Put on the noise, narrower than the steps, it made the areas uncertain by thousands of %.
        x = np.linspace(700.0, 720.0, 121)
        for seed in range(10):
            y = 100.0 + pf.voigt(x, 705.0, 100.0, 1.2, 0.5) + np.random.default_rng(seed).normal(0.0, 2.0, x.size)
            absent = pf.Component(shape="voigt", position=P(712.0), height=P(5.0), fwhm_g=P(1.2), fwhm_l=P(0.5))
            model = pf.FitModel(
                background="shirley_data", fit_range=(700.0, 720.0), components=[line(705.0, 90.0, 1.2), absent]
            )
            self.assertLess(pf.fit_model(model, x, y).background_details["area_uncertainty"], 0.1)


class MapTests(unittest.TestCase):
    def maps(self, model, x, stack, **options) -> fm.FitMaps:
        return fm.fit_maps(model, x, stack, fm.FitMapOptions(leave_out=0.0, **options))

    def test_the_order_of_the_energies_changes_nothing(self) -> None:
        # The errors of a falling or shuffled axis were those of its jumps.
        x = np.linspace(700.0, 720.0, 201)
        rng = np.random.default_rng(42)
        y = 50.0 + 0.1 * (x - 700.0) + rng.normal(0.0, 1.0, x.size)
        y += pf.gaussian(x, 703.0, 20.0, 1.2) + pf.gaussian(x, 717.0, 2.0, 1.2)
        found = []
        for order in (np.arange(201), np.arange(201)[::-1], np.r_[:170, 170 + rng.permutation(31)]):
            model = pf.FitModel(
                background="tougaard_data", end_points=3, fit_range=(700.0, 720.0),
                components=[fixed(line(at, height, 1.2), "position") for at, height in ((703.0, 20.0), (717.0, 2.0))],
            )
            result = pf.fit_model(model, x[order], y[order])
            maps = self.maps(model, x[order], y[order, None, None], widths=True)
            found.append([result.background_details["area_uncertainty"], maps.unsure_background])
        np.testing.assert_allclose(found, np.broadcast_to(found[0], (3, 2)), rtol=1e-4)

    def test_as_many_energies_as_heights(self) -> None:
        for shape in ("step_erf", "gaussian"):
            lines = [fixed(line(701.0, 100.0, 0.5, name="A"), "position", "fwhm_g"),
                     fixed(line(703.0, 50.0, 0.5, name="B"), "position", "fwhm_g"),
                     fixed(line(704.0, 40.0, 0.5, name="C"), "position", "fwhm_g")]
            lines[2].shape = shape
            model = pf.FitModel(background="none", fit_range=(700.0, 705.0), components=lines)
            # (Three readings tell three heights; the fourth is missing in one pixel.)
            x = np.array([701.0, 702.0, 703.0, 705.0 if shape == "step_erf" else 704.0])
            y = np.repeat(pf.evaluate(model, x).total[:, None, None], 2, axis=2)
            y[1, 0, 1] = np.nan
            for component in lines:
                component.height.value = 20.0
            maps = self.maps(model, x, y)
            self.assertEqual(maps.failed, 0)
            np.testing.assert_allclose(maps.maps["A area"], [[100.0 * 0.5 * AREA] * 2], rtol=1e-4)
            np.testing.assert_allclose(maps.maps["B area"], [[50.0 * 0.5 * AREA] * 2], rtol=1e-4)
            self.assertTrue(np.isfinite(maps.maps["B area %"]).all())
            # The second goes through all its points: no measure of the fit (0 was the best of the map).
            self.assertEqual(np.isfinite(maps.maps["residual"]).tolist(), [[True, False]])
            full = self.maps(model, x[[0, 2, 3]], y[[0, 2, 3]])
            np.testing.assert_allclose(full.maps["A area"], [[100.0 * 0.5 * AREA] * 2], rtol=1e-4)
            self.assertTrue(np.isnan(full.maps["residual"]).all())

    def test_pixels_with_gaps_are_those_of_the_window(self) -> None:
        x = np.linspace(700.0, 720.0, 41)
        rng = np.random.default_rng(8)
        for background in ("linear", "shirley", "shirley_data"):
            model = pf.FitModel(
                background=background, offset=P(20.0), slope=P(0.5), shirley=P(0.05, True), fit_range=(701.0, 719.0),
                components=[fixed(line(706.0, name="A"), "position", "fwhm_g"),
                            fixed(line(712.0, 50.0, name="B"), "position", "fwhm_g")],
            )
            stack = pf.evaluate(model, x).total[:, None] + rng.normal(0.0, 1.0, (41, 6))
            stack[rng.integers(5, 36, 4), [1, 2, 2, 4]] = np.nan
            maps = self.maps(model, x, stack[:, None, :])
            for pixel in range(6):
                alone = pf.fit_spectrum(model, x, stack[:, pixel])
                for component in alone.model.components:
                    self.assertAlmostEqual(
                        maps.maps[f"{component.name} area"][0, pixel],
                        component.height.value * AREA, delta=1e-3 * component.height.value,
                    )
                self.assertAlmostEqual(maps.maps["residual"][0, pixel], alone.rse, places=5)

    def test_a_width_held_by_another_line(self) -> None:
        # Of B one energy has a value: not its height and its width, whichever
        # of the two lines holds the width.
        x = np.linspace(700.0, 730.0, 601)
        y = 300.0 + pf.gaussian(x, 710.0, 100.0, 0.6) + pf.gaussian(x, 720.0, 10.0, 0.6)
        thin = np.isclose(x % 5.0, 0.0)
        stack = np.stack([y, np.where(thin, y, np.nan)], axis=1)[:, None, :]
        for holder in (0, 1):
            lines = [fixed(line(at, height, 0.4, name=name), "position")
                     for name, at, height in (("A", 710.0, 100.0), ("B", 720.0, 10.0))]
            lines[1 - holder].widths_from = lines[holder].uid
            model = pf.FitModel(
                background="constant", offset=P(300.0, True), fit_range=(700.0, 730.0), components=lines
            )
            maps = self.maps(model, x, stack, widths=True)
            np.testing.assert_allclose(maps.maps["B area"][0], [6.0 * AREA, np.nan], rtol=1e-3)
            self.assertEqual(maps.undetermined, 1)
            # With B alone in the fit range there is nothing to make maps of.
            model.fit_range = (715.0, 730.0)
            with self.assertRaisesRegex(ValueError, "do not determine the width of B"):
                self.maps(model, x[thin], stack[thin, :, :1], widths=True)

    def test_an_absent_line_has_no_position(self) -> None:
        x = np.linspace(700.0, 714.0, 281)
        noise = np.where(x < 706.0, np.random.default_rng(42).normal(0.0, 0.1, x.size), 0.0)
        base = 200.0 + pf.gaussian(x, 704.0, 80.0, 1.0) + noise
        stack = np.stack([base + pf.gaussian(x, 710.0, height, 1.0) for height in (0.0, 10.0)], axis=1)[:, None, :]
        for start in (709.8, 710.2):
            model = pf.FitModel(
                background="constant", offset=P(200.0, True), fit_range=(700.0, 714.0),
                components=[fixed(line(704.0, 80.0, name="A"), "position", "fwhm_g"),
                            fixed(line(start, 10.0, name="B"), "fwhm_g")],
            )
            maps = self.maps(model, x, stack, positions=True, position_window=0.5)
            self.assertTrue(np.isnan(maps.maps["B position"][0, 0]))
            self.assertAlmostEqual(maps.maps["B position"][0, 1], 710.0, delta=0.01)
            self.assertEqual(maps.undetermined, 1)
            self.assertTrue(any("or its position within ± 0.5 eV (left empty)" in said for said in maps.remarks()))

    def test_any_offset(self) -> None:
        x = np.linspace(700.0, 720.0, 201)
        for offset in (200.0, 1e10):
            y = (offset + pf.gaussian(x, 709.8, 100.0, 1.0))[:, None, None]
            for moving in (False, True):
                model = pf.FitModel(
                    background="constant", offset=P(offset), fit_range=(700.0, 720.0),
                    components=[fixed(line(710.0 if moving else 709.8, 80.0, name="A"), "fwhm_g")],
                )
                maps = self.maps(model, x, y, positions=moving)
                self.assertAlmostEqual(float(maps.maps["A area"][0, 0]), 100.0 * AREA, delta=0.02)
                if moving:
                    self.assertAlmostEqual(float(maps.maps["A position"][0, 0]), 709.8, delta=1e-3)


class QuantifyTests(unittest.TestCase):
    def test_the_partner_in_the_range_is_its_own_area(self) -> None:
        # The sum of both counted for the 2p1/2 when the name told no level.
        # (Lorentzian lines 4 eV apart, 2 eV wide: each within ± 2 eV of its centre.)
        each = 200.0 * np.arctan(2.0)
        for name in ("Fe 2p3/2", "Fe 2p", "Peak 1", "Fe"):
            pair = pf.Component(
                shape="lorentzian", name=name, position=P(707.0), height=P(100.0), fwhm_l=P(2.0),
                doublet=True, splitting=P(4.0), ratio=P(0.5),
            )
            model = pf.FitModel(background="none", components=[pair])
            for fit_range, area in (((709.0, 713.0), each / 2.0), ((705.0, 709.0), each)):
                model.fit_range = fit_range
                [found] = qf.populations_from_model(model, "scan_014")
                self.assertAlmostEqual(found.area, area, delta=1e-4 * area)


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("calibrate")
        self.addCleanup(app_settings().remove, "calibrate")

    def test_doublet_off_while_the_axis_is_corrected(self) -> None:
        x = np.linspace(690.0, 725.0, 701)
        y = 30.0 + pf.gaussian(x, 707.0, 1000.0, 0.6)
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        pair = window.add_component("gaussian")
        pair.position.value, pair.doublet, pair.splitting = 707.0, True, P(13.1, True)
        window.cards[pair.uid].refresh()
        window.show()

        def toggle() -> None:
            box = window.cards[pair.uid].chk_doublet
            before = box.isChecked()
            QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))
            self.assertNotEqual(window.cards[pair.uid].chk_doublet.isChecked(), before)

        for hidden in (False, True):
            for mode, side in (("kinetic", -1.0), ("binding", 1.0)):
                if hidden:
                    toggle()
                window.cmb_axis.setCurrentIndex(window.cmb_axis.findData(mode))
                if hidden:
                    toggle()
                self.assertTrue(pair.doublet)
                self.assertAlmostEqual(pair.splitting.value, side * 13.1)

    def dialog(self, lines, **options) -> CalibrateDialog:
        dialog = CalibrateDialog("scan_014", lines, **options)
        self.addCleanup(dispose, dialog)
        return dialog

    def test_a_small_shift_is_shown(self) -> None:
        self.assertEqual([signed(v) for v in (0.0004, -0.0004, 0.00042, 0.006, -0.32, 0.0, 12.0)],
                         ["+0.0004", "−0.0004", "+0.00042", "+0.006", "−0.32", "0", "+12"])
        gold = ec.reference_energy("Au", "4f7/2")
        for apart in (0.0004, 0.006, 0.3):
            dialog = self.dialog([("Au 4f7/2", gold - apart, None), ("Au 4f7/2", gold + apart, None)])
            texts = []
            for index in range(2):
                dialog.cmb_line.setCurrentIndex(index)
                texts.append((dialog.cmb_line.currentText(), dialog.lbl_shift.text()))
            self.assertNotEqual(texts[0][0], texts[1][0])
            self.assertIn("+", texts[0][1])
            self.assertIn("−", texts[1][1])

    def test_a_doublet_named_by_its_subshell(self) -> None:
        for element, shell, level, gap in (("Fe", "2p", "3/2", 13.1), ("Ag", "3d", "5/2", 6.0)):
            energy = ec.reference_energy(element, shell + level)
            x = np.linspace(energy - 3.0, energy + gap + 3.0, 401)
            window = PeakFitWindow(
                x, pf.gaussian(x, energy + 0.2, 100.0, 0.6) + pf.gaussian(x, energy + 0.2 + gap, 50.0, 0.6),
                source_name="Fe", x_label="Binding energy (eV)",
            )
            self.addCleanup(dispose, window)
            window.set_background("none")
            pair = window.add_component("gaussian")
            pair.name, pair.doublet = f"{element} {shell}", True
            pair.position.value, pair.fwhm_g.value = energy + 0.1, 0.6
            pair.splitting, pair.ratio = P(gap, True), P(0.5, True)
            window.run_fit()
            dialog = self.dialog(window.line_positions(), levels=window.line_levels())
            self.assertEqual(dialog.cmb_reference.currentText(), f"{element} {shell}{level}")
            self.assertAlmostEqual(dialog.shift(), -0.2, places=3)


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("calibrate",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def fit_of(self, name: str, x, y, label: str, unit: str) -> PeakFitWindow:
        wave = xr.DataArray(y, dims="energy", coords={"energy": ("energy", x, {"long_name": label, "units": unit})})
        item = self.window.experiment.add_profile(wave, name=name, kind="Igor wave")
        return self.open_fit(item.item_id)

    def open_fit(self, item_id: str) -> PeakFitWindow:
        self.window.display_experiment_item(item_id)
        self.window.open_peak_fit(self.window.saved_profile_windows[item_id], "saved")
        fit = self.window.peak_fit_windows[-1]
        fit.add_component("gaussian")
        self.assertIsNotNone(fit.run_fit())
        return fit

    def notes(self, fit: PeakFitWindow) -> list[float]:
        attrs = self.window.experiment.get(fit.dataset_id).profile.attrs
        return [round(note["shift_axis"], 6) for note in attrs.get(CALIBRATION_METADATA_KEY, [])]

    def test_each_window_takes_its_own_note_back(self) -> None:
        x = np.linspace(80.0, 92.0, 241)
        y = 20.0 + pf.gaussian(x, 84.3, 100.0, 0.8)
        first = self.fit_of("Au_a", x, y, "Binding energy", "eV")
        second = self.fit_of("Au_b", (1486.6 - x) / 1000.0, y, "Kinetic energy", "keV")
        # A second fit of the first's dataset: its note stays while one of the two is shifted.
        third = self.open_fit(first.dataset_id)
        self.assertEqual(first.dataset_id, third.dataset_id)
        chosen = Calibration(-0.3, "Au 4f7/2", 84.0, "C1", 84.3, "open_fits", True)
        accepted = CalibrateDialog.DialogCode.Accepted
        with patch.object(CalibrateDialog, "exec", return_value=accepted), \
                patch.object(CalibrateDialog, "calibration", return_value=chosen):
            first.btn_calibrate.click()
        self.assertEqual((self.notes(first), self.notes(second)), ([-0.3], [0.0003]))
        for button, expected in (
            (second.btn_undo, ([-0.3], [])), (second.btn_redo, ([-0.3], [0.0003])),
            (first.btn_undo, ([-0.3], [0.0003])), (third.btn_undo, ([], [0.0003])),
            (first.btn_redo, ([-0.3], [0.0003])), (third.btn_redo, ([-0.3], [0.0003])),
        ):
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            self.assertEqual((self.notes(first), self.notes(second)), expected)


if __name__ == "__main__":
    unittest.main()
