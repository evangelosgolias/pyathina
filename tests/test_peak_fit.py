"""Peak fitting: line shapes, doublets, linked widths, backgrounds, XAS
normalization, the fit window and saving a fit."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from pyathina import peak_fit as pf
from pyathina.analysis import get_analysis_metadata
from pyathina.app_peak_fit import fit_map_name
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow, _fmt_error, guess_axis_mode
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def au4f(noise: bool = True) -> tuple[np.ndarray, np.ndarray, pf.FitModel]:
    """Au 4f7/2 and 4f5/2 (3.67 eV, 4:3) on an active Shirley background."""
    x = np.linspace(80.0, 92.0, 241)
    truth = pf.FitModel(background="shirley", binding_energy=True, fit_range=(80.0, 92.0))
    truth.components.append(
        pf.Component(
            name="Au 4f7/2", shape="voigt",
            position=pf.Parameter(84.0), height=pf.Parameter(1000.0),
            fwhm_g=pf.Parameter(0.6), fwhm_l=pf.Parameter(0.3),
            doublet=True, partner="Au 4f5/2",
            splitting=pf.Parameter(3.67, True), ratio=pf.Parameter(0.75, True),
        )
    )
    truth.offset.value = 100.0
    truth.shirley.value = 0.08
    y = pf.evaluate(truth, x).total
    if noise:
        y = np.random.default_rng(1).poisson(y).astype(float)
    return x, y, truth


def fe_l23() -> tuple[np.ndarray, np.ndarray]:
    """An Fe L₃,₂ spectrum: two arctan steps 2:1 and two white lines on a
    sloping pre-edge."""
    e = np.linspace(700.0, 730.0, 301)
    steps = pf.step_arctan(e, 708.5, 0.4, 1.0) + pf.step_arctan(e, 721.5, 0.2, 1.0)
    lines = pf.gaussian(e, 708.5, 1.6, 1.6) + pf.gaussian(e, 721.4, 0.7, 2.0)
    noise = np.random.default_rng(2).normal(0.0, 0.005, e.size)
    return e, 2.0 + 0.004 * (e - 700.0) + 0.8 * (steps + lines) + noise


class LineShapeTests(unittest.TestCase):
    def test_heights_and_widths(self) -> None:
        x = np.linspace(-5, 5, 20001)
        for curve, width in (
            (pf.gaussian(x, 0.0, 2.0, 1.2), 1.2),
            (pf.lorentzian(x, 0.0, 2.0, 0.8), 0.8),
        ):
            self.assertAlmostEqual(float(curve.max()), 2.0, places=6)
            self.assertAlmostEqual(pf.fwhm_of(x, curve), width, places=3)
        voigt = pf.voigt(x, 0.0, 3.0, 0.6, 0.3)
        self.assertAlmostEqual(float(voigt.max()), 3.0, places=6)
        # The Olivero–Longbothum width of a Voigt.
        expected = 0.5346 * 0.3 + np.sqrt(0.2166 * 0.3**2 + 0.6**2)
        self.assertAlmostEqual(pf.fwhm_of(x, voigt), expected, places=3)
        # Without a Lorentzian part a Voigt is a Gaussian, and the other way.
        np.testing.assert_allclose(pf.voigt(x, 0, 1, 0.5, 0.0), pf.gaussian(x, 0, 1, 0.5))
        np.testing.assert_allclose(pf.voigt(x, 0, 1, 0.0, 0.5), pf.lorentzian(x, 0, 1, 0.5))

    def test_doniach_sunjic(self) -> None:
        x = np.linspace(80, 90, 2001)
        symmetric = pf.doniach_sunjic(x, 85.0, 1.0, 0.0, 0.4, 0.0)
        np.testing.assert_allclose(symmetric, pf.lorentzian(x, 85.0, 1.0, 0.4), atol=2e-3)
        tailed = pf.doniach_sunjic(x, 85.0, 1.0, 0.3, 0.2, 0.2, tail_to_high_x=True)
        self.assertAlmostEqual(float(tailed.max()), 1.0, places=3)
        above, below = np.interp([86.5, 83.5], x, tailed)
        self.assertGreater(above, 3 * below)  # the tail toward high binding energy
        flipped = pf.doniach_sunjic(x, 85.0, 1.0, 0.3, 0.2, 0.2, tail_to_high_x=False)
        above, below = np.interp([86.5, 83.5], x, flipped)
        self.assertGreater(below, 3 * above)

    def test_doniach_sunjic_under_a_wide_gaussian(self) -> None:
        # A fit whose line does not suit the curve strays to such widths: each
        # try took up to 0.2 s, and the window froze for minutes.
        x = np.linspace(0.0, 6.0, 25)
        convolve, longest = np.convolve, []

        def counted(line, kernel, mode):
            longest.append(line.size * kernel.size)
            return convolve(line, kernel, mode)

        with patch.object(np, "convolve", counted):
            for fwhm_g, fwhm_l in ((2.0, 0.01), (0.3, 0.2), (1e-4, 1e-4), (12.0, 6e-5), (6e-5, 12.0)):
                pf.doniach_sunjic(x, 2.5, 1.0, fwhm_g, fwhm_l, 0.12)
        self.assertEqual(len(longest), 5)
        self.assertLess(max(longest), 3_000_000)  # some milliseconds

    def test_doniach_sunjic_changes_evenly_with_its_values(self) -> None:
        # Where the Gaussian is the narrower one, the last digit of its width
        # decided between 60 and 61 points of the broadening: the line jumped
        # by 3e-6, and a fit, which takes derivatives with steps of 1e-8, gave
        # FWHM G with a ± 25 times too small.
        x = np.linspace(700.0, 730.0, 241)

        def slope(width, step):
            line = [pf.doniach_sunjic(x, 707.0, 1.0, at, 0.5, 0.1) for at in (width - step, width + step)]
            return (line[1] - line[0]) / (2.0 * step)

        for width in np.random.default_rng(3).uniform(0.2, 0.45, 60):
            np.testing.assert_allclose(slope(width, 1e-8), slope(width, 1e-6), rtol=0, atol=1e-4)

    def test_doniach_sunjic_errors_are_the_scatter_of_repeats(self) -> None:
        x = np.linspace(700.0, 730.0, 241)
        truth = pf.FitModel(background="linear", fit_range=(700.0, 730.0), offset=pf.Parameter(300.0))
        truth.components.append(
            pf.Component(
                shape="doniach_sunjic", position=pf.Parameter(707.0), height=pf.Parameter(5000.0),
                fwhm_g=pf.Parameter(0.4), fwhm_l=pf.Parameter(0.5), asymmetry=pf.Parameter(0.1),
            )
        )
        exact = pf.evaluate(truth, x).total
        widths, errors = [], []
        for seed in range(40):
            y = np.random.default_rng(seed).poisson(exact).astype(float)
            fitted = pf.fit_spectrum(truth, x, y)
            turned = pf.fit_spectrum(truth, x[::-1], y[::-1])
            self.assertAlmostEqual(turned.rse / fitted.rse, 1.0, places=5)
            widths.append(fitted.model.components[0].fwhm_g.value)
            errors.append(fitted.model.components[0].fwhm_g.error)
        self.assertGreater(min(errors), 0.5 * np.std(widths))
        self.assertLess(np.median(errors), 1.6 * np.std(widths))

    def test_doniach_sunjic_sharper_than_its_grid(self) -> None:
        # Taken at the points of the grid, a line without a lifetime width had
        # an area from 1.06 to 1.94 (right: 1.498), as the grid happened to lie.
        x = np.linspace(700.0, 730.0, 241)
        # Its Fourier transform is t^-0.1 (α = 0.1) times that of the Gaussian.
        sigma = pf.SIGMA_PER_FWHM
        nodes, weights = np.polynomial.legendre.leggauss(1500)
        end = (9.0 / sigma) ** 0.9
        t = (0.5 * end * (nodes + 1.0)) ** (1.0 / 0.9)

        def line(offset):
            waves = np.exp(1j * np.multiply.outer(offset, t) - 0.5 * (sigma * t) ** 2 + 0.05j * math.pi)
            return np.real(waves @ weights)

        expected = line(715.0 - x) / line(np.linspace(-0.5, 0.5, 5001)).max()
        for begin in np.linspace(0.0, 0.01, 11):
            found = pf.doniach_sunjic(np.r_[700.0 - begin, x], 715.0, 1.0, 1.0, 0.0, 0.1)[1:]
            np.testing.assert_allclose(found, expected, rtol=0, atol=3e-5)
        # The other limits: a Gaussian, and a sharp Voigt line.
        for lifetime in (0.0, 1e-4, 0.003, 0.02):
            np.testing.assert_allclose(
                pf.doniach_sunjic(x, 715.03, 1.0, 1.0, lifetime, 0.0),
                pf.voigt(x, 715.03, 1.0, 1.0, lifetime), rtol=0, atol=1e-5,
            )

    def test_a_metal_line_on_a_doublet_does_not_wander(self) -> None:
        # One line on a 2p doublet: FWHM L goes to its limit, where the line
        # depended on the grid. 4000 evaluations, half a minute, not converged.
        x = np.linspace(700.0, 730.0, 241)
        truth = pf.FitModel(offset=pf.Parameter(300.0), shirley=pf.Parameter(0.04))
        truth.components += [
            pf.Component(
                position=pf.Parameter(707.0), height=pf.Parameter(1500.0), doublet=True,
                splitting=pf.Parameter(13.1), ratio=pf.Parameter(0.5),
            ),
            pf.Component(position=pf.Parameter(710.5), height=pf.Parameter(500.0), fwhm_g=pf.Parameter(1.8)),
        ]
        for seed in (35, 53):
            rng = np.random.default_rng(seed)
            truth.components[0].height.value = rng.uniform(800.0, 3000.0)
            y = rng.poisson(pf.evaluate(truth, x).total).astype(float)
            model = pf.FitModel(background="shirley", fit_range=(700.0, 730.0))
            model.components.append(pf.suggest_component(model, x, y, shape="doniach_sunjic"))
            pf.initialize_background(model, x, y)
            model.components[0].doublet = True
            model.components[0].splitting = pf.Parameter(13.1, True)
            result = pf.fit_spectrum(model, x, y)
            self.assertTrue(result.success)
            self.assertLess(result.evaluations, 200)

    def test_a_fit_keeps_the_metal_lines_that_do_not_change(self) -> None:
        # Each step of one value calculated every line again.
        x = np.linspace(700.0, 730.0, 241)
        model = pf.FitModel(background="constant", fit_range=(700.0, 730.0), offset=pf.Parameter(100.0))
        for position in (706.0, 713.0, 722.0):
            model.components.append(
                pf.Component(
                    shape="doniach_sunjic", position=pf.Parameter(position), height=pf.Parameter(900.0),
                    fwhm_g=pf.Parameter(1.0), fwhm_l=pf.Parameter(0.5),
                )
            )
        y = np.random.default_rng(1).poisson(pf.evaluate(model, x).total).astype(float)
        calls, line = [], pf.doniach_sunjic

        def counted(*args, **kwargs):
            calls.append(args[1])
            return line(*args, **kwargs)

        with patch.object(pf, "doniach_sunjic", counted):
            result = pf.fit_model(model, x, y)
        # Three lines, and one more for each of their 12 values but heights; two
        # more for each of those at the end, for the errors.
        self.assertLessEqual(len(calls), 15 * (result.evaluations + 1) + 2 * 12)
        np.testing.assert_allclose(result.evaluation.total, pf.evaluate(result.model, x).total, rtol=1e-12)

    def test_doniach_sunjic_is_accurate_at_its_top(self) -> None:
        # Without asymmetry the line is a Lorentzian, or a Voigt with a
        # Gaussian width. Straight lines between its grid points and its
        # highest grid point as its maximum left it up to 0.1 % of its
        # height off.
        x = np.linspace(-20.0, 20.0, 4001)
        np.testing.assert_allclose(
            pf.doniach_sunjic(x, 0.0, 1.0, 0.0, 1.0, 0.0), pf.lorentzian(x, 0.0, 1.0, 1.0), atol=5e-5
        )
        np.testing.assert_allclose(
            pf.doniach_sunjic(x, 0.37, 1.0, 0.3, 0.2, 0.0), pf.voigt(x, 0.37, 1.0, 0.3, 0.2), atol=5e-5
        )
        for position in np.linspace(-0.05, 0.05, 11):
            fine = np.linspace(position - 2.0, position + 2.0, 40001)
            for widths in ((0.0, 1.0, 0.0), (0.3, 0.6, 0.15), (1.0, 0.2, 0.3)):
                top = float(pf.doniach_sunjic(fine, position, 1.0, *widths).max())
                self.assertAlmostEqual(top, 1.0, delta=2e-4)

    def test_the_table_measures_lines_much_narrower_than_the_range(self) -> None:
        # Width and area were taken on 4001 even points of the fit range: a
        # line 0.3 wide in a range of 1200 came out 13 % too wide and its
        # area 1.4 % off.
        for fit_range, width in (((0.0, 1200.0), 0.3), ((0.0, 1200.0), 0.8), ((700.0, 740.0), 1.0)):
            with self.subTest(range=fit_range, width=width):
                model = pf.FitModel(background="constant", fit_range=fit_range)
                line = pf.Component(name="G", shape="gaussian")
                line.position.value = 712.137
                line.height.value, line.fwhm_g.value = 5.0, width
                model.components.append(line)
                row = pf.component_table(model)[0]
                self.assertAlmostEqual(row["fwhm"], width, delta=1e-4 * width)
                area = 5.0 * width * np.sqrt(np.pi / (4.0 * np.log(2.0)))
                self.assertAlmostEqual(row["area"], area, delta=1e-4 * area)
        # A doublet of Voigt lines: each row its own line.
        model = pf.FitModel(background="constant", fit_range=(0.0, 1200.0))
        line = pf.Component(name="V", shape="voigt", doublet=True)
        line.position.value, line.height.value = 712.137, 5.0
        line.fwhm_g.value, line.fwhm_l.value = 0.35, 0.25
        line.splitting.value, line.ratio.value = 13.1, 0.5
        model.components.append(line)
        rows = pf.component_table(model)
        expected = 0.5346 * 0.25 + np.sqrt(0.2166 * 0.25**2 + 0.35**2)
        fine = np.linspace(0.0, 1200.0, 2_000_001)
        for index, row in enumerate(rows):
            self.assertAlmostEqual(row["fwhm"], expected, delta=3e-4 * expected)
            reference = pf.trapezoid(fine, pf.component_lines(model, line, fine)[index][1])
            self.assertAlmostEqual(row["area"], reference, delta=1e-4 * reference)
        self.assertAlmostEqual(rows[1]["area"] / rows[0]["area"], 0.5, places=4)

    def test_steps(self) -> None:
        x = np.array([-100.0, 0.0, 100.0])
        for step in (pf.step_arctan(x, 0.0, 2.0, 1.0), pf.step_erf(x, 0.0, 2.0, 1.0)):
            self.assertAlmostEqual(float(step[1]), 1.0)
            self.assertAlmostEqual(float(step[0]), 0.0, places=2)
            self.assertAlmostEqual(float(step[2]), 2.0, places=2)


class FitTests(unittest.TestCase):
    def test_fit_recovers_a_doublet_on_a_shirley_background(self) -> None:
        x, y, _truth = au4f()
        model = pf.FitModel(background="shirley", binding_energy=True, fit_range=(80, 92))
        start = pf.suggest_component(model, x, y)
        self.assertAlmostEqual(start.position.value, 84.0, delta=0.15)
        line = pf.element_line("Au", "4f")
        start.name = line["name"]
        start.doublet = True
        start.partner = line["partner"]
        start.splitting = pf.Parameter(3.67, True)
        start.ratio = pf.Parameter(line["ratio"], True)
        model.components.append(start)
        pf.initialize_background(model, x, y)
        result = pf.fit_model(model, x, y)
        fitted = result.model.components[0]
        self.assertTrue(result.success)
        self.assertAlmostEqual(fitted.position.value, 84.0, delta=0.01)
        self.assertIsNotNone(fitted.position.error)
        self.assertLess(fitted.position.error, 0.01)
        self.assertIsNone(fitted.splitting.error)  # fixed
        self.assertAlmostEqual(fitted.splitting.value, 3.67)
        self.assertGreater(result.r_squared, 0.99)
        self.assertAlmostEqual(result.model.shirley.value, 0.08, delta=0.01)
        rows = pf.component_table(result.model)
        self.assertEqual([row["name"] for row in rows], ["Au 4f7/2", "Au 4f5/2"])
        self.assertAlmostEqual(rows[1]["area"] / rows[0]["area"], 0.75, places=2)
        self.assertAlmostEqual(rows[0]["area_percent"] + rows[1]["area_percent"], 100.0)
        self.assertAlmostEqual(rows[1]["position"], fitted.position.value + 3.67)
        # The model handed in is unchanged: the fit returns a copy.
        self.assertIsNone(model.components[0].position.error)

    def test_a_line_away_from_its_start_is_found_in_every_unit(self) -> None:
        # O 1s, 1 to 2 eV from the table's energy: with heights between 5e3
        # and 1e6 the fit stopped beside the line, with 13 % of its area.
        x = np.arange(526.0, 538.0, 0.1)
        noise = np.random.default_rng(1).normal(0.0, 0.005, x.size)
        for background, shift in (("linear", 1.0), ("constant", 1.5), ("shirley", 2.0)):
            line = pf.voigt(x, 531.0 + shift, 1.0, 0.8, 0.3)
            y = 0.05 + line + noise
            for unit in (1.0, 5e3, 2e4, 9e5, 1e8):
                with self.subTest(background=background, unit=unit):
                    model = pf.FitModel(background=background, fit_range=(526.0, 538.0))
                    model.components.append(pf.Component(
                        name="O 1s", shape="voigt", position=pf.Parameter(531.0),
                        height=pf.Parameter(unit * max(0.05, float(np.interp(531.0, x, y)) - 0.05)),
                        fwhm_g=pf.Parameter(1.0), fwhm_l=pf.Parameter(0.3),
                    ))
                    pf.initialize_background(model, x, y * unit)
                    result = pf.fit_model(model, x, y * unit)
                    self.assertTrue(result.success)
                    found = result.model.components[0]
                    self.assertAlmostEqual(found.position.value, 531.0 + shift, delta=0.02)
                    area = pf.component_table(result.model)[0]["area"] / unit
                    self.assertAlmostEqual(area / pf.trapezoid(x, line), 1.0, delta=0.04)

    def test_the_unit_of_the_intensity_does_not_matter(self) -> None:
        # A spectrum in A (1e-10) came back as the fit was started, and one
        # of 1e9 counts with errors of 1e-20 (2026-12-13).
        x, y, start = au4f()
        line = start.components[0]
        line.position.value, line.height.value, line.fwhm_g.value = 84.2, 700.0, 0.8
        expected = pf.fit_model(start, x, y).model
        self.assertAlmostEqual(expected.components[0].position.value, 84.0, delta=0.01)
        for unit in (1e-13, 1e-10, 1e-4, 1e7, 1e10):
            model = start.copy()
            model.components[0].height.value *= unit
            model.offset.value *= unit
            fitted = pf.fit_model(model, x, y * unit).model
            for name, scale in (("position", 1.0), ("height", unit), ("fwhm_g", 1.0), ("fwhm_l", 1.0)):
                with self.subTest(unit=unit, name=name):
                    this = getattr(fitted.components[0], name)
                    other = getattr(expected.components[0], name)
                    self.assertAlmostEqual((this.value / scale - other.value) / other.error, 0.0, places=4)
                    self.assertAlmostEqual(this.error / scale / other.error, 1.0, places=4)

    @staticmethod
    def _two_states(scale: float) -> tuple[np.ndarray, np.ndarray, pf.FitModel]:
        """Au 4f of the metal and of a second state, ``scale`` times as
        bright as the model of it (whose line is 0.05 eV off)."""
        x = np.linspace(80.0, 92.0, 241)
        y = 200.0 + np.random.default_rng(1).normal(0.0, 3.0, x.size)
        for position, height in ((84.05, 1000.0), (87.72, 750.0), (85.25, 300.0), (88.92, 225.0)):
            y = y + pf.voigt(x, position, height, 0.6, 0.35)
        model = pf.FitModel(background="shirley", fit_range=(80.0, 92.0))
        model.offset.value, model.shirley.value = 200.0, 0.001
        for name, position, height in (("Au", 84.0, 1000.0), ("ox", 85.2, 300.0)):
            model.components.append(pf.Component(
                name=name, position=pf.Parameter(position), height=pf.Parameter(height),
                fwhm_g=pf.Parameter(0.6), fwhm_l=pf.Parameter(0.35), doublet=True,
                splitting=pf.Parameter(3.67, True), ratio=pf.Parameter(0.75, True),
            ))
        model.components[1].widths_from = model.components[0].uid
        return x, scale * y, model

    def test_a_model_of_another_intensity(self) -> None:
        # Four times brighter than its template, the second state was found
        # at 77 eV, and the fit said to be converged.
        for scale in (1e-9, 0.01, 4.0, 1e6):
            with self.subTest(scale=scale):
                x, y, model = self._two_states(scale)
                before = pf.model_to_record(model)
                result = pf.fit_spectrum(model, x, y)
                self.assertEqual(pf.model_to_record(model), before)
                self.assertTrue(result.success)
                metal, oxide = result.model.components
                self.assertAlmostEqual(metal.position.value, 84.05, delta=0.005)
                self.assertAlmostEqual(oxide.position.value, 85.25, delta=0.01)
                self.assertAlmostEqual(metal.height.value / scale, 1000.0, delta=15.0)
                self.assertAlmostEqual(oxide.height.value / scale, 300.0, delta=10.0)
                self.assertFalse(metal.position.fixed or metal.fwhm_g.fixed or oxide.height.fixed)
                self.assertTrue(metal.splitting.fixed and metal.ratio.fixed)

    def test_a_slightly_smaller_sum_of_squares_does_not_take_the_fit_from_too_low_heights(self) -> None:
        # Of 1200 made-up templates 20 times too low, three ended with their
        # lines exchanged, at a sum of squares 1 to 4 % below that of the right
        # fit: within what the noise makes of it (two lines, 200 points).
        class Fit:
            def __init__(self, r_squared: float) -> None:
                self.r_squared = r_squared

        model, start = pf.FitModel(), pf.FitModel()
        for own, taken in ((0.9902, start), (0.9950, model)):  # 2 % smaller, half
            fits = {id(model): Fit(own), id(start): Fit(0.99)}
            with patch.object(pf, "fit_model", side_effect=lambda given, *_x, **_limits: fits[id(given)]), patch.object(
                pf, "_at_the_height_of_the_data", return_value=start
            ):
                self.assertIs(pf.fit_spectrum(model, [], []), fits[id(taken)])

    def test_a_right_fit_that_takes_long_is_kept(self) -> None:
        # A template 20 times too low and 0.2 eV off: 1.80.3 found both lines,
        # in some 900 steps, but not in every unit. With the heights fitted
        # first the shoulder started at 0, and was lost.
        x = np.linspace(80.0, 95.0, 201)
        for unit in (1e-9, 0.04, 1.0, 30.0, 1e4):
            for place, share in ((86.12, 0.09), (86.05, 0.07), (86.3, 0.08)):
                y = 25.0 * unit * (0.2 + pf.gaussian(x, 85.0, 1.0, 0.9) + pf.gaussian(x, place, share, 0.9))
                model = pf.FitModel(background="linear")
                model.offset.value = 0.2 * unit
                for position, height, width in ((85.21, 1.24, 1.05), (85.89, 0.106, 0.84)):
                    model.components.append(pf.Component(
                        shape="gaussian", position=pf.Parameter(position), height=pf.Parameter(height * unit),
                        fwhm_g=pf.Parameter(width),
                    ))
                with self.subTest(unit=unit, place=place):
                    result = pf.fit_spectrum(model, x, y)
                    self.assertGreaterEqual(result.r_squared, pf.fit_model(model, x, y).r_squared - 1e-9)
                    positions = [component.position.value for component in result.model.components]
                    np.testing.assert_allclose(positions, [85.0, place], atol=0.01)

    def test_the_better_of_the_two_starts_is_kept(self) -> None:
        # The fit from the model's own heights finds both lines; the one from
        # the data's heights says converged with the shoulder at 93.4.
        x = np.linspace(80.0, 95.0, 201)
        y = 25.0 * (0.2 + pf.gaussian(x, 85.0, 1.0, 0.9) + pf.gaussian(x, 86.17, 0.17, 0.9))
        model = pf.FitModel(background="linear")
        model.offset.value = 0.2
        for position, height, width in ((85.23, 1.26, 0.85), (86.0, 0.21, 0.92)):
            model.components.append(pf.Component(
                shape="gaussian", position=pf.Parameter(position), height=pf.Parameter(height),
                fwhm_g=pf.Parameter(width),
            ))
        result = pf.fit_spectrum(model, x, y)
        self.assertGreaterEqual(result.r_squared, pf.fit_model(model, x, y).r_squared - 1e-9)
        positions = [component.position.value for component in result.model.components]
        np.testing.assert_allclose(positions, [85.0, 86.17], atol=0.01)

    def test_the_lines_of_a_template_keep_their_places(self) -> None:
        # From heights far below the data's the two lines could change places:
        # as good a fit, with the name of each at the other.
        x = np.linspace(80.0, 95.0, 201)
        random = np.random.default_rng(1)
        for number in range(40):
            apart, second = random.uniform(1.2, 2.0), random.uniform(0.3, 0.9)
            y = pf.gaussian(x, 85.0, 1.0, 0.9) + pf.gaussian(x, 85.0 + apart, second, 0.9)
            y = 100.0 * (0.2 + y + random.normal(0.0, 0.004, x.size))
            model = pf.FitModel(background="linear")
            model.offset.value = 0.2
            for position, height in ((85.0, 1.0), (85.0 + apart, second)):
                model.components.append(pf.Component(
                    shape="gaussian", position=pf.Parameter(position + random.uniform(-0.25, 0.25)),
                    height=pf.Parameter(height * random.uniform(0.7, 1.3)), fwhm_g=pf.Parameter(1.0),
                ))
            with self.subTest(number=number):
                fitted = pf.fit_spectrum(model, x, y).model
                positions = [component.position.value for component in fitted.components]
                np.testing.assert_allclose(positions, [85.0, 85.0 + apart], atol=0.05)

    def test_what_cannot_be_fitted_is_said_in_words(self) -> None:
        # A range without points of the spectrum (another member of a set), and
        # edge steps not placed yet: the fit from the data's heights was tried
        # first, and failed on them with an error of its own.
        x, y, model = self._two_states(4.0)
        model.fit_range = (200.0, 210.0)
        with self.assertRaisesRegex(ValueError, "fewer than three points"):
            pf.fit_spectrum(model, x, y)
        x, y, model = self._two_states(4.0)
        model.background = "edge_steps"
        with self.assertRaisesRegex(ValueError, "Place the edge-step points first"):
            pf.fit_spectrum(model, x, y)

    def test_a_model_of_the_data_s_intensity_is_fitted_as_it_is(self) -> None:
        for scale in (0.6, 1.0, 1.9):
            x, y, model = self._two_states(scale)
            with patch.object(pf, "fit_model", wraps=pf.fit_model) as fits:
                pf.fit_spectrum(model, x, y)
            self.assertEqual(fits.call_count, 1)

    def test_fixed_values_stay_at_another_intensity(self) -> None:
        x, y, model = self._two_states(4.0)
        model.components[1].height = pf.Parameter(1200.0, True)
        model.offset = pf.Parameter(799.0, True)
        fitted = pf.fit_spectrum(model, x, y).model
        self.assertEqual(fitted.components[1].height.value, 1200.0)
        self.assertEqual(fitted.offset.value, 799.0)
        self.assertAlmostEqual(fitted.components[0].position.value, 84.05, delta=0.005)
        self.assertAlmostEqual(fitted.components[0].height.value, 4000.0, delta=60.0)

    @staticmethod
    def _line(position: float, height: float, *, width: float = 0.8, free: tuple[str, ...] = ()) -> pf.Component:
        """A Gaussian of which only ``free`` are fitted."""
        return pf.Component(
            shape="gaussian",
            position=pf.Parameter(position, "position" not in free),
            height=pf.Parameter(height, "height" not in free),
            fwhm_g=pf.Parameter(width, "fwhm_g" not in free),
        )

    def test_no_error_for_what_the_data_do_not_determine(self) -> None:
        # Two lines at one place had ± 0.7 on their heights, of which only
        # the sum is known, and a line beside the data ± 0 (2026-12-13).
        x = np.linspace(80.0, 92.0, 241)
        line = pf.gaussian(x, 84.0, 1.0, 0.8)
        y = 1000.0 * line + 200.0 + np.random.default_rng(1).normal(0.0, 5.0, x.size)
        model = pf.FitModel(background="constant", fit_range=(80.0, 92.0))
        model.components = [self._line(84.0, height, free=("height",)) for height in (300.0, 500.0)]
        result = pf.fit_model(model, x, y)
        heights = [component.height for component in result.model.components]
        self.assertAlmostEqual(sum(height.value for height in heights), 1000.0, delta=5.0)
        for height in heights:
            self.assertTrue(math.isnan(height.error))
        # The offset is determined: as in the straight line y = h·line + c.
        # (One degree of freedom less: the second height was counted.)
        expected = result.rse * math.sqrt(
            np.sum(line**2) / (x.size * np.sum(line**2) - np.sum(line) ** 2)
        )
        offset = result.model.offset  # (from 40 points on the larger of two errors is given)
        self.assertAlmostEqual((offset.even_error or offset.error) / expected, 1.0, places=6)
        model.components = [
            self._line(84.0, 900.0, free=("height",)),
            self._line(94.0, 50.0, width=0.1, free=("position", "height", "fwhm_g")),
        ]
        inside, outside = pf.fit_model(model, x, y).model.components
        self.assertLess(inside.height.error, 5.0)
        self.assertIsNone(inside.position.error)  # fixed
        for name in ("position", "height", "fwhm_g"):
            self.assertTrue(math.isnan(getattr(outside, name).error), name)

    def test_the_errors_of_close_lines_at_any_intensity(self) -> None:
        # From about 1e5 on, the errors of lines that overlap came out ten
        # times too small: the inverse of JᵀJ was cut off (2026-12-13).
        x = np.linspace(80.0, 92.0, 241)
        noise = np.random.default_rng(2).normal(0.0, 0.01, x.size)
        y = pf.gaussian(x, 85.4, 0.5, 0.6) + pf.gaussian(x, 85.65, 0.4, 0.6) + 0.3 + noise
        errors = {}
        for unit in (1.0, 5e5):
            model = pf.FitModel(background="constant", fit_range=(80.0, 92.0))
            model.components = [
                self._line(position, height * unit, width=0.6, free=("position", "height", "fwhm_g"))
                for position, height in ((85.4, 0.5), (85.65, 0.4))
            ]
            model.offset.value = 0.3 * unit
            fitted = pf.fit_model(model, x, y * unit).model
            errors[unit] = [
                component.position.error for component in fitted.components
            ] + [component.height.error / unit for component in fitted.components]
        np.testing.assert_allclose(errors[5e5], errors[1.0], rtol=0.01)

    def test_the_partner_of_a_doublet_has_its_own_error(self) -> None:
        # The table gave it the main line's, 17 times too small for a weak
        # partner with a free ΔE (2026-12-13).
        x = np.linspace(80.0, 92.0, 241)
        strong, weak = pf.gaussian(x, 84.0, 1000.0, 0.9), pf.gaussian(x, 87.67, 60.0, 0.9)
        y = strong + weak + np.random.default_rng(3).normal(0.0, 10.0, x.size)
        model = pf.FitModel(background="none", fit_range=(80.0, 92.0))
        line = self._line(84.0, 1000.0, width=0.9, free=("position",))
        line.doublet, line.splitting, line.ratio = True, pf.Parameter(3.67), pf.Parameter(0.06, True)
        model.components = [line]
        with patch.object(pf, "UNEVEN_FROM", 1000):  # one noise for all points
            result = pf.fit_model(model, x, y)
        main, partner = pf.component_table(result.model)
        # Each line finds its own position: σ / √Σ(dy/dx)².
        for row, curve in ((main, strong), (partner, weak)):
            expected = result.rse / math.sqrt(np.sum(np.gradient(curve, x) ** 2))
            self.assertAlmostEqual(row["position_error"] / expected, 1.0, delta=0.02)
        line.splitting.fixed = True
        main, partner = pf.component_table(pf.fit_model(model, x, y).model)
        self.assertEqual(partner["position_error"], main["position_error"])

    def test_an_undetermined_error_is_kept_in_the_record(self) -> None:
        model = pf.FitModel(components=[pf.Component()], background="none", fit_range=(0.0, 1.0))
        line = model.components[0]
        line.position.error, line.height.error = math.nan, 0.5
        record = json.loads(json.dumps(pf.model_to_record(model), allow_nan=False))
        again = pf.model_from_record(record).components[0]
        self.assertTrue(math.isnan(again.position.error))
        self.assertEqual(again.height.error, 0.5)
        self.assertIsNone(again.fwhm_g.error)

    def test_the_edge_of_a_scan_in_regions(self) -> None:
        # The energies where two regions of a scan meet are there twice: the
        # slope was infinite there, and the edge found at 700 eV (2026-12-13).
        def spectrum(x: np.ndarray) -> np.ndarray:
            return 0.2 + pf.step_arctan(x, 712.0, 1.0, 1.0) + np.random.default_rng(1).normal(0.0, 0.002, x.size)

        once = np.arange(690.0, 740.01, 0.25)
        for x in (once, np.sort(np.concatenate([once, [700.0, 725.0]]))):
            with self.subTest(points=x.size):
                y = spectrum(x)
                self.assertAlmostEqual(pf.edge_position(x, y), 712.0, delta=0.3)
                _normalized, details = pf.normalize_xas(x, y, pre=(690.0, 703.0), post=(730.0, 740.0))
                self.assertAlmostEqual(details["e0"], 712.0, delta=0.3)
                model = pf.FitModel(background="constant", fit_range=(690.0, 740.0))
                step = pf.suggest_component(model, x, y, shape="step_arctan")
                self.assertAlmostEqual(step.position.value, 712.0, delta=0.3)

    def test_linked_widths_and_fixed_values(self) -> None:
        x = np.linspace(0, 20, 401)
        y = (
            pf.gaussian(x, 8.0, 5.0, 1.5)
            + pf.gaussian(x, 12.0, 3.0, 1.5)
            + 0.2 * x
            + 1.0
        )
        model = pf.FitModel(background="linear", binding_energy=False, fit_range=(0, 20),
                            x_reference=0.0)
        first = pf.Component(name="A", shape="gaussian", position=pf.Parameter(7.8),
                             height=pf.Parameter(4.0), fwhm_g=pf.Parameter(1.0))
        second = pf.Component(name="B", shape="gaussian", position=pf.Parameter(12.0, True),
                              height=pf.Parameter(2.0), fwhm_g=pf.Parameter(3.0),
                              widths_from=first.uid)
        model.components += [first, second]
        pf.initialize_background(model, x, y)
        result = pf.fit_model(model, x, y)
        a, b = result.model.components
        self.assertEqual(b.position.value, 12.0)
        self.assertAlmostEqual(a.fwhm_g.value, 1.5, places=4)
        self.assertEqual(pf.value(result.model, b, "fwhm_g"), a.fwhm_g.value)
        self.assertAlmostEqual(result.model.slope.value, 0.2, places=4)
        self.assertAlmostEqual(result.model.offset.value, 1.0, places=3)
        # Height, position of A, its width, and two background values.
        self.assertEqual(result.free_parameters, 6)
        # A loop of links ends at the first component met again.
        first.widths_from = second.uid
        self.assertIs(pf.width_source(model, second), first)

    def test_backgrounds_from_the_data(self) -> None:
        x, y, _truth = au4f(noise=False)
        for kind in ("shirley_data", "tougaard_data"):
            model = pf.FitModel(background=kind, binding_energy=True, fit_range=(80, 92))
            model.components.append(pf.suggest_component(model, x, y))
            result = pf.fit_model(model, x, y)
            self.assertEqual(result.data_background.shape, result.x.shape)
            self.assertEqual(result.free_parameters, 4)
            self.assertTrue(np.all(np.isfinite(result.evaluation.total)))

    def test_nothing_free_and_too_few_points(self) -> None:
        x, y, truth = au4f(noise=False)
        for name in ("position", "height", "fwhm_g", "fwhm_l"):
            getattr(truth.components[0], name).fixed = True
        truth.offset.fixed = True
        truth.shirley.fixed = True
        result = pf.fit_model(truth, x, y)
        self.assertEqual(result.free_parameters, 0)
        self.assertAlmostEqual(result.rse, 0.0, places=6)
        truth.fit_range = (80.0, 80.06)
        with self.assertRaises(ValueError):
            pf.fit_model(truth, x, y)

    def test_normalize_xas(self) -> None:
        e, mu = fe_l23()
        regions = pf.default_normalization_regions(e)
        normalized, details = pf.normalize_xas(e, mu, pre=regions["pre"], post=(726.0, 730.0))
        self.assertAlmostEqual(details["e0"], 708.0, delta=1.0)
        self.assertAlmostEqual(float(np.mean(normalized[e < 704])), 0.0, delta=0.01)
        self.assertAlmostEqual(float(np.mean(normalized[e > 727])), 1.0, delta=0.05)
        with self.assertRaises(ValueError):
            pf.normalize_xas(e, mu, pre=(600.0, 601.0), post=(726.0, 730.0))

    def test_element_lines(self) -> None:
        line = pf.element_line("fe", "2p")
        self.assertEqual(line["name"], "Fe 2p3/2")
        self.assertEqual(line["partner"], "Fe 2p1/2")
        self.assertAlmostEqual(line["splitting"], 13.1, places=3)
        self.assertEqual(line["ratio"], 0.5)
        self.assertEqual(pf.element_line("Au", "4f")["ratio"], 0.75)
        self.assertFalse(pf.element_line("C", "1s")["doublet"])
        self.assertIn("2p", pf.element_orbitals("Fe"))
        with self.assertRaises(ValueError):
            pf.element_line("Xx", "1s")

    def test_records_round_trip(self) -> None:
        x, y, truth = au4f()
        truth.components.append(
            pf.Component(name="S", shape="step_erf", widths_from=truth.components[0].uid)
        )
        result = pf.fit_model(truth, x, y)
        record = json.loads(json.dumps(pf.fit_record(result, source="Au4f")))
        self.assertEqual(record["kind"], pf.FIT_KIND)
        self.assertEqual(record["statistics"]["points"], 241)
        restored = pf.model_from_record(record["model"])
        self.assertEqual(
            [c.uid for c in restored.components], [c.uid for c in result.model.components]
        )
        first = restored.components[0]
        self.assertAlmostEqual(first.position.value, result.model.components[0].position.value)
        self.assertEqual(first.position.error, result.model.components[0].position.error)
        self.assertTrue(first.splitting.fixed)
        self.assertEqual(restored.components[1].widths_from, first.uid)
        self.assertEqual(restored.background, "shirley")


class PartnerAndLinkedWidthTests(unittest.TestCase):
    def test_a_range_with_only_the_partner_of_a_doublet(self) -> None:
        # The main line, 13 eV below, was moved to the range: area 0 (1.80.2).
        for direction in (1.0, -1.0):
            with self.subTest(direction=direction):
                line = pf.Component(
                    name="Fe 2p3/2", shape="gaussian", position=pf.Parameter(707.0),
                    height=pf.Parameter(2000.0), fwhm_g=pf.Parameter(1.6),
                    doublet=True, splitting=pf.Parameter(13.1 * direction, True),
                )
                model = pf.FitModel(components=[line], background="constant", offset=pf.Parameter(300.0))
                x = np.linspace(690.0, 730.0, 401)
                y = pf.evaluate(model, x).total
                partner = 707.0 + 13.1 * direction
                model.fit_range = (partner - 5.0, partner + 5.0)
                line.position.value, line.height.value = 707.3, 1500.0
                fitted = pf.fit_model(model, x, y).model
                self.assertAlmostEqual(fitted.components[0].position.value, 707.0, places=4)
                area = pf.component_table(fitted)[1]["area"]
                self.assertAlmostEqual(area / (1000.0 * 1.6 * 1.064467), 1.0, places=4)

    def test_a_chain_of_links_and_a_record_of_before(self) -> None:
        first = pf.Component(name="A", shape="gaussian", fwhm_g=pf.Parameter(1.1), fwhm_l=pf.Parameter(0.7))
        second = pf.Component(name="B", fwhm_l=pf.Parameter(0.4), widths_from=first.uid)
        third = pf.Component(name="C", fwhm_l=pf.Parameter(0.2), widths_from=second.uid)
        model = pf.FitModel(components=[first, second, third])
        self.assertEqual([pf.value(model, c, "fwhm_g") for c in (second, third)], [1.1, 1.1])
        self.assertEqual([pf.value(model, c, "fwhm_l") for c in (second, third)], [0.4, 0.4])
        record = pf.model_to_record(model)
        read = pf.model_from_record(record)
        self.assertEqual([pf.value(read, c, "fwhm_l") for c in read.components[1:]], [0.4, 0.4])
        # A fit saved by 1.80.2 keeps its curves: there A lent its hidden width.
        del record["own_widths"]
        read = pf.model_from_record(record)
        self.assertEqual([pf.value(read, c, "fwhm_l") for c in read.components[1:]], [0.7, 0.7])


class PeakFitWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        dispose(*(window for window in self.app.topLevelWidgets()
                  if isinstance(window, PeakFitWindow)))

    def test_axis_modes_from_labels(self) -> None:
        self.assertEqual(guess_axis_mode("Binding energy (eV)"), "binding")
        self.assertEqual(guess_axis_mode("Kinetic energy"), "kinetic")
        self.assertEqual(guess_axis_mode("Photon energy (eV)"), "xas")
        # PEEM spectra over the start voltage are on a kinetic scale.
        self.assertEqual(guess_axis_mode("STV (V)"), "kinetic")
        self.assertEqual(guess_axis_mode("Start voltage (V)"), "kinetic")

    def test_a_spectrum_needs_four_points(self) -> None:
        x = np.array([83.0, 84.0, 85.0])
        with self.assertRaisesRegex(ValueError, "four points"):
            PeakFitWindow(x, np.ones(3), source_name="short", x_label="Binding energy (eV)")

    def test_the_model_for_the_pixels_of_a_normalized_spectrum(self) -> None:
        # Fit maps fit the stack as measured: from heights near 1 the pixels
        # in counts did not all converge (2026-12-13).
        e, mu = fe_l23()
        counts = 5000.0 * mu
        for background in ("edge_steps", "linear"):
            with self.subTest(background=background):
                window = PeakFitWindow(e, counts, source_name="Fe", x_label="Photon energy (eV)")
                window.apply_template("l23_edge")
                window.set_background(background)
                window.set_normalized(True)
                window.run_fit()
                normalized = window._normalization
                model = window.map_model()
                self.assertAlmostEqual(
                    model.components[0].height.value / window.model.components[0].height.value,
                    normalized["edge_step"],
                )
                self.assertGreater(normalized["edge_step"], 2000.0)
                if background == "linear":
                    # measured = step · normalized + the pre-edge line
                    expected = (
                        normalized["edge_step"] * window._evaluation.total
                        + np.polyval(normalized["pre_line"], window._evaluation.x)
                    )
                    np.testing.assert_allclose(pf.evaluate(model, window._evaluation.x).total, expected)
                window.set_normalized(False)
                window.run_fit()
                self.assertEqual(
                    window.map_model().components[0].height.value, window.model.components[0].height.value
                )

    def test_a_value_has_the_digits_of_its_error(self) -> None:
        # 1402.12346 ± 0.00031 was shown, copied and exported as
        # 1402.12 ± 0.00031 (2026-12-13).
        for value, error, text in (
            (1402.123456, 0.000312, "1402.12346 ± 0.00031"),
            (84.0123, 0.0094, "84.0123 ± 0.0094"),
            (84.0123, 0.0996, "84.01 ± 0.10"),
            (-0.0004, 0.012, "-0.000 ± 0.012"),
            (1234.6, 123.4, "1235 ± 123"),
            (1402.123456, None, "1402.12"),  # not fitted
            (84.5, math.nan, "84.5 ± —"),
            (84.5, 0.0, "84.5 ± 0"),
            (8.30179e-07, 2.31e-10, "8.30179e-07 ± 2.3e-10"),  # an axis in m
            (1.2534568024, 1.72e-7, "1.25345680 ± 0.00000017"),  # in keV: 1.25346 ± 1.7e-07 before
            (84.0, 3e-14, "84 ± 3e-14"),  # no noise
        ):
            self.assertEqual(_fmt_error(value, error), text)
        x = np.linspace(1395.0, 1410.0, 301)
        y = 200.0 + pf.gaussian(x, 1402.1234, 1000.0, 0.9) + np.random.default_rng(1).normal(0.0, 3.0, x.size)
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Kinetic energy (eV)")
        window.set_background("constant")
        window.add_component("gaussian")
        window.run_fit()
        position = window.model.components[0].position
        expected = f"{position.value:.5f} ± {position.error:.5f}"
        self.assertGreater(position.error, 0.0001)
        self.assertLess(position.error, 0.00099)
        self.assertEqual(window.table_rows()[1][1], expected)

    def test_calibrating_twice_keeps_every_point_and_the_edge_step(self) -> None:
        # The energies moved by the sum of the shifts, the fit range and the
        # regions by one after the other: a last digit left the point at an end
        # out, and the edge step changed by 10 % under the old fit.
        x = np.linspace(695.0, 735.0, 201)
        curve = 1000.0 + pf.step_arctan(x, 709.0, 300.0, 1.0) + pf.voigt(x, 708.0, 900.0, 1.0, 0.8)
        rng = np.random.default_rng(4)
        y = rng.poisson(curve).astype(float)
        window = PeakFitWindow(x, y, source_name="Fe L", x_label="Photon energy (eV)")
        window.set_background("linear")
        window.chk_normalize.setChecked(True)
        window.add_component("voigt")
        window.add_component("step_arctan")
        points = window.run_fit().points
        step = window._normalization["edge_step"]
        for shift in rng.uniform(-0.6, 0.6, 40).round(2):
            window.shift_energies(float(shift))
            self.assertAlmostEqual(window._normalization["edge_step"] / step, 1.0, places=9)
            self.assertEqual(pf.in_range(window.model, window._x, window._y)[0].size, points)

    def test_calibrating_twice_keeps_the_ends_of_a_background_from_the_data(self) -> None:
        # The fit kept the point at an end of its range, the Shirley or
        # Tougaard background of the data left it out: another background
        # under the same points, and the height of the line 0.4 % off.
        x = np.linspace(280.0, 295.0, 151)
        truth = pf.FitModel(offset=pf.Parameter(200.0), shirley=pf.Parameter(0.05), fit_range=(280.0, 295.0))
        truth.components.append(
            pf.Component(
                position=pf.Parameter(286.0), height=pf.Parameter(4000.0),
                fwhm_g=pf.Parameter(1.0), fwhm_l=pf.Parameter(0.3),
            )
        )
        rng = np.random.default_rng(2)
        y = rng.poisson(pf.evaluate(truth, x).total).astype(float)
        for background in ("shirley_data", "tougaard_data"):
            window = PeakFitWindow(x, y, source_name="C 1s", x_label="Binding energy (eV)")
            window.set_background(background)
            window.add_component("voigt")
            first = window.run_fit()
            ends = first.evaluation.background[[0, -1]]
            for shift in rng.uniform(-0.6, 0.6, 12).round(2):
                window.shift_energies(float(shift))
                again = window.run_fit()
                self.assertEqual(again.points, first.points)
                np.testing.assert_allclose(again.evaluation.background[[0, -1]], ends, rtol=1e-9)
                self.assertAlmostEqual(again.rse / first.rse, 1.0, places=6)

    def test_undo_of_the_normalization_shows_the_data(self) -> None:
        # The data came back in counts on an axis from 0 to 2: an empty graph.
        x = np.linspace(695.0, 735.0, 201)
        y = 1000.0 + pf.step_arctan(x, 709.0, 1300.0, 1.0) + pf.voigt(x, 708.0, 2900.0, 1.0, 0.8)
        window = PeakFitWindow(x, y, source_name="Fe L", x_label="Photon energy (eV)")

        def on_the_graph() -> bool:
            window._finish_refresh()
            low, high = window.plot.getViewBox().viewRange()[1]
            within = (window._y >= low) & (window._y <= high)
            return bool(np.all(within)) and np.ptp(window._y) > 0.5 * (high - low)

        window.chk_normalize.setChecked(True)
        self.assertTrue(on_the_graph())
        for step in (window.undo, window.redo, window.undo):
            step()
            self.assertTrue(on_the_graph())
        # And of a calibration: on the energies it goes back to.
        window.shift_energies(-700.0)
        window.undo()
        low, high = window.plot.getViewBox().viewRange()[0]
        self.assertLess(low, 700.0)
        self.assertGreater(high, 730.0)

    def test_an_undetermined_position_shows_no_number(self) -> None:
        x = np.linspace(80.0, 92.0, 121)
        y = 100.0 + pf.gaussian(x, 84.0, 1000.0, 1.0) + np.random.default_rng(1).normal(0.0, 3.0, x.size)
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        window.set_background("constant")
        window.add_component("gaussian")
        missing = window.add_component("gaussian")
        missing.height.value, missing.height.fixed = 0.0, True
        window.run_fit()
        self.assertIn(" ± 0.00", window.table_rows()[1][1])
        row = window.table_rows()[2]
        self.assertTrue(row[1].endswith(" ± —"), row)
        self.assertEqual(window.cards[missing.uid].rows["position"].error.text(), "± —")
        window.copy_table()
        self.assertIn(" ± —", QApplication.clipboard().text())
        saved = []
        window.result_ready.connect(saved.extend)
        window.save_fit()
        record = saved[0][3][pf.PEAK_FIT_METADATA_KEY]
        json.dumps(record, allow_nan=False)
        self.assertIsNone(record["components"][1]["position_error"])
        window._model_edited()  # changed by hand: no errors
        window.refresh()
        self.assertNotIn("±", window.table_rows()[2][1])

    def test_the_card_shows_and_steps_a_height_in_amperes(self) -> None:
        # Its number box kept 9 decimals: 1e-10 was 0 (2026-12-13).
        x, y, _truth = au4f(noise=False)
        window = PeakFitWindow(x, y * 1e-13, source_name="TEY", x_label="Binding energy (eV)")
        window.add_element_line("Au", "4f")
        window.run_fit()
        component = window.model.components[0]
        height = component.height.value
        self.assertAlmostEqual(height / 1e-10, 1.0, delta=0.02)
        spin = window.cards[component.uid].rows["height"].spin
        self.assertAlmostEqual(spin.value() / height, 1.0, places=6)
        self.assertAlmostEqual(float(spin.text()) / height, 1.0, places=5)
        spin.stepUp()  # one hundredth of the data's height
        self.assertAlmostEqual((component.height.value - height) / np.ptp(window._y), 0.01, places=6)

    def test_width_links_never_loop_and_steps_lend_none(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        first, second, third = (window.add_component("voigt") for _ in range(3))
        second.widths_from = first.uid
        third.widths_from = second.uid
        for card in window.cards.values():
            card.refresh()
        # first cannot take them from second or third: they take them from it.
        listed = [
            window.cards[first.uid].cmb_widths.itemData(i)
            for i in range(window.cards[first.uid].cmb_widths.count())
        ]
        self.assertEqual(listed, [""])
        card = window.cards[first.uid]
        card.cmb_widths.blockSignals(True)
        card.cmb_widths.addItem("As C", third.uid)
        card.cmb_widths.setCurrentIndex(card.cmb_widths.count() - 1)
        card.cmb_widths.blockSignals(False)
        card._widths_changed()
        self.assertEqual(first.widths_from, "")
        # first becomes a step: second and third keep the widths they had.
        first.fwhm_g.value = 0.7
        card.cmb_shape.setCurrentIndex(card.cmb_shape.findData("step_arctan"))
        self.assertTrue(first.is_step)
        self.assertEqual((second.widths_from, third.widths_from), ("", second.uid))
        self.assertEqual(pf.value(window.model, third, "fwhm_g"), 0.7)
        # The middle of a chain becomes a step: the end keeps the widths of
        # the start, not the middle's own (unused) ones.
        first.shape = "voigt"
        first.fwhm_g.value, second.fwhm_g.value = 0.6, 2.5
        second.widths_from, third.widths_from = first.uid, second.uid
        for card in window.cards.values():
            card.refresh()
        card = window.cards[second.uid]
        card.cmb_shape.setCurrentIndex(card.cmb_shape.findData("step_arctan"))
        self.assertEqual((second.widths_from, third.widths_from), ("", first.uid))
        self.assertEqual(pf.value(window.model, third, "fwhm_g"), 0.6)

    def test_xas_doublets_and_heights_on_the_whole_background(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe", x_label="Photon energy (eV)")
        line = window.add_element_line("Fe", "2p")
        self.assertGreater(line.splitting.value, 0.0)  # L₂ above L₃
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        window.add_element_line("Au", "4f")
        window.run_fit()
        position = 90.5
        x_fit, _y_fit = pf.in_range(window.model, window._x, window._y)
        whole = float(np.interp(position, x_fit, pf.evaluate(window.model, x_fit).total))
        self.assertAlmostEqual(window._model_at(position), whole)
        # One point alone misses the Shirley rise from the lines below it.
        self.assertGreater(abs(whole - pf.evaluate(window.model, [position]).total[0]), 1.0)

    def test_a_falling_edge_flips_the_heights(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, -mu, source_name="Fe", x_label="Photon energy (eV)")
        peak = window.add_component("gaussian")
        height = peak.height.value
        window.chk_normalize.setChecked(True)
        step = window._normalization["edge_step"]
        self.assertLess(step, 0.0)
        self.assertAlmostEqual(peak.height.value, height / step)
        window.chk_normalize.setChecked(False)
        self.assertAlmostEqual(peak.height.value, height)

    def test_points_found_again_normalize_again(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe", x_label="Photon energy (eV)")
        window.chk_normalize.setChecked(True)
        self.assertEqual(window._normalization["method"], "points")
        window.model.fit_range = (703.0, 728.0)  # the points now outside it
        window._initialize_background()
        steps = window.model.edge_steps
        self.assertGreaterEqual(steps.pre, 703.0)
        self.assertEqual(window._normalization["pre_point"], steps.pre)
        self.assertEqual(window._normalization["post_point"], steps.post)

    def test_the_readout_never_widens_the_window(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        window.show()
        self.app.processEvents()
        before = window.minimumSizeHint().width()
        window.lbl_readout.setText("   ".join(["x 84.1234567"] * 12))
        self.app.processEvents()
        self.assertEqual(window.minimumSizeHint().width(), before)
        # Nor does a long name of the spectrum.
        long = PeakFitWindow(
            x, y, source_name="Au4f_" + "a_rather_long_dataset_name_" * 8,
            x_label="Binding energy (eV)",
        )
        long.show()
        self.app.processEvents()
        self.assertEqual(long.minimumSizeHint().width(), before)
        long.close()

    def test_xps_fit_undo_export_and_save(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(
            x[::-1], y[::-1], source_name="Au4f", x_label="Binding energy (eV)",
            y_label="Counts",
        )
        self.assertEqual(window.axis_mode(), "binding")
        self.assertTrue(window.plot.getViewBox().xInverted())
        self.assertTrue(window.residual_plot.getViewBox().xInverted())
        self.assertEqual(window.model.background, "shirley")
        component = window.add_element_line("Au", "4f")
        self.assertEqual(component.name, "Au 4f7/2")
        self.assertAlmostEqual(component.position.value, 84.0)
        self.assertTrue(component.doublet)
        self.assertEqual(len(window.cards), 1)
        # The XPS table gives 3.6 eV; 3.67 eV is the measured splitting.
        window.cards[component.uid].rows["splitting"].spin.setValue(3.67)
        self.assertEqual(component.splitting.value, 3.67)
        result = window.run_fit()
        self.assertIsNotNone(result)
        self.assertAlmostEqual(window.model.components[0].position.value, 84.0, delta=0.01)
        self.assertIn("± ", window.table.item(0, 1).text())
        self.assertIn("R²", window.lbl_stats.text())
        self.assertEqual(window.table.rowCount(), 2)

        # Undo goes back to the starting values, Redo to the fit.
        window.undo()
        self.assertFalse(window._fitted)
        self.assertAlmostEqual(window.model.components[0].position.value, 84.0)
        window.redo()
        self.assertTrue(window._fitted)

        # An edit by hand drops the errors of the fit.
        card = window.cards[window.model.components[0].uid]
        card.rows["height"].spin.setValue(900.0)
        self.assertEqual(window.model.components[0].height.value, 900.0)
        self.assertFalse(window._fitted)
        self.assertIsNone(window.model.components[0].position.error)
        window.undo()
        self.assertTrue(window._fitted)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.csv"
            window.export_csv(path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("# Component\tPosition", text)
        self.assertIn("Binding energy (eV),data,fit,background,Au 4f7/2,Au 4f5/2", text)

        payloads = []
        window.result_ready.connect(payloads.append)
        window.save_fit()
        names = [name for _x, _y, name, _details in payloads[0]]
        self.assertEqual(names, ["fit", "fit_background", "fit_Au 4f7/2", "fit_Au 4f5/2"])
        record = payloads[0][0][3][pf.PEAK_FIT_METADATA_KEY]
        self.assertEqual(record["source"], "Au4f")
        self.assertEqual(len(record["components"]), 2)

    def test_dragging_a_handle_moves_the_component(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        component = window.add_component("voigt")
        handle = window._handles[component.uid]
        base = float(np.interp(85.0, window._evaluation.x, window._evaluation.background))
        handle.setPos(85.0, base + 300.0)
        window._handle_moved(component.uid, handle)
        self.assertAlmostEqual(component.position.value, 85.0)
        self.assertAlmostEqual(component.height.value, 300.0, places=6)
        card = window.cards[component.uid]
        self.assertAlmostEqual(card.rows["position"].spin.value(), 85.0)
        # A fixed value stays.
        component.position.fixed = True
        handle.setPos(86.0, base + 200.0)
        window._handle_moved(component.uid, handle)
        self.assertAlmostEqual(component.position.value, 85.0)

    def test_xas_edge_steps_normalization_and_l23_template(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe_L23", x_label="Photon energy (eV)")
        self.assertEqual(window.axis_mode(), "xas")
        self.assertFalse(window.plot.getViewBox().xInverted())
        self.assertTrue(window.btn_add_step.isVisibleTo(window))
        # XAS opens with edge steps through four points, the edges on the
        # inflection points (the steepest rise, before each white line).
        self.assertEqual(window.model.background, "edge_steps")
        steps = window.model.edge_steps
        self.assertEqual(len(steps.edges), 2)
        self.assertAlmostEqual(steps.edges[0], 707.8, delta=0.3)
        self.assertAlmostEqual(steps.edges[1], 720.75, delta=0.3)
        self.assertTrue(window.edge_editor.isVisibleTo(window))
        self.assertEqual([h.isVisible() for h in window._edge_handles], [True] * 4)
        # Normalized by the points: 0 at the pre-edge point, 1 at the post-edge point.
        window.set_normalized(True)
        self.assertEqual(window._normalization["method"], "points")
        self.assertFalse(window.e0_line.isVisible())
        self.assertFalse(window.pre_region.isVisible())
        self.assertAlmostEqual(steps.levels[0], 0.0, places=9)
        self.assertAlmostEqual(steps.levels[1], 1.0, places=9)
        window.apply_template("l23_edge")
        names = [c.name for c in window.model.components]
        self.assertEqual(names, ["L₃", "L₂"])
        self.assertEqual(window.model.background, "edge_steps")
        result = window.run_fit()
        self.assertGreater(result.r_squared, 0.99)
        l3 = window.model.components[0]
        self.assertAlmostEqual(l3.position.value, 708.5, delta=0.05)
        rows = [row["name"] for row in pf.component_table(window.model)]
        self.assertEqual(rows, ["L₃", "L₂", "L₃ step", "L₂ step"])
        # Another background normalizes by the regions again.
        window.set_background("linear")
        self.assertIn("e0", window._normalization)
        self.assertAlmostEqual(window._normalization["e0"], 708.0, delta=1.0)
        self.assertTrue(window.e0_line.isVisible())
        window.undo()
        self.assertEqual(window.model.background, "edge_steps")
        self.assertEqual(window._normalization["method"], "points")
        window.set_normalized(False)
        self.assertIsNone(window._normalization)

    def test_edge_step_points_follow_drags_edits_and_undo(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe_L23", x_label="Photon energy (eV)")
        window.set_normalized(True)
        window.apply_template("l23_edge")
        heights = [c.height.value for c in window.model.components]
        step = window._normalization["edge_step"]
        post = window._edge_handles[3]
        post.setPos(725.0, 1.0)
        window._edge_handle_moved(3, post)
        window._handle_released()
        window.refresh()
        steps = window.model.edge_steps
        self.assertAlmostEqual(steps.post, 725.0)
        self.assertAlmostEqual(window._normalization["post_point"], 725.0)
        # The data were normalized again, the peaks scaled along with them.
        scale = step / window._normalization["edge_step"]
        for component, height in zip(window.model.components, heights):
            self.assertAlmostEqual(component.height.value, height * scale)
        self.assertAlmostEqual(window._edge_handles[3].pos().y(), 1.0, places=9)
        # A typed value; a point stays between its neighbours.
        window.edge_editor.spin_for(1).setValue(708.0)
        self.assertAlmostEqual(steps.edges[0], 708.0)
        window.edge_editor.spin_for(2).setValue(800.0)
        self.assertLess(steps.edges[1], steps.post)
        window.find_inflection_points()
        self.assertAlmostEqual(steps.edges[0], 707.8, delta=0.3)
        before = len(window._undo)
        window.find_inflection_points()  # they lie there already: no empty step of Undo
        self.assertEqual(len(window._undo), before)
        window.undo()
        window.undo()
        window.undo()
        self.assertAlmostEqual(window.model.edge_steps.edges[0], 707.8, delta=0.3)
        self.assertNotAlmostEqual(window.model.edge_steps.edges[1], 800.0)
        # One edge (K): three points and three handles.
        index = window.edge_editor.cmb_edge_set.findData("k")
        window.edge_editor.cmb_edge_set.setCurrentIndex(index)
        window.refresh()
        self.assertEqual(len(window.model.edge_steps.edges), 1)
        self.assertEqual([h.isVisible() for h in window._edge_handles], [True, True, False, True])
        self.assertFalse(window.edge_editor.spins[2].isVisibleTo(window))
        self.assertFalse(window.edge_editor.spin_ratio.isVisibleTo(window))
        window.undo()
        self.assertEqual(len(window.model.edge_steps.edges), 2)

    def test_edge_steps_background_in_the_model(self) -> None:
        e, mu = fe_l23()
        model = pf.FitModel(background="edge_steps", fit_range=(700.0, 730.0), binding_energy=False)
        with self.assertRaises(ValueError):
            pf.fit_model(model, e, mu)  # no points yet
        pf.initialize_edge_steps(model, e, mu)
        steps = model.edge_steps
        background = pf.background_curve(model, np.asarray(steps.points()))
        self.assertAlmostEqual(background[0], steps.levels[0], places=9)
        self.assertAlmostEqual(background[-1], steps.levels[-1], places=9)
        # Fixed in the fit, its levels taken from the data fitted.
        model.components.append(pf.suggest_component(model, e, mu, shape="gaussian"))
        result = pf.fit_model(model, e, 2.0 * mu)
        self.assertAlmostEqual(result.model.edge_steps.levels[1], 2.0 * steps.levels[1], places=9)
        self.assertEqual(result.model.edge_steps.points(), steps.points())
        record = pf.model_to_record(result.model)
        back = pf.model_from_record(json.loads(json.dumps(record)))
        self.assertEqual(back.edge_steps.points(), steps.points())
        self.assertEqual(back.background, "edge_steps")
        # Points out of order are an error, not a silent zero background.
        model.edge_steps.post = 705.0
        with self.assertRaises(ValueError):
            pf.fit_model(model, e, mu)
        # A spectrum without two white lines gets one edge.
        k = np.linspace(280.0, 320.0, 201)
        k_spectrum = 0.2 + pf.step_arctan(k, 290.0, 1.0, 1.5) + pf.gaussian(k, 291.5, 1.2, 1.8)
        k_model = pf.FitModel(background="edge_steps", fit_range=(280.0, 320.0), binding_energy=False)
        pf.initialize_edge_steps(k_model, k, k_spectrum)
        self.assertEqual(len(k_model.edge_steps.edges), 1)
        self.assertEqual(k_model.edge_steps.edge_set, "k")

    def test_a_doublet_follows_the_axis(self) -> None:
        # ΔE stayed +3.67 after the Axis box was corrected to Kinetic: the
        # partner sat at a lower binding energy, where there is no line, and
        # a line added then got −3.67 (hunt of 22 Dec).
        hv = 1486.6
        x, y, _truth = au4f()  # binding energies
        window = PeakFitWindow(hv - x[::-1], y[::-1], source_name="Au4f", x_label="Energy (eV)")
        self.assertEqual(window.axis_mode(), "binding")  # guessed from the name
        doublet = window.add_element_line("Au", "4f")
        single = window.add_component("gaussian")  # no partner for now: its ΔE turns as well
        single.splitting.value = 2.0
        card = window.cards[doublet.uid]
        self.assertEqual(doublet.splitting.value, 3.67)
        for mode, expected in (("kinetic", -3.67), ("xas", 3.67), ("binding", 3.67), ("kinetic", -3.67)):
            with self.subTest(mode=mode):
                window.cmb_axis.setCurrentIndex(window.cmb_axis.findData(mode))
                doublet = window.model.find(doublet.uid)
                self.assertEqual(doublet.splitting.value, expected)
                self.assertEqual(card.rows["splitting"].spin.value(), expected)
                self.assertEqual(window.model.find(single.uid).splitting.value, math.copysign(2.0, expected))
        self.assertEqual(window.add_element_line("Au", "4f").splitting.value, -3.67)  # the same now
        window.undo()  # the line added
        window.undo()  # the axis and its ΔE in one step
        self.assertEqual(window.axis_mode(), "binding")
        self.assertEqual(window.model.find(doublet.uid).splitting.value, 3.67)

    def test_undo_restores_the_axis_and_the_fit(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        window.add_element_line("Au", "4f").splitting.value = 3.67
        window.cmb_axis.setCurrentIndex(window.cmb_axis.findData("kinetic"))
        self.assertEqual(window.axis_mode(), "kinetic")
        self.assertFalse(window.model.binding_energy)
        self.assertFalse(window.plot.getViewBox().xInverted())
        window.undo()
        self.assertEqual(window.axis_mode(), "binding")
        self.assertEqual(window.cmb_axis.currentData(), "binding")
        self.assertTrue(window.model.binding_energy)
        self.assertTrue(window.plot.getViewBox().xInverted())
        window.redo()
        self.assertEqual(window.cmb_axis.currentData(), "kinetic")
        self.assertFalse(window.plot.getViewBox().xInverted())
        window.undo()

        # Back to an earlier fit: Save fit records that fit, not the last.
        first = window.run_fit()
        window._snapshot()
        window.model.components[0].height = pf.Parameter(500.0, True)
        window._model_edited()
        second = window.run_fit()
        self.assertGreater(second.rse, first.rse)
        window.undo()  # the second fit
        window.undo()  # the fixed height
        self.assertTrue(window._fitted)
        self.assertIs(window.result, first)
        payloads = []
        window.result_ready.connect(payloads.append)
        window.save_fit()
        record = payloads[0][0][3][pf.PEAK_FIT_METADATA_KEY]
        self.assertEqual(record["statistics"]["residual_standard_error"], first.rse)
        # Editing after a fit leaves the fit's own model alone.
        window.model.components[0].position.value = 90.0
        self.assertNotEqual(first.model.components[0].position.value, 90.0)

    def test_undo_normalization_brings_back_the_measured_heights(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(
            e, 1000.0 * mu, source_name="Fe_L23", x_label="Photon energy (eV)"
        )
        peak = window.add_component("gaussian")
        height = peak.height.value
        window.chk_normalize.setChecked(True)
        self.assertIsNotNone(window._normalization)
        self.assertLess(window.model.components[0].height.value, height / 100.0)
        window.undo()
        self.assertIsNone(window._normalization)
        self.assertFalse(window.chk_normalize.isChecked())
        self.assertAlmostEqual(window.model.components[0].height.value, height)
        np.testing.assert_array_equal(window._y, window._y_raw)
        window.redo()
        self.assertIsNotNone(window._normalization)
        self.assertTrue(window.chk_normalize.isChecked())
        self.assertLess(window.model.components[0].height.value, height / 100.0)

    def test_the_fit_is_saved_first_when_normalized(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(
            e, 1000.0 * mu, source_name="Fe_L23", x_label="Photon energy (eV)"
        )
        window.add_component("gaussian")
        window.chk_normalize.setChecked(True)
        payloads = []
        window.result_ready.connect(payloads.append)
        window.save_fit()
        names = [name for _x, _y, name, _details in payloads[0]]
        self.assertEqual(names[0], "fit")
        self.assertIn("fit_normalized", names)
        self.assertEqual(sorted(names[1:]), sorted(set(names) - {"fit"}))

    def test_xas_template_on_a_short_range_leaves_the_model(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe_L23", x_label="Photon energy (eV)")
        window.add_component("gaussian")
        before = [c.uid for c in window.model.components]
        window.range_region.setRegion((float(e[10]), float(e[11])))
        steps = len(window._undo)
        window.apply_template("k_edge")
        self.assertEqual([c.uid for c in window.model.components], before)
        self.assertEqual(list(window.cards), before)
        self.assertIn("fewer than eight", window.lbl_stats.text())
        self.assertEqual(len(window._undo), steps)  # nothing to undo

    def test_removing_a_linked_component_keeps_the_link(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        first, second, third = (window.add_component("voigt") for _ in range(3))
        second.widths_from = first.uid
        third.widths_from = second.uid
        first.fwhm_g.value = 0.7
        second.fwhm_g.value = 9.0  # its own width, unused while linked
        window.remove_component(second.uid)
        self.assertEqual(third.widths_from, first.uid)
        self.assertEqual(pf.value(window.model, third, "fwhm_g"), 0.7)
        # Removing the source gives its widths to those that used them.
        window.remove_component(first.uid)
        self.assertEqual(third.widths_from, "")
        self.assertEqual(third.fwhm_g.value, 0.7)

    def test_a_width_the_source_does_not_have_is_its_own(self) -> None:
        # "As C1" of a Gaussian: a FWHM L of C1, which no card showed, was
        # fitted for C2, whose card said "= C1" and could not be changed.
        x = np.linspace(280.0, 292.0, 161)
        y = pf.gaussian(x, 284.8, 300, 1.1) + pf.voigt(x, 287.3, 200, 1.1, 0.8) + 40
        window = PeakFitWindow(x, y, source_name="s", x_label="Binding energy (eV)")
        window.set_background("constant")
        first, second = window.add_component("gaussian"), window.add_component("voigt")
        box = window.cards[second.uid].cmb_widths
        box.setCurrentIndex(box.findData(first.uid))
        rows = window.cards[second.uid].rows
        self.assertFalse(rows["fwhm_g"].spin.isEnabled())
        self.assertTrue(rows["fwhm_l"].spin.isEnabled() and rows["fwhm_l"].fix.isEnabled())
        rows["fwhm_l"].spin.setValue(0.6)
        self.assertEqual(second.fwhm_l.value, 0.6)
        window.run_fit()
        second = window.model.find(second.uid)
        self.assertAlmostEqual(second.fwhm_l.value, 0.8, places=4)
        self.assertIn("±", window.cards[second.uid].rows["fwhm_l"].error.text())
        # A shape that has it lends it; one without it leaves the value.
        shape = window.cards[first.uid].cmb_shape
        window.model.find(first.uid).fwhm_l.value = 0.3
        shape.setCurrentIndex(shape.findData("voigt"))
        self.assertEqual(pf.value(window.model, second, "fwhm_l"), 0.3)
        shape.setCurrentIndex(shape.findData("gaussian"))
        self.assertEqual(pf.value(window.model, second, "fwhm_l"), 0.3)
        self.assertFalse(second.fwhm_l.fixed)

    def test_removing_one_of_a_chain_keeps_the_width_of_the_next(self) -> None:
        # C4 as C3 as C2 (Voigt lines) as C1 (a Gaussian): without C3, C4 was
        # "As C1", and its FWHM L no longer the one of C2.
        x = np.linspace(280.0, 292.0, 161)
        window = PeakFitWindow(x, 40 + 0 * x, source_name="s", x_label="Binding energy (eV)")
        first = window.add_component("gaussian")
        second, third, fourth = (window.add_component("voigt") for _ in range(3))
        for component, source in ((second, first), (third, second), (fourth, third)):
            component.widths_from = source.uid
        first.fwhm_g.value, second.fwhm_l.value = 1.3, 0.6
        window.remove_component(third.uid)
        self.assertEqual(fourth.widths_from, second.uid)
        second.fwhm_l.value = 0.4
        self.assertEqual(
            [pf.value(window.model, fourth, name) for name in ("fwhm_g", "fwhm_l")], [1.3, 0.4]
        )
        # The same when it becomes a step, which lends no widths.
        fifth = window.add_component("voigt")
        fifth.widths_from = fourth.uid
        shape = window.cards[fourth.uid].cmb_shape
        shape.setCurrentIndex(shape.findData("step_arctan"))
        self.assertEqual(fifth.widths_from, second.uid)
        self.assertEqual(pf.value(window.model, fifth, "fwhm_l"), 0.4)

    def test_a_drag_of_the_fit_range_is_one_step(self) -> None:
        # It was none: Undo after it took the fit before it back (2026-12-13).
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        window.add_element_line("Au", "4f")
        window.run_fit()
        steps = len(window._undo)
        edge, _other = window.range_region.lines
        for position in (80.5, 81.0, 81.5):  # as the mouse moves it
            edge.setPos(position)
        edge.sigPositionChangeFinished.emit(edge)  # ... and is released
        self.assertEqual(window.model.fit_range, (81.5, 92.0))
        self.assertEqual(len(window._undo), steps + 1)
        self.assertFalse(window._fitted)
        window.undo()
        self.assertEqual(window.model.fit_range, (80.0, 92.0))
        self.assertEqual(window.range_region.getRegion(), (80.0, 92.0))
        self.assertTrue(window._fitted)
        window.redo()
        self.assertEqual(window.model.fit_range, (81.5, 92.0))
        window.range_region.setRegion((82.0, 90.0))  # another drag, another step
        self.assertEqual(len(window._undo), steps + 2)

    def test_templates_are_saved_and_applied(self) -> None:
        x, y, _truth = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        window.add_element_line("Au", "4f")
        window.save_template("Au 4f metal")
        other = PeakFitWindow(x, y, source_name="Au4f b", x_label="Binding energy (eV)")
        other.apply_template("Au 4f metal")
        self.assertEqual([c.name for c in other.model.components], ["Au 4f7/2"])
        self.assertTrue(other.model.components[0].doublet)
        other.delete_template("Au 4f metal")
        self.assertNotIn("Au 4f metal", other._saved_templates())
        window.save_template("Au&Ag")
        self.addCleanup(window.delete_template, "Au&Ag")
        window._fill_templates_menu()
        entries = window.templates_menu.actions()
        texts = [action.text() for action in entries + entries[-1].menu().actions()]
        self.assertEqual(texts.count("Au&&Ag"), 2)  # shown as Au&Ag, not AuAg

    def test_a_template_on_a_brighter_spectrum(self) -> None:
        x, y, model = FitTests._two_states(1.0)
        window = PeakFitWindow(x, y, source_name="a", x_label="Binding energy (eV)")
        window.model.components = model.components
        window.run_fit()
        window.save_template("two states")
        self.addCleanup(window.delete_template, "two states")
        other = PeakFitWindow(x, 4.0 * y, source_name="b", x_label="Binding energy (eV)")
        other.apply_template("two states")
        self.assertIsNotNone(other.run_fit())
        positions = [component.position.value for component in other.model.components]
        np.testing.assert_allclose(positions, [84.05, 85.25], atol=0.01)

    def test_the_first_component_keeps_the_fixed_background(self) -> None:
        # The offset typed and fixed at 95 became the data's level at the
        # end of the range, still ticked as fixed.
        x, y, _truth = au4f()
        for add in (lambda w: w.add_component(), lambda w: w.add_element_line("Au", "4f")):
            window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
            window.background_rows["offset"].spin.setValue(95.0)
            window.background_rows["offset"].fix.setChecked(True)
            add(window)
            self.assertEqual(window.model.offset.value, 95.0)
            self.assertTrue(window.model.offset.fixed)
            self.assertEqual(window.background_rows["offset"].spin.value(), 95.0)
            self.assertGreater(window.model.shirley.value, 0.0)  # free: from the data
            window.run_fit()
            self.assertEqual(window.model.offset.value, 95.0)
            # A new background starts from the data, as before.
            window.set_background("linear")
            self.assertNotEqual(window.model.offset.value, 95.0)

    def test_a_line_outside_the_fit_range_is_said_to_be(self) -> None:
        # O 1s (531 eV) went to Fe 2p3/2 without a word.
        x = np.linspace(700.0, 740.0, 401)
        y = 100.0 + pf.gaussian(x, 710.8, 500.0, 2.0) + pf.gaussian(x, 723.9, 250.0, 2.0)
        for unit, per_unit, words in (
            ("eV", 1.0, ("O 1s is at 531 eV", "at 710.8 eV")),
            ("keV", 1000.0, ("O 1s is at 0.531 keV", "at 0.7108 keV")),
            ("meV", 0.001, ("O 1s is at 531000 meV", "at 710800 meV")),
        ):
            with self.subTest(unit=unit):
                window = PeakFitWindow(
                    x / per_unit, y, source_name="Fe", x_label=f"Binding energy ({unit})"
                )
                line = window.add_element_line("O", "1s")
                self.assertAlmostEqual(line.position.value * per_unit, 710.8, places=6)
                window.refresh()
                text = window.lbl_stats.text()
                for part in (*words, "outside the fit range", "Starting values"):
                    self.assertIn(part, text)
                window.run_fit()
                self.assertNotIn("O 1s", window.lbl_stats.text())
        # One inside is put on its energy, with nothing to say.
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Binding energy (eV)")
        self.assertEqual(window.add_element_line("Fe", "2p").position.value, pf.element_line("Fe", "2p")["position"])
        window.refresh()
        self.assertTrue(window.lbl_stats.text().startswith("Starting values"))
        # On the other axes the table's energy does not tell where the line is.
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Kinetic energy (eV)")
        window.add_element_line("O", "1s")
        window.refresh()
        self.assertTrue(window.lbl_stats.text().startswith("Starting values"))

    def test_a_doublet_ticked_by_hand_starts_1_ev_apart(self) -> None:
        # +1 on every axis: a lower binding energy on a kinetic one, 1 keV in keV.
        x, y, _truth = au4f()
        for label, per_unit, expected in (
            ("Binding energy (eV)", 1.0, 1.0),
            ("Photon energy (eV)", 1.0, 1.0),
            ("Kinetic energy (eV)", 1.0, -1.0),
            ("Kinetic energy (keV)", 1000.0, -0.001),
            ("Binding energy (keV)", 1000.0, 0.001),
            ("Binding energy (meV)", 0.001, 1000.0),
        ):
            with self.subTest(label=label):
                window = PeakFitWindow(x / per_unit, y, source_name="Au4f", x_label=label)
                component = window.add_component()
                card = window.cards[component.uid]
                card.chk_doublet.setChecked(True)
                self.assertEqual(component.splitting.value, expected)
                self.assertEqual(card.rows["splitting"].spin.value(), expected)
                self.assertTrue(component.splitting.fixed)
                card.rows["splitting"].spin.setValue(3.67 * expected)
                card.chk_doublet.setChecked(False)
                card.chk_doublet.setChecked(True)  # a typed one stays
                self.assertAlmostEqual(component.splitting.value, 3.67 * expected)
                window.undo()
                window.undo()
                self.assertTrue(window.model.components[0].doublet)

    def test_a_template_keeps_the_edge_steps(self) -> None:
        # It kept the kind of the background only: the next spectrum got
        # points found anew, arctan steps and their default width, and one
        # that had opened as binding energy none (2026-12-13).
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe", x_label="Photon energy (eV)")
        window.apply_template("l23_edge")
        for name, value in (("shape", "erf"), ("width", 2.0), ("ratio", 2.2)):
            window._edge_setting_edited(name, value)
        window.set_edge_point(0, 703.0)
        window.refresh()
        points = window.model.edge_steps.points()
        window.save_template("Fe edge")
        self.addCleanup(window.delete_template, "Fe edge")
        for label in ("Photon energy (eV)", "Energy (eV)"):
            with self.subTest(label=label):
                other = PeakFitWindow(e, 3.0 * mu, source_name="Fe b", x_label=label)
                other.apply_template("Fe edge")
                steps = other.model.edge_steps
                self.assertEqual((steps.shape, steps.width, steps.ratio), ("erf", 2.0, 2.2))
                self.assertEqual(steps.points(), points)
                self.assertEqual(other.axis_mode(), "xas")
                np.testing.assert_allclose(steps.levels, 3.0 * np.array(window.model.edge_steps.levels))
                self.assertIsNotNone(other.run_fit())

    def test_a_template_s_background_normalizes_its_way(self) -> None:
        # The data stayed normalized by the edge-step points under a template
        # with a linear background, until an Undo and Redo (2026-12-13).
        e, mu = fe_l23()
        window = PeakFitWindow(e, mu, source_name="Fe", x_label="Photon energy (eV)")
        window.set_background("linear")
        window.add_component("gaussian")
        window.save_template("linear")
        self.addCleanup(window.delete_template, "linear")
        window = PeakFitWindow(e, mu, source_name="Fe", x_label="Photon energy (eV)")
        window.set_normalized(True)
        self.assertEqual(window._normalization["method"], "points")
        before = window._y.copy()
        window.apply_template("linear")
        expected, _details = pf.normalize_xas(e, mu, **window._norm_regions)
        np.testing.assert_array_equal(window._y, expected)
        self.assertTrue(window.chk_normalize.isChecked())
        self.assertIn("E0", window.lbl_norm.text())
        window.undo()  # one step
        np.testing.assert_array_equal(window._y, before)
        self.assertEqual(window.model.components, [])


    def test_handles_and_names_on_log_axes(self) -> None:
        # They were put at the value itself, 1020 for one: the axis went to
        # 1e300, and a line let go at 3 became 0.5 high.
        x = np.linspace(280.0, 295.0, 301)
        window = PeakFitWindow(
            x, 1000.0 * (0.02 + np.exp(-((x - 285.0) ** 2))), source_name="C 1s", x_label="Binding energy (eV)"
        )
        window.show()
        window.set_background("constant")
        line = window.add_component("gaussian")
        line.position.value, line.height.value = 285.0, 1000.0
        window.refresh()
        handle, ctrl = window._handles[line.uid], window.plot.getPlotItem().ctrl
        base = float(window._evaluation.background[0])
        name = window._line_items[0][2]
        for log_x, log_y in ((False, False), (False, True), (True, True), (False, False)):
            with self.subTest(log_x=log_x, log_y=log_y):
                ctrl.logXCheck.setChecked(log_x)
                ctrl.logYCheck.setChecked(log_y)
                line.position.value, line.height.value = 285.0, 1000.0
                window.refresh()
                place = [np.log10(285.0) if log_x else 285.0, np.log10(base + 1000.0) if log_y else base + 1000.0]
                np.testing.assert_allclose(tuple(handle.pos()), place)
                np.testing.assert_allclose((name.pos().x(), name.pos().y()), place, rtol=1e-3)
                # Let go at 286 eV, 500 on the axes.
                handle.setPos(np.log10(286.0) if log_x else 286.0, np.log10(500.0) if log_y else 500.0)
                self.assertAlmostEqual(line.position.value, 286.0)
                self.assertAlmostEqual(line.height.value, 500.0 - base)
        # They follow at once when Log Y is turned on, and one below 0, which
        # has no place on the axis, is not seen.
        ctrl.logYCheck.setChecked(True)
        end = time.monotonic() + 5.0
        while handle.pos().y() > 10.0 and time.monotonic() < end:
            self.app.processEvents()
        self.assertAlmostEqual(handle.pos().y(), np.log10(500.0))
        line.height.value = -2.0 * base
        window.refresh()
        self.assertFalse(handle.isVisible())
        ctrl.logYCheck.setChecked(False)
        window.refresh()
        self.assertTrue(handle.isVisible())
        self.assertAlmostEqual(handle.pos().y(), -base)

    def test_edge_handles_on_a_log_axis(self) -> None:
        e, mu = fe_l23()
        window = PeakFitWindow(e, 1000.0 * mu, source_name="Fe", x_label="Photon energy (eV)")
        window.show()
        window.set_background("edge_steps")
        points = list(window.model.edge_steps.points())
        heights = pf.background_curve(window.model, np.asarray(points))
        window.plot.getPlotItem().ctrl.logYCheck.setChecked(True)
        window.refresh()
        shown = [handle for handle in window._edge_handles if handle.isVisible()]
        placed = {float(x): float(y) for x, y in zip(points, heights) if y > 0}
        self.assertEqual(len(shown), len(placed))
        for handle in shown:
            self.assertAlmostEqual(10.0 ** handle.pos().y() / placed[float(handle.pos().x())], 1.0)


class PeakFitAppTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def test_fit_a_z_profile_and_save_the_curves(self) -> None:
        x, y, _truth = au4f()
        # Every pixel holds the spectrum, so the z-profile of any area is it.
        data = np.broadcast_to(y[:, None, None], (x.size, 4, 5)).astype(np.float32)
        stack = xr.DataArray(
            data, dims=("z", "y", "x"),
            coords={"z": x, "y": np.arange(4.0), "x": np.arange(5.0)},
        )
        stack.coords["z"].attrs.update(long_name="Binding energy", units="eV")
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(stack, name="Au4f"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.window.plot_z_profile()
        z_window = self.window.z_profile_window
        self.window._maybe_set_1d_operations_target(z_window)
        self.assertTrue(self.window.one_d_operations.btn_peak_fit.isEnabled())
        self.window.one_d_operations.btn_peak_fit.click()
        self.assertEqual(len(self.window.peak_fit_windows), 1)
        fit_window = self.window.peak_fit_windows[0]
        self.assertEqual(fit_window.axis_mode(), "binding")
        fit_window.add_element_line("Au", "4f")
        before = {i.item_id for i in self.window.experiment.items()}
        shown_before = set(self.window.saved_profile_windows)
        fit_window.save_fit()
        added = [i for i in self.window.experiment.items() if i.item_id not in before]
        self.assertEqual(len(added), 4)
        self.assertTrue(added[0].name.startswith("Au4f_fit"), added[0].name)
        details = get_analysis_metadata(added[0])["parameters"]["profile_operation"]
        record = details[pf.PEAK_FIT_METADATA_KEY]
        self.assertEqual(record["kind"], pf.FIT_KIND)
        self.assertEqual(details["curve"], "fit")
        # Only the fit opens; the other curves wait in the Data Browser.
        self.assertEqual(len(set(self.window.saved_profile_windows) - shown_before), 1)
        # ... and only the fit marks the area on the image.
        self.assertEqual(
            [get_analysis_metadata(i)["annotation"]["shown"] for i in added],
            [True, False, False, False],
        )
        self.assertTrue(
            fit_window.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        )
        fit_window.close()
        self.app.processEvents()
        self.assertEqual(self.window.peak_fit_windows, [])

    def test_fit_a_loaded_spectrum_and_save_the_curves(self) -> None:
        # A spectrum loaded from a file has no analysis record.
        x, y, _truth = au4f()
        energy = xr.DataArray(x, dims=("energy",), attrs={"units": "eV"})
        wave = xr.DataArray(
            y, dims=("energy",), coords={"energy": energy}, name="Au4f",
            attrs={"note": "from Igor"},
        )
        item = self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        saved_window = self.window.saved_profile_windows[item.item_id]
        self.window.open_peak_fit(saved_window, "saved")
        fit_window = self.window.peak_fit_windows[0]
        fit_window.add_element_line("Au", "4f").splitting.value = 3.67
        before = {i.item_id for i in self.window.experiment.items()}
        fit_window.save_fit()
        added = [i for i in self.window.experiment.items() if i.item_id not in before]
        self.assertEqual(
            [i.name for i in added],
            ["Au4f_fit", "Au4f_fit_background", "Au4f_fit_Au_4f7_2", "Au4f_fit_Au_4f5_2"],
        )
        first = added[0]
        self.assertEqual(first.kind, "Igor wave")
        self.assertEqual(first.profile.coords["energy"].attrs["units"], "eV")
        self.assertEqual(first.profile.attrs["note"], "from Igor")
        operation = first.profile.attrs["pyathina_profile_operation"]
        self.assertEqual(operation["curve"], "fit")
        self.assertEqual(operation["input_profiles"][0]["item_id"], item.item_id)
        self.assertEqual(operation[pf.PEAK_FIT_METADATA_KEY]["kind"], pf.FIT_KIND)
        self.assertIn("Saved Au4f_fit and 3 more", self.window.statusBar().currentMessage())

    def test_the_tools_read_the_axis_of_a_loaded_spectrum(self) -> None:
        # They saw its axis' bare name, "x": a spectrum loaded from a text
        # file was on binding energies for Peak fitting and on kinetic ones
        # for Background, whatever its column was called (2026-12-13).
        cases = (
            ("x", {"long_name": "Photon energy (eV)"}, "Photon energy (eV)", "xas", True),
            ("x", {"long_name": "Kinetic energy", "units": "eV"}, "Kinetic energy (eV)", "kinetic", True),
            ("x", {"long_name": "Binding energy", "units": "eV"}, "Binding energy (eV)", "binding", False),
            ("energy", {"units": "eV"}, "energy (eV)", None, None),
            ("x", {}, "x", None, None),
        )
        x = np.linspace(80.0, 92.0, 41)
        for axis, attrs, label, mode, to_high_x in cases:
            with self.subTest(axis=axis, attrs=attrs):
                profile = xr.DataArray(
                    np.hypot(x - 86.0, 1.0), dims=(axis,),
                    coords={axis: xr.DataArray(x, dims=(axis,), attrs=attrs)},
                )
                item = self.window.experiment.add_profile(profile, name="loaded", kind="spectrum")
                self.window.display_experiment_item(item.item_id)
                viewer = self.window.saved_profile_windows[item.item_id]
                self.assertEqual(viewer.plot_widget.getPlotItem().getAxis("bottom").labelText, label)
                self.assertEqual(self.window._profile_target_axis_labels(viewer)[0], label)
                if mode is None:
                    continue
                self.window.open_peak_fit(viewer, "saved")
                fit = self.window.peak_fit_windows[-1]
                self.assertEqual((fit._x_label, fit.axis_mode()), (label, mode))
                self.window.open_xps_background_subtraction(viewer, "saved")
                background = self.window.xps_background_windows[-1]
                self.assertEqual(background._integrate_to_high_x(), to_high_x)

    def test_the_lines_of_an_edge_keep_their_names(self) -> None:
        # L₃ and L₂ were both saved as "L" (2026-12-13).
        e, mu = fe_l23()
        wave = xr.DataArray(
            mu, dims=("energy",), name="Fe", attrs={"long_name": "TEY", "units": "A"},
            coords={"energy": xr.DataArray(e, dims=("energy",), attrs={"long_name": "Photon energy", "units": "eV"})},
        )
        item = self.window.experiment.add_profile(wave, name="Fe", kind="spectrum")
        self.window.display_experiment_item(item.item_id)
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        fit = self.window.peak_fit_windows[-1]
        fit.apply_template("l23_edge")

        def save() -> dict:
            before = {i.item_id for i in self.window.experiment.items()}
            fit.save_fit()
            return {i.name: i.profile for i in self.window.experiment.items() if i.item_id not in before}

        saved = save()
        self.assertEqual(list(saved), ["Fe_fit", "Fe_fit_background", "Fe_fit_L3", "Fe_fit_L2"])
        self.assertEqual({curve.attrs["units"] for curve in saved.values()}, {"A"})
        # Normalized, they are no longer in A.
        fit.set_normalized(True)
        for name, curve in save().items():
            self.assertNotIn("units", curve.attrs, name)
            self.assertEqual(curve.attrs["long_name"], "TEY")
        self.assertEqual(fit_map_name("L₃ area %"), "L3_area_pct")

    def test_palette_command(self) -> None:
        command = self.window._commands["peak_fit"]
        self.assertFalse(command.is_enabled())


if __name__ == "__main__":
    unittest.main()
