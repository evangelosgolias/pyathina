"""Additions to Peak fitting: a flat pre-edge level (Normalize), errors from the
noise at each point (the Fermi edge of Calibrate, too), and the end points of a
background from the data."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import energy_calibration as ec
from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina import xas_edges as xe
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.spectrum_sets import SetSpectrum, SpectrumSet
from pyathina.xps_background import xps_background
from tests.qt_cleanup import dispose


def pair(energies, edges=(707.0, 720.1), background: float = 5.0, white_line: float = 5.0):
    """μ+ and μ− of a metal with long tails, on ``background`` edge steps."""
    steps = xe.EdgeSteps(pre=float(energies[0]), edges=edges, post=float(energies[-1]), width=1.2)
    first = pf.voigt(energies, edges[0] + 1.0, white_line, 1.2, 0.72)
    second = pf.voigt(energies, edges[1] + 1.0, 0.45 * white_line, 1.2, 0.96)
    mean = background + xe.step_sum(energies, steps) + first + second
    dichroism = -0.10 * first + 0.09 * second
    return mean + 0.5 * dichroism, mean - 0.5 * dichroism


def fall(energies, share: float = 0.1) -> np.ndarray:
    """Light that falls by ``share`` over the scan."""
    return 1.0 - share * (energies - energies[0]) / np.ptp(energies)


def drag(plot, start: float, stop: float) -> None:
    """A real drag on a graph, from one energy to another, half-way up."""
    plot.window().grab()  # laid out and drawn: the places stay where they are
    view, widget = plot.getViewBox(), plot.viewport()
    height = float(np.mean(view.viewRange()[1]))
    first, last = (
        QPointF(plot.mapFromScene(view.mapViewToScene(QPointF(energy, height)))) for energy in (start, stop)
    )
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    moves = [(QEvent.Type.MouseMove, first, none, none), (QEvent.Type.MouseButtonPress, first, left, left)]
    moves += [(QEvent.Type.MouseMove, first + (last - first) * k / 8, none, left) for k in range(1, 9)]
    for kind, place, button, buttons in [*moves, (QEvent.Type.MouseButtonRelease, last, left, none)]:
        QApplication.sendEvent(widget, QMouseEvent(
            kind, place, QPointF(widget.mapToGlobal(place.toPoint())), button, buttons, Qt.KeyboardModifier.NoModifier
        ))


class FlatPreEdgeTests(unittest.TestCase):
    """Normalize: edge step = 1 with the mean of the pre-edge region."""

    X = np.arange(700.0, 735.01, 0.2)

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def spectrum(cls, seed: int = 3, share: float = 0.0) -> np.ndarray:
        w1, w2 = pair(cls.X, background=2.0)
        noise = 1.0 + np.random.default_rng(seed).normal(0.0, 0.0015, cls.X.size)
        return 200.0 * (w1 + w2) * fall(cls.X, share) * noise

    def opened(self) -> PeakFitWindow:
        window = PeakFitWindow(self.X, self.spectrum(), source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        window.set_background("constant")
        window.set_normalized(True)
        return window

    def test_the_level_and_its_error(self) -> None:
        x = np.round(np.arange(635.0, 660.01, 0.2), 4)
        w1, w2 = pair(x, (638.9, 650.0), background=13.0, white_line=2.2)
        y = 0.5 * (w1 + w2)
        regions = {"pre": (635.0, 637.0), "post": (654.0, 660.0)}
        _line, sloped = pf.normalize_xas(x, y, **regions)
        flat, details = pf.normalize_xas(x, y, flat=True, **regions)
        self.assertAlmostEqual(details["edge_step"], 1.0, delta=0.15)
        self.assertGreater(abs(sloped["edge_step"] - 1.0), 2.0 * abs(details["edge_step"] - 1.0))
        level = y[x <= 637.0].mean()
        self.assertEqual(details["pre_line"], [0.0, level])
        self.assertTrue(details["pre_edge_flat"])
        self.assertNotIn("pre_edge_flat", sloped)
        np.testing.assert_allclose(flat, (y - level) / details["edge_step"])
        rng = np.random.default_rng(8)
        runs = [
            pf.normalize_xas(x, y + rng.normal(0.0, 0.02, x.size), e0=638.9, flat=True, **regions)[1]
            for _run in range(300)
        ]
        scatter = np.std([run["edge_step"] for run in runs])
        self.assertAlmostEqual(np.median([run["edge_step_error"] for run in runs]) / scatter, 1.0, delta=0.2)
        with self.assertRaisesRegex(ValueError, "fewer than two points"):
            pf.normalize_xas(x, y, pre=(634.0, 635.1), post=(654.0, 660.0), flat=True)

    def test_a_background_that_falls_is_said(self) -> None:
        for share, said in ((0.0, False), (0.6, True)):
            y = self.spectrum(share=share)
            details = pf.normalize_xas(self.X, y, pre=(700.0, 704.0), post=(728.0, 735.0), flat=True)[1]
            text = " ".join(details.get("remarks", []))
            self.assertEqual("the background falls over the scan" in text, said, text)

    def test_the_tick_and_undo(self) -> None:
        window = self.opened()
        self.assertFalse(window.chk_norm_flat.isHidden())
        self.assertFalse(window.chk_norm_flat.isChecked())
        before = dict(window._normalization)
        steps = len(window._undo)
        window.chk_norm_flat.setChecked(True)
        self.assertEqual(window._normalization["pre_line"][0], 0.0)
        self.assertEqual(len(window._undo), steps + 1)
        window.undo()
        self.assertFalse(window.chk_norm_flat.isChecked())
        self.assertEqual(window._normalization, before)
        window.redo()
        self.assertTrue(window.chk_norm_flat.isChecked())
        self.assertTrue(window._normalization["pre_edge_flat"])
        window.set_background("edge_steps")  # normalized by the points
        self.assertTrue(window.chk_norm_flat.isHidden())
        window.set_background("constant")
        self.assertTrue(window._normalization["pre_edge_flat"])
        window.set_normalized(False)
        self.assertTrue(window.chk_norm_flat.isHidden())

    def test_no_edge_step_of_before_once_it_is_off(self) -> None:
        window = self.opened()
        window.set_norm_flat(True)
        self.assertIn("edge step", window.lbl_norm.text())
        window.set_axis_mode("binding")  # (it switches Normalize off)
        window.set_axis_mode("xas")
        self.assertFalse(window.chk_normalize.isChecked())
        self.assertTrue(window.chk_norm_flat.isHidden())
        self.assertEqual(window.lbl_norm.text(), "Off: the fit uses the spectrum as measured.")

    def test_the_regions_follow_the_mouse(self) -> None:
        # They lay under the fit range, which takes in the whole spectrum at
        # the start: a drag of one of them moved the fit range instead.
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", pg.getConfigOption("mouseRateLimit"))
        pg.setConfigOption("mouseRateLimit", 0)  # every move counts, however fast
        window = self.opened()
        window.set_norm_flat(True)
        window.resize(1100, 800)
        window.show()
        whole = window.range_region.getRegion()
        drag(window.plot, window._norm_regions["pre"][1], 703.0)
        self.assertAlmostEqual(window._norm_regions["pre"][1], 703.0, delta=0.1)
        inside = self.X <= window._norm_regions["pre"][1]
        self.assertAlmostEqual(window._normalization["pre_line"][1], window._y_raw[inside].mean())
        drag(window.plot, window._norm_regions["post"][0], 729.0)
        self.assertAlmostEqual(window._norm_regions["post"][0], 729.0, delta=0.1)
        self.assertEqual(window.range_region.getRegion(), whole)
        # The edges of the fit range come first, and its middle still moves it.
        drag(window.plot, whole[0], 702.0)
        self.assertAlmostEqual(window.model.fit_range[0], 702.0, delta=0.1)
        self.assertEqual(window._norm_regions["pre"][0], 700.0)
        drag(window.plot, 715.0, 716.0)
        self.assertAlmostEqual(window.model.fit_range[1], whole[1] + 1.0, delta=0.1)

    def test_a_set_keeps_the_choice_of_each_spectrum(self) -> None:
        spectra = {"a": self.spectrum(1), "b": self.spectrum(2)}
        window = PeakFitWindow(
            self.X, spectra["a"], source_name="a", x_label="Photon energy (eV)"
        )
        self.addCleanup(dispose, window)
        window.dataset_id = "a"
        window.spectrum_source = lambda name: SetSpectrum(
            name, name, self.X, spectra[name], x_label="Photon energy (eV)"
        )
        window.set_background("constant")
        window.show_member("a")
        window.set_normalized(True)
        window.set_norm_flat(True)
        self.assertTrue(window.show_member("b"))
        self.assertTrue(window._normalization["pre_edge_flat"])  # it goes along
        window.set_norm_flat(False)
        window.show_member("a")
        self.assertTrue(window._norm_flat)
        self.assertTrue(window.chk_norm_flat.isChecked())
        window.show_member("b")
        self.assertFalse(window._norm_flat)
        # The table of the set says which spectrum has which: the two do not compare.
        window.set_sets([SpectrumSet("s", "s", ("a", "b"), ("a", "b"), "folder", "s")])
        window.set_bar.choose("s")
        window.add_component("gaussian")
        for name in ("a", "b"):
            window.show_member(name)
            window.run_fit()
        _header, rows = window.set_results()
        notes = [cells[-1].split(";")[0] for _name, cells in rows]
        self.assertEqual(notes, ["normalized, flat pre-edge", "normalized"])

    def test_fit_maps_of_a_flat_normalized_fit(self) -> None:
        y = 1000.0 + pf.gaussian(self.X, 709.0, 1500.0, 2.0) + pf.line_curve(
            "step_arctan", self.X, position=707.5, height=400.0, fwhm_g=1.0, fwhm_l=0.0, asymmetry=0.0
        )
        y += np.random.default_rng(1).normal(0.0, 1.0, y.size)
        window = PeakFitWindow(self.X, y, source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        window.set_background("constant")
        window.set_normalized(True)
        window.set_norm_flat(True)
        window.add_component("gaussian")
        window.add_component("step_arctan")
        window.run_fit()
        model = window.map_model()
        level = window._normalization["pre_line"][1]
        step = window._normalization["edge_step"]
        fitted = window.result.model
        self.assertAlmostEqual(model.offset.value, step * fitted.offset.value + level, places=6)
        self.assertEqual(model.slope.value, 0.0)
        stack = np.repeat(y[:, None, None], 3, axis=2)
        maps = fm.fit_maps(model, self.X, stack, fm.FitMapOptions(binning=1, leave_out=0.0))
        name, area = next((key, values) for key, values in maps.maps.items() if "area" in str(key).lower())
        expected = step * pf.component_table(fitted)[0]["area"]
        np.testing.assert_allclose(area, expected, rtol=0.02, err_msg=str(name))


def gold(points: int = 300) -> tuple[pf.FitModel, np.ndarray]:
    x = np.linspace(80.0, 95.0, points)
    line = pf.Component(
        name="Au 4f7/2", position=pf.Parameter(84.0), height=pf.Parameter(9000.0),
        fwhm_g=pf.Parameter(0.6), fwhm_l=pf.Parameter(0.3), doublet=True,
        splitting=pf.Parameter(3.67, True), ratio=pf.Parameter(0.75, True), partner="Au 4f5/2",
    )
    model = pf.FitModel(
        components=[line], background="shirley", offset=pf.Parameter(200.0), shirley=pf.Parameter(0.03),
        fit_range=(80.0, 95.0),
    )
    return model, x


class ErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def shown_over_true(self, points: int, counts: bool, runs: int = 120) -> tuple[np.ndarray, np.ndarray]:
        """The errors given over the scatter of repeated spectra (position,
        height): those of one noise for all points, and the new ones."""
        model, x = gold(points)
        clean = pf.evaluate(model, x).total
        rng = np.random.default_rng(points)
        values, plain, new = [], [], []
        for _run in range(runs):
            y = rng.poisson(clean).astype(float) if counts else clean + rng.normal(0.0, 40.0, x.size)
            line = pf.fit_model(model, x, y).model.components[0]
            pair_ = (line.position, line.height)
            values.append([part.value for part in pair_])
            new.append([part.error for part in pair_])
            plain.append([part.even_error or part.error for part in pair_])
        self.assertTrue(np.all(np.array(new) >= np.array(plain)))
        scatter = np.std(values, axis=0, ddof=1)
        return np.median(plain, axis=0) / scatter, np.median(new, axis=0) / scatter

    def test_a_strong_line_in_counts(self) -> None:
        for points in (300, 100):
            plain, new = self.shown_over_true(points, counts=True)
            self.assertTrue(np.all(plain < 0.7), plain)
            self.assertTrue(np.all((new > 0.8) & (new < 1.25)), new)

    def test_even_noise(self) -> None:
        for points in (300, 100):
            _plain, new = self.shown_over_true(points, counts=False)
            self.assertTrue(np.all((new > 0.8) & (new < 1.3)), new)

    def test_the_formula(self) -> None:
        model, x = gold(120)
        y = np.random.default_rng(1).poisson(pf.evaluate(model, x).total).astype(float)
        rng = np.random.default_rng(9)
        jacobian = rng.normal(0.0, 1.0, (60, 3)) * (1.0, 1e4, 1e-3)
        left = rng.normal(0.0, 1.0, 60)
        inverse = np.linalg.inv(jacobian.T @ jacobian)
        leverage = np.einsum("ij,jk,ik->i", jacobian, inverse, jacobian)
        middle = (jacobian * ((left / (1.0 - leverage)) ** 2)[:, None]).T @ jacobian
        np.testing.assert_allclose(pf.uneven_covariance_of(jacobian, left), inverse @ middle @ inverse, rtol=1e-6)
        self.assertIsNone(pf.uneven_covariance_of(jacobian[:39], left[:39]))
        # The values of a fit do not depend on it.
        with patch.object(pf, "UNEVEN_FROM", 1000):
            before = pf.fit_model(model, x, y)
        after = pf.fit_model(model, x, y)
        for name in ("position", "height", "fwhm_g", "fwhm_l"):
            old, new = (getattr(result.model.components[0], name) for result in (before, after))
            self.assertEqual(old.value, new.value)
            self.assertEqual(old.error, new.even_error or new.error)
        self.assertEqual((before.rse, before.r_squared), (after.rse, after.r_squared))
        self.assertGreater(after.model.components[0].partner_error, before.model.components[0].partner_error)

    def test_what_is_not_determined(self) -> None:
        x = np.linspace(80.0, 92.0, 241)
        y = pf.gaussian(x, 84.0, 1000.0, 0.8) + np.random.default_rng(1).normal(0.0, 5.0, x.size)
        model = pf.FitModel(background="none", fit_range=(80.0, 92.0))
        for position in (84.0, 94.0):
            model.components.append(pf.Component(
                shape="gaussian", position=pf.Parameter(position, position < 90.0),
                height=pf.Parameter(500.0), fwhm_g=pf.Parameter(0.8 if position < 90.0 else 0.1, position < 90.0),
            ))
        inside, outside = pf.fit_model(model, x, y).model.components
        self.assertTrue(0.0 < inside.height.error < 10.0)
        self.assertTrue(np.isnan(outside.height.error) and np.isnan(outside.position.error))
        self.assertIsNone(outside.height.even_error)

    def test_the_words_and_the_record(self) -> None:
        for points, words, kind in (
            (150, "from the noise at each point.", "uneven noise (HC3), at least those of even noise"),
            (39, "for equal noise at all points.", "even noise"),
        ):
            model, x = gold(points)
            y = np.random.default_rng(4).poisson(pf.evaluate(model, x).total).astype(float)
            result = pf.fit_model(model, x, y)
            self.assertEqual(result.errors_text(), f"± = one standard deviation, {words}")
            record = json.loads(json.dumps(pf.fit_record(result, source="Au"), allow_nan=False))
            self.assertEqual(record["statistics"]["errors"], kind)
            height = record["model"]["components"][0]["height"]
            self.assertEqual("error_even_noise" in height, points >= 40)
            if points >= 40:
                self.assertGreater(height["error"], height["error_even_noise"])
            again = pf.model_from_record(record["model"]).components[0].height
            self.assertEqual(again.error, height["error"])
            self.assertEqual(again.even_error, height.get("error_even_noise"))
        for component in model.components:
            for name in ("position", "height", "fwhm_g", "fwhm_l"):
                getattr(component, name).fixed = True
        model.offset.fixed = model.shirley.fixed = True
        result = pf.fit_model(model, x, y)
        self.assertEqual(result.errors_text(), "")
        self.assertNotIn("errors", pf.fit_record(result, source="Au")["statistics"])

    def test_the_window_says_that_the_edge_step_is_not_in_the_errors(self) -> None:
        # The heights of normalized spectra scatter with the edge step, about
        # four times the ± of a white line four steps high: it is said.
        x = np.arange(690.0, 760.0, 0.25)
        line = pf.Component(
            name="white line", shape="gaussian", position=pf.Parameter(709.0), height=pf.Parameter(4.0),
            fwhm_g=pf.Parameter(1.6),
        )
        step = pf.Component(
            name="step", shape="step_arctan", position=pf.Parameter(710.0), height=pf.Parameter(1.0),
            fwhm_l=pf.Parameter(0.5),
        )
        truth = pf.FitModel(background="none", components=[line, step])
        rise = pf.evaluate(truth, x).total
        y = 100.0 * (1.0 + rise + np.random.default_rng(5).normal(0.0, 0.03, x.size))
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        window.set_axis_mode("xas")
        window.set_background("constant")
        window._norm_regions = {"pre": (690.0, 700.0), "post": (740.0, 759.8)}
        for normalized in (False, True):
            window.set_normalized(normalized)
            window.model.components = list(truth.copy().components)
            window._rebuild_cards()
            window.run_fit()
            with self.subTest(normalized=normalized):
                said = "leave out the error of the normalization" in window.lbl_stats.text()
                self.assertEqual(said, normalized, window.lbl_stats.text())
        share = 100.0 * window._normalization["edge_step_error"] / window._normalization["edge_step"]
        self.assertIn(f"known to ± {share:.1f} %", window.lbl_stats.text())

        # Whole, with large letters too: the graph gives it the height.
        window.resize(1240, 780)
        window.show()
        said = window.lbl_stats
        for points in (13, 16, 20):
            font = said.font()
            font.setPointSize(points)
            said.setFont(font)
            said.setText("")
            window.refresh()
            QApplication.processEvents()
            with self.subTest(points=points):
                self.assertGreaterEqual(said.height(), said.heightForWidth(said.width()))

    def test_the_window_says_which_errors(self) -> None:
        model, x = gold(150)
        y = np.random.default_rng(4).poisson(pf.evaluate(model, x).total).astype(float)
        window = PeakFitWindow(x, y, source_name="Au 4f", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        window.model = model.copy()
        window._rebuild_cards()
        window.run_fit()
        self.assertIn("from the noise at each point.", window.lbl_stats.text())
        self.assertNotIn("too small", window.lbl_stats.text())
        window.save_template("Au")
        saved = window._saved_templates()["Au"]["components"][0]["height"]
        self.assertFalse({"error", "error_even_noise"} & set(saved))
        window.model.components[0].height.value += 1.0
        window._model_edited()
        self.assertIsNone(window.model.components[0].height.even_error)

    def test_the_fermi_edge(self) -> None:
        def edge(x, position=0.02):
            return 10.0 + (3000.0 + 300.0 * (x - position)) * ec._step(x, position, 0.15, binding_energy=True)

        for counts in (True, False):
            x = np.linspace(-1.0, 1.0, 200)
            rng = np.random.default_rng(12)
            found, plain = [], []
            for _run in range(200):
                y = rng.poisson(edge(x)).astype(float) if counts else edge(x) + rng.normal(0.0, 40.0, x.size)
                found.append(ec.fermi_edge(x, y))
                with patch.object(pf, "UNEVEN_FROM", 1000):
                    plain.append(ec.fermi_edge(x, y))
            self.assertEqual([e.position for e in found], [e.position for e in plain])
            errors, before = ([e.position_error for e in edges] for edges in (found, plain))
            self.assertTrue(all(new >= old for new, old in zip(errors, before)))
            scatter = np.std([e.position for e in found], ddof=1)
            self.assertAlmostEqual(np.median(errors) / scatter, 1.05, delta=0.2, msg=str(counts))
            if counts:
                self.assertGreater(np.median(errors), 1.05 * np.median(before))
        x = np.linspace(-1.0, 1.0, 39)  # too few to tell
        y = np.random.default_rng(1).poisson(edge(x)).astype(float)
        few = ec.fermi_edge(x, y)
        with patch.object(pf, "UNEVEN_FROM", 1000):
            self.assertEqual(ec.fermi_edge(x, y).position_error, few.position_error)


class EndPointTests(unittest.TestCase):
    """Shirley (data) and Tougaard (data): the points at each end."""

    X = np.round(np.arange(280.0, 295.0, 0.1), 6)

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def spectrum(self, seed: int = 3) -> np.ndarray:
        clean = 3000.0 + pf.voigt(self.X, 285.0, 800.0, 1.0, 0.3) + 60.0 / (1.0 + np.exp(-(self.X - 285.0)))
        return np.random.default_rng(seed).poisson(clean).astype(float)

    def model(self, background: str = "shirley_data", points: int = 3) -> pf.FitModel:
        line = pf.Component(
            name="C 1s", position=pf.Parameter(285.0), height=pf.Parameter(800.0),
            fwhm_g=pf.Parameter(1.0), fwhm_l=pf.Parameter(0.3),
        )
        return pf.FitModel(components=[line], background=background, fit_range=(280.0, 294.9), end_points=points)

    def opened(self) -> PeakFitWindow:
        window = PeakFitWindow(self.X, self.spectrum(), source_name="C 1s", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        window.set_background("shirley_data")
        window.add_component("voigt")
        return window

    def test_the_background_is_that_of_background(self) -> None:
        y = self.spectrum()
        for method in ("shirley", "tougaard"):
            for points in (3, 9, 150, 200):
                expected = xps_background(
                    self.X, y, method=method, bounds=(280.0, 294.9), edge_points=points, integrate_to_high_x=False
                )[0]
                found, details = pf.data_background_details(self.model(f"{method}_data", points), self.X, y)
                np.testing.assert_array_equal(found, expected)
                self.assertAlmostEqual(
                    details["end_error"], pf.noise_sigma(y) / np.sqrt(min(points, self.X.size))
                )

    def test_the_record(self) -> None:
        self.assertNotIn("end_points", pf.model_to_record(self.model("linear")))
        record = pf.model_to_record(self.model(points=9))
        self.assertEqual(pf.model_from_record(record).end_points, 9)
        del record["end_points"]  # one of before
        self.assertEqual(pf.model_from_record(record).end_points, 3)

    def test_more_points_than_half_the_range(self) -> None:
        y = self.spectrum()
        said = pf.fit_model(self.model(points=100), self.X, y).remarks()
        self.assertTrue(any("the background runs through the lines" in text for text in said), said)
        self.assertFalse(any("runs through" in t for t in pf.fit_model(self.model(points=15), self.X, y).remarks()))

    def test_the_row_undo_and_templates(self) -> None:
        window = self.opened()
        self.assertFalse(window.spin_end_points.isHidden())
        self.assertEqual(window.spin_end_points.value(), 3)
        window.spin_end_points.setValue(9)
        result = window.run_fit()
        self.assertEqual(result.background_details["edge_points"], 9)
        self.assertEqual(window.map_model().end_points, 9)
        window.save_template("nine")
        window.undo()
        window.undo()
        self.assertEqual((window.model.end_points, window.spin_end_points.value()), (3, 3))
        window.apply_template("nine")
        self.assertEqual((window.model.end_points, window.spin_end_points.value()), (9, 9))
        window.set_background("shirley")
        self.assertTrue(window.spin_end_points.isHidden())

    def test_a_number_still_being_typed_counts(self) -> None:
        # Without Return: the fit was made with 3 points, and the box went back.
        window = self.opened()
        window.show()

        def type_into(box, text: str) -> None:
            box.setFocus()
            box.lineEdit().selectAll()
            QTest.keyClicks(box.lineEdit(), text)

        type_into(window.spin_end_points, "12")
        window.btn_fit.click()
        self.assertEqual(window.result.background_details["edge_points"], 12)
        self.assertEqual(window.spin_end_points.value(), 12)
        row = window.cards[window.model.components[0].uid].rows["position"]
        # A box that is not touched shows fewer digits, and keeps them all.
        value, steps = window.model.components[0].position.value, len(window._undo)
        self.assertNotEqual(float(row.spin.text()), value)
        row.spin.setFocus()
        window._take_typed()
        self.assertEqual((window.model.components[0].position.value, len(window._undo)), (value, steps))
        self.assertTrue(window._fitted)
        row.fix.setChecked(True)
        type_into(row.spin, "285.4")
        window.btn_fit.click()
        self.assertEqual(window.result.model.components[0].position.value, 285.4)
        type_into(window.spin_end_points, "9")
        self.assertEqual(window.map_model().end_points, 9)  # Fit maps

    def test_a_set_takes_them_along(self) -> None:
        spectra = {name: self.spectrum(seed) for seed, name in enumerate("ab")}
        window = PeakFitWindow(
            self.X, spectra["a"], source_name="a", x_label="Binding energy (eV)"
        )
        self.addCleanup(dispose, window)
        window.dataset_id = "a"
        window.spectrum_source = lambda name: SetSpectrum(
            name, name, self.X, spectra[name], x_label="Binding energy (eV)"
        )
        window.show_member("a")
        window.set_background("shirley_data")
        window.add_component("voigt")
        window.spin_end_points.setValue(12)
        window.run_fit()
        window.show_member("b")
        self.assertEqual(window.run_fit().background_details["edge_points"], 12)

    def test_a_pixel_of_the_maps_is_the_fit(self) -> None:
        y = self.spectrum()
        model = self.model(points=11)
        fitted = pf.fit_model(model, self.X, y)
        stack = np.repeat(y[:, None, None], 2, axis=2)
        maps = fm.fit_maps(fitted.model, self.X, stack, fm.FitMapOptions(binning=1, leave_out=0.0))
        name, area = next((key, values) for key, values in maps.maps.items() if "area" in str(key).lower())
        expected = pf.component_table(fitted.model)[0]["area"]
        np.testing.assert_allclose(area, expected, rtol=1e-3, err_msg=str(name))


if __name__ == "__main__":
    unittest.main()
