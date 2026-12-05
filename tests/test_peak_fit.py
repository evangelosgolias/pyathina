"""Peak fitting: line shapes, doublets, linked widths, backgrounds, XAS
normalization, the fit window and saving a fit."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from pyathina import peak_fit as pf
from pyathina.analysis import get_analysis_metadata
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow, guess_axis_mode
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

    def test_palette_command(self) -> None:
        command = self.window._commands["peak_fit"]
        self.assertFalse(command.is_enabled())


if __name__ == "__main__":
    unittest.main()
