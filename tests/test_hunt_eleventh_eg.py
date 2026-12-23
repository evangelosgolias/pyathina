"""What the eleventh hunt (EG) found in fitting spectra: Baseline, Peak
fitting, its sets and templates."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import baseline as bl
from pyathina import peak_fit as pf
from pyathina import xas_edges as xe
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.spectrum_sets import SetSpectrum, SpectrumSet
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

ENERGY = "Binding energy (eV)"


def setUpModule() -> None:
    global APP
    APP = QApplication.instance() or QApplication([])


class BaselineEndsTests(unittest.TestCase):
    """The spline goes on straight beyond its outermost nodes."""

    def test_two_close_nodes_do_not_throw_the_ends_off(self) -> None:
        # At the left end two nodes 0.2 apart, 1.5 lower at the second: the
        # line through them is 7.5 per eV. (The cubic was at -484 at 80 eV.)
        nodes = [(81.4, 46.6), (81.6, 45.1), (83.8, 48.0), (88.0, 48.0), (92.0, 48.0)]
        x = np.array([80.0, 81.4, 81.6, 88.0, 92.0, 93.0])
        found = bl.interpolate_baseline(x, nodes)
        np.testing.assert_allclose(found[1:5], [46.6, 45.1, 48.0, 48.0], rtol=1e-12)
        self.assertAlmostEqual(found[5], 48.0, places=9)
        # Up to three times the slope of the first two nodes (as PCHIP has it).
        self.assertGreater(found[0], 46.6)
        self.assertLess(found[0], 46.6 + 3.0 * 7.5 * 1.4)

    def test_a_straight_background_stays_straight_to_the_ends(self) -> None:
        x = np.linspace(280.0, 292.0, 121)
        nodes = [(at, 500.0 - 20.0 * (at - 280.0)) for at in (281.3, 284.0, 287.5, 290.9)]
        np.testing.assert_allclose(
            bl.interpolate_baseline(x, nodes), 500.0 - 20.0 * (x - 280.0), rtol=1e-12
        )

    def test_the_hull_spline_beyond_the_part_it_is_fitted_in(self) -> None:
        # Flat at 10, the last tenth masked; the last point before it is 0.1
        # higher: 0.2 per unit from there on, 2 more at the end.
        x = np.linspace(0.0, 100.0, 201)
        y = np.full(x.size, 10.0)
        y[180] = 10.1
        found, _nodes = bl.hull_baseline(x, y, spline=True, mask=x <= 90.0)
        np.testing.assert_allclose(found[:180], 10.0, atol=1e-9)
        self.assertAlmostEqual(found[-1], 12.1, delta=0.05)


class BaselineRangeTests(unittest.TestCase):
    """The automatic nodes lie in the part that is fitted."""

    def test_the_nodes_follow_the_range_dragged(self) -> None:
        x = np.linspace(0.0, 100.0, 201)
        window = bl.BaselineSubtractionWindow(x, 10.0 + 0.5 * x, source_name="c")
        self.addCleanup(dispose, window)
        window.chk_subrange.setChecked(True)
        window.subrange_region.setRegion((10.0, 50.0))
        at = window._nodes[:, 0]
        self.assertGreaterEqual(at.min(), 10.0)
        self.assertLessEqual(at.max(), 50.0)
        # Nodes put by hand stay.
        window._nodes[0] = (12.0, 99.0)
        window._nodes_by_hand = True
        before = window._nodes.copy()
        window.subrange_region.setRegion((20.0, 60.0))
        np.testing.assert_array_equal(window._nodes, before)


class PeakFitSetTests(unittest.TestCase):
    def test_another_set_with_the_spectrum_shown_starts_there(self) -> None:
        x = np.linspace(280.0, 292.0, 121)
        curves = {f"s{i}": 100.0 + pf.gaussian(x, 285.0 + 0.2 * i, 500.0, 1.2) for i in range(4)}
        window = PeakFitWindow(x, curves["s0"], source_name="s0", x_label=ENERGY)
        self.addCleanup(dispose, window)
        window.dataset_id = "s0"
        window.spectrum_source = lambda item: SetSpectrum(item, item, x, curves[item], x_label=ENERGY)
        three, four = ("s0", "s1", "s2"), ("s0", "s1", "s2", "s3")
        window.set_sets([
            SpectrumSet("areas:1", "areas", three, three, "areas", "1"),
            SpectrumSet("folder:2", "folder", four, four, "folder", "2"),
        ])
        window.set_bar.choose("areas:1")
        window.set_bar.show_member(2)
        window.add_component("gaussian")
        window.set_bar.choose("folder:2")
        self.assertEqual((window.source_name, window.member_id), ("s2", "s2"))
        self.assertEqual(window.set_bar.lbl_position.text(), "3 of 4")
        self.assertTrue(window.can_undo())  # nothing was loaded again


class PeakFitTemplateTests(unittest.TestCase):
    def test_a_fixed_line_stays_where_the_template_has_it(self) -> None:
        # The same sample measured over 280-292 and over 275-292 eV: a line
        # at 285 on 100 + 4 (x - 275).
        def spectrum(x):
            return 100.0 + 4.0 * (x - 275.0) + pf.gaussian(x, 285.0, 500.0, 1.2)

        narrow, wide = np.linspace(280.0, 292.0, 121), np.linspace(275.0, 292.0, 171)
        first = PeakFitWindow(narrow, spectrum(narrow), source_name="A", x_label=ENERGY)
        self.addCleanup(dispose, first)
        first.set_background("linear")
        first.add_component("gaussian")
        first.run_fit()
        first.model.offset.fixed = first.model.slope.fixed = True
        first.save_template("eg line")
        self.addCleanup(first.delete_template, "eg line")
        second = PeakFitWindow(wide, spectrum(wide), source_name="B", x_label=ENERGY)
        self.addCleanup(dispose, second)
        second.apply_template("eg line")
        np.testing.assert_allclose(
            pf.background_curve(second.model, [275.0, 285.0]), [100.0, 140.0], rtol=1e-6
        )
        fitted = second.run_fit().model
        self.assertAlmostEqual(fitted.components[0].height.value, 500.0, places=3)
        self.assertTrue(fitted.offset.fixed and fitted.slope.fixed)


class PeakFitNameTests(unittest.TestCase):
    """The names of the components, typed after the fit."""

    def setUp(self) -> None:
        x = np.linspace(80.0, 92.0, 121)
        rng = np.random.default_rng(1)
        y = 100.0 + pf.gaussian(x, 84.0, 500.0, 1.2) + rng.normal(0.0, 3.0, x.size)
        self.window = PeakFitWindow(x, y, source_name="Au", x_label=ENERGY)
        self.addCleanup(dispose, self.window)
        self.window.set_background("constant")
        self.window.add_component("gaussian")
        self.window.run_fit()

    def card(self):
        return next(iter(self.window.cards.values()))

    def type_name(self, name: str) -> None:
        box = self.card().edit_name
        box.selectAll()
        QTest.keyClicks(box, name)

    def test_a_name_still_being_typed_is_saved_and_kept_by_run_fit(self) -> None:
        saved = []
        self.window.result_ready.connect(saved.append)
        self.type_name("Au 4f7/2")  # no Return: a button is clicked
        self.window.save_fit()
        self.assertEqual([entry[2] for entry in saved[0]], ["fit", "fit_background", "fit_Au 4f7/2"])
        record = saved[0][0][3][pf.PEAK_FIT_METADATA_KEY]
        self.assertEqual(record["components"][0]["name"], "Au 4f7/2")
        self.type_name("Au 4f")
        self.window.run_fit()
        self.assertEqual(self.window.model.components[0].name, "Au 4f")
        self.assertEqual(self.card().edit_name.text(), "Au 4f")
        lines = []
        self.window.calibrate_requested.connect(lambda fit: lines.extend(fit.line_positions()))
        self.type_name("Au 4f7/2")
        self.window.btn_calibrate.click()
        self.assertEqual([name for name, _position, _error in lines], ["Au 4f7/2"])

    def test_a_new_name_keeps_the_fit_and_its_errors(self) -> None:
        window, card = self.window, self.card()
        before, table = window.result, window.table_rows()[1]
        self.assertIn("±", table[1])
        told = []
        window.fit_changed.connect(lambda: told.append(window.result.model.components[0].name))
        self.type_name("Au 4f7/2")
        card.edit_name.editingFinished.emit()
        window.copy_table()
        self.assertEqual(window.table_rows()[1], ["Au 4f7/2", *table[1:]])
        self.assertIn("RSE", window.lbl_stats.text())
        self.assertEqual(told, ["Au 4f7/2"])  # Quantify goes by it
        self.assertEqual(window.result.evaluation.lines[0][0], "Au 4f7/2")
        window.undo()
        self.assertIs(window.result, before)
        self.assertEqual(window.table_rows()[1], table)


class BaselineTabTests(unittest.TestCase):
    """The nodes of the Nodes and the Manual tab stay while another is shown."""

    AUTO, MANUAL, NODES = 0, 1, 2

    def setUp(self) -> None:
        self.x = np.linspace(0.0, 100.0, 201)
        y = 10.0 + 0.5 * self.x + 30.0 * np.exp(-(((self.x - 30.0) / 8.0) ** 2))
        self.window = bl.BaselineSubtractionWindow(self.x, y, source_name="c")
        self.addCleanup(dispose, self.window)

    def look_at(self, tab: int) -> None:
        back = self.window.mode_tabs.currentIndex()
        self.window.mode_tabs.setCurrentIndex(tab)
        self.window.mode_tabs.setCurrentIndex(back)

    def test_nodes_put_by_hand_stay(self) -> None:
        window = self.window
        window._node_items[2].setPos((26.0, 23.0))  # dragged
        before = window._nodes.copy()
        self.assertEqual(before[2].tolist(), [26.0, 23.0])
        for tab in (self.AUTO, self.MANUAL):
            self.look_at(tab)
            np.testing.assert_array_equal(window._nodes, before)
            self.assertTrue(window._nodes_by_hand)
        window._auto_nodes()  # the button: placed anew
        self.assertEqual(len(window._nodes), 8)
        self.assertNotEqual(window._nodes[2].tolist(), [26.0, 23.0])

    def test_automatic_nodes_come_back_from_manual_and_follow_the_range(self) -> None:
        window, before = self.window, self.window._nodes.copy()
        self.look_at(self.MANUAL)  # its constant has one node
        np.testing.assert_array_equal(window._nodes, before)
        window.cmb_auto_type.setCurrentText("line")
        window.mode_tabs.setCurrentIndex(self.AUTO)
        window.chk_subrange.setChecked(True)
        window.subrange_region.setRegion((40.0, 80.0))
        window.mode_tabs.setCurrentIndex(self.NODES)
        self.assertGreaterEqual(window._nodes[:, 0].min(), 40.0)
        self.assertLessEqual(window._nodes[:, 0].max(), 80.0)

    def test_the_vertices_of_the_hull_go_to_automatic_nodes(self) -> None:
        window = self.window
        window.mode_tabs.setCurrentIndex(self.AUTO)  # arc hull
        vertices = window._nodes.copy()
        window.mode_tabs.setCurrentIndex(self.NODES)
        np.testing.assert_array_equal(window._nodes, vertices)
        self.assertEqual(window._nodes[0, 0], 0.0)  # a hull has the first point

    def test_the_line_of_the_manual_tab_stays(self) -> None:
        window = self.window
        window.mode_tabs.setCurrentIndex(self.MANUAL)
        window.cmb_manual_type.setCurrentText("line")
        window._node_items[0].setPos((0.0, 5.0))
        for tab in (self.AUTO, self.NODES):
            self.look_at(tab)
            self.assertEqual(window._nodes.tolist(), [[0.0, 5.0], [100.0, 60.0]])
            np.testing.assert_allclose(window._baseline, 5.0 + 0.55 * self.x)


class PeakFitFixedTests(unittest.TestCase):
    """What is fixed stays (Fix: keep this value in the fit)."""

    def test_a_fixed_offset_stays_when_the_normalization_regions_move(self) -> None:
        x = np.linspace(690.0, 740.0, 201)
        y = 3.0 + 2.0 * (x > 707.0) + pf.gaussian(x, 708.5, 3.0, 2.0)
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        window.set_background("constant")
        window.add_component("gaussian")
        window.set_normalized(True)
        row = window.background_rows["offset"]
        row.spin.setValue(0.05)
        row.fix.setChecked(True)
        window.post_region.setRegion((728.0, 738.0))
        self.assertEqual(window._norm_regions["post"], (728.0, 738.0))
        self.assertEqual(window.model.offset.value, 0.05)

    def test_the_handle_of_a_fixed_line_leaves_the_fit(self) -> None:
        x = np.linspace(80.0, 92.0, 121)
        y = 100.0 + pf.gaussian(x, 84.0, 500.0, 1.0) + 2.0 * np.cos(7.0 * x)
        window = PeakFitWindow(x, y, source_name="Au", x_label=ENERGY)
        self.addCleanup(dispose, window)
        window.set_background("constant")
        line = window.add_component("gaussian")
        line.position.fixed = line.height.fixed = True
        window.run_fit()
        steps, table = len(window._undo), window.table_rows()
        handle = window._handles[line.uid]
        at = handle.pos()
        handle.setPos((at.x() + 0.5, at.y() * 1.1))  # dragged
        window._handle_released()
        self.assertTrue(window._refresh_timer.isActive())
        window.refresh()
        self.assertEqual((handle.pos().x(), handle.pos().y()), (at.x(), at.y()))
        self.assertTrue(window._fitted)
        self.assertEqual((len(window._undo), window.table_rows()), (steps, table))

    def test_an_edge_point_dragged_beyond_the_data_comes_back(self) -> None:
        x = np.linspace(690.0, 740.0, 201)
        y = 1.0 + 2.0 * (x > 707.0) + pf.gaussian(x, 708.5, 3.0, 2.0) + pf.gaussian(x, 721.5, 1.0, 2.5)
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        handle, box = window._edge_handles[0], window.edge_editor.spin_for(0)
        for beyond in (650.0, 640.0):  # as far as it goes, then further
            handle.setPos((beyond, 0.0))
            window._handle_released()
            self.assertTrue(window._refresh_timer.isActive())
            window.refresh()
            self.assertEqual(window.model.edge_steps.pre, 690.0)
            self.assertEqual((handle.pos().x(), box.value()), (690.0, 690.0))


class BaselinePolynomialTests(unittest.TestCase):
    def test_a_polynomial_of_high_order_is_the_chebyshev_one(self) -> None:
        # The least-squares polynomial of an order is one, however it is written.
        x = np.linspace(700.0, 730.0, 301)
        y = 100.0 + 400.0 * np.exp(-(x - 700.0) / 4.0) + 20.0 * np.sin(x / 1.3)
        y += pf.gaussian(x, 712.0, 300.0, 1.5)
        # (Of order 30 the powers leave 1e-3 of 475 to the rounding, on some
        # processors 2.5e-3; up to order 20 it is 1e-7.)
        for degree, within in ((3, 1e-6), (12, 1e-6), (20, 1e-5), (30, 2e-2)):
            with self.subTest(degree=degree):
                fits = [
                    bl._fit_model_baseline(x, y, kind=kind, degree=degree)[0]
                    for kind in ("poly", "Chebyshev")
                ]
                np.testing.assert_allclose(*fits, rtol=0.0, atol=within)


class EdgeGuessTests(unittest.TestCase):
    """An element's edges count only where the spectrum rises at them."""

    def test_k_edges_are_not_taken_for_the_metals_beside_them(self) -> None:
        for name, edge, low, high in (
            ("C K, up to Ca L", 284.5, 270.0, 350.0),
            ("O K, from below V L on", 531.0, 510.0, 560.0),
            ("F K, up to Fe L", 688.0, 675.0, 721.0),
            ("Mg K, on Dy M", 1305.0, 1290.0, 1340.0),
        ):
            x = np.arange(low, high, 0.2)
            y = 0.2 + xe.unit_step(x, edge + 1.0, 1.5) + pf.gaussian(x, edge + 1.5, 1.0, 1.6)
            with self.subTest(name):
                self.assertEqual(xe.guess_edges(x, y).edge_set, "k")
                window = PeakFitWindow(x, y, source_name=name, x_label="Photon energy (eV)")
                self.addCleanup(dispose, window)
                self.assertEqual(len(window.model.edge_steps.edges), 1)

    def test_the_metals_are_found_as_before(self) -> None:
        # Also an oxide's lines, 6 eV above the metal's levels, and a line
        # on a background that falls by five times its height.
        for symbol, edge_set in (("Ti", "l23"), ("Mn", "l23"), ("Fe", "l23"), ("Gd", "m45")):
            first, splitting = xe.edge_lines(symbol, edge_set)
            x = np.arange(first - 12.0, first + splitting + 20.0, 0.25)
            for shift, slope in ((0.0, 0.0), (6.0, 0.0), (1.0, -5.0), (1.0, 5.0)):
                if edge_set == "m45" and shift > 3.0:
                    continue
                y = pf.gaussian(x, first + shift, 1.0, 2.0)
                y += pf.gaussian(x, first + shift + splitting, 0.5, 2.5)
                y += 6.0 + slope * (x - x[0]) / np.ptp(x)
                with self.subTest(symbol=symbol, shift=shift, slope=slope):
                    guess = xe.guess_edges(x, y)
                    self.assertEqual((guess.edge_set, guess.symbol), (edge_set, symbol))


class EdgePointsTests(unittest.TestCase):
    """The points of the edge steps stay where they were typed."""

    POINTS = [692.0, 707.0, 720.0, 737.0]

    def window(self) -> PeakFitWindow:
        # Fe L2,3 on steps through these points; the areas of the Gaussians:
        # height x FWHM x 1.0645 = 4.258 and 1.937.
        x = np.linspace(690.0, 740.0, 201)
        steps = xe.EdgeSteps(pre=692.0, edges=(707.0, 720.0), post=737.0, width=1.0)
        y = 0.3 + xe.step_sum(x, steps)
        y += pf.gaussian(x, 708.4, 2.0, 2.0) + pf.gaussian(x, 721.5, 0.7, 2.6)
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        for index, point in enumerate(self.POINTS):
            window.edge_editor.spin_for(index).setValue(point)
        window.edge_editor.spin_width.setValue(1.0)
        window.range_region.setRegion((702.0, 730.0))  # around the white lines
        window._handle_released()
        return window

    def test_the_first_peak_leaves_the_points_outside_the_fit_range(self) -> None:
        window = self.window()
        window.add_component("gaussian")
        self.assertEqual(window.model.edge_steps.points(), self.POINTS)
        window.add_component("gaussian")
        rows = pf.component_table(window.run_fit().model)
        areas = [row["area"] for row in rows if row["area"] is not None]
        np.testing.assert_allclose(areas, [4.258, 1.937], rtol=1e-3)

    def test_normalize_goes_by_the_points_typed(self) -> None:
        window = self.window()
        window.set_normalized(True)
        self.assertEqual(window.model.edge_steps.points(), self.POINTS)
        self.assertEqual(window._normalization["pre_point"], 692.0)
        window.set_background("constant")
        window.set_background("edge_steps")
        self.assertEqual(window.model.edge_steps.points(), self.POINTS)
        # Also from the record of a saved template.
        model = pf.model_from_record(pf.model_to_record(window.model))
        pf.initialize_edge_steps(model, window._x, window._y)
        self.assertEqual(model.edge_steps.points(), self.POINTS)

    def test_another_edge_of_the_scan_gets_points_of_its_own(self) -> None:
        # O K and Fe L2,3 in one scan: found at Fe, then the range on O K.
        x = np.arange(500.0, 760.0, 0.5)
        y = 0.5 * xe.unit_step(x, 531.0, 1.5) + pf.gaussian(x, 532.5, 1.0, 2.0)
        y += 2.0 * xe.unit_step(x, 707.0, 1.0) + xe.unit_step(x, 720.0, 1.0)
        y += pf.gaussian(x, 708.4, 4.0, 2.0) + pf.gaussian(x, 721.5, 1.4, 2.6)
        window = PeakFitWindow(x, y, source_name="O, Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        self.assertEqual(window.model.edge_steps.edge_set, "l23")
        window.range_region.setRegion((515.0, 570.0))
        window._handle_released()
        window.add_component("gaussian")
        steps = window.model.edge_steps
        self.assertEqual((steps.edge_set, len(steps.edges)), ("k", 1))
        self.assertAlmostEqual(steps.edges[0], 531.4, delta=1.0)

    def test_how_the_steps_are_drawn_stays_when_their_points_are_found_again(self) -> None:
        x = np.linspace(690.0, 740.0, 201)
        steps = xe.EdgeSteps(pre=692.0, edges=(707.0, 720.0), post=737.0, width=1.0)
        y = xe.step_sum(x, steps) + pf.gaussian(x, 708.4, 2.0, 2.0) + pf.gaussian(x, 721.5, 0.7, 2.6)
        window = PeakFitWindow(x, y, source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        window.edge_editor.spin_ratio.setValue(1.6)
        window.edge_editor.spin_width.setValue(0.8)
        window.range_region.setRegion((702.0, 730.0))
        window._handle_released()
        window.add_component("gaussian")  # automatic points: found again
        found = window.model.edge_steps
        self.assertGreater(found.pre, 702.0)
        self.assertEqual((found.ratio, found.width), (1.6, 0.8))
        window.edge_editor.setting_edited.emit("edge_set", "m45")  # another set: its own
        self.assertEqual(window.model.edge_steps.ratio, 1.5)


class BackgroundTextTests(unittest.TestCase):
    def test_tougaard_says_which_way_it_integrates(self) -> None:
        # The electrons that lost energy come from lines at higher kinetic,
        # that is lower binding energies.
        x = np.linspace(80.0, 120.0, 81)
        y = 50.0 + pf.gaussian(x, 100.0, 500.0, 2.0)
        for label, side in ((ENERGY, "lower x"), ("Kinetic energy (eV)", "higher x")):
            window = XPSBackgroundSubtractionWindow(x, y, source_name="c", x_label=label)
            self.addCleanup(dispose, window)
            window.cmb_method.setCurrentIndex(window.cmb_method.findData("tougaard"))
            window._refresh_background()
            self.assertIn(f"integrating to {side} (higher kinetic energies)", window.status_label.text())


class PanelSetTests(MainWindowTestCase):
    def test_a_set_of_the_1d_operations_starts_at_their_target(self) -> None:
        self.window._suppress_close_save_prompt = True
        x = np.linspace(80.0, 92.0, 25)
        items = []
        for index in range(3):
            curve = xr.DataArray(
                x * index, dims=("e",),
                coords={"e": xr.DataArray(x, dims=("e",), attrs={"long_name": "Binding energy", "units": "eV"})},
            )
            items.append(self.window.experiment.add_profile(curve, name=f"s{index}", kind="line_profile"))
        self.window._refresh_browser()
        target = self.window.display_saved_profile(items[2])
        self.window._set_1d_operations_target(target)
        bar = self.window.one_d_operations.set_bar
        bar.choose(bar.sets()[0].key)
        self.assertEqual((bar.lbl_member.text(), bar.lbl_position.text()), ("s2", "3 of 3"))
        self.assertIs(self.window._one_d_operations_target, target)
        self.assertEqual(self.window._saved_profile_viewers_for_item(items[0].item_id), [])


if __name__ == "__main__":
    unittest.main()
