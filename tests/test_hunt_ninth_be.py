"""Peak fitting, Baseline, Background, Quantify and the 1D operations (the
ninth hunt, 22 December 2026)."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QProgressDialog

from pyathina.app_peak_fit import fit_map_name, saved_fit_record
from pyathina.baseline import BaselineSubtractionWindow
from pyathina import peak_fit as pf
from pyathina.fit_maps import fit_maps
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DatasetScalingDialog
from pyathina.peak_fit_window import PeakFitWindow, guess_axis_mode
from pyathina.profile_operations import (
    FormulaDialog,
    ProfileDropPlotWidget,
    ProfileOperationsBar,
    repeat_operation,
)
from pyathina.quantify import populations_from_model
from pyathina.spectrum_sets import SetSpectrum, SpectrumSet
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def click(plot_widget, x: float, y: float, modifier=Qt.KeyboardModifier.NoModifier) -> None:
    """A click on a graph where its view has (x, y)."""
    place = plot_widget.mapFromScene(plot_widget.plotItem.vb.mapViewToScene(QPointF(x, y)))
    QTest.mouseClick(plot_widget.viewport(), Qt.MouseButton.LeftButton, modifier, place)


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def baseline(self, x, y, mode: str) -> BaselineSubtractionWindow:
        window = BaselineSubtractionWindow(x, y, source_name="spectrum", x_label="Energy (eV)")
        self.addCleanup(dispose, window)
        window.mode_tabs.setCurrentIndex(["auto", "manual", "nodes"].index(mode))
        window.show()
        self.app.processEvents()
        return window

    def saved(self, window: BaselineSubtractionWindow) -> tuple[np.ndarray, dict]:
        """What Subtract saves."""
        results = []
        window.result_ready.connect(lambda *result: results.append(result))
        window.btn_save_corrected.click()
        _x, values, _name, details = results[-1]
        return values, details

    def test_a_fit_does_not_outlive_its_range(self) -> None:
        # A line up to 20, a step after it: the line through all points is
        # another one, and Subtract saved it after the range was dragged.
        x = np.linspace(0.0, 100.0, 201)
        y = 5.0 + 0.1 * x + np.where(x > 20.0, 30.0, 0.0)
        window = self.baseline(x, y, "manual")
        window.cmb_manual_type.setCurrentText("line")
        window.chk_subrange.setChecked(True)
        window.btn_fit_manual.click()
        self.assertTrue(self.saved(window)[1]["manual"]["fitted"])
        window.subrange_region.setRegion((0.0, 20.0))
        self.assertFalse(self.saved(window)[1]["manual"]["fitted"])
        self.assertNotIn("fitted", window.status_label.text())
        window.btn_fit_manual.click()
        values, details = self.saved(window)
        self.assertEqual(details["fit_details"]["fit_points"], 41)
        np.testing.assert_allclose(values[x <= 20.0], 0.0, atol=1e-9)
        # Nor when the range is changed from another tab.
        window.mode_tabs.setCurrentIndex(0)
        window.chk_subrange.setChecked(False)
        window.mode_tabs.setCurrentIndex(1)
        self.assertFalse(self.saved(window)[1]["manual"]["fitted"])

    def test_nodes_placed_by_hand_stay(self) -> None:
        # A tick, a mask or its mode placed all nodes anew.
        x = np.linspace(0.0, 100.0, 201)
        window = self.baseline(x, 5.0 + 0.1 * x, "nodes")
        changes = (
            lambda: window.chk_subrange.setChecked(True),
            window.btn_reset_subrange.click,
            window.btn_add_mask.click,
            lambda: window._mask_regions[0].setRegion((10.0, 30.0)),
            lambda: window.cmb_mask_mode.setCurrentIndex(1),
            window.btn_clear_masks.click,
            lambda: window.chk_use_masks.setChecked(False),
        )
        window._node_items[3].setPos(40.0, 60.0)
        by_hand = window._nodes.copy()
        self.assertEqual(by_hand[3].tolist(), [40.0, 60.0])
        for change in changes:
            change()
            np.testing.assert_array_equal(window._nodes, by_hand)
        # Those the program placed follow the range, as Auto nodes does.
        window.btn_auto_nodes.click()
        window.subrange_region.setRegion((0.0, 20.0))
        window.cmb_mask_mode.setCurrentIndex(0)
        self.assertEqual(window._nodes.shape[0], 8)
        self.assertLessEqual(window._nodes[:, 0].max(), 20.0)

    def test_the_mask_mode_leaves_a_line_drawn_by_hand(self) -> None:
        # Its box put the 8 automatic nodes in place of the line's two.
        x = np.linspace(0.0, 100.0, 201)
        window = self.baseline(x, 5.0 + 0.1 * x, "manual")
        window.cmb_manual_type.setCurrentText("line")
        window._node_items[0].setPos(0.0, 20.0)
        window._node_items[1].setPos(100.0, 30.0)
        window.cmb_mask_mode.setCurrentIndex(1)
        values, details = self.saved(window)
        self.assertEqual(details["nodes"], [[0.0, 20.0], [100.0, 30.0]])
        np.testing.assert_allclose(values, -15.0, atol=1e-12)  # 5 + 0.1 x - (20 + 0.1 x)
        # They are not nodes placed on the Nodes tab, which would stay there.
        window.mode_tabs.setCurrentIndex(2)
        window.chk_subrange.setChecked(True)
        self.assertEqual(window._nodes.shape[0], 8)

    def test_clicks_change_the_nodes_on_their_tab_only(self) -> None:
        x = np.linspace(0.0, 100.0, 201)
        window = self.baseline(x, 5.0 + 0.1 * x, "nodes")
        window.btn_add_node.click()
        click(window.plot_widget, 33.0, 9.0)
        self.assertEqual(window._nodes.shape[0], 9)
        click(window.plot_widget, 33.0, 9.0, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(window._nodes.shape[0], 8)
        window.mode_tabs.setCurrentIndex(1)
        window.cmb_manual_type.setCurrentText("poly")
        window.spin_manual_degree.setValue(2)
        window.btn_fit_manual.click()
        nodes = window._nodes.copy()
        self.assertEqual(nodes.shape[0], 3)
        for modifier in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            click(window.plot_widget, 33.0, 9.0, modifier)
            np.testing.assert_array_equal(window._nodes, nodes)
            self.assertTrue(self.saved(window)[1]["manual"]["fitted"])

    def log_axes(self, window: BaselineSubtractionWindow, x: bool, y: bool) -> None:
        """Plot Options > Transforms, with the graph on 1 to 100."""
        item = window.plot_widget.plotItem
        item.ctrl.logXCheck.setChecked(x)
        item.ctrl.logYCheck.setChecked(y)
        self.app.processEvents()
        item.vb.setRange(
            xRange=(0.0, 2.0) if x else (1.0, 100.0), yRange=(0.0, 2.0) if y else (1.0, 100.0), padding=0
        )
        self.app.processEvents()

    def test_nodes_on_log_axes(self) -> None:
        # A click went in at the logarithm: 10 on the axis was a node at 1.
        x = np.linspace(1.0, 100.0, 100)
        for log_x, log_y in ((False, True), (True, False), (True, True)):
            with self.subTest(log_x=log_x, log_y=log_y):
                window = self.baseline(x, np.full(100, 50.0), "nodes")
                before = window._nodes.copy()
                line = window._baseline.copy()
                self.log_axes(window, log_x, log_y)
                # The handles are on the nodes, which stay.
                np.testing.assert_array_equal(window._nodes, before)
                np.testing.assert_array_equal(window._baseline, line)
                for item, (node_x, node_y) in zip(window._node_items, before):
                    self.assertAlmostEqual(item.pos().x(), np.log10(node_x) if log_x else node_x)
                    self.assertAlmostEqual(item.pos().y(), np.log10(node_y) if log_y else node_y)
                window.btn_add_node.click()
                click(window.plot_widget, 1.0 if log_x else 10.0, 1.0 if log_y else 10.0)
                self.assertEqual(window._nodes.shape[0], 9)
                added = window._nodes[np.argmin(window._nodes[:, 1])]
                np.testing.assert_allclose(added, [10.0, 10.0], rtol=0.1)  # a pixel or two
                np.testing.assert_allclose(window._baseline[9], 10.0, rtol=0.1)
                # Dragged to 20 | 30, then removed there.
                item = window._node_items[int(np.argmin(window._nodes[:, 1]))]
                place = (np.log10(20.0) if log_x else 20.0, np.log10(30.0) if log_y else 30.0)
                item.setPos(*place)
                np.testing.assert_allclose(
                    window._nodes[np.argmin(window._nodes[:, 1])], [20.0, 30.0], rtol=1e-12
                )
                click(window.plot_widget, *place, Qt.KeyboardModifier.ShiftModifier)
                np.testing.assert_array_equal(window._nodes, before)

    def test_regions_on_a_log_axis(self) -> None:
        x = np.linspace(0.0, 100.0, 101)
        window = self.baseline(x, np.full(101, 50.0), "nodes")
        window.chk_subrange.setChecked(True)
        window.btn_add_mask.click()
        window._mask_regions[0].setRegion((7.0, 13.0))
        used = window._fit_mask()
        self.assertEqual(np.count_nonzero(used), 101 - 7)
        # Turning Log X on and off changes nothing, not at 0 or on an edge.
        for log_x in (True, False, True):
            self.log_axes(window, log_x, False)
            np.testing.assert_array_equal(window._fit_mask(), used)
            details = window._baseline_details("subtracted")
            self.assertEqual(details["subrange"], [0.0, 100.0])
            self.assertEqual(details["mask_regions"], [[7.0, 13.0]])
        np.testing.assert_allclose(window._mask_regions[0].getRegion(), np.log10([7.0, 13.0]))
        np.testing.assert_allclose(window.subrange_region.getRegion(), [0.0, 2.0])
        # Moved on the log axis: the x read there.
        window._mask_regions[0].setRegion(np.log10([19.5, 40.5]))
        window.subrange_region.setRegion((np.log10(4.5), 2.0))
        np.testing.assert_array_equal(
            np.flatnonzero(window._fit_mask()), [*range(5, 20), *range(41, 101)]
        )
        window.btn_reset_subrange.click()
        self.assertEqual(window._baseline_details("subtracted")["subrange"], [0.0, 100.0])

    def test_a_node_below_zero_has_no_handle_on_a_log_axis(self) -> None:
        x = np.linspace(1.0, 100.0, 100)
        window = self.baseline(x, np.linspace(-20.0, 50.0, 100), "nodes")
        nodes = window._nodes.copy()
        self.log_axes(window, False, True)
        self.assertEqual(
            [item.isVisible() for item in window._node_items], [bool(y > 0) for y in nodes[:, 1]]
        )
        self.log_axes(window, False, False)
        self.assertTrue(all(item.isVisible() for item in window._node_items))
        np.testing.assert_array_equal(window._nodes, nodes)

    def test_the_l23_steps_start_in_the_unit_of_the_axis(self) -> None:
        # 13 and 0.6 were keV on an axis in keV, and meV on one in meV: no
        # step in sight.
        x = np.linspace(695.0, 740.0, 226)
        y = 1.0 + 1.0 / (1.0 + np.exp(-(x - 707.03) / 0.5))
        lines = []
        for unit, per_unit in (("eV", 1.0), ("keV", 1000.0), ("meV", 0.001)):
            window = BaselineSubtractionWindow(
                x / per_unit, y, source_name="Fe", x_label=f"Photon energy ({unit})"
            )
            self.addCleanup(dispose, window)
            window.mode_tabs.setCurrentIndex(1)
            window.cmb_manual_type.setCurrentText("XAS L2,3")
            self.assertAlmostEqual(window.spin_manual_xas_split.value(), 13.0 / per_unit)
            self.assertAlmostEqual(window.spin_manual_xas_width.value(), 0.6 / per_unit)
            lines.append(window._baseline)
        np.testing.assert_allclose(lines[1], lines[0], rtol=1e-6)
        np.testing.assert_allclose(lines[2], lines[0], rtol=1e-6)


class FitAllTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_stop_leaves_the_model_of_a_spectrum_not_reached(self) -> None:
        # Its older fit, of one line, came in place of the two on screen.
        x = np.linspace(80.0, 92.0, 121)
        y = pf.gaussian(x, 84.0, 800.0, 1.0) + pf.gaussian(x, 88.0, 500.0, 1.0)
        window = PeakFitWindow(x, y, source_name="b", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        window.dataset_id = "b"
        window.spectrum_source = lambda name: SetSpectrum(name, name, x, y, "Binding energy (eV)")
        window.set_sets([SpectrumSet(key="k", name="set", kind="folder", source_id="f",
                                     members=("a", "b", "c"), names=("a", "b", "c"))])
        window.set_bar.choose("k")
        self.assertEqual(window.member_id, "b")
        window.set_background("none")
        window.add_component("gaussian")
        window.run_fit()
        window.add_component("gaussian")
        for stop_after, fitted in ((1, False), (2, True)):
            with self.subTest(stop_after=stop_after):
                asked = iter(range(10))
                with patch.object(
                    QProgressDialog, "wasCanceled", lambda _dialog: next(asked) >= stop_after
                ):
                    self.assertEqual(window.fit_set(), stop_after)
                self.assertEqual(len(window.model.components), 2)
                self.assertEqual(window._fitted, fitted)


class FitMapNameTests(unittest.TestCase):
    def test_each_component_keeps_its_maps(self) -> None:
        # The second "A" became "A (2)", the third's own name: its map was lost.
        x = np.linspace(0.0, 30.0, 61)
        model = pf.FitModel(background="none", fit_range=(0.0, 30.0))
        heights = {5.0: 10.0, 15.0: 40.0, 25.0: 70.0}
        for name, (position, height) in zip(("A", "A", "A (2)"), heights.items()):
            component = pf.Component(name=name, shape="gaussian")
            component.position.value, component.height.value = position, height
            component.fwhm_g.value = 2.0
            model.components.append(component)
        y = sum(pf.gaussian(x, position, height, 2.0) for position, height in heights.items())
        maps = fit_maps(model, x, y[:, None, None])
        areas = [values[0, 0] for key, values in maps.maps.items() if key.endswith(" area")]
        unit_area = 2.0 * np.sqrt(np.pi / (4.0 * np.log(2.0)))
        np.testing.assert_allclose(areas, unit_area * np.array(list(heights.values())), rtol=1e-3)
        self.assertEqual(len({fit_map_name(key) for key in maps.maps}), len(maps.maps))

    def test_names_in_greek_tell_the_maps_apart(self) -> None:
        self.assertEqual(fit_map_name("α area"), "α_area")
        self.assertEqual(fit_map_name("β-Fe area %"), "β_Fe_area_pct")
        self.assertEqual(fit_map_name("Fe 2p3/2 (OH)_1 area"), "Fe_2p3_2_OH_1_area")


class KeVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def spectrum(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A line on the losses Tougaard's universal curve gives it: the
        measured j solves j = line + ∫ K(E − E') j(E') dE'."""
        x = np.arange(80.0, 130.0, 0.25)
        line = pf.gaussian(x, 90.0, 1000.0, 2.0)
        lost = x[:, None] - x[None, :]
        kernel = np.where(lost > 0, 2866.0 * lost / (1643.0 + lost**2) ** 2, 0.0) * 0.25
        measured = np.linalg.solve(np.eye(x.size) - kernel, line)
        return x, measured, line

    def test_tougaard_on_an_axis_in_kev(self) -> None:
        # C = 1643 was taken as keV²: another background, without a word.
        x, y, line = self.spectrum()
        found = {}
        for unit, per_unit in (("eV", 1.0), ("keV", 1000.0), ("meV", 0.001)):
            window = XPSBackgroundSubtractionWindow(
                x / per_unit, y, source_name="s", x_label=f"Binding energy ({unit})"
            )
            self.addCleanup(dispose, window)
            window.spin_edge_points.setValue(1)
            window.cmb_method.setCurrentIndex(window.cmb_method.findData("tougaard"))
            window._finish_refresh()
            found[unit] = window._background
            np.testing.assert_allclose(window._background, y - line, atol=1.0)  # (up to 35)
            # B is the universal curve's, in eV² for both.
            self.assertAlmostEqual(window._details["scale"], 2866.0, delta=30.0)
            low, high = window._details["bounds"]  # on the axis itself
            self.assertAlmostEqual(high, x[-1] / per_unit)
        np.testing.assert_allclose(found["keV"], found["eV"], rtol=1e-9)
        np.testing.assert_allclose(found["meV"], found["eV"], rtol=1e-9)

    def test_tougaard_of_the_data_in_a_fit_in_kev(self) -> None:
        x, y, line = self.spectrum()
        area = float(np.sum(line) * 0.25)
        window = PeakFitWindow(x / 1000.0, y, source_name="s", x_label="Binding energy (keV)")
        self.addCleanup(dispose, window)
        window.set_background("tougaard_data")
        window.add_component("gaussian")
        result = window.run_fit()
        np.testing.assert_allclose(result.data_background, y - line, atol=1.0)  # (up to 35)
        self.assertAlmostEqual(1000.0 * pf.component_table(result.model)[0]["area"], area, delta=0.01 * area)
        # The unit goes along: into Fit maps, a saved record, a step of Undo.
        maps = fit_maps(window.map_model(), x / 1000.0, y[:, None, None])
        self.assertAlmostEqual(1000.0 * maps.maps[f"{result.model.components[0].name} area"][0, 0],
                               area, delta=0.01 * area)
        window.undo()
        for model in (window.model, pf.model_from_record(pf.model_to_record(result.model))):
            self.assertEqual(model.ev_per_unit, 1000.0)
        # ... and changes with the spectrum shown.
        window._load_spectrum(SetSpectrum("other", "other", x, y, "Binding energy (eV)", "Counts"))
        self.assertEqual(window.model.ev_per_unit, 1.0)


class QuantifyUnitTests(MainWindowTestCase):
    def test_areas_from_kev_ev_and_mev_spectra_add_up(self) -> None:
        # C 1s on an axis in keV beside O 1s in eV: C came to 0.1 %. In meV
        # N 1s counted 1000 times.
        def fit(name: str, position: float, height: float, per_unit: float) -> PeakFitWindow:
            x = np.arange(position - 8.0, position + 8.0, 0.1)
            unit = {1000.0: "keV", 1.0: "eV", 0.001: "meV"}[per_unit]
            item = self.window.experiment.add_profile(
                xr.DataArray(
                    pf.gaussian(x, position, height, 1.5), dims=("E",),
                    coords={"E": xr.DataArray(x / per_unit, dims=("E",),
                                              attrs={"long_name": "Binding energy", "units": unit})},
                ),
                name=name, kind="spectrum",
            )
            self.window.display_experiment_item(item.item_id)
            self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
            window = self.window.peak_fit_windows[-1]
            window.set_background("none")
            window.add_component("gaussian")
            window.model.components[0].name = name
            window.run_fit()
            return window

        def amounts() -> dict[str, float]:
            areas = {}
            for entry in self.window._quantify_fits():
                for population in populations_from_model(entry.model, entry.name):
                    areas[population.name] = population.area
            return areas

        windows = [fit("C 1s", 284.0, 1000.0, 1000.0), fit("O 1s", 531.0, 2000.0, 1.0),
                   fit("N 1s", 400.0, 500.0, 0.001)]
        unit_area = 1.5 * np.sqrt(np.pi / (4.0 * np.log(2.0)))  # a Gaussian of FWHM 1.5 eV
        for saved in ("open", "saved", "saved before the unit was"):
            with self.subTest(saved):
                found = amounts()
                self.assertAlmostEqual(found["C 1s"], 1000.0 * unit_area, delta=2.0)
                self.assertAlmostEqual(found["O 1s"], 2000.0 * unit_area, delta=2.0)
                self.assertAlmostEqual(found["N 1s"], 500.0 * unit_area, delta=2.0)
            if saved == "open":
                for window in windows:
                    window.btn_save.click()
                    window.close()
                records = [
                    record for item in self.window.experiment.items()
                    if (record := saved_fit_record(item)) is not None
                ]
                self.assertEqual(len(records), 3)
            else:
                for record in records:
                    record["model"].pop("ev_per_unit", None)


class EnergyAxisNameTests(MainWindowTestCase):
    # (name, its kind): the short names were taken for the other energies,
    # or for none.
    SHORT = (
        ("BE (eV)", "binding"), ("BE", "binding"), ("E_B (eV)", "binding"), ("EB (keV)", "binding"),
        ("E_b", "binding"), ("Ebind (eV)", "binding"), ("KE (eV)", "kinetic"), ("KE", "kinetic"),
        ("Ekin (eV)", "kinetic"), ("E_kin (eV)", "kinetic"), ("Ek (eV)", "kinetic"),
    )
    KNOWN = (
        ("Binding energy (eV)", "binding"), ("binding", "binding"), ("BINDING ENERGY", "binding"),
        ("Kinetic energy (eV)", "kinetic"), ("Kinetic Energy", "kinetic"), ("STV (V)", "kinetic"),
        ("Start voltage (V)", "kinetic"), ("start energy (eV)", "kinetic"),
        ("Photon energy (eV)", "xas"), ("photon energy at BE 284", "xas"), ("hv (eV)", "xas"),
        ("hν (eV)", "xas"),
    )
    NONE = (
        "Energy (eV)", "energy", "x", "", "index", "distance (µm)", "Be 1s (eV)", "Be", "beam (A)",
        "beamline", "make", "keV", "Energy (keV)", "Bed", "H_EB (mT)", "ke", "be", "E − E_F (eV)",
    )

    def test_the_kind_of_an_axis_by_its_name(self) -> None:
        from pyathina.energy_calibration import energy_axis_kind

        for name, kind in self.SHORT + self.KNOWN:
            with self.subTest(name=name):
                self.assertEqual(energy_axis_kind(name), kind)
                self.assertEqual(guess_axis_mode(name), kind)
        for name in self.NONE:
            with self.subTest(name=name):
                self.assertIsNone(energy_axis_kind(name))
                self.assertEqual(guess_axis_mode(name), "binding")  # as before

    def test_background_goes_by_the_same_names(self) -> None:
        x = np.linspace(80.0, 92.0, 25)
        window = XPSBackgroundSubtractionWindow(x, np.hypot(x - 86.0, 1.0), source_name="s")
        self.addCleanup(dispose, window)
        names = self.SHORT + self.KNOWN + tuple((name, None) for name in self.NONE)
        for name, kind in names:
            with self.subTest(name=name):
                window._x_label = name
                # Where the name does not say both ends of this curve are
                # alike: binding energies, as in Peak fitting.
                self.assertEqual(window._integrate_to_high_x(), kind not in ("binding", None))

        class Target:
            pass

        for name, kind in names:
            with self.subTest(name=name):
                self.window._profile_target_axis_labels = lambda _target, name=name: (name, "Counts")
                self.assertEqual(self.window._is_xps_curve(Target()), kind in ("binding", "kinetic"))


class ScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, columns: int) -> DatasetScalingDialog:
        dialog = DatasetScalingDialog(ImageStack(np.zeros((1, 2, columns)), name="img"))
        self.addCleanup(dispose, dialog)
        return dialog

    def test_an_axis_that_ends_at_zero(self) -> None:
        # The last digit of the step the dialog wrote itself was against it.
        for columns in (512, 1000, 1024, 2048):
            for start, end in (("-50", "0"), ("-5", "0"), ("0", "-50"), ("0", "50"), ("-1e-7", "0")):
                with self.subTest(columns=columns, start=start, end=end):
                    dialog = self.dialog(columns)
                    dialog._rows["x"]["start"].setText(start)
                    dialog._rows["x"]["end"].setText(end)
                    dialog._rows["y"]["units"].setText("µm")
                    ranges, _labels, units = dialog.scaling()
                    self.assertEqual(ranges["x"], (float(start), float(end)))
                    self.assertEqual(units["y"], "µm")
                    # Calculated from the step instead: the same axis.
                    dialog._rows["x"]["calculated"].setCurrentIndex(1)
                    np.testing.assert_allclose(
                        dialog.scaling()[0]["x"], (float(start), float(end)), atol=1e-9 * 50
                    )

    def test_a_decimal_comma(self) -> None:
        dialog = self.dialog(11)
        row = dialog._rows["x"]
        row["calculated"].setCurrentIndex(1)  # the end, from the step
        row["step"].setText("0,05")
        row["step"].editingFinished.emit()
        self.assertEqual(row["end"].text(), "0.5")
        self.assertEqual(dialog.scaling()[0]["x"], (0.0, 0.5))

    def test_values_that_do_not_fit_together_are_refused(self) -> None:
        for start, step, end in (("-50", "0.05", "0"), ("-50", "0.0488758554", "0.001"), ("0", "1", "1022")):
            with self.subTest(start=start, step=step, end=end):
                dialog = self.dialog(1024)
                for key, text in (("start", start), ("step", step), ("end", end)):
                    dialog._rows["x"][key].setText(text)
                # (The dialog calculates one of the three before it looks.)
                with patch.object(dialog, "_update_axis_calculated"), self.assertRaises(ValueError):
                    dialog.scaling()


class ExpressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_an_expression_of_w1_alone_can_be_made_on_a_set(self) -> None:
        # With another curve on the graph it could not, though it was unused.
        x = np.arange(3.0)
        bar = ProfileOperationsBar(
            ProfileDropPlotWidget(), lambda: (x, x + 1.0, [("other", x, x + 5.0)]), expanded=True
        )
        self.addCleanup(dispose, bar)

        def made(expression: str) -> dict | None:
            def typed(dialog) -> QDialog.DialogCode:
                dialog.expression_edit.setText(expression)
                return QDialog.DialogCode.Accepted

            with patch.object(FormulaDialog, "exec", typed):
                bar.btn_formula.click()
            return bar.last_operation

        for expression in ("2*w1", "log(w1)^2 + 1"):
            operation = made(expression)
            self.assertEqual(operation["expression"], expression)
        values, _name, _details = repeat_operation(made("2*w1"), x, x + 10.0)
        np.testing.assert_array_equal(values, [20.0, 22.0, 24.0])
        for expression in ("w1/w2", "w2", "maximum(w1, w2)"):
            self.assertIsNone(made(expression))


if __name__ == "__main__":
    unittest.main()
