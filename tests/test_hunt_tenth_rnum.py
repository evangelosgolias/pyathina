"""Tenth hunt, review of the fixes that change numbers (CG, CJ, CH): cases
that worked in athina 1.50 and did not after them. The right answers are
worked out by hand."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina import peak_fit as pf
from pyathina.analysis import get_analysis_metadata
from pyathina.calibrate_dialog import Calibration
from pyathina.energy_calibration import kinetic_by_background
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.peak_fit_window import TEMPLATES_KEY, PeakFitWindow
from pyathina.quantify_window import QuantifyWindow
from pyathina.xpsprofile import DEFAULT_XPS_ENERGY_PER_PIXEL, DEFAULT_XPS_WORK_FUNCTION
from tests.qt_cleanup import dispose
from tests.test_hunt_ninth_bc import ProfileWindowCase


def l23_yield(energies, jump: float, i0: float = 0.0, noise: float = 0.003) -> np.ndarray:
    """The electron yield over the L₃ (706.8 eV) and L₂ (719.9 eV) edges of
    iron: a background that falls as E^−2.7, as absorption does, and an edge
    ``jump`` times as high as it; ``i0``: how the beam changes meanwhile."""
    x = np.asarray(energies, dtype=float)

    def line(place, width):
        return 1.0 / (1.0 + ((x - place) / (width / 2.0)) ** 2)

    def step(place):
        return 0.5 + np.arctan(2.0 * (x - place)) / np.pi

    edges = 2 / 3 * step(706.8) + 1 / 3 * step(719.9) + 2.0 * line(706.8, 2.2) + 0.9 * line(719.9, 3.0)
    counts = ((x / x[0]) ** -2.7 + jump * edges) * (1.0 + i0 * (x - x[0]) / (x[-1] - x[0]))
    return 1000.0 * counts * (1.0 + noise * np.random.default_rng(1).normal(size=x.size))


class AbsorptionWithoutANameTests(ProfileWindowCase):
    """CJ10 took an axis called "Energy (eV)" for kinetic energies where the
    curve ends lower than it begins. So does the yield of any thin film,
    whose background falls with the photon energy by more than its edge
    jumps up."""

    ENERGIES = np.arange(690.0, 740.0, 0.2)

    def test_the_yield_of_a_thin_film_opens_as_before(self) -> None:
        window = self._fit("thin", 0.0, 0.05)
        self.assertLess(window._y[-10:].mean(), window._y[:10].mean())
        self.assertEqual(window.axis_mode(), "binding")
        window.add_component("gaussian")
        window.set_background("linear")
        window.run_fit()
        self.assertIn("Fit:", window.lbl_stats.text())
        self.assertNotIn("kinetic", window.lbl_stats.text())  # that background has no side

    def test_electrons_over_a_falling_background(self) -> None:
        # Two lines with a step of a tenth below each, and a slope.
        x = np.arange(1395.0, 1410.0, 0.05)
        y = 100.0 - 3.0 * (x - x[0])
        for place, height in ((1402.0, 1000.0), (1405.7, 750.0)):
            y += height * np.exp(-0.5 * ((x - place) / 0.4) ** 2) + 0.1 * height / (1.0 + np.exp((x - place) / 0.4))
        self.assertTrue(kinetic_by_background("Energy (eV)", x, y))
        self.assertFalse(kinetic_by_background("Energy (eV)", 1486.6 - x, y))

    def _fit(self, name: str, low: float, jump: float):
        """Peak fitting of a spectrum whose energies read ``low`` eV less."""
        axis = xr.DataArray(
            self.ENERGIES - low, dims=("energy",), attrs={"units": "eV", "long_name": "Energy"}
        )
        curve = xr.DataArray(l23_yield(self.ENERGIES, jump), dims=("energy",), coords={"energy": axis})
        item = self.window.experiment.add_profile(curve, name=name, kind="spectrum")
        self.window.display_experiment_item(item.item_id)
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        return self.window.peak_fit_windows[-1]

    def test_two_films_are_calibrated_alike_and_have_l2_above_l3(self) -> None:
        thick, thin = self._fit("thick", 0.6, 1.0), self._fit("thin", 0.6, 0.1)
        self.window.apply_calibration(
            thick, Calibration(0.6, "typed", 706.8, "", 706.2, "open_fits", False)
        )
        for window in (thick, thin):
            np.testing.assert_allclose(window._x, self.ENERGIES)
            window.add_element_line("Fe", "2p")
            [line] = window.model.components
            self.assertGreater(line.splitting.value, 12.0)  # Fe 2p1/2: 13.1 eV higher


class RegionsOfASurveyTests(ProfileWindowCase):
    """CH1 kept of the fits saved from one Peak fitting window the last one
    only: of a survey spectrum, whose lines are fitted one after the other in
    one window, Quantify counted one line."""

    ENERGIES = np.arange(500.0, 740.0, 0.2)

    def _listed(self) -> list[list[str]]:
        return sorted([part.name for part in entry.model.components] for entry in self.window._quantify_fits())

    def _survey(self) -> PeakFitWindow:
        x = self.ENERGIES
        axis = xr.DataArray(x, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"})
        y = 100.0 + sum(1000.0 * np.exp(-0.5 * ((x - place) / 0.8) ** 2) for place in (530.0, 710.9))
        curve = xr.DataArray(y, dims=("energy",), coords={"energy": axis})
        item = self.window.experiment.add_profile(curve, name="survey", kind="spectrum")
        self.window.display_experiment_item(item.item_id)
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        return self.window.peak_fit_windows[-1]

    def _counted(self) -> list[str]:
        """The lines that Quantify counts."""
        window = QuantifyWindow(self.window._quantify_fits)
        self.addCleanup(dispose, window)
        window.refresh_fits()
        return sorted(row.population.name for row in window.quantification.rows)

    def test_a_line_fitted_again_without_the_others_counts_once(self) -> None:
        # Over the whole spectrum first, then in its own range; and without a
        # line that turned out to be none: O 1s counted twice, 80 % for 67 %.
        lines = {"O 1s": 530.0, "Fe 2p3/2": 710.9, "Sb 3d5/2": 528.0}
        window = self._survey()

        def fit(low: float, high: float, *names: str) -> None:
            window.model.components.clear()
            window.set_background("linear")
            window.range_region.setRegion((low, high))
            for name in names:
                window.model.components.append(
                    pf.Component(name=name, shape="gaussian", position=pf.Parameter(lines[name]), height=pf.Parameter(900.0))
                )
            window.run_fit()
            window.save_fit()

        fit(501.0, 739.0, "O 1s", "Fe 2p3/2")
        fit(520.0, 540.0, "O 1s", "Sb 3d5/2")
        self.assertEqual(self._counted(), ["Fe 2p3/2", "O 1s", "Sb 3d5/2"])
        fit(520.0, 540.0, "O 1s")
        self.assertEqual(self._counted(), ["Fe 2p3/2", "O 1s"])
        window.close()
        self.app.processEvents()
        self.assertEqual(self._counted(), ["Fe 2p3/2", "O 1s"])

    def test_each_line_counts_and_a_line_fitted_again_counts_once(self) -> None:
        window = self._survey()

        def fit(name: str, place: float, background: str) -> None:
            window.model.components.clear()
            window.set_background(background)
            window.range_region.setRegion((place - 10.0, place + 10.0))
            window.model.components.append(
                pf.Component(name=name, shape="gaussian", position=pf.Parameter(place), height=pf.Parameter(900.0))
            )
            window.run_fit()
            window.save_fit()

        fit("O 1s", 530.0, "linear")
        fit("Fe 2p3/2", 710.9, "linear")
        self.assertEqual(self._listed(), [["Fe 2p3/2"], ["O 1s"]])  # beside the open window
        fit("O 1s", 530.0, "shirley")
        window.close()
        self.app.processEvents()
        self.assertEqual(self._listed(), [["Fe 2p3/2"], ["O 1s"]])
        [oxygen] = [entry for entry in self.window._quantify_fits() if entry.model.components[0].name == "O 1s"]
        self.assertEqual(oxygen.model.background, "shirley")  # the one saved last


class TemplatesOfOtherAxesTests(ProfileWindowCase):
    """CG7 refused every template whose axis was kept as binding energy on a
    kinetic one. Until 1.50 athina called "Kinetische Energie", "K.E." and
    "Energy" binding energy too: such templates were refused on the very
    spectrum they were made on."""

    ENERGIES = np.arange(600.0, 625.0, 0.1)

    def _window(self, label: str, energies=None) -> PeakFitWindow:
        x = self.ENERGIES if energies is None else energies
        middle = float(np.mean(x))
        window = PeakFitWindow(x, 100.0 + 1000.0 * np.exp(-((x - middle) ** 2)), source_name="s", x_label=label)
        self.addCleanup(dispose, window)
        return window

    def _template(self, label: str, place: float, *, of_1_50: str | None = None) -> None:
        """A template with one line at ``place``; ``of_1_50``: as athina 1.50
        kept it, with this kind of axis."""
        window = self._window(label, self.ENERGIES - 612.0 + place)
        window.model.components.append(pf.Component(name="a", position=pf.Parameter(place)))
        window.save_template("RNUM")
        self.addCleanup(window.delete_template, "RNUM")
        if of_1_50 is not None:
            saved = json.loads(app_settings().value(TEMPLATES_KEY))
            saved["RNUM"].pop("axis_known", None)
            saved["RNUM"]["axis"] = of_1_50
            app_settings().setValue(TEMPLATES_KEY, json.dumps(saved))

    def _lines_on(self, label: str) -> list[float]:
        window = self._window(label)
        window.apply_template("RNUM")
        if not window.model.components:
            self.assertIn("so it was not applied", window.lbl_stats.text())
        elif label != "Energy (eV)":
            self.assertEqual(window.axis_mode(), "kinetic")
        return [part.position.value for part in window.model.components]

    def test_a_template_of_1_50_goes_on_the_spectra_it_was_made_on(self) -> None:
        for label in ("Kinetische Energie (eV)", "K.E. (eV)", "Energy (eV)"):
            with self.subTest(label):
                self._template(label, 612.0, of_1_50="binding")
                self.assertEqual(self._lines_on(label), [612.0])
        self.assertEqual(self._lines_on("Kinetic energy (eV)"), [612.0])
        # One that has its lines elsewhere: of binding energies.
        self._template("Binding energy (eV)", 84.0, of_1_50="binding")
        self.assertEqual(self._lines_on("Kinetic energy (eV)"), [])

    def test_only_a_known_kind_is_refused(self) -> None:
        self._template("Energy (eV)", 612.0)  # taken for binding energy, both ends alike
        self.assertEqual(self._lines_on("Kinetic energy (eV)"), [612.0])
        self._template("Binding energy (eV)", 612.0)
        self.assertEqual(self._lines_on("Kinetic energy (eV)"), [])


class ReferencesThatFitTests(ProfileWindowCase):
    """CJ6 refused references at other energies, and with them some that fit:
    energies measured twice, equal but for their last digits, and the I₀ of an
    area of the stack itself, after its energies were put right."""

    PASSES = np.array([0.9, 0.8, 0.5, 0.6, 0.7, 0.85, 0.9, 0.95])  # what the sample lets through
    I0 = np.linspace(1000.0, 800.0, 8)

    def _scan(self, energies, name: str = "scan") -> str:
        """The bare substrate on the left, the sample on the right."""
        data = self.I0[:, None, None] * np.ones((8, 12, 14))
        data[:, :, 7:] *= self.PASSES[:, None, None]
        item_id, _display = self._image(data, name, z=energies)
        stack = self.window.experiment.get(item_id).stack
        stack.data_array.coords["z"].attrs.update(units="eV", long_name="Photon energy")
        return item_id

    def _by_line(self, item_id: str, reference: str) -> np.ndarray:
        """The sample's spectrum in the stack that Normalise by line makes."""
        before = {item.item_id for item in self.window.experiment.items()}
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        self.window._refresh_browser()
        self.window.workspace.select_datasets([reference])
        with patch.object(QMessageBox, "warning") as warning:
            self.window.normalize_active_stack_by_line()
        self.assertEqual([call.args[2] for call in warning.call_args_list], [])
        [made] = [item for item in self.window.experiment.items() if item.item_id not in before]
        return made.stack.data[:, 5, 10]

    def _saved_i0(self, item_id: str) -> str:
        self._z_profile(item_id, self.window.stack_display_windows[item_id], (1.0, 1.0, 4.0, 9.0))
        before = {item.item_id for item in self.window.experiment.items()}
        self.window.save_z_profile()
        [saved] = [item for item in self.window.experiment.items() if item.item_id not in before]
        return saved.item_id

    def test_energies_measured_twice(self) -> None:
        energies = np.repeat([700.1, 701.2, 702.3, 703.4], 2)
        for name, others in (
            ("in single precision", energies.astype(np.float32)),
            ("read back", energies + 0.002 * np.array([1, -1, -1, 1, -1, 1, 1, -1])),
            ("one energy", None),
        ):
            with self.subTest(name):
                own = energies if others is not None else np.full(8, 706.8)
                others = own if others is None else others
                curve = xr.DataArray(self.I0, dims="x", coords={"x": ("x", np.asarray(others, float), {"units": "eV"})})
                reference = self.window.experiment.add_profile(curve, name="i0", kind="spectrum").item_id
                np.testing.assert_allclose(self._by_line(self._scan(own, name), reference), self.PASSES, rtol=1e-6)

    def test_an_area_of_the_stack_itself(self) -> None:
        energies = np.arange(700.0, 708.0)
        # Its energies are 2 eV low, seen after the I0 was saved.
        item_id = self._scan(energies, "later")
        reference = self._saved_i0(item_id)
        self._console('SetScale/P z 702, 1, "eV", later')
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.z_coords, energies + 2.0)
        np.testing.assert_allclose(self._by_line(item_id, reference), self.PASSES, rtol=1e-6)
        # Put right in the Z profile, with Set scale.
        item_id = self._scan(energies, "there")
        window = self._z_profile(item_id, self.window.stack_display_windows[item_id], (1.0, 1.0, 4.0, 9.0))
        window.set_z_display_scale(start=702.0, step=1.0)
        reference = self._saved_i0(item_id)
        saved = self.window.experiment.get(reference).profile
        np.testing.assert_allclose(saved.coords[saved.dims[0]], energies + 2.0)
        np.testing.assert_allclose(self._by_line(item_id, reference), self.PASSES, rtol=1e-6)

    def test_the_stack_turned_round_since(self) -> None:
        item_id = self._scan(np.arange(700.0, 708.0), "turned")
        reference = self._saved_i0(item_id)
        self._console("Reverse/DIM=2 turned")
        self.assertEqual(self.window.experiment.get(item_id).stack.z_coords[0], 707.0)
        np.testing.assert_allclose(self._by_line(item_id, reference), self.PASSES[::-1], rtol=1e-6)


class CompareWithoutUnitsTests(ProfileWindowCase):
    """CJ3 put Compare's curve on a scale set by hand by the numbers of its
    axis, also energies without a unit against layers counted from 0: a line at
    706 eV was drawn at 1406."""

    def test_energies_and_layer_numbers_go_layer_by_layer(self) -> None:
        energies = np.arange(700.0, 721.0)
        spectrum = (1.0 + 9.0 * (energies == 706.0))[:, None, None] * np.ones((1, 12, 14))
        layers, display = self._image(spectrum, "layers", z=np.arange(21.0))
        other, _display = self._image(spectrum, "energies", z=energies)
        window = self._z_profile(layers, display)
        window.set_z_display_scale(start=700.0, step=1.0)
        self._compare(window, other)
        for x, y in ((window._x, window._y), (window._comparison_x, window._comparison_y)):
            self.assertAlmostEqual(float(x[np.argmax(y)]), 706.0)
        self.assertIn("drawn layer by layer", self.window.statusBar().currentMessage())
        # Another stack of layers: by its numbers, as many as there are.
        longer, _display = self._image(np.concatenate([spectrum, spectrum[:5]]), "longer", z=np.arange(26.0))
        self._compare(window, longer)
        window.edit_compare_path.editingFinished.emit()
        np.testing.assert_allclose(window._comparison_x, 700.0 + np.arange(26.0))


class RecordedXPSNumbersTests(ProfileWindowCase):
    """CJ9: an XPS profile window opens with the energy per pixel and the work
    function that the image records."""

    def _open(self, name: str, **recorded):
        item_id, display = self._image(np.ones((1, 12, 14)), name, attrs={
            "Start Voltage": 100.0, "Photon Energy": 200.0, **recorded,
        })
        self._draw_line(display, (0.0, 5.0), (10.0, 5.0))
        self.window._set_active_window(item_id, display)
        self.window.launch_xps_profile()
        window = self.window.xps_profile_windows[item_id]
        display.viewer.show_xps_scale_markers((0.0, 5.0), (10.0, 5.0))
        window.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(window)
        return item_id, window

    @staticmethod
    def _numbers(window) -> tuple[float, float]:
        return window.spin_epp.value(), window.spin_wf.value()

    def test_a_zero_is_no_work_function(self) -> None:
        # Every binding energy was 4.27 eV higher than athina 1.50 had it.
        item_id, window = self._open("zeros", **{"Work Function": 0.0, "EPP": 0.0})
        defaults = (DEFAULT_XPS_ENERGY_PER_PIXEL, DEFAULT_XPS_WORK_FUNCTION)
        self.assertEqual(self._numbers(window), defaults)
        self.window.save_xps_profile_parameters(window)
        [made] = self.window.xps_profiles_from_saved_settings([item_id])
        scale = get_analysis_metadata(self.window.experiment.get(made))["parameters"]["xps_scale"]
        self.assertEqual((scale["energy_per_pixel"], scale["work_function"]), defaults)

    def test_a_preset_of_1_50_does_not_bring_the_defaults_back(self) -> None:
        _item_id, window = self._open("recorded", **{"Work Function": 4.8, "EPP": 0.01})
        self.assertEqual(self._numbers(window), (0.01, 4.8))
        # Typed here, the defaults come back.
        window.spin_epp.setValue(DEFAULT_XPS_ENERGY_PER_PIXEL)
        window.spin_wf.setValue(DEFAULT_XPS_WORK_FUNCTION)
        self.window.save_xps_profile_parameters(window)
        window.spin_wf.setValue(5.0)
        self.window.restore_xps_profile_parameters()
        self.assertEqual(self._numbers(window), (DEFAULT_XPS_ENERGY_PER_PIXEL, DEFAULT_XPS_WORK_FUNCTION))
        # athina 1.50 showed them on every image: in its presets nobody did.
        saved = self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY]
        del saved["strip_sides"], saved["scale"]["marker_distance_px"], saved["typed"]
        self.window.restore_xps_profile_parameters()
        self.assertEqual(self._numbers(window), (0.01, 4.8))
        saved["settings"]["work_function"] = 4.5  # but this was typed
        self.window.restore_xps_profile_parameters()
        self.assertEqual(self._numbers(window), (0.01, 4.5))


if __name__ == "__main__":
    unittest.main()
