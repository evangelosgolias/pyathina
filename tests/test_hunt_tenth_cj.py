"""Tenth hunt, CJ: one number worked out in two ways, by two tools or from
the same data stored another way, must come out the same. The expected
values are worked out by hand."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina.app_peak_fit import CALIBRATION_METADATA_KEY
from pyathina.calibrate_dialog import CalibrateDialog, Calibration
from pyathina.chunks import reduce_chunks
from pyathina.energy_calibration import kinetic_by_background
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.particle_analysis import analyze_particles
from pyathina.peak_fit import data_background
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.profile_operations import FormulaDialog, aligned_profile_values
from pyathina.spectrum_sets import SpectrumSet
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from pyathina.xmcd import segment_domains
from pyathina.xpsprofile import DEFAULT_XPS_ENERGY_PER_PIXEL, DEFAULT_XPS_WORK_FUNCTION
from pyathina.zprofile import ZProfileScaleDialog
from tests.qt_cleanup import dispose
from tests.test_hunt_ninth_bc import ProfileWindowCase

# An absorption scan with finer steps over its edge, as they are measured:
# 65 energies from 690 to 730 eV, 0.625 eV apart on average.
EDGE_SCAN = np.concatenate([np.arange(690.0, 705.0), np.arange(705.0, 713.0, 0.25), np.arange(713.0, 731.0)])


class ProfileCase(ProfileWindowCase):
    def _stack(self, data, name: str, *, z=None, x=None, y=None, t=None, units=None, attrs=None, show=True) -> str:
        """A dataset with these axes, in eV, µm and s unless ``units`` says
        otherwise, with its window unless ``show`` is off; its id."""
        data = np.asarray(data)
        given = {"t": t, "z": z, "y": y, "x": x}
        units = {"t": "s", "z": "eV", "y": "µm", "x": "µm", **(units or {})}
        coords = {}
        for dim, size in zip("tzyx"[-data.ndim:], data.shape):
            values = np.arange(size) if given[dim] is None else given[dim]
            coords[dim] = xr.DataArray(np.asarray(values, dtype=float), dims=(dim,), attrs={"units": units[dim]})
        array = xr.DataArray(data, dims=tuple(coords), coords=coords, attrs=attrs or {})
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))
        if show:
            self.window.display_experiment_item(item_id)
        return item_id

    def _spectrum_stack(self, spectrum, energies, name: str = "scan", **more) -> str:
        """Every pixel of 8 x 9 has this spectrum."""
        return self._stack(np.asarray(spectrum)[:, None, None] * np.ones((1, 8, 9)), name, z=energies, **more)

    def _z_profile_of(self, item_id: str):
        return self._z_profile(item_id, self.window.stack_display_windows[item_id])

    def _set_scale(self, window, **typed) -> ZProfileScaleDialog:
        """Set scale with these numbers typed, then OK; ``calculated`` is
        picked first."""
        shown = []

        def ok(dialog):
            shown.append(dialog)
            calculated = typed.pop("calculated", None)
            if calculated:
                dialog.cmb_calculated.setCurrentIndex(dialog.cmb_calculated.findData(calculated))
            for name, value in typed.items():
                getattr(dialog, f"spin_{name}").setValue(value)
            return QDialog.DialogCode.Accepted

        with patch.object(ZProfileScaleDialog, "exec", ok):
            window.btn_set_z_scale.click()
        return shown[0]


class SetScaleTests(ProfileCase):
    """CJ1: Set scale of a Z profile counted its points layer by layer. On an
    energy scan with finer steps at the edge that moved every peak, also when
    OK was pressed with nothing changed."""

    def test_ok_without_a_change_changes_nothing(self) -> None:
        for name, energies in (("uneven", EDGE_SCAN), ("even", np.linspace(700.0, 720.0, 21)), ("down", EDGE_SCAN[::-1])):
            with self.subTest(name):
                z_profile = self._z_profile_of(self._spectrum_stack(np.ones(energies.size), energies, name))
                self._set_scale(z_profile)
                np.testing.assert_array_equal(z_profile._x, energies)
                self.assertIsNone(z_profile.z_display_scale_state())
                self.assertIn("Z scale: source", z_profile.z_scale_note.text())

    def test_an_uneven_scan_is_moved_and_stretched_as_a_whole(self) -> None:
        z_profile = self._z_profile_of(self._spectrum_stack(EDGE_SCAN == 708.0, EDGE_SCAN))
        dialog = self._set_scale(z_profile, start=692.0)  # the energies are 2 eV low
        self.assertAlmostEqual(dialog.spin_end.value(), 732.0)
        np.testing.assert_allclose(z_profile._x, EDGE_SCAN + 2.0)
        self.assertAlmostEqual(z_profile._x[np.argmax(z_profile._y)], 710.0)  # it was at 708.875
        self.window.save_z_profile()
        saved = next(item for item in self.window.experiment.items() if item.profile is not None).profile
        np.testing.assert_allclose(saved.coords[saved.dims[0]], EDGE_SCAN + 2.0)
        self._set_scale(z_profile)  # OK with the scale of its own as it is
        np.testing.assert_allclose(z_profile._x, EDGE_SCAN + 2.0)
        self._set_scale(z_profile, calculated="step", start=0.0, end=80.0)  # 2 for 1 eV
        np.testing.assert_allclose(z_profile._x, 2.0 * (EDGE_SCAN - 690.0), atol=1e-9)

    def test_an_even_scan_is_counted_as_before(self) -> None:
        z_profile = self._z_profile_of(self._spectrum_stack(np.ones(11), 700.0 + 0.1 * np.arange(11)))
        dialog = self._set_scale(z_profile, start=702.0, step=0.3)
        np.testing.assert_allclose(z_profile._x, 702.0 + 0.3 * np.arange(11), rtol=1e-14)
        self.assertNotIn("unevenly", dialog.layout().itemAt(0).widget().text())

    def test_the_t_profile_has_the_same_scale(self) -> None:
        times = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
        item_id = self._stack(np.arange(5.0)[:, None, None, None] * np.ones((5, 2, 8, 9)), "film", t=times)
        display = self.window.stack_display_windows[item_id]
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        self.window.plot_t_profile(source_display=display)
        t_profile = self.window.t_profile_window
        dialog = self._set_scale(t_profile)
        self.assertIn("unevenly", dialog.layout().itemAt(0).widget().text())
        np.testing.assert_array_equal(t_profile._x, times)
        self._set_scale(t_profile, start=100.0)
        np.testing.assert_allclose(t_profile._x, times + 100.0)


class CompareOnASetScaleTests(ProfileCase):
    """CJ3: with a scale set by hand, Compare drew the other stack's curve
    layer by layer: mirrored, when that stack was scanned the other way."""

    ENERGIES = np.arange(700.0, 721.0)

    @staticmethod
    def _spectrum(energies):
        return 100.0 + 900.0 * np.exp(-(((np.asarray(energies) - 708.0) / 2.0) ** 2))

    def _scaled(self):
        """The Z profile of a stack that is 2 eV low, with Set scale put right."""
        z_profile = self._z_profile_of(self._spectrum_stack(self._spectrum(self.ENERGIES), self.ENERGIES))
        self._set_scale(z_profile, start=702.0)
        return z_profile

    def test_the_compared_energies_move_along(self) -> None:
        z_profile = self._scaled()
        for name, energies, unit, factor in (
            ("same", self.ENERGIES, "eV", 1.0),
            ("down", self.ENERGIES[::-1], "eV", 1.0),
            ("later", self.ENERGIES + 5.0, "eV", 1.0),  # as many layers, 705 to 725 eV
            ("finer", np.linspace(690.0, 730.0, 81), "eV", 1.0),  # beyond both ends
            ("edge", EDGE_SCAN, "eV", 1.0),
            ("milli", self.ENERGIES[::-1], "meV", 1000.0),
        ):
            with self.subTest(name):
                other = self._spectrum_stack(self._spectrum(energies), energies * factor, name, units={"z": unit})
                self._compare(z_profile, other)
                self.window.update_z_profile_comparison()
                x, w1, ((_name, w2_x, w2),) = z_profile._operation_profile_data()
                np.testing.assert_allclose(w2_x, energies + 2.0)
                np.testing.assert_allclose(w2, self._spectrum(energies))
                ratio = w1 / aligned_profile_values(x, w2_x, w2)
                shared = (self.ENERGIES >= energies.min()) & (self.ENERGIES <= energies.max())
                np.testing.assert_allclose(ratio[shared], 1.0)

    def test_a_scale_set_or_taken_off_later_moves_it_too(self) -> None:
        z_profile = self._z_profile_of(self._spectrum_stack(EDGE_SCAN == 708.0, EDGE_SCAN))
        self._compare(z_profile, self._spectrum_stack(EDGE_SCAN[::-1] == 708.0, EDGE_SCAN[::-1], "down"))
        self._set_scale(z_profile, start=692.0)
        np.testing.assert_allclose(z_profile._comparison_x, EDGE_SCAN[::-1] + 2.0)
        z_profile.clear_z_display_scale()
        np.testing.assert_array_equal(z_profile._comparison_x, EDGE_SCAN[::-1])

    def test_energies_read_back_a_little_lower_are_one_way_too(self) -> None:
        read_back = self.ENERGIES.copy()
        read_back[4] = 702.998  # 703 eV was measured twice
        z_profile = self._z_profile_of(self._spectrum_stack(self._spectrum(read_back), read_back))
        self._compare(z_profile, self._spectrum_stack(self._spectrum(read_back[::-1]), read_back[::-1], "down"))
        self._set_scale(z_profile, start=702.0)
        np.testing.assert_allclose(z_profile._comparison_x[[0, 5, 20]], [722.0, 717.0, 702.0])

    def test_without_a_unit_in_common_it_stays_layer_by_layer_and_says_so(self) -> None:
        layers = self._spectrum_stack(self._spectrum(self.ENERGIES), np.arange(21.0), "layers", units={"z": "index"})
        z_profile = self._z_profile_of(layers)
        self._set_scale(z_profile, start=700.0)
        self._compare(z_profile, self._spectrum_stack(self._spectrum(self.ENERGIES), self.ENERGIES + 50.0, "energies"))
        np.testing.assert_allclose(z_profile._comparison_x, self.ENERGIES)
        self.assertIn("drawn layer by layer", self.window.statusBar().currentMessage())


class CalibrateOnASetScaleTests(ProfileCase):
    """CJ2: a shift worked out on a scale set by hand was added to the stack's
    own energies: a line at 708 eV in the stack, 710 on the graph and 710.5
    in the table came to 708.5 in the stack and stayed at 710 on the graph."""

    CLEAR_SETTINGS = ("calibrate",)

    def setUp(self) -> None:
        super().setUp()
        self.energies = np.arange(700.0, 721.0)
        spectrum = 100.0 + 900.0 * np.exp(-(((self.energies - 708.0) / 2.0) ** 2))
        self.item_id = self._spectrum_stack(spectrum, self.energies)
        self.z_profile = self._z_profile_of(self.item_id)

    def tearDown(self) -> None:
        for fit in list(self.window.peak_fit_windows):
            fit.close()
        super().tearDown()

    def _open_fit(self):
        self.z_profile.process_actions["peak_fit"].trigger()
        return self.window.peak_fit_windows[-1]

    def _calibrate(self, open_dialog) -> list[CalibrateDialog]:
        """The dialogs that ``open_dialog`` shows; each is accepted with a
        line put 2 eV higher."""
        shown = []

        def accept(dialog):
            shown.append(dialog)
            return QDialog.DialogCode.Accepted

        shift = Calibration(2.0, "Another energy", 710.0, "Peak 1", 708.0, "dataset", True)
        with patch.object(CalibrateDialog, "exec", accept), patch.object(
            CalibrateDialog, "calibration", lambda _dialog: shift
        ):
            open_dialog()
        return shown

    def _stack_energies(self):
        return np.asarray(self.window.experiment.get(self.item_id).stack.z_coords)

    def test_a_z_profile_says_what_to_do_first(self) -> None:
        self._set_scale(self.z_profile, start=702.0)
        action = self.z_profile.process_actions["calibrate"]
        self.z_profile.process_menu.aboutToShow.emit()
        self.assertTrue(action.isEnabled())
        with patch.object(QMessageBox, "information") as said:
            self.assertEqual(self._calibrate(action.trigger), [])
        for words in ("Set scale > Use source scale", "Edit > Scaling, Angles to k > Change Scaling…"):
            self.assertIn(words, said.call_args.args[2])
        np.testing.assert_array_equal(self._stack_energies(), self.energies)
        self.assertNotIn(CALIBRATION_METADATA_KEY, self.window.experiment.get(self.item_id).stack.data_array.attrs)

        self.z_profile.clear_z_display_scale()  # Use source scale
        self.assertEqual(len(self._calibrate(action.trigger)), 1)
        np.testing.assert_allclose(self._stack_energies(), self.energies + 2.0)
        np.testing.assert_allclose(self.z_profile._x, self.energies + 2.0)

    def test_a_fit_on_that_scale_does_not_move_the_stack_nor_with_it(self) -> None:
        measured = self._open_fit()
        self._set_scale(self.z_profile, start=702.0)
        typed = self._open_fit()
        self.z_profile.clear_z_display_scale()  # the fit stays on the energies it was opened with
        with patch.object(CalibrateDialog, "exec", return_value=QDialog.DialogCode.Rejected) as opened, patch(
            "pyathina.app_peak_fit.CalibrateDialog", side_effect=CalibrateDialog
        ) as made:
            self.window.open_calibration(typed)
        self.assertTrue(opened.called)
        self.assertIsNone(made.call_args.kwargs["dataset_name"])  # Every spectrum of its dataset is off
        self.assertIn("Set scale > Use source scale", made.call_args.kwargs["dataset_note"])
        self._calibrate(lambda: self.window.open_calibration(measured))
        np.testing.assert_allclose(self._stack_energies(), self.energies + 2.0)
        self.assertEqual((measured.energy_shift(), typed.energy_shift()), (2.0, 0.0))
        np.testing.assert_allclose(typed._x, self.energies + 2.0)

    def test_a_t_profile_over_energies_does_not_move_the_layers(self) -> None:
        # CJ16: 21 chunks, one for each energy, of 3 layers in time: the
        # shift of the energies was added to the times.
        data = np.ones((21, 3, 8, 9))
        item_id = self._stack(data, "film", t=self.energies, z=(0.0, 1.0, 2.0), units={"t": "eV", "z": "s"})
        display = self.window.stack_display_windows[item_id]
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        self.window.plot_t_profile(source_display=display)
        t_profile = self.window.t_profile_window
        t_profile.process_menu.aboutToShow.emit()
        action = t_profile.process_actions["calibrate"]
        self.assertTrue(action.isVisible())
        self.assertFalse(action.isEnabled())
        self.assertIn("Edit > Scaling, Angles to k > Change Scaling…", action.toolTip())
        t_profile.process_actions["peak_fit"].trigger()
        fit = self.window.peak_fit_windows[-1]
        self._calibrate(lambda: self.window.open_calibration(fit))
        full = self.window.experiment.get(item_id).full_stack.data_array
        np.testing.assert_array_equal(full.coords["z"], (0.0, 1.0, 2.0))
        np.testing.assert_array_equal(full.coords["t"], self.energies)
        self.assertEqual(fit.energy_shift(), 2.0)  # the spectrum of the window alone


class ReferenceEnergiesTests(ProfileCase):
    """CJ6: Normalise by line, and Calculate OD with an I₀ stack, divided
    layer by layer by a reference recorded at other energies, without a word;
    the I₀ spectrum of Calculate OD was refused."""

    ENERGIES = np.array([700.0, 701.0, 702.0, 703.0])
    I0 = np.array([1000.0, 800.0, 500.0, 400.0])
    PASSES = np.array([0.5, 0.25, 0.1, 0.5])  # the share that passes the sample

    def setUp(self) -> None:
        super().setUp()
        self.item_id = self._spectrum_stack(self.I0 * self.PASSES, self.ENERGIES, "sample")

    def _curve(self, values, energies, unit: str) -> str:
        curve = xr.DataArray(
            np.asarray(values), dims="x", coords={"x": ("x", np.asarray(energies, dtype=float), {"units": unit})}
        )
        return self.window.experiment.add_profile(curve, name="curve", kind="spectrum").item_id

    def _made(self, make) -> tuple[list, list[str]]:
        """The first pixel's spectrum in each dataset that ``make`` saves of
        the sample, and what the message boxes say."""
        before = {item.item_id for item in self.window.experiment.items()}
        self.window._set_active_window(self.item_id, self.window.stack_display_windows[self.item_id])
        with patch.object(QMessageBox, "warning") as warning:
            make()
        made = [item for item in self.window.experiment.items() if item.item_id not in before]
        return [item.stack.data[:, 0, 0] for item in made], [call.args[2] for call in warning.call_args_list]

    def _by_line(self, reference: str):
        self.window._refresh_browser()
        self.window.workspace.select_datasets([reference])
        return self._made(self.window.normalize_active_stack_by_line)

    def _density(self, reference: str):
        panel = self.window.processing
        panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("dataset"))
        panel._fill_stxm_datasets()
        panel.cmb_stxm_i0_dataset.setCurrentIndex(panel.cmb_stxm_i0_dataset.findData(reference))
        return self._made(self.window.stxm_optical_density)

    def test_other_energies_are_refused_in_words(self) -> None:
        other = np.array([700.0, 700.5, 701.0, 701.5])  # as many
        curve = self._curve([1000.0, 900.0, 800.0, 650.0], other, "eV")
        stack = self._spectrum_stack([1000.0, 900.0, 800.0, 650.0], other, "i0")
        column = self._stack(np.ones((4, 1, 1)), "column", z=other)
        for divide, reference, called in (
            (self._by_line, curve, "reference"), (self._by_line, column, "reference"),
            (self._density, stack, "I₀ stack"), (self._density, column, "I₀ stack"), (self._density, curve, "I₀ spectrum"),
        ):
            with self.subTest(divide.__name__, called=called):
                made, said = divide(reference)
                self.assertEqual((made, len(said)), ([], 1))
                self.assertIn(
                    f"The {called} runs from 700 to 701.5 eV, the stack from 700 to 703 eV "
                    "(layer 3: 701.5 eV and 703 eV)", said[0],
                )

    def test_the_same_energies_are_paired_whatever_their_order_and_unit(self) -> None:
        for energies, values, unit, scale in (
            (self.ENERGIES, self.I0, "eV", 1.0), (self.ENERGIES[::-1], self.I0[::-1], "eV", 1.0),
            (self.ENERGIES[::-1], self.I0[::-1], "keV", 0.001),
        ):
            curve = self._curve(values, scale * energies, unit)
            stack = self._spectrum_stack(values, scale * energies, "i0", units={"z": unit})
            with self.subTest(unit=unit, first=energies[0]):
                np.testing.assert_allclose(self._by_line(curve)[0], [self.PASSES])
                np.testing.assert_allclose(self._density(stack)[0], [-np.log(self.PASSES)], rtol=1e-6)

    def test_a_series_over_time_goes_by_number(self) -> None:
        # The beam current read in a series that began later, as in athina 1.50.
        self.item_id = self._stack(
            (self.I0 * self.PASSES)[:, None, None] * np.ones((4, 5, 6)), "sample over time",
            z=np.array([0.0, 60.0, 120.0, 180.0]), units={"z": "s"},
        )
        later = np.array([500.0, 560.0, 620.0, 680.0])
        curve = self._curve(self.I0, later, "s")
        stack = self._stack(self.I0[:, None, None] * np.ones((4, 5, 6)), "i0 over time", z=later, units={"z": "s"})
        np.testing.assert_allclose(self._by_line(curve)[0], [self.PASSES])
        np.testing.assert_allclose(self._density(stack)[0], [-np.log(self.PASSES)], rtol=1e-6)

    def test_a_scan_of_a_field_the_other_way_is_turned_round(self) -> None:
        # As in athina 1.50; by number, each layer was divided by the value at
        # the opposite field.
        field = np.array([-30.0, -10.0, 10.0, 30.0])
        self.item_id = self._stack(
            (self.I0 * self.PASSES)[:, None, None] * np.ones((4, 5, 6)), "sample over field",
            z=field, units={"z": "mT"},
        )
        curve = self._curve(self.I0[::-1], field[::-1], "mT")
        stack = self._stack(
            self.I0[::-1, None, None] * np.ones((4, 5, 6)), "i0 over field", z=field[::-1], units={"z": "mT"}
        )
        np.testing.assert_allclose(self._by_line(curve)[0], [self.PASSES])
        np.testing.assert_allclose(self._density(stack)[0], [-np.log(self.PASSES)], rtol=1e-6)

    def test_an_energy_measured_twice_is_paired_too(self) -> None:
        # The border of two regions; the I₀ went the other way. The two layers
        # at 701 eV keep their order, as those of two stacks do (plus and minus).
        energies = np.array([700.0, 701.0, 701.0, 703.0])
        self.item_id = self._spectrum_stack(self.I0 * self.PASSES, energies, "regions")
        i0 = self._spectrum_stack(self.I0[[3, 1, 2, 0]], energies[::-1], "i0")
        np.testing.assert_allclose(self._density(i0)[0], [-np.log(self.PASSES)], rtol=1e-6)

    def test_a_line_without_energies_goes_by_number(self) -> None:
        for numbers, unit in ((np.arange(4.0), ""), (np.arange(4.0), "index"), (np.arange(3.0, -1.0, -1.0), "µm")):
            with self.subTest(unit=unit):
                np.testing.assert_allclose(self._by_line(self._curve(self.I0, numbers, unit))[0], [self.PASSES])


class CompareTakesTheSameEnergyTests(ProfileCase):
    """CJ7: Compare of a line or XPS profile took the layer of the same
    number: at 706 eV, of a stack scanned from 720 to 700 eV, that at 714."""

    COLUMNS = np.arange(14.0)

    def _scan(self, energies, name: str, unit: str = "eV", scale: float = 1.0) -> str:
        """(E − 690) (1 + column) at each energy."""
        energies = np.asarray(energies, dtype=float)
        data = (energies - 690.0)[:, None, None] * (1.0 + self.COLUMNS) * np.ones((1, 12, 1))
        return self._stack(data, name, z=scale * energies, units={"z": unit})

    def _line_at(self, item_id: str, layer: int):
        display = self.window.stack_display_windows[item_id]
        display.set_frame(layer)
        self._draw_line(display, (2.0, 5.0), (9.0, 5.0))
        self.window._set_active_window(item_id, display)
        self.window.plot_line_profile(source_display=display)
        return self.window.line_profile_window

    def test_the_layer_of_that_energy_is_taken_and_named(self) -> None:
        up = self._scan([700, 701, 703], "up")
        partners = {
            "down": self._scan([703, 701, 700], "down"),
            "keV": self._scan([703, 701, 700], "keV", "keV", 0.001),
            "short": self._scan([700, 701], "short"),
            "single": self._scan([708], "single"),
            "numbers": self._scan([703, 701, 700], "numbers", "index"),
        }
        line = self._line_at(up, 0)
        for name, energy, label in (
            ("down", 700.0, "down signal, layer 2 (700 eV)"),
            ("keV", 700.0, "keV signal, layer 2 (0.7 keV)"),
            ("short", 700.0, "short signal"),
            ("single", 708.0, "single signal"),
            ("numbers", 703.0, "numbers signal"),  # without energies: by number
        ):
            with self.subTest(name):
                self._compare(line, partners[name])
                self.window.update_line_profile_comparison()
                np.testing.assert_allclose(line._comparison_y, (energy - 690.0) * (1.0 + self.COLUMNS[2:10]))
                self.assertEqual(line._comparison_label, label)
        # The next layers: 701 eV is layer 1 in both, and 703 is not in "short".
        for layer, name, energy, label in (
            (1, "down", 701.0, "down signal"),
            (2, "down", 703.0, "down signal, layer 0 (703 eV)"),
            (2, "short", 701.0, "short signal, layer 1 (701 eV)"),
        ):
            with self.subTest(name, layer=layer):
                self._compare(line, partners[name])
                self._line_at(up, layer)
                np.testing.assert_allclose(line._comparison_y, (energy - 690.0) * (1.0 + self.COLUMNS[2:10]))
                self.assertEqual(line._comparison_label, label)

    def test_an_energy_measured_twice(self) -> None:
        up, down = self._scan([700, 701, 701, 703], "up"), self._scan([703, 701, 701, 700], "down")
        line = self._line_at(up, 3)
        self._compare(line, down)
        self.window.update_line_profile_comparison()
        np.testing.assert_allclose(line._comparison_y, 13.0 * (1.0 + self.COLUMNS[2:10]))
        self.assertEqual(line._comparison_label, "down signal, layer 0 (703 eV)")

    def test_of_an_xps_profile_too(self) -> None:
        up, down = self._scan([700, 701, 703], "up"), self._scan([703, 701, 700], "down")
        display = self.window.stack_display_windows[up]
        display.set_frame(2)
        xps = self._xps_profile(up, display)
        self._compare(xps, down)
        np.testing.assert_allclose(xps._comparison_y, 13.0 * (1.0 + self.COLUMNS[:11]))
        np.testing.assert_allclose(xps._comparison_y, xps._y)
        self.assertEqual(xps._comparison_label, "down signal, layer 0 (703 eV)")


class CompareTakesTheSamePartTests(ProfileCase):
    """CJ8: Compare drew the part of complex values that the other dataset's
    own window shows, its magnitude when it has none: |z| over a phase."""

    def setUp(self) -> None:
        super().setUp()
        self.x = np.arange(20.0)
        self.a = self._object("objA", 2.0, 0.02)
        self.display = self.window.stack_display_windows[self.a]
        self.display.set_complex_view("phase")
        self.b = self._object("objB", 5.0, 0.03)
        self.window.stack_display_windows[self.b].close()  # not shown

    def _object(self, name: str, height: float, slope: float) -> str:
        """``height`` exp(i ``slope`` x)."""
        return self._stack(height * np.exp(1j * slope * self.x) * np.ones((1, 12, 1)), name)

    def _line(self):
        self._draw_line(self.display, (5.0, 5.0), (15.0, 5.0))
        self.window._set_active_window(self.a, self.display)
        self.window.plot_line_profile(source_display=self.display)
        return self.window.line_profile_window

    def test_the_part_of_the_profile_itself(self) -> None:
        line = self._line()
        self._compare(line, self.b)
        x = self.x[5:16]
        np.testing.assert_allclose(line._y, 0.02 * x, atol=1e-6)
        np.testing.assert_allclose(line._comparison_y, 0.03 * x, atol=1e-6)
        self.assertEqual(line._comparison_label, "objB_phase signal")
        self.display.set_phase_degrees(True)
        self.assertTrue(self._wait_until(lambda: line._comparison_y[-1] > 1.0))
        np.testing.assert_allclose(line._comparison_y, np.degrees(0.03 * x), atol=1e-4)
        self.display.set_complex_view("magnitude")
        self.assertTrue(self._wait_until(lambda: abs(line._y[-1] - 2.0) < 1e-5))
        np.testing.assert_allclose(line._comparison_y, 5.0, rtol=1e-6)

    def test_in_the_other_profile_windows(self) -> None:
        z_profile = self._z_profile(self.a, self.display, (14.6, 4.6, 0.8, 0.8))  # the pixel (15, 5)
        xps = self._xps_profile(self.a, self.display)
        for window, name in ((z_profile, "objB_phase Comparison mean"), (xps, "objB_phase signal")):
            self._compare(window, self.b)
            self.assertEqual(window._comparison_label, name)
        np.testing.assert_allclose(z_profile._comparison_y, 0.45, rtol=1e-6)
        np.testing.assert_allclose(xps._comparison_y, 0.03 * self.x[:11], atol=1e-6)

    def test_beside_a_real_image_the_part_its_window_shows(self) -> None:
        self.a = self._stack(np.ones((1, 12, 20)), "real")
        self.display = self.window.stack_display_windows[self.a]
        line = self._line()
        self._compare(line, self.b)
        np.testing.assert_allclose(line._comparison_y, 5.0, rtol=1e-6)
        self.window.display_experiment_item(self.b)
        self.window.stack_display_windows[self.b].set_complex_view("phase")
        self.window.update_line_profile_comparison()
        np.testing.assert_allclose(line._comparison_y, 0.03 * self.x[5:16], atol=1e-6)


class XPSScaleOfTheMetadataTests(ProfileCase):
    """CJ9: the XPS profile window took the start voltage and photon energy
    that the image records, but its own defaults for the energy per pixel and
    the work function; the profile from its saved settings took all four."""

    def _open(self, layers: int, **recorded):
        """The window of an image of 1 eV per column beside its middle, 5,
        with these numbers in its metadata."""
        item_id = self._stack(np.ones((layers, 12, 14)), "disp", units={"z": "index"}, attrs={
            "Start Voltage": 100.0, "Photon Energy": 200.0, **recorded,
        })
        display = self.window.stack_display_windows[item_id]
        self._draw_line(display, (0.0, 5.0), (10.0, 5.0))
        self.window._set_active_window(item_id, display)
        self.window.launch_xps_profile()
        window = self.window.xps_profile_windows[item_id]
        display.viewer.show_xps_scale_markers((0.0, 5.0), (10.0, 5.0))
        window.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(window)
        return item_id, display, window

    @staticmethod
    def _numbers(window) -> tuple[float, ...]:
        return tuple(spin.value() for spin in (window.spin_stv, window.spin_epp, window.spin_hv, window.spin_wf))

    def test_one_image_has_one_energy_axis(self) -> None:
        item_id, _display, window = self._open(1, **{"EPP": 0.01, "Work Function": {"value": 4.8, "units": "eV"}})
        self.assertEqual(self._numbers(window), (100.0, 0.01, 200.0, 4.8))
        window.cmb_energy_mode.setCurrentIndex(window.cmb_energy_mode.findData("BE"))
        # 200 − 4.8 − (100 + 0.01 (column − 5)), from high to low.
        energies = 95.2 - 0.01 * (np.arange(11.0) - 5.0)
        np.testing.assert_allclose(np.sort(window._x), np.sort(energies))
        self.window.save_xps_profile_parameters()
        [saved] = self.window.xps_profiles_from_saved_settings([item_id])
        profile = self.window.experiment.get(saved).profile
        np.testing.assert_allclose(np.sort(profile.coords[profile.dims[0]]), np.sort(energies))

    def test_the_energy_per_pixel_of_its_direction(self) -> None:
        # An image binned 2 × 3 (x, y) with 0.01 eV per pixel records each
        # direction apart; its window opened with the default.
        _item_id, _display, window = self._open(1, **{"EPP x": 0.02, "EPP y": 0.03})
        self.assertEqual(self._numbers(window)[1], 0.02)  # the markers lie along x

    def test_they_follow_the_layer_until_one_is_typed(self) -> None:
        _item_id, display, window = self._open(2, EPP=[0.01, 0.02], Wf=[4.8, 4.9])
        self.assertEqual(self._numbers(window), (100.0, 0.01, 200.0, 4.8))
        display.set_frame(1)
        self.assertTrue(self._wait_until(lambda: window.spin_epp.value() == 0.02))
        self.assertEqual(window.spin_wf.value(), 4.9)
        window.spin_epp.setValue(0.015)
        display.set_frame(0)
        self.assertTrue(self._wait_until(lambda: window.spin_wf.value() == 4.8))
        self.assertEqual(window.spin_epp.value(), 0.015)
        self.assertEqual(window.xps_scale().energy_per_pixel, 0.015)

    def test_without_them_or_with_an_impossible_one_the_defaults_stay(self) -> None:
        for recorded in ({}, {"EPP": 0.0}):
            with self.subTest(recorded):
                _item_id, _display, window = self._open(1, **recorded)
                self.assertEqual(
                    self._numbers(window), (100.0, DEFAULT_XPS_ENERGY_PER_PIXEL, 200.0, DEFAULT_XPS_WORK_FUNCTION)
                )


class EnergiesWithoutANameTests(unittest.TestCase):
    """CJ10: on an axis called just "Energy (eV)" Background… always took
    kinetic energies, and integrated the Tougaard background of a spectrum
    over binding energies from the wrong side. Peak fitting opens on binding
    energies, as its Axis box says, and says after a fit when they look like
    kinetic ones."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def _losses(x, line, towards: int) -> np.ndarray:
        """What Tougaard's universal cross section, B T / (C + T²)², with
        B = 8598 and C = 1643 eV², makes of a line's electrons after a loss
        T, on the side ``towards`` which they are found."""
        loss = towards * (x[:, None] - x[None, :])
        kept = np.where(loss > 0.0, 8598.0 * loss / (1643.0 + loss**2) ** 2, 0.0)
        return kept @ line * (x[1] - x[0])

    def test_background_integrates_from_the_right_side(self) -> None:
        x = np.arange(80.0, 110.0, 0.1)
        line = 1000.0 * np.exp(-4.0 * np.log(2.0) * ((x - 92.0) / 1.2) ** 2)
        area = np.sum(line) * 0.1
        for kind, towards in (("binding", 1), ("kinetic", -1)):
            with self.subTest(kind):
                y = 200.0 + self._losses(x, line, towards) + line
                background = XPSBackgroundSubtractionWindow(x, y, source_name="s", x_label="Energy (eV)")
                self.addCleanup(dispose, background)
                background.cmb_method.setCurrentIndex(background.cmb_method.findData("tougaard"))
                background._finish_refresh()
                self.assertAlmostEqual(np.sum(background._corrected) * 0.1, area, delta=0.05 * area)
                fit = PeakFitWindow(x, y, source_name="s", x_label="Energy (eV)")
                self.addCleanup(dispose, fit)
                self.assertEqual((fit.axis_mode(), fit.cmb_axis.currentData()), ("binding", "binding"))
                fit.set_background("tougaard_data")
                fit.add_component("gaussian")
                fit.run_fit()
                self.assertEqual("choose Kinetic energy or XAS" in fit.lbl_stats.text(), kind == "kinetic")
                fit.set_axis_mode(kind)
                np.testing.assert_allclose(data_background(fit.model, x, y), background._background, rtol=1e-6)
                fit.run_fit()
                self.assertNotIn("under Axis", fit.lbl_stats.text())

    def test_the_end_with_the_higher_background_has_the_high_binding_energies(self) -> None:
        x = np.linspace(280.0, 290.0, 101)
        line = 100.0 * np.exp(-((x - 285.0) ** 2))
        edge = 1.0 / (1.0 + np.exp(-(x - 285.0)))
        for what, y, kinetic in (
            ("the high end", 20.0 + line + 10.0 * edge, False),
            ("the low end", 20.0 + line + 10.0 * (1.0 - edge), True),
            ("the low end, a little", 20.0 + line + 0.5 * (1.0 - edge), True),
            ("nothing", np.ones(101), True),  # as before
            ("no values", np.full(101, np.nan), True),
        ):
            with self.subTest(what):
                self.assertEqual(kinetic_by_background("Energy (eV)", x, y), kinetic)
                self.assertEqual(kinetic_by_background("Energy (eV)", x[::-1], y[::-1]), kinetic)
                for name in ("energy (keV)", "z (index)", "x", ""):
                    self.assertEqual(kinetic_by_background(name, x, y), kinetic)
                # The name goes first; an axis of another quantity is as before.
                self.assertFalse(kinetic_by_background("Binding energy (eV)", x, y))
                for name in ("Kinetic energy (eV)", "Photon energy (eV)", "distance (µm)"):
                    self.assertTrue(kinetic_by_background(name, x, y))


class ParticleThresholdTests(unittest.TestCase):
    """CJ13: on whole numbers a manual threshold set to a grey level of the
    image left that level out in Particle analysis alone."""

    @staticmethod
    def _found(image, **settings):
        image = np.asarray(image)
        return analyze_particles(
            image, x_coords=np.arange(image.shape[1]), y_coords=np.arange(image.shape[0]),
            **{"gaussian_sigma": 0.0, "min_area": 1, "exclude_border": False, "watershed_enabled": False, **settings},
        )

    def test_the_level_typed_counts_as_in_threshold_and_segment(self) -> None:
        image = np.zeros((12, 12), dtype=np.uint16)
        image[2:5, 2:5], image[7:11, 6:10] = 9, 12  # 9 pixels of 9, 16 of 12
        stack = ImageStack(image[None], name="counts")
        for level, polarity, pixels in (
            (9, "bright", 25), (9.5, "bright", 16), (12, "bright", 16), (13, "bright", 0),
            (9, "dark", 128), (8.5, "dark", 119), (0, "dark", 119),
        ):
            with self.subTest(level=level, polarity=polarity):
                found = self._found(image, threshold_method="manual", manual_threshold=level, polarity=polarity,
                                    fill_holes=False)
                self.assertEqual(np.count_nonzero(found.labels), pixels)
                segmented = segment_domains(stack, method="manual", mode=polarity, manual_threshold=level,
                                            min_size=1, fill_holes=False)
                self.assertEqual(np.count_nonzero(segmented.data), pixels)

    def test_a_flat_image_holds_no_particle(self) -> None:
        flat = np.full((40, 40), 7.0)
        spot = flat.copy()
        spot[18:22, 18:22] = 8.0
        for method in ("otsu", "yen", "triangle", "li"):
            for polarity in ("bright", "dark"):
                with self.subTest(method=method, polarity=polarity):
                    self.assertEqual(self._found(flat, threshold_method=method, polarity=polarity).measurements, [])
            with self.subTest(method=method):
                self.assertEqual([row["area_px"] for row in self._found(spot, threshold_method=method).measurements], [16])

    def test_a_corner_joins_two_particles_and_parts_two_domains(self) -> None:
        image = np.zeros((12, 12))
        image[2:5, 2:5] = image[5:8, 5:8] = 9.0
        self.assertEqual(len(self._found(image, threshold_method="manual", manual_threshold=9.0).measurements), 1)
        stack = ImageStack(image[None], name="squares")
        domains = segment_domains(stack, method="manual", mode="connected", manual_threshold=9.0, min_size=1)
        self.assertEqual(domains.data.max(), 2)


class SumOfChunksTests(unittest.TestCase):
    """CJ15: where one of five chunks of 100 counts was empty Sum chunks gave
    400 beside 500, without a word."""

    def test_there_is_no_sum_where_a_chunk_has_no_value(self) -> None:
        data = np.full((5, 2, 3, 4), 100.0, dtype=np.float32)
        data[2, 1, 0, 0] = np.nan
        for values, factor in ((data, 1.0), (data * (1.0 + 2.0j), 1.0 + 2.0j)):
            stack = ImageStack.from_xarray(xr.DataArray(values, dims=("t", "z", "y", "x")), name="film")
            total, mean = (reduce_chunks(stack, how).data for how in ("sum", "mean"))
            empty = np.zeros((2, 3, 4), dtype=bool)
            empty[1, 0, 0] = True
            np.testing.assert_array_equal(np.isnan(total), empty)
            np.testing.assert_allclose(total[~empty], 500.0 * factor)
            np.testing.assert_allclose(mean, np.full((2, 3, 4), 100.0 * factor), rtol=1e-6)  # of the other four
            # Of the chunks that have one there is a sum.
            np.testing.assert_allclose(reduce_chunks(stack, "sum", [0, 1, 4]).data, 300.0 * factor)


class SameDataStoredAnotherWayTests(ProfileCase):
    """Compare a stack with itself, its rows, columns or layers stored the
    other way round, or its axes in another unit: w1 / w2 is 1 at every point,
    whatever is set in the window."""

    def setUp(self) -> None:
        super().setUp()
        z, y, x = np.array([700.0, 700.5, 702.0, 705.0, 706.0, 709.0]), 5.0 + 0.05 * np.arange(30), 10.0 + 0.05 * np.arange(40)
        data = 1000.0 + 200.0 * np.sin(3.0 * x) + 150.0 * np.cos(2.0 * y)[:, None] + (
            60.0 * (z - 700.0)[:, None, None] * np.exp(-((x - 11.0) ** 2))
        )
        self.item_id = self._stack(data, "main", z=z, y=y, x=x)
        self.display = self.window.stack_display_windows[self.item_id]
        self.display.set_frame(4)
        self.window._set_active_window(self.item_id, self.display)
        nm = {"x": "nm", "y": "nm"}
        self.copies = [
            self._stack(values, name, show=False, **axes)
            for name, values, axes in (
                ("same", data, {"z": z, "y": y, "x": x}),
                ("rows down", data[:, ::-1], {"z": z, "y": y[::-1], "x": x}),
                ("columns down", data[:, :, ::-1], {"z": z, "y": y, "x": x[::-1]}),
                ("layers down", data[::-1], {"z": z[::-1], "y": y, "x": x}),
                ("nm", data, {"z": z, "y": 1000.0 * y, "x": 1000.0 * x, "units": nm}),
                ("meV", data, {"z": 1000.0 * z, "y": y, "x": x, "units": {"z": "meV"}}),
            )
        ]

    def _check(self, window, setting: str) -> None:
        for copy_id in self.copies:
            with self.subTest(setting, copy=self.window.experiment.get(copy_id).name):
                self._compare(window, copy_id)
                window.comparison_requested.emit()
                x, w1, ((_name, w2_x, w2),) = window._operation_profile_data()
                np.testing.assert_allclose(w1 / aligned_profile_values(x, w2_x, w2), 1.0, rtol=1e-6)

    def test_of_an_area(self) -> None:
        statistic = self.window.processing.cmb_zprofile_stat
        for shape, bounds in (("rectangle", (10.42, 5.33, 0.71, 0.52)), ("ellipse", (10.4, 5.3, 0.9, 0.6))):
            self.display.viewer.set_selection_geometry({"type": shape, "bounds": bounds})
            for mode in ("mean", "sum"):
                statistic.setCurrentIndex(statistic.findData(mode))
                self.window.plot_z_profile(source_display=self.display)
                self._check(self.window.z_profile_window, f"{shape}, {mode}")
        self._set_scale(self.window.z_profile_window, start=702.0)
        self._check(self.window.z_profile_window, "a scale set by hand")

    def test_of_a_line(self) -> None:
        self._draw_line(self.display, (10.2, 5.2), (11.6, 6.1))
        for width in (1, 4):
            self.window.line_profile_width = width
            self.window.plot_line_profile(source_display=self.display)
            line = self.window.line_profile_window
            self._check(line, f"width {width}")
        line.btn_reverse_line.click()
        self._check(line, "reversed")
        line._apply_distance_scale(float(line._x[-1]), 7.0, "nm", source="line")
        self.assertTrue(line.is_calibrated())
        self._check(line, "a length scale set by hand")

    def test_of_an_xps_profile(self) -> None:
        self._draw_line(self.display, (10.2, 5.5), (11.6, 5.5))
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_windows[self.item_id]
        for spin, value in ((xps.spin_epp, 0.01), (xps.spin_stv, 100.0), (xps.spin_hv, 200.0)):
            spin.setValue(value)
        self.display.viewer.show_xps_scale_markers((10.0, 5.5), (11.9, 5.5))
        xps.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(xps)
        for mode in ("KE", "BE"):
            xps.cmb_energy_mode.setCurrentIndex(xps.cmb_energy_mode.findData(mode))
            self._check(xps, mode)


class ProfilesOfAnglesTests(ProfileCase):
    """An axis that turns by 2° a pixel through 90°: Formula and Smooth took
    0° for the middle of 89° and -89° (2026-12-26)."""

    FITTED = [{"operation": "xmld_map_fit", "fit_id": "f", "output_quantity": "XMLD phase"}]

    @staticmethod
    def _axis(x):
        return (70.0 + 2.0 * np.asarray(x) + 90.0) % 180.0 - 90.0

    def _off(self, x, y):
        return (y - self._axis(np.asarray(x) + 2.0) + 90.0) % 180.0 - 90.0

    def _map(self, name: str, step: float) -> str:
        x = np.arange(0.0, 20.0, step)
        attrs = {"units": "deg", IMAGE_OPERATIONS_METADATA_KEY: self.FITTED}
        return self._stack(self._axis(x) * np.ones((1, 12, 1)), name, x=x, attrs=attrs)

    def _line(self, item_id: str):
        display = self.window.stack_display_windows[item_id]
        self._draw_line(display, (2.0, 5.0), (17.0, 5.0))
        self.window._set_active_window(item_id, display)
        self.window.plot_line_profile(source_display=display)
        return self.window.line_profile_window

    def _saved_by(self, action) -> list:
        before = {item.item_id for item in self.window.experiment.items()}
        action()
        return [item for item in self.window.experiment.items() if item.item_id not in before]

    def _formula(self, bar, text: str):
        with patch.object(FormulaDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            (made,) = self._saved_by(lambda: bar._show_formula_dialog(expression=text, name="other"))
        return made

    def _smoothed(self, bar):
        (made,) = self._saved_by(lambda: bar.apply_smoothing({"algorithm": "box", "window": 3}))
        return made

    def _is_the_axis(self, item) -> None:
        x = item.profile.coords[item.profile.dims[0]].values
        np.testing.assert_allclose(self._off(x, item.profile.values)[1:-1], 0.0, atol=1.1)

    def _panel_bar(self, window):
        """The 1D operations panel's, on this window's curve (what it saves
        opens, and is its target then)."""
        self.window._set_1d_operations_target(window)
        return self.window.one_d_operations.operations_bar

    def test_live_added_and_saved(self) -> None:
        other = self._map("B", 0.7)
        line = self._line(self._map("A", 1.0))
        self._is_the_axis(self._smoothed(line.operations_bar))
        self._is_the_axis(self._smoothed(self._panel_bar(line)))
        self._compare(line, other)
        self._is_the_axis(self._formula(line.operations_bar, "w2"))
        self._is_the_axis(self._formula(self._panel_bar(line), "w2"))
        line.chk_compare_profile.setChecked(False)
        (first,) = self._saved_by(self.window.save_line_profile)
        (second,) = self._saved_by(lambda: (self._line(other), self.window.save_line_profile()))
        self.window.display_experiment_item(first.item_id)
        saved = self.window.saved_profile_windows[first.item_id]
        self.window.append_profiles_to_graph([second.item_id], saved)
        self._is_the_axis(self._formula(self._panel_bar(saved), "w2"))
        smooth = self._smoothed(self._panel_bar(saved))
        self._is_the_axis(smooth)
        # What was smoothed so still holds angles; a cosine of them does not.
        cosine = self._formula(self._panel_bar(saved), "cos(w1 * pi / 90)")
        self.assertEqual(self.window._profile_angle_period(smooth), 180.0)
        self.assertIsNone(self.window._profile_angle_period(cosine))
        # On every spectrum of a set.
        members = (first.item_id, second.item_id)
        lines = SpectrumSet("folder:f", "lines", members, ("first", "second"), "folder", "f")
        made = self.window.apply_operation_to_set(
            lines, {"kind": "smoothing", "parameters": {"algorithm": "box", "window": 3}, "energies": False}
        )
        self.assertEqual(len(made), 2)
        for item in made:
            self._is_the_axis(item)

    def test_a_cosine_made_in_the_console_is_no_angle(self) -> None:
        """A line of the console made the cosine of a saved profile of a phase:
        its values stay within one turn, and Smooth took circular means of them
        (0.49 for the mean of 1.00, 1.00 and -0.85)."""
        x = np.arange(0.0, 20.0)
        phase = np.where(x < 9.0, 0.0, 2.5) + 0.01 * x
        self._line(self._stack(phase * np.ones((1, 12, 1)), "A", x=x, attrs={"units": "rad"}))
        (first,) = self._saved_by(self.window.save_line_profile)
        (second,) = self._saved_by(self.window.save_line_profile)
        self.assertEqual(self.window._profile_angle_period(first), 2.0 * np.pi)
        console = self.window._console_window().console
        self.window.display_experiment_item(first.item_id)  # this window is open when the line is run
        for item in (first, second):
            console.run_igor_line(f"{item.name} = cos({item.name})")
            cosine = np.asarray(self.window.experiment.get(item.item_id).profile.values, dtype=np.float64)
            self.assertLess(cosine.min(), -0.8)
            self.assertIsNone(self.window._profile_angle_period(self.window.experiment.get(item.item_id)))
            self.window.display_experiment_item(item.item_id)
            saved = self.window.saved_profile_windows[item.item_id]
            np.testing.assert_allclose(saved._y, cosine)
            smooth = self._smoothed(self._panel_bar(saved))
            np.testing.assert_allclose(smooth.profile.values[1:-1], np.convolve(cosine, np.ones(3) / 3.0, mode="valid"))
            self.assertIsNone(self.window._profile_angle_period(smooth))

    def test_a_phase_of_complex_images(self) -> None:
        def phase(x):
            return (2.6 + 0.12 * np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi

        ids = []
        for name, step in (("A", 1.0), ("B", 0.7)):
            x = np.arange(0.0, 16.0, step)
            ids.append(self._stack(np.exp(1j * phase(x)) * np.ones((1, 12, 1)), name, x=x))
        display = self.window.stack_display_windows[ids[0]]
        display.set_complex_view("phase")
        self._draw_line(display, (1.5, 5.0), (13.0, 5.0))
        self.window._set_active_window(ids[0], display)
        self.window.plot_line_profile(source_display=display)
        line = self.window.line_profile_window
        self._compare(line, ids[1])
        for item in (self._formula(line.operations_bar, "w2"), self._smoothed(line.operations_bar)):
            x = item.profile.coords[item.profile.dims[0]].values + 1.5
            off = (item.profile.values - phase(x) + np.pi) % (2.0 * np.pi) - np.pi
            np.testing.assert_allclose(off[1:-1], 0.0, atol=0.13)


if __name__ == "__main__":
    unittest.main()
