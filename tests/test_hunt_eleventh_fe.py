"""Band maps from the file to the figure (the eleventh hunt, FE): a parabola,
a Dirac cone and a flat band of known mass, velocity and energies, through
the main window."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QDialog
from scipy.special import erfc

from pyathina.calibrate_dialog import CalibrateDialog
from pyathina.formatting import unit_inverted
from pyathina.image_operations import frequency_units
from pyathina.k_conversion_dialog import KConversionDialog, named_energy_kind
from pyathina.measurement_marks import reciprocal_units
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase, measured


def band_stack(data, x, y, z, *, names=("kx", "ky", "Energy"), units=("1/Å", "1/Å", "eV"), name="bands") -> ImageStack:
    da = xr.DataArray(
        np.asarray(data, dtype=np.float64), dims=("z", "y", "x"),
        coords={"z": np.asarray(z, float), "y": np.asarray(y, float), "x": np.asarray(x, float)},
    )
    for axis, label, unit in zip("xyz", names, units):
        da.coords[axis].attrs.update(long_name=label, units=unit)
    return ImageStack.from_xarray(da, name=name)


class BandMapTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("calibrate", "k_conversion", "fit_maps")

    def shown(self, stack: ImageStack):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.app.processEvents()
        return item_id, display

    def z_profile_of(self, display, rect):
        display.show_roi(True)
        display.viewer.set_roi(*rect)
        self.window.plot_z_profile()
        return self.window.z_profile_window

    # FE1
    def test_the_fermi_edge_on_an_axis_that_does_not_name_its_energies(self) -> None:
        # The electrons are below the edge at +0.03 eV; two bands lie under it.
        energy = np.linspace(-2.0, 0.4, 121)
        step = 0.5 * erfc((energy - 0.03) / (np.sqrt(2.0) * 0.04))
        bands = 1.0 + 0.6 * np.exp(-0.5 * ((energy + 1.55) / 0.05) ** 2)
        curve = 50.0 + 1000.0 * step * bands
        for name, energies in (("E − E_F", energy), ("Energy", energy + 55.65), ("Energy", -energy)):
            stack = band_stack(np.broadcast_to(curve[:, None, None], (121, 4, 4)), range(4), range(4), energies,
                               names=("kx", "ky", name))
            _item_id, display = self.shown(stack)
            profile = self.z_profile_of(display, (0.0, 0.0, 3.0, 3.0))
            found = []

            def answer(dialog):
                dialog.cmb_reference.setCurrentIndex(dialog.cmb_reference.findText("Fermi edge"))
                found.append(dialog.fitted_energy())
                return QDialog.DialogCode.Rejected

            with patch.object(CalibrateDialog, "exec", answer):
                self.window.open_profile_calibration(profile)
            right = float(np.interp(0.03, energy, energies))
            self.assertIsNotNone(found[0], name)
            self.assertAlmostEqual(found[0], right, delta=0.004)
            # The fit window guesses binding energies; its edge is that too.
            self.window._maybe_set_1d_operations_target(profile)
            self.window.open_peak_fit()
            fit = self.window.peak_fit_windows[-1]
            self.assertAlmostEqual(fit.fermi_edge().position, right, delta=0.004)
            fit.close()

    # FE2
    def test_a_scale_bar_of_degrees_does_not_come_to_the_k_map(self) -> None:
        stack = band_stack(np.ones((5, 7, 31)), np.linspace(-15, 15, 31), range(7), np.linspace(50.0, 52.0, 5),
                           names=("slit", "Position", "Kinetic energy"), units=("deg", "µm", "eV"), name="angles")
        _item_id, display = self.shown(stack)
        display.viewer.drawing_layer.add_scale_bar(5.0)
        display.viewer.drawing_layer.add_color_wheel(-90.0, 90.0)
        self.app.processEvents()

        def answer(dialog):
            return QDialog.DialogCode.Accepted

        with patch.object(KConversionDialog, "exec", answer):
            self.window.run_command("convert_angles_to_k")
        result = next(item for item in self.window.experiment.items() if item.name == "angles_k")
        self.window.display_experiment_item(result.item_id)
        shown = self.window.stack_display_windows[result.item_id].viewer.drawing_layer.items()
        self.assertEqual([item.kind for item in shown], ["colorwheel"])  # no bar of "5 1/Å" on a map 2 1/Å wide
        kept = [item.kind for item in display.viewer.drawing_layer.items()]
        self.assertEqual(kept, ["scalebar", "colorwheel"])  # the source keeps both

    # FE3
    def test_one_over_an_inverse_angstrom_is_an_angstrom(self) -> None:
        for unit, inverse in (("1/Å", "Å"), ("Å⁻¹", "Å"), ("nm^-1", "nm"), ("1/(µm)", "µm"), ("nm", ""), ("px", ""), ("V/m", ""), ("", "")):
            self.assertEqual(unit_inverted(unit), inverse, unit)
        # A superlattice of 4 Å in a cut at one energy: spots 0.25 1/Å apart.
        k = np.linspace(-1.0, 1.0, 81)
        pattern = np.cos(2 * np.pi * k / 0.25)
        _item_id, display = self.shown(band_stack(np.outer(pattern, pattern)[None], k, k, [0.0], name="cut"))
        self.window.start_active_measurement("distance")
        first, second, _corner = display.viewer.measurement_targets
        first.setPos(QPointF(0.0, 0.0))
        second.setPos(QPointF(0.25, 0.0))
        display.measurement_panel.btn_reciprocal.click()
        self.assertEqual(display.measurement_label("distance"), "R = 4 Å")  # "4 1/Å⁻¹"
        display.measurement_panel.btn_mark_distance.click()
        self.assertEqual([mark["label"] for mark in display.measurement_marks()], ["R = 4 Å"])
        self.assertEqual(measured(display.measurement_panel)["1/distance (Å)"], ["4", "4", "–"])
        self.window.fft_active_stack()
        transform = next(item for item in self.window.experiment.items() if item.name == "cut_fft").stack
        self.assertEqual(transform.axis_label("x"), "kx (Å)")  # "1/1/Å"
        # And of a length the inverse, as before.
        self.assertEqual(reciprocal_units("nm"), "nm⁻¹")
        self.assertEqual(frequency_units(np.arange(5.0), "nm", "x"), "1/nm")

    # FE4
    def test_the_k_dialog_takes_the_energies_the_axis_names(self) -> None:
        for name, kind in (("Kinetic energy", "kinetic"), ("Ekin", "kinetic"), ("Binding energy", "binding"), ("E − E_F", "fermi"),
                           ("E-EF", "fermi"), ("E - Ef", "fermi"), ("Energy", None), ("x", None)):
            self.assertEqual(named_energy_kind(name), kind, name)
        angles, below = np.linspace(-15, 15, 31), np.linspace(-2.0, 0.0, 11)

        def convert(name, energies, choose=None) -> tuple[str, np.ndarray]:
            stack = band_stack(np.ones((1, 11, 31)), angles, energies, [0.0], names=("slit", name, ""), units=("deg", "eV", ""), name=name)
            self.shown(stack)
            taken = []

            def answer(dialog):
                if choose:
                    dialog.cmb_kind.setCurrentIndex(dialog.cmb_kind.findData(choose))
                    dialog.spin_photon.setValue(24.5)
                    dialog.spin_work.setValue(4.5)
                taken.append(dialog.settings().energy_kind)
                dialog.accept()
                return QDialog.DialogCode.Accepted

            before = {item.item_id for item in self.window.experiment.items()}
            with patch.object(KConversionDialog, "exec", answer):
                self.window.run_command("convert_angles_to_k")
            (result,) = [item for item in self.window.experiment.items() if item.item_id not in before]
            return taken[0], result.stack.x_coords

        # Binding energies first; then E − E_F: Ekin = 20 + (E − E_F), up to
        # 20 eV. Taken for binding energies they reached 22 eV: k 5 % too far.
        self.assertEqual(convert("Binding energy", -below, "binding")[0], "binding")
        kind, k = convert("E − E_F", below)
        self.assertEqual(kind, "fermi")
        self.assertAlmostEqual(k[-1], 0.5123167 * np.sqrt(20.0) * np.sin(np.radians(15.0)), places=5)
        self.assertEqual(convert("Kinetic energy", 20.0 + below)[0], "kinetic")
        # A name that does not say it: what was chosen last.
        self.assertEqual(convert("Energy", 20.0 + below)[0], "kinetic")

    # FE5
    def test_a_named_path_stays_when_only_the_energies_are_calibrated(self) -> None:
        kx, ky, energy = np.linspace(-1.0, 1.0, 21), np.linspace(-0.6, 0.6, 13), np.linspace(-1.0, 0.0, 6)
        values = kx[None, None, :] + 10.0 * ky[None, :, None] + 100.0 * energy[:, None, None]
        item_id, _display = self.shown(band_stack(values, kx, ky, energy, names=("kx", "ky", "E − E_F")))
        self.window.open_slice_viewer([item_id])
        viewer = self.window.slice_viewer_windows[item_id]
        viewer.draw_path("z", [(0.0, 0.0), (0.5, 0.0), (0.5, 0.4)])
        viewer._names_changed(["Γ", "X", "M"])
        viewer.draw_area("z", (-0.55, -0.25), (0.3, 0.2))
        before = viewer.line_result()[4].copy()
        item = self.window.experiment.get(item_id)
        self.window.experiment.update_stack(item_id, item.stack.with_shifted_axis("z", 0.03))
        self.window._refresh_slice_viewers({item_id})
        np.testing.assert_allclose(viewer.stack.z_coords, energy + 0.03)
        np.testing.assert_allclose(viewer.line_points(), [(0.0, 0.0), (0.5, 0.0), (0.5, 0.4)], atol=1e-12)
        self.assertEqual(viewer.path_names, ["Γ", "X", "M"])
        np.testing.assert_allclose(viewer.line_result()[4], before)
        np.testing.assert_allclose(viewer.profile_data("plane")["cut_coords"], energy + 0.03)
        self.assertIsNotNone(viewer.area_result())
        # Another scale of kx: the path would lie somewhere else, and goes.
        item = self.window.experiment.get(item_id)
        self.window.experiment.update_stack(item_id, item.stack.with_linear_axis_ranges(x_range=(0.0, 20.0)))
        self.window._refresh_slice_viewers({item_id})
        self.assertIsNone(viewer.line_roi)
        self.assertIsNone(viewer.area_roi)


if __name__ == "__main__":
    unittest.main()
