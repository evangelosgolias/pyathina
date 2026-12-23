"""What the review of round 2 found in the edge points, derivatives, band
maps, reference fits and particles (the eleventh hunt, review I)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication
from scipy.special import erfc

from pyathina.band_sharpen import largest_squared_slope, sharpen_array, sharpen_stack
from pyathina.k_conversion_dialog import KConversionDialog
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from tests.qt_cleanup import dispose


def band_map(energies, noise: float = 0.0, k=np.linspace(-1.0, 1.0, 41)) -> ImageStack:
    """The band E = 0.5 k² − 0.4, 0.08 eV wide, over the layers' energies."""
    energies, k = np.asarray(energies, dtype=float), np.asarray(k, dtype=float)
    values = np.exp(-0.5 * ((energies[:, None] - (0.5 * k**2 - 0.4)) / 0.08) ** 2)
    values = values + np.random.default_rng(3).normal(0.0, noise, values.shape)
    da = xr.DataArray(values[:, None, :], dims=("z", "y", "x"), coords={"z": energies, "y": [0.0], "x": k})
    da.coords["z"].attrs.update(units="eV", long_name="E − E_F")
    da.coords["x"].attrs.update(units="1/Å", long_name="k")
    return ImageStack.from_xarray(da, name="bands")


class SharpenedMapsOnUnevenEnergies(unittest.TestCase):
    # RI1
    def test_an_energy_measured_twice_a_mev_apart_makes_no_line(self) -> None:
        even = np.round(np.arange(-1.0, 0.401, 0.02), 3)
        for second in (0.0002, 0.001, -0.0005):  # the last goes back
            energies = np.insert(even, 41, even[40] + second)
            stack = band_map(energies, noise=0.01)
            for method in ("laplacian", "curvature2d"):
                values = np.asarray(sharpen_stack(stack, method, ("x", "z"), width=3).data)[:, 0, :]
                bottom = values[:, 20]  # at k = 0, where the band is at -0.4 eV
                self.assertAlmostEqual(energies[int(np.argmax(bottom))], -0.4, delta=0.03)
                # The two layers stand out no more than the others.
                rows = np.max(np.abs(values), axis=1)
                self.assertLess(rows[39:44].max(), 1.5 * np.delete(rows, np.s_[37:46]).max(), (second, method))

    # RI2
    def test_the_preview_scales_the_curvature_as_the_result(self) -> None:
        # Fine steps from -0.6 eV on; the band leaves the map on its sides,
        # where slopes smoothed before and after differ most.
        energies = np.r_[np.arange(-1.0, -0.6, 0.05), np.arange(-0.6, 0.15, 0.02)]
        stack = band_map(energies)
        full = np.asarray(sharpen_stack(stack, "curvature2d", ("x", "z"), width=5, times=2, factor=0.05).data)
        c0 = 0.05 * largest_squared_slope(stack, ("x", "z"), width=5, times=2)
        shown = sharpen_array(
            np.asarray(stack.data)[:, 0, :], "curvature2d", (1, 0), coords=(stack.x_coords, stack.z_coords),
            width=5, times=2, factor=0.05, c0=c0,
        )
        np.testing.assert_allclose(shown, full[:, 0, :], rtol=1e-9, atol=1e-9)


class FermiEdgeWhereTheNameDoesNotSayTheSide(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    # RI4
    def test_a_band_at_the_edge_dark_on_both_sides(self) -> None:
        # A band 0.1 eV below E_F, cut by the edge at +0.03 eV, on 20 counts
        # that go up and down by 5; the dark end below differs by one count
        # from the one above, once more and once less: that says nothing.
        energy = np.linspace(-1.0, 0.4, 141)
        occupied = 0.5 * erfc((energy - 0.03) / (np.sqrt(2.0) * 0.04))
        curve = 20.0 + 1000.0 * occupied * np.exp(-0.5 * ((energy + 0.1) / 0.15) ** 2)
        curve = curve + np.where(np.arange(energy.size) % 2, 5.0, -5.0)
        for name, x, right in (("Energy (eV)", -energy, -0.03), ("E − E_F (eV)", energy, 0.03)):
            for more in (1.0, -1.0):
                window = PeakFitWindow(x, curve + more * (energy < -0.5), source_name="EDC", x_label=name)
                self.addCleanup(dispose, window)
                self.assertAlmostEqual(window.fermi_edge().position, right, delta=0.02, msg=f"{name}, {more:+g}")


class EnergyAxisOfAKzScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    # RI5
    def test_the_photon_energies_are_not_the_electrons(self) -> None:
        def guessed(layers: str, rows: str) -> tuple[str, str, str]:
            da = xr.DataArray(
                np.ones((4, 5, 6)), dims=("z", "y", "x"),
                coords={"z": np.linspace(60.0, 90.0, 4), "y": np.linspace(-1.0, 0.0, 5), "x": np.linspace(-10.0, 10.0, 6)},
            )
            for axis, name, unit in (("z", layers, "eV"), ("y", rows, "eV"), ("x", "slit", "deg")):
                da.coords[axis].attrs.update(long_name=name, units=unit)
            dialog = KConversionDialog(ImageStack.from_xarray(da, name="kz"))
            self.addCleanup(dispose, dialog)
            return tuple(box.currentData() for box in (dialog.cmb_energy, dialog.cmb_angle, dialog.cmb_second_axis))

        self.assertEqual(guessed("Photon energy", "E − E_F"), ("y", "x", "z"))
        self.assertEqual(guessed("hv", "Kinetic energy"), ("y", "x", "z"))
        # No name, or photon energies alone: the layers, as before.
        self.assertEqual(guessed("", ""), ("z", "x", "y"))


if __name__ == "__main__":
    unittest.main()
