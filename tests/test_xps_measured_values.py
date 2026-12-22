"""Solid-state binding energies and measured spin–orbit splittings.

The X-ray Data Booklet gives the gas elements (N, O, F, the rare gases)
against the vacuum level, 7–11 eV above the Fermi-level energies of solids,
and its rounded energies give doublet splittings up to 0.45 eV off.
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina import peak_fit as pf
from pyathina.xps_database import xps_element_map
from pyathina.xps_reference import SPIN_ORBIT_SPLITTINGS


def energies(symbol: str) -> dict[str, float]:
    return {line.transition: line.binding_energy_ev for line in xps_element_map()[symbol].core_lines}


class SolidStateEnergiesTests(unittest.TestCase):
    def test_gas_elements_have_values_of_solids(self) -> None:
        expected = {
            ("N", "1s"): 399.0, ("F", "1s"): 686.0, ("Ne", "1s"): 862.3,
            ("Ar", "2p3/2"): 241.8, ("Ar", "2p1/2"): 243.9, ("Ar", "2s"): 319.6,
            ("Kr", "3d5/2"): 86.85, ("Kr", "3d3/2"): 88.05,
            ("Xe", "3d5/2"): 669.5, ("Xe", "3d3/2"): 682.1,
            ("Xe", "4d5/2"): 61.4, ("Xe", "4d3/2"): 63.3,
            # NIST SRD 20 (Xe in Ag) and xpsdatabase.com: Xe 4p3/2 139.7,
            # not the gas's 145.5 between its moved 4s and 4d.
            ("Xe", "4p3/2"): 139.7, ("Xe", "4p1/2"): 140.9,
            ("O", "1s"): 531.0,
        }
        for (symbol, transition), value in expected.items():
            with self.subTest(line=f"{symbol} {transition}"):
                self.assertAlmostEqual(energies(symbol)[transition], value)

    def test_partners_lie_above_their_main_lines(self) -> None:
        # Moving one line of a doublet alone made a 14.8 eV "splitting".
        # (The booklet's own Na 2p and Co 3p are the wrong way round by
        # 0.16 and 1.0 eV; they are left as given.)
        for symbol in ("N", "F", "Ne", "Ar", "Kr", "Xe"):
            table = energies(symbol)
            for transition, value in table.items():
                if value is None or not transition.endswith(("3/2", "5/2", "7/2")):
                    continue
                low = f"{transition[:2]}{int(transition[2]) - 2}/2"
                if low in table and table[low] is not None and transition[1] in "pdf":
                    with self.subTest(line=f"{symbol} {transition}"):
                        self.assertGreaterEqual(table[low], value)
                        self.assertLess(table[low] - value, 0.12 * value + 1.0)


class SpinOrbitSplittingTests(unittest.TestCase):
    def test_measured_splittings(self) -> None:
        expected = {
            ("Si", "2p"): (0.61, True), ("P", "2p"): (0.86, True), ("Cl", "2p"): (1.6, True),
            ("Ag", "3d"): (6.0, True), ("Au", "4f"): (3.67, True), ("Pt", "4f"): (3.33, True),
            ("Ga", "3d"): (0.45, True), ("As", "3d"): (0.69, True),
            ("Ir", "4f"): (2.95, True), ("Ti", "2p"): (6.1, False), ("Cr", "2p"): (9.25, False), ("Cu", "2p"): (19.8, False),
            # Ar 2p: 2.14 implanted (NIST SRD 20), 2.15 in the gas; 2.2 is rounded.
            ("Ar", "2p"): (2.15, True),
        }
        for (symbol, orbital), (splitting, fixed) in expected.items():
            with self.subTest(line=f"{symbol} {orbital}"):
                line = pf.element_line(symbol, orbital)
                self.assertTrue(line["doublet"])
                self.assertAlmostEqual(line["splitting"], splitting)
                self.assertIs(line["splitting_fixed"], fixed)

    def test_without_a_measured_value_the_table_difference_stays_fixed(self) -> None:
        line = pf.element_line("Rb", "3d")
        self.assertNotIn(("Rb", "3d"), SPIN_ORBIT_SPLITTINGS)
        self.assertAlmostEqual(line["splitting"], 1.0)
        self.assertTrue(line["splitting_fixed"])

    def test_every_measured_splitting_is_of_a_doublet_in_the_table(self) -> None:
        for (symbol, orbital), entry in SPIN_ORBIT_SPLITTINGS.items():
            with self.subTest(line=f"{symbol} {orbital}"):
                self.assertIn(orbital, pf.element_orbitals(symbol))
                self.assertIn(orbital[-1], "pdf")
                self.assertGreater(entry.value_ev, 0.0)
                self.assertTrue(entry.source)


class AddLineInTheWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_the_fit_keeps_a_state_dependent_splitting_free(self) -> None:
        import numpy as np

        from pyathina.peak_fit_window import PeakFitWindow
        from tests.qt_cleanup import dispose

        x = np.linspace(920.0, 960.0, 401)
        window = PeakFitWindow(x, np.ones_like(x), source_name="Cu", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        copper = window.add_element_line("Cu", "2p")
        self.assertAlmostEqual(copper.splitting.value, 19.8)
        self.assertFalse(copper.splitting.fixed)
        x = np.linspace(95.0, 105.0, 201)
        silicon_window = PeakFitWindow(x, np.ones_like(x), source_name="Cu", x_label="Binding energy (eV)")
        self.addCleanup(dispose, silicon_window)
        silicon = silicon_window.add_element_line("Si", "2p")
        self.assertAlmostEqual(silicon.splitting.value, 0.61)
        self.assertTrue(silicon.splitting.fixed)


if __name__ == "__main__":
    unittest.main()
