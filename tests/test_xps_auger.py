"""Auger lines on the XPS scale.

The table was electron-beam AES energies (derivative spectra, vacuum level)
from LG4X, and its binding energy hν − KE − φ subtracted the analyser's work
function: Cu LMM showed at 562.1 eV for 567.9 (Seah 1998).
"""

from __future__ import annotations

import unittest

from pyathina.xps_database import xps_element_map

AL_KA = 1486.6


def auger(symbol: str, transition: str):
    for line in xps_element_map()[symbol].auger_lines:
        if line.transition == transition:
            return line
    raise AssertionError(f"no {symbol} {transition}: {[l.transition for l in xps_element_map()[symbol].auger_lines]}")


def shown(line, photon: float = AL_KA, kinetic: bool = False, phi: float = 4.5):
    return line.display_energy(kinetic_mode=kinetic, photon_energy_ev=photon, work_function_ev=phi)


class AugerScaleTests(unittest.TestCase):
    def test_binding_energy_scale_is_h_nu_minus_ke(self) -> None:
        copper = auger("Cu", "L3M45M45(1G)")
        self.assertAlmostEqual(copper.kinetic_energy_ev, 918.69)
        # Seah (1995): Cu L3VV at 567.96 eV with Al Kα (hν 1486.66 there).
        self.assertAlmostEqual(shown(copper), 567.91)
        self.assertAlmostEqual(shown(copper, phi=0.0), shown(copper, phi=6.0))

    def test_kinetic_mode_is_the_analysers_like_the_core_levels(self) -> None:
        copper = auger("Cu", "L3M45M45(1G)")
        core = next(l for l in xps_element_map()["Cu"].core_lines if l.transition == "2p3/2")
        for phi in (0.0, 4.5):
            self.assertAlmostEqual(shown(copper, kinetic=True, phi=phi), 918.69 - phi)
            # Their distance does not depend on φ (an Auger parameter is a sum on one scale).
            self.assertAlmostEqual(
                shown(copper, kinetic=True, phi=phi) - shown(core, kinetic=True, phi=phi),
                918.69 - (AL_KA - 932.7),
            )

    def test_lines_the_photons_cannot_excite_are_not_shown(self) -> None:
        # Al 1s (1559.6 eV) lies above Al Kα: no Al KLL, only with more energy.
        aluminium = auger("Al", "KL23L23(1D)")
        self.assertIsNone(shown(aluminium))
        self.assertAlmostEqual(shown(aluminium, photon=2000.0), 2000.0 - 1393.09)
        self.assertIsNone(shown(auger("Mg", "KL23L23(1D)"), photon=1253.6))  # Mg 1s 1303 eV
        self.assertIsNotNone(shown(auger("Mg", "KL23L23(1D)")))

    def test_values_and_sources(self) -> None:
        expected = {
            ("C", "KVV"): 266.8, ("O", "KL23L23"): 512.0, ("Zn", "L3M45M45(1G)"): 992.4,
            ("Ag", "M4N45N45"): 357.88, ("Ag", "M5N45N45"): 351.8, ("Au", "M5N67N67"): 2015.8,
        }
        for (symbol, transition), value in expected.items():
            with self.subTest(line=f"{symbol} {transition}"):
                line = auger(symbol, transition)
                self.assertAlmostEqual(line.kinetic_energy_ev, value)
                self.assertEqual(line.source_key, "nist_srd20")

    def test_every_line_says_where_it_comes_from(self) -> None:
        for element in xps_element_map().values():
            for line in element.auger_lines:
                with self.subTest(line=f"{line.element} {line.transition}"):
                    if line.source_key == "lg4x_elementdata":
                        # Not measured by XPS: marked, and said in the note.
                        self.assertTrue(line.transition.endswith("(AES)"))
                        self.assertIn("approximate", line.note)
                    else:
                        self.assertIn(line.source_key, {"nist_srd20", "thermo_xps"})
                        self.assertTrue(line.note)


if __name__ == "__main__":
    unittest.main()
