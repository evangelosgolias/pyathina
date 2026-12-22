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


class AugerReviewCorrectionsTests(unittest.TestCase):
    def test_an_auger_line_needs_a_hole_deeper_than_its_kinetic_energy(self) -> None:
        # LG4X's Au "NOO" line at 239 eV cannot start from 4f (84 eV): it needs
        # a 4d hole (4d5/2 ~335 eV), so 300 eV photons do not excite it.
        gold = auger("Au", "NOO (AES)")
        self.assertGreater(gold.initial_binding_energy_ev, gold.kinetic_energy_ev)
        self.assertIsNone(shown(gold, photon=300.0))
        self.assertIsNotNone(shown(gold, photon=400.0))
        # Ce NOO (82 eV) starts from 4d (109 eV), not 4f (0.1 eV).
        cerium = auger("Ce", "NOO (AES)")
        self.assertIsNone(shown(cerium, photon=100.0))
        self.assertIsNotNone(shown(cerium, photon=120.0))

    def test_every_hole_is_deeper_than_the_line(self) -> None:
        for element in xps_element_map().values():
            for line in element.auger_lines:
                if line.initial_binding_energy_ev is None:
                    continue
                with self.subTest(line=f"{line.element} {line.transition}"):
                    self.assertGreater(line.initial_binding_energy_ev, line.kinetic_energy_ev)

    def test_nist_recommended_lines_that_were_missing(self) -> None:
        # NIST SRD 20 recommended values (Seah 1998 for Au; Powell 2010).
        for (symbol, transition), value in {
            ("Au", "N67VV"): 71.23, ("Pb", "N6O45O45"): 95.8, ("Bi", "N6O45O45"): 103.6,
        }.items():
            with self.subTest(line=f"{symbol} {transition}"):
                line = auger(symbol, transition)
                self.assertAlmostEqual(line.kinetic_energy_ev, value)
                self.assertEqual(line.source_key, "nist_srd20")
                self.assertAlmostEqual(shown(line), AL_KA - value)

    def test_argon_has_its_principal_1d_line(self) -> None:
        # NIST: Ar implanted in Be, L3M23M23(1D) 211.0 and (3P) 212.8.
        self.assertAlmostEqual(auger("Ar", "L3M23M23(1D)").kinetic_energy_ev, 211.0)
        self.assertAlmostEqual(auger("Ar", "L3M23M23(3P)").kinetic_energy_ev, 212.8)

    def test_lg4x_sensitivity_stays_with_its_own_line(self) -> None:
        # LG4X lists Ag MNN at 351 eV with sensitivity 1: that is M5N45N45.
        self.assertEqual(auger("Ag", "M5N45N45").relative_sensitivity, 1.0)
        self.assertIsNone(auger("Ag", "M4N45N45").relative_sensitivity)
        for symbol in ("In", "Sn", "Sb"):
            with self.subTest(element=symbol):
                self.assertIsNotNone(auger(symbol, "M5N45N45").relative_sensitivity)
                self.assertIsNone(auger(symbol, "M4N45N45").relative_sensitivity)



class MercuryKeepsBothLinesTests(unittest.TestCase):
    def test_nist_m4_beside_the_stronger_m5_of_aes(self) -> None:
        transitions = {line.transition: line.kinetic_energy_ev for line in xps_element_map()["Hg"].auger_lines}
        self.assertAlmostEqual(transitions["M4N67N67"], 2159.8)
        self.assertAlmostEqual(transitions["MNN (AES)"], 2078.0)


if __name__ == "__main__":
    unittest.main()
