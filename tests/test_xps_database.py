from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtWidgets import QApplication, QLabel

from pyathina.xps_database import (
    load_xps_elements,
    photoionization_cross_section,
    photoionization_curves,
    selected_xps_lines,
    xps_element_map,
)


from pyathina.xps_periodic_table import MAX_CURVES, XPSPeriodicTableWindow
from tests.qt_cleanup import dispose


class CrossSectionPlotTests(unittest.TestCase):
    def test_the_legend_says_how_many_curves_are_left_out(self) -> None:
        # Of Fe, Au and Pt four curves of Pt were, without a word
        # (2026-12-13).
        app = QApplication.instance() or QApplication([])
        window = XPSPeriodicTableWindow()
        self.addCleanup(dispose, window)
        self.assertIsNotNone(app)

        def legend() -> list[str]:
            widgets = (window.legend_layout.itemAt(i).widget() for i in range(window.legend_layout.count()))
            return [widget.text() for widget in widgets if isinstance(widget, QLabel)]

        for symbol in ("Fe", "Au", "Pt"):
            window._toggle_element(symbol, True)
        curves = [key for key in photoionization_curves() if key[0] in ("Fe", "Au", "Pt")]
        *drawn, note = legend()
        self.assertEqual(len(drawn), MAX_CURVES)
        self.assertIn(f"{len(curves) - MAX_CURVES} more curves are not drawn", note)
        window._toggle_element("Pt", False)
        self.assertEqual(
            sorted(legend()), sorted(f"{e}{o}" for e, o in curves if e != "Pt")
        )  # all of them, and no note


class XPSDatabaseTests(unittest.TestCase):
    def test_loads_online_lg4x_elements(self) -> None:
        elements = load_xps_elements()

        self.assertEqual(elements[0].symbol, "H")
        self.assertEqual(elements[-1].symbol, "U")
        self.assertEqual(len(elements), 92)
        self.assertEqual(xps_element_map()["C"].atomic_number, 6)

    def test_core_level_overrides_are_applied_to_runtime_data(self) -> None:
        oxygen = xps_element_map()["O"]
        values = {
            line.transition: line.binding_energy_ev
            for line in oxygen.core_lines
        }

        # The solid's, not the X-ray Data Booklet's O2 gas value (543.1, 41.6).
        self.assertEqual(values["1s"], 531.0)
        self.assertEqual(values["2s"], 23.0)

    def test_selected_lines_support_be_ke_display(self) -> None:
        lines = selected_xps_lines(["C"], include_core=True, include_auger=True)
        core = next(line for line in lines if line.kind == "core")
        auger = next(line for line in lines if line.kind == "auger")

        self.assertAlmostEqual(core.binding_energy_ev, 284.2)
        self.assertAlmostEqual(
            core.display_energy(
                kinetic_mode=True,
                photon_energy_ev=1486.6,
                work_function_ev=4.5,
            ),
            1197.9,
        )
        # C KVV of graphite on the XPS (Fermi) scale, NIST SRD 20: on the
        # binding-energy scale hν − KE, without the analyser's work function.
        self.assertAlmostEqual(auger.kinetic_energy_ev, 266.8)
        self.assertAlmostEqual(
            auger.display_energy(
                kinetic_mode=False,
                photon_energy_ev=1486.6,
                work_function_ev=4.5,
            ),
            1219.8,
        )

    def test_photoionization_cross_sections_load_from_bundled_table(self) -> None:
        curves = photoionization_curves()

        self.assertIn(("C", "1s"), curves)
        self.assertIn(("Au", "4f"), curves)
        self.assertIsNotNone(photoionization_cross_section("C", "1s", 1486.6))
        au_4f_7_2 = photoionization_cross_section("Au", "4f7/2", 1486.6)
        au_4f_5_2 = photoionization_cross_section("Au", "4f5/2", 1486.6)
        self.assertIsNotNone(au_4f_7_2)
        self.assertIsNotNone(au_4f_5_2)
        assert au_4f_7_2 is not None
        assert au_4f_5_2 is not None
        self.assertGreater(au_4f_7_2, au_4f_5_2)


if __name__ == "__main__":
    unittest.main()
