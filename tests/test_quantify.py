"""Atomic % from fitted peak areas, and the energy calibration of XPS
spectra (reference lines, shifted models, the Fermi edge)."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.special import erfc

from pyathina import energy_calibration as ec
from pyathina import peak_fit as pf
from pyathina import quantify as qt
from pyathina import xas_edges as xe
from pyathina.xps_database import photoionization_cross_section, xps_element_map


def component(name: str, position: float, height: float, *, doublet=None, step=False) -> pf.Component:
    item = pf.Component(name=name, shape="step_erf" if step else "gaussian")
    item.position.value = position
    item.height.value = height
    item.fwhm_g.value = 1.2
    if doublet is not None:
        partner, splitting, ratio = doublet
        item.doublet = True
        item.partner = partner
        item.splitting.value = splitting
        item.ratio.value = ratio
    return item


def model_of(*components, fit_range=(500.0, 760.0)) -> pf.FitModel:
    model = pf.FitModel(components=list(components), background="none")
    model.fit_range = fit_range
    return model


class ParseTests(unittest.TestCase):
    def test_line_names(self) -> None:
        self.assertEqual(qt.parse_line("Fe 2p3/2"), ("Fe", "2p3/2"))
        self.assertEqual(qt.parse_line("O 1s (OH)"), ("O", "1s"))
        self.assertEqual(qt.parse_line("Au4f"), ("Au", "4f"))
        self.assertEqual(qt.parse_line(" C 1s"), ("C", "1s"))
        self.assertIsNone(qt.parse_line("C1"))
        self.assertIsNone(qt.parse_line("satellite"))


class QuantifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fe = component("Fe 2p3/2", 707.0, 100.0, doublet=("Fe 2p1/2", 13.1, 0.5))
        self.lattice = component("O 1s (lattice)", 530.0, 60.0)
        self.hydroxide = component("O 1s (OH)", 531.5, 15.0)
        self.step = component("edge", 700.0, 5.0, step=True)
        self.model = model_of(self.fe, self.lattice, self.hydroxide, self.step)
        self.areas = {}
        for row in pf.component_table(self.model):
            if row["area"] is not None:
                self.areas[row["component"]] = self.areas.get(row["component"], 0.0) + row["area"]

    def test_one_population_per_line_component(self) -> None:
        populations = qt.populations_from_model(self.model, "survey", photon_energy=900.0)
        self.assertEqual([p.name for p in populations], ["Fe 2p3/2", "O 1s (lattice)", "O 1s (OH)"])
        fe, lattice, _hydroxide = populations
        self.assertEqual((fe.element, fe.lines), ("Fe", ("2p3/2", "2p1/2")))
        self.assertAlmostEqual(fe.area, self.areas[self.fe.uid])  # both lines
        self.assertEqual((lattice.element, lattice.lines), ("O", ("1s",)))
        self.assertEqual(lattice.photon_energy, 900.0)

    def test_yeh_lindau_at_the_photon_energy(self) -> None:
        populations = qt.populations_from_model(self.model, "survey", photon_energy=900.0)
        result = qt.atomic_percent(populations, source="yeh_lindau")
        fe_sigma = photoionization_cross_section("Fe", "2p3/2", 900.0) + photoionization_cross_section(
            "Fe", "2p1/2", 900.0
        )
        self.assertAlmostEqual(result.rows[0].sigma, fe_sigma)
        self.assertAlmostEqual(fe_sigma, photoionization_cross_section("Fe", "2p", 900.0))
        o_sigma = photoionization_cross_section("O", "1s", 900.0)
        fe_amount = self.areas[self.fe.uid] / fe_sigma
        o_amount = (self.areas[self.lattice.uid] + self.areas[self.hydroxide.uid]) / o_sigma
        self.assertAlmostEqual(result.elements["Fe"], 100.0 * fe_amount / (fe_amount + o_amount))
        self.assertAlmostEqual(sum(result.elements.values()), 100.0)
        self.assertAlmostEqual(sum(row.percent for row in result.rows), 100.0)
        self.assertEqual(result.warnings, [])

    def test_al_ka_factors(self) -> None:
        populations = qt.populations_from_model(self.model, "survey")
        result = qt.atomic_percent(populations, source="al_ka")
        table = {line.transition: line.relative_sensitivity for line in xps_element_map()["Fe"].core_lines}
        self.assertAlmostEqual(result.rows[0].sigma, table["2p3/2"] + table["2p1/2"])
        self.assertAlmostEqual(result.rows[1].sigma, xps_element_map()["O"].core_lines[0].relative_sensitivity)
        # No photon energy: Yeh–Lindau has nothing to give, and says so.
        result = qt.atomic_percent(populations, source="yeh_lindau")
        self.assertIsNone(result.rows[0].sigma)
        self.assertEqual(result.elements, {})
        self.assertEqual(len(result.warnings), 3)

    def test_typed_values_factors_and_left_out(self) -> None:
        populations = qt.populations_from_model(self.model, "survey", photon_energy=900.0)
        fe, lattice, hydroxide = populations
        fe.sigma = 2.0
        lattice.factor = 4.0  # taken with four times the flux
        hydroxide.include = False
        result = qt.atomic_percent(populations)
        fe_amount = fe.area / 2.0
        o_amount = lattice.area / (result.rows[1].sigma * 4.0)
        self.assertAlmostEqual(result.rows[0].amount, fe_amount)
        self.assertAlmostEqual(result.elements["O"], 100.0 * o_amount / (fe_amount + o_amount))
        self.assertIsNone(result.rows[2].percent)
        self.assertIsNotNone(result.rows[2].amount)

    def test_a_partner_without_its_own_level_counts_the_subshell(self) -> None:
        fe = component("Fe 2p3/2", 707.0, 100.0, doublet=("", 13.1, 0.5))  # "Fe 2p3/2 (2)"
        populations = qt.populations_from_model(model_of(fe), "fe", photon_energy=900.0)
        self.assertEqual(populations[0].lines, ("2p",))
        result = qt.atomic_percent(populations)
        self.assertAlmostEqual(result.rows[0].sigma, photoionization_cross_section("Fe", "2p", 900.0))

    def test_a_doublet_s_line_outside_the_range_is_not_counted(self) -> None:
        # Its σ was added though its area is not in the range: Fe 2p measured
        # over the 2p3/2 line only came out at 40 % for 50 % (2026-12-13).
        both = qt.populations_from_model(model_of(self.fe), "Fe 2p")[0]  # 707.0 and 720.1
        self.assertEqual(both.lines, ("2p3/2", "2p1/2"))
        for fit_range, name, lines, share in (
            ((700.0, 715.0), "Fe 2p3/2", ("2p3/2",), 1.0 / 1.5),
            ((713.0, 726.0), "Fe 2p1/2", ("2p1/2",), 0.5 / 1.5),
        ):
            with self.subTest(fit_range=fit_range):
                one = qt.populations_from_model(model_of(self.fe, fit_range=fit_range), "Fe 2p")[0]
                self.assertEqual((one.name, one.lines, one.element), (name, lines, "Fe"))
                self.assertAlmostEqual(one.area, share * both.area, delta=0.001 * both.area)
                row, = qt.atomic_percent([one], photon_energy=900.0).rows
                self.assertAlmostEqual(row.sigma, photoionization_cross_section("Fe", lines[0], 900.0))
        # A partner without a name of its own: 2p3/2, not the whole 2p.
        plain = component("Fe 2p3/2", 707.0, 100.0, doublet=("", 13.1, 0.5))
        one = qt.populations_from_model(model_of(plain, fit_range=(700.0, 715.0)), "Fe 2p")[0]
        self.assertEqual(one.lines, ("2p3/2",))

    def test_a_line_outside_the_range_is_left_out(self) -> None:
        # The tail of O 1s in a V 2p range was divided by its whole σ: 11 % O
        # in V2O5, for 71 %.
        for fit_range, names in (
            ((500.0, 529.0), []),  # only the tail of O 1s, no line of Fe 2p
            ((500.0, 531.0), ["O 1s (lattice)"]),
            ((531.0, 706.0), ["O 1s (OH)"]),  # below both lines of Fe 2p
            ((722.0, 740.0), []),  # above both
            ((740.0, 500.0), ["Fe 2p3/2", "O 1s (lattice)", "O 1s (OH)"]),
        ):
            with self.subTest(fit_range=fit_range):
                model = model_of(self.fe, self.lattice, self.hydroxide, fit_range=fit_range)
                self.assertEqual([p.name for p in qt.populations_from_model(model, "fit")], names)

    def test_one_line_of_a_doublet_named_by_its_subshell(self) -> None:
        # "Fe 2p" over 2p3/2 alone was divided by σ(2p) = σ(2p3/2) + σ(2p1/2):
        # 2/3 of its amount, 1/3 over the partner alone (hunt of 22 Dec).
        # Yeh–Lindau splits 2p 2:1, so σ(2p3/2) = 2/3 σ(2p), σ(2p1/2) = 1/3.
        whole = photoionization_cross_section("Fe", "2p", 900.0)
        both = qt.populations_from_model(model_of(self.fe), "Fe 2p")[0]
        amount = both.area / whole  # the amount from both lines
        for name, partner in (("Fe 2p", ""), ("Fe 2p3/2", "")):
            for fit_range, lines, share, sigma in (
                ((700.0, 715.0), ("2p3/2",), 1.0 / 1.5, 2.0 / 3.0 * whole),
                ((713.0, 726.0), ("2p1/2",), 0.5 / 1.5, 1.0 / 3.0 * whole),
            ):
                with self.subTest(name=name, fit_range=fit_range):
                    fe = component(name, 707.0, 100.0, doublet=(partner, 13.1, 0.5))
                    one = qt.populations_from_model(model_of(fe, fit_range=fit_range), "fe")[0]
                    self.assertEqual(one.lines, lines)
                    self.assertAlmostEqual(one.area, share * both.area, delta=0.001 * both.area)
                    row, = qt.atomic_percent([one], photon_energy=900.0).rows
                    self.assertAlmostEqual(row.sigma, sigma)
                    self.assertAlmostEqual(row.amount / amount, 1.0, places=2)
        # A d doublet: the main line is 3d5/2, the partner 3d3/2.
        ag = component("Ag 3d", 368.0, 100.0, doublet=("", 6.0, 2.0 / 3.0))
        main = qt.populations_from_model(model_of(ag, fit_range=(360.0, 371.0)), "ag")[0]
        partner = qt.populations_from_model(model_of(ag, fit_range=(371.0, 380.0)), "ag")[0]
        self.assertEqual((main.lines, partner.lines), (("3d5/2",), ("3d3/2",)))

    def test_two_core_levels_of_one_element_are_pointed_out(self) -> None:
        fe3p = component("Fe 3p", 54.0, 30.0)
        model = model_of(self.fe, fe3p, fit_range=(40.0, 760.0))
        result = qt.atomic_percent(qt.populations_from_model(model, "wide", photon_energy=900.0))
        self.assertTrue(any("2 core levels" in warning for warning in result.warnings))
        # A component without an element counts only with a typed σ.
        satellite = component("satellite", 715.0, 10.0)
        populations = qt.populations_from_model(model_of(satellite), "fe", photon_energy=900.0)
        self.assertEqual(populations[0].element, "")
        self.assertIsNone(qt.atomic_percent(populations).rows[0].sigma)
        populations[0].sigma = 1.0
        self.assertAlmostEqual(qt.atomic_percent(populations).elements["satellite"], 100.0)

    def test_one_level_in_several_fits_is_pointed_out(self) -> None:
        # Iron counted from two fits of Fe 2p was twice what it is, without a
        # word (2026-12-22). Two chemical states in one fit are no such case.
        def fit(key: str, name: str, *components) -> list[qt.Population]:
            populations = qt.populations_from_model(model_of(*components), name, photon_energy=900.0)
            for population in populations:
                population.fit = key
            return populations

        oxygen = fit("o", "O1s", self.lattice, self.hydroxide)
        self.assertEqual(qt.atomic_percent(oxygen + fit("a", "Fe2p", self.fe)).warnings, [])
        iron = fit("a", "Fe2p", self.fe) + fit("b", "Fe2p", self.fe)  # two folders, one name
        self.assertEqual(
            qt.atomic_percent(oxygen + iron).warnings,
            ["Fe 2p is counted from 2 fits (Fe2p, Fe2p): leave all but one out."],
        )
        iron[1].include = False
        self.assertEqual(qt.atomic_percent(oxygen + iron).warnings, [])
        many = [population for n in range(5) for population in fit(str(n), f"S{n}", self.fe)]
        self.assertEqual(
            qt.atomic_percent(many).warnings,
            ["Fe 2p is counted from 5 fits (S0, S1, S2 and 2 more): leave all but one out."],
        )

    def test_a_fit_that_did_not_converge_is_pointed_out(self) -> None:
        # Fe2O3 with an Fe 2p fit that had stopped on the way (R² 0.07) was
        # 14 % Fe, without a word (2026-12-26).
        def fit(name: str, *components, converged: bool = False) -> list[qt.Population]:
            populations = qt.populations_from_model(model_of(*components), name, photon_energy=900.0)
            for population in populations:
                population.fit, population.converged = name, converged
            return populations

        iron = fit("Fe2p", self.fe)
        oxygen = fit("O1s", self.lattice, self.hydroxide, converged=True)
        result = qt.atomic_percent(iron + oxygen)
        self.assertEqual(
            result.warnings,
            ["The fit Fe2p did not converge: the areas can be far off. Fit again, or leave its lines out."],
        )
        # The numbers stay, and nothing is said of a line that is not counted.
        good = qt.atomic_percent(fit("Fe2p", self.fe, converged=True) + oxygen)
        self.assertEqual((good.elements, good.warnings), (result.elements, []))
        iron[0].include = False
        self.assertEqual(qt.atomic_percent(iron + oxygen).warnings, [])
        # A fit of two lines is named once, and of many fits the first three.
        oxygen = fit("O1s", self.lattice, self.hydroxide)
        self.assertIn("The fit O1s did not", qt.atomic_percent(oxygen).warnings[0])
        many = [population for n in range(5) for population in fit(f"S{n}", self.fe)]
        self.assertEqual(
            qt.atomic_percent(many).warnings[0],
            "The fits S0, S1, S2 and 2 more did not converge: the areas can be far off. "
            "Fit again, or leave their lines out.",
        )

    def test_an_element_alone_is_exactly_100_percent(self) -> None:
        # 100 · a / a is 99.99999999999999 for some amounts, such as 762.282
        # (GitLab's x86-64 runners fitted one for Au 4f): the fraction first.
        alone = qt.Population("fit", "Au 4f", "Au", (), 762.282, sigma=1.0)
        result = qt.atomic_percent([alone])
        self.assertEqual(result.rows[0].percent, 100.0)
        self.assertEqual(result.elements, {"Au": 100.0})
        # Its lines counted apart add up to exactly 100 % too.
        lines = [
            qt.Population("fit", "Au 4f7/2", "Au", (), 230.874, sigma=1.0),
            qt.Population("fit", "Au 4f5/2", "Au", (), 495.817, sigma=1.0),
        ]
        self.assertEqual(qt.atomic_percent(lines).elements, {"Au": 100.0})


class CalibrationTests(unittest.TestCase):
    def test_reference_lines_come_from_the_table(self) -> None:
        au = next(l for l in xps_element_map()["Au"].core_lines if l.transition == "4f7/2")
        self.assertEqual(ec.reference_energy("Au", "4f7/2"), au.binding_energy_ev)
        for element, line in ec.REFERENCE_LINES:
            self.assertIsNotNone(ec.reference_energy(element, line), (element, line))
        self.assertIsNone(ec.reference_energy("Xx", "1s"))
        self.assertIsNone(ec.reference_energy("Au", "9z"))
        self.assertAlmostEqual(ec.calibration_shift(84.0, 84.32), -0.32)

    def test_a_model_moves_with_its_energies(self) -> None:
        fe = component("Fe 2p3/2", 707.0, 100.0, doublet=("Fe 2p1/2", 13.1, 0.5))
        model = model_of(fe)
        model.x_reference = 690.0
        model.edge_steps = xe.EdgeSteps(pre=700.0, edges=(707.0, 720.0), post=735.0)
        moved = ec.shift_model(model, -0.4)
        self.assertAlmostEqual(moved.components[0].position.value, 706.6)
        self.assertEqual(moved.fit_range, (499.6, 759.6))
        self.assertAlmostEqual(moved.x_reference, 689.6)
        self.assertEqual(moved.edge_steps.points(), [699.6, 706.6, 719.6, 734.6])
        self.assertAlmostEqual(moved.components[0].splitting.value, 13.1)  # stays
        self.assertAlmostEqual(model.components[0].position.value, 707.0)  # a copy

    def test_the_fermi_edge(self) -> None:
        rng = np.random.default_rng(1)
        x = np.linspace(-1.5, 1.5, 241)
        edge, sigma = 0.12, 0.08
        clean = 40.0 + (900.0 + 60.0 * (x - edge)) * 0.5 * erfc(-(x - edge) / (math.sqrt(2) * sigma))
        found = ec.fermi_edge(x, clean + rng.normal(0, 8.0, x.size), binding_energy=True)
        self.assertAlmostEqual(found.position, edge, delta=0.01)
        self.assertAlmostEqual(found.fwhm, sigma * 2.3548, delta=0.03)
        self.assertLess(found.position_error, 0.01)
        self.assertAlmostEqual(found.shift(), -found.position)
        # Kinetic energies: the edge falls toward high energy.
        kinetic = 845.0 - x  # binding energy x is kinetic energy 845 − x
        falling = clean + rng.normal(0, 8.0, x.size)
        found = ec.fermi_edge(kinetic, falling, binding_energy=False)
        self.assertAlmostEqual(found.position, 845.0 - edge, delta=0.01)
        with self.assertRaisesRegex(ValueError, "eight points"):
            ec.fermi_edge(x[:5], clean[:5])


if __name__ == "__main__":
    unittest.main()
