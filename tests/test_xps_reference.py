from __future__ import annotations

import unittest

from pyathina.xps_reference import (
    CORE_LEVEL_NUMERICAL_TOLERANCE_EV,
    CORE_LEVEL_OVERRIDES,
    REFERENCE_SOURCES,
    core_level_override,
    resolve_core_level_energy,
)


class XPSReferenceTests(unittest.TestCase):
    def test_core_level_overrides_use_online_values(self) -> None:
        expected = {
            ("C", "1s"): (284.2, 286.0),
            ("Cd", "4d5/2"): (10.7, 0.7),
        }
        # O 1s and O 2s keep the solid-state ATH values: XDB's are O2 gas,
        # relative to the vacuum level.
        solid = {("O", "1s"): (531.0, 543.1), ("O", "2s"): (23.0, 41.6)}

        # The booklet's gas elements (vacuum level) get values of solids from
        # sources with measurements; each lies 5.5–19 eV below the gas value.
        gas = {key for key in CORE_LEVEL_OVERRIDES if key[0] in {"N", "F", "Ne", "Ar", "Kr", "Xe"}}
        self.assertEqual(set(CORE_LEVEL_OVERRIDES), set(expected) | set(solid) | gas)
        self.assertIn(("N", "1s"), gas)
        for key in gas:
            override = CORE_LEVEL_OVERRIDES[key]
            self.assertIn(override.source_key, {"thermo_xps", "nist_srd20", "xpsdatabase"})
            self.assertIn(override.source_key, REFERENCE_SOURCES)
            self.assertTrue(5.5 <= override.supersedes_ev - override.value_ev <= 19.0, key)
            self.assertIn("vacuum level", override.note)
        for key, (value, replaced) in solid.items():
            override = CORE_LEVEL_OVERRIDES[key]
            self.assertEqual(override.source_key, "ath_xdb")
            self.assertAlmostEqual(override.value_ev, value)
            self.assertAlmostEqual(resolve_core_level_energy(*key, replaced), value)
        for key, (online, local) in expected.items():
            override = CORE_LEVEL_OVERRIDES[key]
            self.assertEqual(override.source_key, "lg4x_elementdata")
            self.assertAlmostEqual(override.value_ev, online)
            self.assertAlmostEqual(override.supersedes_ev, local)
            self.assertAlmostEqual(resolve_core_level_energy(*key, local), online)

    def test_non_discrepant_core_level_keeps_local_value(self) -> None:
        self.assertIsNone(core_level_override("Si", "2p3/2"))
        self.assertEqual(resolve_core_level_energy("Si", "2p3/2", 99.42), 99.42)

    def test_reference_sources_are_traceable(self) -> None:
        self.assertLessEqual(CORE_LEVEL_NUMERICAL_TOLERANCE_EV, 0.2)
        for key in ("ath_xdb", "lg4x_elementdata", "yeh_lindau_1985"):
            with self.subTest(key=key):
                source = REFERENCE_SOURCES[key]
                self.assertTrue(source.url.startswith("https://"))


if __name__ == "__main__":
    unittest.main()
