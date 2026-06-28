from __future__ import annotations

import unittest

import numpy as np

from pyAthina.xpsprofile import (
    metadata_number,
    start_voltage_from_metadata,
    xps_binding_energy_axis,
    xps_energy_axis,
    xps_kinetic_energy_axis,
)


class XPSProfileMathTests(unittest.TestCase):
    def test_energy_axis_uses_marker_midpoint_as_start_voltage(self) -> None:
        kinetic = xps_kinetic_energy_axis(
            (0.0, 2.0),
            (10.0, 2.0),
            11,
            (0.0, 0.0),
            (10.0, 0.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
        )
        np.testing.assert_allclose(kinetic, np.linspace(97.5, 102.5, 11))

        binding = xps_energy_axis(
            (0.0, 2.0),
            (10.0, 2.0),
            11,
            (0.0, 0.0),
            (10.0, 0.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
            photon_energy=150.0,
            work_function=4.0,
            mode="BE",
        )
        expected_binding = 150.0 - kinetic - 4.0
        np.testing.assert_allclose(binding, expected_binding)
        np.testing.assert_allclose(
            xps_binding_energy_axis(
                kinetic,
                photon_energy=150.0,
                work_function=4.0,
            ),
            expected_binding,
        )

        with self.assertRaises(ValueError):
            xps_binding_energy_axis(
                kinetic,
                photon_energy=-1.0,
                work_function=4.0,
            )
        with self.assertRaises(ValueError):
            xps_binding_energy_axis(
                kinetic,
                photon_energy=150.0,
                work_function=-1.0,
            )

    def test_metadata_number_finds_nested_values(self) -> None:
        attrs = {
            "elmitec_image_metadata": [
                {
                    "leem_parameters": {
                        "Start Voltage": {"value": 701.25, "units": "V"}
                    }
                }
            ],
            "user_metadata": {"hv": {"value": "125.5"}},
        }
        self.assertEqual(start_voltage_from_metadata(attrs), 701.25)
        self.assertEqual(metadata_number(attrs, ("hv",)), 125.5)


if __name__ == "__main__":
    unittest.main()
