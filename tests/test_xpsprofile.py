from __future__ import annotations

import unittest

import numpy as np

from pyathina.xpsprofile import (
    metadata_number,
    photon_energy_from_metadata,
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

        shifted = xps_kinetic_energy_axis(
            (4.0, 2.0),
            (14.0, 2.0),
            11,
            (0.0, 0.0),
            (10.0, 0.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
        )
        np.testing.assert_allclose(shifted, np.linspace(99.5, 104.5, 11))

        reversed_kinetic = xps_kinetic_energy_axis(
            (10.0, 2.0),
            (0.0, 2.0),
            11,
            (0.0, 0.0),
            (10.0, 0.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
        )
        np.testing.assert_allclose(reversed_kinetic, kinetic[::-1])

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

    def test_peak_energy_is_invariant_when_sampling_order_reverses(self) -> None:
        signal = np.array([1.0, 2.0, 4.0, 25.0, 5.0, 3.0, 1.0])
        kinetic = xps_kinetic_energy_axis(
            (2.0, 3.0),
            (8.0, 3.0),
            signal.size,
            (0.0, 3.0),
            (10.0, 3.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
        )
        reverse_kinetic = xps_kinetic_energy_axis(
            (8.0, 3.0),
            (2.0, 3.0),
            signal.size,
            (0.0, 3.0),
            (10.0, 3.0),
            start_voltage=100.0,
            energy_per_pixel=0.5,
        )
        peak_ke = float(kinetic[int(np.nanargmax(signal))])
        reverse_peak_ke = float(
            reverse_kinetic[int(np.nanargmax(signal[::-1]))]
        )
        self.assertAlmostEqual(reverse_peak_ke, peak_ke)

        binding = xps_binding_energy_axis(
            kinetic,
            photon_energy=150.0,
            work_function=4.0,
        )
        reverse_binding = xps_binding_energy_axis(
            reverse_kinetic,
            photon_energy=150.0,
            work_function=4.0,
        )
        peak_be = float(binding[int(np.nanargmax(signal))])
        reverse_peak_be = float(
            reverse_binding[int(np.nanargmax(signal[::-1]))]
        )
        self.assertAlmostEqual(reverse_peak_be, peak_be)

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

    def test_metadata_number_takes_the_value_of_the_layer(self) -> None:
        attrs = {
            "Start Voltage": {"value": [100.0, 101.0, 102.0], "units": "V"},
            "hv": np.array([90.0, 95.0, 99.0]),
            "EPP": [0.25, "eV/px"],  # not one for every layer
        }
        self.assertEqual(start_voltage_from_metadata(attrs, (2, 3)), 102.0)
        self.assertEqual(start_voltage_from_metadata(attrs), 100.0)
        self.assertEqual(photon_energy_from_metadata(attrs, (1, 3)), 95.0)
        self.assertEqual(metadata_number(attrs, ("EPP",), (1, 3)), 0.25)


if __name__ == "__main__":
    unittest.main()
