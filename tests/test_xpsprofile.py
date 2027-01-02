from __future__ import annotations

import unittest

import numpy as np

from pyathina.chunks import combine_stacks, split_chunks
from pyathina.image_operations import (
    average_stack,
    bin_stack,
    resample_stack,
    reverse_stack,
    rotate_axes,
    rotate_stack,
    turned_note,
)
from pyathina.models import ImageStack
from pyathina.profile_sampling import sample_xps_profile_from_points
from pyathina.xpsprofile import (
    XPSScale,
    energy_per_pixel_from_metadata,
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


class NumbersOfTheLayersTests(unittest.TestCase):
    """The start voltages and photon energies of a stack stay with their
    layers, in each of the forms in which metadata can have them."""

    HV, STV = [700.0, 710.0, 720.0, 730.0], [10.0, 11.0, 12.0, 13.0]

    @staticmethod
    def stack(layers, name="Fe", **attrs) -> ImageStack:
        layers = np.asarray(layers, dtype=float)
        stack = ImageStack(np.broadcast_to(layers[:, None, None], (len(layers), 6, 8)).copy(), name=name)
        stack.data_array.attrs.update(attrs)
        return stack

    @staticmethod
    def energies(stack, read=photon_energy_from_metadata) -> list:
        return [read(stack.data_array.attrs, (layer, stack.n_images)) for layer in range(stack.n_images)]

    def test_turned_round_or_resampled(self) -> None:
        for form in (lambda v: {"value": v}, list, tuple, np.array, lambda v: {"data": v}, lambda v: {"Value": v}):
            stack = self.stack(range(4), hv=form(self.HV), STV=form(self.STV), EPP=0.02)
            with self.subTest(form=type(form(self.HV))):
                back = reverse_stack(stack, source_name="Fe")
                self.assertEqual(self.energies(back), self.HV[::-1])
                self.assertEqual(self.energies(back, start_voltage_from_metadata), self.STV[::-1])
                between = resample_stack(stack, (7, 6, 8), source_name="Fe")
                self.assertEqual(set(self.energies(between)), {None})
                wider = resample_stack(stack, (4, 11, 8), source_name="Fe")
                self.assertEqual(self.energies(wider), self.HV)

    def test_a_number_and_its_unit_is_no_list(self) -> None:
        stack = self.stack(range(2), hv=[0.7, "keV"])
        self.assertEqual(self.energies(reverse_stack(stack, source_name="Fe")), self.energies(stack))

    def test_an_average_over_layers_that_record_none(self) -> None:
        units = ["eV", "eV", None, None]
        for values, pairs in (([700.0, 701.0, None, None], [700.5, None]), ([700.0, 700.0, None, 702.0], [700.0, None])):
            stack = self.stack(range(4), hv={"value": values, "units": units})
            with self.subTest(values=values):
                self.assertEqual(self.energies(average_stack(stack)), [None])
                self.assertEqual(self.energies(average_stack(reverse_stack(stack, source_name="Fe"))), [None])
                binned = bin_stack(stack, (2, 1, 1), source_name="Fe")
                self.assertEqual(self.energies(binned), pairs)

    def test_an_average_over_different_units(self) -> None:
        # No mean is made of them, but of those in one unit: the first image's,
        # unless one records none.
        nan = float("nan")
        for values, units, first in (
            ([700.0, 0.71, 720.0], ["eV", "keV", "eV"], 700.0), ([0.7, 710.0, 720.0], ["keV", "eV", "eV"], 700.0),
            ([700.0, 0.7, 700.0], ["eV", "keV", "eV"], 700.0), ([700.0, 710.0, 720.0], ["eV"] * 3, 710.0),
            ([700.0, 0.71, None], ["eV", "keV", "eV"], None), ([700.0, 0.71, nan], ["eV", "keV", "eV"], None),
        ):
            stack = self.stack(range(3), hv={"value": values, "units": units})
            with self.subTest(values=values):
                self.assertEqual(self.energies(average_stack(stack)), [first])
                self.assertEqual(self.energies(bin_stack(stack, (3, 1, 1), source_name="Fe")), [first])

    def test_values_in_ev_and_kev(self) -> None:
        stack = self.stack(range(4), hv={"value": [700.0, 700.0, 0.71, 0.71], "units": ["eV", "eV", "keV", "keV"]})
        np.testing.assert_allclose(self.energies(bin_stack(stack, (2, 1, 1), source_name="Fe")), [700.0, 710.0])

    def test_a_series_scanned_to_and_fro(self) -> None:
        def scan(energies, falling):
            stack = self.stack(energies, hv={"value": list(energies), "units": "eV"})
            z = stack.data_array.coords["z"]
            values = np.arange(600.0, 603.0)[::-1 if falling else 1]
            z = z.copy(data=values)
            z.attrs.update(long_name="Kinetic energy", units="eV")
            return ImageStack.from_xarray(stack.data_array.assign_coords(z=z), name="Fe")

        up = [700.0, 710.0, 720.0]
        joined = combine_stacks([scan(up, False), scan(up[::-1], True)], name="series")
        for part in split_chunks(joined):
            self.assertEqual(self.energies(part), up)
            np.testing.assert_allclose(part.data[:, 0, 0], up)
        joined = combine_stacks([scan(up, False), scan(up, True)], name="series")
        self.assertEqual(self.energies(split_chunks(joined)[1]), [None] * 3)


class TurnedCalibrationTests(unittest.TestCase):
    """The energies belong to the detector: an image that is turned, binned or
    resampled has the same spectrum at the same places."""

    def image(self, spacing=1.0, **attrs) -> ImageStack:
        data = np.broadcast_to(np.arange(41.0), (1, 41, 41)).copy()
        image = ImageStack(data, name="lines").with_linear_axis_ranges(
            x_range=(0.0, 40.0 * spacing), y_range=(0.0, 40.0), axis_units={"x": "µm", "y": "µm"}
        )
        image.data_array.attrs.update({"EPP": 0.1, "STV": 100.0, **attrs})
        return image

    def spectrum(self, image, low, high, start, end):
        """The energies and values along ``start`` to ``end`` with the markers
        at ``low`` and ``high``, all in the units of the axes."""
        epp = energy_per_pixel_from_metadata(image.data_array.attrs, *image.physical_line_to_pixel(low, high))
        scale = XPSScale(low, high, 100.0, epp, photon_energy=0.0, work_function=0.0)
        profile = sample_xps_profile_from_points(image, 0, start, end, width_px=1, scale=scale)
        return profile.kinetic_energy, profile.profile

    def test_a_quarter_turn_of_pixels_that_are_not_square(self) -> None:
        for spacing in (1.0, 2.0, 0.5):
            image = self.image(spacing)
            for angle in (0.0, 90.0, -90.0, 180.0):
                turned = rotate_stack(image, angle)
                # Where the columns 14 and 26 lie now, in the middle of the image.
                places = []
                for column in (14.0, 26.0):
                    rows, columns = np.nonzero(np.isclose(turned.data[0], column))
                    middle = len(rows) // 2
                    places.append((turned.x_coords[columns[middle]], turned.y_coords[rows[middle]]))
                with self.subTest(spacing=spacing, angle=angle):
                    energy, values = self.spectrum(turned, *places, *places)
                    np.testing.assert_allclose(energy[[0, -1]], [99.4, 100.6], atol=1e-9)
                    np.testing.assert_allclose(values[[0, -1]], [14.0, 26.0], atol=1e-9)

    def test_other_angles(self) -> None:
        square = rotate_stack(self.image(), 30.0)
        self.assertEqual(square.data_array.attrs["EPP"], 0.1)
        self.assertEqual(turned_note(self.image(), square), "")
        image = self.image(2.0)
        turned = rotate_stack(image, 30.0)
        self.assertNotIn("EPP", turned.data_array.attrs)
        self.assertIn("energy per pixel is not kept", turned_note(image, turned))
        # 50 µm on 201 and on 200 pixels: kept, as nobody can see the difference.
        image = self.image(1.005)
        self.assertEqual(rotate_stack(image, 5.0).data_array.attrs["EPP"], 0.1)
        # As wide as high in the units because the image was binned: no doubt.
        binned = bin_stack(self.image(), (1, 1, 2), source_name="lines")
        turned = rotate_stack(binned, 30.0)
        self.assertEqual(turned_note(binned, turned), "")

    def test_a_line_askew_to_the_markers(self) -> None:
        image = self.image()
        markers, line = ((14.0, 10.0), (26.0, 30.0)), ((8.0, 8.0), (32.0, 20.0))
        expected, _values = self.spectrum(image, *markers, *line)
        for name, changed in (
            ("binned along x", bin_stack(image, (1, 1, 2), source_name="lines")),
            ("binned along y", bin_stack(image, (1, 2, 1), source_name="lines")),
            ("resampled", resample_stack(image, (1, 41, 81), source_name="lines")),
        ):
            with self.subTest(name):
                found, _values = self.spectrum(changed, *markers, *line)
                np.testing.assert_allclose(found[[0, -1]], expected[[0, -1]], atol=1e-9)
        # Of athina until 1.81.7, which did not note the shape of the pixels.
        for form in (0.1, {"value": 0.1, "units": "eV/px"}, {"value": [0.1]}, [0.1]):
            image.data_array.attrs["EPP"] = form
            old = bin_stack(image, (1, 1, 2), source_name="lines")
            del old.data_array.attrs["Pixel width to height"]
            for name, changed in (("before", old), ("and now", bin_stack(old, (1, 2, 1), source_name="lines"))):
                with self.subTest("binned", name=name, form=form):
                    found, _values = self.spectrum(changed, *markers, *line)
                    np.testing.assert_allclose(found[[0, -1]], expected[[0, -1]], atol=1e-9)
        turned = rotate_axes(bin_stack(image, (1, 1, 2), source_name="lines"), "YXZ")
        found, _values = self.spectrum(turned, *(one[::-1] for one in (*markers, *line)))
        np.testing.assert_allclose(found[[0, -1]], expected[[0, -1]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
