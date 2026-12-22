"""Angles to k. The check that is exact: a dataset whose values are an angle
(or the photon energy) must hold, at each k of the result, the angle that k
came from, since a linear lookup of a linear function is exact."""

from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.k_conversion import K_PER_ROOT_EV, KSettings, convert, k_extent, kinetic_energy
from pyathina.models import ImageStack

ENERGY = np.linspace(40.0, 46.0, 7)  # layers
THETA = np.linspace(-14.0, 16.0, 31)  # x, degrees
TILT = np.linspace(-9.0, 12.0, 22)  # y, degrees


def stack_of(values, x=THETA, y=TILT, z=ENERGY, units=("deg", "deg", "eV")) -> ImageStack:
    da = xr.DataArray(values, dims=("z", "y", "x"), coords={"z": z, "y": y, "x": x})
    for axis, unit in zip("xyz", units):
        da.coords[axis].attrs["units"] = unit
    return ImageStack.from_xarray(da, name="scan")


def grids(x=THETA, y=TILT, z=ENERGY):
    return np.meshgrid(z, y, x, indexing="ij")


class ConstantsTests(unittest.TestCase):
    def test_the_constant_and_the_kinetic_energy(self) -> None:
        self.assertAlmostEqual(K_PER_ROOT_EV, 0.5123167, places=7)
        np.testing.assert_allclose(kinetic_energy([44.0], "kinetic"), [44.0])
        np.testing.assert_allclose(kinetic_energy([1.5], "binding", 50.0, 4.5), [44.0])
        np.testing.assert_allclose(kinetic_energy([-1.5], "fermi", 50.0, 4.5), [44.0])


class OneAngleTests(unittest.TestCase):
    def test_each_k_holds_the_angle_it_came_from(self) -> None:
        _e, _tilt, theta = grids()
        zero = 1.5
        result = convert(stack_of(theta), KSettings("z", "x", angle_zero=zero))
        k = result.x_coords
        self.assertEqual(result.data.shape, (7, 22, 31))
        self.assertEqual(result.axis_units("x"), "1/Å")
        self.assertEqual(result.data_array.coords["x"].attrs["long_name"], "kx")
        np.testing.assert_array_equal(result.y_coords, TILT)  # the other axes stay
        np.testing.assert_array_equal(result.z_coords, ENERGY)
        for layer, e_kin in enumerate(ENERGY):
            with np.errstate(invalid="ignore"):
                expected = np.degrees(np.arcsin(k / (K_PER_ROOT_EV * np.sqrt(e_kin)))) + zero
            inside = (expected >= THETA[0]) & (expected <= THETA[-1])
            np.testing.assert_allclose(result.data[layer, 3, inside], expected[inside], atol=1e-9)
            self.assertTrue(np.all(np.isnan(result.data[layer, 3, ~inside])))  # beyond the angles measured
        # The k range is that of the highest energy; lower energies reach less far.
        reach = K_PER_ROOT_EV * np.sqrt(46.0) * np.sin(np.radians([THETA[0] - zero, THETA[-1] - zero]))
        np.testing.assert_allclose(k[[0, -1]], reach)
        self.assertTrue(np.isnan(result.data[0, 0, 0]) and np.isfinite(result.data[-1, 0, 0]))

    def test_binding_energies_radians_a_falling_axis_and_another_place(self) -> None:
        binding = np.linspace(0.0, 2.0, 5)  # along y now
        theta = np.radians(np.linspace(12.0, -10.0, 23))  # falling, in radians, along the layers
        values = np.broadcast_to(theta[:, None, None], (23, 5, 4)).copy()
        stack = stack_of(values, x=np.arange(4.0), y=binding, z=theta, units=("", "eV", "rad"))
        result = convert(stack, KSettings("y", "z", energy_kind="binding", photon_energy=60.0, work_function=4.4, points=40))
        self.assertEqual(result.data.shape, (40, 5, 4))
        self.assertEqual(result.data_array.coords["z"].attrs["long_name"], "k")
        for row, e_b in enumerate(binding):
            root = K_PER_ROOT_EV * np.sqrt(60.0 - 4.4 - e_b)
            with np.errstate(invalid="ignore"):
                expected = np.arcsin(result.z_coords / root)
            inside = (expected >= theta.min()) & (expected <= theta.max())
            np.testing.assert_allclose(result.data[inside, row, 2], expected[inside], atol=1e-12)

    def test_a_band_keeps_its_place_in_k(self) -> None:
        # A feature at k = 0.8 1/Å at every energy: a curved line in angle,
        # a straight one after the conversion.
        theta = np.linspace(-20.0, 20.0, 401)
        energy = np.linspace(20.0, 60.0, 9)
        k_of = K_PER_ROOT_EV * np.sqrt(energy)[:, None] * np.sin(np.radians(theta))[None, :]
        values = np.exp(-(((k_of - 0.8) / 0.05) ** 2))[:, None, :] * np.ones((1, 2, 1))
        result = convert(stack_of(values, x=theta, y=np.arange(2.0), z=energy), KSettings("z", "x", points=801))
        for layer in range(energy.size):
            line = np.nan_to_num(result.data[layer, 0])
            if line.max() > 0.9:
                self.assertAlmostEqual(result.x_coords[int(np.argmax(line))], 0.8, delta=0.004)


class TwoAxesTests(unittest.TestCase):
    def test_two_angles_tilt_and_deflector(self) -> None:
        # The forward formulas as erlabpy has them at zero offsets (signs
        # aside): a tilt about the slit, k_slit = k sin α and k_across =
        # k cos α sin β; a deflector (Ishida and Shin 2018), k α sinc η and
        # k β sinc η with η = √(α² + β²). At the angles found for a k, they
        # must give that k back.
        def forward(alpha, beta, geometry):
            if geometry == "tilt":
                return np.sin(alpha), np.cos(alpha) * np.sin(beta)
            eta = np.hypot(alpha, beta)
            sinc = np.where(eta > 0, np.sin(eta) / np.where(eta > 0, eta, 1.0), 1.0)
            return alpha * sinc, beta * sinc

        _e, tilt, theta = grids()
        for geometry in ("tilt", "deflector"):
            settings = KSettings("z", "x", second="angle", second_axis="y", angle_zero=0.5, second_zero=-1.0, geometry=geometry)
            of_theta, of_tilt = convert(stack_of(theta), settings), convert(stack_of(tilt), settings)
            self.assertEqual(of_theta.data_array.coords["x"].attrs["long_name"], "kx")
            self.assertEqual(of_theta.data_array.coords["y"].attrs["long_name"], "ky")
            k1, k2 = np.meshgrid(of_theta.x_coords, of_theta.y_coords)
            for layer in (0, 3, 6):
                root = K_PER_ROOT_EV * np.sqrt(ENERGY[layer])
                alpha = np.radians(of_theta.data[layer] - 0.5)
                beta = np.radians(of_tilt.data[layer] + 1.0)
                inside = np.isfinite(alpha) & np.isfinite(beta)
                with self.subTest(geometry=geometry, layer=layer):
                    self.assertGreater(inside.sum(), 300)
                    u1, u2 = forward(alpha[inside], beta[inside], geometry)
                    np.testing.assert_allclose(root * u1, k1[inside], atol=1e-9)
                    np.testing.assert_allclose(root * u2, k2[inside], atol=1e-9)
            # The k axes reach as far as the highest energy takes the angles.
            root = K_PER_ROOT_EV * np.sqrt(ENERGY[-1])
            a, b = np.meshgrid(np.radians(THETA - 0.5), np.radians(TILT + 1.0))
            u1, u2 = forward(a, b, geometry)
            np.testing.assert_allclose(of_theta.x_coords[[0, -1]], root * np.array([u1.min(), u1.max()]))
            np.testing.assert_allclose(of_theta.y_coords[[0, -1]], root * np.array([u2.min(), u2.max()]))

    def test_all_that_was_measured_is_on_the_axes(self) -> None:
        # Angles on one side of normal emission: the lowest energy holds the
        # smallest k. (Both ends came from the highest energy: 23 % of a
        # 60 eV row was cut off.)
        theta = np.linspace(20.0, 50.0, 31)
        tilt = np.linspace(5.0, 20.0, 16)
        energy = np.linspace(60.0, 100.0, 5)
        values = np.ones((5, 16, 31))
        for geometry in ("tilt", "deflector"):
            settings = KSettings("z", "x", second="angle", second_axis="y", geometry=geometry)
            result = convert(stack_of(values, x=theta, y=tilt, z=energy), settings)
            a, b = np.meshgrid(np.radians(theta), np.radians(tilt))
            if geometry == "tilt":
                u1, u2 = np.sin(a), np.cos(a) * np.sin(b)
            else:
                eta = np.hypot(a, b)
                u1, u2 = a * np.sin(eta) / eta, b * np.sin(eta) / eta
            low, high = K_PER_ROOT_EV * np.sqrt(60.0), K_PER_ROOT_EV * np.sqrt(100.0)
            with self.subTest(geometry=geometry):
                np.testing.assert_allclose(result.x_coords[[0, -1]], [low * u1.min(), high * u1.max()])
                np.testing.assert_allclose(result.y_coords[[0, -1]], [low * u2.min(), high * u2.max()])
                # The 60 eV row has values below the smallest k of 100 eV.
                below = result.x_coords < high * u1.min()
                self.assertTrue(below.any() and np.isfinite(result.data[0][:, below]).any())

    def test_energy_axes_in_mev_and_normal_emission_on_a_radian_axis(self) -> None:
        theta = np.linspace(-15.0, 15.0, 31)
        values = np.ones((4, 2, 31))
        in_ev = stack_of(values, x=theta, y=np.arange(2.0), z=np.linspace(-0.010, 0.005, 4))
        in_mev = stack_of(values, x=theta, y=np.arange(2.0), z=np.linspace(-10.0, 5.0, 4), units=("deg", "", "meV"))
        settings = KSettings("z", "x", energy_kind="fermi", photon_energy=21.2, work_function=4.5)
        expected = K_PER_ROOT_EV * np.sqrt(21.2 - 4.5 + 0.005) * np.sin(np.radians(15.0))
        for stack in (in_ev, in_mev):  # meV were read as eV: kinetic energies 6.7 to 21.7 eV
            np.testing.assert_allclose(convert(stack, settings).x_coords[[0, -1]], [-expected, expected])
            np.testing.assert_allclose(k_extent(stack, settings)["kinetic_eV"], (16.69, 16.705))
        # Normal emission is asked in degrees, also of an axis in radians
        # (0.5° was taken off as 0.5 rad).
        in_rad = stack_of(values, x=np.radians(theta), y=np.arange(2.0), z=np.linspace(40.0, 44.0, 4), units=("rad", "", "eV"))
        in_deg = stack_of(values, x=theta, y=np.arange(2.0), z=np.linspace(40.0, 44.0, 4))
        shifted = KSettings("z", "x", angle_zero=0.5)
        np.testing.assert_allclose(convert(in_rad, shifted).x_coords, convert(in_deg, shifted).x_coords)
        np.testing.assert_allclose(k_extent(in_rad, shifted)["angles_deg"], (-15.5, 14.5))

    def test_layers_of_k_drop_the_names_of_the_source_layers(self) -> None:
        tilt = np.linspace(-10.0, 10.0, 5)
        values = np.ones((5, 4, 31))
        stack = stack_of(values, x=THETA, y=np.linspace(40.0, 43.0, 4), z=tilt, units=("deg", "eV", "deg"))
        stack.data_array.attrs["elmitec_image_metadata"] = [{"file": f"scan_{i}.dat"} for i in range(5)]
        along_layers = convert(stack, KSettings("y", "x", second="angle", second_axis="z"))
        self.assertNotIn("elmitec_image_metadata", along_layers.data_array.attrs)
        in_the_image = convert(stack, KSettings("y", "x"))  # the layers stay what they were
        self.assertEqual(in_the_image.data_array.attrs["elmitec_image_metadata"][0], {"file": "scan_0.dat"})

    def test_a_da30_map_reaches_about_one_inverse_angstrom(self) -> None:
        # The user's map (2026-12-19): ThetaX −18.4° to 18.6°, ThetaY ±15°,
        # 62.4 to 66.1 eV kinetic: k to about ±1.3 and ±1.07 1/Å.
        theta_x = np.linspace(-18.378, 18.571, 40)
        theta_y = np.linspace(-15.0, 15.0, 31)
        energy = np.linspace(62.42, 66.09, 4)
        values = np.ones((4, 31, 40))
        settings = KSettings("z", "x", second="angle", second_axis="y", geometry="deflector")
        result = convert(stack_of(values, x=theta_x, y=theta_y, z=energy), settings)
        # At β = 0 the deflector form is k sin α: 4.1649 Å⁻¹ × sin of the end angles.
        np.testing.assert_allclose(result.x_coords[[0, -1]], [-1.3131, 1.3264], atol=2e-4)
        np.testing.assert_allclose(result.y_coords[[0, -1]], [-1.0780, 1.0780], atol=2e-4)
        extent = k_extent(stack_of(values, x=theta_x, y=theta_y, z=energy), settings)
        np.testing.assert_allclose(extent["angles_deg"], (-18.378, 18.571))
        np.testing.assert_allclose(extent["k"], 4.1649 * np.sin(np.radians([-18.378, 18.571])), atol=1e-3)
        # The same numbers read as if they were already small: what a wrong
        # axis gives, and what the dialog now shows before converting.
        small = k_extent(stack_of(values, x=theta_x / 10.0, y=theta_y, z=energy), settings)
        self.assertLess(small["k"][1], 0.14)

    def test_what_the_dialog_reads_is_the_range_of_the_result(self) -> None:
        # Angles 20° to 50°, one side of normal emission, 60 to 100 eV: the
        # smallest k is at the lowest energy, K √60 sin 20° (it said the
        # one at 100 eV, K √100 sin 20°), the largest K √100 sin 50°.
        stack = stack_of(np.ones((1, 41, 61)), x=np.linspace(20.0, 50.0, 61), y=np.linspace(60.0, 100.0, 41), z=[0.0],
                         units=("deg", "eV", ""))
        settings = KSettings("y", "x")
        expected = (K_PER_ROOT_EV * np.sqrt(60.0) * np.sin(np.radians(20.0)), K_PER_ROOT_EV * 10.0 * np.sin(np.radians(50.0)))
        np.testing.assert_allclose(k_extent(stack, settings)["k"], expected)
        np.testing.assert_allclose(convert(stack, settings).x_coords[[0, -1]], expected)

    def test_kz_from_a_photon_energy_scan(self) -> None:
        photon = np.linspace(60.0, 120.0, 31)  # y
        binding = np.linspace(0.0, 1.5, 4)  # layers
        _b, hv, theta = grids(y=photon, z=binding)
        settings = KSettings(
            "z", "x", energy_kind="binding", work_function=4.5, second="photon", second_axis="y",
            inner_potential=12.0, points=60, second_points=50,
        )
        units = ("deg", "eV", "eV")
        of_theta = convert(stack_of(theta, y=photon, z=binding, units=units), settings)
        of_photon = convert(stack_of(hv, y=photon, z=binding, units=units), settings)
        self.assertEqual(of_theta.data.shape, (4, 50, 60))
        self.assertEqual(of_theta.data_array.coords["y"].attrs["long_name"], "kz")
        k_par, k_z = np.meshgrid(of_theta.x_coords, of_theta.y_coords)
        for layer, e_b in enumerate(binding):
            # Forward, from the definitions: for the (θ, hν) found at a k,
            # k∥ = K √E sin θ and kz = K √(E cos² θ + V₀) must give that k.
            found_theta, found_photon = np.radians(of_theta.data[layer]), of_photon.data[layer]
            inside = np.isfinite(found_theta) & np.isfinite(found_photon)
            self.assertGreater(inside.sum(), 500)
            e_kin = found_photon[inside] - 4.5 - e_b
            np.testing.assert_allclose(K_PER_ROOT_EV * np.sqrt(e_kin) * np.sin(found_theta[inside]), k_par[inside], atol=1e-9)
            np.testing.assert_allclose(
                K_PER_ROOT_EV * np.sqrt(e_kin * np.cos(found_theta[inside]) ** 2 + 12.0), k_z[inside], atol=1e-9
            )

    def test_what_is_refused(self) -> None:
        _e, _tilt, theta = grids()
        stack = stack_of(theta)
        cases = (
            KSettings("z", "z"),  # one axis for two things
            KSettings("z", "x", second="photon", second_axis="y"),  # kz of kinetic energies
            KSettings("z", "x", energy_kind="binding", photon_energy=30.0),  # no kinetic energy left
            KSettings("z", "x", angle_zero=-80.0),  # beyond 90°
        )
        for settings in cases:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                convert(stack, settings)
        with self.assertRaises(ValueError):
            convert(stack_of(theta * (1 + 1j)), KSettings("z", "x"))


if __name__ == "__main__":
    unittest.main()
