"""Fit maps: the model of a Peak fitting window fitted in every pixel gives,
in each pixel, what peak_fit.fit_model gives for that pixel's spectrum."""

from __future__ import annotations

import unittest

import numpy as np

from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina import xas_edges as xe

X = np.linspace(4.0, 21.0, 140)


def gaussian_component(name: str, position: float, height: float = 100.0) -> pf.Component:
    component = pf.Component(name=name, shape="gaussian")
    component.position.value = position
    component.height.value = height
    component.fwhm_g.value = 1.3
    return component


def two_peaks(background: str = "linear") -> pf.FitModel:
    model = pf.FitModel(
        components=[gaussian_component("C1", 10.0), gaussian_component("C2", 14.0, 60.0)],
        background=background,
        binding_energy=True,
    )
    model.fit_range = (5.0, 20.0)
    model.offset.value = 20.0
    model.slope.value = 0.5
    model.shirley.value = 0.02
    return model


def stack_of(model: pf.FitModel, settings: list[dict], *, noise: float = 0.5, seed: int = 0) -> np.ndarray:
    """Pixels (1 row) of the model with these heights, shifts and
    background values."""
    rng = np.random.default_rng(seed)
    columns = []
    for values in settings:
        pixel = model.copy()
        for component, height in zip(pixel.components, values.get("heights", ())):
            component.height.value = height
        for component, shift in zip(pixel.components, values.get("shifts", ())):
            component.position.value += shift
        pixel.offset.value = values.get("offset", pixel.offset.value)
        pixel.slope.value = values.get("slope", pixel.slope.value)
        columns.append(pf.evaluate(pixel, X).total + rng.normal(0.0, noise, X.size))
    return np.stack(columns, axis=-1)[:, None, :]


def fitted_area(result: pf.FitResult, uid: str) -> float:
    """The area the fit's table shows for a component (with its partner)."""
    return sum(row["area"] for row in pf.component_table(result.model) if row["component"] == uid)


class FitMapTests(unittest.TestCase):
    def compare_with_window_fits(self, model, stack, options, places=6) -> fm.FitMaps:
        maps = fm.fit_maps(model, X, stack, options)
        template = fm.pixel_template(model, options)
        for index in range(stack.shape[2]):
            result = pf.fit_model(template, X, stack[:, 0, index])
            for component in template.components:
                with self.subTest(pixel=index, component=component.name):
                    expected = fitted_area(result, component.uid)
                    self.assertAlmostEqual(
                        maps.maps[f"{component.name} area"][0, index] / expected, 1.0, places=places
                    )
            self.assertAlmostEqual(maps.maps["residual"][0, index], result.rse, places=4)
        return maps

    def test_heights_and_a_line_solved_together(self) -> None:
        model = two_peaks("linear")
        stack = stack_of(model, [
            {"heights": (100, 60)}, {"heights": (40, 90), "offset": 35, "slope": -0.2},
            {"heights": (10, 5), "offset": 12},
        ])
        maps = self.compare_with_window_fits(model, stack, fm.FitMapOptions(leave_out=0.0))
        self.assertTrue(maps.linear)
        share = maps.maps["C1 area %"][0] + maps.maps["C2 area %"][0]
        np.testing.assert_allclose(share, 100.0)
        self.assertNotIn("C1 position", maps.maps)

    def test_a_state_missing_in_a_pixel_has_no_negative_area(self) -> None:
        # Solved at once without bounds, a state missing there came out
        # negative (area % above 100); the window's fit keeps a height that
        # starts above 0 at 0 or more (hunt of 22 Dec).
        model = two_peaks("linear")
        stack = stack_of(model, [{"heights": (100, 60)}, {"heights": (100, -5)}, {"heights": (40, -2)}])
        options = fm.FitMapOptions(leave_out=0.0)
        maps = fm.fit_maps(model, X, stack, options)
        self.assertTrue(maps.linear)
        np.testing.assert_array_equal(maps.maps["C2 area"][0, 1:], 0.0)
        np.testing.assert_allclose(maps.maps["C1 area %"][0, 1:], 100.0)
        self.assertGreater(maps.maps["C2 area"][0, 0], 0.0)
        template = fm.pixel_template(model, options)
        for index in range(3):
            result = pf.fit_model(template, X, stack[:, 0, index])
            uid = model.components[0].uid
            self.assertAlmostEqual(maps.maps["C1 area"][0, index] / fitted_area(result, uid), 1.0, places=6)
            self.assertAlmostEqual(maps.maps["residual"][0, index], result.rse, places=4)

    def test_an_active_shirley_with_its_k_kept(self) -> None:
        model = two_peaks("shirley")
        stack = stack_of(model, [{"heights": (100, 60)}, {"heights": (30, 80)}])
        options = fm.FitMapOptions(background=False, leave_out=0.0)
        self.assertTrue(fm.is_linear(fm.pixel_template(model, options)))
        self.compare_with_window_fits(model, stack, options)
        # With k free it is no longer linear: each pixel is fitted.
        self.assertFalse(fm.is_linear(fm.pixel_template(model, fm.FitMapOptions())))

    def test_a_background_from_each_pixels_data(self) -> None:
        model = two_peaks("shirley_data")
        stack = stack_of(two_peaks("linear"), [{"heights": (100, 60)}, {"heights": (50, 20), "offset": 40}])
        self.compare_with_window_fits(model, stack, fm.FitMapOptions(leave_out=0.0), places=5)

    def test_a_mean_of_changing_camera_pixels_is_told(self) -> None:
        # Dark pixels missing near 14 raise the mean there: a line that none of the pixels has.
        model = two_peaks()
        spectrum = stack_of(model, [{"heights": (100.0, 0.0)}], noise=0.0)
        stack = np.concatenate([spectrum, spectrum + 300.0], axis=1).repeat(2, axis=2)
        options = fm.FitMapOptions(binning=2)
        self.assertEqual(fm.fit_maps(model, X, stack, options).remarks(), [])
        stack[np.abs(X - 14.0) < 0.6, 0, 0] = np.nan
        maps = fm.fit_maps(model, X, stack, options)
        self.assertGreater(maps.maps["C2 area"][0, 0], 10.0)
        self.assertEqual(maps.changing, 1)
        self.assertIn("not of the same camera pixels", maps.remarks()[0])
        stack[:, 0, 0] = np.nan  # never there: nothing changes
        self.assertEqual(fm.fit_maps(model, X, stack, options).changing, 0)

    def test_a_pixel_without_a_level_for_the_edge_steps(self) -> None:
        model = pf.FitModel(components=[gaussian_component("L3", 12.0, 3.0)], background="edge_steps")
        model.fit_range = (8.0, 16.0)
        model.edge_steps = xe.EdgeSteps(pre=5.0, edges=(11.5,), post=20.0, edge_set="k")
        y = xe.edge_step_curve(X, model.edge_steps, (1.0, 2.0)) + 3.0 * pf.gaussian(X, 12.0, 1.0, 1.3)
        stack = np.repeat(y[:, None, None], 3, axis=2)
        stack[X > 18.0, 0, 1] = np.nan  # not in the fit range, but the post-edge level is
        for free in (False, True):
            maps = fm.fit_maps(model, X, stack, fm.FitMapOptions(positions=free))
            area = maps.maps["L3 area"][0]
            np.testing.assert_allclose(area[[0, 2]], 3.0 * 1.3 * np.sqrt(np.pi / np.log(2.0)) / 2.0, rtol=1e-3)
            self.assertTrue(np.isnan(area[1]))
            self.assertEqual(maps.failed, 1)

    def test_edge_steps_through_each_pixels_levels(self) -> None:
        model = pf.FitModel(components=[gaussian_component("L3", 12.0, 3.0)], background="edge_steps")
        model.binding_energy = False
        model.fit_range = (6.0, 19.0)
        model.edge_steps = xe.EdgeSteps(pre=5.0, edges=(11.5,), post=20.0, edge_set="k")
        columns = []
        for level in (1.0, 2.5):
            steps = model.edge_steps.copy()
            curve = xe.edge_step_curve(X, steps, (0.2, 0.2 + level))
            columns.append(curve + level * pf.gaussian(X, 12.0, 3.0, 1.3))
        stack = np.stack(columns, axis=-1)[:, None, :]
        self.compare_with_window_fits(model, stack, fm.FitMapOptions(leave_out=0.0), places=5)

    def test_positions_within_their_window(self) -> None:
        model = two_peaks("linear")
        stack = stack_of(model, [
            {"shifts": (0.15, -0.1)}, {"shifts": (-0.2, 0.05)}, {"shifts": (0.6, 0.0)},
        ], noise=0.2)
        options = fm.FitMapOptions(positions=True, position_window=0.3, leave_out=0.0)
        maps = fm.fit_maps(model, X, stack, options)
        self.assertFalse(maps.linear)
        positions = maps.maps["C1 position"][0]
        np.testing.assert_allclose(positions[:2], [10.15, 9.8], atol=0.02)
        # It ran to the end of its window: no position (it stood there as a
        # measured 10.3), and it is counted.
        self.assertTrue(np.isnan(positions[2]))
        self.assertEqual(maps.at_end, 1)
        np.testing.assert_allclose(maps.maps["C2 position"][0, :2], [13.9, 14.05], atol=0.03)

    def test_a_pixel_many_times_brighter_than_the_window_s_spectrum(self) -> None:
        # Started 30 times too low, the line went to the edge of its window
        # and its area to 0; no pixel was counted as failed.
        model = two_peaks("linear")
        del model.components[1]
        model.components[0].position.value = 7.0
        factors = np.array([0.1, 1.0, 30.0, 100.0])
        clean = stack_of(model, [
            {"heights": (100.0 * f,), "offset": 20.0 * f, "slope": 0.5 * f, "shifts": (0.1,)} for f in factors
        ], noise=0.0)
        stack = clean + np.random.default_rng(3).normal(size=clean.shape) * np.ptp(clean, axis=0) * 0.005
        options = fm.FitMapOptions(positions=True, widths=True, leave_out=0.0)
        maps = fm.fit_maps(model, X, stack, options)
        np.testing.assert_allclose(maps.maps["C1 position"][0], 7.1, atol=0.02)
        # A Gaussian's area: height x FWHM x 1.0645.
        np.testing.assert_allclose(maps.maps["C1 area"][0] / factors, 100.0 * 1.3 * 1.0645, rtol=0.03)
        # The pixel as bright as the window's spectrum: that fit, bit for bit.
        fit = pf.fit_model(fm.pixel_template(model, options), X, stack[:, 0, 1], position_window=0.3)
        self.assertEqual(maps.maps["C1 position"][0, 1], fit.model.components[0].position.value)

    def test_dark_pixels_are_left_out(self) -> None:
        model = two_peaks("linear")
        stack = stack_of(model, [{"heights": (100, 60)}, {}, {}], noise=0.0)
        stack[:, 0, 1] = 0.5  # no sample
        stack[:, 0, 2] = np.nan  # no data
        maps = fm.fit_maps(model, X, stack, fm.FitMapOptions(leave_out=0.05))
        self.assertEqual(maps.kept[0].tolist(), [True, False, False])
        self.assertTrue(np.all(np.isnan(maps.maps["C1 area"][0, 1:])))

    def test_a_stack_of_negative_values_keeps_its_pixels(self) -> None:
        np.testing.assert_array_equal(
            fm.kept_pixels([-5.0, -1.0, np.nan], 0.05), [True, True, False]
        )
        np.testing.assert_array_equal(fm.kept_pixels([10.0, 0.2, 1.0], 0.05), [True, False, True])
        self.assertFalse(np.any(fm.kept_pixels([np.nan, np.nan], 0.05)))
        model = two_peaks("linear")
        stack = -stack_of(model, [{"heights": (100, 60)}, {}, {}], noise=0.0)
        maps = fm.fit_maps(model, X, stack, fm.FitMapOptions(leave_out=0.05))
        self.assertTrue(np.all(maps.kept))

    def test_binning_progress_and_cancel(self) -> None:
        model = two_peaks("linear")
        stack = stack_of(model, [{"heights": (100 - 10 * i, 60)} for i in range(8)]).reshape(X.size, 2, 4)
        steps = []
        maps = fm.fit_maps(
            model, X, stack, fm.FitMapOptions(binning=2, leave_out=0.0),
            progress=lambda done, total: steps.append((done, total)),
        )
        self.assertEqual(maps.maps["C1 area"].shape, (1, 2))
        self.assertEqual(steps[-1], (2, 2))
        block = stack[:, :, :2].mean(axis=(1, 2))
        result = pf.fit_model(fm.pixel_template(model, fm.FitMapOptions()), X, block)
        self.assertAlmostEqual(maps.maps["C1 area"][0, 0], fitted_area(result, model.components[0].uid), places=5)
        with self.assertRaises(InterruptedError):
            fm.fit_maps(model, X, stack, fm.FitMapOptions(positions=True), cancelled=lambda: True)

    def test_bad_input_is_explained(self) -> None:
        model = two_peaks("linear")
        stack = stack_of(model, [{}])
        with self.assertRaisesRegex(ValueError, "one energy per layer"):
            fm.fit_maps(model, X[:-1], stack)
        unfitted = model.copy()
        unfitted.fit_range = None
        with self.assertRaisesRegex(ValueError, "fit range"):
            fm.fit_maps(unfitted, X, stack)
        far = model.copy()
        far.fit_range = (100.0, 120.0)
        with self.assertRaisesRegex(ValueError, "fewer than three"):
            fm.fit_maps(far, X, stack)


class EnergiesAndFixedValuesTests(unittest.TestCase):
    def test_energies_that_do_not_determine_the_lines_are_refused(self) -> None:
        # One of many solutions was given, with a residual of 0 (1.80.2).
        model = two_peaks("linear")  # four free values
        flat = pf.evaluate(model, X).total[:, None, None]
        few = np.searchsorted(X, [8.0, 10.0, 14.0])
        with self.assertRaisesRegex(ValueError, "The 3 energies .* height of C1, C2: they are too few"):
            fm.fit_maps(model, X[few], flat[few], fm.FitMapOptions())
        # As many energies as free values determine them.
        few = np.searchsorted(X, [8.0, 10.0, 14.0, 18.0])
        maps = fm.fit_maps(model, X[few], flat[few], fm.FitMapOptions()).maps
        self.assertAlmostEqual(maps["C1 area %"][0, 0], 62.5, places=6)
        # No energy on C2: it was 0, and C1 100 %.
        beside = np.searchsorted(X, [6.0, 8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 18.5, 19.5])
        with self.assertRaisesRegex(ValueError, "height of C2"):
            fm.fit_maps(model, X[beside], flat[beside], fm.FitMapOptions())
        # Two lines at one place.
        model.components[1].position.value = 10.0
        with self.assertRaisesRegex(ValueError, "height of C1, C2"):
            fm.fit_maps(model, X, flat, fm.FitMapOptions())

    def test_energies_that_do_not_determine_free_positions_or_widths_are_refused(self) -> None:
        # One energy on the line: height and position cannot both be found.
        # The areas were 0.3 to 3 times the true ones, the residual as good
        # as that of a right fit.
        model = pf.FitModel(components=[gaussian_component("C1", 10.0)], background="constant")
        model.fit_range = (5.0, 20.0)
        model.components[0].fwhm_g.value = 1.2
        moving, widths = fm.FitMapOptions(positions=True), fm.FitMapOptions(widths=True)
        for energies, free, which in (
            ([5.0, 9.6, 13.0, 15.0, 20.0], moving, "height and position"),
            ([5.0, 10.0, 13.0, 15.0, 20.0], moving, "height and position"),  # at its very middle
            ([5.0, 7.5, 9.6, 13.0, 15.0, 20.0], moving, "height and position"),  # a millionth of it at 7.5
            ([5.0, 10.0, 13.0, 15.0, 20.0], widths, "width"),
            ([5.0, 9.4, 10.0, 10.6, 15.0, 20.0], moving, ""),
            ([5.0, 9.4, 10.0, 10.6, 15.0, 20.0], widths, ""),
            ([5.0, 9.6, 13.0, 15.0, 20.0], fm.FitMapOptions(), ""),
        ):
            with self.subTest(energies=energies, free=which or "determined"):
                x = np.array(energies)
                spectra = pf.evaluate(model, x).total[:, None, None]
                if which:
                    with self.assertRaisesRegex(ValueError, f"do not determine the {which} of C1: they are too few"):
                        fm.fit_maps(model, x, spectra, free)
                    continue
                height = float(model.components[0].height.value)
                area = height * 1.2 / (2.0 * np.sqrt(np.log(2.0) / np.pi))
                self.assertAlmostEqual(fm.fit_maps(model, x, spectra, free).maps["C1 area"][0, 0] / area, 1.0, places=4)

    def test_a_line_just_outside_the_fit_range_needs_an_energy_on_its_foot(self) -> None:
        # Less than a thousandth of its height is in the range. With no energy
        # on that foot its area was any number (2000 beside a true line of 140).
        model = two_peaks("linear")
        model.components[1].position.value = 22.1
        x = np.arange(5.0, 18.9, 0.25)
        with self.assertRaisesRegex(ValueError, "do not determine the height of C2: they are too few"):
            fm.fit_maps(model, x, pf.evaluate(model, x).total[:, None, None], fm.FitMapOptions())
        # With some the maps are made, as they were in 1.80.4.
        x = np.arange(5.0, 20.01, 0.25)
        for free in (fm.FitMapOptions(), fm.FitMapOptions(positions=True), fm.FitMapOptions(widths=True)):
            maps = fm.fit_maps(model, x, pf.evaluate(model, x).total[:, None, None], free).maps
            self.assertAlmostEqual(maps["C1 area %"][0, 0], 100.0, delta=0.1)

    def test_a_line_outside_the_fit_range_needs_no_energy(self) -> None:
        model = two_peaks("linear")
        flat = pf.evaluate(model, X).total[:, None, None]
        model.components[1].position.value = 90.0
        model.fit_range = (5.0, 12.0)
        maps = fm.fit_maps(model, X, flat, fm.FitMapOptions()).maps
        self.assertAlmostEqual(maps["C2 area %"][0, 0], 0.0, places=6)
        # Nor does its height count among the free values: three energies are enough.
        few = np.searchsorted(X, [8.0, 10.0, 11.0])
        flat = pf.evaluate(model, X).total[:, None, None]
        few_maps, maps = (fm.fit_maps(model, X[of], flat[of], fm.FitMapOptions()).maps for of in (few, slice(None)))
        self.assertAlmostEqual(few_maps["C1 area"][0, 0] / maps["C1 area"][0, 0], 1.0, places=6)

    def test_what_is_fixed_in_the_window_stays_so_in_every_pixel(self) -> None:
        model = two_peaks("linear")
        second = model.components[1]
        second.position.fixed = second.fwhm_g.fixed = model.slope.fixed = True
        stack = stack_of(model, [{"shifts": (0.1, 0.1), "slope": 0.9}] * 2)
        options = fm.FitMapOptions(positions=True, widths=True, leave_out=0.0)
        template = fm.pixel_template(model, options)
        first = template.components[0]
        self.assertFalse(first.position.fixed or first.fwhm_g.fixed or template.offset.fixed)
        self.assertTrue(template.slope.fixed)
        maps = fm.fit_maps(model, X, stack, options).maps
        np.testing.assert_array_equal(maps["C2 position"], second.position.value)
        self.assertTrue(np.all(maps["C1 position"] != first.position.value))


if __name__ == "__main__":
    unittest.main()


class EmptyPointsTests(unittest.TestCase):
    """Heights and background free are solved for all pixels at once: one
    NaN among a pixel's energies made all its maps NaN, a layer of NaN made
    every pixel NaN, and the count said all were fitted (hunt of 19 Dec)."""

    def setUp(self) -> None:
        self.x = np.linspace(700.0, 720.0, 41)
        self.heights = (100.0, 200.0, 300.0, 400.0)
        self.stack = np.empty((self.x.size, 2, 2))
        for index, height in enumerate(self.heights):
            self.stack[:, index // 2, index % 2] = pf.gaussian(self.x, 710.0, height, 2.0) + 50.0 + 0.5 * (self.x - 700.0)
        model = pf.FitModel(background="linear", fit_range=(700.0, 720.0))
        model.components = [
            pf.Component(name="A", shape="gaussian", position=pf.Parameter(710.0), height=pf.Parameter(100.0), fwhm_g=pf.Parameter(2.0))
        ]
        self.model = pf.fit_model(model, self.x, self.stack[:, 0, 0]).model
        # The area of a Gaussian of height h and width w: h w √(π / 4 ln 2).
        self.areas = np.array(self.heights) * 2.0 * np.sqrt(np.pi / (4.0 * np.log(2.0)))

    def test_a_pixel_missing_one_energy_is_fitted_from_the_others(self) -> None:
        self.stack[3, 0, 1] = np.nan
        maps = fm.fit_maps(self.model, self.x, self.stack, fm.FitMapOptions())
        self.assertTrue(maps.linear)
        np.testing.assert_allclose(maps.maps["A area"].ravel(), self.areas, rtol=1e-6)
        self.assertEqual(maps.failed, 0)
        self.assertTrue(np.all(np.isfinite(maps.maps["residual"])))

    def test_a_layer_without_values_leaves_the_other_layers_to_fit(self) -> None:
        self.stack[3] = np.nan
        maps = fm.fit_maps(self.model, self.x, self.stack, fm.FitMapOptions())
        np.testing.assert_allclose(maps.maps["A area"].ravel(), self.areas, rtol=1e-6)

    def test_too_few_points_left_are_counted_not_called_fitted(self) -> None:
        self.stack[2:, 1, 1] = np.nan  # two energies left in one pixel
        maps = fm.fit_maps(self.model, self.x, self.stack, fm.FitMapOptions())
        self.assertEqual(maps.failed, 1)
        self.assertTrue(np.isnan(maps.maps["A area"][1, 1]))
        self.assertTrue(np.isnan(maps.maps["A position"][1, 1]) if "A position" in maps.maps else True)
        np.testing.assert_allclose(maps.maps["A area"].ravel()[:3], self.areas[:3], rtol=1e-6)
