"""The magnetization map (pyathina.magnetization_map) of XMCD images whose
magnetization is known (tests.magnetic_sample), and its command."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from scipy import ndimage

from pyathina import magnetization_map as mm
from pyathina.direction_maps import SIZE, directions_on_image, is_direction_map, mark_of, place_note
from pyathina.experiment import Experiment
from pyathina.history_macro import NothingToWrite, Words, tried, written
from pyathina.image_frame import turn_left
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, is_angle_map
from pyathina.macros import MacroFile, names_for
from pyathina.project_io import _from_json_value, _json_value
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from tests.magnetic_sample import SIGNAL, apart, film, quarters, stack_of, xmcd_images

FIVE, FOUR, THREE = (0.0, 72.0, 144.0, 216.0, 288.0), (0.0, 90.0, 180.0, 270.0), (0.0, 120.0, 240.0)


def solved(images, directions=FIVE, **given) -> mm.MagnetizationMap:
    return mm.magnetization_map(stack_of(images), mm.Settings(tuple(directions), **given))


def scatter(values) -> float:
    return float(np.sqrt(np.nanmean(np.asarray(values, dtype=float) ** 2)))


class FitTests(unittest.TestCase):
    def test_every_direction_from_any_directions_of_the_light(self) -> None:
        m = film(quarters(), size=0.8, out=0.4)
        for directions in (
            THREE, FOUR, FIVE, (30.0, -42.0, -114.0, -186.0, -258.0), (10.0, 35.0, 110.0, 250.0),  # uneven
            (0.0, 100.0, 200.0, 300.0, 400.0, 500.0),  # more than one turn
            (0.0, 0.0, 120.0, 120.0, 240.0, 0.0),  # some of them twice
        ):
            for along in (True, False):
                for grazing in (16.0, 45.0):
                    with self.subTest(directions=directions, along=along, grazing=grazing):
                        images = xmcd_images(directions, m, grazing=grazing, along=along, noise=0.0)
                        result = solved(images, directions, along=along, grazing=grazing)
                        self.assertLess(np.max(np.abs(apart(result.angle, quarters()))), 0.01)
                        np.testing.assert_allclose(result.in_plane, 0.8 * SIGNAL, rtol=1e-4)
                        np.testing.assert_allclose(result.out, 0.4 * SIGNAL, rtol=1e-4)  # plus: out of the surface
        # The other choice turns every arrow round, and up into down.
        other = solved(images, directions, along=True, grazing=45.0)
        self.assertLess(np.max(np.abs(apart(other.angle, quarters(190.0)))), 0.01)
        np.testing.assert_allclose(other.out, -0.4 * SIGNAL, rtol=1e-4)

    def test_it_is_the_least_squares_solution(self) -> None:
        directions = (10.0, 35.0, 110.0, 250.0, 251.0)
        images = xmcd_images(directions, film(quarters(), out=0.2), noise=0.01)
        result = solved(images, directions, worst=180.0)
        phi, g = np.radians(directions), np.radians(16.0)
        design = np.column_stack([np.cos(g) * np.cos(phi), np.cos(g) * np.sin(phi), np.full(5, -np.sin(g))])
        mx, my, mz = np.linalg.lstsq(design, images.reshape(5, -1).astype(float), rcond=None)[0].reshape(3, 96, 96)
        known = np.isfinite(result.angle)
        self.assertLess(np.max(np.abs(apart(result.angle, np.degrees(np.arctan2(my, mx))))[known]), 0.01)
        np.testing.assert_allclose(result.in_plane, np.hypot(mx, my), atol=1e-6)
        np.testing.assert_allclose(result.out, mz, atol=2e-6)

    def test_the_told_errors_are_those_there_are(self) -> None:
        m, side = film(quarters(size=192), out=0.3, shape=(192, 192)), np.linspace(0.6, 1.8, 192)
        cases = {
            "four": (FOUR, 0.004, 0.0), "five": (FIVE, 0.004, 0.0),
            "uneven": ((0.0, 40.0, 80.0, 190.0, 300.0), 0.004, 0.0),
            "three": (THREE, 0.004, 0.0), "less light at one side": (FIVE, 0.004 * side, 0.0),
            "less light at one side, three": (THREE, 0.004 * side, 0.0), "smoothed images": (FIVE, 0.004, 1.5),
        }
        for name, (directions, noise, smooth) in cases.items():
            with self.subTest(name):
                images = xmcd_images(directions, m, noise=noise, smooth=smooth)
                result = solved(images, directions)
                off = apart(result.angle, quarters(size=192))
                self.assertGreater(np.isfinite(off).mean(), 0.99)
                self.assertLess(abs(np.nanmean(off)), 0.2)
                self.assertAlmostEqual(scatter(off / result.angle_error), 1.0, delta=0.12)
                self.assertGreater(np.mean(np.abs(off) < result.angle_error), 0.6)  # one sigma: 68 %

    def test_the_same_map_in_any_unit_of_the_signal(self) -> None:
        # Of 1e-9 and less (differences in A) the error was 0° everywhere: the noise kept its directions.
        size = np.zeros((96, 96))
        size[24:72, 24:72] = 1.0
        images = xmcd_images(FIVE, film(30.0, size)).astype(np.float32)
        right = solved(images)
        self.assertGreater(right.left_out, 0.6)
        for unit in (1e-12, 1e-9, 1e-6, 1e6, 1e10):
            with self.subTest(unit=unit):
                found = solved((images * unit).astype(np.float32))
                np.testing.assert_allclose(found.angle_error, right.angle_error, rtol=1e-3)
                np.testing.assert_allclose(found.in_plane, right.in_plane * unit, rtol=1e-3)
                self.assertAlmostEqual(found.left_out, right.left_out, places=3)
                self.assertEqual(found.answers[2].value, right.answers[2].value)

    def test_dark_places_have_larger_errors(self) -> None:
        dark = ndimage.gaussian_filter((np.add(*np.mgrid[:192, :192]) // 48 % 2).astype(float), 1.0)
        for directions in (FIVE, FOUR):  # the misfit tells it, pixel by pixel
            images = xmcd_images(directions, film(0.0, shape=(192, 192)), noise=0.003 * (1.0 + 2.0 * dark))
            result = solved(images, directions)
            off = apart(result.angle, 0.0) / result.angle_error
            for place in (dark > 0.95, dark < 0.05):
                self.assertAlmostEqual(scatter(off[place]), 1.0, delta=0.25)

    def test_nothing_magnetic_has_no_direction(self) -> None:
        m = film(quarters())
        m[:, 30:66, 30:66] = 0.0
        for directions in (FIVE, THREE):
            result = solved(xmcd_images(directions, m), directions)
            self.assertLess(np.isfinite(result.angle[33:63, 33:63]).mean(), 0.01)
            self.assertGreater(np.isfinite(result.angle[:28]).mean(), 0.99)
            self.assertTrue(np.isfinite(result.in_plane).all())
        # A limit takes out what is known worse, and only that.
        strict = solved(xmcd_images(FIVE, m), worst=3.0)
        self.assertLessEqual(np.nanmax(strict.angle_error[np.isfinite(strict.angle)]), 3.0)

    def test_pixels_without_a_value(self) -> None:
        images = xmcd_images(FIVE, film(quarters(), out=0.2), noise=0.0005)
        images[0, :, :20] = np.nan  # four are left
        images[:2, :10] = np.inf  # three
        images[2, 50, 50] = np.nan  # one pixel alone
        images[:3, 80:] = np.nan  # two do not do
        result = solved(images)
        off = apart(result.angle, quarters())
        self.assertLess(np.nanmax(np.abs(off)), 4.0)
        self.assertTrue(np.isfinite(off[1:79, 1:95]).all())
        for image in (result.angle, result.in_plane, result.out):
            self.assertTrue(np.isnan(image[80:]).all())
        np.testing.assert_allclose(result.out[:80], 0.2 * SIGNAL, atol=0.012)
        # Three layers that are left, two of one direction, do not do either.
        images = xmcd_images((0.0, 0.0, 120.0, 240.0), film(30.0), noise=0.0005)
        images[3, :40] = np.nan
        result = solved(images, (0.0, 0.0, 120.0, 240.0))
        self.assertTrue(np.isnan(result.in_plane[:40]).all())
        self.assertTrue(np.isfinite(result.in_plane[40:]).all())
        # A mask of zeros has no direction and does not disturb the noise of the others.
        images = xmcd_images(FIVE, film(30.0))
        images[:, 48:] = 0.0
        result = solved(images)
        self.assertAlmostEqual(np.nanmean(result.noise), 0.004, delta=0.0005)
        self.assertTrue(np.isnan(result.angle[48:]).all())

    def test_a_layer_that_is_all_empty_is_as_if_not_there(self) -> None:
        images = xmcd_images(FIVE, film(quarters()))
        images[1] = np.nan
        result = solved(images)
        without = solved(images, used=(True, False, True, True, True))
        np.testing.assert_allclose(result.in_plane, without.in_plane, atol=1e-6)
        self.assertGreater(np.isfinite(result.angle).mean(), 0.99)

    def test_a_series_in_small_steps_is_many_directions(self) -> None:
        # (It was refused as "not three different directions".)
        for directions in (np.arange(37) * 5.0, np.arange(60) * 5.0, np.arange(46) * 4.0 - 90.0):
            with self.subTest(step=directions[1] - directions[0], layers=len(directions)):
                images = xmcd_images(directions, film(quarters()))
                result = solved(images, directions)
                self.assertLess(np.nanmedian(np.abs(apart(result.angle, quarters()))), 1.5)
                self.assertGreater(np.isfinite(result.angle).mean(), 0.95)
                phi, g = np.radians(directions), np.radians(16.0)
                flat, up = np.cos(g), np.full(phi.size, -np.sin(g))
                design = np.column_stack([flat * np.cos(phi), flat * np.sin(phi), up])
                mx, my, _mz = np.linalg.lstsq(design, images.reshape(phi.size, -1).astype(float), rcond=None)[0]
                np.testing.assert_allclose(result.in_plane.ravel(), np.hypot(mx, my), atol=1e-6)
        # Every layer that is used counts as a direction: the user answers for them.
        self.assertEqual(mm.about_the_directions(np.arange(72) * 5.0).value, "72 directions")
        self.assertEqual(mm.about_the_directions((0.0, 0.0, 120.0, 121.0, 240.0)).value, "5 directions")

    def test_a_constant_on_all_layers_looks_like_magnetization_out_of_the_plane(self) -> None:
        images = xmcd_images(FIVE, film(quarters()), noise=0.001)
        plain, moved = solved(images), solved(images + 0.01)
        np.testing.assert_allclose(moved.out - plain.out, -0.01 / np.sin(np.radians(16.0)), rtol=1e-3)
        self.assertLess(np.nanmax(np.abs(apart(moved.angle, plain.angle))), 0.01)

    def test_directions_that_count_the_wrong_way_round_mirror_every_arrow(self) -> None:
        """All fits, as the manual says: a square with a closed flux tells it."""
        around = quarters(45.0) + 90.0  # the arrows go round the middle, anticlockwise
        result = solved(xmcd_images(FIVE, film(around)), [-one for one in FIVE])
        self.assertTrue(result.good)
        self.assertLess(scatter(apart(result.angle, -around)), 8.0)

    def test_large_images_in_blocks_are_the_same(self) -> None:
        directions = np.repeat(np.repeat(quarters(), 6, 0), 6, 1)
        images = xmcd_images(FOUR, film(directions, shape=(576, 576)))
        images[1, 100:300, 100:400] = np.nan
        result = solved(images, FOUR)
        phi = np.radians(FOUR)
        there = np.s_[350:, :]
        solve = np.linalg.pinv(np.column_stack([np.cos(phi), np.sin(phi), np.ones(4)]))
        a, b, _c = solve @ images[:, 350:].reshape(4, -1).astype(float)
        size = np.hypot(a, b) / np.cos(np.radians(16.0))
        np.testing.assert_allclose(result.in_plane[there].ravel(), size, atol=1e-6)
        self.assertLess(abs(np.nanmean(apart(result.angle, directions))), 0.1)
        self.assertTrue(np.isfinite(result.in_plane).all())


class AnswerTests(unittest.TestCase):
    states = lambda _self, result: [answer.state for answer in result.answers]

    def test_all_is_well(self) -> None:
        result = solved(xmcd_images(FIVE, film(quarters())))
        self.assertEqual(self.states(result), ["good"] * 3)
        self.assertTrue(result.good)
        self.assertEqual(result.answers[0].value, "5 directions")
        self.assertEqual(result.answers[1].value, "1.0 × the noise")
        np.testing.assert_allclose(result.contrast, 1.0, atol=0.02)
        self.assertIsNone(result.odd)

    def test_three_layers_are_checked_by_nothing(self) -> None:
        result = solved(xmcd_images(THREE, film(quarters())), THREE)
        self.assertEqual(self.states(result), ["good", "black", "black"])
        self.assertIsNone(result.misfit)
        self.assertTrue(np.isnan(result.contrast).all())

    def test_a_layer_without_values_does_not_switch_the_check_off(self) -> None:
        # (No pixel had all layers then: "no check | three layers always fit", and nothing was orange.)
        told, m = np.arange(6) * 60.0, film(quarters())
        went = told.copy()
        went[1] = 85.0  # the light of layer 2 went another way than is told
        images = xmcd_images(went, m, noise=0.002)
        wanted = solved(images, told, used=(True,) * 5 + (False,))
        self.assertEqual((wanted.odd, self.states(wanted)), (1, ["good", "orange", "orange"]))
        images[5] = np.nan
        result = solved(images, told)
        self.assertEqual([str(answer) for answer in result.answers], [str(answer) for answer in wanted.answers])
        self.assertEqual((result.odd, result.good, result.answers[0].value), (1, False, "5 directions"))
        np.testing.assert_allclose(result.contrast[:5], wanted.contrast[:5], atol=1e-6)
        self.assertTrue(np.isnan(result.contrast[5]))
        # Two layers that never show the same pixel: five layers in each, and they are compared.
        images = xmcd_images(went, m, noise=0.002)
        images[4, :, :48], images[5, :, 48:] = np.nan, np.nan
        result = solved(images, told)
        self.assertEqual((result.odd, self.states(result)[1:]), (1, ["orange", "orange"]))
        self.assertIn("layer 2", result.answers[1].value)
        # Nothing wrong, and a layer without values: nothing is said.
        images = xmcd_images(told, m, noise=0.002)
        images[5] = np.nan
        result = solved(images, told)
        self.assertEqual((self.states(result), result.answers[0].value), (["good"] * 3, "5 directions"))
        np.testing.assert_allclose(result.contrast[:5], 1.0, atol=0.02)
        # Three layers that are left are checked by nothing, as three are.
        four, some = told[[0, 2, 4, 5]], images[[0, 2, 4, 5]]
        result = solved(some, four)
        self.assertEqual((self.states(result), result.answers[0].value), (["good", "black", "black"], "3 directions"))
        # And those that are left must do: of 0°, 120° and 300° (empty) a third of the circle is left.
        result = solved(images[[0, 1, 2, 5]], told[[0, 1, 2, 5]])
        self.assertEqual((result.answers[0].state, result.answers[0].value), ("orange", "0° to 120° only"))
        # Two that are left make no map.
        some[2] = np.nan
        with self.assertRaisesRegex(mm.Refused, "^Layers 3, 4 hold no values. Three different directions"):
            solved(some, four)
        with self.assertRaisesRegex(mm.Refused, "^Layer 3 holds no values. Three different directions"):
            solved(some[:3], four[:3])

    def test_few_pixels_with_four_layers_are_judged_by_their_misfit(self) -> None:
        # (They were "no check | three layers always fit", too.)
        directions = (0.0, 120.0, 240.0, 60.0, 180.0)
        for factor, state in ((1.0, "good"), (-1.0, "orange")):
            images = xmcd_images(directions, film(quarters()), noise=0.002)
            images[3:] *= factor
            for layer, place in ((3, np.s_[10:16, 10:16]), (4, np.s_[70:76, 70:76])):  # 36 pixels: too few to compare
                kept = images[layer][place].copy()
                images[layer] = np.nan
                images[layer][place] = kept
            result = solved(images, directions)
            self.assertEqual(result.answers[1].state, state)
            self.assertIn("× the noise", result.answers[1].value)
            self.assertTrue(np.isnan(result.contrast).all())

    def test_the_misfit_of_a_handful_of_pixels_is_not_told(self) -> None:
        # (Of one pixel with a fourth layer it was "1.9 × the noise", orange, in one right stack of eight.)
        directions = (0.0, 120.0, 240.0, 60.0)
        for seed in range(8):
            for side, state in ((1, "black"), (3, "black"), (4, "good")):  # 16 pixels are enough
                images = xmcd_images(directions, film(quarters()), noise=0.002, seed=seed)
                kept = images[3, 40:40 + side, 40:40 + side].copy()
                images[3] = np.nan
                images[3, 40:40 + side, 40:40 + side] = kept
                result = solved(images, directions)
                self.assertEqual(result.answers[1].state, state, (seed, side, str(result.answers[1])))
                self.assertEqual(result.answers[0].value, "4 directions")
                self.assertEqual(np.isfinite(result.misfit).any(), True)  # (the map shows it all the same)

    def test_directions_that_cover_the_circle_badly(self) -> None:
        directions = (0.0, 20.0, 40.0, 60.0, 80.0)
        result = solved(xmcd_images(directions, film(quarters())), directions)
        self.assertEqual(result.answers[0].state, "orange")
        self.assertEqual(result.answers[0].value, "0° to 80° only")
        self.assertIn("noisier than all round the circle", str(result.answers[0]))
        directions = (350.0, 20.0, 60.0)
        result = solved(xmcd_images(directions, film(0.0)), directions)
        self.assertEqual(result.answers[0].value, "350° to 60° only")

    def test_a_layer_with_the_helicities_exchanged_is_named(self) -> None:
        for directions in (FIVE, (0.0, 60.0, 130.0, 260.0)):
            images = xmcd_images(directions, film(quarters()))
            images[2] *= -1.0
            result = solved(images, directions)
            self.assertEqual((result.odd, self.states(result)[1:]), (2, ["orange", "orange"]))
            self.assertRegex(result.answers[1].value, "layer 3: contrast −(1.0|0.9)")
            self.assertIn("exchanged", str(result.answers[1]))
            self.assertAlmostEqual(result.contrast[2], -1.0, delta=0.03)
            # Without it the map is right again, and nothing is wrong with the others.
            used = tuple(i != 2 for i in range(len(directions)))
            again = solved(images, directions, used=used)
            self.assertLess(abs(np.nanmean(apart(again.angle, quarters()))), 0.5)
            self.assertNotIn("orange", self.states(again)[1:])
            self.assertTrue(np.isnan(again.contrast[2]))

    def test_a_weaker_layer_and_a_wrong_direction(self) -> None:
        images = xmcd_images(FIVE, film(quarters()))
        images[3] *= 0.7
        result = solved(images)
        self.assertEqual(result.odd, 3)
        self.assertAlmostEqual(result.contrast[3], 0.7, delta=0.04)
        self.assertIn("weaker than the others ask for", str(result.answers[1]))
        images = xmcd_images((0.0, 72.0, 144.0, 216.0, 318.0), film(quarters()))
        result = solved(images)
        self.assertEqual((result.odd, result.answers[1].state), (4, "orange"))
        # In steps of 90° two layers fit equally badly: none is named.
        images = xmcd_images(FOUR, film(quarters()))
        images[1] *= -1.0
        result = solved(images, FOUR)
        self.assertEqual((result.odd, result.answers[1].state), (None, "orange"))
        self.assertIn("× the noise", result.answers[1].value)

    def test_images_beside_each_other_are_told_by_the_misfit_at_the_walls(self) -> None:
        domains = 90.0 * (np.add(*np.mgrid[:192, :192]) // 24 % 4)
        images = xmcd_images(FIVE, film(domains, shape=(192, 192)), noise=0.002)
        self.assertTrue(solved(images).good)
        images[1], images[3] = np.roll(images[1], 5, axis=1), np.roll(images[3], -5, axis=0)
        result = solved(images)
        self.assertEqual(result.answers[1].state, "orange")
        self.assertGreater(np.nanmax(result.misfit), 3.0)

    def test_no_signal(self) -> None:
        result = solved(xmcd_images(FIVE, film(0.0, size=0.0)))
        self.assertEqual((result.answers[2].state, result.answers[2].value), ("orange", "not known"))
        self.assertLess(np.isfinite(result.angle).mean(), 0.005)
        result = solved(np.zeros((5, 40, 40), np.float32))
        self.assertTrue(np.isnan(result.angle).all())


class RefusedTests(unittest.TestCase):
    """What no map can be made of says so, and what to do."""

    def refused(self, said: str, images, directions=FOUR, **given) -> None:
        stack = images if hasattr(images, "data_array") else stack_of(images)
        with self.assertRaisesRegex(mm.Refused, said):
            mm.magnetization_map(stack, mm.Settings(tuple(directions), **given))

    def test_datasets(self) -> None:
        images = xmcd_images(FOUR, film(30.0, shape=(40, 50)))
        self.refused("one stack of XMCD images with a layer for each direction of the light, three", images[:2])
        self.refused("61 layers, the map takes 60 at most", np.zeros((61, 4, 4)))
        self.refused("50 × 20 pixels: too few", images[:, :20])
        self.refused("complex values", images * 1j)
        self.refused("picture in colors", stack_of(images, pyathina_rgb_composite={}))
        four = stack_of(images)
        four = type(four).from_xarray(four.data_array.expand_dims(t=[0.0, 1.0]))
        self.refused("4D data: extract the chunk first", four)
        rng = np.random.default_rng(1)
        for bright in (1000.0, 1.0):  # the images of one helicity, as measured or divided by their flat field
            self.refused("finished XMCD images", bright * rng.normal(1.0, 0.05, (4, 40, 50)))

    def test_settings(self) -> None:
        images = xmcd_images(FOUR, film(30.0, shape=(40, 50)))
        self.refused("There are 4 layers, but 3 directions", images, THREE)
        self.refused("Give the direction of the light in each layer", images, (None,) * 4)
        self.refused("Give the direction of the light in layer 2", images, (0.0, None, 180.0, 270.0))
        for few in ((0.0, 180.0, 0.0, 180.0), (0.0,) * 4, (0.0, 3.0, 359.0, 361.0), (0.0, 360.0, 90.0, 450.0)):
            self.refused("Three different directions of the light at least", images, few)
        self.refused("Three different directions", images, used=(True, True, False, False))
        self.refused("must be above 0°", images, grazing=0.0)
        self.refused("85° above the surface every direction gives the same image", images, grazing=85.0)
        self.refused("must be between 0 and 180°", images, worst=0.0)

    def test_directions_of_the_z_axis(self) -> None:
        images = np.zeros((4, 4, 4))
        self.assertEqual(mm.directions_of(stack_of(images, z=FOUR, unit="deg")), FOUR)
        self.assertEqual(mm.directions_of(stack_of(images, z=FOUR)), ())
        np.testing.assert_allclose(mm.directions_of(stack_of(images, z=np.radians(FOUR), unit="rad")), FOUR)


class SavedTests(unittest.TestCase):
    """The maps as datasets."""

    def made(self, **given):
        stack = stack_of(xmcd_images(FIVE, film(quarters(), out=0.2)), source_filepath="a.tif", FoVRot=25.0)
        result = mm.magnetization_map(stack, mm.Settings(FIVE, **given))
        return stack, result, mm.saved_maps(result, stack, {"name": "Co_xmcd"})

    def test_names_units_and_how_they_lie(self) -> None:
        stack, result, maps = self.made()
        self.assertEqual({name: one.data_array.attrs["units"] for name, one in maps.items()},
                         {"angle": "deg", "inplane": "", "out": "", "angle_error": "± deg"})
        self.assertTrue(is_angle_map(maps["angle"]))
        self.assertFalse(is_angle_map(maps["angle_error"]))  # no tool takes it for a direction
        np.testing.assert_array_equal(maps["angle"].data[0], result.angle)
        np.testing.assert_array_equal(maps["angle"].y_coords, stack.y_coords)
        self.assertFalse(np.shares_memory(maps["angle"].data, result.angle))
        # 0° is to the right on them; the arrows find the size that belongs to the directions.
        self.assertTrue(is_direction_map(maps["angle"]))
        self.assertEqual(directions_on_image(maps["angle"]), (True, 0.0))
        self.assertEqual(directions_on_image(maps["inplane"], SIZE), (True, 0.0))
        self.assertEqual(place_note(maps["angle"]), "0° is to the right on this image.")
        self.assertEqual(mark_of(maps["angle"])["map_id"], mark_of(maps["inplane"], SIZE)["map_id"])
        self.assertNotEqual(mark_of(maps["angle"])["map_id"], mark_of(self.made(worst=5.0)[2]["angle"])["map_id"])

    def test_the_history_gives_the_settings_again(self) -> None:
        for change in ({}, {"used": (True, False, True, True, True), "along": False, "worst": 9.0, "grazing": 20.5}):
            _stack, result, maps = self.made(**change)
            record = maps["angle"].data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            saved = json.loads(json.dumps(_json_value(record), allow_nan=False))  # as an experiment file keeps it
            self.assertEqual(mm.settings_from(_from_json_value(saved)), result.settings)
            self.assertEqual((saved["output_quantity"], len(saved["answers"])), ("angle", 3))
            self.assertEqual("saved_although" in saved, not result.good)

    def test_a_fingerprint_changes_with_the_data(self) -> None:
        images = np.random.default_rng(4).random((3, 8, 9))
        first = mm.fingerprint(stack_of(images))
        self.assertEqual(first, mm.fingerprint(stack_of(images.copy(), "other name")))
        changed = images.copy()
        changed[2, 7, 8] += 1e-9
        self.assertNotEqual(first, mm.fingerprint(stack_of(changed)))
        self.assertNotEqual(first, mm.fingerprint(stack_of(images, y=0.01 * np.arange(8)[::-1])))


# The step that athina 1.63.0 to 1.65.0 wrote, shortened.
OLD_RECORD = {
    "operation": "magnetization_map", "function": "magnetization_map", "output_quantity": "angle",
    "sources": {"w1": {"name": "Co_plus", "item_id": "a"}, "w2": {"name": "Co_minus", "item_id": "b"}},
    "light_direction_degrees": 0.0, "light_above_surface_degrees": 16.0, "w1_bright_along_light": True,
    "fov_rotation_degrees": 25.0, "vertical_flip": True, "directions_in_lab": True, "turn_left_degrees": 25.0,
    "zero_regions_pixel": [], "left_out_above_degrees": 20.0, "images": [],
}


class CommandTests(unittest.TestCase):
    """MakeStack and MagnetizationMap in a console without windows."""

    def setUp(self) -> None:
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))

    def line(self, text: str) -> str:
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push(text)
        return out.getvalue().strip()

    def dataset(self, name: str):
        found = [item for item in self.experiment.items() if item.name == name]
        self.assertEqual(len(found), 1, name)
        return found[0].full_stack

    def add(self, name: str, images, **more) -> None:
        self.experiment.add_stack(stack_of(images, name, **more), name=name)

    def written(self, name: str):
        item = next(item for item in self.experiment.items() if item.name == name)
        names = names_for(self.console)
        words = Words({one.casefold(): one for one, value in names.items() if callable(value)}, frozenset(names), {})
        return item, names, written(self.experiment, item, words)

    def test_a_stack_with_its_directions(self) -> None:
        images = np.random.default_rng(5).uniform(900, 1100, (3, 20, 30))
        for k, image in enumerate(images):
            self.add(f"p{k}", [image], FoVRot=20.0, source_filepath=f"/data/p{k}.tif")
        self.assertEqual(self.line('s = MakeStack([p0, p1, p2], [0, 120, 240], "deg")'), "")
        stack = self.dataset("s")
        np.testing.assert_array_equal(stack.data, images)
        np.testing.assert_array_equal(stack.z_coords, (0, 120, 240))
        self.assertEqual(stack.axis_units("z"), "deg")
        self.assertEqual(turn_left(stack), (20.0, True))  # how the images lie is known, as after Make Stack
        # (An image that has no direction: those of s are lost, and it is said.)
        self.assertIn("its layers only numbered: the z axes are not all z (deg)", self.line("t = MakeStack([p2, s])"))
        self.assertEqual(self.line('u = MakeStack(s, [10, 130, 250], "deg")'), "")  # one stack gets other values
        np.testing.assert_array_equal(self.dataset("u").z_coords, (10, 130, 250))
        self.assertEqual(turn_left(self.dataset("u")), (20.0, True))
        self.assertEqual(self.dataset("t").data.shape, (4, 20, 30))
        np.testing.assert_array_equal(self.dataset("t").data[0], images[2])
        self.assertIn("a number for each of the 3 layers", self.line('MakeStack([p0, p1, p2], [0, 120], "deg")'))
        self.assertIn("a unit needs the values", self.line('MakeStack([p0, p1], unit="deg")'))
        self.assertIn("needs images", self.line("MakeStack([])"))
        self.assertIn("same lateral dimensions", self.line("MakeStack([p0, Crop(p1, 0, 0, 5, 5)])"))
        # A dataset that is called so keeps its name.
        self.line("MakeStack = p0 * 2")
        np.testing.assert_allclose(self.dataset("MakeStack").data[0], 2 * images[0])
        self.assertIn("MakeStack", self.line("print(MakeStack)"))

    def test_the_map_in_the_console(self) -> None:
        images = xmcd_images(FIVE, film(quarters()))
        self.add("Co_xmcd", images, z=FIVE, unit="deg", FoVRot=25.0, source_filepath="/data/Co.tif")
        said = self.line("found = MagnetizationMap(Co_xmcd)")
        for text in ("✓ Do the directions suffice? 5 directions", "✓ Does the wave fit? 1.0 × the noise",
                     "✓ How well is the direction known? ±", mm.AS_GIVEN,
                     "Saved in root/Co_xmcd_magnetization: Co_xmcd_m_angle, Co_xmcd_m_inplane, Co_xmcd_m_out"):
            self.assertIn(text, said)
        angle = self.dataset("Co_xmcd_m_angle")
        self.assertLess(abs(np.nanmean(apart(angle.data[0], quarters()))), 0.5)
        self.assertEqual(turn_left(angle), turn_left(self.dataset("Co_xmcd")))  # it lies as the images do
        self.assertEqual(self.line("print(sorted(found), found['angle'].name)"),
                         "['angle', 'angle_error', 'inplane', 'out'] Co_xmcd_m_angle")
        # The line that makes it again, from the history of a saved map.
        record = angle.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        call = mm.call_of(mm.settings_from(record), "Co_xmcd")
        self.assertEqual(call, "MagnetizationMap(Co_xmcd, [0, 72, 144, 216, 288], grazing=16)")
        self.assertEqual(self.line("Undo()").count("Co_xmcd_m_"), 4)
        self.assertEqual([item.name for item in self.experiment.items()], ["Co_xmcd"])
        self.assertEqual([folder.name for folder in self.experiment.folders()], ["root"])
        # An orange answer stops it; it can be told to go on.
        doubted = "MagnetizationMap(Co_xmcd, [0, 72, 144, 216, 330.5], grazing=12.5, along=False, worst=15"
        self.assertIn("ValueError: MagnetizationMap stopped: layer 5", self.line(f"{doubted})"))
        self.assertEqual(len(list(self.experiment.items())), 1)
        self.assertIn("Saved in root/Co_xmcd_magnetization", self.line(f"{doubted}, leave_out=2, anyway=True)"))
        record = self.dataset("Co_xmcd_m_out").data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["layers_left_out"], [2])
        self.assertEqual(mm.call_of(mm.settings_from(record), "Co_xmcd"), f"{doubted}, leave_out=[2])")

    def test_from_the_turned_sample_to_the_map_as_the_manual_says(self) -> None:
        """The light goes to 30° on the screen, the sample is turned
        anticlockwise by each azimuth, and athina turns the images back."""
        size, light, azimuths = 160, 30.0, (0, 72, 144, 216, 288)
        above, right = (size - 1) / 2 - np.arange(size)[:, None], np.arange(size)[None] - (size - 1) / 2
        ray = lambda way: np.array([np.cos(np.radians(way)), np.sin(np.radians(way))]) * np.cos(np.radians(16.0))
        rng = np.random.default_rng(1)
        for azimuth in azimuths:
            turn = np.radians(azimuth)
            u = right * np.cos(turn) + above * np.sin(turn)  # on the sample
            v = above * np.cos(turn) - right * np.sin(turn)
            of_domain = np.radians(np.where(u > 0, 20.0, 130.0) + np.where(v > 0, 0.0, 180.0)) + turn
            xmcd = SIGNAL * np.tensordot(ray(light), np.stack([np.cos(of_domain), np.sin(of_domain)]), 1)
            self.add(f"x{azimuth}", [xmcd + rng.normal(0.0, 0.003, xmcd.shape)])
        page = (Path(__file__).parents[1] / "docs" / "how_to_magnetization_map.rst").read_text(encoding="utf-8")
        block = page.partition("   angles = [0, 72")[2].partition("\nThe window\n")[0]
        lines = ("angles = [0, 72" + block).replace("700", "100").splitlines()  # (smaller images here)
        said = "".join(self.line(line.strip()) for line in lines if line.strip())
        self.assertIn("Saved in", said)
        u, v = np.arange(100)[None] - 49.5, 49.5 - np.arange(100)[:, None]
        off = apart(self.dataset("Co_xmcd_m_angle").data[0], np.where(u > 0, 20.0, 130.0) + np.where(v > 0, 0.0, 180.0))
        inside = (np.abs(u) > 4) & (np.abs(v) > 4)
        self.assertGreater(np.isfinite(off[inside]).mean(), 0.98)
        self.assertLess(abs(np.nanmean(off[inside])), 0.5)
        self.assertLess(scatter(off[inside]), 5.0)

    def test_from_history_makes_the_map_again(self) -> None:
        for k, image in enumerate(xmcd_images(THREE, film(quarters()))):
            self.add(f"p{k}", [image])
        self.line('Co = MakeStack([p0, p1, p2], [0, 120, 240], "deg")')
        self.line("MagnetizationMap(Co)")
        item, names, made = self.written("Co_m_angle")
        self.assertEqual((made.left_out, made.unsure), ([], []))
        self.assertIn("MagnetizationMap(xmcd, [0, 120, 240], grazing=16)['angle']", made.text)
        with tempfile.TemporaryDirectory() as folder:
            file = MacroFile(Path(folder) / "macros.py", lambda: names)
            file.write(made.text)
            self.assertEqual(tried(self.console, file, made, item), (True, "The same as Co_m_angle, in every value."))

    def test_a_map_of_an_older_athina(self) -> None:
        with self.assertRaisesRegex(mm.Refused, "1.65.0 or older from two stacks"):
            mm.settings_from(OLD_RECORD)
        self.add("old", np.zeros((1, 40, 40)), **{IMAGE_OPERATIONS_METADATA_KEY: [OLD_RECORD]})
        self.assertEqual(turn_left(self.dataset("old")), (25.0, False))
        with self.assertRaisesRegex(NothingToWrite, "two stacks, one for each helicity"):
            self.written("old")

    def test_what_it_refuses(self) -> None:
        images = xmcd_images(FOUR, film(30.0, shape=(40, 40)))
        self.add("a", images)
        self.add("two", images[:2])
        for call, text in (
            ("MagnetizationMap(two, [0, 90])", "three at least"),
            ("MagnetizationMap(a)", "the z axis is not in degrees"),
            ("MagnetizationMap(a, [0, 90, 180, 270], 85)", "With the light 85° above the surface"),
            ("MagnetizationMap(a, [0, 120])", "There are 4 layers, but 2 directions"),
            ("MagnetizationMap(a, [0, 90, 180, 270], leave_out=[5])", "leave_out takes the numbers of layers, 1 to 4"),
            ("MagnetizationMap(3)", "MagnetizationMap needs a wave"),
        ):
            said = self.line(call)
            self.assertIn(text, said)
            self.assertNotIn("Refused", said)
        self.assertEqual(len(list(self.experiment.items())), 2)


class SettingsTests(unittest.TestCase):
    def test_the_noise_need_not_be_read_again(self) -> None:
        stack = stack_of(xmcd_images(FIVE, film(quarters())))
        settings = mm.Settings(FIVE, used=(True, True, False, True, True))
        noise = [mm.noise_of(image) for image in stack.data]
        first, second = mm.magnetization_map(stack, settings), mm.magnetization_map(stack, settings, noise)
        np.testing.assert_array_equal(first.angle_error, second.angle_error)
        self.assertEqual(first.settings, settings)


class EveryColumnCountsTests(unittest.TestCase):
    def test_the_checks_see_an_image_of_stripes(self) -> None:
        """They looked at every second row and column of a large image: of
        stripes one pixel wide that is the one half, or the other."""
        rows, columns = np.mgrid[:400, :400]
        light = np.radians(np.array(FIVE))[:, None, None]
        images = 0.04 * np.cos(light - rows / 40.0) * (columns % 2)
        images += np.random.default_rng(42).normal(0.0, 0.01, images.shape)
        images[0] *= -1.0
        for turned in (images, images[:, :, ::-1]):
            self.assertEqual(solved(turned.copy()).answers[1].state, "orange")

    def test_the_error_beside_a_strip_without_the_last_image(self) -> None:
        """Where three readings are left nothing tells their noise but the
        images and the pixels around. Those on the other side, by chance
        right on the curve, made the error there a fraction of the true one."""
        images = np.array([0.05, 0.03, -0.05, -0.03])[:, None, None] + np.random.default_rng(42).normal(
            0.0, 0.004, (4, 96, 96)
        )
        images[3, :, :48] = np.nan
        images[3, :, 48:] = images[0, :, 48:] + images[2, :, 48:] - images[1, :, 48:]
        result = solved(images, FOUR, worst=180.0)
        offset = apart(result.angle[:, 44:48], np.degrees(np.arctan2(0.03, 0.05)))
        told = float(np.nanmedian(result.angle_error[:, 44:48]))
        self.assertLess(abs(told / scatter(offset) - 1.0), 0.2)


if __name__ == "__main__":
    unittest.main()
