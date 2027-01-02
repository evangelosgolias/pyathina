"""Moment maps: the XMCD sum rules in every pixel of two stacks give, in
each pixel, what sum_rules.analyse gives for that pixel's two spectra."""

from __future__ import annotations

import unittest

import numpy as np

from pyathina import moment_maps as mm
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from tests.test_sum_rules import X, fe_settings, fe_spectra


def stacks(pixels: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Two stacks (energies × 1 × pixels) from fe_spectra arguments."""
    w1 = np.empty((X.size, 1, len(pixels)))
    w2 = np.empty_like(w1)
    for index, arguments in enumerate(pixels):
        _x, first, second = fe_spectra(**arguments)
        w1[:, 0, index] = first
        w2[:, 0, index] = second
    return w1, w2


class MomentMapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = fe_settings()
        _x, w1, w2 = fe_spectra()
        self.split = sr.analyse(X, w1, w2, self.settings).split

    def analyse(self, w1, w2, settings=None) -> sr.SumRuleResult:
        settings = (settings or self.settings).copy()
        settings.split = self.split
        return sr.analyse(X, w1, w2, settings)

    def test_each_pixel_matches_the_sum_rules_of_its_spectra(self) -> None:
        pixels = [
            {},
            {"noise": 0.01, "seed": 3},
            {"scale": 2.5, "offset": 0.4},  # brighter, on a background
            {"scale": 0.6, "noise": 0.004, "seed": 9},
        ]
        w1, w2 = stacks(pixels)
        for changes in ({}, {"match": False}, {"swap": True}, {"polarization": 0.8, "angle": 30.0}):
            settings = fe_settings(**changes)
            maps = mm.pixel_moments(X, w1, w2, settings, split=self.split, leave_out=0.0)
            for index in range(len(pixels)):
                expected = self.analyse(w1[:, 0, index], w2[:, 0, index], settings)
                with self.subTest(changes=changes, pixel=index):
                    self.assertAlmostEqual(maps.orbital[0, index], expected.moments["orbital"], places=9)
                    self.assertAlmostEqual(maps.spin[0, index], expected.moments["spin"], places=9)
                    self.assertAlmostEqual(maps.ratio[0, index], expected.moments["ratio"], places=9)
                    self.assertAlmostEqual(maps.p[0, index], expected.p, places=9)
                    self.assertAlmostEqual(maps.q[0, index], expected.q, places=9)
                    self.assertAlmostEqual(maps.r[0, index], expected.r, places=9)
                    self.assertAlmostEqual(maps.jump[0, index], expected.jump, places=9)

    def test_a_split_between_samples_and_m45(self) -> None:
        w1, w2 = stacks([{}, {"noise": 0.006, "seed": 1}])
        settings = fe_settings(edge="m45", holes=8.0, spin_correction=1.5)
        for split in (self.split + 0.37, self.split - 1.13):
            maps = mm.pixel_moments(X, w1, w2, settings, split=split, leave_out=0.0)
            for index in range(2):
                local = settings.copy()
                local.split = split
                expected = sr.analyse(X, w1[:, 0, index], w2[:, 0, index], local)
                self.assertAlmostEqual(maps.p[0, index], expected.p, places=9)
                self.assertAlmostEqual(maps.orbital[0, index], expected.moments["orbital"], places=9)
                self.assertAlmostEqual(maps.spin[0, index], expected.moments["spin"], places=9)

    def test_pixels_without_an_edge_are_left_out(self) -> None:
        w1, w2 = stacks([{}, {}, {"scale": 0.05}, {"scale": 0.9}])
        w1[:, 0, 3] = np.nan  # a dead pixel
        maps = mm.pixel_moments(X, w1, w2, self.settings, split=self.split, leave_out=0.2)
        self.assertEqual(maps.kept[0].tolist(), [True, True, False, False])
        self.assertTrue(np.all(np.isnan(maps.orbital[0, 2:])))
        self.assertTrue(np.isfinite(maps.jump[0, 2]))  # the step is shown, small
        maps = mm.pixel_moments(X, w1, w2, self.settings, split=self.split, leave_out=0.0)
        self.assertTrue(maps.kept[0, 2])

    def test_binning_averages_blocks(self) -> None:
        w1, w2 = stacks([{"noise": 0.02, "seed": seed} for seed in range(8)])
        w1 = w1.reshape(X.size, 2, 4)
        w2 = w2.reshape(X.size, 2, 4)
        maps = mm.pixel_moments(X, w1, w2, self.settings, split=self.split, binning=2, leave_out=0.0)
        self.assertEqual(maps.orbital.shape, (1, 2))
        block1 = w1[:, :, :2].mean(axis=(1, 2))
        block2 = w2[:, :, :2].mean(axis=(1, 2))
        expected = self.analyse(block1, block2)
        self.assertAlmostEqual(maps.orbital[0, 0], expected.moments["orbital"], places=9)
        np.testing.assert_allclose(
            mm.bin_stack(np.arange(2 * 5 * 5, dtype=float).reshape(2, 5, 5), 2)[0],
            [[3.0, 5.0], [13.0, 15.0]],
        )

    def test_an_infinite_pixel_is_left_out_of_its_bin(self) -> None:
        # (w1 divided by an I₀ of 0: the whole bin, and the spectrum of a whole region, had no value there.)
        w1, w2 = (stack.repeat(2, axis=1) for stack in stacks([{}, {"scale": 2.0}] * 2))
        truth = mm.pixel_moments(X, w1, w2, self.settings, split=self.split, binning=2)
        index = int(np.argmin(np.abs(X - 708.0)))
        for side in (0, 1):
            for value in (np.nan, np.inf, -np.inf):
                pair = [w1.copy(), w2.copy()]
                pair[side][index, 0, 0] = value
                maps = mm.pixel_moments(X, *pair, self.settings, split=self.split, binning=2)
                with self.subTest(side=side, value=value):
                    self.assertEqual((maps.unpaired, int(maps.kept.sum()), maps.changing), (1, 2, 1))
                    self.assertEqual(maps.spin[0, 1], truth.spin[0, 1])
                    means = mm.paired_means([(X, np.ones(X.size))] * 2, pair)
                    self.assertEqual(means[2], 1)
                    self.assertTrue(np.all(np.isfinite(means[:2])))
        self.assertEqual(truth.changing, 0)
        self.assertEqual(mm.maps_record(maps, self.settings, {})["pixels_of_changing_camera_pixels"], 1)
        np.testing.assert_array_equal(mm.bin_stack(np.array([[[1.0, np.inf], [3.0, 2.0]]]), 2), [[[2.0]]])

    def test_an_energy_twice_but_for_rounding_is_refused(self) -> None:
        w1, w2 = stacks([{}] * 2)
        x = np.append(X, X[40] + 2e-13)
        with self.assertRaisesRegex(ValueError, "twice"):
            mm.pixel_moments(x, np.append(w1, w1[40:41], axis=0), np.append(w2, w2[40:41], axis=0), self.settings,
                             split=self.split)

    def test_bins_that_change_their_camera_pixels(self) -> None:
        stack = np.ones((6, 4, 9), dtype=np.float32)
        stack[:, 0, 0] = np.nan  # never there: the same pixels at all energies
        stack[2, :2, 2:4] = np.nan  # no value in the whole bin: that energy is left out
        stack[3] = np.nan
        stack[4, 3, 5], stack[5, 0, 6] = np.inf, np.nan
        expected = np.zeros((2, 4), dtype=bool)
        expected[1, 2] = expected[0, 3] = True
        np.testing.assert_array_equal(mm.changing_bins(stack, 2, range(6)), expected)
        expected[0, 3] = False
        np.testing.assert_array_equal(mm.changing_bins(stack, 2, range(5)), expected)
        self.assertFalse(mm.changing_bins(stack, 1, range(6)).any())
        self.assertFalse(mm.changing_bins(np.ones((2, 4, 4), dtype=int), 2, range(2)).any())

    def test_w2_on_other_energies_is_interpolated(self) -> None:
        w1, w2 = stacks([{}, {"noise": 0.003, "seed": 4}])
        x2 = X + 0.5 * (X[1] - X[0])  # half a step later
        shifted = np.stack(
            [np.interp(x2, X, w2[:, 0, index]) for index in range(2)], axis=-1
        )[:, None, :]
        maps = mm.pixel_moments(X, w1, shifted, self.settings, split=self.split, x2=x2, leave_out=0.0)
        inside = (X >= x2[0]) & (X <= x2[-1])
        self.assertFalse(np.all(inside))  # the first energy has no w2
        for index in range(2):
            back = np.interp(X, x2, shifted[:, 0, index])
            local = self.settings.copy()
            local.split = self.split
            expected = sr.analyse(X[inside], w1[inside, 0, index], back[inside], local)
            self.assertAlmostEqual(maps.orbital[0, index], expected.moments["orbital"], places=6)
        # A layer of w2 the sums do not use: a NaN there (a border left by
        # drift correction) leaves the pixel as it is, as in w1 (it was NaN).
        shifted[-1, 0, 1] = np.nan
        again = mm.pixel_moments(X, w1, shifted, self.settings, split=self.split, x2=x2, leave_out=0.0)
        np.testing.assert_allclose(again.orbital, maps.orbital)
        np.testing.assert_allclose(again.spin, maps.spin)

    def test_falling_energies_and_whole_numbers(self) -> None:
        w1, w2 = stacks([{"scale": 1000.0, "offset": 200.0}, {"scale": 800.0, "noise": 0.01, "seed": 2}])
        maps = mm.pixel_moments(X, w1, w2, self.settings, split=self.split, leave_out=0.0)
        backwards = mm.pixel_moments(
            X[::-1], w1[::-1], w2[::-1], self.settings, split=self.split, x2=X[::-1], leave_out=0.0
        )
        np.testing.assert_allclose(backwards.orbital, maps.orbital, rtol=1e-12)
        np.testing.assert_allclose(backwards.spin, maps.spin, rtol=1e-12)
        counts = mm.pixel_moments(
            X, np.round(w1).astype(np.uint16), np.round(w2).astype(np.uint16),
            self.settings, split=self.split, leave_out=0.0,
        )
        np.testing.assert_allclose(counts.orbital, maps.orbital, rtol=0.02)

    def test_counts_are_not_copied_and_a_run_can_stop(self) -> None:
        counts = np.ones((3, 8, 8), dtype=np.uint16)
        self.assertIs(mm.bin_stack(counts, 1), counts)  # read a block at a time
        binned = mm.bin_stack(counts, 2)
        self.assertEqual((binned.dtype, binned.shape), (np.float32, (3, 4, 4)))
        w1, w2 = stacks([{}])
        with self.assertRaises(InterruptedError):
            mm.pixel_moments(X, w1, w2, self.settings, split=self.split, cancelled=lambda: True)

    def test_bad_input_is_explained(self) -> None:
        w1, w2 = stacks([{}])
        with self.assertRaisesRegex(ValueError, "same size"):
            mm.pixel_moments(X, w1, w2[:, :, :0], self.settings, split=self.split)
        with self.assertRaisesRegex(ValueError, "one energy per layer"):
            mm.pixel_moments(X[:-1], w1, w2, self.settings, split=self.split)
        # A repeated energy is named, not "at least eight different energies".
        twice = X.copy()
        twice[5] = twice[4]
        with self.assertRaisesRegex(ValueError, f"{twice[4]:g} twice.*layers 4 and 5"):
            mm.pixel_moments(twice, w1, w2, self.settings, split=self.split)
        settings = fe_settings(polarization=0.0)
        with self.assertRaisesRegex(ValueError, "P_c"):
            mm.pixel_moments(X, w1, w2, settings, split=self.split)

    def test_the_record_says_how_they_were_made(self) -> None:
        w1, w2 = stacks([{}, {}])
        maps = mm.pixel_moments(X, w1, w2, self.settings, split=self.split, binning=1)
        record = mm.maps_record(maps, self.settings, {"w1": "id1", "w2": "id2"})
        self.assertEqual(record["kind"], "xmcd moment maps")
        self.assertEqual((record["w1"], record["w2"], record["pixels"]), ("id1", "id2", 2))
        self.assertIsNotNone(sr.settings_from_record(record["settings"]))

    def test_a_pixel_of_w2_that_never_changes_is_left_out(self) -> None:
        # Its edge step was the rounding of two averages over other numbers of
        # layers, and matched to that of w1 it was kept, with moments of 3 to
        # 23 µB.
        x = np.r_[690.0:704.0, 704.0:726.0:0.25, 726.0:741.0:1.5]

        def bump(center, width, height):
            return height * np.exp(-(((x - center) / width) ** 2))

        def step(center):
            return 0.5 + np.arctan((x - center) / 0.5) / np.pi

        edge = 0.3 + 2 / 3 * step(707.0) + 1 / 3 * step(720.0)
        plus = 1000 * (edge + bump(707.0, 1.2, 3.0) + bump(720.0, 1.5, 1.2))
        minus = 1000 * (edge + bump(707.0, 1.2, 2.5) + bump(720.0, 1.5, 1.4))
        w1 = np.repeat(plus[:, None, None], 200, axis=2)
        w2 = np.repeat(minus[:, None, None], 200, axis=2)
        w2[:, 0, 100:] = np.random.default_rng(3).uniform(100.0, 5000.0, 100)
        for average in (2.0, 3.0):
            with self.subTest(average=average):
                settings = sr.SumRuleSettings(
                    steps=xe.EdgeSteps(edges=(707.0, 720.0), pre=695.0, post=735.0, average=average), match=True, holes=3.4
                )
                maps = mm.pixel_moments(x, w1, w2, settings, split=714.0)
                self.assertTrue(maps.kept[0, :100].all())
                self.assertFalse(maps.kept[0, 100:].any())
                self.assertTrue(np.isnan(maps.orbital[0, 100:]).all())


if __name__ == "__main__":
    unittest.main()
