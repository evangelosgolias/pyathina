"""Drift correction of energy scans: magnetic domains that only the layers at an absorption edge show, raw images, and
the check of each layer against its neighbours. (Apart from test_drift_structure, whose helpers it uses: together they
take too long for one file on a slow computer.)"""

import unittest

import numpy as np

from pyathina.processing import apply_shift
from pyathina.shift_measurement import Measured, shifts_in_agreement
from tests.test_drift_structure import edge_scan, found, off


class EnergyScanTests(unittest.TestCase):
    def test_raw_images_with_many_counts(self) -> None:
        # The gain of the camera's pixels, clearer than the noise, was taken
        # for a sharp sample: the shifts came out up to 3 pixels too short.
        for seed in (2, 3):
            stack, shifts = edge_scan(seed, "none", flat=False)
            for options in ({"region": "all"}, {"region": "all", "step_by_step": True}):
                with self.subTest(seed=seed, **options):
                    self.assertLess(off(found(stack, **options), shifts).max(), 0.8)

    def test_layers_with_domains_agree_with_their_neighbours(self) -> None:
        # One layer at the edge was 1.9 pixels off, or one step of 1 pixel
        # that all later layers of a cumulative correction kept.
        for seed, domains, options in ((1, "two", {}), (1, "maze", {"step_by_step": True}), (2, "maze", {"step_by_step": True})):
            stack, shifts = edge_scan(seed, domains)
            for method in ("Correlation", "Registration"):
                with self.subTest(seed=seed, domains=domains, method=method):
                    result = found(stack, region="all", method=method, **options)
                    self.assertLess(off(result, shifts).max(), 0.65)
                    if method == "Correlation":  # moved by just that
                        for layer in (4, 9):
                            again = apply_shift(stack[layer], result.shifts[layer])
                            np.testing.assert_allclose(result.stack.data[layer][30:-30, 30:-30], again[30:-30, 30:-30], rtol=1e-3)

    def test_shifts_that_agree(self) -> None:
        true = np.array([(0, 0), (1, 2), (2, 4), (3, 6), (4, 8), (5, 9)], dtype=float)
        pairs = {(base, index): Measured(true[index] - true[base], 1.0, 0.1, 5.0, 64)
                 for base in range(5) for index in range(base + 1, 5) if base == 0 or index - base < 3}
        shifts, errors = shifts_in_agreement(pairs, 6, 0)
        np.testing.assert_allclose(shifts[:5], true[:5], atol=1e-6)
        self.assertLess(errors[:5].max(), 0.15)
        self.assertEqual(errors[5], np.inf)  # nothing joins it to the others
        # One that is far off counts little, and is told.
        pairs[0, 3] = Measured(true[3] + 30, 1.0, 0.1, 5.0, 64)
        shifts, errors = shifts_in_agreement(pairs, 6, 0)
        np.testing.assert_allclose(shifts[:5], true[:5], atol=0.1)
        self.assertGreater(errors[3], errors[1])
