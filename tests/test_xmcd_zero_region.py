"""Zero in ROI: the factor of an XMC(L)D from a place without magnetic signal."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtTest import QTest

from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.xmcd import factor_for_zero
from tests.test_history_macro import _Buttons

FLUX = 0.83  # of w2, against w1


def pair(noise: float = 0.0):
    """(w1, w2, the true XMCD): domains, 70 % of one kind, beside a strip without any."""
    rows, columns = np.mgrid[:60, :80]
    truth = np.where(columns < 20, 0.0, np.where(rows < 42, 0.08, -0.08))
    light = 1000 + 3 * rows + 2 * columns
    rng = np.random.default_rng(4)
    w1 = light * (1 + truth) + rng.normal(0, noise, truth.shape)
    w2 = light * (1 - truth) * FLUX + rng.normal(0, noise, truth.shape)
    return w1, w2, truth


class FactorTests(unittest.TestCase):
    def stack(self, values, y=None) -> ImageStack:
        coords = {} if y is None else {"y": y}
        return ImageStack.from_xarray(xr.DataArray(np.asarray(values)[None], dims=("z", "y", "x"), coords=coords), name="w")

    def test_known_flux(self) -> None:
        w1, w2, _truth = pair()
        self.assertAlmostEqual(factor_for_zero(self.stack(w1), self.stack(w2), (2, 5, 15, 40)), 1 / FLUX, places=12)
        w1[8:12, 4:9] = np.nan  # a gap in one of them counts in neither
        self.assertAlmostEqual(factor_for_zero(self.stack(w1), self.stack(w2), (2, 5, 15, 40)), 1 / FLUX, places=12)

    def test_an_axis_that_runs_the_other_way(self) -> None:
        w1, w2, _truth = pair()
        y = np.arange(60.0)
        one, other = self.stack(w1, y), self.stack(w2[::-1], y[::-1])
        self.assertAlmostEqual(factor_for_zero(one, other, (2, 5, 15, 40)), 1 / FLUX, places=12)

    def test_what_gives_no_factor(self) -> None:
        w1, w2, _truth = pair()
        one = self.stack(w1)
        for other, region, said in (
            (w2, (70, 0, 20, 5), "not inside the image of 80 × 60"), (w2, (0, 0, 0, 5), "not inside"), (w2 * 0, (0, 0, 9, 9), "zero or negative"),
            (w2 * np.nan, (0, 0, 9, 9), "no pixels with a value"),
        ):
            with self.assertRaisesRegex(ValueError, said):
                factor_for_zero(one, self.stack(other), region)


class WindowTests(_Buttons):
    def setUp(self) -> None:
        super().setUp()
        w1, w2, self.truth = pair(noise=2.0)
        self.first, self.second = self.load("CL", w1[None]), self.load("CR", w2[None])
        with patch.object(self.window, "_select_xmcd_sources", return_value=(self.first, self.second)):
            self.window.open_interactive_xmcd()
        self.xmcd = self.window.interactive_xmcd_windows[-1]
        self.addCleanup(self.xmcd.close)

    def put(self, x: int, y: int, width: int, height: int) -> None:
        """The rectangle over these pixels."""
        window = self.xmcd
        (left, right), (low, high) = (
            (window._w1.axis_edges("x")[[x, x + width]]), (window._w1.axis_edges("y")[[y, y + height]])
        )
        window._zero_roi.setPos((min(left, right), min(low, high)))
        window._zero_roi.setSize((abs(right - left), abs(high - low)))
        self.assertTrue(self._wait_until(lambda: not window._zero_timer.isActive()))

    def test_the_factor_follows(self) -> None:
        window = self.xmcd
        narrow = window.minimumSizeHint().width()
        self.assertEqual((window.zero_region, window.factor), (None, 1.0))
        window.chk_zero.setChecked(True)
        self.assertIn("QToolButton", window.chk_zero.styleSheet())  # it keeps the look of the bar
        self.assertFalse(window.spin_factor.isEnabled())
        self.put(2, 5, 15, 40)
        self.assertEqual(window.zero_region, (2, 5, 15, 40))
        self.assertAlmostEqual(window.factor, 1 / FLUX, delta=5e-4)
        self.assertAlmostEqual(window.spin_factor.value(), window.factor, places=5)
        result = window.result_stack().data[0]
        self.assertAlmostEqual(float(result[5:45, 2:17].mean()), 0.0, delta=1e-5)
        np.testing.assert_allclose(result[:, 22:].mean(), self.truth[:, 22:].mean(), atol=2e-4)
        # On domains it is wrong, as it must be: the place counts.
        self.put(30, 5, 20, 20)
        self.assertAlmostEqual(window.factor, 1.08 / 0.92 / FLUX, delta=2e-3)
        # It follows w2 when that is moved.
        before = window.factor
        window._drift_yx[:] = [0.0, 6.0]
        window._resample_w2()
        window.recalculate()
        self.assertNotEqual(window.factor, before)
        moved = window.result_stack().data[0][5:25, 30:50]
        self.assertAlmostEqual(float(moved.mean()), 0.0, delta=1e-4)
        self.assertEqual(window.minimumSizeHint().width(), narrow)

    def test_stats_are_of_the_pixels_that_both_images_have(self) -> None:
        # w1 counted where w2 had no values, and w2 where it repeats its
        # border after a shift: an XMC(L)D of 5 % where the factor made it 0.
        window = self.xmcd
        window._w2_original.data[0, :, 8:12] = np.nan
        window._drift_yx[:] = [6.0, 0.0]
        window._resample_w2()
        window.chk_zero.setChecked(True)
        self.put(2, 0, 15, 40)
        bounds = (*window._zero_roi.pos(), *window._zero_roi.size())
        window.viewer.set_roi(*bounds)
        window.viewer.show_roi(True)
        stats = window.statistics()
        self.assertEqual([stats[name]["count"] for name in ("w1", "w2_scaled")], [34 * 11] * 2)  # of 40 rows, 15 columns
        first = window._w1.data[0][6:40, [*range(2, 8), *range(12, 17)]]
        self.assertAlmostEqual(stats["w1"]["mean"], first.mean(), places=9)
        self.assertAlmostEqual(stats["mean_ratio_w1_to_w2_scaled"], 1.0, places=12)
        self.assertAlmostEqual(stats["xmcd_of_the_means"], 0.0, places=12)

    def test_off_again_and_restore(self) -> None:
        window = self.xmcd
        window.chk_zero.setChecked(True)
        self.put(2, 5, 15, 40)
        found = window.factor
        window.chk_zero.setChecked(False)
        self.assertTrue(window.spin_factor.isEnabled())
        self.assertAlmostEqual(window.factor, found, places=5)  # to go on from
        self.assertFalse(window._zero_roi.isVisible())
        window.chk_zero.setChecked(True)
        self.assertEqual(window.zero_region, (2, 5, 15, 40))  # where it was
        window.restore()
        self.assertEqual((window.factor, window.chk_zero.isChecked(), window.zero_region), (1.0, False, None))

    def test_it_stays_on_the_image_and_tells_what_is_wrong(self) -> None:
        window = self.xmcd
        window.chk_zero.setChecked(True)
        self.put(2, 5, 15, 40)
        found = window.factor
        window._w2_shifted = window._w2_shifted * 0.0
        window.recalculate()
        self.assertEqual(window.factor, found)
        self.assertIn("zero or negative in the region", window.spin_factor.toolTip())
        window._resample_w2()
        window.recalculate()
        self.assertNotIn("negative", window.spin_factor.toolTip())

    def test_saved_with_its_region_and_written_as_a_macro(self) -> None:
        window = self.xmcd
        window.chk_zero.setChecked(True)
        self.put(2, 5, 15, 40)
        place = window._w1.axis_edges("x")[3], window._zero_roi.pos().y()
        window._zero_roi.setPos(place)  # and saved at once, before the window has followed
        saved = self.made_by(window.save_requested.emit)
        record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][0]
        self.assertEqual(record["zero_region_pixel"], [3, 5, 15, 40])
        np.testing.assert_array_equal(saved.stack.data, window.result_stack().data)
        self.assert_does_the_same(saved, "result = XMCD(w1, w2, zero=(3, 5, 15, 40))")

    def test_not_while_aligning_and_not_for_formulas(self) -> None:
        window = self.xmcd
        window.show()
        window.chk_zero.setChecked(True)
        window.btn_align.click()
        QTest.qWait(20)
        self.assertFalse(window._zero_roi.isVisible())
        window.btn_align.click()
        QTest.qWait(20)
        self.assertTrue(window._zero_roi.isVisible())
        with patch.object(self.window, "_select_xmcd_sources", return_value=(self.first, self.second)):
            self.window.open_interactive_image_calculation()
        other = self.window.interactive_xmcd_windows[-1]
        self.addCleanup(other.close)
        self.assertFalse(other.chk_zero.isVisibleTo(other))


if __name__ == "__main__":
    unittest.main()
