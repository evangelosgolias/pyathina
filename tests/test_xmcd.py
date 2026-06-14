from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import shift as nd_shift

from pyAthina.models import ImageStack
from pyAthina.xmcd import (
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    InteractiveXMCDWindow,
    calculate_xmcd_combinations,
    calculate_xmcd_stack,
)


class XMCDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_calculation_supports_stacks_and_zero_denominators(self) -> None:
        w1 = ImageStack(
            np.array(
                [
                    [[3.0, 0.0], [2.0, 4.0]],
                    [[5.0, 1.0], [0.0, 6.0]],
                ]
            ),
            name="w1",
        )
        w2 = ImageStack(
            np.array(
                [
                    [[1.0, 0.0], [2.0, 2.0]],
                    [[1.0, -1.0], [0.0, 2.0]],
                ]
            ),
            name="w2",
        )

        result = calculate_xmcd_stack(w1, w2)

        expected = np.array(
            [
                [[0.5, np.nan], [0.0, 1.0 / 3.0]],
                [[2.0 / 3.0, np.nan], [np.nan, 0.5]],
            ]
        )
        np.testing.assert_allclose(result.data, expected, equal_nan=True)
        np.testing.assert_array_equal(result.x_coords, w1.x_coords)
        np.testing.assert_array_equal(result.y_coords, w1.y_coords)
        np.testing.assert_array_equal(result.z_coords, w1.z_coords)

    def test_calculation_rejects_mismatched_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            calculate_xmcd_stack(
                ImageStack(np.zeros((1, 3, 4)), name="w1"),
                ImageStack(np.zeros((1, 3, 5)), name="w2"),
            )

    def test_combinations_use_each_unordered_pair_and_scaled_z(self) -> None:
        data = np.stack(
            [
                np.full((2, 3), 6.0),
                np.full((2, 3), 2.0),
                np.full((2, 3), 3.0),
            ]
        )
        source = ImageStack.from_xarray(
            xr.DataArray(
                data,
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [500.0, 502.0, 505.0],
                        dims=("z",),
                        attrs={"units": "eV"},
                    ),
                    "y": np.arange(2, dtype=np.float64),
                    "x": np.arange(3, dtype=np.float64),
                },
            ),
            name="energies",
        )

        result = calculate_xmcd_combinations(source)

        self.assertEqual(result.data.shape, (3, 2, 3))
        np.testing.assert_allclose(result.data[0], 0.5)
        np.testing.assert_allclose(result.data[1], 1.0 / 3.0)
        np.testing.assert_allclose(result.data[2], -0.2)
        pairs = result.data_array.attrs[
            XMCD_COMBINATION_PAIRS_METADATA_KEY
        ]
        self.assertEqual(
            [pair["source_layers"] for pair in pairs],
            [(0, 1), (0, 2), (1, 2)],
        )
        self.assertEqual(
            [pair["z_values"] for pair in pairs],
            [(500.0, 502.0), (500.0, 505.0), (502.0, 505.0)],
        )
        self.assertTrue(all(pair["z_units"] == "eV" for pair in pairs))

    def test_interactive_drift_always_resamples_original_w2(self) -> None:
        first = np.full((1, 7, 9), 5.0)
        second = np.zeros((1, 7, 9))
        second[0, 3, 2] = 2.0
        window = InteractiveXMCDWindow(
            ImageStack(first, name="w1"),
            ImageStack(second, name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            self.assertEqual(window.factor, 1.0)
            self.assertEqual(window.spin_factor.text(), "1")
            self.assertEqual(window.spin_drift.text(), "1")
            self.assertFalse(hasattr(window, "btn_right"))
            window.spin_drift.setValue(2)
            window.spin_factor.setFocus()
            QTest.keyClick(window.spin_factor, Qt.Key.Key_Right)
            QTest.keyClick(window.spin_factor, Qt.Key.Key_Down)

            self.assertEqual(window.drift_yx, (2.0, 2.0))
            self.assertEqual(window.factor, 1.0)
            expected_shifted = nd_shift(
                second,
                shift=(0.0, 2.0, 2.0),
                order=1,
                mode="nearest",
                prefilter=False,
            )
            np.testing.assert_array_equal(
                window._w2_shifted,
                expected_shifted,
            )
            np.testing.assert_array_equal(window._w2_original.data, second)

            window.spin_factor.setValue(2.5)
            window.restore()
            self.assertEqual(window.factor, 1.0)
            self.assertEqual(window.spin_drift.value(), 1)
            self.assertEqual(window.drift_yx, (0.0, 0.0))
            np.testing.assert_array_equal(window._w2_shifted, second)
        finally:
            window.close()

    def test_interactive_drift_accepts_subpixel_steps(self) -> None:
        first = np.full((1, 7, 9), 5.0)
        second = np.zeros((1, 7, 9))
        second[0, 3, 2] = 2.0
        window = InteractiveXMCDWindow(
            ImageStack(first, name="w1"),
            ImageStack(second, name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            window.spin_drift.setValue(0.25)
            self.assertEqual(window.spin_drift.text(), "0.25")
            QTest.keyClick(window, Qt.Key.Key_Right)
            QTest.keyClick(window, Qt.Key.Key_Down)

            self.assertEqual(window.drift_yx, (0.25, 0.25))
            expected_shifted = nd_shift(
                second,
                shift=(0.0, 0.25, 0.25),
                order=1,
                mode="nearest",
                prefilter=False,
            )
            np.testing.assert_allclose(
                window._w2_shifted,
                expected_shifted,
            )
            np.testing.assert_array_equal(window._w2_original.data, second)
        finally:
            window.close()

    def test_interactive_histogram_modes_lock_or_follow_mean_sigma(
        self,
    ) -> None:
        first = np.arange(1, 64, dtype=np.float64).reshape(1, 7, 9)
        second = np.flip(first, axis=2) + 2.0
        window = InteractiveXMCDWindow(
            ImageStack(first, name="w1"),
            ImageStack(second, name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            self.assertTrue(window.btn_lock_hist_sigma.isChecked())
            initial = tuple(window.viewer.hist.getLevels())
            window.btn_lock_hist.click()
            window.spin_factor.setValue(1.5)
            self.assertEqual(tuple(window.viewer.hist.getLevels()), initial)

            window.btn_lock_hist_sigma.click()
            finite = window.result_stack().data[0]
            finite = finite[np.isfinite(finite)]
            expected = (
                float(np.mean(finite) - 3.0 * np.std(finite)),
                float(np.mean(finite) + 3.0 * np.std(finite)),
            )
            np.testing.assert_allclose(
                window.viewer.hist.getLevels(),
                expected,
            )
            before = tuple(window.viewer.hist.getLevels())
            QTest.keyClick(window, Qt.Key.Key_Right)
            self.assertNotEqual(tuple(window.viewer.hist.getLevels()), before)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
