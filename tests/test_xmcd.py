from __future__ import annotations

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.theme import widget_role
from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QStyle, QStyleOptionSpinBox
from scipy import ndimage as ndi
from scipy.ndimage import shift as nd_shift

from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, rotate_axes
from pyathina.models import ImageStack
from pyathina.operands import history_in
from pyathina.xmcd import (
    DOMAIN_SEGMENTATION_METADATA_KEY,
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    InteractiveImageCalculationWindow,
    InteractiveXMCDWindow,
    _affine_matrix_from_point_pairs,
    _warp_image_with_affine,
    calculate_image_expression_stack,
    calculate_averaged_xmcd,
    calculate_xmcd_combinations,
    calculate_xmcd_stack,
    evaluate_image_expression,
    random_sample_xmcd_indices,
    segment_domains,
    split_stack_xmcd_indices,
)
from pyathina.xmld import compile_fit_function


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

    def test_three_point_affine_matrix_and_image_warp(self) -> None:
        source = np.asarray([[1.0, 1.0], [5.0, 1.0], [1.0, 5.0]])
        destination = source + np.asarray([2.0, -1.0])
        matrix = _affine_matrix_from_point_pairs(source, destination)
        np.testing.assert_allclose(
            matrix,
            [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]],
            atol=1e-12,
        )
        image = np.zeros((8, 8), dtype=np.float64)
        image[4, 2] = 1.0
        warped = _warp_image_with_affine(image, matrix)
        self.assertAlmostEqual(warped[3, 4], 1.0)

    def test_calculation_rejects_mismatched_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            calculate_xmcd_stack(
                ImageStack(np.zeros((1, 3, 4)), name="w1"),
                ImageStack(np.zeros((1, 3, 5)), name="w2"),
            )

    def test_image_expression_calculation_supports_math_functions(self) -> None:
        w1 = ImageStack(np.full((1, 2, 2), 5.0), name="w1")
        w2 = ImageStack(np.full((1, 2, 2), 10.0), name="w2")

        result = calculate_image_expression_stack(
            w1,
            w2,
            expression="w1-2*log(w2)",
        )

        np.testing.assert_allclose(result.data, 3.0)
        np.testing.assert_array_equal(result.x_coords, w1.x_coords)

    def test_where_takes_a_comparison(self) -> None:
        """where(…) is offered, so its condition can be written: one
        comparison at a time (a < b < c is refused), and none that orders
        complex values (NumPy orders them by their real parts)."""
        w1 = np.array([[[-1.0, 2.0], [3.0, -4.0]]])
        w2 = np.array([[[0.05, 1.0], [0.2, 0.0]]])
        np.testing.assert_array_equal(
            evaluate_image_expression("where(w1 > 0, w1, 0)", w1, w2), [[[0.0, 2.0], [3.0, 0.0]]]
        )
        np.testing.assert_array_equal(
            evaluate_image_expression("where(w2 >= 0.2, w1/w2, nan)", w1, w2),
            [[[np.nan, 2.0], [15.0, np.nan]]],
        )
        np.testing.assert_array_equal(
            evaluate_image_expression("(w1 != 2) + (w1 <= -1) + (w1 == 3)", w1, w2),
            [[[2.0, 0.0], [2.0, 2.0]]],
        )
        with self.assertRaisesRegex(ValueError, "two values at a time"):
            evaluate_image_expression("where(0 < w1 < 3, w1, 0)", w1, w2)
        with self.assertRaisesRegex(ValueError, "compares real values"):
            evaluate_image_expression("where(w1 < 0, 0, w1)", w1 + 1j, w2)
        np.testing.assert_array_equal(
            evaluate_image_expression("abs(w1) < 2", w1 + 0j, w2), [[[1.0, 0.0], [0.0, 0.0]]]
        )

    def test_image_expression_rejects_unsafe_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported formula function"):
            evaluate_image_expression(
                "__import__('os')",
                np.ones((1, 2, 2)),
                np.ones((1, 2, 2)),
            )

    def test_signed_domain_segmentation_labels_positive_and_negative_domains(
        self,
    ) -> None:
        source = ImageStack(
            np.array(
                [
                    [
                        [-3.0, -2.0, 0.0],
                        [-2.5, 0.1, 2.5],
                        [0.0, 2.0, 3.0],
                    ]
                ]
            ),
            name="domains",
        )

        result = segment_domains(
            source,
            method="manual",
            mode="signed",
            manual_threshold=1.0,
            min_size=0,
            fill_holes=False,
        )

        expected = np.array(
            [
                [
                    [1, 1, 0],
                    [1, 0, 2],
                    [0, 2, 2],
                ]
            ],
            dtype=np.uint16,
        )
        np.testing.assert_array_equal(result.data, expected)
        metadata = result.data_array.attrs[DOMAIN_SEGMENTATION_METADATA_KEY]
        self.assertEqual(metadata["mode"], "signed")
        self.assertEqual(metadata["layers"][0]["threshold"], 1.0)

    def test_filled_holes_keep_a_domain_of_the_other_sign(self) -> None:
        # A negative domain inside a positive one, and a positive one inside
        # a negative one: filling holes fills neither (the negative one became
        # positive), but fills a neutral hole and a speck too small to keep.
        image = np.ones((40, 40))
        image[10:20, 10:20] = -1.0  # negative inside positive
        image[30, 30] = 0.0  # a neutral hole in the positive domain
        image[5, 32:34] = -1.0  # a negative speck of 2 pixels
        inverted = -image
        for data, inner, outer in ((image, 1, 2), (inverted, 2, 1)):
            labels = segment_domains(
                ImageStack(data[None], name="nested"),
                method="manual",
                mode="signed",
                manual_threshold=0.5,
                min_size=4,
                fill_holes=True,
            ).data[0]
            self.assertTrue(np.all(labels[10:20, 10:20] == inner))
            self.assertEqual(labels[2, 2], outer)
            self.assertEqual(labels[30, 30], outer)
            self.assertTrue(np.all(labels[5, 32:34] == outer))

    def test_a_filled_hole_leaves_out_the_pixels_without_a_value(self) -> None:
        # They were domain in the saved map, and not in the shares of the history.
        image = np.full((40, 40), -1.0)
        image[5:35, 5:35] = 1.0
        image[10:20, 10:20] = np.nan
        image[14, 14] = -1.0  # inside the patch, and with a value: filled
        for mode in ("bright", "dark", "signed", "connected"):
            with self.subTest(mode=mode):
                result = segment_domains(
                    ImageStack((-image if mode == "dark" else image)[None], name="Fe"),
                    method="manual", mode=mode, manual_threshold=0.0, min_size=1, fill_holes=True,
                )
                labels = result.data[0]
                self.assertTrue(np.all(labels[np.isnan(image)] == 0))
                self.assertEqual(labels[14, 14], 1 if mode == "signed" else labels[6, 6])
                layer = result.data_array.attrs["DomainSegmentation"]["layers"][0]
                self.assertEqual(layer["pixel_counts"][int(labels[6, 6])], int((labels == labels[6, 6]).sum()))
                self.assertEqual(int((labels == labels[6, 6]).sum()), 800 + (mode != "signed"))

    def test_a_hole_takes_the_sign_of_the_domain_around_it(self) -> None:
        # A neutral hole in a negative domain that lies in a positive one is
        # enclosed by both signs: it is negative, the domain around it (it
        # came out positive). And the other way round.
        image = np.ones((40, 40))
        image[10:30, 10:30] = -1.0  # negative inside positive
        image[17:23, 17:23] = 0.0  # a neutral hole inside the negative one
        image[3, 3] = 0.0  # a neutral hole in the positive domain
        for data, inner, outer in ((image, 1, 2), (-image, 2, 1)):
            labels = segment_domains(
                ImageStack(data[None], name="nested holes"),
                method="manual",
                mode="signed",
                manual_threshold=0.5,
                min_size=1,
                fill_holes=True,
            ).data[0]
            self.assertTrue(np.all(labels[10:30, 10:30] == inner))
            self.assertTrue(np.all(labels[17:23, 17:23] == inner))
            self.assertEqual(labels[3, 3], outer)
            self.assertEqual(labels[0, 0], outer)

    def test_connected_domain_segmentation_removes_small_objects(self) -> None:
        source = ImageStack(
            np.array(
                [
                    [
                        [5.0, 5.0, 0.0, 0.0],
                        [5.0, 5.0, 0.0, 0.0],
                        [0.0, 0.0, 5.0, 0.0],
                    ]
                ]
            ),
            name="connected",
        )

        result = segment_domains(
            source,
            method="manual",
            mode="connected",
            manual_threshold=1.0,
            min_size=2,
            fill_holes=False,
        )

        expected = np.array(
            [
                [
                    [1, 1, 0, 0],
                    [1, 1, 0, 0],
                    [0, 0, 0, 0],
                ]
            ],
            dtype=np.uint16,
        )
        np.testing.assert_array_equal(result.data, expected)
        metadata = result.data_array.attrs[DOMAIN_SEGMENTATION_METADATA_KEY]
        self.assertEqual(metadata["layers"][0]["domain_count"], 1)

    def test_interactive_image_calculation_updates_formula_and_drift(self) -> None:
        w1 = ImageStack(np.full((1, 5, 6), 5.0), name="w1")
        w2_data = np.ones((1, 5, 6), dtype=np.float64)
        w2_data[0, 2, 2] = 10.0
        w2 = ImageStack(w2_data, name="w2")

        window = InteractiveImageCalculationWindow(
            w1,
            w2,
            w1_name="w1",
            w2_name="w2",
        )
        self.addCleanup(window.close)
        window.edit_expression.setText("w1-2*log(w2)")
        window.recalculate()

        self.assertEqual(window.expression, "w1-2*log(w2)")
        self.assertAlmostEqual(window.result_stack().data[0, 2, 2], 3.0)
        self.assertEqual(window.chk_second_operation.text(), "Second operation")
        self.assertTrue(window.edit_second_expression.isHidden())
        self.assertTrue(window.sum_viewer.isHidden())
        window.chk_second_operation.setChecked(True)
        window.edit_second_expression.setText("w1+w2")
        window.recalculate()
        self.assertFalse(window.edit_second_expression.isHidden())
        self.assertFalse(window.sum_viewer.isHidden())
        np.testing.assert_allclose(
            window.sum_viewer.current_image,
            w1.data[0] + w2_data[0],
        )
        window.spin_drift.setValue(1.0)
        QTest.keyClick(window, Qt.Key.Key_Right)
        self.assertEqual(window.drift_yx, (0.0, 1.0))
        shifted = nd_shift(
            w2_data,
            shift=(0.0, 0.0, 1.0),
            order=1,
            mode="nearest",
            prefilter=False,
        )
        np.testing.assert_allclose(
            window.sum_viewer.current_image,
            w1.data[0] + shifted[0],
        )
        window.btn_restore.click()
        self.assertEqual(window.expression, "w1-w2")
        self.assertEqual(window.second_expression, "w1+w2")
        self.assertFalse(window.chk_second_operation.isChecked())
        self.assertTrue(window.edit_second_expression.isHidden())
        self.assertTrue(window.sum_viewer.isHidden())
        self.assertEqual(window.drift_yx, (0.0, 0.0))

    def test_interactive_calculation_align_keeps_w2_and_the_second_result(self) -> None:
        """Second operation ticked: Align shows w2 in the right pane also
        after an arrow key (the second result took its place), and the
        second result is back there when Align ends (the pane was left
        hidden)."""
        w1 = ImageStack(np.full((1, 5, 6), 5.0), name="w1")
        w2_data = np.arange(30, dtype=np.float64).reshape(1, 5, 6)
        window = InteractiveImageCalculationWindow(
            w1, ImageStack(w2_data, name="w2"), w1_name="w1", w2_name="w2"
        )
        self.addCleanup(window.close)
        window.chk_second_operation.setChecked(True)
        window.btn_align.setChecked(True)
        window.spin_drift.setValue(1.0)
        window.drift(0, 1)
        moved = nd_shift(w2_data[0], (0.0, 1.0), order=1, mode="nearest")
        np.testing.assert_allclose(window.sum_viewer.current_image, moved)
        window.btn_align.setChecked(False)
        self.assertFalse(window.sum_viewer.isHidden())
        np.testing.assert_allclose(window.sum_viewer.current_image, w1.data[0] + moved)

    def test_split_stack_xmcd_uses_sequential_halves(self) -> None:
        source = ImageStack(
            np.stack(
                [
                    np.full((2, 3), value, dtype=np.float64)
                    for value in (8.0, 10.0, 12.0, 2.0, 4.0)
                ]
            ),
            name="split-source",
        )
        w1, w2 = split_stack_xmcd_indices(source.n_images)
        result = calculate_averaged_xmcd(source, w1, w2)

        self.assertEqual(w1, [0, 1, 2])
        self.assertEqual(w2, [3, 4])
        np.testing.assert_allclose(result.data, (10.0 - 3.0) / 13.0)
        np.testing.assert_array_equal(result.x_coords, source.x_coords)
        np.testing.assert_array_equal(result.y_coords, source.y_coords)

    def test_a_sum_that_is_zero_but_for_rounding_gives_nothing(self) -> None:
        # 0.1 + 0.2 - 0.1 - 0.2 is 0, or 1e-17 in another order: the XMCD was 1 or -1.
        dark, light = [0.1, 0.2, -0.1, -0.2], [90.0, 110.0, 95.0, 105.0]
        source = ImageStack(np.array([dark, light]).T[:, None, :])
        for first, second in (((3, 2, 0, 1), (0, 2, 1, 3)), ((0, 2, 3, 1), (0, 1, 3, 2)), ((0, 3, 1, 2), (1, 3, 0, 2))):
            with self.subTest(first=first, second=second):
                np.testing.assert_allclose(calculate_averaged_xmcd(source, first, second).data[0, 0], [np.nan, 0.0], atol=1e-12)
        # One layer each is taken as it is.
        pair = ImageStack(np.array([1.0, -1.0 + 2.0**-52])[:, None, None])
        self.assertGreater(calculate_averaged_xmcd(pair, [0], [1]).data[0, 0, 0], 1e15)

    def test_random_xmcd_sampling_is_disjoint_or_overlapping_by_n(self) -> None:
        first, second, seed = random_sample_xmcd_indices(
            10,
            5,
            seed=123,
        )
        self.assertEqual(seed, 123)
        self.assertEqual(len(first), 5)
        self.assertEqual(len(second), 5)
        self.assertFalse(set(first).intersection(second))

        first, second, seed = random_sample_xmcd_indices(
            10,
            6,
            seed=456,
        )
        self.assertEqual(seed, 456)
        self.assertEqual(len(first), 6)
        self.assertEqual(len(second), 6)
        self.assertTrue(set(first).intersection(second))
        self.assertEqual(len(set(first)), 6)
        self.assertEqual(len(set(second)), 6)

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
            self.assertEqual(window.chk_show_sum.text(), "Show sum")
            self.assertTrue(window.sum_viewer.isHidden())
            window.chk_show_sum.setChecked(True)
            self.assertFalse(window.sum_viewer.isHidden())
            np.testing.assert_array_equal(
                window.sum_viewer.current_image,
                first[0] + second[0],
            )
            self.assertFalse(hasattr(window, "btn_right"))
            # A drift step typed, Return, and the arrows move w2.
            self.assertIs(window.focusWidget(), window.viewer)
            window.spin_drift.setFocus()
            window.spin_drift.selectAll()
            QTest.keyClicks(window.spin_drift, "2")
            QTest.keyClick(window.spin_drift, Qt.Key.Key_Return)
            self._wait_for(lambda: window.focusWidget() is window.viewer)
            QTest.keyClick(window.focusWidget(), Qt.Key.Key_Right)
            QTest.keyClick(window.focusWidget(), Qt.Key.Key_Down)

            self.assertEqual(window.spin_drift.value(), 2.0)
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
            np.testing.assert_array_equal(
                window.sum_viewer.current_image,
                first[0] + expected_shifted[0],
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

    def _wait_for(self, condition, timeout: float = 5.0) -> None:
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            QTest.qWait(5)
        self.assertTrue(condition())

    def _interactive(self, w1, w2, kind=InteractiveXMCDWindow, **ranges):
        stacks = [
            ImageStack(np.asarray(values, dtype=float)[None], name=name).with_linear_axis_ranges(**ranges)
            for name, values in (("w1", w1), ("w2", w2))
        ]
        window = kind(*stacks, w1_name="w1", w2_name="w2")
        self.addCleanup(window.close)
        return window

    def test_a_value_too_many_never_overwrites_an_image(self) -> None:
        # numpy writes the result into an argument too many: sqrt(w1, w2)
        # took the dataset w2 for it (2026-12-13).
        w1, w2 = np.full((1, 4, 4), 4.0), np.full((1, 4, 4), 9.0)
        for formula in (
            "sqrt(w1, w2)", "abs(w1, w2)", "phase(w1, 1)", "maximum(w1)", "where(w1, w2)", "exp()",
            "w1 + log(w2, w1)",
        ):
            with self.subTest(formula=formula), self.assertRaisesRegex(ValueError, "value"):
                evaluate_image_expression(formula, w1, w2)
        for formula, right in (
            ("maximum(w1, w2, w1)", 9.0), ("minimum(w2, w1, w2, 3)", 3.0), ("where(w1 - 4, w1, w2)", 9.0),
        ):
            with self.subTest(formula=formula):
                np.testing.assert_array_equal(evaluate_image_expression(formula, w1, w2), right)
        np.testing.assert_array_equal((w1, w2), np.array([4.0, 9.0])[:, None, None, None] * np.ones((1, 4, 4)))
        with self.assertRaisesRegex(ValueError, "takes one value"):
            compile_fit_function("K0 + K1*sin(x, K2)")

    def test_arrow_keys_belong_to_the_field_that_is_edited(self) -> None:
        # ← to correct a digit moved w2, and the digits typed were lost.
        window = self._interactive(np.ones((6, 8)), np.ones((6, 8)))
        field = window.spin_factor.lineEdit()
        window.spin_factor.setFocus()
        window.spin_factor.selectAll()
        QTest.keyClicks(window.spin_factor, "1.25")
        QTest.keyClick(window.spin_factor, Qt.Key.Key_Left)
        self.assertEqual(field.cursorPosition(), 3)
        QTest.keyClick(window.spin_factor, Qt.Key.Key_Up)
        self.assertGreater(window.factor, 1.25)
        low = window.hist_levels.edit_low
        window.btn_hist.setChecked(True)
        low.setFocus()
        low.setText("0.5")
        for key in (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_Down):
            QTest.keyClick(low, key)
        self.assertEqual((low.text(), low.cursorPosition()), ("0.5", 2))
        self.assertEqual(window.drift_yx, (0.0, 0.0))

    def test_arrow_keys_move_w2_after_a_step_by_mouse(self) -> None:
        # A click on the little arrows of Drift px gave it the keys.
        window = self._interactive(np.ones((6, 8)), np.ones((6, 8)))
        window.show()
        box = window.spin_drift
        option = QStyleOptionSpinBox()
        box.initStyleOption(option)
        up = box.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxUp, box
        )
        box.setFocus()
        step = box.value() + box.singleStep()
        QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=up.center())
        self.assertEqual(box.value(), step)
        self._wait_for(lambda: window.focusWidget() is window.viewer)
        QTest.keyClick(window.focusWidget(), Qt.Key.Key_Right)
        self.assertEqual((box.value(), window.drift_yx), (step, (0.0, step)))
        # A click into its text leaves them there, to correct a digit.
        QTest.mouseClick(box.lineEdit(), Qt.MouseButton.LeftButton)
        box.lineEdit().setFocus()
        QTest.qWait(20)
        QTest.keyClick(box.lineEdit(), Qt.Key.Key_Left)
        self.assertEqual(window.drift_yx, (0.0, step))

    def test_arrow_keys_move_w2_as_seen_on_falling_axes(self) -> None:
        # Rows of falling y are drawn from the bottom up: ↑ is the next row.
        window = self._interactive(
            np.ones((6, 8)), np.ones((6, 8)), x_range=(7.0, 0.0), y_range=(5.0, 0.0)
        )
        QTest.keyClick(window.viewer, Qt.Key.Key_Up)
        self.assertEqual(window.drift_yx, (1.0, 0.0))
        QTest.keyClick(window.viewer, Qt.Key.Key_Right)
        self.assertEqual(window.drift_yx, (1.0, -1.0))

    def test_statistics_of_every_shape_of_area(self) -> None:
        # w1 is 30 in a disk and 10 around it; only a rectangle was counted.
        rows, columns = np.indices((21, 25))
        disk = (columns - 12) ** 2 + (rows - 10) ** 2 <= 16
        window = self._interactive(np.where(disk, 30.0, 10.0), np.full((21, 25), 10.0))
        window.viewer.set_selection_geometry({"type": "circle", "bounds": [7.9, 5.9, 8.2, 8.2]})
        stats = window.statistics()
        self.assertEqual((stats["scope"], stats["roi"]["type"]), ("ROI", "circle"))
        self.assertIsNone(stats["roi_bounds"])
        self.assertEqual((stats["w1"]["count"], stats["w1"]["mean"]), (int(disk.sum()), 30.0))
        self.assertEqual(stats["xmcd"]["mean"], 0.5)
        window.viewer.set_selection_geometry({"type": "rectangle", "bounds": [7.6, 9.6, 8.8, 0.8]})
        stats = window.statistics()
        self.assertEqual(stats["roi_bounds"], (7.6, 9.6, 8.8, 0.8))
        self.assertEqual((stats["w1"]["count"], stats["w1"]["mean"]), (9, 30.0))
        window.viewer.remove_area_selection()
        stats = window.statistics()
        self.assertEqual((stats["scope"], stats["w1"]["count"]), ("full image", 21 * 25))

    def test_statistics_without_the_border_of_a_shifted_w2(self) -> None:
        # An XMC(L)D of 0.1 in every pixel that both images have. Where w2,
        # moved back by 4 px, only repeats its border, it is any other number.
        scene = np.random.default_rng(5).uniform(500.0, 1500.0, (20, 34))
        w1, w2 = 1.1 * scene[:, 4:], 0.9 * scene[:, :-4]
        for kind in (InteractiveXMCDWindow, InteractiveImageCalculationWindow):
            with self.subTest(kind=kind.__name__):
                window = kind(ImageStack(w1[None]), ImageStack(w2[None]), w1_name="w1", w2_name="w2")
                self.addCleanup(window.close)
                if kind is InteractiveImageCalculationWindow:
                    window.edit_expression.setText("(w1-w2)/(w1+w2)")
                    window.edit_second_expression.setText("w1/w2")
                    window.chk_second_operation.setChecked(True)
                window._drift_yx[:] = [0.0, -4.0]
                window._resample_w2()
                window.recalculate()
                stats = window.statistics()
                means = {"xmcd": 0.1} if "xmcd" in stats else {"result": 0.1, "second_result": 1.1 / 0.9}
                for name, mean in means.items():
                    self.assertEqual(stats[name]["count"], 20 * 26)
                    self.assertAlmostEqual(stats[name]["mean"], mean, places=12)
                    self.assertAlmostEqual(stats[name]["std"], 0.0, places=12)
                window.viewer.set_selection_geometry({"type": "rectangle", "bounds": [21.6, 1.6, 7.8, 2.8]})
                stats = window.statistics()  # columns 22 to 29, of which 26 to 29 are the border
                self.assertEqual([stats[name]["count"] for name in means], [3 * 4] * len(means))

    def test_statistics_follow_the_axes_of_the_result(self) -> None:
        # w1 is brighter in the six columns that w2 left: nowhere else is a signal.
        w1 = np.full((24, 40), 100.0)
        w1[:, :6] = 200.0
        window = self._interactive(w1, np.full((24, 40), 100.0))
        window.spin_drift.setValue(6.0)
        QTest.keyClick(window, Qt.Key.Key_Right)
        window.btn_show_stats.setChecked(True)
        self.assertIn("XMCD: avg 0, std 0, rms 0 (n=816)", window.lbl_stats.text())
        # The last four bring it back by way of the layers, each then one image.
        for order, count in (("YXZ", 816), ("YXZ", 816), ("ZXY", 34), ("XZY", 0), ("YXZ", 0), ("ZXY", 816)):
            turned = rotate_axes(window.result_stack(), order)
            turned.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                *history_in(window.stack.data_array.attrs), {"operation": "rotate_axes", "permutation": order},
            ]
            window.set_stack(turned)
            with self.subTest(shape=turned.data.shape):
                found = window.statistics()["xmcd"]
                self.assertEqual(found["count"], count)
                if count:
                    self.assertEqual((found["mean"], found["std"]), (0.0, 0.0))
                    self.assertIn(f"XMCD: avg 0, std 0, rms 0 (n={count})", window.lbl_stats.text())
        self.assertEqual(window.stack.data.shape, (1, 24, 40))

    def test_statistics_follow_a_filter(self) -> None:
        w1 = np.full((24, 40), 100.0)
        w1[1::3, 1::3] = 300.0
        window = self._interactive(w1, np.full((24, 40), 100.0))
        window.btn_show_stats.setChecked(True)
        self.assertIn("n=960", window.lbl_stats.text())
        self.assertNotIn("XMCD: avg 0,", window.lbl_stats.text())
        window.set_stack(ImageStack(ndi.median_filter(window.result_stack().data, size=(1, 3, 3))))
        self.assertIn("XMCD: avg 0, std 0, rms 0 (n=960)", window.lbl_stats.text())

    def test_the_xmcd_of_the_means_where_w2_averages_to_zero(self) -> None:
        w2 = np.full((8, 10), 25.0)
        w2[2:4] = 0.0
        w2[4:6] = [[10.0], [-10.0]]
        w2[6:] = -100.0
        window = self._interactive(np.full((8, 10), 100.0), w2)
        for row, of_means, ratio in ((0, 0.6, 4.0), (2, 1.0, np.nan), (4, 1.0, np.nan), (6, np.nan, -1.0)):
            window.viewer.set_selection_geometry({"type": "rectangle", "bounds": [-0.5, row - 0.5, 10.0, 2.0]})
            with self.subTest(row=row):
                stats = window.statistics()
                np.testing.assert_allclose(stats["xmcd_of_the_means"], of_means, rtol=1e-12)
                np.testing.assert_allclose(stats["mean_ratio_w1_to_w2_scaled"], ratio, rtol=1e-12)

    def test_drift_and_warp_that_cancel_change_nothing(self) -> None:
        # The warp took back what the drift had moved over the border, where
        # only the edge was left.
        scene = np.full((60, 80), 100.0)
        scene[:, :8] = scene[:, -5:] = 200.0
        for drift, warp, outside in ((8.0, -8.0, 0), (-8.0, 8.0, 0), (8.0, -6.0, 2 * 60), (1.5, -1.5, 0)):
            window = self._interactive(scene, np.roll(scene, -2, axis=1) if outside else scene)
            window.chk_zero.setChecked(True)
            window._zero_roi.setPos((-0.5, -0.5), finish=False)
            window._zero_roi.setSize((80.0, 60.0), finish=False)
            window._drift_yx[:] = [0.0, drift]
            window._show_warp([[1.0, 0.0, warp], [0.0, 1.0, 0.0]])
            with self.subTest(drift=drift, warp=warp):
                self.assertAlmostEqual(window.factor, 1.0, places=12)
                stats = window.statistics()
                self.assertEqual(stats["xmcd"]["count"], 80 * 60 - outside)
                self.assertAlmostEqual(stats["xmcd"]["rms"], 0.0, places=12)

    def test_a_result_is_that_of_the_formula_and_the_drift(self) -> None:
        columns = np.tile(np.arange(40.0), (10, 1))
        window = self._interactive(np.full((10, 40), 100.0), columns, InteractiveImageCalculationWindow)
        window.edit_expression.setText("w1-")
        window.edit_expression.editingFinished.emit()
        window.spin_drift.setValue(4.0)
        window.drift(0, 1)
        self.assertFalse(window.calculated())
        window.edit_expression.setText("w1-w2")  # as before the mistake
        self.assertTrue(window.calculated())
        self.assertEqual(window.result_stack().data[0, 0, 20], 100.0 - 16.0)
        self.assertEqual(window.statistics()["formula_error"], "")

    def test_the_second_result_is_that_of_its_formula(self) -> None:
        columns = np.tile(np.arange(40.0), (10, 1))
        window = self._interactive(np.full((10, 40), 100.0), columns, InteractiveImageCalculationWindow)
        window.chk_second_operation.setChecked(True)
        self.assertEqual(window.statistics()["second_result"]["mean"], 119.5)
        window.set_stack(ImageStack(window.result_stack().data + 1.0))  # worked on since
        window.edit_second_expression.setText("w1*2")  # typed only
        self.assertEqual(window.statistics()["second_formula"], "w1+w2")
        self.assertTrue(window.calculated())
        stats = window.statistics()
        self.assertEqual((stats["second_formula"], stats["second_result"]["mean"]), ("w1*2", 200.0))
        self.assertEqual(stats["result"]["mean"], 81.5)  # the first stays as it is
        window.edit_second_expression.setText("w1-")
        self.assertTrue(window.calculated())
        stats = window.statistics()
        self.assertEqual((stats["second_formula"], stats["second_result"]), ("w1-", None))
        self.assertTrue(stats["second_formula_error"])

    def test_statistics_of_a_result_cropped_by_itself(self) -> None:
        rows, columns = np.indices((12, 14))
        window = self._interactive(100.0 * rows + columns, np.ones((12, 14)))
        window.set_stack(
            ImageStack(window.result_stack().data[:, 4:, 6:]).with_linear_axis_ranges(
                x_range=(6.0, 13.0), y_range=(4.0, 11.0)
            )
        )
        self.assertEqual(window.statistics()["w1"]["count"], 12 * 14)
        window.viewer.set_selection_geometry({"type": "rectangle", "bounds": [7.6, 5.6, 1.8, 0.8]})
        stats = window.statistics()  # x = 8 and 9 in row 6, not in row 2
        self.assertEqual((stats["w1"]["count"], stats["w1"]["mean"]), (2, 608.5))
        w1 = np.array([608.0, 609.0])
        self.assertAlmostEqual(stats["xmcd"]["mean"], float(np.mean((w1 - 1) / (w1 + 1))))

    def test_typed_levels_are_the_result_s_not_the_sum_s(self) -> None:
        window = self._interactive(*np.random.default_rng(0).uniform(900.0, 1100.0, (2, 12, 14)))
        window.chk_show_sum.setChecked(True)
        window.btn_hist.setChecked(True)
        window.recalculate()
        levels = window.hist_levels
        sum_levels = window.sum_viewer.hist.getLevels()
        self.assertLess(float(levels.edit_high.text()), 1.0)  # it showed the sum's
        levels.edit_low.setText("-0.06")
        levels.edit_high.setText("0.06")
        levels.apply_fields()
        np.testing.assert_allclose(window.viewer.hist.getLevels(), (-0.06, 0.06))
        np.testing.assert_allclose(window.sum_viewer.hist.getLevels(), sum_levels)
        window.btn_align.setChecked(True)  # w1 beside w2: the same for both
        levels.edit_low.setText("950")
        levels.edit_high.setText("1050")
        levels.apply_fields()
        for viewer in (window.viewer, window.sum_viewer):
            np.testing.assert_allclose(viewer.hist.getLevels(), (950.0, 1050.0))

    def test_a_formula_that_cannot_be_calculated_says_so(self) -> None:
        window = self._interactive(
            np.full((4, 5), 6.0), np.full((4, 5), 2.0), InteractiveImageCalculationWindow
        )
        self.assertTrue(window.calculated())
        self.assertTrue(window.lbl_stats.isHidden())
        for wrong in ("w1*w2)", "w1/(1/0)", "w3"):
            with self.subTest(wrong):
                window.edit_expression.setText(wrong)
                window.edit_expression.editingFinished.emit()
                self.assertFalse(window.lbl_stats.isHidden())
                self.assertIn("ormula error: ", window.lbl_stats.text())
                self.assertFalse(window.calculated())
                np.testing.assert_array_equal(window.result_stack().data, 4.0)  # w1-w2
        window.btn_show_stats.setChecked(True)
        self.assertIn("Result: avg 4", window.lbl_stats.text())
        window.btn_show_stats.setChecked(False)
        self.assertFalse(window.lbl_stats.isHidden())
        window.edit_expression.setText("w1*w2")  # typed only: Save calculates it
        self.assertTrue(window.calculated())
        np.testing.assert_array_equal(window.result_stack().data, 12.0)
        self.assertTrue(window.lbl_stats.isHidden())

    def test_interactive_sum_button_and_three_cursor_warp(self) -> None:
        first = np.full((1, 9, 9), 5.0)
        second = np.zeros((1, 9, 9))
        second[0, 4, 5] = 2.0
        window = InteractiveXMCDWindow(
            ImageStack(first, name="w1"),
            ImageStack(second, name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            self.assertFalse(window.chk_show_sum.isChecked())
            self.assertEqual(widget_role(window.chk_show_sum), "tool")
            window.chk_show_sum.click()
            self.assertTrue(window.chk_show_sum.isChecked())
            self.assertFalse(window.sum_viewer.isHidden())
            self.assertEqual(widget_role(window.chk_show_sum), "tool")
            np.testing.assert_array_equal(
                window.sum_viewer.current_image,
                first[0] + second[0],
            )

            window.btn_warp_image.click()
            self.assertIsNotNone(window._warp_window)
            reference_button = window._warp_window.btn_reference
            np.testing.assert_array_equal(
                window._warp_window.viewer.current_image,
                first[0],
            )
            self.assertTrue(
                all(target.isVisible() for target in window._warp_targets)
            )
            self.assertEqual(widget_role(reference_button), "tool")
            reference_button.click()
            reference = window._warp_reference_points.copy()
            np.testing.assert_array_equal(
                window._warp_window.viewer.current_image,
                second[0],
            )
            self.assertEqual(widget_role(reference_button), "tool_on")

            window.drift(0, 1)
            translated = nd_shift(
                second[0],
                shift=(0.0, 1.0),
                order=1,
                mode="nearest",
                prefilter=False,
            )
            np.testing.assert_allclose(
                window._warp_window.viewer.current_image,
                translated,
            )
            window.drift(0, -1)

            moved = reference + np.asarray([1.0, 0.0])
            window._set_target_positions(moved)
            window._warp_target_moved(0)
            np.testing.assert_allclose(
                window._warp_matrix,
                [[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                atol=1e-10,
            )
            expected = nd_shift(
                second,
                shift=(0.0, 0.0, -1.0),
                order=1,
                mode="nearest",
                prefilter=False,
            )
            np.testing.assert_allclose(
                window._w2_shifted,
                expected,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                window.sum_viewer.current_image,
                first[0] + expected[0],
            )

            window.restore()
            np.testing.assert_allclose(
                window._warp_reference_points,
                reference,
            )
            np.testing.assert_allclose(
                window._target_positions(),
                reference,
            )
            np.testing.assert_allclose(
                window._warp_matrix,
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            )
            np.testing.assert_array_equal(window._w2_shifted, second)
            self.assertEqual(widget_role(reference_button), "tool_on")

            window.chk_show_sum.click()
            self.assertTrue(window.sum_viewer.isHidden())
            self.assertIsNone(window.sum_viewer.current_image)
            window.btn_warp_image.click()
            self.assertIsNone(window._warp_window)
            self.assertEqual(window._warp_targets, [])
            window.btn_warp_image.click()
            self.assertIsNone(window._warp_reference_points)
            np.testing.assert_array_equal(
                window._warp_window.viewer.current_image,
                first[0],
            )
            window.btn_warp_image.click()
        finally:
            window.close()

    def test_the_record_says_whether_w2_is_warped(self) -> None:
        # It said whether the warp window was open: a result saved after
        # that was closed said "not enabled" beside the matrix it used.
        window = self._interactive(np.full((9, 9), 5.0), np.eye(9))
        self.assertIs(window.warp_state()["enabled"], False)
        window.btn_warp_image.click()
        window._warp_window.btn_reference.click()
        self.assertIs(window.warp_state()["enabled"], False)  # w2 as it is
        window._set_target_positions(window._target_positions() + [1.0, 0.0])
        window._warp_target_moved(0)
        self.assertIs(window.warp_state()["enabled"], False)  # a preview until it is applied
        window._warp_window.btn_apply.click()  # closes the warp window
        self.assertIsNone(window._warp_window)
        state = window.warp_state()
        self.assertIs(state["enabled"], True)
        np.testing.assert_allclose(state["affine_matrix_xy"], [[1, 0, -1], [0, 1, 0]], atol=1e-10)
        window.restore()
        self.assertIs(window.warp_state()["enabled"], False)

    def test_the_sum_follows_the_factor(self) -> None:
        # It stayed w1 + w2 while the XMCD beside it divided by w1 + f·w2.
        window = self._interactive(np.full((6, 8), 5.0), np.full((6, 8), 0.7))
        window.chk_show_sum.click()
        np.testing.assert_array_equal(window.sum_viewer.current_image, 5.0 + 0.7)
        window.spin_factor.setValue(4.0)
        np.testing.assert_allclose(window.sum_viewer.current_image, 7.8, rtol=1e-12)
        np.testing.assert_allclose(window.viewer.current_image, (5.0 - 2.8) / 7.8, rtol=1e-12)
        window.chk_show_sum.click()
        window.spin_factor.setValue(2.0)
        window.chk_show_sum.click()
        np.testing.assert_allclose(window.sum_viewer.current_image, 6.4, rtol=1e-12)

    def test_warp_cursors_are_on_w1_s_axes_when_w2_has_others(self) -> None:
        """w1 in µm, w2 (w1 moved by 3 rows and -2 columns) in pixels: the
        warp window shows w2 on w1's axes, as the reference cursors were
        placed, and the warp is the translation (2, -3) px in (x, y). It
        took the reference cursors to w2's pixels: a twenty-fold shrink."""
        rng = np.random.default_rng(4)
        from scipy.ndimage import gaussian_filter

        base = gaussian_filter(rng.random((40, 48)), 3.0)
        moved = nd_shift(base, (3.0, -2.0), order=1, mode="nearest")
        step = 0.05
        in_um = xr.DataArray(
            base[None], dims=("z", "y", "x"),
            coords={"z": [0.0], "y": np.arange(40) * step, "x": np.arange(48) * step},
        )
        w1 = ImageStack(in_um.values, name="w1", data_array=in_um)
        w2 = ImageStack(moved[None], name="w2")  # axes in pixels
        window = InteractiveXMCDWindow(w1, w2, w1_name="w1", w2_name="w2")
        try:
            window.btn_warp_image.click()
            landmarks = np.array([[12.0, 10.0], [34.0, 12.0], [22.0, 30.0]])
            window._set_target_positions(landmarks * step)
            window._warp_window.btn_reference.click()
            np.testing.assert_allclose(window._warp_window.viewer.x_coords, w1.x_coords)
            window._set_target_positions((landmarks + [-2.0, 3.0]) * step)
            window._warp_target_moved(0)
            np.testing.assert_allclose(
                window._warp_matrix, [[1.0, 0.0, 2.0], [0.0, 1.0, -3.0]], atol=1e-9
            )
            inner = (slice(6, -6), slice(6, -6))
            np.testing.assert_allclose(window._w2_shifted[0][inner], base[inner], atol=1e-9)
        finally:
            window.close()

    def test_moving_w2_moves_a_gap_without_widening_it(self) -> None:
        """A pixel without a value (NaN) in w2 stays one pixel after a move
        by a whole pixel, by the arrow keys or by a warp (it became a 2 x 2
        block: a weight of 0 times NaN is NaN)."""
        w2_data = np.arange(80, dtype=np.float64).reshape(1, 8, 10) + 1.0
        w2_data[0, 3, 4] = np.nan
        window = InteractiveXMCDWindow(
            ImageStack(np.full((1, 8, 10), 2.0), name="w1"),
            ImageStack(w2_data, name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        self.addCleanup(window.close)
        window.spin_drift.setValue(1.0)
        window.drift(1, 0)
        np.testing.assert_array_equal(np.argwhere(np.isnan(window._w2_shifted[0])), [[4, 4]])
        self.assertEqual(int(np.isnan(window.result_stack().data).sum()), 1)
        warped = _warp_image_with_affine(w2_data[0], np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))
        np.testing.assert_array_equal(np.argwhere(np.isnan(warped)), [[3, 5]])
        np.testing.assert_array_equal(warped[2, 1:], w2_data[0, 2, :-1])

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

    def test_interactive_xmcd_controls_allow_compact_window(self) -> None:
        window = InteractiveXMCDWindow(
            ImageStack(np.zeros((1, 8, 9)), name="w1"),
            ImageStack(np.ones((1, 8, 9)), name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            window.show()
            self.app.processEvents()
            self.assertLessEqual(window.minimumSizeHint().width(), 650)
            window.resize(650, 600)
            self.app.processEvents()
            self.assertLessEqual(window.width(), 660)
        finally:
            window.close()

    def test_interactive_tight_display_resizes_window_to_image_aspect(
        self,
    ) -> None:
        window = InteractiveXMCDWindow(
            ImageStack(np.full((1, 100, 100), 2.0), name="w1"),
            ImageStack(np.ones((1, 100, 100)), name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            window.show()
            self.app.processEvents()
            original_width = window.width()
            window.chk_tight_display.click()

            def beside_square() -> float:
                plot_rect = window.viewer.plot.vb.sceneBoundingRect()
                return abs(plot_rect.width() / plot_rect.height() - 1.0)

            # (A fixed time was too short on a busy computer.)
            end = time.monotonic() + 5.0
            while beside_square() >= 0.08 and time.monotonic() < end:
                QTest.qWait(20)
            self.assertLess(beside_square(), 0.08)
            self.assertLess(window.width(), original_width)
            self.assertTrue(window.chk_aspect_1_to_1.isChecked())
        finally:
            window.close()

    def test_interactive_stats_take_the_pixels_between_the_roi_s_borders(self) -> None:
        # Borders that are pixel borders up to rounding, on a µm scale.
        image = np.random.default_rng(4).random((1, 120, 120))
        stacks = [
            ImageStack(image + number, name=name).with_linear_axis_ranges(
                x_range=(0.0, 119 * 0.02), y_range=(0.0, 119 * 0.02)
            )
            for number, name in enumerate(("w1", "w2"))
        ]
        window = InteractiveXMCDWindow(*stacks, w1_name="w1", w2_name="w2")
        self.addCleanup(window.close)
        for first in range(1, 90, 4):
            size = 7 + first % 5
            corner, side = 0.02 * (first - 0.5), 0.02 * size
            window.viewer.roi.setPos((corner, corner))
            window.viewer.roi.setSize((side, side))
            window.viewer.show_roi(True)
            with self.subTest(first=first, size=size):
                expected = image[0, first:first + size, first:first + size]
                self.assertAlmostEqual(window.statistics()["w1"]["mean"], expected.mean())

    def test_interactive_stats_follow_factor_drift_and_roi(self) -> None:
        first = np.arange(1, 17, dtype=np.float64).reshape(1, 4, 4)
        second = np.arange(17, 33, dtype=np.float64).reshape(1, 4, 4)
        window = InteractiveXMCDWindow(
            ImageStack(first, name="w1"),
            ImageStack(second, name="w2"),
            w1_name="w1",
            w2_name="w2",
        )
        try:
            self.assertTrue(window.lbl_stats.isHidden())
            window.btn_show_stats.click()
            self.assertFalse(window.lbl_stats.isHidden())
            full = window.statistics()
            self.assertEqual(full["scope"], "full image")
            self.assertIsNone(full["roi_bounds"])
            self.assertAlmostEqual(full["w1"]["mean"], np.mean(first))
            self.assertAlmostEqual(full["w1"]["std"], np.std(first, ddof=1))
            self.assertAlmostEqual(
                full["w1"]["rms"],
                np.sqrt(np.mean(np.square(first))),
            )

            window.spin_factor.setValue(2.0)
            factored = window.statistics()
            self.assertAlmostEqual(
                factored["w2_scaled"]["mean"],
                2.0 * np.mean(second),
            )
            self.assertIn("f x W2 (f=2)", window.lbl_stats.text())

            before_drift = factored["w2_scaled"]["mean"]
            QTest.keyClick(window, Qt.Key.Key_Right)
            self.assertNotEqual(
                window.statistics()["w2_scaled"]["mean"],
                before_drift,
            )

            window.viewer.set_roi(0.5, 0.5, 2.0, 2.0)
            window.viewer.show_roi(True)
            roi = window.statistics()
            self.assertEqual(roi["scope"], "ROI")
            self.assertEqual(roi["w1"]["count"], 4)
            np.testing.assert_allclose(
                roi["roi_bounds"],
                (0.5, 0.5, 2.0, 2.0),
            )
            self.assertAlmostEqual(
                roi["w1"]["mean"],
                np.mean(first[0, 1:3, 1:3]),
            )
            self.assertIn("Scope: ROI", window.lbl_stats.text())

            window.viewer.clear_roi()
            self.assertEqual(window.statistics()["scope"], "full image")
            self.assertIn("Scope: full image", window.lbl_stats.text())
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
            self.assertEqual(window.btn_lock_hist_sigma.text(), "µ±3σ")
            self.assertFalse(window.btn_lock_hist_sigma.isCheckable())
            self.assertEqual(window.chk_lock_levels.text(), "Lock")
            self.assertFalse(hasattr(window, "btn_lock_hist"))
            initial = tuple(window.viewer.hist.getLevels())
            window.chk_lock_levels.setChecked(True)
            window.spin_factor.setValue(1.5)
            self.assertEqual(tuple(window.viewer.hist.getLevels()), initial)

            window.chk_lock_levels.setChecked(False)
            window.spin_factor.setValue(1.25)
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

            self.assertFalse(window.chk_aspect_1_to_1.isChecked())
            self.assertFalse(window.chk_tight_display.isChecked())
            self.assertEqual(window.chk_aspect_1_to_1.accessibleName(), "1:1")
            self.assertEqual(window.chk_tight_display.accessibleName(), "Tight")
            self.assertIs(window.btn_lock_hist_sigma.parentWidget(), window.histogram_row)
            self.assertTrue(window.histogram_row.isHidden())
            window.chk_tight_display.click()
            self.assertTrue(window.chk_tight_display.isChecked())
            self.assertTrue(window.chk_aspect_1_to_1.isChecked())
            self.assertTrue(window.hist_levels.edit_low.isHidden())
            self.assertTrue(window.chk_lock_levels.isHidden())
            window.btn_hist.click()
            self.assertFalse(window.histogram_row.isHidden())
            self.assertFalse(window.chk_lock_levels.isHidden())
            self.assertFalse(window.hist_levels.edit_low.isHidden())
            self.assertIn("sub", window.hist_levels.lbl_low.text())
            for field, text in (
                (window.hist_levels.edit_low, "0.5"),
                (window.hist_levels.edit_high, "1.5"),
            ):
                field.selectAll()
                field.insert(text)  # as typed, unlike setText
            window.hist_levels.edit_low.editingFinished.emit()
            self.assertFalse(window.chk_lock_levels.isChecked())
            np.testing.assert_allclose(
                window.viewer.hist.getLevels(),
                (0.5, 1.5),
            )
            window.chk_lock_levels.setChecked(True)
            window.spin_factor.setValue(1.75)
            np.testing.assert_allclose(
                window.viewer.hist.getLevels(),
                (0.5, 1.5),
            )
            self.assertTrue(window.viewer.plot.vb.state["aspectLocked"])
            window.chk_aspect_1_to_1.click()
            self.assertFalse(window.chk_tight_display.isChecked())
        finally:
            window.close()



class InteractiveXMCDAlignTests(unittest.TestCase):
    """Align (click-to-align, mockup A): w1 and w2 side by side with a
    crosshair each; Apply shift moves w2 so its point meets w1's."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self, shift_yx=(2.6, -3.4)):
        rows, columns = np.indices((40, 50))
        # A smooth landscape with one dark domain at (row 18, column 27).
        image = 1.0 - 0.8 * np.exp(-(((rows - 18) / 3.0) ** 2 + ((columns - 27) / 4.0) ** 2))
        image += 0.1 * np.sin(columns / 7.0) * np.cos(rows / 5.0)
        moved = nd_shift(image, shift_yx, order=1, mode="nearest")
        axes = dict(x_range=(2.0, 2.0 + 0.01 * 49), y_range=(0.4, 0.4 + 0.01 * 39),
                    axis_units={"x": "µm", "y": "µm"})
        w1 = ImageStack(image[np.newaxis], name="w1").with_linear_axis_ranges(**axes)
        w2 = ImageStack(moved[np.newaxis], name="w2").with_linear_axis_ranges(**axes)
        window = InteractiveXMCDWindow(w1, w2, w1_name="w33_LH", w2_name="w34_LV")
        self.addCleanup(window.close)
        return window, w1

    @staticmethod
    def point(stack, row, column):
        return float(stack.x_coords[0] + 0.01 * column), float(stack.y_coords[0] + 0.01 * row)

    def test_align_shows_w1_and_w2_with_a_crosshair_each(self) -> None:
        window, w1 = self.make_window()
        window.chk_show_sum.setChecked(False)
        window.btn_align.setChecked(True)
        self.assertTrue(window.aligning)
        self.assertFalse(window.align_bar.isHidden())
        self.assertFalse(window.sum_viewer.isHidden())
        self.assertFalse(window.chk_show_sum.isEnabled())
        self.assertFalse(window.btn_warp_image.isEnabled())
        np.testing.assert_array_equal(window.viewer.current_image, w1.data[0])
        np.testing.assert_array_equal(window.sum_viewer.current_image, window._w2_shifted[0])
        self.assertTrue(window.viewer.vline.isVisible())
        self.assertTrue(window.sum_viewer.vline.isVisible())
        # Zoom is linked.
        window.viewer.plot.vb.setRange(xRange=(2.1, 2.3), yRange=(0.5, 0.6), padding=0)
        self.app.processEvents()
        # (With other letters one pane is a pixel wider, and shows that much more.)
        first, second = (viewer.plot.vb for viewer in (window.viewer, window.sum_viewer))
        np.testing.assert_allclose(second.viewRange()[0], first.viewRange()[0], atol=1.5 * first.viewPixelSize()[0])
        # A click puts that pane's crosshair on the feature.
        window.signals.left_clicked.emit(2.2, 0.55)
        self.assertEqual(window.viewer.get_crosshair_position(), (2.2, 0.55))
        window.sum_signals.left_clicked.emit(2.23, 0.52)
        self.assertEqual(window.sum_viewer.get_crosshair_position(), (2.23, 0.52))
        self.assertEqual(window.lbl_align_shift.text(), "w2 moves Δx -3.00 px, Δy +3.00 px")
        # Cancel: the XMCD again, nothing moved.
        window.btn_cancel_align.click()
        self.assertFalse(window.aligning)
        self.assertTrue(window.align_bar.isHidden())
        self.assertTrue(window.sum_viewer.isHidden())
        self.assertFalse(window.viewer.vline.isVisible())
        self.assertEqual(window.drift_yx, (0.0, 0.0))
        np.testing.assert_array_equal(window.viewer.current_image, window.stack.data[0])
        self.assertTrue(window.chk_show_sum.isEnabled())

    def test_apply_shift_recovers_a_known_shift(self) -> None:
        shift_yx = (2.6, -3.4)
        window, w1 = self.make_window(shift_yx)
        window.btn_align.setChecked(True)
        # The domain at (18, 27) in w1 is at (18 + 2.6, 27 - 3.4) in w2.
        window.viewer.set_crosshair_position(*self.point(w1, 18, 27))
        window.sum_viewer.set_crosshair_position(*self.point(w1, 18 + 2.6, 27 - 3.4))
        np.testing.assert_allclose(window.align_shift_xy(), [3.4, -2.6], atol=1e-9)
        window.btn_apply_align.click()
        self.assertFalse(window.aligning)
        np.testing.assert_allclose(window.drift_yx, [-2.6, 3.4], atol=1e-9)
        # w2 now meets w1: the domain at the same pixel, the values close
        # (two fractional shifts by linear interpolation soften it a little).
        aligned = window._w2_shifted[0]
        self.assertEqual(np.unravel_index(np.argmin(aligned), aligned.shape), (18, 27))
        inner = (slice(6, -6), slice(6, -6))
        np.testing.assert_allclose(aligned[inner], w1.data[0][inner], atol=0.08)
        # The arrow keys refine from there.
        window.spin_drift.setValue(0.5)
        window.drift(1, 0)
        np.testing.assert_allclose(window.drift_yx, [-2.1, 3.4], atol=1e-9)

    def test_shift_adds_to_the_arrow_key_translation(self) -> None:
        window, w1 = self.make_window((2.0, -3.0))
        window.drift(-1, 1)  # w2 translated by (-1, +1) already
        window.btn_align.setChecked(True)
        # In the w2 shown, the domain is at (18 + 2 - 1, 27 - 3 + 1).
        window.viewer.set_crosshair_position(*self.point(w1, 18, 27))
        window.sum_viewer.set_crosshair_position(*self.point(w1, 19, 25))
        window.apply_align()
        np.testing.assert_allclose(window.drift_yx, [-2.0, 3.0], atol=1e-9)

    def test_with_a_warp_the_warped_image_moves_by_the_shift(self) -> None:
        window, w1 = self.make_window((0.0, 0.0))
        angle = np.deg2rad(10.0)
        linear = 1.1 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        window._warp_reference_points = np.zeros((3, 2))
        window._warp_matrix = np.column_stack((linear, [1.5, -0.5]))
        window.btn_align.setChecked(True)
        window.viewer.set_crosshair_position(*self.point(w1, 20, 25))
        window.sum_viewer.set_crosshair_position(*self.point(w1, 17, 29))
        moved = window.align_shift_xy()
        window.apply_align()
        # drift (pre-warp translation) = L⁻¹ · (A − B): the warped image moves by A − B.
        step_xy = np.array([window.drift_yx[1], window.drift_yx[0]])
        np.testing.assert_allclose(linear @ step_xy, moved, atol=1e-9)

    def test_arrow_keys_while_aligning_update_w2(self) -> None:
        window, _w1 = self.make_window()
        window.btn_align.setChecked(True)
        window.drift(0, 1)
        self.assertTrue(window.aligning)
        np.testing.assert_array_equal(window.sum_viewer.current_image, window._w2_shifted[0])
        self.assertEqual(window.viewer.plot.titleLabel.text, "w1 · w33_LH")

    def test_align_turns_warp_off(self) -> None:
        window, _w1 = self.make_window()
        window.btn_warp_image.setChecked(True)
        window.btn_align.setChecked(True)
        self.assertFalse(window.btn_warp_image.isChecked())
        self.assertIsNone(window._warp_window)


class WarpWindowTests(unittest.TestCase):
    """Warp in the interactive XMCD: the reference is set in the warp window and
    remembered, and w2 is warped only once that is applied."""

    def setUp(self) -> None:
        rows, columns = np.mgrid[0:40, 0:50]
        spots = sum(
            np.exp(-((rows - r) ** 2 + (columns - c) ** 2) / 6.0) for r, c in ((10, 12), (12, 36), (30, 22))
        )
        # 0.1 a pixel, y falls; w2 is w1 moved by two pixels to the right.
        axes = {"x_range": (0.0, 4.9), "y_range": (3.9, 0.0)}
        self.first = ImageStack(1.0 + spots[None], name="w1").with_linear_axis_ranges(**axes)
        self.second = ImageStack(1.0 + np.roll(spots, 2, axis=1)[None], name="w2").with_linear_axis_ranges(**axes)
        self.memory: dict = {}
        self.window = self.open()

    def open(self) -> InteractiveXMCDWindow:
        window = InteractiveXMCDWindow(self.first, self.second, w1_name="w1", w2_name="w2")
        window.warp_memory = self.memory
        self.addCleanup(window.close)
        return window

    def cursors(self) -> np.ndarray:
        return np.array([[t.pos().x(), t.pos().y()] for t in self.window._warp_window.targets])

    def put(self, points) -> None:
        for target, point in zip(self.window._warp_window.targets, points):
            target.setPos(*map(float, point))

    # Three features of w1, and the same ones on w2: 2 pixels (0.2) to the right.
    ON_W1 = np.array([[1.2, 2.9], [3.6, 2.7], [2.2, 0.9]])
    ON_W2 = ON_W1 + [0.2, 0.0]

    def preview(self) -> None:
        self.window.btn_warp_image.click()
        self.put(self.ON_W1)
        self.window._warp_window.btn_reference.click()
        self.put(self.ON_W2)

    def warped(self) -> bool:
        inside = np.s_[0, 5:-5, 5:-5]
        return bool(np.allclose(self.window._w2_shifted[inside], self.first.data[inside], atol=1e-6))

    def test_the_warp_counts_only_once_it_is_applied(self) -> None:
        window = self.window
        self.preview()
        self.assertTrue(self.warped())  # seen at once, as a preview
        self.assertFalse(window.btn_save.isEnabled())
        self.assertTrue(window._warp_window.btn_apply.isEnabled())
        window._warp_window.close()
        np.testing.assert_array_equal(window._w2_shifted, self.second.data)
        self.assertTrue(window.btn_save.isEnabled())
        self.assertFalse(window.btn_warp_image.isChecked())
        self.assertFalse(window.warp_state()["enabled"])

        self.preview()
        window._warp_window.btn_apply.click()
        self.assertIsNone(window._warp_window)
        self.assertTrue(self.warped() and window.btn_save.isEnabled())
        state = window.warp_state()
        self.assertTrue(state["enabled"])
        np.testing.assert_allclose(state["affine_matrix_xy"], [[1, 0, -2], [0, 1, 0]], atol=1e-9)
        np.testing.assert_allclose(state["reference_points"], self.ON_W1)
        window.restore()  # of the XMCD window: factor, drift and warp
        np.testing.assert_array_equal(window._w2_shifted, self.second.data)
        self.assertFalse(window.warp_state()["enabled"])

    def test_the_reference_set_before_is_where_the_cursors_start(self) -> None:
        self.window.btn_warp_image.click()
        first_places = self.cursors()
        self.put(self.ON_W1)
        self.window._warp_window.btn_reference.click()
        self.window._warp_window.close()  # nothing applied: the reference stays known
        self.window.btn_warp_image.click()
        np.testing.assert_allclose(self.cursors(), self.ON_W1)
        self.window._warp_window.btn_reference.click()
        np.testing.assert_allclose(self.cursors(), self.ON_W1)  # no warp yet: the same places on w2
        self.put(self.ON_W2)
        self.window._warp_window.btn_apply.click()
        # Opened again the warp stays, and goes on from where it was.
        self.window.btn_warp_image.click()
        self.assertTrue(self.warped())
        np.testing.assert_allclose(self.cursors(), self.ON_W1)
        self.window._warp_window.btn_reference.click()
        np.testing.assert_allclose(self.cursors(), self.ON_W2, atol=1e-9)
        self.assertTrue(self.warped())
        self.window._warp_window.btn_reference.click()  # back to w1
        np.testing.assert_allclose(self.cursors(), self.ON_W1)
        self.window.close()
        # Another interactive XMCD of the same w1.
        self.window = self.open()
        self.window.btn_warp_image.click()
        np.testing.assert_allclose(self.cursors(), self.ON_W1)
        self.assertFalse(np.allclose(first_places, self.ON_W1))

    def test_restore_starts_afresh(self) -> None:
        self.window.btn_warp_image.click()
        first_places = self.cursors()
        self.window._warp_window.close()
        self.preview()
        self.window._warp_window.btn_apply.click()
        for apply in (False, True):
            self.window.btn_warp_image.click()
            self.window._warp_window.btn_restore.click()
            np.testing.assert_allclose(self.cursors(), first_places)
            np.testing.assert_array_equal(self.window._w2_shifted, self.second.data)
            np.testing.assert_array_equal(self.window._warp_window.viewer.current_image, self.first.data[0])
            if apply:
                self.window._warp_window.btn_apply.click()  # so an applied warp is taken away
            else:
                self.window._warp_window.close()
            self.assertEqual(self.warped(), not apply)
        self.assertFalse(self.window.warp_state()["enabled"])
        self.window.btn_warp_image.click()
        np.testing.assert_allclose(self.cursors(), first_places)  # forgotten

    def test_a_double_click_on_reference_is_one_press(self) -> None:
        self.window.btn_warp_image.click()
        button = self.window._warp_window.btn_reference
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        QTest.mouseDClick(button, Qt.MouseButton.LeftButton)
        self.assertIsNotNone(self.window._warp_reference_points)  # w2 is shown

    def test_three_cursors_on_a_line_are_no_reference(self) -> None:
        self.window.btn_warp_image.click()
        self.put([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        self.window._warp_window.btn_reference.click()
        self.assertIn("lie on one line", self.window._warp_window.lbl_stage.text())
        self.assertIsNone(self.window._warp_reference_points)
        self.assertEqual(self.memory, {})


if __name__ == "__main__":
    unittest.main()
