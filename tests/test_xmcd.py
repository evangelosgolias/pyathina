from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.theme import widget_role
from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy.ndimage import shift as nd_shift

from pyathina.models import ImageStack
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
        w2 = ImageStack(np.full((1, 2, 2), np.e), name="w2")

        result = calculate_image_expression_stack(
            w1,
            w2,
            expression="w1-2*log(w2)",
        )

        np.testing.assert_allclose(result.data, 3.0)
        np.testing.assert_array_equal(result.x_coords, w1.x_coords)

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
        w2_data[0, 2, 2] = np.e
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

            self.assertTrue(window.btn_set_warp_reference.isHidden())
            window.btn_warp_image.click()
            self.assertFalse(window.btn_set_warp_reference.isHidden())
            self.assertIsNotNone(window._warp_window)
            np.testing.assert_array_equal(
                window._warp_window.viewer.current_image,
                first[0],
            )
            self.assertTrue(
                all(target.isVisible() for target in window._warp_targets)
            )
            self.assertEqual(widget_role(window.btn_set_warp_reference), "tool")
            window.btn_set_warp_reference.click()
            reference = window._warp_reference_points.copy()
            np.testing.assert_array_equal(
                window._warp_window.viewer.current_image,
                second[0],
            )
            self.assertEqual(widget_role(window.btn_set_warp_reference), "tool_on")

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
            self.assertEqual(widget_role(window.btn_set_warp_reference), "tool_on")

            window.chk_show_sum.click()
            self.assertTrue(window.sum_viewer.isHidden())
            self.assertIsNone(window.sum_viewer.current_image)
            window.btn_warp_image.click()
            self.assertTrue(window.btn_set_warp_reference.isHidden())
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
            QTest.qWait(240)

            plot_rect = window.viewer.plot.vb.sceneBoundingRect()
            self.assertLess(
                abs(plot_rect.width() / plot_rect.height() - 1.0),
                0.08,
            )
            self.assertLess(window.width(), original_width)
            self.assertTrue(window.chk_aspect_1_to_1.isChecked())
        finally:
            window.close()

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
            self.assertAlmostEqual(full["w1"]["std"], np.std(first))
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
            window.hist_levels.edit_low.setText("0.5")
            window.hist_levels.edit_high.setText("1.5")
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
        np.testing.assert_allclose(window.sum_viewer.plot.vb.viewRange()[0], window.viewer.plot.vb.viewRange()[0])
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


if __name__ == "__main__":
    unittest.main()
