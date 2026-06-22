from __future__ import annotations

import os
import json
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QMimeData
from PyQt6.QtWidgets import QApplication

from pyAthina.lineprofile import LineProfileWindow
from pyAthina.profile_operations import (
    PROFILE_MIME_TYPE,
    ProfileDropPlotWidget,
    evaluate_profile_expression,
)


class ProfileOperationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_expression_combines_profiles_and_functions(self) -> None:
        w1 = np.array([1.0, 2.0, 3.0])
        w2 = np.exp(np.array([0.0, 1.0, 2.0]))
        result = evaluate_profile_expression("w1 + 2*log(w2)", w1, w2)
        np.testing.assert_allclose(result, [1.0, 4.0, 7.0])

    def test_expression_rejects_arbitrary_python(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_profile_expression("w1.__class__", [1.0, 2.0])
        with self.assertRaises(ValueError):
            evaluate_profile_expression("open('file')", [1.0, 2.0])

    def test_expression_supports_multiple_dropped_lines(self) -> None:
        result = evaluate_profile_expression(
            "w1 + w2 - 2*w3",
            np.array([1.0, 2.0]),
            w2=np.array([4.0, 5.0]),
            w3=np.array([0.5, 1.0]),
        )
        np.testing.assert_allclose(result, [4.0, 5.0])

    def test_browser_profile_mime_payload_is_accepted(self) -> None:
        mime = QMimeData()
        mime.setData(
            PROFILE_MIME_TYPE,
            json.dumps(["profile-a", "profile-b"]).encode("utf-8"),
        )
        self.assertEqual(
            ProfileDropPlotWidget._profile_ids(mime),
            ["profile-a", "profile-b"],
        )

    def test_interactive_region_normalizes_mean_to_one(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.array([1.0, 2.0, 4.0, 8.0, 16.0]),
            0.0,
            "source",
            ((0.0, 0.0), (4.0, 0.0)),
            1,
        )
        results = []
        window.operation_result_requested.connect(
            lambda x, y, name, details: results.append(
                (x, y, name, details)
            )
        )
        window.operations_bar._start_normalization("mean")
        window.operations_bar._region.setRegion((1.0, 2.0))
        window.operations_bar._apply_normalization()

        self.assertEqual(len(results), 1)
        _, normalized, name, details = results[0]
        self.assertEqual(name, "norm_mean")
        self.assertEqual(details["statistic"], "mean")
        self.assertAlmostEqual(np.mean(normalized[1:3]), 1.0)

    def test_whole_line_average_operations_ignore_non_finite_values(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.array([1.0, 2.0, np.nan, 3.0, 4.0]),
            0.0,
            "source",
            ((0.0, 0.0), (4.0, 0.0)),
            1,
        )
        results = []
        window.operation_result_requested.connect(
            lambda x, y, name, details: results.append(
                (x, y, name, details)
            )
        )

        window.operations_bar._apply_whole_line_mean("normalize")
        _, normalized, name, details = results[-1]
        self.assertEqual(name, "norm_average")
        self.assertEqual(details["statistic"], "whole_line_mean")
        self.assertAlmostEqual(np.nanmean(normalized), 1.0)

        window.operations_bar._apply_whole_line_mean("zero")
        _, centered, name, details = results[-1]
        self.assertEqual(name, "zero_average")
        self.assertEqual(details["operation"], "offset")
        self.assertAlmostEqual(np.nanmean(centered), 0.0)

    def test_dropped_profiles_are_plotted_and_removable(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(4, dtype=float),
            np.arange(4, dtype=float),
            0.0,
            "source",
            ((0.0, 0.0), (3.0, 0.0)),
            1,
        )
        window.add_dropped_profile(
            "a", "saved A", np.arange(4), np.ones(4)
        )
        window.add_dropped_profile(
            "b", "saved B", np.arange(4), 2 * np.ones(4)
        )
        self.assertEqual(len(window._dropped_profiles), 2)
        _, _, extra_profiles = window._operation_profile_data()
        self.assertEqual([profile[0] for profile in extra_profiles], ["saved A", "saved B"])
        self.assertEqual(window.operations_bar.extra_profiles.count(), 2)
        self.assertFalse(window.operations_bar.extra_profiles.isHidden())

        window.remove_dropped_profile(0)
        self.assertEqual(len(window._dropped_profiles), 1)
        self.assertEqual(window._dropped_profiles[0]["name"], "saved B")
        window.remove_dropped_profile(0)
        self.assertTrue(window.operations_bar.extra_profiles.isHidden())


if __name__ == "__main__":
    unittest.main()
