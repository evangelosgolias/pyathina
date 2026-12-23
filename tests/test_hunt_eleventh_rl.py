"""Corrections of the last review of version 1.51.2 (review L)."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class WarpRecordsAndProfiles(MainWindowTestCase):
    ON_W1 = np.array([[1.2, 2.9], [3.6, 2.7], [2.2, 0.9]])
    ON_W2 = ON_W1 + [0.2, 0.0]

    def setUp(self) -> None:
        super().setUp()
        rows, columns = np.mgrid[0:40, 0:50]
        spots = sum(
            np.exp(-((rows - r) ** 2 + (columns - c) ** 2) / 6.0) for r, c in ((10, 12), (12, 36), (30, 22))
        )
        items = [
            self.window.experiment.get(
                self.window.add_stack_to_experiment(
                    ImageStack(1.0 + image[None], name=name).with_linear_axis_ranges(
                        x_range=(0.0, 4.9), y_range=(3.9, 0.0)
                    )
                )
            )
            for name, image in (("w1", spots), ("w2", np.roll(spots, 2, axis=1)))
        ]
        with patch.object(self.window, "_select_xmcd_sources", return_value=tuple(items)):
            self.window.open_interactive_xmcd()
        [(self.item_id, self.live)] = self.window._interactive_xmcd_windows.items()

    def put(self, points) -> None:
        for target, point in zip(self.live._warp_window.targets, points):
            target.setPos(*map(float, point))

    def preview(self) -> None:
        self.live.btn_warp_image.click()
        self.put(self.ON_W1)
        self.live._warp_window.btn_reference.click()
        self.put(self.ON_W2)

    def assertRecordedAsMade(self) -> None:
        """The points in the record are those its matrix was made from."""
        state = self.live.warp_state()
        self.assertTrue(state["enabled"])
        self.assertIsNotNone(state["reference_points"])
        np.testing.assert_allclose(state["reference_points"], self.ON_W1, atol=1e-9)
        np.testing.assert_allclose(state["current_points"], self.ON_W2, atol=1e-9)
        matrix = np.asarray(state["affine_matrix_xy"])
        moved = self.live._warp_points_to_pixels(state["current_points"]) @ matrix[:, :2].T + matrix[:, 2]
        np.testing.assert_allclose(moved, self.live._warp_points_to_pixels(state["reference_points"]), atol=1e-6)

    def test_applied_from_w1_the_record_has_the_points_of_the_warp(self) -> None:
        # Back on w1 with Reference, Apply Warping wrote no reference, and the
        # cursors on w1 as the points on w2.
        self.preview()
        self.live._warp_window.btn_reference.click()
        self.put(self.ON_W1 + [0.3, 0.1])
        self.live._warp_window.btn_apply.click()
        self.assertRecordedAsMade()

    def test_cursors_on_one_line_do_not_get_into_the_record(self) -> None:
        self.preview()
        with patch("pyathina.xmcd._affine_matrix_from_point_pairs", side_effect=ValueError("on one line")):
            self.put([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])  # the warp stays as it was
        self.live._warp_window.btn_apply.click()
        self.assertRecordedAsMade()

    def test_a_live_profile_does_not_keep_a_warp_that_was_not_applied(self) -> None:
        # The interactive XMCD closed with the warp window open: its profile
        # stays open, and kept (and saved) the values of the mere preview.
        self.window._set_active_window(self.item_id, self.live)
        self.live.viewer._set_line_roi_points(QPointF(0.5, 2.8), QPointF(4.4, 2.8))
        self.live.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=self.live)
        profile = self.window.line_profile_window
        before = np.array(profile._y, copy=True)
        self.preview()
        self.assertGreater(np.nanmax(np.abs(np.asarray(profile._y) - before)), 0.01)
        self.live.close()
        np.testing.assert_allclose(profile._y, before)


if __name__ == "__main__":
    unittest.main()
