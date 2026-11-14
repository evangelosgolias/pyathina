from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyAthina.domain_polar import (
    DomainPolarDialog,
    DomainPolarPlotWindow,
    build_domain_polar_profile,
)
from pyAthina.experiment import Experiment
from pyAthina.models import ImageStack


class DomainPolarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_180_degree_profile_replicates_antidiametric_radii(self) -> None:
        profile = build_domain_polar_profile(
            np.array([0.2, 0.8, 90.2]),
            np.array([2.0, 4.0, 6.0]),
            periodicity=180,
            bins=180,
        )
        self.assertAlmostEqual(profile.base_radius[0], 3.0)
        self.assertAlmostEqual(profile.base_radius[90], 6.0)
        np.testing.assert_allclose(
            profile.radius[:180],
            profile.radius[180:360],
            equal_nan=True,
        )
        self.assertEqual(profile.theta_degrees.size, 361)
        self.assertEqual(profile.radius[-1], profile.radius[0])

    def test_90_degree_profile_has_fourfold_symmetry(self) -> None:
        profile = build_domain_polar_profile(
            np.array([10.0, 100.0, 190.0, 280.0]),
            np.array([1.0, 3.0, 5.0, 7.0]),
            periodicity=90,
            bins=90,
            statistic="mean",
        )
        finite_index = np.flatnonzero(np.isfinite(profile.base_radius))[0]
        self.assertAlmostEqual(profile.base_radius[finite_index], 4.0)
        for repeat in range(1, 4):
            np.testing.assert_allclose(
                profile.radius[:90],
                profile.radius[repeat * 90:(repeat + 1) * 90],
                equal_nan=True,
            )

    def test_radian_angle_maps_match_degree_maps(self) -> None:
        degrees = np.array([[0.0, 45.0], [90.0, 135.0]])
        radii = np.array([[1.0, 2.0], [3.0, 4.0]])
        degree_profile = build_domain_polar_profile(
            degrees,
            radii,
            periodicity=180,
            bins=180,
            angle_unit="degrees",
        )
        radian_profile = build_domain_polar_profile(
            np.deg2rad(degrees),
            radii,
            periodicity=180,
            bins=180,
            angle_unit="radians",
        )
        np.testing.assert_allclose(
            degree_profile.radius,
            radian_profile.radius,
            equal_nan=True,
        )

    def test_dialog_defaults_to_180_period_1_degree_bins_and_degrees(self) -> None:
        experiment = Experiment()
        first = experiment.add_stack(
            ImageStack(np.zeros((1, 4, 5)), name="angles")
        )
        second = experiment.add_stack(
            ImageStack(np.ones((1, 4, 5)), name="radii")
        )
        dialog = DomainPolarDialog([first, second])
        self.addCleanup(dialog.close)
        settings = dialog.settings()
        self.assertEqual(settings["periodicity"], 180)
        self.assertEqual(settings["angle_unit"], "degrees")
        self.assertEqual(settings["bin_width_degrees"], 1.0)
        self.assertEqual(settings["bins"], 180)
        self.assertEqual(settings["direction"], "ccw")

    def test_plot_window_draws_profile(self) -> None:
        profile = build_domain_polar_profile(
            np.arange(180, dtype=float),
            np.ones(180),
            periodicity=180,
            bins=180,
        )
        settings = {
            "title": "Domains",
            "periodicity": 180,
            "statistic": "mean",
            "direction": "clockwise",
            "zero_location": "N",
            "fill": True,
            "show_points": False,
            "color": "#1565c0",
        }
        window = DomainPolarPlotWindow(
            profile,
            settings,
            "angle map",
            "radius map",
        )
        self.addCleanup(window.close)
        self.assertEqual(window.windowTitle(), "Domains")
        self.assertGreater(len(window.plot_widget.listDataItems()), 1)


if __name__ == "__main__":
    unittest.main()
