"""Fit XMLD map in the lab (the user, 2026-12-12: "XMLD map fitting now asks
for FoVRot", "whether to flip y-axis (default yes)", "whether to flip x-axis
(default no)", "Then fits the map and colorwheel, and arrows do not need
rotation"; light angles refer to the lab, and the camera flips the vertical
axis and turns every image by FoVRot; the largest signal by default; no fit
of the dead regions a rotation creates). The camera's images here are
computed from a sample laid out in the lab by those facts alone, with none
of athina's code."""

from __future__ import annotations

import itertools
import os
import re
import tempfile
import threading
import time
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QDialog, QDoubleSpinBox, QInputDialog, QLabel, QMessageBox

from pyathina import xmld
from pyathina.direction_maps import maps_lie_alike
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY as HISTORY
from pyathina.image_frame import (
    LAB_TURN,
    Frame,
    frame_record,
    image_fov_rotation,
    image_frame,
    lie_alike,
    turn_to_lab,
)
from pyathina.image_operations import (
    angle_period,
    fov_rotation_from_metadata,
    rotate_axes,
    rotate_image_from_metadata,
    rotate_stack,
)
from pyathina.models import ImageStack
from pyathina.operation_dialogs import XMLDFitDialog
from pyathina.repeat_processing import check_target, steps_of
from pyathina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    XMLDInteractiveFitWindow,
    compile_fit_function,
    fit_xmld_map,
    parse_angle_list,
    parse_constraints,
)
from pyathina.xmld_angle import (
    LabTurn,
    empty_corners,
    fit_record,
    k2_meaning,
    k2_note,
    lab_start,
    lost_note,
    signal_at_k2,
    value_directions,
)
from tests.main_window_case import MainWindowTestCase, set_scaling
from tests.qt_cleanup import dispose

LARGEST = "K0 + K1*cos(2*(x - K2))"
SMALLEST = "K0 - K1*cos(2*(x - K2))"
SINE = "K0 + K1*sin(2*(x + K2))"  # athina's fit until 1.33
LIGHT = np.arange(-90.0, 91.0, 15.0)
# The sample in the lab: a hexagonal ring whose pixels are brightest with the
# light along its edges, and a disc at one corner, which shows any mirroring.
EDGES = 12.0 + 60.0 * np.arange(6)


def by_hand(angle: float, flips: str = "") -> dict:
    """The record of Rotate image…"""
    return {
        "operation": "rotate_image", "angle_degrees_counterclockwise": angle,
        "vertical_flip": "y" in flips, "horizontal_flip": "x" in flips,
    }


def apart(a, b):
    """The angle between two axes, 0 to 90 degrees."""
    return np.abs((np.asarray(a, dtype=float) - b + 90.0) % 180.0 - 90.0)


def seen(rows: int, columns: int):
    """x to the right and up, in pixels from the image's centre."""
    row, column = np.mgrid[0:rows, 0:columns]
    return column - (columns - 1) / 2.0, (rows - 1) / 2.0 - row


def sample(x, up):
    """(on the ring, direction of its edge, on the disc) at points of the lab."""
    normals = np.deg2rad(EDGES + 90.0)
    reach = np.stack([x * np.cos(t) + up * np.sin(t) for t in normals])
    size = reach.max(axis=0)
    ring = (size > 26) & (size < 46)
    return ring, EDGES[reach.argmax(axis=0)], (x - 40) ** 2 + (up - 42) ** 2 < 6**2


def camera_images(
    fov_rotation: float, *, flipped: str = "y", size: int = 128, noise: float = 0.1, sign: float = 1.0
):
    """What the camera records of the sample, one layer per light angle: the
    lab with its vertical axis flipped (``flipped`` "x": the horizontal one),
    then turned by FoVRot (counter-clockwise as seen). So a camera point
    shows the lab's point found by turning back, then flipping back."""
    x, up = seen(size, size)
    t = np.deg2rad(-fov_rotation)
    x, up = x * np.cos(t) - up * np.sin(t), x * np.sin(t) + up * np.cos(t)
    ring, edge, disc = sample(x, -up) if flipped == "y" else sample(-x, up)
    data = 10.0 + sign * np.where(ring, 2.0, 0.0) * np.cos(2.0 * np.deg2rad(LIGHT[:, None, None] - edge)) + 5.0 * disc
    return data + noise * np.random.default_rng(3).standard_normal(data.shape)


def lab_images(rows: int, columns: int):
    """The same in the lab, without noise."""
    ring, edge, disc = sample(*seen(rows, columns))
    return 10.0 + np.where(ring, 2.0, 0.0) * np.cos(2.0 * np.deg2rad(LIGHT[:, None, None] - edge)) + 5.0 * disc


def stack_of(data, name, **attrs) -> ImageStack:
    data = np.asarray(data, dtype=np.float64)
    coords = {
        "z": xr.DataArray(
            LIGHT[: data.shape[0]], dims=("z",), attrs={"units": "deg"}
        ),
        "y": np.arange(data.shape[1], dtype=float),
        "x": np.arange(data.shape[2], dtype=float),
    }
    return ImageStack.from_xarray(
        xr.DataArray(data, dims=("z", "y", "x"), coords=coords, attrs=attrs), name=name
    )


class FormulaTests(unittest.TestCase):
    """What K2 is, against the curve itself."""

    FORMULAS = {
        LARGEST: "largest",
        SMALLEST: "smallest",
        "K0 + K1*cos(x - K2)^2": "largest",
        "K0 + K1*sin(x - K2)^2": "smallest",
        SINE: "",
        "K0 + K1*cos(2*(x + K2))": "",
        "K0 + K1*sin(2*(x - K2))": "",
        "K0 + K1*sin(x + K2)^2": "",
        "K0 + K1*sin(2*x + K2)": "",
        "K0 + K1*cos(2*x - K2)": "",
    }

    def test_k2_is_where_the_curve_is_largest_or_smallest(self) -> None:
        # Read off each formula's own curve.
        light = np.arange(-90.0, 90.0, 0.05)
        rng = np.random.default_rng(5)
        for formula, signal in self.FORMULAS.items():
            model, _names = compile_fit_function(formula)
            for constraints, k1 in ((DEFAULT_XMLD_CONSTRAINTS, 1.3), ("K1 <= 0", -1.3)):
                said = signal_at_k2(formula, constraints)
                if k1 < 0:  # the wave turned round
                    signal_here = {"largest": "smallest", "smallest": "largest", "": ""}[signal]
                else:
                    signal_here = signal
                with self.subTest(formula=formula, constraints=constraints):
                    self.assertEqual(said, signal_here)
                    k2s = rng.uniform(-90.0, 90.0, 6)
                    curves = [model(np.deg2rad(light), [4.0, k1, np.deg2rad(k2)]) for k2 in k2s]
                    largest = np.array([light[np.argmax(curve)] for curve in curves])
                    smallest = np.array([light[np.argmin(curve)] for curve in curves])
                    if said:
                        at = largest if said == "largest" else smallest
                        self.assertLess(apart(k2s, at).max(), 0.06)
                    else:
                        self.assertGreater(apart(k2s, largest).max(), 1.0)
                        self.assertGreater(apart(k2s, smallest).max(), 1.0)
        # K1 of either sign says neither; nor does what is no such wave.
        self.assertEqual(signal_at_k2(LARGEST, "K2 > -pi/2"), "")
        for other in ("", "K0 +", "K0 + K1*x", "K0 + K1*cos(2*(x - K2)) + K3*x"):
            self.assertEqual(signal_at_k2(other), "")

    def test_a_typed_function_is_what_it_says(self) -> None:
        # Against the formula written out, and many coefficients at once.
        x = np.linspace(-1.5, 1.5, 13)
        rows = np.random.default_rng(2).uniform(-2.0, 2.0, (20, 5))
        for formula, written in (
            (LARGEST, lambda k: k[0] + k[1] * np.cos(2 * (x - k[2]))),
            ("k0 + K1*Cos(X - K2)^4 + K3*x", lambda k: k[0] + k[1] * np.cos(x - k[2]) ** 4 + k[3] * x),
            ("K0*exp(-((x - K1)/K2)^2) + pi*K3 - LOG(abs(K4))",
             lambda k: k[0] * np.exp(-(((x - k[1]) / k[2]) ** 2)) + np.pi * k[3] - np.log10(abs(k[4]))),
            ("K0 - 2", lambda k: np.float64(k[0] - 2)),
        ):
            model, names = compile_fit_function(formula)
            with self.subTest(formula=formula):
                together = model.at_each(x, rows)
                self.assertEqual(together.shape, (20, x.size))
                for row, values in zip(rows, together):
                    np.testing.assert_allclose(model(x, row[: len(names)]), written(row), rtol=1e-14)
                    np.testing.assert_allclose(values, np.broadcast_to(written(row), x.shape), rtol=1e-14)

    def test_the_dialogs_sentence(self) -> None:
        self.assertEqual(k2_note(LARGEST), "K2 is the light's angle where the signal is largest.")
        self.assertEqual(k2_note(SMALLEST), "K2 is the light's angle where the signal is smallest.")
        self.assertEqual(
            k2_note(SINE), "K2 is not the light's angle here: the signal is largest at 45° − K2."
        )
        # K2 beside 2x goes round once in 360 degrees: the usual limits leave
        # half of the waves out, whose pixels ended at a limit without a word.
        whole = "K1 >= 0\nK2 > -pi\nK2 <= pi"
        self.assertIn("largest at K2/2.", k2_note("K0 + K1*cos(2*x - K2)", whole))
        self.assertEqual(k2_note("K0 + K1*cos(2*x + K2)"), "Signal largest at −K2/2: K2 needs -pi to pi here.")
        self.assertIn("Keep K1 >= 0", k2_note(LARGEST, "K2 > -pi/2"))
        self.assertEqual(k2_note("K0 +"), "What K2 means is up to this formula.")

    def test_angle_and_phase_maps(self) -> None:
        def meaning(**record):
            fit = {
                "operation": "xmld_map_fit", "fit_id": "f", "output_quantity": "XMLD angle",
                "fit_function": LARGEST, "constraints": DEFAULT_XMLD_CONSTRAINTS, **record,
            }
            return k2_meaning(stack_of(np.zeros((1, 2, 2)), "map", **{HISTORY: [fit]}))

        self.assertEqual(meaning(), "angle")
        self.assertEqual(meaning(fit_function=SMALLEST), "angle")
        # Typed in athina 1.33, whose maps were all called phase.
        self.assertEqual(meaning(output_quantity="XMLD phase"), "angle")
        self.assertEqual(meaning(output_quantity="XMLD phase", fit_function=SINE), "phase")
        # Until 1.33 a FoV rotation could be added to the light's angles.
        self.assertEqual(meaning(output_quantity="XMLD phase", fov_rotation_degrees=13.0), "phase")
        # What K2 is in these the formula does not say: no claim either way.
        self.assertEqual(meaning(fit_function="K0 + K1*cos(x - K2)^4"), "")
        self.assertEqual(meaning(fit_function=LARGEST + " + K3*x"), "")
        self.assertEqual(meaning(constraints="K2 > -pi/2"), "")
        self.assertEqual(meaning(output_quantity="XMLD amplitude"), "")
        self.assertEqual(k2_meaning(stack_of(np.zeros((1, 2, 2)), "other", units="deg")), "")


    def test_where_the_values_of_a_map_point_on_its_image(self) -> None:
        # Only the facts: a lab angle a lies along a on the lab's image, and
        # along FoVRot - a on the camera's.
        turn = {"operation": "rotate_image_from_metadata", "metadata_rotation_degrees": 25.0}
        angles = np.arange(-80.0, 90.0, 10.0)
        for formula, k2 in (
            (LARGEST, angles), (SMALLEST, angles), (SINE, 45.0 - angles), ("K0 + K1*cos(2*(x + K2))", -angles),
        ):
            for added in (0.0, 13.0):  # to the light's angles, until 1.33
                for before, after, shown in (
                    ([turn], [], angles), ([], [], 25.0 - angles), ([], [turn], angles),
                    ([by_hand(5.0)], [], 30.0 - angles), ([turn], [by_hand(90.0)], angles + 90.0),
                ):
                    fit = {
                        "operation": "xmld_map_fit", "output_quantity": "XMLD phase", "fit_function": formula,
                        "constraints": DEFAULT_XMLD_CONSTRAINTS, "fov_rotation_degrees": added,
                        "source": {"snapshot_attrs": {HISTORY: before, "FoVRot": 25.0}},
                    }
                    values = stack_of(np.zeros((1, 2, 2)), "map", **{HISTORY: [fit, *after]})
                    anticlockwise, offset = value_directions(values)
                    # A fit with the added angle finds K2 that much further.
                    found = k2 + (added if formula in (LARGEST, SMALLEST) else -added)
                    drawn = (found if anticlockwise else -found) + offset
                    with self.subTest(formula=formula, added=added, before=before, after=after):
                        self.assertLess(apart(drawn, shown).max(), 1e-6)
        unknown = {"operation": "xmld_map_fit", "output_quantity": "XMLD phase", "fit_function": SINE,
                   "constraints": DEFAULT_XMLD_CONSTRAINTS, "source": {"snapshot_attrs": {}}}
        self.assertIsNone(value_directions(stack_of(np.zeros((1, 2, 2)), "map", **{HISTORY: [unknown]})))

    def test_a_drift_correction_that_turned_the_map(self) -> None:
        fit = {
            "operation": "xmld_map_fit", "output_quantity": "XMLD angle", "fit_function": LARGEST,
            "constraints": DEFAULT_XMLD_CONSTRAINTS, "source": {"snapshot_attrs": {HISTORY: [], "FoVRot": 25.0}},
        }

        def drift(degrees: float) -> dict:
            cos, sin = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
            matrix = [[cos, -sin, 3.0], [sin, cos, -2.0], [0.0, 0.0, 1.0]]
            return {"operation": "apply_saved_drift_corrections", "transforms": [matrix]}

        def fitted(steps: list) -> ImageStack:
            return stack_of(np.zeros((1, 2, 2)), "map", units="deg", quantity="XMLD angle", **{HISTORY: steps})

        for steps, known in (([fit, drift(0.3)], True), ([fit, drift(8.0)], False), ([drift(8.0), fit], True)):
            with self.subTest(steps=[step["operation"] for step in steps], known=known):
                self.assertEqual(value_directions(fitted(steps)) == (False, 25.0), known)
                self.assertEqual("It is not known" in lost_note(fitted(steps)), not known)


class TypedTextTests(unittest.TestCase):
    """Formulas and constraints as they are typed, unfinished ones too."""

    def test_a_trial_step_that_overflows_does_not_end_the_fit(self) -> None:
        # One pixel ended it, minutes later: KeyError '__import__'.
        light = np.deg2rad(LIGHT)
        for formula, at in (("K0 + K1*exp(K2*x)", [0.0, 1.0, 1e4]), ("K0 + K1*ln(x + K2)", [0.0, 1.0, 0.0])):
            model, _names = compile_fit_function(formula)
            self.assertFalse(np.isfinite(model(light, np.array(at))).all())
            self.assertFalse(np.isfinite(model.at_each(light, np.array([at, at]))).all())
        rng = np.random.default_rng(3)
        data = 1.0 + 0.1 * np.cos(2.0 * light)[:, None, None] + 0.02 * rng.standard_normal((light.size, 2, 2))
        result = fit_xmld_map(data, light, fit_function="K0 + K1*cos(2*(x - K2)) + K3*ln(x + K4)", constraints="K1 >= 0")
        self.assertEqual(result.coefficients.shape, (5, 2, 2))

    def test_angles_with_decimal_commas(self) -> None:
        # For four layers this was taken as 0, 22, 5 and 45.
        np.testing.assert_array_equal(parse_angle_list("0; 22,5; 45", 3), [0.0, 22.5, 45.0])
        with self.assertRaisesRegex(ValueError, "4 needed, 3 given"):
            parse_angle_list("0; 22,5; 45", 4)
        np.testing.assert_array_equal(parse_angle_list("0, 22.5, \u221245", 3), [0.0, 22.5, -45.0])

    def test_unfinished_constraints_are_no_errors(self) -> None:
        from pyathina.complex_data import ComplexWarning

        # What is typed on the way ("pi/0" of "pi/0.5") opened an error box.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ComplexWarning)  # as athina has it
            for formula in (LARGEST, "K0 + K1^1.5*cos(2*(x - K2))"):
                for text in ("K2 <= pi/0.5", "K1 >= 10^400", "K1 >= (-1)^0.5", "K1 >= 2j", "K1 >= None"):
                    for end in range(len(text) + 1):
                        with self.subTest(formula=formula, typed=text[:end]):
                            self.assertTrue(k2_note(formula, text[:end]))
                            signal_at_k2(formula, text[:end])
            for text in ("K2 <= pi/0", "K1 >= 10^400", "K1 >= (-1)^0.5", "K1 >= None"):
                with self.assertRaisesRegex(ValueError, "Invalid numeric constraint value"):
                    parse_constraints(text, ("K0", "K1", "K2"))
            # A power that is complex for K1 < 0 is fitted, as no plain wave.
            light = np.deg2rad(LIGHT)
            data = (2.0 + 0.5**1.5 * np.cos(2.0 * (light - 0.3)))[:, None, None] * np.ones((1, 1, 2))
            formula = "K0 + K1^1.5*cos(2*(x - K2))"
            result = fit_xmld_map(data, light, fit_function=formula)
            np.testing.assert_allclose(result.coefficients[1], 0.5, atol=1e-3)
            # Only complex: these pixels cannot be fitted, and it goes on.
            self.assertEqual(fit_xmld_map(data, light, fit_function=formula, constraints="K1 <= -0.1").error_count, 2)


class SameCurveTests(unittest.TestCase):
    """Which of the K2 that give the same curve a typed function ends in."""

    def test_a_domain_is_not_speckled_by_half_turns(self) -> None:
        # Without limits on K2 the best of several starts was picked by
        # rounding: pixels of one domain came out 180° apart.
        rng = np.random.default_rng(9)
        light = np.deg2rad(LIGHT)
        data = 1.0 + 0.1 * np.cos(2.0 * (light - 0.5))[:, None, None] + 0.005 * rng.standard_normal((light.size, 8, 8))
        result = fit_xmld_map(
            data, light, fit_function="K0 + K1*cos(2*(x - K2)) + K3*cos(4*(x - K2))", constraints="K1 >= 0",
        )
        k2 = np.rad2deg(result.coefficients[2])
        self.assertLess(np.max(apart(k2, np.rad2deg(0.5))), 10.0)
        self.assertGreater(np.mean(np.abs(k2 - np.median(k2)) < 90.0), 0.9)

    def test_a_phase_at_one_end_of_its_range_goes_on_from_the_other(self) -> None:
        # One pixel in about 800 ends at 90° when the best is just above −90°.
        light = np.deg2rad(LIGHT)
        pixel = np.array([
            0.9714, 1.0064, 0.9973, 1.0144, 0.9928, 0.9898, 0.9782, 0.9506, 1.0154, 1.0324, 1.0351, 1.0181, 1.0254,
        ]).reshape(-1, 1, 1)
        formula = "K0 + K1*cos(2*(x - K2)) + K3*cos(4*(x - K2))"
        result = fit_xmld_map(pixel, light, fit_function=formula)
        # The best of fits that each have 0.2 rad of the range to themselves.
        least = min(
            fit_xmld_map(pixel, light, fit_function=formula, constraints=f"K1 >= 0\nK2 > {low}\nK2 <= {low + 0.2}").chi_square[0, 0]
            for low in np.arange(-np.pi / 2, np.pi / 2, 0.2)
        )
        self.assertLess(result.chi_square[0, 0], least * 1.0001)


class DeadRegionTests(unittest.TestCase):
    """The user, 2026-12-12: "Take care not to try to fit dead regions
    created by the rotation.\""""

    def test_the_corners_of_a_turned_stack_are_left_out(self) -> None:
        turned, _angle = rotate_image_from_metadata(stack_of(camera_images(25.0), "s", FoVRot=25.0))
        data = np.asarray(turned.data)
        dead = ~np.isfinite(data).any(axis=0)
        self.assertGreater(np.count_nonzero(dead), 4000)
        done = []
        # A formula without an exact solution, too: none of the dead pixels
        # goes to the (slow) iterative fitter.
        for formula in (LARGEST, SMALLEST, "K0 + K1*cos(2*(x - K2)) + K3*x"):
            small = data[:, :40, :40] if "K3" in formula else data
            empty = dead[:40, :40] if "K3" in formula else dead
            calls = []
            from scipy.optimize import least_squares

            def counted(*args, **kwargs):
                calls.append(1)
                return least_squares(*args, **kwargs)

            with patch("scipy.optimize.least_squares", counted):
                result = fit_xmld_map(
                    small, np.deg2rad(LIGHT), fit_function=formula,
                    progress_callback=lambda n, total: done.append((n, total)),
                )
            with self.subTest(formula=formula):
                np.testing.assert_array_equal(result.left_out, empty)
                self.assertEqual(result.left_out_count, np.count_nonzero(empty))
                self.assertEqual(result.error_count, 0)
                self.assertTrue(np.isnan(result.coefficients[:, empty]).all())
                self.assertTrue(np.isnan(result.chi_square[empty]).all())
                self.assertFalse(result.success[empty].any())
                self.assertTrue(result.success[~empty].all())
                self.assertTrue(np.isfinite(result.coefficients[:, ~empty]).all())
                self.assertEqual(done[-1], (empty.size, empty.size))
                if "K3" in formula:
                    # The usual start, the sine's and the cosines', and
                    # one from the other end of K2's range.
                    starts = 3 + xmld._PHASE_STARTS
                    self.assertLessEqual(len(calls), starts * np.count_nonzero(~empty))
                else:
                    self.assertEqual(calls, [])
                    self.assertEqual(result.closed_form_pixels, np.count_nonzero(~empty))

    def test_layers_that_do_not_fix_a_direction_are_left_out(self) -> None:
        # 0° and 180° are one polarization: -90, 0 and 90 are two.
        data = camera_images(0.0)[:, 40:60, 40:60]
        gaps = data.copy()
        gaps[:, 3, 3] = np.nan
        gaps[(0, 6, 12), 3, 3] = data[(0, 6, 12), 3, 3]
        gaps[:, 4, 4] = np.nan
        gaps[(0, 5, 9), 4, 4] = data[(0, 5, 9), 4, 4]  # three: an answer
        for formula in (LARGEST, SINE):
            result = fit_xmld_map(gaps, np.deg2rad(LIGHT), fit_function=formula)
            self.assertEqual(np.argwhere(result.left_out).tolist(), [[3, 3]])
            self.assertEqual(result.error_count, 0)
            every = fit_xmld_map(data[[0, 6, 12]], np.deg2rad(LIGHT[[0, 6, 12]]), fit_function=formula)
            self.assertTrue(every.left_out.all())

    def test_a_region_filled_with_one_value_has_no_angle(self) -> None:
        # Corners filled with zeros (another program's rotation) came out at
        # 0°, as a domain; so would any other constant, at a random angle.
        data = camera_images(0.0)
        data[:, :10] = 0.0
        data[:, 10:20] = 7.3
        data[3, :5] = np.nan  # still the same value in every layer it has
        data[2:, 40, :3] = np.nan  # two layers left: too few
        data[2:5, 41, :3] = np.nan  # enough
        result = fit_xmld_map(data, np.deg2rad(LIGHT))
        wanted = np.zeros(data.shape[1:], dtype=bool)
        wanted[:20] = True
        wanted[40, :3] = True
        np.testing.assert_array_equal(result.left_out, wanted)
        self.assertTrue(np.isnan(result.coefficients[:, wanted]).all())
        self.assertTrue(np.isfinite(result.coefficients[:, ~wanted]).all())
        self.assertEqual(result.error_count, 0)

    def test_an_unused_layer_does_not_make_a_signal(self) -> None:
        # A layer without an angle is not fitted: what it holds cannot make
        # a constant pixel one that changes.
        data = np.full((4, 1, 1), 2.0)
        data[3] = 9.0
        result = fit_xmld_map(data, np.deg2rad([0.0, 45.0, 90.0, np.nan]))
        self.assertTrue(result.left_out.all())


class LabTurnTests(unittest.TestCase):
    """From the camera's images to the lab's."""

    TURN = {"operation": "rotate_image_from_metadata"}

    def test_the_turn_undoes_the_camera(self) -> None:
        for flipped in ("y", "x"):
            for fov_rotation in (25.0, -13.0, 0.0, 90.0, -140.0):
                stack = stack_of(camera_images(fov_rotation, flipped=flipped), "s")
                turn = LabTurn(fov_rotation, flip_y=flipped == "y", flip_x=flipped == "x")
                lab = np.asarray(turn.apply(stack).data)
                truth = lab_images(*lab.shape[1:])
                good = np.isfinite(lab)
                with self.subTest(flipped=flipped, fov_rotation=fov_rotation):
                    self.assertGreater(np.corrcoef(lab[good], truth[good])[0, 1], 0.98)
                    # The disc shows any mirroring left.
                    self.assertLess(np.corrcoef(lab[good], truth[:, ::-1][good])[0, 1], 0.5)
                    self.assertEqual(empty_corners(turn.apply(stack)), fov_rotation % 90.0 != 0.0)

    def test_the_default_is_the_step_of_rotate_by_fovrot(self) -> None:
        stack = stack_of(camera_images(25.0)[:2], "s", FoVRot=25.0)
        turned, _angle = rotate_image_from_metadata(stack)
        np.testing.assert_array_equal(lab_start(stack).turn.apply(stack).data, turned.data)

    def test_flips_alone_move_whole_pixels(self) -> None:
        data = np.arange(24.0).reshape(1, 4, 6)
        for flip_y, flip_x in ((True, False), (False, True), (True, True), (False, False)):
            wanted = data[:, ::-1] if flip_y else data
            wanted = wanted[:, :, ::-1] if flip_x else wanted
            turn = LabTurn(0.0, flip_y=flip_y, flip_x=flip_x)
            np.testing.assert_allclose(turn.apply(stack_of(data, "s")).data, wanted, atol=1e-12)
            self.assertEqual(turn.needed, flip_y or flip_x)
        self.assertTrue(LabTurn(25.0).needed)
        self.assertFalse(LabTurn(360.0).needed)
        # Flips first, then the turn, counter-clockwise as seen.
        both = rotate_stack(stack_of(data, "s"), 90.0, flip_y=True, flip_x=True)
        np.testing.assert_allclose(both.data[0], np.rot90(data[0, ::-1, ::-1]), atol=1e-12)

    def start(self, *records, last=None, **attrs):
        """(the note's first words, FoVRot, Flip y) the dialog starts with."""
        start = lab_start(stack_of(np.zeros((1, 4, 4)), "m", **attrs, **{HISTORY: list(records)}), last)
        self.assertFalse(start.turn.flip_x)
        return " ".join(start.note.split()[:2]), start.turn.fov_rotation, start.turn.flip_y

    def test_what_the_dialog_starts_with(self) -> None:
        metadata = {"elmitec": {"FoVRot": -13.0}}
        self.assertEqual(self.start(**metadata), ("FoVRot from", -13.0, True))
        self.assertEqual(self.start(last=40.0, **metadata), ("FoVRot from", -13.0, True))
        # Turned already: turning again would undo it. Twice is as the camera took it.
        self.assertEqual(self.start(self.TURN, **metadata), ("Turned already:", 0.0, False))
        self.assertEqual(self.start(self.TURN, {"operation": "edges"}, self.TURN, **metadata), ("FoVRot from", -13.0, True))
        # The same by hand, and what is left after another turn.
        self.assertEqual(self.start(by_hand(-13.0, "y"), **metadata), ("Turned already:", 0.0, False))
        self.assertEqual(self.start(by_hand(5.0), **metadata), ("Rotated before:", -8.0, True))
        self.assertEqual(self.start(by_hand(5.0), by_hand(-5.0), **metadata), ("FoVRot from", -13.0, True))
        self.assertEqual(self.start(by_hand(0.0, "y"), **metadata), ("Rotated before:", -13.0, False))
        self.assertEqual(self.start(self.TURN, by_hand(90.0), **metadata), ("Rotated before:", -90.0, False))
        # No FoVRot: asked for, starting with the last one given.
        self.assertEqual(self.start(), ("Not in", 0.0, True))
        self.assertEqual(self.start(last=40.0), ("Not in", 40.0, True))
        self.assertEqual(self.start(by_hand(5.0)), ("Not in", 5.0, True))
        self.assertEqual(self.start(by_hand(5.0), last=40.0), ("The last", 45.0, True))
        self.assertEqual(self.start(by_hand(25.0, "y"), last=40.0), ("Turned by", 0.0, False))
        # Images that differ in it, and a command that can have turned them.
        self.assertEqual(self.start(a={"FoVRot": 1.0}, b={"FoVRot": 2.0}), ("The images", 1.5, True))
        command = {"operation": "console", "parameters": {"command": "MatrixTranspose m"}}
        self.assertEqual(self.start(command, **metadata), ("How the", -13.0, True))
        # The lab, whatever FoVRot the metadata has: the user gave the turn.
        fitted = {**by_hand(40.0, "y"), "made_for": LAB_TURN}
        self.assertEqual(self.start(fitted, **metadata), ("Turned already:", 0.0, False))
        self.assertEqual(self.start(fitted, by_hand(10.0)), ("Rotated before:", -10.0, False))

    def test_the_turn_left_is_exact_after_any_flips_and_turns(self) -> None:
        # Random sequences of athina's own commands on the camera's images,
        # then the turn the dialog offers: the lab, against its own picture.
        rng = np.random.default_rng(11)
        for trial in range(40):
            fov_rotation = float(rng.choice([25.0, -13.0, 0.0, 140.0, 90.0]))
            stack = stack_of(camera_images(fov_rotation, noise=0.0)[:7:3], "s", FoVRot=fov_rotation)
            records = []
            for _step in range(int(rng.integers(0, 4))):
                which = rng.integers(0, 4)
                if which == 0:
                    records.append(dict(self.TURN, metadata_rotation_degrees=fov_rotation))
                    stack = rotate_image_from_metadata(stack)[0]
                elif which == 1:
                    records.append({"operation": "rotate_axes", "permutation": "YXZ"})
                    stack = rotate_axes(stack, "YXZ")
                else:
                    flips = str(rng.choice(["", "y", "x", "xy"]))
                    angle = float(rng.choice([0.0, 10.0, -35.0, 90.0, 180.0]))
                    records.append(by_hand(angle, flips))
                    stack = rotate_stack(stack, angle, flip_y="y" in flips, flip_x="x" in flips)
            stack.data_array.attrs[HISTORY] = records
            lab = np.asarray(lab_start(stack).turn.apply(stack).data)
            truth = lab_images(*lab.shape[1:])[:7:3]
            good = np.isfinite(lab)
            match = np.corrcoef(lab[good], truth[good])[0, 1]
            with self.subTest(trial=trial, fov_rotation=fov_rotation, records=records):
                self.assertGreater(match, 0.9)  # turned over again each time
                for other in (truth[:, ::-1], truth[:, :, ::-1], np.roll(truth, 1, axis=0)):
                    self.assertGreater(match, np.corrcoef(lab[good], other[good])[0, 1] + 0.2)

    def test_a_turn_goes_the_way_the_window_shows(self) -> None:
        # A window draws an axis that runs backwards the other way round: the
        # array is laid so that the window shows the camera's image.
        for backwards in ((), ("x",), ("y",), ("y", "x")):
            axes = [{"y": 1, "x": 2}[axis] for axis in backwards]
            shown = camera_images(25.0, noise=0.0)[:3]
            stack = stack_of(np.flip(shown, axis=axes) if axes else shown, "s", FoVRot=25.0)
            array = stack.data_array
            for axis in backwards:
                array = array.assign_coords({axis: np.asarray(array.coords[axis])[::-1]})
            stack = ImageStack.from_xarray(array, name="s")
            for turned in (rotate_image_from_metadata(stack)[0], lab_start(stack).turn.apply(stack)):
                lab = np.asarray(turned.data)
                lab = np.flip(lab, axis=axes) if axes else lab
                truth, good = lab_images(*lab.shape[1:])[:3], np.isfinite(lab)
                with self.subTest(backwards=backwards):
                    self.assertGreater(np.corrcoef(lab[good], truth[good])[0, 1], 0.98)
                    for axis, step in (("x", turned.x_coords), ("y", turned.y_coords)):
                        self.assertEqual(bool(step[0] > step[-1]), axis in backwards)

    def test_real_axes_turn(self) -> None:
        # Rounded to single precision, and nanometres given in metres.
        data = camera_images(25.0)[:1]
        expected = rotate_stack(stack_of(data, "s"), 25.0, flip_y=True).data
        for x in (
            np.float32(0.0123) * np.arange(128, dtype=np.float32) + np.float32(100.0),
            5e-9 * np.arange(128),
        ):
            stack = stack_of(data, "s")
            array = stack.data_array.assign_coords(x=np.asarray(x, dtype=float), y=np.asarray(x, dtype=float))
            turned = LabTurn(25.0, flip_y=True).apply(ImageStack.from_xarray(array, name="s"))
            self.assertEqual(turned.data.shape, expected.shape)
            both = np.isfinite(turned.data) & np.isfinite(expected)
            np.testing.assert_allclose(turned.data[both], expected[both], atol=0.05)
        uneven = stack_of(data, "s").data_array.assign_coords(x=np.arange(128.0) ** 1.1)
        with self.assertRaisesRegex(ValueError, "evenly spaced.*\n\nWith FoVRot 0 and no flip"):
            LabTurn(25.0).apply(ImageStack.from_xarray(uneven, name="s"))

    def test_what_is_made_from_images_keeps_how_they_lie(self) -> None:
        def made(*images):
            return {"operation": "xmcd", "sources": {f"w{n}": image for n, image in enumerate(images, 1)}}

        def image(frame, fov_rotation):
            return {**frame_record(frame), "image_fov_rotation_degrees": fov_rotation}

        camera, lab = image(Frame(), 25.0), image(Frame(flipped=True, turn=25.0), 25.0)
        self.assertEqual(self.start(made(camera, camera)), ("FoVRot from", 25.0, True))
        self.assertEqual(self.start(made(lab, lab)), ("Turned already:", 0.0, False))
        self.assertEqual(self.start(made(camera, camera), self.TURN), ("Turned already:", 0.0, False))
        rotated = image(Frame(turn=5.0), 25.0)
        self.assertEqual(self.start(made(rotated, rotated)), ("Rotated before:", 30.0, True))
        self.assertEqual(self.start(made(camera, image(Frame(), 10.0))), ("The images", 17.5, True))
        self.assertEqual(self.start(made(camera, lab)), ("How the", 25.0, True))
        self.assertEqual(self.start(made(image(None, 25.0), camera)), ("How the", 25.0, True))
        # Of athina until 1.33: not known, and no FoVRot.
        self.assertEqual(self.start(made({}, {})), ("Not in", 0.0, True))
        self.assertIsNone(image_frame(stack_of(np.zeros((1, 4, 4)), "m", **{HISTORY: [made({}, {})]})))

    def test_a_map_lies_as_the_stack_it_was_made_from(self) -> None:
        def frame(*history, **attrs):
            return image_frame(stack_of(np.zeros((1, 4, 4)), "m", **attrs, **{HISTORY: list(history)}))

        turn = dict(self.TURN, metadata_rotation_degrees=25.0)
        for before in ([], [turn], [by_hand(3.0)], [turn, turn]):
            # A fit of 1.33: as the stack it kept the metadata of.
            old = {"operation": "xmld_map_fit", "source": {"snapshot_attrs": {HISTORY: before}}}
            self.assertEqual(frame(old), frame(*before))
            self.assertEqual(frame(old, {"operation": "edges"}, turn), frame(*before, turn))
            # Since: in the lab, as the user said in the dialog.
            new = {"operation": "xmld_map_fit", "source": {**old["source"], **frame_record(Frame("lab"))}}
            self.assertEqual(frame(new), Frame("lab"))
        self.assertEqual(frame(turn), Frame(flipped=True, turn=25.0))
        self.assertTrue(frame(turn, turn).untouched)

    def test_lie_alike(self) -> None:
        def stack(*history, **attrs):
            return stack_of(np.zeros((1, 4, 4)), "m", **attrs, **{HISTORY: list(history)})

        turn = dict(self.TURN, metadata_rotation_degrees=0.0)
        fitted = {**by_hand(0.0, "y"), "made_for": LAB_TURN}
        camera, lab, map_of_lab = stack(FoVRot=0.0), stack(turn, FoVRot=0.0), stack(fitted)
        self.assertTrue(lie_alike(lab, map_of_lab))
        self.assertFalse(lie_alike(camera, map_of_lab))  # of one size, but mirrored
        self.assertFalse(lie_alike(camera, lab))
        self.assertFalse(lie_alike(lab, stack(turn, by_hand(180.0), FoVRot=0.0)))
        self.assertIsNone(lie_alike(stack(), map_of_lab))  # an image of another program

    def test_a_color_wheels_fovrot_is_no_metadata(self) -> None:
        # Rotate by FoVRot refused an image ("different FoV rotation values")
        # whose color wheel (of athina 1.25 to 1.33) had another FoVRot
        # typed, and took the wheel's for an image without any.
        wheel = {"pyathina_drawing": [{"kind": "colorwheel", "frame": "camera", "fov_rotation": 10.0}]}
        stack = stack_of(np.ones((1, 8, 8)), "m", elmitec={"FoVRot": 25.0}, **wheel)
        self.assertEqual(fov_rotation_from_metadata(stack), 25.0)
        self.assertEqual(rotate_image_from_metadata(stack)[1], -25.0)
        with self.assertRaises(ValueError):
            fov_rotation_from_metadata(stack_of(np.ones((1, 8, 8)), "m", **wheel))

    def test_a_mirrored_wheel_turns_with_its_image(self) -> None:
        # What lay along a direction lies, flipped and turned, along another.
        from pyathina.color_wheel import value_directions as on_wheel, wheel_turn

        wheel = {"kind": "colorwheel", "frame": "camera", "fov_rotation": 25.0, "first": -90.0, "last": 90.0}
        plain = {"kind": "colorwheel", "frame": "image", "rotation": 20.0, "first": -90.0, "last": 90.0}
        stack = stack_of(np.ones((1, 8, 8)), "m", pyathina_drawing=[wheel, plain, {"kind": "text", "text": "a"}])
        for turn, flips in ((25.0, "y"), (40.0, ""), (-70.0, "x"), (10.0, "yx"), (180.0, "y")):
            turned = rotate_stack(stack, turn, flip_y="y" in flips, flip_x="x" in flips)
            drawn, ordinary, text = turned.data_array.attrs["pyathina_drawing"]
            self.assertEqual((ordinary, text), (plain, {"kind": "text", "text": "a"}))
            for value in (-60.0, 0.0, 35.0):
                direction = 25.0 - value
                direction = -direction if "y" in flips else direction
                direction = (180.0 - direction if "x" in flips else direction) + turn
                with self.subTest(turn=turn, flips=flips, value=value):
                    self.assertLess(apart(on_wheel(value, *wheel_turn(drawn)), direction), 1e-9)
        to_lab = rotate_stack(stack, 25.0, flip_y=True).data_array.attrs["pyathina_drawing"][0]
        self.assertEqual(wheel_turn(to_lab), (0.0, False))  # an ordinary wheel
        self.assertEqual(stack.data_array.attrs["pyathina_drawing"][0], wheel)

    def test_repeat_processing_leaves_the_fits_turn_and_the_lab(self) -> None:
        record = {"operation": "rotate_image", **LabTurn(25.0, flip_y=True).record(), "made_for": LAB_TURN}
        [step] = steps_of(stack_of(np.ones((1, 8, 8)), "domains_lab", **{HISTORY: [record]}))
        self.assertEqual(step.title, "Rotate 25° after flipping top to bottom")
        self.assertEqual(step.reason, "Fit XMLD map turns each stack itself, by its own FoVRot")
        # By hand it is repeated; Rotate by FoVRot not on what is in the lab.
        [step] = steps_of(stack_of(np.ones((1, 8, 8)), "by hand", **{HISTORY: [by_hand(25.0, "yx")]}))
        self.assertEqual((step.title, step.reason), ("Rotate 25° after flipping top to bottom and left to right", ""))
        fit = {"operation": "xmld_map_fit", "source": {"snapshot_attrs": {HISTORY: [record]}}}
        check_target(stack_of(np.ones((1, 8, 8)), "camera", FoVRot=25.0), [self.TURN])
        check_target(stack_of(np.ones((1, 8, 8)), "rotated", **{HISTORY: [by_hand(5.0)]}), [self.TURN])
        for history in ([record], [self.TURN], [fit], [by_hand(25.0, "y")]):
            lab = stack_of(np.ones((1, 8, 8)), "lab", FoVRot=25.0, **{HISTORY: history})
            with self.assertRaisesRegex(ValueError, "it was turned already"):
                check_target(lab, [self.TURN])
            check_target(lab, [by_hand(5.0)])


class _FitWindow(MainWindowTestCase):
    """Fit XMLD map run through the window, and what its maps, wheels and
    arrows show measured on the picture."""

    CLEAR_SETTINGS = ("xmld",)  # the dialog's last choice

    def setUp(self) -> None:
        super().setUp()
        self.boxes = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(
                QMessageBox, kind, side_effect=lambda *args, **_kw: self.boxes.append(args[2])
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(XMLDFitDialog, "last_fov_rotation", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    # ------------------------------------------------------------- helpers
    def add(self, data, name, **attrs) -> str:
        return self.window.add_stack_to_experiment(stack_of(data, name, **attrs))

    def item(self, name: str):
        return next(item for item in self.window.experiment.items() if item.name == name)

    def names(self) -> set[str]:
        return {item.name for item in self.window.experiment.items()}

    def show(self, item_id):
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.app.processEvents()
        return display

    def turn(self, item_id) -> None:
        """Image > Geometry > Rotate by FoVRot."""
        self.show(item_id)
        self.window.rotate_active_image_from_metadata()
        self.app.processEvents()

    def rotate_by_hand(self, item_id, angle, flip_y=False) -> None:
        """Image > Rotate image…, Overwrite."""
        self.show(item_id)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window._overwrite_with_rotation(item_id, angle, flip_y)
        self.app.processEvents()

    def turn_answering(self, item_id, answer) -> list[str]:
        """Image > Geometry > Rotate by FoVRot, with ``answer`` to its question; the
        questions asked."""
        with patch.object(QMessageBox, "question", return_value=answer) as question:
            self.turn(item_id)
        return [call.args[2] for call in question.call_args_list]

    def start_fit(self, item_id, change=None) -> XMLDFitDialog:
        """Fit XMLD map as its dialog opens (``change`` touches it first)."""
        init, opened = XMLDFitDialog.__init__, []

        def created(dialog, *args, **kwargs):
            init(dialog, *args, **kwargs)
            opened.append(dialog)

        def run(dialog):
            if change is not None:
                change(dialog)
            dialog.accept()
            return dialog.result()

        with (
            patch.object(self.window.workspace, "selected_item_ids", return_value=[item_id]),
            patch("pyathina.app_xmld.XMLDFitDialog.exec", run),
            patch("pyathina.app_xmld.XMLDFitDialog.__init__", created),
        ):
            self.window.fit_selected_xmld_map()
        return opened[0]

    def wait(self, *, until=None) -> None:
        """Until the fit ended, or ``until()`` is true."""
        deadline = time.monotonic() + 30.0

        def waiting() -> bool:
            return self.window._xmld_fit_thread is not None and not (until and until())

        while waiting() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        if waiting():  # stopped, or closing the window would ask about it and wait forever
            self.window.abort_xmld_fit()
            while self.window._xmld_fit_thread is not None:
                self.app.processEvents()
                time.sleep(0.005)
            self.fail("the fit did not end in 30 s")

    def fit(self, item_id, change=None):
        """The K2 map of a fit."""
        before = {item.item_id for item in self.window.experiment.items()}
        self.dialog = self.start_fit(item_id, change)
        self.wait()
        return next(
            item for item in self.window.experiment.items()
            if item.item_id not in before
            and item.stack.data_array.attrs.get("quantity") in ("XMLD angle", "XMLD phase")
        )

    def off_the_edges(self, stack) -> float:
        """The median angle between the map and the edges under it, as the
        image shows them."""
        values = stack.data[0]
        ring, edge, _disc = sample(*seen(*values.shape))
        self.assertFalse(np.any(ring & ~np.isfinite(values)))
        return float(np.median(apart(values, edge)[ring]))

    def arrows(self, display):
        """Open the arrow map of ``display`` (blocks of 6); its dialog."""
        self.window._set_active_window(display.item_id, display)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        self.window._apply_arrow_map(display, replace(dialog.settings(), block=6, threshold=0.8))
        self.app.processEvents()
        return dialog

    def arrows_off_the_edges(self, display) -> float:
        settings = self.window._arrow_map_dialog_for(display).settings()
        blocks = self.window._arrow_map_field(display, settings)
        arrows = self.window._arrow_map_arrows(display, settings, blocks)
        rows, columns = np.nonzero(np.isfinite(blocks.uniformity) & (blocks.uniformity >= 0.8))
        x, up = seen(*display.stack.shape2d)
        x, up = x[rows * 6 + 3, columns * 6 + 3], up[rows * 6 + 3, columns * 6 + 3]
        ring, edge, _disc = sample(x, up)
        self.assertGreater(np.count_nonzero(ring), 20)
        drawn = np.degrees(np.arctan2(-arrows.uy, arrows.ux))
        return float(np.median(apart(drawn, edge)[ring]))

    def wheel_dialog(self, display, turned_to: float | None = None) -> dict:
        """What Color wheel… starts with on ``display``, and its note; a wheel
        is added as it starts, or at the rotation ``turned_to``."""
        asked = {}

        def ask(_parent, first, last, rotation, context):
            asked.update(rotation=rotation, note=context.get("note", ""))
            return first, last, rotation if turned_to is None else turned_to

        display.viewer.drawing_layer._ask_range = ask
        self.assertIsNotNone(display.viewer.drawing_layer.add_color_wheel())
        return asked


class InspectedPixelTests(_FitWindow):
    def test_the_inspector_closes_when_the_console_moved_the_pixels(self) -> None:
        """It went on with the fit of another place under the cursor."""
        rows, columns = np.mgrid[:16, :24]
        light = np.arange(-90.0, 91.0, 30.0)
        data = 10.0 + 2.0 * np.cos(2.0 * np.deg2rad(light[:, None, None] - (10.0 + 2.0 * columns + rows)))
        for turned in (0.0, None):  # with FoVRot, and without
            for command, stays in (
                ("Rotate 5, {0}", False), ("{0} *= 2", True), ("Reverse/DIM=0 {0}", True),
                # The points after them move up, but not their axis.
                ("DeletePoints/M=0 0,2, {0}", False), ("DeletePoints/M=1 3,2, {0}", False), ("DeletePoints/M=0 20,4, {0}", True),
                ("{0} = np.roll({0}, 3, axis=-1)", False), ("{0} = np.roll({0}[:, 2:14], 3, axis=-1)", False),
                ("{0} = {0}[:, 2:14, 2:20]", True), ("{0} = {0}[:, ::-1]", True), ("{0} = Scale({0}, x=(0, 46))", True),
            ):
                with self.subTest(turned=turned, command=command):
                    stack = ImageStack(data, name="Fe").with_linear_axis_ranges(
                        z_range=(-90.0, 90.0), axis_units={"z": "deg"}
                    )
                    if turned is not None:
                        stack.data_array.attrs["FoVRot"] = turned
                    angle = self.fit(self.window.add_stack_to_experiment(stack))
                    self.show(angle.item_id)
                    with patch.object(self.window.workspace, "selected_item_ids", return_value=[angle.item_id]):
                        self.window.inspect_saved_xmld_fit()
                    inspector = self.window.xmld_fit_windows[-1]
                    self.window.experiment.set_current_folder(angle.parent_id)
                    console = self.window._console_window()
                    if "{0} = " in command:
                        console.set_mode("python")
                        with console.around_line():
                            console.console.push(command.format(angle.name))
                    else:
                        console.run_igor_command(command.format(angle.name))
                    self.app.processEvents()
                    inspector.display._info_cursor.move_to(angle.stack.x_coords[12], angle.stack.y_coords[5])
                    self.app.processEvents()
                    self.assertEqual(inspector in self.window.xmld_fit_windows, stays)
                    if stays:
                        value = angle.stack.data[0, 5, 12] / (2.0 if "*=" in command else 1.0)
                        self.assertAlmostEqual(np.rad2deg(inspector.pixel_fit()["coefficients"]["K2"]), value, places=3)
                        inspector.close()

    def test_a_wave_without_a_size_keeps_the_error_of_it(self) -> None:
        """K1 = 1e-12 in noise of 0.07 stood there without an error, and K2
        without "(uncertain)", as if both were exact."""
        x = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        for form in ("K0 + K1*cos(2*(x - K2))", "K0 - K1*cos(2*(x - K2))", "K0 + K1*sin(2*(x - K2))"):
            for size, sure in ((1.0, True), (0.1, False), (1e-12, False), (0.0, False)):
                with self.subTest(form=form, size=size):
                    y = 10.0 + size * np.cos(2.0 * (x - 0.3)) + 0.2 * np.cos(4.0 * x)
                    data = np.broadcast_to(y[:, None, None], (x.size, 2, 2)).copy()
                    result = fit_xmld_map(data, x, fit_function=form)
                    inspector = XMLDInteractiveFitWindow(ImageStack(data), result, x, form, source_name="Fe")
                    self.addCleanup(inspector.close)
                    inspector.show_pixel(0, 0)
                    self.assertAlmostEqual(inspector.pixel_fit()["errors"]["K1"], 1.0 / 15.0, places=6)
                    self.assertIn("± 0.067", inspector.line.text())
                    self.assertEqual("(uncertain)" in inspector.line.text(), not sure)
        # A fit leaves last digits at K1 and any angle, others on each computer.
        for level, left, angle in itertools.product((10.0, 3.3), np.logspace(-17.0, -10.0, 29), (0.3, 1.4, 2.6)):
            errors = inspector._errors(0, 0, np.array([level, left, angle]))
            self.assertAlmostEqual(errors["K1"], 1.0 / 15.0, delta=1e-4)


class XMLDMapWindowTests(_FitWindow):
    """Fit XMLD map through the window, with the image turned to the lab."""

    def setUp(self) -> None:
        super().setUp()
        app_settings().setValue(XMLDFitDialog.FOV_ROTATION_TURNS_KEY, "image")

    # ------------------------------------------------- the three questions
    def test_the_fit_turns_the_stack_and_the_map_shows_the_directions(self) -> None:
        for fov_rotation in (25.0, -13.0, -140.0):
            with self.subTest(fov_rotation=fov_rotation):
                data = camera_images(fov_rotation)
                stack_id = self.add(data, f"domains{fov_rotation:g}", FoVRot=fov_rotation)
                angle = self.fit(stack_id)
                name = f"domains{fov_rotation:g}_lab"
                self.assertEqual(self.dialog.spin_fov_rotation.value(), fov_rotation)
                self.assertEqual((self.dialog.chk_flip_y.isChecked(), self.dialog.chk_flip_x.isChecked()), (True, False))
                self.assertEqual(angle.name, f"{name}_xmld_angle")
                self.assertLess(self.off_the_edges(angle.stack), 1.0)
                # The wheel and the arrows as they come: nothing to turn.
                display = self.show(angle.item_id)
                self.assertEqual(self.wheel_dialog(display), {"rotation": 0.0, "note": ""})
                dialog = self.arrows(display)
                settings = dialog.settings()
                self.assertEqual((settings.period, settings.anticlockwise, settings.offset), (180, True, 0.0))
                self.assertTrue(dialog.chk_anticlockwise.isChecked())
                self.assertLess(self.arrows_off_the_edges(display), 0.5)
                self.assertNotIn("⚠", dialog.lbl_status.toolTip())
                display.close()
                # The stack in the lab beside its maps; the original as it was.
                lab = self.item(name)
                self.assertEqual(lab.stack.data.shape[1:], angle.stack.data.shape[1:])
                record = lab.stack.data_array.attrs[HISTORY][-1]
                self.assertEqual(
                    (record["operation"], record["angle_degrees_counterclockwise"], record["vertical_flip"], record["horizontal_flip"]),
                    ("rotate_image", fov_rotation, True, False),
                )
                original = self.window.experiment.get(stack_id)
                np.testing.assert_array_equal(original.stack.data, data)
                self.assertNotIn(HISTORY, original.stack.data_array.attrs)
                fit = angle.stack.data_array.attrs[HISTORY][-1]
                self.assertEqual(fit["source"]["item_id"], lab.item_id)
                self.assertEqual(fit["turned_from"]["item_id"], stack_id)
                self.assertNotIn("fov_rotation_degrees", fit)
        self.assertEqual(self.boxes, [])

    def test_flip_x_for_images_mirrored_that_way(self) -> None:
        stack_id = self.add(camera_images(25.0, flipped="x"), "domains", FoVRot=25.0)

        def flip_x(dialog):
            dialog.chk_flip_y.setChecked(False)
            dialog.chk_flip_x.setChecked(True)

        self.assertLess(self.off_the_edges(self.fit(stack_id, flip_x).stack), 1.0)

    def test_a_stack_turned_before_is_fitted_as_it_is(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        self.turn(stack_id)
        angle = self.fit(stack_id)
        self.assertEqual(self.dialog.spin_fov_rotation.value(), 0.0)
        self.assertFalse(self.dialog.chk_flip_y.isChecked())
        self.assertEqual(angle.name, "domains_xmld_angle")
        self.assertNotIn("domains_lab", self.names())
        self.assertNotIn("turned_from", angle.stack.data_array.attrs[HISTORY][-1])
        self.assertLess(self.off_the_edges(angle.stack), 1.0)
        # So is the stack a fit turned: fitted again, it stays in the lab.
        other = self.add(camera_images(25.0), "other", FoVRot=25.0)
        self.fit(other)
        again = self.fit(self.item("other_lab").item_id)
        self.assertEqual(again.name, "other_lab_xmld_angle_0")
        self.assertLess(self.off_the_edges(again.stack), 1.0)

    def test_rotate_by_fovrot_asks_before_an_image_leaves_the_lab(self) -> None:
        yes, cancel = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Cancel
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        self.fit(stack_id)
        for name in ("domains_lab", "domains_lab_xmld_angle", "domains_lab_xmld_amplitude"):
            item = self.item(name)
            values = np.array(item.stack.data)
            with self.subTest(name=name):
                [question] = self.turn_answering(item.item_id, cancel)
                self.assertIn(f"{name} was turned already.", question)
                np.testing.assert_array_equal(self.item(name).stack.data, values)
                # It may be meant, and the next press undoes it as ever.
                self.assertEqual(len(self.turn_answering(item.item_id, yes)), 1)
                self.assertTrue(image_frame(self.item(name).stack).mirrored)
                self.assertIn(f"Turned {name} by its FoVRot", self.window.statusBar().currentMessage())
                self.assertEqual(self.turn_answering(item.item_id, cancel), [])
                np.testing.assert_array_equal(self.item(name).stack.data, values)
        # The camera's image goes to the lab unasked, and back.
        self.assertEqual(self.turn_answering(stack_id, cancel), [])
        self.assertIn("Turned domains to the lab", self.window.statusBar().currentMessage())
        self.assertEqual(self.turn_answering(stack_id, cancel), [])
        # After another turn it would miss the lab by that turn: it says so.
        rotated = self.add(camera_images(25.0), "rotated", FoVRot=25.0)
        self.rotate_by_hand(rotated, 5.0)
        [question] = self.turn_answering(rotated, cancel)
        self.assertIn("rotated was rotated before.", question)
        self.assertIn("This one would miss the lab by 5°.", question)
        self.rotate_by_hand(rotated, -5.0)
        self.assertEqual(self.turn_answering(rotated, cancel), [])
        self.assertIn("Turned rotated to the lab", self.window.statusBar().currentMessage())
        # Without a FoVRot there is nothing to ask.
        unknown = self.add(camera_images(25.0), "unknown")
        self.fit(unknown, lambda dialog: dialog.spin_fov_rotation.setValue(25.0))
        self.assertEqual(self.boxes, [])
        self.assertEqual(self.turn_answering(self.item("unknown_lab").item_id, cancel), [])
        [box] = self.boxes
        self.assertIn("No FoVRot", box)

    def test_an_xmcld_stack_knows_how_its_images_lie(self) -> None:
        # An XMC(L)D result has none of its images' metadata.
        for turned in (False, True):
            ids = [self.add(camera_images(25.0) * factor, f"w{factor}", FoVRot=25.0) for factor in (1.0, 0.5)]
            if turned:
                for item_id in ids:
                    self.turn(item_id)
            before = self.names()
            sources = tuple(self.window.experiment.get(item_id) for item_id in ids)
            # w1 changes with the light, w2 does not: the XMLD has the signal.
            sources[1].stack.data_array.values[:] = np.where(np.isfinite(sources[1].stack.data), 10.0, np.nan)
            with (
                patch.object(self.window.workspace, "selected_item_ids", return_value=ids),
                patch.object(self.window, "_select_xmcd_sources", return_value=sources),
            ):
                self.window.calculate_selected_xmcd()
            [name] = self.names() - before - {"xmcd3d_undo"}
            self.assertEqual(fov_rotation_from_metadata(self.item(name).stack), 25.0)
            angle = self.fit(self.item(name).item_id)
            with self.subTest(turned=turned):
                self.assertEqual(self.dialog.chk_flip_y.isChecked(), not turned)
                self.assertEqual(self.dialog.spin_fov_rotation.value(), 0.0 if turned else 25.0)
                self.assertLess(self.off_the_edges(angle.stack), 1.0)

    def test_images_of_two_layer_stacks_know_how_they_lie(self) -> None:
        # The XMLD of two images at each light angle (X on their stack), then
        # the results stacked and fitted.
        def made(action) -> str:
            before = {item.item_id for item in self.window.experiment.items()}
            action()
            [item] = [
                item for item in self.window.experiment.items()
                if item.item_id not in before and item.kind != "backup"
            ]
            return item.item_id

        for turned in (False, True):
            results = []
            for i, layer in enumerate(camera_images(25.0)[::3]):  # every 45°
                ids = [
                    self.add(image[np.newaxis], f"{name}{i}", FoVRot=25.0)
                    for name, image in (("w1_", layer), ("w2_", np.full_like(layer, 10.0)))
                ]
                if turned:
                    for item_id in ids:
                        self.turn(item_id)
                pair = made(lambda ids=ids: self.window.make_stack_from_selected(ids))
                self.show(pair)
                with patch.object(self.window.workspace, "selected_item_ids", return_value=[pair]):
                    results.append(made(self.window.calculate_selected_xmcd))
            stack = made(lambda results=results: self.window.make_stack_from_selected(results))

            def angles(dialog):
                dialog.spin_first_angle.setValue(-90.0)
                dialog.spin_angle_step.setValue(45.0)

            angle = self.fit(stack, angles)
            with self.subTest(turned=turned):
                self.assertEqual(self.dialog.chk_flip_y.isChecked(), not turned)
                self.assertEqual(self.dialog.spin_fov_rotation.value(), 0.0 if turned else 25.0)
                self.assertLess(self.off_the_edges(angle.stack), 1.5)
            for display in list(self.window.stack_display_windows.values()):
                display.close()

    def test_a_stack_made_of_images_knows_how_they_lie(self) -> None:
        data = camera_images(25.0)
        for turned in (False, True):
            ids = [self.add(layer[np.newaxis], f"image{i}", FoVRot=25.0) for i, layer in enumerate(data)]
            if turned:
                for item_id in ids:
                    self.turn(item_id)
            before = {item.item_id for item in self.window.experiment.items()}
            self.window.make_stack_from_selected(ids)
            [stack] = [item for item in self.window.experiment.items() if item.item_id not in before]
            self.assertEqual(image_frame(stack.stack).mirrored, not turned)
            self.assertEqual(image_fov_rotation(stack.stack), 25.0)
            angle = self.fit(stack.item_id, lambda dialog: dialog.spin_angle_step.setValue(15.0))
            with self.subTest(turned=turned):
                self.assertEqual(self.dialog.chk_flip_y.isChecked(), not turned)
                self.assertLess(self.off_the_edges(angle.stack), 1.0)

    def test_without_fovrot_the_dialog_asks_and_remembers(self) -> None:
        first = self.add(camera_images(25.0), "first")
        angle = self.fit(first, lambda dialog: dialog.spin_fov_rotation.setValue(25.0))
        self.assertLess(self.off_the_edges(angle.stack), 1.0)
        # The next stack without one starts with it; one with its own does not
        # change it.
        self.fit(self.add(camera_images(-13.0), "known", FoVRot=-13.0))
        angle = self.fit(self.add(camera_images(25.0), "second"))
        self.assertEqual(self.dialog.spin_fov_rotation.value(), 25.0)
        self.assertEqual(self.dialog.label_lab.text(), "Not in the metadata: the last one you gave.")
        self.assertLess(self.off_the_edges(angle.stack), 1.0)

    def test_the_smallest_signal_is_a_choice(self) -> None:
        stack_id = self.add(camera_images(25.0, sign=-1.0), "dark", FoVRot=25.0)
        for choose, off in ((lambda dialog: dialog.radio_smallest.click(), 0.0), (None, 90.0)):
            angle = self.fit(stack_id, choose)
            self.assertLess(abs(self.off_the_edges(angle.stack) - off), 1.0)
            record = angle.stack.data_array.attrs[HISTORY][-1]
            self.assertEqual(record["signal_at_angle"], "largest" if off else "smallest")
            self.assertEqual(angle.stack.data_array.attrs["quantity"], "XMLD angle")
            self.assertEqual(angle_period(angle.stack), 180.0)

    def test_the_chunk_shown_of_4d_data(self) -> None:
        data = np.stack([camera_images(25.0), camera_images(25.0)[::-1]])
        array = xr.DataArray(
            data, dims=("t", "z", "y", "x"),
            coords={"t": [0.0, 1.0], "z": xr.DataArray(LIGHT, dims=("z",), attrs={"units": "deg"}),
                    "y": np.arange(128.0), "x": np.arange(128.0)},
            attrs={"FoVRot": 25.0},
        )
        stack_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="run"))
        angle = self.fit(stack_id)
        self.assertEqual(angle.name, "run_lab_xmld_angle")
        self.assertEqual(self.item("run_lab").stack.data.shape[0], LIGHT.size)
        self.assertLess(self.off_the_edges(angle.stack), 1.0)
        self.assertEqual(self.window.experiment.get(stack_id).full_stack.data.shape, data.shape)

    # ------------------------------------------------- the run and its result
    def test_abort_leaves_nothing_behind(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        before = self.names()
        release, turning = threading.Event(), threading.Event()
        apply = LabTurn.apply

        def slow(turn, stack):
            turning.set()
            release.wait(20.0)
            return apply(turn, stack)

        with patch.object(LabTurn, "apply", slow):
            self.start_fit(stack_id)
            self.assertTrue(turning.wait(20.0))
            self.app.processEvents()
            self.assertTrue(self.window._xmld_fit_progress.isVisible())  # with its Abort
            self.assertIn("Turning the stack to the lab", self.window._xmld_fit_progress.labelText())
            self.window.abort_xmld_fit()
            release.set()
            self.wait()
        self.assertEqual(self.names(), before)
        self.assertIn("aborted", self.window.statusBar().currentMessage())
        # Aborted while fitting, too: it stops at once, not after all pixels.
        self.start_fit(stack_id, lambda dialog: dialog.edit_fit_function.setText("K0 + K1*cos(x - K2)^4"))
        self.wait(until=lambda: "Fitting" in self.window._xmld_fit_progress.labelText())
        self.assertIsNotNone(self.window._xmld_fit_thread)
        self.window.abort_xmld_fit()
        started = time.monotonic()
        self.wait()
        self.assertLess(time.monotonic() - started, 10.0)
        self.assertEqual(self.names(), before)

    def test_too_few_layers_for_the_function(self) -> None:
        # Every pixel was "without a signal", and the maps came out empty.
        stack_id = self.add(camera_images(0.0)[:4], "four", FoVRot=0.0)
        before = self.names()
        self.start_fit(stack_id, lambda dialog: dialog.edit_fit_function.setText("K0 + K1*cos(2*(x - K2)) + K3*x + K4*x^2"))
        self.wait()
        self.assertIn("has 5 parameters and needs as many layers at least: four has 4.", self.boxes.pop())
        self.assertEqual(self.names(), before)
        # A pixel with fewer values says so.
        data = camera_images(0.0)[:6]
        data[2:, 60, 60] = np.nan
        self.fit(self.add(data, "six", FoVRot=0.0))
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[self.item("six_lab").item_id]):
            self.window.inspect_saved_xmld_fit()
        [fit_window] = self.window.xmld_fit_windows
        fit_window.show_pixel(127 - 60, 60)
        self.assertIn("nothing to fit here (2 values, 3 needed)", fit_window.line.text())

    def test_a_fit_without_a_turn_claims_no_lab_against_the_history(self) -> None:
        def as_it_is(dialog):
            dialog.spin_fov_rotation.setValue(0.0)
            dialog.chk_flip_y.setChecked(False)

        # The history says these are the camera's images: the maps lie as they
        # do, and it is not known how. One that says nothing is believed.
        for name, attrs, frame in (("camera", {"FoVRot": 25.0}, None), ("of another program", {}, Frame("lab"))):
            angle = self.fit(self.add(camera_images(25.0), name, **attrs), as_it_is)
            self.assertEqual(angle.name, f"{name}_xmld_angle")
            self.assertEqual(image_frame(angle.stack), frame)
            # The maps of one fit lie alike, until one of them is turned.
            amplitude = self.item(f"{name}_xmld_amplitude").stack
            self.assertTrue(maps_lie_alike(angle.stack, amplitude))
            history = amplitude.data_array.attrs[HISTORY]
            turned = ImageStack.from_xarray(
                amplitude.data_array.assign_attrs({HISTORY: [*history, by_hand(180.0)]}), name="turned"
            )
            self.assertIs(maps_lie_alike(angle.stack, turned), False)
            display = self.show(angle.item_id)
            self.assertNotIn("⚠", self.arrows(display).lbl_status.toolTip())
            display.close()

    def test_the_fitted_stack_turned_since_is_said(self) -> None:
        # FoVRot 0: turned back, the stack keeps the size of its maps.
        stack_id = self.add(camera_images(0.0), "domains", FoVRot=0.0)
        self.turn(stack_id)
        self.fit(stack_id)
        display = self.show(stack_id)
        note = "⚠ The angle map lies turned against this image."
        self.assertNotIn(note, self.arrows(display).lbl_status.toolTip())
        display.close()
        self.turn(stack_id)  # its undo
        self.assertIn(note, self.arrows(self.show(stack_id)).lbl_status.toolTip())

    def test_the_fit_says_what_it_left_out(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        with patch.object(self.window, "notify") as notify:
            angle = self.fit(stack_id)
        dead = int(np.count_nonzero(~np.isfinite(angle.stack.data[0])))
        self.assertGreater(dead, 4000)
        self.assertEqual(
            notify.call_args.args[0],
            f"XMLD fit finished for domains_lab ({dead} pixels with nothing to fit left out). "
            "Use Inspect XMLD fit to explore it.",
        )
        record = angle.stack.data_array.attrs[HISTORY][-1]
        self.assertEqual((record["left_out_pixel_count"], record["fit_error_count"]), (dead, 0))
        for suffix in ("offset", "amplitude", "angle", "chisq", "success"):
            with self.subTest(map=suffix):
                values = self.item(f"domains_lab_xmld_{suffix}").stack.data[0]
                self.assertEqual(np.count_nonzero(~np.isfinite(values)), dead)
        success = self.item("domains_lab_xmld_success").stack.data[0]
        np.testing.assert_array_equal(np.unique(success[np.isfinite(success)]), [1.0])

    def test_inspect_from_the_stack_before_and_after_the_turn(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        angle = self.fit(stack_id)
        self.fit(self.add(camera_images(-13.0), "another", FoVRot=-13.0))
        lab = self.item("domains_lab")
        for item_id, shown_on in ((stack_id, angle.item_id), (lab.item_id, lab.item_id), (angle.item_id, angle.item_id)):
            self.show(item_id)
            with (
                patch.object(self.window.workspace, "selected_item_ids", return_value=[item_id]),
                patch("pyathina.app_xmld.QInputDialog.getItem", side_effect=AssertionError("asked")),
            ):
                self.window.inspect_saved_xmld_fit()
            [fit_window] = self.window.xmld_fit_windows
            # Never on the camera's image: its pixels are not the map's.
            self.assertEqual(fit_window.display.item_id, shown_on)
            self.assertEqual(fit_window.result.error_count, 0)
            middle = angle.stack.shape2d[0] // 2
            fit_window.show_pixel(middle - 36, middle)
            fit = fit_window.pixel_fit()
            np.testing.assert_array_equal(fit["signal"], lab.stack.data[:, middle - 36, middle])
            self.assertAlmostEqual(
                np.rad2deg(fit["coefficients"]["K2"]), angle.stack.data[0, middle - 36, middle], places=9
            )
            # A corner the turn left empty: no fit there, and none that failed.
            fit_window.show_pixel(0, 0)
            self.assertIn("nothing to fit here", fit_window.line.text())
            self.assertNotIn("nan", fit_window.line.text())
            fit_window.close()
            self.app.processEvents()

    def test_inspect_with_a_copy_of_the_map_in_front(self) -> None:
        # CJ12: on a copy turned since, cursor A read −75° and the fit window
        # showed another pixel, of 60°: it is found by its x and y.
        light = np.arange(-90.0, 91.0, 30.0)
        rows, columns = np.mgrid[0:16, 0:24]
        angles = np.where(columns < 12, np.where(rows < 8, 20.0, 60.0), np.where(rows < 8, -40.0, -75.0))
        data = 10.0 + 2.0 * np.cos(2.0 * np.deg2rad(light[:, None, None] - angles))
        for name, attrs in (("with", {"FoVRot": 25.0}), ("without", {})):
            with self.subTest(FoVRot=name):
                stack = ImageStack(data, name=name).with_linear_axis_ranges(z_range=(-90.0, 90.0), axis_units={"z": "deg"})
                stack.data_array.attrs.update(attrs)
                angle = self.fit(self.window.add_stack_to_experiment(stack))
                self.show(angle.item_id)
                part = self.window._partition_region(angle.item_id, QRectF(4.0, 2.0, 13.0, 11.0))
                self.show(angle.item_id)
                before = self.names()
                self.window._save_rotated_copy(angle.item_id, 90.0, False)
                [turned] = self.names() - before
                for copy_id, shown_on in ((part.item_id, part.item_id), (self.item(turned).item_id, angle.item_id)):
                    self.show(copy_id)
                    with patch.object(self.window.workspace, "selected_item_ids", return_value=[copy_id]):
                        self.window.inspect_saved_xmld_fit()
                    [fit_window] = self.window.xmld_fit_windows
                    self.assertEqual(fit_window.display.item_id, shown_on)
                    cursor = fit_window.display._info_cursor
                    for x, y in ((6.0, 4.0), (15.0, 4.0), (6.0, 11.0), (15.0, 11.0)):
                        cursor.move_to(x, y)
                        self.app.processEvents()
                        fitted = np.degrees(fit_window.pixel_fit()["coefficients"]["K2"])
                        self.assertAlmostEqual(apart(fitted, cursor.values()["value"]), 0.0, places=6)
                    fit_window.close()
                    self.app.processEvents()

    def test_save_on_a_pixel_without_values(self) -> None:
        from pyathina.browser_items import _metadata_dict
        from pyathina.dataset_scaling import axes_now

        data = camera_images(25.0)
        data[:, 60, 60] = 1.0  # values, and nothing to fit
        stack_id = self.add(data, "domains", FoVRot=0.0)
        self.fit(stack_id, lambda dialog: dialog.spin_fov_rotation.setValue(25.0))
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[self.item("domains_lab").item_id]):
            self.window.inspect_saved_xmld_fit()
        [fit_window] = self.window.xmld_fit_windows
        before = self.names()
        fit_window.show_pixel(0, 0)  # an empty corner
        fit_window.btn_save.click()
        self.assertEqual(self.names(), before)
        self.assertIn("Nothing to save", self.window.statusBar().currentMessage())
        middle = self.item("domains_lab").stack.shape2d[0] // 2
        fit_window.show_pixel(middle, middle)
        fit_window.btn_save.click()
        self.assertEqual(len(self.names() - before), 2)
        self.assertEqual(self.boxes, [])
        # A dataset without points can still come from the console.
        self.window._console_window().console.run_igor_line("Make/N=0 nothing")
        empty = self.item("nothing")
        self.assertEqual(_metadata_dict(empty)["coordinates"][empty.profile.dims[0]]["size"], 0)
        self.assertEqual(axes_now(empty)["x"].size, 0)

    def test_arrows_on_the_other_maps_take_the_angles_of_their_own_fit(self) -> None:
        # An experiment holds maps of earlier fits too, and backups.
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        old = self.fit(stack_id, lambda dialog: dialog.edit_fit_function.setText(SINE))
        new = self.fit(stack_id)
        # One turned stack for both: the same values.
        self.assertEqual({name for name in self.names() if "xmld" not in name}, {"domains", "domains_lab"})
        amplitudes = ("domains_lab_xmld_amplitude", "domains_lab_xmld_amplitude_0")
        for name, angles, weight in (
            (amplitudes[0], old, amplitudes[0]), (amplitudes[1], new, amplitudes[1]), ("domains_lab", new, amplitudes[1]),
        ):
            display = self.show(self.item(name).item_id)
            self.window.open_arrow_map_dialog()
            settings = self.window._arrow_map_dialog_for(display).settings()
            with self.subTest(name=name):
                self.assertEqual(settings.angle_item_id, angles.item_id)
                self.assertEqual(self.window.experiment.get(settings.weight_item_id).name, weight)
            display.close()

    def test_arrows_do_not_take_a_copy_with_other_values(self) -> None:
        # A copy of the angle map put through Threshold (0 and 1) was taken
        # for the fit's map, as the last one that has the fit in its history.
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        self.fit(stack_id, lambda dialog: dialog.radio_smallest.click())
        angle = self.fit(stack_id)
        for name, operation, change in (
            ("same", None, lambda values: values), ("ones", "threshold_image", lambda values: (values > 0.0) * 1.0),
            ("half", "rotate_image", lambda values: values[:, ::-1, ::-1]),
        ):
            copy = angle.stack.copy(deep=True)
            copy.data_array.values[:] = change(angle.stack.data)
            if operation:
                self.window._record_image_operation(copy, angle, operation, angle_degrees_counterclockwise=180.0)
            copy.name = name
            self.window.add_stack_to_experiment(copy)
        self.window._console_window().console.run_igor_line(f"Duplicate {angle.name}, negative; negative = -negative")
        known = {name: fit_record(self.item(name).stack) is not None for name in ("same", "ones", "half", "negative")}
        self.assertEqual(known, {"same": True, "ones": False, "half": True, "negative": False})
        for name in ("domains_lab", "domains_lab_xmld_amplitude_0"):
            display = self.show(self.item(name).item_id)
            self.window.open_arrow_map_dialog()
            self.assertEqual(self.window._arrow_map_dialog_for(display).settings().angle_item_id, angle.item_id)
            display.close()

    def test_arrows_turn_with_their_map(self) -> None:
        # A map of 1.33 on the camera's image, with its mirrored wheel and the
        # arrows matched to it: turned to the lab, the arrows stayed behind.
        fit = {
            "operation": "xmld_map_fit", "fit_id": "old", "output_quantity": "XMLD phase", "fit_function": LARGEST,
            "constraints": DEFAULT_XMLD_CONSTRAINTS, "source": {"snapshot_attrs": {"FoVRot": 25.0}},
        }
        values = np.rad2deg(fit_xmld_map(camera_images(25.0), np.deg2rad(LIGHT)).coefficients[2])[np.newaxis]
        wheel = {
            "kind": "colorwheel", "pin": "window", "points": [[0.97, 0.035]], "anchor": [1.0, 0.0],
            "first": -90.0, "last": 90.0, "frame": "camera", "fov_rotation": 25.0,
        }
        # By the light's angle of a fit's map, or by the wheel alone.
        for name, attrs in (("fitted", {HISTORY: [fit]}), ("of another program", {"FoVRot": 25.0})):
            map_id = self.add(values, name, units="deg", **attrs)
            display = self.show(map_id)
            display.viewer.drawing_layer.add_record(wheel)
            dialog = self.arrows(display)
            self.assertEqual((dialog.settings().anticlockwise, dialog.settings().offset), (False, 25.0))
            for anticlockwise, offset in ((True, 0.0), (False, 25.0)):  # to the lab, and back (undo)
                self.assertEqual(self.turn_answering(map_id, QMessageBox.StandardButton.Cancel), [])
                with self.subTest(name=name, anticlockwise=anticlockwise):
                    settings = display.arrow_map_settings
                    self.assertEqual((settings["anticlockwise"], settings["offset"]), (anticlockwise, offset))
                    if anticlockwise:
                        self.assertLess(self.arrows_off_the_edges(display), 0.5)
            # The user's own wheel moves no arrows.
            display.viewer.drawing_layer.replace_records([{**wheel, "fov_rotation": 60.0}])
            self.window._refresh_arrow_map(display)
            self.assertEqual(display.arrow_map_settings["offset"], 25.0)
            display.close()

    def test_arrows_of_a_phase_map_go_over_to_the_new_angle_map(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        phase = self.fit(stack_id, lambda dialog: dialog.edit_fit_function.setText(SINE))
        display = self.show(phase.item_id)
        dialog = self.arrows(display)
        # As the manual of 1.33 said for such a map.
        dialog.changed.emit(replace(dialog.settings(), anticlockwise=False, offset=45.0))
        self.assertLess(self.arrows_off_the_edges(display), 0.5)
        angle = self.fit(stack_id)
        dialog.changed.emit(replace(dialog.settings(), angle_item_id=angle.item_id))
        self.assertEqual((dialog.settings().anticlockwise, dialog.settings().offset), (True, 0.0))
        self.assertLess(self.arrows_off_the_edges(display), 0.5)
        # Offset and sense are the user's; off the light's angle, it is said.
        for settings, said in (({"offset": 20.0}, True), ({"anticlockwise": False}, True), ({"offset": 90.0}, False)):
            dialog.changed.emit(replace(dialog.settings(), **{"anticlockwise": True, "offset": 0.0, **settings}))
            status = dialog.lbl_status.toolTip()
            self.assertEqual("Not along the light's angle: for that, Offset 0 and Anticlockwise." in status, said)
            self.assertNotIn("⚠", status)

    def test_a_stack_turned_by_hand_first(self) -> None:
        # Rotate image…, then Rotate by FoVRot: in the lab, and fitted so
        # (it was turned out of it again, unsaid).
        for first in (((10.0, False), (-10.0, False)), ((5.0, False),), ((90.0, False),), ((0.0, True),)):
            stack_id = self.add(camera_images(25.0), f"by hand {len(self.names())}", FoVRot=25.0)
            for angle, flip_y in first:
                self.rotate_by_hand(stack_id, angle, flip_y)
            for then_by_fovrot in (False, True):
                if then_by_fovrot:
                    self.turn_answering(stack_id, QMessageBox.StandardButton.Yes)
                with self.subTest(first=first, then_by_fovrot=then_by_fovrot):
                    self.assertLess(self.off_the_edges(self.fit(stack_id).stack), 1.5)
            for display in list(self.window.stack_display_windows.values()):
                display.close()

    def test_arrows_on_the_camera_images_do_not_take_the_labs_map(self) -> None:
        # FoVRot 0: the turned stack has the size of the camera's.
        stack_id = self.add(camera_images(0.0), "domains", FoVRot=0.0)
        self.fit(stack_id)
        display = self.show(stack_id)
        dialog = self.arrows(display)
        self.assertIn("⚠ The angle map lies turned against this image.", dialog.lbl_status.toolTip())
        display.close()
        self.assertNotIn("⚠", self.arrows(self.show(self.item("domains_lab").item_id)).lbl_status.toolTip())
        # With an angle map that lies as the image does, that one.
        own = self.add(np.zeros((1, 128, 128)), "gradient", FoVRot=0.0, units="deg")
        display = self.show(stack_id)
        dialog = self.arrows(display)
        self.assertEqual(dialog.settings().angle_item_id, own)
        self.assertNotIn("⚠", dialog.lbl_status.toolTip())

    def test_names_that_speak_of_angles(self) -> None:
        # The amplitude of an "angle_scan" was drawn as angles.
        stack_id = self.add(camera_images(25.0), "angle_scan", FoVRot=25.0)
        angle = self.fit(stack_id)
        for name in ("angle_scan_lab_xmld_amplitude", "angle_scan_lab_xmld_success", "angle_scan_lab", angle.name):
            display = self.show(self.item(name).item_id)
            self.window.open_arrow_map_dialog()
            with self.subTest(name=name):
                settings = self.window._arrow_map_dialog_for(display).settings()
                self.assertEqual(settings.angle_item_id, angle.item_id)
            display.close()
        counts = self.add(np.full((1, 128, 128), 4000.0), "angle 3")
        self.assertEqual(self.window._angle_evidence(self.window.experiment.get(counts)), 0)
        named = self.add(np.full((1, 128, 128), 40.0), "angle 4")
        self.assertEqual(self.window._angle_evidence(self.window.experiment.get(named)), 1)

    def test_a_wheel_of_the_cameras_image_is_not_taken_to_the_lab(self) -> None:
        wheel = {
            "kind": "colorwheel", "pin": "window", "points": [[0.97, 0.035]], "anchor": [1.0, 0.0],
            "first": -90.0, "last": 90.0, "frame": "camera", "fov_rotation": 25.0,
        }
        bar = {"kind": "scalebar", "pin": "window", "points": [[0.5, 0.5]], "anchor": [1.0, 1.0], "length": 10.0}
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0, pyathina_drawing=[wheel, bar])
        self.fit(stack_id)
        lab = self.item("domains_lab")
        self.assertEqual([record["kind"] for record in lab.stack.data_array.attrs["pyathina_drawing"]], ["scalebar"])
        self.assertEqual(len(self.window.experiment.get(stack_id).stack.data_array.attrs["pyathina_drawing"]), 2)
        dialog = self.arrows(self.show(lab.item_id))
        self.assertEqual((dialog.settings().anticlockwise, dialog.settings().offset), (True, 0.0))

    def test_too_few_light_angles_are_refused(self) -> None:
        stack_id = self.add(camera_images(25.0)[[0, 6, 12]], "domains", FoVRot=25.0)
        before = self.names()

        def angles(dialog):
            dialog.spin_first_angle.setValue(-90.0)
            dialog.spin_angle_step.setValue(90.0)

        self.start_fit(stack_id, angles)
        self.assertIsNone(self.window._xmld_fit_thread)
        self.assertIn("at least three different light angles", self.boxes[-1])
        self.assertEqual(self.names(), before)

    def test_a_turned_stack_is_kept_once_while_it_is_the_same(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        self.fit(stack_id)
        self.fit(stack_id, lambda dialog: dialog.radio_smallest.click())
        self.assertNotIn("domains_lab_0", self.names())
        # Another turn, another stack; so when either was changed since.
        self.fit(stack_id, lambda dialog: dialog.spin_fov_rotation.setValue(24.0))
        self.assertIn("domains_lab_0", self.names())
        self.window.experiment.get(stack_id).stack.data_array.values[0, 60, 60] += 1.0
        self.fit(stack_id)
        self.assertIn("domains_lab_1", self.names())
        self.item("domains_lab_1").stack.data_array.values[0, 90, 90] += 1.0
        self.fit(stack_id)
        self.assertIn("domains_lab_2", self.names())
        # The same numbers, but nanometres now: not the stack in pixels.
        self.window.experiment.get(stack_id).stack.data_array.coords["x"].attrs["units"] = "nm"
        self.fit(stack_id)
        self.assertEqual(self.item("domains_lab_3").stack.axis_units("x"), "nm")

    def test_a_phase_map_warns_in_the_arrows_and_the_wheel(self) -> None:
        stack_id = self.add(camera_images(25.0), "domains", FoVRot=25.0)
        phase = self.fit(stack_id, lambda dialog: dialog.edit_fit_function.setText(SINE))
        self.assertEqual(phase.name, "domains_lab_xmld_phase")
        self.assertEqual(phase.stack.data_array.attrs["quantity"], "XMLD phase")
        self.assertNotIn("signal_at_angle", phase.stack.data_array.attrs[HISTORY][-1])
        display = self.show(phase.item_id)
        self.assertIn("Fit the stack again", self.wheel_dialog(display)["note"])
        dialog = self.arrows(display)
        self.assertGreater(self.arrows_off_the_edges(display), 10.0)
        self.assertIn("⚠ This is a fit's phase, not the light's angle. Fit the stack again.", dialog.lbl_status.toolTip())
        self.assertEqual(dialog.status_link, "")
        # Set as the manual of 1.33 said for such a map, they are right.
        dialog.set_settings(replace(dialog.settings(), anticlockwise=False, offset=45.0))
        self.window._apply_arrow_map(display, dialog.settings())
        self.assertLess(self.arrows_off_the_edges(display), 0.5)
        self.assertNotIn("⚠", dialog.lbl_status.toolTip())

    def test_no_claim_on_a_formula_that_does_not_say_what_k2_is(self) -> None:
        stack_id = self.add(camera_images(25.0)[:, 56:72, 56:72], "domains", FoVRot=25.0)
        fourth = self.fit(stack_id, lambda dialog: dialog.edit_fit_function.setText("K0 + K1*cos(x - K2)^4"))
        self.assertEqual(fourth.name, "domains_lab_xmld_phase")
        display = self.show(fourth.item_id)
        self.assertEqual(self.wheel_dialog(display)["note"], "")
        self.window.open_arrow_map_dialog()
        self.assertNotIn("⚠", self.window._arrow_map_dialog_for(display).lbl_status.toolTip())

    def test_an_angle_map_on_the_cameras_image(self) -> None:
        # A cosine typed in athina 1.33, fitted on the camera's images.
        data = camera_images(25.0)
        result = fit_xmld_map(data, np.deg2rad(LIGHT))
        fit = {
            "operation": "xmld_map_fit", "fit_id": "old", "output_quantity": "XMLD phase", "fit_function": LARGEST,
            "constraints": DEFAULT_XMLD_CONSTRAINTS, "source": {"snapshot_attrs": {"FoVRot": 25.0}},
        }
        map_id = self.add(np.rad2deg(result.coefficients[2])[np.newaxis], "old_xmld_phase", units="deg", **{HISTORY: [fit]})
        display = self.show(map_id)
        self.assertIn("This map is not in the lab", self.wheel_dialog(display)["note"])
        display.viewer.drawing_layer.set_records([])
        self.assertIn("⚠ This map is not in the lab", self.arrows(display).lbl_status.toolTip())
        display.close()
        # With the mirrored wheel of 1.25 to 1.33, which shows it right.
        display = self.show(map_id)
        display.viewer.drawing_layer.add_record({
            "kind": "colorwheel", "pin": "window", "points": [[0.97, 0.035]], "anchor": [1.0, 0.0],
            "first": -90.0, "last": 90.0, "frame": "camera", "fov_rotation": 25.0,
        })
        self.app.processEvents()
        # Turned to the lab, unasked, it is right.
        self.assertEqual(self.turn_answering(map_id, QMessageBox.StandardButton.Cancel), [])
        display = self.window.stack_display_windows[map_id]
        self.assertEqual(display.viewer.drawing_layer.color_wheel_turn(), (0.0, False))
        display.close()
        self.assertLess(self.off_the_edges(self.window.experiment.get(map_id).stack), 1.0)
        display = self.show(map_id)
        dialog = self.arrows(display)
        self.assertNotIn("⚠", dialog.lbl_status.toolTip())
        self.assertLess(self.arrows_off_the_edges(display), 0.5)

    def test_the_maps_are_still_known_after_saving(self) -> None:
        self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "angles.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        angle = self.item("domains_lab_xmld_angle")
        self.assertEqual(k2_meaning(angle.stack), "angle")
        self.assertTrue(lab_start(self.item("domains_lab").stack).done)
        self.assertEqual(lab_start(self.item("domains").stack).turn, LabTurn(25.0, flip_y=True))
        self.assertEqual(image_frame(angle.stack), Frame("lab"))
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[self.item("domains").item_id]):
            self.window.inspect_saved_xmld_fit()
        self.assertEqual(len(self.window.xmld_fit_windows), 1)

    # -------------------------------------------------------------- the dialog
    def dialog_for(self, stack) -> XMLDFitDialog:
        dialog = XMLDFitDialog(stack)
        self.addCleanup(dialog.close)
        return dialog

    def test_the_dialog_asks_for_fovrot_and_the_flips(self) -> None:
        dialog = self.dialog_for(stack_of(camera_images(25.0), "domains", FoVRot=25.0))
        self.assertEqual([check.text() for check in (dialog.chk_flip_y, dialog.chk_flip_x)], ["Flip y-axis", "Flip x-axis"])
        self.assertEqual(dialog.settings()["lab_turn"], LabTurn(25.0, flip_y=True))
        self.assertEqual(dialog.label_lab.text(), "FoVRot from the metadata.")
        dialog.chk_flip_y.setChecked(False)
        dialog.spin_fov_rotation.setValue(0.0)
        self.assertFalse(dialog.settings()["lab_turn"].needed)
        self.assertEqual(dialog.label_lab.text(), "Not turned: right for a stack in the lab already.")
        # Another number than the one offered is the user's, not the metadata's.
        dialog.chk_flip_y.setChecked(True)
        for value, note in ((10.0, "As you set it: turned so before the fit."), (25.0, "FoVRot from the metadata.")):
            dialog.spin_fov_rotation.setValue(value)
            self.assertEqual(dialog.label_lab.text(), note)
        dialog = self.dialog_for(stack_of(camera_images(25.0), "xmcd3d"))
        self.assertEqual(dialog.label_lab.text(), "Not in the metadata: give that of the images.")
        dialog.spin_fov_rotation.setValue(25.0)
        self.assertEqual(dialog.label_lab.text(), "As you set it: turned so before the fit.")
        # What was rotated by hand is in the number already: not to be added.
        rotated = stack_of(camera_images(25.0), "rotated", **{HISTORY: [by_hand(5.0)]})
        with patch.object(XMLDFitDialog, "last_fov_rotation", 25.0):
            dialog = self.dialog_for(rotated)
            self.assertEqual(dialog.spin_fov_rotation.value(), 30.0)
            self.assertEqual(dialog.label_lab.text(), "The last FoVRot you gave, plus the 5° it was rotated.")
            dialog.accept()
            self.assertEqual(XMLDFitDialog.last_fov_rotation, 25.0)
        # Nothing known, and corners another program may have left.
        data = camera_images(25.0)
        data[:, (0, 0, -1, -1), (0, -1, 0, -1)] = np.nan
        dialog = self.dialog_for(stack_of(data, "xmcd3d"))
        self.assertEqual(dialog.settings()["lab_turn"], LabTurn(0.0, flip_y=True))
        self.assertEqual(dialog.label_lab.text(), "Not in the metadata. Empty corners: turned already?")
        # A program that turned the images can have kept their FoVRot.
        dialog = self.dialog_for(stack_of(data, "turned elsewhere", FoVRot=25.0))
        self.assertEqual(dialog.settings()["lab_turn"], LabTurn(25.0, flip_y=True))
        self.assertEqual(dialog.label_lab.text(), "From the metadata. Empty corners: turned already?")
        # Turned twice in athina, the corners are no surprise.
        twice = [dict(LabTurnTests.TURN, metadata_rotation_degrees=25.0)] * 2
        dialog = self.dialog_for(stack_of(data, "there and back", FoVRot=25.0, **{HISTORY: twice}))
        self.assertEqual(dialog.label_lab.text(), "FoVRot from the metadata.")
        # Turned already: turning it again is a warning.
        turned, _angle = rotate_image_from_metadata(stack_of(camera_images(25.0), "domains", FoVRot=25.0))
        turned.data_array.attrs[HISTORY] = [{"operation": "rotate_image_from_metadata"}]
        dialog = self.dialog_for(turned)
        self.assertEqual(dialog.settings()["lab_turn"], LabTurn())
        self.assertEqual(dialog.label_lab.text(), "Turned already: fitted as it is.")
        dialog.chk_flip_y.setChecked(True)
        self.assertEqual(dialog.label_lab.text(), "Turned already: turning it again leaves the lab.")

    def test_the_choice_of_signal_is_what_is_fitted(self) -> None:
        # With K1 <= 0 the formulas change places; a click on the choice wrote
        # the one that was there already, and nothing else.
        dialog = self.dialog_for(stack_of(camera_images(0.0), "domains"))
        radios = {"largest": dialog.radio_largest, "smallest": dialog.radio_smallest}
        rng = np.random.default_rng(8)
        constraints = ("K1 >= 0", "K1 <= 0", "K1 >= 0\nK2 > -pi/2\nK2 <= pi/2", "K2 <= pi/2", "")
        for _step in range(80):
            if rng.random() < 0.5:
                dialog.edit_constraints.setPlainText(str(rng.choice(constraints)))
            clicked = str(rng.choice(["largest", "smallest"]))
            radios[clicked].click()
            text = dialog.edit_constraints.toPlainText()
            signal = signal_at_k2(dialog.edit_fit_function.text(), text)
            with self.subTest(clicked=clicked, constraints=text):
                self.assertEqual(signal, clicked if "K1" in text else "")  # K1 of either sign: no one angle
                self.assertEqual({name for name, radio in radios.items() if radio.isChecked()}, {signal} - {""})
                self.assertEqual(f"signal is {clicked}" in dialog.label_k2.text(), bool(signal))

    def test_the_dialog_starts_with_the_largest_signal(self) -> None:
        dialog = self.dialog_for(stack_of(camera_images(0.0), "domains"))
        radios = (dialog.radio_largest, dialog.radio_smallest)
        self.assertEqual([radio.text() for radio in radios], ["Largest signal", "Smallest signal"])
        self.assertEqual([radio.isChecked() for radio in radios], [True, False])
        self.assertEqual(dialog.settings()["fit_function"], LARGEST)
        self.assertEqual(dialog.settings()["constraints"], DEFAULT_XMLD_CONSTRAINTS)
        dialog.radio_smallest.click()
        self.assertEqual([radio.isChecked() for radio in radios], [False, True])
        self.assertEqual(dialog.settings()["fit_function"], SMALLEST)
        self.assertIn("smallest", dialog.label_k2.text())
        # A formula typed shows the choice it is, or none.
        dialog.edit_fit_function.setText("K0 + K1*cos(x - K2)^2")
        self.assertEqual([radio.isChecked() for radio in radios], [True, False])
        dialog.edit_fit_function.setText(SINE)
        self.assertEqual([radio.isChecked() for radio in radios], [False, False])
        self.assertIn("largest at 45° − K2", dialog.label_k2.text())
        dialog.edit_fit_function.setText("K0 + K1*")  # half typed
        self.assertEqual([radio.isChecked() for radio in radios], [False, False])
        dialog.radio_largest.click()
        self.assertEqual(dialog.settings()["fit_function"], LARGEST)
        self.assertEqual([radio.isChecked() for radio in radios], [True, False])
        dialog.edit_constraints.setPlainText("K2 > -pi/2\nK2 <= pi/2")
        self.assertEqual([radio.isChecked() for radio in radios], [False, False])
        self.assertIn("Keep K1 >= 0", dialog.label_k2.text())



class UnturnedImageTests(_FitWindow):
    """FoVRot turns the color wheel and the arrows in place of the image (the
    user, 2026-12-14: "we do not need to rotate the image, just rotate the
    colorwheel to the right orientation", as "A choice"). What the flipped
    picture shows is worked out here from the sample alone."""

    @staticmethod
    def wheel(dialog) -> None:
        dialog.radio_turn_wheel.click()

    @staticmethod
    def on_the_picture(shape, fov_rotation):
        """On the camera's image flipped back, not turned: (on the ring, the
        direction of its edge in the lab, the same as the picture shows it)."""
        x, up = seen(*shape)
        t = np.deg2rad(fov_rotation)  # the turn that is left to the lab
        ring, edge, _disc = sample(x * np.cos(t) - up * np.sin(t), x * np.sin(t) + up * np.cos(t))
        return ring, edge, edge - fov_rotation

    def arrows_off_the_picture(self, display, fov_rotation) -> float:
        settings = self.window._arrow_map_dialog_for(display).settings()
        blocks = self.window._arrow_map_field(display, settings)
        arrows = self.window._arrow_map_arrows(display, settings, blocks)
        rows, columns = np.nonzero(np.isfinite(blocks.uniformity) & (blocks.uniformity >= 0.8))
        ring, _edge, shown = (
            part[rows * 6 + 3, columns * 6 + 3] for part in self.on_the_picture(display.stack.shape2d, fov_rotation)
        )
        self.assertGreater(np.count_nonzero(ring), 20)
        return float(np.median(apart(np.degrees(np.arctan2(-arrows.uy, arrows.ux)), shown)[ring]))

    def check(self, angle, fov_rotation, *, limit=1.0):
        """The map holds the lab's angles, and a new wheel and new arrows show
        them as they lie on the picture. The window."""
        values = angle.stack.data[0]
        ring, edge, shown = self.on_the_picture(values.shape, fov_rotation)
        self.assertLess(float(np.median(apart(values, edge)[ring])), limit)
        display = self.show(angle.item_id)
        rotation = self.wheel_dialog(display)["rotation"]
        self.assertEqual(display.viewer.drawing_layer.color_wheel_turn(), (rotation, False))
        self.assertLess(float(np.median(apart(values + rotation, shown)[ring])), limit)
        dialog = self.arrows(display)
        self.assertTrue(dialog.settings().anticlockwise)
        self.assertLess(self.arrows_off_the_picture(display, fov_rotation), 0.5)
        self.assertNotIn("⚠", dialog.lbl_status.toolTip())
        return display

    def test_block_angles_saved_from_the_arrows_know_the_image_was_not_turned(self) -> None:
        # "Save as datasets…": the block angles came without the fit's
        # history, and new arrows or a wheel on them lay 25° off.
        stack_id = self.add(camera_images(25.0), "blocks", FoVRot=25.0)
        angle = self.fit(stack_id, self.wheel)
        display = self.show(angle.item_id)
        self.assertEqual(self.arrows(display).settings().offset, -25.0)
        display.viewer.drawing_layer.add_record({"kind": "text", "pin": "image", "points": [[5.0, 5.0]], "text": "a"})
        self.window._save_arrow_map_datasets(display)
        block = self.item(f"{angle.name}_block6_angle")
        self.assertEqual(block.stack.data_array.attrs["units"], "deg")
        shown = self.show(block.item_id)
        self.assertNotIn("text", [record["kind"] for record in shown.viewer.drawing_layer.records()])
        self.window._set_active_window(shown.item_id, shown)
        self.window.open_arrow_map_dialog()
        settings = self.window._arrow_map_dialog_for(shown).settings()
        self.assertEqual((settings.offset, settings.period, settings.anticlockwise), (-25.0, 180.0, True))
        self.assertEqual(self.wheel_dialog(shown)["rotation"], -25.0)

    def test_the_wheel_and_the_arrows_turn_in_place_of_the_image(self) -> None:
        for fov_rotation, rotation in ((25.0, -25.0), (-13.2146, 13.21), (-140.0, -40.0), (90.0, 90.0)):
            with self.subTest(fov_rotation=fov_rotation):
                data = camera_images(fov_rotation)
                name = f"domains{fov_rotation:g}"
                stack_id = self.add(data, name, FoVRot=fov_rotation)
                angle = self.fit(stack_id, self.wheel)
                # Flipped, pixel for pixel, and nothing else: no empty corners.
                flipped = self.item(f"{name}_flipped")
                np.testing.assert_array_equal(flipped.stack.data, data[:, ::-1])
                self.assertEqual(angle.name, f"{name}_flipped_xmld_angle")
                self.assertTrue(np.isfinite(angle.stack.data).all())
                self.assertNotIn(f"{name}_lab", self.names())
                display = self.check(angle, fov_rotation)
                display.close()
                display = self.show(angle.item_id)  # its wheel is kept with the dataset
                self.assertEqual(display.viewer.drawing_layer.color_wheel_turn(), (rotation, False))
                display.viewer.drawing_layer.set_records([])
                self.assertEqual(
                    self.wheel_dialog(display),
                    {
                        "rotation": rotation,
                        "note": f"Set by the fit: this image was not turned by FoVRot ({round(fov_rotation, 2):g}°).".replace("-", "−"),
                    },
                )
                display.close()
                record = angle.stack.data_array.attrs[HISTORY][-1]
                self.assertEqual((record["turn_left_degrees"], record["turned_from"]["item_id"]), (fov_rotation, stack_id))
                made = flipped.stack.data_array.attrs[HISTORY][-1]
                self.assertEqual(
                    (made["operation"], made["angle_degrees_counterclockwise"], made["vertical_flip"], made["turn_left_degrees"]),
                    ("rotate_image", 0.0, True, fov_rotation),
                )
                self.assertNotIn("interpolation", made)
        self.assertEqual(self.boxes, [])

    def test_both_choices_find_the_same_angles(self) -> None:
        stack_id = self.add(camera_images(25.0, noise=0.0), "domains", FoVRot=25.0)
        unturned = self.fit(stack_id, self.wheel)
        lab = self.fit(stack_id, lambda dialog: dialog.radio_turn_image.click())
        self.assertEqual(lab.name, "domains_lab_xmld_angle")
        self.assertLess(self.off_the_edges(lab.stack), 1.0)
        # Turned by hand by what is left, the unturned map is the lab's.
        turned = rotate_stack(unturned.stack, 25.0).data[0]
        both = np.isfinite(turned) & np.isfinite(lab.stack.data[0])
        ring, _edge, _disc = sample(*seen(*turned.shape))
        self.assertLess(float(np.percentile(apart(turned, lab.stack.data[0])[ring & both], 90)), 0.5)
        # Either stack is kept once.
        self.fit(stack_id, self.wheel)
        self.fit(stack_id, lambda dialog: dialog.radio_turn_image.click())
        self.assertEqual({n for n in self.names() if "xmld" not in n}, {"domains", "domains_flipped", "domains_lab"})
        # The same flip, but nothing left to turn: another stack, in the lab.
        zero = self.fit(stack_id, lambda dialog: (self.wheel(dialog), dialog.spin_fov_rotation.setValue(0.0)))
        self.assertEqual(zero.name, "domains_lab_0_xmld_angle")
        self.assertEqual(image_frame(zero.stack), Frame("lab"))

    def test_whatever_the_images_need_beside_the_turn(self) -> None:
        def flip_x(dialog):
            dialog.chk_flip_y.setChecked(False)
            dialog.chk_flip_x.setChecked(True)
            self.wheel(dialog)

        # Mirrored the other way, and flipped already by another program, where
        # the stack is fitted as it is.
        self.check(self.fit(self.add(camera_images(25.0, flipped="x"), "x", FoVRot=25.0), flip_x), 25.0).close()

        def no_flip(dialog):
            dialog.spin_fov_rotation.setValue(25.0)
            dialog.chk_flip_y.setChecked(False)
            self.wheel(dialog)

        before = self.names()
        angle = self.fit(self.add(camera_images(25.0)[:, ::-1], "elsewhere"), no_flip)
        self.assertEqual(angle.name, "elsewhere_xmld_angle")
        self.assertFalse({"elsewhere_flipped", "elsewhere_lab"} & (self.names() - before))
        self.check(angle, 25.0).close()
        # Given by hand, where the metadata has none; the next stack starts with it.
        angle = self.fit(self.add(camera_images(-13.0), "given"), lambda dialog: (dialog.spin_fov_rotation.setValue(-13.0), self.wheel(dialog)))
        self.check(angle, -13.0).close()
        XMLDFitDialog.last_fov_rotation = None
        # Rotated by hand first: what is left of the turn.
        rotated = self.add(camera_images(25.0), "rotated", FoVRot=25.0)
        self.rotate_by_hand(rotated, 90.0)
        angle = self.fit(rotated, self.wheel)
        self.assertEqual(self.dialog.spin_fov_rotation.value(), 115.0)
        self.check(angle, 115.0).close()

    def test_a_flipped_stack_is_fitted_again(self) -> None:
        self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        flipped = self.item("domains_flipped")
        again = self.fit(flipped.item_id)  # remembers the choice
        self.assertTrue(self.dialog.radio_turn_wheel.isChecked())
        self.assertEqual((self.dialog.spin_fov_rotation.value(), self.dialog.chk_flip_y.isChecked()), (25.0, False))
        self.assertEqual(again.name, "domains_flipped_xmld_angle_0")
        self.assertEqual(len([n for n in self.names() if "xmld" not in n]), 2)
        self.check(again, 25.0).close()
        lab = self.fit(flipped.item_id, lambda dialog: dialog.radio_turn_image.click())
        self.assertEqual(lab.name, "domains_flipped_lab_xmld_angle")
        self.assertLess(self.off_the_edges(lab.stack), 1.0)
        self.assertEqual(self.wheel_dialog(self.show(lab.item_id)), {"rotation": 0.0, "note": ""})

    def test_turned_later_the_map_is_in_the_lab(self) -> None:
        angle = self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        # Rotate by FoVRot would flip it once more: it says what is left.
        [question] = self.turn_answering(angle.item_id, QMessageBox.StandardButton.Cancel)
        self.assertIn(f"{angle.name} was flipped already: only a turn by 25° is left to the lab (Image > Geometry > Rotate Image…).", question)
        self.assertIn(f"{angle.name.replace('_xmld_angle', '')} was flipped already", self.turn_answering(
            self.item("domains_flipped").item_id, QMessageBox.StandardButton.Cancel
        )[0])
        self.rotate_by_hand(angle.item_id, 10.0)  # some of it
        display = self.window.stack_display_windows[angle.item_id]
        self.assertEqual(
            self.wheel_dialog(display),
            {"rotation": -15.0, "note": "This image lies turned: 0° of the lab is at −15° on it."},
        )
        # Its wheel and its arrows turn along.
        self.assertEqual(self.arrows(display).settings().offset, -15.0)
        self.rotate_by_hand(angle.item_id, 15.0)
        display = self.window.stack_display_windows[angle.item_id]
        self.assertEqual(display.viewer.drawing_layer.color_wheel_turn(), (0.0, False))
        self.assertEqual((display.arrow_map_settings["anticlockwise"], display.arrow_map_settings["offset"]), (True, 0.0))
        stack = self.window.experiment.get(angle.item_id).stack
        self.assertEqual(image_frame(stack), Frame("lab"))
        values = stack.data[0]
        ring, edge, _disc = sample(*seen(*values.shape))
        self.assertLess(float(np.median(apart(values, edge)[ring & np.isfinite(values)])), 1.0)

    def test_a_wheel_turns_with_the_map_it_shows(self) -> None:
        # Left behind, a right wheel was wrong by the turn, without a word.
        from pyathina.color_wheel import value_directions as on_wheel, wheel_turn

        for fit, rotation in ((self.wheel, -25.0), (lambda dialog: dialog.radio_turn_image.click(), 0.0)):
            angle = self.fit(self.add(camera_images(25.0)[:, ::4, ::4], f"map{rotation:g}", FoVRot=25.0), fit)
            wheels = [
                {"kind": "colorwheel", "first": -90.0, "last": 90.0, "rotation": value}
                for value in (rotation, rotation + 90.0, rotation + 8.0)
            ]
            stack = angle.stack.copy(deep=True)
            stack.data_array.attrs["pyathina_drawing"] = wheels
            for turn, flips in ((25.0, ""), (-40.0, ""), (25.0, "y"), (10.0, "x"), (0.0, "yx")):
                turned = rotate_stack(stack, turn, flip_y="y" in flips, flip_x="x" in flips)
                drawn = turned.data_array.attrs["pyathina_drawing"]
                self.assertEqual(drawn[2], wheels[2])  # it showed something else: the user's
                for before, after in zip(wheels[:2], drawn):
                    for value in (-60.0, 0.0, 35.0):
                        direction = value + before["rotation"]
                        direction = -direction if "y" in flips else direction
                        direction = (180.0 - direction if "x" in flips else direction) + turn
                        with self.subTest(rotation=before["rotation"], turn=turn, flips=flips, value=value):
                            self.assertLess(apart(on_wheel(value, *wheel_turn(after)), direction), 1e-9)
        # On a map of other angles a wheel shows the values as they are.
        other = stack_of(np.ones((1, 8, 8)), "other", units="deg", pyathina_drawing=[wheels[0]])
        self.assertEqual(rotate_stack(other, 30.0).data_array.attrs["pyathina_drawing"], [wheels[0]])

    def test_a_mirror_without_a_turn_takes_the_wheels_along(self) -> None:
        # Rotate Axes, or an axis that runs from high to low since: the arrows
        # went along, the wheel stayed and was wrong by 34° to 56°, without a
        # word. So it was in a window that draws apart and in a saved graph,
        # after Rotate Image too.
        from pyathina.color_wheel import value_directions as on_wheel, wheel_turn

        angle = self.fit(self.add(camera_images(25.0)[:, ::4, ::4], "domains", FoVRot=25.0), self.wheel)
        up, down = (0.0, 9.0), (9.0, 0.0)
        set_scaling(self.window, angle, up, up)
        display = self.show(angle.item_id)
        wheels = [
            {"kind": "colorwheel", "pin": "window", "points": [[0.2, 0.2]], "first": -90.0, "last": 90.0, "rotation": value}
            for value in (-25.0, 65.0, -17.0)  # the angles, the other end of the signal, something else
        ]
        display.viewer.drawing_layer.replace_records(wheels)
        self.arrows(display)
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="Graph"):
            self.assertIsNotNone(self.window.save_graph(display))
        second = self.window.display_experiment_item(angle.item_id)
        self.assertFalse(second.shows_image_drawing)
        second.viewer.drawing_layer.replace_records(wheels)
        self.app.processEvents()

        def exchanged() -> None:
            self.window._set_active_window(angle.item_id, display)
            with patch.object(QInputDialog, "getItem", return_value=("YXZ  (new X=Y)", True)):
                self.window.rotate_active_axes()

        # Each with what it makes of a direction on the picture.
        steps = (
            ("axes", exchanged, lambda seen_at: -90.0 - seen_at),
            ("x from high to low", lambda: set_scaling(self.window, angle, down, up), lambda seen_at: 180.0 - seen_at),
            ("y from high to low", lambda: set_scaling(self.window, angle, down, down), lambda seen_at: -seen_at),
            ("y back", lambda: set_scaling(self.window, angle, down, up), lambda seen_at: -seen_at),
            ("a quarter turn", lambda: self.rotate_by_hand(angle.item_id, 90.0), lambda seen_at: seen_at + 90.0),
            ("a turn", lambda: self.rotate_by_hand(angle.item_id, 30.0), lambda seen_at: seen_at + 30.0),
            ("a turn and a flip", lambda: self.rotate_by_hand(angle.item_id, 10.0, True), lambda seen_at: 10.0 - seen_at),
        )
        values = (-60.0, 0.0, 35.0)
        expected = [[value + wheel["rotation"] for value in values] for wheel in wheels[:2]]
        for name, step, moved in steps:
            step()
            self.app.processEvents()
            expected = [[moved(seen_at) for seen_at in wheel] for wheel in expected]
            graph = self.window.recreate_saved_graph("Graph")
            self.app.processEvents()
            windows = {"image": display, "second window": second, "saved graph": graph}
            for where, window in windows.items():
                drawn = [record for record in window.drawing_records() if record["kind"] == "colorwheel"]
                self.assertEqual(wheel_turn(drawn[2]), (-17.0, False))  # the user's
                for wheel, right in zip(drawn, expected):
                    for value, seen_at in zip(values, right):
                        with self.subTest(step=name, where=where, first=right[0], value=value):
                            self.assertLess(float(apart(on_wheel(value, *wheel_turn(wheel)), seen_at)), 0.011)
            for where in ("image", "saved graph"):
                settings = windows[where].arrow_map_settings
                for value, seen_at in zip(values, expected[0]):
                    lies = settings["offset"] + (value if settings["anticlockwise"] else -value)
                    with self.subTest(step=name, arrows=where, value=value):
                        self.assertLess(float(apart(lies, seen_at)), 0.011)
            graph.close()
            self.app.processEvents()
        self.assertEqual(self.boxes, [])

    def test_a_wheel_or_arrows_that_show_other_directions_are_said(self) -> None:
        angle = self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        display = self.show(angle.item_id)
        dialog = self.arrows(display)
        self.assertEqual((dialog.settings().anticlockwise, dialog.settings().offset), (True, -25.0))
        said = "⚠ This image is not turned to the lab: its arrows need Offset −25° and Anticlockwise."
        for settings in ({"offset": 0.0}, {"offset": 25.0}, {"anticlockwise": False}):
            dialog.changed.emit(replace(dialog.settings(), **settings))
            self.assertIn(said, dialog.lbl_status.toolTip())
            self.assertEqual(dialog.status_link, "Set them")
            dialog.match_wheel_requested.emit()  # the link
            self.assertEqual((dialog.settings().anticlockwise, dialog.settings().offset), (True, -25.0))
            self.assertLess(self.arrows_off_the_picture(display, 25.0), 0.5)
            self.assertNotIn("⚠", dialog.lbl_status.toolTip())
        # The angle of the other end of the signal, 90° further, is the user's.
        dialog.changed.emit(replace(dialog.settings(), offset=65.0))
        self.assertNotIn("⚠", dialog.lbl_status.toolTip())
        dialog.changed.emit(replace(dialog.settings(), offset=-25.0))
        # A wheel left at 0 is not followed, and said to be wrong.
        self.wheel_dialog(display, turned_to=0.0)
        self.app.processEvents()
        self.window._refresh_arrow_map(display)
        self.assertIn(
            "⚠ The color wheel does not show them: it needs Colorwheel rotation −25°.", dialog.lbl_status.toolTip()
        )
        display.close()
        display = self.show(angle.item_id)
        self.assertEqual(display.viewer.drawing_layer.color_wheel_turn(), (0.0, False))
        self.assertEqual(self.arrows(display).settings().offset, -25.0)
        display.close()
        # On the fitted stack and the fit's other maps, which lie alike, too;
        # not on the camera's images.
        for name in ("domains_flipped", "domains_flipped_xmld_amplitude"):
            display = self.show(self.item(name).item_id)
            dialog = self.arrows(display)
            self.assertEqual((dialog.settings().anticlockwise, dialog.settings().offset), (True, -25.0))
            self.assertNotIn("⚠", dialog.lbl_status.toolTip())
            display.close()
        display = self.show(self.item("domains").item_id)
        self.assertIn("⚠ The angle map lies turned against this image.", self.arrows(display).lbl_status.toolTip())

    def test_a_map_changed_in_the_console(self) -> None:
        # Its wheel and arrows started at 0 and nothing was said, also after
        # athina's own commands and the mask of weak pixels.
        angle = self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        name, amplitude = angle.name, "domains_flipped_xmld_amplitude"
        console = self.window._console_window().console
        lost = "⚠ It is not known how its angles lie now: check a direction that you know."

        for number, (line, rotation) in enumerate((
            (f"a = Crop({name}, 6, 6, 90, 90)", -25.0),
            (f"a = Bin({name}, 2)", -25.0),
            (f"a = RotateImage({name}, 30)", 5.0),
            (f"a = {name}.copy()", -25.0),
            # A dataset of a folder is written by its path, as athina itself writes it.
            (f"a = Bin(W('root:{name}'), 2)", -25.0),
            (f'a = RotateImage(W("root:{name}"), 30)', 5.0),
            (f"a = W('root:{name}').copy()", -25.0),
            (f"a = np.where(W('root:{amplitude}') > 0.001, a, np.nan)", -25.0),
            (f"a = W('root:{name}')[:, 6:90, 6:90]", None),
            (f"a = RotateImage({name}, -30)", -55.0),
            # What is calculated in the brackets of a command, no step says.
            (f"a = Bin({name} + 90, 2)", None),
            (f"a = MakeStack([{name}, 2 * {name}])", None),
            # (An index calculates no values: the last layer as it is.)
            (f"a = Bin({name}[-1], 2)", -25.0),
            (f"a = Bin({name}[-1] + 90, 2)", None),
            (f"a[{amplitude} < 0.001] = np.nan", -25.0),
            (f"a = np.where({amplitude} > 0.001, a, np.nan)", -25.0),
            (f"a = np.where((np.abs({amplitude}) <= 0.001) | (a > 90), np.nan, a)", -25.0),
            (f"a = {name}[:, 6:90, 6:90]", None),
            ("a = np.where(a > 0, a, np.nan) + np.where(a > 0, a, np.nan)", None),
            ("a[a > 0] = a[a > 0] * 2; a[a < 0] = np.nan", None),
        )):
            with self.subTest(line=line):
                # Each on a dataset of its own: arrows and wheels that are there stay.
                own = f"a{number}"
                if name not in line:
                    console.push(f"{own} = {name}.copy()")
                console.push(re.sub(r"\ba\b", own, line))
                self.app.processEvents()
                display = self.show(self.item(own).item_id)
                asked = self.wheel_dialog(display)
                dialog = self.arrows(display)
                self.assertEqual((asked["rotation"], dialog.settings().offset), (rotation or 0.0, rotation or 0.0))
                self.assertEqual(
                    (asked["note"] == lost, lost in dialog.lbl_status.toolTip()), (rotation is None, rotation is None)
                )
                display.close()

    def test_a_weight_map_that_was_not_turned_along_is_said(self) -> None:
        # Half a turn: the same pixels, so each block took the amplitude of
        # another place, and the status gave only the number of arrows.
        said = "⚠ The angle map lies turned against its weight map."
        for name, values in (("domains", {"FoVRot": 25.0}), ("unknown", {})):
            with self.subTest(name=name):
                angle = self.fit(self.add(camera_images(25.0), name, **values))
                weight = self.item(angle.name.replace("_angle", "_amplitude"))
                display = self.show(angle.item_id)
                dialog = self.arrows(display)
                self.assertEqual(dialog.settings().weight_item_id, weight.item_id)
                self.assertNotIn(said, dialog.lbl_status.toolTip())
                for item, wrong in ((angle, True), (weight, False)):
                    self.rotate_by_hand(item.item_id, 180.0)
                    self.window._set_active_window(angle.item_id, display)
                    self.window._refresh_arrow_map(display)
                    self.assertEqual(said in self.window._arrow_map_dialog_for(display).lbl_status.toolTip(), wrong)
                display.close()

    def test_maps_that_lie_differently_in_one_stack_are_said(self) -> None:
        maps = [self.fit(self.add(camera_images(turn), name, FoVRot=turn), self.wheel) for name, turn in (("one", 25.0), ("two", -40.0))]
        self.window.make_stack_from_selected([item.item_id for item in maps])
        joined = list(self.window.experiment.items())[-1]
        self.assertEqual(joined.stack.n_images, 2)
        display = self.show(joined.item_id)
        lost = "⚠ It is not known how its angles lie now: check a direction that you know."
        self.assertEqual(self.wheel_dialog(display)["note"], lost)
        self.window._set_active_window(joined.item_id, display)
        self.assertIn(lost, self.arrows(display).lbl_status.toolTip())

    def test_a_stack_made_of_maps_in_the_console(self) -> None:
        # Of maps whose place is not known, wheel and arrows started at 0 and
        # nothing was said; of maps whose place is known, it was said to be lost.
        angle = self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        console = self.window._console_window().console
        console.push(f"part = {angle.name}[:, 6:90, 6:90]")
        console.push("lost_too = MakeStack([part, part])")
        console.push(f"known = MakeStack([{angle.name}, {angle.name}])")
        console.push(f"mixed = MakeStack([{angle.name}, domains_flipped_xmld_amplitude])")
        self.app.processEvents()
        lost = "⚠ It is not known how its angles lie now: check a direction that you know."
        for name, rotation, unknown in (("part", 0.0, True), ("lost_too", 0.0, True), ("known", -25.0, False)):
            with self.subTest(name=name):
                display = self.show(self.item(name).item_id)
                asked, dialog = self.wheel_dialog(display), self.arrows(display)
                self.assertEqual((asked["rotation"], dialog.settings().offset), (rotation, rotation))
                self.assertEqual((asked["note"] == lost, lost in dialog.lbl_status.toolTip()), (unknown, unknown))
                display.close()
        self.assertIsNone(value_directions(self.item("mixed").stack))
        self.assertEqual(lost_note(self.item("mixed").stack), "")

    def test_the_wheels_dialog_says_when_its_rotation_is_wrong(self) -> None:
        angle = self.fit(self.add(camera_images(-13.21), "domains", FoVRot=-13.21), self.wheel)
        display = self.show(angle.item_id)
        seen_notes = {}

        def run(dialog):
            rotation, note = dialog.findChild(QDoubleSpinBox, "wheel_rotation"), dialog.findChild(QLabel, "wheel_note")
            seen_notes["start"] = (rotation.value(), note.text())
            width = dialog.sizeHint().width()
            for value in (0.0, -13.21, 13.21, 103.21):
                rotation.setValue(value)
                seen_notes[value] = note.text()
                self.assertLessEqual(dialog.sizeHint().width(), width)
            return QDialog.DialogCode.Rejected

        with patch.object(QDialog, "exec", run):
            display.viewer.drawing_layer.add_color_wheel()
        right = "Set by the fit: this image was not turned by FoVRot (−13.21°)."
        wrong = "⚠ At another rotation than 13.21° it shows wrong directions."
        self.assertEqual(seen_notes, {"start": (13.21, right), 0.0: wrong, -13.21: wrong, 13.21: right, 103.21: right})

    def test_the_maps_are_still_known_after_saving(self) -> None:
        self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unturned.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        angle = self.item("domains_flipped_xmld_angle")
        self.assertEqual(value_directions(angle.stack), (True, -25.0))
        self.check(angle, 25.0)
        start = lab_start(self.item("domains_flipped").stack)
        self.assertEqual((start.turn, start.warning), (LabTurn(25.0), False))
        self.assertTrue(lie_alike(angle.stack, self.item("domains_flipped").stack))
        self.assertFalse(lie_alike(angle.stack, self.item("domains").stack))
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[self.item("domains").item_id]):
            self.window.inspect_saved_xmld_fit()
        [fit_window] = self.window.xmld_fit_windows
        self.assertEqual(fit_window.display.item_id, angle.item_id)

    def test_repeat_processing_leaves_the_fits_flip(self) -> None:
        self.fit(self.add(camera_images(25.0), "domains", FoVRot=25.0), self.wheel)
        [step] = steps_of(self.item("domains_flipped").stack)
        self.assertEqual(step.reason, "Fit XMLD map turns each stack itself, by its own FoVRot")

    # -------------------------------------------------------------- the dialog
    def test_the_row_in_the_dialog(self) -> None:
        def dialog_for(**attrs) -> XMLDFitDialog:
            dialog = XMLDFitDialog(stack_of(camera_images(0.0)[:, 40:60, 40:60], "domains", **attrs))
            self.addCleanup(dispose, dialog)
            return dialog

        # It starts with the wheel (the user, 2026-12-20), also where a fit
        # of before stored the "image" it had started with.
        app_settings().setValue("xmld/fov_rotation_turns", "image")
        dialog = dialog_for(FoVRot=-13.21)
        self.assertTrue(dialog.radio_turn_wheel.isChecked())
        self.assertTrue(dialog.turns_row.isEnabled())
        self.assertEqual(dialog.label_lab.text(), "Image not turned: wheel and arrows start at 13.21° instead.")
        turn = dialog.lab_turn()
        self.assertEqual((turn.fov_rotation, turn.flip_y, turn.turn_image, turn.left), (-13.21, True, False, -13.21))
        self.assertEqual((turn.suffix, turn.needed), ("_flipped", True))
        dialog.radio_turn_image.click()
        self.assertEqual(dialog.lab_turn(), LabTurn(-13.21, flip_y=True))
        # Nothing to turn: the row is off, and a flip alone brings it to the lab.
        dialog.spin_fov_rotation.setValue(0.0)
        self.assertFalse(dialog.turns_row.isEnabled())
        self.assertEqual((dialog.lab_turn(), dialog.lab_turn().suffix), (LabTurn(0.0, flip_y=True), "_lab"))
        dialog.accept()  # (a choice that was off is not remembered)
        self.assertTrue(dialog_for(FoVRot=-13.21).radio_turn_wheel.isChecked())
        # The last choice is, for the next fit and the next start of athina.
        dialog = dialog_for(FoVRot=-13.21)
        dialog.radio_turn_image.click()
        dialog.reject()
        self.assertTrue(dialog_for(FoVRot=-13.21).radio_turn_wheel.isChecked())
        dialog = dialog_for(FoVRot=-13.21)
        dialog.radio_turn_image.click()
        dialog.accept()
        for _again in range(2):  # and it stays
            dialog = dialog_for(FoVRot=25.0)
            self.assertTrue(dialog.radio_turn_image.isChecked())
            dialog.accept()
        dialog = dialog_for(FoVRot=25.0)
        dialog.radio_turn_wheel.click()
        dialog.accept()
        dialog = dialog_for(FoVRot=25.0)
        self.assertTrue(dialog.radio_turn_wheel.isChecked())
        self.assertEqual(dialog.label_lab.text(), "Image not turned: wheel and arrows start at −25° instead.")
        # What the user must look at is said before that.
        dialog = dialog_for()
        dialog.spin_fov_rotation.setValue(25.0)
        self.assertEqual(dialog.label_lab.text(), "Image not turned: wheel and arrows start at −25° instead.")
        XMLDFitDialog.last_fov_rotation = 25.0
        self.assertEqual(dialog_for().label_lab.text(), "Not in the metadata: the last one you gave.")


if __name__ == "__main__":
    unittest.main()
