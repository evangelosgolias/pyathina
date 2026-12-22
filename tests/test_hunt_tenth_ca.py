"""Tenth hunt, CA: what older versions of athina kept in experiments and in
the settings, and what this one makes of it. Each record is written here by
hand as the version named beside it wrote it (taken from files made with
that release)."""

from __future__ import annotations

import json
import os
import unittest
from copy import deepcopy
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import peak_fit as pf
from pyathina.app import MainWindow
from pyathina.app_alignment import SAVED_DRIFT_CORRECTIONS_METADATA_KEY, saved_drift_in
from pyathina.app_image_views import IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.image_frame import LAB_TURN
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.peak_fit_window import TEMPLATES_KEY, PeakFitWindow
from pyathina.preferences import PREFERENCES_KEY
from pyathina.repeat_processing import run_step, steps_of
from pyathina.settings import app_settings
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class OldXPSParametersTests(MainWindowTestCase):
    """CA1: XPS profile parameters saved with the start voltage and the
    photon energy of another layer (athina until 1.42.12) came back as if
    they had been typed, for every layer."""

    def setUp(self) -> None:
        super().setUp()
        array = xr.DataArray(
            np.ones((4, 12, 14)),
            dims=("z", "y", "x"),
            coords={"z": np.arange(4.0), "y": np.arange(12.0), "x": np.arange(14.0)},
            attrs={"Start Voltage": [10.0, 11.0, 12.0, 13.0], "Photon Energy": [100.0, 100.0, 110.0, 110.0]},
        )
        self.item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="dispersive"))
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]

    def _restore(self, start_voltage: float, photon_energy: float, **more):
        """Parameters as 1.26.0 saved them on layer 2 (``more``: what later
        versions add), restored on layer 2: 1 eV a pixel along x from 0 to
        10, so that x = 5 is at the start voltage."""
        self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY] = {
            "source_id": self.item_id,
            "line_points": [[0.0, 5.0], [10.0, 5.0]],
            "profile_width": 1,
            "frame_index": 2,
            "settings": {
                "start_voltage": start_voltage,
                "energy_per_pixel": 1.0,
                "photon_energy": photon_energy,
                "work_function": 4.27,
                "mode": "KE",
            },
            "scale": {"low_ke_xy": [0.0, 5.0], "high_ke_xy": [10.0, 5.0]},
            **more,
        }
        self.window._set_active_window(self.item_id, self.display)
        self.display.set_frame(2)
        self.window.restore_xps_profile_parameters()
        return self.window.xps_profile_windows[self.item_id]

    def _assert_shown(self, xps, start_voltage: float, photon_energy: float) -> None:
        """In the boxes, and STV as the energy in the middle of the line."""
        shown = xps.spin_stv.value(), xps.spin_hv.value(), xps._x[5]
        np.testing.assert_allclose(shown, (start_voltage, photon_energy, start_voltage))

    def test_the_first_layers_values_give_way_to_the_layers_own(self) -> None:
        xps = self._restore(10.0, 100.0)  # those of layer 0
        self._assert_shown(xps, 12.0, 110.0)
        self.display.set_frame(3)
        self._assert_shown(xps, 13.0, 110.0)

    def test_what_was_typed_comes_back(self) -> None:
        # No layer has 12.3 V: typed, also in an old version.
        xps = self._restore(12.3, 100.0)
        self._assert_shown(xps, 12.3, 110.0)
        self.display.set_frame(3)
        self._assert_shown(xps, 12.3, 110.0)
        # Since 1.42.13 the layer's own values are saved: another one, also
        # one another layer has, was typed.
        xps = self._restore(10.0, 100.0, axis_units={"x": "", "y": ""})
        self._assert_shown(xps, 10.0, 100.0)


class OldTemplateTests(unittest.TestCase):
    """CA2: a template saved by athina until 1.42.12 on an axis named "KE",
    which it took for binding energy, turned the axis back to that."""

    # As 1.42.5 wrote it, for a doublet whose ΔE was typed as -13.1.
    RECORD = {
        "background": "shirley",
        "binding_energy": True,
        "fit_range": [755.0, 790.0],
        "x_reference": 755.0,
        "offset": {"value": 244.86, "fixed": False, "error": 7.4},
        "slope": {"value": 0.0, "fixed": False},
        "shirley": {"value": 1.5e-27, "fixed": False, "error": 0.0056},
        "edge_steps": None,
        "components": [
            {
                "uid": "f2a20735",
                "name": "Fe 2p3/2",
                "shape": "gaussian",
                "color": "#e69f00",
                "doublet": True,
                "partner": "Fe 2p1/2",
                "widths_from": "",
                "position": {"value": 779.922, "fixed": False},
                "height": {"value": 983.33, "fixed": False},
                "fwhm_g": {"value": 1.4497, "fixed": False},
                "fwhm_l": {"value": 0.17, "fixed": False},
                "asymmetry": {"value": 0.1, "fixed": False},
                "splitting": {"value": -13.1, "fixed": True},
                "ratio": {"value": 0.5, "fixed": True},
            }
        ],
        "axis": "binding",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _window(self, x_label: str, **changed) -> PeakFitWindow:
        """The template applied to two lines at 780 and 766.9 eV, 1000 and 500
        high and 1.5 eV wide, on a background that grows below each of them
        (toward low kinetic energy)."""
        app_settings().setValue(TEMPLATES_KEY, json.dumps({"Fe 2p": {**deepcopy(self.RECORD), **changed}}))
        self.addCleanup(app_settings().remove, TEMPLATES_KEY)
        x = np.linspace(755.0, 790.0, 351)
        lines = sum(
            height * np.exp(-4.0 * np.log(2.0) * ((x - centre) / 1.5) ** 2)
            for centre, height in ((780.0, 1000.0), (766.9, 500.0))
        )
        y = 100.0 + lines + 0.1 * np.cumsum(lines[::-1])[::-1] * 0.1
        window = PeakFitWindow(x, y, source_name="Fe", x_label=x_label)
        self.addCleanup(dispose, window)
        window.apply_template("Fe 2p")
        return window

    def test_a_named_axis_keeps_its_energies_and_the_lines_their_places(self) -> None:
        window = self._window("KE (eV)")
        self.assertEqual(window.axis_mode(), "kinetic")
        self.assertFalse(window.model.binding_energy)
        places = [row["position"] for row in pf.component_table(window.model)]
        np.testing.assert_allclose(places, (779.922, 766.822))
        self.assertIsNotNone(window.run_fit())
        rows = pf.component_table(window.model)
        np.testing.assert_allclose([row["position"] for row in rows], (780.0, 766.9), atol=0.02)
        # Height x width x sqrt(pi / (4 ln 2)); 1517 and 759 on the wrong side.
        areas = 1.5 * np.sqrt(np.pi / (4.0 * np.log(2.0))) * np.array((1000.0, 500.0))
        np.testing.assert_allclose([row["area"] for row in rows], areas, rtol=0.01)

    def test_an_axis_without_a_kind_takes_the_template_s(self) -> None:
        window = self._window("Energy (eV)", axis="kinetic", binding_energy=False)
        self.assertEqual(window.axis_mode(), "kinetic")
        self.assertFalse(window.model.binding_energy)


class OldSavedDriftTests(MainWindowTestCase):
    """CA3: Flip stack and Remove image(s) of athina until 1.42.9 left the
    saved drift corrections in the order of the layers before, and Apply
    saved moved each layer of the partner by another layer's shift."""

    MOVED = ((0, 0), (2, -3), (-3, 4))  # rows and columns, layer by layer

    def _attrs(self, layers) -> dict:
        """What 1.42.5 left in a stack corrected for MOVED, of which it then
        kept the ``layers`` in that order: the alignment_* follow them, the
        saved corrections do not."""
        shifts = [[-float(row), -float(column)] for row, column in self.MOVED]
        matrices = [[[1.0, 0.0, -sx], [0.0, 1.0, -sy], [0.0, 0.0, 1.0]] for sy, sx in shifts]
        return {
            "alignment_shifts": np.array([shifts[layer] for layer in layers]),
            "alignment_transforms": np.array([matrices[layer] for layer in layers], dtype=np.float32),
            "alignment_models": ["translation"] * len(layers),
            SAVED_DRIFT_CORRECTIONS_METADATA_KEY: {
                "version": 2,
                "method": "correlation",
                "reference_mode": "global_reference",
                "reference_index": 0,
                "source_shape": [3, 40, 50],
                "shifts_yx": shifts,
                "transforms": matrices,
                "models": ["translation"] * 3,
            },
        }

    def test_the_partner_is_moved_layer_by_layer(self) -> None:
        image = np.ones((40, 50))
        for row, column, height in ((12, 15, 5.0), (25, 33, 3.0), (20, 24, 2.0)):
            image[row : row + 3, column : column + 4] = height
        for layers in ((2, 1, 0), (0, 2)):  # flipped; layer 1 removed
            with self.subTest(layers=layers):
                source = ImageStack(np.zeros((len(layers), 40, 50)), name="corrected")
                source.data_array.attrs.update(self._attrs(layers))
                source_id = self.window.add_stack_to_experiment(source)
                drifted = np.stack([np.roll(image, self.MOVED[layer], axis=(0, 1)) for layer in layers])
                target_id = self.window.add_stack_to_experiment(ImageStack(drifted, name="partner"))
                self.window.display_experiment_item(target_id)
                self.window._set_active_window(target_id)
                self.window.workspace.reveal_node("dataset", source_id)
                self.app.processEvents()
                with patch.object(QMessageBox, "warning") as warning:
                    self.window.processing.btn_apply_saved_drift.click()
                warning.assert_not_called()
                result = self.window.experiment.get(target_id).stack.data
                np.testing.assert_allclose(result, np.stack([image] * len(layers)), atol=1e-5)

    def test_corrections_that_agree_are_taken_as_saved(self) -> None:
        attrs = self._attrs((0, 1, 2))
        saved = attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY]
        self.assertEqual(saved_drift_in(attrs, (3, 40, 50)), saved)
        # Layers added since: the shifts are of neither, Apply saved says so.
        self.assertEqual(saved_drift_in(self._attrs((2, 1, 0)), (4, 40, 50)), saved)


class OldStepsRepeatedTests(unittest.TestCase):
    """CA4, CA5: Repeat Processing with steps an older athina made otherwise
    than this one: the result must be what the older one made."""

    @staticmethod
    def _stack(values, *, y=None, records=()) -> ImageStack:
        values = np.asarray(values, dtype=float)
        rows, columns = values.shape
        array = xr.DataArray(
            values[np.newaxis],
            dims=("z", "y", "x"),
            coords={"z": [0.0], "y": np.arange(rows, dtype=float) if y is None else y, "x": np.arange(columns, dtype=float)},
        )
        array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [dict(record) for record in records]
        return ImageStack.from_xarray(array, name="s")

    # As 1.33.0 wrote them, for an image whose y axis runs from high to low.
    ROTATED = {
        "operation": "rotate_image",
        "function": "rotate_stack",
        "angle_degrees_counterclockwise": 90.0,
        "vertical_flip": False,
        "interpolation": "linear",
        "outside_value": "NaN",
        "source_shape": [1, 3, 4],
        "result_shape": [1, 4, 3],
    }
    BY_FOVROT = {
        "operation": "rotate_image_from_metadata",
        "function": "rotate_image_from_metadata",
        "metadata_key": "FoVRot / FOV Rotation",
        "metadata_rotation_degrees": 20.0,
        "applied_rotation_degrees": -20.0,
        "vertical_flip": True,
        "interpolation": "linear",
        "source_shape": [1, 3, 4],
        "result_shape": [1, 5, 5],
        "source_axis_steps": {"x": 1.0, "y": -1.0},
        "result_axis_steps": {"x": 1.0, "y": -1.0},
    }

    def test_a_rotation_goes_the_way_the_older_athina_turned(self) -> None:
        # Until 1.33 the rows and columns were turned as typed; the window
        # shows those of a falling y upside down, so the picture went clockwise.
        values, falling = np.arange(12.0).reshape(3, 4), np.array((2.0, 1.0, 0.0))
        step, = steps_of(self._stack(values, y=falling, records=[self.ROTATED]))
        self.assertEqual(step.title, "Rotate -90°, as seen (typed as 90° in an older athina)")
        result, details = run_step(self._stack(values, y=falling), step.record)
        np.testing.assert_allclose(result.data[0], np.rot90(values, 1), atol=1e-9)
        self.assertEqual((details["angle_degrees_counterclockwise"], details["turned_as_seen"]), (-90.0, True))
        self.assertNotIn("typed_degrees", details)
        # The same picture stored with y rising: turned clockwise too.
        result, _details = run_step(self._stack(values[::-1]), step.record)
        np.testing.assert_allclose(result.data[0], np.rot90(values[::-1], -1), atol=1e-9)

    def test_other_rotations_go_as_typed(self) -> None:
        values, falling = np.arange(12.0).reshape(3, 4), np.array((2.0, 1.0, 0.0))
        since_1_34 = {**self.ROTATED, "turned_as_seen": True}
        for y, record, turns in ((None, self.ROTATED, 1), (falling, since_1_34, -1)):
            step, = steps_of(self._stack(values, y=y, records=[record]))
            self.assertEqual(step.title, "Rotate 90°")
            result, _details = run_step(self._stack(values, y=y), step.record)
            np.testing.assert_allclose(result.data[0], np.rot90(values, turns), atol=1e-9)

    def test_the_turn_of_fit_xmld_map_is_no_older_step(self) -> None:
        # Its record has no "turned_as_seen", but says what it was made for.
        record = {**self.ROTATED, "angle_degrees_counterclockwise": 12.0, "vertical_flip": True, "made_for": LAB_TURN}
        step, = steps_of(self._stack(np.zeros((3, 4)), y=np.array((2.0, 1.0, 0.0)), records=[record]))
        self.assertEqual(step.title, "Rotate 12° after flipping top to bottom")
        self.assertFalse(step.repeatable)

    def test_an_axis_that_may_have_turned_since(self) -> None:
        # Set dataset scaling as 1.33.0 wrote it: the ranges of all axes, and
        # nothing of an axis turned round. y may have run upward when the
        # image was turned, and it went as typed. Later versions say.
        scaling = {
            "operation": "set_dataset_scaling",
            "function": "with_linear_axis_ranges",
            "axis_ranges": {"x": (0.0, 2.0), "y": (3.0, 0.0), "z": (0.0, 0.0)},
            "axis_labels": {"x": "x", "y": "y", "z": "z"},
            "axis_units": {"x": "px", "y": "px", "z": "index"},
        }
        as_seen = "Rotate -90°, as seen (typed as 90° in an older athina)"
        for more, title in (
            ({}, "Rotate 90°"),
            ({"reversed_axes": ["y"]}, "Rotate 90°"),
            ({"reversed_axes": []}, as_seen),
        ):
            records = [self.ROTATED, {**scaling, **more}]
            steps = steps_of(self._stack(np.zeros((4, 3)), y=np.arange(3.0, -1.0, -1.0), records=records))
            self.assertEqual(steps[0].title, title)

    def test_a_wrong_turn_by_fovrot_is_not_repeated(self) -> None:
        rising = {**self.BY_FOVROT, "source_axis_steps": {"x": 1.0, "y": 1.0}}
        wrong, right = steps_of(self._stack(np.ones((5, 5)), records=[self.BY_FOVROT, rising]))
        self.assertFalse(wrong.repeatable)
        self.assertIn("turned this image the wrong way", wrong.reason)
        self.assertTrue(right.repeatable)

    def test_a_gaussian_filter_is_as_wide_as_it_was(self) -> None:
        # As 1.14.1 wrote it. Its Gaussian was sigma wide at any matrix size:
        # exp(-d²/2) at 0 and 1 px, over their sum; Igor's at 3 px since.
        record = {
            "operation": "apply_image_filter",
            "function": "apply_image_filter",
            "method": "gaussian",
            "matrix_size": 3,
            "passes": 1,
            "sigma": 1.0,
            "apply_to": "all_layers",
            "current_layer": 0,
        }
        point = np.zeros((7, 9))
        point[3, 4] = 1.0
        step, = steps_of(self._stack(point, records=[record]))
        self.assertEqual(step.title, "Gaussian filter, 3 px, 1 pass, sigma 1 px")
        result, details = run_step(self._stack(point), step.record)
        side = np.exp(-0.5)
        weights = np.array((side, 1.0, side)) / (1.0 + 2.0 * side)
        np.testing.assert_allclose(result.data[0, 2:5, 3:6], np.outer(weights, weights), rtol=1e-9)
        self.assertEqual(details["sigma"], 1.0)  # so that its own history repeats it so
        repeated = {**record, **details, "repeated_from": {"dataset": "a", "step": 1}}
        np.testing.assert_array_equal(run_step(self._stack(point), repeated)[0].data, result.data)
        # Repeated by athina until 1.50 it had Igor's width, with the sigma
        # still in the record: a step made since, as the next one.
        by_1_50 = {**record, "repeated_from": {"dataset": "a", "step": 1}}
        since, _details = run_step(self._stack(point), {key: value for key, value in record.items() if key != "sigma"})
        np.testing.assert_array_equal(run_step(self._stack(point), by_1_50)[0].data, since.data)
        # A step made since has no sigma: exp(-1.17²) beside the middle.
        del record["sigma"]
        step, = steps_of(self._stack(point, records=[record]))
        self.assertEqual(step.title, "Gaussian filter, 3 px, 1 pass")
        result, _details = run_step(self._stack(point), step.record)
        side = np.exp(-(1.17**2))
        weights = np.array((side, 1.0, side)) / (1.0 + 2.0 * side)
        np.testing.assert_allclose(result.data[0, 2:5, 3:6], np.outer(weights, weights), rtol=1e-9)

    def test_a_flatten_of_unknown_width_says_so(self) -> None:
        # 1.14.1 (narrower) and 1.15 to 1.26 wrote the same record.
        record = {
            "operation": "remove_background_by_flattening",
            "function": "remove_background_by_flattening",
            "method": "gaussian",
            "array_size": 5,
            "passes": 1,
            "apply_to": "all_layers",
            "current_layer": 0,
        }
        values = np.random.default_rng(6).random((12, 14))
        known = {**record, "kind": "additive"}
        average = {**record, "method": "average"}
        titles = [step.title for step in steps_of(self._stack(values, records=[record, known, average]))]
        self.assertEqual(
            titles,
            [
                "Flatten background (gaussian, 5 px; made by an older athina, the width may differ)",
                "Flatten background (gaussian, 5 px)",
                "Flatten background (average, 5 px)",
            ],
        )
        result, details = run_step(self._stack(values), record)
        np.testing.assert_array_equal(result.data, run_step(self._stack(values), known)[0].data)
        self.assertEqual(details["kind"], "additive")  # made here, its width is known


class OldGrabbedDefaultsTests(MainWindowTestCase):
    """CA6: Grab default of athina until 1.16.1 wrote over what the
    Preferences say of new image windows, and went on doing so after an
    update: windows opened locked and grey whatever the Preferences said."""

    CLEAR_SETTINGS = (PREFERENCES_KEY,)

    def _new_window(self, preferences: dict | None):
        """An image window, in an athina that starts on the settings 1.14.1
        left after a Grab default on a locked window."""
        self._close_window()
        if preferences is not None:
            app_settings().setValue(PREFERENCES_KEY, json.dumps(preferences))
        app_settings().setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps(
                {
                    "aspect_1_to_1": False,
                    "contrast_mode": "mean_sigma",
                    "height": 615,
                    "lock_contrast": True,
                    "tight_area": False,
                    "viewer_height": 519,
                    "viewer_width": 760,
                    "width": 772,
                }
            ),
        )
        self.window = MainWindow()  # closed as the first one, after the test
        item_id = self.window.add_stack_to_experiment(ImageStack(np.arange(24.0).reshape(2, 3, 4), name="new"))
        self.window.display_experiment_item(item_id)
        return self.window.stack_display_windows[item_id]

    def test_new_windows_open_as_the_preferences_say(self) -> None:
        display = self._new_window(
            {"colormap": "thermal", "contrast_mode": "mean_sigma", "auto_contrast": True, "histogram_visible": True}
        )
        self.assertFalse(display.chk_lock_levels.isChecked())
        self.assertTrue(display.btn_hist.isChecked())
        thermal = pg.GradientEditorItem()
        thermal.loadPreset("thermal")
        self.assertEqual(
            display.viewer.hist.gradient.saveState()["ticks"], thermal.saveState()["ticks"]
        )

    def test_without_preferences_they_stay(self) -> None:
        # The Preferences dialog shows them then, to be changed there.
        self.assertTrue(self._new_window(None).chk_lock_levels.isChecked())
