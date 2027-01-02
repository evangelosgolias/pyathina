"""What the review of the eleventh hunt's fixes for images and for magnetism
found (December 2026). The expected values are worked out by hand."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina import image_operations as ops
from pyathina.app_xmcd import ImageCalculationDialog
from pyathina.complex_data import extract_stack
from pyathina.experiment import Experiment
from pyathina.models import ImageStack, even_grid, is_uneven, runs_one_way
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from pyathina.xmcd import calculate_image_expression_stack
from pyathina.xmld_angle import k2_meaning
from pyathina.xpsprofile import start_voltage_from_metadata
from tests.main_window_case import MainWindowTestCase
from tests.test_spectrum_sets import AppTestCase, fe_stack


def _stack(values, *, name="img", units=None, **axes) -> ImageStack:
    """A stack of ``values`` (z, y, x), or (t, z, y, x), with the axes given."""
    values = np.asarray(values, dtype=np.float64)
    dims = ("t", "z", "y", "x")[-values.ndim:]
    coords = {
        dim: axes.get(dim, np.arange(size, dtype=np.float64)) for dim, size in zip(dims, values.shape)
    }
    stack = ImageStack.from_xarray(xr.DataArray(values, dims=dims, coords=coords), name=name)
    if units is not None:
        stack.data_array.attrs["units"] = units
    return stack


class FovRotationOfAnAverageTests(MainWindowTestCase):
    """The FoVRot of images is not averaged as a start voltage is."""

    def stack(self, values) -> ImageStack:
        stack = _stack(np.arange(3.0 * 6 * 6).reshape(3, 6, 6), name="pair")
        stack.data_array.attrs["FOV Rotation"] = {"value": list(values), "units": "deg"}
        return stack

    def test_images_turned_differently_have_no_mean_rotation(self) -> None:
        # 179.9, -179.9 and 180 degrees are one direction; their mean is 60.
        for values in ((179.9, -179.9, 180.0), (-13.2, -13.2, 40.0)):
            for name, made in (
                ("average", ops.average_stack(self.stack(values))),
                ("binning", ops.bin_stack(self.stack(values), (3, 1, 1), source_name="pair")),
            ):
                with self.subTest(values=values, name=name):
                    with self.assertRaisesRegex(ValueError, "different FoV rotation"):
                        ops.fov_rotation_from_metadata(made)
        self.assertEqual(ops.fov_rotation_from_metadata(ops.average_stack(self.stack([-13.2] * 3))), -13.2)

    def test_the_average_is_not_turned_by_a_mean(self) -> None:
        item_id = self.window.add_stack_to_experiment(self.stack((179.9, -179.9, 180.0)))
        self.window.average_experiment_item(item_id)
        [average] = [item for item in self.window.experiment.items() if item.item_id != item_id]
        self.window.display_experiment_item(average.item_id)
        self.window._set_active_window(average.item_id)
        with patch.object(QMessageBox, "warning") as told:
            self.window.rotate_active_image_from_metadata()
        self.assertIn("different FoV rotation", told.call_args.args[2])

    def test_values_in_different_units_have_no_mean(self) -> None:
        stack = _stack(np.ones((3, 4, 4)))
        stack.data_array.attrs["Start Voltage"] = {"value": [10.0, 0.012, 17.0], "units": ["V", "kV", "V"]}
        average = ops.average_stack(stack)
        # As in 1.51: the first layer's, not 9.004.
        self.assertEqual(start_voltage_from_metadata(average.data_array.attrs, (0, 1)), 10.0)


class QuarterTurnTests(unittest.TestCase):
    """Rotate image by 90 degrees where the steps of x and y are one, but the
    coordinates have few digits: np.rot90, not the means of two pixels."""

    @staticmethod
    def turned(x, y, angle: float = 90.0) -> tuple[np.ndarray, np.ndarray]:
        image = np.random.default_rng(1).normal(size=(y.size, x.size))
        return image, ops.rotate_stack(_stack(image[None], x=x, y=y), angle).data[0]

    def test_positions_with_three_decimals(self) -> None:
        # 5 um in 150 steps, as an STXM file lists them: 0, 0.033, 0.067, ...
        # Of 131 and 32 points the steps are 0.0333308 and 0.0333226 um.
        x, y = np.round(np.arange(131) / 30.0 - 21.7, 3), np.round(np.arange(32) / 30.0 + 3.21, 3)
        for angle, turns in ((90.0, 1), (270.0, 3)):
            image, turned = self.turned(x, y, angle)
            self.assertEqual(turned.shape, (131, 32))
            np.testing.assert_allclose(turned, np.rot90(image, turns), atol=1e-9)

    def test_stage_positions_in_single_precision(self) -> None:
        # 160 rows and 20 columns of 0.02 um at -4200 and 3100 um, where single
        # precision has steps of 0.0005 and 0.0002 um: 0.06 px over the rows.
        x, y = (
            np.float32(start + 0.02 * np.arange(size)).astype(np.float64)
            for start, size in ((-4200.013, 20), (3100.007, 160))
        )
        image, turned = self.turned(x, y)
        self.assertEqual(turned.shape, (20, 160))
        np.testing.assert_allclose(turned, np.rot90(image), atol=1e-9)

    def test_an_axis_that_counts_layers_is_not_one_of_micrometres(self) -> None:
        # The cut through a field loop, 40 columns of 0.05 um and nine layers:
        # a quarter turn made 3 rows of the columns. 1.51.0 refused as well,
        # since such fields are not evenly spaced.
        x = xr.DataArray(0.05 * np.arange(40), dims=("x",), attrs={"units": "µm"})
        loop = _stack(np.zeros((9, 20, 40)), x=x, z=[0.0, 1.0, 2.0, 1.0, 0.0, -1.0, -2.0, -1.0, 0.0])
        cut = ops.rotate_axes(loop, "XZY")
        self.assertEqual(cut.axis_units("y"), "index")
        with self.assertRaisesRegex(ValueError, "only be flipped or turned by 180"):
            ops.rotate_stack(cut, 90.0)
        self.assertEqual(ops.rotated_shape(cut, 180.0), (9, 40))
        pixels = xr.DataArray(np.arange(40.0), dims=("x",), attrs={"units": "px"})
        cut.data_array.coords["x"] = pixels
        self.assertEqual(ops.rotated_shape(cut, 90.0), (40, 9))

    def test_steps_that_do_differ_stay_apart(self) -> None:
        # 0.0500 and 0.0505 um: 200 rows are 201 columns, less one step.
        x, y = np.round(0.05 * np.arange(40), 4), np.round(0.0505 * np.arange(200), 4)
        self.assertEqual(ops.rotated_shape(_stack(np.zeros((1, 200, 40)), x=x, y=y), 90.0), (40, 202))


class MaskOfFourDimensionalDataTests(MainWindowTestCase):
    """Calculate with All chunks: the unit of a mask is that of all chunks,
    not of the one that happens to be shown."""

    def calculate(self, expression: str, first: ImageStack, second: ImageStack, shown: int) -> ImageStack:
        ids = [self.window.add_stack_to_experiment(stack) for stack in (first, second)]
        for item_id in ids:
            self.window.set_item_all_chunks(item_id, True)
            self.window.set_item_chunk(item_id, shown)
        with (
            patch.object(self.window.workspace, "selected_item_ids", return_value=ids),
            patch("pyathina.app_xmcd.run_dialog", return_value=True),
            patch.object(ImageCalculationDialog, "expression", return_value=expression),
        ):
            self.window.calculate_selected_image_expression()
        made = self.window.experiment.items()[-1].full_stack
        self.assertEqual(made.data.shape, first.data.shape)
        return made

    def test_a_masked_angle_map_with_a_chunk_without_values(self) -> None:
        # Two temperatures: above the transition no pixel has an amplitude.
        angles = np.full((2, 1, 2, 4), 89.0)
        angles[..., ::2] = -89.0
        amplitude = np.ones((2, 1, 2, 4))
        amplitude[1] = 0.0
        for shown in (0, 1):
            first = _stack(angles, name="angle", units="deg")
            first.data_array.attrs["quantity"] = "XMLD angle"
            made = self.calculate("where(w2 > 0.1, w1, nan)", first, _stack(amplitude, name="amplitude"), shown)
            with self.subTest(shown=shown):
                # 89 and -89 degrees are 2 degrees apart, across 90.
                binned = ops.bin_stack(made.chunk(0), (1, 2, 2), source_name="m").data
                np.testing.assert_allclose(np.abs(binned), 90.0, atol=1e-6)

    def test_a_mask_that_is_1_everywhere_in_a_chunk(self) -> None:
        angles = np.full((2, 2, 2, 4), 179.0)
        angles[..., ::2] = -179.0
        gaps = np.ones(angles.shape)
        gaps[1, 1, 0] = np.nan
        for shown in (0, 1):
            made = self.calculate("w1*w2", _stack(angles, units="deg"), _stack(gaps, units="counts"), shown)
            self.assertEqual(made.data_array.attrs.get("units"), "deg")
            self.assertEqual(float(abs(ops.bin_stack(made.chunk(0), (1, 2, 2), source_name="m").data[0, 0, 0])), 180.0)

    def test_the_console_looks_at_every_chunk_too(self) -> None:
        angles = np.full((2, 1, 2, 4), 179.0)
        dark, gaps, two = angles.copy(), np.ones(angles.shape), np.full(angles.shape, 2.0)
        dark[0] = 0.0
        gaps[1, 0, 0] = np.nan
        for line, unit in (("r = Formula('w1*w2', angles, gaps)", "deg"), ("r = Formula('w1/w2', dark, two)", None)):
            experiment = Experiment()
            for name, values, units in (("angles", angles, "deg"), ("dark", dark, "deg"), ("gaps", gaps, "counts"), ("two", two, None)):
                experiment.add_stack(_stack(values, name=name, units=units))
            WaveConsole(PyAthinaSession(experiment), mode="python").push(line)
            with self.subTest(line=line):
                self.assertEqual(experiment.items()[-1].full_stack.data_array.attrs.get("units"), unit)

    def test_a_result_that_is_w1_in_the_chunk_shown_only(self) -> None:
        # w1 is dark in chunk 0, where w1/w2 is 0 as w1 is: no current.
        first, second = np.zeros((2, 1, 2, 4)), np.full((2, 1, 2, 4), 2.0)
        first[1] = 3.0
        for shown in (0, 1):
            made = self.calculate("w1/w2", _stack(first, units="A"), _stack(second, units="A"), shown)
            np.testing.assert_allclose(made.data[:, 0, 0, 0], (0.0, 1.5))
            self.assertFalse(made.data_array.attrs.get("units"), shown)


def _k2_map(degrees, formula: str, constraints: str, quantity: str, name: str = "map") -> ImageStack:
    """A K2 map as Fit XMLD map saves it."""
    stack = _stack(np.asarray(degrees, dtype=np.float64)[None], name=name, units="deg")
    stack.data_array.attrs["quantity"] = quantity
    stack.data_array.attrs[ops.IMAGE_OPERATIONS_METADATA_KEY] = [{
        "operation": "xmld_map_fit", "fit_id": name, "output_quantity": quantity,
        "fit_function": formula, "constraints": constraints,
        "source": {"name": "run", "image_frame": {"of": "lab", "flipped": False, "turn": 0.0}},
    }]
    return stack


class PhasesOfAFitTests(MainWindowTestCase):
    """The phase of K0 + K1*cos(2*x + K2) goes round once in 360 degrees, also
    in what is made of its map, whose record of the fit stays behind."""

    @staticmethod
    def phases(first: float, second: float, name: str = "map") -> ImageStack:
        values = np.full((2, 4), first)
        values[:, 1::2] = second
        return _k2_map(values, "K0 + K1*cos(2*x + K2)", "K1 >= 0", "XMLD phase", name)

    def mean(self, stack: ImageStack) -> np.ndarray:
        return ops.bin_stack(stack, (1, 2, 2), source_name=stack.name).data

    def test_masked(self) -> None:
        # Phases of 80 and -80 degrees: their directions add up along 0. With
        # a period of 180 they are 20 apart, across 90.
        phases = self.phases(80.0, -80.0)
        np.testing.assert_allclose(self.mean(phases), 0.0, atol=1e-6)
        masked = calculate_image_expression_stack(phases, phases, expression="where(w2 > -90, w1, nan)")
        self.assertEqual(masked.data_array.attrs["units"], "deg")
        np.testing.assert_allclose(self.mean(masked), 0.0, atol=1e-6)

    def test_the_formula_says_what_is_handed_on(self) -> None:
        # Not the numbers alone: an angle divided by 1 degree is a ratio, and
        # the counts of w2 are no angle where w1 has the same numbers.
        angles = np.tile([179.0, -179.0], (1, 4, 2))
        angle, counts, ones = _stack(angles, units="deg"), _stack(angles, units="counts"), _stack(np.ones((1, 4, 4)))
        nothing, degree = _stack(np.zeros((1, 4, 4))), _stack(np.ones((1, 4, 4)), units="deg")
        gaps = np.ones((1, 4, 4))
        gaps[0, 3] = np.nan
        mask, counted, masked = _stack(gaps), _stack(gaps, units="counts"), [180.0, 180.0, 180.0, np.nan]
        for first, second, formula, unit, mean in (
            (angle, ones, "w1", "deg", 180.0),
            (angle, ones, "where(w2 > 0.1, w1, nan)", "deg", 180.0),
            (angle, ones, "where(w2 > 5, nan, where(w2 < 0, nan, w1))", "deg", 180.0),
            (ones, angle, "where(w1 > 0.1, w2, nan)", "deg", 180.0),
            (angle, degree, "w1/w2", None, 0.0),
            (angle, degree, "where(w2 > 0.1, w1, nan)/w2", None, 0.0),
            (angle, ones, "-w1", None, 0.0),
            (angle, mask, "where(w2 > 0.1, w1, 0)", None, [0.0, 0.0, 0.0, 0.0]),
            # A mask may be written in many ways, and the numbers of an angle
            # by 1 are still those of the angle.
            (angle, mask, "where(w2 > 0.1, w1, nan)", "deg", masked),
            (angle, mask, "w1*where(w2 > 0.1, 1, nan)", "deg", masked),
            (angle, mask, "w1/where(w2 > 0.1, 1, nan)", "deg", masked),
            (angle, mask, "w1 + where(w2 > 0.1, 0, nan)", "deg", masked),
            (angle, mask, "w1*w2", "deg", masked),
            (mask, angle, "w1*w2", "deg", masked),
            (angle, degree, "w1*where(w2 > 0.1, 1, nan)", "deg", 180.0),
            # A mask may still have the unit of the image it was made of.
            (angle, counted, "w1*w2", "deg", masked),
            (angle, counted, "w1/w2", "deg", masked),
            (counted, angle, "w2 + 0*w1", "deg", masked),
            (counted, angle, "w1*w2", "deg", masked),
            (angle, _stack(gaps, units="deg"), "w1*w2", "deg", masked),
            (angle, ImageStack.from_xarray(counted.data_array.astype(complex), name="m"), "real(w1*w2)", "deg", masked),
            (counted, counted, "w1", "counts", [1.0, 1.0, 1.0, np.nan]),
            (angle, degree, "w1*w2", None, 0.0),
            (angle, _stack(np.nan_to_num(gaps), units="counts"), "w1*w2", None, 0.0),  # 0 is an angle
            (angle, _stack(2 * gaps, units="counts"), "w1*w2/2", None, [0.0, 0.0, 0.0, np.nan]),
            (angle, ones, "w1*1", "deg", 180.0),
            (angle, ones, "+real(w1)", "deg", 180.0),
            (angle, counts, "w2", "counts", 0.0),
            (counts, angle, "w1", "counts", 0.0),
            (angle, counts, "where(w1 > 0, w1, w2)", None, 0.0),
            (angle, nothing, "where(w2 > 0.1, w1, nan)", "deg", np.nan),
        ):
            with self.subTest(formula=formula, unit=unit):
                made = calculate_image_expression_stack(first, second, expression=formula)
                self.assertEqual(made.data_array.attrs.get("units"), unit)
                binned = ops.bin_stack(made, (1, 1, 2), source_name="m").data
                np.testing.assert_allclose(np.abs(binned[0].T), np.broadcast_to(mean, (2, 4)), atol=1e-6)

    def test_an_unwrapped_phase_masked(self) -> None:
        turn = np.tile([-150.0, -50.0, 50.0, 150.0], (1, 4, 1))
        keep = np.ones(turn.shape)
        keep[0, -1] = 0.0
        for unwrap, mean in ((True, 0.0), (False, 180.0)):
            phase = extract_stack(ImageStack(np.exp(1j * np.deg2rad(turn)), name="wave"), "phase", degrees=True, unwrap=unwrap)
            ids = [self.window.add_stack_to_experiment(one) for one in (phase, ImageStack(keep, name="keep"))]
            with (
                patch.object(self.window.workspace, "selected_item_ids", return_value=ids),
                patch("pyathina.app_xmcd.run_dialog", return_value=True),
                patch.object(ImageCalculationDialog, "expression", return_value="where(w2 > 0.1, w1, nan)"),
            ):
                self.window.calculate_selected_image_expression()
            masked = self.window.experiment.items()[-1].stack
            binned = ops.bin_stack(masked, (1, 1, 4), source_name="m").data[0, :, 0]
            np.testing.assert_allclose(np.abs(binned), [mean, mean, mean, np.nan], atol=1e-6)

    def test_a_stack_of_two(self) -> None:
        ids = [self.window.add_stack_to_experiment(self.phases(170.0, -170.0, name)) for name in ("cold", "warm")]
        self.window.make_stack_from_selected(ids)
        stack = self.window.experiment.items()[-1].stack
        self.assertEqual(stack.data.shape, (2, 2, 4))
        np.testing.assert_allclose(np.abs(self.mean(stack)), 180.0, atol=1e-6)

    def test_angles_beside_phases_of_another_formula(self) -> None:
        # Of K0 + K1*sin(2*(x + K2)) the signal is largest at 45 - K2: a wheel
        # turned for the angles says nothing of such phases.
        angle = _k2_map(np.full((2, 4), 30.0), "K0 + K1*cos(2*(x - K2))", "K1 >= 0", "XMLD angle", "angle")
        phase = _k2_map(np.full((2, 4), 15.0), "K0 + K1*sin(2*(x + K2))", "K1 >= 0", "XMLD phase", "phase")
        self.assertEqual(k2_meaning(angle), "angle")
        ids = [self.window.add_stack_to_experiment(stack) for stack in (angle, phase)]
        self.window.make_stack_from_selected(ids)
        stacked = self.window.experiment.items()[-1].stack
        self.window.display_experiment_item(ids[0])
        self.window._set_active_window(ids[0])
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids[1:]):
            self.window.append_selected_images()
        appended = self.window.experiment.get(ids[0]).stack
        for made in (stacked, appended):
            self.assertEqual(made.data[:, 0, 0].tolist(), [30.0, 15.0])
            self.assertEqual(k2_meaning(made), "")
            self.assertEqual(ops.angle_period(made), 180.0)


class EnergiesReadBackTests(unittest.TestCase):
    """Energies read back from the instrument: two layers at one energy can
    stand a meV apart, the second below the first. That is no turning back."""

    # Ten images at 770 eV, then steps of 1 eV up to 790.
    energies = np.concatenate([770.0 + 1e-3 * np.array([0, -1, 1, 0, 1, -1, 0, 1, 0, -1]), np.arange(771.0, 791.0)])

    def test_rotate_axes_keeps_the_energies(self) -> None:
        # They were replaced by the numbers of the layers.
        stack = _stack(np.arange(30.0 * 2 * 3).reshape(30, 2, 3), z=self.energies)
        np.testing.assert_allclose(ops.rotate_axes(stack, "XZY").y_coords, self.energies, atol=1e-9)
        self.assertTrue(runs_one_way(-self.energies))
        for turning in ([0.0, 1.0, 2.0, 1.0, 0.0, -1.0], [778.0, 780.0, 776.0], [0.0, 1.0, 2.0, 1.5]):
            self.assertFalse(runs_one_way(turning), turning)

    def test_every_layer_is_drawn_at_its_energy(self) -> None:
        # From 770 to 790.5 eV: 780.2 eV lies in the layer taken at 780 eV,
        # not in the one 10.2 / 20.5 of the way through the layers (775 eV).
        self.assertTrue(is_uneven(self.energies))
        grid = even_grid(self.energies)
        shown = self.energies[grid[int(10.2 / 20.5 * grid.size)]]
        self.assertAlmostEqual(shown, 780.0)


class RotatedBackTests(MainWindowTestCase):
    """Rotate axes counts the layers of a field loop along y. Rotated back,
    they are at their fields again, as in 1.51.0, not at 0, 1, 2, ..."""

    field = [0.0, 1.0, 2.0, 1.0, 0.0, -1.0]

    def rotate(self, item_id: str, order: str) -> ImageStack:
        self.window._set_active_window(item_id)
        with patch.object(QInputDialog, "getItem", return_value=(f"{order}  (new)", True)):
            self.window.rotate_active_axes()
        return self.window.experiment.get(item_id).full_stack

    def test_the_layers_get_their_fields_back(self) -> None:
        for shape, name in (((6, 3, 4), "loop"), ((2, 6, 3, 4), "two loops")):
            for there, back in (("XZY", "XZY"), ("YZX", "ZXY"), ("ZXY", "YZX")):
                with self.subTest(name=name, there=there):
                    values = np.random.default_rng(0).normal(size=shape)
                    z = xr.DataArray(self.field, dims=("z",), attrs={"units": "T", "long_name": "Field"})
                    stack = _stack(values, name=name, z=z)
                    item_id = self.window.add_stack_to_experiment(stack)
                    self.window.display_experiment_item(item_id)
                    turned = self.rotate(item_id, there)
                    self.assertNotEqual(turned.axis_label("z"), "Field (T)")
                    again = self.rotate(item_id, back)
                    np.testing.assert_allclose(again.data, values)
                    np.testing.assert_allclose(again.z_coords, self.field)
                    self.assertEqual(again.axis_label("z"), "Field (T)")

    def test_the_metadata_keeps_them_where_there_is_no_backup(self) -> None:
        # RotateAxes in the console left no trace of the fields.
        z = xr.DataArray(self.field, dims=("z",), attrs={"units": "T", "long_name": "Field"})
        item_id = self.window.add_stack_to_experiment(_stack(np.zeros((6, 3, 4)), name="loop", z=z))
        WaveConsole(self.window.script_session, mode="igor").push('RotateAxes loop, "XZY"')
        turned = self.window.experiment.get(item_id).stack
        self.assertEqual(turned.y_coords.tolist(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        kept = turned.data_array.attrs[ops.COUNTED_Z_METADATA_KEY]
        self.assertEqual(kept, {"units": "T", "long_name": "Field", "values": self.field})
        # In the program the step back gives them to the layers again.
        item_id = self.window.add_stack_to_experiment(_stack(np.zeros((6, 3, 4)), name="other", z=z))
        self.window.display_experiment_item(item_id)
        self.rotate(item_id, "XZY")
        back = self.rotate(item_id, "XZY")
        self.assertEqual(back.z_coords.tolist(), self.field)
        self.assertNotIn(ops.COUNTED_Z_METADATA_KEY, back.data_array.attrs)

    def test_not_after_another_step(self) -> None:
        # It may have moved the rows that the layers are now.
        stack = _stack(np.zeros((6, 6, 4)), name="loop", z=self.field)
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.rotate(item_id, "XZY")
        self.window.flip_active_stack()
        np.testing.assert_allclose(self.rotate(item_id, "XZY").z_coords, np.arange(6.0))


class AreaOfARescaledImageTests(AppTestCase):
    """A set of areas for the sum rules is where it was drawn, whatever scale
    the images have been given since."""

    WANTED = [[2, 6], [2, 7], [3, 6], [3, 7]]  # rows 2 and 3, columns 6 and 7

    def setUp(self) -> None:
        super().setUp()
        self.ids = [
            self.window.add_stack_to_experiment(fe_stack(sign, name))
            for sign, name in ((1.0, "plus"), (-1.0, "minus"), (0.0, "overview"))
        ]

    def give_scale(self, item_id: str, pixel: float, unit: str) -> None:
        scaled = self.window.experiment.get(item_id).stack.with_linear_axis_ranges(
            x_range=(0.0, 7.0 * pixel), y_range=(0.0, 5.0 * pixel), axis_units={"x": unit, "y": unit}
        )
        self.window.experiment.update_stack(item_id, scaled, update_name=False)

    def pixels(self, area: str) -> list:
        stacks = [self.window.experiment.get(item_id) for item_id in self.ids[:2]]
        return np.argwhere(self.window._sum_rule_area(area, stacks)[0]).tolist()

    def test_an_image_in_pixels_that_has_a_scale_now(self) -> None:
        # 5.6 to 6.6 are pixels, also when the image is in um by now: there
        # they lie beyond its 3.5 um, "The area holds no pixels of plus".
        [area] = self.save_areas(self.ids[2], [(5.6, 1.6, 1.0, 1.0)])
        self.assertEqual(self.pixels(area), self.WANTED)
        self.give_scale(self.ids[2], 0.5, "µm")
        self.assertEqual(self.pixels(area), self.WANTED)

    def test_micrometres_on_stacks_in_nanometres(self) -> None:
        self.give_scale(self.ids[2], 0.5, "µm")
        [area] = self.save_areas(self.ids[2], [(2.8, 0.8, 0.5, 0.5)])
        self.window.experiment.remove(self.ids[2])
        for item_id in self.ids[:2]:
            self.give_scale(item_id, 500.0, "nm")
        self.assertEqual(self.pixels(area), self.WANTED)


if __name__ == "__main__":
    unittest.main()
