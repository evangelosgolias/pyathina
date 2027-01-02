"""Tenth hunt, CE: every command on every kind of data, judged by rules that
must always hold. What broke them, each with values worked out by hand."""

from __future__ import annotations

import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina.drift import MOVED_BY, saved_drift_in
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    angle_period,
    angles_wrap,
    average_stack,
    bin_stack,
    resample_stack,
    reverse_stack,
    rotate_axes,
    rotate_stack,
    select_stack_layers,
)
from pyathina.app_alignment import SAVED_DRIFT_CORRECTIONS_METADATA_KEY
from pyathina.app_subject_menus import SUBJECT_MENUS, Sub
from pyathina.chunks import combine_stacks, swap_z_and_t
from pyathina.drawing import LEGACY_SCALE_BAR_KEY, legacy_key_records
from pyathina.io import load_stack_from_h5, load_stacks_from_files
from pyathina.models import ImageStack
from pyathina.processing import apply_shift
from pyathina.workers import AlignmentWorker
from pyathina.xpsprofile import photon_energy_from_metadata
from tests.main_window_case import MainWindowTestCase
from tests.test_4d import _write_ibw


def image(values, name: str, units: str = "", *, xmld: bool = False, **coords) -> ImageStack:
    """An image, or a stack, whose values have a unit; ``xmld``: the angles
    of an XMLD fit, by the record it writes."""
    values = np.asarray(values, dtype=float)
    array = xr.DataArray(values[np.newaxis] if values.ndim == 2 else values, dims=("z", "y", "x"), coords=coords)
    if units:
        array.attrs["units"] = units
    if xmld:
        array.attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "xmld_map_fit", "output_quantity": "XMLD angle"}]
    return ImageStack.from_xarray(array, name=name)


def flat(value: float, name: str, units: str = "", **options) -> ImageStack:
    return image(np.full((6, 8), float(value)), name, units, **options)


class CommandCase(MainWindowTestCase):
    def add(self, stack: ImageStack) -> str:
        return self.window.add_stack_to_experiment(stack)

    def show(self, item_id: str):
        """The dataset's window, in front."""
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return display

    def made(self, action) -> list:
        """The datasets ``action`` made, without backups."""
        before = {item.item_id for item in self.window.experiment.items()}
        action()
        return [
            item for item in self.window.experiment.items()
            if item.item_id not in before and item.kind != "backup"
        ]

    def said(self) -> str:
        return self.window.statusBar().currentMessage()

    def add_layers(self, target: ImageStack, *others: ImageStack, insert: bool = False) -> ImageStack:
        """``others`` appended to a new dataset ``target``, or inserted."""
        target_id, ids = self.add(target), [self.add(other) for other in others]
        self.show(target_id)
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids):
            self.window.insert_selected_images() if insert else self.window.append_selected_images()
        return self.window.experiment.get(target_id).stack


class UnitOfAStackTests(CommandCase):
    """CE1: Make stack forgot the unit of the values, so the angles of maps
    were averaged, binned and turned as plain numbers: the axes 88° and -88°,
    which are 4° apart, gave 0° in place of 90°."""

    def make_stack(self, *stacks: ImageStack) -> ImageStack:
        ids = [self.add(stack) for stack in stacks]
        [item] = self.made(lambda: self.window.make_stack_from_selected(ids))
        return item.stack

    def test_a_stack_of_angle_maps_is_one(self) -> None:
        for kind, stacks, period, mean in (
            ("axes", (flat(88, "a", "degrees", xmld=True), flat(-88, "b", "degrees", xmld=True)), 180.0, 90.0),
            ("directions", (flat(179, "c", "deg"), flat(-179, "d", "°")), 360.0, 180.0),
            ("radians", (flat(3.0, "e", "rad"), flat(-3.0, "f", "rad")), 2 * np.pi, np.pi),
        ):
            with self.subTest(kind):
                stack = self.make_stack(*stacks)
                self.assertEqual(stack.data_array.attrs["units"], stacks[0].data_array.attrs["units"])
                self.assertAlmostEqual(angle_period(stack), period)
                self.assertRegex(self.said(), r"^Created ath_stack\S* with 2 frame\(s\)\.$")
                # Half way between two angles beside the wrap: on it.
                np.testing.assert_allclose(np.abs(average_stack(stack).data), mean)
                np.testing.assert_allclose(np.abs(bin_stack(stack, (2, 2, 2), source_name="").data), mean)
                # A stack of it and a stack, too.
                again = self.make_stack(stack, stacks[0])
                self.assertAlmostEqual(angle_period(again), period)

    def test_a_transient_stack_and_the_average_from_the_menu(self) -> None:
        ids = [self.add(flat(value, f"T{value}", "degrees", xmld=True)) for value in (88, -88)]
        [stack] = self.made(lambda: self.window.make_transient_stack_from_selected(ids))
        self.assertEqual(self.said(), "Created transient ath_tr_stack with 2 frame(s).")
        self.show(stack.item_id)
        [average] = self.made(self.window.average_active_stack)
        np.testing.assert_allclose(np.abs(average.stack.data), 90.0)
        self.assertIn("a map of angles: circular means over 180°", self.said())

    def test_unlike_maps_have_no_common_unit(self) -> None:
        axes, directions = flat(88, "axes", "deg", xmld=True), flat(88, "directions", "deg")
        for stacks, why in (
            ((axes, directions), "it mixes XMLD angles (axes) with other angles (directions)"),
            ((directions, axes), "it mixes XMLD angles (axes) with other angles (directions)"),
            ((directions, flat(1.5, "rad", "rad")), "its images are in deg, rad"),
            ((directions, flat(700, "counts", "counts")), "its images are in deg, counts"),
            ((flat(1, "none"), directions), "only some of its images have one (deg)"),
        ):
            with self.subTest(why):
                stack = self.make_stack(*stacks)
                self.assertNotIn("units", stack.data_array.attrs)
                self.assertIsNone(angle_period(stack))
                self.assertRegex(self.said(), r"^Created ath_stack\S* with 2 frame\(s\), without a unit: ")
                self.assertTrue(self.said().endswith(f": {why}."), self.said())

    def test_other_data_as_before(self) -> None:
        counts = self.make_stack(flat(500, "a", "counts"), flat(700, "b", "counts"))
        self.assertEqual(counts.data_array.attrs["units"], "counts")
        np.testing.assert_allclose(average_stack(counts).data, 600.0)
        plain = self.make_stack(flat(500, "c"), flat(700, "d"))
        self.assertNotIn("units", plain.data_array.attrs)
        self.assertNotIn("unit", self.said())

    def test_append_insert_and_combine_ask_the_added_images(self) -> None:
        def combined(*stacks: ImageStack) -> ImageStack:
            with patch("pyathina.app_chunks.CombineChunksDialog") as dialog:
                dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
                dialog.return_value.settings.return_value = {
                    "name": "four", "start": 0.0, "step": 1.0, "units": "s", "label": "t"
                }
                ids = [self.add(stack) for stack in stacks]
                [item] = self.made(lambda: self.window.combine_stacks_to_4d(ids))
            return item.full_stack

        directions, radians = flat(88, "directions", "deg"), flat(1.5, "radians", "rad")
        axes, plain = flat(88, "axes", "deg", xmld=True), flat(1, "plain")
        for join, says in (
            (self.add_layers, ", which has no unit now: "),
            (lambda *stacks: self.add_layers(*stacks, insert=True), ", which has no unit now: "),
            (combined, ", without a unit: "),
        ):
            # 1.5 rad is not 1.5 degrees; and 88° + 180° is another direction,
            # but the same axis.
            for stacks, why in (((directions, radians), "deg, rad."), ((axes, directions), "(directions).")):
                self.assertNotIn("units", join(*stacks).data_array.attrs)
                self.assertIn(says, self.said())
                self.assertTrue(self.said().endswith(why), self.said())
            # The stack's own unit stays when the others say nothing else.
            for stacks in ((directions, directions), (axes, axes), (directions, plain)):
                self.assertEqual(join(*stacks).data_array.attrs["units"], "deg")
                self.assertNotIn("unit", self.said())
            self.assertNotIn("units", join(plain, directions).data_array.attrs)
            self.assertNotIn("unit", self.said())

    def test_files_loaded_as_one_stack(self) -> None:
        # Igor waves with a data unit (SetScale d 0, 0, "deg", wave).
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, value, unit in (("a", 179.0, b"deg"), ("b", -179.0, b"deg"), ("c", 3.0, b"rad")):
                path = Path(folder) / f"{name}.ibw"
                _write_ibw(path, np.full((8, 6), value), sf_a=(1.0, 1.0, 1.0, 1.0), sf_b=(0.0,) * 4, units=("um", "um"))
                content = bytearray(path.read_bytes())
                content[64 + 148:64 + 151] = unit  # dataUnits of the wave's header
                path.write_bytes(content)
                paths.append(path)
            stack = load_stacks_from_files(paths[:2])
            self.assertEqual(stack.data_array.attrs["units"], "deg")
            np.testing.assert_allclose(np.abs(average_stack(stack).data), 180.0, atol=1e-4)
            self.assertNotIn("units", load_stacks_from_files(paths).data_array.attrs)

    def test_a_saved_plane_profile_keeps_it(self) -> None:
        # Layers of 88° and -88° (axes), of 179° and -179°, of counts: the
        # plane has a row for each layer, and two rows binned are their mean.
        for units, xmld, layers, mean in (
            ("degrees", True, (88.0, -88.0), 90.0), ("deg", False, (179.0, -179.0), 180.0),
            ("counts", False, (100.0, 300.0), 200.0), ("", False, (1.0, 3.0), 2.0),
        ):
            values = np.array(layers)[:, None, None] * np.ones((2, 12, 14))
            item_id = self.add(image(values, "source", units, xmld=xmld))
            display = self.show(item_id)
            display.viewer._set_line_roi_points(QPointF(2.0, 6.0), QPointF(11.0, 6.0))
            display.viewer.set_line_profile_defined(True)
            self.window.plot_line_slice(source_display=display)
            self.window.open_slice_viewer()
            viewer = self.window.slice_viewer_windows[item_id]
            viewer.draw_line("z", (2.0, 6.0), (11.0, 6.0))
            for window, save in (
                ("plane profile", self.window.save_plane_profile), ("Slice Viewer", lambda: viewer.save_profile("plane"))
            ):
                with self.subTest(window, units=units):
                    [saved] = self.made(save)
                    self.assertEqual(saved.kind, "plane profile")
                    self.assertEqual(saved.stack.data_array.attrs.get("units", ""), units)
                    np.testing.assert_allclose(saved.stack.data[0, :, 0], layers)
                    np.testing.assert_allclose(np.abs(bin_stack(saved.stack, (1, 2, 1), source_name="").data), mean)
            viewer.close()

    def test_the_arrows_on_a_stack_of_axes_have_no_head(self) -> None:
        # θ and θ + 180° are one axis: a period of 180° (it was 360°).
        for xmld, period in ((True, 180), (False, 360)):
            stack = self.make_stack(*(image(np.full((32, 40), 30.0), f"m{i}", "deg", xmld=xmld) for i in range(2)))
            item_id = next(item.item_id for item in self.window.experiment.items() if item.stack is stack)
            display = self.show(item_id)
            self.window.open_arrow_map_dialog()
            dialog = self.window._arrow_map_dialogs[self.window._display_key_for_window(display)]
            self.assertEqual(dialog.settings().period, period)
            dialog.close()


class SpectraJoinedToAnImageTests(CommandCase):
    """CE2: Data > Concatenate… of spectra saved in athina lost their
    energies. A saved Z profile's axis is called z, not x, and the new
    image's x axis was sought by that name: it ran 0, 1, 2… in pixels, and
    the first energy stood on the layer."""

    # The names of the axes of saved curves: a Z and a t profile, a line
    # profile, a histogram of angles, a wave of the console.
    AXES = ("z", "t", "distance", "angle", "x")

    def setUp(self) -> None:
        super().setUp()
        self.igor = self.window._console_window().run_igor_command

    def curve(self, name: str, axis: str, places) -> None:
        places = np.asarray(places, dtype=float)
        attrs = {"units": "eV", "long_name": "Photon energy"}
        values = np.arange(float(places.size)) + 10.0 * len(self.window.experiment.items())
        self.window.experiment.add_profile(
            xr.DataArray(values, dims=(axis,), coords={axis: xr.DataArray(places, dims=(axis,), attrs=attrs)}),
            name=name, kind="profile",
        )

    def axes(self, name: str) -> dict[str, tuple[list[float], str]]:
        stack = next(item.stack for item in self.window.experiment.items() if item.name == name)
        return {
            axis: (np.asarray(stack.data_array.coords[axis].values).tolist(), stack.axis_units(axis)) for axis in "xyz"
        }

    def test_the_rows_are_the_energies(self) -> None:
        even, uneven = [700.0, 705.0, 710.0, 715.0, 720.0, 725.0], [700.0, 706.0, 707.0, 707.5, 712.0, 725.0]
        for axis in self.AXES:
            for kind, energies in (("even", even), ("uneven", uneven)):
                with self.subTest(axis=axis, energies=kind):
                    names = [f"{axis}_{kind}_{letter}" for letter in "ab"]
                    for name in names:
                        self.curve(name, axis, energies)
                    curves = [item.profile.values for item in self.window.experiment.items()[-2:]]
                    self.igor(f"Concatenate/O {{{names[0]}, {names[1]}}}, joined")
                    self.igor(f"Duplicate/O {names[0]}, wide; Redimension/N=(6,2) wide")
                    self.igor(f"Duplicate/O {names[0]}, more; InsertPoints/M=1 1, 1, more")
                    # As waves made with Make, whose axis is called x.
                    right = {"x": (energies, "eV"), "y": ([0.0, 1.0], "px"), "z": ([0.0], "index")}
                    for result in ("joined", "wide", "more"):
                        self.assertEqual(self.axes(result), right, result)
                    joined = next(item.stack for item in self.window.experiment.items() if item.name == "joined")
                    np.testing.assert_array_equal(joined.data[0], curves)

    def test_a_cut_curve_keeps_its_own_axis(self) -> None:
        self.curve("spectrum", "z", [700.0, 705.0, 710.0, 715.0])
        self.igor("Redimension/N=3 spectrum")
        profile = self.window.experiment.items()[-1].profile
        self.assertEqual(profile.dims, ("z",))
        np.testing.assert_array_equal(profile.coords["z"], [700.0, 705.0, 710.0])


def vortex(dy: float = 0.0, dx: float = 0.0) -> np.ndarray:
    """A map of directions that go once round a point, in degrees, drifted by
    (dy, dx): a border between -180° and 180° runs left of the point."""
    rows, columns = np.mgrid[:48, :56]
    return np.degrees(np.arctan2(rows - dy - 23.3, columns - dx - 27.3))


def nearest_pixels(image: np.ndarray, matrix) -> tuple[np.ndarray, np.ndarray]:
    """By hand: ``image`` moved by ``matrix``, which tells where each pixel
    comes from; the pixel nearest to there (beyond the image that at its
    edge). And where it is no matter of rounding which one that is."""
    rows, columns = np.indices(image.shape)
    x, y, _one = np.tensordot(np.asarray(matrix, dtype=float), [columns, rows, np.ones(image.shape)], axes=1)
    places = [
        np.clip(np.floor(at + 0.5).astype(int), 0, size - 1) for at, size in zip((y, x), image.shape)
    ]
    return image[tuple(places)], np.all([np.abs(at % 1.0 - 0.5) > 0.01 for at in (y, x)], axis=0)


def by_shift(dy: float, dx: float) -> np.ndarray:
    return np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]])


class DriftOfAnglesTests(CommandCase):
    """CE3: a drift correction by parts of a pixel interpolated the numbers
    of a map of angles: 0° between 179° and -179°, a line of wrong angles
    along every such border. Each pixel takes its nearest pixel's angle now,
    as Rotate and Resampling do; the shifts found and saved stay as they
    are."""

    DRIFT = ((0.0, 0.0), (0.6, 1.3), (1.2, 2.7))
    NOTE = " (a map of angles: each pixel its nearest pixel's angle)."

    def assert_nearest(self, moved, images, matrices) -> None:
        for layer, (got, image, matrix) in enumerate(zip(moved, images, matrices)):
            wanted, sure = nearest_pixels(image, matrix)
            self.assertGreater(sure.mean(), 0.9)
            np.testing.assert_array_equal(got[sure], wanted[sure], f"layer {layer}")
            self.assertTrue(np.isin(got, image).all())

    def stack(self, name: str, units: str = "deg") -> tuple[str, np.ndarray]:
        data = np.stack([vortex(*drift) for drift in self.DRIFT])
        return self.add(image(data, name, units)), data

    def saved_drift(self, matrices, method: str) -> str:
        """A dataset with these saved corrections, selected in the browser."""
        source = ImageStack(np.zeros((len(matrices), 48, 56)), name="corrections")
        source.data_array.attrs[SAVED_DRIFT_CORRECTIONS_METADATA_KEY] = {
            "version": 2, "method": method, "source_shape": [len(matrices), 48, 56],
            "shifts_yx": [[-matrix[1, 2], -matrix[0, 2]] for matrix in matrices],
            "transforms": np.asarray(matrices).tolist(), "models": ["translation"] * len(matrices),
        }
        source_id = self.add(source)
        self.window.workspace.reveal_node("dataset", source_id)
        self.app.processEvents()
        return source_id

    def test_apply_saved(self) -> None:
        turn = np.eye(3)
        turn[:2, :2] = [[np.cos(0.05), -np.sin(0.05)], [np.sin(0.05), np.cos(0.05)]]
        matrices = [np.eye(3), by_shift(-0.6, -1.3), turn]
        for method in ("correlation", "image_registration"):  # shifted, or warped
            with self.subTest(method):
                target_id, data = self.stack(f"angles_{method}")
                self.show(target_id)
                self.saved_drift(matrices, method)
                self.window.processing.btn_apply_saved_drift.click()
                item = self.window.experiment.get(target_id)
                self.assert_nearest(item.stack.data, data, matrices)
                self.assertTrue(self.said().endswith(f" to angles_{method}{self.NOTE}"), self.said())
                np.testing.assert_array_equal(item.stack.data[0], data[0])
                record = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
                self.assertEqual(record["interpolation_order"], 0)
                np.testing.assert_allclose(record["shifts_yx"][1], (-0.6, -1.3))

    def test_by_hand(self) -> None:
        item_id, data = self.stack("angles")
        display = self.show(item_id)
        self.window.set_manual_drift_enabled(True)

        def layers():
            return self.window.experiment.get(item_id).stack.data

        def move(start, end, action) -> np.ndarray:
            """The feature at ``start`` (x, y) is brought to ``end``."""
            before = np.array(layers())
            display.viewer.set_crosshair_position(*end)
            self.window.set_manual_drift_anchor()
            display.viewer.set_crosshair_position(*start)
            action()
            return before

        display.set_frame(1)
        before = move((28.6, 23.9), (27.3, 23.3), self.window.drift_current_image_manually)
        self.assert_nearest(layers(), before, [np.eye(3), by_shift(-0.6, -1.3), np.eye(3)])
        self.assertEqual(self.said(), "Drift corrected" + self.NOTE)
        saved = self.window.experiment.get(item_id).stack.data_array.attrs["alignment_shifts"]
        np.testing.assert_allclose(saved, [[0, 0], [-0.6, -1.3], [0, 0]], atol=1e-6)

        before = move((28.6, 23.9), (27.3, 23.3), self.window.cascade_manual_drift)
        self.assert_nearest(layers(), before, [np.eye(3), by_shift(-0.6, -1.3), by_shift(-0.6, -1.3)])

        self.window.save_global_drift_reference()
        display.viewer.set_crosshair_position(29.7, 23.7)
        before = np.array(layers())
        dx, dy = np.array(self.window._global_drift_reference["point_physical"]) - (29.7, 23.7)
        self.window.drift_wrt_global_reference()
        self.assert_nearest(layers()[1:2], before[1:2], [by_shift(dy, dx)])
        self.assertRegex(self.said(), r"^Drifted .* relative to the global reference \(a map of angles: ")

        display.set_frame(0)
        display.viewer.set_crosshair_position(20.0, 20.0)
        self.window.linear_manual_drift()
        display.set_frame(2)
        display.viewer.set_crosshair_position(22.4, 21.4)
        before = np.array(layers())
        self.window.linear_manual_drift()
        self.assert_nearest(layers(), before, [np.eye(3), by_shift(-0.7, -1.2), by_shift(-1.4, -2.4)])
        self.assertEqual(self.said(), "Linear drift correction applied" + self.NOTE)

    def test_a_partner_goes_where_the_map_went(self) -> None:
        # Twice 0.6 pixels are two whole ones on a map, and were saved as 1.2: the partner went one.
        for actions in ("by hand", "apply saved"):
            with self.subTest(actions):
                first, data = self.stack(f"first {actions}")
                second, _data = self.stack(f"second {actions}")
                display = self.show(first)
                for _ in range(2):
                    if actions == "by hand":
                        self.assertTrue(self.window._apply_manual_drift_shifts(
                            self.window.experiment.get(first), display, {1: (0.6, -0.4)}, operation="manual_drift_image",
                            details={}, crosshair_target=(0.0, 0.0),
                        ))
                    else:
                        self.saved_drift([np.eye(3), by_shift(0.6, -0.4), np.eye(3)], "correlation")
                        self.window._set_active_window(first)
                        self.window.processing.btn_apply_saved_drift.click()
                moved = np.array(self.window.experiment.get(first).stack.data)
                np.testing.assert_array_equal(moved[1, 2:], data[1, :-2])
                self.show(second)
                self.window.workspace.select_datasets([first])
                self.window.apply_selected_saved_drift()
                np.testing.assert_array_equal(self.window.experiment.get(second).stack.data, moved)
                # Images are interpolated: by the shift itself, after the whole pixel of the first time.
                images_id, images = self.stack(f"images {actions}", "counts")
                self.show(images_id)
                self.window.workspace.select_datasets([first])
                self.window.apply_selected_saved_drift()
                np.testing.assert_allclose(
                    self.window.experiment.get(images_id).stack.data[1], apply_shift(images[1], (1.6, -0.4)), atol=1e-4
                )
                self.assertNotIn(MOVED_BY, self.window._saved_drift_metadata(self.window.experiment.get(images_id)))
                # Whole pixels: as far as the map.
                images_id, images = self.stack(f"whole {actions}", "counts")
                self.show(images_id)
                self.window.processing.chk_whole_pixels.setChecked(True)
                self.window.workspace.select_datasets([first])
                self.window.apply_selected_saved_drift()
                self.window.processing.chk_whole_pixels.setChecked(False)
                np.testing.assert_array_equal(self.window.experiment.get(images_id).stack.data[1, 2:], images[1, :-2])

    def test_whole_pixels_and_other_data_as_before(self) -> None:
        plain_id, data = self.stack("counts", "counts")
        display = self.show(plain_id)
        self.window.set_manual_drift_enabled(True)
        display.viewer.set_crosshair_position(20.0, 20.0)
        self.window.set_manual_drift_anchor()
        display.viewer.set_crosshair_position(20.5, 20.0)
        self.window.drift_current_image_manually()
        moved = self.window.experiment.get(plain_id).stack.data[0]
        np.testing.assert_allclose(moved[:, 1:-1], (data[0, :, 1:-1] + data[0, :, 2:]) / 2)  # half a pixel
        self.assertNotIn("angles", self.said())

        self.window.processing.chk_whole_pixels.setChecked(True)
        angles_id, data = self.stack("angles")
        self.show(angles_id)
        self.saved_drift([by_shift(-0.6, -1.3)] * 3, "correlation")
        self.window.processing.btn_apply_saved_drift.click()
        np.testing.assert_array_equal(
            self.window.experiment.get(angles_id).stack.data[:, :-1, :-1], data[:, 1:, 1:]
        )
        self.assertNotIn("angles:", self.said())

    def test_phases_far_from_the_wrap_are_interpolated(self) -> None:
        # The phase of a thin object, within ±0.4 rad: its two images drifted
        # by half a pixel differed more after Drift with nearest pixels than
        # before it. As the same numbers without a unit.
        rows, columns = np.mgrid[:48, :56]
        spots = ((14, 12, 0.4), (30, 20, -0.35), (20, 38, 0.3), (38, 42, -0.4), (9, 27, 0.25), (35, 9, 0.2))
        images = [
            sum(
                height * np.exp(-((rows - dy - row) ** 2 + (columns - dx - column) ** 2) / 18.0)
                for row, column, height in spots
            )
            for dy, dx in ((0.0, 0.0), (0.5, 0.4))
        ]
        results = {}
        for units in ("rad", ""):
            made = []
            for name, action in (
                ("saved", self.window.processing.btn_apply_saved_drift.click), ("drift", self.window.processing.btn_align.click)
            ):
                item_id = self.add(image(np.stack(images), f"{name}_{units}", units))
                self.show(item_id)
                if name == "saved":
                    self.saved_drift([np.eye(3), by_shift(-0.5, -0.4)], "correlation")
                action()
                self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))
                self.assertNotIn("angle", self.said())
                made.append(np.array(self.window.experiment.get(item_id).stack.data))
            results[units] = made
        for with_unit, without in zip(results["rad"], results[""]):
            np.testing.assert_array_equal(with_unit, without)
            inside = with_unit[:, 3:-3, 3:-3]
            # A seventh is left of linear interpolation, all of it of nearest pixels.
            self.assertLess(np.std(inside[1] - inside[0]), 0.3 * np.std(images[1] - images[0]))

    def test_which_maps_wrap(self) -> None:
        def wraps(first: float, second: float, units: str, **options) -> bool:
            values = np.full((3, 6, 8), float(first))
            values[2, :, 4:] = second
            return angles_wrap(image(values, "map", units, **options))

        self.assertTrue(wraps(179, -179, "deg"))
        self.assertTrue(wraps(3.0, -3.0, "rad"))
        self.assertFalse(wraps(80, -80, "deg"))  # 160° apart, through 0°
        self.assertTrue(wraps(80, -80, "deg", xmld=True))  # axes: 20° apart, through 90°
        self.assertFalse(wraps(40, -40, "deg", xmld=True))
        self.assertFalse(wraps(3.0, -3.0, ""))
        self.assertFalse(wraps(np.nan, 1.0, "rad"))
        self.assertFalse(wraps(0.0, 20.0, "rad"))  # an unwrapped phase
        diagonal = np.zeros((6, 8))
        diagonal[2, 3], diagonal[3, 4] = 100.0, -100.0
        self.assertTrue(angles_wrap(image(diagonal, "diagonal", "deg")))
        self.assertTrue(angles_wrap(image([[179.0, -179.0]], "row", "deg")))
        self.assertFalse(angles_wrap(image([[179.0]], "point", "deg")))

    def test_drift_of_the_maps_themselves(self) -> None:
        # One chunk after the other, with All chunks.
        data = np.stack([vortex(*drift) for drift in self.DRIFT])
        four = xr.DataArray(np.stack([data, data[::-1]]), dims=("t", "z", "y", "x"), attrs={"units": "deg"})
        three_id, four_id = self.add(image(data, "three", "deg")), self.add(ImageStack.from_xarray(four, name="four"))
        self.window.set_item_all_chunks(four_id, True)
        for item_id in (three_id, four_id):
            self.show(item_id)
            self.window.processing.btn_align.click()
            self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))
            stack = self.window.experiment.get(item_id).full_stack
            record = stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            chunks = [(stack.data, record["shifts_yx"], data)] if item_id == three_id else zip(
                stack.data, record["chunk_shifts_yx"], four.values
            )
            for moved, shifts, images in chunks:
                self.assertTrue(np.any(np.abs(np.asarray(shifts) % 1.0 - 0.5) < 0.45))  # parts of a pixel
                self.assert_nearest(moved, images, [by_shift(*shift) for shift in shifts])
            # On these small, smooth maps a shift can be half a pixel off, and
            # the message may name such a layer in between.
            said = self.said()
            self.assertTrue(said.startswith("Drift correction finished"), said)
            self.assertTrue(said.endswith("A map of angles: each pixel gets its nearest pixel's angle."), said)
            self.assertEqual(record["interpolation_order"], 0)
            if item_id == three_id:  # both are saved: what was found, and the whole pixels that this came to
                saved = saved_drift_in(stack.data_array.attrs, stack.data.shape)
                np.testing.assert_allclose(saved["shifts_yx"], record["shifts_yx"])
                whole = np.ceil(np.subtract(record["shifts_yx"], 0.5))
                np.testing.assert_array_equal(saved[MOVED_BY], [by_shift(*shift) for shift in whole])

    def test_numbered_domains_take_the_nearest_pixel(self) -> None:
        # Between 0 (none) and 2 (positive) no 1, a negative domain, appears.
        values = np.zeros((3, 48, 64))
        for layer, (dy, dx) in enumerate(((0, 0), (1, 2), (2, 5))):
            values[layer, 12 + dy : 30 + dy, 14 + dx : 40 + dx] = 2.0
        numbers = image(values, "domains", "")
        numbers.data_array.attrs["DomainSegmentation"] = {"method": "manual"}
        item_id = self.add(numbers)
        display = self.show(item_id)
        self.window.set_manual_drift_enabled(True)
        display.set_frame(1)
        display.viewer.set_crosshair_position(27.5, 23.4)
        self.window.set_manual_drift_anchor()
        display.viewer.set_crosshair_position(28.0, 23.9)
        self.window.drift_current_image_manually()
        self.assertEqual(self.said(), "Drift corrected (a map of numbers: each pixel its nearest pixel's number).")
        self.assertEqual(np.unique(self.window.experiment.get(item_id).stack.data).tolist(), [0.0, 2.0])

        self.window.processing.btn_align.click()
        self.assertTrue(self._wait_until(lambda: not self.window._alignment_running))
        self.assertEqual(
            self.said(), "Drift correction finished. A map of numbers: each pixel gets its nearest pixel's number."
        )
        self.assertEqual(np.unique(self.window.experiment.get(item_id).stack.data).tolist(), [0.0, 2.0])

    def test_every_method_of_the_worker(self) -> None:
        images = np.stack([vortex(*drift) for drift in self.DRIFT])
        images[1, 5:9, 30:33] = np.nan  # a gap stays as large as it is
        for options in (
            {"method": "phase_correlation"}, {"method": "correlation", "reference_mode": "frame_to_frame_cumulative"},
            {"method": "correlation", "rois": [(4, 4, 40, 36), (12, 8, 40, 36)]},
            {"method": "image_registration", "allow_rotation": True},
            {"method": "feature_registration", "reference_mode": "frame_to_frame_cumulative", "num_workers": 2},
        ):
            with self.subTest(**options):
                worker = AlignmentWorker(
                    stack=images, reference_index=0, roi=None, upsample_factor=10, nearest_pixels=True, **options
                )
                results = []
                worker.finished.connect(lambda *result: results.append(result))
                worker.run()
                [(moved, _shifts, matrices, _models)] = results
                self.assertTrue(np.any(np.abs(np.asarray(matrices)[:, :2, 2] % 1.0 - 0.5) < 0.45))
                for got, source, matrix in zip(moved, images, matrices):
                    wanted, sure = nearest_pixels(source, matrix)
                    np.testing.assert_array_equal(got[sure], wanted[sure])


class AverageWithoutEmptyLayersTests(CommandCase):
    """CE4: one layer without any value (the XMCD of two dark images) left
    the average of a stack without any, and Average and Delete Stack deleted
    the stack all the same."""

    def setUp(self) -> None:
        super().setUp()
        question = patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes)
        self.asked = question.start()
        self.addCleanup(question.stop)

    def layers(self, values, name: str = "xmcd", units: str = "", **options) -> str:
        data = np.array(values, dtype=float)[:, None, None] * np.ones((len(values), 6, 8))
        return self.add(image(data, name, units, **options))

    def test_it_is_left_out_and_named(self) -> None:
        for command in (self.window.average_active_stack, self.window.average_and_delete_active_stack):
            z = xr.DataArray([700.0, 701.0, 702.0, 703.0, 706.0], dims=("z",), attrs={"units": "eV"})
            item_id = self.layers((1, 2, np.nan, 4, 5), z=z)
            stack = self.window.experiment.get(item_id).stack
            stack.data[1, 3, 4] = np.nan  # a gap in one layer: the average has none there, as before
            self.show(item_id)
            [average] = self.made(command)
            wanted = np.full((6, 8), 3.0)  # (1 + 2 + 4 + 5) / 4
            wanted[3, 4] = np.nan
            np.testing.assert_array_equal(average.stack.data[0], wanted)
            np.testing.assert_allclose(average.stack.z_coords, 702.5)  # (700 + 701 + 703 + 706) / 4
            record = average.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(record["source_layers"], [0, 1, 3, 4])
            self.assertEqual(record["source_layer_names"], [f"xmcd[{layer}]" for layer in (0, 1, 3, 4)])
            deleted = command == self.window.average_and_delete_active_stack
            self.assertEqual(self.said(), (
                "Averaged xmcd as xmcd_avg_0 and deleted the stack; layer 2 has no values." if deleted
                else "Averaged 4 layer(s) as xmcd_avg; layer 2 has no values."
            ))
            self.assertEqual(self.window.experiment.get(item_id) is None, deleted)
            if not deleted:
                self.window.experiment.remove(item_id)

    def test_xmcd_within_a_stack_names_it(self) -> None:
        # The result had no value anywhere, and the status bar said nothing.
        window = self.window
        with patch("PyQt6.QtWidgets.QInputDialog.getInt", return_value=(2, True)):
            for values, command in (
                ((1, np.nan, 3, 4), window.calculate_split_stack_xmcd), ((1, np.nan, 3, 4), window.calculate_random_sample_xmcd),
                ((1, np.nan, 3, 4), window.calculate_xmcd_combinations), ((1, np.nan), window.calculate_selected_xmcd),
            ):
                self.show(self.layers(values))
                [result] = self.made(command)
                self.assertTrue(np.isnan(result.stack.data[0]).all())
                self.assertIn("; layer 1 has no values.", self.said())
            self.show(self.layers((1, 2, 3, 4)))
            self.made(window.calculate_split_stack_xmcd)
            self.assertNotIn("no values", self.said())
            # A layer that the random sample did not take leaves the result as it is.
            self.show(self.layers((1, np.nan, 3, 4, 5, 6)))
            with patch("pyathina.app_xmcd.random_sample_xmcd_indices", return_value=([0, 2], [3, 5], 7)):
                [result] = self.made(window.calculate_random_sample_xmcd)
            np.testing.assert_allclose(result.stack.data[0], (2 - 5) / (2 + 5))
            self.assertNotIn("no values", self.said())
            self.show(self.layers((1, np.nan, 3, 4, 5, 6)))
            with patch("pyathina.app_xmcd.random_sample_xmcd_indices", return_value=([0, 2], [1, 5], 7)):
                self.made(window.calculate_random_sample_xmcd)
            self.assertIn("; layer 1 has no values.", self.said())

    def test_nothing_is_made_or_deleted_for_an_average_without_values(self) -> None:
        apart = np.full((2, 6, 8), np.nan)
        apart[0, :3], apart[1, 3:] = 1.0, 2.0  # no pixel has a value in both
        for name, data in (("empty", np.full((3, 6, 8), np.nan)), ("apart", apart)):
            item_id = self.add(image(data, name))
            self.window._create_backup(item_id)
            self.show(item_id)
            self.assertEqual(self.made(self.window.average_active_stack), [])
            self.assertEqual(self.said(), f"{name} was not averaged: the average would have no values.")
            self.assertEqual(self.made(self.window.average_and_delete_active_stack), [])
            self.assertEqual(
                self.said(), f"{name} was not averaged and not deleted: the average would have no values."
            )
            np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, data)
            self.assertIsNotNone(self.window.experiment.backup_for(item_id))
            self.assertIn(item_id, self.window.stack_display_windows)

    def test_every_chunk_leaves_out_its_own(self) -> None:
        values = np.array([[1.0, 2.0, 3.0], [10.0, np.nan, 30.0]])[:, :, None, None] * np.ones((2, 3, 6, 8))
        four = ImageStack.from_xarray(xr.DataArray(values, dims=("t", "z", "y", "x")), name="four")
        item_id = self.add(four)
        self.show(item_id)
        [first] = self.made(self.window.average_active_stack)  # the chunk shown
        np.testing.assert_array_equal(first.stack.data, np.full((1, 6, 8), 2.0))
        self.assertEqual(self.said(), "Averaged 3 layer(s) as four_avg.")
        self.window.set_item_all_chunks(item_id, True)
        [every] = self.made(self.window.average_active_stack)
        self.assertEqual(self.said(), "Averaged 3 layer(s) as four_avg_0; layer 1 of chunk 1 has no values.")
        [last] = self.made(self.window.average_and_delete_active_stack)
        for average in (every, last):
            np.testing.assert_array_equal(average.full_stack.data[:, 0, 0, 0], [2.0, 20.0])
        self.assertIsNone(self.window.experiment.get(item_id))

        # A chunk without any average: the 4D data stay.
        values[1] = np.nan
        item_id = self.add(ImageStack.from_xarray(xr.DataArray(values, dims=("t", "z", "y", "x")), name="half"))
        self.show(item_id)
        self.assertEqual(self.made(self.window.average_and_delete_active_stack), [])
        self.assertEqual(
            self.said(), "half was not averaged and not deleted: the average of chunk 1 would have no values."
        )
        self.assertIsNotNone(self.window.experiment.get(item_id))

    def test_axes_and_full_stacks_as_before(self) -> None:
        item_id = self.layers((88, np.nan, -88), "axes", "deg", xmld=True)
        self.show(item_id)
        [average] = self.made(self.window.average_active_stack)
        np.testing.assert_allclose(np.abs(average.stack.data), 90.0)
        self.assertEqual(
            self.said(),
            "Averaged 2 layer(s) as axes_avg; a map of angles: circular means over 180°; layer 1 has no values.",
        )
        data = np.random.default_rng(3).random((4, 6, 8)).astype(np.float32)
        item_id = self.add(ImageStack(data, name="full"))
        self.show(item_id)
        [average] = self.made(self.window.average_active_stack)
        np.testing.assert_array_equal(average.stack.data[0], np.mean(data, axis=0, dtype=np.float64))
        self.assertEqual(self.said(), "Averaged 4 layer(s) as full_avg.")


def with_values(name: str, energies, exposures, *, alone: bool = False, **attrs) -> ImageStack:
    """A stack with a photon energy (from an array of an HDF5 file) and an
    exposure (as DAT files bring it) for every layer; ``alone``: one image,
    whose file has one of each."""
    stack = ImageStack(np.arange(float(len(energies)))[:, None, None] * np.ones((len(energies), 6, 8)), name=name)
    frames = [{"value": value, "units": "s", "source": 1} for value in exposures]
    stack.data_array.attrs.update({
        "Camera Exposure": frames[0] if alone else {"value": list(exposures), "units": "s", "per_frame": frames},
        "FOV": {"value": 25.0, "units": "µm"},
        "user_metadata": {"Photon Energy": {
            "path": "/entry/hv", "value": energies[0] if alone else list(energies), "units": "eV"
        }},
        **attrs,
    })
    return stack


class ValuesOfTheLayersTests(CommandCase):
    """CE5: what is recorded of each layer (exposure, photon energy, start
    voltage…) stayed as it was when images were added or the layers became
    others: the layers were then given the values of other images."""

    DRIFT = {"alignment_shifts": np.zeros((4, 2)), SAVED_DRIFT_CORRECTIONS_METADATA_KEY: {
        "version": 2, "source_shape": [4, 6, 8], "shifts_yx": [[0, 0]] * 4,
        "transforms": [np.eye(3).tolist()] * 4, "models": ["translation"] * 4,
    }}

    def a_stack(self, name: str = "A", **attrs) -> ImageStack:
        return with_values(name, [100.0, 110.0, 120.0, 130.0], [1.0, 2.0, 3.0, 4.0], **attrs)

    def b_stack(self) -> ImageStack:
        return with_values("B", [400.0, 410.0], [30.0, 31.0])

    def of_layers(self, stack: ImageStack) -> tuple[list, list]:
        """The photon energy an XPS profile takes for each layer, and the
        exposures recorded."""
        attrs, count = stack.data_array.attrs, stack.n_images
        energies = [photon_energy_from_metadata(attrs, (layer, count)) for layer in range(count)]
        return energies, attrs.get("Camera Exposure", {}).get("value")

    def test_images_added_bring_their_own(self) -> None:
        a, b = self.a_stack(**self.DRIFT), self.b_stack()
        inserted = self.add_layers(a, b, insert=True)
        self.assertEqual(self.of_layers(inserted), (
            [400.0, 410.0, 100.0, 110.0, 120.0, 130.0], [30.0, 31.0, 1.0, 2.0, 3.0, 4.0]
        ))
        appended = self.add_layers(a, b, ImageStack(np.zeros((1, 6, 8)), name="C"))
        self.assertEqual(self.of_layers(appended), (
            [100.0, 110.0, 120.0, 130.0, 400.0, 410.0, None], [1.0, 2.0, 3.0, 4.0, 30.0, 31.0, None]
        ))
        for stack in (inserted, appended):
            attrs = stack.data_array.attrs
            self.assertEqual(attrs["Camera Exposure"]["units"], "s")
            self.assertEqual(attrs["FOV"], {"value": 25.0, "units": "µm"})  # one for all, as before
            for key in self.DRIFT:
                self.assertNotIn(key, attrs)
            frames = attrs["Camera Exposure"]["per_frame"]
            self.assertEqual([frame["value"] for frame in frames], attrs["Camera Exposure"]["value"])
        # They go on with their layers.
        part = select_stack_layers(inserted, [5, 1, 3], source_name="A")
        self.assertEqual(self.of_layers(part), ([130.0, 410.0, 110.0], [4.0, 31.0, 2.0]))
        self.assertEqual(self.of_layers(reverse_stack(self.b_stack(), source_name="B")), ([410.0, 400.0], [31.0, 30.0]))
        self.assertEqual(
            self.of_layers(bin_stack(self.a_stack(), (2, 1, 1), source_name="A")), ([105.0, 125.0], [1.5, 3.5])
        )

    def test_an_xps_profile_on_a_layer_without_any(self) -> None:
        # It showed the photon energy of whichever layer was looked at before.
        stack = self.add_layers(self.b_stack(), ImageStack(np.zeros((1, 6, 8)), name="plain"))
        item_id = next(item.item_id for item in self.window.experiment.items() if item.stack is stack)
        display = self.show(item_id)
        display.viewer._set_line_roi_points(QPointF(1.0, 3.0), QPointF(6.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_xps_profile(source_display=display)
        hv = self.window.xps_profile_windows[item_id].spin_hv

        def follows(layer: int, energy: float) -> None:
            display.set_frame(layer)
            self.assertTrue(self._wait_until(lambda: abs(hv.value() - energy) < 1e-9), (layer, hv.value()))

        for layer, energy in ((1, 410.0), (2, 0.0), (0, 400.0), (2, 0.0), (1, 410.0)):
            follows(layer, energy)
        hv.setValue(500.0)  # typed: for every layer
        for layer in (2, 0):
            follows(layer, 500.0)

    def test_single_images(self) -> None:
        first = with_values("first", [100.0], [1.0], alone=True)
        second = with_values("second", [400.0], [1.0], alone=True)
        both = self.add_layers(first, second)
        # Another photon energy: one for each; one exposure for both.
        self.assertEqual(self.of_layers(both), ([100.0, 400.0], 1.0))
        alone = self.add_layers(first, ImageStack(np.zeros((1, 6, 8)), name="plain"))
        self.assertEqual(self.of_layers(alone), ([100.0, 100.0], 1.0))  # as before: nothing else is known
        # Added to an image without any, they keep theirs; they had none.
        late = self.add_layers(ImageStack(np.zeros((1, 6, 8)), name="plain"), second)
        self.assertEqual(self.of_layers(late), ([None, 400.0], [None, 1.0]))

    def test_an_hdf5_scan_that_was_stopped(self) -> None:
        # Of six images planned four are in the file; so many layers it has
        # since it is opened in part, and each its own photon energy.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stopped.h5"
            with h5py.File(path, "w") as file:
                images = file.create_dataset("entry/data", (6, 8, 10), "f4", chunks=(1, 8, 10))
                for layer in range(4):
                    images[layer] = 1.0 + layer
                file["entry/hv"] = 700.0 + 10.0 * np.arange(6)
            stack = load_stack_from_h5(path, import_profile={
                "data_path": "/entry/data", "metadata": [{"path": "/entry/hv", "label": "Photon Energy"}]
            })
        self.assertEqual(stack.n_images, 4)
        self.assertEqual(self.of_layers(stack)[0], [700.0, 710.0, 720.0, 730.0])
        self.assertNotIn("StackedData", stack.data_array.attrs)  # no names where the file has none

    def test_a_row_of_an_array_for_each_layer(self) -> None:
        # As a script leaves it; Binning along z stopped with "The truth value
        # of an array with more than one element is ambiguous".
        places = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        stack = ImageStack(np.zeros((4, 6, 8)), name="placed")
        stack.data_array.attrs["Position"] = {"value": places, "units": "mm"}
        same, unlike = bin_stack(stack, (2, 1, 1), source_name="placed").data_array.attrs["Position"]["value"]
        np.testing.assert_array_equal(same, places[0])
        np.testing.assert_array_equal(unlike, places[2:])

    def test_layers_that_are_others_now_have_none(self) -> None:
        a = self.a_stack(**self.DRIFT)
        four = ImageStack.from_chunks([a, a], name="four")
        for name, stack in (
            ("resampled", resample_stack(a, (7, 6, 8), source_name="A")), ("turned", rotate_axes(a, "XZY")),
            ("swapped", swap_z_and_t(four).chunk(0)),
        ):
            with self.subTest(name):
                self.assertEqual(self.of_layers(stack), ([None] * stack.n_images, None))
                self.assertEqual(stack.data_array.attrs["FOV"]["value"], 25.0)
                for key in self.DRIFT:
                    self.assertNotIn(key, stack.data_array.attrs)
        # Resampled only in the image, or x and y exchanged: the same layers.
        for stack in (resample_stack(a, (4, 12, 16), source_name="A"), rotate_axes(a, "YXZ")):
            self.assertEqual(self.of_layers(stack), ([100.0, 110.0, 120.0, 130.0], [1.0, 2.0, 3.0, 4.0]))

    def test_the_second_copy_of_an_hdf5_file(self) -> None:
        # The import keeps the values an import profile names twice: under
        # "h5_mapped_metadata" too, where they stayed as they were, and the
        # XPS profile took them from there when the other had none.
        def loaded(name: str, energies) -> ImageStack:
            path = Path(self.folder) / name
            with h5py.File(path, "w") as file:
                file["entry/data"] = np.zeros((len(energies), 6, 8))
                file["entry/hv"] = np.array(energies, dtype=float)
            profile = {"data_path": "/entry/data", "metadata": [{"path": "/entry/hv", "label": "Photon Energy"}]}
            return load_stack_from_h5(path, import_profile=profile)

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        first, other = loaded("a.h5", [100, 110, 120, 130]), loaded("b.h5", [500, 510, 520, 530])
        # As after Save and Open: the two copies are two dictionaries.
        opened = ImageStack.from_xarray(first.data_array.copy(deep=True), name="opened")
        for key in ("h5_mapped_metadata", "user_metadata"):
            opened.data_array.attrs[key] = deepcopy(first.data_array.attrs[key])
        for a in (first, opened):
            four = ImageStack.from_chunks([a] * 4, name="four")  # as many chunks as layers
            for name, stack in (
                ("resampled", resample_stack(a, (7, 6, 8), source_name="a")), ("turned", rotate_axes(a, "XZY")),
                ("swapped", swap_z_and_t(four).chunk(0)), ("joined", combine_stacks([a, other], name="four").chunk(1)),
            ):
                self.assertEqual(self.of_layers(stack)[0], [None] * stack.n_images, name)
            flipped = reverse_stack(a, source_name="a")
            self.assertEqual(self.of_layers(flipped)[0], [130.0, 120.0, 110.0, 100.0])
            self.assertEqual(self.of_layers(bin_stack(a, (2, 1, 1), source_name="a"))[0], [105.0, 125.0])
            added = self.add_layers(a, other, ImageStack(np.zeros((1, 6, 8)), name="plain"))
            energies = [100.0, 110.0, 120.0, 130.0, 500.0, 510.0, 520.0, 530.0, None]
            self.assertEqual(self.of_layers(added)[0], energies)
            for stack in (flipped, added):
                attrs = stack.data_array.attrs
                self.assertEqual(attrs["h5_mapped_metadata"], attrs["user_metadata"])
        self.assertEqual(self.of_layers(first)[0], [100.0, 110.0, 120.0, 130.0])

    def test_rotate_axes_keeps_them_in_its_record(self) -> None:
        item_id = self.add(self.a_stack())
        self.show(item_id)
        with patch("pyathina.app_image_operations.QInputDialog.getItem", return_value=("ZYX", True)):
            self.window.rotate_active_axes()
        attrs = self.window.experiment.get(item_id).stack.data_array.attrs
        archived = attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]["archived_source_layer_metadata"]
        self.assertEqual(archived["Camera Exposure"]["value"], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(archived["Photon Energy"]["value"], [100.0, 110.0, 120.0, 130.0])
        # And only there: an XPS profile finds none for the layers of now.
        turned = self.window.experiment.get(item_id).stack
        self.assertEqual(self.of_layers(turned), ([None] * turned.n_images, None))

    def test_flipped_after_x_and_y_were_exchanged(self) -> None:
        # The layers stay, and their values go with them; not those of the
        # record of Rotate Axes, which keeps the order of before.
        self.show(item_id := self.add(self.a_stack()))
        with patch("pyathina.app_image_operations.QInputDialog.getItem", return_value=("YXZ", True)):
            self.window.rotate_active_axes()
        self.window.flip_active_stack()
        flipped = self.window.experiment.get(item_id).stack
        self.assertEqual(self.of_layers(flipped), ([130.0, 120.0, 110.0, 100.0], [4.0, 3.0, 2.0, 1.0]))

    def test_the_scale_bars_of_old_experiments_stay(self) -> None:
        # As athina until 1.10 kept them: with a "value", but none measured.
        def with_bar(name: str, length: float) -> ImageStack:
            stack = ImageStack(np.zeros((1, 6, 8)), name=name)
            stack.data_array.attrs[LEGACY_SCALE_BAR_KEY] = {
                "value": length, "units": "px", "visible": True, "position": "bottom-right"
            }
            return stack

        for stack in (
            self.add_layers(with_bar("a", 2.0), with_bar("b", 5.0)),
            combine_stacks([with_bar("a", 2.0), with_bar("b", 5.0)], name="four"),
        ):
            [bar] = legacy_key_records(stack.data_array.attrs)
            self.assertEqual(bar["length"], 2.0)  # the first one's, as before

    def test_chunks_have_only_what_all_of_them_share(self) -> None:
        a, same = self.a_stack(**self.DRIFT), self.a_stack("same", **self.DRIFT)
        other = with_values("other", [100.0, 110.0, 120.0, 130.0], [1.0, 2.0, 3.0, 9.0])
        other.data_array.attrs["FOV"]["value"] = 50.0
        both = combine_stacks([a, same], name="four").chunk(1)
        self.assertEqual(self.of_layers(both), ([100.0, 110.0, 120.0, 130.0], [1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(both.data_array.attrs["FOV"]["value"], 25.0)
        self.assertIn(SAVED_DRIFT_CORRECTIONS_METADATA_KEY, both.data_array.attrs)
        unlike = combine_stacks([a, other], name="four").chunk(1)
        self.assertEqual(self.of_layers(unlike), ([100.0, 110.0, 120.0, 130.0], None))
        for key in ("FOV", *self.DRIFT):
            self.assertNotIn(key, unlike.data_array.attrs)

    def test_the_console(self) -> None:
        igor = self.window._console_window().run_igor_command
        stacks = {name: self.a_stack(name, **self.DRIFT) for name in ("a0", "a1")}
        stacks["b0"] = with_values("b0", [400.0, 410.0, 420.0, 430.0], [1.0, 2.0, 3.0, 4.0])
        for stack in stacks.values():
            self.add(stack)

        def made(name: str) -> ImageStack:
            return next(item for item in self.window.experiment.items() if item.name == name).full_stack

        igor("Concatenate/O {a0, a1}, same; Concatenate/O {a0, b0}, unlike")
        self.assertEqual(made("unlike").data.shape, (2, 4, 6, 8))
        self.assertEqual(self.of_layers(made("same")), ([100.0, 110.0, 120.0, 130.0], [1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(self.of_layers(made("unlike")), ([None] * 4, [1.0, 2.0, 3.0, 4.0]))
        igor("Concatenate/O/NP=2 {a0, b0}, longer; Duplicate/O a0, more; InsertPoints/M=2 0, 1, more")
        self.assertEqual(
            self.of_layers(made("longer")),
            ([100.0, 110.0, 120.0, 130.0, 400.0, 410.0, 420.0, 430.0], [1.0, 2.0, 3.0, 4.0] * 2),
        )
        self.assertEqual(self.of_layers(made("more")), ([None] * 5, None))
        self.assertEqual(self.of_layers(made("a0")), ([100.0, 110.0, 120.0, 130.0], [1.0, 2.0, 3.0, 4.0]))


class SplitKeepsTheEnergiesTests(CommandCase):
    """CE6: Data > Split… put every image of an energy stack at z = 0, so
    Concatenate… of them numbered the layers 0, 1, 2…"""

    def setUp(self) -> None:
        super().setUp()
        self.igor = self.window._console_window().run_igor_command

    def made(self, name: str) -> ImageStack:
        return next(item for item in self.window.experiment.items() if item.name == name).full_stack

    def test_each_image_has_the_value_of_its_layer(self) -> None:
        energies = [706.0, 707.0, 707.5, 710.0]
        z = xr.DataArray(energies, dims=("z",), attrs={"units": "eV", "long_name": "Photon energy"})
        self.add(image(np.arange(4 * 6 * 8.0).reshape(4, 6, 8), "fe", z=z))
        self.igor("SplitWave/N=fe_/SCL=1 fe; SplitWave/N=plain_ fe")
        for layer, energy in enumerate(energies):
            piece = self.made(f"fe_{layer}")
            self.assertEqual((piece.z_coords.tolist(), piece.axis_label("z")), ([energy], "Photon energy (eV)"))
            self.assertEqual(self.made(f"plain_{layer}").z_coords.tolist(), [0.0])  # without /SCL, as before
        self.igor("Concatenate/O {fe_0, fe_1, fe_2, fe_3}, joined")
        joined = self.made("joined")
        self.assertEqual((joined.z_coords.tolist(), joined.axis_units("z")), (energies, "eV"))
        np.testing.assert_array_equal(joined.data, self.made("fe").data)

    def test_the_layers_and_chunks_of_4d_data(self) -> None:
        values = np.arange(2 * 3 * 4 * 5.0).reshape(2, 3, 4, 5)
        coords = {
            "t": xr.DataArray([10.0, 25.0], dims=("t",), attrs={"units": "s"}),
            "z": xr.DataArray([700.0, 705.0, 712.0], dims=("z",), attrs={"units": "eV"}),
        }
        self.add(ImageStack.from_xarray(xr.DataArray(values, dims=("t", "z", "y", "x"), coords=coords), name="four"))
        self.igor("SplitWave/N=c/SCL=1 four; SplitWave/N=i/SDIM=2/SCL=1 four; SplitWave/N=r/SDIM=1/SCL=1 four")

        def times(stack: ImageStack) -> list[float]:  # as Extract Chunks keeps them
            return stack.data_array.attrs["pyathina_chunks"][-1]["t_values"]

        for chunk, time in enumerate((10.0, 25.0)):
            piece = self.made(f"c{chunk}")
            np.testing.assert_array_equal(piece.data, values[chunk])
            self.assertEqual((piece.z_coords.tolist(), times(piece)), ([700.0, 705.0, 712.0], [time]))
        # In Igor's order: the layers of chunk 0, then those of chunk 1.
        for index, (chunk, layer) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]):
            piece = self.made(f"i{index}")
            np.testing.assert_array_equal(piece.data[0], values[chunk, layer])
            self.assertEqual(piece.z_coords.tolist(), [[700.0, 705.0, 712.0][layer]])
            self.assertEqual(times(piece), [[10.0, 25.0][chunk]])
        rows = [item for item in self.window.experiment.items() if item.name.startswith("r")]
        self.assertEqual(len(rows), 24)  # curves, which have no such value


class OneRowTurnedTests(CommandCase):
    """CE7: an axis of one point counted as one of step 1, so a row of 36
    pixels of 0.05 µm kept one of them after a quarter turn, and none after a
    turn by FoVRot."""

    def row(self, name: str = "cut", **attrs) -> ImageStack:
        x = xr.DataArray(3.0 + 0.05 * np.arange(36), dims=("x",), attrs={"units": "µm"})
        stack = image(np.arange(36.0)[np.newaxis], name, x=x, y=xr.DataArray([7.0], dims=("y",)))
        stack.data_array.attrs.update(attrs)
        return stack

    def test_quarter_turns_keep_every_pixel(self) -> None:
        up = np.arange(36.0)[::-1, np.newaxis]  # counter-clockwise: the right end goes to the top
        for angle, wanted in ((90, up), (-90, up[::-1]), (270, up[::-1]), (180, up.T), (0, up[::-1].T)):
            turned = rotate_stack(self.row(), angle)
            np.testing.assert_array_equal(turned.data[0], wanted, f"{angle}°")
            # The middle stays, x = 3 + 0.05 · 17.5 µm and y = 7, and the pixels their size.
            centres = [np.mean([axis[0], axis[-1]]) for axis in (turned.x_coords, turned.y_coords)]
            np.testing.assert_allclose(centres, (3.875, 7.0))
            long_axis = max(turned.x_coords, turned.y_coords, key=len)
            np.testing.assert_allclose(np.abs(np.diff(long_axis)), 0.05)
        # And back again; and a column.
        np.testing.assert_array_equal(rotate_stack(rotate_stack(self.row(), 90), 270).data, self.row().data)
        # An image of two rows, as before.
        two = image(np.arange(72.0).reshape(2, 36), "two")
        np.testing.assert_array_equal(rotate_stack(two, 90).data[0], np.rot90(two.data[0]))

    def test_no_other_angle_and_it_is_said(self) -> None:
        for stack in (self.row(), rotate_stack(self.row(), 90)):
            with self.assertRaisesRegex(ValueError, "by another angle no pixel would be left"):
                rotate_stack(stack, 12.0)
        point = image(np.full((1, 1), 5.0), "point")
        np.testing.assert_array_equal(rotate_stack(point, 12.0).data, point.data)

    def test_the_commands_leave_the_image_as_it_is(self) -> None:
        item_id = self.add(self.row(FoVRot=12.0))
        self.show(item_id)
        with patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            self.window.rotate_active_image_from_metadata()
            self.assertIn("no pixel would be left", warning.call_args.args[2])
            self.window.open_image_rotation()
            window = self.window.image_rotation_windows[item_id]
            window.spin_angle.setValue(12.0)
            window.update_preview()
            self.assertIn("no pixel would be left", window.status.text())
            warning.reset_mock()
            self.assertEqual(self.made(lambda: window.save_copy_requested.emit(item_id, 12.0, False)), [])
            self.assertIn("no pixel would be left", warning.call_args.args[2])
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, self.row().data)
        self.assertIsNone(self.window.experiment.backup_for(item_id))
        window.spin_angle.setValue(90.0)
        window.update_preview()
        [turned] = self.made(lambda: window.save_copy_requested.emit(item_id, 90.0, False))
        self.assertEqual(turned.stack.data.shape, (1, 36, 1))
        window.close()


class MenuTests(CommandCase):
    def test_the_menu_named_for_images_added_to_4d_data_exists(self) -> None:
        """CE8: it was sent to Image ▸ Chunks, which there is not."""
        def paths(entries, above: str):
            for entry in entries:
                if isinstance(entry, Sub):
                    yield from paths(entry.entries, f"{above} > {entry.text}")
                elif hasattr(entry, "text"):  # no line or heading
                    yield f"{above} > {entry.text}"

        known = {path for title, entries in SUBJECT_MENUS for path in paths(entries, title)}
        self.show(self.add(ImageStack(np.zeros((2, 3, 6, 8)), name="four")))
        with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            self.window.append_selected_images()
        named = information.call_args.args[2].split("(")[1].split(")")[0]
        self.assertEqual(named, "Data > 4D Data > Extract Chunks…")
        self.assertIn(named, known)

    def test_average_stack_is_greyed_for_a_single_image(self) -> None:
        """CE9: it could be chosen, and did nothing, without a word."""
        action = self.window.subject_actions["ask_average_stack"]
        for name, layers, on in (("one", 1, False), ("three", 3, True)):
            self.show(self.add(ImageStack(np.zeros((layers, 6, 8)), name=name)))
            self.window.subject_menus["Image"].aboutToShow.emit()
            self.assertEqual(action.isEnabled(), on)
            self.assertEqual(self.window.processing.btn_average_stack.isEnabled(), on)  # as the panel's button


if __name__ == "__main__":
    unittest.main()
