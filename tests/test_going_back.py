"""Restore from backup, Undo in the console and Revert Changes: what is
measured, drawn and typed on an image is where it was before."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina.analysis import ANALYSIS_METADATA_KEY, get_analysis_metadata
from pyathina.app_alignment import ALIGNMENT_EXPERIMENT_METADATA_KEY
from pyathina.app_backups import BACKUP_STATE_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5
from tests.main_window_case import MainWindowTestCase, set_scaling

AREA = [2.0, 3.0, 3.0, 2.0]
MARK = [[2.0, 3.0], [5.0, 5.0]]
BOX = {"kind": "rectangle", "pin": "image", "points": [[1.0, 1.0], [3.0, 4.0]]}


def image(name: str, shape: tuple = (3, 10, 12), seed: int = 1) -> ImageStack:
    stack = ImageStack(np.random.default_rng(seed).random(shape), name=name).with_linear_axis_ranges(
        x_range=(0.0, shape[-1] - 1.0), y_range=(0.0, shape[-2] - 1.0), axis_units={"x": "µm", "y": "µm"}
    )
    stack.data_array.attrs["FoVRot"] = 90.0
    return stack


def drawn(window, kind: str) -> list:
    return [
        [[round(float(value), 9) for value in point] for point in record["points"]]
        for record in window.viewer.drawing_layer.records()
        if record["kind"] == kind
    ]


class GoingBackTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        yes = patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes)
        ok = patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok)
        for patcher in (yes, ok):
            patcher.start()
            self.addCleanup(patcher.stop)

    # ------------------------------------------------------------- the steps
    def shown(self, stack: ImageStack) -> str:
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        QApplication.processEvents()
        return item_id

    def item(self, item_id: str):
        return self.window.experiment.get(item_id)

    def display(self, item_id: str):
        return self.window.stack_display_windows[item_id]

    def second(self, item_id: str):
        return next(
            window for window in self.window._stack_displays_for_item(item_id) if window is not self.display(item_id)
        )

    def measured(self, item_id: str, area: list = AREA) -> str:
        """A saved Z profile of an area, with its mark on the image."""
        stack = self.item(item_id).stack
        profile = xr.DataArray(np.arange(3.0), dims=("z",), coords={"z": np.arange(3.0)})
        profile.attrs[ANALYSIS_METADATA_KEY] = {
            "schema_version": 2,
            "analysis_type": "z_profile",
            "source": {"item_id": item_id, "name": self.item(item_id).name},
            "geometry": {
                "type": "rectangular_roi", "physical": list(area),
                "axis_units": {axis: stack.axis_units(axis) for axis in "xy"},
            },
            "result": {},
        }
        saved = self.window.experiment.add_profile(profile, name="area", kind="z profile")
        self.window._annotate_saved_analysis(saved, show_on_source=True)
        self.window._refresh_browser()
        return saved.item_id

    def area(self, profile_id: str) -> list:
        physical = get_analysis_metadata(self.item(profile_id))["geometry"]["physical"]
        return [round(float(value), 9) for value in physical]

    def region(self, item_id: str) -> list:
        roi = self.display(item_id).viewer.roi
        return [round(float(value), 9) for value in (*roi.pos(), *roi.size())]

    def console(self, line: str) -> None:
        self.window._console_window().console.push(line)
        QApplication.processEvents()

    def scale(self, item_id: str) -> None:
        set_scaling(self.window, self.item(item_id), (0.0, 22.0), (5.0, 23.0))

    def turn(self, item_id: str) -> None:
        self.window._set_active_window(item_id)
        self.window.rotate_active_image_from_metadata()

    def drift(self, item_id: str) -> None:
        self.window._apply_manual_drift_shifts(
            self.item(item_id), self.display(item_id), {0: (1, 2)},
            operation="manual_drift", details={}, crosshair_target=(2.0, 3.0),
        )

    def crop(self, item_id: str) -> None:
        self.console("Fe = Crop(Fe, 1, 1, 8, 7)")

    def scale_in_console(self, _item_id: str) -> None:
        self.console("Fe = Scale(Fe, x=(0, 33))")

    def saved_and_opened(self, item_id: str) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False, remember=False))
        QApplication.processEvents()

    def restore(self, item_id: str) -> None:
        self.window.restore_experiment_backup(item_id)
        QApplication.processEvents()

    # ----------------------------------------------------------------- tests
    def test_restore_brings_saved_areas_back_after_a_scale_and_a_crop_or_turn(self) -> None:
        # The x and y values of before and after are other pixels' then: the
        # areas stayed in the numbers of the scale, or were never put back.
        for steps in (
            (self.scale, self.turn),
            (self.turn, self.scale),
            (self.crop, self.scale),
            (self.scale, self.crop, self.scale),
            (self.drift, self.scale, self.crop, self.scale_in_console),
            (self.scale, self.saved_and_opened, self.crop),
            (self.crop, self.scale, self.saved_and_opened),
        ):
            with self.subTest([getattr(step, "__name__", "") for step in steps]):
                item_id = self.shown(image("Fe"))
                profile = self.measured(item_id)
                before = self.item(item_id).stack.data.copy()
                self.window.backup_experiment_item(item_id)
                for step in steps:
                    step(item_id)
                    QApplication.processEvents()
                self.restore(item_id)
                np.testing.assert_array_equal(self.item(item_id).stack.data, before)
                self.assertEqual(self.area(profile), AREA)
                self.assertEqual(drawn(self.display(item_id), "profile"), [MARK])
                self.window._remove_items_now([self.item(profile), self.item(item_id)])

    def test_restore_after_a_drift_correction_and_a_scale_takes_the_region_along(self) -> None:
        # The region in the window, and its Z profile, stayed in the numbers
        # of the scale: over other pixels.
        for steps in ((self.scale,), (self.drift, self.scale), (self.scale, self.drift, self.scale_in_console)):
            with self.subTest(len(steps)):
                item_id = self.shown(image("Fe"))
                self.display(item_id).show_roi(True)
                self.display(item_id).viewer.set_roi(*AREA)
                self.window.backup_experiment_item(item_id)
                for step in steps:
                    step(item_id)
                    QApplication.processEvents()
                self.assertNotEqual(self.region(item_id), AREA)
                self.restore(item_id)
                self.assertEqual(self.region(item_id), AREA)
                self.window._remove_items_now([self.item(item_id)])

    def test_an_imported_dataset_brings_what_its_backup_needs(self) -> None:
        item_id = self.shown(image("Fe"))
        self.measured(item_id)
        self.window.backup_experiment_item(item_id)
        self.scale(item_id)
        self.crop(item_id)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.h5"
            self.window.save_experiment_file(path)
            saved = load_experiment_hdf5(path)
        self.window.create_new_experiment()
        self.window._merge_imported_experiment_nodes(
            saved,
            source_path=path,
            target_folder_id=self.window.experiment.current_folder_id,
            nodes=[{"type": "dataset", "id": item.item_id} for item in saved.items()],
        )
        items = {item.name: item.item_id for item in self.window.experiment.items()}
        self.window.display_experiment_item(items["Fe"])
        self.restore(items["Fe"])
        self.assertEqual(self.area(items["area"]), AREA)

    def test_undo_of_one_line_that_scales_and_crops_or_turns(self) -> None:
        for line in (
            "Fe = Crop(Fe, 1, 1, 6, 7); Fe = Scale(Fe, x=(0, 3))",
            "Fe = Scale(Fe, x=(0, 3)); Fe = Crop(Fe, 1, 1, 6, 7)",
            "Fe = Scale(Fe, x=(0, 3)); Fe = RotateImage(Fe, 90)",
            "Fe = Scale(Fe, x=(0, 3)); Fe = Scale(Fe, y=(2, 7))",
        ):
            for closed in (False, True):
                with self.subTest(line, closed=closed):
                    item_id = self.shown(image("Fe"))
                    profile = self.measured(item_id)
                    if closed:
                        self.display(item_id).close()
                    self.console(line)
                    self.console("Undo()")
                    self.window.display_experiment_item(item_id)
                    self.assertEqual(self.area(profile), AREA)
                    self.assertEqual(drawn(self.display(item_id), "profile"), [MARK])
                    self.window._remove_items_now([self.item(profile), self.item(item_id)])

    def test_restore_after_the_image_became_one_of_another_size(self) -> None:
        # It stopped with an error, the backup gone and its window with Co.
        item_id = self.shown(image("Fe"))
        self.window.add_stack_to_experiment(image("Co", (3, 7, 7), seed=2))
        profile = self.measured(item_id)
        before = self.item(item_id).stack.data.copy()
        self.window.backup_experiment_item(item_id)
        self.console("Fe = Co")
        self.assertEqual(self.display(item_id).stack.data.shape, (3, 7, 7))
        self.restore(item_id)
        np.testing.assert_array_equal(self.display(item_id).stack.data, before)
        self.assertIn("Restored Fe", self.window.statusBar().currentMessage())
        self.assertEqual(self.area(profile), AREA)

    def test_undo_of_a_turn_and_another_image_brings_the_mark_back(self) -> None:
        for second in ("Fe = Co", "Fe, Co = Co, Fe"):
            for shape in ((3, 10, 12), (3, 7, 7)):
                with self.subTest(second, shape=shape):
                    item_id = self.shown(image("Fe"))
                    other = self.window.add_stack_to_experiment(image("Co", shape, seed=2))
                    profile = self.measured(item_id)
                    self.console("Fe = RotateImage(Fe, 90)")
                    self.console(second)
                    # Another image, and other pixels: no place on it.
                    self.assertEqual(drawn(self.display(item_id), "profile"), [])
                    self.console("Undo()")
                    self.assertEqual(drawn(self.display(item_id), "profile"), [])
                    self.console("Undo()")
                    self.assertEqual(drawn(self.display(item_id), "profile"), [MARK])
                    self.window._remove_items_now([self.item(one) for one in (profile, item_id, other)])

    def test_what_was_measured_on_a_turned_image_has_its_place_there_only(self) -> None:
        item_id = self.shown(image("Fe"))
        self.window.add_stack_to_experiment(image("Co", (3, 7, 7), seed=2))
        self.window.backup_experiment_item(item_id)
        self.turn(item_id)
        self.measured(item_id)
        self.console("Fe = Co")
        self.assertEqual(drawn(self.display(item_id), "profile"), [])
        self.console("Undo()")  # turned once, as it was measured
        self.assertEqual(drawn(self.display(item_id), "profile"), [MARK])
        self.console("Fe = RotateImage(Fe, 90)")
        self.assertEqual(drawn(self.display(item_id), "profile"), [])
        self.restore(item_id)  # not turned at all
        self.assertEqual(drawn(self.display(item_id), "profile"), [])

    def test_a_turn_of_a_square_image_in_the_console(self) -> None:
        # Its x and y values are the same: a window that draws apart, and the
        # saved profiles, kept their places over other pixels.
        item_id = self.shown(image("Fe", (3, 12, 12)))
        self.window.display_experiment_item(item_id)
        second = self.second(item_id)
        second.viewer.drawing_layer.add_record(dict(BOX))
        self.measured(item_id)
        self.console("Fe = RotateImage(Fe, 0)")
        self.assertEqual(drawn(second, "rectangle"), [BOX["points"]])
        for line in ("Fe = RotateImage(Fe, 90)", "Fe = Scale(Fe, x=(0, 22)); Fe = RotateImage(Fe, 180)"):
            with self.subTest(line):
                self.console(line)
                self.assertEqual(drawn(second, "rectangle"), [])
                self.assertFalse(second.viewer.drawing_layer.can_undo())
                self.assertEqual(drawn(second, "profile"), [])
                self.console("Undo()")
                self.assertEqual(drawn(second, "rectangle"), [BOX["points"]])
                self.assertEqual(drawn(second, "profile"), [MARK])

    def test_restore_after_a_drift_correction_keeps_what_is_typed_for_the_axes(self) -> None:
        item_id = self.shown(image("Fe"))
        look = self.display(item_id).viewer.look
        look.set("top", "title", "Position (µm)")
        look.set("left", "every", 2.0)
        typed = {name: dict(axis.own) for name, axis in look.axes.items()}
        self.drift(item_id)
        self.restore(item_id)
        self.assertEqual({name: dict(axis.own) for name, axis in look.axes.items()}, typed)
        # Turned, the axes were others.
        self.turn(item_id)
        look.set("top", "title", "Along the step")
        self.restore(item_id)
        self.assertNotIn("title", look.axes["top"].own)
        # So they were after a line of the console that exchanged the axes of
        # a square image: no step is marked for that.
        square = self.shown(image("Co", (3, 12, 12)))
        look = self.display(square).viewer.look
        self.window.backup_experiment_item(square)
        self.console("Co = Co.values.transpose(0, 2, 1)")
        look.set("top", "title", "Along the step")
        self.restore(square)
        self.assertNotIn("title", look.axes["top"].own)

    def test_a_window_that_draws_apart_gets_its_drawing_back_after_save_and_open(self) -> None:
        item_id = self.shown(image("Fe", (3, 12, 12)))
        self.window.display_experiment_item(item_id)
        self.second(item_id).viewer.drawing_layer.add_record(dict(BOX))
        self.turn(item_id)
        self.assertEqual(drawn(self.second(item_id), "rectangle"), [])
        self.saved_and_opened(item_id)
        self.restore(item_id)
        self.assertEqual(drawn(self.second(item_id), "rectangle"), [BOX["points"]])
        self.saved_and_opened(item_id)
        self.assertNotIn(BACKUP_STATE_METADATA_KEY, self.window.experiment.metadata)

    def test_what_the_console_saves_opens_as_what_the_menu_saves(self) -> None:
        # session.save() wrote the windows, the drawings of a second window and
        # what a backup needs as at the last File > Save Experiment, or not at
        # all: Restore put saved areas beside the image.
        item_id = self.shown(image("Fe"))
        profile_id = self.measured(item_id)
        self.window.backup_experiment_item(item_id)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "e.h5"
            self.scale(item_id)
            self.assertTrue(self.window.save_experiment_file(path))
            set_scaling(self.window, self.item(item_id), (0.0, 110.0), (0.0, 90.0))
            self.window.display_experiment_item(item_id)
            self.second(item_id).viewer.drawing_layer.add_record(dict(BOX))
            self.window.processing.chk_whole_pixels.toggle()
            options = self.window._alignment_settings_payload()
            self.window.script_session.save()
            self.assertEqual(load_experiment_hdf5(path).metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY], options)
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        self.assertEqual(drawn(self.second(item_id), "rectangle"), [BOX["points"]])
        self.restore(item_id)
        self.assertEqual(self.area(profile_id), AREA)

    def test_restore_after_revert_shows_the_chunk_and_layer_shown_last(self) -> None:
        item_id = self.shown(ImageStack(np.random.default_rng(5).random((4, 5, 8, 9)), name="Fe"))

        def remove_chunk_0() -> None:
            self.window._set_active_window(item_id)
            with patch.object(QInputDialog, "getText", return_value=("0", True)):
                self.window.remove_active_chunks()

        def show(chunk: int, layer: int) -> None:
            self.display(item_id)._request_chunk(chunk)
            self.display(item_id).set_frame(layer)

        self.window.backup_experiment_item(item_id)
        with tempfile.TemporaryDirectory() as folder:
            self.window.save_experiment_file(Path(folder) / "experiment.h5")
            show(1, 1)
            remove_chunk_0()
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Ok):
                self.assertTrue(self.window.revert_experiment_changes())
        show(3, 4)
        remove_chunk_0()
        self.restore(item_id)
        self.assertEqual((self.item(item_id).chunk_index, self.display(item_id).current_index), (3, 4))
