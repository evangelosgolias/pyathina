"""Saved-profile marks: where a saved profile was measured, drawn on its
source image (the region of a z-profile, the line of a line, XPS or plane
profile)."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import ANALYSIS_ANNOTATION_COLORS, ANALYSIS_METADATA_KEY, get_analysis_metadata, mark_has_place
from pyathina.drawing import DRAWING_METADATA_KEY, PROFILE_KIND, bends, saved_records
from pyathina.measurement_marks import now_utc
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.viewer import LINE_END_COLOR, LINE_START_COLOR
from tests.main_window_case import MainWindowTestCase, give_scaling
from tests.qt_cleanup import dispose

RECTANGLE = {"type": "rectangular_roi", "physical": [2.0, 3.0, 5.0, 4.0]}
ELLIPSE = {"type": "ellipse", "bounds": [1.0, 1.0, 4.0, 2.0]}
POLYGON = {"type": "polygon", "points": [[1.0, 1.0], [6.0, 1.0], [4.0, 5.0]]}
POINT = {"type": "point", "point": [3.0, 4.0]}
LINE = {
    "type": "line_roi",
    "start_physical": [2.0, 3.0],
    "end_physical": [10.0, 3.0],
    "width_px": 5,
}
XPS_LINE = {
    **LINE,
    "width_px": 3,
    "xps_scale": {"low_ke_physical": [3.0, 3.0], "high_ke_physical": [9.0, 3.0]},
}


def _point(x, y) -> tuple[float, float]:
    return round(float(x), 6), round(float(y), 6)


def shown_marks(display) -> dict:
    """The saved-profile marks shown on an image window, by label: what is
    drawn where and in which color."""
    marks = {}
    for item in display.viewer.drawing_layer.items():
        if item.kind != PROFILE_KIND or not item.isVisible():
            continue
        record = item.record
        mark = {"color": record["style"]["line_color"]}
        points = [_point(*point) for point in record["points"]]
        shape = record["shape"]
        if shape == "point":
            mark.update(shape="point", points=points)
        elif shape == "line":
            mark.update(
                shape="line", points=points, ends=list(record["ends"]),
                band="band" in record,
                xps=[marker["label"] for marker in record.get("xps", [])],
            )
        elif shape == "ellipse":
            (x0, y0), (x1, y1) = points
            mark.update(shape="ellipse", extent=(
                min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
            ))
        elif shape == "rectangle":
            (x0, y0), (x1, y1) = points
            mark.update(shape="outline", points=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        else:
            mark.update(shape="outline", points=points)
        marks[record["text"]] = mark
    return marks


class ProfileMarkTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        data = np.random.default_rng(5).random((3, 12, 14))
        self.source_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="src")
        )
        self.window.display_experiment_item(self.source_id)
        self.display = self.window.stack_display_windows[self.source_id]
        self.window._set_active_window(self.source_id, self.display)
        self.app.processEvents()

    def save_profile(self, geometry: dict, name: str = "src_zprof", *,
                     show: bool = True):
        """A saved profile of the source measured on ``geometry``, saved as
        athina saves one (with its color and mark)."""
        profile = xr.DataArray(
            np.linspace(0.0, 1.0, 5), dims=("energy",),
            coords={"energy": np.arange(5.0)},
        )
        profile.attrs[ANALYSIS_METADATA_KEY] = {
            "schema_version": 2,
            "analysis_type": "z_profile",
            "created_utc": now_utc(),
            "source": {"item_id": self.source_id, "name": "src"},
            "geometry": dict(geometry),
            "result": {"x_label": "Energy", "y_label": "Signal"},
        }
        item = self.window.experiment.add_profile(
            profile, name=name, kind="z profile"
        )
        self.window._annotate_saved_analysis(item, show_on_source=show)
        return self.window.experiment.get(item.item_id)

    @staticmethod
    def color(item) -> str:
        return get_analysis_metadata(item)["annotation"]["color"]

    def open_saved(self, item):
        self.window.display_experiment_item(item.item_id)
        return self.window.saved_profile_windows[item.item_id]

    # ----------------------------------------------------------- colors
    def test_the_colors_count_for_each_image(self) -> None:
        first, second, third = (self.save_profile(LINE, f"src_{name}") for name in "abc")
        expected = list(ANALYSIS_ANNOTATION_COLORS)
        self.assertEqual([self.color(one) for one in (first, second, third)], expected[:3])
        # The first of another image: the same color as any first one; a
        # plane profile and one saved without its mark count, too.
        src, self.source_id = self.source_id, self.window.add_stack_to_experiment(
            ImageStack(np.random.default_rng(2).random((3, 12, 14)), name="other")
        )
        self.assertEqual(self.color(self.save_profile(RECTANGLE, "other_a", show=False)), expected[0])
        display = self.window.display_experiment_item(self.source_id)
        self.window._set_active_window(self.source_id, display)
        display.viewer._set_line_roi_points(QPointF(2.0, 3.0), QPointF(10.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        self.window.save_plane_profile()
        [plane] = [one for one in self.window.experiment.items() if one.kind == "plane profile"]
        self.assertEqual(self.color(plane), expected[1])
        self.window.plot_line_profile(source_display=display)
        self.window.save_line_profile()
        [line] = [one for one in self.window.experiment.items() if one.kind == "line profile"]
        self.assertEqual(self.color(line), expected[2])
        # A removed one frees its color; the others keep theirs.
        self.source_id = src
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([second.item_id])
        self.assertIsNone(self.window.experiment.get(second.item_id))
        again = self.save_profile(LINE, "src_d")
        self.assertEqual([self.color(one) for one in (first, again, third)], expected[:3])
        # So does one that got another color; that one is not taken again.
        layer = self.display.viewer.drawing_layer
        layer.select([f"{PROFILE_KIND}-{first.item_id}"])
        layer.apply_style({"line_color": expected[3].upper()})
        later = [self.color(self.save_profile(LINE, f"src_{name}")) for name in "efghijkl"]
        self.assertEqual(later, [expected[0], *expected[4:], expected[0]])

    # ------------------------------------------------------------ today
    def test_a_saved_z_profile_marks_its_region(self) -> None:
        self.display.show_roi(True)
        self.display.viewer.set_roi(2.0, 3.0, 5.0, 4.0)
        self.window.plot_z_profile()
        self.window.z_profile_window.btn_save_profile.click()
        item = next(
            i for i in self.window.experiment.items() if i.kind == "z profile"
        )
        x, y, width, height = get_analysis_metadata(item)["geometry"]["physical"]
        self.assertEqual(shown_marks(self.display), {
            "zprof": {
                "color": self.color(item),
                "shape": "outline",
                "points": [
                    _point(x, y), _point(x + width, y),
                    _point(x + width, y + height), _point(x, y + height),
                ],
            },
        })
        self.assertTrue(self.open_saved(item).chk_show_source.isChecked())

    def test_every_kind_of_region_is_marked(self) -> None:
        items = {
            name: self.save_profile(geometry, f"src_{name}")
            for name, geometry in (
                ("box", RECTANGLE), ("oval", ELLIPSE), ("tri", POLYGON),
                ("dot", POINT), ("cut", LINE), ("xps", XPS_LINE),
            )
        }
        marks = shown_marks(self.display)
        self.assertEqual(marks["box"]["points"], [(2, 3), (7, 3), (7, 7), (2, 7)])
        self.assertEqual(marks["oval"], {
            "color": self.color(items["oval"]),
            "shape": "ellipse", "extent": (1, 1, 5, 3),
        })
        self.assertEqual(marks["tri"]["points"], [(1, 1), (6, 1), (4, 5)])
        self.assertEqual(marks["dot"], {
            "color": self.color(items["dot"]),
            "shape": "point", "points": [(3, 4)],
        })
        self.assertEqual(marks["cut"], {
            "color": self.color(items["cut"]),
            "shape": "line", "points": [(2, 3), (10, 3)],
            "ends": [LINE_START_COLOR, LINE_END_COLOR],
            "band": True, "xps": [],
        })
        self.assertEqual(marks["xps"]["xps"], ["Low KE", "STV", "High KE"])
        # Each saved profile has its own color.
        self.assertEqual(len({mark["color"] for mark in marks.values()}), 6)

    def test_on_image_hides_and_shows_the_mark(self) -> None:
        item = self.save_profile(RECTANGLE)
        saved = self.open_saved(item)
        self.assertTrue(saved.chk_show_source.isChecked())
        saved.chk_show_source.setChecked(False)
        self.assertEqual(shown_marks(self.display), {})
        saved.chk_show_source.setChecked(True)
        self.assertEqual(list(shown_marks(self.display)), ["zprof"])

    def test_showing_a_mark_brings_its_image_forward(self) -> None:
        item = self.save_profile(RECTANGLE, show=False)
        saved = self.open_saved(item)
        raised = []
        self.display.raise_ = lambda: raised.append(True)
        saved.chk_show_source.setChecked(True)
        self.assertEqual(raised, [True])
        self.assertIn("src_zprof", self.window.statusBar().currentMessage())

    def test_a_profile_without_its_image_opens_with_on_image_off(self) -> None:
        item = self.save_profile(RECTANGLE)
        self.window._remove_items_now([self.window.experiment.get(self.source_id)])
        saved = self.open_saved(item)
        self.assertFalse(saved.chk_show_source.isChecked())

    def test_xps_profiles_are_saved_without_their_mark_shown(self) -> None:
        item = self.save_profile(XPS_LINE, "src_xps", show=False)
        self.assertEqual(shown_marks(self.display), {})
        saved = self.open_saved(item)
        self.assertFalse(saved.chk_show_source.isChecked())
        saved.chk_show_source.setChecked(True)
        self.assertEqual(
            shown_marks(self.display)["xps"]["xps"], ["Low KE", "STV", "High KE"]
        )

    def test_renaming_a_profile_renames_its_mark(self) -> None:
        item = self.save_profile(RECTANGLE)
        self.window.rename_experiment_item(item.item_id, "src_edge")
        self.assertEqual(list(shown_marks(self.display)), ["edge"])

    def test_a_copy_of_a_profile_does_not_mark_the_image_again(self) -> None:
        item = self.save_profile(RECTANGLE)
        self.window.make_experiment_copy(item.item_id)
        self.app.processEvents()
        copy = next(
            i for i in self.window.experiment.items()
            if i.kind == "copy" and i.profile is not None
        )
        self.assertFalse(get_analysis_metadata(copy)["annotation"]["shown"])
        self.assertTrue(get_analysis_metadata(item)["annotation"]["shown"])
        self.display.load_drawing()
        self.assertEqual(list(shown_marks(self.display)), ["zprof"])

    def test_deleting_a_profile_removes_its_mark(self) -> None:
        first = self.save_profile(RECTANGLE)
        self.save_profile(POINT, "src_dot")
        self.window._remove_items_now([first])
        self.assertEqual(list(shown_marks(self.display)), ["dot"])

    def test_the_overview_marks_every_saved_profile(self) -> None:
        self.save_profile(RECTANGLE)
        self.save_profile(LINE, "src_cut", show=False)
        self.window.show_saved_profiles_overview(self.source_id)
        overview = self.window.saved_profile_overview_windows[self.source_id]
        viewer = overview.image_viewer
        self.assertEqual(viewer.analysis_annotation_count(), 2)
        self.assertTrue(all(
            item.isVisible()
            for annotation_id in list(viewer._analysis_annotations)
            for item in viewer.analysis_annotation_items(annotation_id)
        ))

    # ------------------------------------------------- on the drawing layer
    def mark_id(self, item) -> str:
        return f"{PROFILE_KIND}-{item.item_id}"

    def annotation(self, item) -> dict:
        item = self.window.experiment.get(item.item_id)
        return get_analysis_metadata(item)["annotation"]

    @property
    def layer(self):
        return self.display.viewer.drawing_layer

    def test_closing_the_image_keeps_its_marks(self) -> None:
        item = self.save_profile(RECTANGLE)
        saved = self.open_saved(item)
        self.display.close()
        self.app.processEvents()
        self.assertTrue(saved.chk_show_source.isChecked())
        self.window.display_experiment_item(self.source_id)
        reopened = self.window.stack_display_windows[self.source_id]
        self.assertEqual(list(shown_marks(reopened)), ["zprof"])

    def test_marks_stay_where_they_were_measured(self) -> None:
        item = self.save_profile(RECTANGLE)
        layer = self.layer
        mark = layer.item(self.mark_id(item))
        self.assertIsNotNone(mark)
        points = [list(p) for p in mark.record["points"]]
        layer.set_active(True)
        layer.select([mark.object_id])
        self.assertEqual(layer.selected_ids(), [mark.object_id])
        self.assertEqual(mark.handle_points(), [])
        self.assertTrue(layer.nudge(5.0, 5.0))
        layer.begin_drag(mark.object_id, None)
        layer.drag_to(QPointF(30.0, 20.0))
        layer.end_drag()
        layer.set_pin("window")
        self.assertEqual(layer.duplicate_selected(), [])
        self.assertEqual(mark.record["points"], points)
        self.assertEqual(mark.record["pin"], "image")
        self.assertFalse(layer.can_undo())  # nothing changed
        # On every layer of the stack.
        self.display.set_frame(2)
        self.assertTrue(mark.isVisible())
        # It is not saved with the image: the saved profile keeps it.
        layer.add_record({"id": "t", "kind": "text", "points": [[5, 5]], "text": "x"})
        attrs = self.window.experiment.get(self.source_id).stack.data_array.attrs
        self.assertEqual([r["kind"] for r in attrs[DRAWING_METADATA_KEY]], ["text"])
        self.assertEqual(
            saved_records({DRAWING_METADATA_KEY: [mark.record]}), []
        )

    def test_set_scaling_keeps_the_marks_on_their_pixels(self) -> None:
        box, line = self.save_profile(RECTANGLE), self.save_profile(XPS_LINE, "src_line")
        scaling = (  # 0.1 µm per pixel
            {"x": (0.0, 1.3), "y": (0.0, 1.1), "z": (0.0, 2.0)},
            {"x": "", "y": "", "z": ""},
            {"x": "um", "y": "um", "z": ""},
        )
        give_scaling(self.window, self.source_id, scaling)
        geometry = get_analysis_metadata(self.window.experiment.get(box.item_id))["geometry"]
        np.testing.assert_allclose(geometry["physical"], [0.2, 0.3, 0.5, 0.4])
        geometry = get_analysis_metadata(self.window.experiment.get(line.item_id))["geometry"]
        np.testing.assert_allclose(geometry["end_physical"], [1.0, 0.3])
        np.testing.assert_allclose(geometry["xps_scale"]["high_ke_physical"], [0.9, 0.3])
        mark = self.layer.item(self.mark_id(box))
        np.testing.assert_allclose(mark.record["points"], [[0.2, 0.3], [0.7, 0.7]])

    def test_a_mark_that_uneven_steps_would_bend_goes_off_the_image(self) -> None:
        # Its corners went to their new places with straight edges between
        # them: over other pixels than those measured.
        x = np.r_[np.arange(8.0), np.arange(11.0, 27.0, 3.0)]
        for uneven in (x, x[::-1]):
            stack = ImageStack.from_xarray(xr.DataArray(
                np.zeros((2, 12, 14)), dims=("z", "y", "x"), coords={"z": [0.0, 1.0], "y": np.arange(12.0), "x": uneven},
            ), name="uneven")
            self.source_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(self.source_id)
            display = self.window.stack_display_windows[self.source_id]
            self.window._create_backup(self.source_id)
            box = [1.0, 1.0, 24.0, 9.0]
            line = {"type": "line_roi", "start_pixel": [1, 1], "end_pixel": [12, 9]}
            straight = [
                self.save_profile({"type": "rectangular_roi", "physical": box}, "box"),
                self.save_profile({**line, "start_physical": [1.0, 5.0], "end_physical": [23.0, 5.0]}, "level"),
                # Within the even part.
                self.save_profile({"type": "ellipse", "bounds": [1.0, 1.0, 5.0, 5.0]}, "small"),
            ]
            bent = [
                self.save_profile({"type": "ellipse", "bounds": box}, "ellipse"),
                self.save_profile({"type": "polygon", "points": [[1.0, 1.0], [23.0, 1.0], [1.0, 9.0]]}, "polygon"),
                self.save_profile({**line, "start_physical": [1.0, 1.0], "end_physical": [23.0, 9.0]}, "slanted"),
            ]
            places = {item.item_id: get_analysis_metadata(item)["geometry"] for item in straight + bent}
            shown = lambda: {
                mark.record["source"] for mark in display.viewer.drawing_layer.items()
                if mark.kind == PROFILE_KIND and mark.isVisible()
            }
            self.assertEqual(shown(), set(places))
            scaling = (
                {"x": (0.0, 13.0), "y": None, "z": None}, dict.fromkeys("xyz", ""), dict.fromkeys("xyz", "")
            )
            give_scaling(self.window, self.source_id, scaling)
            self.assertEqual(shown(), {item.item_id for item in straight})
            self.assertIn(
                "its steps changed unevenly, so the marks of 3 saved profiles went off the image",
                self.window.statusBar().currentMessage(),
            )
            # The sum rules measure no other pixels under the area's name.
            source = self.window.experiment.get(self.source_id)
            with self.assertRaisesRegex(ValueError, "has no place on the image"):
                self.window._sum_rule_area(bent[0].item_id, [source, source])
            # On the old steps they have their places again.
            self.moved("restore")
            self.assertEqual(shown(), set(places))
            for item_id, place in places.items():
                now = get_analysis_metadata(self.window.experiment.get(item_id))["geometry"]
                for key in ("physical", "bounds", "points", "start_physical", "end_physical"):
                    if key in place:
                        np.testing.assert_allclose(now[key], place[key])

    def test_a_mark_on_steps_that_are_undone_goes_by_when_it_was_measured(self) -> None:
        x = np.r_[np.arange(8.0), np.arange(11.0, 27.0, 3.0)]
        attrs = lambda: self.window.experiment.get(self.source_id).full_stack.data_array.attrs
        for old_file in (False, True):
            stack = ImageStack.from_xarray(xr.DataArray(
                np.zeros((2, 14, 14)), dims=("z", "y", "x"), coords={"z": [0.0, 1.0], "y": np.arange(14.0), "x": x},
            ), name="uneven")
            self.source_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(self.source_id)
            self.window._create_backup(self.source_id)
            before = self.save_profile({"type": "ellipse", "bounds": [1.0, 1.0, 24.0, 9.0]}, "before")
            scaling = (
                {"x": (0.0, 13.0), "y": None, "z": None}, dict.fromkeys("xyz", ""), dict.fromkeys("xyz", "")
            )
            give_scaling(self.window, self.source_id, scaling)
            step = attrs()["pyathina_image_operations"][-1]
            deadline = time.monotonic() + 5.0  # (a clock of 16 ms)
            while now_utc() <= step["created_utc"] and time.monotonic() < deadline:
                time.sleep(0.001)
            after = self.save_profile({"type": "ellipse", "bounds": [1.0, 1.0, 11.0, 9.0]}, "after")
            turned = self.save_profile({"type": "ellipse", "bounds": [2.0, 2.0, 11.0, 9.0]}, "turned")
            place = lambda item: mark_has_place(
                get_analysis_metadata(self.window.experiment.get(item.item_id))["annotation"], attrs()
            )
            self.assertEqual([place(one) for one in (before, after, turned)], [False, True, True])
            if old_file:
                # As athina 1.81.7 left them: no time of the step, no record
                # in the mark, and of a Z profile the steps of its image.
                records = attrs()["pyathina_image_operations"]
                attrs()["pyathina_image_operations"] = [
                    {key: value for key, value in record.items() if key != "created_utc"} for record in records
                ]
                for item, steps in ((before, []), (after, records), (turned, records)):
                    metadata = get_analysis_metadata(self.window.experiment.get(item.item_id))
                    metadata["annotation"].pop("pixels_moved", None)
                    metadata["source"]["history"] = steps
                    self.window.experiment.get(item.item_id).profile.attrs[ANALYSIS_METADATA_KEY] = metadata
                self.assertTrue(place(before))
            else:
                self.moved("turn")
                self.assertFalse(place(after))
            self.moved("restore")
            with self.subTest(old_file=old_file):
                self.assertEqual([place(one) for one in (before, after, turned)], [True, False, False])
                source = self.window.experiment.get(self.source_id)
                self.window._sum_rule_area(before.item_id, [source, source])
                with self.assertRaisesRegex(ValueError, "has no place on the image"):
                    self.window._sum_rule_area(after.item_id, [source, source])

    def test_steps_read_back_and_made_even_leave_a_mark(self) -> None:
        # Of 7779 pixels one changed, and the mark went off the image.
        x = np.arange(14.0) + np.random.default_rng(1).uniform(-0.05, 0.05, 14)
        box = {"type": "ellipse", "bounds": [x[1], 1.0, x[11] - x[1], 9.0]}
        self.assertFalse(bends(box, (x, np.arange(12.0)), (np.linspace(0.0, 13.0, 14), np.arange(12.0))))
        self.assertTrue(bends(box, (x + 0.5 * (np.arange(14) == 6), np.arange(12.0)), (np.arange(14.0), np.arange(12.0))))
        # The pixel where it lies counts, not the mean one: 0.9 of a fine step
        # is nothing beside the mean of all steps, 14.
        y, even, steps = np.arange(12.0), np.arange(40.0), np.r_[np.arange(12.0), 11.0 + 20.0 * np.arange(1, 29)]
        steps[6:12] += 0.9
        small = {"type": "ellipse", "bounds": [2.0, 1.0, 8.0, 9.0]}
        self.assertTrue(bends(small, (even, y), (steps, y)))

    def moved(self, what: str) -> None:
        """Do ``what`` to the source: turn it, restore it, or a console line."""
        yes = patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes)
        with yes, patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
            if what == "turn":
                self.window._overwrite_with_rotation(self.source_id, 90.0, False)
            elif what == "restore":
                self.window.restore_experiment_backup(self.source_id)
            elif what == "undo":
                console = self.window._console_window().console
                console._undo(console._undo_stack.pop())
            else:
                self.window._console_window().run_igor_command(what)
        self.app.processEvents()

    def test_a_mark_goes_when_the_pixels_move_and_comes_back_with_them(self) -> None:
        # It stayed at its old numbers, round pixels it was not measured on.
        item = self.save_profile(RECTANGLE)
        viewer = self.open_saved(item)
        self.window.show_saved_profiles_overview(self.source_id)
        overview = self.window.saved_profile_overview_windows[self.source_id]
        there = shown_marks(self.display)
        self.assertEqual(list(there), ["zprof"])
        for move, back in (
            ("turn", "restore"),
            ("DeletePoints/M=0 0,2, src", "undo"),
            ("DeletePoints/M=1 0,2, src", "undo"),
            ("ImageTransform flipRows src", "undo"),
            ("ImageTransform flipCols src", "undo"),
        ):
            with self.subTest(move):
                self.moved(move)
                self.assertEqual(shown_marks(self.display), {})
                self.assertEqual(overview._drawn_marks, set())
                self.assertFalse(viewer.chk_show_source.isChecked())
                self.assertIn("the mark of 1 saved profile", self.window.statusBar().currentMessage())
                viewer.chk_show_source.click()  # says why, and stays off
                self.assertFalse(viewer.chk_show_source.isChecked())
                self.assertEqual(shown_marks(self.display), {})
                self.assertIn("no place", self.window.statusBar().currentMessage())
                self.moved(back)
                self.assertEqual(shown_marks(self.display), there)
                self.assertEqual(len(overview._drawn_marks), 1)
                self.assertTrue(viewer.chk_show_source.isChecked())

    def test_what_was_measured_on_the_turned_image_goes_with_it(self) -> None:
        early = self.save_profile(RECTANGLE)
        self.moved("turn")
        self.save_profile(ELLIPSE, "src_late")
        self.moved("src = src*2")
        # A profile made from the early one was measured where that was.
        self.window._annotate_saved_analysis(early)
        self.assertEqual(list(shown_marks(self.display)), ["late"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "turned.h5"
            save_experiment_hdf5(self.window.experiment, path)
            opened = load_experiment_hdf5(path)
        image = opened.get(self.source_id).metadata
        self.assertEqual(
            {
                item.name: mark_has_place(get_analysis_metadata(item)["annotation"], image)
                for item in opened.items() if item.profile is not None
            },
            {"src_zprof": False, "src_late": True},
        )
        self.moved("restore")
        self.assertEqual(list(shown_marks(self.display)), ["zprof"])
        # A second turn has no more place for either.
        self.moved("turn")
        self.assertEqual(shown_marks(self.display), {})

    def test_undo_with_no_window_of_the_image_takes_off_what_was_measured_since(self) -> None:
        # Only an open window of the image told the saved profiles of the Undo.
        self.save_profile(RECTANGLE)
        self.moved("ImageTransform flipRows src")
        self.save_profile(ELLIPSE, "src_late")
        self.assertEqual(list(shown_marks(self.display)), ["late"])
        self.display.close()
        self.app.processEvents()
        self.assertEqual(self.window._stack_displays_for_item(self.source_id), [])
        self.moved("undo")
        self.window.display_experiment_item(self.source_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[self.source_id]
        self.assertEqual(list(shown_marks(display)), ["zprof"])
        # As with the image as it was put in its place (w = other in Python).
        early = self.window.experiment.get(self.source_id).full_stack.data_array.copy(deep=True)
        self.moved("ImageTransform flipCols src")
        self.save_profile(POINT, "src_dot")
        self.assertEqual(list(shown_marks(display)), ["dot"])
        display.close()
        self.app.processEvents()
        self.window.script_session.replace("src", early, operation="console")
        self.window.display_experiment_item(self.source_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[self.source_id]
        self.assertEqual(list(shown_marks(display)), ["zprof"])

    def test_a_mark_stays_where_the_coordinates_go_with_the_pixels(self) -> None:
        self.save_profile(RECTANGLE)
        there = shown_marks(self.display)
        session = self.window.script_session
        whole = self.window.experiment.get(self.source_id).full_stack.data_array.copy(deep=True)
        for name, part, stays in (
            ("cut out", whole[:, 2:10, 1:12], True),
            ("binned", whole.coarsen(x=2, y=2).mean(), True),
            ("without its first rows, as numpy counts", whole.values[:, 2:], False),
        ):
            with self.subTest(name):
                self.moved("Smooth 3, src")  # a step before it
                session.replace("src", whole, operation="whole")
                self.app.processEvents()
                session.replace("src", part, operation="part")
                self.app.processEvents()
                self.assertEqual(shown_marks(self.display), there if stays else {})

    def test_delete_and_clear_all_hide_marks_and_undo_brings_them_back(self) -> None:
        box = self.save_profile(RECTANGLE)
        dot = self.save_profile(POINT, "src_dot")
        saved = self.open_saved(box)
        layer = self.layer
        layer.add_record({"id": "t", "kind": "text", "points": [[5, 5]], "text": "x"})
        layer.select([self.mark_id(box)])
        self.assertTrue(layer.delete_selected())
        self.assertEqual(list(shown_marks(self.display)), ["dot"])
        self.assertFalse(self.annotation(box)["shown"])
        self.assertFalse(saved.chk_show_source.isChecked())
        self.assertIsNotNone(self.window.experiment.get(box.item_id))
        self.assertTrue(layer.undo())
        self.assertEqual(set(shown_marks(self.display)), {"zprof", "dot"})
        self.assertTrue(self.annotation(box)["shown"])
        self.assertTrue(saved.chk_show_source.isChecked())
        # Clear all: the drawing goes, the marks hide; one step back.
        self.assertTrue(layer.clear_all())
        self.assertEqual(shown_marks(self.display), {})
        self.assertIsNone(layer.item("t"))
        self.assertFalse(self.annotation(box)["shown"])
        self.assertFalse(self.annotation(dot)["shown"])
        self.assertTrue(layer.undo())
        self.assertEqual(set(shown_marks(self.display)), {"zprof", "dot"})
        self.assertIsNotNone(layer.item("t"))
        # On image brings a hidden mark back too.
        layer.select([self.mark_id(box)])
        layer.delete_selected()
        saved.chk_show_source.setChecked(True)
        self.assertEqual(set(shown_marks(self.display)), {"zprof", "dot"})

    def test_restyling_a_mark_restyles_its_profile(self) -> None:
        item = self.save_profile(RECTANGLE)
        saved = self.open_saved(item)
        self.window.show_saved_profiles_overview(self.source_id)
        overview = self.window.saved_profile_overview_windows[self.source_id]
        layer = self.layer
        layer.select([self.mark_id(item)])
        layer.apply_style({"line_color": "#123456", "line_width": 5.0, "font_size": 20.0})
        annotation = self.annotation(item)
        self.assertEqual(annotation["color"], "#123456")
        self.assertEqual(annotation["style"], {"line_width": 5.0, "font_size": 20.0})
        self.assertEqual(saved.curve.opts["pen"].color().name(), "#123456")
        curve = overview.curve_items["z_profile"][item.item_id]
        self.assertEqual(curve.opts["pen"].color().name(), "#123456")
        self.assertEqual(layer.default_style["line_color"], "#ff3b30")
        # Undo gives the profile its color back.
        self.assertTrue(layer.undo())
        self.assertEqual(self.annotation(item)["color"], self.color(item))
        self.assertNotIn("style", self.annotation(item))
        self.assertEqual(saved.curve.opts["pen"].color().name(), self.color(item))

    def test_a_mark_takes_its_own_label(self) -> None:
        item = self.save_profile(RECTANGLE)
        layer = self.layer
        answers = iter(["Fe edge", "  "])
        layer._ask_profile_label = lambda _parent, _text, _default: next(answers)
        layer.edit_object(self.mark_id(item))
        self.assertEqual(list(shown_marks(self.display)), ["Fe edge"])
        self.assertEqual(self.annotation(item)["text"], "Fe edge")
        # Renaming the profile keeps your label; clearing it gives the name.
        self.window.rename_experiment_item(item.item_id, "src_edge")
        self.assertEqual(list(shown_marks(self.display)), ["Fe edge"])
        layer.edit_object(self.mark_id(item))
        self.assertEqual(list(shown_marks(self.display)), ["edge"])
        self.assertNotIn("text", self.annotation(item))

    def test_renaming_keeps_a_hidden_mark_hidden(self) -> None:
        item = self.save_profile(RECTANGLE)
        self.window.set_analysis_geometry_visible(item.item_id, False)
        self.window.rename_experiment_item(item.item_id, "src_edge")
        self.assertEqual(shown_marks(self.display), {})
        self.window.set_analysis_geometry_visible(item.item_id, True)
        self.assertEqual(list(shown_marks(self.display)), ["edge"])

    def test_every_window_of_the_image_shows_the_marks(self) -> None:
        item = self.save_profile(RECTANGLE)
        self.window.display_experiment_item(self.source_id)
        second = next(
            window
            for window in self.window._stack_displays_for_item(self.source_id)
            if window is not self.display
        )
        self.assertEqual(list(shown_marks(second)), ["zprof"])
        self.layer.select([self.mark_id(item)])
        self.layer.delete_selected()
        self.assertEqual(shown_marks(second), {})

    def test_a_window_without_a_new_mark_does_not_hide_it(self) -> None:
        item = self.save_profile(RECTANGLE)
        records = [
            record for record in self.layer.records()
            if record["kind"] != PROFILE_KIND
        ]
        self.window._save_drawing_state(self.source_id, records)
        self.assertTrue(self.annotation(item)["shown"])
        self.assertEqual(list(shown_marks(self.display)), ["zprof"])

    def test_profiles_saved_before_show_no_mark_until_asked(self) -> None:
        item = self.save_profile(RECTANGLE)
        metadata = get_analysis_metadata(item)
        del metadata["annotation"]["shown"]  # as athina saved them before
        item.profile.attrs[ANALYSIS_METADATA_KEY] = metadata
        self.window._refresh_source_annotations(self.source_id)
        self.assertEqual(shown_marks(self.display), {})
        self.assertTrue(self.layer.item(self.mark_id(item)).record["hidden"])
        self.assertFalse(self.open_saved(item).chk_show_source.isChecked())

    def test_marks_are_saved_with_the_experiment(self) -> None:
        box = self.save_profile(RECTANGLE)
        cut = self.save_profile(LINE, "src_cut", show=False)
        layer = self.layer
        layer.select([self.mark_id(box)])
        layer.apply_style({"line_color": "#00aa00", "dash": "dash"})
        layer._ask_profile_label = lambda *_args: "A"
        layer.edit_object(self.mark_id(box))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "marks.h5"
            save_experiment_hdf5(self.window.experiment, path)
            restored = load_experiment_hdf5(path)
        annotations = {
            item.name: get_analysis_metadata(item)["annotation"]
            for item in restored.items()
            if item.profile is not None
        }
        self.assertEqual(annotations["src_zprof"]["color"], "#00aa00")
        self.assertEqual(annotations["src_zprof"]["style"], {"dash": "dash"})
        self.assertEqual(annotations["src_zprof"]["text"], "A")
        self.assertTrue(annotations["src_zprof"]["shown"])
        self.assertFalse(annotations["src_cut"]["shown"])
        self.assertEqual(annotations["src_cut"]["color"], self.color(cut))

    def test_the_drawing_tools_treat_marks_as_marks(self) -> None:
        item = self.save_profile(RECTANGLE)
        self.window.toggle_drawing_tools(self.display)
        palette = self.window.drawing_palette
        layer = self.layer
        layer.select([self.mark_id(item)])
        self.assertTrue(palette.btn_delete.isEnabled())
        self.assertEqual(palette.btn_delete.toolTip(), f"Hide on image ({native_shortcut_text('Backspace')})")
        self.assertFalse(palette.btn_duplicate.isEnabled())
        self.assertTrue(palette.spin_font.isEnabled())
        self.assertTrue(palette.btn_clear_all.isEnabled())
        menu = layer.build_context_menu()
        texts = {action.text(): action for action in menu.actions() if action.text()}
        self.assertIn("Edit label…", texts)
        self.assertIn("Hide on image", texts)
        self.assertFalse(texts["Duplicate"].isEnabled())
        self.assertFalse(texts["Pin to window"].isEnabled())
        dispose(menu)
        text_id = layer.add_record({"kind": "text", "points": [[2, 2]], "text": "x"})
        layer.select([text_id, self.mark_id(item)])
        self.assertEqual(palette.btn_delete.toolTip(), f"Delete ({native_shortcut_text('Backspace')})")
        palette.close()


if __name__ == "__main__":
    unittest.main()
