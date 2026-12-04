"""Measurement marks: distances and angles kept on an image as drawing
objects, saved in the measurement format."""

from __future__ import annotations

import math
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication

from pyathina.app import MainWindow
from pyathina.drawing import (
    DEFAULT_STYLE,
    DRAWING_METADATA_KEY,
    DrawingLayer,
    normalize_record,
    saved_records,
)
from pyathina.measurement_marks import (
    MARK_COLORS,
    MEASUREMENT_METADATA_KEY,
    drawing_to_mark,
    mark_labels,
    mark_to_drawing,
    mark_units,
    mark_values,
    split_records,
)
from pyathina.models import ImageStack


def saved_mark(**changes) -> dict:
    """A mark as athina saved them before marks were drawing objects."""
    record = {
        "id": "m1",
        "type": "distance",
        "points": [[1.0, 2.0], [4.0, 6.0]],
        "label": "D = 5 um",
        "value_label": "D = 5 um",
        "name": "",
        "note": "",
        "color": "#00838f",
        "space": "direct",
        "inverse_two_pi": False,
        "scale_factor": 1.0,
        "values": {},
        "layer": 0,
        "created_utc": "2026-01-01T00:00:00+00:00",
    }
    record.update(changes)
    return record


class ValueTests(unittest.TestCase):
    def test_distance_scaled_and_reciprocal(self) -> None:
        values = mark_values([[1.0, 2.0], [4.0, 6.0]], scale_factor=2.0)
        self.assertEqual(values["raw_distance"], 5.0)
        self.assertEqual(values["scaled_distance"], 10.0)
        self.assertAlmostEqual(values["reciprocal_distance"], 0.1)
        self.assertIsNone(values["angle_degrees"])
        values = mark_values([[0.0, 0.0], [0.0, 2.0]], two_pi=True)
        self.assertAlmostEqual(values["reciprocal_distance"], math.pi)
        self.assertEqual(values["reciprocal_dx"], math.inf)
        # Exactly zero only: 5 nm in metres still has an inverse.
        values = mark_values([[0.0, 0.0], [5e-9, 0.0]])
        self.assertAlmostEqual(values["reciprocal_distance"], 2e8)

    def test_angle_at_the_corner(self) -> None:
        values = mark_values([[2.0, 1.0], [1.0, 2.0], [1.0, 1.0]])
        self.assertAlmostEqual(values["angle_degrees"], 90.0)
        values = mark_values([[1.0, 1.0], [1.0, 2.0], [1.0, 1.0]])
        self.assertIsNone(values["angle_degrees"])  # an arm of length 0

    def test_units_only_when_both_axes_agree(self) -> None:
        self.assertEqual(mark_units("nm", " nm"), "nm")
        self.assertEqual(mark_units("nm", "eV"), "")


class LabelTests(unittest.TestCase):
    def test_direct_reciprocal_named_and_noted(self) -> None:
        record = mark_to_drawing(saved_mark())
        self.assertEqual(mark_labels(record, "um"), ("D = 5 um", "D = 5 um"))
        record["space"] = "reciprocal"
        record["inverse_two_pi"] = True
        label, _ = mark_labels(record, "um")
        self.assertEqual(label, f"R = {2.0 * math.pi / 5.0:.7g} um⁻¹")
        record.update(space="direct", name="a", note="twin wall")
        self.assertEqual(
            mark_labels(record, "um"), ("a = 5 um  twin wall", "a = 5 um")
        )

    def test_angle_labels(self) -> None:
        record = mark_to_drawing(saved_mark(
            type="angle", points=[[2.0, 1.0], [1.0, 2.0], [1.0, 1.0]]
        ))
        self.assertEqual(mark_labels(record, "um")[0], "90°")
        record["name"] = "θ"
        self.assertEqual(mark_labels(record, "um")[0], "θ = 90°")
        record.update(name="", points=[[1.0, 1.0], [1.0, 2.0], [1.0, 1.0]])
        self.assertEqual(mark_labels(record, "um")[0], "Angle undefined")


class ConversionTests(unittest.TestCase):
    def test_saved_mark_round_trip(self) -> None:
        drawing = normalize_record(mark_to_drawing(saved_mark(
            layer=3, name="w", note="n", scale_factor=2.0
        )))
        self.assertEqual(drawing["kind"], "distance")
        self.assertEqual(drawing["pin"], "image")
        self.assertEqual(drawing["layer"], 3)
        self.assertEqual(drawing["style"]["line_color"], MARK_COLORS["distance"])
        self.assertEqual(drawing["style"]["line_width"], 3.0)
        mark = drawing_to_mark(drawing, "um")
        self.assertEqual(mark["type"], "distance")
        self.assertEqual(mark["points"], [[1.0, 2.0], [4.0, 6.0]])
        self.assertEqual(mark["label"], "w = 10 um  n")
        self.assertEqual(mark["values"]["scaled_distance"], 10.0)
        self.assertEqual(mark["layer"], 3)
        self.assertEqual(mark["created_utc"], "2026-01-01T00:00:00+00:00")
        # Its color and style come back as they were saved.
        mark["color"] = "#123456"
        again = normalize_record(mark_to_drawing(mark))
        self.assertEqual(again["style"]["line_color"], "#123456")

    def test_marks_are_pinned_to_the_image_and_keep_their_points(self) -> None:
        record = normalize_record(mark_to_drawing(saved_mark(
            type="angle", points=[[0, 0], [1, 0], [0, 1], [5, 5]]
        )))
        self.assertEqual(len(record["points"]), 3)
        record = normalize_record({**record, "pin": "window"})
        self.assertEqual(record["pin"], "image")
        self.assertIsNone(normalize_record(mark_to_drawing(
            saved_mark(points=[[1.0, 2.0]])
        )))

    def test_split_and_saved_records(self) -> None:
        text = normalize_record({
            "id": "t", "kind": "text", "points": [[1, 1]], "text": "hello"
        })
        mark = normalize_record(mark_to_drawing(saved_mark()))
        drawings, marks = split_records([text, mark], "um")
        self.assertEqual([r["id"] for r in drawings], ["t"])
        self.assertEqual([r["id"] for r in marks], ["m1"])
        self.assertEqual(marks[0]["label"], "D = 5 um")
        attrs = {
            DRAWING_METADATA_KEY: drawings,
            MEASUREMENT_METADATA_KEY: marks,
        }
        self.assertEqual(
            [(r["id"], r["kind"]) for r in saved_records(attrs)],
            [("t", "text"), ("m1", "distance")],
        )
        # A mark saved without an id reads the same every time.
        attrs[MEASUREMENT_METADATA_KEY] = [{**marks[0], "id": ""}]
        self.assertEqual(saved_records(attrs), saved_records(attrs))


class MarkLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.widget = pg.GraphicsLayoutWidget()
        self.vb = self.widget.addViewBox()
        self.vb.setRange(xRange=(0, 100), yRange=(0, 100), padding=0)
        self.widget.resize(420, 420)
        self.widget.show()
        self.app.processEvents()
        self.answers: list = []
        self.layer = DrawingLayer(
            self.vb, parent=self.widget, mark_editor=self._ask
        )
        self.layer.mark_units = "nm"
        self.layer.set_active(True)
        self.addCleanup(self._close)

    def _close(self) -> None:
        self.layer.cleanup()
        self.widget.close()
        self.widget.deleteLater()
        self.app.processEvents()

    def _ask(self, _parent, *_current):
        return self.answers.pop(0) if self.answers else None

    def add_mark(self, object_id, layer=0, **changes) -> str:
        record = mark_to_drawing(saved_mark(id=object_id, layer=layer, **changes))
        return self.layer.add_record(record, select=False)

    def test_marks_show_on_their_own_layer(self) -> None:
        self.layer.set_current_layer(0)
        self.add_mark("a", layer=0)
        self.add_mark("b", layer=1)
        self.add_mark("all", layer=None)
        self.layer.add_record({
            "id": "t", "kind": "text", "points": [[5, 5]], "text": "x"
        })
        shown = {i.object_id for i in self.layer.items() if i.isVisible()}
        self.assertEqual(shown, {"a", "all", "t"})
        self.layer.select_all()
        self.assertEqual(set(self.layer.selected_ids()), {"a", "all", "t"})
        self.layer.set_current_layer(1)
        self.assertEqual(set(self.layer.selected_ids()), {"all", "t"})
        self.layer.select(["a", "b"])
        self.assertEqual(self.layer.selected_ids(), ["b"])
        # Clear all removes what shows; the marks of layer 0 stay.
        self.assertTrue(self.layer.clear_all())
        self.assertEqual([r["id"] for r in self.layer.records()], ["a"])
        self.layer.undo()
        self.assertEqual(len(self.layer.records()), 4)

    def test_the_label_follows_the_points(self) -> None:
        self.add_mark("a")
        mark = self.layer.item("a")
        self.assertEqual(mark.label_text(), "D = 5 nm")
        self.layer.select(["a"])
        start = mark.screen_points()[1]
        # Drag the second end 4 data units to the right (the view is 420 px
        # for 100 units).
        self.layer.begin_drag("a", 1)
        self.layer.drag_to(
            self.layer.to_screen([8.0, 6.0], "image") - start
        )
        self.layer.end_drag()
        self.assertEqual(mark.label_text(), f"D = {math.hypot(7, 4):.7g} nm")
        [record] = self.layer.records()
        self.assertTrue(np.allclose(record["points"][1], [8.0, 6.0]))

    def test_edit_relabels_and_pin_and_style_leave_marks_alone(self) -> None:
        self.add_mark("a")
        self.answers.append("L")
        self.layer.edit_object("a")
        self.assertEqual(self.layer.item("a").label_text(), "L = 5 nm")
        self.answers.append("   ")  # empty: unchanged
        self.layer.edit_object("a")
        self.assertEqual(self.layer.records()[0]["name"], "L")
        self.layer.select(["a"])
        self.layer.set_pin("window")
        self.assertEqual(self.layer.records()[0]["pin"], "image")
        self.layer.apply_style({"line_color": "#00ff00"})
        self.assertEqual(self.layer.records()[0]["style"]["line_color"], "#00ff00")
        self.assertEqual(self.layer.default_style["line_color"],
                         DEFAULT_STYLE["line_color"])
        menu = self.layer.build_context_menu()
        actions = {a.text(): a for a in menu.actions()}
        self.assertIn("Edit label…", actions)
        self.assertFalse(actions["Pin to window"].isEnabled())
        menu.deleteLater()

    def test_angle_label_sits_away_from_the_arms(self) -> None:
        self.add_mark(
            "a", type="angle", points=[[60.0, 50.0], [50.0, 60.0], [50.0, 50.0]]
        )
        mark = self.layer.item("a")
        self.assertEqual(mark.label_text(), "90°")
        corner = mark.screen_points()[2]
        center = mark.label_polygon().boundingRect().center()
        # The arms go right and up (y up in data, down on screen is +):
        # the label goes left and down on screen.
        self.assertLess(center.x(), corner.x())
        self.assertGreater(center.y(), corner.y())
        self.assertEqual(mark.label_angle(), 0.0)
        self.assertEqual(len(mark.handle_points()), 3)

    def test_remove_objects_and_mark_records(self) -> None:
        self.add_mark("a")
        self.add_mark("b", layer=2)
        self.assertEqual([r["id"] for r in self.layer.mark_records()], ["a", "b"])
        self.assertTrue(self.layer.remove_objects(["b"]))
        self.assertFalse(self.layer.remove_objects(["zzz"]))
        self.assertEqual([r["id"] for r in self.layer.mark_records()], ["a"])


class MarkWindowTests(unittest.TestCase):
    """Marks in the application: saved under their key, shown per layer."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        stack = ImageStack(
            np.zeros((2, 11, 11)), name="marked"
        ).with_linear_axis_ranges(
            x_range=(0.0, 10.0), y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        self.item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        self.app.processEvents()

    def tearDown(self) -> None:
        self.window._suppress_close_save_prompt = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def attrs(self):
        return self.window.experiment.get(self.item_id).stack.data_array.attrs

    def test_marks_and_drawing_save_under_their_own_keys(self) -> None:
        self.window.start_active_measurement("distance")
        first, second, _corner = self.display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        record = self.display.save_measurement_mark("distance")
        self.assertEqual(record["label"], "D = 5 um")
        self.assertEqual(
            [m["id"] for m in self.attrs()[MEASUREMENT_METADATA_KEY]],
            [record["id"]],
        )
        self.assertNotIn(DRAWING_METADATA_KEY, self.attrs())
        layer = self.display.viewer.drawing_layer
        layer.add_record({
            "id": "t", "kind": "text", "points": [[5, 5]], "text": "x"
        })
        self.assertEqual(
            [r["id"] for r in self.attrs()[DRAWING_METADATA_KEY]], ["t"]
        )
        self.assertEqual(len(self.attrs()[MEASUREMENT_METADATA_KEY]), 1)
        # The mark shows on its own layer only.
        mark = layer.item(record["id"])
        self.display.set_frame(1)
        self.assertFalse(mark.isVisible())
        self.display.set_frame(0)
        self.assertTrue(mark.isVisible())
        # Removing every mark leaves an empty list (the dataset had marks).
        layer.remove_objects([record["id"]])
        self.assertEqual(self.attrs()[MEASUREMENT_METADATA_KEY], [])

    def test_a_drawing_alone_adds_no_measurement_key(self) -> None:
        self.display.viewer.drawing_layer.add_record({
            "id": "t", "kind": "text", "points": [[5, 5]], "text": "x"
        })
        self.assertNotIn(MEASUREMENT_METADATA_KEY, self.attrs())

    def test_marks_saved_by_older_versions_show_and_move(self) -> None:
        attrs = dict(self.attrs())
        attrs[MEASUREMENT_METADATA_KEY] = [saved_mark()]
        self.window.experiment.get(self.item_id).stack.data_array.attrs = attrs
        self.display.load_drawing()
        layer = self.display.viewer.drawing_layer
        mark = layer.item("m1")
        self.assertIsNotNone(mark)
        self.assertEqual(mark.label_text(), "D = 5 um")
        layer.select(["m1"])
        layer.nudge(10.0, 0.0)
        [saved] = self.attrs()[MEASUREMENT_METADATA_KEY]
        self.assertNotEqual(saved["points"], [[1.0, 2.0], [4.0, 6.0]])
        self.assertEqual(saved["created_utc"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(saved["label"], "D = 5 um")  # moved, not stretched


if __name__ == "__main__":
    unittest.main()
