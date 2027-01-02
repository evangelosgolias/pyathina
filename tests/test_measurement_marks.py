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
from unittest.mock import MagicMock, patch

from PyQt6.QtWidgets import QApplication, QDialog

from pyathina.info_cursor import info_cursor_for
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
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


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

    def test_y_in_another_unit_of_length_is_converted(self) -> None:
        # 5 µm were 4000.001, and 45° were 89.94° (2026-12-27).
        units = mark_units("µm", "nm")
        values = mark_values([[0.0, 0.0], [3.0, 4000.0]], units=units)
        self.assertAlmostEqual(values["raw_distance"], 5.0)
        self.assertEqual((values["raw_dx"], values["raw_dy"]), (3.0, 4000.0))
        self.assertAlmostEqual(values["scaled_dy"], 4.0)
        self.assertAlmostEqual(values["reciprocal_distance"], 0.2)
        angle = mark_values([[1.0, 1000.0], [1.0, 0.0], [0.0, 0.0]], units=units)["angle_degrees"]
        self.assertAlmostEqual(angle, 45.0)
        mark = {"kind": "distance", "points": [[0.0, 0.0], [3.0, 4000.0]]}
        self.assertEqual(mark_labels(mark, units)[0], "D = 5 µm")
        self.assertEqual(mark_labels({**mark, "space": "reciprocal"}, units)[0], "R = 0.2 µm⁻¹")

    def test_distances_across_inverse_lengths(self) -> None:
        # An FFT with 3 and 4 periods in 50 nm: 10 nm, in whatever units its axes are.
        for unit, size in (("1/nm", 1.0), ("nm⁻¹", 1.0), ("nm^-1", 1.0), ("1/µm", 1000.0), ("1/Å", 0.1)):
            units = mark_units("1/nm", unit)
            mark = {"kind": "distance", "points": [[0.0, 0.0], [0.06, 0.08 * size]], "space": "reciprocal"}
            self.assertEqual(mark_labels(mark, units)[0], "R = 10 nm", unit)
        for pair in (("1/nm", "nm"), ("1/nm", "1/eV"), ("1/nm", "")):
            self.assertIsNone(mark_units(*pair).y_factor, pair)

    def test_no_distance_and_no_angle_across_angles_and_energies(self) -> None:
        units = mark_units("deg", "eV")
        points = [[0.0, 90.0], [3.0, 94.0], [3.0, 90.0]]
        values = mark_values(points, units=units)
        self.assertTrue(math.isnan(values["raw_distance"]))
        self.assertIsNone(values["angle_degrees"])
        mark = {"kind": "distance", "points": points[:2], "note": "here"}
        self.assertEqual(mark_labels(mark, units)[0], "Δx = 3 deg, Δy = 4 eV  here")
        self.assertEqual(mark_labels({**mark, "name": "gap"}, units)[1], "gap: Δx = 3 deg, Δy = 4 eV")
        self.assertEqual(
            mark_labels({**mark, "space": "reciprocal"}, units)[1], "1/Δx = 0.3333333 deg⁻¹, 1/Δy = 0.25 eV⁻¹"
        )
        self.assertEqual(mark_labels({"kind": "angle", "points": points}, units)[0], "Angle undefined")
        # Level or upright: in the unit of its own axis, as line profiles.
        for end, text in (([3.0, 90.0], "D = 3 deg"), ([0.0, 90.5], "D = 0.5 eV")):
            self.assertEqual(mark_labels({"kind": "distance", "points": [[0.0, 90.0], end]}, units)[0], text)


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
        # 5 um that Set scale… made 10: of what, it does not say.
        self.assertEqual(mark["label"], "w = 10  n")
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


    def test_malformed_marks_are_left_out(self) -> None:
        # Metadata edited by hand: the image still shows, without them.
        records = saved_records({MEASUREMENT_METADATA_KEY: [
            {"type": "distance", "points": [10, 20, 30, 40]},
            {"type": "distance", "points": [[1, 2], [3, 4]], "layer": float("inf")},
        ]})
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0]["layer"])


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
        dispose(self.widget)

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

    def test_an_unnamed_angle_keeps_its_plain_label(self) -> None:
        record = mark_to_drawing(saved_mark(
            id="ang", type="angle", points=[[0, 0], [4, 0], [0, 0.5]]
        ))
        record["points"] = [[4, 0], [0, 4], [0, 0]]
        self.layer.add_record(record, select=False)
        label = self.layer.item("ang").label_text()
        self.assertNotIn("=", label)
        prompts = []
        self.answers.append("")
        self.layer._ask_mark_label = lambda *args: (prompts.append(args), self.answers.pop(0))[1]
        undo_steps = len(self.layer._undo)
        self.layer.edit_object("ang")
        self.assertEqual(prompts[0][1:], ("", "angle", ""))  # shown, kind, default
        self.assertEqual(self.layer.item("ang").label_text(), label)
        self.assertEqual(len(self.layer._undo), undo_steps)

    def test_edit_relabels_and_pin_and_style_leave_marks_alone(self) -> None:
        self.add_mark("a")
        self.answers.append("L")
        self.layer.edit_object("a")
        self.assertEqual(self.layer.item("a").label_text(), "L = 5 nm")
        self.answers.append("   ")  # empty: back to the automatic D
        self.layer.edit_object("a")
        self.assertEqual(self.layer.records()[0]["name"], "")
        self.assertEqual(self.layer.item("a").label_text(), "D = 5 nm")
        undo_steps = len(self.layer._undo)
        self.answers.append("D")  # OK on what the dialog shows: no change
        self.layer.edit_object("a")
        self.assertEqual(self.layer.records()[0]["name"], "")
        self.assertEqual(len(self.layer._undo), undo_steps)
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
        dispose(menu)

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


class MarkWindowTests(MainWindowTestCase):
    """Marks in the application: saved under their key, shown per layer."""

    def setUp(self) -> None:
        super().setUp()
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

    def attrs(self):
        return self.window.experiment.get(self.item_id).stack.data_array.attrs

    def test_a_calibration_that_comes_to_the_factor_one_stays(self) -> None:
        # Of 5 µm set to 2.5: on half the scale its factor is 1, which was
        # taken for none, and the next change of scale made it 10.
        self.window.start_active_measurement("distance")
        first, second, _corner = self.display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        self.display.save_measurement_mark("distance")
        self.display.set_measurement_scale(2.5)
        self.display.save_measurement_mark("distance")
        for end, plain in ((5.0, 2.5), (20.0, 10.0)):
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {"x": (0.0, end), "y": (0.0, end), "z": (0.0, 1.0)}, dict.fromkeys("xyz", ""), {"x": "um", "y": "um", "z": ""},
            )
            with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
                self.window.set_item_scaling(self.item_id)
            raw, calibrated = self.attrs()[MEASUREMENT_METADATA_KEY]
            self.assertAlmostEqual(raw["values"]["scaled_distance"], plain)
            self.assertAlmostEqual(calibrated["values"]["scaled_distance"], 2.5)
            self.assertEqual(calibrated["label"], "D = 2.5")  # (in no unit that is known)
            self.assertAlmostEqual(self.display.measurement_values()["scaled_distance"], 2.5)
        # Set to what the axes give: that takes the calibration off.
        self.display.set_measurement_scale(10.0)
        self.assertNotEqual(self.display.save_measurement_mark("distance")["label"], "D = 10")

    def test_a_mark_of_an_older_file_is_calibrated_by_its_factor(self) -> None:
        for factor, calibrated in ((1.0, False), (2.0, True)):
            old = {key: value for key, value in saved_mark(scale_factor=factor).items() if key != "calibrated"}
            self.assertIs(mark_to_drawing(old)["calibrated"], calibrated)

    def test_set_scale_takes_a_distance_of_nanometres_in_metres(self) -> None:
        # Its field had 8 decimals: 5 nm on axes in m came up as 1e-8, and
        # could not be typed (2026-12-13).
        stack = ImageStack(np.zeros((1, 11, 11)), name="metres").with_linear_axis_ranges(
            x_range=(0.0, 1e-8), y_range=(0.0, 1e-8), axis_units={"x": "m", "y": "m"}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.start_active_measurement("distance")
        first, second, _corner = display.viewer.measurement_targets
        first.setPos(1e-9, 1e-9)
        second.setPos(4e-9, 5e-9)  # 5 nm apart
        asked = []

        def ask(_parent, _title, _label, value, low, high, decimals):
            asked.append((value, decimals))
            return round(6.25e-9, decimals), True  # typed, as the field keeps it

        with patch("PyQt6.QtWidgets.QInputDialog.getDouble", side_effect=ask):
            self.window.set_active_measurement_scale()
        value, decimals = asked[0]
        self.assertAlmostEqual(round(value, decimals) / 5e-9, 1.0, places=4)
        values = display.measurement_values()
        self.assertAlmostEqual(values["raw_distance"] / 5e-9, 1.0)
        self.assertAlmostEqual(values["scaled_distance"] / 6.25e-9, 1.0, places=4)

    def image_with_units(self, x_units: str, y_units: str, y_end: float):
        stack = ImageStack(np.zeros((1, 11, 11)), name="unlike").with_linear_axis_ranges(
            x_range=(0.0, 10.0), y_range=(0.0, y_end), axis_units={"x": x_units, "y": y_units}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.start_active_measurement("distance")
        return self.window.experiment.get(item_id), self.window.stack_display_windows[item_id]

    def test_the_report_and_the_mark_of_unlike_axes(self) -> None:
        _item, display = self.image_with_units("µm", "nm", 10000.0)
        for target, point in zip(display.viewer.measurement_targets, ((1.0, 2000.0), (4.0, 6000.0))):
            target.setPos(*point)
        report = display.measurement_report.lbl_values.text().splitlines()
        self.assertEqual(report[1:4], ["  distance = 5 µm", "  Δx = 3 µm", "  Δy = 4000 nm"])
        self.assertEqual(report[5:8], ["  D distance = 5 µm", "  D horizontal = 3 µm", "  D vertical = 4 µm"])
        self.assertEqual(display.measurement_label("distance"), "D = 5 µm")
        self.assertEqual(display.save_measurement_mark("distance")["label"], "D = 5 µm")

        _item, display = self.image_with_units("deg", "eV", 10.0)
        for target, point in zip(display.viewer.measurement_targets, ((1.0, 2.0), (4.0, 6.0))):
            target.setPos(*point)
        report = display.measurement_report.lbl_values.text().splitlines()
        self.assertEqual(report[1:4], ["  distance = undefined", "  Δx = 3 deg", "  Δy = 4 eV"])
        self.assertEqual(display.save_measurement_mark("distance")["label"], "Δx = 3 deg, Δy = 4 eV")
        with (
            patch("PyQt6.QtWidgets.QInputDialog.getDouble") as ask,
            patch("pyathina.app_measurement.QMessageBox.warning") as said,
        ):
            self.window.set_active_measurement_scale()
        ask.assert_not_called()
        self.assertIn("different units", said.call_args.args[2])

    def test_a_calibrated_distance_keeps_its_value_in_another_unit(self) -> None:
        # Set Dataset Scaling of y from nm to µm: the same place, the same value.
        item, display = self.image_with_units("µm", "nm", 10000.0)
        for target, point in zip(display.viewer.measurement_targets, ((1.0, 2000.0), (4.0, 6000.0))):
            target.setPos(*point)
        display.set_measurement_scale(50.0)
        self.assertEqual(display.save_measurement_mark("distance")["label"], "D = 50")
        with patch("pyathina.app_scaling.run_dialog", return_value=True), patch(
            "pyathina.app_scaling.DatasetScalingDialog"
        ) as dialog:
            dialog.return_value.scaling.return_value = (
                {"x": (0.0, 10.0), "y": (0.0, 10.0), "z": None}, {}, {"x": "µm", "y": "µm"},
            )
            self.window.set_item_scaling(item.item_id)
        self.assertAlmostEqual(display.measurement_values()["scaled_distance"], 50.0)
        [mark] = display.measurement_marks()
        np.testing.assert_allclose(mark["points"], [[1.0, 2.0], [4.0, 6.0]])
        self.assertAlmostEqual(mark["values"]["scaled_distance"], 50.0)

    def test_a_level_line_moved_with_shift_keeps_its_distance(self) -> None:
        # Both cursors go along: y + (new - old) was not the new y in half
        # the moves, and "distance = undefined" stood there (2026-12-27).
        from PyQt6.QtCore import Qt

        _item, display = self.image_with_units("deg", "eV", 7.3)
        first = display.viewer.measurement_targets[0]
        with patch.object(QApplication, "keyboardModifiers", return_value=Qt.KeyboardModifier.ShiftModifier):
            for point in ((1.3, 2.1), (4.7, 5.9), (2.2, 0.7), (3.9, 6.1), (1.1, 3.3), (2.6, 4.9)):
                first.setPos(*point)
                values = display.measurement_values()
                self.assertEqual(values["raw_dy"], 0.0)
                self.assertAlmostEqual(values["raw_distance"], 4.0)
        self.assertEqual(display.measurement_label("distance"), "D = 4 deg")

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

    def test_marks_and_drawing_stay_on_their_pixels_when_scaling_changes(self) -> None:
        self.window.start_active_measurement("distance")
        first, second, _corner = self.display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        record = self.display.save_measurement_mark("distance")
        # A mark calibrated with Set scale… (5 µm read as 2.5).
        self.display.set_measurement_scale(2.5)
        calibrated = self.display.save_measurement_mark("distance")
        layer = self.display.viewer.drawing_layer
        layer.add_record({
            "id": "t", "kind": "text", "points": [[5, 5]], "text": "x"
        })
        self.window.display_experiment_item(self.item_id)  # a second window
        other = next(
            window
            for window in self.window.additional_stack_display_windows.values()
            if window.item_id == self.item_id
        )
        # It draws apart from the first: a text and a calibrated mark of its own.
        other_layer = other.viewer.drawing_layer
        other_layer.add_record({
            "id": "t2", "kind": "text", "points": [[5, 5]], "text": "y"
        })
        other_layer.add_record(
            mark_to_drawing({**calibrated, "id": "m2"}), select=False
        )
        dialog = MagicMock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.scaling.return_value = (
            {"x": (0.0, 20.0), "y": (0.0, 20.0), "z": (0.0, 1.0)},
            {"x": "", "y": "", "z": ""},
            {"x": "nm", "y": "nm", "z": ""},
        )
        with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
            self.window.set_item_scaling(self.item_id)
        mark, kept = self.attrs()[MEASUREMENT_METADATA_KEY]
        self.assertEqual(mark["points"], [[2.0, 4.0], [8.0, 12.0]])
        self.assertEqual(mark["label"], "D = 10 nm")
        self.assertEqual(kept["label"], "D = 2.5")  # its value stays
        self.assertEqual(self.attrs()[DRAWING_METADATA_KEY][0]["points"], [[10.0, 10.0]])
        layer = self.display.viewer.drawing_layer
        self.assertEqual(layer.item(record["id"]).label_text(), "D = 10 nm")
        self.assertEqual(layer.item(calibrated["id"]).label_text(), "D = 2.5")
        # Measure keeps its cursors on their pixels, and its calibration
        # still reads 2.5 between them.
        values = self.display.measurement_values()
        self.assertEqual(values["points"][:2], [(2.0, 4.0), (8.0, 12.0)])
        self.assertAlmostEqual(values["raw_distance"], 10.0)
        self.assertAlmostEqual(values["scaled_distance"], 2.5)
        # The other window shows the new scale too, and its own drawing
        # stays on its pixels as well: the text moves, the mark keeps its
        # calibrated value.
        self.assertEqual(float(other.stack.x_coords[-1]), 20.0)
        self.assertIsNone(other_layer.item("t"))  # the first window's
        self.assertEqual(other_layer.item("t2").record["points"], [[10.0, 10.0]])
        self.assertEqual(other_layer.item("m2").label_text(), "D = 2.5")
        # An edit there changes its own drawing, not the image's.
        other_layer.select(["t2"])
        self.assertTrue(other_layer.nudge(1.0, 0.0))
        (x, y), = next(r for r in other.own_drawing if r["id"] == "t2")["points"]
        self.assertLess(abs(x - 10.0), 1.0)
        self.assertNotEqual(x, 10.0)
        self.assertEqual(y, 10.0)
        self.assertEqual(
            [r["id"] for r in self.attrs()[DRAWING_METADATA_KEY]], ["t"]
        )
        self.assertEqual(self.attrs()[DRAWING_METADATA_KEY][0]["points"], [[10.0, 10.0]])

    def test_the_drawing_tools_call_off_a_pending_profile(self) -> None:
        # Z-profile without an area arms a rectangle; the drawing tools stop
        # that drawing, so a later ROI change must not open a profile.
        self.window._arm_profile_drawing(self.display, "rectangle", "z", "Draw")
        self.assertIn(self.item_id, self.window._pending_profile_after_draw)
        self.window.processing.select_draw_mode("rectangle")
        self.display.viewer.drawing_layer.set_active(True)
        self.assertNotIn(self.item_id, self.window._pending_profile_after_draw)
        self.assertIsNone(self.display.viewer.drawing_mode())
        self.assertFalse(self.window.processing.draw_shape_buttons["rectangle"].isChecked())
        # A background removal waiting for a drawn line is off too.
        self.display.viewer.drawing_layer.set_active(False)
        self.window._pending_background_removal = {"item_id": self.item_id, "order": 1}
        self.display.viewer.start_line_profile_drawing()
        self.display.viewer.drawing_layer.set_active(True)
        self.assertIsNone(self.window._pending_background_removal)

    def test_stacking_order_stays_and_a_second_window_draws_apart(self) -> None:
        self.window.start_active_measurement("distance")
        first, second, _corner = self.display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        mark = self.display.save_measurement_mark("distance")["id"]
        layer = self.display.viewer.drawing_layer
        layer.add_record({
            "id": "r", "kind": "rectangle", "points": [[0, 0], [8, 8]],
            "style": {"fill_opacity": 1.0},
        })
        self.window.display_experiment_item(self.item_id)  # a second window
        other = next(
            window
            for window in self.window.additional_stack_display_windows.values()
            if window.item_id == self.item_id
        )
        # The second window starts with a drawing of its own: empty.
        other_layer = other.viewer.drawing_layer
        self.assertEqual([i.object_id for i in other_layer.items()], [])
        layer.select([mark])
        layer.bring_to_front()
        self.assertEqual([i.object_id for i in layer.items()], ["r", mark])
        self.assertEqual([i.object_id for i in other_layer.items()], [])
        self.assertTrue(layer.can_undo())
        # Opened again, the image shows the same order.
        other.close()
        self.display.close()
        self.app.processEvents()
        self.window.display_experiment_item(self.item_id)
        reopened = self.window.stack_display_windows[self.item_id]
        self.assertEqual(
            [i.object_id for i in reopened.viewer.drawing_layer.items()],
            ["r", mark],
        )

    def test_markers_stay_above_drawn_objects(self) -> None:
        # Cursor A and the measuring targets paint over a filled shape, as
        # they did over saved-profile marks before those were drawings.
        viewer = self.display.viewer
        layer = viewer.drawing_layer
        layer.add_record({
            "id": "r", "kind": "rectangle", "points": [[0, 0], [8, 8]],
            "style": {"fill_opacity": 1.0},
        })
        self.window.toggle_info_cursor()
        cursor = info_cursor_for(self.display)
        group = viewer.plot.vb._pyathina_overlay_group
        top = max(item.zValue() for item in layer.items())
        self.assertGreater(group.zValue(), top)
        for item in (cursor.target, viewer.measurement_targets[0]):
            self.assertIs(item.parentItem(), group)
        # The group has the view's coordinates.
        target = viewer.measurement_targets[0]
        target.setPos(3.0, 4.0)
        viewer.plot.vb.setRange(xRange=(0, 5), yRange=(0, 5), padding=0)
        self.app.processEvents()
        expected = viewer.plot.vb.mapViewToScene(QPointF(3.0, 4.0))
        actual = target.mapToScene(QPointF(0.0, 0.0))
        self.assertAlmostEqual(actual.x(), expected.x(), places=6)
        self.assertAlmostEqual(actual.y(), expected.y(), places=6)

    def test_rois_go_under_drawn_objects_only_while_the_tools_are_open(self) -> None:
        viewer = self.display.viewer
        layer = viewer.drawing_layer
        group = viewer.plot.vb._pyathina_overlay_group
        rois = (viewer.roi, viewer.line_roi, viewer.ellipse_roi, viewer.point_selection)
        for roi in rois:  # a filled shape does not hide them
            self.assertIs(roi.parentItem(), group)
        layer.set_active(True)  # the drawn objects have the mouse
        for roi in rois:
            self.assertIs(roi.parentItem(), viewer.plot.vb.childGroup)
        layer.set_active(False)
        for roi in rois:
            self.assertIs(roi.parentItem(), group)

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
