"""The drawing layer: text and shapes drawn over an image."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QInputDialog,
    QMenu,
)

from pyathina import experiment as experiment_module
from pyathina.color_wheel import WHEEL_MARGIN, WHEEL_RADIUS
from pyathina.drawing import (
    DEFAULT_STYLE,
    DRAWING_METADATA_KEY,
    KEY_KINDS,
    KIND_STYLES,
    LEGACY_COLOR_WHEEL_KEY,
    LEGACY_SCALE_BAR_KEY,
    DrawingItem,
    DrawingLayer,
    legacy_key_records,
    nice_length,
    normalize_record,
    normalize_records,
)
from pyathina.drawing_palette import DrawingPalette
from pyathina.experiment import Experiment, keep_drawing_keys
from pyathina.figure_export import qimage_rgb_array
from pyathina.image_operations import fft_magnitude_stack
from pyathina.measurement_marks import mark_to_drawing
from pyathina.models import ImageStack
from pyathina.plot_marquee import _dispatcher
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

NO_KEYS = Qt.KeyboardModifier.NoModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
# macOS marks the arrow keys as keypad keys.
KEYPAD = Qt.KeyboardModifier.KeypadModifier
COMMAND = Qt.KeyboardModifier.ControlModifier


class FakeMouse:
    """Stand-in for pyqtgraph's click and drag events, in the view box's
    pixel coordinates (the drawing's own coordinates)."""

    def __init__(self, pos, *, start=None, stage="finish", double=False,
                 button=Qt.MouseButton.LeftButton, modifiers=NO_KEYS):
        self._pos = QPointF(*pos)
        self._start = QPointF(*(start if start is not None else pos))
        self._stage = stage
        self._double = double
        self._button = button
        self._modifiers = modifiers
        self.accepted = None

    def pos(self):
        return QPointF(self._pos)

    def buttonDownPos(self):  # noqa: N802 (pyqtgraph API)
        return QPointF(self._start)

    def scenePos(self):  # noqa: N802 (pyqtgraph API)
        return QPointF(self._pos)

    def screenPos(self):  # noqa: N802 (pyqtgraph API)
        return QPointF(10.0, 10.0)

    def button(self):
        return self._button

    def modifiers(self):
        return self._modifiers

    def double(self):
        return self._double

    def isStart(self):  # noqa: N802 (pyqtgraph API)
        return self._stage == "start"

    def isFinish(self):  # noqa: N802 (pyqtgraph API)
        return self._stage == "finish"

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False


def drag(target, start, end, **kwargs) -> None:
    """Press at ``start``, move to ``end`` and release, on ``target``."""
    target.mouseDragEvent(FakeMouse(start, start=start, stage="start", **kwargs))
    target.mouseDragEvent(FakeMouse(end, start=start, stage="move", **kwargs))
    target.mouseDragEvent(FakeMouse(end, start=start, stage="finish", **kwargs))


def click(target, pos, **kwargs) -> FakeMouse:
    event = FakeMouse(pos, **kwargs)
    target.mouseClickEvent(event)
    return event


def key(code, modifiers=NO_KEYS, kind=QEvent.Type.KeyPress) -> QKeyEvent:
    return QKeyEvent(kind, code, modifiers)


def press_ok(dialog) -> int:
    """Stand-in for QDialog.exec: press OK."""
    dialog.findChild(QDialogButtonBox).button(
        QDialogButtonBox.StandardButton.Ok
    ).click()
    return dialog.result()


class RecordTests(unittest.TestCase):
    def test_bad_records_are_left_out(self) -> None:
        for value in (
            "line",
            {"kind": "circle", "points": [[0, 0], [1, 1]]},
            {"kind": "line", "points": [[0, 0]]},
            {"kind": "line", "points": [[0, 0], [float("nan"), 1]]},
            {"kind": "line", "points": [[0, 0], ["a", 1]]},
            {"kind": "line", "points": 5},  # not a list (it raised)
            {"kind": "polygon", "points": [[0, 0], [1, 1]]},
            {"kind": "text", "points": [[0, 0]], "text": "   "},
        ):
            self.assertIsNone(normalize_record(value), value)

    def test_records_are_completed_and_kept_in_range(self) -> None:
        record = normalize_record(
            {
                "kind": "rectangle",
                "pin": "somewhere",
                "points": [[0, 0], [2, 3], [9, 9]],
                "style": {
                    "line_width": 100,
                    "line_color": "not a color",
                    "dash": "zigzag",
                    "fill_color": "",
                    "fill_opacity": 3,
                    "font_size": "big",
                },
            }
        )
        self.assertEqual(record["pin"], "image")
        self.assertEqual(record["points"], [[0.0, 0.0], [2.0, 3.0]])
        style = record["style"]
        self.assertEqual(style["line_width"], 30.0)
        self.assertEqual(style["line_color"], DEFAULT_STYLE["line_color"])
        self.assertEqual(style["dash"], "solid")
        self.assertIsNone(style["fill_color"])
        self.assertEqual(style["fill_opacity"], 1.0)
        self.assertEqual(style["font_size"], DEFAULT_STYLE["font_size"])
        self.assertTrue(record["id"])

    def test_repeated_ids_are_made_unique(self) -> None:
        line = {"id": "a", "kind": "line", "points": [[0, 0], [1, 1]]}
        records = normalize_records([line, dict(line), None, "x"])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["id"], "a")
        self.assertNotEqual(records[1]["id"], "a")
        self.assertEqual(normalize_records("not a list"), [])

    def test_scale_bar_and_wheel_records(self) -> None:
        for length in (None, -2, 0, "long", float("inf")):
            self.assertIsNone(
                normalize_record(
                    {"kind": "scalebar", "points": [[0, 0]], "length": length}
                ),
                length,
            )
        bar = normalize_record(
            {
                "kind": "scalebar",
                "points": [[0.5, 0.5], [1, 1]],
                "length": "2.5",
                "anchor": [0.7, 0.2],
            }
        )
        self.assertEqual(bar["points"], [[0.5, 0.5]])
        self.assertEqual(bar["length"], 2.5)
        self.assertEqual(bar["anchor"], [0.5, 0.0])  # the nearest of 0, ½, 1
        # A white bar over a black label box unless styled otherwise.
        self.assertEqual(bar["style"], KIND_STYLES["scalebar"])
        wheel = normalize_record(
            {
                "kind": "colorwheel",
                "points": [[0.9, 0.1]],
                "radius": 1000,
                "first": 90,
                "last": -90,
            }
        )
        self.assertEqual(wheel["radius"], 400.0)
        self.assertEqual((wheel["first"], wheel["last"]), (-90.0, 90.0))
        self.assertEqual(wheel["anchor"], [1.0, 0.0])
        self.assertEqual(wheel["style"]["line_color"], "#000000")
        plain = normalize_record(
            {"kind": "colorwheel", "points": [[0, 0]], "first": 0, "last": 360}
        )
        self.assertEqual(plain["radius"], WHEEL_RADIUS)
        self.assertEqual((plain["first"], plain["last"]), (0.0, 360.0))

    def test_nice_lengths(self) -> None:
        for value, nice in (
            (0.37, 0.5), (1.4, 1.0), (1.6, 2.0), (3.0, 2.0), (3.3, 5.0),
            (7.5, 10.0), (2e-9, 2e-9),
        ):
            self.assertEqual(nice_length(value), nice, value)
        for value in (0, -1, float("nan"), "x", None):
            self.assertEqual(nice_length(value), 0.0, value)

    def test_old_scale_bar_and_wheel_become_drawing_records(self) -> None:
        bar, wheel = legacy_key_records(
            {
                LEGACY_SCALE_BAR_KEY: {"value": 2.5, "units": "µm", "visible": True},
                LEGACY_COLOR_WHEEL_KEY: {"first": 0, "last": 180, "visible": True},
            }
        )
        self.assertEqual(
            (bar["kind"], bar["pin"], bar["length"]), ("scalebar", "window", 2.5)
        )
        self.assertEqual(
            (wheel["kind"], wheel["pin"], wheel["first"], wheel["last"]),
            ("colorwheel", "window", 0.0, 180.0),
        )
        # Hidden, broken or missing ones are left out.
        self.assertEqual(
            legacy_key_records(
                {
                    LEGACY_SCALE_BAR_KEY: {"value": 2.5, "visible": False},
                    LEGACY_COLOR_WHEEL_KEY: "nonsense",
                }
            ),
            [],
        )
        self.assertEqual(
            legacy_key_records(
                {LEGACY_SCALE_BAR_KEY: {"value": None, "visible": True}}
            ),
            [],
        )
        self.assertEqual(legacy_key_records(None), [])


class DerivedImageTests(unittest.TestCase):
    """A new image made from another keeps only its scale bars and wheels."""

    RECORDS = [
        {"id": "t", "kind": "text", "points": [[0, 0]], "text": "a"},
        {"id": "b", "kind": "scalebar", "points": [[0.9, 0.9]], "length": 1},
        {"id": "w", "kind": "colorwheel", "points": [[0.9, 0.1]]},
        {"id": "r", "kind": "rectangle", "points": [[0, 0], [1, 1]]},
    ]

    def test_the_experiment_knows_the_drawing_key_and_kinds(self) -> None:
        # experiment.py has no Qt, so it keeps its own copy of these.
        self.assertEqual(
            experiment_module.DRAWING_METADATA_KEY, DRAWING_METADATA_KEY
        )
        self.assertEqual(
            tuple(experiment_module.DRAWING_KEY_KINDS), tuple(KEY_KINDS)
        )

    def test_derived_images_keep_only_scale_bars_and_wheels(self) -> None:
        stack = ImageStack(np.zeros((1, 4, 5)), name="source")
        stack.data_array.attrs[DRAWING_METADATA_KEY] = [
            dict(record) for record in self.RECORDS
        ]
        experiment = Experiment()
        derived = experiment.add_stack(
            stack, name="result", kind="processed", derived=True
        )
        for kept in (derived.stack, derived.original_stack):
            self.assertEqual(
                [r["id"] for r in kept.data_array.attrs[DRAWING_METADATA_KEY]],
                ["b", "w"],
            )
        self.assertEqual(len(stack.data_array.attrs[DRAWING_METADATA_KEY]), 4)
        # Loaded images and their copies keep everything.
        loaded = experiment.add_stack(stack, name="loaded")
        copy = experiment.make_copy(loaded.item_id)
        for item in (loaded, copy):
            self.assertEqual(
                len(item.stack.data_array.attrs[DRAWING_METADATA_KEY]), 4
            )

    def test_without_keys_the_drawing_is_left_out(self) -> None:
        attrs = {DRAWING_METADATA_KEY: [dict(self.RECORDS[0])], "other": 1}
        keep_drawing_keys(attrs)
        self.assertEqual(attrs, {"other": 1})
        # Measurement marks belong to the image they were made on too.
        attrs["pyathina_measurements"] = [{"type": "distance", "layer": 37}]
        keep_drawing_keys(attrs)
        self.assertEqual(attrs, {"other": 1})
        keep_drawing_keys(attrs)  # nothing drawn: nothing to do
        self.assertEqual(attrs, {"other": 1})


class LayerTests(unittest.TestCase):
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
        self.answers: list = []  # what the text, length and range dialogs return
        self.layer = DrawingLayer(
            self.vb,
            parent=self.widget,
            text_editor=self._ask,
            length_editor=self._ask,
            range_editor=self._ask,
        )
        self.layer.set_active(True)
        self.changes: list = []
        self.layer.changed.connect(self.changes.append)
        self.addCleanup(self._close)

    def _close(self) -> None:
        self.layer.cleanup()
        dispose(self.widget)

    def _ask(self, _parent, *_current):
        return self.answers.pop(0) if self.answers else None

    def add(self, kind, *points, pin="image", **extra) -> str:
        """Add an object from points in view-box pixels."""
        return self.layer.add_record(
            {
                "kind": kind,
                "pin": pin,
                "points": [
                    self.layer.from_screen(QPointF(*point), pin)
                    for point in points
                ],
                **extra,
            }
        )

    def screen(self, object_id) -> list[tuple[float, float]]:
        return [
            (round(p.x(), 3), round(p.y(), 3))
            for p in self.layer.item(object_id).screen_points()
        ]

    def zoom(self, x_range, y_range) -> None:
        self.vb.setRange(xRange=x_range, yRange=y_range, padding=0)
        self.vb.updateMatrix()
        self.app.processEvents()

    # ------------------------------------------------------------ tools
    def test_rectangle_tool_makes_a_selected_rectangle(self) -> None:
        self.layer.set_tool("rectangle")
        drag(self.layer.canvas, (150, 120), (50, 60))
        [record] = self.layer.records()
        self.assertEqual(record["kind"], "rectangle")
        self.assertEqual(record["pin"], "image")
        self.assertEqual(self.screen(record["id"]), [(50, 60), (150, 120)])
        self.assertEqual(self.layer.selected_ids(), [record["id"]])
        self.assertEqual(self.layer.tool(), "select")
        self.assertEqual(len(self.changes), 1)

    def test_shift_makes_squares_and_45_degree_lines(self) -> None:
        self.layer.set_tool("ellipse")
        drag(self.layer.canvas, (50, 60), (150, 90), modifiers=SHIFT)
        ellipse = self.layer.records()[-1]
        self.assertEqual(self.screen(ellipse["id"]), [(50, 60), (150, 160)])
        self.layer.set_tool("line")
        drag(self.layer.canvas, (50, 50), (150, 60), modifiers=SHIFT)
        line = self.layer.records()[-1]
        (_x0, y0), (_x1, y1) = self.screen(line["id"])
        self.assertAlmostEqual(y0, y1)

    def test_arrow_tool_draws_a_line_with_a_head_at_its_end(self) -> None:
        self.layer.set_tool("arrow")
        drag(self.layer.canvas, (50, 50), (150, 80))
        arrow = self.layer.records()[-1]
        self.assertEqual(arrow["kind"], "line")
        self.assertTrue(arrow["style"]["arrow_end"])
        self.assertFalse(arrow["style"]["arrow_start"])
        # A plain line drawn next has no heads.
        self.layer.set_tool("line")
        drag(self.layer.canvas, (50, 150), (150, 180))
        self.assertFalse(self.layer.records()[-1]["style"]["arrow_end"])

    def test_a_click_without_dragging_makes_no_shape(self) -> None:
        self.layer.set_tool("rectangle")
        drag(self.layer.canvas, (50, 50), (51, 51))
        self.assertEqual(self.layer.records(), [])
        self.assertEqual(self.changes, [])

    def test_text_tool_asks_for_the_text(self) -> None:
        self.layer.set_tool("text")
        click(self.layer.canvas, (80, 90))  # cancelled: nothing
        self.assertEqual(self.layer.records(), [])
        self.answers = ["Fe L3\nedge"]
        click(self.layer.canvas, (80, 90))
        [record] = self.layer.records()
        self.assertEqual(record["kind"], "text")
        self.assertEqual(record["text"], "Fe L3\nedge")
        self.assertEqual(self.screen(record["id"]), [(80, 90)])
        # Double-click edits it.
        self.answers = ["Co"]
        item = self.layer.item(record["id"])
        inside = item.outline_rect().center()
        click(item, (inside.x(), inside.y()), double=True)
        self.assertEqual(self.layer.records()[0]["text"], "Co")

    def test_polygon_by_clicks_finishes_with_return_double_click_or_first_corner(
        self,
    ) -> None:
        corners = ((50, 50), (150, 50), (150, 150))
        # Return
        self.layer.set_tool("polygon")
        for corner in corners:
            click(self.layer.canvas, corner)
        self.assertTrue(self.layer.polygon_in_progress())
        self.assertTrue(self.layer.handle_key(key(Qt.Key.Key_Return)))
        self.assertEqual(self.screen(self.layer.records()[-1]["id"]), list(corners))
        # Double-click (the second click of it comes as a double click)
        self.layer.set_tool("polygon")
        for corner in corners:
            click(self.layer.canvas, corner)
        click(self.layer.canvas, corners[-1], double=True)
        self.assertEqual(self.screen(self.layer.records()[-1]["id"]), list(corners))
        # Click on the first corner
        self.layer.set_tool("polygon")
        for corner in (*corners, (52, 51)):
            click(self.layer.canvas, corner)
        self.assertEqual(self.screen(self.layer.records()[-1]["id"]), list(corners))
        self.assertEqual(len(self.layer.records()), 3)
        # Esc drops an unfinished one.
        self.layer.set_tool("polygon")
        click(self.layer.canvas, (10, 10))
        click(self.layer.canvas, (20, 10))
        self.assertTrue(self.layer.handle_key(key(Qt.Key.Key_Escape)))
        self.assertFalse(self.layer.polygon_in_progress())
        self.assertEqual(len(self.layer.records()), 3)

    def test_a_polygon_on_an_image_of_nanometres_in_metres(self) -> None:
        # Its corners were all taken for one, and the polygon went away.
        self.zoom((0.0, 1e-8), (0.0, 1e-8))
        corners = ((50, 50), (150, 50), (150, 150))
        self.layer.set_tool("polygon")
        for corner in (corners[0], corners[1], corners[1], corners[2]):
            click(self.layer.canvas, corner)  # the second one twice
        self.assertTrue(self.layer.finish_polygon())
        self.assertEqual(self.screen(self.layer.records()[-1]["id"]), list(corners))

    # ----------------------------------------------------------- select
    def test_drag_moves_and_handles_resize(self) -> None:
        rect = self.add("rectangle", (50, 60), (150, 120))
        item = self.layer.item(rect)
        drag(item, (75, 60), (95, 90))  # on its top edge, off the handles
        self.assertEqual(self.screen(rect), [(70, 90), (170, 150)])
        drag(item, (170, 150), (190, 170))  # the bottom-right handle
        self.assertEqual(self.screen(rect), [(70, 90), (190, 170)])
        self.assertEqual(len(self.changes), 3)  # add, move, resize
        self.layer.undo()
        self.assertEqual(self.screen(rect), [(70, 90), (170, 150)])

    def test_selection_rectangle_selects_what_it_touches(self) -> None:
        first = self.add("line", (20, 20), (60, 40))
        second = self.add("ellipse", (200, 200), (260, 240))
        self.layer.clear_selection()
        drag(self.layer.canvas, (0, 0), (100, 100))
        self.assertEqual(self.layer.selected_ids(), [first])
        drag(self.layer.canvas, (190, 190), (300, 300), modifiers=SHIFT)
        self.assertEqual(self.layer.selected_ids(), [first, second])
        click(self.layer.canvas, (350, 20))
        self.assertEqual(self.layer.selected_ids(), [])

    def test_objects_leave_the_mouse_alone_while_the_tools_are_closed(
        self,
    ) -> None:
        rect = self.add("rectangle", (50, 60), (150, 120))
        self.layer.set_tool("ellipse")
        self.layer.set_active(False)
        self.assertFalse(self.layer.canvas.isVisible())
        self.assertEqual(self.layer.selected_ids(), [])
        self.assertEqual(self.layer.tool(), "select")
        event = click(self.layer.item(rect), (100, 60))
        self.assertFalse(event.accepted)
        self.assertFalse(self.layer.handle_key(key(Qt.Key.Key_Delete)))
        self.assertEqual(len(self.layer.records()), 1)

    # ------------------------------------------------------------- pins
    def test_image_pins_follow_the_data_and_window_pins_stay(self) -> None:
        on_image = self.add("line", (100, 100), (200, 150))
        on_window = self.add("line", (100, 100), (200, 150), pin="window")
        self.zoom((0, 50), (0, 50))
        moved = self.screen(on_image)
        self.assertNotEqual(moved, [(100, 100), (200, 150)])
        self.assertEqual(self.screen(on_window), [(100, 100), (200, 150)])
        # Changing the pin keeps the object where it is on screen.
        self.layer.select([on_image])
        self.layer.set_pin("window")
        self.assertEqual(self.screen(on_image), moved)
        self.assertEqual(self.layer.records()[0]["pin"], "window")
        self.zoom((0, 100), (0, 100))
        self.assertEqual(self.screen(on_image), moved)
        self.assertEqual(self.layer.pin, "window")  # for new objects too

    # ------------------------------------------------------------ edits
    def test_style_changes_the_selection_and_new_objects(self) -> None:
        rect = self.add("rectangle", (50, 60), (150, 120))
        self.layer.apply_style({"line_width": 5, "fill_color": "#00ff00"})
        style = self.layer.records()[0]["style"]
        self.assertEqual((style["line_width"], style["fill_color"]), (5.0, "#00ff00"))
        self.layer.set_tool("ellipse")
        drag(self.layer.canvas, (10, 10), (40, 40))
        other = self.layer.records()[1]["id"]
        self.assertEqual(self.layer.records()[1]["style"]["line_width"], 5.0)
        self.layer.undo()  # the ellipse
        self.layer.undo()  # the style
        self.assertIsNone(self.layer.item(other))
        self.assertEqual(self.layer.records()[0]["style"]["line_width"], 2.0)
        self.layer.redo()
        self.assertEqual(self.layer.item(rect).style["line_width"], 5.0)

    def test_duplicate_order_and_delete(self) -> None:
        first = self.add("rectangle", (50, 60), (150, 120))
        second = self.add("line", (10, 10), (40, 40))
        self.layer.select([first])
        [copy] = self.layer.duplicate_selected()
        self.assertEqual(self.screen(copy), [(62, 72), (162, 132)])
        self.assertEqual(self.layer.selected_ids(), [copy])
        self.layer.send_to_back()
        self.assertEqual(
            [r["id"] for r in self.layer.records()], [copy, first, second]
        )
        self.layer.select([first])
        self.layer.bring_to_front()
        self.assertEqual(
            [r["id"] for r in self.layer.records()], [copy, second, first]
        )
        self.assertTrue(self.layer.delete_selected())
        self.assertEqual(
            [r["id"] for r in self.layer.records()], [copy, second]
        )
        self.assertEqual(self.changes[-1], self.layer.records())

    def test_keys(self) -> None:
        rect = self.add("rectangle", (50, 60), (150, 120))
        layer = self.layer
        right = key(Qt.Key.Key_Right, KEYPAD)
        self.assertTrue(layer.wants_key(right))
        self.assertTrue(layer.handle_key(right))
        self.assertEqual(self.screen(rect), [(51, 60), (151, 120)])
        self.assertTrue(layer.handle_key(key(Qt.Key.Key_Down, KEYPAD | SHIFT)))
        self.assertEqual(self.screen(rect), [(51, 70), (151, 130)])
        # ⌘⌫ stays the window's "close and remove" shortcut.
        command_backspace = key(Qt.Key.Key_Backspace, COMMAND)
        self.assertFalse(layer.wants_key(command_backspace))
        self.assertFalse(layer.handle_key(command_backspace))
        self.assertTrue(layer.handle_key(key(Qt.Key.Key_Backspace)))
        self.assertEqual(layer.records(), [])
        layer.undo()
        layer.select([rect])
        self.assertTrue(layer.handle_key(key(Qt.Key.Key_Escape)))
        self.assertEqual(layer.selected_ids(), [])
        # Without a selection the arrows stay with the window (layers).
        self.assertFalse(layer.wants_key(right))
        self.assertFalse(layer.handle_key(right))

    def test_context_menu(self) -> None:
        self.answers = ["label"]
        self.layer.set_tool("text")
        click(self.layer.canvas, (30, 30))
        menu = self.layer.build_context_menu()
        texts = [a.text() for a in menu.actions() if a.text()]
        self.assertEqual(
            texts,
            ["Edit text…", "Duplicate", "Bring to front", "Send to back",
             "Pin to image", "Pin to window", "Delete"],
        )
        pin_image = menu.actions()[5]
        self.assertTrue(pin_image.isChecked())
        dispose(menu)

    # ------------------------------------------------ scale bars, wheels
    def bar_ends(self, object_id) -> tuple[float, float, float]:
        """A scale bar's left and right end (x) and its height (y)."""
        left, right = self.layer.item(object_id).handle_points()
        self.assertAlmostEqual(left.y(), right.y())
        return left.x(), right.x(), left.y()

    def test_scale_bar_follows_the_zoom_and_resizes_to_round_lengths(
        self,
    ) -> None:
        self.layer.x_units = "µm"
        self.answers = [20.0]  # the length dialog
        bar = self.layer.add_scale_bar()
        [record] = self.layer.records()
        self.assertEqual(
            (record["kind"], record["pin"], record["length"]),
            ("scalebar", "window", 20.0),
        )
        self.assertEqual(record["anchor"], [1.0, 0.5])
        self.assertEqual(self.layer.selected_ids(), [bar])
        self.assertEqual(self.layer.item(bar).label(), "20 µm")
        left, right, y = self.bar_ends(bar)
        self.assertAlmostEqual(right - left, self.layer.length_pixels(20.0))
        area = self.vb.boundingRect()
        self.assertAlmostEqual(right, area.right() - 0.05 * area.width())
        # Zooming in: twice as long on screen, its right end stays.
        self.zoom((0, 50), (0, 50))
        left, right2, _y = self.bar_ends(bar)
        self.assertAlmostEqual(right2, right, places=3)
        self.assertAlmostEqual(right - left, self.layer.length_pixels(20.0))
        self.assertAlmostEqual(right - left, 2 * self.layer.length_pixels(10.0))
        # Dragging an end keeps the other end and snaps to a round length.
        per_unit = self.layer.length_pixels(1.0)
        drag(self.layer.item(bar), (left, y), (right - 10.6 * per_unit, y))
        self.assertEqual(self.layer.records()[0]["length"], 10.0)
        left, right2, _y = self.bar_ends(bar)
        self.assertAlmostEqual(right2, right, places=3)
        self.assertAlmostEqual(right - left, 10.0 * per_unit, places=3)
        self.layer.undo()
        self.assertEqual(self.layer.records()[0]["length"], 20.0)
        # Cancelling the dialog adds nothing.
        self.assertIsNone(self.layer.add_scale_bar())
        self.assertEqual(len(self.layer.records()), 1)

    def test_moved_scale_bar_grows_away_from_the_nearest_edge(self) -> None:
        bar = self.layer.add_scale_bar(20.0)
        left, right, y = self.bar_ends(bar)
        # To the left of the view: the left end is the one that stays.
        drag(self.layer.item(bar), ((left + right) / 2, y), (60, y))
        record = self.layer.records()[0]
        self.assertEqual(record["anchor"], [0.0, 0.5])
        left, right, y = self.bar_ends(bar)
        self.zoom((0, 50), (0, 50))
        left2, right2, _y = self.bar_ends(bar)
        self.assertAlmostEqual(left2, left, places=3)
        self.assertAlmostEqual(right2 - left2, 2 * (right - left), places=3)

    def test_wheel_stays_round_and_keeps_the_opposite_corner(self) -> None:
        self.answers = [(-90.0, 90.0)]  # the range dialog
        wheel = self.layer.add_color_wheel()
        item = self.layer.item(wheel)
        rect = item.outline_rect()
        side = 2 * WHEEL_RADIUS
        self.assertEqual((rect.width(), rect.height()), (side, side))
        area = self.vb.boundingRect()
        self.assertAlmostEqual(rect.right(), area.right() - WHEEL_MARGIN)
        self.assertAlmostEqual(rect.top(), area.top() + WHEEL_MARGIN)
        # The bottom-left handle: the top-right corner stays.
        corner = item.handle_points()[3]
        drag(item, (corner.x(), corner.y()), (corner.x() - 30, corner.y() + 10))
        self.assertEqual(self.layer.records()[0]["radius"], (side + 30) / 2)
        resized = item.outline_rect()
        self.assertEqual(resized.width(), resized.height())
        self.assertAlmostEqual(resized.right(), rect.right())
        self.assertAlmostEqual(resized.top(), rect.top())
        # Pinned to the window: zooming leaves it where it is.
        self.zoom((0, 50), (0, 50))
        self.assertEqual(item.outline_rect(), resized)
        self.assertEqual(
            (self.layer.records()[0]["first"], self.layer.records()[0]["last"]),
            (-90.0, 90.0),
        )

    def test_double_click_edits_the_length_and_range(self) -> None:
        bar = self.layer.add_scale_bar(20.0)
        wheel = self.layer.add_color_wheel(-90.0, 90.0)
        left, right, y = self.bar_ends(bar)
        self.answers = [5.0]
        click(self.layer.item(bar), ((left + right) / 2, y), double=True)
        self.assertEqual(self.layer.item(bar).record["length"], 5.0)
        center = self.layer.item(wheel).outline_rect().center()
        self.answers = [(0.0, 360.0)]
        click(self.layer.item(wheel), (center.x(), center.y()), double=True)
        record = self.layer.item(wheel).record
        self.assertEqual((record["first"], record["last"]), (0.0, 360.0))
        # Cancelled or not a turn of the wheel: no change.
        self.answers = [(90.0, -90.0)]
        self.layer.edit_object(wheel)
        self.assertEqual(self.layer.item(wheel).record["last"], 360.0)
        self.layer.undo()
        self.assertEqual(self.layer.item(wheel).record["last"], 90.0)
        self.layer.select([bar])
        menu = self.layer.build_context_menu()
        self.assertIn("Edit length…", [a.text() for a in menu.actions()])
        dispose(menu)
        self.layer.select([wheel])
        menu = self.layer.build_context_menu()
        self.assertIn(
            "Edit color wheel…", [a.text() for a in menu.actions()]
        )
        dispose(menu)

    def test_handles_of_filled_shapes_can_be_grabbed(self) -> None:
        rect = self.add(
            "rectangle", (50, 60), (150, 120), style={"fill_color": "#00ff00"}
        )
        item = self.layer.item(rect)
        for index, corner in enumerate(item.handle_points()):
            self.assertTrue(item.shape().contains(corner), index)
            self.assertEqual(item.handle_at(corner), index)
        drag(item, (150, 120), (170, 140))
        self.assertEqual(self.screen(rect), [(50, 60), (170, 140)])

    def test_the_number_of_a_new_scale_bar_has_no_box(self) -> None:
        bar = self.layer.add_scale_bar(20.0)
        self.assertIsNone(self.layer.item(bar).style["fill_color"])
        # One that was saved with its black box keeps it.
        record = {**self.layer.records()[0], "style": {**KIND_STYLES["scalebar"], "fill_color": "#000000"}}
        self.assertEqual(normalize_record(record)["style"]["fill_color"], "#000000")

    def test_styling_a_scale_bar_leaves_new_shapes_alone(self) -> None:
        bar = self.layer.add_scale_bar(20.0)
        self.layer.apply_style({"line_color": "#ffff00", "font_size": 20})
        style = self.layer.item(bar).style
        self.assertEqual((style["line_color"], style["font_size"]), ("#ffff00", 20.0))
        self.assertEqual(self.layer.default_style, DEFAULT_STYLE)

    def test_clear_all_removes_everything_in_one_step(self) -> None:
        self.add("rectangle", (50, 60), (150, 120))
        self.add("line", (10, 10), (40, 40))
        self.layer.add_scale_bar(20.0)
        self.layer.add_color_wheel(-90.0, 90.0)
        self.changes.clear()
        self.assertTrue(self.layer.clear_all())
        self.assertEqual(self.layer.records(), [])
        self.assertEqual(self.layer.selected_ids(), [])
        self.assertEqual(self.changes, [[]])
        self.assertFalse(self.layer.clear_all())  # nothing left
        self.layer.undo()
        self.assertEqual(
            [r["kind"] for r in self.layer.records()],
            ["rectangle", "line", "scalebar", "colorwheel"],
        )


    # What the layer keeps so mouse moves and pans stay cheap stays right.
    def test_hit_area_follows_selection_and_moves(self) -> None:
        object_id = self.add("line", (100, 100), (200, 100))
        item = self.layer.item(object_id)
        self.layer.clear_selection()
        unselected = item.shape()
        self.assertIs(item.shape().isEmpty(), unselected.isEmpty())
        self.assertIsNotNone(item._shape)  # kept for the next mouse move
        self.layer.select([object_id])
        self.assertIsNone(item._shape)  # the handles came: made again
        self.assertNotEqual(item.shape(), unselected)
        self.layer.clear_selection()
        self.assertEqual(item.shape(), unselected)
        self.layer.select([object_id])
        self.layer.nudge(0.0, 50.0)
        self.assertFalse(item.shape().contains(QPointF(150.0, 100.0)))
        self.assertTrue(item.shape().contains(
            self.layer.item(object_id).screen_points()[0]
        ))

    def test_hidden_marks_are_laid_out_when_they_show(self) -> None:
        mark = mark_to_drawing({
            "id": "m", "type": "distance", "points": [[10, 10], [30, 10]],
            "layer": 1,
        })
        self.layer.add_record(mark, select=False)
        self.layer.set_current_layer(0)
        item = self.layer.item("m")
        self.assertFalse(item.isVisible())
        self.vb.setRange(xRange=(0, 50), yRange=(0, 50), padding=0)
        self.app.processEvents()
        self.assertTrue(item.stale)
        self.layer.set_current_layer(1)
        self.assertFalse(item.stale)
        expected = self.layer.to_screen([10.0, 10.0], "image")
        self.assertAlmostEqual(item.screen_points()[0].x(), expected.x())
        self.assertAlmostEqual(item.screen_points()[0].y(), expected.y())


    def test_clear_all_follows_the_shown_layer(self) -> None:
        palette = DrawingPalette()
        self.addCleanup(dispose, palette)
        palette.set_layer(self.layer)
        self.layer.add_record(mark_to_drawing({
            "id": "m", "type": "distance", "points": [[10, 10], [30, 10]],
            "layer": 1,
        }), select=False)
        self.layer.set_current_layer(0)
        self.assertFalse(palette.btn_clear_all.isEnabled())
        self.layer.set_current_layer(1)
        self.assertTrue(palette.btn_clear_all.isEnabled())
        self.layer.set_current_layer(0)
        self.assertFalse(palette.btn_clear_all.isEnabled())
        palette.set_layer(None)


class DrawingWindowTests(MainWindowTestCase):
    """The drawing tools in the application."""

    def setUp(self) -> None:
        super().setUp()
        data = np.linspace(0.0, 1.0, 40 * 60).reshape(1, 40, 60)
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="image")
        )
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        self.viewer = self.display.viewer
        self.layer = self.viewer.drawing_layer
        self.app.processEvents()

    def open_tools(self) -> DrawingPalette:
        self.window.run_command("drawing_tools")
        palette = self.window.drawing_palette
        self.assertTrue(palette.isVisible())
        return palette

    def add_rectangle(self, pin="window", **style) -> str:
        return self.layer.add_record(
            {
                "kind": "rectangle",
                "pin": pin,
                "points": [[0.4, 0.4], [0.6, 0.6]],
                "style": style,
            }
        )

    def saved(self):
        attrs = self.window.experiment.get(self.item_id).stack.data_array.attrs
        return attrs.get(DRAWING_METADATA_KEY)

    def test_cmd_t_opens_the_tools_on_the_active_window_and_closes_them(
        self,
    ) -> None:
        palette = self.open_tools()
        self.assertIs(palette.layer, self.layer)
        self.assertTrue(self.layer.is_active())
        self.assertTrue(self.layer.canvas.isVisible())
        self.assertIn("image", palette.lbl_target.toolTip())
        self.window.run_command("drawing_tools")
        self.assertFalse(palette.isVisible())
        self.assertFalse(self.layer.is_active())
        self.assertFalse(self.layer.canvas.isVisible())

    def test_image_menu_item_shows_and_toggles_the_tools(self) -> None:
        menu = self.viewer.plot.vb.menu
        [action] = [a for a in menu.actions() if a.text() == "Drawing tools"]
        menu.aboutToShow.emit()
        self.assertFalse(action.isChecked())
        action.trigger()
        self.assertTrue(self.window.drawing_palette.isVisible())
        menu.aboutToShow.emit()
        self.assertTrue(action.isChecked())
        action.trigger()
        self.assertFalse(self.window.drawing_palette.isVisible())

    def test_the_drawing_is_saved_with_the_dataset(self) -> None:
        self.open_tools()
        before = self.window._experiment_light_fingerprint()
        rect = self.add_rectangle()
        [record] = self.saved()
        self.assertEqual(record["id"], rect)
        # An unsaved change of the experiment (and for autosave).
        self.assertNotEqual(self.window._experiment_light_fingerprint(), before)
        self.layer.undo()
        self.assertIsNone(self.saved())  # nothing drawn: no metadata
        self.layer.redo()
        self.assertEqual(normalize_records(self.saved()), self.layer.records())
        # Shown again when the window loads the dataset.
        self.layer.set_records([])
        self.display.load_drawing()
        self.assertEqual([r["id"] for r in self.layer.records()], [rect])
        # And kept in the experiment file.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drawing.h5"
            save_experiment_hdf5(self.window.experiment, path)
            restored = load_experiment_hdf5(path)
        attrs = restored.get(self.item_id).stack.data_array.attrs
        self.assertEqual(
            normalize_records(attrs[DRAWING_METADATA_KEY]),
            self.layer.records(),
        )

    def test_unchanged_reload_keeps_selection_and_undo(self) -> None:
        self.open_tools()
        rect = self.add_rectangle()
        self.display.load_drawing()
        self.assertEqual(self.layer.selected_ids(), [rect])
        self.assertTrue(self.layer.can_undo())

    def test_roi_tools_and_measurements_close_the_drawing_tools(self) -> None:
        palette = self.open_tools()
        self.viewer.start_drawing("rectangle")
        self.assertFalse(palette.isVisible())
        self.assertFalse(self.layer.is_active())
        self.assertEqual(self.viewer.drawing_mode(), "rectangle")
        # Opening the tools stops the unfinished ROI.
        self.open_tools()
        self.assertIsNone(self.viewer.drawing_mode())
        self.display.start_measurement("distance")
        self.assertFalse(palette.isVisible())
        self.display.stop_measurement()

    def test_tools_follow_the_active_window_and_let_go_when_it_closes(
        self,
    ) -> None:
        data = np.zeros((1, 20, 30))
        other_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="other")
        )
        self.window.display_experiment_item(other_id)
        other = self.window.stack_display_windows[other_id]
        self.window._set_active_window(self.item_id, self.display)
        palette = self.open_tools()
        self.window._set_active_window(other_id, other)
        self.assertIs(palette.layer, other.viewer.drawing_layer)
        self.assertFalse(self.layer.is_active())
        self.assertTrue(other.viewer.drawing_layer.is_active())
        other.close()
        self.app.processEvents()
        self.assertIsNone(palette.layer)
        self.assertFalse(palette.btn_delete.isEnabled())
        self.window._set_active_window(self.item_id, self.display)
        self.assertIs(palette.layer, self.layer)
        self.assertTrue(self.layer.is_active())

    def test_font_and_style_of_a_text(self) -> None:
        old = {"font_size": 14.0, "bold": True, "line_color": "#aa0000"}  # as athina 1.82.0 kept it
        self.layer.set_records([
            {"id": name, "kind": "text", "pin": "window", "text": text, "points": [[0.2, at]], "style": old}
            for name, text, at in (("a", "HHH", 0.2), ("b", r"\b{Fe L_{3}}, \24{x}", 0.5))
        ])
        first, second = self.layer.items()
        self.assertEqual({key: first.style[key] for key in old}, old)
        self.assertEqual((first.style["font"], first.style["italic"]), (None, False))
        self.assertEqual(first._font().family(), self.app.font().family())
        palette = self.open_tools()
        self.layer.select(["a"])
        self.assertEqual((palette.cmb_font.currentText(), palette.btn_ways["bold"].isChecked()), ("Usual font", True))
        family = next(palette.cmb_font.itemData(n) for n in range(1, palette.cmb_font.count()) if palette.cmb_font.itemData(n) != self.app.font().family())
        palette.cmb_font.setCurrentIndex(palette.cmb_font.findData(family))
        palette.cmb_font.activated.emit(palette.cmb_font.currentIndex())
        for way in ("bold", "italic", "underline", "strikethrough"):
            QTest.mouseClick(palette.btn_ways[way], Qt.MouseButton.LeftButton)
        font = self.layer.items()[0]._font()
        self.assertEqual((font.family(), font.bold(), font.italic(), font.underline(), font.strikeOut()), (family, False, True, True, True))
        self.assertEqual(normalize_records(self.saved()), self.layer.records())
        self.assertEqual({key: self.layer.records()[1]["style"][key] for key in old}, old)  # not the other
        self.layer.select(["b"])
        self.assertEqual((palette.cmb_font.currentText(), palette.btn_ways["italic"].isChecked()), ("Usual font", False))
        # A size in the words makes its box higher.
        high = second.outline_rect().height()
        self.layer.set_records([{**self.layer.records()[1], "text": r"\b{Fe L_{3}}, x"}])
        self.assertLess(self.layer.items()[0].outline_rect().height(), high - 5)

    def test_panel_adds_scale_bar_and_wheel_and_clears_everything(self) -> None:
        palette = self.open_tools()
        self.assertFalse(palette.btn_clear_all.isEnabled())  # nothing drawn
        with patch.object(QInputDialog, "getDouble", return_value=(2.0, True)):
            palette.btn_add_scale_bar.click()
        with patch.object(QDialog, "exec", new=press_ok):
            palette.btn_add_color_wheel.click()  # -90…90, as suggested
        bar, wheel = self.layer.records()
        self.assertEqual((bar["kind"], bar["length"]), ("scalebar", 2.0))
        self.assertEqual(
            (wheel["kind"], wheel["first"], wheel["last"]),
            ("colorwheel", -90.0, 90.0),
        )
        self.assertEqual(normalize_records(self.saved()), self.layer.records())
        # Only the controls that matter: a scale bar has a label (text
        # size, box) but no arrow heads; a wheel has neither.
        self.layer.select([bar["id"]])
        self.assertTrue(palette.spin_font.isEnabled())
        self.assertTrue(palette.chk_fill.isEnabled())
        self.assertFalse(palette.btn_head_end.isEnabled())
        self.assertFalse(palette.cmb_dash.isEnabled())
        self.layer.select([wheel["id"]])
        self.assertFalse(palette.spin_font.isEnabled())
        self.assertFalse(palette.chk_fill.isEnabled())
        self.assertTrue(palette.spin_width.isEnabled())  # its rim
        # Clear all: everything, in one step.
        self.add_rectangle()
        self.assertTrue(palette.btn_clear_all.isEnabled())
        palette.btn_clear_all.click()
        self.assertEqual(self.layer.records(), [])
        self.assertIsNone(self.saved())
        self.assertFalse(palette.btn_clear_all.isEnabled())
        self.layer.undo()
        self.assertEqual(len(self.layer.records()), 3)
        self.assertTrue(palette.btn_clear_all.isEnabled())

    def test_explore_tab_has_no_scale_bar_or_wheel_boxes(self) -> None:
        processing = self.window.processing
        for name in (
            "btn_add_scale_bar", "btn_remove_scale_bar",
            "btn_add_color_wheel", "btn_remove_color_wheel",
        ):
            self.assertFalse(hasattr(processing, name), name)
        titles = {box.title() for box in processing.findChildren(QGroupBox)}
        self.assertFalse(titles & {"Scale bar", "Color wheel"})

    def test_old_scale_bar_and_wheel_become_drawing_objects(self) -> None:
        item = self.window.experiment.get(self.item_id)
        attrs = dict(item.stack.data_array.attrs)
        attrs[LEGACY_SCALE_BAR_KEY] = {"value": 10.0, "visible": True}
        attrs[LEGACY_COLOR_WHEEL_KEY] = {
            "first": 0.0, "last": 180.0, "visible": True,
        }
        item.stack.data_array.attrs = attrs
        self.display.load_drawing()
        self.assertEqual(
            [r["kind"] for r in self.layer.records()], ["scalebar", "colorwheel"]
        )
        # The first change with the tools keeps them as drawing objects.
        self.open_tools()
        self.layer.select([self.layer.records()[0]["id"]])
        self.layer.nudge(-5.0, 0.0)
        attrs = item.stack.data_array.attrs
        self.assertNotIn(LEGACY_SCALE_BAR_KEY, attrs)
        self.assertNotIn(LEGACY_COLOR_WHEEL_KEY, attrs)
        self.assertEqual(
            [r["kind"] for r in attrs[DRAWING_METADATA_KEY]],
            ["scalebar", "colorwheel"],
        )
        # Deleted, it stays deleted.
        self.layer.select([self.layer.records()[1]["id"]])
        self.layer.delete_selected()
        self.display.load_drawing()
        self.assertEqual([r["kind"] for r in self.layer.records()], ["scalebar"])

    def test_scale_bar_label_follows_the_x_units(self) -> None:
        self.open_tools()
        bar = self.layer.add_scale_bar(2.0)
        self.assertEqual(self.layer.item(bar).label(), "2 px")  # uncalibrated
        self.display.stack.data_array.coords["x"].attrs["units"] = "nm"
        self.display.load_drawing()
        self.assertEqual(self.layer.item(bar).label(), "2 nm")

    def test_new_images_keep_only_the_scale_bar_and_wheel(self) -> None:
        stack = ImageStack(np.random.default_rng(0).random((3, 20, 30)), name="s")
        stack_id = self.window.add_stack_to_experiment(stack)
        source = self.window.experiment.get(stack_id)
        attrs = dict(source.stack.data_array.attrs)
        attrs[DRAWING_METADATA_KEY] = [
            {"id": "t", "kind": "text", "points": [[1, 1]], "text": "a"},
            {"id": "b", "kind": "scalebar", "points": [[0.9, 0.9]], "length": 1},
            {"id": "w", "kind": "colorwheel", "points": [[0.9, 0.1]]},
        ]
        source.stack.data_array.attrs = attrs
        self.window.average_experiment_item(stack_id)
        [average] = [
            item for item in self.window.experiment.items()
            if item.kind == "average"
        ]
        self.assertEqual(
            [r["id"] for r in average.stack.data_array.attrs[DRAWING_METADATA_KEY]],
            ["b", "w"],
        )
        self.assertEqual(len(source.stack.data_array.attrs[DRAWING_METADATA_KEY]), 3)

    def test_copy_has_the_drawing_but_not_the_selection_handles(self) -> None:
        self.open_tools()
        self.add_rectangle(
            line_color="#00ff00", fill_color="#00ff00", fill_opacity=1.0
        )
        self.assertTrue(self.layer.selected_ids())
        with patch.object(DrawingItem, "_paint_selection") as handles:
            image = self.display._render_displayed_image(400)
        handles.assert_not_called()
        self.assertTrue(self.layer.decorations_visible)
        pixels = qimage_rgb_array(image).astype(int)
        green = (
            (pixels[..., 1] > 230) & (pixels[..., 0] < 40) & (pixels[..., 2] < 40)
        )
        self.assertGreater(int(green.sum()), 100)

    def test_keys_in_the_image_go_to_the_drawing_while_open(self) -> None:
        rect = self.add_rectangle()
        self.layer.select([rect])
        override = key(Qt.Key.Key_Left, KEYPAD, QEvent.Type.ShortcutOverride)
        # Closed tools: ←/→ keep stepping the layers.
        self.assertFalse(self.viewer.eventFilter(self.viewer, override))
        self.open_tools()
        self.layer.select([rect])
        self.assertTrue(self.viewer.eventFilter(self.viewer, override))
        before = self.layer.item(rect).screen_points()[0]
        self.assertTrue(
            self.viewer.eventFilter(self.viewer, key(Qt.Key.Key_Left, KEYPAD))
        )
        after = self.layer.item(rect).screen_points()[0]
        self.assertAlmostEqual(after.x(), before.x() - 1.0, places=3)
        self.assertTrue(
            self.viewer.eventFilter(self.viewer, key(Qt.Key.Key_Delete))
        )
        self.assertEqual(self.layer.records(), [])

    def test_cmd_z_and_cmd_a_act_on_the_drawing_while_open(self) -> None:
        dispatcher = _dispatcher()
        self.viewer.marquee._mark_used()
        self.open_tools()
        rect = self.add_rectangle()
        self.layer.clear_selection()
        with patch.object(
            QApplication, "activeWindow", return_value=self.display
        ), patch.object(
            QApplication, "focusWidget", return_value=self.viewer
        ):
            self.assertTrue(
                dispatcher.eventFilter(self.viewer, key(Qt.Key.Key_A, COMMAND))
            )
            self.assertEqual(self.layer.selected_ids(), [rect])
            self.assertTrue(
                dispatcher.eventFilter(self.viewer, key(Qt.Key.Key_Z, COMMAND))
            )
            self.assertEqual(self.layer.records(), [])
            self.assertTrue(
                dispatcher.eventFilter(
                    self.viewer, key(Qt.Key.Key_Z, COMMAND | SHIFT)
                )
            )
            self.assertEqual(len(self.layer.records()), 1)
            self.window.run_command("drawing_tools")  # closed
            self.assertFalse(
                dispatcher.eventFilter(
                    self.viewer, key(Qt.Key.Key_Z, COMMAND | SHIFT)
                )
            )
            # ⌘Z is "previous view" again.
            self.assertTrue(
                dispatcher.eventFilter(self.viewer, key(Qt.Key.Key_Z, COMMAND))
            )
            self.assertEqual(len(self.layer.records()), 1)

    def test_the_panel_passes_keys_to_the_drawing(self) -> None:
        palette = self.open_tools()
        rect = self.add_rectangle()
        palette.keyPressEvent(key(Qt.Key.Key_Z, COMMAND))
        self.assertEqual(self.layer.records(), [])
        self.layer.redo()
        self.layer.select([rect])
        palette.keyPressEvent(key(Qt.Key.Key_Delete))
        self.assertEqual(self.layer.records(), [])
        override = key(Qt.Key.Key_Z, COMMAND, QEvent.Type.ShortcutOverride)
        self.assertTrue(palette.event(override))
        self.assertTrue(override.isAccepted())

    def test_panel_controls_follow_and_change_the_selection(self) -> None:
        palette = self.open_tools()
        rect = self.add_rectangle(line_width=4.0)
        self.assertEqual(palette.spin_width.value(), 4.0)
        self.assertTrue(palette.btn_pin_window.isChecked())
        palette.spin_width.setValue(7.0)
        self.assertEqual(self.layer.item(rect).style["line_width"], 7.0)
        palette.btn_pin_image.click()
        self.assertEqual(self.layer.records()[0]["pin"], "image")
        palette.tool_buttons["ellipse"].click()
        self.assertEqual(self.layer.tool(), "ellipse")
        self.assertFalse(palette.btn_head_end.isEnabled())  # not a line
        palette.btn_done.click()
        self.assertFalse(palette.isVisible())
        self.assertFalse(self.layer.is_active())

    def test_clicks_do_not_reach_click_tools_while_drawing(self) -> None:
        clicks = []
        self.viewer.signals.left_clicked.connect(
            lambda x, y: clicks.append((x, y))
        )
        self.viewer._mouse_clicked(FakeMouse((100, 100)))
        self.assertEqual(len(clicks), 1)
        self.open_tools()
        self.viewer._mouse_clicked(FakeMouse((100, 100)))
        self.assertEqual(len(clicks), 1)

    def test_real_mouse_events_reach_the_drawing(self) -> None:
        """Real Qt events through pyqtgraph's hover: the canvas and the
        objects get the drags and clicks, and the marquee gets them back
        once the tools are closed."""
        palette = self.open_tools()
        QTest.qWait(20)  # let the panel settle on screen first
        # Offscreen, a move goes to the first window under the point: keep
        # the other windows away from the image.
        for widget in QApplication.topLevelWidgets():
            if widget is not self.display and widget.isVisible():
                widget.move(5000, 5000)
        self.display.resize(470, 380)
        self.display.move(10, 10)
        self.app.processEvents()
        viewport = self.viewer.viewport()
        view_box = self.viewer.plot.vb
        left = Qt.MouseButton.LeftButton

        def at(x: float, y: float) -> QPoint:
            return self.viewer.mapFromScene(
                view_box.mapViewToScene(QPointF(x, y))
            )

        def move_to(target: QPoint) -> None:
            # pyqtgraph drops scene moves under 10 ms apart (wall clock), and
            # QTest's delay only stamps the event: pause as a hand would.
            QTest.mouseMove(viewport, target)
            QTest.qWait(15)

        def drag(start: QPoint, end: QPoint) -> None:
            move_to(start - QPoint(5, 5))
            move_to(start)
            QTest.mousePress(viewport, left, NO_KEYS, start)
            for step in range(1, 6):
                move_to(start + (end - start) * step / 5)
            QTest.mouseRelease(viewport, left, NO_KEYS, end)

        def click(target: QPoint, button=left) -> None:
            move_to(target - QPoint(4, 4))
            move_to(target)
            QTest.mouseClick(viewport, button, NO_KEYS, target)

        palette.tool_buttons["rectangle"].click()
        drag(at(10, 10), at(30, 25))
        [record] = self.layer.records()
        self.assertEqual(record["kind"], "rectangle")
        np.testing.assert_allclose(
            record["points"], [[10, 10], [30, 25]], atol=0.5
        )
        self.assertIsNone(self.viewer.marquee.marquee())

        drag(at(14, 10), at(19, 15))  # its top edge, off the handles
        np.testing.assert_allclose(
            self.layer.records()[0]["points"], [[15, 15], [35, 30]], atol=0.5
        )

        palette.tool_buttons["polygon"].click()
        for x, y in ((40, 5), (55, 8), (50, 20)):
            click(at(x, y))
        # A widget gets a double-click as press, release, double-click,
        # release (QTest.mouseDClick alone leaves the button down).
        corner = at(50, 20)
        QTest.mousePress(viewport, left, NO_KEYS, corner)
        QTest.mouseRelease(viewport, left, NO_KEYS, corner)
        QTest.mouseDClick(viewport, left, NO_KEYS, corner)
        QTest.mouseRelease(viewport, left, NO_KEYS, corner)
        polygon = self.layer.records()[-1]
        self.assertEqual(polygon["kind"], "polygon")
        self.assertEqual(len(polygon["points"]), 3)
        self.assertFalse(self.layer.polygon_in_progress())

        menus = []
        with patch.object(
            QMenu,
            "exec",
            new=lambda menu, *_args: menus.extend(
                action.text() for action in menu.actions()
            ),
        ), patch.object(
            QMenu, "popup", new=lambda menu, *_args: menus.append("image menu")
        ):
            click(at(20, 15), Qt.MouseButton.RightButton)
        self.assertIn("Delete", menus)
        self.assertNotIn("image menu", menus)

        palette.btn_done.click()
        before = self.layer.records()
        drag(at(20, 15), at(45, 35))  # from the rectangle's edge
        self.assertEqual(self.layer.records(), before)
        self.assertIsNotNone(self.viewer.marquee.marquee())


class FFTTests(unittest.TestCase):
    def test_fft_leaves_the_drawing_out(self) -> None:
        stack = ImageStack(np.zeros((1, 8, 8)), name="image")
        stack.data_array.attrs[DRAWING_METADATA_KEY] = [
            {"kind": "line", "points": [[0, 0], [1, 1]]}
        ]
        result = fft_magnitude_stack(stack, source_name="image")
        self.assertNotIn(DRAWING_METADATA_KEY, result.data_array.attrs)


if __name__ == "__main__":
    unittest.main()
