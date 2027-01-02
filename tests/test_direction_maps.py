"""Maps of a direction (360°): the color wheel, the arrows and the histograms.

The sample has a vortex and four domains whose direction is known. Its map is
shown as it was only flipped, turned back by a FoVRot of 25°. Two images of
the place on the sample (x and up) go through every step with the map, so what
is right on the screen is worked out from where the pixels went, not from
athina's own account of turns and flips: the direction m of the sample is seen
along the way on the screen on which the place moves along m.

What the window shows is read from its picture: the color of a pixel, the
color of the wheel in the direction in which the magnetization is seen there,
and the arrows' heads.
"""

from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtWidgets import QDialog, QDoubleSpinBox, QInputDialog, QLabel, QLineEdit, QMessageBox
import xarray as xr

from pyathina import image_operations as ops
from pyathina.angle_histogram import AngleHistogramWindow
from pyathina.chunks import combine_stacks
from pyathina.color_wheel import lut_colors, wheel_turn
from pyathina.direction_maps import (
    DIRECTION_MAP_KEY,
    FIRST_IMAGE,
    SIZE,
    direction_colors,
    directions_on_image,
    is_direction_map,
    mark_direction_map,
    mark_of,
    mark_size_map,
    whole_turn,
    whole_turn_levels,
)
from pyathina.domain_polar import DomainPolarDialog
from pyathina.image_export import export_image_item
from pyathina.magnetization_map import Settings, magnetization_map, saved_maps
from pyathina.models import ImageStack
from tests import magnetic_sample
from tests.main_window_case import MainWindowTestCase, set_scaling

HISTORY = "pyathina_image_operations"
FOV_ROTATION = 25.0
SIZE_PX = 120
DOMAINS = (20.0, 110.0, -160.0, -70.0)


def apart(first, second):
    """The angle between two directions, 0 to 180 degrees."""
    return np.abs((np.asarray(first, dtype=float) - second + 180.0) % 360.0 - 180.0)


def on_the_sample(x, up):
    """The direction (degrees, anticlockwise from x) and the size at places
    of the sample: a vortex on the left, four domains on the right."""
    direction = np.full(np.shape(x), np.nan)
    vortex = np.hypot(x + 26, up) < 24
    direction[vortex] = np.degrees(np.arctan2(up[vortex], x[vortex] + 26)) + 90.0
    for number, value in enumerate(DOMAINS):
        inside = (np.abs(x - 14 - 24 * (number % 2)) < 11) & (np.abs(up + 12 - 24 * (number // 2)) < 11)
        direction[inside] = value
    direction = 180.0 - np.mod(180.0 - direction, 360.0)
    # Weak at the vortex core, and in the right half of every domain.
    size = 0.05 * np.where(x < 0, np.clip(np.hypot(x + 26, up) / 24, 0, 1), np.where((x - 3) % 24 < 11, 1.0, 0.4))
    return direction, np.where(np.isfinite(direction), size, np.nan)


def images(fov_rotation: float = FOV_ROTATION, size: int = SIZE_PX) -> dict:
    """The map, its size and the places on the sample, on the camera's image
    flipped but not turned: the sample turned by -FoVRot."""
    row, column = np.mgrid[0:size, 0:size]
    right, up = column - (size - 1) / 2.0, (size - 1) / 2.0 - row
    t = math.radians(fov_rotation)
    x, y = right * math.cos(t) - up * math.sin(t), right * math.sin(t) + up * math.cos(t)
    direction, strength = on_the_sample(x, y)
    return {"angle": direction, "inplane": strength, "x": x, "y": y}


def stack_of(data, name: str, **attrs) -> ImageStack:
    data = np.asarray(data, dtype=np.float64)
    data = data[np.newaxis] if data.ndim == 2 else data
    coords = {
        "z": np.arange(data.shape[0], dtype=float),
        "y": xr.DataArray(0.1 * np.arange(data.shape[1]), dims=("y",), attrs={"units": "µm"}),
        "x": xr.DataArray(0.1 * np.arange(data.shape[2]), dims=("x",), attrs={"units": "µm"}),
    }
    return ImageStack.from_xarray(xr.DataArray(data, dims=("z", "y", "x"), coords=coords, attrs=attrs), name=name)


def maps(fov_rotation: float = FOV_ROTATION, **options) -> dict[str, ImageStack]:
    """The same as datasets with their marks."""
    made = {name: stack_of(data, f"Co_plus_m_{name}") for name, data in images(fov_rotation).items()}
    where = {"zero": -fov_rotation, "map_id": "first", **options}
    mark_direction_map(made["angle"].data_array.attrs, **where)
    mark_size_map(made["inplane"].data_array.attrs, **where)
    return made


def turned(stack: ImageStack, angle: float, flips: str = "") -> ImageStack:
    """Rotate Image…, with its record."""
    result = ops.rotate_stack(stack, angle, flip_y="y" in flips, flip_x="x" in flips)
    result.data_array.attrs.setdefault(HISTORY, []).append({
        "operation": "rotate_image", "angle_degrees_counterclockwise": angle, "turned_as_seen": True,
        "vertical_flip": "y" in flips, "horizontal_flip": "x" in flips,
    })
    return result


def colors_of(display):
    """value -> RGB, as the image has it."""
    return lambda value: lut_colors(display.viewer.hist, np.array([value]))[0].astype(int)


class MarkTests(unittest.TestCase):
    def test_what_the_mark_says(self) -> None:
        stack = maps()["angle"]
        self.assertTrue(is_direction_map(stack))
        self.assertEqual(stack.data_array.attrs["units"], "deg")
        self.assertEqual(directions_on_image(stack), (True, -25.0))
        self.assertEqual(ops.angle_period(stack), 360.0)
        self.assertEqual((whole_turn(stack), whole_turn_levels(stack)), ((-180.0, 180.0),) * 2)
        self.assertFalse(is_direction_map(maps()["inplane"]))
        self.assertIsNone(whole_turn(maps()["inplane"]))
        self.assertIsNone(directions_on_image(stack_of(np.ones((4, 4)), "other", units="deg")))
        with self.assertRaises(ValueError):
            mark_direction_map({}, 180, zero=0.0)
        with self.assertRaises(ValueError):
            mark_direction_map({"units": "%"}, zero=0.0)
        with self.assertRaises(ValueError):
            mark_direction_map({}, zero=float("nan"))

    def test_the_turn_the_colors_go_round_in(self) -> None:
        for values, turn in (((-170, 170), (-180, 180)), ((5, 350), (0, 360)), ((-100, 250), (-100, 260)), ((-300, 300), None)):
            stack = stack_of([[values[0], values[1]]] * 2, "w")
            mark_direction_map(stack.data_array.attrs, zero=0.0)
            with self.subTest(values=values):
                self.assertEqual(whole_turn(stack), turn)
        radians = stack_of([[-3.0, 3.1]] * 2, "w", units="rad")
        mark_direction_map(radians.data_array.attrs, zero=0.0)
        self.assertEqual(whole_turn(radians), (-180.0, 180.0))
        np.testing.assert_allclose(whole_turn_levels(radians), (-math.pi, math.pi))
        self.assertAlmostEqual(ops.angle_period(radians), 2 * math.pi)

    def test_a_turn_and_a_flip_are_followed(self) -> None:
        stack = maps()["angle"]
        for angle, flips, now in (
            (25.0, "", (True, 0.0)), (-40.0, "", (True, -65.0)), (0.0, "y", (False, 25.0)), (10.0, "x", (False, -145.0)),
            (0.0, "yx", (True, 155.0)),
        ):
            with self.subTest(angle=angle, flips=flips):
                self.assertEqual(directions_on_image(turned(stack, angle, flips)), now)
        twice = turned(turned(stack, 30.0, "y"), 12.0, "y")
        self.assertEqual(directions_on_image(twice), (True, -43.0))
        # An axis that runs the other way since shows the image mirrored.
        stack.data_array.attrs[HISTORY] = [{"operation": "set_dataset_scaling", "reversed_axes": ["x"]}]
        self.assertEqual(directions_on_image(stack), (False, -155.0))

    def test_after_a_step_that_does_not_say_it_the_place_is_not_known(self) -> None:
        for record in (
            {"operation": "apply_warp"}, {"operation": "console", "parameters": {"command": "w1 = mine(w1)"}, "interface": "c"},
            {"operation": "threshold_image"}, {"operation": "slice", "axis": "x"},
        ):
            stack = maps()["angle"]
            stack.data_array.attrs[HISTORY] = [record]
            with self.subTest(record=record):
                self.assertTrue(is_direction_map(stack))
                self.assertIsNone(directions_on_image(stack))
        # Made after steps of the dataset it came from, which do not count.
        stack = stack_of(np.ones((4, 4)), "w")
        stack.data_array.attrs[HISTORY] = [{"operation": "apply_warp"}]
        mark_direction_map(stack.data_array.attrs, zero=7.0)
        self.assertEqual(directions_on_image(stack), (True, 7.0))
        del stack.data_array.attrs[HISTORY]  # it does not go with this history
        self.assertIsNone(directions_on_image(stack))

    def test_joined_maps(self) -> None:
        first, second = maps()["angle"], turned(maps()["angle"], 90.0)
        joined = ops.shared_value_attrs([first, first])[0]
        self.assertEqual((joined["units"], joined[DIRECTION_MAP_KEY]["zero"]), ("deg", -25.0))
        # Lying otherwise: still directions, their place is not known.
        self.assertIsNone(ops.shared_value_attrs([first, second])[0][DIRECTION_MAP_KEY]["zero"])
        axes = stack_of(np.ones((4, 4)), "axes", units="deg", quantity="XMLD angle")
        self.assertEqual(ops.shared_value_attrs([first, axes]), ({}, "it mixes XMLD angles (axes) with other angles (directions)"))
        self.assertNotIn(DIRECTION_MAP_KEY, ops.shared_value_attrs([first, stack_of(np.ones((4, 4)), "w", units="deg")])[0])
        four = combine_stacks([second, second], name="four")
        self.assertEqual(directions_on_image(four), (True, 65.0))
        self.assertIsNone(directions_on_image(combine_stacks([first, second], name="four")))
        stacked = ops.insert_stack_data(
            second, [second], index=1, stacked_images=["a", "b"], stacked_sources=[{}, {}]
        )
        self.assertEqual(directions_on_image(stacked), (True, 65.0))

    def test_means_are_means_of_vectors(self) -> None:
        data = np.array([[179.0, -179.0, 90.0, 90.0], [170.0, -170.0, 0.0, 0.0]])
        stack = stack_of(data, "w")
        mark_direction_map(stack.data_array.attrs, zero=0.0)
        binned = ops.bin_stack(stack, (1, 2, 2), source_name="w")
        np.testing.assert_allclose(apart(binned.data[0], [[180.0, 45.0]]), 0.0, atol=1e-9)
        # Opposite directions cancel; as axes they were one.
        opposite = stack_of([[10.0, -170.0]] * 2, "w")
        mark_direction_map(opposite.data_array.attrs, zero=0.0)
        self.assertTrue(np.isnan(ops.bin_stack(opposite, (1, 2, 2), source_name="w").data).all())
        # Turned and resampled: every value is one of the map's own.
        for moved in (ops.rotate_stack(maps()["angle"], 33.0), ops.resample_stack(maps()["angle"], (1, 77, 91), source_name="w")):
            values = moved.data[np.isfinite(moved.data)]
            self.assertTrue(np.isin(values, maps()["angle"].data).all())


    def test_wheels_turn_with_the_map_they_show(self) -> None:
        stack = maps()["angle"]
        wheels = [
            {"kind": "colorwheel", "first": -180.0, "last": 180.0, "rotation": value} for value in (-25.0, 155.0, 65.0)
        ]
        stack.data_array.attrs["pyathina_drawing"] = wheels
        for angle, flips in ((40.0, ""), (25.0, "y"), (10.0, "x"), (0.0, "yx")):
            result = turned(stack, angle, flips)
            drawn = result.data_array.attrs["pyathina_drawing"]
            anticlockwise, offset = directions_on_image(result)
            with self.subTest(angle=angle, flips=flips):
                rotation, mirrored = wheel_turn(drawn[0])
                self.assertEqual(mirrored, not anticlockwise)
                self.assertAlmostEqual(float(apart(rotation, offset)), 0.0)
                self.assertEqual(drawn[1:], wheels[1:])  # they showed something else: the user's
        # Where the history does not say how the map lies, the user set the
        # wheel: it turns along.
        stack.data_array.attrs[HISTORY] = [{"operation": "apply_warp"}]
        drawn = ops.rotate_stack(stack, 10.0).data_array.attrs["pyathina_drawing"]
        self.assertEqual([wheel["rotation"] for wheel in drawn], [-15.0, 165.0, 75.0])


class _MapWindow(MainWindowTestCase):
    CLEAR_SETTINGS = ("angle_histogram",)

    def setUp(self) -> None:
        super().setUp()
        self.boxes = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(QMessageBox, kind, side_effect=lambda *args, **_kw: self.boxes.append(args[2]))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ids = {}

    # ------------------------------------------------------------ helpers
    def add(self, made: dict) -> None:
        self.ids = {name: self.window.add_stack_to_experiment(stack) for name, stack in made.items()}

    def stack(self, name: str = "angle") -> ImageStack:
        return self.window.experiment.get(self.ids[name]).stack

    def show(self, name: str = "angle", *, item_id: str | None = None):
        item_id = item_id or self.ids[name]
        if item_id not in self.window.stack_display_windows:
            self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.settle(display)
        return display

    def settle(self, display) -> None:
        for _ in range(4):
            self.app.processEvents()
        layer = display.viewer.drawing_layer
        if layer._wheel_timer.isActive():  # the wheel takes the new colors a little later
            layer._wheel_timer.stop()
            layer._repaint_wheels()
        self.app.processEvents()

    def every_map(self, step) -> None:
        """``step(display)`` through the window of each of the datasets."""
        for name in self.ids:
            step(self.show(name))
            self.app.processEvents()

    def new_datasets(self, step) -> None:
        """The same for a step that saves a new dataset: they take the place."""
        for name in self.ids:
            before = {item.item_id for item in self.window.experiment.items()}
            step(self.show(name))
            [made] = [item.item_id for item in self.window.experiment.items() if item.item_id not in before]
            self.ids[name] = made

    def wheel(self, display, rotation: float | None = None) -> dict:
        """What Color wheel… starts with; a wheel is added as it starts, or
        at ``rotation``."""
        asked = {}

        def ask(_parent, first, last, start, context):
            asked.update(range=(first, last), rotation=start, mirrored=context["mirrored"], note=context["note"])
            return first, last, start if rotation is None else rotation

        with patch.object(display.viewer.drawing_layer, "_ask_range", ask):
            self.assertIsNotNone(display.viewer.drawing_layer.add_color_wheel())
        self.settle(display)
        return asked

    def arrows(self, display):
        self.window._set_active_window(display.item_id, display)
        self.window.open_arrow_map_dialog()
        self.app.processEvents()
        return self.window._arrow_map_dialog_for(display)

    def on_screen(self, display, rows, columns):
        """Where pixels of the image are in the window's picture."""
        view, stack = display.viewer.plot.vb, display.stack
        points = [
            view.mapViewToScene(QPointF(float(stack.x_coords[c]), float(stack.y_coords[r])))
            for r, c in zip(rows, columns)
        ]
        return np.array([[point.x(), point.y()] for point in points])

    def seen(self, display, rows, columns):
        """The direction (degrees, anticlockwise from the right) in which the
        magnetization of the sample is seen on the screen at these pixels: from
        where the places of the sample are on it."""
        rows, columns = np.asarray(rows), np.asarray(columns)
        places = np.stack([self.stack("x").along(display.stack).data[0], self.stack("y").along(display.stack).data[0]])
        ny, nx = display.stack.shape2d
        by_column = (places[:, rows, np.minimum(columns + 1, nx - 1)] - places[:, rows, np.maximum(columns - 1, 0)])
        by_row = (places[:, np.minimum(rows + 1, ny - 1), columns] - places[:, np.maximum(rows - 1, 0), columns])
        here = self.on_screen(display, [1, 1, 2], [1, 2, 1])
        right_by_column, down_by_column = here[1] - here[0]
        right_by_row, down_by_row = here[2] - here[0]
        found = []
        for at in range(rows.size):
            here_x, here_y = places[:, rows[at], columns[at]]
            direction = float(on_the_sample(np.array([here_x]), np.array([here_y]))[0][0])
            wanted = [math.cos(math.radians(direction)), math.sin(math.radians(direction))]
            step = np.linalg.solve(np.column_stack((by_column[:, at], by_row[:, at])), wanted)
            right = step[0] * right_by_column + step[1] * right_by_row
            down = step[0] * down_by_column + step[1] * down_by_row
            found.append(math.degrees(math.atan2(-down, right)))
        return np.array(found)

    def pixels(self, display, inside: float = 3.0):
        """Rows and columns of pixels well inside the vortex and the domains,
        and not under the wheel."""
        x, y = (self.stack(name).along(display.stack).data[0] for name in "xy")
        known = np.isfinite(x) & np.isfinite(y)
        for step_x, step_y in ((inside, 0), (-inside, 0), (0, inside), (0, -inside)):
            known &= np.isfinite(on_the_sample(x + step_x, y + step_y)[0])
        known &= np.hypot(x + 26, y) > 6  # the vortex core
        known[:2] = known[-2:] = known[:, :2] = known[:, -2:] = False
        known[tuple(slice(None, None) for _ in known.shape)] &= np.isfinite(display.stack.data[0])
        rows, columns = np.nonzero(known)
        self.assertGreater(rows.size, 60)
        pick = np.linspace(0, rows.size - 1, 60).astype(int)
        return rows[pick], columns[pick]

    def check_colors(self, display) -> None:
        """On the picture of the window, each pixel has the color that the
        wheel has in the direction in which its magnetization is seen."""
        rows, columns = self.pixels(display)
        directions = self.seen(display, rows, columns)
        picture = display.viewer.grab().toImage()
        scale = picture.width() / display.viewer.width()

        def color(x, y) -> np.ndarray:
            pixel = picture.pixelColor(int(x * scale), int(y * scale))
            return np.array([pixel.red(), pixel.green(), pixel.blue()], dtype=float)

        [wheel] = [item for item in display.viewer.drawing_layer.items() if item.kind == "colorwheel"]
        box = wheel.outline_rect()
        view = display.viewer.plot.vb
        centre = view.mapToScene(box.center())
        places = self.on_screen(display, rows, columns)
        checked, wrong = 0, []
        for (x, y), direction in zip(places, directions):
            if math.hypot(x - centre.x(), y - centre.y()) < box.width() / 2 + 3:
                continue  # the wheel lies there
            t, reach = math.radians(direction), 0.3 * box.width()
            there = color(centre.x() + reach * math.cos(t), centre.y() - reach * math.sin(t))
            checked += 1
            wrong.append(np.abs(color(x, y) - there).max())
        self.assertGreater(checked, 40)
        # (A degree is 4 of 255; the wheel's place is read to a pixel.)
        self.assertLess(max(wrong), 40.0)
        self.assertLess(np.median(wrong), 12.0)

    def check_arrows(self, display, *, limit: float = 6.0) -> int:
        """Each arrow drawn has one head, which points along the direction seen
        at its place: read from the triangles that are painted."""
        view, stack = display.viewer.plot.vb, display.stack
        rows, columns, drawn = [], [], []
        for _color, _shafts, heads, _edge in display.arrow_map_item._chunks:
            points = np.array([[heads.elementAt(i).x, heads.elementAt(i).y] for i in range(heads.elementCount())])
            for tip, left, right in points.reshape(-1, 4, 2)[:, :3]:
                base = (left + right) / 2.0
                head, tail = view.mapViewToScene(QPointF(*tip)), view.mapViewToScene(QPointF(*base))
                drawn.append(math.degrees(math.atan2(-(head.y() - tail.y()), head.x() - tail.x())))
                rows.append(int(np.abs(stack.y_coords - base[1]).argmin()))
                columns.append(int(np.abs(stack.x_coords - base[0]).argmin()))
        rows, columns, drawn = np.array(rows), np.array(columns), np.array(drawn)
        self.assertEqual(rows.size, display.arrow_count)
        x, y = (self.stack(name).along(stack).data[0][rows, columns] for name in "xy")
        inner = np.isfinite(x) & (x > 0)  # domains: one direction in a block (the vortex turns along it)
        inner[inner] = np.isfinite(on_the_sample(x[inner], y[inner])[0])
        inner &= (rows > 0) & (rows < stack.shape2d[0] - 1) & (columns > 0) & (columns < stack.shape2d[1] - 1)
        self.assertGreater(np.count_nonzero(inner), 12)
        off = apart(drawn[inner], self.seen(display, rows[inner], columns[inner]))
        self.assertLess(float(np.median(off)), 1.0)
        self.assertLess(float(np.percentile(off, 80)), limit)
        return rows.size

    def check(self, display, *, colors: bool = True) -> None:
        if colors:
            item = display.arrow_map_item
            if item is not None:
                item.setVisible(False)
            self.settle(display)
            self.check_colors(display)
            if item is not None:
                item.setVisible(True)
        self.check_arrows(display)

    def check_new(self, display) -> None:
        """A new wheel and new arrows, and those that are there."""
        if any(item.kind == "colorwheel" for item in display.viewer.drawing_layer.items()):
            self.check(display)
            display.viewer.drawing_layer.set_records([])
        self.window._remove_arrow_map(display)
        self.window._close_arrow_map_dialog(self.window._display_key_for_window(display))
        self.wheel(display)
        dialog = self.arrows(display)
        self.assertNotIn("⚠", dialog.lbl_status.toolTip())
        self.window._apply_arrow_map(display, replace(dialog.settings(), block=5, threshold=0.9))
        self.check(display)

    def rotate(self, angle: float, flip_y: bool = False) -> None:
        """Image > Geometry > Rotate Image…, Overwrite, for each of the datasets."""
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.every_map(lambda display: self.window._overwrite_with_rotation(display.item_id, angle, flip_y))


class WheelAndArrowTests(_MapWindow):
    def test_a_new_window_a_new_wheel_and_new_arrows(self) -> None:
        for fov_rotation in (25.0, -110.0, 0.0):
            with self.subTest(fov_rotation=fov_rotation):
                self.add(maps(fov_rotation))
                display = self.show()
                self.assertEqual(display.viewer.hist.getLevels(), (-180.0, 180.0))
                asked = self.wheel(display)
                self.assertEqual((asked["range"], asked["rotation"], asked["mirrored"]), ((-180.0, 180.0), -fov_rotation, False))
                self.assertIn("0° of the lab is", asked["note"])
                settings = self.arrows(display).settings()
                self.assertEqual((settings.period, settings.offset, settings.anticlockwise), (360, -fov_rotation, True))
                self.assertEqual(settings.weight_item_id, self.ids["inplane"])
                self.assertEqual(settings.colour_mode, "single")
                self.assertNotIn("⚠", self.window._arrow_map_dialog_for(display).lbl_status.toolTip())
                self.window._apply_arrow_map(display, replace(settings, block=5, threshold=0.9))
                self.check(display)
                display.close()

    def test_the_wheels_dialog_says_when_it_is_wrong(self) -> None:
        self.add(maps())
        display, notes = self.show(), {}

        def run(dialog):
            rotation, first = dialog.findChild(QDoubleSpinBox, "wheel_rotation"), dialog.findChild(QLineEdit, "wheel_first")
            note, width = dialog.findChild(QLabel, "wheel_note"), dialog.sizeHint().width()
            for turn, start in ((-25.0, "-180"), (155.0, "-180"), (65.0, "-180"), (335.0, "-180"), (-25.0, "0")):
                rotation.setValue(turn)
                first.setText(start)
                notes[turn, start] = note.text()
                self.assertLessEqual(dialog.sizeHint().width(), width)
            return QDialog.DialogCode.Rejected

        with patch.object(QDialog, "exec", run):
            display.viewer.drawing_layer.add_color_wheel()
        right, wrong = "0° of the lab is at −25° on this image.", "⚠ Wrong directions: this map needs −25°."
        self.assertEqual(notes, {
            (-25.0, "-180"): right, (155.0, "-180"): wrong, (65.0, "-180"): wrong, (335.0, "-180"): right,
            (-25.0, "0"): "⚠ Directions go round in 360°: from −180 to 180.",
        })

    def test_levels_are_one_turn_whatever_is_in_view(self) -> None:
        self.add(maps())
        display = self.show()
        for press in (display.auto_contrast, display.histogram_mean_3sigma):
            press()
            self.assertEqual(display.viewer.hist.getLevels(), (-180.0, 180.0))
        display.viewer.plot.vb.setRange(QRectF(6.5, 5.0, 1.0, 1.0), padding=0)
        display._update_visible_contrast()
        self.assertEqual(display.viewer.hist.getLevels(), (-180.0, 180.0))
        # The colors of -180° and 180° are one.
        table = display.viewer.hist.getLookupTable(n=512, alpha=False)
        self.assertLess(np.abs(table[0].astype(int) - table[-1]).max(), 8)

    def test_the_mean_of_a_block_is_that_of_the_vectors(self) -> None:
        angle = np.where(np.arange(16)[None, :] % 2, -170.0, 60.0) * np.ones((16, 1))
        size = np.where(angle > 0, 3.0, 1.0)
        made = {"angle": stack_of(angle, "m_angle"), "inplane": stack_of(size, "m_inplane")}
        mark_direction_map(made["angle"].data_array.attrs, zero=0.0, map_id="m")
        mark_size_map(made["inplane"].data_array.attrs, zero=0.0, map_id="m")
        self.add(made)
        display = self.show()
        settings = replace(self.arrows(display).settings(), block=8)
        blocks = self.window._arrow_map_field(display, settings)
        t = np.deg2rad(angle)
        mean = math.degrees(math.atan2((size * np.sin(t)).sum(), (size * np.cos(t)).sum()))
        np.testing.assert_allclose(blocks.angle, mean, atol=1e-9)

    def test_after_later_turns_and_flips(self) -> None:
        self.add(maps())
        display = self.show()
        self.wheel(display)
        dialog = self.arrows(display)
        self.window._apply_arrow_map(display, replace(dialog.settings(), block=5, threshold=0.9))
        for angle, flip in ((40.0, False), (90.0, False), (0.0, True), (-33.0, False), (170.0, True)):
            with self.subTest(angle=angle, flip=flip):
                self.rotate(angle, flip)
                self.check(self.show())
        self.check_new(self.show())
        self.assertEqual(self.boxes, [])

    def test_a_new_wheel_on_a_mirrored_image_is_mirrored(self) -> None:
        self.add(maps())
        self.rotate(15.0, True)
        display = self.show()
        asked = self.wheel(display)
        self.assertEqual((asked["mirrored"], asked["rotation"]), (True, 40.0))
        [record] = display.viewer.drawing_layer.records()
        self.assertEqual(wheel_turn(record), (40.0, True))
        self.arrows(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5))
        self.check(display)

    def test_after_exchanged_and_reversed_axes(self) -> None:
        self.add(maps())
        display = self.show()
        self.wheel(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5, threshold=0.9))
        with patch.object(QInputDialog, "getItem", return_value=("YXZ  (new X=Y)", True)):
            self.every_map(lambda _display: self.window.rotate_active_axes())
        self.check(self.show())
        for name, item_id in self.ids.items():
            set_scaling(self.window, self.window.experiment.get(item_id), (11.9, 0.0), (0.0, 11.9))
        self.check(self.show())
        self.check_new(self.show())

    def test_after_binning_resampling_and_a_crop(self) -> None:
        def binned(_display) -> None:
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.factors.return_value = (1, 2, 2)
            with patch("pyathina.app_image_operations.BinningDialog", return_value=dialog):
                self.window.bin_active_image()

        def resampled(_display) -> None:
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.target_shape.return_value = (1, 200, 200)
            dialog.interpolation_method.return_value = "linear"
            with patch("pyathina.app_image_operations.ResamplingDialog", return_value=dialog):
                self.window.resample_active_image()

        def cropped(display) -> None:
            self.window._partition_region(
                display.item_id, QRectF(0.55, 1.0, 10.8, 9.9), layer=None, suffix="_PART", operation="partition_wave"
            )

        def viewed(display) -> None:
            self.window._partition_region(
                display.item_id, QRectF(0.55, 1.0, 10.8, 9.9), even=False, suffix="_view", operation="save_current_view"
            )

        for step in (cropped, viewed, resampled, binned):
            with self.subTest(step=step.__name__):
                self.add(maps())
                self.show()
                self.new_datasets(step)
                display = self.show()
                self.assertTrue(is_direction_map(display.stack))
                self.assertEqual(directions_on_image(display.stack), (True, -25.0))
                self.check_new(display)

    def test_after_a_drift_shift(self) -> None:
        self.add({name: stack_of(np.concatenate([part.data, part.data]), part.name, **part.data_array.attrs) for name, part in maps().items()})
        from pyathina.processing import apply_shift

        stack = self.stack()
        moved = np.stack([layer if not at else apply_shift(layer, (3.0, -4.0), order=0) for at, layer in enumerate(stack.data)])
        result = ImageStack.from_xarray(stack.data_array.copy(data=moved), name=stack.name)
        item = self.window.experiment.get(self.ids["angle"])
        self.window._record_image_operation(result, item, "drift_correction")
        self.assertEqual(directions_on_image(result), (True, -25.0))

    def test_after_a_drift_correction_that_turned_a_layer(self) -> None:
        from pyathina.drift import store_saved_drift

        made = maps()["angle"]
        middle = (np.array(made.shape2d[::-1]) - 1) / 2

        def turn(degrees: float) -> np.ndarray:
            angle, matrix = math.radians(degrees), np.eye(3)
            matrix[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
            matrix[:2, 2] = middle - matrix[:2, :2] @ middle
            return matrix

        two = {"Co_angle": stack_of(np.concatenate([made.data] * 2), "Co_angle", **made.data_array.attrs)}
        # A registration turns every layer by some tenths of a degree.
        for name, degrees in (("Co_little", 0.3), ("Co_much", -8.0)):
            two[name] = stack_of(np.ones((2, *made.shape2d)), name)
            store_saved_drift(
                two[name].data_array.attrs, two[name].data.shape, np.zeros((2, 2)), np.stack([np.eye(3), turn(degrees)]),
                ["translation", "euclidean"], {"method": "ecc_registration"},
            )
        self.add(two)
        console = self.window._console_window().console
        console.push("Co_near = ApplyDrift(Co_angle, Co_little)")
        console.push("Co_turned = ApplyDrift(Co_angle, Co_much)")
        self.app.processEvents()
        by_name = {item.name: item for item in self.window.experiment.items()}
        self.assertEqual(directions_on_image(by_name["Co_near"].stack), (True, -25.0))
        self.assertIsNone(directions_on_image(by_name["Co_turned"].stack))
        display = self.show(item_id=by_name["Co_turned"].item_id)
        self.assertIn("⚠ It is not known how this image lies", self.arrows(display).lbl_status.toolTip())
        # Of a correction measured on the map itself, the model of each layer is known.
        for model, known in (("translation", (True, -25.0)), ("euclidean cumulative", None)):
            result = by_name["Co_angle"].stack.copy(deep=True)
            self.window._record_image_operation(
                result, by_name["Co_angle"], "drift_correction", models=["translation", model]
            )
            self.assertEqual(directions_on_image(result), known)

    def test_steps_of_the_console(self) -> None:
        self.add(maps())
        display = self.show()
        self.wheel(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5, threshold=0.9))
        console = self.window._console_window().console
        for line, known in (
            ("{0} = RotateImage({0}, 30)", True), ("{0} = Crop({0}, 10, 14, 130, 120)", True),
            ("{0} = Shift({0}, 3, -4, order=0)", True), ("{0} = RotateImage({0}, 0, flip_y=True)", True),
            ("SetScale/I y, 11.9, 0, {0}", True), ("{0} = Bin({0}, 2)", True),
            ("{0} = RotateImage(W('root:{0}'), 30)", True),
        ):
            for name in self.ids:
                run = console.run_igor_line if line.startswith("Set") else console.push
                run(line.format(self.window.experiment.get(self.ids[name]).name))
                self.app.processEvents()
            with self.subTest(line=line):
                self.assertEqual(directions_on_image(self.stack()) is not None, known)
                self.check(self.show())
        # A line that may do anything: said in the wheel's dialog and by the arrows.
        console.push("Co_plus_m_angle = Co_plus_m_angle[:, ::-1]")
        display = self.show()
        self.assertIsNone(directions_on_image(display.stack))
        self.assertIn("⚠ It is not known how this image lies", self.wheel(display)["note"])
        self.assertIn("⚠ It is not known how this image lies", self.arrows(display).lbl_status.toolTip())

    def test_restore_from_backup(self) -> None:
        self.add(maps())
        display = self.show()
        self.wheel(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5, threshold=0.9))
        self.rotate(50.0, True)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            for item_id in self.ids.values():
                self.window.restore_experiment_backup(item_id)
        display = self.show()
        self.assertEqual(directions_on_image(display.stack), (True, -25.0))
        self.check(display)

    def test_after_saving_and_opening(self) -> None:
        self.add(maps())
        self.rotate(40.0, True)
        display = self.show()
        self.wheel(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5, threshold=0.9))
        names = {name: self.window.experiment.get(item_id).name for name, item_id in self.ids.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "maps.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        items = {item.name: item.item_id for item in self.window.experiment.items() if item.kind != "backup"}
        self.ids = {name: items[there] for name, there in names.items()}
        display = self.show()
        self.assertEqual(directions_on_image(display.stack), (False, 65.0))
        self.assertEqual(mark_of(self.stack("inplane"), SIZE)["map_id"], "first")
        self.check(display)
        self.check_new(display)

    def test_a_second_window_and_a_saved_graph_turn_along(self) -> None:
        self.add(maps())
        display = self.show()
        self.wheel(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5, threshold=0.9))
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="Graph"):
            self.assertIsNotNone(self.window.save_graph(display))
        second = self.window.display_experiment_item(self.ids["angle"])
        self.assertIsNot(second, display)
        self.assertFalse(second.shows_image_drawing)
        self.wheel(second)
        self.window._apply_arrow_map(second, replace(self.arrows(second).settings(), block=5, threshold=0.9))
        # A quarter turn leaves the axes as they are.
        self.rotate(90.0)
        self.settle(second)
        self.check(second)
        graph = self.window.recreate_saved_graph("Graph")
        self.settle(graph)
        self.check(graph)
        self.assertEqual([wheel_turn(record) for record in graph.drawing_records()], [(65.0, False)])

    def test_the_arrows_say_what_is_wrong(self) -> None:
        self.add(maps())
        display = self.show()
        dialog = self.arrows(display)
        for change, said in (
            ({"offset": 0.0}, "⚠ These arrows need Offset −25° and Anticlockwise."),
            ({"offset": 155.0}, "⚠ These arrows need Offset −25° and Anticlockwise."),  # opposite: no end of an axis
            ({"offset": 65.0}, "⚠ These arrows need Offset −25° and Anticlockwise."),
            ({"period": 180}, "⚠ This map holds directions: 180° takes opposite ones for the same."),
        ):
            with self.subTest(change=change):
                dialog.changed.emit(replace(dialog.settings(), **change))
                self.assertIn(said, dialog.lbl_status.toolTip())
                self.assertEqual(dialog.status_link, "Set them")
                dialog.match_wheel_requested.emit()
                settings = dialog.settings()
                self.assertEqual((settings.period, settings.offset, settings.anticlockwise), (360, -25.0, True))
                self.assertNotIn("⚠", dialog.lbl_status.toolTip())
        self.wheel(display, 155.0)
        self.window._refresh_arrow_map(display)
        self.window._show_arrow_map_status(display, dialog, dialog.settings())
        self.assertIn("⚠ The color wheel does not show them", dialog.lbl_status.toolTip())

    def test_a_weight_map_that_was_not_turned_is_said(self) -> None:
        self.add(maps())
        self.show("inplane")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            display = self.show()
            self.arrows(display)
            self.window._overwrite_with_rotation(self.ids["angle"], 90.0, False)
        dialog = self.arrows(self.show())
        self.assertIn("⚠ The angle map lies turned against its weight map.", dialog.lbl_status.toolTip())

    def test_arrows_on_the_map_of_the_size(self) -> None:
        self.add(maps())
        display = self.show("inplane")
        settings = self.arrows(display).settings()
        self.assertEqual((settings.angle_item_id, settings.weight_item_id), (self.ids["angle"], self.ids["inplane"]))
        self.assertEqual((settings.offset, settings.colour_mode), (-25.0, "angle"))
        self.window._apply_arrow_map(display, replace(settings, block=5, threshold=0.9))
        self.check(display, colors=False)
        # By angle: the colors of the map itself.
        angle = self.show("angle")
        color_of = colors_of(angle)
        arrows = display.arrow_map_item
        blocks = self.window._arrow_map_field(display, replace(settings, block=5, threshold=0.9))
        self.assertGreater(len(arrows._chunks), 4)
        drawn = self.window._arrow_map_arrows(display, replace(settings, block=5, threshold=0.0), blocks)
        values = blocks.angle[np.isfinite(blocks.angle)]
        for value, color in zip(values, drawn.colours):
            on_map = color_of(value)
            self.assertLess(np.abs(np.array([color.red(), color.green(), color.blue()]) - on_map).max(), 60, (value, color.getRgb(), on_map))

    def test_the_error_map_is_no_angle_map(self) -> None:
        self.add({**maps(), "error": stack_of(np.full((SIZE_PX, SIZE_PX), 3.0), "Co_plus_m_angle_error", units="± deg")})
        self.assertEqual(self.arrows(self.show("error")).settings().angle_item_id, self.ids["angle"])

    def test_another_angle_map_in_the_dialog(self) -> None:
        self.add({**maps(), "axes": stack_of(np.full((SIZE_PX, SIZE_PX), 30.0), "axes", units="deg", quantity="XMLD angle")})
        display = self.show("x")
        dialog = self.arrows(display)
        dialog.cmb_angles.setCurrentIndex(dialog.cmb_angles.findData(self.ids["axes"]))
        self.assertEqual((dialog.settings().period, dialog.settings().weight_item_id), (180, ""))
        dialog.cmb_angles.setCurrentIndex(dialog.cmb_angles.findData(self.ids["angle"]))
        settings = dialog.settings()
        self.assertEqual((settings.period, settings.offset, settings.weight_item_id), (360, -25.0, self.ids["inplane"]))

    def test_directions_that_count_from_the_first_image(self) -> None:
        self.add(maps(0.0, of=FIRST_IMAGE))
        self.assertIn("It counts from the first image: no FoVRot was known.", self.wheel(self.show())["note"])

    def test_saved_block_means_and_the_copied_arrows(self) -> None:
        self.add(maps())
        display = self.show()
        dialog = self.arrows(display)
        self.window._apply_arrow_map(display, replace(dialog.settings(), block=5, threshold=0.9))
        self.window._save_arrow_map_datasets(display)
        [block] = [item for item in self.window.experiment.items() if item.name.endswith("_block5_angle")]
        self.assertTrue(is_direction_map(block.stack))
        self.assertEqual(directions_on_image(block.stack), (True, -25.0))
        count = display.arrow_count
        self.window._copy_arrow_map_to_drawing(display)
        lines = [record for record in display.viewer.drawing_layer.records() if record["kind"] == "line"]
        self.assertEqual(len(lines), count)
        self.assertFalse(any(record["style"]["arrow_start"] for record in lines))


class FigureTests(_MapWindow):
    def test_a_figure_page_shows_the_window_and_follows_a_later_turn(self) -> None:
        self.add(maps())
        display = self.show()
        self.wheel(display)
        self.window._apply_arrow_map(display, replace(self.arrows(display).settings(), block=5, threshold=0.9))
        self.check(display)
        panel = self.window._figure_panel_of(display)

        def same_as_the_window() -> None:
            shown, content = self.show(), self.window._figure_content(panel)
            self.assertEqual(content.levels, (-180.0, 180.0))
            np.testing.assert_array_equal(content._lut[[0, 200, -1]], shown.viewer.hist.getLookupTable(n=512, alpha=False)[[0, 200, -1]])
            [wheel] = [record for record in content._records if record["kind"] == "colorwheel"]
            [there] = [record for record in shown.viewer.drawing_layer.records() if record["kind"] == "colorwheel"]
            self.assertEqual((wheel["first"], wheel["last"], wheel_turn(wheel)), (there["first"], there["last"], wheel_turn(there)))

            def heads(item) -> list:
                return [(p.elementAt(i).x, p.elementAt(i).y) for _c, _s, p, _e in item._chunks for i in range(p.elementCount())]

            np.testing.assert_allclose(heads(content._arrows), heads(shown.arrow_map_item))

        same_as_the_window()
        # A quarter turn, and a flip: the page kept how the map lay.
        self.rotate(90.0)
        self.check(self.show())
        same_as_the_window()
        self.rotate(0.0, True)
        self.check(self.show())
        same_as_the_window()


    def test_a_picture_file_of_the_map_has_its_colors(self) -> None:
        from PIL import Image

        self.add(maps())
        color_of = colors_of(self.show())
        for value in (-179.0, -120.0, -90.0, -30.0, 0.0, 45.0, 90.0, 170.0):
            self.assertLess(np.abs(direction_colors(value).astype(int) - color_of(value)).max(), 14, value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.png"
            export_image_item(self.window.experiment.get(self.ids["angle"]), path, format_name="PNG", scope="image")
            with Image.open(path) as picture:
                pixels = np.asarray(picture.convert("RGB"))
        np.testing.assert_array_equal(pixels, direction_colors(self.stack().data[0]))


class HistogramTests(_MapWindow):
    def test_the_rose_covers_the_whole_circle(self) -> None:
        self.add({**maps(), "axes": stack_of(np.linspace(-89, 89, 64).reshape(8, 8), "axes", units="deg", quantity="XMLD angle")})
        self.show("axes")
        self.window.show_angle_histogram()
        window = self.window.angle_histogram_window
        self.assertIsInstance(window, AngleHistogramWindow)
        window.refresh()
        self.assertEqual(window.period, 180)
        display = self.show()
        window.set_target(display)
        window.refresh()
        self.assertEqual((window.period, window.histogram.period, window.histogram.bins), (360, 360, 72))
        counts, data = window.histogram.counts, display.stack.data[0]
        expected = np.bincount((np.mod(data[np.isfinite(data)], 360.0) // 5).astype(int), minlength=72)
        np.testing.assert_array_equal(counts, expected)
        # Each wedge has the color of its own direction, with and without a wheel.
        color_of = colors_of(display)
        for wheel in (False, True):
            if wheel:
                self.wheel(display)
            colors = window._wedge_colors(window.histogram).astype(int)
            for centre, color, count in zip(window.histogram.centers, colors, counts):
                value = (centre + 180.0) % 360.0 - 180.0
                if count:
                    self.assertLess(np.abs(color - color_of(value)).max(), 24)
        # The symmetry chosen for maps of axes is kept.
        window.set_target(self.show("axes"))
        window.refresh()
        self.assertEqual(window.period, 180)

    def test_a_wedge_beyond_the_last_value_does_not_get_the_opposite_color(self) -> None:
        data = np.concatenate([np.full(50, 96.0), np.linspace(-95.0, 90.0, 50)]).reshape(10, 10)
        stack = stack_of(data, "w")
        mark_direction_map(stack.data_array.attrs, zero=0.0)
        self.add({"angle": stack})
        display = self.show()
        self.window.show_angle_histogram()
        window = self.window.angle_histogram_window
        window.set_target(display)
        window.refresh()
        color_of = colors_of(display)
        color = window._wedge_colors(window.histogram).astype(int)[19]  # 95° to 100°
        self.assertLess(np.abs(color - color_of(96.0)).max(), 24)

    def test_directions_and_axes_are_not_counted_together(self) -> None:
        self.add({**maps(), "axes": stack_of(np.ones((SIZE_PX, SIZE_PX)), "axes", units="deg", quantity="XMLD angle")})
        self.show("axes")
        self.window.show_angle_histogram()
        window = self.window.angle_histogram_window
        window.refresh()
        chosen = [self.window.experiment.get(self.ids[name]) for name in ("angle", "axes")]
        with patch.object(window, "_selected_items", return_value=chosen):
            window.show_dataset_series()
        self.assertIn("cannot be counted together", self.boxes[-1])
        self.assertEqual(window.series_windows, [])

    def two_domains(self) -> None:
        """The maps of a sample of which the domain along 30° is the strong
        one (0.05) and that along 150° the weak one. No FoVRot."""
        way = np.where(np.arange(96)[:, None] < 48, 30.0, 150.0) * np.ones(96)
        film = magnetic_sample.film(way, size=np.where(way == 30.0, 0.05, 0.02), out=np.where(way == 30.0, 0.05, 0.02))
        light = (0.0, 72.0, 144.0, 216.0, 288.0)
        stack = magnetic_sample.stack_of(magnetic_sample.xmcd_images(light, film, noise=1e-5), z=light, unit="deg")
        self.add(saved_maps(magnetization_map(stack, Settings(light)), stack, {"name": "Co_xmcd"}))

    def turn(self, name: str) -> None:
        self.show(name)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window._overwrite_with_rotation(self.ids[name], 180.0, False)

    def test_only_where_a_map_turned_since_is_said(self) -> None:
        """The rose showed the direction of the weak domain as that of the
        strong one, without a word."""
        self.two_domains()
        display = self.show()
        self.window.show_angle_histogram()
        window = self.window.angle_histogram_window

        def strongest(name: str) -> tuple[float, str]:
            window.set_target(self.show())
            window._fill_only_where()
            window.cmb_only.setCurrentIndex(window.cmb_only.findData(self.ids[name]))
            values = self.stack(name).data
            window.spin_threshold.setValue(float(values.min() + values.max()) / 2)
            window.refresh()
            return window.histogram.centers[np.argmax(window.histogram.counts)] // 60, window.lbl_error.text()

        for name in ("inplane", "out"):
            with self.subTest(name=name):
                self.assertEqual(strongest(name), (0, ""))
                self.turn(name)
                domain, said = strongest(name)
                self.assertEqual(domain, 2)
                self.assertIn("lies turned against this image", said)
                # The arrows on it say the same.
                self.assertIn("⚠ The angle map lies turned", self.arrows(self.show(name)).lbl_status.toolTip())
                self.turn(name)
                self.assertEqual(strongest(name), (0, ""))
        self.assertIs(self.show(), display)

    def test_the_polar_plot_of_a_map_turned_since_is_said(self) -> None:
        self.two_domains()
        chosen = [self.ids["angle"], self.ids["inplane"]]

        def plot():
            with patch.object(self.window.workspace, "selected_item_ids", return_value=chosen), patch(
                "pyathina.app_xmcd.run_dialog", return_value=True
            ):
                self.window.make_domain_polar_plot()
            window = self.window.domain_polar_windows[-1]
            self.addCleanup(window.close)
            return window

        self.assertTrue(plot().note_label.isHidden())
        self.turn("inplane")
        note = plot().note_label
        self.assertFalse(note.isHidden())
        self.assertIn("lies turned against", note.text())
        self.turn("angle")  # both alike
        self.assertTrue(plot().note_label.isHidden())
        self.assertEqual(self.boxes, [])

    def test_the_polar_plot_covers_the_whole_circle(self) -> None:
        self.add(maps())
        items = [self.window.experiment.get(self.ids[name]) for name in ("x", "angle", "inplane")]
        dialog = DomainPolarDialog(items, [self.ids["angle"]])
        self.addCleanup(dialog.deleteLater)
        settings = dialog.settings()
        self.assertEqual((settings["periodicity"], settings["radius_item_id"]), (360, self.ids["inplane"]))
        dialog.cmb_angle.setCurrentIndex(dialog.cmb_angle.findData(self.ids["x"]))
        self.assertEqual(dialog.settings()["periodicity"], 180)


class SliceViewerTests(_MapWindow):
    def test_a_stack_of_maps(self) -> None:
        angle = maps()["angle"]
        attrs = dict(angle.data_array.attrs)
        self.add({"angle": stack_of(np.concatenate([angle.data] * 3), "series", **attrs)})
        item = self.window.experiment.get(self.ids["angle"])
        self.window._show_slice_viewer(item)
        viewer = self.window.slice_viewer_windows[item.item_id]
        self.addCleanup(viewer.close)
        table = viewer.views["z"].hist.getLookupTable(n=512, alpha=False).astype(int)
        self.assertLess(np.abs(table[0] - table[-1]).max(), 8)
        for view in viewer.views.values():
            self.assertEqual(tuple(view.hist.getLevels()), (-180.0, 180.0))
        # The plane under a line is one of directions too: in the image's colors.
        viewer.draw_line("z", (2.0, 2.0), (9.0, 9.0))
        self.app.processEvents()
        plane = viewer.panel.plane_image
        self.assertEqual(tuple(plane.levels), (-180.0, 180.0))
        self.assertGreater(np.ptp(np.asarray(plane.lut)[100]), 100)

    def test_the_plane_profile_and_what_is_saved_of_it(self) -> None:
        angle = maps()["angle"]
        attrs = dict(angle.data_array.attrs)
        self.add({"angle": stack_of(np.concatenate([angle.data] * 3), "series", **attrs)})
        display = self.show()
        display.viewer._set_line_roi_points(QPointF(1.0, 6.0), QPointF(11.0, 6.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        self.assertEqual(plane.hist.getLevels(), (-180.0, 180.0))
        plane.histogram_mean_3sigma()
        self.assertEqual(plane.hist.getLevels(), (-180.0, 180.0))
        self.window.save_plane_profile()
        saved = self.window.experiment.items()[-1]
        self.assertTrue(is_direction_map(saved.stack))  # shown and averaged as directions
        self.assertIsNone(directions_on_image(saved.stack))  # none is seen along a line

    def test_saved_slices(self) -> None:
        angle = maps()["angle"]
        self.add({"angle": stack_of(np.concatenate([angle.data] * 3), "series", **angle.data_array.attrs)})
        self.window._save_slices(self.ids["angle"], [("z", 1), ("x", 60)], 1)
        layer, cut = self.window.experiment.items()[-2:]
        self.assertEqual(directions_on_image(layer.stack), (True, -25.0))
        self.assertTrue(is_direction_map(cut.stack))
        self.assertIsNone(directions_on_image(cut.stack))


if __name__ == "__main__":
    unittest.main()
