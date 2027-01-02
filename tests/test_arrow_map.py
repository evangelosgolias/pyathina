"""Arrow map (Operations > Magnetism > Arrow map): circular block means of an
angle map drawn as arrows. Expected values are worked out here from the
definition: a block's mean is the direction of the summed unit vectors at
360°·θ/P (weighted), scaled back by P/360°, its uniformity the summed
vector's length over the total weight."""

from __future__ import annotations

import math
from dataclasses import replace
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina.arrow_map import (
    ArrowMapItem,
    ArrowMapSettings,
    arrows_of,
    block_field,
    csv_text,
    drawing_records,
    grid_origin,
    pixel_size,
    to_degrees,
)
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def one_block(values, period, weight=None):
    values = np.asarray(values, dtype=np.float64)
    blocks = block_field(values, period=period, block=values.shape[0], weight=weight)
    return float(blocks.angle[0, 0]), float(blocks.uniformity[0, 0])


class BlockFieldTests(unittest.TestCase):
    def test_circular_mean_across_the_wrap(self) -> None:
        # Directions: 179° and −179° are 2° apart; their mean is 180°.
        values = np.full((4, 4), 179.0)
        values[::2] = -179.0
        angle, uniformity = one_block(values, 360)
        self.assertAlmostEqual(angle, 180.0, places=9)
        self.assertAlmostEqual(uniformity, math.cos(math.radians(1.0)), places=12)
        # Axes: 89° and −89° are 2° apart; their mean is 90°.
        values = np.full((4, 4), 89.0)
        values[::2] = -89.0
        angle, uniformity = one_block(values, 180)
        self.assertAlmostEqual(angle, 90.0, places=9)
        self.assertAlmostEqual(uniformity, math.cos(math.radians(2.0)), places=12)
        # θ and θ + 180° are the same axis.
        values = np.full((4, 4), 30.0)
        values[1::2] = 210.0
        angle, uniformity = one_block(values, 180)
        self.assertAlmostEqual(angle, 30.0, places=9)
        self.assertAlmostEqual(uniformity, 1.0, places=12)

    def test_half_and_half_and_weights(self) -> None:
        values = np.zeros((4, 4))
        values[:, 2:] = 90.0
        angle, uniformity = one_block(values, 360)
        self.assertAlmostEqual(angle, 45.0, places=9)
        self.assertAlmostEqual(uniformity, math.sqrt(0.5), places=12)
        # 0° with weight 3, 90° with weight 1: atan2(1, 3), |(3, 1)| / 4.
        weight = np.where(values == 0.0, 3.0, 1.0)
        angle, uniformity = one_block(values, 360, weight)
        self.assertAlmostEqual(angle, math.degrees(math.atan2(1.0, 3.0)), places=9)
        self.assertAlmostEqual(uniformity, math.sqrt(10.0) / 4.0, places=12)
        # Axial data double the angles: 0° and 90° cancel.
        angle, uniformity = one_block(values, 180)
        self.assertAlmostEqual(uniformity, 0.0, places=12)

    def test_invalid_pixels_weights_and_the_grid(self) -> None:
        values = np.full((8, 10), 20.0)
        values[:4, :4] = np.nan  # a block without valid pixels
        values[4:, 4:5] = np.nan  # 12 of 16 valid: still a block
        weight = np.ones_like(values)
        weight[4:, :4] = np.nan  # no weight: counts 0, block empty
        x = 10.0 + 0.5 * np.arange(10)
        y = -2.0 + 0.25 * np.arange(8)
        blocks = block_field(values, period=360, block=4, weight=weight, x_coords=x, y_coords=y)
        self.assertEqual((blocks.rows, blocks.columns), (2, 2))  # full blocks only
        self.assertEqual(blocks.left_out, (2, 0))
        np.testing.assert_allclose(blocks.x, [10.75, 12.75])  # pixel 1.5 and 5.5
        np.testing.assert_allclose(blocks.y, [-1.625, -0.625])
        self.assertTrue(np.isnan(blocks.angle[0, 0]))
        self.assertTrue(np.isnan(blocks.angle[1, 0]))
        self.assertAlmostEqual(float(blocks.angle[1, 1]), 20.0, places=9)
        self.assertEqual(int(blocks.count[1, 1]), 12)
        self.assertEqual(int(blocks.count[0, 0]), 0)
        with self.assertRaises(ValueError):
            block_field(values, period=90, block=4)
        with self.assertRaises(ValueError):
            block_field(values, period=360, block=9)

    def test_grid_offset(self) -> None:
        rng = np.random.default_rng(5)
        theta = rng.uniform(-180.0, 180.0, (37, 45))
        weight = rng.uniform(0.0, 2.0, (37, 45))
        x = 3.0 + 0.25 * np.arange(45)
        y = -1.0 + 0.5 * np.arange(37)
        shifted = block_field(theta, period=360, block=8, weight=weight, x_coords=x, y_coords=y, offset=(3, 2))
        # The same as the map without its first 3 columns and 2 rows.
        cropped = block_field(
            theta[2:, 3:], period=360, block=8, weight=weight[2:, 3:], x_coords=x[3:], y_coords=y[2:]
        )
        for name in ("angle", "uniformity", "weight", "x", "y"):
            np.testing.assert_allclose(getattr(shifted, name), getattr(cropped, name), err_msg=name)
        self.assertEqual((shifted.offset, shifted.left_out), ((3, 2), (2, 3)))
        # Borders at pixel edges: half a pixel before pixels 3, 11, … (x)
        # and 2, 10, … (y).
        np.testing.assert_allclose(shifted.x_edges, 3.0 + 0.25 * (np.arange(6) * 8 + 2.5))
        np.testing.assert_allclose(shifted.y_edges, -1.0 + 0.5 * (np.arange(5) * 8 + 1.5))
        with self.assertRaises(ValueError):
            block_field(theta, period=360, block=8, offset=(40, 0))
        # Centred: 45 = 5·8 + 5 px → 2 at the left, 3 at the right; 37 alike.
        self.assertEqual(grid_origin(ArrowMapSettings(block=8, grid_centred=True), (37, 45)), (2, 2))
        # Set by hand: less than a block.
        self.assertEqual(grid_origin(ArrowMapSettings(block=4, grid_x=9, grid_y=2), (37, 45)), (3, 2))

    def test_radians_and_pixel_size(self) -> None:
        np.testing.assert_allclose(to_degrees([np.pi / 2], "radians"), [90.0])
        np.testing.assert_allclose(to_degrees([45.0], "degrees"), [45.0])
        self.assertAlmostEqual(pixel_size(np.arange(5) * 0.02, np.arange(4) * 0.01), 0.01)


class PlacesTests(unittest.TestCase):
    def test_arrows_lie_on_their_pixels_where_coordinates_repeat(self) -> None:
        """The image draws such a row pixel by pixel; the arrows and the grid
        took the coordinates, and lay on each other."""
        for x, block, drawn, edges in (
            ([0, 0, 2, 2], 1, [-0.5, 0.5, 1.5, 2.5], [-1, 0, 1, 2, 3]),
            ([0, 1, 2, 3], 2, [0.5, 2.5], [-0.5, 1.5, 3.5]),
            ([3, 2, 1, 0], 2, [2.5, 0.5], [3.5, 1.5, -0.5]),
        ):
            field = block_field(np.zeros((4, 4)), period=180, block=block, x_coords=x)
            np.testing.assert_allclose(arrows_of(field, ArrowMapSettings(block=block), pixel=1.0).x[: len(drawn)], drawn)
            np.testing.assert_allclose(field.x_edges, edges)


class ArrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def field(self, angle, period=360, uniformity=1.0):
        values = np.full((4, 4), float(angle))
        blocks = block_field(values, period=period, block=4)
        blocks.uniformity[...] = uniformity
        return blocks

    def test_directions_as_the_image_shows_them(self) -> None:
        settings = ArrowMapSettings(scale=1.0)
        # 90° points up the screen: −y when y grows downward.
        arrows = arrows_of(self.field(90.0), settings, pixel=0.5, y_down=True)
        np.testing.assert_allclose([arrows.ux[0], arrows.uy[0]], [0.0, -1.0], atol=1e-12)
        arrows = arrows_of(self.field(90.0), settings, pixel=0.5, y_down=False)
        np.testing.assert_allclose([arrows.ux[0], arrows.uy[0]], [0.0, 1.0], atol=1e-12)
        clockwise = ArrowMapSettings(anticlockwise=False, offset=30.0)
        arrows = arrows_of(self.field(90.0), clockwise, pixel=0.5)
        expected = math.radians(-90.0 + 30.0)
        np.testing.assert_allclose([arrows.ux[0], arrows.uy[0]], [math.cos(expected), -math.sin(expected)], atol=1e-12)
        self.assertEqual(arrows.length[0], 0.9 * 4 * 0.5)  # scale × block × pixel
        self.assertFalse(arrows.double)
        self.assertTrue(arrows_of(self.field(10.0, 180), settings, pixel=1.0).double)

    def test_length_threshold_and_colour(self) -> None:
        blocks = block_field(np.zeros((8, 8)), period=360, block=4)
        blocks.uniformity[...] = [[1.0, 0.6], [0.4, 0.8]]
        blocks.weight[...] = [[2.0, 1.0], [1.0, 4.0]]
        settings = ArrowMapSettings(scale=1.0, threshold=0.5)
        arrows = arrows_of(blocks, settings, pixel=1.0)
        self.assertEqual((arrows.count, arrows.hidden), (3, 1))
        np.testing.assert_allclose(arrows.length, [4.0, 2.4, 3.2])  # by uniformity
        settings.length_mode = "weight"
        np.testing.assert_allclose(arrows_of(blocks, settings, pixel=1.0).length, [2.0, 1.0, 4.0])
        settings.length_mode = "fixed"
        settings.hide = False
        arrows = arrows_of(blocks, settings, pixel=1.0)
        np.testing.assert_allclose(arrows.length, [4.0] * 4)
        self.assertEqual(arrows.colours[0].hue(), 0)  # 0°: red
        settings.colour_mode = "single"
        settings.colour = "#00ff00"
        self.assertEqual(arrows_of(blocks, settings, pixel=1.0).colours[0].name(), "#00ff00")

    def test_item_drawing_records_and_csv(self) -> None:
        blocks = block_field(np.full((8, 8), 0.0), period=180, block=4, x_coords=np.arange(8.0), y_coords=np.arange(8.0))
        settings = ArrowMapSettings(period=180, scale=1.0, colour_mode="single", colour="#ffffff")
        arrows = arrows_of(blocks, settings, pixel=1.0)
        item = ArrowMapItem()
        item.set_arrows(arrows, line_width=2.0, outline=True)
        self.assertEqual(item.arrow_count, 4)
        self.assertEqual(item.path_count(), 1)  # one colour, one path
        self.assertFalse(item.boundingRect().isEmpty())
        records = drawing_records(arrows, settings)
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["points"], [[-0.5, 1.5], [3.5, 1.5]])  # centred, 4 long
        self.assertTrue(records[0]["style"]["arrow_start"] and records[0]["style"]["arrow_end"])
        text = csv_text(blocks, settings, x_units="µm", y_units="µm").splitlines()
        self.assertEqual(text[0], "x (µm),y (µm),angle (deg),uniformity,mean weight,pixels,arrow,direction drawn (deg)")
        self.assertEqual(len(text), 5)
        self.assertEqual(text[1], "1.5,1.5,0,1,1,16,1,0")

    def test_enter_in_a_field_only_sets_its_value(self) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QColor
        from PyQt6.QtTest import QTest
        from PyQt6.QtWidgets import QPushButton

        from pyathina.arrow_map import ArrowMapDialog

        dialog = ArrowMapDialog(
            "image", [("a", "phase (deg)")], [], ArrowMapSettings(angle_item_id="a", colour_mode="single")
        )
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        self.app.processEvents()
        self.assertEqual([b for b in dialog.findChildren(QPushButton) if b.isDefault()], [])
        emitted = []
        dialog.changed.connect(emitted.append)
        with patch("pyathina.ui_features.QColorDialog.getColor", return_value=QColor()) as picker:
            dialog.spin_threshold.setFocus()
            line = dialog.spin_threshold.lineEdit()
            line.selectAll()
            QTest.keyClicks(line, "0.7")
            QTest.keyClick(line, Qt.Key.Key_Return)
            self.app.processEvents()
        picker.assert_not_called()
        self.assertTrue(dialog.isVisible())
        self.assertAlmostEqual(emitted[-1].threshold, 0.7)

    def test_settings_round_trip(self) -> None:
        settings = ArrowMapSettings(angle_item_id="a", period=180, block=8, colour_mode="single")
        self.assertEqual(ArrowMapSettings.from_dict(settings.to_dict()), settings)
        odd = ArrowMapSettings.from_dict({"period": 90, "block": 0, "length_mode": "x", "scale": "no"})
        self.assertEqual((odd.period, odd.block, odd.length_mode, odd.scale), (360, 1, "uniformity", 0.9))


class ArrowMapWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        rows, columns = np.indices((32, 40))
        phase = np.where(columns < 20, 60.0, -30.0) + 0.0 * rows  # two domains
        self.phase_values = phase
        amplitude = np.where(columns < 20, 2.0, 1.0)
        axes = dict(x_range=(0.0, 0.39), y_range=(0.0, 0.31), axis_units={"x": "µm", "y": "µm"})

        def stack(values, name, units):
            result = ImageStack(values[np.newaxis].astype(np.float32), name=name).with_linear_axis_ranges(**axes)
            result.data_array.attrs["units"] = units
            return result

        self.phase_id = self.window.add_stack_to_experiment(stack(phase, "w33_xmld_phase", "deg"))
        self.amplitude_id = self.window.add_stack_to_experiment(stack(amplitude, "w33_xmld_amplitude", ""))
        self.window.display_experiment_item(self.amplitude_id)
        self.display = self.window.stack_display_windows[self.amplitude_id]
        self.window._set_active_window(self.amplitude_id, self.display)
        self.messages = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(
                QMessageBox, kind,
                side_effect=lambda *args, kind=kind, **_kw: self.messages.append((kind, *args[1:3])),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_angles_in_milliradians(self) -> None:
        # They were read as degrees, or as radians where they are small.
        for angles in (self.phase_values, 1e-3 * self.phase_values):
            for unit in ("mrad", "milliradians", "deg"):
                size = 1.0 if unit == "deg" else 1000.0 * np.pi / 180.0
                stack = ImageStack(angles[np.newaxis] * size, name="map")
                stack.data_array.attrs["units"] = unit
                item = self.window.experiment.get(self.window.add_stack_to_experiment(stack))
                blocks = self.window._arrow_map_field(self.display, ArrowMapSettings(angle_item_id=item.item_id, period=360, block=4))
                np.testing.assert_allclose(blocks.angle[0, [0, -1]], angles[0, [0, -1]], atol=1e-9)
                self.assertEqual(self.window._arrow_map_unit_note(item, self.display), "")

    def open(self):
        self.window.processing.btn_arrow_map.click()
        self.app.processEvents()
        return self.window._arrow_map_dialog_for(self.display)

    # ------------------------------------------------------ the color wheel
    def square_pixels(self) -> None:
        """As the user's windows: pixels square on the screen, so that a
        direction in the data is the same on the screen."""
        self.display.resize(800, 640)
        self.display.show()
        self.window.run_command("square_image")
        self.app.processEvents()
        self.assertTrue(self.display.viewer.plot.vb.state["aspectLocked"])

    def disagreement(self, settings: ArrowMapSettings) -> float:
        """The worst angle between an arrow, as the view shows it, and the
        direction where the window's color wheel shows its value."""
        from PyQt6.QtCore import QPointF

        from pyathina.color_wheel import direction_values

        blocks = self.window._arrow_map_field(self.display, settings)
        arrows = self.window._arrow_map_arrows(self.display, settings, blocks)
        rotation, mirrored = self.display.viewer.drawing_layer.color_wheel_turn()
        shown = np.isfinite(blocks.angle) & np.isfinite(blocks.uniformity)
        if settings.hide:
            shown &= blocks.uniformity >= settings.threshold
        rows, columns = np.nonzero(shown)
        view = self.display.viewer.plot.vb
        worst = 0.0
        for k in range(arrows.count):
            start = view.mapViewToScene(QPointF(arrows.x[k], arrows.y[k]))
            end = view.mapViewToScene(QPointF(arrows.x[k] + 1e-4 * arrows.ux[k], arrows.y[k] + 1e-4 * arrows.uy[k]))
            seen = math.degrees(math.atan2(-(end.y() - start.y()), end.x() - start.x()))
            on_wheel = direction_values(np.array([seen]), -90.0, 90.0, rotation, mirrored)[0]
            value = blocks.angle[rows[k], columns[k]]
            worst = max(worst, abs(((on_wheel - value + 90.0) % 180.0) - 90.0))
        self.assertGreater(arrows.count, 0)
        return worst

    def add_mirrored_wheel(self, fov_rotation: float = -13.0) -> None:
        """A wheel of lab angles on the camera's image, as athina 1.25 to
        1.33 saved it: a value φ lies along FoVRot − φ."""
        self.display.viewer.drawing_layer.add_record({
            "kind": "colorwheel", "pin": "window", "points": [[0.97, 0.035]], "anchor": [1.0, 0.0],
            "first": -90.0, "last": 90.0, "frame": "camera", "fov_rotation": fov_rotation,
        })

    def test_new_arrows_take_the_directions_of_the_color_wheel(self) -> None:
        self.square_pixels()
        for add, directions in (
            (lambda: self.display.viewer.drawing_layer.add_color_wheel(-90.0, 90.0, rotation=20.0), (True, 20.0)),
            (self.add_mirrored_wheel, (False, -13.0)),
        ):
            with self.subTest(directions=directions):
                add()
                dialog = self.open()
                settings = dialog.settings()
                self.assertEqual((settings.anticlockwise, settings.offset), directions)
                self.assertEqual(dialog.chk_anticlockwise.isChecked(), directions[0])
                self.assertEqual(dialog.status_link, "")
                self.assertLess(self.disagreement(settings), 1e-6)
                self.window._remove_arrow_map(self.display)
                self.window._close_arrow_map_dialog(self.window._display_key_for_window(self.display))

    def test_the_anticlockwise_box_is_ticked_and_turns_the_sense(self) -> None:
        # The user's words (2026-12-12): "leave anticlockwise and set it as
        # default".
        dialog = self.open()
        self.assertEqual(dialog.chk_anticlockwise.text(), "Anticlockwise")
        self.assertTrue(dialog.chk_anticlockwise.isChecked())
        self.assertTrue(dialog.settings().anticlockwise)
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        before = self.window._arrow_map_arrows(self.display, dialog.settings(), blocks)
        dialog.chk_anticlockwise.setChecked(False)
        self.assertFalse(dialog.settings().anticlockwise)
        self.assertFalse(self.display.arrow_map_settings["anticlockwise"])  # drawn so
        after = self.window._arrow_map_arrows(self.display, dialog.settings(), blocks)
        np.testing.assert_allclose(after.ux, before.ux)
        np.testing.assert_allclose(after.uy, -before.uy)
        # Settings saved earlier show in the box.
        dialog.set_settings(replace(dialog.settings(), anticlockwise=True))
        self.assertTrue(dialog.chk_anticlockwise.isChecked())

    def test_a_wheel_not_turned_keeps_the_usual_directions(self) -> None:
        self.display.viewer.drawing_layer.add_color_wheel(-90.0, 90.0)
        dialog = self.open()
        settings = dialog.settings()
        self.assertEqual((settings.anticlockwise, settings.offset), (True, 0.0))
        self.square_pixels()
        self.assertLess(self.disagreement(settings), 1e-6)

    def test_the_status_says_when_the_arrows_do_not_follow_the_wheel(self) -> None:
        # The user's figure: arrows drawn, then a wheel of lab angles.
        dialog = self.open()
        self.assertEqual(dialog.status_link, "")
        self.add_mirrored_wheel()
        self.app.processEvents()
        self.assertIn(
            "⚠ The arrows do not lie as the color wheel shows.", dialog.lbl_status.toolTip()
        )
        self.assertEqual(dialog.status_link, "Match the wheel")
        self.square_pixels()
        self.assertGreater(self.disagreement(dialog.settings()), 40.0)  # 60° and −30° mirrored and turned
        dialog.lbl_status.linkActivated.emit("match-wheel")  # the link
        self.app.processEvents()
        settings = dialog.settings()
        self.assertEqual((settings.anticlockwise, settings.offset), (False, -13.0))
        self.assertEqual(dialog.status_link, "")
        self.assertNotIn("color wheel", dialog.lbl_status.toolTip())
        self.assertLess(self.disagreement(settings), 1e-6)
        self.assertEqual(self.display.arrow_map_settings["offset"], -13.0)  # drawn so

    def test_the_weight_gone_note_stays_text_and_keeps_the_link(self) -> None:
        dialog = self.open()
        other = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 32, 40)), name="weights"))
        settings = dialog.settings()
        settings.weight_item_id = other
        dialog.set_settings(settings)
        dialog.changed.emit(dialog.settings())
        # The wheel's note, with its link (the label holds HTML).
        self.display.viewer.drawing_layer.add_color_wheel(-90.0, 90.0, rotation=-13.0)
        self.app.processEvents()
        self.assertEqual(dialog.status_link, "Match the wheel")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([other])
        status = dialog.lbl_status.toolTip()
        self.assertTrue(status.startswith("The weight map is gone: no weight.\n"), status)
        self.assertNotIn("<", status)
        self.assertIn("The arrows do not lie as the color wheel shows.", status)
        self.assertEqual(dialog.status_link, "Match the wheel")

    def test_an_error_stays_when_the_drawing_changes(self) -> None:
        dialog = self.open()
        small = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 8), dtype=np.float32), name="small_phase")
        )
        self.window._apply_arrow_map(self.display, replace(dialog.settings(), angle_item_id=small))
        self.assertIn("does not have the window's pixels", dialog.lbl_status.toolTip())
        # Something drawn (here a wheel) does not bring back an arrow count.
        self.display.viewer.drawing_layer.add_color_wheel(-90.0, 90.0, rotation=-13.0)
        self.app.processEvents()
        self.assertIn("does not have the window's pixels", dialog.lbl_status.toolTip())
        self.assertEqual(dialog.status_link, "")

    def test_the_wheel_is_read_without_copying_the_drawing(self) -> None:
        layer = self.display.viewer.drawing_layer
        self.assertIsNone(self.window._window_wheel_directions(self.display))
        layer.add_color_wheel(-90.0, 90.0)
        layer.add_color_wheel(-90.0, 90.0, rotation=20.0)  # the last counts
        with patch.object(type(layer), "records", side_effect=AssertionError("copied")):
            self.assertEqual(self.window._window_wheel_directions(self.display), (True, 20.0))

    def test_the_magnetism_button_opens_the_dialog_of_the_front_window(self) -> None:
        dialog = self.open()
        self.assertIsNotNone(dialog)
        settings = dialog.settings()
        self.assertEqual(settings.angle_item_id, self.phase_id)  # the phase, not the amplitude shown
        self.assertEqual(settings.weight_item_id, self.amplitude_id)
        self.assertEqual(settings.period, 180)  # an XMLD phase: axes
        self.assertEqual(settings.block, 4)  # 32 px / 24 → the nearest preset
        # 8 × 10 blocks of one angle each: every one an arrow.
        self.assertEqual(self.display.arrow_count, 80)
        self.assertIn("80 arrows", dialog.lbl_status.text())
        # Pressing again brings the same dialog back.
        self.assertIs(self.open(), dialog)
        # The arrows do not count in the view's range: View All shows the
        # image (x −0.005 … 0.395 µm), not the arrows' margin.
        view = self.display.viewer.plot.vb
        view.autoRange(padding=0)
        (x_low, x_high), (y_low, y_high) = view.viewRange()
        self.assertGreaterEqual(x_low, -0.0051)
        self.assertLessEqual(x_high, 0.3951)
        # 8 px: 4 × 5 blocks; the middle column (x 16…23 px) straddles the
        # wall: 60° (amplitude 2) and −30° (amplitude 1) are perpendicular
        # axes, opposite once doubled, so its uniformity is (2 − 1)/3 and
        # it is hidden below 0.5.
        dialog.spin_block.setValue(8)
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        np.testing.assert_allclose(blocks.uniformity[:, 2], 1.0 / 3.0, atol=1e-6)
        np.testing.assert_allclose(blocks.angle[:, 2], 60.0, atol=1e-4)
        self.assertEqual(self.display.arrow_count, 4 * 4)
        self.assertIn("4 blocks hidden", dialog.lbl_status.text())
        # 16 px: 2 × 2 blocks, the last 8 px at the right left out; the
        # right blocks hold 4 columns at 60° (weight 2) and 12 at −30°
        # (weight 1): 8·e^(i120°) + 12·e^(−i60°) = 4·e^(−i60°) → −30°, 4/20.
        dialog.spin_block.setValue(16)
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        self.assertEqual((blocks.rows, blocks.columns, blocks.left_out), (2, 2, (8, 0)))
        np.testing.assert_allclose(blocks.angle[:, 0], 60.0, atol=1e-4)
        np.testing.assert_allclose(blocks.angle[:, 1], -30.0, atol=1e-4)
        np.testing.assert_allclose(blocks.uniformity[:, 1], 0.2, atol=1e-6)
        self.assertIn("Off the grid: right 8 px.", dialog.lbl_status.text())

    def test_a_renamed_xmld_phase_finds_its_amplitude_by_the_fit(self) -> None:
        self.window.rename_experiment_item(self.phase_id, "domains")
        self.window.rename_experiment_item(self.amplitude_id, "strength")
        # A map of the same size, named like an amplitude, from no fit.
        self.window.add_stack_to_experiment(ImageStack(np.ones((1, 32, 40)), name="w33_xmld_amplitude"))
        for item_id, quantity in ((self.phase_id, "XMLD phase"), (self.amplitude_id, "XMLD amplitude")):
            item = self.window.experiment.get(item_id)
            self.window._record_image_operation(
                item.stack, item, "xmld_map_fit", fit_id="fit-7", output_quantity=quantity
            )
        settings = self.open().settings()
        self.assertEqual(settings.angle_item_id, self.phase_id)
        self.assertEqual(settings.period, 180)
        self.assertEqual(settings.weight_item_id, self.amplitude_id)

    def test_grid_offset_centre_and_show_grid(self) -> None:
        dialog = self.open()
        dialog.spin_block.setValue(16)
        # From the corner, the blocks at x 16…31 px straddle the wall at 20.
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        self.assertAlmostEqual(float(blocks.uniformity[0, 1]), 0.2, places=6)
        # Centre: 8 px left over, 4 at each side: the blocks (x 4…19 and
        # 20…35 px) lie in one domain each.
        dialog.btn_grid_centre.click()
        self.assertEqual((dialog.spin_grid_x.value(), dialog.spin_grid_y.value()), (4, 0))
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        self.assertEqual(blocks.offset, (4, 0))
        np.testing.assert_allclose(blocks.uniformity, 1.0, atol=1e-6)
        np.testing.assert_allclose(blocks.angle[:, 0], 60.0, atol=1e-4)
        np.testing.assert_allclose(blocks.angle[:, 1], -30.0, atol=1e-4)
        self.assertEqual(self.display.arrow_count, 4)
        self.assertIn("Off the grid: left 4, right 4 px.", dialog.lbl_status.text())
        # The offsets Centre set stay editable.
        self.assertTrue(dialog.spin_grid_x.isEnabled() and dialog.spin_grid_y.isEnabled())
        dialog.spin_grid_x.setValue(6)
        self.assertEqual(self.window._arrow_map_field(self.display, dialog.settings()).offset, (6, 0))
        self.assertIn("Off the grid: left 6, right 2 px.", dialog.lbl_status.text())
        # A smaller block keeps the offset under a block; Centre again
        # centres for it (8 px blocks leave nothing over).
        dialog.spin_block.setValue(8)
        self.assertEqual(dialog.spin_grid_x.value(), 6)
        dialog.btn_grid_centre.click()
        self.assertEqual((dialog.spin_grid_x.value(), dialog.spin_grid_y.value()), (0, 0))
        dialog.spin_grid_x.setValue(6)
        dialog.spin_block.setValue(4)
        self.assertEqual(dialog.spin_grid_x.value(), 3)
        # Show grid: the block borders, columns + 1 and rows + 1 lines, the
        # first half a pixel before the grid's first pixel.
        dialog.chk_show_grid.setChecked(True)
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        self.assertEqual((blocks.columns, blocks.rows), (9, 8))
        self.assertEqual(self.display.arrow_map_item.grid_lines(), 10 + 9)
        x = self.display.stack.x_coords
        self.assertAlmostEqual(float(blocks.x_edges[0]), float(x[3] - 0.5 * (x[1] - x[0])))
        # Saved datasets: block centres on the shifted grid, offset recorded.
        count = len(self.window.experiment.items())
        dialog.btn_save.click()
        saved = self.window.experiment.items()[count]
        np.testing.assert_allclose(saved.stack.x_coords, 0.01 * (3 + np.arange(9) * 4 + 1.5), atol=1e-9)
        self.assertEqual(saved.stack.data_array.attrs["pyathina_arrow_map"]["grid_offset_px"], [3, 0])
        # Saved graphs keep the grid.
        state = self.window._image_window_state(self.display)
        self.assertEqual(state["arrow_map"]["grid_x"], 3)
        self.assertTrue(state["arrow_map"]["show_grid"])
        dialog.btn_remove.click()
        self.assertEqual(self.display.arrow_map_item.grid_lines(), 0)
        self.window._restore_image_window_state(self.display, state)
        self.assertEqual(self.display.arrow_map_item.grid_lines(), 19)
        # Settings saved before the grid existed start at the corner.
        old = ArrowMapSettings.from_dict({"angle_item_id": self.phase_id, "block": 8})
        self.assertEqual((old.grid_x, old.grid_y, old.grid_centred, old.show_grid), (0, 0, False, False))
        # Kept centred by 1.24.0: drawn centred, then plain offsets.
        centred = dict(state["arrow_map"], block=16, grid_x=0, grid_y=0, grid_centred=True)
        self.window._restore_image_window_state(self.display, dict(state, arrow_map=centred))
        self.assertEqual(self.display.arrow_map_settings["grid_centred"], False)
        self.assertEqual((self.display.arrow_map_settings["grid_x"], self.display.arrow_map_settings["grid_y"]), (4, 0))
        self.assertEqual((dialog.spin_grid_x.value(), dialog.spin_grid_y.value()), (4, 0))

    def test_grid_offsets_count_from_the_corner_shown_on_axes_from_high_to_low(self) -> None:
        # 43 columns and 32 rows, both stored from high to low: the first
        # pixel stored is at the bottom right of the window.
        stack = ImageStack(np.full((1, 32, 43), 30.0), name="turned")
        stack.data_array.attrs["units"] = "deg"
        stack.data_array.coords["x"] = np.arange(43.0)[::-1]
        stack.data_array.coords["y"] = np.arange(32.0)[::-1]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialogs[self.window._display_key_for_window(display)]
        dialog.spin_block.setValue(10)
        dialog.spin_grid_x.setValue(2)
        dialog.spin_grid_y.setValue(0)

        def edges() -> tuple:
            # x rises to the right and y downwards: (left, right, top, bottom)
            blocks = self.window._arrow_map_field(display, dialog.settings())
            x, y = blocks.x_edges, blocks.y_edges
            return float(x.min()), float(x.max()), float(y.min()), float(y.max())

        # The image goes from -0.5 to 42.5 and to 31.5.
        self.assertEqual(edges(), (1.5, 41.5, -0.5, 29.5))
        self.assertIn("Off the grid: left 2, right 1, bottom 2 px.", dialog.lbl_status.text())
        # The settings keep the offset from the first pixel stored (x = 42,
        # y = 31), as arrow maps saved before did: they draw as they did.
        kept = dict(display.arrow_map_settings)
        self.assertEqual((kept["grid_x"], kept["grid_y"]), (1, 2))
        old = dict(kept, grid_x=3, grid_y=0)
        self.window._apply_arrow_map(display, ArrowMapSettings.from_dict(old))
        self.assertEqual(edges(), (-0.5, 39.5, 1.5, 31.5))
        self.assertEqual((dialog.spin_grid_x.value(), dialog.spin_grid_y.value()), (0, 2))
        self.assertIn("Off the grid: right 3, top 2 px.", dialog.lbl_status.text())
        # Centre: 1 and 2 of the 3 columns left over, 1 and 1 of the 2 rows.
        dialog.btn_grid_centre.click()
        self.assertEqual(edges(), (1.5, 41.5, 0.5, 30.5))
        self.assertEqual((dialog.spin_grid_x.value(), dialog.spin_grid_y.value()), (2, 1))

    def test_of_4d_data_each_chunk_goes_with_its_own(self) -> None:
        # The arrows, their weights and the polar plot took the chunk that the
        # other dataset last showed, and said nothing.
        from pyathina.chunks import combine_stacks

        def four_d(name, values, units):
            parts = [ImageStack(np.full((1, 32, 32), value), name=name) for value in values]
            for part in parts:
                part.data_array.attrs["units"] = units
            item_id = self.window.add_stack_to_experiment(combine_stacks(parts, name=name))
            self.window.display_experiment_item(item_id)
            return item_id, self.window.stack_display_windows[item_id]

        angle_id, angles = four_d("Fe_angle", (10.0, 40.0, 70.0), "deg")
        size_id, sizes = four_d("Fe_size", (1.0, 2.0, 3.0), "")
        settings = ArrowMapSettings(angle_item_id=angle_id, weight_item_id=size_id, block=8)
        for chunk, window, angle, weight in ((2, sizes, 70.0, 3.0), (1, angles, 40.0, 2.0)):
            window._request_chunk(chunk)
            blocks = self.window._arrow_map_field(window, settings)
            np.testing.assert_allclose(blocks.angle, angle)
            np.testing.assert_allclose(blocks.weight, weight)
            self.assertEqual(self.window._arrow_map_layers_note(window, settings), "")
        # Of other data, or as many chunks as another: the one shown, by name.
        other_id, others = four_d("Co", (0.0, 0.0), "")
        np.testing.assert_allclose(self.window._arrow_map_field(others, settings).angle, 40.0)
        self.assertIn("chunk 1/2 is used", self.window._arrow_map_layers_note(others, settings))

        def choose(dialog):
            dialog.cmb_angle.setCurrentIndex(dialog.cmb_angle.findData(angle_id))
            dialog.cmb_radius.setCurrentIndex(dialog.cmb_radius.findData(size_id))
            return True

        with patch("pyathina.app_xmcd.run_dialog", choose):
            self.window.make_domain_polar_plot()  # (the angle map shows chunk 1, the other one chunk 2)
        profile = self.window.domain_polar_windows[-1].profile
        self.assertEqual(float(np.nanmax(profile.base_radius)), 2.0)

    def _picture(self) -> np.ndarray:
        """The plot of the image window as painted now (RGB), once the
        contrast that follows the view (30 ms after it changes) has been
        set: on a busy machine it changed between two pictures."""
        self.assertTrue(self._wait_until(
            lambda: not self.display._contrast_update_timer.isActive()
        ))
        self.app.processEvents()
        image = self.display.viewer.grab().toImage()
        image = image.convertToFormat(image.Format.Format_RGB32)
        bits = image.constBits()
        bits.setsize(image.sizeInBytes())
        rows = np.frombuffer(bits, np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
        return rows[..., :3].astype(np.int64).copy()

    def test_a_zoomed_in_view_shows_the_arrows_of_now(self) -> None:
        # Qt kept the arrows as pixels; with only part of them in view it
        # showed the old picture after a change, shifted: Show grid made the
        # arrows move and turn, and drew no grid.
        from PyQt6.QtWidgets import QGraphicsItem

        dialog = self.open()
        dialog.spin_block.setValue(4)
        view = self.display.viewer.plot.vb
        view.setRange(xRange=(0.1, 0.2), yRange=(0.1, 0.2), padding=0)
        self._picture()  # painted, and kept
        item = self.display.arrow_map_item
        for change in (
            lambda: dialog.chk_show_grid.setChecked(True),
            lambda: dialog.spin_grid_x.setValue(2),
            lambda: view.translateBy(x=0.013, y=-0.007),
            lambda: view.translateBy(x=-0.031, y=0.022),
        ):
            change()
            kept = self._picture()
            item.setCacheMode(QGraphicsItem.CacheMode.NoCache)
            item.update()
            fresh = self._picture()
            item.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
            item.update()
            self._picture()
            self.assertLess(float(np.abs(kept - fresh).mean()), 0.5)
        self.assertGreater(item.grid_lines(), 0)

    def test_arrows_of_a_reversed_image_stand_in_a_mirror(self) -> None:
        # Made before or after the image was reversed, they lie on it alike.
        dialog = self.open()

        def shafts() -> list[tuple[float, float]]:
            return [
                (path.elementAt(at).x, path.elementAt(at).y)
                for _colour, path, _heads, _more in self.display.arrow_map_item._chunks for at in range(path.elementCount())
            ]

        before = shafts()
        self.assertTrue(before)
        look = self.display.viewer.look
        look.set_range("top", None, None, True)
        look.set_range("left", None, None, True)
        self.assertEqual(shafts(), before)
        block = dialog.spin_block.value()
        dialog.spin_block.setValue(block + 2)
        self.assertNotEqual(shafts(), before)
        dialog.spin_block.setValue(block)
        self.assertEqual(shafts(), before)

    def test_rows_keep_their_height_whatever_the_status(self) -> None:
        # Qt counted too little height for the wrapping status in its padded
        # box and squeezed the rows above (on the Mac: spin boxes 11 px of
        # 21, flat buttons). The status has fixed room now.
        from PyQt6.QtWidgets import QFormLayout

        dialog = self.open()
        form = dialog.layout().itemAt(0).layout()
        height = dialog.lbl_status.height()
        dialog.set_status(
            "11002 arrows · 4874 blocks hidden (uniformity < 0.50 or few pixels).\n"
            "Off the grid: left 1, right 1, top 1, bottom 1 px.\n"
            "No units: read as radians (values within ±2π). " * 2
        )
        dialog.resize(dialog.minimumSizeHint())
        self.app.processEvents()
        self.assertEqual(dialog.lbl_status.height(), height)  # the window does not grow
        for row in range(form.rowCount()):
            field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
            self.assertGreaterEqual(field.geometry().height(), field.minimumSize().height(), row)
        self.assertIn("read as radians", dialog.lbl_status.toolTip())  # the full text

    def test_presets_keyboard_offsets_and_colour(self) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QColor
        from PyQt6.QtTest import QTest

        dialog = self.open()
        # A preset button sets the block and draws again.
        next(b for b in dialog.block_buttons.buttons() if b.text() == "8").click()
        self.assertEqual(dialog.spin_block.value(), 8)
        self.assertEqual(self.display.arrow_count, 4 * 4)  # the straddling column hidden
        self.assertEqual([b.text() for b in dialog.block_buttons.buttons() if b.isChecked()], ["8"])
        # An offset typed and entered averages the moved grid.
        line = dialog.spin_grid_x.lineEdit()
        dialog.spin_grid_x.setFocus()
        line.selectAll()
        QTest.keyClicks(line, "4")
        QTest.keyClick(line, Qt.Key.Key_Return)
        self.app.processEvents()
        self.assertEqual(self.display.arrow_map_settings["grid_x"], 4)
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        self.assertEqual(blocks.offset, (4, 0))
        np.testing.assert_allclose(blocks.uniformity, 1.0, atol=1e-6)  # 4…11, …, 20…27: one domain each
        # One colour: the chip shows the colour chosen, and so do the arrows.
        index = dialog.cmb_colour.findData("single")
        dialog.cmb_colour.setCurrentIndex(index)
        before = dialog.btn_colour.icon().pixmap(dialog.btn_colour.iconSize()).toImage().pixelColor(13, 7)
        with patch("pyathina.ui_features.QColorDialog.getColor", return_value=QColor("#ff8000")):
            dialog.btn_colour.click()
        after = dialog.btn_colour.icon().pixmap(dialog.btn_colour.iconSize()).toImage().pixelColor(13, 7)
        self.assertNotEqual(before.name(), after.name())
        self.assertEqual(after.name(), "#ff8000")
        self.assertEqual(self.display.arrow_map_settings["colour"], "#ff8000")
        # By angle: no colour to choose.
        dialog.cmb_colour.setCurrentIndex(dialog.cmb_colour.findData("angle"))
        self.assertFalse(dialog.btn_colour.isEnabled())

    def test_rows_fill_the_dialog(self) -> None:
        # On the Mac a form keeps rows at their size hint, and a check box at
        # the end of a row was cut there ("Show gric", "Anticlockwis").
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QFormLayout

        dialog = self.open()
        form = dialog.layout().itemAt(0).layout()
        self.assertEqual(form.fieldGrowthPolicy(), QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for check in (dialog.chk_show_grid, dialog.chk_anticlockwise):
            row = check.parentWidget()
            self.assertLessEqual(check.geometry().right(), row.width())
            edge = row.mapTo(dialog, QPoint(row.width(), 0)).x()
            self.assertAlmostEqual(edge, dialog.contentsRect().right() - dialog.layout().contentsMargins().right(), delta=2)

    def test_save_export_copy_and_remove(self) -> None:
        dialog = self.open()
        dialog.spin_block.setValue(8)
        count = len(self.window.experiment.items())
        dialog.btn_save.click()
        saved = self.window.experiment.items()[count:]
        self.assertEqual([item.name for item in saved], ["w33_xmld_phase_block8_angle", "w33_xmld_phase_block8_uniformity"])
        angle = np.asarray(saved[0].stack.data[0])
        self.assertEqual(angle.shape, (4, 5))
        np.testing.assert_allclose(angle[:, :2], 60.0, atol=1e-4)
        np.testing.assert_allclose(angle[:, 3:], -30.0, atol=1e-4)
        np.testing.assert_allclose(saved[0].stack.x_coords, 0.01 * (np.arange(5) * 8 + 3.5), atol=1e-9)
        self.assertEqual(saved[0].stack.data_array.attrs["units"], "deg")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arrows.csv"
            with patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), "")):
                dialog.btn_csv.click()
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1 + 20)
        layer = self.display.viewer.drawing_layer
        before = len(layer.records())
        dialog.btn_copy.click()
        self.assertEqual(len(layer.records()), before + 16)  # the arrows shown
        self.assertEqual(self.display.arrow_count, 0)  # now drawing objects
        self.assertIsNone(self.display.arrow_map_settings)
        layer.undo()
        self.assertEqual(len(layer.records()), before)
        dialog.spin_block.setValue(4)  # draws again
        self.assertEqual(self.display.arrow_count, 80)
        dialog.btn_remove.click()
        self.assertEqual(self.display.arrow_count, 0)
        self.assertIsNone(self.display.arrow_map_settings)

    def test_undo_after_a_number_typed_just_before_the_copy(self) -> None:
        # On the Mac the button does not take the focus: Undo took back the
        # typing, never the copy.
        layer = self.display.viewer.drawing_layer
        dialog = self.open()
        dialog.btn_copy.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        dialog.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(dialog))
        self.app.processEvents()
        dialog.spin_block.setFocus()
        self.assertIs(QApplication.focusWidget(), dialog.spin_block)
        dialog.spin_block.selectAll()
        QTest.keyClicks(dialog.spin_block, "8")
        QTest.mouseClick(dialog.btn_copy, Qt.MouseButton.LeftButton)
        self.assertGreater(len(layer.records()), 0)
        with patch.object(self.window, "_front_window", return_value=dialog):
            self.window.edit_undo()
        self.assertEqual(len(layer.records()), 0)
        self.assertEqual(dialog.spin_block.value(), 8)

    def test_undo_takes_the_copied_arrows_back(self) -> None:
        # Edit > Undo and ⌘Z did it only with the drawing tools open: they
        # did nothing, or took back a zoom made before.
        def entries(front, focus=None):
            with patch.multiple(
                self.window, _front_window=lambda: front, _focused_widget=lambda: focus
            ):
                self.window.edit_menu.aboutToShow.emit()
                shown = tuple(
                    action.text() if action.isEnabled() else "-"
                    for action in (self.window.action_undo, self.window.action_redo)
                )
                self.window.edit_menu.aboutToHide.emit()
            return shown

        def edit(entry, front, focus=None):
            with patch.multiple(
                self.window, _front_window=lambda: front, _focused_widget=lambda: focus
            ):
                entry.trigger()

        def key(modifiers=Qt.KeyboardModifier.ControlModifier):
            with (
                patch.object(QApplication, "activeWindow", return_value=self.display),
                patch.object(QApplication, "focusWidget", return_value=self.display),
            ):
                QTest.keyClick(self.display, Qt.Key.Key_Z, modifiers)

        shift = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        layer, marquee = self.display.viewer.drawing_layer, self.display.viewer.marquee

        def zoom():
            marquee.push_history()
            marquee.view_box.setRange(xRange=(0.1, 0.2), yRange=(0.1, 0.2), padding=0)

        layer.add_record({"kind": "rectangle", "pin": "window", "points": [[0.4, 0.4], [0.6, 0.6]]})
        dialog = self.open()
        dialog.spin_block.setValue(8)
        zoom()
        dialog.btn_copy.click()
        self.assertEqual(len(layer.records()), 17)
        # The dialog in front, its number box with the keyboard or not.
        self.assertEqual(entries(dialog), ("Undo Drawing", "-"))
        self.assertEqual(entries(dialog, dialog.spin_block), ("Undo Drawing", "-"))
        edit(self.window.action_undo, dialog)
        self.assertEqual(len(layer.records()), 1)  # the rectangle stays
        self.assertEqual(entries(dialog), ("-", "Redo Drawing"))
        edit(self.window.action_redo, dialog)
        self.assertEqual(len(layer.records()), 17)
        # The image in front: the copy, then the zoom before it; what was
        # drawn before is the drawing tools' to undo.
        self.assertEqual(entries(self.display), ("Undo Drawing", "-"))
        key()
        self.assertEqual(len(layer.records()), 1)
        self.assertEqual(entries(self.display), ("Undo View Change", "Redo Drawing"))
        key(shift)
        self.assertEqual(len(layer.records()), 17)
        zoom()  # to another view: this is the last step now
        self.assertEqual(entries(self.display), ("Undo View Change", "-"))
        key()
        self.assertEqual(len(layer.records()), 17)
        key()
        self.assertEqual(len(layer.records()), 1)
        self.assertTrue(marquee.has_history())
        key()
        self.assertFalse(marquee.has_history())
        key()
        self.assertEqual(len(layer.records()), 1)
        self.assertFalse(layer.is_active())  # no tools opened
        # Something drawn since: ⌘Z does not reach it, nor the copy under it.
        dialog.spin_block.setValue(16)
        dialog.btn_copy.click()
        copied = len(layer.records())
        self.assertGreater(copied, 1)
        layer.add_record({"kind": "rectangle", "pin": "window", "points": [[0.1, 0.1], [0.2, 0.2]]})
        self.assertEqual(entries(self.display), ("-", "-"))
        key()
        self.assertEqual(len(layer.records()), copied + 1)

    def test_saved_graphs_keep_it_and_changed_data_redraw(self) -> None:
        dialog = self.open()
        state = self.window._image_window_state(self.display)
        self.assertEqual(state["arrow_map"]["angle_item_id"], self.phase_id)
        dialog.btn_remove.click()
        self.window._restore_image_window_state(self.display, state)
        self.assertEqual(self.display.arrow_count, 80)
        # New angles in the phase map (processing): the arrows follow.
        item = self.window.experiment.get(self.phase_id)
        item.stack.data[0, :16] = np.nan  # the top half: no angles
        self.window._on_datasets_changed([self.phase_id])
        self.assertEqual(self.display.arrow_count, 40)

    def test_renamed_deleted_and_console_changed_datasets(self) -> None:
        dialog = self.open()
        self.window.rename_experiment_item(self.phase_id, "domains_phase")
        self.assertEqual(dialog.cmb_angles.currentText(), "domains_phase (deg)")
        self.window.rename_experiment_item(self.amplitude_id, "strength")
        self.assertEqual(dialog.windowTitle(), "Arrow map — strength")
        self.assertEqual(dialog.cmb_angles.currentData(), self.phase_id)
        # The console changes the phase map in place: the arrows follow.
        item = self.window.experiment.get(self.phase_id)
        item.stack.data[0, :, :20] = np.nan  # the left domain: no angles
        self.window._refresh_views_of_item(item)
        self.assertEqual(self.display.arrow_count, 40)
        # The weight map goes: the arrows take no weight.
        other = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 32, 40)), name="weights"))
        settings = dialog.settings()
        settings.weight_item_id = other
        dialog.set_settings(settings)
        dialog.changed.emit(dialog.settings())
        self.assertEqual(self.display.arrow_map_settings["weight_item_id"], other)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([other])
        self.assertEqual(self.display.arrow_map_settings["weight_item_id"], "")
        self.assertEqual(dialog.cmb_weight.currentData(), "")
        self.assertIn("weight map is gone", dialog.lbl_status.text())
        self.assertEqual(self.display.arrow_count, 40)
        # The angle map goes: so do the arrows.
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([self.phase_id])
        self.assertEqual(self.display.arrow_count, 0)
        self.assertIsNone(self.display.arrow_map_settings)
        self.assertIn("angle map is gone", dialog.lbl_status.text())

    def test_angles_without_units_and_reopening(self) -> None:
        values = np.where(np.indices((32, 40))[1] < 20, 0.3, -1.2)  # radians, no units
        item_id = self.window.add_stack_to_experiment(ImageStack(values[np.newaxis], name="spin_angle"))
        dialog = self.open()
        settings = dialog.settings()
        settings.angle_item_id = item_id
        settings.weight_item_id = ""
        settings.period = 360
        dialog.set_settings(settings)
        dialog.changed.emit(dialog.settings())
        self.assertEqual(dialog.cmb_angles.currentText(), "spin_angle")
        self.assertIn("read as radians", dialog.lbl_status.text())
        blocks = self.window._arrow_map_field(self.display, dialog.settings())
        self.assertAlmostEqual(float(blocks.angle[0, 0]), np.degrees(0.3), places=4)
        self.assertAlmostEqual(float(blocks.angle[0, -1]), np.degrees(-1.2), places=4)
        # Removed and closed: the button draws them again.
        dialog.btn_remove.click()
        dialog.close()
        self.assertIs(self.open(), dialog)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(self.display.arrow_count, 80)
        # Its window closes: so does the dialog.
        self.display.close()
        self.app.processEvents()
        self.assertIsNone(self.window._arrow_map_dialogs.get(self.amplitude_id))

    def test_dialog_of_a_second_window_that_takes_the_first_ones_place(self) -> None:
        first_dialog = self.open()
        second = self.window.display_experiment_item(self.amplitude_id)
        self.assertIsNot(second, self.display)

        def open_on_second():
            self.window._set_active_window(self.amplitude_id, second)
            self.window._active_stack_display_window = second
            self.window.open_arrow_map_dialog()
            self.app.processEvents()
            return self.window._arrow_map_dialog_for(second)

        dialog = open_on_second()
        self.assertIsNot(dialog, first_dialog)
        # The first window closes: its dialog goes, the second's stays its.
        self.display.close()
        self.app.processEvents()
        self.assertTrue(sip.isdeleted(first_dialog) or not first_dialog.isVisible())
        self.assertIs(self.window._arrow_map_dialog_for(second), dialog)
        self.assertTrue(dialog.isVisible())
        # It follows a rename, and Analysis > Magnetism > Domains > Arrow Map… raises it.
        self.window.rename_experiment_item(self.phase_id, "phase_renamed")
        self.app.processEvents()
        offered = [dialog.cmb_angles.itemText(i) for i in range(dialog.cmb_angles.count())]
        self.assertIn("phase_renamed (deg)", offered)
        self.assertNotIn("w33_xmld_phase (deg)", offered)
        self.assertIs(open_on_second(), dialog)
        self.assertEqual(list(self.window._arrow_map_dialogs.values()), [dialog])
        # It closes with its window.
        second.close()
        self.app.processEvents()
        self.assertEqual(self.window._arrow_map_dialogs, {})
        self.assertTrue(sip.isdeleted(dialog) or not dialog.isVisible())

    def test_arrows_of_a_stack_follow_its_layer(self) -> None:
        values = np.stack([np.full((32, 40), 10.0), np.full((32, 40), 70.0)]).astype(np.float32)
        stack = ImageStack(values, name="angles").with_linear_axis_ranges(
            x_range=(0.0, 0.39), y_range=(0.0, 0.31), axis_units={"x": "µm", "y": "µm"}
        )
        stack.data_array.attrs["units"] = "deg"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.processing.btn_arrow_map.click()
        dialog = self.window._arrow_map_dialog_for(display)
        settings = dialog.settings()
        self.assertEqual(settings.angle_item_id, item_id)
        self.assertEqual(settings.period, 360)
        field = self.window._arrow_map_field(display, settings)
        self.assertAlmostEqual(float(field.angle[0, 0]), 10.0, places=4)
        display.set_frame(1)
        self.app.processEvents()
        field = self.window._arrow_map_field(display, settings)
        self.assertAlmostEqual(float(field.angle[0, 0]), 70.0, places=4)
        self.assertEqual(display.arrow_count, field.rows * field.columns)

    def test_maps_with_another_number_of_layers_are_said(self) -> None:
        def added(name: str, layers: int, units: str = "") -> str:
            values = np.ones((layers, 32, 40), dtype=np.float32) * 10.0 * np.arange(1, layers + 1)[:, None, None]
            stack = ImageStack(values, name=name).with_linear_axis_ranges(
                x_range=(0.0, 0.39), y_range=(0.0, 0.31), axis_units={"x": "µm", "y": "µm"}
            )
            stack.data_array.attrs["units"] = units
            return self.window.add_stack_to_experiment(stack)

        image, angle, weight, single = added("Co", 3), added("Co_dir", 3, "deg"), added("Co_size", 3), added("Co_one", 1, "deg")
        self.window.display_experiment_item(image)
        self.display = self.window.stack_display_windows[image]
        self.window._set_active_window(image, self.display)
        dialog = self.open()

        def said(angle_id: str, weight_id: str = "") -> str:
            settings = replace(dialog.settings(), angle_item_id=angle_id, weight_item_id=weight_id)
            self.window._apply_arrow_map(self.display, settings)
            return dialog.lbl_status.toolTip()

        self.assertNotIn("layer", said(angle, weight))
        with patch.object(QInputDialog, "getText", return_value=("2-2", True)):
            self.window.remove_active_images()
        self.app.processEvents()
        self.assertEqual(self.display.stack.n_images, 2)
        self.assertIn("The angle map has 3 layers, this image 2: its layer 0 is used.", dialog.lbl_status.toolTip())
        self.assertIn("The weight map has 3 layers, this image 2: its layer 0 is used.", said(single, weight))
        self.assertNotIn("layer", said(single))

    def test_small_blocks_of_a_large_image_are_drawn(self) -> None:
        # 600 × 600 px in 2 px blocks: 90 000 arrows (40 000 were the most
        # drawn before, so 4 px blocks of a 1024 px image drew nothing).
        rows, columns = np.indices((600, 600))
        values = np.where(columns < 300, 30.0, -60.0) + 0.0 * rows
        stack = ImageStack(values[np.newaxis].astype(np.float32), name="big_angle")
        stack.data_array.attrs["units"] = "deg"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.processing.btn_arrow_map.click()
        dialog = self.window._arrow_map_dialog_for(display)
        dialog.spin_block.setValue(2)
        self.assertEqual(display.arrow_count, 300 * 300)
        self.assertIn("90000 arrows", dialog.lbl_status.text())
        # 1 px blocks: 360 000, more than are drawn; the status says so.
        dialog.spin_block.setValue(1)
        self.assertEqual(display.arrow_count, 0)
        self.assertIn("too many to draw", dialog.lbl_status.text())

    def test_maps_stored_from_high_to_low_y_lie_on_the_image(self) -> None:
        # 90° and weight 5 in the window's first eight rows, else 0° and 1;
        # both maps hold their rows the other way round.
        low_y = np.indices((32, 40))[0] < 8
        ids = []
        for name, values in (("angle", np.where(low_y, 90.0, 0.0)), ("weight", np.where(low_y, 5.0, 1.0))):
            turned = ImageStack(values[None, ::-1], name=name).with_linear_axis_ranges(
                x_range=(0.0, 0.39), y_range=(0.31, 0.0)
            )
            turned.data_array.attrs["units"] = "deg" if name == "angle" else ""
            ids.append(self.window.add_stack_to_experiment(turned))
        settings = ArrowMapSettings(angle_item_id=ids[0], weight_item_id=ids[1], block=8)
        blocks = self.window._arrow_map_field(self.display, settings)
        self.assertAlmostEqual(float(blocks.y[0]), 0.035)
        np.testing.assert_allclose(np.abs(blocks.angle[:, 0]), [90.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(blocks.weight[:, 0], [5.0, 1.0, 1.0, 1.0])

    def test_any_real_image_of_the_window_size_is_offered(self) -> None:
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 5, 6)), name="other"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.processing.btn_arrow_map.click()
        dialog = self.window._arrow_map_dialog_for(display)
        self.assertEqual(dialog.settings().angle_item_id, item_id)  # takes itself
        self.assertIn("read as degrees", dialog.lbl_status.text())
        self.assertEqual(display.arrow_count, 1)  # one 4 px block

    def test_a_complex_image_alone_has_no_angle_map(self) -> None:
        values = np.exp(1j * np.ones((1, 6, 7)))
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="wave"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.processing.btn_arrow_map.click()
        self.assertIsNone(self.window._arrow_map_dialog_for(display))
        self.assertEqual(self.messages[-1][0], "information")
        self.assertIn("No real image of 7 × 6 pixels", self.messages[-1][2])


if __name__ == "__main__":
    unittest.main()
