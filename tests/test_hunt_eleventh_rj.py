"""The review of FC, FH and FI (eleventh hunt, round 2): what these fixes had
changed that was right before, and where they fell short."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from unittest.mock import patch

import numpy as np

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase
from tests.test_xmld_angle import _FitWindow

# The axes of four domains, by quarter of the image.
AXES = np.array([[20.0, 70.0], [110.0, 160.0]])


class _Domains(_FitWindow):
    """Four domains of 8 x 8 px on an image that lies as the lab."""

    def fitted(self, constraints: str):
        light = np.arange(-90.0, 91.0, 15.0)
        axes = np.kron(AXES, np.ones((8, 8)))
        # The fit flips the image back: the domains lie as in AXES then.
        data = 10.0 + 2.0 * np.cos(2.0 * np.deg2rad(light[:, None, None] - axes[::-1]))
        stack = ImageStack(data, name="domains").with_linear_axis_ranges(z_range=(-90.0, 90.0), axis_units={"z": "deg"})
        stack.data_array.attrs["FoVRot"] = 0.0
        k2 = self.fit(
            self.window.add_stack_to_experiment(stack), lambda dialog: dialog.edit_constraints.setPlainText(constraints)
        )
        return k2, self.item(k2.name.rsplit("_xmld", 1)[0] + "_xmld_amplitude")


class NewWheelTests(_Domains):
    """A new color wheel on a map whose constraints keep K2 in a half turn that
    is neither -90 to 90 nor 0 to 180: it had no color for some domains."""

    def test_the_wheel_has_the_colors_of_the_domains(self) -> None:
        for constraints, first in (
            ("K1 >= 0\nK2 >= -pi/4\nK2 <= 3*pi/4", -45.0),
            ("K1 >= 0\nK2 >= pi/2\nK2 <= 3*pi/2", 90.0),
            ("K1 >= 0\nK2 >= -pi\nK2 <= 0", -180.0),
        ):
            k2, _amplitude = self.fitted(constraints)
            layer = self.show(k2.item_id).viewer.drawing_layer
            self.window.stack_display_windows[k2.item_id].viewer.hist.setLevels(first, first + 180.0)
            asked = []
            layer._ask_range = lambda _parent, *start: asked.append(start[:3]) or start[:3]
            layer.add_color_wheel()
            self.assertEqual(asked, [(first, first + 180.0, 0.0)], constraints)
            picture = layer.wheel_image(layer.records()[-1])
            half = picture.width() / 2.0
            for axis, value in zip(AXES.flat, k2.stack.data[0, ::8, ::8].flat):
                for end in np.deg2rad([axis, axis + 180.0]):
                    x, y = half + 0.6 * half * np.cos(end), half - 0.6 * half * np.sin(end)
                    self.assertAlmostEqual(
                        picture.pixelColor(int(x), int(y)).red(), 255.0 * (value - first) / 180.0, delta=4, msg=f"{constraints} {axis}"
                    )


class ArrowWeightTests(_Domains):
    """Arrows weighted by the amplitudes of a fit: with K1 of both signs, K2
    is 90 degrees off where K1 is negative, and those pixels counted by the
    size of K1 once that of a fit with K1 <= 0 did."""

    def arrows(self, k2, amplitude):
        """The angles of the arrows, a block for each domain."""
        display = self.show(k2.item_id)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        dialog.spin_block.setValue(8)
        settings = dialog.settings()
        self.assertEqual(settings.weight_item_id, amplitude.item_id)
        return self.window._arrow_map_field(display, settings).angle

    def test_pixels_of_a_negative_amplitude_beside_positive_ones_are_left_out(self) -> None:
        k2, amplitude = self.fitted("K2 >= 0\nK2 <= pi/2")
        np.testing.assert_allclose(k2.stack.data[0, ::8, ::8], [[20.0, 70.0], [20.0, 70.0]], atol=1e-5)
        np.testing.assert_allclose(amplitude.stack.data[0, ::8, ::8], [[2.0, 2.0], [-2.0, -2.0]], atol=1e-6)
        np.testing.assert_allclose(self.arrows(k2, amplitude), [[20.0, 70.0], [np.nan, np.nan]], atol=1e-4)

    def test_weak_pixels_taken_out_of_the_amplitude_stay_out(self) -> None:
        # What is below the noise counts nothing once the noise is taken off.
        k2, amplitude = self.fitted("K1 >= 0\nK2 > -pi/2\nK2 <= pi/2")
        amplitude.stack.data[0, :8, :8] = 0.3
        amplitude.stack.data[0] -= 0.5
        np.testing.assert_allclose(self.arrows(k2, amplitude), [[np.nan, 70.0], [-70.0, -20.0]], atol=1e-4)


class RosesOfSeveralDatasetsTests(MainWindowTestCase):
    """One rose per selected dataset, of maps that count axes from -90 to 90
    and from 0 to 180: with the levels at the window's own period, two axes of
    the other map had the color of one end."""

    CLEAR_SETTINGS = ("angle_histogram",)

    def shown(self, name: str, values):
        stack = ImageStack(np.repeat(np.array(values), 6).reshape(1, len(values), 6), name=name)
        stack.data_array.attrs["units"] = "deg"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        return self.window.stack_display_windows[item_id]

    def roses(self, display, other):
        """The colors (gray) of the roses of both datasets, the window on the
        first."""
        self.window._set_active_window(display.item_id, display)
        self.window.show_angle_histogram()
        rose = self.window.angle_histogram_window
        rose.set_target(display)
        rose.refresh()
        ids = [display.item_id, other.item_id]
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids):
            rose.show_dataset_series()
        series = rose.series_windows[-1]
        self.addCleanup(series.close)
        return [np.asarray(colors)[:, 0].astype(int) for colors in series._colors]

    def test_an_axis_has_the_color_of_the_window_s_image(self) -> None:
        axes = np.array([-57.5, -12.5, 32.5, 77.5])
        for low, wheel in ((-90.0, False), (0.0, False), (-90.0, True), (0.0, True)):
            own, others = ((axes, axes % 180.0) if low else (axes % 180.0, axes))
            display, other = self.shown("one", own), self.shown("two", others)
            display.viewer.hist.gradient.loadPreset("grey")
            display.viewer.hist.setLevels(low, low + 180.0)
            if wheel:
                display.viewer.drawing_layer.add_color_wheel(low, low + 180.0)
            expected = 255.0 * (own - low) / 180.0
            for colors in self.roses(display, other):
                np.testing.assert_allclose(colors[(axes % 360.0 // 5.0).astype(int)], expected, atol=2.0, err_msg=f"{low}, {wheel}")

    def test_an_angle_the_image_does_not_have_keeps_its_own_color(self) -> None:
        # Domains at 2.5 and 22.5 degrees on the window's image; 62.5 is none of them.
        display, other = self.shown("one", (2.5, 22.5)), self.shown("two", (-72.5, 62.5))
        display.viewer.hist.gradient.loadPreset("grey")
        display.viewer.hist.setLevels(-90.0, 90.0)
        colors = self.roses(display, other)[1]
        np.testing.assert_allclose(
            colors[[int(angle % 360.0 // 5.0) for angle in (-72.5, 62.5, 2.5)]], 255.0 * np.array([17.5, 152.5, 92.5]) / 180.0, atol=2.0
        )


class _Console(MainWindowTestCase):
    """The console window, typed into; an image of 3 layers, 6 rows and 8
    columns: 100 * layer + 10 * row + column."""

    VALUES = np.arange(3.0)[:, None, None] * 100 + np.arange(6.0)[:, None] * 10 + np.arange(8.0)

    def shown(self, name: str, values=None):
        """The image, and its window (the active one)."""
        stack = ImageStack(np.array(self.VALUES if values is None else values), name=name)
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.app.processEvents()
        return self.window.experiment.get(item_id), self.window.stack_display_windows[item_id]

    def console(self, line: str, mode: str = "igor") -> None:
        console = self.window._console_window()
        if console.console.mode != mode:
            console.set_mode(mode)
        console.input.setText(line)
        console.execute_current()
        self.app.processEvents()

    @staticmethod
    def write(display, text: str) -> None:
        display.viewer.drawing_layer.add_record({"kind": "text", "pin": "image", "points": [[1.0, 2.0]], "text": text})

    @staticmethod
    def texts(display) -> list[str]:
        return [record["text"] for record in display.viewer.drawing_layer.records()]


class RestoreOfAnotherImageTests(_Console):
    """w = other in Python takes the metadata of the other image, its drawing
    too: Restore from backup then took that for what was drawn on this image,
    and what the backup had was lost with it."""

    def test_the_drawing_of_the_backup_comes_back(self) -> None:
        for lines in (["w = other"], ["w = other - w"], ["w = w.mean() * other"], ["w = other", "w = other"]):
            for text in ("", "of the other image"):
                _other, beside = self.shown("other", self.VALUES * 2 + 1)
                if text:
                    self.write(beside, text)
                item, display = self.shown("w")
                self.write(display, "domain A")
                self.window.backup_experiment_item(item.item_id)
                for line in lines:
                    self.console(line, "python")
                self.window.restore_experiment_backup(item.item_id)
                np.testing.assert_array_equal(item.stack.data, self.VALUES)
                self.assertEqual(self.texts(display), ["domain A"], f"{lines}, {text!r}")
                for shown in (display, beside):
                    shown.close()
                self.window._remove_items_now([_other, item])

    def test_what_was_drawn_since_stays_where_the_drawing_did(self) -> None:
        self.shown("other")
        item, display = self.shown("w")
        self.window.backup_experiment_item(item.item_id)
        self.write(display, "since")
        for line, mode in (("w = w - other", "python"), ("w = other - w", "igor"), ("w[0] = 5", "python")):
            self.console(line, mode)
        self.window.restore_experiment_backup(item.item_id)
        np.testing.assert_array_equal(item.stack.data, self.VALUES)
        self.assertEqual(self.texts(display), ["since"])


class SavedGraphLayerTests(_Console):
    """A saved graph finds its layer by its z value since FI1. An unchanged
    field loop there and back reads the same backwards, and was taken for a
    stack turned over; so was an axis that only a new scaling turned round."""

    LOOP = (-40.0, -20.0, 0.0, 20.0, 40.0, 40.0, 20.0, 0.0, -20.0, -40.0)

    def stack(self, z, t=None):
        """The image, each layer with its number in its pixels (and 100 for
        each chunk), its window at layer 7, saved as the graph G."""
        values = np.arange(float(len(z)))[:, None, None] * np.ones((4, 5))
        if t is not None:
            values = values + 100.0 * np.arange(float(len(t)))[:, None, None, None]
        stack = ImageStack(values, name="loop")
        for axis, places in (("z", z), ("t", t)):
            if places is not None:
                stack.data_array = stack.data_array.assign_coords({axis: np.array(places, dtype=float)})
                stack.data_array.coords[axis].attrs["units"] = "mT"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        return self.window.experiment.get(item_id), self.window.stack_display_windows[item_id]

    def save(self, display) -> None:
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="G"):
            self.window.save_graph(display)
        self.window._set_active_window(display.item_id, display)

    def shown_again(self, display) -> float:
        """The number in the pixels of the image that G shows now."""
        display.close()
        with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="keep"):
            again = self.window.recreate_saved_graph("G")
        self.app.processEvents()
        shown = float(again.viewer.current_image[0, 0])
        again.close()
        return shown

    def remove(self, layers: str) -> None:
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=(layers, True)):
            self.window.remove_active_images()

    def test_an_unchanged_stack_shows_the_same_image(self) -> None:
        for z in (self.LOOP, (5.0,) * 10):
            _item, display = self.stack(z)
            display.set_frame(7)
            self.save(display)
            self.assertEqual(self.shown_again(display), 7.0)

    def test_an_axis_turned_round_by_scaling_moves_no_image(self) -> None:
        _item, display = self.stack(700.0 + np.arange(10.0))
        display.set_frame(7)
        self.save(display)
        self.console('SetScale/I z, 709, 700, "mT", loop')
        self.assertEqual(self.shown_again(display), 7.0)

    def test_the_branch_of_a_loop_after_images_were_removed(self) -> None:
        # 0 mT is layer 2 on the way up and layer 7 on the way down.
        for removed, image, gone in (("0-1", 7.0, False), ("0-2", 7.0, False), ("3-5", 7.0, False), ("7-7", 2.0, True)):
            _item, display = self.stack(self.LOOP)
            display.set_frame(7)
            self.save(display)
            self.window._set_active_window(display.item_id, display)
            self.remove(removed)
            self.assertEqual(self.shown_again(display), image, removed)
            self.assertEqual("no longer in" in self.window.statusBar().currentMessage(), gone, removed)

    def test_the_chunk_of_a_loop_after_chunks_were_removed(self) -> None:
        item, display = self.stack((1.0, 2.0), t=(0.0, 50.0, 0.0, -50.0, 0.0))
        self.window.set_item_chunk(item.item_id, 2)
        self.save(display)
        self.window._set_active_window(display.item_id, display)
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0", True)):
            self.window.remove_active_chunks()
        self.assertEqual(item.full_stack.n_chunks, 4)
        self.assertEqual(self.shown_again(display), 200.0)


if __name__ == "__main__":
    unittest.main()
