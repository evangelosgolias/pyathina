from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.fft_filter import SHAPE_CHOICES, FFTFilterWindow
from pyathina.models import ImageStack


class FFTFilterValueTests(unittest.TestCase):
    """What the FFT filter shows and gives for an image with a pixel
    without a value and with y coordinates that run downward."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def _stack(y) -> ImageStack:
        import xarray as xr

        rows, columns = np.mgrid[0:64, 0:80]
        rng = np.random.default_rng(1)
        image = np.cos(2 * np.pi * (5 * columns / 80 + 3 * rows / 64)) + 0.3 * rng.normal(size=(64, 80))
        image[10, 12] = np.nan
        return ImageStack.from_xarray(
            xr.DataArray(
                image[None],
                dims=("z", "y", "x"),
                coords={"z": [0.0], "y": np.asarray(y, dtype=np.float64), "x": np.arange(80) * 0.2},
            ),
            name="wave",
        )

    def test_the_transform_is_shown_as_the_image_and_gaps_stay_gaps(self) -> None:
        for y in (np.arange(64) * 0.2, (63 - np.arange(64)) * 0.2):
            with self.subTest(descending=bool(y[0] > y[-1])):
                editor = FFTFilterWindow("source", self._stack(y))
                self.addCleanup(editor.close)
                # The frequencies run as the axis does, so the transform is
                # not mirrored against the image (it was, for y downward).
                self.assertEqual(
                    bool(editor._frequency_y[0] > editor._frequency_y[-1]), bool(y[0] > y[-1])
                )
                magnitude = np.abs(editor._spectrum)
                magnitude[32, 40] = 0.0
                row, column = np.unravel_index(np.argmax(magnitude), magnitude.shape)
                kx, ky = editor._frequency_x[column], editor._frequency_y[row]
                self.assertAlmostEqual(ky / kx, (3 / 64 / (y[1] - y[0])) / (5 / 16))
                # Removing the wave's peak: the pixel without a value has
                # none afterwards either (it came back as a number).
                editor._add_shape({"type": "circle", "center": (float(kx), float(ky)), "radius": 0.05})
                filtered = editor.apply_filtering()
                self.assertTrue(np.isnan(filtered[10, 12]))
                self.assertEqual(int(np.isnan(filtered).sum()), 1)
                self.assertLess(float(np.nanstd(filtered)), 0.5)

    def test_the_transform_of_small_values_can_be_seen(self) -> None:
        # The logarithm of 1 + |F| of a current in A is |F| itself: all but
        # the centre was black.
        noise = np.random.default_rng(0).normal(0.0, 5.0, (128, 128))
        image = 1000.0 + 20.0 * np.sin(2 * np.pi * np.arange(128) / 8) + noise
        shades = []
        for unit in (1.0, 1e-12):
            editor = FFTFilterWindow("source", ImageStack((image * unit)[None]))
            self.addCleanup(editor.close)
            shown = editor.fft_item.image
            low, high = editor.fft_item.levels
            shades.append([float((value - low) / (high - low)) for value in (shown[64, 80], np.median(shown))])
        np.testing.assert_allclose(shades[1], shades[0], atol=0.05)
        self.assertGreater(shades[1][0], 0.5)

    def test_of_angles_the_directions_are_filtered(self) -> None:
        # The numbers 179 and -179 gave a direction of about 0.
        rng = np.random.default_rng(5)
        noisy = 180.0 + 11.0 * rng.normal(size=(1, 48, 64))
        for period, units, wrapped in (
            (360.0, "°", (noisy + 180.0) % 360.0 - 180.0),
            (360.0, "°", (noisy + 180.0) % 360.0),  # 0 … 360, around 0
            (2 * np.pi, "rad", np.radians((noisy + 180.0) % 360.0 - 180.0)),
        ):
            with self.subTest(units=units, low=float(wrapped.min())):
                image = wrapped.copy()
                image[0, 3, 4] = np.nan
                stack = ImageStack(image, name="angles")
                stack.data_array.attrs["units"] = units
                editor = FFTFilterWindow("source", stack)
                self.addCleanup(editor.close)
                editor.cmb_effect.setCurrentIndex(editor.cmb_effect.findData("allow"))
                editor._add_shape({"type": "circle", "center": (0.0, 0.0), "radius": 0.06})
                filtered = editor.apply_filtering()
                self.assertTrue(np.isnan(filtered[3, 4]))
                self.assertEqual(int(np.isnan(filtered).sum()), 1)
                middle = 0.0 if wrapped.min() >= 0 and units == "°" else period / 2
                off = (filtered - middle + period / 2) % period - period / 2
                self.assertLess(float(np.nanmax(np.abs(off))), 10.0 / 360.0 * period)
                self.assertEqual(bool(np.nanmin(filtered) < 0), bool(np.nanmin(image) < 0))
                saved = []
                editor.save_requested.connect(lambda *given: saved.append(given[2]))
                editor.save_image()
                self.assertEqual(saved[0]["mean"], "circular")
                self.assertAlmostEqual(saved[0]["angle_period"], period)
        # All frequencies: the map as it is.
        editor.clear_mask()
        editor.cmb_effect.setCurrentIndex(editor.cmb_effect.findData("remove"))
        np.testing.assert_allclose(editor.apply_filtering(), image[0], atol=1e-9)
        self.assertNotIn("no direction", editor.status.text())
        editor._add_shape({"type": "circle", "center": (0.0, 0.0), "radius": 0.06})
        editor.apply_filtering()
        self.assertIn("no direction", editor.status.text())

    def test_a_phase_that_does_not_wrap_is_filtered_as_amounts(self) -> None:
        # Its background can be taken off, with numbers that stay as they are.
        rows, columns = np.mgrid[0:40, 0:50]
        wave = 0.2 * np.cos(2 * np.pi * 8 * columns / 50)
        stack = ImageStack((0.4 * np.sin(2 * np.pi * rows / 40) + wave)[None], name="thin")
        stack.data_array.attrs["units"] = "rad"
        editor = FFTFilterWindow("source", stack)
        self.addCleanup(editor.close)
        editor._add_shape({"type": "circle", "center": (0.0, 0.0), "radius": 0.06})
        np.testing.assert_allclose(editor.apply_filtering(), wave, atol=1e-12)
        self.assertNotIn("no direction", editor.status.text())

    def test_what_is_filtered_says_whether_it_wraps(self) -> None:
        # A wrapped phase in another layer, or an infinite pixel, changed the
        # filtered image of a phase that does not wrap.
        thin = np.tile([0.0, 0.0, 0.0, 1.5], (16, 4))
        wrapped = np.tile([-3.1, 3.1], (16, 8))
        broken = thin.copy()
        broken[3, 2] = np.inf
        for layers, layer, mean in (
            ([thin], 0, 0.375), ([thin, thin], 1, 0.375), ([thin, wrapped], 0, 0.375), ([wrapped, thin], 1, 0.375),
            ([thin, wrapped], 1, np.pi), ([broken], 0, broken[np.isfinite(broken)].mean()),
        ):
            stack = ImageStack(np.stack(layers), name="phase")
            stack.data_array.attrs["units"] = "rad"
            editor = FFTFilterWindow("source", stack, initial_layer=layer)
            self.addCleanup(editor.close)
            editor.cmb_effect.setCurrentIndex(editor.cmb_effect.findData("allow"))
            editor._add_shape({"type": "circle", "center": (0.0, 0.0), "radius": 0.01})
            filtered = editor.apply_filtering()
            np.testing.assert_allclose(np.abs(filtered[np.isfinite(filtered)]), mean, atol=1e-12)
            self.assertEqual(int(np.isnan(filtered).sum()), int(layers[layer] is broken))

    def test_a_layer_of_an_unwrapped_phase_is_filtered_as_numbers(self) -> None:
        # Its layers go on beyond one turn together; one alone lies within it
        # and was taken for directions: its mean of 43.9° came out as 352.5°.
        sample = np.zeros((32, 32))
        sample[9:24, 9:24] = 1.0
        layers = np.arange(100.0, 600.0, 100.0)[:, None, None] * sample
        for units, scale in (("deg", 1.0), ("rad", np.pi / 180.0)):
            stack = ImageStack(scale * layers, name="phase")
            stack.data_array.attrs["units"] = units
            for layer, values in enumerate(scale * layers):
                with self.subTest(units=units, layer=layer):
                    editor = FFTFilterWindow("source", stack, initial_layer=layer)
                    self.addCleanup(editor.close)
                    editor.cmb_effect.setCurrentIndex(editor.cmb_effect.findData("allow"))
                    editor._add_shape({"type": "circle", "center": (0.0, 0.0), "radius": 0.01})
                    np.testing.assert_allclose(editor.apply_filtering(), values.mean(), atol=1e-9)

    def test_a_mask_is_drawn_again_when_the_axis_has_another_unit(self) -> None:
        # 0.125 per nm became 0.125 per µm, another frequency, without a word.
        def stack(step, unit, scale=1.0):
            made = ImageStack(scale * np.cos(2 * np.pi * np.arange(32) / 8) * np.ones((1, 32, 1)), name="wave")
            x = ("x", step * np.arange(32), {"units": unit})
            return ImageStack.from_xarray(made.data_array.assign_coords(x=x), name="wave")

        for step, unit, kept in (
            (1.0, "nm", True), (1.0, "µm", False), (1.0, "eV", False), (0.5, "nm", False), (0.0, "nm", False),
        ):
            with self.subTest(step=step, unit=unit):
                present = [stack(1.0, "nm")]
                editor = FFTFilterWindow("source", present[0], stack_provider=lambda: present[0])
                self.addCleanup(editor.close)
                saved = []
                editor.save_requested.connect(lambda *given: saved.append(given))
                editor._add_shape({"type": "circle", "center": (0.125, 0.0), "radius": 0.01})
                editor.apply_filtering()
                present[0] = stack(step, unit, 2.0)
                editor.save_image()
                self.assertEqual(len(saved), int(kept))
                self.assertEqual(len(editor._shapes), int(kept))
                if not kept:
                    self.assertIn("Draw the mask again", editor.status.text())

    def test_frequency_labels_say_per_pixel_only_for_pixel_axes(self) -> None:
        # x: steps of 0.2 without a unit (Igor's SetScale with ""), per x
        # unit; y: 0, 1, 2 ... without a unit, per pixel.
        stack = self._stack(np.arange(64.0))
        for axis in ("x", "y"):
            stack.data_array.coords[axis].attrs["units"] = ""
        editor = FFTFilterWindow("source", stack)
        self.addCleanup(editor.close)
        self.assertEqual(editor._frequency_label("x"), "kx (1/(x unit))")
        self.assertEqual(editor._frequency_label("y"), "ky (cycles/pixel)")
        self.assertAlmostEqual(float(editor._frequency_x.min()), -0.5 / 0.2)

    def test_the_status_line_says_when_the_image_is_not_filtered(self) -> None:
        # "Filtering preview applied. …" stayed over the image as it was.
        stack = ImageStack(np.random.default_rng(2).normal(100.0, 10.0, (3, 32, 32)), name="three")
        editor = FFTFilterWindow("source", stack)
        self.addCleanup(editor.close)

        def filtered() -> None:
            editor._finish_shape({"type": "rectangle", "bounds": [2.0, 2.0, 6.0, 6.0]})
            editor.apply_filtering()
            self.assertIn("applied", editor.status.text())

        filtered()
        editor.spin_layer.setValue(1)
        np.testing.assert_allclose(editor.image_item.image, stack.data[1])
        self.assertEqual(editor.status.text(), "This layer is shown unfiltered. Draw the mask again.")
        for change in (editor.clear_mask, editor.undo_shape, lambda: editor.cmb_effect.setCurrentIndex(1)):
            filtered()
            change()
            np.testing.assert_allclose(editor.image_item.image, stack.data[1])
            self.assertNotIn("applied", editor.status.text())


class FFTShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        y, x = np.indices((32, 40))
        image = np.cos(2.0 * np.pi * 5.0 * x / 40.0)[None, :, :]
        self.editor = FFTFilterWindow(
            "source",
            ImageStack(image, name="shapes"),
        )
        self.editor.resize(1000, 600)
        self.editor.show()
        QTest.qWait(30)
        self.addCleanup(self.editor.close)

    def _select(self, tool: str) -> None:
        index = self.editor.cmb_tool.findData(tool)
        self.assertGreaterEqual(index, 0, tool)
        self.editor.cmb_tool.setCurrentIndex(index)

    def _send(self, kind, frequency_xy, buttons=Qt.MouseButton.LeftButton):
        editor = self.editor
        scene = editor.fft_plot.vb.mapViewToScene(QPointF(*frequency_xy))
        local = QPointF(editor.graphics.mapFromScene(scene))
        button = (
            Qt.MouseButton.NoButton
            if kind == QEvent.Type.MouseMove
            else Qt.MouseButton.LeftButton
        )
        event = QMouseEvent(
            kind,
            local,
            local,
            button,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        )
        return editor.eventFilter(editor.graphics.viewport(), event)

    def _step(self) -> float:
        return float(abs(self.editor._frequency_x[1] - self.editor._frequency_x[0]))

    def test_shape_list(self) -> None:
        self.assertEqual(
            [value for _label, value in SHAPE_CHOICES],
            ["navigate", "circle", "ellipse", "rectangle", "freehand"],
        )
        self._select("freehand")
        self.assertIn("click again to stop", self.editor.status.text())

    def test_dragging_a_rectangle_adds_an_editable_rectangle(self) -> None:
        self._select("rectangle")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (6 * step, 5 * step), Qt.MouseButton.LeftButton)
        self._send(QEvent.Type.MouseButtonRelease, (8 * step, 6 * step), Qt.MouseButton.NoButton)

        self.assertEqual(len(self.editor._shapes), 1)
        shape = self.editor._shapes[0]
        self.assertEqual(shape["type"], "rectangle")
        np.testing.assert_allclose(
            shape["bounds"],
            [2 * step, 2 * step, 8 * step, 6 * step],
            atol=0.5 * step,
        )
        item = self.editor._shape_items[0]
        self.assertFalse(any(handle.typ == "r" for handle in item.getHandles()))
        rebuilt = self.editor._shape_from_item(item)
        np.testing.assert_allclose(rebuilt["bounds"], shape["bounds"], atol=1e-9)

    def test_freehand_click_starts_second_click_closes_the_area(self) -> None:
        self.editor.cmb_effect.setCurrentIndex(
            self.editor.cmb_effect.findData("allow")
        )
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseButtonRelease, (2 * step, 2 * step), Qt.MouseButton.NoButton)
        self.assertTrue(self.editor._drawing)
        self._send(QEvent.Type.MouseMove, (10 * step, 2 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseMove, (10 * step, 8 * step), Qt.MouseButton.NoButton)
        # The preview already shows the closing edge back to the start.
        preview_x, preview_y = self.editor.drawing_curve.getData()
        self.assertAlmostEqual(float(preview_x[-1]), float(preview_x[0]))
        self.assertAlmostEqual(float(preview_y[-1]), float(preview_y[0]))
        self.assertEqual(len(self.editor._shapes), 0)

        self._send(QEvent.Type.MouseButtonPress, (2 * step, 8 * step))

        self.assertFalse(self.editor._drawing)
        self.assertEqual(len(self.editor._shapes), 1)
        shape = self.editor._shapes[0]
        self.assertEqual(shape["type"], "freehand")
        self.assertEqual(len(shape["points"]), 4)
        # The enclosed area (not just the traced line) is selected.
        self.editor._rebuild_mask()
        fx, fy = self.editor._frequency_x, self.editor._frequency_y
        col = int(np.argmin(np.abs(fx - 6 * step)))
        row = int(np.argmin(np.abs(fy - 5 * step)))
        self.assertTrue(self.editor._allowed_mask[row, col])

    def test_freehand_quick_second_click_still_closes(self) -> None:
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (9 * step, 3 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseButtonDblClick, (5 * step, 9 * step))
        self.assertFalse(self.editor._drawing)
        self.assertEqual(len(self.editor._shapes), 1)

    def test_changing_mask_mode_keeps_shapes_and_inverts_mask(self) -> None:
        step = self._step()
        cx = float(self.editor._frequency_x[len(self.editor._frequency_x) // 2 + 8])
        self.editor._finish_shape(
            {"type": "rectangle", "bounds": [cx - step, -step, cx + step, step]}
        )
        self.editor.cmb_effect.setCurrentIndex(
            self.editor.cmb_effect.findData("remove")
        )
        removed = self.editor._allowed_mask.copy()
        self.editor.cmb_effect.setCurrentIndex(
            self.editor.cmb_effect.findData("allow")
        )
        self.assertEqual(len(self.editor._shapes), 1)
        self.assertEqual(len(self.editor._shape_items), 1)
        np.testing.assert_array_equal(self.editor._allowed_mask, ~removed)
        self.editor.btn_clear.click()
        self.assertEqual(self.editor._shapes, [])

    def test_new_drawing_does_not_show_the_previous_outline(self) -> None:
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (9 * step, 2 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseMove, (9 * step, 8 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 8 * step))
        self.editor.btn_clear.click()

        self._send(QEvent.Type.MouseButtonPress, (-5 * step, -5 * step))

        x_data, y_data = self.editor.drawing_curve.getData()
        self.assertEqual(len(x_data), 1)
        self.assertAlmostEqual(float(x_data[0]), -5 * step, delta=0.5 * step)
        self.assertAlmostEqual(float(y_data[0]), -5 * step, delta=0.5 * step)

    def test_an_outline_begun_on_one_layer_is_not_closed_on_another(self) -> None:
        # The first click on the new spectrum closed it, and removed a signal.
        self.editor._show_stack(ImageStack(np.repeat(self.editor.stack.data, 2, axis=0), name="shapes"))
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (8 * step, 4 * step), Qt.MouseButton.NoButton)
        self._send(QEvent.Type.MouseMove, (8 * step, 9 * step), Qt.MouseButton.NoButton)
        self.editor.spin_layer.setValue(1)
        self.assertFalse(self.editor._drawing)
        self.assertEqual(self.editor.status.text(), "This layer is shown unfiltered. Draw the mask again.")
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 9 * step))
        self.assertEqual(self.editor._shapes, [])  # it begins one
        self.assertEqual(len(self.editor._drawing_points), 1)

    def test_escape_cancels_a_freehand_shape(self) -> None:
        self._select("freehand")
        step = self._step()
        self._send(QEvent.Type.MouseButtonPress, (2 * step, 2 * step))
        self._send(QEvent.Type.MouseMove, (8 * step, 4 * step), Qt.MouseButton.NoButton)
        QTest.keyClick(self.editor, Qt.Key.Key_Escape)
        self.assertFalse(self.editor._drawing)
        self.assertEqual(self.editor._shapes, [])

    def test_ellipse_and_rectangle_masks(self) -> None:
        editor = self.editor
        step = self._step()
        editor.cmb_effect.setCurrentIndex(editor.cmb_effect.findData("allow"))
        fx, fy = editor._frequency_x, editor._frequency_y
        cx = float(fx[len(fx) // 2 + 8])
        editor._shapes = [
            {"type": "ellipse", "bounds": [cx - 3 * step, -1.5 * step, cx + 3 * step, 1.5 * step]},
        ]
        editor._rebuild_mask()
        row = int(np.argmin(np.abs(fy)))
        inside = int(np.argmin(np.abs(fx - (cx + 2 * step))))
        outside = int(np.argmin(np.abs(fx - (cx + 4 * step))))
        self.assertTrue(editor._allowed_mask[row, inside])
        self.assertFalse(editor._allowed_mask[row, outside])

        editor._shapes = [
            {"type": "rectangle", "bounds": [cx - 0.5 * step, -0.5 * step, cx + 0.5 * step, 0.5 * step]},
        ]
        editor._rebuild_mask()
        self.assertEqual(int(editor._allowed_mask.sum()), 2)  # the peak and its mirror


if __name__ == "__main__":
    unittest.main()
