"""Complex datasets in athina's windows: the Show as box and its views, the
colour image and its key, the tools that ask for real values, Extract to
dataset… and Combine as complex…"""

from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import complex_data, complex_dialogs
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


def _complex_values() -> np.ndarray:
    """2 layers of 12 x 16: magnitude 1…2 across, phase −3…3 down."""
    y, x = np.mgrid[0:12, 0:16]
    magnitude = 1.0 + x / 15.0
    phase = -3.0 + 6.0 * y / 11.0
    layer = magnitude * np.exp(1j * phase)
    return np.stack([layer, 2.0 * layer]).astype(np.complex64)


class ComplexWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.values = _complex_values()
        stack = ImageStack(self.values, name="obj").with_linear_axis_ranges(
            x_range=(0.0, 1.5), y_range=(0.0, 1.1)
        )
        self.item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)

    def _messages(self):
        shown = []
        return shown, patch.object(
            QMessageBox,
            "information",
            side_effect=lambda *args, **_kwargs: shown.append(args[1:3]),
        )

    # ------------------------------------------------------------- views
    def test_box_shows_for_complex_data_only(self) -> None:
        display = self.display
        self.assertFalse(display.cmb_show_as.isHidden())
        self.assertEqual(display.complex_view, "magnitude")
        self.assertEqual(display.cmb_show_as.currentText(), "Magnitude")
        real_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 4, 5), dtype=np.float32), name="real")
        )
        self.window.display_experiment_item(real_id)
        real = self.window.stack_display_windows[real_id]
        self.assertTrue(real.cmb_show_as.isHidden())
        self.assertFalse(real.complex_key.isVisible())

    def test_magnitude_is_shown_first(self) -> None:
        np.testing.assert_array_equal(
            self.display.viewer.current_image, np.abs(self.values[0])
        )

    def test_each_view_shows_its_part(self) -> None:
        display = self.display
        frame = self.values[0]
        for view, expected in (
            ("real", frame.real),
            ("imaginary", frame.imag),
            ("phase", np.angle(frame)),
            ("colour", np.abs(frame)),
            ("magnitude", np.abs(frame)),
        ):
            display.set_complex_view(view)
            np.testing.assert_array_equal(display.viewer.current_image, expected)
        display.set_frame(1)
        np.testing.assert_array_equal(display.viewer.current_image, np.abs(self.values[1]))

    def test_phase_view_uses_the_whole_phase_range_and_a_cyclic_map(self) -> None:
        display = self.display
        gradient = display.viewer.hist.gradient
        gradient.loadPreset("viridis")
        before = gradient.saveState()
        display.set_complex_view("phase")
        self.assertEqual(tuple(display.viewer.hist.getLevels()), (-math.pi, math.pi))
        self.assertEqual(display.complex_key.mode, "phase")
        self.assertNotEqual(gradient.saveState(), before)
        # A layer change keeps the range (contrast follows −π…π).
        display.set_frame(1)
        self.assertEqual(tuple(display.viewer.hist.getLevels()), (-math.pi, math.pi))
        display.set_phase_degrees(True)
        self.assertEqual(tuple(display.viewer.hist.getLevels()), (-180.0, 180.0))
        np.testing.assert_allclose(
            display.viewer.current_image, np.degrees(np.angle(self.values[1])), rtol=1e-6
        )
        # Auto: the values' own range from then on.
        display.auto_contrast()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(np.degrees(np.angle(self.values[1])).min()), places=3)
        display.set_complex_view("magnitude")
        self.assertEqual(gradient.saveState(), before)
        self.assertIsNone(display.complex_key.mode)

    def test_unwrapped_phase_takes_its_contrast_from_the_values(self) -> None:
        display = self.display
        display.set_complex_view("phase")
        display.set_unwrap_phase(True)
        self.assertNotEqual(display._contrast_mode, "phase_range")
        self.assertIsNone(display.complex_key.mode)  # no wheel for unwrapped phases
        display.set_unwrap_phase(False)
        self.assertEqual(display._contrast_mode, "phase_range")
        self.assertEqual(tuple(display.viewer.hist.getLevels()), (-math.pi, math.pi))
        self.assertEqual(display.shown_as_text(), "Phase (rad)")

    def test_colour_view_draws_hue_from_phase_and_brightness_from_magnitude(self) -> None:
        display = self.display
        display.set_complex_view("colour")
        item = display.viewer.image_item
        magnitude = np.abs(self.values[0])
        low, high = float(magnitude.min()), float(magnitude.max())
        display.viewer.hist.setLevels(low, high)
        item.render()
        image = item.qimage
        frame = self.values[0]
        for row, column in ((0, 0), (5, 15), (11, 8), (6, 3)):
            expected = complex_data.colour_rgba(
                complex_data.hue_rgb(np.angle(frame[row:row + 1, column:column + 1])),
                magnitude[row:row + 1, column:column + 1],
                low,
                high,
            )[0, 0]
            colour = image.pixelColor(column, row)
            self.assertEqual(
                (colour.red(), colour.green(), colour.blue(), colour.alpha()),
                tuple(int(value) for value in expected),
            )
        # Brightest pixel: full colour; darkest: black.
        dark = image.pixelColor(0, 5)
        self.assertEqual((dark.red(), dark.green(), dark.blue()), (0, 0, 0))
        self.assertEqual(display.complex_key.mode, "colour")
        display.set_complex_view("real")
        self.assertIsNone(item._hue_rgb)

    def test_readout_names_the_part_shown(self) -> None:
        display = self.display
        readout = display._info_cursor_readout()
        self.assertEqual((readout.value_label, readout.value_units), ("|z|", ""))
        display.set_complex_view("phase")
        readout = display._info_cursor_readout()
        self.assertEqual((readout.value_label, readout.value_units), ("φ", "rad"))
        display.set_complex_view("colour")
        readout = display._info_cursor_readout()
        self.assertEqual(readout.value_label, "|z|")
        name, phase, unit = readout.more_values[0]
        self.assertEqual((name, unit), ("φ", "rad"))
        np.testing.assert_allclose(phase, np.angle(self.values[0]), rtol=1e-6)

    def test_view_is_saved_and_restored_with_the_window(self) -> None:
        display = self.display
        display.set_complex_view("phase")
        display.set_phase_degrees(True)
        state = display.display_state()
        self.assertEqual(state["complex"]["view"], "phase")
        self.window.display_experiment_item(self.item_id)
        windows = self.window._stack_displays_for_item(self.item_id)
        other = [window for window in windows if window is not display][0]
        other.restore_display_state(state)
        self.assertEqual(other.complex_view, "phase")
        self.assertTrue(other.phase_degrees)
        self.assertEqual(other.cmb_show_as.currentText(), "Phase")
        np.testing.assert_allclose(
            other.viewer.current_image, np.degrees(np.angle(self.values[0])), rtol=1e-6
        )

    def test_window_follows_its_dataset_becoming_real(self) -> None:
        display = self.display
        gradient = display.viewer.hist.gradient
        before = gradient.saveState()
        display.set_complex_view("colour")
        real = ImageStack(np.abs(self.values), name="obj")
        display.set_stack(real)
        self.assertTrue(display.cmb_show_as.isHidden())
        self.assertEqual(display.complex_view, "magnitude")
        self.assertEqual(gradient.saveState(), before)
        self.assertIsNone(display.viewer.image_item._hue_rgb)
        np.testing.assert_array_equal(display.viewer.current_image, real.data[0])

    def test_box_menu_lists_views_options_and_extract(self) -> None:
        menu = self.display.cmb_show_as.build_menu()
        texts = ["----" if action.isSeparator() else action.text() for action in menu.actions()]
        self.assertEqual(
            texts,
            [
                "Magnitude", "Real", "Imaginary", "Phase", "Color", "----",
                "Phase in degrees", "Unwrap phase", "Color wheel", "----",
                "Extract to dataset…", "Remove phase ramp…",
            ],
        )
        menu.actions()[3].trigger()  # Phase
        self.assertEqual(self.display.complex_view, "phase")
        menu.deleteLater()

    def test_copy_records_what_is_shown(self) -> None:
        self.display.set_complex_view("phase")
        image = self.display._render_displayed_image(400)
        self.assertEqual(image.text("ShownAs"), "Phase (rad)")
        self.assertEqual(self.display.figure_metadata()["ShownAs"], "Phase (rad)")

    # ------------------------------------------------------------- tools
    def test_tools_not_made_for_complex_data_still_refuse_it(self) -> None:
        count = len(self.window.experiment.items())
        shown, patcher = self._messages()
        with patcher:
            self.window.convert_active_rgb_to_grayscale()
        self.assertEqual(len(shown), 1)
        for _title, text in shown:
            self.assertIn("obj holds complex values", text)
            self.assertIn("Extract to dataset", text)
        self.assertEqual(len(self.window.experiment.items()), count)

    def test_optical_density_asks_for_the_intensity(self) -> None:
        shown, patcher = self._messages()
        with patcher:
            self.assertIsNone(self.window.stxm_optical_density())
        self.assertIn("magnitude squared", shown[0][1])

    def test_roi_stats_and_partition_take_complex_data(self) -> None:
        from PyQt6.QtCore import QRectF

        from pyathina.region_operations import region_statistics

        self.display.set_complex_view("phase")
        rect = QRectF(0.0, 0.0, 0.5, 0.5)
        with patch("pyathina.app_regions.RegionStatisticsDialog") as dialog:
            self.window._show_region_statistics(self.item_id, rect)
        text = dialog.call_args[0][0]
        self.assertIn("obj_phase", text)
        # The phase of the same pixels, made here with numpy.
        phase = ImageStack(np.angle(self.values), name="p").with_linear_axis_ranges(
            x_range=(0.0, 1.5), y_range=(0.0, 1.1)
        )
        expected = region_statistics(phase, self.window._rect_tuple(rect), 0)
        self.assertGreater(expected["npnts"], 0)
        self.assertIn(f"V_avg     = {expected['avg']:.7g}", text)
        saved = self.window._partition_region(self.item_id, rect, even=False)
        self.assertEqual(saved.stack.data.dtype, np.complex64)
        np.testing.assert_array_equal(
            saved.stack.data, self.values[:, : saved.stack.data.shape[1], : saved.stack.data.shape[2]]
        )

    def test_window_tools_still_work_on_complex_data(self) -> None:
        self.assertIs(self.window._active_display(), self.display)
        context = self.window._active_context(show_message=False, complex_ok=True)
        self.assertIsNotNone(context)
        self.assertIsNone(self.window._active_context(show_message=False))
        # Commands stay enabled: they explain why when they cannot run.
        self.assertTrue(self.window._commands["average"].is_enabled())

    def test_right_click_extract_shows_for_complex_data(self) -> None:
        _display, menu = self._image_menu(self.item_id)
        action = next(a for a in menu.actions() if a.text() == "Extract to dataset…")
        self.assertTrue(action.isVisible())

    def test_thumbnail_shows_axes_from_high_to_low_as_the_window(self) -> None:
        from pyathina.browser_items import stack_thumbnail

        values = np.zeros((1, 3, 4))
        values[0, 0, 0] = 1.0
        stack = ImageStack(values, name="turned")
        for x, y, bright in (
            ([0, 1, 2, 3], [0, 1, 2], (0, 0)),  # (column, row) from the top left
            ([3, 2, 1, 0], [0, 1, 2], (3, 0)),
            ([0, 1, 2, 3], [2, 1, 0], (0, 2)),
        ):
            stack.data_array.coords["x"] = np.array(x, dtype=float)
            stack.data_array.coords["y"] = np.array(y, dtype=float)
            image = stack_thumbnail(stack, 0).toImage()
            shown = [
                (column, row) for row in range(3) for column in range(4)
                if image.pixelColor(column, row).red() > 128
            ]
            self.assertEqual(shown, [bright])

    def test_thumbnail_and_details_of_complex_data(self) -> None:
        workspace = self.window.workspace
        self.assertTrue(workspace.show_dataset(self.item_id))
        workspace._update_preview()
        self.assertIn("complex", workspace.preview_details.text())

    # ------------------------------------------------- extract and combine
    def _extract(self, parts, *, degrees=False, unwrap=False):
        def accept(dialog):
            dialog.set_parts(parts)
            dialog.chk_degrees.setChecked(degrees)
            dialog.chk_unwrap.setChecked(unwrap)
            return QDialog.DialogCode.Accepted

        with patch.object(complex_dialogs.ExtractComplexDialog, "exec", accept):
            return self.window.extract_complex_parts(self.display)

    def test_extract_makes_real_datasets(self) -> None:
        made = self._extract(["magnitude", "phase", "real", "imaginary", "magnitude_squared"], degrees=True)
        names = [item.name for item in made]
        self.assertEqual(
            names,
            ["obj_magnitude", "obj_magnitude2", "obj_real", "obj_imag", "obj_phase_deg"],
        )
        by_name = {item.name: item.stack for item in made}
        np.testing.assert_array_equal(by_name["obj_magnitude"].data, np.abs(self.values))
        np.testing.assert_array_equal(by_name["obj_real"].data, self.values.real)
        np.testing.assert_array_equal(by_name["obj_imag"].data, self.values.imag)
        np.testing.assert_allclose(
            by_name["obj_phase_deg"].data, np.degrees(np.angle(self.values)), rtol=1e-6
        )
        np.testing.assert_allclose(
            by_name["obj_magnitude2"].data,
            self.values.real.astype(np.float64) ** 2 + self.values.imag.astype(np.float64) ** 2,
            rtol=1e-6,
        )
        phase = by_name["obj_phase_deg"]
        self.assertEqual(phase.data.dtype, np.float32)
        self.assertEqual(phase.data_array.attrs["units"], "°")
        history = phase.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["operation"], "extract_complex_part")
        self.assertEqual(history["part"], "phase")
        np.testing.assert_array_equal(phase.x_coords, self.display.stack.x_coords)
        # Their windows open.
        for item in made:
            self.assertIn(item.item_id, self.window.stack_display_windows)

    def test_extract_from_4d_data_takes_the_chunk_shown_or_all_chunks(self) -> None:
        values = np.stack([self.values, 3.0 * self.values])  # 2 chunks
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="obj4"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        item = self.window.experiment.get(item_id)

        def accept(dialog):
            dialog.set_parts(["phase"])
            return QDialog.DialogCode.Accepted

        with patch.object(complex_dialogs.ExtractComplexDialog, "exec", accept):
            one = self.window.extract_complex_parts(display)[0]
            item.all_chunks = True
            every = self.window.extract_complex_parts(display)[0]
        self.assertEqual(one.stack.data.shape, self.values.shape)
        np.testing.assert_allclose(one.stack.data, np.angle(values[0]), rtol=1e-6)
        self.assertEqual(one.name, "obj4_phase")
        self.assertEqual(every.name, "obj4_phase_0")  # the name was taken
        self.assertTrue(every.is_4d)
        np.testing.assert_allclose(every.full_stack.data, np.angle(values), rtol=1e-6)
        self.assertEqual(every.full_stack.data_array.attrs["units"], "rad")

    def test_unwrapped_chunks_are_extracted_on_the_same_turns(self) -> None:
        y, x = np.mgrid[0:12, 0:16]
        phase = np.arange(9)[:, None, None, None] * 0.9 + np.arange(3)[None, :, None, None] * 0.7 + 0.4 * x + 0.2 * y
        item_id = self.window.add_stack_to_experiment(ImageStack(np.exp(1j * phase), name="obj4"))
        self.window.display_experiment_item(item_id)
        self.window.experiment.get(item_id).all_chunks = True

        def accept(dialog):
            dialog.set_parts(["phase"])
            dialog.chk_unwrap.setChecked(True)
            return QDialog.DialogCode.Accepted

        with patch.object(complex_dialogs.ExtractComplexDialog, "exec", accept):
            made = self.window.extract_complex_parts(self.window.stack_display_windows[item_id])[0]
        off = (made.full_stack.data - phase) / (2 * np.pi)
        np.testing.assert_allclose(off, np.round(off.flat[0]), atol=1e-5)
        # The step repeated on another dataset gives the same.
        from pyathina.repeat_processing import run_step

        record = made.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        repeated, _settings = run_step(self.window.experiment.get(item_id).full_stack, record)
        np.testing.assert_allclose(repeated.data, made.full_stack.data, atol=1e-5)

    def test_extract_suggests_the_parts_shown(self) -> None:
        self.display.set_complex_view("colour")
        self.display.set_phase_degrees(True)
        seen = {}

        def look(dialog):
            seen["parts"] = dialog.parts()
            seen["degrees"] = dialog.degrees()
            return QDialog.DialogCode.Rejected

        with patch.object(complex_dialogs.ExtractComplexDialog, "exec", look):
            self.assertEqual(self.window.extract_complex_parts(self.display), [])
        self.assertEqual(seen, {"parts": ["magnitude", "phase"], "degrees": True})

    def test_combine_gives_the_complex_values_back(self) -> None:
        made = self._extract(["magnitude", "phase"])
        ids = [item.item_id for item in made]
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids), patch.object(
            complex_dialogs.CombineComplexDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
        ):
            saved = self.window.combine_selected_as_complex()
        self.assertEqual(saved.name, "obj_complex")
        self.assertEqual(saved.stack.data.dtype, np.complex64)
        # float32 parts: back to within float32 rounding.
        np.testing.assert_allclose(saved.stack.data, self.values, rtol=0, atol=5e-7 * 4)
        history = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["mode"], "magnitude_phase")
        self.assertEqual(history["phase_units"], "rad")
        self.assertIn(saved.item_id, self.window.stack_display_windows)

    def test_combine_asks_whether_a_magnitude_squared_is_the_magnitude(self) -> None:
        ids = [item.item_id for item in self._extract(["magnitude_squared", "phase"])]
        buttons = QMessageBox.StandardButton
        for answer in (buttons.Yes, buttons.No, buttons.Cancel):
            with self.subTest(answer), patch.object(
                complex_dialogs.CombineComplexDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
            ), patch.object(QMessageBox, "question", return_value=answer) as asked:
                saved = self.window.combine_selected_as_complex(ids)
            asked.assert_called_once()
            self.assertIn("|z|²", asked.call_args.args[2])
            if answer == buttons.Cancel:
                self.assertIsNone(saved)
                continue
            factor = 1.0 if answer == buttons.Yes else np.abs(self.values)
            np.testing.assert_allclose(saved.stack.data, self.values * factor, rtol=0, atol=1e-5)
            record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual("magnitude" in record, answer == buttons.Yes)

    def test_combine_dialog_guesses_magnitude_and_phase(self) -> None:
        made = self._extract(["phase", "magnitude"], degrees=True)
        dialog = complex_dialogs.CombineComplexDialog(made, self.window)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.mode(), "magnitude_phase")
        first, second = dialog.item_ids()
        names = {item.item_id: item.name for item in made}
        self.assertEqual((names[first], names[second]), ("obj_magnitude", "obj_phase_deg"))
        self.assertTrue(dialog.degrees())
        self.assertEqual(dialog.name(), "obj_complex")

    def test_combine_goes_by_the_marked_parts_before_the_names(self) -> None:
        # Of an object called phase plate the real or imaginary part was taken
        # for a phase, and the magnitude, too.
        self.window.experiment.get(self.item_id).name = "phase_plate"
        for parts, mode in ((["real", "imaginary"], "real_imaginary"), (["magnitude", "phase"], "magnitude_phase")):
            made = self._extract(parts)
            for order in (made, made[::-1]):
                with self.subTest(parts, first=order[0].name):
                    self.assertTrue(all("phase" in item.name for item in order))
                    dialog = complex_dialogs.CombineComplexDialog(order, self.window)
                    self.addCleanup(dialog.deleteLater)
                    self.assertEqual(dialog.mode(), mode)
                    marked = {
                        item.item_id: item.stack.data_array.attrs[complex_data.COMPLEX_METADATA_KEY]["part"]
                        for item in order
                    }
                    self.assertEqual([marked[item_id] for item_id in dialog.item_ids()], parts)

    def test_combine_refuses_complex_and_asks_about_negative_magnitudes(self) -> None:
        real_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 12, 16), dtype=np.float32), name="ones")
        )
        shown, patcher = self._messages()
        with patcher:
            self.assertIsNone(self.window.combine_selected_as_complex([self.item_id, real_id]))
        self.assertIn("already holds complex values", shown[0][1])

        negative_id = self.window.add_stack_to_experiment(
            ImageStack(-np.ones((2, 12, 16), dtype=np.float32), name="neg")
        )

        def polar(dialog):
            dialog._mode_buttons["magnitude_phase"].setChecked(True)
            dialog.cmb_first.setCurrentIndex(0)
            dialog.cmb_second.setCurrentIndex(1)
            return QDialog.DialogCode.Accepted

        asked = []
        with patch.object(complex_dialogs.CombineComplexDialog, "exec", polar), patch.object(
            QMessageBox,
            "question",
            side_effect=lambda *args, **_kwargs: asked.append(args[2]) or QMessageBox.StandardButton.No,
        ):
            self.assertIsNone(self.window.combine_selected_as_complex([negative_id, real_id]))
        self.assertIn("negative", asked[0])

    def test_data_browser_offers_combine_for_two_real_images(self) -> None:
        workspace = self.window.workspace
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 3, 3)), name="a"))
        second = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 3, 3)), name="b"))
        with patch.object(workspace, "selected_item_ids", return_value=[first, second]):
            self.assertEqual(workspace._complex_pair_item_ids(), [first, second])
        with patch.object(workspace, "selected_item_ids", return_value=[first, self.item_id]):
            self.assertEqual(workspace._complex_pair_item_ids(), [])


if __name__ == "__main__":
    unittest.main()


class FlowLayoutTests(unittest.TestCase):
    """The toolbar layout's size counts the space before shown widgets only
    (the Show as box is hidden for real data, with the space before it)."""

    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_hidden_widget_takes_its_space_with_it(self) -> None:
        from PyQt6.QtWidgets import QPushButton, QWidget

        from pyathina.ui_features import FlowLayout

        host = QWidget()
        self.addCleanup(host.deleteLater)
        layout = FlowLayout(host, spacing=3)
        first, hidden, last = QPushButton("a"), QPushButton("b"), QPushButton("c")
        layout.addWidget(first)
        layout.addSpacing(12)
        layout.addWidget(hidden)
        layout.addSpacing(12)
        layout.addWidget(last)
        hidden.hide()
        widths = first.sizeHint().width() + last.sizeHint().width()
        self.assertEqual(layout.sizeHint().width(), widths + 3 + 12)
        hidden.show()
        self.assertEqual(
            layout.sizeHint().width(),
            widths + hidden.sizeHint().width() + 2 * 3 + 2 * 12,
        )

    def test_a_widget_that_will_show_counts_with_its_size(self) -> None:
        # The height of an image window's toolbar once "Active" shows: the
        # badge counted as 0 pixels wide, and narrow images opened 4% out of
        # square, with a toolbar one row higher than foreseen (2026-12-13).
        from PyQt6.QtWidgets import QLabel, QPushButton, QWidget

        from pyathina.ui_features import FlowLayout

        host = QWidget()
        self.addCleanup(host.deleteLater)
        layout = FlowLayout(host, spacing=3)
        for text in ("Hist", "1:1", "Copy"):
            layout.addWidget(QPushButton(text))
        layout.addStretch()
        layout.addWidget(QPushButton("Save"))
        badge = QLabel("Active")
        layout.addWidget(badge)
        badge.hide()
        widths = range(40, layout.sizeHint().width() + 200)
        hidden = [layout.heightForWidth(width) for width in widths]
        foreseen = [layout.height_for_width(width, shown=(badge,)) for width in widths]
        badge.show()
        self.assertEqual(foreseen, [layout.heightForWidth(width) for width in widths])
        self.assertNotEqual(foreseen, hidden)
        # The size a widget is drawn in, not the smaller one that the Mac's
        # style tells layouts: the rows cut the Mac's own buttons off.
        self.assertTrue(badge.testAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect))
