"""The eleventh hunt, a whole XMLD experiment (FC): what the color wheel, the
arrows and their dialogs do with the maps of fits whose function or constraints
are not the default ones. The samples are four domains with known axes."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina.app_xmcd import ImageCalculationDialog
from pyathina.models import ImageStack
from pyathina.operation_dialogs import XMLDFitDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_xmld_angle import SINE, _FitWindow

# The axes of the four domains in the lab, by quarter of the image.
AXES = np.array([[20.0, 70.0], [110.0, 160.0]])


class _Domains(_FitWindow):
    """Four domains of 8 x 8 px, FoVRot 25 degrees; the fit leaves the turn to
    the wheel and the arrows (the default)."""

    def fitted(self, constraints: str | None = None, function: str | None = None, *, pixels: int = 8, amplitude=2.0):
        """(the K2 map, the amplitude map) of a fit with these constraints
        and this function."""
        light = np.arange(-90.0, 91.0, 15.0)
        axes = np.kron(AXES, np.ones((pixels, pixels)))
        # The fit flips the image back: the domains lie as in AXES then.
        data = 10.0 + amplitude * np.cos(2.0 * np.deg2rad(light[:, None, None] - axes[::-1]))
        stack = ImageStack(data, name="domains").with_linear_axis_ranges(z_range=(-90.0, 90.0), axis_units={"z": "deg"})
        stack.data_array.attrs["FoVRot"] = 25.0

        def typed(dialog) -> None:
            if constraints is not None:
                dialog.edit_constraints.setPlainText(constraints)
            if function is not None:
                dialog.edit_fit_function.setText(function)

        k2 = self.fit(self.window.add_stack_to_experiment(stack), typed)
        return k2, self.item(k2.name.rsplit("_xmld", 1)[0] + "_xmld_amplitude")

    def new_wheel(self, display) -> tuple[float, float, float]:
        """Color wheel… and OK: its first and last value and its rotation."""
        asked = []

        def ok(_parent, first, last, rotation, _context):
            asked.append((first, last, rotation))
            return asked[0]

        display.viewer.drawing_layer._ask_range = ok
        self.assertIsNotNone(display.viewer.drawing_layer.add_color_wheel())
        return asked[0]


class WheelOfAMapUpTo180Tests(_Domains):
    """A map whose constraints keep K2 between 0 and 180 degrees: a new color
    wheel started at -90 to 90, and gave every direction above 90 degrees the
    color of 0."""

    def test_the_wheel_has_the_colors_of_the_domains(self) -> None:
        angle, _amplitude = self.fitted("K1 >= 0\nK2 >= 0\nK2 <= pi")
        np.testing.assert_allclose(angle.stack.data[0, ::8, ::8], AXES, atol=1e-5)
        display = self.show(angle.item_id)
        display.viewer.hist.setLevels(0.0, 180.0)
        self.assertEqual(self.new_wheel(display), (0.0, 180.0, -25.0))
        [wheel] = display.viewer.drawing_layer.records()
        picture = display.viewer.drawing_layer.wheel_image(wheel)
        half = picture.width() / 2.0
        for axis in AXES.flat:
            # In gray from 0 to 180 degrees, on the image turned by -25.
            direction = np.deg2rad(axis - 25.0)
            for end in (direction, direction + np.pi):
                x, y = half + 0.6 * half * np.cos(end), half - 0.6 * half * np.sin(end)
                with self.subTest(axis=axis, end=round(float(np.rad2deg(end)))):
                    self.assertAlmostEqual(picture.pixelColor(int(x), int(y)).red(), 255.0 * axis / 180.0, delta=4)

    def test_other_maps_start_as_before(self) -> None:
        angle, _amplitude = self.fitted()  # -90 to 90
        self.assertEqual(self.new_wheel(self.show(angle.item_id)), (-90.0, 90.0, -25.0))
        # An image that is no such map: which angles it holds is the user's to say.
        other = self.window.add_stack_to_experiment(ImageStack(np.linspace(0.0, 180.0, 64).reshape(1, 8, 8), name="other"))
        self.assertEqual(self.new_wheel(self.show(other)), (-90.0, 90.0, 0.0))


class NegativeAmplitudeTests(_Domains):
    """The constraint K1 <= 0, for which the dialog ticks Smallest signal: the
    amplitudes are negative, and new arrows, weighted by them, were all left
    out ("0 arrows, uniformity < 0.50 or few pixels")."""

    def test_arrows_weighted_by_a_negative_amplitude(self) -> None:
        # Strong and weak pixels side by side in one block: the strong ones, a
        # quarter of it, are along 20 degrees, the others 90 degrees from it.
        angle, amplitude = self.fitted("K1 <= 0\nK2 > -pi/2\nK2 <= pi/2")
        self.assertTrue(self.dialog.radio_smallest.isChecked())
        np.testing.assert_allclose(amplitude.stack.data, -2.0, atol=1e-6)
        angle.stack.data[0, :8, :8] = 110.0 - 180.0
        angle.stack.data[0, :4, :4] = 20.0
        amplitude.stack.data[0, :8, :8] = -0.1
        amplitude.stack.data[0, :4, :4] = -2.0
        display = self.show(angle.item_id)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        dialog.spin_block.setValue(8)
        settings = dialog.settings()
        self.assertEqual(settings.weight_item_id, amplitude.item_id)
        self.assertIn("4 arrows", dialog.lbl_status.toolTip())
        blocks = self.window._arrow_map_field(display, settings)
        # 16 pixels of 2.0 and 48 of 0.1, against each other: 32 - 4.8 of 36.8.
        self.assertAlmostEqual(float(blocks.angle[0, 0]), 20.0, places=5)
        self.assertAlmostEqual(float(blocks.uniformity[0, 0]), 27.2 / 36.8, places=5)
        self.assertAlmostEqual(float(blocks.weight[0, 0]), 36.8 / 64.0, places=5)
        # The other three domains: 90 degrees from the largest signal.
        np.testing.assert_allclose(
            [blocks.angle[0, 1], blocks.angle[1, 0], blocks.angle[1, 1]], [-20.0, 20.0, 70.0], atol=1e-4
        )


class FunctionWithoutADirectionTests(_Domains):
    """The dialog promised that the wheel and the arrows start turned by
    -FoVRot for every function typed. They do where K2 is the light's angle; for
    the others they started at 0, and nothing said that the image is turned."""

    UNREAD = "K0 + K1*cos(2*(x - K2)) + K3*x"  # athina cannot say what K2 is

    def test_the_dialog_promises_what_is_done(self) -> None:
        light = np.arange(-90.0, 91.0, 30.0)
        stack = ImageStack(np.cos(np.deg2rad(light))[:, None, None] * np.ones((1, 4, 4)), name="domains")
        stack.data_array.attrs["FoVRot"] = 25.0
        dialog = XMLDFitDialog(stack)
        self.addCleanup(dispose, dialog)
        largest = dialog.edit_fit_function.text()
        turned = "Image not turned: wheel and arrows start at −25° instead."
        self.assertEqual(dialog.label_lab.text(), turned)
        for function in (SINE, self.UNREAD):
            dialog.edit_fit_function.setText(function)
            self.assertEqual(dialog.label_lab.text(), "Image not turned: 0° of the lab is at −25° on it.", function)
        dialog.radio_turn_image.click()
        self.assertEqual(dialog.label_lab.text(), "FoVRot from the metadata.")
        dialog.radio_turn_wheel.click()
        dialog.edit_fit_function.setText(largest)
        self.assertEqual(dialog.label_lab.text(), turned)

    def test_the_angles_of_the_stack_also_in_radians(self) -> None:
        # Only degrees were read: −90° in steps of 10° stood there, whatever the stack's own angles.
        for light in (np.arange(0.0, 180.0, 15.0), np.array([0.0, 20.0, 50.0, 90.0, 140.0])):
            for unit, values in (("deg", light), ("rad", np.radians(light)), ("radians", np.radians(light))):
                with self.subTest(layers=light.size, unit=unit):
                    images = np.cos(np.radians(light))[:, None, None] * np.ones((1, 4, 4))
                    dialog = XMLDFitDialog(ImageStack.from_xarray(xr.DataArray(
                        images, dims=("z", "y", "x"),
                        coords={"z": xr.DataArray(values, dims=("z",), attrs={"units": unit})}, name="domains",
                    )))
                    self.addCleanup(dispose, dialog)
                    np.testing.assert_allclose(dialog.settings()["angles_degrees"], light, atol=1e-6)
                    self.assertEqual(dialog.chk_angle_list.isChecked(), light.size == 5)

    def test_the_wheel_and_the_arrows_say_how_the_image_lies(self) -> None:
        phase, _amplitude = self.fitted(function=self.UNREAD, pixels=2)
        self.assertTrue(phase.name.endswith("_xmld_phase"))
        said = "This image was not turned by FoVRot: 0° of the lab is at −25° on it."
        display = self.show(phase.item_id)
        self.assertEqual(self.wheel_dialog(display), {"rotation": 0.0, "note": said})
        display.viewer.drawing_layer.set_records([])
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        self.assertEqual((dialog.settings().offset, dialog.lbl_status.toolTip().splitlines()[-1]), (0.0, said))
        # A wheel turned by hand, and arrows that do not follow it: said, too.
        self.wheel_dialog(display, turned_to=-25.0)
        self.app.processEvents()
        self.assertIn(said, dialog.lbl_status.toolTip())
        self.assertIn("⚠ The arrows do not lie as the color wheel shows.", dialog.lbl_status.toolTip())
        # Turned to the lab by hand, there is nothing to say of it.
        self.rotate_by_hand(phase.item_id, 25.0)
        display = self.show(phase.item_id)
        display.viewer.drawing_layer.set_records([])
        self.assertEqual(self.wheel_dialog(display)["note"], "")


class MaskedPhaseTests(_Domains):
    """A phase map (athina's fit until 1.33) with its weak pixels masked: the
    warning that its values are no directions was gone."""

    def made_of(self, *items, expression: str | None = None):
        """The dataset Calculate… makes of two, or Make stack."""
        before = {item.item_id for item in self.window.experiment.items()}
        ids = [item.item_id for item in items]
        if expression is None:
            self.window.make_stack_from_selected(ids)
        else:
            with (
                patch.object(self.window.workspace, "selected_item_ids", return_value=ids),
                patch("pyathina.app_xmcd.run_dialog", return_value=True),
                patch.object(ImageCalculationDialog, "expression", return_value=expression),
            ):
                self.window.calculate_selected_image_expression()
        [made] = [item for item in self.window.experiment.items() if item.item_id not in before]
        return made

    def said_of(self, item) -> tuple[str, str]:
        """The note in the wheel's dialog, the last line of the arrows' status."""
        display = self.show(item.item_id)
        note = self.wheel_dialog(display)["note"]
        display.viewer.drawing_layer.set_records([])
        self.window.open_arrow_map_dialog()
        return note, self.window._arrow_map_dialog_for(display).lbl_status.toolTip().splitlines()[-1]

    def test_the_warning_stays(self) -> None:
        phase, amplitude = self.fitted(function=SINE)
        masked = self.made_of(phase, amplitude, expression="where(w2 > 1, w1, nan)")
        np.testing.assert_allclose(masked.stack.data[0, ::8, ::8], [[25.0, -25.0], [-65.0, 65.0]], atol=1e-5)
        for item, said in ((phase, "a fit's phase"), (masked, "made of a fit's phase"), (self.made_of(phase, masked), "made of a fit's phase")):
            note, status = self.said_of(item)
            with self.subTest(item=item.name):
                self.assertIn(said, note)
                self.assertIn("a fit's phase", status)
                self.assertTrue(status.startswith("⚠"), status)

    def test_a_masked_angle_map_has_no_warning(self) -> None:
        angle, amplitude = self.fitted()
        note, status = self.said_of(self.made_of(angle, amplitude, expression="where(w2 > 1, w1, nan)"))
        self.assertEqual(note, "This image lies turned: 0° of the lab is at −25° on it.")
        self.assertNotIn("⚠", status)


class WedgeColorTests(MainWindowTestCase):
    """The angle histogram: each wedge has the color its angle has on the
    image. Without a color wheel the directions were folded by the span of the
    image's levels, which is no period (µ ± 3σ as a map opens): 54 of the 72
    wedges of an XMLD angle map had the color of another angle."""

    CLEAR_SETTINGS = ("angle_histogram",)
    AXES = (-87.5, -32.5, 12.5, 62.5)

    def shown(self, values, levels, *, unit: str = "deg", colors: str = "grey"):
        """The window of a map with one row of pixels for each value (degrees),
        given in ``unit``, as its levels are."""
        one = np.pi / 180.0 if unit == "rad" else 1.0
        stack = ImageStack(np.repeat(np.array(values) * one, 6).reshape(1, len(values), 6), name=f"map {values[0]:g}")
        stack.data_array.attrs["units"] = unit
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.viewer.hist.gradient.loadPreset(colors)
        display.viewer.hist.setLevels(levels[0] * one, levels[1] * one)
        self.window._set_active_window(item_id, display)
        return display

    def rose(self, display, period: int = 180):
        self.window.show_angle_histogram()
        rose = self.window.angle_histogram_window
        rose.set_target(display)
        rose.cmb_period.setCurrentIndex(rose.cmb_period.findData(period))
        rose.refresh()
        self.assertEqual(rose.histogram.bin_width, 5.0)
        return rose

    @staticmethod
    def wedge(colors, direction: float):
        """The color of the wedge around a direction (5 degrees wide)."""
        return colors[int(direction % 360.0 // 5.0)]

    def check(self, colors, values, levels, period: int = 180) -> None:
        """Gray from the lower to the upper level, worked out from the value
        itself, for its wedge and those a period on."""
        low, high = levels
        for value in values:
            gray = 255.0 * min(max((value - low) / (high - low), 0.0), 1.0)
            for direction in np.arange(value, value + 360.0, period):
                with self.subTest(value=value, direction=direction % 360.0, levels=levels):
                    self.assertAlmostEqual(int(self.wedge(colors, direction)[0]), gray, delta=2)

    def test_at_any_levels_in_degrees_and_radians(self) -> None:
        for unit in ("deg", "rad"):
            for levels in ((-150.0, 160.0), (-90.0, 90.0), (0.0, 40.0)):
                rose = self.rose(self.shown(self.AXES, levels, unit=unit))
                self.assertEqual(rose.unit, {"deg": "degrees", "rad": "radians"}[unit])
                self.check(rose._wedge_colors(rose.histogram), self.AXES, levels)

    def test_directions_of_a_whole_turn(self) -> None:
        values, levels = (-172.5, -62.5, 32.5, 147.5), (-250.0, 250.0)
        rose = self.rose(self.shown(values, levels), 360)
        self.check(rose._wedge_colors(rose.histogram), values, levels, 360)

    def test_a_wheel_of_other_angles_is_left_aside(self) -> None:
        # The wheel of -90 to 90 has no color for 122.5 and 172.5.
        values, levels = (12.5, 62.5, 122.5, 172.5), (0.0, 180.0)
        display = self.shown(values, levels)
        for wheel in ((-90.0, 90.0), (0.0, 180.0)):
            display.viewer.drawing_layer.set_records([])
            display.viewer.drawing_layer.add_color_wheel(*wheel)
            rose = self.rose(display)
            self.check(rose._wedge_colors(rose.histogram), values, levels)

    def test_other_colors_as_drawn(self) -> None:
        display = self.shown(self.AXES, (-150.0, 160.0), colors="viridis")
        rose = self.rose(display)
        colors = rose._wedge_colors(rose.histogram)
        picture = display.viewer.image_item
        picture.render()
        self.assertEqual((picture.qimage.height(), picture.qimage.width()), (4, 6))
        for row, value in enumerate(self.AXES):
            drawn = picture.qimage.pixelColor(3, row).getRgb()[:3]
            for direction in (value, value + 180.0):
                np.testing.assert_allclose(self.wedge(colors, direction)[:3], drawn, atol=3, err_msg=str(direction))

    def test_one_axis_has_one_color_on_the_roses_of_a_series(self) -> None:
        # -57.5 on the one map, 122.5 on the other, the window's, are one axis.
        first, second, levels = (-57.5, 12.5), (12.5, 122.5), (-150.0, 160.0)
        ids = [self.shown(values, levels).item_id for values in (first, second)]
        rose = self.rose(self.window.stack_display_windows[ids[1]])
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids):
            rose.show_dataset_series()
        series = rose.series_windows[-1]
        self.addCleanup(series.close)
        for colors in series._colors:
            self.check(colors, second, levels)


if __name__ == "__main__":
    unittest.main()
