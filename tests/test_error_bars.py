"""Error bars of a curve: where they end, by hand, and the window that sets
them. The curves and all that reads them stay as they are."""

from __future__ import annotations

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QColorDialog

from pyathina.curve_drawing import error_places, shading_outlines
from pyathina.error_bars import NO_ERROR_BARS, AxisErrors, ErrorBars, error_ends
from pyathina.plot_options import show_as
from pyathina.profile_style import AS_IT_IS, CurvePlace, ProfileCurveStyle
from tests.settled import settle
from tests.test_curves_dialog import CurvesCase, drawn_at, styled, take, tick
from tests.test_saved_curve_graphs import CurveGraphCase

X, Y = np.array([1.0, 2.0, 4.0, 5.0]), np.array([4.0, 9.0, np.nan, -16.0])
LEFT = Qt.MouseButton.LeftButton


def ends(bars: ErrorBars, *, place=AS_IT_IS, given=None):
    found = error_ends(replace(bars, shown=True), X, Y, Y, place, given or {})
    return found.along_x, found.along_y


class EndsTests(unittest.TestCase):
    def assert_ends(self, pair, low, high) -> None:
        for found, wanted in zip(pair, (low, high), strict=True):
            if wanted is None:
                self.assertIsNone(found)
            else:
                np.testing.assert_allclose(found, wanted)

    def test_each_kind(self) -> None:
        nan = np.nan
        for errors, low, high in (
            (AxisErrors("percent", 10.0), [3.6, 8.1, nan, -17.6], [4.4, 9.9, nan, -14.4]),
            (AxisErrors("sqrt"), [2.0, 6.0, nan, nan], [6.0, 12.0, nan, nan]),  # (no counts below none)
            (AxisErrors("constant", 0.5), [3.5, 8.5, nan, -16.5], [4.5, 9.5, nan, -15.5]),
        ):
            with self.subTest(kind=errors.kind):
                along_x, along_y = ends(ErrorBars(y=errors))
                self.assertIsNone(along_x)
                self.assert_ends(along_y, low, high)
        along_x, along_y = ends(ErrorBars(x=AxisErrors("percent", 50.0)))
        self.assertIsNone(along_y)
        self.assert_ends(along_x, [0.5, 1.0, 2.0, 2.5], [1.5, 3.0, 6.0, 7.5])

    def test_of_a_curve_moved_and_multiplied(self) -> None:
        """Errors are of the data: multiplied with them, and not moved twice."""
        place = CurvePlace(x_offset=100.0, y_offset=7.0, x_multiplier=2.0, y_multiplier=-10.0)
        along_x, along_y = ends(ErrorBars(x=AxisErrors("constant", 0.5), y=AxisErrors("constant", 1.0)), place=place)
        self.assert_ends(along_y, [-23.0, -73.0, np.nan, 177.0], [-43.0, -93.0, np.nan, 157.0])
        self.assert_ends(along_x, [101.0, 103.0, 107.0, 109.0], [103.0, 105.0, 109.0, 111.0])

    def test_datasets(self) -> None:
        plus, minus = np.array([1.0, np.nan, 1.0, 2.0]), np.array([0.5, 0.25, 1.0, 1.0])
        both = AxisErrors("dataset", plus="p", minus="m")
        self.assertEqual(both.datasets(), ("m", "p"))
        self.assertEqual(AxisErrors("dataset", plus="p").datasets(), ("p", "p"))
        self.assert_ends(
            ends(ErrorBars(y=both), given={"y": (minus, plus)})[1], [3.5, 8.75, np.nan, -17.0], [5.0, np.nan, np.nan, -14.0]
        )
        self.assert_ends(ends(ErrorBars(y=both), given={"y": (None, plus)})[1], None, [5.0, np.nan, np.nan, -14.0])
        # Another number of points: none at all.
        self.assertIsNone(ends(ErrorBars(y=both), given={"y": (minus[:3], plus[:3])})[1])

    def test_on_a_log_axis(self) -> None:
        found = error_ends(ErrorBars(True, y=AxisErrors("constant", 5.0)), X, Y, Y, AS_IT_IS, {})
        across, start, (low, high) = error_places(found, "lines", (False, True))["y"]
        np.testing.assert_allclose(high[:2], np.log10([9.0, 14.0]))
        np.testing.assert_allclose(low[1], np.log10(4.0))
        self.assertLess(low[0], np.log10(4.0) - 30.0)  # below zero: to the lower edge of the graph
        np.testing.assert_array_equal(np.isfinite(start), [True, True, False, False])
        np.testing.assert_array_equal(across, X)

    def test_bars_have_theirs_in_the_middle(self) -> None:
        found = error_ends(ErrorBars(True, y=AxisErrors("constant", 1.0)), X, Y, Y, AS_IT_IS, {})
        across, _start, _pair = error_places(found, "bars", (False, False))["y"]
        np.testing.assert_allclose(across, [1.5, 3.0, 4.5, 5.5])

    def test_a_gap_in_the_shading(self) -> None:
        first, last = shading_outlines(X, Y, (None, Y + 1.0))
        np.testing.assert_allclose(first, [(1.0, 4.0), (2.0, 9.0), (2.0, 10.0), (1.0, 5.0)])
        np.testing.assert_allclose(last, [(5.0, -16.0), (5.0, -15.0)])

    def test_the_record(self) -> None:
        bars = ErrorBars(True, AxisErrors("constant", 0.2), AxisErrors("dataset", plus="a", minus=""), True, 9.0, 2.0, 0.0, "#ff0000", 0.4)
        style = replace(ProfileCurveStyle(), error_bars=bars)
        self.assertEqual(ProfileCurveStyle.from_dict(style.to_dict()).error_bars, bars)
        self.assertNotIn("error_bars", ProfileCurveStyle().to_dict())
        for broken in (None, 3, {"y": 4, "cap_width": "wide"}, {"y": {"kind": "ellipse", "value": None}, "color": 7}):
            with self.subTest(broken=broken):
                self.assertEqual(ErrorBars.from_dict(broken), NO_ERROR_BARS)


class WindowTests(CurvesCase):
    def options(self):
        window, dialog = self.open()
        tick(dialog.chk_errors)
        self.assertTrue(dialog._errors.isVisible())  # nothing was chosen yet
        return window, dialog, dialog._errors

    def type_value(self, options, axis: str, text: str) -> None:
        box = options.values[axis]
        box.setFocus()
        box.selectAll()
        QTest.keyClick(box, Qt.Key.Key_Delete)
        QTest.keyClicks(box, text)
        settle(5)

    def test_chosen_with_the_mouse_and_typed(self) -> None:
        window, _dialog, options = self.options()
        before = window.extent_shown()["left"]
        self.assertFalse(options.values["y"].isEnabled())
        take(options.kinds["y"], "constant")
        self.type_value(options, "y", "0.75")
        along = window.curve.error_ends().along_y
        y = window.curve.getOriginalDataset()[1]
        np.testing.assert_allclose(along, (y - 0.75, y + 0.75))
        # All of them are in sight after Autoscale.
        self.assertLess(window.extent_shown()["left"][0], before[0])
        window.autoscale()
        low, high = window.plot_widget.getViewBox().viewRange()[1]
        self.assertTrue(low < np.nanmin(along[0]) and high > np.nanmax(along[1]))
        # A curve for itself has the numbers of its data.
        np.testing.assert_array_equal(window.curve.getData()[1], y)

    def test_painted_where_they_end(self) -> None:
        window, _dialog, options = self.options()
        take(options.kinds["y"], "constant")
        self.type_value(options, "y", "0.75")
        styled(window, "main", error_bars=replace(
            window._profile_graph_style_for_target("main").error_bars, color="#ff0000", bar_thickness=5.0, cap_width=0.0
        ))
        window.autoscale()
        window.plot_widget.repaint()
        settle(20)
        x, y = window.curve.getOriginalDataset()
        picture = window.plot_widget.grab().toImage()
        part = picture.devicePixelRatio()

        def color(height: float) -> QColor:
            at = window.plot_widget.mapFromScene(drawn_at(window, "main", x[40], height))
            return picture.pixelColor(round(at.x() * part), round(at.y() * part))

        self.assertEqual(color(y[40] + 0.6).name(), "#ff0000")
        self.assertEqual(color(y[40] - 0.6).name(), "#ff0000")
        self.assertNotEqual(color(y[40] + 0.95).name(), "#ff0000")

    def test_not_of_a_slope(self) -> None:
        window, _dialog, options = self.options()
        take(options.kinds["y"], "percent")
        self.type_value(options, "y", "10")
        self.assertTrue(window.curve._errors.isVisible())
        for shown in ("Derivative", "Fourier Transform (FFT)"):
            show_as(window.plot_widget.getPlotItem(), shown)
            self.assertFalse(window.curve._errors.isVisible(), shown)
        show_as(window.plot_widget.getPlotItem(), "Data")
        self.assertTrue(window.curve._errors.isVisible())

    def test_color_automatic_and_chosen(self) -> None:
        window, _dialog, options = self.options()
        take(options.kinds["y"], "percent")
        tick(options.chk_shading)
        self.assertIn("30 %", options.btn_color.text())
        self.assertFalse(options.btn_automatic.isEnabled())
        picked = QColor("#123456")
        picked.setAlphaF(0.5)
        with patch.object(QColorDialog, "getColor", return_value=picked):
            QTest.mouseClick(options.btn_color, LEFT)
        self.assertEqual(options.btn_color.text(), "#123456, 50 %")
        QTest.mouseClick(options.btn_automatic, LEFT)
        self.assertEqual(window._profile_graph_style_for_target("main").error_bars.color, "")

    def test_the_constant_is_as_the_axis_counts(self) -> None:
        window, _dialog, options = self.options()
        window.plot_widget.getPlotItem().getAxis("left").setScale(4.0)
        take(options.kinds["y"], "constant")
        self.type_value(options, "y", "2")
        self.assertEqual(window._profile_graph_style_for_target("main").error_bars.y.value, 0.5)

    def test_a_removed_tick_keeps_what_was_chosen(self) -> None:
        window, dialog, options = self.options()
        take(options.kinds["y"], "percent")
        options.close()
        tick(dialog.chk_errors)
        self.assertFalse(window.curve._errors.isVisible() or dialog.btn_errors.isEnabled())
        tick(dialog.chk_errors)
        self.assertTrue(window.curve._errors.isVisible())
        self.assertFalse(options.isVisible())


class DatasetTests(CurveGraphCase):
    def with_errors(self):
        data, errors = self.curve("Fe"), self.curve("Fe_error", y=np.full(61, 0.2))
        self.curve("short", x=np.linspace(0.0, 1.0, 7))
        window = self.graph(data)
        QTest.mouseClick(window.btn_style, LEFT)
        settle(20)
        tick(window.curves_dialog.chk_errors)
        options = window.curves_dialog._errors
        take(options.kinds["y"], "dataset")
        return data, errors, window, options

    def test_offered_chosen_changed_and_gone(self) -> None:
        data, errors, window, options = self.with_errors()
        plus, minus = options.datasets["y", "plus"], options.datasets["y", "minus"]
        self.assertEqual([plus.itemText(number) for number in range(plus.count())], ["None", "Fe", "Fe_error"])
        self.assertEqual(minus.currentText(), "Same as plus")
        take(plus, errors.item_id)
        y = data.profile.values
        np.testing.assert_allclose(window.curve.error_ends().along_y, (y - 0.2, y + 0.2))
        self.assertFalse(window.place_note.isVisible())
        take(minus, "")
        low, high = window.curve.error_ends().along_y
        self.assertIsNone(low)
        np.testing.assert_allclose(high, y + 0.2)
        # The dataset changes, by a line of the console as elsewhere.
        errors.profile = errors.profile * 2.0
        self.window._refresh_views_of_item(errors)
        np.testing.assert_allclose(window.curve.error_ends().along_y[1], y + 0.4)
        errors.profile = errors.profile[:30]
        self.window._refresh_views_of_item(errors)
        self.assertIsNone(window.curve.error_ends().along_y)
        self.assertEqual(
            window.place_note.text(), "Error bars of Fe are not drawn: their dataset has another number of points."
        )
        self.window.experiment.remove(errors.item_id)
        self.window._refresh_browser()
        self.assertEqual(window.place_note.text(), "Error bars of Fe are not drawn: their dataset is no longer here.")
        self.assertEqual(plus.currentText(), "(does not fit any more)")

    def test_in_the_unit_of_the_curve(self) -> None:
        data, errors, window, options = self.with_errors()
        take(options.kinds["x"], "dataset")
        errors.profile = (errors.profile * 1000.0).assign_attrs(units="meV")
        take(options.datasets["x", "plus"], errors.item_id)
        x = data.profile.energy.values
        np.testing.assert_allclose(window.curve.error_ends().along_x, (x - 0.2, x + 0.2))

    def test_clean_up_keeps_a_dataset_with_the_errors_of_an_open_graph(self) -> None:
        _data, errors, window, options = self.with_errors()
        self.assertFalse(self.window._dataset_displayed(errors.item_id))
        take(options.datasets["y", "plus"], errors.item_id)
        self.assertTrue(self.window._dataset_displayed(errors.item_id))
        window.close()
        self.assertFalse(self.window._dataset_displayed(errors.item_id))

    def test_kept_in_a_saved_graph(self) -> None:
        _data, errors, window, options = self.with_errors()
        take(options.datasets["y", "plus"], errors.item_id)
        ends, state = window.curve.error_ends().along_y, window.profile_curve_style_state("main")
        window.curves_dialog.close()
        self.assertFalse(options.isVisible())  # it goes with its window
        self.save(window, "Mine")
        window.close()
        again = self.window.recreate_saved_graph("Mine")
        self.assertEqual(again.profile_curve_style_state("main"), state)
        np.testing.assert_allclose(again.curve.error_ends().along_y, ends)
        self.assertFalse(again.place_note.isVisible())


if __name__ == "__main__":
    unittest.main()
