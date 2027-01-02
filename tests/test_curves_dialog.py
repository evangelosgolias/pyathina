"""The Curves window and how it draws: modes, fill, opacity, offset and
multiplier. Whatever a curve looks like, the numbers of its data stay."""

from __future__ import annotations

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QColorDialog

from pyathina.curve_drawing import bar_ends, place_text
from pyathina.graph_dialogs import _curves_of
from pyathina.info_cursor import info_cursor_for
from pyathina.lineprofile import LineProfileWindow
from pyathina.plot_options import curve_drawn, curve_on_axes
from pyathina.profile_style import (
    AS_IT_IS,
    PROFILE_CURVE_STYLE_SETTINGS_KEY,
    CurvePlace,
    ProfileCurveStyle,
    load_profile_curve_style,
)
from pyathina.profileviewer import SavedProfileWindow
from tests.settled import settle
from tests.test_axis_dialog import CO, ENERGY, FE, GraphCase, double_click, graph_menu, on_screen

LEFT, CTRL = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier


def pick(dialog, number: int, keys=Qt.KeyboardModifier.NoModifier) -> None:
    """Click a curve of the list."""
    place = dialog.list.visualItemRect(dialog.list.item(number)).center()
    QTest.mouseClick(dialog.list.viewport(), LEFT, keys, place)
    settle(5)


def type_in(dialog, name: str, text: str) -> None:
    edit = dialog.edits[name]
    edit.setFocus()
    edit.selectAll()
    QTest.keyClick(edit, Qt.Key.Key_Delete)
    QTest.keyClicks(edit, text)
    settle(5)


def tick(box) -> None:
    QTest.mouseClick(box, LEFT, pos=QPoint(8, box.height() // 2))
    settle(5)


def take(box, value: str) -> None:
    """An entry of a list box, by the keyboard."""
    box.setFocus()
    QTest.keyClick(box, Qt.Key.Key_Home)
    for _ in range(box.findData(value)):
        QTest.keyClick(box, Qt.Key.Key_Down)
    settle(5)


def styled(window, target: str, **parts) -> None:
    window.set_curve_styles({target: replace(window._profile_graph_style_for_target(target), **parts)})


def drawn_at(window, target: str, x: float, y: float) -> QPointF:
    """Where numbers of the axes are in the scene."""
    log = window._profile_graph_curve_for_target(target).opts["logMode"]
    at = [float(np.log10(value)) if on else value for value, on in zip((x, y), log)]
    return window.plot_widget.getViewBox().mapViewToScene(QPointF(*at))


class CurvesCase(GraphCase):
    def setUp(self) -> None:
        super().setUp()
        app_settings().remove(PROFILE_CURVE_STYLE_SETTINGS_KEY)
        self.addCleanup(app_settings().remove, PROFILE_CURVE_STYLE_SETTINGS_KEY)

    def open(self, window=None):
        window = window or self.saved()
        QTest.mouseClick(window.btn_style, LEFT)
        settle(20)
        return window, window.curves_dialog


class DialogTests(CurvesCase):
    def test_the_window_as_drawn(self) -> None:
        window, dialog = self.open()
        self.assertTrue(dialog.isVisible())
        self.assertEqual([dialog.list.item(number).text() for number in range(2)], ["Fe_plus", "Co_plus"])
        self.assertEqual([curve.target for curve in dialog.chosen()], ["main"])
        self.assertEqual(
            [dialog.cmb_mode.itemText(number) for number in range(dialog.cmb_mode.count())],
            ["Lines between points", "Sticks to zero", "Markers", "Lines and markers", "Bars"],
        )
        self.assertEqual({name: edit.text() for name, edit in dialog.edits.items()},
                         {"x_offset": "0", "y_offset": "0", "x_multiplier": "1", "y_multiplier": "1"})
        self.assertEqual(dialog.windowTitle(), "Curves")

    def test_boxes_that_do_nothing_are_gray(self) -> None:
        _window, dialog = self.open()
        for mode, line, marker, fill in (
            ("sticks", True, False, False), ("markers", False, True, True), ("both", True, True, True),
            ("bars", True, False, True), ("lines", True, False, True),
        ):
            take(dialog.cmb_mode, mode)
            with self.subTest(mode=mode):
                self.assertEqual((dialog.spin_width.isEnabled(), dialog.cmb_line.isEnabled()), (line, line))
                self.assertEqual((dialog.spin_marker.isEnabled(), dialog.cmb_marker.isEnabled()), (marker, marker))
                self.assertEqual(dialog.chk_fill.isEnabled(), fill)
                self.assertFalse(dialog.btn_fill.isEnabled())
        tick(dialog.chk_fill)
        self.assertTrue(dialog.btn_fill.isEnabled() and dialog.spin_fill.isEnabled())

    def test_a_double_click_on_a_curve_opens_it_there(self) -> None:
        window = self.saved()
        styled(window, "dropped:0", place=CurvePlace(y_offset=0.4, y_multiplier=1.5))
        window.autoscale()
        settle(20)
        double_click(window.graph_look, drawn_at(window, "dropped:0", ENERGY[90], 1.5 * CO[90] + 0.4))
        self.assertEqual([curve.target for curve in window.curves_dialog.chosen()], ["dropped:0"])
        self.assertEqual(window.curves_dialog.edits["y_offset"].text(), "0.4")

    def test_the_entry_of_the_right_click_menu(self) -> None:
        window = self.saved()
        menu = graph_menu(window.graph_look)
        entry = next(action for action in menu.actions() if action.text() == "Curves…")
        QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(entry).center())
        settle(20)
        self.assertTrue(window.curves_dialog.isVisible())

    def test_a_change_is_for_all_that_are_selected_and_only_that_change(self) -> None:
        window, dialog = self.open()
        styled(window, "dropped:0", width=3.0)
        pick(dialog, 1, CTRL)
        self.assertEqual(len(dialog.chosen()), 2)
        type_in(dialog, "y_offset", "0.25")
        take(dialog.cmb_line, "dash")
        main, added = (window._profile_graph_style_for_target(target) for target in ("main", "dropped:0"))
        self.assertEqual((main.place.y_offset, added.place.y_offset), (0.25, 0.25))
        self.assertEqual((main.line_style, added.line_style), ("dash", "dash"))
        self.assertEqual(added.width, 3.0)
        self.assertNotEqual(main.width, 3.0)
        self.assertNotEqual(main.color, added.color)

    def test_a_box_keeps_what_is_being_typed(self) -> None:
        window, dialog = self.open()
        type_in(dialog, "y_offset", "-0.")
        self.assertEqual(dialog.edits["y_offset"].text(), "-0.")
        QTest.keyClicks(dialog.edits["y_offset"], "50")
        self.assertEqual(window.curve.place.y_offset, -0.5)
        QTest.keyClick(dialog.edits["y_offset"], Qt.Key.Key_Tab)
        self.assertEqual(dialog.edits["y_offset"].text(), "-0.5")

    def test_a_multiplier_of_0_is_none(self) -> None:
        window, dialog = self.open()
        type_in(dialog, "y_multiplier", "4")
        self.assertEqual(window.curve.place, CurvePlace(y_multiplier=4.0))
        type_in(dialog, "y_multiplier", "0")
        self.assertEqual(window.curve.place, AS_IT_IS)
        QTest.keyClick(dialog.edits["y_multiplier"], Qt.Key.Key_Tab)
        self.assertEqual(dialog.edits["y_multiplier"].text(), "1")

    def test_color_and_opacity_in_one_dialog(self) -> None:
        window, dialog = self.open()
        start = window._profile_graph_style_for_target("main").color
        picked = QColor("#c02040")
        picked.setAlphaF(0.4)
        with patch.object(QColorDialog, "getColor", return_value=picked) as ask:
            QTest.mouseClick(dialog.btn_color, LEFT)
        self.assertIn(QColorDialog.ColorDialogOption.ShowAlphaChannel, ask.call_args.args)
        style = window._profile_graph_style_for_target("main")
        self.assertEqual((style.color, style.opacity), ("#c02040", 0.4))
        self.assertAlmostEqual(window.curve.opts["pen"].color().alphaF(), 0.4, delta=0.01)
        self.assertEqual(dialog.spin_opacity.value(), 40)
        # Only the opacity: a color that follows the look stays one.
        window.set_curve_styles({"main": replace(style, color=start, opacity=1.0)})
        with patch.object(QColorDialog, "getColor") as ask:
            def same(color, *_args):
                color = QColor(color)
                color.setAlphaF(0.7)
                return color
            ask.side_effect = same
            QTest.mouseClick(dialog.btn_color, LEFT)
        style = window._profile_graph_style_for_target("main")
        self.assertEqual((style.color, style.opacity), (start, 0.7))

    def test_hidden_curves_stay_in_the_list(self) -> None:
        window, dialog = self.open()
        names = [name for name, _x, _y in _curves_of(window.plot_widget.getPlotItem())]
        tick(dialog.chk_show)
        self.assertFalse(window.curve.isVisible())
        self.assertEqual(dialog.list.count(), 2)
        self.assertEqual([name for name, _x, _y in _curves_of(window.plot_widget.getPlotItem())], names[1:])
        window.autoscale()
        low, high = window.plot_widget.getViewBox().viewRange()[1]
        self.assertLess(high, 1.7)  # (Fe goes to 2)
        tick(dialog.chk_show)
        self.assertTrue(window.curve.isVisible())

    def test_automatic_keeps_the_place(self) -> None:
        window, dialog = self.open()
        usual = window._profile_graph_style_for_target("main")
        place = CurvePlace(1.0, 2.0, 3.0, 4.0)
        styled(window, "main", width=7.0, symbol="t", color="#123456", place=place)
        QTest.mouseClick(dialog.btn_automatic, LEFT)
        self.assertEqual(window._profile_graph_style_for_target("main"), replace(usual, place=place))

    def test_save_default_leaves_the_place_out(self) -> None:
        window, dialog = self.open()
        styled(window, "main", width=4.0, mode="bars", place=CurvePlace(y_offset=2.0))
        QTest.mouseClick(dialog.btn_default, LEFT)
        kept = load_profile_curve_style()
        self.assertEqual((kept.width, kept.mode, kept.place), (4.0, "bars", AS_IT_IS))

    def test_offsets_of_a_scaled_line_are_in_the_units_of_the_axis(self) -> None:
        window = self.line()
        window.plot_widget.getPlotItem().getAxis("bottom").setScale(0.5)
        _window, dialog = self.open(window)
        type_in(dialog, "x_offset", "3")
        self.assertEqual(window.curve.place.x_offset, 6.0)
        self.assertIn("moved right by 3;", window.place_note.text())


class DrawnTests(CurvesCase):
    """Old records, bars, sticks, and the one formula."""

    def test_old_records_are_what_they_were(self) -> None:
        for symbol, mode in (("none", "lines"), ("o", "both")):
            old = {"color": "#112233", "width": 2.0, "line_style": "dash", "symbol": symbol, "symbol_size": 8.0}
            style = ProfileCurveStyle.from_dict(old)
            self.assertEqual(style.mode, mode)
            again = style.to_dict()
            self.assertEqual({key: again[key] for key in old}, old)
            self.assertFalse({"mode", "axis", "place"} & again.keys())
        for broken in ({"mode": "pie"}, {"mode": 3}, {"place": "up"}, {"place": {"y_offset": "x", "y_multiplier": float("nan")}}, {"axis": "top"}):
            style = ProfileCurveStyle.from_dict(broken)
            self.assertEqual((style.mode, style.axis, style.place), ("lines", "", AS_IT_IS))
        full = ProfileCurveStyle(mode="bars", place=CurvePlace(1.0, -2.0, 3.0, 0.5)).normalized()
        self.assertEqual(ProfileCurveStyle.from_dict(full.to_dict()), full)

    def test_bars_go_to_the_next_point(self) -> None:
        for x, right in (
            ([0.0, 1.0, 3.0], [1.0, 3.0, 5.0]), ([3.0, 1.0, 0.5], [1.0, 0.5, 0.0]), ([2.0], [2.0]), ([], []),
        ):
            left, ends = bar_ends(np.array(x))
            np.testing.assert_allclose(left, x)
            np.testing.assert_allclose(ends, right)

    def test_autoscale_has_bars_to_their_ends_and_zero(self) -> None:
        window = self.shown(SavedProfileWindow(
            "a", "a", np.array([1.0, 2.0, 4.0]), np.array([5.0, 6.0, 7.0]), x_label="x", y_label="y", profile_type="t", source_name="a",
        ))
        for mode, across, up in (("bars", (1.0, 6.0), (0.0, 7.0)), ("sticks", (1.0, 4.0), (0.0, 7.0)), ("markers", (1.0, 4.0), (5.0, 7.0))):
            styled(window, "main", mode=mode)
            window.autoscale()
            settle(20)
            (left, right), (low, high) = window.plot_widget.getViewBox().viewRange()
            with self.subTest(mode=mode):
                for end, want, size in ((left, across[0], 5), (right, across[1], 5), (low, up[0], 7), (high, up[1], 7)):
                    self.assertAlmostEqual(end, want, delta=0.12 * size)
                self.assertTrue(left <= across[0] and right >= across[1] and low <= up[0] and high >= up[1])

    def test_a_bar_is_painted_where_it_stands(self) -> None:
        window = self.shown(SavedProfileWindow(
            "a", "a", np.array([4.0, 2.0, 1.0]), np.array([5.0, -6.0, 7.0]), x_label="x", y_label="y", profile_type="t", source_name="a",
        ))
        styled(window, "main", mode="bars", color="#ff0000", fill_enabled=True, fill_color="#00ff00", fill_opacity=1.0, place=CurvePlace(y_offset=1.0))
        window.autoscale()
        settle(20)
        picture = window.plot_widget.grab().toImage()
        ratio = picture.devicePixelRatio()

        def color(x: float, y: float) -> str:
            at = on_screen(window.graph_look, drawn_at(window, "main", x, y))
            return QColor(picture.pixel(round(at.x() * ratio), round(at.y() * ratio))).name()

        for x, y, green in ((3.0, 3.0, True), (3.0, 7.0, False), (1.5, -3.0, True), (1.5, 3.0, False), (0.5, 4.0, True), (3.0, 0.5, False)):
            with self.subTest(x=x, y=y):
                self.assertEqual(color(x, y) == "#00ff00", green)

    def test_a_fill_on_a_log_axis_goes_to_the_bottom(self) -> None:
        """It stopped at 1, which a log axis has as 0."""
        window = self.shown(SavedProfileWindow(
            "a", "a", np.arange(1.0, 6.0), np.array([20.0, 30.0, 50.0, 30.0, 20.0]), x_label="x", y_label="y", profile_type="t", source_name="a",
        ))
        styled(window, "main", fill_enabled=True, fill_color="#00ff00", fill_opacity=1.0)
        window.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
        window.autoscale()
        settle(20)
        low, high = window.plot_widget.getViewBox().viewRange()[1]
        self.assertGreater(low, 1.0)
        self.assertLess(high, 2.0)

    def test_the_legend_shows_the_curve_as_it_is_drawn(self) -> None:
        """A fill was a triangle in the thick line of the curve, and a curve of
        markers alone had a line."""
        window = self.saved()
        styled(window, "main", color="#ff0000", width=2.0, fill_color="#0000ff", fill_opacity=1.0)
        sample = window.graph_look.legend.items[0][0]

        def column(x: int) -> str:
            """From the top to the bottom of the sample: r for the line, b for
            the fill, and a point."""
            picture = QImage(20, 22, QImage.Format.Format_ARGB32)
            picture.fill(0)
            painter = QPainter(picture)
            sample.paint(painter)
            painter.end()
            colors = [picture.pixelColor(x, y) for y in range(22)]
            return "".join("." if color.alpha() < 200 else "r" if color.red() > color.blue() else "b" for color in colors)

        line = column(2).strip(".")
        self.assertEqual(set(line), {"r"})
        styled(window, "main", fill_enabled=True)
        self.assertRegex(column(2), r"^\.+r{1,3}b{4,8}\.+$")
        styled(window, "main", fill_enabled=False, mode="markers", symbol="o")
        self.assertEqual(column(1).strip("."), "")
        self.assertIn("r", column(10))
        for mode in ("sticks", "bars"):
            styled(window, "main", mode=mode, symbol="none")
            self.assertGreater(max(column(x).count("r") for x in range(20)), 9, mode)

    def test_drawn_is_multiplier_times_data_plus_offset(self) -> None:
        rng = np.random.default_rng(4)
        for turn in range(24):
            n = int(rng.integers(3, 40))
            x, y = np.sort(rng.uniform(1.0, 50.0, n)), rng.uniform(0.5, 9.0, n)
            if turn % 3 == 1:
                x = x[::-1]
            if turn % 4 == 2:
                y[rng.integers(0, n)] = np.nan
            logs = bool(turn % 5 == 3), bool(turn % 5 in (3, 4))
            place = CurvePlace(
                float(rng.uniform(0, 5)), float(rng.uniform(0, 5)), float(rng.uniform(0.5, 3)), float(rng.uniform(0.5, 9)),
            )
            window = self.shown(SavedProfileWindow("a", "a", x, y, x_label="x", y_label="y", profile_type="t", source_name="a"))
            window.add_dropped_profile("b", "b", x, 2.0 * y)
            ctrl = window.plot_widget.getPlotItem().ctrl
            ctrl.logXCheck.setChecked(logs[0])
            ctrl.logYCheck.setChecked(logs[1])
            before = window.profile_values_text(), [curve_drawn(window._profile_graph_curve_for_target(one)) for one in window.curve_targets()]
            for target, height in (("main", 1.0), ("dropped:0", 2.0)):
                styled(window, target, place=place, mode=("", "markers", "sticks", "bars")[turn % 4])
                curve = window._profile_graph_curve_for_target(target)
                want = place.x_multiplier * x + place.x_offset, place.y_multiplier * height * y + place.y_offset
                with self.subTest(turn=turn, target=target):
                    for got, wanted in zip(curve_on_axes(curve), want):
                        np.testing.assert_allclose(got, wanted, rtol=1e-12)
                    for got, wanted, log in zip(curve.getData(), want, logs):
                        seen = np.isfinite(got)
                        np.testing.assert_allclose(got[seen], (np.log10(wanted) if log else wanted)[seen], rtol=1e-9)
            window.autoscale()
            settle(5)
            ranges = window.plot_widget.getViewBox().viewRange()
            for target in window.curve_targets():
                gx, gy = window._profile_graph_curve_for_target(target).getData()
                there = np.isfinite(gx) & np.isfinite(gy)
                for got, (low, high) in zip((gx[there], gy[there]), ranges):
                    self.assertTrue(got.min() >= low - 1e-9 and got.max() <= high + 1e-9)
            # The data, wherever they are read.
            self.assertEqual(window.profile_values_text(), before[0])
            for target, old in zip(window.curve_targets(), before[1]):
                for got, wanted in zip(curve_drawn(window._profile_graph_curve_for_target(target)), old):
                    np.testing.assert_array_equal(got, wanted)
            for (_name, gx, gy), height in zip(_curves_of(window.plot_widget.getPlotItem()), (1.0, 2.0)):
                np.testing.assert_array_equal(gx, x)
                np.testing.assert_array_equal(gy, height * y)

    def test_the_line_of_text(self) -> None:
        window = self.saved()
        self.assertFalse(window.place_note.isVisible())
        styled(window, "dropped:0", place=CurvePlace(y_multiplier=10.0, y_offset=0.2))
        self.assertEqual(window.place_note.text(), "Co_plus is drawn ×10, moved up by 0.2; cursors on it and exports give its data, Measure the axes.")
        self.assertTrue(window.place_note.isVisible())
        styled(window, "main", place=CurvePlace(x_offset=-1.0))
        self.assertEqual(window.place_note.text(), "Fe_plus, Co_plus are drawn moved or multiplied; cursors on them and exports give their data, Measure the axes.")
        window.show_curves(["dropped:0"], False)
        self.assertEqual(window.place_note.text(), "Fe_plus is drawn moved left by 1; cursors on it and exports give its data, Measure the axes.")
        window.graph_look.turn_x(True)
        self.assertIn("moved right by 1", window.place_note.text())
        styled(window, "main", place=AS_IT_IS)
        self.assertFalse(window.place_note.isVisible())

    def test_place_in_words(self) -> None:
        for place, scales, want in (
            (CurvePlace(y_multiplier=2.5), (1.0, 1.0), "×2.5"),
            (CurvePlace(x_multiplier=-1.0), (1.0, 1.0), "along x ×-1"),
            (CurvePlace(x_offset=4.0, y_offset=-3.0), (0.5, 1.0), "moved down by 3 and right by 2"),
        ):
            self.assertEqual(place_text(place, scales, False, False), want)


class NumbersTests(CurvesCase):
    """Cursors, regions and the rest read the data of a curve that is drawn
    elsewhere."""

    def test_the_cursor_is_on_the_curve_and_reads_the_data(self) -> None:
        window = self.saved()
        place = CurvePlace(x_offset=1.5, y_offset=0.7, x_multiplier=1.0, y_multiplier=3.0)
        styled(window, "main", place=place)
        window.autoscale()
        info = info_cursor_for(window)
        info.toggle()
        settle(20)
        cursor = info.cursors.cursors["A"]
        number = cursor.point
        at = cursor.target.pos()
        self.assertAlmostEqual(at.x(), ENERGY[number] + 1.5)
        self.assertAlmostEqual(at.y(), 3.0 * FE[number] + 0.7)
        numbers = [value for value in cursor.values().values() if isinstance(value, float)]
        self.assertTrue(any(np.isclose(value, ENERGY[number]) for value in numbers), numbers)
        self.assertTrue(any(np.isclose(value, FE[number]) for value in numbers), numbers)
        self.assertFalse(any(np.isclose(value, 3.0 * FE[number] + 0.7) for value in numbers))

    def test_measure_reads_the_axes_and_the_line_says_so(self) -> None:
        """Its two crosshairs stand on no curve."""
        window = self.saved()
        window.btn_measure.click()
        before = window.measurement_label.text()
        styled(window, "main", place=CurvePlace(y_multiplier=10.0))
        window._redraw_measurement()
        self.assertEqual(window.measurement_label.text(), before)
        self.assertTrue(window.place_note.text().endswith("Measure the axes."))

    def test_a_region_over_the_peak_is_that_of_its_data(self) -> None:
        results = []
        for place in (AS_IT_IS, CurvePlace(x_offset=10.0, x_multiplier=2.0, y_multiplier=5.0)):
            window = self.z()
            styled(window, "main", place=place)
            bar = window.operations_bar
            ends = [place.x_multiplier * end + place.x_offset for end in (704.0, 712.0)]
            bar._start_normalization("max")
            bar._region.setRegion(ends)
            got = []
            bar.result_ready.connect(lambda x, y, *_rest: got.append((np.array(x), np.array(y))))
            bar._apply_normalization()
            results.append(got[-1])
        for one, other in zip(*results):
            np.testing.assert_allclose(one, other)

    def test_the_lines_of_a_line_profile_follow_its_curve(self) -> None:
        window = self.shown(LineProfileWindow())
        x = np.arange(20.0)
        window.set_profile(x, x**2, 0.0, "a", ((0.0, 0.0), (19.0, 0.0)), 1, x_label="distance (px)")
        styled(window, "main", place=CurvePlace(y_offset=50.0))
        window.autoscale()
        _low, high = window.plot_widget.getViewBox().viewRange()[1]
        self.assertGreaterEqual(high, 411.0)


if __name__ == "__main__":
    unittest.main()
