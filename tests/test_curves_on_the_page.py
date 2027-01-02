"""What the Curves window sets, on the figure page and in the files: the same
curves at the same numbers of the same axes as in the graph's window."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina import figure_files as files
from pyathina.error_bars import AxisErrors, ErrorBars
from pyathina.figure_clipboard import render_view
from pyathina.plot_options import curve_in_view
from pyathina.profile_style import CurvePlace
from tests.settled import differs, settle
from tests.test_curves_dialog import styled
from tests.test_figure_window import FigureTestCase

SHADED = ErrorBars(True, y=AxisErrors("percent", 10.0), shading=True)


def same(window, picture) -> str:
    """"" when its plot looks as the picture, to the pixel."""
    return differs(SimpleNamespace(grab=lambda: SimpleNamespace(toImage=lambda: render_view(window.plot_widget))), picture)


class CurvesCase(FigureTestCase):
    def dressed(self):
        """Everything that is new, in one graph."""
        window = self.graph("Fe", "Co", "Ni", "errors")
        self.errors = window._dropped_profiles[2]["item_id"]
        styled(window, "main", fill_enabled=True, place=CurvePlace(y_offset=500.0, y_multiplier=0.5), error_bars=SHADED)
        styled(
            window, "dropped:0", mode="bars", axis="right", layer=2, place=CurvePlace(x_offset=1.0, y_offset=-4.0),
            error_bars=ErrorBars(True, y=AxisErrors("dataset", plus=self.errors, minus=""), x=AxisErrors("constant", 0.2)),
        )
        styled(window, "dropped:1", mode="sticks", axis="right")
        styled(window, "dropped:2", mode="markers", symbol="s", opacity=0.5)
        window.graph_look.set_log("right", True)
        window.autoscale()
        settle(40)
        return window


class PageTests(CurvesCase):
    def test_each_curve_at_its_numbers_of_its_axis(self) -> None:
        window = self.dressed()
        figure = self.figure()
        [content] = figure.contents.values()
        self.assertEqual(list(content.axes), ["left", "right", "bottom"])
        for curve, target in zip(content.curves, window.curve_targets(), strict=True):
            item = window._profile_graph_curve_for_target(target)
            with self.subTest(target=target):
                self.assertEqual(curve.axis, window.axis_of(target))
                x, y = content._placed(curve, 300.0, 200.0)
                (x0, x1), (y0, y1) = window.view_of_curve(target).viewRange()
                seen = curve_in_view(item)
                np.testing.assert_allclose(x, (seen[0] - x0) / (x1 - x0) * 300.0, atol=1e-6)
                np.testing.assert_allclose(y, (y1 - seen[1]) / (y1 - y0) * 200.0, atol=1e-6)
        main, bars = content.curves[:2]
        self.assertEqual(main.zero, 500.0)  # the fill goes to the zero of the curve
        self.assertIsNone(bars.zero)  # (a log axis has none there)
        self.assertEqual(max(content.curves, key=lambda curve: curve.layer), bars)
        # Errors: from the values of the data, by hand.
        y = window.curve.getOriginalDataset()[1]
        low, high = main.errors["y"][2]
        np.testing.assert_allclose((low, high), (0.5 * 0.9 * y + 500.0, 0.5 * 1.1 * y + 500.0))
        _across, _start, (low, high) = bars.errors["y"]
        errors = self.window.experiment.get(self.errors).profile.values
        self.assertIsNone(low)
        np.testing.assert_allclose(high, np.log10(window._dropped_profiles[0]["y"] + errors - 4.0))

    def test_without_a_left_axis(self) -> None:
        window = self.graph("Fe", "Co")
        for target in window.curve_targets():
            styled(window, target, axis="right")
        figure = self.figure()
        [content] = figure.contents.values()
        self.assertEqual(list(content.axes), ["right", "bottom"])
        self.assertEqual(content.real["right"], "Intensity (counts)")
        [panel] = figure.laid.panels
        self.assertEqual(set(panel.drawn.numbers), {"right", "bottom"})
        self.assertGreater(panel.drawn.room[2], panel.drawn.room[0])

    def test_its_axis_window_and_title(self) -> None:
        window = self.graph("Fe", "Co")
        styled(window, "dropped:0", axis="right")
        figure = self.figure()
        [panel] = figure.laid.panels
        figure.open_axis_dialog(panel.panel.key, "right")
        axes = figure.axis_dialog.look
        self.assertEqual(axes.axis_names(), ["bottom", "left", "right"])
        axes.set("right", "title", "XMCD")
        axes.set_range("right", 0.0, 12000.0, False)
        settle(40)
        [content] = figure.contents.values()
        self.assertEqual(figure.laid.panels[0].drawn.said["right"], "Intensity (counts)")
        self.assertEqual((content.axes["right"].start, content.axes["right"].end), (12000.0, 0.0))
        self.assertNotEqual(content.axes["left"].start, 12000.0)

    def test_a_changed_dataset_of_errors_makes_the_panel_anew(self) -> None:
        self.dressed()
        figure = self.figure()
        [panel] = figure.page.panels()
        self.assertIn(self.errors, self.window._figure_ids(panel))

    def test_all_files_have_them(self) -> None:
        self.dressed()
        figure = self.figure()
        self.assertGreater(len(files.pdf_file(figure.laid)), 1000)
        self.assertIn(b"<path", files.svg_file(figure.laid))
        plain = files.bitmap(figure.laid, 150)
        self.assertFalse(plain.isNull())


class FilesTests(CurvesCase):
    def test_saved_opened_and_duplicated_it_is_the_same_graph(self) -> None:
        window = self.dressed()
        window.graph_look.set_title("Spectra")
        window.graph_look.set_legend(False)  # (the copies have other names)
        settle(20)

        def styles(graph) -> list[dict]:
            """(The datasets with errors have other ids.)"""
            found = [graph.profile_curve_style_state(target) for target in graph.curve_targets()]
            errors = [one.get("error_bars", {}).get("y", {}).pop("plus", "") for one in found]
            self.assertTrue(errors[1] in [entry["item_id"] for entry in graph._dropped_profiles])
            return found

        before = styles(window)
        ranges = window.plot_widget.getViewBox().viewRange(), window.right_axis.view.viewRange()
        picture = render_view(window.plot_widget)
        window.activateWindow()
        again = self.window.duplicate_graph()
        settle(60)
        self.assertIsNot(again, window)
        self.assertEqual(styles(again), before)
        self.assertEqual(again.plot_widget.size(), window.plot_widget.size())
        self.assertFalse(same(again, picture))
        again.close()
        self.save_and_open()
        settle(60)
        [opened] = self.window.saved_profile_windows.values()
        self.assertEqual(styles(opened), before)
        for one, other in zip((opened.plot_widget.getViewBox().viewRange(), opened.right_axis.view.viewRange()), ranges, strict=True):
            np.testing.assert_allclose(one, other, rtol=1e-6)
        ends = opened._dropped_profiles[0]["curve"].error_ends()
        self.assertIsNotNone(ends.along_y)  # its dataset has been found again
        self.assertFalse(opened.place_note.text().startswith("Error bars"))
        self.assertFalse(same(opened, picture))


if __name__ == "__main__":
    unittest.main()
