"""Numbers that came out wrong without a word, found by an independent review of
1.81.4: the same clicks in the windows."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from pyathina import plot_options
from pyathina.ui_features import ToastLabel
from tests.main_window_case import MainWindowTestCase
from tests.test_plot_options import GraphCase, drawn, options


class UnsavedChanges(MainWindowTestCase):
    def test_a_change_beside_the_axes_is_a_change(self) -> None:
        window = self.window
        profile = xr.DataArray(
            [1.0, 2.0, 3.0], dims="field",
            coords={"field": [-1.0, 0.0, 1.0], "temperature": ("field", [300.0, 290.0, 280.0], {"units": "K"}), "angle": 16.0},
        )
        item = window.script_session.add(profile, name="Fe")
        self.app.processEvents()
        window._mark_experiment_clean()
        self.assertFalse(window._experiment_has_unsaved_changes())
        for name in ("temperature", "angle", "field"):
            with self.subTest(name):
                curve = window.script_session.get(item, copy=False)
                old = curve.coords[name].copy(deep=True)
                curve.coords[name] = old + 5.0
                with patch.object(window, "_confirm_unsaved_experiment_changes", return_value=False) as ask:
                    self.assertFalse(window._confirm_replace_experiment_with_unsaved_changes("opening"))
                ask.assert_called_once()
                curve.coords[name] = old
                self.assertFalse(window._experiment_has_unsaved_changes())


class TransformOfALoop(GraphCase):
    def test_no_transform_of_a_curve_that_turns_back_and_a_word(self) -> None:
        for x in ([0.0, 1, 2, 3, 4, 3, 2, 1, 0], [0.0, 1, 2, 3, 4, 3, 2, 1, 0.5], [5.0] * 9):
            graph = self.saved(np.array(x), np.cos(np.arange(9.0)))
            box = options(graph).fftCheck
            box.show()
            QTest.mouseClick(box, Qt.MouseButton.LeftButton)
            self.assertTrue(box.isChecked())
            self.assertEqual([len(values) for values in drawn(graph)], [0, 0])
            said = [label.accessibleDescription() for label in graph.findChildren(ToastLabel)]
            self.assertEqual(said, [plot_options.NO_TRANSFORM])
            box.setChecked(False)
            np.testing.assert_array_equal(drawn(graph)[0], x)

    def test_a_live_graph_says_it_when_its_curve_goes(self) -> None:
        graph = self.z(np.arange(9.0), np.ones(9))
        options(graph).fftCheck.setChecked(True)
        self.assertEqual(graph.findChildren(ToastLabel), [])
        turned = np.array([0.0, 1, 2, 3, 4, 3, 2, 1, 0])
        with patch.object(plot_options, "say_in_window") as say:
            for height in (1.0, 2.0, 3.0):
                graph.curve.setData(turned, np.full(9, height))
            say.assert_called_once()
            graph.curve.setData(np.arange(9.0), np.ones(9))
            graph.curve.setData(turned, np.ones(9))
            self.assertEqual(say.call_count, 2)

    def test_a_missing_x_is_no_turn(self) -> None:
        x = np.arange(9.0)
        x[4] = np.nan
        graph = self.saved(x, np.ones(9))
        options(graph).fftCheck.setChecked(True)
        self.assertEqual(graph.findChildren(ToastLabel), [])


if __name__ == "__main__":
    unittest.main()
