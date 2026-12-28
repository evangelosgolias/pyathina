"""The menu Graph's own entries: Plot Y vs X…, Axes… and Legend."""

from __future__ import annotations

import weakref
from unittest.mock import patch

import numpy as np
import xarray as xr

from pyathina import app_profile_curves
from pyathina.models import ImageStack
from pyathina.operation_dialogs import ChoiceDialog
from pyathina.window_titles import OwnTitle
from tests.main_window_case import MainWindowTestCase
from tests.test_drawing_on_graphs import GraphsCase


class GraphMenuTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.front = None
        front = patch.object(self.window, "_front_window", lambda: self.front)
        front.start()
        self.addCleanup(front.stop)

    def curve(self, name: str, values) -> str:
        data = xr.DataArray(np.asarray(values, dtype=float), dims=("energy",), coords={"energy": np.arange(len(values))}, name=name)
        return self.window.experiment.add_profile(data, name=name, kind="Line").item_id

    def graph(self, item_id: str):
        self.window.display_experiment_item(item_id)
        [window] = self.window._saved_profile_viewers_for_item(item_id)
        return window

    def image(self):
        item_id = self.window.add_stack_to_experiment(ImageStack(np.random.default_rng(0).random((2, 12, 14)), name="image"))
        self.window.display_experiment_item(item_id)
        window = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, window)
        return window

    def entry(self, command_id: str):
        self.window.subject_menus["Graph"].aboutToShow.emit()
        return self.window.subject_actions[command_id]

    def test_axes_is_for_the_graph_or_image_in_front(self) -> None:
        self.assertFalse(self.entry("graph_axes").isEnabled())
        image, graph = self.image(), self.graph(self.curve("signal", [1, 3, 2]))
        for front, look in ((graph, graph.graph_look), (image, image.viewer.look)):
            self.front = front
            self.assertIsNone(look.dialog)
            self.assertTrue(self.entry("graph_axes").isEnabled())
            self.entry("graph_axes").trigger()
            self.assertTrue(look.dialog.isVisible())
            look.close_dialog()

    def test_a_figure_page_in_front_leaves_the_image_behind_it_alone(self) -> None:
        image = self.image()
        self.window.new_figure()
        [self.front] = self.window.figure_windows.values()
        self.assertFalse(self.entry("graph_axes").isEnabled())
        self.assertFalse(self.entry("graph_legend").isEnabled())
        self.assertIsNone(image.viewer.look.dialog)

    def test_legend_is_ticked_while_it_shows(self) -> None:
        image, graph = self.image(), self.graph(self.curve("signal", [1, 3, 2]))
        self.front = image
        self.assertFalse(self.entry("graph_legend").isEnabled())  # images have none
        self.assertFalse(self.entry("graph_legend").isChecked())
        self.front = graph
        action = self.entry("graph_legend")
        self.assertTrue(action.isEnabled())
        for _ in range(2):
            before = graph.graph_look.has_legend()
            self.assertEqual(self.entry("graph_legend").isChecked(), before)
            action.trigger()
            self.assertEqual(graph.graph_look.has_legend(), not before)
            self.assertEqual(self.entry("graph_legend").isChecked(), not before)

    def test_plot_y_vs_x_asks_which_is_y(self) -> None:
        ids = [self.curve("signal", [1, 3, 2]), self.curve("field", [5, 0, -5])]
        self.window._refresh_browser()
        chosen: list[str] = []
        with patch.object(self.window.workspace, "selected_item_ids", lambda: chosen):
            for chosen[:] in ([], ids[:1]):
                self.assertFalse(self.entry("plot_y_vs_x").isEnabled())
            chosen[:] = ids
            self.assertTrue(self.entry("plot_y_vs_x").isEnabled())
            for choice, name, xs, ys in ((0, "signal_vs_field", [5, 0, -5], [1, 3, 2]), (1, "field_vs_signal", [1, 3, 2], [5, 0, -5])):
                chosen[:] = ids
                with patch.object(app_profile_curves, "ask_choice", return_value=choice) as asked:
                    self.entry("plot_y_vs_x").trigger()
                self.assertEqual([text for text, _on in asked.call_args.args[3]], ["signal vs field", "field vs signal"])
                [made] = [item for item in self.window.experiment.items() if item.name == name]
                np.testing.assert_array_equal(made.profile.values, ys)
                np.testing.assert_array_equal(made.profile[made.profile.dims[0]].values, xs)
            count = len(self.window.experiment)
            chosen[:] = ids
            with patch.object(app_profile_curves, "ask_choice", return_value=None):  # Cancel
                self.entry("plot_y_vs_x").trigger()
            self.assertEqual(len(self.window.experiment), count)

    def test_names_are_asked_as_they_are(self) -> None:
        dialog = ChoiceDialog("Plot Y vs X", "Which?", [("Fe & Co vs field", True)])
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.buttons[0].text(), "Fe && Co vs field")  # (one & would mark the next letter)


class WhichWindowTests(GraphsCase):
    """Axes… and Legend are for the window Window Title… and Duplicate Graph
    are for."""

    def in_front(self, window) -> None:
        """(As the program notes it, whatever else comes to the front off
        screen.)"""
        front = patch.object(self.window, "_front_window", lambda: window)
        front.start()
        self.addCleanup(front.stop)
        if isinstance(window, OwnTitle):
            self.window._last_titled_window = weakref.ref(window)

    def entry(self, command_id: str):
        self.window.subject_menus["Graph"].aboutToShow.emit()
        return self.window.subject_actions[command_id]

    def test_every_graph(self) -> None:
        for make in (self.line, self.z, self.t, self.xps, self.plane, self.saved, self.overview):
            with self.subTest(graph=make.__name__):
                window = make()
                self.in_front(window)
                look = window.graph_look
                self.entry("graph_axes").trigger()
                self.assertTrue(look.dialog.isVisible())
                look.close_dialog()
                self.in_front(window)
                self.assertEqual(self.entry("graph_legend").isEnabled(), window is not self.window.line_slice_window)
                if self.entry("graph_legend").isEnabled():
                    before = look.has_legend()
                    self.entry("graph_legend").trigger()
                    self.assertEqual((look.has_legend(), self.entry("graph_legend").isChecked()), (not before, not before))

    def test_the_graph_behind_the_data_browser(self) -> None:
        window = self.saved()
        self.in_front(window)
        self.in_front(self.window)
        self.entry("graph_axes").trigger()
        self.assertIsNone(self.image.viewer.look.dialog)
        self.assertTrue(window.graph_look.dialog.isVisible())
        window.graph_look.close_dialog()

    def test_no_image_behind_a_tool_and_none_that_is_hidden(self) -> None:
        self.in_front(self.image)
        self.assertTrue(self.entry("graph_axes").isEnabled())
        self.window.open_slice_viewer([self.item_id])
        self.window.open_sum_rules()
        for tool in (self.window.slice_viewer_windows[self.item_id], self.window.sum_rules_window):
            self.in_front(tool)
            self.assertFalse(self.entry("graph_axes").isEnabled())
            self.assertFalse(self.entry("graph_legend").isEnabled())
            tool.close()
        self.in_front(self.window)
        self.assertTrue(self.entry("graph_axes").isEnabled())
        self.image.hide()  # another space
        self.assertFalse(self.entry("graph_axes").isEnabled())
