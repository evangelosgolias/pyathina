"""Graph > New Figure in the program: panels follow their windows, nothing the
user made is lost, and the page shows what the windows show."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QImage, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QStyle, QStyleOptionViewItem

from pyathina import command_search, journals, theme
from pyathina.app_figures import names_of_options, quantity_of
from pyathina.arrow_map import ArrowMapSettings
from pyathina.band_sharpen import sharpen_stack
from pyathina.experiment import FIGURES_METADATA_KEY, Experiment
from pyathina.export_dialogs import ExportFigureDialog
from pyathina.figure_export import qimage_rgb_array, resampled
from pyathina.figure_files import svg_file
from pyathina.figure_page import Row, page_from
from pyathina.figure_panels import ImagePanel
from pyathina.figure_window import FigureNameDialog, JournalDialog, same_look, typed_length
from pyathina.igor_io import load_browsable_experiment
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    detect_image_edges,
    fft_magnitude_stack,
    normalize_stack_by_image,
    threshold_image_stack,
)
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase, set_scaling


def stack_of(data, *, name="scan", unit="µm", step=0.1, **attrs) -> ImageStack:
    data = np.asarray(data, dtype=np.float32)
    data = data if data.ndim >= 3 else data[None]
    dims = ("t", "z", "y", "x")[-data.ndim :]
    coords = {axis: np.arange(size, dtype=float) * (step if axis in "xy" else 1.0) for axis, size in zip(dims, data.shape)}
    array = xr.DataArray(data, dims=dims, coords=coords, attrs=attrs)
    for axis in "xy":
        array.coords[axis].attrs.update(long_name=axis, units=unit)
    return ImageStack.from_xarray(array, name=name)


def spectrum(name: str, height: float = 1.0) -> xr.DataArray:
    x = np.linspace(700.0, 730.0, 121)
    array = xr.DataArray(
        height * (1000.0 + 3000.0 * np.exp(-((x - 708.0) ** 2))), dims=("x",), coords={"x": x}, name=name,
        attrs={"long_name": "Intensity", "units": "counts"},
    )
    array.coords["x"].attrs.update(long_name="Photon energy", units="eV")
    return array


class FigureTestCase(MainWindowTestCase):
    CLEAR_SETTINGS = ("figure", "export")

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.rng = np.random.default_rng(5)
        # (A click of another test can leave the button down for Qt.)
        up = patch.object(QApplication, "mouseButtons", return_value=Qt.MouseButton.NoButton)
        up.start()
        self.addCleanup(up.stop)

    def image(self, name="scan", data=None, place=(0, 0), **kwargs):
        data = self.rng.random((24, 24)) if data is None else data
        item = self.window.experiment.add_stack(stack_of(data, name=name, **kwargs), name=name)
        self.window._refresh_browser()
        window = self.window.display_experiment_item(item.item_id)
        window.resize(520, 520)
        window.move(*place)
        self.app.processEvents()
        window._finish_display_restore()
        return window

    def graph(self, *names, place=(0, 0)):
        items = [self.window.experiment.add_profile(spectrum(name, 1.0 + n), name=name, kind="Text spectrum") for n, name in enumerate(names)]
        window = self.window.display_saved_profile(items[0])
        self.window._add_dropped_profiles(window, [item.item_id for item in items[1:]])
        window.resize(640, 440)
        window.move(*place)
        self.app.processEvents()
        return window

    def item_of(self, window):
        return self.window.experiment.get(window.item_id)

    def figure(self):
        figure = self.window.new_figure()
        self.app.processEvents()
        return figure

    def kept(self, figure) -> dict:
        return self.window.experiment.get_figure(figure.figure_id).record

    def save_and_open(self) -> None:
        path = self.folder / "experiment.h5"
        self.assertTrue(self.window.save_experiment_file(path))
        self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))


class NewFigureTests(FigureTestCase):
    def test_the_open_windows_are_on_the_page_as_they_lie_on_the_screen(self) -> None:
        a, b = self.image("a", place=(0, 0)), self.image("b", place=(560, 0))
        c, d = self.image("c", place=(0, 600)), self.graph("C+", "C-", place=(560, 600))
        figure = self.figure()
        self.assertEqual(figure.windowTitle(), "Figure 1")
        self.assertEqual([[len(cell) for cell in row.cells] for row in figure.page.rows], [[1, 1], [1, 1]])
        self.assertEqual([panel.item_id for panel in figure.page.panels()], [one.item_id for one in (a, b, c, d)])
        self.assertEqual([one.letter for one in figure.laid.panels], ["(a)", "(b)", "(c)", "(d)"])
        for panel, window in zip(figure.page.panels(), (a, b, c, d)):
            self.assertIs(figure.followed(panel.key), window)
        self.assertTrue(figure.facts.text().startswith("86 × "), figure.facts.text())
        self.assertTrue(figure.facts.text().endswith("text 8 pt. Fits Physical Review."), figure.facts.text())
        self.assertFalse(figure.can_undo())
        graph = figure.laid.panels[3]
        self.assertEqual(graph.drawn.said["left"], "Intensity (counts)")
        self.assertEqual(graph.drawn.said["bottom"], "Photon energy (eV)")
        self.assertTrue(graph.choices.legend)
        self.assertEqual({graph.drawn.said[key] for key in graph.drawn.said if key.startswith("curve")}, {"C+", "C-"})

    def test_at_most_eight_those_used_last(self) -> None:
        windows = [self.image(f"w{n}", self.rng.random((8, 8))) for n in range(10)]
        self.window._panel_windows_used.clear()
        for window in windows[2:]:
            self.window._note_window_used(window)
        figure = self.figure()
        self.assertEqual({panel.name for panel in figure.page.panels()}, {f"w{n}" for n in range(2, 10)})

    def test_without_a_window_the_page_is_empty_and_says_what_to_do(self) -> None:
        figure = self.figure()
        self.assertEqual(figure.laid.panels, [])
        figure.grab()
        with patch.object(QMessageBox, "information") as told:
            self.assertFalse(figure.export_graphics())
        told.assert_called_once()
        self.assertFalse(figure.copy_figure())

    def test_no_hidden_window_stays_and_the_open_ones_are_as_before(self) -> None:
        image, graph = self.image(), self.graph("one", place=(600, 0))
        QTest.qWait(400)  # they come to rest
        before = [image.viewer.grab().toImage(), graph.plot_widget.grab().toImage()]
        known = {id(widget) for widget in QApplication.topLevelWidgets()}
        figure = self.figure()
        QTest.qWait(30)  # (the event loop deletes what was closed)
        new = [widget for widget in QApplication.topLevelWidgets() if id(widget) not in known and type(widget).__name__ in ("StackDisplayWindow", "SavedProfileWindow")]
        self.assertEqual(new, [])
        self.assertEqual([image.viewer.grab().toImage(), graph.plot_widget.grab().toImage()], before)
        self.assertEqual(len([w for _k, w in self.window._athina_windows()]), 4)
        self.assertIsNotNone(figure)

    def test_a_live_profile_is_saved_once_as_its_save_button_does(self) -> None:
        image = self.image("stack", self.rng.random((6, 16, 16)))
        self.window._set_active_window(image.item_id, image)
        image.show_roi(True)
        image.viewer.set_roi(0.2, 0.2, 0.8, 0.8)
        self.window.plot_z_profile()
        live = self.window.z_profile_window
        self.assertTrue(live.isVisible())
        count = len(self.window.experiment.items())
        figure = self.figure()
        self.assertEqual(len(self.window.experiment.items()), count + 1)
        panel = next(panel for panel in figure.page.panels() if panel.kind == "graph")
        saved = self.window.experiment.get(panel.item_id)
        np.testing.assert_allclose(saved.profile.values, live._y)
        self.assertEqual(figure.messages, {})
        figure.close()
        self.figure()  # the same curve: the same dataset
        self.assertEqual(len(self.window.experiment.items()), count + 1)

    def test_menus_search_and_keys(self) -> None:
        menu = self.window.subject_menus["Graph"]
        texts = [action.text() for action in menu.actions()]
        self.assertIn("New Figure", texts)
        self.assertEqual(texts[texts.index("New Figure") + 1], "Figures")
        entries = self.window._commands_to_search()
        for words in ("figure", "paper", "panels", "publication", "page layout", "layout", "panel letters", "new figure"):
            answer = command_search.find(words, [entry.search for entry in entries])
            best = min(answer.fitting, key=lambda one: (one.rank, one.more))
            self.assertEqual(entries[best.index].command_id, "new_figure", words)
        self.image()
        self.window.subject_actions["new_figure"].trigger()
        self.window.run_command("new_figure")
        self.assertEqual([figure.title for figure in self.window.experiment.figures()], ["Figure 1", "Figure 2"])
        self.window.figures_menu.aboutToShow.emit()
        self.assertEqual([action.text() for action in self.window.figures_menu.actions() if action.text()], ["Figure 1", "Figure 2", "Delete"])
        self.assertIn("Figure 2", [entry.label for entry in self.window._commands_to_search()])


class FollowingTests(FigureTestCase):
    def content(self, figure, number=0) -> ImagePanel:
        return figure.contents[figure.page.panels()[number].key]

    def test_a_panel_takes_the_new_look_and_undo_ends_that(self) -> None:
        image = self.image()
        figure = self.figure()
        panel = figure.page.panels()[0]
        before = self.content(figure).levels
        image.viewer.hist.setLevels(0.2, 0.4)
        self.assertTrue(self._wait_until(lambda: self.content(figure).levels == (0.2, 0.4)))  # by itself
        self.assertTrue(figure.can_undo())
        self.assertEqual(self.kept(figure)["rows"][0]["cells"][0][0]["look"]["display_state"]["levels"], [0.2, 0.4])
        figure.undo()
        self.assertEqual(self.content(figure).levels, before)
        self.assertIsNone(figure.followed(panel.key))
        image.viewer.hist.setLevels(0.3, 0.5)
        figure.look_again(at_once=True)
        self.assertEqual(self.content(figure).levels, before)
        figure.choose(panel.key)
        self.assertFalse(figure.lbl_kept.isHidden())  # and the window says so
        figure.show_window()  # a window of its own, that looks as the panel does
        own = figure.followed(panel.key)
        self.assertIsNot(own, image)
        self.assertTrue(figure.lbl_kept.isHidden())
        self.assertEqual(self.content(figure).levels, before)
        np.testing.assert_allclose(own.viewer.hist.getLevels(), before)
        self.assertEqual(image.viewer.hist.getLevels(), (0.3, 0.5))

    def test_a_panel_takes_new_levels_whatever_the_units(self) -> None:
        # 50 µm in nm, and currents in A: the levels were compared to within a
        # millionth of the axes, or 1e-12.
        for unit, step, first, then in (
            ("nm", 2000.0, (-0.05, 0.05), (-0.005, 0.005)),
            ("µm", 2.0, (-5e-13, 5e-13), (-1e-13, 1e-13)),
            ("µm", 2.0, (1e6, 1e6 + 2.0), (1e6, 1e6 + 1.0)),
        ):
            with self.subTest(unit=unit, first=first):
                data = np.linspace(*first, 24 * 24).reshape(24, 24)
                image = self.image("levels", data, unit=unit, step=step)
                image.viewer.hist.setLevels(*first)
                figure = self.figure()
                figure._timer.stop()
                [number] = [n for n, panel in enumerate(figure.page.panels()) if panel.item_id == image.item_id]
                image.viewer.hist.setLevels(*then)
                figure.look_again(at_once=True)
                np.testing.assert_allclose(self.content(figure, number).levels, then, rtol=1e-12)
                steps = len(figure._undo)
                figure.look_again(at_once=True)
                self.assertEqual(len(figure._undo), steps)
                figure.close()
                image.close()

    def test_what_counts_as_the_same_look(self) -> None:
        def image(area=(0.0, 5e4, 0.0, 5e4), levels=(-0.05, 0.05), width=2.0):
            return {"area": list(area), "display_state": {"levels": list(levels)}, "drawing": [{"width": width}]}

        def graph(x=(700.0, 730.0), y=(0.0, 1.0)):
            return {"view_range": [list(x), list(y)], "curves": []}

        # Rounding, also of an end at zero, is no change ...
        self.assertTrue(same_look(image(), image(area=(1e-9, 5e4, -1e-9, 5e4))))
        self.assertTrue(same_look(image(levels=(0.0, 1.0)), image(levels=(1e-17, 1.0))))
        self.assertTrue(same_look(graph(), graph(x=(700.0 + 1e-10, 730.0))))
        # ... and what can be seen is one, of every size and far from zero too.
        self.assertFalse(same_look(image(), image(levels=(-0.049, 0.05))))
        self.assertFalse(same_look(image(), image(width=2.04)))
        self.assertFalse(same_look(image(area=(0.0, 5e4, 0.0, 0.05)), image(area=(0.0, 5e4, 0.0, 0.04))))
        self.assertFalse(same_look(graph(y=(0.0, 5e-13)), graph(y=(0.0, 1e-13))))
        self.assertFalse(same_look(graph(x=(1.7e9, 1.7e9 + 100.0)), graph(x=(1.7e9, 1.7e9 + 50.0))))

    def test_two_layers_of_one_window(self) -> None:
        image = self.image("s", np.stack([np.full((12, 12), n / 6.0) for n in range(6)]))
        image.viewer.hist.setLevels(0.0, 1.0)
        image.set_frame(1)
        figure = self.figure()
        figure._timer.stop()
        image.set_frame(4)
        figure.look_again(at_once=True)
        figure.undo()
        figure.add_window(image)
        first, second = figure.page.panels()
        self.assertEqual([first.look["layer"], second.look["layer"]], [1, 4])
        figure.choose(first.key)
        figure.show_window()  # not the window that (b) follows
        self.assertEqual([panel.look["layer"] for panel in figure.page.panels()], [1, 4])
        self.assertIs(figure.followed(second.key), image)
        self.assertEqual(figure.followed(first.key).current_index, 1)

    def test_show_window_of_another_chunk_leaves_the_other_panel(self) -> None:
        image = self.image("4d", np.stack([np.full((1, 12, 12), value) for value in (0.0, 0.5, 1.0)]))
        item = self.item_of(image)
        image.viewer.hist.setLevels(0.0, 1.0)
        image.chk_lock_levels.setChecked(True)
        figure = self.figure()
        figure._timer.stop()
        self.window.set_item_chunk(item.item_id, 2)
        figure.look_again(at_once=True)
        figure.undo()
        figure.add_window(image)
        self.assertEqual([panel.look["chunk"] for panel in figure.page.panels()], [0, 2])
        figure.choose(figure.page.panels()[0].key)
        figure.show_window()  # all its windows go to chunk 0
        figure.look_again(at_once=True)
        self.assertEqual([panel.look["chunk"] for panel in figure.page.panels()], [0, 2])
        self.assertIsNone(figure.followed(figure.page.panels()[1].key))

    def test_layers_removed_under_a_followed_window(self) -> None:
        stack = stack_of(np.stack([np.full((12, 12), float(n)) for n in range(6)]), name="s")
        stack.data_array.coords["z"] = ("z", 700.0 + np.arange(6), {"units": "eV", "long_name": "Photon energy"})
        item = self.window.experiment.add_stack(ImageStack.from_xarray(stack.data_array, name="s"), name="s")
        image = self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        image._finish_display_restore()
        image.set_frame(3)
        image.viewer.hist.setLevels(0.0, 6.0)
        image.chk_lock_levels.setChecked(True)
        figure = self.figure()
        figure._timer.stop()
        self.assertIn("layer 3 (703 eV)", figure.about())
        self.window._set_active_window(image.item_id, image)
        with patch("pyathina.app_stack_editing.QInputDialog.getText", return_value=("0-1", True)):
            self.window.remove_active_images()
        figure.look_again(at_once=True)
        self.assertEqual((image.current_index, float(item.stack.z_coords[3])), (3, 705.0))
        self.assertAlmostEqual(self.content(figure)._pixels.pixelColor(3, 3).red(), 255 * 5 / 6, delta=2)
        self.assertIn("layer 3 (705 eV)", figure.about())
        image.close()  # from now on the panel finds the layer it showed
        self.app.processEvents()
        figure.look_again(at_once=True)
        self.window.experiment.update_stack(item.item_id, self._without(item, 1))
        figure.look_again(at_once=True)
        self.assertAlmostEqual(self.content(figure)._pixels.pixelColor(3, 3).red(), 255 * 5 / 6, delta=2)
        self.assertIn("layer 2 (705 eV)", figure.about())

    def test_undo_of_another_dataset_follows_again(self) -> None:
        first, _second = self.image("a"), self.image("b", place=(560, 0))
        figure = self.figure()
        key, other = [panel.key for panel in figure.page.panels()][0], figure.page.panels()[1].item_id
        figure.set_dataset(key, other)
        self.assertIsNone(figure.followed(key))
        figure.undo()
        self.assertIs(figure.followed(key), first)
        first.viewer.hist.setLevels(0.1, 0.2)
        figure.look_again(at_once=True)
        self.assertEqual(self.content(figure).levels, (0.1, 0.2))

    def test_a_live_graph_in_the_list(self) -> None:
        image = self.image("stack", self.rng.random((6, 16, 16)))
        self.window._set_active_window(image.item_id, image)
        image.show_roi(True)
        image.viewer.set_roi(0.2, 0.2, 0.8, 0.8)
        self.window.plot_z_profile()
        live = self.window.z_profile_window
        with patch("pyathina.figure_window.say_in_window") as said:
            figure = self.figure()
        name = next(panel.name for panel in figure.page.panels() if panel.kind == "graph")
        self.assertIn(f"saved as {name}", said.call_args.args[1])

        def row():
            figure.panel_list.refill()
            entries = figure.panel_list._entries
            return figure.panel_list.list.item(next(n for n, one in enumerate(entries) if one[0] == "window" and one[1] is live))

        self.assertEqual(row().checkState(), Qt.CheckState.Checked)
        self.assertTrue(row().text().endswith("(b)"))
        figure.add_window(live)
        self.assertEqual(len(figure.page.panels()), 2)
        # Also in a figure opened again.
        key = figure.figure_id
        figure.close()
        figure = self.window.open_figure(key)
        self.assertEqual(row().checkState(), Qt.CheckState.Checked)
        row().setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual([panel.kind for panel in figure.page.panels()], ["image"])

    def test_redo_follows_again_when_the_window_still_looks_so(self) -> None:
        image = self.image()
        figure = self.figure()
        image.viewer.plot.vb.setRange(rect=QRectF(0.5, 0.5, 1.0, 1.0), padding=0.0)
        figure.look_again(at_once=True)
        figure.undo()
        self.assertIsNone(figure.followed(figure.page.panels()[0].key))
        figure.redo()
        self.assertIs(figure.followed(figure.page.panels()[0].key), image)
        area = self.content(figure).area
        for value, wanted in zip(area.getRect(), (0.5, 0.5, 1.0, 1.0)):
            self.assertAlmostEqual(value, wanted)

    def looks_opened_again(self) -> list[tuple]:
        """The colors and layer of each panel, once the experiment is saved,
        opened again and its windows have come to rest."""
        self.save_and_open()
        [figure] = self.window.figure_windows.values()
        QTest.qWait(1300)
        figure.look_again(at_once=True)
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        contents = [figure.contents[panel.key] for panel in figure.page.panels()]
        return [(*map(float, content.levels), content.layer) for content in contents]

    def test_a_window_that_looked_different_when_the_figure_was_opened(self) -> None:
        # The panel took its colors once the experiment was opened again.
        image = self.image()
        image.viewer.hist.setLevels(0.1, 0.9)
        figure = self.figure()
        figure.close()
        image.viewer.hist.setLevels(0.4, 0.5)
        self.window.open_figure(figure.figure_id)
        self.assertEqual(self.looks_opened_again(), [(0.1, 0.9, 0)])

    def test_a_window_opened_since_the_panels_own_was_closed(self) -> None:
        # The panel took its colors and its layer in the same way.
        image = self.image(data=self.rng.random((3, 24, 24)))
        image.set_frame(1)
        image.viewer.hist.setLevels(0.1, 0.9)
        figure = self.figure()
        image.close()
        other = self.window.display_experiment_item(image.item_id)
        other.set_frame(2)
        other.viewer.hist.setLevels(0.4, 0.5)
        figure.look_again()
        self.assertEqual(self.looks_opened_again(), [(0.1, 0.9, 1)])

    def test_two_windows_of_an_image_and_the_first_is_closed(self) -> None:
        # The other one has its key then: both panels took the other's colors.
        first = self.image()
        second = self.window.display_experiment_item(first.item_id)
        first.viewer.hist.setLevels(0.1, 0.9)
        second.viewer.hist.setLevels(0.4, 0.5)
        figure = self.figure()
        followed = [figure.followed(panel.key) for panel in figure.page.panels()]
        first.close()
        looks = self.looks_opened_again()
        self.assertEqual(sorted(looks), [(0.1, 0.9, 0), (0.4, 0.5, 0)])
        [figure] = self.window.figure_windows.values()
        follows = [figure.followed(panel.key) is not None for panel in figure.page.panels()]
        self.assertEqual(follows, [window is second for window in followed])

    def test_nothing_is_taken_while_the_mouse_is_down_or_the_view_moves(self) -> None:
        image = self.image()
        figure = self.figure()
        figure._timer.stop()
        before = self.content(figure).levels
        image.viewer.hist.setLevels(0.1, 0.2)
        with patch.object(QApplication, "mouseButtons", return_value=Qt.MouseButton.LeftButton):
            figure.look_again()
            figure.look_again()
        self.assertEqual(self.content(figure).levels, before)
        figure.look_again()  # seen for the first time
        image.viewer.hist.setLevels(0.1, 0.3)
        figure.look_again()  # and it went on
        self.assertEqual(self.content(figure).levels, before)
        figure.look_again()
        self.assertEqual(self.content(figure).levels, (0.1, 0.3))
        self.assertEqual(len(figure._undo), 1)

    def test_the_curves_of_a_graph(self) -> None:
        graph = self.graph("C+", "C-")
        figure = self.figure()
        graph._profile_graph_set_target_color("main", "#00aa00")
        graph.plot_widget.getPlotItem().getViewBox().setRange(xRange=(705.0, 712.0), yRange=(0.0, 9000.0), padding=0.0)
        figure.look_again(at_once=True)
        content = figure.contents[figure.page.panels()[0].key]
        self.assertEqual(content.curves[0].style.color, "#00aa00")
        self.assertEqual((content.axes["bottom"].start, content.axes["bottom"].end), (705.0, 712.0))
        self.assertEqual((content.axes["left"].start, content.axes["left"].end), (9000.0, 0.0))
        x, y = graph._dropped_profiles[0]["curve"].getData()
        np.testing.assert_allclose(content.curves[1].y, y)
        graph.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
        graph.autoscale()
        figure.look_again(at_once=True)
        content = figure.contents[figure.page.panels()[0].key]
        np.testing.assert_allclose(content.curves[0].y, np.log10(self.item_of(graph).profile.values), rtol=1e-6)
        graph._set_dropped_profile_visible(0, False)
        figure.look_again(at_once=True)
        self.assertEqual(len(figure.contents[figure.page.panels()[0].key].curves), 1)

    def test_a_closed_window_leaves_the_panel_and_the_numbers_go_on(self) -> None:
        image = self.image("scan", np.zeros((16, 16)))
        image.viewer.hist.setLevels(0.0, 1.0)
        item = self.item_of(image)
        figure = self.figure()
        image.close()
        self.app.processEvents()
        figure.look_again(at_once=True)
        panel = figure.page.panels()[0]
        self.assertIsNone(figure.followed(panel.key))
        dark = qimage_rgb_array(figure.view.picture()).mean()
        self.window.experiment.update_stack(item.item_id, stack_of(np.ones((16, 16)), name="scan"))
        figure.look_again()
        self.assertEqual(self.content(figure).levels, (0.0, 1.0))  # the look stays
        self.assertGreater(qimage_rgb_array(figure.view.picture()).mean(), dark + 40)

    def test_an_item_renamed_and_a_graph_in_other_units(self) -> None:
        graph = self.graph("C+", "C-")
        item = self.item_of(graph)
        figure = self.figure()
        graph.close()
        self.app.processEvents()
        figure.look_again()
        profile = item.profile.copy(data=item.profile.values * 1000.0)
        item.profile = profile
        other = self.window.experiment.items()[1]
        other.profile = other.profile.copy(data=other.profile.values * 1000.0)
        self.window.experiment.rename_item(item.item_id, "left")
        figure.look_again()
        one = figure.laid.panels[0]
        self.assertEqual(one.drawn.notes, [])  # the curves are inside the axes, which showed all of them
        self.assertEqual(one.drawn.said[f"curve:{item.item_id}"], "left")

    def test_show_window_opens_one_that_looks_as_the_panel(self) -> None:
        image = self.image("scan", self.rng.random((4, 20, 20)))
        image.set_frame(2)
        image.viewer.hist.setLevels(0.25, 0.5)
        image.viewer.hist.gradient.loadPreset("viridis")
        image.viewer.plot.vb.setRange(rect=QRectF(0.4, 0.4, 1.0, 1.0), padding=0.0)
        image.viewer.drawing_layer.add_scale_bar(0.5)
        graph = self.graph("C+", "C-", place=(600, 0))
        graph.plot_widget.getPlotItem().getViewBox().setRange(xRange=(705.0, 712.0), yRange=(0.0, 9000.0), padding=0.0)
        figure = self.figure()
        picture = figure.view.picture()
        for window in (image, graph):
            window.close()
        self.app.processEvents()
        figure.look_again(at_once=True)
        for panel in figure.page.panels():
            figure.choose(panel.key)
            figure.show_window()
            window = figure.followed(panel.key)
            self.assertIsNotNone(window)
            self.assertTrue(window.isVisible())
            self.assertTrue(same_look(panel.look, self.window._figure_look(window)), panel.kind)
        QTest.qWait(400)
        figure._resting.clear()
        figure.look_again(at_once=True)
        self.assertEqual(len(figure._undo), 0)
        self.assertEqual(figure.view.picture(), picture)

    def test_a_chunk_of_its_own(self) -> None:
        data = np.stack([np.full((2, 12, 12), value) for value in (0.0, 0.5, 1.0)])
        image = self.image("4d", data)
        item = self.item_of(image)
        self.window.set_item_chunk(item.item_id, 2)
        image.viewer.hist.setLevels(0.0, 1.0)
        figure = self.figure()
        figure.undo()
        figure._follows.clear()
        self.window.set_item_chunk(item.item_id, 0)
        image.viewer.hist.setLevels(0.0, 1.0)
        figure.add_window(image)
        self.assertEqual([panel.look["chunk"] for panel in figure.page.panels()], [2, 0])
        colors = [self.content(figure, n)._pixels.pixelColor(3, 3).red() for n in range(2)]
        self.assertGreater(colors[0], 250)
        self.assertLess(colors[1], 5)
        self.assertEqual(item.current_chunk, 0)  # the window did not move

    def test_a_panel_of_chunks_and_layers_that_changed_places(self) -> None:
        # The panel stayed at chunk 1, layer 2, which is another image after
        # Swap z and t, and again after Restore from backup takes it back.
        data = np.fromfunction(lambda t, z, y, x: 1000 * t + 100 * z, (3, 4, 12, 12))
        image = self.image("4d", np.broadcast_to(data, (3, 4, 12, 12)))
        item_id = image.item_id
        self.window.set_item_chunk(item_id, 1)
        image.set_frame(2)

        def shown(panel) -> tuple[float, list]:
            content = self.window._figure_content(panel)
            stack = self.window.experiment.get(item_id).full_stack
            return float(stack.data[content.chunk, content.layer, 3, 3]), content.notes

        before = self.window._figure_panel_of(image)
        self.assertEqual(shown(before), (1200.0, []))
        self.window._set_active_window(item_id, image)
        self.window.swap_active_layers_and_chunks()
        after = self.window._figure_panel_of(image)
        self.assertEqual([shown(before), shown(after)], [(1200.0, [])] * 2)
        self.window.restore_experiment_backup(item_id)
        self.assertEqual([shown(before), shown(after)], [(1200.0, [])] * 2)

    def test_a_panel_whose_chunk_is_gone_says_so(self) -> None:
        # With one chunk left, it was drawn in its place without a word.
        image = self.image("4d", np.stack([np.full((2, 12, 12), value) for value in (0.0, 1.0)]))
        item = self.item_of(image)
        self.window.set_item_chunk(item.item_id, 1)
        image.viewer.hist.setLevels(0.0, 1.0)
        figure = self.figure()
        self.assertEqual(self.content(figure, 0).notes, [])
        figure._follows.clear()
        self.window._set_active_window(item.item_id)
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("1", True)):
            self.window.remove_active_chunks()
        notes = self.window._figure_content(figure.page.panels()[0]).notes
        self.assertIn("its chunk is no longer in 4d, the nearest one is shown", notes)

    def test_the_layer_and_the_place_are_found_again(self) -> None:
        image = self.image("stack", np.stack([np.full((20, 20), n / 10.0) for n in range(6)]))
        image.viewer.hist.setLevels(0.0, 1.0)
        image.set_frame(4)
        image.viewer.plot.vb.setRange(rect=QRectF(0.5, 0.5, 1.0, 1.0), padding=0.0)
        item = self.item_of(image)
        figure = self.figure()
        image.close()
        self.app.processEvents()
        figure.look_again(at_once=True)
        color = self.content(figure)._pixels.pixelColor(3, 3)
        self.window.experiment.update_stack(item.item_id, item.stack.remove_images([0, 1]) if hasattr(item.stack, "remove_images") else self._without(item, 2))
        figure.look_again()
        self.assertEqual(self.content(figure)._pixels.pixelColor(3, 3), color)
        set_scaling(self.window, item, (0.0, 19.0), (0.0, 19.0))  # ten times larger pixels
        figure.look_again()
        self.assertAlmostEqual(self.content(figure).area.left(), 5.0, places=6)
        self.assertAlmostEqual(self.content(figure).area.width(), 10.0, places=6)

    @staticmethod
    def _without(item, count) -> ImageStack:
        array = item.stack.data_array.isel(z=slice(count, None)).copy(deep=True)
        return ImageStack.from_xarray(array, name=item.name)


class NamesTests(FigureTestCase):
    """What an axis and a color bar are called."""

    def test_an_operation_that_makes_something_else_gives_the_name(self) -> None:
        image = self.image("od", long_name="optical density")
        item, attrs = self.item_of(image), self.item_of(image).stack.data_array.attrs
        window = self.window
        for steps, name in (
            ([], "Optical density"),
            ([("image_binning", {})], "Optical density"),
            ([("second_derivative", {"method": "second"})], "Second derivative"),
            ([("second_derivative", {"method": "curvature2d"}), ("rotate_image", {})], "Curvature"),
            ([("threshold_image", {"output": "binary"})], "Mask"),
            ([("threshold_image", {"output": "zero_below"})], "Optical density"),
            ([("detect_image_edges", {})], "Edges"),
            ([("fft", {})], "FFT magnitude"),
            ([("xmcd", {}), ("average_stack", {})], "XMCD asymmetry"),
            ([("image_calculation", {})], ""),  # nobody knows: "name?"
        ):
            attrs.pop(IMAGE_OPERATIONS_METADATA_KEY, None)
            for operation, details in steps:
                window._record_image_operation(item.stack, item, operation, **details)
            self.assertEqual(quantity_of(item, item.stack), name, steps)
            attrs = item.stack.data_array.attrs

    def test_the_operations_rename_what_they_make(self) -> None:
        stack = stack_of(self.rng.random((2, 20, 20)), long_name="optical density")
        for made, name in (
            (sharpen_stack(stack, "second", ("x",)), "second derivative"),
            (sharpen_stack(stack, "curvature2d", ("x", "y")), "curvature"),
            (threshold_image_stack(stack, method="manual", threshold=0.5), "mask"),
            (threshold_image_stack(stack, method="manual", threshold=0.5, output="zero_below"), "optical density"),
            (threshold_image_stack(stack, method="manual", threshold=0.5, apply_all_layers=False), "optical density"),
            (detect_image_edges(stack, method="sobel"), "edges"),
            (fft_magnitude_stack(stack, source_name="od"), "FFT magnitude"),
        ):
            self.assertEqual(made.data_array.attrs["long_name"], name)
        self.assertEqual(stack.data_array.attrs["long_name"], "optical density")
        # A mask of a significance is none: the angle histogram took 99 for
        # its limit, and no pixel of 0 and 1 reaches that.
        fitted = stack_of(self.rng.random((2, 20, 20)), quantity="XMLD significance")
        mask = threshold_image_stack(fitted, method="manual", threshold=0.5).data_array.attrs
        self.assertNotIn("quantity", mask)
        self.assertEqual(mask["long_name"], "mask")
        normalised = normalize_stack_by_image(fitted, stack_of(np.full((1, 20, 20), 2.0))).data_array.attrs
        self.assertNotIn("quantity", normalised)
        self.assertEqual(fitted.data_array.attrs["quantity"], "XMLD significance")
        self.assertNotIn("long_name", sharpen_stack(stack_of(np.eye(9)), "second", ("x",)).data_array.attrs)

    def test_a_scaled_line_profile_with_plot_options_shows_the_same_part(self) -> None:
        columns = np.mgrid[0:40, 0:60][1]
        source = self.image("Fe", 100 + 50 * np.sin(2 * np.pi * columns / 8.0))
        source.viewer._set_line_roi_points(QPointF(0.5, 1.0), QPointF(5.0, 1.0))
        source.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=source)
        profile = self.window.line_profile_window
        profile.scale_to_line_length(2.0, "µm")
        plot = profile.plot_widget.getPlotItem()

        def part(ends, values):
            """Where the view begins and ends, as shares of the curve."""
            values = values[np.isfinite(values)]
            return [(end - values.min()) / np.ptp(values) for end in sorted(ends)]

        for name in ("logXCheck", "logYCheck", "fftCheck", "derivativeCheck", "phasemapCheck"):
            getattr(plot.ctrl, name).setChecked(True)
            x, y = (np.asarray(values, dtype=float) for values in profile.curve.getData())
            x_ends, y_ends = ([v.min() + share * np.ptp(v) for share in (0.2, 0.7)] for v in (x[np.isfinite(x)], y[np.isfinite(y)]))
            plot.vb.setRange(xRange=x_ends, yRange=y_ends, padding=0.0)
            panel = self.window._figure_panel_of(profile)
            shown = self.window._hidden_graph(panel, self.window.experiment.get(panel.item_id))
            curve_x, curve_y = (np.asarray(values, dtype=float) for values in shown.curve.getData())
            ranges = shown.plot_widget.getPlotItem().vb.viewRange()
            np.testing.assert_allclose(part(ranges[0], curve_x), [0.2, 0.7], atol=1e-6, err_msg=name)
            np.testing.assert_allclose(part(ranges[1], curve_y), [0.2, 0.7], atol=1e-6, err_msg=name)
            getattr(plot.ctrl, name).setChecked(False)

    def test_a_graph_of_the_derivative_says_so(self) -> None:
        wanted = {
            "derivativeCheck": ("d(Intensity)/d(Photon energy) (counts/eV)", "Photon energy (eV)"),
            "fftCheck": ("FFT magnitude of Intensity (counts)", "Frequency (1/eV)"),
            "phasemapCheck": ("d(Intensity)/d(Photon energy) (counts/eV)", "Intensity (counts)"),
            "subtractMeanCheck": ("Intensity − mean (counts)", "Photon energy (eV)"),
        }
        graph = self.graph("C+")
        figure = self.figure()
        figure._timer.stop()
        options = graph.plot_widget.getPlotItem().ctrl
        for name, (left, bottom) in wanted.items():
            getattr(options, name).setChecked(True)
            figure.look_again(at_once=True)
            said = figure.laid.panels[0].drawn.said
            self.assertEqual((said["left"], said["bottom"]), (left, bottom))
            getattr(options, name).setChecked(False)
        options.fftCheck.setChecked(True)
        options.derivativeCheck.setChecked(True)
        figure.look_again(at_once=True)
        self.assertTrue(any("axis has no name" in problem for problem in figure.problems()))
        self.assertFalse(any("C+ has no curve" in problem for problem in figure.problems()))
        self.assertNotIn(b"name?", svg_file(figure.laid))
        key = figure.page.panels()[0].key
        for word in ("left", "bottom"):
            figure.set_word(key, word, "Mine")
        self.assertFalse(any("no name" in problem for problem in figure.problems()))
        self.assertEqual(names_of_options({"fftCheck"}, "k (1/Å)", "I")["bottom"], "Frequency (Å)")

    def test_the_average_line_is_said_to_be_missing(self) -> None:
        graph = self.graph("C+", "C-")
        figure = self.figure()
        figure._timer.stop()
        average = graph.plot_widget.getPlotItem().ctrl.averageGroup
        for on in (True, False):
            average.setChecked(on)
            figure.look_again(at_once=True)
            self.assertEqual(any("Average line" in problem for problem in figure.problems()), on)

    def test_the_key_of_a_phase_has_its_words(self) -> None:
        y, x = np.mgrid[:32, :32]
        image = self.window.experiment.add_stack(self._complex((1.0 + y) * np.exp(1j * x / 4.0)), name="cplx")
        window = self.window.display_experiment_item(image.item_id)
        self.app.processEvents()
        window.set_complex_view("phase")
        figure = self.figure()
        figure._timer.stop()
        for view, words in (("phase", ["0", "±π", "phase (rad)"]), ("colour", ["0", "±π"])):
            window.set_complex_view(view)
            figure.look_again(at_once=True)
            drawn = figure.laid.panels[0].drawn
            texts = [step[-1] for step in drawn.inside.steps if step[0] == "drawText"]
            for word in words:
                self.assertIn(word, texts, view)
            self.assertFalse(figure.laid.panels[0].choices.color_bar)

    @staticmethod
    def _complex(values) -> ImageStack:
        stack = stack_of(np.zeros(values.shape))
        array = stack.data_array.astype(np.complex128)
        array.values[:] = values
        return ImageStack.from_xarray(array, name="cplx")


class EditingTests(FigureTestCase):
    def four(self):
        self.image("a", place=(0, 0))
        self.image("b", place=(560, 0))
        self.image("c", place=(0, 600))
        self.graph("C+", "C-", place=(560, 600))
        figure = self.figure()
        figure.resize(720, 640)
        figure._timer.stop()
        self.app.processEvents()
        return figure

    @staticmethod
    def double_click(view, at) -> None:
        QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=at)
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=at)  # (else Qt believes it held)

    def screen(self, figure, x, y):
        return figure.view.on_screen(x, y, 0, 0).topLeft().toPoint()

    def test_a_drag_moves_a_panel_and_the_letters_follow(self) -> None:
        figure = self.four()
        d, b = figure.laid.panels[3], figure.laid.panels[1]
        names = [panel.name for panel in figure.page.panels()]
        x, y, wide, high = d.box.area
        start = self.screen(figure, x + 0.5 * wide, y + 0.6 * high)
        x, y, wide, high = b.box.area
        end = self.screen(figure, x + 0.02 * wide, y + 0.5 * high)
        QTest.mousePress(figure.view, Qt.MouseButton.LeftButton, pos=start)
        self.assertEqual(figure.chosen, d.panel.key)
        self._move(figure.view, start, end)
        self.assertIsNotNone(figure.view.line)  # the blue line
        QTest.mouseRelease(figure.view, Qt.MouseButton.LeftButton, pos=end)
        self.assertIsNone(figure.view.line)
        self.assertEqual([panel.name for panel in figure.page.panels()], [names[0], names[3], names[1], names[2]])
        self.assertTrue(figure.page.by_hand)
        self.assertEqual(figure.laid.of(d.panel.key).letter, "(b)")
        self.assertEqual(len(figure._undo), 1)
        figure.undo()
        self.assertEqual([panel.name for panel in figure.page.panels()], names)

    @staticmethod
    def _move(view, start, end) -> None:
        from PyQt6.QtCore import QEvent
        from PyQt6.QtGui import QMouseEvent

        for step in range(1, 9):
            at = QPointF(start) + (QPointF(end) - QPointF(start)) * step / 8
            view.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, at, view.mapToGlobal(at), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))

    def test_escape_calls_off_a_drag(self) -> None:
        self.image("a")
        self.graph("C+", "C-", place=(560, 0))
        figure = self.figure()
        figure._timer.stop()
        view, before = figure.view, figure.page.record()
        for what in ("panel", "legend", "row"):
            graph = next(one for one in figure.laid.panels if one.panel.kind == "graph")
            image = next(one for one in figure.laid.panels if one.panel.kind == "image")
            if what == "panel":
                start = view.on_screen(*view.area(image).getRect()).center()
                end = view.on_screen(*view.area(graph).getRect()).center() + QPointF(60, 0)
            elif what == "legend":
                start = view.on_screen(*view._inside(graph, graph.drawn.legend).getRect()).center()
                end = start + QPointF(20, 30)
            else:
                start = view.on_screen(40.0, figure.laid.row_edges(0)[1], 0, 0).center()
                end = start - QPointF(0, 40)
            self.drag_to(view, start, end)
            if what != "panel":
                self.assertNotEqual(figure.page.record(), before, what)
            QTest.keyClick(view, Qt.Key.Key_Escape)
            QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=end.toPoint())
            self.assertEqual(figure.page.record(), before, what)
            self.assertFalse(figure.can_undo(), what)
            self.assertIsNone(view.line)

    @staticmethod
    def drag_to(view, start: QPointF, end: QPointF) -> None:
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start.toPoint())
        for place in (start + QPointF(30, 0), end):
            QApplication.sendEvent(view, QMouseEvent(
                QEvent.Type.MouseMove, place, place, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            ))

    def test_large_images_are_not_averaged_at_every_step(self) -> None:
        for n in range(2):
            self.image(f"w{n}", self.rng.random((700, 700)), place=(530 * n, 0))
        self.graph("C+", "C-", place=(0, 600))
        figure = self.figure()
        figure._timer.stop()
        figure.view.grab()
        sharp = figure.view.picture()
        with patch("pyathina.figure_window.resampled", side_effect=resampled) as averaging:
            graph = next(panel for panel in figure.page.panels() if panel.kind == "graph")
            figure.set_word(graph.key, "left", "Yield (counts)")
            figure.view.grab()
            self.assertEqual([one.args[0].width() for one in averaging.call_args_list if one.args[0].width() == 700], [])
            figure.resize(figure.width() + 40, figure.height() + 40)
            figure.view.grab()  # stretched for now
            self.assertEqual([one.args[0].width() for one in averaging.call_args_list if one.args[0].width() == 700], [])
            self.assertFalse(figure.view._picture[3])
            # Once it rests, the picture is the final one, by itself.
            self.assertTrue(self._wait_until(lambda: figure.view._picture[3]))
        shown = figure.view.picture()
        figure.view._picture, figure.view._averaged = None, {}
        self.assertEqual(figure.view.picture(), shown)
        self.assertNotEqual(shown.size(), sharp.size())

    def test_a_drop_without_room_is_refused(self) -> None:
        figure = self.four()
        figure.set_width(40.0)
        before = [panel.key for panel in figure.page.panels()]
        rows = figure.page.rows
        graph = next(panel for panel in figure.page.panels() if panel.kind == "graph")
        image = next(n for n, row in enumerate(rows) if row.panels()[0].kind == "image")
        area = figure.view.area(figure.laid.of(rows[image].cells[0][0].key))
        self.assertIsNone(figure.view.place_at(QPointF(area.left() + 1, area.center().y()), graph))
        figure.move_panel(graph.key, ("beside", image, 0))
        self.assertEqual([panel.key for panel in figure.page.panels()], before)

    def test_the_edge_of_a_row_and_a_legend_are_dragged(self) -> None:
        figure = self.four()
        graph = figure.laid.panels[3]
        _top, bottom = figure.laid.row_edges(1)
        start = self.screen(figure, 60.0, bottom)
        self.assertEqual(figure.view.row_edge_at(figure.view.to_mm(QPointF(start))), 1)
        height = graph.box.place[3]
        QTest.mousePress(figure.view, Qt.MouseButton.LeftButton, pos=start)
        self._move(figure.view, start, start - self.screen(figure, 0, 8) + self.screen(figure, 0, 0))
        QTest.mouseRelease(figure.view, Qt.MouseButton.LeftButton, pos=start)
        self.assertLess(figure.laid.panels[3].box.place[3], height - 5.0)
        self.assertEqual(len(figure._undo), 1)
        one = figure.laid.panels[3]
        legend = figure.view._inside(one, one.drawn.legend)
        start = figure.view.on_screen(*legend.getRect()).center().toPoint()
        QTest.mousePress(figure.view, Qt.MouseButton.LeftButton, pos=start)
        self._move(figure.view, start, self.screen(figure, one.box.place[0], one.box.place[1] + one.box.place[3]))
        QTest.mouseRelease(figure.view, Qt.MouseButton.LeftButton, pos=start)
        self.assertEqual(figure.page.panel(one.panel.key).legend_place, (0.0, 1.0))
        self.assertEqual(len(figure._undo), 2)

    def test_words_are_typed_over_and_numbers_not(self) -> None:
        figure = self.four()
        one = figure.laid.panels[3]
        place = figure.view._inside(one, one.drawn.words["left"]).center()
        self.double_click(figure.view, self.screen(figure, place.x(), place.y()))
        editor = figure.view.editor
        self.assertEqual(editor.text(), "Intensity (counts)")
        editor.setText("Yield  <counts>")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        self.assertEqual(figure.page.panels()[3].words, {"left": "Yield <counts>"})
        one = figure.laid.panels[3]
        figure.view.edit_word(one, "left")
        QTest.keyClick(figure.view.editor, Qt.Key.Key_Escape)
        self.assertEqual(figure.page.panels()[3].words, {"left": "Yield <counts>"})
        figure.view.edit_word(one, "left")
        figure.view.editor.setText("Intensity (counts)")  # the data's own again
        figure.view.end_editing()
        self.assertEqual(figure.page.panels()[3].words, {})
        self.assertEqual(len(figure._undo), 2)

    def test_the_options_of_a_panel(self) -> None:
        figure = self.four()
        self.assertEqual(figure.options.currentIndex(), 0)
        image, graph = figure.page.panels()[0], figure.page.panels()[3]
        figure.choose(image.key)
        self.assertEqual(figure.options.currentIndex(), 1)
        self.assertEqual(figure.cmb_scale.currentData(), "bar")
        self.assertFalse(figure.chk_color_bar.isChecked())  # a gray image
        self.assertTrue(figure.chk_legend.isHidden())
        figure.chk_color_bar.click()
        self.assertIs(figure.page.panel(image.key).color_bar, True)
        self.assertIn("name", figure.facts.text())  # its color bar has none
        figure.cmb_scale.setCurrentIndex(1)
        figure.cmb_scale.activated.emit(1)
        self.assertEqual(figure.laid.of(image.key).choices.scale, "axes")
        figure.choose(graph.key)
        self.assertFalse(figure.chk_legend.isHidden())
        figure.chk_legend.click()
        self.assertIsNone(figure.laid.of(graph.key).drawn.legend)
        QTest.keyClick(figure.view, Qt.Key.Key_Escape)
        self.assertEqual(figure.chosen, "")
        QTest.keyClick(figure.view, Qt.Key.Key_Right)
        self.assertEqual(figure.chosen, image.key)
        QTest.keyClick(figure.view, Qt.Key.Key_Backspace)
        self.assertIsNone(figure.page.panel(image.key))
        self.assertEqual([one.letter for one in figure.laid.panels], ["(a)", "(b)", "(c)"])

    def test_the_length_of_a_scale_bar(self) -> None:
        self.assertEqual(typed_length("0,5", "µm"), 0.5)
        self.assertAlmostEqual(typed_length("500 nm", "µm"), 0.5)
        self.assertIsNone(typed_length("2 eV", "µm"))
        self.assertIsNone(typed_length("much", "µm"))
        self.image()
        figure = self.figure()
        one = figure.laid.panels[0]
        middle = figure.view._inside(one, one.drawn.bars[0]).center()
        self.double_click(figure.view, self.screen(figure, middle.x(), middle.y()))
        figure.view.editor.setText("0.2")
        figure.view.end_editing()
        self.assertEqual(figure.laid.panels[0].drawn.bar_length, 0.2)
        figure.set_bar_length(one.panel.key, 50.0)
        self.assertIn("its scale bar is longer than the image", figure.laid.panels[0].drawn.notes)

    def test_another_dataset_in_a_panel(self) -> None:
        image = self.image("first", np.zeros((16, 16)))
        image.viewer.hist.setLevels(0.0, 1.0)
        image.viewer.drawing_layer.add_scale_bar(0.4)
        second = self.window.experiment.add_stack(stack_of(np.ones((16, 16)), name="second"), name="second")
        figure = self.figure()
        panel = figure.page.panels()[0]
        figure.set_word(panel.key, "bar", "Kept word")
        figure.choose(panel.key)
        index = figure.cmb_data.findData(second.item_id)
        self.assertGreaterEqual(index, 0)
        figure.cmb_data.setCurrentIndex(index)
        figure.cmb_data.activated.emit(index)
        panel = figure.page.panels()[0]
        content = figure.contents[panel.key]
        self.assertEqual((panel.item_id, panel.name, content.levels), (second.item_id, "second", (0.0, 1.0)))
        self.assertGreater(content._pixels.pixelColor(2, 2).red(), 250)
        self.assertEqual(panel.words, {"bar": "Kept word"})
        self.assertEqual(figure.laid.panels[0].drawn.bar_length, 0.4)
        self.assertIsNone(figure.followed(panel.key))

    def _maps_of_a_fit(self, name: str, shape, *, amplitude: bool = True):
        """The angle map and the amplitude map of an XMLD fit."""
        made = []
        for quantity, units in (("XMLD angle", "deg"), ("XMLD amplitude", ""))[:1 + amplitude]:
            stack = stack_of(self.rng.random(shape) * 80.0, name=f"{name}_{quantity[5:]}")
            record = {
                "operation": "xmld_map_fit", "fit_id": name, "output_quantity": quantity,
                "fit_function": "K0 + K1*cos(2*(x - K2))", "constraints": "K1 > 0; -pi/2 < K2 < pi/2",
            }
            stack.data_array.attrs.update({IMAGE_OPERATIONS_METADATA_KEY: [record], "quantity": quantity, "units": units})
            made.append(self.window.experiment.add_stack(stack, name=stack.name))
        return made

    def test_arrows_take_the_weight_map_of_the_other_dataset(self) -> None:
        # The arrows of a second sample were weighted by the first one's
        # amplitude; with other pixels they vanished, and the note blamed the
        # angle map, which was there.
        (first, first_size), (second, second_size) = (self._maps_of_a_fit(name, (24, 24)) for name in ("one", "two"))
        (large, large_size), (bare,) = self._maps_of_a_fit("large", (36, 36)), self._maps_of_a_fit("bare", (24, 24), amplitude=False)
        self.window.display_experiment_item(first.item_id)
        window = self.window.stack_display_windows[first.item_id]
        arrows = ArrowMapSettings(first.item_id, weight_item_id=first_size.item_id, period=180, block=4, threshold=0.0)
        self.window._apply_arrow_map(window, arrows)
        figure = self.figure()
        key = figure.page.panels()[0].key

        def drawn_with():
            look, content = figure.page.panel(key).look["arrow_map"], figure.contents[key]
            self.assertIsNotNone(content._arrows)
            return look["angle_item_id"], look["weight_item_id"], content.notes

        self.assertEqual(drawn_with(), (first.item_id, first_size.item_id, []))
        none = ["its arrows have no weight map any more: none belongs to its angle map"]
        for item, angle, weight, notes in (
            (second, second, second_size.item_id, []), (large, large, large_size.item_id, []), (bare, bare, "", none),
            (second, second, second_size.item_id, []),
        ):
            figure.set_dataset(key, item.item_id)
            self.assertEqual(drawn_with(), (angle.item_id, weight, notes))
        # Arrows on another map of their fit go along too.
        self.window.display_experiment_item(first_size.item_id)
        window = self.window.stack_display_windows[first_size.item_id]
        self.window._apply_arrow_map(window, arrows)
        figure.add_window(window)
        key = figure.page.panels()[-1].key
        figure.set_dataset(key, second_size.item_id)
        self.assertEqual(drawn_with(), (second.item_id, second_size.item_id, []))
        self.window.experiment.remove(second_size.item_id)
        key = figure.page.panels()[0].key  # the angles of the second sample, whose weight map is gone
        self.assertEqual(
            self.window._figure_content(figure.page.panel(key)).notes,
            ["its arrows cannot be drawn: their weight map is gone or has other pixels"],
        )

    def test_journal_and_width(self) -> None:
        figure = self.four()
        figure.set_width(179.0)
        names = [[len(cell) for cell in row.cells] for row in figure.page.rows]
        last = figure.page.panels()[3]
        figure.move_panel(last.key, ("row", 0))
        own = [[panel.name for panel in row.panels()] for row in figure.page.rows]
        figure.set_width(86.0)
        self.assertNotEqual([[panel.name for panel in row.panels()] for row in figure.page.rows], own)
        self.assertEqual(figure.page.panels()[0].key, last.key)  # in the user's order
        nature = figure.cmb_journal.findText("Nature")
        figure.cmb_journal.setCurrentIndex(nature)
        figure.cmb_journal.activated.emit(nature)
        self.assertEqual((figure.page.width, figure.page.journal.text), (89.0, 7.0))
        self.assertEqual(figure.laid.panels[0].letter, "a")
        figure.cmb_width.setCurrentIndex(1)
        figure.cmb_width.activated.emit(1)
        self.assertEqual(figure.page.width, 183.0)
        self.assertEqual([[panel.name for panel in row.panels()] for row in figure.page.rows], own)
        figure.cmb_width.setEditText("100,5 mm")
        figure.cmb_width.lineEdit().editingFinished.emit()
        self.assertEqual(figure.page.width, 100.5)
        figure.cmb_width.setEditText("wide")
        figure.cmb_width.lineEdit().editingFinished.emit()
        self.assertEqual((figure.page.width, figure.cmb_width.currentText()), (100.5, "100.5 mm"))
        figure.close()
        again = self.figure()  # the choices of last time
        self.assertEqual((again.page.journal.name, again.page.width), ("Nature", 100.5))
        self.assertTrue(names)

    def test_other_journal(self) -> None:
        figure = self.four()

        def fill(dialog) -> int:
            self.assertFalse(dialog.btn_save.isEnabled())
            dialog.edit_name.setText("Thesis")
            dialog.spin_width.setValue(150.0)
            dialog.spin_highest.setValue(20.0)
            dialog.spin_text.setValue(9.5)
            dialog.cmb_letters.setCurrentIndex(2)
            return QDialog.DialogCode.Accepted

        with patch.object(JournalDialog, "exec", fill):
            index = figure.cmb_journal.count() - 1
            figure.cmb_journal.setCurrentIndex(index)
            figure.cmb_journal.activated.emit(index)
        self.assertEqual((figure.page.width, figure.page.journal.text, figure.laid.panels[1].letter), (150.0, 9.5, "B"))
        # (With wider letters, on Linux, an axis title without room is named first.)
        self.assertIn("mm too high for Thesis (20 mm with its caption).", "\n".join(figure.problems()))
        self.assertEqual(figure.cmb_journal.currentText(), "Thesis")

    def test_an_own_entry_is_removed_whatever_its_field_says(self) -> None:
        journals.keep_journal(journals.Journal("Thesis", (journals.Width("", 150.0, 200.0),), 10.0, "a", read=""))
        self.addCleanup(journals.forget_journal, "Thesis")
        dialog = JournalDialog(journals.find_journal("Thesis"), 150.0)
        self.addCleanup(dialog.deleteLater)
        dialog.edit_name.setText("Thesis 2")
        dialog.btn_remove.click()
        self.assertEqual(dialog.removed, "Thesis")

    def test_very_small_plots_are_said(self) -> None:
        self.graph("C+")
        self.graph("C-", place=(700, 0))
        figure = self.figure()
        self.assertNotIn("very small", figure.facts.text())
        figure.set_width(45.0)
        figure.page.rows = [Row([[panel] for panel in figure.page.panels()])]  # beside each other
        figure.refresh()
        self.assertFalse(figure.laid.panels[0].box.large_enough())
        self.assertRegex(figure.facts.text(), r"\(a\): it is very small, \d+ × \d+ mm: take a wider page, or fewer panels\.")

    def test_the_panels_list(self) -> None:
        a, b = self.image("a"), self.image("b", place=(600, 0))
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="Close-up"):
            self.window.save_graph(b)
        figure = self.figure()
        figure.panel_list.open_below(figure.btn_panels)
        rows = lambda: {figure.panel_list.list.item(n).text(): figure.panel_list.list.item(n) for n in range(figure.panel_list.list.count())}
        self.assertEqual(list(rows()), ["Open windows", "a   (a)", "b   (b)", "Saved graphs", "Close-up"])
        rows()["b   (b)"].setCheckState(Qt.CheckState.Unchecked)
        self.assertTrue(self._wait_until(lambda: "b" in rows()))
        self.assertEqual([panel.name for panel in figure.page.panels()], ["a"])
        rows()["Close-up"].setCheckState(Qt.CheckState.Checked)
        self.assertTrue(self._wait_until(lambda: "Close-up   (b)" in rows()))
        a.close()
        self.app.processEvents()
        figure.look_again()
        figure.panel_list.refill()
        self.assertEqual(list(rows())[:2], ["In the figure", "a   (a)"])
        self.assertTrue(figure.panel_list.isVisible())

    def test_a_click_on_the_box_or_the_name_in_the_panels_list(self) -> None:
        # The list was filled anew in the middle of a click on a box, and the
        # row that was clicked was gone when Qt told of it.
        self.image("a"), self.image("b", place=(600, 0))
        figure = self.figure()
        figure.panel_list.open_below(figure.btn_panels)
        rows = figure.panel_list.list

        def click(name: str, on_box: bool) -> None:
            item = next(rows.item(n) for n in range(rows.count()) if rows.item(n).text().split("   ")[0] == name)
            place = rows.visualItemRect(item)
            option = QStyleOptionViewItem()
            rows.initViewItemOption(option)
            option.features = QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator | QStyleOptionViewItem.ViewItemFeature.HasDisplay
            option.text = item.text()
            option.rect = place
            box = rows.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, rows)
            QTest.mouseClick(
                rows.viewport(), Qt.MouseButton.LeftButton, pos=box.center() if on_box else QPoint(place.right() - 30, place.center().y())
            )

        failed = []
        with patch("sys.excepthook", lambda *error: failed.append(error[1])):
            for on_box in (True, False):
                for shown in (["a"], ["a", "b"]):
                    with self.subTest(on_box=on_box, shown=shown):
                        click("b", on_box)
                        self.assertEqual([panel.name for panel in figure.page.panels()], shown)
                        wanted = "b   (b)" if "b" in shown else "b"
                        self.assertTrue(self._wait_until(lambda: wanted in [rows.item(n).text() for n in range(rows.count())]))
        self.assertEqual(failed, [])

    def test_a_panel_added_to_a_page_arranged_by_hand(self) -> None:
        figure = self.four()
        figure.move_panel(figure.page.panels()[3].key, ("row", 0))
        rows = [[panel.key for panel in row.panels()] for row in figure.page.rows]
        figure.add_window(self.image("new"))
        now = [[panel.key for panel in row.panels()] for row in figure.page.rows]
        self.assertEqual([key for row in now for key in row][:4], [key for row in rows for key in row])
        self.assertEqual(now[: len(rows) - 1], rows[:-1])

    def test_long_texts_do_not_widen_the_window(self) -> None:
        figure = self.four()
        width, least = figure.width(), figure.minimumSizeHint().width()
        item = self.window.experiment.get(figure.page.panels()[0].item_id)
        self.window.experiment.rename_item(item.item_id, "a_very_long_name_" * 12)
        figure.look_again()
        figure.choose(figure.page.panels()[0].key)
        figure.set_word(figure.page.panels()[3].key, "left", "counts " * 60)
        self.app.processEvents()
        self.assertEqual((figure.width(), figure.minimumSizeHint().width()), (width, least))
        self.assertLessEqual(least, 720)
        for index in range(figure.cmb_journal.count() - 1):
            figure.cmb_journal.setCurrentIndex(index)
            figure.cmb_journal.activated.emit(index)
            self.assertEqual((figure.width(), figure.minimumSizeHint().width()), (width, least))

    def test_edit_undo_and_the_name(self) -> None:
        figure = self.four()
        with patch.object(self.window, "_front_window", return_value=figure):
            target = self.window._undo_target()
            self.assertEqual((target.name, target.can_undo()), ("Figure Change", False))
            figure.set_width(120.0)
            self.window.edit_undo()
            self.assertEqual(figure.page.width, 86.0)
            self.window.edit_redo()
            self.assertEqual(figure.page.width, 120.0)
            self.assertTrue(self.window._can_export_graphics())

            def rename(dialog) -> int:
                dialog.edit_name.setText("Domains")
                return QDialog.DialogCode.Accepted

            heard = []
            self.window.figures_changed.connect(lambda: heard.append(True))
            with patch.object(FigureNameDialog, "exec", rename):
                self.window.change_window_title()
        self.assertEqual(figure.windowTitle(), "Domains")
        self.assertEqual([one.title for one in self.window.experiment.figures()], ["Domains"])
        self.assertEqual(heard, [True])

    def test_the_keys_of_the_menus_are_for_the_figure(self) -> None:
        figure = self.four()
        self.app.setActiveWindow(figure)
        figure.view.setFocus()
        ctrl, shift = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
        with patch.object(self.window, "_front_window", return_value=figure), patch.object(figure, "export_graphics") as exported:
            QTest.keyClick(figure.view, Qt.Key.Key_E, ctrl | shift)
        exported.assert_called_once()
        QApplication.clipboard().clear()
        QTest.keyClick(figure.view, Qt.Key.Key_C, ctrl)
        self.assertFalse(QApplication.clipboard().image().isNull())
        self.assertEqual(len(figure.page.panels()), 4)

    def test_dark_windows_and_a_white_page(self) -> None:
        figure = self.four()
        light = figure.view.picture()
        self.addCleanup(theme.apply_appearance, theme.current_appearance())
        theme.apply_appearance("dark")
        figure._made_of.clear()
        figure.refresh()
        self.assertEqual(figure.view.picture(), light)


class ChangedDataTests(FigureTestCase):
    """What the user chose stays true when the data become something else."""

    @staticmethod
    def texts(figure, number=0) -> list[str]:
        """All that is written in and around a panel, also what only the preview shows."""
        drawn = figure.laid.panels[number].drawn
        return [step[-1] for part in (drawn.inside, drawn.around, drawn.hints) for step in part.steps if step[0] == "drawText"]

    def add_image(self, name, data, **kwargs):
        return self.window.experiment.add_stack(stack_of(data, name=name, **kwargs), name=name)

    def whole_experiment_copied(self):
        """The experiment brought into itself; the window of its figure."""
        path = self.folder / "other.h5"
        self.assertTrue(self.window.save_experiment_file(path))
        other, experiment = load_browsable_experiment(path), self.window.experiment
        number = len(experiment.figures())
        with patch("pyathina.experiment._utc_now_iso", return_value="2031-01-02T03:04:05+00:00"):
            self.window._merge_imported_experiment_nodes(
                other, source_path=path, target_folder_id=experiment.root_folder_id,
                nodes=[{"type": "folder", "id": other.root_folder_id}],
            )
        return self.window.open_figure(experiment.figures()[number].figure_id)

    def test_a_typed_title_with_another_unit_is_said(self) -> None:
        graph = self.graph("ev")
        spectrum_in_kev = spectrum("kev")
        spectrum_in_kev = spectrum_in_kev.assign_coords(
            x=("x", spectrum_in_kev.x.values / 1000.0, {"long_name": "Photon energy", "units": "keV"})
        )
        other = self.window.experiment.add_profile(spectrum_in_kev, name="kev", kind="Text spectrum")
        figure = self.figure()
        figure._timer.stop()
        key = figure.page.panels()[0].key
        figure.set_word(key, "bottom", "Energy (eV)")
        figure.set_word(key, "left", "TEY (counts)")
        self.assertEqual(figure.problems(), [])
        figure.set_dataset(key, other.item_id)
        self.assertEqual(
            figure.problems(), ["Its axis title was typed for “Photon energy (eV)”, and the data say “Photon energy (keV)” now."]
        )
        self.save_and_open()  # and it is kept
        [figure] = self.window.figure_windows.values()
        self.assertEqual(len(figure.problems()), 1)
        figure.set_word(key, "bottom", "Energy (keV)")
        self.assertEqual(figure.problems(), [])
        figure.undo()
        figure.set_word(key, "bottom", None)
        self.assertEqual(figure.problems(), [])
        self.assertIsNotNone(graph)

    def test_a_typed_title_and_the_derivative(self) -> None:
        graph = self.graph("ev")
        figure = self.figure()
        figure._timer.stop()
        figure.set_word(figure.page.panels()[0].key, "left", "TEY (counts)")
        graph.plot_widget.getPlotItem().ctrl.derivativeCheck.setChecked(True)
        figure.look_again(at_once=True)
        self.assertIn("TEY (counts)", self.texts(figure))
        self.assertEqual(
            figure.problems(),
            ["Its axis title was typed for “Intensity (counts)”, and the data say “d(Intensity)/d(Photon energy) (counts/eV)” now."],
        )

    def test_an_image_scaled_in_another_unit(self) -> None:
        image = self.image("m")  # 2.4 µm wide
        figure = self.figure()
        figure._timer.stop()
        key = figure.page.panels()[0].key
        figure.set_bar_length(key, 1.0)
        figure.choose(key)
        figure._set_option("scale", "axes")
        figure.set_word(key, "top", "Position (µm)")
        set_scaling(self.window, self.item_of(image), (0, 2400), (0, 2400), unit="nm")
        figure.look_again(at_once=True)
        self.assertEqual(figure.problems(), ["Its axis title was typed for “x (µm)”, and the data say “x (nm)” now."])
        figure.set_word(key, "top", None)
        figure._set_option("scale", "bar")
        drawn = figure.laid.panels[0].drawn
        self.assertEqual(self.texts(figure), ["1 µm"])
        self.assertAlmostEqual(drawn.bar_length, 1000.0)
        self.assertEqual(figure.problems(), [])
        page = page_from(json.loads(json.dumps(figure.page.record())))
        self.assertEqual((page.panels()[0].bar_length, page.panels()[0].bar_unit), (1.0, "µm"))

    def test_another_image_is_shown_whole_or_at_the_same_place(self) -> None:
        image = self.image("um", self.rng.random((30, 30)))  # 3 µm wide
        image.viewer.drawing_layer.add_record({"kind": "text", "pin": "image", "points": [[1.0, 2.0]], "text": "here", "style": {}})
        image.viewer.drawing_layer.add_scale_bar(0.5)
        in_nm = self.add_image("nm", self.rng.random((30, 30)), unit="nm", step=100.0)
        large = self.add_image("large", self.rng.random((200, 200)))
        angles = self.add_image("angles", self.rng.random((30, 30)), unit="°")
        figure = self.figure()
        figure._timer.stop()
        key = figure.page.panels()[0].key

        def area() -> list[float]:
            return [round(value, 3) for value in figure.contents[key].area.getRect()]

        def points() -> list:
            return next(one["points"] for one in figure.page.panels()[0].look["drawing"] if one["kind"] == "text")

        self.assertEqual(area(), [-0.05, -0.05, 3.0, 3.0])
        figure.set_dataset(key, in_nm.item_id)
        self.assertEqual(area(), [-50.0, -50.0, 3000.0, 3000.0])
        np.testing.assert_allclose(points(), [[1000.0, 2000.0]])
        self.assertAlmostEqual(figure.laid.panels[0].drawn.bar_length, 500.0)
        figure.set_dataset(key, large.item_id)
        self.assertEqual(area(), [-0.05, -0.05, 20.0, 20.0])
        for _step in range(2):
            figure.undo()
        self.assertEqual(area(), [-0.05, -0.05, 3.0, 3.0])

        image.viewer.plot.vb.setRange(rect=QRectF(1.0, 1.0, 1.5, 1.5), padding=0.0, disableAutoRange=True)
        figure._follow(figure.page.panels()[0], image)
        figure._take_looks({key: self.window._figure_look(image)})
        figure.refresh()
        zoomed = area()
        self.assertLess(zoomed[2], 2.9)
        for item in (large, in_nm, large):  # the same place, whatever the unit
            figure.set_dataset(key, item.item_id)
            factor = 1000.0 if item is in_nm else 1.0
            np.testing.assert_allclose(area(), np.array(zoomed) * factor, atol=2e-3 * factor)
            self.assertEqual(figure.problems(), [])
        # Its axes get another scale: the panel shows the same pixels.
        set_scaling(self.window, large, (0, 40), (0, 40))
        figure.look_again(at_once=True)
        self.assertAlmostEqual(area()[2] / zoomed[2], 40.0 / 20.0, delta=0.05)
        figure.set_dataset(key, angles.item_id)
        self.assertEqual(area(), [-0.05, -0.05, 3.0, 3.0])
        self.assertIn("The place it showed is not on the image any more, so all of it is shown.", figure.problems())
        self.assertNotIn("scalebar", [one["kind"] for one in figure.page.panels()[0].look["drawing"]])
        figure.set_dataset(key, in_nm.item_id)  # all of that one was shown
        self.assertEqual((area(), figure.problems()), ([-50.0, -50.0, 3000.0, 3000.0], []))

    def test_a_dataset_that_is_gone_gives_its_place_to_another(self) -> None:
        image = self.image("um", self.rng.random((30, 30)))
        in_nm = self.add_image("nm", self.rng.random((30, 30)), unit="nm", step=100.0)
        figure = self.figure()
        figure._timer.stop()
        key, gone = figure.page.panels()[0].key, image.item_id
        image.close()
        self.window.experiment.remove(gone)
        figure.look_again(at_once=True)
        figure.set_dataset(key, in_nm.item_id)
        self.assertEqual(figure.contents[key].area.width(), 3000.0)
        self.assertEqual(figure.problems(), [])

    def test_what_nobody_knows_of_a_curve_is_asked(self) -> None:
        first = self.graph("mu+", "mu-")
        item = self.item_of(first)
        x, plus = item.profile.x.values, item.profile.values

        def saved(source, values, name, details):
            window = self.window._saved_profile_viewer_for_item(source.item_id) or SimpleNamespace(item_id=source.item_id)
            return self.window._save_saved_profile_operation(window, x, values, name, details, display=False)

        ratio = saved(item, plus / (plus + 300.0), "asym", {"operation": "expression", "expression": "(w1-w2)/(w1+w2)"})
        smooth = saved(ratio, ratio.profile.values, "smooth", {"operation": "smoothing"})
        fine = saved(item, plus, "smooth", {"operation": "smoothing"})
        first.close()
        console = WaveConsole(self.window.script_session, mode="python")
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            console.push("calculated = W('mu+') / W('mu-')")
            console.push("copied = W('mu+').copy()")
        made = {one.name: one for one in self.window.experiment.items()}
        for one, known in ((ratio, False), (smooth, False), (fine, True), (made["calculated"], False), (made["copied"], True)):
            window = self.window.display_saved_profile(one)
            figure = self.figure()
            figure._timer.stop()
            with self.subTest(one.name):
                self.assertEqual("Intensity (counts)" in self.texts(figure), known)
                self.assertEqual("name?" in self.texts(figure), not known)
                self.assertEqual([] if known else ["An axis has no name: double-click “name?”."], figure.problems())
            figure.close()
            window.close()

    def test_the_part_of_complex_values_has_its_name(self) -> None:
        x = np.linspace(0.0, 1.0, 50)
        curve = xr.DataArray(5.0 * np.exp(3j * x), dims=("x",), coords={"x": x}, attrs={"long_name": "Amplitude", "units": "A"})
        item = self.window.experiment.add_profile(curve, name="cx", kind="wave")
        window = self.window.display_saved_profile(item)
        for view, title in (
            ("phase", "Phase (rad)"), ("magnitude", "Magnitude (A)"), ("imaginary", "Imaginary part (A)"), ("real_imaginary", "Signal (A)"),
        ):
            window.set_curve_view(view)
            self.assertEqual(window.plot_widget.getPlotItem().getAxis("left").labelText, title)
            figure = self.figure()
            self.assertIn(title, self.texts(figure))
            figure.close()
        window.set_curve_view("phase")
        saved = self.window._save_saved_profile_operation(window, x, 3.0 * x, "smooth", {"operation": "smoothing"}, display=False)
        self.assertEqual((saved.profile.attrs["long_name"], saved.profile.attrs["units"]), ("Phase", "rad"))

    def test_a_step_on_one_chunk_names_no_other(self) -> None:
        item = self.add_image("4d", self.rng.random((3, 1, 12, 12)) + 5.0, long_name="Intensity", units="counts")
        self.assertEqual(quantity_of(item, item.stack), "Intensity (counts)")
        attrs = item.full_stack.data_array.attrs
        for chunks, name in (([1], ""), ([0, 1, 2], "Mask"), ("all", "Mask")):
            attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{"operation": "threshold_image", "output": "binary", "chunks": chunks}]
            self.assertEqual(quantity_of(item, item.stack), name, chunks)

    def test_a_shared_color_bar_has_one_name(self) -> None:
        for number, name in enumerate("ab"):
            image = self.image(name, place=(560 * number, 0))
            image.viewer.hist.gradient.loadPreset("viridis")
            image.viewer.hist.setLevels(-1.0, 1.0)
        figure = self.figure()
        figure._timer.stop()
        first, second = [panel.key for panel in figure.page.panels()]
        bars = lambda: [one.choices.color_bar for one in figure.laid.panels]
        self.assertEqual(bars(), [False, True])
        figure.set_word(second, "bar", "XMCD asymmetry")  # it is the bar of both
        self.assertEqual(bars(), [False, True])
        self.assertEqual([panel.words for panel in figure.page.panels()], [{"bar": "XMCD asymmetry"}] * 2)
        figure.set_word(first, "bar", "Height (nm)")
        self.assertEqual(bars(), [True, True])
        self.assertIn("Height (nm)", self.texts(figure, 0))
        figure.set_word(second, "bar", "Height (nm)")
        self.assertEqual(bars(), [False, True])
        self.assertEqual(figure.problems(), [])

    def test_a_figure_brought_along_has_its_words_and_times(self) -> None:
        self.graph("C+", "C-")
        self.image("map", place=(700, 0))
        figure = self.figure()
        figure._timer.stop()
        panel = next(panel for panel in figure.page.panels() if panel.kind == "graph")
        for key in [key for key in figure.laid.of(panel.key).drawn.said if key.startswith("curve")]:
            figure.set_word(panel.key, key, f"sigma {figure.laid.of(panel.key).drawn.said[key][-1]}")
        modified = {one.key: figure.context.modified(one) for one in figure.page.panels()}
        figure.page.exported = {"utc": max(modified.values()), "file": "f.pdf", "modified": modified}
        figure.keep()
        before = self.window.experiment.get_figure(figure.figure_id)
        self.assertEqual(figure.problems(), [])
        copy = self.whole_experiment_copied()
        after = self.window.experiment.get_figure(copy.figure_id)
        self.assertNotEqual(copy.figure_id, figure.figure_id)
        self.assertEqual((after.created_utc, after.modified_utc), (before.created_utc, before.modified_utc))
        self.assertEqual([text for text in self.texts(copy, copy.page.panels().index(copy.page.panel(panel.key))) if "sigma" in text], ["sigma +", "sigma -"])
        self.assertEqual(copy.problems(), [])
        # One that had changed since the file is said in the copy, too.
        figure.page.exported["modified"][panel.key] = "2001-01-01T00:00:00+00:00"
        figure.keep()
        self.assertEqual(len(figure.problems()), 1)
        self.assertEqual(self.whole_experiment_copied().problems(), figure.problems())

    def test_many_curves_get_one_legend(self) -> None:
        graph = self.graph(*(f"c{n}" for n in range(12)))
        graph._set_dropped_profile_visible(3, False)
        refresh = type(graph)._refresh_profile_legend
        with patch.object(type(graph), "_refresh_profile_legend", autospec=True, side_effect=refresh) as legends:
            figure = self.figure()
        self.assertLess(legends.call_count, 6)  # not one for each curve
        self.assertEqual(len(figure.contents[figure.page.panels()[0].key].curves), 11)


class KeptTests(FigureTestCase):
    def test_what_a_graph_looked_like_stays_after_open(self) -> None:
        """Its first curve was black again, and a second later that of the page, too."""
        graph = self.graph("C+", "C-", "C0", place=(600, 0))
        graph._profile_graph_set_target_color("main", "#aa0000")
        graph._profile_graph_set_target_color("dropped:0", "#00aa00")
        graph._set_dropped_profile_visible(1, False)
        graph.plot_widget.getPlotItem().setLogMode(y=True)  # no graph keeps this, but the page does
        QTest.qWait(50)
        figure = self.figure()
        figure.settle()
        record = figure.page.record()
        styles = [target["style"] for target in graph._profile_graph_style_targets()]
        self.save_and_open()
        [again] = self.window.figure_windows.values()
        window = again.followed(again.page.panels()[0].key)
        self.assertEqual([target["style"] for target in window._profile_graph_style_targets()], styles)
        self.assertEqual([entry.get("visible", True) for entry in window._dropped_profiles], [True, False])
        self.assertTrue(self._wait_until(lambda: not again._resting and not self.window._windows_settle_timer.isActive()))
        self.assertEqual(again.page.record(), record)
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        window._profile_graph_set_target_color("main", "#0000aa")
        self.assertTrue(self._wait_until(lambda: "#0000aa" in str(again.page.record())))

    def test_a_figure_comes_back_with_the_experiment(self) -> None:
        image = self.image("a", self.rng.random((3, 20, 20)))
        image.set_frame(1)
        image.viewer.drawing_layer.add_record({"kind": "text", "pin": "image", "points": [[0.4, 0.4]], "text": "here", "style": {}})
        graph = self.graph("C+", "C-", place=(600, 0))
        graph._profile_graph_set_target_color("main", "#aa0000")
        figure = self.figure()
        figure.set_word(figure.page.panels()[1].key, "left", "Yield")
        record, picture = figure.page.record(), figure.view.picture()
        self.save_and_open()
        [again] = self.window.figure_windows.values()
        self.assertEqual(again.windowTitle(), "Figure 1")
        self.assertTrue(again.isVisible())
        self.assertEqual(again.page.record(), record)
        self.assertEqual(again.view.picture(), picture)
        # Its windows are back, and it follows them: nothing has changed by that.
        self.assertTrue(all(again.followed(panel.key) is not None for panel in again.page.panels()))
        self.assertTrue(self._wait_until(lambda: not self.window._windows_settle_timer.isActive()))
        again._resting.clear()
        again.look_again()
        again.look_again()
        self.assertEqual(again.page.record(), record)
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        window = again.followed(again.page.panels()[0].key)
        window.viewer.hist.setLevels(0.4, 0.6)
        again.look_again(at_once=True)
        self.assertEqual(again.contents[again.page.panels()[0].key].levels, (0.4, 0.6))
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_a_closed_figure_never_changes_its_look(self) -> None:
        image = self.image()
        figure = self.figure()
        key, levels = figure.figure_id, figure.contents[figure.page.panels()[0].key].levels
        figure.close()
        self.assertEqual(self.window.figure_windows, {})
        image.viewer.hist.setLevels(0.45, 0.55)
        again = self.window.open_figure(key)
        self.assertEqual(again.contents[again.page.panels()[0].key].levels, levels)
        self.assertIsNone(again.followed(again.page.panels()[0].key))
        self.assertIs(self.window.open_figure(key), again)  # one window each
        again.choose(again.page.panels()[0].key)
        self.assertFalse(again.lbl_kept.isHidden())
        again.show_window()  # as the panel looks, not as the open one does
        self.assertEqual(again.contents[again.page.panels()[0].key].levels, levels)
        self.assertNotIn(again.followed(again.page.panels()[0].key), (None, image))
        self.assertIsNone(self.window.open_figure("no such figure"))

    def test_a_panel_kept_by_undo_stays_so_after_open(self) -> None:
        image, _other = self.image("a"), self.image("b", place=(560, 0))
        image.viewer.hist.setLevels(0.0, 1.0)
        figure = self.figure()
        figure._timer.stop()
        image.viewer.hist.setLevels(0.2, 0.4)
        figure.look_again(at_once=True)
        figure.undo()
        self.save_and_open()
        figure = next(iter(self.window.figure_windows.values()))
        figure._timer.stop()
        first, second = figure.page.panels()
        self.assertIsNone(figure.followed(first.key))
        self.assertIsNotNone(figure.followed(second.key))
        window = next(window for _key, window in self.window._all_stack_display_entries() if window.item_id == first.item_id)
        window.viewer.hist.setLevels(0.7, 0.8)
        figure.look_again(at_once=True)
        self.assertEqual(figure.contents[first.key].levels, (0.0, 1.0))

    def test_what_is_typed_when_athina_quits_is_asked_about(self) -> None:
        self.image("a")
        self.graph("C+", "C-", place=(560, 0))
        figure = self.figure()
        self.assertTrue(self.window.save_experiment_file(self.folder / "q.h5"))
        one = next(one for one in figure.laid.panels if one.panel.kind == "graph")
        key = next(key for key in one.drawn.words if key.startswith("curve"))
        figure.view.edit_word(one, key)
        figure.view.editor.setText("left polarized")
        words = []

        def leaves(_action="closing") -> bool:
            words.extend(cell[0]["words"].get(key) for row in self.kept(figure)["rows"] for cell in row["cells"])
            return False

        self.window._suppress_close_save_prompt = False
        try:
            with patch.object(self.window, "_confirm_unsaved_experiment_changes", side_effect=leaves) as asked:
                with patch.object(self.window, "_goes_on_without_browser", return_value=False):
                    self.window.close()
                self.assertEqual(asked.call_count, 1)
                self.assertIn("left polarized", words)
                self.assertIn(figure.figure_id, self.window.figure_windows)  # it stayed open
                self.assertFalse(self.window._confirm_replace_experiment_with_unsaved_changes("opening another"))
        finally:
            self.window._suppress_close_save_prompt = True

    def test_a_change_just_before_closing_is_kept(self) -> None:
        image = self.image()
        figure = self.figure()
        image.viewer.hist.setLevels(0.4, 0.6)
        figure.close()
        [kept] = self.window.experiment.figures()
        self.assertEqual(kept.record["rows"][0]["cells"][0][0]["look"]["display_state"]["levels"], [0.4, 0.6])

    def test_a_change_just_before_saving_is_in_the_file(self) -> None:
        image = self.image()
        figure = self.figure()
        image.viewer.hist.setLevels(0.4, 0.6)
        path = self.folder / "experiment.h5"
        self.assertTrue(self.window.save_experiment_file(path))
        [kept] = load_experiment_hdf5(path).figures()
        self.assertEqual(kept.record["rows"][0]["cells"][0][0]["look"]["display_state"]["levels"], [0.4, 0.6])
        self.assertFalse(self.window._experiment_has_unsaved_changes())

    def test_an_older_athina_and_the_recovery_copy_keep_it(self) -> None:
        self.image()
        figure = self.figure()
        path = save_experiment_hdf5(self.window.experiment.snapshot(), self.folder / "copy.h5")
        with h5py.File(path) as h5:  # where an athina that knows no figures reads and writes everything
            self.assertIn(FIGURES_METADATA_KEY, json.loads(h5["metadata"][()]))
            self.assertEqual(int(h5.attrs["format_version"]), 2)
        experiment = load_experiment_hdf5(path)
        self.assertEqual(experiment.figures()[0].record, self.kept(figure))
        self.assertEqual(experiment.figures()[0].title, "Figure 1")

    def test_the_list_in_the_experiment(self) -> None:
        experiment = Experiment()
        first, second = experiment.add_figure(), experiment.add_figure("Phase diagram", {"width": 90.0})
        third = experiment.add_figure("phase  diagram")
        self.assertEqual([figure.title for figure in experiment.figures()], ["Figure 1", "Phase diagram", "phase diagram 2"])
        self.assertEqual(experiment.update_figure(first.figure_id, title="Phase diagram").title, "Phase diagram 3")
        self.assertEqual(experiment.update_figure(second.figure_id, record={"width": 91.0}).title, "Phase diagram")
        self.assertEqual(experiment.get_figure(second.figure_id).record, {"width": 91.0})
        with self.assertRaises(KeyError):
            experiment.update_figure("none", title="x")
        self.assertIsNone(experiment.remove_figure("none"))
        for figure in (first, second, third):
            self.assertEqual(experiment.remove_figure(figure.figure_id).figure_id, figure.figure_id)
        self.assertEqual((experiment.figures(), experiment.metadata), ([], {}))
        experiment.metadata[FIGURES_METADATA_KEY] = "damaged"
        self.assertEqual(experiment.figures(), [])

    def test_a_panel_whose_dataset_was_removed_says_so(self) -> None:
        image, other = self.image("iXMCD"), self.image("other", place=(600, 0))
        figure = self.figure()
        place = figure.laid.panels[0].box.place
        self.window._remove_items_now([self.item_of(image)])
        figure.look_again()
        one = figure.laid.panels[0]
        self.assertEqual(one.message, "iXMCD is no longer here")
        for value, wanted in zip(one.box.place, place):
            self.assertAlmostEqual(value, wanted, places=1)  # it keeps its place
        self.assertIn("(a): iXMCD is no longer here.", figure.facts.text())
        figure.grab()
        with patch.object(QMessageBox, "information") as told, patch.object(ExportFigureDialog, "exec") as asked:
            self.assertFalse(figure.export_graphics())
        self.assertIn("iXMCD is no longer here", told.call_args.args[2])
        asked.assert_not_called()
        figure.choose(one.panel.key)
        self.assertEqual(figure.cmb_data.currentText(), "iXMCD (removed)")
        figure.show_window()  # says so, and no error
        self.save_and_open()
        [again] = self.window.figure_windows.values()
        self.assertEqual(again.laid.panels[0].message, "iXMCD is no longer here")
        again.set_dataset(again.page.panels()[0].key, other.item_id)
        self.assertEqual(again.messages, {})

    def test_deleting_a_figure_asks(self) -> None:
        self.image()
        figure = self.figure()
        for answer, left in ((QMessageBox.StandardButton.Cancel, 1), (QMessageBox.StandardButton.Yes, 0)):
            with patch.object(QMessageBox, "question", return_value=answer) as asked:
                self.window.delete_figure(figure.figure_id)
            asked.assert_called_once()
            self.assertEqual(len(self.window.experiment.figures()), left)
        self.assertEqual(self.window.figure_windows, {})
        self.assertEqual(len(self.window.experiment.items()), 1)

    def test_it_closes_with_its_experiment(self) -> None:
        self.image()
        figure = self.figure()
        self.window._mark_experiment_clean()
        self.window.create_new_experiment()
        self.assertEqual(self.window.figure_windows, {})
        self.assertFalse(QApplication.activeWindow() is figure)
        self.assertEqual(self.window.experiment.figures(), [])


class ExportTests(FigureTestCase):
    def export(self, figure, kind="PDF", name=None):
        def save(dialog) -> int:
            dialog.cmb_format.setCurrentIndex(dialog.cmb_format.findData(kind))
            if name:
                dialog.edit_path.setText(str(self.folder / name))
            self.offered = dialog.edit_path.text()
            dialog.accept()
            return dialog.result()

        with patch.object(ExportFigureDialog, "exec", save), patch("pyathina.figure_window.export_folder", return_value=self.folder):
            return figure.export_graphics()

    def test_the_files_and_what_changed_since(self) -> None:
        image = self.image("a")
        graph = self.graph("C+", place=(600, 0))
        figure = self.figure()
        for kind, suffix in (("PDF", ".pdf"), ("SVG", ".svg"), ("TIFF", ".tif"), ("PNG", ".png")):
            self.assertTrue(self.export(figure, kind))
            self.assertTrue((self.folder / f"Figure 1{suffix}").is_file())
        about = QImage(str(self.folder / "Figure 1.png")).text("Description")
        self.assertIn("(a) root/a; colors from", about)
        self.assertIn("(b) root/C+", about)
        self.assertTrue(figure.facts.text().endswith("Fits Physical Review."), figure.facts.text())
        QTest.qWait(5)
        item = self.item_of(image)
        self.window.experiment.update_stack(item.item_id, stack_of(self.rng.random((24, 24)), name="a"))
        self.window.experiment.touch(item.item_id)
        figure.look_again(at_once=True)
        self.assertRegex(figure.facts.text(), r"\(a\) changed since the file of \d+ \w+\.")
        self.assertIsNotNone(graph)

    def test_a_file_that_is_there_and_one_the_data_came_from(self) -> None:
        from PIL import Image

        source = self.folder / "Figure 1.png"
        Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(source)
        content = source.read_bytes()
        self.window.load_workspace_paths([str(source)])
        self.window.display_experiment_item(self.window.experiment.items()[-1].item_id)
        figure = self.figure()
        with patch("pyathina.export_dialogs.QMessageBox.warning") as refused:
            self.assertFalse(self.export(figure, "PNG", "Figure 1.png"))
        refused.assert_called_once()
        self.assertEqual(source.read_bytes(), content)
        (self.folder / "there.pdf").write_bytes(b"old")
        with patch("pyathina.export_dialogs.ask_replace_file", return_value=False) as asked:
            self.assertFalse(self.export(figure, "PDF", "there.pdf"))
        asked.assert_called_once()
        self.assertEqual((self.folder / "there.pdf").read_bytes(), b"old")

    def test_copy_for_a_slide(self) -> None:
        self.image()
        figure = self.figure()
        from pyathina.figure_clipboard import copy_window_figure

        self.assertTrue(copy_window_figure(figure))
        image = QApplication.clipboard().image()
        self.assertGreaterEqual(image.width(), 1900)
        self.assertAlmostEqual(image.width() / image.height(), figure.laid.width / figure.laid.height, places=2)

    def test_the_page_has_the_colors_of_the_windows(self) -> None:
        image = self.image("a", self.rng.random((9, 9)))
        image.viewer.hist.gradient.loadPreset("viridis")
        image.viewer.hist.setLevels(0.2, 0.7)
        figure = self.figure()
        panel = figure.page.panels()[0]
        figure.choose(panel.key)
        figure._set_option("scale", "none")
        figure._set_option("color_bar", False)
        self.export(figure, "PNG")
        page = qimage_rgb_array(QImage(str(self.folder / "Figure 1.png")))
        seen = qimage_rgb_array(image.viewer.grab().toImage())
        plot = image.viewer.plot.vb.sceneBoundingRect()
        left, top, wide, high = (value * 600.0 / 25.4 for value in figure.laid.panels[0].box.place)
        for row in range(9):
            for column in range(9):
                x, y = (column + 0.5) / 9, (row + 0.5) / 9
                self.assertEqual(
                    tuple(page[int(top + y * high), int(left + x * wide)]),
                    tuple(seen[int(plot.top() + y * plot.height()), int(plot.left() + x * plot.width())]), (row, column),
                )


if __name__ == "__main__":
    unittest.main()
