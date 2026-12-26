"""Window > Window Title… (⌘Y): a title of the user's own for an image window
or a graph, as Igor's Window Control. The dataset keeps its name, an empty
title brings the usual one back, and the title is kept with the window: in
the experiment and in a saved graph."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QImage, QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from pyathina.angle_histogram import AngleHistogramWindow, AngleSeriesWindow
from pyathina.domain_polar import DomainPolarPlotWindow
from pyathina.figure_export import FigureSettings
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_titles import (
    MAX_TITLE_LENGTH,
    OwnTitle,
    WINDOW_TITLE_KEY,
    WINDOW_TITLE_SHORTCUT,
    WindowTitleDialog,
)
from pyathina.xpsprofile import XPSProfileWindow
from pyathina.zprofile import TProfileWindow, ZProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class Titled(OwnTitle, QMainWindow):
    """The smallest window with a title of its own."""


class OwnTitleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = Titled()
        self.addCleanup(dispose, self.window)
        self.window.setWindowTitle("map")

    def test_the_users_title_stays_through_changes_of_the_usual_one(self) -> None:
        window = self.window
        self.assertEqual((window.windowTitle(), window.own_title), ("map", ""))
        window.set_own_title("  Domains,\t2nd\nfit ")
        self.assertEqual(window.windowTitle(), "Domains, 2nd fit")
        window.setWindowTitle("renamed")  # its dataset was renamed
        self.assertEqual(window.windowTitle(), "Domains, 2nd fit")
        self.assertEqual(window.usual_title, "renamed")
        window.set_own_title("")
        self.assertEqual((window.windowTitle(), window.own_title), ("renamed", ""))
        window.setWindowTitle("map")
        self.assertEqual(window.windowTitle(), "map")

    def test_the_usual_title_is_no_title_of_ones_own(self) -> None:
        # OK without a change must not freeze the title: it follows its
        # dataset's name as before.
        self.window.set_own_title("map")
        self.assertEqual(self.window.own_title, "")
        self.window.setWindowTitle("renamed")
        self.assertEqual(self.window.windowTitle(), "renamed")

    def test_what_a_file_holds_instead_of_a_title_is_left_out(self) -> None:
        for value in (None, 5, {"a": 1}, ["x"], "", " \t "):
            with self.subTest(value=value):
                self.window.set_own_title("Domains")
                self.window.set_own_title(value)
                self.assertEqual(self.window.windowTitle(), "map")

    def test_the_dialog_starts_with_the_title_shown(self) -> None:
        dialog = WindowTitleDialog(self.window)
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.edit_title.text(), "map")
        self.assertEqual(dialog.edit_title.selectedText(), "map")
        self.window.set_own_title("Domains")
        dialog = WindowTitleDialog(self.window)
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.edit_title.text(), "Domains")
        # Emptied, it shows what OK brings back.
        self.assertEqual(dialog.edit_title.placeholderText(), "map")
        dialog.edit_title.clear()
        self.assertEqual(dialog.title(), "")

    def test_long_titles(self) -> None:
        dialog = WindowTitleDialog(self.window)
        self.addCleanup(dispose, dialog)
        dialog.edit_title.clear()
        dialog.edit_title.insert("x" * 1000)  # a page pasted by mistake
        self.assertEqual(len(dialog.title()), MAX_TITLE_LENGTH)
        # A usual title may be longer: OK does not cut it.
        for name in ("name_" * 100, "\N{MICROSCOPE}" * 150):
            with self.subTest(name=name[:5]):
                self.window.setWindowTitle(name)
                dialog = WindowTitleDialog(self.window)
                self.addCleanup(dispose, dialog)
                self.window.set_own_title(dialog.title())
                self.assertEqual((self.window.windowTitle(), self.window.own_title), (name, ""))

    def test_the_windows_that_take_a_title(self) -> None:
        # athina's own setWindowTitle calls go through OwnTitle in each.
        for window_class in (
            StackDisplayWindow,
            LineProfileWindow,
            XPSProfileWindow,
            ZProfileWindow,
            TProfileWindow,
            LineSliceWindow,
            SavedProfileWindow,
            SavedProfilesOverviewWindow,
            AngleHistogramWindow,
            AngleSeriesWindow,
            DomainPolarPlotWindow,
            PeakFitWindow,
        ):
            with self.subTest(window_class.__name__):
                self.assertIs(window_class.setWindowTitle, OwnTitle.setWindowTitle)

    def test_the_key(self) -> None:
        # ⌘Y, as in Igor; where Ctrl+Y is Redo (Windows), with Shift.
        self.assertEqual(
            WINDOW_TITLE_SHORTCUT,
            "Ctrl+Y" if sys.platform == "darwin" else "Ctrl+Shift+Y",
        )
        if sys.platform != "darwin":  # (the tests' offscreen Qt has Windows' keys)
            self.assertNotIn(
                QKeySequence(WINDOW_TITLE_SHORTCUT),
                QKeySequence.keyBindings(QKeySequence.StandardKey.Redo),
            )


class WindowTitleTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def show_image(self, name: str = "xmld_angle_0", layers: int = 4) -> StackDisplayWindow:
        data = np.random.default_rng(len(name)).random((layers, 24, 32)) + 1.0
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        display = self.window.display_experiment_item(item_id)
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        return display

    def draw_line(self, display: StackDisplayWindow) -> None:
        display.viewer._set_line_roi_points(QPointF(5.0, 8.0), QPointF(25.0, 12.0))
        display.viewer.set_line_profile_defined(True)

    def ask(self, typed: str | None, run=None) -> WindowTitleDialog | None:
        """Run Window Title… (or ``run``) and type into its dialog (None:
        cancel); the dialog, or None when none opened."""
        shown = []

        def answer() -> None:
            dialog = QApplication.activeModalWidget()
            if not isinstance(dialog, WindowTitleDialog):
                return
            shown.append(dialog)
            if typed is None:
                dialog.reject()
                return
            dialog.edit_title.setText(typed)
            dialog.buttons.button(dialog.buttons.StandardButton.Ok).click()

        QTimer.singleShot(0, answer)
        (run or (lambda: self.window.run_command("window_title")))()
        QTest.qWait(20)
        return shown[0] if shown else None

    def in_front(self, front):
        return patch.object(self.window, "_front_window", return_value=front)

    # ------------------------------------------------------------ the command
    def test_the_key_names_the_window_and_not_the_dataset(self) -> None:
        self.window.show()
        display = self.show_image()
        key = QKeySequence(WINDOW_TITLE_SHORTCUT)[0]
        self.assertIsNotNone(
            self.ask(
                "Domain directions",
                lambda: QTest.keyClick(display.viewer, key.key(), key.keyboardModifiers()),
            )
        )
        self.assertEqual(display.windowTitle(), "Domain directions")
        self.assertEqual(self.window.experiment.get(display.item_id).name, "xmld_angle_0")
        with self.in_front(display):
            self.window.window_menu.aboutToShow.emit()
        entry = self.window._window_menu_entries["window_title"][0]
        self.assertEqual(entry.text(), f"Window Title…\t{WINDOW_TITLE_SHORTCUT}")
        listed = [action.text() for action in self.window.window_menu.actions() if action.isChecked()]
        self.assertEqual(listed, ["Domain directions"])

    def test_cancel_and_ok_without_a_change_change_nothing(self) -> None:
        display = self.show_image()
        self.window._mark_experiment_clean()
        with self.in_front(display):
            self.assertIsNotNone(self.ask(None))
            self.assertIsNotNone(self.ask("xmld_angle_0"))
            self.assertEqual((display.windowTitle(), display.own_title), ("xmld_angle_0", ""))
            self.assertFalse(self.window._experiment_dirty)
            self.ask("Domains")
            self.assertTrue(self.window._experiment_dirty)  # asks to save at quitting

    def test_the_usual_title_comes_back_with_the_datasets_new_name(self) -> None:
        display = self.show_image()
        other = self.window.display_experiment_item(display.item_id)  # a second window
        with self.in_front(display):
            self.ask("Domains")
        self.assertEqual((display.windowTitle(), other.windowTitle()), ("Domains", "xmld_angle_0"))
        self.window.rename_experiment_item(display.item_id, "directions")
        self.assertEqual((display.windowTitle(), other.windowTitle()), ("Domains", "directions"))
        with self.in_front(display):
            self.ask("")
        self.assertEqual(display.windowTitle(), "directions")

    def test_which_window_it_names(self) -> None:
        window = self.window
        window.show()
        self.assertIsNone(window._window_to_title())
        window.window_menu.aboutToShow.emit()
        entry = window._window_menu_entries["window_title"][0]
        self.assertFalse(entry.isEnabled())
        image = self.show_image()
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        graph = window.line_profile_window
        for front in (image, graph):
            with self.in_front(front):
                self.assertIs(window._window_to_title(), front)
        # The Data Browser (on Windows and Linux the menu bar is there) and
        # the panels: the image window or graph that was in front last.
        window.show_workplace_spaces()
        window.toggle_drawing_tools()
        for last in (image, graph):
            last.activateWindow()
            QTest.qWait(20)
            for front in (
                None,
                window,
                window.processing_window,
                window.one_d_operations_window,
                window.spaces_panel,
                window.drawing_palette,
            ):
                with self.subTest(last=last.windowTitle(), front=front), self.in_front(front):
                    self.assertIs(window._window_to_title(), last)
        graph.close()  # the active image, then
        with self.in_front(window):
            self.assertIs(window._window_to_title(), image)
        # Another tool's window has its own title: not some window behind it.
        window._set_active_window(image.item_id, image)
        window.toggle_shortcut_cheatsheet()
        self.assertIsNotNone(window.shortcut_cheatsheet)
        with self.in_front(window.shortcut_cheatsheet):
            self.assertIsNone(window._window_to_title())
            self.assertIsNone(self.ask("x"))
            window.window_menu.aboutToShow.emit()
            self.assertFalse(entry.isEnabled())
        image.close()
        with self.in_front(window):
            self.assertIsNone(window._window_to_title())

    def test_the_panels_say_the_new_title(self) -> None:
        window = self.window
        window.show()
        image = self.show_image()
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        graph = window.line_profile_window
        window.show_workplace_spaces()
        graph.activateWindow()
        QTest.qWait(20)
        with self.in_front(graph):
            self.ask("Across the wall")
        self.assertIn("Across the wall", window.one_d_operations._target_label_text)
        # The Data Browser's menu that adds a saved profile to an open graph.
        self.assertEqual(
            [label for label, _graph in window._profile_append_graph_targets()],
            ["Across the wall"],
        )
        self.assertIn("Across the wall", window.spaces_panel.lbl_window.text())
        window.toggle_drawing_tools()  # on the window in front
        self.assertIn("Across the wall", window.drawing_palette.lbl_target.text())
        image.activateWindow()
        QTest.qWait(20)
        with self.in_front(image):
            self.ask("Domains")
        self.assertIn("Domains", window.drawing_palette.lbl_target.text())

    def test_a_long_title_widens_nothing(self) -> None:
        # The Spaces panel became as wide as a title (or dataset name)
        # without spaces.
        window = self.window
        window.show()
        image = self.show_image()
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        graph = window.line_profile_window
        window.show_workplace_spaces()
        window.toggle_drawing_tools()
        window._show_1d_operations_window()
        QTest.qWait(50)
        shown = (
            window, image, graph, window.spaces_panel,
            window.drawing_palette, window.one_d_operations_window,
        )

        def widths() -> list[tuple[int, int]]:
            return [(entry.width(), entry.minimumSizeHint().width()) for entry in shown]

        before = widths()
        title = "x" * MAX_TITLE_LENGTH
        for named in (graph, image):
            named.activateWindow()
            QTest.qWait(20)
            with self.in_front(named):
                self.ask(title)
            self.assertEqual(named.windowTitle(), title)
            self.assertEqual(window.spaces_panel.lbl_window.toolTip(), title)
            QTest.qWait(50)
            self.assertEqual(widths(), before)

    # ------------------------------------------------ what names the dataset
    def test_figures_and_profiles_name_the_dataset(self) -> None:
        image = self.show_image()
        image.set_own_title("Domains")
        self.assertEqual(image.figure_metadata()["Dataset"], "xmld_angle_0")
        copied = image._render_displayed_image(400)
        self.assertEqual(copied.text("Dataset"), "xmld_angle_0")
        self.draw_line(image)
        self.window.plot_line_profile(source_display=image)
        self.window.line_profile_window.set_own_title("Across the wall")
        self.window.line_profile_window.btn_save_profile.click()
        saved = [item for item in self.window.experiment.items() if item.profile is not None]
        self.assertEqual([item.name for item in saved], ["xmld_angle_0_lprof"])
        self.window.plot_line_slice(source_display=image)
        plane = self.window.line_slice_window
        plane.set_own_title("Energy against distance")
        self.assertEqual(plane._render_displayed_image(400).text("Dataset"), "Plane profile")
        # A line across the plane profile: its source is the dataset.
        plane._source_name, plane._analysis_metadata = "", None
        plane.viewer._set_line_roi_points(QPointF(2.0, 0.5), QPointF(15.0, 2.5))
        plane.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        line = self.window.line_profile_window
        texts = f"{line._source_name} {line._analysis_metadata}"
        self.assertNotIn("Energy against distance", texts)
        self.assertEqual(line._source_name, "Plane profile")

    def test_an_exported_figure_has_the_windows_title(self) -> None:
        image = self.show_image()
        image.set_own_title("Domains: a/b")
        with patch("pyathina.stack_display.ExportGraphicsDialog") as dialog:
            dialog.return_value.exec.return_value = 0
            image.export_graphics()
        self.assertEqual(Path(dialog.call_args.args[0]).name, "Domains_ a_b")
        self.assertEqual(dialog.call_args.kwargs["title"], "Domains: a/b")

    def test_exported_files_say_the_title_and_the_dataset(self) -> None:
        image = self.show_image()

        def says(path: Path) -> str:
            if path.suffix == ".png":
                picture = QImage(str(path))
                return f"{picture.text('Title')} | {picture.text('Dataset')}"
            # Text in a PDF is UTF-16, with a backslash before each bracket.
            data = path.read_bytes().replace(b"\x00", b"").replace(b"\\", b"")
            return data.decode("utf-8", "replace")

        with tempfile.TemporaryDirectory() as directory:
            for format_name in ("PNG", "SVG", "PDF"):
                with self.subTest(format_name):
                    path = Path(directory) / f"figure.{format_name.lower()}"
                    settings = FigureSettings(
                        format=format_name, width_pt=200.0, height_pt=150.0, dpi=72.0
                    )
                    image.set_own_title("")
                    image.write_figure(path, settings)
                    self.assertIn("xmld_angle_0", says(path))
                    self.assertNotIn("(xmld_angle_0)", says(path))  # not twice in a PDF
                    image.set_own_title("Domains")
                    image.write_figure(path, settings)
                    self.assertIn("Domains", says(path))
                    self.assertIn("xmld_angle_0", says(path))

    # ------------------------------------------------------------ kept with it
    def test_titles_are_kept_with_the_experiment(self) -> None:
        window = self.window
        image = self.show_image()
        second = window.display_experiment_item(image.item_id)
        plain = self.show_image("plain")
        window._set_active_window(image.item_id, image)
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        window.line_profile_window.btn_save_profile.click()
        image.viewer.set_selection_geometry({"type": "circle", "bounds": [4.0, 4.0, 10.0, 10.0]})
        window.plot_z_profile(source_display=image)
        window.plot_line_slice(source_display=image)
        profile = next(item for item in window.experiment.items() if item.profile is not None)
        window.display_experiment_item(profile.item_id)
        window.show_saved_profiles_overview(image.item_id)
        QTest.qWait(50)

        def titled() -> dict:
            return {
                "image": window.stack_display_windows[image.item_id],
                "second": next(iter(window.additional_stack_display_windows.values())),
                "line": window.line_profile_window,
                "z": window.z_profile_window,
                "plane": window.line_slice_window,
                "profile": window._all_saved_profile_entries()[0][1],
                "overview": window.saved_profile_overview_windows[image.item_id],
            }

        usual = {name: entry.windowTitle() for name, entry in titled().items()}
        self.assertIs(titled()["second"], second)
        for name, entry in titled().items():
            entry.set_own_title(f"my {name}")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "titles.h5"
            self.assertTrue(window.save_experiment_file(path))
            with patch.object(
                window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True
            ):
                window.create_new_experiment()
                # The next experiment's windows start with the usual titles.
                self.assertEqual(
                    [entry.own_title for entry in (
                        window.line_profile_window, window.z_profile_window, window.line_slice_window,
                    ) if entry is not None and entry.own_title],
                    [],
                )
                self.assertTrue(window.open_experiment_file(path))
            QTest.qWait(50)
            self.assertEqual(
                {name: entry.windowTitle() for name, entry in titled().items()},
                {name: f"my {name}" for name in usual},
            )
            for name, entry in titled().items():
                with self.subTest(name):
                    entry.set_own_title("")
                    self.assertEqual(entry.windowTitle(), usual[name])
            self.assertEqual(window.stack_display_windows[plain.item_id].own_title, "")

    def test_a_layout_without_titles_shows_the_usual_ones(self) -> None:
        # Experiments saved before, or a title that is none.
        image = self.show_image()
        state = self.window._image_window_state(image)
        self.assertNotIn(WINDOW_TITLE_KEY, state)
        for value in ({}, {WINDOW_TITLE_KEY: None}, {WINDOW_TITLE_KEY: 7}):
            image.set_own_title("Domains")
            self.window._restore_image_window_state(image, {**state, **value})
            self.assertEqual(image.windowTitle(), "xmld_angle_0")

    def test_a_saved_graph_has_its_title(self) -> None:
        image = self.show_image()
        image.set_own_title("Domains")
        with patch("pyathina.app_saved_graphs.graphs.ask_graph_name", return_value="Graph"):
            self.window.save_graph(image)
        image.close()
        self.app.processEvents()
        self.assertEqual(self.window.recreate_saved_graph("Graph").windowTitle(), "Domains")

    def test_a_title_ends_with_its_window(self) -> None:
        window = self.window
        image = self.show_image()
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        graph = window.line_profile_window
        graph.set_own_title("Across the wall")
        window.plot_line_profile(source_display=image)  # the same window again
        self.assertEqual(graph.windowTitle(), "Across the wall")
        # Out of sight in another space it is still open.
        graph._suppress_hidden_signal_once = True
        graph.hide()
        graph.show()
        self.assertEqual(graph.windowTitle(), "Across the wall")
        graph.close()
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        self.assertIs(window.line_profile_window, graph)  # shown again
        self.assertEqual(graph.windowTitle(), "Line profile")
        # Its image closed while another space hid the profile: the window is
        # used again for the next image.
        other = self.show_image("other")
        window._set_active_window(image.item_id, image)
        graph.set_own_title("Across the wall")
        graph._suppress_hidden_signal_once = True
        graph.hide()
        image.close()
        self.app.processEvents()
        window._set_active_window(other.item_id, other)
        self.draw_line(other)
        window.plot_line_profile(source_display=other)
        self.assertIs(window.line_profile_window, graph)
        self.assertEqual(graph.windowTitle(), "Line profile")
        # An image window is another one when its dataset is displayed again.
        image = window.display_experiment_item(image.item_id)
        image.set_own_title("Domains")
        image.close()
        self.app.processEvents()
        again = window.display_experiment_item(image.item_id)
        self.assertEqual(again.windowTitle(), "xmld_angle_0")
        window.show_angle_histogram()
        histogram = window.angle_histogram_window
        histogram.set_own_title("Directions")
        histogram.close()
        window.show_angle_histogram()
        self.assertEqual(histogram.windowTitle(), "Angle histogram")

    def test_the_saved_profiles_window_keeps_its_title_at_a_save(self) -> None:
        window = self.window
        image = self.show_image()
        self.draw_line(image)
        window.plot_line_profile(source_display=image)
        window.line_profile_window.btn_save_profile.click()
        window.show_saved_profiles_overview(image.item_id)
        first = window.saved_profile_overview_windows[image.item_id]
        first.set_own_title("Walls")
        window.line_profile_window.btn_save_profile.click()  # one more to show
        QTest.qWait(20)
        self.assertIs(window.saved_profile_overview_windows[image.item_id], first)
        self.assertEqual(first.windowTitle(), "Walls")


if __name__ == "__main__":
    unittest.main()
