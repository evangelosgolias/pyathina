"""The eleventh hunt, reader EM: what a random user with a judge beside him
came upon in the main window. The right answers are worked out by hand."""

from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6 import sip
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.analysis import get_analysis_metadata
from pyathina.app_layout import CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
from pyathina.drawing import DRAWING_METADATA_KEY
from pyathina.experiment import USER_NOTE_METADATA_KEY, Experiment
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.profileviewer import SavedProfileWindow
from pyathina.scripting import PyAthinaSession
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.wave_console import WaveConsole
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


class EmCase(MainWindowTestCase):
    """Datasets in a main window, and their image windows."""

    def _add(self, name: str, data, **attrs) -> str:
        stack = ImageStack(np.asarray(data, dtype=float), name=name)
        stack.data_array.attrs.update(attrs)
        return self.window.add_stack_to_experiment(stack)

    def _show(self, item_id: str):
        display = self.window.display_experiment_item(item_id)
        self.app.processEvents()
        return display


class ConsoleUndoNoteTests(unittest.TestCase):
    """EM2: the console's Undo left the note of the wave copied by Duplicate/O
    on an image, and threw away a note typed since."""

    def setUp(self) -> None:
        self.experiment = Experiment()
        for name in ("im1", "im2"):
            self.experiment.add_stack(ImageStack(np.ones((2, 3, 4)), name=name))
        for name in ("c1", "c2"):
            self.experiment.add_profile(xr.DataArray(np.ones(5), dims=("x",)), name=name, kind="Igor wave")
        self.console = WaveConsole(PyAthinaSession(self.experiment), mode="igor")

    def item(self, name: str):
        return next(item for item in self.experiment.items() if item.name == name)

    def note(self, name: str):
        return (self.item(name).metadata.get(USER_NOTE_METADATA_KEY) or {}).get("text")

    def type_note(self, name: str, text: str) -> None:
        """As the Data Browser stores it."""
        self.item(name).metadata[USER_NOTE_METADATA_KEY] = {"text": text}

    def run_line(self, line: str) -> None:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.console.push(line)

    def test_a_note_that_came_with_the_line_goes_with_it(self) -> None:
        for source, target in (("im1", "im2"), ("c1", "c2")):
            self.type_note(source, "of the source")
            for before in (None, "its own"):
                for line in (f"Duplicate/O {source}, {target}", f"Duplicate/O {source}, {target}; KillWaves {target}"):
                    with self.subTest(target=target, before=before, line=line):
                        self.item(target).metadata.pop(USER_NOTE_METADATA_KEY, None)
                        if before is not None:
                            self.type_note(target, before)
                        self.run_line(line)
                        self.run_line("Undo")
                        self.assertEqual(self.note(target), before)

    def test_a_note_typed_since_stays(self) -> None:
        for target in ("im2", "c2"):
            for before in (None, "old"):
                with self.subTest(target=target, before=before):
                    self.item(target).metadata.pop(USER_NOTE_METADATA_KEY, None)
                    if before is not None:
                        self.type_note(target, before)
                    self.run_line(f"{target} = 3")
                    self.type_note(target, "typed since")
                    self.run_line(f"{target} = 4")
                    for _ in range(2):
                        self.run_line("Undo")
                        self.assertEqual(self.note(target), "typed since")
                    values = self.item(target)
                    values = values.stack.data if values.stack is not None else values.profile.values
                    self.assertTrue((np.asarray(values) == 1.0).all())

    def test_line_by_line(self) -> None:
        for source, target in (("im1", "im2"), ("c1", "c2")):
            with self.subTest(target=target):
                self.type_note(source, "s")
                self.type_note(target, "a")
                lines = (f"Duplicate/O {source}, {target}", f'Note/K {target}, "x"', f"{target} = 4")
                notes = [self.note(target)]
                for line in lines:
                    self.run_line(line)
                    notes.append(self.note(target))
                self.assertEqual(notes, ["a", "s", "x", "x"])
                for right in ("x", "s", "a"):
                    self.run_line("Undo")
                    self.assertEqual(self.note(target), right)


class LineProfileCommandTests(EmCase):
    """EM3: Line Profile chosen on an image without a line took the open
    profile away from the image it was measured on."""

    def setUp(self) -> None:
        super().setUp()
        # Value 100 * layer + column, and 1000 more in the second image.
        z, _y, x = np.mgrid[:3, :8, :10].astype(float)
        self.first = self._show(self._add("first", 100.0 * z + x))
        self.second = self._show(self._add("second", 1000.0 + 100.0 * z + x))

    def _front(self, display) -> None:
        self.window._set_active_window(display.item_id, display)
        self.window._last_measurement_surface = "image"

    def _line(self, display, start, end) -> None:
        """A line drawn after Line Profile."""
        self._front(display)
        self.window.launch_line_profile_shortcut()
        display.viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
        display.viewer.set_line_profile_defined(True)
        display.viewer._emit_line_profile_finished()
        self.app.processEvents()

    def _row(self, layer: int, begin: int, end: int, more: float = 0.0):
        return more + 100.0 * layer + np.arange(begin, end + 1.0)

    def test_the_profile_stays_with_its_image_until_a_line_is_drawn(self) -> None:
        self._line(self.first, (1.0, 2.0), (6.0, 2.0))
        profile = self.window.line_profile_window
        np.testing.assert_allclose(profile._y, self._row(0, 1, 6))
        self._front(self.second)
        self.window.launch_line_profile_shortcut()  # no line there yet
        self.first.slider.setValue(2)
        np.testing.assert_allclose(profile._y, self._row(2, 1, 6))
        item = self.window.experiment.get(self.first.item_id)
        self.window.experiment.update_stack(item.item_id, ImageStack(item.stack.data * 2.0, name="first"))
        self.window._refresh_views_of_item(item)
        np.testing.assert_allclose(profile._y, 2.0 * self._row(2, 1, 6))
        self._line(self.second, (2.0, 5.0), (7.0, 5.0))
        np.testing.assert_allclose(profile._y, self._row(0, 2, 7, 1000.0))
        self.second.slider.setValue(1)
        np.testing.assert_allclose(profile._y, self._row(1, 2, 7, 1000.0))

    def test_closing_it_ends_both(self) -> None:
        self._line(self.first, (1.0, 2.0), (6.0, 2.0))
        self._front(self.second)
        self.window.launch_line_profile_shortcut()
        self.assertTrue(self.second.viewer._line_draw_mode)
        self.window.line_profile_window.close()
        self.assertFalse(self.second.viewer._line_draw_mode)  # waits for none
        self.assertFalse(self.first.viewer.line_profile_is_defined())

    def test_a_hidden_line_comes_back_with_its_profile(self) -> None:
        self._line(self.first, (1.0, 2.0), (6.0, 2.0))
        self._line(self.second, (2.0, 5.0), (7.0, 5.0))
        self.first.viewer.start_drawing("circle")  # hides the line
        self.assertFalse(self.first.viewer.has_line_profile_roi())
        self._front(self.first)
        self.window.launch_line_profile_shortcut()
        self.assertTrue(self.first.viewer.has_line_profile_roi())
        self.assertTrue(self.window.processing.chk_line_roi.isChecked())
        np.testing.assert_allclose(self.window.line_profile_window._y, self._row(0, 1, 6))

    def test_opened_again_it_shows_no_old_curve(self) -> None:
        self._line(self.first, (1.0, 2.0), (6.0, 2.0))
        profile = self.window.line_profile_window
        profile.close()
        self._front(self.second)
        self.window.launch_line_profile_shortcut()
        self.assertTrue(profile.isVisible())
        self.assertEqual(profile._y.size, 0)
        self.assertFalse(profile.btn_save_profile.isEnabled())
        self._line(self.second, (2.0, 5.0), (7.0, 5.0))
        np.testing.assert_allclose(profile._y, self._row(0, 2, 7, 1000.0))
        self.assertTrue(profile.btn_save_profile.isEnabled())


class SavedProfileMarkTests(EmCase):
    """EM4: an open image went on marking the saved profiles there had been
    before a console line, its Undo or a result made of one."""

    def setUp(self) -> None:
        super().setUp()
        self.image = self._show(self._add("im", np.arange(3 * 8 * 10.0).reshape(3, 8, 10)))
        self.viewer = self.image.viewer
        self.viewer.set_selection_geometry({"type": "rectangle", "bounds": [1.0, 1.0, 3.0, 3.0]})
        self.window.plot_z_profile()
        self.window.save_z_profile()  # im_zprof
        self.window.show_python_console()

    def _line(self, line: str, mode: str = "igor") -> None:
        console = self.window.python_console_window
        console.set_mode(mode)
        console.input.setText(line)
        console.execute_current()
        self.app.processEvents()

    def _marks(self, hidden: bool = False) -> list[str]:
        return sorted(
            self.window.experiment.get(record["source"]).name
            for record in self.viewer.drawing_layer.records()
            if record["kind"] == "profile" and bool(record.get("hidden")) == hidden
        )

    def _overview(self) -> list[str]:
        overview = self.window.saved_profile_overview_windows[self.image.item_id]
        return sorted(item.name for item in overview.analyses)

    def test_killed_and_brought_back(self) -> None:
        self.window.show_saved_profiles_overview(self.image.item_id)
        self.assertEqual((self._marks(), self._overview()), (["im_zprof"], ["im_zprof"]))
        self._line("KillWaves im_zprof")
        self.assertEqual(self._marks(), [])
        self._line("Undo")
        self.assertEqual(self._marks(), ["im_zprof"])

    def test_what_is_made_of_a_saved_profile_has_a_hidden_mark(self) -> None:
        self.window.show_saved_profiles_overview(self.image.item_id)
        self._line("res = im_zprof + 1", "python")
        self._line("Duplicate/O im_zprof, w9")
        self._line("Duplicate/O im_zprof, res")
        self.assertEqual(self._marks(), ["im_zprof"])
        self.assertEqual(self._marks(hidden=True), ["res", "w9"])
        self.assertEqual(self._overview(), ["im_zprof", "res", "w9"])
        self._line("im_zprof = im_zprof * 2")  # its own mark stays
        self.assertEqual(self._marks(), ["im_zprof"])

    def test_an_image_made_of_a_plane_profile_too(self) -> None:
        self.viewer._set_line_roi_points(QPointF(1.0, 1.0), QPointF(6.0, 5.0))
        self.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice()
        self.window.save_plane_profile()
        self.assertEqual(self._marks(), ["im_pprof", "im_zprof"])
        plane = next(i for i in self.window.experiment.items() if i.name == "im_pprof")
        self.window._save_derived_image(plane.stack.copy(deep=True), name="made", kind="processed")
        self.assertEqual(self._marks(), ["im_pprof", "im_zprof"])
        self.assertEqual(self._marks(hidden=True), ["made"])

    def test_an_object_drawn_next_can_be_undone(self) -> None:
        self._line("res = im_zprof + 1", "python")
        layer = self.viewer.drawing_layer
        before = layer.records()
        layer.replace_records([*before, {
            "id": "r1", "kind": "rectangle", "pin": "data", "points": [[2.0, 2.0], [5.0, 5.0]],
        }])
        self.assertTrue(layer.can_undo())
        layer.undo()
        self.assertEqual([r["id"] for r in layer.records()], [r["id"] for r in before])

    def test_undo_of_setscale_takes_their_places_back(self) -> None:
        """EM21: with no window of the image open it left them on the scale
        that was taken back."""
        saved = next(i for i in self.window.experiment.items() if i.name == "im_zprof")

        def bounds() -> list[float]:
            return [float(v) for v in get_analysis_metadata(saved)["geometry"]["physical"]]

        before = bounds()
        for shown in (True, False):
            with self.subTest(window=shown):
                if not shown:
                    self.image.close()
                self._line('SetScale/P x, 0, 5, "nm", im')
                x, y, width, height = before
                np.testing.assert_allclose(bounds(), [5.0 * x, y, 5.0 * width, height])
                self._line("Undo")
                np.testing.assert_allclose(bounds(), before)

    def test_the_overview_goes_with_its_image(self) -> None:
        self.window.show_saved_profiles_overview(self.image.item_id)
        overview = self.window.saved_profile_overview_windows[self.image.item_id]
        self._line("KillWaves im")
        self.assertTrue(sip.isdeleted(overview) or not overview.isVisible())
        self.assertNotIn(self.image.item_id, self.window.saved_profile_overview_windows)


class HiddenProfileTests(EmCase):
    """EM5: a Z-profile that a space hid stayed what the 1D operations work
    on after its image was removed."""

    def test_the_1d_operations_let_go_of_it(self) -> None:
        window = self.window
        display = self._show(self._add("im", np.arange(3 * 8 * 10.0).reshape(3, 8, 10)))
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": [1.0, 1.0, 3.0, 3.0]})
        window.plot_z_profile()
        profile = window.z_profile_window
        # As a space that does not hold them hides both.
        for hidden in (profile, display):
            hidden._hidden_by_spaces_view = True
            hidden.hide()
        window._set_1d_operations_target(profile)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window.remove_experiment_items([display.item_id])
        self.assertIsNone(window._one_d_operations_target)
        self.assertIn("no", window.one_d_operations.lbl_target.text().lower())


class MetadataWindowTests(EmCase):
    """EM6: an open metadata window kept the drawing of when it was opened."""

    def test_it_shows_what_is_drawn(self) -> None:
        item_id = self._add("im", np.zeros((1, 8, 10)))
        layer = self._show(item_id).viewer.drawing_layer
        self.window.show_item_metadata(item_id)
        shown = self.window.metadata_windows[item_id].metadata_view

        def drawn() -> int:
            return len(shown._metadata["attrs"].get(DRAWING_METADATA_KEY, []))

        layer.replace_records([
            {"id": "r1", "kind": "rectangle", "pin": "data", "points": [[2.0, 2.0], [5.0, 5.0]]}
        ])
        self.assertTrue(self._wait_until(lambda: drawn() == 1))
        layer.undo()
        self.assertTrue(self._wait_until(lambda: drawn() == 0))


class LinkedLayerTests(EmCase):
    """EM7: a stack linked to another image went to that one's layer whenever
    the other was processed."""

    def test_only_a_step_moves_the_linked_window(self) -> None:
        window = self.window
        stack = self._show(self._add("stack", np.zeros((6, 8, 10))))
        single = self._show(self._add("single", np.zeros((1, 8, 10))))
        other = self._show(self._add("other", np.zeros((6, 8, 10))))
        for partner in (single, other):
            with self.subTest(partner.windowTitle()):
                stack.slider.setValue(4)
                window._link_views(
                    window._display_key_for_window(stack), window._display_key_for_window(partner)
                )
                item = window.experiment.get(partner.item_id)
                window.experiment.update_stack(
                    item.item_id, ImageStack(item.stack.data + 1.0, name=item.name)
                )
                window._refresh_views_of_item(item)
                self.assertEqual(stack.current_index, 4)
        other.slider.setValue(2)  # a step is followed
        self.assertEqual(stack.current_index, 2)


class AngleHistogramNameTests(EmCase):
    """EM8: the angle histogram went on naming its image by the old name."""

    def test_a_renamed_image(self) -> None:
        item_id = self._add("old name", np.linspace(-90.0, 90.0, 80).reshape(1, 8, 10))
        self._show(item_id)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        self.addCleanup(histogram.close)
        self.assertTrue(self._wait_until(lambda: "old name" in histogram.lbl_target.text()))
        self.window.rename_experiment_item(item_id, "new name")
        self.assertTrue(self._wait_until(lambda: "new name" in histogram.lbl_target.text()))


class OrphanNumberTests(EmCase):
    """EM9: the Orphans button went on counting the hidden window of a
    dataset that was removed."""

    def test_a_removed_dataset_is_not_counted(self) -> None:
        window = self.window
        displays = [self._show(self._add(name, np.zeros((1, 8, 10)))) for name in ("a", "b")]
        window.show_workplace_spaces()
        self.addCleanup(window.spaces_panel.close)
        # Both belong to no space, and the view hides them.
        window._workplace_spaces_state()["assignments"].clear()
        for display in displays:
            display._hidden_by_spaces_view = True
            display.hide()
        button = window.spaces_panel.btn_orphans
        self.assertTrue(self._wait_until(lambda: button.text() == "Orphans (2)"))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window.remove_experiment_items([displays[0].item_id])
        self.assertTrue(self._wait_until(lambda: button.text() == "Orphans (1)"))


class SumRulePointTests(unittest.TestCase):
    """EM11: a number typed twice beyond the limit of a sum rule point stayed
    in its box, while the point was at the limit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_box_says_where_the_point_is(self) -> None:
        window = SumRulesWindow()
        self.addCleanup(dispose, window)
        x = np.linspace(690.0, 740.0, 101)
        steps = 1.0 + 0.5 * (x > 706.0) + 0.25 * (x > 719.0)
        lines = np.exp(-((x - 707.0) / 1.5) ** 2) + 0.5 * np.exp(-((x - 720.0) / 1.5) ** 2)
        window.set_spectra(x, steps + 2.0 * lines, steps + 1.7 * lines)
        for index, typed, limit in ((0, 3.0, 690.0), (3, 9000.0, 740.0)):
            box = window.steps_editor.spin_for(index)
            for _ in range(2):
                box.setValue(typed)
                self.assertEqual(window.settings.steps.points()[index], limit)
                self.assertEqual(box.value(), limit)


class HiddenProfileSavedTests(EmCase):
    """EM12: a profile that a space hid while its image changed came back from
    the file with the values of before."""

    def test_it_shows_the_image_of_the_file(self) -> None:
        window = self.window
        _z, _y, x = np.mgrid[:3, :8, :10].astype(float)
        display = self._show(self._add("im", 1.0 + x))
        display.viewer._set_line_roi_points(QPointF(1.0, 2.0), QPointF(6.0, 2.0))
        display.viewer.set_line_profile_defined(True)
        window.plot_line_slice(source_display=display)
        window.plot_line_profile(source_display=display)
        np.testing.assert_allclose(window.line_profile_window._y, np.arange(2.0, 8.0))
        for hidden in (window.line_profile_window, window.line_slice_window):
            hidden._hidden_by_spaces_view = hidden._suppress_hidden_signal_once = True
            hidden.hide()
        item = window.experiment.get(display.item_id)
        window.experiment.update_stack(item.item_id, ImageStack(10.0 * item.stack.data, name="im"))
        window._refresh_views_of_item(item)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hidden.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path))
        right = 10.0 * np.arange(2.0, 8.0)
        np.testing.assert_allclose(window.line_profile_window._y, right)
        np.testing.assert_allclose(window.line_slice_window._slice_image, np.tile(right, (3, 1)))

    def test_the_zoom_of_one_that_is_right_stays(self) -> None:
        window = self.window
        _z, _y, x = np.mgrid[:3, :8, :10].astype(float)
        display = self._show(self._add("im", 1.0 + x))
        display.viewer._set_line_roi_points(QPointF(1.0, 2.0), QPointF(6.0, 2.0))
        display.viewer.set_line_profile_defined(True)
        window.plot_line_profile()
        window.line_profile_window.plot_widget.setRange(xRange=(1.0, 2.0), yRange=(3.0, 5.0), padding=0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "zoomed.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path))
        ranges = window.line_profile_window.plot_widget.getPlotItem().getViewBox().viewRange()
        np.testing.assert_allclose(ranges, [[1.0, 2.0], [3.0, 5.0]])


class XpsTargetNameTests(EmCase):
    """EM13: an XPS profile window without a profile yet was "XPS profile |
    XPS profile" for the 1D operations."""

    def test_it_names_the_image(self) -> None:
        item_id = self._add("im", np.zeros((3, 8, 10)))
        self._show(item_id)
        self.window.launch_xps_profile()
        profile = self.window.xps_profile_window
        self.window._set_1d_operations_target(profile)
        self.assertIn("XPS profile | im", self.window.one_d_operations.lbl_target.text())
        self.window.rename_experiment_item(item_id, "other name")
        self.assertIn("XPS profile | other name", self.window.one_d_operations.lbl_target.text())


class DrawingToolsWithoutImageTests(EmCase):
    """EM14: the drawing tools opened without an image to draw on had every
    button to press, and none did anything."""

    def test_only_done_can_be_pressed(self) -> None:
        self.window.toggle_drawing_tools()
        palette = self.window.drawing_palette
        self.addCleanup(palette.close)
        self.assertEqual([w for w in palette._controls() if w.isEnabled()], [])
        self.assertTrue(palette.btn_done.isEnabled())
        self._show(self._add("im", np.zeros((1, 8, 10))))
        self.assertIsNotNone(palette.layer)
        self.assertTrue(palette.tool_buttons["line"].isEnabled())


class ActiveAfterOpenTests(EmCase):
    """EM15: with the first window of the active image in a space that is not
    shown, another image was the active one after Open."""

    def test_its_window_on_screen_comes_to_the_front(self) -> None:
        window = self.window
        first = self._show(self._add("a", np.zeros((1, 8, 10))))
        second = window.display_experiment_item(first.item_id)
        other = self._show(self._add("b", np.zeros((1, 8, 10))))
        self.assertIsNot(first, second)
        first._hidden_by_spaces_view = True
        first.hide()
        window._set_active_window(other.item_id, other)
        window.experiment.metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = {
            "active_item_id": first.item_id
        }
        window._front_restored_window(first.item_id)  # what Open does last
        self.assertEqual(window.active_window_id, first.item_id)
        self.assertIs(window._active_stack_display_window, second)


class RestoredLineTests(EmCase):
    """EM16: Restore saved parameters of a line profile left the open plane
    profile on the line before when that was hidden on the image."""

    def test_the_plane_profile_goes_along(self) -> None:
        window = self.window
        _z, y, _x = np.mgrid[:3, :8, :10].astype(float)
        display = self._show(self._add("im", y))
        viewer = display.viewer

        def line_at(row: float) -> None:
            viewer._set_line_roi_points(QPointF(1.0, row), QPointF(6.0, row))
            viewer.set_line_profile_defined(True)
            window._replot_live_profiles({display.item_id})

        line_at(2.0)
        window.plot_line_profile(source_display=display)
        window.save_line_profile_parameters()
        window.plot_line_slice(source_display=display)
        line_at(5.0)
        plane = window.line_slice_window
        np.testing.assert_allclose(plane._slice_image, 5.0)
        viewer.hide_line_profile_roi()
        window._set_active_window(display.item_id, display)
        window.restore_line_profile_parameters()
        np.testing.assert_allclose(window.line_profile_window._y, 2.0)
        np.testing.assert_allclose(plane._slice_image, 2.0)


class VeryTallCurveTests(unittest.TestCase):
    """EM17: a profile more than a million times as tall as the one before was
    shown cut off, and Autoscale had to be pressed several times."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_whole_curve_is_in_view(self) -> None:
        x = np.arange(10.0)
        tall = np.where(x == 4.0, 1e14, 0.0)
        saved = SavedProfileWindow(
            "id", "p", x, 0.0 * x, x_label="x", y_label="y", profile_type="wave", source_name="p"
        )
        line, z = LineProfileWindow(), ZProfileWindow()
        ends = ((0.0, 0.0), (9.0, 0.0))
        for window, show in (
            (saved, lambda y: saved.set_profile(x, y)),
            (line, lambda y: line.set_profile(x, y, 0.0, "a", ends, 1)),
            (z, lambda y: z.set_profile(y, x, (0.0, 0.0, 1.0, 1.0), "a")),
        ):
            with self.subTest(type(window).__name__):
                self.addCleanup(dispose, window)
                show(0.0 * x)
                show(tall)
                low, high = window.plot_widget.getPlotItem().getViewBox().viewRange()[1]
                self.assertLessEqual(low, 0.0)
                self.assertGreaterEqual(high, 1e14)
                self.assertLess(high - low, 1.5e14)


class ReferenceFitSecondWindowTests(EmCase):
    """EM18: Reference fit lost the ROI of a stack when a second window of
    the stack, without one, was in front."""

    def test_the_roi_of_the_other_window_is_taken(self) -> None:
        z, _y, x = np.mgrid[:3, :8, :10].astype(float)
        item_id = self._add("od", 10.0 * z + x)
        first = self._show(item_id)
        first.viewer.set_selection_geometry({"type": "rectangle", "bounds": [1.6, 1.6, 2.8, 2.8]})
        right = [3.0, 13.0, 23.0]  # the mean of columns 2, 3 and 4
        np.testing.assert_allclose(self.window._reference_fit_roi(item_id)[0], right)
        second = self.window.display_experiment_item(item_id)
        self.assertIs(self.window._active_stack_display_window, second)
        np.testing.assert_allclose(self.window._reference_fit_roi(item_id)[0], right)
        # Its own comes first.
        second.viewer.set_selection_geometry({"type": "rectangle", "bounds": [6.6, 1.6, 0.8, 0.8]})
        np.testing.assert_allclose(self.window._reference_fit_roi(item_id)[0], [7.0, 17.0, 27.0])


class OverviewContrastTests(EmCase):
    """EM19: one more saved profile closed the histogram of a plane profile in
    the Saved profiles window, and the contrast set in it was gone."""

    def test_what_is_set_in_hist_stays(self) -> None:
        window = self.window
        display = self._show(self._add("im", np.arange(3 * 8 * 10.0).reshape(3, 8, 10)))
        display.viewer._set_line_roi_points(QPointF(1.0, 1.0), QPointF(6.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        window.plot_line_slice(source_display=display)
        window.save_plane_profile()
        window.show_saved_profiles_overview(display.item_id)
        overview = window.saved_profile_overview_windows[display.item_id]
        overview.btn_plane_hist.setChecked(True)
        overview.plane_hist.setLevels(20.0, 90.0)
        overview.plane_hist.gradient.loadPreset("viridis")
        colors = overview.plane_hist.gradient.saveState()["ticks"]
        window.save_plane_profile()  # one more
        self.assertEqual(len(overview.plane_items), 2)
        self.assertTrue(overview.btn_plane_hist.isChecked())
        self.assertEqual(tuple(overview.plane_hist.getLevels()), (20.0, 90.0))
        self.assertEqual(overview.plane_hist.gradient.saveState()["ticks"], colors)
        # Other values get a contrast of their own.
        item = window.experiment.get(overview.cmb_plane.currentData())
        stack = item.stack.copy(deep=True)
        stack.data_array.values[:] *= 100.0
        window.experiment.update_stack(item.item_id, stack)
        window._refresh_views_of_item(item)
        self.assertGreater(overview.plane_hist.getLevels()[1], 1000.0)


class RestoreWithBackupOpenTests(EmCase):
    """EM20: Restore from Backup with the window of the backup open left the
    Z profile of an image turned since with the values of before."""

    def test_the_z_profile_is_that_of_the_restored_image(self) -> None:
        window = self.window
        z, _y, _x = np.mgrid[:3, :8, :10].astype(float)
        display = self._show(self._add("im", 1.0 + z))
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": [1.6, 1.6, 2.8, 2.8]})
        window.plot_z_profile()
        window.backup_experiment_item(display.item_id)
        backup = window.experiment.backup_for(display.item_id)
        turned = display.stack.copy(deep=True).data_array.transpose("z", "x", "y")
        turned = ImageStack(10.0 * turned.values, name="im")
        window.experiment.update_stack(display.item_id, turned)
        window._refresh_views_of_item(window.experiment.get(display.item_id))
        np.testing.assert_allclose(window.z_profile_window._y, [10.0, 20.0, 30.0])
        window.display_experiment_item(backup.item_id)
        window.restore_experiment_backup(display.item_id)
        self.assertEqual(display.stack.data.shape, (3, 8, 10))
        np.testing.assert_allclose(window.z_profile_window._y, [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
