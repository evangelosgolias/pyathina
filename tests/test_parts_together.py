"""Where the parts of 1.63.0 meet each other and the older ones: figures, scan
notes, macros and whole experiments (faults found before its release)."""

from __future__ import annotations

import gc
import ntpath
import os
import time
import unittest
import weakref
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina import figure_export, file_checks, saved_graphs, tiff_export
from pyathina.analysis import ANALYSIS_METADATA_KEY, analysis_metadata
from pyathina.app_scan_notes import keep_scan_notes, kept_scan_notes
from pyathina.browser_items import _history_text
from pyathina.console_steps import Stopped
from pyathina.experiment import Experiment, with_new_ids
from pyathina.history_macro import files_typed
from pyathina.metadata_view import MetadataView
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DatasetScalingDialog
from pyathina.scans import Finder
from pyathina.scripting import PyAthinaSession
from pyathina.spectrum_sets import curve_steps
from pyathina.wave_console import WaveConsole
from tests import test_console_steps as steps_tests
from tests import test_history_macro as history
from tests import test_scan_notes_copy as copy_tests
from tests.main_window_case import MainWindowTestCase
from tests.test_console_steps import _Console
from tests.test_figure_window import FigureTestCase, spectrum
from tests.test_scan_window import ScanCase, write_scan


class FiguresTogetherTests(FigureTestCase):
    def test_a_change_just_after_opening_reaches_the_page(self) -> None:
        window = self.image(data=self.rng.random((4, 24, 24)))
        self.figure()
        self.save_and_open()
        shown = self.window.stack_display_windows[window.item_id]
        figure = next(iter(self.window.figure_windows.values()))
        self.app.processEvents()
        shown._finish_display_restore()  # (or it is put back to the layer that was saved)
        shown.set_frame(2)
        key = figure.page.panels()[0].key
        self.assertTrue(
            self._wait_until(lambda: figure.contents[key].layer == 2, 15),
            (shown.current_index, figure.contents[key].layer, str(QApplication.mouseButtons()), figure._resting),
        )

    def test_a_dataset_on_an_open_page_is_displayed(self) -> None:
        window = self.image()
        item_id = window.item_id
        self.figure()
        window.close()
        self.app.processEvents()
        self.assertTrue(self.window._dataset_displayed(item_id))
        other = self.window.experiment.add_stack(ImageStack(np.ones((1, 4, 4)), name="other"), name="other")
        self.assertFalse(self.window._dataset_displayed(other.item_id))

    def test_a_hidden_figure_is_shown_when_it_is_asked_for(self) -> None:
        self.image()
        figure = self.figure()
        figure.hide()  # as Spaces does with those of another one
        self.window.open_figure(figure.figure_id)
        self.assertTrue(figure.isVisible())

    def test_a_whole_experiment_with_its_words_and_graphs(self) -> None:
        other = Experiment()
        first, second = (other.add_profile(spectrum(name, 1.0), name=name, kind="Text spectrum") for name in ("s1", "s2"))
        saved_graphs.add_graph(other.metadata, {"name": "Graph", "item_id": first.item_id})
        other.add_figure("F", {"rows": [{"cells": [[{
            "key": "1", "item_id": first.item_id, "graph": "Graph", "window": f"profile:{first.item_id}",
            "words": {f"curve:{first.item_id}": "300 K", f"curve:{second.item_id}": "77 K"}, "look": {},
        }]]}]})
        experiment = self.window.experiment
        saved_graphs.add_graph(experiment.metadata, {"name": "Graph", "item_id": "x"})
        self.window._merge_imported_experiment_nodes(
            other, source_path=Path("x.h5"), target_folder_id=experiment.root_folder_id, nodes=[{"type": "folder", "id": other.root_folder_id}],
        )
        own = {item.name: item.item_id for item in experiment.items()}
        self.assertEqual([one["name"] for one in saved_graphs.graph_records(experiment.metadata)], ["Graph", "Graph_0"])
        panel = experiment.figures()[0].record["rows"][0]["cells"][0][0]
        self.assertEqual(panel["words"], {f"curve:{own['s1']}": "300 K", f"curve:{own['s2']}": "77 K"})
        self.assertEqual((panel["graph"], panel["window"]), ("Graph_0", f"profile:{own['s1']}"))

    def test_ids_inside_of_words(self) -> None:
        self.assertEqual(with_new_ids({"curve:a:2": ["a", "b:a", "aa"]}, {"a": "n"}), {"curve:n:2": ["n", "b:n", "aa"]})


class ScanNotesTogetherTests(ScanCase):
    kept = copy_tests.ScanNotesTests.kept

    def setUp(self) -> None:
        super().setUp()
        write_scan(self.root / "a", "0390", 3)
        write_scan(self.root / "b", "0391", 3, minutes=5)

    def test_what_is_being_typed_belongs_to_the_experiment_that_is_open(self) -> None:
        self.open()
        self.choose("0390")
        self.list.edit_note()
        self.list.cells.editor.setText("typed for this one")
        kept = []
        with patch.object(self.window, "_confirm_unsaved_experiment_changes", lambda _what: kept.append(self.kept()) or True):
            self.window.create_new_experiment()
        self.assertEqual((kept, self.kept()), ([{"20260610": ["typed for this one"]}], {}))

    def test_the_only_note_is_emptied(self) -> None:
        self.open()
        self.type("0390", "good")
        self.type("0390", "")
        self.assertEqual(self.kept(), {})
        # An import with the file of the notes gone is no reason to forget them.
        self.type("0390", "good")
        self.scans.context.notes_are(str(self.root), [], True, False)
        self.assertEqual(self.kept(), {"20260610": ["good"]})

    def test_another_experiment(self) -> None:
        self.open()
        self.type("0390", "good")
        folder = next(iter(kept_scan_notes(self.window.experiment)))
        self.window.open_user_data(f"scans:{folder}")
        dialog = self.window._scan_notes_dialogs[folder]
        self.window._forget_scan_notes(folder)
        self.window.show_scan_notes(folder)
        with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
            self.window.create_new_experiment()
        self.assertFalse(dialog.isVisible())
        self.assertEqual((self.window._scan_notes_dialogs, self.window._scan_notes_let_go), ({}, set()))
        keep_scan_notes(self.window.experiment, folder, [dict.fromkeys(("path", "session", "scan_id", "started", "files"), "") | {"text": "old"}])
        self.look()
        self.assertEqual(self.kept(), {"20260610": ["good"]})

    def test_a_folder_that_is_listed_and_never_there(self) -> None:
        """As Windows says it of a path that is too long."""
        write_scan(self.root / "long", "0400", 2, minutes=9)
        finder, real = Finder(str(self.root)), os.stat

        def stat(path, *args, **kwargs):
            if str(path).endswith("long"):
                raise FileNotFoundError(2, "The system cannot find the path specified", str(path))
            return real(path, *args, **kwargs)

        with patch("os.stat", stat):
            self.assertEqual([finder.look(everything=True).unreadable for _ in range(2)], [[], ["long"]])


class MacrosTogetherTests(history._Written, unittest.TestCase):
    setUp = history.ConsoleTests.setUp
    line = history.ConsoleTests.line
    item = history.ConsoleTests.item
    file = history.ConsoleTests.file

    def test_what_was_kept_on_the_way_is_not_what_the_line_gives(self) -> None:
        self.line(f"w = Load({self.file('plus')})")
        for line, name in (("yy = Keep(w * 5, 'five') + 1", "five"), ("q = Duplicate(w, 'dd') * 2", "dd")):
            self.line(line)
            with self.assertRaisesRegex(history.NothingToWrite, "kept on the way by a line"):
                self.macro_of(self.item(name))
        self.line("Keep(w * 7, 'seven')")
        self.assert_does_the_same(self.item("seven"))

    def test_files_by_their_names_alone(self) -> None:
        (self.folder / "raw").mkdir()
        for name in ("plus", "minus"):
            (self.folder / name).mkdir(exist_ok=True)
            os.rename(self.paths[name], self.folder / name / "w.tif")
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.folder / "plus")
        self.line('d = XMCD(Average(Load("../minus/w.tif")), Average(Load("w.tif")))')
        self.line('e = Average(Load("./w.tif"))')
        made = self.assert_does_the_same(self.item("d"))
        self.assertEqual(len({one.files for one in made.given}), 2)
        self.assertEqual([one.kind for one in self.assert_does_the_same(self.item("e")).given], ["file"])

    def test_which_file_a_name_was(self) -> None:
        for names, files, expected in (
            (["w.tif", "../minus/w.tif"], ["/r/plus/w.tif", "/r/plus/../minus/w.tif"], ["/r/plus/w.tif", "/r/plus/../minus/w.tif"]),
            (["minus/w.tif", "w.tif"], ["/r/minus/w.tif", "/r/w.tif"], ["/r/minus/w.tif", "/r/w.tif"]),
            (["plus.tif", "raw/Minus.tif"], ["C:\\d\\plus.tif", "C:\\d\\raw\\minus.tif"], ["C:\\d\\plus.tif", "C:\\d\\raw\\minus.tif"]),
            (["w.tif"], ["/a/w.tif", "/b/w.tif"], [None]), (["i*.tif", "Phase"], ["/a/i1.tif", "/a/i2.tif"], []),
        ):
            self.assertEqual(list(files_typed(names, files).values()), expected, names)

    def test_a_closed_console_is_let_go(self) -> None:
        file = history.MacroFile(self.folder / "macros.py", self.names)
        file.write("def f(): return 1\n")
        file.function("f")
        import sys

        self.assertIn("pyathina_user_macros", sys.modules)
        names = weakref.ref(sys.modules["pyathina_user_macros"])
        file.forget()
        self.assertNotIn("pyathina_user_macros", sys.modules)
        del names


class CancelTests(_Console, unittest.TestCase):
    def test_it_is_heard_after_each_layer_or_file(self) -> None:
        self.experiment.add_stack(steps_tests.stack_of(steps_tests.frames(), "w"))
        self.line("a = Drift(w)")
        files = [str(self.tiff(steps_tests.frames()[k:k + 1], f"i{k}.tif")) for k in range(5)]
        for line in (
            "b = Shift(w, 1, 1)", "b = Warp(w, [[1, 0, 1], [0, 1, 0]])", "b = Background(w)", "b = RotateImage(w, 10)",
            "b = ApplyDrift(w * 1, a)", f"b = Load({files!r})",
        ):
            told: list[tuple[int, int]] = []

            def work_until(_text, work, told=told):
                def progress(done, total) -> None:
                    told.append((done, total))
                    if done == 2:
                        raise Stopped()

                return work(progress)

            with patch.object(self.session, "long_work", work_until):
                self.line(line)
            self.assertEqual(told, [(0, 5), (1, 5), (2, 5)], line)
            self.assertIsNone(self.console.find_wave("b"), line)


class LettingGoTests(_Console, unittest.TestCase):
    def test_an_error_does_not_keep_the_stacks(self) -> None:
        class Large(np.ndarray):
            pass

        kept: list[weakref.ref] = []

        def fails():
            stack = np.ones((4, 5)).view(Large)
            kept.append(weakref.ref(stack))
            try:
                raise ValueError("first")
            except ValueError:
                raise RuntimeError("second")

        dict.__setitem__(self.console.locals, "fails", fails)
        self.assertIn("RuntimeError: second", self.line("fails()"))
        gc.collect()
        self.assertIsNone(kept[0]())

    def test_averaged_quickly_and_the_same(self) -> None:
        rng = np.random.default_rng(3)
        pixels = np.ascontiguousarray(rng.integers(0, 256, (300, 400, 4), dtype=np.uint8))
        pixels[..., 3] = 255
        image = QImage(pixels.data, 400, 300, 1600, QImage.Format.Format_ARGB32_Premultiplied)
        for seen, columns, rows in ((QRectF(0, 0, 400, 300), 133, 77), (QRectF(20, 10, 200, 250), 200, 99), (QRectF(0, 0, 400, 300), 90, 500)):
            quick = figure_export.resampled(image, seen, columns, rows)
            with patch.object(figure_export.cv2, "resize", side_effect=AssertionError), patch.object(figure_export.np, "allclose", return_value=False):
                slow = figure_export.resampled(image, seen, columns, rows)
            one, other = (figure_export.qimage_rgb_array(each).astype(int) for each in (quick, slow))
            self.assertLessEqual(int(np.abs(one - other).max()), 1, (seen, columns, rows))


class HistoriesInHistoriesTests(unittest.TestCase):
    """A step keeps the history of its second dataset, which holds others."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def nested(self, depth: int) -> dict:
        record = {"operation": "import"}
        for number in range(depth):
            record = {"operation": f"step {number}", "sources": [{"name": f"w{number}", "history": [record, {"operation": "average_stack"}]}]}
        return {"pyathina_image_operations": [record]}

    def test_the_metadata_view_fills_them_when_they_are_opened(self) -> None:
        view = MetadataView()
        self.addCleanup(view.deleteLater)
        begun = time.monotonic()
        view.set_metadata(self.nested(14))
        self.assertLess(time.monotonic() - begun, 0.5)
        source = view.tree.topLevelItem(0).child(0).child(1).child(0)
        history = next(source.child(row) for row in range(source.childCount()) if source.child(row).text(0) == "history")
        self.assertEqual((history.text(1), history.childCount()), ("2 entries", 0))
        history.setExpanded(True)
        self.assertEqual(history.childCount(), 2)
        view.tree.setCurrentItem(history)
        view.copy_selection()
        self.assertIn("'operation': 'average_stack'", QApplication.clipboard().text())
        view.search.setText("step 3")  # deep inside
        shown = [item for item in view.tree.findItems("operation", Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive) if item.text(1) == "step 3"]
        self.assertEqual(len(shown), 1)
        self.assertFalse(shown[0].isHidden())

    def test_the_history_tab_names_their_steps(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(np.ones((1, 4, 4)), name="a"), name="a")
        item.stack.data_array.attrs.update(self.nested(3))
        text = _history_text(item)
        self.assertIn("'history': 'step 1, average_stack'", text)
        self.assertNotIn("step 0", text)


class HistoryOfACurveTests(MainWindowTestCase):
    """What is done to a curve with the windows and in the console is one
    history: in the History tab and for other programs (/entry)."""

    def add(self, name: str, **attrs):
        axis = xr.DataArray(np.arange(80.0, 85.0), dims="energy", attrs={"long_name": "Energy", "units": "eV"})
        data = xr.DataArray(np.arange(1.0, 6.0), dims="energy", coords={"energy": axis}, attrs=attrs)
        return self.window.experiment.add_profile(data, name=name, kind="Text spectrum")

    def console(self, line: str) -> None:
        session = PyAthinaSession(self.window.experiment)
        with redirect_stdout(StringIO()):
            WaveConsole(session).push(line)

    def assert_steps(self, item, names: list[str]) -> None:
        text = _history_text(item).split("Processing history:")[1]
        self.assertEqual([line.split()[1] for line in text.splitlines() if line[:1].isdigit()], names)
        self.assertEqual([step["operation"] for step in curve_steps(item)], names)

    def normalized(self, item):
        shown = SimpleNamespace(item_id=item.item_id)
        with patch.object(self.window, "_profile_part", return_value=None):
            return self.window._save_saved_profile_operation(
                shown, item.profile["energy"].values, item.profile.values / 5, "norm",
                {"operation": "normalize", "mode": "maximum"}, display=False, show_on_source=False,
            )

    def shift(self, item, *, undo: bool = False) -> None:
        self.window._shift_dataset_energies(item, 2.0 if undo else -2.0, {"id": "1", "delta_eV": -2.0}, undo=undo)

    def test_each_step_is_at_its_place(self) -> None:
        item = self.add("w")
        axes = ("x", "y", "z", "energy")
        scaling = ({axis: (90.0, 94.0) if axis == "energy" else None for axis in axes},
                   {axis: axis for axis in axes}, {axis: "eV" for axis in axes})
        with patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted), patch.object(
            DatasetScalingDialog, "scaling", return_value=scaling
        ):
            self.window.set_item_scaling(item.item_id)
        self.console("w = w * 2")
        self.shift(item)
        result = self.normalized(item)
        self.console(f"{result.name} = {result.name} + 1")
        result = self.window.experiment.get(result.item_id)
        values = result.profile.values.copy()
        self.assertTrue(
            self.window._apply_data_edits(result.item_id, values, 1, [result.change_signature(), None, {}])
        )
        steps = ["set_dataset_scaling", "console", "energy_calibration", "normalize", "console", "edit_data"]
        self.assert_steps(result, steps)
        self.shift(result)
        self.assert_steps(result, [*steps, "energy_calibration"])
        self.shift(result, undo=True)
        self.assert_steps(result, steps)

    def test_the_steps_before_the_operation_on_a_measured_profile_are_named(self) -> None:
        source = self.window.experiment.add_stack(ImageStack(np.ones((5, 4, 4)), name="Fe"), name="Fe")
        metadata = analysis_metadata("z_profile", source, {}, data_browser_path="root:Fe", parameters={}, result={})
        item = self.add("w", **{ANALYSIS_METADATA_KEY: metadata})
        self.shift(item)
        result = self.normalized(item)
        self.assert_steps(result, ["energy_calibration", "normalize"])


class OtherSystemsTests(unittest.TestCase):
    def test_a_file_that_is_open_for_a_moment_on_windows(self) -> None:
        real, tries = os.replace, []

        class Windows:
            name = "nt"

            def __getattr__(self, name):
                return getattr(os, name)

            def replace(self, *paths):
                tries.append(1)
                if len(tries) < 3:
                    raise PermissionError(13, "Access is denied")
                real(*paths)

        import tempfile

        with tempfile.TemporaryDirectory() as folder, patch.object(tiff_export, "os", Windows()):
            begun = time.monotonic()
            with tiff_export.replaced_when_whole(Path(folder) / "a.csv") as beside:
                beside.write_text("whole")
            self.assertEqual((Path(folder) / "a.csv").read_text(), "whole")
            self.assertLess(time.monotonic() - begun, 2)
        self.assertEqual(len(tries), 3)

    @unittest.skipIf(os.name == "nt", "a path of Windows is one of its own there")
    def test_names_of_paths_from_another_system(self) -> None:
        self.assertEqual(file_checks.name_of("X:\\beamtime\\20260610"), "20260610")
        self.assertEqual(file_checks.folder_name_of("X:\\beamtime\\20260610\\w.tif"), "20260610")
        self.assertEqual((file_checks.name_of("/a/b.tif"), file_checks.name_of("X:\\")), ("b.tif", "X:\\"))
        self.assertEqual(ntpath.basename("X:\\a"), "a")

    def test_a_path_in_quotes(self) -> None:
        for text, path in ((' "C:\\a b.tif" ', "C:\\a b.tif"), ('/a/5" wafer.tif', '/a/5" wafer.tif'), ('"', '"'), ("", "")):
            self.assertEqual(file_checks.without_quotes(text), path)


if __name__ == "__main__":
    unittest.main()
