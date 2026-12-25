import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QCoreApplication, QEvent, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QLineEdit, QSpinBox

from pyathina.scan_patterns import MAXPEEM, MAXPEEM_LINES, ScanLine
from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

from pyathina.app import MainWindow
from pyathina.app_alignment import ALIGNMENT_SETTINGS_KEY
from pyathina.app_image_views import IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY
from pyathina.models import ImageStack
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.scan_preferences import PatternGuide
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.ui_features import defer_call
from tests.main_window_case import place_asked_for
from tests.qt_cleanup import dispose


class PreferencesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.settings = app_settings()
        self.keys = (PREFERENCES_KEY, IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY, ALIGNMENT_SETTINGS_KEY)
        self.saved = {key: self.settings.value(key) for key in self.keys}
        for key in self.keys:
            self.settings.remove(key)
        self.window = None

    def tearDown(self):
        if self.window is not None:
            self.window._suppress_close_save_prompt = True
        dispose(self.window)
        for key, value in self.saved.items():
            if value is None:
                self.settings.remove(key)
            else:
                self.settings.setValue(key, value)

    def test_preferences_round_trip_and_invalid_values(self):
        expected = Preferences(colormap="thermal", worker_count=2, interpolation="cubic", memory_percent=40, show_processing=False)
        expected.save(self.settings)
        self.assertEqual(Preferences.load(self.settings), expected)
        self.settings.setValue(PREFERENCES_KEY, '{"worker_count":"bad","memory_percent":999,"auto_contrast":"false","colormap":"missing"}')
        actual = Preferences.load(self.settings)
        self.assertEqual(actual.worker_count, 0)
        self.assertEqual(actual.memory_percent, 90)
        self.assertTrue(actual.auto_contrast)
        self.assertEqual(actual.colormap, "grey")

    def test_the_lines_of_the_scan_list_that_are_broken_by_hand(self):
        lines = (*MAXPEEM_LINES, ScanLine("Co films", "{name}_{number}"), ScanLine("not ready", "{scna", False))
        Preferences(scan_lines=lines, scan_series=False).save(self.settings)
        loaded = Preferences.load(self.settings)
        self.assertEqual((loaded.scan_rules.lines, loaded.scan_rules.folders), (lines, False))
        Preferences(scan_lines=()).save(self.settings)
        self.assertEqual(Preferences.load(self.settings).scan_lines, ())  # the user's own wish
        for broken in ("5", '"x"', "null", "[5]", '[["a", "{scan}"]]', '[["a", "{scan}", 1]]', '[["a", "{scna}", true]]', '[[1, 2, true]]'):
            self.settings.setValue(PREFERENCES_KEY, f'{{"scan_lines": {broken}, "scan_series": 3, "colormap": "thermal"}}')
            loaded = Preferences.load(self.settings)
            self.assertEqual((loaded.scan_rules, loaded.colormap), (MAXPEEM, "thermal"), broken)

    def scan_tab(self):
        dialog = PreferencesDialog(Preferences())
        self.addCleanup(dispose, dialog)
        dialog.applied.connect(lambda value: value.save(self.settings))
        dialog.tabs.setCurrentWidget(dialog.scan_page)
        dialog.show()
        return dialog, dialog.scan_page

    def test_the_scan_list_tab_tries_a_name(self):
        dialog, page = self.scan_tab()
        lines, answer = page.lines, page.lbl_answer
        page.edit_file.setText("20260428_092010-20260428-0019-000032.dat")
        self.assertEqual(
            answer.text(), "✓ MAXPEEM, series: ScanID 0019, image 32, 2026-04-28 09:20:10, session 20260428"
        )
        page.edit_file.setText("Co_scan12_0001.tif")
        self.assertTrue(answer.text().endswith("a series of such names is a scan. ScanID: the name of the folder"))
        lines.btn_add.click()  # and what is typed counts, also while the cell is open
        editor = lines.table.viewport().findChildren(QLineEdit)[-1]
        editor.setText("{name}_{numbr}")
        dialog.accept()
        self.assertTrue(dialog.isVisible())
        self.assertIn("There is no word {numbr}", answer.text())
        self.assertFalse(self.settings.contains(PREFERENCES_KEY))
        lines.table.item(2, 1).setText("{name}_{number}")
        self.assertEqual(answer.text(), "✓ My scans: ScanID Co_scan12, image 1")
        lines.table.item(2, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertIn("No line fits", answer.text())
        page.edit_file.setText("over.tif")
        self.assertIn("a row of its own", answer.text())  # it has no number
        with patch.object(QFileDialog, "getOpenFileName", return_value=("/nowhere/run 7/Co_scan12_0001.tif", "")):
            page.btn_choose.click()  # (no such file: nothing is read of it)
        self.assertTrue(answer.text().endswith("a series of such names is a scan. ScanID: run 7"))
        page.series.setChecked(False)
        self.assertIn("a row of its own", answer.text())
        page.edit_file.setText("notes.docx")
        self.assertIn("athina imports no images from such a file", answer.text())
        QTest.keyClick(page.edit_file, Qt.Key.Key_Return)  # not the OK of the window
        self.assertTrue(dialog.isVisible())
        dialog.accept()
        self.assertFalse(dialog.isVisible())
        loaded = Preferences.load(self.settings)
        self.assertEqual(loaded.scan_lines, (*MAXPEEM_LINES, ScanLine("My scans", "{name}_{number}", False)))
        self.assertFalse(loaded.scan_series)
        dialog.restore_defaults()
        self.assertEqual(dialog.preferences(), Preferences())

    def test_preferences_and_guide_open_on_the_screen(self):
        """Wider than the window they belong to, at the left edge of the screen,
        they were first made centred on it: beyond the screen, as Qt said on the Mac."""
        self.window = MainWindow()
        self.window.resize(300, 500)
        self.window.move(0, 40)
        self.window.show()
        asked = []
        with patch.object(PreferencesDialog, "exec", lambda dialog: asked.append(place_asked_for(dialog))):
            self.window.show_preferences()
        dialog, page = self.scan_tab()
        dialog.move(0, 40)
        with patch.object(PatternGuide, "show", lambda guide: asked.append(place_asked_for(guide))):
            page.lines.btn_guide.click()
        for place, belongs_to in zip(asked, (self.window, dialog), strict=True):
            self.assertLess(belongs_to.width(), place.width())
            screen = belongs_to.screen().availableGeometry()
            self.assertTrue(screen.contains(place), (place, screen))

    def test_the_guide_adds_its_examples(self):
        _dialog, page = self.scan_tab()
        page.lines.btn_guide.click()
        guide = page.lines.guide
        self.assertTrue(guide.isVisible())
        for number, answer in ((0, "MAXPEEM, single images: ScanID 0390"), (1, "ScanID Co_scan12, image 1"), (2, "image 12"), (3, "ScanID 7, image 3")):
            guide.chosen.emit(number)
            guide.chosen.emit(number)  # a line is not there twice
            if number != 2:  # (which the line above it reads, too)
                self.assertIn(answer, page.lbl_answer.text())
        self.assertEqual(
            [line.pattern for line in page.lines.value()[2:]], ["{name}_{number}", "{name}_{number}_*", "run{scan} image {number}"]
        )
        page.lines.btn_remove.click()
        self.assertEqual(len(page.lines.value()), 4)

    def test_no_text_makes_the_scan_list_tab_wider(self):
        dialog, page = self.scan_tab()
        width = dialog.minimumSizeHint().width()
        page.lines.table.item(0, 0).setText("a very long name of a line " * 9)
        page.lines.table.item(0, 1).setText("{scan}" + "abc" * 90)
        page.edit_file.setText("Co_scan12_" * 30 + ".tif")
        self.assertEqual(dialog.minimumSizeHint().width(), width)

    def test_dialog_apply_cancel_and_restore_defaults(self):
        dialog = PreferencesDialog(Preferences())
        dialog.applied.connect(lambda value: value.save(self.settings))
        dialog.colormap.setCurrentText("thermal")
        dialog.reject()
        self.assertFalse(self.settings.contains(PREFERENCES_KEY))
        dialog.apply()
        self.assertEqual(Preferences.load(self.settings).colormap, "thermal")
        buttons = dialog.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
        self.assertEqual(dialog.preferences(), Preferences())
        self.assertEqual(Preferences.load(self.settings).colormap, "thermal")
        dialog.accept()
        self.assertEqual(Preferences.load(self.settings), Preferences())
        dispose(dialog)

    def test_new_windows_use_preferences_and_existing_windows_keep_their_appearance(self):
        self.window = MainWindow()
        item_id = self.window.add_stack_to_experiment(ImageStack(np.arange(16.).reshape(1, 4, 4)))
        self.window.display_experiment_item(item_id)
        first = self.window.stack_display_windows[item_id]
        old_colors = first.viewer.hist.gradient.colorMap().map(np.array([0., .5, 1.]), mode="byte").copy()
        self.window._apply_preferences(Preferences(colormap="thermal", aspect_locked=True, histogram_visible=True, worker_count=1))
        np.testing.assert_array_equal(first.viewer.hist.gradient.colorMap().map(np.array([0., .5, 1.]), mode="byte"), old_colors)
        second_id = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 4, 4))))
        self.window.display_experiment_item(second_id)
        second = self.window.stack_display_windows[second_id]
        self.assertTrue(second.chk_lock_aspect.isChecked())
        self.assertTrue(second.btn_hist.isChecked())
        self.assertFalse(np.array_equal(old_colors, second.viewer.hist.gradient.colorMap().map(np.array([0., .5, 1.]), mode="byte")))
        self.assertEqual(self.window.processing.spin_workers.value(), 1)

    def test_saved_project_restores_custom_gradient_and_contrast(self):
        self.window = MainWindow()
        item_id = self.window.add_stack_to_experiment(ImageStack(np.arange(16.).reshape(1, 4, 4)))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        display.viewer.hist.gradient.loadPreset("thermal")
        display.viewer.hist.setLevels(4., 8.)
        before = display.display_state()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.app.processEvents()
            after = self.window.stack_display_windows[item_id].display_state()
        self.assertEqual(after["levels"], before["levels"])
        self.assertEqual(after["gradient"], before["gradient"])
        self.assertEqual(after["lock_contrast"], before["lock_contrast"])

    def test_igor_import_cancel_keeps_unsaved_work(self):
        self.window = MainWindow()
        item_id = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 2, 2))))
        with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=False) as prompt, patch("pyathina.app_experiment_files.load_h5xp_packed_data_experiment") as loader:
            self.assertFalse(self.window.open_igor_h5xp_file("unused.h5xp"))
        prompt.assert_called_once()
        loader.assert_not_called()
        self.assertIsNotNone(self.window.experiment.get(item_id))

    def test_memory_guard_reports_error_before_starting_pca(self):
        window = SpectralPCAWindow("test", ImageStack(np.ones((3, 2, 2))))
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=1, total=2)):
            window.calculate_pca()
        self.assertFalse(window.is_running)
        self.assertIn("memory", window.status.text())
        window.close()

    def test_deferred_callbacks_are_cancelled_when_the_owner_is_deleted(self):
        owner = QSpinBox()
        called = []
        defer_call(owner, lambda: called.append(True))
        owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        self.assertFalse(called)


if __name__ == "__main__":
    unittest.main()
