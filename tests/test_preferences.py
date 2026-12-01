import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QSpinBox

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

from pyathina.app import MainWindow, IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY, ALIGNMENT_SETTINGS_KEY
from pyathina.models import ImageStack
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.ui_features import defer_call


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
            self.window.close()
            self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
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
        dialog.deleteLater()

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
        with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=False) as prompt, patch("pyathina.app.load_h5xp_packed_data_experiment") as loader:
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
