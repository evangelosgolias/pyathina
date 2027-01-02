"""Get settings and Set settings (Explore tab): what Get settings keeps of an
image window, Set settings on another window, and the keys ⇧C (Set
settings), S (apply the saved view) and ⇧S (save the view)."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.app_image_views import (
    GRABBED_DISPLAY_SETTINGS_KEY,
    IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
)
from pyathina.models import ImageStack
from pyathina.preferences import PREFERENCES_KEY, Preferences
from pyathina.rgb_composite import CLASS_COLORS, CLASS_METADATA_KEY
from tests.main_window_case import MainWindowTestCase

SHIFT = Qt.KeyboardModifier.ShiftModifier
GRABBED = (0.2, 0.7)  # the range the source window shows when grabbed


def _ticks(display) -> list:
    """The colormap of a window, as the settings keep it (JSON)."""
    return json.loads(
        json.dumps(display.viewer.hist.gradient.saveState()["ticks"])
    )


class GrabSettingsTests(MainWindowTestCase):
    """Get settings keeps only the display range with its Lock tick, the colormap,
    1:1 and Tight; Set settings (⇧C) gives them to the active window."""

    CLEAR_SETTINGS = (PREFERENCES_KEY,)  # one test saves Preferences

    def _display(self, name: str, data) -> object:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.asarray(data, dtype=np.float64), name=name)
        )
        self.window.display_experiment_item(item_id)
        QTest.qWait(250)
        return self.window.stack_display_windows[item_id]

    def _target(self, name: str, seed: int = 4):
        """Another image, with other values and shape, as it opened."""
        data = 100.0 + 50.0 * np.random.default_rng(seed).random((4, 30, 30))
        return self._display(name, data)

    def _activate(self, display) -> None:
        self.window._set_active_window(display.item_id)
        self.app.processEvents()

    def _grab_from_source(
        self, *, lock: bool = True, aspect: bool = True, tight: bool = False
    ):
        """An image window in viridis showing 0.2 to 0.7, with Lock, 1:1 and
        Tight as asked, and settings it must leave out (its size, Hist on,
        the Auto contrast mode); Get settings is pressed on it."""
        data = np.random.default_rng(3).random((3, 40, 60))
        source = self._display("grab-source", data)
        source.resize(760, 610)
        source.btn_hist.setChecked(True)
        source.auto_contrast()
        source.viewer.hist.gradient.loadPreset("viridis")
        source.chk_lock_aspect.setChecked(aspect)
        source.chk_tight_area.setChecked(tight)
        QTest.qWait(300)  # the view and size changes of 1:1 and Tight
        source.chk_lock_levels.setChecked(lock)
        source.viewer.hist.setLevels(*GRABBED)
        self._activate(source)
        self.window.processing.btn_save_image_display_defaults.click()
        return source

    def _assert_grabbed_levels(self, display) -> None:
        np.testing.assert_allclose(display.viewer.hist.getLevels(), GRABBED)

    def test_grab_keeps_only_the_range_lock_colormap_1to1_and_tight(
        self,
    ) -> None:
        apply_button = self.window.processing.btn_apply_image_display_defaults
        self.assertFalse(apply_button.isEnabled())

        source = self._grab_from_source(lock=True, aspect=True, tight=True)

        stored = json.loads(
            str(self.window.settings.value(GRABBED_DISPLAY_SETTINGS_KEY))
        )
        self.assertEqual(
            set(stored),
            {
                "levels",
                "lock_levels",
                "gradient",
                "aspect_1_to_1",
                "tight",
                "source_name",
            },
        )
        np.testing.assert_allclose(stored["levels"], GRABBED)
        self.assertTrue(stored["lock_levels"])
        self.assertEqual(stored["gradient"]["ticks"], _ticks(source))
        self.assertTrue(stored["aspect_1_to_1"])
        self.assertTrue(stored["tight"])
        self.assertEqual(stored["source_name"], "grab-source")
        # The defaults of new windows (the Preferences) stay as they were.
        self.assertIsNone(
            self.window.settings.value(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY)
        )
        self.assertTrue(apply_button.isEnabled())

    def test_apply_settings_gives_another_image_the_grabbed_settings(
        self,
    ) -> None:
        source = self._grab_from_source(lock=True, aspect=True, tight=False)
        target = self._target("grab-target")
        self._activate(target)
        size = target.size()
        mode = target._contrast_mode
        hist_shown = target.btn_hist.isChecked()
        self.assertNotEqual(_ticks(target), _ticks(source))

        self.window.processing.btn_apply_image_display_defaults.click()
        QTest.qWait(250)

        self._assert_grabbed_levels(target)
        self.assertTrue(target.chk_lock_levels.isChecked())
        self.assertEqual(_ticks(target), _ticks(source))
        self.assertTrue(target.chk_lock_aspect.isChecked())
        self.assertTrue(target.viewer.plot.vb.state["aspectLocked"])
        self.assertFalse(target.chk_tight_area.isChecked())
        self.assertAlmostEqual(float(target.edit_hist_low.text()), GRABBED[0])
        self.assertAlmostEqual(float(target.edit_hist_high.text()), GRABBED[1])
        # Nothing else: not the source's window size, contrast mode or Hist.
        self.assertEqual(target.size(), size)
        self.assertEqual(target._contrast_mode, mode)
        self.assertEqual(target.btn_hist.isChecked(), hist_shown)
        # Lock holds the range on the other layers.
        target.set_frame(2)
        QTest.qWait(60)
        self._assert_grabbed_levels(target)

        # New windows are not changed by the grab.
        new = self._target("grab-new", seed=5)
        self.assertFalse(new.chk_lock_levels.isChecked())
        self.assertFalse(new.chk_lock_aspect.isChecked())
        self.assertFalse(new.chk_tight_area.isChecked())
        self.assertNotEqual(_ticks(new), _ticks(source))
        self.assertGreater(new.viewer.hist.getLevels()[0], 50.0)

    def test_a_grab_leaves_new_windows_their_preferences(self) -> None:
        # Get settings used to replace the display defaults the Preferences
        # keep, so new windows lost the colormap, Hist and 1:1 chosen there.
        self.window._apply_preferences(
            Preferences(
                colormap="thermal",
                aspect_locked=True,
                histogram_visible=True,
                worker_count=1,
            )
        )
        before = self._target("prefs-before")
        self.assertTrue(before.btn_hist.isChecked())
        self.assertTrue(before.chk_lock_aspect.isChecked())
        thermal = _ticks(before)
        self._activate(before)
        before.chk_lock_aspect.setChecked(False)
        self.window.processing.btn_save_image_display_defaults.click()

        after = self._target("prefs-after", seed=5)
        self.assertEqual(_ticks(after), thermal)
        self.assertTrue(after.btn_hist.isChecked())
        self.assertTrue(after.chk_lock_aspect.isChecked())

    def test_applied_range_holds_without_lock_until_the_layer_changes(
        self,
    ) -> None:
        self._grab_from_source(lock=False, aspect=True, tight=True)
        target = self._target("grab-unlocked")
        self._activate(target)

        self.window.processing.btn_apply_image_display_defaults.click()
        QTest.qWait(450)  # Tight resizes the window after 160 ms

        self.assertTrue(target.chk_tight_area.isChecked())
        self.assertTrue(target.chk_lock_aspect.isChecked())
        self.assertFalse(target.chk_lock_levels.isChecked())
        self._assert_grabbed_levels(target)
        # Without Lock, the next layer gets its own contrast again.
        target.set_frame(1)
        QTest.qWait(60)
        self.assertGreater(target.viewer.hist.getLevels()[0], 50.0)

    def test_a_class_map_keeps_its_class_colours(self) -> None:
        self._grab_from_source(lock=False, aspect=True, tight=False)
        stack = ImageStack(
            np.arange(16, dtype=np.float64).reshape(1, 4, 4) % 8,
            name="grab-classes",
        )
        stack.data_array.attrs[CLASS_METADATA_KEY] = {
            "names": [str(index) for index in range(len(CLASS_COLORS))],
            "colors": list(CLASS_COLORS),
        }
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        QTest.qWait(250)
        class_map = self.window.stack_display_windows[item_id]
        class_ticks = _ticks(class_map)
        class_levels = (-0.5, len(CLASS_COLORS) - 0.5)
        np.testing.assert_allclose(class_map.viewer.hist.getLevels(), class_levels)
        self._activate(class_map)

        self.window.processing.btn_apply_image_display_defaults.click()
        QTest.qWait(250)

        self.assertEqual(_ticks(class_map), class_ticks)
        np.testing.assert_allclose(class_map.viewer.hist.getLevels(), class_levels)
        self.assertTrue(class_map.chk_lock_levels.isChecked())
        self.assertTrue(class_map.chk_lock_aspect.isChecked())  # 1:1 applies

    def test_shift_click_applies_to_the_visible_space_windows_only(
        self,
    ) -> None:
        source = self._grab_from_source(lock=True, aspect=True, tight=False)
        visible = self._target("space-visible")
        hidden = self._target("space-hidden", seed=5)
        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Other"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{source.item_id}": "Main",
            f"image:{visible.item_id}": "Main",
            f"image:{hidden.item_id}": "Other",
        }
        self.window._apply_workplace_space_visibility()
        self.assertTrue(visible.isVisible())
        self.assertFalse(hidden.isVisible())
        self._activate(source)

        with patch.object(QApplication, "keyboardModifiers", return_value=SHIFT):
            self.window.processing.btn_apply_image_display_defaults.click()
        QTest.qWait(250)

        self._assert_grabbed_levels(visible)
        self.assertTrue(visible.chk_lock_levels.isChecked())
        self.assertTrue(visible.chk_lock_aspect.isChecked())
        self.assertFalse(hidden.chk_lock_levels.isChecked())
        self.assertFalse(hidden.chk_lock_aspect.isChecked())

    def test_one_name_everywhere(self) -> None:
        panel = self.window.processing
        buttons = panel.btn_save_image_display_defaults, panel.btn_apply_image_display_defaults
        self.assertEqual([button.text() for button in buttons], ["Get settings", "Set settings"])
        source = self._grab_from_source()
        self.assertIn("Got the settings of grab-source", self.window.statusBar().currentMessage())
        buttons[1].click()
        self.assertIn("Set the settings of grab-source", self.window.statusBar().currentMessage())
        self.assertTrue(source.chk_lock_levels.isChecked())

    def test_apply_settings_before_any_grab_says_so(self) -> None:
        target = self._target("grab-nothing")
        self._activate(target)
        with patch(
            "PyQt6.QtWidgets.QMessageBox.information"
        ) as information:
            self.window.run_command("apply_display_settings")
        information.assert_called_once()
        self.assertFalse(target.chk_lock_levels.isChecked())

    def test_shift_c_applies_to_the_active_window_only(self) -> None:
        self.assertEqual(
            self.window._effective_command_shortcuts()["apply_display_settings"],
            "Shift+C",
        )
        self.assertEqual(
            self.window._shortcut_to_commands["Shift+C"],
            ["apply_display_settings"],
        )
        self._grab_from_source(lock=True, aspect=True, tight=False)
        active = self._target("key-active")
        other = self._target("key-other", seed=5)
        self._activate(active)

        # Shift is down for ⇧C; it still means the active window only.
        with patch.object(
            QApplication, "keyboardModifiers", return_value=SHIFT
        ), patch.object(QApplication, "focusWidget", return_value=active.viewer):
            QTest.keyClick(active.viewer, Qt.Key.Key_C, SHIFT)
        QTest.qWait(250)

        self._assert_grabbed_levels(active)
        self.assertTrue(active.chk_lock_levels.isChecked())
        self.assertTrue(active.chk_lock_aspect.isChecked())
        self.assertFalse(other.chk_lock_levels.isChecked())
        self.assertFalse(other.chk_lock_aspect.isChecked())

        # Typed in a text field, ⇧C is a capital C and applies nothing.
        self._activate(other)
        other.btn_hist.setChecked(True)
        with patch.object(
            QApplication, "focusWidget", return_value=other.edit_hist_low
        ):
            QTest.keyClick(other.edit_hist_low, Qt.Key.Key_C, SHIFT)
        QTest.qWait(100)
        self.assertFalse(other.chk_lock_levels.isChecked())
        self.assertFalse(other.chk_lock_aspect.isChecked())

    def test_shift_s_saves_the_view_and_s_applies_it_not_while_typing(
        self,
    ) -> None:
        shortcuts = self.window._effective_command_shortcuts()
        self.assertEqual(shortcuts["save_view"], "Shift+S")
        self.assertEqual(shortcuts["apply_view"], "S")
        self.assertEqual(self.window._shortcut_to_commands["Shift+S"], ["save_view"])
        self.assertEqual(self.window._shortcut_to_commands["S"], ["apply_view"])
        source = self._display("view-source", np.zeros((1, 8, 9)))
        source.chk_lock_aspect.setChecked(False)
        source.viewer.plot.vb.setRange(
            xRange=(1.0, 4.0), yRange=(2.0, 6.0), padding=0.0
        )
        self._activate(source)
        source.btn_hist.setChecked(True)

        # Typed in a text field, S and ⇧S are letters: nothing is saved or
        # applied (with no saved view, S would say so in a message).
        with patch.object(
            QApplication, "focusWidget", return_value=source.edit_hist_low
        ), patch("PyQt6.QtWidgets.QMessageBox.information") as information:
            QTest.keyClick(source.edit_hist_low, Qt.Key.Key_S, SHIFT)
            QTest.keyClick(source.edit_hist_low, Qt.Key.Key_S)
        information.assert_not_called()
        self.assertIsNone(self.window._saved_roi_view)

        with patch.object(QApplication, "focusWidget", return_value=source.viewer):
            QTest.keyClick(source.viewer, Qt.Key.Key_S, SHIFT)
        self.assertIsNotNone(self.window._saved_roi_view)
        np.testing.assert_allclose(self.window._saved_roi_view["x_range"], (1.0, 4.0))

        target = self._display("view-target", np.ones((1, 12, 14)))
        target.chk_lock_aspect.setChecked(False)
        self._activate(target)
        target.btn_hist.setChecked(True)
        with patch.object(
            QApplication, "focusWidget", return_value=target.edit_hist_low
        ):
            QTest.keyClick(target.edit_hist_low, Qt.Key.Key_S)
        self.assertGreater(target.viewer.plot.vb.viewRange()[0][1], 10.0)

        with patch.object(QApplication, "focusWidget", return_value=target.viewer):
            QTest.keyClick(target.viewer, Qt.Key.Key_S)
        view_x, view_y = target.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(view_x, (1.0, 4.0), atol=1e-6)
        np.testing.assert_allclose(view_y, (2.0, 6.0), atol=1e-6)
        # The saved view stays as it was.
        np.testing.assert_allclose(self.window._saved_roi_view["x_range"], (1.0, 4.0))

if __name__ == "__main__":
    unittest.main()
