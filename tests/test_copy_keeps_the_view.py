"""Copy leaves an image window as it is. Its message opened a status bar in the
window, which took its height from the image: with 1:1 and Tight on there were
empty bands beside it from then on (reported with a video, 23 December 2026)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QStatusBar, QWidget

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class CopyKeepsTheViewTests(MainWindowTestCase):
    def test_the_image_stays_tight(self) -> None:
        stack = ImageStack(np.random.default_rng(1).random((1, 70, 71)), name="w507")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(True)
        display.chk_tight_area.setChecked(True)
        for _ in range(3):
            self.app.processEvents()
        view = display.viewer.plot.vb

        def seen() -> tuple:
            return display.size(), display.viewer.size(), np.round(np.ravel(view.viewRange()), 9).tolist()

        before = seen()
        self.assertTrue(display.copy_displayed_image_to_clipboard())
        for _ in range(3):
            self.app.processEvents()
        self.assertEqual(seen(), before)
        self.assertEqual(display.findChildren(QStatusBar), [])
        message = display.findChild(QWidget, "window_message")
        self.assertTrue(message.isVisible())
        # (The text shown is shortened where the letters are wide.)
        self.assertIn("Copied displayed image", message.accessibleDescription())
        self.assertTrue(display.rect().contains(message.geometry()))  # it widens nothing


if __name__ == "__main__":
    unittest.main()
