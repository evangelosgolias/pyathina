"""Windows go with what they belong to (review V of the eleventh hunt)."""

from __future__ import annotations

from unittest.mock import patch

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class WindowsOfDatasetsTests(MainWindowTestCase):
    def test_fft_filtering_closes_with_its_image(self) -> None:
        """As particle analysis, PCA and Rotate image do: it stayed, could
        save nothing, and kept the image in memory."""
        item_id = self.window.add_stack_to_experiment(ImageStack(np.random.default_rng(1).random((1, 16, 16)), name="img"))
        self.window.workspace.select_datasets([item_id])
        self.window.open_fft_filter()
        (editor,) = self.window.fft_filter_windows
        self.assertTrue(self.window._dataset_displayed(item_id))  # Clean Up keeps what is worked on
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_item(item_id)
        self.assertEqual(self.window.fft_filter_windows, [])
        self.assertTrue(self._wait_until(lambda: not self._shows(editor)))

    @staticmethod
    def _shows(window) -> bool:
        from PyQt6 import sip

        return not sip.isdeleted(window) and window.isVisible()
