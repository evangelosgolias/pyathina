"""Words and numbers are readable whole, also with the larger text that a
person has chosen for the computer."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox, QGridLayout, QWidget

from pyathina.band_sharpen_dialog import SharpenDialog
from pyathina.models import ImageStack
from pyathina.peak_fit_window import _ParameterRow
from pyathina.problem_report import ReportDialog
from pyathina.xps_periodic_table import XPSPeriodicTableWindow
from tests.qt_cleanup import dispose

SIZES = (12, 13, 18, 27)  # pixels


class LargeTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def with_text_of(self, pixels: int, make) -> QWidget:
        """A window as it is with text of this size, at its smallest."""
        usual = self.app.font()
        font = self.app.font()
        font.setPixelSize(pixels)
        self.app.setFont(font)
        try:
            window = make()
            self.addCleanup(dispose, window)
            window.show()
            window.resize(1, 1)  # (Qt keeps to the smallest that the window allows)
            self.app.processEvents()
        finally:
            self.app.setFont(usual)
        return window

    def assert_shown(self, spin: QDoubleSpinBox, text: str) -> None:
        room = spin.lineEdit().contentsRect().width() - 4  # (what Qt leaves free at its ends)
        self.assertGreaterEqual(room, spin.lineEdit().fontMetrics().horizontalAdvance(text), text)

    def test_the_boxes_of_the_photoemission_database(self) -> None:
        for pixels in SIZES:
            with self.subTest(pixels=pixels):
                window = self.with_text_of(pixels, XPSPeriodicTableWindow)
                for spin in (window.photon_spin, window.low_spin, window.high_spin):
                    self.assert_shown(spin, "1253.62 eV")
                self.assert_shown(window.work_spin, "4.50 eV")
                for box in (window.core_check, window.auger_check, window.cross_section_check):
                    self.assertGreaterEqual(box.width(), box.minimumSizeHint().width(), box.text())

    def test_a_position_in_the_peak_fit(self) -> None:
        def make() -> QWidget:
            card = QWidget()
            card.row = _ParameterRow(QGridLayout(card), 0, "center")
            return card

        for pixels in SIZES:
            with self.subTest(pixels=pixels):
                self.assert_shown(self.with_text_of(pixels, make).row.spin, "1253.62")

    def test_the_words_in_dialogs(self) -> None:
        stack = ImageStack(np.random.default_rng(2).random((3, 12, 14)), name="bands")
        for pixels in SIZES:
            with self.subTest(pixels=pixels):
                dialog = self.with_text_of(pixels, lambda: SharpenDialog(stack))
                for widget in (*dialog.findChildren(QCheckBox), dialog.cmb_result):
                    self.assertGreaterEqual(widget.width(), widget.minimumSizeHint().width())
                dialog = self.with_text_of(pixels, ReportDialog)
                self.assertGreaterEqual(dialog.width(), dialog.layout().minimumSize().width())


if __name__ == "__main__":
    unittest.main()
