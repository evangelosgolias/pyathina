import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QValidator
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget

from pyathina.image_export import _normalized_uint8
from pyathina.ui_features import CompactDoubleSpinBox


class NumericControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_focus_change_and_stepping_preserve_internal_precision(self):
        window = QWidget()
        layout = QVBoxLayout(window)
        spin = CompactDoubleSpinBox()
        spin.setRange(-1e12, 1e12)
        spin.setDecimals(12)
        spin.setSingleStep(.01)
        layout.addWidget(spin)
        other = QLineEdit()
        layout.addWidget(other)
        window.show()
        try:
            value = 1.234567891123
            spin.setValue(value)
            spin.setFocus()
            self.app.processEvents()
            other.setFocus()
            self.app.processEvents()
            spin.interpretText()
            self.assertEqual(spin.value(), value)
            spin.stepUp()
            self.assertAlmostEqual(spin.value(), value + .01, places=12)
        finally:
            window.close()

    def test_scientific_notation_can_be_typed_and_committed(self):
        spin = CompactDoubleSpinBox()
        spin.setDecimals(12)
        spin.setRange(-1e12, 1e12)
        spin.setKeyboardTracking(False)
        for text, expected in (("1e-7", 1e-7), ("-2.5e-6", -2.5e-6), ("1e10", 1e10), ("1.2345", 1.2345)):
            self.assertEqual(spin.validate(text, len(text))[0], QValidator.State.Acceptable)
            spin.lineEdit().selectAll()
            QTest.keyClicks(spin.lineEdit(), text)
            QTest.keyClick(spin.lineEdit(), Qt.Key.Key_Return)
            self.assertEqual(spin.value(), expected)
        for text in ("nan", "inf", "1e99", "garbage"):
            self.assertNotEqual(spin.validate(text, len(text))[0], QValidator.State.Acceptable)


class ExportNormalizationTests(unittest.TestCase):
    def test_nonfinite_pixels_do_not_affect_finite_contrast(self):
        # +inf (a ratio with 0 below) is white, as in the window; it was black.
        with np.errstate(all="raise"):
            values = _normalized_uint8(np.array([0., 1., 2., np.nan, np.inf, -np.inf]))
        np.testing.assert_array_equal(values, [0, 128, 255, 0, 255, 0])

    def test_constant_and_invalid_images(self):
        np.testing.assert_array_equal(_normalized_uint8(np.array([3., np.inf, 3.])), [127, 255, 127])
        np.testing.assert_array_equal(_normalized_uint8(np.array([np.nan, np.inf, -np.inf])), [0, 255, 0])
