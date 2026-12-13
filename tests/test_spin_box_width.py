"""Number fields of a fixed width keep the room for their number where the
arrows take more of it (a Windows user, 2026-12-12, of the drift in
Interactive XMC(L)D: "it only shows the two arrows"; Windows 11 draws them
side by side)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRect
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDoubleSpinBox,
    QLineEdit,
    QProxyStyle,
    QSpinBox,
    QStyle,
    QStyleFactory,
)

import pyathina
from pyathina.models import ImageStack
from pyathina.ui_features import CompactDoubleSpinBox, set_spin_box_width
from pyathina.xmcd import InteractiveXMCDWindow


class SideBySideArrows(QProxyStyle):
    """The spin boxes of Qt's Windows 11 style: two arrows of ``arrow``
    pixels beside each other, and a frame of 2."""

    def __init__(self, arrow: int) -> None:
        super().__init__("Fusion")
        self.arrow = arrow

    def subControlRect(self, control, option, part, widget=None):  # noqa: N802 (Qt API)
        if control != QStyle.ComplexControl.CC_SpinBox or part != QStyle.SubControl.SC_SpinBoxEditField:
            return super().subControlRect(control, option, part, widget)
        arrows = option.buttonSymbols != QAbstractSpinBox.ButtonSymbols.NoButtons
        taken = 4 + (2 * self.arrow + 8 if arrows else 0)
        return QRect(2, 2, option.rect.width() - taken, option.rect.height() - 4)


class SpinBoxWidthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def room(self, spin) -> int:
        spin.show()
        self.app.processEvents()
        return spin.findChild(QLineEdit).width()

    def test_the_number_has_the_same_room_whatever_the_arrows(self) -> None:
        for arrow in (12, 16, 20):
            style = SideBySideArrows(arrow)
            for kind in (QSpinBox, QDoubleSpinBox, CompactDoubleSpinBox):
                for width in (50, 64, 96):
                    spin = kind()
                    spin.setStyle(style)
                    with self.subTest(arrow=arrow, kind=kind.__name__, width=width):
                        spin.setFixedWidth(width)
                        self.assertLess(self.room(spin), width - 30)  # as it was
                        set_spin_box_width(spin, width)
                        self.assertEqual(self.room(spin), width - 16)  # as on the Mac
                    spin.close()
                    spin.setStyle(None)
                    spin.deleteLater()
        self.app.processEvents()

    def test_arrows_above_each_other_change_nothing(self) -> None:
        for name in QStyleFactory.keys():  # Fusion and what the system has
            style = QStyleFactory.create(name)
            spin = QDoubleSpinBox()
            spin.setStyle(style)
            set_spin_box_width(spin, 86)
            if name.casefold() != "windows11":
                self.assertEqual(spin.width(), 86, name)
            spin.setStyle(None)
            spin.deleteLater()

    @unittest.skipUnless("windows11" in QStyleFactory.keys(), "the style of Windows only")
    def test_the_drift_field_on_windows_11(self) -> None:
        # In Qt's own style, not one made here: 1.33's field had no room.
        before = self.app.style().objectName()
        self.app.setStyle(QStyleFactory.create("windows11"))
        self.addCleanup(lambda: self.app.setStyle(QStyleFactory.create(before)))
        images = [ImageStack(np.full((1, 40, 50), value), name="w") for value in (1.0, 2.0)]
        window = InteractiveXMCDWindow(*images, w1_name="w1", w2_name="w2")
        self.addCleanup(window.close)
        window.show()
        for spin, value in ((window.spin_drift, 0.25), (window.spin_factor, 1.02)):
            spin.setValue(value)
            needed = spin.fontMetrics().horizontalAdvance(spin.text())
            self.assertGreaterEqual(self.room(spin), needed + 4)  # and the cursor
            spin.setFixedWidth(50)
            self.assertLess(self.room(spin), needed)

    def test_a_field_without_arrows_stays_as_wide(self) -> None:
        spin = QSpinBox()
        spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        set_spin_box_width(spin, 60)
        self.assertEqual(spin.width(), 60)
        spin.deleteLater()

    def test_every_spin_box_of_a_fixed_width_uses_it(self) -> None:
        for path in sorted(Path(pyathina.__file__).parent.glob("*.py")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if re.search(r"\b(self\.)?(spin\w*|box)\.setFixedWidth\(", line):
                    # ui_features sets it; the fields of Make and Edit data have no arrows.
                    self.assertIn(path.name, ("ui_features.py", "waves_dialogs.py"), line.strip())


if __name__ == "__main__":
    unittest.main()
