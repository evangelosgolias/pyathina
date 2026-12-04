from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtWidgets import QApplication, QCheckBox

from pyathina.qt_signals import signals_blocked
from tests.qt_cleanup import dispose


class SignalsBlockedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.first = QCheckBox()
        self.second = QCheckBox()
        self.toggled: list[bool] = []
        self.first.toggled.connect(self.toggled.append)
        self.second.toggled.connect(self.toggled.append)

    def tearDown(self) -> None:
        dispose(self.first, self.second)

    def test_blocks_inside_and_unblocks_after(self) -> None:
        with signals_blocked(self.first, self.second):
            self.first.setChecked(True)
            self.second.setChecked(True)
            self.assertTrue(self.first.signalsBlocked())
        self.assertEqual(self.toggled, [])
        self.assertFalse(self.first.signalsBlocked())
        self.assertFalse(self.second.signalsBlocked())
        self.first.setChecked(False)
        self.assertEqual(self.toggled, [False])

    def test_inner_block_keeps_an_outer_block(self) -> None:
        # blockSignals(False) at the end of an inner block used to switch
        # the signals on in the middle of the outer one.
        with signals_blocked(self.first):
            with signals_blocked(self.first):
                pass
            self.assertTrue(self.first.signalsBlocked())
            self.first.setChecked(True)
        self.assertEqual(self.toggled, [])
        self.assertFalse(self.first.signalsBlocked())

    def test_unblocks_when_the_block_raises(self) -> None:
        with self.assertRaises(ValueError):
            with signals_blocked(self.first):
                raise ValueError("boom")
        self.assertFalse(self.first.signalsBlocked())

    def test_same_object_twice(self) -> None:
        with signals_blocked(self.first, self.first):
            self.assertTrue(self.first.signalsBlocked())
        self.assertFalse(self.first.signalsBlocked())


if __name__ == "__main__":
    unittest.main()
