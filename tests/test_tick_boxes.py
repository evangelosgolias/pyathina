"""Tick boxes of lists, trees and tables, drawn by athina on the Mac (the
user, 2026-12-13, of Repeat Processing in the standalone app: "Repeat
operation does not allow to select the other waves to do it!"; Qt 6.11 draws
only the first row's box there, in the wrong place)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
)

import pyathina
from pyathina.repeat_processing import Step
from pyathina.repeat_processing_dialog import RepeatProcessingDialog
from pyathina.ui_features import TickBoxStyle, show_tick_boxes

ON, OFF = Qt.CheckState.Checked, Qt.CheckState.Unchecked


class TickBoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def marked(self, view, rects) -> list[int]:
        """How many pixels left of each row's text are not background."""
        # No row selected or in focus: they have another background.
        view.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view.resize(260, 260)
        view.show()
        self.app.processEvents()
        image = view.viewport().grab().toImage()
        ratio = image.devicePixelRatio()
        counts = []
        for rect in rects():
            ground = image.pixelColor(int((rect.right() - 4) * ratio), int(rect.center().y() * ratio))
            counts.append(sum(
                image.pixelColor(x, y) != ground
                for x in range(int((rect.left() + 1) * ratio), int((rect.left() + 18) * ratio))
                for y in range(int(rect.top() * ratio) + 1, int(rect.bottom() * ratio) - 1)
            ))
        return counts

    def test_every_row_shows_its_box(self) -> None:
        states = (OFF, ON, OFF, ON, OFF)
        names = QListWidget()
        for state in states:
            item = QListWidgetItem("")
            item.setCheckState(state)
            names.addItem(item)
        tree = QTreeWidget()
        tree.setRootIsDecorated(False)
        for state in states:
            item = QTreeWidgetItem([""])
            item.setCheckState(0, state)
            tree.addTopLevelItem(item)
        table = QTableWidget(len(states), 1)
        for row, state in enumerate(states):
            item = QTableWidgetItem("")
            item.setCheckState(state)
            table.setItem(row, 0, item)
        style = TickBoxStyle()
        for view, rects in (
            (names, lambda: [names.visualItemRect(names.item(row)) for row in range(5)]),
            (tree, lambda: [tree.visualItemRect(tree.topLevelItem(row)) for row in range(5)]),
            (table, lambda: [table.visualItemRect(table.item(row, 0)) for row in range(5)]),
        ):
            view.setStyle(style)
            counts = self.marked(view, rects)
            with self.subTest(view=type(view).__name__, counts=counts):
                off, on = counts[::2], counts[1::2]
                self.assertGreater(min(off), 15)  # the outline
                self.assertGreater(min(on), 2 * max(off))  # filled
                self.assertLess(max(off) - min(off), 12)  # every row the same
            view.close()
            view.setStyle(None)
            view.deleteLater()
        self.app.processEvents()

    def test_every_view_with_tick_boxes_asks_for_them(self) -> None:
        # A new list with tick boxes would show none in the standalone app.
        for path in sorted(Path(pyathina.__file__).parent.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            if re.search(r"\.setCheckState\(", source) and path.name != "ui_features.py":
                self.assertIn("show_tick_boxes(", source, path.name)

    @unittest.skipUnless(sys.platform == "darwin", "the Mac's style only")
    def test_the_views_share_one_style_that_outlives_them(self) -> None:
        first, second = QListWidget(), QListWidget()
        show_tick_boxes(first)
        show_tick_boxes(second)
        style = second.style()
        self.assertIsInstance(style, TickBoxStyle)
        self.assertIs(first.style(), style)
        self.assertIs(style.parent(), self.app)
        first.deleteLater()
        second.deleteLater()


class RepeatDialogClickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_click_on_a_row_ticks_it(self) -> None:
        steps = [
            Step(0, {"operation": "flip_stack"}, "Flip stack"),
            Step(1, {"operation": "drift_correction"}, "Drift correction", reason="each has its own"),
        ]
        dialog = RepeatProcessingDialog(
            [("s", "w504_magnitude", steps)],
            [("s", "w504_magnitude"), *((f"w{i}", f"w{i}") for i in (504, 505, 506, 507))],
            source_id="s",
        )
        dialog.show()
        self.app.processEvents()
        targets = dialog.list_targets

        def click(view, row, x) -> None:
            rect = view.visualItemRect(view.item(row))
            QTest.mouseClick(
                view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(rect.left() + x, rect.center().y())
            )
            self.app.processEvents()

        self.assertEqual(dialog.btn_repeat.text(), "Repeat on 0 Datasets")
        click(targets, 2, 90)  # on the name
        click(targets, 4, 90)
        self.assertEqual(dialog.target_ids(), ["w505", "w507"])
        self.assertEqual(dialog.btn_repeat.text(), "Repeat on 2 Datasets")
        click(targets, 2, 11)  # on the box: once, not twice
        self.assertEqual(dialog.target_ids(), ["w507"])
        click(targets, 3, 11)
        self.assertEqual(dialog.target_ids(), ["w506", "w507"])
        # On the box of the row whose name was clicked last (it did nothing).
        click(targets, 1, 90)
        for wanted in (["w506", "w507"], ["w504", "w506", "w507"], ["w506", "w507"]):
            click(targets, 1, 11)
            self.assertEqual(dialog.target_ids(), wanted)
        targets.setCurrentRow(4)
        QTest.keyClick(targets, Qt.Key.Key_Space)
        self.assertEqual(dialog.target_ids(), ["w506"])
        # The steps too, but not one that cannot be repeated.
        click(dialog.list_steps, 0, 60)
        self.assertEqual(dialog.step_indexes(), [])
        click(dialog.list_steps, 0, 60)
        click(dialog.list_steps, 1, 60)
        self.assertEqual(dialog.step_indexes(), [0])
        self.assertEqual(dialog.list_steps.item(1).checkState(), OFF)
        dialog.close()
        dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
