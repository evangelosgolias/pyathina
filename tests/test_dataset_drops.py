"""Datasets dragged from the Data Browser onto a tool's dataset list: the
list picks the dataset as if chosen from it; several fill the lists of the
group in order; a dataset the list does not offer is refused."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt
from PyQt6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent
from PyQt6.QtWidgets import QApplication, QComboBox, QTableWidget

from pyathina.app import MainWindow
from pyathina.dataset_drops import (
    DATASET_MIME_TYPE,
    accept_dataset_drops,
    accept_dataset_drops_on,
    dataset_mime,
    decode_dataset_ids,
    is_lit,
)
from pyathina.models import ImageStack
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.ui_features import RefreshingComboBox
from pyathina.workspace import DataBrowserTree
from tests.qt_cleanup import dispose

ACTIONS = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction


def enter(widget, mime: QMimeData) -> bool:
    event = QDragEnterEvent(
        QPoint(5, 5), ACTIONS, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(widget, event)
    return event.isAccepted()


def drop(widget, mime: QMimeData) -> bool:
    if not enter(widget, mime):
        return False
    event = QDropEvent(
        QPointF(5, 5), ACTIONS, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(widget, event)
    return event.isAccepted() and event.dropAction() == Qt.DropAction.CopyAction


def dataset_list(*ids: str) -> QComboBox:
    combo = QComboBox()
    for item_id in ids:
        combo.addItem(f"name of {item_id}", item_id)
    return combo


class DropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_dataset_the_list_offers_is_picked(self) -> None:
        combo = dataset_list("a", "b")
        accept_dataset_drops(combo)
        changed, activated = [], []
        combo.currentIndexChanged.connect(changed.append)
        combo.activated.connect(activated.append)
        self.assertTrue(drop(combo, dataset_mime(["b"])))
        self.assertEqual(combo.currentData(), "b")
        self.assertEqual((changed, activated), ([1], [1]))

    def test_a_dataset_the_list_does_not_offer_is_refused(self) -> None:
        combo = dataset_list("a", "b")
        accept_dataset_drops(combo)
        self.assertFalse(enter(combo, dataset_mime(["other kind"])))
        self.assertFalse(drop(combo, dataset_mime(["other kind"])))
        self.assertEqual(combo.currentData(), "a")
        combo.setEnabled(False)  # nor while the list is off
        self.assertFalse(enter(combo, dataset_mime(["b"])))

    def test_several_datasets_fill_the_group_in_order(self) -> None:
        red, green, blue = (dataset_list("a", "b", "c") for _ in range(3))
        accept_dataset_drops(red, green, blue)
        self.assertTrue(drop(red, dataset_mime(["c", "a", "b"])))
        self.assertEqual([c.currentData() for c in (red, green, blue)], ["c", "a", "b"])
        # From the list dropped on, on; one the lists do not offer is skipped.
        self.assertTrue(drop(green, dataset_mime(["b", "x", "c"])))
        self.assertEqual([c.currentData() for c in (red, green, blue)], ["c", "b", "c"])

    def test_the_lists_a_drop_would_fill_light_up(self) -> None:
        w1, w2 = dataset_list("a", "b"), dataset_list("a", "b")
        for combo in (w1, w2):
            combo.resize(160, 26)
        accept_dataset_drops(w1, w2)
        size = w1.sizeHint()
        self.assertTrue(enter(w1, dataset_mime(["b"])))
        self.assertEqual((is_lit(w1), is_lit(w2)), (True, False))
        self.assertEqual(w1.sizeHint(), size)  # drawn on top: nothing moves
        self.assertTrue(enter(w1, dataset_mime(["b", "a"])))  # fills both
        self.assertEqual((is_lit(w1), is_lit(w2)), (True, True))
        QApplication.sendEvent(w1, QDragLeaveEvent())
        self.assertEqual((is_lit(w1), is_lit(w2)), (False, False))
        self.assertFalse(enter(w1, dataset_mime(["other kind"])))  # refused: no light
        self.assertFalse(is_lit(w1))
        self.assertTrue(drop(w1, dataset_mime(["b"])))  # dropped: the light goes
        self.assertEqual((is_lit(w1), is_lit(w2)), (False, False))

    def test_a_list_that_refills_on_opening_refills_first(self) -> None:
        entries = ["a"]

        def fill() -> None:
            combo.clear()
            for item_id in entries:
                combo.addItem(item_id, item_id)

        combo = RefreshingComboBox(fill)
        fill()
        accept_dataset_drops(combo)
        entries.append("new")  # made after the list was filled
        self.assertTrue(drop(combo, dataset_mime(["new"])))
        self.assertEqual(combo.currentData(), "new")

    def test_a_widget_takes_the_datasets_it_says_it_uses(self) -> None:
        table = QTableWidget(0, 1)
        table.resize(200, 120)
        got = []
        accept_dataset_drops_on(
            table, lambda ids: [i for i in ids if i.startswith("spectrum")], got.append
        )
        viewport = table.viewport()  # a table's drags go to its viewport
        self.assertFalse(enter(viewport, dataset_mime(["image"])))  # none it uses
        self.assertFalse(is_lit(table))
        self.assertTrue(enter(viewport, dataset_mime(["image", "spectrum 1"])))
        self.assertTrue(is_lit(table))
        QApplication.sendEvent(viewport, QDragLeaveEvent())
        self.assertFalse(is_lit(table))
        self.assertTrue(drop(viewport, dataset_mime(["spectrum 2", "image", "spectrum 1"])))
        self.assertEqual(got, [["spectrum 2", "spectrum 1"]])
        self.assertFalse(is_lit(table))
        text = QMimeData()
        text.setText("spectrum 1")
        self.assertFalse(enter(viewport, text))  # not datasets: the table's own
        table.setEnabled(False)
        self.assertFalse(enter(viewport, dataset_mime(["spectrum 1"])))

    def test_a_widget_is_asked_once_per_drag(self) -> None:
        # Which datasets it takes is asked as the drag comes in and at the
        # drop, not at every move (a list of every spectrum, say).
        table = QTableWidget(0, 1)
        asked = []

        def usable(ids):
            asked.append(list(ids))
            return [i for i in ids if i.startswith("spectrum")]

        got = []
        accept_dataset_drops_on(table, usable, got.append)
        viewport = table.viewport()
        mime = dataset_mime(["spectrum 1", "image"])
        self.assertTrue(enter(viewport, mime))
        for x in range(6, 12):
            move = QDragMoveEvent(
                QPoint(x, 5), ACTIONS, mime, Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(viewport, move)
            self.assertTrue(move.isAccepted())
        self.assertEqual(len(asked), 1)
        self.assertTrue(drop(viewport, mime))  # enter and drop: asked again
        self.assertEqual(got, [["spectrum 1"]])
        # The next drag is asked about again.
        self.assertFalse(enter(viewport, dataset_mime(["image"])))
        self.assertEqual(asked[-1], ["image"])
        dispose(table)

    def test_other_drags_are_not_taken(self) -> None:
        combo = dataset_list("a")
        accept_dataset_drops(combo)
        text = QMimeData()
        text.setText("a")
        self.assertFalse(enter(combo, text))

    def test_the_data_browser_drags_this_format(self) -> None:
        self.assertEqual(DataBrowserTree.DATASET_MIME_TYPE, DATASET_MIME_TYPE)
        self.assertEqual(decode_dataset_ids('["b", "a", "b", " "]'), ["b", "a"])
        self.assertEqual(decode_dataset_ids("single"), ["single"])
        self.assertEqual(decode_dataset_ids(""), [])


class ToolDropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_sum_rules_take_w1_and_w2(self) -> None:
        rules = SumRulesWindow()
        self.addCleanup(rules.close)
        rules.set_sources(
            [("a", "Fe_plus"), ("b", "Fe_minus"), ("c", "Fe_plus_2")], "a", "b",
            [("image", "Whole image")], "image",
        )
        sent = []
        rules.sources_changed.connect(lambda: sent.append(rules.source_ids()))
        self.assertTrue(drop(rules.cmb_w1, dataset_mime(["c"])))
        self.assertEqual(rules.source_ids(), ("c", "b"))
        self.assertEqual(sent, [("c", "b")])
        self.assertTrue(drop(rules.cmb_w1, dataset_mime(["b", "a"])))
        self.assertEqual(rules.source_ids(), ("b", "a"))

    def test_the_rgb_composite_takes_its_maps(self) -> None:
        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(dispose, window)
        ids = [
            window.add_stack_to_experiment(
                ImageStack(np.full((1, 20, 30), value, np.float32), name=name)
            )
            for name, value in (("Fe", 1.0), ("Co", 2.0), ("Ni", 3.0))
        ]
        window.show_rgb_composite(ids[:2])
        composite = window.rgb_composite_window
        self.addCleanup(composite.close)
        self.assertEqual(composite.channel_names()[:2], ["Fe", "Co"])
        # A map made after the composite opened, dropped on the third row.
        later = window.add_stack_to_experiment(
            ImageStack(np.full((1, 20, 30), 4.0, np.float32), name="Mn")
        )
        self.assertTrue(drop(composite.rows[2].combo, dataset_mime([later])))
        self.assertEqual(composite.channel_ids()[2], later)
        # Two maps on the first row: red and green.
        self.assertTrue(drop(composite.rows[0].combo, dataset_mime([ids[2], ids[0]])))
        self.assertEqual(composite.channel_ids(), [ids[2], ids[0], later])
        # A dataset the lists do not offer (gone since the drag began) is
        # refused.
        self.assertFalse(drop(composite.rows[1].combo, dataset_mime(["gone"])))
        self.assertEqual(composite.channel_ids()[1], ids[0])


if __name__ == "__main__":
    unittest.main()
