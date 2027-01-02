"""Anything done to the look of a graph, in any order: a new window with the
kept look shows the same, and what is taken back leaves nothing."""

from __future__ import annotations

import json
import os
import random
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from tests.settled import settle
from tests.test_axis_dialog import CO, ENERGY, GraphCase, choose_in_menu, choose_side, double_click, drawn_numbers, tick_reverse, ticks, type_in, type_over
from tests.test_axis_dialog_images import ImageAxesCase
from tests.test_graph_title import title_of
from tests.test_legend_order import drag_to, names

TYPED = {
    "title": ("E_{0} (eV)", ""), "from": ("705", "0.5", ""), "to": ("725", "1.8", ""), "step": ("4", "0.2", ""),
    "minor": ("1", "0", ""), "decimals": ("2", ""),
}
FOR_BOTH = ("minor", "decimals")
STYLES = {"size": (9.0, 16.0, None), "color": ("#0000ff", None), "bold": (True, None), "font": ("Courier New", None)}


def one_step(dice: random.Random, look) -> str:
    """Something a user does with the Axis dialog."""
    dialog = look.dialog
    dialog.activateWindow()
    choose_side(dialog, dialog.cmb_axis.itemText(dice.randrange(dialog.cmb_axis.count())), dialog.cmb_axis)
    every = dialog.cmb_axis.currentText() == "All"
    what = dice.choice(("box", "box", "box", "ticks", "labels", "reverse", "frame", "automatic", "text", "text"))
    if what == "text":
        text = dice.choice(["all", *look.texts()])
        key = dice.choice(list(STYLES))
        value = dice.choice(STYLES[key])
        look.open_text_dialog(text)
        look.text_dialog._choose(key, value)
        return f"{text} {key} {value}"
    if what == "box":
        key = dice.choice(FOR_BOTH if every else list(TYPED))
        text = dice.choice(TYPED[key])
        type_in(dialog, key, text)
        return f"{dialog.axis} {key} {text}"
    if what in ("ticks", "labels"):
        box = dialog.cmb_ticks if what == "ticks" else dialog.cmb_labels
        choose_side(dialog, box.itemText(dice.randrange(box.count())), box)
    elif what == "reverse" and not every:
        tick_reverse(dialog)
    elif what == "frame" and not look.on_image:
        dialog.chk_frame.click()
    elif what == "automatic" and dice.random() < 0.3:
        dialog.btn_automatic.click()
    return f"{dialog.axis} {what}"


def all_back(look) -> None:
    for name in look.axes:
        look.open_dialog(name)
        look.dialog.btn_automatic.click()
    look.open_text_dialog("all")
    look.text_dialog.btn_automatic.click()
    look.close_dialog()


def seen_axes(look) -> dict:
    """What one reads of the axes. (Not the pixels: pyqtgraph gives the numbers
    a little more room where longer ones stood before.)"""
    view = look.plot.vb
    return {
        "range": [round(end, 2) for ends in view.viewRange() for end in ends], "turned": (view.xInverted(), view.yInverted()),
        "axes": [(drawn_numbers(axis), len(ticks(axis)), axis.label.isVisible() and axis.label.toPlainText(), axis.side()) for axis in look.axes.values()],
    }


class SequenceTests(GraphCase):
    def four(self):
        window = self.saved()
        for name, part in (("ni", 0.5), ("mn", 0.3)):
            window.add_dropped_profile(name, f"{name}_plus", ENERGY, part * CO, unit="eV")
        settle(40)
        return window, window.graph_look

    def seen(self, window) -> dict:
        """All of the graph."""
        settle(40)
        window.plot_widget.marquee.autoscale()
        settle(40)
        look = window.graph_look
        return {**seen_axes(look), "title": title_of(look), "legend": look.legend.isVisible() and names(look), "frame": look.framed()}

    def test_a_graph(self) -> None:
        for seed in range(3):
            dice, done = random.Random(seed), []
            window, look = self.four()
            plain, begun = self.seen(window), look.state()
            look.open_dialog("bottom")
            for _step in range(25):
                if dice.random() < 0.6:
                    done.append(one_step(dice, look))
                    continue
                window.activateWindow()
                what = dice.choice(("title", "menu", "legend", "name"))
                done.append(what)
                if what == "title":
                    look.edit_graph_title()
                    type_over(look, dice.choice(("Fe L_{3}", "", "Fe_plus")))
                elif what == "menu":
                    choose_in_menu(look, "Title")
                    if look.editor is not None and look.editor._done is not None:  # (a graph without a title asks for one)
                        type_over(look, "")
                elif what == "legend" and look.legend.isVisible():
                    drag_to(look, *dice.sample(range(4), 2))
                elif what == "name" and look.legend.isVisible():
                    double_click(look, look.legend.items[dice.randrange(4)][1].sceneBoundingRect().center())
                    type_over(look, dice.choice(("m_{spin}", "")))
            with self.subTest(seed=seed, done=done):
                kept = json.loads(json.dumps(look.state()))
                other, its = self.four()
                its.restore(kept)
                self.assertEqual(its.state(), look.state())
                self.assertEqual(self.seen(other), self.seen(window))
                all_back(look)
                look.set_title(None)
                look.names, look.legend_order = {}, []
                look.show_legend(look.rows)
                self.assertEqual(look.state(), begun)
                self.assertEqual(self.seen(window), plain)


class ImageSequenceTests(ImageAxesCase):
    def test_an_image(self) -> None:
        for seed in range(3):
            dice, done = random.Random(seed), []
            window = self.image()
            look = window.viewer.look
            plain = seen_axes(look)
            look.open_dialog("top")
            for _step in range(20):
                done.append(one_step(dice, look))
            with self.subTest(seed=seed, done=done):
                other = self.image()
                other.viewer.look.restore(json.loads(json.dumps(look.state())))
                self.assertEqual(other.viewer.look.state(), look.state())
                for one in (window, other):
                    one.viewer.look.autoscale()
                settle(60)
                self.assertEqual(seen_axes(other.viewer.look), seen_axes(look))
                all_back(look)
                self.assertEqual(look.state(), {})
                window.viewer.fit_image_tight()
                settle(60)
                self.assertEqual(seen_axes(look), plain)


if __name__ == "__main__":
    unittest.main()
