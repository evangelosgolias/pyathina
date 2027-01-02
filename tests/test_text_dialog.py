"""The Text window: words, font, size, color and style of each text of a graph
or an image."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QFontInfo, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QColorDialog

from pyathina import theme
from pyathina.figure_clipboard import render_view
from pyathina.graph_look import DEFAULTS_KEY
from pyathina.graph_text import font_families
from tests.settled import differs, settle
from tests.test_axis_dialog import CO, ENERGY, FE, LEFT, GraphCase, double_click, drawn_numbers, numbers_place, on_screen, type_over
from tests.test_axis_dialog_images import ImageAxesCase
from tests.test_graph_title import on_title, title_of
from tests.test_legend_order import drag_to, names

ALL_STYLES = {"font": "Courier New", "size": 17.0, "color": "#2e7d32", "bold": True, "italic": True, "underline": True, "strikethrough": True}


def place_of(look, text: str) -> QPointF:
    """Where a text is drawn, in the scene."""
    if text == "title":
        return on_title(look)
    if text.startswith("name "):
        return next(
            label.sceneBoundingRect().center()
            for (_curve, key, _usual), (_sample, label) in zip(look.rows_in_order(), look.legend.items) if key == text[5:]
        )
    axis, _, part = text.partition(" ")
    if part == "title":
        return look.axes[axis].label.sceneBoundingRect().center()
    if axis != "top":
        return numbers_place(look, axis)
    view = look.plot.vb.sceneBoundingRect()
    return QPointF(view.center().x() + 11, view.top() - 10)


def right_click_text(look, place: QPointF):
    """Right-click there, and Text… in the menu: the window."""
    viewport = look.plot.getViewWidget().viewport()
    QTest.mouseClick(viewport, Qt.MouseButton.RightButton, pos=on_screen(look, place))
    settle(30)
    menu = QApplication.activePopupWidget()
    action = next(action for action in menu.actions() if action.text() == "Text…")
    QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())
    settle(30)
    return look.text_dialog


def choose_text(dialog, text: str) -> None:
    """In the list, by the keyboard."""
    box = dialog.cmb_text
    box.setFocus()
    while box.currentData() != text:
        QTest.keyClick(box, Qt.Key.Key_Down if box.currentIndex() < box.findData(text) else Qt.Key.Key_Up)
    settle(5)


def type_into(edit, letters: str) -> None:
    edit.setFocus()
    edit.selectAll()
    QTest.keyClick(edit, Qt.Key.Key_Delete)
    QTest.keyClicks(edit, letters)
    settle(5)


def choose_font(dialog, family: str) -> None:
    box = dialog.cmb_font
    box.setCurrentIndex(box.findData(family) if family else 0)
    box.activated.emit(box.currentIndex())
    settle(5)


def pick_color(dialog, color: str) -> None:
    with patch.object(QColorDialog, "getColor", return_value=QColor(color)):
        QTest.mouseClick(dialog.btn_color, LEFT)
    settle(5)


def choose_all_of(dialog, style: dict) -> None:
    """Each control, by hand."""
    for key, value in style.items():
        if key == "font":
            choose_font(dialog, value)
        elif key == "size":
            type_into(dialog.edit_size, f"{value:g}")
        elif key == "color":
            pick_color(dialog, value)
        else:
            QTest.mouseClick(dialog.btn_ways[key], LEFT)


def is_gray(box) -> bool:
    return box.property("pyathina_style") == "automatic"


def is_there(look, text: str) -> bool:
    """Whether the text is drawn: not every window has all titles."""
    if text == "title":
        return bool(title_of(look))
    return not text.endswith(" title") or look.axes[text.split()[0]].label.isVisible()


def looks(dialog) -> dict:
    """What the boxes say."""
    return {
        "font": dialog.cmb_font.currentText(), "size": dialog.edit_size.text(), "color": dialog.btn_color.text(),
        **{way: True for way, button in dialog.btn_ways.items() if button.isChecked()},
    }


class TextCase(GraphCase):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(app_settings().remove, DEFAULTS_KEY)
        if "courier new" not in font_families() or "arial" not in font_families():
            self.skipTest("these fonts are not here")


class OpenTests(TextCase):
    TEXTS = ["Title", "Bottom axis, title", "Bottom axis, numbers", "Left axis, title", "Left axis, numbers"]

    def test_its_texts(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog()
        box = look.text_dialog.cmb_text
        self.assertEqual([box.itemText(n) for n in range(box.count())], [
            "All", *self.TEXTS, "Legend, all names", "Legend, w1 · Fe_plus", "Legend, w2 · Co_plus",
        ])
        look.set_name("co", r"\b{Co} L_{3}")
        self.assertEqual(box.itemText(box.count() - 1), "Legend, Co L3")
        # Curves come and go while it is open.
        window = self.windows[-1]
        window.add_dropped_profile("ni", "Ni_plus", ENERGY, 0.5 * CO, unit="eV")
        self.assertEqual(box.itemText(box.count() - 1), "Legend, w3 · Ni_plus")
        choose_text(look.text_dialog, "name ni")
        window.remove_dropped_profile(1)
        self.assertEqual((box.count(), look.text_dialog.text), (9, "all"))
        QTest.mouseClick(look.text_dialog.btn_ways["bold"], LEFT)
        self.assertEqual(look.style_of("name co"), {"bold": True})
        look.set_legend(False)
        self.assertEqual([box.itemText(n) for n in range(box.count())], ["All", *self.TEXTS])
        self.assertFalse(look.text_dialog.isModal())

    def test_a_right_click_chooses_the_text_there(self) -> None:
        for window in (self.saved(), self.z(), self.line()):
            look = window.graph_look
            for text in look.texts():
                if text == "legend" or not is_there(look, text):
                    continue
                dialog = right_click_text(look, place_of(look, text))
                with self.subTest(type(window).__name__, text=text):
                    self.assertTrue(dialog.isVisible())
                    self.assertEqual(dialog.text, text)
            # Where there is none, it stays at the text it was at.
            dialog = right_click_text(look, look.plot.vb.sceneBoundingRect().center())
            self.assertEqual(dialog.text, text)
            QTest.mouseClick(dialog.btn_close, LEFT)
            self.assertFalse(dialog.isVisible())

    def test_it_goes_with_its_window(self) -> None:
        window = self.saved()
        window.graph_look.open_text_dialog("title")
        dialog = window.graph_look.text_dialog
        window.close()
        settle(20)
        self.assertTrue(sip.isdeleted(dialog) or not dialog.isVisible())


class WordsTests(TextCase):
    def test_typed_words(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog("title")
        dialog = look.text_dialog
        for text, seen in (
            ("title", lambda: title_of(look)), ("bottom title", lambda: look.axes["bottom"].label.toPlainText().strip()),
            ("left title", lambda: look.axes["left"].label.toPlainText().strip()), ("name co", lambda: names(look)[1]),
        ):
            with self.subTest(text):
                choose_text(dialog, text)
                usual = seen()
                self.assertEqual((dialog.edit_words.text(), is_gray(dialog.edit_words)), (usual, True))
                type_into(dialog.edit_words, r"\b{Fe L_{3}}, \red{x}")
                self.assertEqual(seen(), "Fe L3, x")
                self.assertFalse(is_gray(dialog.edit_words))
                type_into(dialog.edit_words, "")
                self.assertEqual(seen(), usual)
                self.assertEqual(dialog.edit_words.text(), "")
                QTest.keyClick(dialog.edit_words, Qt.Key.Key_Tab)
                self.assertEqual((dialog.edit_words.text(), is_gray(dialog.edit_words)), (usual, True))
        self.assertEqual(look.state(), {"legend_shown": True})
        for text in ("all", "bottom numbers", "left numbers", "legend"):
            choose_text(dialog, text)
            self.assertFalse(dialog.edit_words.isEnabled())
            self.assertEqual(dialog.edit_words.text(), "")

    def test_what_is_typed_in_the_graph_is_shown(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog("name main")
        double_click(look, place_of(look, "name main"))
        type_over(look, r"\i{m}_{spin}")
        self.assertEqual(look.text_dialog.edit_words.text(), r"\i{m}_{spin}")
        self.assertEqual(names(look)[0], "mspin")
        self.assertIn("italic", look.legend.items[0][1].item.toHtml())
        double_click(look, place_of(look, "name main"))
        self.assertEqual(look.editor.text(), r"\i{m}_{spin}")
        type_over(look, "", Qt.Key.Key_Escape)

    def test_selected_letters_get_a_code(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog("title")
        dialog, edit = look.text_dialog, look.text_dialog.edit_words
        type_into(edit, "Fe L edge")
        edit.setSelection(3, 1)
        self.assertEqual(dialog.hint.text(), "For the letters that are selected in Words.")
        QTest.mouseClick(dialog.btn_ways["bold"], LEFT)
        self.assertEqual((edit.text(), edit.selectedText()), (r"Fe \b{L} edge", "L"))
        pick_color(dialog, "#1976d2")
        self.assertEqual((edit.text(), edit.selectedText()), (r"Fe \#1976d2,b{L} edge", "L"))
        type_into(dialog.edit_size, "18")
        self.assertEqual((edit.text(), edit.selectedText()), (r"Fe \#1976d2,b,18{L} edge", "L"))
        choose_font(dialog, "Arial")
        QTest.mouseClick(dialog.btn_ways["bold"], LEFT)
        self.assertEqual((edit.text(), edit.selectedText()), (r"Fe \#1976d2,18,Arial{L} edge", "L"))
        self.assertEqual(looks(dialog), {"font": "Arial", "size": "18", "color": "#1976d2"})
        self.assertEqual((look.title, title_of(look), look.title_style), (edit.text(), "Fe L edge", {}))
        # All of it selected is the whole text.
        edit.selectAll()
        QTest.mouseClick(dialog.btn_ways["italic"], LEFT)
        self.assertEqual((look.title, look.title_style), (edit.text(), {"italic": True}))


class StyleTests(TextCase):
    def drawn(self, look, text: str) -> dict:
        """The style as Qt has it."""
        if text.endswith(" numbers"):
            axis = look.axes[text.split()[0]]
            font, color = axis.style["tickFont"] or QApplication.font(), axis.textPen().color()
        else:
            if text == "title":
                item = look.plot.titleLabel.item
            elif text.startswith("name "):
                item = next(label.item for (_c, key, _u), (_s, label) in zip(look.rows_in_order(), look.legend.items) if key == text[5:])
            else:
                item = look.axes[text.split()[0]].label
            block = item.document().begin()
            shown = next(part.fragment().charFormat() for part in iter_block(block) if part.fragment().text().strip())
            font, color = shown.font(), shown.foreground().color()
        ways = {"bold": font.bold(), "italic": font.italic(), "underline": font.underline(), "strikethrough": font.strikeOut()}
        return {
            "font": font.families()[0] if font.families() else font.family(), "size": QFontInfo(font).pointSizeF(), "color": color.name(),
            **{way: True for way, on in ways.items() if on},
        }

    def assert_drawn(self, look, text: str, style: dict) -> None:
        drawn = self.drawn(look, text)
        size = drawn.pop("size")
        self.assertEqual(drawn, {key: value for key, value in style.items() if key != "size"})
        self.assertAlmostEqual(size, style["size"], delta=0.6)

    def test_each_control_for_one_text(self) -> None:
        for window in (self.saved(), self.z(), self.line()):
            look = window.graph_look
            look.open_text_dialog("title")
            dialog = look.text_dialog
            there = [text for text in look.texts() if text != "legend" and is_there(look, text)]
            for text in there:
                with self.subTest(type(window).__name__, text=text):
                    choose_text(dialog, text)
                    others = {other: self.drawn(look, other) for other in there if other != text}
                    before, usual = self.drawn(look, text), looks(dialog)
                    self.assertTrue(is_gray(dialog.cmb_font) and is_gray(dialog.edit_size))
                    self.assertEqual((usual["font"], usual["color"]), ("Automatic", "Automatic"))
                    self.assertAlmostEqual(float(usual["size"]), before["size"], delta=0.6)
                    choose_all_of(dialog, ALL_STYLES)
                    self.assert_drawn(look, text, ALL_STYLES)
                    self.assertEqual(look.style_of(text), ALL_STYLES)
                    self.assertEqual(looks(dialog), {**ALL_STYLES, "size": "17"})
                    self.assertFalse(is_gray(dialog.cmb_font) or is_gray(dialog.edit_size))
                    self.assertEqual({other: self.drawn(look, other) for other in others}, others)
                    # One after the other taken back.
                    choose_font(dialog, "")
                    type_into(dialog.edit_size, "")
                    for button in dialog.btn_ways.values():
                        QTest.mouseClick(button, LEFT)
                    self.assertEqual(look.style_of(text), {"color": "#2e7d32"})
                    QTest.mouseClick(dialog.btn_automatic, LEFT)
                    self.assertEqual((self.drawn(look, text), look.style_of(text)), (before, {}))

    def test_all_texts_at_once(self) -> None:
        window = self.saved()
        look = window.graph_look
        begun, before = look.state(), {text: self.drawn(look, text) for text in look.texts() if text != "legend"}
        look.put_words("title", r"\red{Fe} edge")
        look.open_text_dialog("all")
        dialog = look.text_dialog
        self.assertEqual(looks(dialog)["font"], "Automatic")
        choose_all_of(dialog, ALL_STYLES)
        for text in before:
            self.assert_drawn(look, text, {**ALL_STYLES, "color": "#ff0000"} if text == "title" else ALL_STYLES)
        self.assertEqual(looks(dialog), {**ALL_STYLES, "size": "17"})
        # One for itself: All says what they have in common.
        choose_text(dialog, "left numbers")
        QTest.mouseClick(dialog.btn_ways["bold"], LEFT)
        type_into(dialog.edit_size, "12")
        choose_font(dialog, "Arial")
        pick_color(dialog, "#0000ff")
        choose_text(dialog, "all")
        self.assertEqual(looks(dialog), {"font": "", "size": "", "color": "", "italic": True, "underline": True, "strikethrough": True})
        self.assertEqual(dialog.hint.text(), "An empty box: the texts differ.")
        QTest.mouseClick(dialog.btn_automatic, LEFT)
        self.assertEqual(look.title, r"\red{Fe} edge")
        look.put_words("title", None)
        self.assertEqual(look.state(), begun)
        self.assertEqual({text: self.drawn(look, text) for text in before}, before)

    def test_names_of_the_legend(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog("name co")
        dialog = look.text_dialog
        QTest.mouseClick(dialog.btn_ways["bold"], LEFT)
        choose_text(dialog, "legend")
        self.assertEqual(looks(dialog).get("bold"), None)
        type_into(dialog.edit_size, "20")
        self.assertEqual(look.name_styles, {"co": {"bold": True, "size": 20.0}})
        self.assertEqual(look.legend_style, {"size": 20.0})
        self.assert_drawn(look, "name main", {**self.drawn(look, "name main"), "size": 20.0})
        # A curve that comes later has the style of all names.
        window = self.windows[-1]
        window.add_dropped_profile("ni", "Ni_plus", ENERGY, 0.5 * CO, unit="eV")
        self.assertEqual(look.style_of("name ni"), {"size": 20.0})
        # And this one of its own, as athina has it.
        choose_text(dialog, "name ni")
        QTest.mouseClick(dialog.btn_automatic, LEFT)
        self.assertLess(self.drawn(look, "name ni")["size"], 15.0)
        choose_text(dialog, "legend")
        QTest.mouseClick(dialog.btn_automatic, LEFT)
        self.assertEqual((look.legend_style, look.name_styles), ({}, {}))

    def test_wrong_sizes_change_nothing(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog("title")
        usual = look.text_dialog.edit_size.text()
        for size in ("3", "73", "x", "1e9", "-5", "nan"):
            type_into(look.text_dialog.edit_size, size)
            self.assertNotIn(look.title_style.get("size"), (3.0, 73.0))
            QTest.keyClick(look.text_dialog.edit_size, Qt.Key.Key_Tab)  # the one that is, again
            self.assertEqual(look.text_dialog.edit_size.text(), f"{look.title_style['size']:g}" if look.title_style else usual)

    def test_a_cancelled_color_changes_nothing(self) -> None:
        look = self.saved().graph_look
        look.open_text_dialog("title")
        pick_color(look.text_dialog, "")
        self.assertEqual(look.title_style, {})

    def test_large_texts_have_their_room(self) -> None:
        for window in (self.saved(), self.line()):
            look = window.graph_look
            plot, view = look.plot, look.plot.vb
            look.open_text_dialog("all")
            type_into(look.text_dialog.edit_size, "30")
            settle(80)
            whole = plot.getViewWidget().sceneRect()
            title, seen = plot.titleLabel, view.sceneBoundingRect()
            with self.subTest(type(window).__name__):
                self.assertLessEqual(title.item.sceneBoundingRect().bottom(), seen.top() + 12)  # (its letters end above its box)
                for name in look.axis_names():
                    axis = look.axes[name]
                    label = axis.label.sceneBoundingRect()
                    self.assertTrue(whole.adjusted(-5, -5, 5, 5).contains(label), name)
                    self.assertFalse(label.adjusted(6, 6, -6, -6).intersects(seen), name)
                    self.assertTrue(drawn_numbers(axis), name)
                if look.has_legend():
                    rows = [label.sceneBoundingRect() for _sample, label in look.legend.items]
                    self.assertTrue(all(one.bottom() <= after.top() + 1 for one, after in zip(rows, rows[1:])))
                    self.assertTrue(all(look.legend.sceneBoundingRect().adjusted(-1, -1, 1, 1).contains(row) for row in rows))

    def test_large_names_are_dragged_and_typed_over(self) -> None:
        look = self.saved().graph_look
        look.put_styles({"legend": {"size": 26.0}, "name co": {"size": 32.0, "font": "Courier New"}})
        settle(40)
        before = names(look)
        drag_to(look, 1, 0)
        self.assertEqual(names(look), before[::-1])
        self.assertEqual(look.style_of("name co"), {"size": 32.0, "font": "Courier New"})
        double_click(look, place_of(look, "name co"))
        type_over(look, r"\u{Co}")
        self.assertEqual(names(look), ["Co", before[0]])

    def test_chosen_colors_stay_in_light_and_dark(self) -> None:
        self.addCleanup(theme.apply_appearance, theme.current_appearance(), app=self.app)
        seen = {}
        for appearance in ("light", "dark"):
            theme.apply_appearance(appearance, app=self.app)
            look = self.saved().graph_look
            look.put_styles({"left title": {"color": "#aa00aa"}, "left numbers": {"color": "#aa00aa"}, "title": {"color": "#00aaaa"},
                             "name co": {"color": "#aa5500"}})
            seen[appearance] = {text: self.drawn(look, text)["color"] for text in look.texts() if text != "legend"}
        for text, color in (
            ("left title", "#aa00aa"), ("left numbers", "#aa00aa"), ("title", "#00aaaa"), ("name co", "#aa5500"),
        ):
            self.assertEqual((seen["light"][text], seen["dark"][text]), (color, color))
        for text in ("bottom title", "bottom numbers", "name main"):
            self.assertNotEqual(seen["light"][text], seen["dark"][text])


def iter_block(block):
    part = block.begin()
    while not part.atEnd():
        yield part
        part += 1


class KeptTests(TextCase):
    STYLES = {
        "title": {"size": 20.0, "bold": True}, "bottom title": {"color": "#aa0000"}, "bottom numbers": {"size": 14.0},
        "left title": {"font": "Courier New"}, "left numbers": {"italic": True}, "legend": {"size": 15.0},
        "name co": {"size": 15.0, "underline": True},
    }

    def test_state_and_restore(self) -> None:
        look = self.saved().graph_look
        begun = look.state()
        look.put_styles(self.STYLES)
        look.put_words("name co", r"\b{Co}")
        kept = json.loads(json.dumps(look.state()))
        self.assertEqual(kept["typed"]["bottom"]["title_style"], {"color": "#aa0000"})
        self.assertEqual(kept["name_styles"], {"co": self.STYLES["name co"]})
        again = self.saved().graph_look
        again.restore(kept)
        self.assertEqual(again.state(), look.state())
        self.assertEqual({text: again.style_of(text) for text in self.STYLES}, self.STYLES)
        again.restore(begun)
        self.assertEqual(again.state(), begun)

    def test_a_size_of_an_older_athina(self) -> None:
        """One "size" of the title and the numbers of an axis."""
        look = self.saved().graph_look
        of = look.shows("bottom")
        look.restore({"legend_shown": True, "typed": {"bottom": {"size": 16.0, "decimals": 1, "of": of}, "left": {"size": "x", "of": look.shows("left")}}})
        size = {"size": 16.0}
        self.assertEqual(look.axes["bottom"].own, {"decimals": 1, "title_style": size, "numbers_style": size})
        self.assertEqual(look.axes["left"].own, {})
        self.assertEqual(look.axes["bottom"].style["tickFont"].pointSizeF(), 16.0)
        self.assertIn("font-size:16pt", look.axes["bottom"].label.toHtml())
        # The default of new graphs, too.
        app_settings().setValue(DEFAULTS_KEY, json.dumps({"saved": {"typed": {"left": {"size": 15, "ticks": "outside"}}}}))
        new = self.saved().graph_look
        self.assertEqual(new.axes["left"].own, {"ticks": "outside", "title_style": {"size": 15.0}, "numbers_style": {"size": 15.0}})

    def test_save_default(self) -> None:
        look = self.saved().graph_look
        look.put_styles(self.STYLES)
        look.put_words("title", "mine")
        look.put_words("left title", "mine too")
        look.open_text_dialog("all")
        QTest.mouseClick(look.text_dialog.btn_default, LEFT)
        new = self.saved().graph_look
        self.assertEqual({text: new.style_of(text) for text in self.STYLES}, {**self.STYLES, "name co": {"size": 15.0}})
        self.assertEqual((new.title, new.typed("left").get("title"), names(new)), (None, None, ["w1 · Fe_plus", "w2 · Co_plus"]))
        self.assertEqual(self.line().graph_look.style_of("title"), {})  # another kind
        new.open_text_dialog("all")
        QTest.mouseClick(new.text_dialog.btn_automatic, LEFT)
        QTest.mouseClick(new.text_dialog.btn_default, LEFT)
        self.assertEqual({text: style for text in self.STYLES if (style := self.saved().graph_look.style_of(text))}, {})

    def test_damaged_styles(self) -> None:
        look = self.saved().graph_look
        begun = look.state()
        for wrong in (3, "x", [1], {"size": 1e9, "color": 4}, {"bold": "yes"}):
            look.restore({**begun, "title_style": wrong, "legend_style": wrong, "name_styles": {"co": wrong}, "typed": {
                "left": {"title_style": wrong, "numbers_style": wrong, "of": look.shows("left")}
            }})
            self.assertEqual(look.state(), begun)
        look.restore({**begun, "name_styles": [3]})
        self.assertEqual(look.state(), begun)

    def test_a_copied_graph_has_the_styles(self) -> None:
        look = self.saved().graph_look

        def colors() -> set[str]:
            picture = render_view(look.plot.getViewWidget()).convertToFormat(QImage.Format.Format_RGB32)
            pixels = np.frombuffer(picture.constBits().asarray(picture.sizeInBytes()), np.uint8).reshape(-1, 4)
            found, counts = np.unique(pixels[:, 2::-1], axis=0, return_counts=True)
            return {"#%02x%02x%02x" % tuple(color) for color, count in zip(found, counts) if count > 20}

        styles = {"title": "#00aaaa", "bottom title": "#aa00aa", "left numbers": "#11aa11", "name co": "#aa5500"}
        self.assertFalse(colors() & set(styles.values()))
        look.put_styles({text: {"color": color, "bold": True, "size": 20.0} for text, color in styles.items()})
        settle(40)
        self.assertLessEqual(set(styles.values()), colors())


class ImageTests(ImageAxesCase):
    def setUp(self) -> None:
        super().setUp()
        if "courier new" not in font_families():
            self.skipTest("this font is not here")

    def test_the_texts_of_an_image(self) -> None:
        window = self.image()
        look, before = window.viewer.look, window.viewer.grab().toImage()
        for text in ("top title", "top numbers", "left title", "left numbers"):
            dialog = right_click_text(look, place_of(look, text))
            self.assertEqual(dialog.text, text)
            choose_all_of(dialog, ALL_STYLES)
            self.assertEqual(look.style_of(text), ALL_STYLES)
            self.assertEqual(looks(dialog), {**ALL_STYLES, "size": "17"})
        self.assertEqual([dialog.cmb_text.itemText(n) for n in range(dialog.cmb_text.count())], [
            "All", "Top axis, title", "Top axis, numbers", "Left axis, title", "Left axis, numbers",
        ])
        self.assertNotEqual(differs(window.viewer, before), "")
        kept = json.loads(json.dumps(look.state()))
        other = self.image().viewer.look
        other.restore(kept)
        self.assertEqual(other.state(), look.state())
        choose_text(dialog, "all")
        QTest.mouseClick(dialog.btn_default, LEFT)
        self.assertEqual(self.image().viewer.look.style_of("top title"), ALL_STYLES)
        QTest.mouseClick(dialog.btn_automatic, LEFT)
        self.assertEqual(look.state(), {})


if __name__ == "__main__":
    unittest.main()
