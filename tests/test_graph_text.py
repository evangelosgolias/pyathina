"""The codes in a typed text, and the style of a text."""

from __future__ import annotations

import os
import random
import re
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter
from PyQt6.QtWidgets import QApplication

from pyathina.graph_text import (
    SIGNS,
    STYLE,
    code_around,
    font_families,
    paint_runs,
    runs,
    runs_width,
    styled_font,
    styled_html,
    taken_style,
    typed_html,
    typed_plain,
    with_code,
)

BOLD, ITALIC, UNDERLINE, STRIKE = ({key: True} for key in STYLE[3:])
RED, BLUE = {"color": "#ff0000"}, {"color": "#1976d2"}
SIGN = re.compile(r"\\(" + "|".join(sorted(SIGNS, key=len, reverse=True)) + ")")


def without_codes(text: str) -> list[tuple[str, int]]:
    """A typed text as athina 1.82.0 read it, which had no codes for a style."""
    pieces, start = [], 0
    text = SIGN.sub(lambda sign: SIGNS[sign[1]], text)
    for small in re.finditer(r"([_^])\{([^{}]*)\}", text):
        raised = small[1] == "^"
        piece = re.sub(r"(?<![^\W\d_])-", "−", small[2]) if raised else small[2]
        pieces += [(text[start : small.start()], 0), (piece, 1 if raised else -1)]
        start = small.end()
    return [piece for piece in [*pieces, (text[start:], 0)] if piece[0]]


class TextCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        # (Any font but the usual one: which there are is a matter of the computer.)
        cls.family = next(family for name, family in font_families().items() if re.fullmatch("[a-z]{3,}( [a-z]+)?", name) and not (
            QColor.isValidColorName(name) or name in SIGNS
        ))


class CodeTests(TextCase):
    def test_each_code(self) -> None:
        for text, found in {
            r"\b{a}": (("a", 0, BOLD),), r"\i{a}": (("a", 0, ITALIC),), r"\u{a}": (("a", 0, UNDERLINE),),
            r"\s{a}": (("a", 0, STRIKE),), r"\red{a}": (("a", 0, RED),), r"\#1976d2{a}": (("a", 0, BLUE),),
            r"\16{a}": (("a", 0, {"size": 16.0}),), r"\7.5{a}": (("a", 0, {"size": 7.5}),),
            r"x \DarkGreen{a} y": (("x ", 0, {}), ("a", 0, {"color": "#006400"}), (" y", 0, {})),
            r"\red,b,16{a}": (("a", 0, {**RED, **BOLD, "size": 16.0}),),
            r"\16 , i,#1976D2{a}": (("a", 0, {**BLUE, **ITALIC, "size": 16.0}),),
        }.items():
            self.assertEqual(runs(text), found, text)

    def test_fonts(self) -> None:
        for name in (self.family, self.family.upper(), self.family.lower()):
            self.assertEqual(runs(rf"a \{name}{{b c}}"), (("a ", 0, {}), ("b c", 0, {"font": self.family})))
            self.assertEqual(runs(rf"\b,{name}, 12{{b}}"), (("b", 0, {**BOLD, "font": self.family, "size": 12.0}),))

    def test_they_nest(self) -> None:
        self.assertEqual(runs(r"\b{Fe L_{3}} edge"), (("Fe L", 0, BOLD), ("3", -1, BOLD), (" edge", 0, {})))
        self.assertEqual(
            runs(r"\red{a \b{b \#1976d2{c}} d}"),
            (("a ", 0, RED), ("b ", 0, {**RED, **BOLD}), ("c", 0, {**BLUE, **BOLD}), (" d", 0, RED)),
        )
        self.assertEqual(runs(r"10^{-\b{9}}"), (("10", 0, {}), ("−", 1, {}), ("9", 1, BOLD)))
        self.assertEqual(runs(r"\i{\mu_{\red{B}}}"), (("µ", 0, ITALIC), ("B", -1, {**ITALIC, **RED})))

    def test_what_is_none_stays_as_typed(self) -> None:
        for text in (
            r"\b{a", r"\b", r"\b a", r"\x{a}", r"\notafont{a}", r"\b,x{a}", r"\b,{a}", r"\,{a}", r"\3{a}", r"\73{a}", r"\1e1{a}",
            r"\{a}", r"{b}", r"\ {a}", r"\#12{a}", r"b{a}", r"\b}a{", r"\transparent{a}", r"\#80ff0000{a}", r"a \B{b}",
        ):
            self.assertEqual(runs(text), ((text, 0, {}),))
        self.assertEqual(runs(r"\x{a \b{b}}"), ((r"\x{a ", 0, {}), ("b", 0, BOLD), ("}", 0, {})))
        self.assertEqual(runs(r"\b{a} \b{"), (("a", 0, BOLD), (r" \b{", 0, {})))

    def test_a_sign_before_a_brace_is_a_sign(self) -> None:
        for name, sign in SIGNS.items():
            self.assertEqual(runs(rf"\{name}{{B}}"), ((f"{sign}{{B}}", 0, {}),), name)
        self.assertEqual(runs(r"\mu_{B}"), (("µ", 0, {}), ("B", -1, {})))

    def test_texts_without_codes_are_as_before(self) -> None:
        dice = random.Random(5)
        parts = [
            *(f"\\{name}" for name in SIGNS), *"_^{}-\\ <&9,", "_{", "^{", "}", "}", "Fe", "x", "2,3", "µ", "é", "e-9", r"\Q", "#", "B",
        ]
        for _ in range(20000):
            text = "".join(dice.choices(parts, k=dice.randint(1, 9)))
            # (A letter or number behind a backslash and before a brace may be a code.)
            if any(name not in SIGNS for name in re.findall(r"\\([^\\{}]+)\{", text)):
                continue
            self.assertEqual([piece[:2] for piece in runs(text)], without_codes(text), text)
            self.assertEqual(typed_plain(text), "".join(piece for piece, _level in without_codes(text)))

    def test_long_and_deep_texts(self) -> None:
        self.assertEqual(typed_plain(r"\b{" * 200 + "a" + "}" * 200), "a")
        text = r"\b{a}_{2} " * 300
        self.assertEqual(typed_plain(text), "a2 " * 300)

    def test_plain_words_and_html(self) -> None:
        text = r"\b{<Fe> L_{3}}, \red,u,s,16{a&b}"
        self.assertEqual(typed_plain(text), "<Fe> L3, a&b")
        self.assertEqual(
            typed_html(text),
            "<span style='font-weight: bold'>&lt;Fe&gt; L</span><sub><span style='font-weight: bold'>3</span></sub>, "
            "<span style='font-size: 16pt; color: #ff0000; text-decoration: underline line-through'>a&amp;b</span>",
        )
        self.assertEqual(styled_html("x", {}), "x")


    def test_the_first_word_of_a_font(self) -> None:
        fonts = {"times new roman": "Times New Roman", "times new roman ps": "Times New Roman PS", "arial": "Arial",
                 "arial black": "Arial Black", "red hat": "Red Hat"}
        with patch("pyathina.graph_text.font_families", return_value=fonts):
            for word, style in (
                ("Times", {"font": "Times New Roman"}), ("times new", {"font": "Times New Roman"}), ("Arial", {"font": "Arial"}),
                ("red", {"color": "#ff0000"}), ("Time", None), ("New", None),
            ):
                typed = f"\\{word}{{C+}}"
                with self.subTest(typed):
                    self.assertEqual(runs(typed), ((typed, 0, {}),) if style is None else (("C+", 0, style),))


class EditTests(TextCase):
    def test_codes_around_letters(self) -> None:
        text, start, stop = with_code("Fe L3 edge", 0, 5, "bold", True)
        self.assertEqual((text, text[start:stop]), (r"\b{Fe L3} edge", "Fe L3"))
        for key, value, code in (
            ("color", "#1976d2", r"\#1976d2,b{"), ("size", 16.0, r"\#1976d2,b,16{"), ("italic", True, r"\#1976d2,b,i,16{"),
            ("color", "#ff0000", r"\#ff0000,b,i,16{"), ("font", self.family, rf"\#ff0000,b,i,16,{self.family}{{"),
            ("bold", None, rf"\#ff0000,i,16,{self.family}{{"), ("size", None, rf"\#ff0000,i,{self.family}{{"),
            ("color", None, rf"\i,{self.family}{{"), ("font", None, r"\i{"), ("strikethrough", None, r"\i{"), ("italic", None, ""),
        ):
            text, start, stop = with_code(text, start, stop, key, value)
            self.assertEqual((text, text[start:stop]), (f"{code}Fe L3{'}' if code else ''} edge", "Fe L3"))
        self.assertIsNone(code_around(text, start, stop))

    def test_what_is_chosen_is_read_again(self) -> None:
        style = {"color": "#1976d2", **BOLD, **UNDERLINE, "size": 11.5, "font": self.family}
        text, start, stop = "a bc d", 2, 4
        for key, value in style.items():
            text, start, stop = with_code(text, start, stop, key, value)
        self.assertEqual(runs(text), (("a ", 0, {}), ("bc", 0, style), (" d", 0, {})))
        self.assertEqual(code_around(text, start, stop)[1], style)


class StyleTests(TextCase):
    def test_what_a_file_may_hold(self) -> None:
        whole = {"font": "A font of another computer", "size": 12.0, "color": "#00ff00", "bold": True, "italic": True}
        self.assertEqual(taken_style({**whole, "size": 12, "color": "lime", "underline": 1, "strikethrough": False, "more": 3}), whole)
        for value in (
            None, 3, "b", [], {"size": "x"}, {"size": True}, {"size": 3.9}, {"size": 73}, {"size": float("nan")}, {"size": 10**400},
            {"color": "no"}, {"color": 3}, {"color": "#80ff0000"}, {"font": " "}, {"font": 3}, {"bold": "yes"},
        ):
            self.assertEqual(taken_style(value), {}, value)

    def test_a_font_in_a_style(self) -> None:
        usual = QFont()
        usual.setPointSizeF(10.0)
        self.assertIs(styled_font(usual, {"color": "#ff0000"}), usual)
        font = styled_font(usual, {"size": 20.0, "font": self.family, **BOLD, **ITALIC, **UNDERLINE, **STRIKE})
        self.assertEqual((font.family(), font.pointSizeF()), (self.family, 20.0))
        self.assertTrue(font.bold() and font.italic() and font.underline() and font.strikeOut())
        self.assertFalse(usual.bold())

    def test_painted_letters(self) -> None:
        font = QFont(self.app.font())
        font.setPixelSize(40)

        def painted(text: str) -> np.ndarray:
            picture = QImage(600, 120, QImage.Format.Format_RGB32)
            picture.fill(QColor("white"))
            painter = QPainter(picture)
            painter.setFont(font)
            paint_runs(painter, 10.0, 70.0, runs(text), font, 0.7)
            painter.end()
            return np.frombuffer(picture.constBits().asarray(picture.sizeInBytes()), np.uint8).reshape(120, 600, 4).copy()

        def ink(pixels) -> np.ndarray:
            return np.argwhere((pixels[:, :, :3] < 128).any(axis=2))

        plain = ink(painted("HHH"))
        self.assertGreater(len(ink(painted(r"\b{HHH}"))), 1.2 * len(plain))
        self.assertGreater(ink(painted(r"\u{HHH}"))[:, 0].max(), plain[:, 0].max() + 2)
        self.assertLess(ink(painted(r"\48{HHH}"))[:, 0].min(), plain[:, 0].min() - 5)
        red = painted(r"H\red{H}H")
        tinted = np.argwhere((red[:, :, 2] > 200) & (red[:, :, 1] < 60))
        wide = QFontMetricsF(font).horizontalAdvance("H")
        self.assertGreater(tinted[:, 1].min(), 9 + wide)
        self.assertLess(tinted[:, 1].max(), 11 + 2 * wide)
        np.testing.assert_array_equal(ink(red), plain)  # its place is the same
        # What follows begins where the larger letters end.
        self.assertGreater(runs_width(runs(r"\48{H}H"), font, 0.7), 1.2 * runs_width(runs("HH"), font, 0.7))


if __name__ == "__main__":
    unittest.main()
