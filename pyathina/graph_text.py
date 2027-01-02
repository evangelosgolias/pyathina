"""The codes in what is typed for a title, a name in a legend or a drawn text,
the style of a text, and how both are painted.

``_{...}`` is a subscript, ``^{...}`` a superscript, and a Greek letter or a
sign is written by its LaTeX name (:data:`SIGNS`). A backslash, what one wants
and the letters in braces change these letters: ``\\b{...}`` bold, ``\\i{...}``
italic, ``\\u{...}`` underline, ``\\s{...}`` strikethrough, ``\\red{...}`` or
``\\#1976d2{...}`` a color, ``\\16{...}`` a size in points, ``\\Times{...}`` a
font, ``\\red,b,16{...}`` all of them. Anything else is drawn as typed:
Fe_plus, x^2, <b>, a lone backslash, a font that is not here, a brace that is
not closed.

A style is a dict with what was chosen: "font" (a family), "size" (points),
"color" ("#1976d2") and "bold", "italic", "underline", "strikethrough" (True).
What is not in it is as usual.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Iterator
from functools import lru_cache

from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QFontMetricsF, QGuiApplication, QPen

from pyathina.plain_text import html_text

SIGNS = {
    **dict(zip(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega".split(),
        "αβγδεζηθικλµνξπρστυφχψω", strict=True,
    )),
    **dict(zip("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split(), "ΓΔΘΛΞΠΣΥΦΨΩ", strict=True)),
    "AA": "Å", "deg": "°", "pm": "±", "times": "×", "cdot": "·", "minus": "−",
}
TYPE_LIKE = (  # for a tooltip
    "_{…} subscript, ^{…} superscript, \\mu, \\Delta, \\AA, \\deg: µ, Δ, Å, °\n"
    "\\b{…} bold, \\i{…} italic, \\u{…} underline, \\s{…} strikethrough,\n"
    "\\red{…} color, \\16{…} size, \\Arial{…} font, \\red,b,16{…} together"
)
WAYS = {"b": "bold", "i": "italic", "u": "underline", "s": "strikethrough"}
STYLE = ("font", "size", "color", *WAYS.values())
SMALLEST, LARGEST = 4, 72  # points
# (The longest name that fits: \mum is µm, and \epsilon has no \eta in it.)
_SIGN = re.compile(r"\\(" + "|".join(sorted(SIGNS, key=len, reverse=True)) + ")")
_MINUS = re.compile(r"(?<![^\W\d_])-")  # not the hyphen of n-type
_WISHES = re.compile(r"\\([^\\{}]+)$")  # before a brace
RAISE, LOWER = 0.45, 0.25  # of the height of a capital: how far a small letter stands above or below the line

Piece = tuple[str, int, dict]  # letters, on the line (0), raised (1) or lowered (-1), and their style


@lru_cache(maxsize=1)
def font_families() -> dict[str, str]:
    """The fonts of this computer, by their names in small letters."""
    found: dict[str, str] = {}
    for family in QFontDatabase.families():
        if not QFontDatabase.isPrivateFamily(family):
            # (Linux writes "Arial [Monotype]" where two makers have one.)
            found.setdefault(family.partition(" [")[0].casefold(), family)
    return found


def taken_style(value) -> dict:
    """What of a style is one: it may come from a file."""
    value, found = value if isinstance(value, dict) else {}, {}
    font, size, color = (value.get(key) for key in ("font", "size", "color"))
    if isinstance(font, str) and font.strip():
        found["font"] = font
    if isinstance(size, (int, float)) and not isinstance(size, bool) and SMALLEST <= size <= LARGEST:
        found["size"] = float(size)
    if isinstance(color, str) and QColor.isValidColorName(color) and QColor(color).alpha() == 255:
        found["color"] = QColor(color).name()
    return found | {key: True for key in WAYS.values() if value.get(key) is True}


def _wish(word: str) -> dict:
    """What one word before a brace asks for; empty: nothing that is known."""
    if word in SIGNS:
        return {}
    if word in WAYS:
        return {WAYS[word]: True}
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?", word):
        return taken_style({"size": float(word)})
    return taken_style({"color": word}) or taken_style({"font": _font_called(word)})


def _font_called(word: str) -> str | None:
    """The font of this name, or the one with the shortest name that begins
    with this word: "Times" is Times New Roman where there is no other."""
    fonts, name = font_families(), word.casefold()
    longer = (key for key in fonts if name and key.startswith(f"{name} "))
    return fonts.get(name) or fonts.get(min(longer, key=lambda key: (len(key), key), default=""))


def _code_at(text: str, opened: int) -> tuple[int, dict] | None:
    """Where the code of the brace at ``opened`` begins, and its style."""
    found = _WISHES.search(text, 0, opened)
    wishes = [_wish(word.strip()) for word in found[1].split(",")] if found else []
    if not wishes or not all(wishes):
        return None
    return found.start(), {key: value for wish in wishes for key, value in wish.items()}


def _closing(text: str) -> dict[int, int]:
    """The place of each brace that is closed, and where it is."""
    found, opened = {}, []
    for brace in re.finditer("[{}]", text):
        if brace[0] == "{":
            opened.append(brace.start())
        elif opened:
            found[opened.pop()] = brace.start()
    return found


def _read(text: str, start: int, stop: int, closing: dict[int, int], level: int, style: dict) -> Iterator[Piece]:
    done, opened = start, text.find("{", start, stop)
    while opened >= 0:
        end, code = closing.get(opened), None
        if end is not None and opened > done and text[opened - 1] in "_^":
            # (Within one line, and only with letters that have a style.)
            inside = range(opened + 1, end)
            if not level and "\n" not in text[opened:end] and all(text[at] != "{" or _code_at(text, at) for at in inside):
                code = opened - 1, 1 if text[opened - 1] == "^" else -1, style
        elif end is not None and (found := _code_at(text, opened)):
            code = found[0], level, style | found[1]
        if code is None:
            opened = text.find("{", opened + 1, stop)
            continue
        yield text[done : code[0]], level, style
        yield from _read(text, opened + 1, end, closing, *code[1:])
        done = end + 1
        opened = text.find("{", done, stop)
    yield text[done:stop], level, style


def runs(text: str) -> tuple[Piece, ...]:
    """A typed text in pieces."""
    text, pieces = str(text), []
    for piece, level, style in _read(text, 0, len(text), _closing(text), 0, {}):
        piece = _SIGN.sub(lambda sign: SIGNS[sign[1]], piece)
        if piece:
            pieces.append((_MINUS.sub("−", piece) if level > 0 else piece, level, style))
    return tuple(pieces)


def without(pieces: Iterable[Piece], *keys: str) -> tuple[Piece, ...]:
    """Pieces whose styles say nothing of ``keys``."""
    return tuple((piece, level, {key: style[key] for key in style if key not in keys}) for piece, level, style in pieces)


def code_around(text: str, start: int, stop: int) -> tuple[int, dict] | None:
    """The code whose braces hold just these letters: where it begins, and its
    style."""
    return _code_at(text, start - 1) if start and _closing(text).get(start - 1) == stop else None


def with_code(text: str, start: int, stop: int, key: str, value) -> tuple[str, int, int]:
    """A typed text whose letters from ``start`` to ``stop`` get a part of a
    style (None: no more), and where they are then. The code that is around
    them is changed; there is no second one."""
    begin, style = code_around(text, start, stop) or (start, {})
    end = stop if begin == start else stop + 1
    style = {**{one: style[one] for one in style if one != key}, **({} if value is None else {key: value})}
    words = [
        *([style["color"]] if "color" in style else ()), *(word for word, way in WAYS.items() if way in style),
        *([f"{style['size']:g}"] if "size" in style else ()), *([style["font"]] if "font" in style else ()),
    ]
    code = f"\\{','.join(words)}{{" if words else ""
    at = begin + len(code)
    return f"{text[:begin]}{code}{text[start:stop]}{'}' if code else ''}{text[end:]}", at, at + stop - start


def typed_plain(text: str) -> str:
    """A typed text for where only letters can be written."""
    return "".join(piece for piece, _level, _style in runs(text))


def css(style: dict) -> dict[str, str]:
    """A style for HTML between single quotes."""
    found = {}
    if "font" in style:
        found["font-family"] = f'"{html.escape(style["font"])}"'
    if "size" in style:
        found["font-size"] = f"{style['size']:g}pt"
    if "color" in style:
        found["color"] = style["color"]
    if "bold" in style:
        found["font-weight"] = "bold"
    if "italic" in style:
        found["font-style"] = "italic"
    if lines := " ".join(line for key, line in (("underline", "underline"), ("strikethrough", "line-through")) if key in style):
        found["text-decoration"] = lines
    return found


def styled_html(text: str, style: dict) -> str:
    """HTML in a style."""
    return f"<span style='{'; '.join(f'{key}: {value}' for key, value in css(style).items())}'>{text}</span>" if style else text


def pieces_html(pieces: Iterable[Piece]) -> str:
    """Pieces for where pyqtgraph writes HTML."""
    tags = {0: "{}", 1: "<sup>{}</sup>", -1: "<sub>{}</sub>"}
    return "".join(tags[level].format(styled_html(html_text(piece), style)) for piece, level, style in pieces)


def typed_html(text: str) -> str:
    return pieces_html(runs(text))


def styled_font(font: QFont, style: dict) -> QFont:
    """``font`` with what a style says of it."""
    if not style.keys() - {"color"}:
        return font
    font = QFont(font)
    if "font" in style:
        font.setFamily(style["font"])
    if "size" in style and font.pixelSize() > 0:  # (what is drawn has its size in pixels of the screen)
        font.setPixelSize(round(style["size"] * QGuiApplication.primaryScreen().logicalDotsPerInchY() / 72.0))
    elif "size" in style:
        font.setPointSizeF(style["size"])
    for key, put in (
        ("bold", font.setBold), ("italic", font.setItalic), ("underline", font.setUnderline), ("strikethrough", font.setStrikeOut)
    ):
        if key in style:
            put(True)
    return font


def runs_width(pieces: Iterable[Piece], font: QFont, small: float) -> float:
    """How wide a line of pieces is; ``small``: the size of a small letter, of
    the text."""
    usual = QFontMetricsF(font)
    return sum(
        (QFontMetricsF(styled_font(font, style)) if style else usual).horizontalAdvance(piece) * (small if level else 1.0)
        for piece, level, style in pieces
    )


def paint_runs(painter, x: float, y: float, pieces: Iterable[Piece], font: QFont, small: float) -> None:
    """Paint the pieces from ``x`` on the base line ``y``; the painter has
    ``font`` and the color of what has none of its own."""
    usual = QFontMetricsF(font)
    for piece, level, style in pieces:
        own = styled_font(font, style) if style else font
        metrics = QFontMetricsF(own) if style else usual
        if level or style:
            painter.save()
        if style:
            painter.setFont(own)
            if "color" in style:
                painter.setPen(QPen(QColor(style["color"])))
        if level:
            high = metrics.capHeight()
            painter.translate(QPointF(x, y - RAISE * high if level > 0 else y + LOWER * high))
            painter.scale(small, small)
            painter.drawText(QPointF(0.0, 0.0), piece)
        else:
            painter.drawText(QPointF(x, y), piece)
        if level or style:
            painter.restore()
        x += metrics.horizontalAdvance(piece) * (small if level else 1.0)
