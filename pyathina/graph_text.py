"""Subscripts, superscripts and special characters in what is typed for a
title, a name in a legend or a drawn text, and how small letters are painted.

``_{...}`` is a subscript, ``^{...}`` a superscript, and a Greek letter or a
sign is written by its LaTeX name (:data:`SIGNS`). Anything else is drawn as
typed: Fe_plus, x^2, <b>, a lone backslash, a brace that is not closed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QFontMetricsF

from pyathina.plain_text import html_text

SIGNS = {
    **dict(zip(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega".split(),
        "αβγδεζηθικλµνξπρστυφχψω", strict=True,
    )),
    **dict(zip("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split(), "ΓΔΘΛΞΠΣΥΦΨΩ", strict=True)),
    "AA": "Å", "deg": "°", "pm": "±", "times": "×", "cdot": "·", "minus": "−",
}
TYPE_LIKE = "_{…} subscript, ^{…} superscript, \\mu, \\Delta, \\AA, \\deg: µ, Δ, Å, °"  # for a tooltip
# (The longest name that fits: \mum is µm, and \epsilon has no \eta in it.)
_SIGN = re.compile(r"\\(" + "|".join(sorted(SIGNS, key=len, reverse=True)) + ")")
_MINUS = re.compile(r"(?<![^\W\d_])-")  # not the hyphen of n-type
_SMALL = re.compile(r"([_^])\{([^{}]*)\}")
RAISE, LOWER = 0.45, 0.25  # of the height of a capital: how far a small letter stands above or below the line


def runs(text: str) -> tuple[tuple[str, int], ...]:
    """A typed text in pieces on the line (0), raised (1) or lowered (-1)."""
    pieces, start = [], 0
    text = _SIGN.sub(lambda sign: SIGNS[sign[1]], str(text))
    for small in _SMALL.finditer(text):
        raised = small[1] == "^"
        piece = _MINUS.sub("−", small[2]) if raised else small[2]
        pieces += [(text[start : small.start()], 0), (piece, 1 if raised else -1)]
        start = small.end()
    return tuple((piece, level) for piece, level in [*pieces, (text[start:], 0)] if piece)


def typed_plain(text: str) -> str:
    """A typed text for where small letters cannot be drawn."""
    return "".join(piece for piece, _level in runs(text))


def typed_html(text: str) -> str:
    """A typed text for where pyqtgraph writes HTML."""
    tags = {0: "{}", 1: "<sup>{}</sup>", -1: "<sub>{}</sub>"}
    return "".join(tags[level].format(html_text(piece)) for piece, level in runs(text))


def runs_width(pieces: Iterable[tuple[str, int]], metrics: QFontMetricsF, small: float) -> float:
    """How wide a line of pieces is; ``small``: the size of a small letter, of
    the text."""
    return sum(metrics.horizontalAdvance(piece) * (small if level else 1.0) for piece, level in pieces)


def paint_runs(painter, x: float, y: float, pieces: Iterable[tuple[str, int]], metrics: QFontMetricsF, small: float) -> None:
    """Paint the pieces in the painter's font, from ``x`` on the base line ``y``."""
    high = metrics.capHeight()
    for piece, level in pieces:
        if level:
            painter.save()
            painter.translate(QPointF(x, y - RAISE * high if level > 0 else y + LOWER * high))
            painter.scale(small, small)
            painter.drawText(QPointF(0.0, 0.0), piece)
            painter.restore()
        else:
            painter.drawText(QPointF(x, y), piece)
        x += metrics.horizontalAdvance(piece) * (small if level else 1.0)
