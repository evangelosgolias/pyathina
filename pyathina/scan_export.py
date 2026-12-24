"""What File > Scan List… exports: the rows of the list as a table (CSV), and as
a summary of the beamtime on pages of A4 (PDF), with a small picture of each scan.
"""

from __future__ import annotations

import codecs
import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from io import StringIO

import numpy as np
from PyQt6.QtCore import QBuffer, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QTextLayout, QTextOption

from pyathina.figure_files import with_whole_words
from pyathina.figure_panels import font_family
from pyathina.notebook_page import MARGIN_MM, PDF_DPI, a4_writer, foot
from pyathina.scan_window import MIDDLE, NotShown, Row, read_small, star
from pyathina.scans import YES, for_excel, path_text, size_text, started_of, started_text
from pyathina.theme import LIGHT

TITLES = ("ScanID", "Started", "Path", "Files", "Size (bytes)", "State", "Notes", "Marked")


def table_of(rows: Sequence[Row], delimiter: str = ",") -> bytes:
    """The rows as a CSV file for Excel: UTF-8 with the mark by which Excel knows
    it. What it would take for a number, a date or a formula is text."""
    out = StringIO(newline="")
    writer = csv.writer(out, delimiter=delimiter)
    writer.writerow(TITLES)
    for row in rows:
        scan = row.scan
        which = f"\t{scan.scan_id}" if scan.is_text else for_excel(scan.scan_id)
        writer.writerow((
            which, started_of(scan), for_excel(path_text(scan)), len(scan.files), scan.size, row.state,
            for_excel(row.note), YES if row.marked else "",
        ))
    return codecs.BOM_UTF8 + out.getvalue().encode("utf-8", errors="replace")


# ------------------------------------------------------------ the pictures
def pictures_of(
    rows: Sequence[Row], profile: dict | None, progress: Callable[[int, int], None]
) -> list[np.ndarray | str]:
    """The middle image of each scan as the preview shows it, or why there is
    none. (For a thread. An image that is online only is not downloaded.)"""
    found: list[np.ndarray | str] = []
    for number, row in enumerate(rows):
        progress(number, len(rows))
        paths = row.scan.paths
        try:
            small = read_small(paths[len(paths) // 2], profile, MIDDLE if len(paths) == 1 else 1)
            found.append(small.images[0])
        except NotShown as why:
            found.append(str(why))
        except FileNotFoundError:
            found.append("the file is not there now")
        except Exception as error:  # whatever is in the file: the summary is made without it
            found.append(f"cannot be read: {getattr(error, 'strerror', None) or error or type(error).__name__}")
    progress(len(rows), len(rows))
    return found


# ------------------------------------------------------------- the summary
PICTURE_MM, GAP_MM, BETWEEN_MM = 30.0, 5.0, 5.0
PICTURE_DOTS = 320  # sharp enough at that size, and 300 of them are no large file
MARKED_PAPER = "#FFF7DE"


def about(rows: Sequence[Row], of: int) -> str:
    """The days and how many scans: ``13 Dec 2026 to 14 Dec 2026 · 6 scans``."""
    begun = [row.scan.started for row in rows]
    days = [started_text(when, 0).rpartition(" ")[0] for when in (min(begun), max(begun))]
    scans = sum(row.scan.is_scan for row in rows)
    said = [" to ".join(dict.fromkeys(days)), f"{scans} scan{'' if scans == 1 else 's'}"]
    if images := len(rows) - scans:
        said[1] += f" and {images} single image{'' if images == 1 else 's'}"
    if len(rows) < of:
        said[1] += f" (of {of} rows in the list)"
    if marked := sum(row.marked for row in rows):
        said.append(f"{marked} marked")
    return "  ·  ".join(said)


@dataclass
class _Line:
    layout: QTextLayout
    number: int
    height: float


class _Page:
    """Where the next line goes. In dots of the file."""

    def __init__(self, writer, painter: QPainter, title: str) -> None:
        self.writer, self.painter, self.title = writer, painter, title
        self.dots = PDF_DPI / 25.4  # for a millimetre
        self.left, self.top = MARGIN_MM * self.dots, MARGIN_MM * self.dots
        self.width = (210.0 - 2 * MARGIN_MM) * self.dots
        self.bottom = (297.0 - MARGIN_MM) * self.dots
        self.y, self.number = self.top, 1
        self.font = QFont(font_family())
        self.font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        self.end_page = lambda number: foot(painter, self.font, title, f"{number}", self.dots)

    def turn(self) -> None:
        self.end_page(self.number)
        self.writer.newPage()
        self.y, self.number = self.top, self.number + 1

    def styled(self, points: float, bold: bool = False) -> QFont:
        font = QFont(self.font)
        font.setPointSizeF(points)
        font.setBold(bold)
        return font

    def lines(self, text: str, points: float, width: float, *, bold: bool = False) -> list[_Line]:
        """A text in lines of this width, a word that is longer broken."""
        found = []
        for part in text.split("\n"):
            layout = QTextLayout(part or " ", self.styled(points, bold), self.painter.device())
            option = QTextOption()
            option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            layout.setTextOption(option)
            layout.beginLayout()
            while (line := layout.createLine()).isValid():
                line.setLineWidth(width)
                line.setPosition(QPointF(0.0, 0.0))
            layout.endLayout()
            found += [_Line(layout, at, layout.lineAt(at).height()) for at in range(layout.lineCount())]
        return found

    def draw(self, lines: Sequence[_Line], x: float, color: str) -> None:
        """These from here on, over as many pages as it takes."""
        for line in lines:
            if self.y + line.height > self.bottom:
                self.turn()
            self.painter.setPen(QColor(color))
            line.layout.lineAt(line.number).draw(self.painter, QPointF(x, self.y))
            self._draw_emoji(line, QPointF(x, self.y))
            self.y += line.height

    def _draw_emoji(self, line: _Line, at: QPointF) -> None:
        """As small pictures: Qt leaves out the letters of a coloured font in a
        PDF, without a word."""
        text = line.layout.lineAt(line.number)
        for run in line.layout.glyphRuns(text.textStart(), text.textLength()):
            place = run.boundingRect().toAlignedRect()
            if "emoji" not in run.rawFont().familyName().casefold() or place.isEmpty():
                continue
            image = QImage(place.size(), QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            painter.drawGlyphRun(QPointF(-place.topLeft()), run)
            painter.end()
            self.painter.drawImage(at + QPointF(place.topLeft()), image)


def _draw_picture(page: _Page, image: np.ndarray | str) -> None:
    side, painter = PICTURE_MM * page.dots, page.painter
    place = QRectF(page.left, page.y, side, side)
    if isinstance(image, str):
        painter.setPen(QPen(QColor(LIGHT.muted), 0.2 * page.dots))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(place)
        inside = place.adjusted(*(edge * page.dots for edge in (2, 2, -2, -2)))
        lines = page.lines(image, 7.0, inside.width())
        y = inside.top() + max(0.0, inside.height() - sum(line.height for line in lines)) / 2
        for line in lines:
            if y + line.height > inside.bottom():
                break  # (a long path in it, say: what is wrong comes first)
            text = line.layout.lineAt(line.number)
            text.draw(painter, QPointF(inside.left() + (inside.width() - text.naturalTextWidth()) / 2, y))
            y += line.height
        return
    height, width = image.shape
    whole = QImage(image.data, width, height, width, QImage.Format.Format_Grayscale8)
    if max(width, height) > PICTURE_DOTS:
        whole = whole.scaled(
            PICTURE_DOTS, PICTURE_DOTS, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    scale = side / max(width, height)
    painter.drawImage(QRectF(place.left(), place.top(), width * scale, height * scale), whole)


def _draw_row(page: _Page, row: Row, image: np.ndarray | str) -> None:
    dots, scan, side = page.dots, row.scan, PICTURE_MM * page.dots
    x = page.left + side + GAP_MM * dots
    width = page.left + page.width - x
    star_side = 4.0 * dots if row.marked else 0.0
    title = page.lines(scan.scan_id or scan.name, 11.5, width - star_side * 1.4, bold=True)
    files = len(scan.files)
    facts = [
        started_text(scan.started, 0), f"{files} file{'' if files == 1 else 's'}", size_text(scan.size), row.state,
    ]
    lines = page.lines(path_text(scan) + "\n" + "  ·  ".join(fact for fact in facts if fact), 8.5, width)
    note = page.lines(row.note, 10.0, width) if row.note else []
    gap = 1.2 * dots if note else 0.0
    high = max(side, sum(line.height for line in (*title, *lines, *note)) + gap)
    # Whole on the next page where it does not fit here. One that is longer than
    # a page goes on from page to page.
    fits_on_one = high <= page.bottom - page.top
    if page.y + high > page.bottom and page.y > page.top and (fits_on_one or page.y + side > page.bottom):
        page.turn()
    begun, first = page.y, page.number
    if row.marked and page.y + high <= page.bottom:
        page.painter.fillRect(QRectF(x - 2 * dots, begun, width + 2 * dots, high), QColor(MARKED_PAPER))
    _draw_picture(page, image)
    if row.marked:
        page.painter.save()
        page.painter.setPen(Qt.PenStyle.NoPen)
        page.painter.setBrush(QColor(LIGHT.star))
        page.painter.drawPolygon(star(QRectF(x, begun + (title[0].height - star_side) / 2, star_side, star_side)))
        page.painter.restore()
    page.draw(title, x + star_side * 1.4, LIGHT.text)
    page.draw(lines, x, LIGHT.muted)
    page.y += gap
    page.draw(note, x, LIGHT.text)
    page.y = (max(page.y, begun + side) if page.number == first else page.y) + BETWEEN_MM * dots


def summary_of(title: str, rows: Sequence[Row], pictures: Sequence[np.ndarray | str], of: int) -> bytes:
    """The summary: the name of the folder, the days, and the rows in their order,
    each with its picture (see :func:`pictures_of`) and its note in full. ``of``:
    how many rows the list has, with those that are not shown."""
    buffer = QBuffer()
    writer = a4_writer(buffer, title)
    painter = QPainter(writer)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        page = _Page(writer, painter, f"{title}  ·  made {datetime.now():%Y-%m-%d %H:%M}")
        page.draw(page.lines(title, 18.0, page.width, bold=True), page.left, LIGHT.text)
        page.draw(page.lines(about(rows, of), 10.0, page.width), page.left, LIGHT.muted)
        page.y += 6.0 * page.dots
        for row, picture in zip(rows, pictures):
            _draw_row(page, row, picture)
        page.end_page(page.number)
    finally:
        painter.end()
    return with_whole_words(bytes(buffer.data()))
