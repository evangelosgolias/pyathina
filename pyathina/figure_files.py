"""A figure page with every panel at its size (:func:`lay_out`), painted for the
screen and written as a file: PDF and SVG with text and lines as such, TIFF and
PNG at a resolution. All of them paint the same :class:`LaidPage`.

The page is as wide as the figure says, to the thousandth of a millimetre in a
PDF or SVG file and to the pixel in the others; its height is a whole number of
points, as PDF pages go.
"""

from __future__ import annotations

import html
import math
import re
import zlib
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from PyQt6.QtCore import QBuffer, QIODevice, QMarginsF, QPointF, QRectF, QSize, QSizeF, Qt
from PyQt6.QtGui import QColor, QFontMetricsF, QImage, QPageSize, QPainter, QPdfWriter, QPen
from PyQt6.QtSvg import QSvgGenerator

from pyathina import figure_export
from pyathina.figure_export import pixels_on_bitmap, resampled, seen_part
from pyathina.figure_page import BOTTOM, LEFT, RIGHT, TOP, Box, Page, Panel, boxes_of, solve
from pyathina.figure_panels import BLACK, TEXT, Choices, Drawn, GraphPanel, ImagePanel, Sizes, font_family, page_font

MM = 72.0 / 25.4  # points
# An image in a PDF or SVG file: at least so many dots an inch (a reader that
# smooths pictures shows sharp pixels then), and at most.
LEAST_DPI, MOST_DPI = 300.0, 600.0
LETTER_GAP = 0.6  # mm between a letter and the plot
LEAST_PLOT = 3.0  # mm; less is not painted
FORMATS = ("PDF", "SVG", "TIFF", "PNG")


# -------------------------------------------------------- every panel in place
@dataclass
class LaidPanel:
    panel: Panel
    box: Box  # mm
    letter: str = ""
    letter_at: tuple[float, float] = (0.0, 0.0)  # its left end and its base line, mm
    drawn: Drawn | None = None
    message: str = ""  # in place of the picture
    choices: Choices = field(default_factory=Choices)


@dataclass
class LaidPage:
    """What the files hold, and the preview shows. ``unit``: mm of the unit
    that the panels are painted in."""

    page: Page
    sizes: Sizes
    unit: float
    height: float = 0.0
    panels: list[LaidPanel] = field(default_factory=list)

    @property
    def width(self) -> float:
        return self.page.width

    def of(self, key: str) -> LaidPanel | None:
        return next((one for one in self.panels if one.panel.key == key), None)

    def row_edges(self, number: int) -> tuple[float, float]:
        """The top and the bottom of a row with all that stands around it."""
        areas = [self.of(panel.key).box.area for panel in self.page.rows[number].panels()]
        return min(y for _x, y, _w, _h in areas), max(y + high for _x, y, _w, high in areas)

    def notes(self) -> Iterator[tuple[LaidPanel, str]]:
        for one in self.panels:
            for note in one.drawn.notes if one.drawn is not None else ():
                yield one, note


def _letter_size(page: Page) -> tuple[float, float, float]:
    """How far the page's letters reach above and below their line, and the
    width of one, mm."""
    letters = [text for text in page.letters().values() if text]
    if not letters:
        return 0.0, 0.0, 0.0
    journal = page.journal
    metrics = QFontMetricsF(page_font(journal.bold_letters))
    scale = journal.letter_size / MM / TEXT
    boxes = [metrics.tightBoundingRect(text) for text in letters]
    return (
        # (A hair more than the brackets reach: the smoothed edge of one was cut.)
        -min(box.top() for box in boxes) * scale + 0.1, max(0.0, max(box.bottom() for box in boxes)) * scale,
        max(box.right() for box in boxes) * scale,
    )


def choices_of(page: Page, contents: Mapping[str, object]) -> dict[str, Choices]:
    """What each panel shows beside its plot: as the user chose, else as usual.
    Of neighbors that one color bar does for only the last has it."""
    result = {}
    for row in page.rows:
        after = None  # the one whose bar the next may use, and the name of that
        for panel in reversed(row.panels()):
            content = contents.get(panel.key)
            if isinstance(content, ImagePanel):
                bar, name = panel.color_bar, content.bar_name(panel)
                shared = after is not None and name == after[1] and content.same_colors(after[0])
                if bar is None:
                    bar = content.usual_color_bar() and not shared
                result[panel.key] = Choices(panel.scale if panel.scale != "auto" else content.usual_scale(), bar)
                # (One that leaves its bar to the next goes on speaking for it.)
                after = (content, name) if bar or shared else None
            elif isinstance(content, GraphPanel):
                result[panel.key] = Choices(legend=content.usual_legend() if panel.legend is None else panel.legend)
                after = None
            else:
                result[panel.key], after = Choices(), None
    return result


def shape_of(panel: Panel, content) -> float | None:
    """Of its plot, width over height; None: any (a graph). One whose dataset
    is gone keeps the shape it had."""
    if content is not None:
        return content.shape
    shape = panel.look.get("shape")
    return None if panel.kind == "graph" else float(shape) if isinstance(shape, (int, float)) and shape > 0 else 1.0


class _Measure:
    """The room every panel needs at the size it has now."""

    def __init__(self, page: Page, contents: Mapping[str, object]) -> None:
        self.page, self.contents = page, contents
        self.sizes = Sizes.of(page.journal)
        self.unit = 1.0 / self.sizes.mm
        self.choices = choices_of(page, contents)
        self.letter = _letter_size(page)

    def boxes(self, width: float = 40.0) -> dict[str, Box]:
        """The panels with the room they need at ``width``, to try rows with."""
        boxes = {}
        for panel in self.page.panels():
            shape = shape_of(panel, self.contents.get(panel.key))
            box = boxes[panel.key] = Box(shape)
            box.place = (0.0, 0.0, width, width / (shape or 1.4))
            box.room = self.room(panel, box)
        return boxes

    def room(self, panel: Panel, box: Box) -> tuple[float, float, float, float]:
        content = self.contents.get(panel.key)
        wide, high = (max(size, LEAST_PLOT) / self.unit for size in box.place[2:])
        room, words = (0.0, 0.0, 0.0, 0.0), []
        if content is not None:
            around = content.surroundings(panel, wide, high, self.sizes, self.choices[panel.key])
            room = tuple(side * self.unit for side in around.room)
            words = [
                (rect.left() * self.unit, rect.top() * self.unit) for key, rect in around.words.items() if key != "bar"
            ]
        up, down, letter_wide = self.letter
        top = room[TOP]
        if up and top < up + down:
            # Above the numbers at the end of an upright axis, not beside them.
            top = up + down + max(LETTER_GAP, top + 0.2)
        elif up:
            # And above a title that is longer than its axis and reaches there.
            for left, start in words:
                if left < letter_wide + LETTER_GAP - room[LEFT] and start < up + down + LETTER_GAP - top:
                    top = max(top, up + down + LETTER_GAP - start)
        return room[LEFT], top, room[RIGHT], room[BOTTOM]


def trial_boxes(page: Page, contents: Mapping[str, object]) -> dict[str, Box]:
    """What :mod:`pyathina.figure_page` needs to find rows for the panels."""
    return _Measure(page, contents).boxes()


def lay_out(page: Page, contents: Mapping[str, object], messages: Mapping[str, str] | None = None) -> LaidPage:
    """The page with every panel at its size. ``contents``: an ImagePanel or a
    GraphPanel for each panel's key; one without shows its text of
    ``messages``."""
    measure = _Measure(page, contents)
    laid = LaidPage(page, measure.sizes, measure.unit)
    boxes = {panel.key: Box(shape_of(panel, contents.get(panel.key))) for panel in page.panels()}
    rows, heights = boxes_of(page.rows, boxes), [row.height for row in page.rows]
    height = solve(rows, heights, page.width, page.journal.gap)
    for attempt in range(8):
        moved = 0.0
        for panel in page.panels():
            box = boxes[panel.key]
            room = measure.room(panel, box)
            if attempt > 1:  # longer numbers at one size, shorter at the next: room for both
                room = tuple(map(max, room, box.room))
            moved = max(moved, *(abs(new - old) for new, old in zip(room, box.room)))
            box.room = room
        height = solve(rows, heights, page.width, page.journal.gap)
        if moved < 0.01:
            break
    laid.height = max(1, math.ceil(height * MM - 1e-6)) / MM if page.rows else 0.0
    letters = page.letters()
    up, _down, _wide = measure.letter
    for row in page.rows:
        row_top = min(boxes[cell[0].key].area[1] for cell in row.cells)
        for panel in row.panels():
            box = boxes[panel.key]
            first = any(cell[0] is panel for cell in row.cells)
            one = LaidPanel(panel, box, letters[panel.key], (box.area[0], (row_top if first else box.area[1]) + up))
            one.choices = measure.choices[panel.key]
            content = contents.get(panel.key)
            wide, high = box.place[2:]
            if content is None:
                one.message = (messages or {}).get(panel.key, "")
            elif min(wide, high) < LEAST_PLOT:
                one.message = "No room for it here."
            else:
                one.drawn = content.drawn(panel, wide / laid.unit, high / laid.unit, laid.sizes, one.choices)
                one.drawn.notes = list(dict.fromkeys([*content.notes, *one.drawn.notes]))
            laid.panels.append(one)
    return laid


# -------------------------------------------------------------- the data's pixels
def pixels_in_file(units_per_inch: float):
    """The same for a PDF or SVG file: each pixel of the data as a block of
    equal dots, at least 300 an inch; finer ones averaged to 600."""

    def paint(painter: QPainter, image: QImage, place: QRectF, area: QRectF) -> None:
        shown, seen = seen_part(image, place, area)
        if shown.isEmpty():
            return
        density = [
            pixels / (length / units_per_inch)
            for pixels, length in ((seen.width(), shown.width()), (seen.height(), shown.height()))
        ]
        if max(density) > MOST_DPI:
            size = [max(1, round(length / units_per_inch * MOST_DPI)) for length in (shown.width(), shown.height())]
            picture = resampled(image, seen, *size)
        else:
            across, down = (max(1, math.ceil(LEAST_DPI / one - 1e-9)) for one in density)
            while across * down > 1 and seen.width() * across * seen.height() * down > figure_export.MAX_EMBEDDED_PIXELS:
                across, down = max(1, across - 1), max(1, down - 1)
            # Only what is in sight, to the block: not every reader of SVG
            # files knows clipping.
            left, right = math.floor(seen.left() * across + 1e-6), math.ceil(seen.right() * across - 1e-6)
            top, bottom = math.floor(seen.top() * down + 1e-6), math.ceil(seen.bottom() * down - 1e-6)
            picture = image.scaled(
                image.width() * across, image.height() * down,
                Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation,
            ).copy(left, top, max(1, right - left), max(1, bottom - top))
            x, y = place.width() / image.width() / across, place.height() / image.height() / down
            shown = QRectF(place.left() + left * x, place.top() + top * y, picture.width() * x, picture.height() * y)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        # In the picture's own pixels: macOS's reader of SVG files neither
        # stretches a picture nor places one less than a unit high.
        painter.translate(shown.topLeft())
        painter.scale(shown.width() / picture.width(), shown.height() / picture.height())
        painter.drawImage(0, 0, picture.convertToFormat(QImage.Format.Format_ARGB32))
        painter.restore()

    return paint


# --------------------------------------------------------------- the page itself
def _begin(painter: QPainter) -> None:
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering)


def _paint_letter(painter: QPainter, laid: LaidPage, one: LaidPanel) -> None:
    journal = laid.page.journal
    size = journal.letter_size / journal.text
    painter.save()
    painter.translate(one.letter_at[0] / laid.unit, one.letter_at[1] / laid.unit)
    painter.scale(size, size)
    painter.setFont(page_font(journal.bold_letters))
    painter.setPen(QPen(BLACK))
    painter.drawText(QPointF(0.0, 0.0), one.letter)
    painter.restore()


def paint_page(laid: LaidPage, painter: QPainter, pixels, *, preview: bool = False, dots: float = 0.0) -> None:
    """The page from (0, 0), in its own unit. ``pixels``: see above;
    ``preview``: with what only the figure window shows, which has ``dots``
    dots for each unit."""
    for one in laid.panels:
        x, y, wide, high = (value / laid.unit for value in one.box.place)
        painter.save()
        painter.translate(x, y)
        plot = QRectF(0.0, 0.0, wide, high)
        if one.drawn is not None:
            painter.save()
            painter.setClipRect(plot, Qt.ClipOperation.IntersectClip)
            one.drawn.inside.paint(painter, pixels, dots)
            painter.restore()
            one.drawn.around.paint(painter, pixels)
            if preview:
                one.drawn.hints.paint(painter, pixels)
        elif preview and wide > 0 and high > 0:
            painter.setPen(QPen(QColor(200, 200, 200), 1.0))
            painter.setBrush(QColor(245, 245, 245))
            painter.drawRect(plot)
            painter.setFont(page_font())
            painter.setPen(QPen(QColor(110, 110, 110)))
            flags = int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWrapAnywhere)
            painter.drawText(plot.adjusted(4.0, 4.0, -4.0, -4.0), flags, one.message)
        painter.restore()
        if one.letter:
            _paint_letter(painter, laid, one)


def page_picture(
    laid: LaidPage, dots_per_mm: float, *, margin: float = 0.0, preview: bool = False, pixels=pixels_on_bitmap
) -> QImage:
    """The page as a bitmap, with a white ``margin`` (mm) around it."""
    columns = max(1, round((laid.width + 2 * margin) * dots_per_mm))
    rows = max(1, round((laid.height + 2 * margin) * dots_per_mm))
    if columns * rows > figure_export.MAX_FIGURE_PIXELS:
        raise ValueError(f"The figure would be {columns} × {rows} pixels: too large. Choose a lower resolution.")
    image = QImage(columns, rows, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    try:
        _begin(painter)
        painter.scale(laid.unit * dots_per_mm, laid.unit * dots_per_mm)
        painter.translate(margin / laid.unit, margin / laid.unit)
        paint_page(laid, painter, pixels, preview=preview, dots=laid.unit * dots_per_mm if preview else 0.0)
    finally:
        painter.end()
    return image


def _buffer() -> QBuffer:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    return buffer


def bitmap(laid: LaidPage, dpi: float) -> QImage:
    image = page_picture(laid, dpi / 25.4)
    figure_export._set_dpi(image, dpi)
    return image


# ----------------------------------------------------------------------- a PDF
PDF_DPI = 1440  # of the numbers Qt writes: twenty to a point


def pdf_file(laid: LaidPage, title: str = "", about: str = "") -> bytes:
    buffer = _buffer()
    writer = QPdfWriter(buffer)
    writer.setCreator("athina")
    writer.setTitle(title)
    writer.setResolution(PDF_DPI)
    width, height = laid.width * MM, round(laid.height * MM)
    writer.setPageSize(
        QPageSize(QSizeF(math.ceil(width), height), QPageSize.Unit.Point, "athina figure", QPageSize.SizeMatchPolicy.ExactMatch)
    )
    writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0))
    painter = QPainter(writer)
    try:
        _begin(painter)
        scale = laid.unit * MM * PDF_DPI / 72.0
        painter.scale(scale, scale)
        paint_page(laid, painter, pixels_in_file(25.4 / laid.unit))
    finally:
        painter.end()
    data = with_whole_words(bytes(buffer.data()))
    # Qt's pages are whole points wide: this one is as wide as the figure.
    for box in reversed(list(re.finditer(rb"/(?:MediaBox|TrimBox|CropBox|BleedBox) ?\[ ?0 0 ([\d.]+) ", data))):
        old = box.group(1)
        new = f"{width:.9f}"[: max(len(old), 10)].encode()
        data = _pdf_with(data, (*box.span(1), new))
    info = re.search(rb"/Creator \(", data)
    if about and info is not None:
        subject = b"/Subject <FEFF%s>\n" % about.encode("utf-16-be").hex().upper().encode()
        data = _pdf_with(data, (info.start(), info.start(), subject))
    return data


_LETTERS = re.compile(rb"(?:[-\d.]+ 0 Td <[0-9A-F]{4}> Tj\s*)+")
_TABS = re.compile(rb"\[[^\]]*\]|<0009>(?=\s*\n)")
_LETTER = re.compile(rb"([-\d.]+) 0 Td <([0-9A-F]{4})> Tj")


def with_whole_words(data: bytes) -> bytes:
    """Qt places every letter by itself, and some readers then find "P h o t o
    n" and take each letter for a text of its own. Here a line of text is one
    piece, its letters where they were. A page that is not as Qt writes it
    stays as it is."""
    widths: dict[bytes, dict[int, float]] = {}
    changes = []
    at = _pdf_objects(data)  # (a search through a file of many pictures takes long)

    def part(pattern: bytes, number: bytes) -> re.Match:
        return re.compile(rb"%s 0 obj" % number + pattern, re.S).match(data, at[int(number)])

    def text(found: re.Match) -> bytes:
        name, size = found.group(1), float(found.group(2))
        return found.group(0)[: found.start(3) - found.start()] + _LETTERS.sub(lambda run: one_piece(run, widths[name], size), found.group(3))

    def one_piece(run: re.Match, wide: dict[int, float], size: float) -> bytes:
        pieces, shown, before, nearer = [], b"", None, 0.0
        for step, letter in _LETTER.findall(run.group(0)):
            # In thousandths of the size: how much nearer it stands than
            # the widths of the letters before it say.
            if before is not None:
                nearer += wide[before] - float(step) / size * 1000.0
            if abs(nearer) > 2.0:
                pieces += [b"<" + shown + b">", b"%.2f" % nearer]
                shown, nearer = b"", 0.0
            shown, before = shown + letter, int(letter, 16)
        first = _LETTER.match(run.group(0)).group(1)
        return first + b" 0 Td [" + b" ".join([*pieces, b"<" + shown + b">"]) + b"] TJ\n"

    try:
        for name, font in set(re.findall(rb"/(F\d+) (\d+) 0 R", data)):
            below = part(rb".*?/DescendantFonts \[(\d+) 0 R\]", font).group(1)
            about = part(rb"(.*?)endobj", below).group(1)
            table = re.search(rb"/W \[0 \[([^\]]*)\]", about)
            # (In a font whose letters are all as wide only that width is told.)
            same = re.search(rb"/DW ([\d.]+)", about)
            widths[name] = dict(enumerate(map(float, table.group(1).split()))) if table else {}
            if same:
                widths[name] = defaultdict(lambda every=float(same.group(1)): every, widths[name])
    except (AttributeError, KeyError, ValueError):
        return data
    for page in re.findall(rb"/Type /Page\s.*?/Contents (\d+) 0 R", data, re.S):
        try:
            head = part(rb"\s+<<\s+/Length (\d+) 0 R\s+/Filter /FlateDecode\s+>>\s+stream\r?\n", page)
            length = part(rb"\s+(\d+)", head.group(1))
            content = zlib.decompress(data[head.end() : head.end() + int(length.group(1))])
            # (The first letter of a line has its height, too.)
            content = re.sub(rb"( Tm\s+)([-\d.]+) ([-\d.]+) Td <", rb"\1 0 \3 Td \2 0 Td <", content)
            content = re.sub(rb"BT\s+/(F\d+) ([\d.]+) Tf(.*?)(?=\nET)", text, content, flags=re.S)
            packed = zlib.compress(content)
        except (AttributeError, IndexError, KeyError, ValueError, zlib.error):
            continue
        changes += [(length.start(1), length.end(1), b"%d" % len(packed)), (head.end(), head.end() + int(length.group(1)), packed)]
    if not changes:
        return data
    # The space is a tab in Qt's table of the letters: copied text had tabs.
    # (Only where letters stand: before them is their number, which can be 9.)
    for table in re.finditer(rb"beginbfrange.*?endbfrange", data, re.S):
        changes.append((*table.span(), _TABS.sub(lambda tab: tab.group(0).replace(b"<0009>", b"<0020>"), table.group(0))))
    return _pdf_with(data, *changes)


_PDF_END = re.compile(rb"startxref\s+(\d+)\s+%%EOF\s*\Z")


def _pdf_objects(data: bytes) -> dict[int, int]:
    """At which byte each object of a PDF file of Qt begins."""
    last = _PDF_END.search(data, max(0, len(data) - 100))
    if last is None:
        return {}
    entries = re.findall(rb"(\d{10}) \d{5} [nf]", data[int(last.group(1)) : last.start()])
    return {number: int(at) for number, at in enumerate(entries)}


def _pdf_with(data: bytes, *changes: tuple[int, int, bytes]) -> bytes:
    """The PDF file with other bytes from a start to an end, for each of
    ``changes``, and its table, which says at which byte each object begins,
    put right."""
    last = _PDF_END.search(data, max(0, len(data) - 100))
    if last is None:
        return data  # not as Qt writes it: rather as it is
    changes, table_at = sorted(changes), int(last.group(1))

    def moved(at: int) -> int:
        return at + sum(len(new) - (end - start) for start, end, new in changes if start < at)

    table = re.sub(
        rb"(\d{10}) (\d{5}) n", lambda entry: b"%010d %s n" % (moved(int(entry.group(1))), entry.group(2)),
        data[table_at : last.start()],
    )
    whole, pieces, before = memoryview(data), [], 0
    for start, end, new in changes:
        pieces += [whole[before:start], new]
        before = end
    pieces += [whole[before:table_at], table, whole[last.start() : last.start(1)], b"%d" % moved(table_at), whole[last.end(1) :]]
    return b"".join(pieces)


# ---------------------------------------------------------------------- an SVG
def _svg_of(paint, width: float, height: float) -> bytes:
    """What Qt writes for ``paint(painter)``, without the file around it."""
    buffer = _buffer()
    generator = QSvgGenerator()
    generator.setOutputDevice(buffer)
    generator.setSize(QSize(max(1, math.ceil(width)), max(1, math.ceil(height))))
    generator.setViewBox(QRectF(0.0, 0.0, max(1.0, width), max(1.0, height)))
    painter = QPainter(generator)
    try:
        _begin(painter)
        paint(painter)
    finally:
        painter.end()
    inside = re.search(rb"<svg[^>]*>(.*)</svg>", bytes(buffer.data()), re.S).group(1)
    inside = re.sub(rb"<title>.*?</title>|<desc>.*?</desc>|<defs>\s*</defs>", b"", inside, flags=re.S)
    return re.sub(rb'font-family="[^"]*"', b'font-family="%s"' % _svg_fonts(), inside).strip() + b"\n"


def _svg_fonts() -> bytes:
    """The page's font, and others for a reader who has not this one."""
    names = dict.fromkeys((font_family(), "Arial", "Liberation Sans", "Helvetica"))
    return ", ".join([f"'{name}'" if " " in name else name for name in names] + ["sans-serif"]).encode()


def svg_file(laid: LaidPage, title: str = "", about: str = "") -> bytes:
    """One unit of the file is a point. Each panel is a group named by its
    letter, with a group "a-plot" for what is cut at the plot's edges and one
    "a-axes" for what stands around it (Inkscape and Illustrator list them)."""
    width, height = laid.width * MM, laid.height * MM
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        f'<svg width="{laid.width:.6g}mm" height="{laid.height:.8g}mm" viewBox="0 0 {width:.8g} {height:.8g}" '
        'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1">\n'
        f"<title>{html.escape(title)}</title>\n<desc>{html.escape(about)}</desc>\n"
        f'<rect width="{width:.8g}" height="{height:.8g}" fill="#ffffff"/>\n'.encode()
    ]
    pixels, point = pixels_in_file(25.4 / laid.unit), laid.unit * MM
    journal = laid.page.journal
    for number, one in enumerate(laid.panels):
        name = one.letter.strip("()") or f"panel{number + 1}"
        x, y, wide, high = (value / laid.unit for value in one.box.place)
        if one.drawn is not None:
            inside = _svg_of(lambda painter, one=one: one.drawn.inside.paint(painter, pixels), wide, high)
            around = _svg_of(lambda painter, one=one: one.drawn.around.paint(painter, pixels), wide, high)
            parts.append(
                f'<defs><clipPath id="{name}-edges"><rect width="{wide:.7g}" height="{high:.7g}"/></clipPath></defs>\n'
                f'<g id="{name}" transform="matrix({point:.9g},0,0,{point:.9g},{x * point:.7g},{y * point:.7g})">\n'
                f'<g id="{name}-plot" clip-path="url(#{name}-edges)">\n'.encode()
                + inside + f'</g>\n<g id="{name}-axes">\n'.encode() + around + b"</g>\n</g>\n"
            )
        if one.letter:
            weight = "bold" if journal.bold_letters else "normal"
            parts.append(
                f'<text id="{name}-letter" x="{one.letter_at[0] * MM:.7g}" y="{one.letter_at[1] * MM:.7g}" '
                f'font-family="{_svg_fonts().decode()}" font-size="{journal.letter_size:g}" '
                f'font-weight="{weight}" fill="#000000">{html.escape(one.letter)}</text>\n'.encode()
            )
    return b"".join(parts) + b"</svg>\n"


# ---------------------------------------------------------------------- a file
def write_page(laid: LaidPage, path: str | Path, kind: str, *, dpi: float = 600.0, title: str = "", about: str = "") -> Path:
    """Write the page as ``kind`` (one of FORMATS). ValueError when it cannot be
    written; a file that is there stays whole then."""
    path = Path(path).expanduser()
    if kind == "PDF":
        data = pdf_file(laid, title, about)
    elif kind == "SVG":
        data = svg_file(laid, title, about)
    elif kind in FORMATS:
        texts = {"Software": "athina", "Title": title, "Description": about}
        data = figure_export._bitmap_file(bitmap(laid, dpi), kind, dpi, texts)
    else:
        raise ValueError(f"Unknown figure format: {kind}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure_export.write_whole(path, data)
    except OSError as error:
        raise ValueError(f"athina could not write the {kind} file {path}: {error.strerror or error}.") from error
    return path
