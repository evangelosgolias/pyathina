"""A notebook as a finished page: its Markdown text with the pictures, for the
Read side of its window (:mod:`pyathina.notebook_window`), as a PDF file and as
a Markdown file with its pictures beside it.

Qt reads the Markdown. What it does otherwise than a page of notes needs is put
right here: a line that ends in the text ends on the page too, a picture stands
on a line of its own with its caption, and only pictures of the notebook are
shown: nothing is loaded from the web or from a file.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from PyQt6.QtCore import QBuffer, QIODevice, QMarginsF, QPointF, QRectF, QSizeF, Qt, QUrl
from PyQt6.QtGui import (
    QAbstractTextDocumentLayout,
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QImage,
    QPageSize,
    QPainter,
    QPalette,
    QPdfWriter,
    QPixmap,
    QTextBlock,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextFrameFormat,
    QTextImageFormat,
    QTextLayout,
    QTextOption,
    QTextTable,
)

from pyathina.figure_files import with_whole_words
from pyathina.figure_panels import font_family
from pyathina.notebook_pictures import image_of, shown_width
from pyathina.theme import LIGHT, ThemeTokens
from pyathina.tiff_export import replaced_when_whole

_FEATURES = QTextDocument.MarkdownFeature.MarkdownDialectGitHub | QTextDocument.MarkdownFeature.MarkdownNoHTML
_LINE_ENDS = "\ue000"  # stands where a line of the text ends, while Qt reads it
_ENDS = re.compile(f" ?(?:{_LINE_ENDS} ?)+")  # (more than one: after a line that Qt shows nothing of)
_NEW_LINE = "\u2028"  # within a paragraph
# The blank signs after a picture. (Those at the beginning of the next line are meant to be seen.)
_BLANK_AFTER = re.compile(f"\\s*?{_NEW_LINE}|\\s*")
_PICTURE = "\ufffc"
_FILE_MARK = "\ufeff"  # begins a text file of Windows; the editor keeps it, the page has no use for it
# What a picture's place in the document knows.
_NAME = QTextFormat.Property.UserProperty + 1
_WIDTH = QTextFormat.Property.UserProperty + 2  # where there is room
_SHARE = QTextFormat.Property.UserProperty + 3  # of the width of the page, 0: none given
_ASPECT = QTextFormat.Property.UserProperty + 4  # height by width
_DOTS = QTextFormat.Property.UserProperty + 5  # its own width
_CAPTION = QTextFormat.Property.UserProperty + 6

# (No backtick after those that open: ```x = 1``` is code within a line.)
_FENCE = re.compile(r"\s*(`{3,}(?![^\n]*`)|~{3,})")
_HEADING = re.compile(r" {0,3}#{1,6}(\s|$)")
_RULE = re.compile(r" {0,3}(=+|-+|([-*_][ \t]*){3,})\s*$")
_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
# (Only its end: a caption may have brackets, as in "Co on Fe [110]".)
_LINK_TO_PICTURE = re.compile(r"(\]\(\s*)<?([^\s<>()]+)>?(?=[\s)])")
# (Not over the beginning of the next one: ![no picture] ![A](picture-1.png).)
_PICTURE_LINE = re.compile(
    "!\\[((?:(?!!\\[)[^\n\r\u2028\u2029\ufdd0\ufdd1])*?)\\]"
    "\\(([^()\\s]+)(?:[ \\t]+\"([^\"\n\r\u2028\u2029\ufdd0\ufdd1]*)\")?\\)"
)
_SIGN = re.compile(r"([!-/:-@\[-`{-~])")  # all that Markdown may read as one of its own
_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|!~&])")

_MONO_FONTS = ("Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "Courier New")
MM = 96.0 / 25.4  # of a page of 96 dots an inch
MARGIN_MM, FOOT_MM = 20.0, 12.0
PDF_DPI = 600
TEXT_POINTS = 10.5
WIDE_TABLE = 8  # columns that stand on a page in letters of that size


# -------------------------------------------------------------------- the text
def _lines(text: str) -> Iterator[tuple[str, bool, bool]]:
    """Each line, whether it is code between fences, and whether the text goes
    on in the next one: Markdown runs these two together. A table gets an
    empty line before and after it, without which it is none."""
    lines = text.split("\n")
    fence, table, before = "", False, ""

    def begins_table(index: int) -> bool:
        return "|" in lines[index] and index + 1 < len(lines) and "|" in lines[index + 1] and (
            _TABLE_RULE.match(lines[index + 1]) is not None
        )

    for index, line in enumerate(lines):
        after = lines[index + 1] if index + 1 < len(lines) else ""
        mark = _FENCE.match(line)
        if fence:
            if mark and mark.group(1).startswith(fence) and not line.strip(f"{fence[0]} \t"):
                fence = ""
            yield line, True, False
            continue
        if mark:
            fence = mark.group(1)
            yield line, True, False
            continue
        was_table, table = table, "|" in line and (table or begins_table(index))
        if table != was_table and before.strip() and line.strip():
            yield "", False, False
        before = line
        goes_on = (
            not table and bool(line.strip()) and bool(after.strip()) and not begins_table(index + 1)
            and not _HEADING.match(line) and not _RULE.match(line) and not _RULE.match(after) and not _FENCE.match(after)
        )
        yield line, False, goes_on


def _for_qt(text: str) -> str:
    # (Behind the mark of a file, a heading or a list in the first line was none.)
    text = text.removeprefix(_FILE_MARK).replace(_LINE_ENDS, "").replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line, code, goes_on in _lines(text):
        if not code:
            line = line.rstrip().replace("![](", f"![{_LINE_ENDS}](")  # (Qt leaves out a picture without a caption)
            line = line.replace(")![", f"){_LINE_ENDS}![")  # (and makes one of two that are the same)
        lines.append(f"{line.removesuffix(chr(92))} {_LINE_ENDS}" if goes_on else line)
    # (What stands between two lines of dashes at the start is no text for Qt.)
    return "\n" + "\n".join(lines)


def as_typed(text: str, pictures: Mapping[str, bytes]) -> str:
    """The Markdown that shows a plain text as it was typed, with the spaces at
    the beginning of its lines, and its pictures in their places."""
    result, blank = [], False
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line.strip():
            result += ["&nbsp;", ""] if blank else [""]  # (one is the space between two paragraphs)
            blank = True
            continue
        blank, parts, end = False, [], 0
        for place in _PICTURE_LINE.finditer(line):
            if place.group(2) in pictures:
                parts += [_plain(line[end : place.start()]), place.group(0)]
                end = place.end()
        result.append("".join([*parts, _plain(line[end:])]))
    return "\n".join(result)


def _plain(text: str) -> str:
    text = _SIGN.sub(r"\\\1", text.expandtabs(4))
    return re.sub(r"^ +| {2,}", lambda spaces: "&nbsp;" * len(spaces.group(0)), text)


def with_title(title: str, text: str) -> str:
    """The text of a file: with the notebook's title, unless it begins with a
    heading of its own."""
    text = text.removeprefix(_FILE_MARK)  # (behind it, the heading of the first line was none)
    if re.match(r"(?:[^\S\n]*\n)* {0,3}#{1,6}[ \t]+\S", text):  # (as _HEADING, with words)
        return text
    heading = _SPECIAL.sub(r"\\\1", " ".join(title.split()))
    return f"# {heading}\n\n{text}"


# ---------------------------------------------------------------- the document
class PageDocument(QTextDocument):
    """Loads nothing by itself: no address of the web, no file. Pictures of the
    notebook in ``drawn`` are made when a page with them is drawn, so that not
    all are in memory at once."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.drawn: dict[str, bytes] = {}

    def loadResource(self, _kind, name):  # noqa: N802 (Qt API)
        data = self.drawn.get(name.toString())
        return image_of(data) if data is not None else None


def _mono_family() -> str:
    """The font of code: one that a PDF file can hold."""
    known = set(QFontDatabase.families())
    found = next((name for name in _MONO_FONTS if name in known), "")
    return found or QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()


def _blocks(document: QTextDocument) -> Iterator[QTextBlock]:
    block = document.begin()
    while block.isValid():
        yield block
        block = block.next()


def _pieces(block: QTextBlock) -> Iterator[tuple[int, int, QTextCharFormat]]:
    """The pieces of a block that look alike: where, how long, and how."""
    piece = block.begin()
    while not piece.atEnd():
        fragment = piece.fragment()
        yield fragment.position(), fragment.length(), fragment.charFormat()
        piece += 1


def _selected(document: QTextDocument, start: int, length: int) -> QTextCursor:
    cursor = QTextCursor(document)
    cursor.setPosition(start)
    cursor.setPosition(start + length, QTextCursor.MoveMode.KeepAnchor)
    return cursor


def _is_code(block: QTextBlock) -> bool:
    look = block.blockFormat()
    return look.hasProperty(QTextFormat.Property.BlockCodeFence) or look.hasProperty(QTextFormat.Property.BlockCodeLanguage)


def fill(document: QTextDocument, text: str, pictures: Mapping[str, bytes], colors: ThemeTokens) -> None:
    """Make ``document`` the finished page of ``text``. The pictures come with
    :func:`fit_pictures`, when the width of the page is known."""
    document.setMarkdown(_for_qt(text), _FEATURES)
    document.setIndentWidth(24.0)
    option = document.defaultTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    document.setDefaultTextOption(option)
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    _end_lines(document)
    _place_pictures(document, pictures, colors)
    _style_blocks(document, colors)
    _style_tables(document, colors)
    cursor.endEditBlock()


def _places(text: str) -> int:
    """How many places ``text`` takes in a document: two for an emoji."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def cut_at(text: str, place: int) -> tuple[str, str]:
    """The text of a block before ``place`` in it, and from there on."""
    signs = text.encode("utf-16-le", "surrogatepass")
    before, after = signs[: 2 * place], signs[2 * place :]
    return before.decode("utf-16-le", "surrogatepass"), after.decode("utf-16-le", "surrogatepass")


def _end_lines(document: QTextDocument) -> None:
    for block in _blocks(document):
        text = block.text()
        for marks in reversed(list(_ENDS.finditer(text))):
            before, after = text[: marks.start()], text[marks.end() :]
            cursor = _selected(document, block.position() + _places(before), marks.end() - marks.start())
            shown = before.replace(_LINE_ENDS, "").strip() and after.replace(_LINE_ENDS, "").strip()
            cursor.insertText(_NEW_LINE if shown else "")


def _pictures_in(document: QTextDocument) -> list[list]:
    """The pictures that Qt has read: position, length, name, caption, title."""
    places: list[list] = []
    for block in _blocks(document):
        for at, length, look in _pieces(block):
            if not look.isImageFormat():
                continue
            name = QUrl.fromPercentEncoding(look.toImageFormat().name().encode())
            caption = str(look.property(QTextFormat.Property.ImageAltText) or "").replace(_LINE_ENDS, "")
            title = str(look.property(QTextFormat.Property.ImageTitle) or "")
            # Qt makes a picture of each part of a caption with *bold* words.
            if places and places[-1][0] + places[-1][1] == at and places[-1][2] == name:
                places[-1][1] += length
                places[-1][3] += caption * length  # (one for each sign: \~\~ are two)
            else:
                places.append([at, length, name, caption * length, title])
    return places


def share_of(title: str) -> int:
    """The width in "50%", in % of the page; 0: none given."""
    share = re.fullmatch(r"\s*(\d{1,3})\s*%\s*", title)
    return min(100, int(share.group(1))) if share else 0


@dataclass(frozen=True)
class PictureLine:
    """A picture's place in a text, such as ``![Picture 1](picture-1.png "50%")``."""

    name: str
    caption: str  # as the page shows it
    share: int


@lru_cache(maxsize=1000)
def picture_line(line: str) -> PictureLine | None:
    """What the page makes of ``line``, when that is one picture and nothing else."""
    if _PICTURE_LINE.fullmatch(line) is None:
        return None
    document = PageDocument()
    document.setMarkdown(_for_qt(line), _FEATURES)
    places = _pictures_in(document)
    if len(places) != 1 or document.toPlainText().strip(_PICTURE):
        return None
    _at, _length, name, caption, title = places[0]
    return PictureLine(name, " ".join(caption.split()), share_of(title))


def picture_lines(text: str, pictures: Mapping[str, bytes]) -> Iterator[re.Match]:
    """The parts of ``text`` that show one of ``pictures``."""
    return (
        place for place in _PICTURE_LINE.finditer(text)
        # (Qt reads "a%20b.png" as another name.)
        if place.group(2) in pictures and (shown := picture_line(place.group(0))) and shown.name in pictures
    )


def changed_line(line: str, caption: str, share: int) -> str:
    """``line`` with another caption and width; what is as before stays as it was typed."""
    now = picture_line(line)
    if (caption, share) == (now.caption, now.share):
        return line
    typed, name, title = _PICTURE_LINE.fullmatch(line).groups()
    if caption != now.caption:
        typed = _typed(caption, name)
    if share != now.share:
        title = f"{share}%" if share else None
    return f"![{typed}]({name}" + (")" if title is None else f' "{title}")')


def _typed(caption: str, name: str) -> str:
    """What to type for the page to show ``caption``."""
    meant = picture_line(f"![{caption}]({name})")
    if meant is None or meant.caption != caption:  # (signs of Markdown, as in 5*3*2)
        return _SIGN.sub(r"\\\1", caption)
    return caption


def _place_pictures(document: QTextDocument, pictures: Mapping[str, bytes], colors: ThemeTokens) -> None:
    places = _pictures_in(document)
    muted = QTextCharFormat()
    muted.setForeground(QColor(colors.muted))
    for at, length, name, caption, title in reversed(places):
        cursor = _selected(document, at, length)
        image = image_of(pictures[name]) if name in pictures else QImage()
        if image.isNull():
            muted.setFontItalic(True)
            cursor.insertText(f"[{_why_not_shown(name, caption, name in pictures)}]", muted)
            continue
        look = QTextImageFormat()
        look.setName(f"notebook-{at}")
        look.setProperty(_NAME, name)
        look.setProperty(_WIDTH, shown_width(image))
        look.setProperty(_ASPECT, image.height() / max(1, image.width()))
        look.setProperty(_DOTS, image.width())
        look.setProperty(_CAPTION, " ".join(caption.split()))
        look.setProperty(_SHARE, share_of(title))
        cursor.insertImage(look)
        _on_its_own_line(document, at, caption, muted)


def _why_not_shown(name: str, caption: str, kept: bool) -> str:
    what = " ".join(caption.split()) or "Picture"
    if kept:
        return f"{what}: {name} cannot be read"
    if re.match(r"[a-z][a-z0-9+.-]+:|//", name, re.IGNORECASE) and not name.lower().startswith("file:"):
        return f"{what}: not loaded from the web, {name}"
    if "/" in name or "\\" in name or name.lower().startswith("file:"):
        return f"{what}: not loaded from a file, {name}. Add Picture… puts it into the notebook"
    return f"{what}: there is no {name} in this notebook"


def _on_its_own_line(document: QTextDocument, at: int, caption: str, muted: QTextCharFormat) -> None:
    """The picture at ``at`` in a block of its own, its caption below it."""
    block = document.findBlock(at)
    before, rest = cut_at(block.text(), at - block.position())
    rest = rest[1:]  # (without the picture)
    beside = QTextBlockFormat(block.blockFormat())
    beside.setObjectIndex(-1)  # in a list: no point of its own
    if block.textList() is not None:
        beside.setIndent(block.textList().format().indent())
    below = QTextBlockFormat(beside)
    below.setTopMargin(2.0)
    below.setBottomMargin(10.0)
    cursor = QTextCursor(document)
    if rest.strip():
        blank = _BLANK_AFTER.match(rest).end()  # (a line's end is blank, too)
        cursor = _selected(document, at + 1, blank)
        cursor.removeSelectedText()
        cursor.insertBlock(beside)
    if caption.strip():
        cursor.setPosition(at + 1)
        small = QTextCharFormat(muted)
        small.setFontItalic(False)
        small.setProperty(QTextFormat.Property.FontSizeAdjustment, -1)
        cursor.insertBlock(below, small)
        cursor.insertText(" ".join(caption.split()), small)
    if before.strip():
        blank = len(before) - len(before.rstrip())
        cursor = _selected(document, at - blank, blank)
        cursor.removeSelectedText()
        cursor.insertBlock(beside)


def _style_blocks(document: QTextDocument, colors: ThemeTokens) -> None:
    shade, first = QColor(colors.surface_alt), True
    of_qt = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
    code_look = QTextCharFormat()
    code_look.setFontFamilies([_mono_family()])
    code_look.setFontFixedPitch(True)
    for block in _blocks(document):
        look, cursor = block.blockFormat(), QTextCursor(block)
        if _is_code(block):
            look.setNonBreakableLines(False)
            look.setBackground(shade)
            look.setTopMargin(0.0 if block.previous().isValid() and _is_code(block.previous()) else 6.0)
            look.setBottomMargin(0.0 if block.next().isValid() and _is_code(block.next()) else 8.0)
            cursor = _selected(document, block.position(), block.length() - 1)
            cursor.mergeCharFormat(code_look)
        elif look.headingLevel():
            look.setTopMargin(0.0 if first else 16.0 if look.headingLevel() < 3 else 12.0)
            look.setBottomMargin(4.0)
        quoted = look.intProperty(QTextFormat.Property.BlockQuoteLevel)
        if quoted:  # (Qt's margin for it is no wider in a file of 600 dots an inch)
            look.setLeftMargin(0.0)
            look.setRightMargin(0.0)
            look.setIndent(quoted)
        cursor.setBlockFormat(look)
        first = False
        for at, length, piece in list(_pieces(block)):
            change = QTextCharFormat()
            if piece.isAnchor():
                change.setForeground(QColor(colors.on_text))
                change.setFontUnderline(True)
            else:
                if piece.fontUnderline():  # _so_, which is italic elsewhere
                    change.setFontUnderline(False)
                    change.setFontItalic(True)
                if quoted:
                    change.setForeground(QColor(colors.muted))
            if not _is_code(block) and of_qt in (piece.fontFamilies() or []):
                change.merge(code_look)
                change.setBackground(shade)
            if change.propertyCount():
                _selected(document, at, length).mergeCharFormat(change)


def with_picture_lines(cursor: QTextCursor, copied: str) -> str:
    """The text ``copied`` from what ``cursor`` selects, with the line of each
    picture in its place, as under Write."""
    start, end, looks = cursor.selectionStart(), cursor.selectionEnd(), []
    for block in _blocks(cursor.document()):
        looks += [
            look for at, length, look in _pieces(block)
            if look.hasProperty(_NAME) and look.isImageFormat() and start <= at and at + length <= end
        ]
    first, *others = copied.split(_PICTURE)
    if len(others) != len(looks):
        return copied
    for look, after in zip(looks, others):
        caption, name, share = str(look.property(_CAPTION) or ""), str(look.property(_NAME)), int(look.property(_SHARE))
        line = f"![{_typed(caption, name)}]({name}" + (f' "{share}%")' if share else ")")
        first += line + after.removeprefix(f"\n{caption}" if caption else "")
    return first


def _tables(frame) -> Iterator[QTextTable]:
    for child in frame.childFrames():
        if isinstance(child, QTextTable):
            yield child
        yield from _tables(child)


def _style_tables(document: QTextDocument, colors: ThemeTokens) -> None:
    for table in _tables(document.rootFrame()):
        look = table.format()
        look.setBorder(1.0)
        look.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
        look.setBorderBrush(QBrush(QColor(colors.neutral_border)))
        look.setBorderCollapse(True)
        look.setCellSpacing(0.0)
        look.setCellPadding(5.0)
        look.setTopMargin(4.0)
        look.setBottomMargin(10.0)
        look.setHeaderRowCount(1)
        table.setFormat(look)
        for column in range(table.columns()):
            cell = table.cellAt(0, column)
            shaded = cell.format()
            shaded.setBackground(QColor(colors.surface_alt))
            cell.setFormat(shaded)
            bold = QTextCharFormat()
            bold.setFontWeight(QFont.Weight.Bold)
            start = cell.firstCursorPosition().position()
            _selected(document, start, cell.lastCursorPosition().position() - start).mergeCharFormat(bold)
        for row in range(table.rows()):
            for column in range(table.columns()):
                block = table.cellAt(row, column).firstCursorPosition()
                margins = block.blockFormat()
                margins.setTopMargin(0.0)
                margins.setBottomMargin(0.0)
                block.setBlockFormat(margins)


def _narrow_tables(document: QTextDocument) -> None:
    """Tables of many columns in smaller letters: paper cannot be scrolled."""
    for table in _tables(document.rootFrame()):
        columns = table.columns()
        if columns <= WIDE_TABLE:
            continue
        small = QTextCharFormat()
        small.setFontPointSize(max(3.0, TEXT_POINTS * WIDE_TABLE / columns))
        start = table.firstCursorPosition().position()
        _selected(document, start, table.lastCursorPosition().position() - start).mergeCharFormat(small)
        look = table.format()
        look.setCellPadding(max(1.0, 5.0 * WIDE_TABLE / columns))
        table.setFormat(look)


def fit_pictures(
    document: QTextDocument, pictures: Mapping[str, bytes], width: float, *, height: float = 0.0,
    unit: float = 1.0, ratio: float = 0.0,
) -> None:
    """Every picture as wide as it is, or as its text says, and never wider
    than the page (``width``, and ``height`` when it has one). ``unit``: of
    the document, for one of ``width``. ``ratio``: the dots of the screen for
    each, for which the pictures are made; 0: only their sizes, as while the
    window is made wider; -1: with all their dots, for a file."""
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    for block in _blocks(document):
        for at, length, look in list(_pieces(block)):
            if not look.isImageFormat() or not look.hasProperty(_NAME):
                continue
            table = QTextCursor(block).currentTable()
            indent = 24.0 * block.blockFormat().indent()
            room = max(16.0, width / table.columns() - 14.0 if table is not None else width - indent)
            share, aspect = int(look.property(_SHARE)), float(look.property(_ASPECT))
            wide = min(room, width * share / 100.0 if share else float(look.property(_WIDTH)))
            if height:
                wide = min(wide, height / max(aspect, 1e-6))
            wide = max(1.0, wide)
            picture = look.toImageFormat()
            data = pictures[str(look.property(_NAME))]
            if ratio < 0:
                document.drawn[picture.name()] = data
            elif ratio:
                dots = min(max(1, round(wide * ratio)), int(look.property(_DOTS)))
                place = QTextDocument.ResourceType.ImageResource, QUrl(picture.name())
                made = document.resource(*place)
                if made is None or made.width() != dots:
                    image = image_of(data)
                    if dots < image.width():
                        image = image.scaledToWidth(dots, Qt.TransformationMode.SmoothTransformation)
                    document.addResource(*place, image)
            picture.setWidth(wide * unit)
            picture.setHeight(max(1.0, wide * aspect) * unit)
            _selected(document, at, length).setCharFormat(picture)
    cursor.endEditBlock()


# ------------------------------------------------------------------------- PDF
def a4_writer(buffer: QBuffer, title: str) -> QPdfWriter:
    """What writes pages of A4 into ``buffer``, in dots of :data:`PDF_DPI`."""
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    writer = QPdfWriter(buffer)
    writer.setCreator("athina")
    writer.setTitle(title)
    writer.setResolution(PDF_DPI)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0))
    return writer


def pdf_of(title: str, text: str, pictures: Mapping[str, bytes], about: str = "") -> bytes:
    """The notebook on pages of A4, with their numbers. ``about`` stands at
    their foot, after the title."""
    buffer = QBuffer()
    writer = a4_writer(buffer, title)
    dots = PDF_DPI / 25.4  # of the file, for a millimetre
    wide, high = 210.0 - 2 * MARGIN_MM, 297.0 - 2 * MARGIN_MM
    size = QSizeF(int(wide * dots), int(high * dots))
    document = PageDocument()
    font = QFont(font_family())
    font.setPointSizeF(TEXT_POINTS)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    document.setDefaultFont(font)
    document.setDocumentMargin(0.0)
    document.setUseDesignMetrics(True)
    fill(document, with_title(title, text), pictures, LIGHT)
    _narrow_tables(document)
    # (Room for a caption of two lines below a picture as high as the page.)
    unit = QPixmap(1, 1).logicalDpiY() / 96.0
    fit_pictures(document, pictures, wide * MM, height=(high - 16.0) * MM, unit=unit, ratio=-1.0)
    document.documentLayout().setPaintDevice(writer)
    document.setPageSize(size)
    _keep_together(document)
    painter = QPainter(writer)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering)
        context = QAbstractTextDocumentLayout.PaintContext()
        context.palette.setColor(QPalette.ColorRole.Text, QColor(LIGHT.text))
        pages = document.pageCount()
        with_emoji = _blocks_of_pages(document, size.height())
        for page in range(pages):
            if page:
                writer.newPage()
            painter.save()
            painter.translate(MARGIN_MM * dots, MARGIN_MM * dots - page * size.height())
            # (Less a dot: what begins on the next page touches the end of this
            # one, and would be in the text of both.)
            here = QRectF(0.0, page * size.height(), size.width(), size.height() - 1.0)
            painter.setClipRect(here)
            context.clip = here.adjusted(0.0, 1.0, 0.0, 0.0)
            document.documentLayout().draw(painter, context)
            for block in with_emoji.get(page, ()):
                at = document.documentLayout().blockBoundingRect(block).topLeft()
                draw_emoji(painter, block.layout(), at, 0, block.length())  # (the layout does not know how long)
            painter.restore()
            foot(painter, font, f"{title}{f'  ·  {about}' if about else ''}", f"{page + 1} / {pages}", dots)
    finally:
        painter.end()
    return with_whole_words(bytes(buffer.data()))


def _blocks_of_pages(document: QTextDocument, high: float) -> dict[int, list[QTextBlock]]:
    """The blocks on each page that may have an emoji: those with other signs than of English."""
    found: dict[int, list[QTextBlock]] = {}
    for block in _blocks(document):
        if not block.text().isascii():
            place = document.documentLayout().blockBoundingRect(block)
            for page in range(int(place.top() // high), int(place.bottom() // high) + 1):
                found.setdefault(page, []).append(block)
    return found


def draw_emoji(painter: QPainter, layout: QTextLayout, at: QPointF, start: int, length: int) -> None:
    """The emoji in a part of a text that was drawn at ``at``, as small
    pictures: Qt leaves out the letters of a coloured font in a PDF, without a
    word."""
    for run in layout.glyphRuns(start, length):
        place = run.boundingRect().toAlignedRect()
        if "emoji" not in run.rawFont().familyName().casefold() or place.isEmpty():
            continue
        image = QImage(place.size(), QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        small = QPainter(image)
        small.drawGlyphRun(QPointF(-place.topLeft()), run)
        small.end()
        painter.drawImage(at + QPointF(place.topLeft()), image)


def foot(painter: QPainter, font: QFont, left: str, right: str, dots: float) -> None:
    """The line below a page. ``dots``: of the file, for a millimetre."""
    small = QFont(font)
    small.setPointSizeF(8.5)
    painter.setFont(small)
    painter.setPen(QColor(LIGHT.muted))
    line = QRectF(MARGIN_MM * dots, (297.0 - FOOT_MM) * dots, (210.0 - 2 * MARGIN_MM) * dots, 5.0 * dots)
    metrics = QFontMetricsF(small, painter.device())
    left = metrics.elidedText(left, Qt.TextElideMode.ElideRight, line.width() - 15.0 * dots)
    painter.drawText(line, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop), left)
    if not left.isascii():
        text = QTextLayout(left, small, painter.device())
        text.beginLayout()
        text.createLine().setLineWidth(line.width())
        text.endLayout()
        draw_emoji(painter, text, line.topLeft(), 0, _places(left))
    painter.drawText(line, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop), right)


def _keep_together(document: QTextDocument) -> None:
    """A heading goes on the page of what it is about, a picture on that of
    its caption."""
    layout, high = document.documentLayout(), document.pageSize().height()

    def page_of(block: QTextBlock, last: bool = False) -> int:
        lines = block.layout()
        if not lines.lineCount():
            return int(layout.blockBoundingRect(block).top() // high)
        line = lines.lineAt(lines.lineCount() - 1 if last else 0)
        # (From its middle: the lower edge may touch the next page. A line that
        # did not fit on the page of its block's top stands lower in the block.)
        middle = line.y() + line.height() / 2.0
        return int((layout.blockBoundingRect(block).top() + middle) // high)

    block = document.begin()
    while block.isValid():
        after = block.next()
        look = block.blockFormat()
        with_next = look.headingLevel() or (
            block.text() == _PICTURE and next(_pieces(after), None) is not None
            and next(_pieces(after))[2].hasProperty(QTextFormat.Property.FontSizeAdjustment)
        )
        if with_next and after.isValid() and QTextCursor(block).currentTable() is None and page_of(block) != page_of(after):
            look.setPageBreakPolicy(QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore)
            QTextCursor(block).setBlockFormat(look)
        block = after


# -------------------------------------------------------------------- Markdown
def pictures_folder(path: Path) -> Path:
    """Where the pictures of a Markdown file go."""
    return path.with_name(f"{path.stem} pictures")


def markdown_of(title: str, text: str, pictures: Mapping[str, bytes], folder: str) -> str:
    """The text of a Markdown file whose pictures are in ``folder`` beside it.
    Lines end where they end in athina: with the two spaces that say so."""

    def moved(link: re.Match) -> str:
        name = link.group(2)
        return f"{link.group(1)}{quote(folder)}/{quote(name)}" if name in pictures else link.group(0)

    lines = []
    for line, code, goes_on in _lines(with_title(title, text)):
        line = line if code else _LINK_TO_PICTURE.sub(moved, line)
        lines.append(f"{line.rstrip()}  " if goes_on else line)
    return "\n".join(lines).rstrip("\n") + "\n"


def write_markdown(path: Path, title: str, text: str, pictures: Mapping[str, bytes]) -> None:
    """The Markdown file, and the pictures in the folder beside it: all of
    them, or none when one cannot be written."""
    folder = pictures_folder(path)
    made = bool(pictures) and not folder.is_dir()
    if made:
        folder.mkdir()
    try:
        # What is first here takes its place last: the text, once its pictures are there.
        with contextlib.ExitStack() as files:
            beside = files.enter_context(replaced_when_whole(path))
            beside.write_text(markdown_of(title, text, pictures, folder.name), encoding="utf-8", newline="\n")
            for name, data in pictures.items():
                files.enter_context(replaced_when_whole(folder / name)).write_bytes(data)
    except BaseException:
        if made:
            with contextlib.suppress(OSError):
                folder.rmdir()
        raise
