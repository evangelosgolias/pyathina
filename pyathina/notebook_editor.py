"""The text of a notebook as it is typed, with its pictures where they stand.

A picture is one sign of the document, which keeps the part of the text it
stands for, ``![Picture 1](picture-1.png "50%")``, letter by letter.
:func:`insert_text` puts a text into the document and :func:`text_of` takes it
out again, the same one. Everything else is plain text: no styles.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from pathlib import Path

from PyQt6.QtCore import QMimeData, QObject, QPointF, QRectF, QSizeF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QIntValidator,
    QKeySequence,
    QPalette,
    QPixmap,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextObjectInterface,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QTextEdit,
)

from pyathina.cursors import wait_cursor
from pyathina.experiment import named_pictures
from pyathina.notebook_page import changed_line, cut_at, picture_line, picture_lines
from pyathina.notebook_pictures import (
    NotAPicture,
    image_of,
    is_picture,
    new_name,
    picture_files,
    picture_of_file,
    picture_of_image,
    pictures_along,
    put_pictures,
    size_of,
)
from pyathina.settings import app_settings
from pyathina.theme import tokens

PICTURES_AS_TEXT_KEY = "notebook/pictures_as_text"

_PICTURE = "\ufffc"
_PICTURE_TYPE = QTextFormat.ObjectTypes.UserObject.value + 1
_LINE = QTextFormat.Property.UserProperty + 1  # what the sign of a picture stands for
_AS_IT_IS = QTextFormat.Property.UserProperty + 2  # a sign that would be a space or a new line when typed
_LINE_END = QTextFormat.Property.UserProperty + 3  # of a block that ends otherwise than with "\n"

_ALL = QTextCursor.SelectionType.Document
_KEEP = QTextCursor.MoveMode.KeepAnchor
# What Qt takes for the end of a block, or gives back as another sign.
_NOT_PLAIN = re.compile("(\r\n|[\r\u2029\ufdd0\ufdd1\xa0\u2028])")
_HELD = re.compile("[\ufffc\xa0\u2028]")
_ORDER_MARKS = ("\ufeff", "\ufffe")
_HELD_OR_END = re.compile("[\ufffc\xa0\u2028\u2029]")

CAPTION_GAP = 2.0
SHARP_AFTER_MS = 120
DOTS_KEPT = 25_000_000  # of the pictures drawn last: 100 MB


# --------------------------------------------------- the text and the document
def insert_text(cursor: QTextCursor, text: str, pictures: Mapping[str, bytes], *, exactly: bool = False) -> None:
    """Put ``text`` in the place of what ``cursor`` selects, each line of one
    of ``pictures`` as the picture. ``exactly``: also the ends of lines and the
    spaces of other programs stay as they are, as in a notebook that is opened;
    otherwise they become plain ones."""
    cursor.beginEditBlock()
    cursor.removeSelectedText()
    done = 0
    for place in _seen_lines(text, pictures):
        _insert_plain(cursor, text[done : place.start()], exactly)
        cursor.insertText(_PICTURE, _look_of(place.group(0)))
        done = place.end()
    _insert_plain(cursor, text[done:], exactly)
    cursor.endEditBlock()


def _seen_lines(text: str, pictures: Mapping[str, bytes]) -> Iterator[re.Match]:
    """The lines of ``pictures`` in ``text``, without those of a picture that cannot be read."""
    return (place for place in picture_lines(text, pictures) if size_of(pictures[place.group(2)])[0])


def _look_of(line: str) -> QTextCharFormat:
    look = QTextCharFormat()
    look.setObjectType(_PICTURE_TYPE)
    look.setProperty(_LINE, line)
    return look


def _insert_whole(cursor: QTextCursor, text: str, look: QTextCharFormat) -> None:
    """Also the sign U+FEFF at its beginning (as of a file of Windows), which
    Qt takes for a mark of how a text is written, and leaves out."""
    if text[:1] not in _ORDER_MARKS:
        cursor.insertText(text, look)
        return
    at = cursor.position()
    cursor.insertText(f"-{text}", look)
    first = QTextCursor(cursor.document())
    first.setPosition(at)
    first.setPosition(at + 1, _KEEP)
    first.removeSelectedText()


def _insert_plain(cursor: QTextCursor, text: str, exactly: bool) -> None:
    plain, as_it_is = QTextCharFormat(), QTextCharFormat()
    if not exactly:
        _insert_whole(cursor, text, plain)
        return
    as_it_is.setProperty(_AS_IT_IS, True)
    for index, part in enumerate(_NOT_PLAIN.split(text)):
        if index % 2 == 0:
            _insert_whole(cursor, part, plain)
        elif part in "\xa0\u2028":
            cursor.insertText(part, as_it_is)
        else:
            ends = QTextBlockFormat()
            ends.setProperty(_LINE_END, part)
            cursor.setBlockFormat(ends)
            cursor.insertBlock(QTextBlockFormat())


def text_of(cursor: QTextCursor) -> str:
    """The text of what ``cursor`` selects."""
    document, raw = cursor.document(), cursor.selectedText()
    other_ends = any(look.hasProperty(_LINE_END) for look in document.allFormats())
    parts, done, reader = [], 0, QTextCursor(document)
    for sign, at in _found(_HELD_OR_END if other_ends else _HELD, raw, cursor.selectionStart()):
        parts.append(raw[done : sign.start()].replace("\u2029", "\n"))
        parts.append(_meant(sign.group(), reader, at))
        done = sign.end()
    parts.append(raw[done:].replace("\u2029", "\n"))
    return "".join(parts)


def _found(pattern: re.Pattern, raw: str, start: int) -> Iterator[tuple[re.Match, int]]:
    """Each match, and where it begins in the document, for which an emoji is two signs."""
    done = 0
    for match in pattern.finditer(raw):
        start += len(raw[done : match.start()].encode("utf-16-le", "surrogatepass")) // 2
        done = match.start()
        yield match, start


def _meant(sign: str, reader: QTextCursor, at: int) -> str:
    if sign == "\u2029":
        ends = reader.document().findBlock(at).blockFormat()
        return ends.property(_LINE_END) if ends.hasProperty(_LINE_END) else "\n"
    reader.setPosition(at + 1)
    look = reader.charFormat()
    if sign == _PICTURE:
        return look.property(_LINE) if look.objectType() == _PICTURE_TYPE else sign
    if look.hasProperty(_AS_IT_IS):
        return sign
    return " " if sign == "\xa0" else "\n"


# ---------------------------------------------------------------- the pictures
class _Pictures(QObject, QTextObjectInterface):
    """Draws the pictures of an editor, as wide as its text at most, and their
    captions. Their size is asked for whenever the text is laid out."""

    def __init__(self, editor: NotebookEditor) -> None:
        super().__init__(editor)
        self.editor = editor
        self._sizes: dict[str, tuple[int, int, float]] = {}
        self._drawn: OrderedDict[tuple[str, int], QPixmap] = OrderedDict()

    def _shape(self, line: str) -> tuple[QSizeF, QSizeF, str, QFont]:
        """The size of the picture and of its caption, the caption and its font."""
        document, shown = self.editor.document(), picture_line(line)
        if shown.name not in self._sizes:
            self._sizes[shown.name] = size_of(self.editor.pictures[shown.name])
        width, height, own = self._sizes[shown.name]
        page = max(40.0, document.textWidth() - 2.0 * document.documentMargin() - 1.0)
        wide = max(1.0, min(page, page * shown.share / 100.0 if shown.share else own))
        font, caption = QFont(document.defaultFont()), QSizeF()
        font.setPointSizeF(max(6.0, 0.85 * font.pointSizeF()))
        if shown.caption:
            room = QRectF(0.0, 0.0, page, 1e5)
            caption = QFontMetricsF(font).boundingRect(room, int(Qt.TextFlag.TextWordWrap), shown.caption).size()
        return QSizeF(wide, max(1.0, wide * height / width)), caption, shown.caption, font

    def intrinsicSize(self, _document, _position, look) -> QSizeF:  # noqa: N802 (Qt API)
        picture, caption, words, _font = self._shape(look.property(_LINE))
        below = CAPTION_GAP + caption.height() if words else 0.0
        page = self.editor.document().textWidth() - 2.0 * self.editor.document().documentMargin() - 1.0
        return QSizeF(min(max(40.0, page), max(picture.width(), caption.width() + 1.0)), picture.height() + below)

    def drawObject(self, painter, rect, _document, position, look) -> None:  # noqa: N802 (Qt API)
        line = look.property(_LINE)
        picture, _caption, words, font = self._shape(line)
        place = QRectF(rect.topLeft(), picture)
        made = self._made(line, picture.width() * painter.device().devicePixelRatioF())
        painter.save()
        if made.isNull():
            painter.setPen(QColor(tokens().muted))
            painter.drawRect(place)
        else:
            painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(place, made, QRectF(made.rect()))
        chosen = self.editor.textCursor()  # (Qt tints what is selected)
        selected = chosen.selectionStart() <= position < chosen.selectionEnd()
        painter.setFont(font)
        painter.setPen(
            self.editor.palette().color(QPalette.ColorRole.HighlightedText) if selected else QColor(tokens().muted)
        )
        below = QRectF(rect.left(), place.bottom() + CAPTION_GAP, rect.width(), rect.bottom() - place.bottom())
        painter.drawText(below, int(Qt.TextFlag.TextWordWrap), words)
        painter.restore()

    def _made(self, line: str, dots: float) -> QPixmap:
        """The picture for the screen; while the window is made wider, the one there is."""
        shown = picture_line(line)
        key = shown.name, shown.share
        dots = min(max(1, round(dots)), self._sizes[shown.name][0])
        made = self._drawn.get(key)
        if made is None or (made.width() != dots and not self.editor.being_resized and not made.isNull()):
            image = image_of(self.editor.pictures[shown.name])
            if dots < image.width():
                image = image.scaledToWidth(dots, Qt.TransformationMode.SmoothTransformation)
            made = self._drawn[key] = QPixmap.fromImage(image)
        self._drawn.move_to_end(key)
        while len(self._drawn) > 1 and sum(one.width() * one.height() for one in self._drawn.values()) > DOTS_KEPT:
            self._drawn.popitem(last=False)
        return made


class PictureDialog(QDialog):
    """The caption and the width of a picture."""

    def __init__(self, line: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Caption and Width")
        self._line, now = line, picture_line(line)
        self.edit_caption = QLineEdit(now.caption)
        self.edit_width = QLineEdit(str(now.share or ""))
        self.edit_width.setValidator(QIntValidator(1, 100, self))
        self.edit_width.setMaximumWidth(60)
        self.edit_width.setToolTip("From 1 to 100. Empty: the picture has its own size.")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        width = QHBoxLayout()
        width.addWidget(self.edit_width)
        width.addWidget(QLabel("% of the page (empty: its own size)"), 1)
        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.addRow("Caption", self.edit_caption)
        form.addRow("Width", width)
        form.addRow(self.buttons)
        self.edit_width.textChanged.connect(self._check)
        self.edit_caption.setMinimumWidth(300)

    def _check(self) -> None:
        good = not self.edit_width.text() or self.edit_width.hasAcceptableInput()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(good)

    def line(self) -> str:
        caption = " ".join(self.edit_caption.text().split())
        return changed_line(self._line, caption, int(self.edit_width.text() or 0))


# ------------------------------------------------------------------ the editor
class NotebookEditor(QTextEdit):
    """The text as it is typed. Pictures pasted or dropped go to the notebook,
    and a line for each into the text, which is seen as the picture."""

    said = pyqtSignal(str)

    def __init__(self, text: str, pictures: dict[str, bytes], parent=None) -> None:
        super().__init__(parent)
        self.setAcceptRichText(False)
        self.pictures = pictures
        self._as_text = bool(app_settings().value(PICTURES_AS_TEXT_KEY, False, type=bool))
        self._pressed: QPointF | None = None  # on a picture
        # Where the text was typed since its new lines were looked at.
        self._typed: tuple[QTextCursor, QTextCursor] | None = None
        self._look_later = QTimer(self, singleShot=True, interval=0)
        self._look_later.timeout.connect(self._show_typed_pictures)
        self._resized = QTimer(self, singleShot=True, interval=SHARP_AFTER_MS)
        self._resized.timeout.connect(self.viewport().update)
        self._drawer = _Pictures(self)
        self.document().documentLayout().registerHandler(_PICTURE_TYPE, self._drawer)
        self.setPlainText(text)
        self.document().contentsChange.connect(self._note_typed)
        self.cursorPositionChanged.connect(self._look_later.start)

    # ............................................................... the text
    def toPlainText(self) -> str:  # noqa: N802 (Qt API)
        """The text of the notebook, with the lines of its pictures."""
        return text_of(self._selected(0))

    def setPlainText(self, text: str) -> None:  # noqa: N802 (Qt API)
        document = self.document()
        document.setUndoRedoEnabled(False)
        cursor = QTextCursor(document)
        cursor.select(_ALL)
        cursor.setBlockFormat(QTextBlockFormat())
        insert_text(cursor, text, self._shown_pictures(), exactly=True)
        document.setUndoRedoEnabled(True)
        self._typed = None
        self.moveCursor(QTextCursor.MoveOperation.Start)

    def insert(self, text: str) -> None:
        """Text at the cursor, as when it is pasted."""
        cursor = self.textCursor()
        insert_text(cursor, text, self._shown_pictures())
        self.setTextCursor(cursor)

    def _shown_pictures(self) -> dict[str, bytes]:
        return {} if self._as_text else self.pictures

    def _selected(self, start: int, end: int | None = None) -> QTextCursor:
        cursor = QTextCursor(self.document())
        if end is None:
            cursor.select(_ALL)
        else:
            cursor.setPosition(start)
            cursor.setPosition(end, _KEEP)
        return cursor

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        """The two keys of a new line by hand. Qt clears the looks first: on an empty line that
        ends with "\\r\\n" Return did nothing, and Undo gave a picture back as an empty sign."""
        cursor = self.textCursor()
        if event.matches(QKeySequence.StandardKey.InsertParagraphSeparator):
            cursor.insertBlock()
        elif event.matches(QKeySequence.StandardKey.InsertLineSeparator):
            cursor.insertText("\u2028", QTextCharFormat())
        else:
            super().keyPressEvent(event)
            return
        self.setTextCursor(cursor)

    # ................................................. lines typed by hand
    def _note_typed(self, at: int, _removed: int, added: int) -> None:
        last = self.document().characterCount() - 1
        begin, end = (self._selected(place, place) for place in (min(at, last), min(at + added, last)))
        if self._typed is not None:
            begin, end = min(begin, self._typed[0]), max(end, self._typed[1])
        self._typed = begin, end
        self._look_later.start()

    def _show_typed_pictures(self) -> None:
        """The lines of pictures that were typed, once the cursor has left them.
        It belongs to the step of Undo before it. Not after Undo: Redo would be lost."""
        if self._typed is None or self.document().isRedoAvailable():
            return
        here = self.textCursor().block()
        begin, end = self._typed
        self._change(begin.block(), end.block(), self._as_text, but=here)
        within = begin.position() < here.position() + here.length() and here.position() <= end.position()
        cursor = self.textCursor()
        self._typed = (cursor, QTextCursor(cursor)) if within else None

    def show_all_pictures(self) -> None:
        """Also the line in which the cursor is, as when one comes back from Read."""
        if not self.document().isRedoAvailable():
            self._change(self.document().begin(), self.document().lastBlock(), self._as_text)

    def show_pictures_as_text(self, on: bool) -> None:
        if on != self._as_text:
            self._as_text = on
            self._change(self.document().begin(), self.document().lastBlock(), on, joined=False)

    def _change(self, first, last, to_text: bool, *, but=None, joined: bool = True) -> None:
        """From ``first`` to ``last`` block: each picture as its line, or each line as its picture."""
        places = []
        block = first
        while block.isValid() and block.position() <= last.position():
            text = block.text()
            if block != but and to_text and _PICTURE in text:
                for _sign, at in _found(_HELD, text, block.position()):
                    line = text_of(self._selected(at, at + 1))
                    if len(line) > 1:
                        places.append((at, at + 1, line))
            elif block != but and not to_text and "](" in text:
                places += self._lines_in(text, block.position())
            block = block.next()
        if not places:
            return
        cursor = QTextCursor(self.document())
        if joined:
            cursor.joinPreviousEditBlock()
        else:
            cursor.beginEditBlock()
        for start, end, line in reversed(places):
            insert_text(self._selected(start, end), line, {} if to_text else self.pictures, exactly=True)
        cursor.endEditBlock()

    def _lines_in(self, text: str, start: int) -> Iterator[tuple[int, int, str]]:
        for place in _seen_lines(text, self.pictures):
            if _PICTURE not in place.group(0):
                at = start + len(text[: place.start()].encode("utf-16-le", "surrogatepass")) // 2
                end = at + len(place.group(0).encode("utf-16-le", "surrogatepass")) // 2
                yield at, end, text_of(self._selected(at, end))

    # .............................................. the clipboard and dropping
    def canInsertFromMimeData(self, source: QMimeData) -> bool:  # noqa: N802 (Qt API)
        return source.hasImage() or bool(picture_files(source)) or super().canInsertFromMimeData(source)

    def createMimeDataFromSelection(self) -> QMimeData:  # noqa: N802 (Qt API)
        mime, text = QMimeData(), text_of(self.textCursor())
        mime.setText(text)
        put_pictures(mime, named_pictures(self.pictures, text))
        return mime

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802 (Qt API)
        files = picture_files(source)
        if files:
            self.add_files(files)
        elif is_picture(source):
            self.add_image(QImage(source.imageData()))
        elif source.hasText():
            self.insert(self._with_pictures(source.text(), pictures_along(source)))
        self.ensureCursorVisible()

    def _with_pictures(self, text: str, along: dict[str, bytes]) -> str:
        """Text of a notebook, and its pictures; one whose name another
        picture has here gets a new one, in the text too."""
        renamed = {}
        for name, data in along.items():
            if self.pictures.get(name, data) != data:
                renamed[name], _number = new_name(
                    [*self.pictures, *along, *renamed.values()], self.toPlainText(), Path(name).suffix
                )
            self.pictures[renamed.get(name, name)] = data
        for name, other in renamed.items():
            text = text.replace(name, other)
        return text

    def add_image(self, image: QImage) -> bool:
        """An image of the clipboard, at the cursor."""
        return self._add(lambda: picture_of_image(image))

    def add_files(self, paths: list[Path]) -> None:
        for path in paths:
            self._add(lambda path=path: picture_of_file(path))

    def _add(self, picture) -> bool:
        QApplication.setOverrideCursor(wait_cursor())
        try:
            data, suffix, word = picture()
        except NotAPicture as error:
            self.said.emit(str(error))
            return False
        finally:
            QApplication.restoreOverrideCursor()
        name, number = new_name(self.pictures, self.toPlainText(), suffix)
        self.pictures[name] = data
        cursor = self.textCursor()
        cursor.beginEditBlock()
        cursor.removeSelectedText()
        before, after = cut_at(cursor.block().text(), cursor.positionInBlock())
        # On a line of its own, where the next one can be typed or pasted.
        line = f"{chr(10) if before.strip() else ''}![Picture {number}]({name})\n"
        insert_text(cursor, line, self._shown_pictures())
        if not after.strip():
            cursor.movePosition(cursor.MoveOperation.EndOfBlock)
        cursor.endEditBlock()
        self.setTextCursor(cursor)
        if word:
            self.said.emit(word)
        return True

    # ........................................................ a picture chosen
    def picture_at(self, point: QPointF) -> int | None:
        """Where in the document the picture is that is seen at ``point`` of the view."""
        bars = self.horizontalScrollBar().value(), self.verticalScrollBar().value()
        point = QPointF(point.x() + bars[0], point.y() + bars[1])
        layout = self.document().documentLayout()
        near = layout.hitTest(point, Qt.HitTestAccuracy.FuzzyHit)
        for at in (near, near - 1):
            line = self._line_at(at)
            if line is None:
                continue
            block = self.document().findBlock(at)
            lines, inside = block.layout(), at - block.position()
            row = lines.lineForTextPosition(inside)
            corner = layout.blockBoundingRect(block).topLeft()
            size = self._drawer.intrinsicSize(None, at, _look_of(line))
            left, bottom = corner.x() + row.cursorToX(inside)[0], corner.y() + row.y() + row.ascent()
            if QRectF(QPointF(left, bottom - size.height()), size).contains(point):
                return at
        return None

    def _line_at(self, at: int) -> str | None:
        """The line of the picture at ``at``, if there is one."""
        if not 0 <= at < self.document().characterCount() - 1 or self.document().characterAt(at) != _PICTURE:
            return None
        line = text_of(self._selected(at, at + 1))
        return line if len(line) > 1 else None

    def _choose(self, at: int) -> None:
        self.setTextCursor(self._selected(at, at + 1))

    def change_picture(self, at: int) -> None:
        """Ask for the caption and the width of the picture at ``at``."""
        self._choose(at)
        line = self._line_at(at)
        dialog = PictureDialog(line, self.window())
        accepted, now = dialog.exec() == QDialog.DialogCode.Accepted, dialog.line()
        dialog.deleteLater()
        if accepted and now != line:
            insert_text(self._selected(at, at + 1), now, self.pictures)
            self._choose(at)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().mousePressEvent(event)
        plain = event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier
        at = self.picture_at(event.position()) if plain else None
        self._pressed = event.position() if at is not None else None
        # (In what is selected, a drag may begin.)
        if at is not None and not self.textCursor().selectionStart() <= at < self.textCursor().selectionEnd():
            self._choose(at)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._pressed is not None:
            moved = (event.position() - self._pressed).manhattanLength()
            if event.buttons() and moved >= QApplication.startDragDistance():
                self._pressed = None
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().mouseReleaseEvent(event)
        at = self.picture_at(self._pressed) if self._pressed is not None else None
        self._pressed = None
        if at is not None:
            self._choose(at)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt API)
        at = self.picture_at(event.position()) if event.button() == Qt.MouseButton.LeftButton else None
        if at is None:
            super().mouseDoubleClickEvent(event)
        else:
            self.change_picture(at)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt API)
        menu = self.menu_at(event.pos(), with_keys=event.reason() == event.Reason.Keyboard)
        menu.exec(event.globalPos())
        menu.deleteLater()

    def menu_at(self, point, *, with_keys: bool = False):
        """The menu of a right-click at ``point``; opened with a key, of what is selected."""
        cursor = self.textCursor()
        if with_keys:
            at = cursor.selectionStart() if cursor.selectionEnd() - cursor.selectionStart() == 1 else -1
            at = at if self._line_at(at) is not None else None
        else:
            at = self.picture_at(QPointF(point))
            if at is not None and not cursor.selectionStart() <= at < cursor.selectionEnd():
                self._choose(at)
        menu = self.createStandardContextMenu()
        menu.addSeparator()
        if at is not None:
            menu.addAction("Caption and Width…").triggered.connect(lambda: self.change_picture(at))
        as_text = menu.addAction("Show Pictures as Text")
        as_text.setCheckable(True)
        as_text.setChecked(self._as_text)
        as_text.triggered.connect(show_pictures_as_text)
        return menu

    # .............................................................. the window
    @property
    def being_resized(self) -> bool:
        return self._resized.isActive()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._resized.start()
        super().resizeEvent(event)


def show_pictures_as_text(on: bool) -> None:
    """In all notebooks, also those opened later."""
    app_settings().setValue(PICTURES_AS_TEXT_KEY, on)
    for widget in QApplication.allWidgets():
        if isinstance(widget, NotebookEditor):
            widget.show_pictures_as_text(on)
