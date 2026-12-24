"""The window of a notebook of the experiment: its text is Markdown, typed
under **Write** and seen as a finished page under **Read**
(:mod:`pyathina.notebook_page`), with pictures that are pasted, dropped or
chosen (:mod:`pyathina.notebook_pictures`).
"""

from __future__ import annotations

import logging
from datetime import datetime
from html import escape
from pathlib import Path

from PyQt6.QtCore import QMimeData, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QImage, QTextCursor
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.cursors import wait_cursor
from pyathina.experiment import ExperimentNotebook, named_pictures
from pyathina.export_dialogs import (
    EXPORT_FOLDER_KEY,
    export_folder,
    file_name,
    in_folder,
    may_export_to,
    source_files_above,
)
from pyathina.notebook_page import (
    PageDocument,
    as_typed,
    fill,
    fit_pictures,
    pdf_of,
    pictures_folder,
    with_picture_lines,
    write_markdown,
)
from pyathina.notebook_pictures import (
    SUFFIXES,
    NotAPicture,
    is_picture,
    new_name,
    picture_files,
    picture_of_file,
    picture_of_image,
    pictures_along,
    put_pictures,
)
from pyathina.settings import app_settings
from pyathina.theme import set_button_role, set_button_state, style_menu_button, tokens
from pyathina.tiff_export import replaced_when_whole
from pyathina.ui_features import say_in_window

LOGGER = logging.getLogger(__name__)

PICTURES_FOLDER_KEY = "notebook/pictures_directory"
HINT = (
    "Write down what you did, what you saw and what it means.\n\n"
    "# Heading\n"
    "- a point of a list\n"
    "**bold**, *italic*, `code`\n"
    "| Sample | T (K) |\n"
    "|---|---|\n"
    "| Co | 300 |\n\n"
    "Paste a picture or a copied graph, or drop its file here. Read shows the finished page."
)


PLAIN_HINT = (
    "Write down what you did, what you saw and what it means.\n\n"
    "Paste a picture or a copied graph, or drop its file here. Read shows the finished page."
)

# (What it is, what one types, what Read makes of it) of the Markdown guide.
GUIDE = (
    ("Headings", "# Heading\n## Smaller heading", "<h3>Heading</h3><h4>Smaller heading</h4>"),
    ("Words", "**bold**, *italic*, `code`", "<b>bold</b>, <i>italic</i>, <code>code</code>"),
    ("List", "- first point\n- second point", "<ul><li>first point</li><li>second point</li></ul>"),
    ("Numbered list", "1. first step\n2. second step", "<ol><li>first step</li><li>second step</li></ol>"),
    (
        "Table",
        "| Edge  | eV    |\n|-------|------:|\n| Fe L3 | 708.0 |",
        "<table border='1' cellspacing='0' cellpadding='3'><tr><th>Edge</th><th>eV</th></tr>"
        "<tr><td>Fe L3</td><td align='right'>708.0</td></tr></table>",
    ),
    ("Link", "[the paper](https://doi.org/)", "<u>the paper</u>"),
    ("Picture", '![Caption](picture-1.png "50%")', "the picture, half as wide as the page, with its caption"),
    ("Lines of code", "```\navg = Average(w)\n```", "<pre>avg = Average(w)</pre>"),
    ("Line across", "---", "a line across the page"),
    ("The sign itself", r"5\*3\*2", "5*3*2"),
)


class MarkdownGuide(QDialog):
    """What to type for a heading, a list, a table ... A click on one puts it
    into the notebook."""

    chosen = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Markdown guide")
        self.page = QTextBrowser()
        self.page.setOpenLinks(False)
        self.page.anchorClicked.connect(lambda url: self.chosen.emit(GUIDE[int(url.path())][1]))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.page)
        self.resize(560, 600)
        self.refresh_look()

    def refresh_look(self) -> None:
        colors = tokens()
        rows = "".join(
            "<tr><td style='white-space: nowrap'>"
            f"<a href='guide:{number}' style='color:{colors.on_text}'>{name}</a></td>"
            f"<td><pre>{escape(typed)}</pre></td><td>{shown}</td></tr>"
            for number, (name, typed, shown) in enumerate(GUIDE)
        )
        self.page.setHtml(
            "<p>Type this under <b>Write</b>. <b>Read</b> shows the finished page. "
            "A click on a name puts the example at the cursor.</p>"
            "<table cellpadding='6' width='100%'><tr><th></th><th align='left'>You type</th>"
            f"<th align='left'>You get</th></tr>{rows}</table>"
            "<p>An empty line begins a new paragraph. <b>Pictures</b>: copy a graph, "
            "an image or a screenshot and paste it, or drop a file.</p>"
        )


class NotebookEditor(QPlainTextEdit):
    """The text as it is typed. Pictures pasted or dropped go to the notebook,
    and a line for each into the text."""

    said = pyqtSignal(str)

    def __init__(self, text: str, pictures: dict[str, bytes], parent=None) -> None:
        super().__init__(text, parent)
        self.pictures = pictures

    def canInsertFromMimeData(self, source: QMimeData) -> bool:  # noqa: N802 (Qt API)
        return source.hasImage() or bool(picture_files(source)) or super().canInsertFromMimeData(source)

    def createMimeDataFromSelection(self) -> QMimeData:  # noqa: N802 (Qt API)
        mime = super().createMimeDataFromSelection()
        put_pictures(mime, named_pictures(self.pictures, mime.text()))
        return mime

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802 (Qt API)
        files = picture_files(source)
        if files:
            self.add_files(files)
        elif is_picture(source):
            self.add_image(QImage(source.imageData()))
        else:
            along = pictures_along(source)
            if along:
                self.textCursor().insertText(self._with_pictures(source.text(), along))
            else:
                super().insertFromMimeData(source)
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
        block, at = cursor.block().text(), cursor.positionInBlock()
        before, after = block[:at], block[at:]
        # On a line of its own, where the next one can be typed or pasted.
        cursor.insertText(f"{chr(10) if before.strip() else ''}![Picture {number}]({name})\n")
        if not after.strip():
            cursor.movePosition(cursor.MoveOperation.EndOfBlock)
        cursor.endEditBlock()
        self.setTextCursor(cursor)
        if word:
            self.said.emit(word)
        return True


class NotebookReader(QTextBrowser):
    """The finished page. It loads nothing by itself, and a link opens in the
    browser when it is clicked."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setDocument(PageDocument(self))
        self.document().setDocumentMargin(14.0)
        self.setOpenLinks(False)
        self.setAccessibleName("The notebook as a finished page")
        self.pictures: dict[str, bytes] = {}
        self._sharp = QTimer(self)
        self._sharp.setSingleShot(True)
        self._sharp.setInterval(120)
        self._sharp.timeout.connect(lambda: self._fit(self.devicePixelRatioF()))

    def loadResource(self, _kind, _name):  # noqa: N802 (Qt API)
        return None

    def createMimeDataFromSelection(self) -> QMimeData:  # noqa: N802 (Qt API)
        mime = super().createMimeDataFromSelection()
        text = with_picture_lines(self.textCursor(), mime.text())
        mime.setText(text)
        put_pictures(mime, named_pictures(self.pictures, text))
        return mime

    def show_text(self, text: str, pictures: dict[str, bytes]) -> None:
        self.pictures = named_pictures(pictures, text)
        self.document().setDefaultFont(self.font())
        fill(self.document(), text, self.pictures, tokens())
        self.moveCursor(QTextCursor.MoveOperation.Start)  # (it went along to the end, and the page with it)
        self._fit(self.devicePixelRatioF())

    def _fit(self, ratio: float) -> None:
        if self.pictures:
            width = self.viewport().width() - 2.0 * self.document().documentMargin()
            fit_pictures(self.document(), self.pictures, max(40.0, width), ratio=ratio)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit(0.0)
        self._sharp.start()


class NotebookWindow(QMainWindow):
    save_requested = pyqtSignal(str, str, str)

    def __init__(
        self,
        notebook: ExperimentNotebook,
        parent=None,
        *,
        read: bool = False,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.notebook_id = str(notebook.notebook_id)
        self._modified_utc = notebook.modified_utc
        self.guide: MarkdownGuide | None = None
        self.resize(720, 600)
        central = QWidget()
        layout = QVBoxLayout(central)
        form = QFormLayout()
        self.title_edit = QLineEdit(notebook.title)
        self.text_edit = NotebookEditor(notebook.text, notebook.pictures)
        self.text_edit.said.connect(lambda message: say_in_window(self, message, 8000))
        self.reader = NotebookReader()
        self.reader.anchorClicked.connect(self._open_link)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.text_edit)
        self.pages.addWidget(self.reader)
        self.timestamp_label = QLabel()
        self.timestamp_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.btn_save = QPushButton("Save notebook")
        self.chk_markdown = QCheckBox("Markdown")
        self.chk_markdown.setToolTip(
            "On: signs such as # and * make headings, lists and bold words.\n"
            "Off: plain text. Read, PDF and Markdown files show it exactly as typed, with its pictures."
        )
        head = QHBoxLayout()
        head.addWidget(self.title_edit, 1)
        head.addWidget(self.chk_markdown)
        form.addRow("Title", head)
        layout.addLayout(form)
        layout.addLayout(self._make_buttons())
        layout.addWidget(self.pages, stretch=1)
        layout.addWidget(self.timestamp_label)
        layout.addWidget(
            self.btn_save,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        self.setCentralWidget(central)
        self.btn_save.clicked.connect(self._emit_save)
        self._show_times(notebook)
        self._update_title()
        self.chk_markdown.setChecked(notebook.markdown)
        self._show_kind()
        self.chk_markdown.toggled.connect(self._show_kind)
        self.set_reading(read)
        self.pages.currentWidget().setFocus()

    def _make_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.btn_write, self.btn_read = QPushButton("Write"), QPushButton("Read")
        self.btn_write.setToolTip("Type the text, as Markdown")
        self.btn_read.setToolTip("See the finished page")
        modes = QButtonGroup(self)
        for button in (self.btn_write, self.btn_read):
            button.setCheckable(True)
            button.setAutoDefault(False)
            modes.addButton(button)
            row.addWidget(button)
        self.btn_write.clicked.connect(lambda: self._change_to(False))
        self.btn_read.clicked.connect(lambda: self._change_to(True))
        row.addStretch()
        self.btn_guide = QPushButton("Guide")
        self.btn_guide.setToolTip("How to write headings, lists, tables and pictures")
        self.btn_guide.setAutoDefault(False)
        self.btn_guide.clicked.connect(self.show_guide)
        set_button_role(self.btn_guide, "neutral")
        row.addWidget(self.btn_guide)
        self.btn_picture = QPushButton("Add Picture…")
        self.btn_picture.setToolTip("Put picture files at the cursor. You can also paste or drop them.")
        self.btn_picture.clicked.connect(self.choose_pictures)
        set_button_role(self.btn_picture, "neutral")
        self.btn_export = QToolButton()
        self.btn_export.setText("Export")
        self.btn_export.setToolTip("Write the notebook as a PDF or Markdown file")
        self.btn_export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.btn_export)
        self.action_pdf = menu.addAction("PDF…")
        self.action_pdf.triggered.connect(lambda: self.export_pdf())
        self.action_markdown = menu.addAction("Markdown…")
        self.action_markdown.triggered.connect(lambda: self.export_markdown())
        self.btn_export.setMenu(menu)
        style_menu_button(self.btn_export)
        row.addWidget(self.btn_picture)
        row.addWidget(self.btn_export)
        return row

    # .......................................................... Write and Read
    @property
    def reading(self) -> bool:
        return self.pages.currentWidget() is self.reader

    def set_reading(self, read: bool) -> None:
        bars = self.text_edit.verticalScrollBar(), self.reader.verticalScrollBar()
        here = bars[self.reading]
        share = here.value() / here.maximum() if here.maximum() else 0.0
        if read:
            self.pages.setCurrentWidget(self.reader)
            self.reader.show_text(self._page_text(), self.text_edit.pictures)
        else:
            self.pages.setCurrentWidget(self.text_edit)
        bars[read].setValue(round(share * bars[read].maximum()))
        self.btn_picture.setEnabled(not read)
        for button, on in ((self.btn_write, not read), (self.btn_read, read)):
            button.setChecked(on)
            set_button_state(button, on)

    def _change_to(self, read: bool) -> None:
        self.set_reading(read)
        self.pages.currentWidget().setFocus()

    @property
    def markdown(self) -> bool:
        return self.chk_markdown.isChecked()

    def _page_text(self) -> str:
        text = self.text_edit.toPlainText()
        return text if self.markdown else as_typed(text, self.text_edit.pictures)

    def _show_kind(self) -> None:
        self.btn_guide.setEnabled(self.markdown)
        if self.guide is not None and not self.markdown:
            self.guide.hide()
        self.text_edit.setPlaceholderText(HINT if self.markdown else PLAIN_HINT)
        self.refresh_look()

    def show_guide(self) -> None:
        if self.guide is None:
            self.guide = MarkdownGuide(self)
            self.guide.chosen.connect(self._put_example)
        self.guide.show()
        self.guide.raise_()

    def _put_example(self, text: str) -> None:
        """An example of the guide at the cursor; what takes whole lines on lines of its own."""
        self.set_reading(False)
        cursor = self.text_edit.textCursor()
        if "\n" in text or text.startswith(("!", "-")):
            before = cursor.block().text()[:cursor.positionInBlock()]
            text = ("\n\n" if before.strip() else "") + text + "\n"
        cursor.insertText(text)
        self.text_edit.setTextCursor(cursor)
        self.activateWindow()
        self.text_edit.setFocus()

    def refresh_look(self) -> None:
        """Light or dark: the page has colors of its own."""
        if self.guide is not None:
            self.guide.refresh_look()
        if self.reading:
            place = self.reader.verticalScrollBar().value()
            self.reader.show_text(self._page_text(), self.text_edit.pictures)
            self.reader.verticalScrollBar().setValue(place)

    def _open_link(self, url: QUrl) -> None:
        if url.scheme().lower() in ("http", "https", "mailto"):
            if not QDesktopServices.openUrl(url):
                say_in_window(self, f"{url.toString()} could not be opened.")
        else:
            say_in_window(self, f"Not opened: {url.toString()} is no address of the web.")

    # ............................................................... pictures
    def choose_pictures(self) -> None:
        folder = str(app_settings().value(PICTURES_FOLDER_KEY, "") or "")
        paths, _filter = QFileDialog.getOpenFileNames(
            self, "Add Picture", folder or str(Path.home()),
            f"Pictures ({' '.join(f'*{suffix}' for suffix in SUFFIXES)})",
        )
        if paths:
            app_settings().setValue(PICTURES_FOLDER_KEY, str(Path(paths[0]).parent))
            self.text_edit.add_files([Path(path) for path in paths])
            self.text_edit.setFocus()

    # ................................................................. export
    def _export_to(self, kind: str, suffix: str) -> Path | None:
        """The file to write, once the user has chosen it."""
        folder = export_folder()
        offered = folder / f"{file_name(self.title_edit.text(), 'notebook')}{suffix}"
        path, _filter = QFileDialog.getSaveFileName(
            self, f"Export notebook as {kind}", str(offered), f"{kind} files (*{suffix})"
        )
        if not path:
            return None
        asked = destination = Path(path).expanduser()
        if asked.suffix.lower() != suffix:
            destination = asked.with_name(asked.name + suffix)
        return destination if may_export_to(self, destination, source_files_above(self), asked=asked) else None

    def _export(self, path: Path, write) -> bool:
        offered = export_folder()
        QApplication.setOverrideCursor(wait_cursor())
        try:
            write()
        except Exception as error:  # noqa: BLE001 - told to the user
            LOGGER.exception("Export of a notebook failed")
            QApplication.restoreOverrideCursor()
            why = getattr(error, "strerror", None) or error
            QMessageBox.warning(
                self, "Export notebook", f"{path.name} could not be written in {path.parent}: {why}."
            )
            return False
        QApplication.restoreOverrideCursor()
        app_settings().setValue(EXPORT_FOLDER_KEY, str(path.parent))
        say_in_window(self, f"Exported {path.name}{in_folder(path, offered)}.")
        return True

    def export_pdf(self) -> bool:
        path = self._export_to("PDF", ".pdf")
        if path is None:
            return False

        def write() -> None:
            title, about = self.title_edit.text().strip() or "Notebook", f"last changed {self._last_changed()}"
            data = pdf_of(title, self._page_text(), self.text_edit.pictures, about)
            with replaced_when_whole(path) as beside:
                beside.write_bytes(data)

        return self._export(path, write)

    def export_markdown(self) -> bool:
        path = self._export_to("Markdown", ".md")
        if path is None:
            return False
        title, text = self.title_edit.text(), self._page_text()
        pictures = named_pictures(self.text_edit.pictures, text)
        folder = pictures_folder(path)
        there = [name for name in pictures if (folder / name).exists()]
        if there and QMessageBox.question(
            self, "Replace pictures",
            f"The folder {folder.name} already holds {', '.join(there[:5])}{' …' if len(there) > 5 else ''}. "
            "Replace them with the pictures of this notebook?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Yes:
            return False
        return self._export(path, lambda: write_markdown(path, title.strip() or "Notebook", text, pictures))

    def _last_changed(self) -> str:
        try:
            day = datetime.fromisoformat(self._modified_utc).astimezone()
        except ValueError:
            day = datetime.now()
        return f"{day:%Y-%m-%d}"

    # ................................................................ as kept
    def _update_title(self) -> None:
        self.setWindowTitle(f"Notebook - {self.title_edit.text().strip()}")

    def _show_times(self, notebook: ExperimentNotebook) -> None:
        self._modified_utc = notebook.modified_utc
        self.timestamp_label.setText(
            f"Created: {notebook.created_utc}\n"
            f"Last modified: {notebook.modified_utc}"
        )

    def _emit_save(self) -> None:
        self.save_requested.emit(
            self.notebook_id,
            self.title_edit.text(),
            self.text_edit.toPlainText(),
        )

    def update_notebook(self, notebook: ExperimentNotebook) -> None:
        self.title_edit.setText(notebook.title)
        self._show_times(notebook)
        self._update_title()

    def editor_values(self) -> tuple[str, str]:
        return self.title_edit.text(), self.text_edit.toPlainText()
