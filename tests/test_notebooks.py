"""Notebooks: Markdown under Write and Read, pictures, their place in the
experiment and its file, and the export as PDF and Markdown."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import numpy as np
from PyQt6.QtCore import QMimeData, QPoint, QPointF, QSize, Qt, QUrl
from PyQt6.QtGui import QColor, QColorSpace, QDropEvent, QImage, QKeyEvent, QPainter, QTextCursor, QTextDocument
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QLineEdit, QMessageBox, QPlainTextEdit

from pyathina import notebook_editor, notebook_page, notebook_window
from pyathina.browser_items import _SIZE_COLUMN
from pyathina.experiment import NOTEBOOK_PICTURES_METADATA_KEY, Experiment, named_pictures
from pyathina.models import ImageStack
from pyathina.notebook_editor import NotebookEditor, PictureDialog, show_pictures_as_text
from pyathina.notebook_page import (
    PageDocument,
    as_typed,
    changed_line,
    fill,
    markdown_of,
    pdf_of,
    picture_line,
    with_title,
    write_markdown,
)
from pyathina.notebook_pictures import (
    LONGEST_SIDE,
    image_of,
    is_picture,
    picture_of_file,
    picture_of_image,
    shown_width,
    size_of,
)
from pyathina.notebook_window import GUIDE, NotebookWindow
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.theme import DARK, LIGHT, tokens
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def picture(width: int = 60, height: int = 40, color: str = "red") -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    return image


def png(*args) -> bytes:
    return picture_of_image(picture(*args))[0]


def clipboard(image: QImage | None = None, text: str = "", html: str = "", files: tuple = ()) -> QMimeData:
    mime = QMimeData()
    if image is not None:
        mime.setImageData(image)
    if text:
        mime.setText(text)
    if html:
        mime.setHtml(html)
    if files:
        mime.setUrls([QUrl.fromLocalFile(str(path)) for path in files])
    return mime


def page(text: str, pictures: dict | None = None, colors=LIGHT) -> PageDocument:
    document = PageDocument()
    fill(document, text, pictures or {}, colors)
    return document


def lines(document: QTextDocument) -> list[str]:
    """The lines a reader sees, without the empty ones."""
    return [line for line in re.split("[\n\u2028]", document.toPlainText()) if line.strip()]


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_plain_notes_keep_their_lines(self) -> None:
        text = "T = 300 K\nB = 0.1 T  \n- first\n  goes on\n- second\n\nend\\\nof it\n2. no list"
        shown = page(text)
        self.assertEqual(
            lines(shown), ["T = 300 K", "B = 0.1 T", "first", "goes on", "second", "end", "of it", "2. no list"]
        )
        self.assertNotIn("\ue000", shown.toPlainText())

    def test_nothing_of_the_text_is_lost_or_taken_for_html(self) -> None:
        self.assertEqual(lines(page("---\nSample: Co\n---\nrest"))[0], "Sample: Co")
        self.assertIn("a <b>bold</b> x < 2", page("a <b>bold</b> x < 2").toPlainText())
        self.assertEqual(lines(page("one\r\ntwo\rthree")), ["one", "two", "three"])

    def test_the_same_picture_twice(self) -> None:
        for between in ("", " ", "\n", " and "):
            shown = page(f"a ![P](picture-1.png){between}![P](picture-1.png) b", {"picture-1.png": png()})
            self.assertEqual(shown.toPlainText().count("\ufffc"), 2)
            self.assertEqual(lines(shown).count("P"), 2, lines(shown))
            self.assertNotIn("\ue000", shown.toPlainText())

    def test_what_markdown_knows(self) -> None:
        shown = page("# Title\nwith _it_ and **bold**\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\nx = 1\n  y = 2\n```\n")
        block = shown.begin()
        self.assertEqual((block.text(), block.blockFormat().headingLevel()), ("Title", 1))
        self.assertEqual(len(shown.rootFrame().childFrames()), 1)
        self.assertIn("x = 1\n  y = 2", shown.toPlainText())
        look = {}
        piece = block.next().begin()
        while not piece.atEnd():
            look[piece.fragment().text()] = piece.fragment().charFormat()
            piece += 1
        self.assertTrue(look["it"].fontItalic())
        self.assertFalse(look["it"].fontUnderline())
        self.assertGreater(look["bold"].fontWeight(), 500)

    def test_a_table_right_after_text(self) -> None:
        text = "Edges:\n| a | b |\n|---|---|\n| 1 | 2 |\nafter it"
        shown = page(text)
        [table] = shown.rootFrame().childFrames()
        self.assertEqual((table.rows(), table.columns()), (2, 2))
        self.assertEqual(lines(shown), ["Edges:", "a", "b", "1", "2", "after it"])
        self.assertEqual(
            markdown_of("Log", f"# T\n{text}", {}, ""),
            "# T\nEdges:\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nafter it\n",
        )

    def test_a_picture_has_its_caption_and_its_line(self) -> None:
        held = {"picture-1.png": png()}
        self.assertEqual(
            lines(page("before\n![The *Co* film](picture-1.png)\nafter", held)), ["before", "\ufffc", "The Co film", "after"]
        )
        self.assertEqual(lines(page("- point ![](picture-1.png) more\n- next", held)), ["point", "\ufffc", "more", "next"])

    def test_a_line_with_an_emoji_keeps_its_letters(self) -> None:
        # A place in a document counts an emoji twice: each cost its line a letter,
        # and the picture below two of them was gone.
        held = {"picture-1.png": png()}
        for text, seen in (
            ("Beam is back \U0001f600 at 708 eV\nnext line", ["Beam is back \U0001f600 at 708 eV", "next line"]),
            ("\U0001f600\U0001f600 Fe done\nCo next\nNi last", ["\U0001f600\U0001f600 Fe done", "Co next", "Ni last"]),
            (
                "\U0001f44d good \U0001f44d scan 12\n![Picture 1](picture-1.png)\nafter",
                ["\U0001f44d good \U0001f44d scan 12", "\ufffc", "Picture 1", "after"],
            ),
            (
                "see \U0001f600\U0001f600 ![Picture 1](picture-1.png) the domains \U0001f600\nend",
                ["see \U0001f600\U0001f600", "\ufffc", "Picture 1", "the domains \U0001f600", "end"],
            ),
        ):
            for typed in (text, as_typed(text, held)):
                shown = page(typed, held)
                self.assertEqual(lines(shown), seen)
                self.assertNotIn("\ue000", shown.toPlainText())

    def test_the_mark_of_a_file_hides_no_heading(self) -> None:
        # The editor keeps U+FEFF at the start of a text; behind it, the first line was
        # no heading, no list and no code for the page, and the files got a second title.
        for text, seen, level in (
            ("\ufeff# Fe\ntext", ["Fe", "text"], 1), ("\ufeff- Co\n- Ni", ["Co", "Ni"], 0),
            ("\ufeff```\nx = 1\n```\nafter", ["x = 1", "after"], 0), ("\ufeffFe L3", ["Fe L3"], 0),
        ):
            shown = page(text)
            self.assertEqual(lines(shown), seen)
            self.assertEqual(shown.begin().blockFormat().headingLevel(), level)
        points = page("\ufeff- Co\n- Ni")  # (kept: its blocks die with it)
        self.assertIsNotNone(points.begin().textList())
        self.assertEqual(with_title("Log", "\ufeff# Fe\ntext"), "# Fe\ntext")
        self.assertEqual(with_title("Log", "\ufeffFe"), "# Log\n\nFe")
        written = markdown_of("Log", "\ufeff```\n![](p.png)\n```", {"p.png": png()}, "Log pictures")
        self.assertEqual(written, "# Log\n\n```\n![](p.png)\n```\n")
        self.assertEqual(lines(page("Fe\ufeffCo")), ["Fe\ufeffCo"])  # (elsewhere it stays)

    def test_a_line_of_one_backslash(self) -> None:
        # Two ends of lines side by side: the second took a sign too many.
        for text, seen in (
            ("a\n\\\n- point\nc", ["a", "point", "c"]),
            ("100%\n\\\n*\n(c)", ["100%", "(c)"]),
            ("a\n\\\nb", ["a", "b"]),
        ):
            shown = page(text)
            self.assertEqual(lines(shown), seen)
            self.assertNotIn("\ue000", shown.toPlainText())

    def test_code_within_a_line_opens_no_block_of_code(self) -> None:
        # ```x``` on one line: all lines after it ran together, without their pictures.
        held = {"picture-1.png": png()}
        for marks in ("`", "```", "````"):
            text = f"{marks}avg = Average(w){marks} gives the mean\nFe L3 at 708.0 eV\nCo L3\n\n![](picture-1.png)\n"
            self.assertEqual(
                lines(page(text, held)), ["avg = Average(w) gives the mean", "Fe L3 at 708.0 eV", "Co L3", "\ufffc"]
            )
            written = markdown_of("T", text, held, "T pictures")
            self.assertIn(" gives the mean  \nFe L3 at 708.0 eV  \nCo L3\n", written)
            self.assertIn("![](T%20pictures/picture-1.png)", written)
        # A block of code is one as before, also with the name of its language.
        for opens in ("```", "```python", "~~~", "~~~ a `b`"):
            text = f"{opens}\nx = 1\n![](picture-1.png)\n{opens[:3]}\nafter"
            self.assertEqual(lines(page(text, held)), ["x = 1", "![](picture-1.png)", "after"])
            self.assertIn("\n![](picture-1.png)\n", markdown_of("T", text, held, "T pictures"))

    def test_plain_text_keeps_the_spaces_after_a_picture(self) -> None:
        held = {"picture-1.png": png()}

        def seen(text: str) -> list[str]:
            return [line.replace("\xa0", " ") for line in lines(page(as_typed(text, held), held))]

        self.assertEqual(seen("Fe\n    indented four\nend"), ["Fe", "    indented four", "end"])
        self.assertEqual(
            seen("![Picture 1](picture-1.png)\n    indented four\nend"), ["\ufffc", "Picture 1", "    indented four", "end"]
        )
        self.assertEqual(seen("![](picture-1.png)  \n\tx"), ["\ufffc", "    x"])
        # (What goes on in the line of the picture begins a line of its own.)
        self.assertEqual(seen("a ![](picture-1.png)   b"), ["a", "\ufffc", "b"])

    def test_nothing_is_loaded_from_the_web_or_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "a.png"
            file.write_bytes(png())
            shown = page(f"![A](https://example.org/a.png)\n![B]({file.as_uri()})\n![C](picture-7.png)").toPlainText()
        self.assertNotIn("\ufffc", shown)
        for part in ("not loaded from the web, https://example.org/a.png", "not loaded from a file", "there is no picture-7.png"):
            self.assertIn(part, shown)

    def test_the_colors_of_the_look(self) -> None:
        for colors in (LIGHT, DARK):
            document = page("| a |\n|---|\n| 1 |", colors=colors)
            table = document.rootFrame().childFrames()[0]
            self.assertEqual(table.cellAt(0, 0).format().background().color(), QColor(colors.surface_alt))

    def test_which_the_clipboard_means(self) -> None:
        image = picture()
        self.assertTrue(is_picture(clipboard(image)))
        self.assertTrue(is_picture(clipboard(image, html='<img src="https://a.org/x.png">')))
        self.assertTrue(is_picture(clipboard(image, text="https://a.org/x.png")))
        self.assertFalse(is_picture(clipboard(image, text="Co\t300\nFe\t80")))
        self.assertFalse(is_picture(clipboard(text="only text")))

    def test_files_and_large_pictures(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.JPG"
            picture(300, 200).save(str(photo), "JPEG")
            self.assertEqual(picture_of_file(photo), (photo.read_bytes(), ".jpg", ""))
            camera = np.full((30, 50), 1000, dtype=np.uint16)
            camera[:, 25:] = 1400
            values = camera.tobytes()  # QImage does not keep them
            raw = QImage(values, 50, 30, 100, QImage.Format.Format_Grayscale16).copy()
            tiff = Path(folder) / "camera.tif"
            self.assertTrue(raw.save(str(tiff)))
            data, suffix, _word = picture_of_file(tiff)
            shown = image_of(data)
            self.assertEqual(suffix, ".png")
            self.assertEqual((shown.pixelColor(2, 2).value(), shown.pixelColor(48, 2).value()), (0, 255))
            (Path(folder) / "no.png").write_bytes(b"text")
            with self.assertRaisesRegex(ValueError, "no.png"):
                picture_of_file(Path(folder) / "no.png")
        data, _suffix, word = picture_of_image(picture(LONGEST_SIDE + 400, 100))
        self.assertEqual(image_of(data).width(), LONGEST_SIDE)
        self.assertIn("made smaller", word)


class FileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_pictures_are_in_the_file_where_an_older_athina_keeps_them(self) -> None:
        experiment, data = Experiment(), png()
        text = "Log\n![Picture 1](picture-1.png)"
        notebook = experiment.add_notebook("Log", text, {"picture-1.png": data, "picture-2.png": png(9, 9)})
        path = save_experiment_hdf5(experiment, self.folder / "a.h5")
        with h5py.File(path) as file:
            self.assertEqual(list(file["Notebooks"][notebook.notebook_id]), ["text"])
            kept = json.loads(file["metadata"][()])
        # The second one is named nowhere: it is not saved, but still there for Undo.
        self.assertIn("picture-1.png", str(kept))
        self.assertNotIn("picture-2.png", str(kept))
        self.assertEqual(len(notebook.pictures), 2)
        self.assertNotIn(NOTEBOOK_PICTURES_METADATA_KEY, experiment.metadata)
        again = load_experiment_hdf5(path)
        self.assertEqual(again.notebooks()[0].pictures, {"picture-1.png": data})
        self.assertEqual(again.notebooks()[0].text, text)
        self.assertNotIn(NOTEBOOK_PICTURES_METADATA_KEY, again.metadata)

    def test_damaged_pictures_do_not_keep_the_experiment_closed(self) -> None:
        experiment = Experiment()
        notebook = experiment.add_notebook("Log", "text")
        for record in ("none", {notebook.notebook_id: {"picture-1.png": "§"}}, {"gone": {"picture-1.png": "AAAA"}}):
            experiment.metadata[NOTEBOOK_PICTURES_METADATA_KEY] = record
            again = load_experiment_hdf5(save_experiment_hdf5(experiment, self.folder / "b.h5"))
            self.assertEqual((again.notebooks()[0].text, again.notebooks()[0].pictures), ("text", {}))

    def need_coloured_emoji(self) -> None:
        """Not every computer has a font with them (the tests of GitHub on Linux have none)."""
        image = QImage(60, 60, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.drawText(image.rect(), int(Qt.AlignmentFlag.AlignCenter), "\U0001f600")
        painter.end()
        colors = [image.pixelColor(x, y) for y in range(60) for x in range(60)]
        if not any(color.alpha() > 128 and color.saturation() > 120 and color.value() > 150 for color in colors):
            self.skipTest("no emoji in colours on this computer")

    def pdf(self, text: str, pictures: dict | None = None, title: str = "Log of Co"):
        try:
            from PyQt6.QtPdf import QPdfDocument
        except ImportError:
            self.skipTest("this PyQt has no QtPdf")
        path = self.folder / "a.pdf"
        path.write_bytes(pdf_of(title, text, pictures or {}, "last changed 2026-12-24"))
        document = QPdfDocument(None)
        self.addCleanup(document.close)
        self.assertEqual(document.load(str(path)), QPdfDocument.Error.None_)
        return document

    def test_a_picture_in_the_file_names_no_other_folder(self) -> None:
        # Exported as Markdown, it was written there.
        experiment = Experiment()
        text = "![a](../../notes.png) ![b](picture-1.png)"
        experiment.add_notebook("Log", text, {"../../notes.png": png(), "picture-1.png": png()})
        kept = load_experiment_hdf5(save_experiment_hdf5(experiment, self.folder / "e.h5")).notebooks()[0]
        self.assertEqual(list(kept.pictures), ["picture-1.png"])

    def test_pdf_has_text_pages_and_numbers(self) -> None:
        document = self.pdf("A line of notes.\n\n" * 80)
        self.assertGreater(document.pageCount(), 1)
        size = document.pagePointSize(0)
        self.assertEqual((round(size.width()), round(size.height())), (595, 842))
        first = document.getAllText(0).text()
        self.assertIn("Log of Co", first)
        self.assertIn("A line of notes.", first)
        self.assertIn(f"1 / {document.pageCount()}", first)
        # On the last page too: its words are whole.
        self.assertIn("A line of notes.", document.getAllText(document.pageCount() - 1).text())
        self.assertEqual(self.pdf("").pageCount(), 1)

    def test_pdf_cuts_nothing_off(self) -> None:
        many = "|" + "|".join(f"column{index}" for index in range(30)) + "|\n|" + "---|" * 30 + "\n"
        document = self.pdf(f"```\n{'x' * 300}END\n```\n\n{many}")
        margin = round(18 / 210 * 1000)
        shown = document.render(0, document.pagePointSize(0).toSize().scaled(1000, 2000, Qt.AspectRatioMode.KeepAspectRatio))
        beside = shown.copy(shown.width() - margin, 0, margin, shown.height()).convertToFormat(QImage.Format.Format_Alpha8)
        ink = np.frombuffer(beside.constBits().asarray(beside.sizeInBytes()), np.uint8).reshape(beside.height(), -1)
        self.assertEqual(ink[:, : beside.width()].max(), 0)
        text = document.getAllText(0).text()
        self.assertIn("END", text)
        # (What is outside the page is in its text too: where is it?)
        last = document.getSelectionAtIndex(0, text.index("END"), 3).boundingRectangle()
        self.assertLess(last.right(), 595 - 50)

    def test_pdf_keeps_a_picture_with_its_caption(self) -> None:
        held = {"picture-1.png": png(600, 700)}
        for before in range(8, 34, 5):
            document = self.pdf("line\n\n" * before + "![Caption here](picture-1.png)\n\nafter", held)
            pages = [document.getAllText(index).text() for index in range(document.pageCount())]
            with_caption = next(index for index, text in enumerate(pages) if "Caption here" in text)
            shown = document.render(with_caption, document.pagePointSize(0).toSize())
            red = sum(shown.pixelColor(120, y) == QColor("red") for y in range(shown.height()))
            self.assertGreater(red, 480, before)  # all of its height, in points

    def test_pdf_leaves_nothing_of_a_page_on_the_one_before(self) -> None:
        held = {"picture-1.png": png(300, 500)}
        for high in (700, 780, 860):
            held["picture-2.png"] = png(300, high, "blue")
            document = self.pdf("![](picture-2.png)\n\n![Below](picture-1.png)", held)
            self.assertEqual(document.pageCount(), 2)
            shown = document.render(0, document.pagePointSize(0).toSize() * 2)
            red = [y for y in range(shown.height()) if shown.pixelColor(160, y).red() > 200 and shown.pixelColor(160, y).alpha()]
            self.assertEqual(red, [], high)  # (it left a line at the end of the page)
            self.assertIn("Below", document.getAllText(1).text())

    def test_pdf_keeps_a_caption_at_the_end_of_a_page(self) -> None:
        held = {"picture-1.png": png(1000, 20)}
        for high in range(860, 930, 3):  # (one of them did not fit, with any font)
            held["picture-2.png"] = png(300, high, "blue")
            document = self.pdf("![](picture-2.png)\n\n![Below](picture-1.png)", held)
            for index in range(document.pageCount()):
                shown = document.render(index, document.pagePointSize(index).toSize())
                red = any(shown.pixelColor(400, y).red() > 200 and shown.pixelColor(400, y).alpha() for y in range(shown.height()))
                self.assertEqual(red, "Below" in document.getAllText(index).text(), (high, index))

    def test_pdf_shows_an_emoji(self) -> None:
        # Qt leaves the letters of a coloured font out of a PDF, without a word.
        self.need_coloured_emoji()
        def ink(text: str) -> tuple[list, list]:
            shown = self.pdf(text).render(0, QSize(1190, 1684))
            found = [
                (x, y, shown.pixelColor(x, y)) for y in range(90, 420, 2) for x in range(100, 700, 2)
                if shown.pixelColor(x, y).alpha() > 128
            ]
            coloured = [(x, y) for x, y, color in found if color.saturation() > 120 and color.value() > 150]
            return coloured, [(x, y) for x, y, color in found if color.value() < 110]

        self.assertEqual(ink("# Fe\n\n\n\ngood scan")[0], [])
        for text in ("# Fe\n\n\n\ngood \U0001f600 scan", "# Fe\n\n\n\n| a | b c |\n|---|---|\n| 1 | x \U0001f600 y |"):
            coloured, dark = ink(text)
            self.assertTrue(coloured, text)
            # In its place: on the line of its words, between them.
            rows = {y for _x, y in coloured}
            beside = [x for x, y in dark if y in rows]
            self.assertLess(min(beside), min(x for x, _y in coloured))
            self.assertGreater(max(beside), max(x for x, _y in coloured))

    def test_pdf_shows_an_emoji_of_the_title_below_the_page(self) -> None:
        self.need_coloured_emoji()
        def below(title: str) -> int:
            shown = self.pdf("# Fe\ntext", title=title).render(0, QSize(1190, 1684))
            colors = [shown.pixelColor(x, y) for y in range(1560, 1684, 2) for x in range(100, 600, 2)]
            return sum(color.alpha() > 128 and color.saturation() > 120 and color.value() > 150 for color in colors)

        self.assertEqual(below("Log of Co"), 0)
        self.assertGreater(below("Log \U0001f600 of Co"), 0)

    def test_pdf_with_nine_letters_can_be_searched(self) -> None:
        # The number of the ninth letter was taken for a tab, and no letter was found.
        for title in ("abcdefg", "abcdefgh", "abcdefghi", "abcdefghij"):
            document = self.pdf("# " + title)
            self.assertIn(title, document.getAllText(0).text())

    def test_pdf_makes_its_pictures_when_a_page_is_drawn(self) -> None:
        # All at once, 20 images of a camera took 2 GB.
        held = {f"picture-{number}.png": png(50 + number, 700) for number in range(1, 7)}
        events = []
        made, foot = notebook_page.image_of, notebook_page.foot
        with patch.object(notebook_page, "image_of", side_effect=lambda data: events.append("made") or made(data)), \
                patch.object(notebook_page, "foot", side_effect=lambda *args: events.append("page") or foot(*args)):
            document = self.pdf("\n\n".join(f"![]({name})" for name in held), held)
        self.assertEqual(document.pageCount(), 6)
        drawn = events[len(held) :]  # (before: how large they are)
        self.assertEqual(drawn[:4], ["made", "page", "made", "page"])

    def test_markdown_with_its_pictures(self) -> None:
        held = {"picture-1.png": png(), "picture-2.jpg": b"jpeg"}
        text = "one\ntwo\n\n![A](picture-1.png \"50%\") ![B](picture-2.jpg)\n\n```\n![A](picture-1.png)\nx\n```"
        path = self.folder / "Log (1) å.md"
        write_markdown(path, "Log", text, held)
        written = path.read_text(encoding="utf-8")
        self.assertTrue(written.startswith("# Log\n\none  \ntwo\n"))
        self.assertIn("```\n![A](picture-1.png)\nx\n```", written)
        links = re.findall(r"!\[[AB]\]\(([^ )]+/[^ )]+)", written)
        self.assertEqual(len(links), 2)
        for link, data in zip(links, held.values()):
            self.assertNotIn(" ", link)
            self.assertEqual((path.parent / QUrl.fromPercentEncoding(link.encode())).read_bytes(), data)
        self.assertTrue(markdown_of("Log", "# Own title\n", {}, "x").startswith("# Own title"))
        self.assertTrue(markdown_of("Log", "\n## Own title\n", {}, "x").startswith("\n## Own title"))
        # Not a heading: a number of a sample, and a line of code.
        self.assertTrue(markdown_of("Log", "#5 sample\n", {}, "x").startswith("# Log\n\n#5 sample"))
        self.assertTrue(markdown_of("Log", "    # code\n", {}, "x").startswith("# Log\n\n    # code"))
        # Brackets in a caption, as every surface has them.
        self.assertIn("![Co on Fe [110]](x/picture-1.png)", markdown_of("Log", "![Co on Fe [110]](picture-1.png)", held, "x"))

    def test_markdown_is_written_whole_or_not_at_all(self) -> None:
        path = self.folder / "Log.md"
        with self.assertRaises(TypeError):
            write_markdown(path, "Log", "text", {"picture-1.png": png(), "picture-2.png": None})
        self.assertEqual(list(self.folder.iterdir()), [])


class NotebookWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def notebook(self, text: str = "", title: str = "Log"):
        notebook = self.window.experiment.add_notebook(title, text)
        self.window._user_data_changed()
        self.window.show_notebook(notebook.notebook_id)
        return notebook, self.window.notebook_windows[notebook.notebook_id]

    def save(self) -> Path:
        path = self.folder / "experiment.h5"
        self.assertTrue(self.window.save_experiment_file(path))
        return path

    def reopen(self, path: Path):
        self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        [notebook] = self.window.experiment.notebooks()
        self.window.show_notebook(notebook.notebook_id)
        return notebook, self.window.notebook_windows[notebook.notebook_id]

    def test_paste_undo_and_save(self) -> None:
        notebook, window = self.notebook("Before")
        editor = window.text_edit
        editor.moveCursor(editor.textCursor().MoveOperation.End)
        QApplication.clipboard().setImage(picture())
        editor.paste()
        self.assertEqual(editor.toPlainText(), "Before\n![Picture 1](picture-1.png)\n")
        editor.paste()
        self.assertEqual(editor.toPlainText(), "Before\n![Picture 1](picture-1.png)\n![Picture 2](picture-2.png)\n")
        editor.undo()
        self.assertNotIn("picture-2.png", editor.toPlainText())
        path = self.save()
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        self.assertEqual(list(load_experiment_hdf5(path).notebooks()[0].pictures), ["picture-1.png"])
        editor.redo()  # its picture is still there
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.assertEqual(len(load_experiment_hdf5(self.save()).notebooks()[0].pictures), 2)

    def test_drop_files_and_text(self) -> None:
        _notebook, window = self.notebook()
        file = self.folder / "scan 1.png"
        file.write_bytes(png())
        editor = window.text_edit
        mime = clipboard(files=(file,))
        self.assertTrue(editor.canInsertFromMimeData(mime))
        editor.dropEvent(QDropEvent(
            QPointF(5, 5), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        ))
        self.assertIn("(picture-1.png)", editor.toPlainText())
        self.assertEqual(editor.pictures["picture-1.png"], file.read_bytes())
        editor.setPlainText("one\ntwo")  # where it is dropped, not where the cursor is
        second = editor.cursorRect(QTextCursor(editor.document().lastBlock())).center()
        editor.dropEvent(QDropEvent(
            QPointF(second), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        ))
        self.assertEqual(editor.toPlainText(), "one\n![Picture 2](picture-2.png)\ntwo")
        editor.pictures.pop("picture-2.png")
        editor.setPlainText("")
        editor.insertFromMimeData(clipboard(picture(), text="Co\t300"))
        self.assertIn("Co\t300", editor.toPlainText())
        self.assertEqual(len(editor.pictures), 1)
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(file)], "")):
            window.btn_picture.click()
        self.assertIn("(picture-2.png)", editor.toPlainText())

    def test_text_brings_its_pictures_to_another_notebook(self) -> None:
        _first, one = self.notebook(title="One")
        _second, two = self.notebook(title="Two")
        one.text_edit.add_image(picture(color="red"))
        two.text_edit.add_image(picture(color="blue"))
        one.text_edit.selectAll()
        two.text_edit.insertFromMimeData(one.text_edit.createMimeDataFromSelection())
        self.assertIn("(picture-1.png)", two.text_edit.toPlainText())
        self.assertIn("(picture-2.png)", two.text_edit.toPlainText())
        self.assertEqual(two.text_edit.pictures["picture-2.png"], one.text_edit.pictures["picture-1.png"])
        self.assertNotEqual(two.text_edit.pictures["picture-1.png"], one.text_edit.pictures["picture-1.png"])

    def test_a_page_copied_brings_its_pictures(self) -> None:
        _first, one = self.notebook("a\n![Co [110]](picture-1.png)\nb ![](picture-1.png)\nc", title="One")
        one.text_edit.pictures["picture-1.png"] = png()
        _second, two = self.notebook(title="Two")
        one.set_reading(True)
        one.reader.selectAll()
        two.text_edit.insertFromMimeData(one.reader.createMimeDataFromSelection())
        self.assertEqual(
            [line for line in two.text_edit.toPlainText().split("\n") if line],
            ["a", "![Co [110]](picture-1.png)", "b", "![](picture-1.png)", "c"],
        )
        self.assertEqual(two.text_edit.pictures, one.text_edit.pictures)

    def test_a_page_copied_keeps_the_width_and_the_caption_of_a_picture(self) -> None:
        for line in (
            '![Fe domains](picture-1.png "50%")', "![5\\*3\\*2 nm field](picture-1.png)",
            '![a\\_b and c\\_d](picture-1.png "30%")', "![Co [110]](picture-1.png)", '![](picture-1.png "100%")',
        ):
            _first, one = self.notebook(f"a\n{line}\nb", title="One")
            one.text_edit.pictures["picture-1.png"] = png()
            _second, two = self.notebook(title="Two")
            one.set_reading(True)
            one.reader.selectAll()
            two.text_edit.insertFromMimeData(one.reader.createMimeDataFromSelection())
            [pasted] = [part for part in two.text_edit.toPlainText().split("\n") if part.startswith("![")]
            self.assertEqual(picture_line(pasted), picture_line(line))
            self.assertEqual(two.text_edit.toPlainText().replace(pasted, "").split(), ["a", "b"])

    def test_to_open_or_read_a_notebook_is_no_change(self) -> None:
        text = f"a\r\nb\xa0c {LINE}\u2028d"
        notebook = self.window.experiment.add_notebook("Log", text, {"picture-1.png": png()})
        self.save()
        self.window.show_notebook(notebook.notebook_id)
        window = self.window.notebook_windows[notebook.notebook_id]
        window.resize(480, 500)
        window.set_reading(True)
        window.set_reading(False)
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        self.assertEqual(load_experiment_hdf5(self.save()).notebooks()[0].text, text)

    def test_a_typed_line_is_a_picture_after_read(self) -> None:
        _notebook, window = self.notebook("")
        window.text_edit.pictures["picture-1.png"] = png()
        QTest.keyClicks(window.text_edit, LINE)
        QApplication.processEvents()
        self.assertNotIn(SIGN, window.text_edit.document().toRawText())
        window.btn_read.click()
        window.btn_write.click()
        self.assertEqual(window.text_edit.document().toRawText(), SIGN)
        self.assertEqual(window.editor_values()[1], LINE)

    def test_the_times_are_those_of_the_user(self) -> None:
        notebook, window = self.notebook("a")
        notebook.created_utc, notebook.modified_utc = "2026-12-24T19:36:00+00:00", "not known"
        window.update_notebook(notebook)
        here = datetime(2026, 12, 24, 19, 36, tzinfo=timezone.utc).astimezone()
        self.assertEqual(
            window.timestamp_label.text(), f"Created {here.day} December 2026, {here:%H:%M} · changed not known"
        )

    def test_read_and_write(self) -> None:
        _notebook, window = self.notebook("# Heading")
        self.assertFalse(window.reading)
        window.text_edit.add_image(picture(1600, 800))
        self.save()
        window.btn_read.click()
        self.assertTrue(window.reading)
        self.assertFalse(self.window._experiment_has_unsaved_changes())  # to look is no change
        self.assertIn("Heading", window.reader.toPlainText())
        self.assertFalse(window.btn_picture.isEnabled())
        for width in (380, 900):
            window.resize(width, 500)
            QApplication.processEvents()
            shown = self.picture_width(window.reader.document())
            self.assertLessEqual(shown, window.reader.viewport().width())
            self.assertGreater(shown, 0.8 * window.reader.viewport().width())
        window.btn_write.click()
        self.assertFalse(window.reading)

    @staticmethod
    def picture_width(document) -> float:
        block = document.begin()
        while block.isValid():
            piece = block.begin()
            while not piece.atEnd():
                look = piece.fragment().charFormat()
                if look.isImageFormat():
                    return look.toImageFormat().width()
                piece += 1
            block = block.next()
        raise AssertionError("no picture")

    def test_it_opens_at_its_beginning(self) -> None:
        # Opened under Read, it stood at its end.
        notebook = self.window.experiment.add_notebook(
            "Log", "first\n" + "line\n![P](picture-1.png)\n" * 60, {"picture-1.png": png()}
        )
        window = NotebookWindow(notebook, read=True)
        self.addCleanup(dispose, window)
        window.show()
        QApplication.processEvents()
        bar = window.reader.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), 0)

    def test_a_clear_picture_can_be_seen_in_the_dark(self) -> None:
        clear = QImage(40, 30, QImage.Format.Format_ARGB32)
        clear.fill(0)
        clear.setPixelColor(5, 5, QColor("black"))
        held = {"picture-1.png": picture_of_image(clear)[0]}
        self.assertTrue(QImage.fromData(held["picture-1.png"]).hasAlphaChannel())  # kept as it is
        shown = image_of(held["picture-1.png"])
        self.assertEqual((shown.pixelColor(0, 0).name(), shown.pixelColor(5, 5).name()), ("#ffffff", "#000000"))
        self.assertEqual(shown.pixelColor(0, 0).alpha(), 255)

    def test_recovered_after_a_crash(self) -> None:
        _notebook, window = self.notebook("typed, not saved\n")
        window.text_edit.add_image(picture())
        with patch.dict(os.environ, {"PYATHINA_AUTOSAVE_DIR": str(self.folder)}):
            autosave = self.window.autosave
            autosave.configure(True, 10)
            self.addCleanup(autosave.configure, False, 10)
            autosave.autosave_if_changed()
            autosave.wait()
            [kept] = load_experiment_hdf5(autosave.recovery_path()).notebooks()
        self.assertIn("typed, not saved", kept.text)
        self.assertEqual(kept.pictures, window.text_edit.pictures)

    def test_a_width_in_the_text(self) -> None:
        _notebook, window = self.notebook()
        window.text_edit.add_image(picture(1600, 800))
        window.text_edit.setPlainText('![A](picture-1.png "50%")')
        window.set_reading(True)
        page_width = window.reader.viewport().width() - 28.0
        self.assertAlmostEqual(self.picture_width(window.reader.document()), page_width / 2, delta=1.0)

    def test_the_mode_is_kept_with_the_experiment(self) -> None:
        _notebook, window = self.notebook("text")
        window.set_reading(True)
        path = self.save()
        _notebook, window = self.reopen(path)
        self.assertTrue(window.reading)
        # Also when its window was not opened before the next Save.
        self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        self.save()
        self.assertTrue(self.reopen(path)[1].reading)

    def test_links_open_only_when_clicked(self) -> None:
        _notebook, window = self.notebook("[a](https://www.maxiv.lu.se) [b](file:///etc/hosts)")
        with patch.object(notebook_window.QDesktopServices, "openUrl", return_value=True) as opened:
            window.set_reading(True)
            opened.assert_not_called()
            window.reader.anchorClicked.emit(QUrl("file:///etc/hosts"))
            opened.assert_not_called()
            window.reader.anchorClicked.emit(QUrl("https://www.maxiv.lu.se"))
            opened.assert_called_once()

    def test_autosave_and_browse_take_the_pictures(self) -> None:
        _notebook, window = self.notebook()
        self.window.experiment.add_stack(ImageStack(np.zeros((1, 4, 5)), name="image"))
        window.text_edit.add_image(picture())
        self.window._prepare_experiment_for_saving()
        path = save_experiment_hdf5(self.window.experiment.snapshot(), self.folder / "copy.h5")
        imported = load_experiment_hdf5(path)
        self.assertEqual(list(imported.notebooks()[0].pictures), ["picture-1.png"])
        self.window._merge_imported_experiment_nodes(
            imported, source_path=path, target_folder_id=self.window.experiment.root_folder_id,
            nodes=[{"type": "folder", "id": imported.root_folder_id}],
        )
        brought = self.window.experiment.notebooks()[-1]
        self.assertNotEqual(brought.notebook_id, _notebook.notebook_id)
        self.assertEqual(brought.pictures, imported.notebooks()[0].pictures)

    def test_the_size_in_the_data_browser(self) -> None:
        notebook, window = self.notebook()
        window.text_edit.add_image(picture())
        window.btn_save.click()
        [row] = [row for row in self.window._user_data_rows() if row.kind == "notebook"]
        self.assertEqual(row.size, sum(map(len, named_pictures(notebook.pictures, notebook.text).values())))
        node = self.window.workspace._browser_nodes[("userdata_row", row.key)]
        shown = node.text(_SIZE_COLUMN)
        self.assertTrue(shown.endswith("B"), shown)
        self.assertEqual(node.treeWidget().topLevelItem(0).text(_SIZE_COLUMN), shown)

    def test_export_from_the_window(self) -> None:
        _notebook, window = self.notebook("text", title="Co: day 1/2")
        window.text_edit.add_image(picture())
        window.set_reading(True)
        target = self.folder / "notes.pdf"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target.with_suffix("")), "")) as asked:
            self.assertTrue(window.export_pdf())
        self.assertNotIn("/2", Path(asked.call_args.args[2]).name)
        self.assertTrue(target.read_bytes().startswith(b"%PDF"))
        target = self.folder / "notes.md"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
            self.assertTrue(window.export_markdown())
            held = self.folder / "notes pictures" / "picture-1.png"
            held.write_bytes(b"another")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
                self.assertFalse(window.export_markdown())
            self.assertEqual(held.read_bytes(), b"another")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                self.assertTrue(window.export_markdown())
        self.assertNotEqual(held.read_bytes(), b"another")

    def test_it_can_be_made_narrow(self) -> None:
        _notebook, window = self.notebook("word " * 50)
        for read in (False, True):
            window.set_reading(read)
            self.assertLess(window.minimumSizeHint().width(), 480)

    def test_a_screenshot_loses_the_color_profile_of_its_display(self) -> None:
        shot = QImage(40, 30, QImage.Format.Format_RGB32)
        shot.fill(QColor(200, 60, 40))
        shot.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.DisplayP3))
        usual = shot.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb)).pixel(5, 5)
        self.assertNotEqual(usual, shot.pixel(5, 5))
        path = self.folder / "shot.png"
        self.assertTrue(shot.save(str(path)))
        self.assertIn(b"iCCP", path.read_bytes())
        for data in (picture_of_image(shot)[0], picture_of_file(path)[0]):
            self.assertNotIn(b"iCCP", data)
            self.assertEqual(image_of(data).pixel(5, 5), usual)

    def test_plain_text_is_shown_as_typed(self) -> None:
        picture = picture_of_image(QImage(8, 8, QImage.Format.Format_RGB32))[0]
        lines = [
            "# no heading, 5*3*2 and C:\\data\\_raw_", "+ 3 V", "- 4 V", "1. five", "---", "a | b", "--|--", "```", "    four spaces",
            "a  b\t c", "", "", "[x](y) <b>&amp;</b> ~~z~~ `q` http://a.b/_c_", "> said", "ends with \\", "=====", "***", "Ä µ °",
        ]
        rng = np.random.default_rng(2)
        for trial in range(60):
            text = "\n".join(rng.permutation(lines)[: rng.integers(1, len(lines))]) if trial else "\n".join(lines)
            page = PageDocument()
            fill(page, as_typed(text, {}), {}, tokens())
            shown = [line.replace("\xa0", " ").rstrip() for line in page.toPlainText().split("\n")]
            with self.subTest(text=text):
                self.assertEqual([line for line in shown if line], [line.expandtabs(4).rstrip() for line in text.split("\n") if line.strip()])
        page = PageDocument()
        fill(page, as_typed("*before* ![Co *on* Fe](picture-1.png) after", {"picture-1.png": picture}), {"picture-1.png": picture}, tokens())
        self.assertIn("*before*", page.toPlainText())
        self.assertIn("\ufffc", page.toPlainText())

    def test_the_tick_for_markdown_is_kept(self) -> None:
        notebook, window = self.notebook("5*3*2")
        self.assertTrue(window.markdown)  # a new one
        path = self.save()
        window.chk_markdown.click()
        self.assertTrue(self._wait_until(self.window.isWindowModified))
        window.set_reading(True)
        self.assertEqual(window.reader.toPlainText().strip(), "5*3*2")
        self.assertFalse(window.btn_guide.isEnabled())
        self.save()
        self.assertFalse(load_experiment_hdf5(path).notebooks()[0].markdown)
        notebook, window = self.reopen(path)
        self.assertFalse(window.markdown)
        window.chk_markdown.click()
        window.set_reading(True)
        self.assertEqual(window.reader.toPlainText().strip(), "532")
        window._emit_save()
        self.assertTrue(notebook.markdown)
        self.save()
        self.assertTrue(load_experiment_hdf5(path).notebooks()[0].markdown)

    def test_a_notebook_of_an_older_athina_is_plain_text(self) -> None:
        experiment = Experiment()
        experiment.add_notebook("Old", "+ 3 V")
        path = self.folder / "old.h5"
        with patch("pyathina.project_io._metadata_with_pictures", lambda one: one.metadata):
            save_experiment_hdf5(experiment, path)
        again = load_experiment_hdf5(path)
        self.assertFalse(again.notebooks()[0].markdown)
        self.assertFalse(any("notebooks_in_markdown" in key for key in again.metadata))

    def test_the_guide_says_what_read_makes_of_it(self) -> None:
        """What stands under "You get" is what the page shows."""
        for name, typed, shown in GUIDE:
            page, promised = PageDocument(), QTextDocument()
            fill(page, typed, {}, tokens())
            promised.setHtml(shown)
            if name not in ("Picture", "Line across"):  # (told in words)
                with self.subTest(name):
                    self.assertEqual(page.toPlainText().split(), promised.toPlainText().split())

    def test_a_click_in_the_guide_puts_the_example_at_the_cursor(self) -> None:
        _notebook, window = self.notebook("My notes")
        window.set_reading(True)
        window.btn_guide.click()
        self.assertTrue(window.guide.isVisible())
        window.text_edit.moveCursor(QTextCursor.MoveOperation.End)
        names = [name for name, _typed, _shown in GUIDE]
        window.guide.page.anchorClicked.emit(QUrl(f"guide:{names.index('List')}"))
        self.assertFalse(window.reading)
        self.assertEqual(window.text_edit.toPlainText(), "My notes\n\n- first point\n- second point\n")
        window.text_edit.undo()
        self.assertEqual(window.text_edit.toPlainText(), "My notes")
        window.guide.page.anchorClicked.emit(QUrl(f"guide:{names.index('Link')}"))
        self.assertEqual(window.text_edit.toPlainText(), "My notes[the paper](https://doi.org/)")


LINE = "![Picture 1](picture-1.png)"
SIGN = "\ufffc"  # of a picture in the document


class PicturesUnderWriteTests(unittest.TestCase):
    """The editor alone: the pictures in its text, and its text with them."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.addCleanup(show_pictures_as_text, False)

    def editor(self, text: str = "", size: tuple[int, int] = (500, 600)) -> NotebookEditor:
        held = {"picture-1.png": png(), "picture-2.png": png(1600, 800, "blue")}
        editor = NotebookEditor(text, held)
        self.addCleanup(dispose, editor)
        editor.resize(*size)
        editor.show()
        editor.setFocus()
        QApplication.processEvents()
        return editor

    @staticmethod
    def seen(editor: NotebookEditor) -> str:
        """What stands in the document."""
        QApplication.processEvents()
        return editor.document().toRawText().replace("\u2029", "\n")

    @staticmethod
    def type_sign(editor: NotebookEditor, sign: str) -> None:
        """One that QTest has no key for."""
        QApplication.sendEvent(
            editor, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_unknown, Qt.KeyboardModifier.NoModifier, sign)
        )

    @staticmethod
    def middle(editor: NotebookEditor, number: int = 0) -> QPoint:
        """The middle of a picture in the view, found by its color."""
        color = ("red", "blue")[number]
        shown = editor.viewport().grab().toImage()
        ratio = shown.devicePixelRatio()
        spots = [
            (x, y) for y in range(0, shown.height(), 3) for x in range(0, shown.width(), 3)
            if shown.pixelColor(x, y) == QColor(color)
        ]
        return QPoint(*(round(sum(values) / len(values) / ratio) for values in zip(*spots)))

    def test_any_text_comes_out_as_it_went_in(self) -> None:
        parts = [
            "\n", "\r\n", "\r", "\u2028", "\u2029", "\xa0", SIGN, "\ufdd0", "\ue000", "\U0001f600", "Fe\t", "- ", "| ", "`", "**",
            "\\", '"', "![", "](", ")", LINE, "![](picture-1.png)", "![x](picture-9.png)", "![a\\]b](picture-1.png)",
            '![Co *on* "Fe" [110] \U0001f600](picture-2.png "50%")', "![a [b](picture-1.png)", "",
        ]
        rng = np.random.default_rng(5)
        editor, plain = self.editor(), QPlainTextEdit()
        self.addCleanup(dispose, plain)
        for _trial in range(400):
            text = "".join(parts[index] for index in rng.integers(0, len(parts), rng.integers(0, 25)))
            with self.subTest(text=text):
                editor.setPlainText(text)
                self.assertEqual(editor.toPlainText(), text)
                # Typed or pasted, a text becomes what it was in a plain field.
                editor.selectAll()
                editor.insert(text)
                plain.setPlainText(text)
                self.assertEqual(editor.toPlainText(), plain.toPlainText())

    def test_only_pictures_of_the_notebook_are_seen(self) -> None:
        editor = self.editor(f"a {LINE}{LINE} b\n- ![x](picture-9.png)\n| ![Fe [110]](picture-2.png \"50%\") | *c* |")
        self.assertEqual(self.seen(editor), f"a {SIGN}{SIGN} b\n- ![x](picture-9.png)\n| {SIGN} | *c* |")
        editor.pictures["picture-3.png"] = b"no picture"
        editor.setPlainText("![](picture-3.png)")
        self.assertEqual(self.seen(editor), "![](picture-3.png)")
        # What is no picture under Read is none here.
        editor.setPlainText("![no picture] ![a [b](picture-1.png) ![B](picture-1.png)")
        self.assertEqual(self.seen(editor), f"![no picture] ![a [b](picture-1.png) {SIGN}")

    def test_the_size_of_a_file_is_that_of_its_picture(self) -> None:
        for dots in (0, 3000, 12000):
            image = picture(320, 200)
            if dots:
                image.setDotsPerMeterX(dots)
                image.setDotsPerMeterY(dots)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "a.jpg"
                self.assertTrue(image.save(str(path)))
                for data in (picture_of_image(image)[0], path.read_bytes()):
                    self.assertEqual(size_of(data), (320, 200, shown_width(image_of(data))))
        self.assertEqual(size_of(b"none"), (0, 0, 0.0))
        self.assertEqual(size_of(png()[:30]), (0, 0, 0.0))

    def test_keys_go_over_a_picture_as_over_a_letter(self) -> None:
        editor = self.editor(f"a{LINE}b")
        QTest.keyClick(editor, Qt.Key.Key_Right)
        QTest.keyClick(editor, Qt.Key.Key_Right)
        QTest.keyClicks(editor, "x")
        self.assertEqual(editor.toPlainText(), f"a{LINE}xb")
        QTest.keyClick(editor, Qt.Key.Key_Backspace)
        QTest.keyClick(editor, Qt.Key.Key_Backspace)
        self.assertEqual(editor.toPlainText(), "ab")
        editor.undo()
        while editor.toPlainText() != f"a{LINE}b" and editor.document().isUndoAvailable():
            editor.undo()
        self.assertEqual((editor.toPlainText(), self.seen(editor)), (f"a{LINE}b", f"a{SIGN}b"))
        editor.moveCursor(QTextCursor.MoveOperation.Start)
        QTest.keyClick(editor, Qt.Key.Key_Right)
        QTest.keyClick(editor, Qt.Key.Key_Delete)
        self.assertEqual(editor.toPlainText(), "ab")
        QTest.keyClick(editor, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        self.type_sign(editor, "\xa0")
        self.assertEqual(editor.toPlainText(), "a\n b")  # as in a plain field

    def test_cut_and_paste(self) -> None:
        text = f"one {LINE}\ntwo"
        editor, other, field = self.editor(text), self.editor(), QLineEdit()
        self.addCleanup(dispose, field)
        editor.selectAll()
        editor.cut()
        self.assertEqual(editor.toPlainText(), "")
        self.assertEqual(QApplication.clipboard().text(), text)
        other.pictures.clear()
        other.paste()
        self.assertEqual((other.toPlainText(), list(other.pictures)), (text, ["picture-1.png"]))
        self.assertEqual(self.seen(other), f"one {SIGN}\ntwo")
        editor.undo()
        self.assertEqual(self.seen(editor), f"one {SIGN}\ntwo")
        editor.redo()
        editor.paste()
        self.assertEqual(self.seen(editor), f"one {SIGN}\ntwo")
        QApplication.clipboard().setText(LINE)
        field.paste()
        self.assertEqual(field.text(), LINE)
        editor.paste()
        self.assertEqual(self.seen(editor), f"one {SIGN}\ntwo{SIGN}")

    def test_a_typed_line_becomes_the_picture_when_the_cursor_leaves_it(self) -> None:
        editor = self.editor("first\n")
        editor.moveCursor(QTextCursor.MoveOperation.End)
        self.type_sign(editor, "\U0001f600")
        QTest.keyClicks(editor, f" {LINE}")
        QTest.keyClick(editor, Qt.Key.Key_Left)
        self.assertEqual(self.seen(editor), f"first\n\U0001f600 {LINE}")
        QTest.keyClick(editor, Qt.Key.Key_Up)
        self.assertEqual(self.seen(editor), f"first\n\U0001f600 {SIGN}")
        self.assertEqual(editor.toPlainText(), f"first\n\U0001f600 {LINE}")
        after = editor.toPlainText()
        steps = 0
        while editor.document().isUndoAvailable() and steps < 200:
            editor.undo()
            self.seen(editor)
            QTest.keyClick(editor, Qt.Key.Key_Down)  # (takes no Redo away)
            self.seen(editor)
            steps += 1
        self.assertEqual(editor.toPlainText(), "first\n")
        while editor.document().isRedoAvailable() and steps < 400:
            editor.redo()
            steps += 1
        self.assertEqual((editor.toPlainText(), self.seen(editor)), (after, f"first\n\U0001f600 {SIGN}"))

    def test_a_wider_window_is_no_change(self) -> None:
        editor = self.editor('![](picture-2.png)\n![](picture-1.png "50%")')
        changes = []
        editor.textChanged.connect(lambda: changes.append(1))
        for width in (300, 700):
            editor.resize(width, 900)
            editor.viewport().grab()
            page = editor.document().textWidth() - 2 * editor.document().documentMargin()
            sizes = [
                editor._drawer.intrinsicSize(None, 0, notebook_editor._look_of(line)).width()
                for line in editor.toPlainText().split("\n")
            ]
            self.assertAlmostEqual(sizes[0], page, delta=2.0)
            self.assertAlmostEqual(sizes[1], page / 2, delta=2.0)
            # That is what is seen, too.
            self.assertLess(self.middle(editor, 1).x(), width / 2 + 5)
            self.assertGreater(self.middle(editor, 1).x(), width / 2 - 25)
        self.assertEqual(changes, [])
        self.assertFalse(editor.document().isUndoAvailable())

    def test_a_click_selects_a_picture(self) -> None:
        editor = self.editor(f"a\n{LINE}\n\n![](picture-2.png \"30%\") b")
        for number, line in ((0, LINE), (1, '![](picture-2.png "30%")')):
            where = self.middle(editor, number)
            for _again in range(2):
                QTest.mouseClick(editor.viewport(), Qt.MouseButton.LeftButton, pos=where)
                QTest.qWait(QApplication.doubleClickInterval() + 20 if not _again else 0)
                self.assertEqual(editor.createMimeDataFromSelection().text(), line)
            QTest.mouseClick(editor.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(editor.viewport().width() - 5, where.y()))
            self.assertFalse(editor.textCursor().hasSelection())
        QTest.mouseClick(editor.viewport(), Qt.MouseButton.LeftButton, pos=self.middle(editor, 0))
        QTest.keyClick(editor, Qt.Key.Key_Delete)
        self.assertEqual(editor.toPlainText(), 'a\n\n\n![](picture-2.png "30%") b')

    def test_caption_and_width(self) -> None:
        editor = self.editor(f"a\n{LINE}\n")

        def answer(caption: str, width: str):
            def asked(dialog: PictureDialog):
                dialog.edit_caption.setText(caption)
                dialog.edit_width.setText(width)
                return QDialog.DialogCode.Accepted
            return patch.object(PictureDialog, "exec", asked)

        with answer("Fe [110], 5*3*2", "40"):
            QTest.mouseDClick(editor.viewport(), Qt.MouseButton.LeftButton, pos=self.middle(editor))
        line = editor.toPlainText().split("\n")[1]
        self.assertEqual(picture_line(line), notebook_page.PictureLine("picture-1.png", "Fe [110], 5*3*2", 40))
        self.assertEqual(self.seen(editor), f"a\n{SIGN}\n")
        editor.undo()
        self.assertEqual(editor.toPlainText(), f"a\n{LINE}\n")
        self.assertFalse(editor.document().isUndoAvailable())  # one step
        menu = editor.menu_at(self.middle(editor))
        self.addCleanup(dispose, menu)
        [entry] = [action for action in menu.actions() if action.text() == "Caption and Width…"]
        with answer("Picture 1", ""):
            entry.trigger()
        self.assertFalse(editor.document().isUndoAvailable())  # nothing was changed
        with patch.object(PictureDialog, "exec", return_value=QDialog.DialogCode.Rejected):
            entry.trigger()
        self.assertEqual(editor.toPlainText(), f"a\n{LINE}\n")
        menu = editor.menu_at(QPoint(editor.viewport().width() - 5, 5))
        self.addCleanup(dispose, menu)
        self.assertNotIn("Caption and Width…", [action.text() for action in menu.actions()])

    def test_a_changed_line_keeps_what_was_not_changed(self) -> None:
        line = '![Co *on* Fe](picture-1.png  "at 80 K")'
        self.assertEqual(changed_line(line, "Co on Fe", 0), line)
        self.assertEqual(changed_line(line, "Co on Fe", 50), '![Co *on* Fe](picture-1.png "50%")')
        self.assertEqual(changed_line('![a](p.png "50%")', "a", 0), "![a](p.png)")
        for caption in ("", "a ] b", "a [ b", "![x](y)", "Fe_07 _so_", "`q` <b> &amp; \\ ~~z~~", 'said "so"', "http://a.b"):
            with self.subTest(caption=caption):
                self.assertEqual(picture_line(changed_line("![old](p.png)", caption, 25)).caption, caption)
        self.assertEqual(changed_line("![old](p.png)", "Fe_07 [110]", 0), "![Fe_07 [110]](p.png)")

    def test_width_takes_only_a_share_of_the_page(self) -> None:
        dialog = PictureDialog('![a](picture-1.png "50%")')
        self.addCleanup(dispose, dialog)
        ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
        self.assertEqual(dialog.edit_width.text(), "50")
        for typed, good in (("0", False), ("", True), ("100", True), ("101", False), ("7", True)):
            dialog.edit_width.setText(typed)
            self.assertEqual(ok.isEnabled(), good, typed)

    def test_pictures_as_text(self) -> None:
        text = f"\U0001f600 a {LINE}{LINE}\nb"
        editor, other = self.editor(text), self.editor(LINE)
        menu = editor.menu_at(QPoint(5, 5))
        self.addCleanup(dispose, menu)
        entry = menu.actions()[-1]
        self.assertEqual((entry.text(), entry.isChecked()), ("Show Pictures as Text", False))
        entry.trigger()
        self.assertEqual((self.seen(editor), self.seen(other)), (text, LINE))
        self.assertEqual(self.seen(self.editor(text)), text)  # one opened later
        editor.moveCursor(QTextCursor.MoveOperation.End)
        editor.add_image(picture())
        self.assertNotIn(SIGN, self.seen(editor))
        after = editor.toPlainText()
        show_pictures_as_text(False)
        self.assertEqual(self.seen(editor).count(SIGN), 3)
        self.assertEqual(editor.toPlainText(), after)
        editor.undo()
        self.assertEqual(editor.toPlainText(), after)  # (it is a step of its own)

    def test_undo_of_return_over_a_picture_gives_it_back(self) -> None:
        # Where the selection went to an empty last line, the sign came back without its picture.
        text = f"a\n{LINE}\n"
        editor = self.editor(text)
        editor.selectAll()
        QTest.keyClick(editor, Qt.Key.Key_Return)
        self.assertEqual(editor.toPlainText(), "\n")
        editor.undo()
        self.assertEqual((editor.toPlainText(), self.seen(editor)), (text, f"a\n{SIGN}\n"))
        editor.redo()
        self.assertEqual(editor.toPlainText(), "\n")

    def test_the_first_sign_of_a_file_of_windows_stays(self) -> None:
        # Qt takes U+FEFF at the start of a text for a mark of how it is written, and left
        # it out; after U+FFFE it read all letters as others.
        for text in (
            "\ufeffFe L3", "\ufffeFe L3", "\ufeff", "\ufeff\ufeffFe", "Fe\r\n\ufeffCo", f"{LINE}\ufeffCo",
            "a\xa0\ufffeb", "Fe\ufeffCo", "\ufeff\U0001f600 Fe",
        ):
            editor = self.editor(text)
            self.assertEqual(editor.toPlainText(), text)
            self.assertFalse(editor.document().isUndoAvailable())
            editor.selectAll()
            editor.insert(text)
            self.assertEqual(editor.toPlainText(), text.replace("\r\n", "\n").replace("\xa0", " "))
            editor.undo()
            self.assertEqual(editor.toPlainText(), text)

    def test_a_picture_added_after_an_emoji_leaves_the_cursor_before_the_rest(self) -> None:
        for begun in ("Fe a", "\U0001f600 a", "\U0001f600\U0001f600 a"):
            editor = self.editor(f"{begun}b")
            cursor = editor.textCursor()
            cursor.setPosition(editor.document().characterCount() - 2)  # before the b
            editor.setTextCursor(cursor)
            self.assertTrue(editor.add_image(picture()))
            self.assertEqual(editor.toPlainText(), f"{begun}\n![Picture 3](picture-3.png)\nb")
            self.assertEqual((editor.textCursor().block().text(), editor.textCursor().positionInBlock()), ("b", 0))

    def test_a_new_line_in_the_text_of_another_program(self) -> None:
        editor = self.editor("\r\nb")  # Return did nothing on such an empty line
        QTest.keyClick(editor, Qt.Key.Key_Return)
        self.assertEqual(editor.toPlainText(), "\r\n\r\nb")
        editor.setPlainText("a\u2028b")
        editor.setTextCursor(editor._selected(2, 2))
        QTest.keyClick(editor, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(editor.toPlainText(), "a\u2028\nb")

    def test_as_text_keeps_the_spaces_of_a_caption(self) -> None:
        text = "![80\xa0K](picture-1.png)"
        editor = self.editor(text)
        for on in (True, False):
            show_pictures_as_text(on)
            self.assertEqual(editor.toPlainText(), text)

    def test_an_unreadable_picture_is_left_alone(self) -> None:
        editor = NotebookEditor("![a](picture-1.png)", {"picture-1.png": b"no picture"})
        self.addCleanup(dispose, editor)
        editor.show_all_pictures()
        self.assertFalse(editor.document().isUndoAvailable())

    def test_a_name_that_qt_reads_as_another_one(self) -> None:
        # Of a script: athina gives no such name.
        editor = NotebookEditor("![a](co%20fe.png)", {"co%20fe.png": png()})
        self.addCleanup(dispose, editor)
        self.assertEqual(editor.document().toRawText(), "![a](co%20fe.png)")

    def test_pictures_not_seen_for_long_are_made_again(self) -> None:
        editor = self.editor('![](picture-1.png "10%") ![](picture-2.png "10%")')
        with patch.object(notebook_editor, "DOTS_KEPT", 10):
            editor.viewport().grab()
        self.assertEqual(len(editor._drawer._drawn), 1)
        self.middle(editor, 0), self.middle(editor, 1)
        self.assertEqual(len(editor._drawer._drawn), 2)


if __name__ == "__main__":
    unittest.main()
