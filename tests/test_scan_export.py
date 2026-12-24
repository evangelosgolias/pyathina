"""Export ▾ in File > Scan List… (pyathina.scan_export): the table and the
summary of the beamtime."""

from __future__ import annotations

import csv
import importlib.util
import io
import os
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QRect, QSize, Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from pyathina import app_scans, scan_export, scan_window
from pyathina.background_run import WorkProgressDialog
from pyathina.scan_export import about, pictures_of, summary_of, table_of
from pyathina.scan_window import Row
from pyathina.scans import NOTES_NAME, ImageFile, Scan, scan_name, scans_of
from pyathina.theme import apply_appearance
from tests.cloud_drive import CloudDrive
from tests.test_scan_window import SESSION, ScanCase, write_dat, write_scan

HAS_QTPDF = importlib.util.find_spec("PyQt6.QtPdf") is not None


def made_up(scan_id: str, count: int = 3, *, day: int = 12, note: str = "", marked: bool = False) -> Row:
    files = [
        ImageFile(name := f"202606{day}_1015{second:02}-{SESSION}-{scan_id}.dat", 1000, float(second), scan_name(name))
        for second in range(count)
    ]
    [scan] = scans_of(f"/data/{scan_id} Fe", f"{scan_id} Fe", files)
    return Row(scan, "finished", note, marked)


def read(data: bytes, delimiter: str = ",") -> list[list[str]]:
    return list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter=delimiter))


class TableTests(unittest.TestCase):
    def test_all_columns(self) -> None:
        rows = [made_up("0390", note="5 µm; \"good\"\nsecond line", marked=True), made_up("0389", 1, note="-5 V bias")]
        rows.append(Row(Scan("/data", "3-4.tif", (ImageFile("3-4.tif", 12_345_678, 86400.0),)), "", "=1+1", False))
        data = table_of(rows, ";")
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        titles, *found = read(data, ";")
        self.assertEqual(titles, ["ScanID", "Started", "Path", "Files", "Size (bytes)", "State", "Notes", "Marked"])
        self.assertEqual(found[0], [
            "\t0390", "2026-06-12 10:15:00", "0390 Fe", "3", "3000", "finished", "5 µm; \"good\"\nsecond line", "yes",
        ])
        self.assertEqual(found[1][-2:], [" -5 V bias", ""])
        self.assertEqual((found[2][0], found[2][2], found[2][4], found[2][6]), ("", "3-4.tif", "12345678", " =1+1"))


@unittest.skipUnless(HAS_QTPDF, "PyQt6.QtPdf is not here")
class SummaryTests(ScanCase):
    def pages(self, data: bytes) -> tuple[list[str], list[QImage]]:
        """The text of each page, and how it looks."""
        from PyQt6.QtPdf import QPdfDocument

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.pdf"
            path.write_bytes(data)
            document = QPdfDocument(self.window)
            self.assertEqual(document.load(str(path)), QPdfDocument.Error.None_)
            numbers = range(document.pageCount())
            texts = [document.getAllText(page).text() for page in numbers]
            images = [document.render(page, QSize(595, 842)) for page in numbers]
            self.assertEqual({document.pagePointSize(page).toSize().height() for page in numbers}, {842})  # A4
            document.close()
            document.deleteLater()
        return texts, images

    def test_every_row_whole_on_a_page_with_its_note(self) -> None:
        rows = [
            made_up(
                f"{390 + number:04}", day=12 + number // 6, marked=number == 2,
                note=f"begins {number} " + "good and bright " * 9 * (number % 4) + f"ends {number}",
            )
            for number in range(17)
        ]
        gray = np.full((512, 400), 128, np.uint8)
        texts, _images = self.pages(summary_of("beamtime June", rows, [gray] * 8 + ["online only"] * 9, 20))
        self.assertIn("beamtime June", texts[0])
        first = " ".join(texts[0].split())
        self.assertIn("12 Jun 2026 to 14 Jun 2026 · 17 scans (of 20 rows in the list) · 1 marked", first)
        self.assertGreater(len(texts), 2)
        for page, text in enumerate(texts, start=1):
            self.assertEqual(text.split()[-1] if page > 1 else str(page), str(page))
        for number, row in enumerate(rows):
            on = [page for page, text in enumerate(texts) if f"{row.scan.scan_id} Fe" in text]
            self.assertEqual(len(on), 1)
            words = " ".join(texts[on[0]].split())
            for said in (f"begins {number} ", f"ends {number}", "3 files", "3 kB", "finished"):
                self.assertIn(said, words)
        self.assertIn("online only", texts[-1])

    def test_a_note_longer_than_a_page(self) -> None:
        words = [f"word{number}" for number in range(2500)]
        rows = [made_up("0390"), made_up("0391", note=" ".join(words)), made_up("0392")]
        texts, _images = self.pages(summary_of("June", rows, ["x"] * 3, 3))
        self.assertGreater(len(texts), 2)
        found = " ".join(texts).split()
        self.assertEqual([word for word in found if word.startswith("word")], words)
        self.assertIn("0392", found)

    def test_a_long_reason_begins_in_its_frame(self) -> None:
        [text], _images = self.pages(summary_of("June", [made_up("0390")], ["wrong " + "folder/ " * 200], 1))
        self.assertIn("wrong", text)
        self.assertIn(text.count("folder/"), range(5, 100))  # as many as there is room for

    def test_an_emoji_is_not_left_out(self) -> None:
        def ink(note: str) -> int:
            _texts, [page] = self.pages(summary_of("June", [made_up("0390", note=note)], [np.zeros((8, 8), np.uint8)], 1))
            below = page.copy(QRect(165, 100, 200, 60))  # where the notes are
            return sum(below.pixelColor(x, y).alpha() > 0 for x in range(below.width()) for y in range(below.height()))

        self.assertGreater(ink("good \U0001f600"), ink("good "))

    def test_paper_is_light_in_the_dark_look(self) -> None:
        self.addCleanup(apply_appearance, "light")
        apply_appearance("dark")
        _texts, [page] = self.pages(summary_of("June", [made_up("0390", note="good")], [np.zeros((8, 8), np.uint8)], 1))
        image = QImage(page.size(), QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        from PyQt6.QtGui import QPainter

        painter = QPainter(image)
        painter.drawImage(0, 0, page)
        painter.end()
        self.assertEqual(image.pixelColor(400, 600), QColor("white"))
        title = image.copy(QRect(56, 56, 200, 25))
        self.assertLess(min(title.pixelColor(x, y).lightness() for x in range(200) for y in range(25)), 80)

    def test_the_pictures(self) -> None:
        paths = write_scan(self.root / "a", "0390", 5)
        write_scan(self.root / "b", "0391", 3, minutes=5)
        write_scan(self.root / "c", "0392", 3, minutes=9)
        write_dat(self.root / "stack.dat", 7, images=5)
        noisy = np.random.default_rng(1).normal(100, 10, (5, 20, 30)).astype(np.float32)
        import tifffile

        tifffile.imwrite(self.root / "layers.tif", noisy, photometric="minisblack")
        scans = {scan.scan_id or scan.path: scan for scan in self.open().model.rows}
        CloudDrive(self, scans["0391"].paths[1])
        Path(scans["0392"].paths[1]).unlink()
        names, progress = ("0390", "0391", "0392", "layers.tif"), []
        with patch.object(scan_export, "read_small", wraps=scan_export.read_small) as reader:
            found = pictures_of([Row(scans[name], "", "", False) for name in names], None, lambda *at: progress.append(at))
        self.assertEqual(reader.call_args_list[0].args[0], str(paths[2]))  # the middle one
        self.assertEqual(found[1:3], ["online only", "the file is not there now"])
        np.testing.assert_array_equal(found[3], scan_window.small_image(noisy[2]))
        self.assertEqual(progress, [(at, 4) for at in range(5)])


class ExportTests(ScanCase):
    def setUp(self) -> None:
        super().setUp()
        for number, scan_id in enumerate(("0390", "0391", "0392")):
            write_scan(self.root / f"{scan_id} Fe", scan_id, 3, minutes=5 * number)
        self.out = self.root.parent / "out"
        self.out.mkdir()
        self.open()
        self.type("0391", "good")

    def export(self, kind: str, name: str) -> Path:
        """Choose the entry of the menu, and this name in the dialog."""
        with patch.object(app_scans.QFileDialog, "getSaveFileName", return_value=(str(self.out / name), "")) as asked:
            menu = self.scans._export_menu()
            next(action for action in menu.actions() if kind in action.text()).trigger()
            menu.deleteLater()
        self.asked = asked
        return self.out / name

    def test_the_rows_that_are_shown_in_their_order(self) -> None:
        path = self.export("CSV", "all.csv")
        self.assertEqual(Path(self.asked.call_args.args[2]).name, "20260610 scans.csv")
        self.assertEqual([line[0] for line in read(path.read_bytes())[1:]], ["\t0392", "\t0391", "\t0390"])
        self.assertIn("Exported all.csv", self.scans.lbl_state.text())
        self.list.header().setSortIndicator(scan_window.SCAN_ID, Qt.SortOrder.AscendingOrder)
        self.choose("0392", "0390")
        self.assertEqual([action.text() for action in self.scans._export_menu().actions()], [
            "PDF of 2 Selected Rows…", "Table of 2 Selected Rows (CSV)…",
        ])
        self.assertEqual([line[0] for line in read(self.export("CSV", "some.csv").read_bytes())[1:]], ["\t0390", "\t0392"])
        self.choose("0392")
        self.scans.cmb_show.setCurrentText("With notes")
        self.assertEqual([action.text() for action in self.scans._export_menu().actions()], ["PDF…", "Table (CSV)…"])
        path = self.export("CSV", "notes").with_name("notes.csv")
        self.assertEqual([line[-2:] for line in read(path.read_bytes())[1:]], [["good", ""]])
        self.scans.edit_filter.setText("nothing like this")
        self.assertFalse(self.scans.btn_export.isEnabled())

    def test_the_summary(self) -> None:
        path = self.export("PDF", "June.pdf")
        self.assertTrue(path.read_bytes().startswith(b"%PDF"))
        self.assertEqual([one.name for one in self.out.iterdir()], ["June.pdf"])
        self.until(lambda: self.scans.preview._reads)  # the preview goes on

    def test_cancel(self) -> None:
        (self.out / "June.pdf").write_bytes(b"before")
        hangs, begun = threading.Event(), threading.Event()
        self.addCleanup(hangs.set)

        def read_small(*_args):
            begun.set()
            hangs.wait(20)
            raise OSError

        def stop() -> None:
            dialog = self.scans.findChild(WorkProgressDialog)
            if begun.is_set() and dialog is not None and dialog.isVisible():
                dialog.request_stop()
            else:
                app_scans.QApplication.processEvents()
                scan_window.QTimer.singleShot(5, stop)

        scan_window.QTimer.singleShot(0, stop)
        with patch.object(scan_export, "read_small", read_small):
            self.export("PDF", "June.pdf")
        self.assertEqual((self.out / "June.pdf").read_bytes(), b"before")
        self.assertIn("Cancelled", self.scans.lbl_state.text())

    def test_what_is_there_is_not_lost(self) -> None:
        notes = (self.root / NOTES_NAME).read_bytes()
        self.out = self.root
        with patch.object(QMessageBox, "warning") as warned:
            self.export("CSV", NOTES_NAME.lower())
        warned.assert_called_once()
        self.assertEqual((self.root / NOTES_NAME).read_bytes(), notes)
        there = self.root / "table.csv"
        there.write_text("before")
        with patch("pyathina.export_dialogs.ask_replace_file", return_value=False) as asked:
            self.export("CSV", "table")  # (the dialog has asked about "table", which is not there)
        asked.assert_called_once()
        self.assertEqual(there.read_text(), "before")
        with patch.object(app_scans, "table_of", side_effect=OSError(28, "No space left")), patch.object(QMessageBox, "warning") as warned:
            self.export("CSV", "table.csv")
        self.assertIn("No space left", warned.call_args.args[2])
        self.assertEqual(there.read_text(), "before")

    def test_the_button_opens_the_menu(self) -> None:
        with patch.object(scan_window.QMenu, "popup") as popup:
            QTest.mouseClick(self.scans.btn_export, Qt.MouseButton.LeftButton)
        popup.assert_called_once()


class AboutTests(unittest.TestCase):
    def test_the_days_and_the_count(self) -> None:
        image = Row(Scan("/data", "a.tif", (ImageFile("a.tif", 1, datetime(2026, 6, 14, 12).timestamp()),)), "", "", False)
        self.assertEqual(about([made_up("0390")], 1), "12 Jun 2026  ·  1 scan")
        self.assertEqual(
            about([made_up("0390"), image], 5),
            "12 Jun 2026 to 14 Jun 2026  ·  1 scan and 1 single image (of 5 rows in the list)",
        )


if __name__ == "__main__":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    unittest.main()
