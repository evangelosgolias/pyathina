"""Help > Report a Problem… and Report… in the message of an unexpected
error: an e-mail in the user's mail program, without names of folders."""

from __future__ import annotations

import logging
import os
import unittest
from time import perf_counter
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import __version__, diagnostics, problem_report
from pyathina.problem_report import ADDRESS, ReportDialog, tell_of_error
from tests.qt_cleanup import dispose


class LastErrorTests(unittest.TestCase):
    def test_names_of_folders_and_files_are_left_out(self) -> None:
        for text, told in (
            ("cannot read '/data/2026/Fe Co/a b.h5'", "cannot read '…'"),
            (r"cannot read 'C:\data\Fe.h5' now", "cannot read '…' now"),
            ("Fe_12.dat is damaged", "… is damaged"),
            ("no room on /Volumes/Fe/x", "…"),
            ("Fe Co 12 run 3.H5 holds no spectrum", "… holds no spectrum"),
            ("'Fe Co 12.H5' holds no spectrum", "'…' holds no spectrum"),
            ("/Users/me/My Data/Fe Co/run 12.h5 is empty\nline 2", "… is empty\nline 2"),
            (r"C:\Users\Me Too\OneDrive - Lab\Fe 3\run 12.h5: no", "… no"),
            ("'NoneType' object has no attribute 'flags'", "'NoneType' object has no attribute 'flags'"),
            ("shapes (3,4) and (3,5): 1/nm, np.float64", "shapes (3,4) and (3,5): 1/nm, np.float64"),
        ):
            with self.subTest(text):
                self.assertEqual(diagnostics.without_places(text), told)

    def test_the_place_in_the_code_and_what_it_said(self) -> None:
        last = diagnostics._LastError()
        logger = logging.Logger("pyathina.test")
        logger.addHandler(last)
        logger.warning("no error")
        self.assertEqual(last.told, "")
        try:
            exec(compile("def mine():\n    raise ValueError('/data/Fe/x.h5 is empty')\nmine()", "/data/Fe/macro_12.py", "exec"))
        except ValueError:
            logger.exception("Open of %s failed", "Fe_12")
        lines = last.told.split("\n")
        self.assertRegex(lines[0], r"^\d\d:\d\d Open of %s failed$")
        self.assertRegex(lines[1], r"^  test_problem_report\.py, line \d+, in test_the_place")
        self.assertEqual(lines[2:], ["  other code", "  other code", "ValueError: … is empty"])


    def told(self, error: Exception) -> str:
        last = diagnostics._LastError()
        last.emit(logging.makeLogRecord({"msg": "Failed", "exc_info": (type(error), error, None)}))
        return last.told.split("\n", 1)[1]

    def test_errors_that_are_hard_to_tell(self) -> None:
        class Mute(Exception):
            def __str__(self) -> str:
                raise RuntimeError

        self.assertEqual(self.told(Mute()), "Mute: (no text)")
        self.assertEqual(diagnostics._said(Mute()), "(no text)")
        for name in ("Fe Co 12", "Fe\\Co"):  # no ending; written with two signs
            self.assertEqual(self.told(FileNotFoundError(2, "No such file", name)), "FileNotFoundError: [Errno 2] No such file: '…'")
        before = perf_counter()
        self.assertLess(len(self.told(ValueError("x" * 1_000_000))), 600)  # an hour, as it grew with the square
        self.assertLess(len(self.told(ValueError("/" * 1_000_000))), 600)
        self.assertLess(perf_counter() - before, 5.0)


class ReportDialogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        told = patch.object(diagnostics._last_error, "told", "21:38 Uncaught exception\nAttributeError: µ & 100 % = ?")
        told.start()
        self.addCleanup(told.stop)
        self.dialog = ReportDialog()
        self.addCleanup(dispose, self.dialog)
        clipboard = patch("pyathina.problem_report.QApplication.clipboard")
        self.clipboard = clipboard.start().return_value
        self.addCleanup(clipboard.stop)

    def sent(self, opened: bool = True) -> tuple[str, dict]:
        with patch.object(problem_report.QDesktopServices, "openUrl", return_value=opened) as opener:
            QTest.mouseClick(self.dialog.btn_send, Qt.MouseButton.LeftButton)
        link = urlsplit(bytes(opener.call_args.args[0].toEncoded()).decode("ascii"))
        return link, {key: value[0] for key, value in parse_qs(link.query).items()}

    def test_the_mail_program_gets_all_of_it(self) -> None:
        self.dialog.edit_did.setPlainText("Clicked a & b\nthen + twice")
        self.dialog.edit_happened.setPlainText("50 % of «Fe» was gone?")
        link, mail = self.sent()
        self.assertEqual((link.scheme, link.path), ("mailto", ADDRESS))
        self.assertEqual(mail["subject"], f"athina {__version__}: a problem")
        self.assertEqual(mail["body"].replace("\r\n", "\n"), self.dialog.text())
        for part in ("Clicked a & b\nthen + twice", "50 % of «Fe» was gone?", f"athina {__version__}, ", "µ & 100 % = ?"):
            self.assertIn(part, self.dialog.text())
        self.assertIn("Send the e-mail that opened", self.dialog.lbl_note.text())
        self.clipboard.setText.assert_not_called()

    def test_signs_that_no_mail_can_hold(self) -> None:
        self.dialog.edit_did.setPlainText("a name of Linux: Sch\udcf6n")
        self.assertIn("Sch?n", self.sent()[1]["body"])

    def test_a_long_report_is_copied(self) -> None:
        self.dialog.edit_did.setPlainText("Clicked. " * 400)
        link, mail = self.sent()
        self.assertLess(len(link.geturl()), problem_report.LONGEST_LINK)
        self.assertIn("paste the report here", mail["body"])
        self.clipboard.setText.assert_called_once_with(self.dialog.text())

    def test_without_a_mail_program(self) -> None:
        self.sent(opened=False)
        self.assertIn(ADDRESS, self.dialog.lbl_note.text())
        QTest.mouseClick(self.dialog.btn_copy, Qt.MouseButton.LeftButton)
        self.clipboard.setText.assert_called_once_with(self.dialog.text())

    def test_report_in_the_message_of_an_error(self) -> None:
        for button, wanted in (("OK", 0), ("Report…", 1)):
            with self.subTest(button), patch("pyathina.problem_report.run_dialog") as ran:
                seen = []

                def press() -> None:
                    box = self.app.activeModalWidget()
                    if not isinstance(box, QMessageBox):
                        QTimer.singleShot(5, press)
                        return
                    seen.append(box.text())
                    QTest.mouseClick(next(one for one in box.buttons() if one.text().replace("&", "") == button), Qt.MouseButton.LeftButton)

                QTimer.singleShot(0, press)
                tell_of_error("AttributeError: no flags")
                self.assertEqual(ran.call_count, wanted)
                self.assertIn("AttributeError: no flags", seen[0])


if __name__ == "__main__":
    unittest.main()
