from __future__ import annotations

import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QCoreApplication, QEvent, QFileInfo
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileIconProvider, QWidget

from pyathina.cloud_files import (
    SF_DATALESS,
    BackgroundDownload,
    cloud_name,
    download_file,
    download_files,
    is_online_only,
    online_only_files,
)
from pyathina.workspace import ImportFileModel, NameOnlyIconProvider, import_icon_provider


def _stat(*, flags: int = 0, attributes: int = 0, mode: int = stat.S_IFREG):
    return SimpleNamespace(
        st_mode=mode, st_flags=flags, st_file_attributes=attributes, st_size=10
    )


class OnlineOnlyTests(unittest.TestCase):
    def test_online_only_from_metadata(self) -> None:
        cases = [
            (_stat(flags=SF_DATALESS), True),  # macOS: dataless
            (_stat(attributes=0x00400000), True),  # Windows: recall on access
            (_stat(), False),
            (_stat(flags=SF_DATALESS, mode=stat.S_IFDIR), False),
        ]
        for info, expected in cases:
            with patch("pyathina.cloud_files.os.stat", return_value=info):
                self.assertIs(is_online_only("/data/scan.dat"), expected)
        with patch("pyathina.cloud_files.os.stat", side_effect=OSError):
            self.assertFalse(is_online_only("/missing.dat"))

    def test_online_only_files_keeps_order_without_repeats(self) -> None:
        online = {"/d/b.dat", "/d/c.dat"}
        with patch(
            "pyathina.cloud_files.is_online_only",
            side_effect=lambda path: Path(path).as_posix() in online,
        ):
            found = online_only_files(["/d/a.dat", "/d/c.dat", "/d/b.dat", "/d/c.dat"])
        self.assertEqual(found, [Path("/d/c.dat"), Path("/d/b.dat")])

    def test_cloud_name_for_messages(self) -> None:
        home = "/Users/me/Library"
        self.assertEqual(
            cloud_name(f"{home}/CloudStorage/OneDrive-LundUniversity/a.dat"), "OneDrive"
        )
        self.assertEqual(
            cloud_name(f"{home}/CloudStorage/GoogleDrive-me@x.org/a.dat"), "Google Drive"
        )
        self.assertEqual(
            cloud_name(f"{home}/Mobile Documents/com~apple~CloudDocs/a.dat"),
            "iCloud Drive",
        )
        self.assertEqual(cloud_name("C:/Users/me/OneDrive - Lund/a.dat"), "OneDrive")
        self.assertEqual(cloud_name("/tmp/a.dat"), "the cloud")

    def test_download_files_reports_and_stops_between_files(self) -> None:
        fetched: list[Path] = []
        reports: list[tuple[int, int, str | None]] = []
        done = download_files(
            ["/d/a.dat", "/d/b.dat"],
            progress=lambda d, t, p: reports.append((d, t, p.name if p else None)),
            download=fetched.append,
        )
        self.assertTrue(done)
        self.assertEqual(fetched, [Path("/d/a.dat"), Path("/d/b.dat")])
        self.assertEqual(reports, [(0, 2, "a.dat"), (1, 2, "b.dat"), (2, 2, None)])

        fetched.clear()
        stop_after_first = lambda: len(fetched) == 1  # noqa: E731
        self.assertFalse(
            download_files(
                ["/d/a.dat", "/d/b.dat"],
                cancelled=stop_after_first,
                download=fetched.append,
            )
        )
        self.assertEqual(fetched, [Path("/d/a.dat")])

    def test_download_file_reads_a_local_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.dat"
            path.write_bytes(b"\x00" * 100)
            download_file(path)  # one byte; the file is not online-only


class BackgroundDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _run(self, job: BackgroundDownload, results: list) -> None:
        job.start()
        for _attempt in range(250):
            if results:
                break
            QTest.qWait(10)

    def test_reports_in_the_gui_thread(self) -> None:
        gui_thread = threading.get_ident()
        threads: list[int] = []
        progress: list[tuple[int, int, str]] = []
        results: list[str] = []

        def on_done(error: str) -> None:
            threads.append(threading.get_ident())
            results.append(error)

        job = BackgroundDownload(
            ["/d/a.dat"],
            on_progress=lambda *args: progress.append(args),
            on_done=on_done,
            download=lambda path: threads.append(threading.get_ident()),
        )
        self._run(job, results)
        self.assertEqual(results, [""])
        # The download ran on another thread; the report came back here.
        self.assertNotEqual(threads[0], gui_thread)
        self.assertEqual(threads[1], gui_thread)
        self.assertEqual(progress, [(0, 1, "a.dat"), (1, 1, "")])
        self.assertTrue(job.finished)

    def test_failure_names_the_file(self) -> None:
        def fail(path: Path) -> None:
            raise OSError("The network went away")

        results: list[str] = []
        job = BackgroundDownload(["/d/a.dat"], on_done=results.append, download=fail)
        self._run(job, results)
        self.assertEqual(results, ["a.dat: The network went away"])

    def test_cancel_stops_before_the_next_file(self) -> None:
        results: list[str] = []
        fetched: list[Path] = []
        job = BackgroundDownload(
            ["/d/a.dat", "/d/b.dat"],
            on_done=results.append,
            download=lambda path: (fetched.append(path), job.cancel()),
        )
        self._run(job, results)
        self.assertEqual(results, ["cancelled"])
        self.assertEqual(fetched, [Path("/d/a.dat")])


class ImportListIconTests(unittest.TestCase):
    """Listing a folder must not read files: for an online-only file, a
    read downloads it."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_types_and_icons_come_from_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # A .dat whose bytes say PDF: guessing from contents would say so.
            path = Path(directory) / "scan.dat"
            path.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\n")
            other = Path(directory) / "notes.abc"
            other.write_text("text")
            provider = NameOnlyIconProvider()
            info = QFileInfo(str(path))
            # Qt's own provider read it: "Portable Document Format" or
            # "PDF document", depending on its MIME database.
            self.assertRegex(
                QFileIconProvider().type(info), r"(?i)pdf|portable document"
            )
            self.assertEqual(provider.type(info), "Elmitec DAT")
            self.assertEqual(provider.type(QFileInfo(str(other))), "ABC file")
            self.assertEqual(provider.type(QFileInfo(directory)), "Folder")
            self.assertFalse(provider.icon(info).isNull())
            self.assertFalse(provider.icon(QFileInfo(directory)).isNull())

    def test_import_list_uses_names_only(self) -> None:
        model = ImportFileModel()
        self.assertIsInstance(model.iconProvider(), NameOnlyIconProvider)
        self.assertIs(model.iconProvider(), import_icon_provider())  # one for all

    def test_a_list_whose_python_side_is_gone_still_has_its_provider(self) -> None:
        # deleteLater() gives the window to C++; with no event loop running
        # it stays, while its Python side (the model's) is collected. The
        # list still watches its folder: a change there asks the provider,
        # which was deleted with the Python side (a crash).
        import gc
        import time

        def events(seconds: float) -> None:
            # Not QTest.qWait, which would run the deletion.
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                self.app.processEvents()
                time.sleep(0.01)

        with tempfile.TemporaryDirectory() as directory:
            window = QWidget()
            model = ImportFileModel(window)
            model.setRootPath(directory)
            events(0.2)
            window.deleteLater()
            del window, model
            gc.collect()
            for index in range(10):
                (Path(directory) / f"new_{index}.dat").write_text("x")
                events(0.05)  # no crash
            # Now delete the window, before its folder goes.
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    unittest.main()
