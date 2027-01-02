"""File > Scan List… (pyathina.scan_window, pyathina.app_scans): the list, the
looks at the folder, the images beside it, the notes typed in it, importing. What
is found and written, without a window, is in test_scans."""

from __future__ import annotations

import errno
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import tifffile
from PyQt6.QtCore import QEvent, QModelIndex, QPoint, Qt, QTimer, qInstallMessageHandler
from PyQt6.QtGui import QKeyEvent, QStandardItemModel
from PyQt6.QtTest import QAbstractItemModelTester, QTest
from PyQt6.QtWidgets import QApplication, QHeaderView, QMessageBox, QPushButton

from pyathina import app_scans, command_search, io as pyathina_io, scan_window
from pyathina.app_scan_notes import add_scan_notes, kept_scan_notes
from pyathina.background_run import WorkProgressDialog
from pyathina.experiment import USER_NOTE_METADATA_KEY, Experiment
from pyathina.image_export import export_image_item
from pyathina.models import ImageStack
from pyathina.preferences import PREFERENCES_KEY, Preferences, PreferencesDialog
from pyathina.scan_window import (
    COLUMNS_BEFORE_KEY,
    COLUMNS_KEY,
    FILES,
    FOLDER_KEY,
    LOOK_KEY,
    MARK,
    NOTES,
    PATH,
    SCAN_ID,
    SIZE,
    STARTED,
    STATE,
    TITLES,
    Box,
    Looker,
    OneAtATime,
    Preview,
    Previews,
    ScanList,
    ScanModel,
    header_text,
    small_image,
)
from pyathina.scan_patterns import ScanLine
from pyathina.scans import (
    BEING_TYPED,
    IN_THE_FOLDER,
    NOTES_NAME,
    ImageFile,
    LocalNotes,
    Notes,
    NotesTable,
    Scan,
    scan_name,
    scans_of,
)
from pyathina.settings import app_settings
from pyathina.theme import apply_appearance, tokens
from pyathina.ui_features import CommandPaletteDialog
from tests import nexus_files
from tests.cloud_drive import CloudDrive
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_elmitec import _file_header, _image_header

START = datetime(2026, 6, 12, 10, 15, 30)
SESSION = "20260610"


def write_dat(path: Path, value: int = 7, *, side: int = 8, images: int = 1) -> None:
    """An Elmitec file whose pixels are ``value``, value + 1…, for its images."""
    raw = _file_header(width=side, height=side, images=images)
    for number in range(images):
        raw += _image_header(start_voltage=2.2 + number) + np.full((side, side), value + number, "<u2").tobytes()
    path.write_bytes(raw)


def write_scan(folder: Path, scan_id: str, count: int, *, first: int = 0, minutes: float = 0, gap: float = 3.0, session: str = SESSION) -> list[Path]:
    """Files ``first`` to ``count`` of a scan; the pixels of each are its number."""
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for number in range(first, count):
        at = START + timedelta(minutes=minutes, seconds=gap * number)
        made.append(folder / f"{at:%Y%m%d_%H%M%S}-{session}-{scan_id}.dat")
        write_dat(made[-1], number)
        os.utime(made[-1], (at.timestamp(), at.timestamp()))
    return made


class _System:
    """The module os of another system, as far as its name goes."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __getattr__(self, name: str):
        return getattr(os, name)


class Drive:
    """``os.scandir`` of a drive that is slow, hangs, or goes: under ``root``."""

    def __init__(self, test, root: Path) -> None:
        self.root, self.real = str(root), os.scandir
        self.takes = 0.0
        self.listed: list[str] = []
        self.error: Exception | None = None
        self.at_once = self.most_at_once = self.hanging = 0
        self._answers = threading.Event()
        self._answers.set()
        self._lock = threading.Lock()
        patcher = patch("os.scandir", self._scandir)
        patcher.start()
        test.addCleanup(patcher.stop)
        test.addCleanup(self.answer)

    def hang(self) -> None:
        """Every look that begins from now on waits for the answer (``hanging``
        of them); one that has begun goes on to its end."""
        with self._lock:
            self._answers.clear()

    def answer(self) -> None:
        self._answers.set()

    def _scandir(self, path):
        if not str(path).startswith(self.root):
            return self.real(path)
        with self._lock:
            self.listed.append(os.path.relpath(path, self.root))
            self.at_once += 1
            self.most_at_once = max(self.most_at_once, self.at_once)
            hangs = not self._answers.is_set()
            self.hanging += hangs
        try:
            if hangs:
                self._answers.wait(20)
            time.sleep(self.takes)
            if self.error is not None:
                raise self.error
            return self.real(path)
        finally:
            with self._lock:
                self.at_once -= 1
                self.hanging -= hangs


class Reader:
    """athina's reader, which waits for :meth:`let` before each file."""

    def __init__(self, test, *, waits: bool = True) -> None:
        self.real = scan_window.load_stack_auto
        self.read: list[str] = []
        self.at_once = self.most_at_once = 0
        self._free = threading.Semaphore(0 if waits else 100_000)
        self._lock = threading.Lock()
        patcher = patch.object(scan_window, "load_stack_auto", self._load)
        patcher.start()
        test.addCleanup(patcher.stop)
        test.addCleanup(self.let, 100_000)

    def let(self, count: int) -> None:
        self._free.release(count)

    def _load(self, path, **options):
        with self._lock:
            self.read.append(os.path.basename(path))
            self.at_once += 1
            self.most_at_once = max(self.most_at_once, self.at_once)
        self._free.acquire()
        with self._lock:
            self.at_once -= 1
        return self.real(path, **options)


class ScanCase(MainWindowTestCase):
    CLEAR_SETTINGS = ("scan_list", "window_geometry", PREFERENCES_KEY)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(os.path.realpath(folder.name)) / "20260610"
        self.root.mkdir()
        settings = tempfile.TemporaryDirectory()
        self.addCleanup(settings.cleanup)
        self.local = LocalNotes(Path(settings.name) / "pyathina" / NOTES_NAME)
        patcher = patch("pyathina.app_scans.local_notes_path", return_value=self.local.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.scans = None
        self.addCleanup(self._close_scans)

    def _close_scans(self) -> None:
        """The window's threads have ended, and none begins again."""
        if self.scans is not None:
            scans = self.scans
            scans.close()
            self.until(lambda: not (scans.threads() or scans._writer.running or scans._marker.running))

    def until(self, ready, seconds: float = 10.0) -> None:
        def now() -> bool:
            try:
                return ready()
            except PermissionError:  # Windows, while athina puts a new file in the place of the one that is read
                return False

        self.assertTrue(self._wait_until(now, seconds))

    def open(self, folder: Path | None = None, *, look: bool = True):
        """The window with what is in the folder, as after the first look."""
        self.window.action_scan_list.trigger()
        self.scans = self.window.scan_window
        self.list, self.model = self.scans.list, self.scans.model
        self.scans.set_folder(str(folder or self.root))
        if look:
            self.until(lambda: self.scans._last_look is not None and self.scans.looker.going is None)
        return self.scans

    def look(self, everything: bool = False) -> None:
        before = self.scans._last_look
        self.scans.looker.look(everything)
        self.until(lambda: self.scans._last_look is not before and self.scans.looker.going is None)

    def row(self, name: str) -> int:
        return next(row for row, scan in enumerate(self.model.rows) if name in (scan.scan_id, scan.path))

    def choose(self, *names: str) -> None:
        self.list.selectionModel().clearSelection()
        flags = self.list.selectionModel().SelectionFlag
        for name in names:
            index = self.model.index(self.row(name), SCAN_ID)
            self.list.selectionModel().setCurrentIndex(index, flags.Select | flags.Rows)

    def texts(self, column: int) -> dict[str, str]:
        return {scan.scan_id or scan.path: self.model.text(scan, column) for scan in self.model.rows}

    def names(self) -> list[str]:
        return [scan.scan_id or scan.path for scan in self.model.rows]

    def type(self, name: str, text: str) -> None:
        """Type a note with the keyboard."""
        self.choose(name)
        QTest.keyClick(self.list, Qt.Key.Key_Return)
        editor = self.list.cells.editor
        editor.selectAll()
        QTest.keyClicks(editor, text) if text else QTest.keyClick(editor, Qt.Key.Key_Delete)
        QTest.keyClick(editor, Qt.Key.Key_Return)
        self.until(lambda: not self.list.is_typing() and not self.scans._writer.running)

    def items(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def said(self) -> str:
        return self.scans.lbl_state.text()


class WindowTests(ScanCase):
    def test_it_is_in_the_file_menu_and_found_by_its_words(self) -> None:
        self.assertEqual(self.window.action_scan_list.text(), "Scan List…")
        self.assertIn(self.window.action_scan_list, self.window.file_menu.actions())
        dialog = CommandPaletteDialog(self.window._commands_to_search(), set(), [], self.window)
        self.addCleanup(dialog.deleteLater)
        for words in ("scan", "beamline", "watch folder", "lab book", "labbook", "new files", "ScanID", "raw", "scan list"):
            with self.subTest(words):
                dialog.search.setText(words)
                rows = [dialog.results.topLevelItem(row) for row in range(dialog.results.topLevelItemCount())]
                self.assertIn("action_scan_list", [dialog._id(row) for row in rows][:3])
        for words, first in (("scan", "action_scan_list"), ("browse", "data_browser"), ("log", "action_new_notebook")):
            dialog.search.setText(words)
            self.assertEqual(dialog._id(dialog.results.topLevelItem(0)), first)
        self.assertIn("action_scan_list", command_search.WORDS)

    def test_one_window_not_modal_with_its_place(self) -> None:
        scans = self.open()
        self.assertEqual((scans.windowTitle(), scans.isModal(), scans.isWindow()), ("Scan List", False, True))
        scans.resize(700, 420)
        scans.close()
        self.assertTrue(app_settings().value("window_geometry/scan_list"))
        self.window.show_scan_list()
        self.assertIs(self.window.scan_window, scans)
        self.assertEqual((scans.width(), scans.height()), (700, 420))

    def test_the_rows(self) -> None:
        write_scan(self.root / "#0 XAS LH" / "raw", "0390", 5)
        write_scan(self.root / "#1 XAS LV" / "raw", "0391", 3, minutes=11)
        write_dat(self.root / "overview FOV 50.dat")
        long_ago = datetime(2026, 4, 28, 18, 5).timestamp()
        os.utime(self.root / "overview FOV 50.dat", (long_ago, long_ago))
        (self.root / "log.txt").write_text("no image")
        self.open()
        self.assertEqual([self.model.headerData(at, Qt.Orientation.Horizontal) for at in range(8)], list(TITLES))
        year = "" if datetime.now().year == 2026 else " 2026"
        self.assertEqual(
            [[self.model.index(row, column).data() for column in range(7)] for row in range(3)],
            [
                ["0391", f"12 Jun{year} 10:26", "#1 XAS LV/raw", "3", "1.6 kB".replace("1.6", "2"), "running?", ""],
                ["0390", f"12 Jun{year} 10:15", "#0 XAS LH/raw", "5", "3 kB", "finished", ""],
                ["", f"28 Apr{year} 18:05", "overview FOV 50.dat", "1", "520 B", "", ""],
            ],
        )
        self.assertEqual(self.names(), ["0391", "0390", "overview FOV 50.dat"])  # the newest first
        self.assertIn("12", self.model.index(0, STARTED).data(Qt.ItemDataRole.ToolTipRole))
        self.assertEqual(self.model.index(1, PATH).data(Qt.ItemDataRole.ToolTipRole), str(self.root / "#0 XAS LH" / "raw"))

    def test_sorting_and_the_filter(self) -> None:
        for number, (scan_id, count) in enumerate((("0009", 2), ("0010", 9), ("0100", 4))):
            write_scan(self.root / f"#{scan_id.lstrip('0')} run", scan_id, count, minutes=number * 10)
        write_dat(self.root / "Übersicht.dat")
        self.open()
        self.type("0010", "blurred at the edge")
        self.assertEqual(self.names()[1:], ["0100", "0010", "0009"])
        ascending, descending = Qt.SortOrder.AscendingOrder, Qt.SortOrder.DescendingOrder
        for column, order, expected in (
            (SCAN_ID, ascending, ["Übersicht.dat", "0009", "0010", "0100"]), (SCAN_ID, descending, ["0100", "0010", "0009", "Übersicht.dat"]),
            (PATH, ascending, ["0009", "0010", "0100", "Übersicht.dat"]), (FILES, descending, ["0010", "0100", "0009", "Übersicht.dat"]),
            (SIZE, ascending, ["Übersicht.dat", "0009", "0100", "0010"]), (STARTED, ascending, ["0009", "0010", "0100", "Übersicht.dat"]),
        ):
            with self.subTest(TITLES[column], order=order):
                self.list.header().setSortIndicator(column, order)
                self.assertEqual(self.names(), expected)
        self.list.sort_newest_first()
        for text, expected in (
            ("blurred", ["0010"]), ("EDGE 0010", ["0010"]), ("edge 0009", []), ("übersicht", ["Übersicht.dat"]), ("run finished", ["0010", "0009"]),
            ("", ["Übersicht.dat", "0100", "0010", "0009"]),
        ):
            with self.subTest(text):
                self.scans.edit_filter.setText(text)
                self.assertEqual(self.names(), expected)

    def test_the_model_keeps_qts_rules(self) -> None:
        """Qt's own tester looks at it while rows come, go, move and are filtered."""
        model, said = ScanModel(self.window), []
        tester = QAbstractItemModelTester(model, QAbstractItemModelTester.FailureReportingMode.Warning, self.window)
        scans = []
        for number in range(30):
            name = f"{START + timedelta(minutes=number):%Y%m%d_%H%M%S}-{SESSION}-{number:04d}.dat"
            scans += scans_of(f"/f/{number}", f"run {number}", [ImageFile(name, number + 1, float(number), scan_name(name))])
        before = qInstallMessageHandler(lambda _kind, _context, text: said.append(text))
        try:
            for some in (scans[:3], scans, scans[5:25], [], scans[::-1]):
                model.show(some, {scans[7].key: "good"}, {scans[3].key: "yes"})
                for text in ("run 1", "good", ""):
                    model.set_filter(text)
                for column in range(len(TITLES)):
                    model.sort(column, Qt.SortOrder.DescendingOrder)
            model.set_imported({scans[3].key: 1})
            model.setData(model.index(0, NOTES), "blurred")
        finally:
            qInstallMessageHandler(before)
        self.assertEqual(said, [])
        dispose(tester)

    def test_folder_and_tick_are_remembered(self) -> None:
        scans = self.open()
        scans.chk_look.setChecked(False)
        self.assertEqual(app_settings().value(FOLDER_KEY), str(self.root))
        self._close_scans()
        self.window.scan_window = None
        self.open(look=False)
        self.assertIsNot(self.scans, scans)
        self.assertEqual((self.scans.folder, self.scans.chk_look.isChecked()), (str(self.root), False))
        self.assertIn(app_settings().value(LOOK_KEY), (False, "false"))
        self.assertTrue(app_settings().value(COLUMNS_KEY))
        self.assertEqual(self.list.header().sortIndicatorSection(), STARTED)

    def test_a_folder_that_is_typed(self) -> None:
        write_scan(self.root / "a", "0390", 2)
        other = Path(tempfile.mkdtemp(dir=self.root.parent))
        write_scan(other, "0001", 2)
        scans = self.open()
        self.choose("0390")
        scans.edit_folder.setText(str(other))
        QTest.keyClick(scans.edit_folder, Qt.Key.Key_Return)
        self.assertEqual(self.names(), [])
        self.assertEqual((scans.preview.scan, scans.btn_import.isEnabled()), (None, False))
        self.until(lambda: self.names() == ["0001"])
        self.assertEqual(self.texts(PATH), {"0001": "(this folder)"})
        scans.edit_folder.setText(f' "{self.root}" ')  # (as the Explorer copies a path)
        scans.btn_refresh.click()  # it is for what stands there
        self.until(lambda: self.names() == ["0390"])
        self.assertEqual(scans.edit_folder.text(), str(self.root))
        with patch("PyQt6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(other)) as asked:
            scans.btn_choose.click()
        self.assertEqual(asked.call_args.args[2], str(self.root))
        self.until(lambda: self.names() == ["0001"])
        with patch("PyQt6.QtWidgets.QFileDialog.getExistingDirectory", return_value=""):
            scans.btn_choose.click()
        self.assertEqual(scans.folder, str(other))
        scans.set_folder("")
        self.assertEqual((self.names(), self.list.empty_text), ([], "Choose the folder with your data."))

    def test_what_is_no_path_stays_to_be_put_right(self) -> None:
        """It became a folder in the one athina was started from."""
        scans = self.open()
        server = "This is the address of a server: connect to it"
        cases = [("smb://server/data/20260610", server), ("20260610/raw", "This is not the whole path of a folder.")]
        if os.name != "nt":
            cases += [("\\\\server\\data", server), ("X:\\data", "This is a folder of another computer.")]
        for text, said in cases:
            with self.subTest(text):
                scans.edit_folder.setText(text)
                scans.edit_folder.returnPressed.emit()
                self.assertTrue(self.said().startswith(said), self.said())
                self.assertEqual((scans.edit_folder.text(), scans.folder), (text, str(self.root)))
                self.assertEqual(app_settings().value(FOLDER_KEY), str(self.root))
        write_scan(self.root / "a", "0390", 2)
        scans.set_folder((self.root / "a").as_uri())  # as a browser has it
        self.assertEqual(scans.folder, str(self.root / "a"))

    def test_the_columns_are_wide_enough(self) -> None:
        """For a day of another year, and for the longest state."""
        write_scan(self.root / "a", "0390", 5)
        self.open()
        for column, text in ((STARTED, "28 May 2025 23:28"), (STATE, "finished, partly imported")):
            with patch.object(ScanModel, "text", return_value=text):
                self.assertGreaterEqual(self.list.columnWidth(column), self.list.sizeHintForColumn(column), text)

    def test_the_time_is_that_of_the_preferences(self) -> None:
        self.assertEqual(Preferences().scan_look_seconds, 30)
        for given, taken in ((4, 5), (5, 5), (3600, 3600), (9999, 3600), ("x", 30), (45, 45)):
            app_settings().setValue("application/preferences", f'{{"scan_look_seconds": {given if given != "x" else chr(34) + "x" + chr(34)}}}')
            self.assertEqual(Preferences.load(app_settings()).scan_look_seconds, taken)
        self.addCleanup(app_settings().remove, "application/preferences")
        scans = self.open()
        self.assertEqual((scans.chk_look.text(), scans.looker.seconds), ("Look every 45 s", 45))
        dialog = PreferencesDialog(Preferences.load(app_settings()), self.window)
        self.addCleanup(dispose, dialog)
        dialog.applied.connect(self.window._apply_preferences)
        spin = dialog.scan_look_seconds
        self.assertEqual((spin.minimum(), spin.maximum(), spin.value(), spin.suffix()), (5, 3600, 45, " s"))
        spin.setValue(120)
        dialog.apply()
        self.assertEqual((scans.chk_look.text(), scans.looker.seconds), ("Look every 120 s", 120))
        self.assertEqual(Preferences.load(app_settings()).scan_look_seconds, 120)
        dialog.restore_defaults()
        self.assertEqual(spin.value(), 30)

    def test_no_text_makes_the_window_grow(self) -> None:
        name = "a very long name of a folder, as only the owner of the sample can think of it, " * (1 if os.name == "nt" else 2)
        name = name.strip(", ")  # Windows takes no space at the end
        write_scan(self.root / name, "0390", 3)
        scans = self.open()
        self.choose("0390")
        self.until(lambda: scans.preview.shown is not None)
        scans.resize(scans.minimumSizeHint())
        size, least = scans.size(), scans.minimumSizeHint()
        self.type("0390", "a very long note " * 30)
        scans.tell("a very long message " * 30)
        scans.preview.lbl_header.setText("a very long header " * 30)
        scans._look_failed("a very long reason " * 30)
        scans.set_look_seconds(3600)
        self.choose(*self.names())
        self.app.processEvents()
        self.assertEqual((scans.size(), scans.minimumSizeHint()), (size, least))
        self.assertLessEqual(least.width(), 760)

    def test_it_follows_the_theme(self) -> None:
        write_scan(self.root, "0390", 2)
        scans = self.open()
        self.addCleanup(apply_appearance, "system")
        role = Qt.ItemDataRole.ForegroundRole
        colors, texts = set(), set()
        for look in ("light", "dark"):
            apply_appearance(look)
            colors.add(self.model.index(0, STATE).data(role).name())
            texts.add(scans.lbl_state.styleSheet())
            scans.grab()
        self.assertEqual((len(colors), len(texts)), (2, 2))


class LookingTests(ScanCase):
    """In a thread, never two at once, and only while somebody looks."""

    def setUp(self) -> None:
        super().setUp()
        write_scan(self.root / "a", "0390", 3)
        self.drive = Drive(self, self.root)

    def listings(self) -> int:
        """How often the folder was looked through."""
        return self.drive.listed.count(".")

    def test_the_next_look_comes_after_the_last_one_has_ended(self) -> None:
        scans = self.open()
        scans.looker.set_seconds(0.15)
        self.until(lambda: self.listings() >= 3)
        self.drive.hang()
        self.until(lambda: self.drive.hanging == 1)
        count = self.listings()
        QTest.qWait(400)  # (longer than the time between two looks)
        self.assertEqual((self.listings(), self.drive.most_at_once), (count, 1))
        self.drive.answer()
        self.until(lambda: self.listings() > count + 1)
        self.assertEqual(self.drive.most_at_once, 1)

    def test_only_while_it_is_on_and_visible(self) -> None:
        scans = self.open()
        scans.looker.set_seconds(0.05)
        self.until(lambda: self.listings() >= 3)

        def is_quiet() -> bool:
            self.until(lambda: scans.looker.going is None)
            count = self.listings()
            QTest.qWait(250)
            return self.listings() == count

        scans.chk_look.setChecked(False)
        self.assertTrue(is_quiet())
        scans.chk_look.setChecked(True)
        self.assertFalse(is_quiet())
        scans.close()
        self.assertTrue(is_quiet())
        scans.chk_look.setChecked(False)
        count = self.listings()
        self.window.show_scan_list()  # opened to see them: once, with the tick off
        self.until(lambda: self.listings() == count + 1)
        self.assertTrue(is_quiet())
        scans.chk_look.setChecked(True)
        scans.setWindowState(Qt.WindowState.WindowMinimized)
        self.app.processEvents()
        self.assertTrue(is_quiet())
        scans.setWindowState(Qt.WindowState.WindowNoState)
        self.app.processEvents()
        self.assertFalse(is_quiet())

    def test_refresh_looks_at_once_and_at_everything(self) -> None:
        scans = self.open()
        self.look()
        self.look()
        scans.chk_look.setChecked(False)
        self.window.experiment.current_folder_id  # noqa: B018 (nothing else goes on)
        self.scans.looker.finder._seen[self.model.rows[0].key].finished = True
        self.drive.listed.clear()
        self.look()
        self.assertEqual(self.drive.listed, ["."])
        self.drive.listed.clear()
        before = scans._last_look
        scans.btn_refresh.click()
        self.until(lambda: scans._last_look is not before)
        self.assertEqual(sorted(self.drive.listed), [".", "a"])
        # Pressed again and again while a look goes on: one more after it.
        self.drive.hang()
        self.drive.listed.clear()
        for _ in range(5):
            scans.btn_refresh.click()
        self.until(lambda: self.drive.hanging == 1)
        self.drive.answer()
        self.until(lambda: scans.looker.going is None and self.listings() == 2)
        self.assertEqual(self.drive.most_at_once, 1)

    def test_a_drive_that_hangs(self) -> None:
        with patch.object(Looker, "HANGS_AFTER_S", 0.15), patch.object(Looker, "LEAVE_AFTER_S", 0.1):
            scans = self.open()
            self.choose("0390")
            self.drive.hang()
            scans.btn_refresh.click()
            self.until(lambda: "The drive has not answered for" in self.said())
            self.assertEqual((self.names(), [scan.scan_id for scan in self.list.chosen()]), (["0390"], ["0390"]))
            self.assertNotIn("\n", self.said())
            other = Path(tempfile.mkdtemp(dir=self.root.parent))
            write_scan(other, "0001", 2)
            scans.set_folder(str(other))  # it does not keep another one waiting
            self.until(lambda: self.names() == ["0001"])
            self.assertEqual(self.said(), ScanList.HINT)
            scans.set_folder(str(self.root))  # which is not looked at twice at once
            self.until(lambda: "The drive has not answered for" in self.said())
            self.assertEqual(self.drive.most_at_once, 1)
            started = time.monotonic()  # (it would hang for 20 s)
            scans.close()
            self.assertLess(time.monotonic() - started, 3.0)
            self.assertFalse(scans.isVisible())
            self.window.show_scan_list()  # it waits for that look
            self.until(lambda: "The drive has not answered for" in self.said())
            self.drive.answer()
            self.until(lambda: self.names() == ["0390"] and self.said() == ScanList.HINT)
            self.assertEqual(self.drive.most_at_once, 1)

    def test_athina_quits_while_the_drive_hangs(self) -> None:
        self.open()
        self.drive.hang()
        self.scans.btn_refresh.click()
        self.until(lambda: self.drive.hanging == 1)
        started = time.monotonic()
        self.assertTrue(self.window.close())
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertEqual(self.drive.at_once, 1)

    def test_a_look_that_ended_as_the_folder_was_changed(self) -> None:
        """It is of the folder before, and nobody has heard of it yet."""
        other = Path(tempfile.mkdtemp(dir=self.root.parent))
        write_scan(other, "0001", 2)
        scans, seen = self.open(), []
        self.model.layoutChanged.connect(lambda: seen.append(self.names()))
        for folder in (str(other), ""):
            scans.btn_refresh.click()
            scans.looker.threads[-1].join(10)
            seen.clear()
            scans.set_folder(folder)
            self.until(lambda: scans.looker.going is None)
            self.assertEqual(seen, [[], ["0001"]] if folder else [[]])

    def test_a_drive_that_goes_and_comes_back(self) -> None:
        scans = self.open()
        self.choose("0390")
        scans.looker.set_seconds(0.05)
        for error, said in (
            (FileNotFoundError(errno.ENOENT, "No such file"), "The folder is not there now."),
            (OSError(errno.EIO, "Input/output error"), "The folder cannot be read: Input/output error."),
        ):
            self.drive.error = error
            self.until(lambda: self.said().startswith(said))
            self.assertEqual((self.names(), [scan.scan_id for scan in self.list.chosen()]), (["0390"], ["0390"]))
            self.assertIn("The list is from", self.said())
        count = self.listings()
        self.until(lambda: self.listings() > count + 2)  # it goes on looking
        write_scan(self.root / "b", "0391", 2, minutes=5)
        self.drive.error = None
        self.until(lambda: self.names() == ["0391", "0390"] and self.said() == ScanList.HINT)

    def test_a_folder_that_never_was_there(self) -> None:
        scans = self.open(self.root.parent / "nowhere", look=False)
        self.until(lambda: self.said() == "The folder is not there now.")
        self.assertEqual(self.names(), [])
        scans.looker.set_seconds(0.05)
        write_scan(self.root.parent / "nowhere", "0390", 2)
        self.until(lambda: self.names() == ["0390"])

    def test_the_list_fills_while_the_first_look_goes_on(self) -> None:
        for number in range(8):
            write_scan(self.root / f"run {number}", f"040{number}", 2, minutes=5 + number)
        seen = []
        self.drive.takes = 0.02
        with patch("pyathina.scans.PART_EACH_S", 0.03):
            self.open(look=False)
            self.model.layoutChanged.connect(lambda *_: seen.append(len(self.model.rows)))
            self.until(lambda: len(self.model.rows) == 9)
        self.assertGreater(len(seen), 2)

    def test_a_long_look_says_how_far_it_is(self) -> None:
        with patch.object(Looker, "HANGS_AFTER_S", 5.0):
            scans = self.open()
            going = scan_window.Going()
            scans.looker.going, scans.looker.is_awaited, going.folders = going, True, 120
            scans.looker._see_whether_it_hangs()
            self.assertEqual(self.said(), "Looking… 120 folders so far.")
            scans._look_failed("The folder is not there now.")  # what comes of it takes its place
            self.assertTrue(self.said().startswith("The folder is not there now."))
            scans.looker.going = None

    def test_a_folder_that_may_not_be_read_is_told(self) -> None:
        write_scan(self.root / "b", "0391", 2, minutes=5)
        real = self.drive.real
        with patch.object(self.drive, "real", side_effect=lambda path: self._not_b(real, path)):
            scans = self.open()
            self.assertEqual((self.names(), self.said()[:28]), (["0390"], "A folder could not be read. "))
            self.assertIn("These could not be read: b", scans.btn_refresh.toolTip())
        self.look()
        self.assertEqual(self.names(), ["0391", "0390"])

    @staticmethod
    def _not_b(real, path):
        if os.path.basename(path) == "b":
            raise PermissionError(errno.EACCES, "Permission denied")
        return real(path)

    def test_what_is_in_sight_stays_where_the_list_scrolls_by_pixels(self) -> None:
        """As on the Mac."""
        for number in range(40):
            write_scan(self.root / f"old {number}", f"{number:04d}", 2, minutes=-1000 + number)
        self.open()
        self.list.setVerticalScrollMode(ScanList.ScrollMode.ScrollPerPixel)
        self.app.processEvents()
        bar = self.list.verticalScrollBar()
        height = self.list.visualRect(self.model.index(0, 0)).height()
        bar.setValue(5 * height + 4)
        first = self.model.rows[5].scan_id
        self.assertEqual(self.list.visualRect(self.model.index(5, 0)).top(), -4)
        write_scan(self.root / "new", "0400", 2, minutes=5)
        self.look()
        self.assertEqual((self.model.rows[6].scan_id, self.list.visualRect(self.model.index(6, 0)).top()), (first, -4))
        self.assertEqual(bar.value(), 6 * height + 4)

    def test_what_is_typed_chosen_and_in_sight_stays(self) -> None:
        for number in range(40):
            write_scan(self.root / f"old {number}", f"{number:04d}", 2, minutes=-1000 + number)
        scans = self.open()
        scans.resize(700, 260)
        self.app.processEvents()
        bar = self.list.verticalScrollBar()
        bar.setValue(12)

        def top() -> str:
            return self.model.rows[self.list.indexAt(QPoint(1, 1)).row()].scan_id

        self.choose("0025", "0024")
        self.list.selectionModel().setCurrentIndex(self.model.index(self.row("0025"), PATH), self.list.selectionModel().SelectionFlag.NoUpdate)
        bar.setValue(12)
        first = top()
        QTest.keyClick(self.list, "b")
        editor = self.list.cells.editor
        QTest.keyClicks(editor, "lurred")
        for number, everything in ((0, False), (1, True)):
            write_scan(self.root / f"new {number}", f"040{number}", 2, minutes=5 + number)
            self.look(everything)
            self.assertEqual((top(), bar.value()), (first, 13 + number))
            self.assertIs(self.list.cells.editor, editor)
            self.assertEqual((editor.text(), sorted(scan.scan_id for scan in self.list.chosen())), ("blurred", ["0024", "0025"]))
            place = self.list.indexAt(editor.geometry().center())
            self.assertEqual((self.model.rows[place.row()].scan_id, place.column()), ("0025", NOTES))
        # The scan goes, and the filter wants others: what is typed is not lost.
        for path in sorted((self.root / "old 25").iterdir()):
            path.unlink()
        (self.root / "old 25").rmdir()
        self.look(True)
        scans.edit_filter.setText("0401")
        self.assertEqual(self.names(), ["0401", "0025"])
        self.assertIs(self.list.cells.editor, editor)
        QTest.keyClick(editor, Qt.Key.Key_Return)
        self.until(lambda: self.names() == ["0401"])
        notes = self.root / NOTES_NAME
        self.until(lambda: notes.exists() and "blurred" in notes.read_text("utf-8-sig"))
        # At the top of the list the new ones come into sight.
        scans.edit_filter.setText("")
        bar.setValue(0)
        write_scan(self.root / "new 9", "0409", 2, minutes=60)
        self.look()
        self.assertEqual((top(), bar.value()), ("0409", 0))
        self.list.header().setSortIndicator(FILES, Qt.SortOrder.DescendingOrder)
        self.look(True)
        self.assertEqual((self.names()[0], self.list.header().sortIndicatorSection()), ("0390", FILES))


class StateTests(ScanCase):
    def test_a_scan_that_is_running(self) -> None:
        write_scan(self.root / "a", "0390", 5)
        scans = self.open()
        self.assertEqual(self.texts(STATE), {"0390": "running?"})
        write_scan(self.root / "a", "0390", 6, first=5)
        self.look()
        self.assertEqual((self.texts(STATE), self.texts(FILES)), ({"0390": "running"}, {"0390": "6"}))
        clock = scans.looker.finder._clock
        scans.looker.finder._clock = lambda: clock() + 16
        self.look()
        self.assertEqual(self.texts(STATE), {"0390": "finished"})

    def test_imported_is_said_of_whatever_came_from_its_files(self) -> None:
        files = write_scan(self.root / "a", "0390", 5)
        write_scan(self.root / "b", "0391", 2, minutes=5)
        write_dat(self.root / "single.dat")
        self.open()
        self.window.load_workspace_paths([str(files[1])])  # with the Import window
        self.until(lambda: self.texts(STATE) == {"0390": "finished, partly imported", "0391": "running?", "single.dat": ""})
        self.assertIn("1 of its 5 files", self.model.index(self.row("0390"), STATE).data(Qt.ItemDataRole.ToolTipRole))
        self.choose("0390")
        self.scans.import_chosen()
        self.until(lambda: self.texts(STATE)["0390"] == "finished, imported")
        self.window._remove_items_now([self.window.experiment.items()[1]])
        self.until(lambda: self.texts(STATE)["0390"] == "finished, partly imported")
        self.window.load_workspace_paths([str(self.root / "single.dat")])
        self.until(lambda: self.texts(STATE)["single.dat"] == "imported")
        self.window._remove_items_now([self.window.experiment.items()[0]])
        self.until(lambda: self.texts(STATE)["0390"] == "finished")
        with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
            self.window.create_new_experiment()
        self.until(lambda: self.texts(STATE)["single.dat"] == "")
        self.assertTrue(self.scans.isVisible())  # it is about no experiment


class NotesTests(ScanCase):
    def setUp(self) -> None:
        super().setUp()
        write_scan(self.root / "a", "0390", 3)
        write_scan(self.root / "b", "0391", 3, minutes=5)
        self.file = self.root / NOTES_NAME

    def notes(self) -> dict[str, str]:
        return {name: text for name, text in self.texts(NOTES).items() if text}

    def key(self, key) -> None:
        """A key on the list, which has the keyboard. (The Operations panel
        opens a moment after the main window, and takes it.)"""
        self.scans.activateWindow()
        self.app.processEvents()
        self.list.setFocus()
        self.assertIs(QApplication.focusWidget(), self.list)
        QTest.keyClick(self.list, key)

    def test_just_typing_on_the_row(self) -> None:
        scans = self.open()
        self.choose("0390")
        with patch.object(self.window, "run_command") as command:  # A averages the image in front, elsewhere
            for text in ("a", " drift", "+"):
                self.key(text[0])
                self.assertTrue(self.list.is_typing())
                self.assertIs(QApplication.focusWidget(), self.list.cells.editor)
                QTest.keyClicks(self.list.cells.editor, text[1:])
                QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
                self.until(lambda: not self.list.is_typing() and not scans._writer.running)
            # After what was there: no key takes a note away.
            self.assertEqual(self.notes(), {"0390": "a drift+"})
            self.assertIn("a drift+", self.file.read_text("utf-8-sig"))
            self.key("X")
            self.assertEqual(self.list.cells.editor.text(), "a drift+X")
            QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Escape)
            self.until(lambda: not self.list.is_typing())
            self.key(Qt.Key.Key_Delete)
            self.key(Qt.Key.Key_Backspace)
            self.assertEqual(self.notes(), {"0390": "a drift+"})
        command.assert_not_called()

    def test_a_long_note_has_room_while_it_is_typed(self) -> None:
        scans = self.open()
        for width in (1100, scans.minimumSizeHint().width()):
            scans.resize(width, 420)
            self.app.processEvents()
            self.choose("0390")
            self.list.edit_note()
            editor, room = self.list.cells.editor, self.list.viewport().rect()
            self.assertTrue(room.contains(editor.geometry()))
            short = editor.width()
            editor.setText("a beam dump after 640 eV, so the last images are dark; " * 2)
            self.assertGreater(editor.width(), min(short, room.width() - 9))
            self.assertTrue(room.contains(editor.geometry()))
            self.look()
            self.assertTrue(room.contains(editor.geometry()))
            editor.setText("")
            self.assertEqual(editor.width(), short)
            self.list.take_typed()
            self.until(lambda: self.list.horizontalScrollBar().value() == 0)  # as it was before

    def test_return_and_a_double_click(self) -> None:
        self.open()
        for start in ("key", "double click"):
            self.choose("0390")
            index = self.model.index(self.row("0390"), NOTES)
            self.list.scrollTo(index)
            place = self.list.visualRect(index).center()
            if start == "key":
                QTest.keyClick(self.list, Qt.Key.Key_Return)
            else:
                QTest.mouseClick(self.list.viewport(), Qt.MouseButton.LeftButton, pos=place)
                QTest.mouseDClick(self.list.viewport(), Qt.MouseButton.LeftButton, pos=place)
            self.assertTrue(self.list.is_typing(), start)
            QTest.keyClicks(self.list.cells.editor, start)
            QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Tab)
            self.until(lambda: self.notes().get("0390", "").endswith(start))
            self.list.take_typed()
        self.assertEqual(self.items(), [])  # a double click on the note imports nothing

    def test_a_click_elsewhere_ends_the_typing(self) -> None:
        """On another row, or on Import: what was typed is that row's note."""
        self.open()

        def click(widget, place=None) -> None:
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=place if place is not None else widget.rect().center())

        self.choose("0390")
        self.key("b")
        QTest.keyClicks(self.list.cells.editor, "lurred")
        click(self.list.viewport(), self.list.visualRect(self.model.index(self.row("0391"), STATE)).center())
        self.until(lambda: not self.list.is_typing())
        self.assertEqual((self.notes(), [scan.scan_id for scan in self.list.chosen()]), ({"0390": "blurred"}, ["0391"]))
        self.key("s")
        QTest.keyClicks(self.list.cells.editor, "harp")
        click(self.scans.btn_import)
        [item] = self.window.experiment.items()
        self.assertEqual((item.name, item.metadata[USER_NOTE_METADATA_KEY]["text"]), ("w0391", "sharp"))
        self.until(lambda: not self.list.is_typing())
        self.assertEqual(self.notes(), {"0390": "blurred", "0391": "sharp"})

    def test_nothing_is_typed_into_a_row_that_is_not_chosen(self) -> None:
        self.open()
        self.list.setCurrentIndex(self.model.index(0, 0))
        self.list.clearSelection()
        for key in (Qt.Key.Key_Return, "z"):
            self.key(key)
            self.assertFalse(self.list.is_typing())

    def test_words_typed_with_no_row_chosen_are_nobodys_note(self) -> None:
        """The blank selected the row that last had the keyboard, and the words
        after it became its note; digits before it moved the keyboard, unseen,
        to the scan whose ScanID begins with them."""
        write_scan(self.root / "c", "1393", 3, minutes=10)
        self.open()
        for row, text in ((None, "139 is the good one"), ("0391", "repeat this one"), ("0391", "0390 drifts")):
            with self.subTest(text=text):
                self.list.clearSelection()
                self.list.setCurrentIndex(self.model.index(self.row(row), PATH) if row else QModelIndex())
                self.list.clearSelection()  # (the keyboard is on the row, and it is not selected)
                self.key(text[0])
                for letter in text[1:]:
                    QTest.keyClick(QApplication.focusWidget(), letter)
                self.assertFalse(self.list.is_typing())
                self.assertEqual((self.list.chosen(), self.notes(), self.file.exists()), ([], {}, False))
                self.assertEqual(self.list.currentIndex().row(), self.row(row) if row else -1)
        # The blank after an @: AltGr is still held, which is Ctrl+Alt on Windows
        # (Option on the Mac). Ctrl+Space alone is Qt's key that selects the row.
        held = Qt.KeyboardModifier
        for keys, chosen in ((held.ControlModifier | held.AltModifier, []), (held.AltModifier, []), (held.ControlModifier, ["0391"])):
            with self.subTest(blank_with=keys):
                self.list.clearSelection()
                self.list.setCurrentIndex(self.model.index(self.row("0391"), PATH))
                self.list.clearSelection()
                self.key("a")
                QTest.keyClick(self.list, Qt.Key.Key_Space, keys)
                self.assertEqual([scan.scan_id for scan in self.list.chosen()], chosen)
                self.assertFalse(self.list.is_typing())
        # A blank is of the note, as every other key, on the row that is chosen.
        self.choose("0391")
        self.key(" ")
        self.assertEqual(self.list.is_typing() and self.list.cells.editor.text(), " ")
        QTest.keyClicks(self.list.cells.editor, "blurred")
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
        self.until(lambda: not self.list.is_typing() and not self.scans._writer.running)
        self.assertEqual(self.notes(), {"0391": "blurred"})

    def test_what_others_write_comes_with_the_next_look(self) -> None:
        self.open()
        self.type("0390", "good")
        text = self.file.read_text("utf-8-sig")
        self.file.write_text(text + "20260610,391,b,,,theirs\n", "utf-8")
        self.look()
        self.assertEqual(self.notes(), {"0390": "good", "0391": "theirs"})
        # Both at the same one: neither is lost, and it is said.
        self.file.write_text(text.replace("good", "blurred"), "utf-8")
        self.type("0390", "repeat it")
        self.assertEqual(self.notes()["0390"], "blurred; repeat it")
        self.assertIn("both texts are kept", self.said())

    def test_what_comes_while_a_note_is_open_is_not_overwritten(self) -> None:
        self.open()
        self.type("0390", "good")
        for typed, theirs, expected in (
            ("", "good; DISCARD, wrong polarisation", "good; DISCARD, wrong polarisation"),
            (", sharp", "repeat it", "repeat it; good; DISCARD, wrong polarisation, sharp"),
        ):
            before = self.notes()["0390"]
            self.choose("0390")
            QTest.keyClick(self.list, Qt.Key.Key_Return)
            editor = self.list.cells.editor
            other = Notes(str(self.root), LocalNotes(self.root.parent / "other" / NOTES_NAME))
            other.read()
            other.type(self.model.rows[self.row("0390")], theirs, before)
            self.assertTrue(other.write())
            self.look()  # with their text
            self.assertEqual(editor.text(), before)
            QTest.keyClicks(editor, typed)
            QTest.keyClick(editor, Qt.Key.Key_Return)
            self.until(lambda: not self.list.is_typing() and not self.scans._writer.running)
            self.assertEqual(self.notes(), {"0390": expected})
            self.assertIn(expected, self.file.read_text("utf-8-sig"))
        self.assertIn("both texts are kept", self.said())

    def test_half_a_note_is_safe(self) -> None:
        """What was typed is on this computer after a pause; Esc takes it back."""
        self.open()
        self.type("0390", "good")

        def half() -> list[str]:
            return [note.text for note in self.local.of(str(self.root)) if note.state == BEING_TYPED]

        for key, left in ((Qt.Key.Key_Escape, "good"), (Qt.Key.Key_Return, "good, drift")):
            self.choose("0390")
            self.key(Qt.Key.Key_Return)
            QTest.keyClicks(self.list.cells.editor, ", drift")
            self.until(lambda: half() == ["good, drift"])
            self.assertNotIn("drift", self.file.read_text("utf-8-sig"))
            QTest.keyClick(self.list.cells.editor, key)
            self.until(lambda: not half() and not self.list.is_typing() and not self.scans._writer.running)
            self.assertEqual(self.notes(), {"0390": left})
        # Back to what it was, and on to the next row: nothing was typed.
        self.choose("0391")
        self.key("x")
        self.until(lambda: half() == ["x"])
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Backspace)
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Tab)
        self.until(lambda: self.model.held == self.model.rows[self.row("0390")].key and self.list.is_typing())
        QTest.keyClicks(self.list.cells.editor, ", sharp")
        self.until(lambda: half() == ["good, drift, sharp"])
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
        self.until(lambda: not half() and not self.list.is_typing())
        self.assertEqual(self.notes(), {"0390": "good, drift, sharp"})

    def test_a_note_whose_file_has_gone_is_told(self) -> None:
        write_dat(self.root / "overview.dat")
        self.open()
        self.type("overview.dat", "the flakes")
        (self.root / "overview.dat").rename(self.root / "flakes.dat")
        self.look()
        self.assertEqual(self.notes(), {"flakes.dat": "the flakes"})  # it is the same, by its time
        (self.root / "flakes.dat").unlink()
        self.look()
        self.assertEqual(self.said(), "A note is on files that are not here now, renamed perhaps. (Point here to see it.)")
        self.assertIn("overview.dat: the flakes", self.scans.lbl_state.toolTip())

    def test_other_patterns_while_a_note_is_typed(self) -> None:
        """The list follows the Preferences at once, with one look; the note that
        is being typed goes on, and is on the same scan after it."""
        for number in range(2):
            write_dat(self.root / "a" / f"over {number}.dat")
        self.window._apply_preferences(Preferences(scan_series=False))
        scans = self.open()
        self.type("a/over 0.dat", "the flakes")
        self.choose("0390")
        self.key(Qt.Key.Key_Return)
        QTest.keyClicks(self.list.cells.editor, "good")
        scans.chk_look.setChecked(False)
        looks = []
        scans.looker.looked.connect(looks.append)
        lines = (ScanLine("text", "{date}_{time}-{session}-{name}"),)
        self.window._apply_preferences(Preferences(scan_lines=lines))
        self.until(lambda: looks and scans.looker.going is None)
        self.assertEqual((len(looks), scans.looker._asked), (1, None))
        self.assertTrue(self.list.is_typing())
        QTest.keyClicks(self.list.cells.editor, ", sharp")
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
        self.until(lambda: not self.list.is_typing() and not scans._writer.running)
        self.look()
        self.assertEqual(self.notes(), {"0390": "good, sharp"})
        self.assertEqual(sorted(self.names()), ["0390", "0391", "a"])
        self.assertIn("read in another way now (Preferences > Scan List)", self.said())
        self.assertIn("a/over 0.dat: the flakes", scans.lbl_state.toolTip())
        self.window._apply_preferences(Preferences(scan_series=False))
        self.until(lambda: len(looks) == 3 and scans.looker.going is None)
        self.assertEqual(self.notes(), {"0390": "good, sharp", "a/over 0.dat": "the flakes"})
        self.window._apply_preferences(Preferences(scan_series=False))  # nothing has changed: no look
        self.assertIsNone(scans.looker.going)

    def test_a_folder_that_becomes_a_scan(self) -> None:
        """A series that was measured beside an image: the note on its first image
        is told, and the star and the note on the scan stay."""
        (self.root / "Fe film").mkdir()
        for name in ("scan1.dat", "over.dat"):
            write_dat(self.root / "Fe film" / name)
        self.open()
        self.type("Fe film/scan1.dat", "the first")
        write_dat(self.root / "Fe film" / "scan2.dat")
        self.look()
        self.assertEqual(sorted(self.names()), ["0390", "0391", "Fe film", "Fe film/over.dat"])
        self.assertIn("part of a scan now", self.said())
        self.assertIn("Fe film/scan1.dat: the first", self.scans.lbl_state.toolTip())
        self.type("Fe film", "good")
        self.choose("Fe film")
        self.scans.list.mark_chosen()
        self.look()
        write_dat(self.root / "Fe film" / "scan3.dat")
        self.look()
        self.assertEqual(self.notes(), {"Fe film": "good"})
        self.assertEqual([scan.scan_id for scan in self.scans.model.scans if self.scans.model.is_marked(scan)], ["Fe film"])

    def test_a_folder_that_cannot_be_written(self) -> None:
        self.open()
        with patch("pyathina.scans.Notes._why_not", return_value="this folder cannot be written"), patch(
            "pyathina.tiff_export.os.replace", side_effect=self._replace_but_here()
        ):
            self.type("0390", "good")
            self.assertEqual(self.said(), "The notes stay on this computer: this folder cannot be written.")
            self.assertIn(str(self.local.path), self.scans.lbl_state.toolTip())
            self.assertFalse(self.file.exists())
            self.assertEqual([note.text for note in self.local.of(str(self.root))], ["good"])
            self.look()
            self.until(lambda: not self.scans._writer.running)
            self.assertEqual((self.notes(), self.said()[:32]), ({"0390": "good"}, "The notes stay on this computer:"))
            self._close_scans()  # the next day
            self.window.scan_window = None
            self.open()
            self.until(lambda: not self.scans._writer.running)
            self.assertEqual(self.notes(), {"0390": "good"})
        self.look()  # it can be written by now
        self.until(lambda: self.file.exists() and self.said() == ScanList.HINT)
        self.assertEqual([note.state for note in self.local.of(str(self.root))], [IN_THE_FOLDER])

    def _replace_but_here(self):
        real = os.replace

        def replace(source, target) -> None:
            if Path(target).parent == self.root:
                raise PermissionError(errno.EACCES, "Permission denied", str(target))
            real(source, target)

        return replace

    def test_a_note_that_is_saved_nowhere_keeps_the_window_open(self) -> None:
        scans = self.open()
        answers, texts = [], []

        def answer(box) -> int:
            texts.append(box.text())
            wanted = answers.pop(0)
            next(button for button in box.buttons() if button.text() == wanted).click()
            return 0

        full = OSError(errno.ENOSPC, "No space left on device")
        with patch.object(LocalNotes, "keep_all", side_effect=full), patch("pyathina.scans.rewrite", side_effect=full), patch.object(
            QMessageBox, "exec", answer
        ):
            self.type("0390", "good")
            self.assertIn("A note is not saved", self.said())
            self.assertIn("Leave this window open", self.said())
            answers[:] = ["Keep Open", "Keep Open"]
            scans.close()
            self.assertTrue(scans.isVisible())
            self.assertFalse(self.window.close())  # nor does athina quit
            self.assertEqual((len(texts), self.notes()), (2, {"0390": "good"}))
            self.assertIn("could not be saved", texts[0])
            answers[:] = ["Stay Here"]
            scans.set_folder(str(self.root / "a"))
            self.assertEqual((scans.folder, scans.edit_folder.text(), self.notes()), (str(self.root),) * 2 + ({"0390": "good"},))
        scans.set_folder(str(self.root / "a"))  # there is room again
        self.assertEqual((len(texts), scans.folder), (3, str(self.root / "a")))
        self.until(lambda: self.file.exists() and "good" in self.file.read_text("utf-8-sig"))

    def test_a_note_that_is_lost_with_a_yes(self) -> None:
        def answer(box) -> int:
            next(button for button in box.buttons() if button.text() in ("Go On Without It", "Close Without Saving")).click()
            return 0

        full = OSError(errno.ENOSPC, "No space left on device")
        with patch.object(LocalNotes, "keep_all", side_effect=full), patch("pyathina.scans.rewrite", side_effect=full), patch.object(
            QMessageBox, "exec", answer
        ):
            scans = self.open()
            self.type("0390", "good")
            scans.set_folder(str(self.root / "a"))
            self.assertEqual(scans.folder, str(self.root / "a"))
            self.until(lambda: self.names() == ["0390"])
            self.type("0390", "good")
            scans.close()
            self.assertFalse(scans.isVisible())

    def test_the_notes_of_the_folder_before_stay_here(self) -> None:
        """What becomes of them is told, though another one is shown by now."""
        scans = self.open()
        with patch("os.replace", self._replace_but_here()):
            self.choose("0390")
            QTest.keyClick(self.list, Qt.Key.Key_Return)
            self.list.cells.editor.setText("good")
            scans.set_folder(str(self.root / "b"))
            self.until(lambda: self.said().startswith(f"The notes on {self.root.name} stay on this computer: "))
        self.assertEqual([note.text for note in self.local.of(str(self.root))], ["good"])
        self.open(self.root)
        self.until(lambda: self.file.exists() and "good" in self.file.read_text("utf-8-sig"))

    def test_a_note_being_typed_counts_when_the_window_goes(self) -> None:
        for leave in (
            lambda: self.scans.close(), lambda: self.scans.btn_refresh.click(), lambda: self.scans.set_folder(str(self.root.parent)),
            lambda: self.window.close(),
        ):
            self._close_scans()
            self.file.unlink(missing_ok=True)
            self.open()
            self.choose("0390")
            QTest.keyClick(self.list, Qt.Key.Key_Return)
            self.list.cells.editor.setText("half a sentence")
            leave()
            self.until(lambda: self.file.exists() and "half a sentence" in self.file.read_text("utf-8-sig"))
        self.assertFalse(self.window.isVisible())

    def test_the_note_is_safe_before_the_drive_answers(self) -> None:
        """It is on this computer at once, and quitting waits a moment only."""
        self.open()
        free = threading.Event()
        self.addCleanup(free.set)
        real = os.stat

        def hangs(path, *args, **options):
            if str(path) == str(self.root) and threading.current_thread().name == "pyathina-scan-notes":
                free.wait(20)
            return real(path, *args, **options)

        with patch("os.stat", hangs):
            self.choose("0390")
            QTest.keyClick(self.list, Qt.Key.Key_Return)
            self.list.cells.editor.setText("good")
            started = time.monotonic()
            self.assertTrue(self.window.close())
            self.assertLess(time.monotonic() - started, 8.0)
            self.assertEqual([note.text for note in self.local.of(str(self.root))], ["good"])
            free.set()
            self.until(lambda: not self.scans.threads())

    def test_an_old_copy_from_excel_and_notes_elsewhere(self) -> None:
        self.open()
        self.type("0390", "good")
        self.file.write_text("Session,ScanID,Path,Notes\n")
        self.look()
        self.assertIn("was saved with older notes", self.said())
        self.until(lambda: "good" in self.file.read_text("utf-8-sig") and not self.scans._writer.running)
        self.assertEqual(self.notes(), {"0390": "good"})
        self.file.write_text("Session,ScanID,Path,Notes\n")  # and again: it is told where the note is
        self.look()
        self.assertTrue(self.said().startswith(f"Gone from {NOTES_NAME} once more, and not put back: “good”. Still on this"))
        self.assertEqual(self.notes(), {})
        self.assertIn("good", self.local.path.read_text("utf-8-sig"))
        self.open(self.root.parent)
        self.assertEqual(self.said(), "There are notes in 20260610, too: choose that folder to see them.")
        self.open(self.root / "a")
        self.assertEqual(self.said(), f"There are notes in {self.root}, too: choose that folder to see them.")

    def test_a_note_begins_with_a_sign_of_option_or_altgr(self) -> None:
        # [ and @ of many keyboards: Qt's list takes no text from a key with Alt or Ctrl held.
        self.open()
        alt, ctrl = Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ControlModifier
        press = lambda held, text="[": QApplication.sendEvent(
            self.list, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_BracketLeft, held, text)
        )
        for platform, held, other in (("darwin", alt, alt | ctrl), ("win32", alt | ctrl, alt)):
            with self.subTest(platform), patch.object(scan_window.sys, "platform", platform):
                self.list.clearSelection()
                press(held)
                self.assertFalse(self.list.is_typing())  # no row is chosen
                self.choose("0390")
                for not_typed in ((other, "["), (held, ""), (held, "\x1b")):  # a menu's key, or one without a sign
                    press(*not_typed)
                    self.assertFalse(self.list.is_typing(), not_typed)
                press(held)
                self.assertTrue(self.list.is_typing())
                self.assertEqual(self.list.cells.editor.text(), "[")
                QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Escape)
                self.assertFalse(self.list.is_typing())

    def test_letters_that_excel_did_not_save(self) -> None:
        self.open()
        self.choose("0390")
        QTest.keyClick(self.list, Qt.Key.Key_Return)
        self.list.cells.editor.setText("E ∥ c")  # (not a letter for keyClicks)
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
        self.until(lambda: not self.scans._writer.running and self.file.exists())
        self.file.write_bytes(self.file.read_bytes().decode("utf-8-sig").encode("cp1252", errors="replace"))
        self.look()
        self.assertIn("was saved without some letters, and yours are put back.", self.said())
        self.until(lambda: "E ∥ c" in self.file.read_text("utf-8-sig") and not self.scans._writer.running)
        self.assertEqual(self.notes(), {"0390": "E ∥ c"})

    def test_a_note_is_looked_at_once_more_after_writing(self) -> None:
        """Somebody else has written in the same moment: both texts stay, also
        when the window is closed or shows another folder by then."""
        other = self.root.parent / "20260611"
        other.mkdir()
        self.open()
        for number, (name, goes_on) in enumerate((
            ("waiting", lambda: None),
            ("closed", lambda: self.scans.close()),
            ("another folder", lambda: self.scans.set_folder(str(other))),
        )):
            mine, theirs = f"drift{number}", f"charging{number}"
            with self.subTest(name), patch.object(Notes, "AGAIN_S", 0.6):
                self.choose("0390")
                QTest.keyClick(self.list, Qt.Key.Key_Return)
                self.list.cells.editor.setText(mine)
                QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
                self.until(lambda: self.file.exists() and mine.encode() in self.file.read_bytes() and self.scans._again_soon)
                raw = self.file.read_bytes()
                self.file.write_bytes(raw.replace(mine.encode(), theirs.encode()))
                goes_on()
                self.until(lambda: f"{theirs}; {mine}".encode() in self.file.read_bytes())
                self.until(lambda: not self.scans._again.running and not self.scans._writer.running)
                if name == "waiting":
                    self.assertEqual(self.notes(), {"0390": f"{theirs}; {mine}"})
                    self.assertIn("both texts are kept", self.said())
                self.scans.show()

    def test_two_kinds_of_letters_are_told_once(self) -> None:
        plain = "Session,ScanID,Path,Notes\r\n20260610,0390,#0 XAS LH/raw,2 µm\r\n"
        self.file.write_bytes(plain.encode("cp1252"))
        self.open()

        def type_(name: str, text: str) -> None:
            self.choose(name)
            QTest.keyClick(self.list, Qt.Key.Key_Return)
            self.list.cells.editor.setText(text)  # (not letters for keyClicks)
            QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
            self.until(lambda: not self.scans.notes.waits() and not self.scans._writer.running)

        type_("0391", "3 µm")
        self.assertNotIn("two kinds of letters", self.said())
        type_("0391", "Δ = 3 µm")
        self.until(lambda: "ScanNotes.csv has two kinds of letters now" in self.said())
        self.scans.tell("")
        type_("0391", "Δ = 4 µm")
        self.look()
        self.assertNotIn("two kinds of letters", self.said())
        self.assertIn("2 µm".encode("cp1252"), self.file.read_bytes())  # nobody has changed that line

    def test_a_note_from_excel_with_two_lines(self) -> None:
        self.file.write_text('Session,ScanID,Path,Notes\n20260610,390,a,"first line\nsecond line"\n')
        self.open()
        self.assertEqual(self.notes(), {"0390": "first line second line"})
        self.choose("0390")
        QTest.keyClick(self.list, Qt.Key.Key_Return)
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)  # nothing was changed
        self.until(lambda: not self.list.is_typing())
        self.assertIn("first line\nsecond line", self.file.read_text())


class MarkTests(ScanCase):
    """The star, and which rows are shown."""

    def setUp(self) -> None:
        super().setUp()
        for number, scan_id in enumerate(("0390", "0391", "0392", "0393")):
            write_scan(self.root / f"{scan_id} Fe", scan_id, 2, minutes=number * 5)

    def marked(self) -> list[str]:
        return [scan.scan_id for scan in self.model.rows if self.model.is_marked(scan)]

    def click(self, name: str, *, double: bool = False) -> None:
        place = self.list.visualRect(self.model.index(self.row(name), MARK)).center()
        (QTest.mouseDClick if double else QTest.mouseClick)(self.list.viewport(), Qt.MouseButton.LeftButton, pos=place)
        self.until(lambda: not self.scans._writer.running)

    def key(self) -> None:
        QTest.keyClick(self.list, Qt.Key.Key_E, Qt.KeyboardModifier.ControlModifier)
        self.until(lambda: not self.scans._writer.running)

    def in_the_file(self) -> dict[str, tuple[str, str]]:
        table = NotesTable((self.root / NOTES_NAME).read_bytes())
        return {table.cell(line, "ScanID"): (table.cell(line, "Notes"), table.cell(line, "Marked")) for line in table.lines}

    def test_a_click_on_the_star(self) -> None:
        self.open()
        self.assertEqual(self.list.header().visualIndex(MARK), 0)
        self.choose("0393")
        self.click("0391")
        self.assertEqual((self.marked(), self.in_the_file()), (["0391"], {"0391": ("", "yes")}))
        self.assertEqual([scan.scan_id for scan in self.list.chosen()], ["0393"])  # as it was
        row = self.row("0391")
        for column in range(len(TITLES)):
            self.assertEqual(self.model.index(row, column).data(Qt.ItemDataRole.BackgroundRole).name(), tokens().row_marked.lower())
        self.assertIsNone(self.model.index(self.row("0392"), PATH).data(Qt.ItemDataRole.BackgroundRole))
        self.type("0391", "good")
        self.assertEqual((self.marked(), self.in_the_file()), (["0391"], {"0391": ("good", "yes")}))
        self.click("0391")
        self.assertEqual((self.marked(), self.in_the_file()), ([], {"0391": ("good", "no")}))
        with patch.object(self.scans.context, "import_scans") as imported:
            self.click("0392", double=True)
        imported.assert_not_called()

    def test_the_key_for_the_selected_rows(self) -> None:
        self.open()
        self.click("0391")
        self.choose("0391", "0393")
        self.key()
        self.assertEqual(self.marked(), ["0393", "0391"])
        self.key()
        self.assertEqual((self.marked(), self.list.is_typing()), ([], False))
        self.list.clearSelection()
        self.key()
        self.assertEqual(self.marked(), [])

    def test_a_mark_of_another_computer_comes_with_the_next_look(self) -> None:
        self.open()
        self.type("0391", "good")
        (self.root / NOTES_NAME).write_text(f"ScanID,Session,Path,Notes,Marked\n391,{SESSION},0391 Fe,good,x\n", "utf-8")
        self.look()
        self.assertEqual(self.marked(), ["0391"])

    def test_while_a_note_is_typed(self) -> None:
        self.open()
        self.type("0392", "dark")
        self.scans.cmb_show.setCurrentText("With notes")
        self.choose("0392")
        QTest.keyClick(self.list, Qt.Key.Key_Return)
        self.list.cells.editor.selectAll()
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Delete)
        self.scans.cmb_show.setCurrentText("Marked")
        self.look()
        self.assertEqual((self.names(), self.list.is_typing()), (["0392"], True))
        QTest.keyClicks(self.list.cells.editor, "bright")
        QTest.keyClick(self.list.cells.editor, Qt.Key.Key_Return)
        self.until(lambda: not self.list.is_typing() and self.names() == [] and not self.scans._writer.running)
        self.assertEqual(self.in_the_file(), {"0392": ("bright", "")})

    def test_show(self) -> None:
        self.open()
        self.type("0391", "good")
        self.click("0393")
        self.click("0391")
        show = self.scans.cmb_show
        self.assertEqual([show.itemText(at) for at in range(show.count())], ["All scans", "With notes", "Marked"])
        self.assertEqual(self.said(), ScanList.HINT)
        for which, words, expected in (
            ("With notes", "", ["0391"]), ("Marked", "", ["0393", "0391"]), ("Marked", "good", ["0391"]), ("All scans", "", None),
        ):
            show.setCurrentText(which)
            self.scans.edit_filter.setText(words)
            self.assertEqual(self.names(), expected or ["0393", "0392", "0391", "0390"])
            hidden = "" if expected is None else f"{len(expected)} of 4 rows are shown, {4 - len(expected)} hidden by Show or Filter."
            self.assertEqual(self.said(), hidden or ScanList.HINT)
        show.setCurrentText("Marked")
        write_scan(self.root / "0394 Fe", "0394", 2, minutes=30)
        self.look()
        self.assertEqual((self.names(), self.said()), (["0393", "0391"], "2 of 5 rows are shown, 3 hidden by Show or Filter."))
        self._close_scans()
        self.window.scan_window = None
        self.open()
        self.assertEqual((self.scans.cmb_show.currentText(), len(self.names())), ("All scans", 5))

    def test_the_widths_of_an_older_athina_stay(self) -> None:
        header = QHeaderView(Qt.Orientation.Horizontal, self.window)
        header.setModel(QStandardItemModel(0, 7, header))
        header.resizeSection(PATH, 321)
        app_settings().setValue(COLUMNS_BEFORE_KEY, bytes(header.saveState().toHex()).decode("ascii"))
        dispose(header)
        scans = self.open()
        self.assertEqual((self.list.columnWidth(PATH), self.list.header().visualIndex(MARK)), (321, 0))
        self.list.setColumnWidth(PATH, 222)
        scans.close()
        self.window.scan_window = None
        self.open()
        self.assertEqual((self.list.columnWidth(PATH), self.list.header().visualIndex(MARK)), (222, 0))
        self.assertEqual(self.list.header().visualIndex(NOTES), 7)

    def test_the_experiment_has_the_marks(self) -> None:
        self.open()
        self.click("0391")
        self.type("0390", "good")
        [notes] = kept_scan_notes(self.window.experiment).values()
        self.assertEqual([(note["scan_id"], note["text"], note["marked"]) for note in notes], [("0390", "good", ""), ("0391", "", "yes")])
        other = Experiment()
        add_scan_notes(other, "/data", [{**notes[1], "text": "dark", "marked": ""}])
        add_scan_notes(other, "/data", notes)
        self.assertEqual([(note["text"], note["marked"]) for note in kept_scan_notes(other)["/data"]], [("good", ""), ("dark", "yes")])
        self.click("0391")
        self.assertEqual([note["scan_id"] for note in kept_scan_notes(self.window.experiment)[os.path.normpath(self.root)]], ["0390"])


class SpectrumTests(ScanCase):
    """The curve below the image: the mean in a rectangle drawn on it."""

    SIDE = 700  # more than a preview has

    def setUp(self) -> None:
        super().setUp()
        self.random = np.random.default_rng(3)
        self.measured: dict[str, list[np.ndarray]] = {}

    def write(self, scan_id: str, count: int, *, first: int = 0, side: int | None = None, minutes: float = 0) -> list[Path]:
        paths = write_scan(self.root / scan_id, scan_id, count, first=first, minutes=minutes)
        side = side or self.SIDE
        for path in paths:
            image = self.random.integers(0, 60000, (side, side), dtype="<u2")
            written = path.stat().st_mtime
            path.write_bytes(_file_header(width=side, height=side, images=1) + _image_header(start_voltage=2.2) + image.tobytes())
            os.utime(path, (written, written))
            self.measured.setdefault(scan_id, []).append(image[::-1])  # (the file begins with the lowest row)
        return paths

    def by_hand(self, scan_id: str, box: Box) -> list[float]:
        return [float(image[box.top : box.bottom, box.left : box.right].astype(float).mean()) for image in self.measured[scan_id]]

    def draw(self, *corners: tuple[int, int]) -> Box | None:
        picture = self.scans.preview.picture
        one, other = (QPoint(*corner) for corner in corners)
        QTest.mousePress(picture, Qt.MouseButton.LeftButton, pos=one)
        QTest.mouseMove(picture, other)
        QTest.mouseRelease(picture, Qt.MouseButton.LeftButton, pos=other)
        return self.scans.preview.box

    def curve(self) -> list[float]:
        return list(self.scans.preview.curve.line.yData)

    def all_read(self) -> None:
        preview = self.scans.preview

        def is_shown() -> bool:
            fits = preview.box is not None and preview.previews.shape(preview.shown) == preview.box.shape
            return not fits or np.array_equal(preview.previews.means(), self.curve(), equal_nan=True) and "…" not in self.said()

        self.until(lambda: not preview.previews.waits() and preview.shown is not None and is_shown())

    def said(self) -> str:
        return self.scans.preview.lbl_curve.text()

    def test_the_mean_of_the_measured_pixels(self) -> None:
        self.write("0390", 9)
        self.open()
        self.scans.resize(750, 720)  # with room for the whole image and the curve
        preview = self.scans.preview
        self.choose("0390")
        self.all_read()
        self.assertEqual((preview.curve.isVisible(), preview.btn_no_box.isVisible()), (False, False))
        self.assertEqual(self.said(), "Draw a rectangle to see its spectrum.")
        size = self.scans.size()
        self.assertIsNone(self.draw((50, 50), (51, 51)))  # a click
        box = self.draw((128, 192), (64, 32))  # from any corner
        self.assertEqual(box, Box(175, 87, 350, 525, 700, 700))
        self.all_read()
        self.assertTrue(preview.curve.isVisible())
        np.testing.assert_allclose(self.curve(), self.by_hand("0390", box), rtol=1e-12)
        self.assertEqual(list(preview.curve.line.xData), list(range(1, 10)))
        self.assertEqual((self.said(), self.scans.size()), ("Mean in the rectangle", size))
        box = self.draw((254, 254), (-9, -9))  # beyond the image
        self.assertEqual(box, Box(0, 0, 695, 695, 700, 700))
        self.all_read()
        np.testing.assert_allclose(self.curve(), self.by_hand("0390", box), rtol=1e-12)
        preview.curve.clicked.emit(4)
        self.assertEqual(preview.lbl_image.text(), "Image 5 of 9")
        preview.btn_no_box.click()
        self.assertEqual((preview.box, preview.curve.isVisible()), (None, False))

    def test_new_images_and_other_scans(self) -> None:
        self.write("0390", 3)
        self.write("0391", 4, minutes=5)
        self.write("0392", 2, minutes=10, side=300)
        self.open()
        self.choose("0391")
        self.all_read()
        box = self.draw((20, 20), (100, 60))
        self.all_read()
        self.write("0391", 7, first=4, minutes=5)
        self.look()
        self.until(lambda: len(self.curve()) == 7)
        self.all_read()
        np.testing.assert_allclose(self.curve(), self.by_hand("0391", box), rtol=1e-12)
        self.choose("0390")  # the rectangle stays
        self.all_read()
        np.testing.assert_allclose(self.curve(), self.by_hand("0390", box), rtol=1e-12)
        self.choose("0392")
        self.all_read()
        self.assertEqual((self.said(), self.scans.preview.curve.isVisible()), ("The rectangle is for 700 × 700 pixels.", False))
        self.choose("0391")
        self.all_read()
        np.testing.assert_allclose(self.curve(), self.by_hand("0391", box), rtol=1e-12)

    def test_what_cannot_be_read_is_a_gap(self) -> None:
        paths = self.write("0390", 8)
        paths[2].write_bytes(paths[2].read_bytes()[:-5000])
        CloudDrive(self, paths[5])
        self.open()
        self.choose("0390")
        self.all_read()
        box = self.draw((20, 20), (100, 60))
        self.all_read()
        curve, expected = np.array(self.curve()), np.array(self.by_hand("0390", box))
        self.assertEqual(list(np.flatnonzero(np.isnan(curve))), [2, 5])
        known = np.isfinite(curve)
        np.testing.assert_allclose(curve[known], expected[known], rtol=1e-12)
        self.assertEqual(self.said(), "Mean in the rectangle, 6 of 8 images")

    def test_the_points_come_one_after_the_other(self) -> None:
        self.write("0390", 20)
        self.open()
        self.choose("0390")
        self.all_read()
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0):
            box = self.draw((20, 20), (100, 60))
            self.until(lambda: len(reader.read) == 1)
            reader.let(2)
            self.until(lambda: int(np.isfinite(self.curve()).sum()) == 2)
            self.assertEqual(self.said(), "Mean in the rectangle, 2 of 20 images …")
            alone = self.scans.preview.curve.alone
            self.assertEqual(list(alone.xData), [at + 1 for at in range(20) if np.isfinite(self.curve()[at])])  # to be seen, too
            # Another rectangle while an image is being read for the first.
            box = self.draw((40, 40), (90, 90))
            reader.let(100)
            self.all_read()
        np.testing.assert_allclose(self.curve(), self.by_hand("0390", box), rtol=1e-12)
        self.assertEqual(reader.most_at_once, 1)

    def test_a_long_scan_is_read_in_part_and_says_so(self) -> None:
        self.write("0390", 60, side=600)
        with patch.object(Previews, "MOST_BYTES", 0):  # room for 32
            self.open()
            self.choose("0390")
            self.all_read()
            box = self.draw((20, 20), (100, 60))
            self.all_read()
            curve = np.array(self.curve())
            known = np.isfinite(curve)
            self.assertLess(known.sum(), 40)
            np.testing.assert_allclose(curve[known], np.array(self.by_hand("0390", box))[known], rtol=1e-12)
            self.assertEqual(self.said(), f"Mean in the rectangle, {known.sum()} of 60 images")

    def test_the_images_of_one_file(self) -> None:
        path = self.root / "stack.tif"
        layers = self.random.normal(100, 5, (6, 40, 30)).astype(np.float32)
        layers[3, 5:30, 5:20] = np.nan
        tifffile.imwrite(path, layers, photometric="minisblack")
        self.open()
        self.choose("stack.tif")
        self.all_read()
        box = self.draw((100, 60), (140, 120))
        self.assertEqual((box.width, box.height), (30, 40))
        self.all_read()
        part = layers[:, box.top : box.bottom, box.left : box.right].astype(float)
        expected = [np.nan if np.isnan(one).all() else np.nanmean(one) for one in part]
        self.assertTrue(np.isnan(expected[3]))
        np.testing.assert_allclose(self.curve(), expected, rtol=1e-12)

    def test_files_with_several_images_each(self) -> None:
        folder = self.root / "Fe series"
        folder.mkdir()
        layers = self.random.normal(100, 5, (4, 3, 40, 30)).astype(np.float32)
        for number, own in enumerate(layers, 1):
            tifffile.imwrite(folder / f"Fe_{number}.tif", own, photometric="minisblack")
        self.open()
        self.choose("Fe series")
        self.all_read()
        header = self.scans.preview.lbl_header
        self.assertEqual(header.text(), "the first of 3 images of this file, 30 × 40 pixels")
        box = self.draw((100, 60), (140, 120))
        self.all_read()
        part = layers[:, 0, box.top : box.bottom, box.left : box.right].astype(float)
        np.testing.assert_allclose(self.curve(), part.mean(axis=(1, 2)), rtol=1e-12)
        self.assertEqual(self.said(), "Mean in the rectangle of the first image of each file")


class PreviewTests(ScanCase):
    def setUp(self) -> None:
        super().setUp()
        self.files = [path.name for path in write_scan(self.root / "a", "0390", 40)]
        write_scan(self.root / "b", "0391", 3, minutes=5)

    def numbers(self, reader: Reader) -> list[int]:
        return [self.files.index(name) for name in reader.read]

    def image(self) -> str:
        return self.scans.preview.lbl_image.text()

    def test_the_images_of_the_chosen_scan(self) -> None:
        scans = self.open()
        self.assertEqual((self.image(), scans.preview.picture.text), ("", "Choose a scan to see its images."))
        self.choose("0390")
        slider = scans.preview.slider
        self.until(lambda: self.image() == "Image 1 of 40")
        self.assertEqual((slider.minimum(), slider.maximum(), slider.isEnabled()), (0, 39, True))
        self.assertEqual(scans.preview.lbl_header.text(), "5 µm, 0.25 s, start voltage 2.2 V")
        self.until(lambda: not scans.preview.previews._waiting and not scans.preview.previews.threads[-1].is_alive())
        slider.setValue(24)
        self.assertEqual((self.image(), scans.preview.shown), ("Image 25 of 40", 24))  # at once
        self.choose("0391")
        self.assertEqual(slider.maximum(), 2)
        self.choose("0390")  # as it was left
        self.assertEqual((self.image(), slider.value()), ("Image 25 of 40", 24))

    def test_every_eighth_first_then_those_near_the_slider(self) -> None:
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0):  # each takes long: one at a time
            scans = self.open()
            preview = scans.preview
            self.choose("0390")
            self.assertEqual((self.image(), preview.picture.values), ("Reading image 1 of 40 …", None))
            for count in range(1, 4):
                self.until(lambda: len(reader.read) == count)
                reader.let(1)
            self.until(lambda: self.image() == "Image 1 of 40" and len(reader.read) == 4)
            self.assertEqual(self.numbers(reader), [0, 8, 16, 24])
            preview.slider.setValue(11)  # it is not read yet: the nearest one, with its own number
            self.assertEqual((self.image(), preview.shown), ("Image 9 of 40 (reading 12 …)", 8))
            time.sleep(1.5 * Previews.REST_S)  # the slider rests
            reader.let(1)
            self.until(lambda: len(reader.read) == 5)
            self.assertEqual(self.numbers(reader)[4:], [11])
            reader.let(1)
            self.until(lambda: self.image() == "Image 12 of 40")
            reader.let(100)
            self.until(lambda: len(reader.read) == 40)
            self.assertEqual(self.numbers(reader)[5:7], [32, 10])
            self.assertEqual(sorted(self.numbers(reader)), list(range(40)))  # each once
        self.assertEqual(reader.most_at_once, 1)

    def test_while_the_slider_moves_the_coarse_steps_go_on(self) -> None:
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0), patch.object(Previews, "REST_S", 60.0):
            self.open()
            self.choose("0390")
            self.until(lambda: len(reader.read) == 1)
            self.scans.preview.slider.setValue(19)
            for count in range(2, 6):
                reader.let(1)
                self.until(lambda: len(reader.read) == count)
            self.assertEqual(self.numbers(reader), [0, 16, 24, 8, 32])

    def test_up_to_three_readers_where_a_file_takes_no_time(self) -> None:
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 60.0):
            self.open()
            self.choose("0390")
            self.until(lambda: len(reader.read) == 1)
            QTest.qWait(50)
            self.assertEqual(reader.at_once, 1)  # it is not known before
            reader.let(1)
            self.until(lambda: reader.at_once == 3)
            reader.let(100)
            self.until(lambda: len(reader.read) == 40)
        self.assertEqual(reader.most_at_once, 3)
        self.assertEqual(len(set(reader.read)), 40)

    def test_leaving_the_scan_or_the_window_stops_the_reading(self) -> None:
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0):
            scans = self.open()
            for leave in (lambda: self.choose("0391"), lambda: self.list.clearSelection(), scans.close):
                self.window.show_scan_list()
                self.choose("0390")
                self.until(lambda: reader.at_once == 1)
                leave()
                reader.read.clear()
                reader.let(1)
                self.until(lambda: reader.at_once == 0 or reader.read)
                QTest.qWait(30)
                self.assertFalse(set(reader.read) & set(self.files))
                reader.let(3)
                self.until(lambda: reader.at_once == 0 and not scans.preview.previews._readers)

    def test_a_reader_that_hangs_does_not_keep_the_others_waiting(self) -> None:
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0), patch.object(Previews, "STUCK_S", 0.1):
            self.open()
            self.choose("0390")
            self.until(lambda: reader.at_once == 1)
            QTest.qWait(150)
            self.choose("0391")
            self.until(lambda: reader.at_once == 2)
            for name in ("0390", "0391", "0390", "0391", "0390"):
                QTest.qWait(120)
                self.choose(name)
            self.assertLessEqual(reader.at_once, 2 * Previews.READERS)  # of each folder no more than of one

    def test_another_reader_begins_by_itself(self) -> None:
        """After one has hung for a while; nobody has to touch anything."""
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0), patch.object(Previews, "STUCK_S", 0.3):
            self.open()
            self.choose("0390")
            self.until(lambda: reader.at_once == 1)
            self.choose("0391")  # at once: the first one does not count as stuck yet
            self.assertEqual(reader.at_once, 1)
            self.until(lambda: reader.at_once == 2)
            self.assertTrue(reader.read[1].startswith("20260612_1020"))
            self.until(lambda: self.scans.preview.picture.text == "The drive does not answer.")
            self.assertEqual(self.image(), "Reading image 3 of 3 …")
            reader.let(100)
            self.until(lambda: self.image() == "Image 3 of 3")

    def test_readers_that_hang_are_left_with_their_drive(self) -> None:
        """Three that hang ended the preview of every other scan."""
        reader = Reader(self)
        real, there = reader.real, str(self.root / "a")
        free = threading.Event()
        self.addCleanup(free.set)

        def hangs(path, **options):
            if str(path).startswith(there):
                free.wait(20)
            return real(path, **options)

        other = Path(tempfile.mkdtemp(dir=self.root.parent))
        write_scan(other, "0001", 2)
        with patch.object(scan_window, "load_stack_auto", hangs), patch.object(Previews, "STUCK_S", 0.1):
            self.open()
            self.choose("0390")
            self.until(lambda: len(self.scans.preview.previews._readers) == Previews.READERS)
            QTest.qWait(150)
            self.choose("0391")
            self.until(lambda: self.image() == "Image 3 of 3")
            self.choose("0390")
            with patch.object(Previews, "MOST_STUCK", len(self.scans.preview.previews._readers)):  # no more of them
                self.open(other)
                self.choose("0001")
                self.until(lambda: self.image() == "Image 2 of 2")
            free.set()
            self.until(lambda: not self.scans.preview.previews._readers)

    def test_hdf5_never_reads_on_the_drive(self) -> None:
        """While it waits for one that hangs all of athina stands still. So it
        gets a copy, with the files that the images are in."""
        folder = self.root / "h5"
        folder.mkdir()
        images = np.random.default_rng(1).random((3, 16, 16))
        with h5py.File(folder / "raw_1.h5", "w") as h5:
            h5["data"] = images
        with h5py.File(folder / "linked.h5", "w") as h5:
            h5["entry/data"] = h5py.ExternalLink("raw_1.h5", "/data")
        layout = h5py.VirtualLayout((3, 16, 16), images.dtype)
        layout[:] = h5py.VirtualSource("raw_1.h5", "data", (3, 16, 16))
        with h5py.File(folder / "virtual.h5", "w") as h5:
            h5.create_virtual_dataset("data", layout)
        opened, real = [], h5py.File.__init__

        def noted(file, name, *args, **options):
            opened.append(str(name))
            real(file, name, *args, **options)

        self.open()
        with patch.object(h5py.File, "__init__", noted):
            for name in ("raw_1", "linked", "virtual"):
                with self.subTest(name):
                    self.choose(f"h5/{name}.h5")
                    self.until(lambda: self.image() == "Image 1 of 3")
                    np.testing.assert_array_equal(self.scans.preview.picture.values, small_image(images[0]))
        self.assertTrue(opened)
        self.assertEqual([name for name in opened if name.startswith(str(self.root))], [])
        self.assertEqual([name for name in opened if os.path.exists(name)], [])  # and the copies are gone

    def test_another_import_profile_reads_the_hdf5_files_again(self) -> None:
        with h5py.File(self.root / "two.h5", "w") as h5:
            h5["a"], h5["b"] = np.zeros((1, 16, 16)), np.ones((5, 32, 32))
        self.open()
        profile = [{"data_path": "/a"}]
        self.scans.preview._profile = lambda: profile[0]
        self.choose("two.h5")
        self.until(lambda: self.image() == "Image 1 of 1")
        profile[0] = {"data_path": "/b"}
        self.look()
        self.until(lambda: self.image() == "Image 1 of 5")
        profile[0] = {"data_path": "/a"}
        self.choose("0391")
        self.choose("two.h5")
        self.until(lambda: self.image() == "Image 1 of 1")

    def test_a_slider_left_at_its_end_follows(self) -> None:
        """Also after another scan was looked at."""
        self.open()
        self.choose("0391")
        slider = self.scans.preview.slider
        self.assertEqual(slider.value(), 2)
        slider.setValue(0)
        slider.setValue(2)
        write_scan(self.root / "b", "0391", 5, first=3, minutes=5)
        self.look()
        self.assertEqual(slider.value(), 4)
        self.choose("0390")
        write_scan(self.root / "b", "0391", 7, first=5, minutes=5)
        self.look()
        self.choose("0391")
        self.assertEqual((slider.value(), slider.maximum()), (6, 6))
        slider.setValue(1)
        self.choose("0390")
        self.choose("0391")
        self.assertEqual(slider.value(), 1)

    def test_an_image_that_is_written_over_is_read_again(self) -> None:
        write_dat(self.root / "overview.dat", 5)
        self.open()
        for number in range(30):
            write_dat(self.root / f"later {number}.dat")
        for _ in range(3):
            self.look()
        self.choose("overview.dat")
        self.until(lambda: "2.2 V" in self.scans.preview.lbl_header.text())
        raw = _file_header(width=8, height=8, images=1) + _image_header(start_voltage=9.9) + bytes(128)
        with open(self.root / "overview.dat", "r+b") as handle:  # in its place
            handle.write(raw)
        os.utime(self.root / "overview.dat", (1e9, 1e9))
        self.look()
        self.until(lambda: "9.9 V" in self.scans.preview.lbl_header.text())

    def test_new_images_of_a_running_scan_join(self) -> None:
        scans = self.open()
        self.choose("0391")
        preview = scans.preview
        self.until(lambda: self.image() == "Image 3 of 3")  # of one that is running the newest
        write_scan(self.root / "b", "0391", 5, first=3, minutes=5)
        self.look()
        self.until(lambda: self.image() == "Image 5 of 5 (running)")  # and it follows
        preview.slider.setValue(1)
        write_scan(self.root / "b", "0391", 6, first=5, minutes=5)
        self.look()
        self.until(lambda: self.image() == "Image 2 of 6 (running)")  # not when it was moved away
        self.assertEqual((preview.slider.maximum(), preview.slider.value()), (5, 1))
        write_scan(self.root / "c", "0392", 1, minutes=9)
        self.look()
        self.until(lambda: self.image() == "Image 2 of 6")  # finished

    def test_a_file_that_is_not_whole_yet(self) -> None:
        """The newest one of a scan that may be running is just being written: the
        one before stays in sight, and it comes without another look."""
        scans = self.open()
        newest = write_scan(self.root / "b", "0391", 4, first=3, minutes=5)[0]
        whole = newest.read_bytes()
        newest.write_bytes(whole[:420])
        self.look()
        with patch.object(Preview, "AGAIN_S", 0.05):
            self.choose("0391")
            self.until(lambda: scans.preview._times > 1)
            self.assertEqual(self.image(), "Image 3 of 4 (reading 4 …)")
            self.assertIsNotNone(scans.preview.picture.values)
            newest.write_bytes(whole)
            self.until(lambda: self.image() == "Image 4 of 4 (running)")
            self.assertIsNotNone(scans.preview.picture.values)

    def test_an_image_that_stays_damaged(self) -> None:
        """It is not read again for ever, and not at all once the scan is finished."""
        newest = write_scan(self.root / "b", "0391", 4, first=3, minutes=5)[0]
        newest.write_bytes(newest.read_bytes()[:420])
        scans = self.open()
        preview = scans.preview

        def says_why() -> bool:
            return self.image() == "Image 4 of 4" and "Unexpected end" in preview.lbl_header.text()

        with patch.object(Preview, "AGAIN_S", 0.01), patch.object(Preview, "MOST_TIMES", 3):
            self.choose("0391")
            self.until(says_why)
            self.assertEqual((preview._times, preview.picture.values, preview.picture.text), (3, None, "It cannot be shown."))
            self.assertFalse(preview._again.isActive())
        self.assertFalse(preview._is_coming(2))
        preview._half_seen = None
        self.assertTrue(preview._is_coming(3))
        write_scan(self.root / "c", "0392", 2, minutes=9)
        self.look()
        self.assertTrue(preview.scan.finished)
        self.until(says_why)
        self.assertFalse(preview._is_coming(3))

    def test_what_a_cloud_drive_keeps_online_is_never_read(self) -> None:
        drive = CloudDrive(self, *(self.root / "a" / name for name in self.files))
        scans = self.open()
        self.choose("0390")
        self.until(lambda: scans.preview.picture.text == "online only" and not scans.preview.previews._readers)
        self.assertEqual((self.image(), scans.preview.picture.values), ("Image 1 of 40", None))
        self.assertEqual(scans.preview.lbl_header.text(), "")  # (said once)
        self.assertEqual((drive.read_early, drive.downloads), ([], []))
        drive.online -= {drive._key(self.root / "a" / name) for name in self.files[8:]}
        self.look()
        scans.preview.slider.setValue(12)
        self.until(lambda: self.image() == "Image 13 of 40" and scans.preview.picture.values is not None)
        scans.preview.slider.setValue(2)  # not the nearest one in its place
        self.assertEqual((scans.preview.picture.text, self.image()), ("online only", "Image 3 of 40"))
        self.assertEqual(drive.read_early, [])

    def test_the_images_of_an_stxm_scan_are_online(self) -> None:
        (self.root / "map.hdr").write_text("ScanDefinition = {}")
        (self.root / "map_a.xim").write_text("1 2\n3 4\n")
        drive = CloudDrive(self, self.root / "map_a.xim")
        scans = self.open()
        self.choose("map.hdr")
        self.until(lambda: scans.preview.picture.text == "online only")
        self.assertEqual(drive.read_early, [])

    def test_new_files_while_the_others_are_read(self) -> None:
        """Each file is read once, also the one that is being read then."""
        reader = Reader(self)
        with patch.object(Previews, "LONG_S", 0.0):
            self.open()
            self.choose("0391")
            for count in range(4, 7):
                self.until(lambda: reader.at_once == 1)
                write_scan(self.root / "b", "0391", count, first=count - 1, minutes=5)
                self.look()
                reader.let(1)
            reader.let(100)
            self.until(lambda: len(set(reader.read)) == 6 and not self.scans.preview.previews._readers)
        self.assertEqual(len(reader.read), 6)

    def test_closed_and_opened_again(self) -> None:
        scans = self.open()
        self.choose("0390")
        self.until(lambda: self.image() == "Image 1 of 40" and not scans.preview.previews._readers)
        look = scans._last_look[1]
        scans.close()
        scans._looked(look)  # of a look that ended just before
        self.window.show_scan_list()
        self.assertEqual((self.image(), scans.preview.picture.values is None), ("Image 1 of 40", False))

    def test_the_memory_has_a_limit(self) -> None:
        write_scan(self.root / "c", "0392", 33, minutes=9)
        with patch.object(scan_window, "SMALL_SIDE", 4), patch.object(Previews, "MOST_BYTES", 16 * 34):
            scans = self.open()
            previews = scans.preview.previews

            def used() -> int:
                return sum(small.nbytes for kept in previews._kept.values() for small in kept.values())

            def kept() -> dict[str, int]:
                return {scan.scan_id: len(previews._kept[scan.key]) for scan in self.model.rows if scan.key in previews._kept}

            for name, expected in (("0391", {"0391": 3}), ("0392", {"0392": 33})):  # the one before went first
                self.choose(name)
                self.until(lambda: not previews._readers and not previews._waiting)
                self.assertEqual(kept(), expected)
            self.choose("0390")
            self.until(lambda: not previews._readers)
            self.assertLessEqual(used(), 16 * 34)
            self.assertEqual(list(kept()), ["0390"])
            kept = {self.files.index(file.name) for file in previews._kept[self.model.rows[self.row("0390")].key]}
            self.assertLessEqual({0, 8, 16, 24, 32, 1, 2, 3}, kept)
            for at in range(0, 40, 3):
                scans.preview.slider.setValue(at)
                self.until(lambda: scans.preview.shown == at)
                self.assertLessEqual(used(), 16 * 34)

    def test_the_layers_of_a_single_file(self) -> None:
        write_dat(self.root / "stack.dat", images=5)
        scans = self.open()
        self.choose("stack.dat")
        self.until(lambda: self.image() == "Image 1 of 5")
        scans.preview.slider.setValue(3)
        self.assertEqual((self.image(), scans.preview.lbl_header.text()), ("Image 4 of 5", "5 µm, 0.25 s, start voltage 5.2 V"))
        self.choose("0390")
        self.choose("stack.dat")
        self.assertEqual((self.image(), scans.preview.slider.maximum()), ("Image 4 of 5", 4))
        self.look(True)
        self.assertEqual((self.image(), scans.preview.slider.maximum()), ("Image 4 of 5", 4))

    def test_every_format_that_is_listed_has_a_picture(self) -> None:
        item = Experiment().add_stack(ImageStack(np.random.default_rng(1).random((3, 12, 16)) * 1000, name="w"))
        for name, kind in (("a.tif", "TIFF"), ("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.gif", "GIF")):
            export_image_item(item, self.root / name, format_name=kind, scope="layer" if kind in ("PNG", "JPEG") else "stack")
        np.save(self.root / "a.npy", np.random.default_rng(1).random((2, 12, 16)))
        import h5py

        with h5py.File(self.root / "a.h5", "w") as h5:
            h5["entry/data"] = np.random.default_rng(1).random((4, 12, 16))
        scans = self.open()
        for name, count in (("a.tif", 3), ("a.png", 1), ("a.jpg", 1), ("a.gif", 3), ("a.npy", 2), ("a.h5", 4)):
            with self.subTest(name):
                self.choose(name)
                self.until(lambda: scans.preview.picture.values is not None and self.image() == f"Image 1 of {count}")
                self.assertGreater(np.ptp(scans.preview.picture.values), 200)

    def test_a_file_that_is_too_large_is_not_read(self) -> None:
        write_dat(self.root / "stack.dat", images=5)
        reader = Reader(self, waits=False)
        with patch.object(scan_window, "LARGEST_READ", 1000):
            self.open()
            self.choose("stack.dat")
            self.until(lambda: "too large" in self.scans.preview.picture.text)
        self.assertEqual(reader.read, [])

    def test_a_small_file_with_large_data_is_not_read(self) -> None:
        """Packed, a detector's data are a hundredth of what they take."""
        import h5py
        import tifffile

        with h5py.File(self.root / "packed.h5", "w") as h5:
            h5.create_dataset("data", (50, 600, 600), "u2", chunks=(1, 600, 600), compression="gzip")
        tifffile.imwrite(self.root / "packed.tif", np.zeros((50, 600, 600), "u2"), compression="zlib", photometric="minisblack")
        reader = Reader(self, waits=False)
        with patch.object(scan_window, "LARGEST_READ", 60_000_000):
            self.open()
            for name in ("packed.h5", "packed.tif"):
                self.assertLess((self.root / name).stat().st_size, 1_000_000)
                self.choose(name)
                self.until(lambda: "too large" in self.scans.preview.picture.text)
        self.assertEqual(reader.read, [])

    def test_the_small_image(self) -> None:
        rng = np.random.default_rng(1)
        values = rng.normal(1000, 50, (1024, 2048))
        small = small_image(values)
        self.assertEqual((small.shape, small.dtype), ((256, 512), np.uint8))
        self.assertEqual(small_image(values[:50, :60]).shape, (50, 60))  # not made larger
        y, x = np.mgrid[-1:1:600j, -1:1:600j]
        in_field = np.where(np.hypot(x, y) < 0.95, 5000 + 300 * x, 100.0)  # dark around the field of view
        small = small_image(in_field)
        self.assertEqual(small[0, 0], 0)
        self.assertGreater(np.ptp(small[200:300, 100:400].astype(int)), 120)  # its own contrast is seen
        gaps = values.copy()
        gaps[:300] = np.nan
        self.assertEqual(small_image(gaps)[0, 0], 0)
        self.assertEqual(small_image(np.full((9, 9), 7.0)).max(), 0)  # flat
        self.assertEqual(small_image(np.full((9, 9), np.nan)).max(), 0)
        self.assertGreater(np.ptp(small_image(rng.normal(size=(9, 9)) + 1j)), 200)

    def test_what_the_header_says(self) -> None:
        def entry(value, units=""):
            return {"value": value, "units": units}

        for attrs, said in (
            ({"FOV": entry(10.0, "um"), "Camera Exposure": entry(0.5, "s"), "Start Voltage": entry(2.2000000476, "V")}, "10 µm, 0.5 s, start voltage 2.2 V"),
            # As the header has them, in single precision: four digits made two images of a scan alike.
            ({"Start Voltage": entry(float(np.float32(148.35)), "V")}, "start voltage 148.35 V"),
            ({"Start Voltage": entry(float(np.float32(1000.35)), "V")}, "start voltage 1000.35 V"),
            ({"FOV": entry("LEEM"), "Start Voltage": entry(None, "V")}, "LEEM"), ({}, ""), ({"FOV": "5 um"}, ""),
        ):
            self.assertEqual(header_text(attrs), said)
        layers = {"Start Voltage": entry([1.0, 2.5], "V"), "FOV": entry([5.0, 5.0], ["um", "um"])}
        self.assertEqual([header_text(layers, at) for at in range(3)], ["5 µm, start voltage 1 V", "5 µm, start voltage 2.5 V", ""])


class ImportTests(ScanCase):
    def setUp(self) -> None:
        super().setUp()
        self.files = write_scan(self.root / "a" / "raw", "0390", 12)
        self.boxes: list[str] = []
        patcher = patch.object(QMessageBox, "critical", lambda *args: self.boxes.append(args[2]))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_scans_with_a_text_for_a_scan_id(self) -> None:
        """Imported, filtered, sorted, given to a macro, as those with a number."""
        (self.root / "b").mkdir()
        for name in ("Co_scan2_1", "Co_scan2_2", "Co_scan10_1", "0012_1", "plain"):
            write_dat(self.root / "b" / f"{name}.dat")
        self.window._apply_preferences(Preferences(scan_lines=(ScanLine("text", "{name}_{number}"),)))
        self.addCleanup(app_settings().remove, "application/preferences")
        self.open(self.root / "b")
        self.list.sortByColumn(SCAN_ID, Qt.SortOrder.AscendingOrder)
        self.assertEqual(self.names(), ["plain.dat", "0012", "Co_scan2", "Co_scan10"])
        self.type("Co_scan2", "good")
        self.choose("0012", "Co_scan2")
        self.scans.import_chosen()
        self.assertEqual(sorted(self.items()), ["Co_scan2", "w0012"])
        item = next(item for item in self.window.experiment.items() if item.name == "Co_scan2")
        self.assertEqual((item.stack.n_images, item.metadata[USER_NOTE_METADATA_KEY]["text"]), (2, "good"))
        self.until(lambda: "imported" in self.texts(STATE)["Co_scan2"])
        self.scans.edit_filter.setText("scan2")
        self.assertEqual(self.names(), ["Co_scan2"])
        self.window.macro_file.path = self.root.parent / "macros.py"
        self.window.macro_file.path.write_text("def count(files):\n    print(len(files), 'files')\n", "utf-8")
        self.window.macro_file._seen = None
        self.choose("Co_scan2")
        with patch.object(self.window, "run_macro") as run:
            self.window._run_macro_for_scans("count", self.list.chosen())
        self.assertEqual([path.name for path in run.call_args.kwargs["given"]["files"]], ["Co_scan2_1.dat", "Co_scan2_2.dat"])

    def test_a_scan_as_one_stack(self) -> None:
        self.open()
        self.type("0390", "good, small drift")
        self.choose("0390")
        self.assertEqual(self.scans.btn_import.text(), "Import as Stack")
        folder = self.window.experiment.create_folder("run")
        self.window.experiment.set_current_folder(folder.folder_id)
        self.scans.btn_import.click()
        [item] = self.window.experiment.items()
        self.assertEqual((item.name, item.parent_id, item.stack.data.shape), ("w0390", folder.folder_id, (12, 8, 8)))
        np.testing.assert_array_equal(item.stack.data[:, 0, 0], np.arange(12))
        attrs = item.metadata
        self.assertEqual(attrs["source_files"], [str(path) for path in self.files])
        self.assertEqual(
            {key: attrs[key] for key in attrs if key.startswith("load_id")},
            {
                "load_id": "0390", "load_id_pattern": "*-20260610-0390*", "load_id_search_root": str(self.root / "a" / "raw"),
                "load_id_search_scope": "root_only",
            },
        )
        self.assertEqual(attrs[USER_NOTE_METADATA_KEY]["text"], "good, small drift")
        self.assertEqual(self.window.workspace.selected_item_ids(), [item.item_id])
        self.assertIn("w0390 imported: 12 images.", self.said())
        self.assertIn("w0390 imported: 12 images.", self.window.statusBar().currentMessage())
        self.until(lambda: self.texts(STATE) == {"0390": "running?, imported"})
        self.assertEqual((self.boxes, self.window._chunk_runs), ([], 0))

    def test_the_order_is_that_of_time(self) -> None:
        folder = self.root / "numbered"
        folder.mkdir()
        for number in (2, 0, 1000000, 10, 1):
            write_dat(folder / f"20260428_092010-20260428-0019-{number:06d}.dat", number % 1000 + (500 if number > 1000 else 0))
        midnight = self.root / "midnight"
        midnight.mkdir()
        for value, name in enumerate(("20260612_235958-20260609-0007", "20260613_000001-20260609-0007", "20260613_000004-20260609-0007")):
            write_dat(midnight / f"{name}.dat", value)
        both = self.root / "both"  # by name alone, the second one would come first
        both.mkdir()
        for value, name in enumerate(("20260428_190000-20260428-0020", "20260428_190000-20260428-0020-000001")):
            write_dat(both / f"{name}.dat", value)
        self.open()
        self.choose("0019", "0007", "0020")
        self.assertEqual(self.scans.btn_import.text(), "Import 3 Stacks")
        self.scans.btn_import.click()
        values = {item.name: item.stack.data[:, 0, 0].tolist() for item in self.window.experiment.items()}
        self.assertEqual(values, {"w0019": [0, 1, 2, 10, 500], "w0020": [0, 1], "w0007": [0, 1, 2]})
        self.assertEqual(self.items(), ["w0019", "w0020", "w0007"])  # the oldest first

    def test_a_scan_that_is_running(self) -> None:
        """What is there by now, and the newest file only when it is whole."""
        self.open()
        [whole, cut] = write_scan(self.root / "a" / "raw", "0390", 14, first=12)
        cut.write_bytes(cut.read_bytes()[:450])
        self.choose("0390")
        self.scans.btn_import.click()
        [item] = self.window.experiment.items()
        np.testing.assert_array_equal(item.stack.data[:, 0, 0], np.arange(13))
        self.assertEqual(item.metadata["source_files"][-1], str(whole))
        # (It has more files than at the last look: so it runs.)
        self.assertIn("Scan 0390 is still running: these are its images so far.", self.said())
        self.assertIn(f"Not whole yet, so left out: {cut.name}.", self.said())
        self.look()
        self.until(lambda: self.texts(STATE) == {"0390": "running, partly imported"})
        self.scans.btn_import.click()
        self.assertIn("Scan 0390 is still running", self.said())
        self.assertEqual(len(self.items()), 2)

    def test_nothing_new_since_the_only_look(self) -> None:
        self.open()
        self.choose("0390")
        self.scans.btn_import.click()
        self.assertIn("Scan 0390 may still be running: these are its images so far.", self.said())

    def test_what_is_left_out_is_named(self) -> None:
        """An empty file, a number that is missing: every image after it moves up."""
        folder = self.root / "numbered"
        folder.mkdir()
        files = [folder / f"20260428_092010-20260428-0019-{number:06d}.dat" for number in range(7)]
        for number, path in enumerate(files):
            write_dat(path, number)
        files[2].write_bytes(b"")
        files[6].write_bytes(b"")
        files[4].unlink()
        self.open()
        self.choose("0019")
        tip = self.model.index(self.row("0019"), FILES).data(Qt.ItemDataRole.ToolTipRole)
        self.assertEqual(tip, f"Empty, so not counted: {files[2].name}, {files[6].name}.\nNo file has the number 4.")
        self.scans.btn_import.click()
        [item] = self.window.experiment.items()
        self.assertEqual(item.stack.data[:, 0, 0].tolist(), [0, 1, 3, 5])
        for said in (
            f"Not whole yet, so left out: {files[6].name}.", f"Empty, so left out: {files[2].name}.",
            "Scan 0019 has no file with the number 4.",
        ):
            self.assertIn(said, self.said())

    def test_a_scan_that_is_another_one_by_now_is_not_imported(self) -> None:
        """Its files went since the list was read, and others have its name: they
        came in with the note on the old ones."""
        self.open()
        self.choose("0390")
        [scan] = self.scans.list.chosen()
        self.until(lambda: not self.scans.preview.previews._readers)
        self.files[1].unlink()
        self.window.import_scans([(scan, "before heating")])
        self.assertIn(f"No longer there, so not in it: {self.files[1].name}.", self.said())
        before = len(self.window.experiment.items())
        self.until(lambda: not self.scans.preview.previews._readers)  # Windows deletes no file that is read
        for path in self.files:
            path.unlink(missing_ok=True)
        write_dat(self.files[0].with_name(f"20260612_235900-{SESSION}-0390.dat"), 7)
        with patch.object(QMessageBox, "critical") as box:
            self.window.import_scans([(scan, "before heating")])
        self.assertIn("It has other files now than in the list", box.call_args.args[2])
        self.assertEqual(len(self.window.experiment.items()), before)

    def test_a_damaged_file_is_named(self) -> None:
        """It is no image any more; but all images after it move up."""
        for at in (4, -1):  # and the newest
            with self.subTest(at):
                whole = self.files[at].read_bytes()
                self.files[at].write_bytes(bytes(len(whole) // 2))
                self.open()
                self.look(everything=True)
                self.choose("0390")
                tip = self.model.index(self.row("0390"), FILES).data(Qt.ItemDataRole.ToolTipRole)
                self.assertEqual(tip, f"No image, or damaged, so not counted: {self.files[at].name}.")
                self.scans.btn_import.click()
                self.assertEqual(self.window.experiment.items()[-1].stack.n_images, 11)
                self.assertIn(f"No image, or damaged, so left out: {self.files[at].name}.", self.said())
                self.files[at].write_bytes(whole)

    def test_the_last_file_is_left_out_only_when_it_is_cut_off(self) -> None:
        self.open()
        self.choose("0390")
        real, last = app_scans.load_stack_auto, self.files[-1]
        for error, why in (
            *(() if os.name == "nt" else ((PermissionError(errno.EACCES, "Permission denied"), "Permission denied"),)),
            (TimeoutError(errno.ETIMEDOUT, "Operation timed out"), "Operation timed out"),
        ):
            def reads(path, error=error, **options):
                if path == last:
                    raise error
                return real(path, **options)

            self.boxes.clear()
            with patch.object(app_scans, "load_stack_auto", reads):
                self.scans.btn_import.click()
            [said] = self.boxes
            self.assertIn(why, said)
            self.assertIn(last.name, said)
        self.assertEqual(self.items(), [])

        # (Windows says "permission denied" of a file that another program has open.)
        for system, error in ((os.name, BlockingIOError(errno.EAGAIN, "unable to lock file")), ("nt", PermissionError(errno.EACCES, "Permission denied"))):
            def is_being_written(path, error=error, **options):
                if path == last:
                    raise error
                return real(path, **options)

            with patch.object(app_scans, "load_stack_auto", is_being_written), patch.object(app_scans, "os", _System(system)):
                self.scans.btn_import.click()
            self.assertIn(f"Not whole yet, so left out: {last.name}.", self.said())

    def test_a_tiff_file_with_some_of_its_images(self) -> None:
        folder = self.root / "tiff"
        folder.mkdir()
        files = []
        for number in range(4):
            files.append(folder / f"20260612_1500{number:02d}-20260610-0400.tif")
            with tifffile.TiffWriter(files[-1]) as tiff:
                for layer in range(3):
                    tiff.write(np.full((64, 64), 10 * number + layer, "<u2"), contiguous=False)
        whole = files[-1].read_bytes()
        self.open()
        self.choose("0400")
        for part in (0.2, 0.5, 0.8):
            with self.subTest(part):
                files[-1].write_bytes(whole[: int(part * len(whole))])
                self.scans.btn_import.click()
                self.assertEqual(self.window.experiment.items()[-1].stack.data[:, 0, 0].tolist(), [0, 1, 2, 10, 11, 12, 20, 21, 22])
                self.assertIn(f"Not whole yet, so left out: {files[-1].name}.", self.said())
        files[-1].write_bytes(whole)
        self.scans.btn_import.click()
        self.assertEqual(self.window.experiment.items()[-1].stack.n_images, 12)
        (self.root / "cut.tif").write_bytes(whole[: len(whole) // 2])  # by itself it is imported, and that is told
        self.look()
        self.choose("cut.tif")
        self.scans.btn_import.click()
        self.assertIn("the file is cut off after 1 image", self.said())
        self.assertEqual(self.boxes, [])

    def test_what_a_spectrum_lacks_is_said(self) -> None:
        with nexus_files.writing(self.root / "stopped.nxs") as h5:
            data = nexus_files.group(nexus_files.entry(h5), "data", "NXdata", signal="counts", axes=["energy"])
            nexus_files.field(data, "counts", np.arange(5.0))
            nexus_files.field(data, "energy", [700.0, 701.0, 702.0, np.nan, np.nan], "eV")
        self.open()
        self.choose("stopped.nxs")
        self.scans.btn_import.click()
        self.assertEqual(self.window.experiment.items()[-1].profile.size, 3)
        for said in (self.said(), self.window.statusBar().currentMessage()):
            self.assertIn("imported; stopped.nxs: 3 of 5 points have a place on the axis.", said)

    def test_one_message_for_all_that_failed(self) -> None:
        for number in range(9):
            [path] = write_scan(self.root / "b", f"05{number:02d}", 1, minutes=5 + number)
            path.write_bytes(path.read_bytes()[:150])
        write_dat(self.root / "broken.dat")
        (self.root / "broken.dat").write_bytes(b"UKSOFT2001 and no more")
        self.open()
        self.choose("0390", "broken.dat", *(f"05{number:02d}" for number in range(9)))
        self.scans.btn_import.click()
        self.assertEqual(self.items(), ["w0390"])
        [said] = self.boxes
        self.assertIn("10 were not imported.", said)
        self.assertIn("w0500: ", said)
        self.assertIn("… and 4 more", said)
        self.assertIn("10 were not imported.", self.said())
        self.boxes.clear()
        self.choose("broken.dat")
        self.scans.btn_import.click()
        [said] = self.boxes
        self.assertTrue(said.startswith("broken.dat was not imported.\nbroken.dat: "), said)
        (self.root / "broken.dat").unlink()
        self.boxes.clear()
        self.scans.btn_import.click()
        self.assertEqual(self.boxes, ["broken.dat was not imported.\nThe file is not there now."])

    def test_the_window_asks_the_drive_nothing(self) -> None:
        """Which files must be downloaded is asked in a thread, once for each."""
        write_dat(self.root / "overview.dat")
        self.open()
        self.scans.preview.set_reading(False)
        self.choose("0390", "overview.dat")
        asked: list[tuple[str, str]] = []

        def asks(path) -> bool:
            asked.append((os.path.basename(path), threading.current_thread().name))
            return False

        with patch("pyathina.cloud_files.is_online_only", asks), patch("pyathina.app_loading.is_online_only", asks):
            self.scans.btn_import.click()
        self.assertEqual(self.items(), ["w0390", "overview"])
        mine = [one for one in asked if one[1] == "pyathina-work"]
        self.assertEqual(sorted(name for name, _thread in mine), sorted([path.name for path in self.files] + ["overview.dat"]))
        self.assertNotIn("MainThread", {thread for _name, thread in asked})

    def test_a_single_image_is_read_behind_cancel(self) -> None:
        write_dat(self.root / "overview.dat")
        self.open()
        free, real, threads = threading.Event(), pyathina_io.load_stack_auto, []
        self.addCleanup(free.set)

        def hangs(path, **options):
            threads.append(threading.current_thread().name)
            free.wait(20)
            return real(path, **options)

        def cancel() -> None:
            for dialog in QApplication.topLevelWidgets():
                if isinstance(dialog, WorkProgressDialog) and dialog.isVisible():
                    dialog.findChild(QPushButton).click()

        timer = QTimer()
        timer.setInterval(20)
        timer.timeout.connect(cancel)
        timer.start()
        self.choose("overview.dat")
        with patch("pyathina.app_loading.load_stack_auto", hangs):
            self.scans.btn_import.click()
        timer.stop()
        self.assertEqual((threads, self.items(), self.boxes), (["pyathina-work"], [], []))
        self.assertIn("Cancelled: nothing was imported.", self.said())
        free.set()
        self.until(lambda: not any(thread.name == "pyathina-work" for thread in threading.enumerate()))

    def test_a_file_that_goes_during_the_download(self) -> None:
        self.open()
        drive = CloudDrive(self, *self.files)
        drive.hold()
        self.choose("0390")
        self.scans.btn_import.click()
        self.files[5].rename(self.root / "moved.dat")
        self.files[8].write_text("a table of the energies")  # and one shows what it is
        drive.let_go()
        self.until(lambda: self.items() == ["w0390"])
        self.until(lambda: "imported" in self.said())
        self.assertEqual(self.window.experiment.items()[0].stack.data[:, 0, 0].tolist(), [0, 1, 2, 3, 4, 6, 7, 9, 10, 11])
        self.assertIn(f"left out: {self.files[5].name}, {self.files[8].name}.", self.said())

    def test_several_rows_are_a_dataset_each(self) -> None:
        for number in range(1, 5):
            write_scan(self.root / f"b {number}", f"039{number}", number + 1, minutes=number)
        write_dat(self.root / "overview.dat")
        self.open()
        self.type("overview.dat", "the flakes")
        self.choose("overview.dat")
        self.assertEqual(self.scans.btn_import.text(), "Import Image")
        self.choose(*self.names())
        self.assertEqual(self.scans.btn_import.text(), "Import 6 Datasets")
        self.scans.btn_import.click()
        self.assertEqual(self.items(), ["w0390", "w0391", "w0392", "w0393", "w0394", "overview"])
        self.assertEqual([item.stack.n_images for item in self.window.experiment.items()], [12, 2, 3, 4, 5, 1])
        self.assertEqual(self.window.experiment.items()[-1].metadata[USER_NOTE_METADATA_KEY]["text"], "the flakes")
        self.assertTrue(self.said().startswith("6 datasets imported."), self.said())
        self.assertEqual(len(self.window.workspace.selected_item_ids()), 6)

    def test_a_double_click_imports(self) -> None:
        self.open()
        index = self.model.index(0, PATH)
        place = self.list.visualRect(index).center()
        QTest.mouseClick(self.list.viewport(), Qt.MouseButton.LeftButton, pos=place)
        QTest.mouseDClick(self.list.viewport(), Qt.MouseButton.LeftButton, pos=place)
        self.assertEqual((self.items(), self.list.is_typing()), (["w0390"], False))

    def test_a_double_click_with_a_key_held_imports_the_row_or_nothing(self) -> None:
        """Cmd or Ctrl: the first click takes a selected row out of the
        selection, and the others were imported, not the one double-clicked."""
        write_scan(self.root / "b", "0391", 3, minutes=5)
        self.open()
        view, held = self.list.viewport(), Qt.KeyboardModifier.ControlModifier
        place = self.list.visualRect(self.model.index(self.row("0391"), PATH)).center()
        got: list[list[str]] = []
        with patch.object(self.scans.context, "import_scans", lambda chosen: got.append([scan.scan_id for scan, _note in chosen])):
            for before, imported in ((("0390", "0391"), []), (("0390",), [["0390", "0391"]])):
                with self.subTest(selected=before):
                    del got[:]
                    self.choose(*before)
                    QTest.mouseClick(view, Qt.MouseButton.LeftButton, held, place)  # the first click of the two
                    QTest.mouseDClick(view, Qt.MouseButton.LeftButton, held, place)
                    self.assertEqual(got, imported)

    def test_a_file_that_cannot_be_read(self) -> None:
        write_scan(self.root / "b", "0391", 3, minutes=5)
        self.files[4].write_bytes(b"UKSOFT2001 and no more")
        self.open()
        self.choose("0390", "0391")
        self.scans.btn_import.click()
        self.assertEqual(self.items(), ["w0391"])  # the other one all the same
        [said] = self.boxes
        self.assertIn(f"w0390 was not imported.\n{self.files[4].name}", said)
        self.assertIn("w0390 was not imported.", self.said())
        drive = Drive(self, self.root)
        drive.error = FileNotFoundError(errno.ENOENT, "No such file")
        self.boxes.clear()
        self.choose("0391")
        self.scans.btn_import.click()
        self.assertEqual(self.boxes, ["w0391 was not imported.\nThe folder is not there now."])

    def test_cancel_does_not_wait_for_a_drive_that_hangs(self) -> None:
        write_scan(self.root / "b", "0391", 3, minutes=5)
        self.open()
        free, real, seen = threading.Event(), pyathina_io.load_stack_auto, []
        self.addCleanup(free.set)

        def hangs(path, **options):
            if "0391" in str(path):
                free.wait(20)
            return real(path, **options)

        def cancel() -> None:
            for dialog in QApplication.topLevelWidgets():
                if isinstance(dialog, WorkProgressDialog) and dialog.isVisible() and not seen:
                    seen.append((dialog.labelText(), self.scans.preview._reads))
                    dialog.findChild(QPushButton).click()

        timer = QTimer()
        timer.setInterval(20)
        timer.timeout.connect(cancel)
        timer.start()
        self.choose("0390", "0391")
        with patch.object(pyathina_io, "load_stack_auto", hangs):
            self.scans.btn_import.click()
        timer.stop()
        self.assertEqual(seen, [("Reading w0391 (2 of 2)…", False)])  # and the preview leaves it the drive
        self.assertEqual((self.items(), self.boxes), (["w0390"], []))
        self.assertIn("The rest was cancelled.", self.said())
        self.assertEqual((self.window._chunk_runs, self.scans.preview._reads), (0, True))
        free.set()
        self.until(lambda: not any(thread.name == "pyathina-work" for thread in threading.enumerate()))
        self.assertEqual(self.items(), ["w0390"])

    def test_what_is_in_the_cloud_is_downloaded_first(self) -> None:
        write_dat(self.root / "overview.dat")
        self.open()
        self.type("0390", "good")
        self.type("overview.dat", "the flakes")
        drive = CloudDrive(self, *self.files, self.root / "overview.dat")
        drive.hold()
        self.choose("0390", "overview.dat")
        self.scans.btn_import.click()
        self.assertEqual(self.items(), [])
        self.assertIn("w0390 comes when it has been downloaded (12 files).", self.said())
        self.assertNotIn("imported:", self.said())
        self.assertIsNone(QApplication.activeModalWidget())  # athina is free meanwhile
        QTest.qWait(50)  # (the window with Cancel is gone by then)
        drive.let_go()
        self.until(lambda: len(self.items()) == 2)
        self.until(lambda: "w0390 imported: 12 images." in self.said() or "overview imported." in self.said())
        [last] = self.window.workspace.selected_item_ids()
        self.assertEqual(last, self.window.experiment.items()[-1].item_id)
        notes = {item.name: item.metadata[USER_NOTE_METADATA_KEY]["text"] for item in self.window.experiment.items()}
        self.assertEqual(notes, {"w0390": "good", "overview": "the flakes"})
        self.assertEqual((drive.read_early, sorted(map(len, drive.downloads)), self.boxes), ([], [1, 12], []))
        stack = next(item for item in self.window.experiment.items() if item.name == "w0390").stack
        np.testing.assert_array_equal(stack.data[:, 0, 0], np.arange(12))
        self.assertIn("load_id", stack.data_array.attrs)

    def test_only_reading_in_the_folder(self) -> None:
        def state() -> dict:
            return {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in self.root.rglob("*") if path.is_file()}

        write_dat(self.root / "overview.dat")
        before = state()
        self.open()
        self.choose(*self.names())
        self.scans.btn_import.click()
        self.look(True)
        self.assertEqual(state(), before)


class MacroTests(ScanCase):
    def setUp(self) -> None:
        super().setUp()
        write_scan(self.root / "a", "0390", 4)
        write_scan(self.root / "b", "0391", 3, minutes=5)
        self.window.macro_file.path = self.root.parent / "macros.py"
        self.window.macro_file._seen = None

    def entries(self, *names: str) -> list[str]:
        self.choose(*names)
        self.menu = self.scans._macros_menu()
        self.addCleanup(self.menu.deleteLater)
        return [action.text() for action in self.menu.actions()]

    def test_the_macros_that_take_files(self) -> None:
        self.window.macro_file.write(
            "open(__file__ + '.ran', 'w')\n"  # nothing of it runs for the menu
            "def average(files, n=1):\n    'Their average.'\n    return Average(Load(files))\n"
            "def each(file): return Load(file)\n"
            "def pair(plus_files, minus_files): return 1\n"
            "def of_a_dataset(stack): return stack\n"
        )
        self.open()
        self.assertEqual(self.entries("0390"), ["average…", "each…", "pair…"])
        self.assertEqual(self.menu.actions()[0].toolTip(), "Their average.")
        self.assertFalse((self.root.parent / "macros.py.ran").exists())
        with patch.object(self.window, "run_macro") as run:
            for action in self.menu.actions():
                action.trigger()
            paths = [Path(path) for path in self.model.rows[self.row("0390")].paths]
            self.assertEqual(
                [(call.args[0], call.kwargs["given"]) for call in run.call_args_list],
                [("average", {"files": paths}), ("each", {"file": paths}), ("pair", {"plus_files": paths})],
            )
            run.reset_mock()
            # Two scans: one list each, or a run for each file; never as one.
            self.assertEqual(self.entries("0390", "0391"), ["each…", "pair…"])
            for action in self.menu.actions():
                action.trigger()
            others = [Path(path) for path in self.model.rows[self.row("0391")].paths]
            self.assertEqual(
                [(call.args[0], call.kwargs["given"]) for call in run.call_args_list],
                [("each", {"file": paths + others}), ("pair", {"plus_files": paths, "minus_files": others})],
            )

    def test_a_macro_runs_with_them(self) -> None:
        self.window.macro_file.write("def average(files):\n    return Average(Load(files))\n")
        self.open()
        self.assertEqual(self.entries("0390"), ["average…"])

        def fill(dialog) -> bool:
            self.assertEqual(dialog.missing(), "")
            return True

        with patch("pyathina.app_macros.run_dialog", fill):
            self.menu.actions()[0].trigger()
        [item] = self.window.experiment.items()
        np.testing.assert_allclose(item.stack.data, 1.5)
        self.until(lambda: self.texts(STATE)["0390"] == "finished, imported")

    def test_the_scan_goes_where_a_list_is_wanted(self) -> None:
        self.window.macro_file.write(
            "def flat_fielded(flat_file, files): return 1\ndef normalised(files, flat_file): return 1\n"
            "def two(flat_file, plus_files, minus_files): return 1\n"
        )
        self.open()
        self.assertEqual(self.entries("0390"), ["flat_fielded…", "normalised…", "two…"])
        with patch.object(self.window, "run_macro") as run:
            for action in self.menu.actions():
                action.trigger()
            self.assertEqual([list(call.kwargs["given"]) for call in run.call_args_list], [["files"], ["files"], ["plus_files"]])
        self.assertEqual(self.entries("0390", "0391"), ["two…"])

    def test_the_dark_image_and_the_flat_field_of_from_history_stay_free(self) -> None:
        # In the order of their age the scans came into the places of others:
        # the XMCD had the other sign and half its size.
        def text(name: str, steps: str, doc="The steps of iXMCD, from its history.") -> str:
            return f"def {name}(plus_files, dark_files, minus_files, flat_files):\n    '{doc}'\n{steps}"

        steps = (
            "    w1 = Load(plus_files)\n    dark = Average(Load(dark_files))\n    w1 = w1 - dark\n"
            "    flat = Average(Load(flat_files)) - dark\n    w1 = Drift(Normalise(w1, flat), region='all')\n"
            "    w2 = Load(minus_files) - dark\n    w2 = Normalise(w2, flat)\n    return XMCD(Average(w1), Average(w2))\n"
        )
        self.window.macro_file.write(
            text("written", steps) + text("own", steps, doc="My own.")
            + "def ratio(a_files, b_files):\n    'The steps of r, from its history.'\n"
            "    a = Load(a_files)\n    b = Load(b_files)\n    return (a - b) / (a + b)\n"
        )
        self.open()
        self.assertEqual(self.entries("0390", "0391"), ["written…", "own…", "ratio…"])
        with patch.object(self.window, "run_macro") as run:
            for action in self.menu.actions():
                action.trigger()
        self.assertEqual(
            [list(call.kwargs["given"]) for call in run.call_args_list],
            [["plus_files", "minus_files"], ["plus_files", "dark_files"], ["a_files", "b_files"]],
        )
        written, *_others = self.window.macro_file.macros()
        self.assertEqual(app_scans._shared_out(written, 4), [])  # and four scans are too many for it

    def test_a_macro_gets_the_files_that_are_there_now(self) -> None:
        """As an import would take them, and with the same remarks."""
        self.window.macro_file.write("def average(files):\n    return Average(Load(files))\n")
        self.open()
        self.entries("0390")
        files = write_scan(self.root / "a", "0390", 8)
        files[-1].write_bytes(files[-1].read_bytes()[:450])
        with patch.object(self.window, "run_macro") as run:
            self.menu.actions()[0].trigger()
        [call] = run.call_args_list
        self.assertEqual(call.kwargs["given"], {"files": files[:-1]})
        self.assertIn("Scan 0390 is still running: these are its images so far.", self.said())
        self.assertIn(f"Not whole yet, so left out: {files[-1].name}.", self.said())
        files[-1].write_bytes(bytes(100))
        with patch.object(self.window, "run_macro"):
            self.menu.actions()[0].trigger()
        self.assertIn(f"No image, or damaged, so left out: {files[-1].name}.", self.said())
        for path in files:
            path.unlink()
        with patch.object(self.window, "run_macro") as run, patch.object(QMessageBox, "critical") as box:
            self.menu.actions()[0].trigger()
        run.assert_not_called()
        self.assertEqual(box.call_args.args[2], "average did not run.\nw0390: Its files are no longer there.")

    def test_without_any_the_way_to_them(self) -> None:
        self.window.macro_file.write("def of_a_dataset(stack): return stack\n")
        self.open()
        self.assertEqual(self.entries("0390"), ["My Macros…"])
        with patch.object(self.window, "show_macros_window") as shown:
            self.scans.context.show_macros = shown
            self.menu.actions()[0].trigger()
        shown.assert_called_once_with()
        self.list.clearSelection()
        self.assertFalse(self.scans.btn_macro.isEnabled())


class ThreadTests(ScanCase):
    def test_work_for_one_thing_at_a_time(self) -> None:
        free, at_once, done = threading.Event(), [0, 0], []

        def work(item) -> str:
            at_once[0] += item == "a"
            at_once[1] = max(at_once)
            free.wait(20)
            at_once[0] -= item == "a"
            if item == "bad":
                raise RuntimeError("no")
            return f"{item}!"

        one = OneAtATime("test", work, lambda item, result: done.append((item, result)), self.window)
        for item in ("a", "a", "b", "a", "bad"):
            one.ask(item)
        self.assertEqual(sorted(one.running), ["a", "b", "bad"])  # b does not wait for a
        with self.assertLogs("pyathina.scan_window", "ERROR"):
            free.set()
            self.until(lambda: not one.running)
        self.assertEqual(sorted(done), [("a", "a!"), ("a", "a!"), ("b", "b!"), ("bad", None)])
        self.assertEqual(at_once[1], 1)

    def test_a_thread_that_ends_after_the_window(self) -> None:
        drive = Drive(self, self.root)
        write_scan(self.root / "a", "0390", 2)
        scans = self.open()
        drive.hang()
        scans.btn_refresh.click()
        self.until(lambda: drive.hanging == 1)
        threads = scans.threads()
        self.window.scan_window = self.scans = None
        dispose(scans)
        drive.answer()
        for thread in threads:
            thread.join(10)
        QTest.qWait(20)
        self.assertFalse(any(thread.is_alive() for thread in threads))

    def test_events_of_the_window_state_come_early(self) -> None:
        """Qt sends some before the window is made."""
        scans = self.open()
        scans.changeEvent(QEvent(QEvent.Type.PaletteChange))
        self.assertIsInstance(self.model.rows, list)
        self.assertTrue(all(isinstance(scan, Scan) for scan in self.model.rows))


if __name__ == "__main__":
    unittest.main()
