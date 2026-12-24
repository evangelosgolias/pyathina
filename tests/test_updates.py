"""Updates: the newest release in PyPI's answer, the check (from a local
web server, never PyPI), the update window in each state, the install in
the standalone app (run by a stand-in for its launcher that prints what
pip prints) and Restart now. Nothing here reaches the internet."""

from __future__ import annotations

import http.server
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import updates
from pyathina.app_window_menus import WHATS_NEW_URL
from pyathina.preferences import PREFERENCES_KEY, Preferences
from pyathina.settings import app_settings
from tests.main_window_case import MainWindowTestCase

STANDALONE = (
    updates.STANDALONE_ENV, updates.EXECUTABLE_ENV, updates.UPDATES_DIR_ENV,
    updates.BUNDLE_ENV, updates.RUNNING_UPDATE_ENV, updates.UPDATE_FAILED_ENV,
    updates.NO_CHECK_ENV,
)


def release(*, yanked: bool = False, requires: str | None = ">=3.10") -> list[dict]:
    return [{"filename": "x.whl", "yanked": yanked, "requires_python": requires}]


class NewestReleaseTests(unittest.TestCase):
    def test_the_newest_release_this_python_can_run(self) -> None:
        payload = {
            "info": {"version": "2.0.0rc1"},
            "releases": {
                "1.9.1": release(),
                "1.10.0": release(),
                "1.8.2": release(),
                "1.11.0": release(yanked=True),
                "2.0.0rc1": release(),
                "1.10.1": release(requires=">=3.99"),
                "1.10.0.post1": release(),
                "0.0.1": [],
                "not a version": release(),
            },
        }
        self.assertEqual(updates.newest_release(payload, "3.13.0"), "1.10.0.post1")
        self.assertEqual(updates.newest_release(payload, "3.99.0"), "1.10.1")
        # Only the latest, when the list of releases is left out.
        self.assertEqual(
            updates.newest_release({"info": {"version": "1.12.0", "requires_python": ">=3.10"}}, "3.13.0"),
            "1.12.0",
        )
        self.assertIsNone(updates.newest_release({"info": {"version": "1.12.0b1"}}, "3.13.0"))
        self.assertIsNone(updates.newest_release({}, "3.13.0"))
        self.assertIsNone(updates.newest_release([], "3.13.0"))

    def test_experimental_releases_are_the_pre_releases(self) -> None:
        names = ("1.67.0", "1.67.1", "1.68.0b1", "1.68.0b2", "1.68.0b10", "1.69.0.dev3", "1.70.0b1.dev1")
        payload = {"releases": {name: release() for name in names}}
        newest = lambda **which: updates.newest_release(payload, "3.13.0", **which)
        self.assertEqual((newest(), newest(experimental=True)), ("1.67.1", "1.68.0b10"))
        payload["releases"]["1.68.0b10"] = release(yanked=True)
        self.assertEqual(newest(experimental=True), "1.68.0b2")
        payload["releases"]["1.68.0"] = release()  # it has proved itself
        self.assertEqual((newest(), newest(experimental=True)), ("1.68.0", "1.68.0"))
        self.assertTrue(updates.is_newer("1.68.0", "1.68.0b10"))
        self.assertEqual(updates.pip_command("1.68.0"), "pip install --upgrade pyathina")
        self.assertEqual(updates.pip_command("1.68.0b2"), "pip install pyathina==1.68.0b2")

    def test_newer(self) -> None:
        self.assertTrue(updates.is_newer("1.10.0", "1.9.1"))
        self.assertTrue(updates.is_newer("1.10.0.post1", "1.10.0"))
        self.assertFalse(updates.is_newer("1.10.0", "1.10.0"))
        self.assertFalse(updates.is_newer("1.9.9", "1.10.0"))
        self.assertFalse(updates.is_newer("x", "1.10.0"))

    def test_later_is_remembered_for_a_day(self) -> None:
        settings = app_settings()
        self.addCleanup(settings.remove, updates.LATER_KEY)
        updates.remember_later(settings, "1.11.0", now=1000.0)
        self.assertTrue(updates.later_recently(settings, "1.11.0", now=1000.0 + 3600))
        self.assertFalse(updates.later_recently(settings, "1.12.0", now=1000.0 + 3600))
        self.assertFalse(updates.later_recently(settings, "1.11.0", now=1000.0 + 25 * 3600))
        settings.setValue(updates.LATER_KEY, "not json")
        self.assertFalse(updates.later_recently(settings, "1.11.0"))


class _PyPI(http.server.BaseHTTPRequestHandler):
    answer: tuple[int, bytes] = (200, b"{}")
    asked: list[dict] = []

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        _PyPI.asked.append({"path": self.path, "agent": self.headers.get("User-Agent", "")})
        code, body = _PyPI.answer
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


class UpdateCheckTests(unittest.TestCase):
    """The check itself, asking a local web server in PyPI's place."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PyPI)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/pypi/pyathina/json"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def check(self):
        got = []
        with patch.object(updates, "PYPI_URL", self.url):
            check = updates.UpdateCheck()
            check.finished.connect(lambda version, error: got.append((version, error)))
            check.start()
            end = time.monotonic() + 10.0
            while not got and time.monotonic() < end:
                QTest.qWait(10)
        check.deleteLater()
        self.assertTrue(got, "no answer")
        return got[0]

    def test_the_newest_release(self) -> None:
        payload = {"info": {"version": "1.11.0"}, "releases": {"1.10.0": release(), "1.11.0": release()}}
        _PyPI.answer = (200, json.dumps(payload).encode())
        _PyPI.asked.clear()
        self.assertEqual(self.check(), ("1.11.0", ""))
        # Only the package is asked for, and athina says who asks.
        self.assertEqual(_PyPI.asked[-1]["path"], "/pypi/pyathina/json")
        self.assertTrue(_PyPI.asked[-1]["agent"].startswith(f"athina/{updates.current_version()}"))

    def test_no_answer_is_said(self) -> None:
        _PyPI.answer = (404, b"{}")
        version, error = self.check()
        self.assertIsNone(version)
        self.assertTrue(error.startswith("PyPI did not answer:"), error)
        _PyPI.answer = (200, b"<html>")
        self.assertEqual(self.check(), (None, "PyPI's answer could not be read."))


class _FakeCheck(QObject):
    """UpdateCheck answering at once with ``answer``."""

    finished = pyqtSignal(object, str)
    answer: tuple[object, str] = ("1.11.0", "")
    started = 0
    experimental = False

    def __init__(self, parent=None, *, experimental: bool = False) -> None:
        super().__init__(parent)
        _FakeCheck.experimental = experimental

    def start(self) -> None:
        _FakeCheck.started += 1
        self.finished.emit(*_FakeCheck.answer)


class UpdateWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = (updates.LATER_KEY, PREFERENCES_KEY)

    def setUp(self) -> None:
        super().setUp()
        saved = {key: os.environ.get(key) for key in STANDALONE}
        for key in STANDALONE:
            os.environ.pop(key, None)

        def restore() -> None:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        self.addCleanup(restore)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        checking = patch.object(updates, "UpdateCheck", _FakeCheck)
        checking.start()
        self.addCleanup(checking.stop)
        _FakeCheck.answer = ("1.11.0", "")
        _FakeCheck.started = 0
        current = patch.object(updates, "current_version", return_value="1.10.0")
        current.start()
        self.addCleanup(current.stop)

    def standalone(self, script: str | None = None) -> Path:
        """Run as the standalone app; its launcher is ``script`` (Python run
        with the arguments it gets), or one that does nothing."""
        launcher = self.folder / ("athina.cmd" if os.name == "nt" else "athina")
        code = self.folder / "launcher.py"
        code.write_text(script or "import sys\n", encoding="utf-8")
        if os.name == "nt":
            launcher.write_text(f'@"{sys.executable}" "{code}" %*\n', encoding="utf-8")
        else:
            launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{code}" "$@"\n', encoding="utf-8")
        launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
        os.environ[updates.STANDALONE_ENV] = "1.10.0"
        os.environ[updates.EXECUTABLE_ENV] = str(launcher)
        os.environ[updates.UPDATES_DIR_ENV] = str(self.folder / "updates")
        (self.folder / "updates").mkdir(exist_ok=True)
        return launcher

    def wait_for(self, state: str) -> None:
        window = self.window.update_window
        self.assertTrue(
            self._wait_until(lambda: window is not None and window.state == state, 15.0),
            f"{window.state if window else None} != {state}",
        )

    def test_help_menu_check_says_what_pypi_answers(self) -> None:
        self.window.run_command("check_updates")
        window = self.window.update_window
        self.assertTrue(window.isVisible())
        # Not the standalone app: the newer release, and how to install it.
        self.assertEqual(window.state, "offer")
        self.assertEqual(window.lbl_title.text(), "athina 1.11.0 is out")
        self.assertIn("pip install --upgrade pyathina", window.lbl_text.text())
        self.assertIsNone(window.button("Update"))
        opened = []
        with patch(
            "pyathina.app_window_menus.QDesktopServices.openUrl",
            side_effect=lambda url: opened.append(url.toString()) or True,
        ):
            window.button("What's new").click()
        self.assertEqual(opened, [WHATS_NEW_URL])
        window.button("Close").click()
        self.assertFalse(window.isVisible())
        _FakeCheck.answer = ("1.10.0", "")
        self.window.check_for_updates()
        self.assertEqual(window.state, "up to date")
        self.assertEqual(window.lbl_text.text(), "1.10.0 is the newest version.")
        _FakeCheck.answer = (None, "PyPI did not answer: Host pypi.org not found.")
        self.window.check_for_updates()
        self.assertEqual(window.state, "check failed")
        _FakeCheck.answer = ("1.11.0", "")
        window.button("Try again").click()
        self.assertEqual(window.state, "offer")

    def test_the_check_at_start(self) -> None:
        self.standalone()
        self.window.check_for_updates_at_start()
        window = self.window.update_window
        self.assertEqual(window.state, "offer")
        self.assertIsNotNone(window.button("Update"))
        self.assertIn("kept in athina's own folder", window.lbl_text.text())
        self.assertTrue(window.chk_at_start.isChecked())
        # Later: not offered again at start for a day; Help still offers it.
        window.button("Later").click()
        self.assertFalse(window.isVisible())
        self.window.check_for_updates_at_start()
        self.assertFalse(window.isVisible())
        self.window.check_for_updates()
        self.assertTrue(window.isVisible())
        self.assertEqual(window.state, "offer")
        # Turned off in the window: saved in Preferences, no check at start.
        window.chk_at_start.setChecked(False)
        self.assertFalse(Preferences.load().check_updates)
        window.close()
        app_settings().remove(updates.LATER_KEY)
        started = _FakeCheck.started
        self.window.check_for_updates_at_start()
        self.assertEqual(_FakeCheck.started, started)
        self.assertFalse(window.isVisible())
        # Up to date or no answer: nothing shows at start.
        window.chk_at_start.setChecked(True)
        for answer in (("1.10.0", ""), (None, "PyPI did not answer.")):
            _FakeCheck.answer = answer
            self.window.check_for_updates_at_start()
            self.assertFalse(window.isVisible())
        os.environ[updates.NO_CHECK_ENV] = "1"
        _FakeCheck.answer = ("1.11.0", "")
        self.window.check_for_updates_at_start()
        self.assertFalse(window.isVisible())

    def test_preferences_switch(self) -> None:
        self.assertTrue(Preferences().check_updates)
        from pyathina.preferences import PreferencesDialog

        dialog = PreferencesDialog(Preferences(check_updates=False))
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.check_updates.isChecked())
        self.assertEqual(dialog.check_updates.text(), "Check for updates when athina starts")
        dialog.check_updates.setChecked(True)
        self.assertTrue(dialog.preferences().check_updates)

    def test_stable_or_experimental(self) -> None:
        from pyathina.preferences import PreferencesDialog

        self.assertEqual(Preferences().update_channel, updates.STABLE)
        self.window.check_for_updates()
        self.assertFalse(_FakeCheck.experimental)
        dialog = PreferencesDialog(Preferences.load())
        self.addCleanup(dialog.deleteLater)
        self.assertTrue(dialog.update_channel.stable.isChecked())
        dialog.update_channel.experimental.click()
        dialog.preferences().save()
        self.assertEqual(Preferences.load().update_channel, updates.EXPERIMENTAL)
        _FakeCheck.answer = ("1.11.0b1", "")
        self.window.check_for_updates()
        self.assertTrue(_FakeCheck.experimental)
        window = self.window.update_window
        self.assertEqual(window.lbl_title.text(), "athina 1.11.0b1 (experimental) is out")
        self.assertIn("pip install pyathina==1.11.0b1 ", window.lbl_text.text())
        # Back to the stable ones, with an experimental athina: nothing older is offered.
        dialog.restore_defaults()
        dialog.preferences().save()
        self.assertEqual(Preferences.load().update_channel, updates.STABLE)
        _FakeCheck.answer = ("1.10.0", "")
        with patch("pyathina.updates.current_version", return_value="1.11.0b1"):
            self.window.check_for_updates()
        self.assertEqual(window.state, "up to date")
        self.assertEqual(window.lbl_text.text(), "1.11.0b1 is experimental. No stable version is newer yet.")
        # Settings edited by hand.
        app_settings().setValue(PREFERENCES_KEY, json.dumps({"update_channel": "nightly"}))
        self.assertEqual(Preferences.load().update_channel, updates.STABLE)

    def test_an_update_that_did_not_start_is_said(self) -> None:
        os.environ[updates.UPDATE_FAILED_ENV] = "ImportError: no module named scipy._lib"
        os.environ[updates.NO_CHECK_ENV] = "1"
        with patch.object(QMessageBox, "warning") as warning:
            self.window.check_for_updates_at_start()
        text = warning.call_args.args[2]
        self.assertIn("did not start, so athina 1.10.0 started instead", text)
        self.assertIn("ImportError: no module named scipy._lib", text)
        # Said once: not passed on to an athina that Restart now starts.
        self.assertNotIn(updates.UPDATE_FAILED_ENV, os.environ)

    def test_install_in_the_background_then_restart(self) -> None:
        self.standalone(
            "import sys, time\n"
            "assert sys.argv[1:] == ['--athina-update', '1.11.0'], sys.argv\n"
            "for line in ('Collecting pyathina==1.11.0',\n"
            "             'Downloading pyathina-1.11.0-py3-none-any.whl (2.4 MB)',\n"
            "             'Progress 0 of 2400000', 'Progress 960000 of 2400000'):\n"
            "    print(line, flush=True)\n"
            "time.sleep(0.4)\n"
            "print('Progress 2400000 of 2400000', flush=True)\n"
            "print('Installing collected packages: pyathina', flush=True)\n"
            "print('Successfully installed pyathina-1.11.0', flush=True)\n"
        )
        self.window.check_for_updates()
        window = self.window.update_window
        window.button("Update").click()
        self.assertEqual(window.state, "installing")
        self.assertEqual(window.lbl_title.text(), "Updating athina to 1.11.0")
        # Downloading: the file and how far.
        self.assertTrue(self._wait_until(lambda: window.progress.value() == 400, 10.0))
        self.assertEqual(window.lbl_doing.text(), "Downloading pyathina-1.11.0-py3-none-any.whl (2.4 MB)")
        self.assertIn("Updating athina to 1.11.0", self.task_title())
        # Help > Check for Updates… while it installs shows how far.
        self.window.check_for_updates()
        self.assertEqual(window.state, "installing")
        self.wait_for("installed")
        self.assertEqual(window.lbl_title.text(), "athina 1.11.0 is installed")
        self.assertIn("Later keeps 1.10.0 until the next start", window.lbl_text.text())
        self.assertIn("finished", self.task_title())
        # Installed, not started yet: the check says so instead of offering it.
        (self.folder / "updates" / updates.CURRENT_FILE).write_text(
            json.dumps({"version": "1.11.0"}), encoding="utf-8"
        )
        window.close()
        self.window.check_for_updates()
        self.assertEqual(window.state, "installed")
        # Restart now: athina closes (the save prompt answered), then starts
        # again once it has quit.
        self.window._suppress_close_save_prompt = True
        with patch("pyathina.app_updates.QTimer.singleShot") as later:
            window.button("Restart now").click()
        self.assertFalse(self.window.isVisible())
        self.assertEqual(later.call_args.args[1], QApplication.instance().quit)
        started = []
        with patch(
            "pyathina.app_updates.QProcess.startDetached",
            side_effect=lambda *args: started.append(args) or (True, 1),
        ):
            self.window._start_again_after_quit()
        QApplication.instance().aboutToQuit.disconnect(self.window._start_again_after_quit)
        self.assertEqual(started, [(os.environ[updates.EXECUTABLE_ENV], [])])

    def test_a_failed_or_stopped_install(self) -> None:
        self.standalone(
            "import sys\n"
            "print('Collecting pyathina==1.11.0', flush=True)\n"
            "print('ERROR: No matching distribution found for pyathina==1.11.0', flush=True)\n"
            "sys.exit(1)\n"
        )
        self.window.check_for_updates()
        window = self.window.update_window
        window.button("Update").click()
        self.wait_for("failed")
        self.assertEqual(window.lbl_title.text(), "athina 1.11.0 was not installed")
        self.assertIn("No matching distribution found", window.findChild(type(window.lbl_text), "updateDetails").text())
        self.assertIn("failed", self.task_title())
        # Stopped: back to the offer, nothing changed.
        self.standalone("import time\nprint('Collecting pyathina==1.11.0', flush=True)\ntime.sleep(30)\n")
        window.button("Try again").click()
        self.assertEqual(window.state, "installing")
        QTest.qWait(300)
        window.button("Stop").click()
        self.wait_for("offer")
        self.assertIn("stopped", self.task_title())
        self.assertIsNone(self.window._update_install)

    def test_the_launcher_lines(self) -> None:
        """What the app's launcher says while it installs (after pip)."""
        install = updates.UpdateInstall("1.11.0")
        said = []
        install.progress.connect(lambda doing, done, total: said.append((doing, done, total)))
        for line in (
            "2026-12-05 08:21:58.196 athina[71539:18003623] No Python NSLog handler found.",
            "Successfully installed pyathina-1.11.0",
            "athina: Checking that athina 1.11.0 starts…",
            "athina: error: athina 1.11.0 does not start: ImportError: no scipy",
        ):
            install._line(line)
        self.assertEqual(said, [("Checking that athina 1.11.0 starts…", 0, 0)])
        self.assertEqual(
            install.output_tail(2).splitlines(),
            ["Checking that athina 1.11.0 starts…",
             "error: athina 1.11.0 does not start: ImportError: no scipy"],
        )
        install.deleteLater()

    def test_restart_needs_the_app(self) -> None:
        with patch.object(QMessageBox, "information") as information:
            self.window.restart_athina()
        self.assertIn("Quit athina and start it again", information.call_args.args[2])
        self.assertFalse(self.window._restart_after_close)

    def task_title(self) -> str:
        title, _bar = self.window.task_center._rows["athina_update"]
        return title.text()


class MacAppCase(unittest.TestCase):
    """athina in the Mac app, with a stand-in for /usr/bin/open."""

    def setUp(self) -> None:
        saved = {key: os.environ.get(key) for key in STANDALONE}
        for key in STANDALONE:
            os.environ.pop(key, None)

        def restore() -> None:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        self.addCleanup(restore)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.bundle = self.folder / "athina.app"
        self.bundle.mkdir()
        os.environ[updates.BUNDLE_ENV] = str(self.bundle)
        # A stand-in for /usr/bin/open that writes down what it opens.
        self.opened = self.folder / "opened"
        self.fake_open = self.folder / "open"
        self.fake_open.write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.opened}"\n', encoding="utf-8"
        )
        self.fake_open.chmod(self.fake_open.stat().st_mode | stat.S_IXUSR)

    def athina_that_quits(self, seconds: float) -> subprocess.Popen:
        """A stand-in for an athina that is quitting: it runs for a while."""
        process = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def restart(self, pid: int, others=()) -> subprocess.Popen:
        with patch.object(updates, "OPEN_COMMAND", str(self.fake_open)):
            program, arguments = updates.restart_command(pid, others)
        helper = subprocess.Popen([program, *arguments])
        self.addCleanup(helper.kill)
        return helper


@unittest.skipIf(os.name == "nt", "the Mac app's helper is a /bin/sh script")
class RestartOnMacTests(MacAppCase):
    """Restart now in the Mac app: the app is opened again (a plain open,
    never ``open -n``) only once the athina that quit has gone, so that it
    starts as the app's one instance, in its own Dock icon."""

    def test_the_app_opens_once_the_athina_that_quit_has_gone(self) -> None:
        old = self.athina_that_quits(1.0)
        helper = self.restart(old.pid)
        time.sleep(0.5)
        self.assertFalse(self.opened.exists(), "opened while the old athina still ran")
        old.wait()
        self.assertEqual(helper.wait(timeout=10), 0)
        self.assertEqual(
            self.opened.read_text(encoding="utf-8").splitlines(), [str(self.bundle)]
        )

    def test_this_athina_by_default(self) -> None:
        program, arguments = updates.restart_command()
        self.assertEqual(program, "/bin/sh")
        self.assertEqual(
            arguments[3:],
            [updates.OPEN_COMMAND, str(self.bundle), str(updates.RESTART_WAIT), str(os.getpid())],
        )

    def test_the_app_opens_once_every_athina_given_has_gone(self) -> None:
        first, second = self.athina_that_quits(0.4), self.athina_that_quits(1.4)
        helper = self.restart(first.pid, [second.pid])
        first.wait()
        time.sleep(0.6)
        self.assertFalse(self.opened.exists(), "opened while an athina still ran")
        second.wait()
        self.assertEqual(helper.wait(timeout=10), 0)
        self.assertEqual(
            self.opened.read_text(encoding="utf-8").splitlines(), [str(self.bundle)]
        )

    def test_an_athina_that_does_not_quit_gets_a_new_instance_beside_it(self) -> None:
        """A plain open would only bring the athina that still runs to the
        front, and athina would not start again."""
        stuck = self.athina_that_quits(30)
        with patch.object(updates, "RESTART_WAIT", 5):
            helper = self.restart(os.getpid() + 10**6, [stuck.pid])
        self.assertEqual(helper.wait(timeout=10), 0)
        self.assertEqual(
            self.opened.read_text(encoding="utf-8").splitlines(), ["-n", str(self.bundle)]
        )


class StartedByAnOlderRestartTests(MacAppCase):
    """athina 1.12.0 and earlier started the Mac app again after an update
    with `open -n` while they were quitting: a second instance of the app,
    with a Dock icon of its own. The first athina that runs from an update
    they installed (no note of a newer athina having started in the app)
    starts the app again as its one instance and quits."""

    def mac_app(self, *, update: str | None = "1.13.0") -> None:
        os.environ[updates.STANDALONE_ENV] = "1.12.0"
        os.environ[updates.EXECUTABLE_ENV] = str(self.bundle / "Contents" / "MacOS" / "athina")
        if update:
            os.environ[updates.RUNNING_UPDATE_ENV] = update

    def settings(self):
        settings = app_settings()
        settings.remove(updates.STARTED_KEY)
        self.addCleanup(settings.remove, updates.STARTED_KEY)
        return settings

    def test_the_first_start_from_an_update_an_older_athina_installed(self) -> None:
        self.mac_app()
        settings = self.settings()
        self.assertTrue(updates.started_by_an_older_restart(settings))
        self.assertEqual(settings.value(updates.STARTED_KEY), updates.current_version())
        # The athina it starts, and every one after it, is noted: no loop.
        self.assertFalse(updates.started_by_an_older_restart(settings))
        self.assertFalse(updates.started_by_an_older_restart(settings))

    def test_athina_as_the_app_came_with_it_is_noted(self) -> None:
        """Not from an update: nothing older restarted it; from now on its
        own Restart now restarts athina, as the one instance."""
        self.mac_app(update=None)
        settings = self.settings()
        self.assertFalse(updates.started_by_an_older_restart(settings))
        self.assertEqual(settings.value(updates.STARTED_KEY), updates.current_version())
        os.environ[updates.RUNNING_UPDATE_ENV] = "1.13.0"
        self.assertFalse(updates.started_by_an_older_restart(settings))

    def test_only_in_the_mac_app(self) -> None:
        settings = self.settings()
        os.environ[updates.RUNNING_UPDATE_ENV] = "1.13.0"
        self.assertFalse(updates.started_by_an_older_restart(settings))  # not standalone
        self.mac_app()
        os.environ.pop(updates.BUNDLE_ENV)  # Windows and Linux: no restart with open -n
        self.assertFalse(updates.started_by_an_older_restart(settings))
        self.assertIsNone(settings.value(updates.STARTED_KEY))

    @unittest.skipIf(os.name == "nt", "asked in the Mac app only")
    def test_the_other_athinas_are_the_processes_of_this_program(self) -> None:
        other = self.athina_that_quits(30)
        deadline = time.monotonic() + 10
        while other.pid not in updates.other_instances() and time.monotonic() < deadline:
            time.sleep(0.05)
        found = updates.other_instances()
        self.assertIn(other.pid, found)
        self.assertNotIn(os.getpid(), found)

    def test_the_app_starts_again_once_every_athina_has_quit(self) -> None:
        self.mac_app()
        started = []
        with patch.object(updates, "other_instances", return_value=[4321]), patch(
            "subprocess.Popen", side_effect=lambda *args, **kwargs: started.append((args, kwargs))
        ):
            self.assertTrue(updates.start_again_alone())
        (command,), options = started[0]
        self.assertEqual(command[0], "/bin/sh")
        self.assertEqual(
            command[4:],
            [updates.OPEN_COMMAND, str(self.bundle), str(updates.RESTART_WAIT), str(os.getpid()), "4321"],
        )
        self.assertTrue(options["start_new_session"])  # it outlives this athina
        os.environ.pop(updates.BUNDLE_ENV)
        self.assertFalse(updates.start_again_alone())

    def test_athina_quits_before_it_opens_a_window(self) -> None:
        import pyathina.main as athina_main

        with patch.object(updates, "started_by_an_older_restart", return_value=True), patch.object(
            updates, "start_again_alone", return_value=True
        ) as again, patch.object(athina_main, "QApplication") as application, patch.object(
            athina_main, "configure_logging"
        ) as logging, patch.object(athina_main, "_install_macos_tsm_stderr_filter") as stderr_filter:
            self.assertIsNone(athina_main.main())
        again.assert_called_once_with()
        application.assert_not_called()
        logging.assert_not_called()
        stderr_filter.assert_not_called()
        # Not started again (it could not be, or no older athina started
        # this one): athina starts as usual.
        with patch.object(updates, "started_by_an_older_restart", side_effect=OSError("no settings")):
            self.assertFalse(athina_main._started_again_alone())
        with patch.object(updates, "started_by_an_older_restart", return_value=True), patch.object(
            updates, "start_again_alone", return_value=False
        ):
            self.assertFalse(athina_main._started_again_alone())


if __name__ == "__main__":
    unittest.main()
