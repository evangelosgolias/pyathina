"""The standalone app's launcher (standalone/src/athina/launcher.py): which
update starts, tidying athina's folder of updates, installing an update
(pip faked) and falling back to the app's own athina when an update does
not start (in a separate Python)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import site
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

LAUNCHER_PATH = (
    Path(__file__).resolve().parents[1] / "standalone" / "src" / "athina" / "launcher.py"
)


def load_launcher():
    spec = importlib.util.spec_from_file_location("athina_launcher_under_test", LAUNCHER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


launcher = load_launcher()
BUNDLE = launcher.Bundle("1.10.0", "fingerprint")


def make_update(updates: Path, name: str, version: str = "1.11.0") -> Path:
    """An installed update's folder, as pip's --user scheme lays it out."""
    site_dir = updates / name / "lib" / "python" / "site-packages"
    (site_dir / "pyathina").mkdir(parents=True)
    (site_dir / "pyathina" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (site_dir / f"pyathina-{version}.dist-info").mkdir()
    return site_dir


def record(name: str, version: str = "1.11.0", **extra) -> dict:
    return {"version": version, "folder": name, "site": "lib/python/site-packages",
            "app": BUNDLE.fingerprint, **extra}


class LauncherTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.updates = Path(self._tmp.name) / "updates"
        self.updates.mkdir()

    def tearDown(self) -> None:
        for handle in launcher._in_use:
            handle.close()
        launcher._in_use.clear()
        self._tmp.cleanup()

    def write_current(self, data: dict) -> None:
        (self.updates / launcher.CURRENT_FILE).write_text(json.dumps(data))

    def names(self) -> set[str]:
        return {path.name for path in self.updates.iterdir()}


class ChooseUpdateTests(LauncherTestCase):
    def test_the_current_update_starts_and_the_rest_is_tidied(self) -> None:
        make_update(self.updates, "1.11.0-a")
        make_update(self.updates, "1.10.5-b", "1.10.5")  # an older update
        (self.updates / "1.12.0-c.partial").mkdir()  # an install that was stopped
        (self.updates / "current.json.tmp").write_text("{}")
        self.write_current(record("1.11.0-a"))

        update = launcher.choose_update(self.updates, BUNDLE)

        self.assertEqual(update.version, "1.11.0")
        self.assertEqual(update.folder, self.updates / "1.11.0-a")
        self.assertEqual(update.site, self.updates / "1.11.0-a/lib/python/site-packages")
        self.assertEqual(self.names(), {"1.11.0-a", launcher.CURRENT_FILE, launcher.LOCK_FILE})
        # Marked as in use for as long as this athina runs.
        self.assertTrue(launcher.in_use(update.folder))

    def test_an_update_another_athina_runs_from_is_kept(self) -> None:
        make_update(self.updates, "1.11.0-a")
        make_update(self.updates, "1.10.5-b", "1.10.5")
        launcher.mark_in_use(self.updates / "1.10.5-b")  # an athina started earlier
        self.write_current(record("1.11.0-a"))

        launcher.choose_update(self.updates, BUNDLE)

        self.assertIn("1.10.5-b", self.names())
        for handle in launcher._in_use:
            handle.close()
        launcher._in_use.clear()
        self.assertFalse(launcher.in_use(self.updates / "1.10.5-b"))
        launcher.choose_update(self.updates, BUNDLE)
        self.assertNotIn("1.10.5-b", self.names())

    def test_an_update_for_another_app_is_forgotten(self) -> None:
        make_update(self.updates, "1.11.0-a")
        self.write_current(record("1.11.0-a", app="another app"))

        self.assertIsNone(launcher.choose_update(self.updates, BUNDLE))
        self.assertEqual(self.names(), {launcher.LOCK_FILE})

    def test_records_that_cannot_start(self) -> None:
        make_update(self.updates, "1.11.0-a")
        for bad in (
            record("1.11.0-a", failed="did not start"),
            record("../1.11.0-a"),
            record("1.11.0-a", site="../../.."),
            record("1.11.0-a", version=""),
            record("missing"),
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(launcher.usable_update(self.updates, bad, BUNDLE))
        self.assertIsNone(launcher.usable_update(self.updates, None, BUNDLE))
        (self.updates / launcher.CURRENT_FILE).write_text("not json")
        self.assertIsNone(launcher.read_record(self.updates))

    def test_nothing_is_tidied_while_another_athina_installs(self) -> None:
        make_update(self.updates, "1.11.0-a")
        (self.updates / "1.12.0-c.partial").mkdir()
        self.write_current(record("1.11.0-a"))
        with open(self.updates / launcher.LOCK_FILE, "a+b") as other:
            self.assertTrue(launcher._lock(other))  # the other athina's install

            update = launcher.choose_update(self.updates, BUNDLE)

            self.assertEqual(update.version, "1.11.0")
            self.assertIn("1.12.0-c.partial", self.names())
            launcher._unlock(other)

    def test_skipping_the_update_still_tidies(self) -> None:
        make_update(self.updates, "1.11.0-a")
        (self.updates / "1.12.0-c.partial").mkdir()
        self.write_current(record("1.11.0-a"))

        self.assertIsNone(launcher.choose_update(self.updates, BUNDLE, use=False))
        self.assertEqual(self.names(), {"1.11.0-a", launcher.CURRENT_FILE, launcher.LOCK_FILE})
        self.assertFalse(launcher.in_use(self.updates / "1.11.0-a"))

    def test_an_update_goes_first_on_the_path_with_its_pth_files(self) -> None:
        site_dir = make_update(self.updates, "1.11.0-a")
        extra = self.updates / "extra"
        extra.mkdir()
        (site_dir / "extra.pth").write_text(str(extra) + "\n")
        saved = list(sys.path)
        try:
            launcher.put_first_on_path(site_dir)
            self.assertEqual(sys.path[:2], [str(site_dir), str(extra)])
            self.assertEqual(sys.path[2:], saved)
        finally:
            sys.path[:] = saved


class InstallTests(LauncherTestCase):
    def setUp(self) -> None:
        super().setUp()
        # The app's athina (not whatever pyathina is installed where the
        # tests run, if any).
        patcher = mock.patch.object(launcher, "bundled", return_value=BUNDLE)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_pip(self, code: int = 0, version: str = "1.11.0"):
        calls = []

        def pip(asked: str, userbase: Path) -> int:
            calls.append((asked, userbase))
            self.assertTrue(userbase.name.endswith(launcher.PARTIAL_SUFFIX))
            if code == 0:
                make_update(userbase.parent, userbase.name, version)
            return code

        return pip, calls

    def install(self, version: str = "1.11.0", **kwargs) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = launcher.install(version, self.updates, **kwargs)
        return code, out.getvalue()

    def test_install_makes_the_update_that_starts(self) -> None:
        (self.updates / "1.10.9-x.partial").mkdir()  # a stopped install
        pip, calls = self.fake_pip()
        checked = []

        code, said = self.install(pip=pip, check=lambda site, v: checked.append((site, v)) or "")

        self.assertEqual(code, 0, said)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "1.11.0")
        current = launcher.read_record(self.updates)
        folder = self.updates / current["folder"]
        self.assertTrue(current["folder"].startswith("1.11.0-"))
        self.assertEqual(current["version"], "1.11.0")
        self.assertEqual(current["site"], "lib/python/site-packages")
        self.assertEqual(current["app"], launcher.bundled().fingerprint)
        self.assertTrue((folder / "lib/python/site-packages/pyathina/__init__.py").is_file())
        self.assertEqual(checked, [(calls[0][1] / "lib/python/site-packages", "1.11.0")])
        self.assertFalse([p for p in self.updates.iterdir() if p.name.endswith(".partial")])
        self.assertIn("athina: Checking that athina 1.11.0 starts…", said)
        self.assertIn("athina: athina 1.11.0 is installed.", said)
        bundle = launcher.Bundle(current["app_version"], current["app"])
        self.assertEqual(launcher.choose_update(self.updates, bundle).site, folder / current["site"])

    def test_a_failed_install_leaves_nothing(self) -> None:
        make_update(self.updates, "1.10.5-b", "1.10.5")
        before = record("1.10.5-b", "1.10.5")
        self.write_current(before)
        pip, _calls = self.fake_pip(code=1)
        code, said = self.install(pip=pip, check=lambda site, v: "")
        self.assertEqual(code, 1)
        self.assertIn("athina: error: pip could not install athina 1.11.0.", said)
        self.assertEqual(launcher.read_record(self.updates), before)
        self.assertEqual(self.names(), {"1.10.5-b", launcher.CURRENT_FILE, launcher.LOCK_FILE})

        pip, _calls = self.fake_pip()
        code, said = self.install(pip=pip, check=lambda site, v: "athina 1.11.0 does not start: X")
        self.assertEqual(code, 1)
        self.assertIn("athina: error: athina 1.11.0 does not start: X", said)
        self.assertEqual(launcher.read_record(self.updates), before)
        self.assertEqual(self.names(), {"1.10.5-b", launcher.CURRENT_FILE, launcher.LOCK_FILE})

        pip, _calls = self.fake_pip(version="1.11.0")

        def pip_elsewhere(version, userbase):
            return 0  # says it worked, installed nothing there

        code, said = self.install(pip=pip_elsewhere, check=lambda site, v: "")
        self.assertEqual(code, 1)
        self.assertIn("did not install athina 1.11.0 in athina's folder", said)

    def test_a_folder_that_cannot_be_made(self) -> None:
        blocked = self.updates / "file"
        blocked.write_text("")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = launcher.install("1.11.0", blocked / "updates", pip=self.fake_pip()[0])
        self.assertEqual(code, 1)
        self.assertIn("athina: error: athina's folder of updates cannot be made", out.getvalue())

    def test_one_install_at_a_time_and_only_versions(self) -> None:
        pip, calls = self.fake_pip()
        with open(self.updates / launcher.LOCK_FILE, "a+b") as other:
            self.assertTrue(launcher._lock(other))
            code, said = self.install(pip=pip, check=lambda site, v: "")
            launcher._unlock(other)
        self.assertEqual(code, 3)
        self.assertIn("another athina is installing an update", said)
        code, said = self.install("--index-url=https://example.org", pip=pip)
        self.assertEqual(code, 2)
        self.assertEqual(calls, [])
        self.assertEqual(self.names(), {launcher.LOCK_FILE})

    def test_pip_installs_in_the_folder_given(self) -> None:
        seen = {}

        def pip_main(arguments):
            seen["arguments"] = list(arguments)
            seen["environ"] = dict(os.environ)
            seen["user_base"] = site.getuserbase()
            seen["user_site_enabled"] = site.ENABLE_USER_SITE
            return 0

        fake = types.ModuleType("pip._internal.cli.main")
        fake.main = pip_main
        sysconfig.get_config_vars()  # read once, as Python may have
        environ = {"PIP_TARGET": "/somewhere", "PIP_REQUIRE_VIRTUALENV": "1",
                   "PIP_INDEX_URL": "https://mirror.example/simple", "PYTHONNOUSERSITE": "1"}
        with mock.patch.dict(os.environ, environ), \
                mock.patch.dict(sys.modules, {"pip._internal.cli.main": fake}), \
                mock.patch.dict(sysconfig._CONFIG_VARS), \
                mock.patch.object(site, "USER_BASE", "/old/base"), \
                mock.patch.object(site, "USER_SITE", "/old/site"), \
                mock.patch.object(site, "ENABLE_USER_SITE", False):  # isolated
            self.assertEqual(launcher.run_pip("1.11.0", self.updates / "u.partial"), 0)
        arguments = seen["arguments"]
        self.assertEqual(arguments[0], "install")
        self.assertEqual(arguments[-1], "pyathina==1.11.0")
        for option in ("--user", "--no-input", "--disable-pip-version-check"):
            self.assertIn(option, arguments)
        self.assertEqual(arguments[arguments.index("--progress-bar") + 1], "raw")
        self.assertEqual(arguments[arguments.index("--only-binary") + 1], ":all:")
        environ = seen["environ"]
        self.assertEqual(environ["PYTHONUSERBASE"], str(self.updates / "u.partial"))
        self.assertEqual(seen["user_base"], str(self.updates / "u.partial"))
        self.assertTrue(seen["user_site_enabled"])
        self.assertNotIn("PIP_TARGET", environ)
        self.assertNotIn("PYTHONNOUSERSITE", environ)
        self.assertEqual(environ["PIP_REQUIRE_VIRTUALENV"], "0")
        self.assertEqual(environ["PIP_INDEX_URL"], "https://mirror.example/simple")


    def test_pip_may_install_beside_a_system_python(self) -> None:
        # A Linux package runs on the system Python, which Debian and Ubuntu
        # mark as the system's (EXTERNALLY-MANAGED), and which Briefcase's
        # Linux app starts without the site module (no user site set up).
        stdlib = Path(self._tmp.name) / "stdlib"
        stdlib.mkdir()
        seen = []

        def pip_main(arguments):
            seen.append((list(arguments), site.ENABLE_USER_SITE))
            return 0

        fake = types.ModuleType("pip._internal.cli.main")
        fake.main = pip_main
        get_path = sysconfig.get_path
        sysconfig.get_config_vars()
        with mock.patch.dict(os.environ), \
                mock.patch.dict(sys.modules, {"pip._internal.cli.main": fake}), \
                mock.patch.dict(sysconfig._CONFIG_VARS), \
                mock.patch.object(sysconfig, "get_path",
                                  lambda name, *a, **k: str(stdlib) if name == "stdlib" else get_path(name, *a, **k)), \
                mock.patch.object(site, "USER_BASE", None), \
                mock.patch.object(site, "USER_SITE", None), \
                mock.patch.object(site, "ENABLE_USER_SITE", None):
            launcher.run_pip("1.11.0", self.updates / "u.partial")
            (stdlib / "EXTERNALLY-MANAGED").write_text("[externally-managed]\n")
            launcher.run_pip("1.11.0", self.updates / "u.partial")
        self.assertNotIn("--break-system-packages", seen[0][0])
        self.assertIn("--break-system-packages", seen[1][0])
        self.assertEqual(seen[1][0][-1], "pyathina==1.11.0")
        self.assertEqual([enabled for _arguments, enabled in seen], [True, True])

    def test_an_app_without_pip(self) -> None:
        out = io.StringIO()
        sysconfig.get_config_vars()
        with mock.patch.dict(os.environ), \
                mock.patch.dict(sys.modules, {"pip": None, "pip._internal.cli.main": None}), \
                mock.patch.dict(sysconfig._CONFIG_VARS), \
                mock.patch.object(site, "USER_BASE", site.USER_BASE), \
                mock.patch.object(site, "USER_SITE", site.USER_SITE), \
                mock.patch.object(site, "ENABLE_USER_SITE", site.ENABLE_USER_SITE), \
                contextlib.redirect_stdout(out):
            code = launcher.run_pip("1.11.0", self.updates / "u.partial")
        self.assertEqual(code, 1)
        self.assertIn("athina: error: this app has no pip, which installs updates.", out.getvalue())


class PlatformTests(LauncherTestCase):
    """What differs between the apps Briefcase makes for macOS, Windows and
    Linux (only macOS and Linux are tried for real; Windows is imitated)."""

    def test_the_program_that_installs_and_starts_again(self) -> None:
        # Briefcase's Windows app gives Python the pythonw.exe beside it as
        # sys.executable, and its own program as argv[0].
        program = Path(self._tmp.name) / "athina.exe"
        program.write_bytes(b"")
        script = Path(self._tmp.name) / "athina.py"
        script.write_text("")
        with mock.patch.object(launcher, "WINDOWS", True):
            with mock.patch.object(sys, "argv", [str(program), "--athina-update", "1.11.0"]):
                self.assertEqual(launcher.app_executable(), str(program))
            for first in (str(script), "athina.exe", str(program.with_name("missing.exe")), ""):
                with self.subTest(argv0=first), mock.patch.object(sys, "argv", [first]):
                    self.assertEqual(launcher.app_executable(), sys.executable)
        # macOS and Linux: sys.executable is the app's own program.
        with mock.patch.object(launcher, "WINDOWS", False), mock.patch.object(sys, "argv", [str(program)]):
            self.assertEqual(launcher.app_executable(), sys.executable)

    def test_windows_starts_the_app_again_and_waits(self) -> None:
        program = Path(self._tmp.name) / "athina.exe"
        program.write_bytes(b"")
        make_update(self.updates, "1.11.0-a")
        launcher.mark_in_use(self.updates / "1.11.0-a")
        handle = launcher._in_use[0]
        calls = []

        def call(arguments):
            calls.append((list(arguments), handle.closed))
            return 7

        with mock.patch.object(launcher, "WINDOWS", True), \
                mock.patch.object(sys, "argv", [str(program), "--some", "argument"]), \
                mock.patch("subprocess.call", call):
            launcher.put_aside(self.updates, mock.Mock(folder=self.updates / "1.11.0-a"))
            with self.assertRaises(SystemExit) as stopped:
                launcher.start_again()
        self.assertEqual(stopped.exception.code, 7)
        # The app itself, not pythonw.exe, no longer holding the update it
        # put aside (the new athina removes it).
        self.assertEqual(calls, [([str(program), "--some", "argument"], True)])
        self.assertEqual(launcher._in_use, [])

    def test_windows_tries_renames_again(self) -> None:
        attempts = []

        def replace(source, target, *, fail=2):
            attempts.append((source, target))
            if len(attempts) <= fail:
                raise PermissionError(13, "open in another program")

        with mock.patch.object(launcher, "WINDOWS", True), \
                mock.patch.object(launcher.time, "sleep") as slept:
            launcher.retried(replace, "a", "b")
            self.assertEqual(len(attempts), 3)
            attempts.clear()
            with self.assertRaises(PermissionError):
                launcher.retried(replace, "a", "b", fail=1000)
            self.assertEqual(len(attempts), 40)
            self.assertTrue(slept.called)
        attempts.clear()
        with mock.patch.object(launcher, "WINDOWS", False), self.assertRaises(PermissionError):  # elsewhere: at once
            launcher.retried(replace, "a", "b")
        self.assertEqual(len(attempts), 1)

    def test_athina_starts_when_the_record_cannot_be_removed(self) -> None:
        make_update(self.updates, "1.11.0-a")
        self.write_current(record("1.11.0-a", app="another app"))
        with mock.patch.object(launcher, "write_record", side_effect=PermissionError(13, "open")):
            self.assertIsNone(launcher.choose_update(self.updates, BUNDLE))
        self.assertIn(launcher.CURRENT_FILE, self.names())  # forgotten next time

    def test_athina_folder_on_each_system(self) -> None:
        home = Path.home()
        with mock.patch.object(launcher.sys, "platform", "linux"), \
                mock.patch.object(launcher, "WINDOWS", False):
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/data"}):
                self.assertEqual(launcher.updates_directory(), Path("/data/pyathina/updates"))
            with mock.patch.dict(os.environ):
                os.environ.pop("XDG_DATA_HOME", None)
                self.assertEqual(launcher.data_directory(), home / ".local" / "share" / "pyathina")
        with mock.patch.object(launcher.sys, "platform", "win32"), \
                mock.patch.object(launcher, "WINDOWS", True), \
                mock.patch.dict(os.environ, {"LOCALAPPDATA": "/local"}):
            self.assertEqual(launcher.data_directory(), Path("/local/pyathina"))

    def test_the_check_reads_what_was_said_on_stderr(self) -> None:
        # Where Briefcase's Windows app sends it (keep_output_for_athina).
        command = [sys.executable, "-S", "-c",
                   "import sys; print('athina: error: athina 1.11.0 does not start: X',"
                   " file=sys.stderr); sys.exit(1)"]
        self.assertEqual(
            launcher.check_start(self.updates, "1.11.0", command=command),
            "athina 1.11.0 does not start: X",
        )

    def output(self, how: str, *, stdout_to_file: bool = True, stderr_to_pipe: bool = True):
        """What a Windows app's installer says, and where it goes: (what
        reached stdout, what reached stderr)."""
        out_file = Path(self._tmp.name) / f"stdout-{how}.txt"
        err_file = Path(self._tmp.name) / f"stderr-{how}.txt"
        with open(out_file, "wb") as out, open(err_file, "wb") as err:
            result = subprocess.run(
                [sys.executable, "-S", "-c", OUTPUT_DRIVER, str(LAUNCHER_PATH), how],
                stdout=out if stdout_to_file else subprocess.PIPE,
                stderr=subprocess.PIPE if stderr_to_pipe else err,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        said_out = out_file.read_bytes() if stdout_to_file else result.stdout
        said_err = result.stderr if stderr_to_pipe else err_file.read_bytes()
        # Lines end with a carriage return too on Windows.
        return tuple(said.decode("utf-8").replace("\r\n", "\n") for said in (said_out, said_err))

    def test_windows_output_reaches_athina(self) -> None:
        lines = "athina: Checking that athina 1.11.0 starts…\nCollecting pyathina==1.11.0\n"
        # Started by athina, which has no console: Briefcase's app sent
        # stdout to its log file; athina reads the pipe given as stderr.
        self.assertEqual(self.output("file"), ("", lines))
        # No stdout at all.
        self.assertEqual(self.output("closed"), ("", lines))
        # Both pipes (a program with a console): as they are.
        self.assertEqual(self.output("pipes", stdout_to_file=False), (lines, ""))
        # Both files (run by hand, output saved): as they are.
        self.assertEqual(self.output("files", stderr_to_pipe=False), (lines, ""))


FAKE_ATHINA_MAIN = '''
import os, sys
def main():
    print("started", __import__("pyathina").__version__,
          "running=" + os.environ.get("PYATHINA_RUNNING_UPDATE", ""),
          "failed=" + os.environ.get("PYATHINA_UPDATE_FAILED", ""), flush=True)
    return 0
'''

DRIVER = '''
import os, sys
app_packages, launcher_dir, updates = sys.argv[1:4]
sys.path[:0] = [app_packages, launcher_dir]
import launcher
launcher.start_again = lambda: os.execv(sys.executable, [sys.executable, "-S", *sys.argv])
raise SystemExit(launcher.start(launcher.Path(updates)))
'''

OUTPUT_DRIVER = '''
import importlib.util, os, sys
launcher_path, how = sys.argv[1:3]
spec = importlib.util.spec_from_file_location("launcher", launcher_path)
launcher = importlib.util.module_from_spec(spec)
sys.modules["launcher"] = launcher
spec.loader.exec_module(launcher)
launcher.WINDOWS = True  # output as Briefcase's Windows app leaves it
if how == "closed":
    sys.stdout.flush()
    os.close(1)
    sys.stdout = None
launcher.keep_output_for_athina()
launcher.say("Checking that athina 1.11.0 starts…")
print("Collecting pyathina==1.11.0", flush=True)
'''

CHECK_DRIVER = '''
import sys
app_packages, launcher_dir = sys.argv[1:3]
sys.path[:0] = [app_packages, launcher_dir]
import launcher
raise SystemExit(launcher.main(sys.argv[3:]))
'''


class StartTests(LauncherTestCase):
    """athina starts in a Python of its own (no site-packages: only a fake
    app's packages), from an update or as the app came with it."""

    def setUp(self) -> None:
        super().setUp()
        root = Path(self._tmp.name)
        self.app_packages = root / "app_packages"
        self.fake_athina(self.app_packages, "1.10.0")
        (self.app_packages / "pyathina-1.10.0.dist-info").mkdir()
        (self.app_packages / "pyathina-1.10.0.dist-info" / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: pyathina\nVersion: 1.10.0\n"
        )
        self.driver = root / "driver.py"
        self.driver.write_text(DRIVER)

    def fake_athina(self, site_dir: Path, version: str, *, broken: bool = False) -> None:
        package = site_dir / "pyathina"
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text(f'__version__ = "{version}"\n')
        (package / "__main__.py").write_text(FAKE_ATHINA_MAIN)
        (package / "main.py").write_text("raise ImportError('a module is missing')\n" if broken else "")

    def fingerprint(self) -> str:
        """The fake app's fingerprint, as the launcher there computes it."""
        out = subprocess.run(
            [sys.executable, "-S", "-c",
             "import sys; sys.path[:0] = sys.argv[1:3]; import launcher; "
             "print(launcher.bundled().fingerprint)",
             str(self.app_packages), str(LAUNCHER_PATH.parent)],
            capture_output=True, text=True, timeout=60, check=True,
        )
        return out.stdout.strip()

    def start(self, **extra: str) -> str:
        environ = {k: v for k, v in os.environ.items() if not k.startswith("PYATHINA_")}
        environ.update(extra)
        out = subprocess.run(
            [sys.executable, "-S", str(self.driver), str(self.app_packages),
             str(LAUNCHER_PATH.parent), str(self.updates)],
            capture_output=True, text=True, timeout=60, env=environ,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout.strip()

    def test_the_update_starts(self) -> None:
        site_dir = make_update(self.updates, "1.11.0-a")
        self.fake_athina(site_dir, "1.11.0")
        self.write_current(record("1.11.0-a") | {"app": self.fingerprint()})
        self.assertEqual(self.start(), "started 1.11.0 running=1.11.0 failed=")

    def test_an_update_that_does_not_start_is_put_aside(self) -> None:
        site_dir = make_update(self.updates, "1.11.0-a")
        self.fake_athina(site_dir, "1.11.0", broken=True)
        self.write_current(record("1.11.0-a") | {"app": self.fingerprint()})

        self.assertEqual(
            self.start(),
            "started 1.10.0 running= failed=athina 1.11.0: ImportError: a module is missing",
        )
        # Forgotten, and its folder removed when athina started again. (On the
        # Mac the lock on it outlasted the first program now and then.)
        self.assertEqual(self.names(), {launcher.LOCK_FILE})
        self.assertEqual(self.start(), "started 1.10.0 running= failed=")

    def test_without_an_update_the_app_athina_starts(self) -> None:
        self.assertEqual(self.start(), "started 1.10.0 running= failed=")
        # Started by an athina whose update did not start (Restart now on
        # Windows and Linux passes athina's environment on): not about this one.
        self.assertEqual(
            self.start(PYATHINA_UPDATE_FAILED="athina 1.11.0: ImportError"),
            "started 1.10.0 running= failed=",
        )

    def test_the_installer_checks_in_a_new_python(self) -> None:
        driver = Path(self._tmp.name) / "check_driver.py"
        driver.write_text(CHECK_DRIVER)
        command = [sys.executable, "-S", str(driver), str(self.app_packages),
                   str(LAUNCHER_PATH.parent)]
        site_dir = make_update(self.updates, "1.11.0-a")
        self.fake_athina(site_dir, "1.11.0")
        self.assertEqual(launcher.check_start(site_dir, "1.11.0", command=command), "")
        self.assertEqual(
            launcher.check_start(site_dir, "1.11.1", command=command),
            "athina 1.11.0 was installed instead of 1.11.1.",
        )
        self.fake_athina(site_dir, "1.11.0", broken=True)
        self.assertEqual(
            launcher.check_start(site_dir, "1.11.0", command=command),
            "athina 1.11.0 does not start: ImportError: a module is missing",
        )
        self.assertIn(
            "could not be checked",
            launcher.check_start(site_dir, "1.11.0", command=[str(self.updates / "missing")]),
        )


class BuildScriptTests(unittest.TestCase):
    """standalone/build_app.py's account of what it builds."""

    def test_the_python_the_app_comes_with(self) -> None:
        # On macOS and Windows the app has Briefcase's Python of the same 3.x,
        # not the patch release that runs the script (3.13.0 said for 3.13.17).
        spec = importlib.util.spec_from_file_location(
            "athina_build_app_under_test", LAUNCHER_PATH.parents[2] / "build_app.py",
        )
        build_app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_app)
        same_3x = f"{sys.version_info.major}.{sys.version_info.minor}"
        self.assertEqual(build_app.app_python("macOS"), same_3x)
        self.assertEqual(build_app.app_python("windows"), same_3x)
        self.assertEqual(build_app.app_python("linux"), sys.version.split()[0])
        # Macs with Apple silicon only: an Intel Mac is told so at once
        # (GitHub's Intel build of 1.12.0 stopped at OpenCV instead).
        build_app.check_apple_silicon("arm64")
        with self.assertRaises(SystemExit) as refused:
            build_app.check_apple_silicon("x86_64")
        self.assertIn("Apple silicon only", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
