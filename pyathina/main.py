import sys
import os
from pathlib import Path
import threading

# Allow both:
#   python -m pyathina.main
# and, if the user is inside the athina package directory:
#   python main.py
package_dir = Path(__file__).resolve().parent
project_root = package_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from pyathina.app import MainWindow
from pyathina import app_icon, complex_data, number_boxes, ondemand, plain_text, qt_gc, updates
from pyathina.diagnostics import configure_logging, install_exception_hooks
from pyathina.mac_menus import leave_out_full_screen_entry
from pyathina.preferences import Preferences
from pyathina.settings import app_settings, migrate_legacy_names
from pyathina.theme import apply_appearance, configure_plot_theme


_MACOS_TSM_WARNING = (
    b"TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1) "
    b"to send to port com.apple.tsm.uiserver"
)


def _should_suppress_stderr_line(line: bytes) -> bool:
    return _MACOS_TSM_WARNING in line


def _install_macos_tsm_stderr_filter() -> None:
    """Suppress a harmless macOS Text Services Manager stderr warning."""

    if sys.platform != "darwin":
        return
    if os.environ.get("PYATHINA_SUPPRESS_TSM_WARNING", "1") in {"0", "false", "False"}:
        return
    try:
        stderr_fd = sys.stderr.fileno()
        original_fd = os.dup(stderr_fd)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, stderr_fd)
        os.close(write_fd)
    except OSError:
        return

    def forward_stderr() -> None:
        pending = b""
        try:
            while True:
                chunk = os.read(read_fd, 4096)
                if not chunk:
                    break
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    line += b"\n"
                    if not _should_suppress_stderr_line(line):
                        os.write(original_fd, line)
            if pending and not _should_suppress_stderr_line(pending):
                os.write(original_fd, pending)
        except OSError:
            pass

    thread = threading.Thread(
        target=forward_stderr,
        name="pyathina-macos-stderr-filter",
        daemon=True,
    )
    thread.start()


def _started_again_alone() -> bool:
    """Started as a second instance of the Mac app by athina 1.12.0 or
    earlier (Restart now): the app starts again as its one instance, and
    this athina quits before it opens a window (updates.STARTED_KEY)."""
    try:
        return updates.started_by_an_older_restart(app_settings()) and updates.start_again_alone()
    except Exception:  # never stop athina from starting
        return False


def main() -> None:
    if _started_again_alone():
        return
    _install_macos_tsm_stderr_filter()
    # Before logging makes its folder: settings, autosaves and logs saved
    # under the old name pyAthina (Linux only; elsewhere they are the same).
    try:
        migrate_legacy_names()
    except Exception:  # never stop athina from starting
        pass
    configure_logging()
    install_exception_hooks()
    if sys.platform.startswith("win"):  # elsewhere they are deleted at once
        ondemand.remove_left_behind()
    configure_plot_theme()
    try:
        leave_out_full_screen_entry()
    except Exception:  # never stop athina from starting
        pass
    app = QApplication(sys.argv)
    app_icon.install(app)  # the owl on athina's windows, Dock and taskbar
    qt_gc.install()  # garbage collection in the GUI thread only
    complex_data.install_cast_guard()  # no imaginary part dropped quietly
    number_boxes.install(app)  # a comma is the decimal point, buttons see what is typed
    plain_text.install(app)  # questions and tooltips show names as they are
    preferences = Preferences.load()
    apply_appearance(
        preferences.appearance,
        plots_white=preferences.plots_white,
        app=app,
    )
    win = MainWindow()
    win.show()
    # Offer autosaved copies left by a session that did not close normally.
    QTimer.singleShot(0, win.offer_autosave_recovery)
    # A newer athina on PyPI (Preferences > General turns this off).
    QTimer.singleShot(3000, win.check_for_updates_at_start)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
