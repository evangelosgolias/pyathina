import sys
import os
from pathlib import Path
import threading

# Allow both:
#   python -m pyAthina.main
# and, if the user is inside the pyAthina package directory:
#   python main.py
package_dir = Path(__file__).resolve().parent
project_root = package_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from pyAthina.app import MainWindow
from pyAthina import qt_gc
from pyAthina.diagnostics import configure_logging, install_exception_hooks
from pyAthina.preferences import Preferences
from pyAthina.theme import apply_appearance, configure_plot_theme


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
        name="pyAthina-macos-stderr-filter",
        daemon=True,
    )
    thread.start()


def main() -> None:
    _install_macos_tsm_stderr_filter()
    configure_logging()
    install_exception_hooks()
    configure_plot_theme()
    app = QApplication(sys.argv)
    qt_gc.install()  # garbage collection in the GUI thread only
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
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
