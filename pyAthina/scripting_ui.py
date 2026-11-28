from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Thread

import numpy as np
import xarray as xr
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyAthina.scripting import PyAthinaSession
from pyAthina.wave_console import WaveConsole


class SessionChangeBridge(QObject):
    changed = pyqtSignal(object)
    display = pyqtSignal(object)


class PythonConsoleWindow(QMainWindow):
    """Small dependency-free Python console for the live experiment."""

    def __init__(self, session: PyAthinaSession, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.session = session
        self.setWindowTitle("pyAthina Python Console")
        self.resize(820, 560)

        central = QWidget()
        layout = QVBoxLayout(central)
        intro = QLabel(
            "Waves in the current data folder are available by name, as in "
            "Igor. Assignments are stored: w3 = w1 - w2 creates w3, "
            "w1 *= 2 changes w1. Type Commands for the command list, "
            "Undo to revert the last command."
        )
        intro.setWordWrap(True)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.output.setFont(font)
        row = QHBoxLayout()
        self.prompt_label = QLabel(">>>")
        self.input = QLineEdit()
        self.btn_run = QPushButton("Run")
        row.addWidget(self.prompt_label)
        row.addWidget(self.input, stretch=1)
        row.addWidget(self.btn_run)
        layout.addWidget(intro)
        layout.addWidget(self.output, stretch=1)
        layout.addLayout(row)
        self.setCentralWidget(central)

        self.console = WaveConsole(session)
        self.history: list[str] = []
        self.history_index = 0
        self.btn_run.clicked.connect(self.execute_current)
        self.input.returnPressed.connect(self.execute_current)
        QShortcut(QKeySequence("Ctrl+L"), self).activated.connect(
            self.output.clear
        )
        for key, step in ((Qt.Key.Key_Up, -1), (Qt.Key.Key_Down, 1)):
            shortcut = QShortcut(QKeySequence(key), self.input)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(
                lambda step=step: self._recall_history(step)
            )
        self.output.setPlainText(
            "pyAthina wave console\n"
            "Examples:\n"
            "  ls                      waves in the current folder\n"
            "  xmcd = (cp - cm) / (cp + cm)\n"
            "  w1 *= 2                 change w1 itself (Undo reverts)\n"
            "  Smooth w1, 5            smooth w1 in place\n"
            "  w2 = Bin(w1, 2)         new binned wave\n"
            "  Display xmcd\n"
            "  W('source [bin]')       names with spaces or brackets\n"
        )

    def execute_current(self) -> None:
        source = self.input.text()
        if not source.strip():
            return
        self.history.append(source)
        self.history_index = len(self.history)
        self.output.appendPlainText(f"{self.prompt_label.text()} {source}")
        self.input.clear()
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            more = self.console.push(source)
        captured = stream.getvalue().rstrip()
        if captured:
            self.output.appendPlainText(captured)
        self.prompt_label.setText("..." if more else ">>>")
        self.input.setFocus()


    def _recall_history(self, step: int) -> None:
        """Up/Down arrows walk through earlier commands."""
        if not self.history:
            return
        self.history_index = max(
            0, min(len(self.history), self.history_index + step)
        )
        self.input.setText(
            self.history[self.history_index]
            if self.history_index < len(self.history)
            else ""
        )


class JupyterKernelController:
    """Optional in-process IPython kernel exposing the live session."""

    def __init__(self, session: PyAthinaSession) -> None:
        self.session = session
        self.connection_file: Path | None = None
        self._thread: Thread | None = None
        self._kernel = None

    @staticmethod
    def available() -> bool:
        try:
            import ipykernel  # noqa: F401
            import jupyter_client  # noqa: F401
        except ImportError:
            return False
        return True

    def start(self) -> Path:
        if self.connection_file is not None:
            return self.connection_file
        if not self.available():
            raise RuntimeError(
                "Jupyter support requires ipykernel and jupyter_client. "
                "Install requirements-jupyter.txt in the pyAthina environment."
            )
        from ipykernel.kernelapp import IPKernelApp

        kernel = IPKernelApp.instance()
        kernel.initialize(
            [
                "python",
                "--IPKernelApp.parent_appname=pyAthina",
            ]
        )
        kernel.shell.user_ns.update(
            {
                "session": self.session,
                "data": self.session.datasets,
                "np": np,
                "xr": xr,
            }
        )
        self._kernel = kernel
        self.connection_file = Path(kernel.abs_connection_file)
        self._thread = Thread(
            target=kernel.start,
            name="pyAthina-jupyter-kernel",
            daemon=True,
        )
        self._thread.start()
        return self.connection_file

    def connection_command(self) -> str:
        if self.connection_file is None:
            raise RuntimeError("The Jupyter kernel is not running.")
        return f"jupyter console --existing {self.connection_file}"

    def stop(self) -> None:
        if self._kernel is not None:
            try:
                self._kernel.io_loop.add_callback(
                    self._kernel.io_loop.stop
                )
            except (AttributeError, RuntimeError):
                pass
        self._kernel = None
        self._thread = None
        self.connection_file = None
