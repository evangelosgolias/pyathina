from __future__ import annotations

import code
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Thread

import numpy as np
import xarray as xr
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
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


class SessionChangeBridge(QObject):
    changed = pyqtSignal(object)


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
            "Live namespace: session, data, np, xr. "
            "Use session.apply(...) or session.add(...) to create datasets."
        )
        intro.setWordWrap(True)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        font = QFont("Monospace")
        font.setStyleHint(QFont.StyleHint.Monospace)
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

        namespace = {
            "session": session,
            "data": session.datasets,
            "np": np,
            "xr": xr,
        }
        self.console = code.InteractiveConsole(namespace)
        self.history: list[str] = []
        self.history_index = 0
        self.btn_run.clicked.connect(self.execute_current)
        self.input.returnPressed.connect(self.execute_current)
        QShortcut(QKeySequence("Ctrl+L"), self).activated.connect(
            self.output.clear
        )
        self.output.setPlainText(
            "pyAthina live console\n"
            "Examples:\n"
            "  session.list()\n"
            "  image = session.get('dataset name')\n"
            "  session.apply('bin', 'dataset name', x=2, y=2, z=1)\n"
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
