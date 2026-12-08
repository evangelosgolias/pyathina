from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Thread

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, QObject, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QFontMetrics, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import console_help
from pyathina.icons import set_icon
from pyathina.scripting import PyAthinaSession
from pyathina.settings import app_settings
from pyathina.theme import set_button_role, set_label_role, tokens
from pyathina.wave_console import MODES, WaveConsole

CONSOLE_MODE_KEY = "console/mode"
CONSOLE_GUIDE_KEY = "console/guide_open"
GUIDE_WIDTH = 470
_PROMPTS = {"python": ">>>", "igor": "•"}
_INTROS = {
    "python": "Real Python. Datasets in the current data folder are available "
    "by name and changes are saved: w3 = w1 - w2 creates w3, w1 *= 2 changes "
    "w1. Undo() reverts the last command; ? shows every command.",
    "igor": "Igor Pro command line: wave assignments with p q r and x y z, "
    "w[row][column][layer], 'liberal name', $\"name\", // comments, ; between "
    "commands, operations with flags. Undo reverts; ? shows every command.",
}
_GREETINGS = {
    "python": "athina console · Python\n"
    "Examples:\n"
    "  ls()                          waves in the current folder\n"
    "  xmcd = (cp - cm) / (cp + cm)\n"
    "  w2 = Smooth(w1, 5)\n"
    "  Display(w2)\n"
    "  W('source [bin]')             names with spaces or brackets\n"
    "  Commands()                    the command list\n",
    "igor": "athina console · Igor Pro emulation\n"
    "Examples:\n"
    "  Make/O/N=(100,100) ramp = x + 10*y\n"
    "  Duplicate/O cp, xmcd; xmcd = (cp - cm)/(cp + cm)\n"
    "  ramp[0][] = q                 row 0: its column number\n"
    "  ramp = x < 50 ? cp : NaN\n"
    "  SetScale/P x 0, 0.05, \"µm\", ramp\n"
    "  ImageStats/BEAM stack         average spectrum → W_ISBeamAvg\n"
    "  Print mean(ramp), WaveMax(ramp)\n"
    "  'source [bin]' *= 2\n"
    "  Commands                      operations and functions\n",
}


class SessionChangeBridge(QObject):
    changed = pyqtSignal(object)
    display = pyqtSignal(object)
    edit = pyqtSignal(object)


class ConsoleGuide(QWidget):
    """The ? panel: the guide to the current console mode, with search.

    A click on a command or example emits :attr:`command_chosen` with the
    text to put on the command line.
    """

    command_chosen = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.mode = "python"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 8, 0)
        header = QHBoxLayout()
        self.title = QLabel()
        set_label_role(self.title, "heading")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search commands")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(150)
        self.search.setMaximumWidth(220)
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.search)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.hint = QLabel("Click a command or an example to put it on the command line.")
        self.hint.setWordWrap(True)
        set_label_role(self.hint, "hint")
        layout.addLayout(header)
        layout.addWidget(self.browser, stretch=1)
        layout.addWidget(self.hint)
        self.search.textChanged.connect(lambda _text: self.refresh(keep_position=False))
        self.browser.anchorClicked.connect(self._activate)
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self.search)
        clear.setContext(Qt.ShortcutContext.WidgetShortcut)
        clear.activated.connect(self.search.clear)
        # athina's theme refresh restyles the title (a themed label): redraw
        # the guide then, since its colours are part of its HTML.
        self.title.installEventFilter(self)
        self.set_mode(self.mode)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.title.setText(f"{console_help.TITLES[mode]} guide")
        self.refresh(keep_position=False)

    def refresh(self, *, keep_position: bool = True) -> None:
        theme = tokens()
        bar = self.browser.verticalScrollBar()
        position = bar.value() if keep_position else 0
        self.browser.setHtml(
            console_help.html(
                self.mode,
                self.search.text(),
                text=theme.text,
                muted=theme.muted,
                code=theme.accent,
                rule=theme.border,
            )
        )
        bar.setValue(position)

    def _activate(self, url: QUrl) -> None:
        scheme, _, number = url.toString().partition(":")
        if scheme != "insert" or not number.isdigit():
            return
        items = console_help.insertables(self.mode)
        index = int(number)
        if 0 <= index < len(items):
            self.command_chosen.emit(items[index])

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if watched is self.title and event.type() == QEvent.Type.StyleChange:
            self.refresh()
        return super().eventFilter(watched, event)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "browser"):
            self.refresh()
        super().changeEvent(event)


class PythonConsoleWindow(QMainWindow):
    """Small dependency-free Python console for the live experiment."""

    def __init__(self, session: PyAthinaSession, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.session = session
        self.setWindowTitle("athina Python Console")
        self.resize(820, 560)

        central = QWidget()
        layout = QVBoxLayout(central)
        switch = QHBoxLayout()
        switch.setSpacing(0)
        self.mode_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for mode, text in (("python", "Python"), ("igor", "Igor Pro emulation")):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setAutoDefault(False)
            set_button_role(button, "toggle", radius=6, padding="4px 14px")
            # The selected mode is bold: leave room so its text is not cut.
            button.ensurePolished()
            bold = button.font()
            bold.setBold(True)
            button.setMinimumWidth(
                QFontMetrics(bold).horizontalAdvance(text) + 36
            )
            group.addButton(button)
            switch.addWidget(button)
            button.clicked.connect(lambda _on=False, mode=mode: self.set_mode(mode))
            self.mode_buttons[mode] = button
        switch.addStretch()
        self.help_button = QToolButton()
        self.help_button.setCheckable(True)
        self.help_button.setToolTip("Guide and command list (F1)")
        self.help_button.setAccessibleName("Console guide")
        set_button_role(self.help_button, "toggle", radius=6, padding="3px 6px")
        set_icon(self.help_button, "help", size=18)
        switch.addWidget(self.help_button)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        set_label_role(self.intro, "hint")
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
        layout.addLayout(switch)
        layout.addWidget(self.intro)
        layout.addWidget(self.output, stretch=1)
        layout.addLayout(row)
        self.guide = ConsoleGuide()
        self.guide.hide()
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(central)
        self.splitter.addWidget(self.guide)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(1, False)
        self.setCentralWidget(self.splitter)
        self._guide_width = GUIDE_WIDTH
        self._width_before_guide: int | None = None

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
        self.help_button.toggled.connect(self.show_guide)
        self.guide.command_chosen.connect(self._insert_command)
        QShortcut(QKeySequence(Qt.Key.Key_F1), self).activated.connect(
            self.help_button.toggle
        )
        mode = str(app_settings().value(CONSOLE_MODE_KEY, "python"))
        self.set_mode(mode if mode in MODES else "python", announce=False)
        self.output.setPlainText(_GREETINGS[self.console.mode])
        if str(app_settings().value(CONSOLE_GUIDE_KEY, "false")).lower() == "true":
            self.help_button.setChecked(True)

    def show_guide(self, visible: bool) -> None:
        """Open or close the ? panel; the window widens to make room."""
        if visible == self.guide.isVisible():
            return
        grow = not (self.isMaximized() or self.isFullScreen())
        if visible:
            self.guide.set_mode(self.console.mode)
            width = self._guide_width
            console_width = self.splitter.widget(0).width() or self.width()
            self._width_before_guide = self.width()
            if grow:
                self._resize_width(self.width() + width + self.splitter.handleWidth())
            self.guide.show()
            self.splitter.setSizes([max(console_width, 200), width])
            self.guide.search.setFocus()
        else:
            self._guide_width = max(self.guide.width(), 260)
            self.guide.hide()
            if grow:
                target = self.width() - self._guide_width - self.splitter.handleWidth()
                if self._width_before_guide is not None:
                    # A window that could not grow (small screen) keeps its width.
                    target = max(target, min(self._width_before_guide, self.width()))
                self._resize_width(target)
            self._width_before_guide = None
            self.input.setFocus()
        if self.help_button.isChecked() != visible:
            self.help_button.setChecked(visible)
        app_settings().setValue(CONSOLE_GUIDE_KEY, "true" if visible else "false")

    def _resize_width(self, width: int) -> None:
        """Change the width, keeping the window on its screen."""
        screen = self.screen()
        if screen is not None:
            area = screen.availableGeometry()
            width = min(width, area.width())
            if self.isVisible() and self.x() + width > area.right():
                self.move(max(area.left(), area.right() - width), self.y())
        self.resize(max(width, 360), self.height())

    def _insert_command(self, text: str) -> None:
        """A command chosen in the guide goes on the command line."""
        current = self.input.text()
        cursor = self.input.cursorPosition()
        if current and cursor and not current[cursor - 1].isspace() and current[cursor - 1] not in "(;,=[{":
            text = " " + text
        self.input.insert(text)
        self.input.setFocus()

    def set_mode(self, mode: str, *, announce: bool = True) -> None:
        """Switch between plain Python and Igor Pro emulation."""
        changed = mode != self.console.mode
        self.console.set_mode(mode)
        self.mode_buttons[mode].setChecked(True)
        self.prompt_label.setText(_PROMPTS[mode])
        self.intro.setText(_INTROS[mode])
        if self.guide.mode != mode:
            self.guide.set_mode(mode)
        app_settings().setValue(CONSOLE_MODE_KEY, mode)
        if announce and changed:
            self.output.appendPlainText(_GREETINGS[mode].rstrip())
        self.input.setFocus()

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
        self.prompt_label.setText(
            "..." if more else _PROMPTS[self.console.mode]
        )
        self.input.setFocus()


    def run_igor_command(self, text: str) -> str:
        """Run an Igor command line whatever the console's mode (a Waves
        dialog's Do It), shown in the output as Igor's history shows it;
        returns what it printed."""
        self.history.append(text)
        self.history_index = len(self.history)
        self.output.appendPlainText(f"• {text}")
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            self.console.run_igor_line(text)
        captured = stream.getvalue().rstrip()
        if captured:
            self.output.appendPlainText(captured)
        return captured

    def put_igor_command(self, text: str) -> None:
        """An Igor command on the command line, in Igor mode (To Console)."""
        if self.console.mode != "igor":
            self.set_mode("igor")
        self.input.setText(text)
        self.input.setFocus()

    def show_guide_for(self, term: str) -> None:
        """The guide, in Igor mode, searching for ``term`` (Help)."""
        if self.console.mode != "igor":
            self.set_mode("igor")
        self.help_button.setChecked(True)
        self.show_guide(True)
        self.guide.search.setText(term)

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
                "Install requirements-jupyter.txt in the athina environment."
            )
        from ipykernel.kernelapp import IPKernelApp

        kernel = IPKernelApp.instance()
        kernel.initialize(
            [
                "python",
                "--IPKernelApp.parent_appname=pyathina",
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
            name="pyathina-jupyter-kernel",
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
