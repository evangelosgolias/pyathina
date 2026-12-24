from __future__ import annotations

import atexit
import importlib.util
import logging
import os
import sys
from contextlib import nullcontext, redirect_stderr, redirect_stdout, suppress
from io import StringIO
from pathlib import Path
from threading import Event, Thread

from PyQt6.QtCore import QEvent, QObject, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QFontMetrics, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import console_help, console_hints, console_suggestions
from pyathina.hint_label import HintLabel
from pyathina.icons import set_icon
from pyathina.scripting import PyAthinaSession
from pyathina.settings import app_settings
from pyathina.tab_circle import CommandLine
from pyathina.theme import set_button_role, set_label_role, tokens
from pyathina.updates import is_standalone
from pyathina.wave_console import MODES, WaveConsole, WavesByName

logger = logging.getLogger(__name__)
CONSOLE_MODE_KEY = "console/mode"
CONSOLE_GUIDE_KEY = "console/guide_open"
GUIDE_WIDTH = 470
_PROMPTS = {"python": ">>>", "igor": "•"}
BUSY = "A cell is still running in the console: wait until it has ended, or press Ctrl+C in the console."
IPYTHON_COMMAND = 'pip install "pyathina[ipython]"'
_INTROS = {
    "python": "Real Python. Datasets in the current data folder are available "
    "by name and changes are saved: w3 = w1 - w2 creates w3, w1 *= 2 changes "
    "w1. Undo() reverts the last command; ? shows every command.",
    "ipython": "IPython on your data: datasets in the current data folder are "
    "available by name and changes are saved: w3 = w1 - w2 creates w3, w1 *= 2 "
    "changes w1. ls, cd raw, mkdir and rm are for data folders, with ! or % for "
    "the disk (!ls, %cd ~/data). Undo() reverts the last cell; ? shows every command.",
    "igor": "Igor Pro command line: wave assignments with p q r and x y z, "
    "w[row][column][layer], 'liberal name', $\"name\", // comments, ; between "
    "commands, operations with flags. Undo reverts; ? shows every command.",
}
_GREETINGS = {
    "python": "athina console · Python\n"
    "Examples:\n"
    "  ls    mkdir raw    cd raw     data folders of the experiment\n"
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


def ipython_available() -> bool:
    """Whether IPython and its console are installed. (Looked up, not imported:
    that takes half a second, and waits until the console is shown.)"""
    try:
        return all(importlib.util.find_spec(name) is not None for name in ("IPython", "ipykernel", "qtconsole"))
    except (ImportError, ValueError):
        return False


class SessionChangeBridge(QObject):
    changed = pyqtSignal(object)
    display = pyqtSignal(object)
    edit = pyqtSignal(object)
    _asked = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._asked.connect(
            lambda function: function(), Qt.ConnectionType.BlockingQueuedConnection
        )

    def in_gui_thread(self, function):
        """``function()``, called in the GUI thread; its result."""
        if QThread.currentThread() is self.thread():
            return function()
        answer: list[tuple] = []

        def call() -> None:
            try:
                answer.append((function(), None))
            except Exception as exc:  # raised again where it was asked
                answer.append((None, exc))

        self._asked.emit(call)  # waits for it
        if not answer:
            raise RuntimeError("The athina window is closed.")
        result, error = answer[0]
        if error is not None:
            raise error
        return result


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
    """The console of the live experiment: a command line for Python and one
    for Igor's commands, on the same waves, variables and undo steps. Where
    IPython is installed, Python has its console instead
    (:mod:`pyathina.ipython_shell`), made as it is first shown."""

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
        self.intro = HintLabel()
        set_label_role(self.intro, "hint")
        # What is being typed, once the keys rest.
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.setInterval(40)
        self._hint_timer.timeout.connect(self._show_hint)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.output.setFont(font)
        row = QHBoxLayout()
        self.prompt_label = QLabel(">>>")
        self.console = WaveConsole(session)
        self.console.folder_commands.ask = self._ask_to_remove
        self.input = CommandLine(self._suggest)
        self.input.textChanged.connect(lambda _text: self._hint_timer.start())
        self.input.cursorPositionChanged.connect(lambda _old, _new: self._hint_timer.start())
        self.btn_run = QPushButton("Run")
        row.addWidget(self.prompt_label)
        row.addWidget(self.input, stretch=1)
        row.addWidget(self.btn_run)
        layout.addLayout(switch)
        layout.addWidget(self.intro)
        line = QWidget()
        lines = QVBoxLayout(line)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.addWidget(self.output, stretch=1)
        lines.addLayout(row)
        self.pages = QStackedWidget()
        self.pages.addWidget(line)
        self.ipython = None  # the pane, once shown
        self._ipython_failed = False
        layout.addWidget(self.pages, stretch=1)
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

        # What the main window does once per line, after it (it made the Data
        # Browser anew for every wave of a loop).
        self.around_line = nullcontext
        self.history: list[str] = []
        self.history_index = 0
        self.btn_run.clicked.connect(self.execute_current)
        self.input.returnPressed.connect(self.execute_current)
        QShortcut(QKeySequence("Ctrl+L"), self).activated.connect(self.clear)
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
        if not self._wants_ipython():  # (which has its own)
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
            self._focus_line()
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

    # ------------------------------------------------------------- IPython
    def _wants_ipython(self) -> bool:
        return self.console.mode == "python" and not self._ipython_failed and ipython_available()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._show_page()

    def _show_page(self) -> None:
        """IPython for the Python mode where it is installed; else, and for
        Igor's commands, the command line."""
        if self._wants_ipython() and self.ipython is None and self.isVisible():
            self._start_ipython()
        page = self.ipython if self._wants_ipython() and self.ipython is not None else self.pages.widget(0)
        self.pages.setCurrentWidget(page)
        self.follow_folder()
        python = self.console.mode == "python"
        self.intro.set_general(_INTROS["ipython" if page is self.ipython else self.console.mode])
        self._show_hint()
        self.intro.setToolTip(
            f"With IPython (cells, %timeit, !ls, plots): {IPYTHON_COMMAND}"
            if python and page is not self.ipython and not is_standalone()  # (which has no pip for it)
            else ""
        )

    def _start_ipython(self) -> None:
        environment = dict(os.environ)  # what its parts put there is for them alone
        os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")  # the debugger's words on a frozen Python
        try:
            from pyathina.ipython_shell import IPythonPane

            self.ipython = IPythonPane(self.console, self, around_cell=lambda: self.around_line())
        except Exception:  # an IPython this was not made for
            logger.exception("IPython did not start in the console")
            self._ipython_failed = True
            self.output.setPlainText(
                "IPython did not start (Help > Report a Problem…): plain Python instead.\n\n" + _GREETINGS["python"]
            )
            return
        finally:
            for name in set(os.environ) - set(environment):
                del os.environ[name]
            os.environ.update(environment)
        self.ipython.exit_requested.connect(lambda _pane: self.close())
        self.ipython.typed.connect(self._hint_timer.start)
        self.pages.addWidget(self.ipython)

    def follow_folder(self) -> None:
        """Another data folder is the current one: the prompt says which."""
        self.console.folder_commands.notice()
        if self.ipython is not None:
            self.ipython.follow_folder()

    def _ask_to_remove(self, text: str) -> bool:
        """rm of much at once in the experiment (folder_commands)."""
        buttons = QMessageBox.StandardButton
        return QMessageBox.question(
            self, "athina console", text, buttons.Yes | buttons.Cancel, buttons.Cancel
        ) == buttons.Yes

    def shut_down(self) -> None:
        """athina ends: end IPython's threads."""
        if self.ipython is not None:
            self.ipython.shut_down()

    def _suggest(self, before: str) -> tuple[int, list[str]]:
        """What Tab completes on the command line."""
        if self.console.mode == "igor":
            return console_suggestions.igor(self.console, before)
        return console_suggestions.python(self.console, before)

    def _show_hint(self) -> None:
        """The help for the command being typed, or the general text."""
        hint = None
        try:
            if self.pages.currentWidget() is self.ipython:
                hint = self.ipython.hint()
            else:
                before = self.input.text()[: self.input.cursorPosition()]
                hint = (console_hints.igor if self.console.mode == "igor" else console_hints.python)(self.console, before)
        except Exception:  # help is never worth an error
            logger.exception("No help for the command being typed")
        self.intro.set_hint(hint)

    def _focus_line(self) -> None:
        if self.pages.currentWidget() is self.ipython:
            self.ipython.setFocus()
        else:
            self.input.setFocus()

    def clear(self) -> None:
        if self.pages.currentWidget() is self.ipython:
            self.ipython.clear()
        else:
            self.output.clear()

    def _insert_command(self, text: str) -> None:
        """A command chosen in the guide goes on the command line."""
        if self.pages.currentWidget() is self.ipython:
            self.ipython.insert(text)
            return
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
        self._show_page()
        if self.guide.mode != mode:
            self.guide.set_mode(mode)
        app_settings().setValue(CONSOLE_MODE_KEY, mode)
        if announce and changed and self.pages.currentWidget() is not self.ipython:
            self.output.appendPlainText(_GREETINGS[mode].rstrip())
        self._focus_line()

    @property
    def busy(self) -> bool:
        """Whether a cell, command or macro is running: one that lets the windows go
        on meanwhile (plt.pause). Another would drop what it has changed."""
        return self.console._running

    def execute_current(self) -> None:
        if self.busy:
            self.output.appendPlainText(BUSY)
            return
        source = self.input.text()
        # An empty line ends a Python block (for, if, def, with) and runs it.
        ends_block = not source.strip() and self.prompt_label.text() == "..."
        if not source.strip() and not ends_block:
            return
        if ends_block:
            source = ""
        else:
            self.history.append(source)
            self.history_index = len(self.history)
        self.output.appendPlainText(f"{self.prompt_label.text()} {source}")
        self.input.clear()
        stream = StringIO()
        with self.around_line(), redirect_stdout(stream), redirect_stderr(stream):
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
        if self.busy:
            self.output.appendPlainText(BUSY)
            return f"error: {BUSY}"  # (for a dialog's Do It)
        self.history.append(text)
        self.history_index = len(self.history)
        self.output.appendPlainText(f"• {text}")
        stream = StringIO()
        with self.around_line(), redirect_stdout(stream), redirect_stderr(stream):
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

    def put_python_command(self, text: str) -> None:
        """A line of Python on the command line, in Python mode (a macro's
        To Console)."""
        if self.console.mode != "python":
            self.set_mode("python")
        if self.pages.currentWidget() is self.ipython:
            self.ipython.put(text)
            return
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
        self.input.tab.end()
        self.history_index = max(
            0, min(len(self.history), self.history_index + step)
        )
        self.input.setText(
            self.history[self.history_index]
            if self.history_index < len(self.history)
            else ""
        )


class JupyterKernelController:
    """Optional in-process IPython kernel exposing the live session. It is
    made, run and closed in a thread of its own: ipykernel refuses to run
    where it was not made."""

    START_SECONDS = 30.0
    STOP_SECONDS = 3.0

    def __init__(self, session: PyAthinaSession) -> None:
        self.session = session
        self.connection_file: Path | None = None
        self._thread: Thread | None = None
        self._kernel = None
        self._problem: BaseException | None = None
        self._in_cell = False  # set in the kernel's thread
        self._cell_task = None

    @property
    def busy(self) -> bool:
        """Whether a cell is running, also one that goes on after stop()."""
        return self._in_cell and self._thread is not None and self._thread.is_alive()

    def _cell_begins(self) -> None:
        import asyncio

        self._in_cell = True
        # A cell with "await" runs as a task of its own, and ipykernel, not
        # in the main thread here, never says that it has ended.
        with suppress(RuntimeError):  # no event loop
            self._cell_task = asyncio.current_task()
        if self._cell_task is not None:
            self._cell_task.add_done_callback(self._cell_ended)

    def _cell_ended(self, *_task) -> None:
        self._in_cell = False
        if self._cell_task is not None:  # (the kernel's own task goes on)
            self._cell_task.remove_done_callback(self._cell_ended)
            self._cell_task = None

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
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError(
                "The stopped kernel is still running a command. Start the "
                "kernel again when that has ended."
            )
        ready = Event()
        self._thread = Thread(
            target=self._run,
            args=(ready,),
            name="pyathina-jupyter-kernel",
            daemon=True,
        )
        self._thread.start()
        if not ready.wait(self.START_SECONDS) or self.connection_file is None:
            raise RuntimeError(f"The Jupyter kernel did not start: {self._problem or 'no answer'}")
        return self.connection_file

    def _run(self, ready: Event) -> None:
        kernel = self._problem = None
        own = sys.stdout, sys.stderr, sys.displayhook, sys.excepthook  # the kernel replaces them
        try:
            import asyncio

            from ipykernel.kernelapp import IPKernelApp

            asyncio.set_event_loop(asyncio.SelectorEventLoop())
            kernel = IPKernelApp.instance()
            kernel.init_signal = lambda: None  # for the main thread only
            kernel.capture_fd_output = False  # what Python prints, not the whole process
            waves = WaveConsole(self.session)  # its names, not what it does with them
            kernel.user_ns = own_names = WavesByName(waves)
            kernel.initialize([])
            atexit.unregister(kernel.close)  # a kernel busy at the end would hold athina open
            sys.excepthook = own[3]
            kernel.shell.events.register("pre_execute", self._cell_begins)
            kernel.shell.events.register("post_execute", self._cell_ended)
            for event in ("pre_execute", "post_execute"):  # (a cell with "await" never says that it has ended)
                kernel.shell.events.register(event, own_names.end_cell)
            names = {name: dict.get(waves.locals, name) for name in waves.command_names()}
            # Python's own help and input stay. The disk's cd, ls and pwd do
            # too: they mean athina's only as cd("raw"), ls() and pwd().
            for name in ("help", "input", "cd", "ls", "pwd"):
                del names[name]
            kernel.shell.user_ns.update(names)
            # %who tells the notebook's own names, and the four of before.
            kernel.shell.user_ns_hidden.update(
                {name: thing for name, thing in names.items() if name not in ("session", "data", "np", "xr")}
            )
            with suppress(ImportError):  # (an old IPython: without Tab for waves)
                from pyathina.ipython_shell import know_the_waves, plots_into

                know_the_waves(kernel.shell, waves, kernel.shell.user_ns)
                # (of plots the console had until now)
                kernel.shell.events.register("pre_execute", lambda: plots_into(kernel.shell, instead_of=()))
            self._kernel = kernel
            self.connection_file = Path(kernel.abs_connection_file)
            asyncio.get_event_loop().call_soon(ready.set)  # it answers from now on
            kernel.start()  # until stop()
        except (Exception, SystemExit) as exc:
            self._problem = exc
        finally:
            self._kernel = self.connection_file = None
            self._in_cell = False
            with suppress(Exception):
                self._close(kernel)
            sys.stdout, sys.stderr, sys.displayhook, sys.excepthook = own
            ready.set()

    @staticmethod
    def _close(kernel) -> None:
        """Leave nothing for the next kernel to trip over: not the file that
        names the ports, the sockets, or this one as the process's kernel."""
        kernel.cleanup_connection_file()
        try:
            kernel.close()
            atexit.unregister(kernel.shell.atexit_operations)
            kernel.shell.atexit_operations()  # its history
        finally:
            for made in (kernel.shell, kernel.kernel, kernel):
                if made is not None:
                    type(made).clear_instance()

    def connection_command(self) -> str:
        if self.connection_file is None:
            raise RuntimeError("The Jupyter kernel is not running.")
        return f"jupyter console --existing {self.connection_file}"

    def stop(self) -> bool:
        """End the kernel; ``False`` while it still runs a command, with
        which it ends."""
        kernel, thread = self._kernel, self._thread
        self.connection_file = None
        if kernel is not None:
            with suppress(AttributeError, RuntimeError):
                kernel.io_loop.add_callback(kernel.io_loop.stop)
        if thread is not None:
            thread.join(self.STOP_SECONDS)
        return thread is None or not thread.is_alive()
