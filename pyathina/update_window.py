"""The athina update window (Help > Check for Updates…, and at start when a
newer release is out): a newer version, and in the standalone app its
download and install in the background, then Restart now."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QLabel, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

from pyathina.qt_signals import signals_blocked
from pyathina.theme import set_button_role, set_label_role
from pyathina.ui_features import ElidedLabel, wrap_without_widening
from pyathina.updates import is_experimental, pip_command

WIDTH = 440


class UpdateWindow(QDialog):
    """One window, in the state of the update: checking, a newer version
    (Update, Later, What's new), installing (Stop), installed (Restart now,
    Later), or what went wrong."""

    update_requested = pyqtSignal(str)
    later_requested = pyqtSignal(str)
    stop_requested = pyqtSignal()
    restart_requested = pyqtSignal()
    whats_new_requested = pyqtSignal()
    retry_requested = pyqtSignal()
    check_at_start_changed = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("athina update")
        self.setModal(False)
        self.state = ""
        self.version = ""
        layout = QVBoxLayout(self)
        self.lbl_title = QLabel()
        set_label_role(self.lbl_title, "title")
        layout.addWidget(self.lbl_title)
        self.lbl_text = wrap_without_widening(QLabel())
        self.lbl_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_text)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        layout.addWidget(self.progress)
        self.lbl_doing = ElidedLabel()
        set_label_role(self.lbl_doing, "hint")
        layout.addWidget(self.lbl_doing)
        self.chk_at_start = QCheckBox("Check for updates when athina starts")
        set_label_role(self.chk_at_start, "hint")
        self.chk_at_start.toggled.connect(self.check_at_start_changed)
        layout.addWidget(self.chk_at_start)
        self.buttons = QDialogButtonBox()
        layout.addWidget(self.buttons)
        self.setFixedWidth(WIDTH)

    # ------------------------------------------------------------ states
    def show_checking(self) -> None:
        self._state("checking", "Checking for updates", "Asking PyPI for the newest athina…")
        self.progress.setRange(0, 0)
        self.progress.show()
        self._buttons(("Close", QDialogButtonBox.ButtonRole.RejectRole, self.close, False))

    def show_offer(
        self, version: str, current: str, *, installable: bool, check_at_start: bool
    ) -> None:
        self.version = str(version)
        if installable:
            text = (
                f"You have {current}. The update comes from PyPI and is kept in "
                "athina's own folder: nothing else on the computer changes. It "
                "takes effect when athina starts again."
            )
        else:
            text = (
                f"You have {current}. Update athina the way it was installed, "
                f"for example with {pip_command(version)} (in its environment)."
            )
        self._state("offer", f"athina {version}{' (experimental)' if is_experimental(version) else ''} is out", text)
        with signals_blocked(self.chk_at_start):
            self.chk_at_start.setChecked(bool(check_at_start))
        self.chk_at_start.show()
        buttons = [("What's new", QDialogButtonBox.ButtonRole.HelpRole, self.whats_new_requested.emit, False)]
        if installable:
            buttons.append(("Later", QDialogButtonBox.ButtonRole.RejectRole, self._later, False))
            buttons.append(("Update", QDialogButtonBox.ButtonRole.AcceptRole, self._update, True))
        else:
            buttons.append(("Close", QDialogButtonBox.ButtonRole.RejectRole, self._later, True))
        self._buttons(*buttons)

    def show_installing(self, version: str) -> None:
        self.version = str(version)
        self._state(
            "installing", f"Updating athina to {version}",
            f"Downloading and installing {version}… athina can be used meanwhile.",
        )
        self.progress.setRange(0, 0)
        self.progress.show()
        self.lbl_doing.setText("")
        self.lbl_doing.show()
        self._buttons(("Stop", QDialogButtonBox.ButtonRole.RejectRole, self.stop_requested.emit, False))

    def set_progress(self, doing: str, done: int, total: int) -> None:
        """What the install does now, and how far (total 0: no telling)."""
        if self.state != "installing":
            return
        self.lbl_doing.setText(doing)
        self.lbl_doing.setToolTip(doing)
        if total > 0:
            # Bytes may pass what a bar takes (2³¹): show per mille.
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(1000 * min(done, total) / total))
        else:
            self.progress.setRange(0, 0)

    def show_installed(self, version: str, current: str) -> None:
        self.version = str(version)
        self._state(
            "installed", f"athina {version} is installed",
            f"Restart athina to use it. Restart now asks to save the open "
            f"experiment first; Later keeps {current} until the next start.",
        )
        self._buttons(
            ("Later", QDialogButtonBox.ButtonRole.RejectRole, self.close, False),
            ("Restart now", QDialogButtonBox.ButtonRole.AcceptRole, self.restart_requested.emit, True),
        )

    def show_failed(self, version: str, message: str) -> None:
        self.version = str(version)
        self._state(
            "failed", f"athina {version} was not installed",
            "Nothing was changed: athina stays as it is. What pip said:",
        )
        self.lbl_doing.setText("")
        details = wrap_without_widening(QLabel(message))
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        set_label_role(details, "hint")
        details.setObjectName("updateDetails")
        self.layout().insertWidget(self.layout().indexOf(self.buttons), details)
        self._buttons(
            ("Close", QDialogButtonBox.ButtonRole.RejectRole, self.close, False),
            ("Try again", QDialogButtonBox.ButtonRole.AcceptRole, self._update, True),
        )

    def show_up_to_date(self, current: str, ahead: bool = False) -> None:
        """``ahead``: this one is newer than all that are offered, an
        experimental one for example when only stable ones are asked for."""
        experimental = ahead and is_experimental(current)
        self._state(
            "up to date", "athina is up to date",
            f"{current} is experimental. No stable version is newer yet." if experimental
            else f"{current} is the newest version.",
        )
        self._buttons(("Close", QDialogButtonBox.ButtonRole.AcceptRole, self.close, True))

    def show_check_failed(self, message: str) -> None:
        self._state("check failed", "No answer from PyPI", f"{message} Try again later.")
        self._buttons(
            ("Close", QDialogButtonBox.ButtonRole.RejectRole, self.close, False),
            ("Try again", QDialogButtonBox.ButtonRole.AcceptRole, self.retry_requested.emit, True),
        )

    def no_default_button(self) -> None:
        """Return presses none of the buttons (in the state shown now)."""
        for button in self.buttons.buttons():
            button.setAutoDefault(False)
            button.setDefault(False)

    def button(self, text: str) -> QPushButton | None:
        for button in self.buttons.buttons():
            if button.text() == text:
                return button
        return None

    # ----------------------------------------------------------- helpers
    def _state(self, state: str, title: str, text: str) -> None:
        self.state = state
        self.lbl_title.setText(title)
        self.lbl_text.setText(text)
        self.progress.hide()
        self.lbl_doing.hide()
        self.chk_at_start.hide()
        details = self.findChild(QLabel, "updateDetails")
        if details is not None:
            details.setParent(None)
            details.deleteLater()

    def _buttons(self, *entries) -> None:
        self.buttons.clear()
        for text, role, slot, primary in entries:
            button = self.buttons.addButton(text, role)
            button.setAutoDefault(primary)
            button.setDefault(primary)
            if primary:
                set_button_role(button, "primary")
            button.clicked.connect(lambda _checked=False, slot=slot: slot())
        self._fit_height()

    def _fit_height(self) -> None:
        """As tall as this state needs (states differ in height; the width
        stays)."""
        layout = self.layout()
        layout.invalidate()
        layout.activate()
        self.resize(WIDTH, layout.totalHeightForWidth(WIDTH) if layout.hasHeightForWidth()
                    else self.sizeHint().height())

    def _update(self) -> None:
        self.update_requested.emit(self.version)

    def _later(self) -> None:
        self.later_requested.emit(self.version)
        self.close()

