"""Help > Report a Problem…, and Report… in the message of an unexpected
error: two questions, and what athina knows (its version, the system, the last
error), as an e-mail in the user's mail program. athina sends nothing itself,
and leaves the names of folders and files out."""

from __future__ import annotations

import platform
from urllib.parse import quote

from PyQt6.QtCore import QT_VERSION_STR, QSysInfo, Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QFontDatabase
from PyQt6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from pyathina import __version__, diagnostics
from pyathina.plain_text import plain_label
from pyathina.theme import set_label_role
from pyathina.ui_features import keys_wait, run_dialog

ADDRESS = "evangelos.golias@gmail.com"
# Mail programs on Windows get no more than about 2000 letters of a link.
LONGEST_LINK = 1900


def what_athina_knows() -> str:
    """The version, the system and the last error since athina started."""
    system = f"{QSysInfo.prettyProductName()} ({QSysInfo.currentCpuArchitecture()})"
    lines = [f"athina {__version__}, {system}, Python {platform.python_version()}, Qt {QT_VERSION_STR}"]
    return "\n".join([*lines, diagnostics.last_error()]).strip()


def mail_link(body: str) -> QUrl:
    subject = quote(f"athina {__version__}: a problem")
    text = quote(body.replace("\n", "\r\n"), safe="", errors="replace")
    return QUrl.fromEncoded(f"mailto:{ADDRESS}?subject={subject}&body={text}".encode())


class ReportDialog(QDialog):
    DID, HAPPENED = "What did you do?", "What happened, and what did you expect?"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Report a Problem")
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        self.edit_did = self._field(layout, self.DID, 50)
        self.edit_happened = self._field(layout, self.HAPPENED, 50)
        self.edit_known = self._field(layout, "athina adds this (it may name a dataset; you can change it):", 110)
        self.edit_known.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.edit_known.setPlainText(what_athina_knows())
        self.lbl_note = plain_label(
            f"Your mail program opens with this text, to {ADDRESS}. Please add a screenshot there if it helps."
        )
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        set_label_role(self.lbl_note, "hint")
        layout.addWidget(self.lbl_note)
        self.btn_copy, self.btn_close, self.btn_send = (QPushButton(text) for text in ("Copy Text", "Cancel", "Send E-mail"))
        self.btn_send.setDefault(True)
        row = QHBoxLayout()
        row.addWidget(self.btn_copy)
        row.addStretch(1)
        row.addWidget(self.btn_close)
        row.addWidget(self.btn_send)
        layout.addLayout(row)
        self.setMinimumWidth(max(520, layout.minimumSize().width()))
        self.resize(560, max(430, layout.minimumHeightForWidth(560)))  # (large letters need more)
        self.btn_copy.clicked.connect(self.copy_text)
        self.btn_close.clicked.connect(self.reject)
        self.btn_send.clicked.connect(self.send)

    @staticmethod
    def _field(layout: QVBoxLayout, title: str, height: int) -> QPlainTextEdit:
        edit = QPlainTextEdit()
        edit.setMinimumHeight(height)
        edit.setTabChangesFocus(True)
        edit.setAccessibleName(title)
        label = plain_label(title)
        label.setBuddy(edit)
        layout.addWidget(label)
        layout.addWidget(edit, height)
        return edit

    def text(self) -> str:
        parts = (
            (self.DID, self.edit_did), (self.HAPPENED, self.edit_happened), ("From athina:", self.edit_known),
        )
        return "\n\n".join(f"{title}\n{edit.toPlainText().strip()}" for title, edit in parts) + "\n"

    def copy_text(self) -> None:
        QApplication.clipboard().setText(self.text())
        self.lbl_note.setText(f"Copied. Paste it into an e-mail to {ADDRESS}.")

    def send(self) -> None:
        """Hand the text to the mail program. The window stays: whether an
        e-mail opened, only the user sees."""
        link = mail_link(self.text())
        too_long = len(link.toEncoded()) > LONGEST_LINK
        if too_long:
            QApplication.clipboard().setText(self.text())
            link = mail_link("Please paste the report here: athina has copied it.\n")
        opened = QDesktopServices.openUrl(link)
        self.btn_close.setText("Close")
        if not opened:
            self.lbl_note.setText(f"No mail program opened. Copy the text and send it to {ADDRESS}.")
        elif too_long:
            self.lbl_note.setText("The report is long, so it was copied: paste it into the e-mail that opened, and send it there.")
        else:
            self.lbl_note.setText(f"Send the e-mail that opened. If none did, copy the text and send it to {ADDRESS}.")


def tell_of_error(what: str) -> None:
    """The message of an unexpected error, which can be reported."""
    box = QMessageBox(
        QMessageBox.Icon.Critical, "Unexpected error", f"Something went wrong in athina.\n\n{what}",
        QMessageBox.StandardButton.Ok,
    )
    report = box.addButton("Report…", QMessageBox.ButtonRole.ActionRole)
    box.setDefaultButton(QMessageBox.StandardButton.Ok)
    box.setEscapeButton(QMessageBox.StandardButton.Ok)
    with keys_wait():  # it comes at any moment, also at the end of background work
        box.exec()
    wanted = box.clickedButton() is report
    box.deleteLater()
    if wanted:
        run_dialog(ReportDialog())
