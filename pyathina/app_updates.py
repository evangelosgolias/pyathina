"""Updates in the main window: the check at start (Preferences > General),
Help > Check for Updates…, the install in the standalone app (in the
background, listed in Background Tasks) and Restart now (see
:mod:`pyathina.updates`)."""

from __future__ import annotations

import os
from dataclasses import replace

from PyQt6.QtCore import QProcess, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import updates
from pyathina.preferences import Preferences
from pyathina.ui_features import UserCommand, keys_wait
from pyathina.update_window import UpdateWindow

TASK_ID = "athina_update"


class UpdatesMixin:
    """The updates of :class:`pyathina.app.MainWindow`."""

    def _init_updates(self) -> None:
        self.update_window: UpdateWindow | None = None
        self._update_check: updates.UpdateCheck | None = None
        self._update_check_manual = False
        self._update_install: updates.UpdateInstall | None = None
        self._restart_after_close = False

    def _update_commands(self) -> list[UserCommand]:
        return [
            UserCommand(
                "check_updates",
                "Check for athina updates (PyPI)",
                self.check_for_updates,
                "Help",
            ),
        ]

    def _ensure_update_window(self) -> UpdateWindow:
        if self.update_window is None:
            window = UpdateWindow(self)
            window.update_requested.connect(self.install_update)
            window.later_requested.connect(self._update_later)
            window.stop_requested.connect(self._stop_update)
            window.restart_requested.connect(self.restart_athina)
            window.whats_new_requested.connect(self.open_whats_new)
            window.retry_requested.connect(self.check_for_updates)
            window.check_at_start_changed.connect(self._set_check_updates_at_start)
            self.update_window = window
        return self.update_window

    def _show_update_window(self, *, asked: bool = False) -> UpdateWindow:
        """Show it; to the keyboard only when the user asked for it just now
        (``asked``). Else it comes by itself, at start or when an install has
        ended, while the user types somewhere: the rest of the words went to
        it, and Return was Restart now."""
        window = self._ensure_update_window()
        by_itself = not asked and not window.isActiveWindow()
        window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, by_itself)
        if not window.isVisible():
            window.adjustSize()
            frame = self.frameGeometry()
            window.move(
                frame.center().x() - window.width() // 2,
                frame.top() + max(40, (frame.height() - window.height()) // 3),
            )
        window.show()
        if by_itself:
            window.no_default_button()  # after show(), where Qt makes one
        if not by_itself or QApplication.activeWindow() is not None:
            window.raise_()  # on the Mac this fetches athina from behind other programs
        if asked:
            window.activateWindow()
        return window

    # ------------------------------------------------------------ check
    def check_for_updates(self) -> None:
        """Help > Check for Updates…: ask PyPI now and say what it answers."""
        if self._update_install is not None:  # installing: show how far
            self._show_update_window(asked=True)
            return
        self._ensure_update_window().show_checking()
        self._show_update_window(asked=True)
        self._start_update_check(manual=True)

    @keys_wait()
    def check_for_updates_at_start(self) -> None:
        """At start (unless turned off): offer a newer release, if any."""
        failure = updates.update_failure()
        # Said once: an athina this one starts (Restart now) is not about it.
        os.environ.pop(updates.UPDATE_FAILED_ENV, None)
        if failure:
            QMessageBox.warning(
                self, "athina update",
                "The update installed earlier did not start, so athina "
                f"{updates.current_version()} started instead:\n{failure}\n\n"
                "Help > Check for Updates… installs it again.",
            )
        if os.environ.get(updates.NO_CHECK_ENV):
            return
        if not Preferences.load(self.settings).check_updates:
            return
        self._start_update_check(manual=False)

    def _start_update_check(self, *, manual: bool) -> None:
        self._update_check_manual = self._update_check_manual or manual
        if self._update_check is not None:  # one is on its way
            return
        experimental = Preferences.load(self.settings).update_channel == updates.EXPERIMENTAL
        check = updates.UpdateCheck(self, experimental=experimental)
        check.finished.connect(self._update_check_done)
        self._update_check = check
        check.start()

    def _update_check_done(self, version, error: str) -> None:
        check, self._update_check = self._update_check, None
        if check is not None:
            check.deleteLater()
        manual, self._update_check_manual = self._update_check_manual, False
        current = updates.current_version()
        if self._update_install is not None:
            return  # an install runs: its window says how far
        if version is None:
            if manual:
                self._ensure_update_window().show_check_failed(error)
                self._show_update_window()
            return
        if not updates.is_newer(version, current):
            if manual:
                self._ensure_update_window().show_up_to_date(current, updates.is_newer(current, version))
                self._show_update_window()
            return
        installable = updates.can_install()
        if installable and updates.installed_update() == version:
            # Installed already (athina was not started again since).
            self._ensure_update_window().show_installed(version, current)
            self._show_update_window()
            return
        if not manual and updates.later_recently(self.settings, version):
            return
        self._ensure_update_window().show_offer(
            version, current, installable=installable,
            check_at_start=Preferences.load(self.settings).check_updates,
        )
        self._show_update_window()

    def _update_later(self, version: str) -> None:
        updates.remember_later(self.settings, version)

    def _set_check_updates_at_start(self, on: bool) -> None:
        preferences = Preferences.load(self.settings)
        if preferences.check_updates != bool(on):
            replace(preferences, check_updates=bool(on)).save(self.settings)

    # ---------------------------------------------------------- install
    def install_update(self, version: str) -> None:
        """Download and install ``version`` in the background (the
        standalone app); its window says how far."""
        if self._update_install is not None or not updates.can_install():
            return
        version = str(version)
        label = f"Updating athina to {version}"
        install = updates.UpdateInstall(version, self)
        install.progress.connect(self._update_progress)
        install.finished.connect(self._update_installed)
        self._update_install = install
        window = self._ensure_update_window()
        window.show_installing(version)
        self._show_update_window(asked=True)
        self.task_center.update_task(TASK_ID, label, 0, 100)
        install.start()

    def _update_progress(self, doing: str, done: int, total: int) -> None:
        install = self._update_install
        if install is None:
            return
        if self.update_window is not None:
            self.update_window.set_progress(doing, done, total)
        percent = int(100 * min(done, total) / total) if total > 0 else 0
        self.task_center.update_task(TASK_ID, f"Updating athina to {install.version}", percent, 100)

    def _update_installed(self, ok: bool, message: str) -> None:
        install, self._update_install = self._update_install, None
        if install is None:
            return
        install.deleteLater()
        version, label = install.version, f"Updating athina to {install.version}"
        window = self._ensure_update_window()
        if ok:
            self.task_center.update_task(TASK_ID, label, 1, 1, state="finished")
            window.show_installed(version, updates.current_version())
        elif install.stopped:
            self.task_center.update_task(TASK_ID, f"{label}: stopped", 1, 1, state="cancelled")
            window.show_offer(
                version, updates.current_version(), installable=True,
                check_at_start=Preferences.load(self.settings).check_updates,
            )
        else:
            self.task_center.update_task(TASK_ID, label, 0, 1, state="failed")
            window.show_failed(version, message)
        self._show_update_window()

    def _stop_update(self) -> None:
        if self._update_install is not None:
            self._update_install.stop()

    # ---------------------------------------------------------- restart
    def restart_athina(self) -> None:
        """Close athina (asking to save the open experiment first) and
        start it again: the update installed starts."""
        if updates.restart_command() is None:
            QMessageBox.information(
                self, "athina update", "Quit athina and start it again to use the update."
            )
            return
        self._restart_after_close = True
        if not self._close_for_good():
            self._restart_after_close = False  # the user kept athina open

    def _updates_on_close(self) -> None:
        """At the end of an accepted close: stop an install that runs (its
        half-made folder is removed later), and start athina again once this
        one has quit if Restart now asked for it."""
        if self._update_install is not None:
            self._update_install.stop()
        if not self._restart_after_close:
            return
        app = QApplication.instance()
        app.aboutToQuit.connect(self._start_again_after_quit)
        QTimer.singleShot(0, app.quit)  # windows left open must not keep it running

    def _start_again_after_quit(self) -> None:
        command = updates.restart_command()
        if command is not None:
            QProcess.startDetached(*command)
