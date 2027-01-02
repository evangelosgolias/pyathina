"""The consoles in the main window: the Python console with its Igor mode, the
Make/Edit data dialogs that run in it, the Jupyter kernel; and showing in the
windows what a command changed. MainWindow takes these methods from
:class:`ConsolesMixin`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.analysis import get_analysis_metadata, history_in, moves_undone
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.cloud_files import online_only_files
from pyathina.console_steps import Stopped
from pyathina.experiment import ExperimentItem
from pyathina.profileviewer import SavedProfileWindow
from pyathina.scripting import image_axes_change
from pyathina.scripting_ui import BUSY, PythonConsoleWindow
from pyathina.ui_features import run_dialog
from pyathina.waves_dialogs import DIALOGS as WAVE_DIALOGS, WavesContext
from pyathina.window_placement import show_remembered

# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")


class ConsolesMixin:
    """The Python and Igor consoles, the Make/Edit data dialogs and Jupyter."""

    def _rebind_script_session(self) -> None:
        self.script_session.experiment = self.experiment
        # Backups kept for an Undo of the experiment before (no longer possible).
        self.script_session._removed_backups.clear()
        self._take_backup_state()
        self._own_drawings_before.clear()
        self.script_session.project_path = self.project_path
        if self.python_console_window is not None:
            # Undo there would bring waves of the experiment before into this one.
            self.python_console_window.console.forget_undo()

    def _on_script_dataset_changed(
        self,
        item: ExperimentItem | None,
    ) -> None:
        self._mark_experiment_dirty("script_dataset_changed")
        removed = item is not None and self.experiment.get(item.item_id) is None
        # Taken first: a notebook, on its own thread, may change the axes
        # again while the windows follow this change.
        change = self.script_session.axes_before.pop(item.item_id, None) if item is not None else None
        scales = self.script_session.scales_before.pop(item.item_id, None) if item is not None else None
        steps = self.script_session.steps_before.pop(item.item_id, []) if item is not None else []
        if removed:
            # Killed from the console: close its windows.
            for window in self._stack_displays_for_item(item.item_id):
                window.close()
            for viewer in self._saved_profile_viewers_for_item(item.item_id):
                viewer.close()
            # The Slice viewer stayed open on data that were gone.
            self._close_tool_windows_for_item(item.item_id)
            metadata = get_analysis_metadata(item)
            if metadata is not None:  # a saved profile: its image forgets it
                self._refresh_profile_overview_for_metadata(metadata)
        elif item is not None:
            if item.item_id in self.script_session.renamed:
                self.script_session.renamed.discard(item.item_id)
                self._show_new_name(item)
            self._script_image_to_new_axes(item, change, scales, steps)
        self._refresh_browser(
            select_id=item.item_id if item is not None and not removed else None
        )
        if item is not None:
            self.statusBar().show_here(
                f"Console removed {item.name}" if removed
                else f"Console updated {item.name}{self._marks_off_note(item.item_id)}"
            )

    def _script_image_to_new_axes(self, item: ExperimentItem, change: tuple | None, scales: int | None = None, steps: Sequence = ()) -> None:
        """The console or a script changed ``item``: its windows show it.
        When its x, y or z values changed on the same pixels (``change``, as
        the session recorded it; SetScale; the
        session moved the image's own drawing), what the windows hold and
        its saved profiles' geometry move too, as after Data > Change Scaling…;
        with other rows or columns a window's own text, shapes and marks
        have no place any more. After Undo the profiles' geometry goes back
        through all since ``scales`` (the session's scales_before) instead;
        ``steps``: the history of the image before it."""
        stack = item.full_stack
        undone = [] if scales is None else self.experiment.scales_followed.get(item.item_id, [])[scales:]
        if scales is not None and stack is not None:
            self._saved_geometry_back(item, undone)
            self._bent_marks_off(item, steps)
        windows = self._stack_displays_for_item(item.item_id)
        if windows and stack is not None:
            moves_undone(
                self.experiment, item.item_id, windows[0].stack.data_array.attrs, stack.data_array.attrs
            )
        if change is None and windows and stack is not None:
            # Undo in the console puts the old image back as it was (a window
            # shows one chunk of a 4D dataset).
            change = image_axes_change(windows[0].stack, item.stack)
        if change is None:
            self._refresh_views_of_item(item)
            if scales is not None:
                self._own_drawings_back(item)
            return
        old_axes, new_axes = change
        if new_axes is None:
            if scales is None:
                self._keep_own_drawings(item)
            self._drawing_lost_its_place(item.item_id, None)
            if undone:
                # A line gave it a scale and another size (Bin w, 2; SetScale …).
                self._windows_to_new_axes(item, old_axes[:2], self._axes_back(old_axes[:2], undone))
            else:
                self._refresh_views_of_item(item)
        else:
            if scales is None:
                self._rescale_saved_geometry(item.item_id, old_axes, new_axes, stack)
            self._windows_to_new_axes(item, old_axes[:2], new_axes[:2])
        if scales is not None:
            self._own_drawings_back(item)

    def _keep_own_drawings(self, item: ExperimentItem) -> None:
        """A console step takes what is drawn off the windows of an image that
        draw apart: kept for Undo, with the history and the axes of the image
        as they still show it."""
        windows = self._stack_displays_for_item(item.item_id)
        if windows:
            before = windows[0].stack
            history = history_in(before.data_array.attrs)
            self._own_drawings_before[item.item_id] = [
                # (Not those of steps undone, or restored, since.)
                *(kept for kept in self._own_drawings_before.get(item.item_id, []) if kept[0][: len(history)] != history),
                (
                    history,
                    self._stack_xy_values(before),
                    {
                        self._display_key_for_window(window): window.drawing_records()
                        for window in windows if window.own_drawing
                    },
                ),
            ]

    def _own_drawings_back(self, item: ExperimentItem) -> None:
        """Undo in the console: the image is as before its last line, and a
        window that draws apart has what the line took off it again."""
        history = history_in(item.full_stack.data_array.attrs) if item.full_stack is not None else []
        kept = self._own_drawings_before.pop(item.item_id, [])
        undone = [one for one in kept if one[0][: len(history)] == history]
        self._own_drawings_before[item.item_id] = kept[: len(kept) - len(undone)]
        for _history, axes, drawings in undone[:1]:
            for window in self._stack_displays_for_item(item.item_id):
                records = drawings.get(self._display_key_for_window(window))
                if records and window.own_drawing is not None:
                    window.use_own_drawing(records)
                    window.rescale_own_drawing(axes, self._stack_xy_values(item.full_stack))

    def toggle_python_console(self) -> None:
        """Show the Python console, or close it when it is already open."""
        window = self.python_console_window
        if window is not None and window.isVisible():
            window.close()
            return
        self.show_python_console()

    # ---------------------------- the Make/Edit data dialogs (Data)
    def _console_window(self) -> PythonConsoleWindow:
        """The console window, made (not shown) when needed: the Waves
        dialogs run their commands in its Igor console."""
        if self.python_console_window is None:
            self.python_console_window = PythonConsoleWindow(self.script_session, self)
            self.python_console_window.around_line = self.one_browser_refresh
            self.python_console_window.console.macro_file = self.macro_file
            self.python_console_window.console.macro_goes_on = self._macro_goes_on
            self.macro_file.forget()  # its functions had the commands of the console before
        return self.python_console_window

    def _waves_context(self) -> WavesContext:
        window = self._console_window()
        return WavesContext(
            experiment=self.experiment,
            runtime=window.console.igor,
            run=self._run_waves_command,
            to_console=self._waves_command_to_console,
            help=self._waves_help,
            selected_ids=lambda: list(self.workspace.selected_item_ids()),
        )

    def _run_waves_command(self, text: str) -> str | None:
        """Run a Waves dialog's command in the Igor console; its error
        (Igor's message), or None."""
        captured = self._console_window().run_igor_command(text)
        errors = [
            line[len("error:"):].strip()
            for line in captured.splitlines()
            if line.startswith("error:")
        ]
        if errors:
            return "\n".join(errors)
        self.statusBar().showMessage(f"Ran {text}")
        return None

    def _waves_command_to_console(self, text: str) -> None:
        window = self._console_window()
        self.show_python_console()
        window.put_igor_command(text)

    def _waves_help(self, term: str) -> None:
        window = self._console_window()
        self.show_python_console()
        window.show_guide_for(term)

    def open_waves_dialog(self, key: str) -> bool:
        """The Make/Edit data tab: open the dialog of Igor's Data-menu operation
        ``key`` (waves_dialogs.DIALOGS), or athina's scaling dialog for
        Change scaling…. True when it was accepted."""
        if key == "scaling":
            # That of the graph in front (a menu entry); else the wave the
            # tab's line names: the first selected, else the active window's.
            front = self._front_window()
            item = self._item_of_image_in_front()
            if isinstance(front, SavedProfileWindow):
                item = self.experiment.get(front.item_id)
            if item is None:
                selected = list(self.workspace.selected_item_ids())
                item = self.experiment.get(selected[0] if selected else self.active_window_id or "")
            if item is None:
                QMessageBox.information(
                    self,
                    "Change scaling",
                    "Select a wave (dataset) in the Data Browser, or bring its "
                    "window to the front, first.",
                )
                return False
            self.set_item_scaling(item.item_id)
            return True
        dialog_class = WAVE_DIALOGS.get(str(key))
        if dialog_class is None:
            return False
        return run_dialog(dialog_class(self._waves_context(), self))

    def _update_waves_target(self, *_args) -> None:
        """The Make/Edit data tab's line: the current data folder and the waves
        selected in the Data Browser."""
        processing = getattr(self, "processing", None)
        if processing is None or not hasattr(processing, "set_waves_target"):
            return
        folder = self.experiment.folder_path(self.experiment.current_folder_id) or "root"
        folder_text = ":".join(part for part in folder.split("/") if part) + ":"
        names = [
            item.name
            for item in (self.experiment.get(i) for i in self.workspace.selected_item_ids())
            if item is not None
        ]
        text = f"Data folder: {folder_text}"
        if names:
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            text += f"  ·  selected: {shown}"
        processing.set_waves_target(text)

    # ------------------------------------------ long work of a command
    def _console_long_work(self, text: str, work):
        """``work(progress)`` of a console command in a worker thread, behind a
        window with Cancel once it takes a moment: athina stood still during
        it. (A cell of a notebook has a thread of its own: it is done there.)"""
        if QThread.currentThread() is not self.thread():
            return work(lambda _done, _total: None)
        dialog = self._macro_progress  # of the macro this command is in
        own = dialog is None
        if own:
            dialog = WorkProgressDialog(text, 0, QApplication.activeWindow() or self)
            dialog.setWindowTitle("athina console")
        else:
            dialog.step(text)
        self._chunk_runs += 1  # autosave and closing athina wait, as for All chunks
        try:
            return run_with_progress(
                work, dialog, lambda _done, _total: Stopped(), only_reads=getattr(work, "only_reads", False),
            )
        finally:
            self._chunk_runs -= 1
            if own:
                dialog.finish()

    def _console_files_needed(self, paths) -> None:
        """Those of the files that a cloud drive keeps online only are
        downloaded first, behind a window with Cancel."""
        if QThread.currentThread() is not self.thread():
            return  # a notebook's: read there, which brings them
        paths = list(paths)
        parent = QApplication.activeWindow() or self
        brought = self._download_with_dialog(paths, "athina console", parent)
        if brought is None:
            raise Stopped()
        if not brought:
            raise OSError(f"{online_only_files(paths)[0].name} is not on this computer: it could not be downloaded.")

    # ------------------------------------ the console window and Jupyter
    def _console_is_busy(self) -> bool:
        """Say so while a cell runs in the console, before its experiment is
        replaced or athina quits: it went on without its window (one with
        plt.pause lets the windows go on), and athina could not end."""
        window = self.python_console_window
        if window is None or not window.busy:
            return False
        QMessageBox.information(self, "athina console", BUSY)
        return True

    def show_python_console(self) -> None:
        show_remembered(
            self._console_window(),
            "python_console",
            self,
            activate=True,
        )

    def start_jupyter_kernel(self) -> None:
        try:
            connection_file = self.jupyter_kernel.start()
        except Exception as exc:
            logger.exception("Jupyter kernel start failed")
            QMessageBox.information(
                self,
                "Jupyter support",
                str(exc),
            )
            return
        self.action_start_jupyter.setEnabled(False)
        self.action_copy_jupyter_command.setEnabled(True)
        self.action_stop_jupyter.setEnabled(True)
        QApplication.clipboard().setText(
            self.jupyter_kernel.connection_command()
        )
        QMessageBox.information(
            self,
            "Jupyter kernel started",
            (
                f"Connection file:\n{connection_file}\n\n"
                "A jupyter console connection command has been copied "
                "to the clipboard. The live namespace contains session, "
                "data, np, and xr."
            ),
        )

    def copy_jupyter_connection_command(self) -> None:
        try:
            command = self.jupyter_kernel.connection_command()
        except RuntimeError as exc:
            QMessageBox.information(self, "Jupyter support", str(exc))
            return
        QApplication.clipboard().setText(command)
        self.statusBar().showMessage(
            "Copied Jupyter connection command"
        )

    def stop_jupyter_kernel(self) -> None:
        ended = self.jupyter_kernel.stop()
        self.action_start_jupyter.setEnabled(True)
        self.action_copy_jupyter_command.setEnabled(False)
        self.action_stop_jupyter.setEnabled(False)
        self.statusBar().showMessage(
            "Stopped Jupyter kernel"
            if ended
            else "The Jupyter kernel stops when its running command has ended"
        )
