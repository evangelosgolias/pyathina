"""The macros in Window > Scripts: the user's own functions as commands (:mod:`pyathina.macros`).

An entry asks for the function's arguments (:mod:`pyathina.macro_windows`),
runs it once or for many files or datasets, one after the other, and tells what
became of each. MainWindow takes these methods from :class:`MacrosMixin`.
"""

from __future__ import annotations

import builtins
import keyword
import logging
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QEventLoop, QUrl
from PyQt6.QtGui import QAction, QDesktopServices
from PyQt6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox

from pyathina import command_search, file_formats, history_macro
from pyathina.background_run import interrupted_now_and_then
from pyathina.console_steps import Stopped, files_to_read
from pyathina.file_checks import is_folder
from pyathina.macro_windows import (
    HistoryContext,
    HistoryDialog,
    MacroContext,
    MacroDialog,
    MacroProgress,
    MacroResults,
    MacrosWindow,
    made_text,
    summary,
)
from pyathina.macros import (
    Dataset,
    MacroError,
    MacroFile,
    Outcome,
    arguments_of,
    label_of,
    macros_path,
    names_for,
    names_of_functions,
    run,
    told,
)
from pyathina.preferences import Preferences
from pyathina.ui_features import UserCommand, add_menu_entry, run_dialog
from pyathina.window_placement import show_remembered

logger = logging.getLogger("pyathina.app")
MACROS_MENU = "Window > Scripts"
PROGRESS_AFTER_S = 0.5  # a macro that is done sooner shows no window


class MacrosMixin:
    """The user's macros: their menu, their windows and their runs."""

    def _init_macros(self) -> None:
        self.macro_file = MacroFile(macros_path(), self._names_for_macros)
        self.macros_window: MacrosWindow | None = None
        self.macro_results_windows: list[MacroResults] = []
        self._macro_progress: MacroProgress | None = None  # while one runs
        # What the user gave last time in place of a default: (the default, the value).
        self._macro_values: dict[str, dict[str, tuple[object, object]]] = {}

    # ............................................................ the menu
    def _add_macro_entries(self, menu: QMenu) -> None:
        """My Macros and From History, then the macros themselves between two
        lines (one line while there are none)."""
        self.action_my_macros = add_menu_entry(menu, "My Macros…")
        self.action_my_macros.triggered.connect(lambda _on=False: self.show_macros_window())
        self.action_macro_from_history = add_menu_entry(menu, "From History…")
        self.action_macro_from_history.setToolTip("A macro with the steps that made a dataset")
        self.action_macro_from_history.triggered.connect(lambda _on=False: self.macro_from_history())
        menu.addSeparator()
        self._macro_entries: list[QAction] = []
        self._macro_entries_end = menu.addSeparator()
        menu.aboutToShow.connect(self._rebuild_macro_entries)
        self._rebuild_macro_entries()

    def _rebuild_macro_entries(self) -> None:
        """The macros as they are in the file now, without running it."""
        menu, end = self.scripts_menu, self._macro_entries_end
        for entry in self._macro_entries:
            menu.removeAction(entry)
            entry.deleteLater()
        self._macro_entries = []
        for macro in self.macro_file.macros():
            # (Without arguments it asks for nothing: it runs at once.)
            entry = add_menu_entry(menu, macro.name if macro.call.endswith("()") else f"{macro.name}…", end)
            entry.setToolTip(macro.text)
            entry.triggered.connect(lambda _on=False, name=macro.name: self.run_macro(name))
            self._macro_entries.append(entry)
        problem = self.macro_file.problem
        if problem is not None:
            place = f"line {problem.line}: " if problem.line else ""
            entry = add_menu_entry(menu, f"{self.macro_file.path.name} has a mistake, {place}{problem}", end)
            entry.triggered.connect(lambda _on=False, line=problem.line: self.show_macros_window(line))
            self._macro_entries.append(entry)
        end.setVisible(bool(self._macro_entries))

    def _macro_commands(self) -> list[UserCommand]:
        """The macros for Search Commands (⌘K)."""
        return [
            UserCommand(
                f"macro:{macro.name}", macro.name, lambda name=macro.name: self.run_macro(name), MACROS_MENU,
                place=MACROS_MENU,
                search=command_search.Entry(
                    (macro.name, macro.name.replace("_", " ")), MACROS_MENU, (macro.text,) if macro.text else ()
                ),
            )
            for macro in self.macro_file.macros()
        ]

    # ............................................................ the windows
    def show_macros_window(self, line: int | None = None) -> None:
        """My Macros, at a line of the file."""
        if self.macros_window is None:
            self.macros_window = MacrosWindow(
                self.macro_file, self._macro_command_names(), run=self.run_macro, show_file=self._show_in_file_manager,
                from_history=self.macro_from_history, parent=self,
            )
        else:
            self.macros_window.reload()
        show_remembered(self.macros_window, "my_macros", self, activate=True)
        if line:
            self.macros_window.go_to(line)

    def _show_in_file_manager(self, path: Path) -> None:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
            QMessageBox.information(self, "My Macros", f"The macros are in {path}.")

    def _macro_error(self, name: str, error: str, line: int | None) -> None:
        """A macro that cannot run, or did not: why, and the way to its line."""
        box = QMessageBox(QApplication.activeWindow() or self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(name)
        box.setText(f"{name} did not run to its end." if line else f"{name} did not run.")
        box.setInformativeText(f"Line {line}: {error}" if line else error)
        show = box.addButton(f"Show Line {line}", QMessageBox.ButtonRole.ActionRole) if line else None
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Ok))
        box.exec()
        box.deleteLater()  # once this has returned
        if show is not None and box.clickedButton() is show:
            self.show_macros_window(line)

    # ............................................................ for the macros
    def _names_for_macros(self) -> dict[str, object]:
        return names_for(self._console_window().console)

    def _macro_command_names(self) -> list[str]:
        return [name for name, value in self._names_for_macros().items() if callable(value) and name != "Wave"]

    def _macro_dataset(self, item, names: dict[str, str] | None = None) -> Dataset:
        """A dataset as the console writes it: ``w1``, or ``W('root:raw:w 1')``.
        ``names``: the short names of the current folder, where they are known."""
        console = self._console_window().console
        folder = self.experiment.current_folder_id
        if item.parent_id == folder:
            names = console.short_names(folder) if names is None else names
            short = names.get(item.name.casefold(), "")
            # (By its name alone where that means nothing else: a variable, a
            # macro, a function.)
            alone = short == item.name and not (
                dict.__contains__(console.locals, short) or console.macro_named(short) is not None or hasattr(builtins, short)
            )
            return Dataset(item.item_id, short if alone else f"W({item.name!r})", item.name, item.name)
        path = ":".join(part for part in self.experiment.item_path(item.item_id).split("/") if part)
        return Dataset(item.item_id, f"W({path!r})", path, item.name)

    def _macro_datasets(self) -> list[Dataset]:
        items = [item for item in self.experiment.items() if item.kind != "backup"]
        here = self.experiment.current_folder_id
        names = self._console_window().console.short_names(here)
        with self.macro_file.held():  # (it is asked for each of them whether a macro is called so)
            return [self._macro_dataset(item, names) for item in sorted(items, key=lambda item: item.parent_id != here)]

    def _macro_dataset_named(self, text: str) -> Dataset | None:
        item = self._console_window().console.find_wave(text)
        return self._macro_dataset(item) if item is not None else None

    def _macro_selection(self) -> list[str]:
        """The datasets selected in the Data Browser; else the front window's."""
        selected = list(self.workspace.selected_item_ids())
        if not selected and self.active_window_id:
            selected = [self.active_window_id]
        return selected

    def _macro_context(self) -> MacroContext:
        return MacroContext(
            datasets=self._macro_datasets,
            selected=self._macro_selection,
            dataset_named=self._macro_dataset_named,
            choose_files=lambda parent, name: QFileDialog.getOpenFileNames(
                parent, f"Files for {name}", "", file_formats.import_dialog_filter()
            )[0],
            choose_folder=lambda parent, name: QFileDialog.getExistingDirectory(parent, f"Folder for {name}"),
            to_console=self._macro_to_console,
            region=self._macro_region,
            text=self.macro_file.text,
        )

    def _macro_region(self) -> tuple[str, tuple[int, int, int, int]] | None:
        """The region drawn on the image in front, as Crop and Spectrum take it."""
        item, display = self._target_for_id(self.active_window_id or "")
        if item is None or display is None or item.stack is None or not display.viewer.has_roi():
            return None
        region = item.stack.physical_roi_to_pixel(display.viewer.get_roi_bounds())
        return (item.name, tuple(int(value) for value in region)) if region[2] and region[3] else None

    def _macro_to_console(self, text: str) -> None:
        window = self._console_window()
        self.show_python_console()
        window.put_python_command(text)

    # ............................................................ From History
    def macro_from_history(self) -> bool:
        """Write a macro from the steps of a dataset, the selected one to
        begin with, show it, and add it to My Macros. True when it was added."""
        if self._console_is_busy() or self._macro_progress is not None:
            return False
        parent = QApplication.activeWindow() or self
        if self.macro_file.unreadable:
            self.show_macros_window()
            return False
        items = [item for item in self.experiment.items() if item.kind != "backup" and history_macro.has_steps(item)]
        if not items:
            QMessageBox.information(
                parent, "From History",
                "No dataset of this experiment has steps yet. Work on one with the menus and panels, "
                "then athina can write the same steps as a macro.",
            )
            return False
        names = self._names_for_macros()
        words = history_macro.Words(
            {name.casefold(): name for name, value in names.items() if callable(value) and name != "Wave"},
            frozenset(names) | names_of_functions(self.macro_file.text()),
            {macro.name: self.macro_file.record(macro.name) for macro in self.macro_file.macros()},
        )
        ids = {item.item_id for item in items}
        chosen = next((item_id for item_id in self._macro_selection() if item_id in ids), items[-1].item_id)

        def write(item_id: str, name: str, from_files: bool) -> history_macro.Written:
            item = self.experiment.get(item_id)
            if item is None:
                raise history_macro.NothingToWrite("The dataset is no longer in the experiment.")
            return history_macro.written(
                self.experiment, item, words, name, from_files=from_files,
                order=Preferences.load(self.settings).interpolation_order,
            )

        def problem(name: str) -> str:
            if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
                return "A name has letters, digits and _, and begins with a letter."
            if name in words.macros or name in names_of_functions(self.macro_file.text()):  # (also while it has a mistake)
                return f"There is a macro {name} already."
            return f"{name} is a command of athina." if name.casefold() in words.commands or name in names else ""

        dialog = HistoryDialog(
            HistoryContext(
                list(zip((item.item_id for item in items), self.experiment.list_names(items))), chosen, write,
                self._check_history_macro, problem,
            ),
            self._macro_command_names(), parent,
        )
        if not run_dialog(dialog) or dialog.written is None:
            return False
        self.show_macros_window()
        self.macros_window.add_macro(dialog.written.name, dialog.written.text)
        self.statusBar().showMessage(f"Added the macro {dialog.written.name}.")
        return True

    def _check_history_macro(self, made: history_macro.Written, item_id: str) -> tuple[bool | None, str]:
        """Run the macro on what the dataset was made of, and compare. It is
        in a file of its own meanwhile, after the user's macros, which it may
        call."""
        item = self.experiment.get(item_id)
        if item is None:
            return None, "The dataset is no longer in the experiment."
        console = self._console_window().console
        problem = self.macro_file.problem
        if problem is not None:
            place = f" in line {problem.line}" if problem.line else ""
            return None, f"{self.macro_file.path.name} has a mistake{place}: correct it first."
        mine = f"{self.macro_file.text()}\n\n"
        with tempfile.TemporaryDirectory() as folder:
            file = MacroFile(Path(folder) / "macros.py", self._names_for_macros)
            file.write(mine + made.text)
            try:
                self._console_files_needed(files_to_read([path for one in made.given for path in one.files]))
                with self._macro_goes_on(made.name, 1, QApplication.activeWindow() or self, path=file.path) as progress:
                    with self.one_browser_refresh():
                        return history_macro.tried(
                            console, file, made, item, stopped=progress.stop.is_set, before=mine.count("\n"),
                            look=progress.look,
                        )
            except Stopped:
                return None, "Cancelled."
            except OSError as error:
                return None, told(error)

    # ............................................................ running
    def run_macro(self, name: str, *, given: dict[str, object] | None = None) -> bool:
        """Ask for the arguments of a macro and run it. ``given``: values in
        place of those of the last time. True when it ran."""
        if self._console_is_busy() or self._macro_progress is not None:
            return False
        parent = QApplication.activeWindow() or self
        mine = self.macros_window
        if mine is not None and not mine.save():  # the text that is seen is the one that runs
            self._macro_error(name, mine.lbl_state.text(), None)
            return False
        try:
            macro = self.macro_file.macro(name)
            with self._macro_goes_on(name, 1, parent):  # the file itself runs, once
                arguments = arguments_of(self.macro_file.function(name))
        except MacroError as error:
            self._macro_error(name, str(error), error.line)
            return False
        except Stopped:
            self.statusBar().showMessage(f"{name}: cancelled, nothing was changed.")
            return False
        runs: list[tuple[object, dict[str, object]]] = [(None, {})]
        if arguments:
            # A default that was changed in the file since is the one that counts.
            last = {
                argument.name: value for argument in arguments
                for default, value in [self._macro_values.get(name, {}).get(argument.name, (None, None))]
                if argument.name in self._macro_values.get(name, {}) and repr(default) == repr(argument.default)
            }
            before = {**last, **(given or {})}
            dialog = MacroDialog(macro, arguments, self._macro_context(), before, parent)
            wanted = run_dialog(dialog)
            if wanted or dialog.sent_to_console:
                # Files and datasets are chosen anew each time; the rest stays,
                # as far as it is not the default.
                self._macro_values[name] = {
                    argument.name: (argument.default, field.value())
                    for argument in arguments
                    if argument.kind not in ("file", "files", "dataset")
                    and not (field := dialog.fields[argument.name]).untouched
                }
            if not wanted:
                return False
            runs = dialog.runs()
        self._show_outcomes(name, self._run_macro(name, runs, parent), runs)
        return True

    def _run_macro(self, name: str, runs, parent=None) -> list[Outcome]:
        """Every run, one after the other, behind one window with Cancel."""
        console = self._console_window().console
        files = [  # (what is in a folder that is given: when Load reads it; it may be one to write to)
            path for _label, values in runs for value in values.values()
            for path in (value if isinstance(value, list) else [value])
            if isinstance(path, Path) and not is_folder(path)
        ]
        outcomes: list[Outcome] = []
        try:
            self._console_files_needed(files_to_read(files))
        except Stopped:
            return [Outcome(_label(label), error="Cancelled.", cancelled=True) for label, _values in runs]
        except OSError as error:
            return [Outcome(_label(label), error=told(error)) for label, _values in runs]
        with self._macro_goes_on(name, len(runs), parent) as progress:
            with self.one_browser_refresh(), self.macro_file.held():
                for number, (label, values) in enumerate(runs):
                    if len(runs) > 1:
                        progress.begin(number, _label(label))
                        progress.show()
                        # The window is drawn, and Cancel is heard; nothing else
                        # can be pressed while it is there.
                        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
                    if progress.stop.is_set():
                        outcomes.append(Outcome(_label(label), error="Cancelled before its turn.", cancelled=True))
                        continue
                    outcomes.append(run(console, self.macro_file, name, values, label, stopped=progress.stop.is_set))
                    logger.info("Macro %s for %s: %s", name, outcomes[-1].label or "-", outcomes[-1].error or "done")
        made = [item_id for outcome in outcomes for item_id in outcome.made]
        if made:
            self._show_browser_if_alone()
            self.workspace.select_datasets(made)
        return outcomes

    @contextmanager
    def _macro_goes_on(self, name: str, runs: int, parent=None, *, path: Path | None = None):
        """While code of the user's file (or of ``path``) runs: its window with
        Cancel, which shows once it takes a moment and is heard in the middle
        of a loop."""
        # (A child of the main window: a macro can close the one in front, with
        # KillWaves(stack), and the progress window went with it.)
        progress = self._macro_progress = MacroProgress(name, runs, self)
        begun = monotonic()

        def look() -> None:
            if not progress.isVisible():
                if monotonic() - begun < PROGRESS_AFTER_S:
                    return  # (nothing is handled before it is there: it blocks the other windows)
                progress.show()
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            if progress.stop.is_set():
                raise Stopped()

        progress.look = look
        self._chunk_runs += 1  # autosave and closing athina wait, as for All chunks
        try:
            with interrupted_now_and_then(str(path or self.macro_file.path), look):
                yield progress
        finally:
            self._chunk_runs -= 1
            self._macro_progress = None
            progress.finish()

    def _show_outcomes(self, name: str, outcomes: list[Outcome], runs) -> None:
        """What became of it: one run that went well in the status bar, one
        that did not in a message, more of them in a list."""
        outcome = outcomes[0]
        printed = [line for line in outcome.said.splitlines() if line.strip()]
        # More than the status bar can say is in the list.
        more = outcome.done and (
            len(printed) > 1 or outcome.value and outcome.names or any(line.startswith(("Warning:", "Left out:")) for line in printed)
        )
        if len(outcomes) == 1 and not more:
            if outcome.cancelled:
                self.statusBar().showMessage(f"{name}: cancelled, nothing was changed.")
            elif outcome.error:
                self.statusBar().showMessage(f"{name}: not done, nothing was changed.")
                self._macro_error(
                    name, f"{outcome.error} {outcome.advice}".strip(), None if outcome.refused else outcome.line
                )
            else:
                self.statusBar().showMessage(f"{name}: {made_text(outcome)}" + (f" ({printed[-1]})" if printed else ""))
            return
        self.statusBar().showMessage(f"{name}: {summary(outcomes) if len(outcomes) > 1 else made_text(outcome)}")
        self.macro_results_windows[:] = [window for window in self.macro_results_windows if window.isVisible()]
        window = MacroResults(
            name, outcomes,
            show_dataset=self.display_experiment_item,
            show_line=self.show_macros_window,
            again=lambda left: self._run_again(name, left, outcomes, runs),
            parent=self,
        )
        self.macro_results_windows.append(window)
        window.show()

    def _run_again(self, name: str, left: list[Outcome], outcomes: list[Outcome], runs) -> bool:
        """The runs that were left out, asked for once more: their files or
        datasets are in the window, and what the user had changed (the rest is
        as the file has it now). True when they ran."""
        def chosen(value) -> bool:
            value = value[0] if isinstance(value, list) and value else value
            return isinstance(value, (Dataset, Path))

        again = [
            {key: value for key, value in values.items() if chosen(value)}
            for outcome, (_label, values) in zip(outcomes, runs) if any(outcome is one for one in left)
        ]
        if not again:
            return False
        given = dict(again[0])
        for key, value in again[0].items():
            each = [values[key] for values in again]
            if any(one is not value for one in each):
                given[key] = each
        return self.run_macro(name, given=given)


def _label(label) -> str:
    return label_of(label) if label is not None else ""
