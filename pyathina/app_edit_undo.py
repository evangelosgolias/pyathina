"""Edit > Undo and Redo act on the window in front.

The entries name what they undo (Undo Move, Redo Drawing) and take the same
step as the window's own ⌘Z and ⇧⌘Z:

* a text field with the keyboard focus: the typing;
* the drawing tools of an image (their panel, or the image while they are
  open): the drawing;
* an image or its Arrow map dialog after Copy to drawing layer: the copy,
  while it is the image's last step (then the views again);
* Peak fitting, XMCD sum rules and a figure: their own steps;
* a profile window after Process ▾ > Calibrate energy…: the calibration,
  while it is the window's last step (then the views again);
* an image or graph: the previous view (no Redo);
* the Data Browser: the last move (no Redo).

On macOS the menu holds ⌘Z and ⇧⌘Z for every window. Text fields, images,
graphs and the drawing panel take the keys before the menu does; the other
windows get them through these entries (before, with a move waiting to be
undone, ⌘Z in Peak fitting or the sum rules undid the move). So the
entries stay enabled while the menu is closed, and show what they would do
only while it is open.

MainWindow takes these methods from :class:`EditUndoMixin`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6 import sip
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
)

from pyathina.arrow_map import ArrowMapDialog
from pyathina.drawing_palette import DrawingPalette
from pyathina.figure_window import FigureWindow
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.plot_marquee import controller_for_window
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.ui_features import add_menu_entry
from pyathina.workspace import StackDisplayWindow


def _never() -> bool:
    return False


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class UndoTarget:
    """What Undo and Redo act on; ``name`` completes the entries' text
    (``redo_name`` Redo's, when it makes another kind of step)."""

    name: str
    can_undo: Callable[[], bool]
    undo: Callable[[], object]
    can_redo: Callable[[], bool] = _never
    redo: Callable[[], object] = _nothing
    redo_name: str = ""


def text_target(widget) -> UndoTarget | None:
    """The typing in a text field, a number box or an editable list."""
    if isinstance(widget, QComboBox):
        widget = widget.lineEdit() if widget.isEditable() else None
    elif isinstance(widget, QAbstractSpinBox):
        widget = widget.findChild(QLineEdit)
    if isinstance(widget, QLineEdit) and not widget.isReadOnly():
        return UndoTarget(
            "Typing", widget.isUndoAvailable, widget.undo,
            widget.isRedoAvailable, widget.redo,
        )
    if isinstance(widget, (QTextEdit, QPlainTextEdit)) and not widget.isReadOnly():
        document = widget.document()
        return UndoTarget(
            "Typing", document.isUndoAvailable, widget.undo,
            document.isRedoAvailable, widget.redo,
        )
    return None


class EditUndoMixin:
    """Edit > Undo and Redo of MainWindow (``self`` is the main window)."""

    def _create_undo_entries(self) -> None:
        menu = self.edit_menu
        self.action_undo = add_menu_entry(menu, "Undo")
        self.action_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.action_undo.triggered.connect(self.edit_undo)
        self.action_redo = add_menu_entry(menu, "Redo")
        self.action_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.action_redo.triggered.connect(self.edit_redo)
        menu.aboutToShow.connect(self._show_undo_entries)
        menu.aboutToHide.connect(self._free_undo_keys)

    def _show_undo_entries(self) -> None:
        """While the menu is open: what Undo and Redo would do, greyed out
        when nothing."""
        target = self._undo_target()
        for action, verb, available, name in (
            (
                self.action_undo, "Undo",
                target is not None and target.can_undo(),
                target.name if target is not None else "",
            ),
            (
                self.action_redo, "Redo",
                target is not None and target.can_redo(),
                (target.redo_name or target.name) if target is not None else "",
            ),
        ):
            action.setText(f"{verb} {name}" if available else verb)
            action.setEnabled(bool(available))

    def _free_undo_keys(self) -> None:
        """Closed, the entries take ⌘Z and ⇧⌘Z for any window again."""
        self.action_undo.setEnabled(True)
        self.action_redo.setEnabled(True)

    def edit_undo(self) -> None:
        target = self._undo_target()
        if target is not None and target.can_undo():
            target.undo()

    def edit_redo(self) -> None:
        target = self._undo_target()
        if target is not None and target.can_redo():
            target.redo()

    def _undo_target(self) -> UndoTarget | None:
        front = self._front_window()
        if front is None or sip.isdeleted(front):
            return None
        # The Arrow map dialog's image takes back the copied arrows.
        window = self._arrow_map_window_of(front) if isinstance(front, ArrowMapDialog) else None
        copied = self._outside_drawing_target(window.viewer) if window is not None else None
        focus = self._focused_widget()
        if focus is not None and not sip.isdeleted(focus) and focus.window() is front:
            typing = text_target(focus)
            if typing is not None and (
                copied is None or typing.can_undo() or typing.can_redo()
            ):
                return typing
        if copied is not None:
            return copied
        if front is self:
            return UndoTarget(
                "Move", lambda: self._move_undo is not None, self.undo_last_move
            )
        if isinstance(front, DrawingPalette):
            return self._drawing_undo_target(front.layer)
        if isinstance(front, (PeakFitWindow, SumRulesWindow, FigureWindow)):
            name = {PeakFitWindow: "Fit Change", SumRulesWindow: "Sum Rules Change"}.get(type(front), "Figure Change")
            return UndoTarget(name, front.can_undo, front.undo, front.can_redo, front.redo)
        look = getattr(front, "graph_look", None)
        if look is not None and look.drawing.is_active():
            return self._drawing_undo_target(look.drawing)
        if isinstance(front, StackDisplayWindow):
            layer = front.viewer.drawing_layer
            if layer.is_active():
                return self._drawing_undo_target(layer)
            marquee = front.viewer.marquee
            copied = self._outside_drawing_target(
                front.viewer, marquee.has_history, marquee.previous_view
            )
            if copied is not None:
                return copied
        steps = getattr(front, "calibration_steps", None)
        controller = controller_for_window(front)
        if steps is not None and steps.can_undo():
            return UndoTarget(
                "Energy Calibration", steps.can_undo, steps.undo, steps.can_redo, steps.redo
            )
        if steps is not None and steps.can_redo():
            # Taken back: Undo goes on through the views (as ⌘Z does), Redo
            # makes the calibration again.
            views = (
                (controller.has_history, controller.previous_view)
                if controller is not None else (_never, _nothing)
            )
            return UndoTarget(
                controller.last_step() if controller is not None else "View Change", *views, steps.can_redo, steps.redo,
                redo_name="Energy Calibration",
            )
        if controller is not None:
            return UndoTarget(controller.last_step(), controller.has_history, controller.previous_view)
        return None

    @staticmethod
    def _outside_drawing_target(viewer, *views) -> UndoTarget | None:
        """A change of an image's drawing made without the drawing tools,
        while it is the image's last step. Taken back, Undo goes on through
        the ``views`` (as ⌘Z does) and Redo makes it again."""
        if viewer.can_step_drawing("undo"):
            return UndoTarget(
                "Drawing", lambda: viewer.can_step_drawing("undo"),
                lambda: viewer.step_drawing("undo"),
            )
        if viewer.can_step_drawing("redo"):
            return UndoTarget(
                "View Change", *(views or (_never, _nothing)),
                lambda: viewer.can_step_drawing("redo"),
                lambda: viewer.step_drawing("redo"),
                redo_name="Drawing",
            )
        return None

    def _drawing_undo_target(self, layer) -> UndoTarget | None:
        if layer is None:
            return None

        def step(name: str) -> None:
            getattr(layer, name)()
            palette = self.drawing_palette
            if palette is not None and palette.layer is layer:
                palette._refresh()  # its controls follow the selection

        return UndoTarget(
            "Drawing", layer.can_undo, lambda: step("undo"),
            layer.can_redo, lambda: step("redo"),
        )
