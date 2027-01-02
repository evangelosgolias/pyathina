"""The Axis dialog: one axis of a graph, of an image or of a panel of a figure,
set by typing (double-click the numbers of the axis, or right-click > Axis…)."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.formatting import parse_finite
from pyathina.graph_axis import FOR_ALL, LABELS, SIDES, taken
from pyathina.graph_dialogs import _GoesWith
from pyathina.graph_text import TYPE_LIKE
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.theme import STYLE_PROPERTY, is_dark, set_label_role, set_themed_style
from pyathina.window_placement import place_beside

IMAGE_SIDES = ("outside", "none")  # the others would lie on the image
ENDS = ("from", "to")
ALL = "all"  # in place of the name of an axis
NAMES = {
    "title": "Title", "from": "Range from", "to": "Range to", "step": "Ticks every",
    "minor": "Minor ticks", "decimals": "Decimals",
}


def gray(box: QWidget, automatic: bool) -> None:
    """What is automatic is gray."""
    style = "automatic" if automatic else "set"
    if box.property(STYLE_PROPERTY) != style:
        set_themed_style(box, style)


def row(*parts) -> QHBoxLayout:
    """Boxes and words from the left."""
    boxes = QHBoxLayout()
    for part in parts:
        boxes.addWidget(QLabel(part) if isinstance(part, str) else part)
    boxes.addStretch(1)
    return boxes


def open_beside(dialog: QDialog, window: QWidget) -> None:
    if not dialog.isVisible():
        place_beside(dialog, window.window())
        dialog.show()
    dialog.raise_()
    dialog.activateWindow()


class AxisDialog(QDialog):
    """One axis of a graph, which follows while one types: Apply keeps that,
    Cancel puts the axes back. ``look``: that of a graph or an image
    (:mod:`pyathina.graph_look`), or what a figure has in its place
    (:class:`pyathina.figure_window.PanelAxes`)."""

    def __init__(self, look) -> None:
        super().__init__(look.window)
        self.setWindowTitle("Axis")
        self.look = look
        self._typing = False
        self._edited = ""  # the box that is being typed in
        # The range while it is typed, one end after the other: as it stands in
        # the boxes, and whether the axis was reversed before.
        self._ends: dict[str, float | None] = {}
        self._was_reversed = False
        # The axes before the first change that is not applied, and whether one
        # of these changes was of a range.
        self._before: dict | None = None
        self._ranged = False
        self._make_boxes()
        self._make_buttons()
        layout = QVBoxLayout(self)
        layout.addLayout(self._form())
        layout.addWidget(self.hint)
        layout.addStretch(1)
        layout.addLayout(self._button_row())
        self.cmb_axis.currentIndexChanged.connect(self._look_changed)
        look.changed.connect(self._look_changed)
        _GoesWith(self, look.window, self.leave)

    def _make_boxes(self) -> None:
        look = self.look
        self.cmb_axis = QComboBox()
        self._list_axes()
        self.edits = {key: QLineEdit() for key in look.keys if key not in ("ticks", "labels", "reverse")}
        for key, edit in self.edits.items():
            if key != "title":
                edit.setFixedWidth(72 if key in (*ENDS, "step") else 48)
            edit.setAccessibleName(NAMES[key])
            edit.textEdited.connect(lambda text, key=key: self._typed(key, text))
            edit.editingFinished.connect(self._left_box)
            if key in ENDS:
                edit.installEventFilter(self)
        self.edits["title"].setToolTip(TYPE_LIKE)
        self.units = [plain_label(), plain_label()]
        self.chk_reverse = QCheckBox("Reverse")
        self.chk_reverse.setToolTip(
            "The image the other way round: the picture and all that lies on it. Its values stay as they are."
            if look.on_image else "From the high numbers to the low ones. The values stay as they are."
        )
        self.chk_reverse.toggled.connect(self._reverse_toggled)
        self.btn_autoscale = QPushButton("Autoscale")
        self.btn_autoscale.setAutoDefault(False)
        self.btn_autoscale.setToolTip(
            "All of the image, in place of a typed range or a zoom." if look.on_image
            else "From the lowest to the highest number of the curves on this axis, in place of a typed range or a zoom."
        )
        self.btn_autoscale.clicked.connect(self._autoscale)
        self.cmb_scale = QComboBox()
        for text, log in (("Linear", False), ("Log", True)):
            self.cmb_scale.addItem(text, log)
        self.cmb_scale.activated.connect(self._scale_chosen)
        self.chk_grid = QCheckBox("Grid")
        self.chk_grid.setToolTip("Lines across the graph, in place of the ticks of this axis.")
        self.chk_grid.clicked.connect(self._grid_clicked)
        self.cmb_ticks = QComboBox()
        for side in IMAGE_SIDES if look.on_image else SIDES:
            self.cmb_ticks.addItem(SIDES[side], side)
        self.cmb_ticks.activated.connect(lambda _index: self._set("ticks", self.cmb_ticks.currentData()))
        self.cmb_labels = QComboBox()
        for what, text in LABELS.items():
            self.cmb_labels.addItem(text, what)
        self.cmb_labels.activated.connect(lambda _index: self._set("labels", self.cmb_labels.currentData()))
        self.chk_frame = QCheckBox("Frame on all four sides")
        self.chk_frame.toggled.connect(self._frame_toggled)
        self.hint = QLabel()
        set_label_role(self.hint, "hint")

    def _list_axes(self) -> None:
        """Those that are there now: an axis comes and goes with its curves."""
        names, box = [*self.look.axis_names(), ALL], self.cmb_axis
        if [box.itemData(index) for index in range(box.count())] == names:
            return
        now = box.currentData()
        with signals_blocked(box):
            box.clear()
            for name in names:
                box.addItem(name.capitalize(), name)
            box.setCurrentIndex(names.index(now) if now in names else 0)

    def _make_buttons(self) -> None:
        look = self.look
        self.btn_automatic = QPushButton("All Automatic")
        self.btn_automatic.setAutoDefault(False)
        self.btn_automatic.clicked.connect(self._all_automatic)
        self.btn_default = QPushButton("Save default")
        self.btn_default.setAutoDefault(False)
        self.btn_default.setToolTip(
            f"New {'images' if look.on_image else 'graphs of this kind'} begin with these ticks, minor ticks, labels, decimals"
            f"{'' if look.on_image else ', frame, legend'} and style of the texts.\n"
            "Not with the title, the range, Reverse and “Ticks every”."
        )
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setAutoDefault(False)
        self.btn_cancel.setToolTip("Close, with the axes as they were before the changes that are not applied.")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_apply = QPushButton("Apply")
        self.btn_apply.setDefault(True)
        self.btn_apply.setToolTip("Keep the changes. This window stays open.")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply)

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Axis", self.cmb_axis)
        form.addRow("Title", self.edits["title"])
        form.addRow("Range", row("from", self.edits["from"], "to", self.edits["to"], self.units[0]))
        form.addRow("", row(self.chk_reverse, *([self.btn_autoscale] if self.look.has_autoscale else [])))
        if self.look.has_scales:
            form.addRow("Scale", self.cmb_scale)
        form.addRow("Ticks every", row(self.edits["step"], self.units[1]))
        form.addRow("Minor ticks", row(self.edits["minor"], "between two"))
        form.addRow("Ticks point", self.cmb_ticks)
        if not self.look.on_image:
            form.addRow("", self.chk_grid)
        form.addRow("Labels", self.cmb_labels)
        form.addRow("Decimals", row(self.edits["decimals"]))
        if not self.look.on_image:
            form.addRow("", self.chk_frame)
        return form

    def _button_row(self) -> QHBoxLayout:
        buttons = QHBoxLayout()
        buttons.addWidget(self.btn_automatic)
        if self.look.kind is not None:
            buttons.addWidget(self.btn_default)
            self.btn_default.clicked.connect(self.look.save_default)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_apply)
        return buttons

    @property
    def axis(self) -> str:
        return self.cmb_axis.currentData()

    def show_axis(self, name: str) -> None:
        self._list_axes()  # (one that came while this window was closed)
        self.cmb_axis.setCurrentIndex(max(0, self.cmb_axis.findData(name)))
        self._look_changed()

    def open_for(self, name: str) -> None:
        self.show_axis(name)
        open_beside(self, self.look.window)

    def _about_to_change(self, *, ranged: bool = False) -> None:
        if self._before is None:
            self._before, self._ranged = self.look.axes_now(), False
            self.btn_apply.setEnabled(True)
        self._ranged |= ranged

    def _nothing_to_apply(self) -> None:
        self._before, self._edited, self._ends = None, "", {}
        self.btn_apply.setEnabled(False)

    def _apply(self) -> None:
        self._nothing_to_apply()
        self._show()

    def reject(self) -> None:
        """Cancel, Esc and the window's own close button."""
        before = self._before
        self._nothing_to_apply()
        if before is not None and self.look.there():
            self.look.put_axes(before, ranges=self._ranged)
        super().reject()

    def leave(self) -> None:
        """Close because the graph does: it stays as it is seen."""
        self._nothing_to_apply()
        self.close()

    def _look_changed(self, *_args) -> None:
        """Another axis, or a look that changed by itself."""
        if not self._typing:
            self._edited, self._ends = "", {}
        self._show()

    def eventFilter(self, _box, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.FocusOut and self._ends:
            self._left_box()  # (the other end was typed: Qt says nothing of this one)
        return False

    def _left_box(self) -> None:
        self._edited = ""
        if self.focusWidget() not in [self.edits[key] for key in ENDS]:
            self._ends = {}  # both ends are typed
        self._show()

    def _show(self) -> None:
        if not self.look.there():
            return  # (closing, the box that is left says so)
        self.refill()
        if self.focusWidget() is not self.edits["title"]:
            self.edits["title"].setCursorPosition(0)  # its beginning in sight

    def drawn_anew(self, *_args) -> None:
        if self.isVisible():
            self.refill()

    def _of_all(self) -> tuple[dict, dict]:
        """What was typed for all axes, and what they show: nothing where they
        differ, and for what belongs to one axis."""
        each = [(self.look.typed(name), self.look.now(name)) for name in self.look.axis_names()]
        seen = [now | typed for typed, now in each]
        now = {key: seen[0].get(key, "") for key in FOR_ALL if all(one.get(key, "") == seen[0].get(key, "") for one in seen)}
        return {key: now.get(key, "") for key in FOR_ALL if any(key in typed for typed, _now in each)}, now

    def refill(self) -> None:
        """What the axis shows now, but in the box that is being typed in."""
        self._list_axes()
        every = self.axis == ALL
        typed, now = self._of_all() if every else (self.look.typed(self.axis), self.look.now(self.axis))
        for key, box in (*self.edits.items(), ("reverse", self.chk_reverse)):
            box.setEnabled(key in FOR_ALL or not every)
        for key, end in self._ends.items():
            typed.pop(key, None)
            if end is not None:
                typed[key] = end
        for key, edit in self.edits.items():
            if key == self._edited:
                continue
            value = typed.get(key, now.get(key, ""))
            text = value if isinstance(value, str) else f"{value:.12g}"
            if edit.text() != text:
                edit.setText(text)
                edit.setCursorPosition(0)
            gray(edit, key not in typed)
        for label in self.units:
            label.setText("" if every else self.look.unit(self.axis))
        with signals_blocked(self.chk_reverse):
            self.chk_reverse.setChecked(typed.get("reverse", now.get("reverse", False)))
        gray(self.chk_reverse, "reverse" not in typed)
        for key, box in (("ticks", self.cmb_ticks), ("labels", self.cmb_labels)):
            value = typed.get(key, now.get(key, ""))
            box.setCurrentIndex(box.findData(value))
            if key == "ticks":
                # As athina draws them on an image, short, is none of the
                # entries. (Without any text Qt chooses the first entry.)
                box.setPlaceholderText(SIDES.get(value, " "))
                box.setEnabled(value != "grid")
                self._show_grid(value, key in typed)
            gray(box, key not in typed)
        if self.look.has_scales:
            logs = {self.look.is_log(name) for name in (self.look.axis_names() if every else [self.axis])}
            self.cmb_scale.setPlaceholderText(" ")
            self.cmb_scale.setCurrentIndex(self.cmb_scale.findData(logs.pop()) if len(logs) == 1 else -1)
        self.hint.setText(
            "An empty box: the axes differ." if every else f"Gray: automatic. {'White' if is_dark() else 'Black'}: set by you."
        )
        with signals_blocked(self.chk_frame):
            self.chk_frame.setChecked(self.look.framed())

    def _show_grid(self, ticks: str, typed: bool) -> None:
        """``ticks``: where those of the axis point, "" where the axes differ."""
        self.chk_grid.setChecked(ticks == "grid")
        gray(self.chk_grid, not typed)

    def _grid_clicked(self) -> None:
        self._about_to_change()
        self.look.set_grid(self._chosen(), self.chk_grid.isChecked())

    def _scale_chosen(self, _index: int) -> None:
        log = self.cmb_scale.currentData()  # (the box follows each of them)
        self._about_to_change(ranged=True)
        for name in self._chosen():
            self.look.set_log(name, log)

    def _chosen(self) -> list[str]:
        return list(self.look.axis_names()) if self.axis == ALL else [self.axis]

    def _set(self, key: str, value) -> None:
        self._about_to_change(ranged=key in ENDS)
        self._typing = True  # (it is not what changed by itself)
        try:
            if key in ENDS:
                self._ends[key] = value
                self.look.set_range(self.axis, self._ends["from"], self._ends["to"], self._was_reversed, box=key)
            elif self.axis == ALL:
                self.look.set_all(key, value)
            else:
                self.look.set(self.axis, key, value)
        finally:
            self._typing = False

    def _typed(self, key: str, text: str) -> None:
        self._edited = key
        gray(self.edits[key], False)
        if key in ENDS and not self._ends:
            self._ends = {end: self.look.typed(self.axis).get(end) for end in ENDS}
            self._was_reversed = self.chk_reverse.isChecked()
        if key == "title" and text == self.look.usual(self.axis):
            text = ""
        value = taken(key, text if key == "title" else parse_finite(text))
        if value is not None or not text.strip():  # what is no number changes nothing
            self._set(key, value)

    def _reverse_toggled(self, reverse: bool) -> None:
        self._about_to_change(ranged=True)
        self.look.set_reverse(self.axis, reverse)

    def _autoscale(self) -> None:
        self._about_to_change(ranged=True)
        self._edited, self._ends = "", {}
        for name in self._chosen():
            self.look.autoscale_axis(name)

    def _frame_toggled(self, shown: bool) -> None:
        self._about_to_change()
        self.look.set_frame(shown)

    def _all_automatic(self) -> None:
        self._about_to_change(ranged=True)
        if self.axis == ALL:
            self.look.all_automatic()
        else:
            self.look.automatic(self.axis)
