"""The Axis dialog: one axis of a graph, of an image or of a panel of a figure,
set by typing (double-click the numbers of the axis, or right-click > Axis…)."""

from __future__ import annotations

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
from pyathina.graph_axis import SIDES, taken
from pyathina.graph_dialogs import _GoesWith
from pyathina.graph_text import TYPE_LIKE
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.theme import STYLE_PROPERTY, is_dark, set_label_role, set_themed_style
from pyathina.window_placement import place_beside

IMAGE_SIDES = ("outside", "none")  # the others would lie on the image
NAMES = {
    "title": "Title", "from": "Range from", "to": "Range to", "step": "Ticks every",
    "minor": "Minor ticks", "decimals": "Decimals", "size": "Text size",
}


class AxisDialog(QDialog):
    """One axis of a graph, which follows while one types. ``look``: that of a
    graph or an image (:mod:`pyathina.graph_look`), or what a figure has in its
    place (:class:`pyathina.figure_window.PanelAxes`)."""

    def __init__(self, look) -> None:
        super().__init__(look.window)
        self.setWindowTitle("Axis")
        self.look = look
        self._typing = False
        self._edited = ""  # the box that is being typed in
        self._make_boxes()
        self._make_buttons()
        layout = QVBoxLayout(self)
        layout.addLayout(self._form())
        layout.addWidget(self.hint)
        layout.addStretch(1)
        layout.addLayout(self._button_row())
        self.cmb_axis.currentIndexChanged.connect(self._changed)
        look.changed.connect(self._changed)
        _GoesWith(self, look.window, self.close)

    def _make_boxes(self) -> None:
        look = self.look
        self.cmb_axis = QComboBox()
        for name in look.axes:
            self.cmb_axis.addItem(name.capitalize(), name)
        self.edits = {key: QLineEdit() for key in look.keys if key != "ticks"}
        for key, edit in self.edits.items():
            if key != "title":
                edit.setFixedWidth(72 if key in ("from", "to", "step") else 48)
            edit.setAccessibleName(NAMES[key])
            edit.textEdited.connect(lambda text, key=key: self._typed(key, text))
            edit.editingFinished.connect(self._changed)
        self.edits["title"].setToolTip(TYPE_LIKE)
        self.units = [plain_label(), plain_label()]
        self.cmb_ticks = QComboBox()
        for side in IMAGE_SIDES if look.on_image else SIDES:
            self.cmb_ticks.addItem(SIDES[side], side)
        if look.on_image:
            self.cmb_ticks.setPlaceholderText(SIDES["inside"])  # as athina draws them, short
        self.cmb_ticks.activated.connect(lambda _index: self._set("ticks", self.cmb_ticks.currentData()))
        self.chk_frame = QCheckBox("Frame on all four sides")
        self.chk_frame.toggled.connect(self._frame_toggled)
        self.hint = QLabel()
        set_label_role(self.hint, "hint")

    def _make_buttons(self) -> None:
        look = self.look
        self.btn_automatic = QPushButton("All Automatic")
        self.btn_automatic.setAutoDefault(False)
        self.btn_automatic.clicked.connect(self._all_automatic)
        self.btn_default = QPushButton("Save default")
        self.btn_default.setAutoDefault(False)
        self.btn_default.setToolTip(
            f"New {'images' if look.on_image else 'graphs of this kind'} begin with these ticks, minor ticks, decimals"
            f"{' and text sizes' if look.on_image else ', text sizes, frame and legend'}.\n"
            "Not with the title, the range and “Ticks every”."
        )
        self.btn_close = QPushButton("Close")
        self.btn_close.setDefault(True)
        self.btn_close.clicked.connect(self.close)

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Axis", self.cmb_axis)
        form.addRow("Title", self.edits["title"])
        form.addRow("Range", self._row("from", self.edits["from"], "to", self.edits["to"], self.units[0]))
        form.addRow("Ticks every", self._row(self.edits["step"], self.units[1]))
        form.addRow("Minor ticks", self._row(self.edits["minor"], "between two"))
        form.addRow("Ticks point", self.cmb_ticks)
        form.addRow("Decimals", self._row(self.edits["decimals"]))
        if "size" in self.edits:
            form.addRow("Text size", self._row(self.edits["size"], "pt"))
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
        buttons.addWidget(self.btn_close)
        return buttons

    @staticmethod
    def _row(*parts) -> QHBoxLayout:
        row = QHBoxLayout()
        for part in parts:
            row.addWidget(QLabel(part) if isinstance(part, str) else part)
        row.addStretch(1)
        return row

    @property
    def axis(self) -> str:
        return self.cmb_axis.currentData()

    def show_axis(self, name: str) -> None:
        self.cmb_axis.setCurrentIndex(self.cmb_axis.findData(name))
        self._changed()

    def open_for(self, name: str) -> None:
        self.show_axis(name)
        if not self.isVisible():
            place_beside(self, self.look.window.window())
            self.show()
        self.raise_()
        self.activateWindow()

    def _changed(self, *_args) -> None:
        """Another axis, a box that was left, or a look that changed by itself."""
        if not self.look.there():
            return  # (closing, the box that is left says so)
        if not self._typing:
            self._edited = ""
        self.refill()
        if self.focusWidget() is not self.edits["title"]:
            self.edits["title"].setCursorPosition(0)  # its beginning in sight

    def drawn_anew(self, *_args) -> None:
        if self.isVisible():
            self.refill()

    def refill(self) -> None:
        """What the axis shows now, but in the box that is being typed in."""
        typed, now = self.look.typed(self.axis), self.look.now(self.axis)
        for key, edit in self.edits.items():
            if key == self._edited:
                continue
            value = typed.get(key, now.get(key, ""))
            text = value if isinstance(value, str) else f"{value:.12g}"
            if edit.text() != text:
                edit.setText(text)
                edit.setCursorPosition(0)
            self._gray(edit, key not in typed)
        for label in self.units:
            label.setText(self.look.unit(self.axis))
        self.cmb_ticks.setCurrentIndex(self.cmb_ticks.findData(typed.get("ticks", now["ticks"])))
        self._gray(self.cmb_ticks, "ticks" not in typed)
        self.hint.setText(f"Gray: automatic. {'White' if is_dark() else 'Black'}: set by you.")
        with signals_blocked(self.chk_frame):
            self.chk_frame.setChecked(self.look.framed())

    @staticmethod
    def _gray(box: QWidget, automatic: bool) -> None:
        style = "automatic" if automatic else "set"
        if box.property(STYLE_PROPERTY) != style:
            set_themed_style(box, style)

    def _set(self, key: str, value) -> None:
        self._typing = True  # (it is not what changed by itself)
        try:
            self.look.set(self.axis, key, value)
        finally:
            self._typing = False

    def _typed(self, key: str, text: str) -> None:
        self._edited = key
        self._gray(self.edits[key], False)
        if key == "title" and text == self.look.usual(self.axis):
            text = ""
        value = taken(key, text if key == "title" else parse_finite(text))
        if value is not None or not text.strip():  # what is no number changes nothing
            self._set(key, value)

    def _frame_toggled(self, shown: bool) -> None:
        self.look.set_frame(shown)

    def _all_automatic(self) -> None:
        self.look.automatic(self.axis)
