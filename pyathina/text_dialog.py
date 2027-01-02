"""The Text window: the words, font, size, color and style of the texts of a
graph or an image (right-click > Text…). See :mod:`pyathina.graph_text` for the
codes in the words and what a style is."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from pyathina.axis_dialog import gray, open_beside, row
from pyathina.drawing_palette import font_box, show_font, swatch_icon, way_buttons
from pyathina.formatting import parse_finite
from pyathina.graph_dialogs import _GoesWith
from pyathina.graph_text import STYLE, TYPE_LIKE, code_around, taken_style, with_code
from pyathina.qt_signals import signals_blocked
from pyathina.theme import is_dark, set_button_role, set_label_role
from pyathina.ui_features import ask_color

ALL = "all"


class _Words(QLineEdit):
    """The letters that are selected stay so while another box is used: what
    is chosen there is for them."""

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt API)
        start, length = self.selectionStart(), len(self.selectedText())
        super().focusOutEvent(event)
        if length:
            self.setSelection(start, length)


class TextDialog(QDialog):
    """The texts of ``look`` (:mod:`pyathina.graph_look`), which follows at once."""

    def __init__(self, look) -> None:
        super().__init__(look.window)
        self.setWindowTitle("Text")
        self.look = look
        self._edited = None  # the box that is being typed in
        self._make_boxes()
        self._make_buttons()
        layout = QVBoxLayout(self)
        layout.addLayout(self._form())
        layout.addWidget(self.hint)
        layout.addStretch(1)
        layout.addLayout(self._button_row())
        look.changed.connect(self.refill)
        _GoesWith(self, look.window, self.close)

    def _make_boxes(self) -> None:
        self.cmb_text = QComboBox()
        self.cmb_text.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_text.setMinimumContentsLength(24)
        self.cmb_text.currentIndexChanged.connect(self._another_text)
        self.edit_words = _Words()
        self.edit_words.setToolTip(f"{TYPE_LIKE}\nSelect letters to give them alone a font, size, color or style.")
        self.edit_words.textEdited.connect(self._words_typed)
        self.edit_words.selectionChanged.connect(self._show_style)
        self.cmb_font = font_box("Automatic")
        self.cmb_font.activated.connect(lambda _index: self._choose("font", self.cmb_font.currentData()))
        self.edit_size = QLineEdit()
        self.edit_size.setFixedWidth(48)
        self.edit_size.textEdited.connect(self._size_typed)
        for edit in (self.edit_words, self.edit_size):
            edit.editingFinished.connect(self._left_box)
        self.btn_color = QPushButton()
        set_button_role(self.btn_color, "neutral", padding="2px 6px")
        self.btn_color.clicked.connect(self._pick_color)
        self.btn_ways = way_buttons()
        for way, button in self.btn_ways.items():
            button.clicked.connect(lambda on, way=way: self._choose(way, on or None))
        for button in (self.btn_color, *self.btn_ways.values()):
            button.setAutoDefault(False)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        for box, name in (
            (self.cmb_text, "Text of"), (self.edit_words, "Words"), (self.cmb_font, "Font"), (self.edit_size, "Size"),
            (self.btn_color, "Color"),
        ):
            box.setAccessibleName(name)
        self.hint = QLabel()
        set_label_role(self.hint, "hint")

    def _make_buttons(self) -> None:
        self.btn_automatic = QPushButton("Automatic")
        self.btn_automatic.setToolTip("Font, size, color and style as athina has them. The words stay.")
        self.btn_automatic.clicked.connect(lambda: self.look.put_styles({text: {} for text in self._texts()}))
        self.btn_default = QPushButton("Save default")
        self.btn_default.setToolTip(
            "New images begin with these styles, and with the ticks, labels and decimals of the axes."
            if self.look.on_image else
            "New graphs of this kind begin with these styles (of a legend the one of all names), and with the\n"
            "ticks, labels and decimals of the axes, the frame and the legend. Not with the words."
        )
        self.btn_default.clicked.connect(self.look.save_default)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        for button in (self.btn_automatic, self.btn_default):
            button.setAutoDefault(False)
        self.btn_close.setDefault(True)

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Text of", self.cmb_text)
        form.addRow("Words", self.edit_words)
        form.addRow("Font", self.cmb_font)
        form.addRow("Size", row(self.edit_size, "pt"))
        form.addRow("Color", row(self.btn_color))
        form.addRow("Style", row(*self.btn_ways.values()))
        return form

    def _button_row(self) -> QHBoxLayout:
        buttons = QHBoxLayout()
        buttons.addWidget(self.btn_automatic)
        if self.look.kind is not None:
            buttons.addWidget(self.btn_default)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        return buttons

    @property
    def text(self) -> str:
        """The text that is set, as its look names it, or :data:`ALL`."""
        return self.cmb_text.currentData()

    def _texts(self) -> list[str]:
        """The texts that the boxes are for."""
        texts = list(self.look.texts())
        if self.text == ALL:
            return texts
        return [text for text in texts if text == self.text or self.text == "legend" and text.startswith("name ")]

    def open_for(self, text: str) -> None:
        self.refill()
        if text:
            self.cmb_text.setCurrentIndex(self.cmb_text.findData(text))
        open_beside(self, self.look.window)

    def _another_text(self) -> None:
        self._edited = None
        self.edit_words.deselect()
        self.refill()

    def _left_box(self) -> None:
        self._edited = None
        self.refill()

    # ............................................................ what is shown
    def refill(self) -> None:
        """What the texts say and how they look now, but in the box that is
        being typed in."""
        texts = {ALL: "All", **self.look.texts()}
        with signals_blocked(self.cmb_text):
            now = self.text
            if [self.cmb_text.itemData(index) for index in range(self.cmb_text.count())] != list(texts):
                self.cmb_text.clear()
                for text, name in texts.items():
                    self.cmb_text.addItem(name, text)
                self.cmb_text.setCurrentIndex(max(0, self.cmb_text.findData(now)))
            for index, name in enumerate(texts.values()):
                self.cmb_text.setItemText(index, name)
        typed, usual = self._words()
        self.edit_words.setEnabled(typed is not None or usual is not None)
        words = (usual or "") if typed is None else typed
        if self._edited is not self.edit_words and self.edit_words.text() != words:
            self.edit_words.setText(words)
            self.edit_words.setCursorPosition(0)
        gray(self.edit_words, typed is None)
        self._show_style()

    def _words(self) -> tuple[str | None, str | None]:
        """What was typed for the text, and what it says without that."""
        return (None if self.text == ALL else self.look.words_of(self.text)) or (None, None)

    def _selected(self) -> tuple[int, int] | None:
        """The letters that are selected alone. All of them are the text."""
        start, letters = self.edit_words.selectionStart(), self.edit_words.selectedText()
        return (start, start + len(letters)) if letters and letters != self.edit_words.text() else None

    def _styles(self) -> tuple[dict, dict]:
        """What was chosen, and what is seen; of several texts what they have
        in common."""
        texts = self._texts()
        seen = [self.look.usual_style(text) | self.look.style_of(text) for text in texts]
        if (letters := self._selected()) is not None:
            code = code_around(self.edit_words.text(), *letters)
            return (code[1] if code else {}), seen[0] | (code[1] if code else {})
        now = {key: seen[0][key] for key in STYLE if key in seen[0] and all(one.get(key) == seen[0][key] for one in seen)}
        return {key: now.get(key) for key in STYLE if any(key in self.look.style_of(text) for text in texts)}, now

    def _show_style(self) -> None:
        chosen, now = self._styles()
        font, color = now.get("font"), now.get("color")
        show_font(self.cmb_font, font)
        if "font" in chosen and font is None:
            self.cmb_font.setCurrentIndex(-1)
        gray(self.cmb_font, "font" not in chosen)
        if self._edited is not self.edit_size:
            self.edit_size.setText(f"{now['size']:g}" if "size" in now else "")
        gray(self.edit_size, "size" not in chosen)
        self.btn_color.setText("" if color is None else color if "color" in chosen else "Automatic")
        self.btn_color.setIcon(swatch_icon(color or "#00000000"))
        for way, button in self.btn_ways.items():
            button.setChecked(way in now)
        gray_or_not = f"Gray: automatic. {'White' if is_dark() else 'Black'}: set by you."
        self.hint.setText(
            "For the letters that are selected in Words." if self._selected() is not None
            else gray_or_not if len(self._texts()) == 1 else "An empty box: the texts differ."
        )

    # ............................................................ what is chosen
    def _choose(self, key: str, value) -> None:
        """A part of the style, for the letters that are selected or the whole
        text."""
        letters = self._selected()
        if letters is None:
            styles = {text: {one: way for one, way in self.look.style_of(text).items() if one != key} for text in self._texts()}
            self.look.put_styles({text: style if value is None else {**style, key: value} for text, style in styles.items()})
            return
        words, start, stop = with_code(self.edit_words.text(), *letters, key, value)
        self.edit_words.setText(words)
        self.edit_words.setSelection(start, stop - start)
        self._take_words(words)

    def _take_words(self, words: str) -> None:
        usual = self._words()[1]
        self.look.put_words(self.text, None if not words.strip() or words == usual else words)

    def _words_typed(self, words: str) -> None:
        self._edited = self.edit_words
        self._take_words(words)

    def _size_typed(self, text: str) -> None:
        self._edited = self.edit_size
        size = taken_style({"size": parse_finite(text)}).get("size")
        if size is not None or not text.strip():  # what is no size changes nothing
            self._choose("size", size)

    def _pick_color(self) -> None:
        color = ask_color(QColor(self._styles()[1].get("color") or "#000000"), self, "Color of the text")
        if color.isValid():
            self._choose("color", color.name())
