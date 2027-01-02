"""The floating drawing-tools panel.

One panel for the whole application. It works on the drawing layer of the
image window or graph in front (``set_layer``); while the panel is shown that
layer is active, so the mouse draws and edits objects there. Closing the panel
(or Done) gives the mouse back to the image or graph.
"""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.drawing import (
    DEFAULT_STYLE,
    PROFILE_KIND,
    DrawingLayer,
    normalize_style,
)
from pyathina.graph_text import TYPE_LIKE, WAYS, font_families
from pyathina.icons import set_icon
from pyathina.plain_text import plain_label
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.theme import set_button_role, set_label_role, set_themed_style, tokens
from pyathina.ui_features import ask_color

TOOL_BUTTONS = (
    ("select", "pointer", "Select, move and resize (Esc)"),
    ("text", "text", f"Text: click where it goes\n{TYPE_LIKE}"),
    ("line", "line", "Line: drag (Shift: 45° steps)"),
    ("arrow", "arrow", "Arrow: drag from tail to head (Shift: 45° steps)"),
    ("rectangle", "rectangle", "Rectangle: drag (Shift: square)"),
    ("ellipse", "ellipse", "Ellipse: drag (Shift: circle)"),
    ("polygon", "polygon", "Polygon: click the corners; double-click, "
     "Return or click the first corner to finish"),
)
DASH_CHOICES = (("solid", "Solid"), ("dash", "Dashed"), ("dot", "Dotted"))
_ICON = 18
_TOOL_SIZE = 30


def swatch_icon(color: str | None, size: int = 14) -> QIcon:
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(tokens().neutral_border), 1))
    if color is None:
        painter.setBrush(QColor("#ffffff"))
        painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
        painter.setPen(QPen(QColor("#d32f2f"), 1.4))
        painter.drawLine(3, size - 3, size - 3, 3)
    else:
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    painter.end()
    return QIcon(pixmap)


def _dash_icon(dash: str, width: int = 34, height: int = 12) -> QIcon:
    pixmap = QPixmap(width * 2, height * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(tokens().text), 2)
    pen.setStyle(
        {
            "solid": Qt.PenStyle.SolidLine,
            "dash": Qt.PenStyle.DashLine,
            "dot": Qt.PenStyle.DotLine,
        }[dash]
    )
    painter.setPen(pen)
    painter.drawLine(2, height // 2, width - 2, height // 2)
    painter.end()
    return QIcon(pixmap)


def font_box(usual: str) -> QComboBox:
    """The fonts of this computer, after the ``usual`` one (None)."""
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.addItem(usual, None)
    for family in sorted(font_families().values(), key=str.casefold):
        box.addItem(family, family)
    return box


def show_font(box: QComboBox, family: str | None) -> None:
    if family and box.findData(family) < 0:  # of another computer
        box.addItem(family, family)
    box.setCurrentIndex(box.findData(family) if family else 0)


def way_buttons() -> dict[str, QPushButton]:
    """B, I, U and S, each looking as what it does."""
    buttons = {}
    for letter, way in WAYS.items():
        button = buttons[way] = QPushButton(letter.upper())
        button.setCheckable(True)
        set_button_role(button, "toggle", padding="2px 0px", bold=way == "bold")
        button.setFixedWidth(26)
        font = button.font()
        font.setItalic(way == "italic")
        font.setUnderline(way == "underline")
        font.setStrikeOut(way == "strikethrough")
        button.setFont(font)
        button.setToolTip(way.capitalize())
    return buttons


def rule() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFrameShadow(QFrame.Shadow.Plain)
    set_themed_style(line, "rule")
    return line


class DrawingPalette(QWidget):
    """Tools, style, pin and arrange buttons for the active window's drawing."""

    closed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle("Drawing tools")
        # The image window keeps the keys when the panel opens.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.layer: DrawingLayer | None = None
        self._updating = False
        self._closing = False
        self._line_color = DEFAULT_STYLE["line_color"]
        self._fill_color = "#ffeb3b"
        self._build_controls()
        self._lay_out()
        self.set_layer(None)

    # ---------------------------------------------------------- widgets
    def _small_button(self, icon_name: str, tooltip: str) -> QPushButton:
        button = QPushButton()
        set_button_role(button, "tool")
        set_icon(button, icon_name, size=_ICON)
        button.setFixedSize(_TOOL_SIZE, _TOOL_SIZE)
        button.setToolTip(tooltip)
        return button

    def _build_controls(self) -> None:
        self.lbl_target = plain_label()
        set_label_role(self.lbl_target, "hint")
        # Its style is set again when the appearance changes: the dash
        # pictures, drawn in the text color, follow then.
        self.lbl_target.installEventFilter(self)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QPushButton] = {}
        for tool, icon_name, tooltip in TOOL_BUTTONS:
            button = self._small_button(icon_name, tooltip)
            button.setCheckable(True)
            button.clicked.connect(
                lambda _checked=False, tool=tool: self._choose_tool(tool)
            )
            self.tool_group.addButton(button)
            self.tool_buttons[tool] = button
        self.tool_buttons["select"].setChecked(True)

        self.btn_line_color = QPushButton()
        set_button_role(self.btn_line_color, "neutral", padding="2px 6px")
        self.btn_line_color.setToolTip("Line and text color")
        self.btn_line_color.clicked.connect(self._pick_line_color)
        self.spin_width = QDoubleSpinBox()
        self.spin_width.setRange(0.5, 30.0)
        self.spin_width.setSingleStep(0.5)
        self.spin_width.setDecimals(1)
        self.spin_width.setSuffix(" px")
        self.spin_width.setToolTip("Line width")
        self.spin_width.valueChanged.connect(
            lambda value: self._apply({"line_width": float(value)})
        )
        self.cmb_dash = QComboBox()
        self.cmb_dash.setIconSize(QSize(34, 12))
        for key, label in DASH_CHOICES:
            self.cmb_dash.addItem(_dash_icon(key), "", key)
            self.cmb_dash.setItemData(
                self.cmb_dash.count() - 1, label, Qt.ItemDataRole.ToolTipRole
            )
        self.cmb_dash.setToolTip("Line style")
        self._dash_text_color = tokens().text
        self.cmb_dash.currentIndexChanged.connect(
            lambda _index: self._apply({"dash": self.cmb_dash.currentData()})
        )

        self.chk_fill = QCheckBox("Fill")
        self.chk_fill.setToolTip("Fill shapes; for text, a box behind it")
        self.chk_fill.toggled.connect(self._fill_toggled)
        self.btn_fill_color = QPushButton()
        set_button_role(self.btn_fill_color, "neutral", padding="2px 6px")
        self.btn_fill_color.setToolTip("Fill color")
        self.btn_fill_color.clicked.connect(self._pick_fill_color)
        self.spin_opacity = QSpinBox()
        self.spin_opacity.setRange(0, 100)
        self.spin_opacity.setSuffix(" %")
        self.spin_opacity.setToolTip("Fill opacity")
        self.spin_opacity.valueChanged.connect(
            lambda value: self._apply({"fill_opacity": value / 100.0})
        )

        self.lbl_heads = QLabel("Heads")
        self.btn_head_start = QPushButton("Start")
        self.btn_head_end = QPushButton("End")
        for button, key in (
            (self.btn_head_start, "arrow_start"),
            (self.btn_head_end, "arrow_end"),
        ):
            button.setCheckable(True)
            set_button_role(button, "toggle", padding="2px 8px")
            button.setToolTip("Arrow head at the line's " + key.split("_")[1])
            button.toggled.connect(
                lambda checked, key=key: self._apply({key: bool(checked)})
            )

        self.lbl_text = QLabel("Text")
        self.spin_font = QSpinBox()
        self.spin_font.setRange(6, 200)
        self.spin_font.setSuffix(" px")
        self.spin_font.setToolTip("Text size")
        self.spin_font.valueChanged.connect(
            lambda value: self._apply({"font_size": float(value)})
        )
        self.cmb_font = font_box("Usual font")
        self.cmb_font.setToolTip("Font of the text")
        self.cmb_font.activated.connect(lambda _index: self._apply({"font": self.cmb_font.currentData()}))
        self.btn_ways = way_buttons()
        for way, button in self.btn_ways.items():
            button.toggled.connect(lambda on, way=way: self._apply({way: on}))

        self.pin_group = QButtonGroup(self)
        self.pin_group.setExclusive(True)
        self.btn_pin_image = QPushButton("Image")
        self.btn_pin_window = QPushButton("Window")
        for button, pin in (
            (self.btn_pin_image, "image"), (self.btn_pin_window, "window"),
        ):
            button.setCheckable(True)
            set_button_role(button, "toggle", padding="2px 10px")
            button.clicked.connect(
                lambda _checked=False, pin=pin: self._choose_pin(pin)
            )
            self.pin_group.addButton(button)
        self.btn_pin_image.setChecked(True)
        self.btn_pin_window.setToolTip(
            "Pinned to the window: stays at its place on screen"
        )

        self.btn_front = self._small_button("front", "Bring to front")
        self.btn_back = self._small_button("back", "Send to back")
        self.btn_duplicate = self._small_button("copy", "Duplicate")
        self.btn_delete = self._small_button("trash", f"Delete ({native_shortcut_text('Backspace')})")
        self.btn_undo = self._small_button("undo", f"Undo ({native_shortcut_text('Ctrl+Z')})")
        self.btn_redo = self._small_button("redo", f"Redo ({native_shortcut_text('Ctrl+Shift+Z')})")
        self.btn_front.clicked.connect(lambda: self._call("bring_to_front"))
        self.btn_back.clicked.connect(lambda: self._call("send_to_back"))
        self.btn_duplicate.clicked.connect(
            lambda: self._call("duplicate_selected")
        )
        self.btn_delete.clicked.connect(lambda: self._call("delete_selected"))
        self.btn_undo.clicked.connect(lambda: self._call("undo"))
        self.btn_redo.clicked.connect(lambda: self._call("redo"))

        self.btn_add_scale_bar = QPushButton("Scale bar…")
        self.btn_add_color_wheel = QPushButton("Color wheel…")
        for button, icon_name, method, tooltip in (
            (self.btn_add_scale_bar, "scalebar", "add_scale_bar",
             "Add a scale bar at the bottom right (length in X-axis units); "
             "drag its ends for another length, double-click to type one"),
            (self.btn_add_color_wheel, "wheel", "add_color_wheel",
             "Add a color wheel at the top right: the colormap folded "
             "around a circle, a key for maps of angles"),
        ):
            set_button_role(button, "neutral", padding="2px 6px")
            set_icon(button, icon_name, size=15)
            button.setToolTip(tooltip)
            button.clicked.connect(
                lambda _checked=False, method=method: self._call(method)
            )

        self.btn_clear_all = QPushButton("Clear all")
        set_button_role(self.btn_clear_all, "danger", padding="4px 14px")
        set_icon(self.btn_clear_all, "trash", size=15, color="danger")
        self.btn_clear_all.clicked.connect(lambda: self._call("clear_all"))

        self.btn_done = QPushButton("Done")
        set_button_role(self.btn_done, "primary", padding="3px 14px")
        self.btn_done.clicked.connect(self.close)

    def _name_place(self, on_graph: bool) -> None:
        """What differs between an image and a graph of curves."""
        place = "graph" if on_graph else "image"
        self.btn_pin_image.setText(place.capitalize())
        self.btn_pin_image.setToolTip(
            "Pinned to the graph: stays at its place in the data when zooming"
            if on_graph else "Pinned to the image: stays on the feature when zooming"
        )
        self.btn_clear_all.setToolTip(
            f"Remove everything drawn on this graph ({native_shortcut_text('Ctrl+Z')} brings it back)"
            if on_graph else
            "Remove everything drawn on this image: shapes, text, the scale "
            "bar, color wheel and this layer's measurement marks, and hide "
            f"the saved profiles' marks ({native_shortcut_text('Ctrl+Z')} brings it back)"
        )
        self.btn_done.setToolTip(f"Close the tools; the mouse works the {place} again")
        for button in (self.btn_add_scale_bar, self.btn_add_color_wheel):
            button.setEnabled(self.layer is not None and not on_graph)

    def _section(self, text: str) -> QLabel:
        label = QLabel(text)
        set_label_role(label, "hint")
        return label

    def _lay_out(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(self.lbl_target)
        tools = QGridLayout()
        tools.setSpacing(3)
        for index, (tool, _icon, _tip) in enumerate(TOOL_BUTTONS):
            tools.addWidget(self.tool_buttons[tool], index // 4, index % 4)
        layout.addLayout(tools)
        layout.addWidget(rule())
        keys = QHBoxLayout()
        keys.setSpacing(4)
        keys.addWidget(self.btn_add_scale_bar, stretch=1)
        keys.addWidget(self.btn_add_color_wheel, stretch=1)
        layout.addLayout(keys)
        layout.addWidget(rule())
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)
        grid.addWidget(QLabel("Line"), 0, 0)
        line_row = QHBoxLayout()
        line_row.setSpacing(4)
        line_row.addWidget(self.btn_line_color)
        line_row.addWidget(self.spin_width, stretch=1)
        grid.addLayout(line_row, 0, 1)
        grid.addWidget(self.cmb_dash, 1, 1)
        grid.addWidget(self.chk_fill, 2, 0)
        fill_row = QHBoxLayout()
        fill_row.setSpacing(4)
        fill_row.addWidget(self.btn_fill_color)
        fill_row.addWidget(self.spin_opacity, stretch=1)
        grid.addLayout(fill_row, 2, 1)
        grid.addWidget(self.lbl_heads, 3, 0)
        heads = QHBoxLayout()
        heads.setSpacing(4)
        heads.addWidget(self.btn_head_start)
        heads.addWidget(self.btn_head_end)
        grid.addLayout(heads, 3, 1)
        grid.addWidget(self.lbl_text, 4, 0)
        text_row = QHBoxLayout()
        text_row.setSpacing(4)
        text_row.addWidget(self.spin_font, stretch=1)
        for button in self.btn_ways.values():
            text_row.addWidget(button)
        grid.addWidget(self.cmb_font, 4, 1)
        grid.addLayout(text_row, 5, 0, 1, 2)
        grid.addWidget(QLabel("Pin to"), 6, 0)
        pins = QHBoxLayout()
        pins.setSpacing(0)
        pins.addWidget(self.btn_pin_image)
        pins.addWidget(self.btn_pin_window)
        grid.addLayout(pins, 6, 1)
        layout.addLayout(grid)
        layout.addWidget(rule())
        arrange = QGridLayout()
        arrange.setSpacing(3)
        for index, button in enumerate(
            (self.btn_front, self.btn_back, self.btn_duplicate,
             self.btn_delete, self.btn_undo, self.btn_redo)
        ):
            arrange.addWidget(button, index // 4, index % 4)
        layout.addLayout(arrange)
        layout.addWidget(rule())
        layout.addWidget(self.btn_clear_all)
        layout.addWidget(self.btn_done)
        self.setFixedWidth(self.sizeHint().width())

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if (
            watched is getattr(self, "lbl_target", None)
            and event.type() == QEvent.Type.StyleChange
        ):
            self._repaint_dash_icons()
        return super().eventFilter(watched, event)

    def _repaint_dash_icons(self) -> None:
        """Draw the line style pictures again in the current text color."""
        color = tokens().text
        if color == self._dash_text_color:
            return
        self._dash_text_color = color
        for index in range(self.cmb_dash.count()):
            self.cmb_dash.setItemIcon(
                index, _dash_icon(str(self.cmb_dash.itemData(index)))
            )

    # ------------------------------------------------------------ layer
    def _layer_signals(self, layer: DrawingLayer) -> tuple:
        return (
            (layer.selection_changed, self._refresh),
            (layer.shown_changed, self._refresh),
            (layer.tool_changed, self._tool_changed),
            (layer.changed, self._changed),
            (layer.active_changed, self._layer_active_changed),
        )

    def set_layer(self, layer: DrawingLayer | None, title: str = "") -> None:
        """Work on ``layer`` (None: no image window or graph)."""
        if layer is self.layer and layer is not None:
            self._set_target_text(title)
            return
        old = self.layer  # None too at first: its buttons are to be greyed
        self.layer = None
        if old is not None and not sip.isdeleted(old):  # (with its graph)
            for signal, slot in self._layer_signals(old):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            try:
                old.set_active(False)
            except RuntimeError:  # its window is already gone
                pass
        self.layer = layer
        if layer is not None:
            for signal, slot in self._layer_signals(layer):
                signal.connect(slot)
            if self.isVisible():
                layer.set_active(True)
        self._set_target_text(title)
        for widget in self._controls():
            widget.setEnabled(layer is not None)
        self._name_place(layer is not None and layer.on_graph)
        self._tool_changed(layer.tool() if layer is not None else "select")
        self._refresh()

    def _layer_active_changed(self, active: bool) -> None:
        """Another tool took the mouse (an ROI, a measurement): close."""
        if not active and self.isVisible() and not self._closing:
            self.close()

    def _set_target_text(self, title: str) -> None:
        if self.layer is None:
            text = "Click an image or a graph to draw"
        elif title:
            text = f"Drawing on: {title}"
        else:
            text = "Drawing on the window in front"
        # One line: long window titles are shortened in the middle.
        margins = self.layout().contentsMargins() if self.layout() else None
        width = self.width() - (
            margins.left() + margins.right() if margins is not None else 0
        )
        self.lbl_target.setText(
            self.lbl_target.fontMetrics().elidedText(
                text, Qt.TextElideMode.ElideMiddle, max(60, width)
            )
        )
        self.lbl_target.setToolTip(text)

    def _controls(self) -> list[QWidget]:
        return [
            *self.tool_buttons.values(),
            self.btn_line_color, self.spin_width, self.cmb_dash,
            self.chk_fill, self.btn_fill_color, self.spin_opacity,
            self.btn_head_start, self.btn_head_end, self.cmb_font, self.spin_font,
            *self.btn_ways.values(), self.btn_pin_image, self.btn_pin_window,
            self.btn_front, self.btn_back, self.btn_duplicate,
            self.btn_delete, self.btn_undo, self.btn_redo,
            self.btn_add_scale_bar, self.btn_add_color_wheel,
            self.btn_clear_all,
        ]

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        if self.layer is not None:
            self.layer.set_active(True)

    # ------------------------------------------------------------- keys
    @staticmethod
    def _edit_command(event) -> str | None:
        """⌘Z, ⇧⌘Z and ⌘A act on the drawing while the panel has the keys."""
        for sequence, name in (
            (QKeySequence.StandardKey.Undo, "undo"),
            (QKeySequence.StandardKey.Redo, "redo"),
            (QKeySequence.StandardKey.SelectAll, "select_all"),
        ):
            if event.matches(sequence):
                return name
        return None

    def event(self, event) -> bool:  # noqa: D102 (Qt API)
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and self.layer is not None
            and self._edit_command(event) is not None
        ):
            event.accept()  # not the Edit menu's Undo
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        """Keys pressed while the panel is in front go to the drawing."""
        if self.layer is not None:
            command = self._edit_command(event)
            if command is not None:
                getattr(self.layer, command)()
                self._refresh()
                event.accept()
                return
            if self.layer.handle_key(event):
                event.accept()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._closing = True
        try:
            if self.layer is not None:
                self.layer.set_active(False)
        finally:
            self._closing = False
        super().closeEvent(event)
        self.closed.emit()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self.layer is not None and not self.isVisible():
            self.layer.set_active(False)
        super().hideEvent(event)

    # ---------------------------------------------------------- actions
    def _call(self, name: str) -> None:
        if self.layer is not None:
            getattr(self.layer, name)()
            self._refresh()

    def _choose_tool(self, tool: str) -> None:
        if self.layer is not None:
            self.layer.set_tool(tool)

    def _tool_changed(self, tool: str) -> None:
        button = self.tool_buttons.get(tool)
        if button is not None and not button.isChecked():
            button.setChecked(True)
        self._update_relevance()

    def _choose_pin(self, pin: str) -> None:
        if self.layer is not None:
            self.layer.set_pin(pin)

    def _apply(self, changes: dict) -> None:
        if self._updating or self.layer is None:
            return
        self.layer.apply_style(changes)

    def _ask_color(self, start: str, title: str) -> QColor:
        # (The tools belong to the Data Browser: above the graph they draw on.)
        return ask_color(QColor(start), self, title, over=self.layer.parent())

    def _pick_line_color(self) -> None:
        color = self._ask_color(self._line_color, "Line and text color")
        if color.isValid():
            self._line_color = color.name()
            self.btn_line_color.setIcon(swatch_icon(self._line_color))
            self._apply({"line_color": self._line_color})

    def _pick_fill_color(self) -> None:
        color = self._ask_color(self._fill_color, "Fill color")
        if color.isValid():
            self._fill_color = color.name()
            self.btn_fill_color.setIcon(swatch_icon(self._fill_color))
            if not self.chk_fill.isChecked():
                self.chk_fill.setChecked(True)  # applies the colour
            else:
                self._apply({"fill_color": self._fill_color})

    def _fill_toggled(self, checked: bool) -> None:
        self.btn_fill_color.setEnabled(checked and self.layer is not None)
        self.spin_opacity.setEnabled(checked and self.layer is not None)
        self._apply({"fill_color": self._fill_color if checked else None})

    def _changed(self, _records) -> None:
        self._refresh()

    # ---------------------------------------------------------- display
    def _shown_style(self) -> dict:
        if self.layer is None:
            return dict(DEFAULT_STYLE)
        selected = self.layer.selected_records()
        if selected:
            return normalize_style(selected[0]["style"])
        return normalize_style(self.layer.default_style)

    def _refresh(self) -> None:
        style = self._shown_style()
        self._updating = True
        try:
            self._line_color = style["line_color"]
            self.btn_line_color.setIcon(swatch_icon(self._line_color))
            self.spin_width.setValue(float(style["line_width"]))
            index = self.cmb_dash.findData(style["dash"])
            self.cmb_dash.setCurrentIndex(max(0, index))
            filled = style["fill_color"] is not None
            if filled:
                self._fill_color = style["fill_color"]
            self.chk_fill.setChecked(filled)
            self.btn_fill_color.setIcon(swatch_icon(self._fill_color))
            self.spin_opacity.setValue(int(round(style["fill_opacity"] * 100)))
            self.btn_head_start.setChecked(bool(style["arrow_start"]))
            self.btn_head_end.setChecked(bool(style["arrow_end"]))
            self.spin_font.setValue(int(round(style["font_size"])))
            show_font(self.cmb_font, style["font"])
            for way, button in self.btn_ways.items():
                button.setChecked(style[way])
            pin = self.layer.pin if self.layer is not None else "image"
            if self.layer is not None:
                pins = {r["pin"] for r in self.layer.selected_records()}
                if len(pins) == 1:
                    pin = pins.pop()
            (self.btn_pin_window if pin == "window" else self.btn_pin_image
             ).setChecked(True)
        finally:
            self._updating = False
        enabled = self.layer is not None
        self.btn_fill_color.setEnabled(enabled and self.chk_fill.isChecked())
        self.spin_opacity.setEnabled(enabled and self.chk_fill.isChecked())
        has_selection = enabled and bool(self.layer.selected_ids())
        for button in (
            self.btn_front, self.btn_back, self.btn_duplicate, self.btn_delete
        ):
            button.setEnabled(has_selection)
        kinds = (
            {record["kind"] for record in self.layer.selected_records()}
            if has_selection else set()
        )
        if has_selection:  # a saved profile has one mark
            self.btn_duplicate.setEnabled(bool(kinds - {PROFILE_KIND}))
        # Saved profiles' marks are hidden, not deleted.
        self.btn_delete.setToolTip(
            f"{'Hide on image' if kinds == {PROFILE_KIND} else 'Delete'} ({native_shortcut_text('Backspace')})"
        )
        self.btn_undo.setEnabled(enabled and self.layer.can_undo())
        self.btn_redo.setEnabled(enabled and self.layer.can_redo())
        self.btn_clear_all.setEnabled(enabled and bool(self.layer.shown_items()))
        self._update_relevance()

    def _update_relevance(self) -> None:
        """Only the controls that matter for the selection (or the tool):
        arrow heads for lines, text size for text and scale bar labels, fill
        for shapes, text boxes and scale bar labels."""
        if self.layer is None:
            return
        kinds = {r["kind"] for r in self.layer.selected_records()}
        if not kinds:
            tool = self.layer.tool()
            kinds = (
                {"line"} if tool in ("line", "arrow")
                else {tool} if tool != "select" else {"line", "text"}
            )
        lines = "line" in kinds
        marks = {"distance", "angle", PROFILE_KIND}
        texts = bool(kinds & {"text", "scalebar", *marks})
        dashes = bool(kinds & {"line", "rectangle", "ellipse", "polygon", *marks})
        fills = bool(
            kinds & {"text", "rectangle", "ellipse", "polygon", "scalebar", *marks}
        )
        for widget in (self.lbl_heads, self.btn_head_start, self.btn_head_end):
            widget.setEnabled(lines)
        for widget in (self.lbl_text, self.cmb_font, self.spin_font, *self.btn_ways.values()):
            widget.setEnabled(texts)
        self.cmb_dash.setEnabled(dashes)
        self.chk_fill.setEnabled(fills)
        filled = fills and self.chk_fill.isChecked()
        self.btn_fill_color.setEnabled(filled)
        self.spin_opacity.setEnabled(filled)
