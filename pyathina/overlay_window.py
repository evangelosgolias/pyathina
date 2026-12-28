"""Graph > Overlay: two images on each other, to see where they agree.

The layout the user approved on 2026-12-24: the two datasets above the image,
four ways to compare them (Fade, Wipe, Blink, Difference), one slider that
belongs to the way chosen, and below it the shift of the second image.

Nothing here changes a dataset: the pictures are made once, of 8 bits, and
the slider and the line only change how they are painted. The numbers are in
:mod:`pyathina.overlay`.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QPainterPath
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QGraphicsRectItem,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.dataset_drops import accept_dataset_drops
from pyathina.drift import uneven_for
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.formatting import compact_number, no_unit, same_unit
from pyathina.layer_places import LayersSeen
from pyathina.models import ImageStack
from pyathina.overlay import (
    CLEAR,
    Difference,
    Layer,
    NotAligned,
    aligned_shift,
    common_rect,
    difference,
    laid,
    layer_of,
    shades,
    stored_shift,
)
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.settings import app_settings
from pyathina.theme import apply_plot_theme, set_button_role, set_label_role, tokens
from pyathina.ui_features import RefreshingComboBox, wrap_without_widening, set_spin_box_width
from pyathina.viewer import contrast_levels, image_axis_items

_SETTINGS_PREFIX = "overlay"
FADE, WIPE, BLINK, DIFFERENCE = MODES = ("fade", "wipe", "blink", "difference")
GRAY, RED_CYAN = COLORS = ("gray", "red_cyan")
_FULL = 1000  # of the slider
_MODE_TIPS = {
    FADE: "Mix the two with the slider: First at its left end, Second at its right end.",
    WIPE: "First on the left of a line, Second on its right. Drag the line, or use the slider.",
    BLINK: (
        "The two change places by themselves, about twice a second; the slider sets the speed. "
        "Space stops this and then changes them by hand; click Blink to start it again."
    ),
    DIFFERENCE: (
        "First minus Second: white where they are equal, red where First is higher, blue where Second is. "
        "The line under the image says how they were made comparable. The slider sets the contrast."
    ),
}
_COLOR_TIP = (
    "Red / cyan: First in red, Second in cyan. In Fade, with the slider in the middle, everything the two "
    "have in common is gray."
)
_ALT = "⌥ arrows" if sys.platform == "darwin" else "Alt + arrows"


def _ramp(red: float, green: float, blue: float) -> np.ndarray:
    """The colours of the shades 0 to 254, black to this one."""
    table = np.zeros((256, 4), dtype=np.uint8)
    table[:CLEAR, :3] = np.round(np.arange(CLEAR)[:, None] * (np.array((red, green, blue)) * 255 / 254))
    table[:CLEAR, 3] = 255
    return table


def _blue_white_red() -> np.ndarray:
    table = np.zeros((256, 4), dtype=np.uint8)
    table[:CLEAR] = pg.colormap.get("CET-D1").getLookupTable(nPts=CLEAR, alpha=True, mode="byte")
    table[127, :3] = 255  # zero
    return table


class _Picture(pg.ImageItem):
    """An image of :func:`~pyathina.overlay.shades`, painted in ``parts``: an
    area of the graph (None: all of it) and how opaque the image is there."""

    def __init__(self) -> None:
        super().__init__(axisOrder="row-major")
        self.parts: list[tuple[QPainterPath | None, float]] = []

    def show_parts(self, *parts: tuple[QPainterPath | None, float]) -> None:
        self.parts = [part for part in parts if part[1] > 0]
        self.update()

    def paint(self, painter, *args) -> None:
        if self.image is None:
            return
        for area, opacity in self.parts:
            painter.save()
            if area is not None:
                painter.setClipPath(self.mapFromParent(area), Qt.ClipOperation.IntersectClip)
            painter.setOpacity(painter.opacity() * opacity)
            super().paint(painter, *args)
            painter.restore()


def _with_shift(event) -> bool:
    return event.button() == Qt.MouseButton.LeftButton and bool(
        event.modifiers() & Qt.KeyboardModifier.ShiftModifier
    )


class _View(pg.ViewBox):
    """The graph's area; dragging with Shift moves the second image."""

    shift_dragged = pyqtSignal(QPointF, bool)  # from where it began, in the graph's units; the first step
    _shifting = False

    def mouseDragEvent(self, event, axis=None) -> None:  # noqa: N802 (pyqtgraph API)
        if event.isStart():  # Shift pressed or let go on the way changes nothing
            self._shifting = axis is None and _with_shift(event)
        if self._shifting:
            event.accept()
            moved = self.mapToView(event.pos()) - self.mapToView(event.buttonDownPos())
            self.shift_dragged.emit(moved, event.isStart())
            return
        super().mouseDragEvent(event, axis=axis)


class _Line(pg.InfiniteLine):
    """The line of Wipe; a drag with Shift that begins on it moves the second
    image, as everywhere else."""

    _shifting = False

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.isStart():
            self._shifting = _with_shift(event)
        if self._shifting:
            event.currentItem = self.getViewBox()  # its places are in this one's pixels
            event.currentItem.mouseDragEvent(event)
            return
        super().mouseDragEvent(event)


class _Graph(pg.PlotWidget):
    """The graph; its keys are the window's."""

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        event.ignore()


@dataclass
class _Shown:
    """One of the two images, as it was read."""

    item: Any
    stack: ImageStack
    index: int
    layer: Layer
    levels: tuple[float, float] | None = None
    automatic: tuple[bool, tuple[float, float]] | None = None  # (µ ± 3σ, the levels)


class _Row:
    """The choice of one image: a dataset and its layer."""

    def __init__(self, title: str, fill: Callable[[], None]) -> None:
        self.label = QLabel(title)
        self.combo = RefreshingComboBox(fill)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(7)
        self.layer = QSpinBox()
        self.layer.setRange(0, 0)
        self.layer.setKeyboardTracking(False)
        self.layer.setToolTip(f"{title}: which layer of the stack (from 0)")
        self.layer.hide()

    def item_id(self) -> str:
        return str(self.combo.currentData() or "")


def _rect_path(rect: QRectF) -> QPainterPath:
    path = QPainterPath()
    path.addRect(rect)
    return path


class OverlayWindow(QMainWindow):
    """Two images on each other."""

    closed = pyqtSignal(object)

    def __init__(
        self,
        parent=None,
        *,
        image_items: Callable[[], list],
        item_for: Callable[[str], Any],
        list_names: Callable[[list], list[str]],
        layer_for: Callable[[Any], int],
        levels_for: Callable[[Any, int], tuple[tuple[float, float] | None, bool]],
        run: Callable[[Callable, str], Any],
        save_moved: Callable[[str, tuple[float, float]], str],
    ) -> None:
        """``levels_for(item, layer)``: the levels of its own window, or None,
        and whether automatic ones are µ ± 3σ. ``run(work, title)``: the
        result of ``work(progress)``, which takes a while. ``save_moved(id,
        (dy, dx))`` saves a dataset moved and gives the name of the new one."""
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Overlay")
        self._image_items, self._item_for, self._list_names = image_items, item_for, list_names
        self._layer_for, self._levels_for, self._run, self._save = layer_for, levels_for, run, save_moved
        self._shown: list[_Shown | None] = [None, None]
        self._layers_seen = (LayersSeen(), LayersSeen())
        self._laid: tuple[Layer, Layer] | None = None  # the second one where it belongs, not moved
        self._own_axes = True
        self._difference: Difference | None = None
        self._outline: tuple | None = None  # of the images when the zoom was set
        self._mode, self._colors = FADE, GRAY
        self._slider_at = dict.fromkeys(MODES, _FULL // 2)
        self._second_in_front = False  # of Blink
        self._by_hand = False
        self._drag_from = (0.0, 0.0)
        self._message: tuple[str, bool] = ("", False)  # and whether it is a warning
        self._blink = QTimer(self)
        self._blink.timeout.connect(self._change_places)
        self._later = QTimer(self)  # one drawing for several moves of the mouse
        self._later.setSingleShot(True)
        self._later.setInterval(0)
        self._later.timeout.connect(self._lay)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        top = QHBoxLayout()
        self.rows = [_Row("First", lambda: self._fill(0)), _Row("Second", lambda: self._fill(1))]
        for index, row in enumerate(self.rows):
            top.addWidget(row.label)
            top.addWidget(row.combo, stretch=1)
            top.addWidget(row.layer)
            row.combo.currentIndexChanged.connect(lambda _index, i=index: self._chosen(i))
            row.combo.activated.connect(lambda _index: self.graph.setFocus())
            row.layer.valueChanged.connect(lambda _value: self.refresh())
        self.btn_exchange = QPushButton("⇄")
        self.btn_exchange.setToolTip("Exchange First and Second")
        self.btn_exchange.setAccessibleName("Exchange First and Second")
        self.btn_exchange.clicked.connect(lambda _checked=False: self.exchange())
        top.addWidget(self.btn_exchange)
        layout.addLayout(top)
        accept_dataset_drops(*(row.combo for row in self.rows))

        ways = QHBoxLayout()
        self._mode_group = QButtonGroup(self)
        self.mode_buttons: dict[str, QPushButton] = {}
        for mode in MODES:
            button = QPushButton(mode.capitalize())
            button.setCheckable(True)
            button.setToolTip(_MODE_TIPS[mode])
            set_button_role(button, "toggle")
            button.clicked.connect(lambda _checked=False, m=mode: self.set_mode(m))
            self._mode_group.addButton(button)
            self.mode_buttons[mode] = button
            ways.addWidget(button)
        ways.addStretch(1)
        self.lbl_colors = QLabel("Colors")
        self.cmb_colors = QComboBox()
        self.cmb_colors.addItem("Gray", GRAY)
        self.cmb_colors.addItem("Red / cyan", RED_CYAN)
        self.cmb_colors.setToolTip(_COLOR_TIP)
        self.cmb_colors.activated.connect(lambda _index: self.set_colors(self.cmb_colors.currentData()))
        ways.addWidget(self.lbl_colors)
        ways.addWidget(self.cmb_colors)
        layout.addLayout(ways)

        self.view = _View()
        self.graph = _Graph(viewBox=self.view, axisItems=image_axis_items("left", "bottom"))
        self.graph.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        apply_plot_theme(self.graph)
        add_corner_copy_button(self.graph)
        self.graph.setMinimumSize(240, 200)
        self.graph.getPlotItem().layout.setContentsMargins(1, 8, 8, 1)  # room for the numbers at the ends
        self.view.invertY(True)
        self.view.setAspectLocked(True)
        self.view.shift_dragged.connect(self._shift_dragged)
        # Under two colours that add up there is black, not the graph's paper.
        self._grounds = [QGraphicsRectItem(), QGraphicsRectItem()]
        for ground in self._grounds:
            ground.setPen(pg.mkPen(None))
            ground.setBrush(pg.mkBrush("k"))
            ground.setZValue(-1)
            self.view.addItem(ground, ignoreBounds=True)
        self.pictures = [_Picture(), _Picture()]
        self.difference_picture = _Picture()
        for z, picture in enumerate((*self.pictures, self.difference_picture)):
            picture.setZValue(z)
            self.view.addItem(picture)
        self.line = _Line(angle=90, movable=True, pen=pg.mkPen(tokens().accent, width=3))
        self.line.setHoverPen(pg.mkPen(tokens().accent, width=5))
        self.line.setZValue(10)
        self.line.sigDragged.connect(lambda _line: self._line_dragged())
        self.view.addItem(self.line, ignoreBounds=True)
        self.tag = pg.TextItem(color="w", fill=pg.mkBrush(0, 0, 0, 160))  # Blink: which one it is
        self.tag.setParentItem(self.view)
        self.tag.setPos(6, 6)
        self.tag.setZValue(20)
        layout.addWidget(self.graph, stretch=1)

        along = QHBoxLayout()
        self.lbl_left, self.lbl_right, self.lbl_value = QLabel(), QLabel(), QLabel()
        set_label_role(self.lbl_value, "hint")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, _FULL)
        self.slider.setSingleStep(_FULL // 100)
        self.slider.setPageStep(_FULL // 10)
        self.slider.valueChanged.connect(self._slid)
        along.addWidget(self.lbl_left)
        along.addWidget(self.slider, stretch=1)
        along.addWidget(self.lbl_right)
        along.addWidget(self.lbl_value)
        layout.addLayout(along)

        moving = QHBoxLayout()
        moving.addWidget(QLabel("Move second"))
        self.spin_x, self.spin_y = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, way in ((self.spin_x, "to the right (x)"), (self.spin_y, "down (y)")):
            spin.setRange(-99999.0, 99999.0)
            spin.setDecimals(2)
            spin.setSuffix(" px")
            spin.setKeyboardTracking(False)
            spin.setSizePolicy(spin.sizePolicy().horizontalPolicy().Fixed, spin.sizePolicy().verticalPolicy())
            set_spin_box_width(spin, spin.fontMetrics().horizontalAdvance("-8888.88 px") + 34)
            spin.setToolTip(
                f"Second moved {way}, in its own pixels. Shift-drag on the image and {_ALT} (with Shift: ten) "
                "move it by whole pixels."
            )
            spin.valueChanged.connect(lambda _value: self._shift_typed())
            spin.installEventFilter(self)
            moving.addWidget(spin)
        self.btn_align = QPushButton("Align")
        self.btn_align.setToolTip(
            "Measure the shift that puts Second onto First, from where it is now. It is measured on the edges in "
            "both, so what is bright in one may be dark in the other. When no shift is sure, nothing moves."
        )
        self.btn_align.clicked.connect(lambda _checked=False: self.align())
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setToolTip("Put Second back where it was")
        self.btn_reset.clicked.connect(lambda _checked=False: self.set_shift(0.0, 0.0))
        self.btn_save = QPushButton("Save Moved")
        self.btn_save.setToolTip(
            "Save Second, moved, as a new dataset beside it; a stack with all its layers. Whole pixels keep the "
            "values, parts of a pixel are interpolated as Preferences say. The original stays as it is."
        )
        self.btn_save.clicked.connect(lambda _checked=False: self.save_moved())
        moving.addWidget(self.btn_align)
        moving.addWidget(self.btn_reset)
        moving.addStretch(1)
        moving.addWidget(self.btn_save)
        layout.addLayout(moving)
        for button in (self.btn_exchange, self.btn_align, self.btn_reset):
            set_button_role(button, "neutral")
        set_button_role(self.btn_save, "primary")
        # Clicked, they leave the keys to the image (Space pressed them again).
        for widget in (*self.mode_buttons.values(), self.btn_exchange, self.btn_align, self.btn_reset, self.btn_save,
                       self.slider):
            widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)

        self.lbl_note, self.lbl_hint = plain_label(), plain_label()
        set_label_role(self.lbl_hint, "hint")
        for label in (self.lbl_note, self.lbl_hint):
            layout.addWidget(wrap_without_widening(label))
        self.setCentralWidget(central)

        settings = app_settings()
        colors = str(settings.value(f"{_SETTINGS_PREFIX}/colors", GRAY))
        self._colors = colors if colors in COLORS else GRAY
        self.cmb_colors.setCurrentIndex(self.cmb_colors.findData(self._colors))
        try:
            width, height = (int(value) for value in str(settings.value(f"{_SETTINGS_PREFIX}/size", "")).split("x"))
        except ValueError:
            width, height = 560, 690
        self.resize(max(300, min(width, 6000)), max(300, min(height, 4000)))
        for index in (0, 1):
            self._fill(index)
        mode = str(settings.value(f"{_SETTINGS_PREFIX}/mode", FADE))
        self.set_mode(mode if mode in MODES else FADE)
        self.graph.setFocus()

    # -------------------------------------------------------------- the images
    def item_ids(self) -> tuple[str, str]:
        return self.rows[0].item_id(), self.rows[1].item_id()

    def set_images(self, first: str = "", second: str = "") -> None:
        for index, item_id in enumerate((first, second)):
            combo = self.rows[index].combo
            self._fill(index)
            with signals_blocked(combo):
                combo.setCurrentIndex(max(0, combo.findData(str(item_id))))
            self._chosen(index, refresh=False)
        self.refresh()

    def _fill(self, index: int) -> None:
        combo = self.rows[index].combo
        current = self.rows[index].item_id()
        items = self._image_items()
        with signals_blocked(combo):
            combo.clear()
            combo.addItem("(none)", "")
            for item, name in zip(items, self._list_names(items)):
                combo.addItem(name, str(item.item_id))
            combo.setCurrentIndex(max(0, combo.findData(current)))
        combo.setToolTip(combo.currentText())

    def _chosen(self, index: int, *, refresh: bool = True) -> None:
        """Another dataset: the layer its window shows; the second one lies
        where it belongs again."""
        row = self.rows[index]
        row.combo.setToolTip(row.combo.currentText())
        item = self._item_for(row.item_id())
        with signals_blocked(row.layer):
            if item is not None and item.stack is not None:
                row.layer.setMaximum(max(0, item.stack.n_images - 1))
                row.layer.setValue(int(self._layer_for(item)))
        if index == 1:
            self._put_shift(0.0, 0.0)
        self._message = ("", False)
        if refresh:
            self.refresh()

    def exchange(self) -> None:
        """First and Second change places, and lie on each other as before."""
        (first, second), layers = self.item_ids(), [row.layer.value() for row in self.rows]
        shift, laid_ = self.shift(), self._laid
        self.set_images(second, first)
        for row, layer in zip(self.rows, reversed(layers)):
            with signals_blocked(row.layer):
                row.layer.setValue(layer)
        if laid_ is not None:
            sizes = [one.pixel_size() for one in laid_]
            self._put_shift(*(-by * second / first for by, first, second in zip(shift, *sizes)))
        self.refresh()

    def experiment_changed(self) -> None:
        """Datasets were added, renamed or removed."""
        before = self.item_ids()
        for index in (0, 1):
            self._fill(index)
        if self.item_ids()[1] != before[1]:
            self._put_shift(0.0, 0.0)
        self.refresh()

    def data_changed(self, item_ids) -> None:
        """The values or the axes of these datasets were changed."""
        for index, item_id in enumerate(self.item_ids()):
            if item_id in item_ids:
                self._shown[index] = None
        self.refresh()

    def _read(self, index: int) -> bool:
        """Take one of the images as it is now; whether that is another picture."""
        row, before = self.rows[index], self._shown[index]
        item = self._item_for(row.item_id()) if row.item_id() else None
        stack = None if item is None else item.stack
        if stack is None or stack.is_empty:
            row.layer.hide()
            self._shown[index] = None
            return True
        [(layer, there)] = self._layers_seen[index].follow(item, [row.layer.value()])
        with signals_blocked(row.layer):
            row.layer.setMaximum(stack.n_images - 1)
            row.layer.setValue(layer)
        if not there:
            self._message = (f"The layer shown of {item.name} is gone: this is the nearest one.", True)
        row.layer.setVisible(stack.n_images > 1)
        shown = before
        if before is None or before.stack is not stack or before.index != row.layer.value():
            shown = _Shown(item, stack, row.layer.value(), layer_of(stack, row.layer.value()))
        levels, mean_sigma = self._levels_for(item, shown.index)
        if levels is None:
            if shown.automatic is None or shown.automatic[0] != mean_sigma:
                finite = shown.layer.values[np.isfinite(shown.layer.values)]
                found = contrast_levels(finite, mean_sigma=mean_sigma) if finite.size else (0.0, 1.0)
                shown.automatic = (mean_sigma, found)
            levels = shown.automatic[1]
        levels = tuple(float(level) for level in levels)
        if shown is before and shown.levels == levels:
            return False
        shown.levels = levels
        self._shown[index] = shown
        self.pictures[index].setImage(shades(shown.layer.values, *levels), autoLevels=False, levels=(0, 255))
        return True

    def refresh(self) -> None:
        """Show the two datasets as they are now, with the contrast of their
        windows."""
        if any([self._read(0), self._read(1)]):
            first, second = self._shown
            if first is not None and second is not None:
                *both, self._own_axes = laid(first.layer, second.layer)
                self._laid = tuple(both)
            else:
                self._laid = None
            self._show_colors()
            self._lay()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.refresh()  # with the contrast their windows have now

    # ------------------------------------------------------------- how they lie
    def _placed(self) -> list[Layer | None]:
        """The two on the axes of the graph, the second one moved."""
        if self._laid is not None:
            return [self._laid[0], self._laid[1].moved(self.shift())]
        return [None if shown is None else shown.layer for shown in self._shown]

    def _lay(self) -> None:
        self._later.stop()
        placed = self._placed()
        for picture, ground, one in zip(self.pictures, self._grounds, placed):
            if one is not None:
                picture.setRect(QRectF(*one.rect))
                ground.setRect(QRectF(*one.rect))
        there = [one for one in placed if one is not None]
        for side, axis in (("bottom", 0), ("left", 1)):
            self.graph.setLabel(side, there[0].labels[axis] if there else "")
        # The zoom stays unless other images came (not: the second one moved).
        outline = tuple(one.rect for one in (self._laid or there))
        if outline != self._outline and there:
            whole = self._whole(outline)
            self.view.setRange(whole, padding=0.0)
        self._outline = outline
        self._difference = None
        if self._mode == DIFFERENCE and self._laid is not None:
            self._difference = difference(*placed)
        self._paint_difference()
        if self._difference is not None:  # (a rectangle needs the image first)
            self.difference_picture.setRect(QRectF(*self._difference.rect))
        self._paint()
        self._show_state()

    @staticmethod
    def _whole(rects) -> QRectF:
        whole = QRectF()
        for rect in rects:
            whole = whole.united(QRectF(*rect))
        return whole

    # ------------------------------------------------------------- the four ways
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._message = ("", False)
        self._by_hand = False
        for key, button in self.mode_buttons.items():
            button.setChecked(key == mode)
        with signals_blocked(self.slider):
            self.slider.setValue(self._slider_at[mode])
        left, right = {BLINK: ("Slow", "Fast"), DIFFERENCE: ("Contrast", "")}.get(mode, ("First", "Second"))
        self.lbl_left.setText(left)
        self.lbl_right.setText(right)
        self.lbl_right.setVisible(bool(right))
        self.line.setVisible(mode == WIPE)
        for widget in (self.lbl_colors, self.cmb_colors):
            widget.setEnabled(mode != DIFFERENCE)
        self._run_blink()
        app_settings().setValue(f"{_SETTINGS_PREFIX}/mode", mode)
        self.refresh()
        self._lay()

    def colors(self) -> str:
        return self._colors

    def set_colors(self, colors: str) -> None:
        self._colors = str(colors)
        self.cmb_colors.setCurrentIndex(self.cmb_colors.findData(self._colors))
        app_settings().setValue(f"{_SETTINGS_PREFIX}/colors", self._colors)
        self._show_colors()
        self._paint()

    def _show_colors(self) -> None:
        tables = (_ramp(1, 0, 0), _ramp(0, 1, 1)) if self._colors == RED_CYAN else (_ramp(1, 1, 1),) * 2
        for picture, table in zip(self.pictures, tables):
            picture.setLookupTable(table)

    def fraction(self) -> float:
        """The slider of this way to compare, from 0 to 1."""
        return self._slider_at[self._mode] / _FULL

    def set_fraction(self, fraction: float) -> None:
        self.slider.setValue(round(min(max(float(fraction), 0.0), 1.0) * _FULL))

    def _slid(self, value: int) -> None:
        self._slider_at[self._mode] = value
        if self._mode == BLINK:
            self._run_blink()
        elif self._mode == DIFFERENCE:
            self._paint_difference()
        self._paint()
        self._show_value()

    def _line_dragged(self) -> None:
        whole = self._whole(one.rect for one in self._placed() if one is not None)
        if whole.width() > 0:
            self.set_fraction((self.line.value() - whole.left()) / whole.width())

    def _paint(self) -> None:
        """What of the two pictures is painted, and how opaque; nothing is
        calculated anew here."""
        first, second = self.pictures
        both, mode, at = self._laid is not None, self._mode, self.fraction()
        adding = both and mode == FADE and self._colors == RED_CYAN
        for ground in self._grounds:
            ground.setVisible(adding)
        ways = QPainter.CompositionMode
        second.setCompositionMode(ways.CompositionMode_Plus if adding else ways.CompositionMode_SourceOver)
        self.difference_picture.show_parts((None, 1.0 if self._difference is not None else 0.0))
        self.tag.setVisible(both and mode == BLINK)
        if not both:
            for picture, shown in zip(self.pictures, self._shown):
                picture.show_parts((None, 1.0 if shown is not None else 0.0))
            return
        if mode == FADE and adding:
            first.show_parts((None, min(1.0, 2 - 2 * at)))
            second.show_parts((None, min(1.0, 2 * at)))
        elif mode == FADE:
            # Under the second image the first one is whole: their mix is as
            # bright as they are. Beside it, it fades out alone.
            area = _rect_path(self._grounds[1].rect())
            beside = _rect_path(self._grounds[0].rect()).subtracted(area)
            first.show_parts((area, 1.0 if at < 1 else 0.0), (beside, 1 - at))
            second.show_parts((None, at))
        elif mode == WIPE:
            whole = self._grounds[0].rect().united(self._grounds[1].rect())
            x = whole.left() + at * whole.width()
            if self.line.value() != x and not self.line.moving:
                self.line.setValue(x)
            first.show_parts((_rect_path(QRectF(whole.left(), whole.top(), x - whole.left(), whole.height())), 1.0))
            second.show_parts((_rect_path(QRectF(x, whole.top(), whole.right() - x, whole.height())), 1.0))
        elif mode == BLINK:
            first.show_parts((None, 0.0 if self._second_in_front else 1.0))
            second.show_parts((None, 1.0 if self._second_in_front else 0.0))
            row = self.rows[int(self._second_in_front)]
            layer = f", layer {row.layer.value()}" if row.layer.maximum() else ""
            self.tag.setText(f"{row.label.text()}: {row.combo.currentText()}{layer}")
        else:
            first.show_parts()
            second.show_parts()

    def _difference_level(self) -> float:
        """The difference of the strongest colour: in the middle of the slider
        nearly all of it has room, at its ends four times more or less."""
        return self._difference.level * 4.0 ** (1 - 2 * self.fraction())

    def _paint_difference(self) -> None:
        if self._difference is None:
            return
        level = self._difference_level()
        self.difference_picture.setImage(
            shades(self._difference.values, -level, level), autoLevels=False, levels=(0, 255), lut=_blue_white_red()
        )

    # ---------------------------------------------------------------- blinking
    def _interval(self) -> int:
        """How long each image shows, in ms: 500 in the middle."""
        return round(1250 * 0.16 ** (self._slider_at[BLINK] / _FULL))

    def _run_blink(self) -> None:
        if self._mode == BLINK and not self._by_hand and self.isVisible() and not self.isMinimized():
            self._blink.start(self._interval())
        else:
            self._blink.stop()

    def _change_places(self) -> None:
        self._second_in_front = not self._second_in_front
        self._paint()

    def space_pressed(self) -> None:
        """Space: blink; then stop, and change the two by hand."""
        if self._mode != BLINK:
            self.set_mode(BLINK)
            return
        if not self._by_hand:
            self._by_hand = True
            self._run_blink()
            self._show_state()
        self._change_places()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._run_blink()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().hideEvent(event)
        self._blink.stop()

    # ---------------------------------------------------------- moving the second
    def shift(self) -> tuple[float, float]:
        """How far the second image is moved to the right and down, in its
        own pixels."""
        return self.spin_x.value(), self.spin_y.value()

    def _put_shift(self, dx: float, dy: float) -> None:
        with signals_blocked(self.spin_x, self.spin_y):
            self.spin_x.setValue(dx + 0.0)
            self.spin_y.setValue(dy + 0.0)

    def set_shift(self, dx: float, dy: float) -> None:
        self._put_shift(dx, dy)
        self._shift_typed()

    def _shift_typed(self) -> None:
        self._message = ("", False)
        self._show_state()
        self._later.start()

    def _shift_dragged(self, moved: QPointF, begins: bool) -> None:
        if self._laid is None:
            return
        if begins:
            self._drag_from = self.shift()
        across, down = self._laid[1].pixel_size()
        self.set_shift(
            float(round(self._drag_from[0] + moved.x() / across)), float(round(self._drag_from[1] + moved.y() / down))
        )

    def align(self) -> None:
        self.refresh()
        if self._laid is None:
            return
        first, second = self._laid
        try:
            found = self._run(lambda progress: aligned_shift(first, second, self.shift(), progress=progress), "Align")
        except NotAligned as error:
            self._say(f"Not moved. {error}", warning=True)
            return
        except ValueError as error:  # Cancel
            self._say(str(error))
            return
        self._put_shift(*found)
        self._lay()
        self._say(f"Aligned: {self.spin_x.text()} in x, {self.spin_y.text()} in y.")

    def save_moved(self) -> None:
        """The second dataset, moved, as a new one beside it."""
        self.refresh()  # never of data that were replaced
        shown = self._shown[1]
        if shown is None or not any(self.shift()):
            return
        by = stored_shift(shown.layer, self.shift())
        axis = uneven_for(shown.stack, by)
        if axis:  # moved by so many of its pixels, it lay elsewhere than here
            pixels = "columns" if axis == "x" else "rows"
            self._say(
                f"Not saved: the steps of {axis} are uneven, so its pixels cannot all move by one length. "
                f"Resample it to another number of {pixels} first: the steps are even then.", warning=True,
            )
            return
        try:
            name = self._save(self.item_ids()[1], by)
        except ValueError as error:  # Cancel
            self._say(str(error))
            return
        self._say(f"Saved {name}.")

    # ---------------------------------------------------------------- the texts
    def _say(self, text: str, *, warning: bool = False) -> None:
        self._message = (text, warning)
        self._show_state()

    def _note(self) -> tuple[str, bool]:
        """The line under the image, and whether it is a warning."""
        if self._laid is None:
            return ("Choose two images." if self._shown == [None, None] else "Choose a second image."
                    if self._shown[1] is None else "Choose a first image."), False
        first, second = self._placed()
        if common_rect(first, second) is None:
            lying = "The two images do not overlap" + (" on their axes." if self._own_axes else ".")
            return " ".join(filter(None, (self._message[0], lying))), True
        units = [unit for shown in self._shown for unit in shown.layer.units]
        in_pixels = all(no_unit(unit) or same_unit(unit, "px") for unit in units)
        if in_pixels:
            lying = "Laid on each other by pixels."
        elif not self._own_axes:
            lying = "Laid on each other by pixels: their axes have no common unit."
        else:
            lying = f"Laid on each other by their axes ({first.units[0]})."
        parts = [self._message[0], lying]
        if self._mode == DIFFERENCE:
            made = self._difference
            parts.append(f"{made.text}." if made is not None else "No pixel has a value in both.")
        if any(complex_data.is_complex(shown.stack) for shown in self._shown):
            parts.append("Complex values: the amplitude.")
        return " ".join(filter(None, parts)), self._message[1]

    def _show_state(self) -> None:
        text, warning = self._note()
        set_label_role(self.lbl_note, "warning" if warning else "hint")
        self.lbl_note.setText(text)
        self.lbl_note.setToolTip(text)
        keys = {
            FADE: "← → change the mix, Space blinks.",
            WIPE: "Drag the line or use ← →, Space blinks.",
            BLINK: "Space changes them, Blink starts again." if self._by_hand
            else "← → set the speed, Space changes them.",
            DIFFERENCE: "← → change the contrast, Space blinks.",
        }[self._mode]
        self.lbl_hint.setText(f"{keys} Shift-drag or {_ALT} move the second image.")
        both, moved = self._laid is not None, any(self.shift())
        for widget in (self.spin_x, self.spin_y, self.btn_align):
            widget.setEnabled(both)
        self.btn_reset.setEnabled(moved)
        self.btn_save.setEnabled(both and moved)
        self._show_value()

    def _show_value(self) -> None:
        if self._mode == BLINK:
            text = f"{self._interval() / 1000:.2f} s"
        elif self._mode == DIFFERENCE:
            text = f"± {compact_number(self._difference_level(), 2)}" if self._difference is not None else ""
        else:
            text = f"{100 * self.fraction():.0f} %"
        # As wide as its longest text: the slider's end does not dance.
        self.lbl_value.setMinimumWidth(self.lbl_value.fontMetrics().horizontalAdvance("100 %") + 2)
        self.lbl_value.setText(text)

    # -------------------------------------------------------------------- keys
    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        """Alt + arrow keys move the image also while a number is typed: the
        box would step its own number for up and down."""
        if (
            event.type() == QEvent.Type.KeyPress and event.modifiers() & Qt.KeyboardModifier.AltModifier
            and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down)
        ):
            watched.interpretText()  # what is typed counts first
            self.keyPressEvent(event)
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        ten = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        others = modifiers & ~Qt.KeyboardModifier.ShiftModifier
        step = {
            Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1),
        }.get(Qt.Key(event.key()))
        if event.key() == Qt.Key.Key_Space and not modifiers:
            if not event.isAutoRepeat():
                self.space_pressed()
        elif step is not None and others == Qt.KeyboardModifier.AltModifier:
            if self._laid is not None:
                self.set_shift(*(at + (10 if ten else 1) * by for at, by in zip(self.shift(), step)))
        elif step is not None and step[0] and not others:
            self.slider.setValue(self.slider.value() + step[0] * (_FULL // 100) * (10 if ten else 1))
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def refresh_look(self) -> None:
        """Another theme."""
        apply_plot_theme(self.graph)
        self.line.setPen(pg.mkPen(tokens().accent, width=3))
        self.line.setHoverPen(pg.mkPen(tokens().accent, width=5))

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not (self.isMaximized() or self.isFullScreen()):
            app_settings().setValue(f"{_SETTINGS_PREFIX}/size", f"{self.width()}x{self.height()}")
        self._blink.stop()
        self._later.stop()
        self.closed.emit(self)
        super().closeEvent(event)
