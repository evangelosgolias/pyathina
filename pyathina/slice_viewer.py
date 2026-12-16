"""View > Slice Viewer: a stack cut along its rows, columns and layers.

Three linked views side by side (layout A, the user's pick of 2026-12-16,
after their Igor window for band maps): the layers against x, the layers
against y, and one layer. With the energy along the layers it points up in
the first two. Every cut has a colour: its view's frame, and the line in the
other two views that shows where it is taken. Dragging a line, clicking in a
view, the wheel, the arrow keys and the boxes above the views move the cuts.

:func:`slice_values` is what a view shows and :func:`slice_stack` the dataset
saved of it: the same numbers, with the axes and metadata of the stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
import pyqtgraph.exporters
import xarray as xr
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.experiment import DRAWING_METADATA_KEY
from pyathina.formatting import compact_number
from pyathina.image_operations import (
    angle_period,
    average_stack,
    circular_block_mean,
    rotate_axes,
    select_stack_layers,
)
from pyathina.info_cursor import ImageReadout, InfoCursor, insert_bar_after
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.settings import app_settings
from pyathina.theme import apply_plot_theme, tokens
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.ui_features import ElidedLabel, set_spin_box_width
from pyathina.viewer import (
    HistogramLevelControls,
    VisibleHistogramImageItem,
    build_histogram_row,
    contrast_levels,
    image_axis_items,
    install_layer_wheel_control,
    style_histogram_gradient_ticks,
)

Y_UP_KEY = "slice_viewer/y_up"
MAX_AVERAGE = 999


@dataclass(frozen=True)
class Cut:
    """One view: the axis it is taken across, and the two it shows."""

    axis: str
    across: str  # its horizontal axis
    up: str  # its vertical axis
    colour: str
    # rotate_axes' order that brings the cut's axis to the layers.
    order: str


CUTS = (
    Cut("y", "x", "z", "#2a9d63", "XZY"),
    Cut("x", "y", "z", "#d1495b", "YZX"),
    Cut("z", "x", "y", "#3b7be8", "XYZ"),
)
CUT_OF = {cut.axis: cut for cut in CUTS}
_DIMENSION = {"z": 0, "y": 1, "x": 2}


# ------------------------------------------------------------- the numbers
def averaged_range(index: int, width: int, size: int) -> tuple[int, int]:
    """(first, last) of the ``width`` slices around ``index``, of which those
    beyond an end of the data are left out. An even width has its extra
    slice on the far side."""
    width = max(1, int(width))
    first = int(index) - (width - 1) // 2
    return max(0, first), min(int(size) - 1, first + width - 1)


def slice_values(stack: ImageStack, axis: str, index: int, width: int = 1) -> np.ndarray:
    """The cut across ``axis`` at ``index``, averaged over ``width`` slices:
    rows along the view's vertical axis, columns along its horizontal one.
    Averages are those of Average Stack (of angles the circular mean)."""
    dimension = _DIMENSION[axis]
    data = np.asarray(stack.data)
    first, last = averaged_range(index, width, data.shape[dimension])
    part = np.moveaxis(data, dimension, 0)[first : last + 1]
    if part.shape[0] == 1:
        return part[0]
    period = angle_period(stack)
    if period is not None:
        return circular_block_mean(part, (part.shape[0], 1, 1), period)[0]
    return np.mean(part, axis=0, dtype=complex_data.working_dtype(part.dtype))


def slice_stack(stack: ImageStack, axis: str, index: int, width: int = 1) -> ImageStack:
    """The cut of :func:`slice_values` as a dataset of one image. Its layer
    coordinate is where the cut was taken (the mean of those averaged)."""
    cut = CUT_OF[axis]
    size = stack.data.shape[_DIMENSION[axis]]
    first, last = averaged_range(index, width, size)
    if axis == "z":
        part = select_stack_layers(stack, list(range(first, last + 1)), source_name=stack.name)
    else:
        # Only the slices needed: the whole stack may not fit twice.
        few = stack.data_array.isel({axis: slice(first, last + 1)})
        few = xr.DataArray(
            few.data,
            dims=few.dims,
            coords=few.coords,
            attrs={
                key: value
                for key, value in stack.data_array.attrs.items()
                # Drawn on the layers, not on a cut through them.
                if key not in (DRAWING_METADATA_KEY, MEASUREMENT_METADATA_KEY)
            },
        )
        part = rotate_axes(ImageStack.from_xarray(few, name=stack.name, source_path=stack.source_path), cut.order)
        # An axis without a name would take that of its new place.
        for new, old in (("x", cut.across), ("y", cut.up), ("z", axis)):
            attrs = part.data_array.coords[new].attrs
            if not str(attrs.get("long_name", "") or "").strip():
                attrs["long_name"] = axis_name(stack, old)
    if last > first:
        return average_stack(part)
    # Its own copy: part may look into the stack's values.
    result = part.data_array.copy(data=np.array(part.data))
    result.attrs = deepcopy(dict(part.data_array.attrs))
    return ImageStack.from_xarray(result, name=stack.name, source_path=stack.source_path)


def slice_record(stack: ImageStack, axis: str, index: int, width: int) -> dict:
    """What the history keeps of a saved slice."""
    coords = getattr(stack, f"{axis}_coords")
    first, last = averaged_range(index, width, coords.size)
    return {
        "axis": axis,
        "axis_name": axis_name(stack, axis),
        "index": int(index),
        "coordinate": float(coords[int(index)]),
        "axis_units": stack.axis_units(axis),
        "slices": [first, last],
        "slices_averaged": last - first + 1,
        "coordinate_range": [float(coords[first]), float(coords[last])],
    }


def axis_name(stack: ImageStack, axis: str) -> str:
    """"kx", "Energy"; "layer" for layers that have no name of their own."""
    name = str(stack.data_array.coords[axis].attrs.get("long_name", "") or "").strip()
    return name or ("layer" if axis == "z" else axis)


def axis_label(stack: ImageStack, axis: str) -> str:
    """"Energy (eV)"."""
    unit = stack.axis_units(axis)
    return f"{axis_name(stack, axis)} ({unit})" if unit else axis_name(stack, axis)


def _decimals(coords: np.ndarray) -> int:
    """Decimals that tell one slice from the next."""
    steps = np.abs(np.diff(coords))
    steps = steps[np.isfinite(steps) & (steps > 0.0)]
    if steps.size == 0:
        return 3
    return int(np.clip(math.ceil(-math.log10(float(np.min(steps)))) + 1, 0, 9))


def coordinate_text(coords: np.ndarray, index: int, unit: str = "") -> str:
    value = float(coords[int(index)])
    largest = float(np.max(np.abs(coords[np.isfinite(coords)]), initial=0.0))
    if largest and not 1e-4 <= largest < 1e7:
        text = compact_number(value, 6)
    else:
        text = f"{value:.{_decimals(coords)}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        text = "0" if text == "-0" else text
    return f"{text} {unit}".strip()


def number_in(text: str) -> float | None:
    """The number a value box holds, with or without a unit behind it."""
    words = str(text).replace("−", "-").strip().split()
    for count in (1, 0):
        try:
            value = float(words[0] if count else str(text))
        except (IndexError, ValueError):
            continue
        return value if math.isfinite(value) else None
    return None


# -------------------------------------------------------------- one view
class _Graphics(pg.GraphicsLayoutWidget):
    """A view's plot; the arrow keys and Page Up/Down belong to the viewer."""

    stepped = pyqtSignal(str, int)

    _KEYS = {
        Qt.Key.Key_Left: ("across", -1),
        Qt.Key.Key_Right: ("across", 1),
        Qt.Key.Key_Up: ("up", 1),
        Qt.Key.Key_Down: ("up", -1),
        Qt.Key.Key_PageUp: ("cut", 1),
        Qt.Key.Key_PageDown: ("cut", -1),
    }

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        step = self._KEYS.get(Qt.Key(event.key()))
        if step is None or event.modifiers() & Qt.KeyboardModifier.AltModifier:
            super().keyPressEvent(event)  # ⌥ and the arrows: cursor A's
            return
        ten = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.stepped.emit(step[0], step[1] * (10 if ten else 1))
        event.accept()


class SliceView(QWidget):
    """One cut: its boxes above, the picture, and its histogram below."""

    index_chosen = pyqtSignal(str, int)  # axis, slice
    value_chosen = pyqtSignal(str, float)  # axis, coordinate
    clicked = pyqtSignal(object, QPointF)
    hovered = pyqtSignal(object, object)  # this view, a point or None
    range_changed = pyqtSignal(object)
    levels_moved = pyqtSignal(object)
    colours_changed = pyqtSignal(object)
    stepped = pyqtSignal(object, str, int)
    whole_wanted = pyqtSignal()

    def __init__(self, cut: Cut, side: str | None, parent=None) -> None:
        super().__init__(parent)
        self.cut = cut
        self.side = side  # where its vertical axis is, or None
        self._syncing = False
        self._titles = ("", "", "")
        self.manual_levels = False  # moved by the user: kept for new slices
        self.values = np.zeros((0, 0))

        dot = QFrame()
        dot.setFixedSize(11, 11)
        dot.setStyleSheet(f"background: {cut.colour}; border-radius: 5px;")
        self.title = ElidedLabel("")
        self.title.setMinimumWidth(0)
        self.spin = QSpinBox()
        self.spin.setKeyboardTracking(False)
        set_spin_box_width(self.spin, 66)
        self.edit = QLineEdit()
        self.edit.setFixedWidth(92)
        strip = QHBoxLayout()
        strip.setContentsMargins(2, 0, 2, 0)
        strip.setSpacing(6)
        strip.addWidget(dot)
        strip.addWidget(self.title, 100)  # no wider than its text (set_title)
        strip.addWidget(self.spin)
        strip.addWidget(self.edit)
        strip.addStretch(1)

        self.graphics = _Graphics()
        self.graphics.setMinimumSize(120, 140)
        apply_plot_theme(self.graphics)
        self.graphics.ci.layout.setContentsMargins(2, 6, 6, 2)
        sides = ("bottom",) if side is None else (side, "bottom")
        self.plot = self.graphics.addPlot(row=0, col=0, axisItems=image_axis_items(*sides))
        for name in ("left", "right", "top", "bottom"):
            self.plot.showAxis(name, name in sides)
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.box = self.plot.getViewBox()
        self.box.setBorder(pg.mkPen(cut.colour, width=2))
        self.image = VisibleHistogramImageItem()
        self.plot.addItem(self.image)
        self.lines: dict[str, pg.InfiniteLine] = {}
        for axis, angle in ((cut.across, 90), (cut.up, 0)):
            colour = CUT_OF[axis].colour
            line = pg.InfiniteLine(
                angle=angle,
                movable=True,
                pen=pg.mkPen(colour, width=2),
                hoverPen=pg.mkPen(colour, width=4),
            )
            line.setZValue(20)
            self.plot.addItem(line)
            line.sigDragged.connect(lambda moved, axis=axis: self._line_dragged(axis, moved))
            self.lines[axis] = line

        self.hist = pg.HistogramLUTItem(orientation="horizontal")
        style_histogram_gradient_ticks(self.hist)
        self.hist.setImageItem(self.image)
        self.hist.setMaximumHeight(98)
        self.graphics.addItem(self.hist, row=1, col=0)
        self.hist.hide()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)
        outer.addLayout(strip)
        outer.addWidget(self.graphics, 1)
        self._image_rect = QRectF()
        self._read_labels: dict = {}

        self.spin.valueChanged.connect(self._spin_changed)
        self.edit.editingFinished.connect(self._value_entered)
        self.graphics.scene().sigMouseClicked.connect(self._mouse_clicked)
        self.graphics.scene().sigMouseMoved.connect(self._mouse_moved)
        self.graphics.stepped.connect(lambda what, by: self.stepped.emit(self, what, by))
        self._wheel = install_layer_wheel_control(
            self.graphics, lambda by: self.stepped.emit(self, "cut", by)
        )
        self.box.sigRangeChanged.connect(lambda *_args: self._range_moved())
        self.hist.sigLevelsChanged.connect(lambda *_args: self._levels_changed())
        self.hist.gradient.sigGradientChanged.connect(lambda *_args: self._colours_changed())

    # ---------------------------------------------------------- what moved
    def _line_dragged(self, axis: str, line) -> None:
        if not self._syncing:
            self.value_chosen.emit(axis, float(line.value()))

    def _spin_changed(self, index: int) -> None:
        if not self._syncing:
            self.index_chosen.emit(self.cut.axis, int(index))

    def _value_entered(self) -> None:
        # Also when only left: a value that was not typed stays.
        if self._syncing or not self.edit.isModified():
            return
        self.edit.setModified(False)
        value = number_in(self.edit.text())
        # No number: the box shows the slice again.
        self.value_chosen.emit(self.cut.axis, math.nan if value is None else value)

    def _mouse_clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.box.sceneBoundingRect().contains(event.scenePos()):
            event.accept()
            if event.double():
                self.whole_wanted.emit()
            else:
                self.clicked.emit(self, self.box.mapSceneToView(event.scenePos()))

    def _mouse_moved(self, position) -> None:
        inside = self.box.sceneBoundingRect().contains(position)
        self.hovered.emit(self, self.box.mapSceneToView(position) if inside else None)

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.hovered.emit(self, None)
        super().leaveEvent(event)

    def _range_moved(self) -> None:
        if not self._syncing:
            self.range_changed.emit(self)

    def _levels_changed(self) -> None:
        if not self._syncing:
            self.levels_moved.emit(self)

    def _colours_changed(self) -> None:
        if not self._syncing:
            self.colours_changed.emit(self)

    # --------------------------------------------------------- what is shown
    def set_title(self, shown: str, where: str) -> None:
        """"Energy–kx at ky", or where there is little room "at ky" or "ky":
        what the view shows is on its axes too."""
        self._titles = (f"{shown} at {where}", f"at {where}", where)
        self.title.setToolTip(self._titles[0])
        self._fit_title()

    def _fit_title(self) -> None:
        room = self.width() - self.spin.width() - self.edit.width() - 11 - 4 * 6 - 4
        for text in self._titles:
            width = self.title.fontMetrics().horizontalAdvance(text) + 4
            if width <= room:
                break
        self.title.setMaximumWidth(width)
        self.title.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit_title()

    def show_image(self, values: np.ndarray, across: np.ndarray, up: np.ndarray, rect: QRectF) -> None:
        self._syncing = True
        try:
            self.values = values
            levels = self.image.getLevels()
            # With levels: without, pyqtgraph sets its own.
            self.image.setImage(
                values, autoLevels=False, levels=(0.0, 1.0) if levels is None else tuple(levels)
            )
            self.image.setRect(rect)
            self.image.set_axes(across, up)
            self._image_rect, self._coords = QRectF(rect), (across, up)
        finally:
            self._syncing = False

    def make_cursor(self) -> InfoCursor:
        """Cursor A on this view, in the view's colour: the lines in it have
        the colours of the other two."""
        cursor = InfoCursor(
            self.plot,
            image_source=self._readout,
            keys_widget=self,
            bar_parent=self,
            color=self.cut.colour,
        )
        insert_bar_after(self.layout(), self.graphics, cursor.bar)
        self.image.sigImageChanged.connect(cursor.schedule_refresh)
        return cursor

    def _readout(self) -> ImageReadout | None:
        if self.values.size == 0:
            return None
        across, up = self._coords
        return ImageReadout(
            image=self.values, x=across, y=up, rect=self._image_rect,
            extra=[f"{self._titles[1]} {self.edit.text()}"], short_digits=5, value_alone=True, **self._read_labels,
        )

    def set_levels(self, low: float, high: float) -> None:
        self._syncing = True
        try:
            self.hist.setLevels(low, high)
        finally:
            self._syncing = False

    def set_colours(self, colormap: pg.ColorMap) -> None:
        self._syncing = True
        try:
            self.hist.gradient.setColorMap(colormap)
        finally:
            self._syncing = False

    def set_range(self, axis: str, low: float, high: float) -> None:
        self._syncing = True
        try:
            if axis == self.cut.across:
                self.box.setXRange(low, high, padding=0)
            elif axis == self.cut.up:
                self.box.setYRange(low, high, padding=0)
        finally:
            self._syncing = False

    def shown_range(self, axis: str) -> tuple[float, float]:
        ranges = self.box.viewRange()
        low, high = ranges[0] if axis == self.cut.across else ranges[1]
        return float(low), float(high)

    def side_width(self) -> int:
        return 0 if self.side is None else int(self.plot.getAxis(self.side).width())


class SliceCursors(QObject):
    """⌘I in the Slice Viewer: a cursor A on each view, shown and hidden
    together. They read the slices and leave the cuts where they are."""

    def __init__(self, views, parent=None) -> None:
        super().__init__(parent)
        self.cursors = {view.cut.axis: view.make_cursor() for view in views}
        for cursor in self.cursors.values():
            cursor.hidden.connect(self.hide)  # the × of any bar

    def is_shown(self) -> bool:
        return any(cursor.is_shown() for cursor in self.cursors.values())

    def show(self) -> None:
        for cursor in self.cursors.values():
            cursor.show()

    def hide(self) -> None:
        for cursor in self.cursors.values():
            cursor.hide()

    def toggle(self) -> None:
        self.hide() if self.is_shown() else self.show()


# ------------------------------------------------------------- the window
class SliceViewerWindow(QMainWindow):
    """A stack in three linked cuts. One window for each dataset."""

    save_requested = pyqtSignal(str, list, int)  # item, [(axis, index)], width
    closed = pyqtSignal(object)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        *,
        name: str = "",
        layer: int = 0,
        colormap: pg.ColorMap | None = None,
        mean_sigma: bool = True,
        source: Callable[[], tuple[str, ImageStack] | None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.name = str(name or stack.name)
        self.stack = stack
        # The dataset as it is now (its name and data), None when it is gone.
        self._source = source
        self._mean_sigma = bool(mean_sigma)
        self._busy = False
        self.indices = {"x": stack.data.shape[2] // 2, "y": stack.data.shape[1] // 2, "z": int(layer)}
        self.resize(1180, 600)

        self.btn_hist = ToolButton(
            "Hist", "histogram", checkable=True,
            tooltip="Show the histogram, colour map and levels of each view",
        )
        self.spin_average = QSpinBox()
        self.spin_average.setRange(1, MAX_AVERAGE)
        self.spin_average.setKeyboardTracking(False)
        self.spin_average.setToolTip(
            "How many neighbouring slices each view averages, around the one\n"
            "chosen (1: that slice alone)"
        )
        self.chk_same = QCheckBox("Same contrast in all")
        self.chk_same.setToolTip(
            "One pair of levels for the three views, so that their greys compare"
        )
        self.chk_y_up = QCheckBox("y up")
        self.chk_y_up.setChecked(app_settings().value(Y_UP_KEY, False, type=bool))
        self.btn_copy = ToolButton("Copy", "copy", tooltip="Copy the three views as a picture")
        self.btn_save = ToolButton(
            "Save slice", "save", primary=True,
            tooltip="Save a slice as a dataset of its own, with its axes",
        )
        self.save_menu = QMenu(self.btn_save)
        self.btn_save.set_menu(self.save_menu)
        self.save_menu.aboutToShow.connect(self._fill_save_menu)
        toolbar = Toolbar()
        toolbar.add_group(self.btn_hist)
        toolbar.add_group(captioned(self.spin_average, "Average"))
        toolbar.add_group(self.chk_same)
        toolbar.add_group(self.chk_y_up)
        toolbar.add_end(self.btn_copy, self.btn_save)
        self.toolbar = toolbar

        self.views = {
            "y": SliceView(CUT_OF["y"], "left"),
            "x": SliceView(CUT_OF["x"], None),
            "z": SliceView(CUT_OF["z"], "right"),
        }
        self.btn_auto = QPushButton("Auto")
        self.btn_auto.setToolTip("Levels from the lowest to the highest value of each slice")
        self.btn_sigma = QPushButton("µ±3σ")
        self.btn_sigma.setToolTip("Levels at the mean ± three sigma of each slice")
        # Shown while the three share their levels, which they then are.
        self.level_controls = HistogramLevelControls(
            *(view.hist for view in self.views.values()),
            parent=self,
            on_apply=lambda *_levels: self._levels_typed(),
            together=lambda: True,
        )
        controls = self.level_controls
        self.histogram_row = build_histogram_row(
            buttons=(self.btn_auto, self.btn_sigma),
            low=(controls.lbl_low, controls.edit_low),
            high=(controls.lbl_high, controls.edit_high),
        )
        self._columns = QHBoxLayout()
        self._columns.setSpacing(8)
        for view in self.views.values():
            self._columns.addWidget(view, 1)
        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 4)
        outer.setSpacing(5)
        outer.addWidget(toolbar)
        outer.addWidget(self.histogram_row)
        outer.addLayout(self._columns, 1)
        self.readout = ElidedLabel("")
        self.readout.setMinimumWidth(0)
        outer.addWidget(self.readout)
        self.setCentralWidget(central)
        # Equally wide pictures, whatever room the numbers beside two take.
        self._even_timer = QTimer(self)
        self._even_timer.setSingleShot(True)
        self._even_timer.setInterval(0)
        self._even_timer.timeout.connect(self._even_out)

        for view in self.views.values():
            view.index_chosen.connect(self.set_index)
            view.value_chosen.connect(self.set_value)
            view.clicked.connect(self._view_clicked)
            view.hovered.connect(self._view_hovered)
            view.range_changed.connect(self._view_ranged)
            view.levels_moved.connect(self._view_levels_moved)
            view.colours_changed.connect(self._view_colours_changed)
            view.stepped.connect(self._view_stepped)
            view.whole_wanted.connect(self.show_everything)
        self.btn_hist.toggled.connect(self._show_histograms)
        self.btn_auto.clicked.connect(lambda: self.auto_contrast(mean_sigma=False))
        self.btn_sigma.clicked.connect(lambda: self.auto_contrast(mean_sigma=True))
        self.spin_average.valueChanged.connect(lambda _width: self._show_slices())
        self.chk_same.toggled.connect(self._same_contrast_toggled)
        self.chk_y_up.toggled.connect(self._y_up_toggled)
        self.btn_copy.clicked.connect(self.copy_views)
        if colormap is not None:
            for view in self.views.values():
                view.set_colours(colormap)
        self._take_stack(stack, self.name)

    # ------------------------------------------------------------ the data
    def _take_stack(self, stack: ImageStack, name: str) -> None:
        """Show ``stack`` from now on: the slices stay where they are, as far
        as it has them."""
        before, self.stack, self.name = self.stack, stack, str(name)
        self.setWindowTitle(f"Slice viewer — {self.name}")
        names = {axis: axis_name(stack, axis) for axis in "xyz"}
        self.chk_y_up.setText(f"{names['y']} up")
        self.chk_y_up.setToolTip(
            f"{names['y']} grows upwards in the third view; without it downwards, "
            "as in the image windows"
        )
        for axis, view in self.views.items():
            cut = view.cut
            size = stack.data.shape[_DIMENSION[axis]]
            self.indices[axis] = int(np.clip(self.indices[axis], 0, size - 1))
            view._syncing = True
            view.spin.setRange(0, size - 1)
            view._syncing = False
            view.spin.setToolTip(f"Slice along {names[axis]}: 0 to {size - 1}")
            view.edit.setToolTip(f"{axis_label(stack, axis)}: type a value for the nearest slice")
            view.set_title(f"{names[cut.up]}–{names[cut.across]}", names[axis])
            view.plot.setLabel("bottom", axis_label(stack, cut.across))
            view._read_labels = {
                "x_label": names[cut.across],
                "x_units": stack.axis_units(cut.across),
                "y_label": names[cut.up],
                "y_units": stack.axis_units(cut.up),
                "value_label": "|value|" if complex_data.is_complex(stack.data) else "value",
                "value_units": str(stack.data_array.attrs.get("units", "") or ""),
            }
            if view.side is not None:
                view.plot.setLabel(view.side, axis_label(stack, cut.up))
        self._orient()
        same_axes = before is not stack and all(
            np.array_equal(getattr(before, f"{axis}_coords"), getattr(stack, f"{axis}_coords"))
            for axis in "xyz"
        )
        self._show_slices()
        if not same_axes:
            self.show_everything()

    def refresh_source(self) -> None:
        """The dataset was renamed or its data replaced (processing, another
        chunk of 4D data): show it as it is now."""
        current = self._source() if self._source is not None else None
        if current is None:
            return
        name, stack = current
        if stack is self.stack and name == self.name:
            return
        if stack is None or stack.is_empty:
            self.close()
            return
        self._take_stack(stack, name)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.refresh_source()

    def average_width(self) -> int:
        return int(self.spin_average.value())

    # ------------------------------------------------------- where the cuts are
    def set_index(self, axis: str, index: int) -> None:
        size = self.stack.data.shape[_DIMENSION[axis]]
        index = int(np.clip(int(index), 0, size - 1))
        changed = index != self.indices[axis]
        self.indices[axis] = index
        if changed:
            self._show_slice(axis)
        self._show_positions()

    def set_value(self, axis: str, value: float) -> None:
        """The slice nearest to ``value`` (a line lies on its slice)."""
        if math.isfinite(value):
            self.set_index(axis, self.stack.coord_to_nearest_index(axis, value))
        else:
            self._show_positions()

    def _view_clicked(self, view: SliceView, point: QPointF) -> None:
        self.set_value(view.cut.across, float(point.x()))
        self.set_value(view.cut.up, float(point.y()))

    def _view_stepped(self, view: SliceView, what: str, by: int) -> None:
        axis = {"across": view.cut.across, "up": view.cut.up, "cut": view.cut.axis}[what]
        coords = getattr(self.stack, f"{axis}_coords")
        if what != "cut":  # the way it goes on the screen
            if coords[0] > coords[-1]:
                by = -by
            if what == "up" and view.box.yInverted():
                by = -by
        self.set_index(axis, self.indices[axis] + by)

    def _show_positions(self) -> None:
        for axis, view in self.views.items():
            index = self.indices[axis]
            view._syncing = True
            try:
                view.spin.setValue(index)
                coords = getattr(self.stack, f"{axis}_coords")
                view.edit.setText(coordinate_text(coords, index, self.stack.axis_units(axis)))
                view.edit.setModified(False)
                view.edit.setCursorPosition(0)
                for other, line in view.lines.items():
                    line.setValue(float(getattr(self.stack, f"{other}_coords")[self.indices[other]]))
            finally:
                view._syncing = False
        self._view_hovered(None, None)

    def _view_hovered(self, view: SliceView | None, point) -> None:
        """The line below the views: the value under the mouse, else the one
        where the lines cross."""
        at = dict(self.indices)
        if view is not None and point is not None:
            for axis, value in ((view.cut.across, point.x()), (view.cut.up, point.y())):
                at[axis] = self.stack.coord_to_nearest_index(axis, float(value))
        names = [
            f"{axis_name(self.stack, axis)} "
            + coordinate_text(getattr(self.stack, f"{axis}_coords"), at[axis], self.stack.axis_units(axis))
            for axis in "xyz"
        ]
        value = np.asarray(self.stack.data)[at["z"], at["y"], at["x"]]
        if np.iscomplexobj(value):
            text = f"|value| {compact_number(abs(value), 6)}"
        else:
            text = f"value {compact_number(float(value), 6)}"
        where = "" if view is not None and point is not None else "Where the lines cross: "
        self.readout.setText(f"{where}{',  '.join(names)}:  {text}")

    # ------------------------------------------------------------ the pictures
    def _show_slices(self) -> None:
        for axis in self.views:
            self._show_slice(axis, levels=False)
        self._new_levels(list(self.views))
        self._show_positions()

    def _show_slice(self, axis: str, *, levels: bool = True) -> None:
        view, stack = self.views[axis], self.stack
        values = slice_values(stack, axis, self.indices[axis], self.average_width())
        if np.iscomplexobj(values):
            values = np.abs(values)
        across, up = stack.axis_edges(view.cut.across), stack.axis_edges(view.cut.up)
        rect = QRectF(float(across[0]), float(up[0]), float(across[-1] - across[0]), float(up[-1] - up[0]))
        view.show_image(
            values, getattr(stack, f"{view.cut.across}_coords"), getattr(stack, f"{view.cut.up}_coords"), rect
        )
        if levels:
            self._new_levels([axis])

    def _new_levels(self, axes: list[str]) -> None:
        """Contrast for new slices: each view's own, or one for all; levels
        the user set are kept."""
        if self.chk_same.isChecked():
            if any(view.manual_levels for view in self.views.values()):
                return
            groups = [list(self.views)]
        else:
            groups = [[axis] for axis in axes if not self.views[axis].manual_levels]
        for group in groups:
            values = np.concatenate([self.views[axis].values.ravel() for axis in group])
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                continue
            low, high = contrast_levels(finite, mean_sigma=self._mean_sigma)
            for axis in group:
                self.views[axis].set_levels(low, high)
        self.level_controls.update_fields()

    def auto_contrast(self, *, mean_sigma: bool) -> None:
        """Levels from every new slice again, after the user moved them."""
        self._mean_sigma = bool(mean_sigma)
        for view in self.views.values():
            view.manual_levels = False
        self._new_levels(list(self.views))

    def _levels_typed(self) -> None:
        for view in self.views.values():
            view.manual_levels = True

    def _view_levels_moved(self, view: SliceView) -> None:
        view.manual_levels = True
        if self.chk_same.isChecked():
            low, high = view.hist.getLevels()
            for other in self.views.values():
                other.manual_levels = True
                if other is not view:
                    other.set_levels(low, high)

    def _same_contrast_toggled(self, _on: bool) -> None:
        for view in self.views.values():
            view.manual_levels = False
        self._new_levels(list(self.views))
        self.level_controls.set_visible(self.btn_hist.isChecked() and self.chk_same.isChecked())

    def _view_colours_changed(self, view: SliceView) -> None:
        colormap = view.hist.gradient.colorMap()
        for other in self.views.values():
            if other is not view:
                other.set_colours(colormap)

    def _show_histograms(self, shown: bool) -> None:
        for view in self.views.values():
            view.hist.setVisible(bool(shown))
        self.level_controls.set_visible(bool(shown) and self.chk_same.isChecked())
        self.histogram_row.setVisible(bool(shown))
        self._even_timer.start()

    def make_info_cursor(self) -> SliceCursors:
        """⌘I (see pyathina.info_cursor)."""
        return SliceCursors(self.views.values(), self)

    # -------------------------------------------------------------- the axes
    def _orient(self) -> None:
        self.views["z"].box.invertY(not self.chk_y_up.isChecked())

    def _y_up_toggled(self, up: bool) -> None:
        app_settings().setValue(Y_UP_KEY, bool(up))
        self._orient()

    def show_everything(self) -> None:
        """The whole of every axis, in all views."""
        for axis in "xyz":
            edges = self.stack.axis_edges(axis)
            low, high = float(min(edges[0], edges[-1])), float(max(edges[0], edges[-1]))
            for view in self.views.values():
                view.set_range(axis, low, high)
        self._even_timer.start()

    def _view_ranged(self, view: SliceView) -> None:
        """Zoomed or moved: the same part of an axis in every view."""
        if self._busy:
            return
        self._busy = True
        try:
            for axis in (view.cut.across, view.cut.up):
                low, high = view.shown_range(axis)
                for other in self.views.values():
                    if other is not view and axis in (other.cut.across, other.cut.up):
                        other.set_range(axis, low, high)
        finally:
            self._busy = False
        self._even_timer.start()

    def _even_out(self) -> None:
        sides = {axis: view.side_width() for axis, view in self.views.items()}
        room = sum(view.width() for view in self.views.values()) - sum(sides.values())
        picture = max(40, room // 3)
        for position, axis in enumerate(self.views):
            stretch = picture + sides[axis]
            if abs(self._columns.stretch(position) - stretch) > 2:
                self._columns.setStretch(position, stretch)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._even_timer.start()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._even_timer.start()

    # ---------------------------------------------------------- what it gives
    def _fill_save_menu(self) -> None:
        self.save_menu.clear()
        for axis, view in self.views.items():
            where = view.edit.text() if not view.edit.isModified() else ""
            action = self.save_menu.addAction(f"{view.title.toolTip()} {where}".rstrip())
            action.triggered.connect(lambda _checked=False, axis=axis: self.save_slices([axis]))
        self.save_menu.addSeparator()
        action = self.save_menu.addAction("All Three")
        action.triggered.connect(lambda _checked=False: self.save_slices(list(self.views)))

    def save_slices(self, axes: list[str]) -> None:
        self.refresh_source()  # never save of data that were replaced
        self.save_requested.emit(
            self.item_id, [(axis, self.indices[axis]) for axis in axes], self.average_width()
        )

    def rendered(self, scale: float = 2.0) -> QImage:
        """The three views beside each other, as they are shown."""
        pictures = []
        for view in self.views.values():
            exporter = pyqtgraph.exporters.ImageExporter(view.graphics.scene())
            exporter.parameters()["width"] = max(1, int(view.graphics.width() * scale))
            pictures.append(exporter.export(toBytes=True))
        gap = int(self._columns.spacing() * scale)
        width = sum(picture.width() for picture in pictures) + gap * (len(pictures) - 1)
        whole = QImage(width, max(p.height() for p in pictures), QImage.Format.Format_ARGB32)
        whole.fill(QColor(tokens().plot_bg))
        painter = QPainter(whole)
        x = 0
        for picture in pictures:
            painter.drawImage(x, 0, picture)
            x += picture.width() + gap
        painter.end()
        whole.setText("Software", "athina")
        whole.setText("Source", self.name)
        return whole

    def copy_views(self) -> None:
        image = self.rendered()
        QApplication.clipboard().setImage(image)
        self.readout.setText(f"Copied the three views, {image.width()} × {image.height()} px.")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._even_timer.stop()
        self.closed.emit(self)
        super().closeEvent(event)
