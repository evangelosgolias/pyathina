"""Magnetism > Magnetization Map…: the window that makes the map and shows
whether it can be believed (the calculation: :mod:`pyathina.magnetization_map`).

The images are laid on each other in a thread as soon as the window opens, and
the table fills. What the user sees decides what is saved: the sample must stand
still from image to image, the light's arrow must lie along the shadows, and the
four answers below must be right. What no image can check stands in the last
line. Nothing is kept in the experiment before **Save Maps**.

:class:`Calculator` is the thread: one at a time, always for the newest
settings. Work that a new setting makes useless ends at its next step; images
that lie on each other are not laid again for a tick, a rectangle or the light.

How things lie: the picture shows the arrays as the maps are saved, on the axes
of w1, row by row flipped where Flip y-axis is on. Rectangles and places by hand
are kept in the pixels of w1 as it is stored.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QPointF, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFontMetrics
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.drawing import above_drawing
from pyathina.formatting import parse_finite
from pyathina.image_laying import Laying, Place, folded
from pyathina.magnetization_map import (
    APART_MOST,
    AZIMUTH_OFF,
    CONTRAST_OFF,
    EXCHANGE,
    GOOD,
    LAY_BY_HAND,
    MARKS,
    ORANGE,
    Answer,
    MagnetizationMap,
    Points,
    Rectangle,
    Refused,
    Settings,
    View,
    checked,
    found_azimuths,
    lay_stacks,
    place_by_points,
    solve,
)
from pyathina.models import ImageStack
from pyathina.signals import PEEMSignals
from pyathina.theme import set_button_role, set_label_role, tokens
from pyathina.ui_features import (
    CompactDoubleSpinBox,
    ElidedLabel,
    say_in_window,
    set_spin_box_width,
    show_tick_boxes,
    wrap_without_widening,
)
from pyathina.viewer import PEEMImageView
from pyathina.xmcd import InteractiveWarpWindow

LOGGER = logging.getLogger(__name__)

SUM, XMCD, DIRECTION, IN_PLANE, OUT, MISFIT = "Sum", "XMCD", "Direction", "In plane", "Out of plane", "Misfit"
IMAGE, AZIMUTH, FOUND, APART, CONTRAST = range(5)  # the columns
LIGHT_COLOR, ZERO_COLOR = "#e8590c", "#1c7ed6"
QUESTIONS = (
    "Do the images lie on each other?", "Do the azimuths agree?", "Does the fit describe them?", "How well is the direction known?",
)


def _minus(text: str) -> str:
    return text.replace("-", "−")


@dataclass
class MagnetizationContext:
    """What the window needs of athina."""

    sources: Callable[[], tuple[ImageStack | None, ImageStack | None]]  # w1 and w2 as they are now
    names: Callable[[], tuple[str, str]]
    save: Callable[[MagnetizationMap], str]  # makes the datasets, and says where they are
    to_console: Callable[[Settings], None]


# ---------------------------------------------------------------- the thread
class _NotWanted(Exception):
    """What is being calculated is for settings that the user has left."""


class Calculator(QObject):
    """Makes the map in a thread, for the settings it was asked for last."""

    progressed = pyqtSignal(int)  # of laying the images on each other, in per cent
    roughly = pyqtSignal(object, object)  # settings, Laying: how the images lie, to a pixel or so
    made = pyqtSignal(object)  # MagnetizationMap
    refused = pyqtSignal(object, str)  # settings, why there is no map
    _told = pyqtSignal(str, tuple)  # by the thread: one of these signals, and its values

    def __init__(self, w1: ImageStack, w2: ImageStack, parent: QObject) -> None:
        super().__init__(parent)
        self._w1, self._w2 = w1, w2
        self._lock = threading.Lock()
        self._wanted: Settings | None = None
        self._stopped = False
        self._laid = None
        self._last: MagnetizationMap | None = None
        self.thread_at_work: threading.Thread | None = None
        self._told.connect(self._pass_on)

    def ask(self, settings: Settings) -> None:
        with self._lock:
            self._wanted = settings
            if self.thread_at_work is not None or self._stopped:
                return  # it takes them up by itself
            self.thread_at_work = threading.Thread(target=self._run, name="pyathina-magnetization", daemon=True)
            self.thread_at_work.start()

    def stop(self) -> None:
        """End at the next step, which is a fraction of a second away. Nobody waits for it."""
        self._stopped = True

    def _run(self) -> None:
        done = None
        while True:
            with self._lock:
                settings = self._wanted
                if self._stopped or settings is done:
                    self.thread_at_work = None
                    return
            try:
                if self._laid is None or not self._laid.settings.lays_as(settings):
                    self._laid = lay_stacks(
                        self._w1, self._w2, settings, lambda now, total: self._go_on(settings, now, total),
                        lambda laying: self._tell("roughly", settings, laying),
                    )
                    continue  # the user may have changed more since
                self._last = solve(self._laid, settings, self._last)
                self._tell("made", self._last)
            except _NotWanted:
                continue
            except Refused as refused:
                self._tell("refused", settings, str(refused))
            except Exception as exc:
                if not self._stopped:  # (athina may be on its way out)
                    LOGGER.exception("The magnetization map failed")
                self._tell("refused", settings, f"The map could not be made: {str(exc) or type(exc).__name__}")
            done = settings

    def _go_on(self, settings: Settings, now: int, total: int) -> None:
        if self._stopped or not settings.lays_as(self._wanted):
            raise _NotWanted
        self._tell("progressed", 100 * now // total)

    def _tell(self, signal: str, *values) -> None:
        try:
            self._told.emit(signal, values)
        except RuntimeError:  # the window is gone
            self._stopped = True

    def _pass_on(self, signal: str, values: tuple) -> None:
        """In the window's thread; what was told before it was closed reaches nobody."""
        if not self._stopped:
            getattr(self, signal).emit(*values)


# --------------------------------------------------------------- the picture
class _Picture(PEEMImageView):
    """The image view, in which each Shift-drag gives a rectangle of its own,
    ↑ and ↓ step through the images and ⌫ takes a rectangle away."""

    drawn = pyqtSignal(float, float, float, float)  # x, y, width, height on the axes
    stepped = pyqtSignal(int)
    delete_pressed = pyqtSignal()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        drawing = getattr(self, "_roi_drag_active", False) and self._roi_drag_moved
        done = super().eventFilter(watched, event)
        if drawing and not self._roi_drag_active:
            bounds = self.get_roi_bounds()
            self.remove_area_selection()
            self.drawn.emit(*bounds)
        return done

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        step = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}.get(event.key())
        if step is not None:
            self.stepped.emit(step)
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_pressed.emit()
        else:
            super().keyPressEvent(event)
            return
        event.accept()


class _Table(QTableWidget):
    """⌫ is the window's, for its rectangles: it does not empty a cell."""

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            event.ignore()
        else:
            super().keyPressEvent(event)


class LightArrow(QObject):
    """Where the light goes, as an arrow to be dragged along a shadow: by its
    line, or by one of its ends. (y grows downwards on the picture.)"""

    turned = pyqtSignal(float)  # by the user, to this direction on the picture
    let_go = pyqtSignal()

    def __init__(self, viewer: PEEMImageView) -> None:
        super().__init__(viewer)
        pen = pg.mkPen(LIGHT_COLOR, width=3)
        self.line = pg.LineSegmentROI(
            [(0.0, 0.0), (1.0, 0.0)], pen=pen, hoverPen=pg.mkPen(LIGHT_COLOR, width=5), handlePen=pg.mkPen(LIGHT_COLOR, width=2),
            handleHoverPen=pg.mkPen(LIGHT_COLOR, width=4),
        )
        self.head = pg.ArrowItem(headLen=17, tipAngle=34, brush=LIGHT_COLOR, pen=pg.mkPen(LIGHT_COLOR))
        self.label = pg.TextItem("light", color=LIGHT_COLOR, anchor=(0.5, 1.3))
        self.items = (self.line, self.head, self.label)
        for item, z in zip(self.items, (50, 51, 51)):
            viewer.plot.addItem(item, ignoreBounds=True)
            above_drawing(viewer.plot.vb, item)
            item.setZValue(z)
        self._placing = False
        self.dragging = False
        self.line.sigRegionChanged.connect(self._moved)
        self.line.sigRegionChangeFinished.connect(self._left)

    def ends(self) -> tuple[np.ndarray, np.ndarray]:
        points = (self.line.mapToParent(point) for point in self.line.listPoints())
        return tuple(np.array([point.x(), point.y()]) for point in points)

    def place_on(self, first: np.ndarray, last: np.ndarray) -> None:
        """Before anything is known of the light: along x, at the top right of
        the picture, which goes from ``first`` to ``last`` (x, y)."""
        self._first, self._last = first, last
        size = min(last - first)
        middle, half = np.array([last[0] - 0.18 * size, first[1] + 0.18 * size]), np.array([0.115 * size, 0.0])
        self._put(middle - half, middle + half)

    def point_along(self, degrees: float) -> None:
        """Turn it about its middle, on the picture, where it can be taken
        again. While it is dragged it is where the mouse is."""
        if self.dragging:
            return
        tail, tip = self.ends()
        size = min(self._last - self._first)
        half = np.clip(np.hypot(*(tip - tail)), 0.1 * size, 0.9 * size) / 2
        way = np.array([np.cos(np.radians(degrees)), -np.sin(np.radians(degrees))]) * half
        middle = np.clip((tail + tip) / 2, self._first + np.abs(way), self._last - np.abs(way))
        self._put(middle - way, middle + way)

    def _put(self, tail: np.ndarray, tip: np.ndarray) -> None:
        self._placing = True
        try:
            self.line.setState({"pos": (0.0, 0.0), "size": (1.0, 1.0), "angle": 0.0, "points": [tuple(tail), tuple(tip)]})
        finally:
            self._placing = False
        self._draw_head()

    def _draw_head(self) -> None:
        tail, tip = self.ends()
        self.head.setPos(*tip)
        # ArrowItem points to the left at 0 and turns clockwise as seen.
        self.head.setStyle(angle=180.0 + float(np.degrees(np.arctan2(tip[1] - tail[1], tip[0] - tail[0]))))
        self.label.setPos(*tail)

    def _moved(self) -> None:
        if self._placing:
            return
        self._draw_head()
        tail, tip = self.ends()
        if np.hypot(*(tip - tail)) > 0:
            self.dragging = True
            self.turned.emit(float(np.degrees(np.arctan2(tail[1] - tip[1], tip[0] - tail[0]))))

    def _left(self) -> None:
        if not self._placing:
            self.dragging = False
            self.let_go.emit()

    def show(self, shown: bool) -> None:
        for item in self.items:
            item.setVisible(shown)


class ZeroRectangle(pg.ROI):
    """A place without magnetism, to be dragged and resized."""

    def __init__(self, viewer: PEEMImageView, x: float, y: float, width: float, height: float) -> None:
        super().__init__((x, y), (width, height), pen=pg.mkPen(ZERO_COLOR, width=2), hoverPen=pg.mkPen(ZERO_COLOR, width=3),
                         handlePen=pg.mkPen(ZERO_COLOR, width=2), rotatable=False)
        for corner, opposite in (((1, 1), (0, 0)), ((0, 0), (1, 1))):
            self.addScaleHandle(corner, opposite)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)  # a click chooses it
        self.name = pg.TextItem("zero", color=ZERO_COLOR, anchor=(0, 1))
        self.name.setParentItem(self)
        viewer.plot.addItem(self, ignoreBounds=True)
        above_drawing(viewer.plot.vb, self)
        self.setZValue(49)

    def choose(self, chosen: bool) -> None:
        """⌫ takes the chosen one away."""
        self.setPen(pg.mkPen(ZERO_COLOR, width=3.5 if chosen else 1.5))

    def put(self, x: float, y: float, width: float, height: float) -> None:
        self.setPos((x, y), update=False, finish=False)
        self.setSize((width, height), finish=False)


# --------------------------------------------------------------- the answers
class _FittedLabel(ElidedLabel):
    """A line in the largest of these ``sizes`` (px) that has room; shortened
    only where the smallest has none."""

    _fitting = True  # (until the sizes are known)

    def __init__(self, text: str, sizes: tuple[int, ...], *, bold: bool = False, like: str = "") -> None:
        """``like``: a longer text beside it, to have letters as large as that."""
        self._sizes, self._bold, self._like = sizes, bold, like
        super().__init__(text)
        self._fitting = False
        self._fit()

    def _fit(self) -> None:
        if self._fitting:  # the font that is set here is told, too
            return
        self._fitting = True
        try:
            font = self.font()
            font.setBold(self._bold)
            for size in self._sizes:
                font.setPixelSize(size)
                if QFontMetrics(font).horizontalAdvance(self._like or self._full) < self.width():
                    break
            self.setFont(font)
            super()._fit()
        finally:
            self._fitting = False


class AnswerBox(QFrame):
    """One of the four answers."""

    link_pressed = pyqtSignal(object)  # Answer
    LINES = 3

    def __init__(self, question: str) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 5, 9, 6)
        layout.setSpacing(1)
        heading = _FittedLabel(question, (12, 11, 10), like=max(QUESTIONS, key=len))
        heading.setFixedHeight(heading.fontMetrics().height() + 2)
        set_label_role(heading, "hint")
        self.answer: Answer | None = None
        self.value = _FittedLabel("", (19, 17, 15, 13), bold=True)
        self.value.setFixedHeight(25)
        self.notes = wrap_without_widening(QLabel())
        self.notes.setTextFormat(Qt.TextFormat.PlainText)
        self.notes.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.link = QLabel()
        self.link.setTextFormat(Qt.TextFormat.RichText)
        self.link.linkActivated.connect(lambda _link: self.link_pressed.emit(self.answer))
        for one in (heading, self.value, self.notes, self.link):
            layout.addWidget(one)
        layout.setAlignment(self.link, Qt.AlignmentFlag.AlignRight)
        layout.addStretch(1)
        self.say(None)

    def say(self, answer: Answer | None, instead: str = "…") -> None:
        """``None``: there is none (yet), which ``instead`` says."""
        self.answer = answer
        state = answer.state if answer else None
        set_label_role(self.value, {GOOD: "success", ORANGE: "warning"}.get(state, "heading"))
        set_label_role(self.notes, "hint")
        self.value.setText(f"{MARKS[state]} {answer.value}" if answer else instead)
        self.link.setText(f'<a href="#">{answer.link}</a>' if answer and answer.link else "")
        self.link.setVisible(bool(answer and answer.link))
        line = self.notes.fontMetrics().lineSpacing()
        self.notes.setFixedHeight(line * (self.LINES - self.link.isVisibleTo(self)) + 2)
        self.setFixedHeight(line * (self.LINES + 1) + 47 + 2 * self.frameWidth())  # the same with a link as without
        self.setToolTip("\n".join([answer.value, *answer.notes]) if answer else "")
        self._fit_notes()

    def _fit_notes(self) -> None:
        """As many of the notes as there is room for: none is cut in its middle."""
        notes = list(self.answer.notes) if self.answer else []
        while len(notes) > 1:
            self.notes.setText("\n".join(notes))
            if self.notes.heightForWidth(self.notes.width()) <= self.notes.height():
                return
            notes.pop()
        self.notes.setText("".join(notes))

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit_notes()


# --------------------------------------------------------------- lay by hand
class LayByHand(QObject):
    """athina's Warp window for one image: three cursors on image 1, Reference,
    the same three places on the image that is to be laid on it."""

    given = pyqtSignal(int, object)  # layer, (three places on image 1, the same on this one)

    def __init__(self, window: MagnetizationWindow, layer: int, start: tuple[Points, Points], images: tuple) -> None:
        super().__init__(window)
        self.layer, self._images, self._start = layer, images, start
        self._owner = window
        self._reference: Points | None = None
        self.warp = InteractiveWarpWindow(window.on_axes(start[0]), window, names=("image 1", f"image {layer + 1}"))
        self.warp.btn_reference.clicked.connect(self._reference_pressed)
        self.warp.btn_restore.clicked.connect(self._afresh)
        self.warp.btn_apply.clicked.connect(self._apply)
        self.warp.closed.connect(self.deleteLater)
        self._afresh()

    def _cursors(self) -> Points:
        return self._owner.in_pixels([(target.pos().x(), target.pos().y()) for target in self.warp.targets])

    def _show(self, image: int, stage: str, points: Points) -> None:
        self.warp.show_image(self._owner.w1, self._images[image], stage)
        for target, (x, y) in zip(self.warp.targets, self._owner.on_axes(points)):
            target.setPos(x, y)
        self.warp.btn_apply.setEnabled(stage != "reference")

    def show_flipped(self, images: tuple) -> None:
        """Flip y-axis was changed behind it: start afresh on the images as they lie now."""
        self._images = images
        self._afresh()

    def _afresh(self) -> None:
        self._reference = None
        self._show(0, "reference", self._start[0])

    def _reference_pressed(self) -> None:
        if self._reference is not None:  # back to image 1, to move them
            before, self._reference = self._reference, None
            self._show(0, "reference", before)
            return
        points = self._cursors()
        moved = points != self._start[0]
        self._reference = points
        # On the other image they begin where athina expects these places.
        self._show(1, "alignment", self._owner.expected_on(self.layer, points) if moved else self._start[1])

    def _apply(self) -> None:
        both = self._reference, self._cursors()
        try:
            place_by_points(*(self._owner.places(points) for points in both), self.layer + 1)
        except Refused as refused:
            self.warp.lbl_stage.setText(str(refused))
            return
        self.given.emit(self.layer, both)
        self.warp.close()


# ---------------------------------------------------------------- the window
def _angle_box(value: float, low: float, high: float, tip: str) -> CompactDoubleSpinBox:
    box = CompactDoubleSpinBox(significant_digits=6)
    box.setRange(low, high)
    box.setDecimals(4)
    box.setValue(value)
    box.setSuffix("°")
    box.setKeyboardTracking(False)
    box.setToolTip(tip)
    set_spin_box_width(box, 74)
    return box


def _hint(text: str = "") -> ElidedLabel:
    label = ElidedLabel(text)
    set_label_role(label, "hint")
    label.setToolTip(text)
    return label


class MagnetizationWindow(QMainWindow):
    """The images at every azimuth, the map made of them, and four answers."""

    closed = pyqtSignal(object)
    SIDE = 396  # px, what stands beside the picture

    def __init__(
        self, w1: ImageStack, w2: ImageStack, settings: Settings, context: MagnetizationContext, *,
        fov_note: str = "", fov_warning: bool = False, remark: str = "", parent=None,
    ) -> None:
        """Raises Refused for datasets that no map can be made of. ``w1`` and
        ``w2`` are kept: they must not change (copies). ``fov_note``: where the
        FoVRot is from. ``remark``: what must be said of these datasets."""
        second = checked(w1, w2, typed=any(a is not None for a in settings.azimuths))  # (before there is a window)
        settings.check(w1.n_images, w1.shape2d)
        super().__init__(parent, Qt.WindowType.Window)
        self._second = second
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.w1, self.w2, self.context = w1, w2, context
        self.source_ids: tuple[str, ...] = ()  # of the datasets they are copies of
        self._remark = remark
        count = w1.n_images
        each = lambda values, otherwise: list(values) if values else [otherwise] * count
        self._azimuths, self._used = each(settings.azimuths, None), each(settings.used, True)
        self._exchanged, self._by_hand = each(settings.exchanged, False), each(settings.by_hand, None)
        self._zero: list[Rectangle] = list(settings.zero)
        self._lab, self._way_before = settings.lab, settings.way_before
        self._fov_typed = False
        self._result: MagnetizationMap | None = None
        self._roughly: tuple[Settings, Laying] | None = None
        self._wanted: Settings | None = None
        self._percent = 0
        self._refusal = ""  # why there is no map with these settings
        self._changed_source = ""  # why the maps cannot be saved any more
        self._looked_at: tuple = ()  # the values of w1 and w2 that were compared last
        self._filling = False
        self._rectangles: list[ZeroRectangle] = []
        self._chosen: int | None = None  # of the rectangles
        self._by_hand_now: LayByHand | None = None

        self.resize(1000, 720)
        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._make_side(settings, fov_note, fov_warning))
        body.addLayout(self._make_picture(), 1)
        outer.addLayout(body, 1)
        answers = QHBoxLayout()
        answers.setSpacing(8)
        self.answers = [AnswerBox(question) for question in QUESTIONS]
        for box in self.answers:
            box.link_pressed.connect(self._help)
            answers.addWidget(box, 1)
        outer.addLayout(answers)
        foot = QHBoxLayout()
        self.lbl_said = self._wrapped("")
        self._longest_said = ""
        self._leave_room()
        self.btn_console = QPushButton("To Console")
        self.btn_console.setToolTip("Write the command that makes this map into the console")
        self.btn_save = QPushButton("Save Maps")
        self.btn_save.setToolTip("The maps, and the images laid on each other, as datasets in a new folder")
        set_button_role(self.btn_save, "primary", padding="3px 14px")
        foot.addWidget(self.lbl_said, 1)
        for button in (self.btn_console, self.btn_save):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            foot.addWidget(button)
        outer.addLayout(foot)
        self.setCentralWidget(central)

        self.calculator = Calculator(w1, w2, self)
        self.calculator.progressed.connect(self._progressed)
        self.calculator.roughly.connect(self._laid_roughly)
        self.calculator.made.connect(self._made)
        self.calculator.refused.connect(self._was_refused)
        self.btn_console.clicked.connect(lambda: self.context.to_console(self.settings()))
        self.btn_save.clicked.connect(self.save_maps)
        self.table.itemChanged.connect(self._cell_changed)
        self.table.currentCellChanged.connect(lambda row, _column, before, _was: row != before and self._show())
        self.table.customContextMenuRequested.connect(self._show_menu)
        for box in (self.spin_light, self.spin_grazing, self.spin_worst):
            box.valueChanged.connect(self._ask)
        self.spin_fov.valueChanged.connect(self._fov_given)
        self.spin_fov.lineEdit().textEdited.connect(self._typing_fov)
        self.spin_fov.editingFinished.connect(self._fov_given)
        self.radio_along.toggled.connect(self._ask)
        self.chk_flip.toggled.connect(self._ask)
        self.cmb_show.currentTextChanged.connect(self._show)
        self.arrow.turned.connect(self._light_dragged)
        self.arrow.let_go.connect(self._place_arrow)
        self.viewer.drawn.connect(self._zero_drawn)
        self.viewer.stepped.connect(self.step)
        self.viewer.delete_pressed.connect(self.remove_rectangle)
        self.viewer.set_layer_wheel_callback(self.step)
        self.show_names()
        self._make_rows()
        self._draw_rectangles()
        self._ask()
        self.table.setCurrentCell(0, AZIMUTH)
        self.table.setFocus()

    # ........................................................... how it looks
    def _make_side(self, settings: Settings, fov_note: str, fov_warning: bool) -> QWidget:
        side = QWidget()
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.table = _Table(0, 5)
        for column, (name, tip) in enumerate((
            ("Image", "Ticked: the image is used. A right-click has more for an image"),
            ("Azimuth °", "How far the sample was turned. Double-click to type it; it may stay empty"),
            ("Found °", "The azimuth that the images themselves say. The map takes this one"),
            ("Apart px", "How far the image lies from where all the others ask for it, in pixels"),
            ("Contrast", "The XMCD of the image against the others: 1.00 is right, −1.00 means that w1 and w2 are exchanged"),
        )):
            header = QTableWidgetItem(name)
            header.setToolTip(tip)
            self.table.setHorizontalHeaderItem(column, header)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.verticalHeader().setDefaultSectionSize(max(24, self.table.fontMetrics().height() + 6))
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(110)
        show_tick_boxes(self.table)
        layout.addWidget(self.table, 1)
        layout.addWidget(_hint("↑ ↓ step through the images: the sample must stand still."))

        grid = QGridLayout()
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)
        self.spin_light = _angle_box(
            settings.light, -360, 360, "The direction in which the light travels, seen from above in the lab: 0° to the right, 90° up"
        )
        self.spin_grazing = _angle_box(settings.grazing, 0, 90, "The angle between the light and the surface of the sample")
        self.radio_along, self.radio_against = QRadioButton("along the light"), QRadioButton("against it")
        (self.radio_along if settings.along else self.radio_against).setChecked(True)
        self._sides = QButtonGroup(self)
        points = QHBoxLayout()
        points.setSpacing(12)
        for radio in (self.radio_along, self.radio_against):
            radio.setToolTip(
                "Where w1 is brighter than w2, the magnetization points along the light, or against it. It depends on the helicity "
                "of w1 and on the edge, and turns every arrow round"
            )
            self._natural_width(radio)
            self._sides.addButton(radio)
            points.addWidget(radio)
        points.addStretch(1)
        self.spin_fov = _angle_box(
            settings.fov_rotation, -360, 360, f"The rotation of the field of view, as in Fit XMLD Map. {fov_note}".strip()
        )
        self.chk_flip = QCheckBox("Flip y-axis")
        self.chk_flip.setChecked(settings.flip_y)
        self.chk_flip.setToolTip(
            "Swap top and bottom: the camera's images are flipped so. On a mirrored image every vortex turns the wrong way"
        )
        self._natural_width(self.chk_flip)
        self.lbl_fov = self._wrapped(fov_note, "warning")
        self.lbl_fov.setVisible(fov_warning)
        self.lbl_zero = _hint()
        self.spin_worst = _angle_box(settings.worst, 0.5, 180, "Pixels whose direction is known worse than this stay empty")
        for row, (name, *fields) in enumerate((
            ("Light goes to", (self.spin_light, 1), (_hint("in the lab: 0° right, 90° up"), 2)),
            ("Above surface", (self.spin_grazing, 1), (_hint("the angle of the light"), 2)),
            ("Bright: m points", (points, 3)),
            ("FoVRot", (self.spin_fov, 1), (self.chk_flip, 2)),
            ("", (self.lbl_fov, 3)),
            ("XMCD is zero", (self.lbl_zero, 3)),
            ("Leave out", (self.spin_worst, 1), (_hint("directions known worse than this"), 2)),
        )):
            if name:
                grid.addWidget(QLabel(name), row, 0)
            column = 1
            for field, wide in fields:
                (grid.addLayout if isinstance(field, QHBoxLayout) else grid.addWidget)(field, row, column, 1, wide)
                column += wide
        side.setFixedWidth(max(self.SIDE, side.minimumSizeHint().width()))
        return side

    @staticmethod
    def _wrapped(text: str, role: str = "hint") -> QLabel:
        label = wrap_without_widening(QLabel(text))
        label.setTextFormat(Qt.TextFormat.PlainText)
        set_label_role(label, role)
        return label

    @staticmethod
    def _natural_width(button) -> None:
        # The Mac lays these out by a narrower rectangle than they draw in.
        button.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
        button.setMinimumWidth(button.sizeHint().width())
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def _make_picture(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(4)
        row = QHBoxLayout()
        self.cmb_show = QComboBox()
        self.cmb_show.addItems([SUM, XMCD, DIRECTION, IN_PLANE, OUT, MISFIT])
        self.lbl_shown = ElidedLabel()
        row.addWidget(QLabel("Show"))
        row.addWidget(self.cmb_show)
        row.addSpacing(6)
        row.addWidget(self.lbl_shown, 1)
        self.viewer = _Picture(PEEMSignals())
        self.viewer.setMinimumSize(120, 120)
        self.viewer.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.viewer.set_aspect_locked(True)
        self._colors = ""
        x, y = (self._edges(axis, 0, self.w1.shape2d[1 if axis == "x" else 0]) for axis in "xy")
        self.arrow = LightArrow(self.viewer)
        self.arrow.place_on(np.array([x[0], y[0]]), np.array([x[0] + x[1], y[0] + y[1]]))
        layout.addLayout(row)
        layout.addWidget(self.viewer, 1)
        layout.addWidget(self._wrapped("Drag the arrow along a shadow. Shift-drag a rectangle on every place without magnetism."))
        return layout

    def show_names(self) -> None:
        first, second = self.context.names()
        self.setWindowTitle(f"Magnetization Map: {first} (w1), {second} (w2)")

    def refresh_look(self) -> None:
        """Light and dark have been changed."""
        self._fill_table()

    # ............................................................. how it lies
    def _view(self, flip_y: bool | None = None) -> View:
        """From the pixels of w1 to the picture; not flipped: from the arrays as they are shown to it."""
        down = lambda coords: bool(coords[-1] < coords[0])
        flip_y = self.chk_flip.isChecked() if flip_y is None else flip_y
        return View(flip_y, down(self.w1.y_coords), down(self.w1.x_coords))

    def _edges(self, axis: str, first: int, count: int) -> tuple[float, float]:
        """(the lower edge, the length) of these pixels on an axis."""
        a, b = (self.w1.pixel_to_coord_float(axis, pixel) for pixel in (first - 0.5, first + count - 0.5))
        return min(a, b), abs(b - a)

    def _bounds(self, rectangle: Rectangle) -> tuple[float, float, float, float]:
        """A rectangle in the pixels of w1 on the axes of the picture."""
        shape = self.w1.shape2d
        x, y, width, height = self._view(False).rectangle(self._view().rectangle(rectangle, shape), shape)
        (left, wide), (top, high) = self._edges("x", x, width), self._edges("y", y, height)
        return left, top, wide, high

    def _pixels(self, x: float, y: float, width: float, height: float) -> Rectangle:
        """The other way round; at least 3 x 3 pixels, inside the image."""
        shape = self.w1.shape2d
        spans = []
        for axis, start, length, count in (("x", x, width, shape[1]), ("y", y, height, shape[0])):
            a, b = sorted(self.w1.coord_to_pixel_float_extrapolated(axis, one) + 0.5 for one in (start, start + length))
            first = int(np.clip(round(a), 0, count - 3))
            spans.append((first, int(np.clip(round(b), first + 3, count)) - first))
        (column, wide), (row, high) = spans
        return self._view().rectangle(self._view(False).rectangle((column, row, wide, high), shape), shape)

    def places(self, pixels: Points) -> np.ndarray:
        """Places in the pixels of w1 as those on the picture, from its middle."""
        return self._view().places(pixels, self.w1.shape2d)

    def on_axes(self, pixels: Points) -> np.ndarray:
        """Places in the pixels of w1 on the axes of the picture."""
        shown = self._view(False).pixels(self.places(pixels), self.w1.shape2d)
        first, second = (np.array([self.w1.pixel_to_coord_float(axis, pixel) for axis in "xy"]) for pixel in (0, 1))
        return first + shown * (second - first)  # (also beyond the border)

    def in_pixels(self, points) -> Points:
        """And back."""
        shown = [[self.w1.coord_to_pixel_float_extrapolated(axis, one) for axis, one in zip("xy", point)] for point in points]
        shape = self.w1.shape2d
        pixels = self._view().pixels(self._view(False).places(shown, shape), shape)
        return tuple((round(float(x), 3), round(float(y), 3)) for x, y in pixels)

    def expected_on(self, layer: int, points: Points) -> Points:
        """Where these places of image 1 are on another image, as far as known:
        as it lies now, or as its azimuth was typed."""
        if self._laid_result() is None:
            return points
        place: Place = self._result.images[layer].place
        there = self.places(points) @ place.linear.T + place.shift
        rows, columns = self.w1.shape2d
        there = np.clip(there, [-0.45 * columns, -0.45 * rows], [0.45 * columns, 0.45 * rows])  # where a cursor can be taken
        return tuple((round(float(x), 3), round(float(y), 3)) for x, y in self._view().pixels(there, self.w1.shape2d))

    # ............................................................ the settings
    def settings(self) -> Settings:
        """What the user has given."""
        given = lambda values, nothing: tuple(values) if any(one != nothing for one in values) else ()
        return Settings(
            azimuths=given(self._azimuths, None), light=self.spin_light.value(), grazing=self.spin_grazing.value(),
            along=self.radio_along.isChecked(), zero=tuple(self._zero), fov_rotation=self.spin_fov.value(),
            flip_y=self.chk_flip.isChecked(), lab=self._lab, worst=self.spin_worst.value(), used=given(self._used, True),
            exchanged=given(self._exchanged, False), by_hand=given(self._by_hand, None), way_before=self._way_before,
        )

    def _ask(self, *_args) -> None:
        """Something was changed: make the map anew."""
        before, self._wanted = self._wanted, self.settings()
        if before == self._wanted:
            return
        self._refusal = ""
        if self._must_lay():
            self._percent = 0
            if self._roughly is not None and not self._roughly[0].lays_as(self._wanted):
                self._roughly = None
            for box in self.answers:
                box.say(None)
        self.calculator.ask(self._wanted)
        if before is None or before.flip_y != self._wanted.flip_y:
            self._draw_rectangles()
            if self._by_hand_now is not None:
                self._by_hand_now.show_flipped((self._raw(0), self._raw(self._by_hand_now.layer)))
        self._fill_table()
        self._show()
        self._say()

    def _must_lay(self) -> bool:
        """Whether the map that is there is of images that lie otherwise."""
        return self._result is None or not self._result.laid.settings.lays_as(self._wanted)

    def _typing_fov(self, _text: str) -> None:
        self._fov_typed = True

    def _fov_given(self, *_args) -> None:
        """A FoVRot, 0 as well when it was typed, says how the image lies in the lab."""
        if not self._lab and (self.spin_fov.value() or self._fov_typed):
            self._lab = True
            self.lbl_fov.hide()
        self._ask()

    def _light_dragged(self, degrees: float) -> None:
        """The arrow lies along ``degrees`` on the picture: whole degrees, the eye knows no better."""
        self.spin_light.setValue(round(folded(degrees + self.spin_fov.value() + self._turn_shown())))

    # ............................................................ what comes back
    def _progressed(self, percent: int) -> None:
        self._percent = percent
        self._say()

    def _laid_roughly(self, settings: Settings, laying: Laying) -> None:
        if settings.lays_as(self._wanted):
            self._roughly = settings, laying
            self._fill_table()

    def _made(self, result: MagnetizationMap) -> None:
        self._result, self._refusal = result, ""
        if not self._must_lay():
            for box, answer in zip(self.answers, result.answers):
                # (Image 1 is laid on nothing.)
                box.say(replace(answer, link="") if answer.link == LAY_BY_HAND and not answer.layer else answer)
        self._fill_table()
        self._show()
        self._say()

    def _was_refused(self, settings: Settings, why: str) -> None:
        """The last map stays to be seen, but it is none of these settings."""
        if settings != self._wanted:
            return
        self._refusal = why
        for box in self.answers:
            box.say(None, "–")
        self._fill_table()
        self._say()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._leave_room()

    def _leave_room(self) -> None:
        """Three lines for the last line, and as many as its longest text needs:
        the picture must not move under the mouse when it changes."""
        letters, width = self.lbl_said.fontMetrics(), max(self.lbl_said.width(), 200)
        flags = int(Qt.AlignmentFlag.AlignLeft) | int(Qt.TextFlag.TextWordWrap)
        needed = letters.boundingRect(QRect(0, 0, width, 10_000), flags, self._longest_said).height()
        self.lbl_said.setMinimumHeight(max(3 * letters.lineSpacing(), needed))

    def _say(self) -> None:
        """The last line, and whether the maps can be saved."""
        result, role = self._result, "hint"
        ready = result is not None and result.settings == self._wanted
        if self._changed_source:
            text, role = self._changed_source, "warning"
        elif self._refusal:
            text, role = self._refusal, "warning"
        elif result is None or self._must_lay():
            text = f"Laying the images on each other… {self._percent} %"
        else:
            text = f"Taken from you, no image can check it: {', '.join(result.unchecked)}."
            if self._remark:
                text, role = f"{self._remark} {text}", "warning"
        self.lbl_said.setText(text)
        self.lbl_said.setToolTip(text)
        set_label_role(self.lbl_said, role)
        self._longest_said = max(self._longest_said, text, key=len)
        self._leave_room()
        self.btn_save.setEnabled(ready and not self._changed_source and not self._refusal)
        count = len(self._zero)
        if result is not None or count:
            self.lbl_zero.setText(
                f"in {count} rectangle{'s' if count > 1 else ''}" if count
                else "nowhere: all domains are taken as equally strong" if result.fitted.zero.how == "domains"
                else "not known: draw a rectangle"
            )
        self.lbl_zero.setToolTip(self.lbl_zero.text())

    # ................................................................ the table
    def _make_rows(self) -> None:
        self._filling = True
        self.table.setRowCount(self.w1.n_images)
        plain = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        for row in range(self.w1.n_images):
            for column in range(5):
                item = QTableWidgetItem()
                item.setFlags(plain | (Qt.ItemFlag.ItemIsEditable if column == AZIMUTH else Qt.ItemFlag.NoItemFlags))
                if column != IMAGE:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
            self._write_azimuth(row)
        self._filling = False

    def _write_azimuth(self, row: int) -> None:
        azimuth = self._azimuths[row]
        self.table.item(row, AZIMUTH).setText("" if azimuth is None else _minus(f"{azimuth:.6g}"))

    def _fill_table(self) -> None:
        """All but the azimuths, which may be being typed."""
        self._filling = True
        try:
            known = self._result if self._result is not None and not self._must_lay() else None
            found = None
            if known is None and self._roughly is not None:
                found = found_azimuths(self._roughly[1], self._azimuths)
            for row in range(self.table.rowCount()):
                self._fill_row(row, known, found)
        finally:
            self._filling = False

    def _fill_row(self, row: int, known: MagnetizationMap | None, found: list[float] | None) -> None:
        image = known.images[row] if known is not None else None
        lost = image is not None and image.lost
        typed = self._azimuths[row]
        doubtful = set()
        texts = {FOUND: "…", APART: "…", CONTRAST: "…"}
        angle = image.found if image is not None else found[row] if found is not None else None
        if lost:
            texts, doubtful = {FOUND: "nowhere", APART: "–", CONTRAST: "–"}, {FOUND}
        elif angle is not None and np.isfinite(angle):
            off = typed is not None and abs(angle - typed) > AZIMUTH_OFF
            texts[FOUND] = "first" if row == 0 and not off else _minus(f"{angle:.1f}")
            doubtful |= {FOUND} if off else set()
        if image is not None and not lost:
            texts[APART] = f"{image.apart:.1f}" if np.isfinite(image.apart) else "–"
            if image.used and not image.apart <= APART_MOST:
                doubtful.add(APART)
            texts[CONTRAST] = _minus(f"{image.contrast:.2f}") if np.isfinite(image.contrast) else "–"
            fitted = known.fitted
            odd = {fitted.used[k] for k in (*fitted.odd, *fitted.swapped)}
            if row in odd or abs(image.contrast - 1.0) > CONTRAST_OFF:
                doubtful.add(CONTRAST)
        used = self._used[row] and not lost
        first = self.table.item(row, IMAGE)
        first.setText(f"{row + 1} ⇄" if self._exchanged[row] else f"{row + 1}")
        first.setCheckState(Qt.CheckState.Checked if used else Qt.CheckState.Unchecked)
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        first.setFlags(flags if lost else flags | Qt.ItemFlag.ItemIsUserCheckable)
        notes = [
            "It lies nowhere on the others and is left out: lay it by hand" if lost else "Ticked: the image is used",
            *(["w1 and w2 are exchanged in this image"] if self._exchanged[row] else []),
            *(["Laid by hand on three places"] if self._by_hand[row] else []),
        ]
        first.setToolTip("\n".join(notes))
        for column in range(5):
            item = self.table.item(row, column)
            if column in texts:
                item.setText(texts[column])
            font = item.font()
            font.setBold(column in doubtful)
            item.setFont(font)
            item.setData(
                Qt.ItemDataRole.ForegroundRole,
                QColor(tokens().warning) if column in doubtful else None if used else QColor(tokens().disabled_text),
            )

    def _cell_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        row = item.row()
        if item.column() == IMAGE:
            self._used[row] = item.checkState() == Qt.CheckState.Checked
        elif item.column() == AZIMUTH:
            text = item.text().replace("−", "-").replace("°", "").strip()
            number = parse_finite(text)
            if number is not None or not text:
                self._azimuths[row] = number
            self._filling = True
            self._write_azimuth(row)
            self._filling = False
        self._ask()

    @property
    def image(self) -> int:
        """The image that is chosen in the table."""
        return max(self.table.currentRow(), 0)

    def step(self, by: int) -> None:
        self.table.setCurrentCell(int(np.clip(self.image + by, 0, self.table.rowCount() - 1)), max(self.table.currentColumn(), 0))

    def _menu(self, row: int) -> QMenu:
        """What can be done with one image."""
        menu = QMenu(self)
        exchange = menu.addAction("Exchange w1 and w2 in This Image")
        exchange.setCheckable(True)
        exchange.setChecked(self._exchanged[row])
        exchange.triggered.connect(lambda _on: self.exchange(row))
        if row:
            menu.addAction(LAY_BY_HAND).triggered.connect(lambda _on: self.lay_by_hand(row))
            if self._by_hand[row]:
                menu.addAction("Forget the Places Laid by Hand").triggered.connect(lambda _on: self._places_given(row, None))
        return menu

    def _show_menu(self, where) -> None:
        row = self.table.rowAt(where.y())
        if row >= 0:
            menu = self._menu(row)
            menu.aboutToHide.connect(menu.deleteLater)
            menu.popup(self.table.viewport().mapToGlobal(where))

    # .................................................................... help
    def _help(self, answer: Answer) -> None:
        """The link of an answer."""
        self.table.setCurrentCell(answer.layer, AZIMUTH)
        if answer.link == EXCHANGE:
            instead = self._result.fitted.instead
            if instead:  # the other one in place of the one that was exchanged
                self._exchanged[self._result.fitted.used[instead[0]]] = False
            self.exchange(answer.layer)
        else:
            self.lay_by_hand(answer.layer)

    def exchange(self, layer: int) -> None:
        self._exchanged[layer] = not self._exchanged[layer]
        self._ask()

    def lay_by_hand(self, layer: int) -> None:
        """In athina's Warp window: any image but the first, on which the others are laid."""
        if self._by_hand_now is not None and self._by_hand_now.warp.isVisible():
            if self._by_hand_now.layer == layer:
                self._by_hand_now.warp.raise_()
                self._by_hand_now.warp.activateWindow()
                return
            self._by_hand_now.warp.close()
        rows, columns = self.w1.shape2d
        first = tuple((round(x * (columns - 1), 1), round(y * (rows - 1), 1)) for x, y in ((0.28, 0.28), (0.72, 0.28), (0.5, 0.72)))
        start = self._by_hand[layer] or (first, self.expected_on(layer, first))
        now = self._by_hand_now = LayByHand(self, layer, start, (self._raw(0), self._raw(layer)))
        now.given.connect(self._places_given)
        now.destroyed.connect(lambda _gone, now=now: self._by_hand_closed(now))
        now.warp.show()

    def _by_hand_closed(self, now: LayByHand) -> None:
        if self._by_hand_now is now:
            self._by_hand_now = None

    def _places_given(self, layer: int, points: tuple[Points, Points] | None) -> None:
        self._by_hand[layer] = points
        self._used[layer] = True
        self._ask()

    # ............................................................ the rectangles
    def _draw_rectangles(self) -> None:
        for item in self._rectangles:
            self.viewer.plot.removeItem(item)
        self._rectangles = [ZeroRectangle(self.viewer, *self._bounds(one)) for one in self._zero]
        for item in self._rectangles:
            item.sigRegionChanged.connect(self._zero_moved)
            item.sigRegionChangeFinished.connect(self._zero_left)
            item.sigClicked.connect(lambda item, _event: self._choose(self._rectangles.index(item)))
        if self._chosen is not None and self._chosen >= len(self._zero):
            self._chosen = None
        self._choose(self._chosen)

    def _choose(self, chosen: int | None) -> None:
        self._chosen = chosen
        for k, item in enumerate(self._rectangles):
            item.choose(k == chosen)

    def _zero_drawn(self, x: float, y: float, width: float, height: float) -> None:
        self._zero.append(self._pixels(x, y, width, height))
        self._chosen = len(self._zero) - 1
        self._draw_rectangles()
        self._ask()

    def _zero_moved(self, item: ZeroRectangle) -> None:
        self._choose(self._rectangles.index(item))
        self._zero[self._chosen] = self._pixels(*item.pos(), *item.size())
        self._ask()

    def _zero_left(self, item: ZeroRectangle) -> None:
        """On whole pixels, inside the image."""
        item.blockSignals(True)
        item.put(*self._bounds(self._zero[self._rectangles.index(item)]))
        item.blockSignals(False)

    def remove_rectangle(self) -> None:
        """The chosen one: the last that was drawn, moved or clicked."""
        if self._chosen is not None:
            del self._zero[self._chosen]
            self._chosen = len(self._zero) - 1 if self._zero else None
            self._draw_rectangles()
            self._ask()

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove_rectangle()
            event.accept()
        else:
            super().keyPressEvent(event)

    # ............................................................... the picture
    def _raw(self, layer: int) -> np.ndarray:
        """w1 + w2 as they were measured, flipped where asked."""
        flip = -1 if self.chk_flip.isChecked() else 1
        return np.asarray(self.w1.data[layer][::flip], dtype=np.float32) + np.asarray(self._second.data[layer][::flip], np.float32)

    def _laid_result(self) -> MagnetizationMap | None:
        """The map, when its images lie as the picture is to be."""
        same = self._result is not None and self._result.settings.flip_y == self.chk_flip.isChecked()
        return self._result if same else None

    def _turn_shown(self) -> float:
        """How far the picture of the chosen image was turned back, in degrees (as its place has it)."""
        result = self._laid_result()
        return 0.0 if result is None or result.images[self.image].lost else result.images[self.image].place.turn

    def _place_arrow(self, *_args) -> None:
        self.arrow.point_along(folded(self.spin_light.value() - self.spin_fov.value() - self._turn_shown()))

    def _show(self, *_args) -> None:
        shown, result = self.cmb_show.currentText(), self._laid_result()
        layer = self.image
        if shown in (SUM, XMCD):
            image, text = self._image_of(shown, layer, result)
        elif result is None:
            image, text = None, "no map yet"
        else:
            image, text = self._map_of(shown, result)
        self.viewer.image_item.setVisible(image is not None)
        image = np.zeros(self.w1.shape2d, np.float32) if image is None else np.ascontiguousarray(image)
        self.viewer.set_image(
            image, self.w1.x_coords, self.w1.y_coords, {axis: self.w1.axis_label(axis) for axis in "xy"}, auto_levels=False,
        )
        low, high, colors = self._levels(shown, image)
        if colors != self._colors:
            self._colors = colors
            if colors == "blue-white-red":
                self.viewer.hist.gradient.setColorMap(pg.ColorMap([0.0, 0.5, 1.0], ["#2166ac", "#ffffff", "#b2182b"]))
            else:
                self.viewer.hist.gradient.loadPreset(colors)
        self.viewer.hist.setLevels(low, high)
        if shown in (IN_PLANE, OUT) and self.viewer.image_item.isVisible():
            text = _minus(f"{text}, {100 * low:.1f} to {100 * high:.1f} % XMCD")
        self.lbl_shown.setText(text)
        self.lbl_shown.setToolTip(text)
        self.arrow.show(shown in (SUM, XMCD))
        self._place_arrow()
        drawing = self.viewer.drawing_layer
        drawing.set_records([])
        if shown == DIRECTION and result is not None:
            drawing.add_color_wheel(-180.0, 180.0, rotation=-self.spin_fov.value())
            drawing.clear_selection()

    def _image_of(self, shown: str, layer: int, result: MagnetizationMap | None) -> tuple[np.ndarray, str]:
        """(one of the images that lie on each other, as it is stored; what it is)."""
        name = f"image {layer + 1} of {self.w1.n_images}"
        row = result.images[layer] if result is not None else None
        if row is None or row.lost:
            state = "it lies nowhere on the others, shown as it was taken" if row is not None else "as it was taken"
            image = self._raw(layer)
            if shown == XMCD:
                flip = -1 if self.chk_flip.isChecked() else 1
                image = 2.0 * np.asarray(self.w1.data[layer][::flip], np.float32) / np.where(image > 0, image, np.nan) - 1.0
            return image, f"{name}, {state}"
        laid, used = result.laid, result.fitted.used
        if shown == SUM:
            image = laid.w1[layer] + laid.w2[layer]
        elif layer in used:
            image = result.fitted.xmcd[used.index(layer)]
        else:
            with np.errstate(all="ignore"):
                image = (laid.w1[layer] - laid.w2[layer]) / (laid.w1[layer] + laid.w2[layer])
        turned = folded(row.found - result.images[0].found)
        text = f"{name}, turned back by {turned:.1f}°" if layer else f"{name}, the others are laid on it"
        return laid.view.stored(image), _minus(text if row.used else f"{text}, not used")

    def _map_of(self, shown: str, result: MagnetizationMap) -> tuple[np.ndarray | None, str]:
        """(one of the maps, as it is stored; what it is, or why there is none)."""
        fov = self.spin_fov.value()
        image, text = {
            DIRECTION: (
                result.angle,
                "0° to the right of image 1 as it lies" if not result.settings.lab
                else f"0° to the right in the lab; the wheel is turned by {-fov:.4g}° (FoVRot)" if fov
                else "0° to the right in the lab",
            ),
            IN_PLANE: (result.in_plane, "size in the plane"),
            OUT: (result.out, "red: out of the surface"),
            MISFIT: (result.misfit, "black 0, white 3 × the noise"),
        }[shown]
        if image is None:
            return None, "needs a rectangle on a place without magnetism" if shown == OUT else "none: three images always fit"
        return result.laid.view.stored(image), _minus(text)

    def _levels(self, shown: str, image: np.ndarray) -> tuple[float, float, str]:
        """(low, high, colors) of the picture."""
        if shown == DIRECTION:
            return -180.0, 180.0, "cyclic"
        if shown == MISFIT:
            return 0.0, 3.0, "grey"
        step = max(1, int(np.sqrt(image.size / 60_000)))
        some = image[::step, ::step]
        some = some[np.isfinite(some)]
        if not some.size:
            return 0.0, 1.0, "grey"
        if shown == SUM:
            low, high = np.percentile(some, (1.0, 99.7))
            return float(low), float(max(high, low + 1e-9 * max(abs(low), 1e-30))), "grey"
        far = float(max(np.percentile(np.abs(some), 99.0), 1e-9))
        return {XMCD: (-far, far, "grey"), IN_PLANE: (0.0, far, "viridis"), OUT: (-far, far, "blue-white-red")}[shown]

    # ............................................................... the datasets
    @property
    def is_outdated(self) -> bool:
        """Whether w1 or w2 is not what it was when the window was opened."""
        return bool(self._changed_source)

    def sources_changed(self, *, thoroughly: bool = True) -> None:
        """Datasets came, went or were changed: are w1 and w2 what they were?
        Not ``thoroughly``: arrays that were compared already are not again."""
        sources = self.context.sources()
        found = tuple(None if now is None else now.data for now in sources)
        if thoroughly or len(found) != len(self._looked_at) or any(a is not b for a, b in zip(found, self._looked_at)):
            self._looked_at = found
            self._changed_source = next(filter(None, (
                f"{name} was removed: these maps cannot be saved." if now is None
                else "" if same_images(stack, now)
                else f"{name} was changed meanwhile. Open this window again for a map of what it is now."
                for stack, now, name in zip((self.w1, self.w2), sources, ("w1", "w2"))
            )), "")
        if not self._changed_source:
            self.show_names()
        self._say()

    def save_maps(self) -> bool:
        """The maps as datasets; asked once when an answer is orange."""
        self.sources_changed()
        result = self._result
        if not self.btn_save.isEnabled():
            return False
        doubts = [answer for answer in result.answers if answer.state == ORANGE]
        if doubts:
            told = "\n".join(f"{answer.question} {', '.join((answer.value, *answer.notes[:1]))}" for answer in doubts)
            box = QMessageBox(
                QMessageBox.Icon.Warning, "Save Maps", f"{told}\n\nSave the maps all the same?", QMessageBox.StandardButton.Cancel, self,
            )
            save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not save:
                return False
        say_in_window(self, self.context.save(result), 8000)
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.calculator.stop()
        if self._by_hand_now is not None:
            self._by_hand_now.warp.close()
        self.viewer.cleanup_for_close()
        self.closed.emit(self)
        super().closeEvent(event)


def same_images(kept: ImageStack, now: ImageStack) -> bool:
    """Whether a dataset still holds the images it held, on the same axes."""
    return kept.data.shape == now.data.shape and all(
        np.array_equal(first, second, equal_nan=True)
        for first, second in ((kept.x_coords, now.x_coords), (kept.y_coords, now.y_coords), *zip(kept.data, now.data))
    )
