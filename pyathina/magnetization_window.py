"""Analysis > Magnetism > Magnetization Map…: the window that makes the map of a stack of
XMCD images and shows how far it can be believed (the calculation:
:mod:`pyathina.magnetization_map`).

At the left the layers with the direction of the light on each, and the
settings; at the right a layer or one of the maps, and three answers below.
Every change makes the map anew, in a thread (:class:`Calculator`). Nothing is
kept in the experiment before **Save Maps**.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor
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
    QLineEdit,
    QMainWindow,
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
from pyathina.magnetization_map import (
    AS_GIVEN,
    CONTRAST_OFF,
    GOOD,
    MARKS,
    ORANGE,
    QUESTIONS,
    Answer,
    MagnetizationMap,
    Refused,
    Settings,
    check_stack,
    magnetization_map,
    noise_of,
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
    run_dialog,
)
from pyathina.viewer import PEEMImageView
from pyathina.xmld import parse_angle_list

LOGGER = logging.getLogger(__name__)

XMCD, DIRECTION, IN_PLANE, OUT, MISFIT = "XMCD", "Direction", "In plane", "Out of plane", "Misfit"
LAYER, LIGHT, CONTRAST = range(3)  # the columns
LIGHT_COLOR = "#e8590c"


def _minus(text: str) -> str:
    return text.replace("-", "−")


@dataclass
class MagnetizationContext:
    """What the window needs of athina."""

    source: Callable[[], ImageStack | None]  # the stack as it is now
    name: Callable[[], str]
    save: Callable[[MagnetizationMap], str]  # makes the datasets, and says where they are
    to_console: Callable[[Settings], None]


class Calculator(QObject):
    """Makes the map in a thread, for the settings it was asked for last."""

    made = pyqtSignal(object)  # MagnetizationMap
    refused = pyqtSignal(object, str)  # settings, why there is no map
    _told = pyqtSignal(str, tuple)  # by the thread: one of these signals, and its values

    def __init__(self, xmcd: ImageStack, parent: QObject) -> None:
        super().__init__(parent)
        self._xmcd = xmcd
        self._noise: list[np.ndarray] = []  # of each layer: it does not depend on the settings
        self._lock = threading.Lock()
        self._wanted: Settings | None = None
        self._stopped = False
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
        """End at the next step. Nobody waits for it."""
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
                settings.check(self._xmcd.n_images)
                if len(self._noise) < self._xmcd.n_images:
                    self._noise.append(noise_of(self._xmcd.data[len(self._noise)]))
                    continue  # one layer at a time: the user may have changed something, or closed the window
                self._tell("made", magnetization_map(self._xmcd, settings, self._noise))
            except Refused as refused:
                self._tell("refused", settings, str(refused))
            except Exception as exc:
                if not self._stopped:  # (athina may be on its way out)
                    LOGGER.exception("The magnetization map failed")
                self._tell("refused", settings, f"The map could not be made: {str(exc) or type(exc).__name__}")
            done = settings

    def _tell(self, signal: str, *values) -> None:
        try:
            self._told.emit(signal, values)
        except RuntimeError:  # the window is gone
            self._stopped = True

    def _pass_on(self, signal: str, values: tuple) -> None:
        """In the window's thread; what was told before it was closed reaches nobody."""
        if not self._stopped:
            getattr(self, signal).emit(*values)


class _Picture(PEEMImageView):
    """The image view, in which ↑ and ↓ step through the layers."""

    stepped = pyqtSignal(int)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        step = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}.get(event.key())
        if step is None:
            super().keyPressEvent(event)
        else:
            self.stepped.emit(step)
            event.accept()


class LightArrow:
    """Where the light goes on the layer shown, in the upper right corner. (y grows downwards on the picture.)"""

    def __init__(self, viewer: PEEMImageView, first: np.ndarray, last: np.ndarray) -> None:
        """The picture goes from ``first`` to ``last`` (x, y)."""
        size = min(last - first)
        self._middle, self._half = np.array([last[0] - 0.15 * size, first[1] + 0.15 * size]), 0.1 * size
        self.line = pg.PlotCurveItem(pen=pg.mkPen(LIGHT_COLOR, width=3))
        self.head = pg.ArrowItem(headLen=17, tipAngle=34, brush=LIGHT_COLOR, pen=pg.mkPen(LIGHT_COLOR))
        self.label = pg.TextItem("light", color=LIGHT_COLOR, anchor=(0.5, 0.0))
        font = viewer.font()
        font.setBold(True)
        self.label.setFont(font)
        self.label.setPos(self._middle[0], self._middle[1] + 1.1 * self._half)
        for item in (self.line, self.head, self.label):
            viewer.plot.addItem(item, ignoreBounds=True)
            above_drawing(viewer.plot.vb, item)
            item.setZValue(50)

    def show(self, degrees: float | None) -> None:
        """Along ``degrees``, anticlockwise from the right as seen; None: hidden."""
        for item in (self.line, self.head, self.label):
            item.setVisible(degrees is not None)
        if degrees is not None:
            way = np.array([np.cos(np.radians(degrees)), -np.sin(np.radians(degrees))]) * self._half
            tail, tip = self._middle - way, self._middle + way
            self.line.setData([tail[0], tip[0]], [tail[1], tip[1]])
            self.head.setPos(*tip)
            self.head.setStyle(angle=180.0 - degrees)  # ArrowItem points to the left at 0 and turns clockwise as seen


class AnswerBox(QFrame):
    """One of the three answers."""

    LINES = 3

    def __init__(self, question: str) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 5, 9, 6)
        layout.setSpacing(1)
        self.answer: Answer | None = None
        self.value = ElidedLabel()
        font = self.value.font()
        font.setBold(True)
        font.setPixelSize(15)
        self.value.setFont(font)
        self.notes = wrap_without_widening(QLabel())
        self.notes.setTextFormat(Qt.TextFormat.PlainText)
        self.notes.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.notes.setFixedHeight(self.LINES * self.notes.fontMetrics().lineSpacing() + 2)
        for one in (_hint(question), self.value, self.notes):
            layout.addWidget(one)
        self.say(None)

    def say(self, answer: Answer | None, instead: str = "…") -> None:
        """``None``: there is none (yet), which ``instead`` says."""
        self.answer = answer
        roles = {GOOD: "success", ORANGE: "warning"}
        set_label_role(self.value, roles.get(answer.state if answer else None, "heading"))
        set_label_role(self.notes, "hint")
        self.value.setText(f"{MARKS[answer.state]} {answer.value}" if answer else instead)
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


def _angle_box(value: float, low: float, high: float, tip: str, digits: int = 6) -> CompactDoubleSpinBox:
    box = CompactDoubleSpinBox(significant_digits=digits)
    box.setRange(low, high)
    box.setDecimals(digits)
    box.setValue(value)
    box.setSuffix("°")
    box.setKeyboardTracking(False)
    box.setToolTip(tip)
    set_spin_box_width(box, 84)
    return box


def _hint(text: str = "") -> ElidedLabel:
    label = ElidedLabel(text)
    set_label_role(label, "hint")
    label.setToolTip(text)
    return label


class MagnetizationWindow(QMainWindow):
    """The XMCD images, the map made of them, and three answers."""

    closed = pyqtSignal(object)
    SIDE = 380  # px, what stands beside the picture

    def __init__(
        self, xmcd: ImageStack, settings: Settings, context: MagnetizationContext, *, remark: str = "", parent=None,
    ) -> None:
        """Raises Refused for a dataset that no map can be made of. ``xmcd`` is
        kept: it must not change (a copy). ``remark``: what must be said of it."""
        check_stack(xmcd)  # (before there is a window)
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.xmcd, self.context = xmcd, context
        self.source_id = ""  # of the dataset it is a copy of
        self._remark = remark
        self._directions: list[float | None] = list(settings.directions)
        self._used = list(settings.used) or [True] * xmcd.n_images
        self._list_fault = ""  # what is wrong with the typed list
        self._result: MagnetizationMap | None = None
        self._wanted: Settings | None = None
        self._refusal = ""  # why there is no map with these settings
        self._changed_source = ""  # why the maps cannot be saved any more
        self._looked_at = None  # the values of the dataset that were compared last
        self._filling = False

        self.resize(960, 700)
        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._make_side(settings))
        body.addLayout(self._make_picture(), 1)
        outer.addLayout(body, 1)
        answers = QHBoxLayout()
        answers.setSpacing(8)
        self.answers = [AnswerBox(question) for question in QUESTIONS]
        for box in self.answers:
            answers.addWidget(box, 1)
        outer.addLayout(answers)
        foot = QHBoxLayout()
        self.lbl_said = self._wrapped("")
        # The picture must not move under the mouse when the text changes.
        self.lbl_said.setMinimumHeight(2 * self.lbl_said.fontMetrics().lineSpacing())
        self.btn_console = QPushButton("To Console")
        self.btn_console.setToolTip("Write the command that makes this map into the console")
        self.btn_save = QPushButton("Save Maps")
        self.btn_save.setToolTip("The maps as datasets in a new folder")
        set_button_role(self.btn_save, "primary", padding="3px 14px")
        foot.addWidget(self.lbl_said, 1)
        for button in (self.btn_console, self.btn_save):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            foot.addWidget(button)
        outer.addLayout(foot)
        self.setCentralWidget(central)

        self.calculator = Calculator(xmcd, self)
        self.calculator.made.connect(self._made)
        self.calculator.refused.connect(self._was_refused)
        self.btn_console.clicked.connect(self.to_console)
        self.btn_save.clicked.connect(self.save_maps)
        self.table.itemChanged.connect(self._cell_changed)
        self.table.currentCellChanged.connect(lambda row, _column, before, _was: row != before and self._show())
        self.spin_first.valueChanged.connect(self._stepped)
        self.spin_step.valueChanged.connect(self._stepped)
        self.chk_list.toggled.connect(self._list_or_steps)
        self.edit_list.textChanged.connect(self._list_typed)
        for box in (self.spin_grazing, self.spin_worst):
            box.valueChanged.connect(self._ask)
        self.radio_along.toggled.connect(self._ask)
        self.cmb_show.currentTextChanged.connect(self._show)
        self.viewer.stepped.connect(self.step)
        self.viewer.set_layer_wheel_callback(self.step)
        self.show_name()
        self._make_rows()
        self._ask()
        self.table.setCurrentCell(0, LIGHT)
        self.table.setFocus()

    # ........................................................... how it looks
    def _make_side(self, settings: Settings) -> QWidget:
        side = QWidget()
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.table = QTableWidget(0, 3)
        for column, (name, tip) in enumerate((
            ("Layer", "Ticked: the layer is used"),
            ("Light °", "The direction in which the light goes on this image. Double-click to type it"),
            ("Contrast", "The XMCD of the layer against the others: 1.00 is right, −1.00 means that w1 and w2 were "
                         "exchanged in it. It needs four layers or more"),
        )):
            header = QTableWidgetItem(name)
            header.setToolTip(tip)
            self.table.setHorizontalHeaderItem(column, header)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.verticalHeader().setDefaultSectionSize(max(24, self.table.fontMetrics().height() + 6))
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(110)
        show_tick_boxes(self.table)
        layout.addWidget(self.table, 1)

        grid = QGridLayout()
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)
        first, step = self._as_steps() or (0.0, 0.0)
        self.spin_first = _angle_box(first, -1e6, 1e6, "The direction of the light on the image of the first layer", 8)
        self.spin_step = _angle_box(step, -1e6, 1e6, "Added from each layer to the next one: negative is clockwise", 8)
        self.chk_list = QCheckBox("List each")
        self.chk_list.setToolTip("For directions that are not evenly spaced: one for each layer")
        self._natural_width(self.chk_list)
        self.chk_list.setChecked(self._as_steps() is None and None not in self._directions)
        self.edit_list = QLineEdit(self._listed())
        self.edit_list.setCursorPosition(0)  # shows the first directions
        self.edit_list.setToolTip(
            f"One direction for each layer ({self.xmcd.n_images}), in degrees, separated by commas, or by semicolons "
            "when they have decimal commas"
        )
        self._enable_fields()
        steps = QHBoxLayout()
        steps.setSpacing(8)
        for one in (self.spin_first, QLabel("step"), self.spin_step):
            steps.addWidget(one)
        steps.addStretch(1)
        self.spin_grazing = _angle_box(settings.grazing, 0, 90, "The angle between the light and the surface")
        self.radio_along, self.radio_against = QRadioButton("along the light"), QRadioButton("against it")
        (self.radio_along if settings.along else self.radio_against).setChecked(True)
        self._sides = QButtonGroup(self)
        points = QHBoxLayout()
        points.setSpacing(12)
        for radio in (self.radio_along, self.radio_against):
            radio.setToolTip(
                "Where the XMCD is positive (bright), the magnetization points along the light, or against it. It "
                "depends on the helicities and on the edge, and turns every arrow round"
            )
            self._natural_width(radio)
            self._sides.addButton(radio)
            points.addWidget(radio)
        points.addStretch(1)
        self.spin_worst = _angle_box(settings.worst, 0.5, 180, "Pixels whose direction is known worse stay empty")
        for row, (name, *fields) in enumerate((
            ("First direction", (steps, 3)),
            (self.chk_list, (self.edit_list, 3)),
            ("", (_hint("as the light goes on the image: 0° right, 90° up"), 3)),
            ("Above surface", (self.spin_grazing, 1), (_hint("the angle of the light"), 2)),
            ("Bright: m points", (points, 3)),
            ("Leave out", (self.spin_worst, 1), (_hint("what is known worse than this"), 2)),
        )):
            grid.addWidget(QLabel(name) if isinstance(name, str) else name, row, 0)
            column = 1
            for field, wide in fields:
                (grid.addLayout if isinstance(field, QHBoxLayout) else grid.addWidget)(field, row, column, 1, wide)
                column += wide
        side.setFixedWidth(max(self.SIDE, side.minimumSizeHint().width()))
        return side

    @staticmethod
    def _wrapped(text: str) -> QLabel:
        label = wrap_without_widening(QLabel(text))
        label.setTextFormat(Qt.TextFormat.PlainText)
        set_label_role(label, "hint")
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
        self.cmb_show.addItems([XMCD, DIRECTION, IN_PLANE, OUT, MISFIT])
        self.lbl_shown = ElidedLabel()
        row.addWidget(QLabel("Show"))
        row.addWidget(self.cmb_show)
        row.addSpacing(6)
        row.addWidget(self.lbl_shown, 1)
        self.viewer = _Picture(PEEMSignals())
        self.viewer.setMinimumSize(320, 240)
        self.viewer.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.viewer.set_aspect_locked(True)
        self._colors = ""
        ends = lambda axis, count: sorted(self.xmcd.pixel_to_coord_float(axis, pixel) for pixel in (-0.5, count - 0.5))
        (x0, x1), (y0, y1) = ends("x", self.xmcd.shape2d[1]), ends("y", self.xmcd.shape2d[0])
        self.arrow = LightArrow(self.viewer, np.array([x0, y0]), np.array([x1, y1]))
        layout.addLayout(row)
        layout.addWidget(self.viewer, 1)
        self.lbl_hint = _hint()
        layout.addWidget(self.lbl_hint)
        return layout

    def show_name(self) -> None:
        self.setWindowTitle(f"Magnetization Map: {self.context.name()}")

    def refresh_look(self) -> None:
        """Light and dark have been changed."""
        self._fill_table()

    # ........................................................... the directions
    def _as_steps(self) -> tuple[float, float] | None:
        """(first, step) when the directions are evenly spaced."""
        if None in self._directions:
            return None
        steps = np.diff(self._directions)
        if not np.allclose(steps, np.mean(steps), rtol=1e-9, atol=1e-9):
            return None
        return self._directions[0], float(np.mean(steps))

    def _listed(self) -> str:
        return ", ".join(f"{one:.10g}" for one in self._directions if one is not None)

    def _enable_fields(self) -> None:
        listed = self.chk_list.isChecked()
        self.edit_list.setEnabled(listed)
        self.spin_first.setEnabled(not listed)
        self.spin_step.setEnabled(not listed)

    def _take(self, directions) -> None:
        """New directions, from one of the fields: the table and the others follow."""
        self._directions, self._list_fault = [None if one is None else float(one) for one in directions], ""
        if not self.edit_list.hasFocus() or not self.chk_list.isChecked():
            with QSignalBlocker(self.edit_list):
                self.edit_list.setText(self._listed())
                self.edit_list.setCursorPosition(0)
        self._write_directions()
        self._ask()

    def _stepped(self, *_args) -> None:
        self._take(self.spin_first.value() + self.spin_step.value() * np.arange(self.xmcd.n_images))

    def _list_or_steps(self, listed: bool) -> None:
        self._enable_fields()
        if not listed:
            self._stepped()

    def _list_typed(self, text: str) -> None:
        try:
            self._take(parse_angle_list(text, self.xmcd.n_images))
        except ValueError as fault:
            self._list_fault = str(fault)
            self._ask()

    # ............................................................ the settings
    def settings(self) -> Settings:
        """What the user has given."""
        return Settings(
            directions=tuple(self._directions), grazing=self.spin_grazing.value(), along=self.radio_along.isChecked(),
            worst=self.spin_worst.value(), used=() if all(self._used) else tuple(self._used),
        )

    def _ask(self, *_args) -> None:
        """Something was changed: make the map anew."""
        before, self._wanted = self._wanted, None if self._list_fault else self.settings()
        if self._wanted is None:
            for box in self.answers:
                box.say(None, "–")
        elif self._wanted != before:
            self.calculator.ask(self._wanted)
        else:
            return
        self._refusal = self._list_fault
        self._fill_table()
        self._show()
        self._say()

    def _is_ready(self) -> bool:
        """Whether the map that is there is that of the settings."""
        return self._result is not None and self._result.settings == self._wanted

    def _made(self, result: MagnetizationMap) -> None:
        self._result = result
        if self._is_ready():  # (else the next one is on its way)
            self._refusal = ""
            for box, answer in zip(self.answers, result.answers):
                box.say(answer)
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

    def _say(self) -> None:
        """The last line, and whether the maps can be saved."""
        role = "warning"
        if self._changed_source or self._refusal:
            text = self._changed_source or self._refusal
        elif self._remark:
            text = f"{self._remark} {AS_GIVEN}"
        else:
            text, role = AS_GIVEN, "hint"
        self.lbl_said.setText(text)
        self.lbl_said.setToolTip(text)
        set_label_role(self.lbl_said, role)
        self.btn_save.setEnabled(self._is_ready() and not self._changed_source and not self._refusal)
        self.btn_console.setEnabled(not self._refusal)

    # ................................................................ the table
    def _make_rows(self) -> None:
        self._filling = True
        self.table.setRowCount(self.xmcd.n_images)
        flags = Qt.ItemFlag
        plain = flags.ItemIsEnabled | flags.ItemIsSelectable
        more = {LAYER: flags.ItemIsUserCheckable, LIGHT: flags.ItemIsEditable, CONTRAST: flags.NoItemFlags}
        for row in range(self.xmcd.n_images):
            for column, flag in more.items():
                item = QTableWidgetItem()
                item.setFlags(plain | flag)
                if column == LAYER:
                    item.setText(str(row + 1))
                    item.setCheckState(Qt.CheckState.Checked if self._used[row] else Qt.CheckState.Unchecked)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self._filling = False
        self._write_directions()

    def _write_directions(self) -> None:
        self._filling = True
        for row, one in enumerate(self._directions):
            self.table.item(row, LIGHT).setText("" if one is None else _minus(f"{one:.6g}"))
        self._filling = False

    def _fill_table(self) -> None:
        """All but the directions, which may be being typed."""
        self._filling = True
        result = self._result if self._is_ready() else None
        for row, used in enumerate(self._used):
            contrast = result.contrast[row] if result is not None else np.nan
            unknown = "–" if result is not None or self._refusal else "…"
            self.table.item(row, CONTRAST).setText(_minus(f"{contrast:.2f}") if np.isfinite(contrast) else unknown)
            doubtful = result is not None and (row == result.odd or abs(contrast - 1.0) > CONTRAST_OFF)
            for column in range(3):
                item, warned = self.table.item(row, column), doubtful and column == CONTRAST
                font = item.font()
                font.setBold(warned)
                item.setFont(font)
                item.setData(
                    Qt.ItemDataRole.ForegroundRole,
                    QColor(tokens().warning) if warned else None if used else QColor(tokens().disabled_text),
                )
        self._filling = False

    def _cell_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        row = item.row()
        if item.column() == LAYER:
            self._used[row] = item.checkState() == Qt.CheckState.Checked
            self._ask()
        elif item.column() == LIGHT:
            number = parse_finite(item.text().replace("−", "-").replace("°", ""))
            if number is None:  # it stays what it was
                self._write_directions()
                return
            directions = list(self._directions)
            directions[row] = number
            with QSignalBlocker(self.chk_list):
                self.chk_list.setChecked(True)
            self._enable_fields()
            self._take(directions)

    # ............................................................... the layers
    @property
    def layer(self) -> int:
        """The layer that is chosen in the table."""
        return max(self.table.currentRow(), 0)

    def step(self, by: int) -> None:
        row = int(np.clip(self.layer + by, 0, self.table.rowCount() - 1))
        self.table.setCurrentCell(row, max(self.table.currentColumn(), 0))

    # ............................................................... the picture
    def _show(self, *_args) -> None:
        shown, result = self.cmb_show.currentText(), self._result
        if shown == XMCD:
            image = self.xmcd.data[self.layer]
            text = f"layer {self.layer + 1} of {self.xmcd.n_images}{'' if self._used[self.layer] else ', not used'}"
        elif result is None:
            image, text = None, "no map yet"
        else:
            image, text = {
                DIRECTION: (result.angle, "0° to the right on the image, 90° up"),
                IN_PLANE: (result.in_plane, "size in the plane"),
                OUT: (result.out, "red: out of the surface"),
                MISFIT: (
                    result.misfit,
                    "none: three layers always fit" if result.misfit is None else "black 0, white 3 × the noise",
                ),
            }[shown]
        self.viewer.image_item.setVisible(image is not None)
        image = np.zeros(self.xmcd.shape2d, np.float32) if image is None else np.asarray(image, dtype=np.float32)
        self.viewer.set_image(
            image, self.xmcd.x_coords, self.xmcd.y_coords, {axis: self.xmcd.axis_label(axis) for axis in "xy"},
            auto_levels=False,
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
            text = _minus(f"{low:.2g} to {high:.2g}, {text}")
        self.lbl_shown.setText(text)
        self.lbl_shown.setToolTip(text)
        self.lbl_hint.setText(
            "A constant added to all XMCD images looks the same." if shown == OUT
            else "↑ ↓ step through the layers. The arrow is the light."
        )
        self.arrow.show(self._directions[self.layer] if shown == XMCD else None)
        drawing = self.viewer.drawing_layer
        drawing.set_records([])
        if shown == DIRECTION and result is not None:
            drawing.add_color_wheel(-180.0, 180.0)
            drawing.clear_selection()

    @staticmethod
    def _levels(shown: str, image: np.ndarray) -> tuple[float, float, str]:
        """(low, high, colors) of the picture."""
        if shown == DIRECTION:
            return -180.0, 180.0, "cyclic"
        if shown == MISFIT:
            return 0.0, 3.0, "grey"
        step = max(1, int(np.sqrt(image.size / 60_000)))
        some = np.abs(image[::step, ::step])
        some = some[np.isfinite(some)]
        far = float(max(np.percentile(some, 99.0), 1e-9)) if some.size else 1.0
        return {XMCD: (-far, far, "grey"), IN_PLANE: (0.0, far, "viridis"), OUT: (-far, far, "blue-white-red")}[shown]

    # ............................................................... the dataset
    @property
    def is_outdated(self) -> bool:
        """Whether the dataset is not what it was when the window was opened."""
        return bool(self._changed_source)

    def source_changed(self, *, thoroughly: bool = True) -> None:
        """Datasets came, went or were changed: is this one what it was? Not
        ``thoroughly``: an array that was compared already is not again."""
        now = self.context.source()
        data = None if now is None else now.data
        if thoroughly or data is None or data is not self._looked_at:
            self._looked_at = data
            self._changed_source = (
                "The stack was removed: these maps cannot be saved." if now is None
                else "" if same_images(self.xmcd, now)
                else "The stack was changed meanwhile. Open this window again for a map of what it is now."
            )
        if now is not None:
            self.show_name()
        self._say()

    def _finish_typing(self) -> None:
        """A number that is still being typed counts, too."""
        self.viewer.setFocus()  # (a cell of the table takes its text then)
        for box in (self.spin_first, self.spin_step, self.spin_grazing, self.spin_worst):
            box.interpretText()

    def to_console(self) -> None:
        self._finish_typing()
        if not self._refusal:
            self.context.to_console(self.settings())

    def save_maps(self) -> bool:
        """The maps as datasets; asked once when an answer is orange."""
        self._finish_typing()
        self.source_changed()
        result = self._result
        if not self.btn_save.isEnabled():
            return False
        doubts = [answer for answer in result.answers if answer.state == ORANGE]
        if doubts:
            told = "\n".join(f"{answer.question} {', '.join((answer.value, *answer.notes[:1]))}" for answer in doubts)
            box = QMessageBox(
                QMessageBox.Icon.Warning, "Save Maps", f"{told}\n\nSave the maps all the same?",
                QMessageBox.StandardButton.Cancel, self,
            )
            save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            run_dialog(box)
            if box.clickedButton() is not save:
                return False
        say_in_window(self, self.context.save(result), 8000)
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.calculator.stop()
        self.viewer.cleanup_for_close()
        self.closed.emit(self)
        super().closeEvent(event)


def same_images(kept: ImageStack, now: ImageStack) -> bool:
    """Whether a dataset still holds the images it held, on the same axes."""
    return kept.data.shape == now.data.shape and all(
        np.array_equal(first, second, equal_nan=True)
        for first, second in ((kept.x_coords, now.x_coords), (kept.y_coords, now.y_coords), *zip(kept.data, now.data))
    )
