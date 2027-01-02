from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import sys
from time import monotonic
from typing import Callable
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QLocale, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QDoubleValidator,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QProxyStyle,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QKeySequenceEdit,
    QLayout,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina import command_search
from pyathina.formatting import compact_number
from pyathina.plain_text import plain_label
from pyathina.qt_exit import install_application_event_filter
from pyathina.theme import set_label_role


class FlowLayout(QLayout):
    """Lay widgets out in a row that wraps onto new lines when narrow.

    Toolbars stay on one line in normal windows and still let the window
    shrink: the minimum width is that of the widest single item. Widgets
    added after :meth:`addStretch` sit together at the right end of the
    last line, or of a line of their own when that line has no room.
    """

    def __init__(self, parent=None, *, spacing: int = 4) -> None:
        super().__init__(parent)
        self._items = []
        self._gaps: dict[int, int] = {}
        self._right_from: int | None = None
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item) -> None:  # noqa: N802 (Qt API)
        # The Mac draws its own buttons larger than the size it tells a
        # layout, into margins this one does not have: the rows cut them off.
        if item.widget() is not None:
            item.widget().setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        self._items.append(item)

    def addSpacing(self, size: int) -> None:  # noqa: N802 (Qt API)
        """Add extra space before the next widget, dropped at line starts."""
        self._gaps[len(self._items)] = int(size)

    def addStretch(self) -> None:  # noqa: N802 (Qt API)
        """The widgets added from now on go to the right end of the last
        line (once only)."""
        self._right_from = len(self._items)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 (Qt API)
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 (Qt API)
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):  # noqa: N802 (Qt API)
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def height_for_width(self, width: int, *, shown=()) -> int:
        """:meth:`heightForWidth` with the hidden widgets in ``shown``
        counted as shown."""
        return self._do_layout(
            QRect(0, 0, width, 0), test_only=True, shown=tuple(shown)
        )

    def setGeometry(self, rect) -> None:  # noqa: N802 (Qt API)
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        width = 0
        height = 0
        visible = self._visible_items()
        for index, item in enumerate(visible):
            hint = item.sizeHint()
            width += hint.width() + (self.spacing() if index else 0)
            height = max(height, hint.height())
        # The extra space before each shown widget but the first (a hidden
        # widget takes its space with it, as in _do_layout).
        shown = {id(item) for item in visible[1:]}
        width += sum(
            gap
            for index, gap in self._gaps.items()
            if index < len(self._items) and id(self._items[index]) in shown
        )
        margins = self.contentsMargins()
        return QSize(
            width + margins.left() + margins.right(),
            height + margins.top() + margins.bottom(),
        )

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt API)
        size = QSize()
        for item in self._visible_items():
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )

    def _visible_items(self):
        return [
            item
            for item in self._items
            if item.widget() is None or not item.widget().isHidden()
        ]

    def _do_layout(self, rect, *, test_only: bool, shown=()) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )

        def visible(item) -> bool:
            widget = item.widget()
            return widget is None or not widget.isHidden() or widget in shown

        def size_of(item) -> QSize:
            # A layout gives a hidden widget no size, also one in ``shown``.
            return item.widget().sizeHint() if item.widget() in shown else item.sizeHint()

        right_from = len(self._items) if self._right_from is None else self._right_from
        lines: list[list[tuple[object, int]]] = [[]]
        x = area.x()
        for index, item in enumerate(self._items[:right_from]):
            if not visible(item):
                continue
            width = size_of(item).width()
            gap = self._gaps.get(index, 0) if lines[-1] else 0
            start = x + gap
            if lines[-1] and start + width > area.right() + 1:
                lines.append([])
                start = area.x()
            lines[-1].append((item, start))
            x = start + width + self.spacing()
        group = [
            item for item in self._items[right_from:] if visible(item)
        ]
        if group:
            widths = [size_of(item).width() for item in group]
            start = area.right() + 1 - (
                sum(widths) + self.spacing() * (len(widths) - 1)
            )
            if lines[-1] and start < x:  # no room after the others
                lines.append([])
            if start < area.x():
                # Wider than the row: one widget after the other, wrapping.
                start = area.x()
                for item, width in zip(group, widths):
                    if lines[-1] and start + width > area.right() + 1:
                        lines.append([])
                        start = area.x()
                    lines[-1].append((item, start))
                    start += width + self.spacing()
            else:
                for item, width in zip(group, widths):
                    lines[-1].append((item, start))
                    start += width + self.spacing()
        y = area.y()
        for line in lines:
            if not line:
                continue
            height = max(size_of(item).height() for item, _ in line)
            if not test_only:
                for item, start in line:
                    hint = size_of(item)
                    top = y + (height - hint.height()) // 2
                    item.setGeometry(QRect(QPoint(start, top), hint))
            y += height + self.spacing()
        return max(0, y - self.spacing() - rect.y()) + margins.bottom()


class TickBoxStyle(QProxyStyle):
    """The application's style, with the tick boxes of lists, trees and
    tables drawn here. In a program built for macOS 26 or later, as the
    standalone athina, Qt 6.11 draws the first row's box in the corner of
    the view and none of the others (the user, 2026-12-13: "Repeat operation
    does not allow to select the other waves")."""

    def drawPrimitive(self, element, option, painter, widget=None) -> None:  # noqa: N802 (Qt API)
        if element == QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck:
            self._draw_tick_box(option, painter)
        else:
            super().drawPrimitive(element, option, painter, widget)

    @staticmethod
    def _draw_tick_box(option, painter: QPainter) -> None:
        state, flag, palette = option.state, QStyle.StateFlag, option.palette
        ticked, partly = bool(state & flag.State_On), bool(state & flag.State_NoChange)
        rect = QRectF(option.rect)
        side = min(rect.width(), rect.height(), 14.0) - 1.0
        box = QRectF(0.0, 0.0, side, side)
        box.moveCenter(rect.center())
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not state & flag.State_Enabled:
            painter.setOpacity(0.4)
        edge = QColor(palette.color(QPalette.ColorRole.Text))
        edge.setAlpha(130)
        fill = palette.color(QPalette.ColorRole.Base)
        if ticked or partly:
            # Qt has the accent color since 6.6.
            fill = palette.color(getattr(QPalette.ColorRole, "Accent", QPalette.ColorRole.Highlight))
            # Seen on a selected row too, which has the same color.
            edge = QColor("white") if state & flag.State_Selected else fill
        painter.setPen(QPen(edge, 1.0))
        painter.setBrush(fill)
        painter.drawRoundedRect(box, 3.5, 3.5)
        mark = QPen(QColor("white"), 1.8)
        mark.setCapStyle(Qt.PenCapStyle.RoundCap)
        mark.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(mark)
        points = ((0.24, 0.53), (0.43, 0.72), (0.77, 0.29)) if ticked else ((0.27, 0.5), (0.73, 0.5)) if partly else ()
        painter.drawPolyline(QPolygonF([QPointF(box.x() + x * side, box.y() + y * side) for x, y in points]))
        painter.restore()


_tick_box_style: TickBoxStyle | None = None


def show_tick_boxes(view: QAbstractItemView) -> None:
    """Call for every list, tree or table with tick boxes: on the Mac they
    are drawn by :class:`TickBoxStyle`."""
    global _tick_box_style
    if sys.platform != "darwin":
        return
    if _tick_box_style is None or sip.isdeleted(_tick_box_style):
        # One for all; a view does not own its style, the application does.
        _tick_box_style = TickBoxStyle()
        _tick_box_style.setParent(QApplication.instance())
    view.setStyle(_tick_box_style)


def tick_by_row(view: QListWidget) -> None:
    """A click anywhere on a row of ``view`` ticks or unticks it, as a click
    on its box does."""
    pressed: dict = {}

    def press(item) -> None:
        pressed["item"], pressed["state"] = item, item.checkState()

    def click(item) -> None:
        wanted = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
        # On the box itself Qt changed it already.
        if item.flags() & wanted == wanted and pressed.get("item") is item and pressed["state"] == item.checkState():
            checked = item.checkState() == Qt.CheckState.Checked
            item.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)

    view.itemPressed.connect(press)
    view.itemClicked.connect(click)
    # A press on the box itself is not told; what changed since ends the last.
    view.itemChanged.connect(lambda _item: pressed.clear())


def defer_call(parent, callback, milliseconds: int = 0):
    """Run later only while the owning QObject is alive."""
    owner = weakref.ref(parent)

    def run():
        target = owner()
        if target is not None and not sip.isdeleted(target):
            callback()

    QTimer.singleShot(milliseconds, run)


class _KeysWait(QObject):
    """The event filter of :func:`keys_wait`: it looks after the first box."""

    def __init__(self, seconds: float, release: Callable[[], object]) -> None:
        super().__init__()
        self._seconds = seconds
        self._release = release  # the system's own dialogs again
        self._seen = False
        self._box: QDialog | None = None  # from its Show to its Hide: Qt deletes it then
        self._quiet_since: float | None = None  # None: keys count

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Show:
            if (
                not self._seen and isinstance(watched, QDialog) and watched.isModal()
                and not isinstance(watched, QProgressDialog)
            ):
                self._seen, self._box, self._quiet_since = True, watched, monotonic()
                if not isinstance(watched, QMessageBox):
                    self._release()  # it may open a file dialog
        elif kind == QEvent.Type.Hide:
            if watched is self._box:
                self._box = self._quiet_since = None
                self._release()
        elif self._quiet_since is not None and kind in (QEvent.Type.KeyPress, QEvent.Type.Shortcut):
            now = monotonic()
            if now - self._quiet_since < self._seconds:
                self._quiet_since = now
                return True
            self._quiet_since = None
        return False


@contextmanager
def keys_wait(seconds: float = 0.7):
    """For what ends work in the background (also as its decorator): a box it
    opens comes by itself, while the user types somewhere else, and the next
    Return was an answer nobody gave. Keys do nothing in it until it has been
    on screen for ``seconds`` with none pressed. (Only in the first one: who
    has answered it is there.)"""
    app = QApplication.instance()
    # Keys in the Mac's own alerts do not come by here: the box is Qt's. What
    # follows it, a file dialog say, is the system's.
    own = Qt.ApplicationAttribute.AA_DontUseNativeDialogs
    before = app.testAttribute(own)
    app.setAttribute(own, True)
    waiting = _KeysWait(seconds, lambda: app.setAttribute(own, before))
    install_application_event_filter(waiting, app)
    try:
        yield
    finally:
        app.removeEventFilter(waiting)
        app.setAttribute(own, before)


def run_dialog(dialog: QDialog) -> bool:
    """Run a dialog with exec(): whether it was accepted. It is deleted when
    its caller has returned, who may read it, or run it again, until then. As
    a child of its window it stayed there, hidden, until athina quit: one more
    at each opening, some with a stack or the whole experiment."""
    try:
        return dialog.exec() == QDialog.DialogCode.Accepted
    finally:
        with suppress(RuntimeError):  # it went with its window meanwhile
            dialog.deleteLater()


def ask_color(start: QColor, parent: QWidget, title: str = "", *, opacity: bool = False, over: QWidget | None = None) -> QColor:
    """The color the user chooses, not valid when they cancel. The window of
    ``parent`` is in front again then, above the one it belongs to or ``over``:
    when the Mac closes its color window it puts one of athina's in front by
    itself, and that was the Data Browser, over the graph one works on."""
    options = QColorDialog.ColorDialogOption.ShowAlphaChannel if opacity else QColorDialog.ColorDialogOption(0)
    color = QColorDialog.getColor(start, parent, title, options)
    window = parent.window()
    windows, below = [window], over or window.parentWidget()
    while below is not None:
        windows.append(below.window())
        # (A dialog of a dialog; a graph belongs to the Data Browser.)
        below = windows[-1].parentWidget() if isinstance(windows[-1], QDialog) else None
    for one in reversed(windows):
        if one.isVisible():
            one.raise_()
    window.activateWindow()
    return color


def menu_text(name: str) -> str:
    """A name as the text of a menu entry: "&" shows as it is, instead of
    marking the next letter as the entry's mnemonic."""
    return name.replace("&", "&&")


def add_menu_entry(menu, text: str, before: QAction | None = None) -> QAction:
    """Add an entry that shows ``text`` as it is (the name of a window,
    file, notebook or command can be anything) and stays in its menu: at its
    end, or before another entry.

    "&" shows as it is. On macOS, Qt moves an entry whose text starts with
    About, Config, Preference, Options, Setting, Setup, Quit or Exit (or
    ends with About) to the application menu, in place of its About,
    Settings or Quit entry, as soon as the entry joins its menu; when the
    entry is deleted (menus rebuilt as they open) or its role changes, that
    entry of the application menu is hidden. So the role is set before the
    entry joins the menu."""
    action = QAction(menu_text(text), menu)
    action.setMenuRole(QAction.MenuRole.NoRole)
    menu.insertAction(before, action)
    return action


class RefreshingComboBox(QComboBox):
    """A list (of datasets, say) that fills itself again when it opens."""

    def __init__(self, refresh: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self._refresh = refresh

    def refill(self) -> None:
        """Fill the list again now (a dataset dragged over it, say)."""
        self._refresh()

    def showPopup(self) -> None:  # noqa: N802 (Qt API)
        self._refresh()
        super().showPopup()


def wrap_without_widening(label: QLabel) -> QLabel:
    """Make a label wrap at spaces without ever widening its window: a
    word longer than the room (a long dataset name) is cut at the edge.
    Give it the whole text as a tooltip where that matters."""
    label.setWordWrap(True)
    policy = label.sizePolicy()  # keeps the height-for-width of word wrap
    policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
    label.setSizePolicy(policy)
    return label


class ElidedLabel(QLabel):
    """A one-line label shortened (…) when it is narrower than its text, so
    that a long readout never widens its window; ``text()`` is the whole
    text."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        self._full = str(text)
        self._fit()

    def text(self) -> str:
        return self._full

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fit()

    def _fit(self) -> None:
        shown = self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideRight, max(1, self.width())
        )
        if QLabel.text(self) != shown:
            QLabel.setText(self, shown)


class FormNoteLabel(ElidedLabel):
    """Plain text on one line in a form row (QFormLayout), shortened where the
    form is narrower than the text; it never widens its window.

    Wrapped onto a second line it was cut off at the top and bottom: the form
    gave the row the height of one line. It asks for the width of its whole
    text, which some styles (the Mac's) give a field and no more."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        super().setText(text)
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        margins = self.contentsMargins()
        width = self.fontMetrics().horizontalAdvance(self.text()) + margins.left() + margins.right()
        return QSize(width + 2 * self.margin() + 2, super().sizeHint().height())  # 2: rounding


# What the arrows and the frame of a spin box take of its width on the Mac,
# where the fixed widths were chosen, and the most they take in a style that
# puts one arrow above the other (Fusion, Windows 10), where those widths do.
_MAC_SPIN_BOX_PARTS = 16
_STACKED_SPIN_BOX_PARTS = 24


def for_text_size(widget: QWidget, width: int) -> int:
    """``width`` pixels, chosen for the usual text of 13 pixels, or as much more
    as the text is larger: for a box with a long number, which would hide its
    first digits."""
    return round(width * max(1.0, widget.fontInfo().pixelSize() / 13.0))


def set_spin_box_width(spin: QAbstractSpinBox, width: int) -> None:
    """Fix the width of a spin box: ``width`` pixels, and wider where the
    arrows lie side by side, so that its number has the room it has on the
    Mac. That is how Windows 11 draws them: a field of 50 pixels showed the
    two arrows and no number (a Windows user, 2026-12-12)."""
    option = QStyleOptionSpinBox()
    option.initFrom(spin)
    option.frame = spin.hasFrame()
    option.buttonSymbols = spin.buttonSymbols()
    option.rect = QRect(0, 0, 400, spin.sizeHint().height())
    number = spin.style().subControlRect(
        QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxEditField, spin
    )
    parts = option.rect.width() - number.width()
    wider = parts - _MAC_SPIN_BOX_PARTS if parts > _STACKED_SPIN_BOX_PARTS else 0
    spin.setFixedWidth(int(width) + wider)


class CompactDoubleSpinBox(QDoubleSpinBox):
    """Show significant digits without padding values with trailing zeroes."""

    def __init__(self, *args, significant_digits: int = 8, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._significant_digits = max(1, int(significant_digits))

    def textFromValue(self, value: float) -> str:
        return compact_number(value, self._significant_digits)

    def _numeric_text(self, text: str) -> str:
        text = text.strip()
        if self.prefix() and text.startswith(self.prefix()):
            text = text[len(self.prefix()):]
        if self.suffix() and text.endswith(self.suffix()):
            text = text[:-len(self.suffix())]
        # Without spaces: of 12 000 only the 12 was taken.
        return "".join(text.split())

    def validate(self, text: str, position: int):
        validator = QDoubleValidator(self.minimum(), self.maximum(), self.decimals())
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
        validator.setLocale(locale)
        validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
        state, _, _ = validator.validate(self._numeric_text(text), position)
        return state, text, position

    def valueFromText(self, text: str) -> float:
        numeric = self._numeric_text(text)
        # Qt reparses on focus changes and stepping. An unchanged compact
        # representation must not replace the stored full-precision value.
        if numeric == self.textFromValue(self.value()):
            return self.value()
        try:
            return float(numeric)
        except ValueError:
            return self.value()


class LeaveOutRow(QWidget):
    """Leave out dark pixels, and below which share of the median light: the
    line of every window that divides by an image. Off at the start."""

    PERCENT = 5.0  # to start with

    changed = pyqtSignal()

    def __init__(self, divided_by: str, *, text: str = "Leave out dark pixels", parent=None) -> None:
        """``divided_by``: the image, as the tooltip calls it."""
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.check = QCheckBox(text)
        self.spin = CompactDoubleSpinBox()
        self.spin.setDecimals(2)
        self.spin.setRange(0.01, 90.0)
        self.spin.setValue(self.PERCENT)
        self.spin.setSuffix(" %")
        self.spin.setKeyboardTracking(False)
        set_spin_box_width(self.spin, 54)
        self.spin.setEnabled(False)
        for widget in (self.check, self.spin):
            widget.setToolTip(
                f"The result is empty where {divided_by} is below this share of its median: "
                "too little light for a ratio, as around a round field of view. "
                "The median is that of the pixels with light."
            )
            row.addWidget(widget)
        row.addStretch(1)
        self.check.toggled.connect(self.spin.setEnabled)
        self.check.toggled.connect(lambda _on: self.changed.emit())
        self.spin.valueChanged.connect(lambda _value: self.changed.emit())

    def percent(self) -> float:
        """0 when it is off."""
        return float(self.spin.value()) if self.check.isChecked() else 0.0

    def set_percent(self, percent: float) -> None:
        """0 takes the tick off, and the number is the first one again."""
        self.spin.setValue(percent or self.PERCENT)
        self.check.setChecked(bool(percent))

    def take_from(self, other: LeaveOutRow) -> None:
        """The same as in ``other``, the number also while it is off."""
        self.spin.setValue(other.spin.value())
        self.check.setChecked(other.check.isChecked())


class ExactDoubleSpinBox(CompactDoubleSpinBox):
    """A number in the unit of an image's values, which may be 1e-11 (currents
    in A) or 1e13: kept as typed. Shown with ``shown_decimals`` decimals, and
    with the digits it has (3e-11) where these would show another number."""

    _KEPT_DECIMALS = 40  # Qt rounds the number to them, not only its text

    def __init__(self, shown_decimals: int, parent=None) -> None:
        self._shown_decimals = int(shown_decimals)
        super().__init__(parent)
        self.setRange(-1.0e15, 1.0e15)
        self.setDecimals(self._KEPT_DECIMALS)

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt API)
        text = f"{value:.{self._shown_decimals}f}"
        return text if float(text) == value else repr(float(value))

    def stepBy(self, steps: int) -> None:  # noqa: N802 (Qt API)
        super().stepBy(steps)
        self.set_rounded(self.value(), self._shown_decimals)  # 1.1 - 1 is 0.1

    def set_rounded(self, value: float, decimals: int) -> None:
        """Take ``value`` rounded as a box with ``decimals`` decimals does."""
        self.setDecimals(decimals)
        self.setValue(value)
        self.setDecimals(self._KEPT_DECIMALS)


@dataclass(frozen=True)
class UserCommand:
    command_id: str
    label: str
    callback: Callable[[], None]
    category: str = "General"
    enabled: Callable[[], bool] | None = None
    default_shortcut: str = ""
    # For Search Commands: its place in the menus, its names and what else
    # people call it, its key as it is shown, whether it changes the data as
    # soon as it is chosen, or is chosen only by its own name, whether it is
    # for the window in front (a graph), and what it waits for while greyed.
    place: str = ""
    search: command_search.Entry | None = None
    key: str = ""
    at_once: bool = False
    by_name: bool = False
    near: bool = False
    needs: str = ""
    # What its key says while it is greyed; without it, nothing.
    why_not: Callable[[], str] | None = None

    def is_enabled(self) -> bool:
        return self.enabled is None or bool(self.enabled())


RETURN_KEYS = (Qt.Key.Key_Return, Qt.Key.Key_Enter)


class _ReturnsWait(QObject):
    """The event filter of :func:`returns_wait`; it goes when its time is over."""

    current: _ReturnsWait | None = None

    def __init__(self, seconds: float) -> None:
        super().__init__(QApplication.instance())
        self._seconds = seconds
        self._until = monotonic() + seconds
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._look)
        self._timer.start()

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Show:
            if isinstance(watched, QWidget) and watched.isWindow():
                self._until = monotonic() + self._seconds
        elif kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride):
            if event.key() in RETURN_KEYS:
                if monotonic() < self._until:
                    self._until = monotonic() + self._seconds
                    event.accept()
                    return True
            elif kind == QEvent.Type.KeyPress:
                self.end()  # typed in the new window: so is the Return after it
        return False

    def _look(self) -> None:
        if monotonic() >= self._until:
            self.end()

    def end(self) -> None:
        if _ReturnsWait.current is self:
            _ReturnsWait.current = None
            self._timer.stop()
            QApplication.instance().removeEventFilter(self)
            self.deleteLater()


def returns_wait(seconds: float = 0.7) -> None:
    """Before a command that was chosen with Return: the second press of a
    double one is no answer to the window that opens ("delete", Return, Return
    pressed its Do It). Returns count again when that window has been there,
    and Return left alone, for ``seconds``, or when something else was typed.
    Every other key is the window's from the start. (The system's own boxes
    get theirs past Qt: there the question before anything is deleted has
    Cancel for its answer.)"""
    returns_count()
    _ReturnsWait.current = _ReturnsWait(seconds)
    install_application_event_filter(_ReturnsWait.current, QApplication.instance())


def returns_count() -> None:
    """Return counts at once (in a new search)."""
    if _ReturnsWait.current is not None:
        _ReturnsWait.current.end()


class _SearchField(QLineEdit):
    """What is typed for the list below it: the arrow keys move the choice there."""

    def __init__(self, results: QTreeWidget) -> None:
        super().__init__()
        self._results = results

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            QApplication.sendEvent(self._results, event)
        elif event.key() in RETURN_KEYS:
            event.ignore()  # the dialog's
        else:
            super().keyPressEvent(event)


class _Results(QTreeWidget):
    """The list of commands: in a narrow window the names keep their room, and
    the words they were found by are cut first, then their places."""

    def __init__(self) -> None:
        super().__init__()
        self.setColumnCount(5)  # the last one is room for the Mac's scroll bar
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setIndentation(0)
        self.setUniformRowHeights(True)
        self.setAllColumnsShowFocus(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(0)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

    def share_the_width(self) -> None:
        metrics, rows = self.fontMetrics(), [self.topLevelItem(row) for row in range(self.topLevelItemCount())]

        def widest(column: int) -> int:
            return max(
                (metrics.horizontalAdvance(row.text(column)) + 16 for row in rows if row.text(column) and not row.isFirstColumnSpanned()),
                default=0,
            )

        name, word, place, key = (widest(column) for column in range(4))
        room = self.viewport().width() - 12 - key
        place = max(0, min(place, room - min(name, room * 2 // 3)))
        word = min(word, room - place - min(name, room * 5 // 8))
        if word < 8 * metrics.averageCharWidth():
            word = 0  # no room for a word
        for column, width in enumerate((word, place, key, 12), 1):
            self.header().resizeSection(column, width)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.share_the_width()


class CommandPaletteDialog(QDialog):
    """Search Commands (⌘K): what the user wants to do, in their words, gives
    the commands for it (command_search). The last row looks the words up in
    the manual.

    The first command that fits is chosen, so that Return runs it, unless the
    words had to be read another way or it would change the data at once: then
    Return chooses it, and a second Return runs it. Return counts when it is
    let go, so a long one is one."""

    HINT = "Return runs the chosen command. Pin keeps it in Favorites."
    MANUAL = "manual:"  # chosen_command: the words to look up in the manual
    COMMAND, WORD, PLACE, KEY = range(4)  # the columns

    command_triggered = pyqtSignal(str)
    favorite_toggled = pyqtSignal(str, bool)

    def __init__(
        self,
        commands: list[UserCommand],
        favorites: set[str],
        recent: list[str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        returns_count()
        self.setWindowTitle("Search commands")
        self.resize(720, 480)
        self._list = list(commands)
        self._commands = {command.command_id: command for command in commands}
        self._entries = [
            command.search or command_search.Entry((command.label,), command.place or command.category) for command in commands
        ]
        # Judged now, before the palette takes the keyboard focus: Data
        # Browser commands depend on where the user was.
        self._enabled = {
            command.command_id: command.is_enabled() for command in commands
        }
        self.chosen_command: str | None = None
        self._favorites = set(favorites)
        self._recent = {command_id: index for index, command_id in enumerate(recent)}
        self._note = ""

        layout = QVBoxLayout(self)
        self.results = _Results()
        self._return_down = False
        self.search = _SearchField(self.results)
        self.search.setPlaceholderText("What do you want to do? flat field, align, crop, export figure…")
        self.hint = wrap_without_widening(plain_label(self.HINT))
        set_label_role(self.hint, "hint")
        button_row = QHBoxLayout()
        self.btn_pin = QPushButton("Pin")
        self.btn_run = QPushButton("Run")
        # Return runs, wherever the keys are (keyReleaseEvent; in the list it
        # pinned: Pin was the first button, and so the one Enter pressed).
        self.btn_pin.setAutoDefault(False)
        self.btn_run.setDefault(True)
        self.btn_run.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button_row.addWidget(self.btn_pin)
        button_row.addStretch()
        button_row.addWidget(self.btn_run)
        layout.addWidget(self.search)
        layout.addWidget(self.results, stretch=1)
        layout.addWidget(self.hint)
        layout.addLayout(button_row)

        self.search.textChanged.connect(lambda _text: self._refill())
        self.results.itemDoubleClicked.connect(lambda item, _column: None if item.isDisabled() else self._run())
        self.results.currentItemChanged.connect(self._update_buttons)
        self.btn_run.clicked.connect(self._run)
        self.btn_pin.clicked.connect(self._toggle_pin)
        self.search.returnPressed.connect(self._run)
        self._refill()
        self.search.setFocus()

    def keyPressEvent(self, event) -> None:
        if event.key() in RETURN_KEYS:
            event.accept()  # (else QDialog presses the default button)
            self._return_down = True
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() in RETURN_KEYS and not event.isAutoRepeat():
            event.accept()
            if self._return_down:  # (not that of a menu entry that opened this window)
                self._return_down = False
                self._run()
        else:
            super().keyReleaseEvent(event)

    def _in_order(self, found: command_search.Found) -> tuple:
        """What fits best first, a macro of the user's by its own name before
        all ("averaged", while athina's is "average"). Alike, those for the window in front, then
        favorites and recent ones, those with a key (they are used most), and
        else as in the menus. What changes the data at once comes last, unless
        its name was typed."""
        command = self._list[found.index]
        used = command.command_id not in self._favorites, self._recent.get(command.command_id, len(self._recent))
        if not self.search.text().strip():
            return *used, found.index
        return (
            not (found.named and command.command_id.startswith("macro:")), command.at_once and found.rank > 1, found.rank > 0, found.group, not command.near, found.rank, found.more, *used, not command.key, found.index
        )

    def _refill(self, choose: str | None = None) -> None:
        """The commands for what is typed; ``choose``: the one chosen before
        (Pin), else see the class."""
        query = self.search.text().strip()
        answer = command_search.find(query, self._entries)
        self.results.clear()
        color = self.results.palette().color(QPalette.ColorGroup.Active, QPalette.ColorRole.Text)
        color.setAlphaF(color.alphaF() * 0.6)
        metrics = self.results.fontMetrics()
        height = QSize(0, metrics.height() + 8)
        items, fitted = [], sorted(answer.fitting, key=self._in_order)
        for one in fitted:
            command = self._list[one.index]
            star = "★ " if command.command_id in self._favorites else ""
            word = metrics.elidedText(one.word, Qt.TextElideMode.ElideRight, metrics.averageCharWidth() * 28)
            item = QTreeWidgetItem([f"{star}{command.label}", word, command.place, command.key])
            item.setData(self.COMMAND, Qt.ItemDataRole.UserRole, command.command_id)
            item.setToolTip(self.COMMAND, command.label)
            if not self._enabled[command.command_id]:
                item.setDisabled(True)
                item.setToolTip(self.COMMAND, self._waits_for(one))
            items.append(item)
        fitting = list(items)
        if query:
            item = QTreeWidgetItem([f"Search the manual for “{answer.words}”", "", "Help", ""])
            item.setData(self.COMMAND, Qt.ItemDataRole.UserRole, f"{self.MANUAL}{answer.words}")
            item.setToolTip(self.COMMAND, "Opens athina's online manual")
            items.append(item)
        for item in items:
            item.setSizeHint(self.COMMAND, height)
            for column in (self.WORD, self.PLACE, self.KEY):
                item.setTextAlignment(column, int(Qt.AlignmentFlag.AlignVCenter | (
                    Qt.AlignmentFlag.AlignLeft if column == self.WORD else Qt.AlignmentFlag.AlignRight
                )))
                if not item.isDisabled():
                    item.setForeground(column, color)
        self.results.addTopLevelItems(items)
        for item in items:  # sentences: over the whole width
            item.setFirstColumnSpanned(self._id(item).startswith(("tip:", self.MANUAL)))
        self.results.share_the_width()
        self._first = next((item for item in fitting if not item.isDisabled()), None)
        self._note = answer.note
        chosen = next((item for item in fitting if choose is not None and self._id(item) == choose), None)
        if chosen is None and self._first is None:
            if fitting:
                self._note = self._waits_for(fitted[0])
            else:
                chosen = next(iter(items), None)  # only the manual
        elif chosen is None and answer.sure:
            best, first = fitted[0], next(one for one in fitted if self._enabled[self._list[one.index].command_id])
            alone = sum(self._enabled[self._list[one.index].command_id] for one in fitted) == 1
            if first.group > best.group:  # what is meant is greyed out
                self._note = self._waits_for(best)
            elif (
                not self._list[first.index].at_once
                and (first.named or not self._list[first.index].by_name)
                and first.rank <= (6 if alone else answer.trusted)
            ):
                chosen = self._first
        self.results.setCurrentItem(chosen)
        self.results.scrollToItem(chosen) if chosen is not None else self.results.scrollToTop()
        self._update_buttons()

    def _waits_for(self, found: command_search.Found) -> str:
        """Why a command is greyed out."""
        command = self._list[found.index]
        if command.needs:
            return f"{command.label} needs {command.needs}."
        return f"{command.label} does not apply now."

    def _id(self, item: QTreeWidgetItem) -> str:
        return str(item.data(self.COMMAND, Qt.ItemDataRole.UserRole))

    def _selected_id(self) -> str | None:
        item = self.results.currentItem()
        return None if item is None or item.isDisabled() else self._id(item)

    def _update_buttons(self, *_args) -> None:
        command_id = self._selected_id()
        self.btn_run.setEnabled(command_id is not None or self._first is not None)
        self.btn_pin.setEnabled(command_id in self._commands)
        self.btn_pin.setText(
            "Unpin" if command_id in self._favorites else "Pin"
        )
        command = self._commands.get(command_id) if command_id is not None else None
        if command is not None and command.at_once:
            note = f"{command.label} changes the data at once. Return runs it."
        elif command_id is not None and command_id.startswith(("tip:", self.MANUAL)):
            note = "Return opens this in the online manual."
        elif command is not None or self._first is None:
            note = self._note or self.HINT
        else:
            at_once = self._commands[self._id(self._first)].at_once and not self._note
            note = f"{self._note or (self._first.text(self.COMMAND) + ' changes the data at once.' if at_once else '')} Return chooses the first that applies."
        self.hint.setText(note.strip())

    def _run(self) -> None:
        if self.chosen_command is not None:
            return
        command_id = self._selected_id()
        if command_id is None:
            if self._first is not None:  # and now a second Return runs it
                self.results.setCurrentItem(self._first)
            return
        # The window runs it after the palette closes (see chosen_command).
        self.chosen_command = command_id
        self.command_triggered.emit(command_id)
        self.accept()

    def _toggle_pin(self) -> None:
        command_id = self._selected_id()
        if command_id not in self._commands:
            return
        pinned = command_id not in self._favorites
        if pinned:
            self._favorites.add(command_id)
        else:
            self._favorites.discard(command_id)
        self.favorite_toggled.emit(command_id, pinned)
        self._refill(choose=command_id)  # (Return ran another one)


class ShortcutEditorDialog(QDialog):
    """Edit command keyboard shortcuts backed by persistent settings."""

    def __init__(
        self,
        commands: list[UserCommand],
        shortcuts: dict[str, str],
        defaults: dict[str, str],
        parent=None,
        *,
        reserved: dict[str, str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        # Keys the menus hold (⌘S: Save Experiment…): no command may take one.
        self._reserved = {
            QKeySequence(str(key)).toString(QKeySequence.SequenceFormat.PortableText): text
            for key, text in (reserved or {}).items()
        }
        self.resize(760, 520)
        self._commands = sorted(
            commands,
            key=lambda command: (
                command.category.casefold(),
                command.label.casefold(),
            ),
        )
        self._defaults = dict(defaults)
        self._editors: dict[str, QKeySequenceEdit] = {}

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Click a shortcut cell, press the new key, then Save."
        )
        set_label_role(hint, "hint")
        self.table = QTableWidget(len(self._commands), 4)
        self.table.setHorizontalHeaderLabels(
            ["Command", "Category", "Shortcut", "Default"]
        )
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        for row, command in enumerate(self._commands):
            self.table.setItem(row, 0, QTableWidgetItem(command.label))
            self.table.setItem(row, 1, QTableWidgetItem(command.category))
            editor = QKeySequenceEdit()
            editor.setMaximumSequenceLength(1)  # keys of two strokes never ran
            editor.setKeySequence(
                QKeySequence(str(shortcuts.get(command.command_id, "")))
            )
            self._editors[command.command_id] = editor
            self.table.setCellWidget(row, 2, editor)
            self.table.setItem(
                row,
                3,
                QTableWidgetItem(str(defaults.get(command.command_id, ""))),
            )
            for column in (0, 1, 3):
                self.table.item(row, column).setFlags(
                    self.table.item(row, column).flags()
                    & ~Qt.ItemFlag.ItemIsEditable
                )

        button_row = QHBoxLayout()
        self.btn_clear = QPushButton("Clear selected")
        self.btn_defaults = QPushButton("Restore defaults")
        button_row.addWidget(self.btn_clear)
        button_row.addWidget(self.btn_defaults)
        button_row.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        button_row.addWidget(buttons)

        layout.addWidget(hint)
        layout.addWidget(self.table, stretch=1)
        layout.addLayout(button_row)

        self.btn_clear.clicked.connect(self._clear_selected)
        self.btn_defaults.clicked.connect(self._restore_defaults)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)

    def shortcuts(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for command_id, editor in self._editors.items():
            text = editor.keySequence().toString(
                QKeySequence.SequenceFormat.PortableText
            )
            result[command_id] = str(text)
        return result

    def _clear_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        for row in rows:
            command = self._commands[row]
            self._editors[command.command_id].setKeySequence(QKeySequence())

    def _restore_defaults(self) -> None:
        for command in self._commands:
            self._editors[command.command_id].setKeySequence(
                QKeySequence(str(self._defaults.get(command.command_id, "")))
            )

    def _accept_if_valid(self) -> None:
        seen: dict[str, UserCommand] = {}
        for command in self._commands:
            text = self._editors[command.command_id].keySequence().toString(
                QKeySequence.SequenceFormat.PortableText
            )
            if not text:
                continue
            if text in self._reserved:
                QMessageBox.warning(
                    self,
                    "Shortcut taken",
                    f"{QKeySequence(text).toString(QKeySequence.SequenceFormat.NativeText)} is kept for "
                    f"{self._reserved[text]}; choose another key for "
                    f"{command.label}.",
                )
                return
            previous = seen.get(text)
            if previous is not None and not self._may_share(previous, command, text):
                QMessageBox.warning(
                    self,
                    "Shortcut conflict",
                    f"{text} is assigned to both {previous.label} and "
                    f"{command.label}.",
                )
                return
            seen.setdefault(text, command)
        self.accept()

    def _may_share(self, first: UserCommand, second: UserCommand, text: str) -> bool:
        """Whether two commands may keep one key: athina gives a few keys to
        two commands that work in different places (⌘I: the metadata in the
        Data Browser, cursor A in an image or graph window)."""
        return (
            self._defaults.get(first.command_id) == text
            and self._defaults.get(second.command_id) == text
        )


class TaskCenterWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Background tasks")
        self.resize(480, 280)
        self._rows: dict[str, tuple[QLabel, QProgressBar]] = {}
        self._running: set[str] = set()
        panel = QWidget()
        self.layout = QVBoxLayout(panel)
        self.empty_label = QLabel("No background tasks have run yet.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout.addWidget(self.empty_label)
        self.layout.addStretch()
        # Scrolled: after twenty tasks the window was taller than the screen,
        # with the running one below its edge.
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(panel)
        self.setCentralWidget(self.scroll)

    def update_task(
        self,
        task_id: str,
        label: str,
        done: int,
        total: int,
        *,
        state: str = "running",
    ) -> None:
        begins = task_id not in self._rows or (state == "running" and task_id not in self._running)
        if task_id not in self._rows:
            self.empty_label.hide()
            progress = QProgressBar()
            progress.setRange(0, 100)
            self._rows[task_id] = (plain_label(), progress)
        title, progress = self._rows[task_id]
        if begins:  # on top, also what has a row and starts again (drift correction)
            for place, widget in enumerate((title, progress)):
                self.layout.removeWidget(widget)
                self.layout.insertWidget(place, widget)
                widget.show()  # counted in the width below at once
        (self._running.add if state == "running" else self._running.discard)(task_id)
        percent = int(round(100 * done / total)) if total else 0
        progress.setValue(max(0, min(100, percent)))
        progress.setFormat(
            {
                "finished": "Finished",
                "failed": "Failed",
                "cancelled": "Cancelled",
            }.get(state, f"{done}/{total} (%p%)")
        )
        title.setText(f"{label} · {state}")
        # As wide as its longest line needs, beside the scroll bar.
        self.scroll.setMinimumWidth(
            self.scroll.widget().minimumSizeHint().width()
            + self.scroll.verticalScrollBar().sizeHint().width()
        )


class ToastLabel(QLabel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setStyleSheet(
            "QLabel { background: #263238; color: white; padding: 5px 10px; "
            "border-radius: 4px; }"
        )
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, message: str, timeout_ms: int = 3500) -> None:
        self.setText(str(message))
        self.adjustSize()
        self.show()
        self.raise_()
        self._timer.start(max(500, int(timeout_ms)))


def say_in_window(window: QWidget, message: str, timeout_ms: int = 4000) -> None:
    """A short message over the lower edge of a window ("Copied …"), which
    takes no room there. (In the window's status bar, which its first message
    made, it took its height from the graph: an image with 1:1 and Tight on
    had empty bands beside it once it was copied.) A long one goes on in a
    second and third line; what is longer still is shortened in the middle,
    as a long path is."""
    name, message = "window_message", str(message)
    toast = window.findChild(ToastLabel, name, Qt.FindChildOption.FindDirectChildrenOnly)
    if toast is None:
        toast = ToastLabel(window)
        toast.setObjectName(name)
        toast.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
    toast.setAccessibleDescription(message)  # all of it
    toast.ensurePolished()
    metrics = toast.fontMetrics()
    room = max(80, window.width() - 24) - 24  # without its own edges
    lines = [""]
    for word in message.split(" "):
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and metrics.horizontalAdvance(longer) > room:
            lines.append(word)
        else:
            lines[-1] = longer
    if len(lines) > 3 or any(metrics.horizontalAdvance(line) > room for line in lines):
        lines = [metrics.elidedText(message, Qt.TextElideMode.ElideMiddle, room)]
    toast.show_message("\n".join(lines), timeout_ms)
    toast.move((window.width() - toast.width()) // 2, window.height() - toast.height() - 10)
