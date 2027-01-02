"""The axis at the right of a graph, for curves with other values than those at
the left, as in Igor: both have one x axis and each its own y. It is there while
a curve is on it, and so is the axis at the left.

The curves of the right axis stay in the plot, which gives them its Show as, and
are drawn in a view of their own under that of the others.
"""

from __future__ import annotations

from collections.abc import Sequence

import pyqtgraph as pg
from PyQt6.QtCore import QObject

from pyathina.plot_options import boxes


class _SideView(pg.ViewBox):
    """The view of the right axis. The mouse in the plot is that of the graph's
    own view under it, which takes this one along; the mouse on the axis moves
    this one alone."""

    def __init__(self, main: pg.ViewBox, marquee) -> None:
        super().__init__(enableMenu=False)
        self._main, self._marquee = main, marquee

    def mouseDragEvent(self, event, axis=None) -> None:  # noqa: N802 (pyqtgraph API)
        if axis is None:
            event.ignore()
            return
        if event.isStart():
            self._marquee.push_history()
        super().mouseDragEvent(event, axis)

    def wheelEvent(self, event, axis=None) -> None:  # noqa: N802 (pyqtgraph API)
        if axis is None:
            event.ignore()
            return
        self._marquee.wheel_begins()
        super().wheelEvent(event, axis)

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        self._main.mouseClickEvent(event)

    def autoRange(self, padding=None, items=None, item=None) -> None:  # noqa: ARG002, N802 (pyqtgraph API)
        """In y: x is that of the other view."""
        if (ends := self.childrenBounds()[1]) is not None:
            self.setYRange(*ends, padding=padding)

    def itemBoundsChanged(self, item) -> None:  # noqa: N802 (pyqtgraph API)
        super().itemBoundsChanged(item)
        self._main.itemBoundsChanged(item)  # (x is of both)


class RightAxis(QObject):
    """Of ``plot``, whose views ``marquee`` zooms and brings back."""

    def __init__(self, plot: pg.PlotItem, marquee) -> None:
        super().__init__(plot)
        self.plot, self.axis = plot, plot.getAxis("right")
        self.own_log: bool | None = None  # None: as the left one
        self._log_drawn = False
        self.left_is_empty = False
        self._left_was = (False, False)  # turned round, log: while it is not there
        main = plot.vb
        self.view = _SideView(main, marquee)
        self.view.setParentItem(main)
        self.view.enableAutoRange(x=False)
        self.axis.linkToView(self.view)
        bounds = main.childrenBounds

        def with_right(*args, items=None, **kwargs) -> list:
            """The x range of an autoscale is that of all curves."""
            found = bounds(*args, items=items, **kwargs)
            if items is None and self.view.isVisible() and (ends := self.view.childrenBounds()[0]) is not None:
                found[0] = ends if found[0] is None else [min(found[0][0], ends[0]), max(found[0][1], ends[1])]
            return found

        main.childrenBounds = with_right
        main.sigResized.connect(self._fit)
        main.sigXRangeChanged.connect(self._follow_x)
        main.sigStateChanged.connect(self._follow_x)  # (turned round)
        main.sigYRangeChanged.connect(self._led_by_left)  # (code that sets the range of the graph)
        self.view.sigYRangeChanged.connect(self._lead_y)
        self.view.sigStateChanged.connect(self._lead_state)  # (not y: x may have changed alone, before the y of the graph is read)
        for box in (plot.ctrl.logXCheck, plot.ctrl.logYCheck):
            box.toggled.connect(self._put_log)
        for box in boxes(plot).values():  # (Show as: all of it, as pyqtgraph does with its own view)
            box.toggled.connect(lambda _on: self.view.enableAutoRange(y=True))
        marquee.beside.append(self.view)
        self.view.hide()
        plot.hideAxis("right")
        self._fit()

    def curves(self) -> list:
        """Those on it, hidden ones too."""
        return [item for item in self.view.addedItems if item in self.plot.items]

    def place(self, left: Sequence, right: Sequence, right_above: bool = False) -> None:
        """The curves of the graph that are on the two axes now, each from the
        lowest to the uppermost. Those of one axis are drawn together, over or
        under those of the other."""
        self.view.setZValue(0.5 if right_above else -0.5)
        for view, other, curves in ((self.plot.vb, self.view, left), (self.view, self.plot.vb, right)):
            for curve, after in zip(reversed(curves), (None, *reversed(curves))):
                if curve not in view.addedItems:
                    other.removeItem(curve)
                    view.addItem(curve)
                if after is not None:
                    curve.stackBefore(after)
        follows = self.plot.vb.state["autoRange"]
        if right and not self.view.isVisible():
            self.view.state["autoRange"][1] = follows[1]
        elif left and self.left_is_empty:
            follows[1] = self.view.state["autoRange"][1]
        self.view.setVisible(bool(right))
        self.plot.showAxis("right", bool(right))
        self._keep_left(bool(right) and not left)
        self.axis.want_grid(self.left_is_empty)  # (or the lines of two axes cross)
        self._put_log()
        self._follow_x()
        self._lead_y()

    def take_out(self, curve) -> None:
        """Before it leaves the plot, which looks only in its own view."""
        if curve in self.view.addedItems:
            self.view.addedItems.remove(curve)

    def _keep_left(self, empty: bool) -> None:
        """The left axis goes with its last curve, and comes back as it was."""
        if empty == self.left_is_empty:
            return
        main, log = self.plot.vb, self.plot.ctrl.logYCheck
        if empty:
            self.own_log, self._left_was = self.log, (main.yInverted(), log.isChecked())
        self.left_is_empty = empty
        self.plot.showAxis("left", not empty)
        if not empty:
            turned, was_log = self._left_was
            main.invertY(turned)
            log.setChecked(was_log)

    @property
    def log(self) -> bool:
        return self.plot.ctrl.logYCheck.isChecked() if self.own_log is None else self.own_log

    def set_log(self, log: bool) -> None:
        self.own_log = log
        self._put_log()

    def _put_log(self, *_args) -> None:
        """(The plot gives the log of the left axis to all of its curves.)"""
        for curve in self.curves():
            curve.setLogMode(self.plot.ctrl.logXCheck.isChecked(), self.log)
        self.axis.setLogMode(False, self.log)
        if self.log != self._log_drawn:
            self._log_drawn = self.log
            self.view.enableAutoRange(y=True)  # (as pyqtgraph does for its own axes)
        if self.left_is_empty and self.plot.ctrl.logYCheck.isChecked() != self.log:
            self.plot.ctrl.logYCheck.setChecked(self.log)

    def _fit(self, *_args) -> None:
        self.view.setGeometry(self.plot.vb.rect())
        self._follow_x()

    def _follow_x(self, *_args) -> None:
        main = self.plot.vb
        if self.view.xInverted() != main.xInverted():
            self.view.invertX(main.xInverted())
        if self.view.viewRange()[0] != main.viewRange()[0]:
            self.view.setXRange(*main.viewRange()[0], padding=0.0)

    def _lead_state(self, *_args) -> None:
        if not self.left_is_empty:
            return
        main = self.plot.vb
        if main.yInverted() != self.view.yInverted():
            main.invertY(self.view.yInverted())
        if main.state["autoRange"][1] is not False:
            main.enableAutoRange(y=False)

    def _lead_y(self, *_args) -> None:
        """Without a curve at the left, what reads the y of the graph (a free
        cursor, Measure, a marquee) reads the axis that is there."""
        self._lead_state()
        main = self.plot.vb
        if self.left_is_empty and main.viewRange()[1] != self.view.viewRange()[1]:
            main.setRange(yRange=self.view.viewRange()[1], padding=0.0, disableAutoRange=False)

    def _led_by_left(self, *_args) -> None:
        if self.left_is_empty and (ends := self.plot.vb.viewRange()[1]) != self.view.viewRange()[1]:
            self.view.setRange(yRange=ends, padding=0.0, disableAutoRange=False)
