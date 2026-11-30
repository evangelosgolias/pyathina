"""Python garbage collection only at safe moments, in the GUI thread.

Python's cyclic garbage collector starts whenever a generation fills up: in
whatever thread is allocating (a drift-correction worker, say), and inside
whatever Python code is running, including the methods that Qt's graphics
framework calls from C++ in the middle of its own work, such as an item's
``boundingRect``, ``paint`` or ``itemChange`` while a scene walks its items.
A collection there frees Qt objects kept alive only by reference cycles
(plot items and windows that are already closed), and Qt then touches freed
memory: ``QGraphicsScene::itemsBoundingRect`` crashed this way in the test
suite. In one test run, 51 of 784 collections started inside such methods
and 16 in worker threads.

:func:`install` turns automatic collection off and collects on a timer in
the GUI thread instead, with the same thresholds, as pyqtgraph's
``GarbageCollector`` does. The timer fires from the event loop, outside any
Qt operation.
"""

from __future__ import annotations

import gc

from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QObject, QTimer

INTERVAL_MS = 1000

_collector: _GuiThreadCollector | None = None


class _GuiThreadCollector(QObject):
    """Collects garbage on a timer, as the automatic collector would."""

    def __init__(self, app: QCoreApplication, interval_ms: int) -> None:
        super().__init__(app)
        self.thresholds = gc.get_threshold()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.collect)
        self.timer.start(int(interval_ms))
        gc.disable()

    def collect(self) -> int:
        """Collect the oldest generation over its threshold (and the
        younger ones); returns the number of objects freed."""
        counts = gc.get_count()
        if counts[0] <= self.thresholds[0]:
            return 0
        generation = 0
        if counts[1] > self.thresholds[1]:
            generation = 1
            if counts[2] > self.thresholds[2]:
                generation = 2
        return gc.collect(generation)


def install(interval_ms: int = INTERVAL_MS) -> bool:
    """Collect garbage only in the GUI thread, on a timer; once per
    application. Returns False when there is no application yet."""
    global _collector
    app = QCoreApplication.instance()
    if app is None:
        return False
    if _collector is None or sip.isdeleted(_collector):
        _collector = _GuiThreadCollector(app, interval_ms)
    return True


def installed() -> bool:
    return _collector is not None and not sip.isdeleted(_collector)
