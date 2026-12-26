"""Waiting in tests until the windows have come to rest, not for a fixed time:
on a slow or busy computer 20 ms are over before a window is laid out."""

import time

import numpy as np
from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

_WORK = {
    QEvent.Type.Paint, QEvent.Type.UpdateRequest, QEvent.Type.LayoutRequest, QEvent.Type.Resize, QEvent.Type.Show,
    QEvent.Type.GraphicsSceneResize,
}


class _Busy(QObject):
    """Notes when something was last painted or laid out."""

    def __init__(self) -> None:
        super().__init__()
        self.last = time.monotonic()

    def eventFilter(self, _watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() in _WORK:
            self.last = time.monotonic()
        return False


def settle(quiet_ms: int = 20, timeout: float = 5.0) -> None:
    """Go on with the program for at least ``quiet_ms``, and until nothing was
    painted or laid out for so long (at most ``timeout`` seconds)."""
    app, busy = QApplication.instance(), _Busy()
    app.installEventFilter(busy)
    try:
        end = time.monotonic() + timeout
        while True:
            QTest.qWait(max(1, quiet_ms // 4))
            now = time.monotonic()
            if now - busy.last >= quiet_ms / 1000.0 or now > end:
                return
    finally:
        app.removeEventFilter(busy)


def _pixels(picture: QImage) -> np.ndarray:
    picture = picture.convertToFormat(QImage.Format.Format_RGB32)
    data = picture.constBits().asstring(picture.sizeInBytes())
    return np.frombuffer(data, np.uint8).reshape(picture.height(), picture.width(), 4)


def differs(widget, before: QImage, timeout: float = 5.0) -> str:
    """Where ``widget`` still looks other than ``before`` after ``timeout``
    seconds; empty as soon as it is the same to the pixel."""
    end = time.monotonic() + timeout
    while (now := widget.grab().toImage()) != before:
        if time.monotonic() > end:
            if now.size() != before.size():
                return f"{now.size()} for {before.size()}"
            rows, columns = np.nonzero((_pixels(now) != _pixels(before)).any(axis=2))
            return f"{rows.size} pixels, x {columns.min()} to {columns.max()}, y {rows.min()} to {rows.max()}"
        settle()
    return ""
