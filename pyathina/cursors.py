"""Cursors that Qt 6.11 cannot show on macOS.

On macOS Qt draws three of its cursors from pictures of its own: the wait
cursor, the busy cursor and the four-way arrow (``SizeAllCursor``). The
pictures carry the colour profile of the monitor they were drawn on, and
when Qt turns a picture with a colour profile into a CoreGraphics image
(``qt_mac_cgImageFormatForImage`` in Qt 6.11) it hands CoreGraphics a colour
space it has already released. athina stopped with EXC_BREAKPOINT in
``CGColorSpaceGetType`` when it showed the wait cursor (Shift+F, FFT, in an
image window). Here those cursors are made from the same pictures without
the profile: Qt then uses sRGB, which CoreGraphics never frees, and the
cursors look the same.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColorSpace, QCursor, QGuiApplication, QImage, QPixmap

# Qt's pictures of these cursors on macOS and their hot spots, as in its
# QCocoaCursor::createCursorData.
_PICTURES = {
    Qt.CursorShape.WaitCursor: (":/qt-project.org/mac/cursors/images/spincursor.png", (0, 0)),
    Qt.CursorShape.BusyCursor: (":/qt-project.org/mac/cursors/images/waitcursor.png", (0, 0)),
    Qt.CursorShape.SizeAllCursor: (":/qt-project.org/mac/cursors/images/sizeallcursor.png", (8, 8)),
}

_made: dict[Qt.CursorShape, QCursor] = {}


def _platform() -> str:
    return QGuiApplication.platformName()


def _picture(path: str) -> QImage:
    """One of Qt's cursor pictures (null where the platform has none)."""
    return QImage(path)


def without_profile(image: QImage) -> QImage:
    """A copy of ``image`` without its colour space, pixels unchanged."""
    copy = QImage(image)
    copy.setColorSpace(QColorSpace())
    return copy


def cursor_from_picture(image: QImage, hot_spot: tuple[int, int]) -> QCursor:
    """A cursor of ``image`` (its colour profile left out) with ``hot_spot``."""
    x, y = hot_spot
    return QCursor(QPixmap.fromImage(without_profile(image)), int(x), int(y))


def safe_cursor(shape: Qt.CursorShape) -> QCursor:
    """The cursor of ``shape``, made so that Qt can show it: on macOS the
    wait, busy and four-way cursors from Qt's pictures without their
    colour profile, every other cursor (and on other systems every one) as
    Qt makes it."""
    picture = _PICTURES.get(shape)
    if picture is None or _platform() != "cocoa":
        return QCursor(shape)
    made = _made.get(shape)
    if made is None:
        path, hot_spot = picture
        image = _picture(path)
        made = QCursor(shape) if image.isNull() else cursor_from_picture(image, hot_spot)
        _made[shape] = made
    return made


def wait_cursor() -> QCursor:
    """The wait cursor (see :func:`safe_cursor`)."""
    return safe_cursor(Qt.CursorShape.WaitCursor)

