"""Small bundled outline icon set that follows the active theme.

Icons are simple 24×24 stroke drawings kept in code, so they ship with the
package without extra data files or dependencies. ``set_icon`` records the
icon name on the widget, and ``refresh_icons`` repaints them in the current
theme colour after an appearance change.
"""

from __future__ import annotations

from PyQt6.QtCore import QByteArray, QRectF, QSize, Qt
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

from pyAthina.theme import tokens

ICON_PROPERTY = "pyathina_icon"

_PATHS: dict[str, str] = {
    "chevron-left": '<path d="M15 18l-6-6 6-6"/>',
    "chevron-right": '<path d="M9 6l6 6-6 6"/>',
    "arrow-up": '<path d="M12 19V5"/><path d="M5 12l7-7 7 7"/>',
    "copy": (
        '<rect x="9" y="9" width="11" height="11" rx="2"/>'
        '<path d="M15 9V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h3"/>'
    ),
    "histogram": (
        '<path d="M4 20h16"/><path d="M7 17v-5"/><path d="M11 17V6"/>'
        '<path d="M15 17V9"/><path d="M19 17v-3"/>'
    ),
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
    "image": (
        '<rect x="3" y="5" width="18" height="14" rx="2"/>'
        '<circle cx="9" cy="10" r="1.6"/><path d="M21 16l-5-5-9 8"/>'
    ),
    "stack": (
        '<path d="M12 4l8 4-8 4-8-4z"/><path d="M4 12l8 4 8-4"/>'
        '<path d="M4 16l8 4 8-4"/>'
    ),
    "profile": '<path d="M3 17l5-6 4 3 5-8 4 5"/>',
    "layout": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<path d="M3 10h18M10 10v10"/>'
    ),
    "keyboard": (
        '<rect x="2.5" y="6" width="19" height="12" rx="2"/>'
        '<path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01"/>'
        '<path d="M6 14h.01M18 14h.01M9 14h6"/>'
    ),
    "console": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<path d="M7 9l3 3-3 3"/><path d="M12 15h5"/>'
    ),
    "folder": (
        '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2'
        'H5a2 2 0 0 1-2-2z"/>'
    ),
}

ICON_NAMES = tuple(_PATHS)


def icon_svg(name: str, color: str) -> str:
    try:
        body = _PATHS[name]
    except KeyError:
        raise ValueError(f"Unknown icon: {name!r}") from None
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )


def icon(name: str, color: str | None = None, size: int = 16) -> QIcon:
    """Render a bundled icon in the given (or current text) colour."""
    colour = color or tokens().text
    renderer = QSvgRenderer(QByteArray(icon_svg(name, colour).encode()))
    result = QIcon()
    for scale in (1, 2):
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
        painter.end()
        pixmap.setDevicePixelRatio(scale)
        result.addPixmap(pixmap)
    return result


def set_icon(widget, name: str, *, size: int = 16) -> None:
    """Give a button an icon that follows theme changes."""
    widget.setProperty(ICON_PROPERTY, f"{name}:{int(size)}")
    widget.setIcon(icon(name, size=size))
    widget.setIconSize(QSize(size, size))


def refresh_icons(app=None) -> None:
    from PyQt6.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None:
        return
    for widget in app.allWidgets():
        try:
            value = widget.property(ICON_PROPERTY)
        except RuntimeError:
            continue
        if value:
            name, _sep, size = str(value).partition(":")
            set_icon(widget, name, size=int(size or 16))
