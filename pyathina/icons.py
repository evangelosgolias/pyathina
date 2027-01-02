"""Small bundled outline icon set that follows the active theme.

Icons are simple 24×24 stroke drawings kept in code, so they ship with the
package without extra data files or dependencies. ``set_icon`` records the
icon name on the widget, and ``refresh_icons`` repaints them in the current
theme colour after an appearance change.
"""

from __future__ import annotations

from PyQt6.QtCore import QByteArray, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication

from pyathina.theme import tokens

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
    "help": (
        '<circle cx="12" cy="12" r="9.5"/>'
        '<path d="M9.2 9.3a2.9 2.9 0 0 1 5.6 1c0 1.9-2.8 2.5-2.8 4.2"/>'
        '<path d="M12 17.6v.1"/>'
    ),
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
    "userdata": (  # a notebook with rings: what the user has written
        '<path d="M6.5 3H17a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6.5z"/>'
        '<path d="M4 7h4.5M4 12h4.5M4 17h4.5"/><path d="M12 8h4M12 11.5h4"/>'
    ),
    "figure": (  # a page with panels
        '<path d="M5 3h14v18H5z"/><path d="M8 6.5h3.2v4.5H8zM13 6.5h3v4.5h-3zM8 14h8v3.5H8z"/>'
    ),
    "page": '<path d="M6 3h8l4 4v14H6z"/><path d="M9 11h6M9 14.5h6M9 18h4"/>',
    "folder": (
        '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2'
        'H5a2 2 0 0 1-2-2z"/>'
    ),
    # Toolbars of the profile and analysis windows.
    "save": (
        '<path d="M5 4h11l3 3v12a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1z"/>'
        '<path d="M8 4v5h7V4"/>'
        '<path d="M8 20v-6h8v6"/>'
    ),
    "presets": (
        '<path d="M4 7h10M18 7h2M4 12h2M10 12h10M4 17h10M18 17h2"/>'
        '<circle cx="16" cy="7" r="2"/>'
        '<circle cx="8" cy="12" r="2"/>'
        '<circle cx="16" cy="17" r="2"/>'
    ),
    "reverse": (
        '<path d="M4 8h15M15 4l4 4-4 4"/>'
        '<path d="M20 16H5M9 12l-4 4 4 4"/>'
    ),
    "measure": (
        '<path d="M3.5 15.5L15.5 3.5l5 5L8.5 20.5z"/>'
        '<path d="M7 12l2 2M10 9l2 2M13 6l2 2"/>'
    ),
    "scale": (
        '<path d="M3 7v10M21 7v10M3 12h18"/>'
        '<path d="M7 9l-3 3 3 3M17 9l3 3-3 3"/>'
    ),
    "calibrate": (
        '<circle cx="12" cy="12" r="7"/>'
        '<path d="M12 2v5M12 17v5M2 12h5M17 12h5"/>'
    ),
    "spacing": '<path d="M4 5v14M9.5 5v14M15 5v14M20.5 5v14"/>',
    "mark": '<path d="M12 5l8 14H4z"/>',
    "reciprocal": (
        '<path d="M6 19L18 5"/>'
        '<path d="M5 6l2-1.5V10"/>'
        '<path d="M14 14l5 6M19 14l-5 6"/>'
    ),
    "clear": (
        '<path d="M4 7h16M9 7V4h6v3M6.5 7l1 13h9l1-13"/>'
        '<path d="M10 11v6M14 11v6"/>'
    ),
    "style": (
        '<path d="M12 3a9 9 0 1 0 0 18c1.1 0 1.8-.8 1.8-1.7 '
        '0-1.3-1-1.4-1-2.5 0-1 .8-1.8 1.8-1.8H17a4 4 0 0 0 '
        '4-4c0-4.4-4-8-9-8z"/>'
        '<circle cx="7.5" cy="11.5" r="1"/>'
        '<circle cx="10.5" cy="7.5" r="1"/>'
        '<circle cx="15.5" cy="8" r="1"/>'
    ),
    "curves": (
        '<path d="M3 13l5-6 4 3 4-6 5 4"/>'
        '<path d="M3 20l5-3 4 1 4-4 5 2"/>'
    ),
    "error-bars": (
        '<path d="M7 5v12M4.5 5h5M4.5 17h5M17 8v12M14.5 8h5M14.5 20h5"/>'
        '<circle cx="7" cy="11" r="1.7"/><circle cx="17" cy="14" r="1.7"/>'
    ),
    "error-band": (
        '<path d="M3 13c4-6 6-6 9-2s5 4 9-2"/>'
        '<path d="M3 8c4-6 6-6 9-2s5 4 9-2M3 18c4-6 6-6 9-2s5 4 9-2" stroke-dasharray="2 2.5"/>'
    ),
    "compare": (
        '<path d="M3 8c3 0 4 8 9 8s6-8 9-8"/>'
        '<path d="M3 16c3 0 4-8 9-8s6 8 9 8" stroke-dasharray="2.5 2.5"/>'
    ),
    "source": (
        '<path d="M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12 18 18.5 12 18.5 '
        '2.5 12 2.5 12z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "grid": (
        '<rect x="3.5" y="3.5" width="7" height="7" rx="1"/>'
        '<rect x="13.5" y="3.5" width="7" height="7" rx="1"/>'
        '<rect x="3.5" y="13.5" width="7" height="7" rx="1"/>'
        '<rect x="13.5" y="13.5" width="7" height="7" rx="1"/>'
    ),
    "restore": (
        '<path d="M4.5 12a7.5 7.5 0 1 0 2.4-5.5"/>'
        '<path d="M4.5 3.5V8H9"/>'
    ),
    "stats": '<path d="M18 7V4H6l7 8-7 8h12v-3"/>',
    "sum": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 8v8M8 12h8"/>'
    ),
    "warp": (
        '<path d="M4 4c5 3 11 3 16 0M4 12c5 3 11 3 16 0M4 20c5 3 11 3 16 '
        '0"/>'
        '<path d="M4 4v16M12 6v16M20 4v16"/>'
    ),
    "pin": (
        '<path d="M12 21s-6-5.6-6-10.5a6 6 0 0 1 12 0C18 15.4 12 21 12 '
        '21z"/>'
        '<circle cx="12" cy="10.5" r="2"/>'
    ),
    "export": (
        '<path d="M12 4v11M7.5 10.5L12 15l4.5-4.5"/>'
        '<path d="M5 16v4h14v-4"/>'
    ),
    "run": '<path d="M7 4.5l12 7.5-12 7.5z"/>',
    "cancel": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M9 9l6 6M15 9l-6 6"/>'
    ),
    "undo": (
        '<path d="M9 8H4.5V3.5"/>'
        '<path d="M5 8a8 8 0 1 1-1 7"/>'
    ),
    "check": '<path d="M5 12.5l4.5 4.5L19 7"/>',
    "redo": (
        '<path d="M15 8h4.5V3.5"/>'
        '<path d="M19 8a8 8 0 1 0 1 7"/>'
    ),
    # Drawing tools.
    "pointer": '<path d="M6 3.5l12 9-5.6 1.1 3.3 6.4-2.5 1.2-3.2-6.5L6 18.6z"/>',
    "text": '<path d="M5 6.5V4h14v2.5"/><path d="M12 4v16"/><path d="M9 20h6"/>',
    "line": '<path d="M5 19L19 5"/>',
    "path": '<path d="M3.5 18L9 6.5l6 9.5 5.5-10.5"/>',
    "arrow": '<path d="M5 19L19 5"/><path d="M10.5 5H19v8.5"/>',
    "rectangle": '<rect x="3.5" y="6" width="17" height="12" rx="1"/>',
    "ellipse": '<ellipse cx="12" cy="12" rx="9" ry="6.5"/>',
    "polygon": '<path d="M12 3.5l8.5 6.3-3.3 10H6.8l-3.3-10z"/>',
    "front": (
        '<path d="M15 8.5V3H3v12h5.5"/>'
        '<rect x="9" y="9" width="12" height="12" rx="1"/>'
        '<path d="M12 13h6M12 17h6"/>'
    ),
    "back": (
        '<path d="M15 9h6v12H9v-6"/>'
        '<rect x="3" y="3" width="12" height="12" rx="1"/>'
        '<path d="M17.5 13v5M13 18h4.5"/>'
    ),
    "trash": (
        '<path d="M4 7h16"/><path d="M9.5 7V4h5v3"/>'
        '<path d="M6.5 7l1 13h9l1-13"/><path d="M10 11v5.5M14 11v5.5"/>'
    ),
    "scalebar": (
        '<path d="M3.5 15.5h17"/><path d="M3.5 12v7M20.5 12v7"/>'
        '<path d="M8.5 8h7"/>'
    ),
    "wheel": (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<path d="M12 3.5v17M3.5 12h17M6 6l12 12M18 6L6 18"/>'
    ),
    "atom": (
        '<circle cx="12" cy="12" r="1.8"/>'
        '<ellipse cx="12" cy="12" rx="9.5" ry="3.8"/>'
        '<ellipse cx="12" cy="12" rx="9.5" ry="3.8" transform="rotate(60 '
        '12 12)"/>'
        '<ellipse cx="12" cy="12" rx="9.5" ry="3.8" transform="rotate(120 '
        '12 12)"/>'
    ),
    "dispersion": (
        '<path d="M4 19C7 10 13 5 20 4"/>'
        '<circle cx="10" cy="10.5" r="2.5"/>'
        '<path d="M4 21h17M3 3v18"/>'
    ),
    # Two curves that go on in one another (Stitch Layers).
    "stitch": (
        '<path d="M3 19C5 19 6 9 8.5 9S12 14 15 14"/>'
        '<path d="M10 11.5C12 11.5 13 14 15 14S18 6 21 6"/>'
        '<path d="M10 4v17M15 4v17" stroke-dasharray="2 2.5"/>'
    ),
    # A laser pointer, its beam and the dot it makes (Point trace).
    "laser": (
        '<rect x="2" y="15.3" width="11" height="4.4" rx="1.4" '
        'transform="rotate(-45 7.5 17.5)"/>'
        '<path d="M12.4 12.6l3.2-3.2" stroke-dasharray="1.2 2"/>'
        '<circle cx="18" cy="6" r="2.2"/>'
        '<path d="M18 1.5v1M22.5 6h-1M21.4 2.6l-.8.8"/>'
    ),
    # A peak through its data points (Process: fitting and 1D tools).
    "peak": (
        '<path d="M3 18.5C6 18.5 7.4 17 8.8 12.8S10.8 5 12 5s1.8 3.6 3.2 7.8'
        'S18 18.5 21 18.5"/>'
        '<circle cx="5.6" cy="15.2" r=".7"/><circle cx="9.6" cy="7.6" r=".7"/>'
        '<circle cx="15.6" cy="9.4" r=".7"/><circle cx="18.6" cy="15.6" r=".7"/>'
    ),
}

# Squares with a label, painted with text: (label, filled). The label of a
# filled square is cut out of it.
_LABELLED_SQUARES = {
    "square-1to1": ("1:1", False),
    "square-tight": ("t", True),
}

ICON_NAMES = (*_PATHS, *_LABELLED_SQUARES)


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


def icon(
    name: str,
    color: str | None = None,
    size: int = 16,
    *,
    on_color: str | None = None,
    disabled_color: str | None = None,
) -> QIcon:
    """Render a bundled icon in the given (or current text) colour, in
    ``on_color`` for a checked button and ``disabled_color`` when disabled."""
    normal, disabled = QIcon.Mode.Normal, QIcon.Mode.Disabled
    states = [(color or tokens().text, normal, QIcon.State.Off)]
    if on_color:
        states.append((on_color, normal, QIcon.State.On))
    if disabled_color:
        states.append((disabled_color, disabled, QIcon.State.Off))
        states.append((disabled_color, disabled, QIcon.State.On))
    result = QIcon()
    for colour, mode, state in states:
        # Built before painting: an unknown name must not leave a painter open.
        renderer = (
            None
            if name in _LABELLED_SQUARES
            else QSvgRenderer(QByteArray(icon_svg(name, colour).encode()))
        )
        for scale in (1, 2):
            pixmap = QPixmap(size * scale, size * scale)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.scale(scale, scale)
            try:
                if renderer is None:
                    _paint_labelled_square(painter, name, QColor(colour), size)
                else:
                    renderer.render(painter, QRectF(0, 0, size, size))
            finally:
                painter.end()
            pixmap.setDevicePixelRatio(scale)
            result.addPixmap(pixmap, mode, state)
    return result


def _paint_labelled_square(
    painter: QPainter, name: str, colour: QColor, size: int
) -> None:
    label, filled = _LABELLED_SQUARES[name]
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    square = QRectF(1.0, 1.0, size - 2.0, size - 2.0)
    if filled:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawRoundedRect(square, 3, 3)
        # The label shows the button behind it.
        painter.setCompositionMode(
            QPainter.CompositionMode.CompositionMode_DestinationOut
        )
        painter.setPen(QColor("black"))
    else:
        painter.setPen(QPen(colour, 1.3))
        painter.drawRoundedRect(square, 3, 3)
    font = QApplication.font()
    font.setPixelSize(max(1, round(size * (0.72 if len(label) == 1 else 0.45))))
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(
        square.adjusted(0, -0.5, 0, -0.5), Qt.AlignmentFlag.AlignCenter, label
    )


def set_icon(widget, name: str, *, size: int = 16, color: str = "text") -> None:
    """Give a button an icon that follows theme changes. ``color`` names the
    theme colour (``"accent_text"`` on a filled button)."""
    value = f"{name}:{int(size)}"
    if color != "text":
        value += f":{color}"
    widget.setProperty(ICON_PROPERTY, value)
    theme = tokens()
    on_colour = theme.on_text if color != "accent_text" else theme.accent_text
    widget.setIcon(
        icon(
            name,
            getattr(theme, color),
            size=size,
            on_color=on_colour,
            disabled_color=theme.disabled_text,
        )
    )
    widget.setIconSize(QSize(size, size))


def refresh_icons(app=None) -> None:
    app = app or QApplication.instance()
    if app is None:
        return
    for widget in app.allWidgets():
        try:
            value = widget.property(ICON_PROPERTY)
        except RuntimeError:
            continue
        if value:
            parts = str(value).split(":")
            size = int(parts[1]) if len(parts) > 1 and parts[1] else 16
            color = parts[2] if len(parts) > 2 else "text"
            set_icon(widget, parts[0], size=size, color=color)
