"""Shared look and feel: colour tokens and semantic widget roles.

Colour carries one meaning everywhere in athina:

* ``primary``  - the main action of a section (accent fill).
* ``toggle``   - a checkable mode button: neutral when off, accent tint when on.
* ``on``       - a state that is set or available (accent tint).
* ``neutral``  - a styled ordinary button, used next to stateful buttons so
  sizes do not jump between native and styled looks.
* ``danger``   - only for actions that delete or overwrite data (red outline).

Labels use ``hint`` (secondary text), ``title``, ``heading``, ``success``,
``warning``, ``panel`` (boxed read-outs) and ``badge``.

Widgets keep the role in the ``pyathina_role`` property, so code and tests can
ask what a widget means instead of parsing colours.

Appearance follows the operating system by default, or can be forced to light
or dark (``apply_appearance``). Switching re-styles every widget that has a
role or themed style, and every pyqtgraph view, without restarting.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json

import pyqtgraph as pg

from pyathina.colormaps import read_matplotlib_maps_without_pyplot

# Every module that makes a colour bar imports this one: their colormap
# menus list matplotlib's colormaps without importing matplotlib.pyplot.
read_matplotlib_maps_without_pyplot()


ROLE_PROPERTY = "pyathina_role"
ROLE_STYLE_PROPERTY = "pyathina_role_style"
STYLE_PROPERTY = "pyathina_style"


@dataclass(frozen=True)
class ThemeTokens:
    text: str = "#1B1F24"
    muted: str = "#5A636E"
    border: str = "#D7DBE0"
    surface: str = "#FFFFFF"
    surface_alt: str = "#F3F4F6"
    accent: str = "#2563EB"
    accent_hover: str = "#1D4ED8"
    accent_pressed: str = "#1E40AF"
    accent_text: str = "#FFFFFF"
    on_bg: str = "#DCE7FA"
    on_border: str = "#9DB8EC"
    on_text: str = "#1E40AF"
    on_hover: str = "#CCDCF8"
    neutral_bg: str = "#FFFFFF"
    neutral_border: str = "#C9CED5"
    neutral_text: str = "#1B1F24"
    neutral_hover: str = "#F1F4F8"
    disabled_bg: str = "#F1F2F4"
    disabled_border: str = "#DDE0E4"
    disabled_text: str = "#9AA1AA"
    danger: str = "#B42318"
    danger_border: str = "#E8A29B"
    danger_hover: str = "#FDECEA"
    success: str = "#1F7A3A"
    warning: str = "#8A5A00"
    # "attention" buttons: something needs a look (e.g. hidden windows).
    attention_bg: str = "#FFF3D6"
    attention_border: str = "#E0A43A"
    attention_hover: str = "#FFE9B8"
    plot_bg: str = "#FFFFFF"
    plot_fg: str = "#000000"
    row_active: str = "#DCE7FA"
    # A row with a star (the scan list).
    row_marked: str = "#FFF1C4"
    star: str = "#D99A00"


LIGHT = ThemeTokens()
DARK = ThemeTokens(
    text="#E7E9EC",
    muted="#A1A9B3",
    border="#3A3F45",
    surface="#232629",
    surface_alt="#2A2D31",
    accent="#2563EB",
    accent_hover="#3B74F0",
    accent_pressed="#1D4ED8",
    accent_text="#FFFFFF",
    on_bg="#1E3A66",
    on_border="#2F5596",
    on_text="#C7DAFF",
    on_hover="#24467A",
    neutral_bg="#46494E",
    neutral_border="#5A5E64",
    neutral_text="#E7E9EC",
    neutral_hover="#51555A",
    disabled_bg="#38393C",
    disabled_border="#424448",
    disabled_text="#7A8088",
    danger="#FF9A90",
    danger_border="#A8473E",
    danger_hover="#4A2C2A",
    success="#6FCF8E",
    warning="#F0B85A",
    attention_bg="#4A3A17",
    attention_border="#A97C2C",
    attention_hover="#574520",
    plot_bg="#1B1D20",
    plot_fg="#C9CED5",
    row_active="#1E3A66",
    row_marked="#4D4119",
    star="#F2C14E",
)
APPEARANCES = ("system", "light", "dark")
_current = LIGHT
_appearance = "system"
_plots_white = False
_scheme_signal_connected = False


def tokens() -> ThemeTokens:
    """Return the active colour tokens."""
    return _current


def is_dark() -> bool:
    """Whether the dark widget colours are active."""
    return _current.text == DARK.text


def configure_plot_theme() -> None:
    """Set pyqtgraph defaults for plots created from now on."""
    pg.setConfigOptions(
        background=_current.plot_bg,
        foreground=_current.plot_fg,
        imageAxisOrder="row-major",
    )


def display_color(color: str) -> str:
    """Map the default black data colour to the plot foreground.

    Saved curve colours stay as stored; only the black default is drawn in
    the theme's text colour so it stays visible on dark plots.
    """
    if str(color).strip().casefold() in {"#000000", "#000", "black", "k"}:
        return _current.plot_fg
    return color


def _system_is_dark(app) -> bool:
    from PyQt6.QtCore import Qt

    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:
        return False


def _select_tokens(app) -> None:
    global _current
    dark = _appearance == "dark" or (
        _appearance == "system" and app is not None and _system_is_dark(app)
    )
    selected = DARK if dark else LIGHT
    if _plots_white:
        selected = replace(
            selected,
            plot_bg=LIGHT.plot_bg,
            plot_fg=LIGHT.plot_fg,
        )
    _current = selected
    configure_plot_theme()


def current_appearance() -> str:
    return _appearance


def apply_appearance(
    mode: str = "system",
    *,
    plots_white: bool = False,
    app=None,
) -> ThemeTokens:
    """Use the system, light or dark appearance and restyle open widgets."""
    global _appearance, _plots_white, _scheme_signal_connected
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication

    _appearance = mode if mode in APPEARANCES else "system"
    _plots_white = bool(plots_white)
    app = app or QApplication.instance()
    if app is not None:
        hints = app.styleHints()
        scheme = {
            "light": Qt.ColorScheme.Light,
            "dark": Qt.ColorScheme.Dark,
        }.get(_appearance, Qt.ColorScheme.Unknown)
        try:
            hints.setColorScheme(scheme)
        except AttributeError:  # Qt < 6.8 can only follow the system.
            pass
        if not _scheme_signal_connected:
            try:
                hints.colorSchemeChanged.connect(
                    lambda _scheme: _system_scheme_changed(app)
                )
                _scheme_signal_connected = True
            except AttributeError:
                pass
    _select_tokens(app)
    if app is not None:
        refresh_theme(app)
    return _current


def _system_scheme_changed(app) -> None:
    previous = _current
    _select_tokens(app)
    if _current != previous:
        refresh_theme(app)


def refresh_theme(app=None) -> None:
    """Re-apply themed styles to every open widget and plot."""
    from PyQt6.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None:
        return
    own_looks = []
    for widget in app.allWidgets():
        try:
            role = widget.property(ROLE_PROPERTY)
            style_name = widget.property(STYLE_PROPERTY)
        except RuntimeError:  # deleted C++ object
            continue
        if style_name:
            set_themed_style(widget, str(style_name))
        elif role:
            if role in LABEL_ROLES:
                set_label_role(widget, str(role))
            elif role in BUTTON_ROLES:
                raw = widget.property(ROLE_STYLE_PROPERTY)
                try:
                    style = json.loads(raw) if raw else {}
                except (TypeError, ValueError):
                    style = {}
                set_button_role(widget, str(role), **style)
        if isinstance(widget, pg.GraphicsView):
            apply_plot_theme(widget)
        refresh_look = getattr(widget, "refresh_look", None)
        if callable(refresh_look):
            own_looks.append(refresh_look)
    # A widget with colours of its own (curves, a hint) re-makes them, once
    # its plots have the theme's: an axis in the colour of its curve lost it.
    for refresh_look in own_looks:
        try:
            refresh_look()
        except RuntimeError:  # deleted C++ object
            continue
    from pyathina.icons import refresh_icons

    refresh_icons(app)


def apply_plot_theme(view) -> None:
    """Give a pyqtgraph view the theme's plot background and axis colours."""
    view.setBackground(_current.plot_bg)
    scene = view.scene() if hasattr(view, "scene") else None
    if scene is None:
        return
    pen = pg.mkPen(_current.plot_fg)
    for item in scene.items():
        if isinstance(item, pg.AxisItem):
            item.setPen(pen)
            item.setTextPen(pen)
            label = getattr(item, "label", None)
            if label is not None:
                label.setDefaultTextColor(pg.mkColor(_current.plot_fg))
        elif isinstance(item, pg.LabelItem) and item.text and item.opts.get("color") is None:
            item.setText(item.text)  # a legend's names: written in the text colour


# ---------------------------------------------------------------- buttons

BUTTON_ROLES = (
    "primary", "neutral", "toggle", "on", "danger", "attention",
    # Toolbar buttons with the icon above the label (pyathina.toolbar).
    "tool", "tool_on", "tool_primary",
)


def _button_box(radius: int, padding: str, bold: bool) -> str:
    weight = "font-weight: 600;" if bold else ""
    return f"border-radius: {radius}px; padding: {padding}; {weight}"


def button_style(
    role: str,
    *,
    radius: int = 6,
    padding: str = "2px 10px",
    bold: bool | None = None,
    selector: str = "QPushButton",
) -> str:
    """Return the Qt style sheet for a semantic button role."""
    return _button_style(role, radius, padding, bold).replace(
        "QPushButton", selector
    )


def _tool_button_style(role: str) -> str:
    t = tokens()
    box = "border-radius: 7px; padding: 3px 4px; font-size: 11px;"
    background, colour, border, hover = {
        "tool": ("transparent", t.neutral_text, "transparent", t.neutral_hover),
        "tool_on": (t.on_bg, t.on_text, t.on_border, t.on_hover),
        "tool_primary": (t.accent, t.accent_text, t.accent, t.accent_hover),
    }[role]
    sheet = (
        f"QPushButton {{ background-color: {background}; color: {colour};"
        f" border: 1px solid {border}; {box} }}"
        f"QPushButton:hover {{ background-color: {hover}; }}"
    )
    if role == "tool":
        sheet += (
            "QPushButton:checked {"
            f" background-color: {t.on_bg}; color: {t.on_text};"
            f" border: 1px solid {t.on_border}; }}"
        )
    primary = role == "tool_primary"
    disabled = t.disabled_bg if primary else "transparent"
    outline = t.disabled_border if primary else "transparent"
    return sheet + (
        f"QPushButton:disabled {{ background-color: {disabled};"
        f" color: {t.disabled_text}; border: 1px solid {outline}; }}"
        "QPushButton::menu-indicator { image: none; width: 0px; }"
    )


def _button_style(
    role: str,
    radius: int,
    padding: str,
    bold: bool | None,
) -> str:
    if role not in BUTTON_ROLES:
        raise ValueError(f"Unknown button role: {role!r}")
    if role.startswith("tool"):
        return _tool_button_style(role)
    t = tokens()
    strong = role in {"primary", "on", "danger", "attention"} if bold is None else bold
    box = _button_box(radius, padding, strong)
    disabled = (
        "QPushButton:disabled {"
        f" background-color: {t.disabled_bg}; color: {t.disabled_text};"
        f" border: 1px solid {t.disabled_border}; {box} }}"
    )
    if role == "primary":
        return (
            "QPushButton {"
            f" background-color: {t.accent}; color: {t.accent_text};"
            f" border: 1px solid {t.accent}; {box} }}"
            f"QPushButton:hover {{ background-color: {t.accent_hover}; }}"
            f"QPushButton:pressed {{ background-color: {t.accent_pressed}; }}"
            + disabled
        )
    if role == "on":
        return (
            "QPushButton {"
            f" background-color: {t.on_bg}; color: {t.on_text};"
            f" border: 1px solid {t.on_border}; {box} }}"
            f"QPushButton:hover {{ background-color: {t.on_hover}; }}"
            + disabled
        )
    if role == "attention":
        return (
            "QPushButton {"
            f" background-color: {t.attention_bg}; color: {t.warning};"
            f" border: 1px solid {t.attention_border}; {box} }}"
            f"QPushButton:hover {{ background-color: {t.attention_hover}; }}"
            + disabled
        )
    if role == "danger":
        return (
            "QPushButton {"
            f" background-color: {t.neutral_bg}; color: {t.danger};"
            f" border: 1px solid {t.danger_border}; {box} }}"
            f"QPushButton:hover {{ background-color: {t.danger_hover}; }}"
            + disabled
        )
    neutral = (
        "QPushButton {"
        f" background-color: {t.neutral_bg}; color: {t.neutral_text};"
        f" border: 1px solid {t.neutral_border}; {box} }}"
        f"QPushButton:hover {{ background-color: {t.neutral_hover}; }}"
    )
    if role == "toggle":
        checked_box = _button_box(radius, padding, True)
        neutral += (
            "QPushButton:checked {"
            f" background-color: {t.on_bg}; color: {t.on_text};"
            f" border: 1px solid {t.on_border}; {checked_box} }}"
            f"QPushButton:checked:hover {{ background-color: {t.on_hover}; }}"
        )
    return neutral + disabled


def set_button_role(button, role: str | None, **style) -> None:
    """Give a button a semantic role; ``None`` restores the native look."""
    from PyQt6.QtWidgets import QToolButton

    button.setProperty(ROLE_PROPERTY, role or "")
    if role is None:
        button.setProperty(ROLE_STYLE_PROPERTY, "")
        button.setStyleSheet("")
        return
    style.setdefault(
        "selector",
        "QToolButton" if isinstance(button, QToolButton) else "QPushButton",
    )
    button.setProperty(ROLE_STYLE_PROPERTY, json.dumps(style))
    sheet = button_style(role, **style)
    if style["selector"] == "QToolButton" and not role.startswith("tool"):
        sheet += (
            "QToolButton::menu-indicator {"
            " subcontrol-origin: padding;"
            " subcontrol-position: center right;"
            " width: 8px; height: 8px;"
            " right: 6px; }"
        )
    button.setStyleSheet(sheet)


def style_menu_button(button) -> None:
    """Neutral styling for a tool button that opens a menu."""
    from PyQt6.QtWidgets import QApplication

    # macOS gives tool buttons a smaller font than push buttons; match them.
    if QApplication.instance() is not None:
        button.setFont(QApplication.font("QPushButton"))
    set_button_role(button, "neutral", padding="2px 18px 2px 9px")


def tabular_digits(widget) -> None:
    """Use equal-width digits so changing numbers do not jitter."""
    from PyQt6.QtGui import QFont

    font = widget.font()
    try:
        font.setFeature(QFont.Tag("tnum"), 1)
    except (AttributeError, TypeError):  # Qt < 6.7
        return
    widget.setFont(font)


def set_button_state(button, on: bool, *, off_role: str | None = "neutral", **style) -> None:
    """Show whether something is set/available: accent tint when ``on``."""
    set_button_role(button, "on" if on else off_role, **style)


def widget_role(widget) -> str:
    """Return a widget's semantic role, or ``""`` when it has none."""
    return str(widget.property(ROLE_PROPERTY) or "")


# ----------------------------------------------------------------- labels

LABEL_ROLES = ("hint", "title", "heading", "success", "warning", "panel", "badge")


def label_style(role: str) -> str:
    """Return the Qt style sheet for a semantic label role."""
    t = tokens()
    styles = {
        "hint": f"color: {t.muted};",
        "title": "font-size: 16px; font-weight: 700;",
        "heading": "font-weight: 600;",
        "success": f"color: {t.success};",
        "warning": f"color: {t.warning};",
        "panel": (
            f"background: {t.surface_alt}; border: 1px solid {t.border};"
            " border-radius: 6px; padding: 8px;"
        ),
        "badge": (
            f"background: {t.on_bg}; color: {t.on_text}; font-weight: 600;"
            f" border: 1px solid {t.on_border}; padding: 2px 8px;"
            " border-radius: 9px;"
        ),
    }
    try:
        return styles[role]
    except KeyError:
        raise ValueError(f"Unknown label role: {role!r}") from None


def set_label_role(label, role: str) -> None:
    """Give a label (or checkbox) a semantic text role."""
    label.setProperty(ROLE_PROPERTY, role)
    label.setStyleSheet(label_style(role))


def disabled_spinbox_style() -> str:
    t = tokens()
    return (
        "QSpinBox:disabled, QDoubleSpinBox:disabled {"
        f" color: {t.disabled_text}; background-color: {t.disabled_bg};"
        " }"
    )


def group_box_style() -> str:
    t = tokens()
    return (
        "QGroupBox {"
        f" border: 1px solid {t.border};"
        " border-radius: 8px;"
        " margin-top: 7px;"
        " padding-top: 7px;"
        " font-weight: 600;"
        "}"
        "QGroupBox::title {"
        " subcontrol-origin: margin;"
        " left: 10px;"
        " padding: 0 4px;"
        "}"
    )


def small_hint_style() -> str:
    return f"font-size: 11px; color: {tokens().muted};"


def thumbnail_style() -> str:
    t = tokens()
    return (
        f"QLabel {{ background: {t.surface}; color: {t.muted};"
        f" border: 1px solid {t.border}; border-radius: 4px; }}"
    )


def tool_separator_style() -> str:
    """The thin line between toolbar groups (centred in its widget)."""
    return (
        "QFrame { border: none; border-left: 1px solid"
        f" {tokens().neutral_border}; margin-left: 4px; }}"
    )


def tool_caption_style() -> str:
    return "font-size: 11px;"


def rule_style() -> str:
    """A plain horizontal rule between groups of controls."""
    return f"color: {tokens().neutral_border};"


def set_bar_style() -> str:
    """The blue bar of a set of spectra (pyathina.set_bar)."""
    t = tokens()
    return (
        f"QFrame#setBar {{ background: {t.on_bg}; border: 1px solid {t.on_border}; "
        "border-radius: 6px; }"
    )


THEMED_STYLES = {
    "set_bar": set_bar_style,
    "tool_separator": tool_separator_style,
    "tool_caption": tool_caption_style,
    "thumbnail": thumbnail_style,
    "group_box": group_box_style,
    "disabled_spinbox": disabled_spinbox_style,
    "small_hint": small_hint_style,
    "rule": rule_style,
    # A value that athina chose, beside those the user set (the Axis dialog).
    "automatic": lambda: "color: #8a8f98;",
    "set": lambda: "",
}


def set_themed_style(widget, name: str) -> None:
    """Apply a named theme style sheet that follows appearance changes."""
    widget.setProperty(STYLE_PROPERTY, name)
    widget.setStyleSheet(THEMED_STYLES[name]())


def drop_target_style(state: str) -> str:
    """Viewport border for drag-and-drop feedback: accept, copy or reject."""
    t = tokens()
    color = {"accept": t.accent, "copy": t.success, "reject": t.danger}[state]
    return f"border: 2px solid {color};"
