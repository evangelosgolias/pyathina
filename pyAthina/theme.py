"""Shared look and feel: colour tokens and semantic widget roles.

Colour carries one meaning everywhere in pyAthina:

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
"""

from __future__ import annotations

from dataclasses import dataclass

import pyqtgraph as pg


ROLE_PROPERTY = "pyathina_role"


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


LIGHT = ThemeTokens()
_current = LIGHT


def tokens() -> ThemeTokens:
    """Return the active colour tokens."""
    return _current


def configure_plot_theme() -> None:
    pg.setConfigOptions(
        background="w",
        foreground="k",
        imageAxisOrder="row-major",
    )


# ---------------------------------------------------------------- buttons

BUTTON_ROLES = ("primary", "neutral", "toggle", "on", "danger")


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


def _button_style(
    role: str,
    radius: int,
    padding: str,
    bold: bool | None,
) -> str:
    if role not in BUTTON_ROLES:
        raise ValueError(f"Unknown button role: {role!r}")
    t = tokens()
    strong = role in {"primary", "on", "danger"} if bold is None else bold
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
        button.setStyleSheet("")
        return
    style.setdefault(
        "selector",
        "QToolButton" if isinstance(button, QToolButton) else "QPushButton",
    )
    button.setStyleSheet(button_style(role, **style))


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


def drop_target_style(state: str) -> str:
    """Viewport border for drag-and-drop feedback: accept, copy or reject."""
    t = tokens()
    color = {"accept": t.accent, "copy": t.success, "reject": t.danger}[state]
    return f"border: 2px solid {color};"
