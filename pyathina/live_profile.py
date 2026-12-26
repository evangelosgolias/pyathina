"""What the live profile windows share: the line, plane, Z and T profiles,
and the XPS profile (a line profile).

Closing such a window, or athina hiding it, emits its ``hidden`` signal; the
app then removes the line or area of the image it was made from. Minimized
(the yellow button, ⌘M) or hidden by the system, the window is still open,
so its line or area stays. Spaces hides a window without the signal: it sets
``_suppress_hidden_signal_once`` first.
"""

from __future__ import annotations

from pyathina.formatting import axis_unit
from pyathina.qt_signals import signals_blocked
from pyathina.window_titles import OwnTitle


def scale_basis(analysis_metadata, *labels: str) -> tuple[str, ...]:
    """What a scale set by hand in such a window holds for: the dataset the
    profile is of, and the units of its axes (from their ``labels``). It stays
    while the line or area moves, and is none for another basis."""
    source = (analysis_metadata or {}).get("source") or {}
    return (
        str(source.get("item_id", "")),
        str(source.get("name", "")),
        *(axis_unit(label) for label in labels),
    )


class LiveProfileHideMixin(OwnTitle):
    """``hideEvent`` of a live profile window. The window class defines its
    ``hidden = pyqtSignal()`` (PyQt registers signals only on QObject
    classes) and lists this mixin before its Qt base class."""

    # The Width the next profile shown here starts with, when the
    # preferences changed it while this one was open.
    width_when_closed: int | None = None

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().hideEvent(event)
        if event.spontaneous():
            # Minimized or hidden by the system: still open, so its line
            # or area stays on the image.
            return
        if getattr(self, "_suppress_hidden_signal_once", False):
            self._suppress_hidden_signal_once = False
            return
        # Closed: the next profile shown here is another one.
        self.set_own_title("")
        look = self.graph_look
        shown = look.legend_shown
        look.begin()
        if look.legend is not None and self._has_profile_legend_entries():
            look.set_legend(shown)  # the other curves stay, and so does what was chosen for their legend
        panel = getattr(self, "_profile_style_panel", None)
        if panel is not None:  # (a pop-up of its own window, ⌘W left it)
            panel.hide()
        if self.width_when_closed is not None:
            with signals_blocked(self.spin_profile_width):
                self.spin_profile_width.setValue(self.width_when_closed)
            self.width_when_closed = None
        self.hidden.emit()
