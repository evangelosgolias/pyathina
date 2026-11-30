"""Shut Qt down in order before PyQt's own clean-up at interpreter exit.

When the interpreter exits, PyQt deletes every QObject that Python still
owns and that has no parent, in no particular order, while it walks its
table of object wrappers. In pyAthina that crashed now and then (SIGBUS or
SIGSEGV after a clean run) because of two things:

* Event filters written in Python on the application. They see every event
  sent while a widget is being destroyed; each call wraps the half-destroyed
  widget and adds wrappers to the table that PyQt is walking.
* Windows, menus and dialogs kept alive only by reference cycles that Python
  has not collected yet, so that PyQt destroys hundreds of them that way.

:func:`install_application_event_filter` installs such a filter and
registers :func:`shutdown`. It runs before PyQt's clean-up (``atexit`` runs
handlers in reverse order, and PyQt registers its own when ``QtCore`` is
imported), removes the filters and collects the cycles while Qt and Python
are still intact.
"""

from __future__ import annotations

import atexit
import gc
import weakref

from PyQt6.QtCore import QCoreApplication, QObject

_filters: weakref.WeakSet[QObject] = weakref.WeakSet()
_registered = False


def install_application_event_filter(
    handler: QObject,
    app: QCoreApplication | None = None,
) -> bool:
    """``app.installEventFilter(handler)``, taken off again before exit.

    Returns False when there is no application yet.
    """
    app = app or QCoreApplication.instance()
    if app is None:
        return False
    app.installEventFilter(handler)
    _filters.add(handler)
    register_shutdown()
    return True


def register_shutdown() -> None:
    """Run :func:`shutdown` at exit, before PyQt's clean-up (once)."""
    global _registered
    if not _registered:
        atexit.register(shutdown)
        _registered = True


def shutdown() -> None:
    """Remove the application's Python event filters, then collect garbage
    so that objects kept alive by reference cycles are destroyed now, not by
    PyQt's clean-up."""
    app = QCoreApplication.instance()
    if app is not None:
        for handler in list(_filters):
            try:
                app.removeEventFilter(handler)
            except RuntimeError:  # its C++ object is already gone
                pass
    _filters.clear()
    gc.collect()
