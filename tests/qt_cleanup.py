"""Deleting the tests' windows before the next test starts.

In PyQt6 ``deleteLater()`` hands a window to C++, and
``QApplication.processEvents()`` called outside a running event loop, as the
tests do, never runs the deletion it posted. A window closed that way lived on
in C++, with its timers, models and file watchers, after its Python side was
collected, until a later test happened to run an event loop (``QTest.qWait``)
and deleted hundreds of them at once; one such Import list crashed the suite
when a file was written in the folder it watched. :func:`dispose` deletes the
objects before it returns.
"""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEvent, QObject
from PyQt6.QtWidgets import QWidget


def dispose(*objects: QObject | None) -> None:
    """Close the widgets among ``objects`` and delete every one of them now.

    Objects already deleted, and None, are skipped.
    """
    for obj in objects:
        if obj is None or sip.isdeleted(obj):
            continue
        if isinstance(obj, QWidget):
            obj.close()
        obj.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()
