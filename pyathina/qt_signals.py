"""The signals of Qt objects switched off for a while."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator


@contextmanager
def signals_blocked(*objects) -> Iterator[None]:
    """Block the signals of ``objects`` (widgets, plot items, any QObject)
    inside a ``with`` block. Each gets back the state it had before, as
    Qt's QSignalBlocker does: also when the block raises or returns early,
    and blocked still when an outer block had blocked it."""
    previous = [obj.blockSignals(True) for obj in objects]
    try:
        yield
    finally:
        for obj, state in zip(reversed(objects), reversed(previous)):
            obj.blockSignals(state)
