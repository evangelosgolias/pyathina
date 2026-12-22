"""What Peak fitting, Baseline and Background say when the dataset of their
curve is changed while they are open.

They keep the curve they were opened on: a fit being worked on must not
change by itself. But then a line in the window says that the dataset holds
other values now, and the record of what is saved says that it was made of
those before. The window classes take :class:`KeepsItsCurve`; what a dataset
held is kept by the main window (``_change_watch``)."""

from __future__ import annotations

import weakref
import zlib
from collections.abc import Callable
from datetime import datetime, timezone

import numpy as np
from PyQt6.QtWidgets import QLabel

from pyathina.ondemand import is_on_demand
from pyathina.theme import set_label_role
from pyathina.ui_features import wrap_without_widening


class ValuesThen:
    """The values of a dataset at one moment, told from others later
    without keeping an image in memory: Restore from Backup and Revert give
    them back as a copy, which a checksum knows again."""

    def __init__(self, data: np.ndarray) -> None:
        self._mark = self._mark_of(data)
        self._last = (weakref.ref(data), True)  # the last asked about

    def are(self, data: np.ndarray) -> bool:
        if self._last[0]() is not data:
            self._last = weakref.ref(data), self._mark_of(data) == self._mark
        return self._last[1]

    @staticmethod
    def _mark_of(data: np.ndarray) -> tuple:
        if is_on_demand(data):  # they cannot change: not read for this
            mark = data.ctypes.data, data.strides
        else:
            mark = zlib.crc32(np.ascontiguousarray(data))
        return data.shape, data.dtype.str, mark


class KeepsItsCurve:
    """A window on a curve taken from a dataset. List it before the Qt
    class, and put :meth:`_build_changed_note` under the curve's name."""

    # Says whether the dataset holds other values than the curve shown.
    dataset_changed: Callable[[], bool] | None = None
    _curve_taken_utc = ""

    def _build_changed_note(self) -> QLabel:
        self.lbl_changed = wrap_without_widening(QLabel())
        set_label_role(self.lbl_changed, "warning")
        self.lbl_changed.hide()
        return self.lbl_changed

    def _for_the_new_values(self) -> str:
        """How this window gets the values the dataset has now."""
        raise NotImplementedError

    def watch_dataset(self, changed: Callable[[], bool] | None) -> None:
        """The curve shown was just taken from its dataset; ``changed()``
        tells whether that holds other values by now."""
        self.dataset_changed = changed
        self._curve_taken_utc = datetime.now(timezone.utc).isoformat()
        self.check_dataset()

    def check_dataset(self) -> bool:
        """Say in the window whether its dataset was changed."""
        changed = self.dataset_changed is not None and self.dataset_changed()
        if changed:
            self.lbl_changed.setText(
                "The dataset was changed after this curve was taken from it. "
                + self._for_the_new_values()
            )
        self.lbl_changed.setVisible(changed)
        return changed

    def _values_record(self) -> dict:
        """For the record of what is saved: that the values are those from
        before the dataset was changed, if it was."""
        if not self.check_dataset():
            return {}
        return {
            "source_values": "those the dataset had before it was changed",
            "source_values_taken_utc": self._curve_taken_utc,
        }
