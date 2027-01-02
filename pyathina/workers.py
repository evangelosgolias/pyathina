from __future__ import annotations

import logging
import threading
from typing import Callable, Optional, Sequence

import numpy as np
from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal, pyqtSlot

from pyathina.models import ImageStack
from pyathina.processing import (
    ROI,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    in_decimals,
    nearest_pixel_alignment,
    normalize_alignment_roi,
    suggest_alignment_rois,
    whole_pixel_alignment,
)
from pyathina.xmld import XMLDFitCancelled, divided_by_light, fit_xmld_map


LOGGER = logging.getLogger(__name__)


class AlignmentWorker(QObject):
    """Run drift correction in a worker thread to keep the UI responsive."""

    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object, object, object, object)  # aligned_stack, shifts, transforms, models
    failed = pyqtSignal(str)

    def __init__(
        self,
        stack: np.ndarray,
        reference_index: int,
        roi: Optional[ROI],
        method: str,
        upsample_factor: int,
        rois: Optional[Sequence[ROI]] = None,
        allow_rotation: bool = False,
        allow_scale: bool = False,
        allow_skew: bool = False,
        interpolation_order: int = 1,
        mode: str = "nearest",
        cval: float = 0.0,
        num_workers: int = 1,
        reference_mode: str = "global_reference",
        whole_pixels: bool = False,
        nearest_pixels: bool = False,
        search_regions: int = 0,
    ) -> None:
        super().__init__()
        # Auto drift of another chunk of 4D data than the one shown: as many
        # regions are searched in it first; ``rois`` where there are none.
        self.search_regions = int(search_regions)
        self.region_details: Optional[dict] = None
        self.stack = stack
        # Whole pixels: the drift is measured as usual, then each layer is
        # moved by its shift rounded to whole pixels, without interpolation.
        self.whole_pixels = bool(whole_pixels)
        # A map of angles: moved by what was measured, without interpolation.
        self.nearest_pixels = bool(nearest_pixels)
        self.reference_index = reference_index
        self.roi = roi
        self.rois = None if rois is None else list(rois)
        self.method = method
        self.upsample_factor = upsample_factor
        self.allow_rotation = allow_rotation
        self.allow_scale = allow_scale
        self.allow_skew = allow_skew
        self.interpolation_order = interpolation_order
        self.mode = mode
        self.cval = cval
        self.num_workers = max(1, int(num_workers))
        self.reference_mode = str(reference_mode)

    def _find_regions(self) -> None:
        values = np.abs(self.stack) if np.iscomplexobj(self.stack) else self.stack
        try:
            self.rois, self.region_details = suggest_alignment_rois(
                values, reference_index=self.reference_index, roi_count=self.search_regions
            )
        except ValueError:  # nothing in it to measure a drift by
            return
        self.roi = normalize_alignment_roi(self.rois[0], self.stack.shape[1:])

    def run(self) -> None:
        try:
            # (With the nearest pixel taken, order 0, nothing is between them either.)
            if self.interpolation_order and not (self.whole_pixels or self.nearest_pixels):
                self.stack = in_decimals(self.stack)
            if self.search_regions:
                self._find_regions()
            if self.rois is not None and len(self.rois) > 1:
                aligned, shifts, transforms, transform_models = (
                    align_stack_multi_roi_translation(
                        self.stack,
                        self.rois,
                        reference_index=self.reference_index,
                        method=self.method,
                        upsample_factor=self.upsample_factor,
                        interpolation_order=self.interpolation_order,
                        mode=self.mode,
                        cval=self.cval,
                        num_workers=self.num_workers,
                        reference_mode=self.reference_mode,
                        progress_callback=self._emit_progress,
                    )
                )
            else:
                aligned, shifts, transforms, transform_models = (
                    align_stack_to_reference(
                        self.stack,
                        reference_index=self.reference_index,
                        roi=self.roi,
                        method=self.method,
                        upsample_factor=self.upsample_factor,
                        allow_rotation=self.allow_rotation,
                        allow_scale=self.allow_scale,
                        allow_skew=self.allow_skew,
                        interpolation_order=self.interpolation_order,
                        mode=self.mode,
                        cval=self.cval,
                        num_workers=self.num_workers,
                        reference_mode=self.reference_mode,
                        progress_callback=self._emit_progress,
                    )
                )
            if self.whole_pixels:
                aligned = None  # free it before the whole-pixel stack
                aligned, shifts, transforms, transform_models = (
                    whole_pixel_alignment(
                        self.stack,
                        shifts,
                        models=transform_models,
                        mode=self.mode,
                        cval=self.cval,
                    )
                )
            elif self.nearest_pixels:
                aligned = None
                aligned = nearest_pixel_alignment(
                    self.stack, shifts, transforms, mode=self.mode, cval=self.cval
                )
        except Exception as exc:
            LOGGER.exception("Drift alignment failed")
            self.failed.emit(str(exc) or type(exc).__name__)
            return

        self.stack = None
        self.finished.emit(aligned, shifts, transforms, transform_models)

    def _emit_progress(self, done: int, total: int) -> None:
        self.progress.emit(done, total)



def create_alignment_thread(worker: AlignmentWorker) -> QThread:
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    return thread


class XMLDFitWorker(QObject):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(
        self,
        data: np.ndarray,
        angles_radians: np.ndarray,
        settings: dict,
        *,
        turn: Callable[[], ImageStack] | None = None,
    ) -> None:
        """``turn``, when given, gives the stack to fit in place of ``data``
        (turned to the lab); it runs in the worker's thread, and
        ``turned_stack`` keeps it."""
        super().__init__()
        self._turn = turn
        self.turned_stack: ImageStack | None = None
        self.data = None if turn is not None else np.asarray(data, dtype=np.float64)
        self.angles_radians = np.asarray(
            angles_radians,
            dtype=np.float64,
        )
        self.settings = dict(settings)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request the fit to stop; safe to call from the GUI thread."""
        self._cancel_event.set()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        try:
            if self._turn is not None:
                self.turned_stack = self._turn()
                self._turn = None  # and the stack it was made from
                if self._cancel_event.is_set():
                    raise XMLDFitCancelled("XMLD fit aborted.")
                self.data = np.asarray(self.turned_stack.data, dtype=np.float64)
            if self.settings.get("reference_light") is not None:
                # After the turn: what is kept of the stack is not divided.
                self.data = divided_by_light(self.data, self.settings["reference_light"])
            result = fit_xmld_map(
                self.data,
                self.angles_radians,
                fit_function=self.settings["fit_function"],
                constraints=self.settings["constraints"],
                multiple_initial_values=bool(
                    self.settings.get("multiple_initial_values", False)
                ),
                initial_guesses=tuple(self.settings.get("initial_guesses", ())),
                num_workers=int(self.settings["num_workers"]),
                progress_callback=self.progress.emit,
                cancelled=self._cancel_event.is_set,
            )
        except XMLDFitCancelled:
            self.data = self.turned_stack = None
            self.cancelled.emit()
            return
        except Exception as exc:
            LOGGER.exception("XMLD fit failed")
            self.failed.emit(str(exc) or type(exc).__name__)
            return
        self.data = None
        if self._cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished.emit(result)


class BackgroundCall(QObject):
    """Run one function on a daemon thread and hand its result, or the
    exception it raised, to ``on_done(result, error)`` in the GUI thread.

    For slow work that touches no Qt objects, such as walking a large
    folder tree. Create it in the GUI thread, then :meth:`start` it.
    """

    _done = pyqtSignal(object, object)

    def __init__(self, function, *, on_done, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._function = function
        self._on_done = on_done
        # Bound to this object, which lives in the GUI thread: emitted from
        # the worker thread, it is queued to the GUI thread.
        self._done.connect(self._relay)
        self._thread = threading.Thread(
            target=self._run, name="pyathina-background", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            result = self._function()
        except Exception as exc:  # handed to the GUI thread
            self._emit(None, exc)
            return
        self._emit(result, None)

    def _emit(self, result, error) -> None:
        try:
            self._done.emit(result, error)
        except RuntimeError:
            pass  # the object went away (athina is closing)

    def _relay(self, result, error) -> None:
        self._on_done(result, error)


class Progress(QObject):
    """Progress a worker thread reports (``changed.emit(done, total)``),
    shown in the GUI thread by ``show(done, total)``."""

    changed = pyqtSignal(int, int)

    def __init__(self, show, parent: QObject) -> None:
        super().__init__(parent)
        self._show = show
        self.changed.connect(self._relay, Qt.ConnectionType.QueuedConnection)

    @pyqtSlot(int, int)
    def _relay(self, done: int, total: int) -> None:
        self._show(done, total)


def create_xmld_fit_thread(worker: XMLDFitWorker) -> QThread:
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    return thread
