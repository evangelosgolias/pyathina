"""Long work in a worker thread behind a progress dialog (the design
review's suggestion 4, 2026-12-11).

:func:`run_with_progress` runs ``work(progress)`` in a worker thread. Work
that ends within :data:`GRACE_S` ends without a dialog and without any
event handled meanwhile, as a plain call. Longer work goes on behind a
progress dialog while an event loop runs, so the windows repaint and Cancel
answers during a step, not only between steps: a 5×5 median filter takes 5 s
on one 80 MB chunk of 4D data, during which athina used to freeze. The numpy
and scipy functions doing such work release the GIL, so the GUI thread
keeps running beside them.

The dialog (:class:`WorkProgressDialog`) is application modal, shown before
the first event is handled and open until the work has stopped, so no
window takes clicks or keys meanwhile: no other command can start on the
data being worked on (MainWindow's command keys check for a modal dialog
too). Cancel, Esc or closing the dialog asks the work to stop; it stops at
its next step (``progress`` raises the exception ``cancelled(done, total)``
returns), and a Cancel pressed during the last step still cancels: the
work's result is not used. The work's own exception is raised again in the
GUI thread.

``work`` must not touch Qt, since it runs outside the GUI thread: read what
it needs from windows and widgets before. Python's garbage collection runs
only in the GUI thread (:mod:`pyathina.qt_gc`), so the worker never frees
Qt objects.
"""

from __future__ import annotations

import _thread
import signal
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Callable, TypeVar

from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.QtWidgets import QLabel, QProgressDialog, QPushButton, QWidget

T = TypeVar("T")

POLL_MS = 30
# Work that ends within this time shows no dialog.
GRACE_S = 0.3


class WorkProgressDialog(QProgressDialog):
    """A progress dialog that stays until the work it shows has stopped.

    It shows only when :func:`run_with_progress` shows it: QProgressDialog's
    own timer, which shows it a while after the work began, is off (it could
    show the dialog after the work had ended, on top of an error message,
    blocking every window and answering to nothing).

    Cancel, Esc and the close button set :attr:`stop`, disable Cancel and
    show ``stopping_text``; whoever runs the work ends the dialog with
    :meth:`finish` (``close()`` only asks to stop, as the close button).
    """

    def __init__(
        self,
        label: str,
        maximum: int,
        parent: QWidget | None = None,
        *,
        stopping_text: str = "Stopping…",
    ) -> None:
        super().__init__(label, "Cancel", 0, int(maximum), parent)
        self.stop = threading.Event()
        self.stopping_text = stopping_text
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.reset()  # stops the timer QProgressDialog started
        self.setMinimumDuration(2**31 - 1)
        # Kept at the end, and kept open after Cancel: the dialog blocks
        # the windows until the work has stopped.
        self.setAutoReset(False)
        self.setAutoClose(False)
        self.canceled.disconnect()  # was QProgressDialog.cancel, which hides it
        self.canceled.connect(self.request_stop)

    def request_stop(self) -> None:
        if self.stop.is_set():
            return
        self.stop.set()
        text = self.stopping_text
        label = self.findChild(QLabel)
        if self.isVisible() and label is not None and label.width() > 0:
            # Shortened to fit: a dialog does not grow for its text.
            text = label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, label.width())
        self.setLabelText(text)
        for button in self.findChildren(QPushButton):
            button.setEnabled(False)

    def reject(self) -> None:  # Esc
        self.request_stop()

    def closeEvent(self, event) -> None:  # the close button
        event.ignore()
        self.request_stop()

    def finish(self) -> None:
        """End the dialog for good, once the work has stopped."""
        self.reset()  # no timer of QProgressDialog may show it again
        self.hide()
        self.deleteLater()


def run_with_progress(
    work: Callable[[Callable[[int, int], None]], T],
    dialog: WorkProgressDialog,
    cancelled: Callable[[int, int], BaseException],
    *,
    only_reads: bool = False,
) -> T:
    """``work(progress)`` in a worker thread while ``dialog`` shows its
    progress (after :data:`GRACE_S`); returns its result in the GUI thread.

    ``progress(done, total)`` records how far the work is (the dialog's
    value follows) and raises ``cancelled(done, total)`` once the dialog
    was asked to stop. The caller ends the dialog
    (:meth:`WorkProgressDialog.finish`).

    ``only_reads``: the work reads files and does nothing else, so that Cancel
    need not wait until it has stopped: on a drive that hangs it never does.
    """
    state: dict = {"done": 0, "total": dialog.maximum()}
    stop = dialog.stop

    def progress(done: int, total: int) -> None:
        state["done"], state["total"] = int(done), int(total)
        if stop.is_set():
            raise cancelled(int(done), int(total))

    def target() -> None:
        try:
            state["result"] = work(progress)
        except BaseException as exc:  # raised again in the GUI thread
            state["error"] = exc

    thread = threading.Thread(target=target, name="pyathina-work", daemon=True)
    thread.start()
    thread.join(GRACE_S)  # short work ends here, with no event handled
    if thread.is_alive():
        _wait_behind(dialog, thread, state, stop, only_reads)
        if thread.is_alive():  # left behind: what it still reads is for nobody
            raise cancelled(int(state["done"]), int(state["total"]))
    error = state.pop("error", None)
    result = state.pop("result", None)
    done, total = int(state["done"]), int(state["total"])
    if error is not None:
        try:
            raise error
        finally:
            # The traceback holds this frame: without this they, and the
            # values of the work, would wait for the garbage collector.
            error = None
    if stop.is_set():
        result = None  # not used: its memory goes now
        raise cancelled(done, total)
    return result


def _wait_behind(
    dialog: WorkProgressDialog,
    thread: threading.Thread,
    state: dict,
    stop: threading.Event,
    only_reads: bool,
) -> None:
    """Show ``dialog`` and handle events until ``thread`` has ended; with
    ``only_reads`` until Cancel at the latest."""
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(POLL_MS)
    shown = [dialog.value()]

    def tick() -> None:
        # A slot: an exception here would end the program (PyQt6).
        if not thread.is_alive() or (only_reads and stop.is_set()):
            loop.quit()
            return
        try:
            if dialog.maximum() == 0 and int(state["total"]) > 0:
                # How long the work is was not known before it said so.
                dialog.setMaximum(int(state["total"]))
            done = min(int(state["done"]), dialog.maximum())
            if done != shown[0] and not stop.is_set():
                shown[0] = done
                dialog.setValue(done)
        except RuntimeError:  # the dialog is gone
            stop.set()

    timer.timeout.connect(tick)
    dialog.show()  # before any event is handled: nothing starts beside the work
    timer.start()
    try:
        loop.exec()
    finally:
        timer.stop()
        if thread.is_alive():  # the loop was ended from outside (quitting)
            stop.set()
        if not only_reads:
            thread.join()


# A signal of our own, which is never sent: Python runs its handler in the main
# thread between two steps of the code there. Not SIGINT: matplotlib handles
# that itself while plt.pause() waits, and with a tick in between Qt crashed.
_TICK = getattr(signal, "SIGUSR2", None) or getattr(signal, "SIGBREAK", None)


@contextmanager
def interrupted_now_and_then(path: str, look: Callable[[], None], every: float = 0.1) -> Iterator[None]:
    """While Python code of the file ``path`` (a macro of the user's) computes
    in the main thread, ``look()`` is called about every ``every`` seconds
    between two steps of that code: it can draw the windows and hear Cancel in
    the middle of a loop, however long. What it raises ends the code there.

    Only where that code itself is at work, never in a function that it has
    called: athina's own may be in the middle of a change. A tick that comes
    there waits for the code's own next line: in a loop over np.median(...)
    nearly all do. (A step that takes long is not interrupted: athina's
    commands do such work in a thread.) And not while something else has taken
    over Ctrl+C, as matplotlib does in ``plt.pause()``, where it lets the
    windows go on itself."""
    if _TICK is None or threading.current_thread() is not threading.main_thread():
        yield
        return
    over, looking, waiting = threading.Event(), False, None
    interrupt = signal.getsignal(signal.SIGINT)

    def look_once() -> None:
        nonlocal looking
        looking = True
        try:
            look()
        finally:
            looking = False

    def at_next_line(frame, event, _argument):
        """The macro's code goes on: now."""
        if event == "return":  # its last line: the next one is that of its caller
            stop_waiting()
            wait_for(frame.f_back)
            return None
        if event != "line":
            return at_next_line
        stop_waiting()
        look_once()
        return None

    def wait_for(frame) -> None:
        """The next line of ``frame`` or of the first of its callers that is
        code of the file."""
        nonlocal waiting
        while frame is not None and frame.f_code.co_filename != path:
            frame = frame.f_back
        if frame is not None and sys.gettrace() is None:  # (a debugger is at work otherwise)
            waiting = frame
            frame.f_trace = at_next_line
            sys.settrace(lambda *_event: None)

    def stop_waiting() -> None:
        nonlocal waiting
        if waiting is not None:
            waiting.f_trace = None
            waiting = None
            sys.settrace(None)

    def tick(_signal, frame) -> None:
        if looking:
            return
        stop_waiting()  # (one that waits since the last tick may never go on)
        called = False
        while frame is not None and frame.f_code.co_filename != path:
            frame, called = frame.f_back, True
        if frame is None:
            return
        if not called:
            look_once()
        else:
            wait_for(frame)

    def ticks() -> None:
        while not over.wait(every):
            if signal.getsignal(signal.SIGINT) is interrupt and signal.getsignal(_TICK) is tick:
                _thread.interrupt_main(_TICK)

    before = signal.signal(_TICK, tick)
    thread = threading.Thread(target=ticks, name="pyathina-ticks", daemon=True)
    thread.start()
    try:
        yield
    finally:
        over.set()
        thread.join()
        stop_waiting()
        # (Takes the last tick, if one waits, to the handler of before this.)
        signal.signal(_TICK, signal.SIG_DFL if before is None else before)
