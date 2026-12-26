"""The tests' application, there before any of them runs.

Python's automatic garbage collector must not run while the tests show
windows: it would free the closed windows of earlier tests in the middle of
Qt's work, which crashes (:mod:`pyathina.qt_gc`). The program turns it off
before its first window; tests of single windows make no ``MainWindow``, and
run on their own (``python -m unittest tests.test_lineprofile …``) they
crashed that way.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from pyathina import qt_gc

_APP = QApplication.instance() or QApplication([])  # kept until the process ends
qt_gc.install()
