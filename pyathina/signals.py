from PyQt6.QtCore import QObject, pyqtSignal


class PEEMSignals(QObject):
    mouse_moved = pyqtSignal(float, float, float)  # x, y, value
    linked_cursor_moved = pyqtSignal(float, float)
    linked_cursor_cleared = pyqtSignal()
    left_clicked = pyqtSignal(float, float)
    right_clicked = pyqtSignal(float, float)
    double_clicked = pyqtSignal(float, float)
    roi_changed = pyqtSignal(float, float, float, float)  # x, y, w, h
    crosshair_moved = pyqtSignal(float, float)
    frame_changed = pyqtSignal(int)
    stack_loaded = pyqtSignal(str, int, int, int)  # name, n, ny, nx
    line_profile_changed = pyqtSignal(float, float, float, float)  # x1, y1, x2, y2
    line_profile_finished = pyqtSignal(float, float, float, float)  # x1, y1, x2, y2
    # An ROI or a line is to be drawn: those the image showed are off it.
    drawing_started = pyqtSignal()
    # An ROI or line drawing stopped before it was finished (the drawing
    # tools took the mouse): what was to follow it is off.
    drawing_stopped = pyqtSignal()
