from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QMainWindow, QVBoxLayout, QWidget


class SavedProfileWindow(QMainWindow):
    """Read-only viewer for a profile stored in the experiment."""

    closed = pyqtSignal(str)

    def __init__(
        self,
        item_id: str,
        name: str,
        x,
        y,
        *,
        x_label: str,
        y_label: str,
        profile_type: str,
        source_name: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self._profile_name = str(name)
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()

        self.resize(900, 560)
        self._update_window_title()

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.info_label = QLabel(
            f"Saved {profile_type} | Source: {source_name} | "
            f"Points: {self._y.size}"
        )
        self.info_label.setWordWrap(True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("w")
        self.plot_widget.setLabel("bottom", str(x_label))
        self.plot_widget.setLabel("left", str(y_label))
        self.plot_widget.setTitle(self._profile_name)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setMenuEnabled(True)
        self.curve = self.plot_widget.plot(
            self._x,
            self._y,
            pen=pg.mkPen("k", width=2),
            symbol=None,
            connect="finite",
        )
        self.plot_widget.autoRange()

        layout.addWidget(self.info_label)
        layout.addWidget(self.plot_widget, stretch=1)
        self.setCentralWidget(central)

    def set_profile_name(self, name: str) -> None:
        self._profile_name = str(name)
        self._update_window_title()
        self.plot_widget.setTitle(self._profile_name)

    def set_profile(self, x, y, *, x_label: str | None = None) -> None:
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()
        self.curve.setData(self._x, self._y)
        if x_label is not None:
            self.plot_widget.setLabel("bottom", str(x_label))
        self.plot_widget.autoRange()

    def _update_window_title(self) -> None:
        self.setWindowTitle(f"Saved profile - {self._profile_name}")

    def closeEvent(self, event) -> None:
        self.closed.emit(self.item_id)
        super().closeEvent(event)
