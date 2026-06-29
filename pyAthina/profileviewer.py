from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyAthina.profile_graph import ProfileGraphMixin
from pyAthina.profile_operations import ProfileDropPlotWidget


class SavedProfileWindow(ProfileGraphMixin, QMainWindow):
    """Read-only viewer for a profile stored in the experiment."""

    closed = pyqtSignal(str)
    source_geometry_toggled = pyqtSignal(str, bool)
    show_all_requested = pyqtSignal(str)
    profiles_dropped = pyqtSignal(object)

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
        annotation_color: str = "#000000",
        annotation_visible: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self._profile_name = str(name)
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()
        self._annotation_color = str(annotation_color)
        self._init_profile_graph_state()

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
        controls = QHBoxLayout()
        self.chk_show_source = QCheckBox("Show acquisition geometry on source")
        self.chk_show_source.setChecked(bool(annotation_visible))
        self.btn_show_all = QPushButton("Show all saved profiles")
        self._create_profile_graph_controls()
        controls.addWidget(self.chk_show_source)
        controls.addWidget(self.btn_show_all)
        controls.addWidget(self.btn_legend)
        controls.addWidget(self.btn_cycle_colors)
        controls.addWidget(self.btn_curve_menu)
        controls.addStretch()

        self.plot_widget = ProfileDropPlotWidget()
        self.plot_widget.setBackground("w")
        self.plot_widget.setLabel("bottom", str(x_label))
        self.plot_widget.setLabel("left", str(y_label))
        self.plot_widget.setTitle(self._profile_name)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setMenuEnabled(True)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self.curve = self.plot_widget.plot(
            self._x,
            self._y,
            pen=pg.mkPen(self._annotation_color, width=2),
            symbol=None,
            connect="finite",
        )
        self.legend.hide()
        self.plot_widget.autoRange()

        layout.addWidget(self.info_label)
        layout.addLayout(controls)
        layout.addWidget(self.plot_widget, stretch=1)
        self.setCentralWidget(central)
        self.chk_show_source.toggled.connect(
            lambda visible: self.source_geometry_toggled.emit(
                self.item_id,
                bool(visible),
            )
        )
        self.btn_show_all.clicked.connect(
            lambda: self.show_all_requested.emit(self.item_id)
        )
        self._connect_profile_graph_controls()
        self.plot_widget.profile_ids_dropped.connect(self.profiles_dropped)

    def set_profile_name(self, name: str) -> None:
        self._profile_name = str(name)
        self._update_window_title()
        self.plot_widget.setTitle(self._profile_name)
        self._refresh_profile_legend()

    def set_profile(self, x, y, *, x_label: str | None = None) -> None:
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()
        self.curve.setData(self._x, self._y)
        if x_label is not None:
            self.plot_widget.setLabel("bottom", str(x_label))
        self.plot_widget.autoRange()

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self.plot_widget.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)

    def _operation_profile_data(self):
        return self._profile_graph_operation_data(self._x, self._y)

    def _update_window_title(self) -> None:
        self.setWindowTitle(f"Saved profile - {self._profile_name}")

    def closeEvent(self, event) -> None:
        self.closed.emit(self.item_id)
        super().closeEvent(event)
