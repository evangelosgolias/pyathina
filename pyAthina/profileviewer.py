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

from pyAthina.profile_operations import (
    PROFILE_LEGEND_TOGGLE_STYLE,
    ProfileDropPlotWidget,
    profile_curve_color,
)


class SavedProfileWindow(QMainWindow):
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
        self._dropped_profiles: list[dict] = []
        self._profile_color_offset = 0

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
        self.btn_legend = QPushButton("Legend")
        self.btn_legend.setCheckable(True)
        self.btn_legend.setFixedWidth(72)
        self.btn_legend.setToolTip("Show or hide labels for plotted profiles")
        self.btn_legend.setStyleSheet(PROFILE_LEGEND_TOGGLE_STYLE)
        self.btn_legend.setEnabled(False)
        self.btn_cycle_colors = QPushButton("Colors")
        self.btn_cycle_colors.setFixedWidth(68)
        self.btn_cycle_colors.setToolTip("Cycle appended profile colors")
        self.btn_cycle_colors.setEnabled(False)
        controls.addWidget(self.chk_show_source)
        controls.addWidget(self.btn_show_all)
        controls.addWidget(self.btn_legend)
        controls.addWidget(self.btn_cycle_colors)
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
        self.btn_legend.toggled.connect(self._refresh_profile_legend)
        self.btn_cycle_colors.clicked.connect(self._cycle_dropped_profile_colors)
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
        extra_profiles = [
            (entry["name"], entry["x"], entry["y"])
            for entry in self._dropped_profiles
        ]
        return self._x, self._y, extra_profiles

    def add_dropped_profile(self, item_id: str, name: str, x, y) -> None:
        existing = next(
            (
                entry
                for entry in self._dropped_profiles
                if entry["item_id"] == str(item_id)
            ),
            None,
        )
        x_values = np.asarray(x, dtype=np.float64)
        y_values = np.asarray(y, dtype=np.float64)
        if existing is not None:
            existing["name"] = str(name)
            existing["x"] = x_values
            existing["y"] = y_values
            existing["curve"].setData(x_values, y_values)
            self._refresh_profile_legend()
            return
        color = profile_curve_color(
            len(self._dropped_profiles),
            self._profile_color_offset,
        )
        curve = self.plot_widget.plot(
            x_values,
            y_values,
            pen=pg.mkPen(color, width=2),
            connect="finite",
        )
        self._dropped_profiles.append(
            {
                "item_id": str(item_id),
                "name": str(name),
                "x": x_values,
                "y": y_values,
                "curve": curve,
                "color": color,
            }
        )
        self._refresh_profile_legend()

    def _refresh_profile_legend(self) -> None:
        self.legend.clear()
        has_entries = bool(self._dropped_profiles)
        if not has_entries:
            self._update_legend_controls(False)
            return
        self.legend.addItem(self.curve, f"w1 · {self._profile_name}")
        for index, entry in enumerate(self._dropped_profiles, start=2):
            self.legend.addItem(
                entry["curve"],
                f"w{index} · {entry['name']}",
            )
        self._update_legend_controls(True)

    def _update_legend_controls(self, has_entries: bool | None = None) -> None:
        if has_entries is None:
            has_entries = bool(self._dropped_profiles)
        has_entries = bool(has_entries)
        self.btn_legend.setEnabled(has_entries)
        self.btn_cycle_colors.setEnabled(bool(self._dropped_profiles))
        self.legend.setVisible(has_entries and self.btn_legend.isChecked())

    def _cycle_dropped_profile_colors(self) -> None:
        if not self._dropped_profiles:
            return
        self._profile_color_offset += 1
        for index, entry in enumerate(self._dropped_profiles):
            color = profile_curve_color(index, self._profile_color_offset)
            entry["color"] = color
            entry["curve"].setPen(pg.mkPen(color, width=2))
        self._refresh_profile_legend()

    def _update_window_title(self) -> None:
        self.setWindowTitle(f"Saved profile - {self._profile_name}")

    def closeEvent(self, event) -> None:
        self.closed.emit(self.item_id)
        super().closeEvent(event)
