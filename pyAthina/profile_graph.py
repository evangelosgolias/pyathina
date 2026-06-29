from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QPushButton, QToolButton

from pyAthina.profile_operations import (
    PROFILE_CURVE_COLORS,
    PROFILE_LEGEND_TOGGLE_STYLE,
    profile_curve_color,
    profile_curve_color_name,
)


class ProfileGraphMixin:
    """Shared appended-curve controls for 1D profile graph windows."""

    def _init_profile_graph_state(self) -> None:
        self._dropped_profiles: list[dict] = []
        self._profile_color_offset = 0

    def _create_profile_graph_controls(self) -> None:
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

        self.btn_curve_menu = QToolButton()
        self.btn_curve_menu.setText("Curves")
        self.btn_curve_menu.setFixedWidth(68)
        self.btn_curve_menu.setToolTip("Manage appended profile curves")
        self.btn_curve_menu.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.btn_curve_menu.setEnabled(False)
        self.curve_menu = QMenu(self.btn_curve_menu)
        self.btn_curve_menu.setMenu(self.curve_menu)

    def _connect_profile_graph_controls(self) -> None:
        self.btn_legend.toggled.connect(self._refresh_profile_legend)
        self.btn_cycle_colors.clicked.connect(self._cycle_dropped_profile_colors)
        self.curve_menu.aboutToShow.connect(self._rebuild_profile_curve_menu)

    def _profile_graph_update_extra_labels(self) -> None:
        operations_bar = getattr(self, "operations_bar", None)
        if operations_bar is not None and callable(
            getattr(operations_bar, "set_extra_profile_labels", None)
        ):
            operations_bar.set_extra_profile_labels(
                [entry["name"] for entry in self._dropped_profiles]
            )

    def _profile_graph_comparison_entry(self):
        if not callable(getattr(self, "comparison_enabled", None)):
            return None
        try:
            if not self.comparison_enabled():
                return None
        except RuntimeError:
            return None
        y_values = np.asarray(
            getattr(self, "_comparison_y", np.array([], dtype=np.float64)),
            dtype=np.float64,
        )
        if y_values.size == 0:
            return None
        x_values = np.asarray(
            getattr(self, "_comparison_x", np.array([], dtype=np.float64)),
            dtype=np.float64,
        )
        curve = getattr(self, "comparison_curve", None)
        return {
            "name": getattr(self, "_comparison_label", "comparison dataset"),
            "x": x_values,
            "y": y_values,
            "curve": curve,
        }

    def _profile_graph_operation_data(self, x_values, y_values):
        extra_profiles = []
        comparison = self._profile_graph_comparison_entry()
        if comparison is not None:
            extra_profiles.append(
                (comparison["name"], comparison["x"], comparison["y"])
            )
        extra_profiles.extend(
            (entry["name"], entry["x"], entry["y"])
            for entry in self._dropped_profiles
        )
        return x_values, y_values, extra_profiles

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
            self._profile_graph_update_extra_labels()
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
                "visible": True,
            }
        )
        self._refresh_profile_legend()
        self._profile_graph_update_extra_labels()

    def remove_dropped_profile(self, index: int) -> None:
        if not 0 <= int(index) < len(self._dropped_profiles):
            return
        entry = self._dropped_profiles.pop(int(index))
        self.plot_widget.removeItem(entry["curve"])
        self._refresh_profile_legend()
        self._profile_graph_update_extra_labels()

    def clear_dropped_profiles(self) -> None:
        for entry in self._dropped_profiles:
            self.plot_widget.removeItem(entry["curve"])
        self._dropped_profiles.clear()
        self._refresh_profile_legend()
        self._profile_graph_update_extra_labels()

    def _profile_graph_main_legend_label(self) -> str:
        return str(getattr(self, "_profile_name", "") or "main line")

    def _refresh_profile_legend(self) -> None:
        self.legend.clear()
        has_entries = self._has_profile_legend_entries()
        if not has_entries:
            self._update_legend_controls(False)
            return
        self.legend.addItem(self.curve, f"w1 · {self._profile_graph_main_legend_label()}")
        next_index = 2
        comparison = self._profile_graph_comparison_entry()
        if comparison is not None and comparison.get("curve") is not None:
            self.legend.addItem(
                comparison["curve"],
                f"w{next_index} · {comparison['name']}",
            )
            next_index += 1
        for entry in self._dropped_profiles:
            if entry.get("visible", True):
                self.legend.addItem(
                    entry["curve"],
                    f"w{next_index} · {entry['name']}",
                )
            next_index += 1
        self._update_legend_controls(True)

    def _has_profile_legend_entries(self) -> bool:
        return self._profile_graph_comparison_entry() is not None or bool(
            self._dropped_profiles
        )

    def _update_legend_controls(self, has_entries: bool | None = None) -> None:
        if has_entries is None:
            has_entries = self._has_profile_legend_entries()
        has_entries = bool(has_entries)
        has_dropped = bool(self._dropped_profiles)
        self.btn_legend.setEnabled(has_entries)
        self.btn_cycle_colors.setEnabled(has_dropped)
        self.btn_curve_menu.setEnabled(has_dropped)
        self.legend.setVisible(has_entries and self.btn_legend.isChecked())

    def _cycle_dropped_profile_colors(self) -> None:
        if not self._dropped_profiles:
            return
        self._profile_color_offset += 1
        for index, entry in enumerate(self._dropped_profiles):
            color = profile_curve_color(index, self._profile_color_offset)
            self._set_dropped_profile_color(index, color)
        self._refresh_profile_legend()

    def _set_dropped_profile_color(self, index: int, color: str) -> None:
        if not 0 <= int(index) < len(self._dropped_profiles):
            return
        entry = self._dropped_profiles[int(index)]
        entry["color"] = str(color)
        entry["curve"].setPen(pg.mkPen(str(color), width=2))
        self._refresh_profile_legend()

    def _set_dropped_profile_visible(self, index: int, visible: bool) -> None:
        if not 0 <= int(index) < len(self._dropped_profiles):
            return
        entry = self._dropped_profiles[int(index)]
        entry["visible"] = bool(visible)
        entry["curve"].setVisible(bool(visible))
        self._refresh_profile_legend()

    def _rebuild_profile_curve_menu(self) -> None:
        self.curve_menu.clear()
        cycle_action = self.curve_menu.addAction("Cycle colors")
        cycle_action.triggered.connect(self._cycle_dropped_profile_colors)
        if not self._dropped_profiles:
            cycle_action.setEnabled(False)
            return
        self.curve_menu.addSeparator()
        for index, entry in enumerate(self._dropped_profiles):
            submenu = self.curve_menu.addMenu(f"w{index + 2} · {entry['name']}")
            visible_action = QAction("Visible", submenu)
            visible_action.setCheckable(True)
            visible_action.setChecked(bool(entry.get("visible", True)))
            visible_action.toggled.connect(
                lambda visible, i=index: self._set_dropped_profile_visible(
                    i,
                    visible,
                )
            )
            submenu.addAction(visible_action)

            color_menu = submenu.addMenu("Color")
            for color in PROFILE_CURVE_COLORS:
                action = QAction(
                    profile_curve_color_name(color),
                    color_menu,
                )
                action.setCheckable(True)
                action.setChecked(str(entry.get("color", "")) == color)
                action.triggered.connect(
                    lambda _checked=False, i=index, value=color: (
                        self._set_dropped_profile_color(i, value)
                    )
                )
                color_menu.addAction(action)

            submenu.addSeparator()
            remove_action = submenu.addAction("Remove")
            remove_action.triggered.connect(
                lambda _checked=False, i=index: self.remove_dropped_profile(i)
            )
