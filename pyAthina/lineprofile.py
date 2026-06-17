from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class LineProfileWindow(QMainWindow):
    hidden = pyqtSignal()
    profile_width_changed = pyqtSignal(int)
    save_requested = pyqtSignal()
    comparison_requested = pyqtSignal()
    save_parameters_requested = pyqtSignal()
    restore_parameters_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Line profile")
        self.resize(920, 560)

        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._frame_value = np.nan
        self._profile_width = 1
        self._line_points = None
        self._x_label = "distance"
        self._source_name = ""
        self._analysis_metadata = None
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)

        controls = QHBoxLayout()
        self.btn_autoscale = QPushButton("Autoscale now")
        self.btn_save_profile = QPushButton("Save profile")
        self.btn_save_profile.setEnabled(False)
        self.btn_save_parameters = QPushButton("Save parameters")
        self.btn_restore_parameters = QPushButton("Restore parameters")
        self.chk_autoscale = QCheckBox("Autoscale on update")
        self.chk_autoscale.setChecked(True)
        self.spin_profile_width = QSpinBox()
        self.spin_profile_width.setRange(1, 200)
        self.spin_profile_width.setValue(1)
        controls.addWidget(self.btn_autoscale)
        controls.addWidget(self.btn_save_profile)
        controls.addWidget(self.btn_save_parameters)
        controls.addWidget(self.btn_restore_parameters)
        controls.addSpacing(12)
        controls.addWidget(self.chk_autoscale)
        controls.addWidget(QLabel("Average width (px)"))
        controls.addWidget(self.spin_profile_width)
        controls.addStretch()

        comparison_controls = QHBoxLayout()
        self.chk_compare_profile = QCheckBox("Compare dataset")
        self.edit_compare_path = QLineEdit()
        self.edit_compare_path.setPlaceholderText("root/folder/dataset")
        self.edit_compare_path.setEnabled(False)
        comparison_controls.addWidget(self.chk_compare_profile)
        comparison_controls.addWidget(self.edit_compare_path, stretch=1)

        self.info_label = QLabel("No line profile computed")
        self.info_label.setWordWrap(True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("w")
        self.plot_widget.setLabel("left", "Signal")
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setMenuEnabled(True)
        self.curve = self.plot_widget.plot(
            [],
            [],
            pen=pg.mkPen("k", width=2),
            symbol=None,
        )
        self.comparison_view = pg.ViewBox()
        self.plot_widget.showAxis("right")
        self.plot_widget.scene().addItem(self.comparison_view)
        self.plot_widget.getAxis("right").linkToView(self.comparison_view)
        self.comparison_view.setXLink(self.plot_widget)
        self.comparison_curve = pg.PlotDataItem(
            [],
            [],
            pen=pg.mkPen("#1976d2", width=2),
            symbol=None,
            connect="finite",
        )
        self.comparison_view.addItem(self.comparison_curve)
        self.comparison_view.hide()
        self.plot_widget.getAxis("right").setLabel("Comparison")
        self.plot_widget.getViewBox().sigResized.connect(
            self._update_comparison_view
        )

        outer.addLayout(controls)
        outer.addLayout(comparison_controls)
        outer.addWidget(self.info_label)
        outer.addWidget(self.plot_widget, stretch=1)
        self.setCentralWidget(central)

        self.btn_autoscale.clicked.connect(self.autoscale)
        self.btn_save_profile.clicked.connect(self.save_requested)
        self.btn_save_parameters.clicked.connect(
            self.save_parameters_requested
        )
        self.btn_restore_parameters.clicked.connect(
            self.restore_parameters_requested
        )
        self.spin_profile_width.valueChanged.connect(
            self.profile_width_changed
        )
        self.chk_compare_profile.toggled.connect(
            self._comparison_toggled
        )
        self.edit_compare_path.editingFinished.connect(
            self.comparison_requested
        )
        self.edit_compare_path.returnPressed.connect(
            self.comparison_requested
        )

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.hidden.emit()

    def clear_profile(self) -> None:
        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._frame_value = np.nan
        self._profile_width = 1
        self._line_points = None
        self._x_label = "distance"
        self._source_name = ""
        self._analysis_metadata = None
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.clear_comparison_profile()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.info_label.setText("No line profile computed")
        self.plot_widget.setTitle("")
        self.plot_widget.setLabel("bottom", self._x_label)

    def set_profile(self, distance_axis, profile, frame_value, stack_name, line_points, profile_width, x_label="distance", width_text=None, source_name=None, analysis_metadata=None) -> None:
        old_size = int(self._x.size)
        self._x = np.asarray(distance_axis, dtype=np.float64)
        self._y = np.asarray(profile, dtype=np.float64)
        self._frame_value = float(frame_value)
        self._stack_name = str(stack_name)
        self._profile_width = int(profile_width)
        self._line_points = line_points
        self._x_label = str(x_label)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        self.btn_save_profile.setEnabled(self._y.size > 0)
        self.spin_profile_width.blockSignals(True)
        self.spin_profile_width.setValue(self._profile_width)
        self.spin_profile_width.blockSignals(False)
        self.plot_widget.setLabel("bottom", self._x_label)
        self._refresh_curve()

        (x1, y1), (x2, y2) = line_points
        width_info = str(width_text) if width_text else f"{self._profile_width} px"
        self.info_label.setText(
            f"Stack: {self._stack_name} | z={self._frame_value:.6g} | "
            f"Line: ({x1:.3f}, {y1:.3f}) → ({x2:.3f}, {y2:.3f}) | "
            f"Profile width: {width_info} | Points: {self._y.size}"
        )
        self.plot_widget.setTitle("Line profile for current frame")
        if self.chk_autoscale.isChecked() or old_size == 0 or old_size != self._x.size:
            self.autoscale()

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self.comparison_view.enableAutoRange(x=False, y=True)
        self.plot_widget.autoRange()
        self.comparison_view.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.comparison_view.enableAutoRange(x=False, y=False)

    def _refresh_curve(self) -> None:
        self.curve.setData(
            self._x,
            self._y,
            pen=pg.mkPen("k", width=2),
            symbol=None,
            connect="finite",
        )
        self._refresh_comparison_curve()

    def set_annotation_color(self, color: str) -> None:
        self.curve.setPen(pg.mkPen(str(color), width=2))

    def comparison_path(self) -> str:
        return self.edit_compare_path.text().strip()

    def comparison_enabled(self) -> bool:
        return bool(self.chk_compare_profile.isChecked())

    def _comparison_toggled(self, enabled: bool) -> None:
        self.edit_compare_path.setEnabled(bool(enabled))
        self.comparison_view.setVisible(
            bool(enabled) and self._comparison_y.size > 0
        )
        self.comparison_requested.emit()

    def _update_comparison_view(self) -> None:
        self.comparison_view.setGeometry(
            self.plot_widget.getViewBox().sceneBoundingRect()
        )
        self.comparison_view.linkedViewChanged(
            self.plot_widget.getViewBox(),
            self.comparison_view.XAxis,
        )

    def _refresh_comparison_curve(self) -> None:
        self.comparison_curve.setData(
            self._comparison_x,
            self._comparison_y,
            pen=pg.mkPen("#1976d2", width=2),
            symbol=None,
            connect="finite",
        )
        self.comparison_view.setVisible(
            self.comparison_enabled() and self._comparison_y.size > 0
        )
        self._update_comparison_view()

    def set_comparison_profile(
        self,
        distance_axis,
        profile,
        *,
        label: str = "Comparison",
    ) -> None:
        self._comparison_x = np.asarray(distance_axis, dtype=np.float64)
        self._comparison_y = np.asarray(profile, dtype=np.float64)
        self.plot_widget.getAxis("right").setLabel(str(label))
        self._refresh_comparison_curve()
        if self.chk_autoscale.isChecked():
            self.autoscale()

    def clear_comparison_profile(self) -> None:
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.comparison_curve.setData([], [])
        self.comparison_view.hide()
