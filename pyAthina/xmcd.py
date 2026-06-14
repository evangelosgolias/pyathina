from __future__ import annotations

import numpy as np
import xarray as xr
from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import shift as nd_shift

from pyAthina.models import ImageStack
from pyAthina.signals import PEEMSignals
from pyAthina.viewer import PEEMImageView


XMCD_COMBINATION_PAIRS_METADATA_KEY = "XMCDCombinationPairs"


class CompactDoubleSpinBox(QDoubleSpinBox):
    def textFromValue(self, value: float) -> str:
        return f"{float(value):.6f}".rstrip("0").rstrip(".")


def calculate_xmcd_stack(
    w1: ImageStack,
    w2: ImageStack,
    *,
    factor: float = 1.0,
    name: str = "xmcd",
) -> ImageStack:
    if w1.data.shape != w2.data.shape:
        raise ValueError("w1 and w2 must have identical dimensions.")
    first = np.asarray(w1.data, dtype=np.float64)
    second = float(factor) * np.asarray(w2.data, dtype=np.float64)
    denominator = first + second
    result = np.full(first.shape, np.nan, dtype=np.float64)
    np.divide(
        first - second,
        denominator,
        out=result,
        where=denominator != 0.0,
    )
    source = w1.data_array
    assert source is not None
    data_array = xr.DataArray(
        result,
        dims=("z", "y", "x"),
        coords={
            axis: source.coords[axis].copy(deep=True)
            for axis in ("z", "y", "x")
        },
        attrs={},
        name="xmcd",
    )
    return ImageStack.from_xarray(data_array, name=name)


def calculate_xmcd_combinations(
    source: ImageStack,
    *,
    name: str = "xmcdcomb3d",
) -> ImageStack:
    if source.n_images < 2:
        raise ValueError(
            "XMC(L)D combinations require an image stack with at least "
            "two layers."
        )
    pairs = [
        (first, second)
        for first in range(source.n_images)
        for second in range(first + 1, source.n_images)
    ]
    data = np.empty(
        (len(pairs), *source.data.shape[1:]),
        dtype=np.float64,
    )
    pair_metadata = []
    z_unit = source.axis_units("z")
    for output_layer, (first, second) in enumerate(pairs):
        w1 = np.asarray(source.data[first], dtype=np.float64)
        w2 = np.asarray(source.data[second], dtype=np.float64)
        denominator = w1 + w2
        layer = np.full(w1.shape, np.nan, dtype=np.float64)
        np.divide(
            w1 - w2,
            denominator,
            out=layer,
            where=denominator != 0.0,
        )
        data[output_layer] = layer
        pair_metadata.append(
            {
                "output_layer": int(output_layer),
                "source_layers": (int(first), int(second)),
                "z_values": (
                    float(source.z_value(first)),
                    float(source.z_value(second)),
                ),
                "z_units": z_unit,
            }
        )
    source_array = source.data_array
    assert source_array is not None
    data_array = xr.DataArray(
        data,
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                np.arange(len(pairs), dtype=np.float64),
                dims=("z",),
                attrs={
                    "long_name": "combination",
                    "units": "index",
                },
            ),
            "y": source_array.coords["y"].copy(deep=True),
            "x": source_array.coords["x"].copy(deep=True),
        },
        attrs={
            XMCD_COMBINATION_PAIRS_METADATA_KEY: pair_metadata,
        },
        name="xmcd",
    )
    return ImageStack.from_xarray(data_array, name=name)


class InteractiveXMCDWindow(QMainWindow):
    save_requested = pyqtSignal()
    closed = pyqtSignal()

    def __init__(
        self,
        w1: ImageStack,
        w2: ImageStack,
        *,
        w1_name: str,
        w2_name: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        if w1.n_images != 1 or w2.n_images != 1:
            raise ValueError("Interactive XMCD requires two single images.")
        if w1.data.shape != w2.data.shape:
            raise ValueError("w1 and w2 must have identical dimensions.")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Interactive XMCD: {w1_name}, {w2_name}")
        self.resize(950, 760)
        self._w1 = w1.copy(deep=True)
        self._w2_original = w2.copy(deep=True)
        self._w2_shifted = np.asarray(
            self._w2_original.data,
            dtype=np.float64,
        ).copy()
        self._drift_yx = [0.0, 0.0]
        self._result = calculate_xmcd_stack(
            self._w1,
            self._w2_original,
            name="iXMCD",
        )

        panel = QWidget()
        layout = QVBoxLayout(panel)
        controls = QHBoxLayout()
        self.btn_save = QPushButton("Save iXMC(L)D")
        self.btn_restore = QPushButton("Restore")
        controls.addWidget(self.btn_save)
        controls.addWidget(self.btn_restore)

        form = QFormLayout()
        self.spin_factor = CompactDoubleSpinBox()
        self.spin_factor.setDecimals(6)
        self.spin_factor.setRange(-1_000_000.0, 1_000_000.0)
        self.spin_factor.setSingleStep(0.01)
        self.spin_factor.setValue(1.0)
        self.spin_factor.setKeyboardTracking(False)
        self.spin_drift = CompactDoubleSpinBox()
        self.spin_drift.setDecimals(6)
        self.spin_drift.setRange(0.000001, 1_000_000.0)
        self.spin_drift.setSingleStep(0.1)
        self.spin_drift.setValue(1.0)
        self.spin_drift.setKeyboardTracking(False)
        form.addRow("Factor f", self.spin_factor)
        form.addRow("Drift (px)", self.spin_drift)
        controls.addLayout(form)
        controls.addStretch()

        self.btn_lock_hist = QPushButton("Lock hist")
        self.btn_lock_hist.setCheckable(True)
        self.btn_lock_hist_sigma = QPushButton("Lock hist µ±3σ")
        self.btn_lock_hist_sigma.setCheckable(True)
        self.btn_lock_hist_sigma.setChecked(True)
        self.histogram_mode_group = QButtonGroup(self)
        self.histogram_mode_group.setExclusive(True)
        self.histogram_mode_group.addButton(self.btn_lock_hist)
        self.histogram_mode_group.addButton(self.btn_lock_hist_sigma)
        controls.addWidget(self.btn_lock_hist)
        controls.addWidget(self.btn_lock_hist_sigma)

        self.signals = PEEMSignals()
        self.viewer = PEEMImageView(self.signals)
        note = QLabel(
            "Use the keyboard arrow keys to translate a private copy of w2. "
            "The Data Browser sources are never modified."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")

        layout.addLayout(controls)
        layout.addWidget(self.viewer, stretch=1)
        layout.addWidget(note)
        self.setCentralWidget(panel)

        self.btn_save.clicked.connect(self.save_requested)
        self.btn_restore.clicked.connect(self.restore)
        self.spin_factor.valueChanged.connect(self.recalculate)
        self.btn_lock_hist.clicked.connect(
            lambda: self._set_histogram_mode("locked")
        )
        self.btn_lock_hist_sigma.clicked.connect(
            lambda: self._set_histogram_mode("mean_sigma")
        )
        panel.installEventFilter(self)
        for child in panel.findChildren(QWidget):
            child.installEventFilter(self)
        self.recalculate()

    @property
    def drift_yx(self) -> tuple[float, float]:
        return float(self._drift_yx[0]), float(self._drift_yx[1])

    @property
    def factor(self) -> float:
        return float(self.spin_factor.value())

    def drift(self, direction_y: int, direction_x: int) -> None:
        step = float(self.spin_drift.value())
        self._drift_yx[0] += int(direction_y) * step
        self._drift_yx[1] += int(direction_x) * step
        self._w2_shifted = nd_shift(
            np.asarray(self._w2_original.data, dtype=np.float64),
            shift=(0.0, *self._drift_yx),
            order=1,
            mode="nearest",
            prefilter=False,
        )
        self.recalculate()

    def recalculate(self, *_args) -> None:
        shifted = self._w2_original.copy(deep=True)
        shifted.data_array.data = np.asarray(
            self._w2_shifted,
            dtype=np.float64,
        )
        shifted.data = np.asarray(shifted.data_array.data)
        self._result = calculate_xmcd_stack(
            self._w1,
            shifted,
            factor=self.factor,
            name="iXMCD",
        )
        self.viewer.set_image(
            self._result.data[0],
            x_coords=self._result.x_coords,
            y_coords=self._result.y_coords,
            axis_labels={
                "x": self._result.axis_label("x"),
                "y": self._result.axis_label("y"),
            },
            auto_levels=False,
            reset_view=self.viewer.current_image is None,
        )
        if self.btn_lock_hist_sigma.isChecked():
            self._set_histogram_mean_sigma()

    def _set_histogram_mode(self, mode: str) -> None:
        if mode == "mean_sigma":
            self.btn_lock_hist_sigma.setChecked(True)
            self._set_histogram_mean_sigma()
            return
        self.btn_lock_hist.setChecked(True)

    def _set_histogram_mean_sigma(self) -> None:
        values = np.asarray(self._result.data[0], dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return
        mean = float(np.mean(finite))
        sigma = float(np.std(finite))
        low = mean - 3.0 * sigma
        high = mean + 3.0 * sigma
        if high <= low:
            low = mean - 0.5
            high = mean + 0.5
        self.viewer.hist.setLevels(low, high)

    @staticmethod
    def _arrow_direction(key: int) -> tuple[int, int] | None:
        return {
            Qt.Key.Key_Up: (-1, 0),
            Qt.Key.Key_Down: (1, 0),
            Qt.Key.Key_Left: (0, -1),
            Qt.Key.Key_Right: (0, 1),
        }.get(key)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.KeyPress:
            direction = self._arrow_direction(event.key())
            if direction is not None:
                self.drift(*direction)
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        direction = self._arrow_direction(event.key())
        if direction is not None:
            self.drift(*direction)
            event.accept()
            return
        super().keyPressEvent(event)

    def restore(self) -> None:
        self._drift_yx = [0.0, 0.0]
        self._w2_shifted = np.asarray(
            self._w2_original.data,
            dtype=np.float64,
        ).copy()
        self.spin_factor.blockSignals(True)
        self.spin_drift.blockSignals(True)
        self.spin_factor.setValue(1.0)
        self.spin_drift.setValue(1.0)
        self.spin_factor.blockSignals(False)
        self.spin_drift.blockSignals(False)
        self.recalculate()

    def result_stack(self) -> ImageStack:
        return self._result.copy(deep=True)

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
