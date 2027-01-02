"""The dialog of Image > Filters > Second Derivative… (the user's pick
1A of 2026-12-19): method, axes, smoothing, with a preview of one plane.
The numbers are :mod:`pyathina.band_sharpen`'s."""

from __future__ import annotations

import json

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)

from pyathina.band_sharpen import METHODS, PAIRS, NothingToScale, largest_squared_slope, preview_plane, sharpen_array
from pyathina.models import ImageStack
from pyathina.plain_text import plain_label
from pyathina.settings import app_settings, kept_or_usual
from pyathina.theme import apply_plot_theme, tokens
from pyathina.viewer import VisibleHistogramImageItem, contrast_levels

SETTINGS_KEY = "band_sharpen/last"
SUFFIX = {"second": "d2", "curvature": "curv", "curvature2d": "curv2d", "laplacian": "lap"}


def _axis_name(stack: ImageStack, axis: str) -> str:
    name = str(stack.data_array.coords[axis].attrs.get("long_name", "") or "").strip()
    return name or ("layers" if axis == "z" else axis)


def _axis_label(stack: ImageStack, axis: str) -> str:
    unit = stack.axis_units(axis)
    name = _axis_name(stack, axis)
    return f"{name} ({unit})" if unit else name


class SharpenDialog(QDialog):
    """What to compute, and of which dataset it becomes."""

    def __init__(self, stack: ImageStack, layer: int = 0, *, in_place_ok: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.stack = stack
        self.layer = int(layer)
        self.setWindowTitle(f"Second Derivative and Curvature — {stack.name}")
        self.cmb_method = QComboBox()
        for key, (text, _count) in METHODS.items():
            self.cmb_method.addItem(text, key)
        self.cmb_along = QComboBox()
        self.spin_width = QSpinBox()
        self.spin_width.setRange(1, 999)
        self.spin_width.setSuffix(" px")
        self.spin_width.setToolTip("A box mean of this many pixels, along the axes of the method (1: none)")
        self.spin_times = QSpinBox()
        self.spin_times.setRange(1, 50)
        self.spin_times.setSuffix(" times")
        self.spin_times.setToolTip("How often the box runs: twice or more comes near a Gaussian")
        for box in (self.spin_width, self.spin_times):
            box.setMinimumWidth(box.sizeHint().width() + 24)
        self.spin_factor = QDoubleSpinBox()
        self.spin_factor.setDecimals(4)
        self.spin_factor.setRange(0.0001, 1000.0)
        self.spin_factor.setSingleStep(0.01)
        self.spin_factor.setValue(0.05)
        self.spin_factor.setMinimumWidth(self.spin_factor.sizeHint().width() + 24)
        self.spin_factor.setToolTip(
            "C0 = this factor × the largest squared slope. Small: sharp lines, more noise;\n"
            "large: comes near the second derivative"
        )
        self.chk_bright = QCheckBox("Bands bright (the result times −1)")
        self.chk_bright.setChecked(True)
        self.cmb_result = QComboBox()
        self.cmb_result.addItem("", "new")
        if in_place_ok:
            self.cmb_result.addItem("This dataset, with a backup", "replace")
        smoothing = QHBoxLayout()
        smoothing.addWidget(self.spin_width)
        smoothing.addWidget(QLabel("×"))
        smoothing.addWidget(self.spin_times)
        smoothing.addStretch(1)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Method", self.cmb_method)
        form.addRow("Along", self.cmb_along)
        form.addRow("Smooth first (box)", smoothing)
        form.addRow("Curvature factor", self.spin_factor)
        form.addRow("", self.chk_bright)
        form.addRow("Result", self.cmb_result)
        self.note = plain_label("")
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(self.note.fontMetrics().lineSpacing() * 3 + 4)  # room kept: rows above stay
        self.note.setStyleSheet(f"color: {tokens().muted};")

        self.graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.graphics)
        self.graphics.setFixedSize(320, 280)
        self.plot = self.graphics.addPlot()
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        # Rows are the vertical axis: pyqtgraph's own order drew the plane
        # with its axes exchanged. Pixels at their coordinates (set_axes): an
        # energy in finer steps near E_F drew its bands at other energies.
        self.image = VisibleHistogramImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.chk_preview = QCheckBox("Preview")
        self.chk_preview.setChecked(True)
        self.lbl_preview = plain_label("")
        self.lbl_preview.setStyleSheet(f"color: {tokens().muted};")

        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.note)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.graphics)
        under = QHBoxLayout()
        under.addWidget(self.chk_preview)
        under.addWidget(self.lbl_preview, 1)
        right.addLayout(under)
        top = QHBoxLayout()
        top.addLayout(left, 1)
        top.addLayout(right)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_apply = self.buttons.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer = QVBoxLayout(self)
        outer.addLayout(top)
        outer.addWidget(self.buttons)
        # In the dialog now: set before, Qt made Cancel the default, and
        # Return closed the dialog with nothing done.
        self.btn_apply.setDefault(True)
        self.setMinimumWidth(max(800, outer.minimumSize().width()))  # the result's name shows whole

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self.update_preview)
        # largest_squared_slope and its remarks, per axes and smoothing
        self._slopes: dict[tuple, tuple[float, list[str]]] = {}
        self._restore()
        self._fill_axes()
        self.cmb_method.currentIndexChanged.connect(lambda _index: (self._fill_axes(), self._changed()))
        for signal in (
            self.cmb_along.currentIndexChanged, self.spin_width.valueChanged, self.spin_times.valueChanged,
            self.spin_factor.valueChanged, self.chk_bright.toggled, self.chk_preview.toggled,
        ):
            signal.connect(lambda *_args: self._changed())
        self._changed()

    # ------------------------------------------------------------- choices
    def method(self) -> str:
        return str(self.cmb_method.currentData())

    def axes(self) -> tuple[str, ...]:
        return tuple(self.cmb_along.currentData() or ())

    def settings(self) -> dict:
        return {
            "method": self.method(),
            "axes": list(self.axes()),
            "width": int(self.spin_width.value()),
            "times": int(self.spin_times.value()),
            "factor": float(self.spin_factor.value()),
            "negate": bool(self.chk_bright.isChecked()),
        }

    def replaces(self) -> bool:
        return self.cmb_result.currentData() == "replace"

    def result_name(self) -> str:
        return f"{self.stack.name}_{SUFFIX[self.method()]}"

    def _fill_axes(self) -> None:
        """The axes a method can take: each axis, or each pair of them
        (those through the layers only of a stack)."""
        wanted = self.axes()
        count = METHODS[self.method()][1]
        layers = self.stack.n_images > 1
        self.cmb_along.blockSignals(True)
        self.cmb_along.clear()
        if count == 1:
            for axis in ("x", "y", "z"):
                if axis == "z" and not layers:
                    continue
                name = _axis_name(self.stack, axis)
                text = name if axis != "z" or name == "layers" else f"{name} (layers)"
                self.cmb_along.addItem(text, (axis,))
        else:
            for pair in PAIRS:
                if "z" in pair and not layers:
                    continue
                text = " and ".join(_axis_name(self.stack, axis) for axis in pair)
                self.cmb_along.addItem(text + (" (each layer)" if "z" not in pair and layers else ""), pair)
        self.cmb_along.setCurrentIndex(max(0, self._index_of(wanted)))
        self.cmb_along.blockSignals(False)

    def _index_of(self, axes) -> int:
        for index in range(self.cmb_along.count()):
            if tuple(self.cmb_along.itemData(index)) == tuple(axes):
                return index
        return -1

    def _changed(self) -> None:
        method = self.method()
        self.spin_factor.setEnabled(method.startswith("curvature"))
        self.cmb_result.setItemText(0, f"New dataset ({self.result_name()})")
        self._about = (
            {
                "second": "The second derivative along the axis, in the axis' own units.",
                "curvature": "C = f″ / (C₀ + f′²)^1.5, with C₀ = factor × the largest f′² (Zhang et al., 2011).",
                "curvature2d": "The 2D curvature of Zhang et al. (2011), both axes weighing alike: "
                "derivatives per pixel, C₀ = factor × the largest squared slope.",
                "laplacian": "The sum of the two second derivatives, each per pixel.",
            }[method]
        )
        self._show_note([])
        self._timer.start()

    def _show_note(self, remarks: list[str]) -> None:
        """What the method does, and what stands against its result."""
        self.note.setText(" ".join([*remarks, self._about]))
        self.note.setStyleSheet(f"color: {tokens().warning if remarks else tokens().muted};")

    # ------------------------------------------------------------- preview
    def update_preview(self) -> None:
        if not self.chk_preview.isChecked():
            self.image.clear()
            self.lbl_preview.setText("")
            return
        axes = self.axes()
        plane, across, up, where = preview_plane(self.stack, axes, self.layer)
        place = {"x": 1, "y": 0, "z": 0}
        if up == "z":
            place = {across: 1, "z": 0}
        try:
            values = np.abs(plane) if np.iscomplexobj(plane) else plane
            settings = self.settings()
            c0, remarks = None, []
            if "z" in axes and settings["method"].startswith("curvature"):
                # The result takes C₀ over the whole dataset here: with the
                # plane's own the preview's lines could have another width.
                key = (axes, settings["width"], settings["times"])
                if key not in self._slopes:
                    said: list[str] = []
                    self._slopes[key] = largest_squared_slope(
                        self.stack, axes, width=settings["width"], times=settings["times"], remarks=said
                    ), said
                slope, remarks = self._slopes[key]
                c0 = float(settings["factor"]) * slope
                remarks = list(remarks)  # (the plane adds its own)
            result = sharpen_array(
                values,
                settings["method"],
                tuple(place[axis] for axis in axes),
                coords=tuple(getattr(self.stack, f"{axis}_coords") for axis in axes),
                width=settings["width"], times=settings["times"], factor=settings["factor"], negate=settings["negate"],
                c0=c0, remarks=remarks,
            )
        except ValueError as exc:
            self.image.clear()
            self.lbl_preview.setText(str(exc))
            # (An empty layer is no reason: the others may have something, and the calculation says if none has.)
            self.btn_apply.setEnabled(isinstance(exc, NothingToScale))
            return
        self.btn_apply.setEnabled(True)
        self._show_note(remarks)
        finite = result[np.isfinite(result)]
        levels = contrast_levels(finite, mean_sigma=True) if finite.size else (0.0, 1.0)
        self.image.setImage(result, autoLevels=False, levels=levels)
        horizontal, vertical = self.stack.axis_edges(across), self.stack.axis_edges(up)
        self.image.setRect(
            QRectF(float(horizontal[0]), float(vertical[0]), float(horizontal[-1] - horizontal[0]), float(vertical[-1] - vertical[0]))
        )
        self.image.set_axes(getattr(self.stack, f"{across}_coords"), getattr(self.stack, f"{up}_coords"))
        self.plot.setLabel("bottom", _axis_label(self.stack, across))
        self.plot.setLabel("left", _axis_label(self.stack, up))
        # Layers as the image window has them, an energy upwards.
        self.plot.getViewBox().invertY(up == "y")
        self.plot.autoRange(padding=0)
        (axis, index), = where.items()
        self.lbl_preview.setText(f"{_axis_name(self.stack, axis)} {index}" if axis != "z" else f"layer {index}")

    # ------------------------------------------------------------ remember
    def _restore(self) -> None:
        try:
            last = json.loads(str(app_settings().value(SETTINGS_KEY, "") or "{}"))
        except ValueError:
            last = {}
        if not isinstance(last, dict):
            return
        index = self.cmb_method.findData(last.get("method"))
        if index >= 0:
            self.cmb_method.setCurrentIndex(index)
        for box, key in ((self.spin_width, "width"), (self.spin_times, "times"), (self.spin_factor, "factor")):
            box.setValue(kept_or_usual(last.get(key), box.value()))
        self.chk_bright.setChecked(kept_or_usual(last.get("negate"), True))
        self._fill_axes()
        index = self._index_of(tuple(kept_or_usual(last.get("axes"), [])))
        if index >= 0:
            self.cmb_along.setCurrentIndex(index)

    def accept(self) -> None:
        app_settings().setValue(SETTINGS_KEY, json.dumps(self.settings()))
        super().accept()
