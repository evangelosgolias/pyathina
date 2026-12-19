"""The dialog of Data > Convert Angles to k… (the user's pick 2A of
2026-12-19): which axis is the energy, which the angles, and the numbers
the formula needs. The conversion is :mod:`pyathina.k_conversion`'s."""

from __future__ import annotations

import json

from PyQt6.QtWidgets import (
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

from pyathina.image_operations import ANGLE_UNITS
from pyathina.k_conversion import ENERGY_KINDS, KSettings
from pyathina.models import ImageStack
from pyathina.settings import app_settings
from pyathina.theme import tokens

SETTINGS_KEY = "k_conversion/last"


def _axis_text(stack: ImageStack, axis: str) -> str:
    name = str(stack.data_array.coords[axis].attrs.get("long_name", "") or "").strip()
    unit = stack.axis_units(axis)
    place = {"x": "x", "y": "y", "z": "layers"}[axis]
    described = f"{name} ({unit})" if name and unit else name or (f"({unit})" if unit else "")
    return f"{place}: {described}" if described else place


def _number(value: float, suffix: str, low: float, high: float, decimals: int = 2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(low, high)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setMinimumWidth(box.sizeHint().width() + 24)
    return box


class KConversionDialog(QDialog):
    """Asks what :class:`pyathina.k_conversion.KSettings` holds."""

    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.stack = stack
        self.setWindowTitle(f"Convert Angles to k — {stack.name}")
        # A single image has two axes; a stack three.
        self.axes = ("x", "y", "z") if stack.n_images > 1 else ("x", "y")

        def axis_box() -> QComboBox:
            box = QComboBox()
            for axis in self.axes:
                box.addItem(_axis_text(stack, axis), axis)
            return box

        self.cmb_energy, self.cmb_angle, self.cmb_second_axis = axis_box(), axis_box(), axis_box()
        self.cmb_kind = QComboBox()
        for key, text in ENERGY_KINDS.items():
            self.cmb_kind.addItem(text, key)
        self.spin_photon = _number(50.0, " eV", 0.0, 1e6)
        self.spin_work = _number(4.5, " eV", 0.0, 100.0)
        self.spin_zero = _number(0.0, "°", -89.99, 89.99)
        self.cmb_second = QComboBox()
        self.cmb_second.addItem("None", None)
        if len(self.axes) == 3:
            self.cmb_second.addItem("A second angle", "angle")
            self.cmb_second.addItem("The photon energy (kz)", "photon")
        self.spin_second_zero = _number(0.0, "°", -89.99, 89.99)
        self.spin_inner = _number(12.0, " eV", 0.0, 100.0, 1)
        self.spin_points = QSpinBox()
        self.spin_points.setRange(0, 100000)
        self.spin_points.setSpecialValueText("as the angles")
        self.spin_points.setMinimumWidth(self.spin_points.sizeHint().width() + 40)
        self.spin_points.setToolTip("How many points the k axis gets (the first: as many as there are angles)")

        def row(*widgets) -> QHBoxLayout:
            layout = QHBoxLayout()
            for widget in widgets:
                layout.addWidget(widget)
            layout.addStretch(1)
            return layout

        self.lbl_zero, self.lbl_second_zero = QLabel("normal emission at"), QLabel("normal emission at")
        self.lbl_inner = QLabel("inner potential")
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Energy axis", row(self.cmb_energy, self.cmb_kind))
        form.addRow("Photon energy", row(self.spin_photon))
        form.addRow("Work function", row(self.spin_work))
        form.addRow("Angle", row(self.cmb_angle, self.lbl_zero, self.spin_zero))
        form.addRow("Second axis", row(self.cmb_second))
        self.second_row = row(self.cmb_second_axis, self.lbl_second_zero, self.spin_second_zero, self.lbl_inner, self.spin_inner)
        self.lbl_second_axis = QLabel("Its axis")
        form.addRow(self.lbl_second_axis, self.second_row)
        form.addRow("Points along k", row(self.spin_points))
        self.lbl_result = QLabel("")
        form.addRow("Result", self.lbl_result)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(self.note.fontMetrics().lineSpacing() * 4 + 4)
        self.note.setStyleSheet(f"color: {tokens().muted};")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_convert = self.buttons.addButton("Convert", QDialogButtonBox.ButtonRole.AcceptRole)
        self.btn_convert.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer = QVBoxLayout(self)
        outer.addLayout(form)
        outer.addWidget(self.note)
        outer.addWidget(self.buttons)

        self._guess_axes()
        self._restore()
        for box in (self.cmb_energy, self.cmb_angle, self.cmb_second_axis, self.cmb_kind, self.cmb_second):
            box.currentIndexChanged.connect(lambda _index: self._changed())
        self._changed()

    # ------------------------------------------------------------- choices
    def _guess_axes(self) -> None:
        """The energy where an axis is in eV, the angle where one is in
        degrees or radians; else the layers and x."""
        units = {axis: self.stack.axis_units(axis).strip().casefold() for axis in self.axes}
        energy = next((axis for axis in reversed(self.axes) if units[axis] in ("ev", "mev", "kev")), self.axes[-1])
        angles = [axis for axis in self.axes if axis != energy and units[axis] in ANGLE_UNITS]
        others = [axis for axis in self.axes if axis != energy]
        self.cmb_energy.setCurrentIndex(self.cmb_energy.findData(energy))
        self.cmb_angle.setCurrentIndex(self.cmb_angle.findData((angles or others)[0]))
        if len(self.axes) == 3:
            rest = next(axis for axis in self.axes if axis not in (energy, self.cmb_angle.currentData()))
            self.cmb_second_axis.setCurrentIndex(self.cmb_second_axis.findData(rest))

    def settings(self) -> KSettings:
        second = self.cmb_second.currentData()
        return KSettings(
            energy_axis=str(self.cmb_energy.currentData()),
            angle_axis=str(self.cmb_angle.currentData()),
            energy_kind=str(self.cmb_kind.currentData()),
            photon_energy=float(self.spin_photon.value()),
            work_function=float(self.spin_work.value()),
            angle_zero=float(self.spin_zero.value()),
            second=second,
            second_axis=str(self.cmb_second_axis.currentData()) if second else None,
            second_zero=float(self.spin_second_zero.value()),
            inner_potential=float(self.spin_inner.value()),
            points=int(self.spin_points.value()) or None,
        )

    def result_name(self) -> str:
        return f"{self.stack.name}_k"

    def _changed(self) -> None:
        second = self.cmb_second.currentData()
        kinetic = self.cmb_kind.currentData() == "kinetic"
        # The photon energy: not asked of kinetic energies, nor when it is an axis.
        self.spin_photon.setEnabled(not kinetic and second != "photon")
        self.spin_work.setEnabled(not kinetic)
        for widget, shown in (
            (self.cmb_second_axis, bool(second)), (self.lbl_second_axis, bool(second)),
            (self.lbl_second_zero, second == "angle"), (self.spin_second_zero, second == "angle"),
            (self.lbl_inner, second == "photon"), (self.spin_inner, second == "photon"),
        ):
            widget.setVisible(shown)
        self.lbl_result.setText(f"New dataset ({self.result_name()})")
        formula = {
            None: "k = 0.5123 Å⁻¹ · √(Ekin / eV) · sin α.",
            "angle": "k₁ = 0.5123 Å⁻¹ · √Ekin · sin α · cos β and k₂ = 0.5123 Å⁻¹ · √Ekin · sin β, "
            "with α along the slit and β the tilt across it.",
            "photon": "k∥ = 0.5123 Å⁻¹ · √Ekin · sin α and kz = 0.5123 Å⁻¹ · √(Ekin cos² α + V₀); "
            "needs binding energies or E − E_F.",
        }[second]
        self.note.setText(
            formula + " Angles count from normal emission. Each k is looked up between the measured "
            "values linearly; outside them the result is empty. Intensities are not rescaled."
        )

    # ------------------------------------------------------------ remember
    def _restore(self) -> None:
        try:
            last = json.loads(str(app_settings().value(SETTINGS_KEY, "") or "{}"))
        except ValueError:
            last = {}
        if not isinstance(last, dict):
            return
        index = self.cmb_kind.findData(last.get("energy_kind"))
        if index >= 0:
            self.cmb_kind.setCurrentIndex(index)
        for box, key in (
            (self.spin_photon, "photon_energy"), (self.spin_work, "work_function"), (self.spin_zero, "angle_zero"),
            (self.spin_second_zero, "second_zero"), (self.spin_inner, "inner_potential"),
        ):
            if isinstance(last.get(key), (int, float)):
                box.setValue(float(last[key]))

    def accept(self) -> None:
        settings = self.settings()
        app_settings().setValue(
            SETTINGS_KEY,
            json.dumps(
                {
                    "energy_kind": settings.energy_kind, "photon_energy": settings.photon_energy,
                    "work_function": settings.work_function, "angle_zero": settings.angle_zero,
                    "second_zero": settings.second_zero, "inner_potential": settings.inner_potential,
                }
            ),
        )
        super().accept()
