"""The dialog of Edit > Scaling, Angles to k > Convert Angles to k… (the user's pick 2A of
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

from pyathina.energy_calibration import energy_axis_kind, from_fermi_level
from pyathina.image_operations import ANGLE_UNITS
from pyathina.k_conversion import ENERGY_KINDS, KSettings, energy_values, k_extent
from pyathina.models import ImageStack
from pyathina.plain_text import plain_label
from pyathina.settings import app_settings
from pyathina.theme import tokens

SETTINGS_KEY = "k_conversion/last"


def _axis_text(stack: ImageStack, axis: str) -> str:
    name = str(stack.data_array.coords[axis].attrs.get("long_name", "") or "").strip()
    unit = stack.axis_units(axis)
    place = {"x": "x", "y": "y", "z": "layers"}[axis]
    described = f"{name} ({unit})" if name and unit else name or (f"({unit})" if unit else "")
    return f"{place}: {described}" if described else place


def named_energy_kind(name: str) -> str | None:
    """The kind of energies (a key of ENERGY_KINDS) that the name of an axis
    says it has: "Kinetic energy", "Binding energy" or "E − E_F"."""
    if from_fermi_level(name):
        return "fermi"
    kind = energy_axis_kind(name)
    return kind if kind in ENERGY_KINDS else None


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
            self.cmb_second.addItem("A second angle: the sample tilted", "tilt")
            self.cmb_second.addItem("A second angle: the deflector (DA30 map)", "deflector")
            self.cmb_second.addItem("The photon energy (kz)", "photon")
        self.cmb_second.setToolTip(
            "Tilted: a manipulator scan about the slit's direction.\n"
            "Deflector: the analyser steers the electrons (Scienta DA30 ThetaY maps);\n"
            "the two differ by a few percent at 15° and more."
        )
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
        self.lbl_result = plain_label("")
        form.addRow("Result", self.lbl_result)
        # What the conversion reads and gives: a wrong axis or unit shows here.
        self.lbl_reads = plain_label("")
        self.lbl_reads.setWordWrap(True)
        self.lbl_reads.setMinimumHeight(self.lbl_reads.fontMetrics().lineSpacing() * 3 + 4)
        form.addRow("It reads", self.lbl_reads)
        self.note = plain_label("")
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(self.note.fontMetrics().lineSpacing() * 4 + 4)
        self.note.setStyleSheet(f"color: {tokens().muted};")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_convert = self.buttons.addButton("Convert", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer = QVBoxLayout(self)
        outer.addLayout(form)
        outer.addWidget(self.note)
        outer.addWidget(self.buttons)
        # In the dialog now: set before, Qt made Cancel the default, and
        # Return closed the dialog with nothing done.
        self.btn_convert.setDefault(True)

        self._guess_axes()
        self._restore()
        self._kind_by_name()
        # Before the others: they show what the new choices read.
        self.cmb_energy.currentIndexChanged.connect(lambda _index: self._kind_by_name())
        for box in (self.cmb_energy, self.cmb_angle, self.cmb_second_axis, self.cmb_kind, self.cmb_second):
            box.currentIndexChanged.connect(lambda _index: self._changed())
        for box in (self.spin_photon, self.spin_work, self.spin_zero, self.spin_second_zero):
            box.valueChanged.connect(lambda _value: self._show_reads())
        self._changed()

    # ------------------------------------------------------------- choices
    def _guess_axes(self) -> None:
        """The energy where an axis is in eV (the electrons' where one names
        photon energies, as of a kz scan), the angle where one is in degrees
        or radians; else the layers and x."""
        units = {axis: self.stack.axis_units(axis).strip().casefold() for axis in self.axes}
        in_ev = [axis for axis in reversed(self.axes) if units[axis] in ("ev", "mev", "kev")]
        electrons = [axis for axis in in_ev if energy_axis_kind(self._name_of(axis)) != "xas"]
        energy = (electrons or in_ev or [self.axes[-1]])[0]
        angles = [axis for axis in self.axes if axis != energy and units[axis] in ANGLE_UNITS]
        others = [axis for axis in self.axes if axis != energy]
        self.cmb_energy.setCurrentIndex(self.cmb_energy.findData(energy))
        self.cmb_angle.setCurrentIndex(self.cmb_angle.findData((angles or others)[0]))
        if len(self.axes) == 3:
            rest = next(axis for axis in self.axes if axis not in (energy, self.cmb_angle.currentData()))
            self.cmb_second_axis.setCurrentIndex(self.cmb_second_axis.findData(rest))

    def _name_of(self, axis: str) -> str:
        return str(self.stack.data_array.coords[axis].attrs.get("long_name", "") or "")

    def _kind_by_name(self) -> None:
        """The kind of energies the name of the energy axis says, over the
        one chosen last: after a map in binding energies, one against E − E_F
        was read as binding energies too, 2·|E − E_F| off in Ekin."""
        kind = named_energy_kind(self._name_of(str(self.cmb_energy.currentData())))
        if kind is not None:
            self.cmb_kind.setCurrentIndex(self.cmb_kind.findData(kind))

    def settings(self) -> KSettings:
        choice = self.cmb_second.currentData()
        second = "angle" if choice in ("tilt", "deflector") else choice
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
            geometry=choice if choice in ("tilt", "deflector") else "tilt",
            points=int(self.spin_points.value()) or None,
        )

    def result_name(self) -> str:
        return f"{self.stack.name}_k"

    def _changed(self) -> None:
        choice = self.cmb_second.currentData()
        second = "angle" if choice in ("tilt", "deflector") else choice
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
            "tilt": "k₁ = 0.5123 Å⁻¹ · √Ekin · sin α and k₂ = 0.5123 Å⁻¹ · √Ekin · cos α · sin β, "
            "with α along the slit and β the tilt about the slit's direction.",
            "deflector": "k₁ = 0.5123 Å⁻¹ · √Ekin · α · sinc η and k₂ = 0.5123 Å⁻¹ · √Ekin · β · sinc η, "
            "η = √(α² + β²), with α along the slit and β the deflection (Ishida and Shin, 2018).",
            "photon": "k∥ = 0.5123 Å⁻¹ · √Ekin · sin α and kz = 0.5123 Å⁻¹ · √(Ekin cos² α + V₀); "
            "needs binding energies or E − E_F.",
        }[choice]
        self._show_reads()
        self.note.setText(
            formula + " Angles count from normal emission. Each k is looked up between the measured "
            "values linearly; outside them the result is empty. Intensities are not rescaled."
        )

    def _show_reads(self) -> None:
        """The angles and energies the choices read, and the k they give;
        in the warning colour when they look like something else than
        angles in degrees."""
        settings = self.settings()
        doubts = []
        try:
            if len({settings.energy_axis, settings.angle_axis, settings.second_axis}) < (3 if settings.second else 2):
                raise ValueError("The energy and the angles need an axis each.")
            extent = k_extent(self.stack, settings)
        except ValueError as exc:
            self.lbl_reads.setText(str(exc))
            self.lbl_reads.setStyleSheet(f"color: {tokens().danger};")
            self.btn_convert.setEnabled(False)
            return
        self.btn_convert.setEnabled(True)
        unit = self.stack.axis_units(settings.angle_axis).strip()
        low, high = extent["angles_deg"]
        if unit.casefold() not in ANGLE_UNITS:
            doubts.append(f"the angle axis has the unit '{unit}'" if unit else "the angle axis has no unit")
            doubts.append("its numbers are read as degrees")
        if high - low < 5.0:
            doubts.append(f"the angles span only {high - low:.3g}°")
        if settings.second == "angle":
            other = self.stack.axis_units(settings.second_axis).strip()
            if other.casefold() not in ANGLE_UNITS:
                doubts.append(
                    f"the second angle's axis has the unit '{other}'" if other else "the second angle's axis has no unit"
                )
        if settings.energy_kind != "kinetic":
            energy = energy_values(self.stack, settings.energy_axis)
            above = -energy if settings.energy_kind == "binding" else energy
            # (A window around the Fermi level reaches about as far above it as below.)
            if above.max() > -2.0 * above.min():
                doubts.append("most energies are above the Fermi level: are they counted the other way?")
        e_low, e_high = extent["kinetic_eV"]
        k_low, k_high = extent["k"]
        text = (
            f"angles {low:.4g}° to {high:.4g}° from normal emission, kinetic energies "
            f"{e_low:.5g} to {e_high:.5g} eV: k from {k_low:.3g} to {k_high:.3g} 1/Å."
        )
        if doubts:
            text += " Check: " + "; ".join(doubts) + ("" if doubts[-1].endswith("?") else ".")
        self.lbl_reads.setText(text)
        self.lbl_reads.setStyleSheet(f"color: {tokens().danger if doubts else tokens().text};")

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
