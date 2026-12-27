"""Dialogs of complex data: Extract to dataset… (real datasets from a
complex one), Combine as complex… (a complex dataset from two real ones)
and Remove phase ramp…. The numbers are in :mod:`pyathina.complex_data`."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.formatting import same_unit
from pyathina.plain_text import plain_label


class ExtractComplexDialog(QDialog):
    """Which parts of a complex dataset to make real datasets of."""

    def __init__(
        self,
        name: str,
        *,
        selected=("magnitude",),
        degrees: bool = False,
        unwrap: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Extract to dataset - {name}")
        layout = QVBoxLayout(self)
        intro = plain_label(
            f"Make real datasets of {name}: one for each part ticked, with "
            "the same axes. The complex dataset stays as it is."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self._boxes: dict[str, QCheckBox] = {}
        for part in complex_data.COMPONENTS:
            box = QCheckBox(complex_data.COMPONENT_TEXT[part])
            box.setChecked(part in selected)
            box.toggled.connect(self._update)
            self._boxes[part] = box
            layout.addWidget(box)
        phase_options = QWidget()
        options = QHBoxLayout(phase_options)
        options.setContentsMargins(22, 0, 0, 0)
        self.chk_degrees = QCheckBox("in degrees")
        self.chk_degrees.setChecked(bool(degrees))
        self.chk_degrees.setToolTip("−180…180° instead of −π…π rad.")
        self.chk_unwrap = QCheckBox("unwrapped")
        self.chk_unwrap.setChecked(bool(unwrap))
        self.chk_unwrap.setToolTip(
            "Without the 2π jumps within each image (scikit-image unwrap_phase)."
        )
        options.addWidget(self.chk_degrees)
        options.addWidget(self.chk_unwrap)
        options.addStretch()
        layout.addWidget(phase_options)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Extract")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._update()

    def _update(self, *_args) -> None:
        phase = self._boxes["phase"].isChecked()
        self.chk_degrees.setEnabled(phase)
        self.chk_unwrap.setEnabled(phase)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            bool(self.parts())
        )

    def parts(self) -> list[str]:
        return [part for part, box in self._boxes.items() if box.isChecked()]

    def degrees(self) -> bool:
        return self.chk_degrees.isChecked()

    def unwrap(self) -> bool:
        return self.chk_unwrap.isChecked()

    def set_parts(self, parts) -> None:
        for part, box in self._boxes.items():
            box.setChecked(part in parts)


class CombineComplexDialog(QDialog):
    """Two real datasets as one complex dataset: which is which, and how
    they are read."""

    def __init__(self, items, parent=None, *, names: list[str] | None = None) -> None:
        """``names``: what the lists show for ``items``, their own names else."""
        super().__init__(parent)
        self.setWindowTitle("Combine as complex")
        self._items = list(items)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Make a complex dataset of two real datasets of the same pixels. "
            "It takes the axes and metadata of the first."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        modes = QWidget()
        mode_layout = QVBoxLayout(modes)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        self._mode_group = QButtonGroup(self)
        self._mode_buttons: dict[str, QRadioButton] = {}
        for mode in complex_data.COMBINE_MODES:
            button = QRadioButton(complex_data.COMBINE_MODE_TEXT[mode])
            self._mode_group.addButton(button)
            self._mode_buttons[mode] = button
            mode_layout.addWidget(button)
            button.toggled.connect(self._update)
        layout.addWidget(modes)

        form = QFormLayout()
        self.cmb_first = QComboBox()
        self.cmb_second = QComboBox()
        for combo in (self.cmb_first, self.cmb_second):
            for item, name in zip(self._items, names or [item.name for item in self._items]):
                combo.addItem(name, item.item_id)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(24)
        if len(self._items) > 1:
            self.cmb_second.setCurrentIndex(1)
        self.lbl_first = QLabel()
        self.lbl_second = QLabel()
        form.addRow(self.lbl_first, self.cmb_first)
        form.addRow(self.lbl_second, self.cmb_second)
        self.cmb_phase_units = QComboBox()
        self.cmb_phase_units.addItem("radians", False)
        self.cmb_phase_units.addItem("degrees", True)
        self.lbl_phase_units = QLabel("Phase in")
        form.addRow(self.lbl_phase_units, self.cmb_phase_units)
        self.edit_name = QLineEdit()
        form.addRow("Name", self.edit_name)
        layout.addLayout(form)
        for combo in (self.cmb_first, self.cmb_second):
            combo.currentIndexChanged.connect(self._update_name)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Combine")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._guess_mode()
        self._update()
        self._update_name()

    def _guess_mode(self) -> None:
        """The parts as Extract marked them; a dataset without a mark is a
        phase when it is named so (an object can be called phase plate).
        Degrees when the phase's units say so; else real and imaginary."""
        mode = "real_imaginary"
        attributes = [item.stack.data_array.attrs if item.stack is not None else {} for item in self._items]
        records = [attrs.get(complex_data.COMPLEX_METADATA_KEY) for attrs in attributes]
        parts = [str(record.get("part") or "") if isinstance(record, dict) else "" for record in records]
        named = [
            index for index, item in enumerate(self._items)
            if not parts[index] and "phase" in str(item.name).lower()
        ]
        second = None
        if "phase" in parts or named:
            mode = "magnitude_phase"
            second = parts.index("phase") if "phase" in parts else named[0]
            units = str(attributes[second].get("units", "") or "").casefold()
            self.cmb_phase_units.setCurrentIndex(1 if same_unit(units, "°") else 0)
        elif "imaginary" in parts:
            second = parts.index("imaginary")
        elif "real" in parts and len(parts) == 2:
            second = 1 - parts.index("real")
        if second is not None:
            self.cmb_second.setCurrentIndex(second)
            self.cmb_first.setCurrentIndex(1 - second if len(self._items) == 2 else 0)
        self._mode_buttons[mode].setChecked(True)

    def _update(self, *_args) -> None:
        polar = self.mode() == "magnitude_phase"
        self.lbl_first.setText("Magnitude" if polar else "Real part")
        self.lbl_second.setText("Phase" if polar else "Imaginary part")
        self.cmb_phase_units.setEnabled(polar)
        self.lbl_phase_units.setEnabled(polar)

    def _update_name(self, *_args) -> None:
        # By index: the lists can show a folder after the name.
        first, second = (
            str(self._items[combo.currentIndex()].name) for combo in (self.cmb_first, self.cmb_second)
        )
        self.edit_name.setText(complex_data.combined_name(first, second))

    def mode(self) -> str:
        for mode, button in self._mode_buttons.items():
            if button.isChecked():
                return mode
        return complex_data.COMBINE_MODES[0]

    def item_ids(self) -> tuple[str, str]:
        return str(self.cmb_first.currentData()), str(self.cmb_second.currentData())

    def degrees(self) -> bool:
        return bool(self.cmb_phase_units.currentData())

    def name(self) -> str:
        return self.edit_name.text().strip()


class PhaseRampDialog(QDialog):
    """How to remove the phase ramp of a complex dataset."""

    def __init__(self, name: str, *, roi_available: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Remove phase ramp - {name}")
        layout = QVBoxLayout(self)
        intro = plain_label(
            f"Multiply {name} by e^(−iφ), φ the phase ramp a·x + b·y + c "
            "fitted to each layer, so that its phase is flat around 0. The "
            "magnitudes stay as they are."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.rad_plane = QRadioButton("The phase ramp and offset")
        self.rad_offset = QRadioButton("The phase offset only")
        self.rad_plane.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.rad_plane)
        group.addButton(self.rad_offset)
        layout.addWidget(self.rad_plane)
        layout.addWidget(self.rad_offset)
        self.chk_roi = QCheckBox("Fit on the ROI only (an empty area)")
        self.chk_roi.setEnabled(bool(roi_available))
        self.chk_roi.setToolTip(
            "Fit the ramp to the pixels inside the rectangular ROI, such as "
            "an area without sample; it is removed from the whole image."
            if roi_available
            else "Draw a rectangular ROI first to fit on it."
        )
        self.chk_weighted = QCheckBox("Weight by magnitude")
        self.chk_weighted.setChecked(True)
        self.chk_weighted.setToolTip(
            "Pixels count with their magnitude, so weak, noisy pixels count less."
        )
        self.chk_all_layers = QCheckBox("All layers (each fitted on its own)")
        self.chk_all_layers.setChecked(True)
        for box in (self.chk_roi, self.chk_weighted, self.chk_all_layers):
            layout.addWidget(box)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Remove")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def plane(self) -> bool:
        return self.rad_plane.isChecked()

    def use_roi(self) -> bool:
        return self.chk_roi.isEnabled() and self.chk_roi.isChecked()

    def weighted(self) -> bool:
        return self.chk_weighted.isChecked()

    def all_layers(self) -> bool:
        return self.chk_all_layers.isChecked()
