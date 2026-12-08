"""Dialogs of complex data: Extract to dataset… (real datasets from a
complex one) and Combine as complex… (a complex dataset from two real
ones). The numbers are in :mod:`pyathina.complex_data`."""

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
        intro = QLabel(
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

    def __init__(self, items, parent=None) -> None:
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
            for item in self._items:
                combo.addItem(item.name, item.item_id)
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
        """Magnitude and phase when a dataset is named or marked as a phase,
        with degrees when its units say so; else real and imaginary."""
        mode = "real_imaginary"
        for index, item in enumerate(self._items):
            attrs = item.stack.data_array.attrs if item.stack is not None else {}
            record = attrs.get(complex_data.COMPLEX_METADATA_KEY)
            is_phase = (
                isinstance(record, dict) and record.get("part") == "phase"
            ) or "phase" in str(item.name).lower()
            if is_phase:
                mode = "magnitude_phase"
                self.cmb_second.setCurrentIndex(index)
                self.cmb_first.setCurrentIndex(1 - index if len(self._items) == 2 else 0)
                units = str(attrs.get("units", "") or "")
                self.cmb_phase_units.setCurrentIndex(1 if units in {"°", "deg", "degrees"} else 0)
                break
        self._mode_buttons[mode].setChecked(True)

    def _update(self, *_args) -> None:
        polar = self.mode() == "magnitude_phase"
        self.lbl_first.setText("Magnitude" if polar else "Real part")
        self.lbl_second.setText("Phase" if polar else "Imaginary part")
        self.cmb_phase_units.setEnabled(polar)
        self.lbl_phase_units.setEnabled(polar)

    def _update_name(self, *_args) -> None:
        first, second = self.cmb_first.currentText(), self.cmb_second.currentText()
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
