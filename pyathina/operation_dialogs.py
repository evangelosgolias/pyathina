"""The dialogs of the dataset operations: scaling, binning, resampling,
background removal, flatten background, image filters, edge detection,
threshold, domain segmentation, combining 4D chunks, the XMCD source
images and the XMLD fit.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.experiment import ExperimentItem
from pyathina.image_operations import (
    ANGLE_UNITS,
    RADIAN_UNITS,
    angle_period,
    interpolation_for,
    is_angle_map,
    is_xmld_k2_map,
    period_text,
)
from pyathina.formatting import compact_number, plain_number, typed_list
from pyathina.models import ImageStack
from pyathina.plain_text import plain_label
from pyathina.preferences import Preferences
from pyathina.qt_signals import signals_blocked
from pyathina.settings import app_settings
from pyathina.theme import set_label_role
from pyathina.ui_features import ExactDoubleSpinBox, FormNoteLabel, LeaveOutRow, menu_text, run_dialog
from pyathina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    DEFAULT_XMLD_FIT_FUNCTION,
    fixes_a_wave,
    light_in_region,
    parse_angle_list,
    uneven_directions,
    widest_gap,
)
from pyathina.xmld_angle import (
    FIT_FUNCTIONS,
    LARGEST,
    SMALLEST,
    LabTurn,
    degrees_text,
    k2_note,
    lab_start,
    signal_at_k2,
    wheel_rotation,
)


class ChoiceDialog(QDialog):
    """The small dialog of a menu entry that stands for several commands:
    ``choices`` are (what it does, whether it applies), the first one that
    applies is chosen."""

    def __init__(self, title: str, text: str, choices, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        label = plain_label(text)
        label.setWordWrap(True)
        layout.addWidget(label)
        self.buttons = [QRadioButton(menu_text(name)) for name, _applies in choices]
        for button, (_name, applies) in zip(self.buttons, choices):
            button.setEnabled(applies)
            layout.addWidget(button)
        next((button for button in self.buttons if button.isEnabled()), self.buttons[0]).setChecked(True)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def chosen(self) -> int:
        return next(index for index, button in enumerate(self.buttons) if button.isChecked())


def ask_choice(parent, title: str, text: str, choices) -> int | None:
    """The index of the choice taken; None when cancelled."""
    dialog = ChoiceDialog(title, text, choices, parent)
    return dialog.chosen() if run_dialog(dialog) else None


class DatasetScalingDialog(QDialog):
    def __init__(
        self,
        dataset: ImageStack | xr.DataArray,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if isinstance(dataset, ImageStack):
            data_array = dataset.data_array
            dataset_name = dataset.name
            axes = ("x", "y", "z", "t") if dataset.is_4d else ("x", "y", "z")
        elif isinstance(dataset, xr.DataArray):
            data_array = dataset
            dataset_name = str(dataset.name or "dataset")
            axes = data_array.dims
        else:
            raise TypeError(
                "Dataset scaling requires an ImageStack or xarray DataArray."
            )

        self.setWindowTitle(f"Set Dataset Scaling - {dataset_name}")
        self.resize(920, 360)
        self._rows: dict[str, dict[str, object]] = {}
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Set linear coordinate scaling for each axis. Choose which "
            "one of start, step, or end is calculated from the other two. "
            "An axis left as it is keeps its points, also uneven ones. "
            "Image values are not changed."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        for axis in axes:
            title = f"{axis.replace('_', ' ').title()} axis"
            if (
                axis in data_array.coords
                and data_array.coords[axis].size == data_array.sizes[axis]
            ):
                attrs = data_array.coords[axis].attrs
                try:
                    coords = np.asarray(
                        data_array.coords[axis].values,
                        dtype=np.float64,
                    )
                except (TypeError, ValueError):
                    coords = np.arange(
                        data_array.sizes[axis],
                        dtype=np.float64,
                    )
            else:
                attrs = {}
                coords = np.arange(
                    data_array.sizes[axis],
                    dtype=np.float64,
                )
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            interval_count = max(0, int(data_array.sizes[axis]) - 1)
            start, end = (float(coords[0]), float(coords[-1])) if coords.size else (0.0, 0.0)
            step = 0.0 if interval_count == 0 else (
                end - start
            ) / float(interval_count)
            calculated = QComboBox()
            calculated.addItem("Step", "step")
            calculated.addItem("End", "end")
            calculated.addItem("Start", "start")
            edits = {
                "start": QLineEdit(self._format_scaling_value(start)),
                "step": QLineEdit(self._format_scaling_value(step)),
                "end": QLineEdit(self._format_scaling_value(end)),
                "calculated": calculated,
                "size": int(data_array.sizes[axis]),
                "label": QLineEdit(str(attrs.get("long_name", axis))),
                "units": QLineEdit(str(attrs.get("units", ""))),
            }
            for key, placeholder in (
                ("start", "start"),
                ("step", "step"),
                ("end", "end"),
                ("label", "label"),
                ("units", "units"),
            ):
                edits[key].setPlaceholderText(placeholder)
                # A text longer than its field shows its beginning: a step of
                # 2.857142857 read 85714285714.
                edits[key].setCursorPosition(0)
            for key, label in (
                ("start", "Start"),
                ("step", "Step"),
                ("end", "End"),
            ):
                row_layout.addWidget(QLabel(label))
                row_layout.addWidget(edits[key], stretch=1)
            row_layout.addWidget(QLabel("Calculate"))
            row_layout.addWidget(calculated)
            row_layout.addWidget(QLabel("Label"))
            row_layout.addWidget(edits["label"], stretch=1)
            row_layout.addWidget(QLabel("Units"))
            row_layout.addWidget(edits["units"])
            self._rows[axis] = edits
            for key in ("start", "step", "end"):
                edits[key].editingFinished.connect(
                    lambda axis=axis: self._update_axis_calculated(axis)
                )
            calculated.currentIndexChanged.connect(
                lambda _index, axis=axis: self._update_axis_calculated(axis)
            )
            self._update_axis_calculated(axis)
            edits["opened"] = self._axis_texts(axis)
            form.addRow(title, row)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _format_scaling_value(value: float) -> str:
        return compact_number(value, 12)

    @staticmethod
    def _line_edit(row: dict[str, object], key: str) -> QLineEdit:
        widget = row[key]
        assert isinstance(widget, QLineEdit)
        return widget

    @staticmethod
    def _combo(row: dict[str, object], key: str) -> QComboBox:
        widget = row[key]
        assert isinstance(widget, QComboBox)
        return widget

    def _axis_calculated_field(self, axis: str) -> str:
        combo = self._combo(self._rows[axis], "calculated")
        return str(combo.currentData() or "step")

    def _axis_texts(self, axis: str) -> dict[str, str]:
        return {
            key: self._line_edit(self._rows[axis], key).text().strip()
            for key in ("start", "step", "end")
        }

    def _axis_edited(self, axis: str) -> bool:
        """Whether another start, step or end was typed (the one calculated
        from the other two does not count)."""
        opened = self._rows[axis]["opened"]
        calculated = self._axis_calculated_field(axis)
        return any(
            text != opened[key]
            for key, text in self._axis_texts(axis).items()
            if key != calculated
        )

    def _axis_interval_count(self, axis: str) -> int:
        return max(0, int(self._rows[axis]["size"]) - 1)

    def _axis_numeric_value(self, axis: str, key: str) -> float:
        text = self._line_edit(self._rows[axis], key).text()
        try:
            value = float(plain_number(text))
        except ValueError as exc:
            raise ValueError(
                f"{axis.upper()} axis {key} must be numeric."
            ) from exc
        if not np.isfinite(value):
            raise ValueError(
                f"{axis.upper()} axis {key} must be finite."
            )
        return value

    def _set_axis_text(self, axis: str, key: str, value: float) -> None:
        edit = self._line_edit(self._rows[axis], key)
        with signals_blocked(edit):
            edit.setText(self._format_scaling_value(value))
            edit.setCursorPosition(0)

    def _update_axis_calculated(self, axis: str) -> None:
        row = self._rows[axis]
        calculated = self._axis_calculated_field(axis)
        for key in ("start", "step", "end"):
            self._line_edit(row, key).setEnabled(key != calculated)
        try:
            values = {
                key: self._axis_numeric_value(axis, key)
                for key in ("start", "step", "end")
                if key != calculated
            }
        except ValueError:
            return
        interval_count = self._axis_interval_count(axis)
        if interval_count == 0 and "start" in values and calculated != "start":
            # One point: its end is its start (a new Start was refused as
            # "inconsistent" until End was typed too).
            self._set_axis_text(axis, "end", values["start"])
            if calculated == "end":
                return
        if calculated == "end":
            value = values["start"] + values["step"] * interval_count
        elif calculated == "step":
            value = 0.0 if interval_count == 0 else (
                values["end"] - values["start"]
            ) / float(interval_count)
        else:
            value = values["end"] - values["step"] * interval_count
        self._set_axis_text(axis, calculated, value)

    def scaling(
        self,
    ) -> tuple[dict[str, tuple[float, float] | None], dict[str, str], dict[str, str]]:
        """Each axis' first and last value (None: not edited, its points
        stay, energies with finer steps at an edge among them), its label and
        its units."""
        ranges: dict[str, tuple[float, float] | None] = {}
        labels: dict[str, str] = {}
        units: dict[str, str] = {}
        for axis, edits in self._rows.items():
            self._update_axis_calculated(axis)
            start = self._axis_numeric_value(axis, "start")
            end = self._axis_numeric_value(axis, "end")
            step = self._axis_numeric_value(axis, "step")
            interval_count = self._axis_interval_count(axis)
            if interval_count == 0:
                end = start
            expected_end = start + step * interval_count
            # As exact as the texts, on an axis that ends at 0 too: −50 to 0
            # was refused for the last digit of its step.
            size = max(abs(start), abs(end), abs(step) * interval_count)
            if not np.isclose(
                expected_end,
                end,
                rtol=1e-9,
                atol=max(1e-12, 1e-9 * size),
            ):
                raise ValueError(
                    f"{axis.upper()} axis start/step/end are inconsistent."
                )
            edited = self._axis_edited(axis)
            # Layers and chunks can share a value (one energy, measured again
            # and again); pixels, or a curve's points, on one place cannot be
            # shown, and their calibration was gone.
            if edited and interval_count and start == end and (
                axis in ("x", "y") or len(self._rows) == 1
            ):
                raise ValueError(
                    f"{axis.upper()} axis start and end are the same: its "
                    f"{interval_count + 1} points would lie on one place."
                )
            ranges[axis] = (start, end) if edited else None
            labels[axis] = self._line_edit(edits, "label").text().strip()
            units[axis] = self._line_edit(edits, "units").text().strip()
        return ranges, labels, units

    def accept(self) -> None:
        try:
            self.scaling()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid scaling", str(exc))
            return
        super().accept()


class BinningDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Binning - {stack.name}")
        layout = QVBoxLayout(self)
        # Lines of their own, not wrapped: Qt counts too little height for
        # wrapping text, and a narrowed dialog squeezed its spin boxes.
        intro = QLabel(
            "Choose integer block-averaging factors.\n"
            "Pixels and layers that fill no whole block are left out."
        )
        layout.addWidget(intro)

        form = QFormLayout()
        self._spins: dict[str, QSpinBox] = {}
        sizes = {
            "x": int(stack.data.shape[2]),
            "y": int(stack.data.shape[1]),
            "z": int(stack.data.shape[0]),
        }
        for axis in ("x", "y", "z"):
            spin = QSpinBox()
            spin.setRange(1, sizes[axis])
            spin.setValue(1)
            if axis == "z" and sizes[axis] == 1:
                spin.setEnabled(False)
                spin.setToolTip("Z binning is unavailable for a single image.")
            self._spins[axis] = spin
            form.addRow(f"{axis.upper()} factor", spin)
        if angle_period(stack) is not None:
            kind = " (XMLD: axes)" if is_xmld_k2_map(stack) else ""
            self.lbl_angles = QLabel(
                f"A map of angles{kind}: each bin takes\n"
                f"the circular mean of its angles, over {period_text(stack)},\n"
                "not the mean of the numbers."
            )
            set_label_role(self.lbl_angles, "hint")
            form.addRow(self.lbl_angles)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def factors(self) -> tuple[int, int, int]:
        return tuple(
            self._spins[axis].value() for axis in ("z", "y", "x")
        )


class ResamplingDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Resampling - {stack.name}")
        layout = QVBoxLayout(self)
        # Lines of their own, not wrapped (see BinningDialog).
        intro = QLabel(
            "Choose the target dimensions and interpolation method.\n"
            "Axis start/end coordinates are preserved."
        )
        layout.addWidget(intro)

        form = QFormLayout()
        self._spins: dict[str, QSpinBox] = {}
        sizes = {
            "x": int(stack.data.shape[2]),
            "y": int(stack.data.shape[1]),
            "z": int(stack.data.shape[0]),
        }
        for axis in ("x", "y", "z"):
            spin = QSpinBox()
            spin.setRange(1, 65536)
            spin.setValue(sizes[axis])
            if axis == "z" and sizes[axis] == 1:
                spin.setEnabled(False)
                spin.setToolTip(
                    "Z resampling is unavailable for a single image."
                )
            self._spins[axis] = spin
            form.addRow(f"Target {axis.upper()} size", spin)

        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Nearest neighbor", "nearest")
        self.cmb_method.addItem("Linear", "linear")
        self.cmb_method.addItem("Cubic spline", "cubic")
        self.cmb_method.setCurrentIndex(
            self.cmb_method.findData(Preferences.load().interpolation)
        )
        form.addRow("Interpolation", self.cmb_method)
        if interpolation_for(stack) == "nearest":
            # Interpolated angles are wrong across the wrap, and between the
            # numbers of two domains lies that of a third.
            angles = is_angle_map(stack)
            self.cmb_method.setCurrentIndex(self.cmb_method.findData("nearest"))
            self.cmb_method.setEnabled(False)
            self.cmb_method.setToolTip(f"A map of {'angles' if angles else 'numbers'} takes the nearest pixel")
            self.lbl_angles = QLabel(
                "A map of angles: values from the nearest pixel,\n"
                "as interpolated angles are wrong across the wrap."
                if angles else
                "A map of numbered particles, domains or classes:\n"
                "values from the nearest pixel, as there is nothing\n"
                "between two numbers."
            )
            set_label_role(self.lbl_angles, "hint")
            form.addRow(self.lbl_angles)
        layout.addLayout(form)
        self.lbl_points = QLabel(
            "Takes interpolated single points; Binning\n"
            "averages all pixels and lowers the noise."
        )
        set_label_role(self.lbl_points, "hint")
        layout.addWidget(self.lbl_points)
        self._sizes = sizes
        self._averages = interpolation_for(stack) != "nearest"  # there are means
        for spin in self._spins.values():
            spin.valueChanged.connect(self._update_points_note)
        self._update_points_note()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_points_note(self, *_args) -> None:
        self.lbl_points.setVisible(
            self._averages
            and any(2 * spin.value() < self._sizes[axis] for axis, spin in self._spins.items())
        )

    def target_shape(self) -> tuple[int, int, int]:
        return tuple(
            self._spins[axis].value() for axis in ("z", "y", "x")
        )

    def interpolation_method(self) -> str:
        return str(self.cmb_method.currentData() or "linear")


class BackgroundRemovalDialog(QDialog):
    def __init__(
        self,
        stack: ImageStack,
        parent=None,
        *,
        roi_available: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Remove Background - {stack.name}")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Subtract a polynomial surface or a representative line "
            "profile. Drawn-line mode uses the line ROI in the active image."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Polynomial surface", "surface")
        self.cmb_method.addItem("Mean profile along X", "x_profile")
        self.cmb_method.addItem("Mean profile along Y", "y_profile")
        self.cmb_method.addItem(
            "Profile sampled from drawn line",
            "drawn_profile",
        )
        self.spin_order = QSpinBox()
        self.spin_order.setRange(0, 10)
        self.spin_order.setValue(1)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        self.chk_use_roi = QCheckBox(
            "Use rectangular ROI for background fit"
        )
        self.chk_use_roi.setEnabled(bool(roi_available))
        self.chk_use_roi.setChecked(bool(roi_available))
        form.addRow("Background method", self.cmb_method)
        form.addRow("Polynomial order", self.spin_order)
        form.addRow("Apply to", self.cmb_scope)
        form.addRow(self.chk_use_roi)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def background_method(self) -> str:
        return str(self.cmb_method.currentData())

    def polynomial_order(self) -> int:
        return int(self.spin_order.value())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def use_roi(self) -> bool:
        return bool(
            self.chk_use_roi.isEnabled()
            and self.chk_use_roi.isChecked()
        )

    def _update_method_controls(self) -> None:
        self.spin_order.setEnabled(True)


class FlattenBackgroundDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Flatten Background - {stack.name}")
        layout = QVBoxLayout(self)
        # Fixed line breaks: the Mac under-counts a wrapped label's height.
        intro = QLabel(
            "Estimate the background by repeated spatial filtering, then\n"
            "subtract it from each selected layer, or divide the layer by it."
        )
        layout.addWidget(intro)

        form = QFormLayout()
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.spin_size = QSpinBox()
        self.spin_size.setRange(1, 9999)
        self.spin_size.setSingleStep(2)
        self.spin_size.setValue(15)
        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 100)
        self.spin_passes.setValue(1)
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Gaussian", "gaussian")
        self.cmb_method.addItem("Average", "average")
        self.cmb_method.addItem("Median", "median")
        # Igor athina's kinds: additive (subtract) and multiplicative.
        self.radio_subtract = QRadioButton("Subtract")
        self.radio_subtract.setToolTip(
            "Subtract the background (Igor athina's additive flatten)"
        )
        self.radio_divide = QRadioButton("Divide")
        self.radio_divide.setToolTip(
            "Divide by the background scaled to mean 1 (Igor athina's\n"
            "multiplicative flatten), for illumination that varies\n"
            "across the image"
        )
        self.radio_subtract.setChecked(True)
        self.kind_group = QButtonGroup(self)
        kind_row = QWidget()
        kind_layout = QHBoxLayout(kind_row)
        kind_layout.setContentsMargins(0, 0, 0, 0)
        for radio in (self.radio_subtract, self.radio_divide):
            self.kind_group.addButton(radio)
            # On the Mac a radio button draws its text past its layout
            # rectangle: lay it out by its whole rectangle.
            radio.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
            radio.setMinimumWidth(radio.sizeHint().width())
            kind_layout.addWidget(radio)
        kind_layout.addStretch(1)
        kind_note = QLabel(
            "Divide: by the background scaled to mean 1;\n"
            "NaN where it is 0 or less."
        )
        set_label_role(kind_note, "hint")
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        self.lbl_kept = QLabel()
        set_label_role(self.lbl_kept, "hint")
        for changed in (self.spin_size.valueChanged, self.spin_passes.valueChanged, self.cmb_method.currentIndexChanged):
            changed.connect(self._say_what_is_kept)
        self._say_what_is_kept()
        form.addRow("Array size (odd)", self.spin_size)
        form.addRow("", self.lbl_kept)
        form.addRow("Number of passes", self.spin_passes)
        form.addRow("Method", self.cmb_method)
        form.addRow("Background", kind_row)
        form.addRow("", kind_note)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _say_what_is_kept(self, *_args) -> None:
        """A spot a quarter of the array wide keeps nine tenths of its
        contrast, one as wide as the array four tenths, and less where others
        are near. (More passes smooth as a larger array does.) A median
        leaves out a spot that fills less than half of the array."""
        median = self.flattening_method() == "median"
        kept = max(1, round(self.array_size() / 2 if median else self.array_size() * self.pass_count() ** 0.5 / 4))
        self.lbl_kept.setText(
            f"Keeps {'spots' if median else 'details'} up to about {kept} px across. Larger ones,\n"
            "domains too, are taken away with the background."
        )

    def array_size(self) -> int:
        return int(self.spin_size.value())

    def pass_count(self) -> int:
        return int(self.spin_passes.value())

    def flattening_method(self) -> str:
        return str(self.cmb_method.currentData())

    def flattening_kind(self) -> str:
        """Igor athina's kind: ``additive`` (Subtract) or
        ``multiplicative`` (Divide)."""
        return "multiplicative" if self.radio_divide.isChecked() else "additive"

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def accept(self) -> None:
        if self.array_size() % 2 == 0:
            QMessageBox.warning(
                self,
                "Invalid array size",
                "Flattening array size must be an odd number.",
            )
            return
        super().accept()


class ImageFilterDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Filter - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Average / box smoothing", "average")
        self.cmb_method.addItem("Gaussian smoothing", "gaussian")
        self.cmb_method.addItem("Median smoothing", "median")
        self.cmb_method.addItem("Bilateral smoothing", "bilateral")
        self.cmb_method.addItem("Unsharp sharpening", "unsharp")
        self.spin_size = QSpinBox()
        self.spin_size.setRange(1, 9999)
        self.spin_size.setSingleStep(2)
        self.spin_size.setValue(3)
        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 100)
        self.spin_passes.setValue(1)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.001, 100000.0)
        self.spin_sigma.setDecimals(3)
        self.spin_sigma.setValue(1.0)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Filter", self.cmb_method)
        form.addRow("Matrix size (odd)", self.spin_size)
        form.addRow("Passes", self.spin_passes)
        form.addRow("Sigma / strength", self.spin_sigma)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def filter_method(self) -> str:
        return str(self.cmb_method.currentData())

    def matrix_size(self) -> int:
        return int(self.spin_size.value())

    def pass_count(self) -> int:
        return int(self.spin_passes.value())

    def sigma(self) -> float:
        return float(self.spin_sigma.value())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        # The Gaussian is Igor's MatrixFilter gauss: its width follows from
        # the matrix size.
        self.spin_sigma.setEnabled(
            self.filter_method() in {"bilateral", "unsharp"}
        )

    def accept(self) -> None:
        if self.matrix_size() % 2 == 0:
            QMessageBox.warning(
                self,
                "Invalid matrix size",
                "Filter matrix size must be an odd number.",
            )
            return
        super().accept()


class EdgeDetectionDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edge Detection - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Sobel magnitude", "sobel")
        self.cmb_method.addItem("Scharr magnitude", "scharr")
        self.cmb_method.addItem("Laplacian", "laplacian")
        self.cmb_method.addItem("Canny", "canny")
        self.spin_size = QSpinBox()
        self.spin_size.setRange(1, 7)
        self.spin_size.setSingleStep(2)
        self.spin_size.setValue(3)
        self.spin_passes = QSpinBox()
        self.spin_passes.setRange(1, 100)
        self.spin_passes.setValue(1)
        self.spin_low = QDoubleSpinBox()
        self.spin_low.setRange(0.0, 1000000.0)
        self.spin_low.setValue(50.0)
        self.spin_high = QDoubleSpinBox()
        self.spin_high.setRange(0.0, 1000000.0)
        self.spin_high.setValue(150.0)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Edge method", self.cmb_method)
        form.addRow("Matrix size (odd)", self.spin_size)
        form.addRow("Passes", self.spin_passes)
        form.addRow("Canny low threshold", self.spin_low)
        form.addRow("Canny high threshold", self.spin_high)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def edge_method(self) -> str:
        return str(self.cmb_method.currentData())

    def matrix_size(self) -> int:
        """Scharr's is always 3: its box is greyed, whatever was typed for
        another method (an even number there refused OK)."""
        return 3 if self.edge_method() == "scharr" else int(self.spin_size.value())

    def pass_count(self) -> int:
        return int(self.spin_passes.value())

    def thresholds(self) -> tuple[float, float]:
        """Canny's; for the other methods, which use none, two in order."""
        if self.edge_method() != "canny":
            return 0.0, 0.0
        return float(self.spin_low.value()), float(self.spin_high.value())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        method = self.edge_method()
        self.spin_size.setEnabled(method != "scharr")
        canny = method == "canny"
        self.spin_low.setEnabled(canny)
        self.spin_high.setEnabled(canny)

    def accept(self) -> None:
        if self.matrix_size() % 2 == 0:
            QMessageBox.warning(
                self,
                "Invalid matrix size",
                "Edge matrix size must be an odd number.",
            )
            return
        if self.thresholds()[1] < self.thresholds()[0]:
            QMessageBox.warning(
                self,
                "Invalid thresholds",
                "Canny high threshold must be at least the low threshold.",
            )
            return
        super().accept()


class ThresholdDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Image Threshold - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Manual", "manual")
        self.cmb_method.addItem("Otsu", "otsu")
        self.cmb_method.addItem("Mean intensity", "mean")
        self.cmb_method.addItem("Median intensity", "median")
        self.spin_threshold = ExactDoubleSpinBox(6)
        self.spin_threshold.setValue(0.0)
        self.cmb_polarity = QComboBox()
        self.cmb_polarity.addItem("Bright pixels >= threshold", "bright")
        self.cmb_polarity.addItem("Dark pixels <= threshold", "dark")
        self.cmb_output = QComboBox()
        self.cmb_output.addItem("Binary mask (0/1)", "binary")
        self.cmb_output.addItem("Keep foreground, zero background", "zero_below")
        self.cmb_output.addItem("Zero foreground, keep background", "zero_above")
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("All stack layers", True)
        self.cmb_scope.addItem("Current displayed layer only", False)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Method", self.cmb_method)
        form.addRow("Manual threshold", self.spin_threshold)
        form.addRow("Polarity", self.cmb_polarity)
        form.addRow("Output", self.cmb_output)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self._update_method_controls()

    def threshold_method(self) -> str:
        return str(self.cmb_method.currentData())

    def threshold_value(self) -> float:
        return float(self.spin_threshold.value())

    def polarity(self) -> str:
        return str(self.cmb_polarity.currentData())

    def output_mode(self) -> str:
        return str(self.cmb_output.currentData())

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        self.spin_threshold.setEnabled(self.threshold_method() == "manual")


class DomainSegmentationDialog(QDialog):
    def __init__(self, stack: ImageStack, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Domain Segmentation - {stack.name}")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        self.cmb_method.addItem("Otsu", "otsu")
        self.cmb_method.addItem("Li minimum cross entropy", "li")
        self.cmb_method.addItem("Yen", "yen")
        self.cmb_method.addItem("Mean intensity", "mean")
        self.cmb_method.addItem("Manual", "manual")
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem("Signed +/-, with a neutral area", "signed")
        self.cmb_mode.addItem("Two kinds +/-, nothing neutral", "two_domains")
        self.cmb_mode.addItem("Bright domain mask", "bright")
        self.cmb_mode.addItem("Dark domain mask", "dark")
        self.cmb_mode.addItem("Connected bright domains", "connected")
        self.cmb_mode.setToolTip(
            "With a neutral area: values above the threshold are positive domains, those below "
            "minus the threshold are negative ones, the rest is neutral. The image must be centred on zero.\n"
            "Nothing neutral: one border between the two kinds, wherever zero is; every pixel is one or the "
            "other. Negative is the darker kind then, positive the brighter one.\n"
            "Connected bright domains numbers the patches of bright pixels: pixels that touch "
            "at a side are one domain, at a corner alone two (one in Particle analysis)"
        )
        self.spin_threshold = ExactDoubleSpinBox(6)
        self.spin_threshold.setValue(0.0)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 1000.0)  # pixels: 20000 took minutes
        self.spin_sigma.setDecimals(3)
        self.spin_sigma.setValue(0.0)
        self.spin_min_size = QSpinBox()
        self.spin_min_size.setRange(0, 100000000)
        self.spin_min_size.setValue(16)
        self.chk_fill_holes = QCheckBox("Fill holes")
        self.chk_fill_holes.setChecked(True)
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem("Current displayed layer only", False)
        self.cmb_scope.addItem("All stack layers", True)
        if stack.n_images == 1:
            self.cmb_scope.setEnabled(False)
        form.addRow("Threshold", self.cmb_method)
        form.addRow("Domain mode", self.cmb_mode)
        form.addRow("Manual threshold", self.spin_threshold)
        form.addRow("Gaussian sigma", self.spin_sigma)
        form.addRow("Minimum domain size", self.spin_min_size)
        form.addRow("", self.chk_fill_holes)
        form.addRow("Apply to", self.cmb_scope)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_method.currentIndexChanged.connect(
            self._update_method_controls
        )
        self.cmb_mode.currentIndexChanged.connect(self._update_method_controls)
        self._update_method_controls()

    def threshold_method(self) -> str:
        return str(self.cmb_method.currentData())

    def segmentation_mode(self) -> str:
        return str(self.cmb_mode.currentData())

    def threshold_value(self) -> float:
        return float(self.spin_threshold.value())

    def smoothing_sigma(self) -> float:
        return float(self.spin_sigma.value())

    def minimum_size(self) -> int:
        return int(self.spin_min_size.value())

    def fill_holes(self) -> bool:
        return self.chk_fill_holes.isEnabled() and self.chk_fill_holes.isChecked()

    def apply_all_layers(self) -> bool:
        return bool(self.cmb_scope.currentData())

    def _update_method_controls(self) -> None:
        self.spin_threshold.setEnabled(self.threshold_method() == "manual")
        # With nothing neutral there are no holes.
        self.chk_fill_holes.setEnabled(self.segmentation_mode() != "two_domains")


class CombineChunksDialog(QDialog):
    """Name and chunk axis of 3D stacks combined into a 4D dataset."""

    def __init__(self, names: list[str], parent=None, *, shown: list[str] | None = None) -> None:
        """``shown``: what the dialog calls the stacks, their ``names`` else."""
        super().__init__(parent)
        self.setWindowTitle("Combine into 4D")
        layout = QVBoxLayout(self)
        shown = ", ".join((shown or names)[:6]) + ("…" if len(names) > 6 else "")
        intro = plain_label(
            f"{len(names)} stacks become the chunks of one 4D dataset, in "
            f"this order: {shown}."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.edit_name = QLineEdit(f"{names[0]}_4D" if names else "4D")
        self.edit_label = QLineEdit("t")
        self.edit_label.setPlaceholderText("t, time, temperature…")
        self.edit_units = QLineEdit("index")
        # A step of 200 ns in s is 2e-7: kept and shown as typed.
        self.spin_start = ExactDoubleSpinBox(6)
        self.spin_step = ExactDoubleSpinBox(6)
        for spin, value in ((self.spin_start, 0.0), (self.spin_step, 1.0)):
            spin.setValue(value)
        form.addRow("Name", self.edit_name)
        form.addRow("Chunk axis label", self.edit_label)
        form.addRow("Units", self.edit_units)
        form.addRow("First value", self.spin_start)
        form.addRow("Step", self.spin_step)
        layout.addLayout(form)
        hint = QLabel(
            "The axis can be changed later with Set dataset scaling."
        )
        set_label_role(hint, "hint")
        layout.addWidget(hint)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def settings(self) -> dict:
        return {
            "name": self.edit_name.text().strip() or "4D",
            "label": self.edit_label.text().strip() or "t",
            "units": self.edit_units.text().strip(),
            "start": float(self.spin_start.value()),
            "step": float(self.spin_step.value()),
        }


class XMCDSourceDialog(QDialog):
    def __init__(
        self,
        items: list[ExperimentItem],
        *,
        title: str,
        parent=None,
        names: list[str] | None = None,
        leave_out: LeaveOutRow | None = None,
    ) -> None:
        """``names``: what the lists show for ``items``, their own names else.
        ``leave_out``: that of the Operations Panel, for the command that
        calculates at once: the window has the same tick, and OK sets both."""
        super().__init__(parent)
        if len(items) != 2:
            raise ValueError("Exactly two datasets are required.")
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmb_w1 = QComboBox()
        self.cmb_w2 = QComboBox()
        for item, name in zip(items, names or [item.name for item in items]):
            self.cmb_w1.addItem(name, userData=item.item_id)
            self.cmb_w2.addItem(name, userData=item.item_id)
        self.cmb_w1.setCurrentIndex(0)
        self.cmb_w2.setCurrentIndex(1)
        form.addRow("w1", self.cmb_w1)
        form.addRow("w2", self.cmb_w2)
        layout.addLayout(form)
        self._panel_leave_out = leave_out
        if leave_out is not None:
            self.leave_out = LeaveOutRow("w1 + w2")
            self.leave_out.take_from(leave_out)
            layout.addWidget(self.leave_out)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self) -> None:
        if self._panel_leave_out is not None:
            self._panel_leave_out.take_from(self.leave_out)
        super().accept()

    def source_ids(self) -> tuple[str, str]:
        return (
            str(self.cmb_w1.currentData()),
            str(self.cmb_w2.currentData()),
        )


class XMLDFitDialog(QDialog):
    """Fit XMLD map: the light's angles, how the stack gets to the lab
    (FoVRot, flips), whether the image is turned or the color wheel and the
    arrows on its maps, which angle the map shows, and the fit function."""

    # The FoVRot given for the last stack whose metadata had none: the next
    # one starts with it.
    last_fov_rotation: float | None = None
    # What FoVRot turned in the last fit, "image" or "wheel": kept in the
    # settings. "wheel" to start with since 1.42.3; before, every fit stored
    # the "image" it started with under "xmld/fov_rotation_turns", chosen or
    # not, so that one is not read.
    FOV_ROTATION_TURNS_KEY = "xmld/fov_rotation_turns_choice"
    SIGNIFICANCE_KEY = "xmld/save_significance"

    def __init__(self, stack: ImageStack, parent=None, *, region=None) -> None:
        """``region``: the rectangle drawn on the stack's window, x, y, width
        and height in pixels, offered as the reference region."""
        super().__init__(parent)
        self.setWindowTitle(f"Fit XMLD Map - {stack.name}")
        self._stack: ImageStack | None = stack  # until it closes
        self.resize(620, 520)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Fit every pixel along the stack Z axis. The angles are those of "
            "the light's polarization in the lab, in degrees; the fit "
            "function receives x in radians."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.spin_first_angle = QDoubleSpinBox()
        self.spin_first_angle.setRange(-1_000_000.0, 1_000_000.0)
        self.spin_first_angle.setDecimals(8)
        self.spin_first_angle.setValue(-90.0)
        self.spin_angle_step = QDoubleSpinBox()
        self.spin_angle_step.setRange(-1_000_000.0, 1_000_000.0)
        self.spin_angle_step.setDecimals(8)
        self.spin_angle_step.setValue(10.0)
        self._layer_count = int(stack.n_images)
        # The angles of the stack's z axis, when it is one of angles.
        stack_angles = None
        z_units = stack.axis_units("z").strip().casefold()
        if stack.n_images > 1 and z_units in ANGLE_UNITS:
            z_values = np.asarray(stack.z_coords, dtype=np.float64)
            if z_units in RADIAN_UNITS:
                z_values = np.degrees(z_values)
            if np.all(np.isfinite(z_values)):
                stack_angles = z_values
                self.spin_first_angle.setValue(float(z_values[0]))
                self.spin_angle_step.setValue(
                    float(np.mean(np.diff(z_values)))
                )
        # Angles not evenly spaced are listed one by one: first angle and
        # step would replace them with evenly spaced ones.
        uneven = stack_angles is not None and not np.allclose(
            np.diff(stack_angles),
            float(np.mean(np.diff(stack_angles))),
            rtol=1e-9,
            atol=1e-9,
        )
        self.chk_angle_list = QCheckBox("List each angle")
        self.chk_angle_list.setToolTip(
            "For angles that are not evenly spaced: one angle per layer, in "
            "degrees, in Angles"
        )
        listed = stack_angles if stack_angles is not None else self._stepped_angles()
        self.edit_angle_list = QLineEdit(
            ", ".join(f"{value:.10g}" for value in listed)
        )
        self.edit_angle_list.setCursorPosition(0)  # shows the first angles
        self.edit_angle_list.setToolTip(
            f"One angle per layer ({self._layer_count}), in degrees, separated "
            "by commas, or by semicolons when they have decimal commas"
        )
        # Shortened in a narrow dialog (wrapped, it was cut off at the top and
        # bottom).
        self.label_fit_angles = FormNoteLabel()
        # The camera flips the vertical axis and turns every image by its
        # FoVRot; the same done once more brings the stack to the lab.
        start = self._lab_start = lab_start(stack, self.last_fov_rotation)
        self.spin_fov_rotation = QDoubleSpinBox()
        self.spin_fov_rotation.setRange(-360.0, 360.0)
        self.spin_fov_rotation.setDecimals(4)
        self.spin_fov_rotation.setValue(start.turn.fov_rotation)
        self.spin_fov_rotation.setToolTip(
            "The rotation of the field of view, from the images' metadata. "
            "The stack is flipped, then turned by it (counter-clockwise as "
            "seen), kept as <name>_lab and fitted: the map's angles are then "
            "the directions you see. Or it is only flipped, kept as "
            "<name>_flipped, and the color wheel and the arrows are turned"
        )
        self.chk_flip_y = QCheckBox("Flip y-axis")
        self.chk_flip_x = QCheckBox("Flip x-axis")
        self.chk_flip_y.setChecked(start.turn.flip_y)
        self.chk_flip_x.setChecked(start.turn.flip_x)
        self.chk_flip_y.setToolTip("Swap top and bottom before the turn: the camera's images are flipped so")
        self.chk_flip_x.setToolTip("Swap left and right before the turn")
        flip_row = QWidget()
        flip_layout = QHBoxLayout(flip_row)
        flip_layout.setContentsMargins(0, 0, 0, 0)
        flip_layout.setSpacing(14)
        for check in (self.chk_flip_y, self.chk_flip_x):
            # The Mac lays check boxes out by a narrower rectangle than they
            # draw in.
            check.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
            check.setMinimumWidth(check.sizeHint().width())
            flip_layout.addWidget(check)
        flip_layout.addStretch(1)
        # The image, or in its place the color wheel and the arrows: the map's
        # angles are the lab's either way.
        self.radio_turn_image = QRadioButton("Image")
        self.radio_turn_wheel = QRadioButton("Color wheel and arrows")
        self.radio_turn_image.setToolTip(
            "The image is turned to the lab: the map's angles are the "
            "directions you see on it, and the color wheel and the arrows "
            "need no rotation"
        )
        self.radio_turn_wheel.setToolTip(
            "The image is flipped but not turned: no interpolation, no empty "
            "corners. The map holds the same angles, and the color wheel and "
            "the arrows on it start turned by FoVRot the other way"
        )
        in_place = str(app_settings().value(self.FOV_ROTATION_TURNS_KEY, "wheel")) != "image"
        (self.radio_turn_wheel if in_place else self.radio_turn_image).setChecked(True)
        self._turns_group = QButtonGroup(self)
        self.turns_row = QWidget()
        turns_layout = QHBoxLayout(self.turns_row)
        turns_layout.setContentsMargins(0, 0, 0, 0)
        turns_layout.setSpacing(14)
        for radio in (self.radio_turn_image, self.radio_turn_wheel):
            radio.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
            radio.setMinimumWidth(radio.sizeHint().width())
            self._turns_group.addButton(radio)
            turns_layout.addWidget(radio)
        turns_layout.addStretch(1)
        self.label_lab = FormNoteLabel()
        # The choice writes the fit function; a function typed below shows
        # its own choice here, or none.
        self.radio_largest = QRadioButton("Largest signal")
        self.radio_smallest = QRadioButton("Smallest signal")
        self.radio_largest.setChecked(True)
        self._signal_radios = {
            LARGEST: self.radio_largest,
            SMALLEST: self.radio_smallest,
        }
        self._signal_group = QButtonGroup(self)
        signal_row = QWidget()
        signal_layout = QHBoxLayout(signal_row)
        signal_layout.setContentsMargins(0, 0, 0, 0)
        signal_layout.setSpacing(14)
        for signal, radio in self._signal_radios.items():
            radio.setToolTip(
                "The map shows, for each pixel, the light's angle where its "
                f"signal is {signal}. The spin axis lies along one of the two "
                "angles, 90° apart: which one depends on the sample (see the "
                "manual)."
            )
            # The Mac lays radio buttons out by a narrower rectangle than
            # they draw in.
            radio.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
            radio.setMinimumWidth(radio.sizeHint().width())
            self._signal_group.addButton(radio)
            signal_layout.addWidget(radio)
            radio.clicked.connect(lambda _checked=False, signal=signal: self._choose_signal(signal))
        signal_layout.addStretch(1)
        self.chk_angle_list.setChecked(bool(uneven))
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, min(256, stack.shape2d[0] * stack.shape2d[1])))
        self.spin_workers.setValue(min(8, self.spin_workers.maximum()))
        form.addRow("First angle (deg)", self.spin_first_angle)
        form.addRow("Angle step (deg)", self.spin_angle_step)
        form.addRow("", self.chk_angle_list)
        form.addRow("Angles (deg)", self.edit_angle_list)
        form.addRow("Fit angles", self.label_fit_angles)
        form.addRow("FoVRot (deg)", self.spin_fov_rotation)
        form.addRow("", flip_row)
        form.addRow("FoVRot turns the", self.turns_row)
        form.addRow("", self.label_lab)
        form.addRow("Map the angle of the", signal_row)
        self.chk_reference = QCheckBox("Divide by its mean:")
        self.chk_reference.setToolTip(
            "Each layer is divided by its mean in this region: for light that "
            "changed from image to image, which looks like XMLD in every pixel. "
            "Take a region with light but without magnetic signal. The offset "
            "and the amplitude are then shares of the light there"
        )
        self.edit_reference = QLineEdit("" if region is None else ", ".join(str(int(v)) for v in region))
        self.edit_reference.setPlaceholderText("x, y, width, height")
        self.edit_reference.setToolTip(
            "x, y, width, height in pixels of this stack. A rectangle drawn on "
            "its image (ROI Draw) is taken from there"
        )
        self.edit_reference.setEnabled(False)
        self.chk_reference.toggled.connect(self.edit_reference.setEnabled)
        reference_row = QWidget()
        reference_layout = QHBoxLayout(reference_row)
        reference_layout.setContentsMargins(0, 0, 0, 0)
        reference_layout.addWidget(self.chk_reference)
        reference_layout.addWidget(self.edit_reference, 1)
        self.chk_significance = QCheckBox("Significance of the wave (%)")
        self.chk_significance.setToolTip(
            "One more map: 99 % means that noise alone makes so strong a wave "
            "in 1 of 100 pixels. Take it under Only where in the angle histogram"
        )
        self.chk_significance.setChecked(app_settings().value(self.SIGNIFICANCE_KEY, True, type=bool))
        for check in (self.chk_reference, self.chk_significance):
            check.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True)
            check.setMinimumWidth(check.sizeHint().width())
        form.addRow("Reference region", reference_row)
        form.addRow("Also save", self.chk_significance)
        form.addRow("Worker threads", self.spin_workers)
        layout.addLayout(form)
        if form.fieldGrowthPolicy() == QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint:
            # The Mac's: five of the listed angles were in view, and the form
            # moved sideways whenever the line below FoVRot changed.
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        layout.addWidget(QLabel("Fit function"))
        self.edit_fit_function = QLineEdit(DEFAULT_XMLD_FIT_FUNCTION)
        layout.addWidget(self.edit_fit_function)
        self.label_k2 = QLabel()
        self.label_k2.setWordWrap(True)
        set_label_role(self.label_k2, "hint")
        layout.addWidget(self.label_k2)
        layout.addWidget(QLabel("Constraints"))
        self.edit_constraints = QPlainTextEdit(DEFAULT_XMLD_CONSTRAINTS)
        self.edit_constraints.setMaximumHeight(120)
        layout.addWidget(self.edit_constraints)
        help_text = QLabel(
            "Parameters must be K0, K1, ... without gaps. Supported functions: "
            "sin, cos, tan, exp, ln, log (natural, as ln), sqrt, abs. "
            "Constraints accept Igor-style "
            "entries such as K1>=0 and K2<=pi/2."
        )
        help_text.setWordWrap(True)
        set_label_role(help_text, "hint")
        layout.addWidget(help_text)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.chk_angle_list.toggled.connect(self._update_angles)
        self.edit_angle_list.textChanged.connect(self._update_angles)
        self.spin_first_angle.valueChanged.connect(self._update_angles)
        self.spin_angle_step.valueChanged.connect(self._update_angles)
        self.spin_fov_rotation.valueChanged.connect(self._update_lab)
        self.chk_flip_y.toggled.connect(self._update_lab)
        self.chk_flip_x.toggled.connect(self._update_lab)
        self.radio_turn_wheel.toggled.connect(self._update_lab)
        self.edit_fit_function.textChanged.connect(self._update_signal)
        self.edit_constraints.textChanged.connect(self._update_signal)
        self._offered_turn = self._given_turn()
        self._update_angles()
        self._update_lab()
        self._update_signal()

    def _stepped_angles(self) -> np.ndarray:
        return float(self.spin_first_angle.value()) + float(
            self.spin_angle_step.value()
        ) * np.arange(self._layer_count, dtype=np.float64)

    def fit_angles(self) -> np.ndarray:
        """The angles (degrees) the fit uses, one per layer: the list, or
        the first angle and step. ValueError for a list that is not one
        number per layer."""
        if self.chk_angle_list.isChecked():
            return parse_angle_list(self.edit_angle_list.text(), self._layer_count)
        return self._stepped_angles()

    def _given_turn(self) -> LabTurn:
        """What brings the stack to the lab: the flips and FoVRot."""
        return LabTurn(
            float(self.spin_fov_rotation.value()),
            flip_y=self.chk_flip_y.isChecked(),
            flip_x=self.chk_flip_x.isChecked(),
        )

    def lab_turn(self) -> LabTurn:
        """How the stack is brought to the lab for the fit: the images
        flipped and turned, or only flipped, with the turn left to the color
        wheel and the arrows."""
        given = self._given_turn()
        turns = given.fov_rotation % 360.0 != 0.0
        return replace(given, turn_image=not (turns and self.radio_turn_wheel.isChecked()))

    def _update_lab(self, *_args) -> None:
        """Where the turn is from (lab_start), or what a change of it means,
        or what the wheel and arrows start at instead. Short: one line of the
        form (on the Mac a second one is cut off)."""
        start, given = self._lab_start, self._given_turn()
        left = self.lab_turn().left
        text, warning = start.note, start.warning
        if start.done and given.needed:
            text, warning = "Turned already: turning it again leaves the lab.", True
        elif start.turn.needed and not given.needed:
            text, warning = "Not turned: right for a stack in the lab already.", True
        elif given != self._offered_turn:
            text, warning = "As you set it: turned so before the fit.", False
        if left and not warning:
            at = degrees_text(wheel_rotation(left))
            # They start so where K2 is the light's angle; what it is in
            # another function they cannot go by.
            follow = signal_at_k2(self.edit_fit_function.text().strip(), self.edit_constraints.toPlainText().strip())
            text = (
                f"Image not turned: wheel and arrows start at {at} instead." if follow
                else f"Image not turned: 0° of the lab is at {at} on it."
            )
        # Without a FoVRot there is nothing to turn.
        self.turns_row.setEnabled(given.fov_rotation % 360.0 != 0.0)
        self.label_lab.setText(text)
        self.label_lab.setToolTip(text)
        set_label_role(self.label_lab, "warning" if warning else "hint")

    def _choose_signal(self, signal: str) -> None:
        """Largest or Smallest signal was clicked: the formula that maps it
        under the constraints as they are (K1 <= 0 exchanges the two)."""
        constraints = self.edit_constraints.toPlainText().strip()
        formulas = [f for f in FIT_FUNCTIONS.values() if signal_at_k2(f, constraints) == signal]
        self.edit_fit_function.setText(formulas[0] if formulas else FIT_FUNCTIONS[signal])
        self._update_signal()  # also when that was the text already

    def _update_signal(self) -> None:
        """What K2 is in the fit function, in words and as the choice ticked
        (none for a function whose K2 is not the light's angle)."""
        function = self.edit_fit_function.text().strip()
        constraints = self.edit_constraints.toPlainText().strip()
        self.label_k2.setText(k2_note(function, constraints))
        radio = self._signal_radios.get(signal_at_k2(function, constraints))
        self._signal_group.setExclusive(False)  # so that none can be ticked
        for other in self._signal_radios.values():
            other.setChecked(other is radio)
        self._signal_group.setExclusive(True)
        self._update_lab()  # whether the wheel and arrows start turned

    def _update_angles(self, *_args) -> None:
        listed = self.chk_angle_list.isChecked()
        self.spin_first_angle.setEnabled(not listed)
        self.spin_angle_step.setEnabled(not listed)
        self.edit_angle_list.setEnabled(listed)
        try:
            angles = self.fit_angles()
        except ValueError as exc:
            self.label_fit_angles.setText(str(exc))
            self.label_fit_angles.setToolTip(str(exc))
            set_label_role(self.label_fit_angles, "warning")
            return
        shown = [f"{value:.6g}" for value in angles]
        if len(shown) > 12:
            shown = shown[:6] + ["…"] + shown[-3:]
        text, given = f"{', '.join(shown)}° ({len(angles)} angles)", np.deg2rad(angles)
        # Beside three angles or more, all different: else the fit refuses.
        uneven = bool(fixes_a_wave(given)[0]) and uneven_directions(given) > 1.5
        self.label_fit_angles.setToolTip(text)
        if uneven:  # one line, as below: on the Mac a second one is cut off
            text = f"{len(angles)} angles, a gap of {widest_gap(given):.0f}°: noise prefers some directions."
            self.label_fit_angles.setToolTip(f"{text}\n{self.label_fit_angles.toolTip()}")
        self.label_fit_angles.setText(text)
        set_label_role(self.label_fit_angles, "warning" if uneven else "hint")

    def accept(self) -> None:
        try:
            self.fit_angles()
            region = self.reference_region()
            if region is not None and self._stack is not None:  # refused here: what was typed is still there
                light_in_region(self._stack.data, region)
        except ValueError as exc:
            QMessageBox.warning(self, "Fit XMLD map", str(exc))
            return
        app_settings().setValue(self.SIGNIFICANCE_KEY, self.chk_significance.isChecked())
        if self._lab_start.asks and self._given_turn().needed:
            XMLDFitDialog.last_fov_rotation = float(self.spin_fov_rotation.value()) - self._lab_start.by_hand
        if self.turns_row.isEnabled():  # the next fit starts with it
            app_settings().setValue(
                self.FOV_ROTATION_TURNS_KEY, "wheel" if self.radio_turn_wheel.isChecked() else "image"
            )
        super().accept()

    def done(self, result: int) -> None:
        super().done(result)
        self._stack = None  # not kept in memory while its caller goes on

    def settings(self) -> dict:
        return {
            "lab_turn": self.lab_turn(),
            "first_angle_degrees": float(self.spin_first_angle.value()),
            "angle_step_degrees": float(self.spin_angle_step.value()),
            "angle_list": bool(self.chk_angle_list.isChecked()),
            "angles_degrees": self.fit_angles().tolist(),
            "fit_function": self.edit_fit_function.text().strip(),
            "constraints": self.edit_constraints.toPlainText().strip(),
            "num_workers": int(self.spin_workers.value()),
            "reference_region_pixel": self.reference_region(),
            "save_significance": self.chk_significance.isChecked(),
        }

    def reference_region(self) -> list[int] | None:
        """x, y, width, height of the reference region in pixels, None without
        one. ValueError for a text that is not four whole numbers."""
        if not self.chk_reference.isChecked():
            return None
        try:
            region = [int(token) for token in typed_list(self.edit_reference.text())]
        except ValueError:
            region = []
        if len(region) != 4:
            raise ValueError("The reference region is four whole numbers: x, y, width, height in pixels.")
        return region
