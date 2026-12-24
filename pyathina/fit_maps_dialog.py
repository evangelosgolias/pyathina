"""The Fit maps dialog of Peak fitting: the model of the window fitted in
every pixel of an energy stack (:mod:`pyathina.fit_maps`). It asks for the
stack, the binning, which pixels to leave out, what may change in each
pixel, which maps and the new folder they go to; Try 20 pixels fits a few
first and says how long all would take. The main window makes the maps in
the background (:mod:`pyathina.app_peak_fit`)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina.models import ev_in
from pyathina.settings import app_settings
from pyathina.theme import set_label_role
from pyathina.ui_features import wrap_without_widening
from pyathina.qt_signals import signals_blocked

BINNINGS = (1, 2, 3, 4, 8)
# The binning offered first keeps at most this many spectra.
TARGET_SPECTRA = 16_384
TRIAL_PIXELS = 20
SETTINGS_PREFIX = "fit_maps/"
# (key, label): which maps to save.
MAP_KINDS = (
    ("area", "Area of each line"),
    ("area %", "Area % of each line"),
    ("position", "Position of each line"),
    ("residual", "Fit quality (residual error)"),
)
DEFAULT_MAPS = ("area", "area %", "residual")
BACKGROUND = "Runs in the background (Window > Background Tasks)."


@dataclass
class StackChoice:
    """A stack the maps can be made of: (layers, rows, columns)."""

    item_id: str
    name: str
    shape: tuple[int, int, int]
    label: str = ""  # what the list shows, the name else


@dataclass
class FitMapsChoice:
    item_id: str
    options: fm.FitMapOptions
    maps: tuple[str, ...]  # MAP_KINDS keys
    folder: str


def describe_model(model: pf.FitModel, unit: str = "eV") -> str:
    """What the model is, as in: Model: Fe 2p3/2 + Fe 2p1/2 (doublet) and
    satellite; Shirley background; fit range 700–730 eV."""
    parts = []
    for component in model.components:
        if component.is_step:
            parts.append(f"{component.name} (step)")
        elif component.doublet:
            parts.append(f"{component.name} + {component.partner_name()} (doublet)")
        else:
            parts.append(component.name)
    lines = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + (parts[-1] if parts else "no lines")
    text = f"Model: {lines}; {pf.BACKGROUND_LABELS.get(model.background, model.background)} background"
    if model.fit_range is not None:
        low, high = sorted(float(v) for v in model.fit_range)
        text += f"; fit range {low:g}–{high:g} {unit or 'eV'}"
    return text + "."


def spaced(number: int) -> str:
    """16384 → "16 384" (a space that does not break)."""
    return f"{int(number):,}".replace(",", " ")


def duration(seconds: float) -> str:
    if seconds < 90:
        return f"about {max(1, round(seconds))} s"
    if seconds < 90 * 60:
        return f"about {round(seconds / 60)} min"
    return f"about {seconds / 3600:.1f} h"


class FitMapsDialog(QDialog):
    def __init__(
        self,
        model: pf.FitModel,
        stacks: list[StackChoice],
        *,
        current: str | None = None,
        trial: Callable[[str, fm.FitMapOptions], str] | None = None,
        unit: str = "eV",
        parent=None,
    ) -> None:
        """``unit``: of the energy axis. The ± of the positions is asked in
        eV and given to the fit in that unit."""
        super().__init__(parent)
        self._unit = str(unit or "eV")
        self._ev_per_unit = ev_in(self._unit) or 1.0
        self.setWindowTitle("Fit maps")
        self.setMinimumWidth(500)
        self._model = model
        self._stacks = list(stacks)
        self._trial = trial
        self._folder_edited = False
        settings = app_settings()

        heading = QLabel("Fit every pixel with this model")
        set_label_role(heading, "heading")
        about = wrap_without_widening(QLabel(describe_model(model, self._unit)))
        set_label_role(about, "hint")

        self.cmb_stack = QComboBox()
        for stack in self._stacks:
            layers, rows, columns = stack.shape
            self.cmb_stack.addItem(
                f"{stack.label or stack.name} ({layers} energies × {columns} × {rows})", stack.item_id
            )
        index = self.cmb_stack.findData(current) if current is not None else -1
        self.cmb_stack.setCurrentIndex(max(index, 0))

        self.cmb_binning = QComboBox()
        self.cmb_binning.setToolTip("The mean of b × b pixels: less noise, fewer spectra to fit")

        self.spin_leave_out = QSpinBox()
        self.spin_leave_out.setRange(0, 90)
        self.spin_leave_out.setSuffix(" %")
        self.spin_leave_out.setValue(int(settings.value(SETTINGS_PREFIX + "leave_out", 5)))
        self.spin_leave_out.setToolTip(
            "Pixels without sample (their mean signal below this share of the "
            "brightest pixel's, a hot pixel not counted) are left empty"
        )
        leave_out = QWidget()
        leave_row = QHBoxLayout(leave_out)
        leave_row.setContentsMargins(0, 0, 0, 0)
        leave_row.addWidget(QLabel("signal below"))
        leave_row.addWidget(self.spin_leave_out)
        leave_row.addWidget(QLabel("of the brightest pixel"))
        leave_row.addStretch(1)

        def remembered(name: str, default: bool) -> bool:
            return str(settings.value(SETTINGS_PREFIX + name, default)).lower() == "true"

        self.chk_heights = QCheckBox("Heights")
        self.chk_heights.setChecked(remembered("heights", True))
        self.chk_background = QCheckBox("Background")
        self.chk_background.setChecked(remembered("background", True))
        self.chk_background.setToolTip("Its offset, slope or Shirley k (a background from the data is made for each pixel)")
        self.chk_positions = QCheckBox("Positions, within ±")
        self.chk_positions.setChecked(remembered("positions", False))
        self.spin_window = QDoubleSpinBox()
        self.spin_window.setRange(0.01, 20.0)
        self.spin_window.setDecimals(2)
        self.spin_window.setSingleStep(0.05)
        self.spin_window.setSuffix(" eV")
        self.spin_window.setValue(float(settings.value(SETTINGS_PREFIX + "position_window", 0.3)))
        self.spin_window.setToolTip("How far a line may move from the window's fit")
        self.chk_widths = QCheckBox("Widths")
        self.chk_widths.setChecked(remembered("widths", False))
        free = QWidget()
        free_grid = QGridLayout(free)
        free_grid.setContentsMargins(0, 0, 0, 0)
        free_grid.addWidget(self.chk_heights, 0, 0)
        free_grid.addWidget(self.chk_background, 0, 1)
        free_grid.addWidget(self.chk_positions, 1, 0)
        free_grid.addWidget(self.spin_window, 1, 1)
        free_grid.addWidget(self.chk_widths, 2, 0)

        chosen = settings.value(SETTINGS_PREFIX + "maps", None)
        if isinstance(chosen, str):  # a list of one may read back as its item
            chosen = [chosen] if chosen else None
        chosen = set(chosen) if isinstance(chosen, (list, tuple)) else set(DEFAULT_MAPS)
        self.map_boxes: dict[str, QCheckBox] = {}
        maps = QWidget()
        maps_grid = QGridLayout(maps)
        maps_grid.setContentsMargins(0, 0, 0, 0)
        for index, (key, label) in enumerate(MAP_KINDS):
            box = QCheckBox(label)
            box.setChecked(key in chosen)
            maps_grid.addWidget(box, index // 2, index % 2)
            self.map_boxes[key] = box

        self.edit_folder = QLineEdit()
        self.edit_folder.textEdited.connect(self._folder_typed)

        form = QFormLayout()
        form.addRow("Stack", self.cmb_stack)
        form.addRow("Binning", self.cmb_binning)
        form.addRow("Leave out", leave_out)
        form.addRow("Free in each pixel", free)
        form.addRow("Maps", maps)
        form.addRow("Save in", self.edit_folder)

        self.lbl_estimate = wrap_without_widening(QLabel())
        set_label_role(self.lbl_estimate, "hint")

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_fit = self.buttons.addButton("Fit all", QDialogButtonBox.ButtonRole.AcceptRole)
        self.btn_try = self.buttons.addButton(
            f"Try {TRIAL_PIXELS} pixels", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.btn_try.setToolTip(
            f"Fit {TRIAL_PIXELS} pixels now and say how long all would take"
        )
        self.btn_try.setVisible(trial is not None)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        self.btn_try.clicked.connect(self.try_pixels)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addWidget(about)
        layout.addLayout(form)
        layout.addWidget(self.lbl_estimate)
        layout.addWidget(self.buttons)
        # In the dialog now: set before, Qt made Cancel the default, and
        # Return closed the dialog with nothing done.
        self.btn_fit.setDefault(True)

        self.cmb_stack.currentIndexChanged.connect(self._stack_changed)
        self.cmb_binning.currentIndexChanged.connect(self._changed)
        self.spin_leave_out.valueChanged.connect(self._changed)
        self.spin_window.valueChanged.connect(self._changed)
        self.edit_folder.textChanged.connect(self._update_buttons)
        for box in (self.chk_heights, self.chk_background, self.chk_positions, self.chk_widths):
            box.toggled.connect(self._changed)
        for box in self.map_boxes.values():
            box.toggled.connect(self._update_buttons)
        self._stack_changed()

    # ------------------------------------------------------------ choices
    def stack(self) -> StackChoice | None:
        index = self.cmb_stack.currentIndex()
        return self._stacks[index] if 0 <= index < len(self._stacks) else None

    def _stack_changed(self) -> None:
        stack = self.stack()
        with signals_blocked(self.cmb_binning):
            self.cmb_binning.clear()
            if stack is not None:
                _layers, rows, columns = stack.shape
                for binning in BINNINGS:
                    if rows // binning >= 2 and columns // binning >= 2:
                        count = (rows // binning) * (columns // binning)
                        self.cmb_binning.addItem(
                            f"{binning} × {binning} ({columns // binning} × {rows // binning} "
                            f"= {spaced(count)} spectra)",
                            binning,
                        )
                last = app_settings().value(SETTINGS_PREFIX + "binning", None)
                index = self.cmb_binning.findData(int(last)) if last is not None else -1
                if index < 0:  # the finest binning with not too many spectra
                    index = self.cmb_binning.count() - 1
                    for i in range(self.cmb_binning.count()):
                        binning = self.cmb_binning.itemData(i)
                        if (rows // binning) * (columns // binning) <= TARGET_SPECTRA:
                            index = i
                            break
                self.cmb_binning.setCurrentIndex(max(index, 0))
                if not self._folder_edited:
                    self.edit_folder.setText(f"{stack.name} fit maps")
        self._changed()

    def _folder_typed(self) -> None:
        self._folder_edited = True

    def options(self) -> fm.FitMapOptions:
        return fm.FitMapOptions(
            heights=self.chk_heights.isChecked(),
            background=self.chk_background.isChecked(),
            positions=self.chk_positions.isChecked(),
            position_window=float(self.spin_window.value()) / self._ev_per_unit,
            widths=self.chk_widths.isChecked(),
            binning=int(self.cmb_binning.currentData() or 1),
            leave_out=self.spin_leave_out.value() / 100.0,
        )

    def linear(self) -> bool:
        try:
            return fm.is_linear(fm.pixel_template(self._model, self.options()))
        except ValueError:
            return False

    def _changed(self) -> None:
        positions = self.chk_positions.isChecked()
        self.spin_window.setEnabled(positions)
        self.map_boxes["position"].setEnabled(positions)
        if self.linear():
            text = "Heights and background only: all pixels are solved together, in seconds."
        else:
            text = (
                "Each pixel is fitted on its own: Try "
                f"{TRIAL_PIXELS} pixels first to see how long all take."
            )
        self.lbl_estimate.setText(f"{text} {BACKGROUND}")
        self._update_buttons()

    def maps(self) -> tuple[str, ...]:
        return tuple(
            key
            for key, box in self.map_boxes.items()
            if box.isChecked() and box.isEnabled()
        )

    def _update_buttons(self) -> None:
        options = self.options()
        free = options.heights or options.background or options.positions or options.widths
        self.btn_fit.setEnabled(
            self.stack() is not None
            and free
            and bool(self.maps())
            and bool(self.edit_folder.text().strip())
        )
        self.btn_try.setEnabled(self.stack() is not None and free)

    def try_pixels(self) -> None:
        stack = self.stack()
        if stack is None or self._trial is None:
            return
        try:
            text = self._trial(stack.item_id, self.options())
        except (ValueError, InterruptedError) as exc:
            text = f"The trial failed: {exc}"
        self.lbl_estimate.setText(text)

    def _accept(self) -> None:
        if not self.btn_fit.isEnabled():
            return
        settings = app_settings()
        options = self.options()
        settings.setValue(SETTINGS_PREFIX + "binning", int(options.binning))
        settings.setValue(SETTINGS_PREFIX + "leave_out", int(self.spin_leave_out.value()))
        for name in ("heights", "background", "positions", "widths"):
            settings.setValue(SETTINGS_PREFIX + name, "true" if getattr(options, name) else "false")
        settings.setValue(SETTINGS_PREFIX + "position_window", float(self.spin_window.value()))
        settings.setValue(
            SETTINGS_PREFIX + "maps",
            [key for key, box in self.map_boxes.items() if box.isChecked()],
        )
        self.accept()

    def choice(self) -> FitMapsChoice:
        stack = self.stack()
        return FitMapsChoice(
            item_id=stack.item_id if stack is not None else "",
            options=replace(self.options()),
            maps=self.maps(),
            folder=self.edit_folder.text().strip(),
        )
