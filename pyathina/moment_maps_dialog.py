"""The Moment maps dialog of the XMCD sum rules window: maps of m_orb and
m_spin^eff from every pixel of w1 and w2, with the sum rules of the window
(its four points, split, holes and corrections). The dialog asks for the
binning, which pixels to leave out, which maps and the new folder they go
to; the main window makes them (:mod:`pyathina.moment_maps`)."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.moment_maps import DEFAULT_MAPS
from pyathina.plain_text import plain_label
from pyathina.settings import app_settings
from pyathina.theme import set_label_role

BINNINGS = (1, 2, 3, 4, 8)
# (key, label, the maps it makes)
MAP_CHOICES = (
    ("orbital", "m_orb", ("orbital",)),
    ("spin", "m_spin^eff", ("spin",)),
    ("ratio", "m_orb / m_spin^eff", ("ratio",)),
    ("jump", "Edge step", ("jump",)),
    ("pqr", "p, q and r", ("p", "q", "r")),
)
SETTINGS_PREFIX = "moment_maps/"
DEFAULT_BINNING = 2
DEFAULT_LEAVE_OUT = 20  # % of the median edge step


@dataclass
class MomentMapOptions:
    binning: int
    leave_out: float  # a fraction of the median edge step
    maps: tuple[str, ...]  # moment_maps keys, in order
    folder: str
    match_once: bool = False  # w2 to w1 with the levels of the whole image


class MomentMapsDialog(QDialog):
    def __init__(
        self,
        names: tuple[str, str],
        shape: tuple[int, int],
        split_text: str,
        *,
        folder: str,
        match: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Moment maps")
        self.setMinimumWidth(420)
        rows, columns = (int(value) for value in shape)
        heading = plain_label(f"Moment maps: {names[0]} / {names[1]}")
        set_label_role(heading, "heading")
        about = QLabel(
            "Every pixel gets the sum rules of this window: the same four "
            f"points, {split_text}, holes and corrections."
        )
        about.setWordWrap(True)
        set_label_role(about, "hint")

        settings = app_settings()
        self.cmb_binning = QComboBox()
        for binning in BINNINGS:
            if rows // binning >= 2 and columns // binning >= 2:
                self.cmb_binning.addItem(
                    f"{binning} × {binning} ({columns // binning} × {rows // binning})",
                    binning,
                )
        index = self.cmb_binning.findData(
            int(settings.value(SETTINGS_PREFIX + "binning", DEFAULT_BINNING))
        )
        self.cmb_binning.setCurrentIndex(max(index, 0))
        self.cmb_binning.setToolTip(
            "The mean of b × b pixels: less noise, fewer pixels"
        )

        self.spin_leave_out = QSpinBox()
        self.spin_leave_out.setRange(0, 90)
        self.spin_leave_out.setSuffix(" %")
        self.spin_leave_out.setValue(
            int(settings.value(SETTINGS_PREFIX + "leave_out", DEFAULT_LEAVE_OUT))
        )
        self.spin_leave_out.setToolTip(
            "Pixels with no sample, a shadow or a dead corner come out empty "
            "instead of as huge noise"
        )
        leave_out = QWidget()
        row = QHBoxLayout(leave_out)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("edge step below"))
        row.addWidget(self.spin_leave_out)
        row.addWidget(QLabel("of the median"))
        row.addStretch(1)

        # Always starts in each pixel: whether the light is even is a matter
        # of the two stacks.
        self.cmb_match = QComboBox()
        self.cmb_match.addItem("in each pixel", False)
        self.cmb_match.addItem("once, for the whole image", True)
        self.cmb_match.setToolTip(
            "In each pixel: also right where the light of w1 and w2 differs over the image,\n"
            "but the noise of the pre- and post-edge points comes into the maps.\n"
            "Once: one scale and one offset, from the mean of all pixels. Less noise,\n"
            "but light that is not even over the image makes false domains."
        )
        if not match:  # (not matched in the window: not here)
            self.cmb_match.setEnabled(False)
            self.cmb_match.setItemText(0, "off in the window")

        chosen = settings.value(SETTINGS_PREFIX + "maps", None)
        if isinstance(chosen, str):  # a list of one may read back as its item
            chosen = [chosen] if chosen else None
        chosen = (
            {str(value) for value in chosen}
            if isinstance(chosen, (list, tuple))
            else set(DEFAULT_MAPS)
        )
        self.map_boxes: dict[str, QCheckBox] = {}
        maps = QWidget()
        grid = QGridLayout(maps)
        grid.setContentsMargins(0, 0, 0, 0)
        for index, (key, label, _keys) in enumerate(MAP_CHOICES):
            box = QCheckBox(label)
            box.setChecked(key in chosen)
            box.toggled.connect(self._update_ok)
            grid.addWidget(box, index // 2, index % 2)
            self.map_boxes[key] = box

        self.edit_folder = QLineEdit(folder)
        self.edit_folder.textChanged.connect(self._update_ok)
        where = QLabel(
            "A new folder in the Data Browser; the maps keep how they were made."
        )
        where.setWordWrap(True)
        set_label_role(where, "hint")

        form = QFormLayout()
        form.addRow("Binning", self.cmb_binning)
        form.addRow("Match w2", self.cmb_match)
        form.addRow("Leave out", leave_out)
        form.addRow("Maps", maps)
        form.addRow("Save in", self.edit_folder)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_make = self.buttons.addButton(
            "Make maps", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addWidget(about)
        layout.addLayout(form)
        layout.addWidget(where)
        layout.addWidget(self.buttons)
        # In the dialog now: set before, Qt made Cancel the default, and
        # Return closed the dialog with nothing done.
        self.btn_make.setDefault(True)
        self._update_ok()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        """No lower than its rows need: a layout's own smallest height does
        not count the lines a text wraps to, and the tick boxes were cut."""
        super().resizeEvent(event)
        self.setMinimumHeight(max(self.layout().minimumHeightForWidth(self.width()), 0))

    def _update_ok(self) -> None:
        self.btn_make.setEnabled(
            any(box.isChecked() for box in self.map_boxes.values())
            and bool(self.edit_folder.text().strip())
        )

    def _accept(self) -> None:
        if not self.btn_make.isEnabled():
            return
        settings = app_settings()
        settings.setValue(SETTINGS_PREFIX + "binning", int(self.cmb_binning.currentData()))
        settings.setValue(SETTINGS_PREFIX + "leave_out", int(self.spin_leave_out.value()))
        settings.setValue(
            SETTINGS_PREFIX + "maps",
            [key for key, box in self.map_boxes.items() if box.isChecked()],
        )
        self.accept()

    def options(self) -> MomentMapOptions:
        maps: list[str] = []
        for key, _label, keys in MAP_CHOICES:
            if self.map_boxes[key].isChecked():
                maps.extend(keys)
        return MomentMapOptions(
            binning=int(self.cmb_binning.currentData() or 1),
            leave_out=self.spin_leave_out.value() / 100.0,
            maps=tuple(maps),
            folder=self.edit_folder.text().strip(),
            match_once=self.cmb_match.isEnabled() and bool(self.cmb_match.currentData()),
        )
