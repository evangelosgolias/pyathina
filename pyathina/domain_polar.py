from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QBrush, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPolygonItem,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.direction_maps import SIZE, is_direction_map, partner_of
from pyathina.experiment import ExperimentItem
from pyathina.export_dialogs import save_csv
from pyathina.figure_clipboard import displayed_picture
from pyathina.plain_text import html_text, plain_label
from pyathina.theme import apply_plot_theme
from pyathina.ui_features import say_in_window
from pyathina.window_titles import OwnTitle


@dataclass(frozen=True)
class DomainPolarProfile:
    theta_degrees: np.ndarray
    radius: np.ndarray
    counts: np.ndarray
    base_theta_degrees: np.ndarray
    base_radius: np.ndarray
    base_counts: np.ndarray


def _circular_smooth(values: np.ndarray, width: int) -> np.ndarray:
    width = max(1, int(width))
    if width <= 1:
        return values.copy()
    if width % 2 == 0:
        width += 1
    finite = np.isfinite(values)
    if not np.any(finite):
        return values.copy()
    half = width // 2
    extended_values = np.pad(
        np.where(finite, values, 0.0),
        half,
        mode="wrap",
    )
    extended_weights = np.pad(finite.astype(float), half, mode="wrap")
    kernel = np.ones(width, dtype=float)
    totals = np.convolve(extended_values, kernel, mode="valid")
    weights = np.convolve(extended_weights, kernel, mode="valid")
    return np.divide(
        totals,
        weights,
        out=np.full(values.shape, np.nan, dtype=float),
        where=weights > 0,
    )


def build_domain_polar_profile(
    polar_angles,
    radii,
    *,
    periodicity: int = 180,
    bins: int = 180,
    statistic: str = "mean",
    angle_unit: str = "degrees",
    absolute_radius: bool = True,
    normalize: bool = False,
    smoothing: int = 1,
) -> DomainPolarProfile:
    """Bin pixel-paired angle/radius maps and apply domain symmetry."""
    given = np.asarray(polar_angles)
    angle_values = np.asarray(given, dtype=float)
    radius_values = np.asarray(radii, dtype=float)
    if angle_values.shape != radius_values.shape:
        raise ValueError("Polar-angle and radius datasets must match exactly.")
    if int(periodicity) not in {90, 180, 360}:
        raise ValueError("Periodicity must be 90, 180, or 360 degrees.")
    bins = max(4, int(bins))
    finite = np.isfinite(angle_values) & np.isfinite(radius_values)
    if not np.any(finite):
        raise ValueError("The selected datasets contain no finite pixel pairs.")
    angle_values = angle_values[finite]
    angle_unit_key = str(angle_unit).lower()
    # A little below a border is on it, as in the angle histogram (count_angles).
    single = given.dtype.kind == "f" and given.dtype.itemsize <= 4
    rounding = 720.0 * float(np.finfo(np.float32 if single else np.float64).eps)
    if angle_unit_key in {"radian", "radians", "rad"}:
        angle_values = np.rad2deg(angle_values)
    elif angle_unit_key not in {"degree", "degrees", "deg"}:
        raise ValueError(f"Unsupported angle unit: {angle_unit}")
    angle_values = np.mod(angle_values, float(periodicity))
    radius_values = radius_values[finite]
    if absolute_radius:
        radius_values = np.abs(radius_values)

    edges = np.linspace(0.0, float(periodicity), bins + 1)
    indices = np.searchsorted(edges, angle_values, side="right") - 1
    indices = np.clip(indices, 0, bins - 1)
    indices = np.where(edges[indices + 1] - angle_values <= rounding, (indices + 1) % bins, indices)
    counts = np.bincount(indices, minlength=bins).astype(np.int64)
    profile = np.full(bins, np.nan, dtype=float)
    statistic_key = str(statistic).lower()
    if statistic_key == "mean":
        sums = np.bincount(indices, weights=radius_values, minlength=bins)
        np.divide(sums, counts, out=profile, where=counts > 0)
    elif statistic_key in {"median", "maximum"}:
        reducer = np.median if statistic_key == "median" else np.max
        for index in np.flatnonzero(counts):
            profile[index] = float(reducer(radius_values[indices == index]))
    else:
        raise ValueError(f"Unsupported radial statistic: {statistic}")

    profile = _circular_smooth(profile, smoothing)
    if normalize:
        scale = float(np.nanmax(np.abs(profile)))
        if np.isfinite(scale) and scale > 0.0:
            profile = profile / scale

    centers = 0.5 * (edges[:-1] + edges[1:])
    repeats = 360 // int(periodicity)
    theta = np.concatenate(
        [centers + repeat * periodicity for repeat in range(repeats)]
    )
    replicated_radius = np.tile(profile, repeats)
    replicated_counts = np.tile(counts, repeats)
    theta = np.concatenate([theta, [theta[0] + 360.0]])
    replicated_radius = np.concatenate(
        [replicated_radius, [replicated_radius[0]]]
    )
    replicated_counts = np.concatenate(
        [replicated_counts, [replicated_counts[0]]]
    )
    return DomainPolarProfile(
        theta_degrees=theta,
        radius=replicated_radius,
        counts=replicated_counts,
        base_theta_degrees=centers,
        base_radius=profile,
        base_counts=counts,
    )


class DomainPolarDialog(QDialog):
    def __init__(
        self,
        items: list[ExperimentItem],
        selected_ids: list[str] | None = None,
        parent=None,
        *,
        names: list[str] | None = None,
    ) -> None:
        """``names``: what the lists show for ``items``, their own names else."""
        super().__init__(parent)
        self.setWindowTitle("Make domain polar plot")
        self.resize(560, 470)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Pair every polar-angle pixel with the radius pixel at the same "
            "position, aggregate radii in angular bins, and apply the chosen "
            "domain symmetry. Angle values are read in the units chosen "
            "below (set from the dataset's units, or guessed from its values)."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.cmb_angle = QComboBox()
        self.cmb_radius = QComboBox()
        for item, name in zip(items, names or [item.name for item in items]):
            shape = tuple(item.stack.data.shape) if item.stack is not None else ()
            text = f"{name}  {shape}"
            self.cmb_angle.addItem(text, item.item_id)
            self.cmb_radius.addItem(text, item.item_id)
        if selected_ids:
            first = self.cmb_angle.findData(selected_ids[0])
            if first >= 0:
                self.cmb_angle.setCurrentIndex(first)
            if len(selected_ids) > 1:
                second = self.cmb_radius.findData(selected_ids[1])
                if second >= 0:
                    self.cmb_radius.setCurrentIndex(second)
        elif self.cmb_radius.count() > 1:
            self.cmb_radius.setCurrentIndex(1)
        if len(selected_ids or ()) == 1:
            self._take_size_map(items, selected_ids[0])
        self.cmb_periodicity = QComboBox()
        for value in (360, 180, 90):
            self.cmb_periodicity.addItem(f"{value}°", value)
        self.cmb_periodicity.setCurrentIndex(
            self.cmb_periodicity.findData(180)
        )
        self._directions = False  # the angle map is one of directions
        self.cmb_angle_unit = QComboBox()
        self.cmb_angle_unit.addItem("Degrees", "degrees")
        self.cmb_angle_unit.addItem("Radians", "radians")
        # A phase map in rad read as degrees came out as one bin.
        self._items = {str(item.item_id): item for item in items}
        self.cmb_angle.currentIndexChanged.connect(self._angle_unit_from_dataset)
        self._angle_unit_from_dataset()
        self.cmb_direction = QComboBox()
        self.cmb_direction.addItem("Counter-clockwise", "ccw")
        self.cmb_direction.addItem("Clockwise", "clockwise")
        self.cmb_zero = QComboBox()
        self.cmb_zero.addItem("East (right)", "E")
        self.cmb_zero.addItem("North (top)", "N")
        self.cmb_statistic = QComboBox()
        self.cmb_statistic.addItem("Mean radius", "mean")
        self.cmb_statistic.addItem("Median radius", "median")
        self.cmb_statistic.addItem("Maximum radius", "maximum")
        self.spin_bin_width = QDoubleSpinBox()
        self.spin_bin_width.setRange(0.1, 30.0)
        self.spin_bin_width.setDecimals(2)
        self.spin_bin_width.setSingleStep(0.5)
        self.spin_bin_width.setValue(1.0)
        self.spin_bin_width.setSuffix("°")
        # The bins fill the period exactly: the width used is shown (7° of
        # 180° was used as 6.92° without a word).
        self.spin_bin_width.editingFinished.connect(self._snap_bin_width)
        self.cmb_periodicity.currentIndexChanged.connect(self._snap_bin_width)
        self.spin_smoothing = QSpinBox()
        self.spin_smoothing.setRange(1, 101)
        self.spin_smoothing.setSingleStep(2)
        self.spin_smoothing.setValue(1)
        # The mean lies round its bin, so it takes an odd number: the one used
        # is shown (2 typed was used as 3 without a word).
        self.spin_smoothing.editingFinished.connect(self._odd_smoothing)
        self.chk_absolute = QCheckBox("Use absolute radius values")
        self.chk_absolute.setChecked(True)
        self.chk_normalize = QCheckBox("Normalize maximum radius to 1")
        self.chk_fill = QCheckBox("Fill polar profile")
        self.chk_fill.setChecked(True)
        self.chk_points = QCheckBox("Show binned points")
        self.edit_title = QLineEdit("Domain polar plot")
        self.btn_color = QPushButton("Choose…")
        self._color = "#1565c0"
        self._update_color_button()
        self.btn_color.clicked.connect(self._choose_color)
        form.addRow("Polar-angle dataset", self.cmb_angle)
        form.addRow("Radius dataset", self.cmb_radius)
        form.addRow("Periodicity", self.cmb_periodicity)
        form.addRow("Angle units", self.cmb_angle_unit)
        form.addRow("Direction", self.cmb_direction)
        form.addRow("Zero angle", self.cmb_zero)
        form.addRow("Angular bin width", self.spin_bin_width)
        form.addRow("Bin statistic", self.cmb_statistic)
        form.addRow("Circular smoothing bins", self.spin_smoothing)
        form.addRow("", self.chk_absolute)
        form.addRow("", self.chk_normalize)
        form.addRow("", self.chk_fill)
        form.addRow("", self.chk_points)
        form.addRow("Line color", self.btn_color)
        form.addRow("Title", self.edit_title)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _take_size_map(self, items: list[ExperimentItem], angle_id: str) -> None:
        """The radius of a map of directions selected alone: the size that
        belongs to it; none, and the reason in its place, when that is not
        known."""
        angle = next((item for item in items if str(item.item_id) == angle_id and item.stack is not None), None)
        if angle is None or not is_direction_map(angle.stack):
            return
        size, why = partner_of(angle, SIZE, items)
        self.cmb_radius.setCurrentIndex(-1 if size is None else self.cmb_radius.findData(str(size.item_id)))
        self.cmb_radius.setPlaceholderText({
            "none": "No size map was found", "size": "The size map has more or fewer pixels",
            "turned": "The size map lies turned", "several": "There is more than one size map",
        }.get(why, ""))

    def _angle_unit_from_dataset(self, *_args) -> None:
        from pyathina.angle_histogram import guess_angle_unit

        item = self._items.get(str(self.cmb_angle.currentData() or ""))
        stack = getattr(item, "stack", None)
        directions = stack is not None and is_direction_map(stack)
        if directions != self._directions:
            # Each direction is one: over 180° opposite domains were one.
            self._directions = directions
            self.cmb_periodicity.setCurrentIndex(self.cmb_periodicity.findData(360 if directions else 180))
        if stack is None or np.iscomplexobj(stack.data):
            return  # complex data: refused when plotted
        unit = guess_angle_unit(
            np.asarray(stack.data), str(stack.data_array.attrs.get("units", "") or "")
        )
        index = self.cmb_angle_unit.findData(unit)
        if index >= 0:
            self.cmb_angle_unit.setCurrentIndex(index)

    def _snap_bin_width(self, *_args) -> None:
        periodicity = int(self.cmb_periodicity.currentData())
        bins = max(4, int(round(periodicity / float(self.spin_bin_width.value()))))
        self.spin_bin_width.setValue(periodicity / bins)

    def _odd_smoothing(self) -> None:
        self.spin_smoothing.setValue(self.spin_smoothing.value() | 1)

    def _choose_color(self) -> None:
        color = QColorDialog.getColor(QColor(self._color), self)
        if color.isValid():
            self._color = color.name()
            self._update_color_button()

    def _update_color_button(self) -> None:
        self.btn_color.setStyleSheet(
            f"background-color: {self._color}; color: white;"
        )

    def settings(self) -> dict:
        periodicity = int(self.cmb_periodicity.currentData())
        requested_bin_width = float(self.spin_bin_width.value())
        bins = max(4, int(round(periodicity / requested_bin_width)))
        return {
            "angle_item_id": str(self.cmb_angle.currentData() or ""),
            "radius_item_id": str(self.cmb_radius.currentData() or ""),
            "periodicity": periodicity,
            "angle_unit": str(self.cmb_angle_unit.currentData()),
            "direction": str(self.cmb_direction.currentData()),
            "zero_location": str(self.cmb_zero.currentData()),
            "bins": bins,
            "bin_width_degrees": periodicity / bins,
            "statistic": str(self.cmb_statistic.currentData()),
            "smoothing": int(self.spin_smoothing.value()) | 1,
            "absolute_radius": self.chk_absolute.isChecked(),
            "normalize": self.chk_normalize.isChecked(),
            "fill": self.chk_fill.isChecked(),
            "show_points": self.chk_points.isChecked(),
            "color": self._color,
            "title": self.edit_title.text().strip() or "Domain polar plot",
        }


class DomainPolarPlotWindow(OwnTitle, QMainWindow):
    closed = pyqtSignal(object)

    def __init__(
        self,
        profile: DomainPolarProfile,
        settings: dict,
        angle_name: str,
        radius_name: str,
        parent=None,
        *,
        turned: bool = False,
    ) -> None:
        """``turned``: the two maps lie turned against each other, by their
        histories; the window says so."""
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.profile = profile
        self.settings = dict(settings)
        self.setWindowTitle(str(settings["title"]))
        self.resize(850, 820)
        central = QWidget(self)
        layout = QVBoxLayout(central)
        self.info_label = plain_label(
            f"Angle: {angle_name} | Radius: {radius_name} | "
            f"Periodicity: {settings['periodicity']}° | "
            f"Angle units: {settings.get('angle_unit', 'degrees')} | "
            f"Bin width: {settings.get('bin_width_degrees', 1.0):.4g}° | "
            f"Statistic: {settings['statistic']} | "
            f"Finite bins: {np.count_nonzero(np.isfinite(profile.base_radius))}"
        )
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        notes = [self._negative_note()]
        if turned:
            notes.insert(0, (
                f"⚠ {radius_name} lies turned against {angle_name}, by their histories: "
                "the plot pairs the wrong pixels. Turn or flip both alike."
            ))
        self.note_label = plain_label("\n".join(filter(None, notes)))
        self.note_label.setWordWrap(True)
        self.note_label.setVisible(any(notes))
        layout.addWidget(self.note_label)
        self.plot_widget = pg.PlotWidget()
        apply_plot_theme(self.plot_widget)
        self.plot_widget.setAspectLocked(True)
        self.plot_widget.hideAxis("left")
        self.plot_widget.hideAxis("bottom")
        self.plot_widget.setMenuEnabled(True)
        layout.addWidget(self.plot_widget, stretch=1)
        controls = QHBoxLayout()
        self.btn_save_data = QPushButton("Save binned data…")
        self.btn_copy = QPushButton("Copy plot")
        controls.addWidget(self.btn_save_data)
        controls.addWidget(self.btn_copy)
        controls.addStretch()
        layout.addLayout(controls)
        self.setCentralWidget(central)
        self.btn_save_data.clicked.connect(self._save_data)
        self.btn_copy.clicked.connect(self._copy_plot)
        self._draw_plot()

    def _negative_note(self) -> str:
        """Where radii below 0 are drawn, "" when there are none."""
        radius = self.profile.base_radius
        with np.errstate(invalid="ignore"):
            count = int(np.count_nonzero(radius < 0))
        if not count:
            return ""
        bins = "1 bin has a radius" if count == 1 else f"{count} bins have radii"
        if int(self.settings["periodicity"]) == 360:
            return f"⚠ {bins} below 0, drawn on the opposite side of the center."
        return f"⚠ {bins} below 0: the plot cannot show the sign, the saved data have it."

    def _display_theta(self, theta_degrees) -> np.ndarray:
        sign = -1.0 if self.settings["direction"] == "clockwise" else 1.0
        offset = 90.0 if self.settings["zero_location"] == "N" else 0.0
        return np.deg2rad(offset + sign * np.asarray(theta_degrees, dtype=float))

    def _draw_plot(self) -> None:
        radius = self.profile.radius
        finite_radius = np.abs(radius[np.isfinite(radius)])
        radial_max = float(np.max(finite_radius)) if finite_radius.size else 1.0
        if radial_max <= 0.0:
            radial_max = 1.0
        grid_pen = pg.mkPen("#b0bec5", width=1)
        angles = np.linspace(0.0, 2.0 * np.pi, 241)
        for fraction in (0.25, 0.5, 0.75, 1.0):
            level = radial_max * fraction
            self.plot_widget.plot(
                level * np.cos(angles),
                level * np.sin(angles),
                pen=grid_pen,
            )
            label = pg.TextItem(
                f"{level:.3g}", color="#607d8b", anchor=(0, 1)
            )
            label.setPos(level / np.sqrt(2), level / np.sqrt(2))
            self.plot_widget.addItem(label)
        for theta_value in range(0, 360, 30):
            theta = self._display_theta([theta_value])[0]
            self.plot_widget.plot(
                [0.0, radial_max * np.cos(theta)],
                [0.0, radial_max * np.sin(theta)],
                pen=grid_pen,
            )
            label = pg.TextItem(
                f"{theta_value}°", color="#37474f", anchor=(0.5, 0.5)
            )
            label.setPos(
                1.1 * radial_max * np.cos(theta),
                1.1 * radial_max * np.sin(theta),
            )
            self.plot_widget.addItem(label)

        theta = self._display_theta(self.profile.theta_degrees)
        x = radius * np.cos(theta)
        y = radius * np.sin(theta)
        color = str(self.settings["color"])
        finite = np.isfinite(x) & np.isfinite(y)
        if self.settings["fill"] and np.all(finite) and finite.size >= 3:
            polygon = QGraphicsPolygonItem(
                QPolygonF(
                    [QPointF(float(px), float(py)) for px, py in zip(x[finite], y[finite])]
                ),
                self.plot_widget.getViewBox().childGroup,
            )
            fill_color = QColor(color)
            fill_color.setAlpha(55)
            polygon.setBrush(QBrush(fill_color))
            polygon.setPen(QPen(Qt.PenStyle.NoPen))
            polygon.setZValue(2)
            self.plot_widget.addItem(polygon)
        self.plot_widget.plot(
            x,
            y,
            pen=pg.mkPen(color, width=3),
            symbol="o" if self.settings["show_points"] else None,
            symbolSize=5,
            symbolBrush=pg.mkBrush(color),
            connect="finite",
        )
        self.plot_widget.setTitle(html_text(self.settings["title"]))
        limit = 1.2 * radial_max
        self.plot_widget.setXRange(-limit, limit, padding=0)
        self.plot_widget.setYRange(-limit, limit, padding=0)

    def _save_data(self) -> None:
        values = np.column_stack(
            (
                self.profile.base_theta_degrees,
                self.profile.base_radius,
                self.profile.base_counts,
            )
        )
        destination = save_csv(
            self,
            "Save domain polar data",
            "domain_polar",
            lambda path: np.savetxt(
                path,
                values,
                delimiter=",",
                header="theta_degrees,radius,count",
                comments="",
            ),
        )
        if destination is not None:
            say_in_window(self, f"Saved {destination}")

    def _copy_plot(self) -> None:
        image = displayed_picture(self.plot_widget, 1800)
        from PyQt6.QtWidgets import QApplication

        QApplication.clipboard().setImage(image)
        say_in_window(self, "Copied polar plot to clipboard.")

    def closeEvent(self, event) -> None:
        self.closed.emit(self)
        super().closeEvent(event)
