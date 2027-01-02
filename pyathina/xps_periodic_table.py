"""Periodic-table interface for online XPS reference data."""

from __future__ import annotations

from dataclasses import dataclass
import math

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.info_cursor import log_axes
from pyathina.plot_defaults import show_grid
from pyathina.xps_database import (
    XPSLine,
    load_xps_elements,
    photoionization_curves,
    selected_xps_lines,
)


def _format_decimal(value: float | None, decimals: int = 3) -> str:
    """Format a UI number without padded trailing zeroes."""

    if value is None or not math.isfinite(float(value)):
        return ""
    text = f"{float(value):.{decimals}f}"
    return text.rstrip("0").rstrip(".")


def _format_compact(value: float | None, precision: int = 4) -> str:
    """Format compact scientific values without padded trailing zeroes."""

    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.{precision}g}"


CURVE_STYLE_PRESETS: tuple[tuple[Qt.PenStyle, str | None], ...] = (
    (Qt.PenStyle.SolidLine, None),
    (Qt.PenStyle.DashLine, None),
    (Qt.PenStyle.DotLine, None),
    (Qt.PenStyle.SolidLine, "o"),
    (Qt.PenStyle.SolidLine, "s"),
    (Qt.PenStyle.SolidLine, "t"),
    (Qt.PenStyle.DashLine, "o"),
    (Qt.PenStyle.DashLine, "s"),
    (Qt.PenStyle.DashDotLine, None),
    (Qt.PenStyle.SolidLine, "d"),
    (Qt.PenStyle.DashLine, "x"),
    (Qt.PenStyle.DashDotDotLine, "+"),
)


MAX_CURVES = 18  # of the cross-section plot

ELEMENT_COLORS: tuple[str, ...] = (
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#ff7f0e",  # orange
    "#9467bd",  # purple
    "#b58900",  # dark yellow
    "#17becf",  # cyan
    "#8c564b",  # brown
    "#e377c2",  # magenta
    "#4d4d4d",  # charcoal
)


class LegendLineSample(QWidget):
    """Small painted sample matching the cross-section plot line."""

    def __init__(
        self,
        color: str,
        style: Qt.PenStyle,
        marker: str | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self._style = style
        self._marker = marker
        self.setFixedSize(50, 16)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(self._color, 3)
        pen.setStyle(self._style)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        y = self.height() / 2
        painter.drawLine(3, int(y), self.width() - 3, int(y))
        if self._marker is not None:
            self._draw_marker(painter, self.width() / 2, y)

    def _draw_marker(self, painter: QPainter, x: float, y: float) -> None:
        size = 4.0
        painter.setPen(QPen(self._color, 2))
        painter.setBrush(self._color)
        if self._marker == "o":
            painter.drawEllipse(QRectF(x - size, y - size, size * 2, size * 2))
        elif self._marker == "s":
            painter.drawRect(QRectF(x - size, y - size, size * 2, size * 2))
        elif self._marker == "t":
            points = QPolygonF()
            points.append(QPointF(x, y - size))
            points.append(QPointF(x - size, y + size))
            points.append(QPointF(x + size, y + size))
            painter.drawPolygon(points)
        elif self._marker == "d":
            points = QPolygonF()
            points.append(QPointF(x, y - size))
            points.append(QPointF(x - size, y))
            points.append(QPointF(x, y + size))
            points.append(QPointF(x + size, y))
            painter.drawPolygon(points)
        elif self._marker == "+":
            painter.drawLine(int(x - size), int(y), int(x + size), int(y))
            painter.drawLine(int(x), int(y - size), int(x), int(y + size))
        elif self._marker == "x":
            painter.drawLine(int(x - size), int(y - size), int(x + size), int(y + size))
            painter.drawLine(int(x - size), int(y + size), int(x + size), int(y - size))


@dataclass(frozen=True)
class PeriodicPosition:
    symbol: str
    group: int
    period: int


PERIODIC_POSITIONS: tuple[PeriodicPosition, ...] = (
    PeriodicPosition("H", 1, 1),
    PeriodicPosition("He", 18, 1),
    PeriodicPosition("Li", 1, 2),
    PeriodicPosition("Be", 2, 2),
    PeriodicPosition("B", 13, 2),
    PeriodicPosition("C", 14, 2),
    PeriodicPosition("N", 15, 2),
    PeriodicPosition("O", 16, 2),
    PeriodicPosition("F", 17, 2),
    PeriodicPosition("Ne", 18, 2),
    PeriodicPosition("Na", 1, 3),
    PeriodicPosition("Mg", 2, 3),
    PeriodicPosition("Al", 13, 3),
    PeriodicPosition("Si", 14, 3),
    PeriodicPosition("P", 15, 3),
    PeriodicPosition("S", 16, 3),
    PeriodicPosition("Cl", 17, 3),
    PeriodicPosition("Ar", 18, 3),
    PeriodicPosition("K", 1, 4),
    PeriodicPosition("Ca", 2, 4),
    PeriodicPosition("Sc", 3, 4),
    PeriodicPosition("Ti", 4, 4),
    PeriodicPosition("V", 5, 4),
    PeriodicPosition("Cr", 6, 4),
    PeriodicPosition("Mn", 7, 4),
    PeriodicPosition("Fe", 8, 4),
    PeriodicPosition("Co", 9, 4),
    PeriodicPosition("Ni", 10, 4),
    PeriodicPosition("Cu", 11, 4),
    PeriodicPosition("Zn", 12, 4),
    PeriodicPosition("Ga", 13, 4),
    PeriodicPosition("Ge", 14, 4),
    PeriodicPosition("As", 15, 4),
    PeriodicPosition("Se", 16, 4),
    PeriodicPosition("Br", 17, 4),
    PeriodicPosition("Kr", 18, 4),
    PeriodicPosition("Rb", 1, 5),
    PeriodicPosition("Sr", 2, 5),
    PeriodicPosition("Y", 3, 5),
    PeriodicPosition("Zr", 4, 5),
    PeriodicPosition("Nb", 5, 5),
    PeriodicPosition("Mo", 6, 5),
    PeriodicPosition("Tc", 7, 5),
    PeriodicPosition("Ru", 8, 5),
    PeriodicPosition("Rh", 9, 5),
    PeriodicPosition("Pd", 10, 5),
    PeriodicPosition("Ag", 11, 5),
    PeriodicPosition("Cd", 12, 5),
    PeriodicPosition("In", 13, 5),
    PeriodicPosition("Sn", 14, 5),
    PeriodicPosition("Sb", 15, 5),
    PeriodicPosition("Te", 16, 5),
    PeriodicPosition("I", 17, 5),
    PeriodicPosition("Xe", 18, 5),
    PeriodicPosition("Cs", 1, 6),
    PeriodicPosition("Ba", 2, 6),
    PeriodicPosition("La", 3, 8),
    PeriodicPosition("Ce", 4, 8),
    PeriodicPosition("Pr", 5, 8),
    PeriodicPosition("Nd", 6, 8),
    PeriodicPosition("Pm", 7, 8),
    PeriodicPosition("Sm", 8, 8),
    PeriodicPosition("Eu", 9, 8),
    PeriodicPosition("Gd", 10, 8),
    PeriodicPosition("Tb", 11, 8),
    PeriodicPosition("Dy", 12, 8),
    PeriodicPosition("Ho", 13, 8),
    PeriodicPosition("Er", 14, 8),
    PeriodicPosition("Tm", 15, 8),
    PeriodicPosition("Yb", 16, 8),
    PeriodicPosition("Lu", 17, 8),
    PeriodicPosition("Hf", 4, 6),
    PeriodicPosition("Ta", 5, 6),
    PeriodicPosition("W", 6, 6),
    PeriodicPosition("Re", 7, 6),
    PeriodicPosition("Os", 8, 6),
    PeriodicPosition("Ir", 9, 6),
    PeriodicPosition("Pt", 10, 6),
    PeriodicPosition("Au", 11, 6),
    PeriodicPosition("Hg", 12, 6),
    PeriodicPosition("Tl", 13, 6),
    PeriodicPosition("Pb", 14, 6),
    PeriodicPosition("Bi", 15, 6),
    PeriodicPosition("Po", 16, 6),
    PeriodicPosition("At", 17, 6),
    PeriodicPosition("Rn", 18, 6),
    PeriodicPosition("Fr", 1, 7),
    PeriodicPosition("Ra", 2, 7),
    PeriodicPosition("Ac", 3, 9),
    PeriodicPosition("Th", 4, 9),
    PeriodicPosition("Pa", 5, 9),
    PeriodicPosition("U", 6, 9),
)


ELEMENT_NAMES: dict[str, str] = {
    "H": "Hydrogen",
    "He": "Helium",
    "Li": "Lithium",
    "Be": "Beryllium",
    "B": "Boron",
    "C": "Carbon",
    "N": "Nitrogen",
    "O": "Oxygen",
    "F": "Fluorine",
    "Ne": "Neon",
    "Na": "Sodium",
    "Mg": "Magnesium",
    "Al": "Aluminium",
    "Si": "Silicon",
    "P": "Phosphorus",
    "S": "Sulfur",
    "Cl": "Chlorine",
    "Ar": "Argon",
    "K": "Potassium",
    "Ca": "Calcium",
    "Sc": "Scandium",
    "Ti": "Titanium",
    "V": "Vanadium",
    "Cr": "Chromium",
    "Mn": "Manganese",
    "Fe": "Iron",
    "Co": "Cobalt",
    "Ni": "Nickel",
    "Cu": "Copper",
    "Zn": "Zinc",
    "Ga": "Gallium",
    "Ge": "Germanium",
    "As": "Arsenic",
    "Se": "Selenium",
    "Br": "Bromine",
    "Kr": "Krypton",
    "Rb": "Rubidium",
    "Sr": "Strontium",
    "Y": "Yttrium",
    "Zr": "Zirconium",
    "Nb": "Niobium",
    "Mo": "Molybdenum",
    "Tc": "Technetium",
    "Ru": "Ruthenium",
    "Rh": "Rhodium",
    "Pd": "Palladium",
    "Ag": "Silver",
    "Cd": "Cadmium",
    "In": "Indium",
    "Sn": "Tin",
    "Sb": "Antimony",
    "Te": "Tellurium",
    "I": "Iodine",
    "Xe": "Xenon",
    "Cs": "Caesium",
    "Ba": "Barium",
    "La": "Lanthanum",
    "Ce": "Cerium",
    "Pr": "Praseodymium",
    "Nd": "Neodymium",
    "Pm": "Promethium",
    "Sm": "Samarium",
    "Eu": "Europium",
    "Gd": "Gadolinium",
    "Tb": "Terbium",
    "Dy": "Dysprosium",
    "Ho": "Holmium",
    "Er": "Erbium",
    "Tm": "Thulium",
    "Yb": "Ytterbium",
    "Lu": "Lutetium",
    "Hf": "Hafnium",
    "Ta": "Tantalum",
    "W": "Tungsten",
    "Re": "Rhenium",
    "Os": "Osmium",
    "Ir": "Iridium",
    "Pt": "Platinum",
    "Au": "Gold",
    "Hg": "Mercury",
    "Tl": "Thallium",
    "Pb": "Lead",
    "Bi": "Bismuth",
    "Po": "Polonium",
    "At": "Astatine",
    "Rn": "Radon",
    "Fr": "Francium",
    "Ra": "Radium",
    "Ac": "Actinium",
    "Th": "Thorium",
    "Pa": "Protactinium",
    "U": "Uranium",
}


ELEMENT_NUMBERS: dict[str, int] = {
    symbol: index + 1 for index, symbol in enumerate(ELEMENT_NAMES)
}


ELEMENT_CATEGORIES: dict[str, str] = {
    **dict.fromkeys(["Li", "Na", "K", "Rb", "Cs", "Fr"], "alkali"),
    **dict.fromkeys(["Be", "Mg", "Ca", "Sr", "Ba", "Ra"], "alkaline"),
    **dict.fromkeys(
        [
            "Sc",
            "Ti",
            "V",
            "Cr",
            "Mn",
            "Fe",
            "Co",
            "Ni",
            "Cu",
            "Zn",
            "Y",
            "Zr",
            "Nb",
            "Mo",
            "Tc",
            "Ru",
            "Rh",
            "Pd",
            "Ag",
            "Cd",
            "Hf",
            "Ta",
            "W",
            "Re",
            "Os",
            "Ir",
            "Pt",
            "Au",
            "Hg",
        ],
        "transition",
    ),
    **dict.fromkeys(["Al", "Ga", "In", "Sn", "Tl", "Pb", "Bi"], "post"),
    **dict.fromkeys(["B", "Si", "Ge", "As", "Sb", "Te", "Po", "At"], "metalloid"),
    **dict.fromkeys(["H", "C", "N", "O", "P", "S", "Se"], "nonmetal"),
    **dict.fromkeys(["F", "Cl", "Br", "I"], "halogen"),
    **dict.fromkeys(["He", "Ne", "Ar", "Kr", "Xe", "Rn"], "noble"),
    **dict.fromkeys(
        ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"],
        "lanthanide",
    ),
    **dict.fromkeys(["Ac", "Th", "Pa", "U"], "actinide"),
}


ELEMENT_STYLE: dict[str, tuple[str, str, str]] = {
    "alkali": ("#d4f5fa", "#006f86", "#8ccfd9"),
    "alkaline": ("#ffe3e7", "#d00232", "#f2a6b0"),
    "transition": ("#eadcff", "#5a31e6", "#c6b3ee"),
    "post": ("#d4f6e5", "#004f16", "#9edebd"),
    "metalloid": ("#fff1d3", "#995c00", "#e5c176"),
    "nonmetal": ("#dceafe", "#0060df", "#a9c8f3"),
    "halogen": ("#d8ebff", "#0060df", "#a9c8f3"),
    "noble": ("#ffe2ec", "#c81e5c", "#efadc6"),
    "lanthanide": ("#d7f0ff", "#003d63", "#9bcfe8"),
    "actinide": ("#ffe4cf", "#c33200", "#efa87f"),
}


class CompactPeriodicTableWidget(QWidget):
    """Scalable compact periodic table with no layout gaps between cells."""

    selection_changed = pyqtSignal(str, bool)

    def __init__(self, element_symbols: set[str], parent=None) -> None:
        super().__init__(parent)
        self._element_symbols = set(element_symbols)
        self._positions = {
            position.symbol: position for position in PERIODIC_POSITIONS
        }
        self._selected: set[str] = set()
        self._filter = ""
        self.setMinimumSize(520, 310)
        self.setMouseTracking(True)

    def sizeHint(self) -> QSize:
        return QSize(660, 360)

    def set_filter(self, text: str) -> None:
        self._filter = str(text).strip().casefold()
        self.update()

    def set_selected_symbols(self, symbols: set[str]) -> None:
        self._selected = set(symbols)
        self.update()

    def clear_selection(self) -> None:
        if not self._selected:
            return
        for symbol in sorted(self._selected):
            self.selection_changed.emit(symbol, False)
        self._selected.clear()
        self.update()

    def _layout_metrics(self) -> tuple[float, float, float, float, float]:
        width = max(1, self.width())
        height = max(1, self.height())
        label_cols = 3.0
        total_cols = 18.0
        total_rows = 9.2
        cell = min(width / total_cols, height / total_rows)
        cell = max(18.0, cell)
        origin_x = max(0.0, (width - total_cols * cell) / 2.0)
        origin_y = max(0.0, (height - total_rows * cell) / 2.0)
        return origin_x, origin_y, cell, label_cols, total_cols

    def _rect_for_position(self, position: PeriodicPosition) -> QRectF:
        origin_x, origin_y, cell, label_cols, _total_cols = self._layout_metrics()
        row = position.period - 1
        col = position.group - 1
        if position.period in {8, 9}:
            col = label_cols + position.group - 3
        return QRectF(
            origin_x + col * cell,
            origin_y + row * cell,
            cell,
            cell,
        )

    def _symbol_at(self, point) -> str | None:
        for symbol, position in self._positions.items():
            if symbol not in self._element_symbols:
                continue
            if self._filter and self._filter not in symbol.casefold():
                continue
            if self._rect_for_position(position).contains(point):
                return symbol
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        symbol = self._symbol_at(event.position())
        if symbol is None:
            return
        selected = symbol not in self._selected
        if selected:
            self._selected.add(symbol)
        else:
            self._selected.discard(symbol)
        self.selection_changed.emit(symbol, selected)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QColor("#4b4b4b"))
        origin_x, origin_y, cell, label_cols, _total_cols = self._layout_metrics()
        number_font = QFont(self.font())
        number_font.setBold(True)
        number_font.setPixelSize(max(7, int(cell * 0.18)))
        symbol_font = QFont(self.font())
        symbol_font.setBold(True)
        symbol_font.setPixelSize(max(12, int(cell * 0.43)))
        name_font = QFont(self.font())
        name_font.setBold(False)
        name_font.setPixelSize(max(7, int(cell * 0.17)))
        for symbol, position in self._positions.items():
            if symbol not in self._element_symbols:
                continue
            if self._filter and self._filter not in symbol.casefold():
                continue
            rect = self._rect_for_position(position)
            category = ELEMENT_CATEGORIES.get(symbol, "post")
            fill, text_color, border_color = ELEMENT_STYLE[category]
            painter.setPen(
                QPen(
                    QColor("#d34242") if symbol in self._selected else QColor(border_color),
                    max(1, int(cell * (0.055 if symbol in self._selected else 0.025))),
                )
            )
            painter.setBrush(QColor(fill))
            painter.drawRect(rect)
            if symbol in self._selected:
                painter.fillRect(rect.adjusted(2, 2, -2, -2), QColor(255, 190, 190, 90))

            painter.setPen(QColor(text_color))
            painter.setFont(number_font)
            painter.drawText(
                rect.adjusted(3, 1, -3, -cell * 0.68),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                str(ELEMENT_NUMBERS.get(symbol, "")),
            )

            painter.setFont(symbol_font)
            painter.drawText(
                rect.adjusted(1, cell * 0.22, -1, -cell * 0.22),
                Qt.AlignmentFlag.AlignCenter,
                symbol,
            )

            painter.setFont(name_font)
            metrics = QFontMetrics(name_font)
            name = metrics.elidedText(
                ELEMENT_NAMES.get(symbol, ""),
                Qt.TextElideMode.ElideRight,
                max(1, int(rect.width() - 6)),
            )
            painter.drawText(
                QRectF(rect.left() + 3, rect.bottom() - cell * 0.23, rect.width() - 6, cell * 0.20),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                name,
            )

        label_font = QFont(self.font())
        label_font.setBold(True)
        label_font.setPixelSize(max(9, int(cell * 0.32)))
        painter.setFont(label_font)
        painter.setPen(QColor("#e0e0e0"))
        label_width = label_cols * cell - 4
        painter.drawText(
            QRectF(origin_x, origin_y + 7 * cell, label_width, cell),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "Lanthanides",
        )
        painter.drawText(
            QRectF(origin_x, origin_y + 8 * cell, label_width, cell),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "Actinides",
        )


class XPSPeriodicTableWindow(QMainWindow):
    """Reference-data window with a selectable periodic table."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Photoemission database")
        self.resize(1500, 700)
        self._elements = {element.symbol: element for element in load_xps_elements()}
        self._selected: set[str] = set()
        self._build_ui()
        self._refresh()

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_periodic_table_panel())
        splitter.addWidget(self._build_reference_panel())
        splitter.setSizes([960, 540])
        self.setCentralWidget(splitter)

    def _build_periodic_table_panel(self) -> QWidget:
        outer = QWidget()
        outer.setStyleSheet(
            """
            QWidget { background: #4b4b4b; color: #f0f0f0; }
            QLineEdit { background: #f7f7f7; color: #222; padding: 2px 4px; }
            QPushButton { background: #ead2de; color: #111; padding: 2px 10px; }
            QGroupBox#displayPanel {
                background: #dddddd;
                color: #111;
                border: 1px solid #c8c8c8;
                border-radius: 4px;
                margin-top: 0;
                padding: 4px;
            }
            QGroupBox#displayPanel::title {
                subcontrol-origin: padding;
                subcontrol-position: top left;
                left: 6px;
                top: 4px;
                padding: 0;
            }
            QGroupBox#displayPanel QLabel,
            QGroupBox#displayPanel QRadioButton,
            QGroupBox#displayPanel QCheckBox {
                background: transparent;
                color: #111;
            }
            QGroupBox#displayPanel QDoubleSpinBox {
                background: #ffffff;
                color: #111;
            }
            QLabel#caption { color: #d8d8d8; font-weight: 600; }
            """
        )
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        layout.addWidget(self._build_display_controls())

        top_row = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter")
        self.search_edit.textChanged.connect(self._apply_filter)
        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.clear_selection)
        top_row.addWidget(self.search_edit, stretch=1)
        top_row.addWidget(clear_button)
        layout.addLayout(top_row)

        self.periodic_table = CompactPeriodicTableWidget(set(self._elements), outer)
        self.periodic_table.selection_changed.connect(self._toggle_element)
        layout.addWidget(self.periodic_table, stretch=1)

        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        self.selection_label.setObjectName("caption")
        layout.addWidget(self.selection_label)
        return outer

    def _build_display_controls(self) -> QGroupBox:
        controls = QGroupBox("Display")
        controls.setObjectName("displayPanel")
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(8, 22, 8, 8)
        controls_layout.setHorizontalSpacing(5)
        controls_layout.setVerticalSpacing(3)
        self.be_mode = QRadioButton("BE")
        self.ke_mode = QRadioButton("KE")
        self.ke_mode.setChecked(True)
        self.be_mode.toggled.connect(self._refresh)
        self.ke_mode.toggled.connect(self._refresh)
        self.photon_spin = QDoubleSpinBox()
        self.photon_spin.setRange(0.0, 100000.0)
        self.photon_spin.setDecimals(2)
        self.photon_spin.setValue(1486.6)
        self.photon_spin.setSuffix(" eV")
        self.photon_spin.valueChanged.connect(self._refresh)
        self.work_spin = QDoubleSpinBox()
        self.work_spin.setRange(0.0, 50.0)
        self.work_spin.setDecimals(2)
        self.work_spin.setValue(4.5)
        self.work_spin.setSuffix(" eV")
        self.work_spin.valueChanged.connect(self._refresh)
        self.low_spin = QDoubleSpinBox()
        self.low_spin.setRange(-100000.0, 100000.0)
        self.low_spin.setValue(20.0)
        self.low_spin.setSuffix(" eV")
        self.low_spin.valueChanged.connect(self._refresh)
        self.high_spin = QDoubleSpinBox()
        self.high_spin.setRange(-100000.0, 100000.0)
        self.high_spin.setValue(300.0)
        self.high_spin.setSuffix(" eV")
        self.high_spin.valueChanged.connect(self._refresh)
        self.core_check = QCheckBox("Core levels")
        self.core_check.setChecked(True)
        self.core_check.toggled.connect(self._refresh)
        self.auger_check = QCheckBox("Auger")
        self.auger_check.setChecked(True)
        self.auger_check.toggled.connect(self._refresh)
        self.cross_section_check = QCheckBox("Cross sections")
        self.cross_section_check.setChecked(True)
        self.cross_section_check.toggled.connect(self._refresh)
        for widget in (
            self.be_mode,
            self.ke_mode,
            self.core_check,
            self.auger_check,
            self.cross_section_check,
        ):
            widget.setMaximumWidth(max(135, widget.sizeHint().width()))

        controls_layout.addWidget(QLabel("hv"), 0, 0)
        controls_layout.addWidget(self.photon_spin, 0, 1)
        controls_layout.addWidget(self.be_mode, 0, 3)
        controls_layout.addWidget(self.ke_mode, 0, 4)
        wf_label = QLabel("w<sub>f</sub>")
        controls_layout.addWidget(wf_label, 1, 0)
        controls_layout.addWidget(self.work_spin, 1, 1)
        controls_layout.addWidget(self.core_check, 1, 3)
        controls_layout.addWidget(self.auger_check, 1, 4)
        controls_layout.addWidget(QLabel("Range"), 2, 0)
        controls_layout.addWidget(self.low_spin, 2, 1)
        controls_layout.addWidget(self.high_spin, 2, 2)
        controls_layout.addWidget(self.cross_section_check, 2, 4)
        controls_layout.setColumnStretch(2, 1)
        for spin in (
            self.photon_spin,
            self.work_spin,
            self.low_spin,
            self.high_spin,
        ):
            # At least what its longest number takes (Qt's own smallest width):
            # with less, 1253.62 eV was read as 253.62.
            spin.setMaximumWidth(max(150, spin.minimumSizeHint().width()))
        return controls

    def _build_reference_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Element", "Type", "Line", "KE", "BE", "RSF", "CS@hv"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.cross_section_plot = pg.PlotWidget(axisItems=look_axes())
        self.cross_section_plot.setMinimumHeight(145)
        show_grid(self.cross_section_plot, alpha=0.28)
        self.cross_section_plot.setLogMode(x=False, y=True)
        self.cross_section_plot.setLabel("bottom", "Photon energy (eV)")
        self.cross_section_plot.setLabel("left", "Cross section (Mbarn)")
        plot_item = self.cross_section_plot.getPlotItem()
        plot_item.showAxis("top")
        plot_item.showAxis("right")
        for axis_name in ("right", "top"):
            plot_item.getAxis(axis_name).setStyle(showValues=False)
        self.refresh_look()
        self._cross_section_items = []
        self._cross_section_data_bounds: tuple[float, float, float, float] | None = None
        self.cross_section_look = GraphLook(self, plot_item, autoscale=self._show_all_cross_sections)
        self.crosshair_v = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#c22", width=1, style=Qt.PenStyle.DashLine),
        )
        self.crosshair_h = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen("#c22", width=1, style=Qt.PenStyle.DashLine),
        )
        self.crosshair_label = pg.TextItem(
            color="#c22",
            anchor=(0, 1),
            fill=pg.mkBrush(255, 255, 255, 220),
        )
        for item in (self.crosshair_v, self.crosshair_h, self.crosshair_label):
            self.cross_section_plot.addItem(item, ignoreBounds=True)
            item.hide()
        self._crosshair_proxy = pg.SignalProxy(
            self.cross_section_plot.scene().sigMouseMoved,
            rateLimit=60,
            slot=self._on_cross_section_mouse_moved,
        )

        self.table_plot_splitter = QSplitter(Qt.Orientation.Vertical)
        self.table_plot_splitter.addWidget(self.table)
        self.table_plot_splitter.addWidget(self.cross_section_plot)

        self.legend_scroll = QScrollArea()
        self.legend_scroll.setWidgetResizable(True)
        self.legend_scroll.setMinimumHeight(48)
        self.legend_scroll.setFrameShape(QFrame.Shape.StyledPanel)
        self.legend_widget = QWidget()
        self.legend_layout = QGridLayout(self.legend_widget)
        self.legend_layout.setContentsMargins(8, 4, 8, 4)
        self.legend_layout.setHorizontalSpacing(14)
        self.legend_layout.setVerticalSpacing(1)
        self.legend_scroll.setWidget(self.legend_widget)
        self.table_plot_splitter.addWidget(self.legend_scroll)
        self.table_plot_splitter.setSizes([160, 390, 80])
        self.table_plot_splitter.setChildrenCollapsible(False)
        layout.addWidget(self.table_plot_splitter, stretch=1)
        return panel

    def _toggle_element(self, symbol: str, checked: bool) -> None:
        if checked:
            self._selected.add(symbol)
        else:
            self._selected.discard(symbol)
        self._refresh()

    def clear_selection(self) -> None:
        self._selected.clear()
        self.periodic_table.set_selected_symbols(set())
        self._refresh()

    def _apply_filter(self) -> None:
        self.periodic_table.set_filter(self.search_edit.text())

    def _line_rows(self) -> list[tuple[XPSLine, float]]:
        kinetic_mode = self.ke_mode.isChecked()
        low = min(self.low_spin.value(), self.high_spin.value())
        high = max(self.low_spin.value(), self.high_spin.value())
        rows: list[tuple[XPSLine, float]] = []
        for line in selected_xps_lines(
            sorted(self._selected, key=lambda symbol: self._elements[symbol].atomic_number),
            include_core=self.core_check.isChecked(),
            include_auger=self.auger_check.isChecked(),
        ):
            energy = line.display_energy(
                kinetic_mode=kinetic_mode,
                photon_energy_ev=self.photon_spin.value(),
                work_function_ev=self.work_spin.value(),
            )
            if energy is None or not (low <= energy <= high):
                continue
            rows.append((line, energy))
        rows.sort(key=lambda item: (item[0].element, item[1], item[0].transition))
        return rows

    def _refresh(self) -> None:
        selected = sorted(
            self._selected, key=lambda symbol: self._elements[symbol].atomic_number
        )
        self.periodic_table.set_selected_symbols(set(selected))
        self.selection_label.setText(
            "Selected: " + ", ".join(selected) if selected else "Selected: none"
        )
        rows = self._line_rows()
        self.table.setRowCount(len(rows))
        energy_label = "KE" if self.ke_mode.isChecked() else "BE"
        self.table.horizontalHeaderItem(3).setText(energy_label)
        for row, (line, display_energy) in enumerate(rows):
            cross_section = line.photoionization_cross_section(self.photon_spin.value())
            values = [
                line.element,
                "Core" if line.kind == "core" else "Auger",
                line.transition,
                _format_decimal(display_energy),
                _format_decimal(line.binding_energy_ev),
                _format_compact(line.relative_sensitivity),
                _format_compact(cross_section),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, line)
                if line.kind == "auger":
                    item.setBackground(QColor("#eeeeee"))
                self.table.setItem(row, column, item)
        self._update_cross_section_plot()

    def refresh_look(self) -> None:
        """The cross sections are drawn black on white in any appearance."""
        self.cross_section_plot.setBackground("w")
        axis_pen = pg.mkPen("#111111", width=2)
        for axis_name in ("left", "bottom", "right", "top"):
            axis = self.cross_section_plot.getPlotItem().getAxis(axis_name)
            axis.setPen(axis_pen)
            axis.setTextPen("#111111")

    def _update_cross_section_plot(self) -> None:
        for item in self._cross_section_items:
            self.cross_section_plot.removeItem(item)
        self._cross_section_items = []
        self._clear_cross_section_legend()
        self._cross_section_data_bounds = None
        self.cross_section_plot.setVisible(self.cross_section_check.isChecked())
        if not self.cross_section_check.isChecked():
            self._set_crosshair_visible(False)
            return
        plotted = left_out = 0
        symbols = sorted(
            self._selected, key=lambda symbol: self._elements[symbol].atomic_number
        )
        element_styles = {
            symbol: CURVE_STYLE_PRESETS[index % len(CURVE_STYLE_PRESETS)]
            for index, symbol in enumerate(symbols)
        }
        color_index_by_element = {symbol: 0 for symbol in symbols}
        curves = photoionization_curves()
        x_values: list[float] = []
        y_values: list[float] = []
        for element, orbital in sorted(curves):
            if element not in symbols:
                continue
            curve = curves[(element, orbital)]
            valid = curve.cross_section > 0
            if not valid.any():
                continue
            if plotted == MAX_CURVES:
                left_out += 1
                continue
            x = curve.photon_energy_ev[valid]
            y = curve.cross_section[valid]
            line_style, marker = element_styles[element]
            color_index = color_index_by_element[element]
            color = ELEMENT_COLORS[color_index % len(ELEMENT_COLORS)]
            pen = pg.mkPen(color, width=5.2, style=line_style)
            item = self.cross_section_plot.plot(
                x,
                y,
                pen=pen,
            )
            self._cross_section_items.append(item)
            if marker is not None:
                marker_item = self._add_curve_markers(x, y, color, marker)
                self._cross_section_items.append(marker_item)
            self._add_cross_section_legend_entry(
                f"{element}{orbital}",
                color,
                line_style,
                marker,
            )
            x_values.extend((float(x.min()), float(x.max())))
            y_values.extend((float(y.min()), float(y.max())))
            color_index_by_element[element] += 1
            plotted += 1
        if left_out:
            note = QLabel(
                f"{left_out} more {'curve is' if left_out == 1 else 'curves are'} not drawn "
                f"(at most {MAX_CURVES}): choose fewer elements",
                self.legend_widget,
            )
            note.setStyleSheet("color: #111111; font-size: 13px;")
            self.legend_layout.addWidget(note, 0, 0, 1, 6)
        if x_values and y_values:
            x_min = max(0.0, min(x_values))
            x_max = max(x_values)
            y_min = max(min(y_values), 1e-300)
            y_max = max(y_values)
            self._cross_section_data_bounds = (x_min, x_max, y_min, y_max)
            self._show_all_cross_sections()

    def _show_all_cross_sections(self) -> None:
        if self._cross_section_data_bounds is None:
            return
        ends = self._cross_section_data_bounds
        across, up = ends[:2], ends[2:]
        logs = log_axes(self.cross_section_plot.getPlotItem())
        if logs[0]:  # (a log axis has no zero)
            across = tuple(math.log10(max(end, 1.0)) for end in across)
        if logs[1]:
            up = math.log10(up[0]) - 0.08, math.log10(up[1]) + 0.08
        self.cross_section_plot.setXRange(*across, padding=0)
        self.cross_section_plot.setYRange(*up, padding=0)

    def _add_curve_markers(self, x, y, color: str, marker: str):
        step = max(1, len(x) // 38)
        return self.cross_section_plot.plot(
            x[::step],
            y[::step],
            pen=None,
            symbol=marker,
            symbolSize=7,
            symbolPen=pg.mkPen(color, width=1.6),
            symbolBrush=pg.mkBrush(color),
        )

    def _clear_cross_section_legend(self) -> None:
        while self.legend_layout.count():
            item = self.legend_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _add_cross_section_legend_entry(
        self,
        label_text: str,
        color: str,
        line_style: Qt.PenStyle,
        marker: str | None,
    ) -> None:
        index = self.legend_layout.count() // 2
        row = 1 + index // 3  # the first row: what is left out
        column = (index % 3) * 2
        sample = LegendLineSample(color, line_style, marker, self.legend_widget)
        label = QLabel(label_text, self.legend_widget)
        label.setStyleSheet("color: #111111; font-size: 13px;")
        self.legend_layout.addWidget(sample, row, column)
        self.legend_layout.addWidget(label, row, column + 1)

    def _set_crosshair_visible(self, visible: bool) -> None:
        for item in (self.crosshair_v, self.crosshair_h, self.crosshair_label):
            item.setVisible(visible)

    def _on_cross_section_mouse_moved(self, event) -> None:
        if not self.cross_section_check.isChecked() or self._cross_section_data_bounds is None:
            self._set_crosshair_visible(False)
            return
        position = event[0]
        plot_item = self.cross_section_plot.getPlotItem()
        if not plot_item.vb.sceneBoundingRect().contains(position):
            self._set_crosshair_visible(False)
            return
        point = plot_item.vb.mapSceneToView(position)
        if not (math.isfinite(point.x()) and math.isfinite(point.y())):
            self._set_crosshair_visible(False)
            return
        energy_ev, cross_section = (
            10.0**place if log else float(place) for place, log in zip((point.x(), point.y()), log_axes(plot_item))
        )
        x_min_data, x_max_data, y_min_data, y_max_data = self._cross_section_data_bounds
        if not (x_min_data <= energy_ev <= x_max_data):
            self._set_crosshair_visible(False)
            return
        if not (y_min_data <= cross_section <= y_max_data):
            self._set_crosshair_visible(False)
            return
        if not math.isfinite(cross_section) or cross_section <= 0:
            self._set_crosshair_visible(False)
            return
        across, up = float(point.x()), float(point.y())
        self.crosshair_v.setPos(across)
        self.crosshair_h.setPos(up)
        view_range = plot_item.vb.viewRange()
        x_min, x_max = view_range[0]
        y_min, y_max = view_range[1]
        x_pad = (x_max - x_min) * 0.015
        y_pad = (y_max - y_min) * 0.035
        label_x = min(max(across + x_pad, x_min + x_pad), x_max - x_pad)
        label_y = min(max(up - y_pad, y_min + y_pad), y_max - y_pad)
        anchor_x = 1 if label_x > (x_min + x_max) / 2 else 0
        anchor_y = 0 if label_y < up else 1
        self.crosshair_label.setAnchor((anchor_x, anchor_y))
        self.crosshair_label.setText(
            f"{_format_compact(energy_ev)} eV\n{_format_compact(cross_section)} Mbarn"
        )
        self.crosshair_label.setPos(label_x, label_y)
        self._set_crosshair_visible(True)

__all__ = ["XPSPeriodicTableWindow"]
