from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import re
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.optimize import least_squares

from pyAthina.models import ImageStack
from pyAthina.signals import PEEMSignals
from pyAthina.viewer import (
    HistogramLevelControls,
    PEEMImageView,
    configure_histogram_toggle,
)


DEFAULT_XMLD_FIT_FUNCTION = "K0 + K1*cos(2*(x + K2))"
DEFAULT_XMLD_CONSTRAINTS = "K1 > 1e-3\nK2 > -pi/2\nK2 <= pi/2"
DEFAULT_XMLD_INITIAL_GUESSES = (-np.pi / 4.0, 0.0, np.pi / 4.0)

_FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
}
_CONSTANTS = {"pi": np.pi}
_ALLOWED_AST = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)


@dataclass(frozen=True)
class XMLDFitResult:
    coefficients: np.ndarray
    chi_square: np.ndarray
    success: np.ndarray
    parameter_names: tuple[str, ...]
    error_count: int


class XMLDFitInspectionWindow(QMainWindow):
    def __init__(
        self,
        source: ImageStack,
        result: XMLDFitResult,
        angles_radians: np.ndarray,
        fit_function: str,
        *,
        source_name: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Inspect XMLD fit - {source_name}")
        self.resize(1350, 720)
        self.source = source
        self.result = result
        self.angles = np.asarray(angles_radians, dtype=np.float64)
        self.model, _ = compile_fit_function(fit_function)
        self._updating_crosshair = False

        central = QWidget()
        outer = QVBoxLayout(central)
        self.lbl_pixel = QLabel()
        self.lbl_pixel.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        header = QHBoxLayout()
        header.addWidget(self.lbl_pixel, stretch=1)
        self.btn_hist = QPushButton("Hist")
        header.addWidget(self.btn_hist)
        outer.addLayout(header)
        content = QHBoxLayout()
        self.signals = PEEMSignals()
        self.viewer = PEEMImageView(self.signals)
        configure_histogram_toggle(
            self.btn_hist,
            self.viewer.hist,
            visible=False,
        )
        self.hist_levels = HistogramLevelControls(
            self.viewer.hist,
            parent=self,
        )
        for widget in self.hist_levels.widgets():
            header.addWidget(widget)
        self.btn_hist.toggled.connect(self.hist_levels.set_visible)
        phase_index = (
            result.parameter_names.index("K2")
            if "K2" in result.parameter_names
            else 0
        )
        phase_map = np.asarray(result.coefficients[phase_index])
        if result.parameter_names[phase_index] == "K2":
            phase_map = np.rad2deg(phase_map)
        self.viewer.set_image(
            phase_map,
            x_coords=source.x_coords,
            y_coords=source.y_coords,
            axis_labels={
                "x": source.axis_label("x"),
                "y": source.axis_label("y"),
            },
        )
        self.viewer.show_crosshair(True, reset_position=True)
        content.addWidget(self.viewer, stretch=1)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("w")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "Angle", units="deg")
        self.plot.setLabel("left", "Intensity")
        self.data_curve = self.plot.plot(
            pen=None,
            symbol="o",
            symbolSize=6,
            symbolBrush="#222222",
            name="data",
        )
        self.fit_curve = self.plot.plot(
            pen=pg.mkPen("#1565c0", width=2),
            name="fit",
        )
        content.addWidget(self.plot, stretch=1)
        outer.addLayout(content, stretch=1)
        self.setCentralWidget(central)
        self.signals.left_clicked.connect(self.inspect_physical_point)
        self.signals.crosshair_moved.connect(self.inspect_physical_point)
        x, y = self.viewer.get_crosshair_position()
        self.inspect_physical_point(x, y)

    def inspect_physical_point(self, x: float, y: float) -> None:
        if self._updating_crosshair:
            return
        column = self.source.coord_to_nearest_index("x", float(x))
        row = self.source.coord_to_nearest_index("y", float(y))
        self._updating_crosshair = True
        try:
            self.viewer.set_crosshair_position(
                float(self.source.x_coords[column]),
                float(self.source.y_coords[row]),
            )
        finally:
            self._updating_crosshair = False
        signal = np.asarray(self.source.data[:, row, column], dtype=np.float64)
        coefficients = np.asarray(
            self.result.coefficients[:, row, column],
            dtype=np.float64,
        )
        angle_degrees = np.rad2deg(self.angles)
        self.data_curve.setData(angle_degrees, signal)
        if np.all(np.isfinite(coefficients)):
            dense_angles = np.linspace(
                float(self.angles[0]),
                float(self.angles[-1]),
                256,
            )
            self.fit_curve.setData(
                np.rad2deg(dense_angles),
                self.model(dense_angles, coefficients),
            )
        else:
            self.fit_curve.setData([], [])
        coefficient_text = ", ".join(
            (
                f"{name}={np.rad2deg(value):.6g} deg"
                if name == "K2"
                else f"{name}={value:.6g}"
            )
            for name, value in zip(
                self.result.parameter_names,
                coefficients,
            )
        )
        chisq = float(self.result.chi_square[row, column])
        self.lbl_pixel.setText(
            f"Pixel (row={row}, column={column}) | {coefficient_text} | "
            f"chi-square={chisq:.6g}"
        )


def compile_fit_function(
    expression: str,
) -> tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], tuple[str, ...]]:
    normalized = str(expression).strip().replace("^", "**")
    if not normalized:
        raise ValueError("Fit function cannot be empty.")
    tree = ast.parse(normalized, mode="eval")
    parameter_indices: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST):
            raise ValueError(
                f"Unsupported syntax in fit function: {type(node).__name__}."
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id.casefold() not in _FUNCTIONS:
                raise ValueError("Only standard numeric functions are allowed.")
        if isinstance(node, ast.Name):
            name = node.id
            match = re.fullmatch(r"[Kk](\d+)", name)
            if match:
                parameter_indices.add(int(match.group(1)))
            elif name.casefold() not in {"x", *list(_FUNCTIONS), *list(_CONSTANTS)}:
                raise ValueError(f"Unknown name in fit function: {name}.")
    if not parameter_indices:
        raise ValueError("Fit function must contain at least one K parameter.")
    maximum = max(parameter_indices)
    expected = set(range(maximum + 1))
    if parameter_indices != expected:
        raise ValueError("Fit parameters must be contiguous from K0.")
    code = compile(tree, "<xmld-fit-function>", "eval")
    parameter_names = tuple(f"K{index}" for index in range(maximum + 1))

    def model(x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        namespace = {
            "x": np.asarray(x, dtype=np.float64),
            **_FUNCTIONS,
            **{name.capitalize(): function for name, function in _FUNCTIONS.items()},
            **_CONSTANTS,
            **{
                f"K{index}": float(coefficients[index])
                for index in range(len(parameter_names))
            },
            **{
                f"k{index}": float(coefficients[index])
                for index in range(len(parameter_names))
            },
        }
        return np.asarray(
            eval(code, {"__builtins__": {}}, namespace),
            dtype=np.float64,
        )

    return model, parameter_names


def parse_constraints(
    text: str,
    parameter_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(len(parameter_names), -np.inf, dtype=np.float64)
    upper = np.full(len(parameter_names), np.inf, dtype=np.float64)
    name_to_index = {
        name.casefold(): index for index, name in enumerate(parameter_names)
    }
    normalized = str(text).strip()
    assignment = re.search(r"\{(.*)\}", normalized, flags=re.DOTALL)
    if assignment is not None:
        normalized = assignment.group(1)
    entries = []
    for entry in re.split(r"[\n,;]+", normalized):
        entry = entry.strip().strip("\"'")
        if entry:
            entries.append(entry)
    pattern = re.compile(
        r"^(K\d+)\s*(<=|>=|<|>)\s*(.+)$",
        flags=re.IGNORECASE,
    )
    for entry in entries:
        match = pattern.fullmatch(entry)
        if match is None:
            raise ValueError(f"Invalid constraint: {entry!r}.")
        name, operator, value_text = match.groups()
        index = name_to_index.get(name.casefold())
        if index is None:
            raise ValueError(f"Constraint refers to unknown parameter {name}.")
        value = _safe_numeric_value(value_text)
        if operator in (">", ">="):
            lower[index] = max(lower[index], value)
        else:
            upper[index] = min(upper[index], value)
    if np.any(lower >= upper):
        raise ValueError("Each lower constraint must be below its upper constraint.")
    return lower, upper


def _safe_numeric_value(text: str) -> float:
    tree = ast.parse(str(text).strip().replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.USub,
                ast.UAdd,
                ast.Name,
                ast.Load,
                ast.Constant,
            ),
        ):
            raise ValueError(f"Invalid numeric constraint value: {text!r}.")
        if isinstance(node, ast.Name) and node.id.casefold() != "pi":
            raise ValueError(f"Invalid numeric constraint value: {text!r}.")
    return float(
        eval(
            compile(tree, "<xmld-constraint>", "eval"),
            {"__builtins__": {}},
            {"pi": np.pi},
        )
    )


def parse_initial_guesses(text: str) -> tuple[float, ...]:
    entries = [
        entry.strip()
        for entry in str(text).split(",")
        if entry.strip()
    ]
    if not entries:
        raise ValueError("Enter at least one initial K2 value.")
    values = tuple(_safe_numeric_value(entry) for entry in entries)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Initial K2 values must be finite.")
    return values


def fit_xmld_map(
    data: np.ndarray,
    angles_radians: np.ndarray,
    *,
    fit_function: str = DEFAULT_XMLD_FIT_FUNCTION,
    constraints: str = DEFAULT_XMLD_CONSTRAINTS,
    multiple_initial_values: bool = False,
    initial_guesses: tuple[float, ...] = DEFAULT_XMLD_INITIAL_GUESSES,
    num_workers: int = 1,
    progress_callback: Callable[[int, int], None] | None = None,
) -> XMLDFitResult:
    values = np.asarray(data, dtype=np.float64)
    angles = np.asarray(angles_radians, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("XMLD fitting requires a 3D stack.")
    if values.shape[0] != angles.size:
        raise ValueError("The angle axis must match the number of stack layers.")
    if angles.size < 3:
        raise ValueError("XMLD fitting requires at least three angles.")
    model, parameter_names = compile_fit_function(fit_function)
    lower, upper = parse_constraints(constraints, parameter_names)
    rows, columns = values.shape[1:]
    coefficient_maps = np.full(
        (len(parameter_names), rows, columns),
        np.nan,
        dtype=np.float64,
    )
    chi_square = np.full((rows, columns), np.nan, dtype=np.float64)
    success = np.zeros((rows, columns), dtype=bool)
    total = rows * columns

    def fit_pixel(row: int, column: int):
        signal = values[:, row, column]
        finite = np.isfinite(signal) & np.isfinite(angles)
        if np.count_nonzero(finite) < max(3, len(parameter_names)):
            return row, column, None, np.nan, False
        x = angles[finite]
        y = signal[finite]
        initial = np.zeros(len(parameter_names), dtype=np.float64)
        initial[0] = float(np.mean(y))
        if len(initial) > 1:
            initial[1] = max(0.5 * float(np.max(y) - np.min(y)), 1e-3)
        guesses = [initial]
        if multiple_initial_values and len(initial) > 2:
            guesses = []
            for phase in initial_guesses:
                candidate = initial.copy()
                candidate[2] = float(phase)
                guesses.append(candidate)
        best = None
        for guess in guesses:
            guess = np.maximum(np.minimum(guess, upper), lower)
            try:
                fitted = least_squares(
                    lambda coefficients: model(x, coefficients) - y,
                    guess,
                    bounds=(lower, upper),
                    method="trf",
                )
            except (FloatingPointError, ValueError):
                continue
            residual = model(x, fitted.x) - y
            chisq = float(np.sum(np.square(residual)))
            if np.isfinite(chisq) and (
                best is None or chisq < best[1]
            ):
                best = (np.asarray(fitted.x), chisq, bool(fitted.success))
        if best is None:
            return row, column, None, np.nan, False
        return row, column, *best

    def fit_row(row: int):
        return [fit_pixel(row, column) for column in range(columns)]

    workers = max(1, min(int(num_workers), rows))
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(fit_row, row)
            for row in range(rows)
        ]
        for future in as_completed(futures):
            row_results = future.result()
            for row, column, coefficients, chisq, fitted in row_results:
                if coefficients is not None:
                    coefficient_maps[:, row, column] = coefficients
                    chi_square[row, column] = chisq
                    success[row, column] = fitted
            done += len(row_results)
            if progress_callback is not None:
                progress_callback(done, total)
    return XMLDFitResult(
        coefficients=coefficient_maps,
        chi_square=chi_square,
        success=success,
        parameter_names=parameter_names,
        error_count=int(total - np.count_nonzero(success)),
    )
