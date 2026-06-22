from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)


_FUNCTIONS = {
    "abs": np.abs,
    "cos": np.cos,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "sin": np.sin,
    "sqrt": np.sqrt,
    "tan": np.tan,
}
_CONSTANTS = {"e": np.e, "pi": np.pi}
_BINARY_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
)
_UNARY_OPERATORS = (ast.UAdd, ast.USub)
PROFILE_MIME_TYPE = "application/x-pyathina-dataset-id"


class ProfileDropPlotWidget(pg.PlotWidget):
    profile_ids_dropped = pyqtSignal(object)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)

    @staticmethod
    def _profile_ids(mime_data) -> list[str]:
        if not mime_data.hasFormat(PROFILE_MIME_TYPE):
            return []
        try:
            payload = bytes(mime_data.data(PROFILE_MIME_TYPE)).decode("utf-8")
            decoded = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return []
        values = decoded if isinstance(decoded, list) else [decoded]
        return [str(value) for value in values if str(value)]

    def dragEnterEvent(self, event) -> None:
        if self._profile_ids(event.mimeData()):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._profile_ids(event.mimeData()):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        profile_ids = self._profile_ids(event.mimeData())
        if profile_ids:
            self.profile_ids_dropped.emit(profile_ids)
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dropEvent(event)


def evaluate_profile_expression(
    expression: str,
    w1,
    w2=None,
    **additional_profiles,
) -> np.ndarray:
    """Evaluate a restricted numeric expression over loaded profiles."""
    text = str(expression).strip()
    if not text:
        raise ValueError("Enter an expression.")
    tree = ast.parse(text, mode="eval")
    profile_values = {"w1": np.asarray(w1, dtype=float)}
    if w2 is not None:
        profile_values["w2"] = np.asarray(w2, dtype=float)
    for name, values in additional_profiles.items():
        if not re.fullmatch(r"w[2-9][0-9]*", str(name)):
            raise ValueError(f"Invalid profile variable: {name}")
        profile_values[str(name)] = np.asarray(values, dtype=float)
    allowed_names = {*profile_values, *_FUNCTIONS, *_CONSTANTS}
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression | ast.Load | ast.Constant):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _BINARY_OPERATORS):
                raise ValueError("That operator is not supported.")
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _UNARY_OPERATORS):
                raise ValueError("That unary operator is not supported.")
            continue
        if isinstance(node, _BINARY_OPERATORS + _UNARY_OPERATORS):
            continue
        if isinstance(node, ast.Name):
            if (
                node.id not in allowed_names
                and not re.fullmatch(r"w[1-9][0-9]*", node.id)
            ):
                raise ValueError(f"Unknown name: {node.id}")
            continue
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _FUNCTIONS
                or node.keywords
            ):
                raise ValueError("Only the listed functions are supported.")
            continue
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")
    referenced_profiles = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and re.fullmatch(r"w[1-9][0-9]*", node.id)
    }
    missing = sorted(referenced_profiles - set(profile_values))
    if missing:
        raise ValueError(
            "These profile variables are not loaded: " + ", ".join(missing)
        )
    namespace = {**_FUNCTIONS, **_CONSTANTS, **profile_values}
    with np.errstate(all="ignore"):
        result = eval(
            compile(tree, "<profile-expression>", "eval"),
            {"__builtins__": {}},
            namespace,
        )
    values = np.asarray(result, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(np.asarray(w1).shape, float(values), dtype=np.float64)
    if values.shape != np.asarray(w1).shape:
        raise ValueError("The expression result must have the same length as w1.")
    return values


class FormulaDialog(QDialog):
    def __init__(self, profile_labels: list[tuple[str, str]], parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        self.setWindowTitle("Calculate line expression")
        layout = QFormLayout(self)
        hint = QLabel(
            "Available functions: "
            "log, log10, exp, sqrt, abs, sin, cos, tan, minimum, maximum."
        )
        hint.setWordWrap(True)
        layout.addRow(hint)
        variables = QLabel(
            "<br>".join(
                f"<b>{variable}</b> — {label}"
                for variable, label in profile_labels
            )
        )
        variables.setWordWrap(True)
        layout.addRow("Loaded lines:", variables)
        self.expression_edit = QLineEdit("w1")
        self.expression_edit.setPlaceholderText("Example: w1 + 2*log(w2)")
        self.name_edit = QLineEdit("calculated")
        layout.addRow("Expression:", self.expression_edit)
        layout.addRow("Result name:", self.name_edit)
        if len(profile_labels) == 1:
            warning = QLabel(
                "Only w1 is loaded. Drag saved profiles from the Data Browser "
                "onto the plot to add w2, w3, …"
            )
            warning.setStyleSheet("color: #b26a00;")
            layout.addRow(warning)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def expression(self) -> str:
        return self.expression_edit.text().strip()

    def result_name(self) -> str:
        return self.name_edit.text().strip() or "calculated"


class ProfileOperationsBar(QWidget):
    result_ready = pyqtSignal(object, object, str, object)
    remove_profile_requested = pyqtSignal(int)

    def __init__(
        self,
        plot_widget: pg.PlotWidget,
        data_provider: Callable[[], tuple[np.ndarray, np.ndarray, list]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.plot_widget = plot_widget
        self.data_provider = data_provider
        self._pending_normalization: str | None = None
        self._region: pg.LinearRegionItem | None = None
        self._removal_controls_allowed = True
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.btn_operations = QToolButton()
        self.btn_operations.setText("Operations")
        self.btn_operations.setToolTip(
            "Calculate, normalize, or offset the selected line"
        )
        self.btn_operations.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        menu = QMenu(self.btn_operations)
        formula_action = QAction("Calculate from expression…", menu)
        normalize_average_action = QAction(
            "Normalise average to one",
            menu,
        )
        zero_average_action = QAction("Pull average to zero", menu)
        mean_action = QAction("Normalize region mean to 1", menu)
        max_action = QAction("Normalize region maximum to 1", menu)
        menu.addAction(formula_action)
        menu.addSeparator()
        menu.addAction(normalize_average_action)
        menu.addAction(zero_average_action)
        menu.addSeparator()
        menu.addAction(mean_action)
        menu.addAction(max_action)
        self.btn_operations.setMenu(menu)
        self.formula_action = formula_action
        self.normalize_average_action = normalize_average_action
        self.zero_average_action = zero_average_action
        self.normalize_mean_action = mean_action
        self.normalize_max_action = max_action

        self.region_label = QLabel()
        self.region_label.setStyleSheet("color: #6a1b9a; font-weight: 600;")
        self.btn_apply = QPushButton("Apply")
        self.btn_cancel = QPushButton("Cancel")
        self.extra_profiles = QComboBox()
        self.extra_profiles.setPlaceholderText("Added lines")
        self.extra_profiles.setMinimumContentsLength(10)
        self.btn_remove_profile = QPushButton("Remove")
        self.btn_remove_profile.setEnabled(False)
        self.extra_profiles.hide()
        self.btn_remove_profile.hide()
        for widget in (self.region_label, self.btn_apply, self.btn_cancel):
            widget.hide()
        layout.addWidget(self.btn_operations)
        layout.addWidget(self.region_label)
        layout.addWidget(self.btn_apply)
        layout.addWidget(self.btn_cancel)
        layout.addWidget(self.extra_profiles)
        layout.addWidget(self.btn_remove_profile)

        formula_action.triggered.connect(self._show_formula_dialog)
        normalize_average_action.triggered.connect(
            lambda: self._apply_whole_line_mean("normalize")
        )
        zero_average_action.triggered.connect(
            lambda: self._apply_whole_line_mean("zero")
        )
        mean_action.triggered.connect(lambda: self._start_normalization("mean"))
        max_action.triggered.connect(lambda: self._start_normalization("max"))
        self.btn_apply.clicked.connect(self._apply_normalization)
        self.btn_cancel.clicked.connect(self.cancel_region_operation)
        self.btn_remove_profile.clicked.connect(self._remove_selected_profile)

    def _profile_data(self):
        x, w1, extra_profiles = self.data_provider()
        return (
            np.asarray(x, dtype=np.float64),
            np.asarray(w1, dtype=np.float64),
            [
                (
                    str(label),
                    np.asarray(profile_x, dtype=np.float64),
                    np.asarray(profile_y, dtype=np.float64),
                )
                for label, profile_x, profile_y in extra_profiles
            ],
        )

    def set_extra_profile_labels(self, labels: list[str]) -> None:
        current = self.extra_profiles.currentIndex()
        self.extra_profiles.clear()
        self.extra_profiles.addItems([str(label) for label in labels])
        if self.extra_profiles.count():
            self.extra_profiles.setCurrentIndex(
                min(max(current, 0), self.extra_profiles.count() - 1)
            )
        self.btn_remove_profile.setEnabled(self.extra_profiles.count() > 0)
        show_removal = (
            self._removal_controls_allowed
            and self.extra_profiles.count() > 0
        )
        self.extra_profiles.setVisible(show_removal)
        self.btn_remove_profile.setVisible(show_removal)

    def set_removal_controls_visible(self, visible: bool) -> None:
        self._removal_controls_allowed = bool(visible)
        show_removal = bool(visible) and self.extra_profiles.count() > 0
        self.extra_profiles.setVisible(show_removal)
        self.btn_remove_profile.setVisible(show_removal)

    def _remove_selected_profile(self) -> None:
        index = self.extra_profiles.currentIndex()
        if index >= 0:
            self.remove_profile_requested.emit(index)

    def _show_formula_dialog(self) -> None:
        x, w1, extra_profiles = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before applying an operation.",
            )
            return
        profile_labels = [("w1", "main/live line")]
        profile_labels.extend(
            (f"w{index}", label)
            for index, (label, _, _) in enumerate(extra_profiles, start=2)
        )
        dialog = FormulaDialog(profile_labels, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        aligned_profiles = {}
        for index, (label, profile_x, profile_y) in enumerate(
            extra_profiles,
            start=2,
        ):
            finite = np.isfinite(profile_x) & np.isfinite(profile_y)
            if np.count_nonzero(finite) < 2:
                QMessageBox.warning(
                    self,
                    f"Cannot use w{index}",
                    f"{label} has insufficient finite points.",
                )
                return
            order = np.argsort(profile_x[finite])
            source_x = profile_x[finite][order]
            source_y = profile_y[finite][order]
            aligned_profiles[f"w{index}"] = np.interp(
                x,
                source_x,
                source_y,
                left=np.nan,
                right=np.nan,
            )
        try:
            result = evaluate_profile_expression(
                dialog.expression(),
                w1,
                **aligned_profiles,
            )
        except (SyntaxError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Invalid line expression", str(exc))
            return
        self.result_ready.emit(
            x.copy(),
            result,
            dialog.result_name(),
            {
                "operation": "expression",
                "expression": dialog.expression(),
                "variables": ["w1", *aligned_profiles],
                "line_labels": {
                    variable: label
                    for variable, (label, _, _) in zip(
                        aligned_profiles,
                        extra_profiles,
                    )
                },
            },
        )

    def _apply_whole_line_mean(self, operation: str) -> None:
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before applying an operation.",
            )
            return
        finite = np.isfinite(w1)
        if not np.any(finite):
            QMessageBox.warning(
                self,
                "Cannot calculate average",
                "The line contains no finite values.",
            )
            return
        average = float(np.mean(w1[finite]))
        if operation == "normalize":
            if average == 0.0:
                QMessageBox.warning(
                    self,
                    "Cannot normalise",
                    "The line average is zero.",
                )
                return
            result = w1 / average
            name = "norm_average"
            details = {
                "operation": "normalize",
                "statistic": "whole_line_mean",
                "reference_value": average,
                "target_value": 1.0,
            }
        elif operation == "zero":
            result = w1 - average
            name = "zero_average"
            details = {
                "operation": "offset",
                "statistic": "whole_line_mean",
                "reference_value": average,
                "target_value": 0.0,
            }
        else:
            raise ValueError(f"Unsupported whole-line operation: {operation}")
        self.result_ready.emit(x.copy(), result, name, details)

    def _start_normalization(self, statistic: str) -> None:
        x, w1, _ = self._profile_data()
        if x.size == 0 or w1.size == 0:
            QMessageBox.information(
                self,
                "No line",
                "Plot a line before normalizing.",
            )
            return
        self.cancel_region_operation()
        finite_x = x[np.isfinite(x)]
        if finite_x.size == 0:
            return
        low, high = float(np.min(finite_x)), float(np.max(finite_x))
        span = high - low
        region = (
            (low, high)
            if span == 0
            else (low + 0.3 * span, low + 0.7 * span)
        )
        self._region = pg.LinearRegionItem(
            values=region,
            orientation="vertical",
            brush=pg.mkBrush(106, 27, 154, 45),
            pen=pg.mkPen("#6a1b9a", width=2),
            movable=True,
        )
        self._region.setZValue(80)
        self.plot_widget.addItem(self._region)
        self._pending_normalization = statistic
        self.region_label.setText(
            "Drag the purple region; normalize "
            + ("mean" if statistic == "mean" else "maximum")
            + " to 1"
        )
        for widget in (self.region_label, self.btn_apply, self.btn_cancel):
            widget.show()

    def _apply_normalization(self) -> None:
        if self._region is None or self._pending_normalization is None:
            return
        x, w1, _ = self._profile_data()
        low, high = sorted(float(value) for value in self._region.getRegion())
        mask = (x >= low) & (x <= high) & np.isfinite(w1)
        if not np.any(mask):
            QMessageBox.warning(
                self,
                "Empty region",
                "The selected region contains no finite data points.",
            )
            return
        statistic = self._pending_normalization
        reference = (
            float(np.mean(w1[mask]))
            if statistic == "mean"
            else float(np.max(w1[mask]))
        )
        if not np.isfinite(reference) or reference == 0.0:
            QMessageBox.warning(
                self,
                "Cannot normalize",
                "The selected reference value is zero or non-finite.",
            )
            return
        result = w1 / reference
        name = "norm_mean" if statistic == "mean" else "norm_max"
        details = {
            "operation": "normalize",
            "statistic": statistic,
            "region": [low, high],
            "reference_value": reference,
        }
        self.cancel_region_operation()
        self.result_ready.emit(x.copy(), result, name, details)

    def cancel_region_operation(self) -> None:
        if self._region is not None:
            self.plot_widget.removeItem(self._region)
        self._region = None
        self._pending_normalization = None
        for widget in (self.region_label, self.btn_apply, self.btn_cancel):
            widget.hide()
