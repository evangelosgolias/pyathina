"""Interactive robust PCA background extraction by matrix decomposition."""

from __future__ import annotations

import importlib.util
import logging
from copy import deepcopy
from threading import Event
from typing import Callable

import numpy as np
import pyqtgraph as pg
from scipy import ndimage
from scipy.sparse.linalg import svds
from PyQt6.QtCore import QObject, QRectF, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.models import ImageStack
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.resampling import nearest_fill
from pyathina.viewer import (
    VisibleHistogramImageItem,
    _coord_edges,
    image_axis_items,
    install_layer_wheel_control,
    put_x_axis_on_top,
)


LOGGER = logging.getLogger(__name__)

# scikit-learn is imported on first use: it took ~0.3 s of every startup.
SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None


def randomized_svd(matrix, **kwargs):
    from sklearn.utils.extmath import randomized_svd as sklearn_randomized_svd

    return sklearn_randomized_svd(matrix, **kwargs)


# A matrix this elongated (e.g. 40 layers x 1M pixels) is thresholded through
# its small Gram matrix: the same result as a full SVD (to ~1e-8 in the
# decomposition) but many times faster.
GRAM_ASPECT_RATIO = 4
GRAM_MAX_SIDE = 4096


def _gram_singular_value_threshold(
    matrix: np.ndarray,
    threshold: float,
    cap: int,
) -> tuple[np.ndarray, int]:
    """Singular value thresholding via the eigenvectors of M·Mᵀ (or Mᵀ·M).

    With M = U S Vᵀ, the shrunk matrix U (S - t)₊ Vᵀ equals
    U diag(1 - t/s)₊ Uᵀ M, so only the small side's eigenvectors are needed.
    """
    wide = matrix.shape[0] <= matrix.shape[1]
    gram = matrix @ matrix.T if wide else matrix.T @ matrix
    eigenvalues, vectors = np.linalg.eigh(gram)
    singular_values = np.sqrt(np.clip(eigenvalues[::-1], 0.0, None))[:cap]
    vectors = vectors[:, ::-1][:, :cap]
    retained = singular_values > float(threshold)
    rank = int(np.sum(retained))
    if rank == 0:
        return np.zeros_like(matrix), 0
    kept = vectors[:, retained]
    gain = 1.0 - float(threshold) / singular_values[retained]
    if wide:
        return (kept * gain) @ (kept.T @ matrix), rank
    return ((matrix @ kept) * gain) @ kept.T, rank


def _spectral_norm(matrix: np.ndarray) -> float:
    """Largest singular value (cheap for elongated matrices)."""
    if _effective_solver(matrix.shape, 0, "full") == "full_from_gram_matrix":
        wide = matrix.shape[0] <= matrix.shape[1]
        gram = matrix @ matrix.T if wide else matrix.T @ matrix
        return float(np.sqrt(max(np.linalg.eigvalsh(gram)[-1], 0.0)))
    return float(np.linalg.norm(matrix, ord=2))


def _effective_solver(shape: tuple[int, int], rank_cap: int, solver: str) -> str:
    """The solver that runs: a truncated or randomized decomposition needs a
    maximum rank below the full one (a randomized one a matrix that is not
    tiny, too); otherwise the full decomposition is as good."""
    small, large = sorted(shape)
    if 0 < int(rank_cap) < small:
        if solver == "truncated":
            return "truncated"
        if solver == "randomized" and SKLEARN_AVAILABLE and small > 12:
            return "randomized"
    gram = small <= GRAM_MAX_SIDE and large >= GRAM_ASPECT_RATIO * small
    return "full_from_gram_matrix" if gram else "full"


def _singular_value_threshold(
    matrix: np.ndarray,
    threshold: float,
    *,
    cap: int,
    solver: str,
) -> tuple[np.ndarray, int]:
    """Shrink the singular values by ``threshold``; ``solver`` is one of
    :func:`_effective_solver`."""
    if solver == "full_from_gram_matrix":
        return _gram_singular_value_threshold(matrix, threshold, cap)
    if solver == "randomized":
        u, singular_values, vt = randomized_svd(
            matrix,
            n_components=cap,
            n_iter=5,
            random_state=0,
        )
    elif solver == "truncated":
        u, singular_values, vt = svds(matrix, k=cap, which="LM")
        order = np.argsort(singular_values)[::-1]
        u = u[:, order]
        singular_values = singular_values[order]
        vt = vt[order]
    else:
        u, singular_values, vt = np.linalg.svd(
            matrix,
            full_matrices=False,
        )
        u = u[:, :cap]
        singular_values = singular_values[:cap]
        vt = vt[:cap]
    retained = singular_values > float(threshold)
    rank = int(np.sum(retained))
    if rank == 0:
        return np.zeros_like(matrix), 0
    return (
        (u[:, retained] * (singular_values[retained] - threshold))
        @ vt[retained],
        rank,
    )


def _share_not_zero(foreground: np.ndarray, data: np.ndarray, tolerance: float) -> float:
    """Of the measured values, the share with a foreground that is not 0:
    above the tolerance times the root mean square of the data. (Times the
    norm, which grows with the image, a real foreground was called 0 %.)"""
    finite = np.isfinite(data)
    peak = float(np.max(np.abs(data), where=finite, initial=0.0))
    if peak == 0.0:
        return 0.0
    rms = np.sqrt(np.mean((data[finite] / peak) ** 2))
    return float(np.mean(np.abs(foreground[finite]) / peak > tolerance * rms))


# How much the two terms may still pull against each other at the end: the
# second stopping criterion of Lin, Chen & Ma (see robust_pca_decompose). Their
# 1e-5 depends on the unit of the data; for data of spectral norm 1, as here,
# it is 0.03 for their test matrices. The cost of noisy stacks was then found
# to 1e-6 of the smallest one, in 100 to 250 iterations.
BALANCE_TOLERANCE = 3e-2


def robust_pca_decompose(
    matrix: np.ndarray,
    *,
    lambda_scale: float = 1.0,
    tolerance: float = 1e-6,
    max_iterations: int = 300,
    rank_cap: int = 0,
    solver: str = "full",
    progress_callback: Callable[[int, int, float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decompose a matrix into low-rank and sparse terms by Principal
    Component Pursuit, with the inexact augmented Lagrange multiplier method
    of Z. Lin, M. Chen & Y. Ma, arXiv:1009.5055 (algorithm 5, the stopping
    criteria of eq. 22 and the steps of eq. 25).

    Values that are not finite were not measured: nothing is assumed for
    them, the sparse term there is free and costs nothing (as in algorithm 6,
    for the completion of a matrix). Rows and columns without any value take
    no part and come back as NaN.
    """
    data = np.asarray(matrix, dtype=np.float64)
    if data.ndim != 2 or min(data.shape) < 2:
        raise ValueError("Robust PCA requires a two-dimensional data matrix.")
    scale = float(lambda_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Lambda scale must be a positive number.")
    stopping_tolerance = float(tolerance)
    if (
        not np.isfinite(stopping_tolerance)
        or stopping_tolerance <= 0.0
    ):
        raise ValueError("Tolerance must be a positive number.")
    iterations_limit = max(1, int(max_iterations))
    missing = ~np.isfinite(data)
    if not missing.any():
        missing = None
    else:
        rows, columns = ~missing.all(axis=1), ~missing.all(axis=0)
        if min(rows.sum(), columns.sum()) < 2:
            raise ValueError(
                "Robust PCA needs measured values in at least two layers (of a "
                "single image: two patches) and two pixels."
            )
        if not (rows.all() and columns.all()):
            used = np.ix_(rows, columns)
            parts = robust_pca_decompose(
                data[used],
                lambda_scale=lambda_scale,
                tolerance=tolerance,
                max_iterations=max_iterations,
                rank_cap=rank_cap,
                solver=solver,
                progress_callback=progress_callback,
                cancelled=cancelled,
            )
            whole = [np.full(data.shape, np.nan) for _ in range(2)]
            for array, part in zip(whole, parts):
                array[used] = part
            return *whole, parts[2]
    regularization = scale / np.sqrt(max(data.shape))
    maximum_rank = min(data.shape)
    cap = maximum_rank if int(rank_cap) <= 0 else min(int(rank_cap), maximum_rank)
    solver_used = _effective_solver(data.shape, rank_cap, str(solver))
    diagnostics = {
        "iterations": 0,
        "converged": True,
        "relative_error": 0.0,
        "balance_error": 0.0,
        "balance_tolerance": BALANCE_TOLERANCE,
        "rank": 0,
        "sparse_fraction": 0.0,
        "lambda": float(regularization),
        "matrix_shape": list(data.shape),
        "solver": solver_used,
    }
    peak = float(np.max(np.abs(data), where=True if missing is None else ~missing, initial=0.0))
    if peak == 0.0:
        return np.zeros_like(data), np.zeros_like(data), diagnostics
    # In units of its spectral norm: the result does not depend on the unit of
    # the data, and no square under- or overflows.
    data = data / peak
    if missing is not None:
        data[missing] = 0.0
    spectral_norm = _spectral_norm(data)
    data /= spectral_norm
    norm_data = float(np.linalg.norm(data, ord="fro"))
    multiplier = data / max(1.0, float(np.max(np.abs(data))) / regularization)
    sparse = np.zeros_like(data)
    mu = 1.25
    mu_limit = mu * 1e7
    # Work buffers reused every iteration: large stacks would otherwise
    # allocate several full-size temporaries per step.
    before = np.empty_like(data)
    scaled = np.empty_like(data)
    work = np.empty_like(data)
    for iteration in range(1, iterations_limit + 1):
        if cancelled is not None and cancelled():
            raise InterruptedError("Robust PCA decomposition was cancelled.")
        np.multiply(multiplier, 1.0 / mu, out=scaled)
        np.subtract(data, sparse, out=work)
        work += scaled
        low_rank, rank = _singular_value_threshold(
            work,
            1.0 / mu,
            cap=cap,
            solver=solver_used,
        )
        # Sparse term: soft threshold of D - L + Y/mu, in place.
        before, sparse = sparse, before
        np.subtract(data, low_rank, out=work)
        work += scaled
        np.abs(work, out=sparse)
        sparse -= regularization / mu
        np.maximum(sparse, 0.0, out=sparse)
        np.copysign(sparse, work, out=sparse)
        if missing is not None:
            sparse[missing] = work[missing]
        before -= sparse
        change = float(np.linalg.norm(before.ravel()) / norm_data)
        # Residual D - L - S.
        np.subtract(data, low_rank, out=work)
        work -= sparse
        relative_error = float(np.linalg.norm(work.ravel()) / norm_data)
        work *= mu
        multiplier += work
        balance_error = mu * change
        # The sum alone can agree long before the terms are right. With the
        # rank held at its maximum the pursuit has no optimum to come near to:
        # there they only have to stop changing.
        held = rank == cap < maximum_rank
        balanced = balance_error <= BALANCE_TOLERANCE
        if progress_callback is not None:
            progress_callback(iteration, iterations_limit, relative_error)
        converged = relative_error <= stopping_tolerance and (
            change <= stopping_tolerance if held else balanced
        )
        if converged:
            break
        if held or balanced:
            mu = min(mu * 1.5, mu_limit)
    for term in (low_rank, sparse):
        term *= spectral_norm
        term *= peak
    diagnostics.update(
        iterations=int(iteration),
        converged=bool(converged),
        relative_error=relative_error,
        balance_error=float(balance_error),
        rank=int(rank),
        sparse_fraction=_share_not_zero(sparse, np.asarray(matrix, dtype=np.float64), stopping_tolerance),
    )
    return low_rank, sparse, diagnostics


def _patch_matrix(
    image: np.ndarray,
    patch_size: int,
    stride: int,
) -> tuple[np.ndarray, list[tuple[int, int]], tuple[int, int]]:
    height, width = image.shape
    size = min(int(patch_size), height, width)
    if size < 2:
        raise ValueError("Patch size must be at least two pixels.")
    # A step wider than the patch leaves stripes no patch covers, which
    # came back as 0 in both background and foreground.
    step = min(max(1, int(stride)), size)
    y_positions = list(range(0, max(1, height - size + 1), step))
    x_positions = list(range(0, max(1, width - size + 1), step))
    if y_positions[-1] != height - size:
        y_positions.append(height - size)
    if x_positions[-1] != width - size:
        x_positions.append(width - size)
    positions = [
        (y, x)
        for y in y_positions
        for x in x_positions
    ]
    patches = np.asarray(
        [
            image[y : y + size, x : x + size].ravel()
            for y, x in positions
        ],
        dtype=np.float64,
    )
    if patches.shape[0] < 2:
        raise ValueError(
            "The patch size and stride produce only one patch. Reduce either "
            "value for single-image robust PCA."
        )
    return patches, positions, (size, size)


def _reconstruct_patches(
    patches: np.ndarray,
    positions: list[tuple[int, int]],
    patch_shape: tuple[int, int],
    image_shape: tuple[int, int],
) -> np.ndarray:
    result = np.zeros(image_shape, dtype=np.float64)
    weights = np.zeros(image_shape, dtype=np.float64)
    patch_height, patch_width = patch_shape
    for patch, (y, x) in zip(patches, positions):
        result[y : y + patch_height, x : x + patch_width] += patch.reshape(
            patch_shape
        )
        weights[y : y + patch_height, x : x + patch_width] += 1.0
    return np.divide(
        result,
        weights,
        out=np.zeros_like(result),
        where=weights > 0.0,
    )


class RobustPCABackgroundModel:
    """Build robust low-rank background and sparse foreground decompositions."""

    def __init__(self, stack: ImageStack) -> None:
        self.stack = stack
        self.last_diagnostics: dict = {}

    def reconstruct(
        self,
        *,
        lambda_scale: float = 1.0,
        tolerance: float = 1e-6,
        max_iterations: int = 300,
        rank_cap: int = 0,
        solver: str = "full",
        patch_size: int = 24,
        patch_stride: int = 8,
        smoothing_sigma: float = 0.0,
        progress_callback: Callable[[int, int, float], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return low-rank background and sparse foreground image arrays."""
        source = np.asarray(self.stack.data, dtype=np.float64)
        finite = np.isfinite(source)
        if not finite.any():
            raise ValueError("There are no values: every pixel is empty.")
        sigma = float(smoothing_sigma)
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError("Background smoothing sigma must be non-negative.")
        if self.stack.n_images > 1:
            matrix = source.reshape(self.stack.n_images, -1)
            used = {"matrix_mode": "stack_layers_by_pixels"}
        else:
            matrix, positions, patch_shape = _patch_matrix(
                source[0],
                patch_size,
                patch_stride,
            )
            used = {
                "matrix_mode": "overlapping_image_patches",
                "patch_size_px": patch_shape[0],
                "patch_stride_px": min(max(1, int(patch_stride)), patch_shape[0]),
            }
        low_rank, sparse, diagnostics = robust_pca_decompose(
            matrix,
            lambda_scale=lambda_scale,
            tolerance=tolerance,
            max_iterations=max_iterations,
            rank_cap=rank_cap,
            solver=solver,
            progress_callback=progress_callback,
            cancelled=cancelled,
        )
        if self.stack.n_images > 1:
            background, foreground = low_rank.reshape(source.shape), sparse.reshape(source.shape)
        else:
            background, foreground = (
                _reconstruct_patches(part, positions, patch_shape, source[0].shape)[np.newaxis]
                for part in (low_rank, sparse)
            )
        if sigma > 0.0:
            # An empty pixel has no background of its own to smooth in: the
            # nearest value, as Filter does.
            background = np.asarray(
                [
                    ndimage.gaussian_filter(
                        nearest_fill(layer, ~layer_finite),
                        sigma=sigma,
                        mode="nearest",
                    )
                    for layer, layer_finite in zip(background, finite)
                ]
            )
            foreground = np.where(finite, source, 0.0) - background
        background[~finite] = np.nan
        foreground[~finite] = np.nan
        self.last_diagnostics = {
            **diagnostics,
            **used,
            # Of the foreground given out: patches are averaged and the
            # background smoothed after the decomposition.
            "sparse_fraction": _share_not_zero(foreground, source, float(tolerance)),
            "rank_cap": int(rank_cap),
        }
        return background, foreground


PCABackgroundModel = RobustPCABackgroundModel


class RobustPCAWorker(QObject):
    """Run robust PCA outside the GUI thread."""

    progress = pyqtSignal(int, int, float)
    finished = pyqtSignal(object, object, object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, stack: ImageStack, parameters: dict) -> None:
        super().__init__()
        self.stack = stack
        self.parameters = dict(parameters)
        self._cancel_event = Event()

    def request_cancel(self) -> None:
        """Request cancellation at the next iteration boundary."""
        self._cancel_event.set()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        """Perform the decomposition and emit its results."""
        try:
            model = RobustPCABackgroundModel(self.stack)
            background, corrected = model.reconstruct(
                **self.parameters,
                progress_callback=self.progress.emit,
                cancelled=self._cancel_event.is_set,
            )
        except InterruptedError:
            self.cancelled.emit()
            return
        except Exception as exc:
            LOGGER.exception("Robust PCA background extraction failed")
            self.failed.emit(str(exc) or type(exc).__name__)
            return
        self.finished.emit(background, corrected, model.last_diagnostics)


def stack_with_data(source: ImageStack, data: np.ndarray) -> ImageStack:
    """Return a metadata-preserving stack containing replacement data."""
    data_array = source.data_array.copy(deep=True)
    data_array.data = np.asarray(data, dtype=np.float64)
    data_array.attrs = deepcopy(dict(data_array.attrs))
    return ImageStack.from_xarray(
        data_array,
        name=source.name,
        source_path=source.source_path,
    )


class PCABackgroundWindow(QMainWindow):
    """Preview and save robust low-rank background matrix decompositions."""

    save_requested = pyqtSignal(str, str, object, object)
    closed = pyqtSignal(object)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        *,
        initial_layer: int = 0,
        stack_provider: Callable[[], ImageStack | None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.stack = stack
        # The dataset's values as they are now: Run takes them, and Save
        # stores nothing made of others.
        self._stack_provider = stack_provider
        self.model = RobustPCABackgroundModel(stack)
        self.current_layer = max(
            0,
            min(int(initial_layer), stack.n_images - 1),
        )
        self._background: np.ndarray | None = None
        self._corrected: np.ndarray | None = None
        # The settings of the run going on, and of the one shown: the fields
        # can show others by the time its result is saved.
        self._run_parameters: dict = {}
        self._result_parameters: dict = {}
        self._requested_stride = 0  # of the last run, for its status line
        self._worker: RobustPCAWorker | None = None
        self._thread: QThread | None = None
        self._close_after_run = False

        self.setWindowTitle(f"Robust PCA background extraction - {stack.name}")
        self.resize(1420, 820)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        controls = QHBoxLayout()
        form = QFormLayout()
        self.spin_lambda = QDoubleSpinBox()
        self.spin_lambda.setRange(0.01, 100.0)
        self.spin_lambda.setDecimals(3)
        self.spin_lambda.setValue(1.0)
        self.spin_lambda.setToolTip(
            "Multiplier for lambda = 1/sqrt(max(matrix dimensions)). Higher "
            "values force more signal into the low-rank background."
        )
        self.spin_tolerance = QDoubleSpinBox()
        self.spin_tolerance.setRange(1e-10, 1e-2)
        self.spin_tolerance.setDecimals(10)
        self.spin_tolerance.setValue(1e-6)
        self.spin_iterations = QSpinBox()
        self.spin_iterations.setRange(1, 10000)
        self.spin_iterations.setValue(300)
        self.spin_rank_cap = QSpinBox()
        self.spin_rank_cap.setRange(0, max(stack.n_images, min(stack.shape2d)))
        self.spin_rank_cap.setValue(
            0 if stack.n_images > 1 else min(12, min(stack.shape2d))
        )
        self.spin_rank_cap.setSpecialValueText("Automatic/full")
        self.cmb_solver = QComboBox()
        self.cmb_solver.addItem("Full NumPy SVD", "full")
        self.cmb_solver.addItem("Truncated SciPy SVD", "truncated")
        if SKLEARN_AVAILABLE:
            self.cmb_solver.addItem(
                "Randomized scikit-learn SVD",
                "randomized",
            )
        else:
            self.cmb_solver.setToolTip(
                "Install scikit-learn to enable randomized SVD. Full NumPy "
                "SVD remains available and provides the same RPCA method."
            )
        self.spin_patch_size = QSpinBox()
        self.spin_patch_size.setRange(2, max(2, min(stack.shape2d)))
        self.spin_patch_size.setValue(min(24, min(stack.shape2d)))
        self.spin_patch_stride = QSpinBox()
        self.spin_patch_stride.setRange(1, max(stack.shape2d))
        self.spin_patch_stride.setValue(min(8, min(stack.shape2d)))
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 1000.0)
        self.spin_sigma.setDecimals(2)
        self.spin_sigma.setValue(0.0)
        self.spin_sigma.setSuffix(" px")
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, stack.n_images - 1)
        self.spin_layer.setValue(self.current_layer)
        self.spin_layer.setVisible(stack.n_images > 1)
        for label, widget in (
            ("Sparse penalty scale", self.spin_lambda),
            ("Convergence tolerance", self.spin_tolerance),
            ("Maximum iterations", self.spin_iterations),
            ("Maximum background rank", self.spin_rank_cap),
            ("SVD solver", self.cmb_solver),
            ("Patch size", self.spin_patch_size),
            ("Patch stride", self.spin_patch_stride),
            ("Background smoothing", self.spin_sigma),
            ("Preview layer", self.spin_layer),
        ):
            form.addRow(label, widget)
        controls.addLayout(form)
        self.btn_preview = ToolButton("Run", "run", tooltip="Run decomposition")
        self.btn_cancel = ToolButton("Cancel", "cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_save_corrected = ToolButton(
            "Save foreground", "save", primary=True,
            tooltip="Save the sparse foreground to the Data Browser",
        )
        self.btn_save_background = ToolButton(
            "Save background", "save",
            tooltip="Save the low-rank background to the Data Browser",
        )
        self.toolbar = Toolbar()
        self.toolbar.add_group(self.btn_preview, self.btn_cancel)
        self.toolbar.add_end(self.btn_save_background, self.btn_save_corrected)
        controls.addStretch()

        self.graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.graphics)
        self.source_plot = self.graphics.addPlot(
            row=0,
            col=0,
            title="Original",
            axisItems=image_axis_items("left", "top"),
        )
        self.background_plot = self.graphics.addPlot(
            row=0,
            col=1,
            title="Low-rank background",
            axisItems=image_axis_items("left", "top"),
        )
        self.corrected_plot = self.graphics.addPlot(
            row=0,
            col=2,
            title="Sparse foreground / corrected",
            axisItems=image_axis_items("left", "top"),
        )
        self.source_item = VisibleHistogramImageItem(axisOrder="row-major")
        self.background_item = VisibleHistogramImageItem(axisOrder="row-major")
        self.corrected_item = VisibleHistogramImageItem(axisOrder="row-major")
        for plot, item in (
            (self.source_plot, self.source_item),
            (self.background_plot, self.background_item),
            (self.corrected_plot, self.corrected_item),
        ):
            plot.addItem(item)
            plot.invertY(True)
            put_x_axis_on_top(plot)
            plot.setAspectLocked(False)
        self.background_plot.setXLink(self.source_plot)
        self.background_plot.setYLink(self.source_plot)
        self.corrected_plot.setXLink(self.source_plot)
        self.corrected_plot.setYLink(self.source_plot)
        self.status = plain_label()
        self.status.setWordWrap(True)
        set_label_role(self.status, "hint")
        explanation = QLabel(
            "Robust PCA solves data = low-rank background + sparse foreground "
            "using Principal Component Pursuit. Stacks use layers × pixels; "
            "single images use overlapping patches, so they are supported too."
        )
        explanation.setWordWrap(True)
        set_label_role(explanation, "hint")
        layout.addWidget(self.toolbar)
        layout.addLayout(controls)
        layout.addWidget(self.graphics, stretch=1)
        layout.addWidget(self.status)
        layout.addWidget(explanation)
        self.setCentralWidget(panel)
        self._layer_wheel_filter = install_layer_wheel_control(
            self.graphics,
            lambda step: self.spin_layer.setValue(
                self.spin_layer.value() + step
            ),
            enabled=lambda: self.stack.n_images > 1,
        )

        self.spin_layer.valueChanged.connect(self.set_layer)
        self.btn_preview.clicked.connect(self.update_preview)
        self.btn_cancel.clicked.connect(self.cancel_decomposition)
        self.btn_save_corrected.clicked.connect(
            lambda: self.save_result("corrected")
        )
        self.btn_save_background.clicked.connect(
            lambda: self.save_result("background")
        )
        self._controls_for_stack()
        if stack.n_images == 1:
            preferred_solver = (
                "randomized" if SKLEARN_AVAILABLE else "truncated"
            )
            self.cmb_solver.setCurrentIndex(
                self.cmb_solver.findData(preferred_solver)
            )
        self._show_layer()
        self._set_running(False)
        self.status.setText(
            "Ready. Press Run decomposition to calculate the background."
        )

    def _controls_for_stack(self) -> None:
        single = self.stack.n_images == 1  # in patches
        self.spin_patch_size.setEnabled(single)
        self.spin_patch_stride.setEnabled(single)
        for plot in (self.source_plot, self.background_plot, self.corrected_plot):
            plot.setLabel("top", self.stack.axis_label("x"))
            plot.setLabel("left", self.stack.axis_label("y"))

    def _take_present_values(self) -> bool:
        """Go on with the dataset's values as they are now: processed since
        the window opened, it was decomposed as it had been, and saved so.
        True when they are others: shown, without the result of the old."""
        present = self._stack_provider() if self._stack_provider is not None else None
        if present is None or present is self.stack:  # None: no longer there
            return False
        self.stack = present
        self.model = RobustPCABackgroundModel(present)
        self._background = self._corrected = None
        self.background_item.clear()
        self.corrected_item.clear()
        ny, nx = present.shape2d
        self.current_layer = min(self.current_layer, present.n_images - 1)
        with signals_blocked(self.spin_layer):
            self.spin_layer.setRange(0, present.n_images - 1)
            self.spin_layer.setValue(self.current_layer)
        self.spin_layer.setVisible(present.n_images > 1)
        self.spin_rank_cap.setMaximum(max(present.n_images, min(ny, nx)))
        self.spin_patch_size.setMaximum(max(2, min(ny, nx)))
        self.spin_patch_stride.setMaximum(max(ny, nx))
        self._controls_for_stack()
        self._show_layer()
        self._set_running(False)
        return True

    def parameters(self) -> dict:
        """Return serializable robust matrix decomposition parameters."""
        patches = {
            "patch_size_px": int(self.spin_patch_size.value()),
            "patch_stride_px": int(self.spin_patch_stride.value()),
        }
        return {
            "method": "robust_pca_principal_component_pursuit",
            "algorithm": "inexact_augmented_lagrange_multiplier",
            "lambda_scale": float(self.spin_lambda.value()),
            "tolerance": float(self.spin_tolerance.value()),
            "max_iterations": int(self.spin_iterations.value()),
            "rank_cap": int(self.spin_rank_cap.value()),
            "svd_solver": str(self.cmb_solver.currentData()),
            **(patches if self.stack.n_images == 1 else {}),
            "spatial_smoothing_sigma_px": float(self.spin_sigma.value()),
            "source_layers": list(range(self.stack.n_images)),
            **self.model.last_diagnostics,
        }

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def update_preview(self) -> None:
        """Start robust PCA without blocking the GUI event loop."""
        if self._thread is not None:
            return
        try:
            self._take_present_values()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self._run_parameters = self.parameters()
        self._requested_stride = int(self.spin_patch_stride.value())
        self._worker = RobustPCAWorker(
            self.stack,
            self._reconstruction_parameters(),
        )
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._worker.cancelled.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.failed.connect(self._worker.deleteLater)
        self._worker.cancelled.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._cleanup_worker)
        self._set_running(True)
        self.status.setText("Starting robust PCA decomposition...")
        self._thread.start()

    def _reconstruction_parameters(self) -> dict:
        """Return keyword arguments for the numerical reconstruction."""
        return {
            "lambda_scale": self.spin_lambda.value(),
            "tolerance": self.spin_tolerance.value(),
            "max_iterations": self.spin_iterations.value(),
            "rank_cap": self.spin_rank_cap.value(),
            "solver": str(self.cmb_solver.currentData()),
            "patch_size": self.spin_patch_size.value(),
            "patch_stride": self.spin_patch_stride.value(),
            "smoothing_sigma": self.spin_sigma.value(),
        }

    def update_preview_synchronously(self) -> None:
        """Run the calculation directly for scripts and deterministic tests."""
        self._take_present_values()
        parameters = self.parameters()
        self._requested_stride = int(self.spin_patch_stride.value())
        self._background, self._corrected = self.model.reconstruct(
            **self._reconstruction_parameters()
        )
        self._result_parameters = {**parameters, **self.model.last_diagnostics}
        self._show_layer()
        self._show_diagnostics(self.model.last_diagnostics)
        self._set_running(False)

    def _on_progress(
        self,
        iteration: int,
        maximum: int,
        relative_error: float,
    ) -> None:
        self.status.setText(
            f"Running iteration {iteration}/{maximum}; relative error "
            f"{relative_error:.3g}."
        )

    def _on_finished(
        self,
        background: np.ndarray,
        corrected: np.ndarray,
        diagnostics: dict,
    ) -> None:
        if self._worker is not None and self._worker.cancel_requested:
            # In the last step, where nothing came after it to give up.
            self._on_cancelled()
            return
        self._background = np.asarray(background)
        self._corrected = np.asarray(corrected)
        self.model.last_diagnostics = dict(diagnostics)
        self._result_parameters = {**self._run_parameters, **diagnostics}
        self._show_layer()
        self._show_diagnostics(diagnostics)

    def _show_diagnostics(self, diagnostics: dict) -> None:
        """Display convergence information for the latest result."""
        state = "converged" if diagnostics["converged"] else "stopped"
        self.status.setText(
            f"{state.capitalize()} after {diagnostics['iterations']} "
            f"iteration(s): relative error "
            f"{diagnostics['relative_error']:.3g}, background rank "
            f"{diagnostics['rank']}, sparse fraction "
            f"{100.0 * diagnostics['sparse_fraction']:.3g}%."
            + (
                ""
                if diagnostics["converged"]
                else " Not finished: background and foreground do not add up to the data yet. More iterations help."
                if diagnostics["relative_error"] > self._result_parameters["tolerance"]
                else " Not finished: background and foreground are not yet well separated. More iterations help."
            )
            + (
                f" Patch stride {self._requested_stride} px is wider than the"
                f" patch: {diagnostics['patch_stride_px']} px used, so every"
                " pixel is covered."
                if diagnostics.get("matrix_mode") == "overlapping_image_patches"
                and diagnostics["patch_stride_px"] < self._requested_stride
                else ""
            )
            + (
                " The full SVD was used: the other solvers need a maximum rank"
                " below the full one, and more than a few layers."
                if self._result_parameters["svd_solver"] != "full"
                and diagnostics["solver"].startswith("full")
                else ""
            )
        )

    def _on_failed(self, message: str) -> None:
        self.status.setText(f"Robust PCA failed: {message}")

    def _on_cancelled(self) -> None:
        self.status.setText("Robust PCA decomposition cancelled.")

    def _cleanup_worker(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        self._worker = None
        self._thread = None
        self._set_running(False)
        if self._close_after_run:
            self.close()

    def _set_running(self, running: bool) -> None:
        self.btn_preview.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_save_corrected.setEnabled(
            not running and self._corrected is not None
        )
        self.btn_save_background.setEnabled(
            not running and self._background is not None
        )

    def cancel_decomposition(self) -> None:
        """Request cancellation after the current SVD operation."""
        if self._worker is not None:
            self._worker.request_cancel()
            self.btn_cancel.setEnabled(False)
            self.status.setText("Cancelling after the current SVD...")

    def set_layer(self, layer: int) -> None:
        self.current_layer = int(layer)
        self._show_layer()

    def _show_layer(self) -> None:
        x_edges = _coord_edges(self.stack.x_coords)
        y_edges = _coord_edges(self.stack.y_coords)
        rect = QRectF(
            float(x_edges[0]),
            float(y_edges[0]),
            float(x_edges[-1] - x_edges[0]),
            float(y_edges[-1] - y_edges[0]),
        )
        images = [(self.source_item, self.stack.data[self.current_layer])]
        if self._background is not None and self._corrected is not None:
            images.extend(
                (
                    (self.background_item, self._background[self.current_layer]),
                    (self.corrected_item, self._corrected[self.current_layer]),
                )
            )
        for item, image in images:
            item.setImage(np.asarray(image), autoLevels=True)
            item.setRect(rect)
            item.set_axes(self.stack.x_coords, self.stack.y_coords)
        self.source_plot.autoRange()

    def save_result(self, result_type: str) -> None:
        """Request saving either sparse foreground or low-rank background."""
        if self._thread is not None:
            return
        if self._background is None or self._corrected is None:
            self.status.setText(
                "Run the decomposition before saving a result."
            )
            return
        try:
            changed = self._take_present_values()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if changed:
            # Not run from here: it can take minutes.
            self.status.setText(
                "Nothing saved: the dataset changed after the decomposition. Its current "
                "data are shown: Run again, then save."
            )
            return
        data = (
            self._background
            if str(result_type) == "background"
            else self._corrected
        )
        stack = stack_with_data(self.stack, data)
        self.save_requested.emit(
            self.item_id,
            str(result_type),
            stack,
            dict(self._result_parameters),
        )

    def set_dataset_name(self, name: str) -> None:
        """The dataset was renamed (the window works on it by its id)."""
        self.setWindowTitle(f"Robust PCA background extraction - {name}")

    def closeEvent(self, event) -> None:
        if self._thread is not None:
            self._close_after_run = True
            self.cancel_decomposition()
            event.ignore()
            return
        self.closed.emit(self)
        super().closeEvent(event)
