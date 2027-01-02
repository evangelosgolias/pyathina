from __future__ import annotations

import ast
from collections.abc import Callable
from functools import reduce

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QEvent, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from pyathina.resampling import nearest_fill, resample_with_gaps
from pyathina.theme import set_label_role, tokens
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import CompactDoubleSpinBox, LeaveOutRow, defer_call, set_spin_box_width, wrap_without_widening
from scipy import ndimage as ndi
from skimage import filters, measure, morphology

from pyathina import complex_data
from pyathina.analysis import area_mask
from pyathina.formatting import pixels_and_share, short_number
from pyathina.formulas import refuse_power_chains, refuse_wrong_arguments
from pyathina.image_frame import image_frame, reversed_axes
from pyathina.image_operations import (
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    LeftOut,
    layers_with_values,
    rotate_axes,
    shared_value_attrs,
    without_light,
)
from pyathina.models import ImageStack, is_flat, otsu_border, physical_memory, strays_note, without_strays, yen_border
from pyathina.operands import history_in
from pyathina.plain_text import html_text
from pyathina.processing import apply_shift
from pyathina.signals import PEEMSignals
from pyathina.viewer import (
    HistogramLevelControls,
    PEEMImageView,
    build_histogram_row,
    configure_aspect_toggle,
    configure_histogram_toggle,
    contrast_levels,
)
from pyathina.qt_signals import signals_blocked


DOMAIN_SEGMENTATION_METADATA_KEY = "DomainSegmentation"


def _affine_matrix_from_point_pairs(
    source_points: np.ndarray,
    destination_points: np.ndarray,
) -> np.ndarray:
    """Return the 2x3 forward affine matrix for three point pairs."""
    source = np.asarray(source_points, dtype=np.float64)
    destination = np.asarray(destination_points, dtype=np.float64)
    if source.shape != (3, 2) or destination.shape != (3, 2):
        raise ValueError("Affine warping requires exactly three 2D points.")
    design = np.column_stack((source, np.ones(3, dtype=np.float64)))
    coefficients, _residuals, rank, _singular = np.linalg.lstsq(
        design,
        destination,
        rcond=None,
    )
    if rank < 3:
        raise ValueError("Warp cursors must not be collinear.")
    matrix = coefficients.T
    if abs(float(np.linalg.det(matrix[:, :2]))) <= 1e-10:
        raise ValueError("The warp transformation is singular.")
    return matrix


def _warp_image_with_affine(
    image: np.ndarray,
    forward_xy: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """Warp a 2D image using a forward source-XY to destination-XY matrix
    (``order`` 1: linear; 0: the nearest pixel)."""
    values = np.asarray(image, dtype=np.float64)
    matrix = np.asarray(forward_xy, dtype=np.float64)
    if values.ndim != 2 or matrix.shape != (2, 3):
        raise ValueError("Expected a 2D image and a 2x3 affine matrix.")
    linear_xy = matrix[:, :2]
    translation_xy = matrix[:, 2]
    inverse_xy = np.linalg.inv(linear_xy)
    swap = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    inverse_yx = swap @ inverse_xy @ swap
    offset_yx = swap @ (-inverse_xy @ translation_xy)

    def warped(array: np.ndarray, order: int, _is_mask: bool) -> np.ndarray:
        return ndi.affine_transform(
            array,
            inverse_yx,
            offset=offset_yx,
            output_shape=array.shape,
            order=order,
            mode="nearest",
            prefilter=False,
        )

    # A gap (NaN) stays where it is, not a pixel wider (a weight of 0 times
    # NaN is NaN).
    return resample_with_gaps(values, warped, int(order))


def _where(condition, one, other):
    """NumPy's ``where``, with no value where a part without one is taken."""
    parts = [np.asarray(one), np.asarray(other)]
    if any(map(np.iscomplexobj, parts)):
        parts = [complex_data.beside_complex(part) for part in parts]
    return np.where(condition, *parts)


IMAGE_CALCULATION_FUNCTIONS = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    # As in Igor. (Python's log is the natural one.)
    "ln": np.log,
    "log": np.log10,
    "exp": np.exp,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "where": _where,
    # Complex values: their parts (of a real value, itself and 0).
    "real": np.real,
    "imag": np.imag,
    "conj": np.conj,
    "phase": complex_data.phase_of,
}


def _real_comparison(function):
    """``minimum`` or ``maximum``, refused for complex values (NumPy would
    compare them by their real parts first)."""

    def compare(*values):
        if any(np.iscomplexobj(value) for value in values):
            raise ValueError(
                f"{function.__name__} compares real values: use abs(…), "
                "real(…), imag(…) or phase(…) of complex values."
            )
        return reduce(function, values)

    return compare


# Comparisons, for the condition of where(…): calls that give 1 or 0, as
# Igor does (NumPy's True + True is True, and True - True an error); those
# that order values refuse complex ones, as minimum and maximum do.
_COMPARISONS = {
    ast.Gt: ("_greater", ">", np.greater),
    ast.GtE: ("_greater_equal", ">=", np.greater_equal),
    ast.Lt: ("_less", "<", np.less),
    ast.LtE: ("_less_equal", "<=", np.less_equal),
    ast.Eq: ("_equal", "==", np.equal),
    ast.NotEq: ("_not_equal", "!=", np.not_equal),
}


def _comparison(function, symbol: str):
    def compare(left, right):
        if symbol not in ("==", "!=") and (
            np.iscomplexobj(left) or np.iscomplexobj(right)
        ):
            raise ValueError(
                f"{symbol} compares real values: use abs(…), real(…), "
                "imag(…) or phase(…) of complex values."
            )
        return np.asarray(function(left, right), dtype=np.float64)

    return compare


class _ComparisonCalls(ast.NodeTransformer):
    """a < b as the call of :func:`_comparison` (one operator each)."""

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=_COMPARISONS[type(node.ops[0])][0], ctx=ast.Load()),
                args=[node.left, node.comparators[0]],
                keywords=[],
            ),
            node,
        )


IMAGE_CALCULATION_CONSTANTS = {
    "pi": np.pi,
    "e": np.e,
    "nan": np.nan,
}


def calculate_xmcd_stack(
    w1: ImageStack,
    w2: ImageStack,
    *,
    factor: float | list[float] = 1.0,
    leave_out: float = 0.0,
    left_out: list[int] | None = None,
    progress: Callable[[int, int], None] | None = None,
    name: str = "xmcd",
) -> ImageStack:
    """(w1 - f w2)/(w1 + f w2). ``leave_out``: no value where w1 + f w2 is
    below so many % of its median light (:func:`without_light`), each layer by
    itself; ``left_out`` takes how many pixels that are, layer by layer.
    ``progress(done, total)`` is told before each and may raise to cancel."""
    beside = _w2_beside(w1, w2)
    first = np.asarray(w1.data, dtype=np.float64)
    factors = np.asarray(factor, dtype=np.float64)  # one for all layers, or one for each
    second = factors.reshape(-1, 1, 1) * np.asarray(beside.data, dtype=np.float64)
    denominator = first + second
    result = np.full(first.shape, np.nan, dtype=np.float64)
    np.divide(
        first - second,
        denominator,
        out=result,
        where=denominator != 0.0,
    )
    if leave_out:
        for index, summed in enumerate(denominator):
            if progress is not None:
                progress(index, len(denominator))
            _leave_out(result[index], summed, leave_out, left_out, index if len(denominator) > 1 else None)
    source = w1.data_array
    assert source is not None
    data_array = xr.DataArray(
        result,
        dims=("z", "y", "x"),
        coords={
            axis: source.coords[axis].copy(deep=True)
            for axis in ("z", "y", "x")
        },
        attrs={},
        name="xmcd",
    )
    return ImageStack.from_xarray(data_array, name=name)


def _leave_out(
    ratio: np.ndarray, divided_by: np.ndarray, percent: float, left_out: list[int] | None, layer: int | None = None
) -> None:
    """Empty ``ratio`` where there is too little light (:func:`without_light`)."""
    dark = without_light(divided_by, percent, layer=layer)
    ratio[dark] = np.nan
    if left_out is not None:
        left_out.append(int(np.count_nonzero(dark)))


def beyond_one(result: ImageStack | np.ndarray) -> int:
    """How many pixels of an XMC(L)D (with a positive factor) lie beyond ±1,
    which no two intensities give: one of them, or their sum, was negative
    there, as in a dark surround once a dark image was subtracted. It takes
    any value then, up to millions, and spoils the contrast and every mean."""
    data = np.asarray(result.data_array.data if isinstance(result, ImageStack) else result)
    images = data.reshape(-1, *data.shape[-2:]) if data.ndim > 2 else data[None]  # one by one: a stack may be large
    return sum(int(np.count_nonzero(np.abs(image) > 1.0 + 1e-9)) for image in images)


def beyond_one_text(count: int, size: int) -> str:
    """"1234 pixels (5.6 %) beyond ±1: …", "" for none."""
    if not count:
        return ""
    return f"{pixels_and_share(count, size)} beyond ±1: one of the images is negative there, as without light"


def beyond_one_note(result: ImageStack) -> str:
    """The same for the status line."""
    text = beyond_one_text(beyond_one(result), result.data_array.size)
    return f"; {text}" if text else ""


FACTOR_KNOWN_TO = 0.05  # of itself: a factor from noise is refused
ZERO_KNOWN_TO = 0.003  # of the XMC(L)D: an error of the factor that makes more is told


def _error_of_mean(values: np.ndarray, both: np.ndarray) -> float:
    """The standard error of the mean of ``values`` (of mean 0) where ``both``
    is True. The detector spreads an electron over neighbouring pixels, which
    are not independent then: with what they have in common up to three pixels
    away, in all of the region. Without it the error came out two to three
    times too small."""
    alone = float(values[both].std() / np.sqrt(np.count_nonzero(both)))
    part = np.where(both, values, 0.0)
    own = float((part * part).sum())
    if not own:
        return alone
    # Each pixel times the sum of the 7 x 7 around it, itself included.
    around = ndi.uniform_filter(part, 7, mode="constant") * 49.0
    return alone * float(np.sqrt(max(1.0, float((part * around).sum()) / own)))


def _w2_beside(w1: ImageStack, w2: ImageStack) -> ImageStack:
    """w2 in the order of w1's axes, to be compared with it pixel by pixel.
    ValueError where the two are of other sizes. (Of other energies, it is
    said and not refused: those of the two helicities are often read back some
    0.1 eV apart: image_operations.by_number_note.)"""
    if w1.data.shape != w2.data.shape:
        raise ValueError("w1 and w2 must have identical dimensions.")
    return w2.along(w1, layers=True)


def factors_for_zero(w1: ImageStack, w2: ImageStack, region, *, left_out: np.ndarray | None = None) -> list[float]:
    """The factors of :func:`factors_and_errors`."""
    return [factor for factor, _error in factors_and_errors(w1, w2, region, left_out=left_out)]


def factors_and_errors(
    w1: ImageStack, w2: ImageStack, region, *, left_out: np.ndarray | None = None
) -> list[tuple[float, float]]:
    """For every layer the factor and its standard error: the factor with which w2 is as bright as w1 on average
    in ``region`` (x, y, width, height in pixels of w1), a place without
    magnetic signal: the XMC(L)D is zero there. It makes up for a different
    photon flux, which is the same all over the image; not for light that is
    uneven across it. ``left_out``: pixels of the image that do not count."""
    x, y, width, height = (int(value) for value in region)
    second = _w2_beside(w1, w2)
    rows, columns = w1.shape2d
    if width < 1 or height < 1 or x < 0 or y < 0 or x + width > columns or y + height > rows:
        raise ValueError(f"The region {(x, y, width, height)} is not inside the image of {columns} × {rows} pixels.")
    inside = np.s_[y:y + height, x:x + width]
    factors = []
    for layer in range(w1.n_images):
        of = f"layer {layer}: " if w1.n_images > 1 else ""
        one, other = (np.asarray(stack.data[layer][inside], dtype=np.float64) for stack in (w1, second))
        both = np.isfinite(one) & np.isfinite(other)
        if left_out is not None:
            both &= ~left_out[inside]
        if np.count_nonzero(both) < 0.1 * both.size:
            raise ValueError(f"{of}The region holds almost no pixels with a value in both images.")
        if np.count_nonzero(both) == 1:  # its factor fits exactly, whatever the noise
            raise ValueError(f"{of}Only one pixel of the region has a value in both images: nothing tells how well it gives the factor.")
        apart = one, other
        one, other = one[both], other[both]
        if one.mean() * other.mean() <= 0:
            raise ValueError(f"{of}The images are zero or negative in the region: no factor makes them equal.")
        factor = float(one.mean() / other.mean())
        # What the pixels differ by with it, against how bright they are.
        unsure = float((one - factor * other).std() / np.sqrt(one.size) / abs(one.mean()))
        if unsure > FACTOR_KNOWN_TO:
            raise ValueError(f"{of}There is too little light in the region: the factor would be known to {100 * unsure:.0f} % only.")
        error = _error_of_mean(apart[0] - factor * apart[1], both) / abs(float(other.mean()))
        factors.append((factor, error))
    return factors


def factor_for_zero(w1: ImageStack, w2: ImageStack, region, *, left_out: np.ndarray | None = None) -> float:
    """:func:`factors_for_zero` of two images."""
    return factors_for_zero(w1, w2, region, left_out=left_out)[0]


def _finite_threshold_values(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Domain segmentation requires finite image values.")
    return values


def _domain_threshold(
    image: np.ndarray,
    *,
    method: str,
    manual_threshold: float,
    dark: bool = False,
) -> float:
    values = _finite_threshold_values(image)
    method = str(method).casefold()
    if method == "manual":
        return float(manual_threshold)
    if is_flat(float(values.min()), float(values.max())):
        return float(values.max() if dark else values.min())  # one domain
    if method == "otsu":
        return otsu_border(values)
    if method == "li":
        return float(filters.threshold_li(values))
    if method == "yen":
        return yen_border(values)
    if method == "mean":
        return float(np.mean(values))
    raise ValueError(f"Unsupported domain segmentation method: {method}.")


def _clean_domain_mask(
    mask: np.ndarray,
    *,
    min_size: int,
    fill_holes: bool,
) -> np.ndarray:
    cleaned = np.asarray(mask, dtype=bool)
    size = max(0, int(min_size))
    if size > 1:
        try:
            cleaned = morphology.remove_small_objects(
                cleaned,
                max_size=size - 1,
            )
        except TypeError:
            cleaned = morphology.remove_small_objects(
                cleaned,
                min_size=size,
            )
    if fill_holes:
        cleaned = ndi.binary_fill_holes(cleaned)
    return np.asarray(cleaned, dtype=bool)


def _fill_signed_holes(
    negative: np.ndarray, positive: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The two domain masks with their holes filled: each hole (pixels of
    neither sign that domains of one sign enclose) takes the sign of the
    domain around it, the sign of most of its neighbours. A hole in a
    negative domain that lies in a positive one is enclosed by both signs,
    and is negative. A hole touched as much by both stays unassigned."""
    undecided = ~(negative | positive)
    holes = undecided & (
        ndi.binary_fill_holes(negative) | ndi.binary_fill_holes(positive)
    )
    regions, count = ndi.label(holes)
    if count == 0:
        return negative, positive
    # The pixels around each hole (its 8 neighbours), each once for every hole
    # that it touches: one between two holes counted for one of them only.
    holes_at = np.pad(regions, 1)
    pixels = np.arange(regions.size).reshape(regions.shape)
    touching = []
    for down, right in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        beside = holes_at[1 + down: 1 + down + regions.shape[0], 1 + right: 1 + right + regions.shape[1]]
        there = (beside > 0) & (regions == 0)
        touching.append(beside[there].astype(np.int64) * regions.size + pixels[there])
    hole, pixel = np.divmod(np.unique(np.concatenate(touching)), regions.size)
    votes = [np.bincount(hole, mask.ravel()[pixel], minlength=count + 1) for mask in (negative, positive)]
    to_negative, to_positive = votes[0] > votes[1], votes[1] > votes[0]
    return negative | to_negative[regions], positive | to_positive[regions]


def _two_kinds(positive: np.ndarray, known: np.ndarray, min_size: int) -> np.ndarray:
    """``positive`` with the patches of fewer than ``min_size`` pixels, of
    either kind, given to the large patch they touch: nothing is neutral.
    Patches that touch no large one stay as they are."""
    positive = positive & known
    while True:
        small = np.zeros(known.shape, dtype=bool)
        numbered = []
        for kind in (positive, known & ~positive):
            patches, _count = ndi.label(kind)
            few = np.bincount(patches.ravel()) < min_size
            few[0] = False
            small |= few[patches]
            numbered.append(patches)
        beside = small & ndi.binary_dilation(known & ~small)
        if not beside.any():
            return positive
        for patches in numbered:
            joins = np.zeros(patches.max() + 1, dtype=bool)
            joins[patches[beside]] = True
            joins[0] = False
            positive ^= joins[patches]


KINDS_APART = 3.5  # spreads: one kind with noise is cut 2.65 apart, an even slope 3.46


def _kinds_apart(values: np.ndarray, border: float) -> float:
    """How far the means of the values from ``border`` on and of those below
    it lie apart, in spreads inside the two; 0 where all are of one kind, and
    1000 at most (two values without noise)."""
    values = values[np.isfinite(values)]
    above, below = values[values >= border], values[values < border]
    if not above.size or not below.size:
        return 0.0
    apart = float(above.mean() - below.mean())
    spread = float(np.sqrt((above.size * above.var() + below.size * below.var()) / values.size))
    return apart / spread if apart < 1000.0 * spread else 1000.0


def _segment_domain_image(
    image: np.ndarray,
    *,
    method: str,
    mode: str,
    manual_threshold: float,
    smoothing_sigma: float,
    min_size: int,
    fill_holes: bool,
) -> tuple[np.ndarray, dict]:
    source = np.asarray(image, dtype=np.float64)
    working = np.array(source, dtype=np.float64, copy=True)
    finite = np.isfinite(working)
    if not np.any(finite):
        raise ValueError("Domain segmentation requires finite image values.")
    if smoothing_sigma > 0:
        # The nearest value, as Filter does: the image's median there turned
        # domain pixels beside empty corners "neutral".
        smoothed_input = nearest_fill(working, ~finite)
        working = ndi.gaussian_filter(smoothed_input, float(smoothing_sigma))
        working[~finite] = np.nan
    # Otsu and Yen have a histogram, which one hot pixel spoils.
    scale, strays = without_strays(source) if str(method).casefold() in ("otsu", "yen") else (source, 0)
    if not strays:
        scale = working
    elif smoothing_sigma > 0:
        scale = ndi.gaussian_filter(nearest_fill(scale, ~finite), float(smoothing_sigma))
        scale[~finite] = np.nan

    mode = str(mode).casefold()
    labels = np.zeros(source.shape, dtype=np.uint32)
    details: dict[str, object] = {
        "method": str(method),
        "mode": mode,
        "smoothing_sigma": float(smoothing_sigma),
        "min_size": int(min_size),
        "fill_holes": bool(fill_holes),
        **({"stray_pixels": strays} if strays else {}),
    }
    if mode == "signed":
        threshold = _domain_threshold(
            np.abs(scale),
            method=method,
            manual_threshold=abs(float(manual_threshold)),
        )
        negative = _clean_domain_mask(
            (working <= -threshold) & (working < 0.0),  # (zero has no sign, also at a threshold of 0)
            min_size=min_size,
            fill_holes=False,
        )
        positive = _clean_domain_mask(
            (working >= threshold) & (working > 0.0),
            min_size=min_size,
            fill_holes=False,
        )
        if fill_holes:
            # Each sign's holes are filled, but not with domains of the other
            # sign: a negative domain inside a positive one stays negative
            # (filling the positive mask made it positive), and a hole takes
            # the sign of the domain around it.
            negative, positive = _fill_signed_holes(negative, positive)
        labels[negative] = 1
        labels[positive] = 2
        details.update(
            {
                "threshold": float(threshold),
                "labels": {
                    0: "background / neutral",
                    1: "negative domain",
                    2: "positive domain",
                },
            }
        )
    elif mode == "two_domains":
        # One border on the values themselves, wherever zero is.
        values = _finite_threshold_values(scale)
        one_value = is_flat(float(values.min()), float(values.max()))
        if one_value and str(method).casefold() != "manual":
            threshold = 0.0  # by its sign
        else:
            threshold = _domain_threshold(scale, method=method, manual_threshold=float(manual_threshold))
        labels[finite] = 1
        labels[_two_kinds((working >= threshold) & finite, finite, min_size)] = 2
        details.update(
            {
                "threshold": float(threshold),
                "kinds_apart": round(_kinds_apart(scale, threshold), 3),
                "labels": {
                    0: "no value",
                    1: "negative domain",
                    2: "positive domain",
                },
            }
        )
    elif mode in {"bright", "dark"}:
        threshold = _domain_threshold(
            scale,
            method=method,
            manual_threshold=float(manual_threshold),
            dark=mode == "dark",
        )
        if mode == "bright":
            foreground = (working >= threshold) & finite
            label_name = "bright domain"
        else:
            foreground = (working <= threshold) & finite
            label_name = "dark domain"
        foreground = _clean_domain_mask(
            foreground,
            min_size=min_size,
            fill_holes=fill_holes,
        )
        labels[foreground] = 1
        details.update(
            {
                "threshold": float(threshold),
                "labels": {0: "background", 1: label_name},
            }
        )
    elif mode == "connected":
        threshold = _domain_threshold(
            scale,
            method=method,
            manual_threshold=float(manual_threshold),
        )
        foreground = _clean_domain_mask(
            (working >= threshold) & finite,
            min_size=min_size,
            fill_holes=fill_holes,
        )
        labels = measure.label(foreground, connectivity=1).astype(np.uint32)
        details.update(
            {
                "threshold": float(threshold),
                "labels": "connected components",
                "domain_count": int(labels.max()),
            }
        )
    else:
        raise ValueError(f"Unsupported domain segmentation mode: {mode}.")
    labels[~finite] = 0  # a hole that was filled can have pixels without a value
    details["pixel_counts"] = {
        int(label): int(np.count_nonzero(labels == label))
        for label in np.unique(labels)
    }
    counts = np.bincount(np.minimum(labels[finite], 2), minlength=3)  # of pixels with a value
    details["pixels_by_class"] = [int(count) for count in counts]
    return labels, details


_CLASSES = {  # by mode: what the labels 0, 1 and 2 are called
    "signed": ("neutral", "negative", "positive"),
    "two_domains": ("no value", "negative", "positive"),
    "bright": ("background", "bright"),
    "dark": ("background", "dark"),
    "connected": ("background", "domains"),
}


def segmentation_found(result: ImageStack) -> dict:
    """The thresholds :func:`segment_domains` found, by layer, and the share
    of the pixels with a value in each class, for the history. A threshold
    cut through the noise of the domains took half of them as neutral, and
    nothing said so."""
    layers = [
        layer
        for layer in result.data_array.attrs[DOMAIN_SEGMENTATION_METADATA_KEY]["layers"]
        if "threshold" in layer  # an empty layer has none
    ]
    if not layers:
        return {}
    counts = np.sum([layer["pixels_by_class"] for layer in layers], axis=0)
    names = _CLASSES[layers[0]["mode"]]
    if names[0] == "no value":  # two kinds: every pixel with a value is one of them
        names, counts = names[1:], counts[1:]
    elif len(names) == 2:  # connected: every number is a domain
        counts = np.array([counts[0], counts[1:].sum()])
    strays = sum(layer.get("stray_pixels", 0) for layer in layers)
    apart = [layer["kinds_apart"] for layer in layers if "kinds_apart" in layer]
    return {
        "thresholds": [layer["threshold"] for layer in layers],
        "percent_of_pixels": {name: float(round(100.0 * count / counts.sum(), 2)) for name, count in zip(names, counts)},
        **({"stray_pixels": strays} if strays else {}),
        **({"kinds_apart": apart[0] if len(apart) == 1 else apart} if apart else {}),
    }


def segmentation_note(result: ImageStack) -> str:
    """The same for the status line: ": threshold ±0.041, 51 % negative …"."""
    found = segmentation_found(result)
    if not found:
        return ""
    shares = found["percent_of_pixels"]
    sign = "±" if "neutral" in shares else ""
    ends = dict.fromkeys(f"{sign}{short_number(end(found['thresholds']))}" for end in (min, max))
    first, *others = shares
    order = list(shares) if first == "negative" else [*others, first]  # what is no domain comes last
    parts = [f"{shares[name]:.0f} % {name}" for name in order]
    return (
        f": threshold {' to '.join(ends)}, {', '.join(parts)}{strays_note(found.get('stray_pixels', 0))}"
        f"{_kinds_note(found.get('kinds_apart'))}"
    )


def _kinds_note(apart: float | list[float] | None) -> str:
    """The word when two kinds were cut out of what may be one."""
    layers = apart if isinstance(apart, list) else [] if apart is None else [apart]
    doubtful = sum(one < KINDS_APART for one in layers)
    if not doubtful:
        return ""
    where = f"in {doubtful} of {len(layers)} layers " if len(layers) > 1 else ""
    return (
        f"; {where}the two kinds hardly stand apart: smooth more (Gaussian sigma), "
        "or the image has a neutral area or only one kind"
    )


def segment_domains(
    source: ImageStack,
    *,
    method: str = "otsu",
    mode: str = "signed",
    manual_threshold: float = 0.0,
    smoothing_sigma: float = 0.0,
    min_size: int = 0,
    fill_holes: bool = True,
    apply_all_layers: bool = False,
    current_index: int = 0,
    name: str = "domains",
    progress: Callable[[int, int], None] | None = None,
) -> ImageStack:
    """Segment magnetic/FE domains in one image or every stack layer.
    ``progress(done, total)`` is told before each and may raise to cancel."""
    fill_holes = bool(fill_holes) and str(mode).casefold() != "two_domains"  # nothing is a hole there
    data = np.asarray(source.data, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError("Domain segmentation requires an image stack.")
    if apply_all_layers:
        indices = list(range(source.n_images))
    else:
        index = int(current_index)
        if index < 0 or index >= source.n_images:
            raise ValueError("Current layer is outside the source stack.")
        indices = [index]
    segmented = []
    layer_details = []
    with_values = layers_with_values(data, indices)
    for done, index in enumerate(indices):
        if progress is not None:
            progress(done, len(indices))
        if index not in with_values:  # empty: no domains there
            segmented.append(np.zeros(data[index].shape, dtype=np.uint32))
            layer_details.append({"source_layer": int(index), "pixel_counts": {0: int(data[index].size)}})
            continue
        labels, details = _segment_domain_image(
            data[index],
            method=method,
            mode=mode,
            manual_threshold=manual_threshold,
            smoothing_sigma=smoothing_sigma,
            min_size=min_size,
            fill_holes=fill_holes,
        )
        segmented.append(labels)
        layer_details.append({"source_layer": int(index), **details})

    source_array = source.data_array
    assert source_array is not None
    if apply_all_layers:
        z_coord = source_array.coords["z"].copy(deep=True)
    else:
        z_coord = source_array.coords["z"].isel(z=indices).copy(deep=True)
    data_array = xr.DataArray(
        np.asarray(segmented, dtype=np.uint32),
        dims=("z", "y", "x"),
        coords={
            "z": z_coord,
            "y": source_array.coords["y"].copy(deep=True),
            "x": source_array.coords["x"].copy(deep=True),
        },
        attrs={
            DOMAIN_SEGMENTATION_METADATA_KEY: {
                "method": str(method),
                "mode": str(mode),
                "manual_threshold": float(manual_threshold),
                "smoothing_sigma": float(smoothing_sigma),
                "min_size": int(min_size),
                "fill_holes": bool(fill_holes),
                "apply_to": "all_layers" if apply_all_layers else "current_layer",
                "layers": layer_details,
            }
        },
        name="domain_segmentation",
    )
    return ImageStack.from_xarray(
        data_array,
        name=name,
        source_path=source.source_path,
    )


def _validate_image_expression_node(node: ast.AST) -> None:
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.USub,
        ast.UAdd,
        ast.Compare,
        *_COMPARISONS,
    )
    if not isinstance(node, allowed_nodes):
        raise ValueError(
            "Formula may only use w1, w2, numbers, arithmetic operators, "
            "comparisons, and supported math functions."
        )
    if isinstance(node, ast.Compare) and len(node.ops) != 1:
        # NumPy compares arrays two at a time only.
        raise ValueError(
            "Compare two values at a time: a < b, not a < b < c."
        )
    if isinstance(node, ast.Name):
        allowed_names = {
            "w1",
            "w2",
            *IMAGE_CALCULATION_FUNCTIONS,
            *IMAGE_CALCULATION_CONSTANTS,
        }
        if node.id not in allowed_names:
            raise ValueError(f"Unknown formula name: {node.id}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Formula functions must be named directly.")
        if node.func.id not in IMAGE_CALCULATION_FUNCTIONS:
            raise ValueError(f"Unsupported formula function: {node.func.id}")
        if node.keywords:
            raise ValueError("Formula functions do not accept keyword arguments.")
    for child in ast.iter_child_nodes(node):
        _validate_image_expression_node(child)


def _image_expression(expression: str) -> ast.Expression:
    """The formula, taken apart and found safe; ValueError when it is not."""
    formula = str(expression).strip().replace("^", "**")
    if not formula:
        raise ValueError("Enter an image calculation formula.")
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid formula: {exc.msg}") from exc
    _validate_image_expression_node(tree)
    # a^b^c: Igor reads (a^b)^c, Python a^(b^c). Neither without brackets.
    refuse_power_chains(tree, formula)
    refuse_wrong_arguments(tree)
    return tree


def _images_calculated_with(node: ast.AST) -> set[str]:
    """Which of w1 and w2 the values of a formula are made of: not one that is
    only compared, as in the condition of ``where(w2 > 0.1, w1, nan)``."""
    if isinstance(node, ast.Compare):
        return set()
    if isinstance(node, ast.Name):
        return {node.id} & {"w1", "w2"}
    masks = isinstance(node, ast.Call) and node.func.id == "where"
    return set().union(*map(_images_calculated_with, node.args[1:] if masks else ast.iter_child_nodes(node)))


def evaluate_image_expression(
    expression: str,
    w1: np.ndarray,
    w2: np.ndarray,
) -> np.ndarray:
    """Evaluate a safe vectorized expression using image variables w1/w2."""
    tree = _image_expression(expression)
    tree = ast.fix_missing_locations(_ComparisonCalls().visit(tree))
    w1 = np.asarray(w1)
    w2 = np.asarray(w2)
    # float64, or complex128 for complex values (complex arithmetic).
    namespace = {
        "w1": np.asarray(w1, dtype=complex_data.working_dtype(w1.dtype)),
        "w2": np.asarray(w2, dtype=complex_data.working_dtype(w2.dtype)),
        **IMAGE_CALCULATION_FUNCTIONS,
        "minimum": _real_comparison(np.minimum),
        "maximum": _real_comparison(np.maximum),
        **{
            call: _comparison(function, symbol)
            for call, symbol, function in _COMPARISONS.values()
        },
        **IMAGE_CALCULATION_CONSTANTS,
    }
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            result = eval(
                compile(tree, "<image-calculation>", "eval"),
                {"__builtins__": {}},
                namespace,
            )
        except (TypeError, ArithmeticError) as exc:  # % of complex values, 1/0
            raise ValueError(f"The formula cannot be calculated: {exc}") from exc
    result = np.asarray(result)
    return np.asarray(result, dtype=complex_data.working_dtype(result.dtype))


def _is_a_mask(data) -> bool:
    """Whether an image, or all images of a stack, hold only 1 and pixels
    without a value, and at least one of these."""
    gaps = False
    for part in data:  # (a chunk or a layer: most are told by the first)
        missing = np.isnan(part)
        if not np.all(missing | (part == 1)):
            return False
        gaps = gaps or bool(missing.any())
    return gaps


def masks_with_unit(w1: ImageStack, w2: ImageStack) -> frozenset[str]:
    """Which of w1 and w2 is a mask of 1 and NaN beside an image with a unit:
    the unit it has is that of the counts it was made of, which Duplicate and
    an overwritten wave keep."""
    if not all(shared_value_attrs([image])[0] for image in (w1, w2)):
        return frozenset()
    return frozenset(name for name, image in (("w1", w1), ("w2", w2)) if _is_a_mask(image.data))


def attrs_of_all_chunks(attrs: list[dict]) -> dict:
    """The unit and quantity of a result by those of each of its chunks: what
    all of them say. (w1/w2 of a dark chunk is 0, as w1 is there.)"""
    return attrs[0] if all(one == attrs[0] for one in attrs) else {}


def _attrs_of_a_mask(result: np.ndarray, expression: str, masks: frozenset[str], **images: ImageStack) -> dict:
    """The unit and the quantity of the one of ``images`` whose values
    ``result`` has wherever it has any, as ``where(w2 > 0.1, w1, nan)`` and
    ``w1*w2`` with a mask of 1 and NaN do: an angle stays an angle, with
    circular means and its place on the image. {} for the result of a
    calculation. The numbers do not tell when both images have a unit and are
    calculated with: degrees divided by 1 degree are no angle. Only one of
    ``masks`` (:func:`masks_with_unit`) changes no unit by its own."""
    used = _images_calculated_with(_image_expression(expression).body)
    with_unit = [
        (images[name], kept) for name in (used - masks or used) if (kept := shared_value_attrs([images[name]])[0])
    ]
    if len(with_unit) != 1:
        return {}
    [(image, kept)], known = with_unit, ~np.isnan(result)
    first, values = int(known.argmax()), np.asarray(image.data)  # the first value tells most calculations
    if known.any() and result.flat[first] != values.flat[first]:
        return {}
    return kept if np.array_equal(result[known], values[known]) else {}


def calculate_image_expression_stack(
    w1: ImageStack,
    w2: ImageStack,
    *,
    expression: str,
    name: str = "image_calculation",
    masks: frozenset[str] | None = None,
) -> ImageStack:
    """``masks``: :func:`masks_with_unit` of the whole datasets, when w1 and
    w2 are one chunk of them, where a mask can be 1 everywhere."""
    if w1.data.shape != w2.data.shape:
        raise ValueError("w1 and w2 must have identical dimensions.")
    w2 = w2.along(w1, layers=True)
    result = evaluate_image_expression(expression, w1.data, w2.data)
    # float64, or complex128 when the result is complex.
    dtype = complex_data.working_dtype(result.dtype)
    if result.shape == ():
        result = np.full(w1.data.shape, result[()], dtype=dtype)
    if result.shape != w1.data.shape:
        try:
            result = np.broadcast_to(result, w1.data.shape).astype(
                dtype,
                copy=False,
            )
        except ValueError as exc:
            raise ValueError(
                "Formula result cannot be broadcast to the image shape."
            ) from exc
    source = w1.data_array
    assert source is not None
    data_array = xr.DataArray(
        np.asarray(result, dtype=dtype),
        dims=("z", "y", "x"),
        coords={
            axis: source.coords[axis].copy(deep=True)
            for axis in ("z", "y", "x")
        },
        attrs=_attrs_of_a_mask(result, expression, masks_with_unit(w1, w2) if masks is None else masks, w1=w1, w2=w2),
        name="image_calculation",
    )
    return ImageStack.from_xarray(data_array, name=name)


def _mean_and_rounding(data, layers: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The mean of these layers, and how much of it can be rounding: nothing
    of one layer."""
    total, size = (np.zeros(data.shape[1:], dtype=np.float64) for _ in range(2))
    for layer in layers:
        values = np.asarray(data[layer], dtype=np.float64)
        total += values
        size += np.abs(values)
    count = len(layers)
    return total / count, (count - 1) * np.finfo(np.float64).eps * size / count


def calculate_averaged_xmcd(
    source: ImageStack,
    w1_indices: list[int] | tuple[int, ...],
    w2_indices: list[int] | tuple[int, ...],
    *,
    leave_out: float = 0.0,
    left_out: list[int] | None = None,
    name: str = "xmcd",
) -> ImageStack:
    """The XMC(L)D of two means of layers of ``source``; ``leave_out`` and
    ``left_out`` as in :func:`calculate_xmcd_stack`."""
    first_indices = [int(index) for index in w1_indices]
    second_indices = [int(index) for index in w2_indices]
    if not first_indices or not second_indices:
        raise ValueError("Both XMCD averages require at least one layer.")
    for index in (*first_indices, *second_indices):
        if index < 0 or index >= source.n_images:
            raise ValueError(f"Layer {index} is outside the source stack.")
    first, first_rounding = _mean_and_rounding(source.data, first_indices)
    second, second_rounding = _mean_and_rounding(source.data, second_indices)
    denominator = first + second
    # What only rounding keeps from zero, in whatever order it was added up.
    denominator[np.abs(denominator) <= first_rounding + second_rounding] = 0.0
    xmcd = np.full(first.shape, np.nan, dtype=np.float64)
    np.divide(
        first - second,
        denominator,
        out=xmcd,
        where=denominator != 0.0,
    )
    if leave_out:
        _leave_out(xmcd, denominator, leave_out, left_out)
    source_array = source.data_array
    assert source_array is not None
    data_array = xr.DataArray(
        xmcd[np.newaxis, :, :],
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                [0.0],
                dims=("z",),
                attrs={"long_name": "XMCD", "units": "index"},
            ),
            "y": source_array.coords["y"].copy(deep=True),
            "x": source_array.coords["x"].copy(deep=True),
        },
        attrs={},
        name="xmcd",
    )
    return ImageStack.from_xarray(
        data_array,
        name=name,
        source_path=source.source_path,
    )


def split_stack_xmcd_indices(n_images: int) -> tuple[list[int], list[int]]:
    count = int(n_images)
    if count < 2:
        raise ValueError("Split-stack XMCD requires at least two layers.")
    first, second = np.array_split(np.arange(count, dtype=int), 2)
    return first.tolist(), second.tolist()


def random_sample_xmcd_indices(
    n_images: int,
    sample_size: int,
    *,
    seed: int | None = None,
) -> tuple[list[int], list[int], int]:
    count = int(n_images)
    size = int(sample_size)
    if count < 2:
        raise ValueError("Random-sample XMCD requires at least two layers.")
    if size < 1 or size > count:
        raise ValueError(f"N must be between 1 and {count}.")
    resolved_seed = (
        int(seed)
        if seed is not None
        else int(np.random.SeedSequence().generate_state(1)[0])
    )
    rng = np.random.default_rng(resolved_seed)
    if size <= count / 2:
        selected = rng.choice(count, size=2 * size, replace=False)
        first = selected[:size]
        second = selected[size:]
    else:
        first = rng.choice(count, size=size, replace=False)
        second = rng.choice(count, size=size, replace=False)
    return (
        [int(index) for index in first],
        [int(index) for index in second],
        resolved_seed,
    )


def calculate_xmcd_combinations(
    source: ImageStack,
    *,
    leave_out: float = 0.0,
    left_out: list[int] | None = None,
    progress: Callable[[int, int], None] | None = None,
    name: str = "xmcdcomb3d",
) -> ImageStack:
    """The XMC(L)D of every pair of layers; ``leave_out``, ``left_out`` and
    ``progress`` as in :func:`calculate_xmcd_stack`, pair by pair."""
    if source.n_images < 2:
        raise ValueError(
            "XMC(L)D combinations require an image stack with at least "
            "two layers."
        )
    pairs = [
        (first, second)
        for first in range(source.n_images)
        for second in range(first + 1, source.n_images)
    ]
    # As Rotate image and Resample: a result that does not fit would freeze
    # the computer, and unsaved work with it (100 images of 1024 x 1024: 39 GB).
    size, memory = 8.0 * len(pairs) * float(np.prod(source.data.shape[1:])), physical_memory()
    if memory is not None and size > memory / 2:
        raise ValueError(
            f"The {len(pairs):,} pairs of the {source.n_images} layers would take {size / 2**30:.3g} GB; "
            f"this computer has {memory / 2**30:.3g} GB. Extract fewer layers first, or bin the images."
        )
    data = np.empty(
        (len(pairs), *source.data.shape[1:]),
        dtype=np.float64,
    )
    pair_metadata = []
    z_unit = source.axis_units("z")
    for output_layer, (first, second) in enumerate(pairs):
        if progress is not None:
            progress(output_layer, len(pairs))
        w1 = np.asarray(source.data[first], dtype=np.float64)
        w2 = np.asarray(source.data[second], dtype=np.float64)
        denominator = w1 + w2
        layer = np.full(w1.shape, np.nan, dtype=np.float64)
        np.divide(
            w1 - w2,
            denominator,
            out=layer,
            where=denominator != 0.0,
        )
        if leave_out:
            _leave_out(layer, denominator, leave_out, left_out, output_layer)
        data[output_layer] = layer
        pair_metadata.append(
            {
                "output_layer": int(output_layer),
                "source_layers": (int(first), int(second)),
                "z_values": (
                    float(source.z_value(first)),
                    float(source.z_value(second)),
                ),
                "z_units": z_unit,
            }
        )
    source_array = source.data_array
    assert source_array is not None
    data_array = xr.DataArray(
        data,
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(
                np.arange(len(pairs), dtype=np.float64),
                dims=("z",),
                attrs={
                    "long_name": "combination",
                    "units": "index",
                },
            ),
            "y": source_array.coords["y"].copy(deep=True),
            "x": source_array.coords["x"].copy(deep=True),
        },
        attrs={
            XMCD_COMBINATION_PAIRS_METADATA_KEY: pair_metadata,
        },
        name="xmcd",
    )
    return ImageStack.from_xarray(data_array, name=name)


class InteractiveWarpWindow(QMainWindow):
    """Auxiliary w1/w2 landmark window for interactive affine alignment."""

    closed = pyqtSignal()
    target_moved = pyqtSignal(int)

    def __init__(self, points: np.ndarray, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Warp: reference on w1")
        self.resize(760, 680)
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        self.btn_reference = ToolButton("Reference", "pin")
        self.btn_reference.installEventFilter(self)
        self.btn_hist = ToolButton("Hist", "histogram", checkable=True)
        self.btn_restore = ToolButton(
            "Restore", "restore",
            tooltip="Start afresh: the cursors at their first places on w1, and w2 not warped",
        )
        self.btn_apply = ToolButton(
            "Apply Warping", "warp", primary=True,
            tooltip="Keep w2 warped as it is now, and close this window. "
            "Closed without it, the window leaves w2 as it was.",
        )
        self.toolbar = Toolbar()
        self.toolbar.add_group(self.btn_reference)
        self.toolbar.add_group(self.btn_hist)
        self.toolbar.add_end(self.btn_restore, self.btn_apply)
        layout.addWidget(self.toolbar)
        controls = QHBoxLayout()
        self.lbl_stage = QLabel()
        self.lbl_stage.setWordWrap(True)
        controls.addWidget(self.lbl_stage, stretch=1)
        self.viewer = PEEMImageView(PEEMSignals())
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
            controls.addWidget(widget)
        self.btn_hist.toggled.connect(self.hist_levels.set_visible)
        layout.addLayout(controls)
        layout.addWidget(self.viewer, stretch=1)
        self.setCentralWidget(panel)

        self.targets: list[pg.TargetItem] = []
        colors = ("#d32f2f", "#1976d2", "#2e7d32")
        for index, (point, color) in enumerate(zip(points, colors)):
            target = pg.TargetItem(
                pos=tuple(point),
                size=16,
                symbol="crosshair",
                pen=pg.mkPen(color, width=2),
                hoverPen=pg.mkPen(color, width=3),
                movable=True,
                label=str(index + 1),
                labelOpts={"color": color},
            )
            target.setZValue(60)
            target.sigPositionChanged.connect(
                lambda _target, i=index: self.target_moved.emit(i)
            )
            self.viewer.plot.addItem(target)
            self.targets.append(target)

    def show_image(self, stack: ImageStack, image: np.ndarray, stage: str) -> None:
        is_reference = str(stage) == "reference"
        self.setWindowTitle("Warp: reference on w1" if is_reference else "Warp: w2")
        self.lbl_stage.setText(
            "1. Put the three cursors on three features of w1, then press Reference."
            if is_reference
            else "2. Move the cursors to the same features of w2, then press Apply Warping."
        )
        self.btn_reference.set_state("plain" if is_reference else "on")
        self.btn_reference.setToolTip(
            "Take the places of the three cursors on w1 as the reference"
            if is_reference
            else "Back to w1, to move the reference"
        )
        self.viewer.set_image(
            np.asarray(image, dtype=np.float64),
            x_coords=stack.x_coords,
            y_coords=stack.y_coords,
            axis_labels={
                "x": stack.axis_label("x"),
                "y": stack.axis_label("y"),
            },
            auto_levels=True,
            reset_view=self.viewer.current_image is None,
        )

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        # A double click on Reference is one press: the second went back to w1.
        if watched is self.btn_reference and event.type() == QEvent.Type.MouseButtonDblClick:
            return True
        return super().eventFilter(watched, event)

    def _remove_targets_for_close(self) -> None:
        for target in list(self.targets):
            try:
                target.blockSignals(True)
                self.viewer.plot.removeItem(target)
            except RuntimeError:
                pass
        self.targets.clear()

    def closeEvent(self, event) -> None:
        self._remove_targets_for_close()
        self.viewer.cleanup_for_close()
        self.closed.emit()
        super().closeEvent(event)


class InteractiveXMCDWindow(QMainWindow):
    save_requested = pyqtSignal()
    closed = pyqtSignal()
    activated = pyqtSignal(str)
    roi_changed = pyqtSignal(str)
    line_roi_changed = pyqtSignal(str)
    line_roi_finished = pyqtSignal(str)
    result_recalculated = pyqtSignal(str, object)

    def __init__(
        self,
        w1: ImageStack,
        w2: ImageStack,
        *,
        w1_name: str,
        w2_name: str,
        leave_out: float = 0.0,
        parent=None,
    ) -> None:
        """``leave_out``: Leave out dark pixels to begin with, in per cent; 0
        is off."""
        super().__init__(parent, Qt.WindowType.Window)
        if w1.n_images != 1 or w2.n_images != 1:
            raise ValueError("Interactive XMCD requires two single images.")
        if w1.data.shape != w2.data.shape:
            raise ValueError("w1 and w2 must have identical dimensions.")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Interactive XMCD: {w1_name}, {w2_name}")
        self.resize(950, 760)
        self.item_id = ""
        self.current_index = 0
        self._w1 = w1.copy(deep=True)
        self._w2_original = w2.along(w1).copy(deep=True)
        self.w2_turned = reversed_axes(w2, self._w2_original)  # before it was moved
        self._w1_name = str(w1_name)
        self._w2_name = str(w2_name)
        # Whether the dataset holds other values by now than the copy here.
        self._source_watches: dict[str, Callable[[], bool]] = {}
        # Align (click-to-align): w1 and w2 side by side with a crosshair
        # each; Apply shift moves w2 so that its point meets w1's.
        self._aligning = False
        self._levels_before_align = None  # of the result: w1 has its own
        self._w2_shifted = np.asarray(
            self._w2_original.data,
            dtype=np.float64,
        ).copy()
        self._sum_image = np.asarray(
            self._w1.data,
            dtype=np.float64,
        ) + self._w2_shifted
        self._drift_yx = [0.0, 0.0]
        self._warp_reference_points: np.ndarray | None = None
        self._warp_current_points: np.ndarray | None = None
        self._warp_matrix = np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        self._syncing_warp_targets = False
        # What Apply Warping kept: the matrix, and the points on w1 and on w2.
        # The three above are those of the warp window while it is open.
        self._applied_warp = (np.eye(2, 3), None, None)
        # The points on w1 and on w2 that the preview shown was made from (the
        # cursors can be elsewhere: back on w1, or on one line).
        self._preview_points = (None, None)
        # Where the reference was set last, in pixels of w1: the next time Warp
        # is pressed the cursors start there. (The main window gives the windows
        # of one w1 the same one.)
        self.warp_memory: dict = {}
        self._tight_resize_running = False
        self._leave_out_moved = False  # to the other line, while the window was fitted to the image
        self._tight_resize_axis = "width"
        self._tight_resize_timer = QTimer(self)
        self._tight_resize_timer.setSingleShot(True)
        self._tight_resize_timer.setInterval(120)
        self._tight_resize_timer.timeout.connect(
            self._apply_tight_display_resize
        )
        self._result = calculate_xmcd_stack(
            self._w1,
            self._w2_original,
            name="iXMCD",
        )

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        view_controls = QHBoxLayout()
        view_controls.setSpacing(5)
        self.btn_save = ToolButton(
            "Save XMCD", "save", primary=True,
            tooltip="Save the result to the Data Browser",
        )
        self.btn_restore = ToolButton(
            "Restore", "restore", tooltip="Undo the factor, drift and warp changes, Zero in ROI and Leave out dark pixels"
        )
        self.btn_show_stats = ToolButton(
            "Stats", "stats", checkable=True,
            tooltip="Show statistics of the images and the result",
        )
        self.chk_show_sum = ToolButton("Show sum", "sum", checkable=True)
        self.chk_show_sum.setToolTip(
            "Show or hide the live w1 + f·w2 image, what the XMCD divides by. "
            "The sum updates after a change of the factor, translations and "
            "warping."
        )
        self.btn_warp_image = ToolButton("Warp", "warp", checkable=True)
        self.btn_warp_image.setToolTip(
            "Experimental: put three cursors on features of w1, then on the same "
            "ones of w2, in a window of its own; Apply Warping there warps w2."
        )
        self.btn_align = ToolButton("Align", "pin", checkable=True)
        self.btn_align.setToolTip(
            "Align w2 to w1: w1 and w2 side by side, a crosshair in each. "
            "Put both on one feature (drag them, or click it), then Apply "
            "shift moves w2."
        )
        # A button of the bar, beside Align (the user's wish, 25 December 2026; a tick in the row below before).
        self.chk_zero = ToolButton("Zero in ROI", "rectangle", checkable=True)
        self._zero_doubt_shown = False
        self.chk_zero.setToolTip(
            "A blue rectangle for a place without magnetic signal: with the factor, w1 and w2 are equally bright there. "
            "Drag it and its corners; the factor follows, also when w2 is moved or warped."
        )
        self.toolbar = Toolbar()
        self.toolbar.add_group(self.btn_warp_image)
        self.toolbar.add_group(self.btn_show_stats, self.chk_show_sum)
        self.toolbar.add_group(self.btn_align, self.chk_zero)
        self.toolbar.add_end(self.btn_restore, self.btn_save)

        self.spin_factor = CompactDoubleSpinBox()
        self.spin_factor.setDecimals(6)
        self.spin_factor.setRange(-1_000_000.0, 1_000_000.0)
        self.spin_factor.setSingleStep(0.01)
        self.spin_factor.setValue(1.0)
        self.spin_factor.setKeyboardTracking(False)
        set_spin_box_width(self.spin_factor, 50)
        self.spin_factor.setMaximumWidth(self.spin_factor.minimumWidth() + 26)  # 1.088364, where there is room
        self.spin_drift = CompactDoubleSpinBox()
        self.spin_drift.setDecimals(6)
        self.spin_drift.setRange(0.000001, 1_000_000.0)
        self.spin_drift.setSingleStep(0.1)
        self.spin_drift.setValue(1.0)
        self.spin_drift.setKeyboardTracking(False)
        set_spin_box_width(self.spin_drift, 50)
        view_controls.addWidget(QLabel("Factor"))
        view_controls.addWidget(self.spin_factor)
        self.leave_out = LeaveOutRow("w1 + f·w2")
        self.leave_out.set_percent(leave_out)
        self.leave_out.setMinimumWidth(1)  # it moves to a line of its own before it is squeezed
        self.leave_out.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self._leave_out_problem = ""
        self._dark_pixels = LeftOut()
        self._view_controls = view_controls
        self._second_line = QHBoxLayout()
        view_controls.addWidget(QLabel("Drift px"))
        view_controls.addWidget(self.spin_drift)

        self.btn_lock_hist_sigma = QPushButton("µ±3σ")
        self.btn_lock_hist_sigma.setToolTip(
            "Set XMCD contrast to mean plus or minus three sigma."
        )
        self.btn_hist = QPushButton("Hist")
        self.chk_lock_levels = QCheckBox("Lock")
        self.chk_lock_levels.setToolTip(
            "Lock contrast and freeze the histogram levels."
        )
        # Toggle buttons: "1:1" in a square, "t" (Tight) in a filled square.
        self.chk_aspect_1_to_1 = QPushButton()
        configure_aspect_toggle(self.chk_aspect_1_to_1, tight=False)
        self.chk_tight_display = QPushButton()
        configure_aspect_toggle(self.chk_tight_display, tight=True)
        view_controls.addWidget(self.btn_hist)
        view_controls.addWidget(self.chk_aspect_1_to_1)
        view_controls.addWidget(self.chk_tight_display)
        view_controls.addWidget(self.leave_out)
        view_controls.addStretch()

        self.signals = PEEMSignals()
        self.viewer = PEEMImageView(self.signals)
        self.sum_signals = PEEMSignals()
        self.sum_viewer = PEEMImageView(self.sum_signals)
        self.sum_viewer.hide()
        self._warp_window: InteractiveWarpWindow | None = None
        self._closing_warp_window = False
        self._warp_targets: list[pg.TargetItem] = []
        configure_histogram_toggle(
            self.btn_hist,
            self.viewer.hist,
            self.sum_viewer.hist,
            visible=False,
        )
        for button in (self.chk_aspect_1_to_1, self.chk_tight_display):
            button.setFixedHeight(self.btn_hist.sizeHint().height())
        self.hist_levels = HistogramLevelControls(
            self.viewer.hist,
            self.sum_viewer.hist,
            parent=self,
            on_apply=self._histogram_levels_manually_set,
            lock_widget=self.chk_lock_levels,
            # w1 beside w2 while aligning; else the sum has levels of its own.
            together=lambda: self._aligning,
        )
        self.histogram_row = build_histogram_row(
            buttons=(self.btn_lock_hist_sigma,),
            lock=self.chk_lock_levels,
            low=(self.hist_levels.lbl_low, self.hist_levels.edit_low),
            high=(self.hist_levels.lbl_high, self.hist_levels.edit_high),
        )
        self.btn_hist.toggled.connect(self.histogram_row.setVisible)
        self.btn_hist.toggled.connect(self.hist_levels.set_visible)
        self.signals.roi_changed.connect(self._on_roi_changed)
        self.signals.line_profile_changed.connect(
            lambda *_: self.line_roi_changed.emit(self.item_id)
        )
        self.signals.line_profile_finished.connect(
            lambda *_: self.line_roi_finished.emit(self.item_id)
        )
        note = QLabel(
            "The arrow keys move a private copy of w2 (after typing, press "
            "Return); Align puts a feature of w2 on the same one of w1. "
            "Experimental warp uses three point pairs; it always resamples "
            "from the original. The Data Browser sources are never modified."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        self.lbl_stats = QLabel()
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        set_label_role(self.lbl_stats, "panel")
        self.lbl_stats.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        self.lbl_stats.hide()

        self.lbl_changed = wrap_without_widening(QLabel())
        set_label_role(self.lbl_changed, "warning")
        self.lbl_changed.hide()

        self.align_bar = QFrame()
        align_layout = QHBoxLayout(self.align_bar)
        align_layout.setContentsMargins(6, 4, 6, 4)
        self.lbl_align_hint = QLabel(
            "Align w2 to w1: put each crosshair on the same feature, in w1 "
            "and in w2 (drag it, or click the feature; zoom is linked)."
        )
        self.lbl_align_hint.setWordWrap(True)
        set_label_role(self.lbl_align_hint, "hint")
        self.lbl_align_shift = QLabel()
        set_label_role(self.lbl_align_shift, "panel")
        self.btn_apply_align = QPushButton("Apply shift")
        self.btn_apply_align.setToolTip(
            "Move w2 so that its crosshair's point meets w1's; the arrow "
            "keys then refine it, and Restore undoes it."
        )
        self.btn_cancel_align = QPushButton("Cancel")
        align_layout.addWidget(self.lbl_align_hint, stretch=1)
        align_layout.addWidget(self.lbl_align_shift)
        align_layout.addWidget(self.btn_apply_align)
        align_layout.addWidget(self.btn_cancel_align)
        self.align_bar.hide()

        layout.addWidget(self.toolbar)
        layout.addLayout(view_controls)
        layout.addLayout(self._second_line)
        layout.addWidget(self.align_bar)
        layout.addWidget(self.histogram_row)
        viewer_row = QHBoxLayout()
        viewer_row.addWidget(self.viewer, stretch=1)
        viewer_row.addWidget(self.sum_viewer, stretch=1)
        layout.addLayout(viewer_row, stretch=1)
        layout.addWidget(self.lbl_changed)
        layout.addWidget(self.lbl_stats)
        layout.addWidget(note)
        self.setCentralWidget(panel)

        self.btn_save.clicked.connect(self.save_requested)
        self.btn_restore.clicked.connect(self.restore)
        self.btn_show_stats.toggled.connect(self._show_stats_toggled)
        self.chk_show_sum.toggled.connect(self._show_sum_toggled)
        self.btn_hist.toggled.connect(
            self._schedule_tight_display_resize
        )
        self.btn_warp_image.toggled.connect(self._warp_mode_toggled)
        self.btn_align.toggled.connect(self._align_toggled)
        self.btn_apply_align.clicked.connect(self.apply_align)
        self.btn_cancel_align.clicked.connect(
            lambda: self.btn_align.setChecked(False)
        )
        for viewer, signals in (
            (self.viewer, self.signals),
            (self.sum_viewer, self.sum_signals),
        ):
            signals.crosshair_moved.connect(self._update_align_shift)
            signals.left_clicked.connect(
                lambda x, y, viewer=viewer: self._align_clicked(viewer, x, y)
            )
        self.spin_factor.valueChanged.connect(self._factor_typed)
        self._zero_roi: pg.ROI | None = None
        self._zero_factor: float | None = None  # with all its digits
        self._zero_error = 0.0
        self._zero_size: tuple[float, float] = (0.0, 0.0)
        self._zero_problem = ""
        self._zero_left_out = 0  # pixels of the region that do not count
        self._result_outside: np.ndarray | None = None  # _outside_w2 of the result
        self._zero_timer = QTimer(self)  # (while it is dragged, not for every pixel)
        self._zero_timer.setSingleShot(True)
        self._zero_timer.setInterval(30)
        self._zero_timer.timeout.connect(self.recalculate)
        self.chk_zero.toggled.connect(self._zero_toggled)
        self.leave_out.changed.connect(self.recalculate)
        self.btn_lock_hist_sigma.clicked.connect(self._set_histogram_mean_sigma)
        self.chk_aspect_1_to_1.toggled.connect(
            self._set_viewer_aspect_locked
        )
        self.chk_tight_display.toggled.connect(
            self._set_tight_display
        )
        panel.installEventFilter(self)
        for child in panel.findChildren(QWidget):
            child.installEventFilter(self)
        self.viewer.setFocus()  # the arrow keys move w2 from the start
        self.recalculate()

    def _default_warp_points(self) -> np.ndarray:
        x_values = np.asarray(self._w1.x_coords, dtype=np.float64)
        y_values = np.asarray(self._w1.y_coords, dtype=np.float64)
        x0, x1 = float(np.min(x_values)), float(np.max(x_values))
        y0, y1 = float(np.min(y_values)), float(np.max(y_values))
        return np.asarray(
            [
                [x0 + 0.28 * (x1 - x0), y0 + 0.28 * (y1 - y0)],
                [x0 + 0.72 * (x1 - x0), y0 + 0.28 * (y1 - y0)],
                [x0 + 0.50 * (x1 - x0), y0 + 0.72 * (y1 - y0)],
            ],
            dtype=np.float64,
        )

    def _first_warp_points(self) -> np.ndarray:
        """Where the cursors start on w1: at the reference set last, or at their
        first places."""
        pixels = self.warp_memory.get("pixels")
        if pixels is None or self.warp_memory.get("shape") != self._w1.shape2d:
            return self._default_warp_points()
        return self._warp_points_from_pixels(pixels)

    def _open_warp_window(self) -> None:
        points = self._first_warp_points()
        self._warp_current_points = points.copy()
        self._warp_reference_points = None  # w1 first; w2 stays as it is applied
        window = InteractiveWarpWindow(points, self)
        window.target_moved.connect(self._warp_target_moved)
        window.btn_reference.clicked.connect(self._warp_reference_clicked)
        window.btn_restore.clicked.connect(self._start_warp_afresh)
        window.btn_apply.clicked.connect(self._apply_warp)
        window.closed.connect(self._warp_window_closed)
        self._warp_window = window
        self._warp_targets = window.targets
        window.show_image(self._w1, self._w1.data[0], "reference")
        self._warp_changed()
        placer = getattr(
            self.parent(),
            "_place_window_on_available_screen",
            None,
        )
        if callable(placer):
            placer(window, force=True)
        window.show()
        window.raise_()
        window.activateWindow()

    def _warp_window_closed(self) -> None:
        self._warp_window = None
        self._warp_targets = []
        shown = self._warp_matrix
        self._warp_matrix, self._warp_reference_points, self._warp_current_points = (
            None if kept is None else kept.copy() for kept in self._applied_warp
        )
        if not np.array_equal(shown, self._warp_matrix):
            # Not applied: w2 goes back to what it was before. (Also when the
            # whole window closes: a live profile of the result stays open.)
            self._resample_w2()
            self.recalculate()
        self._warp_changed()
        if not self._closing_warp_window and self.btn_warp_image.isChecked():
            self.btn_warp_image.setChecked(False)

    def _close_warp_window(self) -> None:
        window = self._warp_window
        if window is None:
            return
        self._closing_warp_window = True
        try:
            window.close()
        finally:
            self._closing_warp_window = False
            self._warp_window = None
            self._warp_targets = []

    def _apply_warp(self) -> None:
        """Keep the warp shown, and close the warp window."""
        points = (None, None) if self._no_warp(self._warp_matrix) else self._preview_points
        self._applied_warp = (self._warp_matrix.copy(), *points)
        self.btn_warp_image.setChecked(False)

    def _start_warp_afresh(self) -> None:
        """Restore of the warp window: w1 again with the cursors at their first
        places, and w2 not warped. Only Apply Warping takes away a warp that
        was applied before."""
        self.warp_memory.clear()
        self._warp_reference_points = None
        self._set_target_positions(self._default_warp_points())
        self._show_warp(np.eye(2, 3))

    @staticmethod
    def _no_warp(matrix) -> bool:
        return bool(np.allclose(matrix, np.eye(2, 3), rtol=0.0, atol=1e-9))

    def _show_warp(self, matrix, points=(None, None)) -> None:
        """w2 warped by ``matrix``, made from ``points`` on w1 and on w2, in the
        result: a preview until it is applied."""
        self._warp_matrix = np.asarray(matrix, dtype=np.float64)
        self._preview_points = tuple(None if kept is None else kept.copy() for kept in points)
        self._resample_w2()
        self.recalculate()
        self._warp_changed()

    def _warp_changed(self) -> None:
        """Apply Warping while there is something to apply; the result can be
        saved while it shows no mere preview."""
        preview = self._warp_window is not None and not np.allclose(
            self._warp_matrix, self._applied_warp[0], rtol=0.0, atol=1e-9
        )
        if self._warp_window is not None:
            self._warp_window.btn_apply.setEnabled(preview)
        self.btn_save.setEnabled(not preview)
        self.btn_save.setToolTip(
            "The result shows a preview of the warping: press Apply Warping, or "
            "close the warp window to leave w2 as it was"
            if preview
            else "Save the result to the Data Browser"
        )

    def _translated_w2_image(self) -> np.ndarray:
        # As drift correction moves a layer: a gap (NaN) stays one, where
        # a plain linear shift widened it by a pixel even for a whole one.
        return apply_shift(
            np.asarray(self._w2_original.data[0], dtype=np.float64),
            tuple(self._drift_yx),
            order=1,
            mode="nearest",
        )

    def _show_warp_preview(self) -> None:
        if self._warp_window is None:
            return
        if self._warp_reference_points is None:
            self._warp_window.show_image(
                self._w1, self._w1.data[0], "reference"
            )
        else:
            # On w1's axes, as the reference cursors were placed: pixel for
            # pixel, as the XMCD pairs the two (w2's own axes may differ).
            self._warp_window.show_image(
                self._w1,
                self._translated_w2_image(),
                "alignment",
            )

    def _warp_mode_toggled(self, enabled: bool) -> None:
        if enabled:
            self._open_warp_window()
        else:
            self._close_warp_window()

    def _target_positions(self) -> np.ndarray:
        if not self._warp_targets:
            return (
                self._default_warp_points()
                if self._warp_current_points is None
                else self._warp_current_points.copy()
            )
        return np.asarray(
            [[float(target.pos().x()), float(target.pos().y())]
             for target in self._warp_targets],
            dtype=np.float64,
        )

    def _set_target_positions(self, points: np.ndarray) -> None:
        self._syncing_warp_targets = True
        try:
            for target, point in zip(self._warp_targets, points):
                target.setPos(float(point[0]), float(point[1]))
        finally:
            self._syncing_warp_targets = False
        self._warp_current_points = np.asarray(points, dtype=np.float64).copy()

    def _warp_reference_clicked(self) -> None:
        """Reference: the cursors' places on w1 are taken, and w2 is shown; or,
        with w2 shown, back to w1 to move them."""
        points = self._target_positions()
        if self._warp_reference_points is not None:
            reference, self._warp_reference_points = self._warp_reference_points, None
            self._set_target_positions(reference)
            self._show_warp_preview()
            return
        pixels = self._warp_points_to_pixels(points)
        try:
            _affine_matrix_from_point_pairs(pixels, pixels)
        except (ValueError, np.linalg.LinAlgError):
            self._warp_window.lbl_stage.setText(
                "The three cursors lie on one line: move one of them aside, then press Reference."
            )
            return
        self._warp_reference_points = points.copy()
        self.warp_memory.update(pixels=pixels, shape=self._w1.shape2d)
        # On w2 the cursors start where the warp so far has these points: at the
        # same places, when there is none.
        linear, shift = self._warp_matrix[:, :2], self._warp_matrix[:, 2]
        start = points if self._no_warp(self._warp_matrix) else self._warp_points_from_pixels(
            np.linalg.solve(linear, (pixels - shift).T).T
        )
        self._set_target_positions(start)
        self._show_warp_preview()

    def _warp_target_moved(self, _index: int) -> None:
        if self._syncing_warp_targets:
            return
        self._warp_current_points = self._target_positions()
        if self._warp_reference_points is None:
            return
        try:
            matrix = _affine_matrix_from_point_pairs(
                self._warp_points_to_pixels(self._warp_current_points),
                self._warp_points_to_pixels(self._warp_reference_points),
            )
        except (ValueError, np.linalg.LinAlgError):
            return  # on one line for the moment: as it was
        self._show_warp(matrix, (self._warp_reference_points, self._warp_current_points))

    def _warp_points_from_pixels(self, pixels) -> np.ndarray:
        """Places on w1's axes of (x, y) pixels."""
        return np.asarray(
            [
                [self._w1.pixel_to_coord_float(axis, value) for axis, value in zip("xy", pixel)]
                for pixel in np.asarray(pixels, dtype=np.float64)
            ],
            dtype=np.float64,
        )

    def _warp_points_to_pixels(self, points: np.ndarray) -> np.ndarray:
        """Cursor positions as pixels: both sets are on w1's axes."""
        return np.asarray(
            [
                [
                    self._w1.coord_to_pixel_float_extrapolated(
                        "x", float(x)
                    ),
                    self._w1.coord_to_pixel_float_extrapolated(
                        "y", float(y)
                    ),
                ]
                for x, y in np.asarray(points, dtype=np.float64)
            ],
            dtype=np.float64,
        )

    def _w2_onto_w1(self) -> np.ndarray:
        """Where a pixel (x, y) of w2 goes on w1: the drift, then the warp."""
        matrix = np.array(self._warp_matrix, dtype=np.float64)
        matrix[:, 2] += matrix[:, :2] @ self._drift_yx[::-1]
        return matrix

    def _resample_w2(self) -> None:
        # Drift and warp in one step: what the drift moved over the border
        # came back from the warp as a repeated edge.
        if self._no_warp(self._warp_matrix):
            transformed = self._translated_w2_image()
        else:
            transformed = _warp_image_with_affine(self._w2_original.data[0], self._w2_onto_w1())
        self._w2_shifted = transformed[np.newaxis, :, :]

    def warp_state(self) -> dict:
        """The warp that was applied, for the record of the result."""
        matrix, reference, current = self._applied_warp
        return {
            # Whether w2 is warped: it stays so when the warp window is closed.
            "enabled": not self._no_warp(matrix),
            "reference_points": None if reference is None else reference.tolist(),
            "current_points": None if current is None else current.tolist(),
            "affine_matrix_xy": matrix.tolist(),  # after the drift
        }

    @property
    def stack(self) -> ImageStack:
        return self._result

    def watch_sources(self, **changed: Callable[[], bool]) -> None:
        """``w1`` and ``w2``: tell whether the dataset was changed since it
        was copied into this window."""
        self._source_watches = changed

    def check_sources(self) -> str:
        """Say in the window which of w1 and w2 was changed since ("w1", "w1
        and w2"; "" for none): the image shown is still that of before."""
        names = " and ".join(name for name, changed in self._source_watches.items() if changed())
        if names:
            self.lbl_changed.setText(
                f"The dataset{'s' if ' ' in names else ''} of {names} changed after this window was opened. "
                "It goes on with the values of before; open it again for the new ones."
            )
        self.lbl_changed.setVisible(bool(names))
        return names

    def set_item_id(self, item_id: str) -> None:
        self.item_id = str(item_id)

    @property
    def drift_yx(self) -> tuple[float, float]:
        return float(self._drift_yx[0]), float(self._drift_yx[1])

    @property
    def factor(self) -> float:
        return float(self.spin_factor.value()) if self._zero_factor is None else self._zero_factor

    # ------------------------------------------------ a region of no XMC(L)D
    @property
    def zero_region(self) -> tuple[int, int, int, int] | None:
        """(x, y, width, height) in pixels, where the factor makes the result
        zero; None when the factor is typed."""
        if not self.chk_zero.isChecked() or self._zero_roi is None:
            return None
        place, size = self._zero_roi.pos(), self._zero_roi.size()
        x, y, width, height = self._w1.physical_roi_to_pixel((place.x(), place.y(), size.x(), size.y()))
        rows, columns = self._w1.shape2d
        x0, y0 = max(x, 0), max(y, 0)
        return x0, y0, min(x + width, columns) - x0, min(y + height, rows) - y0

    def zero_record(self) -> dict:
        """For the history: the region that the factor was found in."""
        region = self.zero_region
        if region is None or self._zero_problem:
            return {}
        return {"zero_region_pixel": list(region), **({"zero_left_out": self._zero_left_out} if self._zero_left_out else {})}

    def _zero_toggled(self, on: bool) -> None:
        if on and self._zero_roi is None:
            place, size = self._zero_start()
            pen = pg.mkPen(tokens().accent, width=2)
            self._zero_roi = pg.ROI(place, size, rotatable=False, pen=pen, hoverPen=pen, handlePen=pen)
            for corner, opposite in (((0, 0), (1, 1)), ((1, 1), (0, 0)), ((0, 1), (1, 0)), ((1, 0), (0, 1))):
                self._zero_roi.addScaleHandle(corner, opposite)
            self._zero_size = size
            self._zero_roi.sigRegionChanged.connect(self._zero_dragged)
            self.viewer.plot.addItem(self._zero_roi, ignoreBounds=True)
            # Beside the ordinary ROI, and above it: that one caught the mouse.
            self._zero_roi.setParentItem(self.viewer.roi.parentItem())
            self._zero_roi.setZValue(30)
        self.spin_factor.setEnabled(not on)
        self.recalculate()  # (off again, the factor found stays, to go on from)

    def _zero_bounds(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1 of the image."""
        (x0, x1), (y0, y1) = (sorted((float(edges[0]), float(edges[-1]))) for edges in map(self._w1.axis_edges, "xy"))
        return x0, x1, y0, y1

    def _zero_start(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """(corner, size) of a new rectangle: in the middle of what is seen of
        the image, a fifth of it."""
        x0, x1, y0, y1 = self._zero_bounds()
        rows, columns = self._w1.shape2d
        place, size = [], []
        for low, high, seen, pixel in zip(
            (x0, y0), (x1, y1), self.viewer.plot.vb.viewRange(), ((x1 - x0) / columns, (y1 - y0) / rows)
        ):
            first, last = max(low, min(seen)), min(high, max(seen))
            first, last = (first, last) if last - first > pixel else (low, high)
            length = max(0.2 * (last - first), pixel)
            size.append(length)
            place.append(min(max(first + (last - first - length) / 2, low), high - length))
        return tuple(place), tuple(size)

    def _zero_dragged(self, *_args) -> None:
        """It stays on the image: moved, it is pushed back; a corner drawn
        over the border is cut there."""
        roi = self._zero_roi
        x0, x1, y0, y1 = self._zero_bounds()
        place, size = list(roi.pos()), list(roi.size())
        moved = np.allclose(size, self._zero_size, rtol=1e-9)
        for axis, (low, high) in enumerate(((x0, x1), (y0, y1))):
            if moved:
                place[axis] = min(max(place[axis], low), high - size[axis])
            else:
                first, last = max(place[axis], low), min(place[axis] + size[axis], high)
                place[axis], size[axis] = first, max(last - first, 0.0)
        if not np.allclose((*roi.pos(), *roi.size()), (*place, *size), rtol=1e-12, atol=0.0):
            with signals_blocked(roi):
                roi.setPos(place, finish=False)
                roi.setSize(size, finish=False)
        self._zero_size = tuple(size)
        if not self._zero_timer.isActive():
            self._zero_timer.start()

    def _place_zero_roi(self) -> None:
        if self._zero_roi is not None:
            # (Not over a result that was turned by itself: it is a place of w1.)
            as_w1 = self._result is None or self._lies_as_w1(self._result)
            self._zero_roi.setVisible(self.chk_zero.isChecked() and not self._aligning and as_w1)

    def _lies_as_w1(self, result: ImageStack) -> bool:
        """Whether the pixels of a result are those of w1: it was neither
        cropped nor turned by itself."""
        return all(
            np.array_equal(getattr(result, axis), getattr(self._w1, axis)) for axis in ("x_coords", "y_coords")
        ) and not any(record.get("operation") == "rotate_axes" for record in history_in(result.data_array.attrs))

    def _outside_w2(self) -> np.ndarray | None:
        """The pixels that no pixel of w2 lies on, once it was moved or warped:
        they repeat its border, and count in no mean. None: there are none."""
        shape = self._w1.shape2d
        if not any(self._drift_yx) and self._no_warp(self._warp_matrix):
            return None
        rows, columns = np.indices(shape, dtype=np.float64)
        matrix = self._w2_onto_w1()
        back = np.linalg.inv(matrix[:, :2])
        x, y = back @ np.stack([(columns - matrix[0, 2]).ravel(), (rows - matrix[1, 2]).ravel()])
        near = 1e-6
        outside = (x < -near) | (x > shape[1] - 1 + near) | (y < -near) | (y > shape[0] - 1 + near)
        return outside.reshape(shape) if outside.any() else None

    def _find_zero_factor(self, shifted: ImageStack) -> None:
        """The factor for the region as it is now, with w2 as it lies now."""
        region = self.zero_region
        self._zero_problem, self._zero_left_out = "", 0
        if region is not None:
            outside = self._outside_w2()
            try:
                self._zero_factor, self._zero_error = factors_and_errors(self._w1, shifted, region, left_out=outside)[0]
            except ValueError as error:  # the last one stays, and the window says so
                self._zero_problem = str(error)
            else:
                x, y, width, height = region
                self._zero_left_out = 0 if outside is None else int(outside[y:y + height, x:x + width].sum())
                self._show_factor(self._zero_factor)
        found = region is not None and not self._zero_problem
        self.spin_factor.setToolTip(self._zero_problem or (f"{self._zero_text()}\nFrom the blue rectangle" if found else ""))
        doubt = bool(self._zero_problem or self.zero_doubt())
        if doubt != self._zero_doubt_shown:  # its text in orange; the look of the bar stays
            self._zero_doubt_shown = doubt
            self.chk_zero.set_state("plain")
            if doubt:
                orange = f" QToolButton, QToolButton:checked {{ color: {tokens().warning}; }}"
                self.chk_zero.setStyleSheet(self.chk_zero.styleSheet() + orange)

    def zero_errors(self) -> dict[str, float]:
        """For the history: the standard error of the factor found in the
        region, and that of the XMC(L)D's zero which follows from it, half
        the factor's relative one."""
        if self.zero_region is None or self._zero_problem or not self._zero_factor:
            return {}
        return {
            "factor_error": self._zero_error,
            "zero_error": 0.5 * self._zero_error / abs(self._zero_factor),
        }

    def _zero_text(self) -> str:
        errors = self.zero_errors()
        if not errors:
            return f"{self._zero_factor:.8g}"
        return f"factor {self._zero_factor:.6g} ± {errors['factor_error']:.2g}, XMC(L)D ± {100 * errors['zero_error']:.2g} %"

    def zero_doubt(self) -> str:
        """What is said when the zero is not well known, "" else."""
        error = self.zero_errors().get("zero_error", 0.0)
        return f"zero known to ± {100 * error:.2g} % only, make the blue rectangle larger" if error > ZERO_KNOWN_TO else ""

    def _show_factor(self, factor: float) -> None:
        """In the field, which holds as many digits as it needs."""
        size = abs(factor)
        with signals_blocked(self.spin_factor):
            most = max(1e6, 10 * size)
            self.spin_factor.setRange(-most, most)
            self.spin_factor.setDecimals(6 if size >= 0.01 or not size else min(20, 6 - int(np.floor(np.log10(size)))))
            self.spin_factor.setValue(factor)

    def _factor_typed(self, *_args) -> None:
        self._zero_factor = None
        self.recalculate()

    # ---------------------------------------------------------------- Align
    @property
    def aligning(self) -> bool:
        return self._aligning

    def _align_toggled(self, enabled: bool) -> None:
        """Align mode: w1 in the left pane, w2 as the XMCD takes it (shifted
        and warped) in the right one, a crosshair each, zoom linked."""
        enabled = bool(enabled)
        if enabled == self._aligning:
            return
        if enabled and self.btn_warp_image.isChecked():
            self.btn_warp_image.setChecked(False)  # one tool at a time
        self._aligning = enabled
        self.btn_warp_image.setEnabled(not enabled)
        self.chk_show_sum.setEnabled(not enabled)
        if enabled:
            self._levels_before_align = self.viewer.hist.getLevels()
            self.sum_viewer.setVisible(True)
            self.sum_viewer.set_aspect_locked(self.chk_aspect_1_to_1.isChecked())
            self._show_align_panes(reset_levels=True)
            self.sum_viewer.plot.setXLink(self.viewer.plot)
            self.sum_viewer.plot.setYLink(self.viewer.plot)
            for viewer in (self.viewer, self.sum_viewer):
                viewer.show_crosshair(True, reset_position=True)
            self.align_bar.show()
            self._update_align_shift()
        else:
            for viewer in (self.viewer, self.sum_viewer):
                viewer.show_crosshair(False, reset_position=False)
                viewer.plot.setTitle(None)
            self.sum_viewer.plot.setXLink(None)
            self.sum_viewer.plot.setYLink(None)
            self.align_bar.hide()
            if self.chk_lock_levels.isChecked() and self._levels_before_align is not None:
                # Locked, the result kept the levels of w1: all black.
                self.viewer.hist.setLevels(*self._levels_before_align)
            self._show_result()
            if self.chk_show_sum.isChecked():
                self._show_sum()
            else:
                self.sum_viewer.clear_image()
                self.sum_viewer.hide()
        self._schedule_tight_display_resize()

    def _axes_of_w1(self) -> dict:
        """The axes w1, w2 and their sum are shown on. (The result's, once it
        was turned by itself with Rotate axes, are not theirs: they came out
        squeezed, and Apply shift moved w2 by a wrong amount.)"""
        return {
            "x_coords": self._w1.x_coords,
            "y_coords": self._w1.y_coords,
            "axis_labels": {
                "x": self._w1.axis_label("x"),
                "y": self._w1.axis_label("y"),
            },
        }

    def _show_align_panes(self, *, reset_levels: bool = False) -> None:
        """w1 and w2 (shifted and warped as the XMCD takes it), both on
        w1's axes: pixel for pixel, as the XMCD pairs them."""
        self._place_zero_roi()
        axes = self._axes_of_w1()
        self.viewer.set_image(
            np.asarray(self._w1.data[0], dtype=np.float64),
            auto_levels=reset_levels, reset_view=False, **axes,
        )
        self.sum_viewer.set_image(
            np.asarray(self._w2_shifted[0], dtype=np.float64),
            auto_levels=reset_levels,
            reset_view=reset_levels or self.sum_viewer.current_image is None,
            **axes,
        )
        self.viewer.plot.setTitle(html_text(f"w1 · {self._w1_name}"))
        self.sum_viewer.plot.setTitle(html_text(f"w2 · {self._w2_name}"))

    def _align_clicked(self, viewer, x: float, y: float) -> None:
        """A click on a feature puts that pane's crosshair on it."""
        if self._aligning:
            viewer.set_crosshair_position(x, y)

    def _pixel_xy(self, point: tuple[float, float]) -> np.ndarray:
        """A point (axis units) as fractional (column, row) of w1's pixels."""
        x, y = point
        return np.asarray(
            [
                self._w1.coord_to_pixel_float_extrapolated("x", float(x)),
                self._w1.coord_to_pixel_float_extrapolated("y", float(y)),
            ],
            dtype=np.float64,
        )

    def align_shift_xy(self) -> np.ndarray:
        """How far (columns, rows) w2's crosshair point must move to meet
        w1's: what Apply shift moves w2 by, as shown."""
        return self._pixel_xy(self.viewer.get_crosshair_position()) - self._pixel_xy(
            self.sum_viewer.get_crosshair_position()
        )

    def _update_align_shift(self, *_args) -> None:
        if not self._aligning:
            return
        dx, dy = self.align_shift_xy()
        self.lbl_align_shift.setText(f"w2 moves Δx {dx:+.2f} px, Δy {dy:+.2f} px")

    def apply_align(self) -> None:
        """Move w2 so that the point under its crosshair goes to w1's. The
        shift adds to the translation w2 already has (arrow keys); with a
        warp, the translation that moves the warped image by that much."""
        if not self._aligning:
            return
        moved_xy = self.align_shift_xy()
        linear_xy = np.asarray(self._warp_matrix, dtype=np.float64)[:, :2]
        step_xy = np.linalg.solve(linear_xy, moved_xy)
        self._drift_yx[0] += float(step_xy[1])
        self._drift_yx[1] += float(step_xy[0])
        self._resample_w2()
        self.btn_align.setChecked(False)
        self.recalculate()

    def drift(self, direction_y: int, direction_x: int) -> None:
        step = float(self.spin_drift.value())
        # As seen: the warp comes after the shift (as in apply_align).
        linear_xy = np.asarray(self._warp_matrix, dtype=np.float64)[:, :2]
        moved = (int(direction_x) * step, int(direction_y) * step)
        step_x, step_y = moved if self._no_warp(self._warp_matrix) else np.linalg.solve(linear_xy, moved)
        self._drift_yx[0] += float(step_y)
        self._drift_yx[1] += float(step_x)
        self._resample_w2()
        self.recalculate()

    def _shifted_w2(self) -> ImageStack:
        """w2 as it lies now, moved and warped."""
        shifted = self._w2_original.copy(deep=True)
        shifted.data_array.data = np.asarray(
            self._w2_shifted,
            dtype=np.float64,
        )
        shifted.data = np.asarray(shifted.data_array.data)
        return shifted

    def recalculate(self, *_args) -> None:
        shifted = self._shifted_w2()
        self._find_zero_factor(shifted)
        self._sum_image = np.asarray(
            self._w1.data,
            dtype=np.float64,
        ) + self.factor * np.asarray(self._w2_shifted, dtype=np.float64)
        self._result = self._calculated_xmcd(shifted)
        self._result_outside = self._outside_w2()
        self._show_result(reset_view=self.viewer.current_image is None)
        self._show_sum(reset_view=self.sum_viewer.current_image is None)
        self._show_warp_preview()
        self.update_stats()
        self.result_recalculated.emit(
            self.item_id,
            self._result.copy(deep=True),
        )

    def _calculated_xmcd(self, shifted: ImageStack) -> ImageStack:
        """The XMC(L)D, without the dark pixels when they are left out. Where
        that is not possible nothing is, and the window says why."""
        percent, self._leave_out_problem = self.leave_out.percent(), ""
        counts = self._dark_pixels.of(shifted)
        if percent:
            try:
                return calculate_xmcd_stack(
                    self._w1, shifted, factor=self.factor, leave_out=percent, left_out=counts, name="iXMCD"
                )
            except ValueError as error:
                self._leave_out_problem = str(error)
        return calculate_xmcd_stack(self._w1, shifted, factor=self.factor, name="iXMCD")

    def _left_out_percent(self) -> float:
        """What was left out below, 0 for nothing: off, or not possible."""
        return 0.0 if self._leave_out_problem else self.leave_out.percent()

    def leave_out_record(self) -> dict:
        """For the history: Leave out dark pixels, {} when nothing was."""
        return self._dark_pixels.dark_record(self._left_out_percent())

    def leave_out_note(self) -> str:
        """For the status line, "" when nothing was."""
        return self._dark_pixels.dark_note(self._left_out_percent())

    def _show_result(self, *, reset_view: bool = False) -> None:
        self._place_zero_roi()
        if self._aligning:
            self._show_align_panes()
            return
        self.viewer.set_image(
            self._result.data[0],
            x_coords=self._result.x_coords,
            y_coords=self._result.y_coords,
            axis_labels={
                "x": self._result.axis_label("x"),
                "y": self._result.axis_label("y"),
            },
            auto_levels=False,
            reset_view=reset_view,
        )
        if not self.chk_lock_levels.isChecked():
            self._set_histogram_mean_sigma()
        if self.chk_tight_display.isChecked():
            self.viewer.fit_tight()

    def _show_sum(self, *, reset_view: bool = False) -> None:
        if not self.chk_show_sum.isChecked() or self._aligning:
            return
        self.sum_viewer.set_image(
            self._sum_image[0],
            auto_levels=True,
            reset_view=reset_view,
            **self._axes_of_w1(),
        )
        if self.chk_tight_display.isChecked():
            self.sum_viewer.fit_tight()

    def _show_sum_toggled(self, visible: bool) -> None:
        self.sum_viewer.setVisible(bool(visible))
        if visible:
            self._show_sum(reset_view=self.sum_viewer.current_image is None)
            self.sum_viewer.set_aspect_locked(
                self.chk_aspect_1_to_1.isChecked()
            )
            if self.chk_tight_display.isChecked():
                self.sum_viewer.fit_tight()
        else:
            self.sum_viewer.clear_image()
        self._schedule_tight_display_resize()

    def set_stack(
        self,
        stack: ImageStack,
        title: str | None = None,
    ) -> None:
        self._result = stack.copy(deep=True)
        self._result.name = "iXMCD"
        self._show_result()
        self.update_stats()

    def show_roi(self, visible: bool) -> None:
        if visible and not self.viewer.has_roi():
            x_edges = self._result.axis_edges("x")
            y_edges = self._result.axis_edges("y")
            x0, x1 = float(x_edges[0]), float(x_edges[-1])
            y0, y1 = float(y_edges[0]), float(y_edges[-1])
            self.viewer.set_roi(
                x0 + 0.25 * (x1 - x0),
                y0 + 0.25 * (y1 - y0),
                0.5 * (x1 - x0),
                0.5 * (y1 - y0),
            )
        self.viewer.show_roi(visible)
        self.update_stats()

    def _on_roi_changed(self, *_args) -> None:
        self.update_stats()
        self.roi_changed.emit(self.item_id)

    def _show_stats_toggled(self, visible: bool) -> None:
        self.lbl_stats.setVisible(bool(visible))
        if visible or self._zero_problem or self._leave_out_problem:
            self.update_stats()

    def _statistics_scope(self) -> dict:
        if not self.viewer.has_area_selection():
            return {"scope": "full image", "roi_bounds": None}
        geometry = self.viewer.selection_geometry()
        rectangle = geometry["type"] == "rectangle"
        return {
            "scope": "ROI",
            "roi_bounds": tuple(geometry["bounds"]) if rectangle else None,
            "roi": geometry,
        }

    def _counted(self, image, stack: ImageStack) -> np.ndarray:
        """The pixels of ``image``, on the axes of ``stack``, that the
        statistics count: those in the area on the result, whatever its
        shape, else all. Of w1 and w2 none once the result was turned by
        itself (Rotate axes…): the area is another place on them."""
        values = np.asarray(image, dtype=np.float64)
        if not self.viewer.has_area_selection():
            return values
        frame = image_frame(self._result)
        if stack is not self._result and (frame is None or not frame.untouched):
            return values[:0]
        return values[
            area_mask(self.viewer.selection_geometry(), stack.x_coords, stack.y_coords)
        ]

    def _counted_of(self, result: ImageStack, outside: np.ndarray | None) -> np.ndarray:
        """The same of a result, without the pixels ``outside``, which no pixel
        of w2 lay on when it was calculated. They go along where the axes of
        the result were exchanged since, the one step that moves its pixels."""
        values = np.asarray(result.data[0], dtype=np.float64)
        if outside is not None:
            left_out = ImageStack(outside[np.newaxis].astype(np.float64))
            for record in history_in(result.data_array.attrs):
                if record.get("operation") == "rotate_axes":
                    left_out = rotate_axes(left_out, str(record["permutation"]))
            values = np.where(left_out.data[0] > 0, np.nan, values)
        return self._counted(values, result)

    @staticmethod
    def _summary(values: np.ndarray) -> dict[str, float | int]:
        finite = np.asarray(values, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return {
                "count": 0,
                "mean": np.nan,
                "std": np.nan,
                "rms": np.nan,
            }
        return {
            "count": int(finite.size),
            "mean": float(np.mean(finite)),
            # Of a sample, as ROI stats gives it for the same pixels.
            "std": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
            "rms": float(np.sqrt(np.mean(np.square(finite)))),
        }

    @staticmethod
    def _format_summary(name: str, summary: dict) -> str:
        if not summary["count"]:
            return f"{name}: no finite pixels"
        return (
            f"{name}: avg {summary['mean']:.6g}, "
            f"std {summary['std']:.6g}, rms {summary['rms']:.6g} "
            f"(n={summary['count']})"
        )

    def statistics(self) -> dict:
        # The means of w1 and w2 are divided by each other: of the same pixels,
        # those that count for the factor of Zero in ROI too.
        first, second = (np.asarray(image[0], dtype=np.float64) for image in (self._w1.data, self._w2_shifted))
        both, outside = np.isfinite(first) & np.isfinite(second), self._outside_w2()
        if outside is not None:
            both &= ~outside
        w1 = self._counted(np.where(both, first, np.nan), self._w1)
        w2 = self.factor * self._counted(np.where(both, second, np.nan), self._w1)
        xmcd = self._counted_of(self._result, self._result_outside)
        w1_summary = self._summary(w1)
        w2_summary = self._summary(w2)
        xmcd_summary = self._summary(xmcd)
        one, other = w1_summary["mean"], w2_summary["mean"]  # NaN without a pixel
        return {
            **self._statistics_scope(),
            "factor": self.factor,
            "w1": w1_summary,
            "w2_scaled": w2_summary,
            "mean_ratio_w1_to_w2_scaled": one / other if other else np.nan,
            "xmcd": xmcd_summary,
            "xmcd_of_the_means": (one - other) / (one + other) if one + other else np.nan,
            "beyond_one": beyond_one(xmcd) if self.factor > 0 else 0,
        }

    def update_stats(self) -> None:
        shown = self.btn_show_stats.isChecked()
        self.lbl_stats.setVisible(shown or bool(self._zero_problem or self._leave_out_problem))
        if self._zero_problem:
            self.lbl_stats.setText(f"Zero in ROI: {self._zero_problem} The factor stays {self.factor:.6g}.")
            return
        if self._leave_out_problem and not shown:
            self.lbl_stats.setText(self._leave_out_problem)
            return
        stats = self.statistics()
        ratio = stats["mean_ratio_w1_to_w2_scaled"]
        ratio_text = f"{ratio:.6g}" if np.isfinite(ratio) else "undefined"
        lines = []
        if self.zero_errors():
            doubt = self.zero_doubt()
            lines.append(f"Zero in ROI: {self._zero_text()}{f' ({doubt})' if doubt else ''}")
        if self._leave_out_problem:
            lines.append(self._leave_out_problem)
        elif self.leave_out.percent():
            count = self._dark_pixels.pixels
            lines.append(
                f"Left out: {pixels_and_share(count, self._result.data.size) if count else 'no pixel'} "
                f"with w1 + f x W2 below {self.leave_out.percent():g} % of its median"
            )
        if stats["beyond_one"]:
            lines.append(beyond_one_text(stats["beyond_one"], stats["xmcd"]["count"]))
        of_means = stats["xmcd_of_the_means"]
        self.lbl_stats.setText(
            "\n".join(
                (
                    f"Scope: {stats['scope']}",
                    self._format_summary("W1", stats["w1"]),
                    self._format_summary(
                        f"f x W2 (f={stats['factor']:.6g})",
                        stats["w2_scaled"],
                    ),
                    f"Ratio avg(W1) / avg(f x W2): {ratio_text}",
                    self._format_summary("XMCD", stats["xmcd"]),
                    "(avg W1 - avg f x W2) / (avg W1 + avg f x W2): "
                    + (f"{of_means:.6g}" if np.isfinite(of_means) else "undefined"),
                    *lines,
                )
            )
        )

    def start_line_roi(self, width_px: int) -> None:
        self.viewer.set_line_profile_width(width_px)
        self.viewer.start_line_profile_drawing()

    def set_line_width(self, width_px: int) -> None:
        self.viewer.set_line_profile_width(width_px)

    def _histogram_levels_manually_set(
        self,
        _low: float,
        _high: float,
    ) -> None:
        pass

    def apply_roi_view(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        """Show the area of a saved view (Apply saved view, S), as an image
        window does: 1:1 and Tight off, the contrast kept. The sum, when
        shown, follows."""
        x0, x1 = (float(value) for value in x_range)
        y0, y1 = (float(value) for value in y_range)
        previous_levels = self.viewer.hist.getLevels()
        if self.chk_tight_display.isChecked():
            self.chk_tight_display.setChecked(False)
        if self.chk_aspect_1_to_1.isChecked():
            self.chk_aspect_1_to_1.setChecked(False)
        viewers = [self.viewer]
        if self.chk_show_sum.isChecked():
            viewers.append(self.sum_viewer)
        for viewer in viewers:
            viewer.plot.vb.setRange(
                xRange=(x0, x1),
                yRange=(y0, y1),
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        if previous_levels is not None:
            low, high = previous_levels
            self.viewer.hist.setLevels(float(low), float(high))

    def _set_viewer_aspect_locked(self, locked: bool) -> None:
        self.viewer.set_aspect_locked(bool(locked))
        self.sum_viewer.set_aspect_locked(bool(locked))
        if not locked and self.chk_tight_display.isChecked():
            self.chk_tight_display.setChecked(False)

    def _set_tight_display(self, enabled: bool) -> None:
        if not enabled:
            self._tight_resize_timer.stop()
            return
        if not self.chk_aspect_1_to_1.isChecked():
            self.chk_aspect_1_to_1.setChecked(True)
        self.viewer.fit_tight()  # a zoomed view keeps its area
        if self.sum_viewer.current_image is not None:
            self.sum_viewer.fit_tight()
        self._schedule_tight_display_resize("width")

    def _schedule_tight_display_resize(
        self,
        axis: str | bool | None = None,
    ) -> None:
        if not self.chk_tight_display.isChecked():
            return
        if axis in {"width", "height"}:
            self._tight_resize_axis = str(axis)
        self._tight_resize_timer.start()

    def _apply_tight_display_resize(self) -> None:
        self._leave_out_moved = False
        self._fit_window_to_image()
        if self._leave_out_moved:
            # The image gave a line of its height away, or got one: fitted
            # again at once.
            self.centralWidget().layout().activate()
            self.viewer.plot.layout.activate()
            self._fit_window_to_image()

    def _fit_window_to_image(self) -> None:
        if (
            self._tight_resize_running
            or not self.chk_tight_display.isChecked()
            or not self.chk_aspect_1_to_1.isChecked()
            or self.viewer.current_image is None
        ):
            return
        image_rect = self.viewer.tight_area()  # the area zoomed to, or all
        image_width = abs(float(image_rect.width()))
        image_height = abs(float(image_rect.height()))
        plot_rect = self.viewer.plot.vb.sceneBoundingRect()
        plot_width = float(plot_rect.width())
        plot_height = float(plot_rect.height())
        if min(image_width, image_height, plot_width, plot_height) <= 0.0:
            return
        desired_ratio = image_width / image_height
        current_ratio = plot_width / plot_height
        if abs(current_ratio / desired_ratio - 1.0) <= 0.035:
            return

        width = self.width()
        height = self.height()
        viewer_count = 2 if not self.sum_viewer.isHidden() else 1
        width_candidate = round(
            width
            + viewer_count
            * (plot_height * desired_ratio - plot_width)
        )
        height_candidate = round(
            height + plot_width / desired_ratio - plot_height
        )
        screen = self.screen() or QApplication.primaryScreen()
        maximum_width = 1_000_000
        maximum_height = 1_000_000
        if screen is not None:
            available = screen.availableGeometry().adjusted(
                12, 12, -12, -12
            )
            maximum_width = available.width()
            maximum_height = available.height()
        minimum_width = self.minimumSizeHint().width()
        minimum_height = self.minimumSizeHint().height()
        width_candidate = min(
            maximum_width,
            max(minimum_width, width_candidate),
        )
        height_candidate = min(
            maximum_height,
            max(minimum_height, height_candidate),
        )

        if self._tight_resize_axis == "height":
            target_width, target_height = width, height_candidate
        elif self._tight_resize_axis == "width":
            target_width, target_height = width_candidate, height
        else:
            width_error = abs(width_candidate - width)
            height_error = abs(height_candidate - height)
            if width_error <= height_error:
                target_width, target_height = width_candidate, height
            else:
                target_width, target_height = width, height_candidate
        if abs(target_width - width) < 2 and abs(target_height - height) < 2:
            return
        self._tight_resize_running = True
        try:
            self.resize(target_width, target_height)
        finally:
            self._tight_resize_running = False

    def _set_histogram_mean_sigma(self) -> None:
        values = np.asarray(self._result.data[0], dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return
        low, high = contrast_levels(finite, mean_sigma=True)
        self.viewer.hist.setLevels(low, high)

    def _arrow_direction(self, key: int) -> tuple[int, int] | None:
        """(rows, columns) an arrow key moves w2 by: as seen, so against the
        rows where y falls along them. None for other keys, and while a
        field is edited, whose keys they are."""
        step = {
            Qt.Key.Key_Up: (-1, 0),
            Qt.Key.Key_Down: (1, 0),
            Qt.Key.Key_Left: (0, -1),
            Qt.Key.Key_Right: (0, 1),
        }.get(key)
        if step is None or self._field_edited():
            return None
        y, x = self._w1.y_coords, self._w1.x_coords
        return (-step[0] if y[0] > y[-1] else step[0]), (-step[1] if x[0] > x[-1] else step[1])

    def _field_edited(self) -> bool:
        """Whether a text or number field of this window has the keys."""
        return isinstance(self.focusWidget(), (QLineEdit, QAbstractSpinBox))

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._field_edited():
                # Once the field has taken its value, the keys are the image's
                # again: a drift step, Return, and the arrows move w2.
                defer_call(self, self.viewer.setFocus)
            direction = self._arrow_direction(event.key())
            if direction is not None:
                self.drift(*direction)
                event.accept()
                return True
        elif (
            event.type() in (QEvent.Type.MouseButtonRelease, QEvent.Type.Wheel)
            and isinstance(watched, QAbstractSpinBox)
        ):
            # Its little arrows, or the wheel, not its text: Drift px set so,
            # the arrow keys move w2.
            defer_call(self, self.viewer.setFocus)
        return super().eventFilter(watched, event)

    def event(self, event) -> bool:
        if (
            event.type() == QEvent.Type.WindowActivate
            and self.item_id
        ):
            self.activated.emit(self.item_id)
        return super().event(event)

    def _place_leave_out(self) -> bool:
        """Leave out dark pixels behind the buttons where the row has room for
        its words, below it in a narrow window, which can be made as narrow as
        without it. Whether it moved: the image has another height then."""
        if self.leave_out.isHidden():  # an image calculation has none
            return False
        controls = self._view_controls
        there = controls.indexOf(self.leave_out) >= 0
        needed = controls.sizeHint().width() + (0 if there else self.leave_out.sizeHint().width() + controls.spacing())
        fits = needed <= self.width() - 12
        if fits == there:
            return False
        (controls if there else self._second_line).removeWidget(self.leave_out)
        if fits:
            controls.insertWidget(controls.indexOf(self.chk_tight_display) + 1, self.leave_out)
        else:
            self._second_line.addWidget(self.leave_out, alignment=Qt.AlignmentFlag.AlignLeft)
        return True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not hasattr(self, "chk_tight_display"):  # not built yet
            return
        self._leave_out_moved = self._place_leave_out() or self._leave_out_moved
        if self._tight_resize_running or not self.chk_tight_display.isChecked():
            return
        width_change = abs(event.size().width() - event.oldSize().width())
        height_change = abs(event.size().height() - event.oldSize().height())
        companion = "height" if width_change >= height_change else "width"
        self._schedule_tight_display_resize(companion)

    def keyPressEvent(self, event) -> None:
        direction = self._arrow_direction(event.key())
        if direction is not None:
            self.drift(*direction)
            event.accept()
            return
        super().keyPressEvent(event)

    def restore(self) -> None:
        """Factor 1, no drift, and w2 not warped, whatever was applied. An open
        warp window goes on with its reference: its cursors return to that."""
        self._drift_yx = [0.0, 0.0]
        self._applied_warp = (np.eye(2, 3), None, None)
        self._warp_matrix = np.eye(2, 3)
        if self._warp_window is None:
            self._warp_reference_points = self._warp_current_points = None
        elif self._warp_reference_points is not None:
            self._set_target_positions(self._warp_reference_points)
        self._resample_w2()
        self._warp_changed()
        with signals_blocked(self.spin_factor, self.spin_drift, self.chk_zero):
            self.chk_zero.setChecked(False)
            self._show_factor(1.0)
            self._zero_factor = None
            self.spin_factor.setEnabled(True)
            self.spin_drift.setValue(1.0)
        with signals_blocked(self.leave_out):
            self.leave_out.set_percent(0.0)
        self.recalculate()

    def result_stack(self) -> ImageStack:
        if self._zero_timer.isActive():  # just dragged
            self._zero_timer.stop()
            self.recalculate()
        return self._result.copy(deep=True)

    def closeEvent(self, event) -> None:
        self._close_warp_window()
        self.viewer.cleanup_for_close()
        self.sum_viewer.cleanup_for_close()
        self.closed.emit()
        super().closeEvent(event)


class InteractiveImageCalculationWindow(InteractiveXMCDWindow):
    """Interactive two-image calculator with keyboard drift of w2."""

    def __init__(
        self,
        w1: ImageStack,
        w2: ImageStack,
        *,
        w1_name: str,
        w2_name: str,
        parent=None,
    ) -> None:
        # The formulas calculated last, in vain when there is an error.
        self._expression_text = "w1-w2"
        self._second_expression_text = "w1+w2"
        self._last_formula_error = ""
        self._last_second_formula_error = ""
        self._second_result: ImageStack | None = None
        self._calculated_expression = ""  # what the image shows
        super().__init__(
            w1,
            w2,
            w1_name=w1_name,
            w2_name=w2_name,
            parent=parent,
        )
        self.setWindowTitle(
            f"Interactive image calculation: {w1_name}, {w2_name}"
        )
        self.btn_save.setText("Save calculation")
        self.chk_show_sum.setChecked(False)
        self.chk_show_sum.hide()
        self.chk_zero.hide()
        self.leave_out.hide()
        self.btn_warp_image.hide()
        self.sum_viewer.hide()

        expression_row = QHBoxLayout()
        expression_row.addWidget(QLabel("Formula"))
        self.edit_expression = QLineEdit(self._expression_text)
        self.edit_expression.setPlaceholderText("Example: w1-2*log(w2)")
        self.edit_expression.setToolTip(
            "Use w1 and w2 with arithmetic and functions such as ln, log "
            "(base 10), sqrt, exp, abs, minimum, maximum, and "
            "where, as where(w2 > 0.1, w1/w2, nan). A power is ^ or **."
        )
        expression_row.addWidget(self.edit_expression, stretch=1)
        second_expression_row = QHBoxLayout()
        self.chk_second_operation = QCheckBox("Second operation")
        self.edit_second_expression = QLineEdit(self._second_expression_text)
        self.edit_second_expression.setPlaceholderText("Example: w1+w2")
        self.edit_second_expression.setToolTip(
            "Use w1 and shifted w2 with the same arithmetic functions as "
            "the primary formula."
        )
        second_expression_row.addWidget(self.chk_second_operation)
        second_expression_row.addWidget(self.edit_second_expression, stretch=1)
        self.edit_second_expression.hide()
        layout = self.centralWidget().layout()
        layout.insertLayout(1, expression_row)
        layout.insertLayout(2, second_expression_row)
        self.edit_expression.editingFinished.connect(
            self._expression_changed
        )
        self.edit_expression.returnPressed.connect(
            self._expression_changed
        )
        self.chk_second_operation.toggled.connect(
            self._second_operation_toggled
        )
        self.edit_second_expression.editingFinished.connect(
            self._second_expression_changed
        )
        self.edit_second_expression.returnPressed.connect(
            self._second_expression_changed
        )
        self.recalculate()

    @property
    def expression(self) -> str:
        if hasattr(self, "edit_expression"):
            return self.edit_expression.text().strip()
        return self._expression_text

    def _expression_changed(self) -> None:
        self.recalculate()

    def calculated(self) -> bool:
        """Whether the image is the result of the formula in the field, for
        Save. One that was typed only (a click on Save leaves the field with
        the keys on a Mac) is calculated first, and so is the second one;
        where that is not possible, the image is still that of before."""
        if self.expression != self._expression_text:
            self._expression_changed()
        elif self.second_expression != self._second_expression_text:
            self._second_expression_changed()
        return not self._last_formula_error

    @property
    def second_expression(self) -> str:
        if hasattr(self, "edit_second_expression"):
            return self.edit_second_expression.text().strip()
        return self._second_expression_text

    def _second_expression_changed(self) -> None:
        self._calculate_second()  # the first result may have been worked on
        self.update_stats()

    def _second_operation_toggled(self, visible: bool) -> None:
        enabled = bool(visible)
        self.edit_second_expression.setVisible(enabled)
        self.sum_viewer.setVisible(enabled or self._aligning)  # it shows w2 then
        self._second_expression_changed()

    def _second_operation_enabled(self) -> bool:
        return (
            hasattr(self, "chk_second_operation")
            and self.chk_second_operation.isChecked()
        )

    def _align_toggled(self, enabled: bool) -> None:
        was_aligning = self._aligning
        super()._align_toggled(enabled)
        if was_aligning and not self._aligning and self._second_operation_enabled():
            # The right pane showed w2 while aligning: the second result
            # again (it was left hidden, with Second operation ticked).
            self.sum_viewer.setVisible(True)
            self._show_second_result(reset_view=True)

    def _calculate(self, shifted: ImageStack, expression: str, name: str) -> ImageStack:
        """The result of a formula, ValueError when there is none to show: of
        complex values (w1 + 1j*w2) the histogram drew nothing, and the
        statistics were those of the real part."""
        result = calculate_image_expression_stack(self._w1, shifted, expression=expression, name=name)
        if np.iscomplexobj(result.data):
            raise ValueError(
                "The values are complex: take abs(…), real(…), imag(…) or phase(…) "
                "of them. (Calculate… saves complex values.)"
            )
        return result

    def recalculate(self, *_args) -> None:
        self._expression_text = self.expression
        try:
            self._result = self._calculate(self._shifted_w2(), self.expression, "iCalc")
            self._result_outside = self._outside_w2()
            self._last_formula_error = ""
            self._calculated_expression = self.expression
        except ValueError as exc:
            self._last_formula_error = str(exc)
        self._show_result(reset_view=self.viewer.current_image is None)
        self._calculate_second()
        self.update_stats()
        self.result_recalculated.emit(
            self.item_id,
            self._result.copy(deep=True),
        )

    def _calculate_second(self) -> None:
        self._second_expression_text, self._last_second_formula_error = self.second_expression, ""
        if not self._second_operation_enabled():
            return
        try:
            self._second_result = self._calculate(self._shifted_w2(), self.second_expression, "iCalc2")
        except ValueError as exc:
            self._last_second_formula_error = str(exc)
            return
        if not self._aligning:  # the right pane shows w2 then
            self._show_second_result(
                reset_view=self.sum_viewer.current_image is None
            )

    def _show_second_result(self, *, reset_view: bool = False) -> None:
        if self._second_result is None:
            return
        self.sum_viewer.set_image(
            self._second_result.data[0],
            x_coords=self._second_result.x_coords,
            y_coords=self._second_result.y_coords,
            axis_labels={
                "x": self._second_result.axis_label("x"),
                "y": self._second_result.axis_label("y"),
            },
            auto_levels=True,
            reset_view=reset_view,
        )

    def statistics(self) -> dict:
        """Each with the formula it was made by. The second formula, when it
        cannot be calculated, has none: the image shown is that of before."""
        result = self._counted_of(self._result, self._result_outside)
        second_result = None
        if self._second_operation_enabled() and not self._last_second_formula_error:
            second_result = self._summary(self._counted_of(self._second_result, self._outside_w2()))
        return {
            **self._statistics_scope(),
            "formula": self._calculated_expression,
            "drift_yx_px": self.drift_yx,
            "formula_error": self._last_formula_error,
            "result": self._summary(result),
            "second_formula": self._second_expression_text,
            "second_formula_error": self._last_second_formula_error,
            "second_result": second_result,
        }

    def _show_stats_toggled(self, visible: bool) -> None:
        super()._show_stats_toggled(visible)
        self.update_stats()

    def update_stats(self) -> None:
        """The statistics, with Stats on; what is wrong with a formula shows
        in their place in any case: the image is the one before."""
        stats = self.statistics()
        lines = [
            f"Scope: {stats['scope']}",
            f"Formula: {stats['formula']}",
            self._format_summary("Result", stats["result"]),
        ]
        if stats["formula_error"]:
            lines.append(f"Formula error: {stats['formula_error']}")
        if self._second_operation_enabled():
            lines.extend(
                (
                    f"Second formula: {stats['second_formula']}",
                    self._format_summary(
                        "Second result",
                        stats["second_result"],
                    )
                    if stats["second_result"] is not None
                    else "Second result: unavailable",
                )
            )
            if stats["second_formula_error"]:
                lines.append(
                    f"Second formula error: {stats['second_formula_error']}"
                )
        shown = self.btn_show_stats.isChecked()
        if not shown:
            lines = [line for line in lines if "ormula error: " in line]
        self.lbl_stats.setText("\n".join(lines))
        self.lbl_stats.setVisible(shown or bool(lines))

    def restore(self) -> None:
        self._drift_yx = [0.0, 0.0]
        self._w2_shifted = np.asarray(
            self._w2_original.data,
            dtype=np.float64,
        ).copy()
        with signals_blocked(self.spin_drift):
            self.spin_drift.setValue(1.0)
        if hasattr(self, "edit_expression"):
            self.edit_expression.setText("w1-w2")
        if hasattr(self, "edit_second_expression"):
            self.edit_second_expression.setText("w1+w2")
        if hasattr(self, "chk_second_operation"):
            self.chk_second_operation.setChecked(False)
        self._expression_text = "w1-w2"
        self._second_expression_text = "w1+w2"
        self._last_second_formula_error = ""
        self._second_result = None
        self.recalculate()
