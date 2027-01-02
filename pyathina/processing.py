from __future__ import annotations

import logging
from collections import deque
from contextlib import contextmanager
from typing import Callable, Optional, Sequence, Tuple

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
import os

import cv2
import numpy as np
from scipy.ndimage import label, map_coordinates, shift as nd_shift

from pyathina.complex_data import no_value, working_dtype
from pyathina.models import NO_DIRECTION, PIXEL_ROUNDING, LineSamples, free_memory
from pyathina.resampling import _GAP_WEIGHT, nearest_fill, resample_with_gaps
from pyathina.shift_measurement import (
    SMALLEST_REGION,
    UNCERTAIN,
    Measured,
    Region,
    measure_shift,
    plain_correlation,
    plain_phase_correlation,
    prepared_correlation,
    pulled,
    refined_transform,
    shifts_in_agreement,
    small_region_error,
    structure,
    turned_without_rays,
)
from pyathina.thread_limits import one_matrix_thread, with_one_matrix_thread


ROI = Tuple[int, int, int, int]

ALIGNMENT_METHOD_PHASE = "phase_correlation"
ALIGNMENT_METHOD_CORRELATION = "correlation"
ALIGNMENT_METHOD_ECC = "image_registration"
ALIGNMENT_METHOD_FEATURE = "feature_registration"

WARP_MODEL_TRANSLATION = "translation"
WARP_MODEL_EUCLIDEAN = "euclidean"
WARP_MODEL_AFFINE = "affine"
WARP_MODEL_FEATURE_AFFINE = "feature_affine"
# A layer whose drift could not be measured (no contrast, say).
WARP_MODEL_NOT_MEASURED = f"{WARP_MODEL_TRANSLATION} [identity fallback]"
ALIGNMENT_REFERENCE_GLOBAL = "global_reference"
ALIGNMENT_REFERENCE_CUMULATIVE = "frame_to_frame_cumulative"
AUTO_ALIGNMENT_ROI_METHOD = "auto_feature_roi_v1"
LOGGER = logging.getLogger(__name__)


def available_worker_count() -> int:
    """Return the number of CPUs available to this Python process."""
    process_cpu_count = getattr(os, "process_cpu_count", None)
    count = process_cpu_count() if process_cpu_count is not None else os.cpu_count()
    return max(1, int(count or 1))


# What a method needs at most to measure one layer: so many copies of the region
# (or the whole image) as float64; 1.3 GB for an image of 2048 x 2048 pixels.
COPIES_TO_MEASURE = 40


def threads_that_fit(wanted: int, region: Sequence[int], copies: int = COPIES_TO_MEASURE) -> int:
    """How many of the ``wanted`` threads can work side by side, each with so
    many ``copies`` of a region of this shape, in half of the free memory."""
    free = free_memory()
    if free is not None:
        wanted = min(int(wanted), free // (2 * 8 * copies * max(1, int(region[0]) * int(region[1]))))
    return max(1, int(wanted))


@contextmanager
def side_by_side(wanted: int, region: Sequence[int], copies: int = COPIES_TO_MEASURE):
    """The threads that work on the layers of a stack (:func:`threads_that_fit`).
    When the work is stopped, the layers that wait are not begun."""
    with one_matrix_thread(), _single_threaded_opencv(), ThreadPoolExecutor(
        threads_that_fit(wanted, region, copies), thread_name_prefix="pyathina-align"
    ) as threads:
        try:
            yield threads
        except BaseException:
            threads.shutdown(wait=True, cancel_futures=True)
            raise


def _identity_transform_result(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    return (
        np.asarray(image).copy(),
        np.zeros(2, dtype=np.float64),
        np.eye(3, dtype=np.float32),
        WARP_MODEL_TRANSLATION,
    )


def _align_single_image(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    roi: Optional[ROI],
    method: str,
    upsample_factor: Optional[int],
    allow_rotation: bool,
    allow_scale: bool,
    allow_skew: bool,
    interpolation_order: int,
    mode: str,
    cval: float,
    prepared: Optional[dict] = None,
    keep: Optional[Callable[[Measured], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """A layer aligned to a reference (``prepared``: what
    :func:`prepare_correlation_reference` made of it), its shift, its matrix
    and its model. ``keep`` is told what was measured. Phase correlation shifts it where a registration fails."""
    if method not in (ALIGNMENT_METHOD_PHASE, ALIGNMENT_METHOD_CORRELATION, ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE):
        raise ValueError(f"Unknown alignment method: {method}")
    fallback = ""
    if method in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE):
        register = estimate_ecc_transform if method == ALIGNMENT_METHOD_ECC else estimate_feature_transform
        try:
            full_warp, model, _score = register(
                reference,
                moving,
                roi=roi,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
                prepared=prepared,
            )
            aligned = apply_warp(moving, full_warp, mode=mode, cval=cval)
            return aligned, _shift_from_transform(full_warp), full_warp.astype(np.float32), model
        except Exception:
            LOGGER.debug("Registration (%s) failed; trying phase correlation.", method, exc_info=True)
        if method == ALIGNMENT_METHOD_ECC:
            fallback, interpolation_order = " [fallback]", 1
            upsample_factor = None if upsample_factor is None else 10
        else:
            fallback = " [feature fallback]"
    try:
        if prepared is None:
            prepared = prepare_correlation_reference(reference, roi)
        by_phase = method != ALIGNMENT_METHOD_CORRELATION
        found = measured_shift(prepared, moving, by_phase=by_phase)
        if keep is not None:
            keep(found)
        shift = _to_a_fraction(found.shift, upsample_factor) if by_phase else np.asarray(found.shift, dtype=np.float64)
        aligned = apply_shift(moving, shift, order=interpolation_order, mode=mode, cval=cval)
        return aligned, shift, translation_transform_from_shift(shift), f"{WARP_MODEL_TRANSLATION}{fallback}{_doubt(found.error)}"
    except Exception:
        LOGGER.debug("The shift of a layer was not measured; it is left as it is.", exc_info=True)
        return (
            np.asarray(moving).copy(),
            np.zeros(2, dtype=np.float64),
            np.eye(3, dtype=np.float32),
            WARP_MODEL_NOT_MEASURED,
        )


def _doubt(error: float) -> str:
    """What is added to the model of a layer whose shift is uncertain by so
    many pixels."""
    return " [uncertain]" if error > UNCERTAIN else ""


def drift_uncertain(model: str) -> bool:
    """Whether a layer was moved by a shift that may be some pixels wrong."""
    return "[uncertain]" in str(model)


def _drift_certain(model: str) -> bool:
    return drift_measured(model) and not drift_uncertain(model)


def drift_measured(model: str) -> bool:
    """Whether the drift of a layer with this model was measured; it has no
    correction of its own otherwise."""
    return "identity fallback" not in str(model)


def drift_by_phase_correlation(model: str) -> bool:
    """Whether phase correlation measured a layer that a registration could
    not fit: it is moved, but not turned, scaled or skewed."""
    return "fallback" in str(model) and drift_measured(model)


def _validate_alignment_inputs(stack: np.ndarray, reference_index: int) -> int:
    if stack.ndim != 3:
        raise ValueError("stack must have shape (n_images, ny, nx)")

    n_images = int(stack.shape[0])
    if not (0 <= reference_index < n_images):
        raise ValueError("reference_index is out of range")
    return n_images


@contextmanager
def _single_threaded_opencv():
    """OpenCV single-threaded while our own threads align the layers.

    The setting is process-wide, so the previous one is restored afterwards;
    otherwise every later filter and warp would stay single-threaded.
    """
    try:
        previous = cv2.getNumThreads()
        cv2.setNumThreads(1)
    except Exception:
        LOGGER.debug("Could not set the OpenCV thread count.", exc_info=True)
        yield
        return
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


def _useful_workers(num_workers: int, side: int) -> int:
    """Of so many threads those that make it faster: Python works on one small
    region at a time, and more of them would only wait for each other."""
    return max(1, min(int(num_workers), 3) if side < 500 else int(num_workers))


def _align_stack_parallel(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    method: str = ALIGNMENT_METHOD_PHASE,
    upsample_factor: int = 10,
    interpolation_order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    allow_rotation: bool = False,
    allow_scale: bool = False,
    allow_skew: bool = False,
    num_workers: int = 1,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    pairs: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Each layer aligned to one. ``pairs`` is filled with what was measured:
    (reference, layer) -> its Measured."""
    n_images = _validate_alignment_inputs(stack, reference_index)
    roi = normalize_alignment_roi(roi, stack.shape[1:])
    arr = np.asarray(stack)
    pairs = {} if pairs is None else pairs

    aligned = np.empty_like(arr)
    shifts = np.zeros((n_images, 2), dtype=np.float64)
    transforms = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], n_images, axis=0)
    transform_models = [WARP_MODEL_TRANSLATION for _ in range(n_images)]

    aligned[reference_index] = arr[reference_index]
    done = 1
    if progress_callback is not None:
        progress_callback(done, n_images)

    if n_images == 1:
        return aligned, shifts, transforms, transform_models

    try:
        prepared = prepare_correlation_reference(np.asarray(arr[reference_index]), roi)
    except Exception:
        prepared = None  # each layer then reports its own failure

    def align_into_output(
        index: int,
    ) -> tuple[int, np.ndarray, np.ndarray, str]:
        aligned_image, shift, transform, model_name = _align_single_image(
            np.asarray(arr[reference_index]),
            np.asarray(arr[index]),
            roi=roi,
            method=method,
            upsample_factor=upsample_factor,
            allow_rotation=allow_rotation,
            allow_scale=allow_scale,
            allow_skew=allow_skew,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            prepared=prepared,
            keep=lambda found: pairs.__setitem__((reference_index, index), found),
        )
        aligned[index] = np.asarray(aligned_image, dtype=arr.dtype)
        return index, shift, transform, model_name

    region = arr.shape[1:] if roi is None else (roi[3], roi[2])
    with side_by_side(min(_useful_workers(num_workers, min(region)), n_images - 1), region) as threads:
        futures = [
            threads.submit(align_into_output, index)
            for index in range(n_images)
            if index != reference_index
        ]
        for future in as_completed(futures):
            idx, shift_i, transform_i, model_name = future.result()
            shifts[idx] = np.asarray(shift_i, dtype=np.float64)
            transforms[idx] = np.asarray(transform_i, dtype=np.float32)
            transform_models[idx] = str(model_name)
            done += 1
            if progress_callback is not None:
                progress_callback(done, n_images)

    return aligned, shifts, transforms, transform_models


def normalize_alignment_roi(roi: Optional[ROI], shape: Sequence[int]) -> Optional[ROI]:
    """Return a valid ROI for alignment, or None to use the full image.

    A missing ROI, or one that collapses to a tiny/empty region after clipping,
    is treated as ``None`` so alignment falls back to the full image.
    """
    if roi is None:
        return None
    x, y, w, h = clip_roi_to_shape(roi, shape)
    if w <= 1 or h <= 1:
        return None
    return x, y, w, h


def _sanitize_alignment_image(image: np.ndarray) -> np.ndarray:
    """Prepare an image for alignment quickly and robustly.

    The fast path returns a float32 view/cast when all pixels are finite. Only if
    non-finite values are present do we allocate a copy and replace them with the
    median of the finite pixels.
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Empty image provided")
    finite = np.isfinite(arr)
    if finite.all():
        return arr
    if not finite.any():
        raise ValueError("Alignment region contains no finite pixels")
    out = arr.copy()
    fill_value = float(np.median(out[finite]))
    out[~finite] = fill_value
    return out


def clip_roi_to_shape(roi: ROI, shape: Sequence[int]) -> ROI:
    """Clip an ROI (x, y, w, h) to image bounds."""
    x, y, w, h = roi
    ny, nx = int(shape[0]), int(shape[1])

    x0 = max(0, min(int(x), nx))
    y0 = max(0, min(int(y), ny))
    x1 = max(x0, min(int(x + w), nx))
    y1 = max(y0, min(int(y + h), ny))

    return x0, y0, x1 - x0, y1 - y0


def crop_to_roi(image: np.ndarray, roi: Optional[ROI]) -> np.ndarray:
    if roi is None:
        return image
    x, y, w, h = clip_roi_to_shape(roi, image.shape)
    if w <= 0 or h <= 0:
        raise ValueError("ROI is empty after clipping to the image bounds")
    return image[y:y + h, x:x + w]


def bin_image(image: np.ndarray, bin_y: int, bin_x: Optional[int] = None) -> np.ndarray:
    if bin_x is None:
        bin_x = bin_y
    if bin_y <= 0 or bin_x <= 0:
        raise ValueError("Binning factors must be positive integers")

    ny, nx = image.shape
    ny2 = (ny // bin_y) * bin_y
    nx2 = (nx // bin_x) * bin_x
    cropped = image[:ny2, :nx2]
    return cropped.reshape(ny2 // bin_y, bin_y, nx2 // bin_x, bin_x).mean(axis=(1, 3))


def bin_stack(stack: np.ndarray, bin_y: int, bin_x: Optional[int] = None) -> np.ndarray:
    return np.stack([bin_image(img, bin_y, bin_x) for img in stack], axis=0)


def _axis_window_positions(length: int, window: int, step: int) -> list[int]:
    if window >= length:
        return [0]
    last = length - window
    positions = list(range(0, last + 1, max(1, int(step))))
    if positions[-1] != last:
        positions.append(last)
    return positions


def _auto_roi_shape(
    shape: Sequence[int],
    roi_size: int | Sequence[int] | None,
) -> tuple[int, int]:
    ny, nx = int(shape[0]), int(shape[1])
    min_dim = min(ny, nx)
    if min_dim < 8:
        raise ValueError("Automatic drift correction requires images at least 8 px wide.")

    if roi_size is None:
        side = min(min_dim, max(64, min(512, min_dim // 4)))
        return int(side), int(side)

    if isinstance(roi_size, Sequence) and not isinstance(roi_size, (str, bytes)):
        values = [int(value) for value in roi_size]
        if len(values) != 2:
            raise ValueError("Automatic ROI size must be an integer or a (height, width) pair.")
        height, width = values
    else:
        height = width = int(roi_size)

    height = max(8, min(ny, height))
    width = max(8, min(nx, width))
    return int(height), int(width)


def _integral_image(values: np.ndarray) -> np.ndarray:
    return np.pad(
        np.asarray(values, dtype=np.float64).cumsum(axis=0).cumsum(axis=1),
        ((1, 0), (1, 0)),
        mode="constant",
    )


def _integral_sum(integral: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    return float(integral[y + h, x + w] - integral[y, x + w] - integral[y + h, x] + integral[y, x])


def _auto_alignment_sample_indices(
    n_images: int,
    reference_index: int,
    sample_count: int,
) -> list[int]:
    if n_images <= 1 or sample_count <= 0:
        return []
    count = min(n_images, max(1, int(sample_count)))
    candidates = np.linspace(0, n_images - 1, count, dtype=np.float64)
    indices = [int(round(value)) for value in candidates]
    indices.extend([0, n_images - 1])
    unique: list[int] = []
    for index in indices:
        clipped = max(0, min(int(index), n_images - 1))
        if clipped == reference_index or clipped in unique:
            continue
        unique.append(clipped)
    return unique[: max(0, int(sample_count))]


def _corner_count(image: np.ndarray) -> int:
    if min(image.shape) < 8:
        return 0
    points = cv2.goodFeaturesToTrack(
        _uint8_feature_image(image),
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=max(4, min(image.shape) // 24),
    )
    return 0 if points is None else int(len(points))


def _roi_overlap_fraction(first: ROI, second: ROI) -> float:
    x0, y0, w0, h0 = first
    x1, y1, w1, h1 = second
    left = max(x0, x1)
    top = max(y0, y1)
    right = min(x0 + w0, x1 + w1)
    bottom = min(y0 + h0, y1 + h1)
    overlap = max(0, right - left) * max(0, bottom - top)
    smaller_area = max(1, min(w0 * h0, w1 * h1))
    return float(overlap / smaller_area)


def _selected_auto_roi_details(candidate: dict, roi: ROI) -> dict:
    return {
        "roi_pixel": [int(value) for value in roi],
        "score": float(candidate["score"]),
        "texture_score": float(candidate["texture_score"]),
        "contrast": float(candidate["contrast"]),
        "edge_score": float(candidate["edge_score"]),
        "feature_count": int(candidate["feature_count"]),
        "stability_score": float(candidate["stability_score"]),
        "valid_sample_fraction": float(candidate["valid_sample_fraction"]),
    }


def _outside_field(image: np.ndarray) -> np.ndarray:
    """The dark pixels joined to the border of ``image`` (or to its empty
    corners, when it was turned), with a margin of 4 px: the surroundings of
    a round field of view, or the dark ground of a bright structure."""
    valid = np.isfinite(image)
    smooth = cv2.GaussianBlur(
        nearest_fill(np.asarray(image, dtype=np.float64), ~valid), (0, 0), 2.0
    )
    low, high = np.percentile(smooth, (1, 95))
    labels, _count = label(~valid | (smooth < low + 0.25 * (high - low)))
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    outside = valid & np.isin(labels, border[border > 0])
    return cv2.dilate(outside.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0


def _more_drift(inner: list[ROI], rois: list[ROI], measured: dict[ROI, dict]) -> bool:
    """Whether the ROIs ``inner`` agree on a larger drift than ``rois`` find,
    by what each ``measured`` in the sample layers, {layer: Measured}.

    They agree on a layer when half of them are within a pixel of their
    common shift, and two of those share no pixel: where an area has nothing
    but noise, ROIs that overlap have their noise, and so a shift, in common.
    They must agree on half of the layers."""
    layers = set().union(*(measured[roi] for roi in inner))
    agreed, gain = 0, 0.0
    for index in layers:
        found = [(roi, measured[roi][index]) for roi in inner if index in measured[roi]]
        others = [measured[roi][index] for roi in rois if index in measured[roi]]
        shift = _common_shift([one for _roi, one in found])[0]
        near = [roi for roi, one in found if np.linalg.norm(one.shift - shift) <= 1.0]
        if 2 * len(near) < len(found) or all(
            _roi_overlap_fraction(first, second) for first in near for second in near
        ):
            continue
        agreed += 1
        if others:
            other = _common_shift(others)[0]
            gain = max(gain, float(np.linalg.norm(shift) - np.linalg.norm(other)))
    return gain > 0.5 and 2 * agreed >= len(layers)


@with_one_matrix_thread
def suggest_alignment_rois(
    stack: np.ndarray,
    reference_index: int = 0,
    roi_size: int | Sequence[int] | None = None,
    roi_count: int = 5,
    max_candidates: int = 32,
    sample_count: int = 7,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[list[ROI], dict]:
    """Choose textured, stable ROIs for automatic drift correction.

    The chosen ROIs are intended only for estimating drift. The resulting
    correction can then be applied to the full-size images.

    The edge of a round field of view is the strongest feature of an image,
    and stands still while the sample drifts under it. So when ROIs that
    reach into dark surroundings are chosen, and others clear of them agree
    on a larger drift, those are taken. (The edge of a bright structure on
    dark ground drifts with the sample, and stays the better choice.)

    Where the structure of the sample is too large for regions of a quarter
    of the image (no ``roi_size`` given), larger ones are taken, if they
    measure the drift better.
    """
    if roi_size is not None:
        return _suggested_rois(
            stack, reference_index, roi_size, roi_count, max_candidates, sample_count, progress_callback
        )[:2]
    shape = np.shape(stack)[1:]
    side = _auto_roi_shape(shape, None)[0]
    rois, details, error = _suggested_rois(
        stack, reference_index, None, roi_count, max_candidates, sample_count, progress_callback
    )
    still = None if progress_callback is None else lambda _done, total: progress_callback(total - 1, total)
    while len(stack) > 1 and error > _REGIONS_TOO_SMALL and side < min(shape):
        side = min(2 * side, min(shape))
        try:
            larger = _suggested_rois(stack, reference_index, side, roi_count, max_candidates, sample_count, still)
        except ValueError:
            break
        if larger[2] < 0.7 * error:
            rois, details, error = larger
    return rois, details


# Pixels: regions that measure a drift with less uncertainty are large enough.
_REGIONS_TOO_SMALL = 0.1


def _suggested_rois(
    stack: np.ndarray,
    reference_index: int,
    roi_size: int | Sequence[int] | None,
    roi_count: int,
    max_candidates: int,
    sample_count: int,
    progress_callback: Optional[Callable[[int, int], None]],
) -> tuple[list[ROI], dict, float]:
    """:func:`suggest_alignment_rois` for one size of regions, and how
    uncertain the drift is that they measure together (pixels)."""
    measured: dict[ROI, dict] = {}
    tried = 0

    def trying() -> None:
        # Two rounds at most take time; the second is for a round field.
        nonlocal tried
        if progress_callback is not None:
            progress_callback(min(tried, 2 * max_candidates), 2 * max_candidates)
        tried += 1

    def choose(count: int, avoid: np.ndarray | None = None) -> tuple[list[ROI], dict]:
        return _choose_alignment_rois(
            stack, reference_index, roi_size, count, max_candidates,
            sample_count, avoid=avoid, measured=measured, trying=trying,
        )

    rois, details = choose(roi_count)
    outside = _outside_field(np.asarray(stack[reference_index]))
    if any(outside[y:y + h, x:x + w].any() for x, y, w, h in rois):
        try:
            # Several, though fewer may be wanted: they have to agree.
            inner, _inner_details = choose(max(5, int(roi_count)), outside)
        except ValueError:  # none is clear of them
            return rois, details, _together(rois, measured)
        if _more_drift(inner, rois, measured):
            rois, details = choose(roi_count, outside)
    return rois, details, _together(rois, measured)


def _together(rois: Sequence[ROI], measured: dict[ROI, dict]) -> float:
    """The uncertainty (pixels) of the shift that ``rois`` measure together,
    in the middle one of the sample layers."""
    layers = set().union(*(found for found in measured.values()))
    if not layers:
        return np.inf
    of_layers = []
    for layer in layers:
        errors = [measured[roi][layer].error for roi in rois if layer in measured.get(roi, {})]
        of_layers.append(np.sum(1.0 / (np.square(errors) + 1e-6)) ** -0.5 if errors else np.inf)
    return float(np.median(of_layers))


def _structure_image(image: np.ndarray, smoothing: float = 3.0) -> np.ndarray:
    """An image as the structure of its sample, from 0 to 1."""
    rows, cols = np.shape(image)
    side = min(rows, cols)
    found, _known = structure(image, (0, 0, cols, rows), min(smoothing, side / 60), min(60.0, side / 4))
    return _normalize_to_float32(found)


def _choose_alignment_rois(
    stack: np.ndarray,
    reference_index: int,
    roi_size: int | Sequence[int] | None,
    roi_count: int,
    max_candidates: int,
    sample_count: int,
    *,
    avoid: np.ndarray | None,
    measured: dict[ROI, dict],
    trying: Callable[[], None] = lambda: None,
) -> tuple[list[ROI], dict]:
    """The best ROIs by texture, features and stability, of those without a
    pixel of ``avoid``. ``measured`` keeps what each measures in the sample
    layers, {layer: Measured}, for a second choice and to compare.
    ``trying`` is called as each is measured, in two rounds."""
    n_images = _validate_alignment_inputs(stack, reference_index)
    arr = np.asarray(stack)
    ny, nx = int(arr.shape[1]), int(arr.shape[2])
    roi_h, roi_w = _auto_roi_shape((ny, nx), roi_size)

    # The structure of the sample: the uneven light and the pixels of the
    # camera are none.
    reference = _structure_image(arr[reference_index])
    grad_x = cv2.Sobel(reference, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(reference, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = np.asarray(grad_x * grad_x + grad_y * grad_y, dtype=np.float32)

    image_integral = _integral_image(reference)
    image2_integral = _integral_image(reference * reference)
    edge_integral = _integral_image(edge_energy)

    step_y = max(1, roi_h // 2)
    step_x = max(1, roi_w // 2)
    candidate_scores: list[dict] = []
    area = float(roi_h * roi_w)
    for y in _axis_window_positions(ny, roi_h, step_y):
        for x in _axis_window_positions(nx, roi_w, step_x):
            if avoid is not None and avoid[y:y + roi_h, x:x + roi_w].any():
                continue
            mean = _integral_sum(image_integral, x, y, roi_w, roi_h) / area
            mean2 = _integral_sum(image2_integral, x, y, roi_w, roi_h) / area
            variance = max(0.0, mean2 - mean * mean)
            contrast = float(np.sqrt(variance))
            edge = _integral_sum(edge_integral, x, y, roi_w, roi_h) / area
            texture_score = contrast * float(np.log1p(1000.0 * edge))
            if texture_score <= np.finfo(float).eps:
                continue
            candidate_scores.append(
                {
                    "roi": (int(x), int(y), int(roi_w), int(roi_h)),
                    "texture_score": float(texture_score),
                    "contrast": contrast,
                    "edge_score": float(edge),
                }
            )

    if not candidate_scores:
        raise ValueError("Could not find a textured ROI for automatic drift correction.")

    top_candidates = sorted(
        candidate_scores,
        key=lambda candidate: candidate["texture_score"],
        reverse=True,
    )[: max(1, int(max_candidates))]
    sample_indices = _auto_alignment_sample_indices(
        n_images,
        reference_index,
        sample_count,
    )

    prepared = dict(_prepared_regions(arr[reference_index], [one["roi"] for one in top_candidates]))

    def look(roi: ROI, index: int) -> Measured | None:
        try:
            return measured_shift(prepared[roi], arr[index], thorough=False, domains=False)
        except ValueError:
            return None

    def measure(rois: list[ROI], indices: list[int]) -> None:
        """What each region measures in these layers, side by side."""
        for roi in rois:
            measured.setdefault(roi, {})
        waiting = [
            (roi, [index for index in indices if (roi, index) not in looked]) for roi in rois if roi in prepared
        ]
        # (Small regions take longer side by side: Python works on one at a time.)
        workers = min(4, available_worker_count()) if min(roi_h, roi_w) >= 200 else 1
        with side_by_side(workers, (roi_h, roi_w)) as threads:
            looks = [(roi, [(index, threads.submit(look, roi, index)) for index in missing]) for roi, missing in waiting]
            for roi, of_layers in looks:
                trying()
                for index, found in of_layers:
                    looked.add((roi, index))
                    if found.result() is not None:
                        measured[roi][index] = found.result()

    def judge(candidate: dict, indices: list[int]) -> float:
        """The score of a candidate by what it measured in these layers."""
        x, y, w, h = candidate["roi"]
        feature_count = candidate.get("feature_count")
        if feature_count is None:
            feature_count = _corner_count(reference[y:y + h, x:x + w])
        found = [measured[candidate["roi"]][index] for index in indices if index in measured[candidate["roi"]]]
        stability = error = valid_fraction = 1.0
        if found:
            stability = float(np.median([abs(one.score) for one in found]))
            error = float(np.median([one.error for one in found]))
            valid_fraction = len(found) / len(indices)
        elif indices:
            stability = valid_fraction = 0.0
        else:
            error = 0.0
        candidate["feature_count"] = int(feature_count)
        candidate["stability_score"] = stability
        candidate["valid_sample_fraction"] = float(valid_fraction)
        candidate["score"] = float(
            candidate["texture_score"]
            * (0.75 + 0.75 * min(1.0, feature_count / 50.0))
            * (0.25 + 0.75 * stability)
            * (0.5 + 0.5 * valid_fraction)
            # A region that is uncertain by a tenth of a pixel counts a quarter.
            / (1.0 + error / 0.1) ** 2
        )
        return candidate["score"]

    # All in three of the layers, then the better ones in the others too.
    looked = {(roi, index) for roi, found in measured.items() for index in found}
    first = sample_indices[:: max(1, len(sample_indices) // 3)][:3]
    measure([one["roi"] for one in top_candidates], first)
    top_candidates.sort(key=lambda candidate: judge(candidate, first), reverse=True)
    better = top_candidates[: max(12, 3 * int(roi_count))]
    measure([one["roi"] for one in better], sample_indices)
    # What stands still (a shadow, a rim) pulls the region that holds it: one
    # whose shifts are far off those of the others counts less.
    common = {}
    for index in sample_indices:
        found = [measured[one["roi"]][index] for one in better if index in measured[one["roi"]]]
        if len(found) >= 3:
            common[index] = _common_shift(found)[0]
    for candidate in better:
        judge(candidate, sample_indices)
        of_layers = measured[candidate["roi"]]
        off = [
            max(np.linalg.norm(of_layers[index].shift - shift) - 2 * of_layers[index].error, 0.0)
            for index, shift in common.items() if index in of_layers
        ]
        if off:
            candidate["score"] /= 1.0 + (float(np.median(off)) / 0.3) ** 2
    best_candidate = max(better, key=lambda candidate: candidate["score"])

    selected: list[dict] = []
    requested_count = max(1, int(roi_count))
    ranked_candidates = sorted(
        better,
        key=lambda candidate: candidate["score"],
        reverse=True,
    )
    # The best one, then others that are good and far from those chosen: an
    # image is a little distorted, and its middle shift is wanted.
    left = [dict(candidate) for candidate in ranked_candidates]

    def worth(candidate: dict) -> float:
        x, y, w, h = candidate["roi"]
        apart = min(
            (np.hypot(x + w / 2 - one[0] - one[2] / 2, y + h / 2 - one[1] - one[3] / 2)
             for one in (chosen["roi"] for chosen in selected)),
            default=np.inf,
        )
        return candidate["score"] * min(1.0, apart / (0.5 * min(ny, nx)))

    while left and len(selected) < requested_count:
        candidate = max(left, key=worth)
        left.remove(candidate)
        roi_candidate = normalize_alignment_roi(candidate["roi"], (ny, nx))
        if roi_candidate is None or any(
            _roi_overlap_fraction(roi_candidate, chosen["roi"]) > 0.25 for chosen in selected
        ):
            continue
        candidate["roi"] = roi_candidate
        selected.append(candidate)

    if not selected:
        roi = normalize_alignment_roi(best_candidate["roi"], (ny, nx))
        if roi is None:
            raise ValueError("Automatic drift-correction ROI is empty.")
        best_candidate = dict(best_candidate)
        best_candidate["roi"] = roi
        selected = [best_candidate]

    if len(selected) < requested_count:
        for candidate in ranked_candidates:
            roi_candidate = normalize_alignment_roi(candidate["roi"], (ny, nx))
            if roi_candidate is None or any(
                roi_candidate == selected_candidate["roi"]
                for selected_candidate in selected
            ):
                continue
            candidate = dict(candidate)
            candidate["roi"] = roi_candidate
            selected.append(candidate)
            if len(selected) >= requested_count:
                break

    rois = [candidate["roi"] for candidate in selected]
    selected_details = [
        _selected_auto_roi_details(candidate, candidate["roi"])
        for candidate in selected
    ]

    details = {
        "method": AUTO_ALIGNMENT_ROI_METHOD,
        "strategy": "multi_roi_translation",
        "roi_count": int(len(rois)),
        "requested_roi_count": int(requested_count),
        "roi_pixel": [int(value) for value in rois[0]],
        "rois_pixel": [[int(value) for value in roi] for roi in rois],
        "roi_size": [int(rois[0][2]), int(rois[0][3])],
        "score": float(selected[0]["score"]),
        "selected_rois": selected_details,
        "sample_indices": [int(index) for index in sample_indices],
        "evaluated_candidates": int(len(top_candidates)),
    }
    return rois, details


def suggest_alignment_roi(
    stack: np.ndarray,
    reference_index: int = 0,
    roi_size: int | Sequence[int] | None = None,
    max_candidates: int = 32,
    sample_count: int = 7,
) -> tuple[ROI, dict]:
    """Choose the best textured, stable ROI for automatic drift correction."""
    rois, details = suggest_alignment_rois(
        stack,
        reference_index=reference_index,
        roi_size=roi_size,
        roi_count=1,
        max_candidates=max_candidates,
        sample_count=sample_count,
    )
    roi = rois[0]
    selected = details.get("selected_rois", [{}])[0]
    single_details = dict(details)
    single_details.update(selected)
    single_details["roi_pixel"] = [int(value) for value in roi]
    single_details["rois_pixel"] = [[int(value) for value in roi]]
    single_details["roi_count"] = 1
    return roi, single_details


def _drift_region(image: np.ndarray, roi: Optional[ROI], what: str) -> Region:
    """The region of a reference that a drift is measured in."""
    whole = (0, 0, int(image.shape[1]), int(image.shape[0]))
    region = Region.of(image, whole if roi is None else roi)
    _refuse_one_value(image, roi, what)
    return region


def _region_of(roi: Optional[ROI], shape: tuple[int, int]) -> ROI:
    """The pixels of an image that ``roi`` (None: all of it) covers."""
    return (0, 0, int(shape[1]), int(shape[0])) if roi is None else clip_roi_to_shape(roi, shape)


def _refuse_one_value(image: np.ndarray, roi: Optional[ROI], what: str) -> None:
    """Raise ValueError for a region of one value (up to the rounding of
    float32), or of none."""
    values = np.asarray(crop_to_roi(image, roi), dtype=np.float32)
    if values.size == 0:
        raise ValueError("Empty image provided")
    known = np.isfinite(values)
    if not known.any():
        raise ValueError("Alignment region contains no finite pixels")
    if not known.all():
        values = values[known]
    # Judged by the region's own values: a current in A is all below 1e-6.
    spread = float(values.std(dtype=np.float64))
    if spread <= np.finfo(np.float32).eps * float(np.sqrt(np.mean(np.square(values, dtype=np.float64)))):
        raise ValueError(f"{what} region must contain intensity variation")


def estimate_shift_phase_correlation(
    reference: np.ndarray,
    moving: np.ndarray,
    roi: Optional[ROI] = None,
    upsample_factor: int = 10,
) -> Tuple[Tuple[float, float], float, float]:
    """Estimate translation by phase correlation.

    Returns the shift (dy, dx) that registers ``moving`` with
    ``reference`` (what the moving layer's content must be moved by, as
    :func:`apply_shift` takes it), an error from 0 (a perfect match) to 1
    (none) and the phase of the match: 0, or π for a layer whose contrast is
    inverted, which is found as well. Phase correlation finds the place, and
    the structure of the sample there gives the shift
    (:func:`~pyathina.shift_measurement.measure_shift`) to
    1/``upsample_factor`` px. Raises ValueError where there is no shift that
    can be trusted.
    """
    roi = normalize_alignment_roi(roi, reference.shape)
    ref, mov = crop_to_roi(reference, roi), crop_to_roi(moving, roi)
    if ref.shape != mov.shape:
        raise ValueError("Reference and moving phase-correlation regions must match")
    if min(ref.shape) < SMALLEST_REGION:
        return plain_phase_correlation(_sanitize_alignment_image(ref), _sanitize_alignment_image(mov), upsample_factor)
    region = _drift_region(reference, roi, "Phase-correlation")
    _refuse_one_value(moving, roi, "Phase-correlation")
    found = measure_shift(region, moving, by_phase=True)
    shift = _to_a_fraction(found.shift, upsample_factor)
    return (float(shift[0]), float(shift[1])), 1.0 - abs(found.score), 0.0 if found.score > 0 else np.pi


def _to_a_fraction(shift: np.ndarray, upsample_factor: Optional[int]) -> np.ndarray:
    """A shift to 1/``upsample_factor`` px, or as it is (None)."""
    if upsample_factor is None:
        return np.asarray(shift, dtype=np.float64)
    steps = max(1, int(upsample_factor))
    return np.round(shift * steps) / steps + 0.0


def _correlation_region(image: np.ndarray, roi: ROI) -> tuple[np.ndarray, np.ndarray]:
    """The region of ``image`` for :func:`plain_correlation`: its
    values (rounded to float32, as alignment always takes them) centred on
    the mean of the pixels that have a value, 0 at the others (NaN, INF),
    and the mask of the pixels that have a value. Raises ValueError for a
    region of one value (up to the rounding of float32)."""
    region = np.asarray(crop_to_roi(image, roi), dtype=np.float32)
    if region.size == 0:
        raise ValueError("Empty image provided")
    valid = np.isfinite(region)
    if not valid.any():
        raise ValueError("Alignment region contains no finite pixels")
    values = np.where(valid, region, 0.0).astype(np.float64)
    # Centred, the sums of the correlation stay small and lose no precision.
    centred = np.where(valid, values - float(np.mean(values[valid])), 0.0)
    # Judged by the region's own values: a current in A is all below 1e-6.
    if np.linalg.norm(centred) <= np.finfo(np.float32).eps * np.linalg.norm(values):
        raise ValueError("Correlation region must contain intensity variation")
    return centred, valid


def prepare_correlation_reference(
    reference: np.ndarray,
    roi: Optional[ROI] = None,
) -> dict:
    """Prepare the reference once for :func:`estimate_shift_correlation`:
    what is worked out of it is the same for every moving layer."""
    roi = normalize_alignment_roi(roi, reference.shape)
    shape = crop_to_roi(reference, roi).shape
    if min(shape) < SMALLEST_REGION:
        return {"roi": roi, "small": prepared_correlation(*_correlation_region(reference, roi)), "image": reference}
    return {"roi": roi, "region": _drift_region(reference, roi, "Correlation"), "shape": shape}


def estimate_shift_correlation(
    reference: np.ndarray,
    moving: np.ndarray,
    roi: Optional[ROI] = None,
    prepared: Optional[dict] = None,
) -> tuple[tuple[float, float], float]:
    """Estimate translation by normalized cross-correlation in real space, of
    the structure of the sample
    (:func:`~pyathina.shift_measurement.measure_shift`); a region with a side
    below :data:`~pyathina.shift_measurement.SMALLEST_REGION` pixels by its
    values as they are. Pixels without a value (NaN, INF) in either region
    are left out at every shift, as if outside it.

    Returns the shift (dy, dx) that registers ``moving`` with ``reference``
    and the correlation coefficient there (1 for a perfect match, negative for
    a layer whose contrast is inverted). Shifts at
    which less than :data:`~pyathina.shift_measurement.CORRELATION_MIN_OVERLAP`
    of the region's pixels overlap are not considered. Raises ValueError
    where there is no shift that can be trusted. ``prepared`` (from
    :func:`prepare_correlation_reference`) skips redoing the reference for
    every layer of a stack.
    """
    if prepared is None:
        prepared = prepare_correlation_reference(reference, roi)
    found = measured_shift(prepared, moving)
    return (float(found.shift[0]), float(found.shift[1])), float(found.score)


def measured_shift(
    prepared: dict, moving: np.ndarray, *, by_phase: bool = False, thorough: bool = True, domains: bool = True
) -> Measured:
    """The shift of a region (:func:`prepare_correlation_reference`) with its
    uncertainty."""
    roi = prepared["roi"]
    if "small" in prepared:
        ref = prepared["small"]
        mov, known = _correlation_region(moving, roi)
        if by_phase:
            shift, error, _phase = plain_phase_correlation(ref["values"], mov, 10)
            score = 1.0 - error
        else:
            shift, score = plain_correlation(ref, mov, known)
        # (Of one of several regions: more, the less they are alike.)
        error = 1.02 - min(score, 1.0)
        if thorough:
            error = max(error, small_region_error(prepared["image"], moving, _region_of(roi, moving.shape), shift))
        return Measured(np.array(shift), score, error, 0.0, 0)
    if crop_to_roi(moving, roi).shape != prepared["shape"]:
        raise ValueError("Reference and moving correlation regions must match")
    _refuse_one_value(moving, roi, "Correlation")
    return measure_shift(prepared["region"], moving, by_phase=by_phase, thorough=thorough, domains=domains)


def _spline_shift(values: np.ndarray, shift_yx: Tuple[float, float], order: int) -> np.ndarray:
    """A spline through ``values``, moved; what comes in at an edge is the
    value there. The image goes on beyond its edges by its slope for the
    spline: scipy lets it go on flat, and the kink put the outermost two or
    three pixels further off than linear interpolation does."""
    result = np.asarray(values, dtype=np.float64)
    for axis, shift in enumerate(shift_yx):
        size = result.shape[axis]
        if not shift or size < 2:
            continue
        beyond = min(12, size - 1)  # as many pixels as scipy adds
        pads = [(beyond, beyond) if at == axis else (0, 0) for at in range(2)]
        along = [shift if at == axis else 0.0 for at in range(2)]
        source = np.moveaxis(result, axis, 0)
        moved = nd_shift(np.pad(result, pads, mode="reflect", reflect_type="odd"), along, order=order, mode="nearest")
        moved = np.moveaxis(moved, axis, 0)[beyond:beyond + size]
        places = np.arange(size) - shift
        moved[places <= 0], moved[places >= size - 1] = source[0], source[-1]
        result = np.moveaxis(moved, 0, axis)
    # (Moved by nothing: a copy, as scipy gives one. Never the image itself.)
    return result.copy() if np.may_share_memory(result, values) else result


def in_decimals(data: np.ndarray) -> np.ndarray:
    """Images of whole numbers as decimals, before they are interpolated:
    rounded again, few counts a pixel gained or lost much of their sum."""
    data = np.asarray(data)
    return data.astype(np.result_type(data.dtype, np.float32)) if data.dtype.kind in "iu" else data


def _copied_by_whole_pixels(image: np.ndarray, shift_yx) -> np.ndarray:
    """``image`` moved by whole pixels; what comes in at an edge is the pixel
    there. Values are copied, never calculated: counts above 2^53 stay what
    they are, and a pixel without a value is missing where it lands alone."""
    places = [
        np.clip(np.arange(size) - int(np.clip(by, -size, size)), 0, size - 1)
        for size, by in zip(image.shape, shift_yx)
    ]
    return image[np.ix_(*places)]


def apply_shift(
    image: np.ndarray,
    shift_yx: Tuple[float, float],
    order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
) -> np.ndarray:
    """``image`` with its content moved by ``shift_yx`` (dy, dx). Pixels
    without a value (NaN) stay a local gap: a cubic spline used to spread
    one NaN over the whole image, and a linear one to the pixels beside it
    even for a shift of whole pixels. Complex values: their real and
    imaginary parts are moved (``cval`` fills the real part). Order 0 moves
    by whole pixels (:func:`nearest_pixel_shift`), and those are copied
    whatever the order."""
    if mode == "nearest":
        whole = nearest_pixel_shift(shift_yx)
        if not int(order) or np.array_equal(whole, shift_yx):
            return _copied_by_whole_pixels(np.asarray(image), whole)
    if np.iscomplexobj(image):
        values = np.asarray(image)
        real = apply_shift(values.real, shift_yx, order=order, mode=mode, cval=cval)
        imag = apply_shift(values.imag, shift_yx, order=order, mode=mode, cval=0.0)
        result = np.empty(values.shape, dtype=values.dtype)
        result.real = real
        result.imag = imag
        return result

    def shifted(values: np.ndarray, spline_order: int, is_mask: bool) -> np.ndarray:
        if spline_order > 1 and mode == "nearest" and values.dtype.kind in "fiu" and values.ndim == 2:
            moved = _spline_shift(values, shift_yx, spline_order)
            if values.dtype.kind != "f":
                # Counts (a camera's whole numbers): the nearest one that the
                # type holds, as scipy gives it. They had the kink still.
                limits = np.iinfo(values.dtype)
                moved = np.clip(np.rint(moved), max(limits.min, -2**53), min(limits.max, 2**53)).astype(values.dtype)
            return moved
        return nd_shift(
            values,
            shift=shift_yx,
            order=spline_order,
            # ("wrap" of scipy leaves one row and column out at the border.)
            mode="grid-wrap" if mode == "wrap" else mode,
            cval=0.0 if is_mask else cval,
            prefilter=(spline_order > 1),
        )

    return np.asarray(resample_with_gaps(image, shifted, int(order)), dtype=image.dtype)


def _normalize_to_float32(image: np.ndarray) -> np.ndarray:
    arr = _sanitize_alignment_image(image)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val <= min_val:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - min_val) / (max_val - min_val)


def _ecc_motion_model(rotation: bool, scale: bool, skew: bool) -> tuple[int, str]:
    if skew or scale:
        return cv2.MOTION_AFFINE, WARP_MODEL_AFFINE
    if rotation:
        return cv2.MOTION_EUCLIDEAN, WARP_MODEL_EUCLIDEAN
    return cv2.MOTION_TRANSLATION, WARP_MODEL_TRANSLATION


def estimate_ecc_transform(
    reference: np.ndarray,
    moving: np.ndarray,
    roi: Optional[ROI] = None,
    allow_rotation: bool = False,
    allow_scale: bool = False,
    allow_skew: bool = False,
    max_iterations: int = 500,
    termination_eps: float = 1e-6,
    gaussian_filter_size: int = 5,
    prepared: Optional[dict] = None,
) -> tuple[np.ndarray, str, float]:
    roi = normalize_alignment_roi(roi, reference.shape)
    ref_roi = crop_to_roi(reference, roi)
    mov_roi = crop_to_roi(moving, roi)

    motion_type, warp_model_name = _ecc_motion_model(
        allow_rotation,
        allow_scale,
        allow_skew,
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(max_iterations),
        float(termination_eps),
    )

    # ECC refines a transform from where it starts. From no shift, a drift
    # of more than a few pixels could end in a wrong transform without an
    # error, so it starts from the translation that is measured on the
    # structure of the sample (and from no shift only if that start fails).
    starts = []
    found = None
    small = min(ref_roi.shape) < SMALLEST_REGION
    try:
        found = measured_shift(prepared or prepare_correlation_reference(reference, roi), moving, by_phase=True)
        # The matrix maps reference coordinates to the moving layer's: the
        # opposite of the shift that moves the layer onto the reference.
        starts.append((-float(found.shift[1]), -float(found.shift[0])))
    except ValueError:
        # Turned or scaled, it can match nowhere as it is.
        if motion_type == cv2.MOTION_TRANSLATION:
            raise
    if motion_type == cv2.MOTION_TRANSLATION and not small:
        # Nothing is left to refine: ECC would only be pulled by what is
        # still in the images of what stands still.
        full_warp = np.eye(3, dtype=np.float32)
        full_warp[:2, 2] = starts[0]
        return full_warp, warp_model_name + _doubt(found.error), abs(float(found.score))
    if small:
        ref_norm, mov_norm = _normalize_to_float32(ref_roi), _normalize_to_float32(mov_roi)
    else:
        reference, moving = turned_without_rays(reference, moving)
        ref_norm, mov_norm = _structure_pair(reference, moving, roi, found)
    if not starts or max(abs(value) for value in starts[0]) >= 0.5:
        starts.append((0.0, 0.0))

    failure: Exception | None = None
    for translate_x, translate_y in starts:
        if motion_type == cv2.MOTION_HOMOGRAPHY:
            start_warp = np.eye(3, dtype=np.float32)
        else:
            start_warp = np.eye(2, 3, dtype=np.float32)
        start_warp[0, 2] = translate_x
        start_warp[1, 2] = translate_y
        try:
            cc, warp_roi = cv2.findTransformECC(
                templateImage=ref_norm,
                inputImage=mov_norm,
                warpMatrix=start_warp,
                motionType=motion_type,
                criteria=criteria,
                inputMask=None,
                gaussFiltSize=int(gaussian_filter_size),
            )
            break
        except cv2.error as exc:
            failure = exc
    else:
        assert failure is not None
        raise failure
    if allow_scale and not allow_skew:
        # ECC fits a scale only with all the rest of an affine transform.
        rows, cols = ref_norm.shape
        warp_roi = _without_skew(
            warp_roi, (0.5 * (cols - 1), 0.5 * (rows - 1)), rotation=allow_rotation
        )

    full_warp = np.eye(3, dtype=np.float32)
    if warp_roi.shape == (2, 3):
        full_warp[:2, :] = warp_roi
    else:
        full_warp = warp_roi.astype(np.float32, copy=True)

    if roi is not None:
        x, y, _, _ = clip_roi_to_shape(roi, reference.shape)
        to_roi = np.array([[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]], dtype=np.float32)
        from_roi = np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]], dtype=np.float32)
        full_warp = from_roi @ full_warp @ to_roi

    if not small:
        refined = _refined(reference, moving, roi, full_warp, allow_rotation, allow_scale, allow_skew)
        if refined is None:
            raise ValueError("The images do not match where the registration ends.")
        full_warp, cc = refined
    elif motion_type == cv2.MOTION_TRANSLATION:
        warp_model_name += _doubt(small_region_error(reference, moving, _region_of(roi, reference.shape), -full_warp[1::-1, 2]))
    return full_warp.astype(np.float32), warp_model_name, float(cc)


def _refined(reference, moving, roi, matrix, rotation: bool, scale: bool, skew: bool) -> tuple[np.ndarray, float] | None:
    """:func:`~pyathina.shift_measurement.refined_transform` with the motion
    that a registration allows."""
    x, y, width, height = roi or (0, 0, int(reference.shape[1]), int(reference.shape[0]))
    found = refined_transform(
        reference, moving, (x, y, width, height), matrix, rotation=rotation, affine=scale or skew,
        tile=256 if min(width, height) >= 512 else None,
    )
    if found is not None and scale and not skew:
        # As ECC's: the scale of the whole affine transform.
        found[0][:2] = _without_skew(found[0][:2], (x + 0.5 * (width - 1), y + 0.5 * (height - 1)), rotation=rotation)
    return found


def _structure_pair(
    reference: np.ndarray, moving: np.ndarray, roi: Optional[ROI], found: Measured | None
) -> tuple[np.ndarray, np.ndarray]:
    """Two images as the structure of their sample, for a registration, freed
    of a background as smooth as the shift ``found`` allowed."""
    roi = roi or (0, 0, int(reference.shape[1]), int(reference.shape[0]))
    side = min(roi[2:])
    background = side / 8 if found is None else found.tile / 3
    if found is None or found.error > 0.15:  # (a smooth sample that is turned)
        background = max(background, side / 8)
    return tuple(structure(image, roi, min(2.0, side / 60), background)[0] for image in (reference, moving))


def _without_skew(warp: np.ndarray, centre, *, rotation: bool) -> np.ndarray:
    """The transform ``warp`` (2 x 3) without its skew, and without its
    rotation unless ``rotation``: the nearest one that turns and scales, or
    its scale alone, with the shift that takes the point ``centre`` (x, y) to
    where ``warp`` does (the least-squares one for points around it)."""
    warp = np.asarray(warp, dtype=np.float64)
    along = 0.5 * (warp[0, 0] + warp[1, 1])
    across = 0.5 * (warp[1, 0] - warp[0, 1])
    if not rotation:
        along, across = np.hypot(along, across), 0.0
    linear = np.array([[along, -across], [across, along]])
    centre = np.asarray(centre, dtype=np.float64)
    shift = warp[:, :2] @ centre + warp[:, 2] - linear @ centre
    return np.column_stack([linear, shift]).astype(np.float32)


def _rigid_transform(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """The rotation and translation (2 x 3, no scale) that best take the
    ``source`` points to the ``destination`` points in the least-squares
    sense (Kabsch)."""
    source = np.asarray(source, dtype=np.float64)
    destination = np.asarray(destination, dtype=np.float64)
    source_mean = source.mean(axis=0)
    destination_mean = destination.mean(axis=0)
    a = source - source_mean
    b = destination - destination_mean
    angle = np.arctan2(
        np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]),
        np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]),
    )
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    translation = destination_mean - rotation @ source_mean
    return np.column_stack([rotation, translation]).astype(np.float32)


def _uint8_feature_image(image: np.ndarray) -> np.ndarray:
    arr = _normalize_to_float32(image)
    return np.asarray(np.round(arr * 255.0), dtype=np.uint8)


def _features_in_common(
    ref_picture: np.ndarray, mov_picture: np.ndarray, *, step: int, fewest: int, weakest: int, max_features: int, keep_matches: int,
    ransac_reprojection_threshold: float, allow_rotation: bool, allow_scale: bool, allow_skew: bool,
) -> tuple[np.ndarray, str, float]:
    """The transform (2 x 3) between two pictures in 8 bits that most of
    their ORB features agree on, at least ``fewest``, its model and the share
    of the features. ``step``: pixels of the images to one of the pictures; ``weakest``: the
    contrast of a feature that counts."""
    detector = cv2.ORB_create(nfeatures=max(32, int(max_features)), fastThreshold=weakest)
    ref_keypoints, ref_descriptors = detector.detectAndCompute(ref_picture, None)
    mov_keypoints, mov_descriptors = detector.detectAndCompute(mov_picture, None)
    if (
        ref_descriptors is None
        or mov_descriptors is None
        or len(ref_keypoints) < 3
        or len(mov_keypoints) < 3
    ):
        raise ValueError("Not enough image features for feature registration.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(
        matcher.match(ref_descriptors, mov_descriptors),
        key=lambda match: match.distance,
    )[: max(3, int(keep_matches))]
    if len(matches) < 3:
        raise ValueError("Not enough feature matches for registration.")

    ref_points = np.float32(
        [ref_keypoints[match.queryIdx].pt for match in matches]
    )
    mov_points = np.float32(
        [mov_keypoints[match.trainIdx].pt for match in matches]
    )
    if step > 1:  # to the pixels of the images
        ref_points, mov_points = ((points + 0.5) * step - 0.5 for points in (ref_points, mov_points))
    if allow_skew:
        matrix_2x3, inliers = cv2.estimateAffine2D(
            ref_points,
            mov_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=float(ransac_reprojection_threshold),
        )
        model_name = WARP_MODEL_FEATURE_AFFINE
    elif allow_rotation or allow_scale:
        matrix_2x3, inliers = cv2.estimateAffinePartial2D(
            ref_points,
            mov_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=float(ransac_reprojection_threshold),
        )
        model_name = (
            WARP_MODEL_EUCLIDEAN
            if not allow_scale
            else WARP_MODEL_FEATURE_AFFINE
        )
        if matrix_2x3 is not None and inliers is not None:
            # OpenCV fits a rotation with a scale: where only one of them is
            # allowed, it and the shift are fitted to the same matches alone.
            chosen = np.asarray(inliers).reshape(-1).astype(bool)
            if np.count_nonzero(chosen) < 2:
                pass
            elif not allow_scale:
                matrix_2x3 = _rigid_transform(ref_points[chosen], mov_points[chosen])
            elif not allow_rotation:
                matrix_2x3 = _without_skew(
                    matrix_2x3, ref_points[chosen].mean(axis=0), rotation=False
                )
    else:
        deltas = mov_points - ref_points
        if len(deltas) < 3:
            raise ValueError("Not enough feature matches for translation.")
        # Many matches are wrong: the shift that most of them share.
        near = np.linalg.norm(deltas[:, None] - deltas[None], axis=2) <= float(ransac_reprojection_threshold)
        agreeing = near[int(np.argmax(near.sum(axis=1)))]
        shift_x, shift_y = np.median(deltas[agreeing], axis=0)
        matrix_2x3 = np.array(
            [[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]],
            dtype=np.float32,
        )
        inliers = agreeing.astype(np.uint8)[:, None]
        model_name = WARP_MODEL_TRANSLATION
    if matrix_2x3 is None:
        raise ValueError("Feature transform estimation failed.")
    inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0
    if inlier_count < fewest:
        raise ValueError("Too few features agree on one transform.")
    return matrix_2x3, model_name, float(inlier_count / max(1, len(matches)))


def estimate_feature_transform(
    reference: np.ndarray,
    moving: np.ndarray,
    roi: Optional[ROI] = None,
    allow_rotation: bool = True,
    allow_scale: bool = True,
    allow_skew: bool = False,
    max_features: int = 2000,
    keep_matches: int = 200,
    ransac_reprojection_threshold: float = 3.0,
    prepared: Optional[dict] = None,
) -> tuple[np.ndarray, str, float]:
    """Estimate an affine transform from local ORB features and RANSAC.

    The returned matrix follows the same convention as :func:`apply_warp`: it
    maps output/reference coordinates to source/moving coordinates.
    """
    roi = normalize_alignment_roi(roi, reference.shape)
    x_offset = y_offset = 0
    if roi is not None:
        x_offset, y_offset, _, _ = clip_roi_to_shape(roi, reference.shape)
    ref_roi = crop_to_roi(reference, roi)
    mov_roi = crop_to_roi(moving, roi)
    if min(ref_roi.shape) < 8 or min(mov_roi.shape) < 8:
        raise ValueError("Feature registration requires images at least 8 px wide.")

    options = {
        "max_features": max_features, "keep_matches": keep_matches,
        "ransac_reprojection_threshold": ransac_reprojection_threshold,
        "allow_rotation": allow_rotation, "allow_scale": allow_scale, "allow_skew": allow_skew,
    }
    small = min(ref_roi.shape) < SMALLEST_REGION
    if not small and (allow_rotation or allow_scale or allow_skew):
        reference, moving = turned_without_rays(reference, moving)
    try:
        if small:
            raise ValueError("Too small a region for its structure.")
        # The features of the sample: not the noise, the pixels of the camera
        # or the uneven light. (Weak corners are left, so more of them count.)
        step = 2 if min(ref_roi.shape) >= 600 else 1
        matrix_2x3, model_name, score = _features_in_common(
            *(_feature_picture(image, roi, step) for image in (reference, moving)), step=step, fewest=5, weakest=10, **options
        )
    except ValueError:
        matrix_2x3, model_name, score = _features_in_common(
            _uint8_feature_image(ref_roi), _uint8_feature_image(mov_roi), step=1, fewest=3, weakest=20, **options
        )

    full_warp = np.eye(3, dtype=np.float32)
    full_warp[:2, :] = np.asarray(matrix_2x3, dtype=np.float32)
    if roi is not None:
        to_roi = np.array(
            [
                [1.0, 0.0, -x_offset],
                [0.0, 1.0, -y_offset],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        from_roi = np.array(
            [
                [1.0, 0.0, x_offset],
                [0.0, 1.0, y_offset],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        full_warp = from_roi @ full_warp @ to_roi
    if small:
        if score < 0.1:  # of matches that are all chance, a few always agree
            raise ValueError("The feature matches do not agree on one transform.")
        if model_name == WARP_MODEL_TRANSLATION:
            model_name += _doubt(small_region_error(reference, moving, _region_of(roi, reference.shape), -full_warp[1::-1, 2]))
        return full_warp.astype(np.float32), model_name, score
    # The features give the place; the structure of the sample there gives
    # the transform to a part of a pixel, or shows that they are wrong.
    if model_name == WARP_MODEL_TRANSLATION:
        found = measured_shift(prepared or prepare_correlation_reference(reference, roi), moving, by_phase=True)
        if np.linalg.norm(found.shift[::-1] + full_warp[:2, 2]) > 2 * float(ransac_reprojection_threshold):
            raise ValueError("The features match at another place than the structure of the images.")
        full_warp[:2, 2] = -found.shift[::-1]
        model_name += _doubt(found.error)
    else:
        refined = _refined(reference, moving, roi, full_warp, allow_rotation, allow_scale, allow_skew)
        if refined is None:
            raise ValueError("The images do not match where their features do.")
        full_warp = refined[0]
    return full_warp.astype(np.float32), model_name, score


def _feature_picture(image: np.ndarray, roi: Optional[ROI], step: int) -> np.ndarray:
    """The structure of the sample in a region, ``step`` pixels taken as one,
    in 8 bits (a few pixels may be off the scale) for the search for features."""
    roi = roi or (0, 0, int(image.shape[1]), int(image.shape[0]))
    side = min(roi[2:])
    found, known = structure(image, roi, min(3.0, side / 120), min(60.0, side / 4))
    if step > 1:
        found = cv2.resize(found, (roi[2] // step, roi[3] // step), interpolation=cv2.INTER_AREA)
        known = known[: found.shape[0] * step : step, : found.shape[1] * step : step]
    low, high = np.percentile(found[known], (0.5, 99.5)) if known.any() else (0.0, 0.0)
    if not high > low:
        raise ValueError("Feature registration requires intensity variation.")
    return np.round(np.clip((found - low) / (high - low), 0.0, 1.0) * 255).astype(np.uint8)


def apply_warp(
    image: np.ndarray,
    warp_matrix: np.ndarray,
    mode: str = "nearest",
    cval: float = 0.0,
    order: int = 1,
) -> np.ndarray:
    """``image`` moved by a matrix (each output pixel comes from the input at
    matrix · position), interpolated linearly; with ``order`` 0 each pixel
    takes the value of the nearest one."""
    image_np = np.asarray(image)
    if mode == "nearest" and only_moves(warp_matrix):
        shift = _shift_from_transform(warp_matrix)
        if np.array_equal(shift, np.round(shift)):
            return _copied_by_whole_pixels(image_np, shift)
    if np.iscomplexobj(image_np):
        # The real and imaginary parts (OpenCV takes real images only).
        result = np.empty(image_np.shape, dtype=image_np.dtype)
        result.real = apply_warp(image_np.real.copy(), warp_matrix, mode=mode, cval=cval, order=order)
        result.imag = apply_warp(image_np.imag.copy(), warp_matrix, mode=mode, cval=0.0, order=order)
        return result
    if image_np.dtype.kind in "iu" and image_np.dtype not in (np.uint8, np.int16, np.uint16):
        # OpenCV warps no other whole numbers: as float64, rounded, as
        # apply_shift does.
        warped = apply_warp(image_np.astype(np.float64), warp_matrix, mode=mode, cval=cval, order=order)
        return np.rint(warped).astype(image_np.dtype)
    if image_np.dtype.kind == "f" and not np.isfinite(image_np).all():
        # OpenCV gives NaN beside a NaN even where it counts 0 times, so a
        # gap grew in a layer that was not moved at all.
        return np.asarray(resample_with_gaps(
            image_np,
            lambda values, _order, is_mask: apply_warp(
                values, warp_matrix, mode=mode, cval=0.0 if is_mask else cval, order=order
            ),
            min(int(order), 1),
        ), dtype=image_np.dtype)
    h, w = image_np.shape[:2]
    interpolation = cv2.INTER_LINEAR if order else cv2.INTER_NEAREST

    border_map = {
        "nearest": cv2.BORDER_REPLICATE,
        "constant": cv2.BORDER_CONSTANT,
        "reflect": cv2.BORDER_REFLECT,
        "mirror": cv2.BORDER_REFLECT_101,
        "wrap": cv2.BORDER_WRAP,
    }
    border_mode = border_map.get(mode, cv2.BORDER_REPLICATE)

    matrix = np.asarray(warp_matrix, dtype=np.float32)
    if matrix.shape == (3, 3):
        if np.allclose(matrix[2], np.array([0.0, 0.0, 1.0], dtype=np.float32)):
            warped = cv2.warpAffine(
                image_np,
                matrix[:2, :],
                (w, h),
                flags=interpolation | cv2.WARP_INVERSE_MAP,
                borderMode=border_mode,
                borderValue=float(cval),
            )
        else:
            warped = cv2.warpPerspective(
                image_np,
                matrix,
                (w, h),
                flags=interpolation | cv2.WARP_INVERSE_MAP,
                borderMode=border_mode,
                borderValue=float(cval),
            )
    elif matrix.shape == (2, 3):
        warped = cv2.warpAffine(
            image_np,
            matrix,
            (w, h),
            flags=interpolation | cv2.WARP_INVERSE_MAP,
            borderMode=border_mode,
            borderValue=float(cval),
        )
    else:
        raise ValueError("warp_matrix must have shape (2, 3) or (3, 3)")

    return np.asarray(warped, dtype=image_np.dtype)


def align_stack_phase_correlation(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    upsample_factor: int = 10,
    interpolation_order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)

    roi = normalize_alignment_roi(roi, stack.shape[1:])
    reference = stack[reference_index]
    aligned = np.empty_like(stack)
    shifts = np.zeros((n_images, 2), dtype=np.float64)
    transforms = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], n_images, axis=0)
    transform_models = [WARP_MODEL_TRANSLATION for _ in range(n_images)]

    for i in range(n_images):
        if i == reference_index:
            aligned[i], shifts[i], transforms[i], transform_models[i] = _identity_transform_result(stack[i])
        else:
            aligned[i], shifts[i], transforms[i], transform_models[i] = _align_single_image(
                reference,
                stack[i],
                roi=roi,
                method=ALIGNMENT_METHOD_PHASE,
                upsample_factor=upsample_factor,
                allow_rotation=False,
                allow_scale=False,
                allow_skew=False,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
            )

        if progress_callback is not None:
            progress_callback(i + 1, n_images)

    return aligned, shifts, transforms, transform_models


def align_stack_correlation(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    interpolation_order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)

    roi = normalize_alignment_roi(roi, stack.shape[1:])
    reference = stack[reference_index]
    try:
        prepared = prepare_correlation_reference(reference, roi)
    except Exception:
        prepared = None  # each layer then reports its own failure
    aligned = np.empty_like(stack)
    shifts = np.zeros((n_images, 2), dtype=np.float64)
    transforms = np.repeat(
        np.eye(3, dtype=np.float32)[None, :, :],
        n_images,
        axis=0,
    )
    transform_models = [WARP_MODEL_TRANSLATION for _ in range(n_images)]

    for i in range(n_images):
        if i == reference_index:
            aligned[i], shifts[i], transforms[i], transform_models[i] = (
                _identity_transform_result(stack[i])
            )
        else:
            aligned[i], shifts[i], transforms[i], transform_models[i] = (
                _align_single_image(
                    reference,
                    stack[i],
                    roi=roi,
                    method=ALIGNMENT_METHOD_CORRELATION,
                    upsample_factor=1,
                    allow_rotation=False,
                    allow_scale=False,
                    allow_skew=False,
                    interpolation_order=interpolation_order,
                    mode=mode,
                    cval=cval,
                    prepared=prepared,
                )
            )

        if progress_callback is not None:
            progress_callback(i + 1, n_images)

    return aligned, shifts, transforms, transform_models


def translation_transform_from_shift(shift_yx: Sequence[float]) -> np.ndarray:
    """The matrix of :func:`apply_shift` by ``shift_yx``, as
    :func:`apply_warp` reads it: each output pixel comes from the input at
    matrix · position, so the translation is the shift's opposite (the
    content moves by the shift)."""
    transform = np.eye(3, dtype=np.float32)
    transform[0, 2] = -float(shift_yx[1])
    transform[1, 2] = -float(shift_yx[0])
    return transform


def _shift_from_transform(transform: np.ndarray) -> np.ndarray:
    """The (dy, dx) shift a matrix of :func:`apply_warp` moves the content
    by: the opposite of its translation (exact for a translation)."""
    matrix = np.asarray(transform, dtype=np.float64)
    return np.array([-matrix[1, 2], -matrix[0, 2]], dtype=np.float64)


def only_moves(transform: np.ndarray) -> bool:
    """Whether a matrix of :func:`apply_warp` turns, scales and skews nothing."""
    matrix = np.asarray(transform)
    return np.array_equal(matrix[:2, :2], np.eye(2)) and (len(matrix) < 3 or np.array_equal(matrix[2], (0.0, 0.0, 1.0)))


# ------------------------------------------------------------ whole pixels
def nearest_pixel_shift(shift_yx) -> np.ndarray:
    """The whole pixels that ``shift_yx`` moves an image by when each pixel
    takes the value of the nearest one (order 0). Of two as near, the one
    that scipy and OpenCV take."""
    return np.ceil(np.asarray(shift_yx, dtype=np.float64) - 0.5) + 0.0


def nearest_pixel_corrections(shifts_yx, transforms, layers: Optional[Sequence[bool]] = None) -> tuple[np.ndarray, np.ndarray]:
    """The shifts and matrices that layers are really moved by when each pixel
    takes the nearest one's value: whole pixels. They are what Apply saved has
    to repeat; the parts of a pixel that did nothing here would add up with
    those of the next correction. A layer that is turned, scaled or skewed
    keeps its matrix, and so do those not of the ``layers`` (None: all are)."""
    shifts = np.array(shifts_yx, dtype=np.float64).reshape(-1, 2)
    matrices = np.array(transforms)
    for index, matrix in enumerate(matrices):
        if only_moves(matrix) and (layers is None or layers[index]):
            shifts[index] = nearest_pixel_shift(shifts[index])
            matrices[index] = translation_transform_from_shift(shifts[index])
    return shifts, matrices


def round_to_whole_pixels(shifts_yx) -> np.ndarray:
    """Shifts rounded to the nearest whole pixel, halves away from zero (as
    manual drift rounds): what drift correction's Whole pixels moves layers
    by."""
    values = np.asarray(shifts_yx, dtype=np.float64)
    return np.copysign(np.floor(np.abs(values) + 0.5), values) + 0.0


def whole_pixel_alignment(
    stack: np.ndarray,
    shifts_yx,
    *,
    models: Optional[Sequence[str]] = None,
    mode: str = "nearest",
    cval: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """``stack`` with each layer moved by its shift (dy, dx) rounded to
    whole pixels: values are copied, never interpolated, so every layer
    keeps its noise and sharpness (Igor athina's drift correction without
    sub-pixel shifts). Pixels without a value move with the rest.

    Returns what :func:`align_stack_to_reference` returns: the aligned
    stack, the shifts (rounded), their matrices and their models, so that
    Apply saved drift corrections moves layers by the same whole pixels. Of
    ``models``, those the shifts were measured with, the layers that could
    not be measured as asked keep theirs."""
    values = np.asarray(stack)
    shifts = round_to_whole_pixels(shifts_yx).reshape(values.shape[0], 2)
    aligned = np.empty_like(values)
    for index in range(values.shape[0]):
        aligned[index] = apply_shift(
            values[index], tuple(shifts[index]), order=0, mode=mode, cval=cval
        )
    transforms = np.stack(
        [translation_transform_from_shift(shift) for shift in shifts]
    ) if len(shifts) else np.zeros((0, 3, 3), dtype=np.float32)
    return aligned, shifts, transforms, [
        str(model) if "fallback" in str(model) or drift_uncertain(model) else WARP_MODEL_TRANSLATION
        for model in (models or [WARP_MODEL_TRANSLATION] * len(shifts))
    ]


def nearest_pixel_alignment(
    stack: np.ndarray,
    shifts_yx,
    transforms,
    *,
    mode: str = "nearest",
    cval: float = 0.0,
) -> np.ndarray:
    """``stack`` with each layer moved by its shift, or by its matrix where
    that turns it, every pixel taking the value of the nearest one: between the
    angles 179° and -179° lies 180°, not the 0° that their numbers give."""
    values = np.asarray(stack)
    aligned = np.empty_like(values)
    for index, matrix in enumerate(nearest_pixel_corrections(shifts_yx, transforms)[1]):
        aligned[index] = apply_warp(values[index], matrix, mode=mode, cval=cval, order=0)
    return aligned


def whole_pixel_shifts_from_transforms(transforms) -> np.ndarray:
    """The shifts of saved drift corrections rounded to whole pixels, for
    Apply saved with Whole pixels. ValueError when one turns, scales or
    skews its layer: that needs interpolation."""
    matrices = np.asarray(transforms, dtype=np.float64).reshape(-1, 3, 3)
    for index, matrix in enumerate(matrices):
        if not (
            np.allclose(matrix[:2, :2], np.eye(2), atol=1e-6)
            and np.allclose(matrix[2], (0.0, 0.0, 1.0), atol=1e-9)
        ):
            raise ValueError(
                f"The saved correction of layer {index} turns, scales or "
                "skews it, which needs interpolation. Untick Whole pixels "
                "to apply these corrections."
            )
    shifts = [_shift_from_transform(matrix) for matrix in matrices]
    return round_to_whole_pixels(np.reshape(shifts, (-1, 2)))


def _in_agreement(shifts: np.ndarray) -> np.ndarray:
    """Which of several shifts are not far off the others."""
    if len(shifts) >= 3:
        distances = np.linalg.norm(shifts - np.median(shifts, axis=0), axis=1)
        median_distance = float(np.median(distances))
        mad = float(np.median(np.abs(distances - median_distance)))
        inliers = distances <= median_distance + max(1.0, 3.0 * 1.4826 * mad)
        if np.count_nonzero(inliers) >= 2:
            return inliers
    return np.ones(len(shifts), dtype=bool)


def _common_shift(measurements: Sequence[Measured]) -> tuple[np.ndarray, int, int, float]:
    """The mean of what several regions measured, those far off left out, with
    the weights of their uncertainties (at least a tenth of a pixel, as an
    image is a little distorted); of how many, how many there were, and the
    uncertainty of the mean: more, where they disagree."""
    if not measurements:
        raise ValueError("No valid ROI drift measurements were available.")
    shifts = np.stack([one.shift for one in measurements])
    weights = np.array([1.0 / (one.error**2 + 0.1**2) for one in measurements])
    inliers = _in_agreement(shifts)
    shifts, weights = shifts[inliers], weights[inliers]
    shift = np.average(shifts, axis=0, weights=weights)
    apart = np.sum(weights @ (shifts - shift) ** 2) / 2 / max(len(shifts) - 1, 1)
    return shift, len(shifts), len(measurements), float(np.sqrt(max(apart, 1.0) / weights.sum()))


def _prepared_regions(reference: np.ndarray, rois: Sequence[ROI]) -> list[tuple[ROI, dict]]:
    """The regions of a reference that can be measured in."""
    prepared = []
    for roi in rois:
        try:
            prepared.append((roi, prepare_correlation_reference(reference, roi)))
        except ValueError:
            LOGGER.debug("Nothing to measure a drift by in ROI %s.", roi, exc_info=True)
    return prepared


def _estimate_shift_multi_roi(
    regions: Sequence[tuple[ROI, dict]],
    moving: np.ndarray,
    *,
    method: str,
    upsample_factor: Optional[int],
) -> tuple[np.ndarray, int, int, float]:
    """The shift that ``regions`` (:func:`_prepared_regions`) have in common,
    of how many of them, how many measured one, and its uncertainty."""
    by_phase = method == ALIGNMENT_METHOD_PHASE
    measurements = []
    for roi, prepared in regions:
        try:
            measurements.append(measured_shift(prepared, moving, by_phase=by_phase, thorough=len(regions) == 1))
        except Exception:
            LOGGER.debug(
                "Multi-ROI shift measurement failed for ROI %s.",
                roi,
                exc_info=True,
            )
    shift, inliers, count, error = _common_shift(measurements)
    if 2 * inliers < len(regions):  # chance, or what stands still, in a few of them
        raise ValueError("Most regions show no shift that can be trusted.")
    if len(regions) > 1 and "region" in regions[0][1] and not any(one.ridge for one in measurements):
        image = regions[0][1]["region"].image.values
        whole = regions[0][1].get("whole")
        if whole is None:
            whole = regions[0][1]["whole"] = Region.of(image, (0, 0, image.shape[1], image.shape[0]))
        if pulled(whole, moving, shift, error) and not _nearly(whole, moving, shift):
            error = max(error, 1.01 * UNCERTAIN)
    return _to_a_fraction(shift, upsample_factor) if by_phase else shift, inliers, count, error


def _nearly(region: Region, moving: np.ndarray, shift: np.ndarray) -> bool:
    """Whether a region gives this ``shift`` to a pixel."""
    try:
        return bool(np.linalg.norm(measure_shift(region, moving).shift - shift) < 1.0)
    except ValueError:
        return False


def _align_single_multi_roi_translation(
    regions: Sequence[tuple[ROI, dict]],
    moving: np.ndarray,
    *,
    method: str,
    upsample_factor: Optional[int],
    interpolation_order: int,
    mode: str,
    cval: float,
    keep: Optional[Callable[[Measured], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    try:
        shift, inlier_count, measurement_count, error = _estimate_shift_multi_roi(
            regions,
            moving,
            method=method,
            upsample_factor=upsample_factor,
        )
        if keep is not None:
            keep(Measured(np.asarray(shift, dtype=np.float64), 0.0, error, 0.0, 0, maybe_drawn=error > UNCERTAIN))
    except Exception:
        LOGGER.debug(
            "Multi-ROI drift estimate failed; using identity fallback.",
            exc_info=True,
        )
        return (
            np.asarray(moving).copy(),
            np.zeros(2, dtype=np.float64),
            np.eye(3, dtype=np.float32),
            WARP_MODEL_NOT_MEASURED,
        )

    aligned = apply_shift(
        moving,
        shift,
        order=interpolation_order,
        mode=mode,
        cval=cval,
    )
    transform = translation_transform_from_shift(shift)
    model = (
        f"multi_roi_{method}"
        f" ({inlier_count}/{measurement_count} ROI inliers){_doubt(error)}"
    )
    return aligned, shift, transform, model


def _normalize_alignment_rois(
    rois: Sequence[ROI],
    shape: Sequence[int],
) -> list[ROI]:
    normalized = [
        roi
        for roi in (normalize_alignment_roi(tuple(value), shape) for value in rois)
        if roi is not None
    ]
    if not normalized:
        raise ValueError("At least one valid ROI is required for multi-ROI alignment.")
    return normalized


def _align_stack_multi_roi_global(
    stack: np.ndarray,
    reference_index: int,
    rois: Sequence[ROI],
    *,
    method: str,
    upsample_factor: int,
    interpolation_order: int,
    mode: str,
    cval: float,
    num_workers: int,
    progress_callback: Optional[Callable[[int, int], None]],
    pairs: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)
    arr = np.asarray(stack)
    rois = _normalize_alignment_rois(rois, arr.shape[1:])
    regions = _prepared_regions(arr[reference_index], rois)
    aligned = np.empty_like(arr)
    shifts = np.zeros((n_images, 2), dtype=np.float64)
    transforms = np.repeat(
        np.eye(3, dtype=np.float32)[None, :, :],
        n_images,
        axis=0,
    )
    transform_models = [WARP_MODEL_TRANSLATION for _ in range(n_images)]

    (
        aligned[reference_index],
        shifts[reference_index],
        transforms[reference_index],
        transform_models[reference_index],
    ) = _identity_transform_result(arr[reference_index])
    done = 1
    if progress_callback is not None:
        progress_callback(done, n_images)
    if n_images == 1:
        return aligned, shifts, transforms, transform_models

    def align_index(index: int) -> tuple[int, np.ndarray, np.ndarray, str]:
        image, shift, transform, model = _align_single_multi_roi_translation(
            regions,
            arr[index],
            method=method,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            keep=lambda found: pairs.__setitem__((reference_index, index), found),
        )
        aligned[index] = np.asarray(image, dtype=arr.dtype)
        return index, shift, transform, model

    largest = max(rois, key=lambda roi: roi[2] * roi[3])
    with side_by_side(min(_useful_workers(num_workers, min(rois[0][2:])), n_images - 1), largest[2:]) as threads:
        futures = [
            threads.submit(align_index, index)
            for index in range(n_images)
            if index != reference_index
        ]
        for future in as_completed(futures):
            idx, shift, transform, model = future.result()
            shifts[idx] = np.asarray(shift, dtype=np.float64)
            transforms[idx] = np.asarray(transform, dtype=np.float32)
            transform_models[idx] = str(model)
            done += 1
            if progress_callback is not None:
                progress_callback(done, n_images)
    return aligned, shifts, transforms, transform_models


def _step_from_measured(
    align: Callable[[int], tuple],
    last: int,
    neighbour: int,
) -> tuple[np.ndarray, str, int]:
    """One step of a frame-to-frame alignment, ``align(base)`` of a layer on
    the layer ``base``: the last one that could be measured or, where that
    fails, the neighbour, as the last one (the reference, say) can be the
    blank one itself. Returns the step's matrix, its model and its base."""
    doubtful = None
    for base in dict.fromkeys((last, neighbour)):
        _aligned, _shift, transform, model = align(base)
        if _drift_certain(model):
            return transform, model, base
        if drift_measured(model) and doubtful is None:
            doubtful = transform, model, base
    return doubtful or (transform, model, last)


def _placed(steps: np.ndarray, upsample_factor: Optional[int]) -> tuple[np.ndarray, np.ndarray]:
    """The shift and the matrix of a layer from the product of the ``steps``
    up to it. The shift is rounded here, once: what each step of a slow drift
    loses would add up."""
    shift = _shift_from_transform(steps)
    if upsample_factor is None:
        return shift, steps
    shift = _to_a_fraction(shift, upsample_factor)
    return shift, translation_transform_from_shift(shift)


def _cumulative_model(step: str, base: str, *, turn_missing: bool = False) -> str:
    """The model of a layer moved by a step from another one with the model
    ``base``: where the place of that one is not known, or its turn
    (``turn_missing``), nor is its own."""
    doubt = _doubt(np.inf) if _drift_certain(step) and (turn_missing or not _drift_certain(base)) else ""
    return f"{step}{doubt} cumulative"


def _align_stack_multi_roi_cumulative(
    stack: np.ndarray,
    reference_index: int,
    align: Callable[[int, int], tuple],
    *,
    upsample_factor: Optional[int],
    interpolation_order: int,
    mode: str,
    cval: float,
    progress_callback: Optional[Callable[[int, int], None]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Each layer aligned to its neighbour by ``align(base, index)``, and the
    sum of the steps rounded to 1/``upsample_factor`` px (None: not)."""
    n_images = _validate_alignment_inputs(stack, reference_index)
    arr = np.asarray(stack)
    aligned = np.empty_like(arr)
    shifts = np.zeros((n_images, 2), dtype=np.float64)
    transforms = np.repeat(
        np.eye(3, dtype=np.float32)[None, :, :],
        n_images,
        axis=0,
    )
    transform_models = [WARP_MODEL_TRANSLATION for _ in range(n_images)]
    (
        aligned[reference_index],
        shifts[reference_index],
        transforms[reference_index],
        transform_models[reference_index],
    ) = _identity_transform_result(arr[reference_index])
    done = 1
    if progress_callback is not None:
        progress_callback(done, n_images)

    steps = transforms.copy()  # multiplied, as they were measured
    last = reference_index  # the last layer that was measured for certain
    for index in range(reference_index + 1, n_images):
        step_transform, step_model, base = _step_from_measured(
            lambda base: align(base, index),
            last,
            index - 1,
        )
        steps[index] = np.asarray(step_transform, dtype=np.float32) @ steps[base]
        if _drift_certain(step_model):
            last = index
        shifts[index], transforms[index] = _placed(steps[index], upsample_factor)
        transform_models[index] = _cumulative_model(step_model, transform_models[base])
        aligned[index] = apply_shift(
            arr[index],
            shifts[index],
            order=interpolation_order,
            mode=mode,
            cval=cval,
        )
        done += 1
        if progress_callback is not None:
            progress_callback(done, n_images)

    last = reference_index  # the last layer that was measured for certain
    for index in range(reference_index - 1, -1, -1):
        step_transform, step_model, base = _step_from_measured(
            lambda base: align(base, index),
            last,
            index + 1,
        )
        steps[index] = np.asarray(step_transform, dtype=np.float32) @ steps[base]
        if _drift_certain(step_model):
            last = index
        shifts[index], transforms[index] = _placed(steps[index], upsample_factor)
        transform_models[index] = _cumulative_model(step_model, transform_models[base])
        aligned[index] = apply_shift(
            arr[index],
            shifts[index],
            order=interpolation_order,
            mode=mode,
            cval=cval,
        )
        done += 1
        if progress_callback is not None:
            progress_callback(done, n_images)

    return aligned, shifts, transforms, transform_models


@with_one_matrix_thread
def align_stack_multi_roi_translation(
    stack: np.ndarray,
    rois: Sequence[ROI],
    reference_index: int = 0,
    method: str = ALIGNMENT_METHOD_CORRELATION,
    upsample_factor: int = 10,
    interpolation_order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    num_workers: int = 1,
    reference_mode: str = ALIGNMENT_REFERENCE_GLOBAL,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Align a stack by robustly combining translation estimates from ROIs.
    Complex values: estimated on their magnitude, their real and imaginary
    parts moved."""
    if np.iscomplexobj(stack):
        values = np.asarray(stack)
        _magnitude, shifts, transforms, models = align_stack_multi_roi_translation(
            np.abs(values),
            rois,
            reference_index=reference_index,
            method=method,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            num_workers=num_workers,
            reference_mode=reference_mode,
            progress_callback=progress_callback,
        )
        aligned = _apply_alignment_to_complex(
            values, shifts, transforms, models, reference_index=reference_index,
            shift_only=True, cumulative=False,
            interpolation_order=interpolation_order, mode=mode, cval=cval,
        )
        return aligned, shifts, transforms, models
    method_key = str(method).strip().casefold()
    if method_key not in (ALIGNMENT_METHOD_CORRELATION, ALIGNMENT_METHOD_PHASE):
        method_key = ALIGNMENT_METHOD_CORRELATION

    arr = np.asarray(stack)
    moving = {"interpolation_order": interpolation_order, "mode": mode, "cval": cval}
    by_steps = str(reference_mode).strip().casefold() == ALIGNMENT_REFERENCE_CUMULATIVE
    options = {"method": method_key, "upsample_factor": None if by_steps else upsample_factor, **moving}

    def aligner(regions: Sequence[ROI]) -> Callable[[int, int], tuple]:
        prepared: dict[int, list] = {}  # of the last base

        def align(base: int, index: int) -> tuple:
            if base not in prepared:
                prepared.clear()
                prepared[base] = _prepared_regions(arr[base], regions)
            return _align_single_multi_roi_translation(
                prepared[base], arr[index], **options,
                keep=lambda found: pairs.__setitem__((base, index), found),
            )

        return align

    def measured_on(base: int) -> Callable[[int], Measured]:
        regions = _prepared_regions(arr[base], _normalize_alignment_rois(rois, arr.shape[1:]))

        def measured(index: int) -> Measured:
            shift, _inliers, _count, error = _estimate_shift_multi_roi(
                regions, arr[index], method=method_key, upsample_factor=None
            )
            return Measured(shift, 0.0, error, 0.0, 0)

        return measured

    pairs: dict = {}
    small = len(rois) == 1 and min(_region_of(rois[0], arr.shape[1:])[2:]) < SMALLEST_REGION
    progress = _Progress(progress_callback, len(arr), pairs, checks=not small)
    in_regions = aligner(_normalize_alignment_rois(rois, arr.shape[1:]))
    in_whole = aligner([(0, 0, arr.shape[2], arr.shape[1])])

    def align_step(base: int, index: int) -> tuple:
        found = in_regions(base, index)
        if not _drift_certain(found[3]):
            whole = in_whole(base, index)
            if _drift_certain(whole[3]) or not drift_measured(found[3]):
                return whole
        return found

    def move(image: np.ndarray, matrix: np.ndarray, _model: str) -> np.ndarray:
        return apply_shift(image, _shift_from_transform(matrix), order=interpolation_order, mode=mode, cval=cval)

    checks = {
        "move": move, "small": small, "progress": progress,
        # (By the image's side, not a region's: the check looks at the whole image, too.)
        "num_workers": _useful_workers(num_workers, min(arr.shape[1:])),
        "upsample_factor": upsample_factor if method_key == ALIGNMENT_METHOD_PHASE else None,
    }
    if by_steps:
        result = _align_stack_multi_roi_cumulative(
            stack, reference_index, align_step, progress_callback=progress,
            upsample_factor=upsample_factor if method_key == ALIGNMENT_METHOD_PHASE else None, **moving
        )
        return _agreeing_with_neighbours(arr, reference_index, result, pairs, measured_on, **checks)
    result = _align_stack_multi_roi_global(
        stack, reference_index, rois, num_workers=num_workers, progress_callback=progress, pairs=pairs, **options
    )
    result = _aligned_another_way(
        arr, reference_index, result, in_regions, in_whole=in_whole,
        small=small,
        move=move,
        num_workers=num_workers,
        progress_callback=progress,
    )
    return _agreeing_with_neighbours(arr, reference_index, result, pairs, measured_on, **checks)


def _aligned_another_way(
    stack: np.ndarray,
    reference_index: int,
    result: tuple[np.ndarray, np.ndarray, np.ndarray, list[str]],
    align: Callable[[int, int], tuple],
    *,
    move: Callable[[np.ndarray, np.ndarray, str], np.ndarray],
    in_whole: Optional[Callable[[int, int], tuple]] = None,
    small: bool = False,
    num_workers: int = 1,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """The ``result`` of an alignment to one layer, with the layers that could
    not be measured on it, or not for certain, aligned another way: ``in_whole``, by the whole
    image instead of regions of it; then on the nearest layer that was
    measured, as the contrast of a layer can fade or change with the energy
    until it is like the reference's no more. ``align(base, index)`` aligns
    the layer ``index`` to the layer ``base``, ``move`` moves a layer by the
    matrix that this makes. In a ``small`` region an uncertain layer stays so:
    another one, as small a part of the sample, only adds its own error."""
    aligned, shifts, transforms, models = result

    def away(index: int) -> int:
        return abs(index - reference_index)

    def still() -> None:  # at the end of the bar, but Cancel is heard
        if progress_callback is not None:
            progress_callback(len(models), len(models))

    enough = drift_measured if small else _drift_certain
    missing = sorted((index for index in range(len(models)) if not enough(models[index])), key=away)
    if missing and in_whole is not None:
        in_whole(reference_index, missing[0])  # what is worked out of the reference, once
        with side_by_side(_useful_workers(num_workers, min(stack.shape[1:])), stack.shape[1:]) as threads:
            for index, found in zip(missing, threads.map(lambda index: in_whole(reference_index, index), missing)):
                still()
                if drift_measured(found[3]) and not (drift_uncertain(found[3]) and drift_measured(models[index])):
                    aligned[index], shifts[index], transforms[index], models[index] = found
    with one_matrix_thread(), _single_threaded_opencv():
        for index in missing:
            still()
            good = [other for other in range(len(models)) if _drift_certain(models[other]) and other != reference_index]
            if _drift_certain(models[index]) or not good:
                continue
            base = min(good, key=lambda other: (abs(other - index), away(other)))
            _image, _shift, step, model = align(base, index)
            if drift_measured(model) and not (drift_uncertain(model) and drift_measured(models[index])):
                transforms[index] = np.asarray(step, dtype=np.float32) @ transforms[base]
                shifts[index] = _shift_from_transform(transforms[index])
                models[index] = f"{model} through layer {base}"
                aligned[index] = move(stack[index], transforms[index], model)
    return result


# Pixels: a layer moves to where its neighbours tell only when that is so far
# from where it was; stacks whose layers are all as well known as the second
# are not measured again. A layer is told uncertain when more than three
# standard deviations are UNCERTAIN.
_APART, _WELL_KNOWN = 0.3, 0.1


def _well_known(pairs: dict) -> bool:
    """Whether all pairs of layers were measured so well that none is checked."""
    return all(one is not None and one.error <= _WELL_KNOWN for one in list(pairs.values()))


class _Progress:
    """How far an alignment is, told as so many of its ``layers``. Called with
    the layers done and their number, as a progress_callback; ``steps`` more
    measurements of a layer may follow. As soon as a layer is not well known
    there is room for the check against the neighbours, too (``checks``: it
    may be made): the bar moves in it, and never goes back."""

    def __init__(
        self, callback: Optional[Callable[[int, int], None]], layers: int, pairs: dict, *, checks: bool, steps: int = 0
    ) -> None:
        self.callback, self.layers, self.pairs, self.steps = callback, layers, pairs, steps
        self.checks, self.room, self.share = checks and layers >= 3, 0, 0.0  # the room for them, and what was told

    def __call__(self, done: int, total: int) -> None:
        missing = not self.steps and len(self.pairs) < done - 1  # one could not be measured
        self._left(total - done + self.steps, None, not missing and _well_known(self.pairs))

    def steps_left(self, count: int, found: dict) -> None:
        self._left(count, None, _well_known(found))

    def checks_left(self, count: int, _found: Optional[dict] = None) -> None:
        self._left(0, count, False)

    def end(self) -> None:
        """Nothing was to be checked."""
        if self.share < 1:
            self.checks_left(0)

    def _left(self, steps: int, checks: Optional[int], well_known: bool) -> None:
        if self.callback is None:
            return
        if self.checks and not well_known:
            self.room = 2 * self.layers
        total = self.layers + self.steps + self.room
        done = total - steps - (self.room if checks is None else min(checks, self.room))
        self.share = max(self.share, done / total)
        self.callback(int(self.share * self.layers + 1e-9), self.layers)


def _pairs_measured(
    measured_on: Callable[[int], Callable[[int], Measured]],
    wanted: dict[int, list[int]],
    workers: int,
    shape: Sequence[int],
    left: Callable[[int, dict], None],
) -> dict[tuple[int, int], Measured]:
    """(base, layer) -> what ``measured_on(base)(layer)`` found, for the
    layers ``wanted`` of each base; without those that raise ValueError. Side
    by side, and ``left`` hears after each how many are left, and what was
    found (None: nothing). The first layer
    of a base goes ahead of its others: what is worked out of the base for it
    serves them too."""

    def measure(base: int, index: int, measured) -> tuple:
        try:
            measured = measured or measured_on(base)
            return measured, measured(index)
        except ValueError:
            return measured, None

    pairs = [(base, index) for base, layers in wanted.items() for index in layers]
    found: dict = {}
    ready = deque((base, layers[0], None) for base, layers in wanted.items() if layers)
    running: dict = {}
    left(len(pairs), found)
    with side_by_side(max(1, min(workers, len(pairs))), shape) as threads:
        while ready or running:
            while ready and len(running) < workers:
                one = ready.popleft()
                running[threads.submit(measure, *one)] = one
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                base, index, before = running.pop(future)
                measured, found[base, index] = future.result()
                if measured is None:  # nothing to measure by in this base
                    found.update({(base, other): None for other in wanted[base]})
                elif before is None:  # (next, so that no base is kept for long)
                    ready.extendleft((base, other, measured) for other in reversed(wanted[base][1:]))
                left(len(pairs) - len(found), found)
    return {pair: found[pair] for pair in pairs if found[pair] is not None}


def _agreeing_with_neighbours(
    stack: np.ndarray,
    reference_index: int,
    result: tuple[np.ndarray, np.ndarray, np.ndarray, list[str]],
    pairs: dict[tuple[int, int], Measured],
    measured_on: Callable[[int], Callable[[int], Measured]],
    *,
    move: Callable[[np.ndarray, np.ndarray, str], np.ndarray],
    small: bool,
    upsample_factor: Optional[int],
    num_workers: int,
    progress: _Progress,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """The ``result`` of an alignment by shifts, each layer checked against
    those beside it. At an absorption edge a layer can match the reference, or
    the one before it, at a wrong place, and as well as at the right one. So
    every layer is measured on the reference and on the two before it
    (``pairs``: what is known already; ``measured_on(base)(layer)``), and one
    that does not fit the others goes where all of them agree best
    (:func:`~pyathina.shift_measurement.shifts_in_agreement`), or is told
    uncertain where they do not agree. Not where a pattern as strong as the
    sample stands still: it draws small steps to none, and those agree."""
    aligned, shifts, transforms, models = result
    layers = len(models)
    if small or layers < 3 or all(_drift_certain(model) for model in models) and _well_known(pairs):
        progress.end()
        return result
    wanted: dict[int, list[int]] = {}
    for base, index in (
        *((reference_index, index) for index in range(layers) if index != reference_index),
        *((index - away, index) for away in (1, 2) for index in range(away, layers)),
    ):
        if (base, index) not in pairs and (index, base) not in pairs and index not in wanted.get(base, ()):
            if base == reference_index or index != reference_index:
                wanted.setdefault(base, []).append(index)
    pairs = {**pairs, **_pairs_measured(
        measured_on, wanted, num_workers, stack.shape[1:], progress.checks_left
    )}
    if any(one.beside_still for one in pairs.values()):
        return result
    best, errors = shifts_in_agreement(pairs, layers, reference_index)
    for index in range(layers):
        if index == reference_index or not np.isfinite(errors[index]):
            continue
        onto = pairs.get((reference_index, index))
        model, doubt = models[index], errors[index] > 0.3 * UNCERTAIN or onto is not None and onto.maybe_drawn
        apart = np.linalg.norm(best[index] - shifts[index]) > _APART
        if not drift_measured(model) or apart and not (doubt and _drift_certain(model)):
            shift = best[index] if upsample_factor is None else _to_a_fraction(best[index], upsample_factor)
            shifts[index], transforms[index] = shift, translation_transform_from_shift(shift)
            model = f"{WARP_MODEL_TRANSLATION} with its neighbours"
            aligned[index] = move(stack[index], transforms[index], model)
        model = model.replace(_doubt(np.inf), "")
        models[index] = f"{model}{_doubt(np.inf)}" if doubt else model
    return result


def _align_stack_cumulative(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    method: str = ALIGNMENT_METHOD_PHASE,
    upsample_factor: int = 10,
    interpolation_order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    allow_rotation: bool = False,
    allow_scale: bool = False,
    allow_skew: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    pairs: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    pairs = {} if pairs is None else pairs  # as in _align_stack_parallel
    n_images = _validate_alignment_inputs(stack, reference_index)
    roi = normalize_alignment_roi(roi, stack.shape[1:])
    arr = np.asarray(stack)
    aligned = np.empty_like(arr)
    transforms = np.repeat(
        np.eye(3, dtype=np.float32)[None, :, :],
        n_images,
        axis=0,
    )
    shifts = np.zeros((n_images, 2), dtype=np.float64)
    transform_models = [WARP_MODEL_TRANSLATION for _ in range(n_images)]

    aligned[reference_index] = arr[reference_index]
    done = 1
    if progress_callback is not None:
        progress_callback(done, n_images)

    if method != ALIGNMENT_METHOD_PHASE:
        upsample_factor = None
    turns = method in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE) and (allow_rotation or allow_scale or allow_skew)

    def turn_missing(model: str) -> bool:
        """Whether a layer was only shifted, though it may be turned: the
        next ones, measured on it, would miss its turn too."""
        return turns and drift_by_phase_correlation(model)

    steps = transforms.copy()  # multiplied, as they were measured
    last = reference_index  # the last layer that was measured for certain, with its turn
    for index in range(reference_index + 1, n_images):
        step_transform, step_model, base = _step_from_measured(
            lambda base: _align_single_image(
                arr[base],
                arr[index],
                roi=roi,
                method=method,
                upsample_factor=None,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
                keep=lambda found: pairs.__setitem__((base, index), found),
            ),
            last,
            index - 1,
        )
        steps[index] = np.asarray(step_transform, dtype=np.float32) @ steps[base]
        if _drift_certain(step_model) and not turn_missing(step_model):
            last = index
        shifts[index], transforms[index] = _placed(steps[index], upsample_factor)
        transform_models[index] = _cumulative_model(
            step_model, transform_models[base], turn_missing=turn_missing(transform_models[base])
        )
        if method in (ALIGNMENT_METHOD_PHASE, ALIGNMENT_METHOD_CORRELATION):
            aligned[index] = apply_shift(
                arr[index],
                shifts[index],
                order=interpolation_order,
                mode=mode,
                cval=cval,
            )
        else:
            aligned[index] = apply_warp(
                arr[index],
                transforms[index],
                mode=mode,
                cval=cval,
            )
        done += 1
        if progress_callback is not None:
            progress_callback(done, n_images)

    last = reference_index  # the last layer that was measured for certain, with its turn
    for index in range(reference_index - 1, -1, -1):
        step_transform, step_model, base = _step_from_measured(
            lambda base: _align_single_image(
                arr[base],
                arr[index],
                roi=roi,
                method=method,
                upsample_factor=None,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
                keep=lambda found: pairs.__setitem__((base, index), found),
            ),
            last,
            index + 1,
        )
        steps[index] = np.asarray(step_transform, dtype=np.float32) @ steps[base]
        if _drift_certain(step_model) and not turn_missing(step_model):
            last = index
        shifts[index], transforms[index] = _placed(steps[index], upsample_factor)
        transform_models[index] = _cumulative_model(
            step_model, transform_models[base], turn_missing=turn_missing(transform_models[base])
        )
        if method in (ALIGNMENT_METHOD_PHASE, ALIGNMENT_METHOD_CORRELATION):
            aligned[index] = apply_shift(
                arr[index],
                shifts[index],
                order=interpolation_order,
                mode=mode,
                cval=cval,
            )
        else:
            aligned[index] = apply_warp(
                arr[index],
                transforms[index],
                mode=mode,
                cval=cval,
            )
        done += 1
        if progress_callback is not None:
            progress_callback(done, n_images)

    return aligned, shifts, transforms, transform_models


def _apply_alignment_to_complex(
    stack: np.ndarray,
    shifts: np.ndarray,
    transforms: np.ndarray,
    models: Sequence[str],
    *,
    reference_index: int,
    shift_only: bool,
    cumulative: bool,
    interpolation_order: int,
    mode: str,
    cval: float,
) -> np.ndarray:
    """Complex layers moved as an alignment moved their magnitude, each the
    way the alignment moves a layer: by its shift (:func:`apply_shift`) for
    phase and plain correlation, the multi-ROI translation, and the
    translation fallbacks of registration; by its matrix (:func:`apply_warp`)
    for image and feature registration. A layer left in place (the
    reference, a failed estimate: no shift) is copied as it is."""
    values = np.asarray(stack)
    aligned = np.empty_like(values)
    for index in range(values.shape[0]):
        shift = np.asarray(shifts[index], dtype=np.float64)
        matrix = np.asarray(transforms[index], dtype=np.float32)
        model = str(models[index])
        use_shift = shift_only or (not cumulative and _only_shifted("", model, matrix))
        if index == int(reference_index) or (use_shift and not np.any(shift)):
            aligned[index] = values[index]
        elif use_shift:
            aligned[index] = apply_shift(
                values[index], shift, order=interpolation_order, mode=mode, cval=cval
            )
        else:
            aligned[index] = apply_warp(values[index], matrix, mode=mode, cval=cval)
    return aligned


@with_one_matrix_thread
def align_stack_to_reference(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    method: str = ALIGNMENT_METHOD_PHASE,
    upsample_factor: int = 10,
    interpolation_order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    allow_rotation: bool = False,
    allow_scale: bool = False,
    allow_skew: bool = False,
    num_workers: int = 1,
    reference_mode: str = ALIGNMENT_REFERENCE_GLOBAL,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Align a stack to a reference frame using correlation or ECC registration.

    The ROI is used only to estimate the transform. The resulting shift/affine parameters are
    then applied to the full image.

    Returns the aligned stack and, per layer, its shift (dy, dx: what the
    layer's content was moved by, as :func:`apply_shift` takes it, for every
    method), its matrix (as :func:`apply_warp` takes it, so
    ``apply_warp(layer, matrix)`` corrects the layer again, as Apply saved
    drift correction does) and the name of its model.

    Complex values: the drift is estimated on their magnitude, then their
    real and imaginary parts are moved (never the magnitude and phase).
    """
    reference_mode_key = str(reference_mode).strip().casefold()
    if np.iscomplexobj(stack):
        values = np.asarray(stack)
        _magnitude, shifts, transforms, models = align_stack_to_reference(
            np.abs(values),
            reference_index=reference_index,
            roi=roi,
            method=method,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            allow_rotation=allow_rotation,
            allow_scale=allow_scale,
            allow_skew=allow_skew,
            num_workers=num_workers,
            reference_mode=reference_mode,
            progress_callback=progress_callback,
        )
        aligned = _apply_alignment_to_complex(
            values, shifts, transforms, models,
            reference_index=reference_index,
            shift_only=str(method).strip().casefold()
            in (ALIGNMENT_METHOD_PHASE, ALIGNMENT_METHOD_CORRELATION),
            cumulative=reference_mode_key == ALIGNMENT_REFERENCE_CUMULATIVE,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
        )
        return aligned, shifts, transforms, models
    allowed = {"allow_rotation": allow_rotation, "allow_scale": allow_scale, "allow_skew": allow_skew}
    region = _region_of(normalize_alignment_roi(roi, np.shape(stack)[1:]), np.shape(stack)[1:])
    small = min(region[2:]) < SMALLEST_REGION
    registers = method in (ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE)
    pairs: dict = {}

    def move(image: np.ndarray, matrix: np.ndarray, model: str) -> np.ndarray:
        if _only_shifted(method, model, matrix):
            return apply_shift(image, _shift_from_transform(matrix), order=interpolation_order, mode=mode, cval=cval)
        return apply_warp(image, matrix, mode=mode, cval=cval)

    def measured_on(base: int) -> Callable[[int], Measured]:
        prepared = prepare_correlation_reference(np.asarray(stack[base]), roi)
        return lambda index: measured_shift(prepared, np.asarray(stack[index]), by_phase=method == ALIGNMENT_METHOD_PHASE)

    turns = registers and any(allowed.values())  # (a turn is not told by the shifts)
    checks = not small and not turns and len(stack) >= 3
    # (A registration tells no error of its own: that is measured after it.)
    workers = _useful_workers(num_workers, min(region[2:]))
    progress = _Progress(progress_callback, len(stack), pairs, checks=checks, steps=len(stack) - 1 if registers and checks else 0)

    def checked(result: tuple, base_of: Callable[[int], int]) -> tuple:
        if turns:
            return result
        if registers and checks:
            steps: dict[int, list[int]] = {}
            for index in others:
                steps.setdefault(base_of(index), []).append(index)
            pairs.update(_pairs_measured(measured_on, steps, workers, region[2:], progress.steps_left))
        return _agreeing_with_neighbours(
            np.asarray(stack), reference_index, result, pairs, measured_on, move=move, small=small, num_workers=workers,
            upsample_factor=upsample_factor if method == ALIGNMENT_METHOD_PHASE else None, progress=progress,
        )

    others = [index for index in range(len(stack)) if index != reference_index]
    if reference_mode_key == ALIGNMENT_REFERENCE_CUMULATIVE:
        return checked(_align_stack_cumulative(
            stack,
            reference_index=reference_index,
            roi=roi,
            method=method,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            allow_rotation=allow_rotation,
            allow_scale=allow_scale,
            allow_skew=allow_skew,
            progress_callback=progress,
            pairs=pairs,
        ), lambda index: index - 1 if index > reference_index else index + 1)

    options = {"upsample_factor": upsample_factor, "interpolation_order": interpolation_order, "mode": mode, "cval": cval}
    result = _align_stack_parallel(
        stack,
        reference_index=reference_index,
        roi=roi,
        method=method,
        num_workers=int(num_workers),
        progress_callback=progress,
        pairs=pairs,
        **options,
        **allowed,
    )

    def align(base: int, index: int) -> tuple:
        return _align_single_image(np.asarray(stack[base]), np.asarray(stack[index]), roi=roi, method=method, **options, **allowed)

    return checked(_aligned_another_way(
        np.asarray(stack), reference_index, result, align, move=move, progress_callback=progress,
        small=small,
    ), lambda _index: reference_index)


def _only_shifted(method: str, model: str, matrix: np.ndarray) -> bool:
    """Whether a layer is moved by its shift (:func:`apply_shift`): with phase
    and plain correlation, and where a registration fell back to one."""
    return method in (ALIGNMENT_METHOD_PHASE, ALIGNMENT_METHOD_CORRELATION) or (
        "fallback]" in model and np.array_equal(np.asarray(matrix)[:2, :2], np.eye(2))
    )


def average_stack(stack: np.ndarray) -> np.ndarray:
    if stack.ndim != 3:
        raise ValueError("stack must have shape (n_images, ny, nx)")
    return np.mean(stack, axis=0)


def roi_integrated_signal(stack: np.ndarray, roi: ROI) -> np.ndarray:
    """Return the summed ROI intensity for each layer in a stack.

    This is a sum over the in-plane ROI pixels (y, x) for every z layer, not a
    mean. Pixels outside the image contribute zero. If the ROI lies fully
    outside the image bounds, this returns an all-zero z-profile instead of
    sampling the nearest edge pixel.
    """
    if stack.ndim != 3:
        raise ValueError("stack must have shape (n_images, ny, nx)")

    x, y, w, h = clip_roi_to_shape(roi, stack.shape[1:])
    if w <= 0 or h <= 0:
        return np.zeros(stack.shape[0], dtype=np.float64)

    roi_view = stack[:, y:y + h, x:x + w]
    return np.sum(roi_view, axis=(1, 2), dtype=np.float64)


def roi_mean_signal(stack: np.ndarray, roi: ROI) -> np.ndarray:
    """Return the arithmetic mean in the ROI for each layer in a stack.

    This is the mean of all selected pixel values, independent of whether the
    underlying data represent gray levels, intensity, or another quantity.
    Pixels outside the image are ignored by clipping the ROI to the valid image
    area. If the ROI lies fully outside the image bounds, this returns an
    all-zero z-profile.
    """
    if stack.ndim != 3:
        raise ValueError("stack must have shape (n_images, ny, nx)")

    x, y, w, h = clip_roi_to_shape(roi, stack.shape[1:])
    if w <= 0 or h <= 0:
        return np.zeros(stack.shape[0], dtype=np.float64)

    roi_view = np.asarray(stack[:, y:y + h, x:x + w], dtype=np.float64)
    return np.mean(roi_view, axis=(1, 2), dtype=np.float64)


def average_stack_in_roi(stack: np.ndarray, roi: ROI) -> np.ndarray:
    cropped = crop_to_roi(stack[0], roi)
    x, y, w, h = clip_roi_to_shape(roi, stack.shape[1:])
    if cropped.size == 0:
        raise ValueError("ROI is empty")
    return np.mean(stack[:, y:y + h, x:x + w], axis=0)



def _mean_angle(angles: np.ndarray, period: float) -> np.ndarray:
    """The circular mean of each column of angles that repeat after
    ``period``, NaN left out, as binning a map of angles has it
    (image_operations.circular_block_mean): 179° and -179° give 180°. From 0
    to ``period`` when no angle is negative, else half of it to each side of
    0; NaN where there is no angle, or where they cancel."""
    valid = np.isfinite(angles)
    turns = np.where(valid, angles, 0.0) / period
    direction = np.where(valid, np.exp(2j * np.pi * turns), 0.0).sum(axis=0)
    mean = np.angle(direction) / (2.0 * np.pi)
    if turns.min() >= 0.0:
        mean = np.where(mean < -1e-9, mean + 1.0, mean)
    none = np.abs(direction) <= NO_DIRECTION * valid.sum(axis=0)
    return np.where(none, np.nan, period * mean)


# The most samples along a line, more than any image has pixels from corner to
# corner.
MAX_LINE_SAMPLES = 100_000


def line_profile_from_image(
    image: np.ndarray,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    width_px: int = 1,
    interpolation_order: int = 1,
    samples: LineSamples | None = None,
    period: float | None = None,
    falling: tuple[bool, bool] = (False, False),
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a line profile from an image, optionally averaged across a perpendicular width.

    ``samples`` says where along the line, in pixels, when that is not evenly
    (an uneven axis, see ImageStack.line_samples_px). ``period`` is that of a
    map of angles (image_operations.angle_period): its samples take the
    nearest pixel's angle, as resampling it does, and the width their circular
    mean, since 179° and -179° are 2° apart. Halfway between two pixels that
    is the one at the greater coordinate, so that an image stored from high to
    low (``falling``: x, y) gives the same profile.

    A complex pixel has a value when both its parts have one.
    """
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError("image must be 2D")

    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])
    width_px = max(1, int(width_px))

    dx = x1 - x0
    dy = y1 - y0
    length = float(np.hypot(dx, dy))
    # One sample per pixel. The end points come from the screen: a line of 8
    # pixels measured 8.000000000000002 in windows of some sizes, and had 10
    # samples there in place of 9. A line drawn in a view zoomed far out can
    # be 1e9 pixels long, nearly all of it outside the image: one per pixel
    # took all the memory.
    n_samples = int(min(max(np.ceil(length - PIXEL_ROUNDING), 1.0) + 1.0, MAX_LINE_SAMPLES))

    xs = np.linspace(x0, x1, n_samples, dtype=np.float64)
    ys = np.linspace(y0, y1, n_samples, dtype=np.float64)

    rows, cols = arr.shape
    dtype = working_dtype(arr.dtype)
    missing = no_value(dtype)
    order = int(interpolation_order) if period is None else 0

    def nearest(places, falls: bool):
        """The pixels nearest to ``places``. (Up to rounding: a line drawn
        from its other end took the other of two.)"""
        return np.ceil(places - 0.5 - PIXEL_ROUNDING) if falls else np.floor(places + 0.5 + PIXEL_ROUNDING)

    def on_image(x, y):
        # The image covers its pixels, which reach half a pixel past the
        # centres of the first and last ones.
        reach = 0.5 + PIXEL_ROUNDING
        return (x >= -reach) & (x <= cols - 1 + reach) & (y >= -reach) & (y <= rows - 1 + reach)

    if length <= 1e-12:
        distances = np.zeros(n_samples, dtype=np.float64)
        if on_image(x0, y0):
            xi = min(max(int(nearest(x0, falling[0])), 0), cols - 1)
            yi = min(max(int(nearest(y0, falling[1])), 0), rows - 1)
            value = arr[yi, xi] if np.isfinite(arr[yi, xi]) else missing
        else:
            value = missing
        profile = np.full(n_samples, value, dtype=dtype)
        return distances, profile

    distances = np.linspace(0.0, length, n_samples, dtype=np.float64)
    perp_x, perp_y = np.full(n_samples, -dy / length), np.full(n_samples, dx / length)
    if samples is not None:
        xs, ys, perp_x, perp_y, distances = samples
        n_samples = xs.size

    offsets = np.linspace(-(width_px - 1) / 2.0, (width_px - 1) / 2.0, width_px, dtype=np.float64)

    def around(places: np.ndarray, size: int) -> slice:
        """The rows or columns that samples at ``places`` read."""
        low = int(min(max(places.min(), 0), size - 1))
        return slice(low, int(min(max(places.max() + 2, low + 1), size)))

    # A sample on the image takes the value the image shows there (its edge
    # pixels reach to its border); one beyond the image, or one that takes in
    # a pixel without a value, is no data and is left out of the mean across
    # the width. Zeros used to be averaged in, which lowered a band along an
    # edge and the ends of a line drawn to it.
    total = np.zeros(n_samples, dtype=dtype)
    count = np.zeros(n_samples, dtype=np.float64)
    lines = np.full((width_px, n_samples), np.nan) if period is not None and width_px > 1 else None
    # A piece of the line at a time, from the part of the image around it: to
    # take each whole layer as float64 was nearly all the time of a plane
    # profile. (A spline goes by all pixels.)
    piece = 256 if order <= 1 else n_samples
    for start in range(0, n_samples, piece):
        here = slice(start, start + piece)
        x_coords = xs[here] + perp_x[here] * offsets[:, None]
        y_coords = ys[here] + perp_y[here] * offsets[:, None]
        inside = on_image(x_coords, y_coords)
        # At a corner of the image all pixels of an even width can lie beside
        # it where the line itself does not: there the pixel under the line.
        beside = ~inside.any(axis=0)
        x_coords[:, beside], y_coords[:, beside] = xs[here][beside], ys[here][beside]
        inside[:, beside] = on_image(xs[here][beside], ys[here][beside])
        if not inside.any():
            continue
        if order == 0:
            x_coords, y_coords = nearest(x_coords, falling[0]), nearest(y_coords, falling[1])
        if order <= 1:
            across, up = around(x_coords, cols), around(y_coords, rows)
        else:
            across, up = slice(0, cols), slice(0, rows)
        part = np.asarray(arr[up, across], dtype=dtype)
        places = [y_coords - up.start, x_coords - across.start]
        # Pixels without a value (NaN), replaced to interpolate: NaN at weight
        # 0 is NaN, so one made the samples on the pixels beside it empty too.
        empty = ~np.isfinite(part)
        if empty.any():
            part = np.where(empty, 0.0, part) if order <= 1 else nearest_fill(part, empty)
            weight = map_coordinates(empty.astype(np.float64), places, order=min(order, 1), mode="nearest")
            inside &= weight <= _GAP_WEIGHT
        values = map_coordinates(part, places, order=order, mode="nearest")
        total[here] = np.where(inside, values, 0.0).sum(axis=0)
        count[here] = inside.sum(axis=0)
        if lines is not None:
            lines[:, here] = np.where(inside, values, np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(count > 0, total / np.maximum(count, 1.0), missing)
    if lines is not None:
        profile = _mean_angle(lines, period)
    return distances, profile


def line_slice_from_stack(
    stack: np.ndarray,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    width_px: int = 1,
    interpolation_order: int = 1,
    samples: LineSamples | None = None,
    period: float | None = None,
    falling: tuple[bool, bool] = (False, False),
) -> tuple[np.ndarray, np.ndarray]:
    """Return a z-slice image sampled along a line for every layer in the stack
    (the arguments as for line_profile_from_image).

    Returns
    -------
    distance_px : ndarray, shape (n_samples,)
        Distance along the line in pixels.
    slice_image : ndarray, shape (n_layers, n_samples)
        Sampled line profile for each layer.
    """
    arr = np.asarray(stack)
    if arr.ndim != 3:
        raise ValueError("stack must have shape (n_images, ny, nx)")

    how = dict(
        width_px=width_px, interpolation_order=interpolation_order, samples=samples, period=period, falling=falling
    )
    distance_px, first_profile = line_profile_from_image(arr[0], start_xy, end_xy, **how)
    slice_image = np.empty((arr.shape[0], first_profile.size), dtype=first_profile.dtype)
    slice_image[0] = first_profile
    for i in range(1, arr.shape[0]):
        slice_image[i] = line_profile_from_image(arr[i], start_xy, end_xy, **how)[1]

    return distance_px, slice_image
