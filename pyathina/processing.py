from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Callable, Optional, Sequence, Tuple

from concurrent.futures import ThreadPoolExecutor, as_completed
import os

import cv2
import numpy as np
from scipy.ndimage import label, map_coordinates, shift as nd_shift
from scipy.fft import fft2, fftfreq, ifft2, irfftn, next_fast_len, rfftn

from pyathina.models import PIXEL_ROUNDING
from pyathina.resampling import _GAP_WEIGHT, nearest_fill, resample_with_gaps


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
# Phase correlation divides the cross-power spectrum by |F1 F2*| to this
# power: 1 is pure phase correlation, 0 plain cross-correlation. Pure phase
# correlation lets noise take over; a little of it keeps a still
# illumination from pulling the match to no shift. 0.15 missed least in a
# benchmark of 2320 drifted layers (smooth and real PEEM content, noise,
# vignetting, contrast changes; December 2026).
PHASE_CORRELATION_WHITENING = 0.15
LOGGER = logging.getLogger(__name__)


def available_worker_count() -> int:
    """Return the number of CPUs available to this Python process."""
    process_cpu_count = getattr(os, "process_cpu_count", None)
    count = process_cpu_count() if process_cpu_count is not None else os.cpu_count()
    return max(1, int(count or 1))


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
    upsample_factor: int,
    allow_rotation: bool,
    allow_scale: bool,
    allow_skew: bool,
    interpolation_order: int,
    mode: str,
    cval: float,
    correlation_reference: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if method == ALIGNMENT_METHOD_PHASE:
        try:
            shift_yx, _, _ = estimate_shift_phase_correlation(
                reference,
                moving,
                roi=roi,
                upsample_factor=upsample_factor,
            )
            transform = translation_transform_from_shift(shift_yx)
            aligned = apply_shift(
                moving,
                shift_yx,
                order=interpolation_order,
                mode=mode,
                cval=cval,
            )
            return aligned, np.asarray(shift_yx, dtype=np.float64), transform, WARP_MODEL_TRANSLATION
        except Exception as exc:
            LOGGER.debug(
                "Phase-correlation alignment failed; using identity fallback.",
                exc_info=True,
            )
            return (
                np.asarray(moving).copy(),
                np.zeros(2, dtype=np.float64),
                np.eye(3, dtype=np.float32),
                WARP_MODEL_NOT_MEASURED,
            )

    if method == ALIGNMENT_METHOD_CORRELATION:
        try:
            shift_yx, _ = estimate_shift_correlation(
                reference,
                moving,
                roi=roi,
                prepared=correlation_reference,
            )
            transform = translation_transform_from_shift(shift_yx)
            aligned = apply_shift(
                moving,
                shift_yx,
                order=interpolation_order,
                mode=mode,
                cval=cval,
            )
            return (
                aligned,
                np.asarray(shift_yx, dtype=np.float64),
                transform,
                WARP_MODEL_TRANSLATION,
            )
        except Exception as exc:
            LOGGER.debug(
                "Correlation alignment failed; using identity fallback.",
                exc_info=True,
            )
            return (
                np.asarray(moving).copy(),
                np.zeros(2, dtype=np.float64),
                np.eye(3, dtype=np.float32),
                WARP_MODEL_NOT_MEASURED,
            )

    if method == ALIGNMENT_METHOD_ECC:
        try:
            full_warp, model_name, _ = estimate_ecc_transform(
                reference,
                moving,
                roi=roi,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
            )
            shift = _shift_from_transform(full_warp)
            aligned = apply_warp(
                moving,
                full_warp,
                mode=mode,
                cval=cval,
            )
            return aligned, shift, full_warp.astype(np.float32), model_name
        except Exception as exc:
            LOGGER.debug(
                "ECC alignment failed; trying phase-correlation fallback.",
                exc_info=True,
            )
            try:
                shift_yx, _, _ = estimate_shift_phase_correlation(
                    reference,
                    moving,
                    roi=roi,
                    upsample_factor=10,
                )
                transform = translation_transform_from_shift(shift_yx)
                aligned = apply_shift(
                    moving,
                    shift_yx,
                    order=1,
                    mode=mode,
                    cval=cval,
                )
                return aligned, np.asarray(shift_yx, dtype=np.float64), transform, f"{WARP_MODEL_TRANSLATION} [fallback]"
            except Exception as fallback_exc:
                LOGGER.debug(
                    "ECC phase-correlation fallback failed; using identity.",
                    exc_info=True,
                )
                return (
                    np.asarray(moving).copy(),
                    np.zeros(2, dtype=np.float64),
                    np.eye(3, dtype=np.float32),
                    WARP_MODEL_NOT_MEASURED,
                )

    if method == ALIGNMENT_METHOD_FEATURE:
        try:
            full_warp, model_name, _ = estimate_feature_transform(
                reference,
                moving,
                roi=roi,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
            )
            shift = _shift_from_transform(full_warp)
            aligned = apply_warp(
                moving,
                full_warp,
                mode=mode,
                cval=cval,
            )
            return aligned, shift, full_warp.astype(np.float32), model_name
        except Exception as exc:
            LOGGER.debug(
                "Feature alignment failed; trying phase-correlation fallback.",
                exc_info=True,
            )
            try:
                shift_yx, _, _ = estimate_shift_phase_correlation(
                    reference,
                    moving,
                    roi=roi,
                    upsample_factor=max(1, int(upsample_factor)),
                )
                transform = translation_transform_from_shift(shift_yx)
                aligned = apply_shift(
                    moving,
                    shift_yx,
                    order=interpolation_order,
                    mode=mode,
                    cval=cval,
                )
                return (
                    aligned,
                    np.asarray(shift_yx, dtype=np.float64),
                    transform,
                    f"{WARP_MODEL_TRANSLATION} [feature fallback]",
                )
            except Exception as fallback_exc:
                LOGGER.debug(
                    "Feature phase-correlation fallback failed; using identity.",
                    exc_info=True,
                )
                return (
                    np.asarray(moving).copy(),
                    np.zeros(2, dtype=np.float64),
                    np.eye(3, dtype=np.float32),
                    WARP_MODEL_NOT_MEASURED,
                )

    raise ValueError(f"Unknown alignment method: {method}")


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)
    roi = normalize_alignment_roi(roi, stack.shape[1:])
    arr = np.asarray(stack)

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

    prepared = None
    if method == ALIGNMENT_METHOD_CORRELATION:
        try:
            prepared = prepare_correlation_reference(
                np.asarray(arr[reference_index]), roi
            )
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
            correlation_reference=prepared,
        )
        aligned[index] = np.asarray(aligned_image, dtype=arr.dtype)
        return index, shift, transform, model_name

    with _single_threaded_opencv(), ThreadPoolExecutor(
        max_workers=min(max(1, int(num_workers)), n_images - 1),
        thread_name_prefix="pyathina-align",
    ) as executor:
        futures = [
            executor.submit(align_into_output, index)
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
    by what each ``measured`` in the sample layers, {layer: (shift, score)}.

    They agree on a layer when half of them are within a pixel of their
    common shift and match better than noise does (a correlation of at most
    9/√pixels), and two of those share no pixel: where an area has nothing
    but noise, ROIs that overlap have their noise, and so a shift, in common.
    They must agree on half of the layers."""
    layers = set().union(*(measured[roi] for roi in inner))
    agreed, gain = 0, 0.0
    for index in layers:
        found = [(roi, *measured[roi][index]) for roi in inner if index in measured[roi]]
        others = [measured[roi][index] for roi in rois if index in measured[roi]]
        shift = _combine_roi_shift_measurements([(one, score) for _roi, one, score in found])[0]
        near = [
            roi for roi, one, score in found
            if np.linalg.norm(one - shift) <= 1.0 and score > 9.0 / np.sqrt(roi[2] * roi[3])
        ]
        if 2 * len(near) < len(found) or all(
            _roi_overlap_fraction(first, second) for first in near for second in near
        ):
            continue
        agreed += 1
        if others:
            other = _combine_roi_shift_measurements(others)[0]
            gain = max(gain, float(np.linalg.norm(shift) - np.linalg.norm(other)))
    return gain > 0.5 and 2 * agreed >= len(layers)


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
    """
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
            return rois, details
        if _more_drift(inner, rois, measured):
            return choose(roi_count, outside)
    return rois, details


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
    layers, {layer: (shift, score)}, for a second choice and to compare.
    ``trying`` is called before each is measured."""
    n_images = _validate_alignment_inputs(stack, reference_index)
    arr = np.asarray(stack)
    ny, nx = int(arr.shape[1]), int(arr.shape[2])
    roi_h, roi_w = _auto_roi_shape((ny, nx), roi_size)

    reference = _normalize_to_float32(arr[reference_index])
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

    best_candidate: dict | None = None
    for candidate in top_candidates:
        trying()
        roi = candidate["roi"]
        x, y, w, h = roi
        feature_count = _corner_count(reference[y:y + h, x:x + w])
        feature_bonus = min(1.0, feature_count / 50.0)

        if roi not in measured:
            measured[roi] = {}
            for index in sample_indices:
                try:
                    shift, score = estimate_shift_correlation(
                        reference,
                        arr[index],
                        roi=roi,
                    )
                except Exception:
                    LOGGER.debug(
                        "Automatic ROI correlation check failed for ROI %s "
                        "on frame %s.",
                        roi,
                        index,
                        exc_info=True,
                    )
                    continue
                if np.isfinite(score):
                    measured[roi][index] = (np.asarray(shift), float(np.clip(score, 0.0, 1.0)))
        correlation_scores = [score for _shift, score in measured[roi].values()]

        if sample_indices:
            stability = float(np.median(correlation_scores)) if correlation_scores else 0.0
            valid_fraction = len(correlation_scores) / len(sample_indices)
        else:
            stability = 1.0
            valid_fraction = 1.0

        final_score = (
            candidate["texture_score"]
            * (0.75 + 0.75 * feature_bonus)
            * (0.25 + 0.75 * stability)
            * (0.5 + 0.5 * valid_fraction)
        )
        candidate["feature_count"] = int(feature_count)
        candidate["stability_score"] = stability
        candidate["valid_sample_fraction"] = float(valid_fraction)
        candidate["score"] = float(final_score)
        if best_candidate is None or final_score > best_candidate["score"]:
            best_candidate = candidate

    if best_candidate is None:
        raise ValueError("Could not validate an automatic drift-correction ROI.")

    selected: list[dict] = []
    requested_count = max(1, int(roi_count))
    ranked_candidates = sorted(
        (candidate for candidate in top_candidates if "score" in candidate),
        key=lambda candidate: candidate["score"],
        reverse=True,
    )
    for candidate in ranked_candidates:
        roi_candidate = normalize_alignment_roi(candidate["roi"], (ny, nx))
        if roi_candidate is None:
            continue
        if any(
            _roi_overlap_fraction(roi_candidate, selected_candidate["roi"])
            > 0.25
            for selected_candidate in selected
        ):
            continue
        candidate = dict(candidate)
        candidate["roi"] = roi_candidate
        selected.append(candidate)
        if len(selected) >= requested_count:
            break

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


def _periodic_spectrum(image: np.ndarray) -> np.ndarray:
    """The Fourier transform of the periodic component of ``image`` (its
    mean taken away), by Moisan's periodic plus smooth decomposition (J.
    Math. Imaging Vis. 39, 2011). The transform treats a region as if its
    opposite edges met; the jumps there stay put while the sample drifts and
    would be the strongest match, at no shift. The smooth component that
    carries them is taken out, and nothing of the region is lost, as a
    window would lose its sides."""
    values = np.asarray(image, dtype=np.float64)
    values = values - float(np.mean(values))
    rows, cols = values.shape
    jumps = np.zeros_like(values)
    jumps[0, :] += values[-1, :] - values[0, :]
    jumps[-1, :] += values[0, :] - values[-1, :]
    jumps[:, 0] += values[:, -1] - values[:, 0]
    jumps[:, -1] += values[:, 0] - values[:, -1]
    laplacian = (
        2.0 * np.cos(2.0 * np.pi * np.arange(rows) / rows)[:, None]
        + 2.0 * np.cos(2.0 * np.pi * np.arange(cols) / cols)[None, :]
        - 4.0
    )
    laplacian[0, 0] = 1.0
    smooth = fft2(jumps) / laplacian
    smooth[0, 0] = 0.0
    return fft2(values) - smooth


def _upsampled_correlation_peak(
    spectrum: np.ndarray,
    peak: np.ndarray,
    upsample_factor: int,
) -> tuple[np.ndarray, complex]:
    """The correlation whose spectrum is ``spectrum`` on a grid
    1/``upsample_factor`` px apart spanning 1.5 px around the whole-pixel
    ``peak`` (an upsampled DFT, as scikit-image's phase_cross_correlation
    does): the (dy, dx) of its largest magnitude and the value there."""
    size = int(np.ceil(1.5 * upsample_factor))
    offsets = (np.arange(size) - size // 2) / upsample_factor
    ys = peak[0] + offsets
    xs = peak[1] + offsets
    kernel_y = np.exp(2j * np.pi * np.outer(ys, fftfreq(spectrum.shape[0])))
    kernel_x = np.exp(2j * np.pi * np.outer(xs, fftfreq(spectrum.shape[1])))
    fine = kernel_y @ spectrum @ kernel_x.T / spectrum.size
    row, col = np.unravel_index(int(np.argmax(np.abs(fine))), fine.shape)
    return np.array([ys[row], xs[col]], dtype=np.float64), complex(fine[row, col])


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
    (none: one minus the height of the correlation peak relative to a
    perfect match) and the phase of the peak. The periodic components of the
    two regions are compared (:func:`_periodic_spectrum`), with their
    cross-power spectrum divided by ``|F1 F2*|`` to the power
    :data:`PHASE_CORRELATION_WHITENING`; the largest magnitude counts, so a
    layer whose contrast is inverted is found as well, refined to
    1/``upsample_factor`` px.
    """
    roi = normalize_alignment_roi(roi, reference.shape)
    ref = _sanitize_alignment_image(crop_to_roi(reference, roi))
    mov = _sanitize_alignment_image(crop_to_roi(moving, roi))
    if ref.shape != mov.shape:
        raise ValueError("Reference and moving phase-correlation regions must match")

    spectrum = _periodic_spectrum(ref) * np.conj(_periodic_spectrum(mov))
    magnitude = np.abs(spectrum)
    total = float(np.sum(magnitude))
    if not np.isfinite(total) or total <= np.finfo(np.float64).tiny:
        raise ValueError("Phase-correlation region must contain intensity variation")
    tiny = np.finfo(np.float64).tiny
    spectrum /= np.maximum(magnitude, tiny) ** PHASE_CORRELATION_WHITENING

    correlation = ifft2(spectrum)
    index = int(np.argmax(np.abs(correlation)))
    peak = np.array(np.unravel_index(index, correlation.shape), dtype=np.float64)
    shape = np.array(correlation.shape, dtype=np.float64)
    wrapped = peak > np.trunc(shape / 2.0)
    peak[wrapped] -= shape[wrapped]  # beyond half the region: the other way
    value = complex(correlation.flat[index])
    if int(upsample_factor) > 1:
        peak, value = _upsampled_correlation_peak(spectrum, peak, int(upsample_factor))
    for axis, size in enumerate(spectrum.shape):
        if size == 1:  # no shift to measure along a single row or column
            peak[axis] = 0.0

    quality = abs(value) * spectrum.size / float(np.sum(np.abs(spectrum)))
    error = 1.0 - min(1.0, quality)
    return (float(peak[0]), float(peak[1])), float(error), float(np.angle(value))


def _parabolic_peak_offset(
    value_before: float,
    peak_value: float,
    value_after: float,
) -> float:
    denominator = value_before - 2.0 * peak_value + value_after
    if not np.isfinite(denominator) or abs(denominator) <= np.finfo(float).eps:
        return 0.0
    offset = 0.5 * (value_before - value_after) / denominator
    return float(np.clip(offset, -1.0, 1.0))


def _overlap_ranges(size: int, *, of_reference: bool) -> tuple[np.ndarray, np.ndarray]:
    """Along an axis of ``size`` pixels, for every lag ``k`` of
    ``correlate(reference, moving, "full")`` (``-(size - 1)`` to ``size - 1``,
    the sum of ``reference[n + k] * moving[n]``): the first and the last plus
    one of the pixels that overlap, in the reference's or the moving region's
    own indices."""
    lags = np.arange(-(size - 1), size)
    if of_reference:
        return np.maximum(0, lags), np.minimum(size, size + lags)
    return np.maximum(0, -lags), np.minimum(size, size - lags)


def _overlap_sums(image: np.ndarray, *, of_reference: bool) -> np.ndarray:
    """The sum of ``image`` over the overlap at every lag of the full
    correlation, from a table of cumulative sums."""
    rows, cols = image.shape
    table = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    table[1:, 1:] = np.cumsum(np.cumsum(image, axis=0), axis=1)
    y0, y1 = _overlap_ranges(rows, of_reference=of_reference)
    x0, x1 = _overlap_ranges(cols, of_reference=of_reference)
    return (
        table[y1[:, None], x1[None, :]]
        - table[y0[:, None], x1[None, :]]
        - table[y1[:, None], x0[None, :]]
        + table[y0[:, None], x0[None, :]]
    )


def _full_correlation(first: np.ndarray, second: np.ndarray, prepared: dict) -> np.ndarray:
    """``scipy.signal.correlate(a, b, "full")`` from the spectra of ``a`` and
    ``b``: the circular correlation of the zero-padded regions, with the
    negative lags moved to the front."""
    rows, cols = prepared["shape"]
    circular = irfftn(first * np.conj(second), prepared["fft_shape"])
    return np.roll(circular, (rows - 1, cols - 1), axis=(0, 1))[
        : 2 * rows - 1, : 2 * cols - 1
    ]


# A lag at which less than this share of the region overlaps is left out of
# the correlation: a few pixels can match by chance.
CORRELATION_MIN_OVERLAP = 0.3


def _correlation_region(image: np.ndarray, roi: ROI) -> tuple[np.ndarray, np.ndarray]:
    """The region of ``image`` for :func:`estimate_shift_correlation`: its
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
    """Prepare the reference once for :func:`estimate_shift_correlation`.

    The reference's Fourier transform and its sums over the overlap at every
    lag are the same for every moving layer, so alignment runs compute them
    only once.
    """
    roi = normalize_alignment_roi(roi, reference.shape)
    ref, valid = _correlation_region(reference, roi)
    # Full linear correlation needs at least 2N-1 points per axis.
    fft_shape = tuple(next_fast_len(2 * n - 1, real=True) for n in ref.shape)
    prepared = {
        "roi": roi,
        "shape": ref.shape,
        "fft_shape": fft_shape,
        "values": ref,
        "valid": valid,
        "spectrum": rfftn(ref, fft_shape),
    }
    if valid.all():
        # Every pixel has a value: the sums over the overlap come from
        # tables of cumulative sums (see _masked_correlation_terms otherwise).
        rows, cols = ref.shape
        y0, y1 = _overlap_ranges(rows, of_reference=True)
        x0, x1 = _overlap_ranges(cols, of_reference=True)
        prepared.update(
            count=(y1 - y0)[:, None].astype(np.float64) * (x1 - x0)[None, :],
            sum=_overlap_sums(ref, of_reference=True),
            square_sum=_overlap_sums(ref * ref, of_reference=True),
        )
    return prepared


def _masked_correlation_terms(
    prepared: dict,
    mov: np.ndarray,
    mov_valid: np.ndarray,
    mov_spectrum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The covariance, the product of the variances and the usable lags of
    the masked normalized cross-correlation when a region has pixels without
    a value: at every lag the sums run over the pixels that have a value in
    both regions (Padfield's masked correlation, every sum from one FFT
    product), so such pixels are left out instead of comparing a stand-in
    value that stays in place."""
    fft_shape = prepared["fft_shape"]
    # The reference's own spectra, made the first time a layer needs them.
    ref_mask_spectrum = prepared.get("mask_spectrum")
    if ref_mask_spectrum is None:
        ref_mask_spectrum = rfftn(prepared["valid"].astype(np.float64), fft_shape)
        prepared["mask_spectrum"] = ref_mask_spectrum
    ref_square_spectrum = prepared.get("square_spectrum")
    if ref_square_spectrum is None:
        ref = prepared["values"]
        ref_square_spectrum = rfftn(ref * ref, fft_shape)
        prepared["square_spectrum"] = ref_square_spectrum
    mov_mask_spectrum = rfftn(mov_valid.astype(np.float64), fft_shape)

    def correlate(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return _full_correlation(first, second, prepared)

    # The number of pixels with a value in both regions is a whole number.
    count = np.rint(correlate(ref_mask_spectrum, mov_mask_spectrum))
    ref_sum = correlate(prepared["spectrum"], mov_mask_spectrum)
    ref_square_sum = correlate(ref_square_spectrum, mov_mask_spectrum)
    mov_sum = correlate(ref_mask_spectrum, mov_spectrum)
    mov_square_sum = correlate(ref_mask_spectrum, rfftn(mov * mov, fft_shape))
    cross = correlate(prepared["spectrum"], mov_spectrum)

    minimum = CORRELATION_MIN_OVERLAP * min(
        int(np.count_nonzero(prepared["valid"])), int(np.count_nonzero(mov_valid))
    )
    enough = count >= max(minimum, 2.0)
    covariance = np.zeros(count.shape)
    ref_spread = np.zeros(count.shape)
    mov_spread = np.zeros(count.shape)
    if enough.any():
        pixels = count[enough]
        covariance[enough] = cross[enough] - ref_sum[enough] * mov_sum[enough] / pixels
        ref_spread[enough] = ref_square_sum[enough] - ref_sum[enough] ** 2 / pixels
        mov_spread[enough] = mov_square_sum[enough] - mov_sum[enough] ** 2 / pixels
    # Each FFT sum carries a rounding error of about 1e-16 of the largest, so
    # an overlap whose own spread is not well above that is flat: left out.
    usable = (
        enough
        & (ref_spread > _MASKED_SPREAD_TOLERANCE * max(float(np.max(ref_spread)), 0.0))
        & (mov_spread > _MASKED_SPREAD_TOLERANCE * max(float(np.max(mov_spread)), 0.0))
    )
    return covariance, ref_spread * mov_spread, usable


# Relative spread below which an overlap counts as flat in the masked
# correlation (far above the FFT's rounding, far below any real contrast).
_MASKED_SPREAD_TOLERANCE = 1e-9


def estimate_shift_correlation(
    reference: np.ndarray,
    moving: np.ndarray,
    roi: Optional[ROI] = None,
    prepared: Optional[dict] = None,
) -> tuple[tuple[float, float], float]:
    """Estimate translation by normalized cross-correlation in real space.

    At every shift the two regions are compared only where they overlap,
    each centred and scaled by its own mean and spread there (a masked
    normalized cross-correlation, as Padfield's): no window weighs the
    middle, so nothing pulls the match towards no shift. Pixels without a
    value (NaN, INF) in either region are left out at every shift, as if
    outside it. The best shift is refined independently in x and y with a
    three-point parabolic fit. Returns the shift (dy, dx) that registers
    ``moving`` with ``reference`` and the correlation coefficient there (1
    for a perfect match). Shifts at which less than
    :data:`CORRELATION_MIN_OVERLAP` of the region's pixels overlap are not
    considered. ``prepared`` (from :func:`prepare_correlation_reference`)
    skips redoing the reference for every layer of a stack.
    """
    from scipy.signal import correlation_lags
    if prepared is None:
        prepared = prepare_correlation_reference(reference, roi)
    roi = prepared["roi"]
    mov, mov_valid = _correlation_region(moving, roi)
    if prepared["shape"] != mov.shape:
        raise ValueError("Reference and moving correlation regions must match")

    rows, cols = prepared["shape"]
    mov_spectrum = rfftn(mov, prepared["fft_shape"])
    if "count" in prepared and mov_valid.all():
        count = prepared["count"]
        mov_sum = _overlap_sums(mov, of_reference=False)
        mov_square_sum = _overlap_sums(mov * mov, of_reference=False)
        cross = _full_correlation(prepared["spectrum"], mov_spectrum, prepared)
        ref_sum = prepared["sum"]
        covariance = cross - ref_sum * mov_sum / count
        variance = (prepared["square_sum"] - ref_sum**2 / count) * (
            mov_square_sum - mov_sum**2 / count
        )
        usable = (count >= CORRELATION_MIN_OVERLAP * rows * cols) & (
            variance > np.finfo(np.float64).eps * max(float(np.max(variance)), 0.0)
        )
    else:
        covariance, variance, usable = _masked_correlation_terms(
            prepared, mov, mov_valid, mov_spectrum
        )
    if not usable.any():
        raise ValueError("Correlation region must contain intensity variation")
    correlation = np.full(covariance.shape, -np.inf)
    correlation[usable] = covariance[usable] / np.sqrt(variance[usable])
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    y_lags = correlation_lags(rows, mov.shape[0], mode="full")
    x_lags = correlation_lags(cols, mov.shape[1], mode="full")
    shift_y = float(y_lags[peak_y])
    shift_x = float(x_lags[peak_x])

    def refined(before: float, peak: float, after: float) -> float:
        if not (np.isfinite(before) and np.isfinite(after)):
            return 0.0  # at the edge of the shifts considered
        return _parabolic_peak_offset(before, peak, after)

    if 0 < peak_y < correlation.shape[0] - 1:
        shift_y += refined(
            correlation[peak_y - 1, peak_x],
            correlation[peak_y, peak_x],
            correlation[peak_y + 1, peak_x],
        )
    if 0 < peak_x < correlation.shape[1] - 1:
        shift_x += refined(
            correlation[peak_y, peak_x - 1],
            correlation[peak_y, peak_x],
            correlation[peak_y, peak_x + 1],
        )

    score = float(correlation[peak_y, peak_x])
    return (shift_y, shift_x), score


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
    imaginary parts are moved (``cval`` fills the real part)."""
    if np.iscomplexobj(image):
        values = np.asarray(image)
        real = apply_shift(values.real, shift_yx, order=order, mode=mode, cval=cval)
        imag = apply_shift(values.imag, shift_yx, order=order, mode=mode, cval=0.0)
        result = np.empty(values.shape, dtype=values.dtype)
        result.real = real
        result.imag = imag
        return result

    def shifted(values: np.ndarray, spline_order: int, is_mask: bool) -> np.ndarray:
        return nd_shift(
            values,
            shift=shift_yx,
            order=spline_order,
            mode=mode,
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
) -> tuple[np.ndarray, str, float]:
    roi = normalize_alignment_roi(roi, reference.shape)
    ref_roi = crop_to_roi(reference, roi)
    mov_roi = crop_to_roi(moving, roi)

    ref_norm = _normalize_to_float32(ref_roi)
    mov_norm = _normalize_to_float32(mov_roi)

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
    # error, so it starts from the translation phase correlation measures
    # (and from no shift only if that start fails).
    starts = []
    try:
        (shift_y, shift_x), _error, _phase = estimate_shift_phase_correlation(
            ref_roi,
            mov_roi,
        )
        # The matrix maps reference coordinates to the moving layer's: the
        # opposite of the shift that moves the layer onto the reference.
        starts.append((-float(shift_x), -float(shift_y)))
    except ValueError:
        pass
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

    return full_warp.astype(np.float32), warp_model_name, float(cc)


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

    detector = cv2.ORB_create(nfeatures=max(32, int(max_features)))
    ref_keypoints, ref_descriptors = detector.detectAndCompute(
        _uint8_feature_image(ref_roi),
        None,
    )
    mov_keypoints, mov_descriptors = detector.detectAndCompute(
        _uint8_feature_image(mov_roi),
        None,
    )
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
        shift_x, shift_y = np.median(deltas, axis=0)
        matrix_2x3 = np.array(
            [[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]],
            dtype=np.float32,
        )
        inliers = np.ones((len(deltas), 1), dtype=np.uint8)
        model_name = WARP_MODEL_TRANSLATION
    if matrix_2x3 is None:
        raise ValueError("Feature transform estimation failed.")
    inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0
    if inlier_count < 3:
        raise ValueError("Feature transform had too few RANSAC inliers.")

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
    score = float(inlier_count / max(1, len(matches)))
    return full_warp.astype(np.float32), model_name, score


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
                    correlation_reference=prepared,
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


# ------------------------------------------------------------ whole pixels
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
        str(model) if "fallback" in str(model) else WARP_MODEL_TRANSLATION
        for model in (models or [WARP_MODEL_TRANSLATION] * len(shifts))
    ]


def nearest_pixel_alignment(
    stack: np.ndarray,
    transforms,
    *,
    mode: str = "nearest",
    cval: float = 0.0,
) -> np.ndarray:
    """``stack`` with each layer moved by its matrix, every pixel taking the
    value of the nearest one: between the angles 179° and -179° lies 180°,
    not the 0° that their numbers give."""
    values = np.asarray(stack)
    aligned = np.empty_like(values)
    for index, matrix in enumerate(transforms):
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


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return float(np.median(values[np.isfinite(values)]))
    values = values[valid]
    weights = weights[valid]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cutoff = 0.5 * float(cumulative[-1])
    return float(values[min(int(np.searchsorted(cumulative, cutoff)), values.size - 1)])


def _combine_roi_shift_measurements(
    measurements: list[tuple[np.ndarray, float]],
) -> tuple[np.ndarray, int, int]:
    if not measurements:
        raise ValueError("No valid ROI drift measurements were available.")

    shifts = np.asarray([shift for shift, _score in measurements], dtype=np.float64)
    weights = np.asarray(
        [max(float(score), 1e-6) for _shift, score in measurements],
        dtype=np.float64,
    )
    if shifts.shape[0] >= 3:
        center = np.median(shifts, axis=0)
        distances = np.linalg.norm(shifts - center, axis=1)
        median_distance = float(np.median(distances))
        mad = float(np.median(np.abs(distances - median_distance)))
        threshold = median_distance + max(1.0, 3.0 * 1.4826 * mad)
        inliers = distances <= threshold
        if np.count_nonzero(inliers) >= 2:
            shifts = shifts[inliers]
            weights = weights[inliers]

    combined = np.array(
        [
            _weighted_median(shifts[:, 0], weights),
            _weighted_median(shifts[:, 1], weights),
        ],
        dtype=np.float64,
    )
    return combined, int(shifts.shape[0]), int(len(measurements))


def _estimate_shift_multi_roi(
    reference: np.ndarray,
    moving: np.ndarray,
    rois: Sequence[ROI],
    *,
    method: str,
    upsample_factor: int,
) -> tuple[np.ndarray, int, int]:
    measurements: list[tuple[np.ndarray, float]] = []
    for roi in rois:
        try:
            if method == ALIGNMENT_METHOD_PHASE:
                shift_yx, error, _phasediff = estimate_shift_phase_correlation(
                    reference,
                    moving,
                    roi=roi,
                    upsample_factor=upsample_factor,
                )
                score = 1.0 / (1.0 + max(0.0, float(error)))
            else:
                shift_yx, score = estimate_shift_correlation(
                    reference,
                    moving,
                    roi=roi,
                )
        except Exception:
            LOGGER.debug(
                "Multi-ROI shift measurement failed for ROI %s.",
                roi,
                exc_info=True,
            )
            continue
        shift = np.asarray(shift_yx, dtype=np.float64)
        if shift.shape == (2,) and np.all(np.isfinite(shift)) and np.isfinite(score):
            measurements.append((shift, float(np.clip(score, 0.0, 1.0))))
    return _combine_roi_shift_measurements(measurements)


def _align_single_multi_roi_translation(
    reference: np.ndarray,
    moving: np.ndarray,
    rois: Sequence[ROI],
    *,
    method: str,
    upsample_factor: int,
    interpolation_order: int,
    mode: str,
    cval: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    try:
        shift, inlier_count, measurement_count = _estimate_shift_multi_roi(
            reference,
            moving,
            rois,
            method=method,
            upsample_factor=upsample_factor,
        )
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
        f" ({inlier_count}/{measurement_count} ROI inliers)"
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)
    arr = np.asarray(stack)
    rois = _normalize_alignment_rois(rois, arr.shape[1:])
    reference = arr[reference_index]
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
        aligned_image, shift, transform, model = _align_single_multi_roi_translation(
            reference,
            arr[index],
            rois,
            method=method,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
        )
        return index, aligned_image, shift, transform, model

    worker_count = min(max(1, int(num_workers)), max(1, n_images - 1))
    if worker_count <= 1:
        with _single_threaded_opencv():
            for index in range(n_images):
                if index == reference_index:
                    continue
                idx, aligned_image, shift, transform, model = align_index(index)
                aligned[idx] = np.asarray(aligned_image, dtype=arr.dtype)
                shifts[idx] = np.asarray(shift, dtype=np.float64)
                transforms[idx] = np.asarray(transform, dtype=np.float32)
                transform_models[idx] = str(model)
                done += 1
                if progress_callback is not None:
                    progress_callback(done, n_images)
        return aligned, shifts, transforms, transform_models

    with _single_threaded_opencv(), ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="pyathina-align-multi-roi",
    ) as executor:
        futures = [
            executor.submit(align_index, index)
            for index in range(n_images)
            if index != reference_index
        ]
        for future in as_completed(futures):
            idx, aligned_image, shift, transform, model = future.result()
            aligned[idx] = np.asarray(aligned_image, dtype=arr.dtype)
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
    for base in dict.fromkeys((last, neighbour)):
        _aligned, _shift, transform, model = align(base)
        if drift_measured(model):
            return transform, model, base
    return transform, model, last


def _align_stack_multi_roi_cumulative(
    stack: np.ndarray,
    reference_index: int,
    rois: Sequence[ROI],
    *,
    method: str,
    upsample_factor: int,
    interpolation_order: int,
    mode: str,
    cval: float,
    progress_callback: Optional[Callable[[int, int], None]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)
    arr = np.asarray(stack)
    rois = _normalize_alignment_rois(rois, arr.shape[1:])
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

    last = reference_index  # the last layer that could be measured
    for index in range(reference_index + 1, n_images):
        step_transform, step_model, base = _step_from_measured(
            lambda base: _align_single_multi_roi_translation(
                arr[base],
                arr[index],
                rois,
                method=method,
                upsample_factor=upsample_factor,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
            ),
            last,
            index - 1,
        )
        transforms[index] = (
            np.asarray(step_transform, dtype=np.float32)
            @ transforms[base]
        )
        if drift_measured(step_model):
            last = index
        shifts[index] = _shift_from_transform(transforms[index])
        transform_models[index] = f"{step_model} cumulative"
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

    last = reference_index  # the last layer that could be measured
    for index in range(reference_index - 1, -1, -1):
        step_transform, step_model, base = _step_from_measured(
            lambda base: _align_single_multi_roi_translation(
                arr[base],
                arr[index],
                rois,
                method=method,
                upsample_factor=upsample_factor,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
            ),
            last,
            index + 1,
        )
        transforms[index] = (
            np.asarray(step_transform, dtype=np.float32)
            @ transforms[base]
        )
        if drift_measured(step_model):
            last = index
        shifts[index] = _shift_from_transform(transforms[index])
        transform_models[index] = f"{step_model} cumulative"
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

    reference_mode_key = str(reference_mode).strip().casefold()
    if reference_mode_key == ALIGNMENT_REFERENCE_CUMULATIVE:
        return _align_stack_multi_roi_cumulative(
            stack,
            reference_index,
            rois,
            method=method_key,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            progress_callback=progress_callback,
        )
    return _align_stack_multi_roi_global(
        stack,
        reference_index,
        rois,
        method=method_key,
        upsample_factor=upsample_factor,
        interpolation_order=interpolation_order,
        mode=mode,
        cval=cval,
        num_workers=num_workers,
        progress_callback=progress_callback,
    )


def align_stack_image_registration(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    allow_rotation: bool = False,
    allow_scale: bool = False,
    allow_skew: bool = False,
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
                method=ALIGNMENT_METHOD_ECC,
                upsample_factor=10,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
                interpolation_order=1,
                mode=mode,
                cval=cval,
            )

        if progress_callback is not None:
            progress_callback(i + 1, n_images)

    return aligned, shifts, transforms, transform_models


def align_stack_feature_registration(
    stack: np.ndarray,
    reference_index: int = 0,
    roi: Optional[ROI] = None,
    allow_rotation: bool = True,
    allow_scale: bool = True,
    allow_skew: bool = False,
    mode: str = "nearest",
    cval: float = 0.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    n_images = _validate_alignment_inputs(stack, reference_index)

    roi = normalize_alignment_roi(roi, stack.shape[1:])
    reference = stack[reference_index]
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
                    method=ALIGNMENT_METHOD_FEATURE,
                    upsample_factor=10,
                    allow_rotation=allow_rotation,
                    allow_scale=allow_scale,
                    allow_skew=allow_skew,
                    interpolation_order=1,
                    mode=mode,
                    cval=cval,
                )
            )

        if progress_callback is not None:
            progress_callback(i + 1, n_images)

    return aligned, shifts, transforms, transform_models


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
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

    last = reference_index  # the last layer that could be measured
    for index in range(reference_index + 1, n_images):
        step_transform, step_model, base = _step_from_measured(
            lambda base: _align_single_image(
                arr[base],
                arr[index],
                roi=roi,
                method=method,
                upsample_factor=upsample_factor,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
            ),
            last,
            index - 1,
        )
        transforms[index] = (
            np.asarray(step_transform, dtype=np.float32)
            @ transforms[base]
        )
        if drift_measured(step_model):
            last = index
        shifts[index] = _shift_from_transform(transforms[index])
        transform_models[index] = f"{step_model} cumulative"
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

    last = reference_index  # the last layer that could be measured
    for index in range(reference_index - 1, -1, -1):
        step_transform, step_model, base = _step_from_measured(
            lambda base: _align_single_image(
                arr[base],
                arr[index],
                roi=roi,
                method=method,
                upsample_factor=upsample_factor,
                allow_rotation=allow_rotation,
                allow_scale=allow_scale,
                allow_skew=allow_skew,
                interpolation_order=interpolation_order,
                mode=mode,
                cval=cval,
            ),
            last,
            index + 1,
        )
        transforms[index] = (
            np.asarray(step_transform, dtype=np.float32)
            @ transforms[base]
        )
        if drift_measured(step_model):
            last = index
        shifts[index] = _shift_from_transform(transforms[index])
        transform_models[index] = f"{step_model} cumulative"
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
        use_shift = shift_only or (not cumulative and model.endswith("[fallback]"))
        if index == int(reference_index) or (use_shift and not np.any(shift)):
            aligned[index] = values[index]
        elif use_shift:
            aligned[index] = apply_shift(
                values[index], shift, order=interpolation_order, mode=mode, cval=cval
            )
        else:
            aligned[index] = apply_warp(values[index], matrix, mode=mode, cval=cval)
    return aligned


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
    if reference_mode_key == ALIGNMENT_REFERENCE_CUMULATIVE:
        return _align_stack_cumulative(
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
            progress_callback=progress_callback,
        )

    if int(num_workers) > 1:
        return _align_stack_parallel(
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
            num_workers=int(num_workers),
            progress_callback=progress_callback,
        )

    if method == ALIGNMENT_METHOD_PHASE:
        return align_stack_phase_correlation(
            stack,
            reference_index=reference_index,
            roi=roi,
            upsample_factor=upsample_factor,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            progress_callback=progress_callback,
        )
    if method == ALIGNMENT_METHOD_CORRELATION:
        return align_stack_correlation(
            stack,
            reference_index=reference_index,
            roi=roi,
            interpolation_order=interpolation_order,
            mode=mode,
            cval=cval,
            progress_callback=progress_callback,
        )
    if method == ALIGNMENT_METHOD_ECC:
        return align_stack_image_registration(
            stack,
            reference_index=reference_index,
            roi=roi,
            allow_rotation=allow_rotation,
            allow_scale=allow_scale,
            allow_skew=allow_skew,
            mode=mode,
            cval=cval,
            progress_callback=progress_callback,
        )
    if method == ALIGNMENT_METHOD_FEATURE:
        return align_stack_feature_registration(
            stack,
            reference_index=reference_index,
            roi=roi,
            allow_rotation=allow_rotation,
            allow_scale=allow_scale,
            allow_skew=allow_skew,
            mode=mode,
            cval=cval,
            progress_callback=progress_callback,
        )
    raise ValueError(f"Unknown alignment method: {method}")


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
    none = np.abs(direction) <= 1e-9 * valid.sum(axis=0)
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
    samples: tuple[np.ndarray, np.ndarray] | None = None,
    period: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a line profile from an image, optionally averaged across a perpendicular width.

    ``samples`` (x, y) says where along the line, in pixels, when that is not
    evenly (an uneven axis, see ImageStack.line_samples_px). ``period`` is
    that of a map of angles (image_operations.angle_period): its samples take
    the nearest pixel's angle, as resampling it does, and the width their
    circular mean, since 179° and -179° are 2° apart.
    """
    arr = np.asarray(image, dtype=np.float64)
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

    def on_image(x, y):
        # The image covers its pixels, which reach half a pixel past the
        # centres of the first and last ones.
        reach = 0.5 + PIXEL_ROUNDING
        return (x >= -reach) & (x <= cols - 1 + reach) & (y >= -reach) & (y <= rows - 1 + reach)

    if length <= 1e-12:
        distances = np.zeros(n_samples, dtype=np.float64)
        if on_image(x0, y0):
            xi = min(max(int(np.floor(x0 + 0.5)), 0), cols - 1)
            yi = min(max(int(np.floor(y0 + 0.5)), 0), rows - 1)
            value = float(arr[yi, xi])
        else:
            value = np.nan
        profile = np.full(n_samples, value, dtype=np.float64)
        return distances, profile

    if samples is not None:
        xs, ys = samples
        n_samples = xs.size

    perp_x = -dy / length
    perp_y = dx / length
    offsets = np.linspace(-(width_px - 1) / 2.0, (width_px - 1) / 2.0, width_px, dtype=np.float64)
    order = int(interpolation_order) if period is None else 0

    # Pixels without a value (NaN), replaced to interpolate: NaN at weight 0
    # is NaN, so one made the samples on the pixels beside it empty too.
    empty = ~np.isfinite(arr)
    gaps = empty.astype(np.float64) if empty.any() else None
    if gaps is not None:
        arr = np.where(empty, 0.0, arr) if order <= 1 else nearest_fill(arr, empty)

    # A sample on the image takes the value the image shows there (its edge
    # pixels reach to its border); one beyond the image, or one that takes in
    # a pixel without a value, is no data and is left out of the mean across
    # the width. Zeros used to be averaged in, which lowered a band along an
    # edge and the ends of a line drawn to it.
    total = np.zeros(n_samples, dtype=np.float64)
    count = np.zeros(n_samples, dtype=np.float64)
    lines = []
    for off in offsets:
        x_coords = xs + perp_x * off
        y_coords = ys + perp_y * off
        values = map_coordinates(arr, [y_coords, x_coords], order=order, mode="nearest")
        inside = on_image(x_coords, y_coords)
        if gaps is not None:
            inside &= map_coordinates(gaps, [y_coords, x_coords], order=min(order, 1), mode="nearest") <= _GAP_WEIGHT
        total += np.where(inside, values, 0.0)
        count += inside
        if period is not None:
            lines.append(np.where(inside, values, np.nan))

    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(count > 0, total / np.maximum(count, 1.0), np.nan)
    if len(lines) > 1:
        profile = _mean_angle(np.array(lines), period)
    distances = np.linspace(0.0, length, n_samples, dtype=np.float64)
    if samples is not None:
        distances[1:] = np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))
    return distances, profile


def line_slice_from_stack(
    stack: np.ndarray,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    width_px: int = 1,
    interpolation_order: int = 1,
    samples: tuple[np.ndarray, np.ndarray] | None = None,
    period: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a z-slice image sampled along a line for every layer in the stack
    (``samples`` and ``period`` as for line_profile_from_image).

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

    distance_px, first_profile = line_profile_from_image(
        arr[0],
        start_xy,
        end_xy,
        width_px=width_px,
        interpolation_order=interpolation_order,
        samples=samples,
        period=period,
    )

    slice_image = np.empty((arr.shape[0], first_profile.size), dtype=np.float64)
    slice_image[0] = first_profile
    for i in range(1, arr.shape[0]):
        _, profile = line_profile_from_image(
            arr[i],
            start_xy,
            end_xy,
            width_px=width_px,
            interpolation_order=interpolation_order,
            samples=samples,
            period=period,
        )
        slice_image[i] = profile

    return distance_px, slice_image
