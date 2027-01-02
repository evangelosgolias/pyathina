"""Interactive, calibrated particle segmentation and measurement."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from skimage import feature, filters, measure, morphology, restoration, segmentation
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.analysis import area_statistic
from pyathina.cursors import wait_cursor
from pyathina.export_dialogs import save_csv
from pyathina.formatting import same_unit
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.image_operations import angle_period, period_record, select_stack_layers
from pyathina.models import (
    ImageStack, even_grid, is_flat, is_uneven, nearest_pixel, otsu_border, runs_one_way, strays_note, without_strays,
    triangle_border, yen_border,
)
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.resampling import nearest_fill
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.ui_features import ExactDoubleSpinBox
from pyathina.viewer import (
    FiniteLevelsImageItem,
    VisibleHistogramImageItem,
    _coord_edges,
    image_axis_items,
    install_layer_wheel_control,
    put_x_axis_on_top,
)


PARTICLE_ANALYSIS_METADATA_KEY = "pyathina_particle_analysis"
PARTICLE_COLUMNS = (
    "label",
    "area_px",
    "area",
    "equivalent_diameter",
    "centroid_x",
    "centroid_y",
    "perimeter",
    "circularity",
    "eccentricity",
    "solidity",
    "mean_intensity",
)


def _axis_step(values: np.ndarray) -> float:
    differences = np.diff(np.asarray(values, dtype=np.float64))
    differences = np.abs(differences[np.isfinite(differences)])
    return float(np.mean(differences)) if differences.size else 1.0


def _nearly_even(values: np.ndarray) -> bool:
    """Whether each pixel lies within half a step of its place on an even
    axis, as positions that were measured, or rounded in a file, do."""
    values = np.asarray(values, dtype=np.float64)
    away = np.abs(values - np.linspace(values[0], values[-1], values.size))
    return bool(np.max(away) <= 0.5 * _axis_step(values))


def _pixel_to_coordinate(values: np.ndarray, index: float) -> float:
    coordinates = np.asarray(values, dtype=np.float64)
    return float(
        np.interp(
            float(index),
            np.arange(coordinates.size, dtype=np.float64),
            coordinates,
        )
    )


def _place_and_eccentricity(pixels: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> tuple[float, float, float]:
    """Centroid x and y and eccentricity of a particle (its ``pixels``, row
    and column) on an uneven axis: from where each pixel lies and how large
    it is. Counted in pixels, a particle from 1.1 to 18 with its first half
    in fine steps had its centre at 2.9."""
    rows, columns = pixels.T
    weights = np.abs(np.diff(y_edges))[rows] * np.abs(np.diff(x_edges))[columns]
    places = np.stack([(0.5 * (edges[1:] + edges[:-1]))[at] for edges, at in ((x_edges, columns), (y_edges, rows))])
    x, y = np.average(places, axis=1, weights=weights)
    # Counted from its first pixel: the mean of one place far from 0 is off it
    # by a rounding, and that was taken for the length of a line.
    spread = np.cov(places - places[:, :1], aweights=weights, ddof=0)
    small, large = np.linalg.eigvalsh(np.atleast_2d(spread))
    return float(x), float(y), float(np.sqrt(np.clip(1.0 - small / large, 0.0, 1.0))) if large > 0.0 else 0.0


# Two parts are cut apart where the way to the ground is shorter between them than in the smaller
# one by more than so many pixels (the neck narrower by twice as many): the tolerance of ImageJ's
# Process > Binary > Watershed (MAXFINDER_TOLERANCE in ij/plugin/filter/EDM.java, github.com/imagej/ImageJ).
NECK = 0.5


def _ridge_heights(distance: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """The distance map, with the height that a top or a ridge has between the
    pixels where it has one: along the middle of a rod at 10° the pixels alone
    go up and down by more than a neck. ``rows`` and ``columns``: the places of
    the pixels, in pixels. As trueEdmHeight in ij/plugin/filter/MaximumFinder.java:
    no point is farther from the ground than a neighbour and the way to it."""
    heights = distance.copy()
    if min(distance.shape) < 3:
        return heights
    here = distance[1:-1, 1:-1]
    found = here + 0.5 * np.hypot(*np.meshgrid(np.gradient(rows)[1:-1], np.gradient(columns)[1:-1], indexing="ij"))
    ridge = np.zeros(here.shape, dtype=bool)
    for down, right in ((0, 1), (1, 1), (1, 0), (1, -1)):
        reach = []
        for way in (1, -1):
            to = tuple(slice(1 + way * step, size - 1 + way * step) for step, size in zip((down, right), distance.shape))
            length = np.hypot(*np.meshgrid(rows[to[0]] - rows[1:-1], columns[to[1]] - columns[1:-1], indexing="ij"))
            reach.append((distance[to], distance[to] + length))
        (one, one_far), (other, other_far) = reach
        across = (here >= one) & (here >= other)
        ridge |= across
        found = np.minimum(found, np.where(across, 0.5 * (one_far + other_far), np.minimum(one_far, other_far)))
    heights[1:-1, 1:-1] = np.where(ridge & (here > 0.0), found, here)
    return heights


def _seeds(distance: np.ndarray, mask: np.ndarray, rows: np.ndarray, columns: np.ndarray, apart: int) -> np.ndarray:
    """The seeds of the separation, numbered as they come: the tops of the
    distance map, ``apart`` pixels from each other at least, from which every
    way to a higher one leads down by more than NECK. Each top was one before,
    and a rod, which has one every few pixels, was cut to pieces."""
    neck = NECK * max(1.0, _axis_step(rows), _axis_step(columns))  # (of the longer side: known no better along it)
    heights = np.where(mask, _ridge_heights(distance, rows, columns), -neck - 1.0)  # (the ground: below every neck)
    # The tops of each particle by itself: looked for in all of them as one, a
    # particle nearer than the peak distance to a larger one, with a gap
    # between the two, got none and was lost.
    peaks = feature.peak_local_max(heights, min_distance=apart, labels=measure.label(mask), exclude_border=False)
    cut = morphology.reconstruction(heights - neck, heights)  # all tops lower by it; flat where one was no higher
    tops = measure.label(morphology.local_maxima(cut), connectivity=2)
    peaks = peaks[tops[tuple(peaks.T)] > 0]
    at = tuple(peaks[np.lexsort(peaks.T[::-1])].T)
    _tops, first, which = np.unique(tops[at], return_index=True, return_inverse=True)
    seeds = np.zeros(distance.shape, dtype=np.int64)
    seeds[at] = np.argsort(np.argsort(first))[which] + 1
    return seeds


def _uneven_distance(mask: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
    """How far the middle of each pixel of ``mask`` lies from the nearest
    pixel that is not of it, by the edges of the pixels on uneven axes."""
    x, y = (0.5 * (edges[1:] + edges[:-1]) for edges in (x_edges, y_edges))
    # Along x: from the last pixel of the ground before it, and to the next one.
    sides = np.sort(np.stack([x_edges[:-1], x_edges[1:]]), axis=0)
    if x[0] > x[-1]:
        before, after = np.where(mask, np.inf, sides[0]), np.where(mask, -np.inf, sides[1])
        before = np.minimum.accumulate(before, axis=1) - x
        after = x - np.maximum.accumulate(after[:, ::-1], axis=1)[:, ::-1]
    else:
        before, after = np.where(mask, -np.inf, sides[1]), np.where(mask, np.inf, sides[0])
        before = x - np.maximum.accumulate(before, axis=1)
        after = np.minimum.accumulate(after[:, ::-1], axis=1)[:, ::-1] - x
    along = np.where(mask, np.maximum(np.minimum(before, after), 0.0), 0.0) ** 2
    # And up and down, row after row, as long as one can still be nearer.
    found = along.copy()
    low, high = np.sort(np.stack([y_edges[:-1], y_edges[1:]]), axis=0)
    for rows in range(1, y.size):
        nearer = False
        for here, there in ((slice(rows, None), slice(None, -rows)), (slice(None, -rows), slice(rows, None))):
            away = np.maximum(np.maximum(low[there] - y[here], y[here] - high[there]), 0.0) ** 2
            if np.any(away < found[here].max(axis=1)):
                nearer = True
                found[here] = np.minimum(found[here], along[there] + away[:, None])
        if not nearer:
            break
    return np.sqrt(np.where(np.isfinite(found), found, 0.0))  # no ground at all: no distance


def _uneven_solidity(pixels: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> float:
    """The area of a particle over that of its convex hull, by the edges of
    the pixels on uneven axes: a straight edge that crosses a change of the
    step is bent when it is counted in pixels. As scikit-image's: the hull
    goes through the middles of the pixels' sides, and holds the pixels whose
    middle is in it."""
    first = pixels.min(axis=0)
    inside = np.zeros(pixels.max(axis=0) - first + 1, dtype=bool)
    inside[tuple((pixels - first).T)] = True
    sides = []
    for edges, start, size in ((y_edges, first[0], inside.shape[0]), (x_edges, first[1], inside.shape[1])):
        own = np.asarray(edges[start:start + size + 1], dtype=np.float64)
        sides.append((own - own[0]) / (own[-1] - own[0]))  # the share stays the same
    y, x = (0.5 * (own[1:] + own[:-1]) for own in sides)
    rows = np.flatnonzero(inside.any(axis=1))  # of each the two ends: the others lie between
    left, right = inside[rows].argmax(axis=1), inside.shape[1] - 1 - inside[rows, ::-1].argmax(axis=1)
    corners = [(sides[1][left], y[rows]), (sides[1][right + 1], y[rows])]
    corners += [(x[ends], sides[0][rows + more]) for ends in (left, right) for more in (0, 1)]
    hull = ConvexHull(np.concatenate([np.stack(some, axis=1) for some in corners]))
    within = np.ones(inside.shape, dtype=bool)
    for along_x, along_y, offset in hull.equations:
        within &= along_x * x[None, :] + along_y * y[:, None] + offset <= 1e-10
    areas = np.outer(np.abs(np.diff(sides[0])), np.abs(np.diff(sides[1])))
    return float(areas[inside].sum() / areas[within | inside].sum())


def _finite_mean(values, period: float | None = None) -> float:
    """The mean of the finite values (NaN when there are none); of angles
    with a ``period`` the circular one."""
    values = np.asarray(values, dtype=np.float64)
    return float(area_statistic(np.where(np.isfinite(values), values, np.nan), period=period))


# The grey levels that an image of small values gets under the rolling ball:
# those of an 8-bit picture, as it has in ImageJ once converted. An image that
# spans more keeps its values: on more levels the ball is flatter and leaves
# more of an uneven light behind (an 8-bit image on 4096: its 9 particles
# came out as 19, the light among them).
_BALL_LEVELS = 255.0


def _rolling_ball_shrink_factor(radius: int) -> int:
    """ImageJ's Subtract Background shrink factors for large balls."""
    if radius <= 10:
        return 1
    if radius <= 30:
        return 2
    if radius <= 100:
        return 4
    return 8


def _rolling_ball(image: np.ndarray, radius: float) -> np.ndarray:
    """scikit-image's ``rolling_ball``, its ball cut to the part that can lie
    over the image. The whole one takes 32 bytes times the radius squared: 260 GB
    for a radius of 90 000, and the system ended athina."""
    reach = [min(int(np.ceil(radius)), size - 1) for size in image.shape]
    y, x = (np.arange(-r, r + 1, dtype=np.float64) for r in reach)
    squares = y[:, None] ** 2 + x**2
    ball = np.sqrt(np.clip(radius**2 - squares, 0.0, None))
    ball[np.sqrt(squares) > radius] = np.inf
    return restoration.rolling_ball(image, kernel=ball)


def _within(mask: np.ndarray, radius: int) -> np.ndarray:
    """The pixels no further than ``radius`` from one of ``mask``, which goes
    on mirrored beyond the edges: scikit-image's dilation by a disk. By the
    distances, as its table for the disk grows with the fourth power of the
    radius (10 GB at 100)."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    around = np.pad(mask, radius, mode="symmetric")
    near = ndi.distance_transform_edt(~around) <= radius
    return near[radius:-radius, radius:-radius]


def opened(mask: np.ndarray, radius: int) -> np.ndarray:
    """``morphology.opening(mask, disk(radius))``, radius 1 or more."""
    return _within(~_within(~mask, radius), radius)


def closed(mask: np.ndarray, radius: int) -> np.ndarray:
    """``morphology.closing(mask, disk(radius))``, radius 1 or more."""
    return ~_within(~_within(mask, radius), radius)


def rolling_ball_background(image: np.ndarray, radius: int) -> np.ndarray:
    """Rolling-ball background, fast for large radii.

    As ImageJ's Subtract Background does, a large ball rolls over a shrunken
    copy of the image (each block replaced by its minimum), and the result is
    interpolated back to full size. Small balls use the full image.
    """
    radius = int(radius)
    factor = _rolling_ball_shrink_factor(radius)
    if factor == 1 or min(image.shape) < 4 * factor:
        return _rolling_ball(image, radius)
    height, width = image.shape
    pad_y, pad_x = (-height) % factor, (-width) % factor
    padded = np.pad(image, ((0, pad_y), (0, pad_x)), mode="edge")
    small = padded.reshape(
        padded.shape[0] // factor, factor, padded.shape[1] // factor, factor
    ).min(axis=(1, 3))
    small_background = _rolling_ball(small, radius / factor)
    # Block centres sit at (i + 0.5) * factor - 0.5 in full-size pixels.
    rows = (np.arange(height) + 0.5) / factor - 0.5
    cols = (np.arange(width) + 0.5) / factor - 0.5
    grid_y, grid_x = np.meshgrid(rows, cols, indexing="ij")
    background = ndi.map_coordinates(
        small_background, [grid_y, grid_x], order=1, mode="nearest"
    )
    # Never above the image: the corrected image stays non-negative.
    return np.minimum(background, image)


def _less_background(image: np.ndarray, radius: int) -> np.ndarray:
    """``image`` without its rolling-ball background. The ball is as high, in
    grey levels, as it is wide in pixels. Rolled over the values as they are, it
    was a needle under a normalised image and rose into the particles: they
    fell to pieces, and not in the same image in counts. So an image that
    spans less than ``_BALL_LEVELS`` is stretched to them for the ball; one
    that spans more is taken as it is, as before. Nor does the ball sink into
    a dead pixel: the hole, as wide as the ball, was the only particle found.
    Only such a pixel is lifted for it, to the level that three of the 3 × 3
    around it reach: one that lies three times as far below that as all but a
    thousandth of the pixels do, and by more than a fiftieth of the range,
    as the dips of a smoothed image do not. With those of the noise lifted
    too, the ball lay higher all over. (Not by ``without_strays``: a pixel
    that hardly widens the range is a hole for the ball all the same.)"""
    third = ndi.rank_filter(image, 2, size=3, mode="mirror")
    depth = third - image
    dead = depth > max(3.0 * np.quantile(depth, 0.999, method="lower"), 0.02 * np.ptp(third))
    ground = np.where(dead, third, image)
    grey = without_strays(ground)[0]  # one hot pixel does not count
    low, high = float(grey.min()), float(grey.max())
    unit = 1.0 if is_flat(low, high) else min(1.0, (high - low) / _BALL_LEVELS)
    return (image / unit - rolling_ball_background(ground / unit, radius)) * unit


@dataclass
class ParticleAnalysisResult:
    """One segmentation result and its measured particle table."""

    labels: np.ndarray
    processed_image: np.ndarray
    threshold: float | np.ndarray
    measurements: list[dict]
    parameters: dict


def _clear_empty_border(mask: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Particles touching an empty (NaN) region that reaches the image's edge,
    as drift correction leaves: that is the image's real border. Empty pixels
    enclosed by values are not border."""
    empty = ~np.asarray(finite, dtype=bool)
    if not empty.any() or not mask.any():
        return mask
    regions, _count = ndi.label(empty)
    edge = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    edge = edge[edge > 0]
    if edge.size == 0:
        return mask
    outside = ndi.binary_dilation(np.isin(regions, edge), structure=np.ones((3, 3), bool))
    particles, _count = ndi.label(mask, structure=np.ones((3, 3), bool))
    touching = np.unique(particles[outside & mask])
    touching = touching[touching > 0]
    return mask & ~np.isin(particles, touching)


def analyze_particles(
    image: np.ndarray,
    *,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    polarity: str = "bright",
    threshold_method: str = "otsu",
    manual_threshold: float = 0.0,
    local_block_size: int = 31,
    local_offset: float = 0.0,
    gaussian_sigma: float = 1.0,
    background_radius: int = 0,
    min_area: int = 10,
    max_area: int = 0,
    opening_radius: int = 0,
    closing_radius: int = 0,
    fill_holes: bool = True,
    exclude_border: bool = True,
    watershed_enabled: bool = True,
    peak_distance: int = 5,
    watershed_compactness: float = 0.0,
    one_unit: bool = True,
    period: float | None = None,
) -> ParticleAnalysisResult:
    """Segment and measure particles using robust morphology and watershed.

    ``one_unit``: x and y are in the same unit, so that lengths along them
    compare (not deg against eV). ``period``: that of the values when they are
    angles (image_operations.angle_period), for the circular mean of a
    particle."""
    source = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(source)
    if not finite.any():
        raise ValueError("The selected image contains no finite values.")
    # Pixels without a value as their nearest neighbours, as Filter does: with
    # the image's median there, on a bright side of an uneven image, the
    # rolling ball sank into the edge that a drift correction left empty, and
    # the pixels beside it became particles.
    processed = nearest_fill(source, ~finite)
    sigma = float(gaussian_sigma)
    if sigma < 0.0 or not np.isfinite(sigma):
        raise ValueError("Gaussian sigma must be non-negative.")
    dark = str(polarity).casefold() == "dark"
    if int(background_radius) > 0:
        # The ball rolls on the side away from the particles: from above for
        # dark ones. From below it sank into them, and the background stayed.
        side = -1.0 if dark else 1.0
        processed = side * _less_background(side * processed, int(background_radius))
    method = str(threshold_method).casefold()
    without, strays = without_strays(processed)
    if sigma > 0.0:
        processed = filters.gaussian(
            processed,
            sigma=sigma,
            preserve_range=True,
        )
        if strays:
            without = filters.gaussian(without, sigma=sigma, preserve_range=True)
    if not strays:
        without = processed
    # These have a histogram, which one hot pixel spoils.
    by_histogram = method in ("otsu", "yen", "triangle")
    scale = without if by_histogram else processed

    threshold_functions = {
        "otsu": otsu_border,
        "yen": yen_border,
        "triangle": triangle_border,
        "li": filters.threshold_li,
    }
    block_size = int(local_block_size)
    if method == "manual":
        threshold = float(manual_threshold)
    elif method == "local":
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("Local threshold block size must be odd and >= 3.")
        maximum = min(processed.shape)
        if block_size > maximum:
            block_size = maximum if maximum % 2 else maximum - 1
        if block_size < 3:
            raise ValueError("The image is too small for local thresholding.")
        threshold = filters.threshold_local(
            processed,
            block_size=block_size,
            method="gaussian",
            offset=float(local_offset),
        )
    elif method in threshold_functions:
        low, high = float(scale[finite].min()), float(scale[finite].max())
        if is_flat(low, high):  # no particle
            threshold = low if dark else high
        else:
            threshold = float(threshold_functions[method](scale[finite]))
    else:
        raise ValueError(f"Unsupported threshold method: {threshold_method}")

    if method == "manual":  # itself counted in, as in Threshold and Segment domains
        mask = processed <= threshold if dark else processed >= threshold
    else:  # these lie between grey levels, or at the one of a flat image or area
        mask = processed < threshold if dark else processed > threshold
    mask &= finite
    ground = finite & ~mask
    if int(opening_radius) > 0:
        mask = opened(mask, int(opening_radius))
    if int(closing_radius) > 0:
        mask = closed(mask, int(closing_radius))
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    initial_labels = measure.label(mask)
    component_sizes = np.bincount(initial_labels.ravel())
    keep = component_sizes >= max(1, int(min_area))
    keep[0] = False
    mask = keep[initial_labels]
    if exclude_border:
        mask = segmentation.clear_border(mask)
        mask = _clear_empty_border(mask, finite)

    dx = _axis_step(x_coords)
    dy = _axis_step(y_coords)
    uneven = is_uneven(x_coords) or is_uneven(y_coords)
    # The edges of the pixels give distances and a hull only where both axes
    # run one way (centre, area and perimeter go on as before where one does not).
    by_edges = uneven and runs_one_way(x_coords) and runs_one_way(y_coords)
    # Square pixels (to 1 %), whichever of the two steps is the longer one.
    alike = abs(dx - dy) <= 0.01 * max(dx, dy)
    if watershed_enabled and np.any(mask):
        # Where the pixels are not square, distances as they are on the
        # image, in sides of a square pixel of the same area: counted in pixels
        # a round particle is an oval, and was cut like two that touch.
        side = np.sqrt(dx * dy)
        oblong = one_unit and side > 0.0 and not alike
        sampling = (dy / side, dx / side) if oblong else (1.0, 1.0)
        rows, columns = (step * np.arange(size) for step, size in zip(sampling, mask.shape))
        if one_unit and by_edges and side > 0.0 and not (_nearly_even(x_coords) and _nearly_even(y_coords)):
            # By the mean steps a round particle was cut to pieces where the
            # steps are finer or coarser.
            x_edges, y_edges = _coord_edges(x_coords), _coord_edges(y_coords)
            distance = _uneven_distance(mask, x_edges, y_edges) / side
            rows, columns = (0.5 * np.abs(edges[1:] + edges[:-1] - 2.0 * edges[0]) / side for edges in (y_edges, x_edges))
        else:
            distance = ndi.distance_transform_edt(mask, sampling=sampling)
        markers = _seeds(distance, mask, rows, columns, max(1, int(peak_distance)))
        labels = (
            segmentation.watershed(
                -distance,
                markers,
                mask=mask,
                compactness=max(0.0, float(watershed_compactness)),
            )
            if int(np.max(markers)) > 0
            else measure.label(mask)
        )
        # The flooding goes from side to side only: what hangs on a particle
        # by a corner belongs to it too, as without the separation.
        if np.any(mask & (labels == 0)):
            labels = segmentation.watershed(-distance, labels, connectivity=2, mask=mask)
    else:
        labels = measure.label(mask)

    minimum_area = max(1, int(min_area))
    maximum_area = int(max_area)
    # Area filter in one pass (no per-particle scan of the whole image).
    areas = np.bincount(labels.ravel())
    drop = areas < minimum_area
    if maximum_area > 0:
        drop |= areas > maximum_area
    drop[0] = True
    labels = np.where(drop[labels], 0, labels)
    labels, _, _ = segmentation.relabel_sequential(labels)

    pixel_area = dx * dy
    # Each pixel's own area, from its edges: on an uneven axis every
    # particle had the mean pixel's (both of 6 × 6 px: 10.1 for 1.8 and 18).
    x_edges, y_edges = _coord_edges(x_coords), _coord_edges(y_coords)
    pixel_areas = np.outer(np.abs(np.diff(y_edges)), np.abs(np.diff(x_edges)))
    length_scale = float(np.sqrt(pixel_area))
    # A perimeter is counted along the pixels' sides and diagonals: a length
    # only where they are square (the 1 % are as exact as the count). On an axis
    # that is nearly even it is as exact as on an even one. A step of 0.1 µm
    # is not as long as one of 0.1 nm, nor as one of 0.1 eV.
    square = one_unit and alike and (
        not uneven or (_nearly_even(x_coords) and _nearly_even(y_coords))
    )
    measurements = []
    for region, calibrated in zip(
        measure.regionprops(labels, intensity_image=source),
        measure.regionprops(labels, spacing=(dy, dx)),
    ):
        perimeter_px = float(region.perimeter_crofton) if square else float("nan")
        area_px = float(region.area)
        area = float(pixel_areas[region.coords[:, 0], region.coords[:, 1]].sum())
        if uneven:
            centre_x, centre_y, eccentricity = _place_and_eccentricity(region.coords, x_edges, y_edges)
        else:
            centroid_y, centroid_x = region.centroid
            centre_x = _pixel_to_coordinate(x_coords, centroid_x)
            centre_y = _pixel_to_coordinate(y_coords, centroid_y)
            eccentricity = float((region if dx == dy else calibrated).eccentricity)
        if not one_unit:  # a shape needs lengths that compare
            eccentricity = float("nan")
        measurements.append(
            {
                "label": int(region.label),
                "area_px": area_px,
                "area": area,
                "equivalent_diameter": float(2.0 * np.sqrt(area / np.pi)),
                "centroid_x": centre_x,
                "centroid_y": centre_y,
                "perimeter": perimeter_px * length_scale,
                "circularity": (
                    float(4.0 * np.pi * area_px / perimeter_px**2)
                    if perimeter_px > 0.0
                    else float("nan")
                ),
                "eccentricity": eccentricity,
                "solidity": _uneven_solidity(region.coords, x_edges, y_edges) if by_edges else float(region.solidity),
                # Over the particle's pixels that have a value: filled holes
                # and closing can take in pixels without one (NaN).
                "mean_intensity": _finite_mean(region.image_intensity[region.image], period),
            }
        )
    parameters = {
        "polarity": str(polarity),
        "threshold_method": method,
        "manual_threshold": float(manual_threshold),
        "local_block_size": block_size,  # the one used: a small image takes less
        "local_offset": float(local_offset),
        "gaussian_sigma": sigma,
        "background_radius_px": int(background_radius),
        "min_area_px": int(min_area),
        "max_area_px": maximum_area,
        "opening_radius_px": int(opening_radius),
        "closing_radius_px": int(closing_radius),
        "fill_holes": bool(fill_holes),
        "exclude_border": bool(exclude_border),
        "watershed": bool(watershed_enabled),
        "peak_distance_px": int(peak_distance),
        "watershed_compactness": float(watershed_compactness),
        "pixel_size": {"x": dx, "y": dy},
        "particle_count": len(measurements),
        **_contrast_to_noise(without - threshold, labels, ground, dark=dark),
        **period_record(period),
        **({"stray_pixels": strays} if strays and by_histogram else {}),
    }
    return ParticleAnalysisResult(
        labels=np.asarray(labels, dtype=np.int32),
        processed_image=np.asarray(processed, dtype=np.float64),
        threshold=threshold,
        measurements=measurements,
        parameters=parameters,
    )


def _contrast_to_noise(above: np.ndarray, labels: np.ndarray, ground: np.ndarray, *, dark: bool) -> dict[str, float]:
    """``contrast_to_noise``, how far a particle stands out (the median of
    all): its mean ``above`` the threshold, less that of the pixels on the
    other side of it (``ground``), over their standard deviation. (Above the
    threshold, as a local one follows uneven light.) {} where there is
    nothing to compare."""
    count = int(labels.max(initial=0))
    if not count or not ground.any():
        return {}
    around = above[ground]
    means = ndi.mean(above, labels, np.arange(1, count + 1))
    spread = float(around.std())
    away = float(np.median(means) - around.mean()) * (-1.0 if dark else 1.0)
    return {"contrast_to_noise": away / spread} if spread > 0.0 else {}


# Pieces of plain noise stand out by 2.0 to 2.5, particles that are there by 4.7
# and more, also when they cover a third of the image.
CLEAR_CONTRAST_TO_NOISE = 3.5


def doubtful_particles(parameters: dict) -> str:
    """What the status line and the record say when the particles may be none:
    every threshold cuts noise into hundreds of pieces. "" else."""
    contrast = float(parameters.get("contrast_to_noise", np.nan))
    if not contrast < CLEAR_CONTRAST_TO_NOISE:
        return ""
    return (
        f"The particles hardly stand out ({contrast:.1f} times the noise): they may be noise or uneven light. "
        "Try a larger Gaussian sigma or the rolling ball."
    )


def label_stack(source: ImageStack, layer: int, labels: np.ndarray) -> ImageStack:
    """Create a one-layer calibrated label-map stack."""
    # With the layer's own metadata: with those of every layer the map did not
    # say which image it was made of, and had no one FoV rotation.
    layers = select_stack_layers(source, [int(layer)], source_name=source.name)
    data_array = layers.data_array.copy(deep=True)
    data_array.data = np.asarray(labels, dtype=np.int32)[np.newaxis, :, :]
    data_array.attrs.pop("units", None)  # the particles' numbers have none
    return ImageStack.from_xarray(
        data_array,
        name=source.name,
        source_path=source.source_path,
    )


class _NumberItem(QTableWidgetItem):
    """A cell of the particle table: empty without a value (NaN), and sorted
    by its number (as text, 81 comes after 613)."""

    def __init__(self, value: float) -> None:
        super().__init__(
            str(value) if isinstance(value, int) else "" if np.isnan(value) else f"{value:.7g}"
        )
        self.setData(Qt.ItemDataRole.UserRole, value)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        first, second = (item.data(Qt.ItemDataRole.UserRole) for item in (self, other))
        # One without a value counts as the smallest.
        return bool(first < second or (first != first and second == second))


class ParticleAnalysisWindow(QMainWindow):
    """Interactive particle segmentation, inspection, and export panel."""

    save_requested = pyqtSignal(str, object, object)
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
        # The dataset's values as they are now: Update and Save take them.
        self._stack_provider = stack_provider
        self.current_layer = max(
            0,
            min(int(initial_layer), stack.n_images - 1),
        )
        self.result: ParticleAnalysisResult | None = None
        self._image_rect = QRectF()  # where the image and overlays are drawn
        self.setWindowTitle(f"Particle analysis - {stack.name}")
        self.resize(1450, 850)

        panel = QWidget()
        outer = QVBoxLayout(panel)
        controls = QHBoxLayout()
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, stack.n_images - 1)
        self.spin_layer.setValue(self.current_layer)
        self.cmb_polarity = QComboBox()
        self.cmb_polarity.addItem("Bright particles", "bright")
        self.cmb_polarity.addItem("Dark particles", "dark")
        self.cmb_threshold = QComboBox()
        for text, value in (
            ("Otsu", "otsu"),
            ("Yen", "yen"),
            ("Triangle", "triangle"),
            ("Li", "li"),
            ("Adaptive local", "local"),
            ("Manual", "manual"),
        ):
            self.cmb_threshold.addItem(text, value)
        self.spin_manual = ExactDoubleSpinBox(8)
        self.spin_manual.setToolTip(
            "Bright particles are the pixels at this value and above, dark ones those at it and below"
        )
        self.spin_local_block = QSpinBox()
        self.spin_local_block.setRange(3, 9999)
        self.spin_local_block.setSingleStep(2)
        self.spin_local_block.setValue(31)
        self.spin_local_offset = ExactDoubleSpinBox(6)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 1000.0)
        self.spin_sigma.setValue(1.0)
        self.spin_sigma.setDecimals(2)
        self.spin_background = QSpinBox()
        self.spin_background.setRange(0, 100000)
        self.spin_background.setValue(0)
        self.spin_background.setToolTip(
            "Rolling-ball radius in pixels, of a ball under bright particles and over\n"
            "dark ones. Zero disables background removal."
        )
        self.spin_min_area = QSpinBox()
        self.spin_min_area.setRange(1, 1_000_000_000)
        self.spin_min_area.setValue(10)
        self.spin_max_area = QSpinBox()
        self.spin_max_area.setRange(0, 1_000_000_000)
        self.spin_max_area.setValue(0)
        self.spin_max_area.setSpecialValueText("No maximum")
        self.spin_opening = QSpinBox()
        self.spin_opening.setRange(0, 1000)
        self.spin_closing = QSpinBox()
        self.spin_closing.setRange(0, 1000)
        self.chk_fill_holes = QCheckBox("Fill holes")
        self.chk_fill_holes.setChecked(True)
        self.chk_border = QCheckBox("Exclude border particles")
        self.chk_border.setChecked(True)
        self.chk_watershed = QCheckBox("Separate touching particles")
        self.chk_watershed.setChecked(True)
        self.chk_watershed.setToolTip(
            "Pixels that touch at a side or a corner are one particle; ticked, it is cut "
            "where it is narrow"
        )
        self.spin_peak_distance = QSpinBox()
        self.spin_peak_distance.setRange(1, 10000)
        self.spin_peak_distance.setValue(5)
        self.spin_compactness = QDoubleSpinBox()
        self.spin_compactness.setRange(0.0, 1e6)
        self.spin_compactness.setDecimals(3)
        # Two columns of settings leave the height to the image.
        for column in (
            (
                ("Layer", self.spin_layer),
                ("Polarity", self.cmb_polarity),
                ("Threshold", self.cmb_threshold),
                ("Manual threshold", self.spin_manual),
                ("Local block size", self.spin_local_block),
                ("Local offset", self.spin_local_offset),
                ("Gaussian sigma", self.spin_sigma),
            ),
            (
                ("Rolling-ball radius", self.spin_background),
                ("Minimum area (px)", self.spin_min_area),
                ("Maximum area (px)", self.spin_max_area),
                ("Opening radius", self.spin_opening),
                ("Closing radius", self.spin_closing),
                ("Watershed peak distance", self.spin_peak_distance),
                ("Watershed compactness", self.spin_compactness),
            ),
        ):
            form = QFormLayout()
            for label, widget in column:
                form.addRow(label, widget)
            controls.addLayout(form)
            controls.addSpacing(12)
        options = QVBoxLayout()
        options.addWidget(self.chk_fill_holes)
        options.addWidget(self.chk_border)
        options.addWidget(self.chk_watershed)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 255)
        self.opacity_slider.setValue(115)
        options.addWidget(QLabel("Overlay opacity"))
        options.addWidget(self.opacity_slider)
        options.addStretch()
        self.btn_update = ToolButton("Update", "run", tooltip="Update analysis")
        self.btn_save = ToolButton(
            "Save map", "save", primary=True,
            tooltip="Save the particle map to the Data Browser",
        )
        self.btn_export = ToolButton(
            "Export CSV", "export", tooltip="Export the measurements to CSV…"
        )
        self.toolbar = Toolbar()
        self.toolbar.add_group(self.btn_update)
        self.toolbar.add_end(self.btn_export, self.btn_save)
        controls.addLayout(options)
        controls.addStretch()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.graphics)
        self.image_plot = self.graphics.addPlot(
            row=0,
            col=0,
            title="Detected particles",
            axisItems=image_axis_items("left", "top"),
        )
        self.image_plot.invertY(True)
        put_x_axis_on_top(self.image_plot)
        # Square pixels, so particles keep their shape. Axes in different
        # units cannot be compared: such images fill the plot.
        if same_unit(stack.axis_units("x"), stack.axis_units("y")):
            self.image_plot.setAspectLocked(True, ratio=1.0)
        self.image_item = VisibleHistogramImageItem(axisOrder="row-major")
        self.overlay_item = FiniteLevelsImageItem(axisOrder="row-major")
        self.highlight_item = FiniteLevelsImageItem(axisOrder="row-major")
        self.overlay_item.setZValue(10)
        self.highlight_item.setZValue(11)
        self.image_plot.addItem(self.image_item)
        self.image_plot.addItem(self.overlay_item)
        self.image_plot.addItem(self.highlight_item)
        self.hist_plot = self.graphics.addPlot(
            row=1,
            col=0,
            title="Equivalent diameter distribution",
            axisItems=look_axes(),
        )
        self.hist_look = GraphLook(self, self.hist_plot, scales=False)  # (pyqtgraph's bars know no log)
        # The image gets three times the height of the histogram.
        self.graphics.ci.layout.setRowStretchFactor(0, 3)
        self.graphics.ci.layout.setRowStretchFactor(1, 1)
        self.table = QTableWidget()
        self.table.setColumnCount(len(PARTICLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(PARTICLE_COLUMNS)
        # Measured numbers (⌘C copies a cell): typed over, the table showed
        # what neither Save map nor Export CSV had.
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        splitter.addWidget(self.graphics)
        splitter.addWidget(self.table)
        splitter.setSizes([900, 500])
        self.status = plain_label()
        self.status.setWordWrap(True)
        set_label_role(self.status, "hint")
        outer.addWidget(self.toolbar)
        outer.addLayout(controls)
        outer.addWidget(splitter, stretch=1)
        outer.addWidget(self.status)
        self.setCentralWidget(panel)
        self._layer_wheel_filter = install_layer_wheel_control(
            self.graphics,
            lambda step: self.spin_layer.setValue(
                self.spin_layer.value() + step
            ),
            enabled=lambda: self.stack.n_images > 1,
        )

        self.btn_update.clicked.connect(self.update_analysis)
        self.btn_save.clicked.connect(self.save_particle_map)
        self.btn_export.clicked.connect(self.export_csv)
        self.spin_layer.valueChanged.connect(self._layer_changed)
        self.cmb_threshold.currentIndexChanged.connect(
            self._update_threshold_controls
        )
        self.chk_watershed.toggled.connect(
            self._update_watershed_controls
        )
        self.opacity_slider.valueChanged.connect(self._update_overlay)
        self.table.itemSelectionChanged.connect(
            self._highlight_table_selection
        )
        self.image_plot.scene().sigMouseClicked.connect(
            self._image_clicked
        )
        self._update_threshold_controls()
        self._update_watershed_controls()
        self._initialize_manual_threshold()
        self.update_analysis()

    def _initialize_manual_threshold(self) -> None:
        """Manual starts from Otsu's level of the image, or, when a rolling
        ball took its background away, from the level used without it: that
        of the image lies far above all that is left, and found nothing."""
        image, used = np.asarray(self.stack.data[self.current_layer], dtype=float), None
        if self.result is not None and self.result.parameters["background_radius_px"]:
            image = self.result.processed_image
            if np.ndim(self.result.threshold) == 0:  # Local has a level a pixel
                used = float(self.result.threshold)
        image, _strays = without_strays(image)
        finite = image[np.isfinite(image)]
        if finite.size:
            low, high = float(finite.min()), float(finite.max())
            flat = is_flat(low, high)
            # To 8 decimals, and more for small values: a millionth of their
            # range (Otsu's 3e-11 A became 0, and the mask took every pixel).
            span = abs(high) if flat else high - low
            decimals = max(8, 6 - int(np.floor(np.log10(span)))) if span > 0.0 else 8
            if used is None:
                used = high if flat else float(otsu_border(finite))
            self.spin_manual.set_rounded(used, decimals)
        self._manual_start = self.spin_manual.value()

    def parameters(self) -> dict:
        """Return the current segmentation controls."""
        return {
            "polarity": str(self.cmb_polarity.currentData()),
            "threshold_method": str(self.cmb_threshold.currentData()),
            "manual_threshold": float(self.spin_manual.value()),
            "local_block_size": int(self.spin_local_block.value()),
            "local_offset": float(self.spin_local_offset.value()),
            "gaussian_sigma": float(self.spin_sigma.value()),
            "background_radius": int(self.spin_background.value()),
            "min_area": int(self.spin_min_area.value()),
            "max_area": int(self.spin_max_area.value()),
            "opening_radius": int(self.spin_opening.value()),
            "closing_radius": int(self.spin_closing.value()),
            "fill_holes": bool(self.chk_fill_holes.isChecked()),
            "exclude_border": bool(self.chk_border.isChecked()),
            "watershed_enabled": bool(self.chk_watershed.isChecked()),
            "peak_distance": int(self.spin_peak_distance.value()),
            "watershed_compactness": float(
                self.spin_compactness.value()
            ),
        }

    def _take_present_values(self) -> bool:
        """Go on with the dataset's values as they are now: processed since
        the window opened, it was measured as it had been. True when they
        are others."""
        present = self._stack_provider() if self._stack_provider is not None else None
        if present is None or present is self.stack:  # None: no longer there
            return False
        self.stack = present
        self.current_layer = min(self.current_layer, present.n_images - 1)
        with signals_blocked(self.spin_layer):
            self.spin_layer.setRange(0, present.n_images - 1)
            self.spin_layer.setValue(self.current_layer)
        if self.cmb_threshold.currentData() != "manual":  # one typed stays
            self._initialize_manual_threshold()
        return True

    def update_analysis(self) -> None:
        """Run segmentation, refresh overlays, diagnostics, and measurements."""
        error = None
        changed = False
        QApplication.setOverrideCursor(wait_cursor())
        try:
            try:
                changed = self._take_present_values()
                self.result = analyze_particles(
                    self.stack.data[self.current_layer],
                    x_coords=self.stack.x_coords,
                    y_coords=self.stack.y_coords,
                    period=angle_period(self.stack),
                    one_unit=same_unit(self.stack.axis_units("x"), self.stack.axis_units("y")),
                    **self.parameters(),
                )
            except ValueError as exc:
                error = str(exc)
                # Not the particles found before, on another layer maybe:
                # Save stored them as this layer's.
                self.result = None
                self._update_images()
                self.overlay_item.clear()
                self.table.setRowCount(0)
                self.hist_plot.clear()
                self.status.setText(error)
            else:
                self._update_images()
                self._update_table()
                self._update_histogram()
                # One typed stays, also while another method is tried.
                if self.cmb_threshold.currentData() != "manual" and self.spin_manual.value() == self._manual_start:
                    self._initialize_manual_threshold()
        finally:
            QApplication.restoreOverrideCursor()
        if error is not None:
            QMessageBox.warning(self, "Cannot analyze particles", error)
            return
        areas = [row["area"] for row in self.result.measurements]
        area_text = (
            f", mean calibrated area {np.mean(areas):.6g}"
            if areas
            else ""
        )
        self.status.setText(
            ("The dataset changed: its current data are used. " if changed else "")
            + f"Detected {len(areas)} particle(s){area_text}"
            f"{strays_note(self.result.parameters.get('stray_pixels', 0))}. "
            + (doubtful_particles(self.result.parameters) or "Click a particle or table row to highlight it.")
        )

    def _update_images(self) -> None:
        x_edges = _coord_edges(self.stack.x_coords)
        y_edges = _coord_edges(self.stack.y_coords)
        self._image_rect = QRectF(
            float(x_edges[0]),
            float(y_edges[0]),
            float(x_edges[-1] - x_edges[0]),
            float(y_edges[-1] - y_edges[0]),
        )
        image = np.asarray(self.stack.data[self.current_layer])
        # Levels of its own finite values: a layer without any has none, and
        # the item cannot paint floats without levels.
        finite = image[np.isfinite(image)] if image.dtype.kind == "f" else image
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        self.image_item.setImage(image, levels=(low, high if high > low else low + 1.0))
        self.image_item.setRect(self._image_rect)
        # Each pixel at its own place on an uneven axis: a click takes the
        # particle at that x and y, and took another one than was drawn there.
        self.image_item.set_axes(self.stack.x_coords, self.stack.y_coords)
        self.image_plot.setLabel("top", self.stack.axis_label("x"))
        self.image_plot.setLabel("left", self.stack.axis_label("y"))
        self._update_overlay()
        self.highlight_item.clear()
        self.image_plot.autoRange()

    def _update_overlay(self) -> None:
        if self.result is None:
            return
        labels = self.result.labels
        boundaries = segmentation.find_boundaries(labels, mode="outer")
        overlay = np.zeros((*labels.shape, 4), dtype=np.uint8)
        overlay[labels > 0] = (0, 190, 255, self.opacity_slider.value())
        overlay[boundaries] = (255, 45, 45, 255)
        self.overlay_item.setImage(self._on_the_axes(overlay), autoLevels=False)
        # setRect scales by the image size, so the image must be set first.
        self.overlay_item.setRect(self._image_rect)

    def _on_the_axes(self, colours: np.ndarray) -> np.ndarray:
        """Pixels of colour as set_axes paints the image's: as they are, but
        on an uneven axis each as wide as its own cell."""
        x, y = self.stack.x_coords, self.stack.y_coords
        return colours[np.ix_(even_grid(y), even_grid(x))] if is_uneven(x) or is_uneven(y) else colours

    def _update_table(self) -> None:
        # (The selection is of rows: what was chosen is another particle once
        # the rows were filled anew and sorted.)
        self.table.clearSelection()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.result.measurements))
        for row_index, record in enumerate(self.result.measurements):
            for column_index, key in enumerate(PARTICLE_COLUMNS):
                self.table.setItem(row_index, column_index, _NumberItem(record[key]))
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)

    def _update_histogram(self) -> None:
        self.hist_plot.clear()
        diameters = np.asarray(
            [
                row["equivalent_diameter"]
                for row in self.result.measurements
            ],
            dtype=np.float64,
        )
        if diameters.size:
            if is_flat(float(diameters.min()), float(diameters.max())):
                # Of one size but for their last digits: numpy makes no bins
                # of such a range, and the window did not open.
                diameters = np.full(diameters.size, diameters.mean())
            counts, edges = np.histogram(
                diameters,
                bins=min(30, max(5, int(np.sqrt(diameters.size)))),
            )
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.hist_plot.addItem(
                pg.BarGraphItem(
                    x=centers,
                    height=counts,
                    width=0.9 * np.diff(edges),
                    brush=pg.mkBrush(33, 150, 243, 120),
                    pen=pg.mkPen("#1565c0", width=1),
                )
            )
        x_unit, y_unit = self.stack.axis_units("x"), self.stack.axis_units("y")
        # Of an area in eV·µm the diameter is no number of eV.
        unit = (x_unit or y_unit) if same_unit(x_unit, y_unit) else f"√({x_unit or 'px'}·{y_unit or 'px'})"
        self.hist_plot.setLabel(
            "bottom",
            f"Equivalent diameter ({unit})" if unit else "Equivalent diameter",
        )
        self.hist_plot.setLabel("left", "Count")

    def _highlight_label(self, label: int) -> None:
        if self.result is None or int(label) <= 0:
            self.highlight_item.clear()
            return
        mask = self.result.labels == int(label)
        overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
        overlay[mask] = (255, 235, 59, 190)
        self.highlight_item.setImage(self._on_the_axes(overlay), autoLevels=False)
        self.highlight_item.setRect(self._image_rect)

    def _selected_label(self) -> int:
        """The label of the particle chosen in the table, 0 without one."""
        selected = self.table.selectedItems()
        return int(self.table.item(selected[0].row(), 0).data(Qt.ItemDataRole.UserRole)) if selected else 0

    def _select_label(self, label: int) -> None:
        """Choose the particle ``label`` in the table, in whatever row it is."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if int(item.data(Qt.ItemDataRole.UserRole)) == label:
                self.table.selectRow(row)
                break

    def _highlight_table_selection(self) -> None:
        self._highlight_label(self._selected_label())

    def _image_clicked(self, event) -> None:
        if self.result is None:
            return
        position = event.scenePos()
        if not self.image_plot.sceneBoundingRect().contains(position):
            return
        point = self.image_plot.vb.mapSceneToView(position)
        x_index = nearest_pixel(self.stack.x_coords, point.x())
        y_index = nearest_pixel(self.stack.y_coords, point.y())
        label = int(self.result.labels[y_index, x_index])
        if label <= 0:
            self.table.clearSelection()
            return
        self._select_label(label)
        self.table.scrollToItem(self.table.selectedItems()[0])

    def _layer_changed(self, layer: int) -> None:
        self.current_layer = int(layer)
        if self.cmb_threshold.currentData() != "manual":  # one typed stays
            self._initialize_manual_threshold()
        self.update_analysis()

    def _update_threshold_controls(self) -> None:
        method = str(self.cmb_threshold.currentData())
        self.spin_manual.setEnabled(method == "manual")
        for widget in (self.spin_local_block, self.spin_local_offset):
            widget.setEnabled(method == "local")

    def _update_watershed_controls(self) -> None:
        enabled = self.chk_watershed.isChecked()
        self.spin_peak_distance.setEnabled(enabled)
        self.spin_compactness.setEnabled(enabled)

    def save_particle_map(self) -> None:
        """Save labels and the measurement table as a derived dataset."""
        self.update_analysis()
        if self.result is None:
            return
        stack = label_stack(
            self.stack,
            self.current_layer,
            self.result.labels,
        )
        metadata = {
            "source_layer": int(self.current_layer),
            "parameters": self.result.parameters,
            **({"note": note} if (note := doubtful_particles(self.result.parameters)) else {}),
            "measurements": self.result.measurements,
            "axis_units": {
                "x": self.stack.axis_units("x"),
                "y": self.stack.axis_units("y"),
                "area": (
                    f"{self.stack.axis_units('x')}*"
                    f"{self.stack.axis_units('y')}"
                ).strip("*"),
            },
        }
        self.save_requested.emit(self.item_id, stack, metadata)

    def export_csv(self) -> None:
        """Export the calibrated measurement table to CSV, measured on the
        dataset as it is now, as Save does: after it was processed, the file
        held the particles of its earlier values."""
        before = self.stack
        view = self.image_plot.vb.viewRange()
        chosen = self._selected_label()
        self.update_analysis()
        if self.result is None:  # it said why
            return
        if self.stack is before:
            # Writing a file leaves what is looked at as it is: measuring
            # again showed the whole image, without the chosen particle's mark.
            self.image_plot.vb.setRange(xRange=view[0], yRange=view[1], padding=0)
            self._select_label(chosen)

        def write(path: Path) -> None:
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=PARTICLE_COLUMNS)
                writer.writeheader()
                writer.writerows(
                    {key: "" if value != value else value for key, value in row.items()}  # NaN
                    for row in self.result.measurements
                )

        destination = save_csv(
            self, "Export particle measurements", f"{self.stack.name}_particles", write
        )
        if destination is None:
            return
        self.status.setText(
            ("The dataset changed: its current data are used. " if self.stack is not before else "")
            + f"Exported {len(self.result.measurements)} particles to "
            f"{destination}."
        )

    def set_dataset_name(self, name: str) -> None:
        """The dataset was renamed (the window works on it by its id)."""
        self.setWindowTitle(f"Particle analysis - {name}")

    def closeEvent(self, event) -> None:
        self.closed.emit(self)
        super().closeEvent(event)
