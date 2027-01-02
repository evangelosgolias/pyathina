"""Qt-free spectral PCA and clustering for image stacks.

The default is the uncentered second-moment decomposition used by MANTiS:
``X.T @ X`` for a pixels-by-layers matrix. Eigenvalues are squared singular
values, not sample variances. Centered PCA is an explicit alternative.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from typing import Callable
from uuid import uuid4

import numpy as np
import xarray as xr

from pyathina import __version__
from pyathina.models import ImageStack


def _check_cancel(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise InterruptedError("Analysis cancelled")


def suggest_components(eigenvalues: np.ndarray) -> int:
    """Suggest the components before the log-scree elbow; this is a
    starting point for inspection."""
    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)) or values[0] <= 0:
        return 1
    positive = values[values > values[0] * 1e-12][:26]
    if positive.size < 3:
        return max(1, int(positive.size))
    x = np.arange(positive.size, dtype=float)
    y = np.log(positive)
    distances = np.abs((x[-1] * (y[0] - y)) - x * (y[0] - y[-1]))
    # The point farthest from the chord is the elbow, the first eigenvalue
    # of the noise (Cattell's scree test): the components before it are
    # the significant ones. Counting it suggested k + 1 for k materials.
    return max(1, int(np.argmax(distances)))


def _likeness(image: np.ndarray, down: int, right: int) -> tuple[float, int]:
    """How alike the pixels ``down`` rows and ``right`` columns apart are (0
    not at all, 1 the same; NaN pixels left out), and the number of pairs."""
    image = image - np.nanmean(image)
    rows, columns = image.shape
    pairs = image[:rows - down, :columns - right] * image[down:, right:]
    count = int(np.count_nonzero(np.isfinite(pairs)))
    spread = np.nanvar(image)
    if not count or not spread > 0:
        return 0.0, 0
    return float(np.nansum(pairs) / count / spread), count


def _of_hot_pixels(image: np.ndarray) -> bool:
    """Whether a few pixels far out hold most of the image's variance."""
    step = max(1, int(np.sqrt(image.size / 1e5)))
    some = image[::step, ::step]
    middle = np.nanmedian(some)
    far = 5.0 * 1.4826 * np.nanmedian(np.abs(some - middle))
    if not far > 0:
        return False
    return bool(np.nanvar(np.clip(image, middle - far, middle + far)) < 0.5 * np.nanvar(image))


def structured_components(eigenimages: np.ndarray, limit: int = 25) -> list[int]:
    """The components (from 1, at most ``limit``) after the first whose
    eigenimage shows structure, not noise only: pixels 5 apart, beyond the
    blur of a detector, are alike, by far more than in the images of the
    noise, the last ones."""
    count, rows, columns = eigenimages.shape
    apart = 5
    if count < 3 or min(rows, columns) < 4 * apart:
        return []
    tested = range(1, min(count, limit))
    alike, pairs = {}, {}
    for index in (*tested, *range(max(len(tested) + 1, count - limit), count)):
        down, n_down = _likeness(eigenimages[index], apart, 0)
        right, n_right = _likeness(eigenimages[index], 0, apart)
        alike[index], pairs[index] = 0.5 * (down + right), n_down + n_right
    # Smoothed noise is alike over some pixels too, and has fewer independent
    # ones. PCA sorts it by that: the first above the middle as the last below.
    # (Of a few layers most components may be materials: the lower third.)
    part, times = (2, 3.0) if len(alike) > 12 else (3, 5.0)
    noise = sorted(alike.values())[(len(alike) - 1) // part]
    slope = times * max(0.0, noise - alike[count - 1])
    blur = 1.0
    for step in ((1, 0), (0, 1)):
        blur *= 1.0 + 2.0 * sum(
            _likeness(eigenimages[-1], lag * step[0], lag * step[1])[0] ** 2
            for lag in range(1, 2 * apart)
        )
    found, without = [], 0
    for index in tested:
        if pairs[index] and alike[index] > max(noise, 0.0) + slope + 6.0 * np.sqrt(blur / pairs[index]):
            found.append(index + 1)
            without = 0
        elif not _of_hot_pixels(eigenimages[index]):
            without += 1
            if without == 3:  # the noise: a trace of the others in it is none of its own
                break
    return found


@dataclass
class SpectralPCAResult:
    source: ImageStack
    matrix: np.ndarray
    valid: np.ndarray
    training: np.ndarray
    layers: np.ndarray
    mean: np.ndarray
    components: np.ndarray
    scores: np.ndarray
    eigenvalues: np.ndarray
    fractions: np.ndarray
    settings: dict
    analysis_id: str
    created_utc: str

    @property
    def eigenimages(self) -> np.ndarray:
        return self.scores.T.reshape((-1, *self.source.shape2d))

    @property
    def suggested_by_scree(self) -> int:
        """The components before the elbow of the scree, the suggestion until 1.63."""
        return suggest_components(self.eigenvalues)

    @property
    def suggested_components(self) -> int:
        """As many as reach the last component with structure in its
        eigenimage; more when the scree says so (a grain finer than 5 pixels
        shows none)."""
        return max(self.suggested_by_scree, *self.structured, 1)

    @cached_property
    def structured(self) -> list[int]:
        """The components with structure in their eigenimage (none of the
        rounding errors of data without noise)."""
        real = self.eigenvalues > 1e-12 * self.eigenvalues[0]
        return [component for component in structured_components(self.eigenimages) if real[component - 1]]

    def structured_beyond(self, count: int) -> list[int]:
        """Those a reconstruction with ``count`` components leaves out."""
        return [component for component in self.structured if component > count]


def fit_spectral_pca(
    source: ImageStack,
    *,
    preprocessing: str = "raw",
    center: bool = False,
    layers=None,
    fit_mask=None,
    i0=None,
    i0_mask=None,
    cancelled: Callable[[], bool] | None = None,
    copy_source: bool = True,
) -> SpectralPCAResult:
    """Fit on valid selected pixels and project every valid source pixel.

    ``layers`` are ordered, unique source indices. Nonfinite spectra, zero
    means during mean normalization and nonpositive OD inputs are excluded.
    Outputs and reconstruction are in the chosen preprocessing domain.
    """
    _check_cancel(cancelled)
    if np.iscomplexobj(source.data):
        raise ValueError("Spectral PCA requires real-valued data.")
    # A GUI analysis window already owns an immutable source snapshot.
    if copy_source:
        source = source.copy(deep=True)
    indices = np.arange(source.n_images) if layers is None else np.asarray(layers)
    if (indices.ndim != 1 or indices.size < 2
            or not np.issubdtype(indices.dtype, np.integer)
            or np.unique(indices).size != indices.size
            or np.any(indices < 0) or np.any(indices >= source.n_images)):
        raise ValueError("Choose at least two unique, valid layer indices.")
    indices = indices.astype(int)
    matrix = np.empty((int(np.prod(source.shape2d)), indices.size), dtype=float)
    for column, layer in enumerate(indices):
        _check_cancel(cancelled)
        matrix[:, column] = source.data[layer].ravel()
    settings = {"preprocessing": preprocessing, "center": bool(center),
                "layers": indices.tolist(), "solver": "blocked_qr_svd",
                "eigenvalue_definition": "squared_singular_values",
                "invalid_pixels": "excluded_entire_spectrum"}
    if preprocessing == "mean":
        means = matrix.mean(axis=1)
        # A mean within the rounding errors of its sum is zero: 0.1 + 0.2 - 0.1
        # - 0.2 left 1e-17 in one order of the layers, and divided by it the
        # pixel was the whole first component.
        rounding = indices.size * np.finfo(float).eps * np.abs(matrix).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix /= np.where(np.abs(means) > rounding, means, np.nan)[:, None]
    elif preprocessing == "od":
        if i0 is not None and i0_mask is not None:
            raise ValueError("Choose either an I0 spectrum or an I0 region.")
        if i0_mask is not None:
            mask = np.asarray(i0_mask, dtype=bool)
            if mask.shape != source.shape2d or not mask.any():
                raise ValueError("The I0 region must contain pixels.")
            reference = np.asarray(source.data[indices], dtype=float)[:, mask]
            usable = np.all(np.isfinite(reference) & (reference > 0), axis=0)
            if not usable.any():
                raise ValueError("The I0 region contains no positive finite spectra.")
            i0 = reference[:, usable].mean(axis=1)
            settings["i0_mask_flat_indices"] = np.flatnonzero(mask).tolist()
        else:
            i0 = np.asarray(i0, dtype=float)
            if i0.shape == (source.n_images,):
                i0 = i0[indices]
        i0 = np.asarray(i0, dtype=float)
        if i0.shape != (indices.size,) or not np.all(np.isfinite(i0) & (i0 > 0)):
            raise ValueError("Optical density needs a positive finite I0 for every layer.")
        settings["i0_spectrum"] = i0.tolist()
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = np.where(matrix > 0, np.log(i0)[None, :] - np.log(matrix), np.nan)
    elif preprocessing != "raw":
        raise ValueError("Unknown preprocessing mode.")
    valid = np.all(np.isfinite(matrix), axis=1)
    if fit_mask is None:
        training = valid.copy()
    else:
        mask = np.asarray(fit_mask, dtype=bool)
        if mask.shape != source.shape2d:
            raise ValueError("The fitting region must match the image shape.")
        training = valid & mask.ravel()
    if training.sum() < 2:
        raise ValueError("PCA requires at least two valid fitting pixels.")
    block_size = max(1, min(65536, 1048576 // indices.size))
    mean = np.zeros(indices.size)
    if center:
        # The mean of the differences from one spectrum: a constant image had
        # the rounding of a long sum for its variation.
        one = matrix[np.argmax(training)]
        for start in range(0, len(matrix), block_size):
            _check_cancel(cancelled)
            stop = start + block_size
            mean += (matrix[start:stop][training[start:stop]] - one).sum(axis=0)
        mean = one + mean / training.sum()
    # Streaming QR followed by a small SVD preserves SVD accuracy without
    # allocating the full fitting matrix or the discarded left singular vectors.
    triangular = np.empty((0, indices.size))
    for start in range(0, len(matrix), block_size):
        _check_cancel(cancelled)
        stop = start + block_size
        block = matrix[start:stop][training[start:stop]] - mean
        if len(block):
            triangular = np.linalg.qr(np.vstack((triangular, block)), mode="r")
    _, singular, components = np.linalg.svd(triangular, full_matrices=False)
    _check_cancel(cancelled)
    eigenvalues = singular ** 2
    if not np.isfinite(eigenvalues.sum()) or eigenvalues.sum() <= 0:
        raise ValueError("The selected data have no signal in this PCA mode.")
    # Remove arbitrary SVD sign flips without changing the subspace.
    pivots = np.argmax(np.abs(components), axis=1)
    signs = np.sign(components[np.arange(components.shape[0]), pivots])
    components *= signs[:, None]
    scores = np.full((matrix.shape[0], components.shape[0]), np.nan)
    # Bound temporary projection allocations for large stacks.
    for start in range(0, matrix.shape[0], 65536):
        _check_cancel(cancelled)
        stop = min(start + 65536, matrix.shape[0])
        local = valid[start:stop]
        block = scores[start:stop]
        block[local] = (matrix[start:stop][local] - mean) @ components.T
    settings.update(training_pixels=int(training.sum()), valid_pixels=int(valid.sum()))
    return SpectralPCAResult(
        source, matrix, valid, training, indices, mean, components, scores,
        eigenvalues, eigenvalues / eigenvalues.sum(), settings,
        uuid4().hex, datetime.now(timezone.utc).isoformat(),
    )


def estimate_pca_memory(source: ImageStack, layer_count: int | None = None) -> int:
    """Conservative additional bytes for PCA on an already owned snapshot."""
    layers = source.n_images if layer_count is None else int(layer_count)
    pixels = int(np.prod(source.shape2d))
    # Signal matrix, scores, OD/reference temporaries and bounded QR workspace.
    return 32 * pixels * layers + 64 * layers**2 + 64 * min(pixels, max(1, 1048576 // layers)) * layers


def reconstruct_pca(result: SpectralPCAResult, count: int, *, cancelled=None):
    """Return reconstruction and residual in the analyzed signal domain."""
    if not 1 <= int(count) <= len(result.components):
        raise ValueError("Invalid retained component count.")
    reconstructed = np.full_like(result.matrix, np.nan)
    for start in range(0, len(result.matrix), 65536):
        _check_cancel(cancelled)
        stop = min(start + 65536, len(result.matrix))
        reconstructed[start:stop] = (
            result.scores[start:stop, :count] @ result.components[:count] + result.mean
        )
    shape = (len(result.layers), *result.source.shape2d)
    return reconstructed.T.reshape(shape), (result.matrix - reconstructed).T.reshape(shape)


@dataclass
class SpectralClusterResult:
    labels: np.ndarray
    distances: np.ndarray
    spectra: np.ndarray
    standard_deviations: np.ndarray
    counts: np.ndarray
    settings: dict


def cluster_pca(result: SpectralPCAResult, count: int, clusters: int, *,
                exclude_first=False, seed=0, cancelled=None) -> SpectralClusterResult:
    """Reproducible k-means in retained score space, fitted in the PCA ROI.

    Labels are one-based, ordered by decreasing training population; zero
    denotes an invalid pixel. Distances use the unwhitened score-space metric.
    """
    first = int(bool(exclude_first))
    if not first < int(count) <= len(result.components):
        raise ValueError("Retain more components before excluding the first.")
    if not 2 <= int(clusters) <= int(result.training.sum()):
        raise ValueError("Choose between 2 and the number of fitting pixels clusters.")
    # Lazy import: launching athina and PCA itself do not require sklearn.
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ValueError("Clustering requires scikit-learn; install it in this Python environment.") from exc
    _check_cancel(cancelled)
    # From their mean: k-means compares squares, in which a common offset (a
    # high background) took the difference of two spectra away.
    features = result.scores[:, first:count]
    features = features - features[result.training].mean(axis=0)
    model = KMeans(n_clusters=int(clusters), n_init=10, random_state=int(seed))
    model.fit(features[result.training])
    _check_cancel(cancelled)
    if np.unique(model.labels_).size != clusters:
        raise ValueError("Too few distinct spectra for this cluster count; choose fewer clusters.")
    training_counts = np.bincount(model.labels_, minlength=clusters)
    order = np.argsort(-training_counts, kind="stable")
    remap = np.empty(clusters, dtype=int)
    remap[order] = np.arange(1, clusters + 1)
    labels = np.zeros(len(features), dtype=np.int32)
    distances = np.full(len(features), np.nan)
    for start in range(0, len(features), 65536):
        _check_cancel(cancelled)
        stop = min(start + 65536, len(features))
        valid = result.valid[start:stop]
        values = features[start:stop][valid]
        if len(values):
            predicted = model.predict(values)
            labels[start:stop][valid] = remap[predicted]
            distances[start:stop][valid] = np.linalg.norm(values - model.cluster_centers_[predicted], axis=1)
    spectra, deviations, counts = [], [], []
    for label in range(1, clusters + 1):
        _check_cancel(cancelled)
        values = result.matrix[labels == label]
        spectra.append(values.mean(axis=0))
        # Of a sample, as ROI stats.
        deviations.append(values.std(axis=0, ddof=1) if len(values) > 1 else np.full(values.shape[1], np.nan))
        counts.append(len(values))
    return SpectralClusterResult(
        labels.reshape(result.source.shape2d), distances.reshape(result.source.shape2d),
        np.array(spectra), np.array(deviations), np.array(counts),
        {"components": list(range(first + 1, count + 1)), "clusters": int(clusters),
         "exclude_first": bool(exclude_first), "seed": int(seed), "n_init": 10,
         "metric": "euclidean_unwhitened_pca_scores", "std_ddof": 1,
         "label_order": "decreasing_training_population", "counts": counts},
    )


def pca_outputs(result: SpectralPCAResult, count: int, *, source_metadata: dict,
                clusters: SpectralClusterResult | None = None,
                reconstruction: bool = False, cancelled=None) -> dict[str, xr.DataArray]:
    """Build calibrated experiment datasets with snapshot provenance."""
    from pyathina.analysis import ANALYSIS_METADATA_KEY, ANALYSIS_SCHEMA_VERSION
    from pyathina.image_operations import CLUSTER_MAP

    if not 1 <= count <= len(result.components):
        raise ValueError("Invalid retained component count.")
    metadata = {
        "schema_version": ANALYSIS_SCHEMA_VERSION, "analysis_type": "spectral_pca",
        "analysis_id": result.analysis_id, "created_utc": result.created_utc,
        "pyathina_version": __version__, "source": deepcopy(source_metadata),
        "parameters": {**deepcopy(result.settings), "retained_components": count},
        "result": {"eigenvalues": result.eigenvalues.tolist(),
                   "fractions": result.fractions.tolist(),
                   "suggested_components": result.suggested_components,
                   "suggested_by_scree": result.suggested_by_scree},
    }
    if reconstruction and result.structured_beyond(count):
        metadata["result"]["components_with_structure_left_out"] = result.structured_beyond(count)
    if clusters is not None:
        metadata["cluster_parameters"] = deepcopy(clusters.settings)
    spatial = {a: result.source.data_array.coords[a].copy(deep=True) for a in ("y", "x")}
    spectral_coord = result.source.data_array.coords["z"].isel(z=result.layers).rename({"z": "spectral"})
    component_coord = xr.DataArray(np.arange(1, count + 1), dims="z", attrs={"label": "Principal component", "units": "index"})
    outputs = {}

    def add(name, values, dims, coords, **extra):
        _check_cancel(cancelled)
        outputs[name] = xr.DataArray(values, dims=dims, coords=coords, name="signal",
                                    attrs={ANALYSIS_METADATA_KEY: deepcopy(metadata),
                                           "analysis_type": "spectral_pca", "output": name, **extra})

    add("PCA eigenimages", result.eigenimages[:count].copy(), ("z", "y", "x"),
        {"z": component_coord, **spatial})
    for i in range(count):
        add(f"PC{i+1:02d} eigenspectrum", result.components[i].copy(), ("spectral",), {"spectral": spectral_coord})
    for name, values in (("Eigenvalues", result.eigenvalues), ("Captured fraction", result.fractions),
                         ("Cumulative fraction", np.cumsum(result.fractions))):
        add(name, values.copy(), ("component",), {"component": np.arange(1, len(values) + 1)})
    add("Fitted mean spectrum", result.mean.copy(), ("spectral",), {"spectral": spectral_coord})
    for name, mask in (("Valid pixels", result.valid), ("PCA fitting pixels", result.training)):
        add(name, mask.reshape((1, *result.source.shape2d)).astype(np.uint8), ("z", "y", "x"), {"z": [0], **spatial})
    if reconstruction:
        reconstructed, residual = reconstruct_pca(result, count, cancelled=cancelled)
        for name, values in (("PCA reconstruction", reconstructed), ("PCA residual", residual)):
            add(name, values, ("z", "y", "x"),
                {"z": result.source.data_array.coords["z"].isel(z=result.layers), **spatial},
                signal_domain=result.settings["preprocessing"])
    if clusters is not None:
        for name, values in ((CLUSTER_MAP, clusters.labels), ("Cluster distances", clusters.distances)):
            add(name, values[None].copy(), ("z", "y", "x"), {"z": [0], **spatial})
        for i, (spectrum, std) in enumerate(zip(clusters.spectra, clusters.standard_deviations)):
            for suffix, values in (("spectrum", spectrum), ("std", std)):
                add(f"Cluster {i+1:02d} {suffix}", values.copy(), ("spectral",),
                    {"spectral": spectral_coord}, pixel_count=int(clusters.counts[i]))
    return outputs
