Spectral PCA and cluster analysis
===================================

Open **Analysis > Spectral PCA / Clusters…** with an aligned stack
selected in the Data Browser. The explorer follows the component inspection
and clustering workflow in the
`MANTiS guide <https://docs.spectromicroscopy.com/#pca-tab>`_.
It captures a private source snapshot on opening; reopen it to capture later
edits to the source or its ROI.

Preparing the signal
--------------------

Choose an inclusive range of zero-based layer indices. Spectra use the source's
actual Z coordinates, including nonuniform energy spacing.

* **As supplied / already normalized** analyzes values directly. Use this for
  suitably normalized PEEM data or data already converted to optical density.
* **Normalize each pixel by its spectral mean** removes each pixel's average
  intensity scale over the selected layers. Spectra whose mean is zero, to the
  rounding errors of the sum, are excluded.
* **Optical density** calculates ``ln(I0) - ln(I)``. This conversion is intended
  for transmission measurements with a meaningful incident-flux reference;
  it is not applied automatically to PEEM data.

For optical density, draw an area ROI before opening the tool and choose it
as I0, or load a reference spectrum. Text files accept one intensity per source
layer, or two columns of spectral coordinate and intensity (whitespace or comma
separated, ``#`` comments allowed; in two-column files, as in athina's own
**Profile as TXT** export, other lines that do not start with two numbers, such
as column names, are skipped too). Two-column spectra are linearly interpolated
onto source coordinates; extrapolation is rejected, but ends that differ by
rounding only (0.07 eV at 700 eV) count as the same. Coordinates must use the
same units as source Z. I0 must be positive and finite. ROI references average
only pixels positive and finite at every selected layer.

**Fit using** selects the full image or captured ROI, independently of the I0
reference. All valid pixels are projected onto the fitted components, including
pixels outside the fitting ROI. Nonfinite spectra are excluded as a whole;
optical-density processing also excludes nonpositive intensities.

Inspecting principal components
-------------------------------

Press **Calculate PCA**, then inspect eigenimages and eigenspectra. Images use
red for negative scores, white for zero and blue for positive scores. Explorer
image axes are pixel indices; saved images retain physical X/Y calibration.

The default is an **uncentered decomposition**, matching MANTiS's second-moment
approach: for pixels-by-layers data ``X``, eigenvectors diagonalize ``X.T @ X``.
athina uses QR reduction in bounded blocks followed by an SVD for numerical
stability, avoiding a full copy of the fitting matrix and the unused left
singular vectors. Eigenvalues are squared
singular values; captured fractions divide these by their sum. In uncentered
mode this measures captured signal energy, rather than variance about a
subtracted mean. **Subtract fitted mean spectrum** enables conventional centered
PCA, using the fitting area's mean. No per-layer variance scaling is applied.

Choose **Significant components** after inspecting the log-scree plot,
cumulative fraction, eigenspectra and spatial structure. The suggestion is a
starting point. It counts the components (of the first 25) up to the last one
whose eigenimage shows structure over more than a few pixels, or those before the
elbow of the log-scree plot (the first eigenvalue of the noise) when these are
more. The line at the bottom says which of the two it was, and the number of the
scree when it is another: athina suggested that one until version 1.63. The saved
results keep both numbers.

The suggestion can still miss a small area with a spectrum of its own, and
domains among many flickering hot pixels; with a few hot pixels, or drift left
in the stack, it can be too large. Look at the next eigenimages before you
accept it: one that shows structure must be kept, or the reconstruction and the
clusters lose it, such as an XMCD of a few per cent. The captured fraction does
not tell this: it can be 99.5 % without it. When you type a smaller number, the
line at the bottom names the components with structure that are left out, and
the metadata of a reconstruction keeps their numbers.

Each eigenspectrum's largest absolute entry is made positive for stable
signs; degenerate components may still rotate within their shared subspace.

**Save PCA results** creates a new folder with retained eigenimages, individual
eigenspectra, all eigenvalues and fractions, fitted mean, valid-pixel mask and
fitting mask. **Save reconstruction** also saves reconstruction from
the first retained components and ``analyzed signal - reconstruction``.
Outputs cover the selected layers and remain in the analyzed signal domain:
OD and mean-normalized values are not converted back to raw intensities.
Invalid pixels remain NaN.

Cluster analysis
----------------

Choose a cluster count and press **Calculate clusters**. K-means uses retained
PCA scores without whitening, ten initializations and an explicit random seed.
It trains on PCA fitting pixels, then assigns all valid image pixels.
**Exclude PC1** omits the first component from clustering, as in MANTiS's
thickness-reduction option. Retain at least two components to use it; this
option does not guarantee removal of thickness effects for every dataset.

Inspect the composite labels, selected cluster mask, mean spectrum with
curves one standard deviation (of a sample, n − 1) above and below it, and
distance-to-center map. (A cluster of one pixel has no standard deviation.) Large
distances indicate poor membership. Spectra and counts summarize all assigned
pixels, including those outside a fitting ROI. Labels start at one, ordered
by decreasing fitting population; zero denotes invalid pixels. Colors identify
clusters, not chemical species.

**Save clusters** saves PCA outputs together with labels, distances,
cluster means and standard deviations. Changing preprocessing invalidates PCA;
changing retained components or clustering settings invalidates clusters.
Saving uses settings from the completed calculation.

Calculation and provenance
--------------------------

Computation and output preparation run in a background thread. Cancellation
is checked between blocks and numerical steps; native SVD or k-means finishes its current
step first. Closing requests cancellation and defers destruction until the
worker finishes. This is in-memory analysis: allow RAM for snapshots, spectral
matrices, scores and working arrays.

Outputs record analysis ID, captured source ID/path/attrs, time, athina
version, selected layers, preprocessing, I0 values when used, centering,
eigenvalues and retained count. Valid and fitting masks are saved as datasets.
Cluster metadata also records component indices, metric, seed, initialization
count and populations. Save the experiment normally to persist these results.

This first implementation includes PCA inspection, reconstruction and basic
k-means. MANTiS target mapping, NNMA, cluster splitting and scatter tools are
not included. Equivalence against a real MANTiS analysis has not yet been
established. **Robust PCA background** remains a separate low-rank/sparse tool.
