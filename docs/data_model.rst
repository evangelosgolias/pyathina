Data model
==========

Canonical image representation
------------------------------

Images and image stacks are represented by :class:`pyAthina.models.ImageStack`.
The underlying :class:`xarray.DataArray` always uses dimensions ``(z, y, x)``:

``x``
   Horizontal image coordinate.

``y``
   Vertical image coordinate.

``z``
   Stack layer coordinate, such as energy, angle, time, or a layer index.

Coordinate arrays carry labels and units in their xarray attributes. When a
source file does not provide calibration, pyAthina uses pixel indices for
``x`` and ``y`` and layer indices for ``z``.

Experiments
-----------

:class:`pyAthina.experiment.Experiment` owns a hierarchy of folders and
datasets. An :class:`pyAthina.experiment.ExperimentItem` contains either an
image stack or a one-dimensional xarray profile. Names are unique within a
folder, while immutable item identifiers provide stable provenance links.

The experiment also stores notebooks and experiment-wide metadata, including
saved workspace layouts.

Coordinates and geometry
------------------------

Operations should use calibrated coordinates rather than assuming pixels.
The :class:`~pyAthina.models.ImageStack` conversion methods translate between
physical coordinate geometry and array indices for ROIs and line profiles.

When an operation resamples data, it must update the coordinate arrays so
physical distances remain meaningful.

Image scale bars use the calibrated ``x`` coordinate and its units. Their
physical length remains fixed while the overlay is repositioned at the
bottom-right of the visible view during zooming and panning.

The interactive FFT editor derives spatial-frequency coordinates from the
calibrated ``x`` and ``y`` sampling intervals. Frequency masks are mirrored
about the Fourier origin before reconstruction so filtered real-valued images
retain the required conjugate symmetry.

Experimental robust PCA background extraction
---------------------------------------------

Robust PCA background extraction is available as an experimental analysis
tool. It models the data matrix as the sum of a low-rank background and a
sparse foreground. Stacks use one row per layer and one column per pixel. A
single image is converted into an overlapping-patch matrix and reconstructed
by averaging patch contributions, allowing the same matrix-decomposition
workflow to operate without requiring multiple layers.

Because this workflow is experimental, results should be checked visually and
against the original data before being used quantitatively. The saved output
keeps provenance metadata so parameters and matrix construction can be
reviewed later.

Experimental particle measurements
----------------------------------

Particle analysis is also experimental. It converts pixel areas using the
calibrated X and Y sampling intervals and reports centroids in the dataset
coordinate system. Available segmentation stages include global or adaptive
thresholds, rolling-ball background correction, Gaussian smoothing,
morphology cleanup, border exclusion, and distance-transform watershed
separation for touching objects. For balls larger than 10 pixels the
rolling-ball background is computed on a shrunken image and interpolated back
(as ImageJ's Subtract Background does), which is tens of times faster.

Validation: on the BBBC039 nucleus benchmark (50 held-out test images, 5,720
hand-annotated nuclei) with settings chosen on the training images (Li
threshold, no smoothing, watershed peak distance 12, minimum area 60 px),
the average object F1 over IoU 0.50-0.90 is 0.82 (F1 0.90 at IoU 0.5),
against 0.79-0.81 for the CellProfiler pipelines and 0.86-0.90 for the deep
learning models published by Caicedo et al., *Cytometry A* 95 (2019) 952.

The workflow is intended as an interactive segmentation and measurement aid.
Users should inspect the label map and measurement table, especially for
border objects, touching particles, and low-contrast images.
