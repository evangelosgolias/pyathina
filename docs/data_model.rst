Data model
==========

Canonical image representation
------------------------------

Images and image stacks are represented by :class:`pyathina.models.ImageStack`.
The underlying :class:`xarray.DataArray` always uses dimensions ``(z, y, x)``:

``x``
   Horizontal image coordinate.

``y``
   Vertical image coordinate.

``z``
   Stack layer coordinate, such as energy, angle, time, or a layer index.

Coordinate arrays carry labels and units in their xarray attributes. When a
source file does not provide calibration, athina uses pixel indices for
``x`` and ``y`` and layer indices for ``z``.

4D datasets (chunks)
--------------------

A 4D dataset adds an outer axis ``t``, Igor's fourth dimension ("chunks"):
the array is ``(t, z, y, x)``, one 3D stack per chunk, for example one energy
stack per time step. ``t`` has its own values, label and units, like the
other axes (Set Dataset Scaling, or ``SetScale t`` in the console). A dataset
with a single chunk is stored as an ordinary 3D stack.

``ImageStack.chunk(i)``
   One chunk as a 3D stack, without copying: its values are a view of the
   4D array and its metadata is the 4D dataset's own dictionary.

``ImageStack.with_chunk(i, stack)``
   A new 4D dataset with one chunk replaced (the others are copied; all
   chunks keep one size).

``ImageStack.map_chunks(operation)``
   A 3D operation applied to every chunk, assembled into a 4D result.

``ImageStack.from_chunks(stacks)``
   3D stacks of one size joined into a 4D dataset.

In an experiment, ``ExperimentItem.full_stack`` holds the whole dataset and
``ExperimentItem.stack`` the current chunk (``chunk_index``) as a 3D stack.
A 3D tool therefore works on the chunk shown; assigning a 3D result to
``item.stack`` replaces that chunk, and ``Experiment.update_stack(...,
whole=True)`` replaces the whole dataset. :mod:`pyathina.chunks` holds the
operations on the chunk axis itself (extract, split, remove, swap layers and
chunks, average or sum of chunks, t profile, t–z map, combine stacks).

Large 4D files
~~~~~~~~~~~~~~

4D data of 1 GB or more (as single-precision values) are not loaded into
memory, whether they come from an HDF5, NumPy, TIFF or Igor file or from a
saved experiment. They are copied once, a chunk at a time, into a private
temporary file on the local disk, which is memory-mapped read-only: the
operating system reads the parts in use, such as the chunk on screen, and
frees them when memory runs short. The temporary file is deleted when the data are no
longer used. The source file itself is never mapped, so a file on a network
or cloud drive can change or disconnect safely.

These values are read-only. Processing makes new arrays as usual, so results
are in memory. Copies made for the original, backups and autosave share the
read-only values instead of duplicating them. See :mod:`pyathina.ondemand`.

Experiments
-----------

:class:`pyathina.experiment.Experiment` owns a hierarchy of folders and
datasets. An :class:`pyathina.experiment.ExperimentItem` contains either an
image stack or a one-dimensional xarray profile. Names are unique within a
folder, while immutable item identifiers provide stable provenance links.
An :class:`pyathina.experiment.ExperimentFolder` has a name, a parent and an
optional ``note`` (set with ``Experiment.set_folder_note``).

The experiment also stores notebooks and experiment-wide metadata, including
saved workspace layouts.

Coordinates and geometry
------------------------

Operations should use calibrated coordinates rather than assuming pixels.
The :class:`~pyathina.models.ImageStack` conversion methods translate between
physical coordinate geometry and array indices for ROIs and line profiles.

When an operation resamples data, it must update the coordinate arrays so
physical distances remain meaningful.

Image scale bars use the calibrated ``x`` coordinate and its units. Their
physical length stays fixed while they keep their place in the window during
zooming and panning. When the axes are given in another unit of length, so is the
bar: 500 nm become 0.5 µm. (If only the unit is changed and the numbers of the axis
stay, the bar keeps its number too.)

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
coordinate system. Perimeter and circularity are counted along the pixels, so
they stay empty where the pixels are not square (by more than 1 %) or an axis
is uneven (a pixel more than half a step from its place on an even one).
Area, centre, eccentricity and solidity go by the edges of the pixels there.
Where x and y have different units (µm and nm, µm and eV), lengths along them do
not compare: perimeter, circularity and eccentricity stay empty.
**Export CSV** and **Save map** measure the dataset as it is then.
Available segmentation stages include global or adaptive
thresholds, rolling-ball background correction, Gaussian smoothing,
morphology cleanup, border exclusion, and distance-transform watershed
separation for touching objects. (All that hangs together with a particle at the
edge is left out with it, before the separation: a stripe as a whole, but also
whole particles that touch one at the edge.) A **Manual** threshold counts itself in, as in
**Threshold** and **Segment**: bright particles are the pixels at it and above,
dark ones those at it and below. Pixels that touch at a side or at a corner
belong to one particle, before the watershed separation cuts it at a neck that is
narrower than both sides of it by more than one pixel, half a pixel at each edge, as
ImageJ's **Watershed** does: a rod stays whole at any angle. (Where the pixels are not
square or an axis is uneven, and x and y have one unit, it counts lengths on the image, so
round particles stay whole there; of a pixel it takes the longer side.) The ball rolls
under bright particles and over dark ones; a **Manual** threshold counts from the background then. For balls larger than 10 pixels the
rolling-ball background is computed on a shrunken image and interpolated back
(as ImageJ's Subtract Background does), which is tens of times faster. The ball's
radius is as many grey levels as pixels. An image whose values span 255 or more is
taken as it is (as in ImageJ); one that spans less, a normalised image for example, is
stretched to 255 grey levels for the ball, as an 8-bit picture: the ball finds
the particles that it finds in the same image saved in 8 bits.

Every automatic threshold splits the grey levels, also when there is only noise: an
image without any particle gives hundreds. The status line says when the particles
hardly stand out (by less than 3.5 times the scatter of the pixels around them; pieces
of plain noise reach 2 to 2.7, and particles that are there usually more than 4.5). Then
try a larger **Gaussian sigma**, or the **Rolling-ball radius** for uneven light. The saved
map keeps the number as ``contrast_to_noise``. As for **Threshold**, a few hot pixels are
left out of the scale of **Otsu**, **Yen** and **Triangle**, and the ball does not sink
into them, but one that was smoothed can
itself be counted as a particle.

Validation: on the BBBC039 nucleus benchmark (50 held-out test images, 5,720
hand-annotated nuclei) with settings chosen on the training images (Li
threshold, no smoothing, watershed peak distance 12, minimum area 60 px;
measured with athina 1.81.7, which cut touching nuclei at smaller necks too),
the average object F1 over IoU 0.50-0.90 is 0.82 (F1 0.90 at IoU 0.5),
against 0.79-0.81 for the CellProfiler pipelines and 0.86-0.90 for the deep
learning models published by Caicedo et al., *Cytometry A* 95 (2019) 952.

The workflow is intended as an interactive segmentation and measurement aid.
Users should inspect the label map and measurement table, especially for
border objects, touching particles, and low-contrast images.
