Provenance and metadata
=======================

Traceability principle
----------------------

athina treats metadata as part of the dataset, not as optional display
information. Derived results should answer:

* Which source dataset or datasets were used?
* Where were those sources located in the Data Browser?
* Which operation and parameters produced the result?
* Which coordinate geometry or ROI was sampled?
* When and through which interface was the operation performed?

Image operation history
-----------------------

Image operations append their function name to ``ListOfOperations`` and add a
structured record to ``pyathina_image_operations``. Records normally include
the source item identifier, Data Browser path, parameters, source shape, and
result shape.

Analysis results
----------------

Saved profiles use the ``pyathina_analysis`` schema. The schema stores:

``source``
   Stable item identifier, dataset name, Data Browser path, and source-system
   path when available.

``geometry``
   Physical and pixel ROI or line coordinates.

``parameters``
   Analysis settings such as profile statistic, layer, and line width.

``result``
   Labels and result-specific metadata.

``annotation``
   A persistent identifier, label, and color linking the saved result to its
   acquisition geometry on the source image, whether its mark is shown there,
   and the mark's own tag and style when they were changed with the drawing
   tools.

Scripting provenance
--------------------

Datasets created through :class:`pyathina.scripting.PyAthinaSession` additionally
store ``pyathina_script_operation`` with timestamp, interface, operation,
parameters, source identifiers, and the version of athina.

User-authored context
---------------------

Dataset notes use ``pyathina_user_note``. Experiment notebooks are stored in
the dedicated ``Notebooks`` HDF5 group so narrative analysis context travels
with the experiment. Their text is Markdown. The pictures it names are in the
metadata of the experiment under ``pyathina_notebook_pictures`` (PNG or JPEG
files as base64 text, by notebook and name), where older versions of athina
keep them.

Display annotations
-------------------

Saved image measurements (distance and angle marks) use
``pyathina_measurements``: one record per mark with its type, points (an
angle's corner last), label, name, note, color, space (direct or
reciprocal), scale factor (a distance reads distance × factor, or 1/(distance × factor)
in reciprocal space), the values worked out from the points, the stack
layer it belongs to, when it was made and its drawing style. The values and
label follow the points whenever a mark is moved. Drawings over the
image (text, shapes, scale bars and color wheels) use ``pyathina_drawing``:
one record per object with its kind, points, pin, style and, for a scale bar,
its length in X-axis units. Earlier versions kept the scale bar in
``pyathina_scale_bar`` and the color wheel in ``pyathina_color_wheel``; such
datasets show them as drawing objects and move them to ``pyathina_drawing`` at
the next change. These annotations therefore remain associated with the
dataset when its display window or experiment is reopened. An image made from
another one (a crop, a map, an optical density, …) keeps only the scale bars
and color wheels: text, shapes and measurement marks stay on the image they
were drawn on.

Profile and image measurement scale settings are intentionally display
metadata. Setting a scale changes reported and marked distances, but it does
not rewrite the X or Y coordinates of the source dataset. Measurement records
therefore keep both the original axis-referenced values and any scaled or
reciprocal values needed to reproduce the displayed annotation.

Interactive XMCD
----------------

Interactive XMCD saves the factor, keyboard drift, optional affine-warp matrix,
three-point reference and moving cursor coordinates, and statistics snapshot
with the result. The source datasets are never modified by drift or warping;
saved metadata describes how the private working copy of ``w2`` was transformed
to produce the derived XMCD dataset.

Interactive FFT filtering
-------------------------

FFT-filtered images are saved as new derived datasets. Their
``pyathina_image_operations`` entry records the source dataset and layer, mask
mode, calibrated frequency units, retained-frequency fraction, circle and
freehand geometry, and the use of conjugate-symmetric masking.

Experimental robust PCA background extraction
---------------------------------------------

Robust PCA background extraction is experimental. Results are saved as new
datasets rather than replacing their source. Principal Component Pursuit
decomposes the input matrix into a low-rank background and sparse foreground
using an inexact augmented Lagrange method. Metadata records the matrix
construction, regularization, tolerance, iteration limit, convergence error,
recovered rank, sparse fraction (the share of the saved foreground's values that are
not 0, noise included), the SVD solver chosen (``svd_solver``) and the one that ran
(``solver``), optional rank cap, smoothing, and for a single image the size and
stride of the patches used.

The run has converged when background and foreground add up to the data to the
tolerance (``relative_error``) and the two no longer pull against each other
(``balance_error``, below ``balance_tolerance``): the two criteria of Lin, Chen and Ma,
`arXiv:1009.5055 <https://arxiv.org/abs/1009.5055>`_. When the background needs the whole
maximum rank you set, the second one cannot be reached: the run ends when nothing
changes any more. Empty pixels (NaN) count as not measured, and nothing is assumed for
them. But a pixel that is measured in only one or two layers, at the border after a drift
correction for example, goes largely into the foreground. Pixels empty in every layer, and empty layers, take no part (``matrix_shape`` is
the size of the matrix without them).

The experimental status means that the stored provenance is especially
important: it lets users compare settings, reproduce promising decompositions,
and reject unsuitable ones without modifying the source dataset.

Experimental particle analysis
------------------------------

Particle analysis is experimental. Particle label maps store
``pyathina_particle_analysis`` with the source layer, complete segmentation
recipe, calibrated axis and area units, and a per-object measurement table.
The operation history also records the source dataset, particle count, and
segmentation parameters so the label map remains reproducible independently of
a separately exported CSV file.

Users should treat the saved measurements as segmentation-dependent results
and keep the label map with the measurement table for review.
