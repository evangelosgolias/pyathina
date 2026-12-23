Profiles, ROIs, and measurements how-to
=======================================

For a practical explanation of the four profiler types and their sampling
behaviour, start with :doc:`profilers`. This page covers detailed controls.

Drawing ROIs and profiles
-------------------------

The Profiler panel provides a compact ``ROI Draw`` selector for choosing the
geometry you want to place on the active image. Lines, rectangles, circles,
ellipses, and polygons can be used as visual annotations and, where supported,
as profile ROIs. The selected shape button turns yellow; ``Clear`` removes the
active drawing selection immediately. For labels, arrows and shapes that are
only there to be seen, use the drawing tools (⌘T, :ref:`drawing`).

Essential shortcuts remain available:

* Shift-drag draws a rectangular ROI; Shift-click outside removes any ROI
  (rectangle, circle, ellipse, polygon or point).
* Or drag a marquee, click inside it and choose **Z-profile** or **Save ROI**.
* Click inside an ROI for its menu (Z-profile, Remove ROI).
* Line ROIs can be dragged by their endpoints or body after they are created.

Z profiles
----------

Choose an ROI statistic, then press ``Plot z-profile``. The default statistic
is ``mean value`` (**Preferences > Plots** can change it): each layer
contributes the mean intensity inside the ROI.
If no ROI is already present, athina selects rectangle drawing and waits for
you to draw the ROI before plotting.

Rectangular, circular, elliptical, and polygonal ROIs can be used for z
profiles. A saved z-profile's area, whatever its shape, stays marked on the
source image: ``On image`` in its window hides or shows the mark, the drawing
tools restyle it or give it another tag (:ref:`drawing`), and ``All saved``
shows every saved profile of the image together.

Line profiles
-------------

Use a line ROI to extract intensity along a spatial line. The profile width is
controlled by ``Width`` and is reported in the profile window. Line
profiles can be saved with their acquisition geometry, and saved geometries can
be shown again on the source image.
If no line is already present, pressing ``Plot line profile`` selects line
drawing and waits for you to draw it.

Saved line profiles can be shown together in one graph: select them in the
Data Browser, right-click and choose **Append to graph**. To compare line
shapes, **Analysis > Spectra** (and the 1D data processing panel) has, among
others:

``Mean = 1``
   Divide a curve by its average value.

``Mean = 0``
   Subtract the curve's average value.

``Region Mean`` and ``Region Max``
   Divide a curve by the mean or the maximum in a range you set on the graph.

Each result is a new saved profile; the original stays as it is.

Plane profiles
--------------

``Plot plane profile`` extracts a slice through a stack along a line ROI. The
horizontal axis follows distance along the line; the vertical axis follows the
stack/layer coordinate. Image-distance measurements for plane-profile windows
reuse the Explore Images measurement logic, including scale handling and cursor
colors.
If no line is already present, pressing ``Plot plane profile`` selects line
drawing and waits for you to draw it.

XPS profiles
------------

``Plot XPS profile`` opens a line-profile variant for dispersive-plane images.
Use the Low KE and High KE crosshairs to calibrate the energy direction, set
``STV`` and ``EPP`` for the kinetic-energy scale, and enter ``hv`` and
``W_f`` when a binding-energy axis is needed. The calibrated energy scale is
fixed from Low KE to High KE; the sampled line can be redrawn or moved without
changing the energy calibration. Saved XPS profile geometry can be restored on
demand with ``All saved``.

The window opens with the start voltage, energy per pixel, photon energy and
work function that the image's metadata record, for the layer shown; a value
you type instead stays.

**Point trace** works here as in the line profile (:ref:`point-trace`):
the mouse over the spectrum shows, as a dot on the line, where that energy
was sampled; with ``Measure`` on, the two cursors show as red and blue dots.
``Dispersion`` keeps one movable energy marker linked to a point on the
image instead.

To profile many images the same way, set up one XPS profile and choose
**Presets > Save current parameters**; the line, width and XPS scale are
kept with the experiment. Then select the images in the Data Browser and
right-click **XPS profiles from saved settings**: each image gets its own
``<name>_xps`` profile, with its own start voltage, photon energy, energy per
pixel and work function when its metadata has them. **Presets > Restore saved
parameters** does the same for the active image; on the image they were saved
from, values you had typed come back. The line is kept with the unit of its
image: an image in nm takes a line drawn in µm at the same place, one in
pixels is refused, and one without a unit takes the line by its numbers.
The energy per pixel and the width are kept for the size of the pixels they
were set on: an image binned 2 × 2 gets twice the energy per pixel and half the
width, so that the energies and the strip on the sample are the same. The
status bar says so. (Parameters saved by athina 1.50 or before get this from
the image they were saved on; when it is no longer in the experiment, they are
used as they are.)

Measuring distances in profile graphs
-------------------------------------

The line-profile and z-profile graph windows share the same measurement
principles:

1. Press ``Measure``. The button turns green and the measurement controls
   appear.
2. Drag the red cursor 1 and blue cursor 2 to the desired positions.
3. Read the cursor positions first, followed by Δx and Δy.
4. Set a scale from a distance you know. In a line profile, ``Calibrate`` asks
   for the real distance between the two cursors and ``Scale`` for the real
   length of the line drawn on the image; the x-axis then shows the calibrated
   distance. In an XPS profile, ``Calibrate`` asks for the energy between the
   two cursors, the splitting of a doublet, say, and sets ``EPP`` from it: the
   energies change with it, ``STV`` stays at the middle of Low KE and High KE.
   In a z-profile, ``Scale`` asks for the known Δx and Δy between the
   cursors, and the plotted axes stay as they are. A scale holds for the axis
   it was set on: where the numbers of that axis are changed (``Set scale``,
   Set dataset scaling of a saved profile), it is let go.
5. Turn on ``Reciprocal`` when you need reciprocal distances.
6. Press ``Mark Δ`` to mark the X distance on the plot. Hold Shift while
   pressing the button to mark the Y distance.
7. Press ``Spacing`` and click consecutive features: numbered lines mark
   them, and the report gives the average spacing and the standard deviation
   of the spacings (of a sample, n − 1; a single spacing has none). With
   ``Reciprocal`` on it gives the average of the reciprocals, which is not
   the reciprocal of the average spacing. Press ``Spacing`` again to finish.
8. Press ``Clear`` to remove every ``Mark Δ`` mark, spacing line and scale
   label. The cursors return to the middle of the view; the scale stays set.

Marks, spacing lines and cursors never stretch the graph's autoscale: a new
profile always fits its own data.

When no scale has been set, the UI reports axis-referenced measurements and
does not label them as scaled. When a scale is set, the cursors' Δx reads the
scaled distance, and so does Δy when it was scaled too; ``Spacing`` reports the
original-axis and the scaled distances. The line under the readout says which
scale is set.

Measurement markings
--------------------

A marked distance or angle on an image is a drawing object with its value in
a lightly transparent label (:ref:`drawing`). ``Edit`` opens the drawing
tools: drag a mark or its ends and the value follows, double-click the label
to put your own name in place of ``D`` or ``R``, and press Delete to remove
the selected mark (⌘Z brings it back). Use ``Clear markings`` to remove every
mark of the active image, on all layers.

Explore Images distance measurements
------------------------------------

The Explore Images ``Measure distance`` tool places a red cursor 1 and a blue
cursor 2 on the active image. Drag either cursor to update the report. If the
mouse press starts on a measurement cursor, Shift-drag moves both cursors
together while preserving their separation.

Closing the measurement report ends the measurement operation and removes its
cursors.
