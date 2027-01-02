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
* Line ROIs can be dragged by their endpoints or body after they are created, or
  their ends typed over the graph of the profile (:ref:`typed-ends`).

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
Data Browser and press **Display** (or right-click > **Display**), or
right-click and choose **Append to graph** for a graph that is open. Each added
curve takes the color of its mark on the image, or another one when the graph
has that color already. To compare line shapes, **Analysis > Spectra** (and the 1D data processing panel) has, among
others:

``Mean = 1``
   Divide a curve by its average value.

``Mean = 0``
   Subtract the curve's average value.

``Region Mean`` and ``Region Max``
   Divide a curve by the mean or the maximum in a range you set on the graph.

Each result is a new saved profile; the original stays as it is.

.. _plot-y-vs-x:

Plot one curve against another
------------------------------

Select two curves of the same number of points in the Data Browser and choose **Graph >
Plot Y vs X…**, or right-click > **Plot Y vs X**: both offer both ways round, ``signal vs field`` and
``field vs signal``. The values of the second one become the x axis, also in
uneven steps or going back and forth, as in a field loop. The result is a curve
of its own, ``signal_vs_field``: fits, exports, saved graphs and figures take it
as any other. It does not change when you change the two curves later: plot them
again. Points without an x are left out, and the status bar says how many.
The points are taken by their number: the status bar says so when the two were
recorded over other energies, or one of them the other way.

In the console's Igor mode ``Display signal vs field`` does the same. Typed
again for the same two waves it gives ``signal_vs_field`` the values of now;
waves of the same names in another folder get a curve of their own,
``signal_vs_field_1``. ``Interpolate2`` puts a curve on other x values::

   Display signal vs field
   Interpolate2/T=1/N=500 field, signal             // straight lines: signal_L
   Interpolate2/T=2/N=500/Y=smooth field, signal    // cubic spline: smooth
   Interpolate2/T=1/I=3/Y=other field, signal       // at the x of the wave other

``Interpolate2`` puts the points in order itself, leaves out those without a
value, and counts points at one x with their mean. There is no value (NaN)
outside of the data.

A text file with columns needs none of this: its first column is x
(:ref:`text-spectra`).

Plane profiles
--------------

``Plot plane profile`` extracts a slice through a stack along a line ROI. The
horizontal axis follows distance along the line; the vertical axis follows the
stack/layer coordinate. Image-distance measurements for plane-profile windows
use the panel of the images (:ref:`measuring`), with the same scale and cursor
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
you type instead stays for every layer, until you type the recorded one again.
An energy per pixel or a work function that only some layers record holds for the
whole stack if they all have the same. If they have different ones, a layer
without it has no energies and no spectrum until you type the number. What no
layer records is the number that you restored with saved parameters, or else the
one the window begins with: 0.00558659 eV/px, 4.27 eV, and 0 for a start voltage or
a photon energy. An energy per pixel or a work function stays in the open window when
a change of the image loses its record. The text below the graph says which numbers
are not recorded.

Turn, flip or shift the image first, then set Low KE and High KE and draw the line: they stay
at their x and y, so after such a step set them again. The text below the graph says so, and
where the steps of x and y differ it can ask for the energy per pixel as well. Saved parameters
come back at the x and y they were saved with. Binning, cropping or another scale keep the
energies.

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

.. _stitch-spectra:

Stitching spectra: one wide spectrum from several windows
---------------------------------------------------------

An image of the dispersive plane shows only some eV at a time. For a wider
spectrum, measure several images at other start voltages, so that their energy
ranges overlap, and stitch them.

.. figure:: _static/manual/stitch-spectra.png
   :alt: The window Stitch Spectra with five overlapping windows of an Fe 2p spectrum.
   :width: 720px

   (1) the windows and what each was matched by, (2) what may differ from
   window to window, (3) how they are joined, (4) whether the overlaps agree,
   (5) the stitched spectrum over the matched windows, and below them the
   windows as measured, (6) the differences left in the overlaps (shaded).

**From a stack**, a layer for each start voltage: open its **XPS profile**, set
the XPS scale, draw the line and press **Stitch Layers…**. The same line, width
and markers are used on every layer, each with its own start voltage, photon
energy, energy per pixel and work function where the file records them. An energy
per pixel, photon energy or work function that you typed counts for every layer. A
layer that has no energies in the XPS profile stops it, with a message that names
the layer. Where
the file does not record the start voltages, athina asks for them: the first
value and the step, or a list. A line moved in the XPS profile moves here too.

**From spectra** in the Data Browser: select two or more and choose **Analysis >
Spectra > Stitch Spectra…** (also in **1D Data Processing**). Their points can
have any spacing, order and direction, in meV, eV or keV. All must have binding
energies, or all kinetic energies: the name of the axis says which.

1. Look at the sentence in the lower left. Green: the overlaps agree within
   about the noise. Orange: they do not, or something is missing, and it says
   where. The lower graph shows the differences: they should scatter around 0.
   An overlap that is too short to match by is compared too; with few points, or
   with many overlaps, more of a difference is taken for noise.
2. **Match by** what can differ. **Factor**: only the brightness, as after a
   change of the beam current or the exposure time. If a dark image was
   subtracted, this is the right choice, and the most certain one. **Offset**:
   only the level. **Factor and offset**: both. That needs a line in every
   overlap.
3. Untick a window that is not good; the others are matched anew.
4. **Save Spectrum** makes a new dataset, ready for peak fitting
   (:doc:`how_to_peak_fitting`). Its history holds the windows, the line, the
   calibration, all factors, offsets and shifts with their errors, and your
   choices.

**Fixed window.** One window keeps its values, the one in the middle if you
choose no other (a double-click on its row does it too).

**Join.** *Soft crossover*: in an overlap, each window counts less towards its
end, and less where it is noisier. *At the middle of the overlap*: one window up
to there, then the next; a window that lies wholly inside another one is used
only where that one has no values. *Mean*: all count the same.

**Leave out at each end.** The edges of the detector are often darker. This
leaves out a share of each window at both ends.

**Correct small energy shifts.** Moves a window by up to 0.5 eV, but only where a
line in its overlap shows clearly by how much (4 of its errors or more). 0 means
that a line shows that it needs none (within 2 errors). Else the table says
*not found*, and the window stays where it is: a slope without a line can just as
well be a factor or an offset. The next window beyond it can still be moved, but only to
agree with that neighbour, and its error is only that of this step. How far it is
from the fixed window is then not known: the sentence says so, and the shift is
orange.

**Correct the detector's sensitivity.** For the layers of a stack: the same
pixels measured every window, so what stays the same along the line is the
detector, and what moves with the energy is the spectrum. athina finds a smooth
curve of the sensitivity and divides by it. It needs three windows or more that
overlap by about 40 %. If these show that the detector is uneven by more than
2.5 %, and clearly by more than the noise, the sentence says so: then tick this.
If the start voltage changes by only a few pixels from layer to layer, or the
layers are noisy, the curve can be noise too. Its error is large then, the
sentence says that, and you should untick it. Ends that are left out shorten the
overlaps: with less than 20 % left, the sensitivity cannot be found.

What to know about the result:

* A factor and an offset can be told apart only where the signal varies much in
  the overlap. No detector is quite even, and one that is a little darker towards
  its ends looks like an offset there. So the errors of *Factor and offset* count
  1 % of unevenness: where the signal varies by 20 % in an overlap, this is 5 %
  of the factor. Where it varies by less than about 10 %, athina matches the
  factor alone and says so in orange. That is right if the windows have no offset
  of their own; one of 5 % of the signal makes the factor wrong by about 5 %.
  Choose overlaps with a line in them when you measure: a slope is not enough.
* The values are not converted: when the spectra are in different units (pA and
  nA), the sentence says so in orange.
* A detector that is evenly brighter towards one end cannot be told from the
  spectrum. It is **not** corrected and **not** in the errors: if one end is 5 %
  brighter than the other, each factor is off by up to 5 % from window to window.
* Where no window measured, the spectrum has no values (NaN), and the sentence
  says where. The parts on both sides of a gap are not matched to each other.
* Two windows are matched only by energies where both have values, eight points
  at least. If fewer would be left, or more than a third of the points would be
  lost by this, those beside a gap of one or two missing values count too, as in
  two spectra whose points were measured in turn.
* The result has even steps, as fine as the finest of the windows, but hardly more than
  20 000 of them. When a part was measured in much finer steps than the result can
  have, the sentence says so: narrow lines are lost there. Untick windows far away.
* The errors come from the noise, and are larger where the overlaps agree less
  well than the noise allows. Each window is matched to its neighbours, so the
  errors grow with the distance from the fixed one. The noise is the scatter of
  the points themselves, of points so far apart that they are independent.
* A window without light (the beam was lost, say) is made as bright as the others,
  and its noise with it. The sentence names a layer that is more than 3 times
  weaker than the others, and a spectrum that is more than 5 times as noisy:
  untick it if it had no light.
* The energies of the result are evenly spaced, by the finest step of the
  windows. Values between points are interpolated once. This smooths a little:
  the points scatter less than measured ones, and neighbours are not
  independent. The history says by how much.

Axes, titles, legend and drawing
--------------------------------

Double-click the numbers of an axis, its title, a name in the legend or a curve to change how it looks; **⌘T** opens the
drawing tools. The data stay as they are. All of it: :doc:`how_to_axes_legend`.

**Graph > Save Graph…** keeps the graph of a saved profile under a name, with all curves you added, its legend, axes and
drawing. **Graph > Saved Graphs** opens it again (:ref:`saved graphs of curves <saved-curve-graphs>`).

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
   it was set on: where its points are other distances apart since (``Set
   scale``, **Change Scaling…** of a saved profile), it is let go. Where all
   are moved by the same amount, it stays.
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
a lightly transparent label (:ref:`drawing`). ``Edit…`` opens the drawing
tools: drag a mark or its ends and the value follows, double-click the label
to put your own name in place of ``D`` or ``R``, and press Delete to remove
the selected mark (⌘Z brings it back). Use ``Clear`` to remove every
mark of the active image, on all layers.

Distances on images
-------------------

Key **I** measures on the image in front, with a red cursor 1 and a blue cursor 2:
see :ref:`measuring`.
