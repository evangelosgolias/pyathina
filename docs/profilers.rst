Profilers: from an image to a measurement
=========================================

Profilers turn selected image regions into curves or slices. They sample the
**numerical image values**, not the displayed colors: changing contrast does
not change a profile. Open the **Profilers** panel (**Window > Panels > Profilers**), activate
your source image, and check the target name at the top.

Choose what you want to measure
--------------------------------

.. list-table:: Four ways to sample data
   :header-rows: 1
   :widths: 18 26 34 22

   * - Profiler
     - Selection
     - Result
     - Typical use
   * - Line
     - A line on the current layer
     - Intensity versus distance along the line
     - Domain walls, edges, feature spacing
   * - Z
     - An area through the stack
     - Mean or summed intensity versus Z
     - Energy spectra, time traces, angular scans
   * - Plane
     - The same line through every layer
     - A distance-versus-Z intensity image
     - Track where a feature changes through a stack
   * - XPS
     - A line on an energy-dispersive image
     - Intensity versus calibrated kinetic or binding energy
     - Spectra from a dispersive detector image

.. figure:: _static/manual/profilers-tab.png
   :alt: The Profilers panel.
   :width: 560px

   The **Profilers** panel: (1) target image, (2) drawing tools,
   (3) **Plot z-profile**, (4) **Plot line profile**, (5) **Plot plane
   profile**. The menu **Profiles** has the same plots (**Z-profile**,
   **Line Profile**, **Plane Profile**, **XPS Profile**) and
   the drawing tools (**Draw ROI**).

Place and adjust the selection
------------------------------

1. Activate the source image and choose **Line**, **Rectangle**, **Circle**,
   **Ellipse**, or **Polygon** in ROI Draw. Place the selection over your feature.
2. Press the appropriate **Plot ... profile** button. If no suitable selection
   exists, pressing the plot button first enables drawing and waits for it.
3. Move or resize the selection while watching the open profiler. For a line,
   drag either endpoint to change direction/length, or its body to move it.
   Places can be typed too, over the graph (:ref:`typed-ends`).
4. Inspect the curve before saving. On the active source, moving an area
   updates the open Z profile; moving a line updates its open profile.
   Changing layers updates the current-layer line/XPS curve.

For a quick rectangle, Shift-drag; Shift-click outside removes any ROI. Or drag
a marquee, click inside it and choose **Z-profile** or **Save ROI**; click inside
an ROI and choose **Remove ROI** to remove it. Areas work
with the Z profiler; line and plane profilers need a line. Many other processing
operations accept only a rectangular ROI even though Z profiling supports
circles, ellipses, and polygons too.

How a line profile works
------------------------

The profiler samples points from the line's start to its end, interpolating
image values between pixel centres. Distance starts at zero and follows the
physical line length using X/Y calibration. Check Inspector first if the axis
shows pixels when you expect micrometres.

**Width** is the width of the sampling strip in **pixels**, perpendicular
to the line. Width 1 samples the centre line; larger widths average parallel
samples across the strip, 1 px apart. This can reduce noise but also mix
adjacent features. Igor athina's line profile **Sampling** w and its iXPS
**Width** w average 2w + 1 lines: they are Width 2w + 1 here. Its plane
profile's **Width (px)** is the same as here. Where the steps of an axis are
uneven, a slanted line bends when it is counted in pixels: the strip is
perpendicular to it at each place, and is drawn so.
It does not change the drawn curve's thickness. **Reverse** changes the direction
of an ordinary spatial line profile.

On a map of angles (units degrees or radians) and on a phase, a point takes the
nearest pixel's angle, and a wider strip the circular mean, as ``Binning`` does:
179° and −179° are 2° apart, and between them lies 180°, not 0°. An
unwrapped phase is interpolated as other values are.

For example, draw across a domain boundary and move the endpoints beyond both
sides. Begin with a narrow strip, then increase width while checking that the
boundary remains representative of the selected region.

.. figure:: _static/manual/line-profile.png
   :alt: A line profile window.
   :width: 100%

   A live curve is a preview until you press **Save**: (1) **Width**,
   (2) **Measure**, (3) the curve, (4) **Save**.

How a Z profile works
---------------------

The same area is sampled in each layer. **Mean value** reports average intensity
inside it; **Summed ROI intensity** reports its total. Increasing area can improve
averaging, but can also mix different structures. Sums increase with the number
of selected pixels, so keep area consistent when comparing total signals.

A rectangle takes every pixel it touches, as **ROI stats**, **Crop** and Igor
athina's Z profile do; a circle, an ellipse or a polygon takes the pixels whose
centres lie inside. Pixels without a value (NaN, as in the empty corners of a
rotated image) are left out of the mean and the sum; a layer with no value in
the area shows NaN. Where the number of such pixels changes from layer to layer,
the sum changes with it (the line below the graph says so): use the mean.

On a map of angles and on a phase the mean is the circular one, as for a wide
line above: 179° and −179° average to 180°. So it is in the t profile, the t–z
map, the console's ``Spectrum`` and the mean of a particle (**Particle
analysis**); an unwrapped phase has its ordinary mean. **ROI stats** keeps Igor's
plain numbers and adds the mean of the angles where the two differ
(:doc:`basics/image_window`).

The horizontal axis uses actual Z coordinates: energy, time, angle, or layer
index according to the dataset. Moving through layers changes the current-layer
indicator; it does not turn the Z profile into a spatial line profile. Align
moving stacks first so the fixed area follows the same physical region.

How a plane profile works
-------------------------

The tool samples the same spatial line in every layer, then places the resulting
profiles together as an image. Horizontal position is distance along the line,
vertical position is Z, and color represents sampled intensity. Width controls
averaging across the strip, as for a line profile. Use this to see whether an edge
moves or its intensity changes through a scan. **Save** keeps the slice
as a dataset in the Data Browser. Where the Z values turn back, as a field run up
and down, they can be no axis of an image: the vertical position is the number of
the layer then, and the record of a saved slice keeps the values.

How XPS calibration works
--------------------------

XPS profiling interprets position along a detector's dispersive direction as
energy. Set the **Low KE** and **High KE** crosshairs to define that direction.
**STV** gives the kinetic energy at their midpoint, and **EPP** gives energy
per pixel along it. With two lines a known energy apart, put the **Measure**
cursors on them and press **Calibrate**: it sets **EPP**. Supply **hv** (photon
energy) and **W_f** (work function) for binding energy, using
``BE = hv - KE - W_f``. When the layers of an image have their own values
recorded, or the z axis is a scan of the start voltage or the photon energy, the
four follow the layer shown; a value you type instead stays for every layer.

The calibration stays anchored to those markers when you move or redraw the
sampling line. The XPS axis retains its Low-KE to High-KE convention rather than
using ordinary spatial Reverse. Check calibration against a known reference;
a Z scan whose layers already represent energy usually calls for a Z profile,
not dispersive-image XPS calibration. **Stitch Layers…** makes one wide spectrum
from layers at several start voltages (:ref:`stitch-spectra`).

Measure, compare, and keep the result
-------------------------------------

**Measure** enables two graph cursors: drag them to inspect coordinate and
intensity differences. **Style** changes appearance; **Compare** overlays
the same area or line of another dataset, given by its Data Browser path. A line
keeps its width on the sample: 8 px are 4 px on an image binned 2 × 2. An XPS
profile takes the other image's own start voltage and, on a binding-energy axis,
photon energy; one you typed in the window holds for both, and the status bar
says which was taken where the two differ. For peak fitting
(:doc:`how_to_peak_fitting`),
baseline or background subtraction, smoothing, normalisation or energy
calibration (:ref:`calibrate-profile`), open the curve window's
**Process ▾** menu; it works on that window's curve.
**Window > Panels > 1D Data Processing** (and **Analysis > Spectra**) holds the same tools for the active
curve.

Press **Save** in a curve window to keep its values and sampling geometry.
Moving the live ROI afterwards does not rewrite that saved measurement. Use
**Show saved profiles** on the source image to redisplay recorded sampling
locations. Save the **experiment** afterwards to persist the results, and use
**File > Export > Export Profiles…** (:ref:`export-profiles`) to share the values of saved curves.
Copying a graph produces a figure, not a saved profile dataset.

For cursor scaling, reciprocal measurements, annotations, and saved-profile
comparison controls, see :doc:`how_to_profiles`. Step-by-step pages:
:doc:`basics/z_profile`, :doc:`basics/line_profile`, :doc:`basics/plane_profile`.
