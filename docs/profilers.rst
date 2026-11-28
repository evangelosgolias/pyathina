Profilers: from an image to a measurement
=========================================

Profilers turn selected image regions into curves or slices. They sample the
**numerical image values**, not the displayed colours: changing contrast does
not change a profile. Open **Window > Operations Panel > Profilers**, activate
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

.. figure:: _static/guide/profiler.svg
   :alt: Profiler controls with numbered arrows identifying the source, drawing tools, and profile buttons.
   :width: 100%
   :target: _static/guide/profiler.svg

   Choose the geometry and profiler for the question you want to answer.

Place and adjust the selection
------------------------------

1. Activate the source image and choose **Line**, **Rectangle**, **Circle**,
   **Ellipse**, or **Polygon** in Draw. Place the selection over your feature.
2. Press the appropriate **Plot ... profile** button. If no suitable selection
   exists, pressing the plot button first enables drawing and waits for it.
3. Move or resize the selection while watching the open profiler. For a line,
   drag either endpoint to change direction/length, or its body to move it.
4. Inspect the curve before saving. On the active source, moving an area
   updates the open Z profile; moving a line updates its open profile.
   Changing layers updates the current-layer line/XPS curve.

For a quick rectangle, drag a marquee, click inside it and choose **Z-profile**
or **Save ROI**; click inside an ROI and choose **Remove ROI** to remove it. Areas work
with the Z profiler; line and plane profilers need a line. Many other processing
operations accept only a rectangular ROI even though Z profiling supports
circles, ellipses, and polygons too.

How a line profile works
------------------------

The profiler samples points from the line's start to its end, interpolating
image values between pixel centres. Distance starts at zero and follows the
physical line length using X/Y calibration. Check Inspector first if the axis
shows pixels when you expect micrometres.

**Profile width** is the width of the sampling strip in **pixels**, perpendicular
to the line. Width 1 samples the centre line; larger widths average parallel
samples across the strip. This can reduce noise but also mix adjacent features.
It does not change the drawn curve's thickness. **Reverse** changes the direction
of an ordinary spatial line profile.

For example, draw across a domain boundary and move the endpoints beyond both
sides. Begin with a narrow strip, then increase width while checking that the
boundary remains representative of the selected region.

.. figure:: _static/guide/profile-result.svg
   :alt: Spatial curve extracted from the demonstration image, showing width, measurement, and Save controls.
   :width: 100%
   :target: _static/guide/profile-result.svg

   A live curve is a preview until you save the measurement.

How a Z profile works
---------------------

The same area is sampled in each layer. **Mean value** reports average intensity
inside it; **Summed ROI intensity** reports its total. Increasing area can improve
averaging, but can also mix different structures. Sums increase with the number
of selected pixels, so keep area consistent when comparing total signals.

The horizontal axis uses actual Z coordinates: energy, time, angle, or layer
index according to the dataset. Moving through layers changes the current-layer
indicator; it does not turn the Z profile into a spatial line profile. Align
moving stacks first so the fixed area follows the same physical region.

How a plane profile works
-------------------------

The tool samples the same spatial line in every layer, then places the resulting
profiles together as an image. Horizontal position is distance along the line,
vertical position is Z, and colour represents sampled intensity. Width controls
averaging across the strip, as for a line profile. Use this to see whether an edge
moves or its intensity changes through a scan. **Save profile** keeps the slice
as a dataset in the Data Browser.

How XPS calibration works
--------------------------

XPS profiling interprets position along a detector's dispersive direction as
energy. Set the **Low KE** and **High KE** crosshairs to define that direction.
**STV** gives the kinetic energy at their midpoint, and **EPP** gives energy
per pixel along it. Supply **hv** (photon energy) and **W_f** (work function)
for binding energy, using ``BE = hv - KE - W_f``.

The calibration stays anchored to those markers when you move or redraw the
sampling line. The XPS axis retains its Low-KE to High-KE convention rather than
using ordinary spatial Reverse. Check calibration against a known reference;
a Z scan whose layers already represent energy usually calls for a Z profile,
not dispersive-image XPS calibration.

Measure, compare, and keep the result
-------------------------------------

**Measure** enables two graph cursors: drag them to inspect coordinate and
intensity differences. **Style** changes appearance; **Compare dataset** overlays
a compatible saved curve. For smoothing, normalisation, or baseline subtraction,
activate the curve and open **Window > 1D Operations Panel**.

Press **Save** in a curve window to keep its values and sampling geometry.
Moving the live ROI afterwards does not rewrite that saved measurement. Use
**Show saved profiles** on the source image to redisplay recorded sampling
locations. Save the **experiment** afterwards to persist the results, and use
**File > Export > Profile as TXT...** for a selected saved curve when sharing values.
Copying a graph produces a figure, not a saved profile dataset.

For cursor scaling, reciprocal measurements, annotations, and saved-profile
comparison controls, see :doc:`how_to_profiles`. The complete illustrated
import-to-profile example is in :doc:`visual_walkthrough`.
