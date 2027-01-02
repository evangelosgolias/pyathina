Z-profile
=========

A spectrum (or time trace, or angular scan) from an area: the mean or summed
intensity inside the ROI, layer by layer.

.. figure:: ../_static/manual/z-profile.png
   :alt: A z-profile window showing a spectrum.
   :width: 100%

   Z-profile of a rectangle on an energy stack.

1. **Set scale** — calibrate the horizontal axis (start, step and end), for
   this stack. Its name and unit stay, and unevenly spaced energies stay so:
   step is their mean.
2. **Measure** — two cursors for positions and differences.
3. **Process ▾** — peak fitting (:doc:`../how_to_peak_fitting`),
   baseline, smoothing and normalization of this curve.
4. **Live curve** — follows the ROI as you move it; the dashed line marks the
   layer shown in the image window.
5. **Save** — keeps the curve and its ROI in the :doc:`data_browser`.

Steps
-----

1. Open the stack (:doc:`image_window`).
2. Make an area, in any of these ways:

   * drag a marquee and choose **Z-profile** from its menu (done — skip step 3);
   * **Shift-drag** a rectangle;
   * **Profiles > Draw ROI** (or the Profilers panel's **ROI Draw**): rectangle, circle, ellipse or polygon.

3. Press **Z**, or **Plot z-profile** in the Profilers panel.
4. Move or resize the ROI; the curve follows. **Centre x y** over the graph shows
   its middle: type a number there and press ↵, and the area goes there with its
   size and shape (:ref:`typed-ends`). Press **Save** to keep it.

.. figure:: ../_static/manual/profilers-tab.png
   :alt: The Profilers panel.
   :width: 560px

   The **Profilers** panel: (1) target image, (2) drawing tools,
   (3) **Plot z-profile**, (4) **Plot line profile**, (5) **Plot plane
   profile**.

Good to know
------------

* **⇧⌘C**, or **Copy values** in the graph's right-click menu, copies the
  numbers as text (tab-separated, every curve of the graph with its x), to
  paste into Igor or a spreadsheet. **Copy** and **⌘C** copy the picture.
* **⌘I** shows cursors A to D, to read points of the curves and the differences
  between them (:ref:`cursors-on-graphs`).
* Double-click the numbers or the title of an axis to change them, and ⌘T to draw
  on the graph (:doc:`../how_to_axes_legend`).
* A saved area is marked on its image with a short tag: ``zprof``,
  ``zprof_0``, … **On image** in its window hides or shows the mark; the
  drawing tools (⌘T) restyle it or give it another tag (:ref:`drawing`).
* The middle of an area is the middle of the box around it, for a polygon too.
  It stays on the image. A part of the area outside the
  image counts for nothing.
* **Mean value** or **Summed ROI intensity**: choose above **Plot z-profile**;
  the open curve and its Compare change at once, and the window's title says
  which it is: ``Z profile (mean)`` or ``Z profile (sum)``.
  Sums grow with the area, so keep it fixed when comparing.
* The horizontal axis uses the stack's Z coordinates (energy, time, angle or
  layer index).
* **Align a moving stack first** (Drift panel), or the area drifts over
  different features.
* **Compare** overlays the profile of the same area in another dataset, given
  by its Data Browser path; it follows changes of that dataset, and a scale
  of your own (**Set scale**) moves its energies along. Drop saved
  profiles from the Data Browser onto the graph to add more curves. Units of
  one quantity (nm and µm, meV and eV) are converted, for Compare and for
  dropped curves. A curve without a unit (from a text file, say) is taken in
  the graph's, and the status bar says so. A curve in another quantity is
  drawn by its numbers, and w1 / w2 with it is refused. So it is with a curve
  of binding energies on an axis of kinetic energies, and the other way round.
* **Field loops** (up and down again) have two values at each field: two loops
  run over the same fields are put together point by point (w1 / w2 and the
  other formulas), also when the fields were read back and differ a little;
  with a loop over other fields the formula is refused, and a point whose field is
  missing has no value. **Loess** smooths a loop
  along its path, so that its branches stay apart. A spectrum has no branches:
  over energies, all points count together, however often they were scanned.
* **Marquee on the graph**: zoom, plus **Trace calcs** (pull to zero,
  normalize to one, maximum to one, normalise to a profile, custom formula).
  A region needs the graph's own x axis: with **Power Spectrum (FFT)** or
  **Y vs. Y'** on (right-click > **Plot Options > Transforms**) it is refused.
* Fitting, baselines, smoothing and normalization: **Process ▾**, or
  **Analysis > Spectra** (or the 1D Data Processing panel) for the active curve.

See also: :doc:`line_profile` · :doc:`plane_profile` · :doc:`../profilers`
