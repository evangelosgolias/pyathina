Line profile
============

Intensity along a line on the shown layer: domain walls, edges, feature
spacing.

.. figure:: ../_static/manual/line-profile.png
   :alt: A line profile window.
   :width: 100%

   Line profile across a domain pattern.

1. **Width** — pixels averaged across the line. Wider means less
   noise, but neighbouring features mix.
2. **Point trace** — the mouse over the graph shows its point on the
   image (on to start with).
3. **Measure** — two cursors for distances and intensity differences.
4. **Process ▾** — peak fitting (:doc:`../how_to_peak_fitting`),
   baseline, background (XPS), smoothing and normalization of this curve.
5. **Live curve** — follows the line as you move it, and the layer as you
   change it.
6. **Save** — keeps the curve and the line in the :doc:`data_browser`.

Steps
-----

1. Open the image (:doc:`image_window`).
2. **Profiles > Draw ROI > Line** (or **ROI Draw > Line** in the Profilers panel), and draw the line on the image.
3. Press **L**, or **Plot line profile**.
4. Drag the line's ends to change it, or its body to move it, or type where
   it goes **From** and **to** (:ref:`typed-ends`). The ends stay on the image.
5. Set **Width**, then **Save**.

.. _typed-ends:

Typing the ends
---------------

The fields over the graph show the ends of the line, **From x y to x y**, in
the units of the image's axes, or in pixels (px) where it has none. Type a
number and press ↵ or Tab: the line goes there, and everything that follows it
when you drag it: the plane profile and the XPS profile along the line too.

* The place is used as you type it, between the pixels too. What the fields show
  is enough to put the same line on another image.
* A place outside the image becomes its edge, the centre of the last pixel. The
  lower edge of the window says so.
* What is no number stays in its field to be corrected, and the line stays where
  it is. So it is with two ends at one place. **Esc** puts the old number back.
* The fields show the numbers of the axes also when you gave the line another
  length with **Scale**.

.. _point-trace:

Point trace
-----------

.. figure:: ../_static/manual/point-trace.png
   :alt: Dots on the line of an image: the mouse and the two cursors.
   :width: 80%

   Point trace: where the graph's mouse (1) and cursors (2) are on the line.

With **Point trace** on, moving the mouse along the graph moves a magenta dot
along the line on the image: the dot marks the sample under the mouse, and
the graph shows the same dot on the curve. With **Measure** on, the two
cursors show on the line too, as dots in their colors: red for cursor 1,
blue for cursor 2. With **Fourier Transform (FFT)** or **Y Against Y′** on
(right-click > **Show as**) the graph shows no places of
the line, and there are no dots. Press **Point trace** to turn the dots off. A new
profile window starts with it on; **Preferences > Plots** can start it off
(:ref:`plot-defaults`).

Good to know
------------

* The x axis is the distance along the line, in the unit of the image's x
  and y. When they differ (a band map's deg and eV), a slanted line is
  measured in pixels, ``distance (px)``, as in the :doc:`slice_viewer`; a
  level or upright line in the unit of its own axis.
* **⇧⌘C**, or **Copy values** in the graph's right-click menu, copies the
  numbers as text (tab-separated, every curve of the graph with its x), to
  paste into Igor or a spreadsheet. **Copy** and **⌘C** copy the picture.
* Double-click the numbers or the title of an axis to change them, and ⌘T to draw
  on the graph (:doc:`../how_to_axes_legend`).
* A saved line is marked on its image with a short tag, the profile's name
  without the image's: ``lprof``, ``lprof_0``, … **On image** in its window
  hides or shows the mark; the drawing tools (⌘T) restyle it or give it
  another tag (:ref:`drawing`).
* The line stops at the centres of the outer pixels: farther out there is no
  data. Moved as a whole it keeps its length and its direction.
* A line can still go out of an image: one of saved parameters, drawn on a
  larger image, or one on an image that is cropped afterwards. It is then cut
  at the edge, and the status bar says so. Where nothing of the line is on the
  image there is no profile. A profile in an experiment saved by version
  1.81.7 or before opens as it was; it is cut when it is measured again, by
  another layer, say.
* A wide line can reach over the edge with its side: each point is the mean
  of the pixels there are.
* Distance follows the X/Y calibration; it starts at 0 at the line's start.
  **Reverse** swaps the ends.
* Values are interpolated from the data, not from the displayed colors:
  contrast never changes a profile. On a map of angles each point takes the
  nearest pixel's angle, so that nothing is mixed across the wrap.
* **⌘I** shows cursor A on the curve and reads its distance, value and
  point number under the graph. Cursors B, C and D wait in the strip, for the
  differences of two places (:ref:`cursors-on-graphs`).
* **Mark Δ** marks a measured distance on the graph; **Spacing** marks
  consecutive features and reports their average spacing. **Clear** removes
  every mark and spacing line and brings the cursors back into view.
  **Scale** and **Calibrate** set a distance scale. It stays while the line
  moves on its image; the profile of another image starts without it.
  **Save** and the tools under **Process** and **Trace calcs** (Normalize,
  Smoothing, Peak fitting, …) work on the distances shown.
  With **Fourier Transform (FFT)** or **Derivative** on (right-click > **Show as**) the axes count per that distance: 1/µm along x, or the signal
  per µm. **Calibrate** and the regions of **Trace calcs** and **Normalize**
  need the distances themselves, so go back to **Show as > Data** for them; so does **Scale** in the graphs of a z-profile
  and of a saved profile.
* **Export…** in the graph's right-click menu writes the curves shown, with
  **Compare**'s, as CSV or HDF5: their own numbers, whatever **Show as** draws
  of them and wherever they are moved, with x as the axis counts it.
* **Average Curve** (right-click > **Show as**) draws the mean of the curves
  shown at the left axis, at the same x: between the points of a curve with other ones, and
  only where every curve has a value. Of curves of angles it is the circular
  mean: of 179° and −179° it is 180°. With **Fourier Transform (FFT)** it is the
  mean of the spectra shown.
* **Compare** overlays the same line of another dataset, on the layer of the
  same number; of a stack scanned in the opposite direction, on the layer of
  the same energy, as **XMC(L)D** pairs two stacks. The legend names the layer
  where its number is another one. Where a part of the line is off that image
  the curve has no values, and a note says so.
* **Marquee on the graph**: zoom and **Trace calcs**, as for the
  :doc:`z-profile <z_profile>`.

See also: :doc:`plane_profile` · :doc:`z_profile` · :doc:`../profilers`
