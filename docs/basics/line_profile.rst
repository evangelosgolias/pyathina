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
2. **Measure** — two cursors for distances and intensity differences.
3. **Live curve** — follows the line as you move it, and the layer as you
   change it.
4. **Save** — keeps the curve and the line in the :doc:`data_browser`.

Steps
-----

1. Open the image (:doc:`image_window`).
2. **Operations > Profilers > ROI Draw > Line**, and draw the line on the image.
3. Press **L**, or **Plot line profile**.
4. Drag the line's ends to change it, or its body to move it.
5. Set **Width**, then **Save**.

Good to know
------------

* A saved line is marked on its image with a short tag, the profile's name
  without the image's: ``lprof``, ``lprof_0``, …
* Distance follows the X/Y calibration; it starts at 0 at the line's start.
  **Reverse** swaps the ends.
* Values are interpolated from the data, not from the displayed colours:
  contrast never changes a profile.
* **⌘I** shows cursor A on the curve and reads its point number, distance
  and value under the graph; the arrow keys move it point by point
  (:ref:`cursor-a`).
* **Mark Δ** marks a measured distance on the graph; **Spacing** marks
  consecutive features and reports their average spacing. **Clear** removes
  every mark and spacing line and brings the cursors back into view.
  **Scale** and **Calibrate** set a distance scale.
* **Marquee on the graph**: zoom and **Trace calcs**, as for the
  :doc:`z-profile <z_profile>`.

See also: :doc:`plane_profile` · :doc:`z_profile` · :doc:`../profilers`
