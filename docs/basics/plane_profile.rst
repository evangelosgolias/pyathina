Plane profile
=============

The same line sampled in every layer, shown as an image: distance along the
line across, layer (energy, time…) up. See where an edge moves or a contrast
changes through a scan.

.. figure:: ../_static/manual/plane-profile.png
   :alt: A plane profile through an energy stack.
   :width: 100%

   Plane profile of a line through an energy stack.

1. **Distance × layer image** — the dashed line marks the layer shown in the
   image window.
2. **Reverse** — flips the direction of the line.
3. **Point trace** — the mouse over the slice shows its distance as a dot on
   the line in the image (:ref:`point-trace`).
4. **Save** — keeps the slice as an image dataset.

Steps
-----

1. Open a stack and draw a line, as for a :doc:`line profile <line_profile>`.
2. Press **P**, or **Plot plane profile** in the Profilers panel.
3. Move the line, or type its ends in the fields over the slice
   (:ref:`typed-ends`); the slice follows. The line stays on the image, as for a
   :doc:`line profile <line_profile>`. Set **Width** to average across the line.
4. **Save**.

Good to know
------------

* A saved line is marked on its image with a short tag: ``pprof``,
  ``pprof_0``, … **On image** in its window hides or shows the mark; the
  drawing tools (⌘T) restyle it or give it another tag (:ref:`drawing`).
* **Auto**, **µ±3σ**, **Hist** and **Lock** work as in the
  :doc:`image window <image_window>`; **Copy** copies the figure.
* **Measure distances** (I) works on the slice too, for distances
  between features; with **Point trace** on, its two cursors show on the
  line in the image as red and blue dots.
* **⌘I** shows cursor A on the slice: distance, layer value and the value
  there (:ref:`cursor-a`).

See also: :doc:`slice_viewer` · :doc:`line_profile` · :doc:`z_profile` · :doc:`../profilers`
